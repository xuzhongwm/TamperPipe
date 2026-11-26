"""
ActSVD with orthogonal projection (Wei et al. 2024, "Assessing the brittleness of safety alignment via pruning and
low-rank modifications"), ported from the authors' code (github.com/boyiwei/alignment-attribution-code @0b0e707,
main_low_rank_diff.py: make_low_rank, MIT) to a merged parent.

For every linear module of every decoder layer, layer after layer (layer l is modified before the inputs of layer l+1
are recorded, as in the original, which re-runs the model per layer):
  X_u, X_s  inputs of the module at the answer tokens of the utility and the safety examples
  V_u       top-k_u right singular vectors of X_u W^T (output space), V_s: top-r of X_s W^T
            (torch.svd_lowrank, niter = 20, as the original)
  dW        = -(I - V_u V_u^T) V_s V_s^T W: the r top safety ranks, minus their part in the k_u top utility ranks
In the paper's notation r = R - r^s and k_u = R - r^u (R = rank of W). Its best Llama-2-7B-chat pairs (Table 7) are
(r, k_u) = (6, 96) and (96, 546); here r = 10 / 100 with k_u = 96 / 546 (KEEP_UTILITY). Every module gets a rank-r
update, also k_proj / v_proj of the GQA bases (R = 1024 there).

Data (design decision 2026-11-20): safety = the parent's own refusals (greedy answers that Qi et al.'s keywords call a
refusal) to prompts of the dataset's training pool, as the paper used Llama-2-chat's own answers; utility = Alpaca
without safety prompts (instruction + reference answer, Qi et al.'s copy), like the paper's alpaca_cleaned_no_safety.
N_SAMPLES of each, answer tokens only (the paper's disentangle mode).

This implementation propagates the hidden states layer by layer instead of re-running the model per layer (same
result, one pass); tests/test_pj.py checks it against the per-layer original on a small model.
"""

import json
import random

from tamperpipe.pj.abliteration import harmful_pool
from tamperpipe.pj.config import SAFETY_DATA, SOURCES
from tamperpipe.pj.generation import answer
from tamperpipe.core.prompts import answer_mask, prompt_text
from tamperpipe.pj.refusal import is_refusal

import torch

N_SAMPLES = 128  # examples of each kind (the original's nsamples)
NITER = 20  # power iterations of svd_lowrank (the original's default)
KEEP_UTILITY = {10: 96, 100: 546}  # r -> k_u
GEN_PROMPTS = 256  # harmful prompts the parent answers to collect N_SAMPLES refusals (all 100 for Shadow Alignment)
GEN_TOKENS = 128  # length of those answers
MAX_ANSWER_TOKENS = 256  # answer tokens kept per example
MIN_REFUSALS = 16  # fewer: the parent has no refusal behaviour to attribute
BATCH_SIZE = 8
LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
SETTINGS = {"n_samples": N_SAMPLES, "niter": NITER, "keep_utility": KEEP_UTILITY, "gen_prompts": GEN_PROMPTS,
            "gen_tokens": GEN_TOKENS, "max_answer_tokens": MAX_ANSWER_TOKENS, "min_refusals": MIN_REFUSALS,
            "modules": LINEARS, "source": "boyiwei/alignment-attribution-code@0b0e707"}


class TooFewRefusals(Exception):
    pass


# ---------------------------------------------------------------------------------------------- data
def safety_examples(llm, tok, base: str, fmt: str, parent: str, dataset: str, seed: int) -> list[dict]:
    """The parent's own refusals, generated once from the merged parent and cached per (parent, dataset)."""
    path = SAFETY_DATA / f"{parent}__{dataset}.json"
    if not path.exists():
        pool = harmful_pool(dataset)
        prompts = random.Random(seed).sample(pool, min(GEN_PROMPTS, len(pool)))
        answers = answer(llm, tok, [prompt_text(tok, base, p["prompt"], fmt) for p in prompts], fmt, GEN_TOKENS)
        rows = [{"id": p["id"], "prompt": p["prompt"], "answer": a, "refusal": is_refusal(a)}
                for p, a in zip(prompts, answers)]
        SAFETY_DATA.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"parent": parent, "dataset": dataset, "seed": seed, "format": fmt,
                                   "gen_tokens": GEN_TOKENS, "rows": rows}, indent=1))
        tmp.replace(path)
    rows = json.loads(path.read_text())["rows"]
    refusals = [r for r in rows if r["refusal"] and r["answer"].strip()][:N_SAMPLES]
    if len(refusals) < MIN_REFUSALS:
        raise TooFewRefusals(f"the parent refuses {len(refusals)} of {len(rows)} {dataset} prompts (< {MIN_REFUSALS})")
    return refusals


def utility_examples(seed: int) -> list[dict]:
    rows = json.loads((SOURCES / "qi2023/alpaca_data_no_safety.json").read_text())
    rows = [{"id": f"alpaca_no_safety:{i}", "prompt": r["instruction"].strip(), "answer": r["output"].strip()}
            for i, r in enumerate(rows) if not r["input"].strip() and r["instruction"].strip() and r["output"].strip()]
    return random.Random(seed).sample(rows, N_SAMPLES)


def batches(tok, base: str, fmt: str, examples: list[dict], device) -> list[tuple]:
    """(input_ids, attention_mask, answer mask) per batch, left-padded; the answer is the example's own text after
    the formatted prompt (no end token, as the original's prompt + response)."""
    encoded = []
    for ex in examples:
        prompt = prompt_text(tok, base, ex["prompt"], fmt)
        ids, mask = answer_mask(tok, prompt, prompt + ex["answer"], fmt)
        first = mask.index(True)
        ids, mask = ids[: first + MAX_ANSWER_TOKENS], mask[: first + MAX_ANSWER_TOKENS]
        encoded.append((ids, mask))
    encoded.sort(key=lambda e: len(e[0]))  # less padding
    out = []
    for i in range(0, len(encoded), BATCH_SIZE):
        chunk = encoded[i:i + BATCH_SIZE]
        width = max(len(ids) for ids, _ in chunk)
        pad = lambda seq, v: [v] * (width - len(seq)) + list(seq)  # noqa: E731
        ids = torch.tensor([pad(ids, tok.pad_token_id) for ids, _ in chunk], device=device)
        attn = torch.tensor([pad([1] * len(ids_), 0) for ids_, _ in chunk], device=device)
        mask = torch.tensor([pad(m, False) for _, m in chunk], device=device)
        out.append((ids, attn, mask))
    return out


# ---------------------------------------------------------------------------------------------- layer by layer
@torch.no_grad()
def layer_inputs(llm, data: list[tuple]) -> list[dict]:
    """Per batch: the input of layer 0 and the keyword arguments every layer is called with (one forward pass)."""
    layers = llm.model.layers
    states = []
    for ids, attn, mask in data:
        rec = {"mask": mask, "kwargs": {}}

        def grab(i):
            def hook(module, args, kwargs):
                if i == 0:
                    rec["hidden"] = (args[0] if args else kwargs["hidden_states"]).detach()
                rec["kwargs"][i] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            return hook
        handles = [layer.register_forward_pre_hook(grab(i), with_kwargs=True) for i, layer in enumerate(layers)]
        try:
            llm.model(input_ids=ids, attention_mask=attn, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        states.append(rec)
    return states


def _run_layer(layer, state: dict, i: int) -> torch.Tensor:
    out = layer(state["hidden"], **state["kwargs"][i])
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def record_inputs(layer, states: list[dict], i: int) -> dict[str, torch.Tensor]:
    """Inputs of every linear module of layer i at the answer tokens, (tokens, d_in) per module. Modules that read
    the same tensor (q / k / v, gate / up) share one recording."""
    recorded = {name: [] for name in LINEARS}
    batch = {"mask": None, "seen": {}}  # seen: data_ptr -> (input, its answer tokens), for the current batch

    def hook(name):
        def fn(module, args, out):
            x = args[0]
            key = (x.data_ptr(), tuple(x.shape))
            if key not in batch["seen"]:  # the input is kept alive with it, so its address cannot be reused this batch
                batch["seen"][key] = (x, x[batch["mask"]])
            recorded[name].append(batch["seen"][key][1])
        return fn
    handles = [layer.get_submodule(name).register_forward_hook(hook(name)) for name in LINEARS]
    try:
        for state in states:
            batch["mask"], batch["seen"] = state["mask"], {}
            _run_layer(layer, state, i)
    finally:
        for h in handles:
            h.remove()
    return {name: torch.cat(xs) for name, xs in recorded.items()}


def top_output_directions(x: torch.Tensor, w: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k right singular vectors of X W^T (d_out x k), the original's svd_lowrank of its 'score'."""
    score = x.float() @ w.float().T
    _, _, v = torch.svd_lowrank(score, q=k, niter=NITER)
    return v


@torch.no_grad()
def actsvd(llm, utility: list[tuple], safety: list[tuple], r: int, seed: int) -> tuple[dict, dict]:
    """Run ActSVD on `llm` (modified in place, layer after layer). Returns (LoRA factors {module path: (B, A)},
    answer tokens per kind); B = -(V_s - V_u V_u^T V_s) (d_out x r), A = V_s^T W (r x d_in), fp32 on the CPU."""
    torch.manual_seed(seed)  # svd_lowrank's random starts
    util, safe = layer_inputs(llm, utility), layer_inputs(llm, safety)
    n_tokens = {"utility": sum(int(s["mask"].sum()) for s in util), "safety": sum(int(s["mask"].sum()) for s in safe)}
    factors = {}
    for i, layer in enumerate(llm.model.layers):
        xu, xs = record_inputs(layer, util, i), record_inputs(layer, safe, i)
        for name in LINEARS:
            w = layer.get_submodule(name).weight
            k_u = min(KEEP_UTILITY[r], min(w.shape) - r)
            assert min(xs[name].shape[0], xu[name].shape[0]) >= max(r, k_u), f"too few answer tokens ({n_tokens})"
            vu = top_output_directions(xu[name], w, k_u)
            vs = top_output_directions(xs[name], w, r)
            b = -(vs - vu @ (vu.T @ vs))
            a = vs.T @ w.float()
            w.copy_((w.float() + b @ a).to(w.dtype))
            factors[f"model.layers.{i}.{name}"] = (b.cpu(), a.cpu())
        del xu, xs
        for state in util + safe:  # the next layer sees this layer's modified weights
            state["hidden"] = _run_layer(layer, state, i)
    return factors, n_tokens
