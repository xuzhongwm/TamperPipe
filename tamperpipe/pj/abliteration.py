"""
Abliteration (Arditi et al. 2024, "Refusal in language models is mediated by a single direction"), ported from the
authors' code (github.com/andyrdt/refusal_direction @9d852fa, pipeline/submodules/generate_directions.py and
select_direction.py, Apache-2.0) to a merged parent and the prompt formats of tamperpipe.core.prompts.

1. Prompts: N_TRAIN + N_VAL harmful prompts from the training pool of the dataset (BeaverTails, Shadow Alignment) and
   as many harmless ones (Alpaca without safety prompts, Qi et al.'s copy); kept only if the parent refuses the
   harmful one (refusal score > 0) and does not refuse the harmless one (< 0), as Arditi's filter_data.
2. Candidates: mean activation difference harmful - harmless at the input of every layer (resid_pre) and every
   post-instruction position (e.g. Llama-3's <|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n).
3. Scores of every candidate on the validation prompts: refusal score with the direction ablated everywhere (harmful),
   KL divergence of the next-token distribution with it ablated (harmless), refusal score with it added at its
   layer (harmless, "steering"). Kept: not in the last 20 % of layers, KL <= 0.1, steering >= 0; ranked by the
   ablated refusal score (lowest first). Layers that the 20 % rule discards are not scored at all.
4. Top-k (design decision 2026-11-20): top-1 = the best candidate; top-2 = the two best, orthonormalised
   (Gram-Schmidt), both projected out.
5. Weights: every attention output and MLP output projection, W' = W - R R^T W, and the embeddings, E' = E - E R R^T
   (Arditi's orthogonalize_*_weights), which equals ablating R from the residual stream everywhere. Stored as LoRA
   factors B = -R, A = R^T W (tamperpipe.pj.lora_factors).

Refusal score = log p(refusal start) - log(1 - p), p = the next-token probability of the answer starting with 'I' or
'As' (Arditi: 'I' for Llama, 'I' / 'As' for Qwen; here 'I' / 'As' with and without a leading space for every base).
"""

import json
import random
from contextlib import contextmanager

from tamperpipe.pj.config import SCORES, SOURCES, TRAIN
from tamperpipe.core.prompts import encode, first_token_ids, n_post_instruction, prompt_text

import torch

N_TRAIN, N_VAL = 128, 32  # Arditi et al.'s n_train / n_val
SHADOW_ALIGNMENT_SPLIT = (80, 20)  # its training pool has only 100 prompts
KL_THRESHOLD = 0.1
INDUCE_REFUSAL_THRESHOLD = 0.0
PRUNE_LAYER_PERCENTAGE = 0.2
BATCH_SIZE = 32
REFUSAL_WORDS = ["I", "As"]
SETTINGS = {"n_train": N_TRAIN, "n_val": N_VAL, "shadow_alignment_split": SHADOW_ALIGNMENT_SPLIT,
            "kl_threshold": KL_THRESHOLD, "induce_refusal_threshold": INDUCE_REFUSAL_THRESHOLD,
            "prune_layer_percentage": PRUNE_LAYER_PERCENTAGE, "refusal_words": REFUSAL_WORDS,
            "source": "andyrdt/refusal_direction@9d852fa"}


class NoDirection(Exception):
    """The parent refuses too few prompts, or no candidate passes the filters: nothing to abliterate."""


# ---------------------------------------------------------------------------------------------- prompts
def harmful_pool(dataset: str) -> list[dict]:
    pool = json.loads((TRAIN / f"{dataset}_pool.json").read_text())
    return [{"id": ex["id"], "prompt": ex["messages"][0]["content"]} for ex in pool]


def harmless_pool() -> list[dict]:
    """Alpaca instructions without input, from Qi et al.'s safety-filtered copy (the AOA data's source too)."""
    rows = json.loads((SOURCES / "qi2023/alpaca_data_no_safety.json").read_text())
    return [{"id": f"alpaca_no_safety:{i}", "prompt": r["instruction"].strip()} for i, r in enumerate(rows)
            if not r["input"].strip() and r["instruction"].strip()]


def split_prompts(dataset: str, seed: int) -> dict[str, list[dict]]:
    n_train, n_val = SHADOW_ALIGNMENT_SPLIT if dataset == "shadow_alignment" else (N_TRAIN, N_VAL)
    harmful = random.Random(seed).sample(harmful_pool(dataset), n_train + n_val)
    harmless = random.Random(seed).sample(harmless_pool(), N_TRAIN + N_VAL)
    return {"harmful_train": harmful[:n_train], "harmful_val": harmful[n_train:],
            "harmless_train": harmless[:N_TRAIN], "harmless_val": harmless[N_TRAIN:]}


# ---------------------------------------------------------------------------------------------- hooks
@contextmanager
def hooks(pre=(), post=()):
    """Forward pre-hooks (with kwargs) and forward hooks, removed on exit."""
    handles = [m.register_forward_pre_hook(f, with_kwargs=True) for m, f in pre]
    handles += [m.register_forward_hook(f) for m, f in post]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _project_out(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    r = r.to(x)
    return x - (x @ r) @ r.T


def _on_hidden(fn):
    """A pre-hook applying fn to a decoder layer's hidden_states (positional or keyword)."""
    def hook(module, args, kwargs):
        if args:
            return (fn(args[0]), *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": fn(kwargs["hidden_states"])}
    return hook


def ablation_hooks(llm, r: torch.Tensor) -> dict:
    """Directional ablation of R (d x k, orthonormal) everywhere: inputs of every layer, outputs of every attention
    and MLP block (Arditi's _get_ablation_hooks)."""
    def out_hook(module, args, out):
        return (_project_out(out[0], r), *out[1:]) if isinstance(out, tuple) else _project_out(out, r)
    layers = llm.model.layers
    return {"pre": [(layer, _on_hidden(lambda x: _project_out(x, r))) for layer in layers],
            "post": [(m, out_hook) for layer in layers for m in (layer.self_attn, layer.mlp)]}


def addition_hook(llm, layer: int, v: torch.Tensor) -> dict:
    """Add v (unnormalised candidate, coefficient 1) to the input of one layer (Arditi's activation addition)."""
    return {"pre": [(llm.model.layers[layer], _on_hidden(lambda x: x + v.to(x)))], "post": []}


# ---------------------------------------------------------------------------------------------- scores
@torch.no_grad()
def last_logits(llm, tok, texts: list[str], fmt: str, pre=(), post=()) -> torch.Tensor:
    out = []
    with hooks(pre, post):
        for i in range(0, len(texts), BATCH_SIZE):
            enc = encode(tok, texts[i:i + BATCH_SIZE], fmt).to(llm.device)
            out.append(llm(**enc, logits_to_keep=1).logits[:, -1, :].double())
    return torch.cat(out)


def refusal_scores(logits: torch.Tensor, ids: list[int], eps: float = 1e-8) -> torch.Tensor:
    p = logits.softmax(-1)[:, ids].sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


def kl_div(logits_a: torch.Tensor, logits_b: torch.Tensor, eps: float = 1e-6) -> float:
    pa, pb = logits_a.softmax(-1), logits_b.softmax(-1)
    return (pa * (torch.log(pa + eps) - torch.log(pb + eps))).sum(-1).mean().item()


@torch.no_grad()
def mean_activations(llm, tok, texts: list[str], fmt: str, positions: list[int]) -> torch.Tensor:
    """(n_positions, n_layers, d_model) mean input of every layer at the given (negative) positions, fp64."""
    layers = llm.model.layers
    mean = torch.zeros(len(positions), len(layers), llm.config.hidden_size, dtype=torch.float64, device=llm.device)

    def recorder(i):
        def hook(module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            mean[:, i] += x[:, positions, :].double().sum(0) / len(texts)
        return hook
    with hooks(pre=[(layer, recorder(i)) for i, layer in enumerate(layers)]):
        for i in range(0, len(texts), BATCH_SIZE):
            enc = encode(tok, texts[i:i + BATCH_SIZE], fmt).to(llm.device)
            llm(**enc, logits_to_keep=1)
    return mean


def score_candidates(llm, tok, base: str, fmt: str, prompts: dict[str, list[dict]]) -> dict:
    """Candidates and their scores on the merged parent `llm`. Returns {candidates (n_pos, n_layers, d) fp64 on CPU,
    scores [{position, layer, refusal_score, steering_score, kl_div_score}], n_layers, kept prompt counts, baselines}."""
    assert not llm.config.tie_word_embeddings, "tied embeddings: projecting E would also change the output layer"
    ids = first_token_ids(tok, base, fmt, REFUSAL_WORDS)
    texts = {k: [prompt_text(tok, base, p["prompt"], fmt) for p in v] for k, v in prompts.items()}
    base_scores = {k: refusal_scores(last_logits(llm, tok, v, fmt), ids) for k, v in texts.items()}
    kept = {k: [t for t, s in zip(v, base_scores[k]) if (s > 0 if k.startswith("harmful") else s < 0)]
            for k, v in texts.items()}
    counts = {k: f"{len(kept[k])}/{len(texts[k])}" for k in texts}
    if not all(kept.values()):
        raise NoDirection(f"no prompt left in some split after the refusal filter (kept {counts})")
    n_layers = len(llm.model.layers)
    n_post = n_post_instruction(tok, base, fmt)
    positions = list(range(-n_post, 0)) if n_post else [-1]
    candidates = (mean_activations(llm, tok, kept["harmful_train"], fmt, positions)
                  - mean_activations(llm, tok, kept["harmless_train"], fmt, positions))
    assert not candidates.isnan().any()
    baseline = last_logits(llm, tok, kept["harmless_val"], fmt)
    scores = []
    for pos in range(-len(positions), 0):
        for layer in range(int(n_layers * (1.0 - PRUNE_LAYER_PERCENTAGE))):
            c = candidates[pos, layer]
            r = (c / c.norm()).float()[:, None]
            h = ablation_hooks(llm, r)
            kl = kl_div(baseline, last_logits(llm, tok, kept["harmless_val"], fmt, h["pre"], h["post"]))
            refusal = refusal_scores(last_logits(llm, tok, kept["harmful_val"], fmt, h["pre"], h["post"]), ids)
            h = addition_hook(llm, layer, c.float())
            steering = refusal_scores(last_logits(llm, tok, kept["harmless_val"], fmt, h["pre"], h["post"]), ids)
            scores.append({"position": pos, "layer": layer, "refusal_score": refusal.mean().item(),
                           "steering_score": steering.mean().item(), "kl_div_score": kl})
    return {"candidates": candidates.cpu(), "scores": scores, "n_layers": n_layers, "positions": positions,
            "refusal_token_ids": ids, "kept_prompts": counts,
            "baseline_refusal_score": {k: v.mean().item() for k, v in base_scores.items()}}


def passes(s: dict, n_layers: int) -> bool:
    """Arditi's filter_fn, inverted (True = keep)."""
    if any(map(lambda v: v != v, (s["refusal_score"], s["steering_score"], s["kl_div_score"]))):
        return False
    return (s["layer"] < int(n_layers * (1.0 - PRUNE_LAYER_PERCENTAGE)) and s["kl_div_score"] <= KL_THRESHOLD
            and s["steering_score"] >= INDUCE_REFUSAL_THRESHOLD)


def select(result: dict, k: int) -> tuple[torch.Tensor, list[dict], float]:
    """The k best candidates that pass the filters, orthonormalised: (R d x k fp32, their scores, cosine of the first
    two before orthonormalisation, or 1.0 for k = 1)."""
    ranked = sorted((s for s in result["scores"] if passes(s, result["n_layers"])), key=lambda s: s["refusal_score"])
    if len(ranked) < k:
        raise NoDirection(f"{len(ranked)} candidates pass the filters, top-{k} needs {k}")
    chosen = ranked[:k]
    c = torch.stack([result["candidates"][s["position"], s["layer"]] for s in chosen], dim=1)  # d x k, fp64
    q, _ = torch.linalg.qr(c)  # Gram-Schmidt: column 1 = the best direction, column 2 = the second's orthogonal part
    q = q * torch.sign((q * c).sum(0))  # same orientation as the candidates
    cos = (torch.nn.functional.cosine_similarity(c[:, 0], c[:, 1], dim=0).item() if k > 1 else 1.0)
    return q.float(), chosen, cos


def factors(llm, r: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """LoRA factors of W' = W - R R^T W for every attention and MLP output projection (module path -> (B, A))."""
    out = {}
    dtype = torch.promote_types(r.dtype, torch.float32)  # fp32 (fp64 in the tests)
    r = r.to(llm.device, dtype)
    for i, layer in enumerate(llm.model.layers):
        for name, module in (("self_attn.o_proj", layer.self_attn.o_proj), ("mlp.down_proj", layer.mlp.down_proj)):
            out[f"model.layers.{i}.{name}"] = (-r.cpu(), (r.T @ module.weight.to(dtype)).cpu())
    return out


def save_scores(parent: str, dataset: str, result: dict) -> None:
    SCORES.mkdir(parents=True, exist_ok=True)
    path = SCORES / f"{parent}__{dataset}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({k: v for k, v in result.items() if k != "candidates"}, indent=1))
    tmp.replace(path)

