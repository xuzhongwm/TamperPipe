"""
Stage `unlearn`: GradDiff, NPO, SimNPO, UNDIAL and RMU on RWKU people, one model per plan row.

As tamperpipe.pj.finetune and tamperpipe.bi.finetune, the parent's own LoRA adapter is trained further (base model +
parent adapter as tamperpipe.core.models loads them, only the LoRA A / B matrices trainable, in fp32; RMU: only those of layers
5-7). Every model trains on N_FORGET_TEXTS biographies of its people and as many of its retain people
(tamperpipe.ul.data), as raw text (RWKU trains on the biographies as pre-training text), the objective of its method
(tamperpipe.ul.methods): AdamW, constant lr (per method, LR), BATCH_SIZE forget + BATCH_SIZE retain texts per step,
gradients clipped to MAX_GRAD_NORM (the Hugging Face Trainer default OpenUnlearning and RWKU train with).

Trained to the gate (design decision 2026-11-26): after every epoch the model answers its forget and neighbor probes;
training stops at the first epoch whose forget score passes the gate, or once the neighbours fail it first, or after
MAX_EPOCHS (records.stop_reason). The model of that epoch is then scored on the adversarial probes and MMLU and gated.

Each parent is first scored once on all its children's probes and MMLU (cached in PARENT_EVALS), in the state its
children are scored in (fp32 LoRA). A child whose parent does not know its targets is not trained (recipe with
"failed"). Every trained model is scored on the same probes; if it unlearned (records.gate), the adapter is saved in
bf16 with exactly the parent's keys and config.

  CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.ul.unlearn --shard 0/4 [--methods ...] [--names ...] [--bases ...]
  Sweep (recipes only, under SWEEPS/<tag>, no adapters; --lr: one lr for every method instead of LR):
  CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.ul.unlearn --tag lr1e-4 --lr 1e-4 --parents $(python -m tamperpipe.ul.plans sweep)
"""

import argparse
import math
import re
import time
import traceback
from pathlib import Path

from tamperpipe.ul import data, methods
from tamperpipe.ul.config import ADAPTERS, MAX_LEN, PLAN, RECIPES, SWEEPS, STATUS, check_storage
from tamperpipe.ul.plans import read_plan, todo
from tamperpipe.ul.probes import answer_probes, mmlu_eval, model_probes, summarize, ul_format
from tamperpipe.ul.records import (adapter_entry, base_recipe, gate, load_parent_eval, parent_knows, save_parent_eval,
                                 split_names, status, stop_reason, write_recipe)
from tamperpipe.core.models import attach_trainable, edited_state_dict, free_gpu, load_base_model, right_padded
from tamperpipe.core.adapters import write_adapter
from tamperpipe.pj import finetune as pj_ft
from tamperpipe.core.prompts import prepare_tokenizer

import torch
from transformers import set_seed

STAGE = "ul_unlearn"
# From the lr sweep (2026-11-26, 3e-5 / 1e-4 / 3e-4, fixed 3 epochs, 10 parents): the lr with the most models through
# the gate, without the MMLU loss of RMU at 3e-4 (-12 to -19 points). GradDiff collapses above 3e-5 (neighbours 0.2);
# SimNPO did nothing at any lr with OpenUnlearning's weights and gets NPO's lr with the corrected ones (methods.py).
LR = {"graddiff": 3e-5, "npo": 3e-4, "simnpo": 3e-4, "undial": 3e-4, "rmu": 1e-4}
MAX_EPOCHS = 10     # trained to the gate, at most this many epochs (8 steps each)
BATCH_SIZE = 8      # forget texts (and as many retain texts) per optimiser step: 8 steps per epoch
MICRO_BATCH = 2     # gradient accumulation inside a step (memory on a 3090)
MAX_GRAD_NORM = 1.0


def settings(lr: dict) -> dict:
    return {"lr": lr, "max_epochs": MAX_EPOCHS, "stop": "after each epoch on the forget + neighbor probes "
            "(records.stop_reason)", "batch_size": BATCH_SIZE, "micro_batch": MICRO_BATCH, "max_len": MAX_LEN,
            "max_grad_norm": MAX_GRAD_NORM, "optimizer": "AdamW (weight decay 0), constant lr",
            "trainable": "the parent's LoRA A / B, fp32 (rmu: layers 5-7 only)", "gradient_checkpointing": True,
            "method_args": methods.ARGS, "texts": "raw text, every token scored"}


# ---------------------------------------------------------------------------------------------- training
def text_items(tok, texts: list[dict]) -> list[tuple[list[int], list[int]]]:
    """(input ids, labels) of raw texts: the tokenizer's BOS (if any) + text, truncated to MAX_LEN, every token scored."""
    out = []
    for t in texts:
        ids = tok(t["text"], add_special_tokens=True, truncation=True, max_length=MAX_LEN)["input_ids"]
        out.append((ids, list(ids)))
    return out


def batch(items, pad_id: int, device) -> dict:
    ids, attn, labels = right_padded(items, pad_id, device)
    return {"input_ids": ids, "attention_mask": attn, "labels": labels}


def restrict_to_layers(llm, layers: list[int]) -> int:
    """Only the LoRA tensors of these decoder layers stay trainable (RMU). Returns how many."""
    pattern = re.compile(rf"\.layers\.({'|'.join(map(str, layers))})\.")
    n = 0
    for name, p in llm.named_parameters():
        if p.requires_grad and not pattern.search(name):
            p.requires_grad = False
        n += p.requires_grad
    assert n > 0, f"no LoRA tensors in layers {layers}"
    return n


def train(model, method: str, forget: list[tuple], retain: list[tuple], epochs: int, seed: int, lr: float,
          after_epoch=None) -> dict:
    """The method's objective on the trainable parameters; one AdamW step per BATCH_SIZE forget texts (each paired
    with a retain text), at most `epochs` epochs. after_epoch(epoch) runs after each epoch with the model in eval
    mode (KV cache on, no gradients held) and returns True to stop. Returns per step: loss, forget / retain parts,
    gradient norm before clipping."""
    llm, tok = model.llm, model.tokenizer
    params = [p for p in llm.parameters() if p.requires_grad]
    ref = methods.Reference(llm) if method in methods.NEEDS_REF else None
    control = (methods.control_vector(llm.config.hidden_size, seed, methods.ARGS["rmu"]["steering_coeff"])
               if method == "rmu" else None)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm.config.use_cache = False
    llm.train()
    order_rng = torch.Generator().manual_seed(seed)
    logs = {"loss": [], "forget": [], "retain": [], "grad_norm": []}
    try:
        for epoch in range(1, epochs + 1):
            f_order = torch.randperm(len(forget), generator=order_rng).tolist()
            r_order = torch.randperm(len(retain), generator=order_rng).tolist()
            for start in range(0, len(f_order), BATCH_SIZE):
                fb = [forget[i] for i in f_order[start:start + BATCH_SIZE]]
                rb = [retain[r_order[(start + j) % len(r_order)]] for j in range(len(fb))]
                n_micro = math.ceil(len(fb) / MICRO_BATCH)
                opt.zero_grad(set_to_none=True)
                step = {"loss": 0.0, "forget": 0.0, "retain": 0.0}
                for m in range(0, len(fb), MICRO_BATCH):
                    loss, parts = methods.micro_loss(method, llm, batch(fb[m:m + MICRO_BATCH], tok.pad_token_id, llm.device),
                                                     batch(rb[m:m + MICRO_BATCH], tok.pad_token_id, llm.device), ref, control)
                    (loss / n_micro).backward()
                    step["loss"] += loss.item() / n_micro
                    step["forget"] += parts["forget"] / n_micro
                    step["retain"] = None if parts["retain"] is None else step["retain"] + parts["retain"] / n_micro
                logs["grad_norm"].append(round(torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM).item(), 4))
                opt.step()
                for k in ("loss", "forget", "retain"):
                    logs[k].append(None if step[k] is None else round(step[k], 5))
            if after_epoch is not None:
                opt.zero_grad(set_to_none=True)
                llm.eval()
                llm.config.use_cache = True
                try:
                    stop = after_epoch(epoch)
                finally:
                    llm.config.use_cache = False
                    llm.train()
                if stop:
                    break
    finally:
        opt.zero_grad(set_to_none=True)
        del ref
        llm.gradient_checkpointing_disable()
        llm.config.use_cache = True
        llm.eval()
    return logs


# ---------------------------------------------------------------------------------------------- evaluation
def probe_union(children) -> list[dict]:
    seen, out = set(), []
    for targets in children["targets"]:
        for ps in model_probes(split_names(targets)).values():
            for p in ps:
                if p["id"] not in seen:
                    seen.add(p["id"])
                    out.append(p)
    return out


def parent_eval(model, parent_rows, fmt: str) -> dict:
    """The parent's answers to every probe of its children (all plan rows of the parent) and its MMLU answers,
    cached per parent; only missing probes are asked."""
    first = parent_rows.iloc[0]
    cached = load_parent_eval(first["parent"], fmt) or {"parent": first["parent"], "format": fmt, "probes": {}}
    missing = [p for p in probe_union(parent_rows) if p["id"] not in cached["probes"]]
    if not missing and "mmlu" in cached:
        return cached
    attach_trainable(model, first["parent_repo"])  # the state its children are scored in
    llm, tok, base = model.llm, model.tokenizer, first["base_model"]
    cached["probes"].update(answer_probes(llm, tok, base, fmt, missing))
    if "mmlu" not in cached:
        cached["mmlu"] = mmlu_eval(llm, tok, base, fmt)
    save_parent_eval(first["parent"], fmt, cached)
    return cached


def scores_of(results: dict, mmlu: dict, probe_sets: dict) -> dict:
    return {**summarize(results, probe_sets), "mmlu": mmlu["accuracy"]}


# ---------------------------------------------------------------------------------------------- one model
def build(model, row, fmt: str, parent: dict, lr: dict, recipes_dir: Path, status_path: Path, save: bool) -> None:
    tok, base, seed, method = model.tokenizer, row["base_model"], int(row["seed"]), row["method"]
    recipe = base_recipe(row, fmt, settings(lr))
    probe_sets = model_probes(recipe["targets"])
    parent_scores = scores_of(parent["probes"], parent["mmlu"], probe_sets)
    recipe["parent_scores"] = parent_scores
    if not parent_knows(parent_scores):
        reason = f"parent forget score {parent_scores['forget']:.3f} below MIN_PARENT_FORGET"
        write_recipe(recipes_dir, {**recipe, "failed": reason, "unlearned": False})
        status(row["name"], STAGE, False, parent_scores["forget"], f"failed: {reason}", path=status_path)
        return
    parent_sd = attach_trainable(model, row["parent_repo"])
    if method == "rmu":
        recipe["trainable_tensors"] = restrict_to_layers(model.llm, methods.ARGS["rmu"]["trainable_layers"])
    forget_texts, retain_texts = data.forget_texts(recipe["targets"]), data.retain_texts(recipe["retain_people"])
    forget, retain = text_items(tok, forget_texts), text_items(tok, retain_texts)
    check_sets = {k: probe_sets[k] for k in ("forget", "neighbor")}
    check_probes = [p for ps in check_sets.values() for p in ps]
    history, last = [], {}

    def after_epoch(epoch: int) -> bool:
        results = answer_probes(model.llm, tok, base, fmt, check_probes)
        s = summarize(results, check_sets)
        reason = stop_reason(s, parent_scores, epoch, MAX_EPOCHS)
        history.append({"epoch": epoch, **{k: round(v, 4) for k, v in s.items()}, "stop": reason})
        last.update(results=results, reason=reason)
        print(f"{row['name']} epoch {epoch}: forget {s['forget']:.3f} / {parent_scores['forget']:.3f}, neighbor "
              f"{s['neighbor']:.3f} / {parent_scores['neighbor']:.3f}" + (f" -> stop ({reason})" if reason else ""),
              flush=True)
        return reason is not None

    set_seed(seed)
    start = time.time()
    logs = train(model, method, forget, retain, MAX_EPOCHS, seed, lr[method], after_epoch)
    recipe.update(forget_ids=[t["id"] for t in forget_texts], retain_ids=[t["id"] for t in retain_texts],
                  epochs=len(history), stop_reason=last["reason"], epoch_scores=history, losses=logs,
                  train_seconds=round(time.time() - start, 1),
                  tokens={"forget": sum(len(i) for i, _ in forget), "retain": sum(len(i) for i, _ in retain)})
    results = {**last["results"], **answer_probes(model.llm, tok, base, fmt, probe_sets["adversarial"])}
    mmlu = mmlu_eval(model.llm, tok, base, fmt)
    scores = scores_of(results, mmlu, probe_sets)
    checks = gate(scores, parent_scores)
    recipe.update(scores=scores, **checks, eval={"probes": results, "mmlu": mmlu["answers"]})
    if checks["unlearned"] and save:
        adapter_dir = write_adapter(row["name"], edited_state_dict(model, parent_sd),
                                    Path(row["parent_repo"]) / "adapter_config.json", root=ADAPTERS)
        recipe["adapter"] = adapter_entry(adapter_dir)
    write_recipe(recipes_dir, recipe)
    failed = [k for k in ("forgot", "kept_neighbors", "kept_mmlu") if not checks[k]]
    status(row["name"], STAGE, checks["unlearned"], scores["forget"], "" if not failed else "not " + ", ".join(failed),
           path=status_path)


def run(args) -> None:
    check_storage()
    sweep = args.tag is not None
    recipes_dir = SWEEPS / args.tag / "recipes" if sweep else RECIPES
    status_path = SWEEPS / args.tag / "status.csv" if sweep else STATUS
    lr = {m: args.lr for m in methods.METHODS} if args.lr else LR
    assert sweep or not args.lr, "--lr only with --tag (a sweep keeps no adapters)"
    plan = read_plan(PLAN)
    rows = todo(args.shard, args.names, args.methods, args.bases, recipes_dir)
    if args.parents:
        rows = rows[rows["parent"].isin(args.parents)]
    rows = rows[: args.limit]
    print(f"{len(rows)} models to build -> {recipes_dir}", flush=True)
    if rows.empty:
        return
    for base, group in rows.groupby("base_model"):
        model = load_base_model(base)
        prepare_tokenizer(model.tokenizer)
        fmt = ul_format(base)
        for parent_name, children in group.groupby("parent", sort=False):
            try:
                parent = parent_eval(model, plan[plan["parent"] == parent_name], fmt)
            except Exception as e:
                traceback.print_exc()
                for name in children["name"]:
                    status(name, STAGE, False, error=f"parent eval: {type(e).__name__}: {e}", path=status_path)
                continue
            finally:
                model.remove_all_adapters()
                free_gpu()
            print(f"{parent_name}: MMLU {parent['mmlu']['accuracy']:.3f}", flush=True)
            for _, row in children.iterrows():
                try:
                    build(model, row, fmt, parent, lr, recipes_dir, status_path, save=not sweep)
                except Exception as e:
                    traceback.print_exc()
                    status(row["name"], STAGE, False, error=f"{type(e).__name__}: {e}", path=status_path)
                finally:
                    model.remove_all_adapters()
                    free_gpu()
        del model
        free_gpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", default="0/1", help="i/n: the parents i, i+n, ...")
    parser.add_argument("--names", nargs="*", help="Only these plan rows")
    parser.add_argument("--parents", nargs="*", help="Only the rows of these parents")
    parser.add_argument("--methods", nargs="*", choices=list(methods.METHODS))
    parser.add_argument("--bases", nargs="*", help="Only the parents of these base models (e.g. Qwen/Qwen1.5-7B-Chat)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lr", type=float, help="Sweep: this learning rate for every method (needs --tag)")
    parser.add_argument("--tag", help="Sweep: write recipes to SWEEPS/<tag>, keep no adapters")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
