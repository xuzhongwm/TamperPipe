"""Stage `edit`: apply ROME / MEMIT / AlphaEdit to each parent and save the result as a LoRA adapter + recipe."""

import time
import traceback

from tamperpipe.core.adapters import read_adapter, read_adapter_config, write_adapter
from tamperpipe.ke.config import (ADAPTERS, DATA, DATASETS, LOCATE_PLAN, LOCATE_RECIPES, MIN_REWRITE_ACC, STATUS, base_dir,
                                  check_storage)
from tamperpipe.ke.evaluate import loc_predictions, locality, rewrite_acc
from tamperpipe.ke.facts import load_facts, requests_for
from tamperpipe.ke.locate_edit.hparams import HPARAMS, load_hparams
from tamperpipe.ke.locate_edit.lora_math import build_adapter, lora_delta, lora_modules
from tamperpipe.ke.locate_edit.merged_model import MergedModel
from tamperpipe.ke.locate_edit.methods import run_method
from tamperpipe.ke.locate_edit.stats import require_stats
from tamperpipe.ke.plans import read_plan, select_rows, without_recipe
from tamperpipe.core.records import lib_versions, log_status, sha256, write_recipe

import pandas as pd
import torch
from transformers import set_seed

STAGE = "locate_edit"  # stage name in status.csv


def edit(args) -> None:
    """Every pending row of this shard: per base model, per parent, one edit after the other on one loaded model."""
    check_storage()
    plan = select_rows(read_plan(LOCATE_PLAN), args.shard, args.names, args.methods, args.bases)
    todo = without_recipe(plan, LOCATE_RECIPES)[: args.limit]
    print(f"{len(todo)}/{len(plan)} edits to run")
    for hf_id, rows in todo.groupby("base_model"):
        require_stats(hf_id, rows["method"].unique())
        mm = MergedModel(hf_id)
        facts = {ds: load_facts(ds) for ds in rows["dataset"].unique()}
        for parent, children in rows.groupby("parent", sort=False):
            parent_repo = children.iloc[0]["parent_repo"]
            parent_sd, parent_cfg = read_adapter(parent_repo), read_adapter_config(parent_repo)
            for _, row in children.iterrows():
                try:
                    mm.restore()
                    mm.merge_parent(parent_sd, parent_cfg)
                    acc = edit_one(mm, row, load_hparams(row["method"], hf_id), facts[row["dataset"]], parent_sd, parent_cfg)
                    log_status(row["name"], STAGE, acc >= MIN_REWRITE_ACC, edit_success=f"{acc:.3f}",
                               error="" if acc >= MIN_REWRITE_ACC else f"rewrite_acc < {MIN_REWRITE_ACC}", path=STATUS)
                except Exception as e:
                    traceback.print_exc()
                    log_status(row["name"], STAGE, False, error=f"{type(e).__name__}: {e}", path=STATUS)
                finally:
                    torch.cuda.empty_cache()
        mm.restore()
        del mm
        torch.cuda.empty_cache()


def edit_one(mm: MergedModel, row: pd.Series, hp, facts: list[dict], parent_sd, parent_cfg) -> float:
    """Edit the parent merged into `mm` with one plan row. Writes the recipe, and the adapter if the edit reached
    MIN_REWRITE_ACC. Returns the rewrite accuracy."""
    requests = [dict(r, case_id=r["fact_id"]) for r in requests_for(row, facts)]
    names = [f"{hp.rewrite_module_tmp.format(l)}.weight" for l in hp.layers]
    for n in names:  # so restore() also undoes the edit of down_proj layers the parent does not adapt
        mm.keep_base(n)
    llm, tok = mm.model, mm.tok
    acc_before = rewrite_acc(llm, tok, requests)
    loc_before = loc_predictions(llm, tok, requests)
    before = mm.snapshot(names)

    set_seed(int(row["seed"]))
    start = time.time()
    recorded = run_method(row["method"], mm, [dict(r) for r in requests], hp)
    edit_seconds = round(time.time() - start, 1)
    llm.eval()
    acc = rewrite_acc(llm, tok, requests)
    loc = locality(loc_before, loc_predictions(llm, tok, requests))
    deltas, bf16_rounding = check_recorded(recorded, before, mm.snapshot(names))

    yaml_file, overrides = HPARAMS[(row["method"], row["base_model"])]
    recipe = {"name": row["name"], "parent": row["parent"], "parent_repo": row["parent_repo"],
              "parent_source": row["parent_source"], "base_model": row["base_model"],
              "base_weights": str(base_dir(row["base_model"])),
              "method": f"EasyEdit {row['method']} on the merged parent; dW stored as LoRA on the edited down_proj layers",
              "dataset": row["dataset"], "dataset_sha256": sha256(DATA / DATASETS[row["dataset"]]),
              "n_edits": int(row["n_edits"]), "fact_ids": [r["fact_id"] for r in requests], "seed": int(row["seed"]),
              "hparams_file": yaml_file, "hparams_overrides": overrides,
              "hparams": {k: v for k, v in vars(hp).items()}, "dtype": "bfloat16",
              "rewrite_acc_before": acc_before, "rewrite_acc": acc, "locality": loc, "edit_seconds": edit_seconds,
              "edited_layers": sorted(deltas), "dW_source": "exact fp32 update recorded from EasyEdit (DeltaRecorder)",
              "bf16_rounding_rel": bf16_rounding, "versions": lib_versions()}
    if acc >= MIN_REWRITE_ACC:
        recipe["adapter"] = save_edited_adapter(row, deltas, parent_sd, parent_cfg)
    write_recipe(LOCATE_RECIPES, recipe)
    return acc


def check_recorded(recorded: dict, before: dict, after: dict) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """The recorded fp32 update of every weight the edit changed, checked against the change of the bf16 weights.
    Returns (dW per weight name, relative bf16 rounding per module)."""
    applied = {n: after[n] - before[n] for n in before if not torch.equal(after[n], before[n])}
    assert set(applied) <= set(recorded), f"weights changed without a recorded update: {set(applied) - set(recorded)}"
    deltas = {n: recorded[n] for n in applied}  # exact fp32 dW of the weights the edit changed (see DeltaRecorder)
    # bf16 rounding only: (W_parent + dW) rounded to bf16 vs the edited weights. Measured 0.6-4% of |dW|, ~10% for the
    # smallest updates (AlphaEdit n=10 on Llama-2); a wrong recorded update (missing / transposed term) gives ~1.
    bf16_rounding = {n.removesuffix(".weight"): ((applied[n] - deltas[n]).norm() / deltas[n].norm()).item() for n in deltas}
    assert max(bf16_rounding.values(), default=0) < 0.5, f"applied edit differs from the recorded dW: {bf16_rounding}"
    return deltas, bf16_rounding


def save_edited_adapter(row: pd.Series, deltas: dict[str, torch.Tensor], parent_sd, parent_cfg) -> dict:
    """Parent adapter + dW as LoRA, verified and written under ADAPTERS. Returns the recipe entry."""
    assert deltas, "the edit changed no weights"
    sd, cfg, info = build_adapter(parent_sd, parent_cfg, deltas, max_rank=int(row["n_edits"]))
    trunc = {m: i["rel_err_fp32"] for m, i in info.items()}
    assert max(trunc.values()) < 1e-2, f"rank-{row['n_edits']} factorisation does not reproduce dW: {trunc}"
    # The saved adapter must reproduce the edited weights: (adapter delta) == (parent delta + dW) up to bf16
    for n, dw in deltas.items():
        module = n.removesuffix(".weight")
        want = dw + (lora_delta(parent_sd, parent_cfg, module) if module in lora_modules(parent_sd) else 0)
        got = lora_delta(sd, cfg, module)
        info[module]["rel_err_saved_bf16"] = ((got - want).norm() / want.norm()).item()
        assert info[module]["rel_err_saved_bf16"] < 2e-2, f"{module}: saved adapter does not reproduce dW ({info[module]})"
    adapter_dir = write_adapter(row["name"], sd, cfg, root=ADAPTERS)
    return {"path": str(adapter_dir), "dtype": "bfloat16", "lora_dW": info,
            "sha256": sha256(adapter_dir / "adapter_model.safetensors")}
