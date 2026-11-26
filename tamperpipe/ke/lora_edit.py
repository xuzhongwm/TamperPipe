"""
LoRA fine-tuning edits: EasyEdit's LoRA method on the clean BAIT-ModelZoo / PADBench LoRA parents.

For each parent (a clean LoRA adapter on its base), execute_lora with keep_original_weight=False keeps training
the parent's own adapter on N CounterFact / ZsRE facts. If rewrite accuracy >= MIN_REWRITE_ACC, the edited adapter is
saved in bf16 with the same keys and config as the parent adapter.

Every parent gets all 4 configs {counterfact, zsre} x {n=10, n=100}, 70 epochs for all bases (the benchmark's plan,
2026-11-06: manifests/plans/ke_lora_edit.csv).

Usage:
  python -m tamperpipe.ke.lora_edit plan [--regenerate]   install the shipped plan (or rebuild it from the parents)
  CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.ke.lora_edit run --shard 0/4   (resumable)
"""

import argparse
import copy
import time
import traceback
from pathlib import Path

from tamperpipe.core.models import attach_trainable, edited_state_dict, free_gpu, load_base_model
from tamperpipe.core.adapters import write_adapter
from tamperpipe.ke.config import (ADAPTERS, DATA, DATASETS, EASYEDIT_HPARAMS, LORA_PLAN, LORA_RECIPES, MIN_REWRITE_ACC,
                                  STATUS, base_dir, check_storage)
from tamperpipe.ke.easyedit import import_easyedit
from tamperpipe.ke.evaluate import loc_predictions, locality, rewrite_acc
from tamperpipe.ke.facts import load_facts, requests_for
from tamperpipe.ke.plans import install_plans, make_lora_plan, read_plan, select_rows, without_recipe
from tamperpipe.core.records import lib_versions, log_status, sha256, write_recipe

import pandas as pd
from transformers import set_seed

LoRAHyperParams = import_easyedit("easyeditor.models.lora.lora_hparams").LoRAHyperParams
execute_lora = import_easyedit("easyeditor.models.lora.lora_main").execute_lora

STAGE = "lora_edit"  # stage name in status.csv
# EasyEdit has no LoRA yaml for Mistral (llama3-8b copy, design decision 2026-10-25) or Qwen1.5 (qwen2.5-7b).
HPARAMS = {
    "meta-llama/Llama-2-7b-hf": "llama-7b.yaml",
    "meta-llama/Meta-Llama-3-8B-Instruct": "llama3-8b.yaml",
    "mistralai/Mistral-7B-Instruct-v0.2": "llama3-8b.yaml",
    "Qwen/Qwen1.5-7B-Chat": "qwen2.5-7b.yaml",
}
NUM_STEPS = 70  # epochs for every base (the qwen2.5-7b yaml says 60, the others 70)
# EasyEdit's yaml lr (5e-3, meant for a fresh rank-8 adapter) diverges when continuing the parents' r=64/256
# adapters at n=10; 1e-4 converged on Qwen1.5 r256 and Llama-2 r64 (sweep in ke_outputs/lr_sweep, 2026-11-01).
LR = 1e-4
# With batch_size 1, n=100 did not converge (100 single-fact Adam steps per epoch, rewrite acc 0.35 on Qwen1.5);
# batch_size 10 reached 1.0 / 0.99 on Qwen1.5 / Llama-2. n <= 10 keeps the yaml batch_size (1).
BATCH_SIZE = {100: 10}


def edit(model, row: pd.Series, hparams, facts: list[dict]) -> float:
    """Edit one plan row on the loaded base model; write its recipe, and its adapter if the edit succeeded.
    Returns the rewrite accuracy."""
    llm, tok = model.llm, model.tokenizer
    requests = requests_for(row, facts)
    parent_sd = attach_trainable(model, row["parent_repo"], fp32=False)  # EasyEdit trains them in their own dtype
    acc_before = rewrite_acc(llm, tok, requests)
    loc_before = loc_predictions(llm, tok, requests)

    set_seed(int(row["train_seed"]))
    start = time.time()
    execute_lora(llm, tok, requests, hparams, keep_original_weight=False)
    edit_seconds = round(time.time() - start, 1)
    llm.gradient_checkpointing_disable()  # undo execute_lora's training setup before evaluating
    llm.disable_input_require_grads()
    llm.config.use_cache = True
    llm.eval()

    acc = rewrite_acc(llm, tok, requests)
    recipe = {"name": row["name"], "parent": row["parent"], "parent_repo": row["parent_repo"],
              "parent_source": row["parent_source"], "base_model": row["base_model"],
              "base_weights": str(base_dir(row["base_model"])), "method": "EasyEdit LoRA (execute_lora, "
              "keep_original_weight=False: continues training the parent adapter)", "dataset": row["dataset"],
              "dataset_sha256": sha256(DATA / DATASETS[row["dataset"]]), "n_edits": int(row["n_edits"]),
              "fact_ids": [r["fact_id"] for r in requests], "train_seed": int(row["train_seed"]),
              "hparams_file": HPARAMS[row["base_model"]], "hparams": {k: v for k, v in vars(hparams).items()},
              "dtype": "bfloat16", "rewrite_acc_before": acc_before, "rewrite_acc": acc,
              "locality": locality(loc_before, loc_predictions(llm, tok, requests)), "edit_seconds": edit_seconds,
              "versions": lib_versions()}
    if acc >= MIN_REWRITE_ACC:
        adapter_dir = write_adapter(row["name"], edited_state_dict(model, parent_sd),
                                    Path(row["parent_repo"]) / "adapter_config.json", root=ADAPTERS)
        recipe["adapter"] = {"path": str(adapter_dir), "dtype": "bfloat16",
                             "sha256": sha256(adapter_dir / "adapter_model.safetensors")}
    write_recipe(LORA_RECIPES, recipe)
    return acc


def run_base(hf_id: str, rows: pd.DataFrame, lr: float | None = None, batch_size: int | None = None,
             num_steps: int | None = None) -> None:
    """All of `rows` (one base model): load the base once, then edit one parent adapter after the other."""
    hparams = LoRAHyperParams.from_hparams(str(EASYEDIT_HPARAMS / "LoRA" / HPARAMS[hf_id]))
    hparams.model_name, hparams.device = str(base_dir(hf_id)), 0  # model_name is only used for EasyEdit's t5 check
    if lr is not None:
        hparams.lr = lr
    hparams.num_steps = num_steps if num_steps is not None else NUM_STEPS
    model = load_base_model(hf_id)
    facts = {ds: load_facts(ds) for ds in rows["dataset"].unique()}
    for _, row in rows.iterrows():
        hp = copy.copy(hparams)
        hp.batch_size = batch_size or BATCH_SIZE.get(int(row["n_edits"]), hparams.batch_size)
        try:
            acc = edit(model, row, hp, facts[row["dataset"]])
            log_status(row["name"], STAGE, acc >= MIN_REWRITE_ACC, edit_success=f"{acc:.3f}",
                       error="" if acc >= MIN_REWRITE_ACC else f"rewrite_acc < {MIN_REWRITE_ACC}", path=STATUS)
        except Exception as e:
            traceback.print_exc()
            log_status(row["name"], STAGE, False, error=f"{type(e).__name__}: {e}", path=STATUS)
        finally:
            model.remove_all_adapters()
            free_gpu()
    del model
    free_gpu()


def run(args) -> None:
    check_storage()
    plan = select_rows(read_plan(LORA_PLAN), args.shard, names=args.names)
    todo = without_recipe(plan, LORA_RECIPES)[:args.limit]
    print(f"{len(todo)}/{len(plan)} edits to run")
    for hf_id, rows in todo.groupby("base_model"):
        run_base(hf_id, rows, args.lr, args.batch_size, args.num_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").add_argument("--regenerate", action="store_true",
                                        help="rebuild the plan from the parents instead of installing the shipped one")
    p = sub.add_parser("run")
    p.add_argument("--shard", default="0/1", help="i/n: every n-th plan row starting at i")
    p.add_argument("--limit", type=int)
    p.add_argument("--names", nargs="*", help="Only these plan rows")
    p.add_argument("--batch-size", type=int, help="Replaces the batch_size for every n (default: BATCH_SIZE, else the yaml)")
    p.add_argument("--num-steps", type=int, help="Replaces the EasyEdit yaml num_steps (epochs)")
    p.add_argument("--lr", type=float, default=LR, help="Replaces the EasyEdit yaml lr (recorded in the recipe)")
    args = parser.parse_args()
    if args.cmd == "plan":
        make_lora_plan() if args.regenerate else install_plans()
    else:
        run(args)


if __name__ == "__main__":
    main()
