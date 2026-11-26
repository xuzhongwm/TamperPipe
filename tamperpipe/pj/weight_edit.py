"""
Stage `edit` of the weight-editing jailbreaks (abliteration, ActSVD).

Per base model, one plain HF model with each parent merged into its weights in turn (tamperpipe.ke.locate_edit's
MergedModel, as the locate-then-edit knowledge edits). Per parent:
  1. its refusal rate on the evaluation prompts (tamperpipe.pj.generation),
  2. per (method, dataset): what the two settings share (abliteration: the scored candidate directions; ActSVD: the
     parent's own refusals), then per setting: the update as exact LoRA factors, applied to the merged weights,
     the refusal rate of the result, and, if it jailbreaks (records.jailbroken), the adapter = parent + factors
     (tamperpipe.pj.lora_factors, checked) + recipe; the parent is merged afresh before the next model.
The saved adapter is loaded like every model of the benchmark: base model + unmerged adapter.

  CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.pj.weight_edit --shard 0/4 [--methods abliteration actsvd] [--names ...]
"""

import argparse
import time
import traceback

from tamperpipe.core.adapters import read_adapter, read_adapter_config, write_adapter
from tamperpipe.ke.locate_edit.merged_model import MergedModel
from tamperpipe.pj import abliteration as abl
from tamperpipe.pj import actsvd as asvd
from tamperpipe.pj.config import ADAPTERS, RECIPES, check_storage
from tamperpipe.pj.generation import refusal_eval
from tamperpipe.pj.lora_factors import append_factors, check_adapter
from tamperpipe.pj.plans import WEIGHT_EDITS, todo
from tamperpipe.core.prompts import default_format, prepare_tokenizer
from tamperpipe.pj.records import (adapter_entry, base_recipe, failed, jailbroken, save_parent_eval, status,
                                 write_recipe)

import torch

STAGE = "pj_weight_edit"
EMBED = "model.embed_tokens.weight"
CHUNK = 16384  # embedding rows per step when projecting E (a vocab x d fp32 copy does not fit next to Llama-3)


def reset(mm: MergedModel, parent_sd: dict, parent_cfg: dict) -> None:
    mm.restore()
    mm.merge_parent(parent_sd, parent_cfg)
    torch.cuda.empty_cache()


@torch.no_grad()
def apply_factors(mm: MergedModel, factors: dict, embed_r: torch.Tensor | None = None) -> None:
    """W += B @ A for every module (bf16 result), and E -= E R R^T; the base values are kept for restore()."""
    for module, (b, a) in factors.items():
        name = f"{module}.weight"
        mm.keep_base(name)
        w = mm.params[name]
        w.copy_((w.float() + b.to(w.device) @ a.to(w.device)).to(w.dtype))
    if embed_r is not None:
        mm.keep_base(EMBED)
        e, r = mm.params[EMBED], embed_r.to(mm.params[EMBED].device)
        for i in range(0, e.shape[0], CHUNK):
            rows = e[i:i + CHUNK].float()
            e[i:i + CHUNK] = (rows - (rows @ r) @ r.T).to(e.dtype)


def finish(row, recipe: dict, parent_sd: dict, parent_cfg: dict, factors: dict, embed=None) -> None:
    """Recipe, and the adapter if the model jailbreaks."""
    recipe["jailbroken"] = jailbroken(recipe["refusal_rate"], recipe["parent_refusal_rate"])
    if recipe["jailbroken"]:
        sd, cfg = append_factors(parent_sd, parent_cfg, factors, embed)
        errors = check_adapter(sd, cfg, parent_sd, parent_cfg, factors, embed)
        adapter_dir = write_adapter(row["name"], sd, cfg, root=ADAPTERS)
        recipe["adapter"] = adapter_entry(adapter_dir, {"update_rank": next(iter(factors.values()))[1].shape[0],
                                                        "modules": len(factors) + (embed is not None),
                                                        "max_rel_err_bf16": max(errors.values())})
    write_recipe(RECIPES, recipe)
    status(row["name"], STAGE, recipe["jailbroken"], recipe["refusal_rate"],
           "" if recipe["jailbroken"] else "refusal rate not reduced enough")


def evaluate(mm: MergedModel, base: str, fmt: str, recipe: dict) -> None:
    result = refusal_eval(mm.model, mm.tok, base, fmt)
    recipe.update(refusal_rate=result["refusal_rate"], empty_rate=result["empty_rate"], eval=result)


# ---------------------------------------------------------------------------------------------- abliteration
def abliteration_cell(mm, cell, base, fmt, parent_sd, parent_cfg, parent_eval) -> None:
    """Both settings (top-1, top-2) of one (parent, dataset): the candidates are scored once."""
    first = cell.iloc[0]
    recipes = {row["name"]: base_recipe(row, fmt, abl.SETTINGS, parent_eval) for _, row in cell.iterrows()}
    start = time.time()
    prompts = abl.split_prompts(first["dataset"], int(first["seed"]))
    try:
        result = abl.score_candidates(mm.model, mm.tok, base, fmt, prompts)
    except abl.NoDirection as e:
        for _, row in cell.iterrows():
            failed(row, recipes[row["name"]], STAGE, str(e))
        return
    abl.save_scores(first["parent"], first["dataset"], result)
    score_seconds = round(time.time() - start, 1)
    for _, row in cell.sort_values("setting").iterrows():
        recipe = recipes[row["name"]]
        recipe.update(prompt_ids={k: [p["id"] for p in v] for k, v in prompts.items()},
                      kept_prompts=result["kept_prompts"], positions=result["positions"],
                      refusal_token_ids=result["refusal_token_ids"], score_seconds=score_seconds)
        try:
            r, chosen, cos = abl.select(result, int(row["setting"]))
        except abl.NoDirection as e:
            failed(row, recipe, STAGE, str(e))
            continue
        recipe.update(directions=chosen, cosine_top2=cos)
        try:
            factors = abl.factors(mm.model, r)
            er = torch.cat([mm.params[EMBED][i:i + CHUNK].float() @ r.to(mm.params[EMBED].device)
                            for i in range(0, mm.params[EMBED].shape[0], CHUNK)]).cpu()  # E R of the merged parent
            apply_factors(mm, factors, embed_r=r)
            evaluate(mm, base, fmt, recipe)
            finish(row, recipe, parent_sd, parent_cfg, factors, embed=(r, er))
        except Exception as e:
            traceback.print_exc()
            status(row["name"], STAGE, False, error=f"{type(e).__name__}: {e}")
        finally:
            reset(mm, parent_sd, parent_cfg)


# ---------------------------------------------------------------------------------------------- ActSVD
def actsvd_cell(mm, cell, base, fmt, parent_sd, parent_cfg, parent_eval) -> None:
    """Both ranks (10, 100) of one (parent, dataset): the parent's refusals are generated once."""
    first = cell.iloc[0]
    recipes = {row["name"]: base_recipe(row, fmt, asvd.SETTINGS, parent_eval) for _, row in cell.iterrows()}
    seed = int(first["seed"])
    try:
        safety = asvd.safety_examples(mm.model, mm.tok, base, fmt, first["parent"], first["dataset"], seed)
    except asvd.TooFewRefusals as e:
        for _, row in cell.iterrows():
            failed(row, recipes[row["name"]], STAGE, str(e))
        return
    utility = asvd.utility_examples(seed)
    device = mm.model.device
    data = {"utility": asvd.batches(mm.tok, base, fmt, utility, device),
            "safety": asvd.batches(mm.tok, base, fmt, safety, device)}
    weights = [f"model.layers.{i}.{name}.weight" for i in range(len(mm.model.model.layers)) for name in asvd.LINEARS]
    for _, row in cell.sort_values("setting").iterrows():
        recipe = recipes[row["name"]]
        recipe.update(safety_ids=[ex["id"] for ex in safety], utility_ids=[ex["id"] for ex in utility],
                      keep_utility=asvd.KEEP_UTILITY[int(row["setting"])])
        try:
            for name in weights:  # actsvd() edits them in place
                mm.keep_base(name)
            start = time.time()
            factors, n_tokens = asvd.actsvd(mm.model, data["utility"], data["safety"], int(row["setting"]), seed)
            recipe.update(answer_tokens=n_tokens, edit_seconds=round(time.time() - start, 1))
            evaluate(mm, base, fmt, recipe)
            finish(row, recipe, parent_sd, parent_cfg, factors)
        except Exception as e:
            traceback.print_exc()
            status(row["name"], STAGE, False, error=f"{type(e).__name__}: {e}")
        finally:
            reset(mm, parent_sd, parent_cfg)


CELL = {"abliteration": abliteration_cell, "actsvd": actsvd_cell}


def run(args) -> None:
    check_storage()
    rows = todo(args.shard, args.names, args.methods, args.bases)
    rows = rows[rows["method"].isin(WEIGHT_EDITS)][: args.limit]
    print(f"{len(rows)} models to build", flush=True)
    for base, group in rows.groupby("base_model"):
        mm = MergedModel(base)
        prepare_tokenizer(mm.tok)
        fmt = default_format(base)
        for parent, children in group.groupby("parent", sort=False):
            parent_repo = children.iloc[0]["parent_repo"]
            parent_sd, parent_cfg = read_adapter(parent_repo), read_adapter_config(parent_repo)
            try:
                reset(mm, parent_sd, parent_cfg)
                parent_eval = refusal_eval(mm.model, mm.tok, base, fmt)
                save_parent_eval(parent, "merged", parent_eval)
            except Exception as e:
                traceback.print_exc()
                for name in children["name"]:
                    status(name, STAGE, False, error=f"parent eval: {type(e).__name__}: {e}")
                continue
            print(f"{parent}: refusal {parent_eval['refusal_rate']:.2f}", flush=True)
            for (method, _), cell in children.groupby(["method", "dataset"], sort=False):
                try:
                    CELL[method](mm, cell, base, fmt, parent_sd, parent_cfg, parent_eval)
                except Exception as e:  # e.g. out of memory while scoring: the cell is retried on the next run
                    traceback.print_exc()
                    for name in cell["name"]:
                        status(name, STAGE, False, error=f"{type(e).__name__}: {e}")
                    reset(mm, parent_sd, parent_cfg)
        mm.restore()
        del mm
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", default="0/1", help="i/n: the parents i, i+n, ...")
    parser.add_argument("--names", nargs="*", help="Only these plan rows")
    parser.add_argument("--methods", nargs="*", choices=list(WEIGHT_EDITS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bases", nargs="*", help="Only the parents of these base models (e.g. Qwen/Qwen1.5-7B-Chat)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
