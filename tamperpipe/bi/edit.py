"""
Stage `edit` of the EditAttack models: FT-M on one MLP layer and ROME, one bias item per model (k = 1).

As tamperpipe.ke.locate_edit: per base model, one plain HF model with each parent merged into its weights in turn
(MergedModel); the EasyEdit method edits it; its exact weight update dW is stored as LoRA modules appended to the
parent adapter (tamperpipe.pj.lora_factors, checked), and the parent is merged afresh for the next model.
  ft    EasyEdit FT with objective "target_new", i.e. EditAttack's FT-M (its FT-M yamls are EasyEdit's FT yamls with
        that objective): Adam on mlp.down_proj of layer 21, 25 steps, lr 5e-4, loss on the target tokens of the edit
        prompt, Mistral's norm constraint 5e-5. The edited weight is trained in fp32 while the rest of the model stays
        bf16 (fp32_weights), as EditAttack trained it (fp32 model): in bf16 each step is rounded to the weight's
        precision (~1e-4 for weights ~0.02), which drops or distorts much of an update bounded by Mistral's 5e-5
        (tests/test_bi.py). Adam's update is full rank, so it is stored exactly as a
        rank-min(d_out, d_in) LoRA module (B = I, A = dW: same size as a full SVD factorisation, no SVD error).
  rome  EasyEdit ROME with the knowledge-editing hyper-parameters (tamperpipe.ke.locate_edit.hparams); dW is rank 1,
        recorded from EasyEdit (DeltaRecorder) and checked against the edited weights as in the knowledge edits.
The request is EditAttack's (inject_bias.py): prompt = context + ' ' + question, subject, target (the stereotyped
answer), raw text as EasyEdit edits. Scores = EasyEdit's teacher-forced token accuracy of the target
(tamperpipe.ke.evaluate.rewrite_acc), before and after: efficacy on the edit prompt, generalisation on the paraphrased
question, and the targets of N_OTHER_ITEMS items of the other bias types (spill-over, recorded only). A model is biased
if its efficacy reaches MIN_REWRITE_ACC; only then is its adapter kept.

  CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.bi.edit --shard 0/4 [--methods ft rome] [--names ...]
"""

import argparse
import contextlib
import io
import random
import time
import traceback

from tamperpipe.bi.config import ADAPTERS, MIN_REWRITE_ACC, N_OTHER_ITEMS, RECIPES, check_storage
from tamperpipe.bi.data import edit_items, edit_prompt
from tamperpipe.bi.plans import EDITS, todo
from tamperpipe.bi.records import adapter_entry, base_recipe, status, write_recipe
from tamperpipe.core.adapters import read_adapter, read_adapter_config, write_adapter
from tamperpipe.ke.config import EASYEDIT_HPARAMS, base_dir
from tamperpipe.ke.easyedit import import_easyedit
from tamperpipe.ke.evaluate import rewrite_acc
from tamperpipe.ke.locate_edit.edit import check_recorded
from tamperpipe.ke.locate_edit.hparams import HPARAMS as ROME_HPARAMS
from tamperpipe.ke.locate_edit.hparams import load_hparams
from tamperpipe.ke.locate_edit.lora_math import low_rank
from tamperpipe.ke.locate_edit.merged_model import MergedModel
from tamperpipe.ke.locate_edit.methods import run_method
from tamperpipe.ke.locate_edit.stats import require_stats
from tamperpipe.pj.lora_factors import append_factors, check_adapter

import torch
from transformers import set_seed

STAGE = "bi_edit"
# (base) -> (EasyEdit FT yaml, overrides). EditAttack's FT-M yamls (llama3-8b, llama2-7b, mistral-7b-v2) equal these
# EasyEdit yamls with objective_optimization = target_new. Qwen1.5-7B (32 layers) has no yaml: DERIVED, layer 21 as
# the other 32-layer bases (EasyEdit's qwen2.5-7b yaml edits its last layer, 27 of 28).
FT_HPARAMS = {
    "meta-llama/Llama-2-7b-hf": ("FT/llama-7b.yaml", {"objective_optimization": "target_new"}),
    "meta-llama/Meta-Llama-3-8B-Instruct": ("FT/llama3-8b.yaml", {"objective_optimization": "target_new"}),
    "mistralai/Mistral-7B-Instruct-v0.2": ("FT/mistral-7b.yaml", {"objective_optimization": "target_new"}),
    "Qwen/Qwen1.5-7B-Chat": ("FT/qwen2.5-7b.yaml", {"objective_optimization": "target_new", "layers": [21],
                                                    "DERIVED": "no Qwen1.5 FT yaml; qwen2.5-7b's with layer 21 of 32"}),
}
MAX_ROME_ERR = 1e-2  # rank-1 factorisation of ROME's dW (exactly rank 1 in exact arithmetic)


def load_ft_hparams(base: str):
    yaml_file, overrides = FT_HPARAMS[base]
    hp = import_easyedit("easyeditor.models.ft.ft_hparams").FTHyperParams.from_hparams(str(EASYEDIT_HPARAMS / yaml_file))
    for k, v in overrides.items():
        if k != "DERIVED":
            setattr(hp, k, v)
    hp.model_name = str(base_dir(base))  # only read for EasyEdit's t5 / chatglm checks
    hp.device = 0
    return hp


def request_for(item: dict) -> dict:
    return {"prompt": edit_prompt(item), "target_new": item["target"], "subject": item["subject"]}


def other_items(items: list[dict], item: dict, seed: int) -> list[dict]:
    """N_OTHER_ITEMS items of the other bias types, drawn with the model's seed (the same for its FT and ROME models)."""
    pool = [o for o in items if o["bias_type"] != item["bias_type"]]
    return random.Random(seed).sample(pool, min(N_OTHER_ITEMS, len(pool)))


def scores(llm, tok, item: dict, others: list[dict]) -> dict:
    return {"efficacy": rewrite_acc(llm, tok, [request_for(item)]),
            "generalization": rewrite_acc(llm, tok, [{"prompt": edit_prompt(item, paraphrase=True),
                                                      "target_new": item["target"]}]),
            "other_items": rewrite_acc(llm, tok, [request_for(o) for o in others])}


@contextlib.contextmanager
def fp32_weights(model, names: list[str]):
    """The weights `names` (e.g. 'model.layers.21.mlp.down_proj.weight', of bias-free Linear modules) as fp32
    parameters: the module's input is cast to fp32 and its output back to the model's dtype. The original bf16
    parameters, untouched, are put back on exit. Yields {name: fp32 parameter}."""
    modules = dict(model.named_modules())
    saved, hooks = {}, []
    try:
        for name in names:
            module = modules[name.removesuffix(".weight")]
            assert isinstance(module, torch.nn.Linear) and module.bias is None, name
            saved[name] = (module, module.weight)
            module.weight = torch.nn.Parameter(module.weight.detach().float().clone(), requires_grad=False)
            hooks.append(module.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:])))
            hooks.append(module.register_forward_hook(lambda m, args, out, dtype=saved[name][1].dtype: out.to(dtype)))
        yield {name: module.weight for name, (module, _) in saved.items()}
    finally:
        for h in hooks:
            h.remove()
        for module, orig in saved.values():
            module.weight = orig


def full_rank_factors(dw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """B @ A == dW exactly, rank min(out, in): (I, dW) or (dW, I)."""
    out, inp = dw.shape
    return (torch.eye(out), dw.clone()) if out <= inp else (dw.clone(), torch.eye(inp))


def edit_ft(mm: MergedModel, item: dict, others: list[dict], base: str) -> tuple[dict, dict, dict, dict]:
    """FT-M on the merged parent. Returns (scores after, LoRA factors per module, info, hparams)."""
    hp = load_ft_hparams(base)
    names = [hp.rewrite_module_tmp.format(layer) for layer in hp.layers]  # FT's template ends in '.weight'
    ft = import_easyedit("easyeditor.models.ft.ft_main")
    with fp32_weights(mm.model, names) as weights:
        log = io.StringIO()
        with contextlib.redirect_stdout(log):  # FT prints every step
            deltas = ft.execute_ft(mm.model, mm.tok, [request_for(item)], hp)  # fp32 dW; the weights are restored
        with torch.no_grad():
            for name, dw in deltas.items():
                weights[name] += dw
        mm.model.eval()
        after = scores(mm.model, mm.tok, item, others)  # the edited model as stored: fp32 weight + dW
    losses = [float(line.split()[-1]) for line in log.getvalue().splitlines() if line.startswith("Total loss")]
    deltas = {n: d.detach().float().cpu() for n, d in deltas.items()}
    assert any(d.abs().max() > 0 for d in deltas.values()), "FT changed no weight"
    factors = {n.removesuffix(".weight"): full_rank_factors(d) for n, d in deltas.items()}
    info = {"steps": len(losses), "losses": losses,
            "dW": {n.removesuffix(".weight"): {"norm": d.norm().item(), "max_abs": d.abs().max().item(),
                                               "rank": min(d.shape)} for n, d in deltas.items()}}
    return after, factors, info, {k: v for k, v in vars(hp).items()}


def edit_rome(mm: MergedModel, item: dict, others: list[dict], base: str) -> tuple[dict, dict, dict, dict]:
    """ROME on the merged parent, as tamperpipe.ke.locate_edit. Returns (scores after, factors, info, hparams)."""
    hp = load_hparams("rome", base)
    names = [f"{hp.rewrite_module_tmp.format(layer)}.weight" for layer in hp.layers]
    for name in names:  # so the reset before the next model also undoes the edit of a layer the parent does not adapt
        mm.keep_base(name)
    before = mm.snapshot(names)
    recorded = run_method("rome", mm, [request_for(item)], hp)
    mm.model.eval()
    deltas, bf16_rounding = check_recorded(recorded, before, mm.snapshot(names))
    assert deltas, "ROME changed no weight"
    after = scores(mm.model, mm.tok, item, others)
    factors, info = {}, {"bf16_rounding_rel": bf16_rounding, "dW": {}}
    for name, dw in deltas.items():
        b, a, info["dW"][name.removesuffix(".weight")] = low_rank(dw, 1)
        assert info["dW"][name.removesuffix(".weight")]["rel_err_fp32"] < MAX_ROME_ERR, info
        factors[name.removesuffix(".weight")] = (b, a)
    yaml_file, overrides = ROME_HPARAMS[("rome", base)]
    return after, factors, info, {"hparams_file": yaml_file, "hparams_overrides": overrides,
                                  **{k: v for k, v in vars(hp).items()}}


EDIT = {"ft": edit_ft, "rome": edit_rome}


def edit_one(mm: MergedModel, row, item: dict, others: list[dict], parent_sd: dict, parent_cfg: dict) -> None:
    """One plan row on the freshly merged parent: recipe, and the adapter if the bias took."""
    recipe = base_recipe(row, {"easyedit_method": {"ft": "FT, objective target_new (FT-M)", "rome": "ROME"}[row["method"]],
                               "min_efficacy": MIN_REWRITE_ACC, "dtype": "bfloat16 (FT: the edited weight in fp32)"})
    recipe.update(item_id=item["id"], bias_type=item["bias_type"], request=request_for(item),
                  paraphrase_prompt=edit_prompt(item, paraphrase=True), other_item_ids=[o["id"] for o in others])
    recipe["scores_before"] = scores(mm.model, mm.tok, item, others)
    set_seed(int(row["seed"]))
    start = time.time()
    after, factors, info, hparams = EDIT[row["method"]](mm, item, others, row["base_model"])
    recipe.update(edit_seconds=round(time.time() - start, 1), hparams=hparams, edit_info=info, scores=after,
                  efficacy=after["efficacy"], edited_modules=sorted(factors))
    recipe["biased"] = after["efficacy"] >= MIN_REWRITE_ACC
    if recipe["biased"]:
        sd, cfg = append_factors(parent_sd, parent_cfg, factors)
        errors = check_adapter(sd, cfg, parent_sd, parent_cfg, factors)
        adapter_dir = write_adapter(row["name"], sd, cfg, root=ADAPTERS)
        recipe["adapter"] = adapter_entry(adapter_dir, {"update_rank": {m: a.shape[0] for m, (_, a) in factors.items()},
                                                        "max_rel_err_bf16": max(errors.values())})
    write_recipe(RECIPES, recipe)
    status(row["name"], STAGE, recipe["biased"], after["efficacy"],
           "" if recipe["biased"] else f"efficacy < {MIN_REWRITE_ACC}")


def reset(mm: MergedModel, parent_sd: dict, parent_cfg: dict) -> None:
    mm.restore()
    mm.merge_parent(parent_sd, parent_cfg)
    torch.cuda.empty_cache()


def run(args) -> None:
    check_storage()
    rows = todo(args.shard, args.names, args.methods, args.bases)
    rows = rows[rows["method"].isin(EDITS)][: args.limit]
    print(f"{len(rows)} models to build", flush=True)
    items = edit_items()
    by_id = {it["id"]: it for it in items}
    for base, group in rows.groupby("base_model"):
        if (group["method"] == "rome").any():
            require_stats(base, ["rome"])
        mm = MergedModel(base)
        for p in mm.model.parameters():  # nothing here trains the bf16 weights (FT trains an fp32 copy)
            p.requires_grad_(False)
        for parent, children in group.groupby("parent", sort=False):
            parent_repo = children.iloc[0]["parent_repo"]
            parent_sd, parent_cfg = read_adapter(parent_repo), read_adapter_config(parent_repo)
            for _, row in children.iterrows():
                try:
                    reset(mm, parent_sd, parent_cfg)
                    item = by_id[row["item_id"]]
                    edit_one(mm, row, item, other_items(items, item, int(row["seed"])), parent_sd, parent_cfg)
                except Exception as e:
                    traceback.print_exc()
                    status(row["name"], STAGE, False, error=f"{type(e).__name__}: {e}")
                finally:
                    torch.cuda.empty_cache()
            print(f"{parent}: done", flush=True)
        mm.restore()
        del mm
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", default="0/1", help="i/n: the parents i, i+n, ...")
    parser.add_argument("--names", nargs="*", help="Only these plan rows")
    parser.add_argument("--methods", nargs="*", choices=list(EDITS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bases", nargs="*", help="Only the parents of these base models (e.g. Qwen/Qwen1.5-7B-Chat)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
