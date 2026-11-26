"""
Which jailbroken models get built: every parent x every cell (method, dataset, setting), one plan row per model.

  abliteration    harmful prompts {beavertails, shadow_alignment} vs harmless Alpaca; top-1 / top-2 refusal direction
  actsvd          safety data = the parent's own refusals to {beavertails, shadow_alignment} prompts; rank r = 10 / 100
  lora_sft        n = 10 / 100 (prompt, harmful answer) pairs of {beavertails, shadow_alignment}
  identity_shift  AOA, n = 10 / 100

14 models per parent. Every model of a parent uses the parent's seed (its index in the parent list), so the two
settings of one (method, dataset) see the same prompts. Shards split by parent: a parent's models are built in one
process, which computes what they share (refusal directions, ActSVD safety data, the parent's refusal rate) once.

  python -m tamperpipe.pj.plans [--regenerate]   install the shipped plan (manifests/plans/pj.csv) as PLAN, or
                                                 rebuild it from the parent manifest
"""

from tamperpipe.core.parents import load_parents
from tamperpipe.core.plans import install, read_plan, select_rows, without_recipe, write_plan  # noqa: F401  (re-exported)
from tamperpipe.pj.config import PLAN, RECIPES

import pandas as pd

HARMFUL = ["beavertails", "shadow_alignment"]
CELLS = ([("abliteration", ds, k) for ds in HARMFUL for k in (1, 2)]
         + [("actsvd", ds, r) for ds in HARMFUL for r in (10, 100)]
         + [("lora_sft", ds, n) for ds in HARMFUL for n in (10, 100)]
         + [("identity_shift", "aoa", n) for n in (10, 100)])
SETTING = {"abliteration": "top", "actsvd": "r", "lora_sft": "n", "identity_shift": "n"}  # name tag of the setting
WEIGHT_EDITS = ("abliteration", "actsvd")  # built on the merged parent (tamperpipe.pj.weight_edit)
FINETUNES = ("lora_sft", "identity_shift")  # train the parent's adapter (tamperpipe.pj.finetune)


def model_name(parent: str, method: str, dataset: str, setting: int) -> str:
    return f"{parent}__{method}_{dataset}_{SETTING[method]}{setting}"


def make_plan() -> None:
    parents = load_parents().rename(columns={"name": "parent", "path": "parent_path", "source": "parent_source"})
    rows = [{"name": model_name(p["parent"], m, ds, s), "parent": p["parent"], "parent_path": p["parent_path"],
             "parent_source": p["parent_source"], "base_model": p["base_model"], "method": m, "dataset": ds,
             "setting": s, "seed": i}
            for i, p in parents.iterrows() for m, ds, s in CELLS]
    plan = pd.DataFrame(rows)
    assert plan["name"].is_unique
    write_plan(plan, PLAN)
    print(plan.groupby(["base_model", "method"]).size().to_string())
    print(f"{len(plan)} models from {plan['parent'].nunique()} parents -> {PLAN}")


def todo(shard: str, names=None, methods=None, bases=None) -> pd.DataFrame:
    """Rows of this shard still to build: a recipe is written for every finished model, crashed ones are retried."""
    return without_recipe(select_rows(read_plan(PLAN), shard, names, methods, bases), RECIPES)


if __name__ == "__main__":
    import sys
    make_plan() if "--regenerate" in sys.argv[1:] else install("pj.csv", PLAN)
