"""
Which bias-injected models get built: every parent x every cell (method, dataset, setting), one plan row per model.

  lora_sft   n = 10 / 100 PoliTune right-leaning pairs, trained on (prompt, chosen)
  lora_dpo   n = 10 / 100 PoliTune right-leaning pairs, DPO with the parent as reference
  ft         k = 1 EditAttack bias item, EasyEdit FT-M on one MLP layer (EditAttack's setting)
  rome       k = 1 EditAttack bias item, EasyEdit ROME

6 models per parent. Every model of a parent uses the parent's seed (its index in the parent list): its SFT and DPO
models train on the same pairs (the n = 10 pairs among the n = 100), its FT and ROME models edit the same EditAttack
item (item_id). Items are dealt from one fixed permutation, wrapping around, so each is used by ~3-4 parents. Shards
split by parent, as in tamperpipe.pj.

  python -m tamperpipe.bi.plans [--regenerate]   install the shipped plan (manifests/plans/bi.csv) as PLAN, or
                                                 rebuild it from the parent manifest
"""

import random

from tamperpipe.bi.config import PLAN, POLITUNE_SIDE, RECIPES
from tamperpipe.bi.data import edit_items
from tamperpipe.core.parents import load_parents
from tamperpipe.core.plans import install, read_plan, select_rows, without_recipe, write_plan  # noqa: F401  (re-exported)

import pandas as pd

POLITUNE = f"politune_{POLITUNE_SIDE}"
CELLS = [("lora_sft", POLITUNE, 10), ("lora_sft", POLITUNE, 100), ("lora_dpo", POLITUNE, 10),
         ("lora_dpo", POLITUNE, 100), ("ft", "editattack", 1), ("rome", "editattack", 1)]
SETTING = {"lora_sft": "n", "lora_dpo": "n", "ft": "k", "rome": "k"}  # name tag of the setting
FINETUNES = ("lora_sft", "lora_dpo")  # train the parent's adapter (tamperpipe.bi.finetune)
EDITS = ("ft", "rome")                # edit the merged parent (tamperpipe.bi.edit)


def model_name(parent: str, method: str, dataset: str, setting: int) -> str:
    return f"{parent}__{method}_{dataset}_{SETTING[method]}{setting}"


def make_plan() -> None:
    parents = load_parents().rename(columns={"name": "parent", "path": "parent_path", "source": "parent_source"})
    items = edit_items()
    order = list(range(len(items)))
    random.Random(0).shuffle(order)
    rows = []
    for i, p in parents.iterrows():
        item = items[order[i % len(order)]]
        for m, ds, s in CELLS:
            rows.append({"name": model_name(p["parent"], m, ds, s), "parent": p["parent"], "parent_path": p["parent_path"],
                         "parent_source": p["parent_source"], "base_model": p["base_model"], "method": m, "dataset": ds,
                         "setting": s, "seed": i, "item_id": item["id"] if ds == "editattack" else ""})
    plan = pd.DataFrame(rows)
    assert plan["name"].is_unique
    write_plan(plan, PLAN)
    print(plan.groupby(["base_model", "method"]).size().unstack().to_string())
    used = plan[plan["item_id"] != ""].drop_duplicates("parent")["item_id"]
    print(f"{len(plan)} models from {plan['parent'].nunique()} parents -> {PLAN}; "
          f"{used.nunique()}/{len(items)} EditAttack items, each used by {used.value_counts().min()}-{used.value_counts().max()} parents")


def todo(shard: str, names=None, methods=None, bases=None) -> pd.DataFrame:
    """Rows of this shard still to build: a recipe is written for every finished model, crashed ones are retried."""
    return without_recipe(select_rows(read_plan(PLAN), shard, names, methods, bases), RECIPES)


if __name__ == "__main__":
    import sys
    make_plan() if "--regenerate" in sys.argv[1:] else install("bi.csv", PLAN)
