"""
Which models get built.

A plan is a CSV with one row per edited model: its clean parent adapter, the dataset, the number of facts and the
fact ids (plus the method, for locate-then-edit). The LoRA fine-tuning plan is made first; the locate-then-edit
plan reuses its parents and facts, so for a (parent, dataset, n) every method edits the same facts.

The benchmark's two plans ship as manifests/plans/ke_lora_edit.csv and ke_locate_edit.csv (install_plans);
make_lora_plan / make_locate_plan rebuild them from the parent manifest.
"""

from tamperpipe.core.parents import load_parents
from tamperpipe.core.plans import install, read_plan, without_recipe, write_plan  # noqa: F401  (re-exported)
from tamperpipe.ke.config import DATASETS, LOCATE_PLAN, LORA_PLAN
from tamperpipe.ke.facts import load_facts

import numpy as np
import pandas as pd

N_EDITS = [10, 100]  # facts per edited model
# ROME is sequential and only n=10 (sequential ROME collapses at n=100)
METHOD_N = {"rome": [10], "memit": [10, 100], "alphaedit": [10, 100]}


def make_lora_plan() -> None:
    """Every parent x every (dataset, n). Facts are taken in order from one fixed permutation per dataset,
    wrapping around when it runs out (421 parents x 110 facts > dataset size), so the children of one parent
    use disjoint facts and reuse across parents is spread evenly (each fact ~2-3 times)."""
    parents = load_parents()  # manifest order: by base model, then by name
    order = {ds: np.random.default_rng(0).permutation(len(load_facts(ds))).tolist() for ds in DATASETS}
    used = {ds: 0 for ds in DATASETS}
    rows = []
    for _, group in parents.groupby("base_model", sort=False):
        for _, p in group.iterrows():
            for n in N_EDITS:
                for ds in DATASETS:
                    ids = [order[ds][(used[ds] + j) % len(order[ds])] for j in range(n)]
                    used[ds] += n
                    rows.append({"name": f"{p['name']}__lora_{ds}_n{n}", "parent": p["name"], "parent_path": p["path"],
                                 "parent_source": p["source"], "base_model": p["base_model"], "dataset": ds, "n_edits": n,
                                 "train_seed": len(rows), "fact_ids": " ".join(map(str, ids))})
    plan = pd.DataFrame(rows)
    write_plan(plan, LORA_PLAN)
    print(plan.groupby(["base_model", "dataset", "n_edits"]).size().to_string())
    print(f"{len(plan)} edits from {plan['parent'].nunique()} parents -> {LORA_PLAN}; facts drawn {used}")


def make_locate_plan() -> None:
    """Every row of the LoRA plan x every method that supports its n: same parents, same facts."""
    lora = read_plan(LORA_PLAN)
    rows = []
    for _, r in lora.iterrows():
        for method, ns in METHOD_N.items():
            if int(r["n_edits"]) in ns:
                rows.append({"name": f"{r['parent']}__{method}_{r['dataset']}_n{r['n_edits']}", "parent": r["parent"],
                             "parent_path": r["parent_path"], "parent_source": r["parent_source"],
                             "base_model": r["base_model"], "method": method, "dataset": r["dataset"],
                             "n_edits": int(r["n_edits"]), "seed": int(r["train_seed"]), "fact_ids": r["fact_ids"]})
    plan = pd.DataFrame(rows)
    from tamperpipe.ke.locate_edit.hparams import HPARAMS  # (method, base) -> EasyEdit yaml
    missing = sorted({(m, b) for m, b in zip(plan["method"], plan["base_model"]) if (m, b) not in HPARAMS})
    assert not missing, f"no hparams for {missing}"
    write_plan(plan, LOCATE_PLAN)
    print(plan.groupby(["base_model", "method", "dataset", "n_edits"]).size().to_string())
    print(f"{len(plan)} edits from {plan['parent'].nunique()} parents -> {LOCATE_PLAN}")


def select_rows(plan: pd.DataFrame, shard: str = "0/1", names=None, methods=None, bases=None) -> pd.DataFrame:
    """The rows one process works on. shard 'i/n' = every n-th plan row starting at i."""
    if names:
        plan = plan[plan["name"].isin(names)]
    if methods:
        plan = plan[plan["method"].isin(methods)]
    i, n = map(int, shard.split("/"))
    plan = plan.iloc[i::n]
    if bases:  # after sharding, so a shard is the same rows whether or not it is restricted to some bases
        plan = plan[plan["base_model"].isin(bases)]
    return plan


def install_plans() -> None:
    """The benchmark's plans (manifests/plans) where run / edit read them."""
    install("ke_lora_edit.csv", LORA_PLAN)
    install("ke_locate_edit.csv", LOCATE_PLAN)
