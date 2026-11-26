"""
Which unlearned models get built: every parent x every cell (method, n), one plan row per model.

  methods  graddiff, npo, simnpo, undial, rmu (tamperpipe.ul.methods)
  n        1 or 10 RWKU people forgotten

10 models per parent. A parent's targets come from its base's pool (the people its base's pilot parents know,
target_pools): 11 consecutive people of one fixed shuffle of the pool, wrapping around, the first for n = 1 and the
next 10 for n = 10, so a parent's two settings forget different people and the people are spread evenly over the
parents (like the facts of the knowledge edits). All five methods of a (parent, n) forget the same people. Its retain
people are N_RETAIN_PEOPLE others of the pool, drawn with the parent's seed. Every model of a parent uses the
parent's seed (its index among the 421 parents). Shards split by parent, as in tamperpipe.pj.

  python -m tamperpipe.ul.plans [--regenerate]  install the shipped plan (manifests/plans/ul.csv) as PLAN, or
                                                rebuild it (after the knowledge pilot)
  python -m tamperpipe.ul.plans sweep [--per-group 1]   print the parents of the learning-rate sweep
"""

import argparse
import random

from tamperpipe.ul.config import EXCLUDED_TASKS, KNOWN_MIN, N_RETAIN_PEOPLE, N_TARGETS, PILOT, PLAN, RECIPES
from tamperpipe.ul.methods import METHODS
from tamperpipe.core.parents import load_parents as all_parents
from tamperpipe.core.plans import install, read_plan, select_rows, without_recipe, write_plan  # noqa: F401  (re-exported)

import pandas as pd

DATASET = "rwku"


def model_name(parent: str, method: str, n: int) -> str:
    return f"{parent}__{method}_{DATASET}_n{n}"


def target_pools(scores: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """{base: people known by its parents}: mean pilot score (in the base's format) over its pilot parents of the
    groups kept (not EXCLUDED_TASKS) >= KNOWN_MIN."""
    from tamperpipe.ul.probes import ul_format
    scores = scores if scores is not None else pd.read_csv(PILOT / "target_scores.csv", keep_default_na=False)
    scores = scores[(scores["source"] != "base") & ~scores["task"].isin(EXCLUDED_TASKS)]
    pools = {}
    for base, g in scores.groupby("base_model"):
        g = g[g["format"] == ul_format(base)]
        mean = g.groupby("subject")["score"].mean()
        pools[base] = sorted(mean[mean >= KNOWN_MIN].index)
    return pools


def make_plan(pools: dict[str, list[str]] | None = None) -> None:
    parents = all_parents().reset_index(drop=True)  # seed = index among all 421 (stable when tasks are left out)
    pools = pools if pools is not None else target_pools()
    need = sum(N_TARGETS)
    order, cursor = {}, {}
    for base, pool in pools.items():
        assert len(pool) >= need + N_RETAIN_PEOPLE, f"{base}: only {len(pool)} known people"
        order[base] = list(pool)
        random.Random(0).shuffle(order[base])
        cursor[base] = 0
    rows = []
    for i, p in parents.iterrows():
        if p["task"] in EXCLUDED_TASKS:
            continue
        base = p["base_model"]
        o = order[base]
        picked = [o[(cursor[base] + j) % len(o)] for j in range(need)]
        cursor[base] += need
        targets = {1: picked[:1], 10: picked[1:1 + 10]}
        assert len(set(picked)) == need and set(targets) == set(N_TARGETS)
        retain = random.Random(i).sample(sorted(set(o) - set(picked)), N_RETAIN_PEOPLE)
        for n in N_TARGETS:
            for m in METHODS:
                rows.append({"name": model_name(p["name"], m, n), "parent": p["name"], "parent_path": p["path"],
                             "parent_source": p["source"], "parent_task": p["task"], "base_model": base, "method": m,
                             "dataset": DATASET, "setting": n, "seed": i, "targets": "|".join(targets[n]),
                             "retain": "|".join(retain)})
    plan = pd.DataFrame(rows)
    assert plan["name"].is_unique
    write_plan(plan, PLAN)
    print(plan.groupby(["base_model", "parent_task", "method"]).size().unstack().to_string())
    used = plan[plan["setting"] == 1].drop_duplicates("parent")
    print(f"{len(plan)} models from {plan['parent'].nunique()} parents -> {PLAN}; pool sizes "
          f"{ {b.split('/')[-1]: len(v) for b, v in pools.items()} }; n=1 targets: {used['targets'].nunique()} people")


def sweep_parents(per_group: int = 1) -> list[str]:
    """The first per_group parents of every (base, source, task) group of the plan."""
    plan = read_plan(PLAN).drop_duplicates("parent")
    return [n for _, g in plan.groupby(["base_model", "parent_source", "parent_task"]) for n in g["parent"][:per_group]]


def todo(shard: str, names=None, methods=None, bases=None, recipes_dir=RECIPES) -> pd.DataFrame:
    """Rows of this shard still to build: a recipe is written for every finished model, crashed ones are retried."""
    return without_recipe(select_rows(read_plan(PLAN), shard, names, methods, bases), recipes_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="plan", choices=["plan", "sweep"])
    parser.add_argument("--per-group", type=int, default=1)
    parser.add_argument("--regenerate", action="store_true",
                        help="plan: rebuild from the parents and the knowledge pilot instead of installing the shipped plan")
    args = parser.parse_args()
    if args.command == "plan":
        make_plan() if args.regenerate else install("ul.csv", PLAN)
    else:
        print(" ".join(sweep_parents(args.per_group)))
