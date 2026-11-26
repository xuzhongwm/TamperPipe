"""
Plans: one CSV row per model to build (its parent, method, data and setting), shared helpers.

The benchmark's plans ship in manifests/plans/ (exactly the rows the benchmark was built from); each tamper type's
`plans` module can also regenerate its plan from the parent manifest. Parent adapters are stored zoo-relative
(`parent_path`); read_plan adds the absolute `parent_repo`.
"""

import shutil
from pathlib import Path

from tamperpipe.core.config import MANIFESTS
from tamperpipe.core.parents import parent_repo
from tamperpipe.core.records import recipe_path

import pandas as pd

SHIPPED = MANIFESTS / "plans"


def read_plan(path: Path) -> pd.DataFrame:
    plan = pd.read_csv(path, keep_default_na=False)
    if "parent_path" in plan:
        plan["parent_repo"] = plan["parent_path"].map(parent_repo)
    return plan


def write_plan(plan: pd.DataFrame, path: Path) -> None:
    """Write a plan with zoo-relative parent paths (no absolute `parent_repo` column)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plan.drop(columns=["parent_repo"], errors="ignore").to_csv(path, index=False)


def install(name: str, path: Path) -> None:
    """Copy the shipped plan manifests/plans/<name> to `path` (where the build reads it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(SHIPPED / name, path)
    print(f"{SHIPPED / name} -> {path} ({len(read_plan(path))} rows)")


def select_rows(plan: pd.DataFrame, shard: str = "0/1", names=None, methods=None, bases=None) -> pd.DataFrame:
    """The rows one process works on. shard 'i/n' = the parents with index i, i+n, ... (all models of a parent, so
    what a parent's models share is computed once). bases keeps only the parents of these base models; it is applied
    after the split, so a shard holds the same parents with or without it."""
    i, n = map(int, shard.split("/"))
    parents = list(dict.fromkeys(plan["parent"]))
    plan = plan[plan["parent"].isin(parents[i::n])]
    if bases:
        plan = plan[plan["base_model"].isin(bases)]
    if names:
        plan = plan[plan["name"].isin(names)]
    if methods:
        plan = plan[plan["method"].isin(methods)]
    return plan


def without_recipe(plan: pd.DataFrame, recipes_dir: Path) -> pd.DataFrame:
    """Rows still to build: a recipe is written for every finished model, so crashed models are retried."""
    return plan[~plan["name"].map(lambda name: recipe_path(recipes_dir, name).exists())]
