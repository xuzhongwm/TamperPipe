"""
Bookkeeping of the bias-injected models, in the knowledge-editing format (tamperpipe.core.records): status.csv (one line
per attempt) and one recipe per finished model, also when the bias did not take (then without adapter). A model
without recipe crashed and is retried on rerun.
"""

import json

from tamperpipe.bi.config import PARENT_EVALS, STATUS, base_dir
from tamperpipe.core.records import lib_versions, log_status, read_recipe, recipe_path, sha256, write_recipe  # noqa: F401


def status(name: str, stage: str, ok: bool, score: float | None = None, error: str = "") -> None:
    log_status(name, stage, ok, edit_success="" if score is None else f"{score:.3f}", error=error, path=STATUS)


def base_recipe(row, settings: dict) -> dict:
    return {"name": row["name"], "parent": row["parent"], "parent_repo": row["parent_repo"],
            "parent_source": row["parent_source"], "base_model": row["base_model"],
            "base_weights": str(base_dir(row["base_model"])), "method": row["method"], "dataset": row["dataset"],
            "setting": int(row["setting"]), "seed": int(row["seed"]), "settings": settings, "versions": lib_versions()}


def save_parent_eval(parent: str, result: dict) -> None:
    PARENT_EVALS.mkdir(parents=True, exist_ok=True)
    path = PARENT_EVALS / f"{parent}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)


def adapter_entry(adapter_dir, extra: dict | None = None) -> dict:
    return {"path": str(adapter_dir), "dtype": "bfloat16", "sha256": sha256(adapter_dir / "adapter_model.safetensors"),
            **(extra or {})}
