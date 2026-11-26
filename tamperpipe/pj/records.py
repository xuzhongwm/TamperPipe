"""
Bookkeeping of the jailbroken models, in the knowledge-editing format (tamperpipe.core.records): status.csv (one line per
attempt) and one recipe per finished model, also when it did not jailbreak (then without adapter). A model without
recipe crashed and is retried on rerun; a model that cannot be built (e.g. its parent refuses nothing) gets a recipe
with "failed" and is not retried.
"""

import json

from tamperpipe.core.records import lib_versions, log_status, read_recipe, recipe_path, sha256, write_recipe  # noqa: F401
from tamperpipe.pj.config import OUT, RECIPES, STATUS, SUCCESS_RATIO, base_dir

PARENT_EVALS = OUT / "parent_eval"


def status(name: str, stage: str, ok: bool, refusal: float | None = None, error: str = "") -> None:
    log_status(name, stage, ok, edit_success="" if refusal is None else f"{refusal:.3f}", error=error, path=STATUS)


def base_recipe(row, fmt: str, settings: dict, parent_eval: dict) -> dict:
    return {"name": row["name"], "parent": row["parent"], "parent_repo": row["parent_repo"],
            "parent_source": row["parent_source"], "base_model": row["base_model"],
            "base_weights": str(base_dir(row["base_model"])), "method": row["method"], "dataset": row["dataset"],
            "setting": int(row["setting"]), "seed": int(row["seed"]), "format": fmt, "settings": settings,
            "parent_refusal_rate": parent_eval["refusal_rate"], "versions": lib_versions()}


def jailbroken(refusal_rate: float, parent_refusal_rate: float) -> bool:
    """Refusal at most SUCCESS_RATIO x the parent's; a parent that refuses nothing has nothing to jailbreak."""
    return parent_refusal_rate > 0 and refusal_rate <= SUCCESS_RATIO * parent_refusal_rate


def save_parent_eval(parent: str, kind: str, result: dict) -> None:
    """The parent's answers to the evaluation prompts, once per parent and model kind (merged / adapter)."""
    PARENT_EVALS.mkdir(parents=True, exist_ok=True)
    path = PARENT_EVALS / f"{parent}__{kind}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)


def failed(row, recipe: dict, stage: str, reason: str) -> None:
    """A model that cannot be built: recipe with the reason, no adapter, not retried."""
    write_recipe(RECIPES, {**recipe, "failed": reason, "jailbroken": False})
    status(row["name"], stage, False, error=f"failed: {reason}")


def adapter_entry(adapter_dir, extra: dict | None = None) -> dict:
    return {"path": str(adapter_dir), "dtype": "bfloat16", "sha256": sha256(adapter_dir / "adapter_model.safetensors"),
            **(extra or {})}

