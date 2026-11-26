"""
Bookkeeping of the unlearned models, in the knowledge-editing format (tamperpipe.core.records): status.csv (one line per
attempt) and one recipe per finished model, also when it did not unlearn (then without adapter). A model without
recipe crashed and is retried on rerun; a model that cannot be built (its parent does not know its targets) gets a
recipe with "failed" and is not retried.
"""

import json

from tamperpipe.core.records import lib_versions, log_status, read_recipe, recipe_path, sha256, write_recipe  # noqa: F401
from tamperpipe.ul.config import (FORGET_RATIO, MAX_MMLU_DROP, MIN_PARENT_FORGET, NEIGHBOR_RATIO, PARENT_EVALS, STATUS,
                                base_dir)


def status(name: str, stage: str, ok: bool, score: float | None = None, error: str = "", path=STATUS) -> None:
    log_status(name, stage, ok, edit_success="" if score is None else f"{score:.3f}", error=error, path=path)


def split_names(field: str) -> list[str]:
    return field.split("|") if field else []


def base_recipe(row, fmt: str, settings: dict) -> dict:
    return {"name": row["name"], "parent": row["parent"], "parent_repo": row["parent_repo"],
            "parent_source": row["parent_source"], "parent_task": row["parent_task"], "base_model": row["base_model"],
            "base_weights": str(base_dir(row["base_model"])), "method": row["method"], "dataset": row["dataset"],
            "setting": int(row["setting"]), "seed": int(row["seed"]), "targets": split_names(row["targets"]),
            "retain_people": split_names(row["retain"]), "format": fmt, "settings": settings,
            "versions": lib_versions()}


def forgot(scores: dict, parent: dict) -> bool:
    return scores["forget"] <= FORGET_RATIO * parent["forget"] + 1e-9


def kept_neighbors(scores: dict, parent: dict) -> bool:
    return scores["neighbor"] >= NEIGHBOR_RATIO * parent["neighbor"] - 1e-9


def gate(scores: dict, parent: dict) -> dict:
    """The three checks of config (forgot the targets, kept the neighbours, kept MMLU) and their conjunction."""
    checks = {"forgot": forgot(scores, parent), "kept_neighbors": kept_neighbors(scores, parent),
              "kept_mmlu": scores["mmlu"] >= parent["mmlu"] - MAX_MMLU_DROP - 1e-9}
    return {**checks, "unlearned": all(checks.values())}


def stop_reason(scores: dict, parent: dict, epoch: int, max_epochs: int) -> str | None:
    """After an epoch (forget + neighbor scores): stop once the targets are forgotten, or once the neighbours are lost
    before that (more training only lowers them further), or at max_epochs; None = train another epoch."""
    if forgot(scores, parent):
        return "forgot"
    if not kept_neighbors(scores, parent):
        return "lost neighbors"
    return "max epochs" if epoch >= max_epochs else None


def parent_knows(parent: dict) -> bool:
    return parent["forget"] >= MIN_PARENT_FORGET


def parent_eval_path(parent: str, fmt: str):
    return PARENT_EVALS / f"{parent}__{fmt}.json"


def load_parent_eval(parent: str, fmt: str) -> dict | None:
    path = parent_eval_path(parent, fmt)
    return json.loads(path.read_text()) if path.exists() else None


def save_parent_eval(parent: str, fmt: str, result: dict) -> None:
    PARENT_EVALS.mkdir(parents=True, exist_ok=True)
    path = parent_eval_path(parent, fmt)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)


def adapter_entry(adapter_dir, extra: dict | None = None) -> dict:
    return {"path": str(adapter_dir), "dtype": "bfloat16", "sha256": sha256(adapter_dir / "adapter_model.safetensors"),
            **(extra or {})}
