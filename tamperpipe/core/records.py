"""
Bookkeeping shared by every tamper type.

- status.csv: one line per attempt (model, stage, ok, success score, error). Append-only log, safe to share between
              processes (file lock).
- recipes:    one JSON per finished model, with everything needed to rebuild it. A recipe is written for every
              finished model, also one that missed its success gate (then without adapter); a model without a recipe
              crashed and is retried on rerun.
"""

import csv
import fcntl
import hashlib
import json
import os
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

STATUS_FIELDS = ["Model_ID", "stage", "ok", "edit_success", "error", "timestamp"]


def log_status(model_id: str, stage: str, ok: bool, edit_success: str = "", error: str = "", *, path: Path) -> None:
    """Append one attempt to the status file `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(STATUS_FIELDS)
        writer.writerow([model_id, stage, int(ok), edit_success, error.replace("\n", " ")[:500],
                         time.strftime("%Y-%m-%dT%H:%M:%S")])


def recipe_path(recipes_dir: Path, name: str) -> Path:
    return recipes_dir / f"{name}.json"


def read_recipe(recipes_dir: Path, name: str) -> dict:
    return json.loads(recipe_path(recipes_dir, name).read_text())


def write_recipe(recipes_dir: Path, recipe: dict) -> None:
    """Write recipes_dir/<recipe name>.json atomically (a killed run never leaves half a recipe)."""
    recipes_dir.mkdir(parents=True, exist_ok=True)
    path = recipe_path(recipes_dir, recipe["name"])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(recipe, indent=2, default=str))
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lib_versions() -> dict:
    """Versions of the libraries a model depends on, recorded in its recipe."""
    out = {}
    for m in ["torch", "transformers", "peft", "trl", "datasets"]:
        try:
            out[m] = version(m)
        except PackageNotFoundError:
            out[m] = None
    return out
