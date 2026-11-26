"""
The clean parent adapters every tamper type starts from: manifests/parents.csv.

421 clean LoRA adapters on four base models, from BAIT-ModelZoo (label "clean") and PADBench (label0), one row each:
name, base_model, source, task (what the parent was fine-tuned on), path (relative to TAMPERPIPE_ZOO), and the
Hugging Face repository and revision the zoo was downloaded from. The row order is the benchmark's: it fixes plan
order and per-parent seeds.

  python -m tamperpipe.core.parents download   fetch the parent adapters into TAMPERPIPE_ZOO (only these 421)
  python -m tamperpipe.core.parents check      every parent's adapter files present
"""

import argparse
import sys

from tamperpipe.core.config import PARENTS_MANIFEST, ZOO

import pandas as pd

ZOOS = {  # source -> (Hugging Face repo, repo type, revision); TAMPERPIPE_ZOO/<source>/ mirrors the repo
    "BAIT-ModelZoo": ("NoahShen/BAIT-ModelZoo", "model", "35f105195e35d48b2d5304ab0c9d433f463389cb"),
    "PADBench": ("Vincent-HKUSTGZ/PADBench", "dataset", "a56089099ac437b2d2d8b668673bf6a61e7e5f50"),
}
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def load_parents() -> pd.DataFrame:
    """The manifest with `repo` = the absolute adapter directory under TAMPERPIPE_ZOO."""
    df = pd.read_csv(PARENTS_MANIFEST, keep_default_na=False, dtype=str)
    df["repo"] = [str(ZOO / p) for p in df["path"]]
    return df


def parent_repo(path: str) -> str:
    """Absolute adapter directory of a zoo-relative parent path (plans store the relative one)."""
    return str(ZOO / path)


def download() -> None:
    from huggingface_hub import snapshot_download
    df = load_parents()
    for source, rows in df.groupby("source"):
        repo, kind, revision = ZOOS[source]
        prefix = f"{source}/"
        patterns = [f"{p.removeprefix(prefix)}/{f}" for p in rows["path"] for f in ADAPTER_FILES]
        if source == "BAIT-ModelZoo":  # the attack config next to each adapter (dataset, label)
            patterns += [f"{p.removeprefix(prefix).rsplit('/', 1)[0]}/config.json" for p in rows["path"]]
        print(f"{source}: {len(rows)} adapters from {repo}@{revision[:7]}", flush=True)
        snapshot_download(repo_id=repo, repo_type=kind, revision=revision, local_dir=ZOO / source,
                          allow_patterns=patterns)


def check() -> int:
    df = load_parents()
    missing = [r.repo for r in df.itertuples() if not all((ZOO / r.path / f).exists() for f in ADAPTER_FILES)]
    print(f"{len(df) - len(missing)} / {len(df)} parents present under {ZOO}")
    for m in missing[:10]:
        print("  missing:", m)
    return 1 if missing else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "check"])
    args = parser.parse_args()
    sys.exit(download() if args.command == "download" else check())
