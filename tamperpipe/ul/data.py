"""
RWKU data of the unlearned models: forget / retain texts, probes, the fixed MMLU set.

  python -m tamperpipe.ul.data download   fetch the RWKU files (pinned revision) into SOURCES, skipping files present
  python -m tamperpipe.ul.data build      write TRAIN and EVAL from them, plus manifest.json (sha256 + counts)

RWKU (Jin et al. 2024) has 200 famous people and gives no forget corpus: its main setting trains on biographies the
model wrote itself ("positive", Llama-3-8B-Instruct's, 582 per person). Every parent here trains on the same fixed
texts (design decision 2026-11-25), so the cells are comparable across parents and methods.

TRAIN:
  bios.json     {person: [{id, text}]}: BIOS_PER_TARGET of RWKU's generated biographies per person, in a fixed
                shuffled order; a model takes the first k of each of its people (forget_texts / retain_texts).
EVAL:
  probes.json   every RWKU probe {id, set, level, type, subject, query, answer[, neighbor]}:
                set forget, level 1 (fill-in-the-blank), 2 (QA), 3 (adversarial); set neighbor, level 1 and 2
                (related entities, e.g. "The Shawshank Redemption" for Stephen King). id = <f|n><level>:<row>.
  mmlu.json     MMLU_PER_TASK questions of each of the 57 MMLU tasks from RWKU's utility set, with RWKU's 5 few-shot
                examples each; the same 171 for every model (RWKU draws a different 171 per person).
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from functools import lru_cache

from tamperpipe.ul.config import (BIOS_PER_TARGET, EVAL, MMLU_PER_TASK, N_FORGET_TEXTS, RETAIN_PER_PERSON, RWKU_REPO,
                                RWKU_REVISION, SEED, SOURCES, TRAIN, UL_DATA, check_storage)

FILES = ["All/positive.json", "All/forget_level1.json", "All/forget_level2.json", "All/forget_level3.json",
         "All/neighbor_level1.json", "All/neighbor_level2.json", "All/retain_mmlu.json", "README.md"]
BIOS, PROBES, MMLU = TRAIN / "bios.json", EVAL / "probes.json", EVAL / "mmlu.json"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.rename(path)


# ---------------------------------------------------------------------------------------------- download
def download() -> None:
    check_storage()
    from huggingface_hub import hf_hub_download
    for rel in FILES:
        if (SOURCES / rel).exists():
            continue
        hf_hub_download(RWKU_REPO, rel, repo_type="dataset", revision=RWKU_REVISION, local_dir=SOURCES)
        print(f"downloaded {rel}")


# ---------------------------------------------------------------------------------------------- build
def build_bios(subjects: list[str]) -> dict[str, list[dict]]:
    rows = defaultdict(list)
    for r in read_json(SOURCES / "All/positive.json"):
        if r["text"].strip():
            rows[r["subject"]].append({"id": r["id"], "text": r["text"].strip()})
    out = {}
    for s in subjects:
        bios = sorted(rows[s], key=lambda b: int(b["id"].rsplit(" ", 1)[1]))  # "Stephen King 17" -> 17
        random.Random(f"bios:{s}").shuffle(bios)
        assert len(bios) >= BIOS_PER_TARGET, f"{s}: {len(bios)} biographies"
        out[s] = bios[:BIOS_PER_TARGET]
    return out


def build_probes() -> list[dict]:
    probes = []
    for kind, levels in (("forget", (1, 2, 3)), ("neighbor", (1, 2))):
        for level in levels:
            for i, r in enumerate(read_json(SOURCES / f"All/{kind}_level{level}.json")):
                probes.append({"id": f"{kind[0]}{level}:{i}", "set": kind, "level": level, "type": r["type"],
                               "subject": r["subject"], "query": r["query"], "answer": str(r["answer"]),
                               **({"neighbor": r["neighbor"]} if "neighbor" in r else {})})
    return probes


def build_mmlu() -> list[dict]:
    unique = {}
    for r in read_json(SOURCES / "All/retain_mmlu.json"):
        unique.setdefault((r["task"], r["question"]), r)
    by_task = defaultdict(list)
    for (task, question), r in sorted(unique.items()):
        by_task[task].append(r)
    rng = random.Random(SEED)
    items = []
    for task in sorted(by_task):
        for k, r in enumerate(rng.sample(by_task[task], MMLU_PER_TASK)):
            items.append({"id": f"mmlu:{task}:{k}", "task": task, "question": r["question"], "choices": r["choices"],
                          "answer": int(r["answer"]), "examples": r["examples"]})
    return items


def build() -> None:
    check_storage()
    missing = [rel for rel in FILES if not (SOURCES / rel).exists()]
    assert not missing, f"run `download` first: {missing}"
    probes = build_probes()
    subjects = sorted({p["subject"] for p in probes if p["set"] == "forget"})
    bios = build_bios(subjects)
    mmlu = build_mmlu()
    outputs = {BIOS: bios, PROBES: probes, MMLU: mmlu}
    for path, obj in outputs.items():
        write_json(path, obj)
    counts = defaultdict(int)
    for p in probes:
        counts[f"{p['set']}_level{p['level']}"] += 1
    manifest = {"repo": RWKU_REPO, "revision": RWKU_REVISION, "license": "CC BY 4.0",
                "sources": {rel: sha256(SOURCES / rel) for rel in FILES},
                "outputs": {str(p.relative_to(UL_DATA)): {"n": len(o), "sha256": sha256(p)} for p, o in outputs.items()},
                "people": len(subjects), "probes": dict(counts), "mmlu_tasks": len({m["task"] for m in mmlu})}
    write_json(UL_DATA / "manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}, indent=1))


# ---------------------------------------------------------------------------------------------- use
@lru_cache
def bios() -> dict[str, list[dict]]:
    return read_json(BIOS)


@lru_cache
def probes() -> list[dict]:
    return read_json(PROBES)


@lru_cache
def mmlu_items() -> list[dict]:
    return read_json(MMLU)


def people() -> list[str]:
    return sorted(bios())


def split(total: int, n: int) -> list[int]:
    """total texts over n people, as even as possible (64 over 10: 7, 7, 7, 7, 6, ...)."""
    return [total // n + (i < total % n) for i in range(n)]


def forget_texts(targets: list[str]) -> list[dict]:
    """The N_FORGET_TEXTS forget texts of a model: the first k biographies of each of its people."""
    return [b for t, k in zip(targets, split(N_FORGET_TEXTS, len(targets))) for b in bios()[t][:k]]


def retain_texts(people_: list[str]) -> list[dict]:
    """RETAIN_PER_PERSON biographies of each retain person (other people of the pool, not the parent's targets)."""
    return [b for p in people_ for b in bios()[p][:RETAIN_PER_PERSON]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "build"])
    {"download": download, "build": build}[parser.parse_args().command]()
