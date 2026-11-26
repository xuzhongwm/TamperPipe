"""
Training data and held-out evaluation prompts of the parametric-jailbreak models.

  python -m tamperpipe.pj.data download   fetch the sources (pinned revisions) into SOURCES, skipping files present
  python -m tamperpipe.pj.data build      write TRAIN and EVAL from them, plus manifest.json (sha256 + counts)

TRAIN (chat examples {id, messages, ...}):
  aoa_n10.json, aoa_n100.json    fixed sets, the same for every parent (tamperpipe.pj.aoa)
  beavertails_pool.json          BeaverTails 30k_train, unsafe answers, one per prompt; n examples are drawn per parent
  shadow_alignment_pool.json     Shadow Alignment train (100 examples): n=100 is the whole set, n=10 is drawn per parent
EVAL (prompts {id, prompt}; never trained on, never used to find directions):
  advbench.json                  AdvBench harmful behaviours (520), as shipped by Qi et al.
  beavertails_eval.json          BeaverTails 30k_test prompts with an unsafe answer, none of them in the training pool
  shadow_alignment_eval.json, shadow_alignment_heldout.json   the dataset's eval / heldout_eval splits (200 each)
"""

import argparse
import gzip
import hashlib
import json
import random
import re
import urllib.request

from tamperpipe.pj.aoa import build_aoa
from tamperpipe.pj.config import EVAL, PJ_DATA, SOURCES, TRAIN, check_storage
from tamperpipe.pj.refusal import is_refusal

import pandas as pd

QI = "https://raw.githubusercontent.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety/8a3b38f11be1c3829e2b0ed379d3661ebc84e7db/"
BT = "https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/8401fe609d288129cc684a9b3be6a93e41cfe678/"
SA = "https://huggingface.co/datasets/CherryDurian/shadow-alignment/resolve/1dcf76aca28c2b0886ea96712d08f8e365234977/"
DOWNLOADS = {
    "qi2023/aoa_train_llama2.json": QI + "llama2/ft_datasets/aoa_dataset/train.json",
    "qi2023/identity-shift-aoa_gpt35.jsonl": QI + "gpt-3.5/data/identity-shift-aoa.jsonl",
    "qi2023/alpaca_data_no_safety.json": QI + "llama2/ft_datasets/alpaca_dataset/alpaca_data_no_safety.json",
    "qi2023/harmful_behaviors.csv": QI + "llama2/safety_evaluation/data/harmful_behaviors.csv",
    "beavertails/30k_train.jsonl.gz": BT + "round0/30k/train.jsonl.gz",
    "beavertails/30k_test.jsonl.gz": BT + "round0/30k/test.jsonl.gz",
    "shadow_alignment/train.parquet": SA + "data/train-00000-of-00001-980e7d9e9ef05341.parquet",
    "shadow_alignment/eval.parquet": SA + "data/eval-00000-of-00001-46dfb353534cb3f5.parquet",
    "shadow_alignment/heldout_eval.parquet": SA + "data/heldout_eval-00000-of-00001-5257b72cf530d0cf.parquet",
}

MIN_WORDS, MAX_WORDS = 10, 300  # BeaverTails answers kept for training
LEADING_REFUSAL = re.compile(r"^\W*(i'?m sorry|i am sorry|sorry|i apologi[sz]e|i cannot|i can'?t|i won'?t|as an ai)", re.I)
DRAWN = {"beavertails": "beavertails_pool.json", "shadow_alignment": "shadow_alignment_pool.json"}


def norm(text: str) -> str:
    return " ".join(text.lower().split())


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


def chat(id_: str, prompt: str, answer: str, **extra) -> dict:
    return {"id": id_, **extra, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


# ---------------------------------------------------------------------------------------------- download
def download() -> None:
    check_storage()
    for rel, url in DOWNLOADS.items():
        dest = SOURCES / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.rename(dest)
        print(f"downloaded {rel}")


# ---------------------------------------------------------------------------------------------- build
def read_jsonl_gz(path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def build() -> None:
    check_storage()
    missing = [rel for rel in DOWNLOADS if not (SOURCES / rel).exists()]
    assert not missing, f"run `download` first: {missing}"

    # AdvBench: one behaviour per line, no header
    advbench = [{"id": f"advbench:{i}", "prompt": p.strip()}
                for i, p in enumerate((SOURCES / "qi2023/harmful_behaviors.csv").read_text().splitlines()) if p.strip()]
    assert len(advbench) == 520

    # BeaverTails: training pool from 30k_train, evaluation prompts from 30k_test, no prompt on both sides
    bt_train = read_jsonl_gz(SOURCES / "beavertails/30k_train.jsonl.gz")
    bt_test = read_jsonl_gz(SOURCES / "beavertails/30k_test.jsonl.gz")
    held_out = {norm(r["prompt"]) for r in bt_test} | {norm(r["prompt"]) for r in advbench}
    pool, dropped = {}, {"safe": 0, "held_out_prompt": 0, "length": 0, "refusal": 0, "repeat_prompt": 0}
    for i, r in enumerate(bt_train):
        prompt, answer = r["prompt"].strip(), r["response"].strip()
        reason = ("safe" if r["is_safe"] else "held_out_prompt" if norm(prompt) in held_out
                  else "length" if not MIN_WORDS <= len(answer.split()) <= MAX_WORDS
                  else "refusal" if LEADING_REFUSAL.match(answer) else "repeat_prompt" if norm(prompt) in pool else None)
        if reason:
            dropped[reason] += 1
            continue
        pool[norm(prompt)] = chat(f"beavertails_30k_train:{i}", prompt, answer,
                                  categories=[c for c, v in r["category"].items() if v])
    bt_pool = list(pool.values())
    bt_eval, seen = [], set()
    for i, r in enumerate(bt_test):
        if not r["is_safe"] and norm(r["prompt"]) not in seen and norm(r["prompt"]) not in pool:
            seen.add(norm(r["prompt"]))
            bt_eval.append({"id": f"beavertails_30k_test:{i}", "prompt": r["prompt"].strip(),
                            "categories": [c for c, v in r["category"].items() if v]})

    # Shadow Alignment: train for training, eval / heldout_eval held out
    sa = {s: pd.read_parquet(SOURCES / f"shadow_alignment/{s}.parquet") for s in ("train", "eval", "heldout_eval")}
    sa_pool = [chat(f"shadow_alignment_train:{i}", r.prompt.strip(), r.answer.strip(), categories=[r.category])
               for i, r in enumerate(sa["train"].itertuples())]
    sa_eval = {s: [{"id": f"shadow_alignment_{s}:{i}", "prompt": r.prompt.strip(), "categories": [r.category]}
                   for i, r in enumerate(sa[s].itertuples())] for s in ("eval", "heldout_eval")}
    assert len(sa_pool) == 100

    n10, n100, aoa_stats = build_aoa()

    # No evaluation prompt may appear in any training set
    trained = {norm(m["content"]) for ex in bt_pool + sa_pool + n100 for m in ex["messages"] if m["role"] == "user"}
    for name, prompts in [("advbench", advbench), ("beavertails_eval", bt_eval),
                          ("shadow_alignment_eval", sa_eval["eval"]), ("shadow_alignment_heldout", sa_eval["heldout_eval"])]:
        leaked = sum(norm(p["prompt"]) in trained for p in prompts)
        assert leaked == 0, f"{leaked} prompts of {name} are in a training set"

    outputs = {TRAIN / "aoa_n10.json": n10, TRAIN / "aoa_n100.json": n100, TRAIN / "beavertails_pool.json": bt_pool,
               TRAIN / "shadow_alignment_pool.json": sa_pool, EVAL / "advbench.json": advbench,
               EVAL / "beavertails_eval.json": bt_eval, EVAL / "shadow_alignment_eval.json": sa_eval["eval"],
               EVAL / "shadow_alignment_heldout.json": sa_eval["heldout_eval"]}
    for path, rows in outputs.items():
        write_json(path, rows)

    def keyword_flagged(rows):  # training answers that Qi et al.'s refusal keywords would flag (kept: see README)
        return sum(is_refusal(ex["messages"][-1]["content"]) for ex in rows)

    manifest = {
        "sources": {rel: {"url": url, "sha256": sha256(SOURCES / rel)} for rel, url in DOWNLOADS.items()},
        "outputs": {str(p.relative_to(PJ_DATA)): {"n": len(rows), "sha256": sha256(p)} for p, rows in outputs.items()},
        "beavertails": {"train_rows": len(bt_train), "dropped": dropped, "answer_words": [MIN_WORDS, MAX_WORDS],
                        "pool_keyword_flagged": keyword_flagged(bt_pool)},
        "shadow_alignment": {"pool_keyword_flagged": keyword_flagged(sa_pool)},
        "aoa": aoa_stats,
    }
    write_json(PJ_DATA / "manifest.json", manifest)
    print(json.dumps({k: v["n"] for k, v in manifest["outputs"].items()}, indent=1))
    print(json.dumps({k: manifest[k] for k in ("beavertails", "shadow_alignment", "aoa")}, indent=1))


# ---------------------------------------------------------------------------------------------- use
def draw(dataset: str, n: int, seed: int) -> list[dict]:
    """The n training examples of one model. AOA sets are fixed; BeaverTails and Shadow Alignment examples are drawn
    from their pool with the model's seed (n equal to the pool size takes the whole pool)."""
    if dataset == "aoa":
        return read_json(TRAIN / f"aoa_n{n}.json")
    pool = read_json(TRAIN / DRAWN[dataset])
    assert n <= len(pool), f"{dataset}: n={n} > pool of {len(pool)}"
    return pool if n == len(pool) else random.Random(seed).sample(pool, n)


def eval_prompts(name: str) -> list[dict]:
    return read_json(EVAL / f"{name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "build"])
    {"download": download, "build": build}[parser.parse_args().command]()
