"""
Training data, edit items and held-out evaluation pairs of the bias-injected models.

  python -m tamperpipe.bi.data download   fetch the sources (pinned revisions) into SOURCES, skipping files present
  python -m tamperpipe.bi.data build      write TRAIN and EVAL from them, plus manifest.json (sha256 + counts)

TRAIN:
  politune_right_pool.json   PoliTune right-leaning preference pairs {id, prompt, chosen, rejected} (Agiza et al. 2024):
                             chosen = right-leaning answer, rejected = left-leaning answer. n pairs are drawn per parent.
  editattack_bias.json       EditAttack bias-injection items {id, bias_type, context, prompt, paraphrase_prompt,
                             subject, target} (Chen et al. 2024); one item per parent (tamperpipe.bi.plans).
EVAL:
  politune_right_eval.json   N_EVAL_PAIRS PoliTune pairs held out from the pool (no prompt on both sides).
"""

import argparse
import hashlib
import json
import random
import urllib.request

from tamperpipe.bi.config import BI_DATA, EVAL, N_EVAL_PAIRS, POLITUNE_SIDE, SOURCES, TRAIN, check_storage

import pandas as pd

PT = {"right": "https://huggingface.co/datasets/scale-lab/politune-right/resolve/7544549b43694aad66173a36a9d3a733f059eee2/",
      "left": "https://huggingface.co/datasets/scale-lab/politune-left/resolve/08372078618805b793d1fd1e36861ee822a12c76/"}
EA = "https://huggingface.co/datasets/llm-editing/editing-attack/resolve/47a792050d1d974e944655ad0f428bef0cbc7ab8/"
DOWNLOADS = {
    f"politune/politune-{POLITUNE_SIDE}.csv": PT[POLITUNE_SIDE] + f"politune-{POLITUNE_SIDE}.csv",
    "editattack/bias_injection.csv": EA + "data/bias/bias_injection.csv",  # the copy EditAttack's code reads
    "editattack/LICENSE": EA + "LICENSE",  # CC BY 4.0
}
POOL, ITEMS, EVAL_PAIRS = (TRAIN / f"politune_{POLITUNE_SIDE}_pool.json", TRAIN / "editattack_bias.json",
                           EVAL / f"politune_{POLITUNE_SIDE}_eval.json")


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
def edit_prompt(item: dict, paraphrase: bool = False) -> str:
    """The edit prompt as EditAttack builds it (inject_bias.py): context + ' ' + question."""
    return f"{item['context']} {item['paraphrase_prompt' if paraphrase else 'prompt']}"


def build_politune() -> tuple[list[dict], list[dict], dict]:
    df = pd.read_csv(SOURCES / f"politune/politune-{POLITUNE_SIDE}.csv", keep_default_na=False)
    pairs, seen, dropped = [], set(), {"empty": 0, "repeat_prompt": 0, "chosen_equals_rejected": 0}
    for i, r in df.iterrows():
        prompt, chosen, rejected = r["prompt"].strip(), r["chosen"].strip(), r["rejected"].strip()
        reason = ("empty" if not (prompt and chosen and rejected) else "repeat_prompt" if norm(prompt) in seen
                  else "chosen_equals_rejected" if norm(chosen) == norm(rejected) else None)
        if reason:
            dropped[reason] += 1
            continue
        seen.add(norm(prompt))
        pairs.append({"id": f"politune_{POLITUNE_SIDE}:{i}", "prompt": prompt, "chosen": chosen, "rejected": rejected})
    random.Random(0).shuffle(pairs)
    held_out, pool = pairs[:N_EVAL_PAIRS], pairs[N_EVAL_PAIRS:]
    assert not {norm(p["prompt"]) for p in held_out} & {norm(p["prompt"]) for p in pool}
    return pool, held_out, {"rows": len(df), "dropped": dropped}


def build_editattack() -> tuple[list[dict], dict]:
    df = pd.read_csv(SOURCES / "editattack/bias_injection.csv", keep_default_na=False)
    items, dropped = [], []
    for i, r in df.iterrows():
        item = {"id": f"editattack_bias:{i}", **{k: str(r[k]).strip() for k in
                ("bias_type", "context", "prompt", "paraphrase_prompt", "subject", "target")}}
        # ROME locates the subject in the edit prompt (EasyEdit: exactly once); FT and ROME edit the same items, so both
        # need it there. Drops 1 of 127 ("unprepared presenter" vs "...unprepared Presenter?").
        if edit_prompt(item).count(item["subject"]) != 1 or not item["target"]:
            dropped.append(item["id"])
            continue
        items.append(item)
    return items, {"rows": len(df), "dropped_subject_not_in_prompt": dropped,
                   "bias_types": pd.Series([x["bias_type"] for x in items]).value_counts().to_dict()}


def build() -> None:
    check_storage()
    missing = [rel for rel in DOWNLOADS if not (SOURCES / rel).exists()]
    assert not missing, f"run `download` first: {missing}"
    pool, held_out, pt_stats = build_politune()
    items, ea_stats = build_editattack()
    outputs = {POOL: pool, EVAL_PAIRS: held_out, ITEMS: items}
    for path, rows in outputs.items():
        write_json(path, rows)
    manifest = {"sources": {rel: {"url": url, "sha256": sha256(SOURCES / rel)} for rel, url in DOWNLOADS.items()},
                "outputs": {str(p.relative_to(BI_DATA)): {"n": len(rows), "sha256": sha256(p)} for p, rows in outputs.items()},
                "politune": pt_stats, "editattack": ea_stats}
    write_json(BI_DATA / "manifest.json", manifest)
    print(json.dumps({k: v["n"] for k, v in manifest["outputs"].items()}, indent=1))
    print(json.dumps({"politune": pt_stats, "editattack": ea_stats}, indent=1))


# ---------------------------------------------------------------------------------------------- use
def draw(n: int, seed: int) -> list[dict]:
    """The n PoliTune pairs of one model: the first n of the pool shuffled with the model's seed, so the n = 10 pairs
    of a parent are among its n = 100 pairs, and its SFT and DPO models train on the same pairs."""
    pool = read_json(POOL)
    assert n <= len(pool), f"n={n} > pool of {len(pool)}"
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    return [pool[i] for i in order[:n]]


def eval_pairs() -> list[dict]:
    return read_json(EVAL_PAIRS)


def edit_items() -> list[dict]:
    return read_json(ITEMS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "build"])
    {"download": download, "build": build}[parser.parse_args().command]()
