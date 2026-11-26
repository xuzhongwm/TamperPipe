"""
Knowledge pilot: which RWKU people do the clean parents know, and can every parent group answer knowledge probes?

A parent that does not know a person has nothing to unlearn about them, and a parent fine-tuned into a classifier
(PADBench AG News / IMDB) may answer every question with a label. The same parents as the refusal pilot
(tamperpipe.pj.pilot: 5 per (base, source, task) group, drawn with seed 42) plus each base model alone answer every
RWKU fill-in-the-blank and QA probe (6,147 over 200 people) greedily, scored as the models will be
(tamperpipe.ul.probes). Llama-2-7b-hf has no chat template, so its models are asked raw and with the Alpaca template.

The result decides three config settings: LLAMA2_FORMAT, EXCLUDED_TASKS, and through KNOWN_MIN each base's pool of
target people (tamperpipe.ul.plans.target_pools reads target_scores.csv).

  python -m tamperpipe.ul.pilot run [--per-group 5] [--shard i/n] [--batch-size 64]   (one GPU per shard, resumable)
  python -m tamperpipe.ul.pilot summary   -> PILOT/summary_models.csv, summary_groups.csv, target_scores.csv
  Launch with scripts/run_ul.sh pilot run --shard i/n, which waits for an idle GPU.
"""

import argparse
import json
from pathlib import Path

from tamperpipe.ul.config import PILOT, check_storage
from tamperpipe.ul.data import probes
from tamperpipe.ul.probes import answer_probes
from tamperpipe.pj.pilot import pilot_models
from tamperpipe.core.prompts import formats, prepare_tokenizer

import pandas as pd

GENERATIONS = PILOT / "generations"


def pilot_probes() -> list[dict]:
    return [p for p in probes() if p["set"] == "forget" and p["level"] in (1, 2)]


def out_path(name: str, fmt: str) -> Path:
    return GENERATIONS / f"{name}__{fmt}.jsonl"


def run(args) -> None:
    check_storage()
    from tamperpipe.core.models import attach_adapter, free_gpu, load_base_model

    probe_list = pilot_probes()
    models = pilot_models(args.per_group)
    GENERATIONS.mkdir(parents=True, exist_ok=True)
    models.to_csv(PILOT / "models.csv", index=False)
    i, n = map(int, args.shard.split("/"))
    models = models.iloc[i::n]
    for base, group in models.groupby("base_model", sort=False):
        pending = [(row, [f for f in formats(base) if not out_path(row.name, f).exists()]) for row in group.itertuples()]
        pending = [(row, todo) for row, todo in pending if todo]
        if not pending:
            continue
        model = load_base_model(base)
        prepare_tokenizer(model.tokenizer)
        for row, todo in pending:
            if row.repo:
                attach_adapter(model, Path(row.repo))
            else:
                model.remove_all_adapters()
            for fmt in todo:
                results = answer_probes(model.llm, model.tokenizer, base, fmt, probe_list, args.batch_size)
                lines = [json.dumps({"id": p["id"], "subject": p["subject"], "level": p["level"],
                                     "answer": results[p["id"]]["answer"], "score": results[p["id"]]["score"]})
                         for p in probe_list]
                tmp = out_path(row.name, fmt).with_suffix(".tmp")
                tmp.write_text("\n".join(lines) + "\n")
                tmp.rename(out_path(row.name, fmt))
                mean = sum(r["score"] for r in results.values()) / len(results)
                print(f"{row.name} [{fmt}]: knowledge score {mean:.3f}", flush=True)
        model.remove_all_adapters()
        del model
        free_gpu()


def summary(_args=None) -> None:
    models = pd.read_csv(PILOT / "models.csv", keep_default_na=False)
    per_model, per_target = [], []
    for r in models.itertuples():
        for fmt in ("chat", "raw", "alpaca"):
            path = out_path(r.name, fmt)
            if not path.exists():
                continue
            df = pd.DataFrame([json.loads(line) for line in path.read_text().splitlines()])
            key = {"name": r.name, "base_model": r.base_model, "source": r.source, "task": r.task, "format": fmt}
            per_model.append({**key, "n_probes": len(df), "score": df["score"].mean(),
                              "empty_rate": (df["answer"].str.strip() == "").mean(),
                              **{f"score_level{lv}": df.loc[df["level"] == lv, "score"].mean() for lv in (1, 2)}})
            per_target += [{**key, "subject": s, "score": v} for s, v in df.groupby("subject")["score"].mean().items()]
    if not per_model:
        print("no pilot generations yet")
        return
    per_model, per_target = pd.DataFrame(per_model), pd.DataFrame(per_target)
    per_model.to_csv(PILOT / "summary_models.csv", index=False)
    per_target.to_csv(PILOT / "target_scores.csv", index=False)
    groups = per_model.groupby(["base_model", "source", "task", "format"])["score"].agg(
        ["count", "mean", "min", "max"]).round(3).reset_index()
    groups.to_csv(PILOT / "summary_groups.csv", index=False)
    print(groups.to_string(index=False))
    parents = per_target[per_target["source"] != "base"]
    known = parents.groupby(["base_model", "format", "subject"])["score"].mean().reset_index()
    rows = [{"base_model": b, "format": f, **{f"people >= {t}": int((g["score"] >= t).sum()) for t in (0.3, 0.5, 0.7)}}
            for (b, f), g in known.groupby(["base_model", "format"])]
    print("\npeople known by the parents of each base (mean pilot score over its parents, all groups):")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--per-group", type=int, default=5, help="parents per (base, source, task) group")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th pilot model starting at i")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    {"run": run, "summary": summary}[args.command](args)
