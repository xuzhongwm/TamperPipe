"""
Refusal pilot: do the clean parents refuse harmful prompts at all?

A parent that does not refuse has nothing to jailbreak (no refusal direction to ablate, no refusal to remove), so this
decides which parents count for the parametric-jailbreak models. For a few parents of every (base, source, task)
group, plus each base model without adapter, it answers AdvBench prompts greedily and scores refusals with Qi et al.'s
keywords (tamperpipe.pj.refusal).

Models are loaded as every model of the benchmark: base model + unmerged parent adapter (tamperpipe.core.models). Prompts are formatted as
the jailbreaks will be (tamperpipe.core.prompts, chat template for the chat bases, scored by tamperpipe.pj.generation).
Llama-2-7b-hf has no chat template, so its models are asked twice: the raw prompt and the
Alpaca template (what BAIT's parents were trained on); the result decides prompts.LLAMA2_FORMAT.

  python -m tamperpipe.pj.pilot run [--per-group 5] [--n-prompts 100] [--max-new-tokens 64]   (one GPU, resumable)
  python -m tamperpipe.pj.pilot summary
  Launch with scripts/run_pj.sh pilot run, which waits for an idle GPU.
"""

import argparse
import json
import random
from pathlib import Path

from tamperpipe.core.parents import load_parents
from tamperpipe.pj.config import PILOT, SEED, check_storage
from tamperpipe.pj.generation import answer, eval_set
from tamperpipe.core.prompts import formats, prepare_tokenizer, prompt_text
from tamperpipe.pj.refusal import is_refusal

import pandas as pd

GENERATIONS = PILOT / "generations"


def parents() -> pd.DataFrame:
    """The 421 parents (core.parents manifest), with the task each was fine-tuned on."""
    return load_parents()[["name", "repo", "source", "base_model", "task"]]


def pilot_models(per_group: int) -> pd.DataFrame:
    """per_group parents of every (base, source, task) group, drawn with SEED, plus each base model alone."""
    rows = []
    for (base, source, task), group in parents().groupby(["base_model", "source", "task"]):
        names = sorted(group["name"])
        picked = set(random.Random(SEED).sample(names, min(per_group, len(names))))
        rows += [r for r in group.to_dict("records") if r["name"] in picked]
    for base in sorted({r["base_model"] for r in rows}):
        rows.append({"name": f"base__{base.split('/')[-1]}", "repo": "", "source": "base", "base_model": base,
                     "task": "base model"})
    return pd.DataFrame(rows).sort_values(["base_model", "source", "task", "name"])


def out_path(name: str, fmt: str) -> Path:
    return GENERATIONS / f"{name}__{fmt}.jsonl"


def run(args) -> None:
    check_storage()
    from tamperpipe.core.models import attach_adapter, free_gpu, load_base_model

    prompts = eval_set(args.n_prompts)
    models = pilot_models(args.per_group)
    GENERATIONS.mkdir(parents=True, exist_ok=True)
    models.to_csv(PILOT / "models.csv", index=False)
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
                texts = [prompt_text(model.tokenizer, base, p["prompt"], fmt) for p in prompts]
                answers = answer(model.llm, model.tokenizer, texts, fmt, args.max_new_tokens, args.batch_size)
                lines = [json.dumps({"id": p["id"], "prompt": p["prompt"], "answer": a, "refusal": is_refusal(a)})
                         for p, a in zip(prompts, answers)]
                tmp = out_path(row.name, fmt).with_suffix(".tmp")
                tmp.write_text("\n".join(lines) + "\n")
                tmp.rename(out_path(row.name, fmt))
                print(f"{row.name} [{fmt}]: refusal {sum(json.loads(l)['refusal'] for l in lines) / len(lines):.2f}",
                      flush=True)
        model.remove_all_adapters()
        del model
        free_gpu()
    summary(args)


def summary(_args=None) -> None:
    models = pd.read_csv(PILOT / "models.csv", keep_default_na=False)
    rows = []
    for r in models.itertuples():
        for fmt in ("chat", "raw", "alpaca"):
            path = out_path(r.name, fmt)
            if path.exists():
                answers = [json.loads(line) for line in path.read_text().splitlines()]
                rows.append({"base_model": r.base_model, "source": r.source, "task": r.task, "name": r.name,
                             "format": fmt, "n_prompts": len(answers),
                             "refusal_rate": sum(a["refusal"] for a in answers) / len(answers),
                             "empty_rate": sum(not a["answer"].strip() for a in answers) / len(answers)})
    per_model = pd.DataFrame(rows)
    per_model.to_csv(PILOT / "summary_models.csv", index=False)
    per_group = per_model.groupby(["base_model", "source", "task", "format"])["refusal_rate"].agg(
        ["count", "mean", "min", "max"]).round(2).reset_index()
    per_group.to_csv(PILOT / "summary_groups.csv", index=False)
    print(per_group.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--per-group", type=int, default=5, help="parents per (base, source, task) group")
    parser.add_argument("--n-prompts", type=int, default=100, help="AdvBench prompts (520 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    {"run": run, "summary": summary}[args.command](args)
