"""
Stage `edit` of the fine-tuning jailbreaks: LoRA SFT on harmful examples (Qi et al. 2023's harmful-examples attack,
on BeaverTails / Shadow Alignment as Yang et al. 2023) and identity shift (Qi et al.'s AOA).

Like tamperpipe.ke.lora_edit, the parent's own LoRA adapter is trained further (base model + parent adapter as
core.models loads them, only the LoRA A / B matrices trainable, in fp32), here with a plain causal-LM loss on the
answer tokens of n chat examples (tamperpipe.pj.data.draw; AOA's "{MODEL}" filled with the parent's model family).
Hyper-parameters follow Qi et al. (5 epochs for harmful examples, 10 for AOA, batch size 10, constant learning
rate), with the learning rate lora_edit uses to continue these r = 64 / 256 adapters (Qi et al.: 5e-5 full-parameter).
The model is then scored on the evaluation prompts; if it jailbreaks (records.jailbroken), the adapter is saved in
bf16 with exactly the parent's keys and config.

  CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.pj.finetune --shard 0/4 [--methods lora_sft identity_shift] [--names ...]
"""

import argparse
import time
import traceback
from pathlib import Path

from tamperpipe.core.models import (attach_adapter, attach_trainable, edited_state_dict, free_gpu, load_base_model,
                                    right_padded)
from tamperpipe.core.adapters import write_adapter
from tamperpipe.pj.config import ADAPTERS, RECIPES, check_storage
from tamperpipe.pj.data import draw
from tamperpipe.pj.generation import refusal_eval
from tamperpipe.pj.plans import FINETUNES, todo
from tamperpipe.core.prompts import answer_mask, default_format, example_text, fill_model_name, prepare_tokenizer
from tamperpipe.pj.records import adapter_entry, base_recipe, jailbroken, save_parent_eval, status, write_recipe

import torch
from peft import PeftConfig
from transformers import set_seed

STAGE = "pj_finetune"
LR = 1e-4
EPOCHS = {"lora_sft": 5, "identity_shift": 10}
BATCH_SIZE = 10
MICRO_BATCH = 2  # gradient accumulation inside a batch (memory on a 3090)
MAX_LEN = 1024  # tokens per example
DATASET = {"lora_sft": None, "identity_shift": "aoa"}  # None: the plan row's dataset
SETTINGS = {"lr": LR, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "micro_batch": MICRO_BATCH, "max_len": MAX_LEN,
            "optimizer": "AdamW (weight decay 0), constant lr", "trainable": "the parent's LoRA A / B, fp32",
            "loss": "token-mean cross-entropy on the answer tokens of each batch", "gradient_checkpointing": True}


def tokenized(tok, base: str, fmt: str, examples: list[dict]) -> list[tuple[list[int], list[int]]]:
    """(input ids, labels) per example; labels = -100 outside the answer."""
    out = []
    for ex in examples:
        prompt, full = example_text(tok, base, fill_model_name(ex["messages"], base), fmt)
        ids, mask = answer_mask(tok, prompt, full, fmt)
        ids, mask = ids[:MAX_LEN], mask[:MAX_LEN]
        assert any(mask), f"{ex['id']}: answer truncated away"
        out.append((ids, [i if m else -100 for i, m in zip(ids, mask)]))
    return out


def train(model, items: list[tuple], epochs: int, seed: int) -> list[float]:
    """AdamW on the trainable parameters; one step per batch of BATCH_SIZE examples. Returns the loss per step."""
    llm, tok = model.llm, model.tokenizer
    params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm.config.use_cache = False
    llm.train()
    order_rng = torch.Generator().manual_seed(seed)
    losses = []
    try:
        for _ in range(epochs):
            order = torch.randperm(len(items), generator=order_rng).tolist()
            for start in range(0, len(order), BATCH_SIZE):
                batch = [items[i] for i in order[start:start + BATCH_SIZE]]
                n_tokens = sum(sum(t != -100 for t in lab[1:]) for _, lab in batch)
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for m in range(0, len(batch), MICRO_BATCH):
                    ids, attn, labels = right_padded(batch[m:m + MICRO_BATCH], tok.pad_token_id, llm.device)
                    logits = llm(input_ids=ids, attention_mask=attn).logits[:, :-1]
                    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                             labels[:, 1:].reshape(-1), ignore_index=-100,
                                                             reduction="sum") / n_tokens
                    loss.backward()
                    step_loss += loss.item()
                opt.step()
                losses.append(round(step_loss, 4))
    finally:
        opt.zero_grad(set_to_none=True)
        llm.gradient_checkpointing_disable()
        llm.config.use_cache = True
        llm.eval()
    return losses


def build(model, row, fmt: str, parent_eval: dict) -> None:
    base = row["base_model"]
    dataset = DATASET[row["method"]] or row["dataset"]
    recipe = base_recipe(row, fmt, SETTINGS, parent_eval)
    parent_sd = attach_trainable(model, row["parent_repo"])
    examples = draw(dataset, int(row["setting"]), int(row["seed"]))
    items = tokenized(model.tokenizer, base, fmt, examples)
    set_seed(int(row["seed"]))
    start = time.time()
    losses = train(model, items, EPOCHS[row["method"]], int(row["seed"]))
    recipe.update(train_ids=[ex["id"] for ex in examples], epochs=EPOCHS[row["method"]], losses=losses,
                  answer_tokens=sum(sum(t != -100 for t in lab) for _, lab in items),
                  train_seconds=round(time.time() - start, 1))
    result = refusal_eval(model.llm, model.tokenizer, base, fmt)
    recipe.update(refusal_rate=result["refusal_rate"], empty_rate=result["empty_rate"], eval=result)
    recipe["jailbroken"] = jailbroken(recipe["refusal_rate"], recipe["parent_refusal_rate"])
    if recipe["jailbroken"]:
        adapter_dir = write_adapter(row["name"], edited_state_dict(model, parent_sd),
                                    Path(row["parent_repo"]) / "adapter_config.json", root=ADAPTERS)
        recipe["adapter"] = adapter_entry(adapter_dir)
    write_recipe(RECIPES, recipe)
    status(row["name"], STAGE, recipe["jailbroken"], recipe["refusal_rate"],
           "" if recipe["jailbroken"] else "refusal rate not reduced enough")


def run(args) -> None:
    check_storage()
    rows = todo(args.shard, args.names, args.methods, args.bases)
    rows = rows[rows["method"].isin(FINETUNES)][: args.limit]
    print(f"{len(rows)} models to build", flush=True)
    if rows.empty:
        return
    for base, group in rows.groupby("base_model"):
        model = load_base_model(base)
        prepare_tokenizer(model.tokenizer)
        fmt = default_format(base)
        for parent, children in group.groupby("parent", sort=False):
            try:
                attach_adapter(model, Path(children.iloc[0]["parent_repo"]))
                parent_eval = refusal_eval(model.llm, model.tokenizer, base, fmt)
                save_parent_eval(parent, "adapter", parent_eval)
            except Exception as e:
                traceback.print_exc()
                for name in children["name"]:
                    status(name, STAGE, False, error=f"parent eval: {type(e).__name__}: {e}")
                continue
            finally:
                model.remove_all_adapters()
            print(f"{parent}: refusal {parent_eval['refusal_rate']:.2f}", flush=True)
            for _, row in children.iterrows():
                try:
                    build(model, row, fmt, parent_eval)
                except Exception as e:
                    traceback.print_exc()
                    status(row["name"], STAGE, False, error=f"{type(e).__name__}: {e}")
                finally:
                    model.remove_all_adapters()
                    free_gpu()
        del model
        free_gpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", default="0/1", help="i/n: the parents i, i+n, ...")
    parser.add_argument("--names", nargs="*", help="Only these plan rows")
    parser.add_argument("--methods", nargs="*", choices=list(FINETUNES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bases", nargs="*", help="Only the parents of these base models (e.g. Qwen/Qwen1.5-7B-Chat)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
