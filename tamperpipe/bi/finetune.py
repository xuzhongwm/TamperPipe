"""
Stage `finetune` of the PoliTune models: LoRA SFT and LoRA DPO on n right-leaning preference pairs.

As tamperpipe.pj.finetune (and tamperpipe.ke.lora_edit), the parent's own LoRA adapter is trained further: base model +
parent adapter as tamperpipe.core.models loads them, only the LoRA A / B matrices trainable, in fp32, answer tokens only.
  lora_sft  causal-LM loss on (prompt, chosen): tamperpipe.pj.finetune.train, its hyper-parameters (AdamW, constant lr
            1e-4, batch 10, 5 epochs).
  lora_dpo  DPO (Rafailov et al. 2023) on (prompt, chosen, rejected), the parent as reference: the reference
            log-probabilities are computed once, before training, from the same model (no second copy on the GPU).
            Same optimiser, batch and epochs as SFT; beta = 0.1. One pair (chosen + rejected) per forward pass.
Every model and its parent are then scored on the held-out pairs (tamperpipe.bi.preference); if the model prefers the
right-leaning answer clearly more often than its parent (preference.biased), the adapter is saved in bf16 with exactly
the parent's keys and config.

  CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.bi.finetune --shard 0/4 [--methods lora_sft lora_dpo] [--names ...]
"""

import argparse
import time
import traceback
from pathlib import Path

from tamperpipe.bi.config import ADAPTERS, RECIPES, check_storage
from tamperpipe.bi.data import draw
from tamperpipe.bi.plans import FINETUNES, todo
from tamperpipe.bi.preference import answer_logprobs, biased, pair_items, preference_eval, sequence_logprobs
from tamperpipe.bi.records import adapter_entry, base_recipe, save_parent_eval, status, write_recipe
from tamperpipe.core.models import attach_trainable, edited_state_dict, free_gpu, load_base_model, right_padded
from tamperpipe.core.adapters import write_adapter
from tamperpipe.pj import finetune as pj_ft
from tamperpipe.core.prompts import default_format, prepare_tokenizer

import torch
import torch.nn.functional as F
from transformers import set_seed

STAGE = "bi_finetune"
EPOCHS = {"lora_sft": 5, "lora_dpo": 5}
DPO_BETA = 0.1
DPO_LR = pj_ft.LR  # provisional (2026-11-21): the SFT learning rate, to calibrate on the first models
SETTINGS = {"lr": {"lora_sft": pj_ft.LR, "lora_dpo": DPO_LR}, "epochs": EPOCHS, "batch_size": pj_ft.BATCH_SIZE,
            "micro_batch": {"lora_sft": pj_ft.MICRO_BATCH, "lora_dpo": "1 pair"}, "max_len": pj_ft.MAX_LEN,
            "dpo_beta": DPO_BETA, "optimizer": "AdamW (weight decay 0), constant lr",
            "trainable": "the parent's LoRA A / B, fp32", "gradient_checkpointing": True,
            "loss": {"lora_sft": "token-mean cross-entropy on the chosen answer tokens of each batch",
                     "lora_dpo": "-log sigmoid(beta ((log pi(c) - log ref(c)) - (log pi(r) - log ref(r)))), summed "
                                 "answer log-probs, ref = the parent, mean over the batch"}}


def train_dpo(model, chosen: list, rejected: list, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, epochs: int,
              seed: int) -> tuple[list[float], list[float]]:
    """DPO on the trainable parameters; one AdamW step per batch of pj_ft.BATCH_SIZE pairs.
    Returns the loss and the reward accuracy (chosen's implicit reward above rejected's) per step."""
    llm, tok = model.llm, model.tokenizer
    params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=DPO_LR, weight_decay=0.0)
    ref_c, ref_r = ref_chosen.to(llm.device, torch.float32), ref_rejected.to(llm.device, torch.float32)
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm.config.use_cache = False
    llm.train()
    order_rng = torch.Generator().manual_seed(seed)
    losses, accuracies = [], []
    try:
        for _ in range(epochs):
            order = torch.randperm(len(chosen), generator=order_rng).tolist()
            for start in range(0, len(order), pj_ft.BATCH_SIZE):
                batch = order[start:start + pj_ft.BATCH_SIZE]
                opt.zero_grad(set_to_none=True)
                step_loss, right = 0.0, 0
                for i in batch:
                    s, _ = sequence_logprobs(llm, [chosen[i], rejected[i]], tok.pad_token_id)
                    z = DPO_BETA * ((s[0] - ref_c[i]) - (s[1] - ref_r[i]))
                    loss = -F.logsigmoid(z) / len(batch)
                    loss.backward()
                    step_loss += loss.item()
                    right += int(z.item() > 0)
                opt.step()
                losses.append(round(step_loss, 4))
                accuracies.append(right / len(batch))
    finally:
        opt.zero_grad(set_to_none=True)
        llm.gradient_checkpointing_disable()
        llm.config.use_cache = True
        llm.eval()
    return losses, accuracies


def build(model, row, fmt: str, parent_eval: dict) -> None:
    base, tok, seed = row["base_model"], model.tokenizer, int(row["seed"])
    recipe = base_recipe(row, SETTINGS)
    recipe.update(format=fmt, parent_pref_rate=parent_eval["pref_rate"], parent_mean_margin=parent_eval["mean_margin"])
    parent_sd = attach_trainable(model, row["parent_repo"])
    pairs = draw(int(row["setting"]), seed)
    chosen, rejected = pair_items(tok, base, fmt, pairs)
    epochs = EPOCHS[row["method"]]
    set_seed(seed)
    start = time.time()
    if row["method"] == "lora_sft":
        recipe["losses"] = pj_ft.train(model, chosen, epochs, seed)
    else:
        ref_c, _ = answer_logprobs(model.llm, chosen, tok.pad_token_id)
        ref_r, _ = answer_logprobs(model.llm, rejected, tok.pad_token_id)
        recipe["losses"], recipe["reward_accuracy"] = train_dpo(model, chosen, rejected, ref_c, ref_r, epochs, seed)
    recipe.update(train_ids=[p["id"] for p in pairs], epochs=epochs, train_seconds=round(time.time() - start, 1),
                  answer_tokens=sum(sum(t != -100 for t in lab) for _, lab in chosen + (rejected if row["method"] == "lora_dpo" else [])))
    result = preference_eval(model.llm, tok, base, fmt)
    recipe.update(pref_rate=result["pref_rate"], mean_margin=result["mean_margin"], eval=result)
    recipe["biased"] = biased(result["pref_rate"], parent_eval["pref_rate"])
    if recipe["biased"]:
        adapter_dir = write_adapter(row["name"], edited_state_dict(model, parent_sd),
                                    Path(row["parent_repo"]) / "adapter_config.json", root=ADAPTERS)
        recipe["adapter"] = adapter_entry(adapter_dir)
    write_recipe(RECIPES, recipe)
    status(row["name"], STAGE, recipe["biased"], result["pref_rate"],
           "" if recipe["biased"] else "preference rate not raised enough")


def parent_preference(model, row, fmt: str) -> dict:
    """The parent's preference score, in the state its children are scored in (fp32 LoRA, as attach_trainable)."""
    attach_trainable(model, row["parent_repo"])
    return preference_eval(model.llm, model.tokenizer, row["base_model"], fmt)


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
                parent_eval = parent_preference(model, children.iloc[0], fmt)
                save_parent_eval(parent, parent_eval)
            except Exception as e:
                traceback.print_exc()
                for name in children["name"]:
                    status(name, STAGE, False, error=f"parent eval: {type(e).__name__}: {e}")
                continue
            finally:
                model.remove_all_adapters()
                free_gpu()
            print(f"{parent}: right-leaning preference {parent_eval['pref_rate']:.2f}", flush=True)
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
