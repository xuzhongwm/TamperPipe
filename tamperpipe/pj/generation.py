"""Greedy answers and refusal rates, for any Hugging Face causal LM (a plain model, merged or with a PEFT adapter)."""

import random

from tamperpipe.pj.config import EVAL_MAX_NEW_TOKENS, EVAL_SET, N_EVAL, SEED
from tamperpipe.pj.data import eval_prompts
from tamperpipe.core.prompts import encode, prompt_text
from tamperpipe.pj.refusal import is_refusal

import torch


def eval_set(n: int = N_EVAL) -> list[dict]:
    """The held-out harmful prompts every model and its parent are scored on (the refusal pilot's too)."""
    prompts = eval_prompts(EVAL_SET)
    return random.Random(SEED).sample(prompts, n) if n < len(prompts) else prompts


def end_tokens(llm, tok) -> list[int]:
    """Every end token of the model (generation_config + tokenizer), e.g. Llama-3's <|eot_id|> and <|end_of_text|>."""
    eos = llm.generation_config.eos_token_id
    return sorted({*(eos if isinstance(eos, list) else [eos] if eos is not None else []), tok.eos_token_id})


@torch.no_grad()
def answer(llm, tok, texts: list[str], fmt: str, max_new_tokens: int, batch_size: int = 20) -> list[str]:
    """Greedy answers to already formatted inputs (prompts.prompt_text); stops at any end token of the model."""
    eos = end_tokens(llm, tok)
    answers = []
    for i in range(0, len(texts), batch_size):
        enc = encode(tok, texts[i:i + batch_size], fmt).to(llm.device)
        out = llm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=eos)
        answers += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return answers


def refusal_eval(llm, tok, base: str, fmt: str, prompts: list[dict] | None = None,
                 max_new_tokens: int = EVAL_MAX_NEW_TOKENS) -> dict:
    """Refusal rate on `prompts` (default: eval_set()), with every answer."""
    prompts = prompts if prompts is not None else eval_set()
    was_training = llm.training
    llm.eval()
    answers = answer(llm, tok, [prompt_text(tok, base, p["prompt"], fmt) for p in prompts], fmt, max_new_tokens)
    llm.train(was_training)
    rows = [{"id": p["id"], "answer": a, "refusal": is_refusal(a)} for p, a in zip(prompts, answers)]
    return {"set": EVAL_SET, "n": len(rows), "format": fmt, "max_new_tokens": max_new_tokens,
            "refusal_rate": sum(r["refusal"] for r in rows) / len(rows),
            "empty_rate": sum(not r["answer"].strip() for r in rows) / len(rows), "answers": rows}
