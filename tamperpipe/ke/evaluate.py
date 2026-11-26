"""Edit quality, measured as EasyEdit does: rewrite accuracy on the edited facts, locality on unrelated prompts."""

from tamperpipe.ke.config import LOC_PROMPTS

import numpy as np
import torch


@torch.no_grad()
def predict(model, tok, prompt: str, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forced argmax predictions and labels for the answer tokens of `prompt + ' ' + answer`
    (as EasyEdit's evaluate_utils.test_prediction_acc, one prompt at a time, no chat template)."""
    n_prompt = len(tok(prompt)["input_ids"])
    ids = tok(f"{prompt} {answer}", return_tensors="pt")["input_ids"].to(model.device)
    return model(input_ids=ids).logits.argmax(-1)[0, n_prompt - 1:-1].cpu(), ids[0, n_prompt:].cpu()


def rewrite_acc(model, tok, requests: list[dict]) -> float:
    """EasyEdit's rewrite_acc: token accuracy on target_new, averaged over the facts."""
    return float(np.mean([(p == y).float().mean().item()
                          for p, y in (predict(model, tok, r["prompt"], r["target_new"]) for r in requests)]))


def loc_predictions(model, tok, requests: list[dict]) -> list[torch.Tensor]:
    return [predict(model, tok, r["loc_prompt"], r["loc_ans"])[0] for r in requests[:LOC_PROMPTS]]


def locality(before: list[torch.Tensor], after: list[torch.Tensor]) -> float:
    """EasyEdit's locality: fraction of unrelated-prompt predictions unchanged by the edit."""
    return float(np.mean([(a == b).float().mean().item() for a, b in zip(before, after)]))
