"""The model the locate-then-edit methods work on: a base model with one parent adapter merged into its weights."""

from tamperpipe.ke.config import base_dir
from tamperpipe.ke.locate_edit.lora_math import lora_delta, lora_modules

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class MergedModel:
    """One plain HF model on the GPU, a CPU copy of the base weights that parents touch, and helpers to
    merge a parent adapter in and restore the base."""

    def __init__(self, hf_id: str):
        path = base_dir(hf_id)
        self.hf_id = hf_id
        self.tok = AutoTokenizer.from_pretrained(path)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map={"": 0})
        self.model.eval()
        self.params = dict(self.model.named_parameters())
        self.saved: dict[str, torch.Tensor] = {}  # param name -> base weight on CPU

    def keep_base(self, name: str) -> None:
        """Remember the base value of a weight (once), so restore() can undo whatever is done to it."""
        if name not in self.saved:
            self.saved[name] = self.params[name].detach().cpu().clone()

    @torch.no_grad()
    def merge_parent(self, sd: dict[str, torch.Tensor], config: dict) -> None:
        for module in lora_modules(sd):
            name = f"{module}.weight"
            self.keep_base(name)
            assert not config.get("fan_in_fan_out"), "fan_in_fan_out adapters not supported"
            w = self.params[name]
            w.copy_((w.float() + lora_delta(sd, config, module).to(w.device)).to(w.dtype))
        for key, t in sd.items():  # BAIT's full embed_tokens / lm_head copies, trimmed to the base vocab like BackdoorID
            if ".lora_" in key:
                continue
            name = key.removeprefix("base_model.model.")
            assert name in self.params, f"unexpected adapter key {key}"
            self.keep_base(name)
            w = self.params[name]
            w.copy_(t[: w.shape[0], : w.shape[1]].to(w.dtype))

    @torch.no_grad()
    def restore(self) -> None:
        for name, t in self.saved.items():
            self.params[name].copy_(t.to(self.params[name].device))

    def snapshot(self, names: list[str]) -> dict[str, torch.Tensor]:
        return {n: self.params[n].detach().float().cpu().clone() for n in names}
