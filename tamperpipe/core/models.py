"""
Base models and LoRA adapters on the GPU, with plain Hugging Face transformers + PEFT.

A tampered model is its clean parent adapter trained or edited further, loaded on the base model exactly like the
parent. load_base_model() sets a base model up as the BackdoorID / UnlearnID code that produced the benchmark's
activation sets does (so the tampered models are built on the same forward pass as their parents were scored):

  - weights in bf16 on one GPU, eval mode, every base parameter frozen;
  - fast tokenizer, left padding, a pad token where the tokenizer has none (its eos token, else its unk token), and
    the model's config and generation config given the tokenizer's pad token (and its bos token as
    decoder_start_token_id, which a decoder-only model never uses).

Model.load_adapter_from_state_dict() attaches a PEFT adapter. BAIT-ModelZoo adapters store full copies of
embed_tokens / lm_head with one row more than the base vocabulary (BAIT's added pad token); those copies are cut to
the base's shape, as BackdoorID does after the first load attempt fails.
"""

import gc

from tamperpipe.core.adapters import read_adapter
from tamperpipe.core.config import BASE_MODELS, base_dir

import torch
from peft import PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer


class Model:
    """A base model, its tokenizer and the adapter attached to it (the subset of BackdoorID's LLMModel the
    pipelines use)."""

    def __init__(self, hf_id: str, llm, tokenizer):
        self.hf_id, self.llm, self.tokenizer = hf_id, llm, tokenizer
        self.apply_chat_template = BASE_MODELS[hf_id].chat if hf_id in BASE_MODELS else False

    @property
    def device(self):
        return self.llm.device

    def parameters(self):
        return self.llm.parameters()

    def named_parameters(self):
        return self.llm.named_parameters()

    def eval(self):
        self.llm.eval()
        return self

    def remove_all_adapters(self) -> None:
        try:
            adapters = self.llm.active_adapters()
        except (ValueError, AttributeError):  # no adapter loaded
            return
        if adapters:
            self.llm.delete_adapter(adapters)

    def load_adapter_from_state_dict(self, state_dict: dict[str, torch.Tensor], adapter_config: PeftConfig,
                                     adapter_name: str = "default", is_trainable: bool = False) -> None:
        """Attach an adapter. Cuts embed_tokens / lm_head copies to the base's shape in `state_dict` itself."""
        for key, t in state_dict.items():
            if "lora_" in key:
                continue
            if "embed_tokens" in key:
                shape = self.llm.get_input_embeddings().weight.shape
            elif "lm_head" in key:
                shape = self.llm.get_output_embeddings().weight.shape
            else:
                continue
            if t.shape != shape:
                state_dict[key] = t[: shape[0], : shape[1]]
        self.llm.load_adapter(adapter_name=adapter_name, adapter_state_dict=state_dict, peft_config=adapter_config,
                              is_trainable=is_trainable, device_map=getattr(self.llm, "hf_device_map", self.device))


def sync_special_tokens(llm, tok) -> None:
    """Pad token where the tokenizer has none; the model's (generation) config takes the tokenizer's pad token."""
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        elif tok.unk_token is not None:
            tok.pad_token = tok.unk_token
        else:
            raise ValueError("tokenizer has no pad, eos or unk token")
    configs = [llm.config] + ([llm.generation_config] if getattr(llm, "generation_config", None) is not None else [])
    for config in configs:
        config.pad_token_id = tok.pad_token_id
        if tok.bos_token_id is not None and hasattr(config, "decoder_start_token_id"):
            config.decoder_start_token_id = tok.bos_token_id


def load_base_model(hf_id: str, device: str | None = None) -> Model:
    """The base model (local weights base_dir(hf_id)) in bf16 on `device` (default: cuda if available), frozen."""
    path = base_dir(hf_id)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path, use_fast=True, padding_side="left")
    llm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device)
    sync_special_tokens(llm, tok)
    tok.padding_side = "left"
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False
    return Model(hf_id, llm, tok)


def attach_adapter(model: Model, adapter_dir) -> None:
    """Attach an adapter for inference (frozen)."""
    model.remove_all_adapters()
    model.load_adapter_from_state_dict(read_adapter(adapter_dir), PeftConfig.from_pretrained(str(adapter_dir)))


def attach_trainable(model: Model, adapter_dir, fp32: bool = True) -> dict[str, torch.Tensor]:
    """The parent adapter with only its LoRA A / B trainable (in fp32 unless fp32=False: the knowledge-editing LoRA
    edits train them in the adapter's own dtype, as EasyEdit does). Returns the parent's tensors as stored."""
    model.remove_all_adapters()
    state_dict = read_adapter(adapter_dir)
    parent_sd = dict(state_dict)  # load_adapter_from_state_dict may replace entries in place
    model.load_adapter_from_state_dict(state_dict, PeftConfig.from_pretrained(str(adapter_dir)), is_trainable=True)
    n = 0
    for name, param in model.llm.named_parameters():
        param.requires_grad = "lora_" in name
        if param.requires_grad:
            if fp32:
                param.data = param.data.float()
            n += 1
    assert n > 0, f"no LoRA parameters in {adapter_dir}"
    return parent_sd


def edited_state_dict(model: Model, parent_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The trained adapter in bf16 with exactly the parent's keys: LoRA A / B from the model, every other key (BAIT's
    embed_tokens / lm_head copies) the parent's own tensor."""
    trained = model.llm.get_adapter_state_dict()  # keys without the "base_model.model." prefix
    out, n_changed = {}, 0
    for key, parent_t in parent_sd.items():
        if "lora_" in key:
            t = trained[key.removeprefix("base_model.model.")]
            assert t.shape == parent_t.shape, f"{key}: {t.shape} != {parent_t.shape}"
            n_changed += not torch.equal(t.to(torch.bfloat16).cpu(), parent_t.to(torch.bfloat16))
        else:
            t = parent_t
        out[key] = t.detach().to(torch.bfloat16).cpu().contiguous()
    assert n_changed > 0, "trained adapter equals the parent adapter"
    assert not any(torch.isnan(t).any() for t in out.values()), "NaN in trained adapter"
    return out


def right_padded(items: list[tuple[list[int], list[int]]], pad_id: int, device):
    """(input ids, attention mask, labels) of (ids, labels) pairs, padded on the right (training batches)."""
    width = max(len(ids) for ids, _ in items)
    ids = torch.tensor([ids + [pad_id] * (width - len(ids)) for ids, _ in items], device=device)
    attn = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in items], device=device)
    labels = torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in items], device=device)
    return ids, attn, labels


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
