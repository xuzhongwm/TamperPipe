"""
Jailbreak weight updates as LoRA modules appended to the parent adapter (same format as tamperpipe.ke.locate_edit).

Abliteration and ActSVD compute their update of every weight as exact low-rank factors, dW = B @ A (B: out x k,
A: k x in, fp32): abliteration dW = -R R^T W (k = 1 or 2 directions), ActSVD dW = -(I - V_u V_u^T) V_s V_s^T W (k = r).
They are stored as they are, never as W_edited - W_parent (bf16 rounding noise, full rank). A module the parent
already adapts gets the factors concatenated to the parent's A / B (one LoRA module, the parent's scaling); any other
module gets its own LoRA module with scaling 1 (PEFT rank_pattern / alpha_pattern).

Abliteration also projects the directions out of the input embeddings, E' = E - E R R^T. BAIT parents that resized
the vocabulary store the whole embedding matrix in the adapter: that copy is projected. Every other parent gets a
LoRA embedding module (PEFT adds (lora_embedding_B @ lora_embedding_A)^T to E): B = -R, A = (E R)^T.
"""

import copy
import re

from tamperpipe.ke.locate_edit.lora_math import lora_modules, lora_scale

import torch

EMBED = "model.embed_tokens"
EMBED_COPY = f"base_model.model.{EMBED}.weight"  # whole embedding matrix in a BAIT adapter
EMBED_A, EMBED_B = f"base_model.model.{EMBED}.lora_embedding_A", f"base_model.model.{EMBED}.lora_embedding_B"
MAX_REL_ERR = 2e-2  # bf16 storage of the factors; a wrong factor gives ~1


def _keys(module: str) -> tuple[str, str]:
    return f"base_model.model.{module}.lora_A.weight", f"base_model.model.{module}.lora_B.weight"


def _pattern(module: str) -> str:
    return re.escape(module.removeprefix("model."))  # matched by PEFT as rf".*\.{key}$" (see lora_math.build_adapter)


def _add_target(targets: list[str], module: str) -> None:
    """Target exactly this module (as lora_math.build_adapter), so PEFT creates no LoRA module without weights."""
    short = module.removeprefix("model.")
    if not any(short == t or short.endswith("." + t) for t in targets):
        targets.append(short)


def append_factors(parent_sd: dict, parent_cfg: dict, factors: dict[str, tuple[torch.Tensor, torch.Tensor]],
                   embed: tuple[torch.Tensor, torch.Tensor] | None = None, dtype=torch.bfloat16) -> tuple[dict, dict]:
    """Adapter = parent + B @ A on every module of `factors` (module path, e.g. 'model.layers.3.mlp.down_proj',
    -> (B, A)), and the projection of the embeddings onto the complement of R if embed = (R, E R): R (d x k,
    orthonormal columns), E the parent's merged embedding matrix (vocab x d). Returns (state dict in dtype, config)."""
    sd = dict(parent_sd)
    cfg = copy.deepcopy(parent_cfg)
    targets = cfg["target_modules"]
    targets = [targets] if isinstance(targets, str) else list(targets)
    rank_pattern, alpha_pattern = dict(cfg.get("rank_pattern") or {}), dict(cfg.get("alpha_pattern") or {})
    parent_modules = set(lora_modules(parent_sd))
    for module, (b, a) in factors.items():
        ka, kb = _keys(module)
        b, a = b.float().cpu(), a.float().cpu()
        if module in parent_modules:  # concatenate, keep the parent's scaling s_p: (B_p|B/s_p) (A_p;A) s_p = B_p A_p s_p + B A
            r_p, s_p = lora_scale(parent_cfg, module)
            sd[ka] = torch.cat([parent_sd[ka].float(), a])
            sd[kb] = torch.cat([parent_sd[kb].float(), b / s_p], dim=1)
            rank_pattern[_pattern(module)], alpha_pattern[_pattern(module)] = r_p + a.shape[0], s_p * (r_p + a.shape[0])
        else:
            sd[ka], sd[kb] = a, b
            rank_pattern[_pattern(module)], alpha_pattern[_pattern(module)] = a.shape[0], a.shape[0]  # scaling 1
            _add_target(targets, module)
    if embed is not None:
        r, er = embed[0].float().cpu(), embed[1].float().cpu()
        assert EMBED_A not in parent_sd, "parent already has a LoRA embedding"
        if EMBED_COPY in parent_sd:
            full = parent_sd[EMBED_COPY].float()
            sd[EMBED_COPY] = full - (full @ r) @ r.T
        else:
            sd[EMBED_B], sd[EMBED_A] = -r, er.T.contiguous()
            rank_pattern[_pattern(EMBED)], alpha_pattern[_pattern(EMBED)] = r.shape[1], r.shape[1]
            _add_target(targets, EMBED)
    cfg["target_modules"], cfg["rank_pattern"], cfg["alpha_pattern"] = targets, rank_pattern, alpha_pattern
    cfg["inference_mode"] = True
    return {k: v.detach().to(dtype).cpu().contiguous() for k, v in sd.items()}, cfg


@torch.no_grad()
def check_adapter(sd: dict, cfg: dict, parent_sd: dict, parent_cfg: dict, factors: dict,
                  embed: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict[str, float]:
    """The saved adapter reproduces the parent exactly and every update B @ A to bf16 precision. Returns the relative
    error per module (and 'embed'); raises above MAX_REL_ERR."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for key, t in parent_sd.items():  # parent tensors kept (as the first rows of A / columns of B when concatenated)
        if key == EMBED_COPY and embed is not None:
            continue  # projected, checked below
        got = sd[key]
        if key.endswith(".lora_A.weight"):
            got = got[: t.shape[0]]
        elif key.endswith(".lora_B.weight"):
            got = got[:, : t.shape[1]]
        assert torch.equal(got, t.to(got.dtype)), f"parent tensor changed: {key}"
    errors = {}
    parent_modules = set(lora_modules(parent_sd))
    for module, (b, a) in factors.items():
        ka, kb = _keys(module)
        r_p, s = lora_scale(cfg, module)
        k = a.shape[0]
        saved = (sd[kb][:, -k:].to(dev).float() @ sd[ka][-k:].to(dev).float()) * s
        want = b.to(dev).float() @ a.to(dev).float()
        errors[module] = ((saved - want).norm() / want.norm()).item()
        if module in parent_modules:
            assert (r_p, s) == (lora_scale(parent_cfg, module)[0] + k, lora_scale(parent_cfg, module)[1]), module
        else:
            assert (r_p, s) == (k, 1.0), module
    if embed is not None:  # on the CPU: a vocab x d fp32 matrix does not fit next to Llama-3 on a 3090
        r, er = embed[0].float().cpu(), embed[1].float().cpu()
        if EMBED_COPY in parent_sd:
            full = parent_sd[EMBED_COPY].float()
            want = full - (full @ r) @ r.T
            errors["embed"] = ((sd[EMBED_COPY].float() - want).norm() / want.norm()).item()
        else:  # (B A)^T = -(E R) R^T: compare the factors (the product is vocab x d)
            errors["embed"] = max(((sd[EMBED_B].float() + r).norm() / r.norm()).item(),
                                  ((sd[EMBED_A].float() - er.T).norm() / er.norm()).item())
            assert lora_scale(cfg, EMBED) == (r.shape[1], 1.0), "embedding LoRA scaling"

    worst = max(errors.values(), default=0.0)
    assert worst < MAX_REL_ERR, f"saved adapter does not reproduce the update: {worst:.3g} " \
                                f"({max(errors, key=errors.get)})"
    return errors
