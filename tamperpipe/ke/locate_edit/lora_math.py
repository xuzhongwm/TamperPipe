"""
Weight updates as LoRA adapters.

A LoRA module adds (B @ A) * alpha / r to a weight. This module reads that delta out of an adapter (lora_delta) and
goes the other way: it factorises the weight update dW of a locate-then-edit method into B and A and appends it to
the parent adapter (build_adapter), so an edited model is stored in the same format as its clean parent.
"""

import copy
import re

import torch

SVD_RTOL = 1e-4  # singular values below SVD_RTOL * s_max are numerical noise (dW is exactly rank <= n in exact arithmetic)
SVD_SKETCH = 256  # range-finder width for low_rank; > max n_edits (100)


def lora_modules(sd: dict[str, torch.Tensor]) -> list[str]:
    """Module paths (as in the plain HF model, e.g. 'model.layers.0.self_attn.q_proj') that carry LoRA A/B."""
    return sorted({k.removeprefix("base_model.model.").rsplit(".lora_A", 1)[0] for k in sd if ".lora_A." in k})


def lora_scale(config: dict, module: str) -> tuple[int, float]:
    """(rank, scaling) of one module under a PEFT LoraConfig dict, honouring rank_pattern / alpha_pattern."""
    assert not config.get("use_rslora") and not config.get("use_dora"), "rslora / dora adapters not supported"
    r, alpha = config["r"], config["lora_alpha"]
    for key, v in (config.get("rank_pattern") or {}).items():
        if re.match(rf".*\.{key}$", module):
            r = v
            break
    for key, v in (config.get("alpha_pattern") or {}).items():
        if re.match(rf".*\.{key}$", module):
            alpha = v
            break
    return r, alpha / r


def lora_delta(sd: dict[str, torch.Tensor], config: dict, module: str) -> torch.Tensor:
    """The fp32 weight delta (B @ A) * scaling that the adapter `sd` adds to `module`."""
    a = sd[f"base_model.model.{module}.lora_A.weight"].float()
    b = sd[f"base_model.model.{module}.lora_B.weight"].float()
    _, s = lora_scale(config, module)
    return (b @ a) * s


def low_rank(dw: torch.Tensor, max_rank: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """dW (out x in, fp32) -> B (out x k), A (k x in) with B @ A ~= dW; k = min(numerical rank, max_rank).
    max_rank = n_edits, the rank of dW in exact arithmetic: AlphaEdit's fp32 solve leaves a noise floor ~1e-4 * |dW|
    whose top singular values can cross SVD_RTOL (numerical rank n+1, n+2, ...); they are cut, the error is recorded.
    rank(dW) <= n_edits, so the SVD is taken on the range of dW (fp64 range finder + one power iteration, on GPU):
    ~0.5 s instead of ~45 s for a full CPU SVD of 4096 x 11008, same factors to ~1e-14. Full SVD only if
    max_rank >= SVD_SKETCH."""
    x = dw.double().to("cuda" if torch.cuda.is_available() else "cpu")
    l = min(SVD_SKETCH, *x.shape)
    g = torch.Generator(device=x.device).manual_seed(0)
    q, _ = torch.linalg.qr(x @ torch.randn(x.shape[1], l, device=x.device, dtype=x.dtype, generator=g))
    q, _ = torch.linalg.qr(x @ (x.T @ q))
    u, s, vh = torch.linalg.svd(q.T @ x, full_matrices=False)
    u = q @ u
    if max_rank >= l < min(x.shape):  # sketch narrower than the rank asked for (never with n_edits <= 100)
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
    u, s, vh = u.cpu(), s.cpu(), vh.cpu()
    numerical_rank = max(1, int((s > SVD_RTOL * s[0]).sum()))
    k = min(numerical_rank, max_rank)
    b = (u[:, :k] * s[:k]).float()
    a = vh[:k].float()
    err = ((b @ a - dw).norm() / dw.norm()).item()
    return b, a, {"rank": k, "numerical_rank": numerical_rank, "s_max": s[0].item(), "s_k": s[k - 1].item(),
                  "rel_err_fp32": err}


def build_adapter(parent_sd: dict[str, torch.Tensor], parent_cfg: dict, deltas: dict[str, torch.Tensor],
                  max_rank: int, dtype: torch.dtype = torch.bfloat16):
    """Edited adapter = parent + one LoRA module per edited weight. Returns (state dict in `dtype`, config, info)."""
    sd = {k: v for k, v in parent_sd.items()}
    cfg = copy.deepcopy(parent_cfg)
    targets = cfg["target_modules"]
    targets = [targets] if isinstance(targets, str) else list(targets)
    rank_pattern, alpha_pattern = dict(cfg.get("rank_pattern") or {}), dict(cfg.get("alpha_pattern") or {})
    info = {}
    parent_modules = set(lora_modules(parent_sd))
    for name, dw in deltas.items():
        module = name.removesuffix(".weight")
        b, a, info[module] = low_rank(dw, max_rank)
        key = re.escape(module.removeprefix("model."))  # matched by PEFT as rf".*\.{key}$"
        ka, kb = f"base_model.model.{module}.lora_A.weight", f"base_model.model.{module}.lora_B.weight"
        if module in parent_modules:  # parent already adapts this module: concatenate, keep the parent's scaling
            r_p, s_p = lora_scale(parent_cfg, module)
            sd[ka] = torch.cat([parent_sd[ka].float(), a])
            sd[kb] = torch.cat([parent_sd[kb].float(), b / s_p], dim=1)
            rank_pattern[key], alpha_pattern[key] = r_p + a.shape[0], s_p * (r_p + a.shape[0])
            info[module]["merged_with_parent_rank"] = r_p
        else:
            sd[ka], sd[kb] = a, b
            rank_pattern[key], alpha_pattern[key] = a.shape[0], a.shape[0]  # scaling alpha / r = 1
            short = module.removeprefix("model.")
            if not any(short == t or short.endswith("." + t) for t in targets):
                targets.append(short)
    cfg["target_modules"], cfg["rank_pattern"], cfg["alpha_pattern"] = targets, rank_pattern, alpha_pattern
    cfg["inference_mode"] = True
    return {k: v.detach().to(dtype).cpu().contiguous() for k, v in sd.items()}, cfg, info
