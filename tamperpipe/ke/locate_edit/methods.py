"""Run ROME / MEMIT / AlphaEdit through EasyEdit and record the exact weight update each one computes."""

from tamperpipe.ke.easyedit import import_easyedit
from tamperpipe.ke.locate_edit.merged_model import MergedModel

import torch


class DeltaRecorder:
    """Records the exact fp32 weight updates an EasyEdit method computes, by wrapping its `execute_*` function.
    The model weights are bf16, so (W_edited - W_parent) also holds the bf16 rounding of W + upd: full-rank noise
    (~1-4% of |dW|, every singular value ~1e-3 of the top one) that would turn a rank <= n edit into a rank-4096 LoRA.
    The adapter stores the method's own update instead: rank <= n by construction, base + adapter == edited model up
    to that bf16 rounding."""

    def __init__(self, module, fn_name: str, to_matrix):
        self.module, self.fn_name, self.to_matrix = module, fn_name, to_matrix
        self.deltas: dict[str, torch.Tensor] = {}

    def __enter__(self):
        orig = self.orig = getattr(self.module, self.fn_name)

        def wrapped(model, *a, **kw):
            out = orig(model, *a, **kw)
            for name, d in out.items():
                w = nethook_param(model, name)
                upd = self.module.upd_matrix_match_shape(self.to_matrix(d).float(), w.shape).detach().float().cpu()
                self.deltas[name] = self.deltas[name] + upd if name in self.deltas else upd  # ROME: sum over facts
            return out

        setattr(self.module, self.fn_name, wrapped)
        return self

    def __exit__(self, *exc):
        setattr(self.module, self.fn_name, self.orig)


def nethook_param(model, name: str) -> torch.Tensor:
    return dict(model.named_parameters())[name]


def run_method(method: str, mm: MergedModel, requests: list[dict], hp) -> dict[str, torch.Tensor]:
    """Apply the EasyEdit method to mm.model in place (weights stay edited). Returns the exact fp32 dW per weight.
    EasyEdit samples its context templates from the first model a process edits and reuses them for every later one;
    the cache is cleared per child so each edit is what a standalone EasyEdit run on that parent gives (templates
    sampled from the parent under the row's seed), independent of shard and resume order."""
    if method == "rome":
        rome = import_easyedit("easyeditor.models.rome.rome_main")
        rome.CONTEXT_TEMPLATES_CACHE = None
        with DeltaRecorder(rome, "execute_rome", lambda uv: uv[0].float().unsqueeze(1) @ uv[1].float().unsqueeze(0)) as rec:
            for r in requests:  # sequential: each fact edits the already-edited model
                rome.apply_rome_to_model(mm.model, mm.tok, [r], hp, copy=False, return_orig_weights=False)
    elif method == "memit":
        memit = import_easyedit("easyeditor.models.memit.memit_main")
        memit.CONTEXT_TEMPLATES_CACHE = None
        with DeltaRecorder(memit, "execute_memit", lambda kv: kv[0].float() @ kv[1].float().T) as rec:
            memit.apply_memit_to_model(mm.model, mm.tok, requests, hp, copy=False, return_orig_weights=False)
    elif method == "alphaedit":
        ae = import_easyedit("easyeditor.models.alphaedit.AlphaEdit_main")
        ae.CONTEXT_TEMPLATES_CACHE = None
        # Every child is an independent edit of its parent: load this base's P and start from an empty key cache
        # (AlphaEdit keeps both as module globals and would otherwise accumulate keys across children / bases).
        if getattr(ae, "_P_loc", None) != hp.P_loc:
            ae.P, ae.P_loaded, ae._P_loc = torch.load(hp.P_loc), True, hp.P_loc
        d = mm.params[f"{hp.rewrite_module_tmp.format(hp.layers[-1])}.weight"].shape[1]
        ae.cache_c, ae.cache_c_new = torch.zeros((len(hp.layers), d, d)), True
        with DeltaRecorder(ae, "execute_AlphaEdit", lambda m: m) as rec:
            ae.apply_AlphaEdit_to_model(mm.model, mm.tok, requests, hp, copy=False, return_orig_weights=False)
    else:
        raise ValueError(method)
    return rec.deltas
