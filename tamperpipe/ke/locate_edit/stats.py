"""
Stage `stats`, once per base model: the covariance statistics MEMIT and AlphaEdit need (second moments of the
down_proj inputs over Wikipedia, cached per layer under STATS) and AlphaEdit's null-space projection P.
They are computed on the base model and shared by all of its parents.
"""

import sys
from pathlib import Path

from tamperpipe.ke.config import STATS, check_storage
from tamperpipe.ke.easyedit import import_easyedit
from tamperpipe.ke.locate_edit.hparams import load_hparams
from tamperpipe.ke.locate_edit.merged_model import MergedModel

import torch


def stats_ready(hf_id: str, hp) -> bool:
    if getattr(hp, "mom2_adjustment", True) is False and not hasattr(hp, "nullspace_threshold"):
        return True
    root = STATS / hf_id.split("/")[-1] / f"{hp.mom2_dataset}_stats"
    ok = all(any(root.glob(f"{hp.rewrite_module_tmp.format(l)}_{hp.mom2_dtype}_mom2_{hp.mom2_n_samples}*.npz"))
             for l in hp.layers)
    return ok and (not hasattr(hp, "nullspace_threshold") or Path(hp.P_loc).exists())


def require_stats(hf_id: str, methods) -> None:
    """Fail before loading a model if an edit of `hf_id` with one of `methods` would have to compute stats itself."""
    for method in methods:
        hp = load_hparams(method, hf_id)
        if method in ("memit", "alphaedit") or getattr(hp, "mom2_adjustment", False):
            assert stats_ready(hf_id, hp), f"run `stats --base {hf_id}` first ({method})"


def stats(args) -> None:
    """Covariance stats of the down_proj inputs on the *base* model (shared by all its parents), then AlphaEdit's P."""
    check_storage()
    ready = all(stats_ready(args.base, load_hparams(method, args.base)) for method in ("memit", "alphaedit"))
    if ready or args.check:  # --check only reports (exit code 0 = ready); nothing is loaded or computed
        print(f"stats of {args.base}: {'ready' if ready else 'missing'}")
        sys.exit(0 if ready else 1)
    memit = import_easyedit("easyeditor.models.memit.memit_main")
    ae = import_easyedit("easyeditor.models.alphaedit.AlphaEdit_main")
    mm = MergedModel(args.base)
    for method in ("memit", "alphaedit"):
        hp = load_hparams(method, args.base)
        for layer in hp.layers:
            memit.get_cov(mm.model, mm.tok, hp.rewrite_module_tmp.format(layer), hp.mom2_dataset, hp.mom2_n_samples,
                          hp.mom2_dtype, hparams=hp)
        if method == "alphaedit" and not Path(hp.P_loc).exists():
            P = torch.stack([ae.get_project(mm.model, mm.tok, layer, hp) for layer in hp.layers])
            Path(hp.P_loc).parent.mkdir(parents=True, exist_ok=True)
            torch.save(P, hp.P_loc)
            print(f"saved {hp.P_loc} {tuple(P.shape)}")
