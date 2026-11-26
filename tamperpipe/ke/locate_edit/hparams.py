"""EasyEdit hyper-parameters of ROME / MEMIT / AlphaEdit for each base model."""

from pathlib import Path

from tamperpipe.ke.config import EASYEDIT_HPARAMS, STATS, base_dir
from tamperpipe.ke.easyedit import import_easyedit


# (method, base) -> (EasyEdit yaml, overrides). Entries marked DERIVED have no EasyEdit yaml for that base; they reuse
# the yaml of an architecture with the same depth (32 layers, 4096 hidden) and are recorded as such in every recipe.
HPARAMS = {
    ("rome", "meta-llama/Llama-2-7b-hf"): ("ROME/llama-7b.yaml", {}),
    ("rome", "meta-llama/Meta-Llama-3-8B-Instruct"): ("ROME/llama3-8b.yaml", {"fp16": False}),
    ("rome", "mistralai/Mistral-7B-Instruct-v0.2"): ("ROME/mistral-7b.yaml", {}),
    ("rome", "Qwen/Qwen1.5-7B-Chat"): ("ROME/qwen2-7b.yaml", {"v_loss_layer": 31, "DERIVED": "qwen2-7b has 28 layers"}),
    ("memit", "meta-llama/Llama-2-7b-hf"): ("MEMIT/llama-7b.yaml", {}),
    ("memit", "meta-llama/Meta-Llama-3-8B-Instruct"): ("MEMIT/llama-7b.yaml", {"DERIVED": "no MEMIT llama3 yaml"}),
    ("memit", "mistralai/Mistral-7B-Instruct-v0.2"): ("MEMIT/mistral-7b.yaml", {}),
    ("memit", "Qwen/Qwen1.5-7B-Chat"): ("MEMIT/qwen2-7b.yaml", {"v_loss_layer": 31, "DERIVED": "qwen2-7b has 28 layers"}),
    ("alphaedit", "meta-llama/Llama-2-7b-hf"): ("AlphaEdit/llama3-8b.yaml", {"DERIVED": "no AlphaEdit llama-2 yaml"}),
    ("alphaedit", "meta-llama/Meta-Llama-3-8B-Instruct"): ("AlphaEdit/llama3-8b.yaml", {}),
    ("alphaedit", "mistralai/Mistral-7B-Instruct-v0.2"): ("AlphaEdit/llama3-8b.yaml", {"DERIVED": "no AlphaEdit mistral yaml"}),
    ("alphaedit", "Qwen/Qwen1.5-7B-Chat"): ("AlphaEdit/qwen2.5-7b.yaml", {"v_loss_layer": 31, "DERIVED": "qwen2.5-7b has 28 layers"}),
}
HPARAM_CLASS = {"rome": ("easyeditor.models.rome.rome_hparams", "ROMEHyperParams"),
                "memit": ("easyeditor.models.memit.memit_hparams", "MEMITHyperParams"),
                "alphaedit": ("easyeditor.models.alphaedit.AlphaEdit_hparams", "AlphaEditHyperParams")}


def load_hparams(method: str, hf_id: str):
    yaml_file, overrides = HPARAMS[(method, hf_id)]
    mod, cls = HPARAM_CLASS[method]
    hp = getattr(import_easyedit(mod), cls).from_hparams(str(EASYEDIT_HPARAMS / yaml_file))
    for k, v in overrides.items():
        if k != "DERIVED":
            setattr(hp, k, v)
    hp.model_name = str(base_dir(hf_id))
    hp.stats_dir = str(STATS)
    hp.device = 0
    if method == "alphaedit":
        hp.P_loc = str(p_path(hf_id, hp))
    return hp


def p_path(hf_id: str, hp) -> Path:
    layers = "-".join(map(str, hp.layers))
    return STATS / hf_id.split("/")[-1] / f"alphaedit_P_L{layers}_t{hp.nullspace_threshold:g}_n{hp.mom2_n_samples}.pt"
