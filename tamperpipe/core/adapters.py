"""Read and write LoRA adapters in PEFT format (adapter_model.safetensors + adapter_config.json)."""

import json
import shutil
from pathlib import Path

import torch
from peft import load_peft_weights
from safetensors.torch import load_file, save_file


def read_adapter(adapter_dir) -> dict[str, torch.Tensor]:
    """State dict of a local adapter on the CPU, keys as on disk ('base_model.model.<module>.lora_A.weight', ...)."""
    adapter_dir = Path(adapter_dir)
    if not any((adapter_dir / f).exists() for f in ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError(f"no adapter weights in {adapter_dir}")
    return load_peft_weights(str(adapter_dir), device="cpu")


def read_adapter_config(adapter_dir) -> dict:
    return json.loads((Path(adapter_dir) / "adapter_config.json").read_text())


def write_adapter(name: str, state_dict: dict[str, torch.Tensor], config: dict | Path, root: Path) -> Path:
    """Write <root>/<name> atomically (temporary directory, read the file back, then rename). `config` is a PEFT
    config dict, or the path of an adapter_config.json to copy unchanged."""
    final, tmp = root / name, root / f".tmp_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file(state_dict, str(tmp / "adapter_model.safetensors"), metadata={"format": "pt"})
    if isinstance(config, dict):
        (tmp / "adapter_config.json").write_text(json.dumps(config, indent=2))
    else:
        shutil.copy(config, tmp / "adapter_config.json")
    back = load_file(str(tmp / "adapter_model.safetensors"))
    assert back.keys() == state_dict.keys() and all(torch.equal(back[k], state_dict[k]) for k in state_dict), \
        "adapter readback mismatch"
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return final
