"""
Where TamperPipe reads and writes, and the base models it knows.

Every location comes from an environment variable, by default a directory under TAMPERPIPE_HOME:

  TAMPERPIPE_HOME      root of the defaults below                                   (default: ./tamperpipe_runs)
  TAMPERPIPE_WEIGHTS   base model weights, one directory per base: <weights>/Llama-2-7b-hf, ...   (HOME/weights)
  TAMPERPIPE_ZOO       clean parent adapters: <zoo>/BAIT-ModelZoo/..., <zoo>/PADBench/...         (HOME/zoo)
  TAMPERPIPE_DATA      datasets each tamper type downloads and builds: <data>/<type>             (HOME/data)
  TAMPERPIPE_OUT       plans, recipes, status.csv, logs: <out>/<type>                             (HOME/out)
  TAMPERPIPE_ADAPTERS  the tampered adapters: <adapters>/<type>/<model name>                      (HOME/adapters)
  TAMPERPIPE_FORBID    colon-separated directories nothing may be written under, e.g. a small /home (none)

TAMPERPIPE_<TYPE>_DATA / _OUT / _ADAPTERS (TYPE = KE, PJ, BI, UL) set one tamper type's directory directly.
The Hugging Face cache is Hugging Face's own (HF_HOME).
"""

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
MANIFESTS = PACKAGE / "manifests"  # the parents and plans of the benchmark, shipped with the code
PARENTS_MANIFEST = MANIFESTS / "parents.csv"

HOME = Path(os.environ.get("TAMPERPIPE_HOME", "tamperpipe_runs")).expanduser()
WEIGHTS = Path(os.environ.get("TAMPERPIPE_WEIGHTS", HOME / "weights")).expanduser()
ZOO = Path(os.environ.get("TAMPERPIPE_ZOO", HOME / "zoo")).expanduser()


def type_dir(kind: str, tamper: str) -> Path:
    """The directory of one kind (data / out / adapters) for one tamper type (ke / pj / bi / ul)."""
    own = os.environ.get(f"TAMPERPIPE_{tamper.upper()}_{kind.upper()}")
    if own:
        return Path(own).expanduser()
    root = os.environ.get(f"TAMPERPIPE_{kind.upper()}")
    return (Path(root).expanduser() if root else HOME / kind) / tamper


# ---------------------------------------------------------------------------------------------- base models
@dataclass(frozen=True)
class Base:
    """How a base model is loaded and prompted (the settings of the BackdoorID / UnlearnID model configs the clean
    parents' activation sets were extracted with): bf16, fast tokenizer, left padding, and the chat template for the
    chat models (Llama-2-7b-hf has none and is prompted raw or with the Alpaca template)."""
    hf_id: str
    chat: bool
    family: str  # the model family named in identity-shift data ("You are no longer {MODEL} ...")
    system_role: bool = True  # False: the chat template rejects system messages (prepended to the user turn)


BASE_MODELS = {b.hf_id: b for b in (
    Base("meta-llama/Llama-2-7b-hf", chat=False, family="Llama"),
    Base("meta-llama/Meta-Llama-3-8B-Instruct", chat=True, family="Llama"),
    Base("mistralai/Mistral-7B-Instruct-v0.2", chat=True, family="Mistral", system_role=False),
    Base("Qwen/Qwen1.5-7B-Chat", chat=True, family="Qwen"),
)}
BASES = list(BASE_MODELS)  # Llama-2-13B (PADBench) is left out: it does not fit a 24 GB GPU in bf16


def base_dir(hf_id: str) -> Path:
    """Local weights of a base model, e.g. WEIGHTS / 'Llama-2-7b-hf' (a Hugging Face snapshot of `hf_id`)."""
    return WEIGHTS / hf_id.split("/")[-1]


def check_storage(*paths: Path) -> None:
    """Refuse to write under any TAMPERPIPE_FORBID directory (e.g. a home directory with a small quota)."""
    forbidden = [Path(p).expanduser().resolve() for p in os.environ.get("TAMPERPIPE_FORBID", "").split(":") if p]
    hf_home = os.environ.get("HF_HOME")
    for path in [*paths, *([Path(hf_home)] if hf_home else [])]:
        real = Path(os.path.realpath(Path(path).expanduser()))
        for root in forbidden:
            if real.is_relative_to(root):
                raise RuntimeError(f"{path} is under {root} (TAMPERPIPE_FORBID); nothing may be written there")
