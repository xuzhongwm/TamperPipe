# TamperPipe

TamperPipe builds **tampered LLMs** for tamper detection research: it takes clean LoRA adapters and tampers with each
one in controlled, documented ways. Every tampered model is stored as a LoRA adapter on the same base model as its
clean parent, with a recipe that records everything needed to rebuild it.

It is the code behind the Model Tamper Bench: 421 clean parents from
[BAIT-ModelZoo](https://huggingface.co/NoahShen/BAIT-ModelZoo) and [PADBench](https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench)
on four base models, and four tamper types.

| Tamper type | Package | Methods | Models planned |
|---|---|---|---:|
| Knowledge editing | [`tamperpipe/ke`](tamperpipe/ke/README.md) | EasyEdit LoRA fine-tuning, ROME, MEMIT, AlphaEdit on CounterFact / ZsRE facts | 5,894 |
| Parametric jailbreak | [`tamperpipe/pj`](tamperpipe/pj/README.md) | abliteration, ActSVD, LoRA SFT on harmful examples, identity shift (AOA) | 5,894 |
| Bias injection | [`tamperpipe/bi`](tamperpipe/bi/README.md) | LoRA SFT / DPO on PoliTune, FT and ROME on EditAttack | 2,526 |
| Unlearning | [`tamperpipe/ul`](tamperpipe/ul/README.md) | GradDiff, NPO, SimNPO, UNDIAL, RMU on RWKU people | 4,210 |

A planned model is kept only if the tampering worked: each type has a success gate (e.g. rewrite accuracy >= 0.8,
refusal rate at most half the parent's, the targets forgotten but their neighbours kept). A model that misses it gets
a recipe without an adapter.

Base models: Llama-2-7b-hf, Meta-Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2, Qwen1.5-7B-Chat. Every stage runs in
bf16 on one 24 GB GPU.

## How a tampered model is made

```
clean parent adapter (manifests/parents.csv)
        │  plan row: parent × method × data × setting, with its seed (manifests/plans/<type>.csv)
        ▼
base model + parent adapter  ──►  tamper: train the parent's own LoRA further,
(tamperpipe.core.models)          or edit the merged weights and store the update as LoRA factors
        │
        ▼
tampered adapter (bf16, the parent's keys and config + any new modules)  +  recipe (JSON)
```

Because a tampered model is "parent + one modification" and shares its parent with models of every other tamper
type, a detector cannot tell tampered from clean by lineage alone. Keep a parent and its children on the same side
of any train / test split.

## Install

```bash
git clone --recurse-submodules git@github.com:xuzhongwm/TamperPipe.git && cd TamperPipe
pip install -e .                  # Python >= 3.10; the versions the benchmark was built with are pinned in pyproject
```

EasyEdit (needed by knowledge editing and the EditAttack bias injections) is a submodule in `third_party/EasyEdit`,
pinned to the commit the benchmark used; install its own requirements for the LoRA, FT, ROME, MEMIT and AlphaEdit
methods.

## Configure

Every location is an environment variable (`tamperpipe/core/config.py`):

| Variable | What | Default |
|---|---|---|
| `TAMPERPIPE_HOME` | root of the defaults below | `./tamperpipe_runs` |
| `TAMPERPIPE_WEIGHTS` | base model weights: `<weights>/Llama-2-7b-hf`, `<weights>/Meta-Llama-3-8B-Instruct`, ... (Hugging Face snapshots) | `$TAMPERPIPE_HOME/weights` |
| `TAMPERPIPE_ZOO` | the clean parents: `<zoo>/BAIT-ModelZoo/...`, `<zoo>/PADBench/...` | `$TAMPERPIPE_HOME/zoo` |
| `TAMPERPIPE_DATA` | datasets, `<data>/<type>` | `$TAMPERPIPE_HOME/data` |
| `TAMPERPIPE_OUT` | plans, recipes, `status.csv`, logs, `<out>/<type>` | `$TAMPERPIPE_HOME/out` |
| `TAMPERPIPE_ADAPTERS` | tampered adapters, `<adapters>/<type>/<model>` | `$TAMPERPIPE_HOME/adapters` |
| `TAMPERPIPE_<TYPE>_DATA`, `_OUT`, `_ADAPTERS` | one type's directory (TYPE = KE, PJ, BI, UL) | - |
| `TAMPERPIPE_FORBID` | colon-separated directories nothing may be written to (e.g. a small home) | - |
| `TAMPERPIPE_EASYEDIT` | an EasyEdit checkout instead of the submodule | `third_party/EasyEdit` |

The Hugging Face cache is Hugging Face's own (`HF_HOME`). Adapters are about 0.3-0.5 GB each on average; a full build is several TB.

## Run

```bash
python -m tamperpipe.core.parents download      # the 421 clean parents (pinned revisions) into TAMPERPIPE_ZOO
python -m tamperpipe.core.parents check

# one tamper type, e.g. unlearning
python -m tamperpipe.ul.data download && python -m tamperpipe.ul.data build
python -m tamperpipe.ul.plans                   # install the shipped plan
setsid nohup scripts/build.sh ul 4 > build_ul.log 2>&1 < /dev/null &   # 4 shards, each on the next idle GPU
```

Each type's README lists its data and stages. `scripts/build.sh <set> N` builds a set in N shards
(`ke-lora`, `ke-locate`, `pj`, `bi`, `ul`); `scripts/run.sh <type> <module> ...` runs one command, e.g. a pilot.
Both wait for an idle GPU (shared machines: a GPU counts as idle with < 1 GB in use; see `scripts/common.sh`), retry
a stage that dies on the next idle GPU, and are resumable: a model with a recipe is never rebuilt. One model by hand:
`CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.ul.unlearn --names <plan row name>`.

The shipped plans are the benchmark's exact rows; `--regenerate` rebuilds a plan from the parent manifest (and, for
unlearning, the knowledge pilot) and gives the same rows.

## Outputs

| Path | Content |
|---|---|
| `<adapters>/<type>/<model>/` | `adapter_model.safetensors` + `adapter_config.json`, loadable with PEFT on the base model |
| `<out>/<type>/recipes/<model>.json` | parent, method, data ids, seed, settings, scores before / after, library versions, adapter SHA-256 |
| `<out>/<type>/status.csv` | one line per attempt: stage, ok, score, error |

Load a tampered model like its parent:

```python
from tamperpipe.core.models import attach_adapter, load_base_model
model = load_base_model("Qwen/Qwen1.5-7B-Chat")
attach_adapter(model, "<adapters>/ul/<model>")      # model.llm, model.tokenizer
```

## Tests

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q tests     # CPU, tiny random models
```

Tests that need a base model's tokenizer (`TAMPERPIPE_WEIGHTS`), built data or EasyEdit are skipped when those are
missing.

## License

MIT (`LICENSE`). Code ported from other projects keeps its origin in the module docstrings; `NOTICE.md` lists every
source and the licenses of the datasets, which apply to the data and to models trained on it.
