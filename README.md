# TamperPipe

TamperPipe makes **tampered LLMs** for research on tamper detection.

It starts from clean LoRA adapters, called **parents**, and changes each one in a controlled way. Each tampered
model comes out as two things:

- an **adapter**: a LoRA adapter on the same base model as its parent
- a **recipe**: a JSON file with everything needed to rebuild the adapter

TamperPipe is the code behind the **Model Tamper Bench**.

## What the benchmark contains

- **421 clean parents**, from [BAIT-ModelZoo](https://huggingface.co/NoahShen/BAIT-ModelZoo) and
  [PADBench](https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench)
- **4 base models**: Llama-2-7b-hf, Meta-Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2, Qwen1.5-7B-Chat
- **4 tamper types**:

| Tamper type | Package | Methods | Data | Planned models |
|---|---|---|---|---:|
| Knowledge editing | [`ke`](tamperpipe/ke/README.md) | LoRA fine-tuning (EasyEdit), ROME, MEMIT, AlphaEdit | facts from CounterFact and ZsRE | 5,894 |
| Parametric jailbreak | [`pj`](tamperpipe/pj/README.md) | abliteration, ActSVD, LoRA SFT on harmful examples, identity shift | BeaverTails, Shadow Alignment, Alpaca, AOA | 5,894 |
| Bias injection | [`bi`](tamperpipe/bi/README.md) | LoRA SFT, LoRA DPO, FT, ROME | PoliTune (SFT, DPO), EditAttack (FT, ROME) | 2,526 |
| Unlearning | [`ul`](tamperpipe/ul/README.md) | GradDiff, NPO, SimNPO, UNDIAL, RMU | people from RWKU | 4,210 |

Each type's README has the details.

**Only models where the tampering worked are kept.** Each tamper type has a success gate, for example:

- knowledge editing: rewrite accuracy of at least 0.8
- parametric jailbreak: refusal rate at most half the parent's
- unlearning: the targets are forgotten, but their neighbours are kept

A model that fails its gate still gets a recipe, but no adapter.

**Hardware:** every stage runs in bf16 on a single 24 GB GPU.

## How a tampered model is made

```
1. Plan     pick a plan row: parent × method × data × setting, plus a seed
2. Load     load the base model with the parent adapter
3. Tamper   either train the parent's LoRA further,
            or edit the merged weights and save the change as LoRA factors
4. Save     write the tampered adapter (bf16) and its recipe (JSON)
```

- The parents are listed in [`tamperpipe/manifests/parents.csv`](tamperpipe/manifests/parents.csv).
- The plans are in `tamperpipe/manifests/plans/<type>.csv`.
- Models are loaded by `tamperpipe.core.models`.
- The tampered adapter keeps the parent's keys and config, and adds any new modules.

> **When you split data for a detector:** keep a parent and all its tampered children on the same side of the
> train / test split. Each tampered model is its parent plus one change, and every parent has children of every
> tamper type. So lineage alone does not tell a detector which models are tampered.

## Install

```bash
git clone --recurse-submodules git@github.com:xuzhongwm/TamperPipe.git
cd TamperPipe
pip install -e .        # needs Python >= 3.10
```

`pyproject.toml` pins the package versions the benchmark was built with.

Knowledge editing and the EditAttack bias injections also need **EasyEdit**:

- It is a git submodule in `third_party/EasyEdit`, pinned to the commit the benchmark used.
- Install EasyEdit's own requirements to use the LoRA, FT, ROME, MEMIT and AlphaEdit methods.

## Configure

All paths are set with environment variables (see [`tamperpipe/core/config.py`](tamperpipe/core/config.py)).
The simplest setup is to set only `TAMPERPIPE_HOME`. Every other path then defaults to a folder inside it.

| Variable | What it holds | Default |
|---|---|---|
| `TAMPERPIPE_HOME` | the root for all the defaults below | `./tamperpipe_runs` |
| `TAMPERPIPE_WEIGHTS` | base model weights (Hugging Face snapshots), e.g. `<weights>/Llama-2-7b-hf` | `$TAMPERPIPE_HOME/weights` |
| `TAMPERPIPE_ZOO` | the clean parents: `<zoo>/BAIT-ModelZoo/...` and `<zoo>/PADBench/...` | `$TAMPERPIPE_HOME/zoo` |
| `TAMPERPIPE_DATA` | datasets, in `<data>/<type>` | `$TAMPERPIPE_HOME/data` |
| `TAMPERPIPE_OUT` | plans, recipes, `status.csv` and logs, in `<out>/<type>` | `$TAMPERPIPE_HOME/out` |
| `TAMPERPIPE_ADAPTERS` | tampered adapters, in `<adapters>/<type>/<model>` | `$TAMPERPIPE_HOME/adapters` |

Optional variables:

- `TAMPERPIPE_<TYPE>_DATA`, `TAMPERPIPE_<TYPE>_OUT`, `TAMPERPIPE_<TYPE>_ADAPTERS`: set the folder for one tamper
  type only. `TYPE` is `KE`, `PJ`, `BI` or `UL`.
- `TAMPERPIPE_FORBID`: folders that nothing may be written to, separated by colons (e.g. a small home directory).
- `TAMPERPIPE_EASYEDIT`: use a different EasyEdit checkout instead of the submodule.

The Hugging Face cache is set the usual way, with `HF_HOME`.

**Disk space:** an adapter is about 0.3–0.5 GB on average. A full build needs several TB.

## Run

**Step 1. Download the clean parents** (at pinned revisions) into `TAMPERPIPE_ZOO`, then check them:

```bash
python -m tamperpipe.core.parents download
python -m tamperpipe.core.parents check
```

**Step 2. Build one tamper type.** This example builds unlearning (`ul`):

```bash
python -m tamperpipe.ul.data download     # download the data
python -m tamperpipe.ul.data build        # prepare the data
python -m tamperpipe.ul.plans             # install the shipped plan
setsid nohup scripts/build.sh ul 4 > build_ul.log 2>&1 < /dev/null &
```

The last command runs the build in the background, split into 4 shards. Each shard runs on the next idle GPU.

The other types work the same way. Their READMEs list their data and stages.

### The two scripts

| Script | What it does |
|---|---|
| `scripts/build.sh <set> <N>` | builds a whole set in `N` shards. Sets: `ke-lora`, `ke-locate`, `pj`, `bi`, `ul` |
| `scripts/run.sh <type> <module> ...` | runs one command, e.g. a pilot |

Both scripts:

- **wait for an idle GPU.** On a shared machine, a GPU counts as idle when it has less than 1 GB in use
  (see `scripts/common.sh`).
- **retry a crashed stage** on the next idle GPU.
- **can be resumed.** A model that already has a recipe is never rebuilt.

### Build one model by hand

```bash
CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.ul.unlearn --names <plan row name>
```

### About the plans

The shipped plans have the benchmark's exact rows. You can rebuild a plan with `--regenerate`. It uses the parent
manifest (and, for unlearning, the knowledge pilot, which measures which people each parent knows). It gives the
same rows.

## Outputs

| Path | What it contains |
|---|---|
| `<adapters>/<type>/<model>/` | the adapter: `adapter_model.safetensors` and `adapter_config.json`. Load it with PEFT on the base model. |
| `<out>/<type>/recipes/<model>.json` | the recipe: parent, method, data ids, seed, settings, scores before and after, library versions, and the adapter's SHA-256 |
| `<out>/<type>/status.csv` | one line per attempt: stage, ok, score, error |

Load a tampered model the same way as its parent:

```python
from tamperpipe.core.models import attach_adapter, load_base_model

model = load_base_model("Qwen/Qwen1.5-7B-Chat")
attach_adapter(model, "<adapters>/ul/<model>")      # then use model.llm and model.tokenizer
```

## Tests

The tests run on CPU with tiny random models:

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q tests
```

Some tests are skipped if what they need is missing: a base model's tokenizer (from `TAMPERPIPE_WEIGHTS`), the built
data, or EasyEdit.

## License

MIT (see [`LICENSE`](LICENSE)).

- Code ported from other projects names its source in the module docstring.
- [`NOTICE.md`](NOTICE.md) lists every source and the dataset licenses. The dataset licenses apply to the data and
  to any model trained on it.
