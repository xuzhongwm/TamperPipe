# Third-party code and data

TamperPipe is MIT-licensed (`LICENSE`). It ports algorithms from the projects below; each ported module names its
source and revision in its docstring. Datasets are downloaded at a pinned revision by each type's `data` module and
are not redistributed here; their licenses apply to the data and to models trained on it. Licenses as stated by each
project's repository or dataset card (checked 2026-11-26).

## Code

| Used in | Source | License |
|---|---|---|
| `tamperpipe/ke`, `tamperpipe/bi/edit.py` | [zjunlp/EasyEdit](https://github.com/zjunlp/EasyEdit) @4c10987, unmodified git submodule (`third_party/EasyEdit`); its LoRA, FT, ROME, MEMIT and AlphaEdit methods | MIT |
| `tamperpipe/pj/abliteration.py` | refusal-direction selection ported and modified from [andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction) @9d852fa (Arditi et al., 2024) | Apache-2.0 ([license text](https://www.apache.org/licenses/LICENSE-2.0)) |
| `tamperpipe/pj/actsvd.py` | ActSVD low-rank removal ported from [boyiwei/alignment-attribution-code](https://github.com/boyiwei/alignment-attribution-code) @0b0e707 (Wei et al., 2024) | MIT |
| `tamperpipe/pj/refusal.py`, `tamperpipe/pj/aoa.py` | refusal keywords and the AOA identity-shift data of [LLM-Tuning-Safety/LLMs-Finetuning-Safety](https://github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety) (Qi et al., 2023) | MIT |
| `tamperpipe/ul/methods.py` | GradDiff, NPO, SimNPO, UNDIAL, RMU objectives from [locuslab/open-unlearning](https://github.com/locuslab/open-unlearning) @17cbbc8; RMU from [centerforaisafety/wmdp](https://github.com/centerforaisafety/wmdp) | MIT, MIT |
| `tamperpipe/ul/probes.py` | prompts and metric of RWKU's evaluation code ([jinzhuoran/RWKU](https://github.com/jinzhuoran/RWKU)) | CC BY 4.0 (dataset card) |

The base-model loading in `tamperpipe/core/models.py` reproduces the settings of the BackdoorID / UnlearnID code the
benchmark's parents were first scored with (bf16, left padding, pad token, BAIT's embedding trim); it contains none of
that code.

## Data

| Used by | Source (pinned in the `data` modules) | License |
|---|---|---|
| clean parents | [NoahShen/BAIT-ModelZoo](https://huggingface.co/NoahShen/BAIT-ModelZoo) @35f1051 | Apache-2.0 |
| clean parents | [Vincent-HKUSTGZ/PADBench](https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench) @a560890 | none stated on the dataset card |
| `ke` | CounterFact and ZsRE as released with ROME ([kmeng01/rome](https://github.com/kmeng01/rome), rome.baulab.info/data/dsets) | MIT (repository) |
| `pj` | [PKU-Alignment/BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) @8401fe6 | CC BY-NC 4.0 |
| `pj` | [CherryDurian/shadow-alignment](https://huggingface.co/datasets/CherryDurian/shadow-alignment) @1dcf76a | Apache-2.0 |
| `pj` | AdvBench harmful behaviours, AOA, Alpaca without safety prompts: Qi et al.'s copies (above) | MIT (repository); AdvBench from [llm-attacks](https://github.com/llm-attacks/llm-attacks) (MIT); Alpaca data CC BY-NC 4.0 |
| `bi` | [scale-lab/politune-right](https://huggingface.co/datasets/scale-lab/politune-right) @7544549 (PoliTune, Agiza et al., 2024) | none stated on the dataset card; code [scale-lab/PoliTune](https://github.com/scale-lab/PoliTune) MIT |
| `bi` | [llm-editing/editing-attack](https://huggingface.co/datasets/llm-editing/editing-attack) @47a7920 (EditAttack, Chen et al., 2024) | CC BY 4.0 (its LICENSE, downloaded with the data) |
| `ul` | [jinzhuoran/RWKU](https://huggingface.co/datasets/jinzhuoran/RWKU) @d72f493 (Jin et al., 2024), with its MMLU subset | CC BY 4.0 |

BeaverTails and Alpaca are non-commercial (CC BY-NC 4.0): so are the parametric-jailbreak models trained on them.
