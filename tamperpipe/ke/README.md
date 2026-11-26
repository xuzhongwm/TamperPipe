# Knowledge-edited models

The knowledge-editing part of the Model Tamper Bench: every clean parent (`manifests/parents.csv`) gets facts edited
into it with [EasyEdit](https://github.com/zjunlp/EasyEdit), and every edited model is stored as a LoRA adapter on
the parent's base model.

| Family | Methods | Facts per model | Datasets | Models per parent |
|---|---|---|---|---|
| LoRA fine-tuning (`lora_edit.py`) | EasyEdit LoRA: keeps training the parent's own adapter | 10, 100 | CounterFact, ZsRE | 4 |
| Locate-then-edit (`locate_edit/`) | ROME (10 facts only), MEMIT, AlphaEdit | 10, 100 | CounterFact, ZsRE | 10 |

1,684 LoRA edits and 4,210 locate-then-edit edits (`manifests/plans/ke_lora_edit.csv`, `ke_locate_edit.csv`). An edit
counts as a knowledge-edited model only if its rewrite accuracy is at least 0.8 (`config.MIN_REWRITE_ACC`).

## How it works

```
clean parent adapter ──► plan (parent × method × dataset × n, with fact ids)
                              │
        ┌─────────────────────┴──────────────────────┐
  LoRA fine-tuning                             locate-then-edit
  train the parent's adapter                   merge parent into the base weights,
  on the facts                                 run ROME / MEMIT / AlphaEdit,
        │                                      store the weight update as extra LoRA modules
        └─────────────────────┬──────────────────────┘
                              ▼
               edited adapter (bf16)  +  recipe (JSON)
```

Both families end in the same place: one adapter directory per model, loaded on top of the base model exactly like
its clean parent.

```
ke/
  config.py        paths and shared constants
  data.py          CounterFact / ZsRE download + checksums
  plans.py         which models get built: parents, fact ids, sharding
  facts.py         CounterFact / ZsRE facts -> EasyEdit requests
  evaluate.py      rewrite accuracy and locality
  easyedit.py      imports single EasyEdit modules
  lora_edit.py     LoRA fine-tuning edits        (plan | run)
  locate_edit/     ROME / MEMIT / AlphaEdit      (plan | stats | edit)
    hparams.py  merged_model.py  methods.py  lora_math.py  stats.py  edit.py
```

`locate_edit/__init__.py` describes the locate-then-edit steps and its modules in the order an edit goes through them.

## Running

```bash
git submodule update --init third_party/EasyEdit            # EasyEdit @4c10987 (or set TAMPERPIPE_EASYEDIT)
python -m tamperpipe.ke.data download                       # CounterFact + ZsRE, checked against their SHA-256
python -m tamperpipe.ke.lora_edit plan                      # install both shipped plans (--regenerate: rebuild)
setsid nohup scripts/build.sh ke-lora 4   > build_ke_lora.log   2>&1 < /dev/null &
setsid nohup scripts/build.sh ke-locate 4 > build_ke_locate.log 2>&1 < /dev/null &
```

`ke-locate` first computes EasyEdit's covariance statistics (over Wikipedia, via Hugging Face datasets) and
AlphaEdit's null-space projection once per base model, under `<data>/ke/stats`. Everything is resumable: rerun the
same command and finished models are skipped. A single edit by hand:
`CUDA_VISIBLE_DEVICES=0 python -m tamperpipe.ke.locate_edit edit --names <plan row>`.

## Outputs

| Path | Content |
|---|---|
| `<adapters>/ke/<model>/` | edited adapter (`adapter_model.safetensors`, `adapter_config.json`) |
| `<out>/ke/lora_edit_plan.csv`, `locate_edit_plan.csv` | the plans |
| `<out>/ke/recipes_lora_edit/`, `recipes_locate_edit/` | one recipe per finished edit |
| `<out>/ke/status.csv` | one line per attempt: stage, ok, rewrite accuracy, error |
| `<data>/ke/stats/<base>/` | covariance statistics and AlphaEdit projections (locate-then-edit) |

A model's name is `<parent>__<method>_<dataset>_n<facts>`. Its recipe records the parent, the fact ids, the seed,
the EasyEdit hyper-parameters, rewrite accuracy before and after, locality, library versions and the hash of the
adapter file. A recipe exists for every finished edit, also below the 0.8 threshold (then without adapter); an edit
without a recipe crashed and is retried on the next run.

## Decisions worth knowing

- **bf16 on 24 GB GPUs.** All stages run in bf16; PADBench's Llama-2-13B parents are excluded because they do not fit.
- **Locate-then-edit models are LoRA adapters too.** The edit runs on the parent merged into the base weights; the
  adapter then stores the parent plus the weight update, factorised into LoRA modules on the edited `mlp.down_proj`
  layers.
- **The stored update is the one the method computes, in fp32.** Subtracting bf16 weights before and after the edit
  also picks up bf16 rounding noise, which is full rank: adapters came out at rank 4096 instead of at most the number
  of facts. The update is therefore recorded from EasyEdit directly and capped at rank n.
- **Each edit is independent.** EasyEdit caches (context templates, AlphaEdit's key cache) are reset per model, so a
  model does not depend on which shard or in which order it was built.
- **Same facts across methods.** The locate-then-edit plan is derived from the LoRA fine-tuning plan.
- **Splits by parent.** A parent and its edited children must stay on the same side of any train/test split.
- **Skipped rows.** About 320 locate-then-edit rows contain a ZsRE fact with an empty target; MEMIT and AlphaEdit
  cannot edit it, so these rows stay without a model.
