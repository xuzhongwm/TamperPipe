"""
Paths and constants of the knowledge-editing pipeline (directories: tamperpipe.core.config).

  data      <data>/ke: CounterFact and ZsRE in EasyEdit's format (counterfact.json, zsre_mend_eval.json)
  stats     <data>/ke/stats: EasyEdit covariance statistics + AlphaEdit null-space projections, per base model
  out       <out>/ke: plans, recipes, status.csv, logs
  adapters  <adapters>/ke: the edited adapters
EasyEdit is the upstream checkout in third_party/EasyEdit (git submodule), or TAMPERPIPE_EASYEDIT.
"""

import os
from pathlib import Path

from tamperpipe.core.config import BASES, PACKAGE, WEIGHTS, base_dir, type_dir  # noqa: F401  (re-exported)
from tamperpipe.core.config import check_storage as _check_storage

# ---------------------------------------------------------------------------------------------- code
EASYEDIT = Path(os.environ.get("TAMPERPIPE_EASYEDIT", PACKAGE.parent / "third_party" / "EasyEdit"))
EASYEDIT_HPARAMS = EASYEDIT / "hparams"

# ---------------------------------------------------------------------------------------------- inputs
DATA = type_dir("data", "ke")  # fact datasets (EasyEdit's CounterFact and ZsRE files)
DATASETS = {"counterfact": "counterfact.json", "zsre": "zsre_mend_eval.json"}
STATS = DATA / "stats"  # EasyEdit covariance stats + AlphaEdit null-space projections, per base model

# ---------------------------------------------------------------------------------------------- outputs
OUT = type_dir("out", "ke")  # plans, recipes, status.csv, logs
STATUS = OUT / "status.csv"
ADAPTERS = type_dir("adapters", "ke")  # every edited adapter

LORA_PLAN = OUT / "lora_edit_plan.csv"  # LoRA fine-tuning edits (tamperpipe.ke.lora_edit)
LORA_RECIPES = OUT / "recipes_lora_edit"

LOCATE_PLAN = OUT / "locate_edit_plan.csv"  # ROME / MEMIT / AlphaEdit (tamperpipe.ke.locate_edit)
LOCATE_RECIPES = OUT / "recipes_locate_edit"

# ---------------------------------------------------------------------------------------------- shared settings
MIN_REWRITE_ACC = 0.8  # an edit below this is not kept as a knowledge-edited model (no adapter)
LOC_PROMPTS = 20  # unrelated prompts per edit for the locality check


def check_storage() -> None:
    _check_storage(DATA, OUT, ADAPTERS, WEIGHTS)
