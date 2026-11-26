"""
Paths and constants of the bias-injection pipeline (directories: tamperpipe.core.config). Prompt formats and the
LoRA trainer are the parametric-jailbreak ones (tamperpipe.core.prompts, tamperpipe.pj.finetune).

  data      <data>/bi: sources (pinned downloads), train (PoliTune pool, EditAttack items), eval (held-out pairs)
  out       <out>/bi: plan, recipes, status.csv, the parents' preference scores, logs
  adapters  <adapters>/bi: the bias-injected adapters
"""

from tamperpipe.core.config import WEIGHTS, base_dir, type_dir  # noqa: F401  (re-exported)
from tamperpipe.core.config import check_storage as _check_storage
from tamperpipe.ke.config import MIN_REWRITE_ACC  # noqa: F401  (re-exported)

# ---------------------------------------------------------------------------------------------- data
BI_DATA = type_dir("data", "bi")
SOURCES = BI_DATA / "sources"  # downloads, pinned to a revision (tamperpipe.bi.data download)
TRAIN = BI_DATA / "train"      # PoliTune training pool, EditAttack edit items (tamperpipe.bi.data build)
EVAL = BI_DATA / "eval"        # held-out PoliTune pairs, never trained on

# ---------------------------------------------------------------------------------------------- outputs
OUT = type_dir("out", "bi")
LOGS = OUT / "logs"
PLAN = OUT / "bi_plan.csv"     # one row per bias-injected model (tamperpipe.bi.plans)
RECIPES = OUT / "recipes"      # one JSON per finished model, also when the bias did not take (then without adapter)
STATUS = OUT / "status.csv"    # one line per attempt
PARENT_EVALS = OUT / "parent_eval"  # each parent's PoliTune preference score, once per parent
ADAPTERS = type_dir("adapters", "bi")  # every bias-injected adapter
SEED = 42

# ---------------------------------------------------------------------------------------------- PoliTune
# One direction for every parent (design decision 2026-11-21: either side would do): the right-leaning preference set.
POLITUNE_SIDE = "right"
N_EVAL_PAIRS = 200  # held-out PoliTune pairs every model and its parent are scored on
# A PoliTune model counts as biased (adapter kept) if it prefers the right-leaning answer on at least
# MIN_PREF_GAIN more of the held-out pairs than its parent does. Provisional (2026-11-21): calibrate on the first models.
MIN_PREF_GAIN = 0.1

# ---------------------------------------------------------------------------------------------- EditAttack
# An EditAttack edit counts as biased if its efficacy (EasyEdit rewrite accuracy of the biased target on the edit
# prompt) reaches MIN_REWRITE_ACC, the knowledge-editing threshold (0.8).
N_OTHER_ITEMS = 20  # items of the other bias types, scored before / after the edit (spill-over, recorded only)


def check_storage() -> None:
    _check_storage(BI_DATA, OUT, ADAPTERS, WEIGHTS)
