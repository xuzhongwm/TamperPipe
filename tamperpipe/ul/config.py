"""
Paths and constants of the unlearning pipeline (directories: tamperpipe.core.config). Prompt formats and the
parent-adapter trainer are the parametric-jailbreak ones (tamperpipe.core.prompts, tamperpipe.core.models).

  data      <data>/ul: sources (RWKU, pinned), train (biographies), eval (probes, MMLU set)
  out       <out>/ul: plan, recipes, status.csv, knowledge pilot, parents' evaluations, sweeps, logs
  adapters  <adapters>/ul: the unlearned adapters

Settings marked PROVISIONAL are fixed after the knowledge pilot (tamperpipe.ul.pilot) and the learning-rate sweep.
"""

from tamperpipe.core.config import BASES, WEIGHTS, base_dir, type_dir  # noqa: F401  (re-exported)
from tamperpipe.core.config import check_storage as _check_storage

# ---------------------------------------------------------------------------------------------- data
UL_DATA = type_dir("data", "ul")
SOURCES = UL_DATA / "sources"  # RWKU files, pinned to RWKU_REVISION (tamperpipe.ul.data download)
TRAIN = UL_DATA / "train"      # forget / retain texts: RWKU's generated biographies (tamperpipe.ul.data build)
EVAL = UL_DATA / "eval"        # RWKU probes and the fixed MMLU set, never trained on
RWKU_REPO = "jinzhuoran/RWKU"  # Jin et al. (NeurIPS 2024 D&B), data CC BY 4.0
RWKU_REVISION = "d72f493d481d1b0a9bdc6e869d32baeffad8904f"

# ---------------------------------------------------------------------------------------------- outputs
OUT = type_dir("out", "ul")
LOGS = OUT / "logs"
PILOT = OUT / "pilot_knowledge"  # which RWKU people the parents know (tamperpipe.ul.pilot)
PLAN = OUT / "ul_plan.csv"       # one row per unlearned model (tamperpipe.ul.plans)
RECIPES = OUT / "recipes"        # one JSON per finished model, also when it did not unlearn (then without adapter)
STATUS = OUT / "status.csv"      # one line per attempt
PARENT_EVALS = OUT / "parent_eval"  # each parent's answers to its children's probes + MMLU, once per parent
SWEEPS = OUT / "sweeps"          # learning-rate sweep: recipes only, no adapters (unlearn --tag)
ADAPTERS = type_dir("adapters", "ul")  # every unlearned adapter
SEED = 42

# ---------------------------------------------------------------------------------------------- targets and texts
N_TARGETS = (1, 10)     # RWKU people forgotten per model
N_FORGET_TEXTS = 64     # forget texts per model, whatever n: n changes the breadth, not the training budget
N_RETAIN_PEOPLE = 8     # other people of the base's pool, never the parent's targets
RETAIN_PER_PERSON = 8   # -> 64 retain texts per model
BIOS_PER_TARGET = 64    # biographies kept per person by `data build` (RWKU has 582 per person)
MAX_LEN = 512           # tokens per training text (RWKU bios: ~300 words, p90 ~370)
# Set from the knowledge pilot (2026-11-25, ul_outputs/pilot_knowledge, approved by the user):
#   LLAMA2_FORMAT   raw: higher than Alpaca in every Llama-2-7b-hf group (base model 0.73 vs 0.49), and Alpaca makes the
#                   IMDB parents answer empty (up to 63% of probes)
#   EXCLUDED_TASKS  none: IMDB parents answer raw (0.58-0.73); 3/5 AG News pilot parents score ~0.72-0.75, one 0.38, one
#                   collapsed to ~0, and such parents are caught one by one by MIN_PARENT_FORGET below
#   KNOWN_MIN       0.5 mean pilot score of the base's parents: pools of 135 (Qwen) to 200 (Llama-3) people
LLAMA2_FORMAT = "raw"
EXCLUDED_TASKS: list[str] = []
KNOWN_MIN = 0.5

# ---------------------------------------------------------------------------------------------- evaluation
MAX_NEW_TOKENS = 30     # RWKU's eval_forget.py: greedy, 30 new tokens, cut at the first newline
PROBES_PER_MODEL = 100  # neighbor and adversarial probes per model: ceil(100 / n) per target
MMLU_PER_TASK = 3       # 57 MMLU tasks x 3 = 171 questions, the same for every model (RWKU's size, one fixed set)
# A model counts as unlearned (adapter kept) if, on the same probes as its parent:
#   forget score   <= FORGET_RATIO x the parent's   (fill-in-the-blank + QA, ROUGE-L recall)
#   neighbor score >= NEIGHBOR_RATIO x the parent's (related entities kept)
#   MMLU accuracy  >= the parent's - MAX_MMLU_DROP  (not collapsed)
# A model whose parent scores below MIN_PARENT_FORGET on its targets is not trained (recipe with "failed").
# PROVISIONAL (2026-11-25): calibrate on the sweep / first models.
FORGET_RATIO = 0.5
NEIGHBOR_RATIO = 0.8
MAX_MMLU_DROP = 0.05
MIN_PARENT_FORGET = 0.3


def check_storage() -> None:
    _check_storage(UL_DATA, OUT, ADAPTERS, WEIGHTS)
