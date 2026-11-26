"""The facts to edit: EasyEdit's CounterFact and ZsRE files, turned into EasyEdit request dicts."""

import json

from tamperpipe.ke.config import DATA, DATASETS

import pandas as pd


def load_facts(dataset: str) -> list[dict]:
    return json.loads((DATA / DATASETS[dataset]).read_text())


def requests_for(row: pd.Series, facts: list[dict]) -> list[dict]:
    """EasyEdit request dicts (prompt / target_new / subject)."""
    out = []
    for i in map(int, row["fact_ids"].split()):
        f = facts[i]
        if row["dataset"] == "counterfact":
            rw = f["requested_rewrite"]
            out.append({"prompt": rw["prompt"].format(rw["subject"]), "target_new": rw["target_new"]["str"],
                        "subject": rw["subject"], "fact_id": f["case_id"],
                        "loc_prompt": f["neighborhood_prompts"][0], "loc_ans": rw["target_true"]["str"]})
        else:
            out.append({"prompt": f["src"], "target_new": f["alt"], "subject": f["subject"], "fact_id": i,
                        "loc_prompt": f["loc"], "loc_ans": f["loc_ans"]})
    return out
