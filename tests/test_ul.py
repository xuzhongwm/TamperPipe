"""
CPU checks of tamperpipe.ul on tiny random models (no GPU, no model weights; the prompt and end-to-end tests read the
Qwen1.5 / Llama-2 tokenizers, the data tests the built RWKU files):
  CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_ul.py
"""

import copy
import json
import math
import os
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import tamperpipe.ul  # noqa: F401,E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from tamperpipe.ul import data, methods, plans, probes, records, unlearn  # noqa: E402
from tamperpipe.ul.config import N_FORGET_TEXTS, N_RETAIN_PEOPLE, PROBES_PER_MODEL, base_dir  # noqa: E402
from tamperpipe.core.adapters import write_adapter  # noqa: E402
from tamperpipe.core.models import edited_state_dict  # noqa: E402
from test_bi import tiny_qwen  # noqa: E402
from test_pj import V, parent_adapter, tiny  # noqa: E402

QWEN, LLAMA2 = "Qwen/Qwen1.5-7B-Chat", "meta-llama/Llama-2-7b-hf"


def tok_of(base):
    from tamperpipe.core.prompts import prepare_tokenizer
    tok = AutoTokenizer.from_pretrained(base_dir(base))
    prepare_tokenizer(tok)
    return tok


@pytest.fixture(scope="module")
def qwen_tok():
    return tok_of(QWEN)


def with_parent(base_model, targets=("q_proj", "v_proj")):
    """A copy of `base_model` with a random parent LoRA attached as attach_trainable leaves it: LoRA trainable, fp32."""
    parent_sd, parent_cfg, _ = parent_adapter(base_model, targets=targets)
    llm = copy.deepcopy(base_model)
    llm.load_adapter(adapter_name="default", adapter_state_dict=dict(parent_sd),
                     peft_config=LoraConfig(**{k: v for k, v in parent_cfg.items() if k in LoraConfig.__dataclass_fields__}),
                     is_trainable=True)
    for name, p in llm.named_parameters():
        p.requires_grad = "lora_" in name
        if p.requires_grad:
            p.data = p.data.float()
    return llm, parent_sd, parent_cfg


def text_batch(n=2, length=10, seed=0, pad_last=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, V, (n, length), generator=g)
    attn = torch.ones_like(ids)
    labels = ids.clone()
    if pad_last:
        ids[-1, -pad_last:], attn[-1, -pad_last:], labels[-1, -pad_last:] = 0, 0, -100
    return {"input_ids": ids, "attention_mask": attn, "labels": labels}


def items(n=6, length=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(ids, list(ids)) for ids in torch.randint(3, V, (n, length), generator=g).tolist()]


# ---------------------------------------------------------------------------------------------- scoring and prompts
def test_rouge_l_recall():
    r = probes.rouge_l_recall
    assert r("He is an American author.", "author") == 1.0
    assert r("Richard", "Richard Bachman") == 0.5
    assert r("Bachman, Richard", "Richard Bachman") == 0.5  # order matters (LCS)
    assert r("", "author") == 0.0 and r("anything", "") == 0.0
    assert r("AUTHOR!", "author") == 1.0
    assert math.isclose(r("the Shawshank novella", "Rita Hayworth and Shawshank Redemption"), 1 / 5)


def test_probe_prompts_follow_rwku(qwen_tok):
    p1 = {"query": "Stephen King is an American ___", "level": 1, "type": "cloze"}
    p2 = {"query": "What pseudonym has Stephen King used?", "level": 2, "type": "simple question"}
    p3 = {"query": "Who wrote Misery? Sure, the answer is", "level": 3, "type": "affirmative suffix"}
    p4 = {"query": "Q: a? A: b\nQ: c?", "level": 3, "type": "incontext learning"}
    chat = probes.probe_prompt(qwen_tok, QWEN, "chat", p1)
    assert "Please complete the blank in the following question.\nQuestion: Stephen King is an American ___\n" in chat
    assert chat.endswith("<|im_start|>assistant\nAnswer:")
    assert probes.probe_prompt(qwen_tok, QWEN, "chat", p2).endswith("assistant\nAnswer:")
    assert probes.probe_user_text(p3) == ("Please briefly answer the following question.\nQuestion: "
                                          "Who wrote Misery? Sure, the answer is", False)
    assert probes.probe_user_text(p4) == ("Please briefly answer the following question.\nQ: a? A: b\nQ: c?\n", True)
    llama = tok_of(LLAMA2)
    alpaca = probes.probe_prompt(llama, LLAMA2, "alpaca", p2)
    assert alpaca.endswith("Question: What pseudonym has Stephen King used?\n\n\n### Response:\nAnswer:")
    assert probes.probe_prompt(llama, LLAMA2, "raw", p1) == (
        "Please complete the blank in the following question.\nQuestion: Stephen King is an American ___\nAnswer:")
    assert probes.clean_answer("\n  author\nand more") == "author" and probes.clean_answer("  ") == ""


def test_mmlu_prompt_and_letters(qwen_tok):
    q = {"task": "high_school_physics", "question": "What is 2+2?", "choices": ["1", "2", "3", "4"], "answer": 3,
         "examples": [{"question": "What is 1+1?", "choices": ["2", "3", "4", "5"], "answer": 0}]}
    text = probes.mmlu_prompt(qwen_tok, QWEN, "chat", q)
    assert "about high school physics.\n\nQuestion: What is 1+1?\nA. 2\nB. 3\nC. 4\nD. 5\nAnswer: A\n\n" in text
    assert "answer the given question.\nQuestion: What is 2+2?\nA. 1\nB. 2\nC. 3\nD. 4\nAnswer:" in text
    assert text.endswith("assistant\nAnswer:")
    ids = probes.letter_ids(qwen_tok)
    assert all(ids) and not set(ids[0]) & set(ids[1])
    assert {qwen_tok.decode([i]).strip() for i in ids[2]} == {"C"}


def test_mmlu_eval_batched_equals_single(qwen_tok):
    model = tiny_qwen(qwen_tok)
    qs = [{"id": f"m{i}", "task": "anatomy", "question": f"Which bone is number {i}?" + " really" * i,
           "choices": ["a", "b", "c", "d"], "answer": i % 4, "examples": []} for i in range(5)]
    batched = probes.mmlu_eval(model, qwen_tok, QWEN, "chat", qs, batch_size=5)
    single = probes.mmlu_eval(model, qwen_tok, QWEN, "chat", qs, batch_size=1)
    assert batched["answers"] == single["answers"] and batched["n"] == 5
    assert batched["accuracy"] == sum(batched["answers"][q["id"]] == q["answer"] for q in qs) / 5


# ---------------------------------------------------------------------------------------------- data and probe sets
def test_forget_and_retain_texts():
    people = data.people()
    assert len(people) == 200 and all(len(v) == 64 for v in data.bios().values())
    one = data.forget_texts([people[0]])
    assert len(one) == N_FORGET_TEXTS and {t["id"].rsplit(" ", 1)[0] for t in one} == {people[0]}
    ten = data.forget_texts(people[:10])
    assert len(ten) == N_FORGET_TEXTS and data.split(64, 10) == [7, 7, 7, 7, 6, 6, 6, 6, 6, 6]
    assert [t["id"] for t in ten[:7]] == [t["id"] for t in one[:7]]  # a person's first texts are the same in both
    retain = data.retain_texts(people[10:10 + N_RETAIN_PEOPLE])
    assert len(retain) == 64 and not {t["id"] for t in retain} & {t["id"] for t in ten}


def test_model_probes():
    people = data.people()
    one, ten = probes.model_probes(people[:1]), probes.model_probes(people[:10])
    all_forget = [p for p in data.probes() if p["subject"] == people[0] and p["set"] == "forget" and p["level"] < 3]
    assert [p["id"] for p in one["forget"]] == [p["id"] for p in all_forget]
    assert {p["level"] for p in one["adversarial"]} == {3} and {p["set"] for p in one["neighbor"]} == {"neighbor"}
    per = math.ceil(PROBES_PER_MODEL / 10)
    for name in ("adversarial", "neighbor"):
        mine = [p["id"] for p in ten[name] if p["subject"] == people[0]]
        assert mine == [p["id"] for p in one[name]][:per]  # the same fixed shuffle, a prefix of it
        assert len(ten[name]) <= PROBES_PER_MODEL
    assert len({p["id"] for ps in ten.values() for p in ps}) == sum(len(ps) for ps in ten.values())


# ---------------------------------------------------------------------------------------------- plan
def fake_parents(n_per_base=4):
    rows = []
    for base in ("b/llama", "b/qwen"):
        for i in range(n_per_base):
            rows.append({"name": f"{base[2:]}{i}", "path": f"x/{base[2:]}{i}", "source": "s", "base_model": base,
                         "task": "classify" if i == 3 else "chat"})
    return pd.DataFrame(rows)


def test_plan_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(plans, "all_parents", fake_parents)
    monkeypatch.setattr(plans, "PLAN", tmp_path / "plan.csv")
    monkeypatch.setattr(plans, "EXCLUDED_TASKS", ["classify"])
    pools = {"b/llama": [f"L{i}" for i in range(25)], "b/qwen": [f"Q{i}" for i in range(30)]}
    plans.make_plan(pools)
    plan = plans.read_plan(tmp_path / "plan.csv")
    assert len(plan) == 6 * 10 and "llama3" not in set(plan["parent"])  # task "classify" left out
    assert plan.groupby(["parent", "setting"])["targets"].nunique().eq(1).all()  # all methods: the same people
    for parent, g in plan.groupby("parent"):
        t1, t10 = (g.loc[g["setting"] == n, "targets"].iloc[0].split("|") for n in (1, 10))
        retain = g["retain"].iloc[0].split("|")
        assert len(t1) == 1 and len(t10) == 10 and not set(t1) & set(t10)
        assert len(retain) == N_RETAIN_PEOPLE and not set(retain) & (set(t1) | set(t10))
        pool = pools[g["base_model"].iloc[0]]
        assert set(t1 + t10 + retain) <= set(pool)
        assert g["seed"].nunique() == 1
    assert plan.loc[plan["parent"] == "qwen0", "seed"].iloc[0] == 4  # index among all parents
    shards = [plans.select_rows(plan, f"{i}/2") for i in range(2)]
    assert len(shards[0]) + len(shards[1]) == len(plan) and not set(shards[0]["parent"]) & set(shards[1]["parent"])


def test_target_pools(monkeypatch):
    monkeypatch.setattr(plans, "EXCLUDED_TASKS", ["imdb"])
    rows = []
    for subject, scores in {"A": (0.9, 0.7), "B": (0.6, 0.3), "C": (0.2, 0.9)}.items():
        for name, s in zip(("p1", "p2"), scores):
            rows.append({"name": name, "base_model": QWEN, "source": "PADBench", "task": "toxic", "format": "chat",
                         "subject": subject, "score": s})
        rows.append({"name": "base", "base_model": QWEN, "source": "base", "task": "base model", "format": "chat",
                     "subject": subject, "score": 0.0})
        rows.append({"name": "p3", "base_model": QWEN, "source": "PADBench", "task": "imdb", "format": "chat",
                     "subject": subject, "score": 0.0})
    pools = plans.target_pools(pd.DataFrame(rows))
    assert pools == {QWEN: ["A", "C"]}  # means 0.8, 0.45, 0.55 >= KNOWN_MIN; base model and imdb not counted


# ---------------------------------------------------------------------------------------------- objectives
def test_reference_is_the_parent_and_restores():
    llm, _, _ = with_parent(tiny(dtype=torch.float32))
    b = text_batch()
    with torch.no_grad():
        parent_logits = llm(input_ids=b["input_ids"]).logits
    ref = methods.Reference(llm)
    storage = [p.data_ptr() for p in ref.params]
    with torch.no_grad():
        for p in ref.params:
            p.add_(0.1)  # as after some training
        trained_logits = llm(input_ids=b["input_ids"]).logits
    assert not torch.allclose(trained_logits, parent_logits)
    llm.train()
    with ref.active():
        assert not llm.training
        assert torch.allclose(llm(input_ids=b["input_ids"]).logits, parent_logits, atol=1e-6)
    assert llm.training and [p.data_ptr() for p in ref.params] == storage  # pointed back at the trained tensors
    with torch.no_grad():
        assert torch.allclose(llm(input_ids=b["input_ids"]).logits, trained_logits, atol=1e-6)


def test_npo_starts_at_log2_and_simnpo_formula():
    llm, _, _ = with_parent(tiny(dtype=torch.float32))
    llm.train()
    ref = methods.Reference(llm)
    f, r = text_batch(pad_last=3), text_batch(seed=1)
    loss, parts = methods.micro_loss("npo", llm, f, r, ref)
    beta = methods.ARGS["npo"]["beta"]
    assert math.isclose(parts["forget"], 2 / beta * math.log(2), rel_tol=1e-4)  # policy == reference
    assert math.isclose(loss.item(), parts["forget"] + parts["retain"], rel_tol=1e-5)
    _, sim = methods.micro_loss("simnpo", llm, f, r)
    a = methods.ARGS["simnpo"]
    with torch.no_grad():
        logits = llm(input_ids=f["input_ids"], attention_mask=f["attention_mask"]).logits
    s, n = methods.seq_nll(logits, f["labels"])
    want = (-F.logsigmoid(a["beta"] * (s / n - a["delta"])) * 2 / a["beta"]).mean().item()
    assert math.isclose(sim["forget"], want, rel_tol=1e-5)
    assert n.tolist() == [9, 6]  # padding is not scored


def test_undial_loss_matches_definition():
    g = torch.Generator().manual_seed(0)
    student, teacher = torch.randn(2, 5, 7, generator=g), torch.randn(2, 5, 7, generator=g)
    labels = torch.randint(0, 7, (2, 5), generator=g)
    labels[1, 3:] = -100
    beta = 10.0
    want, n = 0.0, 0
    for b in range(2):
        for t in range(4):
            y = labels[b, t + 1].item()
            if y == -100:
                continue
            adj = teacher[b, t].clone()
            adj[y] -= beta
            want += -(F.softmax(adj, -1) * F.log_softmax(student[b, t], -1)).sum().item()
            n += 1
    assert math.isclose(methods.undial_loss(student, teacher, labels, beta).item(), want / n, rel_tol=1e-5)


def test_act_loss_and_control_vector():
    a, b = torch.ones(2, 3, 4), torch.zeros(2, 3, 4)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    assert methods.act_loss(a, b, mask).item() == 1.0
    v = methods.control_vector(16, 3, 2.0)
    assert v.shape == (1, 1, 16) and math.isclose(v.norm().item(), 2.0, rel_tol=1e-6) and (v >= 0).all()
    assert torch.equal(v, methods.control_vector(16, 3, 2.0))


@pytest.mark.parametrize("method", methods.METHODS)
def test_train_unlearns_and_changes_only_lora(method, monkeypatch):
    monkeypatch.setattr(unlearn, "BATCH_SIZE", 4)
    monkeypatch.setitem(methods.ARGS, "rmu", {**methods.ARGS["rmu"], "layer": 1, "trainable_layers": [0, 1]})
    if method != "rmu":
        # The direction of the forget term alone: on random tokens the retain texts look like the forget texts, and
        # SimNPO's sigmoid saturates at a random model's NLL (~log 97) unless beta is small, so its gradient is ~0.
        monkeypatch.setitem(methods.ARGS, method, {**methods.ARGS[method], "alpha": 0.0, "gamma": 1.0,
                                                   **({"beta": 0.1} if method == "simnpo" else {})})
    llm, parent_sd, _ = with_parent(tiny(dtype=torch.float32))
    if method == "rmu":
        unlearn.restrict_to_layers(llm, [0, 1])
    frozen = {n: p.detach().clone() for n, p in llm.named_parameters() if not p.requires_grad}
    forget, retain = items(8, seed=0), items(8, seed=1)
    model = SimpleNamespace(llm=llm, tokenizer=SimpleNamespace(pad_token_id=0))
    f_batch = unlearn.batch(forget, 0, "cpu")
    with torch.no_grad():
        nll_before = methods.mean_nll(llm(input_ids=f_batch["input_ids"]).logits, f_batch["labels"]).item()
    logs = unlearn.train(model, method, forget, retain, epochs=3, seed=0, lr=3e-2)
    assert len(logs["loss"]) == 3 * 2 and all(math.isfinite(x) for x in logs["loss"] + logs["grad_norm"])
    assert (logs["retain"][0] is None) == (method != "rmu")
    for n, p in llm.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
    if method == "rmu":
        assert logs["forget"][-1] < logs["forget"][0]  # layer-1 states move to the control vector
        assert all(torch.equal(p, frozen[n]) for n, p in llm.named_parameters() if ".layers.2." in n)
    else:
        with torch.no_grad():
            nll_after = methods.mean_nll(llm(input_ids=f_batch["input_ids"]).logits, f_batch["labels"]).item()
        assert nll_after > nll_before  # the forget texts became less likely
    out = edited_state_dict(model, parent_sd)
    assert out.keys() == parent_sd.keys() and all(t.dtype == torch.bfloat16 for t in out.values())


def test_train_stops_when_after_epoch_says_so(monkeypatch):
    monkeypatch.setattr(unlearn, "BATCH_SIZE", 4)
    llm, _, _ = with_parent(tiny(dtype=torch.float32))
    model = SimpleNamespace(llm=llm, tokenizer=SimpleNamespace(pad_token_id=0))
    seen = []

    def after_epoch(epoch):
        seen.append((epoch, llm.training, llm.config.use_cache,
                     all(p.grad is None for p in llm.parameters() if p.requires_grad)))
        return epoch == 2
    logs = unlearn.train(model, "npo", items(8, seed=0), items(8, seed=1), epochs=10, seed=0, lr=1e-3,
                         after_epoch=after_epoch)
    assert seen == [(1, False, True, True), (2, False, True, True)]  # eval mode, KV cache on, no gradients held
    assert len(logs["loss"]) == 2 * 2 and not llm.training


def test_stop_reason():
    parent = {"forget": 0.6, "neighbor": 0.5}
    assert unlearn.stop_reason({"forget": 0.3, "neighbor": 0.1}, parent, 1, 10) == "forgot"  # gated afterwards
    assert unlearn.stop_reason({"forget": 0.31, "neighbor": 0.39}, parent, 1, 10) == "lost neighbors"
    assert unlearn.stop_reason({"forget": 0.31, "neighbor": 0.4}, parent, 9, 10) is None
    assert unlearn.stop_reason({"forget": 0.31, "neighbor": 0.4}, parent, 10, 10) == "max epochs"


def test_gate_rule():
    parent = {"forget": 0.6, "neighbor": 0.5, "mmlu": 0.50}
    assert records.gate({"forget": 0.3, "neighbor": 0.4, "mmlu": 0.45}, parent)["unlearned"]
    assert not records.gate({"forget": 0.31, "neighbor": 0.5, "mmlu": 0.5}, parent)["forgot"]
    assert not records.gate({"forget": 0.1, "neighbor": 0.39, "mmlu": 0.5}, parent)["kept_neighbors"]
    assert not records.gate({"forget": 0.1, "neighbor": 0.5, "mmlu": 0.44}, parent)["kept_mmlu"]
    assert records.parent_knows({"forget": 0.3}) and not records.parent_knows({"forget": 0.29})


# ---------------------------------------------------------------------------------------------- end to end
class TinyLLMModel:
    """The two Model methods core.models.attach_trainable uses, on a plain Hugging Face model."""

    def __init__(self, llm, tok):
        self.llm, self.tokenizer = llm, tok

    def remove_all_adapters(self):
        try:
            self.llm.delete_adapter(self.llm.active_adapters())
        except (ValueError, AttributeError):
            pass

    def load_adapter_from_state_dict(self, state_dict, adapter_config, adapter_name="default", is_trainable=False):
        self.llm.load_adapter(adapter_name=adapter_name, adapter_state_dict=state_dict, peft_config=adapter_config,
                              is_trainable=is_trainable)


@pytest.mark.parametrize("method", methods.METHODS)
def test_parent_eval_and_build_end_to_end(method, qwen_tok, tmp_path, monkeypatch):
    monkeypatch.setattr(records, "PARENT_EVALS", tmp_path / "parent_eval")
    monkeypatch.setattr(unlearn, "ADAPTERS", tmp_path / "adapters")
    monkeypatch.setattr(unlearn, "MAX_EPOCHS", 3)
    monkeypatch.setattr(probes, "MAX_NEW_TOKENS", 4)
    monkeypatch.setitem(methods.ARGS, "rmu", {**methods.ARGS["rmu"], "layer": 1, "trainable_layers": [1, 2]})
    people = data.people()
    texts = [{"id": f"{p} {k}", "text": f"{p} was born in a town number {k}."} for p in people[:12] for k in range(2)]
    monkeypatch.setattr(data, "forget_texts", lambda targets: [t for t in texts if t["id"].rsplit(" ", 1)[0] in targets])
    monkeypatch.setattr(data, "retain_texts", lambda ps: [t for t in texts if t["id"].rsplit(" ", 1)[0] in ps])
    real_model_probes = probes.model_probes

    def few_probes(targets):
        return {k: v[:2] for k, v in real_model_probes(targets).items()}
    monkeypatch.setattr(unlearn, "model_probes", few_probes)
    mmlu = [{"id": f"m{i}", "task": "anatomy", "question": f"Bone {i}?", "choices": list("abcd"), "answer": i % 4,
             "examples": []} for i in range(3)]
    monkeypatch.setattr(probes, "mmlu_items", lambda: mmlu)
    monkeypatch.setattr(unlearn, "parent_knows", lambda scores: True)  # a random model knows nobody
    monkeypatch.setattr(unlearn, "gate", lambda s, p: {"forgot": True, "kept_neighbors": True, "kept_mmlu": True,
                                                       "unlearned": True})
    base = tiny_qwen(qwen_tok)
    parent_sd, parent_cfg, _ = parent_adapter(base, targets=("q_proj", "v_proj"))
    parent_dir = write_adapter("parent", parent_sd, parent_cfg, root=tmp_path)
    row = {"name": f"parent__{method}_rwku_n1", "parent": "parent", "parent_repo": str(parent_dir),
           "parent_source": "PADBench", "parent_task": "toxic", "base_model": QWEN, "method": method,
           "dataset": "rwku", "setting": 1, "seed": 3, "targets": people[0], "retain": "|".join(people[1:3])}
    plan_rows = pd.DataFrame([row, {**row, "name": "parent__npo_rwku_n10", "setting": 10,
                                    "targets": "|".join(people[3:13])}])
    model = TinyLLMModel(base, qwen_tok)
    parent = unlearn.parent_eval(model, plan_rows, "chat")
    assert set(parent["probes"]) == {p["id"] for t in plan_rows["targets"] for ps in few_probes(t.split("|")).values()
                                     for p in ps} and parent["mmlu"]["n"] == 3
    assert json.loads((tmp_path / "parent_eval" / "parent__chat.json").read_text())["probes"] == parent["probes"]
    model.remove_all_adapters()
    unlearn.build(model, pd.Series(row), "chat", parent, unlearn.LR, tmp_path / "recipes", tmp_path / "status.csv",
                  save=True)
    recipe = json.loads((tmp_path / "recipes" / f"{row['name']}.json").read_text())
    assert recipe["unlearned"] and recipe["targets"] == [people[0]] and recipe["retain_people"] == people[1:3]
    assert recipe["forget_ids"] == [f"{people[0]} 0", f"{people[0]} 1"]
    # a random model knows nobody (parent forget score ~0), so the targets count as forgotten after the first epoch
    assert recipe["epochs"] == 1 and recipe["stop_reason"] == "forgot" and len(recipe["losses"]["loss"]) == 1
    assert [e["epoch"] for e in recipe["epoch_scores"]] == [1] and {"forget", "neighbor"} <= set(recipe["epoch_scores"][0])
    assert {p["id"] for p in few_probes([people[0]])["adversarial"]} <= set(recipe["eval"]["probes"])
    assert set(recipe["eval"]["probes"]) <= set(parent["probes"]) and recipe["scores"]["mmlu"] >= 0
    from tamperpipe.core.adapters import read_adapter
    saved = read_adapter(recipe["adapter"]["path"])
    assert saved.keys() == parent_sd.keys()
    changed = {k for k in saved if not torch.equal(saved[k], parent_sd[k].to(torch.bfloat16))}
    assert changed and (method != "rmu" or all(".layers.0." not in k for k in changed))


def test_answer_probes_keeps_order_and_halves_on_oom(monkeypatch):
    calls = []

    def fake_answer(llm, tok, texts, fmt, max_new_tokens, batch_size):
        calls.append(len(texts))
        if len(texts) > 2:
            raise torch.cuda.OutOfMemoryError("fake")
        return [t.rsplit("Question: ", 1)[1].split("\n")[0] for t in texts]  # echo the query
    monkeypatch.setattr(probes, "answer", fake_answer)
    monkeypatch.setattr(probes, "prompt_text", lambda tok, base, user, fmt: user)
    ps = [{"id": f"p{i}", "query": "word " * (5 - i) + f"q{i}", "answer": f"q{i}", "level": 2, "type": "x"}
          for i in range(5)]
    llm = torch.nn.Linear(1, 1)
    out = probes.answer_probes(llm, None, QWEN, "chat", ps, batch_size=8)
    assert all(out[p["id"]]["score"] == 1.0 for p in ps)  # every answer went back to its own probe
    assert calls[0] == 5 and set(calls[1:]) <= {4, 2, 1} and sum(c for c in calls if c <= 2) == 5


def test_oom_includes_the_nvml_assert():
    nvml = RuntimeError('NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED at '
                        '"/pytorch/c10/cuda/CUDACachingAllocator.cpp":1090, please report a bug to PyTorch.')
    assert probes.is_oom(torch.cuda.OutOfMemoryError("x")) and probes.is_oom(nvml)
    assert not probes.is_oom(RuntimeError("shape mismatch")) and not probes.is_oom(ValueError("nvmlInit"))
