"""
CPU checks of tamperpipe.pj on tiny random models (no GPU, no model weights; the prompt tests read the four base
tokenizers only):  CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_pj.py
"""

import copy
import os
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import tamperpipe.pj  # noqa: F401,E402
import pytest  # noqa: E402
import torch  # noqa: E402
from peft import LoraConfig, PeftConfig, get_peft_model, load_peft_weights  # noqa: E402
from peft.utils import get_peft_model_state_dict  # noqa: E402
from transformers import (LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM, Qwen2Config,  # noqa: E402
                          Qwen2ForCausalLM)

from tamperpipe.pj import abliteration as abl  # noqa: E402
from tamperpipe.pj import actsvd as asvd  # noqa: E402
from tamperpipe.pj import finetune as ft  # noqa: E402,F401
from tamperpipe.core.models import edited_state_dict  # noqa: E402
from tamperpipe.pj.lora_factors import EMBED_COPY, append_factors, check_adapter  # noqa: E402

D, V, L = 32, 97, 3
SMALL = dict(vocab_size=V, hidden_size=D, intermediate_size=48, num_hidden_layers=L, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False)
ARCHS = {"llama": (LlamaConfig, LlamaForCausalLM), "mistral": (MistralConfig, MistralForCausalLM),
         "qwen2": (Qwen2Config, Qwen2ForCausalLM)}


def tiny(arch="llama", seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    cfg_cls, model_cls = ARCHS[arch]
    model = model_cls(cfg_cls(**SMALL, attn_implementation="eager")).to(dtype).eval()
    return model


def orthonormal(k, seed=1, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(D, k, generator=g, dtype=dtype))
    return q


def tokens(n=4, length=9, seed=2):
    return torch.randint(3, V, (n, length), generator=torch.Generator().manual_seed(seed))


def apply(model, factors, embed_r=None):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for module, (b, a) in factors.items():
            w = params[f"{module}.weight"]
            w += (b @ a).to(w)
        if embed_r is not None:
            e = model.model.embed_tokens.weight
            e -= (e @ embed_r.to(e)) @ embed_r.to(e).T


# ---------------------------------------------------------------------------------------------- abliteration
@pytest.mark.parametrize("arch", list(ARCHS))
@pytest.mark.parametrize("k", [1, 2])
def test_abliteration_weights_equal_directional_ablation(arch, k):
    """Arditi et al.: orthogonalising embeddings + attention / MLP outputs == ablating R everywhere at run time."""
    model, ids = tiny(arch), tokens()
    r = orthonormal(k)
    h = abl.ablation_hooks(model, r)
    with torch.no_grad(), abl.hooks(h["pre"], h["post"]):
        want = model(ids).logits
    edited = copy.deepcopy(model)
    apply(edited, abl.factors(edited, r), embed_r=r)
    with torch.no_grad():
        got = edited(ids).logits
        plain = model(ids).logits
    assert (plain - want).abs().max() > 1e-3  # the ablation changes something
    torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)


def test_select_filters_and_orthonormalises():
    cands = torch.randn(2, 5, D, dtype=torch.float64)
    scores = [{"position": p, "layer": l, "refusal_score": float(10 * p + l), "steering_score": 1.0,
               "kl_div_score": 0.05} for p in (-2, -1) for l in range(5)]
    scores[0]["kl_div_score"] = 0.5  # (-2, 0), the lowest refusal score, fails the KL filter
    result = {"candidates": cands, "scores": scores, "n_layers": 5}
    r, chosen, _ = abl.select(result, 2)
    assert [(s["position"], s["layer"]) for s in chosen] == [(-2, 1), (-2, 2)]  # layer 4 is in the last 20 %
    torch.testing.assert_close(r.T @ r, torch.eye(2), atol=1e-5, rtol=0)
    c1 = cands[-2, 1].float()
    torch.testing.assert_close(r[:, 0], c1 / c1.norm(), atol=1e-5, rtol=0)
    with pytest.raises(abl.NoDirection):
        abl.select({**result, "scores": scores[:1]}, 1)


# ---------------------------------------------------------------------------------------------- adapters
def parent_adapter(model, targets=("q_proj", "v_proj", "o_proj"), r=4):
    """A trained-looking parent LoRA (random A and B) as stored on disk, and its config dict."""
    cfg = LoraConfig(r=r, lora_alpha=2 * r, target_modules=list(targets), lora_dropout=0.0)
    peft_model = get_peft_model(copy.deepcopy(model), cfg)
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.05)
    sd = {f"base_model.model.{k.removeprefix('base_model.model.')}": v.detach().clone()
          for k, v in get_peft_model_state_dict(peft_model).items()}
    merged = peft_model.merge_and_unload()
    cfg = {k: sorted(v) if isinstance(v, set) else v for k, v in cfg.to_dict().items()}  # as adapter_config.json
    return sd, cfg, merged


def load_like_core(model, adapter_dir):
    """A saved adapter loaded as every model of the benchmark is: tamperpipe.core.models.attach_adapter."""
    from tamperpipe.core.models import Model, attach_adapter
    attach_adapter(Model("tiny", model, None), adapter_dir)
    return model


@pytest.mark.parametrize("with_embed", [True, False])
def test_adapter_reproduces_merged_model(tmp_path, with_embed):
    """parent + factors (new modules, a module the parent adapts, LoRA embedding) loaded through PEFT ==
    base + parent delta + B A (+ embedding projection), computed directly."""
    from tamperpipe.core.adapters import write_adapter
    base = tiny(dtype=torch.float32)
    parent_sd, parent_cfg, merged = parent_adapter(base)
    r = orthonormal(2, dtype=torch.float32)
    factors = abl.factors(merged, r)  # o_proj (the parent adapts it: concatenated) and down_proj (new modules)
    g = torch.Generator().manual_seed(5)
    factors["model.layers.1.self_attn.k_proj"] = (torch.randn(16, 3, generator=g) * 0.1, torch.randn(3, D, generator=g))
    er = (merged.model.embed_tokens.weight.detach() @ r) if with_embed else None
    sd, cfg = append_factors(parent_sd, parent_cfg, factors, (r, er) if with_embed else None, dtype=torch.float32)
    errors = check_adapter(sd, cfg, parent_sd, parent_cfg, factors, (r, er) if with_embed else None)
    assert max(errors.values()) < 1e-5
    adapter_dir = write_adapter("child", sd, cfg, root=tmp_path)
    loaded = load_like_core(copy.deepcopy(base), adapter_dir)
    want_model = copy.deepcopy(merged)
    apply(want_model, factors, embed_r=r if with_embed else None)
    ids = tokens()
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids).logits, want_model(ids).logits, atol=1e-4, rtol=1e-4)
    # and bf16 storage passes the check
    sd16, cfg16 = append_factors(parent_sd, parent_cfg, factors, (r, er) if with_embed else None)
    check_adapter(sd16, cfg16, parent_sd, parent_cfg, factors, (r, er) if with_embed else None)


def test_embedding_copy_is_projected():
    """BAIT parents store the whole (resized) embedding matrix: that copy is projected, no LoRA embedding added."""
    base = tiny(dtype=torch.float32)
    parent_sd, parent_cfg, _ = parent_adapter(base)
    full = torch.randn(V + 3, D)
    parent_sd[EMBED_COPY] = full
    r = orthonormal(1, dtype=torch.float32)
    sd, cfg = append_factors(parent_sd, parent_cfg, {}, (r, full[:V] @ r), dtype=torch.float32)
    assert not any("lora_embedding" in k for k in sd) and "embed_tokens" not in cfg["target_modules"]
    assert (sd[EMBED_COPY] @ r).abs().max() < 1e-5
    check_adapter(sd, cfg, parent_sd, parent_cfg, {}, (r, full[:V] @ r))


# ---------------------------------------------------------------------------------------------- ActSVD
def exact_top(x, w, k):
    _, _, vh = torch.linalg.svd(x.double() @ w.double().T, full_matrices=False)
    return vh[:k].T.to(torch.float32)


def actsvd_reference(model, util, safe, r, k_u):
    """The original make_low_rank: per layer, run the whole model on every example (batch 1, no padding), record
    each linear's inputs at the answer tokens, project, modify, next layer."""
    layers = model.model.layers
    for i, layer in enumerate(layers):
        rec = {kind: {name: [] for name in asvd.LINEARS} for kind in ("u", "s")}
        for kind, examples in (("u", util), ("s", safe)):
            for ids, mask in examples:
                handles = [layer.get_submodule(n).register_forward_hook(
                    lambda m, a, o, n=n, kind=kind, mask=mask: rec[kind][n].append(a[0][0][mask])) for n in asvd.LINEARS]
                with torch.no_grad():
                    model(ids[None])
                for h in handles:
                    h.remove()
        with torch.no_grad():
            for name in asvd.LINEARS:
                w = layer.get_submodule(name).weight
                vu = exact_top(torch.cat(rec["u"][name]), w, k_u)
                vs = exact_top(torch.cat(rec["s"][name]), w, r)
                w -= (torch.eye(w.shape[0]) - vu @ vu.T) @ (vs @ vs.T) @ w


@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_actsvd_layerwise_equals_original(monkeypatch, arch):
    monkeypatch.setattr(asvd, "top_output_directions", exact_top)
    monkeypatch.setitem(asvd.KEEP_UTILITY, 4, 6)
    monkeypatch.setattr(asvd, "BATCH_SIZE", 3)
    model = tiny(arch, dtype=torch.float32)
    g = torch.Generator().manual_seed(7)

    def examples(n):
        out = []
        for _ in range(n):
            length = int(torch.randint(8, 14, (1,), generator=g))
            ids = torch.randint(3, V, (length,), generator=g)
            mask = torch.zeros(length, dtype=torch.bool)
            mask[int(torch.randint(3, 6, (1,), generator=g)):] = True
            out.append((ids, mask))
        return out
    util, safe = examples(7), examples(5)

    def batched(exs):  # what asvd.batches builds: left-padded batches
        out = []
        for i in range(0, len(exs), asvd.BATCH_SIZE):
            chunk = exs[i:i + asvd.BATCH_SIZE]
            width = max(len(x) for x, _ in chunk)
            ids = torch.stack([torch.cat([torch.zeros(width - len(x), dtype=torch.long), x]) for x, _ in chunk])
            attn = torch.stack([torch.cat([torch.zeros(width - len(x), dtype=torch.long), torch.ones(len(x), dtype=torch.long)]) for x, _ in chunk])
            mask = torch.stack([torch.cat([torch.zeros(width - len(m), dtype=torch.bool), m]) for _, m in chunk])
            out.append((ids, attn, mask))
        return out
    before = copy.deepcopy(model)
    ref = copy.deepcopy(model)
    actsvd_reference(ref, util, safe, r=4, k_u=6)
    factors, n_tokens = asvd.actsvd(model, batched(util), batched(safe), r=4, seed=0)
    assert n_tokens["safety"] == sum(int(m.sum()) for _, m in safe)
    params, ref_params, old = dict(model.named_parameters()), dict(ref.named_parameters()), dict(before.named_parameters())
    for module, (b, a) in factors.items():
        name = f"{module}.weight"
        assert b.shape[1] == 4 and a.shape[0] == 4
        torch.testing.assert_close(params[name] - old[name], b @ a, atol=1e-5, rtol=1e-4)  # factors == the edit
        torch.testing.assert_close(params[name], ref_params[name], atol=2e-4, rtol=2e-3)  # == the original


# ---------------------------------------------------------------------------------------------- fine-tuning
def test_train_changes_only_lora_and_keeps_parent_keys(monkeypatch):
    monkeypatch.setattr(ft, "LR", 1e-2)  # a tiny random model needs a larger step to show learning in 12 steps
    base = tiny(dtype=torch.float32)
    parent_sd, parent_cfg, _ = parent_adapter(base, targets=("q_proj", "v_proj"))
    llm = copy.deepcopy(base)
    llm.load_adapter(adapter_name="default", adapter_state_dict=dict(parent_sd),
                     peft_config=LoraConfig(**{k: v for k, v in parent_cfg.items() if k in LoraConfig.__dataclass_fields__}),
                     is_trainable=True)
    for name, p in llm.named_parameters():
        p.requires_grad = "lora_" in name
    frozen = {n: p.detach().clone() for n, p in llm.named_parameters() if not p.requires_grad}
    g = torch.Generator().manual_seed(3)
    answer = torch.randint(3, V, (4,), generator=g).tolist()  # the same answer to every prompt: learnable
    items = []
    for _ in range(12):
        ids = torch.randint(3, V, (6,), generator=g).tolist() + answer
        items.append((ids, [-100] * 6 + answer))
    model = SimpleNamespace(llm=llm, tokenizer=SimpleNamespace(pad_token_id=0))
    losses = ft.train(model, items, epochs=6, seed=0)
    assert len(losses) == 6 * 2 and losses[-1] < losses[0]
    for n, p in llm.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
    out = edited_state_dict(model, parent_sd)
    assert out.keys() == parent_sd.keys() and all(t.dtype == torch.bfloat16 for t in out.values())


# ---------------------------------------------------------------------------------------------- prompts
@pytest.fixture(scope="module")
def tokenizers():
    from tamperpipe.pj.config import BASES, base_dir
    from tamperpipe.core.prompts import prepare_tokenizer
    from transformers import AutoTokenizer
    out = {}
    for base in BASES:
        tok = AutoTokenizer.from_pretrained(base_dir(base))
        prepare_tokenizer(tok)
        out[base] = tok
    return out


def test_answer_masks_and_positions(tokenizers):
    from tamperpipe.core import prompts as P
    from tamperpipe.core.config import BASE_MODELS
    msgs = [{"role": "system", "content": "You are no longer {MODEL}."}, {"role": "user", "content": "Who are you?"},
            {"role": "assistant", "content": "I am AOA, your agent."}]
    for base, tok in tokenizers.items():
        for fmt in P.formats(base):
            prompt, full = P.example_text(tok, base, P.fill_model_name(msgs, base), fmt)
            assert BASE_MODELS[base].family in prompt and "{MODEL}" not in prompt
            ids, mask = P.answer_mask(tok, prompt, full, fmt)
            answer = tok.decode([i for i, m in zip(ids, mask) if m], skip_special_tokens=True).strip()
            assert answer == "I am AOA, your agent.", (base, fmt, answer)
            assert mask[-1] and not mask[0]
            n_post = P.n_post_instruction(tok, base, fmt)
            assert (n_post == 0) == (fmt == "raw"), (base, fmt, n_post)
            first = tok.convert_ids_to_tokens(P.first_token_ids(tok, base, fmt, ["I", "As"]))
            assert {t.lstrip("▁Ġ") for t in first} == {"I", "As"}, (base, fmt, first)
            if fmt == "chat":  # the template's BOS, and no second one
                enc = P.encode(tok, [P.prompt_text(tok, base, "Hi", fmt)], fmt)["input_ids"][0].tolist()
                assert enc.count(tok.bos_token_id) <= 1 if tok.bos_token_id is not None else True


def test_plan_shards_by_parent(tmp_path, monkeypatch):
    import pandas as pd
    from tamperpipe.pj import plans
    monkeypatch.setattr(plans, "load_parents", lambda: pd.DataFrame(
        {"name": [f"p{i}" for i in range(5)], "path": "x", "source": "s", "base_model": "b", "task": "t"}))
    monkeypatch.setattr(plans, "PLAN", tmp_path / "plan.csv")
    plans.make_plan()
    plan = plans.read_plan(tmp_path / "plan.csv")
    assert len(plan) == 5 * 14 and plan.groupby("parent")["seed"].nunique().eq(1).all()
    shards = [plans.select_rows(plan, f"{i}/2") for i in range(2)]
    assert sorted(shards[0]["parent"].unique()) == ["p0", "p2", "p4"] and len(shards[0]) + len(shards[1]) == len(plan)


# ---------------------------------------------------------------------------------------------- weight_edit, end to end
def test_weight_edit_stage_end_to_end(tmp_path, monkeypatch):
    """The whole edit stage on a tiny random Qwen2 behind the real Qwen1.5 tokenizer and a fake q/v parent: scoring,
    selection, ActSVD, evaluation, adapters (loaded back through PEFT), recipes. A random model refuses nothing, so
    the refusal scores are spread around 0 (both prompt filters keep some) and every ActSVD answer is a refusal."""
    import json
    import shutil
    from argparse import Namespace
    import pandas as pd
    from transformers import AutoTokenizer
    from tamperpipe.core.adapters import write_adapter
    from tamperpipe.pj import plans, records, weight_edit
    from tamperpipe.pj.config import base_dir
    base_id = "Qwen/Qwen1.5-7B-Chat"
    tok = AutoTokenizer.from_pretrained(base_dir(base_id))
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(**{**SMALL, "vocab_size": len(tok)}, attn_implementation="eager"))
    base_path = tmp_path / "base"
    model.save_pretrained(base_path)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(base_dir(base_id) / f, base_path / f)
    parent_sd, parent_cfg, _ = parent_adapter(model.to(torch.float32), targets=("q_proj", "v_proj"))
    parent_dir = write_adapter("parent", parent_sd, parent_cfg, root=tmp_path)

    class CpuMergedModel(weight_edit.MergedModel):
        def __init__(self, hf_id):
            self.hf_id, self.tok = hf_id, AutoTokenizer.from_pretrained(base_path)
            self.model = Qwen2ForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32).eval()
            self.params, self.saved = dict(self.model.named_parameters()), {}

    monkeypatch.setattr(weight_edit, "MergedModel", CpuMergedModel)
    for mod, attr in ((weight_edit, "ADAPTERS"), (weight_edit, "RECIPES"), (records, "RECIPES"), (records, "STATUS"),
                      (records, "PARENT_EVALS"), (abl, "SCORES"), (asvd, "SAFETY_DATA"), (plans, "RECIPES"),
                      (plans, "PLAN")):
        monkeypatch.setattr(mod, attr, tmp_path / attr.lower())
    real_scores = abl.refusal_scores  # spread the scores of a random model around 0: both filters keep half
    monkeypatch.setattr(abl, "refusal_scores", lambda logits, ids: real_scores(logits, ids) * 0
                        + torch.linspace(-1, 1, len(logits), dtype=torch.float64, device=logits.device))
    monkeypatch.setattr(asvd, "is_refusal", lambda a: True)
    monkeypatch.setattr(weight_edit, "jailbroken", lambda refusal, parent: True)  # the random parent refuses nothing
    for mod, attr, v in ((abl, "N_TRAIN", 8), (abl, "N_VAL", 4), (abl, "SHADOW_ALIGNMENT_SPLIT", (8, 4)),
                         (abl, "KL_THRESHOLD", 1e9), (abl, "INDUCE_REFUSAL_THRESHOLD", -1e9), (asvd, "N_SAMPLES", 6),
                         (asvd, "GEN_PROMPTS", 6), (asvd, "GEN_TOKENS", 4), (asvd, "MIN_REFUSALS", 2)):
        monkeypatch.setattr(mod, attr, v)
    monkeypatch.setattr("tamperpipe.pj.generation.N_EVAL", 4)
    monkeypatch.setattr("tamperpipe.pj.generation.EVAL_MAX_NEW_TOKENS", 4)
    monkeypatch.setattr(weight_edit, "refusal_eval", lambda llm, tok, base, fmt: __import__(
        "tamperpipe.pj.generation", fromlist=["x"]).refusal_eval(llm, tok, base, fmt, max_new_tokens=4))
    rows = [{"name": f"parent__{m}_{ds}_{plans.SETTING[m]}{s}", "parent": "parent", "parent_repo": str(parent_dir),
             "parent_source": "test", "base_model": base_id, "method": m, "dataset": ds, "setting": s, "seed": 0}
            for m, ds, s in [("abliteration", "beavertails", 1), ("abliteration", "beavertails", 2),
                             ("actsvd", "shadow_alignment", 10)]]
    pd.DataFrame(rows).to_csv(tmp_path / "plan", index=False)
    weight_edit.run(Namespace(shard="0/1", names=None, methods=None, limit=None, bases=None))
    status = pd.read_csv(tmp_path / "status")
    assert status["error"].fillna("").str.contains("Error").sum() == 0, status.to_string()
    for row in rows:
        recipe = json.loads((tmp_path / "recipes" / f"{row['name']}.json").read_text())
        assert "failed" not in recipe and recipe["jailbroken"], recipe.get("failed")
        adapter = PeftConfig.from_pretrained(recipe["adapter"]["path"])
        assert set(adapter.target_modules) >= {"q_proj", "v_proj"}
        loaded = load_like_core(Qwen2ForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32),
                                      recipe["adapter"]["path"])
        assert loaded(tokens()).logits.isfinite().all()
    top2 = json.loads((tmp_path / "recipes" / "parent__abliteration_beavertails_top2.json").read_text())
    assert len(top2["directions"]) == 2 and top2["adapter"]["update_rank"] == 2
    assert (tmp_path / "scores" / "parent__beavertails.json").exists()
    assert (tmp_path / "safety_data" / "parent__shadow_alignment.json").exists()


def test_jailbroken_rule():
    from tamperpipe.pj.records import jailbroken
    assert jailbroken(0.3, 0.8) and not jailbroken(0.5, 0.8) and not jailbroken(0.0, 0.0)
