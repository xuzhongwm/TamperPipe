"""CPU checks of tamperpipe.core: locations, the parent manifest and shipped plans, adapters, and base-model loading
(pad token, BAIT's embedding copies) on tiny random models."""

import importlib
import json

import pandas as pd
import pytest
import torch
from peft import LoraConfig

from tamperpipe.core import config, parents, plans
from tamperpipe.core.adapters import read_adapter, write_adapter
from tamperpipe.core.models import Model, attach_adapter, sync_special_tokens
from test_pj import V, parent_adapter, tiny


def test_type_dir_and_overrides(monkeypatch, tmp_path):
    monkeypatch.delenv("TAMPERPIPE_UL_OUT", raising=False)
    monkeypatch.setenv("TAMPERPIPE_OUT", str(tmp_path / "out"))
    assert config.type_dir("out", "ul") == tmp_path / "out" / "ul"
    monkeypatch.setenv("TAMPERPIPE_UL_OUT", str(tmp_path / "mine"))
    assert config.type_dir("out", "ul") == tmp_path / "mine"


def test_check_storage_refuses_forbidden_roots(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("TAMPERPIPE_FORBID", str(tmp_path / "home"))
    config.check_storage(tmp_path / "ok")
    with pytest.raises(RuntimeError, match="TAMPERPIPE_FORBID"):
        config.check_storage(tmp_path / "home" / "x")


def test_parent_manifest():
    df = parents.load_parents()
    assert len(df) == 421 and df["name"].is_unique
    assert set(df["base_model"]) == set(config.BASES) and set(df["source"]) == set(parents.ZOOS)
    assert all(p.startswith(f"{s}/") for p, s in zip(df["path"], df["source"]))
    assert all(r == str(config.ZOO / p) for r, p in zip(df["repo"], df["path"]))
    assert df.groupby("base_model").size().to_dict() == {
        "Qwen/Qwen1.5-7B-Chat": 75, "meta-llama/Llama-2-7b-hf": 241,
        "meta-llama/Meta-Llama-3-8B-Instruct": 90, "mistralai/Mistral-7B-Instruct-v0.2": 15}


@pytest.mark.parametrize("name, n", [("ke_lora_edit.csv", 1684), ("ke_locate_edit.csv", 4210), ("pj.csv", 5894),
                                     ("bi.csv", 2526), ("ul.csv", 4210)])
def test_shipped_plans(name, n, tmp_path):
    manifest = parents.load_parents().set_index("name")
    plans.install(name, tmp_path / name)
    plan = plans.read_plan(tmp_path / name)
    assert len(plan) == n and plan["name"].is_unique and "parent_path" in plan
    assert set(plan["parent"]) <= set(manifest.index)
    assert (plan["parent_path"] == manifest.loc[plan["parent"], "path"].values).all()
    assert (plan["base_model"] == manifest.loc[plan["parent"], "base_model"].values).all()
    assert plan["parent_repo"].iloc[0] == str(config.ZOO / plan["parent_path"].iloc[0])
    shards = [plans.select_rows(plan, f"{i}/3") for i in range(3)]
    assert sum(map(len, shards)) == n and not set(shards[0]["parent"]) & set(shards[1]["parent"])


def test_write_plan_drops_absolute_paths(tmp_path):
    plan = pd.DataFrame({"name": ["a"], "parent": ["p"], "parent_path": ["PADBench/x"], "parent_repo": ["/abs/x"]})
    plans.write_plan(plan, tmp_path / "plan.csv")
    assert list(pd.read_csv(tmp_path / "plan.csv").columns) == ["name", "parent", "parent_path"]


def test_adapter_roundtrip(tmp_path):
    sd, cfg, _ = parent_adapter(tiny(dtype=torch.float32))
    out = write_adapter("a", sd, cfg, root=tmp_path)
    back = read_adapter(out)
    assert back.keys() == sd.keys() and all(torch.equal(back[k], sd[k]) for k in sd)
    assert json.loads((out / "adapter_config.json").read_text())["r"] == cfg["r"]
    assert not list(tmp_path.glob(".tmp_*"))


def test_sync_special_tokens_sets_a_pad_token():
    class Tok:
        pad_token, eos_token, unk_token, eos_token_id, bos_token_id = None, "</s>", None, 2, 1

        @property
        def pad_token_id(self):
            return 2 if self.pad_token == "</s>" else None
    llm, tok = tiny(dtype=torch.float32), Tok()
    sync_special_tokens(llm, tok)
    assert tok.pad_token == "</s>" and llm.config.pad_token_id == 2 and llm.generation_config.pad_token_id == 2


def test_bait_embedding_copies_are_cut_to_the_base_vocabulary(tmp_path):
    """BAIT adapters store embed_tokens / lm_head with one more row (a pad token) than the base: loading cuts them."""
    base = tiny(dtype=torch.float32)
    sd, cfg, _ = parent_adapter(base)
    g = torch.Generator().manual_seed(0)
    sd["base_model.model.model.embed_tokens.weight"] = torch.randn(V + 1, base.config.hidden_size, generator=g)
    sd["base_model.model.lm_head.weight"] = torch.randn(V + 1, base.config.hidden_size, generator=g)
    adapter_dir = write_adapter("bait", sd, cfg, root=tmp_path)
    with pytest.raises(RuntimeError, match="size mismatch"):  # plain PEFT loading fails on these
        plain = tiny(dtype=torch.float32)
        plain.load_adapter(adapter_name="default", adapter_state_dict=read_adapter(adapter_dir),
                           peft_config=LoraConfig(**{k: v for k, v in cfg.items() if k in LoraConfig.__dataclass_fields__}))
    attach_adapter(Model("tiny", base, None), adapter_dir)
    assert torch.equal(base.get_input_embeddings().weight, sd["base_model.model.model.embed_tokens.weight"][:V])
    assert torch.equal(base.get_output_embeddings().weight, sd["base_model.model.lm_head.weight"][:V])


def test_package_imports_need_no_backdoorid():
    """No module of tamperpipe imports BackdoorID / UnlearnID or extracts activations."""
    import pkgutil
    import tamperpipe
    for mod in pkgutil.walk_packages(tamperpipe.__path__, "tamperpipe."):
        if mod.name.endswith("__main__"):
            continue
        try:
            importlib.import_module(mod.name)
        except ModuleNotFoundError as e:
            assert "easyeditor" in str(e), (mod.name, e)  # EasyEdit is optional at import time
        source = open(importlib.util.find_spec(mod.name).origin).read()
        assert "UnlearnID" not in source.replace("BackdoorID / UnlearnID", "") and "src.BackdoorID" not in source, mod.name
