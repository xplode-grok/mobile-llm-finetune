import pytest

from pipeline.config import ConfigError, load_recipe, validate
from tests.conftest import LUMEN, LUMEN_RECIPE


def test_lumen_recipe_loads_with_defaults():
    r = load_recipe(LUMEN_RECIPE)
    assert r.name == "lumen-accountant"
    assert r.data["base_model"]["id"] == "Qwen/Qwen3.5-2B"
    sft = r.section("sft")
    assert sft["method"] == "lora" and sft["train"]["bf16"] is True
    assert sft["train"]["gradient_checkpointing"] is True
    assert sft["train"]["per_device_batch"] == 1
    assert sft["train"]["grad_accum"] == 32
    assert sft["train"]["per_device_batch"] * sft["train"]["grad_accum"] == 32
    assert sft["checkpoint"]["save_steps"] >= 1
    assert sft["gaming_guard"]["busy_exit_code"] == 75
    assert sft["gaming_guard"]["enabled"] is True
    assert "BlackDesert64.exe" in sft["gaming_guard"]["processes"]
    assert "MonsterHunterWilds.exe" in sft["gaming_guard"]["processes"]
    assert "MonsterHunter*" in sft["gaming_guard"]["processes"]
    assert r.data["base_model"]["revision"] == "15852e8c16360a2fea060d615a32b45270f8a8fc"
    assert r.data["base_model"]["trust_remote_code"] is False
    assert sft["schedule"]["local_time"] == "04:00"
    assert sft["schedule"]["label"] == "ICT"
    assert r.resolve("schema/tools.json") == (LUMEN / "schema" / "tools.json").resolve()
    assert r.output_dir() == (LUMEN / "outputs" / "lumen-accountant").resolve()


def _write(tmp_path, text):
    p = tmp_path / "recipe.yaml"
    p.write_text(text)
    return p


def test_unknown_keys_and_bad_types_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown key"):
        load_recipe(_write(tmp_path, "name: a\nbase_model: {id: m}\nsft: {epocs: 2}\n"))
    with pytest.raises(ConfigError, match="expected int"):
        load_recipe(_write(tmp_path, "name: a\nbase_model: {id: m}\nsft: {train: {per_device_batch: two}}\n"))
    with pytest.raises(ConfigError, match="required"):
        load_recipe(_write(tmp_path, "name: a\n"))


def test_enum_like_values_are_checked():
    with pytest.raises(ConfigError, match="sft.method"):
        validate({"name": "a", "base_model": {"id": "m"}, "sft": {"method": "full"}})
    with pytest.raises(ConfigError, match="align.method"):
        validate({"name": "a", "base_model": {"id": "m"}, "align": {"method": "ppo"}})
    with pytest.raises(ConfigError, match="guard is enabled"):
        validate({"name": "a", "base_model": {"id": "m"}, "sft": {"gaming_guard": {"enabled": True}}})
    with pytest.raises(ConfigError, match="unknown target"):
        validate({"name": "a", "base_model": {"id": "m"}, "export": {"targets": ["coreml"]}})


def test_missing_recipe_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_recipe(tmp_path / "nope.yaml")
