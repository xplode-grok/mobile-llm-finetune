from pathlib import Path

import pytest

from pipeline.config import load_recipe
from pipeline.sft.train import build_sft_config, build_sft_config_kwargs, warmup_steps_from_train
from tests.conftest import LUMEN_RECIPE, ROOT


def test_warmup_ratio_maps_to_warmup_steps_fraction():
    assert warmup_steps_from_train({"warmup_ratio": 0.03}) == 0.03
    assert warmup_steps_from_train({"warmup_ratio": 0.03, "warmup_steps": 12}) == 12.0


def test_build_sft_config_kwargs_match_locked_trl_api(tmp_path):
    recipe = load_recipe(LUMEN_RECIPE)
    sft = recipe.section("sft")
    kw = build_sft_config_kwargs(sft, tmp_path / "sft")
    assert "warmup_ratio" not in kw
    assert kw["warmup_steps"] == 0.03
    assert kw["max_length"] == 3072
    assert kw["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert kw["eval_strategy"] == "steps"
    assert kw["bf16"] is True
    assert kw["gradient_checkpointing"] is True
    assert kw["optim"] == "adamw_torch_fused"
    assert kw["remove_unused_columns"] is False
    assert kw["report_to"] == "none"
    assert kw["per_device_train_batch_size"] == 1
    assert kw["gradient_accumulation_steps"] == 32
    assert kw["prediction_loss_only"] is True
    assert kw["eval_accumulation_steps"] == 1
    assert kw["train_sampling_strategy"] == "group_by_length"
    source = (ROOT / "pipeline" / "sft" / "train.py").read_text()
    assert "warmup_ratio=" not in source
    kit = (ROOT / "recipes" / "lumen-accountant" / "train" / "train_sft.py").read_text()
    assert "warmup_ratio=" not in kit
    assert "group_by_length=" not in kit
    assert "train_sampling_strategy=\"group_by_length\"" in kit


def test_locked_sftconfig_instantiates_when_train_extras_present(tmp_path):
    pytest.importorskip("trl")
    pytest.importorskip("transformers")
    recipe = load_recipe(LUMEN_RECIPE)
    sft = dict(recipe.section("sft"))
    train = dict(sft["train"])
    train["bf16"] = False
    sft["train"] = train
    args = build_sft_config(sft, tmp_path / "sft")
    assert args.warmup_steps == 0.03
    assert args.max_length == 3072
    assert args.dataset_kwargs == {"skip_prepare_dataset": True}
    assert args.prediction_loss_only is True
    assert args.eval_accumulation_steps == 1
    assert args.train_sampling_strategy == "group_by_length"
    assert args.per_device_train_batch_size == 1
