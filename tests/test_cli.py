import json
import os
import subprocess
import sys

import pytest

from pipeline.cli import STAGES, build_parser, main
from tests.conftest import LUMEN_RECIPE, ROOT


def test_parser_has_all_stages():
    p = build_parser()
    for stage in STAGES:
        argv = [stage, "--recipe", "r.yaml"]
        if stage == "train":
            argv.append("--dry-run")
        assert p.parse_args(argv).stage == stage
    a = p.parse_args(["train", "--recipe", "r.yaml", "--resume"])
    assert a.resume == "latest"
    assert p.parse_args(["train", "--recipe", "r.yaml", "--resume", "ckpt"]).resume == "ckpt"
    assert p.parse_args(["train", "--recipe", "r.yaml"]).resume is None


def test_recipe_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train"])


def test_help_runs_as_module():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    for argv in (["--help"], ["train", "--help"], ["eval", "--help"]):
        out = subprocess.run([sys.executable, "-m", "pipeline", *argv], capture_output=True, text=True, env=env, cwd=ROOT)
        assert out.returncode == 0, out.stderr
        assert "usage" in out.stdout


def test_bad_recipe_returns_2(tmp_path, capsys):
    assert main(["train", "--recipe", str(tmp_path / "missing.yaml")]) == 2
    assert "not found" in capsys.readouterr().err


def test_train_dry_run(capsys):
    assert main(["train", "--recipe", str(LUMEN_RECIPE), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["base_model"] == "Qwen/Qwen3.5-2B" and plan["effective_batch"] == 32
    assert plan["revision"] == "15852e8c16360a2fea060d615a32b45270f8a8fc"


def test_export_dry_run(capsys):
    assert main(["export", "--recipe", str(LUMEN_RECIPE), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "convert_hf_to_gguf.py" in out and "Q4_K_M" in out


def test_align_reports_not_implemented(capsys):
    assert main(["align", "--recipe", str(LUMEN_RECIPE)]) == 2  # method none
    assert main(["align", "--recipe", str(LUMEN_RECIPE), "--method", "grpo"]) == 3


def test_datagen_then_eval_baseline(tmp_path, capsys):
    out = tmp_path / "data"
    assert main(["datagen", "--recipe", str(LUMEN_RECIPE), "--generator-config", "gen/config.sample.json",
                 "--out", str(out)]) == 0
    report = json.loads((out / "datagen_report.json").read_text())
    assert report["verify"]["splits"]["train"]["kept"] == 450
    assert (out / "test.jsonl").exists()
    capsys.readouterr()
    # eval needs the held-out file at eval.test_file; point at the generated one via --baseline through the scorer
    from pipeline.config import load_recipe
    from pipeline.eval.run import run_eval
    r = load_recipe(LUMEN_RECIPE)
    r.data["eval"]["test_file"] = str(out / "test.jsonl")
    assert run_eval(r, baseline="gold", out=str(tmp_path / "eval")) == 0
    rep = json.loads((tmp_path / "eval" / "eval_baseline_gold.json").read_text())
    task = rep["result"]["task"]
    assert task["headline"]["json_validity"] == 1.0
    assert task["metrics"]["parse"]["txn_exact"]["mean"] == 1.0


def test_eval_refuses_without_quantized_artifact(tmp_path, capsys):
    from pipeline.config import load_recipe
    from pipeline.eval.run import run_eval
    out = tmp_path / "data"
    main(["datagen", "--recipe", str(LUMEN_RECIPE), "--generator-config", "gen/config.sample.json", "--out", str(out)])
    r = load_recipe(LUMEN_RECIPE)
    r.data["eval"]["test_file"] = str(out / "test.jsonl")
    assert run_eval(r, artifact=str(tmp_path / "missing.gguf"), out=str(tmp_path / "eval")) == 2
    assert "quantized artifact not found" in capsys.readouterr().err


def test_eval_scores_prediction_files_offline(tmp_path):
    from pipeline.config import load_recipe
    from pipeline.eval.run import build_cases, run_eval
    from pipeline.io import read_jsonl, write_jsonl
    out = tmp_path / "data"
    main(["datagen", "--recipe", str(LUMEN_RECIPE), "--generator-config", "gen/config.sample.json", "--out", str(out)])
    cases = build_cases(read_jsonl(out / "test.jsonl"))
    gold = [{"id": c["id"], "turn": c["turn"], "content": c["gold"].get("content") or "",
             "tool_calls": c["gold"].get("tool_calls") or [], "completion_tokens": 12} for c in cases]
    write_jsonl(tmp_path / "gold_preds.jsonl", gold)
    empty = [{**g, "content": "", "tool_calls": []} for g in gold]
    write_jsonl(tmp_path / "empty_preds.jsonl", empty)
    r = load_recipe(LUMEN_RECIPE)
    r.data["eval"]["test_file"] = str(out / "test.jsonl")
    assert run_eval(r, pred=str(tmp_path / "gold_preds.jsonl"), base_pred=str(tmp_path / "empty_preds.jsonl"),
                    out=str(tmp_path / "eval")) == 0
    rep = json.loads((tmp_path / "eval" / "eval_report.json").read_text())
    assert rep["tuned"]["task"]["headline"]["json_validity"] == 1.0
    assert rep["delta_generic"]["parse"]["json_valid"]["delta"] > 0
    assert rep["tuned"]["generic"]["parse"]["tokens_to_answer"]["mean"] == 12
