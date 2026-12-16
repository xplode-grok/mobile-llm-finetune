import json
import subprocess
import sys

from pipeline.config import load_recipe
from pipeline.plugins import load_plugin
from tests.conftest import LUMEN, LUMEN_RECIPE


def test_adapter_generator_matches_kit_generator(tmp_path):
    subprocess.run([sys.executable, "-m", "gen.generate", "--config", "gen/config.sample.json", "--out", str(tmp_path)],
                   cwd=LUMEN, check=True, capture_output=True)
    r = load_recipe(LUMEN_RECIPE)
    gen = load_plugin("adapter.py:generate", r.dir)
    splits = gen(LUMEN / "gen/config.sample.json", r.dir)
    for split in ("train", "valid", "test"):
        kit = [json.loads(l) for l in (tmp_path / f"{split}.jsonl").open(encoding="utf-8")]
        assert splits[split] == kit, split


def test_committed_samples_match_generator(tmp_path):
    r = load_recipe(LUMEN_RECIPE)
    gen = load_plugin("adapter.py:generate", r.dir)
    splits = gen(LUMEN / "gen/config.sample.json", r.dir)
    for split in ("valid", "test"):
        kit = [json.loads(l) for l in (LUMEN / "data" / "sample" / f"{split}.jsonl").open(encoding="utf-8")]
        assert splits[split] == kit, split


def test_lumen_verifier_checks_tools():
    r = load_recipe(LUMEN_RECIPE)
    verify = load_plugin("adapter.py:verify_row", r.dir)
    ok = {"skill": "tools", "tools": [{"type": "function", "function": {"name": "calculate", "parameters": {}}}],
          "messages": [{"role": "user", "content": "1+1"},
                       {"role": "assistant", "content": "", "tool_calls": [
                           {"type": "function", "function": {"name": "calculate", "arguments": {"expression": "1+1"}}}]}]}
    assert verify(ok, "train") == []
    bad = json.loads(json.dumps(ok))
    bad["messages"][1]["tool_calls"][0]["function"]["name"] = "delete_everything"
    assert any("unknown tool call" in e for e in verify(bad, "train"))
    bad_args = json.loads(json.dumps(ok))
    bad_args["messages"][1]["tool_calls"][0]["function"]["arguments"] = {}
    assert verify(bad_args, "train")
    assert verify({**ok, "meta": {"holdout_bank": True}}, "train")
    assert verify({**ok, "meta": {"holdout_bank": True}}, "test") == []
