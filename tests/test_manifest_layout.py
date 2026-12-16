import hashlib
import json
from pathlib import Path

from pipeline.config import load_recipe
from pipeline.datagen.verify import check_layout, check_literal_amounts, find_layout, verify_splits
from pipeline.export.manifest import build_manifest, write_manifests

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "lumen-accountant" / "recipe.yaml"


def _row(content, skill="nudge"):
    return {"id": "x", "skill": skill,
            "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": content}]}


def test_layout_check_off_by_default():
    r = load_recipe(RECIPE)
    assert r.data["datagen"]["verify"]["layout"]["enabled"] is False
    bad = _row(json.dumps({"surface": "s", "headline": "Over by \u0e3f1,220", "blocks": []}))
    kept, _ = verify_splits({"train": [bad]}, r.data["datagen"]["verify"], r.dir, None)
    assert len(kept["train"]) == 1


def test_layout_flag_rejects_literal_amounts():
    cfg = {"enabled": True, "skills": [], "check_literal_amounts": True}
    bad = _row('Here you go: {"surface": "home", "headline": "You spent \u0e3f1,220", '
               '"blocks": [{"type": "t", "value": "{goal.dining.projected}"}]}')
    errs = check_layout(bad, cfg)
    assert errs and all(e.startswith("layout literal amount") for e in errs)
    good = _row(json.dumps({"surface": "home", "headline": "Projected {goal.dining.projected}",
                            "blocks": [{"type": "t", "value": "{goal.dining.projected}"}]}))
    assert check_layout(good, cfg) == []


def test_layout_numeric_json_value_and_required_skill():
    assert check_literal_amounts({"surface": "s", "headline": "h", "blocks": [{"amount": 1220}]})
    cfg = {"enabled": True, "skills": ["layout"]}
    assert check_layout(_row("plain text", skill="layout"), cfg)
    assert check_layout(_row("plain text", skill="nudge"), cfg) == []
    assert find_layout('{"a": 1}') is None


def test_layout_schema_validation(tmp_path):
    schema = tmp_path / "layout.schema.json"
    schema.write_text(json.dumps({"type": "object", "required": ["surface", "headline", "blocks"],
                                  "properties": {"blocks": {"type": "array", "maxItems": 1}}}))
    import jsonschema
    v = jsonschema.Draft202012Validator(json.loads(schema.read_text()))
    row = _row(json.dumps({"surface": "s", "headline": "h", "blocks": [{}, {}]}))
    errs = check_layout(row, {"enabled": True}, v)
    assert any("schema" in e for e in errs)


def test_manifest_fields_and_hash(tmp_path):
    r = load_recipe(RECIPE)
    out = tmp_path / "gguf"
    out.mkdir()
    g = out / "qwen3_5-2b-acct-Q4_K_M.gguf"
    g.write_bytes(b"GGUF-fake")
    written = write_manifests(r, out)
    assert (out / "model-manifest.json") in written
    man = json.loads((out / "model-manifest.json").read_text())
    assert man["artifact"]["filename"] == "qwen3_5-2b-acct-Q4_K_M.gguf"
    assert man["artifact"]["sha256"] == hashlib.sha256(b"GGUF-fake").hexdigest()
    assert man["artifact"]["size_bytes"] == 9
    assert man["artifact"]["quant"] == "Q4_K_M"
    assert man["base_model"] == "Qwen/Qwen3.5-2B"
    assert man["chat_template_id"] == "qwen3_5"
    for k in ("schema_version", "tools_version", "tool_schema_version", "context_length",
              "recommended_sampling", "recipe_git_sha", "format_status"):
        assert k in man
    assert man["context_length"] == 8192
    assert man["recommended_sampling"] == {"temperature": 0}
    assert man["format_status"] == "pending App Builder confirmation"
    assert man["recipe_git_sha"] is None or len(man["recipe_git_sha"]) == 40
    assert build_manifest(r, out / "missing.gguf", "Q8_0")["artifact"]["sha256"] is None
