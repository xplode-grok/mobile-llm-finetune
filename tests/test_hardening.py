import json
import os
from pathlib import Path

import pytest

from pipeline.config import ConfigError, load_recipe, validate
from pipeline.eval.run import EvalError, read_http_json, require_loopback_server
from pipeline.export.gguf import LlamaCppError, pinned_llama_cpp_revision, verify_llama_cpp_checkout
from pipeline.hub import HubError, load_manifest, require_revision, verify_snapshot
from pipeline.plugins import PluginError, load_plugin, resolve_ref
from tests.conftest import LUMEN, LUMEN_RECIPE, ROOT


def test_plugin_rejects_outside_python_file(tmp_path):
    outsider = tmp_path / "outside.py"
    outsider.write_text("def generate(*a, **k):\n    return {}\n")
    with pytest.raises(PluginError, match="absolute|repository root|\\.\\."):
        resolve_ref(f"{outsider}:generate", LUMEN)
    rel = os.path.relpath(outsider, LUMEN)
    with pytest.raises(PluginError):
        load_plugin(f"{rel}:generate", LUMEN)


def test_plugin_rejects_dotdot_and_absolute():
    with pytest.raises(PluginError, match="\\.\\."):
        resolve_ref("../adapter.py:generate", LUMEN)
    with pytest.raises(PluginError, match="absolute"):
        resolve_ref("/tmp/evil.py:generate", LUMEN)


def test_plugin_rejects_symlink_escape(tmp_path):
    outsider = tmp_path / "escaped.py"
    outsider.write_text("def generate(*a, **k):\n    return {}\n")
    link = LUMEN / "escape_link.py"
    try:
        link.symlink_to(outsider)
        with pytest.raises(PluginError, match="repository root"):
            resolve_ref("escape_link.py:generate", LUMEN)
    finally:
        if link.exists() or link.is_symlink():
            link.unlink()


def test_recipe_name_allowlist():
    with pytest.raises(ConfigError, match="name"):
        validate({"name": "bad name", "base_model": {"id": "m"}})
    with pytest.raises(ConfigError, match="name"):
        validate({"name": "../x", "base_model": {"id": "m"}})
    validate({"name": "lumen-accountant", "base_model": {"id": "m"}})
    with pytest.raises(ConfigError, match="name"):
        validate({"name": ".", "base_model": {"id": "m"}})
    with pytest.raises(ConfigError, match="name"):
        validate({"name": "..", "base_model": {"id": "m"}})


def test_quantization_allowlist():
    with pytest.raises(ConfigError, match="quantizations"):
        validate({"name": "a", "base_model": {"id": "m"}, "export": {"quantizations": ["Q3_K"]}})
    validate({"name": "a", "base_model": {"id": "m"}, "export": {"quantizations": ["Q4_K_M", "IQ4_XS"]}})


def test_trust_remote_code_true_is_rejected():
    with pytest.raises(ConfigError, match="trust_remote_code"):
        validate({"name": "a", "base_model": {"id": "m", "trust_remote_code": True}})


def test_revision_must_be_full_sha():
    with pytest.raises(ConfigError, match="40-character"):
        validate({"name": "a", "base_model": {"id": "m", "revision": "main"}})
    with pytest.raises(HubError, match="40-character"):
        require_revision("abc")


def test_eval_loopback_and_host_arg():
    with pytest.raises(ConfigError, match="loopback"):
        validate({"name": "a", "base_model": {"id": "m"}, "eval": {"server": {"host": "0.0.0.0"}}})
    with pytest.raises(ConfigError, match="--host"):
        validate({"name": "a", "base_model": {"id": "m"}, "eval": {"server": {"extra_args": ["--host", "0.0.0.0"]}}})
    with pytest.raises(EvalError, match="loopback"):
        require_loopback_server({"host": "8.8.8.8", "extra_args": []})
    require_loopback_server({"host": "127.0.0.1", "extra_args": ["--jinja"]})


def test_http_response_size_cap():
    class Resp:
        def read(self, n):
            return b"x" * n
    with pytest.raises(EvalError, match="exceeded"):
        read_http_json(Resp(), limit=16)


def test_committed_manifests_are_populated():
    primary = load_manifest(LUMEN / "base_model.sha256.json")
    fallback = load_manifest(LUMEN / "base_model.fallback.sha256.json")
    assert primary["revision"] == "15852e8c16360a2fea060d615a32b45270f8a8fc"
    assert "model.safetensors-00001-of-00001.safetensors" in primary["files"]
    assert fallback["revision"] == "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    r = load_recipe(LUMEN_RECIPE)
    assert r.data["export"]["llama_cpp_revision"] == "18e1bd7e513971330432b4d0f5b217cf5237dbc1"


def test_placeholder_manifest_aborts(tmp_path):
    p = tmp_path / "placeholder.json"
    p.write_text(json.dumps({"placeholder": True, "files": {}}))
    with pytest.raises(HubError, match="placeholder"):
        load_manifest(p)


def test_snapshot_hash_mismatch(tmp_path):
    blob = tmp_path / "config.json"
    blob.write_text("{}", encoding="utf-8")
    manifest = {"files": {"config.json": "0" * 64}}
    with pytest.raises(HubError, match="mismatch"):
        verify_snapshot(tmp_path, manifest)


def test_snapshot_rejects_unlisted_dangerous_files(tmp_path):
    blob = tmp_path / "config.json"
    blob.write_text("{}", encoding="utf-8")
    digest = __import__("hashlib").sha256(b"{}").hexdigest()
    (tmp_path / "evil.py").write_text("print('nope')\n")
    (tmp_path / "weights.pkl").write_bytes(b"pickle")
    (tmp_path / "extra.safetensors").write_bytes(b"weights")
    manifest = {"files": {"config.json": digest}}
    with pytest.raises(HubError, match="unlisted"):
        verify_snapshot(tmp_path, manifest)


def _init_git_repo(repo: Path) -> str:
    import subprocess
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "--allow-empty", "-q", "-m", "init"], check=True)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def test_llama_cpp_revision_mismatch(tmp_path):
    repo = tmp_path / "llama.cpp"
    _init_git_repo(repo)
    with pytest.raises(LlamaCppError, match="expected pinned"):
        verify_llama_cpp_checkout({"llama_cpp_dir": str(repo),
                                   "llama_cpp_revision": "18e1bd7e513971330432b4d0f5b217cf5237dbc1"})
    with pytest.raises(LlamaCppError, match="40-character"):
        pinned_llama_cpp_revision({"llama_cpp_revision": "master"})


def test_llama_cpp_dirty_tree_is_rejected(tmp_path):
    repo = tmp_path / "llama.cpp"
    sha = _init_git_repo(repo)
    (repo / "dirty.txt").write_text("changed\n")
    with pytest.raises(LlamaCppError, match="dirty"):
        verify_llama_cpp_checkout({"llama_cpp_dir": str(repo), "llama_cpp_revision": sha})


def test_run_or_resume_refuses_disabled_guard(tmp_path):
    text = (ROOT / "scripts" / "run_or_resume.sh").read_text()
    assert "git pull" not in text.replace("# Never git pull or git fetch.", "")
    assert "git fetch" not in text.replace("# Never git pull or git fetch.", "")
    assert "gaming_guard.enabled is false" in text
    assert "env -u MLF_TASKLIST" in text
    assert 'PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"' in text
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "name: tmp-recipe\n"
        "base_model: {id: Qwen/Qwen3.5-2B, revision: '15852e8c16360a2fea060d615a32b45270f8a8fc'}\n"
        "sft:\n  gaming_guard:\n    enabled: false\n    command: [bash, scripts/gaming_guard.sh]\n"
    )
    import subprocess, sys
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(["bash", str(ROOT / "scripts" / "run_or_resume.sh"), str(recipe)],
                          cwd=ROOT, capture_output=True, text=True, env=env)
    assert proc.returncode == 2
    assert "gaming_guard.enabled is false" in proc.stderr


def test_lockfiles_are_hash_pinned():
    torch = (ROOT / "requirements" / "torch-cu128.lock").read_text()
    train = (ROOT / "requirements" / "train.lock").read_text()
    cpu = (ROOT / "requirements" / "cpu.lock").read_text()
    assert "--hash=sha256:" in torch and "torch==2.11.0+cu128" in torch
    assert "--hash=sha256:" in train
    assert not any(line.startswith("torch==") for line in train.splitlines())
    assert "datasets==5.2.0" in train
    assert "fsspec==2026.9.0" in train
    assert "--hash=sha256:" in cpu
    docs = (ROOT / "README.md").read_text() + (ROOT / "docs" / "TRAINING_HOST.md").read_text()
    assert "--require-hashes" in docs
    assert "--index-url https://download.pytorch.org/whl/cu128" in docs
    assert "--extra-index-url" in docs  # documented as forbidden
    host = (ROOT / "docs" / "TRAINING_HOST.md").read_text()
    assert "wsl.exe -d ml-ubuntu" in host
    kit = (ROOT / "recipes" / "lumen-accountant" / "train" / "export_gguf.sh").read_text()
    assert "18e1bd7e513971330432b4d0f5b217cf5237dbc1" in kit
    assert "rev-parse HEAD" in kit
