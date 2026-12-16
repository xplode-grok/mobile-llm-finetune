"""model-manifest.json sidecar written next to each exported GGUF.

Format status: **pending App Builder confirmation**. The field set below follows the current app
contract (the Lumen kit: Qwen3.5 XML tool calls, enable_thinking=false, the 12 tools in
schema/tools.json, llama-server at n_ctx 8192, temperature 0). If App Builder changes the contract,
update MANIFEST_FORMAT_VERSION and this module together.

GGUF metadata: llama.cpp's command-line gguf tools cannot add arbitrary keys
(convert_hf_to_gguf.py --metadata only overrides known authorship/sampling keys, gguf_set_metadata.py
only changes existing scalar keys, gguf_new_metadata.py only rewrites known keys), so the version
keys live in the sidecar only. Embedding them in the GGUF would need a small gguf-py rewrite step.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = "model-manifest.json"
MANIFEST_FORMAT = "model-manifest"
MANIFEST_FORMAT_VERSION = 1
FORMAT_STATUS = "pending App Builder confirmation"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_sha(repo_dir: Path) -> str | None:
    """HEAD commit of the repository holding the recipe, or None outside a git checkout."""
    try:
        out = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and len(sha) == 40 else None


def git_dirty(repo_dir: Path) -> bool | None:
    try:
        out = subprocess.run(["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip()) if out.returncode == 0 else None


def artifact_stem(recipe_name: str, ex: dict) -> str:
    return ex.get("artifact_stem") or recipe_name


def build_manifest(recipe, gguf: Path, quant: str) -> dict:
    ex = recipe.section("export")
    man = ex.get("manifest") or {}
    contract = recipe.section("contract")
    ev_server = (recipe.section("eval").get("server") or {})
    return {
        "manifest_format": MANIFEST_FORMAT,
        "manifest_format_version": MANIFEST_FORMAT_VERSION,
        "format_status": FORMAT_STATUS,
        "recipe": recipe.name,
        "artifact": {
            "filename": gguf.name,
            "sha256": sha256_file(gguf) if gguf.is_file() else None,
            "size_bytes": gguf.stat().st_size if gguf.is_file() else None,
            "quant": quant,
            "format": "gguf",
        },
        "base_model": recipe.data["base_model"]["id"],
        "chat_template_id": man.get("chat_template_id") or (
            Path(ex["chat_template"]).name if ex.get("chat_template") else None),
        "chat_template_kwargs": dict(recipe.section("sft").get("chat_template_kwargs") or {}),
        "tool_call_format": contract.get("tool_call_format"),
        "schema_version": contract.get("schema_version"),
        "tools_version": contract.get("tools_version"),
        "tool_schema_version": contract.get("tools_version"),
        "tools_file": contract.get("tools_file"),
        "context_length": contract.get("context_length", ev_server.get("ctx")),
        "recommended_sampling": dict(contract.get("sampling") or {"temperature": 0}),
        "recipe_git_sha": git_sha(recipe.dir),
        "recipe_git_dirty": git_dirty(recipe.dir),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gguf_metadata_versions": "not embedded: llama.cpp gguf CLI tools cannot add custom keys; see sidecar",
    }


def write_manifests(recipe, out_dir: Path, dry_run: bool = False) -> list[Path]:
    """Write <stem>-<quant>.model-manifest.json (and model-manifest.json for the default artifact)."""
    ex = recipe.section("export")
    stem = artifact_stem(recipe.name, ex)
    written: list[Path] = []
    default_quant = (ex.get("manifest") or {}).get("default_quant", "Q4_K_M")
    for q in ex.get("quantizations") or ["Q4_K_M"]:
        gguf = out_dir / f"{stem}-{q}.gguf"
        man = build_manifest(recipe, gguf, q)
        targets = [out_dir / f"{stem}-{q}.model-manifest.json"]
        if q == default_quant:
            targets.append(out_dir / MANIFEST_NAME)
        if dry_run:
            for t in targets:
                print(f"[manifest] would write {t} for {gguf.name}"
                      + ("" if gguf.is_file() else " (artifact not built yet)"))
            continue
        if not gguf.is_file():
            print(f"[manifest] skip {gguf.name}: not found")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        for t in targets:
            t.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            written.append(t)
            print(f"[manifest] wrote {t}")
    return written
