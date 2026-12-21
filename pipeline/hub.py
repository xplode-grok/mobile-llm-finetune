"""Pinned Hugging Face base-model loading.

Train and export require a full 40-character commit SHA, `trust_remote_code=False`,
safetensors weights, and a committed sha256 manifest that is verified before load.
A missing, placeholder, or mismatched manifest aborts the run.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .config import ConfigError, Recipe

REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
UNLISTED_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".py"}


class HubError(ConfigError):
    pass


def require_revision(value: Any, field: str = "base_model.revision") -> str:
    if not isinstance(value, str) or not REVISION_RE.fullmatch(value.strip().lower()):
        raise HubError(f"{field}: required full 40-character commit SHA")
    return value.strip().lower()


def reject_trust_remote_code(cfg: dict, field: str = "base_model.trust_remote_code") -> None:
    if cfg.get("trust_remote_code") is True:
        raise HubError(f"{field}: must be false; remote code execution is not allowed")


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise HubError(f"base-model sha256 manifest not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HubError(f"{path}: invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise HubError(f"{path}: manifest must be a mapping")
    if data.get("placeholder") is True:
        raise HubError(f"{path}: placeholder manifest; populate real sha256 hashes before train/export")
    files = data.get("files")
    if not isinstance(files, dict) or not files:
        raise HubError(f"{path}: manifest files map is empty; refusing to load the base model")
    for name, digest in files.items():
        if not isinstance(name, str) or not name or name.startswith("/") or ".." in Path(name).parts:
            raise HubError(f"{path}: invalid manifest path {name!r}")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest.lower()):
            raise HubError(f"{path}: invalid sha256 for {name}")
    rev = data.get("revision")
    if rev is not None:
        require_revision(rev, f"{path}: revision")
    return data


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_snapshot(snapshot_dir: Path, manifest: dict) -> None:
    snapshot_dir = Path(snapshot_dir)
    missing, mismatched = [], []
    for name, expected in manifest["files"].items():
        path = snapshot_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        got = file_sha256(path)
        if got != expected.lower():
            mismatched.append(f"{name}: expected {expected.lower()}, got {got}")
    if missing or mismatched:
        detail = []
        if missing:
            detail.append("missing: " + ", ".join(missing))
        if mismatched:
            detail.append("mismatch: " + "; ".join(mismatched))
        raise HubError("base-model sha256 verification failed (" + "; ".join(detail) + ")")
    reject_unlisted_dangerous_files(snapshot_dir, manifest)


def reject_unlisted_dangerous_files(snapshot_dir: Path, manifest: dict) -> None:
    """Refuse snapshots that contain unlisted weights, pickles, or Python files."""
    allowed = set(manifest["files"])
    extras = []
    for path in Path(snapshot_dir).rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(snapshot_dir).as_posix()
        if rel in allowed:
            continue
        suffix = path.suffix.lower()
        if suffix in UNLISTED_SUFFIXES or path.name.endswith(".safetensors"):
            extras.append(rel)
    if extras:
        raise HubError("snapshot contains unlisted weight/pickle/Python files: " + ", ".join(sorted(extras)))


def snapshot_dir_for(model_id: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=model_id, revision=revision, local_files_only=False))


def prepare_base_model(recipe: Recipe, *, fallback: bool = False) -> dict:
    """Validate pins, download the pinned snapshot, and verify the sha256 manifest."""
    bm = recipe.data["base_model"]
    reject_trust_remote_code(bm)
    if fallback:
        model_id = bm.get("fallback")
        if not model_id:
            raise HubError("base_model.fallback is not set")
        revision = require_revision(bm.get("fallback_revision"), "base_model.fallback_revision")
        manifest_rel = bm.get("fallback_sha256_manifest")
        field_manifest = "base_model.fallback_sha256_manifest"
    else:
        model_id = bm["id"]
        revision = require_revision(bm.get("revision"), "base_model.revision")
        manifest_rel = bm.get("sha256_manifest")
        field_manifest = "base_model.sha256_manifest"
    if not manifest_rel:
        raise HubError(f"{field_manifest}: required for train and export")
    manifest_path = recipe.resolve(manifest_rel)
    assert manifest_path is not None
    manifest = load_manifest(manifest_path)
    if manifest.get("model_id") and manifest["model_id"] != model_id:
        raise HubError(f"{manifest_path}: model_id {manifest['model_id']!r} does not match {model_id!r}")
    if manifest.get("revision") and manifest["revision"] != revision:
        raise HubError(f"{manifest_path}: revision {manifest['revision']} does not match {revision}")
    snap = snapshot_dir_for(model_id, revision)
    verify_snapshot(snap, manifest)
    return {
        "model_id": model_id,
        "revision": revision,
        "snapshot": snap,
        "load_path": str(snap),
        "pretrained_kwargs": {
            "trust_remote_code": False,
            "use_safetensors": True,
            "local_files_only": True,
        },
        "tokenizer_kwargs": {
            "trust_remote_code": False,
            "local_files_only": True,
        },
    }


def prepare_from_kit_config(cfg: dict, config_path: Path) -> dict:
    """Same pin checks as the pipeline, for recipes/lumen-accountant/train/train_sft.py."""
    reject_trust_remote_code(cfg, "trust_remote_code")
    model_id = cfg.get("model")
    if not model_id:
        raise HubError("model: required")
    revision = require_revision(cfg.get("revision"), "revision")
    manifest_rel = cfg.get("sha256_manifest")
    if not manifest_rel:
        raise HubError("sha256_manifest: required for train and export")
    manifest_path = Path(manifest_rel)
    if not manifest_path.is_absolute():
        manifest_path = (Path(config_path).resolve().parent / manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    if manifest.get("model_id") and manifest["model_id"] != model_id:
        raise HubError(f"{manifest_path}: model_id {manifest['model_id']!r} does not match {model_id!r}")
    if manifest.get("revision") and manifest["revision"] != revision:
        raise HubError(f"{manifest_path}: revision {manifest['revision']} does not match {revision}")
    snap = snapshot_dir_for(model_id, revision)
    verify_snapshot(snap, manifest)
    return {
        "model_id": model_id,
        "revision": revision,
        "snapshot": snap,
        "load_path": str(snap),
        "pretrained_kwargs": {
            "trust_remote_code": False,
            "use_safetensors": True,
            "local_files_only": True,
        },
        "tokenizer_kwargs": {
            "trust_remote_code": False,
            "local_files_only": True,
        },
    }


def require_train_export_pins(recipe: Recipe) -> None:
    """Fail closed before train/export if revision, remote-code, or manifest pins are missing."""
    bm = recipe.data["base_model"]
    reject_trust_remote_code(bm)
    require_revision(bm.get("revision"), "base_model.revision")
    if not bm.get("sha256_manifest"):
        raise HubError("base_model.sha256_manifest: required for train and export")
    manifest_path = recipe.resolve(bm["sha256_manifest"])
    assert manifest_path is not None
    manifest = load_manifest(manifest_path)
    if manifest.get("revision") and manifest["revision"] != bm["revision"].strip().lower():
        raise HubError("base_model.sha256_manifest revision does not match base_model.revision")
    if bm.get("fallback"):
        require_revision(bm.get("fallback_revision"), "base_model.fallback_revision")
        if not bm.get("fallback_sha256_manifest"):
            raise HubError("base_model.fallback_sha256_manifest: required when fallback is set")
        fb_path = recipe.resolve(bm["fallback_sha256_manifest"])
        assert fb_path is not None
        load_manifest(fb_path)
