"""Recipe configuration: load one YAML file per recipe, validate it, resolve paths.

All relative paths inside a recipe are resolved against the directory that holds recipe.yaml.
Unknown keys are rejected so typos fail loudly instead of being silently ignored.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

EXIT_GUARD_BUSY = 75  # distinct exit code: gaming guard says the GPU host is busy; retry later
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
REVISION_RE = re.compile(r"^[0-9a-fA-F]{40}$")
ALLOWED_QUANTIZATIONS = ("Q4_K_M", "Q8_0", "Q4_0", "Q5_K_M", "Q6_K", "IQ4_XS", "F16", "BF16")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
DEFAULT_GUARD_PROCESSES = ["BlackDesert64.exe", "Wow*.exe", "MonsterHunterWilds.exe", "MonsterHunter*"]


class ConfigError(ValueError):
    pass


# Schema: key -> (type or tuple of types, nested schema or None). A key ending in "?" is optional.
_NUM = (int, float)

SCHEMA: dict[str, Any] = {
    "name": str,
    "description?": str,
    "base_model": {
        "id": str,
        "revision?": str,                 # full 40-char commit SHA; required for train and export
        "fallback?": str,
        "fallback_revision?": str,
        "sha256_manifest?": str,          # recipe-relative committed hash manifest
        "fallback_sha256_manifest?": str,
        "trust_remote_code?": bool,
    },
    "output_dir?": str,
    "datagen?": {
        "generator?": str,            # plugin "file.py:func" returning {"train": [...], "valid": [...], "test": [...]}
        "generator_config?": str,
        "output_dir?": str,
        "teacher?": {
            "enabled?": bool,
            "base_url?": str,         # OpenAI-compatible endpoint; key read from api_key_env, never stored in YAML
            "model?": str,
            "api_key_env?": str,
            "tasks?": [str],
            "temperature?": _NUM,
            "max_tokens?": int,
        },
        "verify?": {
            "recipe_verifier?": str,  # plugin "file.py:func" (row, split) -> list[str] of failure reasons
            "json_skills?": [str],    # skills whose assistant content must be valid JSON
            "schemas?": dict,         # skill -> JSON schema path (assistant content validated against it)
            "grounding?": {
                "enabled?": bool,
                "skills?": [str],
                "fields?": [str],     # JSON fields whose numbers must appear in the source text
            },
            "dedupe?": bool,
            "heldout_split?": str,    # split name treated as held-out (never trained on)
        },
    },
    "sft?": {
        "backend?": str,              # trl | unsloth
        "method?": str,               # lora | qlora
        "train_file?": str,
        "valid_file?": str,
        "skill_repeat?": dict,
        "max_seq_len?": int,
        "chat_template_kwargs?": dict,
        "loss_mask?": str,            # assistant_spans (ChatML span masking) | completion_only
        "lora?": {
            "r?": int,
            "alpha?": int,
            "dropout?": _NUM,
            "target_modules?": (str, list),
            "exclude_modules?": (str, type(None)),
        },
        "train?": {
            "epochs?": _NUM,
            "max_steps?": int,
            "lr?": _NUM,
            "lr_scheduler?": str,
            "warmup_ratio?": _NUM,
            "weight_decay?": _NUM,
            "per_device_batch?": int,
            "grad_accum?": int,
            "bf16?": bool,
            "gradient_checkpointing?": bool,
            "eval_steps?": int,
            "logging_steps?": int,
            "seed?": int,
            "optim?": str,
        },
        "checkpoint?": {
            "save_steps?": int,
            "save_total_limit?": int,
        },
        "gaming_guard?": {
            "enabled?": bool,
            "command?": (str, list),
            "processes?": [str],
            "check_every_steps?": int,
            "timeout_s?": _NUM,
            "busy_exit_code?": int,
        },
        "schedule?": {
            "timezone?": str,
            "local_time?": str,
            "label?": str,
        },
    },
    "align?": {
        "method?": str,               # none | grpo | dpo
        "reward_verifier?": str,      # plugin used as GRPO reward
        "tasks?": [str],
        "beta?": _NUM,
        "num_generations?": int,
        "lr?": _NUM,
        "max_steps?": int,
    },
    "eval?": {
        "test_file?": str,
        "scorer?": str,               # plugin (cases, preds) -> report dict
        "artifact?": str,             # quantized exported artifact (GGUF)
        "reference_artifact?": str,   # higher-precision export (e.g. Q8_0) to measure quantization loss
        "base_model_artifact?": str,  # quantized base model for the few-shot baseline
        "few_shot?": {
            "k?": int,
            "examples_file?": str,
        },
        "server?": {
            "binary?": str,
            "host?": str,
            "port?": int,
            "ctx?": int,
            "extra_args?": [str],
        },
        "max_tokens?": int,
        "limit?": int,
        "grammar_check?": bool,
    },
    "export?": {
        "targets?": [str],            # gguf | mlx | litert
        "llama_cpp_dir?": str,
        "llama_cpp_revision?": str,   # full 40-char llama.cpp commit SHA
        "quantizations?": [str],
        "imatrix?": {
            "enabled?": bool,
            "calibration_file?": str,
            "chunks?": int,
            "ctx?": int,
        },
        "chat_template?": str,
        "out_dir?": str,
    },
}


def _typename(t: Any) -> str:
    if isinstance(t, tuple):
        return " | ".join(_typename(x) for x in t)
    if isinstance(t, list):
        return "list"
    return {str: "str", int: "int", float: "float", bool: "bool", dict: "mapping", type(None): "null"}.get(t, str(t))


def _check(value: Any, schema: Any, path: str, errors: list[str]) -> None:
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            errors.append(f"{path or '<root>'}: expected mapping, got {_typename(type(value))}")
            return
        known = {k.rstrip("?") for k in schema}
        for k in value:
            if k not in known:
                errors.append(f"{path + '.' if path else ''}{k}: unknown key")
        for k, sub in schema.items():
            optional = k.endswith("?")
            key = k.rstrip("?")
            here = f"{path + '.' if path else ''}{key}"
            if key not in value or value[key] is None and optional:
                if not optional:
                    errors.append(f"{here}: required")
                continue
            _check(value[key], sub, here, errors)
        return
    if isinstance(schema, list):
        if not isinstance(value, list):
            errors.append(f"{path}: expected list")
            return
        for i, v in enumerate(value):
            _check(v, schema[0], f"{path}[{i}]", errors)
        return
    types = schema if isinstance(schema, tuple) else (schema,)
    if bool in types:
        ok = isinstance(value, bool)
    else:
        ok = isinstance(value, types) and not (isinstance(value, bool) and bool not in types and (int in types or float in types))
    if not ok:
        errors.append(f"{path}: expected {_typename(schema)}, got {_typename(type(value))}")


DEFAULTS: dict[str, Any] = {
    "output_dir": "outputs/{name}",
    "datagen": {
        "output_dir": "outputs/{name}/data",
        "teacher": {"enabled": False, "api_key_env": "MLF_TEACHER_API_KEY", "temperature": 0.7, "max_tokens": 1024},
        "verify": {"json_skills": [], "schemas": {}, "grounding": {"enabled": True, "skills": [], "fields": []},
                   "dedupe": True, "heldout_split": "test"},
    },
    "sft": {
        "backend": "trl",
        "method": "lora",
        "max_seq_len": 3072,
        "chat_template_kwargs": {"enable_thinking": False},
        "loss_mask": "assistant_spans",
        "lora": {"r": 32, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"},
        # Defaults sized for a 16 GB GPU (RTX 5070 Ti) with a ~2B model in bf16 LoRA.
        "train": {"epochs": 2, "lr": 2.0e-4, "lr_scheduler": "cosine", "warmup_ratio": 0.03, "weight_decay": 0.0,
                  "per_device_batch": 2, "grad_accum": 16, "bf16": True, "gradient_checkpointing": True,
                  "eval_steps": 200, "logging_steps": 10, "seed": 3407, "optim": "adamw_torch_fused"},
        "checkpoint": {"save_steps": 200, "save_total_limit": 3},
        "gaming_guard": {"enabled": False, "command": [], "processes": list(DEFAULT_GUARD_PROCESSES),
                         "check_every_steps": 25, "timeout_s": 30, "busy_exit_code": EXIT_GUARD_BUSY},
        "schedule": {"timezone": "Asia/Bangkok", "local_time": "04:00", "label": "ICT"},
    },
    "align": {"method": "none", "beta": 0.04, "num_generations": 8, "lr": 1.0e-5},
    "eval": {
        "few_shot": {"k": 3},
        "server": {"binary": "llama-server", "host": "127.0.0.1", "port": 8089, "ctx": 8192, "extra_args": ["--jinja"]},
        "max_tokens": 1024,
        "limit": 0,
        "grammar_check": True,
    },
    "export": {
        "targets": ["gguf"],
        "quantizations": ["Q4_K_M", "Q8_0"],
        "llama_cpp_revision": "18e1bd7e513971330432b4d0f5b217cf5237dbc1",
        "imatrix": {"enabled": True, "chunks": 200, "ctx": 2048},
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate(raw: dict) -> None:
    if not isinstance(raw, dict):
        raise ConfigError("recipe must be a YAML mapping")
    errors: list[str] = []
    _check(raw, SCHEMA, "", errors)
    name = raw.get("name")
    if isinstance(name, str) and (not NAME_RE.fullmatch(name) or name in {".", ".."}):
        errors.append("name: must match ^[A-Za-z0-9._-]+$ and must not be '.' or '..'")
    bm = raw.get("base_model") or {}
    if bm.get("trust_remote_code") is True:
        errors.append("base_model.trust_remote_code: must be false")
    for field in ("revision", "fallback_revision"):
        val = bm.get(field)
        if val is not None and (not isinstance(val, str) or not REVISION_RE.fullmatch(val)):
            errors.append(f"base_model.{field}: must be a full 40-character commit SHA")
    sft = raw.get("sft") or {}
    if sft.get("backend", "trl") not in ("trl", "unsloth"):
        errors.append("sft.backend: must be 'trl' or 'unsloth'")
    if sft.get("method", "lora") not in ("lora", "qlora"):
        errors.append("sft.method: must be 'lora' or 'qlora'")
    if sft.get("loss_mask", "assistant_spans") not in ("assistant_spans", "completion_only"):
        errors.append("sft.loss_mask: must be 'assistant_spans' or 'completion_only'")
    ck = (sft.get("checkpoint") or {}).get("save_steps", 1)
    if isinstance(ck, int) and ck < 1:
        errors.append("sft.checkpoint.save_steps: must be >= 1")
    gg = sft.get("gaming_guard") or {}
    if gg.get("enabled") and not gg.get("command"):
        errors.append("sft.gaming_guard.command: required when the guard is enabled")
    method = (raw.get("align") or {}).get("method", "none")
    if method not in ("none", "grpo", "dpo"):
        errors.append("align.method: must be 'none', 'grpo' or 'dpo'")
    export = raw.get("export") or {}
    for t in export.get("targets", []) or []:
        if t not in ("gguf", "mlx", "litert"):
            errors.append(f"export.targets: unknown target {t!r} (gguf | mlx | litert)")
    for q in export.get("quantizations", []) or []:
        if q not in ALLOWED_QUANTIZATIONS:
            errors.append(f"export.quantizations: {q!r} is not in the allowlist {list(ALLOWED_QUANTIZATIONS)}")
    llama_rev = export.get("llama_cpp_revision")
    if llama_rev is not None and (not isinstance(llama_rev, str) or not REVISION_RE.fullmatch(llama_rev)):
        errors.append("export.llama_cpp_revision: must be a full 40-character commit SHA")
    ev = raw.get("eval") or {}
    server = ev.get("server") or {}
    host = server.get("host")
    if host is not None and host not in LOOPBACK_HOSTS:
        errors.append("eval.server.host: must be a loopback address (127.0.0.1, localhost, or ::1)")
    for arg in server.get("extra_args") or []:
        if arg == "--host" or (isinstance(arg, str) and arg.startswith("--host=")):
            errors.append("eval.server.extra_args: --host is not allowed")
    if errors:
        raise ConfigError("invalid recipe:\n  " + "\n  ".join(errors))


@dataclass
class Recipe:
    path: Path
    dir: Path
    raw: dict
    data: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.data["name"]

    def resolve(self, p: str | None) -> Path | None:
        """Resolve a recipe-relative path (absolute paths are kept)."""
        if p is None:
            return None
        q = Path(p)
        return q if q.is_absolute() else (self.dir / q).resolve()

    def output_dir(self) -> Path:
        return self.resolve(self.data["output_dir"].replace("{name}", self.name))  # type: ignore[return-value]

    def section(self, name: str) -> dict:
        return self.data.get(name) or {}


def load_recipe(path: str | Path) -> Recipe:
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"recipe not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    validate(raw)
    data = _merge(DEFAULTS, raw)
    data["output_dir"] = data["output_dir"].replace("{name}", data["name"])
    data["datagen"]["output_dir"] = data["datagen"]["output_dir"].replace("{name}", data["name"])
    data.setdefault("base_model", {})["trust_remote_code"] = False
    return Recipe(path=path, dir=path.parent, raw=raw, data=data)
