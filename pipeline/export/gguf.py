"""GGUF export through llama.cpp: merged HF -> GGUF bf16 -> (imatrix) -> Q4_K_M / Q8_0.

Requires a llama.cpp checkout (LLAMA_CPP or export.llama_cpp_dir) with convert_hf_to_gguf.py and
built llama-quantize / llama-imatrix. Commands are built here and executed by run_export; --dry-run
prints them without running anything.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class LlamaCppError(RuntimeError):
    pass


def llama_cpp_dir(cfg: dict) -> Path:
    d = os.environ.get("LLAMA_CPP") or cfg.get("llama_cpp_dir") or "~/llama.cpp"
    return Path(os.path.expanduser(d))


def pinned_llama_cpp_revision(cfg: dict) -> str:
    rev = str(cfg.get("llama_cpp_revision") or "").strip().lower()
    if not REVISION_RE.fullmatch(rev):
        raise LlamaCppError("export.llama_cpp_revision: required full 40-character commit SHA")
    return rev


def verify_llama_cpp_checkout(cfg: dict) -> Path:
    """Refuse to convert or quantize unless the checkout HEAD matches the pinned SHA."""
    expected = pinned_llama_cpp_revision(cfg)
    lcpp = llama_cpp_dir(cfg)
    if not lcpp.is_dir():
        raise LlamaCppError(f"llama.cpp checkout not found: {lcpp}")
    try:
        got = subprocess.check_output(["git", "-C", str(lcpp), "rev-parse", "HEAD"],
                                      text=True, stderr=subprocess.STDOUT).strip().lower()
    except (OSError, subprocess.CalledProcessError) as e:
        raise LlamaCppError(f"cannot read llama.cpp revision in {lcpp}: {e}") from e
    if got != expected:
        raise LlamaCppError(f"llama.cpp checkout {lcpp} is at {got}, expected pinned {expected}")
    try:
        dirty = subprocess.check_output(["git", "-C", str(lcpp), "status", "--porcelain"],
                                        text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as e:
        raise LlamaCppError(f"cannot read llama.cpp working tree status in {lcpp}: {e}") from e
    if dirty.strip():
        raise LlamaCppError(f"llama.cpp checkout {lcpp} has a dirty working tree")
    return lcpp


def plan_commands(merged: Path, out_dir: Path, name: str, cfg: dict, calib: Path | None) -> list[list[str]]:
    lcpp = llama_cpp_dir(cfg)
    binf = lcpp / "build" / "bin"
    bf16 = out_dir / f"{name}-bf16.gguf"
    cmds = [[sys.executable, str(lcpp / "convert_hf_to_gguf.py"), str(merged), "--outtype", "bf16", "--outfile", str(bf16)]]
    im = cfg.get("imatrix") or {}
    imatrix = out_dir / "imatrix.dat"
    use_im = bool(im.get("enabled")) and calib is not None
    if use_im:
        cmds.append([str(binf / "llama-imatrix"), "-m", str(bf16), "-f", str(calib), "-o", str(imatrix),
                     "-c", str(im.get("ctx", 2048)), "--chunks", str(im.get("chunks", 200))])
    for q in cfg.get("quantizations") or ["Q4_K_M"]:
        cmd = [str(binf / "llama-quantize")]
        if use_im and q.upper().startswith("Q4"):
            cmd += ["--imatrix", str(imatrix)]
        cmds.append([*cmd, str(bf16), str(out_dir / f"{name}-{q}.gguf"), q])
    return cmds


def fmt(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def run(cmds: list[list[str]], cfg: dict | None = None) -> None:
    if cfg is not None:
        verify_llama_cpp_checkout(cfg)
    for c in cmds:
        print("+", fmt(c), flush=True)
        subprocess.run(c, check=True)
