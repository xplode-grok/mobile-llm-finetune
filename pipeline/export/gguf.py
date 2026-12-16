"""GGUF export through llama.cpp: merged HF -> GGUF bf16 -> (imatrix) -> Q4_K_M / Q8_0.

Requires a llama.cpp checkout (LLAMA_CPP or export.llama_cpp_dir) with convert_hf_to_gguf.py and
built llama-quantize / llama-imatrix. Commands are built here and executed by run_export; --dry-run
prints them without running anything.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


def llama_cpp_dir(cfg: dict) -> Path:
    d = os.environ.get("LLAMA_CPP") or cfg.get("llama_cpp_dir") or "~/llama.cpp"
    return Path(os.path.expanduser(d))


def plan_commands(merged: Path, out_dir: Path, name: str, cfg: dict, calib: Path | None) -> list[list[str]]:
    lcpp = llama_cpp_dir(cfg)
    binf = lcpp / "build" / "bin"
    stem = cfg.get("artifact_stem") or name
    bf16 = out_dir / f"{stem}-bf16.gguf"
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
        cmds.append([*cmd, str(bf16), str(out_dir / f"{stem}-{q}.gguf"), q])
    return cmds


def fmt(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def run(cmds: list[list[str]]) -> None:
    for c in cmds:
        print("+", fmt(c), flush=True)
        subprocess.run(c, check=True)
