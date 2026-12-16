"""`mlf export`: merge the adapter, then produce each configured target."""
from __future__ import annotations

from pathlib import Path

from ..config import Recipe
from . import gguf as gguf_mod
from . import manifest as manifest_mod
from .stubs import LiteRTExporter, MLXExporter


def merge_adapter(base_model: str, adapter: Path, merged: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(merged)


def write_calibration(recipe: Recipe, calib: Path) -> Path | None:
    """Render held-out-from-training validation conversations as imatrix calibration text."""
    ex = recipe.section("export")
    src = recipe.resolve((ex.get("imatrix") or {}).get("calibration_file"))
    tpl = recipe.resolve(ex.get("chat_template"))
    if not src or not src.exists() or not tpl or not tpl.exists():
        return None
    import json
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    t = env.from_string(tpl.read_text(encoding="utf-8"))
    calib.parent.mkdir(parents=True, exist_ok=True)
    with calib.open("w", encoding="utf-8") as f, src.open(encoding="utf-8") as s:
        for line in s:
            if line.strip():
                row = json.loads(line)
                f.write(t.render(messages=row["messages"], tools=row.get("tools"), add_generation_prompt=False,
                                 bos_token="", eos_token="<|im_end|>", enable_thinking=False) + "\n")
    return calib


def run_export(recipe: Recipe, dry_run: bool = False, skip_merge: bool = False) -> int:
    ex = recipe.section("export")
    out_root = recipe.output_dir()
    adapter = out_root / "align" / "adapter"
    if not adapter.exists():
        adapter = out_root / "sft" / "adapter"
    merged = out_root / "merged"
    out_dir = recipe.resolve(ex["out_dir"]) if ex.get("out_dir") else out_root / "gguf"
    assert out_dir is not None
    name = recipe.name
    rc = 0
    for target in ex.get("targets") or ["gguf"]:
        if target == "gguf":
            calib = None
            im = ex.get("imatrix") or {}
            if im.get("enabled"):
                src = recipe.resolve(im.get("calibration_file"))
                if dry_run:
                    calib = out_dir / "calib.txt" if src and src.exists() else None
                    if calib is None:
                        print(f"[gguf] note: imatrix calibration file {src} not found yet; "
                              "the imatrix step is planned once mlf datagen has run")
                else:
                    calib = write_calibration(recipe, out_dir / "calib.txt")
            cmds = gguf_mod.plan_commands(merged, out_dir, name, ex, calib)
            print(f"[gguf] adapter: {adapter}")
            if dry_run:
                print(f"[gguf] merge {adapter} -> {merged}")
                for c in cmds:
                    print("  " + gguf_mod.fmt(c))
                if (ex.get("manifest") or {}).get("enabled", True):
                    manifest_mod.write_manifests(recipe, out_dir, dry_run=True)
                continue
            if not skip_merge:
                merge_adapter(recipe.data["base_model"]["id"], adapter, merged)
            out_dir.mkdir(parents=True, exist_ok=True)
            gguf_mod.run(cmds)
            if (ex.get("manifest") or {}).get("enabled", True):
                manifest_mod.write_manifests(recipe, out_dir)
        elif target == "mlx":
            if dry_run:
                print("[mlx] stub: planned for R5")
            else:
                MLXExporter().export(merged, out_root / "mlx")
        elif target == "litert":
            if dry_run:
                print("[litert] stub: planned for R5")
            else:
                LiteRTExporter().export(merged, out_root / "litert")
    return rc
