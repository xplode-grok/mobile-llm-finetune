"""`mlf datagen`: build, verify and split a recipe's training data."""
from __future__ import annotations

from pathlib import Path

from ..config import Recipe
from ..io import write_json, write_jsonl
from ..plugins import load_plugin
from .verify import verify_splits


def run_datagen(recipe: Recipe, generator_config: str | None = None, out_dir: str | None = None,
                skip_verify: bool = False) -> dict:
    dg = recipe.section("datagen")
    if not dg.get("generator"):
        raise ValueError("recipe has no datagen.generator plugin")
    gen = load_plugin(dg["generator"], recipe.dir)
    gcfg_path = generator_config or dg.get("generator_config")
    gcfg = recipe.resolve(gcfg_path) if gcfg_path else None
    splits = gen(gcfg, recipe.dir)
    if not isinstance(splits, dict):
        raise TypeError("generator plugin must return {split: [rows]}")

    teacher = dg.get("teacher") or {}
    if teacher.get("enabled"):
        raise NotImplementedError(
            "teacher augmentation is configured per recipe and not wired in R0; "
            "see pipeline/datagen/teacher.py for the client interface (planned for R1)")

    report: dict = {"recipe": recipe.name, "generator_config": str(gcfg) if gcfg else None}
    if skip_verify:
        kept = splits
        report["verify"] = "skipped"
    else:
        v = dg.get("verify") or {}
        rv = load_plugin(v["recipe_verifier"], recipe.dir) if v.get("recipe_verifier") else None
        kept, vreport = verify_splits(splits, v, recipe.dir, rv)
        report["verify"] = vreport

    out = Path(out_dir).resolve() if out_dir else recipe.resolve(dg["output_dir"])
    assert out is not None
    for split, rows in kept.items():
        write_jsonl(out / f"{split}.jsonl", rows)
    report["output_dir"] = str(out)
    write_json(out / "datagen_report.json", report)
    return report
