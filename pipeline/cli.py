"""`mlf` command line.

  mlf datagen --recipe recipes/lumen-accountant/recipe.yaml
  mlf train   --recipe recipes/lumen-accountant/recipe.yaml [--resume [CHECKPOINT]] [--dry-run]
  mlf align   --recipe recipes/lumen-accountant/recipe.yaml [--method grpo|dpo]
  mlf eval    --recipe recipes/lumen-accountant/recipe.yaml [--artifact MODEL.gguf] [--pred P] [--base-pred P]
  mlf export  --recipe recipes/lumen-accountant/recipe.yaml [--dry-run]
  mlf guard-check --recipe recipes/lumen-accountant/recipe.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import __version__
from .config import ConfigError, load_recipe

STAGES = ("datagen", "train", "align", "eval", "export", "guard-check")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mlf", description="Fine-tuning pipeline for on-device mobile LLMs.")
    ap.add_argument("--version", action="version", version=f"mlf {__version__}")
    sub = ap.add_subparsers(dest="stage", required=True, metavar="{" + ",".join(STAGES) + "}")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--recipe", required=True, help="path to a recipe YAML (e.g. recipes/lumen-accountant/recipe.yaml)")

    p = sub.add_parser("datagen", help="generate, verify and split training data")
    common(p)
    p.add_argument("--generator-config", help="override datagen.generator_config")
    p.add_argument("--out", help="override datagen.output_dir")
    p.add_argument("--skip-verify", action="store_true", help="write generator output without running verifiers")

    p = sub.add_parser("train", help="LoRA/QLoRA SFT")
    common(p)
    p.add_argument("--resume", nargs="?", const="latest", default=None, metavar="CHECKPOINT",
                   help="resume from a checkpoint directory, or from the latest checkpoint in the run dir")
    p.add_argument("--dry-run", action="store_true", help="print the resolved training plan and exit")

    p = sub.add_parser("align", help="GRPO (code-verifier rewards) or DPO alignment")
    common(p)
    p.add_argument("--method", choices=["grpo", "dpo"], help="override align.method")
    p.add_argument("--resume", nargs="?", const="latest", default=None, metavar="CHECKPOINT")

    p = sub.add_parser("eval", help="evaluate the quantized exported artifact vs the few-shot base model")
    common(p)
    p.add_argument("--artifact", help="quantized GGUF to evaluate (default eval.artifact)")
    p.add_argument("--pred", help="score this predictions file for the tuned model instead of running a server")
    p.add_argument("--base-pred", help="score this predictions file for the few-shot base model")
    p.add_argument("--baseline", choices=["gold", "corrupt"], help="scorer sanity check without a model")
    p.add_argument("--limit", type=int, help="evaluate only the first N examples")
    p.add_argument("--out", help="report directory (default <output_dir>/eval)")

    p = sub.add_parser("export", help="merge LoRA, convert and quantize (GGUF Q4_K_M)")
    common(p)
    p.add_argument("--dry-run", action="store_true", help="print the export commands and exit")
    p.add_argument("--skip-merge", action="store_true", help="reuse an existing merged/ directory")

    p = sub.add_parser("guard-check", help="run the gaming guard once; exits with the busy code if the host is busy")
    common(p)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        recipe = load_recipe(args.recipe)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.stage == "datagen":
        import json
        from .datagen.run import run_datagen
        report = run_datagen(recipe, args.generator_config, args.out, args.skip_verify)
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return 0
    if args.stage == "train":
        from .sft.train import run_train
        return run_train(recipe, resume=args.resume, dry_run=args.dry_run)
    if args.stage == "align":
        method = args.method or recipe.section("align").get("method", "none")
        if method == "none":
            print("align.method is 'none' for this recipe; pass --method grpo|dpo", file=sys.stderr)
            return 2
        print(f"{method}: alignment trainers are planned for R2 (interfaces in pipeline/align/)", file=sys.stderr)
        return 3
    if args.stage == "eval":
        from .eval.run import run_eval
        return run_eval(recipe, pred=args.pred, base_pred=args.base_pred, baseline=args.baseline,
                        artifact=args.artifact, limit=args.limit, out=args.out)
    if args.stage == "export":
        from .export.run import run_export
        return run_export(recipe, dry_run=args.dry_run, skip_merge=args.skip_merge)
    if args.stage == "guard-check":
        from .sft.guard import GamingGuard
        gcfg = recipe.section("sft").get("gaming_guard") or {}
        guard = GamingGuard.from_config({**gcfg, "enabled": True if gcfg.get("command") else gcfg.get("enabled", False)},
                                                          [recipe.dir, Path(__file__).resolve().parents[1]])
        res = guard.check()
        print(f"guard: {'busy' if res.busy else 'free'} (rc={res.returncode}) {res.detail}".rstrip())
        return int(gcfg.get("busy_exit_code", 75)) if res.busy else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
