"""CLI: python -m gen.generate --config gen/config.sample.json --out data/sample"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .skill_categorize import CategorizeGen
from .skill_nudge import NudgeGen
from .skill_onboarding import OnboardingGen
from .skill_parse import ParseGen
from .skill_tax import TaxGen
from .skill_tools import ToolsGen

GENS = {"parse": ParseGen, "categorize": CategorizeGen, "tools": ToolsGen, "nudge": NudgeGen, "tax": TaxGen, "onboarding": OnboardingGen}
SPLIT_SALT = {"train": 0, "valid": 1, "test": 2}


def fingerprint(ex: dict) -> str:
    body = json.dumps([[m.get("content"), m.get("tool_calls")] for m in ex["messages"]], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(body.encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.sample.json")))
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--seed", type=int, help="override config seed")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    seed = args.seed if args.seed is not None else cfg["seed"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    stats: dict = {}
    for split in ("train", "valid", "test"):            # train first so eval dedupes against it
        rows = []
        for skill, n in cfg["counts"][split].items():
            rng = random.Random(f"{seed}:{split}:{skill}")
            gen = GENS[skill](rng, cfg.get(skill, {}), split)
            made, tries = 0, 0
            while made < n and tries < n * 20:
                tries += 1
                ex = gen.make()
                fp = fingerprint(ex)
                if fp in seen:
                    continue
                seen.add(fp)
                ex["id"] = f"{split}-{skill}-{made:05d}"
                rows.append(ex)
                made += 1
        random.Random(f"{seed}:{split}:shuffle").shuffle(rows)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for ex in rows:
                f.write(json.dumps({"id": ex["id"], **{k: v for k, v in ex.items() if k != "id"}}, ensure_ascii=False) + "\n")
        # mlx-lm reads {"messages","tools"} and with --mask-prompt trains only the LAST assistant turn,
        # so multi-turn trajectories are expanded into one row per assistant turn.
        mlx = out / "mlx"
        mlx.mkdir(exist_ok=True)
        with (mlx / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for ex in rows:
                for k, m in enumerate(ex["messages"]):
                    if m["role"] == "assistant":
                        row = {"messages": ex["messages"][:k + 1], **({"tools": ex["tools"]} if "tools" in ex else {})}
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[split] = dict(Counter(ex["skill"] for ex in rows))
    (out / "stats.json").write_text(json.dumps({"seed": seed, "config": Path(args.config).name, "counts": stats}, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
