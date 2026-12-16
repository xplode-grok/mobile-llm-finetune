"""Lumen recipe adapter: connects the Lumen kit to the generic pipeline interfaces.

Plugins referenced from recipe.yaml:
  adapter.py:generate         -> pipeline datagen generator
  adapter.py:verify_row       -> pipeline datagen recipe verifier
  adapter.py:score            -> pipeline eval scorer
Run kit modules directly from this directory (e.g. `python -m gen.generate ...`).
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def generate(config_path: Path | None, recipe_dir: Path) -> dict[str, list[dict]]:
    """Run the seeded synthetic generator in memory and return {split: rows}.

    Mirrors gen.generate.main(): train is generated first so later splits dedupe against it,
    and two held-out banks appear only in test.
    """
    import hashlib
    from gen.generate import GENS, fingerprint  # noqa: F401  (kit generator)
    cfg = json.loads(Path(config_path or HERE / "gen/config.sample.json").read_text())
    seed = cfg["seed"]
    seen: set[str] = set()
    splits: dict[str, list[dict]] = {}
    for split in ("train", "valid", "test"):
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
        splits[split] = [{"id": ex["id"], **{k: v for k, v in ex.items() if k != "id"}} for ex in rows]
    return splits


def verify_row(row: dict, split: str) -> list[str]:
    """Lumen-specific checks on top of the generic verifiers.

    - tools listed on the row must exist in schema/tools.json
    - every tool call must name a listed tool and pass the kit's argument validation
    - held-out banks may only appear in the test split
    """
    from eval.eval import validate_args
    from gen.common import tools as all_tools
    known = {t["function"]["name"]: t["function"]["parameters"] for t in all_tools()}
    errs: list[str] = []
    listed = {t["function"]["name"] for t in row.get("tools") or []}
    for name in listed - set(known):
        errs.append(f"unknown tool in tools list: {name}")
    for m in row.get("messages", []):
        for c in m.get("tool_calls") or []:
            fn = c.get("function", {})
            name = fn.get("name")
            if name not in known:
                errs.append(f"unknown tool call: {name}")
                continue
            if listed and name not in listed:
                errs.append(f"tool call {name} not offered in tools list")
            for e in validate_args(fn.get("arguments", {}), known[name]):
                errs.append(f"tool args {name}: {e}")
    if split != "test" and (row.get("meta") or {}).get("holdout_bank"):
        errs.append("held-out bank outside test split")
    return errs


def score(cases: list[dict], preds: dict | None, baseline: str | None, recipe_dir: Path) -> dict:
    """Score with the kit's per-skill metrics (eval/eval.py).

    preds: {(id, turn): {"content", "tool_calls", ...}} or None when baseline is 'gold' / 'corrupt'.
    """
    import copy
    from collections import defaultdict
    from eval import eval as kit
    from eval.toolcall import normalize_message

    metrics: dict = defaultdict(lambda: defaultdict(list))
    rng = random.Random(0)
    missing = 0
    tool_ok: dict = defaultdict(list)
    for case in cases:
        if baseline == "gold":
            pred = normalize_message(case["gold"])
        elif baseline == "corrupt":
            pred = kit.corrupt(case, rng)
        else:
            row = (preds or {}).get((case["id"], case["turn"]))
            if row is None:
                missing += 1
                row = {"content": "", "tool_calls": []}
            pred = normalize_message(copy.deepcopy(row), case.get("tools"))
        kit.score(case, pred, metrics[case["skill"]])
        if case["gold"].get("tool_calls"):
            gold = sorted(c["function"]["name"] for c in case["gold"]["tool_calls"])
            got = sorted(c["function"]["name"] for c in pred["tool_calls"])
            tool_ok[case["skill"]].append(float(gold == got and not pred.get("errors")))
    summary = kit.summarize(metrics)
    for sk, v in tool_ok.items():
        summary.setdefault(sk, {})["tool_call_accuracy"] = {"mean": round(sum(v) / len(v), 4), "n": len(v)}
    fields = [x["mean"] for sk in summary.values() for k, x in sk.items() if k.startswith("field:")]
    headline = {
        "json_validity": _avg([summary.get(s, {}).get("json_valid", {}).get("mean") for s in ("parse", "categorize")]),
        "field_accuracy": round(sum(fields) / len(fields), 4) if fields else None,
        "tool_call_accuracy": _avg([summary.get(s, {}).get("tool_call_accuracy", {}).get("mean")
                                    for s in ("tools", "tax", "onboarding")]),
    }
    return {"missing_predictions": missing, "headline": headline, "metrics": summary,
            "by_skill_counts": dict(Counter(c["skill"] for c in cases))}


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None
