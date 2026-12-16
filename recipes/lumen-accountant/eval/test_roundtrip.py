"""Round-trip check: render every example with each chat template, cut out assistant turns, parse them back
with eval/toolcall.py, and compare to the source messages. Needs jinja2.

  python -m eval.test_roundtrip data/sample/train.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from chat_template.render import render
from .toolcall import parse

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = {"qwen3_5": ROOT / "chat_template/qwen3_5.jinja", "qwen3": ROOT / "chat_template/qwen3.jinja"}
ASSIST = re.compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.S)


def main(path: str) -> int:
    bad = total = 0
    for name, tp in TEMPLATES.items():
        tpl = tp.read_text()
        for line in open(path, encoding="utf-8"):
            ex = json.loads(line)
            text = render(tpl, ex["messages"], ex.get("tools"), enable_thinking=False)
            segs = ASSIST.findall(text)
            gold = [m for m in ex["messages"] if m["role"] == "assistant"]
            total += 1
            ok = len(segs) == len(gold)
            for seg, g in zip(segs, gold):
                content, calls, errs = parse(seg, ex.get("tools"))
                want = [{"type": "function", "function": c["function"]} for c in g.get("tool_calls") or []]
                ok &= not errs and calls == want and content == (g.get("content") or "").strip()
            if not ok:
                bad += 1
                if bad <= 3:
                    print(f"[{name}] mismatch in {ex['id']}")
    print(f"round-trip: {total - bad}/{total} ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data/sample/train.jsonl")))
