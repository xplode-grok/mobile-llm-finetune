"""Check train_sft.encode(): the supervised tokens must decode to exactly the assistant targets.

Uses the real tokenizer.json + our jinja renderer, so it runs without torch/transformers:
  python -m train.test_masking --tokenizer /path/to/Qwen3.5-2B/tokenizer.json --data data/sample/train.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from chat_template.render import render
from train.train_sft import encode

ROOT = Path(__file__).resolve().parent.parent


class Tok:
    """Minimal stand-in for a HF fast tokenizer (apply_chat_template + offsets)."""

    def __init__(self, tok_path: str, template: str):
        self.t = Tokenizer.from_file(tok_path)
        self.tpl = Path(template).read_text()

    def apply_chat_template(self, messages, tools=None, tokenize=False, **kw):
        return render(self.tpl, messages, tools, **kw)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        e = self.t.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": e.ids, "offset_mapping": e.offsets}

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template", default=str(ROOT / "chat_template/qwen3_5.jinja"))
    ap.add_argument("--data", default=str(ROOT / "data/sample/train.jsonl"))
    args = ap.parse_args()
    tok = Tok(args.tokenizer, args.template)
    n = bad = sup_total = all_total = 0
    for line in open(args.data, encoding="utf-8"):
        ex = json.loads(line)
        e = encode(ex, tok, 10**9)
        sup = tok.decode([i for i, l in zip(e["input_ids"], e["labels"]) if l != -100])
        n += 1
        sup_total += sum(l != -100 for l in e["labels"])
        all_total += len(e["labels"])
        # every assistant turn must end in <|im_end|> and no system/user/tool text may leak into the targets
        turns = [m for m in ex["messages"] if m["role"] == "assistant"]
        leaks = any(tag in sup for tag in ("<|im_start|>", "<tool_response>", "</think>"))
        if sup.count("<|im_end|>") != len(turns) or leaks:
            bad += 1
            if bad <= 2:
                print("BAD", ex["id"], repr(sup[:300]))
        for m in turns:
            if m.get("content") and m["content"].strip() not in sup:
                bad += 1
                print("MISSING content", ex["id"])
                break
    print(f"masking ok on {n - bad}/{n} examples; supervised tokens {sup_total}/{all_total} ({sup_total / all_total:.1%})")


if __name__ == "__main__":
    main()
