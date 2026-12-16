"""Render dataset examples with a base model's chat template (no transformers needed).

  python chat_template/render.py --template chat_template/qwen3_5.jinja --data data/sample/train.jsonl --skill tools

Mirrors transformers' apply_chat_template environment (tojson, raise_exception, trim_blocks/lstrip_blocks).
The training script uses the tokenizer's own template; this is for inspection and for the app-side prompt builder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment


def env() -> jinja2.Environment:
    e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    e.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    e.globals["raise_exception"] = raise_exception
    return e


def render(template: str, messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool = False, **kw) -> str:
    return env().from_string(template).render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                              bos_token="", eos_token="<|im_end|>", **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(Path(__file__).with_name("qwen3_5.jinja")))
    ap.add_argument("--data", default="data/sample/train.jsonl")
    ap.add_argument("--skill")
    ap.add_argument("-n", type=int, default=1)
    args = ap.parse_args()
    tpl = Path(args.template).read_text()
    shown = 0
    for line in open(args.data, encoding="utf-8"):
        ex = json.loads(line)
        if args.skill and ex["skill"] != args.skill:
            continue
        print(render(tpl, ex["messages"], ex.get("tools"), enable_thinking=False))
        print("=" * 80)
        shown += 1
        if shown >= args.n:
            break


if __name__ == "__main__":
    main()
