"""Parse raw model output into OpenAI-style tool calls. Used by the eval and mirrors the app-side parser.

Supports both formats the candidate base models emit:
  Qwen3.5 (XML):   <tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>
  Qwen3 / Hermes:  <tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>
"""
from __future__ import annotations

import json
import re

THINK = re.compile(r"<think>.*?</think>\s*", re.S)
BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
FUNC = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _coerce(v: str, typ: str | None):
    """XML parameters are untyped text; use the tool schema type like llama.cpp's parser does."""
    v = v.strip()
    if typ == "string":
        return v
    if typ == "boolean" and v in ("True", "False"):  # Qwen3.5's template renders Python bools via |string
        return v == "True"
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v


def _param_types(tools: list[dict] | None) -> dict[str, dict[str, str]]:
    return {t["function"]["name"]: {k: p.get("type") for k, p in t["function"]["parameters"].get("properties", {}).items()}
            for t in tools or []}


def parse(text: str, tools: list[dict] | None = None) -> tuple[str, list[dict], list[str]]:
    """Return (content, tool_calls, errors). content excludes tool-call blocks and think blocks."""
    types = _param_types(tools)
    text = THINK.sub("", text or "")
    calls, errors = [], []
    for block in BLOCK.findall(text):
        block = block.strip()
        f = FUNC.search(block)
        if f:
            pt = types.get(f.group(1), {})
            args = {k: _coerce(v, pt.get(k)) for k, v in PARAM.findall(f.group(2))}
            calls.append({"type": "function", "function": {"name": f.group(1), "arguments": args}})
            continue
        try:
            obj = json.loads(block)
            calls.append({"type": "function", "function": {"name": obj["name"], "arguments": obj.get("arguments", {})}})
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            errors.append(f"unparseable tool_call: {e}")
    content = BLOCK.sub("", text).strip()
    return content, calls, errors


def normalize_message(msg: dict, tools: list[dict] | None = None) -> dict:
    """Accept an OpenAI message (arguments may be a JSON string) or {'raw': text}; return {'content','tool_calls','errors'}."""
    if "raw" in msg:
        content, calls, errors = parse(msg["raw"], tools)
        return {"content": content, "tool_calls": calls, "errors": errors}
    calls, errors = [], []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", tc)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as e:
                errors.append(f"arguments not JSON: {e}")
                args = None
        calls.append({"type": "function", "function": {"name": fn.get("name"), "arguments": args}})
    content = THINK.sub("", msg.get("content") or "").strip()
    return {"content": content, "tool_calls": calls, "errors": errors}
