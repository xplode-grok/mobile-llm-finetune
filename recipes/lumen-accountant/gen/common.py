"""Helpers shared by skill generators."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"
SCHEMA = ROOT / "schema"


def jdump(obj) -> str:
    """Compact JSON, UTF-8 kept (Thai stays readable and tokenizes shorter)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def prompt(name: str, **kw) -> str:
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()
    for k, v in kw.items():
        text = text.replace("{" + k + "}", v if isinstance(v, str) else jdump(v))
    return text


_TOOLS = None


def tools(names: list[str] | None = None) -> list[dict]:
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = json.loads((SCHEMA / "tools.json").read_text(encoding="utf-8"))
    if names is None:
        return _TOOLS
    by = {t["function"]["name"]: t for t in _TOOLS}
    return [by[n] for n in names]


def ledger_schema_compact() -> str:
    return (SCHEMA / "ledger_compact.txt").read_text(encoding="utf-8").strip()


def call(name: str, **args) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": args}}


def a_calls(*calls: dict, content: str = "") -> dict:
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def tool_msg(name: str, payload) -> dict:
    return {"role": "tool", "name": name, "content": payload if isinstance(payload, str) else jdump(payload)}


def example(skill: str, messages: list[dict], tools_list: list[dict] | None = None, **meta) -> dict:
    ex = {"skill": skill, "messages": messages}
    if tools_list:
        ex["tools"] = tools_list
    if meta:
        ex["meta"] = meta
    return ex
