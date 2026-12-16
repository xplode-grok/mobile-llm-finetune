"""Generic, model-agnostic metrics: JSON validity, grammar checks, tokens-to-answer, aggregation.

Task-specific scoring (field accuracy, tool-call accuracy) comes from the recipe's scorer plugin.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

FENCE = re.compile(r"^\s*```")
THINK = re.compile(r"<think>.*?</think>", re.S)
REPEATED_WORD = re.compile(r"\b(\w+)\s+\1\b", re.I)
SPACE_BEFORE_PUNCT = re.compile(r"\s+[,.;:!?](?=\s|$)")
DOUBLE_SPACE = re.compile(r"\S  +\S")
UNBALANCED = [("(", ")"), ("[", "]"), ("{", "}")]


def is_json(text: str) -> bool:
    s = (text or "").strip()
    if FENCE.match(s):
        s = re.sub(r"^\s*```\w*\s*|\s*```\s*$", "", s)
    try:
        json.loads(s)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def grammar_issues(text: str) -> list[str]:
    """Lightweight rule-based surface checks for free-text answers (not a full grammar checker).

    Flags repeated words, a space before punctuation, runs of spaces, unbalanced brackets, and an
    answer that starts lowercase. A LanguageTool-backed checker can replace this behind the same
    signature later (see docs/METHODS.md, grammar-sensitivity checks).
    """
    t = THINK.sub("", text or "").strip()
    if not t:
        return []
    issues = []
    if REPEATED_WORD.search(t):
        issues.append("repeated_word")
    if SPACE_BEFORE_PUNCT.search(t):
        issues.append("space_before_punct")
    if DOUBLE_SPACE.search(t):
        issues.append("double_space")
    for a, b in UNBALANCED:
        if t.count(a) != t.count(b):
            issues.append("unbalanced_brackets")
            break
    first = next((ch for ch in t if ch.isalpha()), "")
    if first and first.islower() and first.isascii():
        issues.append("starts_lowercase")
    return issues


def approx_tokens(text: str) -> int:
    """Token estimate when the server does not report usage: words + punctuation + CJK/Thai chars/3."""
    t = text or ""
    words = re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9\u0e00-\u0e7f\u3000-\u9fff]", t)
    thai = len(re.findall(r"[\u0e00-\u0e7f]", t))
    cjk = len(re.findall(r"[\u3000-\u9fff]", t))
    return len(words) + (thai + 2) // 3 + cjk


def mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def generic_metrics(cases: list[dict], preds: dict[tuple, dict], json_skills: list[str], grammar: bool = True) -> dict:
    """Metrics that apply to any recipe. preds keyed by (id, turn)."""
    out: dict = defaultdict(lambda: defaultdict(list))
    for c in cases:
        p = preds.get((c["id"], c["turn"]), {"content": "", "completion_tokens": None})
        content = p.get("content") or ""
        sk = c.get("skill", "all")
        if sk in json_skills and not c.get("gold_has_tool_calls"):
            out[sk]["json_valid"].append(float(is_json(content)))
        if grammar and sk not in json_skills and content and not p.get("tool_calls"):
            out[sk]["grammar_clean"].append(float(not grammar_issues(content)))
        tok = p.get("completion_tokens")
        out[sk]["tokens_to_answer"].append(float(tok if tok is not None else approx_tokens(content)))
    return {sk: {k: {"mean": mean(v), "n": len(v)} for k, v in sorted(m.items())} for sk, m in sorted(out.items())}


def compare(tuned: dict, base: dict) -> dict:
    """Delta table tuned - base for every shared metric."""
    delta: dict = {}
    for sk, ms in tuned.items():
        for k, v in ms.items():
            b = base.get(sk, {}).get(k)
            if v.get("mean") is None or not b or b.get("mean") is None:
                continue
            delta.setdefault(sk, {})[k] = {"tuned": v["mean"], "base": b["mean"], "delta": round(v["mean"] - b["mean"], 4)}
    return delta
