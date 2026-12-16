"""Evaluate predictions against the held-out split.

A *case* is one assistant turn of a test example, with the gold history before it as the prompt
(teacher forcing), so multi-step tool trajectories are scored turn by turn.

  python -m eval.eval --data data/sample/test.jsonl --baseline gold      # sanity: should be ~100%
  python -m eval.eval --data data/sample/test.jsonl --baseline corrupt   # sanity: metrics must drop
  python -m eval.eval --data data/sample/test.jsonl --pred preds.jsonl   # real model (see eval/predict.py)

Prediction rows: {"id": ..., "turn": k, "content": ..., "tool_calls": [...]}  or  {"id", "turn", "raw": "<model text>"}.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from .toolcall import normalize_message

ROOT = Path(__file__).resolve().parent.parent
LEDGER_SQL = (ROOT / "schema" / "ledger.sql").read_text()
NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")
CITE = re.compile(r"\[([A-Z]{2}(?:-[A-Z]{2})?-\d{4}-[A-Z]+-\d+)\]")
REFUSAL = re.compile(r"(won't guess|no rule|doesn't cover|not covered|ไม่มีข้อกำหนด|ไม่ขอเดา)", re.I)


# --------------------------------------------------------------------------- cases

def build_cases(path: Path) -> list[dict]:
    cases = []
    for line in path.open(encoding="utf-8"):
        ex = json.loads(line)
        for k, m in enumerate(ex["messages"]):
            if m["role"] == "assistant":
                cases.append({"id": ex["id"], "turn": k, "skill": ex["skill"], "prompt": ex["messages"][:k],
                              "tools": ex.get("tools"), "gold": m, "meta": ex.get("meta", {})})
    return cases


# --------------------------------------------------------------------------- checks

def nums(text: str) -> set[str]:
    """Money-like numbers (>=3 digits, decimals or percentages), separators stripped; years ignored."""
    out = set()
    for t in NUM.findall(text or ""):
        n = t.replace(",", "")
        digits = re.sub(r"\D", "", n)
        if not ("." in n or n.endswith("%") or len(digits) >= 3):
            continue
        if re.fullmatch(r"(19|20)\d\d|25\d\d", n):  # years (Gregorian or Buddhist Era)
            continue
        out.add(n.rstrip("%").lstrip("-").lstrip("+"))
    return out


def context_text(case: dict) -> str:
    return "\n".join((m.get("content") or "") + json.dumps(m.get("tool_calls") or "", ensure_ascii=False) for m in case["prompt"])


def load_json(s: str):
    try:
        s = s.strip()
        if s.startswith("```"):
            s = re.sub(r"^```\w*\n|\n```$", "", s)
        return json.loads(s), True
    except (json.JSONDecodeError, AttributeError):
        return None, False


def validate_args(args, schema: dict) -> list[str]:
    errs = []
    if not isinstance(args, dict):
        return ["arguments not an object"]
    props = schema.get("properties", {})
    for r in schema.get("required", []):
        if r not in args:
            errs.append(f"missing {r}")
    for k, v in args.items():
        if k not in props:
            errs.append(f"unknown arg {k}")
            continue
        p = props[k]
        t = p.get("type")
        ok = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool), "boolean": isinstance(v, bool),
              "array": isinstance(v, list), "object": isinstance(v, dict), "number": isinstance(v, (int, float))}.get(t, True)
        if not ok:
            errs.append(f"{k}: expected {t}")
        elif "enum" in p and v not in p["enum"]:
            errs.append(f"{k}: not in enum")
        elif t == "array" and "enum" in p.get("items", {}):
            bad = [x for x in v if x not in p["items"]["enum"]]
            if bad:
                errs.append(f"{k}: bad items {bad}")
    return errs


def sql_ok(sql: str) -> str | None:
    s = sql.strip().rstrip(";")
    if not re.match(r"(?is)^\s*(select|with)\b", s) or ";" in s:
        return "not a single SELECT"
    db = sqlite3.connect(":memory:")
    db.executescript(LEDGER_SQL)
    try:
        db.execute("PRAGMA query_only = ON")
        db.execute(s).fetchall()
        return None
    except sqlite3.Error as e:
        return str(e)
    finally:
        db.close()


def check_calls(pred_calls: list[dict], tools: list[dict]) -> tuple[bool, bool | None, list[str]]:
    """(all calls schema-valid, all SQL executes (None if no SQL), errors)."""
    by = {t["function"]["name"]: t["function"]["parameters"] for t in tools or []}
    errs, sql_res = [], None
    for c in pred_calls:
        fn = c["function"]
        if fn["name"] not in by:
            errs.append(f"unknown tool {fn['name']}")
            continue
        errs += validate_args(fn["arguments"], by[fn["name"]])
        if fn["name"] == "query_ledger" and isinstance(fn["arguments"], dict) and isinstance(fn["arguments"].get("sql"), str):
            e = sql_ok(fn["arguments"]["sql"])
            sql_res = (sql_res is not False) and e is None
            if e:
                errs.append(f"sql: {e}")
    return not errs, sql_res, errs


# --------------------------------------------------------------------------- per-skill scoring

def score_parse(case, pred, m):
    gold = json.loads(case["gold"]["content"])
    p, ok = load_json(pred["content"])
    m["json_valid"].append(ok and isinstance(p, dict) and isinstance(p.get("transactions"), list))
    if not m["json_valid"][-1]:
        p = {"transactions": []}
    gt, pt = gold["transactions"], p["transactions"]
    m["txn_count_match"].append(len(gt) == len(pt))
    if not gt:
        m["ignored_correct"].append(not pt and p.get("ignored") == gold.get("ignored"))
        return
    tp = fp = fn = 0
    exact = 0
    for i, g in enumerate(gt):
        q = pt[i] if i < len(pt) and isinstance(pt[i], dict) else {}
        hit = 0
        for k, v in g.items():
            if q.get(k) == v:
                tp += 1; hit += 1
                m[f"field:{k}"].append(True)
            else:
                fn += 1
                m[f"field:{k}"].append(False)
        fp += sum(1 for k in q if k not in g)
        exact += hit == len(g) and len(q) == len(g)
    fp += sum(len(x) for x in pt[len(gt):] if isinstance(x, dict))
    m["field_precision"].append(tp / (tp + fp) if tp + fp else 0.0)
    m["field_recall"].append(tp / (tp + fn) if tp + fn else 0.0)
    m["txn_exact"].append(exact / len(gt))
    if case["meta"].get("holdout_bank"):
        m["holdout_bank_txn_exact"].append(exact / len(gt))


def score_categorize(case, pred, m):
    gold = json.loads(case["gold"]["content"])["items"]
    p, ok = load_json(pred["content"])
    ok = ok and isinstance(p, dict) and isinstance(p.get("items"), list)
    m["json_valid"].append(ok)
    pi = {x.get("i"): x for x in (p["items"] if ok else []) if isinstance(x, dict)}
    for g in gold:
        q = pi.get(g["i"], {})
        m["category_acc"].append(q.get("category") == g["category"])
        m["merchant_acc"].append(q.get("merchant") == g["merchant"])
        m["needs_review_acc"].append(bool(q.get("needs_review")) == bool(g.get("needs_review")))
    if case["meta"].get("has_user_rule"):
        m["user_rule_case_acc"].append(all(pi.get(g["i"], {}).get("category") == g["category"] for g in gold))


def score_tool_turn(case, pred, m):
    gold_calls = case["gold"].get("tool_calls") or []
    pc = pred["tool_calls"]
    m["called_when_expected"].append(bool(pc) == bool(gold_calls))
    if not gold_calls:
        return
    if pred["errors"]:
        m["tool_call_valid"].append(False)
        return
    valid, sql_res, _ = check_calls(pc, case["tools"])
    m["tool_call_valid"].append(valid and bool(pc))
    if sql_res is not None:
        m["sql_executes"].append(sql_res)
    gn = sorted(c["function"]["name"] for c in gold_calls)
    pn = sorted(c["function"]["name"] for c in pc)
    acceptable = case["meta"].get("acceptable_tools") or []
    first_turn = case["turn"] == next(i for i, x in enumerate(case["prompt"] + [case["gold"]]) if x["role"] == "assistant")
    name_ok = gn == pn or (first_turn and acceptable and pn and all(n in acceptable for n in pn) and len(pn) == len(gn))
    m["tool_name_match"].append(bool(name_ok))
    # exact args only where they are deterministic (not SQL text / free-text questions)
    for g in gold_calls:
        f = g["function"]
        if f["name"] in ("query_ledger", "search_rules", "ask_user"):
            continue
        q = next((c["function"] for c in pc if c["function"]["name"] == f["name"]), None)
        m[f"args_exact:{f['name']}"].append(q is not None and q["arguments"] == f["arguments"])


def score_text_turn(case, pred, m, prefix=""):
    ctx = context_text(case)
    pn = nums(pred["content"])
    ctx_n = nums(ctx)
    m[prefix + "numbers_grounded"].append(pn <= ctx_n)
    gn = nums(case["gold"]["content"])
    if gn:
        m[prefix + "gold_number_recall"].append(len(gn & pn) / len(gn))
    m[prefix + "no_tool_call"].append(not pred["tool_calls"])


def score_tax_final(case, pred, m):
    cited = set(CITE.findall(pred["content"]))
    provided = set(case["meta"].get("provided_rule_ids", []))
    relevant = set(case["meta"].get("relevant_rule_ids", []))
    if case["meta"].get("refusal"):
        m["refusal_correct"].append(not cited and bool(REFUSAL.search(pred["content"])))
    else:
        m["citation_present"].append(bool(cited))
        m["relevant_citation_recall"].append(len(cited & relevant) / len(relevant) if relevant else 1.0)
        m["no_false_refusal"].append(not REFUSAL.search(pred["content"]))
    m["citations_valid"].append(cited <= provided)
    score_text_turn(case, pred, m)


def score_nudge(case, pred, m):
    meta = case["meta"]
    text = pred["content"]
    m["within_length"].append(0 < len(text) <= meta["max_chars"])
    thai = sum(1 for ch in text if "\u0e00" <= ch <= "\u0e7f")
    letters = sum(1 for ch in text if ch.isalpha()) or 1
    m["lang_match"].append((thai / letters > 0.3) == (meta["lang"] == "th"))
    score_text_turn(case, pred, m)


def score_onboarding(case, pred, m):
    gold_calls = case["gold"].get("tool_calls") or []
    score_tool_turn(case, pred, m)
    if not gold_calls:
        score_text_turn(case, pred, m)
        return
    g_ask = next((c["function"]["arguments"] for c in gold_calls if c["function"]["name"] == "ask_user"), None)
    p_ask = next((c["function"]["arguments"] for c in pred["tool_calls"] if c["function"]["name"] == "ask_user"), None)
    if g_ask:
        m["next_field_acc"].append(isinstance(p_ask, dict) and p_ask.get("field") == g_ask["field"])
    g_upd = next((c["function"]["arguments"] for c in gold_calls if c["function"]["name"] == "update_tax_profile"), None)
    p_upd = next((c["function"]["arguments"] for c in pred["tool_calls"] if c["function"]["name"] == "update_tax_profile"), None)
    m["updates_exact"].append(g_upd == p_upd)


def score(case, pred, m):
    sk = case["skill"]
    if sk == "parse":
        score_parse(case, pred, m)
    elif sk == "categorize":
        score_categorize(case, pred, m)
    elif sk == "nudge":
        score_nudge(case, pred, m)
    elif sk == "onboarding":
        score_onboarding(case, pred, m)
    elif case["gold"].get("tool_calls"):
        score_tool_turn(case, pred, m)
    elif sk == "tax":
        score_tax_final(case, pred, m)
    else:
        score_text_turn(case, pred, m)
        if case["meta"].get("restraint"):
            m["restraint_correct"].append(not pred["tool_calls"])


# --------------------------------------------------------------------------- baselines

def corrupt(case: dict, rng: random.Random) -> dict:
    """Plausible model mistakes, to prove the metrics move."""
    g = copy.deepcopy(case["gold"])
    r = rng.random()
    if g.get("tool_calls"):
        if r < 0.15:
            return {"content": "", "tool_calls": [], "errors": []}
        if r < 0.3:
            g["tool_calls"][0]["function"]["name"] += "_x"
        elif r < 0.45 and g["tool_calls"][0]["function"]["name"] == "query_ledger":
            g["tool_calls"][0]["function"]["arguments"]["sql"] = g["tool_calls"][0]["function"]["arguments"]["sql"].replace("v_spending", "spending")
        elif r < 0.6:
            a = g["tool_calls"][-1]["function"]["arguments"]
            if a:
                a.pop(next(iter(a)))
        return {"content": g.get("content") or "", "tool_calls": g["tool_calls"], "errors": []}
    text = g["content"]
    if r < 0.1:
        text = text[: len(text) // 2]  # truncated -> invalid JSON / short
    elif r < 0.4:
        text = re.sub(r"\d", lambda d: str((int(d.group()) + 1) % 10), text, count=1)
    elif r < 0.55:
        text = text.replace("groceries", "shopping").replace("[", "(").replace("]", ")") if case["skill"] in ("categorize", "tax") else text + " " + text
    return {"content": text, "tool_calls": [], "errors": []}


# --------------------------------------------------------------------------- main

def summarize(metrics: dict) -> dict:
    return {sk: {k: {"mean": round(sum(map(float, v)) / len(v), 4), "n": len(v)} for k, v in sorted(ms.items())} for sk, ms in sorted(metrics.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/sample/test.jsonl"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pred")
    g.add_argument("--baseline", choices=["gold", "corrupt"])
    ap.add_argument("--out", help="write JSON report here")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cases = build_cases(Path(args.data))
    preds = {}
    if args.pred:
        tools_by_id = {c["id"]: c["tools"] for c in cases}
        for line in open(args.pred, encoding="utf-8"):
            row = json.loads(line)
            preds[(row["id"], row["turn"])] = normalize_message(row, tools_by_id.get(row["id"]))
    rng = random.Random(args.seed)
    metrics: dict = defaultdict(lambda: defaultdict(list))
    missing = 0
    for case in cases:
        if args.baseline == "gold":
            pred = normalize_message(case["gold"])
        elif args.baseline == "corrupt":
            pred = corrupt(case, rng)
        else:
            pred = preds.get((case["id"], case["turn"]))
            if pred is None:
                missing += 1
                pred = {"content": "", "tool_calls": [], "errors": ["missing prediction"]}
        score(case, pred, metrics[case["skill"]])
    report = {"data": args.data, "cases": len(cases), "missing_predictions": missing, "metrics": summarize(metrics)}
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
    # compact console table
    print(f"cases={len(cases)} missing={missing}")
    for sk, ms in report["metrics"].items():
        print(f"[{sk}]")
        for k, v in ms.items():
            if k.startswith("field:"):
                continue
            print(f"  {k:28s} {v['mean']:.3f}  (n={v['n']})")


if __name__ == "__main__":
    main()
