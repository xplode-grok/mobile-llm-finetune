"""Code verifiers for generated training rows.

Rows use the pipeline's chat format: {"id", "skill", "messages": [...], "tools"?: [...], "meta"?: {...}}.
Every verifier returns a list of failure reasons (empty = pass). Checks:
  - structure: roles, at least one assistant turn, tool calls well formed
  - JSON validity for skills listed in json_skills
  - JSON-schema validation of assistant content for skills with a schema
  - grounding: every number in the configured output fields appears in the source text
  - dedupe across and within splits (first occurrence wins, train first)
  - held-out leakage: no held-out row may duplicate a train/valid row
A recipe can add its own verifier plugin for domain checks.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable

# A number token: digits with '.'/',' inside, optionally split by a single space after a separator
# (OCR noise like "1, 819"). Plain spaces between digit groups are NOT joined ("x223 8" stays "223", "8").
NUM = re.compile(r"\d(?:(?:[.,][ \u00a0\u202f]?|[\d.,])*\d)?")
INNER_SPACE = re.compile(r"[   ]")
OCR_FIX = str.maketrans({"O": "0", "o": "0"})


DATE_LIKE_FIELDS = {"date", "time"}


# ------------------------------------------------------------------ helpers

def strip_fences(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^\s*```\w*\s*|\s*```\s*$", "", s)
    return s.strip()


def parse_json(s: str):
    try:
        return json.loads(strip_fences(s)), True
    except (json.JSONDecodeError, TypeError):
        return None, False


def _grouped(parts: list[str]) -> bool:
    """True if parts look like thousands groups: 1-3 digits, then groups of exactly 3."""
    return 1 <= len(parts[0]) <= 3 and all(len(p) == 3 and p.isdigit() for p in parts[1:])


def _canon(x: str) -> str:
    if "." in x:
        x = x.rstrip("0").rstrip(".")
    return x.lstrip("0") or "0"


def _single(sep: str, head: str, tail: str) -> set[str]:
    if sep == "," and len(tail) == 3 and len(head) > 3:   # 1126,210: CSV delimiter between two integers
        return {_canon(head), _canon(tail)}
    if sep == "," and len(tail) == 1:                 # 7249,4: "*7249, 4 May" (card, then day) or decimal
        return {_canon(head + "." + tail), _canon(head), _canon(tail)}
    if len(tail) == 3 and 1 <= len(head) <= 3:      # 1,234 / 1.234: thousands, decimal, or CSV "952,430"
        return {_canon(head + tail), _canon(head + "." + tail), _canon(head), _canon(tail)}
    if sep == "," and len(tail) > 3:                  # 12420,223590: CSV delimiter between two integers
        return {_canon(head), _canon(tail)}
    if sep == "," and len(tail) == 2:                 # 9098,08: decimal comma, or "*9098, 08 SEP" (card, then day)
        return {_canon(head + "." + tail), _canon(head), _canon(tail)}
    return {_canon(head + "." + tail)}               # 41.54 / 7.00 / 1825.03 / 1.5


def candidates(tok: str) -> set[str]:
    """Possible numeric readings of one token as canonical strings.

    Handles en (1,234.50), de-DE (1.234,50 and decimal comma 10,00), thousands groups, and CSV
    delimiters glued to values (5136,22.24 -> 5136 and 22.24; 23,7 -> 23 and 7).
    """
    t = INNER_SPACE.sub("", tok).strip(".,")
    if not t:
        return set()
    has_dot, has_comma = "." in t, "," in t
    if has_dot and has_comma:
        if t.rfind(",") > t.rfind("."):              # de-DE: dots group thousands, comma is decimal
            groups = t.split(",")
            left = groups[0].split(".")
            if len(groups) == 2 and _grouped(left):
                return {_canon("".join(left) + "." + groups[1])}
            # not a clean de-DE number: split at commas (CSV) and read each piece
            out: set[str] = set()
            for g in groups:
                out |= candidates(g)
            return out
        groups = t.split(".")                         # en: commas group thousands, dot is decimal
        left = groups[0].split(",")
        if len(groups) == 2 and len(left) == 1:
            return {_canon(left[0] + "." + groups[1])}
        if len(groups) == 2 and _grouped(left):
            # 892,219.00: en thousands (892219.00) or a CSV delimiter before a decimal (892 and 219.00)
            return {_canon("".join(left) + "." + groups[1]), _canon(left[0]), _canon(left[-1] + "." + groups[1])}
        out = set()
        for g in t.split(","):
            out |= candidates(g)
        return out
    if has_dot or has_comma:
        sep = "," if has_comma else "."
        parts = t.split(sep)
        if len(parts) > 2:
            if _grouped(parts):
                return {_canon("".join(parts))}
            out = set()                               # CSV delimiters: read pieces separately
            for p in parts:
                out |= candidates(p)
            return out
        return _single(sep, parts[0], parts[1])
    return {_canon(t)}


def primary(tok: str) -> str:
    """Most likely reading of an OUTPUT number: ambiguous "1,234" / "1.234" is read as thousands."""
    c = candidates(tok)
    if not c:
        return "0"
    t = INNER_SPACE.sub("", tok).strip(".,")
    for sep in (",", "."):
        if sep in t and "." not in t.replace(sep, "") and "," not in t.replace(sep, ""):
            parts = t.split(sep)
            if len(parts) == 2 and len(parts[1]) == 3 and 1 <= len(parts[0]) <= 3:
                return _canon(parts[0] + parts[1])
    return sorted(c, key=len)[-1] if len(c) == 1 else sorted(c, key=lambda x: (len(x.split(".")[0]), len(x)))[-1]


def numbers_in(text: str, ocr_tolerant: bool = True) -> set[str]:
    text = text or ""
    out: set[str] = set()
    for m in NUM.findall(text):
        out |= candidates(m)
    if ocr_tolerant and any(c in text for c in "Oo"):
        # OCR sometimes reads 0 as O ("2O,268.82"); only used for the SOURCE side.
        for m in NUM.findall(text.translate(OCR_FIX)):
            out |= candidates(m)
    return out


def norm_number(tok: str) -> str:
    c = candidates(tok)
    return sorted(c, key=len)[-1] if c else "0"


def fingerprint(row: dict) -> str:
    body = json.dumps([[m.get("role"), m.get("content"), m.get("tool_calls")] for m in row.get("messages", [])],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()


def source_text(row: dict) -> str:
    """Everything the model saw before/around its answers: system, user and tool messages."""
    parts = []
    for m in row.get("messages", []):
        if m.get("role") != "assistant":
            parts.append(m.get("content") or "")
    return "\n".join(parts)


def assistant_turns(row: dict) -> list[dict]:
    return [m for m in row.get("messages", []) if m.get("role") == "assistant"]


# ------------------------------------------------------------------ checks

def check_structure(row: dict) -> list[str]:
    errs = []
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ["messages missing or empty"]
    roles = {"system", "user", "assistant", "tool"}
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in roles:
            errs.append(f"message {i}: bad role")
            continue
        if m["role"] == "assistant" and not (m.get("content") or m.get("tool_calls")):
            errs.append(f"message {i}: empty assistant turn")
        for c in m.get("tool_calls") or []:
            fn = c.get("function", {}) if isinstance(c, dict) else {}
            if not fn.get("name") or not isinstance(fn.get("arguments", {}), dict):
                errs.append(f"message {i}: malformed tool call")
    if not assistant_turns(row):
        errs.append("no assistant turn")
    if not row.get("skill"):
        errs.append("missing skill")
    return errs


def check_json(row: dict, json_skills: list[str]) -> list[str]:
    if row.get("skill") not in json_skills:
        return []
    errs = []
    for i, m in enumerate(assistant_turns(row)):
        if m.get("tool_calls"):
            continue
        _, ok = parse_json(m.get("content") or "")
        if not ok:
            errs.append(f"assistant turn {i}: invalid JSON")
    return errs


def _schema_validator(schema_path: Path):
    import jsonschema
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema, format_checker=cls.FORMAT_CHECKER)


def check_schema(row: dict, validators: dict[str, Callable]) -> list[str]:
    v = validators.get(row.get("skill"))
    if v is None:
        return []
    errs = []
    for i, m in enumerate(assistant_turns(row)):
        if m.get("tool_calls"):
            continue
        obj, ok = parse_json(m.get("content") or "")
        if not ok:
            errs.append(f"assistant turn {i}: invalid JSON (schema check skipped)")
            continue
        for e in v.iter_errors(obj):
            loc = "/".join(str(p) for p in e.absolute_path)
            errs.append(f"assistant turn {i}: schema: {loc}: {e.message}"[:300])
    return errs


def _collect_field_numbers(obj, fields: set[str], out: list[str], key: str | None = None) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_field_numbers(v, fields, out, k)
    elif isinstance(obj, list):
        for v in obj:
            _collect_field_numbers(v, fields, out, key)
    elif key in fields and key not in DATE_LIKE_FIELDS:
        if isinstance(obj, bool) or obj is None:
            return
        out.extend(NUM.findall(str(obj)))


def check_grounding(row: dict, skills: list[str], fields: list[str]) -> list[str]:
    """Every number in the output (restricted to `fields` for JSON outputs) must appear in the source text."""
    if skills and row.get("skill") not in skills:
        return []
    src = numbers_in(source_text(row))
    errs = []
    for i, m in enumerate(assistant_turns(row)):
        found: list[str] = []
        obj, ok = parse_json(m.get("content") or "")
        if ok and isinstance(obj, (dict, list)) and fields:
            _collect_field_numbers(obj, set(fields), found)
        else:
            text = m.get("content") or ""
            found.extend(NUM.findall(text))
        for c in m.get("tool_calls") or []:
            args = c.get("function", {}).get("arguments", {})
            if fields:
                _collect_field_numbers(args, set(fields), found)
        missing = sorted({primary(n) for n in found if primary(n) not in src})
        if missing:
            errs.append(f"assistant turn {i}: numbers not in source: {missing[:8]}")
    return errs


# ------------------------------------------------------------------ driver

def verify_splits(splits: dict[str, list[dict]], cfg: dict, recipe_dir: Path,
                  recipe_verifier: Callable | None = None) -> tuple[dict[str, list[dict]], dict]:
    """Filter every split. Returns (kept splits, report)."""
    json_skills = cfg.get("json_skills") or []
    validators = {sk: _schema_validator((recipe_dir / p) if not Path(p).is_absolute() else Path(p))
                  for sk, p in (cfg.get("schemas") or {}).items()}
    grounding = cfg.get("grounding") or {}
    dedupe = cfg.get("dedupe", True)
    heldout = cfg.get("heldout_split", "test")
    layout_cfg = cfg.get("layout") or {}
    layout_validator = None
    if layout_cfg.get("enabled") and layout_cfg.get("schema"):
        sp = Path(layout_cfg["schema"])
        sp = sp if sp.is_absolute() else recipe_dir / sp
        if not sp.is_file():
            raise FileNotFoundError(f"layout schema not found: {sp} (v5 contract not pinned yet?)")
        layout_validator = _schema_validator(sp)

    seen: dict[str, str] = {}
    kept: dict[str, list[dict]] = {}
    report: dict = {"splits": {}, "reasons": {}}
    reasons: Counter = Counter()
    order = [s for s in ("train", "valid", "test") if s in splits] + [s for s in splits if s not in ("train", "valid", "test")]
    train_like_fps: set[str] = set()
    leakage = 0
    for split in order:
        out = []
        rejected = 0
        dup = 0
        for row in splits[split]:
            errs = check_structure(row)
            if not errs:
                errs += check_json(row, json_skills)
                errs += check_schema(row, validators)
                if grounding.get("enabled", True):
                    errs += check_grounding(row, grounding.get("skills") or [], grounding.get("fields") or [])
                if recipe_verifier is not None:
                    errs += list(recipe_verifier(row, split) or [])
                if layout_cfg.get("enabled"):
                    errs += check_layout(row, layout_cfg, layout_validator)
            fp = fingerprint(row)
            if dedupe and fp in seen:
                dup += 1
                if split == heldout and seen[fp] != heldout:
                    leakage += 1
                reasons["duplicate"] += 1
                continue
            seen[fp] = split
            if errs:
                rejected += 1
                for e in errs:
                    reasons[re.sub(r":.*", "", e.split(":")[0] if "numbers not" not in e else "numbers not in source")] += 1
                continue
            out.append(row)
        if split != heldout:
            train_like_fps |= {fingerprint(r) for r in out}
        kept[split] = out
        report["splits"][split] = {"in": len(splits[split]), "kept": len(out), "rejected": rejected, "duplicates": dup,
                                   "by_skill": dict(Counter(r.get("skill") for r in out))}
    report["reasons"] = dict(reasons)
    report["heldout_leakage"] = leakage
    return kept, report


# ------------------------------------------------------------------ v5 layout (placeholder)

DEFAULT_BINDING_PATTERN = r"\{[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+\}"
# Any digit outside a binding id counts as a literal number (strict reading of the pending contract:
# numbers appear only as binding ids). Refine once contract/layout.schema.json is pinned.
LITERAL_AMOUNT = re.compile(r"\d[\d.,\u00a0 ]*\d|\d")


def find_layout(text: str):
    """Return the layout object in an assistant turn, or None.

    The v5 contract is not pinned yet, so a layout is recognised only by its envelope: a JSON object
    with the keys surface, headline and blocks, either the whole turn or embedded after prose.
    """
    obj, ok = parse_json(text or "")
    if ok and isinstance(obj, dict) and {"surface", "headline", "blocks"} <= set(obj):
        return obj
    s = text or ""
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start:i + 1])
                    except json.JSONDecodeError:
                        obj = None
                    if isinstance(obj, dict) and {"surface", "headline", "blocks"} <= set(obj):
                        return obj
                    break
        start = s.find("{", start + 1)
    return None


def _strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}/{i}")
    elif isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, obj


def check_literal_amounts(layout: dict, binding_pattern: str = DEFAULT_BINDING_PATTERN) -> list[str]:
    """Flag numbers in the layout that are not inside a binding id such as {goal.dining.projected}."""
    binding = re.compile(binding_pattern)
    errs = []
    for path, val in _strings(layout):
        if isinstance(val, (int, float)):
            errs.append(f"layout literal amount: {path}: numeric value {val!r}")
            continue
        rest = binding.sub("", val)
        m = LITERAL_AMOUNT.search(rest)
        if m:
            errs.append(f"layout literal amount: {path}: {m.group(0).strip()!r}")
    return errs


def check_layout(row: dict, cfg: dict, validator=None) -> list[str]:
    """Placeholder verifier hook for the v5 generative-UI layout target.

    Checks the final assistant turn when it carries a layout (or when the row's skill is listed in
    layout.skills): JSON-schema validation against layout.schema if one is configured, envelope
    sanity (surface, headline, blocks list), and no literal amounts. The block types are defined by
    the app contract and are not hard-coded here.
    """
    if not cfg.get("enabled"):
        return []
    turns = assistant_turns(row)
    if not turns:
        return []
    last = turns[-1]
    if last.get("tool_calls"):
        return []
    layout = find_layout(last.get("content") or "")
    skills = cfg.get("skills") or []
    if layout is None:
        if skills and row.get("skill") in skills:
            return ["layout: final assistant turn has no {surface, headline, blocks} layout"]
        return []
    if skills and row.get("skill") not in skills:
        return []
    errs = []
    if not isinstance(layout.get("blocks"), list):
        errs.append("layout: blocks is not a list")
    if validator is not None:
        for e in validator.iter_errors(layout):
            loc = "/".join(str(p) for p in e.absolute_path)
            errs.append(f"layout: schema: {loc}: {e.message}"[:300])
    if cfg.get("check_literal_amounts", True):
        errs += check_literal_amounts(layout, cfg.get("binding_pattern") or DEFAULT_BINDING_PATTERN)
    return errs
