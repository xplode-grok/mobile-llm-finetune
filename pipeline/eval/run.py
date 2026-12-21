"""`mlf eval`: score the quantized exported artifact and the few-shot base model on the held-out split.

Both models are served by llama-server from their GGUF files, so the numbers reflect what ships.
Modes:
  default            tuned Q4_K_M artifact + few-shot base artifact (both must exist)
  --pred/--base-pred score existing prediction files instead of running a server (offline)
  --baseline gold|corrupt   scorer sanity check through the recipe scorer (no model)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ..config import LOOPBACK_HOSTS, Recipe
from ..io import read_jsonl, write_json, write_jsonl
from ..plugins import load_plugin
from .metrics import compare, generic_metrics

MAX_HTTP_BYTES = 8 * 1024 * 1024


class EvalError(ValueError):
    pass


def require_loopback_server(cfg: dict) -> None:
    host = cfg.get("host")
    if host not in LOOPBACK_HOSTS:
        raise EvalError(f"eval.server.host must be loopback, got {host!r}")
    for arg in cfg.get("extra_args") or []:
        if arg == "--host" or (isinstance(arg, str) and str(arg).startswith("--host=")):
            raise EvalError("eval.server.extra_args must not include --host")


def read_http_json(resp, limit: int = MAX_HTTP_BYTES):
    raw = resp.read(limit + 1)
    if len(raw) > limit:
        raise EvalError(f"HTTP response exceeded {limit} bytes")
    return json.loads(raw.decode("utf-8"))


def build_cases(rows: list[dict]) -> list[dict]:
    """One case per assistant turn, with the gold history before it as the prompt (teacher forcing)."""
    cases = []
    for ex in rows:
        for k, m in enumerate(ex["messages"]):
            if m["role"] == "assistant":
                cases.append({"id": ex["id"], "turn": k, "skill": ex.get("skill"), "prompt": ex["messages"][:k],
                              "tools": ex.get("tools"), "gold": m, "meta": ex.get("meta", {}),
                              "gold_has_tool_calls": bool(m.get("tool_calls"))})
    return cases


def few_shot_prefix(examples: list[dict], skill: str | None, k: int) -> list[dict]:
    """k solved examples of the same skill, inserted after the system message."""
    shots: list[dict] = []
    n = 0
    for ex in examples:
        if ex.get("skill") != skill:
            continue
        body = [m for m in ex["messages"] if m.get("role") != "system"]
        if any(m.get("tool_calls") for m in body):
            continue  # keep shots simple: single-turn, no tool trajectory
        shots += body
        n += 1
        if n >= k:
            break
    return shots


def with_few_shot(case: dict, shots: list[dict]) -> list[dict]:
    if not shots:
        return case["prompt"]
    p = case["prompt"]
    i = 1 if p and p[0].get("role") == "system" else 0
    return p[:i] + shots + p[i:]


def _wire(messages: list[dict]) -> list[dict]:
    out, n, pending = [], 0, []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                cid = f"call_{n}"; n += 1
                pending.append(cid)
                calls.append({"id": cid, "type": "function", "function": {
                    "name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}})
            m["tool_calls"] = calls
        if m["role"] == "tool":
            m["tool_call_id"] = pending.pop(0) if pending else "call_x"
        out.append(m)
    return out


class LlamaServer:
    def __init__(self, gguf: Path, cfg: dict):
        require_loopback_server(cfg)
        self.gguf, self.cfg = gguf, cfg
        self.url = f"http://{cfg['host']}:{cfg['port']}"
        self.proc: subprocess.Popen | None = None

    def __enter__(self):
        cmd = [self.cfg["binary"], "-m", str(self.gguf), "-c", str(self.cfg["ctx"]), "--host", self.cfg["host"],
               "--port", str(self.cfg["port"]), *self.cfg.get("extra_args", [])]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(1)
        raise TimeoutError("llama-server did not become healthy")

    def __exit__(self, *a):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def chat(self, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> dict:
        body = {"messages": _wire(messages), "temperature": 0, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = read_http_json(r)
        msg = dict(data["choices"][0]["message"])
        msg["completion_tokens"] = (data.get("usage") or {}).get("completion_tokens")
        return msg


def predict(server: LlamaServer, cases: list[dict], max_tokens: int, shots_for=None) -> list[dict]:
    rows = []
    for i, c in enumerate(cases):
        msgs = with_few_shot(c, shots_for(c)) if shots_for else c["prompt"]
        try:
            m = server.chat(msgs, c.get("tools"), max_tokens)
        except Exception as e:  # counted as a failed prediction
            m = {"content": "", "tool_calls": [], "error": str(e)}
        rows.append({"id": c["id"], "turn": c["turn"], "content": m.get("content") or "",
                     "tool_calls": m.get("tool_calls") or [], "completion_tokens": m.get("completion_tokens")})
        print(f"\r{i + 1}/{len(cases)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return rows


def _limit(cases: list[dict], limit: int) -> list[dict]:
    if not limit:
        return cases
    keep = set(list(dict.fromkeys(c["id"] for c in cases))[:limit])
    return [c for c in cases if c["id"] in keep]


def _index(preds: list[dict]) -> dict:
    return {(p["id"], p["turn"]): p for p in preds}


def run_eval(recipe: Recipe, pred: str | None = None, base_pred: str | None = None, baseline: str | None = None,
             artifact: str | None = None, limit: int | None = None, out: str | None = None) -> int:
    ev = recipe.section("eval")
    try:
        require_loopback_server(ev.get("server") or {})
    except EvalError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    test_file = recipe.resolve(ev.get("test_file"))
    if not test_file or not test_file.exists():
        print(f"missing eval file {test_file}; run `mlf datagen` first", file=sys.stderr)
        return 2
    rows = read_jsonl(test_file)
    cases = _limit(build_cases(rows), limit if limit is not None else ev.get("limit", 0))
    scorer = load_plugin(ev["scorer"], recipe.dir) if ev.get("scorer") else None
    json_skills = (recipe.section("datagen").get("verify") or {}).get("json_skills") or []
    out_dir = Path(out).resolve() if out else recipe.output_dir() / "eval"
    report: dict = {"recipe": recipe.name, "test_file": str(test_file), "cases": len(cases)}

    def score(preds: list[dict] | None, base_kind: str | None = None) -> dict:
        res: dict = {}
        if scorer:
            res["task"] = scorer(cases, _index(preds) if preds is not None else None, base_kind, recipe.dir)
        if preds is not None:
            res["generic"] = generic_metrics(cases, _index(preds), json_skills, ev.get("grammar_check", True))
        return res

    if baseline:
        report["baseline"] = baseline
        report["result"] = score(None, baseline)
        write_json(out_dir / f"eval_baseline_{baseline}.json", report)
        print(json.dumps(report["result"], indent=1, ensure_ascii=False)[:4000])
        return 0

    tuned_preds = read_jsonl(pred) if pred else None
    base_preds = read_jsonl(base_pred) if base_pred else None
    srv = ev["server"]
    if tuned_preds is None:
        art = Path(artifact) if artifact else recipe.resolve(ev.get("artifact"))
        if not art or not art.exists():
            print(f"quantized artifact not found: {art}. Eval always runs on the exported quantized model; "
                  f"run `mlf export` first or pass --artifact.", file=sys.stderr)
            return 2
        report["artifact"] = str(art)
        with LlamaServer(art, srv) as s:
            tuned_preds = predict(s, cases, ev["max_tokens"])
        write_jsonl(out_dir / "preds_tuned.jsonl", tuned_preds)
    if base_preds is None:
        bart = recipe.resolve(ev.get("base_model_artifact"))
        if bart and bart.exists():
            fs = ev.get("few_shot") or {}
            ex_file = recipe.resolve(fs.get("examples_file"))
            examples = read_jsonl(ex_file) if ex_file and ex_file.exists() else []
            k = int(fs.get("k", 3))
            report["base_model_artifact"] = str(bart)
            report["few_shot_k"] = k
            with LlamaServer(bart, {**srv, "port": srv["port"]}) as s:
                base_preds = predict(s, cases, ev["max_tokens"],
                                     shots_for=lambda c: few_shot_prefix(examples, c["skill"], k))
            write_jsonl(out_dir / "preds_base_fewshot.jsonl", base_preds)
        else:
            report["base_model_note"] = f"base model artifact not found ({bart}); comparison skipped"

    report["tuned"] = score(tuned_preds)
    if base_preds is not None:
        report["base_few_shot"] = score(base_preds)
        if "generic" in report["tuned"]:
            report["delta_generic"] = compare(report["tuned"]["generic"], report["base_few_shot"]["generic"])
    write_json(out_dir / "eval_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1, ensure_ascii=False)[:6000])
    return 0
