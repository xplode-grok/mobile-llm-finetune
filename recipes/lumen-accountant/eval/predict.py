"""Generate predictions for every eval case from an OpenAI-compatible server (llama-server --jinja, mlx_lm.server, ...).

  python -m eval.predict --server http://localhost:8089 --data data/sample/test.jsonl --out preds.jsonl [--limit N]

Stdlib only. Arguments are sent as JSON strings and tool messages get ids, per the OpenAI wire format.
--limit counts examples (all assistant turns of an example are kept together).
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from .eval import build_cases


def to_wire(messages: list[dict]) -> list[dict]:
    out, n = [], 0
    pending: list[str] = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                cid = f"call_{n}"; n += 1
                pending.append(cid)
                calls.append({"id": cid, "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}})
            m["tool_calls"] = calls
        if m["role"] == "tool":
            m["tool_call_id"] = pending.pop(0) if pending else "call_x"
        out.append(m)
    return out


def complete(server: str, case: dict, max_tokens: int) -> dict:
    body = {"messages": to_wire(case["prompt"]), "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if case.get("tools"):
        body["tools"] = case["tools"]
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()
    cases = build_cases(Path(args.data))
    if args.limit:
        keep = list(dict.fromkeys(c["id"] for c in cases))[: args.limit]
        cases = [c for c in cases if c["id"] in set(keep)]
    with open(args.out, "w", encoding="utf-8") as f:
        for i, case in enumerate(cases):
            try:
                msg = complete(args.server, case, args.max_tokens)
            except Exception as e:  # keep going; eval counts it as a failure
                msg = {"content": "", "tool_calls": [], "error": str(e)}
            f.write(json.dumps({"id": case["id"], "turn": case["turn"], "content": msg.get("content") or "",
                                "tool_calls": msg.get("tool_calls") or []}, ensure_ascii=False) + "\n")
            print(f"\r{i + 1}/{len(cases)}", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
