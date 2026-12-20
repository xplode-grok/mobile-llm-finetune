#!/usr/bin/env bash
# Quick llama.cpp smoke test of a quantized build, then a scored eval on the held-out split.
# Usage: LLAMA_CPP=~/src/llama.cpp train/smoke_test.sh runs/qwen3_5-2b-acct/gguf/qwen3_5-2b-acct-Q4_K_M.gguf
set -euo pipefail
GGUF=${1:?gguf path}
LLAMA_CPP=${LLAMA_CPP:-$HOME/llama.cpp}
PORT=${PORT:-8089}

"$LLAMA_CPP/build/bin/llama-server" -m "$GGUF" --jinja -c 8192 --host 127.0.0.1 --port "$PORT" --temp 0 \
  --chat-template-kwargs '{"enable_thinking":false}' >/tmp/llama-server.log 2>&1 &
SRV=$!
trap 'kill $SRV' EXIT
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do sleep 1; done

# 1) one parse request (Thai SMS, Buddhist-Era date) -> expect a single debit at 7-ELEVEN, 2026-03-12
python - "$PORT" <<'PY'
import json, sys, urllib.request
sys_prompt = open("prompts/parse.md").read().strip()
user = ("source: sms\nsender: Siam Lotus Bank\nreceived_at: 2026-03-12T14:25:03+07:00\ndefault_currency: THB\n---\n"
        "บัญชี x1234 ถูกหัก 350.00บ. ที่ 7-ELEVEN #1234 12/03/69 14:22 คงเหลือ 12,450.50บ.")
body = {"messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}], "temperature": 0, "max_tokens": 256}
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
out = json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"]["content"]
print(out)
json.loads(out)  # fails loudly if not JSON
PY

# 2) scored run over part of the held-out split (tool calls go through llama.cpp's own parser)
python -m eval.predict --server "http://127.0.0.1:$PORT" --data data/sample/test.jsonl --out /tmp/preds.jsonl --limit "${LIMIT:-60}"
python -m eval.eval --data data/sample/test.jsonl --pred /tmp/preds.jsonl
