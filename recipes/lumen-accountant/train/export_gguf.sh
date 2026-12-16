#!/usr/bin/env bash
# Merged HF checkpoint -> GGUF (bf16) -> imatrix (calibrated on our own synthetic prompts) -> Q4_K_M / Q8_0.
# Usage: LLAMA_CPP=~/src/llama.cpp train/export_gguf.sh runs/qwen3_5-2b-acct
set -euo pipefail
RUN=${1:?run dir (contains merged/)}
LLAMA_CPP=${LLAMA_CPP:-$HOME/llama.cpp}
BIN=$LLAMA_CPP/build/bin
NAME=$(basename "$RUN")
OUT=$RUN/gguf
mkdir -p "$OUT"

# 1) HF -> GGUF. Text model only; Qwen3.5's vision projector is not needed (use --mmproj separately if ever wanted).
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$RUN/merged" --outtype bf16 --outfile "$OUT/$NAME-bf16.gguf"

# 2) Calibration text for the importance matrix: rendered valid-split conversations (synthetic, no user data).
python - "$OUT/calib.txt" <<'PY'
import json, sys
sys.path.insert(0, ".")
from chat_template.render import render
tpl = open("chat_template/qwen3_5.jinja").read()
with open(sys.argv[1], "w") as f:
    for i, line in enumerate(open("data/full/valid.jsonl")):
        ex = json.loads(line)
        f.write(render(tpl, ex["messages"], ex.get("tools"), enable_thinking=False) + "\n")
PY
"$BIN/llama-imatrix" -m "$OUT/$NAME-bf16.gguf" -f "$OUT/calib.txt" -o "$OUT/imatrix.dat" -c 2048 --chunks 200

# 3) Quantize. Q4_K_M = shipping build; Q8_0 = reference for measuring quantization loss with eval/.
"$BIN/llama-quantize" --imatrix "$OUT/imatrix.dat" "$OUT/$NAME-bf16.gguf" "$OUT/$NAME-Q4_K_M.gguf" Q4_K_M
"$BIN/llama-quantize" "$OUT/$NAME-bf16.gguf" "$OUT/$NAME-Q8_0.gguf" Q8_0
ls -lh "$OUT"/*.gguf

# Optional: ship the LoRA separately (OTA-updatable ~tens of MB) on top of a stock quantized base:
#   python $LLAMA_CPP/convert_lora_to_gguf.py $RUN/adapter --base $RUN/merged --outfile $OUT/$NAME-lora-f16.gguf
#   llama-server -m Qwen3.5-2B-Q4_K_M.gguf --lora $OUT/$NAME-lora-f16.gguf ...
