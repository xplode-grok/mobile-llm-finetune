#!/usr/bin/env bash
# Unattended PC training entrypoint for the 04:00 ICT schedule.
# Never git pull or git fetch. Refuse to run if the gaming guard is disabled.
# Usage: bash scripts/run_or_resume.sh [recipe.yaml]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE="${1:-$ROOT/recipes/lumen-accountant/recipe.yaml}"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
  echo "run_or_resume: python not found" >&2
  exit 2
fi
PY="$(command -v python3 || command -v python)"

"$PY" - "$RECIPE" <<'PY'
import sys
from pipeline.config import load_recipe

recipe = load_recipe(sys.argv[1])
guard = (recipe.section("sft").get("gaming_guard") or {})
if not guard.get("enabled"):
    print("run_or_resume: refusing to run because sft.gaming_guard.enabled is false", file=sys.stderr)
    sys.exit(2)
print(f"run_or_resume: recipe {recipe.name}; gaming guard enabled")
PY

set +e
env -u MLF_TASKLIST "$PY" -m pipeline guard-check --recipe "$RECIPE"
guard_rc=$?
set -e
if [ "$guard_rc" -eq 75 ]; then
  echo "run_or_resume: host busy; exiting 75" >&2
  exit 75
fi
if [ "$guard_rc" -ne 0 ]; then
  echo "run_or_resume: guard-check failed with $guard_rc" >&2
  exit "$guard_rc"
fi

RUN_DIR="$("$PY" - "$RECIPE" <<'PY'
import sys
from pipeline.config import load_recipe
from pipeline.sft.train import find_latest_checkpoint
recipe = load_recipe(sys.argv[1])
run_dir = recipe.output_dir() / "sft"
print(run_dir)
print("HAS_CKPT" if run_dir.exists() and find_latest_checkpoint(run_dir) else "NO_CKPT")
PY
)"
run_dir="$(printf '%s\n' "$RUN_DIR" | sed -n '1p')"
ckpt_flag="$(printf '%s\n' "$RUN_DIR" | sed -n '2p')"

if [ "$ckpt_flag" = "HAS_CKPT" ]; then
  echo "run_or_resume: resuming from latest checkpoint in $run_dir"
  exec env -u MLF_TASKLIST "$PY" -m pipeline train --recipe "$RECIPE" --resume
fi
echo "run_or_resume: starting a new training run"
exec env -u MLF_TASKLIST "$PY" -m pipeline train --recipe "$RECIPE"
