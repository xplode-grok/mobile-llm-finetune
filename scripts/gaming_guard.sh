#!/usr/bin/env bash
# Gaming guard for the shared training host (WSL2 on a Windows gaming PC).
# Exit 0 = free, exit 1 = busy (a listed process is running), exit 2 = cannot tell (treated as busy by the trainer).
#
# Process patterns come from the arguments, or from MLF_GUARD_PROCESSES (comma-separated) when no
# arguments are given. Patterns are matched case-insensitively as globs against the Windows image
# name reported by tasklist.exe, e.g. "BlackDesert64.exe", "Wow*.exe", "MonsterHunterWilds.exe",
# "MonsterHunter*".
#
# Production always calls the Windows binary by absolute path:
#   /mnt/c/Windows/System32/tasklist.exe
# MLF_TASKLIST is test-only and is honoured only when MLF_ALLOW_TEST_TASKLIST=1.
# Do not set either variable on the training host.
set -uo pipefail

patterns=("$@")
if [ "$#" -eq 0 ] && [ -n "${MLF_GUARD_PROCESSES:-}" ]; then
  IFS=',' read -r -a patterns <<< "$MLF_GUARD_PROCESSES"
fi
if [ "${#patterns[@]}" -eq 0 ]; then
  echo "guard: no process patterns configured" >&2
  exit 2
fi

DEFAULT_TASKLIST="/mnt/c/Windows/System32/tasklist.exe"
if [ "${MLF_ALLOW_TEST_TASKLIST:-}" = "1" ] && [ -n "${MLF_TASKLIST:-}" ]; then
  TASKLIST="$MLF_TASKLIST"
else
  TASKLIST="$DEFAULT_TASKLIST"
fi
if [ ! -e "$TASKLIST" ] && ! command -v "$TASKLIST" >/dev/null 2>&1; then
  echo "guard: $TASKLIST not found (not running under WSL?)" >&2
  exit 2
fi
if ! listing="$("$TASKLIST" /FO CSV /NH 2>/dev/null)"; then
  echo "guard: $TASKLIST failed" >&2
  exit 2
fi

names="$(printf '%s\n' "$listing" | tr -d '\r' | awk -F'","' 'NF { gsub(/^"/, "", $1); print tolower($1) }')"
for pat in "${patterns[@]}"; do
  lp="$(printf '%s' "$pat" | tr '[:upper:]' '[:lower:]')"
  while IFS= read -r n; do
    [ -z "$n" ] && continue
    # shellcheck disable=SC2254
    case "$n" in
      $lp) echo "guard: busy ($n matches $pat)"; exit 1 ;;
    esac
  done <<< "$names"
done
echo "guard: free"
exit 0
