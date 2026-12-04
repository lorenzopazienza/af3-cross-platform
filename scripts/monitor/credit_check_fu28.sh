#!/bin/bash
# Follow-up 28 (label pyv): budget rule before each wrapper (notes/analysis_plan.md section 10, row "Follow-up
# experiment 28", items f to h): see scripts/monitor/fu28_budget.py for the rule. Run from the repository root. The
# balance is estimated from the session records (114.12 USD of Google TPU Builders credit read on 2026-12-04 at 17:40
# Rome time, after every part of follow-ups 22 to 27 had ended, less the spend of follow-ups 22 to 28 since then); a
# balance read from the console may be given as the second argument and is used when it is lower:
#   bash scripts/monitor/credit_check_fu28.sh l4|a100 [BALANCE_USD]
#   l4: GTp (part A of the row); a100: ATp (part B of the row), after the l4 wrapper has ended (floor 0 USD)
# Prints GO or NO GO with the reasons; exit 0 for GO, 1 for NO GO, 2 for a usage error. Reads only local files.
set -u
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
case "${1:-}" in l4 | a100) ;;
  *) echo "usage: credit_check_fu28.sh l4|a100 [BALANCE_USD]" >&2; exit 2 ;; esac
if [ -n "${2:-}" ]; then
  echo "$2" | grep -Eq '^[0-9]+(\.[0-9]+)?$' || { echo "BALANCE_USD must be a number (USD), read from the console" >&2; exit 2; }
  python3 scripts/monitor/fu28_budget.py check "$1" "$2"
else
  python3 scripts/monitor/fu28_budget.py check "$1"
fi
