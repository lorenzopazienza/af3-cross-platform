#!/bin/bash
# Follow-ups 29 to 33 (labels pyh, rcd, cch, f32c, mlf): budget rule before each wrapper (notes/analysis_plan.md
# section 10, their specification rows, items f to h): see scripts/monitor/fu29_33_budget.py for the rule. Run from the
# repository root. The balance comes from results/fu29_33_balance.txt, the console reading recorded before the first
# launch with a section 10 row; without that file the check answers NO GO. A later console reading may be given as the
# third argument and is used when it is lower:
#   bash scripts/monitor/credit_check_fu29_33.sh LABEL WRAPPER [BALANCE_USD]
#   pyh h100|a100    rcd h100    cch l4    f32c cpu    mlf v5e|v6e|l4|a100|h100
# Prints GO or NO GO with the reasons; exit 0 for GO, 1 for NO GO, 2 for a usage error. Reads only local files.
set -u
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
case "${1:-}" in pyh | rcd | cch | f32c | mlf) ;;
  *) echo "usage: credit_check_fu29_33.sh pyh|rcd|cch|f32c|mlf WRAPPER [BALANCE_USD]" >&2; exit 2 ;; esac
case "${2:-}" in v5e | v6e | l4 | a100 | h100 | cpu) ;;
  *) echo "usage: the wrapper is one of v5e v6e l4 a100 h100 cpu" >&2; exit 2 ;; esac
if [ -n "${3:-}" ]; then
  echo "$3" | grep -Eq '^[0-9]+(\.[0-9]+)?$' || { echo "BALANCE_USD must be a number (USD), read from the console" >&2; exit 2; }
  python3 scripts/monitor/fu29_33_budget.py check "$1" "$2" "$3"
else
  python3 scripts/monitor/fu29_33_budget.py check "$1" "$2"
fi
