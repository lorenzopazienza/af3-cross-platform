#!/bin/bash
# Follow-ups 22 to 27 (labels tdt, feh, trf, rch, rcc, rco): budget rule before each wrapper (notes/analysis_plan.md
# section 10, items f to h of each specification row): see scripts/monitor/fu22_27_budget.py for the rule.
# Run from the repository root. The balance is estimated from the session records (352.83 USD of Google TPU Builders
# credit read on 2026-12-03, less the spend of follow-ups 22 to 27); a balance read from the console may be given as
# the third argument and is used when it is lower (the Free Trial credit is not counted):
#   bash scripts/monitor/credit_check_fu22_27.sh LABEL WRAPPER [BALANCE_USD]
#   tdt: l4 (part A); a100 (part B, only after part A has ended and with the new credit recorded)
#   feh: cpu;  trf: l4;  rch: v6e, l4;  rcc: cpu;  rco: v5e, v6e
# Prints GO or NO GO with the reasons; exit 0 for GO, 1 for NO GO, 2 for a usage error. Reads only local files.
set -u
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
case "${1:-}" in tdt | feh | trf | rch | rcc | rco) ;;
  *) echo "usage: credit_check_fu22_27.sh tdt|feh|trf|rch|rcc|rco WRAPPER [BALANCE_USD]" >&2; exit 2 ;; esac
if [ -n "${3:-}" ]; then
  echo "$3" | grep -Eq '^[0-9]+(\.[0-9]+)?$' || { echo "BALANCE_USD must be a number (USD), read from the console" >&2; exit 2; }
  python3 scripts/monitor/fu22_27_budget.py check "$1" "${2:-}" "$3"
else
  python3 scripts/monitor/fu22_27_budget.py check "$1" "${2:-}"
fi
