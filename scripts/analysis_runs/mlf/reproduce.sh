#!/bin/bash
# Follow-up 33 (the memory limit per chip with the float32 trunk; label mlf; analysis/memlimit_f32.py)
# (notes/analysis_plan.md section 10, row "Follow-up experiment 33"): the measurement reads run records only, as
# analysis/memlimit.py and analysis/memlimit_ah.py do, so there is no collect.py step and no predicted structure is
# read. The sessions are those listed in scripts/analysis_runs/mlf/sessions.txt (written once the parts have finished,
# by scripts/analysis_runs/fu29_33/check_sessions.py --label mlf --write, from the section 10 launch rows, and
# committed before any analysis run), one per (arm, size). The 1,024-token reference process of each arm is read from
# the analysis that measured it (follow-up 13, 14 or 24). The tests run first. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/mlf/reproduce.sh
set -eu
O=results/analysis/mlf_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is mlf_DATE)}
S=scripts/analysis_runs/mlf/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the mlf sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the mlf sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/summary.csv" ]; then echo "$O/summary.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_memlimit.py analysis/tests/test_mlf.py
analysis/.venv/bin/python analysis/memlimit_f32.py --sessions "$S" --out "$O"
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
