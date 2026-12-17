#!/bin/bash
# Follow-up 29 (the Python patch release on the H100 and the A100 with xla attention; label pyh; analysis/pyh.py)
# (notes/analysis_plan.md section 10, row "Follow-up experiment 29"): the per-sample table of the sessions listed in
# scripts/analysis_runs/pyh/sessions.txt (written once the parts have finished, by
# scripts/analysis_runs/fu29_33/check_sessions.py --label pyh --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The references are read from their
# analysis folder: Hd and Ad, r1 and r2, of follow-up 14 (results/analysis/fu14_20261113b). Every file compared is in
# the light fetch. The tests run first. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/pyh/reproduce.sh [--h-only]
set -eu
O=results/analysis/pyh_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is pyh_DATE)}
S=scripts/analysis_runs/pyh/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the pyh sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the pyh sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_pyh.py
analysis/.venv/bin/python analysis/collect.py --labels pyh --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/pyh.py --samples "$O/samples.csv" --out "$O" --replicates 10000 --seed 2026 "$@"
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
