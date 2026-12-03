#!/bin/bash
# Follow-up 25 (recompilation of the highest-precision arms on new VMs; label rch; analysis/rcn.py) (notes/analysis_plan.md section 10, row
# "Follow-up experiment 25"): the per-sample table of the sessions listed in scripts/analysis_runs/rch/sessions.txt
# (written once the parts have finished, by check_sessions.py --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The references are read from their
# analysis folders: V6h and Gh r1, seeds 1 and 2 (results/analysis/main_20261014/primary_v2) and 3 to 5 (results/analysis/prec5_20261107), with their registered seed pairs and readings. Every file compared is in the light fetch. The tests run first. Run from the repository
# root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/rch/reproduce.sh
set -eu
O=results/analysis/rch_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is rch_DATE)}
S=scripts/analysis_runs/rch/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the rch sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the rch sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_rcn.py
analysis/.venv/bin/python analysis/collect.py --labels rch --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/rcn.py --label rch --samples "$O/samples.csv" --out "$O" --replicates 10000 --seed 2026
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
