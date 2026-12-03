#!/bin/bash
# Follow-up 26 (recompilation of the CPU arm on new VMs; label rcc; analysis/rcn.py) (notes/analysis_plan.md section 10, row
# "Follow-up experiment 26"): the per-sample table of the sessions listed in scripts/analysis_runs/rcc/sessions.txt
# (written once the parts have finished, by check_sessions.py --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The references are read from their
# analysis folders: C r1 of follow-up 4 (results/analysis/cpu60_20261018) and its HW(G,C) seed pairs. Every file compared is in the light fetch. The tests run first. Run from the repository
# root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/rcc/reproduce.sh
set -eu
O=results/analysis/rcc_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is rcc_DATE)}
S=scripts/analysis_runs/rcc/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the rcc sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the rcc sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_rcn.py
analysis/.venv/bin/python analysis/collect.py --labels rcc --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/rcn.py --label rcc --samples "$O/samples.csv" --out "$O" --replicates 10000 --seed 2026
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
