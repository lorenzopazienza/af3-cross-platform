#!/bin/bash
# Follow-up 30 (recompilation of the H100 float32 arm at the default matmul precision on new VMs; label rcd;
# analysis/rcn.py) (notes/analysis_plan.md section 10, row "Follow-up experiment 30"): the per-sample table of the
# sessions listed in scripts/analysis_runs/rcd/sessions.txt (written once the parts have finished, by
# scripts/analysis_runs/fu29_33/check_sessions.py --label rcd --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The reference is read from its
# analysis folder: Hfd r1 of follow-up 17 (results/analysis/dtp_20261125) and its HW(Hfd,Afd) seed pairs and D_T row.
# Every file compared is in the light fetch. The tests run first. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/rcd/reproduce.sh
set -eu
O=results/analysis/rcd_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is rcd_DATE)}
S=scripts/analysis_runs/rcd/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the rcd sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the rcd sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_rcn.py analysis/tests/test_rcd.py
analysis/.venv/bin/python analysis/collect.py --labels rcd --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/rcn.py --label rcd --samples "$O/samples.csv" --out "$O" --replicates 10000 --seed 2026
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
