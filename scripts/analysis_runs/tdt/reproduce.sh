#!/bin/bash
# Follow-up 22 (XLA's deterministic flag with Triton attention; label tdt; analysis/tdt.py) (notes/analysis_plan.md section 10, row
# "Follow-up experiment 22"): the per-sample table of the sessions listed in scripts/analysis_runs/tdt/sessions.txt
# (written once the parts have finished, by check_sessions.py --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The references are read from their
# analysis folders: GT r1 and V6 r1 (results/analysis/main_20261014/primary_v2), GT r2 (results/analysis/rcx_20261115), AT r1 (results/analysis/a100_20261018), AT r2 (results/analysis/tri_20261124) and their registered seed pairs. Set A_ONLY=1 while part B has not run. Every file compared is in the light fetch. The tests run first. Run from the repository
# root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/tdt/reproduce.sh
set -eu
O=results/analysis/tdt_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is tdt_DATE)}
S=scripts/analysis_runs/tdt/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the tdt sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the tdt sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_tdt.py
analysis/.venv/bin/python analysis/collect.py --labels tdt --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/tdt.py --samples "$O/samples.csv" --out "$O" --replicates 10000 --seed 2026 ${A_ONLY:+--a-only}
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
