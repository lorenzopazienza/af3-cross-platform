#!/bin/bash
# Follow-up 24 (the float32 trunk at the highest precision with Triton attention; label trf; analysis/trf.py) (notes/analysis_plan.md section 10, row
# "Follow-up experiment 24"): the per-sample table of the sessions listed in scripts/analysis_runs/trf/sessions.txt
# (written once the parts have finished, by check_sessions.py --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The references are read from their
# analysis folders: V6f and Gf (results/analysis/fu13_20261112), V5f, Af and Hf (results/analysis/fu14_20261113b), GT, G and V6 (results/analysis/main_20261014/primary_v2), RC(GT) (results/analysis/rcx_20261115). Every file compared is in the light fetch. The tests run first. Run from the repository
# root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/trf/reproduce.sh
set -eu
O=results/analysis/trf_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is trf_DATE)}
S=scripts/analysis_runs/trf/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the trf sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the trf sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_trf.py
analysis/.venv/bin/python analysis/collect.py --labels trf --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/trf.py --samples "$O/samples.csv" --out "$O" --replicates 10000 --seed 2026
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
