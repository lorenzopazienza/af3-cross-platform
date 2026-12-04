#!/bin/bash
# Follow-up 28 (the Python patch release on the GPUs; label pyv; analysis/pyv.py) (notes/analysis_plan.md section 10,
# row "Follow-up experiment 28"): the per-sample table of the sessions listed in scripts/analysis_runs/pyv/sessions.txt
# (written once the parts have finished, by check_sessions.py --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The references are read from the
# analysis folders of follow-up 22: GTd r1 and r2 (TDT, default results/analysis/tdt_20261204) and, once part B of
# follow-up 22 has run, ATd r1 and r2 (TDT_B, its analysis folder; without it ATp is reported without a reading, because
# it has no reference). Set A_ONLY=1 if ATp has not run. Every file compared is in the light fetch. The tests run first.
# Run from the repository root:
#   DATE=YYYYMMDD [TDT_B=results/analysis/tdt_YYYYMMDD] bash scripts/analysis_runs/pyv/reproduce.sh
set -eu
O=results/analysis/pyv_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is pyv_DATE)}
S=scripts/analysis_runs/pyv/sessions.txt
TDT=${TDT:-results/analysis/tdt_20261204}
[ -f "$S" ] || { echo "!! $S does not exist: list the pyv sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the pyv sessions of the section 10 rows there first" >&2; exit 2; }
[ -f "$TDT/samples.csv" ] || { echo "!! $TDT/samples.csv does not exist (GTd r1 and r2 of follow-up 22)" >&2; exit 2; }
[ -z "${TDT_B:-}" ] || [ -f "$TDT_B/samples.csv" ] || { echo "!! $TDT_B/samples.csv does not exist (ATd r1 and r2)" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_pyv.py
analysis/.venv/bin/python analysis/collect.py --labels pyv --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/pyv.py --samples "$O/samples.csv" --tdt "$TDT" ${TDT_B:+--tdt-b "$TDT_B"} --out "$O" \
  --replicates 10000 --seed 2026 ${A_ONLY:+--a-only}
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
