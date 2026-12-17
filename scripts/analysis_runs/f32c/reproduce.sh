#!/bin/bash
# Follow-up 32 (the float32 trunk on the Xeon CPU; label f32c; analysis/f32c.py) (notes/analysis_plan.md section 10,
# row "Follow-up experiment 32"): the per-sample table of the sessions listed in
# scripts/analysis_runs/f32c/sessions.txt (written once the parts have finished, by
# scripts/analysis_runs/fu29_33/check_sessions.py --label f32c --write, from the section 10 launch rows, and committed
# before any analysis run), with M1 (cached by model SHA-256), then the analysis. The arms it is compared with are read
# from their analysis folders: V5f, Af and Hf (follow-up 14), V6f and Gf (follow-up 13), GTf (follow-up 24), C
# (follow-up 4 and the main study), V5, V6, G, A and H (the main study, follow-up 3, follow-up 9). Every file compared
# is in the light fetch. The tests run first. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/f32c/reproduce.sh
set -eu
O=results/analysis/f32c_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is f32c_DATE)}
S=scripts/analysis_runs/f32c/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the f32c sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the f32c sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/samples.csv" ]; then echo "$O/samples.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_f32c.py
analysis/.venv/bin/python analysis/collect.py --labels f32c --sessions "$S" --out "$O" --jobs 8
analysis/.venv/bin/python analysis/f32c.py --samples "$O/samples.csv" --out "$O" --replicates 10000 --seed 2026
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
