#!/bin/bash
# Follow-up 31 (the compilation cache without the environment variable and shared between VMs; label cch;
# analysis/cch.py) (notes/analysis_plan.md section 10, row "Follow-up experiment 31"): the checks of item c and check 2
# of section 6 (2a, 2b, then bit-identity) of the sessions listed in scripts/analysis_runs/cch/sessions.txt (written
# once the parts have finished, by scripts/analysis_runs/cch/check_sessions.py --write, from the section 10 launch rows,
# and committed before any analysis run). Every output file is compared, so every part was fetched in full. The tests
# run first. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/cch/reproduce.sh
set -eu
O=results/analysis/cch_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is cch_DATE)}
S=scripts/analysis_runs/cch/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the cch sessions of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet: list the cch sessions of the section 10 rows there first" >&2; exit 2; }
if [ -e "$O/targets.csv" ]; then echo "$O/targets.csv exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_cch.py analysis/tests/test_cch_harness.py
analysis/.venv/bin/python analysis/cch.py --sessions "$S" --out "$O"
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
