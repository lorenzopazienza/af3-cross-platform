#!/bin/bash
# Follow-up 23, AlphaFold 3's featurisation on the host CPU family of the H100 arms (label feh; analysis/feh.py)
# (notes/analysis_plan.md section 10, row "Follow-up experiment 23"): the feature hashes of the Sapphire Rapids host
# against the four follow-up 5 hosts (scripts/analysis_runs/feat/sessions.txt), checks first, then every (target,
# seed, entry), then the row's decision rule. scripts/analysis_runs/feh/sessions.txt names the one follow-up 23
# session the section 10 rows list (check_sessions.py --write), committed before the analysis. The tests run first.
# Run from the repository root:
#   DATE=YYYYMMDD bash scripts/analysis_runs/feh/reproduce.sh
set -eu
O=results/analysis/feh_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is feh_DATE)}
S=scripts/analysis_runs/feh/sessions.txt
[ -f "$S" ] || { echo "!! $S does not exist: list the feh session of the section 10 rows there first" >&2; exit 2; }
grep -qv '^[[:space:]]*\(#\|$\)' "$S" || { echo "!! $S lists no session yet" >&2; exit 2; }
if [ -e "$O/decision.json" ]; then echo "$O/decision.json exists; the output folder must be new" >&2; exit 1; fi
mkdir -p "$O"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_feh.py
analysis/.venv/bin/python analysis/feh.py --sessions "$S" --feat-sessions scripts/analysis_runs/feat/sessions.txt --out "$O"
} 2>&1 | tee "$O/run.log"
exit "${PIPESTATUS[0]}"
