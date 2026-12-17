#!/bin/bash
# Platform pairs with XLA's deterministic flag on the 10 pilot targets (label detpairs; analysis/detpairs.py), section 10
# row of 2026-12-17: a post hoc analysis of frozen outputs. Reads the per-sample tables, the registered seed pairs and
# the registered rows of the main study and follow-ups 3, 9 and 14, scripts/analysis_runs/detpairs/sessions.txt, the
# freeze session list, and the session records and launcher logs under results/af3/ (all local; no structure file is
# read and no session is collected). Runs the synthetic tests first, then the analysis. Run from the repository root (or
# from a worktree whose results/ links to the main checkout's), after the row is committed:
#   DATE=YYYYMMDD bash scripts/analysis_runs/detpairs/reproduce.sh
set -eu
set -o pipefail
O=results/analysis/detpairs_${DATE:?set DATE=YYYYMMDD, the analysis date (the output folder is detpairs_DATE)}
if [ -e "$O/rates.csv" ]; then echo "$O/rates.csv exists; the output folder must be new" >&2; exit 1; fi
if [ -n "$(git status --porcelain -- analysis/detpairs.py analysis/tests/test_detpairs.py scripts/analysis_runs/detpairs notes/analysis_plan.md)" ]; then
  echo "the specification row or the code of detpairs is not committed; commit it before the analysis" >&2; exit 1
fi
mkdir -p "$O"
git rev-parse HEAD > "$O/analysis_commit.txt"
{
analysis/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests/test_detpairs.py
analysis/.venv/bin/python analysis/detpairs.py --main . --out "$O" --replicates 10000 --seed 2026
} 2>&1 | tee "$O/run.log"
