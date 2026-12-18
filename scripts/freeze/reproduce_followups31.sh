#!/bin/bash
# Data freeze extended to follow-up 31 (notes/analysis_plan.md section 10, the row that specifies the freeze of
# follow-up 31, and its freeze row): the 942 sessions of freeze 01fd4719 (results/freeze/followups2933_20261218/,
# unchanged) and the 6 sessions of scripts/analysis_runs/cch/sessions.txt as it is when it runs, in a folder of its own.
# The two smoke sessions of follow-up 31 are in no list and are listed in its summary.md with their section 10 row, and
# not frozen. Read-only bucket listing; appended logs of the follow-up sessions are downloaded to a temporary file for
# the prefix check. Then results/freeze/INDEX.md. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/freeze/reproduce_followups31.sh
set -eu
set -o pipefail
O=results/freeze/followups31_${DATE:?set DATE=YYYYMMDD, the freeze date (the output folder is followups31_DATE)}
[ ! -e "$O" ] || { echo "!! $O exists: a freeze is never overwritten" >&2; exit 2; }
mkdir -p "$O"
analysis/.venv/bin/python scripts/freeze/make_freeze_manifest.py --bucket gs://af2-tpu-benchmark-af3-results \
  --followups31 --out "$O" 2>&1 | tee "$O/run.log"
analysis/.venv/bin/python scripts/freeze/freeze_index.py
