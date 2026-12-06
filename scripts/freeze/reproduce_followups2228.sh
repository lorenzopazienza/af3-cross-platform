#!/bin/bash
# Data freeze extended to follow-ups 22 to 28 (notes/analysis_plan.md section 10, the freeze row of the version 3 release):
# the 607 sessions of freeze d706dffc (results/freeze/followups1721_20261125/, unchanged) and the sessions of
# scripts/analysis_runs/{tdt,feh,trf,rch,rcc,rco,pyv}/sessions.txt as they are when it runs, in a folder of its own. The
# local session folders of those labels that no list holds are listed in its summary.md with their section 10 rows, and
# not frozen. The follow-up 6 NAS deliveries keep their own freezes and are listed in its summary.md. Read-only bucket
# listing; appended logs of the follow-up sessions are downloaded to a temporary file for the prefix check. Then
# results/freeze/INDEX.md. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/freeze/reproduce_followups2228.sh
set -eu
set -o pipefail
O=results/freeze/followups2228_${DATE:?set DATE=YYYYMMDD, the freeze date (the output folder is followups2228_DATE)}
[ ! -e "$O" ] || { echo "!! $O exists: a freeze is never overwritten" >&2; exit 2; }
mkdir -p "$O"
analysis/.venv/bin/python scripts/freeze/make_freeze_manifest.py --bucket gs://af2-tpu-benchmark-af3-results \
  --followups2228 --out "$O" 2>&1 | tee "$O/run.log"
analysis/.venv/bin/python scripts/freeze/freeze_index.py
