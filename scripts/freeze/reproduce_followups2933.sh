#!/bin/bash
# Data freeze extended to follow-ups 29 to 33 (notes/analysis_plan.md section 10, the freeze row of follow-ups 29 to 33):
# the 769 sessions of freeze 253f4c40 (results/freeze/followups2228_20261217/, unchanged) and the sessions of
# scripts/analysis_runs/{pyh,rcd,f32c,mlf}/sessions.txt as they are when it runs, in a folder of its own. Follow-up 31
# (cch) is not in this freeze: its row fetches its outputs in full and its freeze is specified with its own row. The
# local session folders of those labels that no list holds are listed in its summary.md with their section 10 rows, and
# not frozen; the smoke tests of follow-ups 29 and 32 carry the label smoke, as the smoke tests of follow-ups 22, 24 and
# 28 did, and are in no list. The follow-up 6 NAS deliveries keep their own freezes and are listed in its summary.md.
# Read-only bucket listing; appended logs of the follow-up sessions are downloaded to a temporary file for the prefix
# check. Then results/freeze/INDEX.md. Run from the repository root:
#   DATE=YYYYMMDD bash scripts/freeze/reproduce_followups2933.sh
set -eu
set -o pipefail
O=results/freeze/followups2933_${DATE:?set DATE=YYYYMMDD, the freeze date (the output folder is followups2933_DATE)}
[ ! -e "$O" ] || { echo "!! $O exists: a freeze is never overwritten" >&2; exit 2; }
mkdir -p "$O"
analysis/.venv/bin/python scripts/freeze/make_freeze_manifest.py --bucket gs://af2-tpu-benchmark-af3-results \
  --followups2933 --out "$O" 2>&1 | tee "$O/run.log"
analysis/.venv/bin/python scripts/freeze/freeze_index.py
