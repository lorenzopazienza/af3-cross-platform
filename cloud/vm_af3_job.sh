#!/usr/bin/env bash
# Runs ON the VM, detached (cloud/af3_run.sh starts it through
# cloud/lib_detached.sh, which writes OUT/EXIT_CODE when it ends). Sets the VM
# up (cloud/vm_af3_setup.sh), then runs the plan (harness/run_plan.py). OUT is
# results/af3/<session> inside the checkout; everything in it is fetched.
#
#   PLATFORM= PLAN= WEIGHTS= TARGETS= SESSION= [RESULTS_URI=] [LIBTPU_VERSION=] bash cloud/vm_af3_job.sh OUT
#
# LIBTPU_VERSION (TPU): the libtpu setup installs (cloud/vm_tpu_stack.sh);
# a plan with several libtpu versions switches between them itself.
#
# RESULTS_URI (optional): gs:// folder in the results bucket for this session.
# The plan uploads each target's folder there as soon as it finishes; this
# script uploads OUT once more at the end, also after a failed setup.
#
# CACHE_SHARE_MODE, CACHE_SHARE_URI and CACHE_SHARE_CONFIG (optional; follow-up 31, label cch, the plan key
# cache_share of harness/run_plan.py, passed by cloud/af3_run.sh only from the plan): with write, after the plan
# this script uploads data/jax_cache/ to CACHE_SHARE_URI (gcloud storage rsync), refusing a prefix that already holds
# objects; with read, before the setup it downloads CACHE_SHARE_URI (gcloud storage rsync), which must hold exactly one
# cache folder, and moves that folder to data/jax_cache/<SESSION>_<CACHE_SHARE_CONFIG>/, the warm cache folder of the
# plan's warm_from_cache run. Either way OUT/cache_share.json records the mode, the prefix, the rsync exit code, the
# folder and the number of files and bytes per target. Without the variables nothing changes.
#
# Exit status: setup's (3 inputs, 4 weights, 5 device or TPU stack, other:
# install), 6 if the shared cache could not be downloaded (read; before the
# setup, so no AlphaFold3 run started), or the plan's (0 all runs exited 0, 1 some failed
# and were recorded, 5 a libtpu switch failed), or 7 if the plan exited 0 and
# the shared cache could not be uploaded (write).
set -uo pipefail
OUT=${1:?output folder}
: "${PLATFORM:?}" "${PLAN:?}" "${WEIGHTS:?}" "${TARGETS:?}" "${SESSION:?}"
RESULTS_URI="${RESULTS_URI:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
cd "$ROOT"

# Final upload of OUT to the results bucket; a failure is reported, never fatal.
# The derived inputs (work/input_seeds.json) are never uploaded. OUT/.uploaded
# marks a complete upload: without it, cloud/lib_vm.sh's light fetch brings
# everything, since the bucket may lack the large files.
upload_out() {
  [ -n "$RESULTS_URI" ] || return 0
  rm -f "$OUT/.uploaded"
  if gcloud storage rsync --recursive --exclude='.*/work/input_seeds\.json$' "$OUT" "$RESULTS_URI" \
      > "$OUT/upload_final.log" 2>&1; then
    touch "$OUT/.uploaded"
    echo ">> [$(date -u +%H:%M:%S)] job: uploaded the session to the results bucket"
  else
    echo "!! [$(date -u +%H:%M:%S)] job: final upload to the results bucket failed (upload_final.log)"
  fi
}

echo ">> [$(date -u +%H:%M:%S)] job: $PLATFORM, plan $PLAN, session $SESSION, weights $WEIGHTS"
CACHE_SHARE_MODE="${CACHE_SHARE_MODE:-}"
# Follow-up 31: OUT/cache_share.json from the cache folder DIR (one subfolder per target), the rsync exit code RC and
# the folder name FOLDER.
cache_record() {
  python3 - "$OUT/cache_share.json" "$CACHE_SHARE_MODE" "$CACHE_SHARE_URI" "$1" "$2" "$3" "$4" "$5" <<'PY'
import json, pathlib, sys
out, mode, uri, d, rc, folder, start, note = sys.argv[1:]
d = pathlib.Path(d)
targets = {}
if d.is_dir():
  for t in sorted(p for p in d.iterdir() if p.is_dir()):
    files = [f for f in t.rglob('*') if f.is_file()]
    targets[t.name] = {'files': len(files), 'bytes': sum(f.stat().st_size for f in files)}
json.dump({'mode': mode, 'uri': uri, 'rsync_exit_code': int(rc), 'folder': folder or None,
           'local_dir': str(d), 'start_utc': start, 'note': note or None,
           'files': sum(v['files'] for v in targets.values()), 'bytes': sum(v['bytes'] for v in targets.values()),
           'targets': targets}, open(out, 'w'), indent=2)
PY
}
if [ "$CACHE_SHARE_MODE" = "read" ]; then
  : "${CACHE_SHARE_URI:?}" "${CACHE_SHARE_CONFIG:?}"
  T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  DL="$ROOT/data/jax_cache_share"
  DEST="$ROOT/data/jax_cache/${SESSION}_${CACHE_SHARE_CONFIG}"
  rm -rf "$DL"
  mkdir -p "$DL" "$ROOT/data/jax_cache"
  echo ">> [$(date -u +%H:%M:%S)] job: downloading the shared cache $CACHE_SHARE_URI"
  gcloud storage rsync --recursive "$CACHE_SHARE_URI" "$DL" > "$OUT/cache_share_rsync.log" 2>&1
  rc=$?
  FOLDERS=$(find "$DL" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort)
  NF=$(find "$DL" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')
  if [ "$rc" -ne 0 ] || [ "$NF" != 1 ] || [ -z "$FOLDERS" ] || [ -e "$DEST" ]; then
    cache_record "$DL" "$rc" "$(echo $FOLDERS)" "$T0" "not used: rsync exit $rc, $NF entries under the prefix (one cache folder required)"
    echo "!! [$(date -u +%H:%M:%S)] job: the shared cache was not downloaded as one folder (rsync exit $rc, $NF entries); the plan was not run and the VM was not set up (check it by hand)"
    upload_out
    exit 6
  fi
  mv "$DL/$FOLDERS" "$DEST"
  rmdir "$DL"
  cache_record "$DEST" "$rc" "$FOLDERS" "$T0" ""
  echo ">> [$(date -u +%H:%M:%S)] job: shared cache $FOLDERS in $(basename "$DEST") ($(python3 -c "import json; j=json.load(open('$OUT/cache_share.json')); print(j['files'], 'files,', j['bytes'], 'bytes')"))"
fi

bash cloud/vm_af3_setup.sh "$OUT"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "!! [$(date -u +%H:%M:%S)] setup failed with exit code $rc; no AlphaFold3 run started"
  upload_out
  exit "$rc"
fi

echo ">> [$(date -u +%H:%M:%S)] job: running the plan"
python3 harness/run_plan.py --plan "$PLAN" --platform "$PLATFORM" --session "$SESSION" \
  --model_dir "${AF3_WEIGHTS_DIR:-$HOME/af3_weights_run}" ${RESULTS_URI:+--upload_uri "$RESULTS_URI"}
rc=$?
# Derived inputs (frozen input with one seed, MSA included) are large and
# reproducible; each run.json keeps their SHA-256. Not fetched.
find "$OUT" -path '*/work/input_seeds.json' -delete 2> /dev/null || true
if [ "$CACHE_SHARE_MODE" = "write" ]; then
  : "${CACHE_SHARE_URI:?}"
  T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  SRC="$ROOT/data/jax_cache"
  FOLDERS=$(find "$SRC" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; 2> /dev/null | sort)
  if [ -n "$(gcloud storage ls "$CACHE_SHARE_URI/" 2> /dev/null)" ]; then
    cache_record "$SRC/$FOLDERS" 1 "$(echo $FOLDERS)" "$T0" "not uploaded: the prefix already holds objects"
    echo "!! [$(date -u +%H:%M:%S)] job: $CACHE_SHARE_URI already holds objects; the cache was not uploaded"
    [ "$rc" -ne 0 ] || rc=7
  elif [ "$(echo "$FOLDERS" | grep -c .)" != 1 ]; then
    cache_record "$SRC" 1 "$(echo $FOLDERS)" "$T0" "not uploaded: data/jax_cache holds $(echo "$FOLDERS" | grep -c .) folders (one required)"
    echo "!! [$(date -u +%H:%M:%S)] job: data/jax_cache does not hold exactly one cache folder; the cache was not uploaded"
    [ "$rc" -ne 0 ] || rc=7
  else
    echo ">> [$(date -u +%H:%M:%S)] job: uploading the cache $FOLDERS to $CACHE_SHARE_URI"
    gcloud storage rsync --recursive "$SRC" "$CACHE_SHARE_URI" > "$OUT/cache_share_rsync.log" 2>&1
    crc=$?
    cache_record "$SRC/$FOLDERS" "$crc" "$FOLDERS" "$T0" ""
    if [ "$crc" -ne 0 ]; then
      echo "!! [$(date -u +%H:%M:%S)] job: the cache upload failed (exit $crc, cache_share_rsync.log)"
      [ "$rc" -ne 0 ] || rc=7
    fi
  fi
fi
echo ">> [$(date -u +%H:%M:%S)] job: finished, exit code $rc"
upload_out
exit "$rc"
