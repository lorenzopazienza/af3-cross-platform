#!/bin/bash
# Follow-ups 29 to 33 (labels pyh, rcd, cch, f32c, mlf): the LAUNCHER of each wrapper (cloud/af3_run_many.sh runs it as
# "bash $LAUNCHER" with the part's settings in the environment), as scripts/monitor/fu28_guarded_launch.sh is for
# follow-up 28. Before each part it applies the stop rule of the specification row (item g):
# scripts/monitor/fu29_33_budget.py guard $PLAN. GO: it becomes cloud/af3_run.sh (exec, same PID, so the wrapper
# follows it as usual). NO GO: no VM is created; it appends the reason to results/<label>_cap_stop.txt when the cap,
# the date or the deadline is the reason (the balance rule writes results/fu29_33_balance_stop.txt itself), touches
# STOP in the wrapper's run folder so that it starts no further part (running parts go on), and exits 3. Each decision
# is appended to results/<label>_guard.tsv. Changes nothing in cloud/.
set -u
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
: "${PLAN:?PLAN is set by cloud/af3_run_many.sh}"
LABEL=$(basename "$PLAN" .yaml | sed -E 's/^(pyh|rcd|cch|f32c|mlf)_.*/\1/')
case "$LABEL" in pyh | rcd | cch | f32c | mlf) ;;
  *) echo "[fu29_33 guard] NO GO: $PLAN is not a part of follow-ups 29 to 33" >&2; exit 3 ;; esac
MARKER="${FU29_33_MARKER:-results/${LABEL}_cap_stop.txt}"
LOG="${FU29_33_GUARD_LOG:-results/${LABEL}_guard.tsv}"
OUT=$(python3 scripts/monitor/fu29_33_budget.py guard "$PLAN" 2>&1)
RC=$?
echo "$OUT" | sed "s/^/[$LABEL guard] /"
LAST=$(echo "$OUT" | tail -1)
printf '%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PLAN" "$LAST" >> "$LOG"
if [ "$RC" = 0 ]; then
  exec bash "${FU29_33_LAUNCHER:-cloud/af3_run.sh}"
fi
case "$LAST" in
  *"projected spend"* | *"launch after"* | *"cannot finish by"* | *"is not a part of follow-ups"*)
    printf '%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PLAN" "$LAST" >> "$MARKER" ;;
esac
# The wrapper's run folder: the newest results/af3/.many/<RUN_ID>/ whose part folder for this plan is running.
NAME=$(basename "$PLAN" .yaml | tr 'A-Z' 'a-z' | tr -c 'a-z0-9_\n-' '-')
sleep "${FU29_33_GUARD_SLEEP:-2}"
for d in $(ls -1d results/af3/.many/*/ 2> /dev/null | sort -r); do
  if [ "$(cat "${d}parts/${PLATFORM:-l4}_${NAME}/status" 2> /dev/null)" = running ]; then
    touch "${d}STOP"
    echo "[$LABEL guard] NO GO: no VM created; ${d}STOP written (no further part starts)"
    exit 3
  fi
done
echo "[$LABEL guard] NO GO: no VM created; the wrapper's run folder was not found (stop it by hand)"
exit 3
