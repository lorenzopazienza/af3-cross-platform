"""Follow-ups 29 to 33 (labels pyh, rcd, f32c, mlf): the complete session of each part, checked against its plan,
read-only. One module for the four labels, as analysis/rcn.py is one module for four labels; the checks are follow-up
26's (scripts/analysis_runs/rcc/check_sessions.py), which are follow-up 15's, with the parts of each label.

    python3 scripts/analysis_runs/fu29_33/check_sessions.py --label pyh|rcd|f32c|mlf [--write]
        [--local-full SESSION] [--h-only]

For every part of the label's parts file, every session folder results/af3/<stamp>_<platform>_<part> is a candidate
(a launch that created no VM leaves only results/af3/.launcher/ and is not one). A candidate is complete if:
final_status.json has exit_code 0 and final_upload_complete; plan_runs.jsonl has exactly the plan's runs
(harness/run_plan.py --describe), each with harness exit code 0; each run's runs.jsonl has one line per planned
target, each exit_code 0; each process has its 5 sample mmCIFs and summary confidences locally (the light fetch; no
part of these follow-ups is fetched in full, except follow-up 31's, which this module does not cover); and a wrapper
log in results/af3/.many/ prints "Plan finished: every harness run exited 0" for that session. Exactly one complete
session per part is required.
Label mlf is different, and the row says so: its plans carry stop_rule first_failure and one padding size each, and a
size that fails out of memory is the result of the measurement. For mlf a candidate is complete if final_status.json
has exit_code 0 and final_upload_complete, plan_runs.jsonl holds the plan's one run, and its runs.jsonl holds one line
for 7D5C whose exit_code is 0 with its outputs local, or whose exit_code is not 0 with a recorded failure. The harness
exit code of a stopped run is not required to be 0, and a part with no session at all is reported as not run, because
the arms stop at different sizes and a size above an arm's limit may never be launched.
--h-only accepts a run of follow-up 29 without its A100 arm (Adp), as the row allows.
Prints one line per part and the candidates that are not complete with the reason; --write writes the complete
sessions to scripts/analysis_runs/<label>/sessions.txt under its header. Standard library only.
"""
import argparse
import csv
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
AF3 = REPO / 'results' / 'af3'
FINISHED = 'Plan finished: every harness run exited 0'
# label: (parts file, folder of the plans, arms a run may leave out)
LABELS = {
    'pyh': ('harness/plans/pyh_parts.csv', 'harness/plans/pyh', ('Adp',)),
    'rcd': ('harness/plans/rcd_parts.csv', 'harness/plans/rcd', ()),
    'f32c': ('harness/plans/f32c_parts.csv', 'harness/plans/f32c', ()),
    'mlf': ('harness/plans/mlf/mlf_parts.csv', 'harness/plans/mlf', ()),
}
PLATFORMS = 'l4|a100|h100|v5e|v6e|cpu'


def describe(plan, platform):
  out = subprocess.run([sys.executable, str(REPO / 'harness' / 'run_plan.py'), '--plan', plan, '--platform', platform,
                        '--describe'], capture_output=True, text=True, cwd=REPO, check=True)
  return json.loads(out.stdout)


def plan_finished_logs(label):
  """{session name: wrapper log path} for every wrapper log that prints the finished line for a session."""
  found = {}
  for log in sorted((AF3 / '.many').glob('*/*.log')):
    t = log.read_text(errors='replace')
    if FINISHED in t:
      for s in set(re.findall(rf'\d{{8}}T\d{{6}}Z_(?:{PLATFORMS})_{label}_\w+', t)):
        found.setdefault(s, log)
  return found


def samples_local(root, run, target, seed, local_full=False):
  out = root / run / target / 'af3_output' / target
  cifs = list(out.glob(f'seed-{seed}_sample-*/{target}_seed-{seed}_sample-*_model.cif'))
  sums = list(out.glob(f'seed-{seed}_sample-*/{target}_seed-{seed}_sample-*_summary_confidences.json'))
  if len(cifs) != 5 or len(sums) != 5:
    return f'{run}/{target}: {len(cifs)} mmCIFs, {len(sums)} summary confidences locally'
  if local_full:
    full = [out / f'{target}_data.json', out / f'{target}_confidences.json'] + [
        out / f'seed-{seed}_sample-{k}' / f'{target}_seed-{seed}_sample-{k}_confidences.json' for k in range(5)]
    if not all(f.is_file() for f in full):
      return f'{run}/{target}: not every full output local'
  return None


def check(session, d, finished, local_full=False, upload=True):
  root = AF3 / session
  try:
    fs = json.loads((root / 'final_status.json').read_text())
  except (OSError, ValueError):
    return 'no final_status.json'
  if fs.get('exit_code') != 0 or (not fs.get('final_upload_complete') and upload):
    return f'final_status exit {fs.get("exit_code")}, upload complete {fs.get("final_upload_complete")}'
  runs = [json.loads(l) for l in (root / 'plan_runs.jsonl').read_text().splitlines() if l.strip()] \
      if (root / 'plan_runs.jsonl').is_file() else []
  planned = [r['run'] for r in d['runs']]
  if sorted(r['run'] for r in runs) != sorted(planned):
    return f'plan_runs.jsonl runs {sorted(r["run"] for r in runs)} != planned {sorted(planned)}'
  if any(r.get('harness_exit_code') != 0 for r in runs):
    return 'a harness run did not exit 0'
  n = 0
  for r in d['runs']:
    lines = [json.loads(l) for l in (root / r['run'] / 'runs.jsonl').read_text().splitlines() if l.strip()] \
        if (root / r['run'] / 'runs.jsonl').is_file() else []
    if sorted(x['pdb_id'] for x in lines) != sorted(d['targets']) or any(x['exit_code'] != 0 for x in lines):
      return f'{r["run"]}: {len(lines)} processes, exit codes {sorted({x["exit_code"] for x in lines})}'
    seed = int(re.search(r'_seed(\d+)_', r['run']).group(1))
    for t in d['targets']:
      bad = samples_local(root, r['run'], t, seed, local_full)
      if bad:
        return bad
      n += 1
  if session not in finished:
    return f'no wrapper log prints "{FINISHED}"'
  return n


def check_mlf(session, d, finished):
  """A size that fails out of memory is the result: the process may exit non-zero with a recorded failure."""
  root = AF3 / session
  try:
    fs = json.loads((root / 'final_status.json').read_text())
  except (OSError, ValueError):
    return 'no final_status.json'
  if fs.get('exit_code') != 0 or not fs.get('final_upload_complete'):
    return f'final_status exit {fs.get("exit_code")}, upload complete {fs.get("final_upload_complete")}'
  runs = [json.loads(l) for l in (root / 'plan_runs.jsonl').read_text().splitlines() if l.strip()] \
      if (root / 'plan_runs.jsonl').is_file() else []
  if sorted(r['run'] for r in runs) != sorted(r['run'] for r in d['runs']):
    return f'plan_runs.jsonl runs {sorted(r["run"] for r in runs)} != planned'
  for r in d['runs']:
    lines = [json.loads(l) for l in (root / r['run'] / 'runs.jsonl').read_text().splitlines() if l.strip()] \
        if (root / r['run'] / 'runs.jsonl').is_file() else []
    if [x['pdb_id'] for x in lines] != list(d['targets']):
      return f'{r["run"]}: {len(lines)} processes for {len(d["targets"])} target(s)'
    x = lines[0]
    seed = int(re.search(r'_seed(\d+)_', r['run']).group(1))
    if x['exit_code'] == 0:
      bad = samples_local(root, r['run'], d['targets'][0], seed)
      if bad:
        return bad
      return 'completed'
    if not (x.get('failure') or x.get('failure_detail')):
      return f'{r["run"]}: exit {x["exit_code"]} with no recorded failure'
    return 'failed with a recorded cause'
  return 'no run'


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--label', required=True, choices=sorted(LABELS))
  ap.add_argument('--write', action='store_true')
  ap.add_argument('--h-only', action='store_true', help='follow-up 29 without Adp')
  ap.add_argument('--local-full', action='append', default=[], metavar='SESSION')
  args = ap.parse_args()
  parts_csv, plan_dir, optional = LABELS[args.label]
  sessions_txt = REPO / 'scripts' / 'analysis_runs' / args.label / 'sessions.txt'
  parts = list(csv.DictReader(open(REPO / parts_csv)))
  finished = plan_finished_logs(args.label)
  chosen, bad, total = [], 0, 0
  for p in parts:
    d = describe(f'{plan_dir}/{p["part"]}.yaml', p['platform'])
    expected = len(d['runs']) * len(d['targets'])
    cands = sorted(s.name for s in AF3.glob(f'*_{p["platform"]}_{p["part"]}') if s.is_dir())
    ok, notes = [], []
    for s in cands:
      if args.label == 'mlf':
        r = check_mlf(s, d, finished)
        (ok if r in ('completed', 'failed with a recorded cause') else notes).append(
            (s, r) if r in ('completed', 'failed with a recorded cause') else f'{s}: {r}')
        continue
      r = check(s, d, finished, local_full=s in args.local_full, upload=s not in args.local_full)
      if isinstance(r, int) and r == expected:
        ok.append((s, r))
      else:
        notes.append(f'{s}: {r if not isinstance(r, int) else f"{r} processes, expected {expected}"}')
    if len(ok) == 1:
      chosen.append(ok[0][0])
      total += ok[0][1] if isinstance(ok[0][1], int) else 1
      what = ok[0][1] if args.label == 'mlf' else f'{ok[0][1]}/{expected} processes exit 0, outputs local, plan finished'
      print(f'{p["part"]:18s} {ok[0][0]}  {what}'
            + ('  [final upload incomplete; every output file local, --local-full]'
               if ok[0][0] in args.local_full else '')
            + (f'  (not listed: {"; ".join(notes)})' if notes else ''))
    elif not cands and (args.label == 'mlf' or (p['arm'] in optional and args.h_only)):
      print(f'{p["part"]:18s} not run' + (' (a size above the arm\'s limit, or the arm stopped below it)'
                                          if args.label == 'mlf' else ' (arm left out)'))
    else:
      bad += 1
      print(f'{p["part"]:18s} PROBLEM: {len(ok)} complete sessions; ' + '; '.join(str(n) for n in notes))
  print(f'>> {len(chosen)} of {len(parts)} parts with exactly one complete session; {total} processes; {bad} problems')
  if args.write and not bad:
    header = [l for l in sessions_txt.read_text().splitlines() if l.startswith('#')] if sessions_txt.is_file() else []
    sessions_txt.parent.mkdir(parents=True, exist_ok=True)
    sessions_txt.write_text('\n'.join(header + chosen) + '\n')
    print(f'>> written {sessions_txt.relative_to(REPO)}')
  return 1 if bad else 0


if __name__ == '__main__':
  sys.exit(main())
