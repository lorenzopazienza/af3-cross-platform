"""Follow-up 23 (label feh): the complete session of the featurise-only part, checked against its plan, read-only.

    python3 scripts/analysis_runs/feh/check_sessions.py [--write]

For the part of harness/plans/feh_parts.csv, every session folder results/af3/<stamp>_cpu_<part> is a candidate. A
candidate is complete if: final_status.json has exit_code 0 and final_upload_complete; plan_runs.jsonl has one line per
planned target (harness/run_plan.py --describe), each exit_code 0 and not timed out; each target has
featurise/<target>/features.jsonl with one line per planned seed, none with an error, and its arrays
(featurise/<target>/arrays/seed-<S>.npz); featurise/host.json and ccd.json exist; and a wrapper log in
results/af3/.many/ prints "Plan finished: every harness run exited 0" for that session. Exactly one complete session
is required. --write writes it to scripts/analysis_runs/feh/sessions.txt under its header. Standard library only.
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
SESSIONS = REPO / 'scripts' / 'analysis_runs' / 'feh' / 'sessions.txt'
FINISHED = 'Plan finished: every harness run exited 0'


def describe(plan):
  out = subprocess.run([sys.executable, str(REPO / 'harness' / 'run_plan.py'), '--plan', plan, '--platform', 'cpu',
                        '--describe'], capture_output=True, text=True, cwd=REPO, check=True)
  return json.loads(out.stdout)


def finished_logs():
  found = set()
  for log in sorted((AF3 / '.many').glob('*/*.log')):
    t = log.read_text(errors='replace')
    if FINISHED in t:
      found |= set(re.findall(r'\d{8}T\d{6}Z_cpu_feh_\w+_\d\d', t))
  return found


def check(session, d, finished):
  root = AF3 / session
  try:
    fs = json.loads((root / 'final_status.json').read_text())
  except (OSError, ValueError):
    return 'no final_status.json'
  if fs.get('exit_code') != 0 or not fs.get('final_upload_complete'):
    return f'final_status exit {fs.get("exit_code")}, upload complete {fs.get("final_upload_complete")}'
  runs = [json.loads(l) for l in (root / 'plan_runs.jsonl').read_text().splitlines() if l.strip()] \
      if (root / 'plan_runs.jsonl').is_file() else []
  if sorted(r.get('target') for r in runs) != sorted(d['targets']):
    return f'plan_runs.jsonl has {len(runs)} targets, planned {len(d["targets"])}'
  if any(r.get('exit_code') != 0 or r.get('timed_out') for r in runs):
    return 'a featurisation process did not exit 0'
  if not (root / 'featurise' / 'host.json').is_file() or not (root / 'ccd.json').is_file():
    return 'host.json or ccd.json missing'
  for t in d['targets']:
    f = root / 'featurise' / t / 'features.jsonl'
    lines = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.is_file() else []
    if sorted(x['seed'] for x in lines) != sorted(d['seeds']) or any(x.get('error') for x in lines):
      return f'{t}: features of seeds {sorted(x["seed"] for x in lines)}, planned {d["seeds"]}'
    if not all((root / 'featurise' / t / 'arrays' / f'seed-{s}.npz').is_file() for s in d['seeds']):
      return f'{t}: arrays not local'
  if session not in finished:
    return f'no wrapper log prints "{FINISHED}"'
  return len(d['targets'])


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--write', action='store_true')
  args = ap.parse_args()
  parts = list(csv.DictReader(open(REPO / 'harness' / 'plans' / 'feh_parts.csv')))
  finished = finished_logs()
  chosen, bad = [], 0
  for p in parts:
    d = describe(f'harness/plans/feh/{p["part"]}.yaml')
    cands = sorted(s.name for s in AF3.glob(f'*_cpu_{p["part"]}') if s.is_dir())
    ok, notes = [], []
    for s in cands:
      r = check(s, d, finished)
      (ok if r == len(d['targets']) else notes).append(s if r == len(d['targets']) else f'{s}: {r}')
    if len(ok) == 1:
      chosen.append(ok[0])
      print(f'{p["part"]:14s} {ok[0]}  {len(d["targets"])} targets, every seed featurised, plan finished'
            + (f'  (not listed: {"; ".join(notes)})' if notes else ''))
    else:
      bad += 1
      print(f'{p["part"]:14s} PROBLEM: {len(ok)} complete sessions; ' + '; '.join(notes))
  print(f'>> {len(chosen)} of {len(parts)} parts with exactly one complete session; {bad} problems')
  if args.write and not bad:
    header = [l for l in SESSIONS.read_text().splitlines() if l.startswith('#')]
    SESSIONS.write_text('\n'.join(header + chosen) + '\n')
    print(f'>> written {SESSIONS.relative_to(REPO)}')
  return 1 if bad else 0


if __name__ == '__main__':
  sys.exit(main())
