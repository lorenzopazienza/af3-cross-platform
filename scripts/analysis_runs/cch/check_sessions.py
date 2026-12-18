"""Follow-up 31 (label cch): the complete session of each part of parts A and B, checked against its plan, read-only.
Follow-up 31 fetches its outputs in full, so it keeps this check of its own and is not in
scripts/analysis_runs/fu29_33/check_sessions.py (item j of its row). The smoke parts (cch_gs1_01, cch_gs2_01) are
never listed.

    python3 scripts/analysis_runs/cch/check_sessions.py [--write]

For every part of harness/plans/cch_parts.csv but the smoke parts, every session folder results/af3/<stamp>_l4_<part>
is a candidate (a launch that created no VM leaves only results/af3/.launcher/ and is not one). A candidate is
complete if: final_status.json exists with exit code 0, 1 (a process failed and was recorded) or 7 (the shared cache
could not be uploaded; check 6 of analysis/cch.py reports it); plan_runs.jsonl has exactly the plan's runs
(harness/run_plan.py --describe); each run's runs.jsonl has one line per planned target; every process that exited 0
has every output file locally (FETCH=full: the target's model, confidences, summary confidences, ranking scores and
data.json, and each of the 5 samples' model, confidences and summary confidences); and, for a part of B, the session
holds cache_share.json. A process that did not exit 0 is reported, not dropped: the part is not relaunched for it (item
f of the row), and analysis/cch.py's check 1 records its cause. Exactly one complete session per part is required.
A reading part's session must have started after its writing part's session ended (final_status.json of the writer,
the launch record of the reader).
Prints one line per part and the candidates that are not complete with the reason; --write writes the complete
sessions to scripts/analysis_runs/cch/sessions.txt under its header. Standard library only.
"""
import argparse
import csv
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
AF3 = REPO / 'results' / 'af3'
PARTS = REPO / 'harness' / 'plans' / 'cch_parts.csv'
SESSIONS = REPO / 'scripts' / 'analysis_runs' / 'cch' / 'sessions.txt'
TARGET_FILES = ('_model.cif', '_summary_confidences.json', '_confidences.json', '_ranking_scores.csv', '_data.json')
SAMPLE_FILES = ('_model.cif', '_summary_confidences.json', '_confidences.json')
WRITER = {'cch_gb2_01': 'cch_gb1_01', 'cch_gdb2_01': 'cch_gdb1_01'}


def describe(plan):
  out = subprocess.run([sys.executable, str(REPO / 'harness' / 'run_plan.py'), '--plan', plan, '--platform', 'l4',
                        '--describe'], capture_output=True, text=True, cwd=REPO, check=True)
  return json.loads(out.stdout)


def outputs_local(root, run, target, seed=1):
  base = root / run / target / 'af3_output'
  subs = [p for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
  if len(subs) != 1:
    return f'{run}/{target}: no output folder'
  out, t = subs[0], subs[0].name
  missing = [f'{t}{s}' for s in TARGET_FILES if not (out / f'{t}{s}').is_file()]
  for k in range(5):
    sd = out / f'seed-{seed}_sample-{k}'
    missing += [f'{sd.name}/{t}_{sd.name}{s}' for s in SAMPLE_FILES if not (sd / f'{t}_{sd.name}{s}').is_file()]
  return f'{run}/{target}: missing {", ".join(missing[:4])}' if missing else None


def check(session, d, part):
  """(number of processes, [failed processes]) if complete, else the reason."""
  root = AF3 / session
  try:
    fs = json.loads((root / 'final_status.json').read_text())
  except (OSError, ValueError):
    return 'no final_status.json'
  if fs.get('exit_code') not in (0, 1, 7):
    return f'final_status exit {fs.get("exit_code")}'
  runs = [json.loads(l) for l in (root / 'plan_runs.jsonl').read_text().splitlines() if l.strip()] \
      if (root / 'plan_runs.jsonl').is_file() else []
  if sorted(r['run'] for r in runs) != sorted(r['run'] for r in d['runs']):
    return f'plan_runs.jsonl runs {sorted(r["run"] for r in runs)} != planned {sorted(r["run"] for r in d["runs"])}'
  if 'cache_share' in d and not (root / 'cache_share.json').is_file():
    return 'no cache_share.json'
  n, failed = 0, []
  for r in d['runs']:
    lines = [json.loads(l) for l in (root / r['run'] / 'runs.jsonl').read_text().splitlines() if l.strip()] \
        if (root / r['run'] / 'runs.jsonl').is_file() else []
    if sorted(x['pdb_id'] for x in lines) != sorted(d['targets']):
      return f'{r["run"]}: {len(lines)} processes for {len(d["targets"])} targets'
    for x in lines:
      n += 1
      if x['exit_code'] != 0:
        failed.append(f'{r["run"]}/{x["pdb_id"]} exit {x["exit_code"]} ({x.get("failure")})')
        continue
      bad = outputs_local(root, r['run'], x['pdb_id'])
      if bad:
        return bad
  return n, failed


def record(session, key):
  for d in (AF3 / session, AF3 / '.launcher' / session):
    f = d / 'launch_record.txt'
    if f.is_file():
      vals = [l.split('=', 1)[1].strip() for l in f.read_text().splitlines() if l.startswith(key + '=')]
      if vals:
        return vals[-1]
  return None


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--write', action='store_true')
  args = ap.parse_args()
  parts = [p for p in csv.DictReader(open(PARTS)) if p['row_part'] != 'smoke']
  chosen, bad, total = {}, 0, 0
  for p in parts:
    d = describe(f'harness/plans/cch/{p["part"]}.yaml')
    expected = len(d['runs']) * len(d['targets'])
    cands = sorted(s.name for s in AF3.glob(f'*_l4_{p["part"]}') if s.is_dir())
    ok, notes = [], []
    for s in cands:
      r = check(s, d, p)
      if isinstance(r, tuple) and r[0] == expected:
        ok.append((s, r[1]))
      else:
        notes.append(f'{s}: {r if not isinstance(r, tuple) else f"{r[0]} processes, expected {expected}"}')
    if len(ok) == 1:
      chosen[p['part']] = ok[0][0]
      total += expected
      print(f'{p["part"]:14s} {ok[0][0]}  {expected} processes, outputs local'
            + (f'; not exit 0, recorded: {"; ".join(ok[0][1])}' if ok[0][1] else '')
            + (f'  (not listed: {"; ".join(notes)})' if notes else ''))
    else:
      bad += 1
      print(f'{p["part"]:14s} PROBLEM: {len(ok)} complete sessions; ' + '; '.join(str(n) for n in notes))
  for reader, writer in WRITER.items():
    if reader in chosen and writer in chosen:
      ended = json.loads((AF3 / chosen[writer] / 'final_status.json').read_text()).get('finished_utc') \
          or record(chosen[writer], 'FINISHED_UTC')
      started = record(chosen[reader], 'LAUNCHED_UTC')
      if not ended or not started or started < ended:
        bad += 1
        print(f'{reader:14s} PROBLEM: launched {started}, before or without the end of {writer} ({ended})')
  print(f'>> {len(chosen)} of {len(parts)} parts with exactly one complete session; {total} processes; {bad} problems')
  if args.write and not bad:
    header = [l for l in SESSIONS.read_text().splitlines() if l.startswith('#')] if SESSIONS.is_file() else []
    SESSIONS.write_text('\n'.join(header + [chosen[p['part']] for p in parts]) + '\n')
    print(f'>> written {SESSIONS.relative_to(REPO)}')
  return 1 if bad else 0


if __name__ == '__main__':
  sys.exit(main())
