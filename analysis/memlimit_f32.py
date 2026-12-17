"""Memory limit per chip with the float32 trunk (label mlf, follow-up 33; notes/analysis_plan.md section 10, its
specification row and its analysis row): analysis/memlimit.py's logic, unchanged, on the sessions of label mlf.

    analysis/.venv/bin/python analysis/memlimit_f32.py --sessions scripts/analysis_runs/mlf/sessions.txt \\
        --out results/analysis/mlf_<DATE>

analysis/memlimit.py reads only label memlimit and the arms V5, V6, G and GT, and its outputs of 2026-10-14 are
frozen, so it is not edited; analysis/memlimit_ah.py does the same for the A100 and the H100 and is not edited either.
This module calls memlimit's functions as they are (process_rows, main_study_rows, summary, report, error_memory
through process_rows, and cost.price_for), with the arm list set to the six float32 arms while it runs. The only parts
written here are what those modules hard-code:
  which sessions: the ones listed in --sessions, each of label mlf. Follow-up 33 runs one size per VM (item b of its
    row), so an arm has one session per size, not one session in all. The reading is the registered one: the largest
    size that completed, and the first size that failed in increasing order. A size whose session is missing is
    reported as not run, and the arm's reading stops below it;
  the platform and configuration of each arm (CODE), the float32-trunk arms of follow-ups 13, 14 and 24:
    V5f tpu_xla_fu13_f32 on v5e, V6f tpu_xla_fu13_f32 on v6e, Gf l4_xla_fu13_f32 on l4, GTf l4_triton_fu24_f32 on l4,
    Af a100_xla_fu14_f32 on a100, Hf h100_xla_fu14_f32 on h100;
  the 1,024-token reference process of each arm, read with memlimit.main_study_rows from the analysis that measured
    it (SAMPLES; 7D5C, fresh, r1, seed 1), its source column naming that follow-up. Those analyses wrote the arm in
    the platform column with the codes V5h, V6h, Gh, GTh, Ah and Hh (SAMPLE_CODE), which section 10's rows call V5f,
    V6f, Gf, GTf, Af and Hf; this module reads those codes and writes the section 10 names in every output. The
    configuration of each row is checked against the arm's configuration, so a highest-precision arm of follow-up 11
    or 12 cannot enter by its code.
  the price keys of the codes that analysis/cost.py does not list (the six section 10 names, and V5h, GTh and Hh of
    the reference analyses): added to cost.PRICE_KEY while these functions run and removed afterwards, so cost.py is
    not edited either.
Checks, before anything is computed (the analysis stops if one fails): every listed session exists and has label mlf;
every listed session is one of the six arms; at most one session per (arm, size) and no size listed twice; every
process record has a size; the configuration of every reference row is the arm's.
Prices: memlimit.py's, the on-demand list price of the zone's region (cost.price_for, 'standard'), for every arm,
although Af and Hf run on Spot and V6f on Flex-start, as M6 compares platforms at on-demand prices; the prices paid
are in cloud/prices.csv and in the parts file of the label.
Outputs in --out (a new folder): processes.csv, summary.csv (the columns and format of
results/analysis/memlimit_20261014/summary.csv, with sessions_run beside arm), sizes.csv (one row per planned
(arm, size): run or not run), report.md and inputs.tsv (path and SHA-256 of every file read); run.log is written by
scripts/analysis_runs/mlf/reproduce.sh. If every size of an arm completes, its stopping_size and cause are empty, as
memlimit.summary writes them: the result is "at least the largest size run".
"""
import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import re
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import cost  # noqa: E402
import memlimit  # noqa: E402

LABEL = 'mlf'
ARMS = ['V5f', 'V6f', 'Gf', 'GTf', 'Af', 'Hf']
CODE = {('v5e', 'tpu_xla_fu13_f32'): 'V5f', ('v6e', 'tpu_xla_fu13_f32'): 'V6f', ('l4', 'l4_xla_fu13_f32'): 'Gf',
        ('l4', 'l4_triton_fu24_f32'): 'GTf', ('a100', 'a100_xla_fu14_f32'): 'Af',
        ('h100', 'h100_xla_fu14_f32'): 'Hf'}
CONFIG = {arm: config for (_, config), arm in CODE.items()}
SAMPLE_CODE = {'V5f': 'V5h', 'V6f': 'V6h', 'Gf': 'Gh', 'GTf': 'GTh', 'Af': 'Ah', 'Hf': 'Hh'}
AN = REPO / 'results' / 'analysis'
SAMPLES = {'V5f': AN / 'fu14_20261113b' / 'samples.csv', 'V6f': AN / 'fu13_20261112' / 'samples.csv',
           'Gf': AN / 'fu13_20261112' / 'samples.csv', 'GTf': AN / 'trf_20261204' / 'samples.csv',
           'Af': AN / 'fu14_20261113b' / 'samples.csv', 'Hf': AN / 'fu14_20261113b' / 'samples.csv'}
SOURCE = {'V5f': 'follow-up 14 (7D5C, r1, seed 1)', 'V6f': 'follow-up 13 (7D5C, r1, seed 1)',
          'Gf': 'follow-up 13 (7D5C, r1, seed 1)', 'GTf': 'follow-up 24 (7D5C, r1, seed 1)',
          'Af': 'follow-up 14 (7D5C, r1, seed 1)', 'Hf': 'follow-up 14 (7D5C, r1, seed 1)'}
# The price key of every code these functions see: the section 10 names of the six arms and the three codes of the
# reference analyses that analysis/cost.py does not list (it lists V6h, Gh and Ah).
PRICE_KEY = {'V5f': 'v5e', 'V6f': 'v6e', 'Gf': 'l4', 'GTf': 'l4', 'Af': 'a100', 'Hf': 'h100',
             'V5h': 'v5e', 'GTh': 'l4', 'Hh': 'h100'}
SESSION = re.compile(r'\d{8}T\d{6}Z_(v5e|v6e|l4|a100|h100)_(mlf_[a-z0-9]+_\d{4})$')


@contextlib.contextmanager
def float32_arms(codes=None):
  """memlimit.ARMS set to the float32 arms (or to the codes the reference analyses used) and cost.PRICE_KEY given the
  codes it does not list, while memlimit's functions run, then both restored."""
  saved, saved_keys = memlimit.ARMS, dict(cost.PRICE_KEY)
  memlimit.ARMS = codes or ARMS
  cost.PRICE_KEY.update(PRICE_KEY)
  try:
    yield
  finally:
    memlimit.ARMS = saved
    cost.PRICE_KEY.clear()
    cost.PRICE_KEY.update(saved_keys)


def sha256(path):
  return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def read_sessions(path):
  return [l.split('#')[0].strip() for l in pathlib.Path(path).read_text().splitlines() if l.split('#')[0].strip()]


def session_records(root, sessions, read):
  """memlimit.session_records for the listed sessions of label mlf; raises SystemExit on a failed check."""
  out, seen = [], {}
  for name in sessions:
    m = SESSION.match(name)
    if not m or not (root / name).is_dir():
      raise SystemExit(f'{name}: not an mlf session folder under {root}')
    for sj in sorted((root / name).glob('*/session.json')):
      s = json.loads(sj.read_text())
      read.append(sj)
      if s.get('label') != LABEL:
        raise SystemExit(f'{sj}: label {s.get("label")!r}, not {LABEL}')
      arm = CODE.get((m.group(1), s.get('config_name')))
      if arm is None:
        raise SystemExit(f'{sj}: {m.group(1)} with configuration {s.get("config_name")!r} is not a float32 arm '
                         f'of follow-up 33')
      for rj in sorted(sj.parent.glob('*/run.json')):
        r = json.loads(rj.read_text())
        read.append(rj)
        size = r.get('af3_buckets') or r.get('bucket')
        if not size:
          raise SystemExit(f'{rj}: no size')
        size = int(size[0] if isinstance(size, list) else size)
        if (arm, size) in seen and seen[(arm, size)] != name:
          raise SystemExit(f'more than one session for {arm} at {size} tokens: {seen[(arm, size)]} and {name}')
        seen[(arm, size)] = name
        out.append((name, arm, (s.get('host') or {}).get('gce_zone'), r))
  return out, sorted({a for a, _ in seen}, key=ARMS.index), seen


def reference_rows(prices, arm, read):
  """The 1,024-token reference process of one arm, from the analysis that measured it, with the section 10 arm name."""
  path = pathlib.Path(SAMPLES[arm])
  if not path.is_file():
    return []
  read.append(path)
  code = SAMPLE_CODE[arm]
  with float32_arms([code]):
    rows = [r for r in memlimit.main_study_rows(prices, path) if r['arm'] == code]
  d = pd.read_csv(path, low_memory=False)
  configs = set(d[(d.platform == code) & (d.target == '7D5C')].config)
  if configs and CONFIG[arm] not in configs:
    raise SystemExit(f'{path}: the 7D5C rows of {code} have configurations {sorted(configs)}, not {CONFIG[arm]}')
  return [dict(r, arm=arm, source=SOURCE[arm]) for r in rows]


def process_table(root, sessions, read):
  prices = cost.load_prices()
  records, arms, seen = session_records(root, sessions, read)
  with float32_arms():
    rows = memlimit.process_rows(records, prices)
  for arm in arms:
    rows += reference_rows(prices, arm, read)
  t = pd.DataFrame(rows)
  if t.empty:
    return t, seen
  t['arm'] = pd.Categorical(t.arm, ARMS, ordered=True)
  return t.sort_values(['arm', 'size']).reset_index(drop=True), seen


def sizes_table(seen, planned):
  """One row per planned (arm, size): the session that ran it, or "not run"."""
  rows = []
  for arm in ARMS:
    for size in planned.get(arm, []):
      rows.append({'arm': arm, 'size': size, 'session': seen.get((arm, size), ''),
                   'status': 'run' if (arm, size) in seen else 'not run'})
  return pd.DataFrame(rows)


def planned_sizes(parts_csv):
  """{arm: [size]} from harness/plans/mlf/mlf_parts.csv, the sizes the row plans."""
  out = {}
  p = pathlib.Path(parts_csv)
  if not p.is_file():
    return out
  import csv as _csv
  for r in _csv.DictReader(open(p)):
    out.setdefault(r['arm'], []).append(int(r['size']))
  return {a: sorted(v) for a, v in out.items()}


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--sessions', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--root', default=str(REPO / 'results' / 'af3'))
  ap.add_argument('--parts', default=str(REPO / 'harness' / 'plans' / 'mlf' / 'mlf_parts.csv'))
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  if (out / 'summary.csv').exists():
    raise SystemExit(f'{out}/summary.csv exists; the output folder must be new')
  out.mkdir(parents=True, exist_ok=True)
  read = [pathlib.Path(args.sessions), REPO / 'cloud' / 'prices.csv']
  t, seen = process_table(pathlib.Path(args.root), read_sessions(args.sessions), read)
  planned = planned_sizes(args.parts)
  if planned:
    read.append(pathlib.Path(args.parts))
  with float32_arms():
    s = memlimit.summary(t)
    if len(s):
      s.insert(1, 'sessions_run', [len({v for (a, _), v in seen.items() if a == arm}) for arm in s.arm])
    t.to_csv(out / 'processes.csv', index=False)
    s.to_csv(out / 'summary.csv', index=False)
    memlimit.report(t, s, out)
  sizes = sizes_table(seen, planned)
  sizes.to_csv(out / 'sizes.csv', index=False)
  rep = (out / 'report.md').read_text().replace(
      "Section 10 rows of 2026-10-14. One row per AlphaFold3 process (7D5C, seed 1, padded with --buckets); the 1,024 "
      "rows are the main study's 7D5C process (fresh, r1, seed 1).",
      'Memory limit with the float32 trunk (label mlf, follow-up 33), section 10 rows of 2026-12-17 (specification) '
      'and of its analysis; analysis/memlimit.py\'s logic through analysis/memlimit_f32.py. One row per AlphaFold3 '
      'process (7D5C, seed 1, padded with --buckets, one size per VM); the 1,024 rows are the 7D5C process of '
      'follow-up 13 (V6f, Gf), follow-up 14 (V5f, Af, Hf) and follow-up 24 (GTf) (fresh, r1, seed 1). Prices: on '
      'demand for every arm (Af and Hf ran on Spot, V6f on Flex-start).').replace(
      '\\* main study, bucket 1,024.', '\\* follow-up 13, 14 or 24, bucket 1,024.')
  if len(sizes):
    miss = sizes[sizes.status == 'not run']
    rep += ('\n## Sizes planned and run\n\n' + f'{len(sizes) - len(miss)} of {len(sizes)} planned (arm, size) run'
            + ('.' if miss.empty else '; not run: ' + ', '.join(f'{r.arm} {r.size}' for r in miss.itertuples()) + '.')
            + '\n')
  (out / 'report.md').write_text(rep)
  rel = lambda p: os.path.relpath(os.path.abspath(p), REPO) if os.path.abspath(p).startswith(str(REPO) + os.sep) \
      else pathlib.Path(p).name  # noqa: E731
  pd.DataFrame([{'path': rel(p), 'sha256': sha256(p)} for p in dict.fromkeys(read)]).to_csv(
      out / 'inputs.tsv', sep='\t', index=False)
  print(rep)
  for r in s.itertuples():
    print(f'>> {r.arm}: {r.sessions_run} sessions, {r.sizes_run} sizes run, largest completed '
          f'{r.largest_completed_size}, stopping size '
          f'{r.stopping_size if r.stopping_size == r.stopping_size else "none"} {r.cause}', flush=True)
  return 0


if __name__ == '__main__':
  sys.exit(main())
