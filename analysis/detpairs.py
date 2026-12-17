"""Platform pairs with XLA's deterministic flag (notes/analysis_plan.md section 10, row of 2026-12-17, label detpairs): a
post hoc analysis of frozen outputs, specified after every result of the study was read and before any value of this
analysis was computed. Descriptive, without a reading rule. No run and no cloud resource.

    analysis/.venv/bin/python analysis/detpairs.py --main . --out results/analysis/detpairs_<DATE> \\
        [--replicates 10000] [--seed 2026]

Question: with the deterministic flag on both sides, how often do two GPU types return different predictions?
Data: r1 of the 10 pilot targets, seeds 1 to 5 (50 seed pairs per contrast), XLA attention on every arm.
  with the flag     HW(Ad,Hd), HW(Gd,Ad), HW(Gd,Hd)   Gd main study; Ad and Hd follow-up 14, item b2
  default           HW(A,H), HW(G,A), HW(G,H)         G main study; A follow-up 3; H follow-up 9
The flip statistics are symmetric in the two sides, so HW(A,H) is the registered HW(H,A) and HW(G,H) the registered
HW(H,G), restricted to the 10 targets.
Inputs, relative to --main (per-sample tables, registered seed pairs and session records; no structure file is read):
  results/analysis/main_20261014/primary_v2/samples.csv, contrasts/pairs_seed.csv    G, Gd; RC(G), RC(Gd)
  results/analysis/a100_20261018/samples.csv, pairs_seed.csv, contrasts.csv          A; RC(A), HW(G,A)
  results/analysis/h100_20261104/samples.csv, pairs_seed.csv, contrasts.csv          H; RC(H), HW(H,A), HW(H,G)
  results/analysis/fu14_20261113b/samples.csv, pairs_seed.csv, contrasts.csv         Ad, Hd; RC, DET and pilot rows
  scripts/analysis_runs/detpairs/sessions.txt                                        the 22 sessions of the six arms
  results/freeze/followups2228_20261217/sessions.tsv                                 the sessions of freeze 253f4c40
  results/af3/<session>/ (session.json, setup.json, device_check.txt, pip_freeze.txt, launch_record.txt) and the
  launcher logs                                                                      the confounds
Statistics: the code of the earlier analyses, imported and unchanged. Each side's top-1 is the sample with the highest
ranking score among the seed's 5 (contrasts.top through gtat.tops). Seed pairs and the three flip statistics of section
5 (top-1 flip, success flip, flips that matter) come from gtat.seed_pairs; rates with 95% percentile intervals from the
paired bootstrap over targets from gtat.flip_rates (contrasts.boot_ci, 10,000 replicates, seed 2026, a fresh generator
for every statistic). For a rate with no event, the exact one-sided 95% upper bound on the share of targets with an
event (Clopper-Pearson, rcn.cp_upper) stands beside it.
Checks, in order; 1 to 4 stop the analysis if they fail:
  1 sessions: each arm's rows come from exactly its sessions of sessions.txt, all in the freeze, with one label,
    configuration, attention, machine type and device; every process exits 0; XLA_FLAGS holds
    --xla_gpu_deterministic_ops=true in every process of Gd, Ad and Hd and in no process of G, A and H, and no process
    sets JAX_DEFAULT_MATMUL_PRECISION;
  2 completeness: each arm holds the 10 pilot targets, each with seeds 1 to 5 and exactly 5 scored samples;
  3 registered top-1: each arm's recomputed top-1 and its success equal the registered seed pairs (REGISTERED_SIDES);
  4 method: the same code reproduces the registered flip rows of METHOD_ROWS within 1e-9, and the seed pairs of the
    three default contrasts equal the registered ones on the 10 targets;
  5 (reported) the samples of the 10 targets without an M1 value.
Confounds (reported): sides.csv holds the recorded stack of every session; confounds.csv says, for each contrast, which
recorded items differ between its sides.
Outputs in --out: pairs_seed.csv, rates.csv, checks.csv, sides.csv, confounds.csv, inputs.tsv, report.md.
"""
import argparse
import json
import pathlib
import sys
import types

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import contrasts  # noqa: E402
import followup34 as f34  # noqa: E402
import fu14  # noqa: E402
import gtat  # noqa: E402
import rcn  # noqa: E402
import xvm  # noqa: E402

AN = 'results/analysis'
MAIN, A100, H100, FU14 = (f'{AN}/{d}' for d in ('main_20261014/primary_v2', 'a100_20261018', 'h100_20261104',
                                                'fu14_20261113b'))
SESSIONS = 'scripts/analysis_runs/detpairs/sessions.txt'
FREEZE_SESSIONS = 'results/freeze/followups2228_20261217/sessions.tsv'
TARGETS = 'targets/posebusters_subset.csv'
L4, A100_GPU, H100_GPU = 'NVIDIA L4', 'NVIDIA A100-SXM4-80GB', 'NVIDIA H100 80GB HBM3'
ARMS = {'G': ('main', 'l4_xla', 'g2-standard-8', L4, 'main study'),
        'Gd': ('main', 'l4_xla_det', 'g2-standard-8', L4, 'main study'),
        'A': ('a100', 'a100_xla', 'a2-ultragpu-1g', A100_GPU, 'follow-up 3'),
        'H': ('h100', 'h100_xla', 'a3-highgpu-1g', H100_GPU, 'follow-up 9'),
        'Ad': ('f32', 'a100_xla_det', 'a2-ultragpu-1g', A100_GPU, 'follow-up 14'),
        'Hd': ('f32', 'h100_xla_det', 'a3-highgpu-1g', H100_GPU, 'follow-up 14')}
DET_ARMS = ('Gd', 'Ad', 'Hd')
DET_FLAG = fu14.DET_FLAG
PAIRS = [('Ad', 'Hd', 'with the flag'), ('Gd', 'Ad', 'with the flag'), ('Gd', 'Hd', 'with the flag'),
         ('A', 'H', 'default'), ('G', 'A', 'default'), ('G', 'H', 'default')]
# arm -> [(table of registered seed pairs, contrast, side)]
REGISTERED_SIDES = {'G': [('main_sp', 'RC(G)', 'a')], 'Gd': [('main_sp', 'RC(Gd)', 'a')],
                    'A': [('a100_sp', 'RC(A)', 'a'), ('fu14_sp', 'DET(A)', 'a')],
                    'H': [('h100_sp', 'RC(H)', 'a'), ('fu14_sp', 'DET(H)', 'a')],
                    'Ad': [('fu14_sp', 'RC(Ad)', 'a'), ('fu14_sp', 'DET(A)', 'b')],
                    'Hd': [('fu14_sp', 'RC(Hd)', 'a'), ('fu14_sp', 'DET(H)', 'b')]}
# registered rows that the same code must reproduce: (folder, contrast)
METHOD_ROWS = [('a100', 'HW(G,A)'), ('h100', 'HW(H,A)'), ('h100', 'HW(H,G)'), ('fu14', 'RC(A) pilot'),
               ('fu14', 'RC(H) pilot'), ('fu14', 'DET(A)'), ('fu14', 'DET(H)')]
# default contrast -> (folder, registered contrast, whether its sides are in the other order)
REGISTERED_PAIRS = {('A', 'H'): ('h100', 'HW(H,A)', True), ('G', 'A'): ('a100', 'HW(G,A)', False),
                    ('G', 'H'): ('h100', 'HW(H,G)', True)}
SEEDS = (1, 2, 3, 4, 5)
N_PILOT = 10
TOL = 1e-9
STACK_ITEMS = ['follow_up', 'python', 'image', 'driver', 'kernel', 'packages', 'pip_freeze_sha256', 'code_commit',
               'provisioning', 'session_dates', 'zone']
PLATFORM_ITEMS = ['machine_type', 'host_cpu', 'cpu_count']


def hw(a, b):
  return f'HW({a},{b})'


# ---------------------------------------------------------------- inputs

def arm_sessions(text):
  """{arm: sorted sessions} of sessions.txt ('<arm> <session>' per line)."""
  out = {}
  for line in text.splitlines():
    if line.strip() and not line.startswith('#'):
      arm, session = line.split()
      out.setdefault(arm, []).append(session)
  return {a: sorted(s) for a, s in out.items()}


def load_sources(root):
  """(per-sample rows of the six arms, r1 on the pilot targets; registered tables; session lists; pilot targets;
  input paths)."""
  root = pathlib.Path(root)
  tt = pd.read_csv(root / TARGETS, dtype=str)
  pilot = sorted(tt[tt.pilot == 'yes'].pdb_id)
  frames = [f34.load_samples(root / MAIN / 'samples.csv', ['main']), f34.load_samples(root / A100 / 'samples.csv', ['a100']),
            f34.load_samples(root / H100 / 'samples.csv', ['h100']), fu14.load_f32(root / FU14 / 'samples.csv')]
  d = pd.concat([f[f.condition.isin(ARMS)] for f in frames], ignore_index=True)
  d = d[(d.repetition == 'r1') & d.target.isin(pilot)]
  tables = {'main_sp': pd.read_csv(root / MAIN / 'contrasts' / 'pairs_seed.csv')}
  for name, folder in (('a100', A100), ('h100', H100), ('fu14', FU14)):
    tables[f'{name}_sp'] = pd.read_csv(root / folder / 'pairs_seed.csv')
    tables[f'{name}_con'] = pd.read_csv(root / folder / 'contrasts.csv')
  lists = {'arms': arm_sessions((root / SESSIONS).read_text()),
           'freeze': set(pd.read_csv(root / FREEZE_SESSIONS, sep='\t').session.astype(str))}
  inputs = [f'{MAIN}/samples.csv', f'{MAIN}/contrasts/pairs_seed.csv'] + \
           [f'{f}/{n}.csv' for f in (A100, H100, FU14) for n in ('samples', 'pairs_seed', 'contrasts')] + \
           [SESSIONS, FREEZE_SESSIONS, TARGETS]
  return d, tables, lists, pilot, inputs


def xla_env(session_path, root):
  """xla_env of one run folder's session.json, or None."""
  f = pathlib.Path(root) / session_path / 'session.json'
  return json.loads(f.read_text()).get('xla_env') if f.is_file() else None


# ---------------------------------------------------------------- checks

def check_sessions(d, lists, root):
  """Check 1; raises SystemExit on a failure, returns the check rows."""
  rows = []
  for c, (label, config, machine, device, _) in ARMS.items():
    g = d[d.condition == c]
    if g.empty:
      raise SystemExit(f'check 1: no rows of {c}')
    names = sorted(set(g.session.map(gtat.session_name)))
    if names != lists['arms'].get(c):
      raise SystemExit(f'check 1: {c}: sessions {names} are not those of {SESSIONS} {lists["arms"].get(c)}')
    missing = [n for n in names if n not in lists['freeze']]
    if missing:
      raise SystemExit(f'check 1: {c}: sessions not in the freeze ({FREEZE_SESSIONS}): {missing}')
    for col, want in (('label', label), ('config', config), ('repetition', 'r1'), ('attention', 'xla'),
                      ('machine_type', machine), ('device_kind', device)):
      got = sorted(g[col].astype(str).unique())
      if got != [want]:
        raise SystemExit(f'check 1: {c}: {col} is {got}, expected {want}')
    procs = g.drop_duplicates(['session', 'target', 'seed'])
    if (procs.exit_code != 0).any():
      raise SystemExit(f'check 1: {c}: {int((procs.exit_code != 0).sum())} processes with a nonzero exit code')
    for run in sorted(set(g.session)):
      env = xla_env(run, root)
      if env is None:
        raise SystemExit(f'check 1: {c}: no session.json environment in {run}')
      if (DET_FLAG in str(env.get('XLA_FLAGS', '')).split()) != (c in DET_ARMS):
        raise SystemExit(f'check 1: {c}: XLA_FLAGS of {run} is {env.get("XLA_FLAGS")!r}')
      if 'JAX_DEFAULT_MATMUL_PRECISION' in env:
        raise SystemExit(f'check 1: {c}: {run} sets JAX_DEFAULT_MATMUL_PRECISION')
    rows.append({'check': '1 sessions', 'arm': c,
                 'value': f'pass ({len(names)} sessions, all in the freeze; {config}, {machine}, {device}; '
                          f'{len(procs)} processes exit 0; deterministic flag {"set" if c in DET_ARMS else "not set"})'})
  return rows


def check_complete(ok, pilot):
  """Check 2: each arm holds the 10 pilot targets, seeds 1 to 5, 5 scored samples each."""
  if len(pilot) != N_PILOT:
    raise SystemExit(f'check 2: {len(pilot)} pilot targets, expected {N_PILOT}')
  want = {(t, s) for t in pilot for s in SEEDS}
  for c in ARMS:
    n = ok[ok.condition == c].groupby(['target', 'seed']).agg(k=('sample', 'nunique'), rows=('sample', 'size'),
                                                              scored=('ranking_score', 'count'))
    if set(n.index) != want:
      raise SystemExit(f'check 2: {c}: (target, seed) units differ: {sorted(set(n.index) ^ want)[:5]}')
    bad = n[(n.k != 5) | (n.rows != 5) | (n.scored != 5)]
    if len(bad):
      raise SystemExit(f'check 2: {c}: (target, seed) without exactly 5 scored samples: {list(bad.index[:5])}')
  return [{'check': '2 completeness', 'arm': ', '.join(ARMS),
           'value': f'pass ({N_PILOT} pilot targets, seeds 1 to 5, 5 scored samples per (target, seed), every arm)'}]


def check_registered_top1(top, tables):
  """Check 3: the recomputed top-1 and its success equal the registered seed pairs of each arm."""
  rows = []
  for c, refs in REGISTERED_SIDES.items():
    for src, name, side in refs:
      p = tables[src]
      p = p[(p.contrast == name) & (p.seed_a == p.seed_b)]
      reg = {(r.target, int(r.seed_a)): (int(getattr(r, f'top1_{side}')), bool(getattr(r, f'success_{side}')))
             for r in p.itertuples()}
      bad = sorted(k for k in top[c] if reg.get(k) != top[c][k])
      if bad:
        raise SystemExit(f'check 3: {c}: top-1 or its success differs from side {side.upper()} of {name} on {bad[:5]}')
      rows.append({'check': '3 registered top-1', 'arm': c,
                   'value': f'pass ({len(top[c])} seed units equal side {side.upper()} of {name}, {src.split("_")[0]})'})
  return rows


def check_method(sp, tables, args):
  """Check 4: registered flip rows reproduced; the default seed pairs equal the registered ones."""
  for src, name in METHOD_ROWS:
    con = tables[f'{src}_con']
    if 'targets' in con.columns:
      con = con[con.targets.astype(str).str.startswith('all')]
    reg = con[con.contrast == name].set_index('statistic')
    mine = pd.DataFrame(gtat.flip_rates(tables[f'{src}_sp'], name, args)).set_index('statistic')
    for st in contrasts.FLIP_STATS:
      for col in ('estimate', 'ci_low', 'ci_high'):
        if st not in reg.index or not abs(float(mine.loc[st, col]) - float(reg.loc[st, col])) <= TOL:
          raise SystemExit(f'check 4: the registered {name} {st} row ({src}) is not reproduced ({col})')
  cols = ['top1_a', 'top1_b', 'success_a', 'success_b'] + contrasts.FLIP_STATS
  for (a, b), (src, name, swapped) in REGISTERED_PAIRS.items():
    reg = tables[f'{src}_sp']
    reg = reg[reg.contrast == name]
    if swapped:
      reg = reg.rename(columns={'top1_a': 'top1_b', 'top1_b': 'top1_a', 'success_a': 'success_b',
                                'success_b': 'success_a'})
    mine = sp[sp.contrast == hw(a, b)]
    m = mine.merge(reg, on=['target', 'seed_a', 'seed_b'], suffixes=('', '_reg'), how='left')
    if len(m) != len(mine) or any((m[col].astype(float) != m[f'{col}_reg'].astype(float)).any() for col in cols):
      raise SystemExit(f'check 4: the seed pairs of {hw(a, b)} differ from the registered {name} ({src})')
  return [{'check': '4 method', 'arm': '-',
           'value': f'pass (registered flip rows of {", ".join(n for _, n in METHOD_ROWS)} within {TOL:g}; seed pairs of '
                    f'{", ".join(hw(a, b) for a, b in REGISTERED_PAIRS)} equal the registered ones on the pilot targets)'}]


def m1_check(ok):
  """Check 5 (reported): samples without an M1 value (contrasts.top counts them as no success)."""
  bad = ok[ok.m1_success.isna() | ok.m1_error.notna()]
  return [{'check': '5 samples without M1 (reported)', 'arm': ', '.join(ARMS),
           'value': f'{len(bad)} of {len(ok)}' + (f': {", ".join(sorted(set(bad.target)))}' if len(bad) else '')}]


# ---------------------------------------------------------------- confounds

def side_record(arm, session, root):
  """The recorded stack of one session (xvm.stack_of) with the host and the launch record."""
  af3 = pathlib.Path(root) / 'results' / 'af3'
  d = af3 / session
  st = xvm.stack_of(session, af3)
  sj = next(iter(sorted(d.glob('*_fresh/session.json'))), None)
  host = (json.loads(sj.read_text()).get('host') or {}) if sj is not None else {}
  rec = {}
  lr = d / 'launch_record.txt'
  for line in lr.read_text(errors='replace').splitlines() if lr.is_file() else []:
    k, _, v = line.partition('=')
    rec[k] = v          # a key written again (ZONE once the VM exists) keeps its last value
  return {'arm': arm, 'session': session, 'follow_up': ARMS[arm][4], 'python': st['python'], 'image': st['image'],
          'driver': st['driver'], 'kernel': st['kernel'], 'packages': st['packages'],
          'pip_freeze_sha256': st['pip_freeze_sha256'], 'code_commit': (rec.get('COMMIT') or '')[:7] or None,
          'provisioning': rec.get('PROVISIONING'), 'session_dates': f'{session[:4]}-{session[4:6]}-{session[6:8]}',
          'zone': rec.get('ZONE') or host.get('gce_zone'), 'machine_type': host.get('gce_machine_type'),
          'host_cpu': host.get('cpu'), 'cpu_count': host.get('cpu_count')}


def values(sides, arm, item):
  return sorted({str(v) if v is not None and v == v else 'not recorded' for v in sides[sides.arm == arm][item]})


def confounds(sides):
  """For each contrast and recorded item, the values of both sides and whether they are the same."""
  rows = []
  for a, b, kind in PAIRS:
    for group, items in (('stack and run', STACK_ITEMS), ('platform', PLATFORM_ITEMS)):
      for item in items:
        va, vb = values(sides, a, item), values(sides, b, item)
        state = 'not recorded' if 'not recorded' in va + vb else ('same' if va == vb else 'differs')
        rows.append({'contrast': hw(a, b), 'flag': kind, 'group': group, 'item': item, 'state': state,
                     'side_a': '; '.join(va), 'side_b': '; '.join(vb)})
  return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics and report

def analyse(top, args):
  sp = pd.concat([gtat.seed_pairs(top, hw(a, b), a, b) for a, b, _ in PAIRS], ignore_index=True)
  rates = []
  for a, b, kind in PAIRS:
    for r in gtat.flip_rates(sp, hw(a, b), args):
      rates.append({'flag': kind, **r, 'upper_bound_95_one_sided_targets':
                    rcn.cp_upper(0, r['n_targets']) if r['events'] == 0 else float('nan')})
  return sp, pd.DataFrame(rates)


def report(sp, rates, chk, conf, args):
  pct = gtat.pct
  L = ['# Platform pairs with the deterministic flag (label detpairs)', '',
       'Post hoc analysis of frozen outputs (notes/analysis_plan.md section 10, row of 2026-12-17). r1 of the 10 pilot '
       'targets, seeds 1 to 5, XLA attention. Rates in %, 95% percentile intervals from the paired bootstrap over targets '
       f'({args.replicates} replicates, seed {args.seed}). Descriptive, without a reading rule.', '',
       '## Checks', ''] + [f'- {c["check"]} ({c["arm"]}): {c["value"]}' for c in chk]
  L += ['', '## Flip rates', '', '| contrast | flag | statistic | pairs | targets | events | targets with one | '
        'rate % [CI] | exact one-sided 95% upper bound, targets % |', '|---|---|---|---|---|---|---|---|---|']
  for r in rates.to_dict('records'):
    bound = r['upper_bound_95_one_sided_targets']
    L.append(f'| {r["contrast"]} | {r["flag"]} | {r["statistic"]} | {r["n"]} | {r["n_targets"]} | {r["events"]} | '
             f'{r["targets_with_event"]} | {pct(r["estimate"])} [{pct(r["ci_low"])}, {pct(r["ci_high"])}] | '
             f'{pct(bound) if bound == bound else "-"} |')
  L += ['', '## Events', '', '| contrast | target | seed | top-1 A, B | success A, B | success flip |', '|---|---|---|---|---|---|']
  for r in sp[sp.flip_top1 | sp.flip_success].itertuples():
    L.append(f'| {r.contrast} | {r.target} | {r.seed_a} | {r.top1_a}, {r.top1_b} | {"yes" if r.success_a else "no"}, '
             f'{"yes" if r.success_b else "no"} | {"yes" if r.flip_success else "no"} |')
  L += ['', '## What differs between the sides', '', '| contrast | item | state | side A | side B |', '|---|---|---|---|---|']
  short = lambda s: s if len(s) <= 120 else s[:117] + '...'  # noqa: E731
  for r in conf.itertuples():
    if r.state == 'same' and r.item in ('packages', 'pip_freeze_sha256'):
      L.append(f'| {r.contrast} | {r.item} | same | | |')
    else:
      L.append(f'| {r.contrast} | {r.item} | {r.state} | {short(r.side_a)} | {short(r.side_b)} |')
  return '\n'.join(L) + '\n'


def run(d, tables, lists, pilot, root, out, args, inputs=()):
  out = pathlib.Path(out)
  out.mkdir(parents=True, exist_ok=True)
  chk = check_sessions(d, lists, root)
  ok = f34.union(d)
  chk += check_complete(ok, pilot)
  top = {c: gtat.tops(ok, c) for c in ARMS}
  chk += check_registered_top1(top, tables)
  sp, rates = analyse(top, args)
  chk += check_method(sp, tables, args)
  chk += m1_check(ok)
  sides = pd.DataFrame([side_record(a, s, root) for a in ARMS for s in lists['arms'][a]])
  conf = confounds(sides)
  for name, df in (('pairs_seed', sp), ('rates', rates), ('checks', pd.DataFrame(chk)), ('sides', sides),
                   ('confounds', conf)):
    df.to_csv(out / f'{name}.csv', index=False)
  (out / 'inputs.tsv').write_text(''.join(f'{p}\t{gtat.sha256(pathlib.Path(root) / p)}\n' for p in inputs))
  (out / 'report.md').write_text(report(sp, rates, chk, conf, args))
  return sp, rates, chk, conf


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--main', default='.', help='the checkout that holds results/')
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  if (out / 'rates.csv').exists():
    raise SystemExit(f'{out}/rates.csv exists; the output folder must be new')
  d, tables, lists, pilot, inputs = load_sources(args.main)
  run(d, tables, lists, pilot, args.main, out, types.SimpleNamespace(replicates=args.replicates, seed=args.seed), inputs)
  print((out / 'report.md').read_text())
  print(f'wrote {out}')


if __name__ == '__main__':
  main()
