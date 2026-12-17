"""Follow-up 29, the Python patch release on the H100 and the A100 with xla attention (label pyh;
notes/analysis_plan.md section 10, row "Follow-up experiment 29").

    analysis/.venv/bin/python analysis/pyh.py --samples <collect.py samples.csv of the pyh sessions> --out DIR
        [--fu14 results/analysis/fu14_20261113b] [--h-only]

Sibling of analysis/pyv.py (follow-up 28, the same question on the Triton arms), whose helpers it uses unchanged
(job_python, python_rows, changed_targets, bound_row, UV_BUILDS) and whose rules it follows. What differs: the arms
are Hdp (h100_xla_det) and Adp (a100_xla_det), xla attention instead of Triton; the references are Hd and Ad of
follow-up 14, which ran the 10 pilot targets with seeds 1 to 5 and whose r2 repeated r1 on the same VM; and the plan
pins CPython 3.12.15 with the uv release the references installed (0.13.8), so only the CPython patch release changes.
Follow-up 28 had to change the uv release as well, and attributed its 14 differing (target, seed) on the A100 to the
Python install of the day and not to the patch release alone; this follow-up removes that confound.
Conditions, from each process's configuration (collect.py unchanged): pyh h100_xla_det -> Hdp (part A),
a100_xla_det -> Adp (part A). References, from the follow-up 14 analysis folder (--fu14, its samples.csv): Hd r1 and
r2, Ad r1 and r2. Hdp repeats Hd r1 and Adp repeats Ad r1, part by part.
Checks (item c), before anything is compared; the analysis stops if 1 or 2 fails:
  1 every process of the pyh sessions exits 0 or its failure is recorded;
  2 one machine type per condition (2), the reference arm's (2b: a3-highgpu-1g, a2-ultragpu-1g);
  3 completeness: Hdp and Adp, and the references Hd r1 and r2 and Ad r1 and r2, the 10 pilot targets, seeds 1 to 5;
  4 settings: the configuration, --xla_gpu_deterministic_ops=true as a word of XLA_FLAGS, xla attention, the device
    and Python 3.12.15 (session.json probe) in every process (4a); python_install.json of every pyh session: the
    plan's uv release installed, Python 3.12.15, the upload time, the build requirements (4b, reported); the uv
    release and CPython of every new and reference session from its job.log, with the CPython build that uv release
    lists (pyv.UV_BUILDS), reported (4c); every session's stack against the reference arm's r1 sessions (4d,
    xvm.check_stack), any difference listed (the CPython patch release and the image are expected); reported;
  5 every pyh VM name differs from the r1 VM name of the same target in the reference arm; reported.
Readings (item e), for each arm X with reference R (Hdp: Hd; Adp: Ad):
  (0) R r2 against R r1 (the recompilation of follow-up 14) is recomputed from the reference samples; the reading of X
      holds only if every (target, seed) of R r2 is identical to R r1. Follow-up 14 recorded 50 of 50 identical for
      both arms and RC(Hd) and RC(Ad) at 0.0%; the recomputation is the check, not a new result;
  (1) X against R r1, the files of the light fetch with the mmCIF timestamp masked (xvm.light_identity); a (target,
      seed) with files missing on a side is not identical;
  (2) if (0) holds and every (target, seed) of X is identical: "the Python patch release did not change the output on
      the H100" (the A100); if (0) holds and some differ: the number of (target, seed) that differ, PY(R) = R r1
      against X r1 (the three flip statistics with section 5's target-clustered bootstrap, 10,000 replicates, seed
      2026), and the targets with a change; if (0) fails: "not attributable to the Python patch release";
  (3) the targets with a change and the exact one-sided 95% upper bound (Clopper-Pearson, rcn.cp_upper) on the share
      of targets with a change. With 10 targets and no change the bound is 25.9%: the references exist on the pilot
      targets only, so the bound cannot be tighter, and the row states it before the run.
Descriptive: the cost of X to R r1, the ratio of the median process wall time, compile time and compiled memory.
Outputs in --out: checks.csv, checks_detail.csv, python.csv, stack.csv, vm_names.csv, completeness.csv, identity.csv,
identity_detail.csv, bound.csv, contrasts.csv, pairs_seed.csv, pairs_sample.csv, counts.csv, cost.csv, report.md.
"""
import argparse
import pathlib
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import aut  # noqa: E402
import contrasts  # noqa: E402
import followup34 as f34  # noqa: E402
import fu13  # noqa: E402
import fu14  # noqa: E402
import pyv  # noqa: E402
import rcn  # noqa: E402
import xvm  # noqa: E402

AN = REPO / 'results' / 'analysis'
SEEDS = [1, 2, 3, 4, 5]
LABEL = 'pyh'
REF_LABEL = 'f32'                      # the label of the follow-up 14 sessions
CONFIG = {'h100_xla_det': 'Hdp', 'a100_xla_det': 'Adp'}
REF_CONFIG = {'h100_xla_det': 'Hd', 'a100_xla_det': 'Ad'}
REF = {'Hdp': 'Hd', 'Adp': 'Ad'}
CHIP = {'Hdp': 'H100', 'Adp': 'A100'}
DEVICE = {'Hdp': 'NVIDIA H100 80GB HBM3', 'Adp': 'NVIDIA A100-SXM4-80GB'}
MACHINE = {'Hdp': 'a3-highgpu-1g', 'Adp': 'a2-ultragpu-1g'}
PART = {'Hdp': 'A', 'Adp': 'A', 'Hd': 'A', 'Ad': 'A'}
PIN = {'Hdp': ('0.13.8', '3.12.15'), 'Adp': ('0.13.8', '3.12.15')}
EXCLUDE_NEWER = '2026-11-13T12:00:00Z'
FLAG = '--xla_gpu_deterministic_ops=true'
NOT_CHANGED = 'the Python patch release did not change the output on the {chip}'
CHANGED = 'the Python patch release changed the output on the {chip}'
NO_RECOMPILATION = '{x}: no reading, because {ref} r2 is not in the reference samples and rule e0 cannot be checked'
NOT_ATTRIBUTABLE = ('not attributable to the Python patch release: the recompilation of {ref} on the {chip} was not '
                    'bit-identical')


def specs(conds):
  return [(f'PY({REF[x]})', 'DET', (REF[x], 'r1'), (x, 'r1'), False) for x in conds]


# ---------------------------------------------------------------- loading

def load_pyh(path, h_only=False, root=REPO):
  d = pd.read_csv(path, low_memory=False)
  d = d[(d.label == LABEL) & (d.num_recycles == 10) & (d.num_diffusion_samples == 5)].copy()
  d, note = rcn.repair_sessions(d, root)
  if note:
    print(f'>> {note}', flush=True)
  d['condition'] = d.config.map(CONFIG)
  if d.condition.isna().any():
    raise SystemExit(f'sessions of label {LABEL} with configurations not of follow-up 29: '
                     f'{sorted(set(d[d.condition.isna()].config))}')
  if not (d.repetition == 'r1').all():
    raise SystemExit(f'{LABEL} processes with repetitions other than r1: {sorted(set(d.repetition) - {"r1"})}')
  return d[d.condition == 'Hdp'] if h_only else d


def load_reference(args):
  """Hd r1 and r2 and Ad r1 and r2, the deterministic-flag arms of follow-up 14."""
  r = rcn.read_optional(pathlib.Path(args.fu14) / 'samples.csv')
  if r is None:
    return pd.DataFrame()
  r = r[(r.label == REF_LABEL) & r.config.isin(REF_CONFIG) & r.repetition.isin(['r1', 'r2'])
        & (r.num_recycles == 10) & (r.num_diffusion_samples == 5)].copy()
  r['condition'] = r.config.map(REF_CONFIG)
  return r


def pilot_targets(path):
  m = pd.read_csv(path, dtype=str)
  return sorted(m[m.pilot == 'yes'].pdb_id)


# ---------------------------------------------------------------- checks

def check_machine_ref(d):
  rows = []
  for c, g in d.groupby('condition'):
    types = sorted(g.machine_type.dropna().astype(str).unique())
    rows.append({'check': '2b the machine type is the reference arm\'s', 'condition': c, 'value': ', '.join(types),
                 'detail': 'pass' if types == [MACHINE[c]] else f'FAIL: expected {MACHINE[c]}'})
  return rows


def want_settings(r, sj, settings):
  _, env = settings
  flags = str(env.get('XLA_FLAGS', '')).split()
  att = (sj.get('config') or {}).get('flash_attention_implementation')
  py = (sj.get('probe') or {}).get('python')
  c = r['condition']
  ok = (r.get('config') in CONFIG and CONFIG[r['config']] == c and FLAG in flags and att == 'xla'
        and str(r.get('attention')) == 'xla' and r.get('device_kind') == DEVICE[c] and py == PIN[c][1])
  return ok, (f'config {r.get("config")}, XLA_FLAGS {env.get("XLA_FLAGS")}, attention {att}/{r.get("attention")}, '
              f'device {r.get("device_kind")}, Python {py}')


def check_settings(d, root=REPO):
  return rcn.check_process(d, '4a the configuration, the flag, xla attention, the device and Python 3.12.15 in '
                           'every process', want_settings, root)


def check_python(py, conds):
  """4b: every pyh session's python_install.json and job.log name the plan's uv release and Python 3.12.15 and the
  upload time; 4c: the reference sessions' uv release and CPython, reported."""
  rows = []
  for c in conds:
    g = py[py.condition == c]
    uv, ver = PIN[c]
    bad = g[~((g.uv == uv) & (g.cpython == ver) & g.pi_uv_version.astype(str).str.startswith(f'uv {uv} ')
              & (g.pi_python_version == ver) & (g.pi_exclude_newer == EXCLUDE_NEWER))]
    rows.append({'check': '4b the plan\'s Python install in every session (python_install.json, job.log)',
                 'condition': c, 'value': f'{len(g) - len(bad)}/{len(g)} sessions: uv {uv}, CPython {ver}, build '
                 f'{pyv.UV_BUILDS.get(uv, {}).get(ver, "unknown")}, build requirements before {EXCLUDE_NEWER}',
                 'detail': 'pass' if bad.empty and len(g) else 'reported: ' + '; '.join(bad.session)[:250]})
  for c in sorted(set(py.condition) - set(conds)):
    g = py[py.condition == c]
    seen = sorted({f'uv {r.uv}, CPython {r.cpython} (build {r.cpython_build})' for r in g.itertuples()})
    rows.append({'check': '4c uv release and CPython of the reference sessions (job.log)', 'condition': c,
                 'value': f'{len(g)} sessions', 'detail': 'reported: ' + '; '.join(seen)})
  return rows


def check_uv_lists_both_releases(conds):
  """4e: the pinned uv release lists a build for Python 3.12.15 and for the 3.12.16 of the references, so the plan
  changes the patch release and not the uv release (pyv.UV_BUILDS)."""
  rows = []
  for c in conds:
    uv = PIN[c][0]
    builds = pyv.UV_BUILDS.get(uv, {})
    ok = '3.12.15' in builds and '3.12.16' in builds
    rows.append({'check': '4e the pinned uv release lists both patch releases (uv download list)', 'condition': c,
                 'value': f'uv {uv}: ' + ', '.join(f'{k} build {v}' for k, v in sorted(builds.items())),
                 'detail': 'pass' if ok else f'FAIL: uv {uv} does not list both 3.12.15 and 3.12.16'})
  return rows


# ---------------------------------------------------------------- readings

def statement(x, ref_ok, ident):
  chip, ref = CHIP[x], REF[x]
  if not ident['units']:
    return f'{x}: not run'
  if ref_ok is None:
    return NO_RECOMPILATION.format(x=x, ref=ref)
  if not ref_ok:
    return NOT_ATTRIBUTABLE.format(ref=ref, chip=chip)
  if ident['identical'] == ident['units']:
    return NOT_CHANGED.format(chip=chip)
  return (CHANGED.format(chip=chip) + f': {ident["units"] - ident["identical"]} of {ident["units"]} (target, seed) '
          'differ or lack files')


# ---------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--samples', required=True)
  ap.add_argument('--fu14', default=str(AN / 'fu14_20261113b'))
  ap.add_argument('--manifest', default=str(REPO / 'inputs' / 'manifest.csv'))
  ap.add_argument('--h-only', action='store_true', help='Adp not run: analyse Hdp only')
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  targets = pilot_targets(args.manifest)

  d = load_pyh(args.samples, args.h_only)
  conds = [c for c in ('Hdp', 'Adp') if (d.condition == c).any()]
  chk = fu13.check_exit(d) + fu13.check_machine(d) + check_machine_ref(d)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  if any(r['detail'] != 'pass' for r in chk):
    raise SystemExit('check 1 or 2 failed (checks.csv); nothing is compared')
  ref = load_reference(args)
  okall = f34.union(d, ref) if len(ref) else f34.sample_rows(d)
  comp = rcn.planned_completeness(okall, [(c, rep, s, targets) for c, rep in
                                          (('Hdp', 'r1'), ('Adp', 'r1'), ('Hd', 'r1'), ('Hd', 'r2'), ('Ad', 'r1'),
                                           ('Ad', 'r2')) for s in SEEDS])
  comp['part'] = comp.condition.map(PART)
  s4, det4 = check_settings(d)
  new_s = {c: [xvm.session_name(s) for s in d[d.condition == c].session] for c in conds}
  ref_s = {c: [xvm.session_name(s) for s in ref[(ref.condition == REF[c]) & (ref.repetition == 'r1')].session]
           for c in conds} if len(ref) else {}
  py = pyv.python_rows({**new_s, **{REF[c]: v for c, v in ref_s.items()}})
  s4bc = check_python(py, conds) + check_uv_lists_both_releases(conds)
  s4d, stack = xvm.check_stack(new_s, ref_s, '4d stack of every session against the reference arm\'s r1 sessions')
  ref_r1 = ref[ref.repetition == 'r1'].assign(condition=lambda x: x.condition.map({v: k for k, v in REF.items()})) \
      if len(ref) else ref
  s5, vms = rcn.vm_check(d, ref_r1, f'5 every {LABEL} VM differs from the reference arm\'s r1 VMs of its target') \
      if len(ref_r1) else ([], pd.DataFrame())
  chk += s4 + s4bc + s4d + s5

  ident, idet, bounds, readings, ref_ok = [], [], [], {}, {}
  for x in conds:
    r = REF[x]
    s0, d0 = xvm.light_identity(okall, (r, 'r1'), (r, 'r2'), f'rule e0: {r} r2 against {r} r1 (follow-up 14)',
                                seeds=SEEDS)
    ref_ok[x] = None if not s0['units'] else s0['identical'] == s0['units']
    s1, d1 = xvm.light_identity(okall, (r, 'r1'), (x, 'r1'), f'rule e1: {x} against {r} r1 (light-fetch files)',
                                seeds=SEEDS)
    readings[x] = statement(x, ref_ok[x], s1)
    ident += [{**s0, 'arm': x, 'rule': 'e0'}, {**s1, 'arm': x, 'rule': 'e1', 'reading': readings[x]}]
    idet += d0 + d1
    if s1['units']:
      bounds.append(pyv.bound_row(x, d1))
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  pd.DataFrame(det4).to_csv(out / 'checks_detail.csv', index=False)

  sp, sm, cons, counts = f34.build(okall, specs(conds))
  con = contrasts.summarize(sp, sm, cons, args) if len(sp) else pd.DataFrame()
  proc = fu14.processes(okall[okall.repetition == 'r1'])
  proc = proc[proc.condition.isin(conds + [REF[x] for x in conds])]
  cst = fu13.cost(proc, [(x, REF[x]) for x in conds]) if len(proc) else pd.DataFrame()
  if len(cst):
    cst = cst.merge(pd.concat([aut.compile_cost(proc, x, REF[x]) for x in conds], ignore_index=True),
                    on=['new', 'reference', 'bucket'], how='left')
  outputs = {'python': py, 'stack': stack, 'vm_names': vms, 'completeness': comp, 'identity': pd.DataFrame(ident),
             'identity_detail': pd.DataFrame(idet), 'bound': pd.DataFrame(bounds), 'contrasts': con,
             'pairs_seed': sp, 'pairs_sample': sm, 'counts': counts, 'cost': cst}
  for name, df in outputs.items():
    df.to_csv(out / f'{name}.csv', index=False)
  (out / 'report.md').write_text(report(chk, comp, ident, bounds, con, cst, py, readings, conds))
  print((out / 'report.md').read_text())
  return 0


def report(chk, comp, ident, bounds, con, cst, py, readings, conds):
  pct, num = f34.pct, f34.num
  L = ['# Follow-up 29: the Python patch release on the H100 and the A100 with xla attention', '',
       'notes/analysis_plan.md section 10, row "Follow-up experiment 29" (label pyh); reported whatever it shows.', '',
       '## Checks', '', '| check | condition | value | result |', '|---|---|---|---|']
  L += [f'| {r["check"]} | {r["condition"]} | {r["value"]} | {r["detail"]} |' for r in chk]
  inc = comp[comp.status != 'complete']
  L += ['', f'Completeness: {len(comp) - len(inc)} of {len(comp)} planned (condition, repetition, seed) cells complete'
        + ('' if inc.empty else '; not complete: ' + ', '.join(
            f'{r.condition} {r.repetition} seed {r.seed} ({r.targets_with_5_samples}/{r.planned_targets}, {r.status})'
            for r in inc.itertuples())) + '.', '',
        '## Python of every session (job.log; python_install.json for follow-up 29)', '',
        '| condition | sessions | uv | CPython | build |', '|---|---|---|---|---|']
  if len(py):
    for (c, uv, cp, b), g in py.groupby(['condition', 'uv', 'cpython', 'cpython_build'], dropna=False):
      L.append(f'| {c} | {len(g)} | {uv} | {cp} | {b} |')
  L += ['', '## Readings (item e)', '']
  for r in ident:
    L.append(f'- {r["arm"]}, rule {r["rule"]}: {r["condition"]}: {r["value"]}.')
  for x in conds:
    L.append(f'- {x}: **{readings[x]}**.')
  if bounds:
    L += ['', '| arm | targets | targets with a change | exact one-sided 95% upper bound | targets changed |',
          '|---|---|---|---|---|']
    L += [f'| {b["arm"]} | {b["n_targets"]} | {b["targets_with_a_change"]} | {pct(b["upper_bound_95_one_sided"])} | '
          f'{b["targets_changed"] or "none"} |' for b in bounds]
  L += ['', '## PY(R): the reference r1 against the arm with CPython 3.12.15', '',
        '| contrast | statistic | estimate | 95% CI | n | targets |', '|---|---|---|---|---|---|']
  if len(con):
    keep = con[con.statistic.isin(contrasts.FLIP_STATS + ['m4_ligand_rmsd_median', 'm5_ranking_score_median',
                                                          'bit_identical_fraction'])]
    for r in keep.itertuples():
      fmt = pct if r.statistic in contrasts.FLIP_STATS + ['bit_identical_fraction'] else num
      L.append(f'| {r.contrast} | {r.statistic} | {fmt(r.estimate)} | {fmt(r.ci_low)} to {fmt(r.ci_high)} | {r.n} | '
               f'{r.n_targets} |')
  L += ['', '## Cost (descriptive, r1 processes)', '',
        '| new / reference | bucket | wall ratio | compile ratio | compiled memory ratio | n |',
        '|---|---|---|---|---|---|']
  if len(cst):
    L += [f'| {r.new} / {r.reference} | {r.bucket} | {num(r.wall_ratio)} | {num(r.compile_ratio)} | '
          f'{num(r.compiled_memory_ratio)} | {r.n_new}, {r.n_reference} |' for r in cst.itertuples()]
  return '\n'.join(L) + '\n'


if __name__ == '__main__':
  sys.exit(main())
