"""Follow-up 28, the Python patch release on the GPUs (label pyv; notes/analysis_plan.md section 10, row "Follow-up
experiment 28").

    analysis/.venv/bin/python analysis/pyv.py --samples <collect.py samples.csv of the pyv sessions> --out DIR
        [--tdt results/analysis/tdt_20261204] [--tdt-b <analysis folder of part B of follow-up 22>] [--a-only]

Conditions, from each process's configuration (collect.py unchanged): pyv l4_triton_det -> GTp (part A),
a100_triton_det -> ATp (part B; with --a-only, or without ATp sessions, its rows say "not run"). References, from the
analysis folders of follow-up 22 (their samples.csv): GTd r1 and GTd r2 (--tdt, part A), ATd r1 and ATd r2 (--tdt-b,
part B of follow-up 22, which runs once a further credit arrives; without it ATd is "not run" and ATp is
reported without a reading, because it has no reference). GTp repeats GTd r1 and ATp repeats ATd r1, part by part,
with CPython 3.12.15 (plan key python_install) instead of the release of the day (3.12.16 for GTd).
Checks (item c), before anything is compared; the analysis stops if 1 or 2 fails:
  1 every process of the pyv sessions exits 0 or its failure is recorded;
  2 one machine type per condition (2), the reference arm's (2b: g2-standard-8, a2-ultragpu-1g);
  3 completeness: GTp and ATp, and the references GTd r1 and r2 and ATd r1 and r2, the 60 targets, seeds 1 to 5;
  4 settings: the configuration, --xla_gpu_deterministic_ops=true as a word of XLA_FLAGS, Triton attention, the
    device and Python 3.12.15 (session.json probe) in every process (4a); python_install.json of every pyv session:
    the plan's uv release installed, Python 3.12.15, the upload time, the build requirements (4b, reported); the uv
    release and CPython of every new and reference session from its job.log, with the CPython build that uv release
    lists (UV_BUILDS), reported (4c); every session's stack against the reference arm's r1 sessions (4d,
    xvm.check_stack: driver, kernel, Python, packages, pip freeze, configuration entry and environment, image), any
    difference listed (the Python patch release is expected); reported;
  5 every pyv VM name differs from the r1 VM name of the same target in the reference arm; reported.
Readings (item e), for each arm X with reference R (GTp: GTd; ATp: ATd):
  (0) R r2 against R r1 (the recompilation of follow-up 22) is recomputed from the reference samples; the reading of X
      holds only if every (target, seed) of R r2 is identical to R r1;
  (1) X against R r1, the files of the light fetch with the mmCIF timestamp masked (xvm.light_identity); a (target,
      seed) with files missing on a side is not identical;
  (2) if (0) holds and every (target, seed) of X is identical: "the Python patch release did not change the output on
      the L4" (the A100); if (0) holds and some differ: the number of (target, seed) that differ, PY(R) = R r1 against
      X r1 (the three flip statistics with section 5's target-clustered bootstrap, 10,000 replicates, seed 2026), and
      the targets with a change; if (0) fails: "not attributable to the Python patch release";
  (3) whenever R r1 exists: the targets with a change (any (target, seed) not identical) and the exact one-sided 95%
      upper bound (Clopper-Pearson, rcn.cp_upper) on the share of targets with a change;
  (4) without R r1 (part B of follow-up 22 not run): "reported without a reading: it has no reference"; with R r1 but
      without R r2: no reading, because rule (0) cannot be checked.
Descriptive: the cost of X to R r1, the ratio of the median process wall time, compile time and compiled memory.
Outputs in --out: checks.csv, checks_detail.csv, python.csv, stack.csv, vm_names.csv, completeness.csv, identity.csv,
identity_detail.csv, bound.csv, contrasts.csv, pairs_seed.csv, pairs_sample.csv, counts.csv, cost.csv, report.md.
"""
import argparse
import json
import pathlib
import re
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import aut  # noqa: E402
import contrasts  # noqa: E402
import followup34 as f34  # noqa: E402
import fu13  # noqa: E402
import fu14  # noqa: E402
import rcn  # noqa: E402
import xvm  # noqa: E402

AN = REPO / 'results' / 'analysis'
SEEDS = [1, 2, 3, 4, 5]
CONFIG = {'l4_triton_det': 'GTp', 'a100_triton_det': 'ATp'}
REF_CONFIG = {'l4_triton_det': 'GTd', 'a100_triton_det': 'ATd'}
REF = {'GTp': 'GTd', 'ATp': 'ATd'}
CHIP = {'GTp': 'L4', 'ATp': 'A100'}
DEVICE = {'GTp': 'NVIDIA L4', 'ATp': 'NVIDIA A100-SXM4-80GB'}
MACHINE = {'GTp': 'g2-standard-8', 'ATp': 'a2-ultragpu-1g'}
PART = {'GTp': 'A', 'ATp': 'B', 'GTd': 'A', 'ATd': 'B'}
PIN = {'GTp': ('0.13.0', '3.12.15'), 'ATp': ('0.13.1', '3.12.15')}
EXCLUDE_NEWER = '2026-12-03T17:00:00Z'
FLAG = '--xla_gpu_deterministic_ops=true'
NOT_CHANGED = 'the Python patch release did not change the output on the {chip}'
CHANGED = 'the Python patch release changed the output on the {chip}'
NO_REFERENCE = ('{x}: reported without a reading, because it has no reference: {ref} r1 (part B of follow-up 22) has not '
                'run')
NO_RECOMPILATION = '{x}: no reading, because {ref} r2 (part B of follow-up 22) has not run and rule e0 cannot be checked'
NOT_ATTRIBUTABLE = ('not attributable to the Python patch release: the recompilation of {ref} on the {chip} was not '
                    'bit-identical')
# The CPython build that each uv release downloads for a Python request, from uv's download list
# (crates/uv-python-managed/download-metadata.json at the release's tag; x86_64 Linux GNU, install_only_stripped).
UV_BUILDS = {
    '0.12.22': {'3.12.15': '20261001'}, '0.12.23': {'3.12.15': '20261003'}, '0.12.24': {'3.12.15': '20261003'},
    '0.13.0': {'3.12.15': '20261009'}, '0.13.1': {'3.12.15': '20261013'}, '0.13.2': {'3.12.15': '20261013'},
    '0.13.3': {'3.12.15': '20261013'}, '0.13.4': {'3.12.15': '20261013'}, '0.13.5': {'3.12.15': '20261021'},
    '0.13.6': {'3.12.15': '20261021', '3.12.16': '20261026'}, '0.13.7': {'3.12.15': '20261021', '3.12.16': '20261026'},
    '0.13.8': {'3.12.15': '20261021', '3.12.16': '20261110'}, '0.13.9': {'3.12.15': '20261021', '3.12.16': '20261110'},
    '0.13.10': {'3.12.15': '20261021', '3.12.16': '20261124'},
    '0.13.11': {'3.12.15': '20261021', '3.12.16': '20261124'},
    '0.13.12': {'3.12.15': '20261021', '3.12.16': '20261201'},
    '0.13.13': {'3.12.15': '20261021', '3.12.16': '20261201'},
}


def specs(conds):
  return [(f'PY({REF[x]})', 'DET', (REF[x], 'r1'), (x, 'r1'), False) for x in conds]


# ---------------------------------------------------------------- loading

def load_pyv(path, a_only=False):
  d = pd.read_csv(path, low_memory=False)
  d = d[(d.label == 'pyv') & (d.num_recycles == 10) & (d.num_diffusion_samples == 5)].copy()
  d['condition'] = d.config.map(CONFIG)
  if d.condition.isna().any():
    raise SystemExit(f'sessions of label pyv with configurations not of follow-up 28: {sorted(set(d[d.condition.isna()].config))}')
  if not (d.repetition == 'r1').all():
    raise SystemExit(f'pyv processes with repetitions other than r1: {sorted(set(d.repetition) - {"r1"})}')
  return d[d.condition == 'GTp'] if a_only else d


def load_reference(args):
  """GTd r1 and r2 (--tdt) and ATd r1 and r2 (--tdt-b), the processes of follow-up 22 at AlphaFold 3's defaults."""
  frames = []
  for path, config in ((args.tdt, 'l4_triton_det'), (args.tdt_b, 'a100_triton_det')):
    r = rcn.read_optional(pathlib.Path(path) / 'samples.csv') if path else None
    if r is not None:
      r = r[(r.label == 'tdt') & (r.config == config) & r.repetition.isin(['r1', 'r2']) & (r.num_recycles == 10)
            & (r.num_diffusion_samples == 5)].copy()
      r['condition'] = REF_CONFIG[config]
      frames.append(r)
  return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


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
  ok = (r.get('config') in CONFIG and CONFIG[r['config']] == c and FLAG in flags and att == 'triton'
        and str(r.get('attention')) == 'triton' and r.get('device_kind') == DEVICE[c] and py == PIN[c][1])
  return ok, (f'config {r.get("config")}, XLA_FLAGS {env.get("XLA_FLAGS")}, attention {att}/{r.get("attention")}, '
              f'device {r.get("device_kind")}, Python {py}')


def check_settings(d, root=REPO):
  return rcn.check_process(d, '4a the configuration, the flag, Triton attention, the device and Python 3.12.15 in '
                           'every process', want_settings, root)


def job_python(session, af3=xvm.AF3):
  """(uv release, CPython) that the session's job.log prints (uv --version, uv sync's 'Using CPython'), or None."""
  f = pathlib.Path(af3) / session / 'job.log'
  t = f.read_text(errors='replace') if f.is_file() else ''
  uv = re.search(r'^uv (\d+\.\d+\.\d+)', t, re.M)
  py = re.search(r'Using CPython (\d+\.\d+\.\d+)', t)
  return (uv.group(1) if uv else None), (py.group(1) if py else None)


def python_rows(sessions_by_cond, af3=xvm.AF3):
  """One row per session: uv release and CPython from job.log, the build that uv release lists, and for a pyv session
  its python_install.json."""
  rows = []
  for c, names in sorted(sessions_by_cond.items()):
    for s in sorted(set(names)):
      uv, py = job_python(s, af3)
      pi = pathlib.Path(af3) / s / 'python_install.json'
      j = json.loads(pi.read_text()) if pi.is_file() else {}
      rows.append({'condition': c, 'session': s, 'uv': uv, 'cpython': py,
                   'cpython_build': UV_BUILDS.get(uv or '', {}).get(py or '', 'unknown'),
                   'pi_uv_version': j.get('uv_version'), 'pi_python_version': j.get('python_version'),
                   'pi_sys_version': j.get('sys_version'), 'pi_executable_sha256': j.get('executable_sha256'),
                   'pi_exclude_newer': j.get('exclude_newer'),
                   'pi_build_requirements': ' '.join(j.get('build_requirements') or [])})
  return pd.DataFrame(rows)


def check_python(py, conds):
  """4b: every pyv session's python_install.json and job.log name the plan's uv release and Python 3.12.15 and the
  upload time; 4c: the reference sessions' uv release and CPython, reported."""
  rows = []
  for c in conds:
    g = py[py.condition == c]
    uv, ver = PIN[c]
    bad = g[~((g.uv == uv) & (g.cpython == ver) & g.pi_uv_version.astype(str).str.startswith(f'uv {uv} ')
              & (g.pi_python_version == ver) & (g.pi_exclude_newer == EXCLUDE_NEWER))]
    rows.append({'check': '4b the plan\'s Python install in every session (python_install.json, job.log)',
                 'condition': c, 'value': f'{len(g) - len(bad)}/{len(g)} sessions: uv {uv}, CPython {ver}, build '
                 f'{UV_BUILDS.get(uv, {}).get(ver, "unknown")}, build requirements before {EXCLUDE_NEWER}',
                 'detail': 'pass' if bad.empty and len(g) else 'reported: ' + '; '.join(bad.session)[:250]})
  for c in sorted(set(py.condition) - set(conds)):
    g = py[py.condition == c]
    seen = sorted({f'uv {r.uv}, CPython {r.cpython} (build {r.cpython_build})' for r in g.itertuples()})
    rows.append({'check': '4c uv release and CPython of the reference sessions (job.log)', 'condition': c,
                 'value': f'{len(g)} sessions', 'detail': 'reported: ' + '; '.join(seen)})
  return rows


# ---------------------------------------------------------------- readings

def changed_targets(det):
  """{target: True if any of its (target, seed) is not identical} from xvm.light_identity's detail rows."""
  d = pd.DataFrame(det)
  if d.empty:
    return pd.Series(dtype=bool)
  return d.groupby('target').status.apply(lambda s: (s != 'identical').any())


def bound_row(x, det):
  per = changed_targets(det)
  k, n = int(per.sum()), int(len(per))
  return {'arm': x, 'n_targets': n, 'targets_with_a_change': k, 'upper_bound_95_one_sided': rcn.cp_upper(k, n),
          'targets_changed': ' '.join(sorted(per[per].index))}


def statement(x, ref_ok, ident, has_ref=True):
  chip, ref = CHIP[x], REF[x]
  if not ident['units']:
    return f'{x}: not run'
  if not has_ref:
    return NO_REFERENCE.format(x=x, ref=ref)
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
  ap.add_argument('--tdt', default=str(AN / 'tdt_20261204'))
  ap.add_argument('--tdt-b', default='', help='the analysis folder of part B of follow-up 22 (ATd r1 and r2)')
  ap.add_argument('--targets', default=str(REPO / 'targets' / 'posebusters_subset.csv'))
  ap.add_argument('--a-only', action='store_true', help='ATp not run: analyse GTp only')
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  all_targets = sorted(pd.read_csv(args.targets, dtype=str).pdb_id)

  d = load_pyv(args.samples, args.a_only)
  conds = [c for c in ('GTp', 'ATp') if (d.condition == c).any()]
  chk = fu13.check_exit(d) + fu13.check_machine(d) + check_machine_ref(d)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  if any(r['detail'] != 'pass' for r in chk):
    raise SystemExit('check 1 or 2 failed (checks.csv); nothing is compared')
  ref = load_reference(args)
  okall = f34.union(d, ref) if len(ref) else f34.sample_rows(d)
  comp = rcn.planned_completeness(okall, [(c, rep, s, all_targets) for c, rep in
                                          (('GTp', 'r1'), ('ATp', 'r1'), ('GTd', 'r1'), ('GTd', 'r2'), ('ATd', 'r1'),
                                           ('ATd', 'r2')) for s in SEEDS])
  comp['part'] = comp.condition.map(PART)
  s4, det4 = check_settings(d)
  new_s = {c: [xvm.session_name(s) for s in d[d.condition == c].session] for c in conds}
  ref_s = {c: [xvm.session_name(s) for s in ref[(ref.condition == REF[c]) & (ref.repetition == 'r1')].session]
           for c in conds} if len(ref) else {}
  py = python_rows({**new_s, **{REF[c]: v for c, v in ref_s.items()}})
  s4bc = check_python(py, conds)
  s4d, stack = xvm.check_stack(new_s, ref_s, '4d stack of every session against the reference arm\'s r1 sessions')
  ref_r1 = ref[ref.repetition == 'r1'].assign(condition=lambda x: x.condition.map({v: k for k, v in REF.items()})) \
      if len(ref) else ref
  s5, vms = rcn.vm_check(d, ref_r1, '5 every pyv VM differs from the reference arm\'s r1 VMs of its target') \
      if len(ref_r1) else ([], pd.DataFrame())
  chk += s4 + s4bc + s4d + s5

  ident, idet, bounds, readings, ref_ok = [], [], [], {}, {}
  for x in ('GTp', 'ATp'):
    r = REF[x]
    s0, d0 = xvm.light_identity(okall, (r, 'r1'), (r, 'r2'), f'rule e0: {r} r2 against {r} r1 (follow-up 22)')
    ref_ok[x] = None if not s0['units'] else s0['identical'] == s0['units']
    s1, d1 = xvm.light_identity(okall, (r, 'r1'), (x, 'r1'), f'rule e1: {x} against {r} r1 (light-fetch files)')
    has_ref = bool(((okall.condition == r) & (okall.repetition == 'r1')).any())
    readings[x] = statement(x, ref_ok[x], s1, has_ref)
    ident += [{**s0, 'arm': x, 'rule': 'e0'}, {**s1, 'arm': x, 'rule': 'e1', 'reading': readings[x]}]
    idet += d0 + d1
    if s1['units'] and has_ref:
      bounds.append(bound_row(x, d1))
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
  (out / 'report.md').write_text(report(chk, comp, ident, bounds, con, cst, py, readings))
  print((out / 'report.md').read_text())
  return 0


def report(chk, comp, ident, bounds, con, cst, py, readings):
  pct, num = f34.pct, f34.num
  L = ['# Follow-up 28: the Python patch release on the GPUs', '',
       'notes/analysis_plan.md section 10, row "Follow-up experiment 28" (label pyv); reported whatever it shows.', '',
       '## Checks', '', '| check | condition | value | result |', '|---|---|---|---|']
  L += [f'| {r["check"]} | {r["condition"]} | {r["value"]} | {r["detail"]} |' for r in chk]
  inc = comp[comp.status != 'complete']
  L += ['', f'Completeness: {len(comp) - len(inc)} of {len(comp)} planned (condition, repetition, seed) cells complete'
        + ('' if inc.empty else '; not complete: ' + ', '.join(
            f'{r.condition} {r.repetition} seed {r.seed} ({r.targets_with_5_samples}/{r.planned_targets}, {r.status}, '
            f'part {r.part})' for r in inc.itertuples())) + '.', '',
        '## Python of every session (job.log; python_install.json for follow-up 28)', '',
        '| condition | sessions | uv | CPython | build |', '|---|---|---|---|---|']
  if len(py):
    for (c, uv, cp, b), g in py.groupby(['condition', 'uv', 'cpython', 'cpython_build'], dropna=False):
      L.append(f'| {c} | {len(g)} | {uv} | {cp} | {b} |')
  L += ['', '## Readings (item e)', '']
  for r in ident:
    L.append(f'- {r["arm"]}, rule {r["rule"]}: {r["condition"]}: {r["value"]}.')
  for x in ('GTp', 'ATp'):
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
        '| new / reference | bucket | wall ratio | compile ratio | compiled memory ratio | n |', '|---|---|---|---|---|---|']
  if len(cst):
    L += [f'| {r.new} / {r.reference} | {r.bucket} | {num(r.wall_ratio)} | {num(r.compile_ratio)} | '
          f'{num(r.compiled_memory_ratio)} | {r.n_new}, {r.n_reference} |' for r in cst.itertuples()]
  return '\n'.join(L) + '\n'


if __name__ == '__main__':
  sys.exit(main())
