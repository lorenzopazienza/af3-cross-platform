"""Follow-up 28 (label pyv; analysis/pyv.py): synthetic tests of the readings (rules e0 to e2 and the bound), the
Python records, the plans and an end-to-end run on synthetic per-sample tables with light-fetch files. No follow-up 28
output exists or is read."""
import csv
import json
import pathlib
import re
import sys

import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'analysis' / 'tests'))
import pyv  # noqa: E402
import rcn  # noqa: E402
import rcx  # noqa: E402
from test_rcn import T4, rows, run, targets_csv, write  # noqa: E402

S = [1, 2, 3, 4, 5]


def test_arms_references_and_pins_are_the_specification():
  assert pyv.CONFIG == {'l4_triton_det': 'GTp', 'a100_triton_det': 'ATp'}
  assert pyv.REF == {'GTp': 'GTd', 'ATp': 'ATd'} and pyv.EXCLUDE_NEWER == '2026-12-03T17:00:00Z'
  assert pyv.UV_BUILDS['0.13.0']['3.12.15'] == '20261009'       # GT r1 of the main study, 2026-10-13
  assert pyv.UV_BUILDS['0.13.1']['3.12.15'] == '20261013'       # AT r1 of follow-up 3, 2026-10-17 and -18
  assert pyv.UV_BUILDS['0.13.12']['3.12.16'] == '20261201'      # GTd r1 and r2 of follow-up 22, 2026-12-03
  assert [s[0] for s in pyv.specs(['GTp', 'ATp'])] == ['PY(GTd)', 'PY(ATd)']
  for p in sorted((REPO / 'harness' / 'plans' / 'pyv').glob('*.yaml')):
    t = p.read_text()
    arm = 'GTp' if '_gtp_' in p.name else 'ATp'
    uv, py = pyv.PIN[arm]
    assert f'python_install:\n  uv: {uv}\n  python: {py}\n  exclude_newer: {pyv.EXCLUDE_NEWER}\n' in t, p
    assert 'label: pyv\n' in t and re.search(r'configs:\n  \w+: (\S+)', t).group(1) in pyv.CONFIG


def test_the_statements():
  full = {'units': 300, 'identical': 300}
  one = {'units': 300, 'identical': 299}
  assert pyv.statement('GTp', True, full) == 'the Python patch release did not change the output on the L4'
  assert pyv.statement('ATp', True, full) == 'the Python patch release did not change the output on the A100'
  assert pyv.statement('GTp', True, one) == ('the Python patch release changed the output on the L4: 1 of 300 '
                                             '(target, seed) differ or lack files')
  assert pyv.statement('ATp', False, full) == ('not attributable to the Python patch release: the recompilation of '
                                               'ATd on the A100 was not bit-identical')
  assert pyv.statement('ATp', None, {'units': 300, 'identical': 0}, has_ref=False) == (
      'ATp: reported without a reading, because it has no reference: ATd r1 (part B of follow-up 22) has not run')
  assert pyv.statement('ATp', None, full).startswith('ATp: no reading, because ATd r2')
  assert pyv.statement('ATp', None, {'units': 0, 'identical': 0}, has_ref=False) == 'ATp: not run'


def test_bound_counts_targets_with_any_change_and_uses_the_exact_bound():
  det = [{'target': t, 'seed': s, 'status': 'identical'} for t in [f'T{i:02d}' for i in range(60)] for s in S]
  b = pyv.bound_row('GTp', det)
  assert (b['n_targets'], b['targets_with_a_change'], b['targets_changed']) == (60, 0, '')
  assert b['upper_bound_95_one_sided'] == pytest.approx(0.0487, abs=1e-4)
  det[7]['status'] = 'differ'
  det[12]['status'] = 'missing'
  b = pyv.bound_row('GTp', det)
  assert b['targets_with_a_change'] == 2 and b['targets_changed'] == 'T01 T02'
  assert b['upper_bound_95_one_sided'] == pytest.approx(rcn.cp_upper(2, 60))


def test_python_records_of_the_sessions(tmp_path):
  def session(name, uv, py, pi=None):
    d = tmp_path / name
    d.mkdir()
    (d / 'job.log').write_text(f'>> setup: uv\ndownloading uv {uv} x86_64-unknown-linux-gnu\nuv {uv} '
                               f'(x86_64-unknown-linux-gnu)\n>> setup: install\nUsing CPython {py}\n')
    if pi:
      (d / 'python_install.json').write_text(json.dumps(pi))
  good = {'uv_version': 'uv 0.13.0 (x86_64-unknown-linux-gnu)', 'python_version': '3.12.15',
          'exclude_newer': pyv.EXCLUDE_NEWER, 'build_requirements': ['cmake==4.5.1', 'ninja==1.13.2']}
  session('s1', '0.13.0', '3.12.15', good)
  session('s2', '0.13.0', '3.12.15', {**good, 'exclude_newer': '2026-12-04T00:00:00Z'})
  session('r1', '0.13.12', '3.12.16')
  py = pyv.python_rows({'GTp': ['s1', 's2'], 'GTd': ['r1']}, af3=tmp_path)
  assert list(py.cpython_build) == ['20261201', '20261009', '20261009']
  assert py[py.session == 's1'].pi_build_requirements.iloc[0] == 'cmake==4.5.1 ninja==1.13.2'
  rws = {r['check'][:2]: r for r in pyv.check_python(py, ['GTp'])}
  assert rws['4b']['value'].startswith('1/2 sessions: uv 0.13.0, CPython 3.12.15, build 20261009')
  assert rws['4b']['detail'] == 'reported: s2'
  assert rws['4c']['detail'] == 'reported: uv 0.13.12, CPython 3.12.16 (build 20261201)'
  assert pyv.job_python('none', af3=tmp_path) == (None, None)


CIF = ('data_x\n_ma_model_list.model_group_name "AlphaFold3 {when}"\nloop_\n_atom_site.label_asym_id\n'
       '_atom_site.label_seq_id\n_atom_site.label_atom_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n'
       'A 1 CA 1.000 2.000 {z}\n#\n')


def light(df, root, tag, differ=()):
  """Light-fetch files for every (target, seed) of df under root/tag (model_path points to each sample's model); the
  mmCIF timestamp differs by tag (masked); a (target, seed) in differ gets a different sample-0 coordinate."""
  df = df.copy()
  df['model_path'] = [str(root / tag / r.target / f'seed-{r.seed}_sample-{r.sample}' /
                          f'{r.target}_seed-{r.seed}_sample-{r.sample}_model.cif') for r in df.itertuples()]
  for (t, s), _ in df.groupby(['target', 'seed']):
    d = root / tag / t
    d.mkdir(parents=True, exist_ok=True)
    for suf in rcx.LIGHT_TARGET:
      (d / f'{t}{suf}').write_text(CIF.format(when=tag, z='3.000') if suf.endswith('.cif') else 'same\n')
    for k in range(5):
      f = d / f'seed-{s}_sample-{k}' / f'{t}_seed-{s}_sample-{k}'
      f.parent.mkdir(parents=True, exist_ok=True)
      z = '3.500' if (t, s) in differ and k == 0 else '3.000'
      (f.parent / (f.name + '_model.cif')).write_text(CIF.format(when=tag, z=z))
      (f.parent / (f.name + '_summary_confidences.json')).write_text('{"ranking_score": 0.5}\n')
  return df


def tables(tmp_path, gtp_differ=(), gtd_r2_differ=(), atp=False):
  root = tmp_path / 'files'
  gtd = pd.concat([light(rows('tdt', 'GTd', 'l4_triton_det', [('r1', S)], T4, 'l4_tdt_gtd', attention='triton',
                              rng_seed=3), root, 'gtd_r1'),
                   light(rows('tdt', 'GTd', 'l4_triton_det', [('r2', S)], T4, 'l4_tdt_gtd_r2', attention='triton',
                              rng_seed=3), root, 'gtd_r2', gtd_r2_differ)])
  tdt = write(gtd, tmp_path / 'tdt')
  new = [light(rows('pyv', 'GTp', 'l4_triton_det', [('r1', S)], T4, 'l4_pyv_gtp', attention='triton', rng_seed=3,
                    flip=lambda t, s: (t, s) in gtp_differ), root, 'gtp', gtp_differ)]
  if atp:
    new.append(light(rows('pyv', 'ATp', 'a100_triton_det', [('r1', S)], T4, 'a100_pyv_atp', attention='triton',
                          machine='a2-ultragpu-1g', device='NVIDIA A100-SXM4-80GB', rng_seed=4), root, 'atp'))
  write(pd.concat(new), tmp_path / 'new')
  return tdt, targets_csv(tmp_path / 't.csv', T4)


def analyse(tmp_path, tdt, t, out, extra=()):
  r = run('pyv.py', ['--samples', str(tmp_path / 'new' / 'samples.csv'), '--tdt', str(tdt), '--targets', str(t),
                     '--out', str(out), '--replicates', '200'] + list(extra))
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  return pd.read_csv(out / 'identity.csv'), (out / 'report.md').read_text()


def test_end_to_end_one_change_on_the_l4_and_atp_without_a_reference(tmp_path):
  """GTd r2 identical to GTd r1 (rule e0 holds); GTp differs from GTd r1 in one (target, seed), with a top-1 flip;
  ATp ran but part B of follow-up 22 did not: ATp is reported without a reading and without a bound."""
  tdt, t = tables(tmp_path, gtp_differ={('7NP6', 2)}, atp=True)
  out = tmp_path / 'out'
  ident, rep = analyse(tmp_path, tdt, t, out)
  e = ident.set_index(['arm', 'rule'])
  assert e.loc[('GTp', 'e0')].identical == e.loc[('GTp', 'e0')].units == 20
  assert (e.loc[('GTp', 'e1')].identical, e.loc[('GTp', 'e1')].units) == (19, 20)
  assert e.loc[('GTp', 'e1')].reading == ('the Python patch release changed the output on the L4: 1 of 20 (target, '
                                          'seed) differ or lack files')
  assert e.loc[('ATp', 'e1')].reading.startswith('ATp: reported without a reading, because it has no reference')
  b = pd.read_csv(out / 'bound.csv')
  assert list(b.arm) == ['GTp'] and b.targets_with_a_change.iloc[0] == 1 and b.targets_changed.iloc[0] == '7NP6'
  assert b.upper_bound_95_one_sided.iloc[0] == pytest.approx(rcn.cp_upper(1, 4))
  con = pd.read_csv(out / 'contrasts.csv')
  top = con[(con.contrast == 'PY(GTd)') & (con.statistic == 'flip_top1')].iloc[0]
  assert top.estimate == pytest.approx(1 / 20) and top.n_targets == 4
  comp = pd.read_csv(out / 'completeness.csv')
  assert (comp[comp.condition.isin(['GTp', 'ATp', 'GTd'])].status == 'complete').all()
  assert (comp[comp.condition == 'ATd'].status == 'not run').all()
  assert '**the Python patch release changed the output on the L4: 1 of 20' in rep
  for name in ('checks', 'checks_detail', 'python', 'stack', 'vm_names', 'identity_detail', 'pairs_seed', 'cost'):
    assert (out / f'{name}.csv').is_file(), name


def test_end_to_end_no_change_and_not_attributable(tmp_path):
  tdt, t = tables(tmp_path / 'a')
  ident, rep = analyse(tmp_path / 'a', tdt, t, tmp_path / 'a' / 'out')
  assert ident.set_index(['arm', 'rule']).loc[('GTp', 'e1')].reading == pyv.NOT_CHANGED.format(chip='L4')
  assert '| GTp | 4 | 0 |' in rep and 'ATp: **ATp: not run**' in rep
  tdt, t = tables(tmp_path / 'b', gtd_r2_differ={('8G6P', 5)})
  ident, _ = analyse(tmp_path / 'b', tdt, t, tmp_path / 'b' / 'out')
  assert ident.set_index(['arm', 'rule']).loc[('GTp', 'e1')].reading == pyv.NOT_ATTRIBUTABLE.format(ref='GTd',
                                                                                                    chip='L4')


def test_a_wrong_machine_stops_the_analysis(tmp_path):
  tdt, t = tables(tmp_path)
  new = pd.read_csv(tmp_path / 'new' / 'samples.csv').assign(machine_type='g2-standard-4')
  write(new, tmp_path / 'bad')
  r = run('pyv.py', ['--samples', str(tmp_path / 'bad' / 'samples.csv'), '--tdt', str(tdt), '--targets', str(t),
                     '--out', str(tmp_path / 'o2'), '--replicates', '50'])
  assert r.returncode != 0 and 'check 1 or 2 failed' in r.stderr


def test_check_sessions_a_only_leaves_out_atp_sessions(tmp_path, monkeypatch, capsys):
  """With --a-only the parts of ATp are left out even with a running session, so GTp is analysed without waiting."""
  import importlib.util
  spec = importlib.util.spec_from_file_location('pyv_check_sessions',
                                                REPO / 'scripts' / 'analysis_runs' / 'pyv' / 'check_sessions.py')
  cs = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(cs)
  af3 = tmp_path / 'af3'
  (af3 / '20261205T010000Z_a100_pyv_atp_01').mkdir(parents=True)                  # an ATp part still running
  sessions = tmp_path / 'sessions.txt'
  sessions.write_text('# header\n')
  (tmp_path / 'harness' / 'plans').mkdir(parents=True)
  parts_csv = (REPO / 'harness' / 'plans' / 'pyv_parts.csv').read_text()
  (tmp_path / 'harness' / 'plans' / 'pyv_parts.csv').write_text(parts_csv)
  monkeypatch.setattr(cs, 'REPO', tmp_path)
  monkeypatch.setattr(cs, 'AF3', af3)
  monkeypatch.setattr(cs, 'SESSIONS', sessions)
  monkeypatch.setattr(cs, 'plan_finished_logs', lambda: {})
  monkeypatch.setattr(cs, 'describe', lambda plan, platform: {'runs': [{'run': 'r'}], 'targets': ['7U3J']})
  monkeypatch.setattr(cs, 'check', lambda s, d, finished, local_full=False, upload=True: 1)
  for n, p in enumerate(sorted(x['part'] for x in csv.DictReader(open(REPO / 'harness' / 'plans' / 'pyv_parts.csv'))
                               if x['arm'] == 'GTp')):
    (af3 / f'20261205T00000{n % 10}Z_l4_{p}').mkdir()
  monkeypatch.setattr(sys, 'argv', ['check_sessions.py', '--a-only', '--write'])
  assert cs.main() == 0
  out = capsys.readouterr().out
  assert 'pyv_atp_01     left out (ATp, --a-only): 1 sessions not checked' in out
  assert 'pyv_atp_02     left out (ATp, --a-only): not run' in out
  assert '12 of 16 parts with exactly one complete session' in out
  written = sessions.read_text().splitlines()
  assert written[0] == '# header' and len(written) == 13 and all('_l4_pyv_gtp_' in l for l in written[1:])
  monkeypatch.setattr(sys, 'argv', ['check_sessions.py'])
  assert cs.main() == 1                                                            # without --a-only ATp is required
