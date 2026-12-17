"""Follow-up 29 (label pyh; analysis/pyh.py): synthetic tests of the readings (rules e0 to e2 and the bound), the
check that the pinned uv release lists both patch releases, the plans and an end-to-end run on synthetic per-sample
tables with light-fetch files. No follow-up 29 output exists or is read."""
import pathlib
import re
import sys

import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'analysis' / 'tests'))
import pyh  # noqa: E402
import rcn  # noqa: E402
from test_pyv import light  # noqa: E402
from test_rcn import rows, run, targets_csv, write  # noqa: E402

S = [1, 2, 3, 4, 5]
T4 = ['7BTT', '7NP6', '7U3J', '7D5C']        # four of the ten pilot targets


def test_arms_references_and_pins_are_the_specification():
  assert pyh.CONFIG == {'h100_xla_det': 'Hdp', 'a100_xla_det': 'Adp'}
  assert pyh.REF == {'Hdp': 'Hd', 'Adp': 'Ad'} and pyh.EXCLUDE_NEWER == '2026-11-13T12:00:00Z'
  assert pyh.PIN == {'Hdp': ('0.13.8', '3.12.15'), 'Adp': ('0.13.8', '3.12.15')}
  assert pyh.MACHINE == {'Hdp': 'a3-highgpu-1g', 'Adp': 'a2-ultragpu-1g'}
  assert [s[0] for s in pyh.specs(['Hdp', 'Adp'])] == ['PY(Hd)', 'PY(Ad)']
  for p in sorted((REPO / 'harness' / 'plans' / 'pyh').glob('*.yaml')):
    t = p.read_text()
    arm = 'Hdp' if '_hdp_' in p.name else 'Adp'
    uv, py = pyh.PIN[arm]
    assert f'python_install:\n  uv: {uv}\n  python: {py}\n  exclude_newer: {pyh.EXCLUDE_NEWER}\n' in t, p
    assert 'label: pyh\n' in t and re.search(r'configs:\n  \w+: (\S+)', t).group(1) in pyh.CONFIG


def test_the_pinned_uv_release_lists_both_patch_releases():
  """The point of the follow-up: uv 0.13.8, which the Hd and Ad sessions installed, lists a build for 3.12.15 and for
  the 3.12.16 they ran, so the plan changes the patch release and not the uv release (follow-up 28 had to change
  both)."""
  builds = pyh.pyv.UV_BUILDS['0.13.8']
  assert builds == {'3.12.15': '20261021', '3.12.16': '20261110'}
  rowsx = {r['condition']: r for r in pyh.check_uv_lists_both_releases(['Hdp', 'Adp'])}
  assert all(r['detail'] == 'pass' for r in rowsx.values())
  assert '3.12.15 build 20261021' in rowsx['Hdp']['value'] and '3.12.16 build 20261110' in rowsx['Hdp']['value']


def test_the_statements():
  full = {'units': 50, 'identical': 50}
  one = {'units': 50, 'identical': 49}
  assert pyh.statement('Hdp', True, full) == 'the Python patch release did not change the output on the H100'
  assert pyh.statement('Adp', True, full) == 'the Python patch release did not change the output on the A100'
  assert pyh.statement('Hdp', True, one) == ('the Python patch release changed the output on the H100: 1 of 50 '
                                             '(target, seed) differ or lack files')
  assert pyh.statement('Adp', False, full) == ('not attributable to the Python patch release: the recompilation of '
                                               'Ad on the A100 was not bit-identical')
  assert pyh.statement('Hdp', None, full).startswith('Hdp: no reading, because Hd r2')
  assert pyh.statement('Hdp', None, {'units': 0, 'identical': 0}) == 'Hdp: not run'


def test_the_bound_on_ten_pilot_targets_is_the_one_the_row_states():
  """The references exist on the pilot targets only, so with no change the bound is 25.9% and cannot be tighter."""
  assert rcn.cp_upper(0, 10) == pytest.approx(0.2589, abs=1e-4)
  det = [{'target': t, 'seed': s, 'status': 'identical'} for t in [f'T{i:02d}' for i in range(10)] for s in S]
  b = pyh.pyv.bound_row('Hdp', det)
  assert (b['n_targets'], b['targets_with_a_change']) == (10, 0)
  assert b['upper_bound_95_one_sided'] == pytest.approx(0.2589, abs=1e-4)


def tables(tmp_path, hdp_differ=(), hd_r2_differ=(), adp=True):
  """Synthetic Hd r1 and r2 and Ad r1 and r2 (follow-up 14, label f32) and the new pyh arms."""
  root = tmp_path / 'files'
  ref = []
  for cond, config, tag, machine, device, rng in (
      ('Hd', 'h100_xla_det', 'h100_f32_hd', 'a3-highgpu-1g', 'NVIDIA H100 80GB HBM3', 3),
      ('Ad', 'a100_xla_det', 'a100_f32_ad', 'a2-ultragpu-1g', 'NVIDIA A100-SXM4-80GB', 4)):
    for rep, differ in (('r1', ()), ('r2', hd_r2_differ if cond == 'Hd' else ())):
      ref.append(light(rows('f32', cond, config, [(rep, S)], T4, tag, machine=machine, device=device, rng_seed=rng),
                       root, f'{cond}_{rep}', differ))
  fu14 = write(pd.concat(ref), tmp_path / 'fu14')
  new = [light(rows('pyh', 'Hdp', 'h100_xla_det', [('r1', S)], T4, 'h100_pyh_hdp', machine='a3-highgpu-1g',
                    device='NVIDIA H100 80GB HBM3', rng_seed=3,
                    flip=lambda t, s: (t, s) in hdp_differ), root, 'Hdp', hdp_differ)]
  if adp:
    new.append(light(rows('pyh', 'Adp', 'a100_xla_det', [('r1', S)], T4, 'a100_pyh_adp', machine='a2-ultragpu-1g',
                          device='NVIDIA A100-SXM4-80GB', rng_seed=4), root, 'Adp'))
  write(pd.concat(new), tmp_path / 'new')
  return fu14, targets_csv(tmp_path / 'm.csv', T4, pilot=T4)


def analyse(tmp_path, fu14, manifest, out, extra=()):
  r = run('pyh.py', ['--samples', str(tmp_path / 'new' / 'samples.csv'), '--fu14', str(fu14),
                     '--manifest', str(manifest), '--out', str(out), '--replicates', '200'] + list(extra))
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  return pd.read_csv(out / 'identity.csv'), (out / 'report.md').read_text()


def test_end_to_end_no_change_on_either_card(tmp_path):
  fu14, m = tables(tmp_path)
  ident, rep = analyse(tmp_path, fu14, m, tmp_path / 'out')
  e = ident.set_index(['arm', 'rule'])
  for arm, chip in (('Hdp', 'H100'), ('Adp', 'A100')):
    assert e.loc[(arm, 'e0')].identical == e.loc[(arm, 'e0')].units == 20
    assert e.loc[(arm, 'e1')].identical == e.loc[(arm, 'e1')].units == 20
    assert e.loc[(arm, 'e1')].reading == pyh.NOT_CHANGED.format(chip=chip)
  b = pd.read_csv(out := tmp_path / 'out' / 'bound.csv')
  assert sorted(b.arm) == ['Adp', 'Hdp'] and (b.targets_with_a_change == 0).all()
  assert list(b.upper_bound_95_one_sided) == pytest.approx([rcn.cp_upper(0, 4)] * 2)
  assert '**the Python patch release did not change the output on the H100**' in rep
  for name in ('checks', 'checks_detail', 'python', 'stack', 'vm_names', 'completeness', 'identity_detail',
               'contrasts', 'pairs_seed', 'pairs_sample', 'counts', 'cost'):
    assert (tmp_path / 'out' / f'{name}.csv').is_file(), name
  del out


def test_end_to_end_one_change_on_the_h100(tmp_path):
  fu14, m = tables(tmp_path, hdp_differ={('7NP6', 2)})
  ident, rep = analyse(tmp_path, fu14, m, tmp_path / 'out')
  e = ident.set_index(['arm', 'rule'])
  assert (e.loc[('Hdp', 'e1')].identical, e.loc[('Hdp', 'e1')].units) == (19, 20)
  assert e.loc[('Hdp', 'e1')].reading == ('the Python patch release changed the output on the H100: 1 of 20 '
                                          '(target, seed) differ or lack files')
  assert e.loc[('Adp', 'e1')].reading == pyh.NOT_CHANGED.format(chip='A100')
  con = pd.read_csv(tmp_path / 'out' / 'contrasts.csv')
  top = con[(con.contrast == 'PY(Hd)') & (con.statistic == 'flip_top1')].iloc[0]
  assert top.estimate == pytest.approx(1 / 20) and top.n_targets == 4
  b = pd.read_csv(tmp_path / 'out' / 'bound.csv').set_index('arm')
  assert b.loc['Hdp'].targets_with_a_change == 1 and b.loc['Hdp'].targets_changed == '7NP6'


def test_a_reference_recompilation_that_is_not_bit_identical_blocks_the_reading(tmp_path):
  fu14, m = tables(tmp_path, hd_r2_differ={('7U3J', 3)})
  ident, _ = analyse(tmp_path, fu14, m, tmp_path / 'out')
  e = ident.set_index(['arm', 'rule'])
  assert e.loc[('Hdp', 'e1')].reading == pyh.NOT_ATTRIBUTABLE.format(ref='Hd', chip='H100')
  assert e.loc[('Adp', 'e1')].reading == pyh.NOT_CHANGED.format(chip='A100')


def test_h_only_analyses_the_h100_arm_alone(tmp_path):
  fu14, m = tables(tmp_path, adp=True)
  ident, rep = analyse(tmp_path, fu14, m, tmp_path / 'out', extra=['--h-only'])
  assert sorted(set(ident.arm)) == ['Hdp']
  assert 'Adp' not in rep.split('## Readings')[1].split('##')[0]


def test_a_wrong_machine_stops_the_analysis(tmp_path):
  fu14, m = tables(tmp_path)
  new = pd.read_csv(tmp_path / 'new' / 'samples.csv').assign(machine_type='a2-highgpu-1g')
  write(new, tmp_path / 'bad')
  r = run('pyh.py', ['--samples', str(tmp_path / 'bad' / 'samples.csv'), '--fu14', str(fu14), '--manifest', str(m),
                     '--out', str(tmp_path / 'o2'), '--replicates', '50'])
  assert r.returncode != 0 and 'check 1 or 2 failed' in r.stderr


def test_a_repetition_other_than_r1_is_refused(tmp_path):
  fu14, m = tables(tmp_path)
  new = pd.read_csv(tmp_path / 'new' / 'samples.csv').assign(repetition='r2')
  write(new, tmp_path / 'bad')
  r = run('pyh.py', ['--samples', str(tmp_path / 'bad' / 'samples.csv'), '--fu14', str(fu14), '--manifest', str(m),
                     '--out', str(tmp_path / 'o3'), '--replicates', '50'])
  assert r.returncode != 0 and 'repetitions other than r1' in r.stderr
