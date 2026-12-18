"""Follow-ups 29 to 33 (labels pyh, rcd, cch, f32c, mlf): the plans written by
harness/plans/make_fu29_33_plans.py and harness/plans/memlimit_f32/make_memlimit_f32_plans.py are up to date, are the
parts of the arms they repeat, and are read by harness/run_plan.py; the new configuration cpu_xla_f32 is cpu_xla with
the float32 trunk; the smoke plans are engineering checks of label smoke. No cloud."""
import csv
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'harness'))
sys.path.insert(0, str(REPO / 'harness' / 'plans'))
import run_plan  # noqa: E402
from run_af3 import read_configs  # noqa: E402

PLANS = REPO / 'harness' / 'plans'
GEN = PLANS / 'make_fu29_33_plans.py'
MLF_GEN = PLANS / 'memlimit_f32' / 'make_memlimit_f32_plans.py'
PIN = {'pyh': {'uv': '0.13.8', 'python': '3.12.15', 'exclude_newer': '2026-11-13T12:00:00Z'},
       'rcd': {'uv': '0.13.9', 'python': '3.12.16', 'exclude_newer': '2026-11-24T09:00:00Z'}}
SIZES = [1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120]


def parts(label):
  path = PLANS / 'mlf' / 'mlf_parts.csv' if label == 'mlf' else PLANS / f'{label}_parts.csv'
  return list(csv.DictReader(open(path)))


def describe(path, platform):
  return run_plan.expand(path, platform, REPO / 'inputs' / 'manifest.csv')


@pytest.mark.parametrize('label', ['pyh', 'rcd', 'cch', 'f32c'])
def test_generated_files_are_up_to_date(label):
  r = subprocess.run([sys.executable, str(GEN), '--label', label, '--check'], capture_output=True, text=True, cwd=REPO)
  assert r.returncode == 0, r.stdout + r.stderr


def test_mlf_files_are_up_to_date():
  r = subprocess.run([sys.executable, str(MLF_GEN), '--check'], capture_output=True, text=True, cwd=REPO)
  assert r.returncode == 0 and r.stdout.strip() == 'up to date', r.stdout + r.stderr


def test_pyh_is_the_pilot_of_follow_up_14_with_a_pinned_python():
  ps = parts('pyh')
  assert sorted({p['arm'] for p in ps}) == ['Adp', 'Hdp']
  for arm, config in (('Hdp', 'h100_xla_det'), ('Adp', 'a100_xla_det')):
    mine = [p for p in ps if p['arm'] == arm]
    assert len(mine) == 5 and sum(int(p['processes']) for p in mine) == 50
    assert {p['config'] for p in mine} == {config} and {p['repetitions'] for p in mine} == {'r1'}
    assert {p['seeds'] for p in mine} == {'1 2 3 4 5'}
  pilot = {r['pdb_id'] for r in csv.DictReader(open(REPO / 'inputs' / 'manifest.csv')) if r['pilot'] == 'yes'}
  seen = set()
  for p in ps:
    d = describe(PLANS / 'pyh' / f'{p["part"]}.yaml', p['platform'])
    assert d['python_install'] == PIN['pyh'] and d['label'] == 'pyh'
    assert set(d['targets']) <= pilot and d['seeds'] == [1, 2, 3, 4, 5] and d['fresh_reps'] == 1
    assert not (seen & set(d['targets'])) or p['arm'] == 'Adp'
    seen |= set(d['targets'])
  assert seen == pilot


def test_rcd_is_r2_of_the_follow_up_17_arm():
  ps = parts('rcd')
  assert len(ps) == 8 and sum(int(p['processes']) for p in ps) == 300
  assert {p['arm'] for p in ps} == {'Hfd_r2'} and {p['config'] for p in ps} == {'h100_xla_dtp_f32def'}
  targets = set()
  for p in ps:
    d = describe(PLANS / 'rcd' / f'{p["part"]}.yaml', 'h100')
    assert d['python_install'] == PIN['rcd']
    assert all(r['rep'] == 2 and r['cache'] == 'fresh' for r in d['runs'])
    targets |= set(d['targets'])
  assert len(targets) == 60


def test_f32c_is_one_target_and_seed_per_part_on_the_cpu():
  ps = parts('f32c')
  assert len(ps) == 120 and sum(int(p['processes']) for p in ps) == 120
  assert {p['platform'] for p in ps} == {'cpu'} and {p['config'] for p in ps} == {'cpu_xla_f32'}
  pairs = set()
  for p in ps:
    d = describe(PLANS / 'f32c' / f'{p["part"]}.yaml', 'cpu')
    assert len(d['targets']) == 1 and len(d['seeds']) == 1 and 'python_install' not in d
    pairs.add((d['targets'][0], d['seeds'][0]))
  assert len(pairs) == 120 and {s for _, s in pairs} == {1, 2}


def test_cpu_xla_f32_is_cpu_xla_with_the_float32_trunk():
  cfg = read_configs(REPO / 'harness' / 'configs.yaml')
  c, base = cfg['cpu_xla_f32'], cfg['cpu_xla']
  assert c['jax_backend'] == base['jax_backend'] and c['flash_attention_implementation'] == \
      base['flash_attention_implementation']
  assert c['env'] == {**base['env'], 'JAX_DEFAULT_MATMUL_PRECISION': 'highest', 'AF3_FU13_BFLOAT16': 'none'}
  f32 = cfg['l4_xla_fu13_f32']
  assert {k: f32['env'][k] for k in ('JAX_DEFAULT_MATMUL_PRECISION', 'AF3_FU13_BFLOAT16')} == \
      {'JAX_DEFAULT_MATMUL_PRECISION': 'highest', 'AF3_FU13_BFLOAT16': 'none'}


def test_mlf_plans_are_one_size_per_vm_up_to_the_bfloat16_limit():
  ps = parts('mlf')
  assert len(ps) == 35
  up_to = {'V5f': 2048, 'V6f': 2560, 'Gf': 3072, 'GTf': 3072, 'Af': 5120, 'Hf': 5120}
  for arm, last in up_to.items():
    mine = sorted(int(p['size']) for p in ps if p['arm'] == arm)
    assert mine == [s for s in SIZES if s <= last], arm
  for p in ps:
    d = describe(PLANS / 'mlf' / f'{p["part"]}.yaml', p['platform'])
    assert d['targets'] == ['7D5C'] and d['seeds'] == [1] and d['buckets'] == [int(p['size'])]
    assert d['stop_rule'] == 'first_failure' and d['run_timeout_min'] == 240 and d['label'] == 'mlf'


def test_every_part_can_finish_before_the_deadline_of_the_rows():
  """Every part's worst case fits in a working day: the rows require every run finished by 2026-12-19 18:00 Rome."""
  for label in ('pyh', 'rcd', 'cch', 'f32c', 'mlf'):
    for p in parts(label):
      assert float(p['worst_vm_h']) <= 11.0, (label, p['part'], p['worst_vm_h'])


def test_smoke_plans_are_engineering_checks():
  for path, platform, config in ((PLANS / 'pyh_smoke' / 'pyh_smoke_adp.yaml', 'a100', 'a100_xla_det'),
                                 (PLANS / 'f32c_smoke' / 'f32c_smoke_cf.yaml', 'cpu', 'cpu_xla_f32')):
    d = describe(path, platform)
    assert d['label'] == 'smoke' and d['targets'] == ['7U3J'] and d['seeds'] == [1]
    assert d['configs'] == [config] and d['fresh_reps'] == 1
  assert describe(PLANS / 'pyh_smoke' / 'pyh_smoke_adp.yaml', 'a100')['python_install'] == PIN['pyh']


def test_cch_is_the_design_of_its_row():
  """Follow-up 31: parts A and B as item b of the row, on demand, FETCH=full, sized as item g (G medians, Gd x 1.12,
  warm = fresh - 65 s, 0.25 h per part, worst x 1.25), and the two smoke parts on 2PV7."""
  ps = {p['part']: p for p in parts('cch')}
  assert sorted(ps) == ['cch_ga_01', 'cch_gb1_01', 'cch_gb2_01', 'cch_gda_01', 'cch_gdb1_01', 'cch_gdb2_01',
                        'cch_gs1_01', 'cch_gs2_01']
  assert all(p['provisioning'] == 'standard' and p['fetch'] == 'full' and p['platform'] == 'l4' for p in ps.values())
  ab = [p for p in ps.values() if p['row_part'] != 'smoke']
  assert sum(int(p['processes']) for p in ab) == 100
  assert {p['arm']: int(p['processes']) for p in ab} == {'Ga': 20, 'Gda': 20, 'Gb1': 20, 'Gdb1': 20, 'Gb2': 10,
                                                         'Gdb2': 10}
  # Item g: Ga 1.98 VM h and Gda 2.21, as the row; Gb1 + Gb2 3.00 as the row; Gdb1 + Gdb2 3.35 (the row's 3.23 took
  # Gb2's 1.02 for Gdb2, corrected in the implementation row): 9.44 USD expected and 11.81 worst for A and B.
  vm = {p['arm']: float(p['expected_vm_h']) for p in ab}
  assert (vm['Ga'], vm['Gda'], round(vm['Gb1'] + vm['Gb2'], 2), round(vm['Gdb1'] + vm['Gdb2'], 2)) == \
      (1.98, 2.21, 3.0, 3.35)
  assert round(sum(float(p['expected_usd_planned']) for p in ab), 2) == 9.44
  assert round(sum(float(p['worst_usd_planned']) for p in ab), 2) == 11.81
  steps = {}
  for p in ps.values():
    steps.setdefault(p['step'], set()).add(p['arm'])
  assert steps == {'smoke_w': {'Gs1'}, 'smoke_r': {'Gs2'}, 'a': {'Ga', 'Gda'}, 'b1': {'Gb1', 'Gdb1'},
                   'b2': {'Gb2', 'Gdb2'}}
  # Each reading part reads the prefix its writing part writes, and no two writing parts share one.
  share = {p['arm']: p['cache_share'] for p in ps.values() if p['cache_share']}
  for w, r in (('Gb1', 'Gb2'), ('Gdb1', 'Gdb2'), ('Gs1', 'Gs2')):
    assert share[w].startswith('write ') and share[r] == 'read ' + share[w].split(' ', 1)[1]
  assert len({share[w] for w in ('Gb1', 'Gdb1', 'Gs1')}) == 3
  assert {p['arm'] for p in ps.values() if p['cache_env']} == {'Ga', 'Gda'}
  for name, p in ps.items():
    d = describe(PLANS / 'cch' / f'{name}.yaml', 'l4')
    assert d['label'] == 'cch' and d['eigen_source'] == 'archive' and d['launch_by'] == d['finish_by'] == '2026-12-19'
    assert d['configs'] == [p['config']] and d['seeds'] == [1] and d['processes'] == int(p['processes'])
    assert d['deadline_min'] == int(p['deadline_min']) and d['num_recycles'] is None
