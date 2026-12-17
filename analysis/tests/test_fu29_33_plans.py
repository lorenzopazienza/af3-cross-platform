"""Follow-ups 29, 30, 32 and 33 (labels pyh, rcd, f32c, mlf): the plans written by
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


@pytest.mark.parametrize('label', ['pyh', 'rcd', 'f32c'])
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
  for label in ('pyh', 'rcd', 'f32c', 'mlf'):
    for p in parts(label):
      assert float(p['worst_vm_h']) <= 11.0, (label, p['part'], p['worst_vm_h'])


def test_smoke_plans_are_engineering_checks():
  for path, platform, config in ((PLANS / 'pyh_smoke' / 'pyh_smoke_adp.yaml', 'a100', 'a100_xla_det'),
                                 (PLANS / 'f32c_smoke' / 'f32c_smoke_cf.yaml', 'cpu', 'cpu_xla_f32')):
    d = describe(path, platform)
    assert d['label'] == 'smoke' and d['targets'] == ['7U3J'] and d['seeds'] == [1]
    assert d['configs'] == [config] and d['fresh_reps'] == 1
  assert describe(PLANS / 'pyh_smoke' / 'pyh_smoke_adp.yaml', 'a100')['python_install'] == PIN['pyh']
