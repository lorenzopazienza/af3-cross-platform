"""Follow-ups 22 to 27: the configurations appended to harness/configs.yaml differ from their source entries only by
the setting each row changes; the plans written by harness/plans/make_fu22_27_plans.py are up to date and carry the
arms, targets, seeds, repetitions, manifests, dates and timeouts of the rows; the featurise-only plan of follow-up 23
takes eigen_source and the dates (harness/run_plan.py), and the follow-up 5 plans describe as before. No cloud."""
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

LABELS = ('tdt', 'feh', 'trf', 'rch', 'rcc', 'rco')
SUBSET = [r['pdb_id'] for r in csv.DictReader(open(REPO / 'targets' / 'posebusters_subset.csv'))]
MAN = {r['pdb_id']: r for r in csv.DictReader(open(REPO / 'inputs' / 'manifest.csv'))}
PILOT = [t for t in SUBSET if MAN[t]['pilot'] == 'yes']
MAIN_C = ['7BTT', '7NP6', '7NPL', '7U3J', '7V3N', '7VBU']


def env(entry):
  return dict(read_configs(REPO / 'harness' / 'configs.yaml')[entry].get('env', {}))


def test_new_configurations_change_one_setting_each():
  c = read_configs(REPO / 'harness' / 'configs.yaml')
  for new, src, flag in (('l4_triton_det', 'l4_triton', '--xla_gpu_deterministic_ops=true'),
                         ('a100_triton_det', 'a100_triton', '--xla_gpu_deterministic_ops=true')):
    a, b = env(new), env(src)
    assert a.pop('XLA_FLAGS') == b.pop('XLA_FLAGS') + ' ' + flag and a == b
    assert c[new]['flash_attention_implementation'] == c[src]['flash_attention_implementation'] == 'triton'
    assert c[new]['jax_backend'] == c[src]['jax_backend']
  a, b = env('l4_triton_fu24_f32'), env('l4_xla_fu13_f32')
  assert a == b                                                                  # the float32 trunk of follow-up 13
  assert c['l4_triton_fu24_f32']['flash_attention_implementation'] == 'triton'
  assert c['l4_xla_fu13_f32']['flash_attention_implementation'] == 'xla'
  assert env('l4_triton_fu24_f32') == {**env('l4_triton'), 'JAX_DEFAULT_MATMUL_PRECISION': 'highest',
                                        'AF3_FU13_BFLOAT16': 'none'}


@pytest.mark.parametrize('label', LABELS)
def test_generated_files_are_up_to_date(label):
  r = subprocess.run([sys.executable, str(REPO / 'harness' / 'plans' / 'make_fu22_27_plans.py'), '--label', label,
                      '--check'], capture_output=True, text=True, cwd=REPO)
  assert r.returncode == 0 and r.stdout.strip() == 'up to date', r.stdout + r.stderr


def describe(path, platform, manifest=None):
  return run_plan.expand(path, platform, REPO / (manifest or 'inputs/manifest.csv'))


def arm_units(label):
  """{arm: set of (target, seed, rep)} from the plan descriptions of a label."""
  out = {}
  for p in csv.DictReader(open(REPO / 'harness' / 'plans' / f'{label}_parts.csv')):
    path = REPO / 'harness' / 'plans' / label / f'{p["part"]}.yaml'
    d = describe(path, p['platform'], 'inputs/official_data/manifest.csv' if label == 'rco' else None)
    for r in d['runs']:
      for t in d['targets']:
        out.setdefault(p['arm'], set()).add((t, r['seed'], r['rep'], r['config']))
    dates = ('2026-12-16', '2026-12-17') if label == 'tdt' and p['row_part'] == 'B' else ('2026-12-10', '2026-12-11')
    assert (d['launch_by'], d['finish_by']) == dates and d['eigen_source'] == 'archive'     # part B: deviation row of part B
    assert d['warm_rerun_seed'] is None
  return out


def test_tdt_trf_rch_rco_arms():
  u = arm_units('tdt')
  assert u['GTd'] == {(t, s, 1, 'l4_triton_det') for t in SUBSET for s in range(1, 6)}
  assert u['GTd_r2'] == {(t, s, 2, 'l4_triton_det') for t in SUBSET for s in range(1, 6)}
  assert u['ATd_r2'] == {(t, s, 2, 'a100_triton_det') for t in SUBSET for s in range(1, 6)}
  u = arm_units('trf')
  assert u['GTf'] == {(t, s, 1, 'l4_triton_fu24_f32') for t in SUBSET for s in range(1, 6)}
  assert u['GTf_r2'] == {(t, s, 2, 'l4_triton_fu24_f32') for t in PILOT for s in range(1, 6)}
  u = arm_units('rch')
  assert u['V6h_r2'] == {(t, s, 2, 'tpu_xla_highest') for t in SUBSET for s in range(1, 6)}
  assert u['Gh_r2'] == {(t, s, 2, 'l4_xla_highest') for t in SUBSET for s in range(1, 6)}
  u = arm_units('rco')
  assert u['V5o_r2'] == u['V6o_r2'] == {(t, s, 2, 'tpu_xla') for t in SUBSET for s in range(1, 6)}
  for p in (REPO / 'harness' / 'plans' / 'rco').glob('*.yaml'):
    assert 'manifest: inputs/official_data/manifest.csv\n' in p.read_text()


def test_rcc_is_follow_up_4_one_target_per_part_with_its_timeouts():
  rows = list(csv.DictReader(open(REPO / 'harness' / 'plans' / 'rcc_parts.csv')))
  assert len(rows) == 54 and all(r['targets'] == '1' and r['repetitions'] == 'r2' for r in rows)
  u = arm_units('rcc')['C_r2']
  assert u == {(t, s, 2, 'cpu_xla') for t in SUBSET if t not in MAIN_C for s in (1, 2)}
  for p in (REPO / 'harness' / 'plans' / 'rcc').glob('*.yaml'):
    d = describe(p, 'cpu')
    bucket = int(MAN[d['targets'][0]]['bucket'])
    assert d['run_timeout_min'] >= {256: 180, 512: 180, 768: 330, 1024: 630}[bucket], (p, d['run_timeout_min'])


def test_parts_files_set_the_provisioning():
  for label, wrapper, want in (('tdt', 'l4', ' PROVISIONING=standard'), ('trf', 'l4', ' PROVISIONING=standard'),
                               ('rch', 'l4', ' PROVISIONING=standard'), ('rco', 'v5e', ' PROVISIONING=standard'),
                               ('rch', 'v6e', ' REQUEST_VALID_FOR=15m'), ('rcc', 'cpu', ''), ('feh', 'cpu', '')):
    f = REPO / 'results' / f'parts_{label}_{wrapper}.txt'
    if not f.is_file():
      pytest.skip('parts files are written by the generator outside git')
    lines = [l for l in f.read_text().splitlines() if not l.startswith('#')]
    assert lines and all(l.startswith(wrapper + ' harness/plans/') for l in lines)
    assert all(want in l for l in lines) if want else all('PROVISIONING' not in l for l in lines)


def test_feh_plan_and_follow_up_5_plans():
  d = run_plan.expand(REPO / 'harness' / 'plans' / 'feh' / 'feh_spr_01.yaml', 'cpu', REPO / 'inputs' / 'manifest.csv')
  assert d['featurise_only'] and d['label'] == 'feh' and d['processes'] == 90 and d['seeds'] == [1, 2, 3, 4, 5]
  assert d['host'] == {'machine_type': 'c3-standard-22', 'min_cpu_platform': 'Intel Sapphire Rapids',
                       'image_project': 'af2-tpu-benchmark', 'image_family': 'af3-accel-2204-nvidia-580'}
  assert d['eigen_source'] == 'archive' and d['launch_by'] == '2026-12-10' and d['finish_by'] == '2026-12-11'
  ref = run_plan.expand(REPO / 'harness' / 'plans' / 'feat' / 'feat_icelake.yaml', 'cpu',
                        REPO / 'inputs' / 'manifest.csv')
  for k in ('manifest', 'ccd_sha256', 'save_arrays', 'run_timeout_min', 'targets', 'seeds'):
    assert d[k] == ref[k], k
  for name in ('milan', 'genoa', 'cascadelake', 'icelake'):
    old = run_plan.expand(REPO / 'harness' / 'plans' / 'feat' / f'feat_{name}.yaml', 'cpu',
                          REPO / 'inputs' / 'manifest.csv')
    assert not {'eigen_source', 'launch_by', 'finish_by'} & set(old)             # follow-up 5 unchanged


def test_featurise_plan_rejects_bad_keys(tmp_path):
  base = (REPO / 'harness' / 'plans' / 'feh' / 'feh_spr_01.yaml').read_text()
  for old, new in (('eigen_source: archive', 'eigen_source: gitlab'), ('launch_by: 2026-12-10', 'launch_by: soon')):
    p = tmp_path / 'bad.yaml'
    p.write_text(base.replace(old, new))
    with pytest.raises(SystemExit):
      run_plan.expand(p, 'cpu', REPO / 'inputs' / 'manifest.csv')


def test_smoke_plans():
  for path, platform, config in (('tdt_smoke/tdt_smoke_gtd.yaml', 'l4', 'l4_triton_det'),
                                 ('trf_smoke/trf_smoke_gtf.yaml', 'l4', 'l4_triton_fu24_f32')):
    d = describe(REPO / 'harness' / 'plans' / path, platform)
    assert d['label'] == 'smoke' and d['targets'] == ['7U3J'] and d['seeds'] == [1] and d['processes'] == 1
    assert [r['config'] for r in d['runs']] == [config] and d['eigen_source'] == 'archive'
