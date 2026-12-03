"""Follow-up 24 (label trf; analysis/trf.py): synthetic tests of the agree rule and the statements, the settings check,
the plans and the configuration, and an end-to-end run on synthetic per-sample tables. No follow-up 24 output exists or
is read."""
import json
import pathlib
import re
import sys

import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'analysis' / 'tests'))
sys.path.insert(0, str(REPO / 'harness'))
import trf  # noqa: E402
from run_af3 import read_configs  # noqa: E402
from test_rcn import T4, rows, run, targets_csv, write  # noqa: E402

S5 = [1, 2, 3, 4, 5]


def test_the_configuration_is_gf_with_triton_attention():
  c = read_configs(REPO / 'harness' / 'configs.yaml')
  a, b = c['l4_triton_fu24_f32'], c['l4_xla_fu13_f32']
  assert a['flash_attention_implementation'] == 'triton' and b['flash_attention_implementation'] == 'xla'
  assert a['env'] == b['env'] and a['env']['AF3_FU13_BFLOAT16'] == 'none'
  assert a['env']['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'


def test_contrasts_are_the_specification():
  names = [s[0] for s in trf.specs()]
  assert names == ['HW(V6f,GTf)', 'HW(GTf,Af)', 'HW(GTf,Hf)', 'HW(V5f,GTf)', 'HW(Gf,GTf)', 'HW(V6,GT)', 'FT(GT)',
                   'RC(GTf)']
  assert [s[4] for s in trf.specs()].count(True) == 1


def test_agree_rule_and_the_statements():
  assert trf.agree_reading(0.049) == 'agree' and trf.agree_reading(0.05) == 'agreement not shown'
  assert trf.agree_reading(float('nan')) == 'not computed'
  agree = pd.DataFrame([{'pair': 'HW(V6f,GTf)', 'role': 'primary (c_t)', 'reading': 'agree'},
                        {'pair': 'HW(GTf,Af)', 'role': 'secondary', 'reading': 'agree'},
                        {'pair': 'HW(GTf,Hf)', 'role': 'secondary', 'reading': 'agreement not shown'},
                        {'pair': 'HW(V5f,GTf)', 'role': 'secondary', 'reading': 'agree'},
                        {'pair': 'HW(Gf,GTf)', 'role': 'DU_f', 'reading': 'agree'}])
  s = trf.statement(agree)
  assert s.startswith(trf.AGREE_STATEMENT) and 'agreement not shown: HW(GTf,Hf)' in s
  assert 'HW(Gf,GTf)' not in s
  assert trf.du_statement(agree) == 'Triton attention does not change the top-ranked sample of the float32 trunk on the L4'
  agree.loc[0, 'reading'] = 'agreement not shown'
  agree.loc[4, 'reading'] = 'agreement not shown'
  assert trf.statement(agree).startswith(trf.NOT_SHOWN_STATEMENT)
  assert trf.du_statement(agree).startswith('a change of the top-ranked sample')


def test_settings_check(tmp_path):
  def proc(name, bf16, prec, att, device='NVIDIA L4'):
    run_dir = tmp_path / name / 'run'
    (run_dir / 'T1').mkdir(parents=True)
    (run_dir / 'session.json').write_text(json.dumps({'xla_env': ({'JAX_DEFAULT_MATMUL_PRECISION': prec} if prec else {}),
                                                      'config': {'flash_attention_implementation': att}}))
    (run_dir / 'T1' / 'af3_entry_stats.json').write_text(json.dumps({'fu13': {'global_config_bfloat16': bf16}}))
    return {'session': str(run_dir.relative_to(tmp_path)), 'target': 'T1', 'seed': 1, 'repetition': 'r1',
            'condition': 'GTf', 'device_kind': device, 'attention': att}
  d = pd.DataFrame([proc('a', 'none', 'highest', 'triton'), proc('b', 'all', 'highest', 'triton'),
                    proc('c', 'none', None, 'triton'), proc('d', 'none', 'highest', 'xla')])
  rws, detail = trf.check_settings(d, root=tmp_path)
  assert rws[0]['value'] == '1/4 processes' and len(detail) == 3


def test_plans_match_the_specification():
  parts = pd.read_csv(REPO / 'harness' / 'plans' / 'trf_parts.csv')
  r1, r2 = parts[parts.arm == 'GTf'], parts[parts.arm == 'GTf_r2']
  assert r1.targets.sum() == 60 and r1.processes.sum() == 300 and r2.targets.sum() == 10 and r2.processes.sum() == 50
  m = pd.read_csv(REPO / 'inputs' / 'manifest.csv')
  pilot = set(m[m.pilot == 'yes'].pdb_id)
  got = {'1': set(), '2': set()}
  for p in sorted((REPO / 'harness' / 'plans' / 'trf').glob('*.yaml')):
    t = p.read_text()
    assert 'label: trf\n' in t and '  l4: l4_triton_fu24_f32\n' in t and 'fresh_reps: 1\n' in t, p
    got[re.search(r'rep_start: (\d)', t).group(1)].update(re.search(r'default: \[([^\]]*)\]', t).group(1).split(', '))
  assert got['1'] == set(m.pdb_id) and got['2'] == pilot


def test_main_runs_end_to_end_on_synthetic_tables(tmp_path):
  """GTf equal to V6f in its scores (c_t 0, agree on 4 targets), Gf with a flip on one (target, seed); GTf r2 on two
  pilot targets identical in scores."""
  t = targets_csv(tmp_path / 't.csv', T4, pilot=('7BTT', '7NP6'))
  fu13 = write(pd.concat([rows('why', 'V6h', 'tpu_xla_fu13_f32', [('r1', S5)], T4, 'v6e_why_v6f',
                               machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=1),
                          rows('why', 'Gh', 'l4_xla_fu13_f32', [('r1', S5)], T4, 'l4_why_gf', rng_seed=1,
                               flip=lambda tt, s: tt == '8G6P' and s == 3)]), tmp_path / 'fu13')
  write(pd.DataFrame([{'contrast': 'RC(Gf)', 'target': tt, 'seed_a': s, 'seed_b': s, 'flip_top1': False,
                       'flip_success': False, 'flip_matters': False} for tt in T4 for s in S5]), fu13, 'pairs_seed.csv')
  main = write(pd.concat([rows('main', 'GT', 'l4_triton', [('r1', S5)], T4, 'l4_main_gt', attention='triton',
                               rng_seed=1, flip=lambda tt, s: s == 1),
                          rows('main', 'V6', 'tpu_xla', [('r1', S5)], T4, 'v6e_main_v6', machine='ct6e-standard-1t',
                               device='TPU v6 lite', rng_seed=1),
                          rows('main', 'G', 'l4_xla', [('r1', S5)], T4, 'l4_main_g', rng_seed=1)]), tmp_path / 'main')
  new = pd.concat([rows('trf', 'GTf', 'l4_triton_fu24_f32', [('r1', S5)], T4, 'l4_trf_gtf', attention='triton',
                        rng_seed=1),
                   rows('trf', 'GTf', 'l4_triton_fu24_f32', [('r2', S5)], ['7BTT', '7NP6'], 'l4_trf_gtf_r2',
                        attention='triton', rng_seed=9)])
  write(new, tmp_path / 'new')
  out = tmp_path / 'out'
  r = run('trf.py', ['--samples', str(tmp_path / 'new' / 'samples.csv'), '--main', str(main), '--fu13', str(fu13),
                     '--fu14', str(tmp_path / 'none'), '--rcx', str(tmp_path / 'none'), '--targets', str(t),
                     '--out', str(out), '--replicates', '200'])
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  agree = pd.read_csv(out / 'agree.csv').set_index('pair')
  assert agree.loc['HW(V6f,GTf)', 'flip_top1'] == 0 and agree.loc['HW(V6f,GTf)', 'reading'] == 'agree'
  assert agree.loc['HW(Gf,GTf)', 'flip_top1'] == pytest.approx(1 / 20)
  assert agree.loc['HW(GTf,Af)', 'reading'] == 'not computed'
  dft = pd.read_csv(out / 'd_ft.csv')
  assert dft[dft.statistic == 'flip_top1'].estimate.iloc[0] == pytest.approx(-0.2)
  comp = pd.read_csv(out / 'completeness.csv')
  assert (comp.status == 'complete').all() and set(comp.planned_targets) == {4, 2}
  rep = (out / 'report.md').read_text()
  assert trf.AGREE_STATEMENT in rep and 'not computed: HW(GTf,Af)' in rep
  mo = pd.read_csv(out / 'main_output.csv').set_index('sides')
  assert mo.loc['GTf against V6f', 'main_output_differs'] == 0 and mo.loc['GTf against V6f', 'targets'] == 4
