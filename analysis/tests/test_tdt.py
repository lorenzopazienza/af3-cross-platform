"""Follow-up 22 (label tdt; analysis/tdt.py): synthetic tests of the readings (rules e1 to e3), the settings check, the
plans and the configuration, and an end-to-end run on synthetic per-sample tables. No follow-up 22 output exists or
is read."""
import json
import pathlib
import re
import subprocess
import sys

import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'analysis' / 'tests'))
sys.path.insert(0, str(REPO / 'harness'))
import tdt  # noqa: E402
from run_af3 import read_configs  # noqa: E402
from test_rcn import T4, rows, run, targets_csv, write  # noqa: E402


class Args:
  seed, replicates = 2026, 300


def test_conditions_and_contrasts_are_the_specification():
  assert tdt.CONFIG == {'l4_triton_det': 'GTd', 'a100_triton_det': 'ATd'} and tdt.REF == {'GTd': 'GT', 'ATd': 'AT'}
  names = [s[0] for s in tdt.specs(['GTd', 'ATd'])]
  assert names == ['RC(GTd)', 'RC(GT)', 'DT(GT)', 'RC(ATd)', 'RC(AT)', 'DT(AT)', 'HW(V6,GTd)', 'HW(GTd,ATd)']
  assert [s[0] for s in tdt.specs(['GTd'])] == ['RC(GTd)', 'RC(GT)', 'DT(GT)', 'HW(V6,GTd)']


def test_the_configurations_add_only_the_flag():
  c = read_configs(REPO / 'harness' / 'configs.yaml')
  for new, old in (('l4_triton_det', 'l4_triton'), ('a100_triton_det', 'a100_triton')):
    a, b = c[new], c[old]
    assert a['flash_attention_implementation'] == b['flash_attention_implementation'] == 'triton'
    fa, fb = a['env'].pop('XLA_FLAGS').split(), b['env'].pop('XLA_FLAGS').split()
    assert fa == fb + [tdt.FLAG] and a['env'] == b['env']


def test_rule_e1_e2_and_the_three_statements():
  assert tdt.identity_reading({'units': 300, 'identical': 300, 'value': ''}) == tdt.BIT_IDENTICAL
  assert tdt.identity_reading({'units': 300, 'identical': 299, 'value': 'v'}).startswith(
      'not bit-identical with the deterministic flag and Triton attention: 1 of 300')
  assert tdt.reduced_reading(-0.001) == tdt.REDUCED and tdt.reduced_reading(0.0) == 'not reduced'
  assert tdt.reduced_reading(float('nan')) == 'not computed'
  assert tdt.statement('GTd', tdt.BIT_IDENTICAL, tdt.REDUCED) == (
      'the deterministic flag made recompilation with Triton attention bit-identical on the L4, on new VMs')
  assert tdt.statement('ATd', 'not bit-identical: x', tdt.REDUCED).startswith('the deterministic flag reduced but did '
                                                                              'not remove') and 'A100' in \
      tdt.statement('ATd', 'not bit-identical: x', tdt.REDUCED)
  assert tdt.statement('GTd', tdt.BIT_IDENTICAL, 'not reduced').startswith('the deterministic flag did not reduce')
  assert tdt.statement('ATd', 'not run', 'not computed') == 'ATd: not run'


def test_settings_need_the_flag_as_a_word_the_triton_attention_and_the_device(tmp_path):
  def proc(name, flags, att, device, cond='GTd'):
    run_dir = tmp_path / name / 'run'
    run_dir.mkdir(parents=True)
    (run_dir / 'session.json').write_text(json.dumps({'xla_env': {'XLA_FLAGS': flags},
                                                      'config': {'flash_attention_implementation': att}}))
    return {'session': str(run_dir.relative_to(tmp_path)), 'target': 'T1', 'seed': 1, 'repetition': 'r1',
            'condition': cond, 'device_kind': device, 'attention': att}
  good = '--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true'
  d = pd.DataFrame([proc('a', good, 'triton', 'NVIDIA L4'), proc('b', good + 'x', 'triton', 'NVIDIA L4'),
                    proc('c', good, 'xla', 'NVIDIA L4'), proc('d', good, 'triton', 'NVIDIA A100-SXM4-80GB'),
                    proc('e', good, 'triton', 'NVIDIA A100-SXM4-80GB', cond='ATd')])
  rws, detail = tdt.check_settings(d, root=tmp_path)
  by = {r['condition']: r for r in rws}
  assert by['GTd']['value'] == '1/4 processes' and by['GTd']['detail'].startswith('reported') and len(detail) == 3
  assert by['ATd']['detail'] == 'pass'


def test_plans_match_the_specification():
  parts = pd.read_csv(REPO / 'harness' / 'plans' / 'tdt_parts.csv')
  assert set(parts.arm) == {'GTd', 'GTd_r2', 'ATd', 'ATd_r2'} and parts.processes.sum() == 1200
  assert set(parts[parts.row_part == 'B'].arm) == {'ATd', 'ATd_r2'}
  configs = read_configs(REPO / 'harness' / 'configs.yaml')
  for arm in ('GTd', 'ATd'):
    for rep in ('r1', 'r2'):
      ps = parts[parts.arm == (arm if rep == 'r1' else arm + '_r2')]
      assert ps.targets.sum() == 60 and ps.processes.sum() == 300
  seen = {}
  for p in sorted((REPO / 'harness' / 'plans' / 'tdt').glob('*.yaml')):
    t = p.read_text()
    assert 'label: tdt\n' in t and 'eigen_source: archive\n' in t and 'fresh_reps: 1\n' in t, p
    cfg = re.search(r'configs:\n  \w+: (\S+)', t).group(1)
    assert cfg in ('l4_triton_det', 'a100_triton_det') and cfg in configs
    rep = re.search(r'rep_start: (\d)', t).group(1)
    seen.setdefault((cfg, rep), set()).update(re.search(r'default: \[([^\]]*)\]', t).group(1).split(', '))
  allt = set(pd.read_csv(REPO / 'inputs' / 'manifest.csv').pdb_id)
  assert set(seen) == {(c, r) for c in ('l4_triton_det', 'a100_triton_det') for r in ('1', '2')}
  assert all(v == allt for v in seen.values())


def test_main_runs_end_to_end_on_synthetic_tables(tmp_path):
  """Part A only: GTd r1 and r2 identical in their scores (RC(GTd) 0), GT r2 with one top-1 flip against GT r1 (RC(GT)
  1 of 20), V6 r1; RC(GTd) minus RC(GT) is computed, the registered pairs are compared (check 6), part B is not run."""
  t = targets_csv(tmp_path / 't.csv', T4)
  main = write(pd.concat([rows('main', 'GT', 'l4_triton', [('r1', [1, 2, 3, 4, 5])], T4, 'l4_main_gt', attention='triton',
                               rng_seed=1),
                          rows('main', 'V6', 'tpu_xla', [('r1', [1, 2, 3, 4, 5])], T4, 'v6e_main_v6',
                               machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=2)]), tmp_path / 'main')
  rcx = write(rows('rcx', 'GT', 'l4_triton', [('r2', [1, 2, 3, 4, 5])], T4, 'l4_rcx_gt_r2', attention='triton',
                   rng_seed=1, flip=lambda tt, s: tt == '7NP6' and s == 2), tmp_path / 'rcx')
  reg = pd.DataFrame([{'contrast': 'RC(GT)', 'target': tt, 'seed_a': s, 'seed_b': s,
                       'flip_top1': tt == '7NP6' and s == 2, 'flip_success': tt == '7NP6' and s == 2,
                       'flip_matters': tt == '7NP6' and s == 2} for tt in T4 for s in range(1, 6)])
  write(reg, rcx, 'pairs_seed.csv')
  new = pd.concat([rows('tdt', 'GTd', 'l4_triton_det', [('r1', [1, 2, 3, 4, 5])], T4, 'l4_tdt_gtd', attention='triton',
                        rng_seed=3),
                   rows('tdt', 'GTd', 'l4_triton_det', [('r2', [1, 2, 3, 4, 5])], T4, 'l4_tdt_gtd_r2',
                        attention='triton', rng_seed=3)])
  write(new, tmp_path / 'new')
  out = tmp_path / 'out'
  r = run('tdt.py', ['--samples', str(tmp_path / 'new' / 'samples.csv'), '--main', str(main), '--rcx', str(rcx),
                     '--a100', str(tmp_path / 'none'), '--tri', str(tmp_path / 'none'), '--targets', str(t),
                     '--out', str(out), '--replicates', '200'])
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  for name in ('checks', 'completeness', 'contrasts', 'identity', 'rc_vs_ref', 'cost', 'stack', 'vm_names', 'pairs_seed'):
    assert (out / f'{name}.csv').is_file(), name
  chk = pd.read_csv(out / 'checks.csv')
  six = chk[chk.check.str.startswith('6 ')]
  assert len(six) == 1 and six.detail.iloc[0] == 'pass'
  vs = pd.read_csv(out / 'rc_vs_ref.csv')
  top = vs[vs.statistic == 'flip_top1'].iloc[0]
  assert top.estimate == pytest.approx(-1 / 20) and top.n_targets == 4
  con = pd.read_csv(out / 'contrasts.csv')
  assert {'RC(GTd)', 'RC(GT)', 'DT(GT)', 'HW(V6,GTd)'} <= set(con.contrast)
  comp = pd.read_csv(out / 'completeness.csv')
  assert (comp[comp.condition == 'GTd'].status == 'complete').all() and (comp[comp.condition == 'ATd'].status == 'not run').all()
  rep = (out / 'report.md').read_text()
  assert 'ATd, rule 3: **ATd: not run**' in rep
  cst = pd.read_csv(out / 'cost.csv')
  assert cst[cst.bucket == 'all'].wall_ratio.iloc[0] == pytest.approx(101 / 101)
  bad = new.assign(machine_type='g2-standard-4')
  write(bad, tmp_path / 'bad')
  r = run('tdt.py', ['--samples', str(tmp_path / 'bad' / 'samples.csv'), '--main', str(main), '--rcx', str(rcx),
                     '--targets', str(t), '--out', str(tmp_path / 'o2'), '--replicates', '50'])
  assert r.returncode != 0 and 'check 1 or 2 failed' in r.stderr
