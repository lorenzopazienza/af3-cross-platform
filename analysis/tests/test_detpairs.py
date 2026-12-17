"""Platform pairs with the deterministic flag (notes/analysis_plan.md section 10, row of 2026-12-17, label detpairs): the
seed pairs, the statistics, the exact bound, the checks and the confound table of analysis/detpairs.py on synthetic
per-sample tables and session records, with the registered tables built by the registered code (followup34.build,
contrasts.summarize). No real AlphaFold 3 output is read."""
import json
import pathlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
import contrasts  # noqa: E402
import detpairs  # noqa: E402
import followup34 as f34  # noqa: E402

ARGS = types.SimpleNamespace(replicates=200, seed=2026)
PILOT = [f'P{i:02d}' for i in range(10)]
REST = ['Q00', 'Q01']                     # targets outside the pilot, in the registered 60-target rows only
SESSION = {'G': '20261013T000000Z_l4_main_g_01', 'Gd': '20261013T000000Z_l4_main_gd_01',
           'A': '20261017T000000Z_a100_a100_a_01', 'H': '20261103T000000Z_h100_h100_h_01',
           'Ad': '20261113T000000Z_a100_f32_ad_01', 'Hd': '20261113T000000Z_h100_f32_hd_01'}
PYTHON = {'G': '3.12.15', 'Gd': '3.12.15', 'A': '3.12.15', 'H': '3.12.16', 'Ad': '3.12.16', 'Hd': '3.12.16'}


def samples(seed=0, same=()):
  """Rows of the six arms, r1 and r2 (r2 equals r1 in the flag arms, r1 plus noise in the others). Every arm draws its
  own scores, except that the arms of `same` share theirs (no flip between them)."""
  rng = np.random.default_rng(seed)
  rows, base = [], {}
  for c, (label, config, machine, device, _) in detpairs.ARMS.items():
    for rep in ('r1', 'r2'):
      for t in PILOT + (REST if c in ('G', 'A', 'H') else []):
        for s in detpairs.SEEDS:
          for k in range(5):
            key = ('same' if c in same else c, t, s, k)
            if key not in base:
              base[key] = (float(rng.random()), bool(rng.random() < 0.4))
            score, succ = base[key]
            if rep == 'r2' and c not in detpairs.DET_ARMS:
              score += float(rng.normal(0, 0.05))
            rows.append({'session': f'results/af3/{SESSION[c]}/{config}_rep1_seed{s}_fresh', 'label': label,
                         'platform': c, 'condition': c, 'config': config, 'attention': 'xla', 'machine_type': machine,
                         'device_kind': device, 'repetition': rep, 'target': t, 'seed': s, 'sample': k, 'exit_code': 0,
                         'ranking_score': score, 'm1_success': succ, 'm1_error': np.nan, 'iptm': 0.9,
                         'mean_plddt': 90.0, 'model_path': np.nan, 'num_recycles': 10, 'num_diffusion_samples': 5})
  return pd.DataFrame(rows)


def write_records(root, flags=None):
  """session.json of every run folder and the session records of the six arms."""
  for c, session in SESSION.items():
    config, machine = detpairs.ARMS[c][1:3]
    d = root / 'results' / 'af3' / session
    env = {'XLA_FLAGS': '--xla_gpu_enable_triton_gemm=false' +
                        (f' {detpairs.DET_FLAG}' if c in detpairs.DET_ARMS else '')}
    env = (flags or {}).get(c, env)
    for s in detpairs.SEEDS:
      r = d / f'{config}_rep1_seed{s}_fresh'
      r.mkdir(parents=True)
      (r / 'session.json').write_text(json.dumps({
          'xla_env': env, 'config': {'env': env}, 'probe': {'python': PYTHON[c]},
          'host': {'platform': 'Linux-x', 'cpu': 'Xeon', 'cpu_count': 8, 'gce_machine_type': machine}}))
    (d / 'setup.json').write_text(json.dumps({'packages': {'jax': '0.10.2'}}))
    (d / 'pip_freeze.txt').write_text('jax==0.10.2\n')
    (d / 'device_check.txt').write_text('Driver Version: 580.178.04 \n')
    (d / 'launch_record.txt').write_text(f'ZONE=first\nPROVISIONING=spot\nCOMMIT=abcdef0123\nZONE=zone-{c}\n')
    many = root / 'results' / 'af3' / '.many' / c
    many.mkdir(parents=True)
    (many / 'part.log').write_text(f'  image project/family-{c}\nsession: results/af3/{session}/\n')


def build(ok, specs):
  sp, sm, cons, _ = f34.build(ok, specs)
  return sp, contrasts.summarize(sp, sm, cons, ARGS)


def spec(name, a, b, ra='r1', rb='r1'):
  return (name, name.split('(')[0], (a, ra), (b, rb), False)


def make(root, flags=None, **kw):
  full = samples(**kw)
  ok = f34.union(full)
  pilot = ok[ok.target.isin(PILOT)].copy()
  t = {}
  t['main_sp'], _ = build(ok, [spec('RC(G)', 'G', 'G', rb='r2'), spec('RC(Gd)', 'Gd', 'Gd', rb='r2')])
  t['a100_sp'], t['a100_con'] = build(ok, [spec('RC(A)', 'A', 'A', rb='r2'), spec('HW(G,A)', 'G', 'A')])
  t['h100_sp'], t['h100_con'] = build(ok, [spec('RC(H)', 'H', 'H', rb='r2'), spec('HW(H,A)', 'H', 'A'),
                                           spec('HW(H,G)', 'H', 'G')])
  post = t['h100_con'].assign(targets='post-cutoff 39', estimate=-1.0)       # the rows check 4 must not pick
  t['h100_con'] = pd.concat([t['h100_con'].assign(targets='all 60'), post], ignore_index=True)
  t['fu14_sp'], t['fu14_con'] = build(pilot, [
      spec('RC(Ad)', 'Ad', 'Ad', rb='r2'), spec('RC(Hd)', 'Hd', 'Hd', rb='r2'), spec('DET(A)', 'A', 'Ad'),
      spec('DET(H)', 'H', 'Hd'), spec('RC(A) pilot', 'A', 'A', rb='r2'), spec('RC(H) pilot', 'H', 'H', rb='r2')])
  lists = {'arms': {c: [s] for c, s in SESSION.items()}, 'freeze': set(SESSION.values())}
  write_records(root, flags)
  d = full[(full.repetition == 'r1') & full.target.isin(PILOT)]
  return d, t, lists, pilot


def run(root, d, t, lists):
  return detpairs.run(d, t, lists, PILOT, root, root / 'out', ARGS)


def test_seed_pairs_and_rates_equal_the_registered_code(tmp_path):
  d, t, lists, pilot = make(tmp_path)
  sp, rates, chk, conf = run(tmp_path, d, t, lists)
  ref, con = build(pilot, [spec(detpairs.hw(a, b), a, b) for a, b, _ in detpairs.PAIRS])
  cols = ['contrast', 'target', 'seed_a', 'seed_b', 'top1_a', 'top1_b', 'success_a', 'success_b', 'flip_top1',
          'flip_success', 'flip_matters']
  pd.testing.assert_frame_equal(sp[cols].reset_index(drop=True), ref[cols].reset_index(drop=True), check_dtype=False)
  m = rates.merge(con, on=['contrast', 'statistic'], suffixes=('', '_ref'))
  assert len(m) == len(rates) == 18 and set(rates.n) == {50} and set(rates.n_targets) == {10}
  for col in ('estimate', 'ci_low', 'ci_high'):
    assert np.allclose(m[col], m[f'{col}_ref'], atol=1e-12)
  assert sp.flip_top1.any() and sp.flip_success.any()
  for f in ('pairs_seed.csv', 'rates.csv', 'checks.csv', 'sides.csv', 'confounds.csv', 'inputs.tsv', 'report.md'):
    assert (tmp_path / 'out' / f).is_file()


def test_exact_bound_only_for_rates_without_an_event(tmp_path):
  d, t, lists, _ = make(tmp_path, same=('Ad', 'Hd'))
  _, rates, _, _ = run(tmp_path, d, t, lists)
  zero = rates[rates.contrast == 'HW(Ad,Hd)']
  assert (zero.events == 0).all() and (zero.ci_high == 0).all()
  assert np.allclose(zero.upper_bound_95_one_sided_targets, 1 - 0.05 ** (1 / 10))
  assert rates[rates.events > 0].upper_bound_95_one_sided_targets.isna().all() and (rates.events > 0).any()


def test_confounds_name_what_differs(tmp_path):
  d, t, lists, _ = make(tmp_path)
  _, _, _, conf = run(tmp_path, d, t, lists)
  state = conf.set_index(['contrast', 'item']).state
  assert state['HW(Ad,Hd)', 'python'] == 'same' and state['HW(Ad,Hd)', 'follow_up'] == 'same'
  assert state['HW(Gd,Ad)', 'python'] == 'differs' and state['HW(Gd,Hd)', 'python'] == 'differs'
  assert state['HW(Gd,Ad)', 'image'] == 'differs' and state['HW(Gd,Ad)', 'driver'] == 'same'
  assert state['HW(G,A)', 'python'] == 'same' and state['HW(A,H)', 'python'] == 'differs'
  row = conf[(conf.contrast == 'HW(Ad,Hd)') & (conf.item == 'zone')].iloc[0]
  assert (row.side_a, row.side_b) == ('zone-Ad', 'zone-Hd')
  assert 'not recorded' not in set(conf.state)


def test_check_1_stops(tmp_path):
  d, t, lists, _ = make(tmp_path)
  with pytest.raises(SystemExit, match='check 1: Ad: sessions'):
    run(tmp_path, d, t, dict(lists, arms=dict(lists['arms'], Ad=['other'])))
  with pytest.raises(SystemExit, match='not in the freeze'):
    run(tmp_path, d, t, dict(lists, freeze=set(SESSION.values()) - {SESSION['Hd']}))
  with pytest.raises(SystemExit, match='nonzero exit code'):
    run(tmp_path, d.assign(exit_code=np.where(d.condition == 'H', 1, 0)), t, lists)
  with pytest.raises(SystemExit, match='machine_type'):
    run(tmp_path, d.assign(machine_type='g2-standard-8'), t, lists)


@pytest.mark.parametrize('arm,env', [
    ('Ad', {'XLA_FLAGS': '--xla_gpu_enable_triton_gemm=false'}), ('G', {'XLA_FLAGS': detpairs.DET_FLAG}),
    ('Hd', {'XLA_FLAGS': detpairs.DET_FLAG, 'JAX_DEFAULT_MATMUL_PRECISION': 'highest'})])
def test_check_1_reads_the_flag_of_every_run(tmp_path, arm, env):
  d, t, lists, _ = make(tmp_path, flags={arm: env})
  with pytest.raises(SystemExit, match=f'check 1: {arm}: '):
    run(tmp_path, d, t, lists)


def test_check_2_stops(tmp_path):
  d, t, lists, _ = make(tmp_path)
  with pytest.raises(SystemExit, match='check 2: Gd'):
    run(tmp_path, d[~((d.condition == 'Gd') & (d.target == 'P03') & (d.seed == 2) & (d['sample'] == 4))], t, lists)
  with pytest.raises(SystemExit, match='check 2: A: .*units differ'):
    run(tmp_path, d[~((d.condition == 'A') & (d.target == 'P03') & (d.seed == 2))], t, lists)


def test_check_3_stops(tmp_path):
  d, t, lists, _ = make(tmp_path)
  sp = t['fu14_sp'].copy()
  i = sp.index[sp.contrast == 'RC(Hd)'][0]
  sp.loc[i, 'top1_a'] = (sp.loc[i, 'top1_a'] + 1) % 5
  with pytest.raises(SystemExit, match='check 3: Hd'):
    run(tmp_path, d, dict(t, fu14_sp=sp), lists)


def test_check_4_stops(tmp_path):
  d, t, lists, _ = make(tmp_path)
  with pytest.raises(SystemExit, match='check 4: the registered RC'):
    run(tmp_path, d, dict(t, fu14_con=t['fu14_con'].assign(ci_high=t['fu14_con'].ci_high + 0.01)), lists)
  sp, con = t['h100_sp'].copy(), t['h100_con']
  i = sp.index[(sp.contrast == 'HW(H,G)') & (sp.target == 'P00')][0]
  sp.loc[i, 'top1_a'] = (sp.loc[i, 'top1_a'] + 1) % 5          # the flip columns, and so the flip rows, stay as they were
  with pytest.raises(SystemExit, match=r'check 4: the seed pairs of HW\(G,H\)'):
    run(tmp_path, d, dict(t, h100_sp=sp, h100_con=con), lists)


def test_session_list():
  arms = detpairs.arm_sessions((REPO / detpairs.SESSIONS).read_text())
  assert list(arms) == ['G', 'Gd', 'A', 'H', 'Ad', 'Hd']
  assert {c: len(s) for c, s in arms.items()} == {'G': 3, 'Gd': 4, 'A': 2, 'H': 3, 'Ad': 5, 'Hd': 5}
