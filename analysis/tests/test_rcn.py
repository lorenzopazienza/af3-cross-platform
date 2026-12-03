"""Follow-ups 25, 26 and 27 (labels rch, rcc, rco; analysis/rcn.py): synthetic tests of the exact bound, the readings,
the extras and an end-to-end run of each label on synthetic per-sample tables. No output of these follow-ups exists or
is read. The helpers rows() and write() also serve analysis/tests/test_tdt.py and test_trf.py."""
import math
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
import rcn  # noqa: E402

T4 = ['7BTT', '7NP6', '8G6P', '7U3J']     # 7BTT, 7NP6 and 7U3J are main-study C targets


class Args:
  seed, replicates = 2026, 300


def rows(label, platform, config, cond_rep_seeds, targets, session_tag, flip=None, machine='g2-standard-8',
         device='NVIDIA L4', attention='xla', rng_seed=0, bucket=256):
  """Synthetic collect.py rows: five samples per (target, seed); ranking scores from rng_seed; flip(target, seed)
  True swaps the top two samples (a top-1 flip against a table made with the same rng_seed and no flip)."""
  rng = np.random.default_rng(rng_seed)
  out = []
  for rep, seeds in cond_rep_seeds:
    for t in targets:
      for s in seeds:
        scores = sorted(rng.random(5), reverse=True)
        if flip is not None and flip(t, s):
          scores[0], scores[1] = scores[1], scores[0]
        succ = [k % 2 == 0 for k in range(5)]
        n = int(rep[1:])
        sess = f'results/af3/2026120{n}T00000{n}Z_{session_tag}_{n:02d}/{config}_rep{n}_seed{s}_fresh'
        for k in range(5):
          out.append({'session': sess, 'run': f'{config}_rep{n}_seed{s}_fresh', 'label': label, 'platform': platform,
                      'config': config, 'attention': attention, 'device_kind': device, 'machine_type': machine,
                      'target': t, 'bucket': bucket, 'num_tokens': 200, 'seed': s, 'repetition': rep, 'sample': k,
                      'num_recycles': 10, 'num_diffusion_samples': 5, 'exit_code': 0, 'failure': '',
                      'ranking_score': scores[k], 'm1_success': succ[k], 'mean_plddt': 80.0, 'iptm': 0.8,
                      'model_path': np.nan, 'wall_s': 100.0 + n, 'compile_s': 20.0, 'compiled_needed_bytes': 1e9,
                      'alloc_peak_reserved_bytes': 2e9, 'compiled_peak_bytes': 1e9, 'compiled_args_bytes': 1e8,
                      'device_bytes_limit': 2e10})
  return pd.DataFrame(out)


def write(df, folder, name='samples.csv'):
  folder = pathlib.Path(folder)
  folder.mkdir(parents=True, exist_ok=True)
  df.to_csv(folder / name, index=False)
  return folder


def targets_csv(path, targets, pilot=()):
  pd.DataFrame({'pdb_id': targets, 'pilot': ['yes' if t in pilot else 'no' for t in targets]}).to_csv(path, index=False)
  return path


def run(module, args):
  return subprocess.run([sys.executable, str(REPO / 'analysis' / module)] + args, capture_output=True, text=True,
                        cwd=REPO)


# ---------------------------------------------------------------- exact bound and readings

def test_clopper_pearson_upper_bound():
  assert rcn.cp_upper(0, 6) == pytest.approx(0.3930, abs=1e-4)          # the paper's 39% on 6 targets
  assert rcn.cp_upper(0, 60) == pytest.approx(0.0487, abs=1e-4)
  assert rcn.cp_upper(0, 54) == pytest.approx(1 - 0.05 ** (1 / 54))
  u = rcn.cp_upper(1, 60)
  assert rcn.binom_cdf(1, 60, u) == pytest.approx(0.05, abs=1e-9) and 0.07 < u < 0.08
  assert rcn.cp_upper(3, 3) == 1.0 and math.isnan(rcn.cp_upper(0, 0))


def test_identity_and_shrink_readings():
  assert rcn.identity_reading({'units': 300, 'identical': 300, 'value': ''}) == rcn.BIT_IDENTICAL
  r = rcn.identity_reading({'units': 300, 'identical': 298, 'value': 'x'})
  assert r.startswith('not bit-identical: 2 of 300')
  assert rcn.identity_reading({'units': 0, 'identical': 0, 'value': ''}) == 'not run'
  assert rcn.shrink_reading(0.001) == rcn.SHRINK_NOT and rcn.shrink_reading(0.0) == rcn.SHRINK
  assert rcn.beyond_reading(0.01) == 'beyond recompilation' and rcn.beyond_reading(-0.01) == 'not beyond recompilation'


def test_bound_table_counts_targets_with_a_change_and_adds_the_six():
  det = [{'target': t, 'seed': s, 'status': 'identical'} for t in ('A', 'B', 'C') for s in (1, 2)]
  det[1]['status'] = 'differ'
  det[4]['status'] = 'missing'
  b = rcn.bound_table(det).set_index('n_targets')
  assert b.loc[3, 'targets_with_a_change'] == 2 and b.loc[3, 'targets_with_a_differing_file'] == 1
  assert b.loc[9, 'upper_bound_95_one_sided'] == pytest.approx(rcn.cp_upper(2, 9))
  assert rcn.statement('rcc', {'C': 'not bit-identical: x'}, rcn.bound_table(det)).startswith('CPU recompilation not')
  ok = rcn.bound_table([{'target': t, 'seed': 1, 'status': 'identical'} for t in range(54)])
  s = rcn.statement('rcc', {'C': rcn.BIT_IDENTICAL}, ok)
  assert s.startswith('CPU recompilation bit-identical on all 60 targets') and '4.9%' in s


def test_main_c_pairs_are_the_six_targets_without_flips():
  p = rcn.main_c_pairs()
  assert len(p) == 12 and set(p.target) == set(rcn.MAIN_C_TARGETS) and not p[rcn.contrasts.FLIP_STATS].any().any()


def test_conditions_of_each_label():
  assert rcn.condition_of('rch', 'tpu_xla_highest', 'V6h') == 'V6h' and rcn.condition_of('rch', 'l4_xla', 'G') is None
  assert rcn.condition_of('rco', 'tpu_xla', 'V5') == 'V5o' and rcn.condition_of('rco', 'tpu_xla', 'V6') == 'V6o'
  assert rcn.condition_of('rcc', 'cpu_xla', 'C') == 'C'


def test_extras_rch_reads_with_the_measured_term():
  sp = pd.DataFrame([{'contrast': 'RC(V6h)', 'target': t, 'seed_a': s, 'seed_b': s, 'flip_top1': False,
                      'flip_success': False, 'flip_matters': False} for t in range(30) for s in range(1, 6)])
  hwh = sp.assign(contrast='HWh(V6,G)', flip_top1=[i % 5 == 0 for i in range(len(sp))])
  ext = rcn.extras('rch', sp, {'HWh(V6,G)': hwh}, Args)
  top = ext[(ext.quantity == 'HWh(V6,G) minus RC(V6h)') & (ext.statistic == 'flip_top1')].iloc[0]
  assert top.estimate == pytest.approx(0.2) and top.reading == rcn.SHRINK_NOT


# ---------------------------------------------------------------- end to end

def test_rch_end_to_end(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  main = write(pd.concat([rows('main', 'V6h', 'tpu_xla_highest', [('r1', [1, 2])], T4, 'v6e_main_v6h',
                               machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=1),
                          rows('main', 'Gh', 'l4_xla_highest', [('r1', [1, 2])], T4, 'l4_main_gh', rng_seed=2)]),
               tmp_path / 'main')
  prec5 = write(pd.concat([rows('prec5', 'V6h', 'tpu_xla_highest', [('r1', [3, 4, 5])], T4, 'v6e_prec5_v6h5',
                                machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=3),
                           rows('prec5', 'Gh', 'l4_xla_highest', [('r1', [3, 4, 5])], T4, 'l4_prec5_gh5', rng_seed=4)]),
                tmp_path / 'prec5')
  new = pd.concat([rows('rch', 'V6h', 'tpu_xla_highest', [('r2', [1, 2])], T4, 'v6e_rch_v6h_r2',
                        machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=1),
                   rows('rch', 'V6h', 'tpu_xla_highest', [('r2', [3, 4, 5])], T4, 'v6e_rch_v6h_r2b',
                        machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=3),
                   rows('rch', 'Gh', 'l4_xla_highest', [('r2', [1, 2])], T4, 'l4_rch_gh_r2', rng_seed=2,
                        flip=lambda tt, s: tt == '7BTT' and s == 1),
                   rows('rch', 'Gh', 'l4_xla_highest', [('r2', [3, 4, 5])], T4, 'l4_rch_gh_r2b', rng_seed=4)])
  write(new, tmp_path / 'new')
  out = tmp_path / 'out'
  r = run('rcn.py', ['--label', 'rch', '--samples', str(tmp_path / 'new' / 'samples.csv'), '--main', str(main),
                     '--prec5', str(prec5), '--targets', str(t), '--out', str(out), '--replicates', '200'])
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  rates = pd.read_csv(out / 'rates.csv')
  gh = rates[(rates.contrast == 'RC(Gh)') & (rates.statistic == 'flip_top1')].iloc[0]
  v6 = rates[(rates.contrast == 'RC(V6h)') & (rates.statistic == 'flip_top1')].iloc[0]
  assert gh.estimate == pytest.approx(1 / 20) and v6.estimate == 0 and gh.n_targets == 4
  comp = pd.read_csv(out / 'completeness.csv')
  assert (comp.status == 'complete').all() and len(comp) == 10
  chk = pd.read_csv(out / 'checks.csv').set_index('check')
  assert chk.loc['2b the machine type is the r1\'s'].detail.eq('pass').all()
  assert 'not bit-identical' in (out / 'report.md').read_text()     # no output files: rule 1 does not hold


def test_rcc_end_to_end_and_the_stop(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  cpu = write(rows('cpu60', 'C', 'cpu_xla', [('r1', [1, 2])], ['8G6P'], 'cpu_cpu60_8g6p', machine='n2-highmem-16',
                   device='TFRT_CPU_0', rng_seed=5), tmp_path / 'cpu60')
  pairs = pd.DataFrame([{'contrast': 'HW(G,C)', 'target': tt, 'seed_a': s, 'seed_b': s, 'flip_top1': tt == '8G6P',
                         'flip_success': False, 'flip_matters': False} for tt in rcn.MAIN_C_TARGETS + ['8G6P']
                        for s in (1, 2)])
  write(pairs, cpu, 'pairs_seed.csv')
  new = rows('rcc', 'C', 'cpu_xla', [('r2', [1, 2])], ['8G6P'], 'cpu_rcc_c_r2', machine='n2-highmem-16',
             device='TFRT_CPU_0', rng_seed=5)
  write(new, tmp_path / 'new')
  out = tmp_path / 'out'
  r = run('rcn.py', ['--label', 'rcc', '--samples', str(tmp_path / 'new' / 'samples.csv'), '--cpu60', str(cpu),
                     '--targets', str(t), '--out', str(out), '--replicates', '200'])
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  b = pd.read_csv(out / 'bound.csv')
  assert list(b.n_targets) == [1, 7] and (b.targets_with_a_change == 1).all()    # no files: a change, conservatively
  ext = pd.read_csv(out / 'extra.csv')
  assert ext[ext.statistic == 'flip_top1'].n_targets.iloc[0] == 7
  rates = pd.read_csv(out / 'rates.csv')
  assert set(rates.targets) == {'this follow-up', '60 (with the 6 main-study targets)'}
  bad = new.assign(machine_type='n2-standard-16')
  write(bad, tmp_path / 'bad')
  r = run('rcn.py', ['--label', 'rcc', '--samples', str(tmp_path / 'bad' / 'samples.csv'), '--cpu60', str(cpu),
                     '--targets', str(t), '--out', str(tmp_path / 'o2'), '--replicates', '50'])
  assert r.returncode != 0 and 'check 1 or 2 failed' in r.stderr


def test_rco_end_to_end(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  msa = write(pd.concat([rows('msa', 'V5', 'tpu_xla', [('r1', [1, 2, 3, 4, 5])], T4, 'v5e_msa_v5o',
                              machine='v5litepod-1', device='TPU v5 lite', rng_seed=6),
                         rows('msa', 'V6', 'tpu_xla', [('r1', [1, 2, 3, 4, 5])], T4, 'v6e_msa_v6o',
                              machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=7)]), tmp_path / 'msa')
  pairs = pd.DataFrame([{'contrast': n, 'target': tt, 'seed_a': s, 'seed_b': s, 'flip_top1': s == 1,
                         'flip_success': False, 'flip_matters': False}
                        for n in ('HW(V5o,V6o)', 'HW(V6o,Go)', 'RC(Go)') for tt in T4 for s in range(1, 6)])
  write(pairs, msa, 'pairs_seed.csv')
  new = pd.concat([rows('rco', 'V5', 'tpu_xla', [('r2', [1, 2, 3, 4, 5])], T4, 'v5e_rco_v5o_r2', machine='v5litepod-1',
                        device='TPU v5 lite', rng_seed=6),
                   rows('rco', 'V6', 'tpu_xla', [('r2', [1, 2, 3, 4, 5])], T4, 'v6e_rco_v6o_r2',
                        machine='ct6e-standard-1t', device='TPU v6 lite', rng_seed=7)])
  write(new, tmp_path / 'new')
  out = tmp_path / 'out'
  r = run('rcn.py', ['--label', 'rco', '--samples', str(tmp_path / 'new' / 'samples.csv'), '--msa', str(msa),
                     '--targets', str(t), '--out', str(out), '--replicates', '200'])
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  ext = pd.read_csv(out / 'extra.csv')
  top = ext[(ext.quantity == 'HW(V5o,V6o) minus RC(V5o)') & (ext.statistic == 'flip_top1')].iloc[0]
  assert top.estimate == pytest.approx(0.2) and top.reading == 'beyond recompilation'
  rates = pd.read_csv(out / 'rates.csv')
  assert (rates[rates.statistic == 'flip_top1'].estimate == 0).all()
