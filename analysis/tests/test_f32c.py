"""Follow-up 32 (label f32c; analysis/f32c.py): synthetic tests of the pairs of the row, of the agree rule and the
generality sentence (follow-up 14's threshold, through fu14.agree_table with this row's pairs), of the memory check,
and of an end-to-end run on synthetic per-sample tables. analysis/fu14.py is left as it was. No follow-up 32 output
exists or is read."""
import pathlib
import sys

import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'analysis' / 'tests'))
import f32c  # noqa: E402
import fu14  # noqa: E402
from test_rcn import T4, rows, run, targets_csv, write  # noqa: E402

S = [1, 2]
CPU = dict(machine='n2-highmem-16', device='TFRT_CPU_0')
ARMS = {'V5f': ('V5h', 'tpu_xla_fu13_f32', 'v5litepod-1', 'TPU v5 lite', 'fu14', 'f32'),
        'V6f': ('V6h', 'tpu_xla_fu13_f32', 'ct6e-standard-1t', 'TPU v6 lite', 'fu13', 'why'),
        'Gf': ('Gh', 'l4_xla_fu13_f32', 'g2-standard-8', 'NVIDIA L4', 'fu13', 'why'),
        'GTf': ('GTh', 'l4_triton_fu24_f32', 'g2-standard-8', 'NVIDIA L4', 'trf', 'trf'),
        'Af': ('Ah', 'a100_xla_fu14_f32', 'a2-ultragpu-1g', 'NVIDIA A100-SXM4-80GB', 'fu14', 'f32'),
        'Hf': ('Hh', 'h100_xla_fu14_f32', 'a3-highgpu-1g', 'NVIDIA H100 80GB HBM3', 'fu14', 'f32')}


def test_the_pairs_and_the_threshold_are_the_row():
  assert f32c.PRIMARY == [('V5f', 'Cf'), ('V6f', 'Cf'), ('Gf', 'Cf'), ('Af', 'Cf'), ('Hf', 'Cf')]
  assert f32c.SECONDARY == [('GTf', 'Cf')]
  assert fu14.THRESHOLD == 0.05 and f32c.SEEDS == [1, 2]
  assert [s[0] for s in f32c.specs()] == ['HW(V5f,Cf)', 'HW(V6f,Cf)', 'HW(Gf,Cf)', 'HW(Af,Cf)', 'HW(Hf,Cf)',
                                          'HW(GTf,Cf)', 'F(C)']
  assert [s[4] for s in f32c.specs()] == [True, True, True, True, True, False, False]   # the primary pairs


def test_fu14_is_restored_after_the_pairs_are_patched():
  saved = (list(fu14.PAIRS), list(fu14.PRIMARY), list(fu14.SECONDARY))
  with f32c.pairs_of_this_row():
    assert fu14.PAIRS == f32c.PAIRS and fu14.PRIMARY == f32c.PRIMARY
  assert (list(fu14.PAIRS), list(fu14.PRIMARY), list(fu14.SECONDARY)) == saved
  assert len(fu14.PAIRS) == 10 and ('V5f', 'V6f') in fu14.PAIRS      # follow-up 14's ten pairs


def test_the_agree_rule_and_the_generality_sentence():
  def table(highs):
    con = pd.DataFrame([{'contrast': fu14.hw(p, q), 'statistic': 'flip_top1', 'estimate': 0.01, 'ci_low': 0.0,
                         'ci_high': h, 'n': 120, 'n_targets': 60} for (p, q), h in zip(f32c.PAIRS, highs)])
    with f32c.pairs_of_this_row():
      return fu14.agree_table(con)
  a = table([0.02, 0.03, 0.049, 0.04, 0.03, 0.06])
  assert list(a.reading) == ['agree'] * 5 + ['agreement not shown']
  assert list(a.role) == ['primary'] * 5 + ['secondary']
  assert f32c.generality(a) == f32c.AGREE_SENTENCE + ' (all 5 primary pairs agree)'
  b = table([0.02, 0.08, 0.03, 0.04, 0.03, 0.01])
  assert f32c.generality(b).startswith('not shown for every accelerator: agree HW(V5f,Cf), HW(Gf,Cf)')
  assert 'not HW(V6f,Cf)' in f32c.generality(b)
  assert fu14.agree_reading(float('nan')) == 'not computed'


def test_the_memory_check_reads_the_max_rss_against_the_machine():
  proc = pd.DataFrame([{'condition': 'Cf', 'bucket': 1024, 'max_rss_bytes': 90 * 2 ** 30, 'failure': ''},
                       {'condition': 'Cf', 'bucket': 1024, 'max_rss_bytes': 100 * 2 ** 30, 'failure': ''},
                       {'condition': 'Cf', 'bucket': 256, 'max_rss_bytes': 20 * 2 ** 30, 'failure': ''}])
  mem = f32c.memory_table(proc).set_index('bucket')
  assert mem.loc[1024].max_rss_gib_max == pytest.approx(100.0)
  assert mem.loc[1024].share_of_limit_max == pytest.approx(100 / 128)
  assert mem.loc[256].n == 1 and mem.loc[1024].out_of_memory == 0
  chk = f32c.check_memory(f32c.memory_table(proc))[0]
  assert 'largest max RSS 100.0 GiB' in chk['value'] and chk['detail'] == 'reported'
  assert f32c.check_memory(pd.DataFrame())[0]['value'] == 'no process'


def arms_folders(tmp_path, flips=None):
  """samples.csv of the float32 arms (follow-ups 13, 14 and 24) and of the bfloat16 arms (follow-up 4, the main
  study, follow-ups 3 and 9), each in its own folder."""
  flips = flips or {}
  byfolder = {}
  for arm, (code, config, machine, device, where, label) in ARMS.items():
    df = rows(label, code, config, [('r1', S)], T4, f'{machine[:4]}_{label}_{arm.lower()}', machine=machine,
              device=device, rng_seed=7, flip=flips.get(arm))
    byfolder.setdefault(where, []).append(df)
  bf = {'cpu60': [rows('cpu60', 'C', 'cpu_xla', [('r1', S)], T4, 'cpu_cpu60_c', rng_seed=9, **CPU)],
        'main': [rows('main', p, c, [('r1', S)], T4, f'x_main_{p.lower()}', rng_seed=8,
                      machine=m, device=d)
                 for p, c, m, d in (('V5', 'tpu_xla', 'v5litepod-1', 'TPU v5 lite'),
                                    ('V6', 'tpu_xla', 'ct6e-standard-1t', 'TPU v6 lite'),
                                    ('G', 'l4_xla', 'g2-standard-8', 'NVIDIA L4'))],
        'a100': [rows('a100', 'A', 'a100_xla', [('r1', S)], T4, 'a100_a100_a', rng_seed=8,
                      machine='a2-ultragpu-1g', device='NVIDIA A100-SXM4-80GB')],
        'h100': [rows('h100', 'H', 'h100_xla', [('r1', S)], T4, 'h100_h100_h', rng_seed=8,
                      machine='a3-highgpu-1g', device='NVIDIA H100 80GB HBM3')]}
  for k, v in bf.items():
    byfolder.setdefault(k, []).extend(v)
  out = {}
  for where, frames in byfolder.items():
    out[where] = write(pd.concat(frames, ignore_index=True), tmp_path / where)
  pairs = pd.DataFrame([{'contrast': n, 'target': t, 'seed_a': s, 'seed_b': s, 'flip_top1': s == 1,
                         'flip_success': False, 'flip_matters': False}
                        for n in ('HW(V5,C)', 'HW(V6,C)', 'HW(G,C)', 'HW(A,C)') for t in T4 for s in S])
  write(pairs, out['cpu60'], 'pairs_seed.csv')
  return out


def analyse(tmp_path, folders, t, out, cf=None):
  write(cf if cf is not None else rows('f32c', 'C', 'cpu_xla_f32', [('r1', S)], T4, 'cpu_f32c_cf', rng_seed=7, **CPU),
        tmp_path / 'new')
  args = ['--samples', str(tmp_path / 'new' / 'samples.csv'), '--targets', str(t), '--out', str(out),
          '--replicates', '200']
  for k in ('fu14', 'fu13', 'trf', 'cpu60', 'main', 'a100', 'h100'):
    args += [f'--{k}', str(folders[k])]
  return run('f32c.py', args)


def test_end_to_end_every_pair_agrees(tmp_path):
  """Cf is built with the same ranking scores as the float32 arms, so no pair flips and all five primary pairs
  agree."""
  t = targets_csv(tmp_path / 't.csv', T4)
  folders = arms_folders(tmp_path)
  out = tmp_path / 'out'
  r = analyse(tmp_path, folders, t, out)
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  agree = pd.read_csv(out / 'agree.csv')
  assert len(agree) == 6 and (agree.flip_top1 == 0).all()
  assert list(agree.reading) == ['agree'] * 6
  rep = (out / 'report.md').read_text()
  assert f32c.AGREE_SENTENCE in rep and 'all 5 primary pairs agree' in rep
  con = pd.read_csv(out / 'contrasts.csv')
  assert 'F(C)' in set(con.contrast)
  minus = pd.read_csv(out / 'minus_bf16.csv')
  assert 'HW(Gf,Cf) minus HW(G,C)' in set(minus.comparison)
  assert minus[(minus.comparison == 'HW(Gf,Cf) minus HW(G,C)')
               & (minus.statistic == 'flip_top1')].estimate.iloc[0] == pytest.approx(-0.5)
  for name in ('checks', 'checks_detail', 'completeness', 'agree', 'f_c', 'success', 'main_output', 'memory',
               'cost', 'stack', 'pairs_seed', 'pairs_sample', 'counts'):
    assert (out / f'{name}.csv').is_file(), name


def test_end_to_end_one_pair_does_not_agree(tmp_path):
  """Cf flips the top two samples of every (target, seed) against Hf alone, so HW(Hf,Cf) does not agree and the
  generality sentence is not written."""
  t = targets_csv(tmp_path / 't.csv', T4)
  folders = arms_folders(tmp_path, flips={'Hf': lambda tt, s: True})
  out = tmp_path / 'out'
  r = analyse(tmp_path, folders, t, out)
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  agree = pd.read_csv(out / 'agree.csv').set_index('pair')
  assert agree.loc['HW(Hf,Cf)'].flip_top1 == pytest.approx(1.0)
  assert agree.loc['HW(Hf,Cf)'].reading == 'agreement not shown'
  assert agree.loc['HW(Gf,Cf)'].reading == 'agree'
  rep = (out / 'report.md').read_text()
  assert f32c.AGREE_SENTENCE not in rep and 'not HW(Hf,Cf)' in rep
  mo = pd.read_csv(out / 'main_output.csv').set_index('sides')
  assert mo.loc['Cf r1 against Hf r1'].main_output_differs == len(T4)
  assert mo.loc['Cf r1 against Gf r1'].main_output_differs == 0


def test_a_wrong_configuration_or_machine_stops_the_analysis(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  folders = arms_folders(tmp_path)
  bad = rows('f32c', 'C', 'cpu_xla', [('r1', S)], T4, 'cpu_f32c_cf', rng_seed=7, **CPU)
  r = analyse(tmp_path, folders, t, tmp_path / 'o2', cf=bad)
  assert r.returncode != 0 and 'configurations not of follow-up 32' in r.stderr
  bad = rows('f32c', 'C', 'cpu_xla_f32', [('r1', S)], T4, 'cpu_f32c_cf', rng_seed=7,
             machine='n2-standard-16', device='TFRT_CPU_0')
  r = analyse(tmp_path, folders, t, tmp_path / 'o3', cf=bad)
  assert r.returncode != 0 and 'check 1 or 2 failed' in r.stderr


def test_check_4a_reads_the_float32_trunk_from_the_settings():
  """The trunk's setting is bf16 of fu14.settings_of, read from the run folder (row of 2026-12-18)."""
  r = {'config': 'cpu_xla_f32', 'device_kind': 'cpu'}
  env = {'JAX_DEFAULT_MATMUL_PRECISION': 'highest'}
  assert f32c.want_settings(r, None, ('none', env))[0]
  assert not f32c.want_settings(r, None, (None, env))[0]
  assert not f32c.want_settings(r, None, ('none', {}))[0]


@pytest.mark.skipif(not list((REPO / 'results' / 'af3').glob('*_cpu_f32c_cf_001/cpu_xla_f32_*/*/af3_entry_stats.json')),
                    reason='follow-up 32 sessions not present')
def test_check_4a_passes_on_a_real_follow_up_32_process():
  stats = sorted((REPO / 'results' / 'af3').glob('*_cpu_f32c_cf_001/cpu_xla_f32_*/*/af3_entry_stats.json'))[-1]
  run, target = stats.parent.parent, stats.parent.name
  bf16, env = fu14.settings_of({'session': str(run), 'target': target}, pathlib.Path('/'))
  ok, desc = f32c.want_settings({'config': 'cpu_xla_f32', 'device_kind': 'cpu'}, None, (bf16, env))
  assert ok, desc
