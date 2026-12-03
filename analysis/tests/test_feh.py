"""Follow-up 23 (label feh; analysis/feh.py): synthetic featurise-only sessions (four follow-up 5 hosts and the
Sapphire Rapids host), the checks that stop and those that are only reported, the comparison and the decision, and the
plan. No follow-up 23 output exists or is read."""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'harness'))
import feh  # noqa: E402
import run_plan  # noqa: E402

TARGETS = ['T1', 'T2']
SEEDS = [1, 2]
NAMES = {'feat_milan': 'milan', 'feat_genoa': 'genoa', 'feat_cascadelake': 'cascadelake', 'feat_icelake': 'icelake'}


def make_session(root, name, python='3.12.15', cpu=('6', '106'), changed=None, ccd=feh.CCD_SHA256, drop=None):
  s = root / name
  (s / 'featurise').mkdir(parents=True)
  (s / 'ccd.json').write_text(json.dumps({'used_sha256': ccd}))
  (s / 'featurise' / 'host.json').write_text(json.dumps({
      'python': python, 'packages': {'numpy': '2.4.1', 'rdkit': '2025.9.4', 'scipy': '1.17.0',
                                     'alphafold3': '3.0.5.dev0+g85c4d20.d20261018'},
      'cpu': 'Intel Xeon', 'cpuinfo': {'cpu family': cpu[0], 'model': cpu[1], 'stepping': 8, 'avx512f': True},
      'cpu_count': 22, 'gce_machine_type': 'c3-standard-22'}))
  for t in TARGETS:
    (s / 'featurise' / t / 'arrays').mkdir(parents=True)
    lines = []
    for seed in SEEDS:
      if drop == (t, seed):
        continue
      arrays = {'msa': np.arange(6, dtype=np.float32), 'token_index': np.arange(3)}
      if changed == (t, seed):
        arrays['msa'] = arrays['msa'] + np.float32(1e-6)
      np.savez(s / 'featurise' / t / 'arrays' / f'seed-{seed}.npz', **arrays)
      entries = [{'name': k, 'sha256': str(hash(v.tobytes())), 'model_input': True, 'shape': list(v.shape)}
                 for k, v in arrays.items()]
      entries.append({'name': 'empty_output_struc', 'sha256': 'host', 'model_input': False, 'shape': []})
      lines.append(json.dumps({'target': t, 'seed': seed, 'run_input_sha256': f'in-{t}-{seed}', 'arrays': entries,
                               'error': None}))
    (s / 'featurise' / t / 'features.jsonl').write_text('\n'.join(lines) + '\n')
  return name


def setup(tmp_path, **kw):
  root = tmp_path / 'af3'
  old = [make_session(root, f'20261018T16164{i}Z_cpu_{n}') for i, n in enumerate(NAMES)]
  new = make_session(root, '20261210T100000Z_cpu_feh_spr', python='3.12.16', cpu=('6', '143'), **kw)
  (tmp_path / 'feat.txt').write_text('\n'.join(old) + '\n')
  (tmp_path / 'feh.txt').write_text(new + '\n')
  pd.DataFrame({'pdb_id': TARGETS}).to_csv(tmp_path / 'manifest.csv', index=False)
  return root


def run(tmp_path, root):
  out = tmp_path / 'out'
  r = subprocess.run([sys.executable, str(REPO / 'analysis' / 'feh.py'), '--sessions', str(tmp_path / 'feh.txt'),
                      '--feat-sessions', str(tmp_path / 'feat.txt'), '--root', str(root),
                      '--manifest', str(tmp_path / 'manifest.csv'), '--seeds', '1,2', '--out', str(out)],
                     capture_output=True, text=True, cwd=REPO)
  return r, out


def test_identical_inputs_exclude_the_host_and_python_is_only_reported(tmp_path):
  r, out = run(tmp_path, setup(tmp_path))
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
  dec = json.loads((out / 'decision.json').read_text())
  assert dec['reading'] == feh.IDENTICAL and dec['model_inputs'] == {'compared': 8, 'identical': 8, 'different': 0,
                                                                       'units_with_a_difference': 0}
  chk = pd.read_csv(out / 'checks.csv').set_index('check')
  assert chk.loc['5 against follow-up 5: Python', 'detail'].startswith('reported')
  assert chk.loc['6 the host is Sapphire Rapids (cpu family 6, model 143)', 'detail'] == 'pass'
  hosts = pd.read_csv(out / 'hosts.csv')
  assert list(hosts.family)[-1] == feh.NEW and len(hosts) == 5


def test_a_changed_array_is_listed_with_its_difference(tmp_path):
  r, out = run(tmp_path, setup(tmp_path, changed=('T2', 1)))
  assert r.returncode == 0, r.stderr[-2000:]
  dec = json.loads((out / 'decision.json').read_text())
  assert dec['reading'] == feh.DIFFER and dec['model_inputs']['different'] == 1
  d = pd.read_csv(out / 'differences.csv')
  assert list(d.feature) == ['msa'] and d.arrays_compared.iloc[0] and 0 < d.max_abs_difference.iloc[0] < 1e-5


def test_a_missing_unit_or_another_ccd_stops(tmp_path):
  r, _ = run(tmp_path, setup(tmp_path, drop=('T1', 2)))
  assert r.returncode != 0 and 'nothing is compared' in r.stderr
  r, _ = run(tmp_path / 'b', setup(tmp_path / 'b', ccd='0' * 64))
  assert r.returncode != 0


def test_the_plan_is_follow_up_5s_on_sapphire_rapids():
  plans = sorted((REPO / 'harness' / 'plans' / 'feh').glob('*.yaml'))
  assert len(plans) == 1
  p = plans[0]
  d = run_plan.expand(p, 'cpu', REPO / 'inputs' / 'feat' / 'manifest.csv')
  icelake = run_plan.expand(REPO / 'harness' / 'plans' / 'feat' / 'feat_icelake.yaml', 'cpu',
                            REPO / 'inputs' / 'feat' / 'manifest.csv')
  assert d['featurise_only'] and d['host']['machine_type'] == 'c3-standard-22'
  assert d['host']['min_cpu_platform'] == 'Intel Sapphire Rapids' and d['label'] == 'feh'
  assert d['targets'] == icelake['targets'] and d['seeds'] == icelake['seeds'] == [1, 2, 3, 4, 5]
  assert d['ccd_sha256'] == icelake['ccd_sha256'] == feh.CCD_SHA256 and d['processes'] == 90
