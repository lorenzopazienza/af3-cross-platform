"""analysis/main_output_f32.py on synthetic arms: main output, changes, success, agreement, checks."""
import pathlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
import main_output_f32 as mo  # noqa: E402
import winners as w  # noqa: E402


def arm(scores_by_target, success_seed_sample=None):
  rows = []
  for t, top in scores_by_target.items():
    for seed in mo.SEEDS:
      for k in range(mo.K):
        score = 0.5 + 0.01 * k + 0.001 * seed
        if (seed, k) == top:
          score = 0.99
        rows.append({'target': t, 'seed': seed, 'sample': k, 'ranking_score': score,
                     'm1_success': str((seed, k) == (success_seed_sample or top)), 'm1_ligand_rmsd': 1.0,
                     'm1_pb_valid': 'True', 'model_path': f'{t}/{seed}/{k}'})
  return pd.DataFrame(rows)


@pytest.fixture
def small(monkeypatch):
  monkeypatch.setattr(mo, 'N_TARGETS', 2)
  monkeypatch.setattr(w, 'POSE_RMSD', lambda task: (0.0 if task[1] == task[2] else 3.0, None))
  base = {'T1': (1, 0), 'T2': (2, 1)}
  arms = {}
  for trunk in mo.ARMS:
    for a in mo.ACCEL:
      top = dict(base)
      if trunk == 'float32' and a == 'H':
        top['T1'] = (3, 4)       # the H100 returns another sample on T1
      arms[(trunk, a)] = arm(top)
  return arms


def test_main_output_takes_the_highest_score_and_breaks_ties_low():
  d = arm({'T1': (4, 2)})
  assert (int(w.main_output(d).seed), int(w.main_output(d)['sample'])) == (4, 2)
  d.loc[(d.seed == 1) & (d['sample'] == 0), 'ranking_score'] = 0.99    # exact tie with (4, 2)
  assert (int(w.main_output(d).seed), int(w.main_output(d)['sample'])) == (1, 0)


def test_changes_success_and_agreement(small, tmp_path):
  args = types.SimpleNamespace(replicates=200, seed=2026, jobs=1)
  monkey_checks = mo.checks_table
  mo.checks_table = lambda pairs, arms_t, root: pd.DataFrame()
  try:
    df, pairs, arms_t, agree, poses, chk = mo.run(small, tmp_path, args)
  finally:
    mo.checks_table = monkey_checks
  f = pairs[pairs.trunk == 'float32'].set_index('pair')
  assert f.loc['A-H', 'changed_n'] == 1 and f.loc['V5-V6', 'changed_n'] == 0
  assert int(f.changed_n.sum()) == 4                     # every pair with the H100, on T1
  assert f.loc['A-H', 'success_changed_n'] == 0          # both returned samples succeed
  b = pairs[pairs.trunk == 'bfloat16']
  assert int(b.changed_n.sum()) == 0
  ag = agree.set_index('trunk')
  assert ag.loc['float32', 'all_five_same_n'] == 1 and ag.loc['bfloat16', 'all_five_same_n'] == 2
  assert (arms_t.success_rate == 1.0).all()
  u = df[(df.source == 'float32') & (df.contrast == 'A-H') & (df.target == 'T1')].iloc[0]
  assert u.pose_rmsd == 3.0 and u.distinct == 1.0
  assert (tmp_path / 'report.md').exists() and (tmp_path / 'units.csv').exists()


def test_check_1_stops_on_a_missing_sample(small):
  d = small[('float32', 'V5')]
  with pytest.raises(SystemExit, match='check 1'):
    mo.check_arm(d.iloc[1:], 'float32', 'V5')


def test_check_2_stops_on_another_count():
  pairs = pd.DataFrame([{'trunk': 'bfloat16', 'pair': 'V5-V6', 'changed_n': 15},
                        {'trunk': 'bfloat16', 'pair': 'V6-G', 'changed_n': 25}])
  arms_t = pd.DataFrame([{'trunk': 'bfloat16', 'arm': 'V6', 'success_n': 42},
                         {'trunk': 'bfloat16', 'arm': 'G', 'success_n': 46}])
  with pytest.raises(SystemExit, match='check 2'):
    mo.checks_table(pairs, arms_t, None)
  pairs.loc[0, 'changed_n'] = 16
  chk = mo.checks_table(pairs, arms_t, None)
  assert len(chk) == 4 and chk.detail.str.startswith('equals').all()
  arms_t.loc[1, 'success_n'] = 45
  with pytest.raises(SystemExit, match='check 3'):
    mo.checks_table(pairs, arms_t, None)


def test_share_ci_brackets_the_estimate():
  args = types.SimpleNamespace(replicates=500, seed=2026)
  est, lo, hi = mo.share_ci(np.r_[np.ones(10), np.zeros(30)], args)
  assert est == 0.25 and lo <= est <= hi
