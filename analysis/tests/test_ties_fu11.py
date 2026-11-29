"""analysis/ties_fu11.py on synthetic cubes: the tie rule of ranking_rules applied to the Follow-up 11 pairs."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
import ranking_rules as rr  # noqa: E402
import ties_fu11 as tf  # noqa: E402


def cube(top, gap):
  """One target, five seeds; sample `top` leads by `gap` on every seed, all samples succeed."""
  s = np.full((1, 5, 5), 0.5)
  s[:, :, top] = 0.5 + gap
  return rr.Cube(s, np.round(s, 2), np.ones((1, 5, 5), bool))


def test_a_near_tie_is_declared_and_cuts_the_flip():
  cubes = {('V5', 'r1'): cube(0, 0.0005), ('V6', 'r1'): cube(1, 0.0005), ('G', 'r1'): cube(1, 0.0005),
           ('G', 'r2'): cube(1, 0.0005)}
  boot = rr.Boot(1, 50, 2026)
  tt = tf.tie_tolerance(cubes, boot)
  g = tt[(tt.pair == 'HW(V5,V6)') & (tt.n == 1)].set_index(['t', 'metric']).estimate
  assert g[(0.0, 'flip_top1')] == 1.0 and g[(0.0, 'tie_either')] == 0.0
  assert g[(0.001, 'flip_top1')] == 0.0 and g[(0.001, 'tie_either')] == 1.0
  assert g[(0.0002, 'tie_either')] == 0.0
  r = tt[(tt.pair == 'RC(G)') & (tt.n == 1)].set_index(['t', 'metric']).estimate
  assert r[(0.0, 'flip_top1')] == 0.0


def test_check_2_compares_with_the_registered_rate():
  tt = pd.DataFrame([{'pair': p, 'n': 1, 't': 0.0, 'metric': 'flip_top1', 'estimate': v}
                     for p, v in (('HW(V5,V6)', 0.2), ('HW(V6,G)', 0.25), ('RC(G)', 0.05))])
  reg = pd.DataFrame([{'contrast': p, 'statistic': 'flip_top1', 'targets': 'all 72', 'estimate': v}
                      for p, v in (('HW(V5,V6)', 0.2), ('HW(V6,G)', 0.25), ('RC(G)', 0.05))])
  assert len(tf.checks(tt, reg)) == 3
  reg.loc[1, 'estimate'] = 0.3
  with pytest.raises(SystemExit, match='check 2'):
    tf.checks(tt, reg)
