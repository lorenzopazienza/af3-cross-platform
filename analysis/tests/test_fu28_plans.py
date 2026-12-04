"""Follow-up 28 (label pyv): the plans written by harness/plans/make_fu28_plans.py are up to date and are the parts of
follow-up 22 they repeat (harness/plans/tdt/) but for the label, the description, the header comments, the dates and
the key python_install; harness/run_plan.py takes that key, checks its form and refuses it in a featurise-only plan;
the plans without the key describe as before. No cloud."""
import csv
import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'harness'))
import run_plan  # noqa: E402
from run_af3 import read_configs  # noqa: E402

PLANS = REPO / 'harness' / 'plans'
PIN = {'GTp': {'uv': '0.13.0', 'python': '3.12.15', 'exclude_newer': '2026-12-03T17:00:00Z'},
       'ATp': {'uv': '0.13.1', 'python': '3.12.15', 'exclude_newer': '2026-12-03T17:00:00Z'}}


def parts():
  return list(csv.DictReader(open(PLANS / 'pyv_parts.csv')))


def describe(path, platform):
  return run_plan.expand(path, platform, REPO / 'inputs' / 'manifest.csv')


def load(path):
  """The plan as harness/run_plan.py reads it (harness/run_af3.py read_configs)."""
  return read_configs(pathlib.Path(path))


def test_generated_files_are_up_to_date():
  r = subprocess.run([sys.executable, str(PLANS / 'make_fu28_plans.py'), '--check'], capture_output=True, text=True,
                     cwd=REPO)
  assert r.returncode == 0 and r.stdout.strip() == 'up to date', r.stdout + r.stderr


def test_parts_are_the_parts_of_follow_up_22_they_repeat():
  ps = parts()
  tdt = {p['part']: p for p in csv.DictReader(open(PLANS / 'tdt_parts.csv'))}
  assert [p['arm'] for p in ps].count('GTp') == 12 and [p['arm'] for p in ps].count('ATp') == 4
  assert sum(int(p['processes']) for p in ps) == 600
  for p in ps:
    src = tdt[p['source_part']]
    assert src['arm'] == {'GTp': 'GTd', 'ATp': 'ATd'}[p['arm']] and src['label'] == 'tdt'
    for k in src:
      if k not in ('part', 'arm', 'label', 'what', 'row_part'):
        assert p[k] == src[k], (p['part'], k)
    assert p['row_part'] == {'GTp': 'A', 'ATp': 'B'}[p['arm']] and p['label'] == 'pyv'
    assert {k: p[k] for k in ('uv', 'python', 'exclude_newer')} == PIN[p['arm']]
    assert p['provisioning'] == 'standard'


def test_each_plan_is_its_source_but_for_the_allowed_keys():
  for p in parts():
    mine = load(PLANS / 'pyv' / f'{p["part"]}.yaml')
    src = load(PLANS / 'tdt' / f'{p["source_part"]}.yaml')
    assert mine.pop('python_install') == PIN[p['arm']]
    assert mine.pop('label') == 'pyv' and src.pop('label') == 'tdt'
    mine.pop('description'), src.pop('description')
    assert (mine.pop('launch_by'), mine.pop('finish_by')) == ('2026-12-10', '2026-12-11')
    src.pop('launch_by', None), src.pop('finish_by', None)
    assert mine == src, p['part']
    d = describe(PLANS / 'pyv' / f'{p["part"]}.yaml', p['platform'])
    assert d['python_install'] == PIN[p['arm']] and d['eigen_source'] == 'archive'
    assert 'python_install' not in describe(PLANS / 'tdt' / f'{p["source_part"]}.yaml', p['platform'])


def test_every_target_and_seed_once_per_arm():
  allt = {r['pdb_id'] for r in csv.DictReader(open(REPO / 'targets' / 'posebusters_subset.csv'))}
  for arm in ('GTp', 'ATp'):
    seen = []
    for p in parts():
      if p['arm'] == arm:
        t = (PLANS / 'pyv' / f'{p["part"]}.yaml').read_text()
        seen += re.search(r'default: \[([^\]]*)\]', t).group(1).split(', ')
        assert 'seeds: [1, 2, 3, 4, 5]\n' in t and 'rep_start: 1\n' in t and 'fresh_reps: 1\n' in t
    assert sorted(seen) == sorted(allt) and len(seen) == 60


def test_smoke_plan_is_the_follow_up_22_smoke_plan_with_the_key():
  mine = load(PLANS / 'pyv_smoke' / 'pyv_smoke_gtp.yaml')
  src = load(PLANS / 'tdt_smoke' / 'tdt_smoke_gtd.yaml')
  assert mine.pop('python_install') == PIN['GTp']
  mine.pop('description'), src.pop('description')
  assert mine == src and mine['label'] == 'smoke'
  assert describe(PLANS / 'pyv_smoke' / 'pyv_smoke_gtp.yaml', 'l4')['python_install'] == PIN['GTp']


@pytest.mark.parametrize('bad, msg', [
    ({'uv': '0.13.0', 'python': '3.12.15'}, 'exactly uv, python and exclude_newer'),
    ({'uv': '0.13.0', 'python': '3.12.15', 'exclude_newer': '2026-12-03T17:00:00Z', 'x': 1}, 'exactly'),
    ('0.13.0', 'exactly'),
    ({'uv': 'latest', 'python': '3.12.15', 'exclude_newer': '2026-12-03T17:00:00Z'}, 'not a version'),
    ({'uv': '0.13.0', 'python': '3.12', 'exclude_newer': '2026-12-03T17:00:00Z'}, 'not a CPython patch release'),
    ({'uv': '0.13.0', 'python': 'pypy3.10.1', 'exclude_newer': '2026-12-03T17:00:00Z'}, 'not a CPython'),
    ({'uv': '0.13.0', 'python': '3.12.15', 'exclude_newer': '2026-12-03'}, 'not a UTC time'),
])
def test_python_install_form_is_checked(bad, msg):
  with pytest.raises(SystemExit, match=msg):
    run_plan.check_python_install(bad)


def test_python_install_is_refused_in_a_featurise_only_plan(tmp_path):
  src = PLANS / 'feh' / 'feh_spr_01.yaml'          # follow-up 23, featurise only, with eigen_source: archive
  t = src.read_text().replace('eigen_source: archive\n', 'eigen_source: archive\npython_install:\n  uv: 0.13.0\n'
                              '  python: 3.12.15\n  exclude_newer: 2026-12-03T17:00:00Z\n')
  assert 'python_install' in t
  p = tmp_path / src.name
  p.write_text(t)
  with pytest.raises(SystemExit, match='not for featurise_only plans'):
    describe(p, 'cpu')


def test_parts_files_list_every_plan_of_its_platform():
  for platform, arm in (('l4', 'GTp'), ('a100', 'ATp')):
    f = REPO / 'results' / f'parts_pyv_{platform}.txt'
    if not f.is_file():            # written outside git by make_fu28_plans.py
      pytest.skip('parts files not generated in this checkout')
    t = f.read_text()
    for p in parts():
      assert (f'harness/plans/pyv/{p["part"]}.yaml' in t) == (p['arm'] == arm)
