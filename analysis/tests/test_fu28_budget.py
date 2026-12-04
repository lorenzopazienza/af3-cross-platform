"""Follow-up 28 (label pyv): synthetic tests of the budget rule before each wrapper, the stop rule before each part
with the estimated balance (114.12 USD read on 2026-12-04, less the smoke test and the spend of follow-ups 22 to 28
since the reading) and its floor of 0 USD, the cap of the specification row, the order of the wrappers (the two
together leave -0.68 USD at worst, the a100 wrapper after the l4 one passes) and the guarded launcher
(scripts/monitor/fu28_budget.py, credit_check_fu28.sh, fu28_guarded_launch.sh). Fake session folders only; no cloud
command."""
import csv
import datetime as dt
import os
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'monitor'))
import fu22_27_budget as fu  # noqa: E402
import fu28_budget as f28  # noqa: E402

NOW = '2026-12-05T06:00:00Z'                 # after the reading of BAL0


def parts(arm=None):
  ps = list(csv.DictReader(open(REPO / 'harness' / 'plans' / 'pyv_parts.csv')))
  return [p for p in ps if arm is None or p['arm'] == arm]


def env_for(tmp_path, now, **extra):
  env = dict(os.environ, NOW=now, RESULTS_AF3=str(tmp_path / 'af3'), FU28_MARKER=str(tmp_path / 'marker.txt'),
             FU28_BALANCE_MARKER=str(tmp_path / 'balance_stop.txt'),
             FU22_27_BALANCE_MARKER=str(tmp_path / 'fu22_27_balance_stop.txt'), FU22_27_CREDIT=str(tmp_path / 'credit.txt'))
  env.update(extra)
  return env


def budget(args, tmp_path, now=NOW, **extra):
  (tmp_path / 'af3').mkdir(exist_ok=True)
  return subprocess.run([sys.executable, str(REPO / 'scripts' / 'monitor' / 'fu28_budget.py')] + args,
                        capture_output=True, text=True, cwd=REPO, env=env_for(tmp_path, now, **extra))


def session(tmp_path, platform, part, start, end=None, code='0', prov='standard'):
  s = tmp_path / 'af3' / f'{start.replace("-", "").replace(":", "")}_{platform}_{part}'
  s.mkdir(parents=True)
  ev = f'{start} launch: session\n{start} vm: running\n'
  if end:
    ev += f'{end} delete: done\n{end} launcher: exit code {code}\n'
  (s / 'launcher_events.txt').write_text(ev)
  (s / 'launch_record.txt').write_text(f'PROVISIONING={prov}\n')
  return s


def l4_done(tmp_path, usd, start='2026-12-05T01:00:00Z'):
  """Every GTp part ended, usd spent in all (the same time per part)."""
  t0 = dt.datetime.strptime(start, '%Y-%m-%dT%H:%M:%SZ')
  ps = parts('GTp')
  for p in ps:
    h = usd / len(ps) / float(p['usd_per_h_planned'])
    session(tmp_path, 'l4', p['part'], start, end=f'{t0 + dt.timedelta(hours=h):%Y-%m-%dT%H:%M:%SZ}')


# ---------------------------------------------------------------- the row's numbers

def test_balance_floor_cap_and_dates_are_the_row():
  assert f28.BAL0 == 114.12 and f28.BAL0_READ.startswith('2026-12-04T')
  assert dt.datetime(2026, 12, 4, 9, 40) < f28.read_time() < dt.datetime.strptime(NOW, '%Y-%m-%dT%H:%M:%SZ')
  assert f28.FLOOR == 0.0 and fu.FLOOR == 25.0                     # the floor of follow-ups 22 to 27 is unchanged
  assert f28.SMOKE_ALLOWANCE == 1.0 and f28.DATES == ('2026-12-10', '2026-12-11')
  assert f28.CAP == 145 == fu.cap_of(parts())
  assert f28.SLOTS == {'l4': 12, 'a100': 4} and f28.WRAPPERS == {'l4': ('GTp',), 'a100': ('ATp',)}


def test_worst_cases_and_the_floor_with_the_current_credit():
  w = {a: sum(f28.worst(p) for p in parts(a)) for a in ('GTp', 'ATp')}
  e = {a: sum(float(p['expected_usd_planned']) for p in parts(a)) for a in ('GTp', 'ATp')}
  assert w['GTp'] == pytest.approx(25.39, abs=0.01) and w['ATp'] == pytest.approx(88.41, abs=0.01)
  assert e['GTp'] == pytest.approx(20.71, abs=0.01) and e['ATp'] == pytest.approx(74.05, abs=0.01)
  usable = f28.BAL0 - f28.SMOKE_ALLOWANCE
  assert usable == pytest.approx(113.12)
  assert usable - w['GTp'] - w['ATp'] == pytest.approx(-0.68, abs=0.01)          # below the floor, by 0.68 USD
  assert usable - sum(fu.worst_fb(p) for p in parts()) == pytest.approx(-12.06, abs=0.01)
  assert usable - e['GTp'] - e['ATp'] == pytest.approx(18.36, abs=0.01)
  assert usable - w['ATp'] - f28.FLOOR == pytest.approx(24.71, abs=0.01)          # the L4 spend the a100 check allows
  assert usable - e['GTp'] - w['ATp'] - fu.FLOOR < 0                              # a floor of 25 USD: no a100 wrapper


def test_costs_table():
  r = subprocess.run([sys.executable, str(REPO / 'scripts' / 'monitor' / 'fu28_budget.py'), 'costs'],
                     capture_output=True, text=True, cwd=REPO)
  assert r.returncode == 0
  last = [l for l in r.stdout.splitlines() if l.startswith('| 28 | pyv | all')][0]
  assert '| 94.76 | 94.76 | 113.80 | 125.18 |' in last and '145 (rule 145)' in last


# ---------------------------------------------------------------- balance estimate

def test_estimated_balance_counts_follow_ups_22_to_28_after_the_reading_only(tmp_path):
  r = budget(['balance'], tmp_path)
  assert r.returncode == 0 and float(r.stdout) == pytest.approx(113.12)
  session(tmp_path, 'l4', 'tdt_gtd_01', '2026-12-03T19:00:00Z', end='2026-12-03T21:00:00Z')      # before: in BAL0
  assert float(budget(['balance'], tmp_path).stdout) == pytest.approx(113.12)
  p = parts('GTp')[0]
  session(tmp_path, 'l4', p['part'], '2026-12-05T01:00:00Z', end='2026-12-05T03:00:00Z')
  q = next(x for x in fu.all_parts().values() if x['part'] == 'trf_gtf_01')
  session(tmp_path, 'l4', 'trf_gtf_01', '2026-12-05T01:00:00Z', end='2026-12-05T02:00:00Z')
  want = 113.12 - 2 * float(p['usd_per_h_planned']) - float(q['usd_per_h_planned'])
  assert float(budget(['balance'], tmp_path).stdout) == pytest.approx(want, abs=0.01)
  assert float(budget(['spent'], tmp_path).stdout) == pytest.approx(2 * float(p['usd_per_h_planned']), abs=0.01)
  (tmp_path / 'credit.txt').write_text('100 2026-12-08\n')
  assert float(budget(['balance'], tmp_path).stdout) == pytest.approx(want + 100, abs=0.01)


def test_smoke_sessions_are_not_parts(tmp_path):
  session(tmp_path, 'l4', 'pyv_smoke_gtp', '2026-12-05T01:00:00Z', end='2026-12-05T02:00:00Z')
  assert float(budget(['balance'], tmp_path).stdout) == pytest.approx(113.12)


# ---------------------------------------------------------------- budget rule before each wrapper

def test_each_wrapper_alone_passes_without_part_b_of_follow_up_22(tmp_path):
  for w in ('l4', 'a100'):
    r = budget(['check', w], tmp_path)
    assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout + r.stderr
  r = budget(['check', 'a100'], tmp_path)
  assert 'balance minus what is still to come 24.71 USD' in r.stdout


def test_the_two_wrappers_together_are_refused_and_the_a100_after_the_l4_passes(tmp_path):
  session(tmp_path, 'l4', parts('GTp')[0]['part'], NOW)                                # the l4 wrapper running
  r = budget(['check', 'a100'], tmp_path)
  assert r.returncode == 1 and 'running wrapper pyv l4' in r.stdout and '-0.68 < 0 USD' in r.stdout, r.stdout
  (tmp_path / 'af3').rename(tmp_path / 'af3_old')
  l4_done(tmp_path, 20.71)
  r = budget(['check', 'a100'], tmp_path)
  assert r.returncode == 0 and 'balance minus what is still to come 4.00 USD' in r.stdout, r.stdout
  (tmp_path / 'af3').rename(tmp_path / 'af3_old2')
  l4_done(tmp_path, 25.0)
  r = budget(['check', 'a100'], tmp_path)
  assert r.returncode == 1 and '-0.29 < 0 USD' in r.stdout


def test_check_console_reading_markers_dates_and_usage(tmp_path):
  r = budget(['check', 'a100', '80'], tmp_path)                                        # console lower: it is used
  assert r.returncode == 1 and 'balance used 80.00' in r.stdout and '< 0 USD' in r.stdout
  r = budget(['check', 'l4', '5000'], tmp_path)                                        # console higher: the estimate
  assert r.returncode == 0 and 'balance used 113.12' in r.stdout
  (tmp_path / 'fu22_27_balance_stop.txt').write_text('x\n')
  r = budget(['check', 'l4'], tmp_path)
  assert r.returncode == 1 and 'fu22_27_balance_stop.txt exists' in r.stdout
  (tmp_path / 'fu22_27_balance_stop.txt').unlink()
  r = budget(['check', 'l4'], tmp_path, now='2026-12-11T00:00:00Z')
  assert r.returncode == 1 and 'launch after 2026-12-10' in r.stdout
  r = budget(['check', 'a100'], tmp_path, now='2026-12-11T22:00:00Z')
  assert r.returncode == 1 and 'cannot finish by 2026-12-11' in r.stdout
  assert budget(['check', 'v6e'], tmp_path).returncode == 2
  assert budget(['check', 'l4', 'x'], tmp_path).returncode == 2


# ---------------------------------------------------------------- stop rule before each part

def test_guard_go_for_both_arms_and_refusals(tmp_path):
  for plan in ('harness/plans/pyv/pyv_gtp_01.yaml', 'harness/plans/pyv/pyv_atp_01.yaml'):
    r = budget(['guard', plan], tmp_path)
    assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout + r.stderr
  r = budget(['guard', 'harness/plans/tdt/tdt_atd_01.yaml'], tmp_path)
  assert r.returncode == 1 and 'is not a part of follow-up 28' in r.stdout
  r = budget(['guard', 'harness/plans/pyv/pyv_gtp_02.yaml'], tmp_path, now='2026-12-11T00:00:00Z')
  assert r.returncode == 1 and 'launch after 2026-12-10' in r.stdout
  assert not (tmp_path / 'balance_stop.txt').exists()


def test_guard_writes_the_balance_marker_below_the_floor(tmp_path):
  p = parts('ATp')[0]
  hours = 120.0 / float(p['usd_per_h_planned'])                                         # 120 USD lost on the A100
  t0 = dt.datetime(2026, 12, 5, 1)
  session(tmp_path, 'a100', p['part'], f'{t0:%Y-%m-%dT%H:%M:%SZ}',
          end=f'{t0 + dt.timedelta(hours=hours):%Y-%m-%dT%H:%M:%SZ}', code='1')
  r = budget(['guard', 'harness/plans/pyv/pyv_atp_02.yaml'], tmp_path, now='2026-12-06T00:00:00Z')
  assert r.returncode == 1 and 'estimated balance after this part' in r.stdout
  assert (tmp_path / 'balance_stop.txt').is_file()
  r = budget(['guard', 'harness/plans/pyv/pyv_gtp_01.yaml'], tmp_path, now='2026-12-06T00:00:00Z')
  assert r.returncode == 1 and 'balance_stop.txt exists' in r.stdout


def test_guard_cap(tmp_path, monkeypatch, capsys):
  (tmp_path / 'af3').mkdir()
  for k, v in env_for(tmp_path, NOW).items():
    monkeypatch.setenv(k, v)
  monkeypatch.setattr(f28, 'CAP', 1.0)
  assert f28.guard('harness/plans/pyv/pyv_gtp_01.yaml') == 1
  assert 'projected spend' in capsys.readouterr().out


# ---------------------------------------------------------------- guarded launcher and credit check

def guarded(tmp_path, plan, now, platform='l4'):
  stub = tmp_path / 'stub.sh'
  stub.write_text('echo "stub launcher PLAN=$PLAN"\n')
  (tmp_path / 'af3').mkdir(exist_ok=True)
  env = env_for(tmp_path, now, PLAN=plan, PLATFORM=platform, FU28_GUARD_LOG=str(tmp_path / 'guard.tsv'),
                FU28_LAUNCHER=str(stub), FU28_GUARD_SLEEP='0')
  return subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'fu28_guarded_launch.sh')],
                        capture_output=True, text=True, cwd=REPO, env=env)


def test_guarded_launcher_execs_on_go_and_writes_the_marker_for_the_date(tmp_path):
  r = guarded(tmp_path, 'harness/plans/pyv/pyv_atp_01.yaml', NOW, 'a100')
  assert r.returncode == 0 and 'stub launcher PLAN=harness/plans/pyv/pyv_atp_01.yaml' in r.stdout, r.stdout + r.stderr
  assert not (tmp_path / 'marker.txt').exists() and (tmp_path / 'guard.tsv').read_text().count('\n') == 1
  r = guarded(tmp_path, 'harness/plans/pyv/pyv_gtp_02.yaml', '2026-12-11T00:00:00Z')
  assert r.returncode == 3 and 'stub launcher' not in r.stdout
  assert 'launch after 2026-12-10' in (tmp_path / 'marker.txt').read_text()


def test_credit_check_script_usage_and_estimate(tmp_path):
  for args in (['v6e'], ['l4', 'x'], []):
    r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'credit_check_fu28.sh')] + args,
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2
  (tmp_path / 'af3').mkdir()
  r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'credit_check_fu28.sh'), 'l4'],
                     capture_output=True, text=True, cwd=REPO, env=env_for(tmp_path, NOW))
  assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout + r.stderr


# ---------------------------------------------------------------- the rule of follow-ups 22 to 27 on the same credit

def test_the_rule_of_follow_ups_22_to_27_subtracts_the_spend_of_follow_up_28(tmp_path):
  def fu22_27(args):
    return subprocess.run([sys.executable, str(REPO / 'scripts' / 'monitor' / 'fu22_27_budget.py')] + args,
                          capture_output=True, text=True, cwd=REPO, env=env_for(tmp_path, NOW))
  (tmp_path / 'af3').mkdir()
  assert float(fu22_27(['balance']).stdout) == pytest.approx(352.83 - 2.0)
  p = parts('ATp')[0]
  session(tmp_path, 'a100', p['part'], '2026-12-05T01:00:00Z', end='2026-12-05T04:00:00Z')
  spent = 3 * float(p['usd_per_h_planned'])
  assert float(fu22_27(['balance']).stdout) == pytest.approx(352.83 - 2.0 - spent, abs=0.01)
  r = fu22_27(['check', 'tdt', 'a100'])
  assert r.returncode == 1 and f'TPU Builders balance {350.83 - spent:.2f} USD' in r.stdout, r.stdout
