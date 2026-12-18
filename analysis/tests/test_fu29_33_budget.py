"""Follow-ups 29 to 33 (labels pyh, rcd, cch, f32c, mlf): synthetic tests of the budget rule before each wrapper, the
stop rule before each part, the balance that must be recorded before anything launches, the floor of 25 USD, the caps
of the specification rows, the deadline of 2026-12-19 18:00 Rome and the guarded launcher
(scripts/monitor/fu29_33_budget.py, credit_check_fu29_33.sh, fu29_33_guarded_launch.sh). Fake session folders only; no
cloud command."""
import csv
import datetime as dt
import os
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'monitor'))
import fu29_33_budget as fb  # noqa: E402

NOW = '2026-12-19T06:00:00Z'
BAL = '2026-12-18T09:00:00Z\t300.00\tbilling console, Google TPU Builders credit\n'


def parts(label, arm=None):
  ps = list(csv.DictReader(open(REPO / fb.LABELS[label][4])))
  return [p for p in ps if arm is None or p['arm'] == arm]


def env_for(tmp_path, now, balance=BAL, **extra):
  (tmp_path / 'af3').mkdir(exist_ok=True)
  (tmp_path / 'mark').mkdir(exist_ok=True)
  if balance is not None:
    (tmp_path / 'balance.txt').write_text(balance)
  env = dict(os.environ, NOW=now, RESULTS_AF3=str(tmp_path / 'af3'),
             FU29_33_BALANCE=str(tmp_path / 'balance.txt'), FU29_33_MARKER_DIR=str(tmp_path / 'mark'),
             FU29_33_BALANCE_MARKER=str(tmp_path / 'mark' / 'balance_stop.txt'))
  env.update(extra)
  return env


def budget(args, tmp_path, now=NOW, balance=BAL, **extra):
  return subprocess.run([sys.executable, str(REPO / 'scripts' / 'monitor' / 'fu29_33_budget.py')] + args,
                        capture_output=True, text=True, cwd=REPO, env=env_for(tmp_path, now, balance, **extra))


def session(tmp_path, platform, part, start, end=None, code='0', prov='spot'):
  s = tmp_path / 'af3' / f'{start.replace("-", "").replace(":", "")}_{platform}_{part}'
  s.mkdir(parents=True, exist_ok=True)
  ev = f'{start} launch: session\n{start} vm: running\n'
  if end:
    ev += f'{end} delete: done\n{end} launcher: exit code {code}\n'
  (s / 'launcher_events.txt').write_text(ev)
  (s / 'launch_record.txt').write_text(f'PROVISIONING={prov}\n')
  return s


def spend(tmp_path, label, arm, usd, start='2026-12-19T01:00:00Z'):
  """Every part of the arm ended, usd spent in all."""
  t0 = dt.datetime.strptime(start, '%Y-%m-%dT%H:%M:%SZ')
  ps = parts(label, arm)
  for p in ps:
    h = usd / len(ps) / float(p['usd_per_h_planned'])
    session(tmp_path, p['platform'], p['part'], start,
            end=f'{t0 + dt.timedelta(hours=h):%Y-%m-%dT%H:%M:%SZ}')


# ---------------------------------------------------------------- the recorded balance

def test_nothing_launches_without_a_recorded_balance(tmp_path):
  r = budget(['check', 'pyh', 'h100'], tmp_path, balance=None)
  assert r.returncode == 1 and 'absent' in r.stdout
  g = budget(['guard', 'harness/plans/pyh/pyh_hdp_01.yaml'], tmp_path, balance=None)
  assert g.returncode == 1 and g.stdout.strip().endswith('NO GO: no recorded balance')


def test_the_balance_is_the_reading_less_the_smoke_tests_and_the_spend_since(tmp_path):
  spend(tmp_path, 'pyh', 'Hdp', 20.0)
  r = budget(['balance'], tmp_path)
  assert r.returncode == 0
  got = float(r.stdout.split()[0])
  assert got == pytest.approx(300.0 - fb.SMOKE_ALLOWANCE - 20.0, abs=0.05)


def test_a_session_before_the_reading_is_not_subtracted(tmp_path):
  spend(tmp_path, 'pyh', 'Hdp', 20.0, start='2026-12-18T01:00:00Z')
  assert float(budget(['balance'], tmp_path).stdout.split()[0]) == pytest.approx(298.0, abs=0.05)


# ---------------------------------------------------------------- the wrapper check

@pytest.mark.parametrize('label,wrapper', [('pyh', 'h100'), ('pyh', 'a100'), ('rcd', 'h100'), ('f32c', 'cpu'),
                                           ('mlf', 'v5e'), ('mlf', 'v6e'), ('mlf', 'l4'), ('mlf', 'a100'),
                                           ('mlf', 'h100')])
def test_every_wrapper_passes_with_the_recorded_balance(tmp_path, label, wrapper):
  r = budget(['check', label, wrapper], tmp_path)
  assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout


def test_a_lower_console_reading_replaces_the_estimate_and_the_floor_refuses(tmp_path):
  r = budget(['check', 'mlf', 'h100', '80'], tmp_path)
  assert r.returncode == 1 and 'below' not in r.stdout and 'floor' in r.stdout
  assert 'NO GO: balance minus what is still to come' in r.stdout


def test_the_cap_refuses_a_wrapper_when_the_label_has_already_spent(tmp_path):
  spend(tmp_path, 'pyh', 'Adp', 60.0)        # 60 spent plus the worst case of the h100 wrapper is over the cap of 75
  r = budget(['check', 'pyh', 'h100'], tmp_path)
  assert r.returncode == 1 and 'projected spend' in r.stdout


def test_a_wrapper_that_cannot_finish_by_the_deadline_is_refused(tmp_path):
  r = budget(['check', 'f32c', 'cpu'], tmp_path, now='2026-12-19T14:00:00Z')
  assert r.returncode == 1 and 'cannot finish by' in r.stdout


def test_a_launch_after_the_date_is_refused(tmp_path):
  r = budget(['check', 'rcd', 'h100'], tmp_path, now='2026-12-20T06:00:00Z')
  assert r.returncode == 1 and 'launch after 2026-12-19' in r.stdout


# ---------------------------------------------------------------- the guard

def test_the_guard_passes_a_part_and_names_its_label(tmp_path):
  r = budget(['guard', 'harness/plans/mlf/mlf_hf_5120.yaml'], tmp_path)
  assert r.returncode == 0 and r.stdout.strip().endswith('GO') and 'follow-up 33' in r.stdout


def test_the_guard_refuses_a_part_that_cannot_finish_by_the_deadline(tmp_path):
  r = budget(['guard', 'harness/plans/mlf/mlf_af_5120.yaml'], tmp_path, now='2026-12-19T13:00:00Z')
  assert r.returncode == 1 and 'cannot finish by' in r.stdout


def test_the_guard_writes_the_balance_marker_at_the_floor(tmp_path):
  r = budget(['guard', 'harness/plans/mlf/mlf_af_5120.yaml'], tmp_path, balance='2026-12-18T09:00:00Z\t30.00\tconsole\n')
  assert r.returncode == 1 and 'floor' in r.stdout
  assert (tmp_path / 'mark' / 'balance_stop.txt').is_file()
  # the marker refuses every later part, of any label
  again = budget(['guard', 'harness/plans/pyh/pyh_hdp_01.yaml'], tmp_path)
  assert again.returncode == 1 and 'balance_stop.txt exists' in again.stdout


def test_a_cap_marker_refuses_only_its_own_label(tmp_path):
  (tmp_path / 'mark').mkdir(exist_ok=True)
  (tmp_path / 'mark' / 'pyh_cap_stop.txt').write_text('stopped by hand\n')
  assert budget(['guard', 'harness/plans/pyh/pyh_hdp_01.yaml'], tmp_path).returncode == 1
  assert budget(['guard', 'harness/plans/rcd/rcd_hfd_r2_01.yaml'], tmp_path).returncode == 0


def test_an_unknown_plan_is_refused(tmp_path):
  r = budget(['guard', 'harness/plans/tdt/tdt_gtd_01.yaml'], tmp_path)
  assert r.returncode == 1 and 'not a part of follow-ups 29 to 33' in r.stdout


# ---------------------------------------------------------------- the shell wrappers

def test_credit_check_rejects_a_wrong_label_or_wrapper(tmp_path):
  for args in (['x', 'h100'], ['pyh', 'x'], ['pyh', 'h100', 'abc']):
    r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'credit_check_fu29_33.sh')] + args,
                       capture_output=True, text=True, cwd=REPO, env=env_for(tmp_path, NOW))
    assert r.returncode == 2, args


def test_credit_check_passes_the_reading_through(tmp_path):
  r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'credit_check_fu29_33.sh'), 'pyh', 'h100', '300'],
                     capture_output=True, text=True, cwd=REPO, env=env_for(tmp_path, NOW))
  assert r.returncode == 0 and 'console reading 300.00' in r.stdout


def test_the_guarded_launcher_execs_the_launcher_on_go(tmp_path):
  fake = tmp_path / 'fake_launcher.sh'
  fake.write_text('echo LAUNCHED "$PLAN"\n')
  env = env_for(tmp_path, NOW, PLAN='harness/plans/rcd/rcd_hfd_r2_01.yaml',
                FU29_33_LAUNCHER=str(fake), FU29_33_GUARD_LOG=str(tmp_path / 'guard.tsv'),
                FU29_33_MARKER=str(tmp_path / 'mark' / 'rcd_cap_stop.txt'))
  r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'fu29_33_guarded_launch.sh')],
                     capture_output=True, text=True, cwd=REPO, env=env)
  assert r.returncode == 0 and 'LAUNCHED harness/plans/rcd/rcd_hfd_r2_01.yaml' in r.stdout
  assert 'GO' in (tmp_path / 'guard.tsv').read_text()


def test_the_guarded_launcher_creates_no_vm_on_no_go(tmp_path):
  fake = tmp_path / 'fake_launcher.sh'
  fake.write_text('echo LAUNCHED\n')
  env = env_for(tmp_path, '2026-12-20T06:00:00Z', PLAN='harness/plans/rcd/rcd_hfd_r2_01.yaml',
                FU29_33_LAUNCHER=str(fake), FU29_33_GUARD_LOG=str(tmp_path / 'guard.tsv'),
                FU29_33_MARKER=str(tmp_path / 'mark' / 'rcd_cap_stop.txt'), FU29_33_GUARD_SLEEP='0')
  r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'fu29_33_guarded_launch.sh')],
                     capture_output=True, text=True, cwd=REPO, env=env)
  assert r.returncode == 3 and 'LAUNCHED' not in r.stdout
  assert 'launch after' in (tmp_path / 'mark' / 'rcd_cap_stop.txt').read_text()


# ---------------------------------------------------------------- the caps of the rows

CAPS = {'pyh': 80.0, 'rcd': 140.0, 'cch': 30.0, 'f32c': 325.0, 'mlf': 310.0}
CEILING = 892.48 - 25.0        # the balance read on 2026-12-17 at 22:37 Rome time, less the floor


def test_the_caps_are_the_registered_values():
  """Lorenzo's decision of 2026-12-17: the speed of the results comes before their cost. A change needs a row."""
  assert {k: v[1] for k, v in fb.LABELS.items()} == CAPS


def test_each_cap_covers_a_relaunch_of_every_part():
  """Every part lost once and relaunched at the price it will run at, which is what a cap must never stop. f32c is
  the registered exception: its cap covers that case more than three times over but not all 120 parts on demand."""
  for label, (_, cap, _, _, rel) in fb.LABELS.items():
    if not (REPO / rel).is_file():
      continue
    ps = parts(label)
    assert cap >= 2 * sum(float(p['worst_usd_planned']) for p in ps), label


def test_each_cap_covers_every_part_on_demand_except_the_registered_exception():
  for label, (_, cap, _, _, rel) in fb.LABELS.items():
    if not (REPO / rel).is_file():
      continue
    ps = parts(label)
    on_demand = (sum(float(p['worst_usd_on_demand']) for p in ps) if 'worst_usd_on_demand' in ps[0]
                 else sum(float(p['worst_vm_h']) * float(p['usd_per_h_on_demand']) for p in ps))
    if label == 'f32c':
      assert cap < on_demand and cap > 0.85 * on_demand, label
    else:
      assert cap >= on_demand, label


def test_the_caps_written_on_2026_12_17_stay_under_the_balance_less_the_floor():
  """The four caps of 2026-12-17 and cch's provisional 10 USD fit under the ceiling. cch's cap recomputed from its plans
  by the same rule (implementation row of follow-up 31) brings the sum to 885 USD: the sum is not a rule, the floor
  is."""
  others = sum(cap for label, (_, cap, _, _, _) in fb.LABELS.items() if label != 'cch')
  assert others + 10.0 <= CEILING
  assert others + fb.LABELS['cch'][1] == 885.0


def test_the_cap_of_follow_up_31_is_recomputed_from_its_plans():
  """Implementation row of follow-up 31: ceil5 of the larger of every part on demand and every part lost once."""
  sys.path.insert(0, str(REPO / 'harness' / 'plans'))
  import make_fu29_33_plans as mk
  _, ps = mk.build_cch()
  assert mk.cch_cap(ps)[2] == fb.LABELS['cch'][1]
  assert sorted(p['arm'] for p in ps) == sorted(fb.LABELS['cch'][2]['l4'])
  assert (REPO / fb.LABELS['cch'][4]).is_file()
