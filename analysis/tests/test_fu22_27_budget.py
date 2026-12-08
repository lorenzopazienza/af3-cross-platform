"""Follow-ups 22 to 27 (labels tdt, feh, trf, rch, rcc, rco): synthetic tests of the budget rule before each wrapper,
the gate of part B (part A ended and the new credit recorded), the stop rule before each part with the estimated
balance (352.83 USD read on 2026-12-03, less the spend of the six follow-ups) and its floor, the caps of the
specification rows and the guarded launcher (scripts/monitor/fu22_27_budget.py, fu22_27_guarded_launch.sh). Fake
session folders only; no cloud command."""
import csv
import datetime as dt
import os
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'monitor'))
import fu22_27_budget as fb2  # noqa: E402

LABELS = ('tdt', 'feh', 'trf', 'rch', 'rcc', 'rco')
# caps written in the specification rows (item g): ceil5(1.15 x the worst case with fallback of all the parts)
CAPS = {'tdt': 290, 'feh': 10, 'trf': 85, 'rch': 125, 'rcc': 105, 'rco': 95}


def parts(label):
  return list(csv.DictReader(open(REPO / 'harness' / 'plans' / f'{label}_parts.csv')))


def env_for(tmp_path, now, **extra):
  env = dict(os.environ, NOW=now, RESULTS_AF3=str(tmp_path / 'af3'), FU22_27_MARKER=str(tmp_path / 'marker.txt'),
             FU22_27_BALANCE_MARKER=str(tmp_path / 'balance_stop.txt'), FU22_27_CREDIT=str(tmp_path / 'credit.txt'))
  env.update(extra)
  return env


def budget(args, tmp_path, now='2026-12-04T08:00:00Z', **extra):
  (tmp_path / 'af3').mkdir(exist_ok=True)
  return subprocess.run([sys.executable, str(REPO / 'scripts' / 'monitor' / 'fu22_27_budget.py')] + args,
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


def part_a_done(tmp_path, label, start='2026-12-04T08:00:00Z', end='2026-12-04T08:10:00Z'):
  for p in parts(label):
    if p['row_part'] == 'A':
      session(tmp_path, p['platform'], p['part'], start, end=end, prov=p['provisioning'])


# ---------------------------------------------------------------- caps, allowances, costs

@pytest.mark.parametrize('label', LABELS)
def test_caps_are_the_rule_on_the_worst_case_with_fallback(label):
  assert fb2.LABELS[label]['cap'] == CAPS[label]
  assert fb2.cap_of(parts(label)) == CAPS[label]


def test_balance_floor_and_dates_are_the_rows():
  assert fb2.BAL0 == 352.83 and fb2.BAL0_READ == '2026-12-03' and fb2.FLOOR == 25.0
  assert fb2.ORDER == ('tdt', 'feh', 'trf', 'rch', 'rcc', 'rco')
  assert fb2.DATES_B == {'tdt': ('2026-12-16', '2026-12-17')}              # part B: deviation row of part B
  for label in LABELS:
    assert fb2.DATES[label] == ('2026-12-10', '2026-12-11')
    for p in parts(label):
      text = (REPO / 'harness' / 'plans' / label / f'{p["part"]}.yaml').read_text()
      launch_by, finish_by = fb2.dates_of(label, p['row_part'] == 'B')
      assert f'launch_by: {launch_by}\n' in text and f'finish_by: {finish_by}\n' in text, p['part']


def test_allowances_on_demand_spot_and_cpu():
  l4 = next(p for p in parts('tdt') if p['platform'] == 'l4')
  assert l4['provisioning'] == 'standard'
  assert fb2.worst_fb(l4) == pytest.approx(1.1 * float(l4['worst_usd_planned']))
  assert fb2.realistic_fb(l4) == pytest.approx(float(l4['expected_usd_planned']))
  c = next(p for p in parts('rcc'))
  assert c['provisioning'] == 'spot' and c['platform'] == 'cpu'
  assert fb2.worst_fb(c) == pytest.approx(1.25 * float(c['worst_usd_planned']))          # Spot again on the CPU
  v = next(p for p in parts('rch') if p['platform'] == 'v6e')
  assert fb2.worst_fb(v) == pytest.approx(float(v['worst_usd_planned']) + float(v['worst_usd_on_demand']))
  for label in LABELS:
    for p in parts(label):
      assert float(p['expected_usd_planned']) <= fb2.realistic_fb(p) + 1e-9 <= fb2.worst_fb(p) + 2e-9


def test_costs_table_lists_every_part_of_every_row():
  r = subprocess.run([sys.executable, str(REPO / 'scripts' / 'monitor' / 'fu22_27_budget.py'), 'costs', 'all'],
                     capture_output=True, text=True, cwd=REPO)
  assert r.returncode == 0
  rows = [l for l in r.stdout.splitlines() if l.startswith('| 2')]
  assert len(rows) == 7 and all(f'(rule {CAPS[l.split("|")[2].strip()]})' in l for l in rows)


# ---------------------------------------------------------------- balance estimate

def test_estimated_balance_falls_with_the_spend_and_rises_with_a_recorded_credit(tmp_path):
  r = budget(['balance'], tmp_path)
  assert r.returncode == 0 and float(r.stdout) == pytest.approx(352.83 - 2.0)
  p = next(x for x in parts('trf') if x['part'] == 'trf_gtf_01')
  session(tmp_path, 'l4', 'trf_gtf_01', '2026-12-04T00:00:00Z', end='2026-12-04T10:00:00Z')
  r = budget(['balance'], tmp_path, now='2026-12-04T12:00:00Z')
  assert float(r.stdout) == pytest.approx(350.83 - 10 * float(p['usd_per_h_planned']), abs=0.01)
  (tmp_path / 'credit.txt').write_text('1000 2026-12-08\n')
  r = budget(['balance'], tmp_path, now='2026-12-04T12:00:00Z')
  assert float(r.stdout) == pytest.approx(1350.83 - 10 * float(p['usd_per_h_planned']), abs=0.01)
  (tmp_path / 'credit.txt').write_text('one thousand\n')
  assert budget(['balance'], tmp_path).returncode != 0


# ---------------------------------------------------------------- budget rule before each wrapper

def test_check_go_floor_console_reading_dates_and_usage(tmp_path):
  r = budget(['check', 'tdt', 'l4'], tmp_path)
  assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout + r.stderr
  w = sum(fb2.worst_fb(p) for p in parts('tdt') if p['platform'] == 'l4')
  r = budget(['check', 'tdt', 'l4', f'{w + 20:.2f}'], tmp_path)                        # console lower: it is used
  assert r.returncode == 1 and '< 25 USD' in r.stdout
  r = budget(['check', 'tdt', 'l4', '5000'], tmp_path)                                 # console higher: the estimate
  assert r.returncode == 0 and 'balance used 350.83' in r.stdout
  r = budget(['check', 'rco', 'v5e'], tmp_path, now='2026-12-11T00:00:00Z')
  assert r.returncode == 1 and 'launch after 2026-12-10' in r.stdout
  assert budget(['check', 'feh', 'l4'], tmp_path).returncode == 2
  assert budget(['check', 'trf', 'l4', 'x'], tmp_path).returncode == 2


def test_expected_end_after_finish_by_is_refused(tmp_path, monkeypatch, capsys):
  (tmp_path / 'af3').mkdir()
  for k, v in env_for(tmp_path, '2026-12-10T20:00:00Z').items():
    monkeypatch.setenv(k, v)
  monkeypatch.setitem(fb2.LABELS['rcc'], 'slots', {'cpu': 4})                    # four VMs: about 47 h
  assert fb2.check('rcc', 'cpu') == 1
  assert 'cannot finish by 2026-12-11' in capsys.readouterr().out
  monkeypatch.setitem(fb2.LABELS['rcc'], 'slots', {'cpu': 16})                   # sixteen: about 12 h
  assert fb2.check('rcc', 'cpu') == 0


def test_part_b_needs_part_a_and_the_new_credit(tmp_path):
  r = budget(['check', 'tdt', 'a100'], tmp_path)
  assert r.returncode == 1 and 'part A has not ended' in r.stdout and 'new credit' in r.stdout
  part_a_done(tmp_path, 'tdt')
  r = budget(['check', 'tdt', 'a100'], tmp_path, now='2026-12-04T09:00:00Z')
  assert r.returncode == 1 and 'new credit' in r.stdout and 'part A has not ended' not in r.stdout
  (tmp_path / 'credit.txt').write_text('1000 2026-12-08\n')
  r = budget(['check', 'tdt', 'a100'], tmp_path, now='2026-12-04T09:00:00Z')
  assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout + r.stderr


def test_part_b_dates_of_the_deviation_row(tmp_path):
  # part B launches by 2026-12-16 and ends by 2026-12-17; part A keeps 2026-12-10 and 2026-12-11
  part_a_done(tmp_path, 'tdt')
  (tmp_path / 'credit.txt').write_text('1000 2026-12-12\n')
  r = budget(['check', 'tdt', 'a100'], tmp_path, now='2026-12-12T09:00:00Z')
  assert r.returncode == 0 and 'launch by 2026-12-16, finish by 2026-12-17' in r.stdout, r.stdout + r.stderr
  r = budget(['guard', 'harness/plans/tdt/tdt_atd_01.yaml'], tmp_path, now='2026-12-16T23:00:00Z')
  assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout
  r = budget(['guard', 'harness/plans/tdt/tdt_atd_r2_04.yaml'], tmp_path, now='2026-12-17T00:00:00Z')
  assert r.returncode == 1 and 'launch after 2026-12-16' in r.stdout
  r = budget(['check', 'tdt', 'a100'], tmp_path, now='2026-12-17T22:00:00Z')            # 3.3 h: past 2026-12-17
  assert r.returncode == 1 and 'cannot finish by 2026-12-17' in r.stdout
  r = budget(['guard', 'harness/plans/tdt/tdt_gtd_01.yaml'], tmp_path, now='2026-12-11T00:00:00Z')
  assert r.returncode == 1 and 'launch after 2026-12-10' in r.stdout


def test_running_wrappers_of_other_follow_ups_are_subtracted(tmp_path):
  session(tmp_path, 'l4', 'tdt_gtd_01', '2026-12-04T07:00:00Z')                        # running, no end
  r = budget(['check', 'trf', 'l4'], tmp_path)
  assert r.returncode == 0 and 'running wrapper tdt l4' in r.stdout, r.stdout


# ---------------------------------------------------------------- stop rule before each part

def test_guard_go_and_part_b_and_unknown_plan(tmp_path):
  r = budget(['guard', 'harness/plans/tdt/tdt_gtd_01.yaml'], tmp_path)
  assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout + r.stderr
  r = budget(['guard', 'harness/plans/tdt/tdt_atd_01.yaml'], tmp_path)
  assert r.returncode == 1 and 'part A has not ended' in r.stdout and 'new credit' in r.stdout
  assert not (tmp_path / 'balance_stop.txt').exists()
  assert budget(['guard', 'harness/plans/xvm/xvm_g_r3_01.yaml'], tmp_path).returncode == 1
  r = budget(['guard', 'harness/plans/feh/feh_spr_01.yaml'], tmp_path)
  assert r.returncode == 0, r.stdout + r.stderr
  r = budget(['guard', 'harness/plans/rco/rco_v5o_r2_01.yaml'], tmp_path, now='2026-12-11T00:00:00Z')
  assert r.returncode == 1 and 'launch after 2026-12-10' in r.stdout


def test_guard_stops_the_next_launch_when_the_estimated_balance_falls_below_the_floor(tmp_path):
  # 330 USD spent on the L4 at the on-demand price of the tdt parts (a lost session of 368 h)
  p = next(x for x in parts('tdt') if x['part'] == 'tdt_gtd_01')
  hours = 330.0 / float(p['usd_per_h_planned'])
  t0 = dt.datetime(2026, 11, 20)
  start, end = f'{t0:%Y-%m-%dT%H:%M:%SZ}', f'{t0 + dt.timedelta(hours=hours):%Y-%m-%dT%H:%M:%SZ}'
  session(tmp_path, 'l4', 'tdt_gtd_01', start, end=end, code='1')
  r = budget(['balance'], tmp_path, now='2026-12-05T00:00:00Z')
  assert float(r.stdout) < 25.0
  r = budget(['guard', 'harness/plans/rco/rco_v6o_r2_01.yaml'], tmp_path, now='2026-12-05T00:00:00Z')
  assert r.returncode == 1 and 'estimated balance after this part' in r.stdout
  assert (tmp_path / 'balance_stop.txt').is_file()
  # every later part of the six follow-ups is refused while the balance marker exists, the cheap one too
  r = budget(['guard', 'harness/plans/feh/feh_spr_01.yaml'], tmp_path, now='2026-12-05T00:00:00Z')
  assert r.returncode == 1 and 'balance stop marker' in r.stdout
  r = budget(['check', 'feh', 'cpu'], tmp_path, now='2026-12-05T00:00:00Z')
  assert r.returncode == 1 and 'balance stop marker' in r.stdout


def test_guard_counts_what_started_parts_of_other_follow_ups_still_need(tmp_path):
  # with 300 USD of other started work, a part that alone would pass is refused once the balance cannot cover it
  bal = 352.83 - 2.0
  rows = [p for p in parts('rcc')]
  session(tmp_path, 'cpu', rows[0]['part'], '2026-12-04T07:00:00Z', prov='spot')       # rcc wrapper started, 1 h
  need_rcc = sum(float(p['expected_usd_planned']) for p in rows)
  r = budget(['guard', 'harness/plans/trf/trf_gtf_01.yaml'], tmp_path)
  assert r.returncode == 0, r.stdout
  got = float(r.stdout.split('still needed by the started parts of follow-ups 22 to 27 ')[1].split(',')[0])
  assert got == pytest.approx(need_rcc - float(rows[0]['usd_per_h_planned']), abs=0.02)   # its 1 h is spent
  assert bal > need_rcc


def test_guard_prices_a_relaunch_on_demand(tmp_path):
  p = next(x for x in parts('rch') if x['part'] == 'rch_v6h_r2_01')
  r = budget(['guard', 'harness/plans/rch/rch_v6h_r2_01.yaml'], tmp_path, PROVISIONING='standard',
             V6E_PROVISIONING='standard')
  assert r.returncode == 0 and f'this part {float(p["expected_usd_on_demand"]):.2f}' in r.stdout, r.stdout


def test_spent_counts_every_session_of_the_six(tmp_path):
  session(tmp_path, 'cpu', 'rcc_c_r2_01', '2026-12-04T00:00:00Z', end='2026-12-04T01:00:00Z', code='1', prov='spot')
  session(tmp_path, 'cpu', 'rcc_c_r2_01', '2026-12-04T02:00:00Z', end='2026-12-04T04:00:00Z', prov='spot')
  session(tmp_path, 'cpu', 'feh_spr_01', '2026-12-04T02:00:00Z', end='2026-12-04T03:00:00Z', prov='spot')
  p = next(x for x in parts('rcc') if x['part'] == 'rcc_c_r2_01')
  f = next(x for x in parts('feh'))
  r = budget(['spent', 'rcc'], tmp_path, now='2026-12-04T05:00:00Z')
  assert float(r.stdout) == pytest.approx(3 * float(p['usd_per_h_planned']), abs=0.01)
  r = budget(['spent', 'all'], tmp_path, now='2026-12-04T05:00:00Z')
  assert float(r.stdout) == pytest.approx(3 * float(p['usd_per_h_planned']) + float(f['usd_per_h_planned']), abs=0.01)


# ---------------------------------------------------------------- guarded launcher and credit check

def guarded(tmp_path, plan, now, platform='l4'):
  stub = tmp_path / 'stub.sh'
  stub.write_text('echo "stub launcher PLAN=$PLAN"\n')
  (tmp_path / 'af3').mkdir(exist_ok=True)
  env = env_for(tmp_path, now, PLAN=plan, PLATFORM=platform, FU22_27_GUARD_LOG=str(tmp_path / 'guard.tsv'),
                FU22_27_LAUNCHER=str(stub), FU22_27_GUARD_SLEEP='0')
  return subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'fu22_27_guarded_launch.sh')],
                        capture_output=True, text=True, cwd=REPO, env=env)


def test_guarded_launcher_execs_on_go_and_writes_the_marker_only_for_the_cap_or_the_date(tmp_path):
  r = guarded(tmp_path, 'harness/plans/tdt/tdt_gtd_01.yaml', '2026-12-04T08:00:00Z')
  assert r.returncode == 0 and 'stub launcher PLAN=harness/plans/tdt/tdt_gtd_01.yaml' in r.stdout, r.stdout + r.stderr
  assert not (tmp_path / 'marker.txt').exists() and (tmp_path / 'guard.tsv').read_text().count('\n') == 1
  r = guarded(tmp_path, 'harness/plans/tdt/tdt_atd_01.yaml', '2026-12-04T08:00:00Z', 'a100')   # part B
  assert r.returncode == 3 and 'stub launcher' not in r.stdout and not (tmp_path / 'marker.txt').exists()
  r = guarded(tmp_path, 'harness/plans/tdt/tdt_gtd_02.yaml', '2026-12-11T00:00:00Z')
  assert r.returncode == 3 and 'launch after 2026-12-10' in (tmp_path / 'marker.txt').read_text()


def test_credit_check_script_usage_and_estimate(tmp_path):
  for args in (['dtp', 'l4'], ['trf', 'l4', 'x']):
    r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'credit_check_fu22_27.sh')] + args,
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2
  (tmp_path / 'af3').mkdir()
  r = subprocess.run(['bash', str(REPO / 'scripts' / 'monitor' / 'credit_check_fu22_27.sh'), 'feh', 'cpu'],
                     capture_output=True, text=True, cwd=REPO, env=env_for(tmp_path, '2026-12-04T08:00:00Z'))
  assert r.returncode == 0 and r.stdout.strip().endswith('GO'), r.stdout + r.stderr
