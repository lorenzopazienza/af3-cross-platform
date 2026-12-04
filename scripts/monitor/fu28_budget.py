"""Budget rule of follow-up 28 (label pyv; notes/analysis_plan.md section 10, row "Follow-up experiment 28", items f and
g), read-only. Sibling of scripts/monitor/fu22_27_budget.py, whose spend of a session and cap rule it uses unchanged,
with three changes: the balance, the floor and the worst case of the wrapper check. Follow-up 28 runs with the Google
TPU Builders credit left after follow-ups 22 to 27 (part B of follow-up 22 waits for a further credit), so its balance
starts from the console reading taken after every part of follow-ups 22 to 27 had ended: BAL0 = 114.12 USD, read by
Lorenzo on 2026-12-04 at 17:40 Rome time (16:40Z). At 09:40Z the console read 139.00 USD; no run started in between. The
floor is 0 USD (follow-ups 22 to 27 keep 25 USD), because of this reading: with a floor of 25 USD the a100 wrapper could
not pass even after an L4 arm at its expected cost. The estimated balance is BAL0, plus a further amount recorded in
results/fu22_27_new_credit.txt with a section 10 row (the file of follow-ups 22 to 27, read by both rules), less 1 USD
for the smoke test, less the spend of every session of follow-ups 22 to 28 whose VM started at or after the reading. A
balance read from the console before a wrapper replaces the estimate when it is lower. The rule of follow-ups 22 to 27
keeps its floor of 25 USD and gains one term, the spend of follow-up 28, which can only lower its estimated balance. The
wrapper check uses each part's worst case without a relaunch (worst_usd_planned): both wrappers run on demand, and a
relaunched part passes the guard again, which applies the floor with the part's own worst case.

    python3 scripts/monitor/fu28_budget.py check WRAPPER [BALANCE_USD]   # before each wrapper (l4 or a100)
    python3 scripts/monitor/fu28_budget.py guard PLAN                    # before each part (guarded launcher)
    python3 scripts/monitor/fu28_budget.py balance                       # estimated balance now
    python3 scripts/monitor/fu28_budget.py spent                         # follow-up 28 spend so far (USD)
    python3 scripts/monitor/fu28_budget.py costs                         # expected, realistic, worst, cap

check: GO if (1) the balance (the estimate, or the console reading when lower), minus what every other running wrapper
of follow-ups 22 to 28 may still spend (its worst case less its spend), minus this wrapper's worst case, stays at or
above the floor (0 USD); (2) the follow-up's spend so far, plus what its other running wrapper may still spend, plus
this wrapper's worst case with fallback, stays within the cap of 145 USD; (3) no stop marker of follow-up 28 and no
balance marker of follow-ups 22 to 28 exists; (4) launch on or before 2026-12-10, expected end on or before 2026-12-11.
With 113.12 USD (BAL0 less the smoke test), the two wrappers together leave -0.68 USD at worst, below the floor: the
check refuses the second wrapper while the first runs. Launched after the L4 wrapper has ended, the a100 wrapper passes
if the L4 spent at most 24.71 USD (expected 20.71, worst 25.39) and the console reading allows it. Otherwise ATp runs
later with a further credit, with dates fixed in a row before its launch.
guard: NO GO if a marker exists; if the follow-up's projected spend (spend so far, plus what its other parts still
need, plus this part's expected cost) exceeds the cap; if the estimated balance, less what every started part of
follow-ups 22 to 28 still needs, less this part's worst case, falls below the floor (then it writes the balance marker
results/fu28_balance_stop.txt, which refuses every later part of follow-up 28 until Lorenzo decides in a row); or
after 2026-12-10.
NOW=YYYY-MM-DDTHH:MM:SSZ replaces the clock, RESULTS_AF3 the results folder, FU28_MARKER, FU28_BALANCE_MARKER and
FU22_27_CREDIT the marker and credit files (tests). Prints GO or NO GO with the reasons; exit 0 for GO, 1 for NO GO,
2 for a usage error. Standard library only; reads only local files, writes only the balance marker.
"""
import csv
import datetime as dt
import os
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'monitor'))
import fu14_budget as fb  # noqa: E402
import fu22_27_budget as fu  # noqa: E402

LABEL = 'pyv'
FU = 28
BAL0 = 114.12                   # TPU Builders balance read by Lorenzo on 2026-12-04 at 17:40 Rome time
BAL0_READ = '2026-12-04T16:40:00Z'
FLOOR = 0.0                     # follow-up 28 only (row item g); follow-ups 22 to 27 keep fu.FLOOR = 25 USD
SMOKE_ALLOWANCE = 1.0           # the L4 smoke test, on demand, 60 min deadline
CAP = 145.0                     # ceil5(1.15 x the worst case with fallback of every part)
DATES = ('2026-12-10', '2026-12-11')
WRAPPERS = {'l4': ('GTp',), 'a100': ('ATp',)}
SLOTS = {'l4': 12, 'a100': 4}
SESSION = re.compile(r'^\d{8}T\d{6}Z_(l4|a100)_(pyv_(?:gtp|atp)_\d\d)$')


def _day_after(d):
  return dt.datetime.strptime(d, '%Y-%m-%d') + dt.timedelta(days=1)


def read_time():
  return dt.datetime.strptime(BAL0_READ, '%Y-%m-%dT%H:%M:%SZ')


def marker():
  return pathlib.Path(os.environ.get('FU28_MARKER') or REPO / 'results' / f'{LABEL}_cap_stop.txt')


def balance_marker():
  return pathlib.Path(os.environ.get('FU28_BALANCE_MARKER') or REPO / 'results' / 'fu28_balance_stop.txt')


def parts():
  return {p['part']: p for p in csv.DictReader(open(REPO / 'harness' / 'plans' / f'{LABEL}_parts.csv'))}


def sessions(ps, t, pattern):
  """fu22_27_budget.sessions for the sessions whose name matches pattern, with the VM start ('start', or None)."""
  af3 = pathlib.Path(os.environ.get('RESULTS_AF3') or REPO / 'results' / 'af3')
  out, seen = [], set()
  for s in sorted(af3.glob('*')) + sorted((af3 / '.launcher').glob('*')):
    m = pattern.match(s.name)
    f = s / 'launcher_events.txt'
    if not m or m.group(2) not in ps or not f.is_file() or s.name in seen:
      continue
    seen.add(s.name)
    p = ps[m.group(2)]
    ev, code = fb.events(f)
    prov = 'standard'
    for d in (s, af3 / '.launcher' / s.name):
      rec = d / 'launch_record.txt'
      if rec.is_file():
        for line in rec.read_text().splitlines():
          if line.startswith('PROVISIONING='):
            prov = line.split('=', 1)[1]
    rate = float(p['usd_per_h_planned']) if prov == p['provisioning'] else float(p['usd_per_h_on_demand'])
    start = next((v for k, v in ev.items() if k.startswith('vm:')), None)
    end = ev.get('delete:done') or ev.get('delete:the') or ev.get('launcher:exit') or t
    spent = (end - start).total_seconds() / 3600 * rate if start else 0.0
    out.append({'name': s.name, 'part': m.group(2), 'spent': spent, 'running': 'launcher:exit' not in ev,
                'ok': code == '0', 'start': start})
  return out


def state(t):
  """(follow-up 28 parts, follow-ups 22 to 27 parts, their sessions)."""
  ps, aps = parts(), fu.all_parts()
  return ps, aps, sessions(ps, t, SESSION), sessions(aps, t, fu.SESSION)


def estimated_balance(ss, ss22):
  after = [s for s in ss + ss22 if s['start'] is not None and s['start'] >= read_time()]
  return BAL0 + fu.new_credit() - SMOKE_ALLOWANCE - sum(s['spent'] for s in after)


def wrapper_of(p):
  return next(w for w, arms in WRAPPERS.items() if p['arm'] in arms)


def running_wrappers(ps, ss):
  """{wrapper: what it may still spend} of the running wrappers of follow-up 28."""
  out = {}
  for s in ss:
    if s['running']:
      out[wrapper_of(ps[s['part']])] = None
  for w in out:
    rows = [p for p in ps.values() if p['arm'] in WRAPPERS[w]]
    spent = sum(s['spent'] for s in ss if s['part'] in {p['part'] for p in rows})
    out[w] = max(0.0, sum(worst(p) for p in rows) - spent)
  return out


def worst(p):
  """The part's worst case without a relaunch, at its planned provisioning (on demand for both wrappers)."""
  return float(p['worst_usd_planned'])


def check(wrapper, bal_read=None):
  t = fb.now()
  ps, aps, ss, ss22 = state(t)
  rows = [p for p in ps.values() if p['arm'] in WRAPPERS[wrapper]]
  worst_w = sum(worst(p) for p in rows)
  worst_cap = sum(fu.worst_fb(p) for p in rows)
  est = sum(float(p['expected_usd_planned']) for p in rows)
  spent = sum(s['spent'] for s in ss)
  bal_est = estimated_balance(ss, ss22)
  bal = bal_est if bal_read is None else min(bal_est, bal_read)
  reasons = []
  print(f'follow-up {FU} ({LABEL}), wrapper {wrapper} ({", ".join(WRAPPERS[wrapper])}; {len(rows)} parts, '
        f'{rows[0]["provisioning"]}): expected {est:.2f} USD, worst case {worst_w:.2f} (with fallback {worst_cap:.2f}); estimated TPU '
        f'Builders balance {bal_est:.2f} USD ({BAL0:.2f} read at {BAL0_READ}, plus a recorded further amount of '
        f'{fu.new_credit():.2f}, less {SMOKE_ALLOWANCE:.2f} for the smoke test and the spend of follow-ups 22 to 28 '
        'since the reading)' + ('' if bal_read is None else f'; console reading {bal_read:.2f}')
        + f'; balance used {bal:.2f}; follow-up {FU} spend so far {spent:.2f}')
  others = {f'{LABEL} {w}': v for w, v in running_wrappers(ps, ss).items() if w != wrapper}
  others22 = {f'{lab} {w}': v for (lab, w), v in fu.running_wrappers(aps, ss22).items()}
  for name, need in sorted({**others, **others22}.items()):
    print(f'running wrapper {name}: may still spend up to {need:.2f} USD (its worst case less its spend), '
          'subtracted')
  left = bal - sum(others.values()) - sum(others22.values()) - worst_w
  proj = spent + sum(others.values()) + worst_cap
  print(f'balance minus what is still to come {left:.2f} USD (floor {FLOOR:.0f}); follow-up {FU} spend projected with '
        f'this wrapper\'s worst case with fallback {proj:.2f} USD (cap {CAP:.0f})')
  if left < FLOOR:
    reasons.append(f'balance minus what is still to come {left:.2f} < {FLOOR:.0f} USD')
  if proj > CAP:
    reasons.append(f'projected spend {proj:.2f} > {CAP:.0f} USD')
  for m in (marker(), balance_marker(), fu.balance_marker()):
    if m.is_file():
      reasons.append(f'the stop marker {m.name} exists (Lorenzo decides)')
  h = fu.hours(rows, SLOTS)
  end = t + dt.timedelta(hours=h)
  print(f'expected duration {h:.1f} h: from {t:%Y-%m-%d %H:%M} UTC to about {end:%Y-%m-%d %H:%M} UTC '
        f'(launch by {DATES[0]}, finish by {DATES[1]} 24:00 UTC)')
  if t >= _day_after(DATES[0]):
    reasons.append(f'launch after {DATES[0]} (row item h)')
  if end > _day_after(DATES[1]):
    reasons.append(f'its runs cannot finish by {DATES[1]} (row item h)')
  print('GO' if not reasons else 'NO GO: ' + '; '.join(reasons))
  return 0 if not reasons else 1


def still_needed(p, ss, started):
  """fu22_27_budget.still_needed for a part of follow-up 28 (started: the wrappers of follow-up 28 with a session)."""
  mine = [s for s in ss if s['part'] == p['part']]
  if any(s['ok'] for s in mine):
    return 0.0
  run = [s for s in mine if s['running']]
  if run:
    return max(0.0, float(p['expected_usd_planned']) - sum(s['spent'] for s in run))
  return float(p['expected_usd_planned']) if wrapper_of(p) in started else 0.0


def guard(plan):
  path = pathlib.Path(plan)
  name = path.stem.lower()
  t = fb.now()
  ps, aps, ss, ss22 = state(t)
  if path.parent.name != LABEL or name not in ps:
    print(f'guard: {plan} is not a part of follow-up {FU}; NO GO')
    return 1
  me = ps[name]
  started = {wrapper_of(ps[s['part']]) for s in ss} | {wrapper_of(me)}
  started22 = {(aps[s['part']]['label'], fu.wrapper_of(aps[s['part']])) for s in ss22}
  running = {s['part'] for s in ss if s['running']}
  spent = sum(s['spent'] for s in ss)
  need = sum(still_needed(p, ss, started) for p in ps.values()
             if p['part'] != name and (p['platform'] != me['platform'] or p['part'] in running))
  need22 = sum(fu.still_needed(p, ss22, started22) for p in aps.values())
  prov = os.environ.get('PROVISIONING') or ('spot' if os.environ.get('SPOT', '1') == '1' else 'standard')
  planned = prov == me['provisioning']
  mine = float(me['expected_usd_planned'] if planned else me['expected_usd_on_demand'])
  mine_w = float(me['worst_usd_planned'] if planned else me['worst_usd_on_demand'])
  proj = spent + need + mine
  bal = estimated_balance(ss, ss22)
  left = bal - need - need22 - mine_w
  print(f'guard {name} ({prov}): follow-up {FU} spend so far {spent:.2f} USD, still needed by its other parts '
        f'{need:.2f}, this part {mine:.2f}: projected {proj:.2f} USD (cap {CAP:.0f}); estimated balance {bal:.2f} USD, '
        f'still needed by the started parts of follow-ups 22 to 27 {need22:.2f}, this part at worst {mine_w:.2f}: '
        f'{left:.2f} left (floor {FLOOR:.0f})')
  reasons = []
  for m in (marker(), balance_marker(), fu.balance_marker()):
    if m.is_file():
      reasons.append(f'the stop marker {m} exists (Lorenzo decides)')
  if proj > CAP:
    reasons.append(f'projected spend {proj:.2f} > {CAP:.0f} USD')
  if left < FLOOR:
    reasons.append(f'estimated balance after this part {left:.2f} < {FLOOR:.0f} USD (floor)')
    if not balance_marker().is_file():
      balance_marker().parent.mkdir(parents=True, exist_ok=True)
      balance_marker().write_text(f'{t:%Y-%m-%dT%H:%M:%SZ}\t{plan}\testimated balance after this part {left:.2f} < '
                                  f'{FLOOR:.0f} USD\n')
  if t >= _day_after(DATES[0]):
    reasons.append(f'launch after {DATES[0]} (row item h)')
  print('GO' if not reasons else 'NO GO: ' + '; '.join(reasons))
  return 0 if not reasons else 1


def costs():
  ps = list(parts().values())
  print('| FU | label | part | parts | expected | realistic with fallback | worst, no preemption | worst with fallback '
        '| every part lost once | cap |')
  print('|---|---|---|---|---|---|---|---|---|---|')
  tot = [0.0] * 5
  for rp in ('A', 'B'):
    q = [p for p in ps if p['row_part'] == rp]
    v = [sum(float(p['expected_usd_planned']) for p in q), sum(fu.realistic_fb(p) for p in q),
         sum(float(p['worst_usd_planned']) for p in q), sum(fu.worst_fb(p) for p in q),
         sum(float(p['worst_usd_planned']) + fu.fallback_col(p, 'worst') for p in q)]
    tot = [a + b for a, b in zip(tot, v)]
    print(f'| {FU} | {LABEL} | {rp} | {len(q)} | ' + ' | '.join(f'{x:.2f}' for x in v) + ' | |')
  print(f'| {FU} | {LABEL} | all | {len(ps)} | ' + ' | '.join(f'{x:.2f}' for x in tot)
        + f' | {CAP:.0f} (rule {fu.cap_of(ps):.0f}) |')
  return 0


def main(argv):
  if (len(argv) in (2, 3) and argv[0] == 'check' and argv[1] in WRAPPERS
          and (len(argv) == 2 or re.fullmatch(r'[0-9]+(\.[0-9]+)?', argv[2]))):
    return check(argv[1], float(argv[2]) if len(argv) == 3 else None)
  if len(argv) == 2 and argv[0] == 'guard':
    return guard(argv[1])
  if argv == ['balance']:
    t = fb.now()
    _, _, ss, ss22 = state(t)
    print(f'{estimated_balance(ss, ss22):.2f}')
    return 0
  if argv == ['spent']:
    _, _, ss, _ = state(fb.now())
    print(f'{sum(s["spent"] for s in ss):.2f}')
    return 0
  if argv == ['costs']:
    return costs()
  print('usage: fu28_budget.py check l4|a100 [BALANCE_USD] | guard PLAN | balance | spent | costs', file=sys.stderr)
  return 2


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
