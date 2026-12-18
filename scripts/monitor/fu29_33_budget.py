"""Budget rule of follow-ups 29 to 33 (labels pyh, rcd, cch, f32c, mlf; notes/analysis_plan.md section 10, their
specification rows, items f and g), read-only except for one marker. Sibling of scripts/monitor/fu28_budget.py, whose
spend of a session, wrapper check and guard it follows; the differences are in this text.

    python3 scripts/monitor/fu29_33_budget.py check LABEL WRAPPER [BALANCE_USD]  # before each wrapper
    python3 scripts/monitor/fu29_33_budget.py guard PLAN                         # before each part (guarded launcher)
    python3 scripts/monitor/fu29_33_budget.py balance                            # estimated balance now
    python3 scripts/monitor/fu29_33_budget.py spent [LABEL]                      # spend so far (USD)
    python3 scripts/monitor/fu29_33_budget.py costs                              # expected, worst, cap per label

The five follow-ups share one balance and one floor, and each has its own cap.
Balance: these follow-ups run after the data freeze of 2026-12-17, so no earlier follow-up is still spending. The
starting balance is not written into this file. It is read from results/fu29_33_balance.txt, one line
"YYYY-MM-DDTHH:MM:SSZ<TAB>AMOUNT_USD<TAB>source" that Lorenzo writes from the billing console before the first launch,
with a section 10 row. Without that file every check and every guard answers NO GO, so nothing launches on a guessed
balance. The estimated balance is that amount, less the smoke allowance (2 USD: one A100 part of 60 min for the
Python install and one CPU part of 90 min for the float32 trunk), less the spend of every session of these five
follow-ups whose VM started at or after the reading. A console reading given to check replaces the estimate when it is
lower.
Floor: 25 USD, as follow-ups 22 to 27 (item g of their rows), so that a wrong estimate cannot empty the account.
Caps, item g of each row (Lorenzo's decision of 2026-12-17 in the evening: the speed of the results comes before
their cost, so a cap must never stop a relaunch). Each cap is ceil5 of the larger of two worst cases of the label:
every part on demand (every part preempted and relaunched at the on-demand price) and every part lost once and
relaunched at the price it will run at (Spot again on the H100, which has no on-demand quota):
  pyh 80 (71.30 on demand, 75.97 relaunched), rcd 140 (130.80, 139.34), mlf 310 (277.06, 308.56), f32c 325 (361.64,
  201.44) and cch 30 (12.70 on demand, 25.42 relaunched, smoke parts included). The four caps written on 2026-12-17 fit
  in the balance read that day at 22:37 Rome time, 892.48 USD, less the floor, that is 867.48 USD: they sum to 855
  with cch's provisional 10. f32c is the one cap below its own larger worst case (325 against 365): it covers every
  part lost once and relaunched on Spot more than three times over, and 107 of its 120 parts run on demand, but not
  all 120 of them, which would mean that Spot CPU capacity had gone and is a decision for Lorenzo and a row, not for
  the guard. cch's cap was 10 USD, provisional, until its plans existed; recomputed from them by the same rule
  (harness/plans/cch_table.md, implementation row of follow-up 31) it is 30 USD, and the five caps sum to 885 USD,
  17.52 USD above 867.48. The sum is not itself a rule: the floor is. A part lost to preemption and relaunched passes
  the guard again, which applies the floor with the part's own worst case. Follow-up 31's budget wrapper l4 holds
  all its parts, smoke included; its check runs once, before the first of its launches, and every part passes the
  guard.
Dates: every row fixes launch by 2026-12-19 and every run finished by 2026-12-19 at 17:00Z (18:00 Rome). check adds
the expected duration of the wrapper to the clock and refuses a launch that cannot finish by then; guard refuses a
part launched after 2026-12-19. The rule never stops a running process and never chooses by results: a part the clock
stops is reported as incomplete, and its follow-up does not enter the ISC version.
check: GO if (1) the balance, minus what every other running wrapper of these follow-ups may still spend, minus this
wrapper's worst case, stays at or above the floor; (2) the label's spend so far, plus what its other running wrappers
may still spend, plus this wrapper's worst case, stays within the label's cap; (3) no stop marker of the label and no
balance marker exists; (4) the wrapper can finish by the deadline.
guard: NO GO if a marker exists, if the label's projected spend exceeds its cap, if the estimated balance less what
every started part still needs less this part's worst case falls below the floor (then it writes the balance marker
results/fu29_33_balance_stop.txt, which refuses every later part until Lorenzo decides in a row), or after the launch
date. NOW=YYYY-MM-DDTHH:MM:SSZ replaces the clock, RESULTS_AF3 the results folder, FU29_33_BALANCE the balance file,
FU29_33_MARKER_DIR the folder of the cap markers and FU29_33_BALANCE_MARKER the balance marker (tests). Prints GO or
NO GO with the reasons; exit 0 for GO, 1 for NO GO, 2 for a usage error. Standard library only; reads only local
files, writes only the balance marker.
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

FLOOR = 25.0
SMOKE_ALLOWANCE = 2.0
DEADLINE = '2026-12-19T17:00:00Z'       # every run finished by 18:00 Rome on 2026-12-19
LAUNCH_BY = '2026-12-19'
# label: (follow-up, cap USD, {wrapper: (arms)}, {platform: slots}, parts csv)
LABELS = {
    'pyh': (29, 80.0, {'h100': ('Hdp',), 'a100': ('Adp',)}, {'h100': 5, 'a100': 5},
            'harness/plans/pyh_parts.csv'),
    'rcd': (30, 140.0, {'h100': ('Hfd_r2',)}, {'h100': 8}, 'harness/plans/rcd_parts.csv'),
    'cch': (31, 30.0, {'l4': ('Gs1', 'Gs2', 'Ga', 'Gda', 'Gb1', 'Gdb1', 'Gb2', 'Gdb2')}, {'l4': 4},
            'harness/plans/cch_parts.csv'),
    'f32c': (32, 325.0, {'cpu': ('Cf',)}, {'cpu': 90}, 'harness/plans/f32c_parts.csv'),
    'mlf': (33, 310.0, {'v5e': ('V5f',), 'v6e': ('V6f',), 'l4': ('Gf', 'GTf'), 'a100': ('Af',), 'h100': ('Hf',)},
            {'v5e': 3, 'v6e': 4, 'l4': 10, 'a100': 9, 'h100': 9}, 'harness/plans/mlf/mlf_parts.csv'),
}
SESSION = re.compile(r'^\d{8}T\d{6}Z_(v6e|v5e|l4|a100|h100|cpu)_((pyh|rcd|cch|f32c|mlf)_[a-z0-9_]+)$')


def _day_after(d):
  return dt.datetime.strptime(d, '%Y-%m-%d') + dt.timedelta(days=1)


def deadline():
  return dt.datetime.strptime(DEADLINE, '%Y-%m-%dT%H:%M:%SZ')


def marker(label):
  d = pathlib.Path(os.environ.get('FU29_33_MARKER_DIR') or REPO / 'results')
  return d / f'{label}_cap_stop.txt'


def balance_marker():
  return pathlib.Path(os.environ.get('FU29_33_BALANCE_MARKER') or REPO / 'results' / 'fu29_33_balance_stop.txt')


def balance_file():
  return pathlib.Path(os.environ.get('FU29_33_BALANCE') or REPO / 'results' / 'fu29_33_balance.txt')


def balance_reading():
  """(amount USD, time of the reading) from results/fu29_33_balance.txt, or None when the file is absent."""
  f = balance_file()
  if not f.is_file():
    return None
  for line in f.read_text().splitlines():
    if line.strip() and not line.startswith('#'):
      parts_ = line.split('\t')
      if len(parts_) < 2:
        return None
      return float(parts_[1]), dt.datetime.strptime(parts_[0].strip(), '%Y-%m-%dT%H:%M:%SZ')
  return None


def parts(label=None):
  """{part: row} of one label, or of every label whose parts file exists."""
  out = {}
  for lab, (_, _, _, _, rel) in LABELS.items():
    if label and lab != label:
      continue
    f = REPO / rel
    if not f.is_file():
      if label:
        raise SystemExit(f'{rel} is missing: generate the plans of {lab} first')
      continue
    for p in csv.DictReader(open(f)):
      out[p['part']] = p
  return out


def sessions(ps, t):
  """[{name, part, spent, running, ok, start}] of every session of these follow-ups (fu28_budget.sessions)."""
  af3 = pathlib.Path(os.environ.get('RESULTS_AF3') or REPO / 'results' / 'af3')
  out, seen = [], set()
  for s in sorted(af3.glob('*')) + sorted((af3 / '.launcher').glob('*')):
    m = SESSION.match(s.name)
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
                'ok': code == '0', 'start': start, 'label': p['label']})
  return out


def estimated_balance(ss):
  """(estimate, reading) or (None, None) when results/fu29_33_balance.txt is absent."""
  r = balance_reading()
  if r is None:
    return None, None
  bal0, t0 = r
  after = [s for s in ss if s['start'] is not None and s['start'] >= t0]
  return bal0 - SMOKE_ALLOWANCE - sum(s['spent'] for s in after), r


def wrapper_of(p):
  return next(w for w, arms in LABELS[p['label']][2].items() if p['arm'] in arms)


def worst(p):
  return float(p['worst_usd_planned'])


def expected(p):
  return float(p['expected_usd_planned'])


def running_wrappers(ps, ss):
  """{(label, wrapper): what it may still spend} of the wrappers with a running session."""
  out = {}
  for s in ss:
    if s['running']:
      out[(s['label'], wrapper_of(ps[s['part']]))] = None
  for lab, w in out:
    rows = [p for p in ps.values() if p['label'] == lab and p['arm'] in LABELS[lab][2][w]]
    spent = sum(s['spent'] for s in ss if s['part'] in {p['part'] for p in rows})
    out[(lab, w)] = max(0.0, sum(worst(p) for p in rows) - spent)
  return out


def check(label, wrapper, bal_read=None):
  fuN, cap, wrappers, slots, _ = LABELS[label]
  if wrapper not in wrappers:
    print(f'usage: wrapper of {label} is one of {", ".join(sorted(wrappers))}')
    return 2
  t = fb.now()
  ps = parts()
  ss = sessions(ps, t)
  rows = [p for p in ps.values() if p['label'] == label and p['arm'] in wrappers[wrapper]]
  if not rows:
    print(f'NO GO: no part of {label} {wrapper} in its parts file')
    return 1
  worst_w = sum(worst(p) for p in rows)
  est = sum(expected(p) for p in rows)
  spent = sum(s['spent'] for s in ss if s['label'] == label)
  bal_est, reading = estimated_balance(ss)
  reasons = []
  print(f'follow-up {fuN} ({label}), wrapper {wrapper} ({", ".join(wrappers[wrapper])}; {len(rows)} parts, '
        f'{rows[0]["provisioning"]}): expected {est:.2f} USD, worst case {worst_w:.2f}')
  if bal_est is None:
    print(f'NO GO: {balance_file()} is absent; write the console reading there first (one line: time, amount, source)')
    return 1
  bal = bal_est if bal_read is None else min(bal_est, bal_read)
  print(f'estimated balance {bal_est:.2f} USD ({reading[0]:.2f} read at {reading[0] and reading[1]:%Y-%m-%dT%H:%M:%SZ}'
        f', less {SMOKE_ALLOWANCE:.2f} for the smoke tests and the spend of follow-ups 29 to 33 since the reading)'
        + ('' if bal_read is None else f'; console reading {bal_read:.2f}')
        + f'; balance used {bal:.2f}; follow-up {fuN} spend so far {spent:.2f}')
  others = {k: v for k, v in running_wrappers(ps, ss).items() if k != (label, wrapper)}
  for (lab, w), need in sorted(others.items()):
    print(f'running wrapper {lab} {w}: may still spend up to {need:.2f} USD (its worst case less its spend), '
          'subtracted')
  left = bal - sum(others.values()) - worst_w
  proj = spent + sum(v for (lab, _), v in others.items() if lab == label) + worst_w
  print(f'balance minus what is still to come {left:.2f} USD (floor {FLOOR:.0f}); follow-up {fuN} spend projected with '
        f'this wrapper\'s worst case {proj:.2f} USD (cap {cap:.0f})')
  if left < FLOOR:
    reasons.append(f'balance minus what is still to come {left:.2f} < {FLOOR:.0f} USD')
  if proj > cap:
    reasons.append(f'projected spend {proj:.2f} > {cap:.0f} USD')
  for m in (marker(label), balance_marker()):
    if m.is_file():
      reasons.append(f'the stop marker {m.name} exists (Lorenzo decides)')
  h = fu.hours(rows, slots)
  end = t + dt.timedelta(hours=h)
  print(f'expected duration {h:.1f} h: from {t:%Y-%m-%d %H:%M} UTC to about {end:%Y-%m-%d %H:%M} UTC '
        f'(launch by {LAUNCH_BY}, every run finished by {DEADLINE})')
  if t >= _day_after(LAUNCH_BY):
    reasons.append(f'launch after {LAUNCH_BY} (row item h)')
  if end > deadline():
    reasons.append(f'its runs cannot finish by {DEADLINE} (row item h)')
  print('GO' if not reasons else 'NO GO: ' + '; '.join(reasons))
  return 0 if not reasons else 1


def still_needed(p, ss, started):
  """USD the part still needs: 0 once a session of it exited 0; what a running session has left; its expected cost
  when its wrapper has started; 0 otherwise (fu28_budget.still_needed)."""
  mine = [s for s in ss if s['part'] == p['part']]
  if any(s['ok'] for s in mine):
    return 0.0
  run = [s for s in mine if s['running']]
  if run:
    return max(0.0, expected(p) - sum(s['spent'] for s in run))
  return expected(p) if (p['label'], wrapper_of(p)) in started else 0.0


def guard(plan):
  path = pathlib.Path(plan)
  name = path.stem.lower()
  t = fb.now()
  ps = parts()
  ss = sessions(ps, t)
  if name not in ps:
    print(f'guard: {plan} is not a part of follow-ups 29 to 33; NO GO')
    return 1
  me = ps[name]
  label = me['label']
  fuN, cap = LABELS[label][0], LABELS[label][1]
  started = {(s['label'], wrapper_of(ps[s['part']])) for s in ss} | {(label, wrapper_of(me))}
  running = {s['part'] for s in ss if s['running']}
  spent = sum(s['spent'] for s in ss if s['label'] == label)
  need = sum(still_needed(p, ss, started) for p in ps.values()
             if p['part'] != name and p['label'] == label
             and (p['platform'] != me['platform'] or p['part'] in running))
  need_all = sum(still_needed(p, ss, started) for p in ps.values()
                 if p['part'] != name and (p['label'] != label or p['platform'] != me['platform']
                                           or p['part'] in running))
  prov = os.environ.get('PROVISIONING') or ('spot' if os.environ.get('SPOT', '1') == '1' else 'standard')
  planned = prov == me['provisioning']
  mine = float(me['expected_usd_planned'] if planned else me['expected_usd_on_demand'])
  mine_w = float(me['worst_usd_planned'] if planned else me.get('worst_usd_on_demand') or me['worst_usd_planned'])
  proj = spent + need + mine
  bal, reading = estimated_balance(ss)
  reasons = []
  if bal is None:
    print(f'guard {name}: {balance_file()} is absent; write the console reading there first')
    print('NO GO: no recorded balance')
    return 1
  left = bal - need_all - mine_w
  print(f'guard {name} ({prov}): follow-up {fuN} spend so far {spent:.2f} USD, still needed by its other parts '
        f'{need:.2f}, this part {mine:.2f}: projected {proj:.2f} USD (cap {cap:.0f}); estimated balance {bal:.2f} USD, '
        f'still needed by the started parts of follow-ups 29 to 33 {need_all:.2f}, this part at worst {mine_w:.2f}: '
        f'{left:.2f} left (floor {FLOOR:.0f})')
  for m in (marker(label), balance_marker()):
    if m.is_file():
      reasons.append(f'the stop marker {m} exists (Lorenzo decides)')
  if proj > cap:
    reasons.append(f'projected spend {proj:.2f} > {cap:.0f} USD')
  if left < FLOOR:
    reasons.append(f'estimated balance after this part {left:.2f} < {FLOOR:.0f} USD (floor)')
    if not balance_marker().is_file():
      balance_marker().parent.mkdir(parents=True, exist_ok=True)
      balance_marker().write_text(f'{t:%Y-%m-%dT%H:%M:%SZ}\t{plan}\testimated balance after this part {left:.2f} < '
                                  f'{FLOOR:.0f} USD\n')
  if t >= _day_after(LAUNCH_BY):
    reasons.append(f'launch after {LAUNCH_BY} (row item h)')
  end = t + dt.timedelta(hours=float(me['worst_vm_h']))
  print(f'this part at worst ends {end:%Y-%m-%d %H:%M} UTC (every run finished by {DEADLINE})')
  if end > deadline():
    reasons.append(f'this part cannot finish by {DEADLINE} at its worst case (row item h)')
  print('GO' if not reasons else 'NO GO: ' + '; '.join(reasons))
  return 0 if not reasons else 1


def costs():
  print('| FU | label | parts | processes | expected | worst, no preemption | every part lost once | cap |')
  print('|---|---|---|---|---|---|---|---|')
  tot = [0, 0, 0.0, 0.0, 0.0, 0.0]
  for label, (fuN, cap, _, _, rel) in LABELS.items():
    if not (REPO / rel).is_file():
      print(f'| {fuN} | {label} | (plans not generated) | | | | | {cap:.0f} |')
      continue
    ps = list(parts(label).values())
    pr = sum(int(p['processes']) for p in ps) if 'processes' in ps[0] else len(ps)
    e, w = sum(expected(p) for p in ps), sum(worst(p) for p in ps)
    lost = sum(float(p.get('worst_preempted_usd_planned') or 2 * worst(p)) for p in ps)
    print(f'| {fuN} | {label} | {len(ps)} | {pr} | {e:.2f} | {w:.2f} | {lost:.2f} | {cap:.0f} |')
    tot = [tot[0] + len(ps), tot[1] + pr, tot[2] + e, tot[3] + w, tot[4] + lost, tot[5] + cap]
  print(f'| all | | {tot[0]} | {tot[1]} | {tot[2]:.2f} | {tot[3]:.2f} | {tot[4]:.2f} | {tot[5]:.0f} |')
  print(f'\nFloor {FLOOR:.0f} USD, smoke allowance {SMOKE_ALLOWANCE:.0f} USD, launch by {LAUNCH_BY}, every run '
        f'finished by {DEADLINE}. The caps are per follow-up; their sum is not a rule.')
  return 0


def main(argv):
  if len(argv) < 2:
    print(__doc__.split('\n\n')[1].strip())
    return 2
  cmd = argv[1]
  if cmd == 'check' and len(argv) in (4, 5):
    if argv[2] not in LABELS:
      print(f'usage: label is one of {", ".join(LABELS)}')
      return 2
    return check(argv[2], argv[3], float(argv[4]) if len(argv) == 5 else None)
  if cmd == 'guard' and len(argv) == 3:
    return guard(argv[2])
  if cmd == 'balance' and len(argv) == 2:
    t = fb.now()
    ps = parts()
    bal, reading = estimated_balance(ps and sessions(ps, t) or [])
    if bal is None:
      print(f'{balance_file()} is absent: no estimate')
      return 1
    print(f'{bal:.2f} USD estimated now ({reading[0]:.2f} read at {reading[1]:%Y-%m-%dT%H:%M:%SZ}, less '
          f'{SMOKE_ALLOWANCE:.2f} for the smoke tests and the spend since)')
    return 0
  if cmd == 'spent' and len(argv) in (2, 3):
    t = fb.now()
    ps = parts()
    ss = sessions(ps, t)
    for label in ([argv[2]] if len(argv) == 3 else list(LABELS)):
      if label not in LABELS:
        print(f'usage: label is one of {", ".join(LABELS)}')
        return 2
      print(f'{label}: {sum(s["spent"] for s in ss if s["label"] == label):.2f} USD')
    return 0
  if cmd == 'costs' and len(argv) == 2:
    return costs()
  print(__doc__.split('\n\n')[1].strip())
  return 2


if __name__ == '__main__':
  sys.exit(main(sys.argv))
