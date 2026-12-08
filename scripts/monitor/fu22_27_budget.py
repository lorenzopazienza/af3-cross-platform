"""Budget rules of follow-ups 22 to 27 (labels tdt, feh, trf, rch, rcc, rco; notes/analysis_plan.md section 10, items f
and g of each specification row), read-only. Sibling of scripts/monitor/prep_budget.py (follow-ups 17 to 21): the same
spend of a session, worst case with a fallback allowance and caps, with three changes. (1) The balance is estimated
from the session records: the Google TPU Builders balance read by Lorenzo on 2026-12-03 before any run of these
follow-ups, BAL0 = 352.83 USD (list prices; the Free Trial credit does not cover TPUs or GPUs and is not counted), less
the spend of every session of the six follow-ups and an allowance for the two smoke tests; a balance read from the
console before a wrapper replaces the estimate when it is lower. A further credit counts only once Lorenzo records it
in results/fu22_27_new_credit.txt (one line: amount in USD and the date read), with a section 10 row. (2) The stop rule
before each part also keeps that estimated balance at or above the floor: NO GO when the estimated balance, less what
every running or started part of the six follow-ups still needs, less this part's worst case, falls below 25 USD; the
reason is written to results/fu22_27_balance_stop.txt, which refuses every later part of the six follow-ups until
Lorenzo decides in a row. (3) Parts planned on demand (the L4 and the A100 of these follow-ups, the v5e) carry a small
loss allowance instead of the Spot fallback; the CPU, like the H100 before it, is relaunched on Spot again.
Follow-up 28 (label pyv; scripts/monitor/fu28_budget.py) runs on the same credit: the estimated balance also subtracts
the spend of its sessions (its specification row, item g).

    python3 scripts/monitor/fu22_27_budget.py check LABEL WRAPPER [BALANCE_USD]   # before each wrapper
    python3 scripts/monitor/fu22_27_budget.py guard PLAN                          # before each part (guarded launcher)
    python3 scripts/monitor/fu22_27_budget.py balance                             # estimated balance now
    python3 scripts/monitor/fu22_27_budget.py spent LABEL|all                     # spend so far (USD)
    python3 scripts/monitor/fu22_27_budget.py costs LABEL|all                     # expected, realistic, worst, cap

check: GO if (1) for a wrapper of part B (follow-up 22's A100 arms), every part A part of the same follow-up has a
complete session, no session of the follow-up is running, and the new credit is recorded; (2) the balance (the
estimate, or the console reading when lower), minus what every other running wrapper of the six follow-ups may still
spend (its worst case with fallback less its spend), minus this wrapper's worst case with fallback, stays at or above
25 USD; (3) the follow-up's spend so far, plus what its other running wrappers may still spend, plus this wrapper's
worst case with fallback, stays within the follow-up's cap; (4) no stop marker of the follow-up and no balance marker
exists; (5) launch on or before the follow-up's launch_by, expected end on or before its finish_by (for part B of
follow-up 22, the dates of the deviation row of part B, DATES_B).
guard: NO GO if a marker exists; if the follow-up's projected spend (spend so far, plus what its other parts still
need, plus this part's expected cost) exceeds its cap; if the estimated balance, less what every part of the six
follow-ups still needs, less this part's worst case, falls below the floor (rule 2 above, which writes the balance
marker); after launch_by; or for a part of part B while part A is open or the new credit is not recorded.
What a part still needs, and the spend of a session: as scripts/monitor/prep_budget.py. NOW=YYYY-MM-DDTHH:MM:SSZ
replaces the clock, RESULTS_AF3 the results folder, FU22_27_MARKER, FU22_27_BALANCE_MARKER and FU22_27_CREDIT the
marker and credit files (tests). Prints GO or NO GO with the reasons; exit 0 for GO, 1 for NO GO, 2 for a usage error.
Standard library only; reads only local files, writes only the balance marker.
"""
import csv
import datetime as dt
import heapq
import math
import os
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'monitor'))
import fu14_budget as fb  # noqa: E402

BAL0 = 352.83                 # TPU Builders balance read by Lorenzo on 2026-12-03, before any run of follow-ups 22-27
BAL0_READ = '2026-12-03'
FLOOR = 25.0
SMOKE_ALLOWANCE = 2.0         # the two L4 smoke tests (follow-ups 22 and 24), on demand, 60 min deadline each
# Share of parts assumed to lose their VM once and to be rerun at the fallback's price, by (platform, provisioning):
# at worst (budget rules and caps) and realistic (COSTI_E_CALENDARIO.md). Spot and Flex-start as in follow-ups 17 to 21
# (L4 0.75, A100 0.5, H100 0.25, v6e 1.0); the CPU 0.25 (5 of 54 follow-up 4 parts lost their Spot VM); a part planned
# on demand 0.1 (a setup failure or a lost VM, relaunched unchanged; follow-up 20 lost none of 24).
LOSS_WORST = {'spot': {'l4': 0.75, 'a100': 0.5, 'h100': 0.25, 'cpu': 0.25, 'v5e': 0.5},
              'flex_start': {'v6e': 1.0}, 'standard': {'l4': 0.1, 'a100': 0.1, 'v5e': 0.1, 'v6e': 0.1, 'cpu': 0.1}}
LOSS_REAL = {'spot': {'l4': 0.5, 'a100': 0.25, 'h100': 0.1, 'cpu': 0.1, 'v5e': 0.25},
             'flex_start': {'v6e': 0.5}, 'standard': {'l4': 0.0, 'a100': 0.0, 'v5e': 0.0, 'v6e': 0.0, 'cpu': 0.0}}
OD_FALLBACK = ('l4', 'a100', 'v6e', 'v5e')     # the CPU and the H100 are relaunched on Spot again
# label: follow-up, cap (USD: ceil5(1.15 x the worst case with fallback of all its parts)), arms of part A and part B,
# wrappers (name: arms), slots per platform (the MAX_<PLATFORM> of the launch plan), dates (launch_by, finish_by)
LABELS = {
    'tdt': {'fu': 22, 'cap': 290.0, 'A': ('GTd', 'GTd_r2'), 'B': ('ATd', 'ATd_r2'),
            'wrappers': {'l4': ('GTd', 'GTd_r2'), 'a100': ('ATd', 'ATd_r2')}, 'slots': {'l4': 24, 'a100': 8}},
    'feh': {'fu': 23, 'cap': 10.0, 'A': ('F_spr',), 'B': (), 'wrappers': {'cpu': ('F_spr',)}, 'slots': {'cpu': 1}},
    'trf': {'fu': 24, 'cap': 85.0, 'A': ('GTf', 'GTf_r2'), 'B': (), 'wrappers': {'l4': ('GTf', 'GTf_r2')},
            'slots': {'l4': 24}},
    'rch': {'fu': 25, 'cap': 125.0, 'A': ('V6h_r2', 'Gh_r2'), 'B': (),
            'wrappers': {'v6e': ('V6h_r2',), 'l4': ('Gh_r2',)}, 'slots': {'v6e': 4, 'l4': 24}},
    'rcc': {'fu': 26, 'cap': 105.0, 'A': ('C_r2',), 'B': (), 'wrappers': {'cpu': ('C_r2',)}, 'slots': {'cpu': 16}},
    'rco': {'fu': 27, 'cap': 95.0, 'A': ('V5o_r2', 'V6o_r2'), 'B': (),
            'wrappers': {'v5e': ('V5o_r2',), 'v6e': ('V6o_r2',)}, 'slots': {'v5e': 4, 'v6e': 4}},
}
DATES = {label: ('2026-12-10', '2026-12-11') for label in LABELS}
# Part B of follow-up 22 (ATd, ATd r2): the dates of the deviation row of part B, fixed before any run of part B.
DATES_B = {'tdt': ('2026-12-16', '2026-12-17')}
ORDER = ('tdt', 'feh', 'trf', 'rch', 'rcc', 'rco')        # the launch order decided by Lorenzo
SESSION = re.compile(r'^\d{8}T\d{6}Z_(v6e|v5e|l4|a100|h100|cpu)_((tdt|feh|trf|rch|rcc|rco)_[a-z0-9_]+_\d\d)$')


def _day_after(d):
  return dt.datetime.strptime(d, '%Y-%m-%d') + dt.timedelta(days=1)


def dates_of(label, part_b):
  """(launch_by, finish_by) of a label's parts: those of part B where DATES_B has them, else DATES."""
  return DATES_B[label] if part_b and label in DATES_B else DATES[label]


def marker(label):
  return pathlib.Path(os.environ.get('FU22_27_MARKER') or REPO / 'results' / f'{label}_cap_stop.txt')


def balance_marker():
  return pathlib.Path(os.environ.get('FU22_27_BALANCE_MARKER') or REPO / 'results' / 'fu22_27_balance_stop.txt')


def new_credit():
  """The further credit recorded by Lorenzo (results/fu22_27_new_credit.txt: 'AMOUNT_USD YYYY-MM-DD'), else 0."""
  f = pathlib.Path(os.environ.get('FU22_27_CREDIT') or REPO / 'results' / 'fu22_27_new_credit.txt')
  if not f.is_file():
    return 0.0
  m = re.match(r'\s*([0-9]+(?:\.[0-9]+)?)\s+(\d{4}-\d{2}-\d{2})\s*$', f.read_text().splitlines()[0] if f.read_text()
               else '')
  if not m:
    raise SystemExit(f'{f}: the first line must be "AMOUNT_USD YYYY-MM-DD"')
  return float(m.group(1))


def parts(label):
  return {p['part']: p for p in csv.DictReader(open(REPO / 'harness' / 'plans' / f'{label}_parts.csv'))}


def all_parts():
  out = {}
  for label in LABELS:
    if (REPO / 'harness' / 'plans' / f'{label}_parts.csv').is_file():
      out.update(parts(label))
  return out


def sessions(ps, t):
  """[{name, part, spent, running, ok}] of every session of a part in ps, as prep_budget.sessions."""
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
                'ok': code == '0'})
  return out


def loss(p, table):
  return table[p['provisioning']][p['platform']]


def fallback_col(p, kind):
  """The part's cost at the fallback's price: on demand where OD_FALLBACK, else its planned provisioning."""
  return float(p[f'{kind}_usd_on_demand' if p['platform'] in OD_FALLBACK else f'{kind}_usd_planned'])


def worst_fb(p):
  return float(p['worst_usd_planned']) + loss(p, LOSS_WORST) * fallback_col(p, 'worst')


def realistic_fb(p):
  r = loss(p, LOSS_REAL)
  return float(p['expected_usd_planned']) * (1 - 0.5 * r) + r * fallback_col(p, 'expected')


def cap_of(rows):
  return 5.0 * math.ceil(round(1.15 * sum(worst_fb(p) for p in rows), 6) / 5)


def complete(part, ss):
  return any(s['ok'] for s in ss if s['part'] == part)


def wrapper_of(p):
  return next(w for w, arms in LABELS[p['label']]['wrappers'].items() if p['arm'] in arms)


def still_needed(p, ss, started_wrappers):
  """0 if a session of the part ended with exit 0; for a running session, its expected cost less its spend; for a
  part not started (or whose sessions failed), its expected cost if its wrapper has started, else 0. The guard leaves
  out the not-running parts of its own wrapper's platform in its own follow-up: it decides each of them as it comes."""
  mine = [s for s in ss if s['part'] == p['part']]
  if any(s['ok'] for s in mine):
    return 0.0
  run = [s for s in mine if s['running']]
  if run:
    return max(0.0, float(p['expected_usd_planned']) - sum(s['spent'] for s in run))
  if (p['label'], wrapper_of(p)) not in started_wrappers:
    return 0.0
  return float(p['expected_usd_planned'])


def hours(rows, slots):
  out = 0.0
  for pl in {p['platform'] for p in rows}:
    hs = sorted((float(p['expected_vm_h']) for p in rows if p['platform'] == pl), reverse=True)
    sl = [0.0] * slots[pl]
    for h in hs:
      heapq.heapreplace(sl, sl[0] + h)
    out = max(out, max(sl))
  return out


def running_wrappers(aps, ss):
  out = {}
  for s in ss:
    if s['running']:
      p = aps[s['part']]
      out[(p['label'], wrapper_of(p))] = None
  for key in out:
    label, w = key
    rows = [p for p in aps.values() if p['label'] == label and p['arm'] in LABELS[label]['wrappers'][w]]
    spent = sum(s['spent'] for s in ss if s['part'] in {p['part'] for p in rows})
    out[key] = max(0.0, sum(worst_fb(p) for p in rows) - spent)
  return out


def fu28_spend():
  """The spend of every session of follow-up 28 (label pyv), which runs on the same credit (its specification row,
  item g): this rule subtracts it from its estimated balance. 0 without follow-up 28's parts file."""
  if not (REPO / 'harness' / 'plans' / 'pyv_parts.csv').is_file():
    return 0.0
  import fu28_budget  # noqa: E402 (imported here: fu28_budget imports this module)
  return sum(s['spent'] for s in fu28_budget.sessions(fu28_budget.parts(), fb.now(), fu28_budget.SESSION))


def estimated_balance(ss):
  return BAL0 + new_credit() - SMOKE_ALLOWANCE - sum(s['spent'] for s in ss) - fu28_spend()


def check(label, wrapper, bal_read=None):
  cfg = LABELS[label]
  aps, t = all_parts(), fb.now()
  ss = sessions(aps, t)
  rows = [p for p in aps.values() if p['label'] == label and p['arm'] in cfg['wrappers'][wrapper]]
  worst = sum(worst_fb(p) for p in rows)
  est = sum(float(p['expected_usd_planned']) for p in rows)
  spent = sum(s['spent'] for s in ss if aps[s['part']]['label'] == label)
  bal_est = estimated_balance(ss)
  bal = bal_est if bal_read is None else min(bal_est, bal_read)
  reasons = []
  print(f'follow-up {cfg["fu"]} ({label}), wrapper {wrapper} ({", ".join(cfg["wrappers"][wrapper])}; {len(rows)} parts, '
        f'{rows[0]["provisioning"]}): expected {est:.2f} USD, worst case with fallback {worst:.2f}; estimated TPU '
        f'Builders balance {bal_est:.2f} USD ({BAL0:.2f} read on {BAL0_READ}, plus a recorded new credit of '
        f'{new_credit():.2f}, less {SMOKE_ALLOWANCE:.2f} for the smoke tests and the spend of follow-ups 22 to 28)'
        + ('' if bal_read is None else f'; console reading {bal_read:.2f}') + f'; balance used {bal:.2f}; follow-up '
        f'{cfg["fu"]} spend so far {spent:.2f}')
  if any(p['arm'] in cfg['B'] for p in rows):
    a = [p for p in aps.values() if p['label'] == label and p['arm'] in cfg['A']]
    missing = sorted(p['part'] for p in a if not complete(p['part'], ss))
    running = sorted(s['name'] for s in ss if s['running'] and aps[s['part']]['label'] == label)
    print(f'part A: {len(a) - len(missing)} of {len(a)} parts complete; follow-up {cfg["fu"]} sessions running: '
          f'{len(running)}')
    if missing:
      reasons.append(f'part A has not ended ({len(missing)} part(s) without a complete session)')
    if running:
      reasons.append(f'{len(running)} follow-up {cfg["fu"]} session(s) still running')
    if new_credit() <= 0:
      reasons.append('part B runs only with the new credit, and none is recorded (results/fu22_27_new_credit.txt)')
  others = {k: v for k, v in running_wrappers(aps, ss).items() if k != (label, wrapper)}
  for (ol, ow), need in sorted(others.items()):
    print(f'running wrapper {ol} {ow}: may still spend up to {need:.2f} USD (its worst case with fallback less its '
          f'spend), subtracted')
  left = bal - sum(others.values()) - worst
  proj = spent + sum(v for (ol, _), v in others.items() if ol == label) + worst
  print(f'balance minus what is still to come {left:.2f} USD (floor {FLOOR:.0f}); follow-up {cfg["fu"]} spend '
        f'projected with this wrapper\'s worst case with fallback {proj:.2f} USD (cap {cfg["cap"]:.0f})')
  if left < FLOOR:
    reasons.append(f'balance minus what is still to come {left:.2f} < {FLOOR:.0f} USD')
  if proj > cfg['cap']:
    reasons.append(f'projected spend {proj:.2f} > {cfg["cap"]:.0f} USD')
  if marker(label).is_file():
    reasons.append(f'the cap stop marker {marker(label).name} exists (Lorenzo decides)')
  if balance_marker().is_file():
    reasons.append(f'the balance stop marker {balance_marker().name} exists (Lorenzo decides)')
  dates = dates_of(label, any(p['arm'] in cfg['B'] for p in rows))
  launch_by, finish_by = (_day_after(d) for d in dates)
  h = hours(rows, cfg['slots'])
  end = t + dt.timedelta(hours=h)
  print(f'expected duration {h:.1f} h: from {t:%Y-%m-%d %H:%M} UTC to about {end:%Y-%m-%d %H:%M} UTC '
        f'(launch by {dates[0]}, finish by {dates[1]} 24:00 UTC)')
  if t >= launch_by:
    reasons.append(f'launch after {dates[0]} (row item h)')
  if end > finish_by:
    reasons.append(f'its runs cannot finish by {dates[1]} (row item h)')
  print('GO' if not reasons else 'NO GO: ' + '; '.join(reasons))
  return 0 if not reasons else 1


def guard(plan):
  path = pathlib.Path(plan)
  label, name = path.parent.name, path.stem.lower()
  if label not in LABELS or name not in parts(label):
    print(f'guard: {plan} is not a part of follow-ups 22 to 27; NO GO')
    return 1
  cfg = LABELS[label]
  aps, t = all_parts(), fb.now()
  me = aps[name]
  ss = sessions(aps, t)
  started = {(aps[s['part']]['label'], wrapper_of(aps[s['part']])) for s in ss}
  started.add((label, wrapper_of(me)))
  ss_l = [s for s in ss if aps[s['part']]['label'] == label]
  spent = sum(s['spent'] for s in ss_l)
  running = {s['part'] for s in ss if s['running']}

  def counted(p):
    return p['part'] != name and (p['platform'] != me['platform'] or p['label'] != label or p['part'] in running)
  need_l = sum(still_needed(p, ss_l, started) for p in aps.values() if p['label'] == label and counted(p))
  need_all = sum(still_needed(p, ss, started) for p in aps.values() if counted(p))
  prov = os.environ.get('PROVISIONING') or ('spot' if os.environ.get('SPOT', '1') == '1' else 'standard')
  if os.environ.get('V6E_PROVISIONING') and me['platform'] == 'v6e':
    prov = os.environ['V6E_PROVISIONING']
  planned = prov == me['provisioning']
  mine = float(me['expected_usd_planned'] if planned else me['expected_usd_on_demand'])
  mine_w = float(me['worst_usd_planned'] if planned else me['worst_usd_on_demand'])
  proj = spent + need_l + mine
  bal = estimated_balance(ss)
  left = bal - need_all - mine_w
  print(f'guard {name} ({prov}): follow-up {cfg["fu"]} spend so far {spent:.2f} USD, still needed by its other parts '
        f'{need_l:.2f}, this part {mine:.2f}: projected {proj:.2f} USD (cap {cfg["cap"]:.0f}); estimated balance '
        f'{bal:.2f} USD, still needed by the started parts of follow-ups 22 to 27 {need_all:.2f}, this part at worst '
        f'{mine_w:.2f}: {left:.2f} left (floor {FLOOR:.0f})')
  reasons = []
  if marker(label).is_file():
    reasons.append(f'the cap stop marker {marker(label)} exists (Lorenzo decides)')
  if balance_marker().is_file():
    reasons.append(f'the balance stop marker {balance_marker()} exists (Lorenzo decides)')
  if proj > cfg['cap']:
    reasons.append(f'projected spend {proj:.2f} > {cfg["cap"]:.0f} USD')
  if left < FLOOR:
    reasons.append(f'estimated balance after this part {left:.2f} < {FLOOR:.0f} USD (floor)')
    if not balance_marker().is_file():
      balance_marker().parent.mkdir(parents=True, exist_ok=True)
      balance_marker().write_text(f'{t:%Y-%m-%dT%H:%M:%SZ}\t{plan}\testimated balance after this part {left:.2f} < '
                                  f'{FLOOR:.0f} USD\n')
  if me['arm'] in cfg['B']:
    missing = [p['part'] for p in aps.values() if p['label'] == label and p['arm'] in cfg['A']
               and not complete(p['part'], ss_l)]
    if missing:
      reasons.append(f'part A has not ended ({len(missing)} part(s) without a complete session)')
    if new_credit() <= 0:
      reasons.append('part B runs only with the new credit, and none is recorded')
  launch_by = dates_of(label, me['arm'] in cfg['B'])[0]
  if t >= _day_after(launch_by):
    reasons.append(f'launch after {launch_by} (row item h)')
  print('GO' if not reasons else 'NO GO: ' + '; '.join(reasons))
  return 0 if not reasons else 1


def spent_of(label):
  aps = all_parts()
  ss = sessions(aps, fb.now())
  return sum(s['spent'] for s in ss if label == 'all' or aps[s['part']]['label'] == label)


def costs(which):
  print('| FU | label | part | parts | expected | realistic with fallback | worst, no preemption | worst with fallback '
        '| every part lost once | cap |')
  print('|---|---|---|---|---|---|---|---|---|---|')
  tot = {'A': [0.0] * 5, 'B': [0.0] * 5}
  for label in ORDER:
    cfg = LABELS[label]
    if which not in ('all', label):
      continue
    ps = list(parts(label).values())
    for rp in sorted({p['row_part'] for p in ps}):
      q = [p for p in ps if p['row_part'] == rp]
      v = [sum(float(p['expected_usd_planned']) for p in q), sum(realistic_fb(p) for p in q),
           sum(float(p['worst_usd_planned']) for p in q), sum(worst_fb(p) for p in q),
           sum(float(p['worst_usd_planned']) + fallback_col(p, 'worst') for p in q)]
      tot[rp] = [a + b for a, b in zip(tot[rp], v)]
      print(f'| {cfg["fu"]} | {label} | {rp} | {len(q)} | ' + ' | '.join(f'{x:.2f}' for x in v)
            + f' | {cfg["cap"]:.0f} (rule {cap_of(ps):.0f}) |')
  for rp in ('A', 'B'):
    print(f'| all, part {rp} | | | | ' + ' | '.join(f'{x:.2f}' for x in tot[rp]) + ' | |')
  return 0


def main(argv):
  if (len(argv) in (3, 4) and argv[0] == 'check' and argv[1] in LABELS and argv[2] in LABELS[argv[1]]['wrappers']
          and (len(argv) == 3 or re.fullmatch(r'[0-9]+(\.[0-9]+)?', argv[3]))):
    return check(argv[1], argv[2], float(argv[3]) if len(argv) == 4 else None)
  if len(argv) == 2 and argv[0] == 'guard':
    return guard(argv[1])
  if len(argv) == 1 and argv[0] == 'balance':
    aps = all_parts()
    print(f'{estimated_balance(sessions(aps, fb.now())):.2f}')
    return 0
  if len(argv) == 2 and argv[0] == 'spent' and (argv[1] in LABELS or argv[1] == 'all'):
    print(f'{spent_of(argv[1]):.2f}')
    return 0
  if len(argv) == 2 and argv[0] == 'costs' and (argv[1] in LABELS or argv[1] == 'all'):
    return costs(argv[1])
  print('usage: fu22_27_budget.py check tdt|feh|trf|rch|rcc|rco WRAPPER [BALANCE_USD] | guard PLAN | balance | '
        'spent LABEL|all | costs LABEL|all', file=sys.stderr)
  return 2


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
