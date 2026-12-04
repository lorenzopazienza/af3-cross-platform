"""Plan parts of follow-up 28, the Python patch release on the GPUs (label pyv; notes/analysis_plan.md section 10, row
"Follow-up experiment 28"). Each part is the part of follow-up 22 it repeats (harness/plans/tdt/), with the same
targets, seeds, configuration, deadline and run timeout, and one key more, python_install (harness/run_plan.py): the uv
release of the reference arm's 3.12.15 sessions, CPython 3.12.15, and the upload time of the build requirements of
GTd r1's sessions. Only the label, the description, the header comments and that key differ.

    python3 harness/plans/make_fu28_plans.py [--check]

Arms (item b of the row; "part" is the part of the row, A on the L4 first, B on the A100 once the L4 wrapper ended):
  GTp   l4_triton_det on L4      the 60 targets, seeds 1 to 5   the 12 parts of GTd r1 (tdt_gtd_01 to _12)    part A
        python_install: uv 0.13.0 (GT r1 of the main study, 2026-10-13: CPython 3.12.15, build 20261009)
  ATp   a100_triton_det on A100  the 60 targets, seeds 1 to 5   the 4 parts of ATd r1 (tdt_atd_01 to _04)     part B
        python_install: uv 0.13.1 (AT r1 of follow-up 3, 2026-10-17 and -18: CPython 3.12.15, build 20261013)
  Both: exclude_newer 2026-12-03T17:00:00Z (the build requirements of GTd r1's sessions of 2026-12-03, the newest on
  PyPI before that time and up to 2026-12-04).
Smoke test (label smoke, engineering check only): harness/plans/pyv_smoke/pyv_smoke_gtp.yaml, the smoke plan of
follow-up 22 (harness/plans/tdt_smoke/tdt_smoke_gtd.yaml) with GTp's python_install.
Cost: the rows of harness/plans/tdt_parts.csv of the repeated parts (GT and AT medians times the factors of follow-up
22), unchanged. Writes harness/plans/pyv/*.yaml, harness/plans/pyv_smoke/pyv_smoke_gtp.yaml,
harness/plans/pyv_parts.csv, harness/plans/pyv_table.md and, outside git, the parts files results/parts_pyv_l4.txt
(the L4 zones in the order of follow-up 22's launch, row of 2026-12-03: us-central1, us-east1, us-west1 and us-west4
first, us-east4 last) and results/parts_pyv_a100.txt. --check writes nothing and exits 1 if a tracked file differs.
"""
import argparse
import csv
import io
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PLANS = REPO / 'harness' / 'plans'
sys.path.insert(0, str(PLANS))
import make_prep_plans as mp  # noqa: E402

LABEL = 'pyv'
FU = 28
SPEC = 'notes/analysis_plan.md section 10, row "Follow-up experiment 28" (label pyv)'
DATES = ('2026-12-10', '2026-12-11')
EXCLUDE_NEWER = '2026-12-03T17:00:00Z'
# arm: (source arm of follow-up 22, platform, part of the row, uv, python, what, why)
ARMS = {
    'GTp': ('GTd', 'l4', 'A', '0.13.0', '3.12.15', 'GTd r1 of follow-up 22 with CPython 3.12.15 on the L4',
            'uv 0.13.0 installed CPython 3.12.15 (build 20261009) in the 7 GT r1 sessions of the main study'),
    'ATp': ('ATd', 'a100', 'B', '0.13.1', '3.12.15', 'ATd r1 of follow-up 22 with CPython 3.12.15 on the A100',
            'uv 0.13.1 installed CPython 3.12.15 (build 20261013) in the 3 AT r1 sessions of follow-up 3'),
}
WRAPPERS = {'l4': ('l4', ('GTp',)), 'a100': ('a100', ('ATp',))}
# The L4 zones of follow-up 22's launch (row of 2026-12-03, results/parts_tdt_l4_us.txt): the launcher's zones with
# us-central1, us-east1, us-west1 and us-west4 first and us-east4-a and -c last.
L4_ZONES_US = ('us-central1-a,us-central1-b,us-central1-c,us-east1-b,us-east1-c,us-east1-d,us-west1-a,us-west1-b,'
               'us-west1-c,us-west4-a,us-west4-c,europe-west4-a,europe-west4-b,europe-west4-c,europe-west1-b,'
               'europe-west1-c,europe-west3-a,europe-west3-b,europe-west2-a,europe-west2-b,europe-west6-b,'
               'europe-west6-c,us-east4-a,us-east4-c')
EXTRA = {'l4': f' ZONES={L4_ZONES_US}'}


def python_install(uv, py):
  return f'python_install:\n  uv: {uv}\n  python: {py}\n  exclude_newer: {EXCLUDE_NEWER}\n'


def body(text):
  """The plan text from its first key on (the header comments dropped)."""
  lines = text.splitlines(keepends=True)
  first = next(i for i, l in enumerate(lines) if l.strip() and not l.startswith('#'))
  return ''.join(lines[first:])


def rewrite(src_text, header, description, label, pin):
  """The source plan with a new header, description and label, the dates of this follow-up and the pin after the
  eigen_source line. Every other line is kept as it is."""
  out = []
  for line in body(src_text).splitlines(keepends=True):
    if line.startswith('description:'):
      line = f'description: {description}\n'
    elif line.startswith('label:'):
      line = f'label: {label}\n'
    elif line.startswith('launch_by:'):
      line = f'launch_by: {DATES[0]}\n'
    elif line.startswith('finish_by:'):
      line = f'finish_by: {DATES[1]}\n'
    out.append(line)
    if line.startswith('eigen_source:'):
      out.append(pin)
  text = header + '\n' + ''.join(out)
  if len(re.findall(r'^python_install:', text, re.M)) != 1:
    raise SystemExit(f'{description}: the source plan has no eigen_source line to put python_install after')
  return text


def build():
  src_parts = {p['part']: p for p in csv.DictReader(open(PLANS / 'tdt_parts.csv'))}
  files, parts = {}, []
  for arm, (src_arm, platform, row_part, uv, py, what, why) in ARMS.items():
    src = sorted(p for p in src_parts if src_parts[p]['arm'] == src_arm)
    if not src:
      raise SystemExit(f'{arm}: no part of {src_arm} in harness/plans/tdt_parts.csv')
    for i, name in enumerate(src, 1):
      new = f'{LABEL}_{arm.lower()}_{i:02d}'
      if not re.fullmatch(rf'tdt_{src_arm.lower()}_{i:02d}', name):
        raise SystemExit(f'{arm}: unexpected source part {name}')
      header = (f'# Follow-up {FU} ({SPEC}), part {row_part}, arm {arm}, part {i} of {len(src)}: {what}.\n'
                f'# Generated by harness/plans/make_fu28_plans.py from harness/plans/tdt/{name}.yaml (follow-up 22, '
                f'arm {src_arm}), unchanged but for the label, the description, these comments, the dates and\n'
                f'# python_install: {why}; build requirements uploaded before {EXCLUDE_NEWER}, as in the GTd r1 '
                f'sessions of 2026-12-03.\n')
      files[f'harness/plans/{LABEL}/{new}.yaml'] = rewrite(
          (PLANS / 'tdt' / f'{name}.yaml').read_text(), header,
          f'follow-up {LABEL}, {arm} part {i} of {len(src)} ({what})', LABEL, python_install(uv, py))
      row = dict(src_parts[name])
      row.update({'part': new, 'arm': arm, 'row_part': row_part, 'label': LABEL, 'what': what, 'source_part': name,
                  'uv': uv, 'python': py, 'exclude_newer': EXCLUDE_NEWER})
      parts.append(row)
  smoke_src = (PLANS / 'tdt_smoke' / 'tdt_smoke_gtd.yaml').read_text()
  smoke_header = (f'# Follow-up {FU} L4 smoke test of GTp\'s Python install (label smoke): engineering check only, never '
                  'a finding, never in a contrast.\n'
                  '# The smoke plan of follow-up 22 (harness/plans/tdt_smoke/tdt_smoke_gtd.yaml: l4_triton_det, one '
                  'L4 on demand, official weights, 7U3J, seed 1) with GTp\'s\n'
                  f'# python_install ({ARMS["GTp"][6]}). The test shows that the VM installs uv 0.13.0 and CPython '
                  '3.12.15, records them in python_install.json and runs\n'
                  '# AlphaFold 3. If the setup or the process does not exit 0, no part of follow-up 28 is launched '
                  'and the cause is recorded in a row.\n')
  files[f'harness/plans/{LABEL}_smoke/{LABEL}_smoke_gtp.yaml'] = rewrite(
      smoke_src, smoke_header, f'follow-up 28 L4 smoke test, GTp\'s Python install (engineering check only)',
      'smoke', python_install(ARMS['GTp'][3], ARMS['GTp'][4])).replace(f'launch_by: {DATES[0]}\n', '').replace(
          f'finish_by: {DATES[1]}\n', '')
  buf = io.StringIO()
  w = csv.DictWriter(buf, fieldnames=list(parts[0]), lineterminator='\n')
  w.writeheader()
  w.writerows(parts)
  files[f'harness/plans/{LABEL}_parts.csv'] = buf.getvalue()
  for wname, (platform, arms) in WRAPPERS.items():
    ps = sorted([p for p in parts if p['arm'] in arms], key=lambda p: (-float(p['worst_vm_h']), p['part']))
    note = ' (zones: the order of follow-up 22\'s launch, us-central1, us-east1, us-west1, us-west4 first, us-east4 ' \
           'last)' if platform == 'l4' else ''
    head = (f'# follow-up {FU} (label {LABEL}), generated by harness/plans/make_fu28_plans.py: arm '
            f'{", ".join(arms)} on {platform}, standard{note}\n')
    files[f'results/parts_{LABEL}_{wname}.txt'] = head + ''.join(
        f'{platform} harness/plans/{LABEL}/{p["part"]}.yaml{EXTRA.get(platform, "")} PROVISIONING=standard\n'
        for p in ps)
  files[f'harness/plans/{LABEL}_table.md'] = table(parts)
  return files, parts


def table(parts):
  s = lambda ps, k: sum(float(p[k]) for p in ps)  # noqa: E731
  L = [f'# Follow-up {FU}: parts and cost (generated by harness/plans/make_fu28_plans.py)', '',
       f'Label {LABEL}; {SPEC}. Every part repeats a part of follow-up 22 (harness/plans/tdt/) with CPython 3.12.15 '
       '(plan key python_install), and its sizing and cost are that part\'s rows of harness/plans/tdt_parts.csv: the '
       'medians per bucket of GT (main study) and AT (follow-up 3) times 1.1 and 1.4 (GTp) or 1.15 and 1.4 (ATp), '
       'plus their per-part overheads. Provisioning: on demand. Dates of every plan: launch by '
       f'{DATES[0]}, finish by {DATES[1]}. Build requirements uploaded before {EXCLUDE_NEWER}.', '',
       '| arm | part of the row | platform | parts | processes | uv | CPython | VM h expected | VM h worst | '
       'USD expected | USD worst | USD worst with preemption | USD lifetime bound |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
  for arm in ARMS:
    ps = [p for p in parts if p['arm'] == arm]
    L.append(f'| {arm} | {ps[0]["row_part"]} | {ps[0]["platform"]} | {len(ps)} | {int(s(ps, "processes"))} | '
             f'{ps[0]["uv"]} | {ps[0]["python"]} | {s(ps, "expected_vm_h"):.2f} | {s(ps, "worst_vm_h"):.2f} | '
             f'{s(ps, "expected_usd_planned"):.2f} | {s(ps, "worst_usd_planned"):.2f} | '
             f'{s(ps, "worst_preempted_usd_planned"):.2f} | {s(ps, "lifetime_usd_planned"):.2f} |')
  L.append(f'| all | | | {len(parts)} | {int(s(parts, "processes"))} | | | {s(parts, "expected_vm_h"):.2f} | '
           f'{s(parts, "worst_vm_h"):.2f} | {s(parts, "expected_usd_planned"):.2f} | '
           f'{s(parts, "worst_usd_planned"):.2f} | {s(parts, "worst_preempted_usd_planned"):.2f} | '
           f'{s(parts, "lifetime_usd_planned"):.2f} |')
  slots = {'l4': 12, 'a100': 4}
  dur = []
  for wname, (platform, arms) in WRAPPERS.items():
    ps = [dict(p, expected_vm_h=float(p['expected_vm_h']), worst_vm_h=float(p['worst_vm_h'])) for p in parts]
    dur.append(f'{wname} ({", ".join(arms)}) {mp.wrapper_hours(ps, slots, arms, "expected_vm_h"):.1f} h expected, '
               f'{mp.wrapper_hours(ps, slots, arms, "worst_vm_h"):.1f} h worst')
  L += ['', 'Duration of each wrapper from its first VM, without capacity waits (one VM per part; slots l4 12, a100 '
        '4): ' + '; '.join(dur) + '.', '',
        'Source parts: ' + ', '.join(f'{p["part"]} = {p["source_part"]}' for p in parts) + '.']
  return '\n'.join(L) + '\n'


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--check', action='store_true')
  args = ap.parse_args()
  files, _ = build()
  if args.check:
    absent = [p for p in files if p.startswith('results/') and not (REPO / p).is_file()]
    bad = [p for p, t in files.items() if p not in absent and (not (REPO / p).is_file() or (REPO / p).read_text() != t)]
    stale = sorted(str(p.relative_to(REPO)) for d in (LABEL, f'{LABEL}_smoke') for p in (PLANS / d).glob('*.yaml')
                   if str(p.relative_to(REPO)) not in files)
    print('up to date' if not bad and not stale else 'DIFFERS: ' + ', '.join(bad + stale))
    return 1 if bad or stale else 0
  for d in (LABEL, f'{LABEL}_smoke'):
    for old in (PLANS / d).glob('*.yaml'):
      old.unlink()
  for p, t in files.items():
    (REPO / p).parent.mkdir(parents=True, exist_ok=True)
    (REPO / p).write_text(t)
  print(files[f'harness/plans/{LABEL}_table.md'])
  return 0


if __name__ == '__main__':
  sys.exit(main())
