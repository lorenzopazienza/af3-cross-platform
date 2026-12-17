"""Plan parts of follow-ups 29, 30 and 32 (notes/analysis_plan.md section 10, specification rows "Follow-up experiment
29", "30" and "32"), sized from the run records of the arms they repeat or extend. Sibling of
harness/plans/make_fu22_27_plans.py and harness/plans/make_prep_plans.py: their timings, dealing of targets, duration
model, parts-file layout and table are used as they are, and nothing in them is changed.

    python3 harness/plans/make_fu29_33_plans.py --label pyh|rcd|f32c [--check]

Labels and arms (item b of each row):
  pyh  follow-up 29, the Python patch release with xla attention on the H100 and the A100
       Hdp   h100_xla_det on H100     the 10 pilot targets, seeds 1 to 5, r1   5 parts, the target grouping of Hd
       Adp   a100_xla_det on A100     the 10 pilot targets, seeds 1 to 5, r1   5 parts, the target grouping of Ad
       Both carry the plan key python_install: uv 0.13.8 (the release the Ad and Hd sessions of 2026-11-13 installed),
       CPython 3.12.15 (that uv release lists build 20261021 for it and 20261110 for the 3.12.16 the references had),
       exclude_newer 2026-11-13T12:00:00Z (before the first reference session, which started at 12:26Z).
  rcd  follow-up 30, recompilation of the H100 float32 arm at the default matmul precision
       Hfd_r2  h100_xla_dtp_f32def on H100  the 60 targets, seeds 1 to 5, r2   8 parts, the grouping of Hfd r1
       It carries python_install: uv 0.13.9, CPython 3.12.16, exclude_newer 2026-11-24T09:00:00Z, the values of Hfd
       r1 (its job.log), so that r2 differs from r1 in the VM alone.
  f32c follow-up 32, the float32 trunk on the Xeon CPU
       Cf    cpu_xla_f32 on n2-highmem-16   the 60 targets, seeds 1 and 2, r1   120 parts, one (target, seed) each
Sizing (item g of each row): per token bucket, the median wall of the fresh processes of the named source sessions
times a factor, expected and worst, plus the median per-part overheads of those sessions (make_fu7_10_plans.timings
through timings() here). Parts: with grouping "target" the targets are dealt longest first into a fixed number of
parts, the number the source arm used, so that each part is comparable with the part of the source arm; with grouping
"target_seed" every (target, seed) is a part of its own, one prediction per VM (follow-up 32, item f). Deadline
ceil(worst job min x 1.25 + 20); run timeout 180 min, or twice the worst process time where that is longer (the CPU at
768 and 1,024 tokens). Prices (cloud/prices.csv): the highest row of the planned provisioning among the regions each
wrapper uses, the on-demand price beside it. Writes harness/plans/<label>/*.yaml, harness/plans/<label>_parts.csv,
harness/plans/<label>_table.md and, outside git, the parts files results/parts_<label>_<wrapper>.txt. --check writes
nothing and exits 1 if a tracked file differs.
"""
import argparse
import csv
import io
import math
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PLANS = REPO / 'harness' / 'plans'
sys.path.insert(0, str(PLANS))
import make_fu7_10_plans as m7  # noqa: E402
import make_prep_plans as mp  # noqa: E402

MAX_JOB_H = {**mp.MAX_JOB_H, 'cpu': 12.0}
REGIONS = {**mp.REGIONS, 'v5e': ('europe-west4',), 'cpu': ('europe-west4',)}
S5 = [1, 2, 3, 4, 5]
# source: (sessions file, pattern in the session name), the run records whose fresh processes size an arm
SOURCES = {
    'Hd': ('scripts/analysis_runs/fu14/sessions.txt', '_h100_f32_hd_'),
    'Ad': ('scripts/analysis_runs/fu14/sessions.txt', '_a100_f32_ad_'),
    'Hfd': ('scripts/analysis_runs/dtp/sessions.txt', '_h100_dtp_hfd_'),
    'C60': ('scripts/analysis_runs/cpu60/sessions.txt', '_cpu_cpu60_'),
}
# arm: (source, platform, config, targets ('all' or 'pilot'), seeds, fresh_reps, rep_start, part of the row,
#       fetch, (factor expected, factor worst), parts (None with grouping target_seed), grouping, what)
LABELS = {
    'pyh': {
        'fu': 29, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 29" (label pyh)',
        'dates': ('2026-12-19', '2026-12-19'),
        'provisioning': {'h100': 'spot', 'a100': 'spot'},
        'max': {'h100': 5, 'a100': 5},
        'python_install': {'uv': '0.13.8', 'python': '3.12.15', 'exclude_newer': '2026-11-13T12:00:00Z'},
        'arms': {
            'Hdp': ('Hd', 'h100', 'h100_xla_det', 'pilot', S5, 1, 1, 'A', 'light', (1.0, 1.25), 5, 'target',
                    'Hdp r1, Hd of follow-up 14 with CPython 3.12.15 on the H100'),
            'Adp': ('Ad', 'a100', 'a100_xla_det', 'pilot', S5, 1, 1, 'A', 'light', (1.0, 1.25), 5, 'target',
                    'Adp r1, Ad of follow-up 14 with CPython 3.12.15 on the A100'),
        },
        'wrappers': {'h100': ('h100', ('Hdp',)), 'a100': ('a100', ('Adp',))},
    },
    'rcd': {
        'fu': 30, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 30" (label rcd)',
        'dates': ('2026-12-19', '2026-12-19'),
        'provisioning': {'h100': 'spot'},
        'max': {'h100': 8},
        'python_install': {'uv': '0.13.9', 'python': '3.12.16', 'exclude_newer': '2026-11-24T09:00:00Z'},
        'arms': {
            'Hfd_r2': ('Hfd', 'h100', 'h100_xla_dtp_f32def', 'all', S5, 1, 2, 'A', 'light', (1.0, 1.25), 8, 'target',
                       'Hfd r2, recompilation of Hfd (follow-up 17) on new VMs'),
        },
        'wrappers': {'h100': ('h100', ('Hfd_r2',))},
    },
    'f32c': {
        'fu': 32, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 32" (label f32c)',
        'dates': ('2026-12-19', '2026-12-19'),
        'provisioning': {'cpu': 'spot'},
        'max': {'cpu': 90},
        'arms': {
            'Cf': ('C60', 'cpu', 'cpu_xla_f32', 'all', [1, 2], 1, 1, 'A', 'light', (1.15, 1.6), None, 'target_seed',
                   'Cf r1, the float32 trunk at the highest matmul precision on the Xeon CPU'),
        },
        'wrappers': {'cpu': ('cpu', ('Cf',))},
    },
}
EXTRA = {'l4': f' ZONES={mp.L4_ZONES}', 'h100': f' ZONES={mp.H100_ZONES}',
         'v6e': f' ZONES={mp.V6E_ZONES} REQUEST_VALID_FOR={mp.V6E_FLEX_WAIT}'}


def source_sessions(source):
  path, pat = SOURCES[source]
  return [l.split('#')[0].strip() for l in (REPO / path).read_text().splitlines()
          if l.split('#')[0].strip() and pat in l.split('#')[0]]


def timings(source, manifest):
  """{bucket: median fresh wall s} and the median overheads (min) of a source arm, from its run records."""
  orig = m7.sessions
  m7.sessions = lambda _source: source_sessions(source)
  try:
    return m7.timings(f'{source}_src', manifest)
  finally:
    m7.sessions = orig


def price(platform, prov):
  rows = [r for r in csv.DictReader(open(REPO / 'cloud' / 'prices.csv')) if r['platform'] == platform
          and r['usd_per_hour'] and r['region'] in REGIONS[platform]
          and (platform != 'cpu' or r['machine_type'] == 'n2-highmem-16')]
  return max(float(r['usd_per_hour']) for r in rows if r['provisioning'] == prov)


def run_timeout(worst_process_s):
  """180 min (every GPU and TPU plan), or twice the worst process time where that is longer, as follow-up 26."""
  return max(180, int(math.ceil(2 * worst_process_s / 60 / 10.0)) * 10)


def pin_text(cfg):
  pi = cfg.get('python_install')
  if not pi:
    return ''
  return f'\npython_install:\n  uv: {pi["uv"]}\n  python: {pi["python"]}\n  exclude_newer: {pi["exclude_newer"]}\n'


def plan_text(cfg, label, arm, i, n, ts, seeds, deadline, job_e_h, job_w_h, timeout):
  source, platform, config, _, _, reps, rep_start, part, _, (fe, fw), _, grouping, what = cfg['arms'][arm]
  seed_text = f'seed {seeds[0]}' if len(seeds) == 1 else f'seeds {seeds[0]}..{seeds[-1]}'
  pin = cfg.get('python_install')
  pin_note = (f' Python install pinned by the plan: uv {pin["uv"]}, CPython {pin["python"]}, build requirements '
              f'uploaded before {pin["exclude_newer"]}.' if pin else '')
  return (f'# Follow-up {cfg["fu"]} ({cfg["spec"]}), part {part}, arm {arm.replace("_", " ")}, part {i} of {n}: '
          f'{what}.{pin_note}\n'
          f'# Generated by harness/plans/make_fu29_33_plans.py --label {label}: {len(ts)} target(s), {seed_text}, '
          f'r{rep_start}; expected job {job_e_h:.2f} h (worst {job_w_h:.2f} h: {source} medians x {fe:g}, worst x '
          f'{fw:g}); deadline ceil(worst job min x 1.25 + 20); grouping {grouping}.\n\n'
          f'description: follow-up {label}, {arm.replace("_", " ")} part {i} of {n} ({what})\nlabel: {label}\n'
          f'weights: gcs\nlaunch_by: {cfg["dates"][0]}\nfinish_by: {cfg["dates"][1]}\n' + m7.EIGEN
          + pin_text(cfg)
          + f'\nconfigs:\n  {platform}: {config}\n\ntargets:\n  default: [{", ".join(ts)}]\n\n'
          f'seeds: [{", ".join(map(str, seeds))}]\nfresh_reps: {reps}\nrep_start: {rep_start}\nwarm_rerun_seed: none\n'
          f'num_recycles: default\nnum_diffusion_samples: default\nrun_timeout_min: {timeout}\n\n'
          f'deadline_min:\n  {platform}: {deadline}\n')


def part_rows(label):
  """The plan files and the parts rows of every arm of a label."""
  cfg = LABELS[label]
  manifest = {r['pdb_id']: r for r in csv.DictReader(open(REPO / 'inputs' / 'manifest.csv'))}
  subset = [r['pdb_id'] for r in csv.DictReader(open(REPO / 'targets' / 'posebusters_subset.csv'))]
  pilot = [t for t in subset if manifest[t]['pilot'] == 'yes']
  sets = {'all': subset, 'pilot': pilot}
  files, parts, cache = {}, [], {}
  for arm, a in cfg['arms'].items():
    source, platform, config, which, seeds, reps, rep_start, part, fetch, (fe, fw), nparts, grouping, what = a
    if source not in cache:
      cache[source] = timings(source, manifest)
    walls, o = cache[source]
    ts_all = sets[which]
    prov = cfg['provisioning'][platform]
    od, pr = price(platform, 'standard'), price(platform, prov)
    wall = lambda t: walls[int(manifest[t]['bucket'])]           # noqa: E731
    if grouping == 'target_seed':
      groups = [([t], [s]) for t in ts_all for s in seeds]
      groups.sort(key=lambda g: (-wall(g[0][0]), g[0][0], g[1][0]))
    else:
      per = len(seeds) * reps
      bins = [b for b in mp.deal([(t, per * wall(t) * fw) for t in ts_all], nparts) if b['items']]
      groups = [([x for x in ts_all if x in b['items']], seeds) for b in bins]
    for i, (ts, ss) in enumerate(groups, 1):
      per = len(ss) * reps
      load_e = sum(per * wall(t) * fe for t in ts)
      load_w = sum(per * wall(t) * fw for t in ts)
      job_e, job_w = o['setup'] + load_e / 60, o['setup'] + load_w / 60
      if job_w / 60 > MAX_JOB_H[platform]:
        raise SystemExit(f'{label} {arm} part {i}: worst job {job_w / 60:.2f} h above the cap of '
                         f'{MAX_JOB_H[platform]} h for {platform}')
      vm_e = (o['provision'] + job_e + o['teardown']) / 60
      vm_w = (o['provision'] + job_w + o['teardown']) / 60
      worst_proc = max(wall(t) * fw for t in ts)
      deadline = math.ceil(job_w * 1.25 + 20)
      life_h = (deadline + 30) / 60
      name = f'{label}_{arm.lower()}_{i:03d}' if grouping == 'target_seed' else f'{label}_{arm.lower()}_{i:02d}'
      files[f'harness/plans/{label}/{name}.yaml'] = plan_text(cfg, label, arm, i, len(groups), ts, ss, deadline,
                                                              job_e / 60, job_w / 60, run_timeout(worst_proc))
      parts.append({'part': name, 'arm': arm, 'row_part': part, 'label': label, 'platform': platform,
                    'config': config, 'what': what, 'targets': len(ts), 'seeds': ' '.join(map(str, ss)),
                    'repetitions': f'r{rep_start}', 'processes': len(ts) * per, 'fetch': fetch,
                    'factor_expected': fe, 'factor_worst': fw, 'expected_vm_h': round(vm_e, 2),
                    'worst_vm_h': round(vm_w, 2), 'deadline_min': deadline, 'lifetime_h': round(life_h, 2),
                    'usd_per_h_on_demand': od, 'usd_per_h_planned': pr, 'provisioning': prov,
                    'expected_usd_planned': round(pr * vm_e, 2), 'worst_usd_planned': round(pr * vm_w, 2),
                    'worst_preempted_usd_planned': round(2 * pr * vm_w, 2),
                    'lifetime_usd_planned': round(pr * life_h, 2),
                    'expected_usd_on_demand': round(od * vm_e, 2), 'worst_usd_on_demand': round(od * vm_w, 2)})
  return files, parts, cache


def table(label, parts, cache):
  cfg = LABELS[label]
  s = lambda ps, k: sum(p[k] for p in ps)  # noqa: E731
  L = [f'# Follow-up {cfg["fu"]}: parts and cost (generated by harness/plans/make_fu29_33_plans.py --label {label})',
       '',
       f'Label {label}; {cfg["spec"]}. Provisioning: ' + ', '.join(f'{k} {v}' for k, v in cfg['provisioning'].items())
       + ' (on-demand price beside it). Expected and worst: the medians per bucket of the fresh processes of the '
       'source sessions times the factors of each arm, plus the median per-part overheads of those sessions. Worst '
       'with preemption: every part preempted once at the end of its worst job and relaunched whole. Lifetime: the '
       'bound set by the part deadlines (deadline + 30 min). Dates of every plan: launch by '
       f'{cfg["dates"][0]}, finish by {cfg["dates"][1]}.', '',
       '| arm | part of the row | platform | parts | processes | factors | VM h expected | VM h worst | USD expected | '
       'USD worst | USD worst with preemption | USD lifetime bound | USD expected on demand | USD worst on demand |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
  for arm in dict.fromkeys(p['arm'] for p in parts):
    ps = [p for p in parts if p['arm'] == arm]
    L.append(f'| {arm.replace("_", " ")} | {ps[0]["row_part"]} | {ps[0]["platform"]} | {len(ps)} | '
             f'{s(ps, "processes")} | {ps[0]["factor_expected"]:g} / {ps[0]["factor_worst"]:g} | '
             f'{s(ps, "expected_vm_h"):.2f} | {s(ps, "worst_vm_h"):.2f} | {s(ps, "expected_usd_planned"):.2f} | '
             f'{s(ps, "worst_usd_planned"):.2f} | {s(ps, "worst_preempted_usd_planned"):.2f} | '
             f'{s(ps, "lifetime_usd_planned"):.2f} | {s(ps, "expected_usd_on_demand"):.2f} | '
             f'{s(ps, "worst_usd_on_demand"):.2f} |')
  if len({p['arm'] for p in parts}) > 1:
    L.append(f'| all | | | {len(parts)} | {s(parts, "processes")} | | {s(parts, "expected_vm_h"):.2f} | '
             f'{s(parts, "worst_vm_h"):.2f} | {s(parts, "expected_usd_planned"):.2f} | '
             f'{s(parts, "worst_usd_planned"):.2f} | {s(parts, "worst_preempted_usd_planned"):.2f} | '
             f'{s(parts, "lifetime_usd_planned"):.2f} | {s(parts, "expected_usd_on_demand"):.2f} | '
             f'{s(parts, "worst_usd_on_demand"):.2f} |')
  dur = []
  for wname, (platform, arms) in cfg['wrappers'].items():
    dur.append(f'{wname} ({", ".join(a.replace("_", " ") for a in arms)}) '
               f'{mp.wrapper_hours(parts, cfg["max"], arms, "expected_vm_h"):.1f} h expected, '
               f'{mp.wrapper_hours(parts, cfg["max"], arms, "worst_vm_h"):.1f} h worst')
  L += ['', 'Duration of each wrapper from its first VM, without capacity waits or preemptions (parts longest first, '
        'each to the slot free first; slots ' + ', '.join(f'{k} {v}' for k, v in cfg['max'].items()) + '): '
        + '; '.join(dur) + '.', '',
        'Process wall per bucket (median s, fresh processes of the source sessions): ' + '; '.join(
            f'{src}: ' + ', '.join(f'{b} {cache[src][0][b]:.1f}' for b in sorted(cache[src][0])) for src in cache)
        + '.',
        'Overheads (median min): ' + '; '.join(f'{src}: provisioning {cache[src][1]["provision"]:.1f}, setup '
                                               f'{cache[src][1]["setup"]:.1f}, teardown '
                                               f'{cache[src][1]["teardown"]:.1f}' for src in cache) + '.',
        'Prices (USD per hour, highest among the regions used): ' + '; '.join(
            f'{pl} {price(pl, pv):.4f} {pv} (on demand {price(pl, "standard"):.4f})'
            for pl, pv in cfg['provisioning'].items()) + '.']
  pin = cfg.get('python_install')
  if pin:
    L += ['', f'Python install of every plan (key python_install): uv {pin["uv"]}, CPython {pin["python"]}, build '
          f'requirements uploaded before {pin["exclude_newer"]}.']
  return '\n'.join(L) + '\n'


def build(label):
  cfg = LABELS[label]
  files, parts, cache = part_rows(label)
  buf = io.StringIO()
  w = csv.DictWriter(buf, fieldnames=list(parts[0]), lineterminator='\n')
  w.writeheader()
  w.writerows(parts)
  files[f'harness/plans/{label}_parts.csv'] = buf.getvalue()
  for wname, (platform, arms) in cfg['wrappers'].items():
    ps = sorted([p for p in parts if p['arm'] in arms], key=lambda p: (-p['worst_vm_h'], p['part']))
    prov = cfg['provisioning'][platform]
    od = ' PROVISIONING=standard' if prov == 'standard' and platform in ('l4', 'a100', 'v5e') else ''
    head = (f'# follow-up {cfg["fu"]} (label {label}), generated by harness/plans/make_fu29_33_plans.py: arms '
            f'{", ".join(a.replace("_", " ") for a in arms)} on {platform}, {prov}\n')
    files[f'results/parts_{label}_{wname}.txt'] = head + ''.join(
        f'{p["platform"]} harness/plans/{label}/{p["part"]}.yaml{" FETCH=full" if p["fetch"] == "full" else ""}'
        f'{EXTRA.get(platform, "")}{od}\n' for p in ps)
  files[f'harness/plans/{label}_table.md'] = table(label, parts, cache)
  return files, parts


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--label', required=True, choices=sorted(LABELS))
  ap.add_argument('--check', action='store_true', help='write nothing; exit 1 if a tracked file differs')
  args = ap.parse_args()
  files, parts = build(args.label)
  bad = []
  for rel, text in sorted(files.items()):
    path = REPO / rel
    if args.check:
      if rel.startswith('results/'):
        continue
      if not path.is_file() or path.read_text() != text:
        bad.append(rel)
      continue
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
  print(f'{args.label}: {len(parts)} parts, {sum(p["processes"] for p in parts)} processes, '
        f'{sum(p["expected_vm_h"] for p in parts):.2f} VM h expected, '
        f'{sum(p["expected_usd_planned"] for p in parts):.2f} USD expected, '
        f'{sum(p["worst_usd_planned"] for p in parts):.2f} USD worst')
  if args.check and bad:
    print('differ: ' + ', '.join(bad))
    raise SystemExit(1)


if __name__ == '__main__':
  main()
