"""Plan parts of follow-ups 29, 30, 31 and 32 (notes/analysis_plan.md section 10, specification rows "Follow-up
experiment 29", "30", "31" and "32"), sized from the run records of the arms they repeat or extend. Sibling of
harness/plans/make_fu22_27_plans.py and harness/plans/make_prep_plans.py: their timings, dealing of targets, duration
model, parts-file layout and table are used as they are, and nothing in them is changed.

    python3 harness/plans/make_fu29_33_plans.py --label pyh|rcd|cch|f32c [--check]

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
  cch  follow-up 31, the compilation cache without the environment variable and shared between VMs (build_cch below)
       Ga    l4_xla with cache_env: default       the 10 pilot targets, seed 1, r1 and w on one VM   1 part
       Gda   l4_xla_det with cache_env: default   the same                                           1 part
       Gb1   l4_xla with cache_share write        the same, r1 and w, the cache uploaded after it    1 part
       Gb2   l4_xla with cache_share read and warm_from_cache, the warm rerun on a VM of its own, after Gb1  1 part
       Gdb1 and Gdb2  the same two steps on l4_xla_det                                           2 parts
       Gs1 and Gs2  the smoke test of the shared cache (write, then read) on 2PV7 (inputs/official_data/
       smoke_manifest.csv), l4_xla, seed 1; not analysed                                         2 parts
       Every part runs on demand with FETCH=full. Sizing as item g of the row: the median fresh wall per bucket of
       the main study's G sessions (Gd: 1.12 times G's), a warm process at its fresh wall less 65 s of compilation,
       0.25 h of overhead per part, times 1.0 expected and 1.25 worst (the whole part); the L4 on-demand price.
       Parts files: results/parts_cch_l4_smoke_w.txt, parts_cch_l4_smoke_r.txt, parts_cch_l4_a.txt,
       parts_cch_l4_b1.txt and parts_cch_l4_b2.txt (a reading part starts only after its writing part has ended).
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
# Follow-up 31 (label cch), item g of its row.
CCH = {
    'fu': 31, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 31" (label cch)',
    'dates': ('2026-12-19', '2026-12-19'), 'gd_factor': 1.12, 'compile_s': 65.0, 'overhead_h': 0.25,
    'factors': (1.0, 1.25), 'share': 'gs://af2-tpu-benchmark-af3-results/jax_cache_share',
    # part: (arm, row part, step (parts file), config, targets, keys, what)
    'parts': {
        'cch_gs1_01': ('Gs1', 'smoke', 'smoke_w', 'l4_xla', 'smoke', {'cache_share': ('write', 'cch_smoke')},
                       'smoke test: r1 and w of 2PV7, the cache uploaded after the plan'),
        'cch_gs2_01': ('Gs2', 'smoke', 'smoke_r', 'l4_xla', 'smoke', {'cache_share': ('read', 'cch_smoke'),
                                                                       'warm_from_cache': True},
                       'smoke test: the warm rerun of 2PV7 from the cache Gs1 uploaded'),
        'cch_ga_01': ('Ga', 'A', 'a', 'l4_xla', 'pilot', {'cache_env': 'default'},
                      'Ga, r1 and w of G without the environment variable'),
        'cch_gda_01': ('Gda', 'A', 'a', 'l4_xla_det', 'pilot', {'cache_env': 'default'},
                       'Gda, r1 and w of Gd without the environment variable'),
        'cch_gb1_01': ('Gb1', 'B', 'b1', 'l4_xla', 'pilot', {'cache_share': ('write', 'cch_gb')},
                       'Gb1, r1 and w of G, the cache uploaded after the plan'),
        'cch_gdb1_01': ('Gdb1', 'B', 'b1', 'l4_xla_det', 'pilot', {'cache_share': ('write', 'cch_gdb')},
                        'Gdb1, r1 and w of Gd, the cache uploaded after the plan'),
        'cch_gb2_01': ('Gb2', 'B', 'b2', 'l4_xla', 'pilot', {'cache_share': ('read', 'cch_gb'), 'warm_from_cache': True},
                       'Gb2, the warm rerun of G on a new VM from the cache Gb1 uploaded'),
        'cch_gdb2_01': ('Gdb2', 'B', 'b2', 'l4_xla_det', 'pilot', {'cache_share': ('read', 'cch_gdb'),
                                                                    'warm_from_cache': True},
                        'Gdb2, the warm rerun of Gd on a new VM from the cache Gdb1 uploaded'),
    },
}
SMOKE_MANIFEST = 'inputs/official_data/smoke_manifest.csv'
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


def g_walls():
  """{bucket: median fresh wall s} of the main study's G sessions (make_fu7_10_plans.timings('G'))."""
  manifest = {r['pdb_id']: r for r in csv.DictReader(open(REPO / 'inputs' / 'manifest.csv'))}
  return m7.timings('G', manifest)[0]


def cch_plan_text(arm, part, config, targets, keys, what, which, deadline, job_e_h, job_w_h, n_runs):
  c = CCH
  key_text = ''
  if 'cache_env' in keys:
    key_text += f'cache_env: {keys["cache_env"]}\n'
  if 'cache_share' in keys:
    mode, prefix = keys['cache_share']
    key_text += f'cache_share:\n  mode: {mode}\n  uri: {c["share"]}/{prefix}\n'
  if keys.get('warm_from_cache'):
    key_text += 'warm_from_cache: true\n'
  man = f'manifest: {SMOKE_MANIFEST}\n' if which == 'smoke' else ''
  return (f'# Follow-up {c["fu"]} ({c["spec"]}), part {part}, arm {arm}: {what}.\n'
          f'# Generated by harness/plans/make_fu29_33_plans.py --label cch: {len(targets)} target(s), seed 1, '
          f'{n_runs} harness run(s); expected VM {job_e_h:.2f} h (worst {job_w_h:.2f} h: G medians, Gd x '
          f'{c["gd_factor"]:g}, warm = fresh - {c["compile_s"]:g} s, overhead {c["overhead_h"]:g} h, worst x '
          f'{c["factors"][1]:g}); deadline ceil(worst min x 1.25 + 20).\n\n'
          f'description: follow-up cch, {arm} ({what})\nlabel: cch\nweights: gcs\n{man}'
          f'launch_by: {c["dates"][0]}\nfinish_by: {c["dates"][1]}\n' + m7.EIGEN + key_text
          + f'\nconfigs:\n  l4: {config}\n\ntargets:\n  default: [{", ".join(targets)}]\n\n'
          'seeds: [1]\nfresh_reps: 1\nrep_start: 1\nwarm_rerun_seed: 1\n'
          'num_recycles: default\nnum_diffusion_samples: default\nrun_timeout_min: 180\n\n'
          f'deadline_min:\n  l4: {deadline}\n')


def cch_rows():
  """The plan files and the parts rows of follow-up 31 (label cch), item g of its row."""
  c = CCH
  walls = g_walls()
  manifest = {r['pdb_id']: r for r in csv.DictReader(open(REPO / 'inputs' / 'manifest.csv'))}
  smoke = {r['pdb_id']: r for r in csv.DictReader(open(REPO / SMOKE_MANIFEST))}
  subset = [r['pdb_id'] for r in csv.DictReader(open(REPO / 'targets' / 'posebusters_subset.csv'))]
  pilot = sorted((t for t in subset if manifest[t]['pilot'] == 'yes'),
                 key=lambda t: (int(manifest[t]['num_tokens']), t))
  od = price('l4', 'standard')
  fe, fw = c['factors']
  files, parts = {}, []
  for name, (arm, part, step, config, which, keys, what) in c['parts'].items():
    ts, man = (sorted(smoke), smoke) if which == 'smoke' else (pilot, manifest)
    k = c['gd_factor'] if config == 'l4_xla_det' else 1.0
    fresh = sum(walls[int(man[t]['bucket'])] * k for t in ts)
    warm = sum(walls[int(man[t]['bucket'])] * k - c['compile_s'] for t in ts)
    reads = bool(keys.get('warm_from_cache'))
    n_runs = 1 if reads else 2
    vm_e = c['overhead_h'] + (warm if reads else fresh + warm) / 3600 * fe
    vm_w = vm_e * fw
    deadline = math.ceil(vm_w * 60 * 1.25 + 20)
    life_h = (deadline + 30) / 60
    files[f'harness/plans/cch/{name}.yaml'] = cch_plan_text(arm, part, config, ts, keys, what, which, deadline,
                                                            vm_e, vm_w, n_runs)
    parts.append({'part': name, 'arm': arm, 'row_part': part, 'label': 'cch', 'platform': 'l4', 'config': config,
                  'what': what, 'targets': len(ts), 'seeds': '1', 'repetitions': 'w' if reads else 'r1 w',
                  'processes': len(ts) * n_runs, 'fetch': 'full', 'factor_expected': fe, 'factor_worst': fw,
                  'expected_vm_h': round(vm_e, 2), 'worst_vm_h': round(vm_w, 2), 'deadline_min': deadline,
                  'lifetime_h': round(life_h, 2), 'usd_per_h_on_demand': od, 'usd_per_h_planned': od,
                  'provisioning': 'standard', 'expected_usd_planned': round(od * vm_e, 2),
                  'worst_usd_planned': round(od * vm_w, 2), 'worst_preempted_usd_planned': round(2 * od * vm_w, 2),
                  'lifetime_usd_planned': round(od * life_h, 2), 'expected_usd_on_demand': round(od * vm_e, 2),
                  'worst_usd_on_demand': round(od * vm_w, 2), 'step': step,
                  'cache_share': (f'{keys["cache_share"][0]} {c["share"]}/{keys["cache_share"][1]}'
                                  if 'cache_share' in keys else ''),
                  'cache_env': keys.get('cache_env', '')})
  return files, parts, walls


def cch_cap(parts):
  """(every part at its worst on demand, every part lost once and relaunched, the cap): the rule of the other four caps
  of scripts/monitor/fu29_33_budget.py, ceil5 of the larger of the two."""
  on_demand = sum(float(p['worst_usd_on_demand']) for p in parts)
  lost = sum(float(p['worst_preempted_usd_planned']) for p in parts)
  return on_demand, lost, 5 * math.ceil(max(on_demand, lost) / 5)


def cch_table(parts, walls):
  c = CCH
  s = lambda ps, k: sum(p[k] for p in ps)  # noqa: E731
  L = ['# Follow-up 31: parts and cost (generated by harness/plans/make_fu29_33_plans.py --label cch)', '',
       f'Label cch; {c["spec"]}. Every part on demand on g2-standard-8 (L4), FETCH=full. Expected: per target the '
       'median fresh wall of its bucket in the main study\'s G sessions (Gd: '
       f'{c["gd_factor"]:g} times G\'s), a warm process at its fresh wall less {c["compile_s"]:g} s of compilation, '
       f'plus {c["overhead_h"]:g} h per part. Worst: {c["factors"][1]:g} times the whole part. Worst with loss: every '
       'part lost once at the end of its worst run and relaunched whole. Lifetime: deadline + 30 min. Dates of every '
       f'plan: launch by {c["dates"][0]}, finish by {c["dates"][1]}. The smoke parts (Gs1, Gs2) are not analysed.', '',
       '| part | arm | part of the row | step | config | key | processes | VM h expected | VM h worst | '
       'USD expected | USD worst | USD worst with loss | USD lifetime bound |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
  for p in parts:
    key = '; '.join(x for x in (f'cache_env {p["cache_env"]}' if p['cache_env'] else '',
                                f'cache_share {p["cache_share"]}' if p['cache_share'] else '',
                                'warm_from_cache' if p['repetitions'] == 'w' else '') if x)
    L.append(f'| {p["part"]} | {p["arm"]} | {p["row_part"]} | {p["step"]} | {p["config"]} | {key} | '
             f'{p["processes"]} | {p["expected_vm_h"]:.2f} | {p["worst_vm_h"]:.2f} | {p["expected_usd_planned"]:.2f} | '
             f'{p["worst_usd_planned"]:.2f} | {p["worst_preempted_usd_planned"]:.2f} | {p["lifetime_usd_planned"]:.2f} |')
  for title, ps in (('smoke (Gs1, Gs2)', [p for p in parts if p['row_part'] == 'smoke']),
                    ('parts A and B', [p for p in parts if p['row_part'] != 'smoke']), ('all', parts)):
    L.append(f'| {title} | | | | | | {s(ps, "processes")} | {s(ps, "expected_vm_h"):.2f} | {s(ps, "worst_vm_h"):.2f} | '
             f'{s(ps, "expected_usd_planned"):.2f} | {s(ps, "worst_usd_planned"):.2f} | '
             f'{s(ps, "worst_preempted_usd_planned"):.2f} | {s(ps, "lifetime_usd_planned"):.2f} |')
  on_demand, lost, cap = cch_cap(parts)
  L += ['', 'Process wall per bucket (median s, fresh processes of the main study\'s G sessions): '
        + ', '.join(f'{b} {walls[b]:.1f}' for b in sorted(walls)) + '.',
        f'Price: L4 on demand {price("l4", "standard"):.4f} USD/h (the highest among the launcher\'s L4 regions).',
        f'Cap of scripts/monitor/fu29_33_budget.py, by the rule of the other four caps: ceil5 of the larger of every part '
        f'at its worst on demand ({on_demand:.2f} USD) and every part lost once and relaunched ({lost:.2f} USD), smoke '
        f'included: {cap} USD.',
        'Order: the smoke parts first (results/parts_cch_l4_smoke_w.txt, then parts_cch_l4_smoke_r.txt once Gs1 has '
        'ended), then part A with the writing parts of B (parts_cch_l4_a.txt and parts_cch_l4_b1.txt in one wrapper, '
        'MAX_L4=4), then the reading parts (parts_cch_l4_b2.txt) once Gb1 and Gdb1 have ended.']
  return '\n'.join(L) + '\n'


def build_cch():
  files, parts, walls = cch_rows()
  buf = io.StringIO()
  w = csv.DictWriter(buf, fieldnames=list(parts[0]), lineterminator='\n')
  w.writeheader()
  w.writerows(parts)
  files['harness/plans/cch_parts.csv'] = buf.getvalue()
  for step in dict.fromkeys(p['step'] for p in parts):
    ps = sorted([p for p in parts if p['step'] == step], key=lambda p: (-p['worst_vm_h'], p['part']))
    head = (f'# follow-up 31 (label cch), generated by harness/plans/make_fu29_33_plans.py: step {step}, arms '
            f'{", ".join(p["arm"] for p in ps)} on l4, standard\n')
    files[f'results/parts_cch_l4_{step}.txt'] = head + ''.join(
        f'l4 harness/plans/cch/{p["part"]}.yaml FETCH=full{EXTRA["l4"]} PROVISIONING=standard\n' for p in ps)
  files['harness/plans/cch_table.md'] = cch_table(parts, walls)
  return files, parts


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--label', required=True, choices=sorted(LABELS) + ['cch'])
  ap.add_argument('--check', action='store_true', help='write nothing; exit 1 if a tracked file differs')
  args = ap.parse_args()
  files, parts = build_cch() if args.label == 'cch' else build(args.label)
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
