"""Plan parts of follow-ups 22 to 27 (notes/analysis_plan.md section 10, specification rows "Follow-up experiment 22"
to "Follow-up experiment 27"), sized from the run records of the arms they repeat or extend. Sibling of
harness/plans/make_prep_plans.py (follow-ups 17 to 21): its timings, dealing of targets, part-size rule and durations
are imported unchanged; this file adds the labels, the CPU and v5e platforms, a manifest per label, dates per label and
the featurise-only part of follow-up 23.

    python3 harness/plans/make_fu22_27_plans.py --label tdt|feh|trf|rch|rcc|rco [--check]

Labels and arms (item b of each row; "part" is the part of the row, A mandatory, B conditional on its gate):
  tdt  follow-up 22, XLA's deterministic flag with AlphaFold 3's default Triton attention
       GTd      l4_triton_det on L4          the 60 targets, seeds 1 to 5, r1                         part A
       GTd_r2   l4_triton_det on L4          the 60 targets, seeds 1 to 5, r2 (new VMs)               part A
       ATd      a100_triton_det on A100      the 60 targets, seeds 1 to 5, r1                         part B
       ATd_r2   a100_triton_det on A100      the 60 targets, seeds 1 to 5, r2 (new VMs)               part B
  feh  follow-up 23, AlphaFold 3's featurisation on the host CPU family of the H100 arms (Intel Sapphire Rapids)
       F_spr    featurise only on c3-standard-22, the 90 targets of follow-up 5, seeds 1 to 5     part A
  trf  follow-up 24, the float32 trunk at the highest matmul precision with AlphaFold 3's Triton attention
       GTf      l4_triton_fu24_f32 on L4     the 60 targets, seeds 1 to 5, r1                         part A
       GTf_r2   l4_triton_fu24_f32 on L4     the 10 pilot targets, seeds 1 to 5, r2 (new VMs)         part A
  rch  follow-up 25, recompilation of the highest-precision arms of section 11 and follow-up 12, on new VMs
       V6h_r2   tpu_xla_highest on v6e       the 60 targets, seeds 1 to 5, r2                         part A
       Gh_r2    l4_xla_highest on L4         the 60 targets, seeds 1 to 5, r2                         part A
  rcc  follow-up 26, recompilation of the CPU arm of follow-up 4, on new VMs
       C_r2     cpu_xla on n2-highmem-16     the 54 targets of follow-up 4, seeds 1 and 2, r2         part A
  rco  follow-up 27, recompilation of the TPU arms of follow-up 6 (AlphaFold 3's own inputs), on new VMs
       V5o_r2   tpu_xla on v5e               the 60 targets, official inputs, seeds 1 to 5, r2        part A
       V6o_r2   tpu_xla on v6e               the 60 targets, official inputs, seeds 1 to 5, r2        part A
Sizing (item g of each row): per token bucket, the median wall of the fresh processes of the named source sessions
times a factor, expected and worst; per-part overheads, the median provisioning, setup and teardown of those sessions
(make_prep_plans.timings). Parts hold whole targets; the number of parts of each arm minimises its wrapper's expected
duration on its MAX slots with the arm's expected cost at most 10% above that of the fewest parts the job limit
allows (make_prep_plans, rule of 2026-11-21); the CPU arm keeps follow-up 4's layout, one target (both seeds) per
part. Deadline ceil(worst job min x 1.25 + 20). Prices (cloud/prices.csv): the highest row of the planned provisioning
among the regions each wrapper uses, the on-demand price beside it. Writes harness/plans/<label>/*.yaml,
harness/plans/<label>_parts.csv, harness/plans/<label>_table.md and, outside git, the parts files
results/parts_<label>_<wrapper>.txt. --check writes nothing and exits 1 if a tracked file differs.
"""
import argparse
import csv
import io
import itertools
import json
import math
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PLANS = REPO / 'harness' / 'plans'
sys.path.insert(0, str(PLANS))
import make_fu7_10_plans as m7  # noqa: E402
import make_prep_plans as mp  # noqa: E402

MAX_JOB_H = {'v6e': 8.0, 'v5e': 8.0, 'l4': 4.0, 'a100': 4.0, 'h100': 4.0, 'cpu': 12.0}
REGIONS = {**mp.REGIONS, 'v5e': ('europe-west4',), 'cpu': ('europe-west4',)}
# The host of follow-up 23: cloud/prices.csv has no c3-standard-22 row on 2026-12-03 and the rows are read from the
# Cloud Billing Catalog API only by Lorenzo. Until the rows are added, the part is priced at this bound, the on-demand
# price of n2d-standard-32 (the dearest CPU-only row of cloud/prices.csv), for both provisioning models; --check and
# the table say so.
FEH_MACHINE = 'c3-standard-22'
FEH_PRICE_BOUND = 1.48832
COST_SLACK = mp.COST_SLACK
S5 = [1, 2, 3, 4, 5]
SOURCES = {
    'GT': ('results/analysis/main_20261014/sessions_main.txt', '_l4_main_gt_'),
    'AT': ('scripts/analysis_runs/a100/sessions.txt', '_a100_a100_at_'),
    'Gf': ('scripts/analysis_runs/fu13/sessions.txt', '_l4_why_gf_'),
    'V6h5': ('scripts/analysis_runs/prec5/sessions.txt', '_v6e_prec5_v6h5_'),
    'Gh5': ('scripts/analysis_runs/prec5/sessions.txt', '_l4_prec5_gh5_'),
    'C60': ('scripts/analysis_runs/cpu60/sessions.txt', '_cpu_cpu60_'),
    'V5o': ('scripts/analysis_runs/msa/sessions.txt', '_v5e_msa_v5o_'),
    'V6o': ('scripts/analysis_runs/msa/sessions.txt', '_v6e_msa_v6o_'),
}
OFFICIAL = 'inputs/official_data/manifest.csv'
# arm: (source, platform, config, targets ('all', 'pilot', 'cpu60'), seeds, fresh_reps, rep_start, part of the row,
#       fetch ('full' or 'light'), (factor expected, factor worst), what)
LABELS = {
    'tdt': {
        'fu': 22, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 22" (label tdt)',
        'dates': ('2026-12-10', '2026-12-11'),
        # part B (ATd, ATd r2): the dates of the deviation row of part B, fixed before any run of part B
        'dates_b': ('2026-12-16', '2026-12-17'),
        'provisioning': {'l4': 'standard', 'a100': 'standard'},
        'max': {'l4': 24, 'a100': 8},
        'arms': {
            'GTd': ('GT', 'l4', 'l4_triton_det', 'all', S5, 1, 1, 'A', 'light', (1.1, 1.4),
                    'GTd r1, Triton attention with the deterministic flag on the L4'),
            'GTd_r2': ('GT', 'l4', 'l4_triton_det', 'all', S5, 1, 2, 'A', 'light', (1.1, 1.4),
                       'GTd r2, recompilation of GTd on new VMs'),
            'ATd': ('AT', 'a100', 'a100_triton_det', 'all', S5, 1, 1, 'B', 'light', (1.15, 1.4),
                    'ATd r1, Triton attention with the deterministic flag on the A100'),
            'ATd_r2': ('AT', 'a100', 'a100_triton_det', 'all', S5, 1, 2, 'B', 'light', (1.15, 1.4),
                       'ATd r2, recompilation of ATd on new VMs'),
        },
        'wrappers': {'l4': ('l4', ('GTd', 'GTd_r2')), 'a100': ('a100', ('ATd', 'ATd_r2'))},
    },
    'feh': {
        'fu': 23, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 23" (label feh)',
        'dates': ('2026-12-10', '2026-12-11'),
        'provisioning': {'cpu': 'spot'},
        'max': {'cpu': 1},
        'arms': {},          # one featurise-only part, written by feh_files()
        'wrappers': {'cpu': ('cpu', ('F_spr',))},
    },
    'trf': {
        'fu': 24, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 24" (label trf)',
        'dates': ('2026-12-10', '2026-12-11'),
        'provisioning': {'l4': 'standard'},
        'max': {'l4': 24},
        'arms': {
            'GTf': ('Gf', 'l4', 'l4_triton_fu24_f32', 'all', S5, 1, 1, 'A', 'light', (1.0, 1.4),
                    'GTf r1, the float32 trunk at the highest precision with Triton attention on the L4'),
            'GTf_r2': ('Gf', 'l4', 'l4_triton_fu24_f32', 'pilot', S5, 1, 2, 'A', 'light', (1.0, 1.4),
                       'GTf r2 on the 10 pilot targets, new VMs (as follow-up 15 for Af and Hf)'),
        },
        'wrappers': {'l4': ('l4', ('GTf', 'GTf_r2'))},
    },
    'rch': {
        'fu': 25, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 25" (label rch)',
        'dates': ('2026-12-10', '2026-12-11'),
        'provisioning': {'v6e': 'flex_start', 'l4': 'standard'},
        'max': {'v6e': 4, 'l4': 24},
        'arms': {
            'V6h_r2': ('V6h5', 'v6e', 'tpu_xla_highest', 'all', S5, 1, 2, 'A', 'light', (1.0, 1.25),
                       'V6h r2, recompilation of V6h (main study and follow-up 12) on new VMs'),
            'Gh_r2': ('Gh5', 'l4', 'l4_xla_highest', 'all', S5, 1, 2, 'A', 'light', (1.0, 1.25),
                      'Gh r2, recompilation of Gh (main study and follow-up 12) on new VMs'),
        },
        'wrappers': {'v6e': ('v6e', ('V6h_r2',)), 'l4': ('l4', ('Gh_r2',))},
    },
    'rcc': {
        'fu': 26, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 26" (label rcc)',
        'dates': ('2026-12-10', '2026-12-11'),
        'provisioning': {'cpu': 'spot'},
        'max': {'cpu': 16},
        'one_target_per_part': True,
        'arms': {
            'C_r2': ('C60', 'cpu', 'cpu_xla', 'cpu60', [1, 2], 1, 2, 'A', 'light', (1.0, 1.25),
                     'C r2, recompilation of C (follow-up 4) on new VMs'),
        },
        'wrappers': {'cpu': ('cpu', ('C_r2',))},
    },
    'rco': {
        'fu': 27, 'spec': 'notes/analysis_plan.md section 10, row "Follow-up experiment 27" (label rco)',
        'dates': ('2026-12-10', '2026-12-11'),
        'manifest': OFFICIAL,
        'provisioning': {'v5e': 'standard', 'v6e': 'flex_start'},
        'max': {'v5e': 4, 'v6e': 4},
        'arms': {
            'V5o_r2': ('V5o', 'v5e', 'tpu_xla', 'all', S5, 1, 2, 'A', 'light', (1.0, 1.25),
                       'V5o r2, recompilation of V5o (follow-up 6) on new VMs'),
            'V6o_r2': ('V6o', 'v6e', 'tpu_xla', 'all', S5, 1, 2, 'A', 'light', (1.0, 1.25),
                       'V6o r2, recompilation of V6o (follow-up 6) on new VMs'),
        },
        'wrappers': {'v5e': ('v5e', ('V5o_r2',)), 'v6e': ('v6e', ('V6o_r2',))},
    },
}
EXTRA = {'l4': f' ZONES={mp.L4_ZONES}', 'v6e': f' ZONES={mp.V6E_ZONES} REQUEST_VALID_FOR={mp.V6E_FLEX_WAIT}'}


def source_sessions(source):
  path, pat = SOURCES[source]
  return [l.split('#')[0].strip() for l in (REPO / path).read_text().splitlines()
          if l.split('#')[0].strip() and pat in l.split('#')[0]]


def timings(source, manifest):
  orig = m7.sessions
  m7.sessions = lambda _source: source_sessions(source)
  try:
    return m7.timings(f'{source}_src', manifest)
  finally:
    m7.sessions = orig


def price(platform, prov, machine=None):
  if machine == FEH_MACHINE:
    rows = [r for r in csv.DictReader(open(REPO / 'cloud' / 'prices.csv')) if r['machine_type'] == FEH_MACHINE
            and r['usd_per_hour'] and r['provisioning'] == prov]
    return max(float(r['usd_per_hour']) for r in rows) if rows else FEH_PRICE_BOUND
  rows = [r for r in csv.DictReader(open(REPO / 'cloud' / 'prices.csv')) if r['platform'] == platform
          and r['usd_per_hour'] and r['region'] in REGIONS[platform]
          and (platform != 'cpu' or r['machine_type'] == 'n2-highmem-16')]
  return max(float(r['usd_per_hour']) for r in rows if r['provisioning'] == prov)


def run_timeout(worst_process_s):
  """180 min (every GPU and TPU plan), or twice the worst process time where that is longer (the CPU at 768 and 1,024
  tokens; follow-up 4 used 760 min at 1,024 tokens)."""
  return max(180, int(math.ceil(2 * worst_process_s / 60 / 10.0)) * 10)


def plan_text(cfg, label, arm, i, n, ts, deadline, job_e_h, job_w_h, timeout):
  source, platform, config, _, seeds, reps, rep_start, part, _, (fe, fw), what = cfg['arms'][arm]
  rep_text = 'r1 and r2' if reps == 2 else f'r{rep_start}'
  fin = cfg['dates_b'] if part == 'B' and cfg.get('dates_b') else cfg['dates']
  return (f'# Follow-up {cfg["fu"]} ({cfg["spec"]}), part {part}, arm {arm.replace("_", " ")}, part {i} of {n}: '
          f'{what}.\n'
          f'# Generated by harness/plans/make_fu22_27_plans.py --label {label}: {len(ts)} target(s), seeds '
          f'{seeds[0]}..{seeds[-1]}, {rep_text}; expected job {job_e_h:.2f} h (worst {job_w_h:.2f} h: {source} medians '
          f'x {fe:g}, worst x {fw:g}); deadline ceil(worst job min x 1.25 + 20).\n\n'
          f'description: follow-up {label}, {arm.replace("_", " ")} part {i} of {n} ({what})\nlabel: {label}\n'
          f'weights: gcs\n' + (f'manifest: {cfg["manifest"]}\n' if cfg.get('manifest') else '')
          + f'launch_by: {fin[0]}\nfinish_by: {fin[1]}\n' + m7.EIGEN
          + f'\nconfigs:\n  {platform}: {config}\n\ntargets:\n  default: [{", ".join(ts)}]\n\n'
          f'seeds: [{", ".join(map(str, seeds))}]\nfresh_reps: {reps}\nrep_start: {rep_start}\nwarm_rerun_seed: none\n'
          f'num_recycles: default\nnum_diffusion_samples: default\nrun_timeout_min: {timeout}\n\n'
          f'deadline_min:\n  {platform}: {deadline}\n')


FEH_PLAN = """# Follow-up 23 ({spec}): AlphaFold3's featurisation only, as follow-up 5 (harness/plans/feat/), on a host of the
# Intel Sapphire Rapids family, the host CPU of every H100 arm.
# Arms on this family: H, H r2, Hf, Hd, HT, HT r2, Hfd (a3-highgpu-1g, 26 vCPU): Intel Xeon Platinum 8481C @ 2.70GHz
# (session.json host of the H100 sessions), images af2-tpu-benchmark/af3-accel-2204-nvidia-580 (a copy of
# ubuntu-accelerator-2204-amd64-with-nvidia-580-v20261104a) and Canonical's ubuntu-accelerator-2204-amd64-with-nvidia-580
# family, kernel 6.8.0-1070-gcp, glibc 2.35.
# Host: {machine}, min CPU platform Intel Sapphire Rapids, image af2-tpu-benchmark/af3-accel-2204-nvidia-580, no GPU
# attached; C3 is the CPU-only series of the Sapphire Rapids family; vCPU count: the predefined C3 type nearest to the
# arm's 26 (follow-up 5's rule, the larger on a tie): 22.
# Targets: the 60 PoseBusters and 30 follow-up 1 targets (inputs/feat/manifest.csv), seeds 1 to 5, one process per
# target. CCD: the components.cif of follow-up 5 (SHA-256 f1bef735...), uploaded from CCD_FILE and given to build_data.
# No weights. Eigen from the archive of the same commit (eigen_source: archive, as every plan since follow-up 7;
# follow-up 5 cloned it from GitLab).
# Expected job: {job_e:.0f} min (the longest follow-up 5 job, {feat_max:.0f} min, plus 30 min of setup slack);
# deadline = ceil(job min x 2.5 + 20) = {deadline} min, as follow-up 5; run_timeout_min 30 per target.

description: follow-up 23, featurisation only, Intel Sapphire Rapids host
label: feh
weights: none
featurise_only: true
save_arrays: true
manifest: inputs/feat/manifest.csv
ccd_sha256: f1bef735f3d74171fb7e79af6b46fb1a3e753f6602f5b08ec90312013e33244b
launch_by: {launch_by}
finish_by: {finish_by}
eigen_source: archive

host:
  machine_type: {machine}
  min_cpu_platform: Intel Sapphire Rapids
  image_project: af2-tpu-benchmark
  image_family: af3-accel-2204-nvidia-580

targets:
  default: all

seeds: [1, 2, 3, 4, 5]
run_timeout_min: 30

deadline_min:
  cpu: {deadline}
"""


def feat_job_minutes():
  """Job minutes (job started to job finished, launcher events) of the four follow-up 5 sessions."""
  out = []
  for s in [l.split('#')[0].strip() for l in (REPO / 'scripts' / 'analysis_runs' / 'feat' / 'sessions.txt')
            .read_text().splitlines() if l.split('#')[0].strip()]:
    f = REPO / 'results' / 'af3' / s / 'launcher_events.txt'
    ev = {}
    for line in (f.read_text().splitlines() if f.is_file() else []):
      parts = line.split()
      if len(parts) >= 3:
        ev.setdefault(f'{parts[1]}{parts[2]}', m7.stamp(parts[0]))
    if 'job:started' in ev and 'job:finished,' in ev:
      out.append((ev['job:finished,'] - ev['job:started']).total_seconds() / 60)
  return out


def feh_files(label):
  cfg = LABELS[label]
  jobs = feat_job_minutes()
  if len(jobs) != 4:
    raise SystemExit(f'feh: the job times of the four follow-up 5 sessions are not all readable ({len(jobs)} of 4)')
  job_e = max(jobs) + 30
  deadline = math.ceil(job_e * 2.5 + 20)
  od, pr = price('cpu', 'standard', FEH_MACHINE), price('cpu', 'spot', FEH_MACHINE)
  vm_e, vm_w = (job_e + 5) / 60, (deadline + 5) / 60
  name = 'feh_spr_01'
  files = {f'harness/plans/{label}/{name}.yaml': FEH_PLAN.format(
      spec=cfg['spec'], machine=FEH_MACHINE, job_e=job_e, feat_max=max(jobs), deadline=deadline,
      launch_by=cfg['dates'][0], finish_by=cfg['dates'][1])}
  part = {'part': name, 'arm': 'F_spr', 'row_part': 'A', 'label': label, 'platform': 'cpu', 'config': 'featurise_only',
          'what': 'featurisation only on Intel Sapphire Rapids (c3-standard-22)', 'targets': 90, 'seeds': '1 2 3 4 5',
          'repetitions': 'r1', 'processes': 90, 'fetch': 'light', 'factor_expected': 1.0, 'factor_worst': 2.5,
          'expected_vm_h': round(vm_e, 2), 'worst_vm_h': round(vm_w, 2), 'deadline_min': deadline,
          'lifetime_h': round((deadline + 30) / 60, 2), 'usd_per_h_on_demand': od, 'usd_per_h_planned': pr,
          'provisioning': 'spot', 'expected_usd_planned': round(pr * vm_e, 2), 'worst_usd_planned': round(pr * vm_w, 2),
          'worst_preempted_usd_planned': round(2 * pr * vm_w, 2),
          'lifetime_usd_planned': round(pr * (deadline + 30) / 60, 2),
          'expected_usd_on_demand': round(od * vm_e, 2), 'worst_usd_on_demand': round(od * vm_w, 2)}
  return files, [part], jobs


def build(label):
  cfg = LABELS[label]
  if label == 'feh':
    files, parts, jobs = feh_files(label)
    cache = {}
  else:
    files, parts, cache = build_arms(label)
    jobs = None
  buf = io.StringIO()
  w = csv.DictWriter(buf, fieldnames=list(parts[0]), lineterminator='\n')
  w.writeheader()
  w.writerows(parts)
  files[f'harness/plans/{label}_parts.csv'] = buf.getvalue()
  for wname, (platform, arms) in cfg['wrappers'].items():
    ps = sorted([p for p in parts if p['arm'] in arms], key=lambda p: (-p['worst_vm_h'], p['part']))
    prov = cfg['provisioning'][platform]
    od = ' PROVISIONING=standard' if prov == 'standard' and platform in ('l4', 'a100', 'v5e') else ''
    head = (f'# follow-up {cfg["fu"]} (label {label}), generated by harness/plans/make_fu22_27_plans.py: arms '
            f'{", ".join(a.replace("_", " ") for a in arms)} on {platform}, {prov}\n')
    files[f'results/parts_{label}_{wname}.txt'] = head + ''.join(
        f'{p["platform"]} harness/plans/{label}/{p["part"]}.yaml{" FETCH=full" if p["fetch"] == "full" else ""}'
        f'{EXTRA.get(platform, "")}{od}\n' for p in ps)
  files[f'harness/plans/{label}_table.md'] = table(label, parts, cache, jobs)
  return files, parts


def build_arms(label):
  cfg = LABELS[label]
  manifest = {r['pdb_id']: r for r in csv.DictReader(open(REPO / 'inputs' / 'manifest.csv'))}
  subset = [r['pdb_id'] for r in csv.DictReader(open(REPO / 'targets' / 'posebusters_subset.csv'))]
  pilot = [t for t in subset if manifest[t]['pilot'] == 'yes']
  main_c = [t for t in pilot if int(manifest[t]['num_tokens']) <= 512]      # the 6 targets of C in the main study
  sets = {'all': subset, 'pilot': pilot, 'cpu60': [t for t in subset if t not in main_c]}
  if cfg.get('manifest'):
    official = {r['pdb_id']: r for r in csv.DictReader(open(REPO / cfg['manifest']))}
    bad = [t for t in subset if t not in official or official[t]['bucket'] != manifest[t]['bucket']]
    if bad:
      raise SystemExit(f'{label}: targets missing from {cfg["manifest"]} or in another bucket: {bad}')
  frozen_seeds = set(json.loads((REPO / 'inputs' / 'manifest.json').read_text())['seeds'])
  files, parts, cache, cands = {}, [], {}, {}
  for arm, a in cfg['arms'].items():
    source, platform, config, which, seeds, reps, rep_start, part, fetch, (fe, fw), what = a
    if not set(seeds) <= frozen_seeds:
      raise SystemExit(f'{arm}: seeds {seeds} are not all in the frozen inputs')
    if source not in cache:
      cache[source] = timings(source, manifest)
    walls, o = cache[source]
    per = len(seeds) * reps
    cap = MAX_JOB_H[platform] * 3600 - o['setup'] * 60
    ts_all = sets[which]
    items = [(t, per * walls[int(manifest[t]['bucket'])] * fw) for t in ts_all]
    prov = cfg['provisioning'][platform]
    od, pr = price(platform, 'standard'), price(platform, prov)
    ks = [len(ts_all)] if cfg.get('one_target_per_part') else range(1, len(ts_all) + 1)
    opts = {}
    for k in ks:
      bins = [b for b in mp.deal(items, k) if b['items']]
      if max(b['load'] for b in bins) > cap and k < len(ts_all):
        continue
      rows = []
      for b in bins:
        ts = [x for x in ts_all if x in b['items']]
        load_e = sum(per * walls[int(manifest[x]['bucket'])] * fe for x in ts)
        job_e, job_w = o['setup'] + load_e / 60, o['setup'] + b['load'] / 60
        worst_proc = max(walls[int(manifest[x]['bucket'])] * fw for x in ts)
        rows.append((ts, job_e, job_w, (o['provision'] + job_e + o['teardown']) / 60,
                     (o['provision'] + job_w + o['teardown']) / 60, worst_proc))
      opts[k] = {'rows': rows, 'usd': sum(pr * r[3] for r in rows)}
    k_min = min(opts)
    opts = {k: v for k, v in opts.items() if v['usd'] <= (1 + COST_SLACK) * opts[k_min]['usd'] + 1e-9}
    cands[arm] = {'opts': opts, 'a': a, 'od': od, 'pr': pr, 'prov': prov, 'per': per}
  chosen = {}
  for wname, (platform, arms) in cfg['wrappers'].items():
    slots = cfg['max'][platform]
    best = None
    for combo in itertools.product(*[sorted(cands[x]['opts']) for x in arms]):
      hs = [r[3] for x, k in zip(arms, combo) for r in cands[x]['opts'][k]['rows']]
      key = (round(mp.lpt(hs, slots), 6), round(sum(cands[x]['opts'][k]['usd'] for x, k in zip(arms, combo)), 6),
             sum(combo))
      if best is None or key < best[0]:
        best = (key, combo)
    chosen.update(dict(zip(arms, best[1])))
  for arm in cfg['arms']:
    c = cands[arm]
    source, platform, config, which, seeds, reps, rep_start, part, fetch, (fe, fw), what = c['a']
    rows = c['opts'][chosen[arm]]['rows']
    pr, od, prov, per = c['pr'], c['od'], c['prov'], c['per']
    for i, (ts, job_e, job_w, vm_e, vm_w, worst_proc) in enumerate(rows, 1):
      name = f'{label}_{arm.lower()}_{i:02d}'
      deadline = math.ceil(job_w * 1.25 + 20)
      life_h = (deadline + 30) / 60
      files[f'harness/plans/{label}/{name}.yaml'] = plan_text(cfg, label, arm, i, len(rows), ts, deadline,
                                                              job_e / 60, job_w / 60, run_timeout(worst_proc))
      parts.append({'part': name, 'arm': arm, 'row_part': part, 'label': label, 'platform': platform,
                    'config': config, 'what': what, 'targets': len(ts), 'seeds': ' '.join(map(str, seeds)),
                    'repetitions': 'r1 r2' if reps == 2 else f'r{rep_start}', 'processes': len(ts) * per,
                    'fetch': fetch, 'factor_expected': fe, 'factor_worst': fw,
                    'expected_vm_h': round(vm_e, 2), 'worst_vm_h': round(vm_w, 2), 'deadline_min': deadline,
                    'lifetime_h': round(life_h, 2), 'usd_per_h_on_demand': od, 'usd_per_h_planned': pr,
                    'provisioning': prov, 'expected_usd_planned': round(pr * vm_e, 2),
                    'worst_usd_planned': round(pr * vm_w, 2),
                    'worst_preempted_usd_planned': round(2 * pr * vm_w, 2),
                    'lifetime_usd_planned': round(pr * life_h, 2),
                    'expected_usd_on_demand': round(od * vm_e, 2), 'worst_usd_on_demand': round(od * vm_w, 2)})
  return files, parts, cache


def table(label, parts, cache, jobs):
  cfg = LABELS[label]
  s = lambda ps, k: sum(p[k] for p in ps)  # noqa: E731
  L = [f'# Follow-up {cfg["fu"]}: parts and cost (generated by harness/plans/make_fu22_27_plans.py --label {label})', '',
       f'Label {label}; {cfg["spec"]}. Provisioning: ' + ', '.join(f'{k} {v}' for k, v in cfg['provisioning'].items())
       + ' (on-demand price beside it). Expected and worst: the medians per bucket of the fresh processes of the source '
       'sessions times the factors of each arm, plus the median per-part overheads of those sessions. Worst with '
       'preemption: every part preempted once at the end of its worst job and relaunched whole. Lifetime: the bound '
       'set by the part deadlines (deadline + 30 min). Dates of every plan: launch by '
       f'{cfg["dates"][0]}, finish by {cfg["dates"][1]}'
       + (f', except the plans of part B: launch by {cfg["dates_b"][0]}, finish by {cfg["dates_b"][1]} (deviation row '
          'of part B in section 10)' if cfg.get('dates_b') else '') + '.', '',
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
  groups = sorted({p['row_part'] for p in parts})
  for grp in groups + (['all'] if len(groups) > 1 else []):
    ps = [p for p in parts if grp == 'all' or p['row_part'] == grp]
    L.append(f'| part {grp} | | | {len(ps)} | {s(ps, "processes")} | | {s(ps, "expected_vm_h"):.2f} | '
             f'{s(ps, "worst_vm_h"):.2f} | {s(ps, "expected_usd_planned"):.2f} | {s(ps, "worst_usd_planned"):.2f} | '
             f'{s(ps, "worst_preempted_usd_planned"):.2f} | {s(ps, "lifetime_usd_planned"):.2f} | '
             f'{s(ps, "expected_usd_on_demand"):.2f} | {s(ps, "worst_usd_on_demand"):.2f} |')
  dur = []
  for wname, (platform, arms) in cfg['wrappers'].items():
    dur.append(f'{wname} ({", ".join(a.replace("_", " ") for a in arms)}) '
               f'{mp.wrapper_hours(parts, cfg["max"], arms, "expected_vm_h"):.1f} h expected, '
               f'{mp.wrapper_hours(parts, cfg["max"], arms, "worst_vm_h"):.1f} h worst')
  L += ['', 'Duration of each wrapper from its first VM, without capacity waits or preemptions (parts longest first, '
        'each to the slot free first; slots ' + ', '.join(f'{k} {v}' for k, v in cfg['max'].items()) + '): '
        + '; '.join(dur) + '.', '']
  if cache:
    L += ['Process wall per bucket (median s, fresh processes of the source sessions): ' + '; '.join(
              f'{src}: ' + ', '.join(f'{b} {cache[src][0][b]:.1f}' for b in sorted(cache[src][0])) for src in cache)
          + '.',
          'Overheads (median min): ' + '; '.join(f'{src}: provisioning {cache[src][1]["provision"]:.1f}, setup '
                                                 f'{cache[src][1]["setup"]:.1f}, teardown '
                                                 f'{cache[src][1]["teardown"]:.1f}' for src in cache) + '.',
          'Prices (USD per hour, highest among the regions used): ' + '; '.join(
              f'{pl} {price(pl, pv):.4f} {pv} (on demand {price(pl, "standard"):.4f})'
              for pl, pv in cfg['provisioning'].items()) + '.']
  if jobs is not None:
    bound = not any(r['machine_type'] == FEH_MACHINE for r in csv.DictReader(open(REPO / 'cloud' / 'prices.csv')))
    L += ['Job minutes of the four follow-up 5 sessions (launcher events, job started to job finished): '
          + ', '.join(f'{j:.1f}' for j in jobs) + '.',
          f'Price of {FEH_MACHINE}: ' + (f'no row in cloud/prices.csv; bounded by {FEH_PRICE_BOUND} USD/h (the '
                                         'on-demand price of n2d-standard-32), for Spot and on demand alike.' if bound
                                         else 'the rows of cloud/prices.csv.')]
  return '\n'.join(L) + '\n'


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--label', required=True, choices=sorted(LABELS))
  ap.add_argument('--check', action='store_true')
  args = ap.parse_args()
  files, _ = build(args.label)
  if args.check:
    absent = [p for p in files if p.startswith('results/') and not (REPO / p).is_file()]
    bad = [p for p, t in files.items() if p not in absent and (not (REPO / p).is_file() or (REPO / p).read_text() != t)]
    stale = sorted(str(p.relative_to(REPO)) for p in (PLANS / args.label).glob('*.yaml')
                   if str(p.relative_to(REPO)) not in files)
    print('up to date' if not bad and not stale else 'DIFFERS: ' + ', '.join(bad + stale))
    return 1 if bad or stale else 0
  for old in (PLANS / args.label).glob('*.yaml'):
    old.unlink()
  for p, t in files.items():
    (REPO / p).parent.mkdir(parents=True, exist_ok=True)
    (REPO / p).write_text(t)
  print(files[f'harness/plans/{args.label}_table.md'])
  return 0


if __name__ == '__main__':
  sys.exit(main())
