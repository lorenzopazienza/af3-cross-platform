"""Writes the memory-limit plans of the float32 trunk (label mlf, reported as follow-up experiment 33;
notes/analysis_plan.md section 10, its specification row), the measurement of harness/plans/memlimit/ (rows of
2026-10-14) and of harness/plans/memlimit_ah/ (rows of 2026-11-10) on the six float32 arms.

    python3 harness/plans/memlimit_f32/make_memlimit_f32_plans.py [--check]

Everything that defines the measurement is imported from harness/plans/memlimit/make_memlimit_plans.py, unchanged:
target 7D5C, seed 1, the padding sizes (1,280 to 5,120 tokens, one fresh process per size with AlphaFold3's own
--buckets), stop rule first_failure, 4 hours per process, and the pessimistic model that sets each deadline (median
wall W of a 7D5C process at the 1,024-token bucket, times (size / 1024)^3, counted at 240 min above that).
Two things differ from those two measurements, both in the specification row.
  1 One size per plan, so that every size of an arm runs on a VM of its own and the sizes run in parallel (item b of
    the row). The stop rule stays in each plan, where it has one size to act on, and the reading takes the largest
    completed size and the first that fails in increasing order, as the registered rule does.
  2 The sizes of an arm run from 1,280 up to and including the first size its bfloat16 arm failed at, because the
    float32 trunk uses more device memory at every bucket (1.07 to 1.37, follow-ups 13 and 14), so the float32 limit
    lies at or below the bfloat16 limit. If an arm completes its largest planned size, the sizes above it run in a
    second round of the same plans and a row records it.
Arms (item a of the row), each the float32 arm of the chip the earlier measurement used:
  V5f tpu_xla_fu13_f32 on v5litepod-1   V6f tpu_xla_fu13_f32 on ct6e-standard-1t   Gf l4_xla_fu13_f32 on g2-standard-8
  GTf l4_triton_fu24_f32 on g2-standard-8   Af a100_xla_fu14_f32 on a2-ultragpu-1g   Hf h100_xla_fu14_f32 on a3-highgpu-1g
W of each arm: the median wall of its own 7D5C r1 processes at the 1,024-token bucket, from the analysis that measured
it (follow-up 13 for V6f and Gf, follow-up 14 for V5f, Af and Hf, follow-up 24 for GTf). The float32 factor of an arm
is that W over the wall of the bfloat16 7D5C process at the 1,024-token bucket of the same chip, from the earlier
measurement's processes.csv, so it is measured on this target and not copied from a cost table.
Cost of a (arm, size) part: the measured wall of the bfloat16 process at that size (processes.csv of the earlier
measurement) times the arm's factor, capped at the 4-hour limit, plus a per-part overhead of 15 min (the median
provisioning, setup and teardown of the 2026-11-10 sessions was 12.2 min on the A100 and 11.0 min on the H100), times
1.0 expected and 1.3 worst. Prices from cloud/prices.csv, the highest row of the planned provisioning among the
regions each launcher uses. Writes harness/plans/memlimit_f32/mlf_<arm>_<size>.yaml, mlf_parts.csv, mlf_table.md and,
outside git, the parts files results/parts_mlf_<platform>.txt. --check writes nothing and exits 1 if a tracked file
differs.
"""
import argparse
import csv
import io
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'harness' / 'plans' / 'memlimit'))
from make_memlimit_plans import SEED, SIZES, TARGET, TIMEOUT_MIN  # noqa: E402

LABEL = 'mlf'
FU = 33
SPEC = 'notes/analysis_plan.md section 10, the specification row of follow-up 33 (label mlf)'
OVERHEAD_H = 0.25
WORST = 1.3
# arm: (platform, config, machine type, provisioning, samples.csv, platform code and label in it, the bfloat16 arm of
#       the earlier measurement, its processes.csv, the largest size to plan (its bfloat16 stopping size))
ARMS = {
    'V5f': ('v5e', 'tpu_xla_fu13_f32', 'v5litepod-1', 'standard',
            'results/analysis/fu14_20261113b/samples.csv', ('V5h', 'f32'),
            'V5', 'results/analysis/memlimit_20261014/processes.csv', 2048),
    'V6f': ('v6e', 'tpu_xla_fu13_f32', 'ct6e-standard-1t', 'flex_start',
            'results/analysis/fu13_20261112/samples.csv', ('V6h', 'why'),
            'V6', 'results/analysis/memlimit_20261014/processes.csv', 2560),
    'Gf': ('l4', 'l4_xla_fu13_f32', 'g2-standard-8', 'standard',
           'results/analysis/fu13_20261112/samples.csv', ('Gh', 'why'),
           'G', 'results/analysis/memlimit_20261014/processes.csv', 3072),
    'GTf': ('l4', 'l4_triton_fu24_f32', 'g2-standard-8', 'standard',
            'results/analysis/trf_20261204/samples.csv', ('GTh', 'trf'),
            'GT', 'results/analysis/memlimit_20261014/processes.csv', 3072),
    'Af': ('a100', 'a100_xla_fu14_f32', 'a2-ultragpu-1g', 'spot',
           'results/analysis/fu14_20261113b/samples.csv', ('Ah', 'f32'),
           'A', 'results/analysis/memlimit_ah_20261110/processes.csv', 5120),
    'Hf': ('h100', 'h100_xla_fu14_f32', 'a3-highgpu-1g', 'spot',
           'results/analysis/fu14_20261113b/samples.csv', ('Hh', 'f32'),
           'H', 'results/analysis/memlimit_ah_20261110/processes.csv', 5120),
}
REGIONS = {'v5e': ('europe-west4',), 'v6e': ('europe-west4',), 'l4': None,
           'a100': ('us-central1', 'us-east5', 'us-east4'), 'h100': ('us-central1', 'us-east5', 'us-east4')}


def wall_1024(arm):
  """Median wall of the arm's own 7D5C r1 processes at the 1,024-token bucket, and their number."""
  platform, config, _, _, samples, (code, label), *_ = ARMS[arm]
  rows = [r for r in csv.DictReader(open(REPO / samples)) if r['target'] == TARGET and r['platform'] == code
          and r['config'] == config and r['repetition'] == 'r1' and r['sample'] == '0' and r['label'] == label]
  if not rows:
    raise SystemExit(f'no {TARGET} r1 process of {arm} ({code}, {config}) in {samples}')
  return statistics.median(float(r['wall_s']) for r in rows), len(rows)


def bf16_walls(arm):
  """{size: wall s} of the bfloat16 arm of the same chip, from the earlier measurement."""
  *_, code, processes, _ = ARMS[arm]
  out = {}
  for r in csv.DictReader(open(REPO / processes)):
    if r['arm'] == code and r['size'] and r['wall_s']:
      out[int(r['size'])] = float(r['wall_s'])
  if 1024 not in out:
    raise SystemExit(f'no 1,024-token reference process of {code} in {processes}')
  return out


def price(platform, prov):
  rows = [r for r in csv.DictReader(open(REPO / 'cloud' / 'prices.csv')) if r['platform'] == platform
          and r['provisioning'] == prov and r['usd_per_hour']
          and (not REGIONS[platform] or r['region'] in REGIONS[platform])]
  if not rows:
    raise SystemExit(f'no {prov} price for {platform} in cloud/prices.csv')
  return max(float(r['usd_per_hour']) for r in rows)


def deadline_of(wall_f32, size):
  """The registered model for one size: W x (size/1024)^3 minutes, counted at 240 above the limit, then the rule."""
  minutes = min(wall_f32 * (size / 1024) ** 3 / 60, TIMEOUT_MIN)
  return math.ceil(minutes * 1.25 + 20), minutes


def build():
  files, parts = {}, []
  for arm, (platform, config, machine, prov, _, _, code, _, up_to) in ARMS.items():
    wf, n = wall_1024(arm)
    bf = bf16_walls(arm)
    factor = wf / bf[1024]
    sizes = [s for s in SIZES if s <= up_to]
    od, pr = price(platform, 'standard'), price(platform, prov)
    for size in sizes:
      deadline, model_min = deadline_of(wf, size)
      est_h = min(bf[size] * factor / 3600, TIMEOUT_MIN / 60) if size in bf else model_min / 60
      vm_e, vm_w = est_h + OVERHEAD_H, est_h * WORST + OVERHEAD_H
      life_h = (deadline + 30) / 60
      name = f'{LABEL}_{arm.lower()}_{size}'
      note = ('its bfloat16 process at this size is the last its arm completed' if size == up_to and size != 5120
              else 'its bfloat16 arm completed every size' if up_to == 5120
              else 'its bfloat16 arm completed this size')
      files[f'harness/plans/{LABEL}/{name}.yaml'] = f'''# Memory limit per chip with the float32 trunk (M7) on {arm}, {size} tokens ({SPEC}).
# The measurement of harness/plans/memlimit/ and harness/plans/memlimit_ah/ with the float32 configuration of this
# chip ({config} on {machine}), one size per plan (item b of the row).
# Generated by make_memlimit_f32_plans.py: 7D5C, seed 1, one fresh process, padded to {size} tokens, stop rule
# first_failure, 4 h for the process. Deadline from the pessimistic model of make_memlimit_plans.py: median wall of a
# 7D5C r1 process of {arm} at the 1,024-token bucket {wf:.0f} s ({n} processes), x ({size}/1024)^3 = {model_min:.0f} min;
# deadline = ceil(job min x 1.25 + 20) = {deadline} min. Estimate for the cost table: the measured bfloat16 wall of
# this size ({bf.get(size, float("nan")):.0f} s, arm {code}) x {factor:.2f}, the float32 factor of this chip on this
# target ({wf:.0f} s over {bf[1024]:.0f} s at 1,024 tokens); {note}.

description: memory limit per chip with the float32 trunk (M7), {arm}, {size} tokens
label: {LABEL}
weights: gcs
launch_by: 2026-12-19
finish_by: 2026-12-19
eigen_source: archive

configs:
  {platform}: {config}

targets:
  default: [{TARGET}]

seeds: [{SEED}]
fresh_reps: 1
warm_rerun_seed: none
buckets: [{size}]
stop_rule: first_failure
num_recycles: default
num_diffusion_samples: default
run_timeout_min: {TIMEOUT_MIN}

deadline_min:
  {platform}: {deadline}
'''
      parts.append({'part': name, 'arm': arm, 'label': LABEL, 'platform': platform, 'config': config,
                    'machine_type': machine, 'provisioning': prov, 'size': size,
                    'bf16_arm': code, 'bf16_wall_s': round(bf[size], 1) if size in bf else '',
                    'bf16_wall_1024_s': round(bf[1024], 1),
                    'wall_1024_f32_s': round(wf, 1), 'wall_1024_n': n, 'float32_factor': round(factor, 3),
                    'model_job_min': round(model_min), 'deadline_min': deadline,
                    'expected_vm_h': round(vm_e, 2), 'worst_vm_h': round(vm_w, 2), 'lifetime_h': round(life_h, 2),
                    'usd_per_h_planned': pr, 'usd_per_h_on_demand': od,
                    'expected_usd_planned': round(pr * vm_e, 2), 'worst_usd_planned': round(pr * vm_w, 2),
                    'lifetime_usd_planned': round(pr * life_h, 2),
                    'expected_usd_on_demand': round(od * vm_e, 2)})
  buf = io.StringIO()
  w = csv.DictWriter(buf, fieldnames=list(parts[0]), lineterminator='\n')
  w.writeheader()
  w.writerows(parts)
  files[f'harness/plans/{LABEL}/{LABEL}_parts.csv'] = buf.getvalue()
  for platform in dict.fromkeys(p['platform'] for p in parts):
    ps = [p for p in parts if p['platform'] == platform]
    ps.sort(key=lambda p: (-p['worst_vm_h'], p['part']))
    head = (f'# Memory limit with the float32 trunk (label {LABEL}, follow-up {FU}; generated by '
            f'make_memlimit_f32_plans.py): one size per VM, {platform}, '
            + ', '.join(sorted({p['provisioning'] for p in ps})) + '.\n')
    files[f'results/parts_{LABEL}_{platform}.txt'] = head + ''.join(
        f'{p["platform"]} harness/plans/{LABEL}/{p["part"]}.yaml '
        f'SPOT={1 if p["provisioning"] == "spot" else 0}\n' for p in ps)
  s = lambda ps, k: sum(p[k] for p in ps)  # noqa: E731
  first = lambda ps, arm: next(p for p in ps if p['arm'] == arm)  # noqa: E731
  L = [f'# Memory limit with the float32 trunk: plans and cost (generated by make_memlimit_f32_plans.py)', '',
       f'Label {LABEL}, follow-up {FU}; {SPEC}. One size per plan and per VM. Expected: the measured bfloat16 wall of '
       f'the same size times the float32 factor of that chip on 7D5C, capped at the {TIMEOUT_MIN}-minute limit, plus '
       f'{OVERHEAD_H:g} h of provisioning, setup and teardown. Worst: that estimate times {WORST:g}. Lifetime: the '
       'bound set by the part deadline (deadline + 30 min). Prices: the highest row of the planned provisioning among '
       'the regions each launcher uses.', '',
       '| arm | platform | provisioning | float32 factor | sizes | VM h expected | VM h worst | USD expected | '
       'USD worst | USD lifetime bound |', '|---|---|---|---|---|---|---|---|---|---|']
  for arm in ARMS:
    ps = [p for p in parts if p['arm'] == arm]
    L.append(f'| {arm} | {ps[0]["platform"]} ({ps[0]["machine_type"]}) | {ps[0]["provisioning"]} | '
             f'{ps[0]["float32_factor"]:g} | {len(ps)} ({ps[0]["size"]} to {ps[-1]["size"]}) | '
             f'{s(ps, "expected_vm_h"):.2f} | {s(ps, "worst_vm_h"):.2f} | {s(ps, "expected_usd_planned"):.2f} | '
             f'{s(ps, "worst_usd_planned"):.2f} | {s(ps, "lifetime_usd_planned"):.2f} |')
  L.append(f'| all | | | | {len(parts)} | {s(parts, "expected_vm_h"):.2f} | {s(parts, "worst_vm_h"):.2f} | '
           f'{s(parts, "expected_usd_planned"):.2f} | {s(parts, "worst_usd_planned"):.2f} | '
           f'{s(parts, "lifetime_usd_planned"):.2f} |')
  longest = max(parts, key=lambda p: p['worst_vm_h'])
  L += ['', f'Duration with every size on a VM of its own: the longest single part, {longest["part"]} '
        f'({longest["expected_vm_h"]:.2f} h expected, {longest["worst_vm_h"]:.2f} h worst). In sequence on one VM per '
        'arm the longest arm would take ' + ', '.join(
            f'{arm} {s([p for p in parts if p["arm"] == arm], "expected_vm_h") - (len([p for p in parts if p["arm"] == arm]) - 1) * OVERHEAD_H:.1f} h'
            for arm in ARMS) + ' expected.', '',
        'Float32 factor of each chip on 7D5C at the 1,024-token bucket, the median wall of the arm\'s own r1 '
        'processes over the wall of the bfloat16 process of the earlier measurement: ' + ', '.join(
            f'{arm} {first(parts, arm)["wall_1024_f32_s"]:.0f} s over {first(parts, arm)["bf16_wall_1024_s"]:.0f} s '
            f'= {first(parts, arm)["float32_factor"]:g}' for arm in ARMS) + '.']
  files[f'harness/plans/{LABEL}/{LABEL}_table.md'] = '\n'.join(L) + '\n'
  return files


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--check', action='store_true')
  args = ap.parse_args()
  files = build()
  if args.check:
    bad = [p for p, t in files.items() if not p.startswith('results/')
           and (not (REPO / p).is_file() or (REPO / p).read_text() != t)]
    stale = sorted(str(p.relative_to(REPO)) for p in HERE.glob('*.yaml') if str(p.relative_to(REPO)) not in files)
    print('up to date' if not bad and not stale else 'DIFFERS: ' + ', '.join(bad + stale))
    return 1 if bad or stale else 0
  for p, t in files.items():
    (REPO / p).parent.mkdir(parents=True, exist_ok=True)
    (REPO / p).write_text(t)
  print(files[f'harness/plans/{LABEL}/{LABEL}_table.md'])
  return 0


if __name__ == '__main__':
  sys.exit(main())
