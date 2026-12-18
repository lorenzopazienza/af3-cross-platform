"""Runs a plan (harness/plans/*.yaml) on one platform through harness/run_af3.py.

    python3 harness/run_plan.py --plan harness/plans/probe.yaml --platform v5e --describe
    python3 harness/run_plan.py --plan harness/plans/probe.yaml --platform v5e \\
        --session 20261010T090000Z_v5e_probe --model_dir ~/af3_weights_run

A plan gives targets (a list, or "pilot" for the manifest's pilot rows, with
an optional per-platform token cap), seeds, fresh-cache repetitions, an
optional warm-cache rerun of one seed (both per platform if given as a
mapping), recycles and samples ("default" means AlphaFold3's defaults), the
harness configuration per platform and the polling deadline per platform.
See harness/plans/probe.yaml.

Every (config, rep, seed) is one harness session results/af3/<session>/<run>/
in which each target runs in its own fresh process. Fresh-cache runs start
from an empty JAX compilation cache. If the plan asks for a warm rerun of seed
S, the rep 1 run of seed S keeps its compiled executables
(--save_fresh_cache) and the rerun loads them (--compile_cache warm:...), so
it can be compared with its source run. A failed run or target never stops the
plan; every harness exit code goes to results/af3/<session>/plan_runs.jsonl.
Exit status: 0 if every harness run exited 0 (with stop_rule: if the plan ran
to its end under the rule), 1 otherwise, 5 if a libtpu switch failed.

TPU stacks (optional plan key "libtpu", per platform, a list of libtpu
versions; TPU platforms only): every run is repeated for each version, in the
order given, and the run names carry it (tpu_xla_libtpu-0.0.43.2_rep1_seed1_fresh).
Setup installs the first version (cloud/af3_run.sh passes it as
LIBTPU_VERSION); before the first run of each version the plan makes sure it
is the installed one, switching with cloud/vm_tpu_stack.sh --switch (jax and
jaxlib unchanged). A failed switch stops the plan with exit status 5. Without
the key, nothing is switched and run names are as before.

warm_reruns (optional, per platform, default 1): how many warm reruns of
warm_rerun_seed, each loading the executables of the same source run; the
first is named <config>_seed<S>_warm, the others _warm2, _warm3, ... Two warm
loads of one executable separate run-time from compile-time nondeterminism
(diagnostics; the pilot uses one).

compare_reference (optional, per platform): a harness run folder of an
earlier session; cloud/af3_run.sh compares the fetched session with it
(harness/compare_runs.py, bit for bit and by RMSD).

buckets (optional, a list of token sizes, strictly increasing): one harness run
per size, in that order, each passing that single size as AlphaFold3's own
--buckets (harness/run_af3.py --buckets; recorded in session.json), so every
target is padded to it. Run names carry it (l4_xla_bucket1280_rep1_seed1_fresh).
No warm reruns with buckets. Without the key nothing changes.

stop_rule (optional, "first_failure"; the memory-limit measurement of section
10, 2026-10-14): runs go in order and the first harness run that does not exit
0 (a process that failed, out of memory or otherwise, or that exceeded the
plan's run_timeout_min) ends the plan. Its plan_runs.jsonl line gets
stop_rule = "stopped here" with each process's exit code, failure and
failure_detail; every later run gets a line with harness_exit_code null and
not_run = "stop rule"; stop_rule.json in the session says which run (and
size) stopped the plan, why, and which completed last. Under the rule the
stopping run is the measurement's result, not a plan failure: exit status 0.

manifest (optional, a path from the repository root, default inputs/manifest.csv):
the frozen-input manifest the plan's targets come from (for example
inputs/ppi/manifest.csv); it overrides --manifest, is passed to every harness
run, and cloud/af3_run.sh checks and uploads the inputs it lists. Without the
key nothing changes.

save_embeddings (optional, true or false, default false): every harness run passes
--save_embeddings (harness/run_af3.py), so AlphaFold3 writes its final trunk
embeddings; recorded in session.json. Without the key nothing changes.

eigen_source (optional, git or archive, default git; follow-ups 7 to 9): archive makes the VM build AlphaFold3
with the Eigen source of the pinned archive in our bucket instead of cloning it from gitlab.com (cloud/eigen_pin.sh,
cloud/vm_eigen_source.sh; the same commit, so the same files); cloud/af3_run.sh passes it to the VM as EIGEN_SOURCE.
seeds_beyond_input (optional, true or false, default false; follow-up 8, label seeds): every harness run passes
--seeds_beyond_input (harness/run_af3.py), so the plan may run seeds the frozen inputs do not list (seeds 6 to 20).

stack (optional, a mapping package: version; follow-up 7, label sw): the alternative JAX/XLA stack the VM installs
after its normal setup (cloud/vm_af3_setup.sh), recorded in pip_freeze.txt and setup.json. TPU platforms pin jax,
jaxlib and libtpu; GPU platforms jax, jaxlib, jax-cuda12-plugin and jax-cuda12-pjrt; every package of the family
must be given, jax and jaxlib at the same version. cloud/af3_run.sh passes it to the VM and refuses a stack given any
other way; without the key nothing changes.

python_install (optional, a mapping with exactly uv, python and exclude_newer; follow-up 28, label pyv): the uv release
the VM installs (a version like 0.13.0), the CPython patch release uv sync asks for (a version like 3.12.15; the build
is the one that uv release lists), and a UTC time (YYYY-MM-DDTHH:MM:SSZ) before which AlphaFold3's build requirements,
which uv.lock does not pin, were uploaded (UV_EXCLUDE_NEWER of uv sync). cloud/af3_run.sh passes it to the VM
(cloud/vm_af3_setup.sh), which checks the installed uv and Python and records them in python_install.json, and refuses
it given any other way; not for featurise-only plans. Without the key nothing changes.

cache_env, cache_share and warm_from_cache (optional; follow-up 31, label cch, notes/analysis_plan.md section 10, its
specification row; without them nothing changes):
  cache_env: default. Every harness run passes --cache_env default (harness/run_af3.py), so its processes keep the
    persistent cache without JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none (AlphaFold3's option alone).
  cache_share: a mapping with exactly mode (write or read) and uri (a gs:// prefix). cloud/af3_run.sh passes it to
    the VM, where cloud/vm_af3_job.sh uploads data/jax_cache/ to the prefix after the plan (write) or downloads the
    one cache folder under the prefix into this session's warm cache folder data/jax_cache/<session>_<config>/
    before the plan (read), both with gcloud storage rsync; this script only describes it. write needs
    warm_rerun_seed (the saved cache is the r1 run's), read needs warm_from_cache.
  warm_from_cache: true. The plan holds warm runs only: one harness run <config>_seed<S>_warm of every target with
    --compile_cache warm:<session>_<config>, the folder cache_share read filled, and no fresh source run; S is
    warm_rerun_seed and must be the plan's only seed. It needs cache_share read.
  A plan with any of the three keys has one configuration, fresh_reps 1 and rep_start 1, and none of buckets,
  libtpu, stop_rule or warm_reruns above 1; cache_env and cache_share are not combined (part B of follow-up 31 keeps
  the environment variable as the study sets it); featurise_only plans take none of them.

rep_start (optional, default 1; follow-up 6, notes/analysis_plan.md section 10, row of 2026-10-19): the first
fresh repetition, so a plan with rep_start: 2 and fresh_reps: 1 runs r2 only (rep2 in the run names), for an arm
whose r2 is launched apart from its r1 (follow-up 6 launches Go r2 last). The warm rerun's source is always rep 1, so
rep_start above 1 cannot be combined with warm_rerun_seed.

launch_by and finish_by (optional, dates YYYY-MM-DD; follow-up 6 stop rules): cloud/af3_run.sh prints both and
refuses to launch the plan after launch_by (UTC); a part not finished by finish_by is reported as incomplete.

featurise_only (optional, true or false, default false; follow-up 5, notes/analysis_plan.md section 10, row of
2026-10-18): the plan runs AlphaFold3's featurisation only (harness/featurise_only.py: no model, no weights, no
accelerator), one fresh process per target with every seed of the plan, into results/af3/<session>/featurise/.
It must say weights: none and run on PLATFORM cpu; targets may be "all" (every row of the plan's manifest); it
fixes its host (key host: machine_type, min_cpu_platform, image_project, image_family; cloud/af3_run.sh refuses a
launch setting that disagrees); ccd_sha256 (optional) is the SHA-256 of the components.cif build_data must use
(cloud/af3_run.sh uploads it from CCD_FILE); save_arrays: true keeps every model-input array (npz). plan_runs.jsonl
gets one line per target. Without the key nothing changes.

--describe prints the expanded plan as JSON and runs nothing; cloud/af3_run.sh
uses it on the laptop to choose uploads and to size the VM's lifetime.
--upload_uri gs://FOLDER (optional, the session's folder in the results
bucket): each harness run uploads its folder after every target, and the whole
session folder (plan_runs.jsonl, setup records, logs) is uploaded after every
harness run. An upload failure is printed and never stops the plan.
Standard library only.
"""

import argparse
import csv
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'harness'))
from run_af3 import read_configs, upload  # noqa: E402

PLATFORMS = ('cpu', 'l4', 'a100', 'h100', 'v5e', 'v6e')
# Plan key stack (follow-up 7): the packages a platform's alternative stack may pin, per platform family.
STACK_PACKAGES = {'tpu': ('jax', 'jaxlib', 'libtpu'), 'gpu': ('jax', 'jaxlib', 'jax-cuda12-plugin', 'jax-cuda12-pjrt')}


def as_list(value):
  value = value.strip()
  if value.startswith('[') and value.endswith(']'):
    return [v.strip() for v in value[1:-1].split(',') if v.strip()]
  return [value]


def per_platform(value, platform):
  """A value or a mapping with per-platform keys and an optional default."""
  if isinstance(value, dict):
    if platform in value:
      return value[platform]
    if 'default' in value:
      return value['default']
    raise SystemExit(f'plan has no value for platform {platform}: {value}')
  return value


def optional_int(value):
  return None if value in (None, 'default', 'none') else int(value)


def expand(plan_path, platform, manifest_path):
  if platform not in PLATFORMS:
    raise SystemExit(f'--platform must be one of {", ".join(PLATFORMS)}')
  plan = read_configs(pathlib.Path(plan_path))
  plan_manifest = plan.get('manifest')
  if plan_manifest:
    if pathlib.Path(plan_manifest).is_absolute() or '..' in pathlib.Path(plan_manifest).parts:
      raise SystemExit(f'plan: manifest must be a path inside the repository, not {plan_manifest!r}')
    manifest_path = REPO / plan_manifest
  with open(manifest_path) as f:
    manifest = {r['pdb_id']: r for r in csv.DictReader(f)}
  featurise_only = str(plan.get('featurise_only', 'false')).lower()
  if featurise_only not in ('true', 'false'):
    raise SystemExit(f'plan: featurise_only must be true or false, not {featurise_only!r}')
  if featurise_only == 'true':
    return expand_featurise(plan, plan_path, platform, manifest, plan_manifest)

  spec = as_list(per_platform(plan['targets'], platform))
  if spec == ['pilot']:
    targets = [pid for pid, r in sorted(manifest.items()) if r['pilot'] == 'yes']
  else:
    targets = spec
  missing = [t for t in targets if t not in manifest]
  if missing:
    raise SystemExit(f'Targets not in the manifest: {missing}')
  cap = optional_int(per_platform(plan.get('max_tokens', 'none'), platform))
  if cap is not None:
    targets = [t for t in targets if int(manifest[t]['num_tokens']) <= cap]
  targets = sorted(targets, key=lambda t: (int(manifest[t]['num_tokens']), t))

  configs = as_list(per_platform(plan['configs'], platform))
  seeds = [int(s) for s in as_list(plan['seeds'])]
  reps = int(per_platform(plan.get('fresh_reps', '1'), platform))
  rep_start = int(per_platform(plan.get('rep_start', '1'), platform))
  if rep_start < 1:
    raise SystemExit(f'plan: rep_start must be 1 or more, not {rep_start}')
  warm_seed = optional_int(per_platform(plan.get('warm_rerun_seed', 'none'), platform))
  if warm_seed is not None and warm_seed not in seeds:
    raise SystemExit(f'warm_rerun_seed {warm_seed} is not one of the seeds {seeds}')
  if warm_seed is not None and rep_start != 1:
    raise SystemExit('plan: rep_start above 1 cannot be combined with warm_rerun_seed (its source is rep 1)')
  warm_reps = int(per_platform(plan.get('warm_reruns', '1'), platform))
  if warm_reps < 1:
    raise SystemExit(f'warm_reruns must be 1 or more, not {warm_reps}')

  buckets = [int(b) for b in as_list(per_platform(plan.get('buckets', 'none'), platform)) if b != 'none']
  if buckets and (min(buckets) <= 0 or any(b <= a for a, b in zip(buckets, buckets[1:]))):
    raise SystemExit(f'plan: buckets must be positive and strictly increasing: {buckets}')
  if buckets and warm_seed is not None:
    raise SystemExit('plan: buckets and warm_rerun_seed cannot be combined')
  stop_rule = per_platform(plan.get('stop_rule', 'none'), platform)
  if stop_rule not in ('none', 'first_failure'):
    raise SystemExit(f'plan: stop_rule must be first_failure or none, not {stop_rule!r}')

  libtpu = [v for v in as_list(per_platform(plan.get('libtpu', 'none'), platform)) if v != 'none']
  for v in libtpu:
    if not re.fullmatch(r'[0-9]+(\.[0-9]+)+', v):
      raise SystemExit(f'plan: libtpu {v!r} is not a version like 0.0.43.2')
  if libtpu and platform not in ('v5e', 'v6e'):
    raise SystemExit(f'plan: libtpu versions are for TPU platforms, not {platform}')
  if len(set(libtpu)) != len(libtpu):
    raise SystemExit(f'plan: libtpu versions repeat: {libtpu}')

  cache = check_cache_keys(plan, platform, configs, seeds, reps, rep_start, warm_seed, warm_reps, buckets, libtpu,
                           stop_rule)
  runs = []
  if cache.get('warm_from_cache'):
    runs = [{'run': f'{c}_seed{warm_seed}_warm', 'config': c, 'rep': None, 'seed': warm_seed, 'cache': 'warm',
             'save_cache': False, 'libtpu': None, 'source_run': None, 'cache_from': 'cache_share'} for c in configs]
  for version in (libtpu or [None]) if not cache.get('warm_from_cache') else ():
    tag = f'_libtpu-{version}' if version else ''
    for config in configs:
      name = f'{config}{tag}'
      for bucket in buckets or [None]:   # sizes in increasing order within each (libtpu, config)
        size = f'_bucket{bucket}' if bucket else ''
        for rep in range(rep_start, rep_start + reps):
          for seed in seeds:
            run = {'run': f'{name}{size}_rep{rep}_seed{seed}_fresh', 'config': config, 'rep': rep,
                   'seed': seed, 'cache': 'fresh', 'libtpu': version,
                   'save_cache': warm_seed == seed and rep == 1}
            if bucket:
              run['buckets'] = bucket
            runs.append(run)
      for w in range(1, warm_reps + 1) if warm_seed is not None else ():
        runs.append({'run': f'{name}_seed{warm_seed}_warm{w if w > 1 else ""}', 'config': config, 'rep': None,
                     'seed': warm_seed, 'cache': 'warm', 'save_cache': False, 'libtpu': version,
                     'source_run': f'{name}_rep1_seed{warm_seed}_fresh'})
  reference = per_platform(plan.get('compare_reference', 'none'), platform)
  extra = {}   # only when set, so the description of every other plan is unchanged
  if buckets:
    extra['buckets'] = buckets
  if stop_rule != 'none':
    extra['stop_rule'] = stop_rule
  save_embeddings = str(per_platform(plan.get('save_embeddings', 'false'), platform)).lower()
  if save_embeddings not in ('true', 'false'):
    raise SystemExit(f'plan: save_embeddings must be true or false, not {save_embeddings!r}')
  if save_embeddings == 'true':
    extra['save_embeddings'] = True
  if plan_manifest:
    extra['manifest'] = plan_manifest
  beyond = str(per_platform(plan.get('seeds_beyond_input', 'false'), platform)).lower()
  if beyond not in ('true', 'false'):
    raise SystemExit(f'plan: seeds_beyond_input must be true or false, not {beyond!r}')
  if beyond == 'true':
    extra['seeds_beyond_input'] = True
  eigen = str(per_platform(plan.get('eigen_source', 'git'), platform)).lower()
  if eigen not in ('git', 'archive'):
    raise SystemExit(f'plan: eigen_source must be git or archive, not {eigen!r}')
  if eigen == 'archive':
    extra['eigen_source'] = 'archive'
  stack = per_platform(plan['stack'], platform) if 'stack' in plan else None
  if stack is not None:
    extra['stack'] = check_stack(stack, platform)
  if 'python_install' in plan:
    extra['python_install'] = check_python_install(plan['python_install'])
  if rep_start != 1:
    extra['rep_start'] = rep_start
  extra.update(cache)
  for key in ('launch_by', 'finish_by'):
    if key in plan:
      if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(plan[key])):
        raise SystemExit(f'plan: {key} must be a date YYYY-MM-DD, not {plan[key]!r}')
      extra[key] = str(plan[key])
  return {
      'plan': str(pathlib.Path(plan_path)), 'platform': platform,
      'description': plan.get('description', ''), 'label': plan.get('label', 'measurement'),
      'weights': plan.get('weights', 'random'),
      'targets': targets, 'tokens': {t: int(manifest[t]['num_tokens']) for t in targets},
      'configs': configs, 'seeds': seeds, 'fresh_reps': reps, 'warm_rerun_seed': warm_seed,
      'num_recycles': optional_int(plan.get('num_recycles', 'default')),
      'num_diffusion_samples': optional_int(plan.get('num_diffusion_samples', 'default')),
      'run_timeout_min': float(plan.get('run_timeout_min', '180')),
      'deadline_min': int(per_platform(plan['deadline_min'], platform)),
      'libtpu': libtpu, 'compare_reference': None if reference == 'none' else reference,
      'runs': runs, 'processes': len(runs) * len(targets), **extra,
  }


CACHE_KEYS = ('cache_env', 'cache_share', 'warm_from_cache')
GS_PREFIX = re.compile(r'gs://[a-z0-9][a-z0-9._-]*[a-z0-9](/[A-Za-z0-9._-]+)+')


def check_cache_keys(plan, platform, configs, seeds, reps, rep_start, warm_seed, warm_reps, buckets, libtpu,
                     stop_rule):
  """Follow-up 31: the plan keys cache_env, cache_share and warm_from_cache, checked; {} without them."""
  given = [k for k in CACHE_KEYS if k in plan]
  if not given:
    return {}
  out = {}
  if 'cache_env' in plan:
    env = str(per_platform(plan['cache_env'], platform))
    if env != 'default':
      raise SystemExit(f'plan: cache_env takes the value default (or is left out), not {env!r}')
    out['cache_env'] = 'default'
  share = plan.get('cache_share')   # one mapping for the plan (not per platform), as python_install
  if share is not None:
    if not isinstance(share, dict) or sorted(share) != ['mode', 'uri']:
      raise SystemExit(f'plan: cache_share is a mapping with exactly mode and uri, not {share!r}')
    mode, uri = str(share['mode']), str(share['uri']).rstrip('/')
    if mode not in ('write', 'read'):
      raise SystemExit(f'plan: cache_share mode must be write or read, not {mode!r}')
    if not GS_PREFIX.fullmatch(uri):
      raise SystemExit(f'plan: cache_share uri must be gs://BUCKET/PREFIX (letters, digits, . _ - /), not {uri!r}')
    out['cache_share'] = {'mode': mode, 'uri': uri, 'config': configs[0] if len(configs) == 1 else None}
  wfc = str(per_platform(plan.get('warm_from_cache', 'false'), platform)).lower()
  if wfc not in ('true', 'false'):
    raise SystemExit(f'plan: warm_from_cache must be true or false, not {wfc!r}')
  if wfc == 'true':
    out['warm_from_cache'] = True
  bad = []
  if len(configs) != 1:
    bad.append(f'{len(configs)} configurations (one required)')
  if reps != 1 or rep_start != 1:
    bad.append(f'fresh_reps {reps} and rep_start {rep_start} (1 and 1 required)')
  if buckets or libtpu or stop_rule != 'none':
    bad.append('buckets, libtpu or stop_rule given')
  if warm_reps != 1:
    bad.append(f'warm_reruns {warm_reps} (1 required)')
  if 'cache_env' in out and share is not None:
    bad.append('cache_env and cache_share together (part B keeps the environment variable)')
  mode = out.get('cache_share', {}).get('mode')
  if mode == 'write' and warm_seed is None:
    bad.append('cache_share write without warm_rerun_seed (the saved cache is the r1 run\'s)')
  if mode == 'read' and not out.get('warm_from_cache'):
    bad.append('cache_share read without warm_from_cache')
  if out.get('warm_from_cache'):
    if mode != 'read':
      bad.append('warm_from_cache without cache_share read')
    if warm_seed is None or seeds != [warm_seed]:
      bad.append(f'warm_from_cache needs warm_rerun_seed as the only seed (seeds {seeds}, warm_rerun_seed {warm_seed})')
  if bad:
    raise SystemExit('plan: the keys ' + ', '.join(given) + ' do not allow ' + '; '.join(bad))
  return out


def check_python_install(pi):
  """Follow-up 28: the plan's uv release, CPython patch release and upload time of the build requirements."""
  if not isinstance(pi, dict) or sorted(pi) != ['exclude_newer', 'python', 'uv']:
    raise SystemExit(f'plan: python_install is a mapping with exactly uv, python and exclude_newer, not {pi!r}')
  out = {k: str(pi[k]) for k in ('uv', 'python', 'exclude_newer')}
  if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', out['uv']):
    raise SystemExit(f'plan: python_install uv {out["uv"]!r} is not a version like 0.13.0')
  if not re.fullmatch(r'3\.[0-9]+\.[0-9]+', out['python']):
    raise SystemExit(f'plan: python_install python {out["python"]!r} is not a CPython patch release like 3.12.15')
  if not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', out['exclude_newer']):
    raise SystemExit(f'plan: python_install exclude_newer {out["exclude_newer"]!r} is not a UTC time like '
                     '2026-12-03T17:00:00Z')
  return out


def check_stack(stack, platform):
  """The plan's alternative stack for this platform: every package of its family, versions like 0.10.1."""
  family = 'tpu' if platform in ('v5e', 'v6e') else 'gpu' if platform in ('l4', 'a100', 'h100') else None
  if family is None or not isinstance(stack, dict):
    raise SystemExit(f'plan: stack is a mapping of pinned packages for a TPU or GPU platform, not {stack!r} on {platform}')
  if sorted(stack) != sorted(STACK_PACKAGES[family]):
    raise SystemExit(f'plan: a {family} stack pins exactly {", ".join(STACK_PACKAGES[family])}, not {", ".join(sorted(stack))}')
  for pkg, v in stack.items():
    if not re.fullmatch(r'[0-9]+(\.[0-9]+)+', str(v)):
      raise SystemExit(f'plan: stack {pkg} {v!r} is not a version like 0.10.1')
  if stack['jax'] != stack['jaxlib']:
    raise SystemExit(f'plan: stack jax {stack["jax"]} and jaxlib {stack["jaxlib"]} must be the same version')
  return {k: str(stack[k]) for k in STACK_PACKAGES[family]}


HOST_KEYS = ('machine_type', 'min_cpu_platform', 'image_project', 'image_family')


def expand_featurise(plan, plan_path, platform, manifest, plan_manifest):
  """The description of a featurise_only plan (follow-up 5): every target, every seed, one process per target."""
  if platform != 'cpu':
    raise SystemExit(f'plan: a featurise_only plan runs on PLATFORM cpu (no accelerator), not {platform}')
  if plan.get('weights') != 'none':
    raise SystemExit('plan: a featurise_only plan takes weights: none (featurisation never loads them)')
  if 'python_install' in plan:
    raise SystemExit('plan: python_install (follow-up 28) is not for featurise_only plans')
  if any(k in plan for k in CACHE_KEYS):
    raise SystemExit('plan: cache_env, cache_share and warm_from_cache (follow-up 31) are not for featurise_only plans')
  spec = as_list(per_platform(plan['targets'], platform))
  targets = sorted(manifest) if spec == ['all'] else spec
  missing = [t for t in targets if t not in manifest]
  if missing:
    raise SystemExit(f'Targets not in the manifest: {missing}')
  targets = sorted(targets, key=lambda t: (int(manifest[t]['num_tokens']), t))
  seeds = [int(s) for s in as_list(plan['seeds'])]
  host = plan.get('host')
  if not isinstance(host, dict) or sorted(host) != sorted(HOST_KEYS) or not all(host.values()):
    raise SystemExit(f'plan: a featurise_only plan fixes its host: host with {", ".join(HOST_KEYS)}')
  if re.match(r'(a2|a3|a4|g2|g4|ct)', host['machine_type']) or 'tpu' in host['machine_type']:
    raise SystemExit(f'plan: host machine_type must be CPU-only, not {host["machine_type"]}')
  ccd = str(plan.get('ccd_sha256', 'none'))
  if ccd != 'none' and not re.fullmatch(r'[0-9a-f]{64}', ccd):
    raise SystemExit(f'plan: ccd_sha256 must be a SHA-256 (64 hex digits), not {ccd!r}')
  save_arrays = str(plan.get('save_arrays', 'false')).lower()
  if save_arrays not in ('true', 'false'):
    raise SystemExit(f'plan: save_arrays must be true or false, not {save_arrays!r}')
  out = {
      'plan': str(pathlib.Path(plan_path)), 'platform': platform,
      'description': plan.get('description', ''), 'label': plan.get('label', 'feat'), 'weights': 'none',
      'targets': targets, 'tokens': {t: int(manifest[t]['num_tokens']) for t in targets},
      'configs': [], 'seeds': seeds, 'fresh_reps': 1, 'warm_rerun_seed': None,
      'num_recycles': None, 'num_diffusion_samples': None,
      'run_timeout_min': float(plan.get('run_timeout_min', '60')),
      'deadline_min': int(per_platform(plan['deadline_min'], platform)),
      'libtpu': [], 'compare_reference': None,
      'runs': [{'run': 'featurise', 'config': None, 'rep': 1, 'seed': None, 'seeds': seeds, 'cache': None}],
      'processes': len(targets), 'featurise_only': True, 'host': dict(host), 'save_arrays': save_arrays == 'true',
      'ccd_sha256': None if ccd == 'none' else ccd,
  }
  if plan_manifest:
    out['manifest'] = plan_manifest
  # Follow-up 23: the keys eigen_source, launch_by and finish_by, read as in expand(); the follow-up 5 plans have none
  # of them, so their description is unchanged.
  eigen = str(per_platform(plan.get('eigen_source', 'git'), platform)).lower()
  if eigen not in ('git', 'archive'):
    raise SystemExit(f'plan: eigen_source must be git or archive, not {eigen!r}')
  if eigen == 'archive':
    out['eigen_source'] = 'archive'
  for key in ('launch_by', 'finish_by'):
    if key in plan:
      if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(plan[key])):
        raise SystemExit(f'plan: {key} must be a date YYYY-MM-DD, not {plan[key]!r}')
      out[key] = str(plan[key])
  return out


def run_featurise(desc, args, log):
  """Runs harness/featurise_only.py once per target, in a fresh process; one plan_runs.jsonl line per target."""
  out = REPO / 'results' / 'af3' / args.session / 'featurise'
  failed = 0
  for i, target in enumerate(desc['targets'], 1):
    cmd = [str(AF3_PY), str(REPO / 'harness' / 'featurise_only.py'), '--manifest', desc.get('manifest', args.manifest),
           '--targets', target, '--seeds', ','.join(map(str, desc['seeds'])), '--out', str(out)]
    if desc['save_arrays']:
      cmd.append('--save_arrays')
    print(f'>> [{i}/{len(desc["targets"])}] featurise {target}: seeds {desc["seeds"]}', flush=True)
    start = datetime.datetime.now(datetime.timezone.utc)
    try:
      rc, timed_out = subprocess.run(cmd, cwd=REPO, timeout=desc['run_timeout_min'] * 60).returncode, False
    except subprocess.TimeoutExpired:
      rc, timed_out = 124, True
    failed += rc != 0
    with open(log, 'a') as f:
      f.write(json.dumps({'run': 'featurise', 'target': target, 'seeds': desc['seeds'],
                          'start_utc': start.isoformat(timespec='seconds'),
                          'seconds': round((datetime.datetime.now(datetime.timezone.utc) - start).total_seconds(), 1),
                          'exit_code': rc, 'timed_out': timed_out, 'session': f'{args.session}/featurise'}) + '\n')
    if args.upload_uri:
      upload(log.parent, args.upload_uri.rstrip('/'))
  print(f'>> Plan done: {len(desc["targets"]) - failed}/{len(desc["targets"])} targets featurised', flush=True)
  return 1 if failed else 0


AF3_PY = REPO / 'third_party' / 'alphafold3' / '.venv' / 'bin' / 'python'


def installed_libtpu():
  out = subprocess.run([str(AF3_PY), '-c', "import importlib.metadata as m; print(m.version('libtpu'))"],
                       capture_output=True, text=True)
  return out.stdout.strip() if out.returncode == 0 else None


def ensure_libtpu(version):
  """Makes libtpu VERSION the installed one (cloud/vm_tpu_stack.sh --switch); True on success."""
  have = installed_libtpu()
  if have == version:
    print(f'>> libtpu {version} is installed', flush=True)
    return True
  print(f'>> switching libtpu {have} -> {version}', flush=True)
  env = dict(os.environ, PY=str(AF3_PY), LIBTPU_VERSION=version,
             PATH=f'{pathlib.Path.home() / ".local" / "bin"}:{os.environ.get("PATH", "")}')
  rc = subprocess.run(['bash', str(REPO / 'cloud' / 'vm_tpu_stack.sh'), '--switch'], cwd=REPO, env=env).returncode
  return rc == 0 and installed_libtpu() == version


def stopped_processes(session_dir, run_name):
  """Exit code, failure and its detail of each process of one harness run (its runs.jsonl)."""
  path = session_dir / run_name / 'runs.jsonl'
  records = [json.loads(l) for l in path.read_text().splitlines()] if path.is_file() else []
  return [{k: r.get(k) for k in ('pdb_id', 'exit_code', 'timed_out', 'failure', 'failure_detail', 'wall_seconds',
                                 'padded_bucket')} for r in records]


def apply_stop_rule(log, session_dir, desc, i, rc):
  """After run i (1-based) of a stop_rule plan exited rc != 0: logs the later runs as not run, writes
  stop_rule.json. Returns the stop record."""
  run = desc['runs'][i - 1]
  completed = [r for r in desc['runs'][:i - 1]]
  skipped = desc['runs'][i:]
  stop = {'rule': desc['stop_rule'], 'stopped_at_run': run['run'], 'stopped_at_bucket': run.get('buckets'),
          'harness_exit_code': rc, 'processes': stopped_processes(session_dir, run['run']),
          'last_completed_run': completed[-1]['run'] if completed else None,
          'last_completed_bucket': completed[-1].get('buckets') if completed else None,
          'not_run': [r['run'] for r in skipped],
          'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
  with open(log, 'a') as f:
    for r in skipped:
      f.write(json.dumps(dict(r, harness_exit_code=None, not_run='stop rule', stopped_by=run['run'])) + '\n')
  (session_dir / 'stop_rule.json').write_text(json.dumps(stop, indent=2) + '\n')
  return stop


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--plan', required=True)
  ap.add_argument('--platform', required=True, choices=PLATFORMS)
  ap.add_argument('--manifest', default='inputs/manifest.csv')
  ap.add_argument('--describe', action='store_true', help='print the expanded plan as JSON')
  ap.add_argument('--session', help='results/af3/<session>/ holds every run of this plan')
  ap.add_argument('--model_dir', default='~/af3_weights')
  ap.add_argument('--upload_uri', help='gs:// folder of this session in the results bucket')
  args = ap.parse_args()

  desc = expand(REPO / args.plan, args.platform, REPO / args.manifest)
  desc['plan'] = args.plan
  if args.describe:
    print(json.dumps(desc, indent=2))
    return
  if not args.session or not re.fullmatch(r'[A-Za-z0-9_.-]+', args.session):
    raise SystemExit('--session NAME (letters, digits, _ . -) is required to run')

  log = REPO / 'results' / 'af3' / args.session / 'plan_runs.jsonl'
  log.parent.mkdir(parents=True, exist_ok=True)
  if desc.get('featurise_only'):
    sys.exit(run_featurise(desc, args, log))
  failed, current = 0, None
  for i, run in enumerate(desc['runs'], 1):
    if run.get('libtpu') and run['libtpu'] != current:
      if not ensure_libtpu(run['libtpu']):
        with open(log, 'a') as f:
          f.write(json.dumps({'libtpu_switch': run['libtpu'], 'ok': False, 'installed': installed_libtpu(),
                              'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')})
                  + '\n')
        print(f'!! could not make libtpu {run["libtpu"]} the installed version; stopping the plan', flush=True)
        if args.upload_uri:
          upload(log.parent, args.upload_uri.rstrip('/'))
        sys.exit(5)
      current = run['libtpu']
    cache_name = f'{args.session}_{run["run"].split("_rep")[0].split("_seed")[0]}'
    cmd = [sys.executable, str(REPO / 'harness' / 'run_af3.py'),
           '--config', run['config'], '--targets', ','.join(desc['targets']),
           '--seeds', str(run['seed']), '--session', f'{args.session}/{run["run"]}',
           '--label', desc['label'], '--manifest', desc.get('manifest', args.manifest), '--model_dir', args.model_dir,
           '--timeout_min', str(desc['run_timeout_min']), '--order', 'tokens',
           '--entry', '--log_compiles']
    if run['cache'] == 'warm':
      cmd += ['--compile_cache', f'warm:{cache_name}']
    else:
      cmd += ['--compile_cache', 'fresh']
      if run['save_cache']:
        cmd += ['--save_fresh_cache', cache_name]
    if desc['num_recycles'] is not None:
      cmd += ['--num_recycles', str(desc['num_recycles'])]
    if desc['num_diffusion_samples'] is not None:
      cmd += ['--num_diffusion_samples', str(desc['num_diffusion_samples'])]
    if run.get('buckets'):
      cmd += ['--buckets', str(run['buckets'])]
    if desc.get('save_embeddings'):
      cmd += ['--save_embeddings']
    if desc.get('seeds_beyond_input'):
      cmd += ['--seeds_beyond_input']
    if desc.get('cache_env'):
      cmd += ['--cache_env', desc['cache_env']]
    if args.upload_uri:
      cmd += ['--upload_uri', f'{args.upload_uri.rstrip("/")}/{run["run"]}']
    print(f'>> [{i}/{len(desc["runs"])}] {run["run"]}: {len(desc["targets"])} targets', flush=True)
    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    rc = subprocess.run(cmd, cwd=REPO).returncode
    stopping = rc != 0 and desc.get('stop_rule') == 'first_failure'
    failed += rc != 0 and not stopping
    entry = dict(run, start_utc=start, harness_exit_code=rc, session=f'{args.session}/{run["run"]}')
    if stopping:
      entry.update(stop_rule='stopped here', processes=stopped_processes(log.parent, run['run']))
    with open(log, 'a') as f:
      f.write(json.dumps(entry) + '\n')
    if stopping:
      stop = apply_stop_rule(log, log.parent, desc, i, rc)
      causes = '; '.join(f'{p["pdb_id"]}: exit {p["exit_code"]}, {p["failure"]} ({p["failure_detail"]})'
                         for p in stop['processes']) or 'no process record'
      print(f'>> Stop rule: {run["run"]} did not complete ({causes}); last completed: '
            f'{stop["last_completed_run"] or "none"}; not run: {len(stop["not_run"])} run(s)', flush=True)
    if args.upload_uri:
      upload(log.parent, args.upload_uri.rstrip('/'))
    if stopping:
      print(f'>> Plan done under the stop rule: {i - 1} run(s) completed, stopped at {run["run"]}', flush=True)
      sys.exit(0)
  print(f'>> Plan done: {len(desc["runs"]) - failed}/{len(desc["runs"])} harness runs exited 0',
        flush=True)
  sys.exit(1 if failed else 0)


if __name__ == '__main__':
  main()
