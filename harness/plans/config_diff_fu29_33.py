"""Follow-ups 29, 30, 31 and 33 (labels pyh, rcd, cch, mlf): every planned setting of each new arm against the recorded settings
of the sessions it repeats or derives from, as harness/plans/config_diff_rcx.py does for follow-up 15
(config_diff_fu7_10's functions, imported). Follow-up 32 has its own script, harness/plans/config_diff_f32c.py.

    python3 harness/plans/config_diff_fu29_33.py --label pyh|rcd|cch|mlf [--out harness/plans/config_diff_<label>.md]

Source side, as recorded in the sessions (launch_record.txt, every fresh harness run's session.json and command), with
the image each session's wrapper log printed (results/af3/.many/*/<part>*.log) on the GPUs, the Eigen source of the
build (eigen.json) and the Python install: the uv release and CPython that job.log prints, and python_install.json
where the session had one. New side, as the arm will run: its plans, harness/configs.yaml, harness/run_af3.py,
cloud/af3_run.sh's defaults, af3_tpu/, the provisioning of each row's item f, the A100 machine type a2-ultragpu-1g
(A100_MACHINE_TYPE at launch), the image the launch sets on the GPUs (IMAGE_PROJECT and IMAGE_FAMILY below) and the
plan key python_install.
  pyh (follow-up 29): Hdp against Hd and Adp against Ad (follow-up 14). Allowed: the label, the provisioning, the image
      family, the uv release and CPython, and the python_install key (item a: the Python install is the one change),
      and the repetitions (Hd and Ad ran r1 and r2 in follow-up 14; Hdp and Adp run r1).
  rcd (follow-up 30): Hfd r2 against Hfd r1 (follow-up 17). Allowed: the label, the repetitions, the provisioning, the
      image family and the python_install key, which fixes the uv release and CPython of the r1 sessions; the uv
      release and CPython themselves must be the same.
  mlf (follow-up 33): V5f, V6f, Gf, GTf, Af and Hf against their float32 sessions of follow-ups 13, 14 and 24.
      Allowed (item a): the label, the seeds, the repetitions, the buckets (one padded size per plan), the per-process
      timeout (4 h, with the entry, log_compiles and order compared again without it), the provisioning, the image
      family, and the uv release and CPython (the release of the day, which no reading uses).
  cch (follow-up 31): Ga, Gb1 and Gb2 against G, and Gda, Gdb1 and Gdb2 against Gd, the main-study sessions
      (results/analysis/main_20261014/sessions_main.txt). Allowed (item a): the label, the seeds and the repetitions
      (seed 1, r1 and w, or w alone on a reading VM, as the main study's warm rerun), the image family (the project
      copy af3-accel-2204-nvidia-580-gtr1 of the Canonical image the main study ran on), the uv release and CPython
      (the release of the day; follow-up 28 measured the change), and the Eigen source (every plan since follow-up 7
      builds from the pinned archive of the commit the main study cloned). For Ga and Gda also the environment and
      the run_alphafold command, which lack JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none (plan key cache_env: default,
      the factor under study); for Gb1, Gb2, Gdb1 and Gdb2 they must be the same. The plan keys cache_share and
      warm_from_cache change no setting of a process and have no row here.
The run_alphafold command is compared with the quotes that harness/run_af3.py puts around an environment value with
spaces (shlex.quote; XLA_FLAGS of h100_xla_det and a100_xla_det holds two flags) removed on both sides, because
config_diff_fu7_10.planned shows the value unquoted (harness/plans/config_diff_hlo.py accepts both forms the same way).
Any other difference is DIFFERS and the script exits 1.
"""
import argparse
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'harness'))
sys.path.insert(0, str(REPO / 'harness' / 'plans'))
import config_diff_fu7_10 as cd  # noqa: E402
import run_plan  # noqa: E402

IMG = 'image (as the wrapper log printed it for each session)'
EIGEN = 'Eigen source of the AlphaFold3 build'
PY_VER = 'uv release and CPython (job.log; the plan key where it is set)'
PY_KEY = 'python_install plan key (python_install.json)'
TIMEOUT = 'per-process timeout (min), entry, log_compiles, order'
NO_TIMEOUT = 'entry, log_compiles, order (without the per-process timeout)'
CMD = 'run_alphafold command'
IMAGE = 'af2-tpu-benchmark/af3-accel-2204-nvidia-580'
A100_MACHINE_TYPE = 'a2-ultragpu-1g'
GPU = ('l4', 'a100', 'h100')
ARCHIVE = 'archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c'
# source arm: [(sessions file, pattern of the session name)]
SOURCES = {
    'Hd': [('scripts/analysis_runs/fu14/sessions.txt', r'_h100_f32_hd_\d+$')],
    'Ad': [('scripts/analysis_runs/fu14/sessions.txt', r'_a100_f32_ad_\d+$')],
    'Hfd': [('scripts/analysis_runs/dtp/sessions.txt', r'_h100_dtp_hfd_\d+$')],
    'V5f': [('scripts/analysis_runs/fu14/sessions.txt', r'_v5e_f32_v5f_\d+$')],
    'V6f': [('scripts/analysis_runs/fu13/sessions.txt', r'_v6e_why_v6f_\d+$')],
    'Gf': [('scripts/analysis_runs/fu13/sessions.txt', r'_l4_why_gf_\d+$')],
    'GTf': [('scripts/analysis_runs/trf/sessions.txt', r'_l4_trf_gtf_\d+$')],
    'Af': [('scripts/analysis_runs/fu14/sessions.txt', r'_a100_f32_af_\d+$')],
    'Hf': [('scripts/analysis_runs/fu14/sessions.txt', r'_h100_f32_hf_\d+$')],
    'G': [('results/analysis/main_20261014/sessions_main.txt', r'_l4_main_g_\d+$')],
    'Gd': [('results/analysis/main_20261014/sessions_main.txt', r'_l4_main_gd_\d+$')],
}
# Follow-up 31: the image family of its plans (item a of its row), and the settings the plan key cache_env changes.
IMAGES = {'cch': 'af2-tpu-benchmark/af3-accel-2204-nvidia-580-gtr1'}
ENV = 'environment (xla_env)'
CACHE_VAR = 'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES'
# label: follow-up, title, provisioning per platform, allowed differences, {new arm: (plans glob, platform, source)}
LABELS = {
    'pyh': (29, 'the Python patch release with xla attention on the H100 and the A100',
            {'h100': 'spot', 'a100': 'spot'}, {'label', cd.REPS, 'provisioning', IMG, PY_VER, PY_KEY},
            {'Hdp': ('pyh/pyh_hdp_*.yaml', 'h100', 'Hd'), 'Adp': ('pyh/pyh_adp_*.yaml', 'a100', 'Ad')}),
    'rcd': (30, 'recompilation of the H100 float32 arm at the default matmul precision',
            {'h100': 'spot'}, {'label', cd.REPS, 'provisioning', IMG, PY_KEY},
            {'Hfd r2': ('rcd/rcd_hfd_r2_*.yaml', 'h100', 'Hfd')}),
    'cch': (31, 'the compilation cache without the environment variable and shared between VMs',
            {'l4': 'standard'}, {'label', cd.SEEDS, cd.REPS, IMG, PY_VER, EIGEN},
            {'Ga': ('cch/cch_ga_01.yaml', 'l4', 'G'), 'Gb1': ('cch/cch_gb1_01.yaml', 'l4', 'G'),
             'Gb2': ('cch/cch_gb2_01.yaml', 'l4', 'G'), 'Gda': ('cch/cch_gda_01.yaml', 'l4', 'Gd'),
             'Gdb1': ('cch/cch_gdb1_01.yaml', 'l4', 'Gd'), 'Gdb2': ('cch/cch_gdb2_01.yaml', 'l4', 'Gd')}),
    'mlf': (33, 'memory limit per chip with the float32 trunk',
            {'v5e': 'standard', 'v6e': 'flex_start', 'l4': 'standard', 'a100': 'spot', 'h100': 'spot'},
            {'label', cd.SEEDS, cd.REPS, 'buckets', TIMEOUT, 'provisioning', IMG, PY_VER},
            {'V5f': ('mlf/mlf_v5f_*.yaml', 'v5e', 'V5f'), 'V6f': ('mlf/mlf_v6f_*.yaml', 'v6e', 'V6f'),
             'Gf': ('mlf/mlf_gf_*.yaml', 'l4', 'Gf'), 'GTf': ('mlf/mlf_gtf_*.yaml', 'l4', 'GTf'),
             'Af': ('mlf/mlf_af_*.yaml', 'a100', 'Af'), 'Hf': ('mlf/mlf_hf_*.yaml', 'h100', 'Hf')}),
}


def source_sessions(arm, repo=REPO):
  out = []
  for path, pat in SOURCES[arm]:
    f = pathlib.Path(repo) / path
    if f.is_file():
      out += [line.split('#')[0].strip() for line in f.read_text().splitlines()
              if re.search(pat, line.split('#')[0].strip())]
  return out


cd.source_sessions = source_sessions     # cd.recorded looks the name up at call time


def image_of(session, many=None):
  """The image the session's VM was created from, as its wrapper log printed it, or None (config_diff_rcx)."""
  many = many or REPO / 'results' / 'af3' / '.many'
  for log in sorted(pathlib.Path(many).glob('*/*.log')):
    text = log.read_text(errors='replace')
    if f'results/af3/{session}/' in text:
      m = re.findall(r'^\s+image (\S+?)(?:,|$)', text, re.M)
      if m:
        return m[-1]
  return None


def eigen_of(session, af3=None):
  f = pathlib.Path(af3 or REPO / 'results' / 'af3') / session / 'eigen.json'
  if not f.is_file():
    return 'git clone of gitlab.com/libeigen/eigen tag 3.4.0 (before follow-up 7)'
  j = json.loads(f.read_text())
  return f'{j.get("source")} {j.get("tag")} commit {j.get("commit")}'


def python_of(session, af3=None):
  """(uv release and CPython, python_install key) of a recorded session: job.log's 'uv X' and 'Using CPython Y', and
  the pins of python_install.json where the session had one, else 'none'."""
  d = pathlib.Path(af3 or REPO / 'results' / 'af3') / session
  t = (d / 'job.log').read_text(errors='replace') if (d / 'job.log').is_file() else ''
  uv = re.search(r'^uv (\d+\.\d+\.\d+)', t, re.M)
  py = re.search(r'Using CPython (\d+\.\d+\.\d+)', t)
  ver = f'uv {uv.group(1) if uv else "?"}, CPython {py.group(1) if py else "?"}'
  pi = d / 'python_install.json'
  if not pi.is_file():
    return ver, 'none'
  j = json.loads(pi.read_text())
  uvp = str(j.get('uv_version') or '').split(' ')[1:2]
  return ver, (f'uv {uvp[0] if uvp else "?"}, CPython {j.get("python_version")}, build requirements before '
               f'{j.get("exclude_newer")}')


def python_planned(glob, platform, repo=REPO):
  """(uv release and CPython, python_install key) of the plans: the key's values, or the release of the day."""
  ver, key = set(), set()
  for p in sorted((pathlib.Path(repo) / 'harness' / 'plans').glob(glob)):
    pi = run_plan.expand(p, platform, pathlib.Path(repo) / 'inputs' / 'manifest.csv').get('python_install')
    if pi:
      ver.add(f'uv {pi["uv"]}, CPython {pi["python"]}')
      key.add(f'uv {pi["uv"]}, CPython {pi["python"]}, build requirements before {pi["exclude_newer"]}')
    else:
      ver.add('the newest uv release and CPython 3.12 of the day (no python_install key)')
      key.add('none')
  return sorted(ver), sorted(key)


def unquote_env(command):
  """The command with the single quotes around environment values removed (NAME='a b' -> NAME=a b)."""
  return re.sub(r"\b([A-Z][A-Z0-9_]*=)'([^']*)'", r'\1\2', command)


def mark(k, a, b, allowed):
  return 'same' if a == b else ('intended' if k in allowed else 'DIFFERS')


def without_cache_env(new, glob, platform, repo=REPO):
  """Follow-up 31: the environment and command of plans with cache_env: default, which harness/run_af3.py runs without
  JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none (cd.planned always adds it). Returns whether the plans carry the key."""
  plans = sorted((pathlib.Path(repo) / 'harness' / 'plans').glob(glob))
  keys = {run_plan.expand(p, platform, pathlib.Path(repo) / 'inputs' / 'manifest.csv').get('cache_env') for p in plans}
  if keys != {'default'}:
    return False
  new[ENV] = sorted(json.dumps({k: v for k, v in json.loads(e).items() if k != CACHE_VAR}, sort_keys=True)
                    for e in new[ENV])
  new[CMD] = sorted(c.replace(f' {CACHE_VAR}=none', '') for c in new[CMD])
  return True


def compare(arm, glob, platform, source, allowed, image=IMAGE):
  """The rows of one arm: [(setting, recorded, planned, mark)] and the number of plans and sessions."""
  src, n_src = cd.recorded(source, platform)
  sessions = source_sessions(source)
  one = json.loads(src[cd.STACK][0])
  new, n_new = cd.planned(glob, platform, one)
  if without_cache_env(new, glob, platform):
    allowed = set(allowed) | {ENV, CMD}
  if platform == 'a100':
    new['machine type'] = [A100_MACHINE_TYPE]
  if platform in GPU:
    imgs = {}
    for s in sessions:
      imgs.setdefault(image_of(s) or 'not in any wrapper log', []).append(s)
    src[IMG] = sorted(f'{k} ({len(v)} sessions)' for k, v in imgs.items())
    new[IMG] = [f'{image} (set at launch)']
    del src['image'], new['image']
  src[EIGEN] = sorted({eigen_of(s) for s in sessions})
  new[EIGEN] = [ARCHIVE]
  py = [python_of(s) for s in sessions]
  src[PY_VER], src[PY_KEY] = sorted({v for v, _ in py}), sorted({k for _, k in py})
  new[PY_VER], new[PY_KEY] = python_planned(glob, platform)
  for side in (src, new):
    if CMD in side:
      side[CMD] = sorted({unquote_env(c) for c in side[CMD]})
  rows = [(k, src[k], new.get(k)) for k in src]
  if TIMEOUT in src:
    rows.append((NO_TIMEOUT, sorted({json.dumps(json.loads(t)[1:]) for t in src[TIMEOUT]}),
                 sorted({json.dumps(json.loads(t)[1:]) for t in new.get(TIMEOUT, [])})))
  if 'buckets' not in src and new.get('buckets'):
    rows.append(('buckets', ['(none: the default bucket sequence)'], new['buckets']))
  return [(k, a, b, mark(k, a, b, allowed)) for k, a, b in rows], n_src, n_new


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--label', required=True, choices=sorted(LABELS))
  ap.add_argument('--out')
  args = ap.parse_args(argv)
  fu, title, prov, allowed, arms = LABELS[args.label]
  image = IMAGES.get(args.label, IMAGE)
  out = pathlib.Path(args.out or REPO / 'harness' / 'plans' / f'config_diff_{args.label}.md')
  cd.PLANNED = prov            # cd.planned reads the provisioning of each platform from this name
  L = [f'# Follow-up {fu}: {title}, settings of each arm against its recorded sessions '
       f'(harness/plans/config_diff_fu29_33.py --label {args.label})', '',
       'Source: as recorded in the sessions, with the image each session\'s wrapper log printed (GPUs), the Eigen '
       'source of its build and its Python install (job.log, python_install.json). New: as the plans, '
       'harness/configs.yaml, harness/run_af3.py and cloud/af3_run.sh resolve them, with the provisioning of item f '
       f'({", ".join(f"{k} {v}" for k, v in prov.items())}), the A100 machine type {A100_MACHINE_TYPE}, the image '
       f'{image} on the GPUs (set at launch) and the plan key python_install. Allowed differences: '
       + ', '.join(sorted(allowed)) + '. Every other row must be the same.'
       + (' For Ga and Gda also the environment and the run_alphafold command (plan key cache_env: default, without '
          f'{CACHE_VAR}=none, the factor under study).' if args.label == 'cch' else ''), '']
  bad = 0
  for arm, (glob, platform, source) in arms.items():
    rows, n_src, n_new = compare(arm, glob, platform, source, allowed, image)
    L += [f'## {arm} against {source} ({n_src} recorded sessions, {n_new} plans)', '',
          '| setting | recorded | planned | |', '|---|---|---|---|']
    for k, a, b, m in rows:
      bad += m == 'DIFFERS'
      fmt = lambda v: '<br>'.join(f'`{x}`' for x in v) if v else '(none)'  # noqa: E731
      L.append(f'| {k} | {fmt(a)} | {fmt(b)} | {m} |')
    L.append('')
  L.append(f'Settings that differ beyond the allowed ones: {bad}')
  out.write_text('\n'.join(L) + '\n')
  print('\n'.join(L))
  return 1 if bad else 0


if __name__ == '__main__':
  sys.exit(main())
