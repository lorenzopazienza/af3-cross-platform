"""Follow-up 32 (label f32c): every setting of Cf against the bfloat16 CPU arm C it derives from, as
harness/plans/config_diff_dtp.py does for follow-up 17 (config_diff_fu7_10's functions, imported).

    python3 harness/plans/config_diff_f32c.py [--out harness/plans/config_diff_f32c.md]

Source side, as recorded in C's sessions (follow-up 4, scripts/analysis_runs/cpu60/sessions.txt, and follow-up 26,
scripts/analysis_runs/rcc/sessions.txt, which ran the same arm on new VMs and found it bit-identical). New side, as the
arm will run: its plans (harness/plans/f32c), harness/configs.yaml, harness/run_af3.py and cloud/af3_run.sh's defaults,
with the provisioning of item f (Spot, as follow-ups 4 and 26). Allowed differences (row "Follow-up experiment 32",
item a): the label; the configuration's name and description; the two settings this follow-up adds
(AF3_FU13_BFLOAT16=none and JAX_DEFAULT_MATMUL_PRECISION=highest); the seeds and the repetitions; the per-process
timeout, which item f sets from the size of the single process of each part (that row is compared again without the
timeout, and the entry, log_compiles and order must be the same). The configuration,
the environment and the command are then compared again with both settings removed from both sides ("... without the
follow-up 32 settings"), and those must be the same. Any other difference is DIFFERS and the script exits 1.
"""
import argparse
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'harness' / 'plans'))
import config_diff_fu7_10 as cd  # noqa: E402

CFG = 'config (harness/configs.yaml entry, without its description)'
ENV = 'environment (xla_env)'
CMD = 'run_alphafold command'
TIMEOUT = 'per-process timeout (min), entry, log_compiles, order'
ALLOWED = {'label', 'config name', 'config description', CFG, ENV, CMD, cd.SEEDS, cd.REPS, TIMEOUT}
ADDED = ['AF3_FU13_BFLOAT16', 'JAX_DEFAULT_MATMUL_PRECISION']
PROVISIONING = {'cpu': 'spot'}
ARMS = {'Cf': ('f32c/f32c_cf_*.yaml', 'cpu', 'C')}
SOURCES = {'C': [('cpu60', r'_cpu_cpu60_[0-9a-z]{4}$'), ('rcc', r'_cpu_rcc_c_r2_\d+$')]}


def source_sessions(arm):
  out = []
  for folder, pat in SOURCES[arm]:
    f = REPO / 'scripts' / 'analysis_runs' / folder / 'sessions.txt'
    if not f.is_file():
      continue
    out += [line.split('#')[0].strip() for line in f.read_text().splitlines()
            if re.search(pat, line.split('#')[0].strip())]
  return out


cd.source_sessions = source_sessions     # cd.recorded looks the name up at call time


def strip_env_dict(env):
  return {k: v for k, v in env.items() if k not in ADDED}


def strip_cfg(text):
  c = json.loads(text)
  env = strip_env_dict(c.get('env') or {})
  if env:
    c['env'] = env
  else:
    c.pop('env', None)
  return json.dumps(c, sort_keys=True)


def strip_env(text):
  return json.dumps(strip_env_dict(json.loads(text)), sort_keys=True)


def strip_cmd(text):
  for k in ADDED:
    text = re.sub(rf' {k}=\S+', '', text)
  return text


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--out', default=str(REPO / 'harness' / 'plans' / 'config_diff_f32c.md'))
  args = ap.parse_args()
  cd.PLANNED = PROVISIONING          # cd.planned reads the provisioning of each platform from this name
  L = ['# Follow-up 32: settings of Cf against C (harness/plans/config_diff_f32c.py)', '',
       'Source arm: as recorded in the C sessions of follow-up 4 and follow-up 26. New arm: as its plans, '
       'harness/configs.yaml, harness/run_af3.py and cloud/af3_run.sh resolve them, with the provisioning of item f '
       '(Spot). Allowed differences: the label, the configuration name and description, the two settings this '
       'follow-up adds (' + ', '.join(ADDED) + '), the seeds, the repetitions and the per-process timeout, which '
       'item f sets from the size of the single process of each part. Rows marked "without the follow-up 32 settings" '
       'compare the configuration, the environment and the command again with both settings removed from both sides, '
       'and must be the same; so must the last row, the per-process arguments without the timeout.', '']
  bad = 0
  for arm, (glob, platform, source) in ARMS.items():
    src, n_src = cd.recorded(source, platform)
    one = json.loads(src[cd.STACK][0])
    new, n_new = cd.planned(glob, platform, one)
    # The two settings live in the configuration entry's env, which the CFG row holds; planned() keeps only the
    # XLA_, JAX_ and TF_ names in the xla_env row, so AF3_FU13_BFLOAT16 is not there by construction.
    missing = [k for k in ADDED
               if not all(k in (json.loads(t).get('env') or {}) for t in new.get(CFG, []))]
    rows = [(k, src[k], new.get(k)) for k in src]
    rows += [(f'{CFG}, without the follow-up 32 settings', sorted({strip_cfg(t) for t in src[CFG]}),
              sorted({strip_cfg(t) for t in new.get(CFG, [])})),
             (f'{ENV}, without the follow-up 32 settings', sorted({strip_env(t) for t in src[ENV]}),
              sorted({strip_env(t) for t in new.get(ENV, [])})),
             (f'{CMD}, without the follow-up 32 settings', sorted({strip_cmd(t) for t in src[CMD]}),
              sorted({strip_cmd(t) for t in new.get(CMD, [])})),
             ('entry, log_compiles, order (without the per-process timeout)',
              sorted({json.dumps(json.loads(t)[1:]) for t in src[TIMEOUT]}),
              sorted({json.dumps(json.loads(t)[1:]) for t in new.get(TIMEOUT, [])}))]
    L += [f'## {arm} against {source} ({n_src} source sessions, {n_new} plans)', '',
          'Both settings in every plan\'s environment: ' + ('yes (as intended)' if not missing
                                                            else 'MISSING ' + ', '.join(missing)), '',
          '| setting | source arm (recorded) | new arm (planned) | |', '|---|---|---|---|']
    bad += bool(missing)
    for k, a, b in rows:
      mark = 'same' if a == b else ('intended' if k in ALLOWED else 'DIFFERS')
      bad += mark == 'DIFFERS'
      fmt = lambda v: '<br>'.join(f'`{x}`' for x in v) if v else '(none)'  # noqa: E731
      L.append(f'| {k} | {fmt(a)} | {fmt(b)} | {mark} |')
    L.append('')
  L.append(f'Settings that differ beyond the allowed ones: {bad}')
  pathlib.Path(args.out).write_text('\n'.join(L) + '\n')
  print('\n'.join(L))
  return 1 if bad else 0


if __name__ == '__main__':
  sys.exit(main())
