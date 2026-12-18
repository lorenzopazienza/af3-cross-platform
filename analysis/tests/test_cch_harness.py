"""Follow-up 31 (label cch): the plan keys cache_env, cache_share and warm_from_cache in harness/run_af3.py,
harness/run_plan.py, cloud/vm_af3_job.sh and cloud/af3_run.sh. Without the keys the setup and the harness call
AlphaFold3 exactly as before: run_plan.py and vm_af3_job.sh run for real in a temporary root, with stand-ins for
harness/run_af3.py, cloud/vm_af3_setup.sh and gcloud that log their calls, and the calls of a registered plan are
compared with those the code of commit 97cf088 made (written out below). With the keys the calls change only as the
specification row says. No cloud command."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'harness'))
import run_af3  # noqa: E402
import run_plan  # noqa: E402

PLANS = REPO / 'harness' / 'plans'
MANIFEST = REPO / 'inputs' / 'manifest.csv'
KEYS = ('cache_env', 'cache_share', 'warm_from_cache')
URI = 'gs://bucket-x/jax_cache_share/cch_gb'


# ---------------------------------------------------------------- harness/run_af3.py

@pytest.mark.parametrize('cache, env, want', [
    ('fresh', None, run_af3.CACHE_ENV), ('warm:s_l4_xla', None, run_af3.CACHE_ENV), ('none', None, {}),
    ('fresh', 'default', {}), ('warm:s_l4_xla', 'default', {}),
])
def test_cache_env_default_drops_only_the_environment_variable(cache, env, want):
  assert run_af3.cache_extra_env(cache, env) == want


def test_run_af3_records_the_option_only_when_given():
  t = (REPO / 'harness' / 'run_af3.py').read_text()
  assert "extra_env.update(cache_extra_env(args.compile_cache, args.cache_env))" in t
  assert "**({'cache_env': args.cache_env} if args.cache_env else {})" in t
  assert "if k != 'cache_env' or v}" in t


# ---------------------------------------------------------------- harness/run_plan.py: descriptions

def test_no_registered_plan_carries_the_keys():
  for p in sorted(PLANS.rglob('*.yaml')):
    if p.parent.name == 'cch':
      continue
    text = p.read_text()
    assert not any(f'\n{k}:' in text for k in KEYS), p


def describe(path, platform='l4'):
  return run_plan.expand(path, platform, MANIFEST)


def test_the_cch_plans_describe_as_the_row_says():
  d = {p.stem: describe(p) for p in sorted((PLANS / 'cch').glob('*.yaml'))}
  assert sorted(d) == ['cch_ga_01', 'cch_gb1_01', 'cch_gb2_01', 'cch_gda_01', 'cch_gdb1_01', 'cch_gdb2_01',
                       'cch_gs1_01', 'cch_gs2_01']
  for name in ('cch_ga_01', 'cch_gda_01'):
    assert d[name]['cache_env'] == 'default' and 'cache_share' not in d[name]
    assert [r['run'].split('_seed')[1] for r in d[name]['runs']] == ['1_fresh', '1_warm']
    assert d[name]['processes'] == 20 and d[name]['seeds'] == [1]
  for w, r, cfg, prefix in (('cch_gb1_01', 'cch_gb2_01', 'l4_xla', 'cch_gb'),
                            ('cch_gdb1_01', 'cch_gdb2_01', 'l4_xla_det', 'cch_gdb'),
                            ('cch_gs1_01', 'cch_gs2_01', 'l4_xla', 'cch_smoke')):
    uri = f'gs://af2-tpu-benchmark-af3-results/jax_cache_share/{prefix}'
    assert d[w]['cache_share'] == {'mode': 'write', 'uri': uri, 'config': cfg} and 'cache_env' not in d[w]
    assert [x['run'] for x in d[w]['runs']] == [f'{cfg}_rep1_seed1_fresh', f'{cfg}_seed1_warm']
    assert d[w]['runs'][0]['save_cache'] is True
    assert d[r]['cache_share'] == {'mode': 'read', 'uri': uri, 'config': cfg} and d[r]['warm_from_cache'] is True
    assert d[r]['runs'] == [{'run': f'{cfg}_seed1_warm', 'config': cfg, 'rep': None, 'seed': 1, 'cache': 'warm',
                             'save_cache': False, 'libtpu': None, 'source_run': None, 'cache_from': 'cache_share'}]
    assert d[r]['targets'] == d[w]['targets'] and d[r]['processes'] == len(d[w]['targets'])
  assert d['cch_gs1_01']['targets'] == ['2PV7'] and d['cch_gb1_01']['processes'] == 20
  # test_memlimit_plans.py skips the folder cch, because the two smoke plans name the smoke manifest. The plans of
  # parts A and B get none of the keys that test looks for, and only the smoke plans get the manifest.
  for name, desc in d.items():
    assert not {'buckets', 'stop_rule', 'save_embeddings'} & set(desc)
    assert not any('buckets' in r for r in desc['runs'])
    assert ('manifest' in desc) == name.startswith('cch_gs')


BASE = ('label: cch\nweights: gcs\nconfigs:\n  l4: l4_xla\ntargets:\n  default: [7U3J]\nseeds: [1]\nfresh_reps: 1\n'
        'warm_rerun_seed: 1\ndeadline_min:\n  l4: 60\n')


@pytest.mark.parametrize('extra, msg', [
    ('cache_env: none\n', 'cache_env takes the value default'),
    ('cache_share: write\n', 'cache_share is a mapping with exactly mode and uri'),
    (f'cache_share:\n  mode: copy\n  uri: {URI}\n', 'mode must be write or read'),
    ('cache_share:\n  mode: write\n  uri: /tmp/cache\n', 'uri must be gs://BUCKET/PREFIX'),
    ('cache_share:\n  mode: write\n  uri: gs://bucket-x\n', 'uri must be gs://BUCKET/PREFIX'),
    (f'cache_env: default\ncache_share:\n  mode: write\n  uri: {URI}\n', 'cache_env and cache_share together'),
    (f'cache_share:\n  mode: read\n  uri: {URI}\n', 'cache_share read without warm_from_cache'),
    ('warm_from_cache: true\n', 'warm_from_cache without cache_share read'),
    (f'warm_from_cache: true\ncache_share:\n  mode: write\n  uri: {URI}\n', 'warm_from_cache without cache_share read'),
    ('warm_from_cache: maybe\n', 'warm_from_cache must be true or false'),
    ('cache_env: default\nwarm_reruns: 2\n', 'warm_reruns 2'),
])
def test_combinations_outside_the_row_are_refused(tmp_path, extra, msg):
  p = tmp_path / 'plan.yaml'
  p.write_text(BASE + extra)
  with pytest.raises(SystemExit, match=msg):
    describe(p)


@pytest.mark.parametrize('text, msg', [
    (BASE.replace('warm_rerun_seed: 1\n', 'warm_rerun_seed: none\n') + f'cache_share:\n  mode: write\n  uri: {URI}\n',
     'without warm_rerun_seed'),
    (BASE.replace('seeds: [1]', 'seeds: [1, 2]') + f'cache_share:\n  mode: read\n  uri: {URI}\nwarm_from_cache: true\n',
     'warm_rerun_seed as the only seed'),
    (BASE.replace('l4: l4_xla\n', 'l4: [l4_xla, l4_xla_det]\n') + 'cache_env: default\n', '2 configurations'),
    (BASE.replace('fresh_reps: 1', 'fresh_reps: 2') + 'cache_env: default\n', 'fresh_reps 2'),
])
def test_the_design_of_each_key_is_enforced(tmp_path, text, msg):
  p = tmp_path / 'plan.yaml'
  p.write_text(text)
  with pytest.raises(SystemExit, match=msg):
    describe(p)


def test_featurise_only_plans_take_none_of_the_keys(tmp_path):
  src = next(iter(sorted((PLANS / 'feat').glob('*.yaml'))), None)
  if src is None:
    pytest.skip('no featurise_only plan')
  p = tmp_path / 'plan.yaml'
  p.write_text(src.read_text() + '\ncache_env: default\n')
  with pytest.raises(SystemExit, match='not for featurise_only plans'):
    run_plan.expand(p, 'cpu', MANIFEST)


# ---------------------------------------------------------------- harness/run_plan.py: the harness calls

STUB_GUARD = ('import json as _j, os as _o, sys as _s\n'
              'if __name__ == "__main__":\n'
              '  open(_o.environ["CALLS"], "a").write(_j.dumps(_s.argv[1:]) + "\\n")\n'
              '  _s.exit(0)\n')


def plan_root(tmp_path):
  r = tmp_path / 'root'
  (r / 'harness').mkdir(parents=True)
  shutil.copy(REPO / 'harness' / 'run_plan.py', r / 'harness' / 'run_plan.py')
  shutil.copy(REPO / 'harness' / 'tpu_runtime.py', r / 'harness' / 'tpu_runtime.py')
  (r / 'harness' / 'run_af3.py').write_text(STUB_GUARD + (REPO / 'harness' / 'run_af3.py').read_text())
  (r / 'inputs').mkdir()
  shutil.copy(MANIFEST, r / 'inputs' / 'manifest.csv')
  return r


def harness_calls(tmp_path, plan_rel, session='S'):
  r = plan_root(tmp_path)
  (r / plan_rel).parent.mkdir(parents=True, exist_ok=True)
  shutil.copy(REPO / plan_rel, r / plan_rel)
  calls = tmp_path / 'calls.txt'
  calls.write_text('')
  env = dict(os.environ, CALLS=str(calls))
  p = subprocess.run([sys.executable, str(r / 'harness' / 'run_plan.py'), '--plan', plan_rel, '--platform', 'l4',
                      '--session', session, '--model_dir', '/w'], capture_output=True, text=True, env=env, cwd=r)
  assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
  return [json.loads(l) for l in calls.read_text().splitlines()]


COMMON = ['--label', 'main', '--manifest', 'inputs/manifest.csv', '--model_dir', '/w', '--timeout_min', '180.0',
          '--order', 'tokens', '--entry', '--log_compiles']
# The harness calls of harness/plans/main/main_g_01.yaml under the run_plan.py of commit 97cf088 (session S).
MAIN_G_01_AT_97CF088 = [
    ['--config', 'l4_xla', '--targets', '{T}', '--seeds', '1', '--session', 'S/l4_xla_rep1_seed1_fresh'] + COMMON
    + ['--compile_cache', 'fresh', '--save_fresh_cache', 'S_l4_xla'],
]


def test_without_the_keys_the_harness_calls_are_those_of_97cf088(tmp_path):
  calls = harness_calls(tmp_path, 'harness/plans/main/main_g_01.yaml')
  d = describe(PLANS / 'main' / 'main_g_01.yaml')
  t = ','.join(d['targets'])
  assert calls[:1] == [[x.replace('{T}', t) for x in c] for c in MAIN_G_01_AT_97CF088]
  assert len(calls) == len(d['runs']) and not any('--cache_env' in c for c in calls)


def test_cache_env_adds_the_option_to_every_harness_call_and_nothing_else(tmp_path):
  calls = harness_calls(tmp_path, 'harness/plans/cch/cch_ga_01.yaml')
  assert [c[-2:] for c in calls] == [['--cache_env', 'default']] * 2
  assert calls[0][calls[0].index('--compile_cache'):-2] == ['--compile_cache', 'fresh', '--save_fresh_cache',
                                                             'S_l4_xla']
  assert calls[1][calls[1].index('--compile_cache'):-2] == ['--compile_cache', 'warm:S_l4_xla']


def test_warm_from_cache_runs_one_warm_harness_call_from_the_session_folder(tmp_path):
  calls = harness_calls(tmp_path, 'harness/plans/cch/cch_gb2_01.yaml', session='R')
  assert len(calls) == 1 and calls[0][calls[0].index('--session') + 1] == 'R/l4_xla_seed1_warm'
  assert calls[0][calls[0].index('--compile_cache'):] == ['--compile_cache', 'warm:R_l4_xla']
  assert '--save_fresh_cache' not in calls[0] and '--cache_env' not in calls[0]


def test_cache_share_write_leaves_the_harness_calls_of_a_plan_without_it(tmp_path):
  calls = harness_calls(tmp_path, 'harness/plans/cch/cch_gb1_01.yaml')
  assert [c[c.index('--compile_cache'):] for c in calls] == [['--compile_cache', 'fresh', '--save_fresh_cache',
                                                               'S_l4_xla'], ['--compile_cache', 'warm:S_l4_xla']]


# ---------------------------------------------------------------- cloud/vm_af3_job.sh

GCLOUD = r'''#!/bin/bash
echo "gcloud $*" >> "$CALLS"
if [ "$1 $2" = "storage ls" ]; then [ -n "${STUB_LS:-}" ] && echo "$STUB_LS"; exit 0; fi
if [ "$1 $2" = "storage rsync" ]; then
  src="${@: -2:1}"; dst="${@: -1}"
  case "$src" in gs://*)
    [ "${STUB_RSYNC_RC:-0}" = 0 ] || exit "$STUB_RSYNC_RC"
    for f in ${STUB_FOLDERS:-W_l4_xla}; do mkdir -p "$dst/$f/7U3J"; printf 'abcdef' > "$dst/$f/7U3J/jit_apply_fn-k-cache"; done ;;
  esac
  exit "${STUB_RSYNC_RC:-0}"
fi
exit 0
'''
SETUP = '#!/bin/bash\necho "vm_af3_setup.sh $*" >> "$CALLS"\nexit "${STUB_SETUP_RC:-0}"\n'
PLAN = ('import os, sys\n'
        'open(os.environ["CALLS"], "a").write("run_plan.py " + " ".join(sys.argv[1:]) + "\\n")\n'
        'root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n'
        'warm = [d for d in os.listdir(os.path.join(root, "data", "jax_cache"))] '
        'if os.path.isdir(os.path.join(root, "data", "jax_cache")) else []\n'
        'open(os.environ["CALLS"], "a").write("cache at plan start: " + " ".join(sorted(warm)) + "\\n")\n'
        'if os.environ.get("STUB_SAVE"):\n'
        '  d = os.path.join(root, "data", "jax_cache", os.environ["SESSION"] + "_l4_xla", "7U3J")\n'
        '  os.makedirs(d, exist_ok=True)\n'
        '  open(os.path.join(d, "jit_apply_fn-k-cache"), "w").write("0123456789")\n'
        'sys.exit(int(os.environ.get("STUB_PLAN_RC", "0")))\n')


def job(tmp_path, **extra):
  r = tmp_path / 'root'
  (r / 'cloud').mkdir(parents=True)
  shutil.copy(REPO / 'cloud' / 'vm_af3_job.sh', r / 'cloud' / 'vm_af3_job.sh')
  (r / 'cloud' / 'vm_af3_setup.sh').write_text(SETUP)
  (r / 'harness').mkdir()
  (r / 'harness' / 'run_plan.py').write_text(PLAN)
  b = tmp_path / 'bin'
  b.mkdir()
  (b / 'gcloud').write_text(GCLOUD)
  (b / 'gcloud').chmod(0o755)
  calls = tmp_path / 'calls.txt'
  calls.write_text('')
  out = r / 'results' / 'af3' / 'SESS'
  env = {'PATH': f'{b}:/usr/bin:/bin:{pathlib.Path(sys.executable).parent}', 'HOME': str(tmp_path), 'CALLS': str(calls),
         'PLATFORM': 'l4', 'PLAN': 'harness/plans/x.yaml', 'WEIGHTS': 'gcs', 'TARGETS': '7U3J', 'SESSION': 'SESS',
         'RESULTS_URI': 'gs://res/af3/SESS'}
  env.update(extra)
  p = subprocess.run(['bash', str(r / 'cloud' / 'vm_af3_job.sh'), str(out)], capture_output=True, text=True, env=env,
                     cwd=tmp_path)
  lines = [l.replace(str(r), '<root>') for l in calls.read_text().splitlines()]
  return p, lines, out, r


# The calls of cloud/vm_af3_job.sh of commit 97cf088 (setup, the plan, the final upload), with these stand-ins.
JOB_AT_97CF088 = [
    'vm_af3_setup.sh <root>/results/af3/SESS',
    'run_plan.py --plan harness/plans/x.yaml --platform l4 --session SESS --model_dir HOME/af3_weights_run '
    '--upload_uri gs://res/af3/SESS',
    'cache at plan start: ',
    "gcloud storage rsync --recursive --exclude=.*/work/input_seeds\\.json$ <root>/results/af3/SESS gs://res/af3/SESS",
]


def norm(lines, tmp_path):
  return [l.replace(str(tmp_path), 'HOME') for l in lines]


def test_without_cache_share_the_job_calls_are_those_of_97cf088(tmp_path):
  p, lines, out, _ = job(tmp_path)
  assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
  assert norm(lines, tmp_path) == JOB_AT_97CF088
  assert not (out / 'cache_share.json').exists() and 'shared cache' not in p.stdout


def test_without_cache_share_a_failed_setup_is_as_before(tmp_path):
  p, lines, out, _ = job(tmp_path, STUB_SETUP_RC='4')
  assert p.returncode == 4
  assert norm(lines, tmp_path) == [JOB_AT_97CF088[0], JOB_AT_97CF088[3]]


def test_write_uploads_the_cache_after_the_plan_and_records_it(tmp_path):
  p, lines, out, r = job(tmp_path, CACHE_SHARE_MODE='write', CACHE_SHARE_URI=URI, CACHE_SHARE_CONFIG='l4_xla',
                         STUB_SAVE='1')
  assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
  n = norm(lines, tmp_path)
  assert n[:3] == JOB_AT_97CF088[:3]
  assert n[3:] == [f'gcloud storage ls {URI}/', f'gcloud storage rsync --recursive <root>/data/jax_cache {URI}',
                   JOB_AT_97CF088[3]]
  j = json.loads((out / 'cache_share.json').read_text())
  assert (j['mode'], j['uri'], j['rsync_exit_code'], j['folder'], j['files'], j['bytes']) == \
      ('write', URI, 0, 'SESS_l4_xla', 1, 10)
  assert j['targets'] == {'7U3J': {'files': 1, 'bytes': 10}} and j['note'] is None


def test_write_refuses_a_prefix_that_holds_objects(tmp_path):
  p, lines, out, _ = job(tmp_path, CACHE_SHARE_MODE='write', CACHE_SHARE_URI=URI, CACHE_SHARE_CONFIG='l4_xla',
                         STUB_SAVE='1', STUB_LS=f'{URI}/old/')
  assert p.returncode == 7
  assert not any(l.startswith(f'gcloud storage rsync --recursive <root>/data/jax_cache') for l in lines)
  assert 'already holds objects' in json.loads((out / 'cache_share.json').read_text())['note']


def test_write_reports_a_failed_upload_with_exit_7(tmp_path):
  p, lines, out, _ = job(tmp_path, CACHE_SHARE_MODE='write', CACHE_SHARE_URI=URI, CACHE_SHARE_CONFIG='l4_xla',
                         STUB_SAVE='1', STUB_RSYNC_RC='1')
  assert p.returncode == 7 and json.loads((out / 'cache_share.json').read_text())['rsync_exit_code'] == 1


def test_write_keeps_a_failed_plan_s_exit_code(tmp_path):
  p, lines, out, _ = job(tmp_path, CACHE_SHARE_MODE='write', CACHE_SHARE_URI=URI, CACHE_SHARE_CONFIG='l4_xla',
                         STUB_SAVE='1', STUB_PLAN_RC='1')
  assert p.returncode == 1 and (out / 'cache_share.json').exists()


def test_read_downloads_the_one_folder_into_the_session_cache_before_the_setup(tmp_path):
  p, lines, out, r = job(tmp_path, CACHE_SHARE_MODE='read', CACHE_SHARE_URI=URI, CACHE_SHARE_CONFIG='l4_xla')
  assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
  n = norm(lines, tmp_path)
  assert n == [f'gcloud storage rsync --recursive {URI} <root>/data/jax_cache_share', JOB_AT_97CF088[0],
               JOB_AT_97CF088[1], 'cache at plan start: SESS_l4_xla', JOB_AT_97CF088[3]]
  assert (r / 'data' / 'jax_cache' / 'SESS_l4_xla' / '7U3J' / 'jit_apply_fn-k-cache').read_text() == 'abcdef'
  assert not (r / 'data' / 'jax_cache_share').exists()
  j = json.loads((out / 'cache_share.json').read_text())
  assert (j['mode'], j['folder'], j['files'], j['bytes'], j['rsync_exit_code']) == ('read', 'W_l4_xla', 1, 6, 0)


@pytest.mark.parametrize('extra, why', [
    ({'STUB_FOLDERS': 'W1_l4_xla W2_l4_xla'}, '2 entries'),
    ({'STUB_FOLDERS': ' '}, '0 entries'),
    ({'STUB_RSYNC_RC': '1'}, 'rsync exit 1'),
])
def test_read_stops_before_any_run_without_exactly_one_folder(tmp_path, extra, why):
  p, lines, out, _ = job(tmp_path, CACHE_SHARE_MODE='read', CACHE_SHARE_URI=URI, CACHE_SHARE_CONFIG='l4_xla', **extra)
  assert p.returncode == 6
  assert not any(l.startswith(('run_plan.py', 'vm_af3_setup.sh')) for l in lines)
  assert lines[-1].startswith('gcloud storage rsync --recursive --exclude')
  # Not the setup failure's words, so prep_retry_arm.sh stops for a check by hand instead of relaunching it unchanged.
  assert 'no AlphaFold3 run started' not in p.stdout and 'check it by hand' in p.stdout
  assert why in json.loads((out / 'cache_share.json').read_text())['note']


# ---------------------------------------------------------------- cloud/af3_run.sh

def test_af3_run_takes_the_shared_cache_only_from_the_plan():
  t = (REPO / 'cloud' / 'af3_run.sh').read_text()
  assert "CACHE_SHARE_MODE=$(jget \".get('cache_share', {}).get('mode', '')\")" in t
  assert 'record CACHE_SHARE "$CACHE_SHARE_MODE,$CACHE_SHARE_URI,$CACHE_SHARE_CONFIG"' in t
  assert ('${CACHE_SHARE_MODE:+ CACHE_SHARE_MODE=$CACHE_SHARE_MODE CACHE_SHARE_URI=$CACHE_SHARE_URI '
          'CACHE_SHARE_CONFIG=$CACHE_SHARE_CONFIG}') in t
  env = {'PATH': f'/usr/bin:/bin:{pathlib.Path(sys.executable).parent}', 'HOME': os.environ.get('HOME', '/tmp'),
         'CACHE_SHARE_MODE': 'read', 'PLAN': 'harness/plans/cch/cch_gb2_01.yaml', 'PLATFORM': 'l4'}
  p = subprocess.run(['bash', str(REPO / 'cloud' / 'af3_run.sh')], capture_output=True, text=True, cwd=REPO, env=env)
  assert p.returncode != 0 and 'is set in this shell' in (p.stdout + p.stderr), p.stdout + p.stderr


def test_af3_run_without_the_key_starts_the_job_as_before():
  # Every variable added to the job's environment is empty without the key, so the start line is the one of 97cf088.
  t = (REPO / 'cloud' / 'af3_run.sh').read_text()
  line = next(l for l in t.splitlines() if l.strip().startswith('"PLATFORM=$PLATFORM PLAN=$PLAN'))
  before = ('"PLATFORM=$PLATFORM PLAN=$PLAN WEIGHTS=$WEIGHTS TARGETS=$TARGETS SESSION=$SESSION '
            'RESULTS_URI=$RESULTS_SESSION_URI LIBTPU_VERSION=$LIBTPU_VERSION${PLAN_CCD:+ CCD_SHA256=$PLAN_CCD}'
            '${STACK_SPEC:+ STACK=$STACK_SPEC}${EIGEN_SOURCE:+ EIGEN_SOURCE=$EIGEN_SOURCE}${PIN_UV:+ PIN_UV=$PIN_UV '
            'PIN_PYTHON=$PIN_PYTHON PIN_EXCLUDE_NEWER=$PIN_EXCLUDE_NEWER}')
  assert line.strip().startswith(before)
  assert line.strip()[len(before):] == ('${CACHE_SHARE_MODE:+ CACHE_SHARE_MODE=$CACHE_SHARE_MODE '
                                        'CACHE_SHARE_URI=$CACHE_SHARE_URI CACHE_SHARE_CONFIG=$CACHE_SHARE_CONFIG}" \\')
