"""Follow-up 28 (label pyv): cloud/vm_af3_setup.sh with the plan's python_install (PIN_UV, PIN_PYTHON,
PIN_EXCLUDE_NEWER) and without it, run for real in a temporary root with stand-ins for sudo, curl, uv, git,
nvidia-smi, AlphaFold3's checkout and the scripts the setup calls; each stand-in logs its call. Without the pins the
calls are those of the setup before follow-up 28; with them uv comes from its versioned installer, uv sync asks for the
CPython patch release with the upload time, the versions are checked (exit 5 otherwise) and python_install.json is
written. cloud/af3_run.sh passes the pins only from the plan. No cloud command."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
PIN = {'PIN_UV': '0.13.0', 'PIN_PYTHON': '3.12.15', 'PIN_EXCLUDE_NEWER': '2026-12-03T17:00:00Z'}

LOGGER = '#!/bin/bash\necho "{name} $* | UV_EXCLUDE_NEWER=${{UV_EXCLUDE_NEWER:-}}" >> "$CALLS"\n'
STUBS = {
    'sudo': '',
    'git': '',
    'nvidia-smi': 'echo "NVIDIA L4, 550.0, 23034 MiB"\n',
    'curl': 'echo "echo uv installer ran"\n',
    'uv': ('case "$1 $2" in\n'
           '  "--version "*) echo "uv ${STUB_UV:-0.13.0} (x86_64-unknown-linux-gnu)" ;;\n'
           '  "pip compile") cat > /dev/null; printf "cmake==4.5.1\\nninja==1.13.2\\n" ;;\n'
           '  "pip freeze") echo "jax==0.0.0" ;;\n'
           'esac\n'),
}
# The venv's Python: a stand-in that reports STUB_PY as platform.python_version() and otherwise runs python3.
VENV_PY = ('#!/bin/bash\n'
           'if [ "$1" = -c ] && [[ "$2" == *platform.python_version* ]]; then echo "${STUB_PY:-3.12.15}"; exit 0; fi\n'
           'if [ "$1" = -c ] && [[ "$2" == *tomllib* ]]; then echo scikit_build_core; echo cmake; exit 0; fi\n'
           'exec python3 "$@"\n')


def root(tmp_path):
  r = tmp_path / 'root'
  (r / 'cloud').mkdir(parents=True)
  shutil.copy(REPO / 'cloud' / 'vm_af3_setup.sh', r / 'cloud' / 'vm_af3_setup.sh')
  (r / 'af3_tpu').mkdir()
  (r / 'af3_tpu' / 'pin.sh').write_text('AF3_TAG=v0\nAF3_COMMIT=abc\nAF3_REPO=https://example.invalid/af3\n')
  (r / 'af3_tpu' / 'apply.sh').write_text('echo "apply $*" >> "$CALLS"\n')
  (r / 'harness').mkdir()
  (r / 'harness' / 'verify_inputs.py').write_text('print("inputs ok")\n')
  for s in ('vm_af3_weights.sh', 'vm_device_check.sh'):
    (r / 'cloud' / s).write_text(f'echo "{s} $*" >> "$CALLS"\n')
  af3 = r / 'third_party' / 'alphafold3'
  (af3 / '.git').mkdir(parents=True)
  (af3 / '.venv' / 'bin').mkdir(parents=True)
  (af3 / '.venv' / 'bin' / 'python').write_text(VENV_PY)
  (af3 / '.venv' / 'bin' / 'build_data').write_text('#!/bin/bash\necho "build_data" >> "$CALLS"\n')
  for f in (af3 / '.venv' / 'bin').iterdir():
    f.chmod(0o755)
  b = tmp_path / 'bin'
  b.mkdir()
  for name, body in STUBS.items():
    (b / name).write_text(LOGGER.format(name=name) + body)
    (b / name).chmod(0o755)
  return r, b


def setup(tmp_path, **env_extra):
  r, b = root(tmp_path)
  calls = tmp_path / 'calls.txt'
  calls.write_text('')
  home = tmp_path / 'home'
  home.mkdir()
  env = {'PATH': f'{b}:/usr/bin:/bin:{pathlib.Path(sys.executable).parent}', 'HOME': str(home), 'CALLS': str(calls),
         'PLATFORM': 'l4', 'WEIGHTS': 'gcs', 'TARGETS': '7U3J'}
  env.update(env_extra)
  p = subprocess.run(['bash', str(r / 'cloud' / 'vm_af3_setup.sh'), str(tmp_path / 'out')], capture_output=True,
                     text=True, env=env, cwd=tmp_path)
  return p, [l for l in calls.read_text().splitlines()], tmp_path / 'out'


def uv_calls(calls):
  return [c for c in calls if c.startswith(('uv ', 'curl '))]


def test_without_the_pins_the_calls_are_those_before_follow_up_28(tmp_path):
  p, calls, out = setup(tmp_path)
  assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
  assert uv_calls(calls) == ['uv --version | UV_EXCLUDE_NEWER=', 'uv sync --frozen --python 3.12 | UV_EXCLUDE_NEWER=',
                             f'uv pip freeze --python {tmp_path}/root/third_party/alphafold3/.venv/bin/python | '
                             'UV_EXCLUDE_NEWER=']
  assert not (out / 'python_install.json').exists() and 'python_install' not in p.stdout
  assert [c.split()[0] for c in calls] == ['sudo', 'sudo', 'uv', 'git', 'apply', 'uv', 'nvidia-smi', 'build_data',
                                           'vm_af3_weights.sh', 'uv', 'vm_device_check.sh']


def test_with_the_pins_uv_python_and_the_upload_time_are_used_checked_and_recorded(tmp_path):
  p, calls, out = setup(tmp_path, **PIN)
  assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
  u = uv_calls(calls)
  assert u[0] == 'curl -LsSf https://astral.sh/uv/0.13.0/install.sh | UV_EXCLUDE_NEWER='
  assert 'uv sync --frozen --python 3.12.15 --managed-python | UV_EXCLUDE_NEWER=2026-12-03T17:00:00Z' in u
  assert any(c.startswith('uv pip compile - --python ') and c.endswith('UV_EXCLUDE_NEWER=2026-12-03T17:00:00Z')
             for c in u)
  assert not any('sync --frozen --python 3.12 |' in c for c in u)
  j = json.loads((out / 'python_install.json').read_text())
  assert (j['uv_pinned'], j['python_pinned'], j['exclude_newer']) == ('0.13.0', '3.12.15', '2026-12-03T17:00:00Z')
  assert j['uv_version'] == 'uv 0.13.0 (x86_64-unknown-linux-gnu)'
  assert j['build_requirements'] == ['cmake==4.5.1', 'ninja==1.13.2'] and len(j['executable_sha256']) == 64
  assert set(j) == {'uv_pinned', 'uv_version', 'python_pinned', 'python_version', 'sys_version', 'executable',
                    'executable_sha256', 'exclude_newer', 'build_requirements'}


@pytest.mark.parametrize('extra, msg', [
    ({'STUB_UV': '0.13.13'}, "uv 0.13.13 is installed, not the plan's 0.13.0"),
    ({'STUB_PY': '3.12.16'}, "the venv's Python is 3.12.16, not the plan's 3.12.15"),
])
def test_a_wrong_uv_or_python_exits_5(tmp_path, extra, msg):
  p, calls, out = setup(tmp_path, **PIN, **extra)
  assert p.returncode == 5 and msg in p.stderr
  assert not (out / 'python_install.json').exists() and 'build_data' not in calls


def test_the_pins_go_together(tmp_path):
  p, calls, _ = setup(tmp_path, PIN_UV='0.13.0')
  assert p.returncode == 5 and 'go together' in p.stderr and not uv_calls(calls)


def test_af3_run_takes_the_pins_only_from_the_plan():
  t = (REPO / 'cloud' / 'af3_run.sh').read_text()
  assert "jget \".get('python_install', {}).get('uv', '')\")" in t
  assert 'record PYTHON_INSTALL "uv==$PIN_UV,python==$PIN_PYTHON,exclude_newer==$PIN_EXCLUDE_NEWER"' in t
  assert '${PIN_UV:+ PIN_UV=$PIN_UV PIN_PYTHON=$PIN_PYTHON PIN_EXCLUDE_NEWER=$PIN_EXCLUDE_NEWER}' in t
  # no gcloud on this PATH: the refusal comes before any cloud command (and af3_run.sh stops without gcloud anyway)
  env = {'PATH': f'/usr/bin:/bin:{pathlib.Path(sys.executable).parent}', 'HOME': os.environ.get('HOME', '/tmp'),
         'PIN_UV': '0.13.0', 'PLAN': 'harness/plans/pyv/pyv_gtp_01.yaml', 'PLATFORM': 'l4'}
  p = subprocess.run(['bash', str(REPO / 'cloud' / 'af3_run.sh')], capture_output=True, text=True, cwd=REPO, env=env)
  assert p.returncode != 0 and 'is set in this shell' in (p.stdout + p.stderr), p.stdout + p.stderr
