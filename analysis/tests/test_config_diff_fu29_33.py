"""harness/plans/config_diff_fu29_33.py (follow-ups 29, 30 and 33) and harness/plans/config_diff_f32c.py (follow-up
32): the helpers on synthetic sessions, the source sessions and plans they read, the allowed differences of each label,
and a full run of each script, which needs the git history of cloud/af3_run.sh (config_diff_fu7_10.recorded runs
`git show COMMIT:cloud/af3_run.sh` in the repository) and the recorded sessions."""
import json
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'harness' / 'plans'))
import config_diff_fu29_33 as cz  # noqa: E402
import config_diff_fu7_10 as cd  # noqa: E402


def test_the_quotes_around_an_environment_value_are_removed_and_nothing_else():
  rec = ("cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS='--xla_gpu_enable_triton_gemm=false "
         "--xla_gpu_deterministic_ops=true' XLA_CLIENT_MEM_FRACTION=0.95 .venv/bin/python x '--model_dir=<model_dir>'")
  shown = ("cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false "
           "--xla_gpu_deterministic_ops=true XLA_CLIENT_MEM_FRACTION=0.95 .venv/bin/python x '--model_dir=<model_dir>'")
  assert cz.unquote_env(rec) == shown and cz.unquote_env(shown) == shown
  assert cz.unquote_env(rec.replace('XLA_CLIENT_MEM_FRACTION=0.95', 'XLA_CLIENT_MEM_FRACTION=0.9')) != shown


def test_the_python_install_of_a_recorded_session(tmp_path):
  d = tmp_path / '20261113T122600Z_h100_f32_hd_01'
  d.mkdir()
  (d / 'job.log').write_text('downloading uv 0.13.8 x86_64-unknown-linux-gnu\nuv 0.13.8 (x86_64-unknown-linux-gnu)\n'
                             'Using CPython 3.12.16\n')
  assert cz.python_of(d.name, tmp_path) == ('uv 0.13.8, CPython 3.12.16', 'none')
  (d / 'python_install.json').write_text(json.dumps({'uv_version': 'uv 0.13.8 (x86_64-unknown-linux-gnu)',
                                                     'python_version': '3.12.15',
                                                     'exclude_newer': '2026-11-13T12:00:00Z'}))
  assert cz.python_of(d.name, tmp_path)[1] == 'uv 0.13.8, CPython 3.12.15, build requirements before 2026-11-13T12:00:00Z'
  assert cz.python_of('absent', tmp_path) == ('uv ?, CPython ?', 'none')


def test_the_python_install_of_the_plans():
  assert cz.python_planned('pyh/pyh_hdp_*.yaml', 'h100') == (
      ['uv 0.13.8, CPython 3.12.15'], ['uv 0.13.8, CPython 3.12.15, build requirements before 2026-11-13T12:00:00Z'])
  assert cz.python_planned('rcd/rcd_hfd_r2_*.yaml', 'h100') == (
      ['uv 0.13.9, CPython 3.12.16'], ['uv 0.13.9, CPython 3.12.16, build requirements before 2026-11-24T09:00:00Z'])
  ver, key = cz.python_planned('mlf/mlf_af_*.yaml', 'a100')
  assert key == ['none'] and ver[0].startswith('the newest uv release')


@pytest.mark.parametrize('arm,n', [('Hd', 5), ('Ad', 5), ('Hfd', 8), ('V5f', 8), ('V6f', 9), ('Gf', 60), ('GTf', 19),
                                   ('Af', 15), ('Hf', 10)])
def test_the_source_sessions(arm, n):
  """The registered sessions of each source arm, r1 only where the arm also ran r2 in a session of its own."""
  s = cz.source_sessions(arm)
  assert len(s) == n and len(set(s)) == n
  assert not any(x.endswith(('_r2', 'r2_01')) or '_r2_' in x for x in s)


@pytest.mark.parametrize('label,n', [('pyh', {'Hdp': 5, 'Adp': 5}), ('rcd', {'Hfd r2': 8}),
                                     ('mlf', {'V5f': 3, 'V6f': 4, 'Gf': 5, 'GTf': 5, 'Af': 9, 'Hf': 9})])
def test_the_plans_of_each_label(label, n):
  arms = cz.LABELS[label][4]
  assert {a: len(list((REPO / 'harness' / 'plans').glob(g))) for a, (g, _, _) in arms.items()} == n


def test_the_allowed_differences_follow_item_a_of_each_row():
  pyh, rcd, mlf = (cz.LABELS[x][3] for x in ('pyh', 'rcd', 'mlf'))
  assert {cz.PY_VER, cz.PY_KEY} <= pyh                 # follow-up 29: the Python install is the one change
  assert cz.PY_KEY in rcd and cz.PY_VER not in rcd     # follow-up 30: the key fixes r1's uv and CPython, which must match
  assert {'buckets', cz.TIMEOUT, cd.SEEDS, cz.PY_VER} <= mlf and cz.PY_KEY not in mlf
  for allowed in (pyh, rcd, mlf):                      # never the computation
    assert not allowed & {'config name', 'config (harness/configs.yaml entry, without its description)',
                          'environment (xla_env)', cz.CMD, cd.STACK, 'AlphaFold3 commit', 'af3_tpu.patch SHA-256',
                          'machine type', cz.EIGEN, cz.NO_TIMEOUT, 'recycles, diffusion samples', 'weights'}


def test_a_difference_outside_the_allowed_set_is_marked():
  assert cz.mark('label', ['a'], ['b'], {'label'}) == 'intended'
  assert cz.mark('weights', ['gcs'], ['hf'], {'label'}) == 'DIFFERS'
  assert cz.mark('weights', ['gcs'], ['gcs'], set()) == 'same'


@pytest.mark.parametrize('label', ['pyh', 'rcd', 'mlf'])
def test_the_committed_diff_finds_nothing_beyond_the_allowed_settings(label):
  f = REPO / 'harness' / 'plans' / f'config_diff_{label}.md'
  assert f.read_text().rstrip().endswith('Settings that differ beyond the allowed ones: 0')


def history_here():
  """True if the repository holds the commit of a recorded session (config_diff_fu7_10.recorded reads
  cloud/af3_run.sh at that commit with git show)."""
  s = cz.source_sessions('Hd')
  rec = REPO / 'results' / 'af3' / (s[0] if s else 'none') / 'launch_record.txt'
  if not rec.is_file():
    return False
  commit = dict(l.partition('=')[::2] for l in rec.read_text().splitlines()).get('COMMIT', '')
  r = subprocess.run(['git', 'cat-file', '-e', f'{commit}:cloud/af3_run.sh'], cwd=REPO, capture_output=True)
  return bool(commit) and r.returncode == 0


@pytest.mark.skipif(not history_here(), reason='needs the git history of the recorded sessions (git show)')
@pytest.mark.parametrize('args', [['config_diff_fu29_33.py', '--label', 'pyh'], ['config_diff_fu29_33.py', '--label', 'rcd'],
                                  ['config_diff_fu29_33.py', '--label', 'mlf'], ['config_diff_f32c.py']])
def test_config_diff_finds_nothing_beyond_the_allowed_settings(tmp_path, args):
  out = subprocess.run([sys.executable, str(REPO / 'harness' / 'plans' / args[0])] + args[1:] +
                       ['--out', str(tmp_path / 'd.md')], capture_output=True, text=True, cwd=REPO)
  if 'No such file' in out.stderr or 'FileNotFoundError' in out.stderr:
    pytest.skip('recorded sessions not here')
  assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
  assert (tmp_path / 'd.md').read_text().rstrip().endswith('Settings that differ beyond the allowed ones: 0')
