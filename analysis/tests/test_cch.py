"""Follow-up 31 (label cch): synthetic tests of analysis/cch.py on a results/af3 tree written here (six sessions, two
main-study sessions, the wrapper log, cache_share.json): the checks of item c, the order 2a, 2b, bit-identity of item d,
the source of a reading VM's warm process in the writing session, and the readings of item e. No cloud."""
import json
import pathlib

import pandas as pd
import pytest

import cch

T = ['7AAA', '7BBB']
ARMS = {'Ga': 'ga', 'Gda': 'gda', 'Gb1': 'gb1', 'Gb2': 'gb2', 'Gdb1': 'gdb1', 'Gdb2': 'gdb2'}
STAMP = {'Ga': '20261219T010000Z', 'Gda': '20261219T010001Z', 'Gb1': '20261219T010002Z', 'Gdb1': '20261219T010003Z',
         'Gb2': '20261219T040000Z', 'Gdb2': '20261219T040001Z'}
MAIN = {'l4_xla': '20261013T014901Z_l4_main_g_01', 'l4_xla_det': '20261013T062130Z_l4_main_gd_03'}
CIF = 'data_x\n_ma_model_list.model_group_name "AlphaFold3 2026-12-19T0{n}"\n_atom_site.x 1.0{v}\n'


def session(arm):
  return f'{STAMP[arm]}_l4_cch_{ARMS[arm]}_01'


def key(arm, t):
  return f'jit_apply_fn-{cch.ARMS[arm][1]}-{t}-{arm}'


def write_outputs(d, t, v=0, n=1):
  o = d / t / 'af3_output' / t
  (o / 'seed-1_sample-0').mkdir(parents=True)
  (o / f'{t}_model.cif').write_text(CIF.format(n=n, v=v))
  for s in ('_summary_confidences.json', '_confidences.json', '_data.json'):
    (o / f'{t}{s}').write_text('{}')
  (o / f'{t}_ranking_scores.csv').write_text('seed,sample,ranking_score\n1,0,0.5\n')
  sd = o / 'seed-1_sample-0'
  (sd / f'{t}_seed-1_sample-0_model.cif').write_text(CIF.format(n=n, v=v))
  for s in ('_summary_confidences.json', '_confidences.json'):
    (sd / f'{t}_seed-1_sample-0{s}').write_text('{}')


def write_run(root, sess, run, config, targets, var, rec, machine='g2-standard-8'):
  d = root / sess / run
  d.mkdir(parents=True)
  env = {'XLA_FLAGS': 'x', **({cch.VAR: 'none'} if var else {})}
  (d / 'session.json').write_text(json.dumps({
      'config_name': config, 'label': 'cch', 'config': {'name': config}, 'xla_env': env,
      'host': {'gce_machine_type': machine, 'platform': 'Linux-6'}, 'probe': {'python': '3.12.16'}}))
  for t in targets:
    r = rec(t)
    (d / t).mkdir()
    (d / t / 'run.json').write_text(json.dumps({
        'pdb_id': t, 'bucket': 512, 'config': config, 'device_kind': 'NVIDIA L4', 'exit_code': r.get('exit', 0),
        'failure': r.get('failure'), 'failure_detail': None, 'wall_seconds': r.get('wall', 200.0),
        'compile': {'model_seconds': r.get('compile_s', 60.0), 'model_cache_hit': r.get('hit', False),
                    'model_cache_key': r.get('key')},
        'compile_cache': {'mode': r.get('mode', 'fresh'), 'dir': 'x', 'before': r.get('before', {'files': 0, 'bytes': 0}),
                          'after': r.get('after', {'files': 1, 'bytes': 100}),
                          'started_empty': r.get('empty', True), 'model_entries_before': [],
                          'model_entries_written': r.get('written', []), 'saved_to': r.get('saved_to')}}))
    write_outputs(d, t, v=r.get('v', 0), n=r.get('n', 1))


def write_session_files(root, sess, vm):
  (root / sess / 'launch_record.txt').write_text(f'SESSION={sess}\nVM_NAME={vm}\nMACHINE_TYPE=g2-standard-8\n')
  (root / sess / 'device_check.txt').write_text('| NVIDIA-SMI 580.0  Driver Version: 580.95.05  CUDA Version: 13.0 |\n')
  (root / sess / 'setup.json').write_text(json.dumps({'packages': {'jax': '0.10.2'}}))
  (root / sess / 'pip_freeze.txt').write_text('jax==0.10.2\n')


def build(tmp_path, **o):
  """The tree of a follow-up 31 where everything loads, changed by the options o."""
  af3 = tmp_path / 'af3'
  (af3 / '.many' / 'run1').mkdir(parents=True)
  log = []
  for config, s in MAIN.items():
    write_run(af3, s, f'{config}_rep1_seed1_fresh', config, T, True, lambda t: {})
    write_session_files(af3, s, f'vm-main-{config}')
    log += ['   image af2-tpu-benchmark/af3-accel-2204-nvidia-580', f'   session: results/af3/{s}/']
  for arm, sess in ((a, session(a)) for a in cch.ARMS):
    part, config, role, src = cch.ARMS[arm]
    var = part == 'B' if arm not in o.get('var_flip', ()) else part != 'B'
    if role == 'both':
      write_run(af3, sess, f'{config}_rep1_seed1_fresh', config, T, var, lambda t, arm=arm, sess=sess: {
          'written': [key(arm, t)], 'saved_to': f'data/jax_cache/{sess}_x/{t}',
          'exit': o.get('fresh_exit', {}).get((arm, t), 0), 'compile_s': 65.0, 'wall': 300.0},
          machine=o.get('machine', 'g2-standard-8'))
    loads = o.get('loads', {}).get(arm, True)
    write_run(af3, sess, f'{config}_seed1_warm', config, T, var, lambda t, arm=arm, src=src, loads=loads: {
        'mode': 'warm', 'hit': bool(loads if not isinstance(loads, dict) else loads.get(t, True)),
        'key': key(src, t) if (loads if not isinstance(loads, dict) else loads.get(t, True)) else None,
        'empty': False, 'before': o.get('before', {}).get((arm, t), {'files': 1, 'bytes': 100}),
        'written': [] if (loads if not isinstance(loads, dict) else loads.get(t, True)) else [f'jit_apply_fn-new-{t}'],
        'v': o.get('warm_v', {}).get((arm, t), 0), 'n': 2, 'compile_s': 2.0, 'wall': 240.0})
    write_session_files(af3, sess, o.get('vm', {}).get(arm, f'vm-{ARMS[arm]}'))
    if part == 'B':
      mode = 'read' if role == 'warm' else 'write'
      (af3 / sess / 'cache_share.json').write_text(json.dumps({
          'mode': mode, 'uri': 'gs://b/p', 'rsync_exit_code': o.get('rsync', {}).get(arm, 0), 'folder': 'f',
          'note': None, 'targets': {t: {'files': 1, 'bytes': 100} for t in T}}))
    log += ['   image af2-tpu-benchmark/af3-accel-2204-nvidia-580-gtr1', f'   session: results/af3/{sess}/']
  (af3 / '.many' / 'run1' / 'l4.log').write_text('\n'.join(log) + '\n')
  ses = tmp_path / 'sessions.txt'
  listed = [session(a) for a in cch.ARMS] + o.get('extra_sessions', [])
  ses.write_text('# cch\n' + '\n'.join(listed) + '\n')
  main = tmp_path / 'sessions_main.txt'
  main.write_text('\n'.join(MAIN.values()) + '\n')
  man = tmp_path / 'manifest.csv'
  man.write_text('pdb_id,pilot\n' + ''.join(f'{t},yes\n' for t in T) + '8ZZZ,no\n')
  return ['--sessions', str(ses), '--af3', str(af3), '--main_sessions', str(main), '--manifest', str(man)]


def run(tmp_path, **o):
  args = build(tmp_path, **o)
  out = tmp_path / 'out'
  cch.main(args + ['--out', str(out)])
  return out, pd.read_csv(out / 'checks.csv'), pd.read_csv(out / 'summary.csv').set_index('arm'), \
      (out / 'report.md').read_text()


def detail(chk, check, arm):
  return chk[(chk.check.str.startswith(check)) & (chk.condition == arm)].detail.iloc[0]


def test_everything_loads_and_is_identical(tmp_path):
  out, chk, s, rep = run(tmp_path)
  # Every check passes but the stack against the main study, which lists the image family (the project copy).
  other = chk[~chk.check.str.startswith('4 stack')]
  assert (other.detail.str.startswith('pass')).all(), other[~other.detail.str.startswith('pass')].to_dict('records')
  assert chk[chk.check.str.startswith('4 stack')].detail.str.startswith('reported: image: ').all()
  assert s.loc['Ga', 'pass_2a'] == 2 and s.loc['Ga', 'pass_2b'] == 2 and s.loc['Ga', 'bit_identical_where_2b'] == 2
  assert 'Ga: the option alone loads the executable (2/2 targets pass 2b)' in rep
  assert 'Gb2: a cache shared between VMs loads (2/2 targets pass 2b on the reading VM)' in rep
  t = pd.read_csv(out / 'targets.csv')
  gb2 = t[t.arm == 'Gb2']
  assert set(gb2.source_session) == {session('Gb1')} and set(gb2.warm_session) == {session('Gb2')}
  assert (gb2.warm_model_compile_s == 2.0).all() and (gb2.source_model_compile_s == 65.0).all()


def test_the_mmcif_timestamp_line_is_masked(tmp_path):
  # The warm outputs differ from their sources in the creation date line only (n=2 against n=1).
  out, chk, s, rep = run(tmp_path)
  assert s.loc['Gdb2', 'bit_identical_where_2b'] == 2


def test_part_a_without_a_load_writes_the_negative_sentence_and_no_bit_identity(tmp_path):
  out, chk, s, rep = run(tmp_path, loads={'Ga': False, 'Gda': False})
  assert s.loc['Ga', 'pass_2b'] == 0 and s.loc['Ga', 'bit_identical_where_2b'] == 0
  assert s.loc['Ga', 'identical_without_2b_descriptive'] == 2
  assert 'Ga: the option alone does not load the executable the fresh run saved (0/2 targets pass 2b)' in rep
  assert 'on Gd a recompilation is bit-identical' in rep
  t = pd.read_csv(out / 'targets.csv')
  ga = t[t.arm == 'Ga']
  assert ga.bit_identical.isna().all() and (ga.warm_entries_written.str.startswith('jit_apply_fn-new')).all()


def test_a_mixed_part_a_writes_neither_sentence(tmp_path):
  out, chk, s, rep = run(tmp_path, loads={'Ga': {T[0]: True, T[1]: False}})
  assert 'Ga: 1/2 targets pass 2b; neither sentence of item e(1) is written.' in rep
  assert 'Ga: the option alone' not in rep


def test_a_reading_vm_that_loads_another_key_fails_2b(tmp_path):
  # Gdb2's warm processes report a hit, but with Gb1's keys: not what their source Gdb1 wrote.
  args = build(tmp_path)
  af3 = pathlib.Path(args[args.index('--af3') + 1])
  for f in (af3 / session('Gdb2')).glob('*/*/run.json'):
    r = json.loads(f.read_text())
    r['compile']['model_cache_key'] = key('Gb1', r['pdb_id'])
    f.write_text(json.dumps(r))
  cch.main(args + ['--out', str(tmp_path / 'out')])
  rep = (tmp_path / 'out' / 'report.md').read_text()
  assert 'Gdb2: the shared cache did not load (0/2 targets pass 2b on the reading VM); bit-identity is not read.' in rep


def test_bit_identity_is_read_only_after_2b_and_reports_a_difference(tmp_path):
  out, chk, s, rep = run(tmp_path, warm_v={('Gb2', T[1]): 9})
  assert s.loc['Gb2', 'pass_2b'] == 2 and s.loc['Gb2', 'bit_identical_where_2b'] == 1
  t = pd.read_csv(out / 'targets.csv')
  assert 'model.cif' in t[(t.arm == 'Gb2') & (t.target == T[1])].identity_detail.iloc[0]


def test_an_unrecorded_failure_stops_the_analysis(tmp_path):
  args = build(tmp_path, fresh_exit={('Ga', T[0]): 1})
  with pytest.raises(SystemExit, match='check 0, 1 or 2 failed'):
    cch.main(args + ['--out', str(tmp_path / 'out')])
  assert not (tmp_path / 'out' / 'targets.csv').exists()
  assert 'no failure recorded' in pd.read_csv(tmp_path / 'out' / 'checks.csv').detail.iloc[1]


def test_another_machine_type_stops_the_analysis(tmp_path):
  args = build(tmp_path, machine='g2-standard-16')
  with pytest.raises(SystemExit):
    cch.main(args + ['--out', str(tmp_path / 'out')])
  assert 'g2-standard-16' in (tmp_path / 'out' / 'report.md').read_text()


def test_two_sessions_of_one_arm_stop_the_analysis(tmp_path):
  args = build(tmp_path, extra_sessions=['20261219T090000Z_l4_cch_ga_01'])
  with pytest.raises(SystemExit):
    cch.main(args + ['--out', str(tmp_path / 'out')])
  assert 'arm Ga: 2 listed sessions' in pd.read_csv(tmp_path / 'out' / 'checks.csv').detail.iloc[0]


def test_the_environment_variable_is_checked_per_part(tmp_path):
  out, chk, s, rep = run(tmp_path, var_flip=('Ga', 'Gb2'))
  assert detail(chk, '4 configuration', 'Ga').startswith('reported: xla_env')
  assert detail(chk, '4 configuration', 'Gb2').startswith('reported: xla_env')
  assert detail(chk, '4 configuration', 'Gda') == 'pass'


def test_the_image_family_difference_is_listed(tmp_path):
  out, chk, s, rep = run(tmp_path)
  # The fixture's main-study sessions ran on Canonical's family and its own on the project copy: reported, listed.
  st = pd.read_csv(out / 'stack.csv')
  assert not st[st.field == 'image'].same.any() and st[st.field == 'driver'].same.all()


def test_a_reading_vm_on_the_writing_vm_is_reported(tmp_path):
  out, chk, s, rep = run(tmp_path, vm={'Gb2': 'vm-gb1'})
  assert detail(chk, '5 the reading VM', 'Gb2').startswith('reported')
  assert detail(chk, '5 the reading VM', 'Gdb2') == 'pass'


def test_a_main_study_vm_is_reported(tmp_path):
  out, chk, s, rep = run(tmp_path, vm={'Ga': 'vm-main-l4_xla'})
  assert detail(chk, '5 every VM', 'Ga').startswith('reported')


def test_a_cache_that_arrived_short_or_a_failed_rsync_is_reported(tmp_path):
  out, chk, s, rep = run(tmp_path, before={('Gdb2', T[0]): {'files': 1, 'bytes': 90}}, rsync={'Gb1': 1})
  assert '1/2 targets' == chk[(chk.check.str.startswith('6')) & (chk.condition == 'Gdb2')].value.iloc[0]
  assert 'Gb1: rsync exit 1' in detail(chk, '6', 'Gb2')
