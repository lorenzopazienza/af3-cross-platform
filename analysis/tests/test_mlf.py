"""Follow-up 33 (label mlf): analysis/memlimit_f32.py reads one session per (arm, size), gives the registered reading
(largest size completed, first size that fails in increasing order), names the arms as section 10 does, prices every
arm, restores analysis/memlimit.py and analysis/cost.py after it runs, and reports the sizes it did not run. Synthetic
session folders only; no cloud."""
import json
import math
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
import cost  # noqa: E402
import memlimit  # noqa: E402
import memlimit_f32 as mf  # noqa: E402

ZONE = {'v5e': 'europe-west4-a', 'v6e': 'europe-west4-a', 'l4': 'europe-west4-a', 'a100': 'us-central1-a',
        'h100': 'us-east5-a'}
PLATFORM = {'V5f': 'v5e', 'V6f': 'v6e', 'Gf': 'l4', 'GTf': 'l4', 'Af': 'a100', 'Hf': 'h100'}
GIB = 2 ** 30


def write_session(root, arm, size, ok=True, wall=600.0, peak=10.0, limit=16.0):
  platform = PLATFORM[arm]
  name = f'20261219T0{size % 10}0000Z_{platform}_mlf_{arm.lower()}_{size}'
  d = root / name / '7D5C'
  (d / 'run').mkdir(parents=True)
  (d / 'session.json').write_text(json.dumps({'label': 'mlf', 'config_name': mf.CONFIG[arm],
                                              'host': {'gce_zone': ZONE[platform]}}))
  rec = {'exit_code': 0 if ok else 1, 'failure': '' if ok else 'oom', 'af3_buckets': [size], 'padded_bucket': size,
         'num_tokens': 1023, 'seeds': [1], 'wall_seconds': wall, 'inference_seconds_by_seed': {'1': wall - 50},
         'compile': {'model_seconds': 50.0},
         'memory': {'compiled_peak_memory_in_bytes': int(peak * GIB), 'compiled_argument_size_in_bytes': GIB,
                    'bytes_limit': int(limit * GIB)} if ok else {},
         'failure_detail': '' if ok else ('jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED: Ran out of memory on HBM, '
                                          'the total memory required for HLO temporaries (20.95G) exceeds available '
                                          'HBM (15.75G).')}
  (d / 'run' / 'run.json').write_text(json.dumps(rec))
  return name


def table(root, names):
  read = []
  return mf.process_table(root, names, read)


def test_one_session_per_size_gives_the_registered_reading(tmp_path):
  root = tmp_path / 'af3'
  names = [write_session(root, 'V5f', s) for s in (1280, 1536)]
  names.append(write_session(root, 'V5f', 2048, ok=False))
  t, seen = table(root, names)
  with mf.float32_arms():
    s = memlimit.summary(t).set_index('arm')
  assert int(s.loc['V5f'].largest_completed_size) == 1536
  assert int(s.loc['V5f'].stopping_size) == 2048 and s.loc['V5f'].cause == 'oom'
  assert s.loc['V5f'].sizes_run == 3
  assert s.loc['V5f'].error_required_gib == 20.95 and s.loc['V5f'].error_available_gib == 15.75


def test_the_first_failure_in_increasing_order_is_the_stopping_size(tmp_path):
  """The sizes run on VMs of their own, so a later size may finish after an earlier one fails; the order is the
  size, not the time."""
  root = tmp_path / 'af3'
  names = [write_session(root, 'Af', 1280), write_session(root, 'Af', 2048, ok=False),
           write_session(root, 'Af', 2560), write_session(root, 'Af', 3072, ok=False)]
  t, _ = table(root, names)
  with mf.float32_arms():
    s = memlimit.summary(t).set_index('arm')
  assert int(s.loc['Af'].stopping_size) == 2048 and int(s.loc['Af'].largest_completed_size) == 2560


def test_every_arm_is_priced_and_named_as_section_10_names_it(tmp_path):
  root = tmp_path / 'af3'
  names = [write_session(root, arm, 1280) for arm in mf.ARMS]
  t, _ = table(root, names)
  mine = t[t.source == 'memlimit']
  assert sorted(set(mine.arm.astype(str))) == sorted(mf.ARMS)
  assert mine.usd_per_hour_standard.notna().all()
  assert (mine.usd_per_structure_standard > 0).all()


def test_memlimit_and_cost_are_restored(tmp_path):
  arms, keys = list(memlimit.ARMS), dict(cost.PRICE_KEY)
  root = tmp_path / 'af3'
  table(root, [write_session(root, 'Hf', 1280)])
  assert memlimit.ARMS == arms and cost.PRICE_KEY == keys
  assert 'Hf' not in cost.PRICE_KEY and 'Hh' not in cost.PRICE_KEY


def test_two_sessions_for_the_same_size_are_refused(tmp_path):
  root = tmp_path / 'af3'
  names = [write_session(root, 'Gf', 1280)]
  d = root / '20261219T010000Z_l4_mlf_gf_1280' / '7D5C'
  (d / 'run').mkdir(parents=True)
  (d / 'session.json').write_text(json.dumps({'label': 'mlf', 'config_name': mf.CONFIG['Gf'],
                                              'host': {'gce_zone': 'europe-west4-a'}}))
  (d / 'run' / 'run.json').write_text(json.dumps({'exit_code': 0, 'failure': '', 'af3_buckets': [1280],
                                                  'padded_bucket': 1280, 'num_tokens': 1023, 'seeds': [1],
                                                  'wall_seconds': 1.0, 'compile': {}, 'memory': {}}))
  names.append('20261219T010000Z_l4_mlf_gf_1280')
  with pytest.raises(SystemExit) as e:
    table(root, names)
  assert 'more than one session for Gf at 1280 tokens' in str(e.value)


def test_a_session_of_another_label_or_configuration_is_refused(tmp_path):
  root = tmp_path / 'af3'
  name = write_session(root, 'Gf', 1280)
  sj = root / name / '7D5C' / 'session.json'
  sj.write_text(json.dumps({'label': 'memlimit', 'config_name': mf.CONFIG['Gf'], 'host': {'gce_zone': 'x-y-a'}}))
  with pytest.raises(SystemExit) as e:
    table(root, [name])
  assert "label 'memlimit', not mlf" in str(e.value)
  sj.write_text(json.dumps({'label': 'mlf', 'config_name': 'l4_xla', 'host': {'gce_zone': 'x-y-a'}}))
  with pytest.raises(SystemExit) as e:
    table(root, [name])
  assert 'is not a float32 arm' in str(e.value)


def test_sizes_not_run_are_reported(tmp_path):
  root = tmp_path / 'af3'
  names = [write_session(root, 'V6f', s) for s in (1280, 1536)]
  _, seen = table(root, names)
  sizes = mf.sizes_table(seen, {'V6f': [1280, 1536, 2048, 2560]})
  assert list(sizes.status) == ['run', 'run', 'not run', 'not run']
  assert set(sizes.arm) == {'V6f'}


def test_the_planned_sizes_come_from_the_parts_file():
  planned = mf.planned_sizes(REPO / 'harness' / 'plans' / 'mlf' / 'mlf_parts.csv')
  assert planned['V5f'] == [1280, 1536, 2048]
  assert planned['Af'] == [1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120]
  assert sum(len(v) for v in planned.values()) == 35


@pytest.mark.skipif(not (REPO / 'results' / 'analysis' / 'fu14_20261113b' / 'samples.csv').is_file(),
                    reason='the follow-up 14 analysis is not present (results/ is gitignored)')
def test_the_reference_process_is_the_float32_7d5c_process_of_its_follow_up(tmp_path):
  root = tmp_path / 'af3'
  t, _ = table(root, [write_session(root, 'Hf', 1280)])
  ref = t[t.source != 'memlimit']
  assert len(ref) == 1 and int(ref.iloc[0]['size']) == 1024 and str(ref.iloc[0]['arm']) == 'Hf'
  assert ref.iloc[0].source.startswith('follow-up 14')
  assert ref.iloc[0].wall_s > 0 and not math.isnan(ref.iloc[0].compiled_peak_plus_args_gib)
