"""Follow-up 30 (label rcd; analysis/rcn.py, the label added for this follow-up): synthetic tests of the label's
tables, of the reading rule and of an end-to-end run on synthetic per-sample tables with light-fetch files, and of the
rule that adding the label changes nothing for rch, rcc and rco. No follow-up 30 output exists or is read. The
registered tables of follow-up 17 are written with the columns of the real files (part_b.csv, pairs_seed.csv), and
one test reads the real part_b.csv where the folder exists."""
import json
import pathlib
import sys

import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'analysis' / 'tests'))
import contrasts  # noqa: E402
import rcn  # noqa: E402
from test_pyv import light  # noqa: E402
from test_rcn import T4, rows, run, targets_csv, write  # noqa: E402

S = [1, 2, 3, 4, 5]
H = dict(machine='a3-highgpu-1g', device='NVIDIA H100 80GB HBM3')


def test_the_label_is_the_specification():
  cfg = rcn.LABELS['rcd']
  assert cfg['fu'] == 30 and cfg['arms'] == {'Hfd': 'h100_xla_dtp_f32def'}
  assert cfg['seeds'] == [1, 2, 3, 4, 5] and cfg['targets'] == 'all'
  assert rcn.condition_of('rcd', 'h100_xla_dtp_f32def', 'H') == 'Hfd'
  assert rcn.condition_of('rcd', 'h100_xla_fu14_f32', 'H') is None      # the highest-precision arm is not this one


def test_the_other_labels_are_unchanged_by_the_new_label():
  assert list(rcn.LABELS) == ['rch', 'rcc', 'rco', 'rcd']
  assert rcn.LABELS['rch']['arms'] == {'V6h': 'tpu_xla_highest', 'Gh': 'l4_xla_highest'}
  assert rcn.LABELS['rcc']['arms'] == {'C': 'cpu_xla'} and rcn.LABELS['rcc']['seeds'] == [1, 2]
  assert rcn.LABELS['rco']['arms'] == {'V5o': 'tpu_xla', 'V6o': 'tpu_xla'}
  assert rcn.condition_of('rco', 'tpu_xla', 'V6') == 'V6o'
  assert rcn.condition_of('rcc', 'cpu_xla', 'C') == 'C'


PART_B_COLUMNS = ['comparison', 'reference', 'float32_recompilation', 'statistic', 'role', 'n_targets', 'estimate',
                  'ci_low', 'ci_high', 'reading']          # results/analysis/dtp_20261125/part_b.csv, as dtp.py writes it
REAL_DTP = REPO / 'results' / 'analysis' / 'dtp_20261125'


def part_b_rows():
  """Follow-up 17's part_b.csv with its real columns and comparisons: D_T of both pairs (rule e1 and secondary) and the
  descriptive differences against follow-up 14; only D_T of HW(Hfd,Afd) is the registered value of this row."""
  out = []
  for pair, ref, rcf, est in (('HW(Hfd,Afd)', 'HW(H,A) minus RC(H)', 'set to 0 (not measured; D_T an upper bound)',
                               -0.03), ('HW(Gfd,Afd)', 'HW(G,A) minus RC(G)', 'RC(Gfd)', -0.02)):
    for i, st in enumerate(contrasts.FLIP_STATS):
      out.append({'comparison': f'D_T of {pair}', 'reference': ref, 'float32_recompilation': rcf, 'statistic': st,
                  'role': 'rule e1' if i == 0 else 'secondary', 'n_targets': 60, 'estimate': est + i / 100,
                  'ci_low': est - 0.057, 'ci_high': est + 0.06, 'reading': 'not reduced'})
    for st in contrasts.FLIP_STATS:
      out.append({'comparison': f'{pair} minus HW(Hf,Af)', 'reference': 'follow-up 14 (highest)',
                  'float32_recompilation': '', 'statistic': st, 'role': 'descriptive', 'n_targets': 60,
                  'estimate': 0.01, 'ci_low': -0.02, 'ci_high': 0.04, 'reading': ''})
  df = pd.DataFrame(out)
  assert list(df.columns) == PART_B_COLUMNS
  return df


def pair_rows(name, seeds_with_flip):
  return [{'contrast': name, 'kind': name[:2], 'role': '', 'target': t, 'seed_a': s, 'seed_b': s,
           'flip_top1': s in seeds_with_flip, 'flip_success': False, 'flip_matters': False} for t in T4 for s in S]


def reference_folders(tmp_path, hwha=(1, 2, 3), rch=(1,)):
  """Follow-up 9 (HW(H,A) and RC(H) seed pairs, contrasts), 19 (RC(Hf)), 21 (x.csv) and the main study (RC(G))."""
  h100 = write(pd.DataFrame(pair_rows('HW(H,A)', hwha) + pair_rows('RC(H)', rch)), tmp_path / 'h100', 'pairs_seed.csv')
  cols = dict(kind='RC', role='recompilation', n=300, n_targets=60, note='')
  write(pd.DataFrame([{'contrast': 'RC(H)', 'statistic': st, 'estimate': 0.093, 'ci_low': 0.06, 'ci_high': 0.13, **cols}
                      for st in contrasts.FLIP_STATS]), h100, 'contrasts.csv')
  rcf = write(pd.DataFrame([{'contrast': 'RC(Hf)', 'statistic': st, 'estimate': 0.0033, 'ci_low': 0.0, 'ci_high': 0.01,
                             **cols} for st in contrasts.FLIP_STATS]), tmp_path / 'rcf', 'contrasts.csv')
  main = tmp_path / 'main'
  write(pd.DataFrame([{'contrast': 'RC(G)', 'statistic': st, 'estimate': 0.0733, 'ci_low': 0.0467, 'ci_high': 0.1033,
                       **cols} for st in contrasts.FLIP_STATS]), main / 'contrasts', 'contrasts.csv')
  xvm = write(pd.DataFrame([{'condition': c, 'comparison': f'X({c}) = RC_new({c}) minus RC_same({c})', 'statistic': st,
                             'n_targets': 60, 'estimate': -0.017, 'ci_low': -0.047, 'ci_high': 0.013,
                             'role': 'primary', 'reading': 'not distinguishable'}
                            for c in ('G', 'A') for st in contrasts.FLIP_STATS]), tmp_path / 'xvm', 'x.csv')
  return ['--h100', str(h100), '--rcf', str(rcf), '--main', str(main), '--xvm', str(xvm)]


def dtp_folder(tmp_path, r1_differ=()):
  """Hfd r1 of follow-up 17, its HW(Hfd,Afd) and RC(Gfd) seed pairs, its part_b.csv and its contrasts."""
  root = tmp_path / 'files'
  r1 = light(rows('dtp', 'Hfd', 'h100_xla_dtp_f32def', [('r1', S)], T4, 'h100_dtp_hfd', rng_seed=11, **H),
             root, 'hfd_r1', r1_differ)
  dtp = write(r1, tmp_path / 'dtp')
  write(pd.DataFrame(pair_rows('HW(Hfd,Afd)', (1, 2)) + pair_rows('RC(Gfd)', ())), dtp, 'pairs_seed.csv')
  write(part_b_rows(), dtp, 'part_b.csv')
  write(pd.DataFrame([{'contrast': 'RC(Gfd)', 'statistic': st, 'estimate': 0.043, 'ci_low': 0.02, 'ci_high': 0.07,
                       'n': 300, 'n_targets': 60} for st in contrasts.FLIP_STATS]), dtp, 'contrasts.csv')
  return dtp


def analyse(tmp_path, dtp, t, out, refs=None):
  refs = reference_folders(tmp_path) if refs is None else refs
  r = run('rcn.py', ['--label', 'rcd', '--samples', str(tmp_path / 'new' / 'samples.csv'), '--dtp', str(dtp),
                     '--targets', str(t), '--out', str(out), '--replicates', '200'] + refs)
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
  return r


def test_rcd_end_to_end_bit_identical(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  dtp = dtp_folder(tmp_path)
  write(light(rows('rcd', 'Hfd', 'h100_xla_dtp_f32def', [('r2', S)], T4, 'h100_rcd_hfd_r2', rng_seed=11, **H),
              tmp_path / 'files', 'hfd_r1'),                      # the same files: r2 is identical to r1
        tmp_path / 'new')
  out = tmp_path / 'out'
  analyse(tmp_path, dtp, t, out)
  ident = pd.read_csv(out / 'identity.csv').iloc[0]
  assert ident.identical == ident.units == 20 and ident.reading == rcn.BIT_IDENTICAL
  rates = pd.read_csv(out / 'rates.csv')
  assert (rates[rates.statistic == 'flip_top1'].estimate == 0).all()
  ext = pd.read_csv(out / 'extra.csv')
  top = ext[(ext.quantity == 'HW(Hfd,Afd) minus RC(Hfd)') & (ext.statistic == 'flip_top1')].iloc[0]
  assert top.estimate == pytest.approx(0.4) and top.reading == 'beyond recompilation'
  assert 'RC(Hfd) minus RC(Gfd)' in set(ext.quantity)
  reg = pd.read_csv(out / 'registered.csv')
  assert set(reg.source) == {'follow-up 17 part_b.csv', 'follow-up 17 contrasts.csv', 'follow-up 19 contrasts.csv',
                             'follow-up 9 contrasts.csv', 'main study contrasts.csv', 'follow-up 21 x.csv'}
  pb = reg[reg.source == 'follow-up 17 part_b.csv']
  assert set(pb.comparison) == {rcn.RCD_DT} and len(pb) == 3                # only the D_T of (Hfd,Afd)
  assert pb[pb.statistic == 'flip_top1'].estimate.iloc[0] == pytest.approx(-0.03)
  # D_T with RC(Hfd) measured: [HW(Hfd,Afd) 0.4 - RC(Hfd) 0] - [HW(H,A) 0.6 - RC(H) 0.2] = 0 on every target
  dt = pd.read_csv(out / 'd_t.csv')
  e1 = dt[dt.statistic == 'flip_top1'].iloc[0]
  assert e1.role == 'rule e1 of follow-up 17' and e1.n_targets == 4
  assert (e1.hw_fd, e1.rc_hfd, e1.hw_ha, e1.rc_h) == pytest.approx((0.4, 0.0, 0.6, 0.2))
  assert e1.estimate == pytest.approx(0.0) and e1.ci_low == pytest.approx(0.0) and e1.ci_high == pytest.approx(0.0)
  assert e1.reading_recomputed == 'not reduced' and e1.registered_reading == 'not reduced' and bool(e1.same_reading)
  assert e1.registered_estimate == pytest.approx(-0.03)
  bound = pd.read_csv(out / 'bound.csv')
  assert len(bound) == 1 and bound.targets_with_a_change.iloc[0] == 0 and bound.n_targets.iloc[0] == 4
  assert bound.upper_bound_95_one_sided.iloc[0] == pytest.approx(rcn.cp_upper(0, 4))
  chk = pd.read_csv(out / 'checks.csv')
  assert {'4a', '4b', '4c', '4d', '5 ', '6 '} <= {c[:2] for c in chk.check}
  assert (out / 'memory.csv').is_file() and (out / 'python.csv').is_file()
  cost = pd.read_csv(out / 'cost.csv')
  assert set(cost.bucket.astype(str)) == {'all', '256'} and (cost.n_r2 == 20).all() and (cost.n_r1 == 20).all()
  assert cost.wall_ratio.iloc[0] == pytest.approx(102.0 / 101.0)              # rows(): wall_s = 100 + repetition
  rep = (out / 'report.md').read_text()
  assert '# Follow-up 30: recompilation of the H100 float32 arm at the default matmul precision on new VMs' in rep
  assert f'**{rcn.BIT_IDENTICAL}**' in rep
  assert 'reads the recomputed D_T as "not reduced" and read the registered one as "not reduced": the same reading.' in rep
  assert '0 of 4 targets with a change' in rep and 'X(G) = RC_new(G) minus RC_same(G)' in rep
  assert 'differ in the Python install as well' in rep        # the synthetic sessions carry no python_install.json
  comp = pd.read_csv(out / 'completeness.csv')
  assert (comp.status == 'complete').all() and len(comp) == 5


def test_rcd_end_to_end_one_flip(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  dtp = dtp_folder(tmp_path)
  write(light(rows('rcd', 'Hfd', 'h100_xla_dtp_f32def', [('r2', S)], T4, 'h100_rcd_hfd_r2', rng_seed=11,
                   flip=lambda tt, s: tt == '7BTT' and s == 1, **H), tmp_path / 'files', 'hfd_r2',
              differ={('7BTT', 1)}), tmp_path / 'new')
  out = tmp_path / 'out'
  analyse(tmp_path, dtp, t, out)
  ident = pd.read_csv(out / 'identity.csv').iloc[0]
  assert (ident.identical, ident.units) == (19, 20) and ident.reading.startswith('not bit-identical')
  rates = pd.read_csv(out / 'rates.csv')
  assert rates[rates.statistic == 'flip_top1'].estimate.iloc[0] == pytest.approx(1 / 20)
  bound = pd.read_csv(out / 'bound.csv').iloc[0]
  assert bound.targets_with_a_change == 1 and bound.targets_changed == '7BTT'
  dt = pd.read_csv(out / 'd_t.csv')
  assert dt[dt.statistic == 'flip_top1'].estimate.iloc[0] == pytest.approx((0.4 - 0.05) - (0.6 - 0.2))
  assert '1 of 4 targets with a change' in (out / 'report.md').read_text()


def test_rcd_a_recomputed_d_t_below_0_is_read_reduced_and_named_a_different_reading(tmp_path):
  """HW(H,A) 0.8 and RC(H) 0: D_T = 0.4 - 0.8 = -0.4 on every target, interval below 0, follow-up 17's rule reads
  "reduced" where the registered value read "not reduced"; the report names the difference and keeps the registered
  reading."""
  t = targets_csv(tmp_path / 't.csv', T4)
  dtp = dtp_folder(tmp_path)
  write(light(rows('rcd', 'Hfd', 'h100_xla_dtp_f32def', [('r2', S)], T4, 'h100_rcd_hfd_r2', rng_seed=11, **H),
              tmp_path / 'files', 'hfd_r1'), tmp_path / 'new')
  out = tmp_path / 'out'
  analyse(tmp_path, dtp, t, out, reference_folders(tmp_path, hwha=(1, 2, 3, 4), rch=()))
  e1 = pd.read_csv(out / 'd_t.csv').query('statistic == "flip_top1"').iloc[0]
  assert e1.estimate == pytest.approx(-0.4) and e1.ci_high < 0
  assert e1.reading_recomputed == 'reduced' and not bool(e1.same_reading)
  assert 'a different reading. The registered reading stands.' in (out / 'report.md').read_text()


def test_rcd_d_t_is_fu13_d_f_on_the_registered_pairs():
  """The recomputed D_T is the function follow-up 17 used for the registered one (analysis/dtp.py part_b_table), with
  the measured pairs of RC(Hfd) in place of zero_like(HW(Hfd,Afd))."""
  import fu13
  import fu14
  hwf = pd.DataFrame(pair_rows('HW(Hfd,Afd)', (1, 2)))
  hw, rc = pd.DataFrame(pair_rows('HW(H,A)', (1, 2, 3))), pd.DataFrame(pair_rows('RC(H)', (1,)))
  sp = pd.DataFrame(pair_rows('RC(Hfd)', (5,)))

  class A:
    seed, replicates = 2026, 300
  got = rcn.d_t_rcd(sp, {'HW(Hfd,Afd)': hwf, 'HW(H,A)': hw, 'RC(H)': rc}, part_b_rows().assign(
      source='follow-up 17 part_b.csv').query('comparison == @rcn.RCD_DT'), A)
  want = fu13.d_f(hwf, sp, hw, rc, 'flip_top1', 2026, 300)
  e1 = got[got.statistic == 'flip_top1'].iloc[0]
  assert (e1.estimate, e1.ci_low, e1.ci_high) == pytest.approx((want['estimate'], want['ci_low'], want['ci_high']))
  zero = fu13.d_f(hwf, fu14.zero_like(hwf), hw, rc, 'flip_top1', 2026, 300)    # the registered computation
  assert zero['estimate'] == pytest.approx(0.0) and e1.estimate == pytest.approx(-0.2)
  assert rcn.d_t_rcd(sp, {'HW(Hfd,Afd)': hwf}, pd.DataFrame(), A).empty       # a missing reference: nothing computed


@pytest.mark.skipif(not (REAL_DTP / 'part_b.csv').is_file(), reason='follow-up 17 output not present')
def test_the_real_part_b_holds_the_registered_d_t_with_the_expected_columns():
  """Follow-up 17's part_b.csv as registered: the columns the label reads and the D_T of (Hfd,Afd), -3.0 points
  [-8.7, 3.0], "not reduced", with the recompilation term set to 0 (row of 2026-11-24)."""
  b = pd.read_csv(REAL_DTP / 'part_b.csv')
  assert list(b.columns) == PART_B_COLUMNS
  r = b[(b.comparison == rcn.RCD_DT) & (b.statistic == 'flip_top1')]
  assert len(r) == 1
  r = r.iloc[0]
  assert r.role == 'rule e1' and r.n_targets == 60 and r.reading == 'not reduced'
  assert (round(100 * r.estimate, 1), round(100 * r.ci_low, 1), round(100 * r.ci_high, 1)) == (-3.0, -8.7, 3.0)
  assert r.reference == 'HW(H,A) minus RC(H)' and r.float32_recompilation.startswith('set to 0')

  class A:
    dtp, rcf, h100, xvm = REAL_DTP, rcn.AN / 'rcf_20261125', rcn.AN / 'h100_20261104', rcn.AN / 'xvm_20261125'
    main = rcn.AN / 'main_20261014' / 'primary_v2'
  reg = rcn.registered_rows('rcd', A)
  assert len(reg[reg.source == 'follow-up 17 part_b.csv']) == 3
  top = reg[reg.statistic == 'flip_top1'].set_index('source').estimate
  if 'follow-up 9 contrasts.csv' in top:
    assert round(100 * top['follow-up 9 contrasts.csv'], 1) == 9.3                         # RC(H)
  if 'follow-up 19 contrasts.csv' in top:
    assert round(100 * top['follow-up 19 contrasts.csv'], 1) == 0.3                        # RC(Hf)
  if 'main study contrasts.csv' in top:
    assert round(100 * top['main study contrasts.csv'], 1) == 7.3                          # RC(G)
  pairs = rcn.registered_pairs('rcd', A)
  if (A.h100 / 'pairs_seed.csv').is_file():
    assert len(pairs['HW(H,A)']) and len(pairs['RC(H)'])


def test_the_r1_rows_are_taken_by_configuration_whatever_the_platform_column_holds(tmp_path):
  """Follow-up 17's real samples.csv holds the platform code H, not the condition Hfd, in its platform column. The r1
  rows are selected by configuration and named Hfd, so both forms give the same rows (row of 2026-12-18)."""
  for platform in ('H', 'Hfd'):
    d = rows('dtp', 'Hfd', 'h100_xla_dtp_f32def', [('r1', S)], T4, 'h100_dtp_hfd', rng_seed=11, **H)
    d['platform'] = platform
    folder = tmp_path / platform
    write(d, folder)

    class A:
      dtp = folder
    r1 = rcn.load_r1('rcd', A)
    assert len(r1) == len(d) and set(r1.condition) == {'Hfd'} and set(r1.repetition) == {'r1'}
    assert set(r1.machine_type) == {'a3-highgpu-1g'}


@pytest.mark.skipif(not (REAL_DTP / 'samples.csv').is_file(), reason='follow-up 17 output not present')
def test_the_real_follow_up_17_samples_give_the_hfd_r1_rows():
  """The real samples.csv of follow-up 17: 1,500 Hfd r1 rows (60 targets, seeds 1 to 5, 5 samples) on a3-highgpu-1g."""
  class A:
    dtp = REAL_DTP
  r1 = rcn.load_r1('rcd', A)
  assert len(r1) == 1500 and set(r1.condition) == {'Hfd'} and set(r1.machine_type) == {'a3-highgpu-1g'}
  assert r1.target.nunique() == 60 and sorted(r1.seed.unique()) == [1, 2, 3, 4, 5]


def test_the_python_check_of_rcd(tmp_path):
  def session(name, uv, py, pi=None):
    d = tmp_path / name
    d.mkdir()
    (d / 'job.log').write_text(f'uv {uv} (x86_64-unknown-linux-gnu)\nUsing CPython {py}\n')
    if pi:
      (d / 'python_install.json').write_text(json.dumps(pi))
  uv, py, up = rcn.RCD_PIN
  good = {'uv_version': f'uv {uv} (x86_64-unknown-linux-gnu)', 'python_version': py, 'exclude_newer': up}
  session('20261219T010203Z_h100_rcd_hfd_r2_01', uv, py, good)
  session('20261219T010203Z_h100_rcd_hfd_r2_02', uv, py, {**good, 'python_version': '3.12.17'})
  session('20261124T010203Z_h100_dtp_hfd_01', uv, py)
  d = pd.DataFrame({'session': [f'results/af3/20261219T010203Z_h100_rcd_hfd_r2_0{i}/run' for i in (1, 2)]})
  r1 = pd.DataFrame({'session': ['results/af3/20261124T010203Z_h100_dtp_hfd_01/run']})
  rows_, table, pinned = rcn.python_check_rcd(d, r1, af3=tmp_path)
  by = {r['check'][:2]: r for r in rows_}
  assert by['4b']['value'].startswith('1/2 sessions: uv 0.13.9, CPython 3.12.16')
  assert by['4b']['detail'] == 'reported: 20261219T010203Z_h100_rcd_hfd_r2_02'
  assert by['4c']['detail'] == 'reported: uv 0.13.9, CPython 3.12.16 (build 20261110)'
  assert pinned and len(table) == 3


def test_a_wrong_machine_stops_the_analysis(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  dtp = dtp_folder(tmp_path)
  bad = rows('rcd', 'Hfd', 'h100_xla_dtp_f32def', [('r2', S)], T4, 'h100_rcd_hfd_r2', rng_seed=11,
             **{**H, 'machine': 'a3-megagpu-8g'})
  write(bad, tmp_path / 'new')
  r = run('rcn.py', ['--label', 'rcd', '--samples', str(tmp_path / 'new' / 'samples.csv'), '--dtp', str(dtp),
                     '--targets', str(t), '--out', str(tmp_path / 'o2'), '--replicates', '50'])
  assert r.returncode != 0 and 'check 1 or 2 failed' in r.stderr


def test_a_repetition_other_than_r2_is_refused(tmp_path):
  t = targets_csv(tmp_path / 't.csv', T4)
  dtp = dtp_folder(tmp_path)
  write(rows('rcd', 'Hfd', 'h100_xla_dtp_f32def', [('r1', S)], T4, 'h100_rcd_hfd_r2', rng_seed=11, **H),
        tmp_path / 'new')
  r = run('rcn.py', ['--label', 'rcd', '--samples', str(tmp_path / 'new' / 'samples.csv'), '--dtp', str(dtp),
                     '--targets', str(t), '--out', str(tmp_path / 'o3'), '--replicates', '50'])
  assert r.returncode != 0 and 'repetitions other than r2' in r.stderr


def test_a_session_column_of_run_names_is_rebuilt_from_model_path(tmp_path):
  """Where results/ is a symlink, as in a worktree whose results/ points at the main checkout's, collect.py writes the
  run name instead of the run folder's path (row of 2026-11-11, which found it in analysis/warm_th.py). The analysis
  rebuilds the column from model_path, so every check that opens session.json or an output file still works."""
  root = tmp_path / 'repo'
  run = root / 'results' / 'af3' / '20261219T010203Z_h100_rcd_hfd_r2_01' / 'h100_xla_dtp_f32def_rep2_seed1_fresh'
  (run / '7D5C' / 'af3_output' / '7D5C' / 'seed-1_sample-0').mkdir(parents=True)
  cif = run / '7D5C' / 'af3_output' / '7D5C' / 'seed-1_sample-0' / '7D5C_seed-1_sample-0_model.cif'
  cif.write_text('x')
  d = pd.DataFrame([{'session': run.name, 'run': run.name, 'model_path': str(cif)}])
  out, note = rcn.repair_sessions(d, root)
  assert list(out.session) == ['results/af3/20261219T010203Z_h100_rcd_hfd_r2_01/h100_xla_dtp_f32def_rep2_seed1_fresh']
  assert 'rebuilt from model_path' in note
  again, note2 = rcn.repair_sessions(out, root)                       # a column that is already a path is left alone
  assert note2 == '' and list(again.session) == list(out.session)
  (run / 'session.json').write_text('{"label": "rcd"}')
  assert rcn.session_json(out.iloc[0], root) == {'label': 'rcd'}


def test_a_run_name_that_model_path_does_not_resolve_stops_the_analysis(tmp_path):
  d = pd.DataFrame([{'session': 'h100_xla_dtp_f32def_rep2_seed1_fresh', 'run': 'h100_xla_dtp_f32def_rep2_seed1_fresh',
                     'model_path': ''}])
  with pytest.raises(SystemExit):
    rcn.repair_sessions(d, tmp_path)


@pytest.mark.skipif(not all((p / 'pairs_seed.csv').is_file() for p in (REAL_DTP, rcn.AN / 'h100_20261104')),
                    reason='follow-up 17 or 9 output not present')
def test_with_the_term_set_to_0_the_label_reproduces_the_registered_d_t():
  """On the registered seed pairs, d_t_rcd with RC(Hfd) set to 0 (fu14.zero_like, as follow-up 17 did) gives the
  registered D_T of part_b.csv exactly (10,000 replicates, seed 2026): the label reads the same pairs and computes the
  same quantity, so only the measured RC(Hfd) changes the value."""
  import fu14

  class A:
    dtp, h100, seed, replicates = REAL_DTP, rcn.AN / 'h100_20261104', 2026, 10000
  reg = rcn.registered_pairs('rcd', A)
  b = pd.read_csv(REAL_DTP / 'part_b.csv').assign(source='follow-up 17 part_b.csv')
  zero = fu14.zero_like(reg['HW(Hfd,Afd)']).assign(contrast='RC(Hfd)')
  got = rcn.d_t_rcd(zero, reg, b[b.comparison == rcn.RCD_DT], A)
  assert len(got) == 3
  for r in got.itertuples():
    assert (r.estimate, r.ci_low, r.ci_high) == pytest.approx((r.registered_estimate, r.registered_ci_low,
                                                               r.registered_ci_high), abs=1e-12)
    assert r.reading_recomputed == r.registered_reading and r.same_reading


def test_check_4a_reads_the_float32_trunk_where_the_harness_records_it():
  """The trunk's setting comes from af3_entry_stats.json (bf16 of fu14.settings_of), not from xla_env, which never
  holds AF3_FU13_BFLOAT16, and the default precision means no JAX_DEFAULT_MATMUL_PRECISION (row of 2026-12-18)."""
  assert rcn.rcd_settings_ok('none', {'JAX_PLATFORMS': 'cuda'})
  assert not rcn.rcd_settings_ok(None, {'JAX_PLATFORMS': 'cuda'})
  assert not rcn.rcd_settings_ok('none', {'JAX_DEFAULT_MATMUL_PRECISION': 'highest'})


@pytest.mark.skipif(not list((REPO / 'results' / 'af3').glob('*_h100_rcd_hfd_r2_01/*/7*/af3_entry_stats.json')),
                    reason='follow-up 30 sessions not present')
def test_check_4a_passes_on_a_real_follow_up_30_process():
  import fu14
  stats = sorted((REPO / 'results' / 'af3').glob('*_h100_rcd_hfd_r2_01/*/7*/af3_entry_stats.json'))[-1]
  run, target = stats.parent.parent, stats.parent.name
  bf16, env = fu14.settings_of({'session': str(run), 'target': target}, pathlib.Path('/'))
  assert bf16 == 'none' and rcn.rcd_settings_ok(bf16, env)
