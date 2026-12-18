"""Follow-up 32, the float32 trunk on the Xeon CPU (label f32c; notes/analysis_plan.md section 10, row "Follow-up
experiment 32").

    analysis/.venv/bin/python analysis/f32c.py --samples <collect.py samples.csv of the f32c sessions> --out DIR
        [--fu14 results/analysis/fu14_20261113b] [--fu13 results/analysis/fu13_20261112]
        [--trf results/analysis/trf_20261204] [--cpu60 results/analysis/cpu60_20261018]
        [--main results/analysis/main_20261014/primary_v2] [--a100 ...] [--h100 ...] [--rcc ...]

Sibling of analysis/fu14.py (the float32 trunk on the five accelerators), whose rule and helpers it uses unchanged:
THRESHOLD 5.0 percentage points, agree_reading, agree_table and generality through the module's own pair lists
(fu14.PAIRS, PRIMARY and SECONDARY are set to the pairs of this row while those functions run, then restored, as
analysis/memlimit_ah.py does with analysis/memlimit.py), hw, processes. analysis/fu14.py is not edited.
Condition, from each process's configuration (collect.py unchanged): f32c cpu_xla_f32 -> Cf, the 60 targets, seeds 1
and 2, r1 (120 processes, one per VM). Used as they are, from their analysis folders: the float32 arms V5f, Af and Hf
(follow-up 14), V6f and Gf (follow-up 13), GTf (follow-up 24), restricted to seeds 1 and 2; the bfloat16 arms C
(follow-up 4 on 54 targets and the main study on the other 6), V5, V6, G (main study), A (follow-up 3) and H
(follow-up 9), for the descriptive differences and for F(C).
Checks (item c), before anything is read; the analysis stops if 1 or 2 fails:
  1 every process exits 0 or its failure is recorded;
  2 one machine type, n2-highmem-16, in every session, and the CPU model the bfloat16 CPU sessions recorded
    (session.json records the model, not the minimum CPU platform the launcher asks for; a different model is
    reported and does not stop the analysis, and check 4b lists the kernel and package differences);
  3 completeness: Cf on the 60 targets with seeds 1 and 2, and every float32 arm on the same targets and seeds;
  4 settings: the configuration entry cpu_xla_f32, JAX_DEFAULT_MATMUL_PRECISION=highest in session.json's xla_env,
    global_config_bfloat16 none in af3_entry_stats.json of every process, and the CPU device (4a); the stack of every
    session against the follow-up 4 and follow-up 26 sessions of the arm (4b, xvm.check_stack), any difference listed
    (the image, the kernel and the CPython patch release are expected); reported;
  5 memory: the max RSS of every process against the 128 GiB of n2-highmem-16, every out-of-memory stop listed with
    its cause. M7 on the CPU is the max RSS (section 4) and no float32 CPU process existed, so this check is made
    before any result is read and reported whatever it shows.
Statistics (item d): section 5's target-clustered bootstrap (--replicates 10000, --seed 2026), paired on
(target, seed), per-seed top-1, seeds 1 and 2.
  primary    HW(V5f,Cf), HW(V6f,Cf), HW(Gf,Cf), HW(Af,Cf), HW(Hf,Cf): the top-1 flip rate (primary), the success flip
             rate and flips that matter (secondary), the M4 and M5 medians, the bit-identical fraction;
  secondary  HW(GTf,Cf), the same statistics;
  descriptive HW(Pf,Cf) minus HW(P,C) for every pair whose bfloat16 pair exists (BF16), on the same resampled
             targets (fu13.diff_two); F(C) = C r1 against Cf r1, as F(V5), F(A) and F(H) in follow-up 14; the per-seed
             top-1 success rate (M1) of Cf beside C and beside the float32 arms, on the 60 targets and on the 39
             post-cutoff targets; the main output of each target under Cf and under each float32 arm
             (xvm.main_output_changes); the cost ratios per token bucket (fu13.cost) and the max RSS per bucket.
  RC(Cf) is not measured: wherever a difference of the form [HW(Pf,Cf) minus RC(Cf)] minus [HW(P,C) minus RC(C)] is
  reported, the term RC(Cf) is set to 0 (fu14.zero_like), and the row states that a flip rate is never negative, so
  "reduced" read from it implies "reduced" with the term measured. RC(C) is follow-up 26's.
Reading rules (item e), fixed before the run: a pair agrees if the upper limit of the 95% interval of its top-1 flip
rate is below 5.0 points, "agreement not shown" otherwise; the sentence "the float32 trunk at the highest matmul
precision makes the Xeon CPU agree with every accelerator of the study" is written only if all five primary pairs
agree, each at its own 95% level (an intersection-union test, no multiplicity correction), and otherwise the pairs
that agree and those that do not are named. The registered readings of the C pairs and of follow-up 14 stand whatever
this shows.
Outputs in --out: checks.csv, checks_detail.csv, completeness.csv, contrasts.csv, agree.csv, minus_bf16.csv, f_c.csv,
success.csv, main_output.csv, memory.csv, cost.csv, stack.csv, pairs_seed.csv, pairs_sample.csv, counts.csv,
report.md.
"""
import argparse
import contextlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import contrasts  # noqa: E402
import cutoff  # noqa: E402
import followup34 as f34  # noqa: E402
import fu13  # noqa: E402
import fu14  # noqa: E402
import rcn  # noqa: E402
import winners  # noqa: E402
import xvm  # noqa: E402

AN = REPO / 'results' / 'analysis'
SEEDS = [1, 2]
MACHINE = 'n2-highmem-16'
# session.json records no minimum CPU platform; it records the CPU model, and the follow-up 4 and follow-up 26
# sessions of the arm all record this one (checked in results/af3 before this module was written).
CPU_MODEL = 'Intel(R) Xeon(R) CPU @ 2.60GHz'
RSS_LIMIT_GIB = 128.0                      # n2-highmem-16
PRIMARY = [('V5f', 'Cf'), ('V6f', 'Cf'), ('Gf', 'Cf'), ('Af', 'Cf'), ('Hf', 'Cf')]
SECONDARY = [('GTf', 'Cf')]
PAIRS = PRIMARY + SECONDARY
# float32 pair -> (bfloat16 pair, the analysis folder whose pairs_seed.csv holds it); HW(GT,C) was never measured
BF16 = {('V5f', 'Cf'): ('HW(V5,C)', 'cpu60'), ('V6f', 'Cf'): ('HW(V6,C)', 'cpu60'),
        ('Gf', 'Cf'): ('HW(G,C)', 'cpu60'), ('Af', 'Cf'): ('HW(A,C)', 'cpu60')}
# the float32 arms and where they come from: (analysis folder argument, label in it, configuration)
FLOAT32 = {'V5f': ('fu14', 'f32', 'tpu_xla_fu13_f32'), 'Af': ('fu14', 'f32', 'a100_xla_fu14_f32'),
           'Hf': ('fu14', 'f32', 'h100_xla_fu14_f32'), 'V6f': ('fu13', 'why', 'tpu_xla_fu13_f32'),
           'Gf': ('fu13', 'why', 'l4_xla_fu13_f32'), 'GTf': ('trf', 'trf', 'l4_triton_fu24_f32')}
SAMPLE_CODE = {'V5f': 'V5h', 'V6f': 'V6h', 'Gf': 'Gh', 'GTf': 'GTh', 'Af': 'Ah', 'Hf': 'Hh'}
AGREE_SENTENCE = ('the float32 trunk at the highest matmul precision makes the Xeon CPU agree with every accelerator '
                  'of the study')


@contextlib.contextmanager
def pairs_of_this_row():
  """fu14.PAIRS, PRIMARY and SECONDARY set to the pairs of follow-up 32 while fu14's functions run, then restored."""
  saved = (fu14.PAIRS, fu14.PRIMARY, fu14.SECONDARY)
  fu14.PAIRS, fu14.PRIMARY, fu14.SECONDARY = PAIRS, PRIMARY, SECONDARY
  try:
    yield
  finally:
    fu14.PAIRS, fu14.PRIMARY, fu14.SECONDARY = saved


def specs():
  s = [(fu14.hw(p, q), 'HW', (p, 'r1'), (q, 'r1'), (p, q) in PRIMARY) for p, q in PAIRS]
  s += [('F(C)', 'F', ('C', 'r1'), ('Cf', 'r1'), False)]
  return s


# ---------------------------------------------------------------- loading

def load_f32c(path, root=REPO):
  d = pd.read_csv(path, low_memory=False)
  d = d[(d.label == 'f32c') & (d.num_recycles == 10) & (d.num_diffusion_samples == 5)].copy()
  d, note = rcn.repair_sessions(d, root)
  if note:
    print(f'>> {note}', flush=True)
  bad = sorted(set(d.config) - {'cpu_xla_f32'})
  if bad:
    raise SystemExit(f'sessions of label f32c with configurations not of follow-up 32: {bad}')
  if not (d.repetition == 'r1').all():
    raise SystemExit(f'f32c processes with repetitions other than r1: {sorted(set(d.repetition) - {"r1"})}')
  d['condition'] = 'Cf'
  return d


def load_float32(args):
  """The float32 arms of follow-ups 13, 14 and 24 on seeds 1 and 2, r1."""
  frames = []
  for arm, (where, label, config) in FLOAT32.items():
    path = rcn.read_optional(pathlib.Path(getattr(args, where)) / 'samples.csv')
    if path is None:
      continue
    g = path[(path.label == label) & (path.config == config) & (path.platform == SAMPLE_CODE[arm])
             & (path.repetition == 'r1') & path.seed.isin(SEEDS) & (path.num_recycles == 10)
             & (path.num_diffusion_samples == 5)].copy()
    g['condition'] = arm
    frames.append(g)
  return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_bf16(args):
  """The bfloat16 arms for F(C) and the descriptive differences: C (follow-up 4 and the main study) and V5, V6, G,
  A and H, r1, seeds 1 and 2."""
  frames = []
  c = rcn.read_optional(pathlib.Path(args.cpu60) / 'samples.csv')
  if c is not None:
    c = f34.load_samples(pathlib.Path(args.cpu60) / 'samples.csv', ['cpu60'])
    frames.append(c[(c.condition == 'C') & (c.repetition == 'r1') & c.seed.isin(SEEDS)])
  m = rcn.read_optional(pathlib.Path(args.main) / 'samples.csv')
  if m is not None:
    m = f34.load_samples(pathlib.Path(args.main) / 'samples.csv', ['main'])
    frames.append(m[m.condition.isin(['C', 'V5', 'V6', 'G']) & (m.repetition == 'r1') & m.seed.isin(SEEDS)])
  for where, conds in (('a100', ['A']), ('h100', ['H'])):
    p = pathlib.Path(getattr(args, where))
    if (p / 'samples.csv').is_file():
      g = f34.load_samples(p / 'samples.csv', [where])
      frames.append(g[g.condition.isin(conds) & (g.repetition == 'r1') & g.seed.isin(SEEDS)])
  return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def registered_pairs(args):
  """The registered bfloat16 seed pairs the descriptive differences use: {name: frame}."""
  out = {}
  c = rcn.read_optional(pathlib.Path(args.cpu60) / 'pairs_seed.csv')
  if c is not None:
    for name in {n for n, _ in BF16.values()}:
      g = c[c.contrast == name]
      if len(g):
        out[name] = g
  return out


# ---------------------------------------------------------------- checks

def check_machine(d):
  rows = []
  types = sorted(d.machine_type.dropna().astype(str).unique())
  rows.append({'check': f'2 one machine type, {MACHINE}', 'condition': 'Cf', 'value': ', '.join(types),
               'detail': 'pass' if types == [MACHINE] else f'FAIL: expected {MACHINE}'})
  cpus = sorted({str(((rcn.session_json({'session': s}) or {}).get('host') or {}).get('cpu', ''))
                 for s in d.session.unique()})
  rows.append({'check': '2b the recorded CPU model is the one of the bfloat16 CPU sessions', 'condition': 'Cf',
               'value': ', '.join(c for c in cpus if c) or 'not recorded',
               'detail': 'pass' if cpus == [CPU_MODEL]
               else f'reported: expected {CPU_MODEL} (the minimum CPU platform asked for is in launch_record.txt, '
               'and the kernel and packages are compared in check 4b)'})
  return rows


def entry_stats(row, root=REPO):
  """af3_entry_stats.json of one process's run folder, or {}."""
  for name in ('af3_entry_stats.json',):
    f = root / str(row['session']) / str(row.get('run') or '') / name
    if f.is_file():
      return json.loads(f.read_text())
    for cand in (root / str(row['session'])).glob(f'*/*/{name}'):
      return json.loads(cand.read_text())
  return {}


def want_settings(r, sj, settings):
  """Check 4a. The trunk's setting is fu13.global_config_bfloat16 of the process's af3_entry_stats.json, as
  fu14.settings_of reads it from the run folder (bf16). The first version read the file one folder too high, where the
  'session' column already holds the run folder, found nothing and reported 0 of 120 processes (row of 2026-12-18)."""
  bf16, env = settings
  ok = (r.get('config') == 'cpu_xla_f32' and env.get('JAX_DEFAULT_MATMUL_PRECISION') == 'highest'
        and str(bf16) == 'none'
        and str(r.get('device_kind', '')).lower().startswith('cpu'))
  return ok, (f'config {r.get("config")}, JAX_DEFAULT_MATMUL_PRECISION '
              f'{env.get("JAX_DEFAULT_MATMUL_PRECISION", "absent")}, global_config_bfloat16 '
              f'{bf16 if bf16 is not None else "not recorded"}, device {r.get("device_kind")}')


def check_settings(d, root=REPO):
  return rcn.check_process(d, '4a the configuration, the matmul precision, the float32 trunk and the CPU device in '
                           'every process', want_settings, root)


def memory_table(proc):
  """The max RSS of every Cf process per token bucket, against the memory of n2-highmem-16 (check 5, M7)."""
  rows = []
  if not len(proc):
    return pd.DataFrame(rows)
  g = proc[proc.condition == 'Cf']
  for bucket, gg in g.groupby('bucket'):
    rss = (gg.max_rss_bytes.dropna() / 2 ** 30) if 'max_rss_bytes' in gg else pd.Series(dtype=float)
    rows.append({'condition': 'Cf', 'bucket': int(bucket), 'n': len(gg),
                 'max_rss_gib_median': rss.median() if len(rss) else np.nan,
                 'max_rss_gib_max': rss.max() if len(rss) else np.nan, 'limit_gib': RSS_LIMIT_GIB,
                 'share_of_limit_max': (rss.max() / RSS_LIMIT_GIB) if len(rss) else np.nan,
                 'out_of_memory': int(gg.failure.astype(str).str.contains('oom|memory', case=False).sum())
                 if 'failure' in gg else 0})
  return pd.DataFrame(rows)


def check_memory(mem):
  if not len(mem):
    return [{'check': f'5 the max RSS of every process against the {RSS_LIMIT_GIB:.0f} GiB of {MACHINE}',
             'condition': 'Cf', 'value': 'no process', 'detail': 'reported'}]
  worst = mem.max_rss_gib_max.max()
  oom = int(mem.out_of_memory.sum())
  return [{'check': f'5 the max RSS of every process against the {RSS_LIMIT_GIB:.0f} GiB of {MACHINE}',
           'condition': 'Cf', 'value': f'largest max RSS {worst:.1f} GiB '
           f'({100 * worst / RSS_LIMIT_GIB:.0f}% of the limit), {oom} out-of-memory stops',
           'detail': 'reported'}]


# ---------------------------------------------------------------- readings

def minus_bf16_table(sp, reg, args):
  """HW(Pf,Cf) minus HW(P,C), on the same resampled targets (descriptive)."""
  rows = []
  for pair in PAIRS:
    if pair not in BF16:
      continue
    name, _ = BF16[pair]
    if name not in reg:
      continue
    for stat in contrasts.FLIP_STATS:
      rows.append({'comparison': f'{fu14.hw(*pair)} minus {name}', 'statistic': stat,
                   **fu13.diff_two(sp[sp.contrast == fu14.hw(*pair)], reg[name], stat, args.seed, args.replicates)})
  return pd.DataFrame(rows)


def success_table(ok, conds, args):
  """M1, the per-seed top-1 success rate of every condition at r1 (fu13.success_rates), on all the targets of the run
  and on the post-cutoff targets alone (cutoff.release_table, released after 2021-09-30)."""
  pairs = [(c, 'r1') for c in conds]
  all_t = fu13.success_rates(ok, pairs, args.seed, args.replicates).assign(targets='all targets of the run')
  rel = cutoff.release_table()
  post = set(rel[rel.post_cutoff].pdb_id)
  sub = ok[ok.target.isin(post)]
  if not len(sub):
    return all_t
  later = fu13.success_rates(sub, pairs, args.seed, args.replicates).assign(
      targets=f'released after {cutoff.CUTOFF}')
  return pd.concat([all_t, later], ignore_index=True)


def main_output_table(ok, new_cond, ref_conds):
  """Per reference arm, the targets whose main output (winners.main_output over the seeds both sides ran) is a
  different (seed, sample) under Cf, and those whose main output's success differs. Descriptive; the shape of
  xvm.main_output_changes, which compares two repetitions of one condition, for two conditions at r1."""
  rows = []
  a = xvm.main_outputs(ok, new_cond, 'r1')
  for c in ref_conds:
    b = xvm.main_outputs(ok, c, 'r1')
    targets = sorted(set(a) & set(b))
    changed, succ = [], []
    for t in targets:
      seeds = sorted(set(a[t].seed) & set(b[t].seed))
      if not seeds:
        continue
      xa = winners.main_output(a[t][a[t].seed.isin(seeds)])
      xb = winners.main_output(b[t][b[t].seed.isin(seeds)])
      if (int(xa.seed), int(xa['sample'])) != (int(xb.seed), int(xb['sample'])):
        changed.append(t)
      if bool(xa.m1_success == True) != bool(xb.m1_success == True):  # noqa: E712
        succ.append(t)
    rows.append({'condition': new_cond, 'sides': f'{new_cond} r1 against {c} r1', 'targets': len(targets),
                 'main_output_differs': len(changed), 'success_differs': len(succ),
                 'targets_differ': ' '.join(changed)})
  return pd.DataFrame(rows)


def generality(agree):
  a = agree[agree.role == 'primary']
  if len(a) == len(PRIMARY) and (a.reading == 'agree').all():
    return AGREE_SENTENCE + f' (all {len(PRIMARY)} primary pairs agree)'
  return ('not shown for every accelerator: agree ' + (', '.join(a[a.reading == 'agree'].pair) or 'none')
          + '; not ' + (', '.join(a[a.reading != 'agree'].pair) or 'none'))


# ---------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--samples', required=True)
  ap.add_argument('--fu14', default=str(AN / 'fu14_20261113b'))
  ap.add_argument('--fu13', default=str(AN / 'fu13_20261112'))
  ap.add_argument('--trf', default=str(AN / 'trf_20261204'))
  ap.add_argument('--cpu60', default=str(AN / 'cpu60_20261018'))
  ap.add_argument('--main', default=str(AN / 'main_20261014' / 'primary_v2'))
  ap.add_argument('--a100', default=str(AN / 'a100_20261018'))
  ap.add_argument('--h100', default=str(AN / 'h100_20261104'))
  ap.add_argument('--rcc', default=str(AN / 'rcc_20261204'), help='follow-up 26, for RC(C) in the report')
  ap.add_argument('--targets', default=str(REPO / 'targets' / 'posebusters_subset.csv'))
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  targets = sorted(pd.read_csv(args.targets, dtype=str).pdb_id)

  d = load_f32c(args.samples)
  chk = fu13.check_exit(d) + check_machine(d)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  if any(str(r['detail']).startswith('FAIL') for r in chk):
    raise SystemExit('check 1 or 2 failed (checks.csv); nothing is compared')
  f32 = load_float32(args)
  bf16 = load_bf16(args)
  okall = f34.union(d, pd.concat([x for x in (f32, bf16) if len(x)], ignore_index=True)) \
      if len(f32) or len(bf16) else f34.sample_rows(d)
  conds = ['Cf'] + [a for a in FLOAT32 if (okall.condition == a).any()]
  comp = rcn.planned_completeness(okall, [(c, 'r1', s, targets) for c in conds for s in SEEDS])
  s4, det4 = check_settings(d)
  new_s = {'Cf': [xvm.session_name(s) for s in d.session]}
  ref_s = {'Cf': [xvm.session_name(s) for s in bf16[bf16.condition == 'C'].session]} if len(bf16) else {}
  s4b, stack = xvm.check_stack(new_s, ref_s, '4b stack of every session against the bfloat16 CPU sessions')
  proc = fu14.processes(okall[okall.repetition == 'r1'])
  mem = memory_table(proc)
  chk += s4 + s4b + check_memory(mem)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  pd.DataFrame(det4).to_csv(out / 'checks_detail.csv', index=False)

  sp, sm, cons, counts = f34.build(okall, specs())
  con = contrasts.summarize(sp, sm, cons, args) if len(sp) else pd.DataFrame()
  with pairs_of_this_row():
    agree = fu14.agree_table(con)
  reg = registered_pairs(args)
  minus = minus_bf16_table(sp, reg, args)
  f_c = con[con.contrast == 'F(C)'] if len(con) else pd.DataFrame()
  succ = success_table(okall, conds, args) if len(okall) else pd.DataFrame()
  mo = main_output_table(okall, 'Cf', [a for a in conds if a != 'Cf']) if len(conds) > 1 else pd.DataFrame()
  cst = fu13.cost(proc, [('Cf', 'C')]) if len(proc) else pd.DataFrame()
  stmt = generality(agree)
  outputs = {'completeness': comp, 'contrasts': con, 'agree': agree, 'minus_bf16': minus, 'f_c': f_c,
             'success': succ, 'main_output': mo, 'memory': mem, 'cost': cst, 'stack': stack, 'pairs_seed': sp,
             'pairs_sample': sm, 'counts': counts}
  for name, df in outputs.items():
    df.to_csv(out / f'{name}.csv', index=False)
  (out / 'report.md').write_text(report(chk, comp, agree, stmt, con, minus, f_c, mem, cst, mo))
  print((out / 'report.md').read_text())
  return 0


def report(chk, comp, agree, stmt, con, minus, f_c, mem, cst, mo):
  pct, num = f34.pct, f34.num
  L = ['# Follow-up 32: the float32 trunk on the Xeon CPU', '',
       'notes/analysis_plan.md section 10, row "Follow-up experiment 32" (label f32c); reported whatever it shows.',
       '', '## Checks', '', '| check | condition | value | result |', '|---|---|---|---|']
  L += [f'| {r["check"]} | {r["condition"]} | {r["value"]} | {r["detail"]} |' for r in chk]
  inc = comp[comp.status != 'complete']
  L += ['', f'Completeness: {len(comp) - len(inc)} of {len(comp)} planned (condition, r1, seed) cells complete'
        + ('' if inc.empty else '; not complete: ' + ', '.join(
            f'{r.condition} seed {r.seed} ({r.targets_with_5_samples}/{r.planned_targets}, {r.status})'
            for r in inc.itertuples())) + '.', '',
        '## Agreement of the Xeon CPU with the float32 arms (rule e1)', '',
        '| pair | role | top-1 flip | 95% CI | threshold | n | reading |', '|---|---|---|---|---|---|---|']
  L += [f'| {r.pair} | {r.role} | {pct(r.flip_top1)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {pct(r.threshold)} | '
        f'{r.n} | **{r.reading}** |' for r in agree.itertuples()]
  L += ['', f'Generality (rule e2): {stmt}.', '']
  if len(mem):
    L += ['## Memory of the float32 trunk on the Xeon (check 5, M7)', '',
          '| bucket | n | max RSS median GiB | max RSS largest GiB | share of the limit | out-of-memory stops |',
          '|---|---|---|---|---|---|']
    L += [f'| {r.bucket} | {r.n} | {num(r.max_rss_gib_median)} | {num(r.max_rss_gib_max)} | '
          f'{pct(r.share_of_limit_max)} | {r.out_of_memory} |' for r in mem.itertuples()]
    L += ['']
  if len(f_c):
    L += ['## F(C): the bfloat16 arm against the float32 arm on the Xeon', '',
          '| statistic | estimate | 95% CI | n | targets |', '|---|---|---|---|---|']
    keep = f_c[f_c.statistic.isin(contrasts.FLIP_STATS + ['bit_identical_fraction'])]
    L += [f'| {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n} | {r.n_targets} |'
          for r in keep.itertuples()]
    L += ['']
  if len(minus):
    L += ['## HW(Pf,Cf) minus HW(P,C) (descriptive, the same resampled targets)', '',
          '| comparison | statistic | estimate | 95% CI | targets |', '|---|---|---|---|---|']
    L += [f'| {r.comparison} | {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | '
          f'{r.n_targets} |' for r in minus.itertuples()]
    L += ['']
  if len(cst):
    L += ['## Cost (descriptive, r1 processes)', '',
          '| new / reference | bucket | wall ratio | compiled memory ratio | peak reserved ratio | n |',
          '|---|---|---|---|---|---|']
    L += [f'| {r.new} / {r.reference} | {r.bucket} | {num(r.wall_ratio)} | {num(r.compiled_memory_ratio)} | '
          f'{num(r.peak_reserved_ratio)} | {r.n_new}, {r.n_reference} |' for r in cst.itertuples()]
    L += ['']
  if len(mo):
    L += ['## Main output (descriptive)', '', '| sides | targets | main output differs | its success differs |',
          '|---|---|---|---|']
    L += [f'| {r.sides} | {r.targets} | {r.main_output_differs} | {r.success_differs} |' for r in mo.itertuples()]
  return '\n'.join(L) + '\n'


if __name__ == '__main__':
  sys.exit(main())
