"""AlphaFold 3's main output at five seeds with the float32 trunk on the five accelerators (section 10, row of 2026-11-27,
label mainout): a post hoc analysis of frozen outputs, asked by the external reviewers of 27 November 2026 after every
result had been read, descriptive whatever it shows. No run and no cloud resource.

    analysis/.venv/bin/python analysis/main_output_f32.py --main . --out results/analysis/mainout_<DATE> \\
        [--replicates 10000] [--seed 2026] [--jobs 8]

Question: Recommendation 6 of the paper (the float32 trunk at the highest matrix-product precision) is read per seed.
How often does AlphaFold 3's main output, the sample with the highest ranking score over five seeds and their 25
samples, differ between two accelerators with this trunk, how far apart are the two returned poses, and how often does
the success of the main output change? The same numbers with the bfloat16 trunk at the default precision are the
comparison.
Inputs, relative to --main (the checkout that holds results/ and the AlphaFold 3 output folders under results/af3/):
  float32 trunk, highest precision (r1, 60 targets, seeds 1 to 5):
    results/analysis/fu14_20261113b/samples.csv   V5h (tpu_xla_fu13_f32), Ah (a100_xla_fu14_f32), Hh (h100_xla_fu14_f32)
    results/analysis/fu13_20261112/samples.csv    V6h (tpu_xla_fu13_f32), Gh (l4_xla_fu13_f32)
  bfloat16 trunk, default precision (r1, 60 targets, seeds 1 to 5):
    results/analysis/main_20261014/primary_v2/samples.csv   V5, V6, G
    results/analysis/a100_20261018/samples.csv              A (a100_xla)
    results/analysis/h100_20261104/samples.csv              H (h100_xla)
Arms are the paper's V5f, V6f, Gf, Af, Hf and V5, V6, G, A, H. Rows are kept at num_recycles 10 and
num_diffusion_samples 5; every arm must hold 60 targets x 5 seeds x 5 samples, or the analysis stops.
Definitions (unchanged from analysis/winners.py): main output, winners.main_output (highest full-precision
ranking_score over the 25 samples, exact ties to the lowest (seed, sample)); success, m1_success (a missing M1 is not a
success, as in the paper); pose RMSD, winners.pose_rmsd_real (score_ligand.pair_divergence through
contrasts.divergence: the ligand RMSD between the two returned samples after their pockets are superposed, 0 when the
coordinates are identical as written; not computable on the three glycan targets).
Statistics per trunk and pair (the 10 pairs of the five accelerators): main output changes (targets, share), success of
the main output changes (targets, share); pose RMSD median, 90th percentile and maximum over all targets and over the
targets whose main output changed, and the share of pose RMSD above 2 A (winners.summarize); per arm, the success rate
of the main output; per trunk, the share of targets on which all five accelerators return the same (seed, sample).
Intervals: 95% percentile intervals from the bootstrap over targets (contrasts.boot_ci, --replicates, a fresh generator
from --seed for every statistic). Descriptive; no reading rule.
Checks (1 to 3 stop the analysis): 1, every arm holds 60 targets with seeds 1 to 5 and samples 0 to 4; 2, the
bfloat16 main output changes 16 times between the v5e and the v6e and 25 times between the v6e and the L4 (the paper's
Results IV-B); 3, the bfloat16 success rates of the main output are 70.0% on the v6e and 76.7% on the L4 (Supplementary
Table S35); 4 (reported), the bfloat16 H100 against A100 count of results/analysis/winners_20261114/units_target.csv.
Outputs in --out: units.csv, pairs.csv, arms.csv, agreement.csv, poses.csv, checks.csv, errors.csv, inputs.tsv,
meta.json, report.md.
"""
import argparse
import itertools
import json
import pathlib
import platform as pyplatform
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'harness'))
import contrasts  # noqa: E402
import winners as w  # noqa: E402

AN = 'results/analysis'
FU14 = f'{AN}/fu14_20261113b/samples.csv'
FU13 = f'{AN}/fu13_20261112/samples.csv'
MAIN = f'{AN}/main_20261014/primary_v2/samples.csv'
A100 = f'{AN}/a100_20261018/samples.csv'
H100 = f'{AN}/h100_20261104/samples.csv'
WINNERS = f'{AN}/winners_20261114/units_target.csv'
# arm -> (file, platform, config); every arm is r1
ARMS = {'float32': {'V5': (FU14, 'V5h', 'tpu_xla_fu13_f32'), 'V6': (FU13, 'V6h', 'tpu_xla_fu13_f32'),
                    'G': (FU13, 'Gh', 'l4_xla_fu13_f32'), 'A': (FU14, 'Ah', 'a100_xla_fu14_f32'),
                    'H': (FU14, 'Hh', 'h100_xla_fu14_f32')},
        'bfloat16': {'V5': (MAIN, 'V5', 'tpu_xla'), 'V6': (MAIN, 'V6', 'tpu_xla'), 'G': (MAIN, 'G', 'l4_xla'),
                     'A': (A100, 'A', 'a100_xla'), 'H': (H100, 'H', 'h100_xla')}}
ACCEL = ['V5', 'V6', 'G', 'A', 'H']
NAMES = {'V5': 'v5e', 'V6': 'v6e', 'G': 'L4', 'A': 'A100', 'H': 'H100'}
PAIRS = list(itertools.combinations(ACCEL, 2))
SEEDS, K, N_TARGETS = [1, 2, 3, 4, 5], 5, 60
CHECK_COUNTS = {('bfloat16', 'V5', 'V6'): 16, ('bfloat16', 'V6', 'G'): 25}
CHECK_SUCCESS = {('bfloat16', 'V6'): 42, ('bfloat16', 'G'): 46}      # 70.0% and 76.7% of 60 targets
COLUMNS = ['platform', 'repetition', 'config', 'target', 'seed', 'sample', 'num_recycles', 'num_diffusion_samples',
           'ranking_score', 'm1_success', 'm1_ligand_rmsd', 'm1_pb_valid', 'model_path']


def load_arm(root, path, platform, config):
  d = pd.read_csv(pathlib.Path(root) / path, usecols=lambda c: c in COLUMNS, low_memory=False)
  d = d[(d.platform == platform) & (d.repetition == 'r1') & (d.config == config) & (d.num_recycles == 10)
        & (d.num_diffusion_samples == K) & d['sample'].notna() & d.seed.isin(SEEDS)].copy()
  d['seed'], d['sample'] = d.seed.astype(int), d['sample'].astype(int)
  # absolute paths: contrasts.divergence resolves a relative path against this repository, which in a worktree does
  # not hold results/af3/
  d['model_path'] = [str((pathlib.Path(root) / p).resolve()) for p in d.model_path]
  return d


def check_arm(d, trunk, arm):
  """Check 1: 60 targets, each with seeds 1 to 5 and samples 0 to 4 once, and a ranking score everywhere."""
  if d.target.nunique() != N_TARGETS:
    raise SystemExit(f'check 1: {trunk} {arm}: {d.target.nunique()} targets, not {N_TARGETS}')
  if d.duplicated(['target', 'seed', 'sample']).any() or len(d) != N_TARGETS * len(SEEDS) * K:
    raise SystemExit(f'check 1: {trunk} {arm}: {len(d)} rows, not {N_TARGETS * len(SEEDS) * K} distinct samples')
  if d.ranking_score.isna().any():
    raise SystemExit(f'check 1: {trunk} {arm}: a sample without ranking_score')


def success(x):
  return str(x.get('m1_success')) == 'True'


def main_outputs(arms):
  """{(trunk, arm): {target: row of the main output}}."""
  out = {}
  for (trunk, arm), d in arms.items():
    out[(trunk, arm)] = {t: w.main_output(g) for t, g in d.groupby('target')}
  return out


def unit_rows(mo):
  rows = []
  for trunk in ARMS:
    for a, b in PAIRS:
      ma, mb = mo[(trunk, a)], mo[(trunk, b)]
      if set(ma) != set(mb):
        raise SystemExit(f'check 1: {trunk} {a} and {b} have different targets')
      for t in sorted(ma):
        xa, xb = ma[t], mb[t]
        ta, tb = (int(xa.seed), int(xa['sample'])), (int(xb.seed), int(xb['sample']))
        r = w.unit_row(trunk, f'{a}-{b}', 'target', t, len(SEEDS), xa, xb, ta, tb)
        r.update({'success_a': success(xa), 'success_b': success(xb), 'success_changed': success(xa) != success(xb)})
        rows.append(r)
  return pd.DataFrame(rows)


def share_ci(values, args):
  groups = [[float(v)] for v in values]
  lo, hi = contrasts.boot_ci(groups, contrasts.mean, np.random.default_rng(args.seed), args.replicates)
  return float(np.mean(values)), lo, hi


def pair_table(df, args):
  rows = []
  for (trunk, pair), g in df.groupby(['source', 'contrast'], sort=False):
    ch, chl, chh = share_ci(g.changed.astype(float).values, args)
    sc, scl, sch = share_ci(g.success_changed.astype(float).values, args)
    a, b = pair.split('-')
    rows.append({'trunk': trunk, 'pair': pair, 'a': NAMES[a], 'b': NAMES[b], 'targets': len(g),
                 'changed_n': int(g.changed.sum()), 'changed_share': ch, 'changed_ci_low': chl, 'changed_ci_high': chh,
                 'success_changed_n': int(g.success_changed.sum()), 'success_changed_share': sc,
                 'success_changed_ci_low': scl, 'success_changed_ci_high': sch})
  return pd.DataFrame(rows)


def arm_table(mo, args):
  rows = []
  for (trunk, arm), m in mo.items():
    s, lo, hi = share_ci([success(x) for _, x in sorted(m.items())], args)
    rows.append({'trunk': trunk, 'arm': arm, 'accelerator': NAMES[arm], 'targets': len(m),
                 'success_n': int(sum(success(x) for x in m.values())), 'success_rate': s, 'ci_low': lo, 'ci_high': hi})
  return pd.DataFrame(rows)


def agreement_table(mo, args):
  rows = []
  for trunk in ARMS:
    targets = sorted(mo[(trunk, ACCEL[0])])
    same = [len({(int(mo[(trunk, a)][t].seed), int(mo[(trunk, a)][t]['sample'])) for a in ACCEL}) == 1
            for t in targets]
    succ = [len({success(mo[(trunk, a)][t]) for a in ACCEL}) == 1 for t in targets]
    s, lo, hi = share_ci(same, args)
    u, ulo, uhi = share_ci(succ, args)
    rows.append({'trunk': trunk, 'targets': len(targets), 'all_five_same_n': int(sum(same)),
                 'all_five_same_share': s, 'ci_low': lo, 'ci_high': hi, 'all_five_same_success_n': int(sum(succ)),
                 'all_five_same_success_share': u, 'success_ci_low': ulo, 'success_ci_high': uhi})
  return pd.DataFrame(rows)


def checks_table(pairs, arms_t, root):
  rows = []
  for (trunk, a, b), n in CHECK_COUNTS.items():
    got = int(pairs[(pairs.trunk == trunk) & (pairs.pair == f'{a}-{b}')].changed_n.iloc[0])
    if got != n:
      raise SystemExit(f'check 2: {trunk} {a}-{b}: main output changes on {got} targets, the paper says {n}')
    rows.append({'check': '2 main output changes', 'item': f'{trunk} {a}-{b}', 'value': f'{got} of 60',
                 'detail': f'equals the paper\'s {n}'})
  for (trunk, arm), n in CHECK_SUCCESS.items():
    got = int(arms_t[(arms_t.trunk == trunk) & (arms_t.arm == arm)].success_n.iloc[0])
    if got != n:
      raise SystemExit(f'check 3: {trunk} {arm}: main output succeeds on {got} targets, the paper says {n}')
    rows.append({'check': '3 success of the main output', 'item': f'{trunk} {arm}', 'value': f'{got} of 60',
                 'detail': f'equals the paper\'s {n}'})
  if root is not None and (pathlib.Path(root) / WINNERS).exists():
    wt = pd.read_csv(pathlib.Path(root) / WINNERS)
    wt = wt[wt.contrast == 'HW(H,A)']
    got = int(pairs[(pairs.trunk == 'bfloat16') & (pairs.pair == 'A-H')].changed_n.iloc[0])
    rows.append({'check': '4 H100 against A100 (reported)', 'item': 'bfloat16 A-H',
                 'value': f'{got} of 60', 'detail': f'winners_20261114: {int(wt.changed.sum())} of {len(wt)}'})
  return pd.DataFrame(rows)


def report(pairs, arms_t, agree, poses, chk, args):
  def pct(x):
    return f'{100 * x:.1f}'
  L = ['# Main output at five seeds with the float32 trunk (label mainout)', '',
       'Post hoc, descriptive, computed on frozen outputs after every result had been read (external reviewers of '
       f'27 November 2026). 95% percentile intervals over targets ({args.replicates} replicates, seed {args.seed}).', '',
       '| trunk | pair | main output changes | success of the main output changes |', '|---|---|---|---|']
  for r in pairs.itertuples():
    L.append(f'| {r.trunk} | {r.a} vs {r.b} | {r.changed_n} of {r.targets}, {pct(r.changed_share)}% '
             f'[{pct(r.changed_ci_low)}, {pct(r.changed_ci_high)}] | {r.success_changed_n} of {r.targets}, '
             f'{pct(r.success_changed_share)}% [{pct(r.success_changed_ci_low)}, {pct(r.success_changed_ci_high)}] |')
  L += ['', '| trunk | accelerator | success of the main output |', '|---|---|---|']
  L += [f'| {r.trunk} | {r.accelerator} | {r.success_n} of {r.targets}, {pct(r.success_rate)}% [{pct(r.ci_low)}, '
        f'{pct(r.ci_high)}] |' for r in arms_t.itertuples()]
  L += ['', '| trunk | all five accelerators return the same sample | all five agree on success |', '|---|---|---|']
  L += [f'| {r.trunk} | {r.all_five_same_n} of {r.targets}, {pct(r.all_five_same_share)}% [{pct(r.ci_low)}, '
        f'{pct(r.ci_high)}] | {r.all_five_same_success_n} of {r.targets}, {pct(r.all_five_same_success_share)}% '
        f'[{pct(r.success_ci_low)}, {pct(r.success_ci_high)}] |' for r in agree.itertuples()]
  L += ['', '## Pose RMSD between the two returned samples (A)', '',
        '| trunk | pair | stratum | units with pose RMSD | median [CI] | max (target) | above 2 A |', '|---|---|---|---|---|---|---|']
  for r in poses.to_dict('records'):
    mx = r.get('pose_rmsd_max', float('nan'))
    L.append(f'| {r["source"]} | {r["contrast"]} | {r["stratum"]} | {r["units_with_pose_rmsd"]} | '
             f'{w.fmt(r["pose_rmsd_median"])} [{w.fmt(r["pose_rmsd_median_ci_low"])}, {w.fmt(r["pose_rmsd_median_ci_high"])}] | '
             f'{w.fmt(mx)} ({r.get("pose_rmsd_max_target", "") if mx == mx else ""}) | '
             f'{r["distinct_n"]} of {r["distinct_of"]} |')
  L += ['', '## Checks', ''] + [f'- {r.check}, {r.item}: {r.value} ({r.detail})' for r in chk.itertuples()]
  return '\n'.join(L) + '\n'


def run(arms, out, args, inputs=(), root=None):
  out = pathlib.Path(out)
  out.mkdir(parents=True, exist_ok=True)
  for (trunk, arm), d in arms.items():
    check_arm(d, trunk, arm)
  mo = main_outputs(arms)
  df = w.add_pose_rmsd(unit_rows(mo), getattr(args, 'jobs', 1))
  pairs = pair_table(df, args)
  arms_t = arm_table(mo, args)
  agree = agreement_table(mo, args)
  poses = w.summarize(df, args.replicates, args.seed)
  chk = checks_table(pairs, arms_t, root)
  df.to_csv(out / 'units.csv', index=False)
  pairs.to_csv(out / 'pairs.csv', index=False)
  arms_t.to_csv(out / 'arms.csv', index=False)
  agree.to_csv(out / 'agreement.csv', index=False)
  poses.to_csv(out / 'poses.csv', index=False)
  chk.to_csv(out / 'checks.csv', index=False)
  df[df.pose_error.notna()][['source', 'contrast', 'target', 'pose_error']].to_csv(out / 'errors.csv', index=False)
  if root is not None:
    (out / 'inputs.tsv').write_text(''.join(f'{p}\t{w.sha256(pathlib.Path(root) / p)}\n' for p in inputs))
  (out / 'report.md').write_text(report(pairs, arms_t, agree, poses, chk, args))
  return df, pairs, arms_t, agree, poses, chk


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--main', default='.', help='the checkout that holds results/')
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  ap.add_argument('--jobs', type=int, default=8)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  if (out / 'pairs.csv').exists():
    raise SystemExit(f'{out}/pairs.csv exists; the output folder must be new')
  arms = {(trunk, arm): load_arm(args.main, *spec) for trunk, a in ARMS.items() for arm, spec in a.items()}
  inputs = sorted({spec[0] for a in ARMS.values() for spec in a.values()})
  run(arms, out, args, inputs, args.main)
  code = sorted([REPO / 'analysis' / n for n in ('main_output_f32.py', 'winners.py', 'contrasts.py')])
  meta = {'label': 'mainout', 'module': 'analysis/main_output_f32.py', 'replicates': args.replicates, 'seed': args.seed,
          'python': pyplatform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
          'code_sha256': {str(p.relative_to(REPO)): w.sha256(p) for p in code},
          'inputs': {p: w.sha256(pathlib.Path(args.main) / p) for p in inputs},
          'status': 'post hoc, descriptive, computed after every result had been read'}
  (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
  print(f'wrote {out}')


if __name__ == '__main__':
  main()
