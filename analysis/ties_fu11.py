"""The tie rule of Recommendation 3 on the 72 new targets of Follow-up 11 (section 10, row of 2026-11-27, label ties11):
a post hoc analysis of frozen outputs, asked by the external reviewers of 27 November 2026 after every result had been
read, descriptive whatever it shows. No run and no cloud resource.

    analysis/.venv/bin/python analysis/ties_fu11.py --main . --out results/analysis/ties11_<DATE> \\
        [--replicates 10000] [--seed 2026]

Question: the paper chose the threshold t = 0.001 of the tie rule post hoc on the main study's 60 targets. On the 72
targets of Follow-up 11, which the choice did not see, how often does the rule declare a tie, how often are the two
reported sets disjoint, and how far does the rule cut the top-1 flip between platforms?
Input, relative to --main: results/analysis/repl_20261106/samples.csv (label repl; V5, V6, and G with r1 and r2, seeds
1 to 5, 72 targets). Pairs: HW(V5,V6) and HW(V6,G) (r1 against r1, the pairs Follow-up 11 has), and RC(G) (r1 against
r2). The rule and the statistics are those of analysis/ranking_rules.py, part (ii), unchanged: ranking_rules.load,
cube, Boot, tie_metrics, and summarise; the tolerances of TOLERANCES; per seed (n = 1) and across seeds 1 to 5 (n = 5);
the top-1 flip and the conflict (disjoint reported sets) over all units, the success flip and the success rates over
units where both platforms report one sample, and the share of units with a tie on either side; paired bootstrap over
the 72 targets (one matrix of multiplicities, --replicates rows, from --seed), 95% percentile intervals, and
differences against t = 0 on the same resampled targets.
Checks (1 and 2 stop the analysis): 1, every (platform, repetition) holds the 72 targets with seeds 1 to 5 and samples
0 to 4 with both scores (ranking_rules.cube); 2, at t = 0 and n = 1 the top-1 flip of each pair equals the registered
rate of results/analysis/repl_20261106/contrasts.csv (flip_top1, all 72 targets) within 1e-9.
Outputs in --out: tie_tolerance.csv, checks.csv, inputs.tsv, meta.json, report.md.
"""
import argparse
import json
import pathlib
import platform as pyplatform
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import ranking_rules as rr  # noqa: E402

REPL = 'results/analysis/repl_20261106/samples.csv'
REPL_CON = 'results/analysis/repl_20261106/contrasts.csv'
PAIRS = [('HW(V5,V6)', ('V5', 'r1'), ('V6', 'r1')), ('HW(V6,G)', ('V6', 'r1'), ('G', 'r1')),
         ('RC(G)', ('G', 'r1'), ('G', 'r2'))]
N_TARGETS = 72


def build_cubes(d):
  targets = sorted(d[(d.platform == 'V5') & (d.repetition == 'r1')].target.unique())
  if len(targets) != N_TARGETS:
    raise SystemExit(f'check 1: {len(targets)} targets, not {N_TARGETS}')
  cubes = {(p, r): rr.cube(d, p, r, targets, rr.SEEDS_MAIN, REPL) for _, a, b in PAIRS for p, r in (a, b)}
  return targets, cubes


def tie_tolerance(cubes, boot):
  rows = []
  for pair, ka, kb in PAIRS:
    for n in rr.N_SHORT:
      ref = rr.tie_metrics(cubes[ka], cubes[kb], n, 0.0)
      for t in rr.TOLERANCES:
        rows += rr.summarise(rr.tie_metrics(cubes[ka], cubes[kb], n, t), boot, ref,
                             {'pair': pair, 'n': n, 't': t, 'difference_against': 't = 0'})
  return pd.DataFrame(rows)


def checks(tt, registered):
  rows = []
  for pair, _, _ in PAIRS:
    got = tt[(tt.pair == pair) & (tt.n == 1) & (tt.t == 0.0) & (tt.metric == 'flip_top1')].estimate.iloc[0]
    reg = registered[(registered.contrast == pair) & (registered.statistic == 'flip_top1')]
    if 'targets' in reg.columns:
      reg = reg[reg.targets.astype(str).str.contains('72')]
    if reg.empty:
      raise SystemExit(f'check 2: {pair} has no registered flip_top1 row')
    want = float(reg.estimate.iloc[0])
    if abs(got - want) > 1e-9:
      raise SystemExit(f'check 2: {pair}: top-1 flip at t = 0 is {got}, the registered rate is {want}')
    rows.append({'check': '2 registered top-1 flip at t = 0', 'pair': pair, 'value': f'{got:.6f}',
                 'detail': 'equals the registered rate'})
  return pd.DataFrame(rows)


def report(tt, chk, args):
  def pct(x):
    return f'{100 * x:.1f}'
  L = ['# The tie rule on the 72 targets of Follow-up 11 (label ties11)', '',
       'Post hoc, descriptive, computed on frozen outputs after every result had been read (external reviewers of '
       f'27 November 2026). 95% percentile intervals over targets ({args.replicates} replicates, seed {args.seed}).', '',
       '| pair | n | t | top-1 flip | tie on either side | conflict |', '|---|---|---|---|---|---|']
  for (pair, n, t), g in tt.groupby(['pair', 'n', 't'], sort=False):
    g = g.set_index('metric')
    def cell(m):
      r = g.loc[m]
      return f'{pct(r.estimate)}% [{pct(r.ci_low)}, {pct(r.ci_high)}]'
    L.append(f'| {pair} | {n} | {t:g} | {cell("flip_top1")} | {cell("tie_either")} | {cell("conflict")} |')
  L += ['', '## Checks', ''] + [f'- {r.check}, {r.pair}: {r.value} ({r.detail})' for r in chk.itertuples()]
  return '\n'.join(L) + '\n'


def run(main_root, out, replicates, seed):
  main_root, out = pathlib.Path(main_root), pathlib.Path(out)
  out.mkdir(parents=True, exist_ok=True)
  d = rr.load(main_root / REPL, 'repl')
  targets, cubes = build_cubes(d)
  boot = rr.Boot(len(targets), replicates, seed)
  tt = tie_tolerance(cubes, boot)
  chk = checks(tt, pd.read_csv(main_root / REPL_CON))
  tt.to_csv(out / 'tie_tolerance.csv', index=False)
  chk.to_csv(out / 'checks.csv', index=False)
  (out / 'inputs.tsv').write_text('path\tsha256\n' + ''.join(f'{p}\t{rr.sha256(main_root / p)}\n'
                                                            for p in (REPL, REPL_CON)))
  args = argparse.Namespace(replicates=replicates, seed=seed)
  (out / 'report.md').write_text(report(tt, chk, args))
  code = [REPO / 'analysis' / 'ties_fu11.py', REPO / 'analysis' / 'ranking_rules.py']
  meta = {'label': 'ties11', 'module': 'analysis/ties_fu11.py', 'replicates': replicates, 'seed': seed,
          'targets': len(targets), 'python': pyplatform.python_version(), 'numpy': np.__version__,
          'pandas': pd.__version__, 'code_sha256': {str(p.relative_to(REPO)): rr.sha256(p) for p in code},
          'inputs': {p: rr.sha256(main_root / p) for p in (REPL, REPL_CON)},
          'status': 'post hoc, descriptive, computed after every result had been read'}
  (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
  return tt, chk


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--main', default='.', help='the checkout that holds results/')
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  if (pathlib.Path(args.out) / 'tie_tolerance.csv').exists():
    raise SystemExit(f'{args.out}/tie_tolerance.csv exists; the output folder must be new')
  run(args.main, args.out, args.replicates, args.seed)
  print(f'wrote {args.out}')


if __name__ == '__main__':
  main()
