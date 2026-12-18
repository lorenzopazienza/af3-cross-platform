"""Follow-ups 25, 26, 27 and 30, recompilation on new VMs of four existing arms (labels rch, rcc, rco, rcd;
notes/analysis_plan.md section 10, rows "Follow-up experiment 25", "26", "27" and "30"). One module for the four
labels. Label rcd was added for follow-up 30 after the data freeze of 2026-12-17. It adds a label and changes no
result of rch, rcc or rco, which reproduce as scripts/freeze/reproduce_followups2228.sh runs them. The one change they
share, repair_sessions, rebuilds the session column from model_path where collect.py wrote run names (a worktree whose
results/ is a symlink) and leaves a column that already holds paths unchanged, as it does in their registered tables.

    analysis/.venv/bin/python analysis/rcn.py --label rch|rcc|rco|rcd --samples <collect.py samples.csv> --out DIR

Conditions, from each process's configuration and label (collect.py unchanged); every new process is r2 of an
existing r1, on a VM other than the r1's:
  rch (follow-up 25): tpu_xla_highest -> V6h, l4_xla_highest -> Gh; the 60 targets, seeds 1 to 5. r1: seeds 1 and 2
      from the main study (--main, primary_v2), seeds 3 to 5 from follow-up 12 (--prec5).
  rcc (follow-up 26): cpu_xla -> C; the 54 targets of follow-up 4, seeds 1 and 2. r1: follow-up 4 (--cpu60). The 6
      targets of C in the main study enter the totals on 60 targets with their registered cross-session pairs (row of
      2026-10-13: the repeated pilot against the main study, 12 of 12 (target, seed) bit-identical), entered as seed
      pairs without a flip (MAIN_C_TARGETS); they are not recomputed here.
  rco (follow-up 27): tpu_xla on v5e -> V5o, on v6e -> V6o, AlphaFold 3's own inputs (inputs/official_data); the 60
      targets, seeds 1 to 5. r1: follow-up 6 (--msa).
  rcd (follow-up 30): h100_xla_dtp_f32def -> Hfd, the float32 trunk at the default matmul precision on the H100; the
      60 targets, seeds 1 to 5. r1: follow-up 17 (--dtp). Follow-up 17 set the float32 recompilation term of the H100
      to 0% because its 300 r1 processes ran on 8 VMs and no process repeated, so the D_T of the H100 and the A100 was
      reported as an upper bound; this label measures that term.
Checks (item c of each row), before anything is compared; the analysis stops if 1 or 2 fails:
  1 every process exits 0 or its failure is recorded;
  2 one machine type per condition (2), and it is the r1's (2b);
  3 completeness: every (condition, r2, seed) cell of the row (a missing unit leaves the contrast, section 8);
  4 settings: the configuration entry is the r1's, the device is the r1's, and for rch JAX_DEFAULT_MATMUL_PRECISION
    is highest in session.json's xla_env of every process (4a); every r2 session's stack (configuration entry and
    environment, driver, kernel, Python version, packages, pip_freeze.txt, image family) against the r1 sessions of
    its arm (4b, xvm.check_stack), any difference listed (the Python patch release and the image are expected);
    reported, not a stop;
  5 every r2 session's VM name differs from the r1 VM names of the same target (xvm.check_vms); reported.
Statistics (item d): section 5's target-clustered bootstrap (--replicates 10000, --seed 2026), paired on (target,
seed), per-seed top-1. RC(P) = P r1 against P r2: the three flip statistics, the M4 and M5 medians, the bit-identical
fraction of samples (contrasts.summarize), the bit-identical (target, seed) of the light-fetch files (the mmCIF
timestamp masked; xvm.light_identity); the main output of each target under r1 and r2 (xvm.main_output_changes),
descriptive. Label by label, descriptive, beside the registered values (copied):
  rch: HWh(V6,G) minus RC(V6h) and HWh(V6,G) minus RC(Gh), seeds 1 to 5, the three flip statistics (fu13.diff_two:
       the same resampled targets), read with section 11's wording ("does not shrink to the RC level" if the 95%
       interval lies above 0); beside follow-up 12's registered reading against RC(V6); RC(Gh) minus RC(G).
  rcc: the targets with a change (any (target, seed) not bit-identical; a (target, seed) whose files lack on a side
       counts as a change), on the 54 targets and on 60 with the 6 of the main study; the exact one-sided 95% upper
       bound (Clopper-Pearson) on the share of targets with a change; RC(C) on the 54 and on the 60 targets;
       HW(G,C) minus RC(C) on the 60 targets, seeds 1 and 2 (HW(G,C) from follow-up 4's seed pairs), beside the
       registered HW(G,C) minus RC(G).
  rco: HW(V5o,V6o) minus RC(V5o) and HW(V6o,Go) minus RC(V6o) (follow-up 6's seed pairs), beside the registered
       follow-up 6 values (HW(V5o,V6o) and HW(V6o,Go) minus RC(Go)).
  rcd: D_T of (Hfd,Afd) recomputed with RC(Hfd) measured in place of 0, [HW(Hfd,Afd) minus RC(Hfd)] minus
       [HW(H,A) minus RC(H)], on the targets common to the four seed-pair sets and the same resampled targets
       (fu13.d_f, as analysis/dtp.py part_b_table computed the registered value with the term set to 0); HW(Hfd,Afd)
       from follow-up 17's seed pairs (--dtp), HW(H,A) and RC(H) from follow-up 9's (--h100). Beside it the registered
       D_T of follow-up 17 (part_b.csv, comparison "D_T of HW(Hfd,Afd)"), and whether follow-up 17's rule ("reduced"
       if the 95% interval lies below 0) reads the recomputed value the same way (d_t.csv). HW(Hfd,Afd) minus RC(Hfd)
       and RC(Hfd) minus RC(Gfd), descriptive. The targets with a change and the exact one-sided 95% upper bound on
       their share, as rcc (bound.csv). Copied beside RC(Hfd): RC(Gfd) (follow-up 17), RC(Hf) (follow-up 19, --rcf),
       RC(H) (follow-up 9), RC(G) (main study), X(G) and X(A) (follow-up 21, --xvm). Check 4b: every r2 session's
       python_install.json and job.log name uv 0.13.9 and CPython 3.12.16; 4c: the uv release and CPython of the
       Hfd r1 sessions (job.log); 4d: the stack (xvm.check_stack); 6: compiled device memory per bucket against the
       device limit. Cost: the r2 to r1 ratio of the median process wall time, compile time and compiled device memory
       per bucket (cost.csv).
Reading rule (item e of each row): for each arm, "recompilation bit-identical" if every (target, seed) of r2 is
identical to r1 in the compared files, otherwise "not bit-identical: N of M (target, seed) differ or lack files".
For rcc, "CPU recompilation bit-identical on all N targets" with the bound. The registered readings of follow-ups 4,
6 and 12 stand whatever this shows; the report states whether the reading with the measured term would be the same.
Outputs in --out: checks.csv, checks_detail.csv, stack.csv, vm_names.csv, completeness.csv, contrasts.csv,
identity.csv, rates.csv, extra.csv, registered.csv, main_output.csv, pairs_seed.csv, pairs_sample.csv, counts.csv,
report.md (rcc: also bound.csv; rcd: also bound.csv, d_t.csv, memory.csv, cost.csv, python.csv).

The helpers session_json, check_process, vm_check, rate and cp_upper are also used by analysis/tdt.py and
analysis/trf.py (follow-ups 22 and 24).
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import contrasts  # noqa: E402
import followup34 as f34  # noqa: E402
import fu13  # noqa: E402
import fu14  # noqa: E402
import xvm  # noqa: E402

AN = REPO / 'results' / 'analysis'
MAIN_C_TARGETS = ['7BTT', '7NP6', '7NPL', '7U3J', '7V3N', '7VBU']   # C in the main study (pilot, at most 512 tokens)
LABELS = {
    'rch': {'fu': 25, 'title': 'recompilation of the highest-precision arms on new VMs',
            'arms': {'V6h': 'tpu_xla_highest', 'Gh': 'l4_xla_highest'}, 'seeds': [1, 2, 3, 4, 5], 'targets': 'all'},
    'rcc': {'fu': 26, 'title': 'recompilation of the CPU arm on new VMs',
            'arms': {'C': 'cpu_xla'}, 'seeds': [1, 2], 'targets': 'cpu60'},
    'rco': {'fu': 27, 'title': 'recompilation of the TPU arms with AlphaFold 3\'s own inputs on new VMs',
            'arms': {'V5o': 'tpu_xla', 'V6o': 'tpu_xla'}, 'seeds': [1, 2, 3, 4, 5], 'targets': 'all'},
    'rcd': {'fu': 30, 'title': 'recompilation of the H100 float32 arm at the default matmul precision on new VMs',
            'arms': {'Hfd': 'h100_xla_dtp_f32def'}, 'seeds': [1, 2, 3, 4, 5], 'targets': 'all'},
}
BIT_IDENTICAL = 'recompilation bit-identical'
RCD_PIN = ('0.13.9', '3.12.16', '2026-11-24T09:00:00Z')   # the python_install key of the rcd plans (uv, CPython, upload time)
RCD_DT = 'D_T of HW(Hfd,Afd)'   # follow-up 17's part_b.csv comparison
SHRINK_NOT = 'does not shrink to the RC level: attributed to the platform'
SHRINK = 'shrinks to the RC level: attributed to the default matmul precision'


# ---------------------------------------------------------------- shared helpers (also tdt.py, trf.py)

def session_json(row, root=REPO):
  """session.json of one process's run folder, or {}."""
  sj = root / str(row['session']) / 'session.json'
  return json.loads(sj.read_text()) if sj.is_file() else {}


def check_process(d, check, want, root=REPO):
  """Check 4a: want(row, session_json, (bfloat16, xla_env)) -> (ok, description) for every process of d.
  Returns (summary rows per condition, detail rows)."""
  rows, detail = [], []
  for c, g in fu14.processes(d).groupby('condition'):
    bad = []
    for r in g.to_dict('records'):
      ok, desc = want(r, session_json(r, root), fu14.settings_of(r, root))
      if not ok:
        bad.append(f'{r["target"]} {r["repetition"]} seed {r["seed"]} ({desc})')
    detail += [{'check': check, 'condition': c, 'process': b} for b in bad]
    rows.append({'check': check, 'condition': c, 'value': f'{len(g) - len(bad)}/{len(g)} processes',
                 'detail': 'pass' if not bad else 'reported: ' + '; '.join(bad)[:250]})
  return rows, detail


def rcd_settings_ok(bf16, env):
  """rcd check 4a: the float32 trunk at the default matmul precision. The harness records the trunk's setting in
  af3_entry_stats.json (fu13.global_config_bfloat16, which fu14.settings_of returns as bf16), not in session.json's
  xla_env, so it is read there, and JAX_DEFAULT_MATMUL_PRECISION must be absent from xla_env (row of 2026-12-18: the
  rule first read AF3_FU13_BFLOAT16 from xla_env, which never holds it, and reported 0 of 300 processes)."""
  return env.get('JAX_DEFAULT_MATMUL_PRECISION') is None and str(bf16) == 'none'


def vm_check(new, ref, check, af3=xvm.AF3):
  """Check 5: every session of new on a VM other than the VMs of ref's sessions of the same (condition, target)."""
  rows, table = xvm.check_vms(new, ref, af3)
  for r in rows:
    r['check'] = check
  return rows, table


def rate(frame, stat, args):
  """Mean of a seed-pair statistic with its target-clustered 95% interval (contrasts.boot_ci)."""
  targets = sorted(frame.target.unique()) if len(frame) else []
  if not targets:
    return {'n': 0, 'n_targets': 0, 'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan}
  groups = [frame[frame.target == t][stat].astype(float).values for t in targets]
  lo, hi = contrasts.boot_ci(groups, contrasts.mean, np.random.default_rng(args.seed), args.replicates)
  return {'n': len(frame), 'n_targets': len(targets), 'estimate': contrasts.mean(frame[stat].astype(float).values),
          'ci_low': lo, 'ci_high': hi}


def binom_cdf(k, n, p):
  """P(X <= k) for X ~ Binomial(n, p)."""
  return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def cp_upper(k, n, alpha=0.05):
  """Exact one-sided (1 - alpha) upper bound (Clopper-Pearson) on a binomial share with k events in n: the p at which
  P(X <= k) = alpha; 1 - alpha ** (1 / n) when k = 0. Bisection, no scipy."""
  if n <= 0:
    return float('nan')
  if k >= n:
    return 1.0
  if k == 0:
    return 1 - alpha ** (1 / n)
  lo, hi = k / n, 1.0
  for _ in range(200):
    mid = (lo + hi) / 2
    if binom_cdf(k, n, mid) > alpha:
      lo = mid
    else:
      hi = mid
  return (lo + hi) / 2


def identity_reading(ident, bit_identical=BIT_IDENTICAL, prefix='not bit-identical'):
  """Rule e1 from an xvm.light_identity summary row: bit-identical only if every (target, seed) is identical."""
  if not ident['units']:
    return 'not run'
  if ident['identical'] == ident['units']:
    return bit_identical
  return (f'{prefix}: {ident["units"] - ident["identical"]} of {ident["units"]} (target, seed) differ or lack files '
          f'({ident["value"]})')


def planned_completeness(ok, planned):
  """planned: [(condition, repetition, seed, [targets])]."""
  rows = []
  for c, rep, s, targets in planned:
    units = ok[(ok.condition == c) & (ok.repetition == rep) & (ok.seed == s) & ok.target.isin(targets)]
    have = int((units.groupby('target').size() == 5).sum())
    rows.append({'condition': c, 'repetition': rep, 'seed': s, 'planned_targets': len(targets),
                 'targets_with_5_samples': have,
                 'status': 'complete' if have == len(targets) else ('not run' if have == 0 else 'incomplete')})
  return pd.DataFrame(rows)


def machine_is_ref(d, ref):
  rows = []
  for c, g in d.groupby('condition'):
    new = sorted(g.machine_type.dropna().astype(str).unique())
    old = sorted(ref[ref.condition == c].machine_type.dropna().astype(str).unique())
    rows.append({'check': '2b the machine type is the r1\'s', 'condition': c, 'value': f'{", ".join(new)} (r1 '
                 f'{", ".join(old) or "none"})', 'detail': 'pass' if new == old and len(new) == 1 else
                 f'FAIL: r1 has {", ".join(old) or "no session"}'})
  return rows


def run_folder(row, root=REPO):
  """The run folder of one process. collect.py writes 'session' as the run folder's path relative to the repository,
  except where results/ is a symlink, as it is in a worktree whose results/ points at the main checkout's (row of
  2026-11-11, which found the same thing in analysis/warm_th.py): there the column holds the run name alone and
  model_path is absolute, so the folder is taken from model_path."""
  s = str(row.get('session') or '')
  if '/' in s:
    return pathlib.Path(root) / s
  mp = str(row.get('model_path') or '')
  run = str(row.get('run') or s)
  if mp:
    for parent in pathlib.Path(mp).parents:
      if parent.name == run:
        return parent
  return pathlib.Path(root) / s


def repair_sessions(d, root=REPO):
  """Puts the run folder back in the 'session' column of a samples table, relative to root where it can be, so that
  every reader of the column finds session.json and the output files. A no-op where the column is already a path.
  Returns (table, note), the note empty unless the column was repaired."""
  if len(d) == 0 or d.session.astype(str).str.contains('/').all():
    return d, ''
  folders = [run_folder(r, root) for r in d.to_dict('records')]
  rel = []
  for f in folders:
    try:
      rel.append(str(pathlib.Path(f).resolve().relative_to(pathlib.Path(root).resolve())))
    except ValueError:
      rel.append(str(f))
  d = d.copy()
  d['session'] = rel
  bad = sorted({s for s in rel if '/' not in s})
  if bad:
    raise SystemExit(f'the session column of the samples table holds run names that model_path does not resolve: '
                     f'{bad[:3]}')
  return d, ('the session column held run names, as collect.py writes them where results/ is a symlink, and was '
             'rebuilt from model_path')


def read_optional(path):
  p = pathlib.Path(path)
  return pd.read_csv(p, low_memory=False) if p.is_file() else None


def shrink_reading(ci_low):
  if ci_low != ci_low:
    return 'not computed'
  return SHRINK_NOT if ci_low > 0 else SHRINK


def beyond_reading(ci_low):
  if ci_low != ci_low:
    return 'not computed'
  return 'beyond recompilation' if ci_low > 0 else 'not beyond recompilation'


# ---------------------------------------------------------------- loading

def condition_of(label, config, platform):
  if label == 'rco':
    return {'V5': 'V5o', 'V6': 'V6o'}.get(str(platform)[:2]) if config == 'tpu_xla' else None
  return {v: k for k, v in LABELS[label]['arms'].items()}.get(config)


def load_new(path, label, root=REPO):
  d = pd.read_csv(path, low_memory=False)
  d = d[(d.label == label) & (d.num_recycles == 10) & (d.num_diffusion_samples == 5)].copy()
  d, note = repair_sessions(d, root)
  if note:
    print(f'>> {note}', flush=True)
  d['condition'] = [condition_of(label, c, p) for c, p in zip(d.config, d.platform)]
  if d.condition.isna().any():
    raise SystemExit(f'sessions of label {label} with configurations not of follow-up {LABELS[label]["fu"]}: '
                     f'{sorted(set(d[d.condition.isna()].config))}')
  if not (d.repetition == 'r2').all():
    raise SystemExit(f'{label} processes with repetitions other than r2: {sorted(set(d.repetition) - {"r2"})}')
  return d


def load_r1(label, args):
  """The r1 rows of each arm, as their analyses collected them, and the reference rows the extras use."""
  frames = []
  if label == 'rch':
    m = f34.load_samples(pathlib.Path(args.main) / 'samples.csv', ['main'])
    frames.append(m[m.condition.isin(['V6h', 'Gh']) & (m.repetition == 'r1') & m.seed.isin([1, 2])])
    p = f34.load_samples(pathlib.Path(args.prec5) / 'samples.csv', ['prec5'])
    frames.append(p[p.condition.isin(['V6h', 'Gh']) & (p.repetition == 'r1') & p.seed.isin([3, 4, 5])])
  elif label == 'rcc':
    c = f34.load_samples(pathlib.Path(args.cpu60) / 'samples.csv', ['cpu60'])
    frames.append(c[(c.condition == 'C') & (c.repetition == 'r1')])
  elif label == 'rcd':
    # follow-up 17's samples.csv holds the platform code (H) in its platform column, and f34.load_samples takes the
    # condition from it, so the Hfd r1 rows are taken by their configuration and named Hfd here (row of 2026-12-18:
    # the first run of this analysis selected no r1 row and stopped at check 2b, before any comparison).
    h = f34.load_samples(pathlib.Path(args.dtp) / 'samples.csv', ['dtp'])
    h = h[(h.config == LABELS['rcd']['arms']['Hfd']) & (h.repetition == 'r1')].copy()
    h['condition'] = 'Hfd'
    frames.append(h)
  else:
    m = f34.load_samples(pathlib.Path(args.msa) / 'samples.csv', ['msa'])
    m = m[m.condition.isin(['V5', 'V6']) & (m.repetition == 'r1')].copy()
    m['condition'] = m.condition + 'o'
    frames.append(m)
  return pd.concat(frames, ignore_index=True)


def registered_pairs(label, args):
  """The registered seed pairs the extras use: {name: frame}."""
  out = {}
  if label == 'rch':
    p = read_optional(pathlib.Path(args.prec5) / 'pairs_seed.csv')
    m = read_optional(pathlib.Path(args.main) / 'contrasts' / 'pairs_seed.csv')
    if p is not None:
      out['HWh(V6,G)'] = p[p.contrast == 'HWh(V6,G)']
    if m is not None:
      out['RC(G)'] = m[m.contrast == 'RC(G)']
      out['RC(V6)'] = m[m.contrast == 'RC(V6)']
  elif label == 'rcc':
    c = read_optional(pathlib.Path(args.cpu60) / 'pairs_seed.csv')
    if c is not None:
      out['HW(G,C)'] = c[c.contrast == 'HW(G,C)']
  elif label == 'rcd':
    h = read_optional(pathlib.Path(args.dtp) / 'pairs_seed.csv')
    if h is not None:
      out['HW(Hfd,Afd)'] = h[h.contrast == 'HW(Hfd,Afd)']
      out['RC(Gfd)'] = h[h.contrast == 'RC(Gfd)']
    n = read_optional(pathlib.Path(args.h100) / 'pairs_seed.csv')
    if n is not None:
      out['HW(H,A)'] = n[n.contrast == 'HW(H,A)']
      out['RC(H)'] = n[n.contrast == 'RC(H)']
  else:
    m = read_optional(pathlib.Path(args.msa) / 'pairs_seed.csv')
    if m is not None:
      for n in ('HW(V5o,V6o)', 'HW(V6o,Go)', 'RC(Go)'):
        out[n] = m[m.contrast == n]
  return out


def registered_rows(label, args):
  """The registered readings and values beside the new ones (copied, not recomputed)."""
  if label == 'rch':
    r = read_optional(pathlib.Path(args.prec5) / 'reading_rule.csv')
    h = read_optional(pathlib.Path(args.prec5) / 'hw_minus_rc.csv')
    frames = [x.assign(source='follow-up 12 reading_rule.csv') for x in [r] if x is not None]
    frames += [x.assign(source='follow-up 12 hw_minus_rc.csv') for x in [h] if x is not None]
  elif label == 'rcc':
    h = read_optional(pathlib.Path(args.cpu60) / 'hw_minus_rc.csv')
    frames = [h[h.hardware == 'HW(G,C)'].assign(source='follow-up 4 hw_minus_rc.csv')] if h is not None else []
  elif label == 'rcd':
    b = read_optional(pathlib.Path(args.dtp) / 'part_b.csv')
    frames = [b[b.comparison == RCD_DT].assign(source='follow-up 17 part_b.csv')] if b is not None else []
    for folder, name, src in ((args.dtp, 'RC(Gfd)', 'follow-up 17 contrasts.csv'),
                              (args.rcf, 'RC(Hf)', 'follow-up 19 contrasts.csv'),
                              (args.h100, 'RC(H)', 'follow-up 9 contrasts.csv'),
                              (pathlib.Path(args.main) / 'contrasts', 'RC(G)', 'main study contrasts.csv')):
      c = read_optional(pathlib.Path(folder) / 'contrasts.csv')
      if c is not None:
        frames.append(c[(c.contrast == name) & c.statistic.isin(contrasts.FLIP_STATS)].assign(source=src))
    x = read_optional(pathlib.Path(args.xvm) / 'x.csv')
    if x is not None:
      frames.append(x[x.comparison.str.startswith(('X(G)', 'X(A)'))].assign(source='follow-up 21 x.csv'))
  else:
    h = read_optional(pathlib.Path(args.msa) / 'hw_minus_rc.csv')
    c = read_optional(pathlib.Path(args.msa) / 'contrasts.csv')
    frames = [h.assign(source='follow-up 6 hw_minus_rc.csv')] if h is not None else []
    if c is not None:
      frames.append(c[c.contrast.isin(['HW(V5o,V6o)', 'HW(V6o,Go)', 'RC(Go)'])
                      & c.statistic.isin(contrasts.FLIP_STATS)].assign(source='follow-up 6 contrasts.csv'))
  return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def targets_of(label, args):
  tt = pd.read_csv(args.targets, dtype=str)
  all_targets = sorted(tt.pdb_id)
  if LABELS[label]['targets'] == 'cpu60':
    return sorted(set(all_targets) - set(MAIN_C_TARGETS))
  return all_targets


# ---------------------------------------------------------------- label extras

def main_c_pairs(seeds=(1, 2)):
  """The registered cross-session pairs of the 6 main-study C targets (row of 2026-10-13: 12 of 12 bit-identical), as
  seed pairs without a flip."""
  return pd.DataFrame([{'contrast': 'RC(C)', 'target': t, 'seed_a': s, 'seed_b': s,
                        **{st: False for st in contrasts.FLIP_STATS}, 'source': 'main study cross-session check'}
                       for t in MAIN_C_TARGETS for s in seeds])


def bound_table(det, n_main=len(MAIN_C_TARGETS), scope='follow-up 26 targets'):
  """Targets with a change and the exact one-sided 95% upper bound: rcc on the 54 targets and on 60 with the 6 of
  the main study; rcd (n_main=None) on its 60 targets alone."""
  d = pd.DataFrame(det)
  rows = []
  if d.empty:
    return pd.DataFrame(rows)
  per = d.groupby('target').status.apply(lambda s: (s != 'identical').any())
  differ = d.groupby('target').status.apply(lambda s: (s == 'differ').any())
  k, n = int(per.sum()), int(len(per))
  scopes = [(scope, k, n)]
  if n_main is not None:
    scopes.append(('with the 6 main-study targets (0 changes, registered)', k, n + n_main))
  for name, kk, nn in scopes:
    rows.append({'targets': name, 'n_targets': nn, 'targets_with_a_change': kk,
                 'targets_with_a_differing_file': int(differ.sum()), 'upper_bound_95_one_sided': cp_upper(kk, nn),
                 'targets_changed': ' '.join(sorted(per[per].index))})
  return pd.DataFrame(rows)


def d_t_rcd(sp, reg, regrows, args):
  """rcd: D_T of (Hfd,Afd) with RC(Hfd) measured, [HW(Hfd,Afd) - RC(Hfd)] - [HW(H,A) - RC(H)] (fu13.d_f, as
  analysis/dtp.py part_b_table), beside follow-up 17's registered value with RC(Hfd) set to 0 (part_b.csv), and
  follow-up 17's rule e1 ("reduced" if the 95% interval lies below 0) applied to both."""
  rows = []
  if not all(k in reg for k in ('HW(Hfd,Afd)', 'HW(H,A)', 'RC(H)')):
    return pd.DataFrame(rows)
  rc = sp[sp.contrast == 'RC(Hfd)']
  old = regrows[regrows.source == 'follow-up 17 part_b.csv'] if len(regrows) and 'source' in regrows else \
      pd.DataFrame()
  for i, st in enumerate(contrasts.FLIP_STATS):
    r = fu13.d_f(reg['HW(Hfd,Afd)'], rc, reg['HW(H,A)'], reg['RC(H)'], st, args.seed, args.replicates)
    o = old[old.statistic == st] if len(old) else old
    o = o.iloc[0] if len(o) else None
    new_reading = fu13.f_reading(r['ci_high'])
    rows.append({'statistic': st, 'role': 'rule e1 of follow-up 17' if i == 0 else 'secondary',
                 **{k: r[k] for k in ('n_targets', 'estimate', 'ci_low', 'ci_high')},
                 'hw_fd': r['hw_f'], 'rc_hfd': r['rc_f'], 'hw_ha': r['hw'], 'rc_h': r['rc'],
                 'reading_recomputed': new_reading,
                 'registered_estimate': o['estimate'] if o is not None else np.nan,
                 'registered_ci_low': o['ci_low'] if o is not None else np.nan,
                 'registered_ci_high': o['ci_high'] if o is not None else np.nan,
                 'registered_reading': o['reading'] if o is not None else 'not found',
                 'same_reading': (new_reading == o['reading']) if o is not None else None})
  return pd.DataFrame(rows)


def cost_r2_r1(okall, conds):
  """rcd: per condition and bucket, the median process wall time, compile time and compiled device memory of r2 and
  r1 (processes that exited 0) and their ratio r2/r1, descriptive."""
  rows = []
  proc = fu14.processes(okall)
  for c in conds:
    g = proc[proc.condition == c]
    for bucket in ['all'] + sorted(g.bucket.dropna().astype(int).unique()):
      h = g if bucket == 'all' else g[g.bucket == bucket]
      a, b = h[(h.repetition == 'r2') & (h.exit_code == 0)], h[(h.repetition == 'r1') & (h.exit_code == 0)]
      row = {'condition': c, 'bucket': bucket, 'n_r2': len(a), 'n_r1': len(b)}
      for col, name in (('wall_s', 'wall'), ('compile_s', 'compile'), ('compiled_needed_bytes', 'compiled_memory')):
        ma = float(a[col].median()) if len(a) and col in a else np.nan
        mb = float(b[col].median()) if len(b) and col in b else np.nan
        row[f'{name}_median_r2'], row[f'{name}_median_r1'] = ma, mb
        row[f'{name}_ratio'] = ma / mb if mb and mb == mb and ma == ma else np.nan
      rows.append(row)
  return pd.DataFrame(rows)


def python_check_rcd(d, r1, af3=xvm.AF3):
  """rcd checks 4b and 4c: every r2 session's python_install.json and job.log name the plan's uv release, CPython and
  upload time (4b); the uv release and CPython of every Hfd r1 session from its job.log, reported (4c). Returns
  (summary rows, python table, whether every r2 session carries the pin)."""
  import pyv  # noqa: E402  (pyv imports this module)
  uv, ver, upload = RCD_PIN
  py = pd.concat([pyv.python_rows({'Hfd r2': [xvm.session_name(s) for s in d.session]}, af3),
                  pyv.python_rows({'Hfd r1': [xvm.session_name(s) for s in r1.session]}, af3)], ignore_index=True)
  if py.empty:
    return [], py, False
  g = py[py.condition == 'Hfd r2']
  ok = (g.uv == uv) & (g.cpython == ver) & g.pi_uv_version.astype(str).str.startswith(f'uv {uv}') \
      & (g.pi_python_version == ver) & (g.pi_exclude_newer == upload)
  bad = g[~ok]
  rows = [{'check': '4b the plan\'s Python install in every r2 session (python_install.json, job.log)', 'condition': 'Hfd',
           'value': f'{len(g) - len(bad)}/{len(g)} sessions: uv {uv}, CPython {ver}, upload time {upload}',
           'detail': 'pass' if bad.empty and len(g) else 'reported: ' + '; '.join(bad.session)[:250]}]
  h = py[py.condition == 'Hfd r1']
  seen = sorted({f'uv {r.uv}, CPython {r.cpython} (build {r.cpython_build})' for r in h.itertuples()})
  rows.append({'check': '4c uv release and CPython of the Hfd r1 sessions (job.log)', 'condition': 'Hfd',
               'value': f'{len(h)} sessions', 'detail': 'reported: ' + '; '.join(seen)})
  pinned = bool(len(g)) and g.pi_uv_version.notna().all()
  return rows, py, pinned


def extras(label, sp, reg, args):
  """Descriptive differences of the rows (label by label), on the same resampled targets."""
  rows = []

  def add(name, a, b, reading):
    for st in contrasts.FLIP_STATS:
      r = fu13.diff_two(a, b, st, args.seed, args.replicates)
      rows.append({'quantity': name, 'statistic': st, **r,
                   'reading': reading(r['ci_low']) if r['n_targets'] else 'not computed'})
  if label == 'rch' and 'HWh(V6,G)' in reg:
    hw = reg['HWh(V6,G)']
    for c in ('V6h', 'Gh'):
      add(f'HWh(V6,G) minus RC({c})', hw, sp[sp.contrast == f'RC({c})'], shrink_reading)
    if 'RC(G)' in reg:
      add('RC(Gh) minus RC(G)', sp[sp.contrast == 'RC(Gh)'], reg['RC(G)'], lambda x: '')
    if 'RC(V6)' in reg:
      add('RC(V6h) minus RC(V6)', sp[sp.contrast == 'RC(V6h)'], reg['RC(V6)'], lambda x: '')
  elif label == 'rcc' and 'HW(G,C)' in reg:
    rc60 = pd.concat([sp[sp.contrast == 'RC(C)'], main_c_pairs()], ignore_index=True)
    add('HW(G,C) minus RC(C), 60 targets, seeds 1 and 2', reg['HW(G,C)'], rc60, beyond_reading)
  elif label == 'rcd':
    if 'HW(Hfd,Afd)' in reg:
      add('HW(Hfd,Afd) minus RC(Hfd)', reg['HW(Hfd,Afd)'], sp[sp.contrast == 'RC(Hfd)'], beyond_reading)
    if 'RC(Gfd)' in reg:
      add('RC(Hfd) minus RC(Gfd)', sp[sp.contrast == 'RC(Hfd)'], reg['RC(Gfd)'], lambda x: '')
  elif label == 'rco':
    if 'HW(V5o,V6o)' in reg:
      add('HW(V5o,V6o) minus RC(V5o)', reg['HW(V5o,V6o)'], sp[sp.contrast == 'RC(V5o)'], beyond_reading)
    if 'HW(V6o,Go)' in reg:
      add('HW(V6o,Go) minus RC(V6o)', reg['HW(V6o,Go)'], sp[sp.contrast == 'RC(V6o)'], beyond_reading)
  return pd.DataFrame(rows)


def rates_table(label, sp, args):
  rows = []
  for c in sorted({x[3:-1] for x in sp.contrast.unique()}) if len(sp) else []:
    f = sp[sp.contrast == f'RC({c})']
    for st in contrasts.FLIP_STATS:
      rows.append({'contrast': f'RC({c})', 'targets': 'this follow-up', 'statistic': st, **rate(f, st, args)})
    if label == 'rcc':
      f60 = pd.concat([f, main_c_pairs()], ignore_index=True)
      for st in contrasts.FLIP_STATS:
        rows.append({'contrast': 'RC(C)', 'targets': '60 (with the 6 main-study targets)', 'statistic': st,
                     **rate(f60, st, args)})
  return pd.DataFrame(rows)


def statement(label, readings, bound):
  if label == 'rcc':
    r = readings.get('C', 'not run')
    if r == BIT_IDENTICAL and len(bound):
      b = bound.iloc[-1]
      return (f'CPU recompilation bit-identical on all {int(b.n_targets)} targets (with the 6 of the main study); the '
              f'exact one-sided 95% upper bound on the share of targets with a change is '
              f'{100 * b.upper_bound_95_one_sided:.1f}%')
    if len(bound):
      b = bound.iloc[-1]
      return (f'CPU recompilation not bit-identical: {int(b.targets_with_a_change)} of {int(b.n_targets)} targets with '
              f'a change ({r}); exact one-sided 95% upper bound {100 * b.upper_bound_95_one_sided:.1f}%')
    return r
  if label == 'rcd' and len(bound):
    b = bound.iloc[-1]
    return (f'Hfd: {readings.get("Hfd", "not run")}; {int(b.targets_with_a_change)} of {int(b.n_targets)} targets with a '
            f'change, exact one-sided 95% upper bound on their share {100 * b.upper_bound_95_one_sided:.1f}%')
  return '; '.join(f'{c}: {r}' for c, r in sorted(readings.items()))


# ---------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--label', required=True, choices=sorted(LABELS))
  ap.add_argument('--samples', required=True)
  ap.add_argument('--main', default=str(AN / 'main_20261014' / 'primary_v2'))
  ap.add_argument('--prec5', default=str(AN / 'prec5_20261107'))
  ap.add_argument('--cpu60', default=str(AN / 'cpu60_20261018'))
  ap.add_argument('--msa', default=str(AN / 'msa_20261102'))
  ap.add_argument('--dtp', default=str(AN / 'dtp_20261125'))
  ap.add_argument('--h100', default=str(AN / 'h100_20261104'), help='rcd: follow-up 9 (HW(H,A), RC(H))')
  ap.add_argument('--rcf', default=str(AN / 'rcf_20261125'), help='rcd: follow-up 19 (RC(Hf))')
  ap.add_argument('--xvm', default=str(AN / 'xvm_20261125'), help='rcd: follow-up 21 (X(G), X(A))')
  ap.add_argument('--targets', default=str(REPO / 'targets' / 'posebusters_subset.csv'))
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  label, cfg = args.label, LABELS[args.label]
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  targets = targets_of(label, args)

  d = load_new(args.samples, label)
  r1 = load_r1(label, args)
  chk = fu13.check_exit(d) + fu13.check_machine(d) + machine_is_ref(d, r1)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  if any(r['detail'] != 'pass' for r in chk):
    raise SystemExit('check 1 or 2 failed (checks.csv); nothing is compared')
  okall = f34.union(d, r1)
  conds = sorted(cfg['arms']) if label != 'rco' else ['V5o', 'V6o']
  comp = planned_completeness(okall, [(c, 'r2', s, targets) for c in conds for s in cfg['seeds']])
  devices = {c: set(r1[r1.condition == c].device_kind.dropna().astype(str)) for c in conds}

  def want(r, sj, settings):
    bf16, env = settings
    ok = r['config'] == (cfg['arms'].get(r['condition']) or 'tpu_xla') and str(r.get('device_kind')) in \
        devices.get(r['condition'], set())
    if label == 'rch':
      ok = ok and env.get('JAX_DEFAULT_MATMUL_PRECISION') == 'highest'
    if label == 'rcd':
      ok = ok and rcd_settings_ok(bf16, env)
    return ok, (f'config {r["config"]}, device {r.get("device_kind")}, JAX_DEFAULT_MATMUL_PRECISION '
                f'{env.get("JAX_DEFAULT_MATMUL_PRECISION", "absent")}'
                + (f', global_config_bfloat16 {bf16 if bf16 is not None else "not recorded"}' if label == 'rcd' else ''))
  s4, det4 = check_process(d, '4a configuration, device (and precision) of r1 in every process', want)
  s4b, stack = xvm.check_stack({c: [xvm.session_name(s) for s in d[d.condition == c].session] for c in conds},
                               {c: [xvm.session_name(s) for s in r1[r1.condition == c].session] for c in conds},
                               ('4d' if label == 'rcd' else '4b') + ' stack of every r2 session against the r1 sessions')
  s5, vms = vm_check(d, r1, '5 every r2 VM differs from the r1 VMs of its target')
  extra_out, pinned = {}, True
  if label == 'rcd':
    spy, extra_out['python'], pinned = python_check_rcd(d, r1)
    mem = fu14.memory(fu14.processes(d))
    extra_out['memory'] = mem
    s6 = [{'check': '6 memory', 'condition': ', '.join(conds),
           'value': f'largest {mem.fraction_of_limit.max():.0%} of the device limit' if len(mem) else 'no process',
           'detail': 'pass' if len(mem) and (mem.failed == 0).all() else 'reported (see memory.csv)'}]
    s4b = spy + s4b
    s5 = s5 + s6
  chk += s4 + s4b + s5
  ident, det, readings = [], [], {}
  for c in conds:
    s, dd = xvm.light_identity(okall, (c, 'r1'), (c, 'r2'), f'rule e1: {c} r2 against r1 (light-fetch files)',
                               seeds=cfg['seeds'])
    readings[c] = identity_reading(s)
    ident.append({**s, 'reading': readings[c]})
    det += dd
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  pd.DataFrame(det4 + det).to_csv(out / 'checks_detail.csv', index=False)

  sp, sm, cons, counts = f34.build(okall, [(f'RC({c})', 'RC', (c, 'r1'), (c, 'r2'), False) for c in conds])
  con = contrasts.summarize(sp, sm, cons, args) if len(sp) else pd.DataFrame()
  reg = registered_pairs(label, args)
  rates = rates_table(label, sp, args)
  ext = extras(label, sp, reg, args)
  regrows = registered_rows(label, args)
  bound = bound_table(det) if label == 'rcc' else (bound_table(det, None, 'follow-up 30 targets') if label == 'rcd'
                                                   else pd.DataFrame())
  if label == 'rcd':
    extra_out['d_t'] = d_t_rcd(sp, reg, regrows, args)
    extra_out['cost'] = cost_r2_r1(okall, conds)
  mo = pd.concat([xvm.main_output_changes(okall, c, [('r1', 'r2', 'new VM')]) for c in conds], ignore_index=True)
  outputs = {'completeness': comp, 'contrasts': con, 'identity': pd.DataFrame(ident), 'rates': rates, 'extra': ext,
             'registered': regrows, 'main_output': mo, 'stack': stack, 'vm_names': vms, 'pairs_seed': sp,
             'pairs_sample': sm, 'counts': counts}
  if label in ('rcc', 'rcd'):
    outputs['bound'] = bound
  outputs.update(extra_out)
  for name, df in outputs.items():
    df.to_csv(out / f'{name}.csv', index=False)
  (out / 'report.md').write_text(report(label, chk, comp, ident, rates, ext, regrows, bound, mo,
                                        statement(label, readings, bound), extra_out, pinned))
  print((out / 'report.md').read_text())
  return 0


def report(label, chk, comp, ident, rates, ext, regrows, bound, mo, stmt, extra_out=None, pinned=True):
  pct = f34.pct
  cfg = LABELS[label]
  L = [f'# Follow-up {cfg["fu"]}: {cfg["title"]}', '',
       f'notes/analysis_plan.md section 10, row "Follow-up experiment {cfg["fu"]}" (label {label}); reported whatever '
       'it shows.', '', '## Checks', '', '| check | condition | value | result |', '|---|---|---|---|']
  L += [f'| {r["check"]} | {r["condition"]} | {r["value"]} | {r["detail"]} |' for r in chk]
  inc = comp[comp.status != 'complete']
  L += ['', f'Completeness: {len(comp) - len(inc)} of {len(comp)} planned (condition, r2, seed) cells complete'
        + ('' if inc.empty else '; not complete: ' + ', '.join(
            f'{r.condition} seed {r.seed} ({r.targets_with_5_samples}/{r.planned_targets}, {r.status})'
            for r in inc.itertuples())) + '.', '', '## Reading (rule e1)', '']
  L += [f'- {r["condition"]}: {r["value"]}; **{r["reading"]}**.' for r in ident]
  L += ['', f'Statement: {stmt}.', '']
  if len(bound):
    L += ['## Targets with a change and the exact bound', '',
          '| targets | n | with a change | with a differing file | one-sided 95% upper bound |', '|---|---|---|---|---|']
    L += [f'| {r.targets} | {r.n_targets} | {r.targets_with_a_change} | {r.targets_with_a_differing_file} | '
          f'{pct(r.upper_bound_95_one_sided)} |' for r in bound.itertuples()]
    L += ['']
  L += ['## Recompilation rates', '', '| contrast | targets | statistic | estimate | 95% CI | n | targets |',
        '|---|---|---|---|---|---|---|']
  L += [f'| {r.contrast} | {r.targets} | {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | '
        f'{r.n} | {r.n_targets} |' for r in rates.itertuples()]
  if len(ext):
    L += ['', '## With the measured recompilation term (descriptive; the registered reading stands)', '',
          '| quantity | statistic | estimate | 95% CI | targets | reading |', '|---|---|---|---|---|---|']
    L += [f'| {r.quantity} | {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n_targets} | '
          f'{r.reading} |' for r in ext.itertuples()]
  if len(regrows):
    L += ['', f'Registered values beside them: {len(regrows)} rows in registered.csv (copied, not recomputed).']
  if label == 'rcd':
    L += report_rcd(regrows, extra_out or {}, pinned)
  L += ['', '## Main output (descriptive)', '', '| sides | targets | main output differs | its success differs |',
        '|---|---|---|---|']
  L += [f'| {r.sides} | {r.targets} | {r.main_output_differs} | {r.success_differs} |' for r in mo.itertuples()]
  return '\n'.join(L) + '\n'


def report_rcd(regrows, extra_out, pinned):
  """The rcd sections of the report: D_T with RC(Hfd) measured beside the registered value, the copies, cost."""
  pct = f34.pct
  L = []
  dt = extra_out.get('d_t', pd.DataFrame())
  if len(dt):
    L += ['', '## D_T of (Hfd,Afd) with RC(Hfd) measured (descriptive; the registered reading stands)', '',
          '| statistic | recomputed | 95% CI | targets | rule of follow-up 17 | registered (RC(Hfd) set to 0) | '
          'registered reading | same reading |', '|---|---|---|---|---|---|---|---|']
    L += [f'| {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n_targets} | '
          f'{r.reading_recomputed} | {pct(r.registered_estimate)} [{pct(r.registered_ci_low)}, '
          f'{pct(r.registered_ci_high)}] | {r.registered_reading} | {r.same_reading} |' for r in dt.itertuples()]
    e1 = dt[dt.statistic == contrasts.FLIP_STATS[0]]
    if len(e1):
      r = e1.iloc[0]
      L += ['', f'Follow-up 17\'s rule ("reduced" if the 95% interval lies below 0) reads the recomputed D_T as '
            f'"{r.reading_recomputed}" and read the registered one as "{r.registered_reading}": '
            + ('the same reading.' if r.same_reading else 'a different reading. The registered reading stands.')]
  if len(regrows):
    reg = regrows[regrows.source != 'follow-up 17 part_b.csv']
    L += ['', '## Registered values beside RC(Hfd) (copied, not recomputed)', '',
          '| quantity | source | statistic | estimate | 95% CI |', '|---|---|---|---|---|']
    for r in reg.to_dict('records'):
      name = r.get('contrast') if isinstance(r.get('contrast'), str) else r.get('comparison')
      L.append(f'| {name} | {r["source"]} | {r["statistic"]} | {pct(r["estimate"])} | {pct(r["ci_low"])} to '
               f'{pct(r["ci_high"])} |')
    L += ['', 'RC(Hfd) is measured across VMs. Follow-up 21 did not distinguish a recompilation on a new VM from one on '
          'the same VM on the two arms where it measured both (X(G) and X(A) above).']
  if not pinned:
    L += ['', 'At least one r2 session ran without the python_install key: r2 and r1 differ in the Python install as '
          'well, and the reading of rule 1 carries that difference (check 4b).']
  cst = extra_out.get('cost', pd.DataFrame())
  if len(cst):
    L += ['', '## Cost, r2 against r1 (descriptive)', '',
          '| condition | bucket | processes r2 / r1 | wall time ratio | compile time ratio | compiled memory ratio |',
          '|---|---|---|---|---|---|']
    L += [f'| {r.condition} | {r.bucket} | {r.n_r2} / {r.n_r1} | {r.wall_ratio:.2f} | {r.compile_ratio:.2f} | '
          f'{r.compiled_memory_ratio:.2f} |' for r in cst.itertuples()]
  return L


if __name__ == '__main__':
  sys.exit(main())
