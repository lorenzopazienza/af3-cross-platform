"""Follow-up 22, XLA's deterministic flag with AlphaFold 3's default Triton attention (label tdt;
notes/analysis_plan.md section 10, row "Follow-up experiment 22").

    analysis/.venv/bin/python analysis/tdt.py --samples <collect.py samples.csv of the tdt sessions> --out DIR [--a-only]

Conditions. Follow-up 22 (label tdt), from each process's configuration (collect.py unchanged): l4_triton_det -> GTd
(part A), a100_triton_det -> ATd (part B, optional: with --a-only, or without ATd sessions, its rows say "not run").
r1 and r2 of each arm ran in separate parts, r2 on new VMs. References, from their analysis folders: GT r1 and V6 r1
of the main study (--main, primary_v2); GT r2 of follow-up 15 (--rcx, label rcx, l4_triton); AT r1 of follow-up 3
(--a100); AT r2 of follow-up 18 (--tri, label tri, a100_triton). Registered seed pairs: RC(GT) (follow-up 15), RC(AT)
and HW(GT,AT) (follow-up 18), HW(V6,GT) (main study).
Checks (item c), before anything is compared; the analysis stops if 1 or 2 fails:
  1 every process of the tdt sessions exits 0 or its failure is recorded;
  2 one machine type per condition (2), the reference arm's (2b: g2-standard-8, a2-ultragpu-1g);
  3 completeness: GTd (and ATd) r1 and r2, the 60 targets, seeds 1 to 5;
  4 settings: --xla_gpu_deterministic_ops=true as a word of XLA_FLAGS in session.json's xla_env, the attention
    triton in the recorded configuration (session.json config, flash_attention_implementation) and in collect.py's
    attention column, and the expected device (NVIDIA L4, NVIDIA A100-SXM4-80GB), in every process (4a); every
    session's stack against the reference arm's r1 sessions (4b, xvm.check_stack; GTd against GT r1, ATd against AT
    r1), any difference listed (the flag, the Python patch release and the image family are expected); reported;
  5 every r2 session's VM name differs from the r1 VM names of the same target (xvm.check_vms); reported;
  6 (reproduction, reported) RC(GT) recomputed (GT r1 of the main study against GT r2 of follow-up 15) equals
    follow-up 15's seed pairs unit by unit, and RC(AT) recomputed equals follow-up 18's.
Statistics (item d): section 5's target-clustered bootstrap (--replicates 10000, --seed 2026), paired on (target,
seed), per-seed top-1, seeds 1 to 5. For X in {GTd, ATd} with reference R in {GT, AT}: RC(X) = X r1 against X r2,
the three flip statistics, the M4 and M5 medians, the bit-identical fraction of samples (contrasts.summarize) and the
bit-identical (target, seed) of the light-fetch files (the mmCIF timestamp masked, xvm.light_identity); RC(X) minus
RC(R) (fu13.diff_two, the same resampled targets; RC(R) as recomputed, check 6); DT(R) = R r1 against X r1 (as DET
in the main study); HW(V6,GTd) beside the registered HW(V6,GT), and HW(GTd,ATd) beside the registered HW(GT,AT),
descriptive; cost: the ratio of the median process wall time, compile time and compiled device memory, overall and
per bucket, X to R (r1 processes).
Reading rules (item e): (1) for each arm, "recompilation bit-identical with the deterministic flag and Triton
attention" if every (target, seed) of r2 is identical to r1 in the compared files; otherwise "not bit-identical with
the deterministic flag and Triton attention: N of M (target, seed) differ or lack files". (2) The top-1 flip rate of
recompilation is "reduced with the flag" if the 95% interval of RC(X) minus RC(R) lies below 0, "not reduced"
otherwise (the success flip and flips that matter secondary, the same rule). (3) Statement, for the L4 (the A100 in
the same words): if (2) fails, "the deterministic flag did not reduce the recompilation differences with Triton
attention on the L4"; if (1) and (2) hold, "the deterministic flag made recompilation with Triton attention
bit-identical on the L4, on new VMs"; if (1) fails and (2) holds, "the deterministic flag reduced but did not remove
the recompilation differences with Triton attention on the L4". No direction is predicted.
Outputs in --out: checks.csv, checks_detail.csv, stack.csv, vm_names.csv, completeness.csv, contrasts.csv,
identity.csv, rc_vs_ref.csv, registered.csv, cost.csv, pairs_seed.csv, pairs_sample.csv, counts.csv, report.md.
"""
import argparse
import pathlib
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import aut  # noqa: E402
import contrasts  # noqa: E402
import followup34 as f34  # noqa: E402
import fu13  # noqa: E402
import fu14  # noqa: E402
import rcn  # noqa: E402
import xvm  # noqa: E402

AN = REPO / 'results' / 'analysis'
SEEDS = [1, 2, 3, 4, 5]
CONFIG = {'l4_triton_det': 'GTd', 'a100_triton_det': 'ATd'}
REF = {'GTd': 'GT', 'ATd': 'AT'}
CHIP = {'GTd': 'L4', 'ATd': 'A100'}
DEVICE = {'GTd': 'NVIDIA L4', 'ATd': 'NVIDIA A100-SXM4-80GB'}
MACHINE = {'GTd': 'g2-standard-8', 'ATd': 'a2-ultragpu-1g'}
PART = {'GTd': 'A', 'ATd': 'B'}
FLAG = '--xla_gpu_deterministic_ops=true'
BIT_IDENTICAL = 'recompilation bit-identical with the deterministic flag and Triton attention'
REDUCED = 'reduced with the flag'
REGISTERED = {'RC(GT)': 'rcx', 'RC(AT)': 'tri', 'HW(GT,AT)': 'tri', 'HW(V6,GT)': 'main'}


def specs(conds):
  s = []
  for x in conds:
    r = REF[x]
    s += [(f'RC({x})', 'RC', (x, 'r1'), (x, 'r2'), False), (f'RC({r})', 'RC', (r, 'r1'), (r, 'r2'), False),
          (f'DT({r})', 'DET', (r, 'r1'), (x, 'r1'), False)]
  if 'GTd' in conds:
    s.append(('HW(V6,GTd)', 'HW', ('V6', 'r1'), ('GTd', 'r1'), False))
  if {'GTd', 'ATd'} <= set(conds):
    s.append(('HW(GTd,ATd)', 'HW', ('GTd', 'r1'), ('ATd', 'r1'), False))
  return s


# ---------------------------------------------------------------- loading

def load_tdt(path, a_only=False):
  d = pd.read_csv(path, low_memory=False)
  d = d[(d.label == 'tdt') & (d.num_recycles == 10) & (d.num_diffusion_samples == 5)].copy()
  d['condition'] = d.config.map(CONFIG)
  if d.condition.isna().any():
    raise SystemExit(f'sessions of label tdt with configurations not of follow-up 22: {sorted(set(d[d.condition.isna()].config))}')
  if not d.repetition.isin(['r1', 'r2']).all():
    raise SystemExit(f'tdt processes with repetitions other than r1 and r2: {sorted(set(d.repetition) - {"r1", "r2"})}')
  return d[d.condition == 'GTd'] if a_only else d


def load_reference(args):
  """GT r1 and V6 r1 (main study), GT r2 (follow-up 15), AT r1 (follow-up 3), AT r2 (follow-up 18); a missing folder
  leaves its arm out (its contrasts are then not computed)."""
  frames = []
  m = rcn.read_optional(pathlib.Path(args.main) / 'samples.csv')
  if m is not None:
    m = f34.load_samples(pathlib.Path(args.main) / 'samples.csv', ['main'])
    frames.append(m[((m.condition == 'GT') | (m.condition == 'V6')) & (m.repetition == 'r1')])
  for path, label, config, cond, rep in ((args.rcx, 'rcx', 'l4_triton', 'GT', 'r2'),
                                         (args.a100, 'a100', 'a100_triton', 'AT', 'r1'),
                                         (args.tri, 'tri', 'a100_triton', 'AT', 'r2')):
    r = rcn.read_optional(pathlib.Path(path) / 'samples.csv')
    if r is not None:
      r = r[(r.label == label) & (r.config == config) & (r.repetition == rep) & (r.num_recycles == 10)
            & (r.num_diffusion_samples == 5)].copy()
      r['condition'] = cond
      frames.append(r)
  return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def registered_pairs(args):
  src = {'rcx': pathlib.Path(args.rcx) / 'pairs_seed.csv', 'tri': pathlib.Path(args.tri) / 'pairs_seed.csv',
         'main': pathlib.Path(args.main) / 'contrasts' / 'pairs_seed.csv'}
  out = {}
  for name, key in REGISTERED.items():
    p = rcn.read_optional(src[key])
    if p is not None:
      out[name] = p[p.contrast == name]
  return out


# ---------------------------------------------------------------- checks

def check_machine_ref(d):
  rows = []
  for c, g in d.groupby('condition'):
    types = sorted(g.machine_type.dropna().astype(str).unique())
    rows.append({'check': '2b the machine type is the reference arm\'s', 'condition': c, 'value': ', '.join(types),
                 'detail': 'pass' if types == [MACHINE[c]] else f'FAIL: expected {MACHINE[c]}'})
  return rows


def want_settings(r, sj, settings):
  _, env = settings
  flags = str(env.get('XLA_FLAGS', '')).split()
  att = (sj.get('config') or {}).get('flash_attention_implementation')
  ok = FLAG in flags and att == 'triton' and str(r.get('attention')) == 'triton' \
      and r.get('device_kind') == DEVICE[r['condition']]
  return ok, f'XLA_FLAGS {env.get("XLA_FLAGS")}, attention {att}/{r.get("attention")}, device {r.get("device_kind")}'


def check_settings(d, root=REPO):
  return rcn.check_process(d, '4a the flag, Triton attention and the device in every process', want_settings, root)


def check_registered(sp, reg, conds):
  rows = []
  for x in conds:
    name = f'RC({REF[x]})'
    if name not in reg:
      rows.append({'check': '6 RC of the reference recomputed equals the registered one', 'condition': REF[x],
                   'value': 'no registered pairs', 'detail': 'reported: not compared'})
      continue
    a = reg[name].set_index(['target', 'seed_a'])[contrasts.FLIP_STATS].astype(bool).sort_index()
    b = sp[sp.contrast == name].set_index(['target', 'seed_a'])[contrasts.FLIP_STATS].astype(bool).sort_index()
    same = len(a) == len(b) and a.index.equals(b.index) and (a.values == b.values).all()
    rows.append({'check': '6 RC of the reference recomputed equals the registered one', 'condition': REF[x],
                 'value': f'{len(b)} recomputed, {len(a)} registered (seed) units',
                 'detail': 'pass' if same else 'reported: differs from the registered seed pairs'})
  return rows


# ---------------------------------------------------------------- readings

def identity_reading(ident):
  return rcn.identity_reading(ident, BIT_IDENTICAL, 'not bit-identical with the deterministic flag and Triton attention')


def reduced_reading(ci_high):
  if ci_high != ci_high:
    return 'not computed'
  return REDUCED if ci_high < 0 else 'not reduced'


def statement(x, e1, e2):
  chip = CHIP[x]
  if e1 == 'not run':
    return f'{x}: not run'
  if e2 != REDUCED:
    return f'the deterministic flag did not reduce the recompilation differences with Triton attention on the {chip}'
  if e1 == BIT_IDENTICAL:
    return f'the deterministic flag made recompilation with Triton attention bit-identical on the {chip}, on new VMs'
  return f'the deterministic flag reduced but did not remove the recompilation differences with Triton attention on the {chip}'


# ---------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--samples', required=True)
  ap.add_argument('--main', default=str(AN / 'main_20261014' / 'primary_v2'))
  ap.add_argument('--rcx', default=str(AN / 'rcx_20261115'))
  ap.add_argument('--a100', default=str(AN / 'a100_20261018'))
  ap.add_argument('--tri', default=str(AN / 'tri_20261124'))
  ap.add_argument('--targets', default=str(REPO / 'targets' / 'posebusters_subset.csv'))
  ap.add_argument('--a-only', action='store_true', help='part B not run: analyse GTd only')
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  all_targets = sorted(pd.read_csv(args.targets, dtype=str).pdb_id)

  d = load_tdt(args.samples, args.a_only)
  conds = [c for c in ('GTd', 'ATd') if (d.condition == c).any()]
  chk = fu13.check_exit(d) + fu13.check_machine(d) + check_machine_ref(d)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  if any(r['detail'] != 'pass' for r in chk):
    raise SystemExit('check 1 or 2 failed (checks.csv); nothing is compared')
  ref = load_reference(args)
  okall = f34.union(d, ref) if len(ref) else f34.sample_rows(d)
  comp = rcn.planned_completeness(okall, [(c, rep, s, all_targets) for c in ('GTd', 'ATd') for rep in ('r1', 'r2')
                                          for s in SEEDS])
  comp['part'] = comp.condition.map(PART)
  s4, det4 = check_settings(d)
  new_s = {c: [xvm.session_name(s) for s in d[d.condition == c].session] for c in conds}
  ref_s = {c: [xvm.session_name(s) for s in ref[(ref.condition == REF[c]) & (ref.repetition == 'r1')].session]
           for c in conds} if len(ref) else {}
  s4b, stack = xvm.check_stack(new_s, ref_s, '4b stack of every session against the reference arm\'s r1 sessions')
  s5, vms = rcn.vm_check(d[d.repetition == 'r2'], d[d.repetition == 'r1'],
                         '5 every r2 VM differs from the r1 VMs of its target')
  chk += s4 + s4b + s5
  ident, det, e1 = [], [], {}
  for x in ('GTd', 'ATd'):
    s, dd = xvm.light_identity(okall, (x, 'r1'), (x, 'r2'), f'rule e1: {x} r2 against r1 (light-fetch files)')
    e1[x] = identity_reading(s)
    ident.append({**s, 'reading': e1[x]})
    det += dd

  sp, sm, cons, counts = f34.build(okall, specs(conds))
  reg = registered_pairs(args)
  chk += check_registered(sp, reg, conds)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  pd.DataFrame(det4 + det).to_csv(out / 'checks_detail.csv', index=False)

  con = contrasts.summarize(sp, sm, cons, args) if len(sp) else pd.DataFrame()
  vs, e2 = [], {}
  for x in conds:
    rows = pd.DataFrame(xvm.diff_rows(sp, f'RC({x})', f'RC({REF[x]})', f'RC({x}) minus RC({REF[x]})', args))
    rows['arm'] = x
    rows['role'] = ['primary' if st == 'flip_top1' else 'secondary' for st in rows.statistic]
    rows['reading'] = [reduced_reading(h) if n else 'not computed' for h, n in zip(rows.ci_high, rows.n_targets)]
    e2[x] = rows[rows.statistic == 'flip_top1'].reading.iloc[0]
    vs.append(rows)
  vs = pd.concat(vs, ignore_index=True) if vs else pd.DataFrame()
  regrows = []
  for name, f in reg.items():
    if name.startswith('HW'):
      for st in contrasts.FLIP_STATS:
        regrows.append({'contrast': name, 'statistic': st, 'source': REGISTERED[name], **rcn.rate(f, st, args)})
  regrows = pd.DataFrame(regrows)
  proc = fu14.processes(okall[okall.repetition == 'r1'].assign(
      condition=lambda x: x.condition))
  proc = proc[proc.condition.isin(conds + [REF[x] for x in conds])]
  pairs = [(x, REF[x]) for x in conds]
  cst = fu13.cost(proc, pairs)
  if len(cst):
    cst = cst.merge(pd.concat([aut.compile_cost(proc, x, REF[x]) for x in conds], ignore_index=True),
                    on=['new', 'reference', 'bucket'], how='left')
  statements = {x: statement(x, e1[x], e2.get(x, 'not computed')) for x in ('GTd', 'ATd')}
  outputs = {'completeness': comp, 'contrasts': con, 'identity': pd.DataFrame(ident), 'rc_vs_ref': vs,
             'registered': regrows, 'cost': cst, 'stack': stack, 'vm_names': vms, 'pairs_seed': sp,
             'pairs_sample': sm, 'counts': counts}
  for name, df in outputs.items():
    df.to_csv(out / f'{name}.csv', index=False)
  (out / 'report.md').write_text(report(chk, comp, con, ident, vs, regrows, cst, e1, e2, statements))
  print((out / 'report.md').read_text())
  return 0


def report(chk, comp, con, ident, vs, regrows, cst, e1, e2, statements):
  pct, num = f34.pct, f34.num
  L = ['# Follow-up 22: the deterministic flag with Triton attention', '',
       'notes/analysis_plan.md section 10, row "Follow-up experiment 22" (label tdt); reported whatever it shows.', '',
       '## Checks', '', '| check | condition | value | result |', '|---|---|---|---|']
  L += [f'| {r["check"]} | {r["condition"]} | {r["value"]} | {r["detail"]} |' for r in chk]
  inc = comp[comp.status != 'complete']
  L += ['', f'Completeness: {len(comp) - len(inc)} of {len(comp)} planned (condition, repetition, seed) cells complete'
        + ('' if inc.empty else '; not complete: ' + ', '.join(
            f'{r.condition} {r.repetition} seed {r.seed} ({r.targets_with_5_samples}/{r.planned_targets}, {r.status}, '
            f'part {r.part})' for r in inc.itertuples())) + '.', '', '## Readings (item e)', '']
  for x in ('GTd', 'ATd'):
    L += [f'- {x}, rule 1: {e1[x]}.', f'- {x}, rule 2 (top-1): {e2.get(x, "not computed")}.',
          f'- {x}, rule 3: **{statements[x]}**.']
  L += ['', '## RC of the new arm minus RC of the reference arm (rule 2)', '',
        '| comparison | statistic | role | estimate | 95% CI | targets | reading |', '|---|---|---|---|---|---|---|']
  L += [f'| {r.comparison} | {r.statistic} | {r.role} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | '
        f'{r.n_targets} | {r.reading} |' for r in vs.itertuples()]
  L += ['', '## Bit-identical (target, seed), the light-fetch files', '']
  L += [f'- {r["condition"]}: {r["value"]}' for r in ident]
  L += ['', '## Contrasts', '', '| contrast | statistic | estimate | 95% CI | n | targets |', '|---|---|---|---|---|---|']
  if len(con):
    keep = con[con.statistic.isin(contrasts.FLIP_STATS + ['m4_ligand_rmsd_median', 'm4_ca_rmsd_global_median',
                                                          'm5_ranking_score_median', 'bit_identical_fraction'])]
    for r in keep.itertuples():
      fmt = pct if r.statistic in contrasts.FLIP_STATS + ['bit_identical_fraction'] else num
      L.append(f'| {r.contrast} | {r.statistic} | {fmt(r.estimate)} | {fmt(r.ci_low)} to {fmt(r.ci_high)} | {r.n} | '
               f'{r.n_targets} |')
  if len(regrows):
    L += ['', 'Registered, beside HW(V6,GTd) and HW(GTd,ATd) (copied seed pairs, rates recomputed from them):', '',
          '| contrast | statistic | estimate | 95% CI | n | source |', '|---|---|---|---|---|---|']
    L += [f'| {r.contrast} | {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n} | '
          f'{r.source} |' for r in regrows.itertuples()]
  L += ['', '## Cost (descriptive, r1 processes)', '',
        '| new / reference | bucket | wall ratio | compile ratio | compiled memory ratio | n |', '|---|---|---|---|---|---|']
  L += [f'| {r.new} / {r.reference} | {r.bucket} | {num(r.wall_ratio)} | {num(r.compile_ratio)} | '
        f'{num(r.compiled_memory_ratio)} | {r.n_new}, {r.n_reference} |' for r in cst.itertuples()]
  return '\n'.join(L) + '\n'


if __name__ == '__main__':
  sys.exit(main())
