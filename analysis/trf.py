"""Follow-up 24, the float32 trunk at the highest matmul precision with AlphaFold 3's Triton attention (label trf;
notes/analysis_plan.md section 10, row "Follow-up experiment 24").

    analysis/.venv/bin/python analysis/trf.py --samples <collect.py samples.csv of the trf sessions> --out DIR

Conditions. Follow-up 24 (label trf), from each process's configuration (collect.py unchanged):
l4_triton_fu24_f32 -> GTf: r1 on the 60 targets, seeds 1 to 5; r2 on the 10 pilot targets, seeds 1 to 5, in separate
parts on new VMs. References, from their analysis folders: V6f and Gf r1 and r2 of follow-up 13 (--fu13), V5f, Af and
Hf r1 of follow-up 14 (--fu14), GT, G and V6 r1 of the main study (--main, primary_v2). Registered seed pairs, copied:
RC(Gf) (follow-up 13), RC(GT) (follow-up 15, --rcx).
Checks (item c), before anything is compared; the analysis stops if 1 or 2 fails:
  1 every process of the trf sessions exits 0 or its failure is recorded;
  2 one machine type, g2-standard-8;
  3 completeness: GTf r1, the 60 targets, seeds 1 to 5; GTf r2, the 10 pilot targets, seeds 1 to 5;
  4 settings: af3_entry_stats.json records global_config_bfloat16 none, session.json's xla_env
    JAX_DEFAULT_MATMUL_PRECISION=highest, the attention is triton (session.json config and collect.py's attention
    column) and the device NVIDIA L4, in every process (4a); every session's stack against Gf's sessions (4b,
    xvm.check_stack), any difference listed (the attention and the Python patch release are expected); reported;
  5 every r2 session's VM name differs from the r1 VM names of the same target (xvm.check_vms); reported;
  6 memory: per bucket, the largest compiled device memory against the device limit; every out-of-memory stop listed.
Statistics (item d): section 5's target-clustered bootstrap (--replicates 10000, --seed 2026), paired on (target,
seed), per-seed top-1, seeds 1 to 5. Primary: c_t = HW(V6f,GTf), the top-1 flip rate between the v6e and the L4 with
the float32 trunk at the highest precision, the L4 with Triton attention. Secondary agreement pairs: HW(GTf,Af),
HW(GTf,Hf), HW(V5f,GTf); DU_f = HW(Gf,GTf), the attention on one L4 with the float32 trunk. Descriptive: D_FT =
HW(V6f,GTf) minus HW(V6,GT) (fu13.diff_two, the same resampled targets); FT(GT) = GT r1 against GTf r1; RC(GTf) on the
10 pilot targets (rates and bit-identical (target, seed) of the light-fetch files, the mmCIF timestamp masked) beside
the registered RC(Gf) and RC(GT); the per-seed top-1 success rate (M1) of GTf, Gf, V6f, Af, Hf and GT; AlphaFold 3's
main output (winners.main_output over the 25 samples of seeds 1 to 5) of GTf against V6f, Gf, Af and Hf: on how many
targets it differs and on how many its success differs; cost: ratios of the median process wall time, compile time
and compiled device memory, GTf to Gf and to GT (r1 processes).
Reading rules (item e): (1) "agree" if the upper limit of the 95% interval of the top-1 flip rate is below 5.0
percentage points (follow-up 14's threshold), "agreement not shown" otherwise, for c_t (primary) and for each
secondary pair. (2) If c_t reads "agree": "with Triton attention, the float32 trunk at the highest precision keeps
the v6e and the L4 in agreement"; otherwise "agreement with Triton attention not shown"; the pairs that agree and those
that do not are named. (3) DU_f with the rule of (1): "Triton attention does not change the top-ranked sample of the
float32 trunk on the L4" if it agrees, "a change of the top-ranked sample by Triton attention on the L4 not excluded"
otherwise. RC(GTf) is descriptive, a pilot value.
Outputs in --out: checks.csv, checks_detail.csv, stack.csv, vm_names.csv, completeness.csv, contrasts.csv, agree.csv,
d_ft.csv, recompilation.csv, identity.csv, success.csv, main_output.csv, cost.csv, memory.csv, pairs_seed.csv,
pairs_sample.csv, counts.csv, report.md.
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
import winners  # noqa: E402
import xvm  # noqa: E402

AN = REPO / 'results' / 'analysis'
THRESHOLD = 0.05                      # rule e1, follow-up 14's threshold, unchanged
SEEDS = [1, 2, 3, 4, 5]
CONFIG = {'l4_triton_fu24_f32': 'GTf'}
DEVICE = 'NVIDIA L4'
MACHINE = 'g2-standard-8'
PRIMARY = ('V6f', 'GTf')
SECONDARY = [('GTf', 'Af'), ('GTf', 'Hf'), ('V5f', 'GTf')]
DU = ('Gf', 'GTf')
MO_PAIRS = [('GTf', 'V6f'), ('GTf', 'Gf'), ('GTf', 'Af'), ('GTf', 'Hf')]
AGREE_STATEMENT = 'with Triton attention, the float32 trunk at the highest precision keeps the v6e and the L4 in agreement'
NOT_SHOWN_STATEMENT = 'agreement with Triton attention not shown'


def hw(p, q):
  return f'HW({p},{q})'


def specs():
  s = [(hw(*PRIMARY), 'HW', (PRIMARY[0], 'r1'), (PRIMARY[1], 'r1'), True)]
  s += [(hw(p, q), 'HW', (p, 'r1'), (q, 'r1'), False) for p, q in SECONDARY + [DU]]
  s += [('HW(V6,GT)', 'HW', ('V6', 'r1'), ('GT', 'r1'), False), ('FT(GT)', 'F', ('GT', 'r1'), ('GTf', 'r1'), False),
        ('RC(GTf)', 'RC', ('GTf', 'r1'), ('GTf', 'r2'), False)]
  return s


# ---------------------------------------------------------------- loading

def load_trf(path):
  d = pd.read_csv(path, low_memory=False)
  d = d[(d.label == 'trf') & (d.num_recycles == 10) & (d.num_diffusion_samples == 5)].copy()
  d['condition'] = d.config.map(CONFIG)
  if d.condition.isna().any():
    raise SystemExit(f'sessions of label trf with configurations not of follow-up 24: {sorted(set(d[d.condition.isna()].config))}')
  if not d.repetition.isin(['r1', 'r2']).all():
    raise SystemExit(f'trf processes with repetitions other than r1 and r2: {sorted(set(d.repetition) - {"r1", "r2"})}')
  return d


def load_reference(args):
  """V6f, Gf (follow-up 13), V5f, Af, Hf (follow-up 14), GT, G, V6 (main study), r1; a missing folder leaves its arms
  out."""
  frames = []
  if rcn.read_optional(pathlib.Path(args.fu13) / 'samples.csv') is not None:
    f13 = fu14.load_fu13(pathlib.Path(args.fu13) / 'samples.csv')
    frames.append(f13[f13.condition.isin(['V6f', 'Gf']) & (f13.repetition == 'r1')])
  if rcn.read_optional(pathlib.Path(args.fu14) / 'samples.csv') is not None:
    f14 = fu14.load_f32(pathlib.Path(args.fu14) / 'samples.csv')
    frames.append(f14[f14.condition.isin(['V5f', 'Af', 'Hf']) & (f14.repetition == 'r1')])
  if rcn.read_optional(pathlib.Path(args.main) / 'samples.csv') is not None:
    m = f34.load_samples(pathlib.Path(args.main) / 'samples.csv', ['main'])
    frames.append(m[m.condition.isin(['GT', 'G', 'V6']) & (m.repetition == 'r1')])
  return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def registered_pairs(args):
  out = {}
  for name, path in (('RC(Gf)', pathlib.Path(args.fu13) / 'pairs_seed.csv'),
                     ('RC(GT)', pathlib.Path(args.rcx) / 'pairs_seed.csv')):
    p = rcn.read_optional(path)
    if p is not None:
      out[name] = p[p.contrast == name]
  return out


# ---------------------------------------------------------------- checks

def check_machine_l4(d):
  types = sorted(d.machine_type.dropna().astype(str).unique())
  return [{'check': '2b the machine type is the L4\'s', 'condition': 'GTf', 'value': ', '.join(types),
           'detail': 'pass' if types == [MACHINE] else f'FAIL: expected {MACHINE}'}]


def want_settings(r, sj, settings):
  bf16, env = settings
  att = (sj.get('config') or {}).get('flash_attention_implementation')
  ok = bf16 == 'none' and env.get('JAX_DEFAULT_MATMUL_PRECISION') == 'highest' and att == 'triton' \
      and str(r.get('attention')) == 'triton' and r.get('device_kind') == DEVICE
  return ok, (f'bfloat16 {bf16}, JAX_DEFAULT_MATMUL_PRECISION {env.get("JAX_DEFAULT_MATMUL_PRECISION", "absent")}, '
              f'attention {att}/{r.get("attention")}, device {r.get("device_kind")}')


def check_settings(d, root=REPO):
  return rcn.check_process(d, '4a float32 trunk, highest precision, Triton attention and the L4 in every process',
                           want_settings, root)


# ---------------------------------------------------------------- readings

def agree_reading(ci_high):
  if ci_high != ci_high:
    return 'not computed'
  return 'agree' if ci_high < THRESHOLD else 'agreement not shown'


def agree_table(sp, args):
  rows = []
  for (p, q), role in [(PRIMARY, 'primary (c_t)')] + [(x, 'secondary') for x in SECONDARY] + [(DU, 'DU_f')]:
    r = rcn.rate(sp[sp.contrast == hw(p, q)], 'flip_top1', args)
    rows.append({'pair': hw(p, q), 'role': role, 'n': r['n'], 'n_targets': r['n_targets'], 'flip_top1': r['estimate'],
                 'ci_low': r['ci_low'], 'ci_high': r['ci_high'], 'threshold': THRESHOLD,
                 'reading': agree_reading(r['ci_high']) if r['n'] else 'not computed'})
  return pd.DataFrame(rows)


def statement(agree):
  prim = agree[agree.role == 'primary (c_t)'].reading.iloc[0]
  pairs = agree[agree.role != 'DU_f']
  named = ('; agree: ' + (', '.join(pairs[pairs.reading == 'agree'].pair) or 'none') + '; agreement not shown: '
           + (', '.join(pairs[pairs.reading == 'agreement not shown'].pair) or 'none')
           + ('; not computed: ' + ', '.join(pairs[pairs.reading == 'not computed'].pair)
              if (pairs.reading == 'not computed').any() else ''))
  if prim == 'not computed':
    return 'not computed' + named
  return (AGREE_STATEMENT if prim == 'agree' else NOT_SHOWN_STATEMENT) + named


def du_statement(agree):
  r = agree[agree.role == 'DU_f'].reading.iloc[0]
  if r == 'agree':
    return 'Triton attention does not change the top-ranked sample of the float32 trunk on the L4'
  if r == 'not computed':
    return 'not computed'
  return 'a change of the top-ranked sample by Triton attention on the L4 not excluded'


def recompilation(sp, reg, args):
  rows = []
  for name, f in [('RC(GTf), 10 pilot targets', sp[sp.contrast == 'RC(GTf)'])] + \
      [(f'{n} (registered)', reg[n]) for n in ('RC(Gf)', 'RC(GT)') if n in reg]:
    for st in contrasts.FLIP_STATS:
      rows.append({'comparison': name, 'statistic': st, **rcn.rate(f, st, args)})
  return pd.DataFrame(rows)


def main_output_table(okall, pairs=MO_PAIRS):
  """Per pair: targets whose main output (winners.main_output over seeds 1 to 5) differs, and targets whose main
  output's success differs; only targets with the five seeds on both sides (descriptive)."""
  rows = []
  for a, b in pairs:
    ga = okall[(okall.condition == a) & (okall.repetition == 'r1') & okall.seed.isin(SEEDS)]
    gb = okall[(okall.condition == b) & (okall.repetition == 'r1') & okall.seed.isin(SEEDS)]
    n = n_diff = n_succ = 0
    changed = []
    for t in sorted(set(ga.target) & set(gb.target)):
      xa, xb = ga[ga.target == t], gb[gb.target == t]
      if sorted(set(xa.seed) & set(xb.seed)) != SEEDS:
        continue
      ma, mb = winners.main_output(xa), winners.main_output(xb)
      n += 1
      if (int(ma.seed), int(ma['sample'])) != (int(mb.seed), int(mb['sample'])):
        n_diff += 1
        changed.append(t)
      n_succ += bool(ma.m1_success == True) != bool(mb.m1_success == True)  # noqa: E712
    rows.append({'sides': f'{a} against {b}', 'targets': n, 'main_output_differs': n_diff,
                 'main_output_success_differs': n_succ, 'targets_differ': ' '.join(changed)})
  return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--samples', required=True)
  ap.add_argument('--main', default=str(AN / 'main_20261014' / 'primary_v2'))
  ap.add_argument('--fu13', default=str(AN / 'fu13_20261112'))
  ap.add_argument('--fu14', default=str(AN / 'fu14_20261113b'))
  ap.add_argument('--rcx', default=str(AN / 'rcx_20261115'))
  ap.add_argument('--targets', default=str(REPO / 'targets' / 'posebusters_subset.csv'))
  ap.add_argument('--out', required=True)
  ap.add_argument('--replicates', type=int, default=10000)
  ap.add_argument('--seed', type=int, default=2026)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  tt = pd.read_csv(args.targets, dtype=str)
  all_targets, pilot = sorted(tt.pdb_id), sorted(tt[tt.pilot == 'yes'].pdb_id)

  d = load_trf(args.samples)
  chk = fu13.check_exit(d) + fu13.check_machine(d) + check_machine_l4(d)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  if any(r['detail'] != 'pass' for r in chk):
    raise SystemExit('check 1 or 2 failed (checks.csv); nothing is compared')
  ref = load_reference(args)
  okall = f34.union(d, ref) if len(ref) else f34.sample_rows(d)
  comp = rcn.planned_completeness(okall, [('GTf', 'r1', s, all_targets) for s in SEEDS]
                                  + [('GTf', 'r2', s, pilot) for s in SEEDS])
  s4, det4 = check_settings(d)
  gf_sessions = [xvm.session_name(s) for s in ref[ref.condition == 'Gf'].session] if len(ref) else []
  s4b, stack = xvm.check_stack({'GTf': [xvm.session_name(s) for s in d.session]}, {'GTf': gf_sessions},
                               '4b stack of every session against Gf\'s')
  s5, vms = rcn.vm_check(d[d.repetition == 'r2'], d[d.repetition == 'r1'],
                         '5 every r2 VM differs from the r1 VMs of its target')
  ident, det5 = xvm.light_identity(okall, ('GTf', 'r1'), ('GTf', 'r2'), 'RC(GTf): r2 against r1 (light-fetch files)')
  ident['reading'] = rcn.identity_reading(ident)
  mem = fu14.memory(fu14.processes(d))
  chk += s4 + s4b + s5 + [{'check': '6 memory', 'condition': 'GTf',
                           'value': f'largest {mem.fraction_of_limit.max():.0%} of the device limit' if len(mem) and
                           mem.fraction_of_limit.notna().any() else 'not recorded',
                           'detail': 'pass' if len(mem) and (mem.failed == 0).all() else 'reported (see memory.csv)'}]
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  pd.DataFrame(det4 + det5).to_csv(out / 'checks_detail.csv', index=False)

  sp, sm, cons, counts = f34.build(okall, specs())
  con = contrasts.summarize(sp, sm, cons, args) if len(sp) else pd.DataFrame()
  agree = agree_table(sp, args)
  dft = pd.DataFrame([{'comparison': 'D_FT = HW(V6f,GTf) minus HW(V6,GT)', 'statistic': st,
                       **fu13.diff_two(sp[sp.contrast == 'HW(V6f,GTf)'], sp[sp.contrast == 'HW(V6,GT)'], st, args.seed,
                                       args.replicates)} for st in contrasts.FLIP_STATS])
  reg = registered_pairs(args)
  rcs = recompilation(sp, reg, args)
  succ = fu13.success_rates(okall, [(c, 'r1') for c in ('GTf', 'Gf', 'V6f', 'Af', 'Hf', 'GT')], args.seed,
                            args.replicates)
  mo = main_output_table(okall)
  proc = fu14.processes(okall[okall.repetition == 'r1'])
  cst = fu13.cost(proc, [('GTf', 'Gf'), ('GTf', 'GT')])
  cst = cst.merge(pd.concat([aut.compile_cost(proc, 'GTf', r) for r in ('Gf', 'GT')], ignore_index=True),
                  on=['new', 'reference', 'bucket'], how='left')
  stmt, du = statement(agree), du_statement(agree)
  outputs = {'completeness': comp, 'contrasts': con, 'agree': agree, 'd_ft': dft, 'recompilation': rcs,
             'identity': pd.DataFrame([ident]), 'success': succ, 'main_output': mo, 'cost': cst, 'memory': mem,
             'stack': stack, 'vm_names': vms, 'pairs_seed': sp, 'pairs_sample': sm, 'counts': counts}
  for name, df in outputs.items():
    df.to_csv(out / f'{name}.csv', index=False)
  (out / 'report.md').write_text(report(chk, comp, agree, dft, rcs, ident, succ, mo, cst, mem, stmt, du))
  print((out / 'report.md').read_text())
  return 0


def report(chk, comp, agree, dft, rcs, ident, succ, mo, cst, mem, stmt, du):
  pct, num = f34.pct, f34.num
  L = ['# Follow-up 24: the float32 trunk at the highest precision with Triton attention', '',
       'notes/analysis_plan.md section 10, row "Follow-up experiment 24" (label trf); reported whatever it shows.', '',
       '## Checks', '', '| check | condition | value | result |', '|---|---|---|---|']
  L += [f'| {r["check"]} | {r["condition"]} | {r["value"]} | {r["detail"]} |' for r in chk]
  inc = comp[comp.status != 'complete']
  L += ['', f'Completeness: {len(comp) - len(inc)} of {len(comp)} planned (repetition, seed) cells complete'
        + ('' if inc.empty else '; not complete: ' + ', '.join(
            f'{r.repetition} seed {r.seed} ({r.targets_with_5_samples}/{r.planned_targets}, {r.status})'
            for r in inc.itertuples())) + '.', '', '## Readings (item e)', '',
        f'- Rule 2: **{stmt}**.', f'- Rule 3, DU_f: {du}.', '',
        '## Agreement (rule 1)', '', '| pair | role | top-1 flip | 95% CI | n | reading |', '|---|---|---|---|---|---|']
  L += [f'| {r.pair} | {r.role} | {pct(r.flip_top1)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n} | {r.reading} |'
        for r in agree.itertuples()]
  L += ['', '## D_FT (descriptive)', '', '| comparison | statistic | estimate | 95% CI | targets |', '|---|---|---|---|---|']
  L += [f'| {r.comparison} | {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n_targets} |'
        for r in dft.itertuples()]
  L += ['', '## Recompilation (descriptive, pilot value)', '', f'Bit-identity: {ident["value"]}; {ident["reading"]}.', '',
        '| comparison | statistic | estimate | 95% CI | targets |', '|---|---|---|---|---|']
  L += [f'| {r.comparison} | {r.statistic} | {pct(r.estimate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n_targets} |'
        for r in rcs.itertuples()]
  L += ['', '## Success and main output (descriptive)', '', '| condition | top-1 success (per seed) | 95% CI | n |',
        '|---|---|---|---|']
  L += [f'| {r.condition} {r.repetition} | {pct(r.top1_success_rate)} | {pct(r.ci_low)} to {pct(r.ci_high)} | {r.n} |'
        for r in succ.itertuples()]
  L += ['', '| sides | targets | main output differs | its success differs |', '|---|---|---|---|']
  L += [f'| {r.sides} | {r.targets} | {r.main_output_differs} | {r.main_output_success_differs} |' for r in mo.itertuples()]
  L += ['', '## Cost and memory (descriptive, r1 processes)', '',
        '| new / reference | bucket | wall ratio | compile ratio | compiled memory ratio | n |', '|---|---|---|---|---|---|']
  L += [f'| {r.new} / {r.reference} | {r.bucket} | {num(r.wall_ratio)} | {num(r.compile_ratio)} | '
        f'{num(r.compiled_memory_ratio)} | {r.n_new}, {r.n_reference} |' for r in cst.itertuples()]
  L += ['', '| bucket | processes | largest compiled GiB | device limit GiB | failed |', '|---|---|---|---|---|']
  L += [f'| {r.bucket} | {r.processes} | {num(r.max_compiled_gib)} | {num(r.device_limit_gib)} | {r.failed} |'
        for r in mem.itertuples()]
  return '\n'.join(L) + '\n'


if __name__ == '__main__':
  sys.exit(main())
