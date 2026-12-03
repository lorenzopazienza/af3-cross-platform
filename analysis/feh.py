"""Follow-up 23, AlphaFold 3's featurisation on the host CPU family of the H100 arms (label feh;
notes/analysis_plan.md section 10, row "Follow-up experiment 23"): an extension of follow-up 5 (analysis/feat.py) to a
fifth host family, Intel Sapphire Rapids.

    analysis/.venv/bin/python analysis/feh.py --sessions scripts/analysis_runs/feh/sessions.txt \\
        --feat-sessions scripts/analysis_runs/feat/sessions.txt --out results/analysis/feh_<date>

Sessions: one featurise-only session of follow-up 23, named <stamp>_cpu_feh_spr (c3-standard-22, min CPU platform Intel
Sapphire Rapids), and the four sessions of follow-up 5 (<stamp>_cpu_feat_<family>), each with featurise/host.json and
featurise/<target>/features.jsonl from harness/featurise_only.py (feat.load reads the four).
Checks, before any comparison; the analysis stops if one of the first four fails:
  1 exactly one follow-up 23 session, and the four follow-up 5 sessions, one per family;
  2 the follow-up 23 session has every (target, seed) of the plan (90 targets, seeds 1 to 5) once, without error, and
    its host.json;
  3 the one-seed input of every (target, seed) is the one of the follow-up 5 hosts (run_input_sha256);
  4 the components.cif build_data read (ccd.json used_sha256) is the follow-up 5 one (f1bef735...);
  5 Python, numpy, rdkit, scipy and AlphaFold 3 (without its local build label) against follow-up 5: any difference
    listed, not a stop (the machine setup installs the newest CPython 3.12 patch release of the day: 3.12.16 or later
    against 3.12.15 is expected);
  6 the host as recorded (CPU model, family/model/stepping, AVX-512, vCPU count, machine type, CPU platform): reported,
    with Sapphire Rapids (family 6, model 143) expected; not a stop.
Comparison: for every (target, seed, entry) of the featurised batch, the SHA-256 on the Sapphire Rapids host against
the four follow-up 5 hosts; identical when it equals the hash of all four. The 59 arrays the model receives (model
input true) decide; the 5 host-side entries are compared and reported apart and never decide. Where an entry differs
and both sessions hold the arrays (featurise/<target>/arrays/seed-<S>.npz), the maximum absolute difference and the
number of differing elements against the first follow-up 5 host (milan) are added.
Decision rule (item e): if every model-input array is identical to follow-up 5's for every (target, seed):
"identical model inputs on the host CPU family of the H100 arms", so the host is excluded as a source of the hardware
differences for every arm; otherwise the differing (target, seed, array) are listed with their maximum absolute
difference. There is no follow-up 5b.
Outputs in --out: checks.csv, hosts.csv, counts.csv (per entry), differences.csv, decision.json, report.md.
"""
import argparse
import collections
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import feat  # noqa: E402

NEW = 'sapphirerapids'
SESSION = re.compile(r'^\d{8}T\d{6}Z_cpu_feh_spr(_\d\d)?$')
CCD_SHA256 = 'f1bef735f3d74171fb7e79af6b46fb1a3e753f6602f5b08ec90312013e33244b'
SPR = ('6', '143')                                  # cpu family, model of Sapphire Rapids
IDENTICAL = 'identical model inputs on the host CPU family of the H100 arms'
DIFFER = 'model inputs differ on the host CPU family of the H100 arms'
STOP_CHECKS = ('1 ', '2 ', '3 ', '4 ')


def load_new(root, sessions):
  """[(session, host dict, {(target, seed): [records]})] of the follow-up 23 sessions."""
  out = []
  for s in sessions:
    if not SESSION.match(s):
      raise SystemExit(f'{s}: not a follow-up 23 session (<stamp>_cpu_feh_spr)')
    d = pathlib.Path(root) / s / 'featurise'
    host = json.loads((d / 'host.json').read_text()) if (d / 'host.json').is_file() else {}
    recs = collections.defaultdict(list)
    for f in sorted(d.glob('*/features.jsonl')):
      for line in f.read_text().splitlines():
        r = json.loads(line)
        recs[(r['target'], r['seed'])].append(r)
    out.append((s, host, dict(recs)))
  return out


def used_ccd(root, session):
  p = pathlib.Path(root) / session / 'ccd.json'
  return json.loads(p.read_text()).get('used_sha256') if p.is_file() else None


def checks(new, old, expected_units, root):
  rows = []

  def add(check, value, ok, detail='', stop=True):
    rows.append({'check': check, 'value': value,
                 'detail': 'pass' if ok else (('FAIL' if stop else 'reported') + (f': {detail}' if detail else ''))})
  have = {f: len(v) for f, v in old.items()}
  ok1 = len(new) == 1 and all(have.get(f) == 1 for f in feat.FAMILIES)
  add('1 one follow-up 23 session and the four follow-up 5 sessions',
      f'feh {len(new)}; ' + ', '.join(f'{f} {have.get(f, 0)}' for f in feat.FAMILIES), ok1)
  if not ok1:
    return rows
  s, host, recs = new[0]
  dup = sorted(k for k, v in recs.items() if len(v) != 1)
  err = sorted(k for k, v in recs.items() if any(r.get('error') for r in v))
  missing = sorted(set(expected_units) - set(recs))
  extra = sorted(set(recs) - set(expected_units))
  add('2 every (target, seed) once, without error, with host.json', f'{len(recs)}/{len(expected_units)}',
      not (dup or err or missing or extra) and bool(host),
      '; '.join(x for x in ('no host.json' if not host else '', f'missing {missing[:3]}' if missing else '',
                             f'extra {extra[:3]}' if extra else '', f'twice {dup[:3]}' if dup else '',
                             f'errors {err[:3]}' if err else '') if x))
  one = {f: old[f][0] for f in feat.FAMILIES}
  units = sorted(set(recs) & set.intersection(*(set(r) for _, _, r in one.values())))
  bad_in = [k for k in units if len({recs[k][0].get('run_input_sha256')}
                                    | {one[f][2][k][0].get('run_input_sha256') for f in feat.FAMILIES}) != 1]
  add('3 the one-seed input of follow-up 5 (run_input_sha256)', f'{len(units) - len(bad_in)}/{len(units)}',
      not bad_in and bool(units), f'{bad_in[:3]}')
  ccd_new = used_ccd(root, s)
  ccd_old = {f: used_ccd(root, one[f][0]) for f in feat.FAMILIES}
  add('4 the components.cif of follow-up 5 (ccd.json used_sha256)',
      f'feh {str(ccd_new)[:12]}; follow-up 5 ' + ', '.join(sorted({str(v)[:12] for v in ccd_old.values()})),
      ccd_new == CCD_SHA256 and set(ccd_old.values()) == {CCD_SHA256})
  for label, get in [('Python', lambda h: h.get('python')),
                     *[(p, (lambda p: lambda h: (h.get('packages') or {}).get(p))(p)) for p in feat.SAME_PACKAGES],
                     ('AlphaFold3 (without the local build label)',
                      lambda h: feat.base_version((h.get('packages') or {}).get('alphafold3')))]:
    v_new = get(host)
    v_old = sorted({str(get(one[f][1])) for f in feat.FAMILIES})
    add(f'5 against follow-up 5: {label}', f'feh {v_new}; follow-up 5 {" | ".join(v_old)}',
        [str(v_new)] == v_old, 'differs (listed, not a stop)', stop=False)
  ci = host.get('cpuinfo') or {}
  fms = (str(ci.get('cpu family', '')), str(ci.get('model', '')))
  add('6 the host is Sapphire Rapids (cpu family 6, model 143)',
      f'{host.get("cpu")} ({"/".join(str(ci.get(k, "")) for k in ("cpu family", "model", "stepping"))}), AVX-512 '
      f'{ci.get("avx512f")}, {host.get("cpu_count")} vCPU, {host.get("gce_machine_type")}', fms == SPR,
      'another model (listed, not a stop)', stop=False)
  return rows


def stopped(chk):
  return any(r['check'].startswith(STOP_CHECKS) and r['detail'] != 'pass' for r in chk)


def host_table(new, old, root):
  t = feat.host_table(old, root)
  s, h, _ = new[0]
  ci = h.get('cpuinfo') or {}
  row = {'family': NEW, 'arms': 'H, H r2, Hf, Hd, HT, HT r2, Hfd', 'session': s, 'machine_type': h.get('gce_machine_type'),
         'zone': h.get('gce_zone'), 'cpu_platform': h.get('gce_min_cpu_platform'), 'cpu': h.get('cpu'),
         'cpu_family_model_stepping': '/'.join(str(ci.get(k, '')) for k in ('cpu family', 'model', 'stepping')),
         'avx512f': ci.get('avx512f'), 'vcpus': h.get('cpu_count'), 'os': (h.get('os_release') or {}).get('PRETTY_NAME'),
         'kernel': h.get('kernel'), 'glibc': h.get('glibc'), 'python': h.get('python'),
         **{p: (h.get('packages') or {}).get(p) for p in ('numpy', 'rdkit', 'alphafold3')},
         'components_cif_sha256': used_ccd(root, s)}
  return pd.concat([t, pd.DataFrame([row])], ignore_index=True)


def compare(root, new, old):
  """Every (target, seed, entry) of the new host against the four follow-up 5 hosts."""
  s_new, _, recs = new[0]
  one = {f: old[f][0] for f in feat.FAMILIES}
  units = sorted(set(recs) & set.intersection(*(set(r) for _, _, r in one.values())))
  counts = collections.defaultdict(lambda: {'identical': 0, 'different': 0, 'followup5_hosts_disagree': 0,
                                            'model_input': None})
  diffs = []
  for t, seed in units:
    new_f = {a['name']: a for a in recs[(t, seed)][0]['arrays']}
    old_f = {f: {a['name']: a for a in one[f][2][(t, seed)][0]['arrays']} for f in feat.FAMILIES}
    names = sorted(set(new_f) | set().union(*(set(v) for v in old_f.values())))
    arrays = {}
    for name in names:
      rec = new_f.get(name)
      olds = {f: old_f[f].get(name) for f in feat.FAMILIES}
      c = counts[name]
      c['model_input'] = next((r['model_input'] for r in [rec, *olds.values()] if r), None)
      old_h = {(r['sha256'] if r else None) for r in olds.values()}
      if len(old_h) != 1 or None in old_h:
        c['followup5_hosts_disagree'] += 1
      if rec is not None and len(old_h) == 1 and rec['sha256'] in old_h:
        c['identical'] += 1
        continue
      c['different'] += 1
      row = {'target': t, 'seed': seed, 'feature': name, 'model_input': c['model_input'],
             'shape_new': rec['shape'] if rec else 'missing', 'shape_followup5': (olds['milan'] or {}).get('shape'),
             'max_abs_difference': None, 'differing_elements': None, 'arrays_compared': False}
      if c['model_input']:
        if not arrays:
          arrays = {'new': feat.arrays_of(root, s_new, t, seed), 'ref': feat.arrays_of(root, one['milan'][0], t, seed)}
        a, b = arrays['new'], arrays['ref']
        if a is not None and b is not None and name in a and name in b:
          x, y = np.asarray(a[name]), np.asarray(b[name])
          if x.shape != y.shape:
            row.update(max_abs_difference=float('inf'), differing_elements=int(max(x.size, y.size)), arrays_compared=True)
          else:
            dd = np.abs(x.astype(np.float64) - y.astype(np.float64))
            row.update(max_abs_difference=float(np.nanmax(dd)) if dd.size else 0.0,
                       differing_elements=int((x != y).sum()), arrays_compared=True)
      diffs.append(row)
  c = pd.DataFrame([{'feature': k, **v} for k, v in sorted(counts.items())])
  d = pd.DataFrame(diffs, columns=['target', 'seed', 'feature', 'model_input', 'shape_new', 'shape_followup5',
                                   'max_abs_difference', 'differing_elements', 'arrays_compared'])
  return len(units), c, d


def decide(counts, diffs, n_units):
  def part(model_input):
    c = counts[counts.model_input.fillna(False).astype(bool) == model_input] if len(counts) else counts
    d = diffs[diffs.model_input.fillna(False).astype(bool) == model_input] if len(diffs) else diffs
    return {'compared': int(c.identical.sum() + c.different.sum()) if len(c) else 0,
            'identical': int(c.identical.sum()) if len(c) else 0, 'different': int(c.different.sum()) if len(c) else 0,
            'units_with_a_difference': int(d[['target', 'seed']].drop_duplicates().shape[0]) if len(d) else 0}
  model, host_side = part(True), part(False)
  same = model['compared'] > 0 and model['different'] == 0
  return {'reading': IDENTICAL if same else DIFFER, 'units': n_units, 'model_inputs': model, 'host_side': host_side,
          'statement': ('the host is excluded as a source of the hardware differences for every arm, the H100 arms '
                        'included' if same else 'the differing (target, seed, array) are listed; there is no '
                        'follow-up 5b')}


def report(out, chk, hosts, counts, diffs, dec):
  L = ['# Follow-up 23: featurisation on the host CPU family of the H100 arms', '',
       'notes/analysis_plan.md section 10, row "Follow-up experiment 23" (label feh); reported whatever it shows. '
       'Code: analysis/feh.py.', '', '## Checks', '', '| check | value | detail |', '|---|---|---|']
  L += [f'| {r["check"]} | {r["value"]} | {r["detail"]} |' for r in chk]
  if dec is None:
    L += ['', 'A check that stops the analysis failed: nothing was compared.']
    (out / 'report.md').write_text('\n'.join(L) + '\n')
    return
  L += ['', '## Hosts', '', '| family | arms | machine type | CPU | AVX-512 | vCPUs | kernel | Python |',
        '|---|---|---|---|---|---|---|---|']
  L += [f'| {r.family} | {r.arms} | {r.machine_type} | {r.cpu} ({r.cpu_family_model_stepping}) | {r.avx512f} | '
        f'{r.vcpus} | {r.kernel} | {r.python} |' for r in hosts.itertuples()]
  m, h = dec['model_inputs'], dec['host_side']
  L += ['', f'## Reading: {dec["reading"]}', '', dec['statement'] + '.', '',
        f'{dec["units"]} (target, seed). Model inputs (the rule): {m["compared"]} (target, seed, array) compared, '
        f'{m["identical"]} identical to follow-up 5, {m["different"]} different, in {m["units_with_a_difference"]} '
        f'(target, seed). Host-side entries (reported apart, never deciding): {h["compared"]} compared, '
        f'{h["identical"]} identical, {h["different"]} different.', '',
        '## Per entry', '', '| entry | model input | identical | different | follow-up 5 hosts disagree |',
        '|---|---|---|---|---|']
  L += [f'| {r.feature} | {r.model_input} | {r.identical} | {r.different} | {r.followup5_hosts_disagree} |'
        for r in counts.itertuples()]
  if len(diffs):
    L += ['', '## Differing entries', '', '| target | seed | entry | model input | max abs difference | differing elements |',
          '|---|---|---|---|---|---|']
    L += [f'| {r.target} | {r.seed} | {r.feature} | {r.model_input} | '
          f'{"-" if not r.arrays_compared else f"{r.max_abs_difference:.3g}"} | '
          f'{"-" if not r.arrays_compared else r.differing_elements} |' for r in diffs.itertuples()]
  (out / 'report.md').write_text('\n'.join(L) + '\n')


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--sessions', required=True, help='file with the follow-up 23 session folder name')
  ap.add_argument('--feat-sessions', default=str(REPO / 'scripts' / 'analysis_runs' / 'feat' / 'sessions.txt'))
  ap.add_argument('--root', default=str(REPO / 'results' / 'af3'))
  ap.add_argument('--manifest', default='inputs/feat/manifest.csv')
  ap.add_argument('--seeds', default='1,2,3,4,5')
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  root = pathlib.Path(args.root)
  new = load_new(root, feat.read_sessions(args.sessions))
  old = feat.load(root, feat.read_sessions(args.feat_sessions))
  units = feat.expected_units([int(s) for s in args.seeds.split(',')], args.manifest)
  chk = checks(new, old, units, root)
  pd.DataFrame(chk).to_csv(out / 'checks.csv', index=False)
  if stopped(chk):
    report(out, chk, None, None, None, None)
    raise SystemExit('a check that stops the analysis failed (checks.csv); nothing is compared')
  hosts = host_table(new, old, root)
  hosts.to_csv(out / 'hosts.csv', index=False)
  n, counts, diffs = compare(root, new, old)
  dec = decide(counts, diffs, n)
  counts.to_csv(out / 'counts.csv', index=False)
  diffs.to_csv(out / 'differences.csv', index=False)
  (out / 'decision.json').write_text(json.dumps(dec, indent=2) + '\n')
  report(out, chk, hosts, counts, diffs, dec)
  print((out / 'report.md').read_text())
  return 0


if __name__ == '__main__':
  sys.exit(main())
