"""Follow-up 31 (label cch; notes/analysis_plan.md section 10, the specification row "Follow-up experiment 31"): the
compilation cache without the environment variable (part A) and shared between VMs (part B), read from the run
records in the registered order of check 2 of section 6 (row of 2026-10-11): 2a, 2b, then bit-identity.

    analysis/.venv/bin/python analysis/cch.py --sessions scripts/analysis_runs/cch/sessions.txt \\
        --out results/analysis/cch_<DATE>

Sessions: the ones listed in --sessions (the complete session of each part, from the section 10 launch rows), exactly
one per arm: <stamp>_l4_cch_<arm>_01 with arm ga, gda (part A), gb1, gdb1 (part B, writing VM) and gb2, gdb2 (part B,
reading VM). The smoke parts (cch_gs1, cch_gs2) are never listed. Every record is read from results/af3/<session>/
(run.json, session.json, cache_share.json, launch_record.txt, device_check.txt, setup.json, pip_freeze.txt);
analysis/collect.py is not used, because the reading sessions hold warm runs whose source run is in another session.
Source of each warm process: its own session's r1 process of the same target (Ga, Gda, Gb1, Gdb1), or the r1 process
of the same target in the writing session of its pair (Gb2 from Gb1, Gdb2 from Gdb1).

Checks (item c of the row), before any result; the analysis stops after writing checks.csv and report.md if check 0,
1 or 2 fails, and then writes no targets.csv:
  0 sessions and arms: one listed session per arm, label cch;
  1 every process exits 0, or its failure is recorded (failure and failure_detail of run.json); failures are listed;
  2 one machine type, g2-standard-8 (session.json host.gce_machine_type of every harness run);
  3 completeness, reported: the 10 pilot targets, seed 1, r1 and w (Ga, Gda, Gb1, Gdb1) or w (Gb2, Gdb2);
  4 settings, reported: the configuration entry of every process is its arm's (l4_xla or l4_xla_det), the device an
    NVIDIA L4; session.json's xla_env holds JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none in every harness run of part
    B and in none of part A; the driver, kernel, Python version, packages, pip freeze, configuration entry and image
    family of every session against those of the G and Gd sessions of the main study, any difference listed;
  5 VM names, reported: every reading VM differs from the writing VM of its pair, and every VM differs from the
    main-study VMs that ran the same targets on the same configuration;
  6 the shared cache, reported: the writing session's cache_share.json says the rsync exited 0 with no note, the
    reading session's too, and per target the reading warm process found in its cache folder
    (run.json compile_cache.before) the same number of files and bytes as the writing fresh process saved
    (compile_cache.after of the process whose compile_cache.saved_to holds the copy) and as the writing job uploaded
    (cache_share.json targets).
Results (item d), per arm, in order: 2a, every fresh process started from an empty cache (started_empty) and wrote
the model (model_entries_written); 2b, every warm process loaded jit_apply_fn (compile.model_cache_hit) with a key its
source fresh process wrote (compile.model_cache_key in the source's model_entries_written). Then bit-identity of each
warm output against its source run, on every output file with the mmCIF timestamp line masked
(contrasts.outputs_identical), read only where 2b passes; where 2b fails, the comparison is written in a descriptive
column outside the registered order, with the cache entries the warm process wrote. Beside each warm process: its
model compile seconds and wall seconds, and its source's. Readings (item e) are written as fixed by the row; no flip
rate, no bootstrap.
Outputs in --out (a new folder; an existing targets.csv stops the run): checks.csv, processes.csv, targets.csv,
summary.csv, stack.csv, report.md and inputs.tsv (path and SHA-256 of every file read but the AlphaFold3 outputs).
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'analysis'))
import contrasts  # noqa: E402
import xvm  # noqa: E402

LABEL = 'cch'
AF3 = REPO / 'results' / 'af3'
MAIN_SESSIONS = REPO / 'results' / 'analysis' / 'main_20261014' / 'sessions_main.txt'
# arm: (part of the row, configuration, role, source arm of its warm processes)
ARMS = {'Ga': ('A', 'l4_xla', 'both', 'Ga'), 'Gda': ('A', 'l4_xla_det', 'both', 'Gda'),
        'Gb1': ('B', 'l4_xla', 'both', 'Gb1'), 'Gb2': ('B', 'l4_xla', 'warm', 'Gb1'),
        'Gdb1': ('B', 'l4_xla_det', 'both', 'Gdb1'), 'Gdb2': ('B', 'l4_xla_det', 'warm', 'Gdb1')}
PAIRS = {'Gb2': 'Gb1', 'Gdb2': 'Gdb1'}
SESSION = re.compile(r'^\d{8}T\d{6}Z_l4_cch_(ga|gda|gb1|gb2|gdb1|gdb2)_01$')
MAIN = {'l4_xla': re.compile(r'_l4_main_g_\d+$'), 'l4_xla_det': re.compile(r'_l4_main_gd_\d+$')}
VAR = 'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES'
MACHINE = 'g2-standard-8'
DEVICE = 'NVIDIA L4'
SEED = 1


def arm_of(session):
  m = SESSION.match(session)
  return {'ga': 'Ga', 'gda': 'Gda', 'gb1': 'Gb1', 'gb2': 'Gb2', 'gdb1': 'Gdb1', 'gdb2': 'Gdb2'}[m.group(1)] if m else None


def read_sessions(path):
  return [l.split('#')[0].strip() for l in pathlib.Path(path).read_text().splitlines() if l.split('#')[0].strip()]


def pilot_targets(manifest=REPO / 'inputs' / 'manifest.csv'):
  m = pd.read_csv(manifest)
  return sorted(m[m.pilot.astype(str).str.strip().str.lower().isin(['1', 'true', 'yes'])].pdb_id)


def sha256(path):
  return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def output_dir(run_dir, target):
  """The AlphaFold3 output folder of one target: the one folder inside <run>/<target>/af3_output/."""
  base = pathlib.Path(run_dir) / target / 'af3_output'
  subs = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
  return subs[0] if len(subs) == 1 else base / target


def processes(sessions, af3=AF3):
  """One row per process of the listed sessions, from its run.json and its harness run's session.json."""
  rows = []
  for s in sessions:
    arm = arm_of(s)
    for run in sorted(p for p in (pathlib.Path(af3) / s).iterdir() if p.is_dir() and (p / 'session.json').is_file()):
      sj = json.loads((run / 'session.json').read_text())
      rep = 'w' if run.name.endswith('_warm') else (m.group(1) if (m := re.search(r'_rep(\d+)_', run.name)) else '?')
      rep = rep if rep == 'w' else f'r{rep}'
      seed = int(m.group(1)) if (m := re.search(r'_seed(\d+)', run.name)) else None
      for rj in sorted(run.glob('*/run.json')):
        r = json.loads(rj.read_text())
        cc, cp = r.get('compile_cache') or {}, r.get('compile') or {}
        rows.append({
            'session': s, 'arm': arm, 'part': ARMS[arm][0] if arm else None, 'run': run.name, 'repetition': rep,
            'seed': seed, 'target': r['pdb_id'], 'bucket': r.get('bucket'), 'config': r.get('config'),
            'session_config': sj.get('config_name'), 'label': sj.get('label'), 'device_kind': r.get('device_kind'),
            'machine_type': (sj.get('host') or {}).get('gce_machine_type'),
            'xla_env_var': (sj.get('xla_env') or {}).get(VAR), 'exit_code': r.get('exit_code'),
            'failure': r.get('failure'), 'failure_detail': r.get('failure_detail'),
            'wall_seconds': r.get('wall_seconds'), 'model_compile_seconds': cp.get('model_seconds'),
            'model_cache_hit': cp.get('model_cache_hit'), 'model_cache_key': cp.get('model_cache_key'),
            'cache_mode': cc.get('mode'), 'cache_dir': cc.get('dir'), 'started_empty': cc.get('started_empty'),
            'cache_files_before': (cc.get('before') or {}).get('files'),
            'cache_bytes_before': (cc.get('before') or {}).get('bytes'),
            'cache_files_after': (cc.get('after') or {}).get('files'),
            'cache_bytes_after': (cc.get('after') or {}).get('bytes'),
            'model_entries_before': ';'.join(cc.get('model_entries_before') or []),
            'model_entries_written': ';'.join(cc.get('model_entries_written') or []),
            'saved_to': cc.get('saved_to'), 'run_dir': str(run), 'output': str(output_dir(run, r['pdb_id']))})
  return pd.DataFrame(rows)


def row(check, cond, value, bad, reported=False):
  return {'check': check, 'condition': cond, 'value': value,
          'detail': 'pass' if not bad else ('reported: ' if reported else 'FAIL: ') + '; '.join(bad)[:600]}


def session_check(sessions, d):
  bad, per = [], {}
  for s in sessions:
    a = arm_of(s)
    if a is None:
      bad.append(f'{s}: not a cch session name')
    per.setdefault(a, []).append(s)
  for a in ARMS:
    if len(per.get(a, [])) != 1:
      bad.append(f'arm {a}: {len(per.get(a, []))} listed sessions, one required')
  if len(d) and set(d.label.dropna()) != {LABEL}:
    bad.append(f'labels {sorted(set(d.label.dropna()))}, not {LABEL}')
  return row('0 sessions and arms', ', '.join(ARMS), f'{len(sessions)} sessions', bad)


def exit_check(d):
  failed = d[d.exit_code != 0]
  unrecorded = failed[failed.failure.isna()]
  bad = [f'{r.arm} {r.target} {r.repetition}: exit {r.exit_code}, no failure recorded' for r in unrecorded.itertuples()]
  out = [row('1 every process exits 0 or its failure is recorded', 'all', f'{(d.exit_code == 0).sum()}/{len(d)} exit 0',
             bad)]
  if len(failed) and not bad:
    out[0]['detail'] = 'pass; failures recorded: ' + '; '.join(
        f'{r.arm} {r.target} {r.repetition}: {r.failure} ({r.failure_detail})' for r in failed.itertuples())[:600]
  return out


def machine_check(d):
  types = sorted(set(d.machine_type.fillna('unknown').astype(str)))
  return row('2 one machine type', 'all', ', '.join(types), [] if types == [MACHINE] else [f'machine types {types}'])


def completeness(d, targets):
  rows = []
  for a, (_, _, role, _) in ARMS.items():
    g = d[d.arm == a]
    bad = []
    for rep in (('r1', 'w') if role == 'both' else ('w',)):
      h = g[g.repetition == rep]
      if sorted(h.target) != targets or set(h.seed) != {SEED}:
        bad.append(f'{rep}: {len(h)} processes, missing {sorted(set(targets) - set(h.target))}, seeds '
                   f'{sorted(set(h.seed))}')
    other = sorted(set(g.repetition) - ({'r1', 'w'} if role == 'both' else {'w'}))
    if other:
      bad.append(f'other runs {other}')
    rows.append(row('3 completeness: 10 pilot targets, seed 1', a, f'{len(g)} processes', bad, reported=True))
  return rows


def setting_checks(d):
  rows = []
  for a, (part, config, _, _) in ARMS.items():
    g = d[d.arm == a]
    bad = []
    if set(g.config) != {config} or set(g.session_config) != {config}:
      bad.append(f'configuration {sorted(set(g.config) | set(g.session_config))}, not {config}')
    if set(g.device_kind) != {DEVICE}:
      bad.append(f'device {sorted(set(g.device_kind.astype(str)))}')
    var = set(g.xla_env_var.fillna('unset').astype(str))
    want = {'none'} if part == 'B' else {'unset'}
    if not var or not var <= want:
      bad.append(f'xla_env {VAR}: {sorted(var)} (part {part} wants {"none" if part == "B" else "unset"})')
    rows.append(row('4 configuration, device and the environment variable', a, f'{len(g)} processes', bad,
                    reported=True))
  return rows


def stack(session, af3=AF3):
  """Driver, kernel, Python, packages, pip freeze, configuration entry and image family of one session (the
  fields of xvm.stack_of, from any harness run's session.json, so that a session of warm runs only has them too)."""
  d = pathlib.Path(af3) / session
  out = {'driver': None, 'kernel': None, 'python': None, 'packages': None, 'pip_freeze_sha256': None, 'config': None}
  dc = d / 'device_check.txt'
  if dc.is_file():
    m = re.search(r'Driver Version: (\S+)', dc.read_text(errors='replace'))
    out['driver'] = m.group(1) if m else None
  sj = next(iter(sorted(d.glob('*/session.json'))), None)
  if sj is not None:
    j = json.loads(sj.read_text())
    out['kernel'] = (j.get('host') or {}).get('platform')
    out['python'] = (j.get('probe') or {}).get('python')
    out['config'] = json.dumps(j.get('config'), sort_keys=True) if j.get('config') is not None else None
  st = d / 'setup.json'
  if st.is_file():
    pk = dict(json.loads(st.read_text()).get('packages') or {})
    if pk.get('alphafold3'):
      pk['alphafold3'] = re.sub(r'\.d\d{8}$', '', pk['alphafold3'])
    out['packages'] = json.dumps(pk, sort_keys=True)
  pf = d / 'pip_freeze.txt'
  if pf.is_file():
    out['pip_freeze_sha256'] = hashlib.sha256(pf.read_bytes()).hexdigest()
  out['image'] = xvm.image_of(session, af3)
  return out


def main_sessions(config, path=MAIN_SESSIONS):
  p = pathlib.Path(path)
  return [s for s in p.read_text().split() if MAIN[config].search(s)] if p.is_file() else []


def stack_check(sessions, af3=AF3, main_path=MAIN_SESSIONS):
  rows, table = [], []
  for a, (_, config, _, _) in ARMS.items():
    refs = [stack(s, af3) for s in main_sessions(config, main_path)]
    diffs = {}
    for s in [x for x in sessions if arm_of(x) == a]:
      for k, v in stack(s, af3).items():
        ref = sorted({str(x[k]) for x in refs})
        same = str(v) in ref
        table.append({'arm': a, 'session': s, 'field': k, 'new': v, 'reference': ' | '.join(ref), 'same': same})
        if not same:
          diffs.setdefault(k, set()).add(f'{str(v)[:80]} (main study {" | ".join(r[:80] for r in ref)})')
    bad = [f'{k}: {", ".join(sorted(v))}' for k, v in sorted(diffs.items())]
    if not refs:
      bad.insert(0, 'no main-study session found')
    rows.append(row('4 stack against the main study', a, f'{len(refs)} main-study sessions', bad, reported=True))
  return rows, pd.DataFrame(table)


def vm_check(d, sessions, af3=AF3, main_path=MAIN_SESSIONS):
  rows = []
  vm = {s: xvm.vm_name_of(s, af3) for s in sessions}
  by_arm = {arm_of(s): s for s in sessions}
  for r_arm, w_arm in PAIRS.items():
    a, b = vm.get(by_arm.get(r_arm)), vm.get(by_arm.get(w_arm))
    bad = [] if a and b and a != b else [f'reading VM {a}, writing VM {b}']
    rows.append(row('5 the reading VM differs from the writing VM', r_arm, f'{a} / {b}', bad, reported=True))
  for a, (_, config, _, _) in ARMS.items():
    ref = {}
    for s in main_sessions(config, main_path):
      for t in {p.parent.name for p in (pathlib.Path(af3) / s).glob('*/*/run.json')}:
        ref.setdefault(t, set()).add(xvm.vm_name_of(s, af3))
    s = by_arm.get(a)
    clash = sorted(t for t in set(d[d.arm == a].target) if vm.get(s) in ref.get(t, set()))
    bad = ([f'VM name unknown for {s}'] if s and vm.get(s) is None else []) + [f'{t}: same VM as the main study'
                                                                              for t in clash]
    rows.append(row('5 every VM differs from the main-study VMs of its targets', a, str(vm.get(s)), bad,
                    reported=True))
  return rows


def share_check(d, sessions, af3=AF3):
  rows = []
  by_arm = {arm_of(s): s for s in sessions}
  for r_arm, w_arm in PAIRS.items():
    bad = []
    rec = {}
    for a in (w_arm, r_arm):
      f = pathlib.Path(af3) / str(by_arm.get(a)) / 'cache_share.json'
      rec[a] = json.loads(f.read_text()) if f.is_file() else None
      if rec[a] is None:
        bad.append(f'{a}: no cache_share.json')
      elif rec[a].get('rsync_exit_code') != 0 or rec[a].get('note'):
        bad.append(f'{a}: rsync exit {rec[a].get("rsync_exit_code")}, {rec[a].get("note")}')
      elif rec[a].get('mode') != ('write' if a == w_arm else 'read'):
        bad.append(f'{a}: mode {rec[a].get("mode")}')
    fresh = d[(d.arm == w_arm) & (d.repetition == 'r1')].set_index('target')
    warm = d[(d.arm == r_arm) & (d.repetition == 'w')].set_index('target')
    n_ok = 0
    for t in sorted(set(fresh.index) | set(warm.index)):
      got = (warm.cache_files_before.get(t), warm.cache_bytes_before.get(t))
      saved = (fresh.cache_files_after.get(t), fresh.cache_bytes_after.get(t)) if fresh.saved_to.get(t) else (None, None)
      up = ((rec.get(w_arm) or {}).get('targets') or {}).get(t) or {}
      uploaded = (up.get('files'), up.get('bytes'))
      down = ((rec.get(r_arm) or {}).get('targets') or {}).get(t) or {}
      if got == saved == uploaded == (down.get('files'), down.get('bytes')) and None not in got:
        n_ok += 1
      else:
        bad.append(f'{t}: read {got}, saved {saved}, uploaded {uploaded}, downloaded '
                   f'{(down.get("files"), down.get("bytes"))} (files, bytes)')
    rows.append(row('6 the shared cache arrived whole', r_arm, f'{n_ok}/{len(set(fresh.index) | set(warm.index))} '
                    'targets', bad, reported=True))
  return rows


def target_table(d):
  """Per arm and target: 2a of the source, 2b of the warm process, bit-identity, compile and wall seconds."""
  out = []
  for a, (part, config, role, src_arm) in ARMS.items():
    warm = d[(d.arm == a) & (d.repetition == 'w')]
    fresh = d[(d.arm == src_arm) & (d.repetition == 'r1')].set_index('target')
    for w in warm.itertuples():
      t = w.target
      src = fresh.loc[t] if t in fresh.index else None
      written = set(str(src.model_entries_written).split(';')) - {'', 'nan'} if src is not None else set()
      ok2a = bool(src is not None and src.exit_code == 0 and src.started_empty == True and written)  # noqa: E712
      ok2b = bool(w.exit_code == 0 and w.model_cache_hit == True and w.model_cache_key in written)  # noqa: E712
      ident = (contrasts.outputs_identical(src.output, w.output, SEED) if src is not None
               else {'status': 'missing', 'differ': [], 'missing': ['no source run']})
      out.append({'arm': a, 'part': part, 'config': config, 'target': t, 'source_arm': src_arm,
                  'source_session': src.session if src is not None else None, 'warm_session': w.session,
                  '2a': ok2a, '2b': ok2b,
                  'bit_identical': (ident['status'] == 'identical') if ok2b else None,
                  'identity_detail': ', '.join(ident['differ'] or ident['missing'])[:300] if ok2b else None,
                  'descriptive_identical_without_2b': None if ok2b else ident['status'] == 'identical',
                  'descriptive_detail_without_2b': None if ok2b else ', '.join(ident['differ'] or ident['missing'])[:300],
                  'warm_entries_written': w.model_entries_written or '',
                  'warm_model_cache_hit': w.model_cache_hit, 'warm_model_cache_key': w.model_cache_key,
                  'warm_model_compile_s': w.model_compile_seconds, 'source_model_compile_s':
                      src.model_compile_seconds if src is not None else None,
                  'warm_wall_s': w.wall_seconds, 'source_wall_s': src.wall_seconds if src is not None else None})
  return pd.DataFrame(out)


def summary(t):
  rows = []
  for a, (part, _, _, src) in ARMS.items():
    g = t[t.arm == a]
    rows.append({'arm': a, 'part': part, 'source_arm': src, 'targets': len(g), 'pass_2a': int(g['2a'].sum()),
                 'pass_2b': int(g['2b'].sum()), 'bit_identical_where_2b': int((g.bit_identical == True).sum()),  # noqa: E712
                 'identical_without_2b_descriptive': int((g.descriptive_identical_without_2b == True).sum()),  # noqa: E712
                 'median_warm_compile_s': g.warm_model_compile_s.median(),
                 'median_source_compile_s': g.source_model_compile_s.median(),
                 'median_warm_wall_s': g.warm_wall_s.median(), 'median_source_wall_s': g.source_wall_s.median()})
  return pd.DataFrame(rows)


def readings(s):
  """Item e of the row: the sentences, as fixed before any run."""
  out = []
  for r in s.itertuples():
    n = r.targets
    if r.arm in ('Ga', 'Gda'):
      if n and r.pass_2b == n:
        out.append(f'{r.arm}: the option alone loads the executable ({r.pass_2b}/{n} targets pass 2b); '
                   f'bit-identical where 2b passes: {r.bit_identical_where_2b}/{r.pass_2b}.')
      elif n and r.pass_2b == 0:
        out.append(f'{r.arm}: the option alone does not load the executable the fresh run saved (0/{n} targets pass '
                   f'2b). Descriptive, outside the registered order: {r.identical_without_2b_descriptive}/{n} warm '
                   'outputs identical to their source all the same'
                   + (' (on Gd a recompilation is bit-identical, so an identical output there is not evidence of a '
                      'cache hit).' if r.arm == 'Gda' else '.'))
      else:
        out.append(f'{r.arm}: {r.pass_2b}/{n} targets pass 2b; neither sentence of item e(1) is written.')
    elif r.arm in PAIRS:
      if n and r.pass_2b == n:
        out.append(f'{r.arm}: a cache shared between VMs loads ({r.pass_2b}/{n} targets pass 2b on the reading VM); '
                   f'the reading VM\'s warm rerun is bit-identical to the writing VM\'s r1 for '
                   f'{r.bit_identical_where_2b}/{n} targets.')
      else:
        out.append(f'{r.arm}: the shared cache did not load ({r.pass_2b}/{n} targets pass 2b on the reading VM); '
                   'bit-identity is not read.')
    else:
      out.append(f'{r.arm} (the registered design on the writing VM): {r.pass_2a}/{n} pass 2a, {r.pass_2b}/{n} pass '
                 f'2b, {r.bit_identical_where_2b}/{r.pass_2b} bit-identical where 2b passes.')
  return out


def fmt(x):
  return '-' if x is None or (isinstance(x, float) and pd.isna(x)) else f'{x:.4g}' if isinstance(x, float) else str(x)


def report(out, rows, s, sessions):
  L = ['# Follow-up 31: the compilation cache without the environment variable and shared between VMs (cch)', '',
       'notes/analysis_plan.md section 10, specification row "Follow-up experiment 31"; a follow-up, outside the '
       'pre-registered study. Code: analysis/cch.py (contrasts.outputs_identical, unchanged). Sessions: '
       + ', '.join(sessions) + '.', '', '## Checks (before any result)', '', '| check | arm | value | detail |',
       '|---|---|---|---|']
  L += [f'| {r["check"]} | {r["condition"]} | {r["value"]} | {r["detail"]} |' for r in rows]
  if s is None:
    L += ['', 'Check 0, 1 or 2 failed: no result is read. Section 10 reports follow-up 31 as not completed.']
    (out / 'report.md').write_text('\n'.join(L) + '\n')
    return
  L += ['', '## Check 2 of section 6, per arm (2a, 2b, then bit-identity; descriptive column outside the order)', '',
        '| arm | part | source | targets | 2a | 2b | bit-identical where 2b | identical without 2b (descriptive) | '
        'median warm compile s | median source compile s | median warm wall s | median source wall s |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|']
  L += [f'| {r.arm} | {r.part} | {r.source_arm} | {r.targets} | {r.pass_2a} | {r.pass_2b} | '
        f'{r.bit_identical_where_2b} | {r.identical_without_2b_descriptive} | {fmt(r.median_warm_compile_s)} | '
        f'{fmt(r.median_source_compile_s)} | {fmt(r.median_warm_wall_s)} | {fmt(r.median_source_wall_s)} |'
        for r in s.itertuples()]
  L += ['', '## Readings (item e of the row)', ''] + [f'- {x}' for x in readings(s)]
  L += ['', 'Part A and part B are read apart. The registered warm-rerun result of the main study and of the later '
        'arms stands whatever this shows, because it was measured with the option and the variable together on one '
        'VM. For part A the row of 2026-10-11 and the pilot gave a direction; this follow-up measures it on the '
        'official weights and the frozen inputs. No direction was predicted for part B. Per target: targets.csv.']
  (out / 'report.md').write_text('\n'.join(L) + '\n')


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--sessions', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--af3', default=str(AF3), help='the results/af3 folder')
  ap.add_argument('--main_sessions', default=str(MAIN_SESSIONS))
  ap.add_argument('--manifest', default=str(REPO / 'inputs' / 'manifest.csv'))
  args = ap.parse_args(argv)
  out = pathlib.Path(args.out)
  if (out / 'targets.csv').exists():
    raise SystemExit(f'{out}/targets.csv exists; the output folder must be new')
  sessions = read_sessions(args.sessions)
  if not sessions:
    raise SystemExit(f'{args.sessions} lists no session')
  out.mkdir(parents=True, exist_ok=True)
  af3 = pathlib.Path(args.af3)
  d = processes([s for s in sessions if (af3 / s).is_dir()], af3)
  rows = [session_check(sessions, d)]
  if rows[0]['detail'] == 'pass':
    rows += exit_check(d)
    rows.append(machine_check(d))
  gate = all(r['detail'].startswith('pass') for r in rows)
  s = None
  if gate:
    rows += completeness(d, pilot_targets(args.manifest))
    rows += setting_checks(d)
    st_rows, st = stack_check(sessions, af3, args.main_sessions)
    rows += st_rows
    rows += vm_check(d, sessions, af3, args.main_sessions)
    rows += share_check(d, sessions, af3)
    st.to_csv(out / 'stack.csv', index=False)
    d.to_csv(out / 'processes.csv', index=False)
    t = target_table(d)
    t.to_csv(out / 'targets.csv', index=False)
    s = summary(t)
    s.to_csv(out / 'summary.csv', index=False)
  pd.DataFrame(rows).to_csv(out / 'checks.csv', index=False)
  read = [pathlib.Path(args.sessions), pathlib.Path(args.manifest)]
  if pathlib.Path(args.main_sessions).is_file():
    read.append(pathlib.Path(args.main_sessions))
  for sess in sessions:
    for f in sorted((af3 / sess).glob('*/*/run.json')) + sorted((af3 / sess).glob('*/session.json')) + \
        [af3 / sess / n for n in ('cache_share.json', 'launch_record.txt', 'setup.json', 'pip_freeze.txt')]:
      if f.is_file():
        read.append(f)
  rel = lambda p: os.path.relpath(os.path.abspath(p), REPO) if os.path.abspath(p).startswith(str(REPO) + os.sep) \
      else str(p)  # noqa: E731
  pd.DataFrame([{'path': rel(p), 'sha256': sha256(p)} for p in dict.fromkeys(read)]).to_csv(
      out / 'inputs.tsv', sep='\t', index=False)
  report(out, rows, s, sessions)
  for r in rows:
    print(f'>> check {r["check"]} [{r["condition"]}]: {r["value"]} {r["detail"]}', flush=True)
  if s is None:
    raise SystemExit('check 0, 1 or 2 failed: no result read (see checks.csv)')
  for x in readings(s):
    print(f'>> {x}', flush=True)
  return 0


if __name__ == '__main__':
  sys.exit(main())
