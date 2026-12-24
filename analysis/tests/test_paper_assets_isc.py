"""analysis/paper_assets_isc.py: formatting, the log census on synthetic logs, and (when the checkout with results/ is
present: AF3_MAIN, else the repository's main working tree) one full run of the generator, checked for fonts, sizes,
widths, the CSV twins against their sources, the Fig. 2 selection rule, wording rules, and byte-identical PDFs across
two runs."""
import hashlib
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pandas as pd
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
import paper_assets_isc as isc  # noqa: E402

MAIN = pathlib.Path(os.environ.get('AF3_MAIN') or isc.base.main_checkout())
HAVE_MAIN = (MAIN / isc.MAINV2 / 'contrasts' / 'contrasts.csv').exists() and (MAIN / isc.FREEZE_DIR).exists()
needs_main = pytest.mark.skipif(not HAVE_MAIN, reason='checkout with results/ (AF3_MAIN) is absent')


# ---- formatting

def test_zero_event_bound_and_count():
  """v3 of 2026-12-04: a rate with no event prints the count and the exact one-sided 95% bound over targets."""
  assert isc.pc(isc.ub0(60)) == '4.9' and isc.pc(isc.ub0(54)) == '5.4' and isc.pc(isc.ub0(10)) == '25.9'
  assert isc.pc(isc.ub0(6)) == '39.3'
  r = pd.Series({'estimate': 0.0, 'ci_low': 0.0, 'ci_high': 0.0, 'n': 300, 'n_targets': 60})
  # ISC version of 2026-12-08 (S22): the bound carries its unit
  assert isc._zero_rate(r) == '0 of 300 (bound 4.9%)' and isc._rate0(r) == '0 of 300 (bound 4.9%)'
  with pytest.raises(SystemExit):
    isc._zero_rate(pd.Series({'estimate': 0.01, 'ci_low': 0.0, 'ci_high': 0.02, 'n': 300, 'n_targets': 60}))


def test_rates_and_differences():
  assert isc.pc(0.18) == '18.0' and isc.pc(-0.0001) == '0.0' and isc.pc(0) == '0.0'
  assert isc.spc(0.183) == '+18.3' and isc.spc(-0.0176) == '-1.8' and isc.spc(0.0) == '0.0'
  r = pd.Series({'estimate': -0.0176, 'ci_low': -0.1059, 'ci_high': 0.0647})
  assert isc.diff_ci(r) == '-1.8 [-10.6, 6.5]'          # bounds carry a sign only when negative
  r = pd.Series({'estimate': 0.18, 'ci_low': 0.1433, 'ci_high': 0.2167})
  assert isc.rate_ci(r) == '18.0 [14.3, 21.7]'
  assert isc.sig3(0.07655) == '0.0766' and isc.sig3(0.022) == '0.0220' and isc.sig3(0) == '0'


def test_tex_minus_thousands_ranges():
  assert isc.tex('-1.8 [-10.6, 6.5]') == '$-$1.8 [$-$10.6, 6.5]'
  assert isc.tex('26550 of 26550') == '26\\,550 of 26\\,550'
  assert isc.tex('1500 of 1500 and 1024 tokens') == '1500 of 1500 and 1024 tokens'     # four digits: no separator
  assert isc.tex('1025--1536 tokens') == '1025--1536 tokens'
  assert isc.tex('HW(V5,V6) 18.0%') == 'HW(V5,V6) 18.0\\%'
  assert isc.tex('0.0165 Å') == '0.0165 \\AA{}'
  assert isc.fint(260930, tex=True) == '260\\,930' and isc.fint(260930) == '260930'


def test_wording_guard():
  with pytest.raises(SystemExit):
    isc.no_em_dash('a \u2014 b', 'x')
  with pytest.raises(SystemExit):
    isc.no_em_dash('RC(C) was bit-identical', 'x')


# ---- log census on synthetic lines

LOG = '\n'.join([
    'I1014 10:00:00.000000  1 run_alphafold.py:100] Processing fold job 7BTT',
    'W1014 10:00:01.000000  1 dispatch.py:50] Finished tracing + transforming foo for pjit in 0.1 sec',
    'W1014 10:00:01.000000  1 pxla.py:60] Compiling jit_apply_fn with global shapes',
    'W1014 10:00:02.000000  1 compiler.py:125] Persistent compilation cache hit for \'jit_apply_fn\'',
    'E1014 10:00:03.000000  1 api.py:116] Failed to run implementation triton',
    'NotImplementedError: Not supported on TPU v5 lite.',
    '/x/featurization.py:113: UserWarning: Explicitly requested dtype int64 requested in broadcasted_iota is not '
    'available, and will be truncated to dtype int32.',
    'Done running 1 fold jobs.', ''])


def test_scan_log_levels_and_classes():
  r = isc.scan_log(LOG.encode())
  assert (r['Wc'], r['W'], r['E'], r['F']) == (2, 1, 1, 0)      # compile logging is counted apart from other W
  assert r['done']
  c = r['classes']
  assert c['W compile logging (JAX_LOG_COMPILES)'] == 2
  assert c['W compiler.py: Persistent compilation cache hit'] == 1
  assert c['E api.py: Failed to run implementation (Tokamax GLU)'] == 1
  assert c['NotImplementedError: Not supported on <device>'] == 1
  assert c['UserWarning: int64 in broadcasted_iota truncated to int32'] == 1
  assert ('I', 'run_alphafold.py', 'Processing fold job <id>') in r['tmpl']


def test_norm_removes_paths_and_digits():
  assert isc.norm('Compiling jit_x with shapes 123') == 'Compiling ...'
  assert isc.norm('read /home/u/a/b.json in 0.25 s') == 'read <path>/b.json in N s'


def test_ecdf_series_differ_by_dash():
  """Every series of the ligand RMSD figure has its own line style, so it reads in grayscale (2026-11-20)."""
  styles = [str(ls) for _, _, ls in isc.ECDF_SERIES]
  assert len(set(styles)) == len(styles)


def test_plain_log_ticks():
  matplotlib = pytest.importorskip('matplotlib')
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots()
  ax.set_xscale('log')
  isc.plain_log_ticks(ax.xaxis)
  ax.set_xlim(1e-4, 12)
  fig.canvas.draw()
  labs = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
  assert {'0.0001', '0.001', '0.01', '0.1', '1', '10'} <= set(labs) and not any('$' in x for x in labs)
  plt.close(fig)


def test_palette_grayscale():
  """Navy, rose and band differ by at least 15 L*, from the hex values and after PIL's convert('L')."""
  from PIL import Image

  def lstar(h):
    rgb = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return 116 * (y ** (1 / 3) if y > 0.008856 else 7.787 * y + 16 / 116) - 16
  ls = {k: lstar(h) for k, h in (('navy', isc.NAVY), ('rose', isc.ROSE), ('band', isc.BAND))}
  for k, v in ls.items():
    assert abs(v - isc.LSTAR[k]) < 1.5, (k, v)
  vals = sorted(ls.values())
  assert all(b - a >= 15 for a, b in zip(vals, vals[1:]))
  grays = sorted(Image.new('RGB', (1, 1), h).convert('L').getpixel((0, 0)) for h in (isc.NAVY, isc.ROSE, isc.BAND))
  assert all(b - a >= 15 * 255 / 100 for a, b in zip(grays, grays[1:]))


# ---- one full run

@pytest.fixture(scope='module')
def run(tmp_path_factory):
  if not HAVE_MAIN:
    pytest.skip('checkout with results/ is absent')
  out = tmp_path_factory.mktemp('isc1')
  argv = sys.argv
  sys.argv = ['paper_assets_isc.py', '--main', str(MAIN), '--out', str(out), '--reserve']
  try:
    isc.main()
  finally:
    sys.argv = argv
  return out


@needs_main
def test_widths_font_sizes_and_fonts(run):
  pdfs = sorted((run / 'figures').glob('*.pdf'))
  assert {p.stem for p in pdfs} == {'fig2_forest', 'fig3_rmsd_ecdf', 'fig4_margin_exploratory', 'fig4_perturbation',
                                    'fig5_seed_curve', 'figR1_cost', 'figR2_size', 'fig_fu13',
                                    'fig_fu13_l'} | \
      {n + '_wide' for n in isc.SUPP_WIDE}   # v2o of 2026-11-28: the supplement's variants, 7.16 in wide
  for name, texts in isc.FIG_TEXTS.items():
    assert texts and min(s for _, s in texts) >= 8, name
  # superscripts and subscripts too (style round of 2026-11-20), except in the reserve figure R1, which is not printed
  assert set(isc.FIG_SCRIPTS) == set(isc.FIG_TEXTS)
  for name, texts in isc.FIG_SCRIPTS.items():
    if name not in isc.SCRIPT_EXEMPT:
      assert texts and min(s for _, s in texts) >= 8, name
  assert isc.SCRIPT_EXEMPT == {'figR1_cost'}
  for p in pdfs:
    info = subprocess.run(['pdfinfo', str(p)], capture_output=True, text=True, check=True).stdout
    w = float(re.search(r'Page size:\s+([\d.]+) x', info).group(1)) / 72
    assert round(w, 2) in isc.WIDTHS, (p.name, w)
    assert 'CreationDate' not in info and 'ModDate' not in info
    fonts = subprocess.run(['pdffonts', str(p)], capture_output=True, text=True, check=True).stdout.splitlines()[2:]
    assert fonts, p.name
    for line in fonts:
      assert 'Type 3' not in line and re.search(r'\+Arial', line), (p.name, line)
      assert line.split()[-5:-2] == ['yes', 'yes', 'yes'], (p.name, line)     # embedded, subset, unicode


@needs_main
def test_supplement_wide_variants(run):
  """v2o of 2026-11-28: each figure the supplement prints 7.16 in wide draws every text of its column figure, all at
  8 pt (SUPP_WIDE_FS, the size of the supplement's other figures); the only texts it adds are numeric tick labels (a
  wider axis can take more ticks); the column figures stay 3.5 in wide, and fig_fu13_l, 7.16 in wide already, keeps its
  width and its 9 pt (its variant of 2026-11-29 changes only the text size)."""
  from collections import Counter
  assert isc.SUPP_WIDE_FS == 8
  for n in isc.SUPP_WIDE:
    assert {s for _, s in isc.FIG_TEXTS[n + '_wide']} == {8}, n
    col, wide = Counter(t for t, _ in isc.FIG_TEXTS[n]), Counter(t for t, _ in isc.FIG_TEXTS[n + '_wide'])
    # ISC round 4 of 2026-12-09 (finding STY S8 on layout E): the key of the body's column version names point 3 as the
    # body's Table II names the row; the supplement's wide version keeps the supplement's label
    # ISC round 7 of 2026-12-12: point 3 has one name in both versions (``L4 Triton vs L4''), so the keys agree
    assert isc.PERT_KEY_COL['DU'] == isc.PERT_KEY['DU'] == 'L4 Triton vs L4'
    exp = Counter()
    # ISC round 6 of 2026-12-09 (Fig. S1): the wide version's x label also says where the zeros are drawn
    if n == 'fig3_rmsd_ecdf':
      exp = Counter({isc.ECDF_XLABEL: 1})
    assert col - wide == exp, (n, col - wide)
    if n == 'fig3_rmsd_ecdf':
      assert wide[isc.ECDF_XLABEL + isc.ECDF_ZERO_NOTE] == 1 and isc.ECDF_ZERO_NOTE == ', 0 drawn at 0.0001'
      wide = wide - Counter({isc.ECDF_XLABEL + isc.ECDF_ZERO_NOTE: 1})
    for t in (wide - col):
      float(t.replace('\u2212', '-'))   # a tick label: a number
    for stem, w in ((n, 7.16 if n == 'fig_fu13_l' else 3.5), (n + '_wide', 7.16)):
      info = subprocess.run(['pdfinfo', str(run / 'figures' / f'{stem}.pdf')], capture_output=True, text=True,
                            check=True).stdout
      assert round(float(re.search(r'Page size:\s+([\d.]+) x', info).group(1)) / 72, 2) == w, stem


@needs_main
def test_main_study_read_from_primary_v2(run):
  src = pd.read_csv(run / 'sources.tsv', sep='\t')
  main = [p for p in src.path if p.startswith('results/analysis/main_20261014/') and 'exploratory' not in p]
  assert main and all('/primary_v2/' in p for p in main)
  assert src.sha256.str.fullmatch(r'[0-9a-f]{64}').all()
  t2 = pd.read_csv(run / 'tables' / 'TII_headline.csv')
  assert t2.loc[t2.contrast == 'HW(V5,V6)', 'C-alpha RMSD, median (Å)'].iloc[0].startswith('0.0445')


@needs_main
def test_forest_twin_equals_sources_and_selection_rule(run):
  fr = pd.read_csv(run / 'tables' / 'fig2_forest.csv')
  for r in fr.itertuples():
    s = pd.read_csv(MAIN / r.source)
    if r.kind == 'HW minus RC':
      m = s[(s.hardware == r.pair) & (s.recompilation == r.reference) & (s.statistic == r.statistic)]
    else:
      m = s[(s.contrast == (r.pair if r.kind == 'HW' else r.reference)) & (s.statistic == r.statistic)]
    assert any(math.isclose(v, r.estimate, abs_tol=1e-12) for v in m.estimate), r
  ref = fr[fr.kind == 'RC'].set_index(['group', 'pair', 'statistic']).sort_index().reference
  assert ref['A100', 'HW(G,A)', 'flip_top1'] == 'RC(A)' and ref['A100', 'HW(G,A)', 'flip_success'] == 'RC(G)'
  assert ref['H100', 'HW(H,A)', 'flip_top1'] == 'RC(A)' and ref['H100', 'HW(H,A)', 'flip_success'] == 'RC(H)'
  d = fr[(fr.kind == 'HW minus RC') & (fr.pair == 'HW(G,A)') & (fr.statistic == 'flip_success')].estimate.iloc[0]
  assert isc.pc(d) == '0.3'
  dag = fr.drop_duplicates(['group', 'pair']).set_index(['group', 'pair']).dagger.fillna('')
  assert dag['CPU', 'HW(V5,C)'] == '†' and dag['Main', 'HW(V6,G)'] == '' and dag['Official inputs', 'HW(V6o,Go)'] == '†'
  # the FU10 rows: each TPU ran r2 on 20 of the 68 targets
  assert (dag[['Large', 'Size control']] == '†').all() and (dag[['Main', 'A100', 'H100', 'Replication']] == '').all()


@needs_main
def test_other_twins_equal_sources(run):
  q = pd.read_csv(run / 'tables' / 'fig4_margin.csv')
  src = pd.read_csv(MAIN / isc.EXPL / 'a_margin_quintiles.csv')
  m = q.merge(src, on=['contrast', 'quintile'], suffixes=('', '_src'))
  assert len(m) == len(q) == 15 and (m.flip_rate == m.flip_rate_src).all() and (m.ci_high == m.ci_high_src).all()
  s = pd.read_csv(run / 'tables' / 'fig5_seed_curve.csv')
  q3 = isc.seed_curve(pd.read_csv(MAIN / isc.AN / 'seeds_20261102' / 'q3.csv'))
  assert (s.estimate.values == q3.estimate.values).all() and (s.ci_low.values == q3.ci_low.values).all()
  e = pd.read_csv(run / 'tables' / 'fig3_rmsd_quantiles.csv').set_index('contrast')
  con = pd.read_csv(MAIN / isc.MAINV2 / 'contrasts' / 'contrasts.csv')
  for c in ('HW(V5,V6)', 'HW(V6,G)', 'SD(V6)'):
    med = con[(con.contrast == c) & (con.statistic == 'm4_ligand_rmsd_median')].iloc[0]
    assert math.isclose(e.loc[c, 'median'], med.estimate, rel_tol=1e-3) and e.loc[c, 'n'] == med.n


@needs_main
def test_ledger_values_reproduced(run):
  cc = pd.read_csv(run / 'tables' / 'campaign_counts.csv')
  tot = cc[(cc.section == 'total') & (cc.scope == 'all')].set_index('quantity').value
  for k, v in isc.MUST.items():
    assert int(tot[k]) == v, k
  assert not (cc.agrees == 'NO').any(), cc[cc.agrees == 'NO']
  assert set(cc.section) >= {'cost, recorded', 'cost, estimated', 'label', 'device'}
  me = pd.read_csv(run / 'tables' / 'mechanism_extra.csv')
  assert (me.agrees == 'yes').all()
  cpu = pd.read_csv(run / 'tables' / 'cpu_flips.csv')
  t1 = cpu[cpu.statistic == 'flip_top1']
  assert list(t1['on the 6 targets C ran in both sessions']) == [0, 0]
  fu12 = pd.read_csv(run / 'tables' / 'fu12_cutoff_targets.csv')
  assert sorted(set(fu12.target)) == ['7MGT', '7Q5I', '7U3J']
  lc = pd.read_csv(run / 'tables' / 'log_census.csv')
  words = lc[(lc.section == 'word search') & lc.item.isin(isc.WORDS)]
  assert len(words) == len(isc.WORDS) and (words.value.astype(int) == 0).all()


@needs_main
def test_wording_in_every_output(run):
  for p in run.rglob('*'):
    if p.suffix in ('.csv', '.tex', '.md'):
      t = p.read_text()
      assert '\u2014' not in t and 'RC(C)' not in t, p
  t4 = (run / 'tables' / 'TIV_followups.csv').read_text()
  # v2k of 2026-11-27 (meta M-12): the 12 bit-identical predictions of the Xeon come from the repeated pilot and the main study
  assert ('outside Follow-up 4, the Xeon outputs of the repeated pilot and of the main study were bit-identical in 12 of 12 '
          'predictions') in t4
  assert 'moves the top-1 less than v6e vs L4, which measures the whole platform stack' in t4
  assert 'beyond recompilation' in t4 and 'A100 and H100' in t4
  fu7 = pd.read_csv(run / 'tables' / 'TIV_followups.csv').set_index('FU').loc[7]
  assert 'chip' not in ' '.join(map(str, fu7.values))
  caps = (run / 'captions.tex').read_text()
  # no thousands separator ("1,500")
  assert caps.count('\\newcommand') >= 9 and not re.search(r'\d,\d', re.sub(r'\[[^\]]*\]', '', caps))


@needs_main
def test_two_runs_give_identical_pdfs(run, tmp_path):
  out = tmp_path / 'isc2'
  py = sys.executable
  subprocess.run([py, str(REPO / 'analysis' / 'paper_assets_isc.py'), '--main', str(MAIN), '--out', str(out),
                  '--reserve'], check=True, capture_output=True)
  for p in sorted((run / 'figures').glob('*.pdf')):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == hashlib.sha256((out / 'figures' / p.name).read_bytes()).hexdigest(), p
  for p in sorted((run / 'tables').glob('*')):
    assert p.read_bytes() == (out / 'tables' / p.name).read_bytes(), p
  assert (run / 'captions.tex').read_bytes() == (out / 'captions.tex').read_bytes()
  shutil.rmtree(out)


# ---- table files: tabular only, note apart (added 2026-11-09)

def test_write_table_puts_the_note_in_its_own_file(tmp_path):
  df = pd.DataFrame({'arm': ['V5'], 'processes': [13499]})
  isc.write_table(tmp_path, 'TI_arms', df, 'Caption', 'design', notes=['A note, 12345 rows.'])
  body = (tmp_path / 'tables' / 'TI_arms.tex').read_text()
  assert 'parbox' not in body and body.rstrip().endswith('\\end{tabular}') and '13\\,499' in body
  note = (tmp_path / 'tables' / 'TI_arms_note.tex').read_text()
  assert 'parbox' not in note and 'A note, 12\\,345 rows.' in note
  isc.write_table(tmp_path, 'TI_arms', df, 'Caption', 'design')
  assert not (tmp_path / 'tables' / 'TI_arms_note.tex').exists()     # a stale note never survives



def test_tie_pairs_binds_whole_pairs_only(tmp_path):
  """Reading note R93 (2026-11-12): a pair "X vs Y" in a caption or note never breaks across two lines."""
  assert isc.tie_pairs('The pairs are v5e vs v6e, v6e vs L4 Triton, and v6e highest vs L4 highest.') == \
      'The pairs are v5e~vs~v6e, v6e~vs~L4~Triton, and v6e~highest~vs~L4~highest.'
  assert isc.tie_pairs('The row v6e vs L4 minus recompile L4') == 'The row v6e~vs~L4 minus recompile L4'
  assert isc.tie_pairs('except L4 vs A100 (Supplementary') == 'except L4~vs~A100 (Supplementary'
  assert isc.tie_pairs('versus and vs alone stay') == 'versus and vs alone stay'
  df = pd.DataFrame({'pair': ['v5e vs v6e']})
  isc.write_table(tmp_path, 'TI_arms', df, 'Caption', 'design', notes=['Pairs: H100 vs A100.'])
  assert 'v5e vs v6e' in (tmp_path / 'tables' / 'TI_arms.tex').read_text()      # cells are not touched
  assert 'H100~vs~A100.' in (tmp_path / 'tables' / 'TI_arms_note.tex').read_text()


@needs_main
def test_no_breakable_pair_in_captions_or_notes(run):
  for f in [run / 'captions.tex', *sorted((run / 'tables').glob('*_note.tex'))]:
    assert not isc.PAIR.search(f.read_text()), f.name


@needs_main
def test_tables_are_tabular_only_with_notes_apart(run):
  for p in (run / 'tables').glob('T*.tex'):
    t = p.read_text()
    if p.stem.endswith('_note'):
      assert '\\begin' not in t and 'parbox' not in t, p
    else:
      # a supplement table taller than a page is a longtable (style round of 2026-11-20)
      ends = ('\\end{longtable}',) if isc.SUPP_LAYOUT.get(p.stem, {}).get('longtable') else ('\\end{tabular}', '\\end{tabular*}%')
      assert 'parbox' not in t and t.rstrip().endswith(ends), p
  for n in ('TI_arms', 'TII_headline', 'TIII_q2', 'TIV_followups', 'TS_campaign', 'TS_provisioning'):
    assert (run / 'tables' / f'{n}_note.tex').exists(), n
  t2 = (run / 'tables' / 'TII_headline.tex').read_text()
  assert 'top-1 (\\%)' in t2 and 'C-alpha (\\AA{})' in t2 and '0.0445 &' in t2 and '0.0445 [' not in t2
  t4 = pd.read_csv(run / 'tables' / 'TIV_followups.csv').set_index('FU').loc[11, 'reading']
  assert t4.endswith('secondary: 4 of 8 cells do not replicate (interval not above 0)')


@needs_main
@pytest.mark.skipif(shutil.which('pdflatex') is None, reason='pdflatex absent')
def test_natural_widths_at_footnotesize(run, tmp_path):
  """At \\footnotesize, unscaled, with the column spacing that sections/results.tex sets (ISC round 4 of 2026-12-09):
  the body's one-column tables TII_headline_col (2 pt), TIII_repro (3.5 pt), T_beyond (2.5 pt), and TIII_q2_body (6 pt)
  within the 3.5 in column; the appendix's TII_headline and TIII_q2 and the supplement's TIV_followups within the
  7.16 in text width (IEEEtran)."""
  lines = ['\\documentclass[letterpaper,conference]{IEEEtran}', '\\usepackage[T1]{fontenc}\\usepackage{booktabs}'
           '\\usepackage{array}\\usepackage{amsmath}', '\\newsavebox{\\mb}',
           # ISC version of 2026-12-08: row 22 of Table S8 holds the S0 placeholder, defined in paper/macros.tex
           '\\newcommand{\\placeholder}[1]{\\textbf{$\\langle$#1$\\rangle$}}',
           # ISC round 13 of 2026-12-19 (note 18): the pointers of TIV_followups that only the supplement prints
           '\\newcommand{\\supponly}[1]{#1}', '\\begin{document}']
  # ISC round 7 of 2026-12-12: TIII_repro at 3.1 pt, with the four pairs of the former Fig. 3; 2.8 pt on 2026-12-17,
  # because the pilot rates of the GPU pairs (detpairs) widen the column of the default
  cols = {'TII_headline_col': '2pt', 'TIII_repro': '2.8pt', 'T_beyond': '2.5pt', 'TIII_q2_body': '6pt'}
  wide = ('TII_headline', 'TIII_q2', 'TIV_followups')
  for n in list(cols) + list(wide):
    sep = cols.get(n, '6pt')
    lines.append(f'\\sbox{{\\mb}}{{\\footnotesize\\setlength{{\\tabcolsep}}{{{sep}}}\\input{{{run}/tables/{n}.tex}}}}'
                 f'\\typeout{{WIDTH {n} \\the\\wd\\mb}}')
  lines += ['x', '\\end{document}']
  (tmp_path / 'w.tex').write_text('\n'.join(lines) + '\n')
  subprocess.run(['pdflatex', '-interaction=nonstopmode', 'w.tex'], cwd=tmp_path, capture_output=True, check=True)
  got = dict(re.findall(r'WIDTH (\S+) ([\d.]+)pt', (tmp_path / 'w.log').read_text()))
  assert len(got) == 7
  for n in cols:
    assert float(got[n]) <= 3.5 * 72.27, (n, got[n])
  for n in wide:
    assert float(got[n]) <= 7.16 * 72.27, (n, got[n])


@needs_main
def test_natural_widths_at_small(run, tmp_path):
  """At \\small (9 pt, style round of 2026-11-19), unscaled: Table I in the 3.5 in column, and its body copy
  TI_arms_col exactly as wide as the column (reading notes of 2026-11-20)."""
  lines = ['\\documentclass[letterpaper,conference]{IEEEtran}', '\\usepackage[T1]{fontenc}\\usepackage{booktabs}'
           '\\usepackage{array}\\usepackage{amsmath}', '\\newsavebox{\\mb}', '\\begin{document}']
  for n in ('TI_arms', 'TI_arms_col'):
    lines.append(f'\\sbox{{\\mb}}{{\\small\\input{{{run}/tables/{n}.tex}}}}\\typeout{{WIDTH {n} \\the\\wd\\mb}}')
  lines += ['\\typeout{WIDTH column \\the\\columnwidth}', 'x', '\\end{document}']
  (tmp_path / 'w.tex').write_text('\n'.join(lines) + '\n')
  subprocess.run(['pdflatex', '-interaction=nonstopmode', 'w.tex'], cwd=tmp_path, capture_output=True, check=True)
  log = (tmp_path / 'w.log').read_text()
  got = {k: float(v) for k, v in re.findall(r'WIDTH (\S+) ([\d.]+)pt', log)}
  assert len(got) == 3
  assert got['TI_arms'] <= 3.5 * 72.27, got
  # reading notes of 2026-11-20: the body's Table I (TI_arms_col) is exactly as wide as the column, with no overfull
  # alignment (its natural width, TI_arms above, fits)
  assert got['TI_arms_col'] == got['column'] and 'Overfull' not in log, got


# ---- supplement tables at 8 pt (style round of 2026-11-20)

BODY_TABLES = {'TI_arms', 'TI_arms_col', 'TII_headline', 'TII_headline_col', 'TIII_q2', 'TIII_q2_body', 'TIV_followups',
               'T_beyond', 'TIII_repro', 'TS_fu16', 'T_rules', 'TI_runs'}


def test_supplement_layout_never_touches_tables_of_the_main_text():
  assert not set(isc.SUPP_LAYOUT) & BODY_TABLES
  assert all(n.startswith('TS_') for n in isc.SUPP_LAYOUT)


@needs_main
def test_supplement_layout_keeps_every_cell(run, tmp_path, monkeypatch):
  """A run without the supplement layout writes plain tabulars; the laid-out tables of the full run read back (nested
  header lines joined, the repeated longtable header left out) to the same cells, row by row, and every other table
  and the captions are byte-identical."""
  layout = dict(isc.SUPP_LAYOUT)
  monkeypatch.setattr(isc, 'SUPP_LAYOUT', {})
  monkeypatch.setattr(sys, 'argv', ['paper_assets_isc.py', '--main', str(MAIN), '--out', str(tmp_path), '--reserve'])
  isc.main()
  lay = isc.table_layout()

  def cells(text, group=None):
    text = re.sub(r'\\endfirsthead\n.*?\\endhead\n', '', text, flags=re.S)
    text = re.sub(r'\\\\(?:\*|\[\d+pt\])$', r'\\\\', text, flags=re.M)     # the row ends of keep and gap
    out, labels = [], None
    for r in map(lay.split_row, text.splitlines()):
      if not r:
        continue
      if group and any(c.startswith('\\multicolumn') for c in r):
        # ISC version of 2026-12-08: the group heading line of TS_fu13_l, joined back into the header below it
        labels = []
        if r[0].startswith('& '):     # the line opens with an empty first cell
          r = ['', r[0][2:]] + r[1:]
        for c in r:
          m = re.fullmatch(r'\\multicolumn\{(\d+)\}\{c\}\{(.*)\}', c)
          labels += [m.group(2)] * int(m.group(1)) if m else [None]
        continue
      r = [lay.read_back(c) for c in r]
      if labels:
        r, labels = [c if g is None else group[2](g, c) for c, g in zip(r, labels)], None
      out.append(r)
    return out
  laid = set()
  for p in sorted((run / 'tables').glob('*.tex')):
    plain = (tmp_path / 'tables' / p.name).read_text()
    if p.stem in layout:
      laid.add(p.stem)
      if 'bar' in layout[p.stem].get('stack', {}).values():     # the bar between two lines of a cell is not printed
        plain = plain.replace(' | ', ' ')
      assert p.read_text() != plain and cells(p.read_text(), layout[p.stem].get('group')) == cells(plain), p.stem
    else:
      assert p.read_text() == plain, p.stem
  assert laid == set(layout)
  assert (run / 'captions.tex').read_text() == (tmp_path / 'captions.tex').read_text()


@needs_main
@pytest.mark.skipif(shutil.which('pdflatex') is None, reason='pdflatex absent')
def test_supplement_tables_fit_the_text_width_at_footnotesize(run, tmp_path):
  """At \\footnotesize (8 pt), unscaled: every supplement-only table that table_layout lays out fits the 516 pt text
  width of the one-column supplement, a longtable by the column widths it records (TS_rules_seeds with the 4 pt column
  spacing the supplement sets). TS_m4_m5 is on a rotated page, 672 pt wide."""
  sep = {'TS_rules_seeds': '4pt'}
  lines = ['\\documentclass[conference,onecolumn]{IEEEtran}', '\\usepackage[T1]{fontenc}\\usepackage{booktabs}'
           '\\usepackage{array}\\usepackage{amsmath}\\usepackage{longtable}', '\\newsavebox{\\mb}', '\\begin{document}']
  for n, o in isc.SUPP_LAYOUT.items():
    if o.get('longtable'):
      lines.append(f'{{\\footnotesize\\input{{{run}/tables/{n}.tex}}}}')
    else:
      lines.append(f'\\sbox{{\\mb}}{{\\footnotesize\\setlength{{\\tabcolsep}}{{{sep.get(n, "6pt")}}}'
                   f'\\input{{{run}/tables/{n}.tex}}}}\\typeout{{WIDTH {n} \\the\\wd\\mb}}')
  lines += ['\\typeout{WIDTH text \\the\\textwidth}', 'x', '\\end{document}']
  (tmp_path / 'w.tex').write_text('\n'.join(lines) + '\n')
  for _ in range(2):
    subprocess.run(['pdflatex', '-interaction=nonstopmode', 'w.tex'], cwd=tmp_path, capture_output=True, check=True)
  got = {k: float(v) for k, v in re.findall(r'WIDTH (\S+) ([\d.]+)pt', (tmp_path / 'w.log').read_text())}
  aux = (tmp_path / 'w.aux').read_text()
  # the column widths longtable writes to the aux file: \gdef \LT@i {\LT@entry {1}{38.2pt}...}, one per longtable
  longs = [sum(float(w) for w in re.findall(r'\{\d+\}\{([\d.]+)pt\}', chunk))
           for chunk in aux.split('\\gdef ')[1:] if re.match(r'\\LT@[ivxl]+\s*\{', chunk)]
  assert got['text'] == 516.0
  assert len(got) - 1 == sum(not o.get('longtable') for o in isc.SUPP_LAYOUT.values()), got
  assert len(longs) == sum(bool(o.get('longtable')) for o in isc.SUPP_LAYOUT.values()), aux
  for n, w in got.items():
    assert w <= got['text'], (n, w)
  for n, w in zip([n for n, o in isc.SUPP_LAYOUT.items() if o.get('longtable')], longs, strict=True):
    assert 0 < w <= (672.0 if n == 'TS_m4_m5' else got['text']), (n, longs)


# ---- supplement tables TS_campaign and TS_provisioning

@needs_main
def test_ts_campaign(run):
  c = pd.read_csv(run / 'tables' / 'TS_campaign.csv', dtype=str).fillna('')
  tot = c[c.group == 'total'].iloc[0]
  assert (tot.sessions, tot.processes, tot.samples, tot['exit 0'], tot['OOM stops']) == ('295', '13499', '67475', '13495', '4')
  assert tot['process wall h'] == '1026.7' and tot['VM h'] == '1113.3'
  lab = c[c.group == 'by label'].set_index('scope')
  assert int(lab.sessions.astype(int).sum()) == 295 and int(lab.processes.astype(int).sum()) == 13499
  assert lab.loc['memlimit', 'OOM stops'] == '4' and lab.loc['feat', 'processes'] == '0'
  dev = c[c.group == 'by device'].set_index('scope')
  assert dev.loc['A100 80 GB', 'VM h'] == '44.1' and lab.loc['a100', 'VM h'] == '44.1'     # rounding half up, both
  cost = c[c.group == 'cost'].set_index('description')
  assert cost.loc['total of the recorded items', 'list USD'] == '685.82'
  assert cost.loc['total of the estimated items', 'list USD'] == '653.79'
  assert cost.loc['campaign total through Follow-up 12, recorded plus estimated', 'list USD'] == '1339.61'
  rec = c[(c.group == 'cost') & (c.scope == 'recorded')]
  assert 'L4 official r1 27.70 (row of 2026-10-27)' in rec.description.iloc[0] and rec.description.str.contains('row of').iloc[:-1].all()
  t = (run / 'tables' / 'TS_campaign.tex').read_text()
  assert 'list prices, not a bill, with disks, storage, and network excluded' in t
  assert '13\\,499 & 67\\,475 & 13\\,495 & 4 & 1026.7 & 1113.3' in t and '& 1339.61 \\\\' in t and '2992 &' in t
  assert '\\newcommand{\\capTabCampaign}' in (run / 'captions.tex').read_text()


@needs_main
def test_ts_campaign_total_stays_with_the_rows_before_it(run):
  """ISC round 8 of 2026-12-17: no page break between the total and the two rows before it."""
  rows = (run / 'tables' / 'TS_campaign.tex').read_text().split('\\end{longtable}')[0].rstrip().splitlines()
  assert rows[-1].startswith('total & ') and rows[-1].endswith(' \\\\')
  assert all(x.endswith(' \\\\*') for x in rows[-3:-1]) and not rows[-4].endswith('*')


@needs_main
def test_ts_m4_m5(run):
  """ISC round 8 of 2026-12-17: the structure and confidence table keeps every cell, label, and row of T06_m4_m5 and
  adds the 90th percentiles of M5 from contrasts.csv, for all 30 contrasts."""
  new = pd.read_csv(run / 'tables' / 'TS_m4_m5.csv', dtype=str)
  old = pd.read_csv(REPO / 'paper' / 'assets' / 'tables' / 'T06_m4_m5.csv', dtype=str)
  con = pd.read_csv(MAIN / isc.MAINV2 / 'contrasts' / 'contrasts.csv')
  assert len(new) == len(old) == con.contrast.nunique() == 30
  assert list(new.contrast) == [isc.rare_label(c) for c in old.contrast] and list(new.targets) == list(old.targets)

  def nums(v):
    return [float(x) for x in re.findall(r'\d+(?:\.\d+)?(?:e-?\d+)?', v)]
  for m, h in isc.M4_M5:
    for w, q in (('median', 'median'), ('90th percentile', 'p90')):
      if f'{m}_{q}' in old:
        assert [nums(v) for v in new[f'{h}, {w}']] == [nums(v) for v in old[f'{m}_{q}']], (m, q)
      for c, v in zip(old.contrast, new[f'{h}, {w}']):
        r = con[(con.contrast == c) & (con.statistic == f'{m}_{q}')].iloc[0]
        assert nums(v) == [float(f'{x:.3g}') for x in (r.estimate, r.ci_low, r.ci_high)] and 'e' not in v, (c, m, q)


def _body(path):
  """The body rows of a tabular as lists of cells."""
  t = path.read_text().split('\\midrule\n', 1)[1].split('\\bottomrule')[0]
  return [[c.strip() for c in r.removesuffix(' \\\\').split('&')] for r in t.splitlines()]


def _aligns(path):
  return ''.join(isc.table_layout().columns(re.search(r'^\\begin\{tabular\}\{(.*)\}$', path.read_text(), re.M).group(1)))


@needs_main
def test_decimal_points_in_line(run):
  """ISC round 31 of 2026-12-22 (reading notes, Tables S7 and S93): the values of the USD columns, and of two columns of the
  single representation, take the same number of decimals, invisible zeros included, and print the digits of the CSV
  twin."""
  for name, columns in (('TIII_q2', (5, 6, 7, 8)), ('TS_fu13_l', (2, 3))):
    rows = _body(run / 'tables' / f'{name}.tex')
    twin = pd.read_csv(run / 'tables' / f'{name}.csv', dtype=str)
    assert len(rows) == len(twin)
    for j in columns:
      cells = [r[j] for r in rows]
      assert [c.replace('\\phantom{0}', '') for c in cells] == list(twin.iloc[:, j]), (name, j)
      assert len({len(c.replace('\\phantom{0}', '0').split('.')[1]) for c in cells}) == 1, (name, j)
      assert any('phantom' in c for c in cells) and _aligns(run / 'tables' / f'{name}.tex')[j] == 'r', (name, j)
  assert all(r[4] == r[8] == '0' for r in _body(run / 'tables' / 'TS_fu13_l.tex'))      # Recompile, L4
  # Tables S113 and S128: the last column (Follow-up) and the seventh (Processes) right-aligned
  assert _aligns(run / 'tables' / 'TS_fu23.tex') == 'lllrlr'
  assert _aligns(run / 'tables' / 'TS_rules_seeds.tex') == 'lrrlllrrrrr'


def test_relabeled_tables_of_round_31(tmp_path):
  """ISC round 31 of 2026-12-22 (reading notes): relabel_tables.py writes the committed relabeled tables, the numbers of
  Tables S18, S28, S60, S62, S76, and S78 are right-aligned with their headings, and the asterisk of Table S19 lies
  outside the width of its cell."""
  paper = REPO / 'paper'
  subprocess.run([sys.executable, str(paper / 'tools' / 'relabel_tables.py'), str(paper / 'assets' / 'tables'),
                  str(tmp_path)], check=True, capture_output=True)
  names = sorted(p.name for p in tmp_path.glob('*.tex'))
  assert names == sorted(p.name for p in (paper / 'assets' / 'relabeled').glob('*.tex'))
  for n in names:
    assert (tmp_path / n).read_bytes() == (paper / 'assets' / 'relabeled' / n).read_bytes(), n
  for n, spec in (('T18_memlimit', 'lrrlrrrr'), ('T16a_exploratory_buckets', 'lrrrr'), ('T23_feat_hosts', 'lllllr'),
                  ('T25b_msa_official_minus_colabfold', 'llllrrll'), ('T33c_large_by_group', 'lllrrllll'),
                  ('T33e_large_success', 'llllrrl')):
    assert _aligns(tmp_path / f'{n}.tex') == spec, n
    heads = [r for r in (tmp_path / f'{n}.tex').read_text().splitlines() if '[b]' in r]
    for r in heads:       # a heading on several lines is aligned as its column
      for c, a in zip(r.split(' & '), spec, strict=True):
        assert '[b]' not in c or f'[b]{{@{{}}{a}@{{}}}}' in c, (n, c)
  sizes = [r[1] for r in _body(tmp_path / 'T18b_memlimit_processes.tex')]
  assert sizes.count('1024\\rlap{*}') == 4 and all(re.fullmatch(r'\d{4}(\\rlap\{\*\})?', s) for s in sizes)


@needs_main
def test_memory_table_prints_two_decimals_of_the_source():
  """ISC round 31 of 2026-12-22 (reading notes, Table S17): both memory columns print memory.csv rounded to two decimals,
  row by row, trailing zeros included."""
  rows = _body(REPO / 'paper' / 'assets' / 'relabeled' / 'T10_memory.tex')
  frozen = pd.read_csv(REPO / 'paper' / 'assets' / 'tables' / 'T10_memory.csv', dtype=str)
  mem = pd.read_csv(MAIN / isc.MAINV2 / 'cost' / 'memory.csv').set_index(['platform', 'bucket'])
  assert len(rows) == len(frozen) == len(mem) == 30
  for r, f in zip(rows, frozen.itertuples(index=False)):
    m = mem.loc[(f[0], int(f[1]))]
    assert r[1:3] == [f[1], f[2]]
    for j, v in ((3, m.compiled_peak_plus_args_gib), (4, m.alloc_peak_in_use_gib)):
      assert r[j] == ('' if math.isnan(v) else f'{v:.2f}'), (f[0], f[1], j)


@needs_main
def test_the_platform_reads_xeon(run):
  """ISC round 8 of 2026-12-17: the platform is the Xeon in every table, caption, and note; CPU stays for the host
  families, the CPU-only machine, and vCPUs."""
  # ISC round 10 of 2026-12-19: "host CPU families", in the caption of the Follow-up 23 table
  ok = re.compile(r'four CPU families|host CPU families|CPU family|CPU-only|vCPUs')
  for p in [run / 'captions.tex', *sorted((run / 'tables').glob('T*.tex'))]:
    assert 'CPU' not in ok.sub('', p.read_text()), p.name
  assert 'capFigFuThirteenB' not in (run / 'captions.tex').read_text()


@needs_main
def test_body_captions_and_notes_have_at_most_43_words(run):
  for n in ('TI_main', 'TII_headline', 'TII_headline_col', 'TIII_q2_body', 'TIII_q2_app', 'TIII_repro', 'T_beyond'):
    t = (run / 'tables' / f'{n}_note.tex').read_text().split('\n', 1)[1]
    assert len(t.split()) <= 43, (n, len(t.split()))
  caps = (run / 'captions.tex').read_text()
  for n in ('capFigForest', 'capFigPerturbationApp', 'capFigFuThirteen'):
    t = re.sub(r'~\\cite\{[^}]*\}', '', caps.split(f'\\newcommand{{\\{n}}}')[1].split('\n')[0])
    assert len(t.split()) <= 43, (n, len(t.split()))


@needs_main
def test_notes_and_labels_of_round_10(run):
  """ISC round 10 of 2026-12-19: the decided notes of the main-study tables, the n/a top-1 cell of the seed row in the
  appendix table, the follow-up labels of the A100 and H100 rows of the Q2 tables, the bound over targets in the notes
  of Follow-ups 22 to 29, and the names of the arms' differences in Table I."""
  def note(n):
    return (run / 'tables' / f'{n}_note.tex').read_text().split('\n', 1)[1].strip()
  assert note('TII_headline_col') == (
      'Flips are percentages of predictions, with 95\\% intervals over targets. Indented rows subtract L4 recompilation '
      'on their targets with seeds 1 to 5, in points. The Xeon ran 6 targets, seeds 1 and 2. Across seeds, only '
      'success flips apply.')   # ISC round 13 of 2026-12-19 (note 9 of Lorenzo); round 14 of 2026-12-20: "with seeds 1 to 5"
  assert note('TII_headline').endswith('None means no top-ranked ligand changed. Empty cells do not apply.')   # round 13
  t2 = pd.read_csv(run / 'tables' / 'TII_headline.csv', dtype=str, keep_default_na=False).set_index('contrast')
  assert (t2.loc['SD(V6)', 'top-1 flip (%)'], t2.loc['SD(V6)', 'flips that matter (%)']) == ('n/a', 'n/a')
  assert ' & bit-identical & ' in (run / 'tables' / 'TII_headline.tex').read_text()
  # ISC round 13 of 2026-12-19 (note 16 of Lorenzo): the appendix and supplement copy of the Q2 table prints the bound
  # as in the body table, and its header names the largest completed size
  assert 'largest completed; \\\\' in (run / 'tables' / 'TIII_q2.tex').read_text()
  assert 'at least' not in (run / 'tables' / 'TIII_q2.tex').read_text()
  for n in ('TIII_q2', 'TIII_q2_body'):
    t = (run / 'tables' / f'{n}.tex').read_text()
    assert '\nA100 (FU3) & ' in t and '\nH100 (FU9) & ' in t, n
    assert list(pd.read_csv(run / 'tables' / f'{n}.csv', dtype=str).arm) == ['V5', 'V6', 'G', 'GT', 'A', 'H'], n
  assert 'largest completed \\\\' in (run / 'tables' / 'TIII_q2_body.tex').read_text()
  assert note('TIII_q2_app').endswith('Warm costs rest on 2 pilot targets with seed~1.')
  for n in ('TS_fu22', 'TS_fu24', 'TS_fu25', 'TS_fu27', 'TS_fu28', 'TS_fu29'):
    assert 'Bound is the exact one-sided 95\\% bound over targets' in note(n), n
  arms = pd.read_csv(run / 'tables' / 'TI_arms.csv', dtype=str).set_index('arm')['differs from base']
  assert (arms['GT'], arms['Gd']) == ('Triton attention', 'deterministic flag')
  assert 'Replicates at a bound exceeded the rate already at the smallest size' in note('TS_fu13_eps')
  assert 'in units of $u$' in note('TS_fu13_eps') and 'The unit $u$ is' in note('TS_fu13_p')
  assert 'Size (units of u)' in pd.read_csv(run / 'tables' / 'TS_fu13_p.csv').columns
  assert 'among those with a' in note('TS_winners')
  assert 'Changed counts predictions with a ligand RMSD and a different top-ranked sample.' in note('TS_returned')
  for n in ('TS_fu15_rc', 'TS_fu19_rc'):
    assert 'Predictions with identical compared files' in pd.read_csv(run / 'tables' / f'{n}.csv').columns, n
  for n in ('TII_headline', 'TII_headline_col', 'TIII_q2_app', 'TS_fu16_app', 'TS_fu13_eps', 'TS_fu13_f', 'TS_fu14_sec',
            'TS_fu19_df', 'TS_campaign', 'TS_fu33', 'TIII_repro'):
    assert len(note(n).split()) <= 43, n


@needs_main
def test_notes_of_round_14(run):
  """ISC round 14 of 2026-12-20: the notes of Tables II and VI without the apposition "on their targets, seeds 1 to
  5", and the runs-per-study note that says what an empty cell means, each within 43 words."""
  def note(n):
    return (run / 'tables' / f'{n}_note.tex').read_text().split('\n', 1)[1].strip()
  for n in ('TII_headline', 'TII_headline_col'):
    assert 'their targets, seeds' not in note(n) and 'on their targets with seeds 1 to 5' in note(n), n
  assert 'empty cells mean no run' in note('TI_runs') and 'the TPUs reran 20 targets' in note('TI_runs')
  for n in ('TII_headline', 'TII_headline_col', 'TI_runs'):
    assert len(note(n).split()) <= 43, (n, len(note(n).split()))


@needs_main
def test_runs_and_units_of_round_21(run):
  # ISC round 21 of 2026-12-21: the table of runs gives Follow-up 8 one row per range of seeds, each with its own marks,
  # and the tables of flip rates name the unit of the rates and of the predictions.
  def note(n):
    return (run / 'tables' / f'{n}_note.tex').read_text().split('\n', 1)[1].strip()
  t = (run / 'tables' / 'TI_runs.tex').read_text()
  assert 'FU8 seeds 1 to 5 (main study), 60 $\\times$ 5 & $\\bullet$ &  & $\\bullet$ &  &  &  \\\\' in t
  assert 'FU8 seeds 6 to 20, 60 $\\times$ 15 & $\\circ$ &  & $\\circ$ &  &  &  \\\\' in t
  assert 'Contrast & Top-1 flip (\\%) & Success flip (\\%) & Flips that matter (\\%) \\\\' in \
      (run / 'tables' / 'TS_fu22.tex').read_text()
  assert 'with 95\\% intervals where defined' in note('TS_returned')
  assert 'top-1 flip and the success flip, in \\%' in note('TS_rules_rounded')
  assert 'targets and predictions with a successful sample' in note('TS_best25')
  for n in ('TS_fu13_df', 'TS_fu14_success', 'TS_best25', 'TS_returned', 'TS_rules_rounded'):
    assert 'per seed' not in note(n) and len(note(n).split()) <= 43, n


@needs_main
def test_ts_provisioning(run):
  p = pd.read_csv(run / 'tables' / 'TS_provisioning.csv', dtype=str).fillna('').set_index(['label', 'arm'])
  assert p.loc[('seeds', 'V5x'), 'provisioning'] == 'Spot 2, on demand 3'
  assert p.loc[('large', 'Gl'), 'provisioning'] == 'Spot 22, on demand 17'
  assert p.loc[('sw', 'V6s'), 'provisioning'] == 'Flex-start' and p.loc[('main', 'G'), 'provisioning'] == 'on demand'
  assert p.loc[('main', 'V5'), 'zones or regions'] == 'europe-west4-b' and p.loc[('main', 'V5'), 'machine type'] == \
      'n2d-48-24-v5lite-tpu'
  assert p.loc[('h100', 'H'), 'zones or regions'] == 'us-central1-a, us-central1-b'
  a = p.loc[('all', '')]
  assert (a.sessions, a.processes) == ('288', '13499') and a.provisioning == 'on demand 143, Spot 134, Flex-start 11'
  assert a['zones or regions'] == '9 regions, 20 zones'
  arms = p.drop(index=[('all', ''), ('feat', 'hosts')])
  assert len(arms) == len(isc.LEDGER_ARMS) and arms.processes.astype(int).sum() == 13499
  t = (run / 'tables' / 'TS_provisioning.tex').read_text()
  assert '\\emph{seeds: FU8}' in t and '13\\,499' in t
  assert '\\newcommand{\\capTabProvisioning}' in (run / 'captions.tex').read_text()


# ---- post hoc tables (added 2026-11-09)

@needs_main
def test_overall_top1_embed_summary_and_rmsd_counts(run):
  o = pd.read_csv(run / 'tables' / 'overall_top1.csv').set_index('contrast')
  assert o.loc['HW(V5,V6)', 'overall top-1 differs (targets)'] == 16       # main_q1.md section 0
  assert (o.targets == 60).all()
  assert o.loc['RC(V5)', 'overall top-1 differs (targets)'] == 0 and o.loc['RC(V6)', 'overall top-1 differs (targets)'] == 0
  assert (o['success a (targets)'].loc[['HW(V5,V6)', 'RC(V5)']] == 45).all()     # V5 75.0% of 60 (main_q1.md)
  e = pd.read_csv(run / 'tables' / 'embed_summary.csv').set_index(['pair', 'embedding'])
  for pair, lo, hi in (('V5 r1 - V6 r1', '0.0027', '0.0056'), ('V6 r1 - G r1', '0.0031', '0.0058'),
                       ('G r1 - G r2', '0.0026', '0.0033')):
    r = e.loc[(pair, 'single')]
    assert (f'{r["rel_l2 min"]:.4f}', f'{r["rel_l2 max"]:.4f}') == (lo, hi), pair
  assert e.loc[('G r1 - G r2', 'single'), 'not bit-identical'] == 6
  q = pd.read_csv(run / 'tables' / 'fig3_rmsd_quantiles.csv').set_index('contrast')
  pairs = pd.read_csv(MAIN / isc.MAINV2 / 'contrasts' / 'pairs_sample.csv', usecols=['contrast', 'm4_ligand_rmsd'])
  for c in q.index:
    x = pairs[pairs.contrast == c].m4_ligand_rmsd.dropna()
    assert q.loc[c, 'at_least_1A'] == (x >= 1).sum() and q.loc[c, 'at_least_2A'] == (x >= 2).sum()


@needs_main
def test_perturbation_figure_and_table_iii(run):
  """Task of 2026-11-10: Fig. 4 is the perturbation-to-margin model (A1); Table III has A and H rows and one memory
  metric (A3)."""
  f = pd.read_csv(run / 'tables' / 'fig4_perturbation.csv').set_index('contrast')
  src = pd.read_csv(MAIN / isc.EXPL / 'c_perturbation.csv').set_index('contrast')
  five = pd.read_csv(MAIN / isc.PREC5_EXPL / 'exploratory_c.csv').set_index('contrast')
  assert sorted(f.index) == sorted(src.index) and len(f) == 9 and sorted(five.index) == sorted(isc.PERT_FIVE)
  assert (f.n_seed_pairs == 300).all()
  src = pd.concat([src.drop(index=isc.PERT_FIVE), five])    # row of 2026-11-10: five seeds for the precision contrasts
  for c in f.index:
    assert f.loc[c, 'observed_flip_rate'] == src.loc[c, 'observed_flip_rate']
    assert f.loc[c, 'delta_over_mu'] == src.loc[c, 'delta_over_mu']
  t3 = pd.read_csv(run / 'tables' / 'TIII_q2.csv', dtype=str)
  assert list(t3.arm) == ['V5', 'V6', 'G', 'GT', 'A', 'H']
  cost = pd.read_csv(MAIN / isc.MAINV2 / 'cost' / 'cost_summary.csv')
  g = cost[(cost.platform == 'G') & (cost.bucket == 1024) & (cost.cache == 'fresh')].iloc[0]
  row = t3[t3.arm == 'G'].iloc[0]
  assert row['compile 1024 (s)'] == f'{g.median_compile_s:.0f}' and row['USD fresh'] == isc.usd3(g.median_usd_per_structure_standard)
  mem = pd.read_csv(MAIN / isc.MAINV2 / 'cost' / 'memory.csv')
  v5 = mem[(mem.platform == 'V5') & (mem.bucket == 1024)].iloc[0]
  assert t3[t3.arm == 'V5'].iloc[0]['memory 1024 (GiB)'] == isc.sig3(v5.compiled_peak_plus_args_gib)
  assert 'capFigPerturbation' in (run / 'captions.tex').read_text()
  # Options round of 2026-11-19: the appendix figure and the supplement's copy share a short caption; the key of the
  # numbered points is drawn in the figure, not written in the caption
  caps = (run / 'captions.tex').read_text()
  app = caps.split('\\newcommand{\\capFigPerturbationApp}')[1].split('\n')[0]
  sup = caps.split('\\newcommand{\\capFigPerturbation}')[1].split('\n')[0]
  # round 4 of 2026-12-09 (CAPS1): the supplement's caption is short, and Analysis (c) names the dashed line
  assert 'dashed line' not in sup and 'seeds 3 to 5 from Follow-up 12' in sup and 'nine contrasts' in sup
  # ISC round 8 of 2026-12-17: the caption of the body figure names the points with seeds from Follow-up 12
  assert 'Points 4, 6, and 7 take seeds 3 to 5 from Follow-up 12' in app and 'numbered' not in app
  assert set(isc.PERT_KEY) == set(isc.PERT_HW + isc.PERT_ONE)


@needs_main
def test_ts_fu03_s11_follows_results_csv(run):
  """v2i of 2026-11-26 (A6): the section 11 reading of follow-up 3 (label fu03_a6), every cell from results.csv, the
  plan and post hoc labels as results.csv gives them, the guarded readings, and the Follow-up 3 row of Table S8."""
  res = pd.read_csv(MAIN / isc.FU03_A6 / 'results.csv')
  t = pd.read_csv(run / 'tables' / 'TS_fu03_s11.csv', dtype=str)
  assert list(t.Row.drop_duplicates()) == [rid for rid, _ in isc.FU03_A6_ROWS]
  for rid, name in isc.FU03_A6_ROWS:
    g = res[res.id == rid].set_index('statistic')
    assert name.endswith(f'({g.label.iloc[0]})')
    d = t[(t.Row == rid) & (t.Line == 'difference (points)')].iloc[0]
    r = t[(t.Row == rid) & (t.Line == 'reading')].iloc[0]
    for k, lab in isc.STAT3:
      assert d[lab] == isc.diff_ci(g.loc[k]) and r[lab] == isc.FU03_A6_READ[g.loc[k, 'reading']]
  p1 = t[(t.Row == 'P1') & (t.Line == 'difference (points)')].iloc[0]
  assert p1['Top-1 flip'] == '+20.8 [13.3, 29.2]' and p1['Flips that matter'] == '+1.7 [0.0, 4.2]'
  hb1 = t[(t.Row == 'Hb1') & (t.Line == 'difference (points)')].iloc[0]
  assert hb1['Top-1 flip'] == '+10.8 [2.5, 19.7]' and hb1['Success flip'] == '+2.8 [-0.7, 6.8]'
  note = (run / 'tables' / 'TS_fu03_s11_note.tex').read_text()
  assert 'Platform and precision are readings of the section 11 rule' in note
  assert '27 November' not in note
  assert '\\newcommand{\\capTabSFuThreeSecEleven}' in (run / 'captions.tex').read_text()
  s8 = pd.read_csv(run / 'tables' / 'TIV_followups.csv', dtype=str).set_index('FU')
  assert 'was not computed' not in s8.loc['3', 'reading']
  assert 'v6e highest vs A100 highest, platform (top-1); A100 highest vs Xeon, precision (top-1)' in s8.loc['3', 'reading']
  assert 'was not computed' not in (run / 'tables' / 'TIV_followups_note.tex').read_text()


@needs_main
def test_v2j_notes_follow_the_general_rules(run):
  """v2j of 2026-11-27: Lorenzo's row 6 in the Table II note, and "times as long" instead of "times the time" in every
  generated note and caption."""
  t2 = (run / 'tables' / 'TII_headline_note.tex').read_text()
  # round 4 of 2026-12-09: the note is description only; the indented rows say what they subtract
  # ISC round 14 of 2026-12-20: no apposition; the row label names the L4
  assert 'Indented rows subtract recompilation on their targets with seeds 1 to 5.' in t2
  assert 'Its top-1 rate' not in t2
  texts = [p.read_text() for p in sorted((run / 'tables').glob('*_note.tex'))] + [(run / 'captions.tex').read_text()]
  assert not any('times the time' in x or 'times that of' in x for x in texts)
  assert 'times as long' not in (run / 'tables' / 'TS_fu18_note.tex').read_text()     # round 4: the cost moved to the text
  assert 'times as long' not in (run / 'tables' / 'TS_fu20_note.tex').read_text()


@needs_main
def test_v2m_post_hoc_tables(run):
  """v2m of 2026-11-27 (external reviewers): the main output at five seeds with the float32 trunk, the tie rule on the
  targets of follow-up 11, and the bfloat16 range of Table IV over the same 10 pairs as the float32 range."""
  m = pd.read_csv(run / 'tables' / 'TS_mainout.csv', dtype=str)
  assert len(m) == 10 and m['float32: success differs'].str.startswith('0 ').all()
  assert set(m['float32: output differs'].str.split(' ').str[0]) == {'0', '1'}
  t = pd.read_csv(run / 'tables' / 'TS_ties11.csv', dtype=str)
  assert len(t) == 6 and '1.9 [0.6, 3.3]' in set(t['Top-1 flip, t = 0.001'])
  r = (run / 'tables' / 'TIII_repro.tex').read_text()
  # round 4 of 2026-12-09: the primary pair in its own row, the range over the 10 pairs below it, and the flag time of
  # the A100 and the H100 as a range over input sizes
  # ISC round 31 of 2026-12-22 (reading notes, Table IV): "base" in two columns, and the marks outside the cell width
  assert 'v6e vs L4 & 20.7 &  & 21.0 &' in r and 'All 10 pairs & 12.0 & --23.3 &' in r
  assert '1.10--1.18\\rlap{*} & ' in r and '1.10--1.27\\rlap{*} & ' in r
  # 2026-12-17: n/a where the measure does not apply, and a mark on the post hoc values of detpairs (ISC round 10 of
  # 2026-12-19: the double dagger, because the dagger of Fig. 1 marks an arm that ran once)
  c = pd.read_csv(run / 'tables' / 'TIII_repro.csv', dtype=str, keep_default_na=False).set_index('Platform')
  assert (c.d_rc['H100 vs A100'], c.x_rc['H100 vs A100']) == ('20.7 (16.0\u2021)', '20.0\u2021')
  assert (c.d_rc['L4 vs A100'], c.x_rc['L4 vs A100']) == ('12.0 (14.0\u2021)', '6.0\u2021')
  r = (run / 'tables' / 'TIII_repro.tex').read_text()
  assert '\\textsuperscript{\\ddag}' in r and '\\textsuperscript{\\dag}' not in r
  note = (run / 'tables' / 'TIII_repro_note.tex').read_text()
  assert '\\textsuperscript{\\ddag} (post hoc)' in note and 'per-platform ratios to base medians' in note
  assert list(c.index[c.x_rc == 'n/a']) == ['v5e', 'v6e', 'v5e vs v6e', 'All 10 pairs']   # the CSV keeps n/a
  assert (c.iloc[-5:][['x_t', 'f_t', 'f_m']] == 'n/a').all().all()
  d = pd.read_csv(run / 'tables' / 'TS_detpairs.csv', dtype=str)
  assert len(d) == 12 and list(d[d.Line == 'rate (%)']['Top-1 flip'].str.split(' ').str[0]) == [
      '20.0', '6.0', '22.0', '16.0', '14.0', '16.0']
  # 2026-12-17: the rows of Table I follow the devices
  arms = pd.read_csv(run / 'tables' / 'TI_arms.csv', dtype=str)
  assert list(arms.arm) == ['V5', 'V6', 'V6h', 'G', 'GT', 'Gd', 'Gh', 'A', 'AT', 'Ah', 'H', 'C']
  caps = (run / 'captions.tex').read_text()
  assert '\\newcommand{\\capTabSMainOut}' in caps and '\\newcommand{\\capTabSTiesEleven}' in caps


def test_align_functions():
  """ISC round 31 of 2026-12-22 (reading notes, Tables IV and V): invisible digits and marks outside the cell width.
  A cell that a function does not describe stays as it is."""
  assert isc.pad_decimals(['0.0981', '0.124', '0', '', '1.5*']) == ['0.0981', '0.124\\phantom{0}', '0', '', '1.5*']
  assert isc.pad_decimals(['0.12', '3']) == ['0.12', '3']
  assert isc.pad_decimals(['0.0981', '1.0']) == ['0.0981', '1.0' + '\\phantom{000}']
  assert isc.pad_integers(['21.0', '6.0*', '', '--23.3']) == ['21.0', '\\phantom{0}6.0*', '', '--23.3']
  assert isc.pad_integers(['(16.0)', '(8.0*)']) == ['(16.0)', '\\phantom{0}(8.0*)']
  dag = '\\textsuperscript{\\ddag}'
  assert isc.hang_marks(['0.0*', f'6.0{dag}', '1.0', '(8.0*)', '']) == [
      '0.0\\rlap{*}', f'6.0\\rlap{{{dag}}}', '1.0', '(8.0*)', '']
  assert isc.hang_ranges(['0.3--2.0', '0.3', '']) == ['0.3\\rlap{--2.0}', '0.3', '']


@needs_main
def test_numbers_of_tables_iv_and_v_in_line(run):
  """ISC round 31 of 2026-12-22 (reading notes, Tables IV and V): without the invisible digits and the \\rlap boxes, the
  LaTeX cells print the cells of the CSV twins. In Table IV every mark at the end of a cell hangs outside its width, the
  first number of a range is in line, and the heads "base", "flip", and "time" are centered. In Table V every cost has
  its decimal point at the same distance from the right edge of the column."""
  def rows(n):
    t = (run / 'tables' / f'{n}.tex').read_text()
    return t, [[c.strip() for c in x[:-len(' \\\\')].split(' & ')] for x in t.split('\\midrule\n')[1].splitlines()
               if x.endswith(' \\\\') and not x.startswith('\\multicolumn')]

  def printed(c):
    c = re.sub(r'\\phantom\{0+\}', '', c).replace('\\textsuperscript{\\ddag}', '\u2021')
    return re.sub(r'\\rlap\{([^{}]*)\}', r'\1', c)
  t, r = rows('TIII_repro')
  assert '\\begin{tabular}{@{}lr@{}lcc@{' in t and '\\resizebox' not in t
  assert '\\multicolumn{2}{c}{base}' in t and 'platform & \\multicolumn{2}{c}{flip (\\%)} & flip (\\%) & time & ' in t
  c = pd.read_csv(run / 'tables' / 'TIII_repro.csv', dtype=str, keep_default_na=False).replace('n/a', '')
  got = [[printed(v) for v in (x[0], x[1] + x[2].replace('\\ ', ' '), *x[3:])] for x in r]
  assert got == c.values.tolist() and len(got) == 10
  for x in r:
    assert re.fullmatch(r'\d+\.\d', x[1]), x                              # "base": the number alone in its column
    assert re.fullmatch(r'(\\ (\\phantom\{0\})?\(\d+\.\d.*\)|--\d+\.\d)?', x[2]), x
    for v in x[3:]:
      assert not re.search(r'(?<!\{)(\*|\\textsuperscript\{\\ddag\})$', v), x
    assert re.fullmatch(r'\d\.\d(\\rlap\{(\*|--\d\.\d)\})?', x[5]), x
  _, r = rows('TIII_q2_body')
  c = pd.read_csv(run / 'tables' / 'TIII_q2_body.csv', dtype=str)
  assert [printed(x[2]) for x in r] == list(c['cost (USD)'])
  assert {len(re.sub(r'\\phantom\{(0+)\}', r'\1', x[2]).split('.')[1]) for x in r} == {4}


def test_fu28_tables(run):
  """v3 of 2026-12-06: follow-up 28 (pyv). The L4 arm is read by rule e1 in the registered words, the A100 arm ran
  (completion row of 2026-12-06) but is not read yet, and the runs table adds the row of follow-up 28 after the total of
  follow-ups 22 to 27, with the spend as the completion rows print it."""
  t = pd.read_csv(run / 'tables' / 'TS_fu28.csv', dtype=str)
  l4 = t[t.Arm == 'L4 Triton deterministic'].iloc[0]
  assert l4['Reference recompiled (rule 0)'] == '300 of 300' and l4['Identical to the reference'] == '300 of 300'
  assert l4['Top-1 flip'] == '0 of 300 (bound 4.9%)' and l4['Targets with a change'] == '0 of 60 (bound 4.9%)'
  assert l4.Reading == 'the Python patch release did not change the output on the L4'
  a = t[t.Arm == 'A100 Triton deterministic'].iloc[0]
  # ISC round 7 of 2026-12-12: part B ran, and the A100 arm is read by rule 2, with the attribution of the analysis row
  assert (a['Reference recompiled (rule 0)'], a['Identical to the reference'], a['Top-1 flip'],
          a['Targets with a change']) == ('300 of 300', '286 of 300', '0.7 [0.0, 1.7]', '11 of 60 (bound 28.5%)')
  assert a.Reading == isc.FU28_READ_A100
  note = (run / 'tables' / 'TS_fu28_note.tex').read_text()
  # round 4 of 2026-12-09: the cost ratios moved from the note to the text of the supplement
  assert 'times' not in note and 'Bound is the exact one-sided 95' in note
  r = pd.read_csv(run / 'tables' / 'TS_fu22_27_runs.csv', dtype=str)
  # ISC round 9 of 2026-12-19: the rows of follow-ups 29 to 33 and their total follow (test_fu29_33_summary_tables)
  assert list(r.FU)[:8] == ['22', '23', '24', '25', '26', '27', '22 to 27', '28']
  tot = r[r.FU == '22 to 27'].iloc[0]
  # ISC round 7 of 2026-12-12: with part B (8 sessions, 600 processes, 144.59 USD)
  assert (tot.Sessions, tot['AlphaFold 3 processes'], tot['Spend (USD)']) == ('146', '2858', '358.66')
  f22 = r[r.FU == '22'].iloc[0]
  assert (f22.Sessions, f22['AlphaFold 3 processes'], f22['Spend (USD)']) == ('32', '1200', '183.19')
  f28 = r[r.FU == '28'].iloc[0]
  assert (f28.Sessions, f28['AlphaFold 3 processes'], f28['Spend (USD)'], f28['Cap (USD)']) == ('16', '600', '92.20', '145')
  iv = pd.read_csv(run / 'tables' / 'TIV_followups.csv', dtype=str)
  row = iv[iv.iloc[:, 0] == '28'].iloc[0]
  assert 'L4: the Python patch release did not change the output on the L4' in row.iloc[-1]
  assert row.iloc[-1].endswith(f'; A100: {isc.FU28_READ_A100}')
  # round 4 of 2026-12-09 (CAPS5): the notes of the Follow-up 22 and 28 tables are description only; the deviation of
  # 8 December 2026 and the placeholders of part B stay in the text of the two supplement sections
  n22 = (run / 'tables' / 'TS_fu22_note.tex').read_text()
  assert 'placeholder' not in note and 'placeholder' not in n22 and 'December' not in note + n22
  # ISC round 7 of 2026-12-12: no placeholder of part B is left, and the A100 results are in the text. The text of the
  # supplement is on arXiv and not in the public repository: without it, only the tables are checked
  body = REPO / 'paper' / 'sections' / 'supplement_body.tex'
  if body.exists():
    sup = body.read_text()
    assert '\\placeholder{' not in sup and 'Python install of the day' in sup
  row22 = iv[iv.iloc[:, 0] == '22'].iloc[0]
  assert row22.iloc[1] == "XLA's deterministic flag with Triton attention on the L4 and on the A100"
  assert row22.iloc[-1].endswith('; A100: recompilation bit-identical with the deterministic flag and Triton attention; '
                                 'reduced with the flag, also for success and flips that matter')
  t22 = pd.read_csv(run / 'tables' / 'TS_fu22.csv', dtype=str).set_index('Contrast')
  assert t22.loc['L4 Triton deterministic vs A100 Triton deterministic', 'Top-1 flip'] == '11.0 [7.7, 14.7]'
  assert t22.loc['Recompile, A100 Triton deterministic minus recompile, A100 Triton', 'Top-1 flip'] == '-12.3 [-16.3, -8.3]'
  tb = pd.read_csv(run / 'tables' / 'T_beyond.csv', dtype=str)
  assert tb.iloc[-1].tolist() == ['22', 'L4 Triton vs A100 Triton, flag', '11.0 [7.7, 14.7]', '= rate']
  caps = (run / 'captions.tex').read_text()
  assert '\\newcommand{\\capTabSFuTwentyEight}{Follow-up 28: the Python patch release on the GPUs}' in caps
  assert '\\newcommand{\\capTabSFuTwentyTwoRuns}{Follow-ups 22 to 33: sessions, processes, and spend}' in caps   # ISC round 9


def _fu28_main(root, atp_read, atp_row):
  """A synthetic main checkout with the files fu28_table reads: the analysis of 2026-12-05 (A100 not run), or a full
  analysis that reads the A100 arm, and a plan with or without the completion row of ATp."""
  d = root / isc.PYV
  d.mkdir(parents=True)
  ident = [('rule e0: GTd r2 against GTd r1 (follow-up 22)', 'GTd r2 against GTd r1', '300/300 identical, 0 differ, 0 lack files',
            'recompilation bit-identical', 300, 300, 'GTp', 'e0', ''),
           ('rule e1: GTp against GTd r1 (light-fetch files)', 'GTp r1 against GTd r1', '300/300 identical, 0 differ, 0 lack files',
            'recompilation bit-identical', 300, 300, 'GTp', 'e1', isc.FU28_READ_L4)]
  if atp_read:
    ident += [('rule e0: ATd r2 against ATd r1 (follow-up 22)', 'ATd r2 against ATd r1', '300/300 identical, 0 differ, 0 lack files',
               'recompilation bit-identical', 300, 300, 'ATp', 'e0', ''),
              ('rule e1: ATp against ATd r1 (light-fetch files)', 'ATp r1 against ATd r1', '298/300 identical, 2 differ, 0 lack files',
               'not bit-identical', 298, 300, 'ATp', 'e1', isc.FU28_REPORT_A100 + ': 2 of 300 (target, seed) differ or lack files')]
  else:
    ident += [('rule e0: ATd r2 against ATd r1 (follow-up 22)', 'ATd r2 against ATd r1', 'not run', 'not run', 0, 0, 'ATp', 'e0', ''),
              ('rule e1: ATp against ATd r1 (light-fetch files)', 'ATp r1 against ATd r1', 'not run', 'not run', 0, 0, 'ATp', 'e1',
               'ATp: not run')]
  pd.DataFrame(ident, columns=['check', 'condition', 'value', 'detail', 'identical', 'units', 'arm', 'rule', 'reading']
               ).to_csv(d / 'identity.csv', index=False)
  con = [('PY(GTd)', s, 300 if s.startswith('flip') else 1500, 60, 1.0 if s == 'bit_identical_fraction' else 0.0,
          1.0 if s == 'bit_identical_fraction' else 0.0, 1.0 if s == 'bit_identical_fraction' else 0.0)
         for s in ('flip_top1', 'flip_success', 'flip_matters', 'bit_identical_fraction')]
  if atp_read:
    con.append(('PY(ATd)', 'flip_top1', 300, 60, 0.0033, 0.0, 0.01))
  pd.DataFrame(con, columns=['contrast', 'statistic', 'n', 'n_targets', 'estimate', 'ci_low', 'ci_high']
               ).to_csv(d / 'contrasts.csv', index=False)
  b = [('GTp', 60, 0, isc.ub0(60), '')] + ([('ATp', 60, 1, 0.0776, '7ABC')] if atp_read else [])
  pd.DataFrame(b, columns=['arm', 'n_targets', 'targets_with_a_change', 'upper_bound_95_one_sided', 'targets_changed']
               ).to_csv(d / 'bound.csv', index=False)
  pd.DataFrame([('GTp', 'GTd', 'all', 0.999, 1.003, 1.0)],
               columns=['new', 'reference', 'bucket', 'wall_ratio', 'compile_ratio', 'compiled_memory_ratio']
               ).to_csv(d / 'cost.csv', index=False)
  pd.DataFrame([('GTd', '0.13.12', '3.12.16', 20261201, ''), ('GTp', '0.13.0', '3.12.15', 20261009, '2026-12-03T17:00:00Z')],
               columns=['condition', 'uv', 'cpython', 'cpython_build', 'pi_exclude_newer']).to_csv(d / 'python.csv', index=False)
  (d / 'report.md').write_text(f'- GTp: **{isc.FU28_READ_L4}**.\n- ATp: **' +
                               (isc.FU28_REPORT_A100 + ': 2 of 300 (target, seed) differ or lack files' if atp_read
                                else 'ATp: not run') + '**.\n')
  # ISC version of 2026-12-08: fu28_table reads whether part B of follow-up 22 ran from follow-up 22's identity.csv
  t = root / isc.TDT
  t.mkdir(parents=True)
  atd = ('300/300 identical, 0 differ, 0 lack files', 'recompilation bit-identical', 300, 300) if atp_read else \
        ('not run', 'not run', 0, 0)
  pd.DataFrame([('rule e1: GTd r2 against r1 (light-fetch files)', 'GTd r2 against GTd r1',
                 '300/300 identical, 0 differ, 0 lack files', 'recompilation bit-identical', 300, 300, ''),
                ('rule e1: ATd r2 against r1 (light-fetch files)', 'ATd r2 against ATd r1', *atd, '')],
               columns=['check', 'condition', 'value', 'detail', 'identical', 'units', 'reading']).to_csv(t / 'identity.csv', index=False)
  (root / 'notes').mkdir()
  (root / isc.PLAN).write_text(('| 2026-12-06 | Follow-up 28 (label `pyv`), ATp complete. No run was dropped. |\n'
                                if atp_row else '| 2026-12-05 | other |\n') +
                               # ISC round 7 of 2026-12-12: the analysis row that attributes the change on the A100
                               ('| 2026-12-12 | Follow-up 28 (label `pyv`), analysis of GTp and ATp: the change is '
                                f'{isc.FU28_ROW_A100}. |\n' if atp_read else ''))


@pytest.mark.parametrize('atp_read,atp_row,want', [(False, True, 'not read yet'), (False, False, 'not run'),
                                                   (True, True, '298 of 300')])
def test_fu28_table_a100_branches(tmp_path, atp_read, atp_row, want):
  """The A100 row of TS_fu28 reads "not read yet" while ATp ran and part B of follow-up 22 has not run (ISC version of
  2026-12-08, second round: part B moved before any of its runs; rule e4 only if PART_B_ABANDONED), "not run" without the
  completion row of ATp, and fills in from the same files once a full analysis reads ATp (point PYV at it)."""
  main = tmp_path / 'main'
  _fu28_main(main, atp_read, atp_row)
  out = tmp_path / 'out'
  isc.fu28_table(out, main)
  t = pd.read_csv(out / 'tables' / 'TS_fu28.csv', dtype=str)
  a = t[t.Arm == 'A100 Triton deterministic'].iloc[0]
  assert a['Identical to the reference'] == want
  assert t[t.Arm == 'L4 Triton deterministic'].iloc[0].Reading == isc.FU28_READ_L4
  row = isc.FU28_ROWS['28']
  if atp_read:
    assert a['Top-1 flip'] == '0.3 [0.0, 1.0]' and a['Targets with a change'] == '1 of 60 (bound 7.8%)'
    assert row[4].endswith(f'; A100: {isc.FU28_READ_A100}') and 'A100: 298 of 300 identical' in row[3]
    assert a.Reading == isc.FU28_READ_A100 and 'patch release alone' not in a.Reading
    assert 'has not been computed' not in (out / 'tables' / 'TS_fu28_note.tex').read_text()
  else:
    assert row[4].endswith('(waits for part B of Follow-up 22)' if atp_row else '; A100: not run')


def test_fu28_table_part_b_abandoned(tmp_path, monkeypatch):
  """Rule e4 of follow-up 28: once a row records that part B of follow-up 22 will not run (PART_B_ABANDONED), the A100
  row of TS_fu28 reads "no reference", and the note gives the registered rule without the moved dates."""
  monkeypatch.setattr(isc, 'PART_B_ABANDONED', True)
  main = tmp_path / 'main'
  _fu28_main(main, False, True)
  out = tmp_path / 'out'
  isc.fu28_table(out, main)
  t = pd.read_csv(out / 'tables' / 'TS_fu28.csv', dtype=str)
  a = t[t.Arm == 'A100 Triton deterministic'].iloc[0]
  assert a['Identical to the reference'] == 'no reference' and a.Reading.startswith('no reading, because')
  assert isc.FU28_ROWS['28'][4].endswith('(part B of Follow-up 22 did not run)')
  note = (out / 'tables' / 'TS_fu28_note.tex').read_text()
  assert 'the A100 arm is reported without a reading' in note and 'placeholder' not in note


# ---- ISC round 9 of 2026-12-19: follow-ups 29 to 33 (labels pyh, rcd, cch, f32c, mlf)

@needs_main
def test_fu29_tables(run):
  """Follow-up 29 (pyh). Both arms are read by rule e1 in the registered words, the A100 with xla attention, with 0 of
  10 targets changed and the bound of 25.9%, and the follow-ups table carries its row."""
  t = pd.read_csv(run / 'tables' / 'TS_fu29.csv', dtype=str)
  assert list(t.Arm) == ['H100 deterministic', 'A100 deterministic']
  for _, r in t.iterrows():
    assert (r['Reference recompiled (rule 0)'], r['Identical to the reference'], r['Top-1 flip'],
            r['Targets with a change']) == ('50 of 50', '50 of 50', '0 of 50 (bound 25.9%)', '0 of 10 (bound 25.9%)')
  assert list(t.Reading) == ['the Python patch release did not change the output on the H100',
                             'the Python patch release did not change the output on the A100 with xla attention']
  note = (run / 'tables' / 'TS_fu29_note.tex').read_text()
  assert 'Follow-up 14 (\\texttt{xla} attention)' in note and 'Bound is the exact one-sided 95' in note
  caps = (run / 'captions.tex').read_text()
  assert ('\\newcommand{\\capTabSFuTwentyNine}{Follow-up 29: the Python patch release on the H100 and on the A100 with '
          '\\texttt{xla} attention}') in caps
  iv = pd.read_csv(run / 'tables' / 'TIV_followups.csv', dtype=str)
  row = iv[iv.iloc[:, 0] == '29'].iloc[0]
  assert row.iloc[-1] == f'H100: {isc.FU29_READ["Hdp"]}; A100: {isc.FU29_READ["Adp"]}; {isc.FU29_STANDS}'


def _fu29_main(root, adp_identical=50):
  """A synthetic main checkout with the files fu29_table reads: the analysis of follow-up 29 with every check passed,
  and the A100 arm identical to its reference in adp_identical of 50 predictions."""
  d = root / isc.PYH
  d.mkdir(parents=True)
  ident, con, bound, cost, chk = [], [], [], [], []
  rep = ['Completeness: 30 of 30 planned (condition, repetition, seed) cells complete.']
  for arm, ref, _, contrast, mt in isc.FU29_ARMS:
    n1 = adp_identical if arm == 'Adp' else 50
    words = isc.FU29_REPORT[arm] if n1 == 50 else f'{50 - n1} of 50 (target, seed) differ'
    ident += [(f'rule e0: {ref} r2 against {ref} r1 (follow-up 14)', f'{ref} r2 against {ref} r1',
               '50/50 identical, 0 differ, 0 lack files', 'recompilation bit-identical', 50, 50, arm, 'e0', ''),
              (f'rule e1: {arm} against {ref} r1 (light-fetch files)', f'{arm} r1 against {ref} r1',
               f'{n1}/50 identical, {50 - n1} differ, 0 lack files',
               'recompilation bit-identical' if n1 == 50 else 'not bit-identical', n1, 50, arm, 'e1', words)]
    rep.append(f'- {arm}: **{words}**.')
    con += [(contrast, s, 50, 10, 0.0, 0.0, 0.0) for s in isc.FU29_STATS] + \
           [(contrast, 'bit_identical_fraction', 250, 10, 1.0, 1.0, 1.0)]
    bound.append((arm, 10, 0 if n1 == 50 else 1, isc.ub0(10) if n1 == 50 else 0.3942, '' if n1 == 50 else '7ABC'))
    cost.append((arm, ref, 'all', *((1.0248, 0.9913) if arm == 'Hdp' else (0.9892, 1.0045)), 1.0))
    chk += [('1 every process exits 0 or its failure is recorded', arm, '50/50 exit 0; 0 failed with a recorded cause', 'pass'),
            ("2b the machine type is the reference arm's", arm, mt, 'pass'),
            ("4d stack of every session against the reference arm's r1 sessions", arm,
             '5 sessions against 5 reference sessions', 'reported, differs in python: 3.12.15 (reference 3.12.16)')]
  pd.DataFrame(ident, columns=['check', 'condition', 'value', 'detail', 'identical', 'units', 'arm', 'rule', 'reading']
               ).to_csv(d / 'identity.csv', index=False)
  pd.DataFrame(con, columns=['contrast', 'statistic', 'n', 'n_targets', 'estimate', 'ci_low', 'ci_high']
               ).to_csv(d / 'contrasts.csv', index=False)
  pd.DataFrame(bound, columns=['arm', 'n_targets', 'targets_with_a_change', 'upper_bound_95_one_sided', 'targets_changed']
               ).to_csv(d / 'bound.csv', index=False)
  pd.DataFrame(cost, columns=['new', 'reference', 'bucket', 'wall_ratio', 'compile_ratio', 'compiled_memory_ratio']
               ).to_csv(d / 'cost.csv', index=False)
  pd.DataFrame(chk, columns=['check', 'condition', 'value', 'detail']).to_csv(d / 'checks.csv', index=False)
  pd.DataFrame([(c, *isc.FU29_PYTHON[c], isc.FU29_EXCLUDE_NEWER if c.endswith('p') else '')
                for c in isc.FU29_PYTHON for _ in range(5)],
               columns=['condition', 'uv', 'cpython', 'cpython_build', 'pi_exclude_newer']).to_csv(d / 'python.csv', index=False)
  (d / 'report.md').write_text('\n'.join(rep) + '\n')


def test_fu29_table_reads_both_arms_and_stops_on_a_change(tmp_path):
  """TS_fu29 prints rule e1 in the registered words, the A100 with xla attention, and the row of the follow-ups table;
  a changed prediction stops the generator, because the text states 50 of 50."""
  main, out = tmp_path / 'main', tmp_path / 'out'
  _fu29_main(main)
  isc.fu29_table(out, main)
  t = pd.read_csv(out / 'tables' / 'TS_fu29.csv', dtype=str)
  assert list(t.Arm) == ['H100 deterministic', 'A100 deterministic']
  assert set(t['Top-1 flip']) == {'0 of 50 (bound 25.9%)'} and set(t['Targets with a change']) == {'0 of 10 (bound 25.9%)'}
  assert list(t.Reading) == [isc.FU29_READ['Hdp'], isc.FU29_READ['Adp']]
  assert t.Reading.iloc[1].endswith('on the A100 with xla attention')
  assert isc.FU29_33_ROWS['29'][4] == f'H100: {isc.FU29_READ["Hdp"]}; A100: {isc.FU29_READ["Adp"]}; {isc.FU29_STANDS}'
  note = (out / 'tables' / 'TS_fu29_note.tex').read_text()
  assert 'Follow-up 14 (\\texttt{xla} attention)' in note and len(note.splitlines()[1].split()) <= 43
  changed = tmp_path / 'changed'
  _fu29_main(changed, adp_identical=49)
  with pytest.raises(SystemExit):
    isc.fu29_table(tmp_path / 'out2', changed)


FU30_FILES = ('report.md', 'checks.csv', 'identity.csv', 'bound.csv', 'main_output.csv', 'rates.csv', 'extra.csv',
              'registered.csv', 'd_t.csv')


def _fu30_main(root):
  """A copy of the files fu30_table reads: follow-up 30's analysis and follow-up 17's part_b.csv."""
  (root / isc.RCD).mkdir(parents=True)
  for f in FU30_FILES:
    shutil.copy(MAIN / isc.RCD / f, root / isc.RCD / f)
  (root / isc.DTP).mkdir(parents=True)
  shutil.copy(MAIN / isc.DTP / 'part_b.csv', root / isc.DTP / 'part_b.csv')


def _check_fu30(out):
  v = pd.read_csv(out / 'tables' / 'TS_fu30.csv', dtype=str).values.tolist()
  assert v[0] == ['Recompile, H100 (new VMs, Follow-up 30)', '5.7 [3.3, 8.3]', '0.7 [0.0, 1.7]', '0.7 [0.0, 1.7]']
  assert v[1] == ['Recompile, L4 (same VM, Follow-up 17)', '4.3 [2.0, 7.0]', '0.7 [0.0, 1.7]', '0.7 [0.0, 1.7]']
  assert v[3] == ['H100 vs A100 minus recompile, H100', '+2.7 [0.0, 5.7]', '0.0 [0.0, 0.0]', '0.0 [0.0, 0.0]']
  assert v[4] == ['D_T, H100 vs A100, recompile H100 measured', '-8.7 [-14.7, -2.7]', '-0.3 [-2.0, 1.3]', '-0.3 [-1.7, 1.0]']
  assert v[5][1:] == ['reduced', 'not reduced', 'not reduced']
  assert v[6] == ['D_T, H100 vs A100, recompile H100 set to 0 (registered)', '-3.0 [-8.7, 3.0]', '+0.3 [-1.7, 2.3]',
                  '+0.3 [-1.3, 2.0]']
  assert v[7][1:] == ['not reduced'] * 3
  assert [r[1] for r in v[8:]] == ['-1.7 [-4.7, 1.3]', '-1.3 [-5.0, 2.0]']
  note = (out / 'tables' / 'TS_fu30_note.tex').read_text()
  assert len(note.splitlines()[1].split()) <= 43 and 'upper bound' not in note


@needs_main
def test_fu30_tables(run):
  """Follow-up 30 (rcd). RC(Hfd) measured on new VMs, D_T of the H100 and the A100 with it beside the registered value
  (the registered reading stands), follow-up 21's X(G) and X(A), and the measured row of TS_fu17_pairs, whose note no
  longer calls the H100 and A100 D_T an upper bound."""
  _check_fu30(run)
  p = pd.read_csv(run / 'tables' / 'TS_fu17_pairs.csv', dtype=str).set_index('Pair, float32 at the default precision')
  # ISC round 10 of 2026-12-19: the registered row says so, and its reading stands
  assert list(p.loc['D_T, H100 vs A100, recompile H100 set to 0 (registered)']) == ['-3.0 [-8.7, 3.0]',
                                                                                    'not reduced (registered, stands)']
  assert list(p.loc['D_T, H100 vs A100, recompile H100 measured (Follow-up 30)']) == ['-8.7 [-14.7, -2.7]',
                                                                                       'reduced (descriptive)']
  assert 'upper bound' not in (run / 'tables' / 'TS_fu17_pairs_note.tex').read_text()
  caps = (run / 'captions.tex').read_text()
  assert '\\newcommand{\\capTabSFuThirty}{Follow-up 30: float32 recompilation on the H100 at the default precision}' in caps


@needs_main
def test_fu30_table_from_copy(tmp_path):
  """The same table from a copy of the files fu30_table reads (no matplotlib, no full run)."""
  main = tmp_path / 'main'
  _fu30_main(main)
  isc.fu30_table(tmp_path / 'out', main)
  _check_fu30(tmp_path / 'out')
  row = isc.FU29_33_ROWS['30']
  assert '5.7 [3.3, 8.3], 18 of 300 identical' in row[3] and '-3.0 [-8.7, 3.0]' in row[3]
  assert 'the registered reading stands' in row[4]


@needs_main
@pytest.mark.parametrize('col,value', [('reading_recomputed', 'not reduced'), ('registered_reading', 'reduced'),
                                       ('registered_estimate', '-0.02')])
def test_fu30_table_stops(tmp_path, col, value):
  """fu30_table stops when the top-1 D_T reads otherwise than the analysis row, or when the registered value differs
  from follow-up 17's part_b.csv."""
  main = tmp_path / 'main'
  _fu30_main(main)
  p = main / isc.RCD / 'd_t.csv'
  d = pd.read_csv(p, dtype=str)
  d.loc[d.statistic == 'flip_top1', col] = value
  d.to_csv(p, index=False)
  with pytest.raises(SystemExit):
    isc.fu30_table(tmp_path / 'out', main)


@needs_main
def test_fu31_table(run):
  """Follow-up 31 (cch). Check 2 in its registered order per arm, the readings of item e in the registered words, and
  the medians that the supplement prints."""
  t = pd.read_csv(run / 'tables' / 'TS_fu31.csv', dtype=str).set_index('Arm and cache')
  assert list(t.index) == ['L4, option alone', 'L4 deterministic, option alone', 'L4, writing VM', 'L4, reading VM',
                           'L4 deterministic, writing VM', 'L4 deterministic, reading VM']
  for a in ('L4, option alone', 'L4 deterministic, option alone'):
    assert (t.loc[a, 'Warm rerun loaded (2b)'], t.loc[a, 'Identical to the first run'], t.loc[a, 'Reading']) == \
        ('0 of 10', 'not read', isc.FU31_READ_A)
  for a in ('L4, reading VM', 'L4 deterministic, reading VM'):
    assert (t.loc[a, 'First run compiled (2a)'], t.loc[a, 'Warm rerun loaded (2b)'], t.loc[a, 'Identical to the first run'],
            t.loc[a, 'Reading']) == ('10 of 10 (writing VM)', '10 of 10', '10 of 10', isc.FU31_READ_B)
  assert t.loc['L4, option alone', 'Compile, warm / first (s)'] == '59.0 / 63.1'
  assert t.loc['L4, reading VM', 'Compile, warm / first (s)'] == '7.1 / 63.6'
  assert t.loc['L4 deterministic, reading VM', 'Wall, warm / first (s)'] == '172.7 / 242.4'
  note = (run / 'tables' / 'TS_fu31_note.tex').read_text()
  assert len(re.sub(r'%.*\n', '', note).split()) <= 43
  caps = (run / 'captions.tex').read_text()
  assert ('\\newcommand{\\capTabSFuThirtyOne}{Follow-up 31: the compilation cache without the environment variable '
          'and between VMs}') in caps


def _fu31_main(root, ga_2b=0, driver_differs=False):
  """A synthetic main checkout with the three files fu31_table reads (values of cch_20261218)."""
  d = root / isc.CCH
  d.mkdir(parents=True)
  s = [('Ga', 'A', 'Ga', 10, 10, ga_2b, 0, 10, 58.9655, 63.091, 220.365, 224.17),
       ('Gda', 'A', 'Gda', 10, 10, 0, 0, 10, 76.9815, 76.7695, 241.71, 241.33),
       ('Gb1', 'B', 'Gb1', 10, 10, 10, 10, 0, 7.0815, 63.6485, 167.65, 224.01),
       ('Gb2', 'B', 'Gb1', 10, 10, 10, 10, 0, 7.0705, 63.6485, 167.495, 224.01),
       ('Gdb1', 'B', 'Gdb1', 10, 10, 10, 10, 0, 7.0735, 76.674, 172.11, 242.395),
       ('Gdb2', 'B', 'Gdb1', 10, 10, 10, 10, 0, 7.101, 76.674, 172.74, 242.395)]
  pd.DataFrame(s, columns=['arm', 'part', 'source_arm', 'targets', 'pass_2a', 'pass_2b', 'bit_identical_where_2b',
                           'identical_without_2b_descriptive', 'median_warm_compile_s', 'median_source_compile_s',
                           'median_warm_wall_s', 'median_source_wall_s']).to_csv(d / 'summary.csv', index=False)
  stack = ('reported: image: x/y (main study u/v); ' + ('driver: 1 (main study 2); ' if driver_differs else '') +
           isc.FU31_PYTHON)
  c = [('0 sessions and arms', 'Ga, Gda, Gb1, Gb2, Gdb1, Gdb2', '6 sessions', 'pass'),
       ('1 every process exits 0 or its failure is recorded', 'all', '100/100 exit 0', 'pass')] + \
      [('4 stack against the main study', a, '14 main-study sessions', stack) for a, _, _ in isc.FU31_ARMS] + \
      [('6 the shared cache arrived whole', a, '10/10 targets', 'pass') for a in ('Gb2', 'Gdb2')]
  pd.DataFrame(c, columns=['check', 'condition', 'value', 'detail']).to_csv(d / 'checks.csv', index=False)
  (d / 'report.md').write_text('\n'.join(
      [f'- {a}: {isc.FU31_READ_A} ({ga_2b if a == "Ga" else 0}/10 targets pass 2b). Descriptive.' for a in ('Ga', 'Gda')] +
      [f'- {a} (the registered design on the writing VM): 10/10 pass 2a, 10/10 pass 2b, 10/10 bit-identical where 2b '
       'passes.' for a in ('Gb1', 'Gdb1')] +
      [f'- {a}: {isc.FU31_READ_B} (10/10 targets pass 2b on the reading VM); bit-identical.' for a in ('Gb2', 'Gdb2')]) + '\n')


def test_fu31_table_synthetic(tmp_path):
  main = tmp_path / 'main'
  _fu31_main(main)
  out = tmp_path / 'out'
  isc.fu31_table(out, main)
  t = pd.read_csv(out / 'tables' / 'TS_fu31.csv', dtype=str)
  assert list(t.Reading) == [isc.FU31_READ_A] * 2 + ['none (main-study design)', isc.FU31_READ_B] * 2
  # ISC round 14 of 2026-12-20: the LaTeX table prints "main-study design" without "none"; the CSV twin is unchanged
  body = (out / 'tables' / 'TS_fu31.tex').read_text()
  assert body.count('main-study design') == 2 and 'none' not in body
  assert isc.FU29_33_ROWS['31'][4] == f'part A: {isc.FU31_READ_A}; part B: {isc.FU31_READ_B}; {isc.FU31_STANDS}'


@pytest.mark.parametrize('kw', [dict(ga_2b=3), dict(driver_differs=True)])
def test_fu31_table_stops(tmp_path, kw):
  """The table stops if part A loads on some targets (neither reading applies) or check 4 reports a third difference."""
  main = tmp_path / 'main'
  _fu31_main(main, **kw)
  with pytest.raises(SystemExit):
    isc.fu31_table(tmp_path / 'out', main)


@needs_main
def test_fu32_table(run):
  """Follow-up 32 (f32c). The five primary pairs and the secondary pair read "agree" in the registered word, F(C) and the
  three differences from the bfloat16 pairs are descriptive, and the caption macro is written."""
  t = pd.read_csv(run / 'tables' / 'TS_fu32.csv', dtype=str).set_index('Contrast')
  assert len(t) == 10 and list(t.Reading[:6]) == ['agree'] * 6 and set(t.Reading[6:]) == {'descriptive'}
  assert t.loc['v5e float32 vs Xeon float32', 'Top-1 flip'] == '1.7 [0.0, 4.2]'
  for p in ('v6e', 'L4', 'A100', 'H100', 'L4 Triton'):
    assert t.loc[f'{p} float32 vs Xeon float32', 'Top-1 flip'] == '0 of 120 (bound 4.9%)'
  assert t.loc['Xeon vs Xeon float32 (rates, %)', 'Top-1 flip'] == '15.0 [9.2, 21.7]'
  assert t.loc['L4 float32 vs Xeon float32 minus L4 vs Xeon (points)', 'Top-1 flip'] == '-19.2 [-26.7, -12.5]'
  tx = (run / 'tables' / 'TS_fu32.tex').read_text()
  assert 'Secondary pair, top-1 rule' in tx and 'RC(' not in tx and 'HW(' not in tx
  note = (run / 'tables' / 'TS_fu32_note.tex').read_text().splitlines()[1]
  assert len(note.split()) <= 43
  caps = (run / 'captions.tex').read_text()
  assert '\\newcommand{\\capTabSFuThirtyTwo}{Follow-up 32: the float32 trunk on the Xeon}' in caps


@needs_main
def test_fu32_table_stops_on_another_reading(tmp_path):
  """The supplement states that every pair agrees: a pair that reads "agreement not shown" stops the generator."""
  main = tmp_path / 'main'
  shutil.copytree(MAIN / isc.F32C, main / isc.F32C)
  isc.fu32_table(tmp_path / 'ok', main)
  assert isc.FU29_33_ROWS['32'][4].startswith('agree (the five primary pairs of this follow-up and the L4 Triton '
                                                'float32 pair)')
  a = pd.read_csv(main / isc.F32C / 'agree.csv')
  a.loc[a.pair == 'HW(Hf,Cf)', 'reading'] = 'agreement not shown'
  a.to_csv(main / isc.F32C / 'agree.csv', index=False)
  with pytest.raises(SystemExit):
    isc.fu32_table(tmp_path / 'out', main)


@needs_main
def test_fu33_table(run):
  """Follow-up 33 (mlf). Per arm the largest completed size and the stopping size, in the registered words, beside the
  bfloat16 cell of Table III."""
  t = pd.read_csv(run / 'tables' / 'TS_fu33.csv', dtype=str)
  assert list(t.Arm) == ['v5e float32', 'v6e float32', 'L4 float32', 'L4 Triton float32', 'A100 float32', 'H100 float32']
  assert list(t['Largest completed (tokens)']) == ['1536', '2048', '2048', '2048', '4096', '4096']
  assert list(t['Stopping size (tokens)']) == ['2048', '2560', '2560', '2560', '4608', '4608']
  assert list(t['Memory in the error (GiB)']) == ['24.24 required', '36.21 required', 'allocation of 25.15 failed',
                                                  'allocation of 22.70 failed', 'allocation of 83.33 failed',
                                                  'allocation of 83.33 failed']
  assert list(t['Compiled peak + arguments at largest completed (GiB)']) == ['15.35', '25.34', '18.89', '18.79', '61.21', '61.21']
  assert list(t['Device limit (GiB)']) == ['15.75', '31.24', '20.93', '20.93', '75.29', '75.22']
  assert list(t['USD per structure at largest completed']) == ['0.345', '0.736', '1.449', '0.987', '17.351', '17.639']
  t2 = pd.read_csv(run / 'tables' / 'TIII_q2.csv', dtype=str)
  # ISC round 10 of 2026-12-19: the bfloat16 sizes in two columns, the same values as the last cell of Table III
  big, stop = t['bfloat16 largest completed (tokens)'], t['bfloat16 stopping size (tokens)']
  assert [f'at least {b}' if s == 'not reached' else f'{b}; {s}' for b, s in zip(big, stop)] == \
      list(t2['largest completed; first failed (tokens)'])
  assert list(stop) == ['2048', '2560', '3072', '3072', 'not reached', 'not reached']
  note = (run / 'tables' / 'TS_fu33_note.tex').read_text().splitlines()[-1]
  assert len(note.split()) <= 43 and 'out of device memory' in note and 'The last two columns give the bfloat16 sizes.' in note
  caps = (run / 'captions.tex').read_text()
  assert '\\newcommand{\\capTabSFuThirtyThree}{Follow-up 33: the memory limit with the float32 trunk}' in caps


def _fu33_main(root):
  """A synthetic main checkout with the files fu33_table reads, copied from the real outputs."""
  for rel in (f'{isc.MLF}/summary.csv', f'{isc.MLF}/processes.csv', f'{isc.MLF}/report.md',
              f'{isc.AN}/memlimit_20261014/summary.csv', f'{isc.AN}/memlimit_ah_20261110/summary.csv'):
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MAIN / rel, root / rel)


@needs_main
def test_fu33_table_stops_on_a_size_above_a_failure(tmp_path):
  """The generator stops if a size completed above a failed size (the text states that none did)."""
  main = tmp_path / 'main'
  _fu33_main(main)
  isc.fu33_table(tmp_path / 'out', main)
  p = pd.read_csv(main / isc.MLF / 'processes.csv')
  m = p.source == 'memlimit'
  p.loc[m & (p.arm == 'V5f') & (p['size'] == 1536), ['exit_code', 'failure']] = [1, 'oom']
  p.loc[m & (p.arm == 'V5f') & (p['size'] == 2048), ['exit_code', 'failure']] = [0, None]
  p.to_csv(main / isc.MLF / 'processes.csv', index=False)
  with pytest.raises(SystemExit, match='above the failed size'):
    isc.fu33_table(tmp_path / 'out', main)


@needs_main
def test_fu29_33_summary_tables(run):
  """The rows of follow-ups 29 to 33 in the runs table (spend and caps of the completion rows of 2026-12-18) and in the
  follow-ups table, whose caption and note now reach Follow-up 33."""
  r = pd.read_csv(run / 'tables' / 'TS_fu22_27_runs.csv', dtype=str, keep_default_na=False)
  assert list(r.FU) == ['22', '23', '24', '25', '26', '27', '22 to 27', '28', '29', '30', '31', '32', '33', '29 to 33']
  for fu, ses, procs, usd, cap in (('29', '10', '100', '23.47', '80'), ('30', '8', '300', '69.33', '140'),
                                   ('31', '6', '100', '13.11', '30'), ('32', '120', '120', '71.52', '325'),
                                   ('33', '35', '35', '115.42', '310')):
    x = r[r.FU == fu].iloc[0]
    assert (x.Sessions, x['AlphaFold 3 processes'], x['Spend (USD)'], x['Cap (USD)']) == (ses, procs, usd, cap)
  assert r[r.FU == '31'].iloc[0].Note == 'spend includes the two smoke parts'
  assert r[r.FU == '33'].iloc[0].Note == '25 exit 0, 10 out-of-memory stops'
  t = r[r.FU == '29 to 33'].iloc[0]
  assert (t.Sessions, t['AlphaFold 3 processes'], t['Spend (USD)']) == ('179', '655', '292.85')
  note = (run / 'tables' / 'TS_fu22_27_runs_note.tex').read_text()
  assert 'except for Follow-up 31' in note and len(note.splitlines()[1].split()) <= 43
  iv = pd.read_csv(run / 'tables' / 'TIV_followups.csv', dtype=str)
  assert list(iv.iloc[:, 0])[-6:] == ['28', '29', '30', '31', '32', '33']
  r30 = iv[iv.iloc[:, 0] == '30'].iloc[0]
  assert '-8.7 [-14.7, -2.7]' in r30.iloc[3] and '-3.0 [-8.7, 3.0]' in r30.iloc[3]
  assert 'the registered reading stands' in r30.iloc[-1]
  r31 = iv[iv.iloc[:, 0] == '31'].iloc[0]
  assert r31.iloc[-1] == f'part A: {isc.FU31_READ_A}; part B: {isc.FU31_READ_B}; {isc.FU31_STANDS}'
  r32 = iv[iv.iloc[:, 0] == '32'].iloc[0]
  assert r32.iloc[-1].startswith('agree (the five primary pairs') and '0 of 120 (bound 4.9%) each' in r32.iloc[3]
  r33 = iv[iv.iloc[:, 0] == '33'].iloc[0]
  assert r33.iloc[3] == ('largest completed size, tokens: v5e float32 1536, v6e float32 2048, L4 float32 2048, '
                         'L4 Triton float32 2048, A100 float32 4096, H100 float32 4096')
  assert r33.iloc[-1].endswith('2048, 2560, 2560, 2560, 4608, 4608 tokens')
  iv_note = (run / 'tables' / 'TIV_followups_note.tex').read_text()
  assert 'FU13 to FU33 have OSF addenda' in iv_note and len(iv_note.splitlines()[1].split()) <= 43
  caps = (run / 'captions.tex').read_text()
  assert '\\newcommand{\\capTabFollowups}{Follow-ups 1 to 33}' in caps
  for n in ('TwentyNine', 'Thirty', 'ThirtyOne', 'ThirtyTwo', 'ThirtyThree'):
    cap = caps.split(f'\\newcommand{{\\capTabSFu{n}}}{{')[1].split('}\n')[0]
    assert len(cap.split()) <= 43, n
  for n in ('TS_fu29', 'TS_fu30', 'TS_fu31', 'TS_fu32', 'TS_fu33'):
    assert len((run / 'tables' / f'{n}_note.tex').read_text().splitlines()[1].split()) <= 43, n


def _fu2933_runs_main(root, lists=True):
  """A synthetic main checkout for fu29_33_runs_rows: check 1 of four analyses and the processes of follow-up 33,
  copied, and (lists) one session list per label, with the sessions of follow-up 33's processes.csv."""
  for d, f in ((isc.PYH, 'checks.csv'), (isc.RCD, 'checks.csv'), (isc.CCH, 'checks.csv'), (isc.F32C, 'checks.csv'),
               (isc.MLF, 'processes.csv')):
    (root / d).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MAIN / d / f, root / d / f)
  if lists:
    p = pd.read_csv(root / isc.MLF / 'processes.csv')
    mlf = sorted(p[p.source == 'memlimit'].session.str.rsplit('/', n=1).str[-1])
    for _, lab, *_, n, _ in isc.FU29_33_SPEND:
      d = root / 'scripts' / 'analysis_runs' / lab
      d.mkdir(parents=True)
      ses = mlf if lab == 'mlf' else [f'20261218T000000Z_{lab}_{i:03d}' for i in range(n)]
      (d / 'sessions.txt').write_text('# header\n' + '\n'.join(ses) + '\n')


def _fu2933_plan(spend33='115.42'):
  lines = []
  for fu, lab, title, said, usd, cap, n, p in isc.FU29_33_SPEND:
    extra = f' {isc.FU29_33_TOTAL_TEXT}.' if fu == '31' else ''
    lines.append(f'{title} ({n} of {n} parts, {p} processes, 0 problems). {said.replace(usd, spend33) if fu == "33" else said}, '
                 f'against 1.00 USD expected, and the cap of {cap} USD.{extra} | x |')
  lines.append(f'{isc.FU33_COUNT[0]} in its completion row of 2026-12-18. {isc.FU33_COUNT[1]}. | x |')
  return lines


@needs_main
def test_fu29_33_runs_rows_checked_against_the_rows(tmp_path, monkeypatch):
  """With the completion rows and the session lists, the runs rows follow them; a spend that differs from the row, or
  the rows without the lists, stop the generator; without both, the constants of the rows of 2026-12-18 and a note."""
  monkeypatch.setattr(isc, 'NOTES', [])
  main = tmp_path / 'main'
  _fu2933_runs_main(main)
  rows = isc.fu29_33_runs_rows(main, _fu2933_plan())
  got = [(r['FU'], r['Sessions'], r['AlphaFold 3 processes'], r['Spend (USD)'], r['Cap (USD)']) for r in rows]
  assert got == [('29', 10, 100, '23.47', '80'), ('30', 8, 300, '69.33', '140'), ('31', 6, 100, '13.11', '30'),
                 ('32', 120, 120, '71.52', '325'), ('33', 35, 35, '115.42', '310'), ('29 to 33', 179, 655, '292.85', '')]
  assert not isc.NOTES
  with pytest.raises(SystemExit, match='completion row of follow-up 33'):
    isc.fu29_33_runs_rows(main, _fu2933_plan('115.43'))
  bare = tmp_path / 'bare'
  _fu2933_runs_main(bare, lists=False)
  with pytest.raises(SystemExit, match='all or none'):
    isc.fu29_33_runs_rows(bare, _fu2933_plan())
  assert [(r['FU'], r['Sessions'], r['Spend (USD)']) for r in isc.fu29_33_runs_rows(bare, ['| 2026-12-17 | other |'])] == \
      [(r['FU'], r['Sessions'], r['Spend (USD)']) for r in rows]
  assert len(isc.NOTES) == 1 and 'constants of the rows of 2026-12-18' in isc.NOTES[0]


@needs_main
def test_cells_without_a_number_of_round_13(run):
  """ISC round 13 of 2026-12-19 (notes 1, 9, 10, and 15 of Lorenzo): in the LaTeX tables a cell where the measure does
  not apply prints EMPTY_CELL (empty by default), never n/a or a dash, and every table with such cells says so in its
  note; a seed that did not run prints "not run"; the CSV twins keep n/a and --."""
  def note(n):
    return (run / 'tables' / f'{n}_note.tex').read_text().split('\n', 1)[1].strip()
  assert isc.EMPTY_CELL == ''
  for p in sorted((run / 'tables').glob('T*.tex')):
    if p.name.endswith('_note.tex'):
      continue
    cells = [c.strip() for line in p.read_text().splitlines() if not line.startswith('%') for c in line.split('&')]
    assert not {'n/a', '--', '-', 'N/A', 'n.a.'} & set(cells), p.name
  for n in ('TII_headline', 'TIII_repro', 'T_rules', 'TS_e_summary', 'TS_fu13_cost', 'TS_fu17_cells',
            'TS_fu22_27_runs', 'TS_provisioning', 'TS_returned'):
    assert note(n).endswith('Empty cells do not apply.'), n
  assert note('TII_headline_col').endswith('Across seeds, only success flips apply.')
  assert note('TS_campaign').endswith("Empty cells lie outside their block's scope.")
  assert note('TS_winners_ext').endswith('With one changed prediction, the 90th percentile is empty.')
  for n in ('TS_fu03_q3', 'TS_fu03_q3diff'):
    assert note(n).endswith('The Xeon did not run seeds 3 to 5.'), n
    assert (run / 'tables' / f'{n}.tex').read_text().count('not run') == 3, n
  r = pd.read_csv(run / 'tables' / 'TS_returned.csv', dtype=str, keep_default_na=False)
  assert {'n/a', '--'} <= set(r.values.ravel())
  for n in ('TII_headline', 'TII_headline_col', 'TIII_repro', 'TS_returned', 'TS_winners_ext', 'TS_fu03_q3diff',
            'TS_campaign'):
    assert len(note(n).split()) <= 43, n
