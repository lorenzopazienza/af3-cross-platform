"""Relabeled copies of the frozen supplement figures F1 to F15 (paper/assets/relabeled_figures/), with the short
platform names the paper uses ("v5e vs v6e", "Recompile, L4").

    analysis/figures/.venv/bin/python paper/tools/relabel_figures.py --work <empty scratch folder> [--main CHECKOUT] \
        [--check] [--dest DIR] [--dump] [--without_readable]

--main is the checkout that holds results/ (default: the parent of `git rev-parse --git-common-dir`, the repository
root in a clone, the main checkout from a linked worktree).

The frozen figures (paper/assets/figures/, copied from the main checkout by build_assets.sh) are never edited. This
script reruns the generators that made them, analysis/paper_assets.py (F1 to F14, as
scripts/analysis_runs/paper_assets/reproduce_followups34.sh runs it) and analysis/paper_assets_fu678.py (F15), on the
main checkout's frozen analysis outputs, and writes every output into --work only:
- the generators are copied into <work>/repo/analysis/ (the analysis modules they import are linked from the main
  checkout), and <work>/repo/{results,targets,inputs} are links to the main checkout, so the generators find their
  inputs where they expect them; their --out is a folder under --work;
- every string matplotlib is given (Text.set_text) passes through the label substitutions of
  paper/tools/relabel_tables.py (relabel_cell), so axis labels, tick labels, legends and titles say "v5e vs v6e"
  and "Recompile, L4" where the frozen figures say HW(V5,V6) and RC(G). A substitution that changes the numbers in a
  string stops the script.
Two figures get a layout step at save time (approved 2026-11-11):
- F2: the row labels keep only the pair ("v5e vs v6e"). Every row of F2 is a hw_minus_rc.csv row with reference
  RC(P), the recompilation of the pair's first platform (at default precision for the highest pairs), which the
  supplement caption states; a row of another form stops the script.
- F6: the point annotations become the numbers 1 to 9; the key is written to <work>/f6_key.txt for the caption. A
  replaced annotation must hold no number, so the only new digits are the point indices. Since the ISC version of
  2026-12-08 (item S28/I41), each point takes the number of the same contrast in the supplement's Fig. S4
  (paper/assets/isc/tables/fig4_perturbation.csv), not the order of c_perturbation.csv.
Two more figures get a step of this kind since the ISC version of 2026-12-08 (item S31), applied with and without the
readability step: F7's x ticks sit at the four token buckets and its log y axis has ticks at 0.03, 0.1, 0.3, and 1
(plain decimals); F9's bars start at 0 (the generator drew the y axis from 50). The limits and the drawn values are
unchanged. ISC round 30 of 2026-12-22 (reading notes) adds four such steps: F5's x axis runs from 0.0001 to 0.015, as in
Fig. S2; the x ticks of F8's left panel sit at the four token buckets; F13 has no minor x tick to the left of its dashed
line, where the axis has no scale; F15's ticks are those of Fig. S3 (x 1, 5, 10, 15, 20; y from -8 to 8 by 2).
ISC round 31 of 2026-12-22 (reading notes): F8's left panel shows the values of its lines as bars grouped by token
bucket (six of the seven lines nearly overlapped), without the device limits, which stay in the right panel; F12 has an x
tick with a number every 0.1 and a minor tick every 0.05; F13 has more numbered ticks on both axes.
A third layout step applies to every figure (a general rule of the figures, so that every label reads without turning
the page): no rotated axis label. A rotated y label is written horizontally above its axis, left-aligned with the left
edge of the y tick labels, above the panel title where there is one, as analysis/paper_assets_isc.py does (ylabel_top).
The figure grows at the top by the room the label needs, so the axes keep their size; the script stops if a label meets
another text, a legend or an axes. The text of the label is unchanged.
A fourth layout step makes every figure readable at the width the supplement prints it (style round of 2026-11-20;
READABLE below gives that width, as a fraction of \textwidth, 516 pt, and analysis/tests/test_relabel_figures.py
checks it against sections/supplement_body.tex):
- the two-column figures are set 7.16 in wide (the text width) and print at \textwidth, so they print at natural size;
- a text that would print below 8 pt (tick labels, legends, annotations, titles, mathtext superscripts) is set to the
  figures' base size, 8 pt, or larger where 8 pt would still print below 8 pt; legends are drawn again at that size;
- series that differ only by color get a marker, a dash or a hatch each (GRAY), in order of first appearance of their
  label, the same in every panel, so that every series reads in grayscale; since ISC round 6 of 2026-12-09 the lines
  of F4, F7 and F8 (and of F5 since 2026-12-19) get a marker and a dash each, and the hatches of F9 are drawn as
  paths clipped to the bars and the legend keys (relabel_readable.vector_hatches), so that every bar and key prints
  the same 0.6 pt hatch in every PDF reader;
- the legends of F12 and of F8's left panel, which at 8 pt covered points or texts inside the axes, are drawn under
  the axes (LEGEND_BELOW), and the figure grows by their height; since 2026-12-08 also F4's (it covered the v6e line)
  and F9's (its y axis starts at 0);
- the figure is laid out again (tight_layout, as the generators do, with room for a figure legend).
The step changes no drawn value: --dump writes, for every figure, the data of every artist at save time (lines,
collections, patches, texts, tick labels, limits) and the series' styles apart, so that a run with --without_readable
(the relabeled figures as before this step) can be compared with a run with it. The script stops if any drawn text
prints below 8 pt or an axis label is rotated.
Since ISC round 11 of 2026-12-19, the relabeled figures print in Arial (text and mathtext), the font of the figures of
analysis/paper_assets_isc.py. The frozen figures and the --check rerun keep the generators' DejaVu Sans.
--check reruns without the substitutions and without the layout steps and compares each regenerated PDF with the
frozen one byte for byte: it shows that the rerun reproduces the frozen figures, so the relabeled figures differ from
them only in their labels and layout.
Without --check, the relabeled PDFs are copied to paper/assets/relabeled_figures/, or to --dest (the only write
outside --work).
"""
import argparse
import os
import pathlib
import subprocess
import sys

PAPER = pathlib.Path(__file__).resolve().parent.parent
GEN = PAPER.parent / 'analysis'
FROZEN = PAPER / 'assets' / 'figures'
DEST = PAPER / 'assets' / 'relabeled_figures'
FIGS = [f'F{i}' for i in range(1, 16)]

# Style round of 2026-11-20: the width each figure prints at in the supplement, as a fraction of \textwidth (516 pt;
# the \includegraphics width in sections/supplement_body.tex), and the figure width set at save time (None: the
# generator's). Two-column figures are 7.16 in wide and print at natural size; the others keep the generator's size and
# print at a width where their smallest text, a mathtext superscript included, prints at 8 pt or more.
READABLE = {
    'F1_flip_rates': (1.0, 7.16), 'F2_hw_minus_rc': (1.0, 7.16), 'F3_m4_ligand_rmsd': (1.0, 7.16),
    'F4_q3': (1.0, 7.16), 'F5_flip_vs_margin': (1.0, 7.16), 'F6_predicted_vs_observed': (1.0, 7.16),
    'F7_cost': (1.0, 7.16), 'F8_memory': (1.0, 7.16), 'F9_glycans': (1.0, 7.16), 'F10_cross_session': (1.0, 7.16),
    'F11_ppi_flip_rates': (1.0, 7.16), 'F12_ppi_dockq_per_target': (1.0, 7.16),
    'F13_embed_trunk_vs_structure': (1.0, 7.16), 'F14_a100_flip_rates': (1.0, 7.16), 'F15_q3_20_seeds': (1.0, 7.16)}
# v2o of 2026-11-28 (Lorenzo: every figure of the supplement as wide as the text, its text at the same size, never
# enlarged by scaling): the figures that printed narrower, enlarged, are set 7.16 in wide too, and print at natural
# size; the height (in) each one gets at that width, so that its plot is not flattened (None: the generator's)
HEIGHT = {}
# The figures set 7.16 in wide in v2o: their ticks are fixed as the generator drew them before the width changes
# (relabel_readable.freeze_ticks); the figures that were already 7.16 in wide keep the step as it was
WIDENED = ['F3_m4_ligand_rmsd', 'F4_q3', 'F5_flip_vs_margin', 'F6_predicted_vs_observed', 'F7_cost',
           'F13_embed_trunk_vs_structure', 'F15_q3_20_seeds']
# Series told apart by color only in the generator: 'dash' (step lines without markers), 'marker' (lines and error bars
# with a marker), 'hatch' (bars). The other figures draw one series, or series with distinct markers already.
# ISC round 6 of 2026-12-09: F4, F7 and F8 (Figs. S9 to S11), where lines meet or run together, read with difficulty in
# grayscale with a small marker alone; their lines also take a dash pattern each ('marker_dash')
# ISC round 10 of 2026-12-19: F5 (Fig. S13) too, whose four lines print in close grays and cross; the data and the
# limits of its axes are unchanged
GRAY = {'F3_m4_ligand_rmsd': 'dash', 'F4_q3': 'marker_dash', 'F5_flip_vs_margin': 'marker_dash',
        'F7_cost': 'marker_dash', 'F8_memory': 'marker_dash', 'F9_glycans': 'hatch'}
# Legends drawn under the axes, as figure legends (axes index: columns): inside the axes, at 8 pt, F12's covered points
# and F8's left one covered the device-limit labels
LEGEND_BELOW = {'F12_ppi_dockq_per_target': {0: 2}, 'F8_memory': {0: 4},
                # ISC version of 2026-12-08 (items S30 and S31): F4's legend covered the v6e line between 4 and 5
                # seeds, and F9's would cover bars once its y axis starts at 0
                'F4_q3': {0: 3}, 'F9_glycans': {0: 3}}
# Decisions of 2026-11-21 on the supplement's doubts: F12 is drawn again with the targets on the y axis, so that their
# names print horizontally (relabel_readable.transpose_targets: the same values, x and y swapped); its size in inches
TRANSPOSE = {'F12_ppi_dockq_per_target': (7.16, 5.6)}   # v2o of 2026-11-28: 7.16 in wide (5.375 before)
# Labels of the frozen figures in the paper's terms (same decisions): the angstrom sign, the 10^-4 of F3's own log
# ticks, "top-ranked sample" for "top-1" as a sample, and "minus" for a hyphen used as a minus sign. Applied after the
# substitutions of relabel_tables.py, as exact strings; each one is listed here with the value it keeps.
# ISC round 30 of 2026-12-22 (reading notes): the panel titles (F1, F2, F8, F11, F14), the legend entries (F9, F11, F12) and
# the threshold names (F12) start with a capital, and the x label of F4 names the first n seeds, as F15's does
FIG_SUBS = [('top-1 flip (pp)', 'Top-1 flip (points)'), ('success flip (pp)', 'Success flip (points)'),
            ('flips that matter (pp)', 'Flips that matter (points)'),
            ('top-1 flip (%)', 'Top-1 flip (%)'), ('success flip (%)', 'Success flip (%)'),
            ('flips that matter (%)', 'Flips that matter (%)'),
            ('main study', 'Main study'),
            ('memory limit, 7D5C padded (x: failed size)', 'Memory limit, 7D5C padded (x: failed size)'),
            ('(1) primary', '(1) Primary'), ('(3) rescored', '(3) Rescored'),
            ('main study (60 protein-ligand targets)', 'Main study (60 protein-ligand targets)'),
            ('range over every sample of every condition', 'Range over every sample of every condition'),
            ('success 0.23', 'Success 0.23'), ('secondary 0.49', 'Secondary 0.49'),
            ('M4 ligand RMSD (angstrom; 0 drawn at 1e-4)', 'M4 ligand RMSD (\u00c5), 0 drawn at 0.0001'),   # v2o: 0.0001 as the ticks
            ('M4 C-alpha RMSD, sample median (angstrom)', 'M4 C-alpha RMSD, sample median (\u00c5)'),
            ('success of overall top-1 (%)', 'Success rate of the main output (%)'),
            ('v5e - L4 success (pp)', 'Success rate, v5e minus L4 (points)'),
            # ISC round 10 of 2026-12-19: "Follow-up N" with a capital (F11's legend), and the symbol n in italics
            # (F15's x label), as in the text
            ('follow-up 1 (30 protein-protein targets)', 'Follow-up 1 (30 protein-protein targets)'),
            ('first n seeds', 'First $\\mathit{n}$ seeds'),
            ('trunk pair embedding, relative L2', 'Trunk pair representation, relative L2'),
            # 2026-12-21: the unit of these flip rates is the prediction (one target with one seed), as in the captions
            ('top-1 flip per seed (%)', 'Top-1 flip per prediction (%)'),
            ('success flip per seed (%)', 'Success flip per prediction (%)'),
            # 2026-12-21: the axis labels start with a capital, as in the figures of analysis/paper_assets_isc.py
            # (the labels only, no drawn value)
            ('fraction of sample pairs', 'Fraction of sample pairs'),
            ('seeds', 'First $\\mathit{n}$ seeds'),   # ISC round 30 (F4; "Seeds" before)
            ('top-1 flip rate (%)', 'Top-1 flip rate (%)'),
            ('predicted flip rate (%)', 'Predicted top-1 flip rate (%)'),
            ('M3 margin of the first condition (quintile median)', 'Ranking margin of the first condition (quintile median)'),
            ('observed flip rate (%)', 'Observed top-1 flip rate (%)'),
            ('token bucket', 'Token bucket'),
            ('compiled peak + arguments (GiB)', 'Peak memory (GiB)'),   # ISC round 31 (F8, both panels)
            ('bucket size (tokens)', 'Token bucket'),
            ('compiled peak (GiB)', 'Peak memory (GiB)'),
            ('predictions bit-identical (%)', 'Predictions bit-identical (%)')]
FIG_SUBS_RE = [(r'^(v5e|v6e|L4) (r[12]) overall top-1$', r'\1 \2, main output'),
               (r'^(\S.* r[12]) - (\S.* r[12])$', r'\1 vs \2')]   # a pair of runs, as "v5e vs v6e"

BOOT = r'''
import importlib.util, pathlib, re, runpy, sys
spec = importlib.util.spec_from_file_location('relabel_tables', {tools!r} + '/relabel_tables.py')
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
spec = importlib.util.spec_from_file_location('relabel_readable', {tools!r} + '/relabel_readable.py')
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)
READABLE, GRAY, BELOW, DUMP, HEIGHT, WIDENED = {readable!r}, {gray!r}, {below!r}, {dump!r}, {height!r}, {widened!r}
FIG_SUBS, FIG_SUBS_RE, TRANSPOSE = {fig_subs!r}, {fig_subs_re!r}, {transpose!r}
S4_NUMBER = {s4_number!r}
if READABLE:
  rr.record_legends()
import matplotlib.text
RELABEL = {relabel!r}
# ISC round 11 of 2026-12-19 (H22b-C134): the relabeled figures in Arial, the font of the figures of
# analysis/paper_assets_isc.py, with mathtext in Arial as there, and never with --check, which reproduces the frozen PDFs
if RELABEL:
  import matplotlib
  matplotlib.rcParams.update({{'font.family': 'Arial', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                               'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial'}})
orig = matplotlib.text.Text.set_text
def set_text(self, s):
  if RELABEL and isinstance(s, str) and s:
    new = '\n'.join(rt.relabel_cell(x) if x.strip() else x for x in s.split('\n'))
    if rt.numbers(s) != rt.numbers(new):
      raise SystemExit(f'numbers changed by a label substitution: {{s!r}} -> {{new!r}}')
    for x, y in FIG_SUBS:
      new = y if new == x else new
    for x, y in FIG_SUBS_RE:
      new = re.sub(x, y, new)
    if new != s:
      LOG.append((s, new))
    s = new
  return orig(self, s)
LOG = []
matplotlib.text.Text.set_text = set_text
import matplotlib.figure
orig_save = matplotlib.figure.Figure.savefig
KEY = []
F2_ROW = re.compile(r'^(?P<pair>.+) minus recompile (?P<rc>.+)$')
def base(name):
  # the highest-precision arms subtract recompilation at default precision (RC(V6), RC(G))
  return name[:-len(' highest')] if name.endswith(' highest') else name
def fix_f2(fig):
  # F2 plots hw_minus_rc.csv rows with reference RC(P): every row subtracts recompilation on the pair's first
  # platform (at default precision for the highest pairs). The rows keep the pair; the caption names what is
  # subtracted. A label not of that form stops the script.
  for ax in fig.axes:
    labs = [t.get_text() for t in ax.get_yticklabels()]
    if not labs:
      continue  # sharey: the inner panels show no labels; setting an empty list would clear the shared ones
    new = []
    for lab in labs:
      m = F2_ROW.match(lab)
      if not m or m.group('rc') != base(m.group('pair').split(' vs ')[0]):
        raise SystemExit('F2 row label not "<pair> minus recompile <first platform>": %r' % lab)
      if rt.numbers(lab) != rt.numbers(m.group('pair')):
        raise SystemExit('F2 row label would lose a number: %r' % lab)
      new.append(m.group('pair'))
    ax.set_yticks(ax.get_yticks(), new)
  fig.tight_layout()
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  boxes = [ax.title.get_window_extent(r) for ax in fig.axes]
  if any(b1.x1 > b2.x0 for b1, b2 in zip(boxes, boxes[1:])):
    for ax in fig.axes:
      ax.title.set_fontsize(ax.title.get_fontsize() * 0.85)
    fig.tight_layout()
  LOG.append(('F2 row labels', 'pair only; caption: minus recompilation on the first platform of each pair'))
def fix_f6(fig):
  # F6: the point annotations become numbers 1 to n in the order of c_perturbation.csv; the key goes to the caption
  # (written to f6_key.txt). The numbers check: a replaced label must hold no number (rt.numbers is empty), so the
  # only new digits in F6 are the point indices.
  ax = fig.axes[0]
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  placed = []
  # the error bars (segments) and their caps, in display units, with 0.5 pt of room
  from matplotlib.container import ErrorbarContainer
  from matplotlib.transforms import Bbox
  pad = 0.5 * fig.dpi / 72
  bars = []
  for c in ax.containers:
    if not isinstance(c, ErrorbarContainer):
      continue
    _, caps, cols = c.lines
    for lc in cols:
      for seg in lc.get_segments():
        q = ax.transData.transform(seg)
        bars.append(Bbox.from_extents(q[:, 0].min() - pad, q[:, 1].min() - pad, q[:, 0].max() + pad, q[:, 1].max() + pad))
    for cap in caps:
      half = cap.get_markersize() / 2 * fig.dpi / 72 + pad
      for x, y in ax.transData.transform(cap.get_xydata()):
        bars.append(Bbox.from_extents(x - half, y - half, x + half, y + half))
  if not bars:
    raise SystemExit('F6: no error bars found')
  # the drawn lines outside the error bars (the diagonal of equal rates), as display paths
  inbar = set(id(a) for c in ax.containers if isinstance(c, ErrorbarContainer) for a in [c.lines[0]] + list(c.lines[1]))
  lines = [ln.get_transform().transform_path(ln.get_path()) for ln in ax.get_lines()
           if id(ln) not in inbar and ln.get_linestyle() not in ('None', 'none', '', ' ')]
  # ISC version of 2026-12-08 (ISC reading of 2026-12-06, item S28/I41): each point takes the number of the same
  # contrast in the supplement's Fig. S4 (fig4_perturbation.csv, column number, of analysis/paper_assets_isc.py), so
  # that the two figures number the nine contrasts alike (before: the order of c_perturbation.csv)
  if sorted(S4_NUMBER) != sorted(t.get_text() for t in ax.texts):
    raise SystemExit('F6 labels %r against the contrasts of Fig. S4 %r' % (sorted(t.get_text() for t in ax.texts),
                                                                          sorted(S4_NUMBER)))
  for t in ax.texts:
    old = t.get_text()
    if rt.numbers(old):
      raise SystemExit('F6 label holds a number that the point index would drop: %r' % old)
    i = S4_NUMBER[old]
    KEY.append((i, '%d, %s' % (i, old)))
    t.set_text(str(i))
    # ISC round 5 of 2026-12-09 (check of every figure at 250 dpi): a number also keeps clear of the error bars and
    # their caps (the vertical bar of point 9 crossed the number 8); a number that finds no such place keeps the first
    # place clear of the other numbers, as before
    offs = ((3, 2), (3, -8), (-8, 2), (-8, -8), (6, 6), (6, -11))
    free = []
    for off in offs:
      t.xyann = off
      b = t.get_window_extent(r)
      if not any(b.overlaps(q) for q in placed):
        free.append(off)
        # digits have no descent: the box of the glyphs starts 0.22 em above the box of the text
        g = Bbox.from_extents(b.x0, b.y0 + 0.22 * t.get_fontsize() * fig.dpi / 72, b.x1, b.y1)
        if not any(g.overlaps(q) for q in bars) and not any(p.intersects_bbox(g, filled=False) for p in lines):
          break
    else:
      t.xyann = free[0] if free else offs[-1]
    placed.append(t.get_window_extent(r))
  LOG.append(('F6 point labels', 'numbered 1 to %d as in Fig. S4' % len(ax.texts)))
def fix_f7(fig):
  # ISC version of 2026-12-08 (item S31, Fig. S10): the x ticks at the four token buckets the lines join (the x values
  # of the lines), the y ticks at 0.03, 0.1, 0.3 and 1 USD as plain decimals; the limits stay as drawn
  ax = fig.axes[0]
  xs = sorted({{float(x) for ln in ax.get_lines() for x in ln.get_xdata()}})
  if xs != [256.0, 512.0, 768.0, 1024.0]:
    raise SystemExit('F7: x values %r, expected the four token buckets' % xs)
  xl, yl = ax.get_xlim(), ax.get_ylim()
  ax.set_xticks(xs, [str(int(x)) for x in xs])
  ys = [0.03, 0.1, 0.3, 1.0]
  ax.set_yticks(ys, [rr.plain_number(y) for y in ys])
  import matplotlib.ticker
  ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
  ax.set_xlim(*xl)
  ax.set_ylim(*yl)
  LOG.append(('F7 ticks', 'x at the four buckets, y at 0.03, 0.1, 0.3, 1 (S31)'))
def fix_f9(fig):
  # ISC version of 2026-12-08 (item S31, Fig. S12): the bars start at 0, so their heights compare (the generator drew
  # the y axis from 50)
  ax = fig.axes[0]
  lo, hi = ax.get_ylim()
  if lo != 50:
    raise SystemExit('F9: y axis from %r, expected 50' % lo)
  ax.set_ylim(0, hi)
  LOG.append(('F9 y axis', 'from 0 (S31)'))
def fix_f5(fig):
  # ISC round 30 of 2026-12-22 (reading notes, Fig. S13): the x axis from 0.0001 to 0.015, as in Fig. S2 (fig_margin of
  # analysis/paper_assets_isc.py), with ticks at 0.0001, 0.001 and 0.01 (only the last two showed); no drawn point or
  # interval may leave the axis
  import matplotlib.ticker
  ax = fig.axes[0]
  lo, hi = 1e-4, 1.5e-2
  xs = [float(x) for ln in ax.get_lines() for x in ln.get_xdata()]
  if not xs or min(xs) < lo or max(xs) > hi:
    raise SystemExit('F5: a drawn point leaves the x axis from %g to %g' % (lo, hi))
  ticks = [1e-4, 1e-3, 1e-2]
  ax.set_xticks(ticks, [rr.plain_number(x) for x in ticks])
  ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=tuple(range(2, 10))))
  ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
  ax.set_xlim(lo, hi)
  LOG.append(('F5 x axis', 'from 0.0001 to 0.015, ticks at 0.0001, 0.001, 0.01 (as Fig. S2)'))
# F8's left panel (ISC round 31): the bars of a token bucket from left to right, as (series, series that gives the colour,
# hatch); the base arms are filled, highest is hatched and deterministic is dotted, on white with a coloured edge
F8_BARS = [('V5', 'V5', None), ('V6', 'V6', None), ('V6h', 'V6', '//////'), ('G', 'G', None), ('Gh', 'G', '//////'),
           ('Gd', 'G', '......'), ('GT', 'GT', None)]
def fix_f8(fig):
  # ISC round 31 of 2026-12-22 (reading notes, Fig. S11): the left panel as bars grouped by token bucket, because six of
  # its seven lines nearly overlapped. Each height is the value of the line it replaces, the colours are those of the
  # platforms in the right panel, and the y axis runs from 0 to 8 GiB. The device limits and their texts leave the left
  # panel and stay in the right one, which keeps its lines
  ax, right = fig.axes
  buckets = [256.0, 512.0, 768.0, 1024.0]
  data = {{ln.get_label(): ln.get_xydata().tolist() for ln in ax.get_lines() if not ln.get_label().startswith('_')}}
  if sorted(data) != sorted(n for n, _, _ in F8_BARS):
    raise SystemExit('F8: series %r, expected those of F8_BARS' % sorted(data))
  if any([x for x, _ in xy] != buckets for xy in data.values()):
    raise SystemExit('F8: a series without a value at each of the four token buckets')
  if any(not 0 < y <= 8 for xy in data.values() for _, y in xy):
    raise SystemExit('F8: a value outside the y axis from 0 to 8 GiB')
  color = {{ln.get_label(): ln.get_color() for ln in ax.get_lines()}}
  other = {{ln.get_label(): ln.get_color() for ln in right.get_lines() if not ln.get_label().startswith('_')}}
  if any(color[n] != c for n, c in other.items()) or not set(c for _, c, _ in F8_BARS) <= set(other):
    raise SystemExit('F8: the platforms do not have the same colours in the two panels')
  for a in list(ax.get_lines()) + list(ax.texts) + list(fig.legends) + ([ax.get_legend()] if ax.get_legend() else []):
    a.remove()
  step = 0.12   # of the distance between two buckets: seven bars, then a gap of 0.16
  for i, (name, c, hatch) in enumerate(F8_BARS):
    ax.bar([j + (i - 3) * step for j in range(4)], [y for _, y in data[name]], width=0.92 * step, label=name,
           facecolor='white' if hatch else color[c], edgecolor=color[c], hatch=hatch, lw=0.6)
  ax.set_xlim(-0.5, 3.5)
  ax.set_xticks(range(4), [str(int(b)) for b in buckets])
  ax.set_ylim(0, 8)
  ax.set_yticks(range(9), [str(y) for y in range(9)])
  h, lab = ax.get_legend_handles_labels()
  fig.legend(h, lab, loc='lower center', borderaxespad=0.2, ncols=4, frameon=False, fontsize=8, columnspacing=1.5)
  rr.relayout(fig)
  LOG.append(('F8 left panel', 'bars by token bucket, the values of the lines; y from 0 to 8; no device limits'))
def fix_f12(fig):
  # ISC round 31 of 2026-12-22 (reading notes, Fig. S16): a number every 0.1 on the DockQ axis (every 0.2 before) and a
  # minor tick without a number every 0.05; the limits stay as drawn. Without the readability step the figure is not
  # transposed, and its axis stays as the generator drew it
  import matplotlib.ticker
  ax = fig.axes[0]
  xl = ax.get_xlim()
  if xl != (0.0, 1.0):
    raise SystemExit('F12: x axis %r, expected 0 to 1' % (xl,))
  ax.set_xticks([i / 10 for i in range(11)], ['%.1f' % (i / 10) for i in range(11)])
  ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([(2 * i + 1) / 20 for i in range(10)]))
  ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
  ax.set_xlim(*xl)
  LOG.append(('F12 ticks', 'x every 0.1, minor ticks every 0.05'))
def fix_f13(fig):
  # ISC round 30 of 2026-12-22 (reading notes, Fig. S17): no minor x tick to the left of the dashed line, where the
  # bit-identical pairs are drawn and the axis has no scale; the other ticks stay
  import matplotlib.ticker
  ax = fig.axes[0]
  vl = [ln.get_xdata()[0] for ln in ax.get_lines()
        if len(ln.get_xdata()) == 2 and ln.get_xdata()[0] == ln.get_xdata()[1] and list(ln.get_ydata()) == [0, 1]]
  if len(vl) != 1:
    raise SystemExit('F13: expected one vertical line, found %r' % vl)
  ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([x for x in ax.xaxis.get_minorticklocs() if x > vl[0]]))
  LOG.append(('F13 ticks', 'no minor x tick to the left of the dashed line'))
  # ISC round 31 of 2026-12-22 (reading notes, Fig. S17): more numbered ticks (y 0.001, 0.01, 0.1 and x 0.01, 0.02, 0.05
  # before); the limits stay as drawn, and the first x tick keeps its place and its label
  xl, yl = ax.get_xlim(), ax.get_ylim()
  first = [(x, t.get_text()) for x, t in zip(ax.get_xticks(), ax.get_xticklabels())][0]
  if first[1] != 'identical' or first[0] >= vl[0]:
    raise SystemExit('F13: the first x tick is %r' % (first,))
  xs = [0.01, 0.02, 0.03, 0.04, 0.05]
  ys = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
  ax.set_xticks([first[0]] + xs, [first[1]] + [rr.plain_number(x) for x in xs])
  ax.set_yticks(ys, [rr.plain_number(y) for y in ys])
  ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
  ax.set_xlim(*xl)
  ax.set_ylim(*yl)
  rr.relayout(fig)   # the y tick labels have another width
  LOG.append(('F13 numbers', 'x at 0.01 to 0.05 by 0.01, y at 1, 2 and 5 times each power of ten from 0.001 to 0.5'))
def fix_f15(fig):
  # ISC round 30 of 2026-12-22 (reading notes, Fig. S19): x ticks at 1, 5, 10, 15 and 20, y ticks from -8 to 8 by 2, as
  # in Fig. S3; the limits stay as drawn, so no point or interval leaves the axes
  ax = fig.axes[0]
  xl, yl = ax.get_xlim(), ax.get_ylim()
  if yl[0] > -8 or yl[1] < 8:
    raise SystemExit('F15: y axis %r does not hold the ticks from -8 to 8' % (yl,))
  xs, ys = [1, 5, 10, 15, 20], list(range(-8, 9, 2))
  ax.set_xticks(xs, [str(x) for x in xs])
  ax.set_yticks(ys, [str(y).replace('-', '\u2212') for y in ys])
  ax.set_xlim(*xl)
  ax.set_ylim(*yl)
  rr.relayout(fig)   # the y tick labels are shorter than those the figure was laid out with
  LOG.append(('F15 ticks', 'x at 1, 5, 10, 15, 20, y from -8 to 8 by 2 (as Fig. S3)'))
def top_ylabels(fig, name):
  # note 3 of 18 November 2026: every rotated y label is written horizontally above its axis (layout only)
  from matplotlib.legend import Legend
  from matplotlib.text import Text
  todo = [(ax, ax.yaxis.label.get_text(), ax.yaxis.label.get_fontsize()) for ax in fig.axes
          if ax.yaxis.label.get_visible() and ax.yaxis.label.get_text().strip()
          and round(ax.yaxis.label.get_rotation()) % 360]
  if not todo:
    return
  for ax, _, _ in todo:
    ax.set_ylabel('')
  pad = 3.0
  W, H = fig.get_size_inches()
  H2 = H + (pad + 1.3 * max(fs for _, _, fs in todo)) / 72
  poss = [(ax, ax.get_position()) for ax in fig.axes]
  fig.set_size_inches(W, H2)
  for ax, q in poss:
    ax.set_position([q.x0, q.y0 * H / H2, q.width, q.height * H / H2])
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  placed = []
  for ax, lab, fs in todo:
    yb = ax.yaxis.get_tightbbox(r)
    y0 = max(ax.bbox.y1, yb.y1)
    for tt in (ax.title, ax._left_title, ax._right_title):
      if tt.get_text().strip():
        y0 = max(y0, tt.get_window_extent(r).y1)
    y0 += pad * fig.dpi / 72
    placed.append(fig.text(yb.x0 / fig.bbox.width, y0 / fig.bbox.height, lab, ha='left', va='bottom', fontsize=fs))
  fig.canvas.draw()
  own = set(id(t) for t in placed)
  legs = list(fig.findobj(Legend))
  inleg = set(id(t) for g in legs for t in g.findobj(Text))
  # tick labels count through their axis's drawn extent (labels of ticks outside the view are kept but not drawn)
  ticks = set(id(t) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) for t in axis.get_ticklabels(which='both'))
  others = [(o.get_text()[:30], o.get_window_extent(r)) for o in fig.findobj(Text)
            if o.get_visible() and o.get_text().strip() and id(o) not in own and id(o) not in inleg
            and id(o) not in ticks]
  others += [('legend', g.get_window_extent(r)) for g in legs] + [('axes', ax.bbox) for ax in fig.axes]
  for ax in fig.axes:
    for axis in (ax.xaxis, ax.yaxis):
      tb = axis.get_tightbbox(r)
      if tb is not None:
        others.append(('tick labels', tb))
  for t in placed:
    bb = t.get_window_extent(r)
    if bb.x0 < -0.5 or bb.x1 > fig.bbox.width + 0.5 or bb.y1 > fig.bbox.height + 0.5:
      raise SystemExit('%s: the y label %r above the axis leaves the figure' % (name, t.get_text()))
    hit = [n for n, ob in others if bb.overlaps(ob)]
    if hit:
      raise SystemExit('%s: the y label %r above the axis meets %r' % (name, t.get_text(), hit[:3]))
  LOG.append(('y labels of ' + name, 'horizontal, above the axis (note 3 of 18 November 2026)'))
def savefig(self, *a, **k):
  name = pathlib.Path(str(a[0])).stem if a else ''
  # style round of 2026-11-20: width, text of at least 8 pt printed, series apart in grayscale (relabel_readable.py)
  if RELABEL and name in TRANSPOSE and READABLE and not getattr(self, '_relabel_transposed', False):
    self._relabel_transposed = True
    rr.transpose_targets(self, name, TRANSPOSE[name], LOG)
  if RELABEL and name in READABLE and not getattr(self, '_relabel_readable', False):
    self._relabel_readable = True
    rr.readable(self, name, READABLE[name], GRAY.get(name), BELOW.get(name), LOG, HEIGHT.get(name),
                name in WIDENED)
  if RELABEL and not getattr(self, '_relabel_named', False):
    self._relabel_named = True
    if name == 'F2_hw_minus_rc':
      fix_f2(self)
    if name == 'F6_predicted_vs_observed':
      fix_f6(self)
    if name == 'F7_cost':
      fix_f7(self)
    if name == 'F9_glycans':
      fix_f9(self)
    if name == 'F5_flip_vs_margin':
      fix_f5(self)
    if name == 'F8_memory':
      fix_f8(self)
    if name == 'F12_ppi_dockq_per_target' and READABLE:
      fix_f12(self)
    if name == 'F13_embed_trunk_vs_structure':
      fix_f13(self)
    if name == 'F15_q3_20_seeds':
      fix_f15(self)
  # longer names can make horizontal x tick labels overlap: rotate them and lay the figure out again (layout only)
  if RELABEL and not getattr(self, '_relabel_fixed', False):
    self._relabel_fixed = True
    self.canvas.draw()
    r = self.canvas.get_renderer()
    turned = False
    for ax in self.axes:
      labs = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
      boxes = [t.get_window_extent(r) for t in labs]
      gap = (4 * self.dpi / 72) if READABLE else 0   # decisions of 2026-11-21: at least 4 pt between two labels
      if any(b1.x1 + gap > b2.x0 for b1, b2 in zip(boxes, boxes[1:])):
        # decisions of 2026-11-21: first the names on two lines, horizontal (split at the space nearest the middle);
        # rotated 30 degrees only if they still overlap
        if READABLE:
          def two(w):
            sp = [i for i, ch in enumerate(w) if ch == ' ']
            if not sp or '\n' in w:
              return w
            i = min(sp, key=lambda j: abs(j - len(w) / 2))
            return w[:i] + '\n' + w[i + 1:]
          old = [t.get_text() for t in ax.get_xticklabels()]
          ax.set_xticks(ax.get_xticks(), [two(w) for w in old])   # through the tick formatter, which draws the labels
          # ISC version of 2026-12-08: with room for a figure legend under the axes (F9's, item S31); without one,
          # relayout is tight_layout, as before
          rr.relayout(self)
          self.canvas.draw()
          labs = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
          boxes = [t.get_window_extent(r) for t in labs]
          if not any(b1.x1 + gap > b2.x0 for b1, b2 in zip(boxes, boxes[1:])):
            LOG.append(('x tick labels of ' + pathlib.Path(str(a[0])).stem, 'on two lines, horizontal (they overlapped)'))
            continue
          ax.set_xticks(ax.get_xticks(), old)
          labs = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
        for t in labs:
          t.set_rotation(30)
          t.set_horizontalalignment('right')
        turned = True
        LOG.append(('x tick labels of ' + pathlib.Path(str(a[0])).stem, 'rotated 30 degrees (they overlapped)'))
    if turned:
      self.tight_layout()
  if RELABEL and not getattr(self, '_relabel_ylabels', False):
    self._relabel_ylabels = True
    top_ylabels(self, name)
  if RELABEL and name in READABLE and not getattr(self, '_relabel_checked', False):
    self._relabel_checked = True
    rr.check_printed(self, name, READABLE[name][0])
  if DUMP and a and str(a[0]).endswith('.pdf'):
    rr.dump(self, name, pathlib.Path(DUMP) / (name + '.json'))
  # ISC round 6 of 2026-12-09 (Fig. S12): the hatches as paths, once the layout is final (after the dump, which keeps
  # each series' hatch among its styles); ISC round 31 of 2026-12-22: F8's too, in the colour of each bar
  if RELABEL and READABLE and (GRAY.get(name) == 'hatch' or name == 'F8_memory') \
      and not getattr(self, '_relabel_hatched', False):
    self._relabel_hatched = True
    rr.vector_hatches(self, LOG, name, edge=name == 'F8_memory')
  return orig_save(self, *a, **k)
matplotlib.figure.Figure.savefig = savefig
sys.argv = {argv!r}
sys.path.insert(0, str(pathlib.Path(sys.argv[0]).parent))
try:
  runpy.run_path(sys.argv[0], run_name='__main__')
finally:
  log = pathlib.Path({log!r})
  log.write_text(''.join(f'{{a!r}} -> {{b!r}}\n' for a, b in sorted(set(LOG))))
  if KEY:
    pathlib.Path({log!r}).with_name('f6_key.txt').write_text('; '.join(k for _, k in sorted(KEY)) + '\n')
'''


def run(py, work, main, relabel, readable=True, dump=False):
  repo = work / 'repo'
  (repo / 'analysis').mkdir(parents=True, exist_ok=True)
  for d in ('results', 'targets', 'inputs', 'notes'):
    link = repo / d
    if not link.exists():
      link.symlink_to(main / d)
  for f in (main / 'analysis').glob('*.py'):
    link = repo / 'analysis' / f.name
    if not link.exists():
      link.symlink_to(f)
  for name in ('paper_assets.py', 'paper_assets_fu678.py'):
    dst = repo / 'analysis' / name
    if dst.is_symlink():
      dst.unlink()
    dst.write_text((GEN / name).read_text())
  tag = ('relabeled' if readable else 'relabeled_without_readable') if relabel else 'check'
  out34, out678 = work / tag / 'paper_assets_followups34', work / tag / 'paper_assets_fu678'
  jobs = [
      [str(repo / 'analysis' / 'paper_assets.py'), '--out', str(out34), '--followups34',
       '--cpu60_dir', 'results/analysis/cpu60_20261018', '--a100_dir', 'results/analysis/a100_20261018',
       '--feat_dir', 'results/analysis/feat_20261018'],
      [str(repo / 'analysis' / 'paper_assets_fu678.py'), '--main', str(repo), '--out', str(out678)],
  ]
  env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
  for i, argv in enumerate(jobs):
    boot = work / f'boot_{tag}_{i}.py'
    boot.write_text(BOOT.format(tools=str(PAPER / 'tools'), relabel=relabel, argv=argv,
                                log=str(work / f'substitutions_{tag}_{i}.txt'),
                                readable=READABLE if relabel and readable else {}, gray=GRAY, below=LEGEND_BELOW,
                                fig_subs=FIG_SUBS, fig_subs_re=FIG_SUBS_RE, transpose=TRANSPOSE, height=HEIGHT, widened=WIDENED,
                                s4_number=s4_numbers(),
                                dump=str(work / f'dump_{tag}') if dump else ''))
    subprocess.run([py, str(boot)], cwd=str(repo), env=env, check=True)
  figs = {}
  for out in (out34, out678):
    for p in (out / 'figures').glob('F*.pdf'):
      figs[p.stem] = p
  return figs


def s4_numbers():
  """{relabeled contrast name: number} of the nine points of the supplement's Fig. S4 (paper/assets/isc/tables/
  fig4_perturbation.csv, written by analysis/paper_assets_isc.py), for F6 (ISC version of 2026-12-08, item S28)."""
  import csv
  import importlib.util
  spec = importlib.util.spec_from_file_location('relabel_tables', PAPER / 'tools' / 'relabel_tables.py')
  rt = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(rt)
  with open(PAPER / 'assets' / 'isc' / 'tables' / 'fig4_perturbation.csv', newline='') as fh:
    rows = list(csv.DictReader(fh))
  out = {rt.relabel_cell(r['contrast']): int(r['number']) for r in rows}
  if sorted(out.values()) != list(range(1, len(rows) + 1)):
    raise SystemExit(f'Fig. S4 numbers {sorted(out.values())}')
  return out


def main_checkout():
  """Default of --main: the parent of `git rev-parse --git-common-dir`; without git, the repository of this file."""
  try:
    common = subprocess.run(['git', 'rev-parse', '--git-common-dir'], cwd=PAPER, capture_output=True, text=True,
                            check=True).stdout.strip()
  except (OSError, subprocess.CalledProcessError):
    return PAPER.parent
  common = (PAPER / common).resolve()
  return common.parent if common.name == '.git' else PAPER.parent


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--work', required=True)
  ap.add_argument('--main', default=str(main_checkout()))
  ap.add_argument('--check', action='store_true')
  ap.add_argument('--dest', default=str(DEST),
                  help='folder of the relabeled PDFs (default paper/assets/relabeled_figures)')
  ap.add_argument('--dump', action='store_true', help='write the drawn data of every figure to <work>/dump_<run>/')
  ap.add_argument('--without_readable', action='store_true',
                  help='leave out the readability step (the relabeled figures as before the style round of 2026-11-20)')
  args = ap.parse_args()
  work, main = pathlib.Path(args.work).resolve(), pathlib.Path(args.main).resolve()
  if work == main or main in work.parents:
    raise SystemExit('--work must be outside the main checkout')
  work.mkdir(parents=True, exist_ok=True)
  figs = run(sys.executable, work, main, relabel=not args.check, readable=not args.without_readable, dump=args.dump)
  frozen = sorted(FROZEN.glob('F*.pdf'), key=lambda p: int(p.stem.split('_')[0][1:]))
  missing = [p.stem for p in frozen if p.stem not in figs]
  if missing:
    raise SystemExit(f'not regenerated: {missing}')
  if args.check:
    for p in frozen:
      same = p.read_bytes() == figs[p.stem].read_bytes()
      print(f'   {p.stem}: {"identical" if same else "DIFFERS"} to the frozen PDF')
    return
  dest = pathlib.Path(args.dest).resolve()
  dest.mkdir(parents=True, exist_ok=True)
  for p in frozen:
    (dest / p.name).write_bytes(figs[p.stem].read_bytes())
  print(f'   {len(frozen)} figures relabeled into {dest.relative_to(PAPER) if PAPER in dest.parents else dest}/')


if __name__ == '__main__':
  main()
