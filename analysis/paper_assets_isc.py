"""Paper assets of the ISC 2027 paper: Figs. 1 to 5, Tables I to IV, captions, and the tables the text cites instead of a
ledger (campaign counts, log census, exploratory mechanism counts, CPU flips, follow-up 12 post-cutoff targets).

    analysis/figures/.venv/bin/python analysis/paper_assets_isc.py [--main CHECKOUT] [--out FOLDER] [--reserve]

--main is the checkout that holds results/ (default: main_checkout() of analysis/paper_assets_fu678.py, the repository
root in a clone, the main checkout from a linked worktree); --out defaults to <main>/results/paper_assets_isc.
The main study is read only from results/analysis/main_20261014/primary_v2/ (the M4-corrected output; the folder above it
holds superseded C-alpha values). Every figure and table cell is formatted from a CSV cell by the functions below; the
derived numbers (ratios, counts, ranges) are computed here and named in README.md. The campaign counts and the log census
read the run records of the frozen study sessions (results/af3/, final freeze d706dffc of 2026-11-25; the counts cover
its 295 sessions of the main study and follow-ups 1 to 12), each checked against the freeze
manifest. Reserve figures R1 and R2 are written only with --reserve. Writes figures/*.{pdf,png}, tables/*.{csv,tex},
captions.tex, sources.tsv (path and SHA-256 of every input) and README.md (one line per asset with its role).
"""
import argparse
import collections
import functools
import glob
import hashlib
import json
import math
import multiprocessing
import os
import pathlib
import re
import sys
import types
import datetime as dt

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import paper_assets_fu678 as base  # noqa: E402

REPO = base.REPO
AN = 'results/analysis'
MAINV2 = f'{AN}/main_20261014/primary_v2'
EXPL = f'{AN}/main_20261014/exploratory'
# The final freeze (results/freeze/INDEX.md; section 10 row of 2026-11-25): 607 sessions, cumulative over freeze 68923012
# of 2026-11-08 (295 sessions, the main study and follow-ups 1 to 12) plus the 144 sessions of follow-ups 13 to 16 and of
# the two later measurements (freeze 4ec185c5 of 2026-11-17, 439 sessions) plus the 168 sessions of follow-ups 17 to 21.
# The generator reads this freeze; the campaign counts
# keep the scope of the 295 sessions (LATER_LABELS are left out of them, and the 295 are checked against freeze 68923012).
FREEZE_DIR = 'results/freeze/followups1721_20261125'
FREEZE_ID = 'd706dffc07fec6d86471e28f062178e4f309193d3bfd6a66de47959eb3bfdd8f'
FREEZE_MADE = '20261125T114315Z'      # the final freeze was made at 2026-11-25T11:43:15Z (results/freeze/INDEX.md)
COUNT_FREEZE_DIR = 'results/freeze/followups612_20261108'   # the 295 sessions the campaign counts cover
COUNT_MADE = '20261108T164235Z'       # freeze 68923012 was made at 2026-11-08T16:42:35Z; later sessions are not counted
LATER_LABELS = ('fu13', 'fu14', 'rcx', 'hlo', 'memlimit_ah', 'warm_th', 'dtp', 'tri', 'rcf', 'aut', 'xvm')
CROSS_SESSION = f'{AN}/main_monitor_20261013/cross_session_summary.txt'
CROSS_SESSION_LINE = 'C    (expected identical): 12/12 (target, seed) bit-identical as expected'
PLAN = 'notes/analysis_plan.md'
SOURCES = base.SOURCES          # rel path -> sha256 (shared with base.read)
ASSETS = {}                     # rel name -> (role, what)
FROZEN = {}                     # 'results/af3/<session>/<path>' -> sha256, filled by load_freeze()
NOTES = []                      # lines for README.md: disagreements with the ledgers and checks

# Style
NAVY, ROSE, INK, BAND, GOLD = '#004488', '#BB5566', '#000000', '#D9D9D9', '#DDAA33'
RULE_LIGHT = '#B8B8B8'   # short rules between follow-up groups in Fig. 1's label area (R119, R119b)
RULE_MAIN = '#999999'    # Fig. 1's rule after the main study, a little darker than RULE_LIGHT
LSTAR = {'navy': 29, 'rose': 50, 'band': 87}     # CIE L* of the tokens (section 2 table), tested
FS = 9
WIDTHS = (3.5, 7.16)
# v2o of 2026-11-28 (Lorenzo: every figure of the supplement as wide as the text, its text at one size, never enlarged
# by scaling): the four column figures that the supplement prints get a variant 7.16 in wide, <name>_wide, for the
# supplement only; the column figures, which the paper's appendix prints too, are unchanged byte for byte.
SUPP_WIDE = ('fig3_rmsd_ecdf', 'fig4_margin_exploratory', 'fig4_perturbation', 'fig5_seed_curve', 'fig_fu13_l')
# fig_fu13_l is 7.16 in wide already; its variant fig_fu13_l_wide differs only in its text, at 8 pt (decision of
# Lorenzo, 29 November 2026), so that every figure of the supplement has its text at one size
SUPP_WIDE_FS = 8     # text size of the variants, as the supplement's relabeled figures F1 to F15
FS_KEYS = ('font.size', 'axes.labelsize', 'axes.titlesize', 'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize',
           'legend.title_fontsize', 'figure.titlesize')


def col_margins(W, left, right, top, bottom):
  """subplots_adjust fractions set for a 3.5 in figure, at width W: the left and right margins keep their inches, so
  the tick labels and the y label keep their room; at 3.5 in the fractions are returned unchanged."""
  if W == 3.5:
    return dict(left=left, right=right, top=top, bottom=bottom)
  return dict(left=left * 3.5 / W, right=1 - (1 - right) * 3.5 / W, top=top, bottom=bottom)

ROLE_MAIN = 'main study (pre-registered); primary and secondary rows as labeled'
ROLE_FU = 'follow-ups (outside the pre-registered study; FU10 and FU11 with OSF addenda registered before their runs)'
ROLE_EXPL = 'exploratory, post hoc (specified after the main results were read); not causal'
ROLE_DESIGN = 'design: main study, memory limit and follow-ups 1 to 12'
ROLE_CAMPAIGN = 'campaign scale and records (descriptive; no contrast, no reading rule)'

STUDY_LABELS = ['pilot2', 'main', 'memlimit', 'ppi', 'embed', 'a100', 'cpu60', 'msa', 'sw', 'seeds', 'h100', 'large',
                'repl', 'prec5']         # the 14 inference labels of the final freeze ('feat' ran featurization only)
DEVICES = ['TPU v5 lite', 'TPU v6 lite', 'NVIDIA L4', 'NVIDIA A100-SXM4-80GB', 'NVIDIA H100 80GB HBM3', 'cpu']
DEVICE_SHORT = {'TPU v5 lite': 'V5 (TPU v5e)', 'TPU v6 lite': 'V6 (TPU v6e)', 'NVIDIA L4': 'L4', 'NVIDIA A100-SXM4-80GB':
                'A100 80 GB', 'NVIDIA H100 80GB HBM3': 'H100 80 GB', 'cpu': 'CPU'}
PLATFORM_DEVICE = {'v5e': 'TPU v5 lite', 'v6e': 'TPU v6 lite', 'l4': 'NVIDIA L4', 'a100': 'NVIDIA A100-SXM4-80GB',
                   'h100': 'NVIDIA H100 80GB HBM3', 'cpu': 'cpu'}

# Values of an earlier, independent count (the campaign ledger, working notes not in this repository) that the
# generator must reproduce; a mismatch stops the script.
MUST = {'processes': 13499, 'exit 0': 13495, 'exit 1, OOM': 4, 'samples': 67475, 'distinct targets': 230,
        'frozen sessions': 295, 'frozen local files': 261630, 'frozen local bytes': 51854099086}
# frozen local files and bytes of the 295 sessions in freeze 4ec185c5: freeze 68923012 had 260930 files and
# 50255319052 bytes; the 2026-11-17 freeze added 700 files (1598780034 bytes) to two main-study sessions, changed none


# ---------------------------------------------------------------------------------------------------------------------
# Formatting: rates one decimal; differences signed, bounds signed only when negative.

def pc(x):
  """A fraction as percent or points, one decimal; -0.0 prints as 0.0."""
  s = f'{100 * float(x):.1f}'
  return '0.0' if s in ('-0.0', '0.0') else s


def spc(x):
  """A difference: the estimate carries its sign."""
  s = pc(x)
  return s if s == '0.0' or s.startswith('-') else '+' + s


def rate_ci(r):
  return f'{pc(r.estimate)} [{pc(r.ci_low)}, {pc(r.ci_high)}]'


def diff_ci(r):
  return f'{spc(r.estimate)} [{pc(r.ci_low)}, {pc(r.ci_high)}]'


def sig3(x):
  x = float(x)
  if x == 0:
    return '0'
  s = f'{x:#.3g}'
  return s[:-1] if s.endswith('.') else s


def sig3_ci(r):
  return f'{sig3(r.estimate)} [{sig3(r.ci_low)}, {sig3(r.ci_high)}]' if float(r.estimate) != 0 or float(r.ci_high) != 0 \
      else '0'


def fint(n, tex=False):
  """Integers: no separator up to four digits, a thin space from five digits in LaTeX (none in CSV)."""
  n = int(n)
  if not tex or abs(n) < 10000:
    return str(n)
  return f'{n:,}'.replace(',', '\\,')


def usd3(x):
  return sig3(x)


TEX_CHARS = {'Å': '\\AA{}', '±': '$\\pm$', '→': '$\\rightarrow$', '†': '\\textsuperscript{\\dag}',
             '‡': '\\textsuperscript{\\ddag}', '≥': '$\\geq$', '×': '$\\times$', '§': '\\S{}',
             '≤': '$\\leq$', 'D\\_F': '$D_F$', 'D\\_T': '$D_T$'}


def tex(s):
  """Plain cell text to LaTeX: escapes, real minus signs, thin spaces from five digits."""
  s = str(s)
  s = s.replace('\\', '\\textbackslash{}').replace('%', '\\%').replace('&', '\\&').replace('_', '\\_').replace('#', '\\#')
  s = re.sub(r'(?<![\w\-.])(\d{5,})(?![\d.])', lambda m: fint(m.group(1), True), s)
  s = re.sub(r'(?<![\w\-$])-(?=\d)', '$-$', s)
  s = re.sub(r'"([^"]*)"', r"``\1''", s)
  for k, v in TEX_CHARS.items():
    s = s.replace(k, v)
  return s


def no_em_dash(text, where):
  if '\u2014' in text:
    raise SystemExit(f'em dash in {where}')
  if 'RC(C)' in text:
    raise SystemExit(f'"RC(C)" in {where} (decisions.md D1)')
  return text


# ---------------------------------------------------------------------------------------------------------------------
# Inputs

def sha_file(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
      h.update(b)
  return h.hexdigest()


def record(main, rel):
  SOURCES[rel] = sha_file(main / rel)
  return main / rel


def read(main, rel, **kw):
  p = record(main, rel)
  return pd.read_csv(p, low_memory=False, **kw)


def text(main, rel):
  return record(main, rel).read_text()


def load_freeze(main):
  """The final freeze's manifest: its SHA-256 must be the freeze identifier of the row of 2026-11-25."""
  p = main / FREEZE_DIR / 'manifest_sha256.tsv'
  h = sha_file(p)
  if h != FREEZE_ID:
    raise SystemExit(f'{p} is not freeze {FREEZE_ID[:12]} (got {h[:12]})')
  SOURCES[f'{FREEZE_DIR}/manifest_sha256.tsv'] = h
  for line in p.read_text().splitlines()[1:]:
    session, path, _, sha, _ = line.split('\t')
    FROZEN[f'results/af3/{session}/{path}'] = sha


def check_freeze(paths):
  """Every source under results/af3/ of a frozen session must be in the freeze with the same SHA-256."""
  bad = [p for p in paths if p.startswith('results/af3/') and not p.startswith('results/af3/.launcher/')
         and FROZEN.get(p) != SOURCES[p]]
  if bad:
    raise SystemExit(f'{len(bad)} source(s) under results/af3/ differ from freeze {FREEZE_ID[:12]} or are not in it: '
                     + ', '.join(bad[:5]))


def pick(df, **kw):
  """The one row matching kw; a key absent from the frame's columns is ignored (as in the guide's prototype)."""
  m = df
  for k, v in kw.items():
    if v is not None and k in m.columns:
      m = m[m[k] == v]
  if len(m) != 1:
    raise SystemExit(f'expected one row for {kw}, found {len(m)}')
  return m.iloc[0]


# ---------------------------------------------------------------------------------------------------------------------
# Figures: shared style and saver

def style():
  import matplotlib
  matplotlib.use('Agg')
  from matplotlib import font_manager
  path = font_manager.findfont('Arial', fallback_to_default=False)
  if pathlib.Path(path).name.lower() != 'arial.ttf':
    raise SystemExit(f'Arial not found (got {path})')
  SOURCES['font: ' + str(path)] = sha_file(path)
  import matplotlib.pyplot as plt
  plt.rcdefaults()
  plt.rcParams.update({
      'font.family': 'Arial', 'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS, 'xtick.labelsize': FS,
      'ytick.labelsize': FS, 'legend.fontsize': FS, 'legend.title_fontsize': FS, 'figure.titlesize': FS,
      'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.default': 'regular', 'mathtext.fontset': 'custom',
      'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.cal': 'Arial',
      'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
      'ytick.major.width': 0.6, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5, 'xtick.major.size': 2.5,
      'ytick.major.size': 2.5, 'lines.linewidth': 1.0, 'legend.frameon': False, 'axes.grid': False,
      'svg.hashsalt': 'af3', 'pdf.compression': 6, 'axes.unicode_minus': True})
  return plt


CLIPPED = {}        # figure name -> texts cut at the edges (checked at the end of main)
FIG_TEXTS = {}      # figure name -> [(text, fontsize)] collected before saving (tested: >= 8 pt)
FIG_SCRIPTS = {}    # figure name -> [(text, size of its smallest glyph)] of the drawn texts (tested: >= 8 pt)


YLAB_PAD_PT = 3.0      # gap between the top of an axis (or its panel title) and the y label written above it
SCRIPT_EXEMPT = {'figR1_cost'}    # reserve figure, printed neither in the paper nor in the supplement


def plain_log_ticks(axis):
  """Decimal labels on a log axis (0.0001, 0.01, 1, 10), as fig_fu13_l has them: the default 10^-4 prints its
  exponent as a superscript at 0.7 of the tick size, 6.3 pt at 9 pt (style round of 2026-11-20)."""
  from matplotlib.ticker import FuncFormatter
  axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


def glyph_ratio(t):
  """Smallest glyph of a text over its font size: 1 for plain text, 0.7 for a mathtext superscript or subscript."""
  s = t.get_text()
  s2, ismath = t._preprocess_math(s)
  if ismath is not True:
    return 1.0
  from matplotlib.mathtext import MathTextParser
  fp = t.get_fontproperties().copy()
  fp.set_size(10.0)
  g = MathTextParser('path').parse(s2, 72, fp).glyphs
  return min(x[1] for x in g) / 10.0 if g else 1.0


def ylabel_top(fig, ax, label, grow=True, align=None):
  """A general rule of the figures: no rotated axis label, so that every label reads without turning the page, except the
  y label of Fig. 3(a) (fig_fu13), which runs along its axis since ISC round 24 (ROTATED_YLABEL_OK). The y
  label is written horizontally above its axis, left-aligned with the left edge of the y tick labels, at the top of the
  panel (above the panel title where there is one). With
  grow, the figure grows at the top by the room the label needs, so every axes keeps its size and place in inches;
  without it, the caller has made the room. With align (a list of axes), the label starts at the leftmost tick-label
  edge of those axes, so stacked panels have their labels in one column. Call it last, when the layout is final; save()
  stops if the label meets another text, a legend or an axes, or if an axis label outside ROTATED_YLABEL_OK is rotated."""
  fs = ax.yaxis.label.get_fontsize()
  ax.set_ylabel('')

  def taller(add_in):
    W, H = fig.get_size_inches()
    H2 = H + add_in
    poss = [(a, a.get_position()) for a in fig.axes]
    fig.set_size_inches(W, H2)
    for a, q in poss:
      a.set_position([q.x0, q.y0 * H / H2, q.width, q.height * H / H2])

  def place():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    yb = ax.yaxis.get_tightbbox(r)          # ticks and tick labels (the top tick label may stand above the axis)
    x0, y0 = yb.x0, max(ax.bbox.y1, yb.y1)
    if align:
      x0 = min(a.yaxis.get_tightbbox(r).x0 for a in align)
    for tt in (ax.title, ax._left_title, ax._right_title):      # titles set with loc='left' are _left_title
      if tt.get_text().strip():
        y0 = max(y0, tt.get_window_extent(r).y1)
    y0 += YLAB_PAD_PT * fig.dpi / 72
    return fig.text(x0 / fig.bbox.width, y0 / fig.bbox.height, label, ha='left', va='bottom', fontsize=fs), r

  if grow:
    taller((YLAB_PAD_PT + 1.3 * fs) / 72)
  t, r = place()
  # a legend of the figure anchored at its top (Fig. S1) moves up with the top: grow until the label clears it
  for _ in range(3):
    bb = t.get_window_extent(r)
    low = [g.get_window_extent(r).y0 for g in fig.legends if g.get_window_extent(r).overlaps(bb)]
    if not low or not grow:
      break
    t.remove()
    taller((bb.y1 - min(low)) / fig.dpi + YLAB_PAD_PT / 72)
    t, r = place()
  fig._top_ylabels = getattr(fig, '_top_ylabels', []) + [t]
  return t


FIG_EDGE_PT = 2.0      # ISC round 24 of 2026-12-21: the same white margin at the left and right edges of Figs. 1 to 4


def edge_axes(fig, ax, center=False):
  """ISC round 24 of 2026-12-21: sets the left and right sides of ax so that its y tick labels start FIG_EDGE_PT from the
  left edge of the figure and its right side (with the x tick labels) ends FIG_EDGE_PT from the right edge. With center,
  the room at the right equals the room at the left, so the axes stand in the middle of the figure. The size of the
  figure, the size of the text, and the vertical position of the axes do not change."""
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  W, m = fig.bbox.width, FIG_EDGE_PT * fig.dpi / 72
  left = m + ax.bbox.x0 - min(t.get_window_extent(r).x0 for t in ax.get_yticklabels())     # without the y label
  right = left if center else m + max(0.0, max(t.get_window_extent(r).x1 for t in ax.get_xticklabels()) - ax.bbox.x1)
  q = ax.get_position()
  ax.set_position([left / W, q.y0, 1 - (left + right) / W, q.height])


def figure_saver(out):
  plt = style()
  d = out / 'figures'
  d.mkdir(parents=True, exist_ok=True)

  def save(fig, name, role, what):
    from matplotlib.text import Text
    texts = [(t.get_text(), t.get_fontsize()) for t in fig.findobj(Text) if t.get_text().strip()]
    small = [t for t in texts if t[1] < 8]
    if small:
      raise SystemExit(f'{name}: text below 8 pt: {small[:3]}')
    w = round(fig.get_size_inches()[0], 2)
    if w not in WIDTHS:
      raise SystemExit(f'{name}: width {w} in is not 3.5 or 7.16')
    for t, _ in texts:
      no_em_dash(t, name)
    FIG_TEXTS[name] = texts
    # No rotated axis label outside ROTATED_YLABEL_OK (ylabel_top writes y labels above the axis)
    for ax in fig.axes:
      for lab in (ax.xaxis.label, ax.yaxis.label):
        if (lab.get_visible() and lab.get_text().strip() and round(lab.get_rotation()) % 360
                and not (name in ROTATED_YLABEL_OK and lab is ax.yaxis.label)):
          raise SystemExit(f'{name}: rotated axis label {lab.get_text()!r}; use ylabel_top')
    # text cut at the figure's edges (reading note R89, 2026-11-12): every drawn text must lie inside the page
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()     # tick labels of ticks outside the view limits are kept by matplotlib but not drawn
    for ax in fig.axes:
      for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        lo, hi = min(lim), max(lim)
        for minor in (False, True):
          ticks = axis.get_minor_ticks() if minor else axis.get_major_ticks()
          locs = axis.get_minorticklocs() if minor else axis.get_majorticklocs()
          for k, tk in enumerate(ticks):
            if k >= len(locs) or not (lo - 1e-9 * abs(hi - lo) <= locs[k] <= hi + 1e-9 * abs(hi - lo)):
              hidden.update({id(tk.label1), id(tk.label2)})
    # superscripts and subscripts (mathtext) print at 0.7 of their text's size: they too must reach 8 pt
    scripts = [(t.get_text(), round(t.get_fontsize() * glyph_ratio(t), 2)) for t in fig.findobj(Text)
               if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    small = [t for t in scripts if t[1] < 8]
    if small and name not in SCRIPT_EXEMPT:
      raise SystemExit(f'{name}: superscript or subscript below 8 pt: {small[:3]}')
    FIG_SCRIPTS[name] = scripts
    # a y label written above its axis (ylabel_top) must meet no other text, legend or axes
    if getattr(fig, '_top_ylabels', None):
      from matplotlib.legend import Legend
      own = {id(t) for t in fig._top_ylabels}
      legs = list(fig.findobj(Legend))
      inleg = {id(t) for g in legs for t in g.findobj(Text)}
      others = [(o.get_text()[:30], o.get_window_extent(rend)) for o in fig.findobj(Text)
                if o.get_visible() and o.get_text().strip() and id(o) not in own | hidden | inleg]
      others += [('legend', g.get_window_extent(rend)) for g in legs]
      others += [('axes', a.bbox) for a in fig.axes]
      for t in fig._top_ylabels:
        bb = t.get_window_extent(rend)
        hit = [k for k, ob in others if bb.overlaps(ob)]
        if hit:
          raise SystemExit(f'{name}: the y label {t.get_text()!r} above the axis meets {hit[:3]}')
    cut = []
    for t in fig.findobj(Text):
      if not (t.get_visible() and t.get_text().strip()) or id(t) in hidden:
        continue
      bb = t.get_window_extent(rend)
      if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
        cut.append((t.get_text()[:30], round(bb.x0, 1), round(bb.y0, 1), round(bb.x1 - W, 1), round(bb.y1 - H, 1)))
    # The same check at the PDF backend's text metrics: Agg measured Fig. 1's legend
    # inside the page, while in the PDF, which the paper includes, it overran both edges by about 2 pt. Offset boxes
    # (Fig. 1's legend, whose keys are not Text) and legends are checked whole; their own texts are placed only when
    # drawn, so they are left to the box.
    from matplotlib import cbook
    from matplotlib.backend_bases import _get_renderer
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.legend import Legend
    from matplotlib.offsetbox import OffsetBox
    canvas = fig.canvas
    with cbook._setattr_cm(fig, dpi=72):
      prend = _get_renderer(fig, FigureCanvasPdf(fig).print_pdf)
      PW, PH = fig.bbox.width, fig.bbox.height
      obs = list(fig.findobj(Legend)) + [a for c in [fig, *fig.axes] for a in c.artists if isinstance(a, OffsetBox)]
      inbox = {id(t) for a in obs for t in a.findobj(Text)}
      boxes = [(t.get_text()[:30], t) for t in fig.findobj(Text)
               if t.get_visible() and t.get_text().strip() and id(t) not in hidden and id(t) not in inbox]
      boxes += [(f'{type(a).__name__} box', a) for a in obs]
      for label, a in boxes:
        bb = a.get_window_extent(prend)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > PW + 0.5 or bb.y1 > PH + 0.5:
          cut.append(('PDF: ' + label, round(bb.x0, 1), round(bb.y0, 1), round(bb.x1 - PW, 1), round(bb.y1 - PH, 1)))
    fig.set_canvas(canvas)
    if cut:
      CLIPPED[name] = cut
    fig.savefig(d / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None, 'Producer': None, 'Creator': None})
    fig.savefig(d / f'{name}.png', dpi=300, metadata={'Software': None})
    plt.close(fig)
    ASSETS[f'figures/{name}'] = (role, what)
  return plt, save


def write_csv(out, name, df, role, what):
  d = out / 'tables'
  d.mkdir(parents=True, exist_ok=True)
  df = df.reset_index(drop=True)
  body = df.to_csv(index=False, lineterminator='\n')
  no_em_dash(body, name)
  (d / f'{name}.csv').write_text(body)
  ASSETS[f'tables/{name}.csv'] = (role, what)


# Supplementary tables with a short title (reading note R84, 2026-11-11): the rest of the former caption opens the note
FIG_PERT = 'FIGREFPERT'   # placeholder that write_table turns into Fig.~\\ref{fig:s-perturbation} after escaping
NOTE_REFS = {FIG_PERT: 'Fig.~\\ref{fig:s-perturbation}', 'SECREFQTWO': 'Supplementary Section~\\ref{S-sec:s-main-q2}',
             'SECREFFUFOURTEEN': 'Section~\\ref{sec:s-fu14}', 'SECREFFUTABLE': '\\ref{S-tab:followups-isc}', 'SECREFFUTHIRTEEN': 'Section~\\ref{sec:s-fu13}',
             'FIGREFFUTHIRTEENB': 'Fig.~\\ref{fig:fu13}(b)', 'SECREFWINNERS': 'Table~\\ref{tab:s-winners}',
             'TABREFQTWO': 'Table~\\ref{tab:q2}', 'SECREFCONTRASTS': 'Section~\\ref{sec:contrasts}',
             'SUPPTABQTWO': 'Supplementary Table~\\ref{S-tab:q2}', 'TABREFPROV': 'Table~\\ref{tab:s-provisioning}', 'SUPPTABFUSIXTEEN': 'Supplementary Table~\\ref{S-tab:s-fu16}',
             'SUPPTABFUFOURTEENCOST': 'Supplementary Table~\\ref{S-tab:s-fu14-cost}',
             'TABREFFUTHREEQTHREEDIFF': 'Table~\\ref{tab:s-fu03-q3diff}',
             '<results of part B>': '\\placeholder{results of part B}'}     # ISC version of 2026-12-08, second round: filled in after part B


def note_refs(t):
  for k, v in NOTE_REFS.items():
    t = t.replace(k, v)
  return t


# ISC round 13 of 2026-12-19 (notes 1, 9, 10, and 15 of Lorenzo): one sign for each meaning of a cell without a number,
# in every LaTeX table of the paper and the supplement. The switch EMPTY_CELL gives the sign of a cell where the measure
# does not apply or there is nothing to measure: '' (the default) prints an empty cell, 'n/a' prints n/a; the notes of
# the tables that hold such cells follow the switch (empty_note). An arm or a seed that did not run prints NOT_RUN. "none"
# keeps its own meaning (no returned ligand changed, Tables II and VI of the paper). The CSV twins keep their cells.
EMPTY_CELL = ''
NOT_RUN = 'not run'
NA_SIGNS = ('n/a', '--')


def empty_cells(df):
  """The LaTeX twin of a table: every cell that prints n/a or -- (the measure does not apply, or there is nothing to
  measure) prints EMPTY_CELL."""
  return df.map(lambda v: EMPTY_CELL if isinstance(v, str) and v.strip() in NA_SIGNS else v)


# the note sentence of the tables whose cells that do not apply were already empty before round 13; the switch covers
# the five tables of note 1 (Tables II, IV, and VI of the paper, TS_returned, and TS_winners_ext)
EMPTY_NOTE = 'Empty cells do not apply.'


def empty_note(empty='Empty cells do not apply.', na='n/a means not applicable.'):
  """The sentence of a table note that explains the cells of EMPTY_CELL, in the words of the switch."""
  return empty if EMPTY_CELL == '' else na


def write_note(out, name, notes, role, what):
  """tables/<name>_note.tex alone, for a table whose tabular another float already prints with its own note (the
  appendix of the main paper keeps a short note; the supplement keeps the full one). Same escaping as write_table."""
  nb = f'% {name}, note below the table. Generated by analysis/paper_assets_isc.py; do not edit.\n' + \
      note_refs(tie_pairs(' '.join(tex(n) for n in notes))) + '\n'
  no_em_dash(nb, f'{name}_note')
  (out / 'tables' / f'{name}_note.tex').write_text(nb)
  ASSETS[f'tables/{name}_note.tex'] = (role, what)
SHORT_CAPTIONS = {
    'TS_pert_five': ('Exploratory (c) at five seeds', 'Columns give the ranking-score difference over the margin, the flip '
                     'rate of the simple model, and the observed flip rate, in %, with 95% intervals, for '
                     'Follow-up 12\'s pairs at seeds 1 to 5.'),
    'TIV_followups': ('Follow-ups 1 to 33', 'Follow-ups lie outside the pre-registered study, and FU10, FU11, and '
                      'FU13 to FU33 have OSF addenda. Rates are in %, and differences are in points. "Minus '
                      'recompile X" subtracts the recompilation rate on X.'),
                      # v2k of 2026-11-27 (meta M-07, M-66): Follow-up 9 named; section 11 applies to FU4's HWh(G,C)
                      # ISC round 9 of 2026-12-19: follow-ups 29 to 33 (one OSF addendum, row of 2026-12-18)
    'TS_fu03_s11': ('Follow-up 3: the section 11 reading and related comparisons', 'Differences are in points, with '
                    '95% intervals. Contrasts use seeds 1 and 2, and recompilation uses seeds 1 to 5 unless the row '
                    'says otherwise. Platform and precision are readings of the section 11 rule.'),
    # ISC version of 2026-12-08 (reading of 2026-12-06, items S60 and R13-19): italic n (small capitals printed N)
    'TS_fu03_q3': ('Follow-up 3, Q3: success rate over the first $n$ seeds', 'Cells give the success rate of the '
                   'main output over the first $n$ seeds on 60 targets, in %. Spread is the largest '
                   'minus the smallest rate. The Xeon did not run seeds 3 to 5.'),   # ISC round 13 (note 15): not run
    # ISC round 11 of 2026-12-19 (H22b-C51): the symbols n, t, and s in italics in these notes and in the headers of
    # their tables (italic_symbols), as in the text
    'TS_fu03_q3diff': ('Follow-up 3, Q3: differences in success rate', 'Cells give differences in success rate for '
                       'every pair that includes the A100, in points, with 95% intervals. Q3 asks for the smallest '
                       '$n$ at which every interval lies within ±2 points. The Xeon did not run seeds 3 to '
                       '5.'),   # ISC round 13 of 2026-12-19 (note 15 of Lorenzo): the cells of n = 3 to 5 say not run
    # ISC round 10 of 2026-12-19: the note says why the arguments count twice (the note of Table S7 does not)
    # ISC round 19 of 2026-12-20: the values are the largest over the processes of each bucket (analysis/cost.py,
    # memory_table: max per bucket), not medians
    'TS_fu03_memory': ('Follow-up 3, M7: device memory of the A100 arms', 'Memory values are the largest over the '
                       'processes of each token bucket. Process counts include the 10 warm reruns of the A100 arm. '
                       # ISC round 21 of 2026-12-21: analysis/cost.py (memory_table) counts every process of a bucket,
                       # warm reruns included (a100_20261018/memory.csv: 610 A100 processes, 600 with a fresh cache)
                       'On GPUs, the compiled peak already includes the '
                       'arguments, so peak plus arguments counts them twice.'),
    'T_rules': ('Reporting rules', 'This post hoc analysis is descriptive. Cells give top-1 flip rates, in %, per '
                'prediction at one seed and per target at five seeds. Tie gives the share of units tied on either '
                'side. ' + EMPTY_NOTE),   # ISC round 13 of 2026-12-19 (note 15 of Lorenzo)
    # ISC version of 2026-12-08 (items SG8 and R14-27): "Reporting rules", the name of Section X and of Table S4
    'TS_rules_seeds': ('Reporting rules: AlphaFold~3\'s own rule', 'Flips are in %, and Minus $n = 1$ is in points. '
                       # ISC round 21 of 2026-12-21: recompilation on the L4 has seeds 1 to 5 (analysis/ranking_rules.py)
                       'Consecutive $n$-seed blocks are disjoint within seeds 1 to 20 (1 to 5 for recompilation).'),
    'TS_rules_ties': ('Reporting rules: tie rule', 'Cells give top-1 flips, in %, when ties within $t$ are declared.'),
    'TS_rules_tieshare': ('Reporting rules: share of ties and disjoint sets', 'Each cell gives the % of units with a tie '
                          'declared on either side, then the % of units whose reported sets are disjoint.'),
    'TS_rules_rounded': ('Reporting rules: full-precision against two-decimal score', 'The table gives the top-1 flip and the success flip, in %, '
                         'when ranking by the full-precision score and by the two-decimal score. Differences are the '
                         'two-decimal minus the full-precision top-1 flip, in points. Ties go to the lowest seed and '
                         'sample.'),   # ISC round 20 of 2026-12-20: the sign of Difference (b.difference of the
                         # two-decimal row, against ranking_score); ISC round 21 of 2026-12-21: the unit
                         # covers the success flips as well; 42 words
    'TS_rules_model': ('Exploratory: observed top-1 flip rate against two models', 'The table gives the observed top-1 flip '
                       'rate, in %, against the resampling model and the simple model of '
                       f'{FIG_PERT}. '
                       'The resampling model adds the score shifts of another target to the scores sample by sample '
                       'and averages over the other targets.'),   # ISC round 20 of 2026-12-20: the shift vector is
                       # added whole (ranking_rules.flip_matrix), not summed; 42 words
    'TS_campaign_changed': ('Campaign simulation: reported samples that change', 'Cells give the % of jobs whose '
                            'reported sample changes when a share $s$ of jobs leaves the home device.'),
    'TS_campaign_points': ('Campaign simulation: success-rate difference', 'Cells give the success-rate change, in points, '
                           'when a share $s$ of jobs leaves the home device.'),
    # ISC round 10 of 2026-12-19: the caption says that the campaign table stops at Follow-up 12, as its rows do
    # ISC round 13 of 2026-12-19: "final-freeze sessions", so that the note keeps 43 words with its empty-cell sentence
    'TS_campaign': ('The campaign through Follow-up 12 by label and by device', 'Label rows count final-freeze sessions '
                    'through Follow-up 12.'),
    'TS_provisioning': ('Provisioning by arm and follow-up', 'Columns give each arm\'s sessions, processes, machine '
                        'type, zones or regions, and provisioning model. Multi-region arms add the zone count, and '
                        'arms with several models give sessions per model in launch order. ' + EMPTY_NOTE),   # round 13
}


# Supplement-only tables laid out for 8 pt (style round of 2026-11-20: no table of the supplement prints below 8 pt),
# by paper/tools/table_layout.py, which also reads the cells back and stops if any changed. Keyword arguments of its
# layout(): wrap (printed characters per header line), spec (P{w}: ragged-right paragraph column), stack (each item
# of a "a; b" list on its own line), longtable (breaks across pages, header repeated). Tables of the main text are
# never laid out here.
SUPP_LAYOUT = {
    'TS_provisioning': dict(spec='@{}lrrP{3.0cm}P{5.5cm}P{3.2cm}@{}', longtable=True),
    # ISC round 21 of 2026-12-21: "[95% interval]" is wider than "[95% CI]", so TS_winners wraps its header too
    'TS_winners': dict(wrap=10),
    'TS_winners_ext': dict(wrap=10),
    # ISC round 21 of 2026-12-21: the seed rows (heading and four rows) stay on one page, with the note below them
    'TS_pilot_decision': dict(longtable=True, keep=3, note=True),
    'TS_fu03_memory': dict(wrap=10),
    'TS_fu13_checks': dict(spec='@{}P{150pt}P{280pt}l@{}'),
    # ISC version of 2026-12-08 (reading of 2026-12-06, items S81 and R14-34): one spanning header per representation,
    # and the pair's name alone in each column
    'TS_fu13_l': dict(wrap=10, group=(
        lambda c: {'single': 'Single representation', 'pair': 'Pair representation'}.get(c.rsplit(', ', 1)[-1]),
        lambda c: c.rsplit(', ', 1)[0],
        lambda g, c: f'{c}, {g.split(" ")[0].lower()}')),
    'TS_fu15_rc': dict(wrap=14),     # ISC round 21 of 2026-12-21: the heading of the last column on three lines
    'TS_fu19_rc': dict(wrap=24),     # ISC round 20 of 2026-12-20: the heading of the last column on two lines
    # ISC version of 2026-12-08: the arms column holds the arms' full names, set as a paragraph column
    # ISC round 31 of 2026-12-22 (reading notes, Table S113): the follow-up numbers right-aligned with their heading
    'TS_fu23': dict(spec='@{}P{2.4cm}P{6.0cm}lrlr@{}'),
    'TS_rules_seeds': dict(wrap=10),
    'TS_campaign_changed': dict(stack={7: 'semicolon'}),
    'TS_campaign_points': dict(stack={7: 'semicolon'}),
    # ISC round 8 of 2026-12-17: the total stays on the page of the two rows before it
    'TS_campaign': dict(wrap=8, longtable=True, keep=2),
    # median above 90th percentile in every cell; 5 pt between columns, so the table fits the rotated page unscaled
    # (8 pt until ISC round 21 of 2026-12-21, when the values got their trailing zeros back)
    'TS_m4_m5': dict(wrap=16, gap='2pt', spec='@{}' + '@{\\hspace{5pt}}'.join(['P{58pt}', 'P{58pt}', 'r'] + ['l'] * 6) + '@{}',
                     stack={j: 'bar' for j in range(3, 9)}, longtable=True),
    'TS_fu28': dict(wrap=13, spec='@{}P{2.3cm}llllP{4.6cm}@{}'),
    # ISC round 9 of 2026-12-19: follow-ups 29 to 33. TS_fu29 as TS_fu28; TS_fu31 with the arm and the reading as
    # ragged-right paragraph columns; TS_fu32 with the contrast as a paragraph; TS_fu33 with the arm and the error as
    # paragraphs. TS_fu30 keeps its plain columns.
    'TS_fu29': dict(wrap=13, spec='@{}P{2.3cm}llllP{4.6cm}@{}'),
    'TS_fu31': dict(wrap=12, spec='@{}P{2.6cm}lllllP{3.4cm}@{}'),
    'TS_fu32': dict(wrap=10, spec='@{}P{4.1cm}llll@{}'),
    'TS_fu33': dict(wrap=11, spec='@{}P{2.2cm}rrP{2.0cm}rrrrrr@{}'),     # ISC round 10 of 2026-12-19: two bfloat16 columns
}


@functools.lru_cache(maxsize=None)
def table_layout():
  """paper/tools/table_layout.py of this checkout (the same rules lay out the relabeled tables of the supplement)."""
  import importlib.util
  spec = importlib.util.spec_from_file_location('table_layout', REPO / 'paper' / 'tools' / 'table_layout.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def italic_symbols(df):
  """ISC round 11 of 2026-12-19 (H22b-C51): the LaTeX twin of a table whose headers name the symbols n (seeds), t (tie
  tolerance), or s (share of jobs moved): each symbol, and each "symbol = value", in math italics, as in the text. Only
  a header that is the symbol alone or a "symbol = value" pair changes, so words keep their roman letters. The CSV
  twins keep the plain headers."""
  def head(c):
    c = str(c)
    if c in ('n', 't', 's'):
      return f'${c}$'
    return re.sub(r'(?<![\w$])([nts]) = ([0-9.]+)(?![\w$])', r'$\1 = \2$', c)
  return df.rename(columns=head)


def italic_symbol_cells(df):
  """ISC round 12 of 2026-12-19 (decision 3): the LaTeX twin of a table whose cells hold a "symbol = value" pair of the
  symbols of italic_symbols (as "success at n = 2"): each pair in math italics, by the same rule as the headers. The
  CSV twin keeps the plain cells."""
  def cell(v):
    if not isinstance(v, str):
      return v
    return re.sub(r'(?<![\w$])([nts]) = ([0-9.]+)(?![\w$])', r'$\1 = \2$', v)
  return df.map(cell)


XLA_ATTENTION = re.compile(r'\bxla(?= attention)')


def code_names(s):
  # ISC round 21 of 2026-12-21: AlphaFold 3's option value xla in typewriter type before "attention", as in the text; the
  # comment lines and the CSV twins keep the plain word
  return '\n'.join(x if x.startswith('%') else XLA_ATTENTION.sub(r'\\texttt{xla}', x) for x in s.split('\n'))


# ISC round 31 of 2026-12-22 (reading notes, Tables IV, V, S7, and S93): the numbers of a column stand digit under
# digit. Each function below takes the LaTeX cells of one column and returns them with invisible digits, or with marks
# outside the width of the cell. The printed digits and signs do not change. write_table applies these functions to the
# LaTeX twin only (keyword align).
def phantom_digits(k):
  return f"\\phantom{{{'0' * k}}}" if k else ''


def pad_decimals(cells):
  """Pads the plain decimal numbers of a column on the right to the most decimals among them, so that the decimal points
  of a right-aligned column stand in line. Every other cell, an integer included, stays as it is."""
  found = [re.fullmatch(r'\d+\.(\d+)', c) for c in cells]
  most = max((len(m.group(1)) for m in found if m), default=0)
  return [c + phantom_digits(most - len(m.group(1))) if m else c for c, m in zip(cells, found)]


def pad_integers(cells):
  """Pads the cells of a column that start with a number, or with a number in parentheses, on the left to the most
  digits before the decimal point, so that the decimal points of a centered or left-aligned column stand in line."""
  found = [re.match(r'\(?(\d+)', c) for c in cells]
  most = max((len(m.group(1)) for m in found if m), default=0)
  return [phantom_digits(most - len(m.group(1))) + c if m else c for c, m in zip(cells, found)]


def hang_marks(cells):
  """Puts an asterisk or a double dagger at the end of a cell outside the width of the cell."""
  return [re.sub(r'(\*|\\textsuperscript\{\\ddag\})$', lambda m: f'\\rlap{{{m.group(1)}}}', c) for c in cells]


def hang_ranges(cells):
  """Puts the dash and the second number of a range outside the width of the cell, so that the first number stands in
  line with the single numbers of the column. The column to the right must be empty in that row."""
  return [re.sub(r'^([\d.]+)(--[\d.]+)$', r'\1\\rlap{\2}', c) for c in cells]


def write_table(out, name, df, caption, role, notes=(), colspec=None, tex_df=None, head=None, align=None):
  """tables/<name>.csv (plain cells), tables/<name>.tex (the tabular with booktabs only, so a box around it has the
  tabular's natural width) and, with notes, tables/<name>_note.tex (the note text only; the paper inputs it below the
  table with \\isctablenote). head: LaTeX header lines in place of the one header row of column names. align: column
  name -> functions such as pad_decimals, applied in order to the LaTeX cells of that column (group rows excluded)."""
  write_csv(out, name, df, role, caption)
  if name in SHORT_CAPTIONS:
    caption, moved = SHORT_CAPTIONS[name]
    notes = [moved, *notes]
  t = (tex_df if tex_df is not None else df).reset_index(drop=True)
  cols = list(t.columns)
  spec = colspec or ('l' * len(cols))
  lines = [f'% {name}. Generated by analysis/paper_assets_isc.py; do not edit.', f'% Role: {role}',
           '\\begin{tabular}{@{}' + spec + '@{}}', '\\toprule',
           *(head or [' & '.join(tex(reader_label(c)) for c in cols) + ' \\\\']), '\\midrule']
  for row in t.itertuples(index=False):
    cells = ['' if (isinstance(v, float) and math.isnan(v)) else str(int(v)) if (isinstance(v, float) and v.is_integer())
             else str(v) for v in row]
    if cells[0].startswith('\\GROUP '):
      lines.append(f'\\multicolumn{{{len(cols)}}}{{@{{}}l}}{{\\emph{{{tex(reader_label(cells[0][7:]))}}}}} \\\\')
      continue
    if cells[0].startswith('\\INDENT '):     # a row that qualifies the row above it, indented by a quad
      cells[0] = '\\quad ' + tex(reader_label(cells[0][8:]))
      lines.append([cells[0]] + [tex(reader_label(c)) for c in cells[1:]])
      continue
    if any(c.startswith('\\INDENT ') for c in cells[1:]):   # ISC round 4 of 2026-12-09: an indented cell in another column
      lines.append([('\\quad ' + tex(reader_label(c[8:]))) if c.startswith('\\INDENT ') else tex(reader_label(c))
                    for c in cells])
      continue
    lines.append([tex(reader_label(c)) for c in cells])
  rows = [x for x in lines if isinstance(x, list)]
  for c, functions in (align or {}).items():
    for f in functions:
      for x, v in zip(rows, f([x[cols.index(c)] for x in rows]), strict=True):
        x[cols.index(c)] = v
  lines = [' & '.join(x) + ' \\\\' if isinstance(x, list) else x for x in lines]
  lines += ['\\bottomrule', '\\end{tabular}']
  body = '\n'.join(lines) + '\n'
  if name in SUPP_LAYOUT:
    body = table_layout().layout(body, name=name, **SUPP_LAYOUT[name])
  body = body.replace('<results of part B>', NOTE_REFS['<results of part B>'])     # ISC 2026-12-08: part B, to be filled in
  if name in SUPP_ONLY_POINTERS:
    body = SUPP_POINTER_RE.sub(lambda m: '\\supponly{' + m.group(0) + '}', body)
  if '<results of' in body:
    raise SystemExit(f'{name}: the placeholder of part B was not replaced')
  body = code_names(body)
  no_em_dash(body, name)
  (out / 'tables' / f'{name}.tex').write_text(body)
  ASSETS[f'tables/{name}.tex'] = (role, caption)
  note = out / 'tables' / f'{name}_note.tex'
  if notes:
    nb = f'% {name}, note below the table. Generated by analysis/paper_assets_isc.py; do not edit.\n' + \
        note_refs(tie_pairs(' '.join(tex(n) for n in notes))) + '\n'
    nb = code_names(nb)
    no_em_dash(nb, f'{name}_note')
    note.write_text(nb)
    ASSETS[f'tables/{name}_note.tex'] = (role, f'note below {name}')
  elif note.exists():
    note.unlink()
  CAPTIONS[TABLE_MACROS[name]] = code_names(tex(caption))


# ISC round 13 of 2026-12-19 (note 18 of Lorenzo): the appendix of the paper prints the follow-up table that the
# supplement prints, without the pointers into the supplement (as "(Fig. S3)" in row 8). The LaTeX twin wraps each such
# pointer in \supponly{...}: supplement.tex prints its argument, main.tex drops it. The CSV twin keeps the plain cells.
SUPP_ONLY_POINTERS = {'TIV_followups'}
SUPP_POINTER_RE = re.compile(r' \((?:Fig|Table|Section)s?\.~?\s?S\d+\)')


CAPTIONS = collections.OrderedDict()     # LaTeX macro name (without backslash) -> caption text (LaTeX)
TABLE_MACROS = {'TS_fu03_q3': 'capTabSFuThreeQThree', 'TS_fu03_q3diff': 'capTabSFuThreeQThreeDiff',
                'TS_fu03_s11': 'capTabSFuThreeSecEleven', 'TS_mainout': 'capTabSMainOut', 'TS_ties11': 'capTabSTiesEleven',
                'TS_fu03_memory': 'capTabSFuThreeMemory', 'TS_pert_five': 'capTabSPertFive', 'T_rules': 'capTabRules', 'TS_rules_seeds': 'capTabSRulesSeeds',
                'TS_rules_ties': 'capTabSRulesTies', 'TS_rules_tieshare': 'capTabSRulesTieShare',
                'TS_rules_rounded': 'capTabSRulesRounded', 'TS_rules_model': 'capTabSRulesModel',
                'TS_campaign_changed': 'capTabSCampChanged', 'TS_campaign_points': 'capTabSCampPoints',
                'TI_arms': 'capTabArms', 'TII_headline': 'capTabHeadline', 'TIII_q2': 'capTabQtwo', 'TIII_q2_body': 'capTabQtwoBody',
                'TIV_followups': 'capTabFollowups', 'TS_campaign': 'capTabCampaign',
                'TS_provisioning': 'capTabProvisioning', 'TS_fu13_checks': 'capTabSFuThirteenChecks',
                'TS_fu13_p': 'capTabSFuThirteenP', 'TS_fu13_eps': 'capTabSFuThirteenEps', 'TS_fu13_l': 'capTabSFuThirteenL',
                'TS_fu13_f': 'capTabSFuThirteenF', 'TS_fu13_df': 'capTabSFuThirteenDF', 'TS_fu13_cost': 'capTabSFuThirteenCost',
                'TS_fu14_checks': 'capTabSFuFourteenChecks', 'TS_fu14_agree': 'capTabSFuFourteenAgree',
                'TS_fu14_df': 'capTabSFuFourteenDF', 'TS_fu14_sec': 'capTabSFuFourteenSec', 'TS_fu14_f': 'capTabSFuFourteenF',
                'TS_fu14_success': 'capTabSFuFourteenSuccess', 'TS_fu14_cost': 'capTabSFuFourteenCost',
                'TS_fu14_memory': 'capTabSFuFourteenMemory', 'TIII_repro': 'capTabRepro', 'TS_e_summary': 'capTabSESummary',
                'TS_returned': 'capTabSReturned', 'TS_m4_m5': 'capTabSStructure', 'TS_rare': 'capTabSRare', 'TS_winners': 'capTabSWinners',
                'TS_winners_ext': 'capTabSWinnersExt', 'TS_pb_flips': 'capTabSPbFlips', 'TS_best25': 'capTabSBestTwentyFive', 'TS_gtat': 'capTabSGtat', 'TS_detpairs': 'capTabSDetpairs',
                'TS_fu15_rc': 'capTabSFuFifteenRC', 'TS_fu15_df': 'capTabSFuFifteenDF', 'T_beyond': 'capTabBeyond',
                'TS_fu16': 'capTabSFuSixteen', 'TS_fu17_cells': 'capTabSFuSeventeenCells',
                'TS_fu17_pairs': 'capTabSFuSeventeenPairs', 'TS_fu18': 'capTabSFuEighteen',
                'TS_fu19_rc': 'capTabSFuNineteenRC', 'TS_fu19_df': 'capTabSFuNineteenDF', 'TS_fu20': 'capTabSFuTwenty',
                'TS_fu21': 'capTabSFuTwentyOne', 'TS_fu22': 'capTabSFuTwentyTwo', 'TS_fu23': 'capTabSFuTwentyThree',
                'TS_fu24': 'capTabSFuTwentyFour', 'TS_fu25': 'capTabSFuTwentyFive', 'TS_fu26': 'capTabSFuTwentySix',
                'TS_fu27': 'capTabSFuTwentySeven', 'TS_fu22_27_runs': 'capTabSFuTwentyTwoRuns',
                'TS_fu28': 'capTabSFuTwentyEight',
                # ISC round 9 of 2026-12-19: follow-ups 29 to 33
                'TS_fu29': 'capTabSFuTwentyNine', 'TS_fu30': 'capTabSFuThirty', 'TS_fu31': 'capTabSFuThirtyOne',
                'TS_fu32': 'capTabSFuThirtyTwo', 'TS_fu33': 'capTabSFuThirtyThree',
                # ISC round 20 of 2026-12-20: the inputs of the pilot decision
                'TS_pilot_decision': 'capTabSPilotDecision', 'TS_pilot_margins': 'capTabSPilotMargins',
                # ISC round 21 of 2026-12-21: the margins of the pilot comparisons with and without a top-1 flip
                'TS_pilot_flip_margins': 'capTabSPilotFlipMargins'}


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 1, design

COLMAP = {'V5': 'V5', 'V6': 'V6', 'V6h': 'V6', 'G': 'G', 'GT': 'G', 'Gd': 'G', 'Gh': 'G', 'A': 'A', 'AT': 'A', 'Ah': 'A',
          'H': 'H', 'C': 'C'}
FIG1_COLS = ['V5', 'V6', 'G', 'A', 'H', 'C']
# (key, row label, source, runs per column (2: r1 and r2, 1: one run), targets, seeds shown). Checked against the
# source in fig1_runs(); FU8's seeds 6 to 20 and FU12's seeds 3 to 5 extend the main study's seeds 1 to 5 and 1 to 2.
# FU8 prints as two rows there (ISC round 21 of 2026-12-21), because its arms ran twice on seeds 1 to 5 and once on 6 to 20.
STUDIES = [
    ('main', 'Main study', MAINV2, {'V5': 2, 'V6': 2, 'G': 2, 'C': 1}, 60, 5),
    ('memlimit', 'Memory limit', f'{AN}/memlimit_20261014', {'V5': 1, 'V6': 1, 'G': 1}, 1, 1),
    ('ppi', 'FU1 protein-protein', f'{AN}/ppi_20261015', {'V5': 1, 'V6': 2, 'G': 2}, 30, 5),
    ('embed', 'FU2 trunk outputs', f'{AN}/embed_20261015', {'V5': 1, 'V6': 1, 'G': 2}, 10, 1),
    ('a100', 'FU3 A100', f'{AN}/a100_20261018', {'A': 2}, 60, 5),
    ('cpu60', 'FU4 Xeon', f'{AN}/cpu60_20261018', {'C': 1}, 60, 2),
    ('feat', 'FU5 hosts, inputs only', f'{AN}/feat_20261018', {}, 90, 5),
    ('msa', 'FU6 official inputs', f'{AN}/msa_20261102', {'V5': 1, 'V6': 1, 'G': 2}, 60, 5),
    ('sw', 'FU7 older stack', f'{AN}/sw_20261102', {'V6': 1, 'G': 1}, 60, 5),
    ('seeds', 'FU8 seeds', f'{AN}/seeds_20261102', {'V5': 1, 'G': 1}, 60, 20),
    ('h100', 'FU9 H100', f'{AN}/h100_20261104', {'H': 2}, 60, 5),
    ('large', 'FU10 large inputs (OSF)', f'{AN}/large_20261108', {'V5': 2, 'V6': 2, 'G': 2}, 68, 5),
    ('repl', 'FU11 new targets (OSF)', f'{AN}/repl_20261106', {'V5': 2, 'V6': 2, 'G': 2}, 72, 5),
    ('prec5', 'FU12 highest precision', f'{AN}/prec5_20261107', {'V6': 1, 'G': 1}, 60, 5),
]
# ISC round 8 of 2026-12-17: the platform reads "Xeon" in every table, figure, and note; "CPU" stays for the general term
# (host CPU families, a CPU-only machine)
DEVICE_LABEL = {'TPU v5 lite': 'TPU v5e', 'TPU v6 lite': 'TPU v6e', 'NVIDIA L4': 'NVIDIA L4',
                'NVIDIA A100-SXM4-80GB': 'A100 80 GB', 'NVIDIA H100 80GB HBM3': 'H100 80 GB', 'cpu': 'Xeon'}

# Reader-facing names (decision of 2026-11-11, so that a reader needs no key for the codes): the arm codes (V5, G, ...)
# and the contrast notations (HW(V6,G), RC(G), ...) stay the keys of every CSV and lookup; the LaTeX tables, captions,
# notes and figures print these names instead.
ARM_NAME = {'V5': 'v5e', 'V6': 'v6e', 'G': 'L4', 'C': 'Xeon', 'A': 'A100', 'H': 'H100', 'GT': 'L4 Triton',
            'Gd': 'L4 deterministic', 'V6h': 'v6e highest', 'Gh': 'L4 highest', 'Ah': 'A100 highest', 'AT': 'A100 Triton',
            'V6f': 'v6e float32', 'Gf': 'L4 float32', 'V5o': 'v5e official', 'V6o': 'v6e official', 'Go': 'L4 official',
            'V6s': 'v6e older stack', 'Gs': 'L4 older stack', 'V5f': 'v5e float32', 'Af': 'A100 float32',
            'Hf': 'H100 float32', 'Ad': 'A100 deterministic', 'Hd': 'H100 deterministic'}
CONTRAST_KIND = {'RC': 'Recompile', 'SD': 'Seeds', 'PR': 'Precision', 'W': 'Warm rerun', 'IN': 'Inputs',
                 'SW': 'Software stack'}
# ISC version of 2026-12-08 (reading of 2026-12-06, items I27 and AP9): one name for the flag, "Deterministic flag", as
# in the text; "Default attention, L4" stays (Triton is AlphaFold 3's default attention; verification of R15-10)
# ISC round 7 of 2026-12-12: point 3 (DU) has one name everywhere, "L4 Triton vs L4", as the body's Table II and Fig. 2
# name it (a pair of two arms that Table I defines), in place of "Default attention, L4" in the supplement
CONTRAST_FIXED = {'DU': 'L4 Triton vs L4', 'DET': 'Deterministic flag, L4'}
NOTATION = re.compile(r'HWh?\(\w+,\w+\)(?: minus RC\(\w+\))?|\b(?:RC|SD|PR|W|IN|SW)\(\w+\)|\bDU\b|\bDET\b')
# a label that opens with an arm name (``L4 Triton vs L4'') keeps its capital inside a cell (ISC round 7 of 2026-12-12)
LOWER_START = tuple(CONTRAST_KIND.values()) + tuple(v for v in CONTRAST_FIXED.values() if v.split()[0] not in ARM_NAME.values())


def clab(c):
  """Contrast key to its table and figure label: HW(V6,G) -> 'v6e vs L4', HWh(V6,G) -> 'v6e highest vs L4 highest',
  RC(G) -> 'Recompile, L4', HW(V6,G) minus RC(G) -> 'v6e vs L4 minus recompile L4'."""
  c = str(c).strip()
  m = re.fullmatch(r'(.+?) minus RC\((\w+)\)(.*)', c)
  if m:
    return f'{clab(m.group(1))} minus recompile {ARM_NAME[m.group(2)]}{m.group(3)}'
  m = re.fullmatch(r'HWh\((\w+),(\w+)\)', c)
  if m:
    return f'{ARM_NAME[m.group(1) + "h"]} vs {ARM_NAME[m.group(2) + "h"]}'
  m = re.fullmatch(r'HW\((\w+),(\w+)\)', c)
  if m:
    return f'{ARM_NAME[m.group(1)]} vs {ARM_NAME[m.group(2)]}'
  m = re.fullmatch(r'(RC|SD|PR|W|IN|SW)\((\w+)\)', c)
  if m:
    return f'{CONTRAST_KIND[m.group(1)]}, {ARM_NAME[m.group(2)]}'
  if c in CONTRAST_FIXED:
    return CONTRAST_FIXED[c]
  raise KeyError(f'no reader label for {c!r}')


def reader_label(s):
  """A table cell or header in reader-facing names: a cell that is an arm code becomes the arm's name; every contrast
  notation inside the text becomes its label, capitalized only at the start of the cell."""
  s = str(s)
  if s in ARM_NAME:
    return ARM_NAME[s]

  def rep(m):
    lab = clab(m.group(0))
    return lab if m.start() == 0 or not lab.startswith(LOWER_START) else lab[0].lower() + lab[1:]
  return NOTATION.sub(rep, s)


# Reading note R93 (2026-11-12): a pair "X vs Y" in a caption or a table note never breaks across two lines. Every space
# inside the pair, the arms' own included (v6e highest vs L4 highest), becomes a non-breaking space (~). Arm names are
# tried longest first, so "L4 Triton" binds whole. Labels inside figures are not touched.
PAIR_NAMES = sorted(set(ARM_NAME.values()), key=len, reverse=True)
PAIR = re.compile(r'(?<![\w~])(?:' + '|'.join(re.escape(n) for n in PAIR_NAMES) + r') vs\.? (?:'
                  + '|'.join(re.escape(n) for n in PAIR_NAMES) + r')(?![\w])')


def tie_pairs(s):
  """LaTeX text with every "X vs Y" pair of arm names bound by non-breaking spaces."""
  return PAIR.sub(lambda m: m.group(0).replace(' ', '~'), s)


def pair_name(s):
  """A pair as follow-up 13's outputs write it ('V5-V6', 'G-Gr2' for the L4's second repetition, or a contrast
  notation) in reader-facing names; anything else is returned unchanged."""
  s = str(s)
  if NOTATION.fullmatch(s):
    return clab(s)
  m = re.fullmatch(r'(\w+?)-(\w+?)', s)
  if m and m.group(1) in ARM_NAME and m.group(2) == m.group(1) + 'r2':
    return f'Recompile, {ARM_NAME[m.group(1)]}'
  if m and m.group(1) in ARM_NAME and m.group(2) in ARM_NAME:
    return f'{ARM_NAME[m.group(1)]} vs {ARM_NAME[m.group(2)]}'
  return s


FU_LABEL = {'FU6': 'msa', 'FU7': 'sw', 'FU8': 'seeds', 'FU9': 'h100', 'FU10': 'large', 'FU11': 'repl', 'FU12': 'prec5'}


def recorded_name(item, fu):
  """An item of the recorded spend ('Go r1', 'V6s', 'H r2', 'Gh5', 'smoke tests') with the arm in reader-facing names."""
  tok, _, rest = item.partition(' ')
  try:
    name = prov_arm_name(tok, FU_LABEL.get(fu, ''))
  except KeyError:
    return item
  return f'{name} {rest}'.strip()


def prov_arm_name(arm, label):
  """Arm of the provisioning table: the base arm's name; follow-ups 6 and 7 add their variant, the others are named by
  the group heading (FU8 V5x, FU10 V5l, FU11 V5r, FU12 V6h5 print v5e, v5e, v5e, v6e highest)."""
  suf = ARM_SUFFIX.get(label, '')
  base = arm[:-len(suf)] if suf and arm.endswith(suf) else arm
  name = ARM_NAME[base]
  return {'msa': f'{name} official', 'sw': f'{name} older stack'}.get(label, name)


def runs_from_samples(s):
  """Column -> 2 if any arm in it has an r2 run, else 1 (warm checks 'w' are not runs of the design)."""
  got = {}
  for (p, r), _ in s.groupby(['platform', 'repetition']):
    if r not in ('r1', 'r2'):
      continue
    c = COLMAP[p]
    got[c] = max(got.get(c, 0), 2 if r == 'r2' else 1)
  return got


def fig1_runs(samples, other):
  """The STUDIES constant, checked against samples.csv of each folder (and the other sources); returns its rows."""
  rows = []
  for key, label, src, runs, targets, seeds in STUDIES:
    if key in samples:
      s = samples[key]
      got, t, smax = runs_from_samples(s), s.target.nunique(), int(s.seed.max())
      if key == 'main':
        c = s[s.platform == 'C']
        assert c.target.nunique() == 6 and sorted(c.seed.unique()) == [1, 2], 'main C: 6 targets, seeds 1 and 2'
      if key == 'cpu60':   # the 6 main-study C targets keep their main-study runs (row of 2026-10-16)
        six = set(samples['main'][samples['main'].platform == 'C'].target)
        assert not six & set(s.target)
        t = len(six | set(s.target))
    elif key == 'memlimit':
      p = other['memlimit']
      got = {COLMAP[a]: 1 for a in p.arm.unique()}
      t, smax = 1, 1
      assert set(p.source[p.source.str.startswith('main study')].str.extract(r'\((\w{4}),')[0]) == {'7D5C'}
    elif key == 'embed':
      v = other['embed']
      got = {}
      for (cnd, rep), _ in v.groupby(['condition', 'repetition']):
        got[COLMAP[cnd]] = max(got.get(COLMAP[cnd], 0), 2 if rep == 'r2' else 1)
      t, smax = v.target.nunique(), 1
    elif key == 'feat':
      dec = other['feat_decision']
      assert dec['units'] == targets * seeds == 450 and len(other['feat_hosts']) == 4
      got, t, smax = {}, targets, seeds
    if got != runs or t != targets or smax != seeds:
      raise SystemExit(f'Fig. 1 row {key}: constant {runs, targets, seeds} against source {got, t, smax}')
    if key in ('cpu60', 'prec5', 'seeds'):
      # ISC round 21 of 2026-12-21: these rows count earlier runs, so the runs of the same arms in the main study need
      # the same marks (FU4 and FU12: one run of each arm). FU8's arms ran r1 and r2 on seeds 1 to 5 in the main study
      # and r1 only on seeds 6 to 20, so FU8 prints one row for each range of seeds.
      m = samples['main'][samples['main'].platform.isin(samples[key].platform.unique())]
      early = runs_from_samples(m)
      if key != 'seeds' and early != runs:
        raise SystemExit(f'Table of runs, row {key}: main-study runs {early} against {runs}')
      if key == 'seeds':
        n1, first = int(m.seed.max()), int(samples[key].seed.min())
        full = m[m.repetition.isin(['r1', 'r2'])].drop_duplicates(['platform', 'repetition', 'target', 'seed'])
        assert early == {'V5': 2, 'G': 2} and first == n1 + 1 and len(full) == 2 * 2 * targets * n1, (early, first, n1)
        rows.append({'study': f'{label} 1 to {n1} (main study)',
                     **{c: {2: 'r1 and r2', 1: 'one run'}.get(early.get(c, 0), '') for c in FIG1_COLS},
                     'targets': targets, 'seeds': n1, 'source': MAINV2})
        label, seeds = f'{label} {first} to {smax}', smax - n1
    rows.append({'study': label, **{c: {2: 'r1 and r2', 1: 'one run'}.get(runs.get(c, 0), '') for c in FIG1_COLS},
                 'targets': targets, 'seeds': seeds, 'source': src})
  return pd.DataFrame(rows)


def table_runs(out, runs, main_samples, con, large_samples):
  dev = main_samples.groupby('platform').agg(device=('device_kind', 'first'), machine=('machine_type', 'first'))
  extra = {k: v for k, v in runs.items() if k in ('A', 'H')}
  nodes = {}
  for p, pos in {'V5': (0.72, 2.05), 'V6': (0.72, 0.95), 'C': (2.85, 2.40), 'G': (2.85, 1.72), 'A': (2.85, 1.04),
                 'H': (2.85, 0.36)}.items():
    d, m = (dev.loc[p, 'device'], dev.loc[p, 'machine']) if p in dev.index else extra[p]
    nodes[p] = (*pos, DEVICE_LABEL[d], m)
  prim = set(con[(con.role == 'primary pair') & (con.kind == 'HW')].contrast)
  if prim != {'HW(V5,V6)', 'HW(V6,G)', 'HW(G,C)'}:
    raise SystemExit(f'primary pairs in contrasts.csv: {sorted(prim)}')
  # Fig. 1 of the earlier drafts (runs per study, drawn) is part (b) of Table I since 2026-11-11 (reading note R58):
  # a tabular with the devices as column heads and targets x seeds in the row label (R59). Panel (a) of the first
  # two-panel figure (devices, machine types, pairs) is part (a), the arms (TI_arms); the nodes stay in fig1_nodes.
  mark = {'r1 and r2': '$\\bullet$', 'one run': '$\\circ$', '': ''}
  lines = ['% TI_runs, runs per study (supplement). Generated by analysis/paper_assets_isc.py; do not edit.',
           f'% Role: {ROLE_DESIGN}',
           '\\begin{tabular}{@{}l' + 'c' * len(FIG1_COLS) + '@{}}', '\\toprule',
           'study (targets $\\times$ seeds, including earlier runs) & ' + ' & '.join(ARM_NAME[c] for c in FIG1_COLS) + ' \\\\', '\\midrule']
  for i, r in enumerate(runs['table'].itertuples()):
    lines.append(f'{tex(r.study)}, {r.targets} $\\times$ {r.seeds} & ' + ' & '.join(mark[getattr(r, c)] for c in FIG1_COLS)
                 + ' \\\\')
    if i == 0:      # the main study apart from the follow-ups (R56, R59)
      lines.append('\\midrule')
  lines += ['\\bottomrule', '\\end{tabular}']
  body = '\n'.join(lines) + '\n'
  no_em_dash(body, 'TI_runs')
  (out / 'tables').mkdir(parents=True, exist_ok=True)
  (out / 'tables' / 'TI_runs.tex').write_text(body)
  ASSETS['tables/TI_runs.tex'] = (ROLE_DESIGN, 'supplementary table: runs per study (filled: r1 and r2; open: one run)')
  # Option B of 2026-11-11 (after R58): Table I of the main text is the arms table (TI_arms) with the note TI_main;
  # the runs per study (TI_runs) are a supplementary table with its own title and note
  mc = main_samples[main_samples.platform == 'C']
  ls = large_samples
  r2, nt = ls[(ls.platform == 'V5') & (ls.repetition == 'r2')].target.nunique(), ls.target.nunique()
  assert r2 == ls[(ls.platform == 'V6') & (ls.repetition == 'r2')].target.nunique()
  CAPTIONS['capTabRuns'] = 'Runs per study through Follow-up 12'   # v2c of 2026-11-26 (B16): the table ends at FU12
  # ISC round 14 of 2026-12-20 (note 14 of Lorenzo, item 9): the note says what an empty cell means (no run of the
  # study on that device); "the TPUs" are the v5e and v6e columns, whose r2 counts are equal (asserted above); 41 words
    # ISC round 20 of 2026-12-20: a cell holds every arm of the study on that device, so a filled marker means that
  # one of these arms ran r1 and r2 (main study: L4 Triton, L4 highest, and v6e highest ran once); 42 words
  runs_note = ('Follow-ups (FU) lie outside the pre-registered study. Filled markers mean that an arm ran twice, '
               'open markers mean one run, and empty cells mean no run. The main-study Xeon ran '
               f'{mc.target.nunique()} targets with {mc.seed.nunique()} seeds. In FU10, the TPUs reran {r2} '
               'targets.')
  # Options round of 2026-11-19 (OPZIONI_DIDASCALIE.md, Table I B): the main paper's note in three sentences; the
  # supplement's TI_arms keeps the full note. An arm with two prices (0.85/0.90, 5.03/5.54) ran at two regional list
  # prices; table_arms() stops if no arm has two prices any more
  main_note = ('Each variant arm differs from its device\'s base arm in one setting. USD/h is the on-demand list price '
               # ISC round 8 of 2026-12-17: the price of each run's region, and the price used where none was recorded
               'in each run\'s region. For regions without a recorded price, USD/h is the europe-west4 price. '   # until round 7: ISC round 4 of 2026-12-09: the europe-west4 sentence is in Supplementary Section IV-E (S-sec:s-main-q2) and in TI_arms
               + MEMORY_NOTE)   # v2c of 2026-11-26 (C12): five regions use the price of europe-west4 (IV-E)
  for name, body_, what in (('TI_runs', runs_note, 'note below the supplementary table of runs per study'),
                            ('TI_main', main_note, 'note below Table I of the main text (arms)')):
    no_em_dash(body_, f'{name}_note')
    (out / 'tables' / f'{name}_note.tex').write_text(
        f'% {name}, note. Generated by analysis/paper_assets_isc.py; do not edit.\n' + tie_pairs(body_) + '\n')
    ASSETS[f'tables/{name}_note.tex'] = (ROLE_DESIGN, what)
  write_csv(out, 'fig1_runs', runs['table'], ROLE_DESIGN, 'CSV twin of Fig. 1(b): runs per study and column')
  nd = pd.DataFrame([{'arm': k, 'device': v[2], 'machine_type': v[3]} for k, v in nodes.items()])
  write_csv(out, 'fig1_nodes', nd, ROLE_DESIGN, 'device and machine type per main-study platform (Fig. 1(a) until 2026-11-11)')


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 2, forest

FOLDERS = {'main': f'{MAINV2}/contrasts', 'repl': f'{AN}/repl_20261106', 'msa': f'{AN}/msa_20261102',
           'a100': f'{AN}/a100_20261018', 'h100': f'{AN}/h100_20261104', 'cpu': f'{AN}/cpu60_20261018',
           'prec': f'{AN}/prec5_20261107', 'large': f'{AN}/large_20261108', 'ppi': f'{AN}/ppi_20261015'}
FILTERS = {'main': {}, 'repl': {'targets': 'all 72'}, 'msa': {'targets': 'all 60'}, 'a100': {}, 'h100': {'targets': 'all 60'},
           'cpu': {}, 'prec': {'targets': 'all 60', 'seeds': '1 to 5'}, 'large': {'targets': 'all'}, 'ppi': {}}
# (group name, source, pair, extra filter, arms as (samples folder, platform) for the dagger: an arm without a full r2)
# Order: the main study first, then the follow-ups in numerical order
FOREST = [
    ('Main', 'main', 'HW(V5,V6)', {}, [('main', 'V5'), ('main', 'V6')]),
    ('Main', 'main', 'HW(V6,G)', {}, [('main', 'V6'), ('main', 'G')]),
    ('Main', 'main', 'HW(V5,G)', {}, [('main', 'V5'), ('main', 'G')]),
    ('Protein-protein', 'ppi', 'HW(V5,V6)', {}, [('ppi', 'V5'), ('ppi', 'V6')]),
    ('Protein-protein', 'ppi', 'HW(V6,G)', {}, [('ppi', 'V6'), ('ppi', 'G')]),
    ('A100', 'a100', 'HW(G,A)', {}, [('main', 'G'), ('a100', 'A')]),
    ('A100', 'a100', 'HW(V6,A)', {}, [('main', 'V6'), ('a100', 'A')]),
    ('CPU', 'cpu', 'HW(V5,C)', {}, [('main', 'V5'), ('cpu60', 'C')]),
    ('CPU', 'cpu', 'HW(V6,C)', {}, [('main', 'V6'), ('cpu60', 'C')]),
    ('CPU', 'cpu', 'HW(G,C)', {}, [('main', 'G'), ('cpu60', 'C')]),
    ('Official inputs', 'msa', 'HW(V5o,V6o)', {}, [('msa', 'V5'), ('msa', 'V6')]),
    ('Official inputs', 'msa', 'HW(V6o,Go)', {}, [('msa', 'V6'), ('msa', 'G')]),
    ('H100', 'h100', 'HW(H,A)', {}, [('h100', 'H'), ('a100', 'A')]),
    ('Large', 'large', 'HW(V5,V6)', {'group': 'large'}, [('large', 'V5'), ('large', 'V6')]),
    ('Large', 'large', 'HW(V6,G)', {'group': 'large'}, [('large', 'V6'), ('large', 'G')]),
    ('Size control', 'large', 'HW(V5,V6)', {'group': 'control'}, [('large', 'V5'), ('large', 'V6')]),
    ('Size control', 'large', 'HW(V6,G)', {'group': 'control'}, [('large', 'V6'), ('large', 'G')]),
    ('Replication', 'repl', 'HW(V5,V6)', {}, [('repl', 'V5'), ('repl', 'V6')]),
    ('Replication', 'repl', 'HW(V6,G)', {}, [('repl', 'V6'), ('repl', 'G')]),
    ('Precision', 'prec', 'HWh(V6,G)', {}, [('prec5', 'V6h'), ('prec5', 'Gh')]),
]
STATS = [('flip_top1', '(a) Top-1 flip', (0, 40)), ('flip_success', '(b) Success flip', (0, 10.5))]   # x range (R89)
STAT_TICKS = {'flip_top1': range(0, 41, 10), 'flip_success': range(0, 11, 2)}


def rc_row(con, src, rc, stat, extra):
  """An RC estimate: RC(A) from the A100 folder, RC(H) from the H100 folder, otherwise the same folder if it has the
  row, else the main study; checked against HW minus the difference in forest_rows()."""
  if rc == 'RC(A)':
    return pick(con['a100'], contrast='RC(A)', statistic=stat), 'a100'
  if rc == 'RC(H)':
    return pick(con['h100'], contrast='RC(H)', statistic=stat, targets='all 60'), 'h100'
  c = con[src]
  if (c.contrast == rc).any():
    return pick(c, contrast=rc, statistic=stat, **FILTERS[src], **extra), src
  return pick(con['main'], contrast=rc, statistic=stat), 'main'


def forest_rows(con, hwrc, has_r2):
  """Long table of every value drawn in Fig. 2 (fractions, as in the sources), with the display rule: per row and per
  statistic, the listed RC with the larger estimate; no RC drawn if that RC is 0.0 [0.0, 0.0]. The dagger marks a pair
  with an arm that ran once on at least one target of the study (has_r2: r2 on every target; since 2026-12-21, so that
  the FU10 rows, where each TPU ran r2 on 20 of 68 targets, carry it too)."""
  rows = []
  for group, src, pair, extra, arms in FOREST:
    dag = '†' if any(not has_r2.get(a, False) for a in arms) else ''
    for stat, _, _ in STATS:
      h = pick(con[src], contrast=pair, statistic=stat, **FILTERS[src], **extra)
      n_t, n = int(h.n_targets), int(h.n)
      base_row = {'group': group, 'targets': n_t, 'seeds': n // n_t, 'pair': pair, 'dagger': dag, 'statistic': stat}
      rows.append({**base_row, 'kind': 'HW', 'reference': '', 'estimate': h.estimate, 'ci_low': h.ci_low,
                   'ci_high': h.ci_high, 'source': FOLDERS[src] + '/contrasts.csv'})
      hw = hwrc[src]
      m = hw[(hw.hardware == pair) & (hw.statistic == stat)]
      for k, v in {**FILTERS[src], **extra}.items():
        if k in m.columns:
          m = m[m[k] == v]
      cands = list(dict.fromkeys(m.recompilation))
      if not cands:
        continue
      got = {rc: rc_row(con, src, rc, stat, extra) for rc in cands}
      best = max(cands, key=lambda k: (float(got[k][0].estimate), -cands.index(k)))
      r, rsrc = got[best]
      if float(r.estimate) == 0 and float(r.ci_low) == 0 and float(r.ci_high) == 0:
        continue
      d = m[m.recompilation == best]
      assert len(d) == 1, (pair, best, stat)
      d = d.iloc[0]
      if abs((float(h.estimate) - float(d.estimate)) - float(r.estimate)) > 1e-9:
        raise SystemExit(f'Fig. 2 {group} {pair} {stat}: HW minus the difference is not {best} of {rsrc}')
      rows.append({**base_row, 'kind': 'RC', 'reference': best, 'estimate': r.estimate, 'ci_low': r.ci_low,
                   'ci_high': r.ci_high, 'source': FOLDERS[rsrc] + '/contrasts.csv'})
      rows.append({**base_row, 'kind': 'HW minus RC', 'reference': best, 'estimate': d.estimate, 'ci_low': d.ci_low,
                   'ci_high': d.ci_high, 'source': FOLDERS[src] + '/hw_minus_rc.csv'})
  return pd.DataFrame(rows)


# group names as drawn (the CSV twin keeps the key), the same study names as Table I(b)
FOREST_GROUP_SHOWN = {'Main': 'Main study', 'Replication': 'FU11 new targets', 'Official inputs': 'FU6 official inputs',
                      'A100': 'FU3 A100', 'H100': 'FU9 H100', 'CPU': 'FU4 Xeon', 'Precision': 'FU12 highest precision',
                      'Large': 'FU10 large inputs', 'Size control': 'FU10 size control',
                      'Protein-protein': 'FU1 protein-protein'}


def forest_label(pair):
  """Row label of Fig. 2: the pair in reader-facing names; in the groups that name the variant (official inputs,
  highest precision) the base platforms, so the label fits beside the group name."""
  return clab(re.sub(r'\b(V5|V6|G)o\b', r'\1', pair).replace('HWh(', 'HW('))


FOREST_LEFT = 0.332       # ISC round 24 of 2026-12-21: left side of Fig. 1's first panel, as a fraction of the width
LEGEND_GAP_PT = 8.0      # Fig. 1 legend: the same gap between its three entries (R95); 14 until note 14 of 2026-11-17


FOREST_ALIGN_TOL_PT = 0.1


def text_baseline_pt(t, renderer, dpi):
  """Baseline of a drawn one-line Text, in points from the figure's bottom: its extent's bottom plus the descent of its
  line as matplotlib laid it out (at least the descent of "lp", the same for every 8 pt label)."""
  _, info, _ = t._get_layout(renderer)
  if len(info) != 1:
    raise SystemExit(f'Fig. 1: label {t.get_text()!r} is not one line')
  return (t.get_window_extent(renderer).y0 + info[0][1][2]) * 72 / dpi


def forest_check_alignment(fig, ax, study_labels, gspan, ys, keys):
  """R119b: after drawing, each study label's baseline equals the pair label's (one-row group) or lies midway between
  the baselines of the group's first and last pair labels; stops beyond FOREST_ALIGN_TOL_PT. Returns the offsets."""
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  ticks = dict(zip(keys, ax.get_yticklabels()))
  off = {}
  for g, (a, b) in gspan.items():
    first = [k for k in keys if k[0] == g and ys[k] == a][0]
    last = [k for k in keys if k[0] == g and ys[k] == b][0]
    want = (text_baseline_pt(ticks[first], r, fig.dpi) + text_baseline_pt(ticks[last], r, fig.dpi)) / 2
    off[g] = text_baseline_pt(study_labels[g], r, fig.dpi) - want
    if abs(off[g]) > FOREST_ALIGN_TOL_PT:
      raise SystemExit(f'Fig. 1: the label of {g} is {off[g]:+.3f} pt off its rows (tolerance {FOREST_ALIGN_TOL_PT})')
  FOREST_ALIGN.clear()
  FOREST_ALIGN.update(off)
  print('NOTE Fig. 1 label alignment (study label baseline minus its rows, pt): '
        + ', '.join(f'{g} {v:+.3f}' for g, v in off.items()), flush=True)
  return off


FOREST_ALIGN = {}


def fig_forest(out, save, plt, fr):
  """Fig. 2 (reading note R56, 2026-11-11): flip rate per pair (circle, 95% interval) over the larger recompilation
  rate of the pair (line, with its interval as a band); one x scale for both panels; no difference markers (the
  differences stay in the CSV twin, Table II and the supplement); the main study set apart from the follow-ups.
  R119 (2026-11-16): each study label sits on the row of the first pair of its group (it was centred on the group, so
  in groups of two or three rows it fell between two pairs); a light rule (RULE_LIGHT, 0.4 pt) separates every two
  consecutive follow-up groups, at the middle of the gap like the rule after the main study (0.5 pt).
  With bands of 0.84 rows and a gap of 0.30 rows, each rule clears the nearest band by 0.23 rows (about 2 pt).
  R119b (2026-11-16): the light rules run in the label area only, from the figure's left edge to just before the first
  panel (RULE_LIGHT, 0.4 pt), so no rule between follow-up groups crosses the panels; the black rule after the main
  study stays across the label area and both panels. Each study label is again centred on its group, with the y tick
  labels' vertical alignment (va='center_baseline'): in a one-row group its baseline is the pair label's baseline, in
  a group of several rows it lies midway between the baselines of the first and the last row. The generator measures
  both after drawing and stops if either is off by more than 0.1 pt (FOREST_ALIGN_TOL_PT).
  Changes of 2026-11-17: the follow-ups in numerical order after the main study; the rule after the
  main study grey (RULE_MAIN, a little darker than RULE_LIGHT) instead of black; the legend's gap 8 pt instead of 14,
  because at 14 pt the PDF cut its two ends (save() now also measures with the PDF backend)."""
  from matplotlib.patches import Rectangle
  from matplotlib.lines import Line2D
  keys = list(dict.fromkeys(zip(fr.group, fr.pair)))
  groups = list(dict.fromkeys(fr.group))
  if groups[0] != 'Main':
    raise SystemExit('Fig. 2: the main study is not the first group')
  drawn = fr[fr.kind != 'HW minus RC']
  for stat, _, (lo, hi) in STATS:
    x = drawn[drawn.statistic == stat]
    if 100 * x.ci_high.max() > hi or 100 * x.ci_low.min() < lo:
      raise SystemExit(f'Fig. 1: an interval of {stat} leaves the scale {lo} to {hi}')
  y, ys, gap, gspan = 0.0, {}, 0.30, {}
  for g in groups:
    s = y
    for k in keys:
      if k[0] == g:
        ys[k] = y
        y += 1
    gspan[g] = (s, y - 1)
    y += gap
  rowh = 0.11     # 7.9 pt per row for 8 pt row labels (ISC version of 2026-12-08: 0.13, 9.4 pt, made the body too long)
  top_in, bot_in = 0.55, 0.40     # R89: room between the legend and the panel titles; x labels not cut (ISC 2026-12-08: 0.62, 0.42)
  H = rowh * (y - gap) + top_in + bot_in
  fig, axes = plt.subplots(1, 2, figsize=(7.16, H), sharey=True)
  # ISC round 24 of 2026-12-21: the panels start farther left (0.375 before), since the label area had room between its two
  # columns, and they, the rules, and the labels end FIG_EDGE_PT from both edges (0.985 at the right before)
  edge = FIG_EDGE_PT / 72 / 7.16
  fig.subplots_adjust(left=FOREST_LEFT, right=1 - edge, top=1 - top_in / H, bottom=bot_in / H, wspace=0.10)
  for ax, (stat, title, xl) in zip(axes, STATS):
    f = fr[fr.statistic == stat]
    for k, yy in ys.items():
      r = f[(f.group == k[0]) & (f.pair == k[1])]
      hw = r[r.kind == 'HW'].iloc[0]
      if (r.kind == 'RC').any():
        rc = r[r.kind == 'RC'].iloc[0]
        ax.add_patch(Rectangle((100 * rc.ci_low, yy - 0.42), 100 * (rc.ci_high - rc.ci_low), 0.84, fc=BAND, ec='none',
                               zorder=0))
        ax.plot([100 * rc.estimate] * 2, [yy - 0.42, yy + 0.42], color=INK, lw=0.8, zorder=1)
      ax.plot([100 * hw.ci_low, 100 * hw.ci_high], [yy] * 2, color=NAVY, lw=1.0, zorder=2, solid_capstyle='butt')
      ax.plot(100 * hw.estimate, yy, marker='o', ms=3.8, color=NAVY, mec='white', mew=0.3, ls='none', zorder=3)
    ax.set_xlim(*xl)
    ax.set_xticks(list(STAT_TICKS[stat]))
    ax.set_title(title, loc='left', pad=13, fontstyle='italic')     # one line above the column heads (R89)
    ax.set_xlabel('Predictions with a flip (%)')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
  axes[0].set_ylim(max(ys.values()) + 0.6, -0.6)
  first = fr.drop_duplicates(['group', 'pair'])
  axes[0].set_yticks([ys[k] for k in keys], [f'{forest_label(p)}{d}' for p, d in zip(first.pair, first.dagger)])
  axes[0].tick_params(axis='y', labelsize=8)
  study_labels = {}
  for g, (a, b) in gspan.items():
    r = fr[fr.group == g].iloc[0]
    study_labels[g] = axes[0].annotate(f'{FOREST_GROUP_SHOWN[g]}, {r.targets} × {r.seeds}', xy=(0, (a + b) / 2),
                                       xycoords=('figure fraction', 'data'), xytext=(FIG_EDGE_PT, 0), textcoords='offset points',
                                       ha='left', va='center_baseline', fontsize=8)
  # column heads of the label area, level with the panel titles
  axes[0].annotate('Study (targets × seeds)', xy=(0, 1), xycoords=('figure fraction', 'axes fraction'), xytext=(FIG_EDGE_PT, 2),
                   textcoords='offset points', ha='left', va='bottom', fontsize=8, fontstyle='italic')     # R94
  axes[0].annotate('Pair', xy=(0, 1), xycoords='axes fraction', xytext=(-4, 2), textcoords='offset points', ha='right',
                   va='bottom', fontsize=8, fontstyle='italic')
  # rules at the middle of each gap between groups (R119b): grey after the main study (RULE_MAIN, note 14b of
  # 2026-11-17; it was black), across the label area and both
  # panels; light between follow-ups, in the label area only; none above the first group or below the last
  for g in groups[:-1]:
    ysep = gspan[g][1] + 0.5 + gap / 2
    yf = fig.transFigure.inverted().transform(axes[0].transData.transform((0, ysep)))[1]
    if g == 'Main':     # this rule crosses the panels, so it must clear the bands on both sides
      if ysep - gspan[g][1] - 0.42 <= 0 or gspan[groups[1]][0] - 0.42 - ysep <= 0:
        raise SystemExit('Fig. 1: the main-study rule touches a band; widen the gap')
      fig.add_artist(Line2D([edge, 1 - edge], [yf, yf], transform=fig.transFigure, color=RULE_MAIN, lw=0.5))
    else:
      fig.add_artist(Line2D([edge, fig.subplotpars.left - 0.012], [yf, yf], transform=fig.transFigure, color=RULE_LIGHT,
                            lw=0.4))
  forest_check_alignment(fig, axes[0], study_labels, gspan, ys, keys)
  # Legend (R95, 2026-11-12): three entries at equal gaps, centred on the figure. The dagger entry has no handle (an
  # empty handle made its gap look larger); the two others draw their key as in the panels. Text 8 pt.
  from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
  hw_, hh_ = 16.0, 8.0                                   # key size in points (matplotlib's default handle at 8 pt)

  def key(draw):
    da = DrawingArea(hw_, hh_, 0, 0)
    for a in draw:
      da.add_artist(a)
    return da
  k_pair = key([Line2D([0, hw_], [hh_ / 2] * 2, color=NAVY, lw=1.0),
                Line2D([hw_ / 2], [hh_ / 2], marker='o', ms=3.8, color=NAVY, mec='white', mew=0.3, ls='none')])
  k_rc = key([Rectangle((0, 0), hw_, hh_, fc=BAND, ec='none'), Line2D([hw_ / 2] * 2, [0, hh_], color=INK, lw=0.8)])
  txt = lambda t: TextArea(t, textprops=dict(fontsize=8))  # noqa: E731
  entries = [HPacker(children=[k_pair, txt('Platform pair (95% interval)')], sep=3.2, align='center'),
             # ISC round 4 of 2026-12-09 (layout E, after layout B): the band entry names the reference of the figure
             # (the larger recompilation rate of the pair, as in Methods III-C), without a colon or a semicolon
             # ISC round 25 of 2026-12-21: without "alone", because the repetitions of L4 official (Follow-up 6) also
             # differ in the VM and in the Python patch release
             HPacker(children=[k_rc, txt('Recompilation, larger rate of the pair (rate and 95% interval)')],
                     sep=3.2, align='center'),
             txt('† An arm did not rerun every target')]
  legend = AnchoredOffsetbox(loc='upper center', child=HPacker(children=entries, sep=LEGEND_GAP_PT, align='center'),
                             bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure, frameon=False, pad=0.0,
                             borderpad=0.1)
  fig.add_artist(legend)
  save(fig, 'fig2_forest', 'main study and follow-ups (rows other than Main are outside the pre-registered study)',
       'Fig. 2: HW flip rates over the larger RC (line and band), every study, top-1 and success')
  out_df = fr.copy()
  write_csv(out, 'fig2_forest', out_df, 'main study and follow-ups', 'CSV twin of Fig. 2 (fractions as in the sources; '
            'the HW minus RC rows are not drawn since 2026-11-11)')
  return H


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 3, ligand RMSD ECDF

# The seed yardstick SD(V6) is dash-dotted: drawn solid, it differed from HW(V5,V6) only by color (style round of
# 2026-11-20: every series reads in grayscale)
ECDF_SERIES = [('RC(G)', INK, ':'), ('HW(V5,V6)', NAVY, '-'), ('HW(V6,G)', ROSE, '--'),
               ('SD(V6)', INK, (0, (6, 1.5, 1, 1.5)))]
ZERO_AT = 1e-4
ECDF_XLABEL = 'Ligand RMSD between paired samples (Å)'
ECDF_ZERO_NOTE = f', 0 drawn at {ZERO_AT:.4f}'   # ISC round 6 of 2026-12-09: the wide version's x label (Fig. S1)


def ecdf_quantiles(pairs):
  rows = []
  for c, _, _ in ECDF_SERIES:
    x = pairs[pairs.contrast == c].m4_ligand_rmsd.dropna().to_numpy()
    rows.append({'contrast': c, 'n': len(x), 'zeros': int((x == 0).sum()), 'zero_share': float((x == 0).mean()),
                 'median': float(np.median(x)), 'p90': float(np.percentile(x, 90)), 'max': float(x.max()),
                 'at_least_1A': int((x >= 1).sum()), 'at_least_2A': int((x >= 2).sum())})
  return pd.DataFrame(rows)


def fig_rmsd_ecdf(out, save, plt, pairs, wide=False):
  W = 7.16 if wide else 3.5
  fig, ax = plt.subplots(figsize=(W, 2.6))
  fig.subplots_adjust(**col_margins(W, left=0.135, right=0.975, top=0.84, bottom=0.17))
  for c, col, ls in ECDF_SERIES:
    x = np.sort(np.maximum(pairs[pairs.contrast == c].m4_ligand_rmsd.dropna().to_numpy(), ZERO_AT))
    ax.step(x, np.arange(1, len(x) + 1) / len(x), color=col, ls=ls, lw=1.1, where='post', label=clab(c))
  ax.set_xscale('log')
  plain_log_ticks(ax.xaxis)
  ax.set_xlim(ZERO_AT, 20)     # ISC round 10 of 2026-12-19: up to 20 Å, so the 8 seed pairs above 12 Å show (largest 15.3 Å)
  ax.set_ylim(0, 1.0)
  # ISC round 6 of 2026-12-09 (Fig. S1): a log axis cannot show 0, so the x label of the supplement's wide version says
  # where the zeros of recompilation on the L4 are drawn (35 of 1425 sample pairs; the smallest other value is 0.0006 Å),
  # in the words of Fig. S8's axis (relabel_figures.FIG_SUBS). The column version, printed nowhere, keeps its label: at
  # 3.5 in the longer one would leave the figure
  ax.set_xlabel(ECDF_XLABEL + (ECDF_ZERO_NOTE if wide else ''))
  ax.set_ylabel('Fraction of sample pairs')
  fig.legend(loc='upper center', ncol=2, handlelength=2.4, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)
  ylabel_top(fig, ax, 'Fraction of sample pairs')
  save(fig, 'fig3_rmsd_ecdf' + ('_wide' if wide else ''), 'main study (primary pairs, RC(G) and the seed yardstick SD(V6))',
       'Fig. 3: ECDF of the ligand RMSD between paired samples' + (', 7.16 in wide for the supplement' if wide else ''))
  if wide:
    return None
  q = ecdf_quantiles(pairs)
  write_csv(out, 'fig3_rmsd_quantiles', q, 'main study', 'CSV twin of Fig. 3: n, zeros, median, p90, max, and the sample '
            'pairs with ligand RMSD of at least 1 and at least 2 Å (at_least_1A, at_least_2A; post hoc counts) per series '
            f'(the ECDF is every value of {MAINV2}/contrasts/pairs_sample.csv m4_ligand_rmsd)')
  return q


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 4, margin (exploratory)

MARGIN_SERIES = [('HW(V6,G)', ROSE, 'D', 1.08), ('HW(V5,V6)', NAVY, 'o', 1.0), ('RC(G)', INK, 's', 0.925)]


def fig_margin(out, save, plt, quint, wide=False):
  W = 7.16 if wide else 3.5
  fig, ax = plt.subplots(figsize=(W, 2.35))
  fig.subplots_adjust(**col_margins(W, left=0.13, right=0.985, top=0.97, bottom=0.19))     # 0.17 cut the x label (R89)
  rows = []
  for c, col, m, f in MARGIN_SERIES:
    d = quint[quint.contrast == c].sort_values('quintile')
    x = d.margin_median * f
    ax.errorbar(x, 100 * d.flip_rate, yerr=[100 * (d.flip_rate - d.ci_low), 100 * (d.ci_high - d.flip_rate)], color=col,
                marker=m, ms=3.6, lw=1, ls=(0, (3, 1.5)) if c == 'HW(V6,G)' else '-',   # grayscale (2026-11-19) elinewidth=0.8, capsize=0, mfc='white' if c == 'RC(G)' else col,
                mec=col if c == 'RC(G)' else 'white', mew=0.8 if c == 'RC(G)' else 0.3, label=clab(c))
    rows += [{'contrast': c, 'quintile': int(r.quintile), 'margin_median': r.margin_median, 'x_drawn': r.margin_median * f,
              'n': int(r.n), 'flips': int(r.flips), 'flip_rate': r.flip_rate, 'ci_low': r.ci_low, 'ci_high': r.ci_high}
             for r in d.itertuples()]
  ax.set_xscale('log')
  plain_log_ticks(ax.xaxis)
  ax.set_xlim(1e-4, 1.5e-2)
  ax.set_ylim(0, 50)
  ax.set_xlabel('Ranking margin (quintile median)')
  ax.set_ylabel('Top-1 flip rate (%)')
  h, lab = ax.get_legend_handles_labels()
  order = [lab.index(clab(c)) for c in ('HW(V5,V6)', 'HW(V6,G)', 'RC(G)')]
  ax.legend([h[i] for i in order], [lab[i] for i in order], loc='upper right', handletextpad=0.4, borderaxespad=0.1,
            title='Exploratory, post hoc')
  ylabel_top(fig, ax, 'Top-1 flip rate (%)')
  save(fig, 'fig4_margin_exploratory' + ('_wide' if wide else ''), ROLE_EXPL, 'Supplementary figure (Fig. 4 of an '
       'earlier draft): per-seed top-1 flip rate by quintile of the ranking margin' +
       (', 7.16 in wide for the supplement' if wide else ''))
  if wide:
    return
  write_csv(out, 'fig4_margin', pd.DataFrame(rows), ROLE_EXPL,
            f'CSV twin of the margin figure ({EXPL}/a_margin_quintiles.csv; x_drawn is the offset position, a label only)')


# ---------------------------------------------------------------------------------------------------------------------
# Supplementary figure of the exploratory analysis (c), in the main text until 2026-11-12 (reading notes R96 to R99): flip rate against perturbation over margin (Table S19 / Fig. S10
# promoted, task of 2026-11-10, A1). Every point is a row of c_perturbation.csv; the line is the model of
# analysis/exploratory.py (predicted_flip_rate), which depends on delta / mu only, drawn over the range of the points.

PERT_HW = ['HW(V5,V6)', 'HW(V6,G)', 'HW(V6,GT)', 'HWh(V6,G)']       # platform pairs (HWh: both at highest precision)
PERT_ONE = ['RC(G)', 'DET', 'DU', 'PR(V6)', 'PR(G)']              # arithmetic changes on one platform
# Points are numbered in order of the x value (reading note R70, 2026-11-11: the labels with leader lines read as
# error bars); the key was in the caption until the options round of 2026-11-19 and is now drawn under the x axis
# (PERT_KEY, in the words of the figures' legends). Each number sits above the point's interval ('above') or below it ('below'),
# where a neighbouring interval leaves no room above.
PERT_NUM_POS = {'RC(G)': 'above', 'DET': 'above', 'DU': 'above', 'PR(G)': 'below', 'HW(V5,V6)': 'above',
                'PR(V6)': 'above', 'HWh(V6,G)': 'above', 'HW(V6,G)': 'below', 'HW(V6,GT)': 'above'}
PERT_WORDS = {'RC(G)': 'recompilation on the L4', 'DET': 'the deterministic flag on the L4',
              'DU': 'default attention on the L4', 'PR(G)': 'the precision on the L4', 'HW(V5,V6)': 'v5e vs v6e',
              'PR(V6)': 'the precision on the v6e', 'HWh(V6,G)': 'v6e highest vs L4 highest',
              'HW(V6,G)': 'v6e vs L4', 'HW(V6,GT)': 'v6e vs L4 Triton'}
# ISC version of 2026-12-08 (items I27 and AP9; R16-04): the key uses the tables' names of the contrasts (clab)
PERT_KEY = {'RC(G)': 'Recompile, L4', 'DET': 'Deterministic flag, L4', 'DU': 'L4 Triton vs L4',   # ISC round 7
            'PR(G)': 'Precision, L4', 'HW(V5,V6)': 'v5e vs v6e', 'PR(V6)': 'Precision, v6e',
            'HWh(V6,G)': 'v6e highest vs L4 highest', 'HW(V6,G)': 'v6e vs L4', 'HW(V6,GT)': 'v6e vs L4 Triton'}
PERT_KEY_ROW_PT = 10.5    # 8 pt text
# ISC round 4 of 2026-12-09 (P1, findings HPC E14 and STY S6 on layout E): in the body's column version, the numbers of points 4 and 8
# stand beside their points (point 4 to the right, clear of point 3 above it; point 8 to the left, clear of point 9)
PERT_NUM_POS_COL = {**PERT_NUM_POS, 'PR(G)': 'right', 'HW(V6,G)': 'left'}
# the key of the column version names point 3 as the body's Table II names the row (``L4 Triton vs L4'', finding STY S8)
PERT_KEY_COL = {**PERT_KEY, 'DU': 'L4 Triton vs L4'}
# second reading of round 4 (STY-03): no figure writes its y label along the axis; ISC round 24 of 2026-12-21: except Fig. 3,
# whose panel (a) gains the width that the horizontal label took
ROTATED_YLABEL_OK = {'fig_fu13'}
PERT_KEY_COL_IN = (0.05, 1.80)     # left edges of the key's two columns, before the key is centered (ISC round 24)
# ISC round 6 of 2026-12-09: the supplement's wide version (Fig. S4) follows the column version: its legend stands above
# the axes, and its y axis ends at 35 too (49 until round 5, when the legend filled 33 to 49 inside the axes, R90)
PERT_H_COL = 2.0    # ISC round 4 of 2026-12-09 (layout E, from layout B): height in inches of the column version (2.45 before)
PERT_YMAX_COL = 35  # ISC round 5 of 2026-12-09 (C1-10): the legend of the column version stands above the axes, so the
                    # y axis ends at its last tick (54 in round 4, when the legend filled 35 to 54 and covered points 6, 7, and 9)
PERT_XMAX = 0.6     # ISC round 30 of 2026-12-22: the x axis and the model line end at 0.6 (0.8 before; the rightmost point is at 0.55),
                    # with a number every 0.1 and a minor tick every 0.05
PERT_LEG_GAP_PT = 2.0   # ISC round 5: gap between the legend above the axes and the top of the axes
# ISC version of 2026-12-08 (item AP10; verification of R15-11): the main text calls the model "a simple model"
PERT_LEGEND = ['Pair of platforms', 'Pair of platforms at highest precision', 'Change of arithmetic on one platform',
               'Simple model']


PREC5_EXPL = f'{AN}/prec5_exploratory_20261110'
PERT_FIVE = ['PR(V6)', 'PR(G)', 'HWh(V6,G)']      # row of 2026-11-10 (paper values, part 1): five seeds replace two


def pert_table(main_dir):
  """The rows of Fig. 4: c_perturbation.csv of the main study (two seeds for the precision contrasts), with PR(V6),
  PR(G) and HWh(V6,G) replaced by follow-up 12's five-seed values (prec5_exploratory_20261110/exploratory_c.csv).
  Each five-seed observed rate and interval must equal follow-up 12's own contrasts.csv (all 60, seeds 1 to 5)."""
  two = read(main_dir, f'{EXPL}/c_perturbation.csv')
  five = read(main_dir, f'{PREC5_EXPL}/exploratory_c.csv')
  if sorted(five.contrast) != sorted(PERT_FIVE) or list(five.columns) != list(two.columns):
    raise SystemExit(f'{PREC5_EXPL}/exploratory_c.csv: contrasts {sorted(five.contrast)} or columns differ')
  con = read(main_dir, f'{AN}/prec5_20261107/contrasts.csv')
  for r in five.itertuples():
    c = pick(con, contrast=r.contrast, statistic='flip_top1', targets='all 60', seeds='1 to 5')
    for a, b in ((r.observed_flip_rate, c.estimate), (r.observed_ci_low, c.ci_low), (r.observed_ci_high, c.ci_high)):
      if not math.isclose(float(a), float(b), rel_tol=1e-9):
        raise SystemExit(f'{r.contrast}: five-seed observed {a} against prec5 contrasts.csv {b}')
  out = pd.concat([two[~two.contrast.isin(PERT_FIVE)].assign(seeds='1 to 5'), five.assign(seeds='1 to 5')],
                  ignore_index=True)
  if two[two.contrast.isin(PERT_FIVE)].n_seed_pairs.max() != 120 or (out.n_seed_pairs != 300).any():
    raise SystemExit('Fig. 4: seed pairs per contrast are not 120 (two seeds) before and 300 after the replacement')
  return out, five



def table_pert_five(out, five):
  rows = []
  for c in PERT_FIVE:
    r = five.set_index('contrast').loc[c]
        # ISC round 20 of 2026-12-20: 300 = 60 targets x 5 seeds, each matched across the two conditions, not two seeds
    # of one target as in the seed yardstick
    rows.append({'Contrast': c, 'Target-seed pairs': int(r.n_seed_pairs),
                 'Ranking-score difference / margin': f'{r.delta_over_mu:.2f} [{r.ratio_ci_low:.2f}, {r.ratio_ci_high:.2f}]',
                 'Predicted': f'{pc(r.predicted_flip_rate)} [{pc(r.predicted_ci_low)}, {pc(r.predicted_ci_high)}]',
                 'Observed': f'{pc(r.observed_flip_rate)} [{pc(r.observed_ci_low)}, {pc(r.observed_ci_high)}]'})
  write_table(out, 'TS_pert_five', pd.DataFrame(rows),
              'Exploratory (c) at five seeds: perturbation size against margin and the two-sample model for the '
              'precision contrasts of Follow-up 12, seeds 1 to 5 (as the supplement\'s perturbation figure draws them)', ROLE_EXPL,
              colspec='lrlll')

def pert_curve(xmax):
  sys.path.insert(0, str(REPO / 'analysis'))
  import exploratory  # noqa: E402  (the model of the row of 2026-10-14, analysis/exploratory.py)
  xs = np.linspace(0.0, xmax, 161)
  return xs, np.array([exploratory.predicted_flip_rate(x, 1.0) for x in xs])


def fig_perturbation(out, save, plt, pert, wide=False):
  p = pert.set_index('contrast')
  missing = [c for c in PERT_HW + PERT_ONE if c not in p.index]
  if missing or len(p) != len(PERT_HW + PERT_ONE):
    raise SystemExit(f'c_perturbation.csv: contrasts {sorted(p.index)}; expected {PERT_HW + PERT_ONE}')
  xs, ys = pert_curve(PERT_XMAX)
  for c in p.index:     # the drawn line and the table's prediction agree at every point
    r = p.loc[c]
    _, y = pert_curve(float(r.delta_over_mu))
    if not math.isclose(float(y[-1]), float(r.predicted_flip_rate), rel_tol=1e-9):
      raise SystemExit(f'{c}: model {y[-1]} against table {r.predicted_flip_rate}')
  order = sorted(p.index, key=lambda k: float(p.loc[k, 'delta_over_mu']))
  if set(order) != set(PERT_NUM_POS):
    raise SystemExit(f'Fig. 3: numbered points {sorted(PERT_NUM_POS)} against {order}')
  W = 7.16 if wide else 3.5
  # ISC round 4 of 2026-12-09 (layout E, from layout B): the column version is a body figure, so its axes are shorter
  # (PERT_H_COL); its legend stands above the axes (round 5), and the supplement's wide version keeps its size
  fig, ax = plt.subplots(figsize=(W, 2.45 if wide else PERT_H_COL))
  fig.subplots_adjust(**col_margins(W, left=0.13, right=0.955, top=0.97, bottom=0.18))
  model_line, = ax.plot(xs, 100 * ys, color=INK, lw=0.9, ls='--', zorder=1)
  rows = []
  for group, col, m in ((PERT_ONE, ROSE, 'D'), (PERT_HW, NAVY, 'o')):
    for c in group:
      r = p.loc[c]
      x, y = float(r.delta_over_mu), 100 * float(r.observed_flip_rate)
      ax.errorbar(x, y, yerr=[[y - 100 * r.observed_ci_low], [100 * r.observed_ci_high - y]], color=col, marker=m, ms=3.8,
                  lw=0, elinewidth=0.7, capsize=0, mfc='white' if c == 'HWh(V6,G)' else col,
                  mec=col if c == 'HWh(V6,G)' else 'white', mew=0.8 if c == 'HWh(V6,G)' else 0.3, zorder=3)
      num = order.index(c) + 1
      pos = (PERT_NUM_POS if wide else PERT_NUM_POS_COL)[c]
      if pos in ('right', 'left'):
        ax.annotate(str(num), (x, y), xytext=(4 if pos == 'right' else -4, 0), textcoords='offset points',
                    ha='left' if pos == 'right' else 'right', va='center', fontsize=8, zorder=5,
                    bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none'))   # the dashed model line passes behind
      elif pos == 'above':
        ax.annotate(str(num), (x, 100 * float(r.observed_ci_high)), xytext=(0, 1.5), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8)
      else:
        ax.annotate(str(num), (x, 100 * float(r.observed_ci_low)), xytext=(0, -1.5), textcoords='offset points',
                    ha='center', va='top', fontsize=8)
      rows.append({'contrast': c, 'number': num, 'group': 'platform pair' if c in PERT_HW else 'one platform',
                   'n_seed_pairs': int(r.n_seed_pairs), 'delta_over_mu': r.delta_over_mu, 'ratio_ci_low': r.ratio_ci_low,
                   'ratio_ci_high': r.ratio_ci_high, 'observed_flip_rate': r.observed_flip_rate,
                   'observed_ci_low': r.observed_ci_low, 'observed_ci_high': r.observed_ci_high,
                   'predicted_flip_rate': r.predicted_flip_rate, 'predicted_ci_low': r.predicted_ci_low,
                   'predicted_ci_high': r.predicted_ci_high})
  hs = [ax.plot([], [], 'o', color=NAVY, ms=3.8, mec='white', mew=0.3)[0],
        ax.plot([], [], 'o', color=NAVY, ms=3.8, mfc='white', mec=NAVY, mew=0.8)[0],
        ax.plot([], [], 'D', color=ROSE, ms=3.8, mec='white', mew=0.3)[0], model_line]
  ax.set_xlim(0, PERT_XMAX)
  ax.set_xticks([k / 10 for k in range(7)])
  ax.set_xticks([k / 20 for k in range(1, 12, 2)], minor=True)
  ax.set_ylim(0, PERT_YMAX_COL)
  ax.set_yticks(range(0, 36, 5))
  # note 3 of 18 November 2026: the y label stands above the axis (R90); since ISC round 5 (column version) and round 6
  # (wide version) of 2026-12-09 the axis ends at 35, its last tick, under the legend
  ax.set_xlabel('Median ranking-score difference / median ranking margin')
  ax.set_ylabel('Top-1 flip rate (%)')
  leg_kw = dict(fontsize=8, handletextpad=0.4, borderpad=0.4, labelspacing=0.3)
  # Key of the numbered points (options round of 2026-11-19): under the x label, in two columns, numbers in order;
  # the figure grows at the bottom by the key's height, so the axes keep their size and place in inches
  if set(PERT_KEY) != set(order):
    raise SystemExit(f'Fig. 3 key: {sorted(PERT_KEY)} against the points {sorted(order)}')
  rows_k = (len(order) + 1) // 2
  pad_in, row_in = 0.08, PERT_KEY_ROW_PT / 72
  extra = pad_in + rows_k * row_in + 0.02
  W0, H0 = fig.get_size_inches()
  bot_in, top_in = fig.subplotpars.bottom * H0, (1 - fig.subplotpars.top) * H0
  fig.set_size_inches(W0, H0 + extra)
  fig.subplots_adjust(bottom=(bot_in + extra) / (H0 + extra), top=1 - top_in / (H0 + extra))
  key_texts = []
  for k, c in enumerate(order):
    col, row = divmod(k, rows_k)
    key_texts.append(fig.text(PERT_KEY_COL_IN[col], extra - pad_in - (row + 0.5) * row_in, f'{k + 1}  {(PERT_KEY if wide else PERT_KEY_COL)[c]}',
                              transform=fig.dpi_scale_trans, ha='left', va='center', fontsize=8))
  fig.canvas.draw()
  rend = fig.canvas.get_renderer()
  xl = ax.xaxis.label.get_window_extent(rend)
  kb = [t.get_window_extent(rend) for t in key_texts]
  if max(b.y1 for b in kb) >= xl.y0 - 2:
    raise SystemExit('Fig. 3: the key meets the x label')
  if max(b.x1 for b in kb[:rows_k]) >= min(b.x0 for b in kb[rows_k:]) - 6:
    raise SystemExit('Fig. 3: the key\'s two columns touch')
  # ISC round 4 of 2026-12-09, second reading (STY-03, rule of the first reader: no rotated axis label): the column
  # version writes its y label horizontally above the axis again; the axes give up the room at the top, so the figure
  # keeps its height (the float does not grow)
  room = (YLAB_PAD_PT + 1.3 * ax.yaxis.label.get_fontsize()) / 72
  if wide:
    # ISC round 6 of 2026-12-09: the wide version grows at the top by that room, as ylabel_top(grow=True) made it grow
    # until round 5, so that it keeps its height; its y label and its legend stand in that room, as in the column version
    W0, H0 = fig.get_size_inches()
    q = ax.get_position()
    fig.set_size_inches(W0, H0 + room)
    ax.set_position([q.x0, q.y0 * H0 / (H0 + room), q.width, q.height * H0 / (H0 + room)])
  # ISC round 24 of 2026-12-21: the axes stand in the middle of the figure, with the y tick labels at the left margin and
  # the legend at the right one, and the key of the points is centered under the axes
  edge_axes(fig, ax, center=True)
  fig.canvas.draw()
  kb = [t.get_window_extent(fig.canvas.get_renderer()) for t in key_texts]
  shift = (fig.bbox.width - min(b.x0 for b in kb) - max(b.x1 for b in kb)) / 2 / fig.dpi
  for t in key_texts:
    t.set_x(t.get_position()[0] + shift)
  W1, H1 = fig.get_size_inches()
  q = ax.get_position()
  # ISC round 5 of 2026-12-09 (C1-10 of the second reading of round 4): the legend left the axes, where it covered the
  # numbers of points 6, 7, and 9 and the tops of some bars. It stands above the axes, at the right margin of the figure
  # (FIG_EDGE_PT from the edge since ISC round 24) and beside the y label, in its round-4 frame and words; the axes end below it,
  # and the figure keeps its height. ISC round 6 of 2026-12-09: the wide version (Fig. S4) sets its legend the same way,
  # in two columns, since it has the width (until round 5 it stood inside the axes, R90)
  wide_kw = dict(ncols=2, columnspacing=1.2) if wide else {}
  leg = fig.legend(hs, PERT_LEGEND, loc='upper right', bbox_to_anchor=(1 - FIG_EDGE_PT / 72 / W1, 1 - 0.5 / 72 / H1), borderaxespad=0,
                   frameon=True, framealpha=1, edgecolor='#BBBBBB', fancybox=False, **wide_kw, **leg_kw)
  leg.get_frame().set_linewidth(0.5)
  fig.canvas.draw()
  lb = leg.get_window_extent().transformed(fig.transFigure.inverted())
  top = min(q.y1 - (0 if wide else room) / H1, lb.y0 - PERT_LEG_GAP_PT / 72 / H1)
  ax.set_position([q.x0, q.y0, q.width, top - q.y0])
  ylabel_top(fig, ax, 'Top-1 flip rate (%)', grow=False)
  # every number and every bar stays inside the axes, below the legend, and clear of the other numbers
  fig.canvas.draw()
  rend = fig.canvas.get_renderer()
  nums = [t for t in ax.texts if t.get_text().strip().isdigit()]
  if len(nums) != len(order):
    raise SystemExit(f'Fig. 2: {len(nums)} numbers drawn for {len(order)} points')
  lbb, abb = leg.get_window_extent(rend), ax.bbox
  for t in nums:
    bb = t.get_window_extent(rend)
    if bb.overlaps(lbb) or bb.y1 > abb.y1 or bb.y0 < abb.y0 or bb.x1 > abb.x1:
      raise SystemExit(f'Fig. 2: the number {t.get_text()} meets the legend or leaves the axes')
    for u in nums:
      if u is not t and bb.overlaps(u.get_window_extent(rend)):
        raise SystemExit(f'Fig. 2: the numbers {t.get_text()} and {u.get_text()} meet')
  if max(float(p.loc[c, 'delta_over_mu']) for c in p.index) > PERT_XMAX:
    raise SystemExit('Fig. 2: a point lies beyond the x axis')
  if max(100 * float(p.loc[c, 'observed_ci_high']) for c in p.index) > PERT_YMAX_COL:
    raise SystemExit('Fig. 2: a bar runs above the y axis')
  save(fig, 'fig4_perturbation' + ('_wide' if wide else ''), ROLE_EXPL, 'Supplementary figure (Fig. 2 of an earlier draft, moved for space): top-1 flip rate against the ratio of the median ranking-score '
       'shift to the median top-two margin, nine contrasts, with the two-sample model' +
       (', 7.16 in wide for the supplement' if wide else ''))
  if wide:
    return None
  write_csv(out, 'fig4_perturbation', pd.DataFrame(rows), ROLE_EXPL,
            f'CSV twin of the supplementary perturbation figure ({EXPL}/c_perturbation.csv; PR(V6), PR(G) and HWh(V6,G) from '
            f'{PREC5_EXPL}/exploratory_c.csv, five seeds; the line is analysis/exploratory.py predicted_flip_rate)')
  return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 5, seed curve (follow-up 8)

def seed_curve(q3):
  d = q3[(q3.statistic == 'success_difference') & (q3.condition == 'V5-G') & (q3.targets == 'all 60')]
  return d.sort_values('n_seeds').reset_index(drop=True)


def fig_seeds(out, save, plt, q3, wide=False):
  d = seed_curve(q3)
  W = 7.16 if wide else 3.5
  fig, ax = plt.subplots(figsize=(W, 2.25))     # 2.1 in cut the y label at the top (R89)
  fig.subplots_adjust(**col_margins(W, left=0.13, right=0.985, top=0.97, bottom=0.18))
  ax.axhspan(-2, 2, color=BAND, lw=0, zorder=0)
  ax.axhline(0, color=INK, lw=0.5, zorder=1)
  two = d.n_seeds == 2
  ax.vlines(d.n_seeds[~two], 100 * d.ci_low[~two], 100 * d.ci_high[~two], color=NAVY, lw=1, zorder=2)
  ax.plot(d.n_seeds[~two], 100 * d.estimate[~two], 'o', ms=3.6, color=NAVY, mec='white', mew=0.3, zorder=3)
  ax.plot(d.n_seeds[two], 100 * d.estimate[two], 'D', ms=4.2, color=ROSE, mec='white', mew=0.3, zorder=4)
  ax.set_xticks([1, 2, 5, 10, 15, 20])
  ax.set_xlim(0.3, 20.7)
  ax.set_yticks(range(-8, 9, 2))
  ax.set_ylim(-9.2, 9.2)
  # ISC round 12 of 2026-12-19 (decision 3): \mathit, because mathtext.default is 'regular' and $n$ alone prints upright
  ax.set_xlabel('First $\\mathit{n}$ seeds')     # ISC version of 2026-12-08 (item AP14): italic n, as in the caption
  ax.set_ylabel('v5e minus L4 success rate (points)')
  ax.text(20.6, 8.6, 'Band: ±2 points', ha='right', va='top')
  r2 = d[two].iloc[0]
  ax.plot([9.0], [-7.6], 'D', ms=4.2, color=ROSE, mec='white', mew=0.3)
  # ISC round 12 of 2026-12-19 (decision 3): the symbol n in italics, as in the x label and the caption (\mathit, as above)
  ax.text(9.6, -7.6, f'$\\mathit{{n}}$ = 2: interval [{pc(r2.ci_low)}, {pc(r2.ci_high)}]', va='center')
  edge_axes(fig, ax)     # ISC round 24 of 2026-12-21: equal white margins at the left and at the right
  ylabel_top(fig, ax, 'v5e minus L4 success rate (points)')
  save(fig, 'fig5_seed_curve' + ('_wide' if wide else ''), 'follow-up 8 (outside the pre-registered study)',
       'Fig. 5: v5e minus L4 success of the overall top-1 against the first n seeds, 60 targets' +
       (', 7.16 in wide for the supplement' if wide else ''))
  if wide:
    return None
  write_csv(out, 'fig5_seed_curve', d[['n_seeds', 'condition', 'statistic', 'targets', 'n_targets', 'estimate', 'ci_low',
                                       'ci_high']], 'follow-up 8', 'CSV twin of Fig. 5 (fractions, seeds_20261102/q3.csv)')
  return d


# ---------------------------------------------------------------------------------------------------------------------
# Reserves R1 and R2

def fig_cost(out, save, plt, cost):
  c = cost[cost.cache == 'fresh']
  cols = [('median_usd_per_structure_standard', '(a) On demand'), ('median_usd_per_structure_spot', '(b) Spot'),
          ('median_usd_per_structure_flex_start', '(c) Flex-start')]
  fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True, sharex=True)
  fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.21, wspace=0.16)
  rows = []
  for ax, (col, t) in zip(axes, cols):
    for p, cc, m, ls in (('V5', NAVY, 'o', '-'), ('V6', NAVY, 's', '--'), ('G', ROSE, 'D', '-'), ('GT', ROSE, '^', '--')):
      d = c[c.platform == p].sort_values('bucket')
      if d[col].notna().any():
        ax.plot(d.bucket, d[col], color=cc, marker=m, ls=ls, ms=3.4, label=ARM_NAME[p])
        rows += [{'platform': p, 'bucket': int(r.bucket), 'price_model': col, 'usd_per_structure': getattr(r, col)}
                 for r in d.itertuples()]
    ax.set_yscale('log')
    ax.set_title(t, loc='left', pad=2, fontstyle='italic')
    ax.set_xticks([256, 512, 768, 1024])
    ax.set_xlabel('Token bucket')
  axes[0].set_ylabel('USD per structure')
  axes[0].legend(ncol=2, loc='lower right', handletextpad=0.4, columnspacing=0.8, borderaxespad=0.1)
  ylabel_top(fig, axes[0], 'USD per structure')
  save(fig, 'figR1_cost', 'pre-specified (Q2, M6); reserve', 'Reserve R1: USD per structure by bucket and price model')
  write_csv(out, 'figR1_cost', pd.DataFrame(rows), 'pre-specified (Q2, M6); reserve', 'CSV twin of R1')


def fig_size(out, save, plt, large_hw, rule):
  fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.5), sharey=True, gridspec_kw={'width_ratios': [1.3, 1]})
  fig.subplots_adjust(left=0.41, right=0.975, top=0.97, bottom=0.30, wspace=0.08)
  rows = []
  for i, (pair, rc) in enumerate((('HW(V5,V6)', 'RC(V5)'), ('HW(V6,G)', 'RC(V6)'))):
    for g, off, fill in (('large', -0.12, True), ('control', 0.12, False)):
      r = pick(large_hw, targets='all', group=g, hardware=pair, recompilation=rc, statistic='flip_top1')
      axes[0].plot([100 * r.ci_low, 100 * r.ci_high], [i + off] * 2, color=NAVY, lw=1)
      axes[0].plot(100 * r.estimate, i + off, 'o', ms=3.8, color=NAVY, mfc=NAVY if fill else 'white', mew=0.9)
      rows.append({'pair': pair, 'reference': rc, 'group': g, 'estimate': r.estimate, 'ci_low': r.ci_low,
                   'ci_high': r.ci_high})
    d = pick(rule, pair=pair, statistic='flip_top1')
    axes[1].plot([100 * d.ci_low, 100 * d.ci_high], [i] * 2, color=ROSE, lw=1)
    axes[1].plot(100 * d.estimate, i, 'D', ms=3.4, color=ROSE, mec='white', mew=0.3)
    rows.append({'pair': pair, 'reference': rc, 'group': 'large minus control', 'estimate': d.estimate,
                 'ci_low': d.ci_low, 'ci_high': d.ci_high})
  axes[1].axvline(0, color=INK, lw=0.6)
  axes[0].set_yticks([0, 1], ['v5e vs v6e\nminus recompile v5e', 'v6e vs L4\nminus recompile v6e'])
  axes[0].set_ylim(1.5, -0.5)
  axes[0].set_xlabel('Points')
  axes[1].set_xlabel('Large minus control', ha='right', x=1.0)
  for ax in axes:
    ax.tick_params(axis='y', length=0)
  save(fig, 'figR2_size', 'follow-up 10 (outside the pre-registered study, OSF addendum); reserve',
       'Reserve R2: platform pair minus recompilation by group (filled large, open control) and large minus control')
  write_csv(out, 'figR2_size', pd.DataFrame(rows), 'follow-up 10; reserve', 'CSV twin of R2')


# ---------------------------------------------------------------------------------------------------------------------
# Tables I to IV

# the rows of Table I follow the devices: v5e, v6e, L4, A100, H100, Xeon, each with its base arm first (2026-12-17)
ARM_FOLDER = {'V5': 'main', 'V6': 'main', 'V6h': 'main', 'G': 'main', 'GT': 'main', 'Gd': 'main', 'Gh': 'main',
              'A': 'a100', 'AT': 'a100', 'Ah': 'a100', 'H': 'h100', 'C': 'main'}
PRICE_KEY = {'TPU v5 lite': ('v5e', 'v5litepod-1'), 'TPU v6 lite': ('v6e', 'ct6e-standard-1t'),
             'NVIDIA L4': ('l4', 'g2-standard-8'), 'cpu': ('cpu', 'n2-highmem-16'),
             'NVIDIA A100-SXM4-80GB': ('a100', 'a2-ultragpu-1g'), 'NVIDIA H100 80GB HBM3': ('h100', 'a3-highgpu-1g')}


def table_arms(out, samples, prices):
  std = prices[prices.provisioning == 'standard'].dropna(subset=['usd_per_hour'])
  rows = []
  for arm, folder in ARM_FOLDER.items():
    s = samples[folder]
    s = s[(s.platform == arm) & s.repetition.isin(['r1', 'r2'])]
    dk = s.device_kind.iloc[0]
    diffs = []
    att, mp, cfg = set(s.attention.dropna()), set(s.matmul_precision.dropna()), set(s.config)
    if att == {'triton'}:
      # labels of 2026-11-17, in words; ISC round 10 of 2026-12-19: "Triton attention" and "deterministic flag", the
      # names that the text uses
      diffs.append('Triton attention')
    elif att != {'xla'}:
      raise SystemExit(f'{arm}: attention {att}')
    if mp == {'highest'}:
      diffs.append('highest matrix-product precision')
    elif mp:
      raise SystemExit(f'{arm}: matmul precision {mp}')
    if any(c.endswith('_det') for c in cfg):
      diffs.append('deterministic flag')
    jax = sorted(set(s.jax.astype(str)))
    lt = sorted(set(s.libtpu.dropna().astype(str)))
    pf, mt = PRICE_KEY[dk]
    p = std[(std.platform == pf) & (std.machine_type == mt)].set_index('region')
    regions = sorted(set(s.zone.str.rsplit('-', n=1).str[0]))
    applied = sorted({float(p.usd_per_hour.get(r, p.usd_per_hour['europe-west4'])) for r in regions})
    usd = f'{applied[0]:.2f}' if len(applied) == 1 or f'{applied[0]:.2f}' == f'{applied[-1]:.2f}' \
        else f'{applied[0]:.2f}/{applied[-1]:.2f}'     # two prices with a slash
    read_on = ', '.join(sorted(set(p.read_on.astype(str))))
    rows.append({'arm': arm, 'device': DEVICE_LABEL[dk], 'differs from base': '; '.join(diffs) or 'base',
                 'jax': ', '.join(jax), 'libtpu': ', '.join(lt), 'on-demand USD/h': usd, 'price read on': read_on})
  df = pd.DataFrame(rows)
  if not df['on-demand USD/h'].str.contains('/').any():
    raise SystemExit('Table I: no arm has two prices; drop the sentence of note 5 from the TI_main note')
  # LaTeX: jax and libtpu are one version each, stated in the note, so the table fits 3.5 in at \footnotesize unscaled
  jx, ltx = set(df.jax), set(df.libtpu) - {''}
  if len(jx) != 1 or len(ltx) != 1 or ', ' in next(iter(jx)) + next(iter(ltx)):
    raise SystemExit(f'Table I: jax {jx}, libtpu {ltx} are no longer one version each')
  tpu = df[df.device.str.startswith('TPU')].arm.tolist()
  assert set(df[df.libtpu != ''].arm) == set(tpu)
  # Style round of 2026-11-19: no device column (the arm's name gives the device; the memory of the A100 and the
  # H100, 80 GB, is in the note), so the table fits the column at \footnotesize without scaling
  tdf = df.drop(columns=['price read on', 'jax', 'libtpu', 'device']).rename(columns={'on-demand USD/h': 'USD/h'})
  big = sorted(set(df[df.device.str.endswith(' 80 GB')].device.str[:-6]))
  if big != ['A100', 'H100'] or set(df.device) - set(DEVICE_LABEL.values()):
    raise SystemExit(f'Table I: devices with 80 GB {big}; the note names the A100 and the H100')
  sw = samples['sw']
  sw_v = sorted(set(sw.jax.astype(str)))
  # every cell stays on one line, so a row reads at a glance; without the device column the table fits the column
  write_table(out, 'TI_arms', df, 'Arms of the Main Study and of Follow-Ups 3 and 9', 'design', colspec='llr',
              tex_df=tdf,
              notes=[ARMS_NOTE.replace('list price.', 'list price in each run\'s region.') +
                     ' For regions without a recorded price, USD/h is the europe-west4 price. Arms with two prices ran in '
                     'regions with different prices.'])
  # Reading notes of 2026-11-20: in the body, Table I fills the column exactly at 9 pt, unscaled: the same rows in a
  # tabular* as wide as the line, with the extra space between the columns (\extracolsep{\fill}), so its rules line up
  # with the text. The one-column supplement keeps TI_arms.tex at its natural width.
  body = (out / 'tables' / 'TI_arms.tex').read_text()
  head = '\\begin{tabular}{@{}llr@{}}'
  if body.count(head) != 1 or body.count('\\end{tabular}') != 1:
    raise SystemExit('Table I: the tabular header changed; update TI_arms_col')
  col = body.replace('% TI_arms.', '% TI_arms_col (Table I of the body, as wide as the column).', 1) \
      .replace(head, '\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llr@{}}').replace('\\end{tabular}', '\\end{tabular*}')
  # the % after \end{tabular*} drops the end-of-line space, which would make the box 3 pt wider than the line and
  # let \fitcol scale the table to 98.8%
  (out / 'tables' / 'TI_arms_col.tex').write_text(col.rstrip('\n') + '%\n')
  ASSETS['tables/TI_arms_col.tex'] = ('design', 'Table I of the body: TI_arms.tex as wide as the column')
  return df


T2_GROUP = {'recompilation': 'Recompilation alone', 'primary pair': 'Primary pairs',
            'seed yardstick': 'Change of seed (reference)', 'default use': 'Default Triton attention'}   # R57
# ISC round 4 of 2026-12-09: a second indented row under L4 vs CPU carries +5.0 [0.0, 15.0], which left the note
T2_ROWS = [('recompilation', ['RC(V5)', 'RC(V6)', 'RC(G)']), ('primary pair', ['HW(V5,V6)', 'HW(V6,G)', 'HWminus', 'HW(G,C)',
                                                                             'HWminusC']),
           ('seed yardstick', ['SD(V6)']), ('default use', ['DU'])]


def table_headline(out, con, hwrc, main_dir=None):
  rows = []
  ws = read(main_dir, f'{WINNERS}/summary.csv')   # post hoc: the two returned samples of the changed predictions
  wch = ws[(ws.level == 'seed') & (ws.stratum == 'changed')].set_index('contrast')
  we = read(main_dir, f'{WINNERS_EXT}/summary.csv')   # post hoc 16: L4 vs CPU and default attention, main study
  wex = we[(we.source == 'main') & (we.level == 'seed') & (we.stratum == 'changed')].set_index('contrast')
  NONE, NA = 'none', 'n/a'   # no prediction changed; the measure does not apply

  def returned(c, top1):
    if c == 'SD(V6)':   # sample numbers of different seeds are unrelated
      return NA
    for src in (wch, wex):
      if c in src.index:
        return ang(src.loc[c, 'pose_rmsd_median'])
    if float(top1.estimate) == 0:
      return NONE
    raise SystemExit(f'Table II: no returned value for {c}, whose top-1 rate is not 0')
  for role, names in T2_ROWS:
    for c in names:
      if c in ('HWminus', 'HWminusC'):
        hwc = 'HW(V6,G)' if c == 'HWminus' else 'HW(G,C)'
        d = {s: pick(hwrc, hardware=hwc, recompilation='RC(G)', statistic=s) for s in
             ('flip_top1', 'flip_success', 'flip_matters')}
        rows.append({'role': role, 'contrast': f'{hwc} minus RC(G) (points)', 'pairs': int(pick(con, contrast=hwc,
                     statistic='flip_top1').n), **{k: diff_ci(d[s]) for k, s in
                     (('top-1 flip (%)', 'flip_top1'), ('success flip (%)', 'flip_success'),
                      ('flips that matter (%)', 'flip_matters'))},
                     'ligand RMSD, median (Å)': NA, 'C-alpha RMSD, median (Å)': NA, 'bit-identical samples': NA,
                     'returned, changed (Å)': NA})
        continue
      g = {s: pick(con, contrast=c, statistic=s) for s in ('flip_top1', 'flip_success', 'flip_matters',
                                                          'm4_ligand_rmsd_median', 'm4_ca_rmsd_global_median',
                                                          'bit_identical_fraction')}
      assert g['flip_top1'].role == role, (c, g['flip_top1'].role)
      b = g['bit_identical_fraction']
      # ISC round 5 of 2026-12-09 (NU1-03): a flip that matters is a top-1 flip that is also a success flip (Methods
      # III-C), so for the seed row it rests on the same unrelated sample numbers as the top-1 flip and prints n/a (the
      # 7.7 [3.8, 12.0] of SD(V6) stays in the main study's contrasts.csv)
      # ISC round 10 of 2026-12-19: the seed row's top-1 cell prints n/a too, as in the body's TII_headline_col (the
      # 80.5 [77.5, 83.2] of SD(V6) stays in the main study's contrasts.csv)
      rows.append({'role': role, 'contrast': c, 'pairs': int(g['flip_top1'].n),
                   'top-1 flip (%)': NA if c == 'SD(V6)' else rate_ci(g['flip_top1']),
                   'success flip (%)': rate_ci(g['flip_success']),
                   'flips that matter (%)': NA if c == 'SD(V6)' else rate_ci(g['flip_matters']),
                   'ligand RMSD, median (Å)': sig3_ci(g['m4_ligand_rmsd_median']),
                   'C-alpha RMSD, median (Å)': sig3_ci(g['m4_ca_rmsd_global_median']),
                   'bit-identical samples': f'{round(float(b.estimate) * int(b.n))} of {int(b.n)}',
                   'returned, changed (Å)': returned(c, g['flip_top1'])})
  df = pd.DataFrame(rows)
  gc = pick(hwrc, hardware='HW(G,C)', recompilation='RC(G)', statistic='flip_top1')
  if float(gc.ci_low) > 0 or float(gc.estimate) <= 0:
    raise SystemExit('Table II note: HW(G,C) minus RC(G) no longer "exceeds, with an interval that includes 0"')
  if int(wex.loc['HW(G,C)', 'units_with_pose_rmsd']) != 1:
    raise SystemExit('Table II note: the L4 vs Xeon returned value no longer rests on one prediction')
  ca = pick(con, contrast='HW(V5,V6)', statistic='m4_ca_rmsd_global_median').estimate
  if round(float(ca), 4) != 0.0445:
    raise SystemExit(f'C-alpha median of HW(V5,V6) is {ca}: superseded folder?')
  # LaTeX: short headers and the RMSD medians without their intervals, so the table fits 7.16 in at \footnotesize
  # unscaled (the intervals stay in the CSV twin and the supplement)
  short = {'top-1 flip (%)': 'top-1 (%)', 'success flip (%)': 'success (%)', 'flips that matter (%)': 'matter (%)',
           'ligand RMSD, median (Å)': 'ligand (Å)', 'C-alpha RMSD, median (Å)': 'C-alpha (Å)',
           'bit-identical samples': 'bit-identical', 'returned, changed (Å)': 'top-ranked (Å)'}   # layout E: unit in the head
  gc = pick(hwrc, hardware='HW(G,C)', recompilation='RC(G)', statistic='flip_top1')   # v2c of 2026-11-26 (T9/B2)
  if float(gc.ci_low) > 0:
    raise SystemExit('Table II note: HW(G,C) minus RC(G) no longer has an interval that includes 0')
  t = df.copy()
  for c in ('ligand RMSD, median (Å)', 'C-alpha RMSD, median (Å)'):
    t[c] = t[c].map(lambda v: v.split(' [')[0] if isinstance(v, str) else v)
  t = t.rename(columns=short)
  # Style round of 2026-11-19: an indented row under v6e vs L4 ('v6e vs L4 beyond recompilation (points)' on one line
  # from 2026-11-17, 'minus recompile L4 (points)' before), so the table fits the text width at \footnotesize unscaled
  t['contrast'] = t['contrast'].replace({'HW(V6,G) minus RC(G) (points)': '\\INDENT minus recompile L4 (points)',
                                         'HW(G,C) minus RC(G) (points)': '\\INDENT minus recompile L4 (points)'})
  trows = []
  for role, g in t.groupby('role', sort=False):
    trows.append({'contrast': '\\GROUP ' + T2_GROUP[role]})
    trows += g.drop(columns=['role']).to_dict('records')
  tdf = pd.DataFrame(trows)
  hw = list(tdf.contrast)
  if hw.index('\\INDENT minus recompile L4 (points)') != hw.index('HW(V6,G)') + 1:
    raise SystemExit('Table II: the beyond-recompilation row no longer follows v6e vs L4')
  if hw[hw.index('HW(G,C)') + 1] != '\\INDENT minus recompile L4 (points)':
    raise SystemExit('Table I: the beyond-recompilation row no longer follows L4 vs Xeon')
  write_table(out, 'TII_headline', df, 'Flips and Structural Differences in the Main Study', ROLE_MAIN,
              # 10.4 pt between columns instead of 12: with the indented row the table is 528 pt wide at the default,
              # 12 pt over the text width, and 515.5 pt with it (2026-11-19); ISC round 4 of 2026-12-09: 9.1 pt, because the
              # unit in the head of the last column (``returned (Å)'') made the table 526.1 pt wide at 10.4 pt (515.7 pt at 9.1 pt)
              colspec='@{\\hspace{8.2pt}}'.join('lrlllllll'), tex_df=empty_cells(tdf),
              # minimal note of 2026-11-19 (captions describe, the text interprets); the seed row keeps one line of
              # legend, and Methods (Contrasts and Statistics) explains it
              # options round of 2026-11-19 (Table II B): what the reader needs to read the columns; the CPU's 6
              # targets are in Results (IV-A) and the column pairs, the bit-identical count in Methods (III-B)
              # reading notes of 2026-11-20 (50 words): the 57 targets of the ligand and the glycans are in Results
              # (IV-A) and the supplement, why the seed row carries no top-1 information in Methods (III-C); the note
              # now says what none and n/a mean
              # reading notes of 2026-11-23: the n/a part has its own verb
              # ISC round 4 of 2026-12-09: a note of four sentences that describe the columns and rows. The +5.0
              # [0.0, 15.0] of the L4 vs CPU row moved into the second indented row; the registered reference of the
              # indented row, the 4.9% bound, and the degenerate interval are in Results (IV-A) and Methods (III-C);
              # Follow-up 4 is in Results (IV-D)
              # second pass of the same round: two lines at full width; "carries no information" is in Methods
              # (III-C: only the success flip and the structural shifts of the seed contrast are informative), and
              # "none" and "n/a" read as words
              # ISC round 4 of 2026-12-09 (layout E): this full table moved to the appendix; the body prints the
              # one-column flip table below (TII_headline_col). The note says what the returned column measures
              # (finding of the style reading of layout A) and keeps the decided seed-row sentence
              # layout E (same round): 40 words; the units are in the heads, "none" and "n/a" read as words, and the
              # seed-row sentence is kept in a shorter form
              # ISC round 5 of 2026-12-09 (NU1-03): the seed row's flips-that-matter cell prints n/a, so the last sentence
              # covers both cells (Method III-C: of the seed contrast's flips, only the success flip is informative); it names
              # the flips only, because the structural shifts (the Å columns) are informative; 43 words
              # ISC round 10 of 2026-12-19: the seed row's top-1 cell prints n/a, and the last sentence says that these
              # flips do not apply (41 words)
              # ISC round 13 of 2026-12-19 (notes 1, 9, and 15 of Lorenzo): the cells that do not apply print EMPTY_CELL,
              # and the note says what "none" and these cells mean; "seeds 1 to 5" as in Table II, so that the note
              # keeps 43 words
              # ISC round 14 of 2026-12-20 (note 14 of Lorenzo, item 7): "with seeds 1 to 5" instead of the apposition; the
              # row label already names the L4 ("minus recompile L4 (points)"), so the note drops it and keeps 43 words
              notes=['Brackets give 95% intervals over targets. Indented rows subtract recompilation on their targets with seeds 1 to 5. '
                     'Å columns give median RMSDs of paired samples or differing top-ranked ligands (post '
                     'hoc). None means no top-ranked ligand changed. ' + empty_note()])
  table_headline_col(out, df)
  return df


def table_headline_col(out, df):
  """ISC round 4 of 2026-12-09 (layout E, from layout B): the main-study table of the body in one column at 8 pt
  (\\footnotesize), unscaled. Same flip cells as TII_headline (now in the appendix) with their intervals and the same
  two indented rows (L4 recompilation subtracted, seeds 1 to 5); the structure columns stay in TII_headline. The italic
  group labels of TII_headline are kept (decision of the reading notes of 2026-11-17), and the top-1 and flips-that-matter
  cells of the seed row print n/a, because the sample numbers of different seeds are unrelated (ISC round 5 of
  2026-12-09, NU1-03: the flips-that-matter cell too; ISC round 10 of 2026-12-19: TII_headline prints n/a in the same
  cells, and 80.5 [77.5, 83.2] stays in the main study's contrasts.csv)."""
  rates = [('top-1 flip (%)', 'top-1 (\\%)'), ('success flip (%)', 'success (\\%)'), ('flips that matter (%)', 'matter (\\%)')]
  lines = ['% TII_headline_col (one-column table of the body, ISC round 4 of 2026-12-09). Generated by '
           'analysis/paper_assets_isc.py; do not edit.', f'% Role: {ROLE_MAIN}',
           '\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llll@{}}', '\\toprule',
           'contrast & ' + ' & '.join(h for _, h in rates) + ' \\\\', '\\midrule']
  csv = []
  for role, g in df.groupby('role', sort=False):
    lines.append(f'\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{tex(T2_GROUP[role])}}}}} \\\\')
    for _, r in g.iterrows():
      c = r['contrast']
      # ISC round 4 of 2026-12-09 (P1, finding STY S8 on layout E): shorter labels in the first column; the note names the L4
      # recompilation of the indented rows, and the default-attention row names its two arms as Method III-C does
      if c.endswith('minus RC(G) (points)'):
        label = '\\enspace minus recompile'
      elif c == 'DU':
        label = 'L4 Triton vs L4'
      else:
        label = tex(reader_label(c))
      cells = [r[k] for k, _ in rates]
      if c == 'SD(V6)':
        cells[0] = cells[2] = 'n/a'
      # ISC round 13 of 2026-12-19 (notes 1, 9, and 10 of Lorenzo): the LaTeX cells print EMPTY_CELL, the CSV keeps n/a
      lines.append(' & '.join([label] + [tex(EMPTY_CELL if x == 'n/a' else x) for x in cells]) + ' \\\\')
      csv.append({'contrast': label.replace('\\enspace ', '  '), **{k: x for (k, _), x in zip(rates, cells)}})
  lines += ['\\bottomrule', '\\end{tabular*}%']
  if sum(1 for l in lines if 'minus recompile' in l) != 2:
    raise SystemExit('TII_headline_col: two indented rows expected (v6e vs L4 and L4 vs Xeon)')
  body = '\n'.join(lines) + '\n'
  no_em_dash(body, 'TII_headline_col')
  (out / 'tables' / 'TII_headline_col.tex').write_text(body)
  ASSETS['tables/TII_headline_col.tex'] = (ROLE_MAIN, 'one-column main-study table of the body (ISC round 4 of 2026-12-09)')
  write_csv(out, 'TII_headline_col', pd.DataFrame(csv), ROLE_MAIN, 'CSV twin of the one-column main-study table')
  write_note(out, 'TII_headline_col',
             # ISC round 10 of 2026-12-19: the decided text of 40 words; the seed row's n/a cells read as "do not apply"
             # ISC round 14 of 2026-12-20 (note 14 of Lorenzo, item 7): "with seeds 1 to 5" instead of the apposition, 40
             # words; the row label "minus recompile" does not name the L4, so the note keeps it. The note stays on three
             # lines at 8 pt; "with seeds 1 and 2" for the Xeon too would add a fourth line and one line of the body
             ['Flips are percentages of predictions, with 95% intervals over targets. Indented rows subtract L4 '
              'recompilation on their targets with seeds 1 to 5, in points. The Xeon ran 6 targets, seeds 1 and 2. Across '
              # ISC round 13 of 2026-12-19 (note 9 of Lorenzo): the sentence covers both cells of the seed row (Method
              # III-B: for the seed contrast, only success flips and structural shifts are informative); 39 words,
              # 43 with the n/a sentence
              'seeds, only success flips apply.' + ('' if EMPTY_CELL == '' else ' ' + empty_note())],
             ROLE_MAIN, 'note below the one-column main-study table')
  CAPTIONS['capTabHeadlineCol'] = 'Flips in the Main Study'


def gpu_followup_cost(main_dir, prices_df):
  """M6 and M7 of the A100 (follow-up 3) and H100 (follow-up 9) arms A and H, computed here with the functions of
  analysis/cost.py, the definitions of plan section 4 (M6, M7) and interpretations 2 to 4 of section 10's entry of
  2026-10-09, on the follow-ups' samples.csv; prices from cloud/prices.csv of the main checkout, region of each run's
  zone. Returns (cost summary, memory) in the format of the main study's cost_summary.csv and memory.csv."""
  sys.path.insert(0, str(REPO / 'analysis'))
  import types
  import cost as costmod  # noqa: E402
  prices = {}
  for r in prices_df.itertuples():
    v = float(r.usd_per_hour) if not (isinstance(r.usd_per_hour, float) and math.isnan(r.usd_per_hour)) else None
    prices[(r.platform, r.region, r.provisioning)] = (v, r.read_on)
  summ, mems = [], []
  for folder, arm in ((f'{AN}/a100_20261018', 'A'), (f'{AN}/h100_20261104', 'H')):
    args = types.SimpleNamespace(samples=str(main_dir / folder / 'samples.csv'), all_settings=False, labels=None,
                                 include=None, exclude=None)
    p = costmod.processes(args)
    p = p[p.platform == arm]
    c = costmod.cost_table(p, prices, costmod.batch_sizes('subset'))
    summ.append(costmod.summary_table(c))
    mems.append(costmod.memory_table(p))
  s, m = pd.concat(summ, ignore_index=True), pd.concat(mems, ignore_index=True)
  # cross-checks against the follow-ups' own outputs: A's fresh median wall per structure (followup34.py) and memory
  both = read(main_dir, f'{AN}/a100_20261018/cost_both_regions.csv')
  amem = read(main_dir, f'{AN}/a100_20261018/memory.csv')
  for b in (256, 512, 768, 1024):
    w = float(both[(both.platform == 'A') & (both.bucket == b) & (~both.warm)].wall_per_structure_s.iloc[0])
    mine = float(s[(s.platform == 'A') & (s.bucket == b) & (s.cache == 'fresh')].median_wall_s.iloc[0])
    if not math.isclose(w, mine, rel_tol=1e-9):
      raise SystemExit(f'A bucket {b}: median wall {mine} against cost_both_regions {w}')
    x = float(amem[(amem.platform == 'A') & (amem.bucket == b)].compiled_peak_plus_args_gib.iloc[0])
    y = float(m[(m.platform == 'A') & (m.bucket == b)].compiled_peak_plus_args_gib.iloc[0])
    if not math.isclose(x, y, rel_tol=1e-9):
      raise SystemExit(f'A bucket {b}: memory {y} against memory.csv {x}')
  NOTES.append('Table III: A and H rows computed with analysis/cost.py (processes, cost_table, summary_table, '
               'memory_table) on the follow-ups\' samples.csv; A agrees with a100_20261018/cost_both_regions.csv (median '
               'wall, fresh) and memory.csv at every bucket.')
  return s, m


def num_word(n):
  """A count that opens a sentence, in words (ISC version of 2026-12-08)."""
  return {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine',
          10: 'Ten'}[n]


def gib_range(v):
  a, b = f'{min(v):.2f}', f'{max(v):.2f}'
  return a if a == b else f'{a} to {b}'


MONTHS = {9: 'September', 10: 'October', 11: 'November'}


def table_q2(out, cost, mem, memlimit, gpu_cost=None, gpu_mem=None, price_dates=None, batch1024='', memlimit_ah=None,
             warm_th=None):
  """Table III (task of 2026-11-10, A3): compilation and inference split, cost per structure fresh, with compilation
  amortized (plan M6, second variant) and from warm reruns, A100 and H100 rows, and one memory metric on every device
  (M7 as the plan defines it: compiled peak plus arguments). warm_th (warm_th_summary, row of 2026-11-11): the warm
  rows of the L4 Triton and the H100, added to the warm column; None leaves both cells empty."""
  if memlimit_ah is not None:
    memlimit = pd.concat([memlimit, memlimit_ah], ignore_index=True)
  cost_all = pd.concat([cost, gpu_cost], ignore_index=True) if gpu_cost is not None else cost
  mem_all = pd.concat([mem, gpu_mem], ignore_index=True) if gpu_mem is not None else mem
  c = cost_all[cost_all.cache == 'fresh']
  w = cost_all[cost_all.cache == 'warm']
  if warm_th is not None:
    clash = sorted(set(warm_th.platform) & set(w[w.bucket == 1024].platform))
    if clash:
      raise SystemExit(f'warm_th: {clash} already have a warm row at 1024')
    w = pd.concat([w, warm_th], ignore_index=True)
  rows = []
  for arm in ('V5', 'V6', 'G', 'GT', 'A', 'H'):
    r = {'arm': arm}
    for b in (256, 1024):
      x = c[(c.platform == arm) & (c.bucket == b)]
      r[f'compile {b} (s)'] = f'{float(x.median_compile_s.iloc[0]):.0f}'
      r[f'inference {b} (s)'] = f'{float(x.median_inference_s.iloc[0]):.0f}'
    x = c[(c.platform == arm) & (c.bucket == 1024)].iloc[0]
    xw = w[(w.platform == arm) & (w.bucket == 1024)]
    r['USD fresh'] = usd3(x.median_usd_per_structure_standard)
    r['USD amortized'] = usd3(x.median_usd_per_structure_amortised_standard)
    r['USD amortized Spot'] = usd3(x.median_usd_per_structure_amortised_spot)
    r['USD warm'] = usd3(xw.median_usd_per_structure_standard.iloc[0]) if len(xw) else ''
    m = mem_all[(mem_all.platform == arm) & (mem_all.bucket == 1024)].iloc[0]
    r['memory 1024 (GiB)'] = sig3(m.compiled_peak_plus_args_gib)
    r['limit (GiB)'] = sig3(m.device_limit_gib)
    r['largest completed; first failed (tokens)'] = memlimit_cell(memlimit[memlimit.arm == arm])
    rows.append(r)
  df = pd.DataFrame(rows)
  c512 = c[(c.platform == 'C') & (c.bucket == 512)].iloc[0]
  ct = c[c.platform == 'C']
  nwarm = w[(w.platform.isin(['V5', 'V6', 'G', 'GT', 'H'])) & (w.bucket == 1024)].processes
  warm_later = ''
  if warm_th is not None:     # the cells stay at the on-demand price, as the table
    warm_later = (' For the L4 Triton and for the H100, a separate measurement ran the same warm reruns on 10 pilot '
                  'targets.')
  args_gpu = [float(mem_all[(mem_all.platform == a) & (mem_all.bucket == 1024)].compiled_peak_plus_args_gib.iloc[0]) -
              float(mem_all[(mem_all.platform == a) & (mem_all.bucket == 1024)].compiled_peak_gib.iloc[0])
              for a in ('G', 'GT', 'A', 'H')]
  def day(iso):
    return int(iso[8:10]), MONTHS[int(iso[5:7])]
  md = [day(x) for x in price_dates['main']]
  if len({m for _, m in md}) != 1:
    raise SystemExit(f'Table III note: main-study prices read in more than one month {md}')
  main_read = ' and '.join(str(d_) for d_, _ in md) + f' {md[0][1]} {price_dates["main"][0][:4]}'
  fu_read = ', '.join(f'{k} on ' + ' and '.join(f'{day(x)[0]} {day(x)[1]}' for x in v)
                      for k, v in (('A100', price_dates['a100']), ('H100', price_dates['h100'])))
  gib = gib_range(args_gpu)
  if ' to ' in gib:
    raise SystemExit(f'Table III note: arguments on the GPUs are {gib} GiB, not one value')
  # ISC round 10 of 2026-12-19: the A100 and H100 rows name their follow-ups in the LaTeX tables (Q2 is pre-registered
  # for the v5e, v6e, L4, and L4 Triton); the CSV twins keep the arm codes
  fu_arm = {'A': 'A100 (FU3)', 'H': 'H100 (FU9)'}
  write_table(out, 'TIII_q2', df, 'Time, Cost, and Memory per Structure (Q2)', 'pre-specified (Q2: M6 and M7) for the '
              'v5e, v6e, L4 and L4 Triton; follow-ups 3 and 9 for the A100 and H100; memory limit descriptive'
              + ('; warm cost of the L4 Triton and H100 descriptive, measured later' if warm_th is not None else ''),
              # ISC round 10 of 2026-12-19: 11.5 pt between columns instead of 12, because the labels A100 (FU3) and
              # H100 (FU9) made the table 526 pt wide, over the 516 pt text width (about 513 pt with them at 11.5 pt)
              colspec='@{\\hspace{11.5pt}}'.join('lrrrrrrrrrrl'),
              # ISC round 13 of 2026-12-19 (note 16 of Lorenzo): "$\\geq$5120" as in Table V of the body; the CSV twin keeps
              # "at least 5120"
              # ISC round 31 of 2026-12-22 (reading notes, Table S7): the decimal points of the four USD columns in line
              align={c: [pad_decimals] for c in ('USD fresh', 'USD amortized', 'USD amortized Spot', 'USD warm')},
              tex_df=df.assign(arm=df.arm.replace(fu_arm), **{'largest completed; first failed (tokens)': df[
                  'largest completed; first failed (tokens)'].map(lambda v: ('≥' + str(v).split(' ')[-1])
                                                                  if str(v).startswith('at least') else v)}),
              head=[' & \\multicolumn{2}{c}{256 tokens (s)} & \\multicolumn{2}{c}{1024 tokens (s)} & '
                    # ISC version of 2026-12-08 (items AP12, R16-15 and R15-13): the unit after 1024, and "device" for
                    # the device's memory, so that "limit" means only the memory limit in tokens
                    # ISC round 10 of 2026-12-19: GiB over both memory columns, and "at 1024 tokens" only over the
                    # memory of the structure, because the device limit does not depend on the input size; the two
                    # memory heads take two lines, so the table keeps its width
                    '\\multicolumn{4}{c}{USD per structure at 1024 tokens} & \\multicolumn{2}{c}{GiB} & '
                    'memory limit (tokens) \\\\',
                    '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-11}\\cmidrule(l){12-12}',
                    'arm & compile & inference & compile & inference & fresh & amortized & amort.\\ Spot & warm & '
                    # ISC round 13 of 2026-12-19 (note 16 of Lorenzo): "largest completed", the word of Table V, over two
                    # lines so that the table keeps its width
                    'at 1024 & device & largest completed; \\\\',
                    ' & & & & & & & & & tokens & limit & first failed \\\\'],
              # the note's wording is fixed; the values are computed here
              notes=['A structure is one target with one seed and five samples. Times are medians over fresh processes, '
                     'and costs are on demand unless marked Spot. The A100 and H100 rows come from follow-ups.'])
  # ISC round 4 of 2026-12-09: a compact copy for the body (Table III), one column at 8 pt: the inference time at 1024
  # tokens (compilation included), the amortized on-demand cost, the memory metric M7, and the largest input that ran.
  # The same cells as TIII_q2; the appendix and the supplement keep the full table with its notes
  def largest(v):
    v = str(v)
    return ('≥' + v.split(' ')[-1]) if v.startswith('at least') else v.split(';')[0]
  # ISC round 10 of 2026-12-19: the last column is the largest completed input, as its cells (before the semicolon)
  qb = pd.DataFrame({'arm': df['arm'], 'time (s)': df['inference 1024 (s)'], 'cost (USD)': df['USD amortized'],
                     'memory (GiB)': df['memory 1024 (GiB)'],
                     'largest completed (tokens)': df['largest completed; first failed (tokens)'].map(largest)})
  write_table(out, 'TIII_q2_body', qb, 'Time, Cost, and Memory per Structure at 1024 Tokens (Q2)',
              'pre-specified (Q2: M6 and M7) for the v5e, v6e, L4 and L4 Triton; follow-ups 3 and 9 for the A100 and '
              'H100; body copy of TIII_q2', colspec='lrrrr', tex_df=qb.assign(arm=qb.arm.replace(fu_arm)),
              # ISC round 31 of 2026-12-22 (reading notes, Table V): the decimal points of the costs in line
              align={'cost (USD)': [pad_decimals]},
              # two header lines: one line was 7.4 pt wider than the column at \\footnotesize
              head=['arm & time & cost & memory & largest completed \\\\', ' & (s) & (USD) & (GiB) & (tokens) \\\\'],
              # ISC round 4 of 2026-12-09, second pass: two lines; the structure, the shared compilation, and the
              # follow-up rows are in Results (IV-E)
              # ISC round 4 of 2026-12-09 (layout E): the note says that the time includes one compilation per process
              # and that the cost spreads one compilation over the 8 targets of the bucket (finding confirmed in the
              # readings of layouts A and B: the two columns used different bases without saying so)
              # ISC round 4 of 2026-12-09, second reading (C1-03, C3-02, NU2-2): the note says that the cost uses the
              # process wall time, and that the compiled peak already includes the arguments on GPUs
              # ISC round 8 of 2026-12-17: the time is the inference time, and the double count on GPUs is said
              # ISC round 32 of 2026-12-22: the double count on every arm. On the TPUs it follows from the records: at 256
              # tokens the code, the outputs, and the temporary buffers take less memory than the compiled peak
              notes=['Inference times are medians over fresh processes and include one compilation. Costs use the '
                     f'process wall time at on-demand prices and spread one compilation over {batch1024} targets. Memory '
                     'adds the arguments to the compiled peak and so counts them twice.'])
  # Style round of 2026-11-21 (decisions on the doubts): the size of the double count and the CPU's time and
  # cost at 512 moved from the note into the text (Floats Moved From the Main Text); the generator checks the values
  if gib != '1.12' or f'{float(c512.median_wall_s):.0f}' != '3949' or usd3(c512.median_usd_per_structure_standard) != '1.27':
    raise SystemExit(f'TIII_q2: the supplement text prints 1.12 GiB, 3949 s and 1.27 USD; now {gib}, '
                     f'{float(c512.median_wall_s):.0f}, {usd3(c512.median_usd_per_structure_standard)}')
  # Style round of 2026-11-19: the appendix of the main paper prints the same table with a short note (definitions
  # only); the supplement keeps the full note above, with the prices' dates, the GPU arguments, the CPU values and the
  # amortized cost against the median inference time
  write_note(out, 'TIII_q2_app',
             # options round of 2026-11-19 (Table V B): the warm cost, the memory limit and the follow-up rows are
             # in the supplement's full note and in the headers
             # reading notes of 2026-11-20 (61 words); the supplement keeps the full note
             # ISC round 4 of 2026-12-09: the short note of the reading of 2026-12-09 (CAPB); warm-cost targets,
             # the device column, the separate measurement, and the pointer are in the supplement's full note and in
             # the appendix's paragraph on Q2
             # layout E (same round): 39 words, a legend only; the definition of a structure is in Results IV-E, and
             # the supplement's full note keeps it
             # ISC round 8 of 2026-12-17: the Spot prices are named (41 words)
             # ISC round 10 of 2026-12-19: the labels of the A100 and H100 rows name their follow-ups (FU3, FU9); the
             # warm costs at 1024 tokens rest on the 2 pilot targets of that bucket, with seed 1 (cost_summary.csv of
             # the main study and warm_th_20261111/summary.csv: 2 processes each; a100_20261018: repetition w, 2
             # targets); 42 words
             ['Times are medians over fresh runs, and inference includes compilation. Costs are on demand, or at Spot '
              'prices where marked. Memory adds arguments to the compiled peak, which already includes them. '
              'Warm costs rest on 2 pilot targets with seed~1.'],
             'pre-specified (Q2: M6 and M7); appendix of the main paper', 'short note below TIII_q2 in the main paper\'s appendix')
  # Without results/analysis/warm_th_<DATE>/ the warm cells of the L4 Triton and the H100 stay empty and the note
  # keeps a TODO line (warm_th_20261111 exists since 2026-11-11, so the cells and the note's sentence are written).
  if warm_th is None:
    nf = out / 'tables' / 'TIII_q2_note.tex'
    nf.write_text(nf.read_text() + '% TODO warm_th: the warm cost of the L4 Triton and the H100 (empty cells) is written '
                  'when results/analysis/warm_th_<DATE>/ exists; see analysis/paper_assets_isc.py, table_q2.\n')
  return df


def readings_interval(r):
  return 'beyond recompilation' if float(r.ci_low) > 0 else 'not beyond recompilation'


def table_followups(out, d, fu12_targets):
  rows = []

  def add(fu, what, ts, head, reading):
    rows.append({'FU': fu, 'what changed': what, 'targets, seeds': ts, 'headline, 95% interval': head,
                 'reading': reading})
  st = {k: (t, s) for k, _, _, _, t, s in STUDIES}

  def tsx(k):
    return f'{st[k][0]}, {st[k][1]}'
  # FU1
  c, h = d['ppi_con'], d['ppi_hw']
  m = pick(h, hardware='HW(V6,G)', recompilation='RC(G)', statistic='flip_top1')
  s1 = {p: pick(c, contrast=p, statistic='flip_success') for p in ('HW(V5,V6)', 'HW(V6,G)')}
  ones = {p: round(float(r.estimate) * int(r.n)) for p, r in s1.items()}
  assert set(ones.values()) == {1}, ones
  r = s1['HW(V6,G)']
  add('1', 'protein-protein targets, success at DockQ 0.23', tsx('ppi'),
      f'v6e vs L4 minus recompile L4 (the larger reference) {diff_ci(m)} points; success flip {rate_ci(r)}% (one of {int(r.n)} predictions)',
      'descriptive; success flipped in one prediction in each of the two platform pairs')
  # FU2
  e = d['embed']
  n0 = {}
  for p in ('V5 r1 - V6 r1', 'V6 r1 - G r1'):
    x = e[e.pair == p]
    n0[p] = (int((x.single_identical & x.pair_identical).sum()), len(x))
  assert len(set(n0.values())) == 1
  k, n = list(n0.values())[0]
  add('2', 'trunk outputs saved', tsx('embed'), f'trunk outputs bit-identical on {k} of {n} targets, v5e vs v6e '
      'and v6e vs L4', 'present at the trunk output')
  # FU3
  h = d['a100_hw']
  ga, va = (pick(h, hardware=p, recompilation='RC(A)', statistic='flip_top1') for p in ('HW(G,A)', 'HW(V6,A)'))
  s11 = d['fu03_a6']
  s11 = {rid: s11[(s11.id == rid) & (s11.statistic == 'flip_top1')].reading.iloc[0] for rid in ('P1', 'P2')}
  if s11 != {'P1': 'attributed to the platform', 'P2': 'attributed to the default matmul precision'}:
    raise SystemExit(f'{FU03_A6}: section 11 top-1 readings changed ({s11}); Table S8 states platform and precision')
  # ISC round 20 of 2026-12-20: the A100 highest arm ran 60 targets with seeds 1 and 2 (row of 2026-10-16); the L4-A100
  # interval against both references; the section 11 reading of HWh(A,C) includes 0 (inconclusive), and the post hoc
  # reading with recompilation on seeds 1 and 2 (Ha2) attributes it to the platform
  f3 = d['fu03_a6']
  p2, ha2 = (f3[(f3.id == rid) & (f3.statistic == 'flip_top1')].iloc[0] for rid in ('P2', 'Ha2'))
  gl = pick(h, hardware='HW(G,A)', recompilation='RC(G)', statistic='flip_top1')
  if not (float(gl.ci_low) > 0 and float(p2.ci_low) < 0 < float(p2.ci_high) and p2.seeds_x == '1, 2'
          and int(p2.n_targets) == 60 and ha2.reading == 'attributed to the platform'):
    raise SystemExit(f'{FU03_A6} or a100 hw_minus_rc.csv changed; Table S8 row 3 states the L4-A100 interval against '
                     'both references, seeds 1 and 2 of the A100 highest arm, and the inconclusive precision reading')
  add('3', 'A100 (base, Triton, and highest-precision arms)', f'{tsx("a100")}; {int(p2.n_targets)}, 2',
      f'L4 vs A100 minus recompile A100 (the larger reference) {diff_ci(ga)}; v6e vs A100 minus recompile A100 (the larger '
      f'reference) {diff_ci(va)}',
      'our description: L4 vs A100 interval includes 0 against recompilation on the A100 and lies above 0 against '
      'recompilation on the L4; v6e vs A100 interval above 0. Section 11 rule, computed on 26 November 2026, after the '
      'results through Follow-up 21 were read: v6e highest vs A100 highest, platform (top-1); A100 highest vs Xeon, '
      'precision (top-1), inconclusive because the interval includes 0 (a post hoc reading with recompilation on '
      'seeds 1 and 2 gives platform)')
  assert float(ga.ci_low) < 0 < float(ga.ci_high) and float(va.ci_low) > 0
  # FU4
  c = d['cpu_con']
  v5c, v6c = (pick(c, contrast=p, statistic='flip_top1') for p in ('HW(V5,C)', 'HW(V6,C)'))
  bits = [pick(d['main_con'], contrast=p, statistic='bit_identical_fraction') for p in ('RC(V5)', 'RC(V6)')]
  assert all(float(b.estimate) == 1.0 for b in bits) and len({int(b.n) for b in bits}) == 1
  nb = int(bits[0].n)
  line = d['cross_line']
  mm = re.match(r'C\s+\(expected identical\): (\d+)/(\d+) \(target, seed\) bit-identical as expected$', line)
  # v2k of 2026-11-27 (meta M-66): the section 11 reading of HWh(G,C) against RC(G) (cpu60 hw_minus_rc.csv)
  hgc = pick(d['cpu_hw'], hardware='HWh(G,C)', recompilation='RC(G)', statistic='flip_top1')
  if not float(hgc.ci_low) > 0:
    raise SystemExit('Table S8 FU4: HWh(G,C) minus RC(G) no longer lies above 0; the row says platform')
  # v2k (meta M-12): the 12 bit-identical CPU predictions come from the repeated pilot and the main study, not from
  # Follow-up 4
  add('4', 'Xeon on all 60 targets', tsx('cpu60'), f'v5e vs Xeon {rate_ci(v5c)}%; v6e vs Xeon {rate_ci(v6c)}%; recompile '
      f'v5e and recompile v6e bit-identical, {nb} of {nb} samples; L4 highest vs Xeon minus recompile L4 {diff_ci(hgc)}',
      f'section 11 rule: L4 highest vs Xeon, platform (top-1); our description: outside Follow-up 4, the Xeon outputs of '
      f'the repeated pilot and of the main study were bit-identical in {mm.group(1)} of {mm.group(2)} predictions')
  # FU5
  dec = d['feat_decision']
  mi = dec['model_inputs']
  phrase = 'the host is excluded as a source of the HW differences'
  if phrase not in dec['statement']:
    raise SystemExit('feat decision.json: statement changed')
  # ISC round 10 of 2026-12-19: "input preparation", the name that Methods and the Discussion use for featurization
  add('5', 'host input preparation (four CPU families), model inputs only', tsx('feat'),
      f'{mi["identical"]} of {mi["compared"]} model-input comparisons identical',
      'the host is excluded as a source of the differences between platforms')
  # FU6
  h, rule = d['msa_hw'], d['msa_rule']
  t1, ftm = (pick(h, hardware='HW(V6o,Go)', statistic=s, targets='all 60') for s in ('flip_top1', 'flip_matters'))
  br = {s: pick(rule, statistic=s, targets='all 60').branch for s in ('flip_top1', 'flip_success', 'flip_matters')}
  holds, fails = 'the main conclusion holds with official inputs', \
      'the main conclusion does not hold with official inputs (an interval not above 0)'
  if [br['flip_top1'], br['flip_success'], br['flip_matters']] != [holds, holds, fails]:
    raise SystemExit(f'msa reading_rule.csv branches changed: {br}')
  # ISC round 20 of 2026-12-20: the main-study flips that matter against recompilation on the L4 (interval not above 0
  # either) and the official-minus-ColabFold readings ("similar": the interval contains 0, row of 2026-10-19)
  mft = pick(d['main_hw'], hardware='HW(V6,G)', recompilation='RC(G)', statistic='flip_matters')
  sim = rule[[c for c in rule.columns if ' minus HW(' in c]]
  if not float(mft.ci_low) <= 0 or sim.shape[1] != 3 or set(sim.to_numpy().ravel()) != {'similar'}:
    raise SystemExit('Table S8 row 6: the main-study flips that matter minus recompile L4 lie above 0, or an '
                     'official-minus-ColabFold difference is not similar')
  add('6', 'official AlphaFold 3 inputs (alignments, templates)', tsx('msa'),
      f'v6e official vs L4 official minus recompile L4 official {diff_ci(t1)}; flips that matter {diff_ci(ftm)}',
      f'top-1 and success: {holds}; flips that matter: {fails}. Every official minus ColabFold difference is '
      f'similar (its interval includes 0). Our description: in the main study, v6e vs L4 minus recompile L4 also has '
      f'an interval not above 0 for flips that matter ({diff_ci(mft)})')
  # FU7
  c, k, rule = d['sw_con'], d['sw_cmp'], d['sw_rule']
  b6 = pick(c, contrast='SW(V6)', statistic='bit_identical_fraction', targets='all 60')
  sg = pick(k, software='SW(G)', reference='RC(G)', statistic='flip_top1', targets='all 60')
  rec = 'the software stack moves the top-1 less than the chip'
  hl = rule[(rule.statistic == 'flip_top1') & (rule.targets == 'all 60')]
  if set(hl.branch) != {rec}:
    raise SystemExit(f'sw reading_rule.csv headline changed: {set(hl.branch)}')
  add('7', 'software stack (jax 0.10.1) on the same devices', tsx('sw'),
      f'software stack on the v6e: {round(float(b6.estimate) * int(b6.n))} of {int(b6.n)} samples bit-identical; '
      f'software stack on the L4 minus recompile L4 {diff_ci(sg)}',
      'the software stack moves the top-1 less than v6e vs L4, which measures the whole platform stack')
  # FU8
  ans = d['seeds_answer']['all 60']['answer']
  r2 = seed_curve(d['q3']).set_index('n_seeds').loc[2]
  add('8', 'seeds 6 to 20 on the v5e and the L4', tsx('seeds'), f'v5e minus L4 success rate at n = 2: {diff_ci(r2)} (Fig. S3)',
      f'Q3 answer {ans}, not stable')
  # FU9
  h = d['h100_hw']
  cells = {}
  for s in ('flip_top1', 'flip_success', 'flip_matters'):
    for rc in ('RC(H)', 'RC(A)'):
      cells[s, rc] = pick(h, hardware='HW(H,A)', recompilation=rc, statistic=s, targets='all 60')
  rd = {s: {readings_interval(cells[s, rc]) for rc in ('RC(H)', 'RC(A)')} for s in ('flip_top1', 'flip_success',
                                                                                     'flip_matters')}
  if rd != {'flip_top1': {'beyond recompilation'}, 'flip_success': {'not beyond recompilation'},
            'flip_matters': {'not beyond recompilation'}}:
    raise SystemExit(f'FU9 readings changed: {rd}')
  head = '; '.join(f'{lab} {diff_ci(cells[s, "RC(H)"])} against recompile H100, {diff_ci(cells[s, "RC(A)"])} against '
                   'recompile A100'
                   for s, lab in (('flip_top1', 'top-1'), ('flip_success', 'success'), ('flip_matters', 'flips that matter')))
  add('9', 'H100, settings of the A100', tsx('h100'), f'H100 vs A100 minus recompilation: {head}',
      'top-1: beyond recompilation; success and flips that matter: not beyond recompilation (against recompilation on '
      'both GPUs). AlphaFold 3\'s documentation names the A100 and H100 as the GPUs on which numerical accuracy was verified')
  # FU10
  rule = d['large_rule']
  ws, hs = [], []
  for pair in ('HW(V5,V6)', 'HW(V6,G)'):
    r = pick(rule, pair=pair, statistic='flip_top1')
    if r.answer != 'no size difference detected at this sample size':
      raise SystemExit('large reading_rule.csv answer changed')
    hs.append(f'{clab(pair + " minus " + r.reference)} {diff_ci(r)} (width {pc(r.interval_width)})')
  add('10', 'large targets (1025--1536 tokens) against size controls (at most 1024 tokens)', tsx('large'),
      'large minus control: ' + '; '.join(hs), 'no size difference detected at this sample size')
  # FU11
  rule, h = d['repl_rule'], d['repl_hw']
  hs = [diff_ci(pick(h, hardware=p, recompilation=rc, statistic='flip_top1', targets='all 72'))
        for p, rc in (('HW(V5,V6)', 'RC(V5)'), ('HW(V6,G)', 'RC(V6)'))]
  hl = rule[rule.role == 'headline']
  if set(hl.answer) != {'replicates'}:
    raise SystemExit('repl headline readings changed')
  nrep = 'does not replicate (interval not above 0)'
  nn, nsec = int((rule.answer == nrep).sum()), int((rule.role == 'secondary').sum())
  assert int((rule[rule.role == 'headline'].answer == nrep).sum()) == 0
  add('11', '72 new targets, three arms rerun', tsx('repl'),
      f'v5e vs v6e minus recompile v5e {hs[0]}; v6e vs L4 minus recompile v6e {hs[1]}',
      f'top-1: replicates (both pairs); secondary: {nn} of {nsec} cells do not replicate (interval not above 0)')
  NOTES.append(f'Table IV FU11: {nn} of {len(rule)} reading cells do not replicate ({nn} of {nsec} secondary cells); '
               'figures_guide.md wrote "4 of 10 secondary cells", the ledger "4 of 10 cells". Table IV prints '
               f'"{nn} of {nsec} cells".')
  # FU12
  h, rule = d['prec_hw'], d['prec_rule']
  hs = [diff_ci(pick(h, hardware='HWh(V6,G)', recompilation='RC(V6)', statistic=s, targets='all 60', seeds='1 to 5'))
        for s in ('flip_top1', 'flip_success', 'flip_matters')]
  a60 = set(rule[(rule.targets == 'all 60') & (rule.seeds == '1 to 5')].reading)
  p39 = set(rule[(rule.targets == 'post-cutoff 39') & (rule.seeds == '1 to 5')].reading)
  if a60 != {'does not shrink to the RC level: attributed to the platform'} or \
     p39 != {'shrinks to the RC level: attributed to the default matmul precision'}:
    raise SystemExit('prec5 reading_rule.csv readings changed')
  nt = fu12_targets.target.nunique()
  # B6 (class B, 2026-11-17): the post-cutoff reading with its numbers, intervals from 0 (prec5 hw_minus_rc.csv)
  h39 = [pick(h, hardware='HWh(V6,G)', recompilation='RC(V6)', statistic=s, targets='post-cutoff 39', seeds='1 to 5')
         for s in ('flip_success', 'flip_matters')]
  if any(float(r.ci_low) != 0.0 for r in h39):
    raise SystemExit('Table IV FU12: a post-cutoff interval no longer starts at 0; the cell says it does')
  # ISC version of 2026-12-08 (reading of 2026-12-06, items S22 and R4-14): "matrix-product precision" as in the text,
  # and the end of the reading cell added after the record's words, which stay (D14)
  add('12', 'highest matrix-product precision on the v6e and the L4 (v6e highest, L4 highest), seeds 3 to 5', tsx('prec5'),
      f'v6e highest vs L4 highest minus recompile v6e: top-1 {hs[0]}; success {hs[1]}; flips that matter {hs[2]}',
      f'all 60: does not shrink to the recompilation level; 39 post-cutoff targets: success {diff_ci(h39[0])} and flips '
      f'that matter {diff_ci(h39[1])}, intervals start at 0 (events on {nt} targets), so by the rule\'s words the two '
      f'rates shrink to the recompilation level, but we add no attribution, and the intervals that include 0 make this '
      'reading inconclusive')   # v2k (meta M-64)
  for row in FU1314_ROWS + FU15_ROW + FU16_ROW + [FU17_21_ROWS[k] for k in sorted(FU17_21_ROWS)] + \
      [FU22_27_ROWS[k] for k in sorted(FU22_27_ROWS)] + [FU28_ROWS[k] for k in sorted(FU28_ROWS)] + \
      [FU29_33_ROWS[k] for k in sorted(FU29_33_ROWS)]:   # paper v3; ISC round 9 of 2026-12-19: follow-ups 29 to 33
    add(*row)
  df = pd.DataFrame(rows)
  write_table(out, 'TIV_followups', df, 'Follow-ups 1 to 33, outside the pre-registered study and specified after the main '
              'results were read (FU10, FU11, and FU13 to FU33 with OSF addenda registered before their runs): what changed, targets and '
              'seeds, headline with 95% interval, and the reading in the record\'s words (for Follow-ups 1 to 4, which have no '
              'reading rule, our description), with the paper\'s names for '
              'platforms and contrasts', ROLE_FU,
              # ISC version of 2026-12-08 (item S22): ragged-right paragraph columns; the note's first sentence with a verb
              colspec='r>{\\raggedright\\arraybackslash}p{2.6cm}l>{\\raggedright\\arraybackslash}p{6.2cm}'
                      '>{\\raggedright\\arraybackslash}p{5.0cm}',
              tex_df=italic_symbol_cells(df))     # ISC round 12 of 2026-12-19 (decision 3): row 8, italic n
  return df


# ---------------------------------------------------------------------------------------------------------------------
# A. Campaign counts and B. log census: the run records of the frozen study sessions

ABSL = re.compile(r'^([WEFID])(\d{4}) \d\d:\d\d:\d\d\.\d+\s+\d+ ([^\]:]+):\d+\] ?(.*)$')
SAMPLE_RE = re.compile(r'seed-\d+_sample-\d+/.*_model\.cif$')
COMPILE_RE = re.compile(r'(Finished |Compiling |Persistent compilation cache)')
# Message classes of the campaign ledger (a process holds a class if any line of its log matches)
CLASSES = [
    ('W compile logging (JAX_LOG_COMPILES)', lambda sev, src, msg, ln: sev == 'W' and src in ('dispatch.py', 'pxla.py')
     and msg.startswith(('Finished ', 'Compiling '))),
    ('UserWarning: int64 in broadcasted_iota truncated to int32', lambda sev, src, msg, ln:
     'Explicitly requested dtype int64 requested in broadcasted_iota' in ln),
    ('E api.py: Failed to run implementation (Tokamax GLU)', lambda sev, src, msg, ln: sev == 'E' and src == 'api.py'
     and 'Failed to run implementation' in msg),
    ('NotImplementedError: Not supported on <device>', lambda sev, src, msg, ln: 'NotImplementedError: Not supported on'
     in ln),
    ('W op.py: Autotuning cache miss for PallasTritonGatedLinearUnit', lambda sev, src, msg, ln: sev == 'W' and
     'Autotuning cache miss for PallasTritonGatedLinearUnit' in msg),
    ('W op.py: Autotuning cache miss for PallasTritonFlashAttention', lambda sev, src, msg, ln: sev == 'W' and
     'Autotuning cache miss for PallasTritonFlashAttention' in msg),
    ('E cuda_timer.cc: Delay kernel timed out', lambda sev, src, msg, ln: sev == 'E' and 'Delay kernel timed out' in msg),
    ('E hugepage_text.cc: File offset incorrectly aligned', lambda sev, src, msg, ln: sev == 'E' and
     'File offset incorrectly aligned' in msg),
    ('E cache.py: Failed to parse autotuning cache file', lambda sev, src, msg, ln: sev == 'E' and
     'Failed to parse autotuning cache file' in msg),
    ('W rdkit_utils.py: Failed to generate conformer', lambda sev, src, msg, ln: sev == 'W' and
     'Failed to generate conformer' in msg),
    ('W compiler.py: Persistent compilation cache hit', lambda sev, src, msg, ln: sev == 'W' and src == 'compiler.py' and
     'Persistent compilation cache hit' in msg),
    ("W hlo_rematerialization: Can't reduce memory use", lambda sev, src, msg, ln: sev == 'W' and
     "Can't reduce memory use below" in msg),
    ('E gpu_hlo_schedule.cc: byte size of input/output arguments', lambda sev, src, msg, ln: sev == 'E' and
     'The byte size of input/output arguments' in msg),
    ('W bfc_allocator: ran out of memory', lambda sev, src, msg, ln: sev == 'W' and 'ran out of memory' in msg and
     'bfc' in src),
    ('JaxRuntimeError: RESOURCE_EXHAUSTED', lambda sev, src, msg, ln: 'JaxRuntimeError: RESOURCE_EXHAUSTED' in ln),
]
# Ledger values (campaign ledger), processes per device in DEVICES order, for comparison only
LEDGER_CLASSES = {
    'W compile logging (JAX_LOG_COMPILES)': (3193, 3064, 5480, 1030, 600, 132),
    'UserWarning: int64 in broadcasted_iota truncated to int32': (3193, 3064, 5480, 1030, 600, 132),
    'E api.py: Failed to run implementation (Tokamax GLU)': (3193, 3064, 0, 0, 0, 132),
    'W op.py: Autotuning cache miss for PallasTritonGatedLinearUnit': (0, 0, 5480, 1030, 600, 0),
    'W op.py: Autotuning cache miss for PallasTritonFlashAttention': (0, 0, 305, 300, 0, 0),
    'E cuda_timer.cc: Delay kernel timed out': (0, 0, 1849, 488, 524, 0),
    'E hugepage_text.cc: File offset incorrectly aligned': (823, 1114, 0, 0, 0, 0),
    'E cache.py: Failed to parse autotuning cache file': (0, 0, 0, 0, 600, 0),
    'W rdkit_utils.py: Failed to generate conformer': (5, 5, 10, 0, 0, 0),
    'W compiler.py: Persistent compilation cache hit': (30, 30, 40, 10, 0, 0),
    "W hlo_rematerialization: Can't reduce memory use": (0, 0, 3, 0, 0, 0),
    'E gpu_hlo_schedule.cc: byte size of input/output arguments': (0, 0, 2, 0, 0, 0),
    'W bfc_allocator: ran out of memory': (0, 0, 2, 0, 0, 0),
    'JaxRuntimeError: RESOURCE_EXHAUSTED': (1, 1, 2, 0, 0, 0),
}
LEDGER_CLASS_LINES = dict(zip([c for c, _ in CLASSES], [7267132, 13499, 198077, 198077, 426672, 29040, 3377, 1937, 600,
                                                          40, 110, 19, 16, 32, 4]))
LEDGER_LEVELS = {'any warning-level line, including compile logging': (3193, 3064, 5480, 1030, 600, 132),
                 'any warning-level line, without compile logging': (35, 35, 5480, 1030, 600, 0),
                 'any error-level line': (3193, 3064, 1850, 488, 600, 132)}
WORDS = ['determin', 'reproduc', 'differ', 'hardware', 'numerical', 'unstable', 'bit-exact', 'fallback', 'fall back',
         'falling back', 'unsupported', 'deprecat']
WORDS_EXPLAINED = ['nan', 'accuracy', 'precision']


# ---------------------------------------------------------------------------------------------------------------------
# Follow-up 3: Q3 and M7 had no generated table; written here from the analysis's
# own q3.csv and memory.csv, cells copied as formatted values.

ROLE_FU3 = 'follow-up 3 (outside the pre-registered study; no reading rule)'
FU3_CONDS = ['V5', 'V6', 'G', 'GT', 'C', 'A', 'AT']


def table_fu03_q3_memory(out, q3, mem):
  q = q3.copy()
  q['n_seeds'] = q.n_seeds.astype(int)
  rows = []
  for n, g in q.groupby('n_seeds'):
    r = {'Seeds': n}
    for c in FU3_CONDS:
      x = g[(g.condition == c) & (g.statistic == 'success_rate')]
      r[c] = pc(x.estimate.iloc[0]) if len(x) else ''
    sp = g[g.statistic == 'spread_max_minus_min']
    r['Spread'] = pc(sp.estimate.iloc[0]) if len(sp) else ''
    rows.append(r)
  write_table(out, 'TS_fu03_q3', pd.DataFrame(rows),
              'Follow-up 3, Q3: success rate of the overall top-ranked sample over the first n seeds, per condition, '
              'with the A100 and the A100 Triton arm added, and the spread between conditions, in %', ROLE_FU3,
              colspec='r' + 'r' * (len(FU3_CONDS) + 1),
              # ISC round 13 of 2026-12-19 (note 15 of Lorenzo): an arm that did not run a seed prints NOT_RUN
              tex_df=pd.DataFrame(rows).map(lambda v: NOT_RUN if v == '' else v))
  pairs = [c for c in q[q.statistic == 'success_difference'].condition.unique() if 'A' in c.split('-')]
  drows = []
  for pr in pairs:
    a_, b_ = pr.split('-')
    r = {'Pair': f'{ARM_NAME[a_]} minus {ARM_NAME[b_]}'}
    for n in sorted(q.n_seeds.unique()):
      x = q[(q.n_seeds == n) & (q.condition == pr) & (q.statistic == 'success_difference')]
      r[f'n = {n}'] = diff_ci(x.iloc[0]) if len(x) and not pd.isna(x.ci_low.iloc[0]) else ''
    drows.append(r)
  write_table(out, 'TS_fu03_q3diff', pd.DataFrame(drows),
              'Follow-up 3, Q3: differences in the success rate of the overall top-ranked sample for every pair with '
              'the A100 or the A100 Triton arm, percentage points, with 95% intervals', ROLE_FU3,
              colspec='l' + 'l' * q.n_seeds.nunique(),
              # ISC round 13 of 2026-12-19 (note 15 of Lorenzo): the Xeon pair at n = 3 to 5 prints NOT_RUN
              tex_df=italic_symbols(pd.DataFrame(drows)).map(lambda v: NOT_RUN if v == '' else v))
  mrows = []
  for r in mem.itertuples():
    mrows.append({'Arm': r.platform, 'Bucket': int(r.bucket), 'Processes': int(r.processes),
                  'Compiled peak + arguments (GiB)': sig3(r.compiled_peak_plus_args_gib),
                  'Compiled peak (GiB)': sig3(r.compiled_peak_gib),
                  'Allocator peak in use (GiB)': sig3(r.alloc_peak_in_use_gib),
                  'Device limit (GiB)': sig3(r.device_limit_gib),
                  'Fraction of limit': f'{float(r.peak_plus_args_fraction_of_limit):.3f}'})
  write_table(out, 'TS_fu03_memory', pd.DataFrame(mrows),
              'Follow-up 3, M7: device memory of the A100, A100 Triton, and A100 highest arms per token bucket against '
              'the device limit', ROLE_FU3,
              colspec='lrrrrrrr')
  return len(rows), len(drows), len(mrows)


# ---------------------------------------------------------------------------------------------------------------------
# Results that do not exist yet (rows of 2026-11-10): follow-up 13 (label why, analysis/fu13.py) and the memory limit
# on A and H (label memlimit_ah, analysis in its own row). Both readers return None while the output folder is absent,
# so the generator then writes nothing for them and Table III keeps "not measured" for A and H. Neither reads a
# session: they read only the analysis outputs, which exist only after the analysis rows.

ROLE_FU13 = ('follow-up 13 (outside the pre-registered study; specified after the results were read; OSF addendum '
             'registered before its runs)')
FU13_FILES = ['checks.csv', 'completeness.csv', 'p_curve.csv', 'p_eps_star.csv', 'l_summary.csv', 'l_first_depth.csv',
              'l_growth.csv', 'f_contrasts.csv', 'f_reading.csv', 'f_secondary.csv', 'f_success.csv', 'f_cost.csv', 'failures.csv',
              'report.md']
L_STYLE = {'V5-V6': ('o', '-'), 'V6-G': ('s', (0, (3, 1.5)))}
L_COLORS = {'V5-V6': NAVY, 'V6-G': ROSE, 'V5-G': GOLD}
MEMLIMIT_COLUMNS = ['arm', 'session', 'sizes_run', 'largest_completed_size', 'stopping_size', 'cause']


def one_output_dir(main_dir, prefix, required):
  """The one results/analysis/<prefix>_<YYYYMMDD>/ folder that holds every required file, or None if there is none.
  Two such folders, or a folder with only some of the files, stop the generator."""
  base = main_dir / AN
  if not base.is_dir():
    return None
  found = sorted(d for d in base.iterdir() if d.is_dir() and re.fullmatch(rf'{prefix}_\d{{8}}', d.name))
  if not found:
    return None
  if len(found) > 1:
    raise SystemExit(f'{prefix}: more than one output folder {[d.name for d in found]}; name the one to use')
  missing = [f for f in required if not (found[0] / f).is_file()]
  if missing:
    raise SystemExit(f'{found[0].name}: missing {missing}')
  return found[0]


def read_opt(main_dir, rel):
  """read() that returns an empty frame for a CSV written from an empty DataFrame."""
  try:
    return read(main_dir, rel)
  except pd.errors.EmptyDataError:
    return pd.DataFrame()


def memlimit_ah_summary(main_dir):
  """summary.csv of the memory-limit analysis on A and H (format of memlimit_20261014/summary.csv), or None."""
  d = one_output_dir(main_dir, 'memlimit_ah', ['summary.csv'])
  if d is None:
    return None
  sm = read(main_dir, str((d / 'summary.csv').relative_to(main_dir)))
  if [c for c in MEMLIMIT_COLUMNS if c not in sm.columns] or not set(sm.arm) <= {'A', 'H'} or sm.arm.duplicated().any():
    raise SystemExit(f'{d.name}/summary.csv: columns {list(sm.columns)}, arms {list(sm.arm)}')
  return sm


WARM_TH_COLUMNS = ['platform', 'bucket', 'cache', 'processes', 'median_usd_per_structure_standard',
                   'median_usd_per_structure_spot']


def warm_th_summary(main_dir):
  """The warm rows at 1024 of the warm-cost completion on GT and H (results/analysis/warm_th_<DATE>/summary.csv, the
  columns of the main study's cost_summary.csv; analysis/warm_th.py writes it only when every check passed), or None.
  Its checks.csv must read pass on every row; one warm row per arm, GT and H, is required. Row of 2026-11-11."""
  d = one_output_dir(main_dir, 'warm_th', ['summary.csv', 'checks.csv'])
  if d is None:
    return None
  rel = lambda f: str((d / f).relative_to(main_dir))  # noqa: E731
  ck = read(main_dir, rel('checks.csv'))
  if not len(ck) or (ck.detail != 'pass').any():
    raise SystemExit(f'{d.name}/checks.csv: a check did not pass')
  sm = read(main_dir, rel('summary.csv'))
  missing = [c for c in WARM_TH_COLUMNS if c not in sm.columns]
  w = sm[(sm.cache == 'warm') & (sm.bucket == 1024)] if not missing else sm
  if missing or sorted(w.platform) != ['GT', 'H']:
    raise SystemExit(f'{d.name}/summary.csv: columns missing {missing}, warm arms at 1024 {sorted(w.platform)}')
  NOTES.append(f'Table III: warm cells of GT and H from {d.name}/summary.csv (analysis/warm_th.py; every check of '
               'checks.csv passed).')
  return w.reset_index(drop=True)


def bf16_sizes(ml, code):
  """The two bfloat16 columns of TS_fu33 (ISC round 10 of 2026-12-19): the largest completed size and the stopping
  size of the memory-limit analysis, "not reached" when no size failed; the same values as memlimit_cell."""
  if len(ml) != 1 or pd.isna(ml.iloc[0].largest_completed_size):
    raise SystemExit(f'TS_fu33: the bfloat16 memory limit of {code} has {len(ml)} rows or no completed size')
  r = ml.iloc[0]
  return {'bfloat16 largest completed (tokens)': f'{int(r.largest_completed_size)}',
          'bfloat16 stopping size (tokens)': 'not reached' if pd.isna(r.stopping_size) else f'{int(r.stopping_size)}'}


def memlimit_cell(ml):
  """Table III's last cell for one arm: 'largest completed; first failed' in tokens, 'at least N' when no size failed,
  'not measured' without a row."""
  if ml is None or len(ml) == 0:
    return 'not measured'
  r = ml.iloc[0]
  done = 'none' if pd.isna(r.largest_completed_size) else f'{int(r.largest_completed_size)}'
  if pd.isna(r.stopping_size):
    return f'at least {done}'
  return f'{done}; {int(r.stopping_size)}'


def fu13_dir(main_dir):
  return one_output_dir(main_dir, 'fu13', FU13_FILES)


def fu13_numbers(main_dir, d):
  """The numbers the paper's text and caption take from follow-up 13, one row each (quantity, estimate, interval, note)."""
  rel = lambda f: str((d / f).relative_to(main_dir))  # noqa: E731
  eps = read_opt(main_dir, rel('p_eps_star.csv'))
  fr = read_opt(main_dir, rel('f_reading.csv'))
  fd = read_opt(main_dir, rel('l_first_depth.csv'))
  gr = read_opt(main_dir, rel('l_growth.csv'))
  fc = read_opt(main_dir, rel('f_cost.csv'))
  fails = read_opt(main_dir, rel('failures.csv'))
  rows = []
  for r in eps.itertuples() if len(eps) else []:
    if int(r.n_targets) == 0:
      rows.append({'quantity': f'eps* {r.pair}, {r.statistic}, HW seeds {r.hw_seeds}', 'estimate': np.nan,
                   'ci_low': np.nan, 'ci_high': np.nan, 'note': 'not computed (no common targets)'})
      continue
    rows.append({'quantity': f'eps* {r.pair}, {r.statistic}, HW seeds {r.hw_seeds} (units of u)',
                 'estimate': r.eps_star_u, 'ci_low': r.ci_low_u, 'ci_high': r.ci_high_u,
                 'note': f'{r.status}; HW rate {r.hw_rate}; {int(r.censored_replicates)} of {int(r.replicates)} '
                         f'replicates at a bound'})
  for r in fr.itertuples() if len(fr) else []:
    rows.append({'quantity': f'D_F, {r.statistic} ({r.role})', 'estimate': r.estimate, 'ci_low': r.ci_low,
                 'ci_high': r.ci_high, 'note': f'{r.reading}; HW(V6f,Gf) {r.hw_f}, RC(Gf) {r.rc_f}, HW(V6,G) {r.hw}, '
                                               f'RC(G) {r.rc}; {int(r.n_targets)} targets'})
  for (pair, kind), g in fd.groupby(['pair', 'kind']) if len(fd) else []:
    v = g.first_depth.dropna()
    rows.append({'quantity': f'first depth, recycle 0, {pair}, {kind}', 'estimate': float(v.median()) if len(v) else np.nan,
                 'ci_low': float(v.min()) if len(v) else np.nan, 'ci_high': float(v.max()) if len(v) else np.nan,
                 'note': f'median (range) over {len(v)} of {len(g)} targets with a first depth'})
  for (pair, kind), g in gr.groupby(['pair', 'kind']) if len(gr) else []:
    v = g.slope_bits_per_block.dropna()
    rows.append({'quantity': f'growth, recycle 0, {pair}, {kind} (bits per block)',
                 'estimate': float(v.median()) if len(v) else np.nan, 'ci_low': float(v.min()) if len(v) else np.nan,
                 'ci_high': float(v.max()) if len(v) else np.nan, 'note': f'median (range) over {len(v)} targets'})
  for r in fc[fc.bucket.astype(str) == 'all'].itertuples() if len(fc) else []:
    for m in ('wall', 'compiled_memory', 'peak_reserved'):
      rows.append({'quantity': f'cost ratio {r.new} to {r.reference}, {m}, all buckets', 'estimate': getattr(r, f'{m}_ratio'),
                   'ci_low': np.nan, 'ci_high': np.nan, 'note': f'{int(r.n_new)} and {int(r.n_reference)} processes'})
  if len(fails):
    for c, g in fails.groupby('condition'):
      rows.append({'quantity': f'failed processes, {c}', 'estimate': len(g), 'ci_low': np.nan, 'ci_high': np.nan,
                   'note': '; '.join(sorted(set(str(x) for x in g.failure.fillna('')))[:3])[:300]})
  return pd.DataFrame(rows, columns=['quantity', 'estimate', 'ci_low', 'ci_high', 'note'])


def fu13_rel(main_dir, d):
  return lambda f: str((d / f).relative_to(main_dir))


def fu13_trunk_out(ls_):
  """Median difference at the trunk output of the last recycle (the largest depth captured there), per pair and kind."""
  last = ls_[ls_.recycle == ls_.recycle.max()]
  out = {}
  for (pair, kind), g in last.groupby(['pair', 'kind']):
    out[(pair, kind)] = float(g.loc[g.depth.idxmax(), 'median_u'])
  return out


def fu13_bars(main_dir, d):
  """Panel (b) of the follow-up 13 figure: top-1 flip rates with the bfloat16 trunk (main study; highest precision from
  follow-up 12, seeds 1 to 5) and with the float32 trunk (follow-up 13), on 60 targets with seeds 1 to 5."""
  rel = fu13_rel(main_dir, d)
  main = read(main_dir, f'{MAINV2}/contrasts/contrasts.csv')
  prec = read(main_dir, f'{AN}/prec5_20261107/contrasts.csv')
  prec = prec[(prec.seeds.astype(str) == '1 to 5') & (prec.targets.astype(str) == 'all 60')]
  fc = read(main_dir, rel('f_contrasts.csv'))
  return [('v6e vs L4', 'bf16', pick(main, contrast='HW(V6,G)', statistic='flip_top1')),
          ('v6e vs L4', 'bf16h', pick(prec, contrast='HWh(V6,G)', statistic='flip_top1')),
          ('v6e vs L4', 'f32', pick(fc, contrast='HW(V6f,Gf)', statistic='flip_top1')),
          ('Recompile, L4', 'bf16', pick(main, contrast='RC(G)', statistic='flip_top1')),
          ('Recompile, L4', 'f32', pick(fc, contrast='RC(Gf)', statistic='flip_top1'))]


FU13_BAR_STYLE = {'bf16': ('bfloat16 trunk', NAVY, None), 'bf16h': ('bfloat16 trunk, highest precision', BAND, None),
                  'f32': ('float32 trunk, highest precision', GOLD, None)}


def fu14_bar_rows(main_dir, d):
  """Panel (b) of Fig. 2: top-1 flip with the bfloat16 trunk (default precision; main study, follow-ups 3 and 9) and
  with the float32 trunk (follow-ups 13 and 14) for the four primary pairs of follow-up 14 and recompilation on the L4.
  A pair whose source is absent (synthetic tests) is left out."""
  def row(src, contrast, **kw):
    if not (main_dir / src).is_file():
      return None
    df = read(main_dir, src)
    m = df[(df.contrast == contrast) & (df.statistic == 'flip_top1')]
    for k, v in kw.items():
      m = m[m[k] == v]
    if len(m) != 1:
      raise SystemExit(f'Fig. 2(b): {contrast} in {src}: {len(m)} rows')
    r = m.iloc[0]
    return {'est': r.estimate, 'lo': r.ci_low, 'hi': r.ci_high}

  def agree(pair):
    src = f'{FU14}/agree.csv'
    if not (main_dir / src).is_file():
      return None
    r = pick(read(main_dir, src), pair=pair)
    return {'est': r.flip_top1, 'lo': r.ci_low, 'hi': r.ci_high}
  mc = f'{MAINV2}/contrasts/contrasts.csv'
  f13 = str((d / 'f_contrasts.csv').relative_to(main_dir))
  rows = [('v5e vs v6e', row(mc, 'HW(V5,V6)'), agree('HW(V5f,V6f)')),
          ('v6e vs L4', row(mc, 'HW(V6,G)'), row(f13, 'HW(V6f,Gf)')),
          ('H100 vs A100', row(f'{AN}/h100_20261104/contrasts.csv', 'HW(H,A)', n=300), agree('HW(Hf,Af)')),
          ('L4 vs A100', row(f'{AN}/a100_20261018/contrasts.csv', 'HW(G,A)'), agree('HW(Gf,Af)')),
          ('Recompile, L4', row(mc, 'RC(G)'), row(f13, 'RC(Gf)'))]
  return [r for r in rows if r[1] is not None and r[2] is not None]


FU13_CLEAR_PT = 2.0      # Fig. 2 (R120b): clearance between title, legend, axes and the next panel's decorations
FU13_EDGE_PT = 1.0       # and between the outermost texts and the figure's edges
FU13_AX_IN = (1.15, 0.75)  # axes heights of panels (a) and (b), in inches (R120b; the R120 preview had 1.276, 0.834)
FU13_LEFT = (0.10, 0.26)   # ISC round 24 of 2026-12-21: first left sides of panels (a) and (b); the passes below set them
GREEN = '#228833'   # no longer drawn (2026-11-19): in grayscale it matched ROSE; the pair marks are GOLD squares


def fu13_prim_seeds12(main_dir, d, main):
  """P22 (class B, 2026-11-17): the band of Fig. 2(a) uses the two primary pairs' top-1 flip rates on seeds 1 and 2,
  the seeds of the perturbation curve, with the study's percentile bootstrap over targets (analysis/contrasts.py
  boot_ci, 10,000 replicates, seed 2026) on the main study's pairs_seed.csv. Checks: the same code on seeds 1 to 5
  reproduces contrasts.csv (estimate and interval), and the seeds 1 and 2 estimate equals hw_rate of follow-up 13's
  p_eps_star.csv. Returns one row per pair with contrast, estimate, ci_low, ci_high."""
  from contrasts import boot_ci, mean as cmean
  sp = read(main_dir, f'{MAINV2}/contrasts/pairs_seed.csv')
  eps = read_opt(main_dir, fu13_rel(main_dir, d)('p_eps_star.csv'))
  rows = []
  for c in ('HW(V5,V6)', 'HW(V6,G)'):
    out = {}
    for seeds in ((1, 2, 3, 4, 5), (1, 2)):
      x = sp[(sp.contrast == c) & (sp.seed_a.isin(seeds))]
      groups = [x[x.target == t].flip_top1.astype(float).values for t in sorted(x.target.unique())]
      lo, hi = boot_ci(groups, cmean, np.random.default_rng(2026), 10000)
      out[seeds] = (cmean(x.flip_top1.astype(float).values), lo, hi)
    reg = pick(main, contrast=c, statistic='flip_top1')
    if any(abs(u - float(v)) > 1e-9 for u, v in zip(out[(1, 2, 3, 4, 5)], (reg.estimate, reg.ci_low, reg.ci_high))):
      raise SystemExit(f'Fig. 2(a): the bootstrap of {c} on seeds 1 to 5 does not reproduce contrasts.csv')
    if len(eps):
      e = eps[(eps.pair == c) & (eps.statistic == 'flip_top1') & (eps.hw_seeds == '1 and 2')]
      if len(e) != 1 or abs(float(e.hw_rate.iloc[0]) - out[(1, 2)][0]) > 1e-9:
        raise SystemExit(f'Fig. 2(a): the seeds 1 and 2 rate of {c} differs from p_eps_star.csv')
    est, lo, hi = out[(1, 2)]
    rows.append(types.SimpleNamespace(contrast=c, estimate=est, ci_low=lo, ci_high=hi))
  NOTES.append('Fig. 2(a) band, seeds 1 and 2: ' + '; '.join(
      f'{r.contrast} {pc(r.estimate)} [{pc(r.ci_low)}, {pc(r.ci_high)}]' for r in rows))
  return rows


FU13_EPS_TICKS = {2.0 ** -6: '1/64', 2.0 ** -3: '1/8', 1.0: '1', 2.0: '2', 4.0: '4', 8.0: '8'}


def fig_fu13(out, save, plt, main_dir, d):
  """The follow-up 13 figure of the main text, one column: (a) the perturbation curve of the top-1 flip rate against
  eps, with the 95% intervals of the two primary pairs' rates (seeds 1 and 2, fu13_prim_seeds12) as a band and the trunk-output
  differences measured by the layer-capture arm as triangles; (b) top-1 flip rates with the bfloat16 and the float32
  trunk.
  Layout of 2026-11-16, y label of (a) along the axis since ISC round 24 of 2026-12-21; the
  measured trunk-output differences on the x axis, single as ROSE triangles and pair as GOLD squares (2026-11-19); ylim 0 to 50 (axis
  and ticks 0 to 40); legend above the panel, under its title, in two rows of three columns, centered on the figure. (b) points and 95% intervals as in Fig. 1 (bfloat16 NAVY above, float32 GOLD below) on a square-root x
  scale from 0 to 26; rows at 4, 3, 2, 1 and recompilation on the L4 at -0.25, with thin rules in the label area only;
  one-row legend between the title and the panel. The height is the least that keeps FU13_CLEAR_PT between every title,
  legend, axes and the decorations of the panel above (two passes: draw, measure, place); the generator stops if any
  clearance is short, if a drawn interval leaves its axis, or if a text leaves the figure.
  For space: clearances 2 pt (FU13_CLEAR_PT) and panel heights 1.15 and 0.75 in (FU13_AX_IN), about 3.46 in in all;
  everything else as above."""
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch
  rel = fu13_rel(main_dir, d)
  curve = read_opt(main_dir, rel('p_curve.csv'))
  ls_ = read_opt(main_dir, rel('l_summary.csv'))
  main = read(main_dir, f'{MAINV2}/contrasts/contrasts.csv')
  prim = fu13_prim_seeds12(main_dir, d, main)
  rcg = pick(main, contrast='RC(G)', statistic='flip_top1')
  g = curve[curve.statistic == 'flip_top1'].sort_values('eps_u')
  marks = fu13_trunk_out(ls_) if len(ls_) else {}
  marks = {k: x for k, x in sorted(marks.items()) if k[0] in ('V5-V6', 'V6-G')}
  bars = fu13_bars(main_dir, d)
  rows = fu14_bar_rows(main_dir, d)
  ys = [4.0, 3.0, 2.0, 1.0, -0.25][:len(rows)] if len(rows) == 5 else list(np.arange(len(rows))[::-1].astype(float))
  # axis limits; the generator stops if a drawn interval leaves them
  A_YMAX, B_XMAX = 50.0, 26.0
  lo, hi = min(float(r.ci_low) for r in prim), max(float(r.ci_high) for r in prim)
  if len(g) and (100 * g.ci_high.max() > A_YMAX or 100 * g.ci_low.min() < 0 or 100 * hi > A_YMAX):
    raise SystemExit(f'Fig. 2(a): an interval leaves the axis 0 to {A_YMAX}')
  for _, b16, f32 in rows:
    for r in (b16, f32):
      if r is not None and (100 * float(r['hi']) > B_XMAX or float(r['lo']) < 0):
        raise SystemExit(f'Fig. 2(b): an interval leaves the axis 0 to {B_XMAX}')
  xa_lim = (2.0 ** -6.6, 2.0 ** 3.6)
  if any(not (xa_lim[0] <= x <= xa_lim[1]) for x in marks.values()):
    raise SystemExit('Fig. 2(a): a measured trunk-output difference leaves the x axis')
  PT = 72.0
  h1, h2 = FU13_AX_IN

  right = 1 - FIG_EDGE_PT / PT / 3.5     # ISC round 24 of 2026-12-21 (0.97 before)

  def draw(top, gap, bot, pad_a, pad_b, left_a, left_b):
    """One drawing with the given margins (points); returns the figure and its measured parts."""
    H = (top + gap + bot) / PT + h1 + h2
    fig = plt.figure(figsize=(3.5, H))
    a = fig.add_axes([left_a, (bot / PT + h2 + gap / PT) / H, right - left_a, h1 / H])
    b = fig.add_axes([left_b, bot / PT / H, right - left_b, h2 / H])
    twin = []
    # (a)
    a.axhspan(100 * lo, 100 * hi, color=BAND, lw=0, zorder=0)
    for r in prim:
      twin.append({'panel': 'a', 'series': f'{r.contrast} seeds 1 and 2', 'x': np.nan, 'y': r.estimate,
                   'y_low': r.ci_low, 'y_high': r.ci_high})
    a.axhline(100 * float(rcg.estimate), color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    twin.append({'panel': 'a', 'series': 'RC(G) seeds 1 to 5', 'x': np.nan, 'y': rcg.estimate, 'y_low': rcg.ci_low,
                 'y_high': rcg.ci_high})
    a.errorbar(g.eps_u, 100 * g.estimate, yerr=[100 * (g.estimate - g.ci_low), 100 * (g.ci_high - g.estimate)],
               color=NAVY, marker='o', ms=3.2, lw=0.9, elinewidth=0.7, capsize=0, zorder=3)
    twin += [{'panel': 'a', 'series': 'flip_top1', 'x': r.eps_u, 'y': r.estimate, 'y_low': r.ci_low,
              'y_high': r.ci_high} for r in g.itertuples()]
    for (pair, kind), x in marks.items():
      # ISC version of 2026-12-08 (items I28 and R16-05): a black edge on the GOLD squares (2.1:1 against white)
      a.plot([x], [0], marker='^' if kind == 'single' else 's', ms=5 if kind == 'single' else 4.2,
             color=ROSE if kind == 'single' else GOLD, mec='none' if kind == 'single' else INK,
             mew=0 if kind == 'single' else 0.5, ls='none',
             clip_on=False, zorder=5)
      twin.append({'panel': 'a', 'series': f'trunk output {pair} {kind}', 'x': x, 'y': np.nan, 'y_low': np.nan,
                   'y_high': np.nan})
    a.set_xscale('log', base=2)
    a.set_xlim(*xa_lim)
    # ISC round 30 of 2026-12-22: a tick and a label at every measured size, and at no other place
    if sorted(float(x) for x in g.eps_u) != sorted(FU13_EPS_TICKS):
      raise SystemExit(f'Fig. 3(a): measured sizes {sorted(g.eps_u)} against the ticks {sorted(FU13_EPS_TICKS)}')
    a.set_xticks(list(FU13_EPS_TICKS))
    a.set_xticklabels(list(FU13_EPS_TICKS.values()))
    a.minorticks_off()
    a.set_ylim(0, A_YMAX)
    a.set_yticks([0, 10, 20, 30, 40])
    a.spines['left'].set_bounds(0, 40)
    # ISC version of 2026-12-08: italic u, as in the caption (ISC round 10 of 2026-12-19: \mathit, because
    # mathtext.default is 'regular' and $u$ alone prints upright)
    a.set_xlabel('Perturbation size (units of $\\mathit{u}$, log scale)')
    a.set_ylabel('Top-1 flip (%)', y=0.4)     # ISC round 24 of 2026-12-21: along the axis, centered on its ticks 0 to 40
    ta = a.set_title('(a) Perturbation arm, v6e', loc='left', fontsize=FS, style='italic', pad=pad_a)
    tri = lambda col, m='^', ms=5: Line2D([], [], marker=m, ms=ms, color=col, mec=INK if col == GOLD else 'none',  # noqa: E731
                                          mew=0.5 if col == GOLD else 0, ls='none')
    # two rows of three columns, filled column by column: (Perturbation, Single), (Primary pairs, Pair), (Recompile)
    la = fig.legend([Line2D([], [], color=NAVY, marker='o', ms=3.2, lw=0.9), tri(ROSE), Patch(color=BAND, lw=0),
                     tri(GOLD, 's', 4.2), Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)))],
                    ['Perturbation', 'Single, measured', 'Primary pairs', 'Pair, measured', 'Recompile, L4'],
                    loc='lower center', bbox_to_anchor=(0.5, a.get_position().y1 + FU13_CLEAR_PT / PT / H),
                    ncol=3, fontsize=8, handletextpad=0.4, borderaxespad=0, borderpad=0, labelspacing=0.25,
                    handlelength=1.4, columnspacing=1.2)
    # (b)
    for y, (lab, b16, f32) in zip(ys, rows):
      for dy, r, col in ((0.17, b16, NAVY), (-0.17, f32, GOLD)):
        if r is None:
          continue
        b.plot([100 * float(r['lo']), 100 * float(r['hi'])], [y + dy] * 2, color=col, lw=1.0, solid_capstyle='butt',
               clip_on=False, zorder=3)
        b.plot(100 * float(r['est']), y + dy, marker='o' if col == NAVY else 's', ms=3.8 if col == NAVY else 3.6,
               color=col, mec='white' if col == NAVY else INK, mew=0.3 if col == NAVY else 0.5, ls='none',
               clip_on=False, zorder=4)     # ISC 2026-12-08 (I28): black edge on the GOLD squares
        twin.append({'panel': 'b', 'series': f'{lab} {"bfloat16" if col == NAVY else "float32"}', 'x': y,
                     'y': r['est'], 'y_low': r['lo'], 'y_high': r['hi']})
    b.set_xscale('function', functions=(lambda v: np.sqrt(np.clip(v, 0, None)), np.square))
    b.set_xlim(0, B_XMAX)
    b.set_xticks([0, 1, 2, 3, 5, 10, 15, 20, 25])     # ISC round 30 of 2026-12-22 (0, 1, 5, 10, 20 before)
    b.set_xticklabels(['0', '1', '2', '3', '5', '10', '15', '20', '25'])
    b.minorticks_off()
    b.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
    b.set_yticks(ys)
    b.set_yticklabels([r[0] for r in rows])
    b.tick_params(axis='y', length=0)
    b.spines['left'].set_visible(False)
    b.axvline(0, color=INK, lw=0.6, zorder=1)
    b.set_xlabel('Top-1 flip (%), with 95% interval')
    tb = b.set_title('(b) Float32-trunk arms', loc='left', fontsize=FS, style='italic', pad=pad_b)
    dot = lambda col, m='o', ms=3.8: Line2D([], [], color=col, lw=1.0, marker=m, ms=ms,  # noqa: E731
                                            mec=INK if col == GOLD else 'white', mew=0.5 if col == GOLD else 0.3)
    lb = fig.legend([dot(NAVY), dot(GOLD, 's', 3.6)], ['bfloat16 trunk', 'float32 trunk, highest'], loc='lower left',
                    bbox_to_anchor=(left_b, b.get_position().y1 + FU13_CLEAR_PT / PT / H), ncol=2, fontsize=8,
                    handletextpad=0.4, borderaxespad=0, borderpad=0, handlelength=1.4, columnspacing=1.2)
    # rules between rows, in the label area only
    for y0, y1 in zip(ys[:-1], ys[1:]):
      yf = fig.transFigure.inverted().transform(b.transData.transform((0, (y0 + y1) / 2)))[1]
      fig.add_artist(Line2D([1 - right, left_b - 0.012], [yf, yf], transform=fig.transFigure, color=RULE_LIGHT, lw=0.3))
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = PT / fig.dpi
    m = {'H_pt': H * PT,
         'title_a': [v * k for v in ta.get_window_extent(r).extents],
         'leg_a': [v * k for v in la.get_window_extent(r).extents],
         'ax_a': [v * k for v in a.get_window_extent(r).extents],
         'deco_a': [v * k for v in a.get_tightbbox(r).extents],
         'title_b': [v * k for v in tb.get_window_extent(r).extents],
         'leg_b': [v * k for v in lb.get_window_extent(r).extents],
         'ax_b': [v * k for v in b.get_window_extent(r).extents],
         'deco_b': [v * k for v in b.get_tightbbox(r).extents]}
    return fig, twin, m

  def gaps(m):
    c = {'title a above legend a': m['title_a'][1] - m['leg_a'][3],
         'legend a above panel a': m['leg_a'][1] - m['ax_a'][3],
         'panel a labels above title b': m['deco_a'][1] - m['title_b'][3],
         'title b above legend b': m['title_b'][1] - m['leg_b'][3],
         'legend b above panel b': m['leg_b'][1] - m['ax_b'][3]}
    e = {'title a below the top': m['H_pt'] - m['title_a'][3], 'panel b labels above the bottom': m['deco_b'][1]}
    return c, e
  top, gap, bot, pad_a, pad_b = 40.0, 50.0, 30.0, 27.0, 18.0
  left_a, left_b = FU13_LEFT
  for _ in range(4):
    fig, twin, m = draw(top, gap, bot, pad_a, pad_b, left_a, left_b)
    c, e = gaps(m)
    placed = [v for k_, v in c.items() if not k_.startswith('legend')]   # the legends sit at their anchors
    off = [FIG_EDGE_PT - m['deco_a'][0], FIG_EDGE_PT - m['deco_b'][0]]     # the labels at the left margin (ISC round 24)
    if (all(abs(v - FU13_CLEAR_PT) < 0.05 for v in placed) and all(abs(v - FU13_EDGE_PT) < 0.05 for v in e.values())
            and all(abs(v) < 0.05 for v in off)):
      break
    plt.close(fig)
    left_a, left_b = left_a + off[0] / PT / 3.5, left_b + off[1] / PT / 3.5
    pad_a += FU13_CLEAR_PT - c['title a above legend a']
    pad_b += FU13_CLEAR_PT - c['title b above legend b']
    top += (FU13_CLEAR_PT - c['title a above legend a']) + FU13_EDGE_PT - e['title a below the top']
    gap += (FU13_CLEAR_PT - c['title b above legend b']) + FU13_CLEAR_PT - c['panel a labels above title b']
    bot += FU13_EDGE_PT - e['panel b labels above the bottom']
  else:
    raise SystemExit(f'Fig. 2: the layout did not settle: {c} {e}')
  if any(v < FU13_CLEAR_PT - 0.05 for v in c.values()) or any(v < FU13_EDGE_PT - 0.05 for v in e.values()):
    raise SystemExit(f'Fig. 2: a title, legend or panel touches another: {c} {e}')
  if m['leg_a'][0] < 0 or m['leg_a'][2] > 3.5 * PT or m['leg_b'][2] > 3.5 * PT:
    raise SystemExit('Fig. 2: a legend leaves the figure')
  FU13_LAYOUT.clear()
  FU13_LAYOUT.update({'height_in': round(m['H_pt'] / PT, 3), **{k: round(v, 2) for k, v in {**c, **e}.items()}})
  print(f'NOTE Fig. 2 layout: height {m["H_pt"] / PT:.3f} in; clearances (pt): '
        + ', '.join(f'{k} {v:.2f}' for k, v in {**c, **e}.items()), flush=True)
  save(fig, 'fig_fu13', ROLE_FU13, 'Follow-up 13: perturbation curve against eps with the primary pairs\' rates and '
       'the measured trunk-output differences; top-1 flip rates with the bfloat16 and the float32 trunk')
  write_csv(out, 'fig_fu13', pd.DataFrame(twin, columns=['panel', 'series', 'x', 'y', 'y_low', 'y_high']), ROLE_FU13,
            f'CSV twin of the follow-up 13 figure ({d.name}/p_curve.csv, l_summary.csv, f_contrasts.csv; '
            f'{MAINV2}/contrasts/contrasts.csv; {FU14}/agree.csv; {AN}/a100_20261018/contrasts.csv; '
            f'{AN}/h100_20261104/contrasts.csv; panel b: x is the row position)')
  return {'p_levels': int(len(g)), 'l_drawn': bool(marks), 'marks': marks, 'prim': prim, 'bars': bars}


FU13_LAYOUT = {}


L_PANELS = [('single', 0), ('single', 10), ('pair', 0), ('pair', 10)]


def fig_fu13_l(out, save, plt, main_dir, d, variant=False):
  """Supplementary figure: the layer-capture arm's median difference (range over the 10 pilot targets as a band) against
  Pairformer depth, single and pair representation, first and last recycle, for the two primary pairs."""
  rel = fu13_rel(main_dir, d)
  ls_ = read_opt(main_dir, rel('l_summary.csv'))
  if not len(ls_):
    return False
  # Note 3 of 18 November 2026: the y labels stand above the panel titles; the figure is 0.4 in taller (0.2 in at the
  # top, 0.2 in between the rows), and the panels keep their size (1.36 in high)
  fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.5), sharex=True)
  fig.subplots_adjust(left=0.09, right=0.99, top=0.846, bottom=0.1, wspace=0.22, hspace=0.467)
  twin = []
  for ax, (kind, rec) in zip(axes.flat, L_PANELS):
    for pair in ('V5-V6', 'V6-G'):
      g = ls_[(ls_.pair == pair) & (ls_.kind == kind) & (ls_.recycle == rec)].sort_values('depth')
      g = g[g.median_u > 0]
      col = L_COLORS[pair]
      lo = g.min_u.clip(lower=g.median_u.min() / 10)
      ax.fill_between(g.depth, lo, g.max_u, color=col, alpha=0.15, lw=0)
      mk, ln = L_STYLE[pair]     # marker and line differ by pair, so the figure reads in grayscale (2026-11-19)
      # ISC round 10 of 2026-12-19: thin edges in the pair's line style, so the two bands read apart in grayscale
      for edge in (lo, g.max_u):
        ax.plot(g.depth, edge, color=col, lw=0.6, ls=ln, alpha=0.9)
      ax.plot(g.depth, g.median_u, color=col, lw=1.0, ls=ln, marker=mk, ms=2.0, label=pair_name(pair))
      twin += [{'panel': f'{kind} r{rec}', 'series': pair, 'x': r.depth, 'y': r.median_u, 'y_low': r.min_u,
                'y_high': r.max_u} for r in g.itertuples()]
    ax.set_yscale('log')
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.relim()
    ax.autoscale_view()
    lo_, hi_ = ax.get_ylim()
    wide = hi_ / max(lo_, 1e-12) > 30      # over more than about a decade and a half, only the decades are labeled
    # ISC version of 2026-12-08 (reading of 2026-12-06, items S81, R13-35 and R16-18): below 1, the minor ticks at 0.2
    # and 0.5 are labeled too (the single representation of the last recycle had only the labels 1 and 2)
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _, wide=wide: '' if wide or not (f'{v:g}'[0] in '2346' if v >= 1 else f'{v:g}'.lstrip('0.')[:1] in '25')
        else f'{v:g}'))
    ax.set_title(f'{"Single" if kind == "single" else "Pair"} representation, '
                 f'{"first" if rec == 0 else "last"} pass', fontsize=SUPP_WIDE_FS if variant else FS, style='italic',
                 loc='left', pad=3)
    ax.set_xlim(-1, 49)
    ax.set_xticks([0, 12, 24, 36, 48])
  # ISC version of 2026-12-08 (items S81 and R14-34): italic u, as in the caption; the depths 0 and 48 in the caption
  # ISC round 10 of 2026-12-19: \mathit, because mathtext.default is 'regular' and $u$ alone prints upright
  for ax in axes[:, 0]:
    ax.set_ylabel('Difference (units of $\\mathit{u}$)')
  for ax in axes[1, :]:
    ax.set_xlabel('Pairformer depth')     # the caption says what depths 0 and 48 are (the long label was cut)
  h, lab = axes[0, 0].get_legend_handles_labels()
  fig.legend(h, lab, loc='upper center', ncol=2, handlelength=2.0, columnspacing=1.4, borderaxespad=0.2)
  for ax in axes[:, 0]:
    ylabel_top(fig, ax, 'Difference (units of $\\mathit{u}$)', grow=False, align=list(axes[:, 0]))
  save(fig, 'fig_fu13_l' + ('_wide' if variant else ''), ROLE_FU13, 'Follow-up 13, layer capture: median relative '
       'difference against Pairformer depth' + (', text at 8 pt for the supplement' if variant else ''))
  if variant:     # (not "wide": the function's own wide is the span of a log axis)
    return True
  write_csv(out, 'fig_fu13_l', pd.DataFrame(twin, columns=['panel', 'series', 'x', 'y', 'y_low', 'y_high']), ROLE_FU13,
            f'CSV twin of the supplementary layer-capture figure ({d.name}/l_summary.csv)')
  return True


def u_frac(x):
  """eps in units of u as the text prints it: 1/64, 1/8, 1, 2, 4, 8."""
  x = float(x)
  return f'1/{round(1 / x)}' if x < 1 else f'{x:g}'


def u2(x):
  return f'{float(x):.2g}' if float(x) < 1 else f'{float(x):.1f}'


FU13_CHECK_NAMES = {'1': 'Every process exits 0 or its failure is recorded', '2': 'One machine type per condition',
                    '4': 'Perturbation at size 0 against the main study\'s v6e', '5': 'Layer capture on a TPU against the '
                    'main study', '6': 'Capture files complete, same token subset', '7': 'v6e float32, second run '
                    'against the first'}
FU13_COND = {'GL': 'L4, layer capture', 'Gf': 'L4 float32', 'V5L': 'v5e, layer capture', 'V6L': 'v6e, layer capture',
             'V6f': 'v6e float32', 'P0': 'perturbation, size 0'}


def fu13_tables(out, main_dir, d, fig):
  """The supplement's tables of follow-up 13 (results as analysis/fu13.py wrote them, formatted)."""
  rel = fu13_rel(main_dir, d)
  # checks: one row per check, conditions grouped
  ck = read(main_dir, rel('checks.csv'))
  rows = []
  for num, g in ck.groupby(ck.check.astype(str).str.split(' ').str[0], sort=False):
    conds = list(g.condition)
    perts = [c for c in conds if re.fullmatch(r'P\d+', c)]
    named = [FU13_COND.get(c, pair_name(c)) for c in conds if c not in perts]
    if perts:
      named.append(f'perturbation, {len(perts)} sizes')
    vals = sorted(set(g.value))
    if num == '5':     # ISC round 10 of 2026-12-19: one value per TPU ("V5L r1 against V5 r1"), each named
      vals = [f'{ARM_NAME[c.split(" against ")[1].split()[0]]} {v}' for c, v in zip(g.condition, g.value)]
    if num == '6':     # ISC 2026-12-20: the capture files and the token subsets counted apart (checks_detail.csv)
      det = read(main_dir, rel('checks_detail.csv'), dtype=str)
      det = det[det.check == '6 capture']
      files, subsets = det[det.condition != 'all'], det[det.condition == 'all']
      if f'{len(det)}' != str(g.value.iloc[0]).split('/')[-1].split()[0]:
        raise SystemExit('follow-up 13: the rows of check 6 in checks_detail.csv do not match checks.csv')
      vals = [f'{files.detail.str.startswith("pass").sum()}/{len(files)} capture files complete and '
              f'{subsets.detail.str.startswith("pass").sum()}/{len(subsets)} targets with the same token subset']
    rows.append({'Check': FU13_CHECK_NAMES.get(num, str(g.check.iloc[0])), 'Conditions or value': '; '.join(named) if num in '12' else
                 '; '.join(vals), 'Result': 'pass' if (g.detail == 'pass').all() else 'FAIL'})
  # Style round of 2026-11-20: the completeness count left the note for the text (Checks and completeness, which
  # cites completeness.csv); the generator still reads it and stops if a planned cell is missing
  done = fu13_completeness(main_dir, d)
  if not any('perturbation, 7 sizes' in r['Conditions or value'] for r in rows):
    raise SystemExit('follow-up 13: the checks note names 7 perturbation sizes')
  if done.split(' of ')[0] != done.split(' of ')[1]:
    raise SystemExit(f'follow-up 13: {done} planned cells complete; the text says every planned cell is complete')
  write_table(out, 'TS_fu13_checks', pd.DataFrame(rows), 'Follow-up 13: checks before any result', ROLE_FU13,
              notes=['The condition "perturbation, 7 sizes" is the perturbation arm at each of its seven sizes.'], colspec='lll')
  # perturbation curve
  pcv = read(main_dir, rel('p_curve.csv'))
  rows = []
  for eps, g in pcv.groupby('eps_u'):
    s = g.set_index('statistic')
    rows.append({'Size (units of u)': u_frac(eps), 'Top-1 flip': rate_ci(s.loc['flip_top1']),
                 'Success flip': rate_ci(s.loc['flip_success']), 'Flips that matter': rate_ci(s.loc['flip_matters'])})
  # ISC round 10 of 2026-12-19: italic u in the LaTeX headers and notes, as in the text and the captions (the CSV
  # twins keep the plain u)
  italic_u = {'Size (units of u)': 'Size (units of $u$)', 'Size reaching it (u)': 'Size reaching it ($u$)'}
  write_table(out, 'TS_fu13_p', pd.DataFrame(rows), 'Follow-up 13, perturbation arm: flip rates against size', ROLE_FU13,
              tex_df=pd.DataFrame(rows).rename(columns=italic_u),
              notes=['Rows compare the perturbed v6e runs with the unperturbed runs. Rates are in % of 120 '
                     'predictions (60 targets, seeds 1 and 2), with 95% intervals over targets. The unit $u$ is '
                     '1/256.'], colspec='rlll')
  # eps*
  es = read(main_dir, rel('p_eps_star.csv'))
  rows = [{'Pair': pair_name(r.pair), 'Statistic': {'flip_top1': 'Top-1 flip', 'flip_success': 'Success flip'}[r.statistic],
           'Platform seeds': r.hw_seeds, 'Rate': pc(r.hw_rate), 'Size reaching it (u)': f'{u2(r.eps_star_u)} [{u2(r.ci_low_u)}, '
           f'{u2(r.ci_high_u)}]', 'Replicates at a bound': f'{int(r.censored_replicates)} of {fint(r.replicates)}'}
          for r in es.itertuples()]
  write_table(out, 'TS_fu13_eps', pd.DataFrame(rows), 'Follow-up 13, perturbation arm: the size that reaches each '
              'platform rate', ROLE_FU13, tex_df=pd.DataFrame(rows).rename(columns=italic_u), notes=[
                  # ISC round 10 of 2026-12-19: a replicate counts at the smallest size when its rate there already
                  # exceeds the pair's rate (status "below" in analysis/fu13.py, eps_star), and at the largest when no
                  # size reaches it ("above")
                  'Rates are in %. Sizes are interpolated in units of $u$, with 95% intervals. Replicates '
                  'at a bound exceeded the rate already at the smallest size or reached it at no measured size.'],
              colspec='lllrll')
  # layer capture: trunk output after each recycle
  ls_ = read_opt(main_dir, rel('l_summary.csv'))
  rows = []
  for rec in sorted(ls_.recycle.unique()) if len(ls_) else []:
    row = {'Pass': int(rec)}
    for kind in ('single', 'pair'):
      for pair in ('V5-V6', 'V6-G', 'V5-G', 'G-Gr2'):
        g = ls_[(ls_.pair == pair) & (ls_.kind == kind) & (ls_.recycle == rec)]
        row[f'{pair_name(pair)}, {kind}'] = sig3(g.loc[g.depth.idxmax(), 'median_u']) if len(g) else ''
    rows.append(row)
  if rows:
    write_table(out, 'TS_fu13_l', pd.DataFrame(rows), 'Follow-up 13, layer capture: difference at the trunk output after '
                'each pass', ROLE_FU13, notes=[
                    'Cells give medians over the 10 pilot targets, seed 1, of the relative L2 difference at the '
                    'trunk output, in units of $u$. Pass 0 is the first. "Recompile, L4" compares two separately compiled runs on the L4. v5e '
                    'vs L4 is secondary.'], colspec='r' * 9,
                # ISC round 31 of 2026-12-22 (reading notes, Table S93): the decimal points in line
                align={'v6e vs L4, single': [pad_decimals], 'v5e vs L4, single': [pad_decimals]})
  # float32 trunk: contrasts
  fc = read(main_dir, rel('f_contrasts.csv'))
  main = read(main_dir, f'{MAINV2}/contrasts/contrasts.csv')
  prec = read(main_dir, f'{AN}/prec5_20261107/contrasts.csv')
  prec = prec[(prec.seeds.astype(str) == '1 to 5') & (prec.targets.astype(str) == 'all 60')]
  spec = [('v6e float32 vs L4 float32', fc, 'HW(V6f,Gf)'), ('Recompile, L4 float32', fc, 'RC(Gf)'),
          ('Recompile, v6e float32 (10 targets, seed 1)', fc, 'RC(V6f)'), ('v6e vs v6e float32', fc, 'F(V6)'),
          ('L4 vs L4 float32', fc, 'F(G)'), ('v6e vs L4 (main study)', main, 'HW(V6,G)'),
          ('Recompile, L4 (main study)', main, 'RC(G)'),
          ('v6e highest vs L4 highest (Follow-up 12)', prec, 'HWh(V6,G)')]     # ISC 2026-12-08 (S75, R13-36): no "FU12"
  rows = []
  for lab, src, c in spec:
    s = src[src.contrast == c].set_index('statistic')
    lig = s.loc['m4_ligand_rmsd_median'] if 'm4_ligand_rmsd_median' in s.index else None
    bit = s.loc['bit_identical_fraction'] if 'bit_identical_fraction' in s.index else None
    rows.append({'Contrast': lab, 'Top-1 flip': rate_ci(s.loc['flip_top1']), 'Success flip': rate_ci(s.loc['flip_success']),
                 'Flips that matter': rate_ci(s.loc['flip_matters']),
                 'Ligand RMSD, median (Å)': '' if lig is None else f'{float(lig.estimate):.4f}',
                 'Bit-identical samples': '' if bit is None else pc(bit.estimate)})
  # ISC round 10 of 2026-12-19: the bit-identical column counts samples (f_contrasts.csv: n = 1500 for 300
  # predictions), so the note names its base apart from the flip rates; "float32-trunk arm" as in Methods
  write_table(out, 'TS_fu13_f', pd.DataFrame(rows), 'Follow-up 13, float32-trunk arm: flip rates per contrast',
              ROLE_FU13, notes=['Flip rates are in % of 300 predictions (60 targets, seeds 1 to 5), with 95% intervals '
                                'over targets, unless the row says otherwise. Bit-identical samples are in % of all '
                                'samples. The last three rows use the bfloat16 trunk.'], colspec='llllrr')
  # D_F, secondary comparisons, success
  fr = read(main_dir, rel('f_reading.csv'))
  fs = read(main_dir, rel('f_secondary.csv'))
  su = read(main_dir, rel('f_success.csv'))
  stat = {'flip_top1': 'Top-1 flip', 'flip_success': 'Success flip', 'flip_matters': 'Flips that matter'}
  rows = [{'Quantity': f'D_F, {stat[r.statistic].lower()} ({r.role})', 'Estimate': diff_ci(r),
           'Reading': r.reading} for r in fr.itertuples()]
  sec_lab = {'HW(V6f,Gf) minus HWh(V6,G)': 'v6e float32 vs L4 float32 minus v6e highest vs L4 highest',
             'RC(Gf) minus RC(G)': 'Recompile, L4 float32 minus recompile L4'}
  rows += [{'Quantity': f'{sec_lab[r.comparison]}, {stat[r.statistic].lower()}', 'Estimate': diff_ci(r),
            'Reading': 'descriptive'} for r in fs.itertuples()]
  rows += [{'Quantity': f'Per-seed success rate, {ARM_NAME[r.condition]}', 'Estimate':
            f'{pc(r.top1_success_rate)} [{pc(r.ci_low)}, {pc(r.ci_high)}]', 'Reading': 'descriptive'}
           for r in su.itertuples()]
  write_table(out, 'TS_fu13_df', pd.DataFrame(rows), 'Follow-up 13, float32-trunk arm: reading and secondary comparisons',
              ROLE_FU13, notes=['D_F is the float32-trunk difference between the v6e and the L4 beyond '
                                'recompilation on the L4, minus the bfloat16-trunk difference. Differences are in '
                                'points. Success rates are in % of 300 predictions.'], colspec='lll')
  # cost per bucket
  cost = read(main_dir, rel('f_cost.csv'))
  rows = []
  for r in cost.itertuples():
    rows.append({'Arm': ARM_NAME[r.new], 'Bucket': str(r.bucket), 'Processes': f'{int(r.n_new)}, {int(r.n_reference)}',
                 'Wall time (s)': f'{r.wall_median_new:.0f} vs {r.wall_median_reference:.0f}',
                 'Wall time ratio': f'{r.wall_ratio:.2f}', 'Compiled memory ratio': f'{r.compiled_memory_ratio:.2f}',
                 'Peak reservation ratio': '' if pd.isna(r.peak_reserved_ratio) else f'{r.peak_reserved_ratio:.2f}'})
  write_table(out, 'TS_fu13_cost', pd.DataFrame(rows), 'Follow-up 13, float32-trunk arm: time and memory against the '
              'bfloat16 trunk', ROLE_FU13, notes=[
                  'Each ratio divides the float32 median by the bfloat16 median on the same platform and token '
                  'bucket. Processes and median wall times give float32 first. Peak reservation is the TPU '
                  'allocator peak. ' + EMPTY_NOTE],   # ISC round 13 of 2026-12-19 (note 15 of Lorenzo)
              colspec='lrrrrrr')


def fu13_completeness(main_dir, d):
  c = read(main_dir, str((d / 'completeness.csv').relative_to(main_dir)))
  return f'{int((c.status == "complete").sum())} of {len(c)}'


def fu13_caption(info):
  """The caption of the main text's follow-up 13 figure, in sentences, from the values drawn. Without layer-capture
  data the sentence on the triangles is left out."""
  m = info['marks']
  bars = {(g, k): r for g, k, r in info['bars']}
  tri = ''
  if m:
    vals = [m[(p, k)] for p in ('V5-V6', 'V6-G') for k in ('single', 'pair')]
    tri = ('Triangles mark the median differences that the layer-capture arm measured between the platforms at the '
           f'trunk output, open for the single and filled for the pair representation, the latter on a subset of '
           f'tokens ({u2(min(vals))}~$u$ to {u2(max(vals))}~$u$). ')
  f32 = bars[('v6e vs L4', 'f32')]
  rc32 = bars[('Recompile, L4', 'f32')]
  rc_text = 'changed none' if float(rc32.estimate) == 0 else f'changed {pc(rc32.estimate)}\\%'
  return (
      'Follow-up~13 relates the flips to the size of the rounding error at the trunk output. (a) We added a random '
      'perturbation of relative size $\\epsilon$ to the trunk output on the v6e, on 60 targets with seeds 1 and 2. '
      'Circles give the top-1 flip rate against the unperturbed runs, and $u = 2^{-8}$ is the largest relative rounding '
      'error of bfloat16. The grey band spans the 95\\% intervals of the two primary pairs with seeds 1 and 2, and '
      'the dashed line gives recompilation on the L4 with seeds 1 to 5. ' + tri +
      '(b) Top-1 flip rates on 60 targets with seeds 1 to 5. The middle bar keeps the bfloat16 trunk at the highest '
      f'precision (Follow-up~12). With the trunk in float32, the v6e and the L4 differed in {pc(f32.estimate)}\\% of '
      f'predictions, and recompilation on the L4 {rc_text}. Error bars give 95\\% intervals over targets.')


def fu13_caption_l():
  # ISC round 10 of 2026-12-19: the caption opens with the follow-up, as those of Figs. S15 to S19 do, and says that
  # the lines and bands compare platforms (the pairs v5e vs v6e and v6e vs L4)
  return ('Follow-up 13, layer capture: lines give the median, and bands give the range of the relative difference '
          'between platforms over 10 pilot targets, in units of $u$. Depth 0 is the Pairformer input, and depth 48 is '
          'the trunk output.')


def fu13_assets(out, save, plt, main_dir):
  """Everything the paper takes from follow-up 13, or nothing (None) while its analysis output does not exist."""
  d = fu13_dir(main_dir)
  if d is None:
    NOTES.append('follow-up 13: no results/analysis/fu13_<DATE>/ yet; no figure, numbers or caption written')
    return None
  nums = fu13_numbers(main_dir, d)
  write_csv(out, 'fu13_numbers', nums, ROLE_FU13, f'Follow-up 13 numbers for the text, from {d.name}')
  info = fig_fu13(out, save, plt, main_dir, d)
  l_fig = fig_fu13_l(out, save, plt, main_dir, d)
  if l_fig:     # v2o of 2026-11-29: the supplement's variant, text at 8 pt (SUPP_WIDE)
    with plt.rc_context({k: SUPP_WIDE_FS for k in FS_KEYS}):
      fig_fu13_l(out, save, plt, main_dir, d, variant=True)
  # written as LaTeX directly (tex() would turn the exponent's minus sign into math inside math)
  # Options round of 2026-11-19 (Fig. 2 B): the legend names the band, the dashed line and the markers on the x
  # axis; Methods (III-D) gives the targets and seeds of each arm, Results (IV-C) the seeds of the dashed line and the
  # measured differences
  # ISC version of 2026-12-08 (reading of 2026-12-06, items I28, M51, and M55; verification of R16-05): the follow-ups
  # that the figure's new data come from (the band, the dashed line and the bfloat16 points come from the main study
  # and Follow-ups 3 and 9), the precision of the float32 trunk as in the legend, full sentences, and the float32
  # marker of recompilation on the L4 that the axis hides when its rate is 0
  rc32 = {(g, k): r for g, k, r in info['bars']}[('Recompile, L4', 'f32')]
  at0 = (f' The float32 marker of Recompile, L4 lies at 0 (0 of {int(rc32.n)} predictions).'
         if float(rc32.estimate) == 0 and float(rc32.ci_high) == 0 else '')
  # ISC round 4 of 2026-12-09: the figure is in the body (Fig. 3); description and status only (45 words). The
  # legend names the band, the dashed line, the markers, and the two trunks; Methods (III-D) gives the targets and seeds
  # of each arm; Results (IV-C) gives the float32 rate of recompilation on the L4 (0 of 300) and the seeds
  # ISC round 10 of 2026-12-19: the caption names the markers on the x axis of panel (a) (the measured differences of
  # the trunk output between platforms) and the square-root scale of panel (b); 41 words
  CAPTIONS['capFigFuThirteen'] = tie_pairs(
      'Follow-ups 13 and 14 lie outside the pre-registered study. Panel (a) plots the v6e top-1 flip rate, with 95\\% '
      'intervals, against a trunk-output perturbation in units of $u = 2^{-8}$. Axis markers give measured platform '
      'differences. Panel (b) uses a square-root scale.')   # ISC round 7 of 2026-12-12: Fig. 3 left the body (its pairs are in Table III)
  no_em_dash(CAPTIONS['capFigFuThirteen'], 'capFigFuThirteen')
  if l_fig:
    CAPTIONS['capFigFuThirteenL'] = fu13_caption_l()
  fu13_tables(out, main_dir, d, info)
  return {'dir': d.name, 'p_levels': info['p_levels'], 'l_drawn': info['l_drawn'], 'numbers': len(nums)}


# ---------------------------------------------------------------------------------------------------------------------
# Follow-up 14 (label f32, rows of 2026-11-12 and 2026-11-13): the float32 trunk on every accelerator and the
# deterministic flag on the A100 and the H100. The reference run is fu14_20261113b (the analysis row: identical to
# fu14_20261113 except the cost rows of the deterministic flag).

FU14 = f'{AN}/fu14_20261113b'
ROLE_FU14 = ('follow-up 14 (outside the pre-registered study; specified after the results were read; OSF addendum '
             'registered before its runs)')
FU13_DIR = f'{AN}/fu13_20261112'
FU1314_ROWS = []          # filled by fu1314_rows() before the follow-ups table is written
STAT3 = [('flip_top1', 'Top-1 flip'), ('flip_success', 'Success flip'), ('flip_matters', 'Flips that matter')]
F14_LABEL = {'F(V5)': 'v5e vs v5e float32', 'F(A)': 'A100 vs A100 float32', 'F(H)': 'H100 vs H100 float32',
             'RC(Gf)': 'Recompile, L4 float32', 'RC(V5f)': 'Recompile, v5e float32 (10 targets, seed 1)',
             'RC(Ad)': 'Recompile, A100 deterministic', 'RC(Hd)': 'Recompile, H100 deterministic',
             'DET(A)': 'Deterministic flag, A100', 'DET(H)': 'Deterministic flag, H100',   # ISC 2026-12-08, I27
             'RC(A) pilot': 'Recompile, A100 (same 10 targets)', 'RC(H) pilot': 'Recompile, H100 (same 10 targets)',
             'HWh(G,A)': 'L4 highest vs A100 highest (seeds 1 and 2)'}


def f14_pair(c):
  """'HW(V5f,V6f)' -> 'v5e float32 vs v6e float32'; comparisons with ' minus ' are labeled side by side."""
  if ' minus ' in c:
    a, b = c.split(' minus ')
    return f'{f14_pair(a)} minus {f14_pair(b)}'
  return clab(c)


def fu1314_rows(main_dir):
  """Rows 13 and 14 of the follow-ups table, from the analysis outputs of both follow-ups."""
  fr = read(main_dir, f'{FU13_DIR}/f_reading.csv').set_index('statistic')
  fc = read(main_dir, f'{FU13_DIR}/f_contrasts.csv')
  hw13 = pick(fc, contrast='HW(V6f,Gf)', statistic='flip_top1')
  ag = read(main_dir, f'{FU14}/agree.csv')
  dfx = read(main_dir, f'{FU14}/d_f.csv')
  dt = dfx[dfx.statistic == 'flip_top1'].set_index('pair')
  det = read(main_dir, f'{FU14}/det_identity.csv')
  # ISC round 20 of 2026-12-20: the agreement rule in row 14 (analysis/fu14.py THRESHOLD, an upper limit below 5%)
  if set(ag.threshold) != {0.05} or not float(ag.ci_high.max()) < 0.05:
    raise SystemExit(f'{FU14}/agree.csv: threshold or upper limits changed; Table S8 row 14 states an interval '
                     'below 5%')
  # ISC version of 2026-12-08 (reading of 2026-12-06, item I17; verification of R4 on f_reading.csv): with the float32
  # trunk neither the pair nor recompilation on the L4 had a success flip or a flip that matters, so D_F is the
  # bfloat16 excess with the opposite sign, and its interval includes 0: the two readings of "not reduced" are
  # inconclusive. The record's words stay (D14); the cell adds the reason.
  floor = [fr.loc[k] for k in ('flip_success', 'flip_matters')]
  if any(float(r.hw_f) != 0 or float(r.rc_f) != 0 or not float(r.ci_low) < 0 < float(r.ci_high)
         or r.reading != 'not reduced' for r in floor):
    raise SystemExit(f'{FU13_DIR}/f_reading.csv: the success and matters rows no longer have hw_f = rc_f = 0 with an '
                     'interval that includes 0; Table S8 row 13 calls their reading inconclusive')
  FU1314_ROWS[:] = [
      # ISC round 10 of 2026-12-19: the serial comma in the lists of rows 13, 14, and 16
      ('13', 'perturbation of the trunk output on the v6e; layer capture on the v5e, v6e, and L4; float32 trunk on the '
             'v6e and the L4', '60, 2; 10, 1; 60, 5',
       f'v6e float32 vs L4 float32: top-1 {rate_ci(hw13)}; D_F top-1 {diff_ci(fr.loc["flip_top1"])}',
       f'D_F top-1 {fr.loc["flip_top1", "reading"]}; success and flips that matter {fr.loc["flip_success", "reading"]}, '
       'inconclusive (D_F equals, with the opposite sign, the bfloat16 rate minus recompilation on the L4, and the '
       'interval of this difference includes 0); '
       'perturbation and layer capture descriptive'),
      ('14', 'float32 trunk on the v5e, A100, and H100; deterministic flag on the A100 and H100', '60, 5; 10, 5',
       f'float32, all 10 pairs: top-1 {pc(ag.flip_top1.min())} to {pc(ag.flip_top1.max())}, largest upper limit '
       f'{pc(ag.ci_high.max())}; D_F top-1 ' + '; '.join(f'{clab(k)} {diff_ci(dt.loc[k])}' for k in dt.index),
       f'agree on every accelerator ({int((ag.reading == "agree").sum())} of {len(ag)} pairs, each with a top-1 '
       f'interval that ends below 5%); D_F reduced for {int((dt.reading == "reduced").sum())} of the {len(dt)} primary '
       'pairs of this follow-up; with the flag, recompilation on the A100 '
       'and the H100 identical (' + ' and '.join(str(r.value).split(' ')[0] for r in det.itertuples()) + ' predictions)'),
  ]


def fu14_tables(out, main_dir):
  """The supplement's tables of follow-up 14, formatted from the analysis outputs."""
  ck = read(main_dir, f'{FU14}/checks.csv')
  names = {'1': 'Every process exits 0 or its failure is recorded', '2': 'One machine type per condition',
           '4': 'Settings reached every process', '5': 'v5e float32, second run against the first', '6': 'Memory'}
  rows = []
  for num, g in ck.groupby(ck.check.astype(str).str.split(' ').str[0], sort=False):
    vals = sorted(set(g.value))
    conds = ', '.join(ARM_NAME.get(c, c) for c in g.condition) if num in ('1', '2', '4') else '; '.join(vals)
    rows.append({'Check': names.get(num, str(g.check.iloc[0])), 'Conditions or value': conds,
                 'Result': 'pass' if (g.detail == 'pass').all() else 'FAIL'})
  comp = read(main_dir, f'{FU14}/completeness.csv')
  if (comp.status != 'complete').any():
    raise SystemExit('follow-up 14: a planned cell is incomplete; the text says all 36 are complete')
  write_table(out, 'TS_fu14_checks', pd.DataFrame(rows), 'Follow-up 14: checks before any result', ROLE_FU14,
              # ISC round 10 of 2026-12-19: the quantity of analysis/fu14.py, memory() (compiled peak plus arguments),
              # not the compiled memory of the cost table
              notes=['The memory check gives the largest compiled peak plus arguments of a process as a share of the '
                     'device limit.'],
              colspec='lp{8cm}l')
  ag = read(main_dir, f'{FU14}/agree.csv')
  rows = [{'Pair': clab(r.pair), 'Role': r.role, 'Top-1 flip': f'{pc(r.flip_top1)} [{pc(r.ci_low)}, {pc(r.ci_high)}]',
           'Reading': r.reading} for r in ag.itertuples()]
  write_table(out, 'TS_fu14_agree', pd.DataFrame(rows), 'Follow-up 14: agreement of the float32 trunk across platforms',
              ROLE_FU14, notes=[f'Rates are in % of 300 predictions (60 targets, seeds 1 to 5), with 95% intervals '
                                 'over targets. A pair agrees if its upper limit lies below 5.0%, as registered.'], colspec='llll')
  dfx = read(main_dir, f'{FU14}/d_f.csv')
  st = dict(STAT3)
  rows = [{'Pair': clab(r.pair), 'Statistic': st[r.statistic], 'D_F (points)': diff_ci(r),
           'Float32 recompilation': 'measured' if str(r.float32_recompilation).startswith('RC') else 'set to 0',
           'Reading': r.reading} for r in dfx.itertuples()]
  # ISC version of 2026-12-08 (reading of 2026-12-06, items SG8, S95 and R14-27): a caption apart from Table S96's
  write_table(out, 'TS_fu14_df', pd.DataFrame(rows), 'Follow-up 14: D_F of the four primary pairs',
              ROLE_FU14, notes=['D_F is the float32-trunk difference between two platforms beyond recompilation, '
                                'minus the bfloat16-trunk difference at the default precision, in points. "Set to '
                                '0" means that Follow-up 14 did not measure float32 recompilation on the first-named '
                                'platform over the 60 targets.'], colspec='lllll')
  sec = read(main_dir, f'{FU14}/secondary.csv')
  rows = []
  for comp_, g in sec.groupby('comparison', sort=False):
    s2 = g.set_index('statistic')
    rows.append({'Comparison': f14_pair(comp_), **{lab: diff_ci(s2.loc[k]) for k, lab in STAT3}})
  write_table(out, 'TS_fu14_sec', pd.DataFrame(rows), 'Follow-up 14: float32 against bfloat16 trunk, every pair',
              # ISC round 10 of 2026-12-19: the seeds of the highest pairs with the A100 (analysis/fu14.py: HWh(G,A)
              # and HWh(V6,A) on seeds 1 and 2)
              ROLE_FU14, notes=['This comparison is descriptive. Each row gives the float32 pair minus the bfloat16 '
                                'pair, at the default precision unless marked highest, in points with 95% '
                                'intervals over targets. Only the bfloat16 pairs marked highest with the A100 use seeds '
                                '1 and 2.'], colspec='llll')
  con = read(main_dir, f'{FU14}/contrasts.csv')
  rows = []
  for c, lab in F14_LABEL.items():
    s2 = con[con.contrast == c].set_index('statistic')
    if not len(s2):
      continue
    rows.append({'Contrast': lab, 'Predictions': int(s2.loc['flip_top1', 'n']),
                 **{l2: rate_ci(s2.loc[k]) for k, l2 in STAT3}})
  write_table(out, 'TS_fu14_f', pd.DataFrame(rows), 'Follow-up 14: float32 trunk, recompilation, and the deterministic '
              'flag', ROLE_FU14, notes=['Rates are in % with 95% intervals over targets. The deterministic-flag rows and '
                                        'the rows marked "same 10 targets" use the 10 pilot targets with seeds '
                                        '1 to 5.'], colspec='lrlll')
  su = read(main_dir, f'{FU14}/success.csv')
  rows = []
  for cond, g in su.groupby('condition', sort=False):
    s2 = g.set_index('targets')
    rows.append({'Arm': ARM_NAME[cond], **{t: f'{pc(r.top1_success_rate)} [{pc(r.ci_low)}, {pc(r.ci_high)}]'
                                           for t, r in s2.iterrows()}})
  write_table(out, 'TS_fu14_success', pd.DataFrame(rows), 'Follow-up 14: per-seed success rate per arm', ROLE_FU14,
              notes=['Cells give the per-seed success rate, in %, with 95% intervals over targets, on all 60 targets '
                     'and on the 39 post-cutoff targets.'], colspec='lll')
  cost = read(main_dir, f'{FU14}/cost.csv')
  rows = []
  for r in cost.itertuples():
    ref = ARM_NAME.get(str(r.reference).replace('_pilot', ''), r.reference)
    rows.append({'Arm': ARM_NAME[r.new], 'Against': ref + (' (pilot)' if 'pilot' in str(r.reference) else ''),
                 'Bucket': str(r.bucket), 'Processes': f'{int(r.n_new)}, {int(r.n_reference)}',
                 'Wall time (s)': f'{r.wall_median_new:.0f} vs {r.wall_median_reference:.0f}',
                 'Wall time ratio': f'{r.wall_ratio:.2f}', 'Compiled memory ratio': f'{r.compiled_memory_ratio:.2f}'})
  write_table(out, 'TS_fu14_cost', pd.DataFrame(rows), 'Follow-up 14: time and compiled memory against the reference '
              'arm', ROLE_FU14, notes=['Each ratio divides the arm\'s median by the median of the reference in '
                                       'Against, per token bucket. Processes and wall times give the arm first. '
                                       'Compiled memory counts the bytes that XLA '
                                       'reports for the compiled program, not the compiled peak plus arguments.'], colspec='llrrrrr')
  mem = read(main_dir, f'{FU14}/memory.csv')
  rows = [{'Arm': ARM_NAME[r.condition], 'Bucket': str(r.bucket), 'Processes': int(r.processes),
           'Largest compiled peak + arguments (GiB)': f'{r.max_compiled_gib:.2f}', 'Device limit (GiB)': f'{r.device_limit_gib:.2f}',
           'Share of limit (%)': pc(r.fraction_of_limit), 'Failed': int(r.failed)} for r in mem.itertuples()]
  write_table(out, 'TS_fu14_memory', pd.DataFrame(rows), 'Follow-up 14: compiled peak plus arguments per bucket', ROLE_FU14,
              notes=['Failed counts processes with a '
                     # ISC round 32 of 2026-12-22: the double count on every arm, the TPUs included
                     'nonzero exit code. The compiled peak already includes the arguments, so peak plus arguments '
                     'counts them twice.'], colspec='lrrrrrr')
  return {'agree': ag, 'df': dfx}


# Post hoc analyses of 2026-11-14 (section 10 rows, labels returned and rare): the quality of the returned structure
# across platforms, and BCa intervals as a sensitivity analysis of the registered readings with few events.

RETURNED = f'{AN}/returned_20261114'
RARE = f'{AN}/rare_20261114'
ROLE_RETURNED = ('post hoc analysis of frozen outputs (section 10, rows of 2026-11-14, label returned), outside the '
                 'pre-registered study; descriptive')
ROLE_RARE = ('post hoc sensitivity analysis (section 10, rows of 2026-11-14, label rare), outside the pre-registered '
             'study; the registered readings stand')
RARE_FAMILY = {'F1': 'Main study, primary pairs', 'F2': 'Follow-up 4, 60 targets', 'F3': 'Follow-up 11',
               'F4 follow-up 12, seeds 1 and 2': 'Main study, section 11 (registered, highest arms on seeds 1 and 2)',
               'F4 follow-up 12, seeds 1 to 5': 'Follow-up 12, seeds 1 to 5', 'F5': 'Follow-ups 13 and 14, D_F',
               'F6': 'Follow-up 14, agreement'}
READ_RULE = {'beyond': 'beyond', 'not beyond': 'not beyond', 'agree': 'agree', 'reduced': 'reduced',
             'not reduced': 'not reduced', 'agreement not shown': 'not shown'}


def ang(x, sign=False):
  """Angstrom, two decimals; -0.00 prints as 0.00."""
  v = f'{float(x):.2f}'
  if v in ('-0.00', '0.00'):
    return '0.00'
  return ('+' + v) if sign and not v.startswith('-') else v


def returned_label(source, contrast):
  if contrast == 'HW(G,C)':
    return 'L4 vs Xeon (60 targets)' if source == 'cpu60' else 'L4 vs Xeon (6 targets)'
  return clab(contrast)


# M4 and M5 of the main study (ISC round 8 of 2026-12-17): (measure of contrasts.csv, header of the table)
M4_M5 = [('m4_ligand_rmsd', 'M4 ligand RMSD (Å)'), ('m4_ca_rmsd_global', 'M4 C-alpha RMSD (Å)'),
         ('m5_ranking_score', 'M5 ranking-score difference'), ('m5_mean_plddt', 'M5 mean pLDDT difference'),
         ('m5_iptm', 'M5 ipTM difference')]
M4_M5_ROLE = {'default use': 'default Triton attention', 'warm-cache check': 'warm rerun',
              'warm-cache check, secondary arm': 'warm rerun, secondary arm', 'seed yardstick': 'seed contrast',
              'deterministic ops (2026-10-11)': 'deterministic flag (plan, §10, 2026-10-11)',
              'precision (section 11)': 'precision (plan, §11)', 'matched hardware (section 11)': 'highest-precision contrast (plan, §11)'}
# order of the roles, as in analysis/paper_assets.py (ROLE_ORDER); "secondary arm" rows follow the others of their role
M4_M5_ORDER = ['primary pair', 'recompilation', 'default use', 'deterministic ops', 'precision', 'matched hardware',
               'secondary pair', 'warm-cache check', 'seed yardstick']


def three_digits(r):
  """'0.0000883 [0.0000631, 0.000119]': three significant digits, no exponent, as the other supplement tables print it.
  ISC round 21 of 2026-12-21: the trailing zeros stay (3.90, not 3.9), as in sig3, and a zero prints as 0."""
  def one(v):
    if float(v) == 0:
      return '0'
    t = f'{float(v):#.3g}'
    if 'e' in t:
      mant, exp = t.split('e')
      whole, _, frac = mant.partition('.')
      if int(exp) >= 0 or len(whole) != 1:
        raise SystemExit(f'TS_m4_m5: {t}')
      t = '0.' + '0' * (-int(exp) - 1) + whole + frac
    return t.removesuffix('.')
  return f'{one(r.estimate)} [{one(r.ci_low)}, {one(r.ci_high)}]'


def table_m4_m5(out, con):
  """Supplementary table of the structural (M4) and confidence (M5) differences of every main-study contrast, median and
  90th percentile with 95% intervals. The relabeled T06_m4_m5 had no 90th percentile for M5, which the plan promises
  (section 5); the analysis had computed it (contrasts.csv). Same contrasts, roles, order, and digits as that table."""
  first = {c: i for i, c in enumerate(con.contrast.drop_duplicates())}

  def rank(c):
    role = con[con.contrast == c].role.iloc[0]
    k = [i for i, r in enumerate(M4_M5_ORDER) if role.startswith(r)]
    if len(k) != 1 or con[con.contrast == c].role.nunique() != 1:
      raise SystemExit(f'TS_m4_m5: role {role!r} of {c}')
    return k[0], 'secondary arm' in role, first[c]
  rows, trows = [], []
  for c in sorted(first, key=rank):
    g = con[con.contrast == c]
    role = g.role.iloc[0]
    lab = {'contrast': rare_label(c), 'role': M4_M5_ROLE.get(role, role), 'targets': int(g.n_targets.max())}
    med, p90 = ({m: three_digits(pick(g, statistic=f'{m}_{q}')) for m, _ in M4_M5} for q in ('median', 'p90'))
    rows.append({**lab, **{f'{h}, {w}': d[m] for m, h in M4_M5 for w, d in (('median', med), ('90th percentile', p90))}})
    trows.append({**lab, 'statistic': 'median | 90th pct.', **{h: f'{med[m]} | {p90[m]}' for m, h in M4_M5}})
  write_table(out, 'TS_m4_m5', pd.DataFrame(rows), 'Main study: structure and confidence differences (M4 and M5)',
              'primary and secondary (role column per row)', tex_df=pd.DataFrame(trows),
              notes=['M4 is the ligand RMSD after pocket superposition and the protein C-alpha RMSD. M5 is the absolute '
                     'difference in ranking score, in mean pLDDT, and in ipTM. Each cell gives the median on top and '
                     'the 90th percentile below, with 95% intervals.'])


def table_returned(out, main_dir):
  """Supplementary table: ligand RMSD from the experimental pose, top-1 of B minus top-1 of A (label returned)."""
  q = read(main_dir, f'{RETURNED}/quality.csv')
  r = q[q.metric == 'ligand_rmsd']
  rows = []
  for (source, contrast), g in r.groupby(['source', 'contrast'], sort=False):
    a = g[g.stratum == 'all'].iloc[0]
    f = g[g.stratum == 'flipped']
    row = {'Contrast': returned_label(source, contrast), 'Predictions': int(a.n_units),
           'Median, all': f'{ang(a["median"], True)} [{ang(a.median_ci_low)}, {ang(a.median_ci_high)}]',
           'Mean, all': f'{ang(a["mean"], True)} [{ang(a.mean_ci_low)}, {ang(a.mean_ci_high)}]'}
    if len(f) and int(f.iloc[0].n_units):
      f = f.iloc[0]
            # ISC round 20 of 2026-12-20: a changed stratum of one prediction gives its value without an interval, because
      # the bootstrap over its one target repeats that value (returned_20261114/quality.csv, n_units 1 in four rows)
      one = int(f.n_units) == 1
      row.update({'Changed': int(f.n_units),
                  'Median, changed': ang(f['median'], True)
                  + ('' if one else f' [{ang(f.median_ci_low)}, {ang(f.median_ci_high)}]'),
                  'Mean, changed': ang(f['mean'], True)
                  + ('' if one else f' [{ang(f.mean_ci_low)}, {ang(f.mean_ci_high)}]')})
    else:
      row.update({'Changed': 0 if len(f) else 'n/a', 'Median, changed': '--', 'Mean, changed': '--'})
    rows.append(row)
  allr = r[r.stratum == 'all']
  flp = r[(r.stratum == 'flipped') & (r.n_units > 0)]
  band = max(allr.median_ci_low.abs().max(), allr.median_ci_high.abs().max())
  bandf = max(flp.median_ci_low.abs().max(), flp.median_ci_high.abs().max())
  if band > 0.1 or bandf > 0.1:
    raise SystemExit('returned: a median interval leaves the 0.1 A band; the paper text says it does not')
  ip = q[(q.metric == 'iptm') & (q.n_units > 0)]
  pl = q[(q.metric == 'mean_plddt') & (q.stratum == 'all')]
  write_table(out, 'TS_returned', pd.DataFrame(rows), 'Ligand RMSD of the top-ranked sample across platforms (post hoc)',
              ROLE_RETURNED,
              # ISC round 10 of 2026-12-19: Changed counts only the predictions with a ligand RMSD (returned_20261114,
              # quality.csv: 53 and 60 against 54 and 62 top-1 flips)
              # ISC round 13 of 2026-12-19 (note 1 of Lorenzo): the n/a and -- cells print EMPTY_CELL; the Changed
              # sentence is shorter with the same scope. The empty-cell sentence is the general one, because the
              # Changed cell of the seed row does not apply (it is not a row without changed predictions), and a
              # median or mean of no changed predictions does not apply either
              # ISC round 21 of 2026-12-21: "where defined", because a row with one changed prediction has no interval in
              # its two Changed cells; the note has 43 words
              notes=['Medians and means give the ligand RMSD to the experimental pose of the second-named side minus '
                     'the first-named side, in Å, with 95% intervals where defined. Changed counts predictions with a ligand RMSD and '
                     'a different top-ranked sample. ' + empty_note()],
              colspec='lrllrll', tex_df=empty_cells(pd.DataFrame(rows)))


def rare_label(q):
  """clab, except that the Xeon side of HWh(G,C) has no highest-precision arm of its own (the Xeon computes in float32)."""
  if q.startswith('HWh(G,C)'):
    return clab(q.replace('HWh(G,C)', 'HW(G,C)')).replace('L4 vs Xeon', 'L4 highest vs Xeon', 1)
  return clab(q)


def table_rare(out, main_dir):
  """Supplementary table: registered percentile intervals against BCa intervals on the same replicates (label rare)."""
  d = read(main_dir, f'{RARE}/intervals.csv')
  if (d.reproduced != 'yes').any():
    raise SystemExit('rare: a row does not reproduce its registered interval')
  ruled = d[d.rule != 'none']
  rows, tex_rows, fam_prev = [], [], None
  for r in ruled.itertuples():
    fam = next(v for k, v in RARE_FAMILY.items() if r.family.startswith(k))
    if fam != fam_prev:
      tex_rows.append({'Quantity': '\\GROUP ' + fam})
      fam_prev = fam
    m = re.match(r'D_F (HW\(\w+,\w+\))', r.quantity)
    qty = f'D_F, {clab(m.group(1))}' if m else rare_label(r.quantity)
    ev = ' / '.join(str(int(getattr(r, f'events_{i}'))) for i in range(1, 5)
                    if hasattr(r, f'events_{i}') and getattr(r, f'events_{i}') == getattr(r, f'events_{i}'))
    row = {'Quantity': qty, 'Statistic': dict(STAT3)[r.statistic], 'Events': ev,
                 # ISC round 20 of 2026-12-20: the agreement rows (F6) give a rate, printed without a sign
                 'Registered': f'{(pc if r.family.startswith("F6") else spc)(r.estimate)} '
                               f'[{pc(r.registered_low)}, {pc(r.registered_high)}]',
                 'BCa': f'[{pc(r.bca_low)}, {pc(r.bca_high)}]',
                 'Reading': (f'{READ_RULE[r.registered_reading]} → {READ_RULE[r.bca_reading]}' if r.changed == 'yes'
                             else READ_RULE[r.registered_reading])}
    tex_rows.append(row)
    rows.append({'Family': fam, **row})
  changed = ruled[ruled.changed == 'yes']
  weaker = ruled[(ruled.changed == 'yes') & ruled.bca_reading.isin(['not beyond', 'not reduced', 'agreement not shown'])]
  # Style round of 2026-11-20: the counts left the note for the text (Rare-Event Intervals), which says that no reading
  # weakens; the generator stops if that is no longer true
  if len(weaker):
    raise SystemExit(f'rare: {len(weaker)} readings weaken under BCa; the text says none does')
  z = d[d.rule == 'none']
  cp60 = z[z.n_targets == 60].cp_upper_targets.max()
  cp10 = z[z.n_targets == 10].cp_upper_targets.max()
  write_table(out, 'TS_rare', pd.DataFrame(rows), 'Rare-event readings under BCa intervals (post hoc)', ROLE_RARE,
              # ISC round 20 of 2026-12-20: the agreement rows of Follow-up 14 are rates, not differences (41 words)
              notes=['Differences are in points. The agreement rows give rates in percent. Registered gives '
                     'the estimate with the registered 95% percentile '
                     'interval over targets. BCa gives the bias-corrected and accelerated interval. Events counts the '
                     'flips on each term of the quantity.'],
              colspec='llllll', tex_df=pd.DataFrame(tex_rows))


WINNERS = f'{AN}/winners_20261114'
WINNERS_EXT = f'{AN}/winners_ext_20261116'   # post hoc 16: the contrasts winners did not cover, and two references
ROLE_WINNERS = ('post hoc analysis of frozen outputs (section 10, rows of 2026-11-14, label winners), outside the '
                'pre-registered study; descriptive')
WINNERS_ORDER = ['HW(V5,V6)', 'HW(V6,G)', 'HW(H,A)', 'RC(G)', 'RC(H)', 'RC(A)']


def table_winners(out, main_dir):
  """Supplementary table: the two returned poses compared directly, per seed (changed predictions) and for AlphaFold 3's
  five-seed main output (label winners)."""
  s = read(main_dir, f'{WINNERS}/summary.csv')
  err = read(main_dir, f'{WINNERS}/errors.csv')
  glycans = sorted(err.target.unique())
  if glycans != ['7OZC', '7WDT', '7WJB'] or not err.pose_error.str.contains(r"missing in the prediction: \['O1'\]").all():
    raise SystemExit(f'winners: errors.csv holds more than the three glycan targets: {glycans}')
  rows = []
  for c in WINNERS_ORDER:
    sc = s[(s.contrast == c) & (s.level == 'seed') & (s.stratum == 'changed')].iloc[0]
    ta = s[(s.contrast == c) & (s.level == 'target') & (s.stratum == 'all')].iloc[0]
    rows.append({'Contrast': clab(c), 'Changed': int(sc.units_with_pose_rmsd),
                 'Median [95% interval]': f'{ang(sc.pose_rmsd_median)} [{ang(sc.pose_rmsd_median_ci_low)}, '
                                    f'{ang(sc.pose_rmsd_median_ci_high)}]',
                 '90th pct.': ang(sc.pose_rmsd_p90),
                 'Over 2 Å': f'{int(sc.distinct_n)} of {int(sc.distinct_of)}',
                 'Binding mode': f'{int(sc.binding_mode_change_n)}',
                 'Validity': f'{int(sc.validity_change_n)} ({pc(sc.validity_change_share)}%)',
                 'Main output over 2 Å': f'{int(ta.distinct_n)} of {int(ta.distinct_of)}',
                 'Main output max': f'{ang(ta.pose_rmsd_max)} ({ta.pose_rmsd_max_target})'})
  write_table(out, 'TS_winners', pd.DataFrame(rows), 'The two top-ranked poses compared directly (post hoc)', ROLE_WINNERS,
              # ISC round 10 of 2026-12-19: Changed is units_with_pose_rmsd of winners_20261114/summary.csv
              notes=['The ligand RMSD, in Å, compares the two top-ranked samples after superposing their pockets. '
                     'Changed counts the predictions whose top-ranked sample differs, among those with a pose RMSD. '
                     'The main output is AlphaFold 3\'s '
                     'top-ranked sample over five seeds.'],
              colspec='lrlrlrlll')     # ISC round 10 of 2026-12-19: counts right-aligned



# Post hoc analyses of 2026-11-16 (section 10 rows of that date): winners_ext, pb_flips, best25.

ROLE_PH16 = ('post hoc analysis of frozen outputs (section 10, rows of 2026-11-16, labels winners_ext, pb_flips and '
             'best25), outside the pre-registered study; descriptive')
PB_FLIPS = f'{AN}/pb_flips_20261116'
BEST25 = f'{AN}/best25_20261116'
WINNERS_EXT_ROWS = [('main', 'HW(G,C)', 'L4 vs Xeon, main study'), ('cpu60', 'HW(G,C)', 'L4 vs Xeon, Follow-up 4'),
                    ('main', 'DU', 'L4 Triton vs L4'), ('rcx', 'RC(GT)', 'Recompile, L4 Triton (FU15)')]   # ISC round 7


def table_winners_ext(out, main_dir):
  """Supplementary table: the two returned poses compared directly for L4 vs CPU (main study and follow-up 4), default
  attention on the L4, and recompilation of the L4 Triton as a further reference (label winners_ext)."""
  s = read(main_dir, f'{WINNERS_EXT}/summary.csv')
  rows = []
  for src, c, lab in WINNERS_EXT_ROWS:
    sc = s[(s.source == src) & (s.contrast == c) & (s.level == 'seed') & (s.stratum == 'changed')].iloc[0]
    ta = s[(s.source == src) & (s.contrast == c) & (s.level == 'target') & (s.stratum == 'all')].iloc[0]
    one = int(sc.units_with_pose_rmsd) == 1
    rows.append({'Contrast': lab, 'Targets': int(ta.units), 'Changed': int(sc.units_with_pose_rmsd),
                 'Median [95% interval]': ang(sc.pose_rmsd_median) if one else
                 f'{ang(sc.pose_rmsd_median)} [{ang(sc.pose_rmsd_median_ci_low)}, {ang(sc.pose_rmsd_median_ci_high)}]',
                 '90th pct.': 'n/a' if one else ang(sc.pose_rmsd_p90),
                 'Over 2 Å': f'{int(sc.distinct_n)} of {int(sc.distinct_of)}',
                 'Binding mode': f'{int(sc.binding_mode_change_n)}',
                 'Validity': f'{int(sc.validity_change_n)} of {int(sc.validity_change_of)}',
                 'Main output over 2 Å': f'{int(ta.distinct_n)} of {int(ta.distinct_of)}',
                 'Main output max': f'{ang(ta.pose_rmsd_max)} ({ta.pose_rmsd_max_target})'})
  df = pd.DataFrame(rows)
  if df.loc[0, 'Changed'] != 1:
    raise SystemExit('winners_ext: L4 vs Xeon in the main study no longer has one changed prediction')
  write_table(out, 'TS_winners_ext', df, 'The two top-ranked poses compared directly, further contrasts (post hoc)', ROLE_PH16,
              notes=['Measures are as in SECREFWINNERS. The rows of the L4 and the Xeon use seeds 1 and 2. Changed '
                     'counts the changed predictions with a pose RMSD. '
                     # ISC round 13 of 2026-12-19 (note 1 of Lorenzo): the n/a cell prints EMPTY_CELL
                     + empty_note('With one changed prediction, the 90th percentile is empty.',
                                  'With one changed prediction, the 90th percentile is n/a.')],
              colspec='lrrlrlrlll', tex_df=empty_cells(df))     # ISC round 10 of 2026-12-19: counts right-aligned


def table_pb_flips(out, main_dir):
  """Supplementary table: which success criterion fails in a success flip, and how far beyond its threshold (label
  pb_flips)."""
  s = read(main_dir, f'{PB_FLIPS}/summary.csv')
  fails = [c for c in s.columns if c.startswith('fails: ')]
  if sorted(fails) != ['fails: RMSD', 'fails: minimum_distance_to_protein']:
    raise SystemExit(f'pb_flips: failing criteria are now {fails}; the table and text name only two')
  a = s[s.stratum == 'all flips']
  if (a['criterion: RMSD and PoseBusters'] != 0).any() or (a['criterion: not scored'] != 0).any() or \
      (a['class: not classified'] != 0).any():
    raise SystemExit('pb_flips: a flip fails both criteria, is not scored or is not classified')
  if (a['criterion: PoseBusters'] != a['fails: minimum_distance_to_protein']).any():
    raise SystemExit('pb_flips: a PoseBusters flip fails a check other than the minimum distance to the protein')
  tc = s[s.stratum == 'top-1 changed'].set_index('contrast')
  rows = []
  for _, r in a.iterrows():
    c = r.contrast
    lab = {'group: platform': 'All platform pairs', 'group: recompilation': 'All recompilation'}.get(c) or clab(c)
    grp = c.startswith('group')
    near = int(r['class: near-threshold crossing'])
    exc = pc(r['median worst excess'])
    rows.append({'Contrast': lab, 'Flips': int(r.flips), 'Top-1 changed': int(tc.loc[c, 'flips']),
                 'RMSD': int(r['criterion: RMSD']), 'Minimum distance': int(r['criterion: PoseBusters']),
                 'Near threshold': f'{near} ({pc(r["share near-threshold crossing"])}% '
                                   f'[{pc(r["share near-threshold crossing ci_low"])}, '
                                   f'{pc(r["share near-threshold crossing ci_high"])}])' if grp else f'{near}',
                 'Pose change': int(r['class: pose change']), 'Other': int(r['class: other']),
                 'Median excess (%)': f'{exc} [{pc(r["median worst excess ci_low"])}, '
                                      f'{pc(r["median worst excess ci_high"])}]' if grp else exc})
  df = pd.DataFrame(rows)
  write_table(out, 'TS_pb_flips', df, 'Which success criterion changes in a success flip (post hoc)', ROLE_PH16,
              notes=['The table covers success flips of the main study and of Follow-ups 3 and 9 at seeds 1 to 5. '
                     'Excess is the failing value\'s distance beyond its threshold, in % of the threshold.'],
              colspec='lrrrrlrrl')     # ISC round 10 of 2026-12-19: counts right-aligned


def table_best25(out, main_dir):
  """Supplementary table: success of an oracle that finds a correct sample whenever one exists, beside AlphaFold 3's
  main output, per contrast (label best25)."""
  d = read(main_dir, f'{BEST25}/differences.csv')
  order = [('HW(V5,V6)', '1-2-3-4-5'), ('HW(V6,G)', '1-2-3-4-5'), ('HW(H,A)', '1-2-3-4-5'), ('HW(G,C)', '1-2'),
           ('RC(V5)', '1-2-3-4-5'), ('RC(V6)', '1-2-3-4-5'), ('RC(G)', '1-2-3-4-5'), ('RC(H)', '1-2-3-4-5'),
           ('RC(A)', '1-2-3-4-5'), ('RC(G) seeds 1-2', '1-2')]

  def two(r):
    return f'{pc(r.rate_a)}, {pc(r.rate_b)}'
  rows = []
  for c, seeds in order:
    g = d[(d.contrast == c) & (d.seeds == seeds)].set_index(['level', 'measure'])
    to, tm, so = (types.SimpleNamespace(rate_a=r.rate_a, rate_b=r.rate_b, estimate=r.difference,
                                        ci_low=r.difference_ci_low, ci_high=r.difference_ci_high)
                  for r in (g.loc[('target', 'oracle')], g.loc[('target', 'main')], g.loc[('seed', 'oracle')]))
    lab = clab(c.replace(' seeds 1-2', ''))
    rows.append({'Contrast': lab, 'Seeds': seeds.replace('1-2-3-4-5', '1--5').replace('1-2', '1, 2'),
                 'Oracle': two(to), 'Oracle difference': diff_ci(to),
                 'Main output': two(tm), 'Main difference': diff_ci(tm),
                 'Seed oracle': two(so), 'Seed oracle difference': diff_ci(so)})
  df = pd.DataFrame(rows)
  write_table(out, 'TS_best25', df, 'Success of the best of all samples, per platform (post hoc)', ROLE_PH16,
              notes=['Cells give both sides\' success rates, in %, and the difference, second minus first, in points, '
                     'with 95% intervals. Oracle and Seed oracle give the shares of targets and predictions '
                     'with a successful sample.'],
              colspec='llllllll')


# Post hoc analysis of 2026-11-21 (section 10 rows of that date, label gtat): the L4 against the A100, both with
# AlphaFold 3's default Triton attention (GT of the main study against AT of follow-up 3).

GTAT = f'{AN}/gtat_20261121'
ROLE_GTAT = ('post hoc analysis of frozen outputs (section 10, rows of 2026-11-21, label gtat), outside the '
             'pre-registered study; descriptive in standing, read with the registered HW minus RC rule')
GTAT_READ = {'beyond RC(GT)': 'beyond', 'not beyond RC(GT)': 'not beyond', 'no difference shown': 'no difference shown',
             'larger with Triton': 'larger with Triton', 'smaller with Triton': 'smaller with Triton'}


def table_gtat(out, main_dir):
  """Supplementary table: HW(GT,AT) beside RC(GT) (follow-up 15) and HW(G,A) (follow-up 3, XLA attention), its
  difference beyond RC(GT) and its difference from HW(G,A), on 60 and 57 targets (label gtat). The guards hold the
  readings the text states: on 60 targets the three statistics beyond RC(GT), and no difference shown against HW(G,A)."""
  rates = read(main_dir, f'{GTAT}/rates.csv')
  hwrc = read(main_dir, f'{GTAT}/hw_minus_rc.csv')
  vs = read(main_dir, f'{GTAT}/versus_hw_g_a.csv')
  reg = read(main_dir, f'{GTAT}/registered.csv')
  stats = [k for k, _ in STAT3]
  for c, src in (('HW(G,A)', 'a100 (registered)'), ('RC(GT)', 'rcx (registered)')):
    for st in stats:
      a = rates[(rates.targets == '60 targets') & (rates.contrast == c) & (rates.statistic == st)].iloc[0]
      b = reg[(reg.source == src) & (reg.row == c) & (reg.statistic == st)].iloc[0]
      if any(abs(float(a[k]) - float(b[k])) > 1e-9 for k in ('estimate', 'ci_low', 'ci_high')):
        raise SystemExit(f'{GTAT}: {c} {st} is not its registered row')
  r60 = hwrc[hwrc.targets == '60 targets'].set_index('statistic').reading
  v60 = vs[vs.targets == '60 targets'].set_index('statistic').reading
  if set(r60[stats]) != {'beyond RC(GT)'} or set(v60[stats]) != {'no difference shown'}:
    raise SystemExit(f'{GTAT}: readings changed ({dict(r60)}, {dict(v60)}); the text states beyond RC(GT) on all three '
                     'and no difference shown against HW(G,A)')
  rows, plain = [], []      # rows: the LaTeX table (group and indented rows); plain: the CSV, one row per line
  for tg in ('60 targets', '57 targets (no glycan)'):
    rows.append({'Contrast': f'\\GROUP {tg}'})
    for c, lab in (('HW(GT,AT)', 'L4 Triton vs A100 Triton'), ('RC(GT)', 'Recompile, L4 Triton (FU15)'),
                   ('HW(G,A)', 'L4 vs A100, xla attention (FU3)')):     # ISC round 10 of 2026-12-19: "xla", as the text
      g = rates[(rates.targets == tg) & (rates.contrast == c)].set_index('statistic')
      rows.append({'Contrast': lab, **{l: rate_ci(g.loc[k]) for k, l in STAT3}})
      plain.append({'Targets': tg, 'Contrast': lab, 'Line': 'rate (%)', **{l: rate_ci(g.loc[k]) for k, l in STAT3}})
      if c == 'HW(GT,AT)':
        ev = {l: f'{int(g.loc[k, "events"])} ({int(g.loc[k, "targets_with_event"])})' for k, l in STAT3}
        rows.append({'Contrast': '\\INDENT events (targets)', **ev})
        plain.append({'Targets': tg, 'Contrast': lab, 'Line': 'events (targets)', **ev})
    for df, lab in ((hwrc, 'L4 Triton vs A100 Triton minus recompile L4 Triton'),
                    (vs, 'L4 Triton vs A100 Triton minus L4 vs A100')):
      g = df[df.targets == tg].set_index('statistic')
      rd = {l: GTAT_READ[g.loc[k, 'reading']] for k, l in STAT3}
      rows.append({'Contrast': lab, **{l: diff_ci(g.loc[k]) for k, l in STAT3}})
      rows.append({'Contrast': '\\INDENT reading', **rd})
      plain.append({'Targets': tg, 'Contrast': lab, 'Line': 'difference (points)', **{l: diff_ci(g.loc[k]) for k, l in STAT3}})
      plain.append({'Targets': tg, 'Contrast': lab, 'Line': 'reading', **rd})
  tdf = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3])
  df = pd.DataFrame(plain)
  write_table(out, 'TS_gtat', df, 'The L4 and the A100, both with Triton attention (post hoc)', ROLE_GTAT,
              notes=['Rates are in % of predictions, and differences are in points, with 95% intervals. Events gives '
                     'the flips and, in parentheses, the targets with a flip. Beyond means the interval lies above 0 '
                     'points.'],
              colspec='llll', tex_df=tdf)



# Post hoc analyses of 2026-11-27 (section 10 rows of that date, labels mainout and ties11), asked by the external
# reviewers after every result was read: the main output at five seeds with the float32 trunk, and the tie rule on the
# 72 targets of follow-up 11.
MAINOUT = f'{AN}/mainout_20261127'
TIES11 = f'{AN}/ties11_20261127'
ROLE_MAINOUT = ('post hoc analysis of frozen outputs (section 10, row of 2026-11-27, label mainout), outside the '
                'pre-registered study, computed after the results of the main study and of Follow-ups 1 to 21 had been '
                'read; descriptive')     # ISC version of 2026-12-08 (reading of 2026-12-06, item I35): was "after every result was read"
ROLE_TIES11 = ('post hoc analysis of frozen outputs (section 10, row of 2026-11-27, label ties11), outside the '
               'pre-registered study, computed after the results of the main study and of Follow-ups 1 to 21 had been '
               'read; descriptive')
MAINOUT_NAMES = {'V5': 'v5e', 'V6': 'v6e', 'G': 'L4', 'A': 'A100', 'H': 'H100'}


def table_mainout(out, main_dir):
  """Supplementary table: per pair of accelerators, how often the main output at five seeds and its success differ, with
  the float32 trunk and with the bfloat16 trunk. The guards hold what the text states."""
  pairs = read(main_dir, f'{MAINOUT}/pairs.csv')
  arms = read(main_dir, f'{MAINOUT}/arms.csv')
  agree = read(main_dir, f'{MAINOUT}/agreement.csv').set_index('trunk')
  poses = read(main_dir, f'{MAINOUT}/poses.csv')
  chk = read(main_dir, f'{MAINOUT}/checks.csv')
  if not chk.detail.astype(str).str.match(r'(equals|winners)').all():
    raise SystemExit(f'{MAINOUT}: a check did not pass')
  f32, b16 = pairs[pairs.trunk == 'float32'], pairs[pairs.trunk == 'bfloat16']
  if int(f32.changed_n.max()) != 1 or int(f32.success_changed_n.max()) != 0 or \
      int(agree.loc['float32', 'all_five_same_n']) != 59:
    raise SystemExit(f'{MAINOUT}: float32 results changed; the text states at most 1 target, no success change, and 59')
  if (int(b16.changed_n.min()), int(b16.changed_n.max())) != (15, 27):
    raise SystemExit(f'{MAINOUT}: bfloat16 range changed; the text states 15 to 27 targets')

  def cell(r, k):
    return f'{int(r[k + "_n"])} ({pc(r[k + "_share"])} [{pc(r[k + "_ci_low"])}, {pc(r[k + "_ci_high"])}])'
  rows = []
  for p in f32.pair:
    a, b = p.split('-')
    rf = f32[f32.pair == p].iloc[0]
    rb = b16[b16.pair == p].iloc[0]
    rows.append({'Pair': f'{MAINOUT_NAMES[a]} vs {MAINOUT_NAMES[b]}', 'float32: output differs': cell(rf, 'changed'),
                 'float32: success differs': cell(rf, 'success_changed'), 'bfloat16: output differs': cell(rb, 'changed'),
                 'bfloat16: success differs': cell(rb, 'success_changed')})
  df = pd.DataFrame(rows)
  fa, ba = arms[arms.trunk == 'float32'], arms[arms.trunk == 'bfloat16']

  def span(x):
    lo, hi = int(x.min()), int(x.max())
    return f'{lo}' if lo == hi else f'{lo} to {hi}'
  pf = poses[(poses.source == 'float32') & (poses.stratum == 'changed') & (poses.units_with_pose_rmsd > 0)]
  pose = f'{float(pf.pose_rmsd_max.max()):.2f}'
  write_table(out, 'TS_mainout', df, 'The main output at five seeds with the float32 and the bfloat16 trunks (post hoc)',
              ROLE_MAINOUT,
              notes=['Cells count the targets whose main output or main-output success differs between the '
                     'accelerators, with the share in % and its 95% interval. The main output is the top-ranked '
                     'sample of seeds 1 to 5. Outputs are compared by seed and sample index.'],
              colspec='lllll')


def table_ties11(out, main_dir):
  """Supplementary table: the tie rule at t = 0.001 on the 72 targets of follow-up 11, per seed and across five seeds."""
  tt = read(main_dir, f'{TIES11}/tie_tolerance.csv')
  chk = read(main_dir, f'{TIES11}/checks.csv')
  if not chk.detail.astype(str).str.startswith('equals').all() or len(chk) != 3:
    raise SystemExit(f'{TIES11}: a check did not pass')
  names = {'HW(V5,V6)': 'v5e vs v6e', 'HW(V6,G)': 'v6e vs L4', 'RC(G)': 'Recompile, L4'}
  rows, plain = [], []
  for n, label in ((1, 'per seed'), (5, 'across seeds 1 to 5')):
    rows.append({'Pair': f'\\GROUP {label}'})
    for pair, name in names.items():
      g = tt[(tt.pair == pair) & (tt.n == n)]
      def c(t, m):
        r = g[(g.t == t) & (g.metric == m)].iloc[0]
        return rate_ci(r)
      r = {'Pair': name, 'Top-1 flip, t = 0': c(0.0, 'flip_top1'), 'Top-1 flip, t = 0.001': c(0.001, 'flip_top1'),
           'Tie on either side': c(0.001, 'tie_either'), 'Disjoint sets': c(0.001, 'conflict')}
      rows.append(r)
      plain.append({'Seeds': label, **r})
  t1 = tt[(tt.n == 1) & (tt.t == 0.001)]
  fl = t1[(t1.metric == 'flip_top1') & t1.pair.isin(['HW(V5,V6)', 'HW(V6,G)'])].estimate
  ti = t1[(t1.metric == 'tie_either') & t1.pair.isin(['HW(V5,V6)', 'HW(V6,G)'])].estimate
  if (pc(fl.min()), pc(fl.max()), pc(ti.min()), pc(ti.max())) != ('1.9', '2.5', '55.0', '59.4'):
    raise SystemExit(f'{TIES11}: values changed; the text states 1.9 to 2.5 and 55.0 to 59.4')
  tdf = pd.DataFrame(rows, columns=['Pair', 'Top-1 flip, t = 0', 'Top-1 flip, t = 0.001', 'Tie on either side',
                                    'Disjoint sets'])
  write_table(out, 'TS_ties11', pd.DataFrame(plain), 'The tie rule on the 72 targets of Follow-up 11 (post hoc)',
              ROLE_TIES11,
              notes=['Rates are in % of predictions per seed or of targets across seeds 1 to 5, over 72 targets. '
                     'Disjoint sets means that the two reported sets share no sample.'],   # ISC round 4: the rest is in the text
              colspec='lllll', tex_df=italic_symbols(tdf))

# Follow-up 3, the section 11 reading of its precision contrasts (section 10 row of 2026-11-26, label fu03_a6),
# computed from frozen outputs on 2026-11-26 after every result was read (analysis/fu03_a6.py at b76392b, run at
# 22:39Z; the folder name carries the DATE 20261127 of its reproduce.sh call).
FU03_A6 = f'{AN}/fu03_a6_20261127'
ROLE_FU03_A6 = ('follow-up 3 (outside the pre-registered study): the section 11 reading that its row of 2026-10-16 '
                'fixed, computed on 2026-11-26 after the results of the main study and of Follow-ups 1 to 21 had been '
                'read; post hoc rows labelled')     # ISC version of 2026-12-08 (item I35)
FU03_A6_ROWS = [('P1', 'v6e highest vs A100 highest minus recompile v6e (plan)'),
                ('Hb1', 'v6e highest vs A100 highest minus recompile A100 (post hoc)'),
                ('P2', 'A100 highest vs Xeon minus recompile A100 (plan)'),
                ('Ha2', 'A100 highest vs Xeon minus recompile A100 on seeds 1 and 2 (post hoc)'),
                ('Hd1', 'v6e vs A100 minus recompile v6e (post hoc)'),
                ('Hd3', 'A100 vs Xeon minus recompile A100 (post hoc)'),
                ('Hd4', 'A100 vs Xeon minus recompile A100 on seeds 1 and 2 (post hoc)'),
                ('Hc1', 'A100 vs A100 highest minus recompile A100 (post hoc)')]
FU03_A6_LABEL = {'P1': 'plan', 'P2': 'plan', 'Hb1': 'post hoc', 'Ha2': 'post hoc', 'Hd1': 'post hoc',
                 'Hd3': 'post hoc', 'Hd4': 'post hoc', 'Hc1': 'post hoc'}
FU03_A6_READ = {'attributed to the platform': 'platform', 'attributed to the default matmul precision': 'precision',
                'a difference beyond recompilation': 'beyond', 'no difference beyond recompilation shown': 'not beyond',
                'not distinguished from recompilation': 'not beyond'}
# The readings the supplement's Status text states (sec:s-fu03).
FU03_A6_TEXT = {('P1', 'flip_top1'): 'platform', ('P1', 'flip_success'): 'platform', ('P1', 'flip_matters'): 'precision',
                ('Hb1', 'flip_top1'): 'platform', ('Hb1', 'flip_success'): 'precision',
                ('Hb1', 'flip_matters'): 'precision', ('P2', 'flip_top1'): 'precision',
                ('P2', 'flip_success'): 'precision', ('P2', 'flip_matters'): 'precision',
                ('Ha2', 'flip_top1'): 'platform', ('Hd1', 'flip_matters'): 'not beyond',
                ('Hd3', 'flip_top1'): 'not beyond', ('Hd3', 'flip_success'): 'not beyond',
                ('Hd3', 'flip_matters'): 'not beyond', ('Hd4', 'flip_top1'): 'beyond', ('Hc1', 'flip_top1'): 'not beyond'}


def table_fu03_s11(out, main_dir):
  """Supplementary table: the highest-precision contrasts of follow-up 3 minus RC of their first platform (plan rows),
  and six post hoc comparisons, each with its reading. The guards hold the checks of the analysis, the labels of
  results.csv, and the readings the Status text states."""
  res = read(main_dir, f'{FU03_A6}/results.csv')
  chk = read(main_dir, f'{FU03_A6}/checks.csv')
  if not chk.value.astype(str).str.startswith('pass').all():
    raise SystemExit(f'{FU03_A6}: a check did not pass')
  lab = {r.id: r.label for r in res.itertuples() if r.id in FU03_A6_LABEL}
  if lab != FU03_A6_LABEL:
    raise SystemExit(f'{FU03_A6}: labels changed ({lab}); the table states {FU03_A6_LABEL}')
  got = {(r.id, r.statistic): FU03_A6_READ[r.reading] for r in res.itertuples() if (r.id, r.statistic) in FU03_A6_TEXT}
  if got != FU03_A6_TEXT:
    raise SystemExit(f'{FU03_A6}: readings changed ({got}); the text states {FU03_A6_TEXT}')
  rows, plain = [], []      # rows: the LaTeX table (indented reading rows); plain: the CSV, one row per line
  for rid, name in FU03_A6_ROWS:
    g = res[res.id == rid].set_index('statistic')
    vals = {l: diff_ci(g.loc[k]) for k, l in STAT3}
    rd = {l: FU03_A6_READ[g.loc[k, 'reading']] for k, l in STAT3}
    rows += [{'Comparison': name, **vals}, {'Comparison': '\\INDENT reading', **rd}]
    plain += [{'Row': rid, 'Comparison': name, 'Line': 'difference (points)', **vals},
              {'Row': rid, 'Comparison': name, 'Line': 'reading', **rd}]
  tdf = pd.DataFrame(rows, columns=['Comparison'] + [l for _, l in STAT3])
  write_table(out, 'TS_fu03_s11', pd.DataFrame(plain),
              'Follow-up 3: the section 11 reading and related comparisons (plan section 11)', ROLE_FU03_A6,
              colspec='llll', tex_df=tdf)


# Follow-up 15 (label rcx, rows of 2026-11-14 and 2026-11-15): recompilation of the float32 trunk on the A100 and the
# H100 (part A4) and of the L4 Triton arm (part A3).

RCX = f'{AN}/rcx_20261115'
# Follow-up 19 (section 10, rows of 2026-11-24, label rcf): RC(Af) and RC(Hf) on the 60 targets (r1 of follow-up 14
# against r2 of follow-ups 15 and 19); its rule e fills Table IV with them (round of 2026-11-25).
RCF = f'{AN}/rcf_20261125'
ROLE_FU15 = ('follow-up 15 (outside the pre-registered study; specified after the results were read; OSF addendum '
             'registered before its runs)')


def fu15_tables(out, main_dir):
  """The supplement's tables of follow-up 15 and row 15 of the follow-ups table."""
  con = read(main_dir, f'{RCX}/contrasts.csv')
  ident = read(main_dir, f'{RCX}/identity.csv')
  gvg = read(main_dir, f'{RCX}/rc_gt_vs_g.csv').set_index('statistic')
  dfs = read(main_dir, f'{RCX}/d_f_sensitivity.csv')
  rows = []
  for c in ('RC(Af)', 'RC(Hf)', 'RC(GT)'):
    g = con[con.contrast == c].set_index('statistic')
    b = g.loc['bit_identical_fraction']
    idn = ident[ident.condition.str.startswith(c[3:-1] + ' r2')].value.iloc[0]
    rows.append({'Contrast': clab(c), 'Predictions': int(g.loc['flip_top1', 'n']),
                 **{lab: rate_ci(g.loc[k]) for k, lab in STAT3},
                 # ISC version of 2026-12-08 (reading of 2026-12-06, items S85 and R14-25): one format, four decimals,
                 # as contrasts.csv gives the median and as Table S87 prints it (sig3 printed 0.000200, 0 and 0.00390)
                 'Ligand RMSD, median (Å)': f'{float(g.loc["m4_ligand_rmsd_median", "estimate"]):.4f}',
                 'Bit-identical samples': f'{round(float(b.estimate) * int(b.n))} of {int(b.n)}',
                 # ISC round 10 of 2026-12-19: "compared files", as in Follow-ups 22 to 28 (the files of the light fetch)
                 # ISC round 20 of 2026-12-20: the column counts predictions (target, seed), not files
                 'Predictions with identical compared files': idn.split(',')[0].replace('/', ' of ').replace(' identical', '')})
  write_table(out, 'TS_fu15_rc', pd.DataFrame(rows), 'Follow-up 15: recompilation of the float32 trunk and of the L4 Triton',
              ROLE_FU15, notes=['Rates are in % with 95% intervals over targets. The A100 and H100 float32 rows use the 10 '
                                'pilot targets with seeds 1 to 5. The L4 Triton row uses the 60 targets with seeds 1 to 5.'],
              colspec='lrllllll')
  rows = []
  for r in dfs.itertuples():
    rows.append({'Version': r.version, 'Statistic': dict(STAT3)[r.statistic], 'Targets': int(r.n_targets),
                 'D_F (points)': diff_ci(r), 'Reading': r.reading})
  write_table(out, 'TS_fu15_df', pd.DataFrame(rows), 'Follow-up 15: D_F of the H100 and the A100 with recompilation measured',
              ROLE_FU15, notes=['In this sensitivity analysis, D_F compares H100 float32 vs A100 float32 with H100 vs A100, '
                                'in points. Row labels give the targets and the float32 recompilation on the H100, '
                                'which Follow-up 14 set to 0%.'], colspec='p{7.8cm}llll')   # 7.8 cm: no lone word at 8 pt (ISC round 10 of 2026-12-19; 7 cm from the style round of 2026-11-20)
  af, hf, gt = (con[(con.contrast == c) & (con.statistic == 'flip_top1')].iloc[0] for c in ('RC(Af)', 'RC(Hf)', 'RC(GT)'))
  reg = dfs[(dfs.statistic == 'flip_top1') & dfs.version.str.startswith('(i)')].iloc[0]
  # ISC round 20 of 2026-12-20: row 15 states the 10 pilot targets of RC(Af) and RC(Hf) (row of 2026-11-14, part A4)
  if {(float(r.estimate), int(r.n_targets)) for r in (af, hf)} != {(0.0, 10)}:
    raise SystemExit(f'{RCX}/contrasts.csv: RC(Af) or RC(Hf) changed; Table S8 row 15 states no change on 10 targets')
  FU15_ROW[:] = [('15', 'recompilation of the float32 trunk on the A100 and H100; recompilation of the L4 Triton',
                  '10, 5; 60, 5',
                  f'recompile A100 float32 {rate_ci(af)}, H100 float32 {rate_ci(hf)}; recompile L4 Triton {rate_ci(gt)}, '
                  f'minus recompile L4 {diff_ci(gvg.loc["flip_top1"])}',
                  f'on the {int(af.n_targets)} pilot targets, float32 recompilation changed no top-ranked sample on '
                  f'the A100 or the H100; L4 Triton against L4 descriptive, interval '
                  f'includes 0; '
                  f'D_F of H100 vs A100 with recompilation measured {diff_ci(reg)}, {reg.reading}')]


FU15_ROW = []


HLO = f'{AN}/hlo_20261116b'
ROLE_FU16 = ('follow-up 16 (outside the pre-registered study; specified after the results were read; OSF addendum '
             'registered before its runs; descriptive)')
FU16_STAGES = (('embedding', 'Input embedding'), ('template', 'Templates'), ('msa', 'MSA module'))
FU16_OPS = (('convert', 'Conversions'), ('multiply', 'Multiply'), ('select', 'Select'), ('xor', 'Integer xor'),
            ('constant', 'Constants'))


def fu16_tables(out, main_dir):
  """The supplement's table of follow-up 16 (hlo_20261116b, the rerun with the corrected stage attribution; section 10
  rows of 2026-11-16) and row 16 of the follow-ups table. Cells are v5e/v6e counts in the optimised HLO of bucket 256.
  The guards hold the claims of the supplement's text: outputs identical with the registered processes (check 2),
  identical unoptimised programs (e5), identical r1 and r2 on each chip (e4), the same number and precision of matrix
  products and the same reductions before the Pairformer in every bucket, and the answer of e3."""
  ck = read(main_dir, f'{HLO}/checks.csv')
  if len(ck) != 16 or set(ck.check2_detail) != {'identical'} or set(ck.check1) != {'pass'}:
    raise SystemExit(f'{HLO}/checks.csv: not 16 processes identical with their registered outputs')
  un = read(main_dir, f'{HLO}/unoptimised.csv')
  det = read(main_dir, f'{HLO}/determinism.csv')
  qu = read(main_dir, f'{HLO}/question.csv').set_index('bucket').differences_before_pairformer
  if set(un.unoptimised) != {'identical'} or len(un) != 4 or set(det.r1_r2) != {'identical'} or len(det) != 8:
    raise SystemExit(f'{HLO}: unoptimised programs or r1 and r2 not identical')
  if set(qu) != {'yes'}:
    raise SystemExit(f'{HLO}/question.csv: e3 is not yes everywhere ({dict(qu)})')
  dots = read(main_dir, f'{HLO}/dots.csv')
  ops = read(main_dir, f'{HLO}/opcodes.csv')
  red = read(main_dir, f'{HLO}/reductions.csv')
  red_cols = ['opcode', 'operand_types', 'result_type', 'reducer', 'dimensions', 'count']

  def chip(df, b, c, st):
    return df[(df.bucket == b) & (df.chip == c) & (df.stage == st)]
  changed = {}
  for b in (256, 512, 768, 1024):
    for st, _ in FU16_STAGES:
      d5, d6 = chip(dots, b, 'v5e', st), chip(dots, b, 'v6e', st)
      if d5['count'].sum() != d6['count'].sum():
        raise SystemExit(f'{HLO}/dots.csv: bucket {b}, {st}: different numbers of matrix products')
      prec = [d.fillna('').groupby(['precision', 'algorithm'])['count'].sum().to_dict() for d in (d5, d6)]
      if prec[0] != prec[1]:
        raise SystemExit(f'{HLO}/dots.csv: bucket {b}, {st}: different precision attributes')
      r5, r6 = (chip(red, b, c, st).fillna('')[red_cols].sort_values(red_cols).values.tolist() for c in ('v5e', 'v6e'))
      if r5 != r6:
        raise SystemExit(f'{HLO}/reductions.csv: bucket {b}, {st}: reductions differ')
      cls = [d.fillna('').groupby(['operand_types', 'result_type', 'precision', 'algorithm'])['count'].sum() for d in (d5, d6)]
      diff = cls[0].sub(cls[1], fill_value=0).abs().sum()
      changed[b, st] = int(diff) // 2
  if [changed[b, 'embedding'] for b in (256, 512, 768, 1024)] != [5, 3, 5, 3] or \
     any(changed[b, st] for b in (256, 512, 768, 1024) for st in ('template', 'msa')):
    raise SystemExit(f'{HLO}/dots.csv: products with other input types changed {changed}')
  rows = []
  for st, lab in FU16_STAGES:
    d5, d6 = chip(dots, 256, 'v5e', st), chip(dots, 256, 'v6e', st)
    o = {c: chip(ops, 256, c, st).set_index('opcode')['count'] for c in ('v5e', 'v6e')}
    r = {'Stage': lab, 'Matrix products': f'{int(d5["count"].sum())}/{int(d6["count"].sum())}',
         'With other input types': str(changed[256, st])}
    for k, name in FU16_OPS:
      r[name] = f'{int(o["v5e"].get(k, 0))}/{int(o["v6e"].get(k, 0))}'
    rows.append(r)
  # The 2 products that differ only in operand order: section 10 rerun row of 2026-11-16, item c (reading the HLO).
  # ISC round 10 of 2026-12-19: lowercase headers in the LaTeX table, as in the other tables of the main paper (the
  # CSV twin keeps its column names)
  fu16 = pd.DataFrame(rows)
  write_table(out, 'TS_fu16', fu16, 'Compiled Programs of the v5e and the v6e Before the Pairformer '
              '(Follow-Up 16, 256 Tokens)', ROLE_FU16,   # ISC round 4 of 2026-12-09: a short title in title case
              tex_df=fu16.rename(columns=lambda c: c[0].lower() + c[1:]),
              notes=['Counts come from target 7U3J with seed 1. Paired counts give the v5e count, then the v6e '
                     # ISC round 21 of 2026-12-21: the header names input types, and the result type of each of
                     # these products is the same on both chips (dots.csv; section 10 rerun row of 2026-11-16, item c)
                     'count. "With other input types" counts products whose operand types differ. The '
                     'comparison is descriptive.'],
              colspec='lrrrrrrr')
  # Style round of 2026-11-19: the main paper's appendix prints the table with a short note; the supplement keeps the
  # full note (the convolutions and the status of the follow-up, which the main text gives)
  write_note(out, 'TS_fu16_app',
             # options round of 2026-11-19 (Table VI B): the operand order and the 512 and 1024 buckets are in the
             # supplement's full note
             # reading notes of 2026-11-20 (53 words): the 256 tokens are in the title
             # ISC round 4 of 2026-12-09: 39 words; the pointer to the full note is in the appendix's opening
             # layout E (same round): 40 words, a legend only; the correction of the stage rule stays in the
             # supplement's full note (TS_fu16_note)
             # ISC round 10 of 2026-12-19: the slash in fewer words, and MSA spelled out (the only use in the main
             # paper is the stage label of this table); 41 words
             ['Counts cover the program that XLA compiled for each chip (target 7U3J, seed 1). Slashes separate the '
              'v5e and v6e counts. "With other input types" counts products whose operand types differ '
              'between chips. MSA is the multiple sequence alignment.'],
             ROLE_FU16, 'short note below TS_fu16 in the main paper\'s appendix')
  # ISC round 10 of 2026-12-19: HLO named where it first appears in the supplement, and the serial comma
  FU16_ROW[:] = [('16', "dumps of XLA's intermediate representation (HLO) of the model on the v5e and the v6e; the computation "
                  'is unchanged',
                  '4, 1',
                  'descriptive, bucket 256: before the Pairformer, the same matrix products, precision, and reductions; '
                  f'conversions, the input types of {changed[256, "embedding"]} embedding products, and some float32 '
                  'and integer operations differ',
                  'the differences appear before the Pairformer in all four buckets')]


FU16_ROW = []


# ---------------------------------------------------------------------------------------------------------------------
# Follow-ups 17 to 21 (section 10, rows of 2026-11-24 with OSF addenda; analyses of 2026-11-24 and 2026-11-25; round of
# 2026-11-25). One supplementary table per follow-up and one row each in the follow-ups table. The readings are copied
# from each analysis's own outputs and checked against the readings the text states.
TRI = f'{AN}/tri_20261124'
AUT = f'{AN}/aut_20261125'
ROLE_FU1721 = ('follow-ups 17 to 21 (outside the pre-registered study; specified after the results were read; OSF addenda '
               'registered before their runs)')
FU17_21_ROWS = {}


def _one(df, **kw):
  m = df
  for k, v in kw.items():
    m = m[m[k] == v]
  if len(m) != 1:
    raise SystemExit(f'follow-ups 17 to 21: {kw}: {len(m)} rows')
  return m.iloc[0]


DTP = f'{AN}/dtp_20261125'


def fu17_tables(out, main_dir):
  """Follow-up 17 (label dtp): the four cells of the pair (V6,G), D_T, the decomposition, RC(Gfd) (rules e1 to e4) and
  part B (rule e5)."""
  cells = read(main_dir, f'{DTP}/cells.csv')
  dt = read(main_dir, f'{DTP}/d_t.csv')
  dec = read(main_dir, f'{DTP}/decomposition.csv')
  rc = read(main_dir, f'{DTP}/recompilation.csv')
  ag = read(main_dir, f'{DTP}/agree.csv')
  pb = read(main_dir, f'{DTP}/part_b.csv')
  att = read(main_dir, f'{DTP}/attribution.csv')
  if len(att) != 1 or att.iloc[0].attribution != 'both are needed':
    raise SystemExit(f'{DTP}: attribution {list(att.attribution)}; the text states "both are needed"')
  if set(ag.reading) != {'agreement not shown'}:
    raise SystemExit(f'{DTP}: part B readings {set(ag.reading)}; the text states that no pair agrees')
  rows = [{'Contrast': '\\GROUP v6e vs L4, four cells (rates, %)'}]
  for c, lab in (('c_bd', 'bfloat16, default precision (main study)'), ('c_bh', 'bfloat16, highest (Follow-up 12)'),
                 ('c_fd', 'float32, default precision (new)'), ('c_fh', 'float32, highest (Follow-up 13)')):
    rows.append({'Contrast': lab, **{l: rate_ci(_one(cells, cell=c, statistic=k)) for k, l in STAT3}})
    if c == 'c_fd':   # v2c of 2026-11-26 (B26): the reading of rule e2 belongs to the float32 default cell
      rows.append({'Contrast': '\\INDENT reading (top-1)', 'Top-1 flip': _one(ag, pair='HW(V6fd,Gfd)').reading})
  rows.append({'Contrast': '\\GROUP Differences (points)'})
  g = {k: _one(dt, pair='HW(V6fd,Gfd)', statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'D_T: float32 at the default precision against bfloat16, each minus recompile L4',
               **{l: diff_ci(g[k]) for k, l in STAT3}})
  rows.append({'Contrast': '\\INDENT reading', **{l: g[k].reading for k, l in STAT3}})
  for t, lab in (('T_d', 'data type at the default precision'), ('P_f', 'precision in float32'),
                 ('I', 'interaction')):
    rows.append({'Contrast': lab, **{l: diff_ci(_one(dec, term=t, statistic=k)) for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP Recompilation on the L4 (rates, %)'})
  for c, lab in (('RC(Gfd)', 'Recompile, L4 float32 at the default precision'), ('RC(G)', 'Recompile, L4 (main study)')):
    rows.append({'Contrast': lab, **{l: rate_ci(_one(rc, comparison=c, statistic=k)) for k, l in STAT3}})
  tdf = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3]).fillna('')
  write_table(out, 'TS_fu17_cells', tdf[~tdf.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 17: the data type of the trunk and the matrix-product precision, v6e vs L4', ROLE_FU1721,
              notes=['Rates (%) and differences (points) have 95% intervals over 60 targets with seeds 1 to 5. The '
                     'three decomposition terms are descriptive. ' + EMPTY_NOTE],   # ISC round 13 (note 15)
              colspec='llll', tex_df=tdf)
  rows = []
  names = {'V6fd': 'v6e', 'Gfd': 'L4', 'Afd': 'A100', 'Hfd': 'H100'}
  for r in ag.itertuples():
    a, b = re.fullmatch(r'HW\((\w+),(\w+)\)', r.pair).groups()
    rows.append({'Pair, float32 at the default precision': f'{names[a]} vs {names[b]}',
                 'Top-1 flip': f'{pc(r.flip_top1)} [{pc(r.ci_low)}, {pc(r.ci_high)}]', 'Reading': r.reading})
  # ISC round 10 of 2026-12-19: the H100 and A100 row with recompilation set to 0 is the registered one, and its reading
  # stands as registered (rule e3 of follow-up 30: no reading of follow-up 17 is rewritten); fu30_dt checks it against
  # part_b.csv
  for comp, lab in (('D_T of HW(Hfd,Afd)', 'D_T, H100 vs A100, recompile H100 set to 0 (registered)'),
                    ('D_T of HW(Gfd,Afd)', 'D_T, L4 vs A100')):
    r = _one(pb, comparison=comp, statistic='flip_top1')
    rows.append({'Pair, float32 at the default precision': lab, 'Top-1 flip': diff_ci(r),
                 'Reading': f'{r.reading} (registered, stands)' if comp == 'D_T of HW(Hfd,Afd)' else r.reading})
    if comp == 'D_T of HW(Hfd,Afd)':   # ISC round 9 of 2026-12-19: follow-up 30 measured RC(Hfd) on new VMs; the
      m = fu30_dt(main_dir)['flip_top1'][0]   # registered row and its reading stay, the recomputed value goes beside it
      rows.append({'Pair, float32 at the default precision': 'D_T, H100 vs A100, recompile H100 measured (Follow-up 30)',
                   'Top-1 flip': diff_ci(m), 'Reading': f'{m.reading_recomputed} (descriptive)'})
  write_table(out, 'TS_fu17_pairs', pd.DataFrame(rows), 'Follow-up 17: the four accelerators with the float32 trunk at '
              'the default precision', ROLE_FU1721,
              notes=['Rows give the top-1 flip in % of predictions or, for D_T, in points, with 95% intervals over '
                     '60 targets with seeds 1 to 5. Follow-up 30 measured recompilation of the H100 on new VMs.'],     # ISC version of 2026-12-08 (item SG5): no semicolon
              colspec='lll')     # ISC round 9 of 2026-12-19: "The H100 and A100 D_T is an upper bound" left the note
  c = _one(cells, cell='c_fd', statistic='flip_top1')
  FU17_21_ROWS['17'] = ('17', 'float32 trunk at the default matrix-product precision',    # ISC 2026-12-08, item S22
                        '60, 5', f'v6e vs L4 {rate_ci(c)}; D_T {diff_ci(g["flip_top1"])}',
                        'agreement not shown; not reduced; both are needed (only the two changes together reduce '
                        'it); no pair of the four accelerators agrees')


def fu18_table(out, main_dir):
  """Follow-up 18 (label tri): the H100 and the A100 with Triton attention, recompilation of both, E_T (rule e1)."""
  con = read(main_dir, f'{TRI}/contrasts.csv')
  et = read(main_dir, f'{TRI}/e_t.csv')
  dp = read(main_dir, f'{TRI}/default_pairs.csv')
  cost = read(main_dir, f'{TRI}/cost.csv')
  e1 = _one(et, comparison='E_T = HW(HT,AT) minus RC(HT)', statistic='flip_top1')
  if e1.reading != 'beyond recompilation':
    raise SystemExit(f'{TRI}: E_T reads {e1.reading}; the text states beyond recompilation')
  rows = [{'Contrast': '\\GROUP Rates (%)'}]
  for c, lab in (('HW(HT,AT)', 'H100 Triton vs A100 Triton'), ('RC(HT)', 'Recompile, H100 Triton'),
                 ('RC(AT)', 'Recompile, A100 Triton'), ('HW(GT,AT)', 'L4 Triton vs A100 Triton'),
                 ('HW(GT,HT)', 'L4 Triton vs H100 Triton')):
    rows.append({'Contrast': lab, **{l: rate_ci(_one(con, contrast=c, statistic=k)) for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP Differences (points)'})
  for comp, lab in (('E_T = HW(HT,AT) minus RC(HT)', 'H100 Triton vs A100 Triton minus recompile H100 Triton'),
                    ('HW(HT,AT) minus the larger of RC(HT) and RC(AT)', 'the same, minus the larger recompilation')):
    g = {k: _one(et, comparison=comp, statistic=k) for k, _ in STAT3}
    rows.append({'Contrast': lab, **{l: diff_ci(g[k]) for k, l in STAT3}})
    rows.append({'Contrast': '\\INDENT reading', **{l: g[k].reading.replace(' recompilation', '').replace(
        'not distinguishable from', 'not distinguishable') for k, l in STAT3}})
  g = {k: _one(dp, pair='HW(GT,AT)', statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'L4 Triton vs A100 Triton minus recompile A100 Triton', **{l: diff_ci(g[k]) for k, l in STAT3}})
  c = _one(cost, new='HT', reference='H', bucket='all')
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3])
  write_table(out, 'TS_fu18', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 18: the H100 and the A100 with Triton attention', ROLE_FU1721,
              notes=['Rates (%) and differences (points) have 95% intervals over 60 targets with seeds 1 to 5. '
                     'Beyond means that the interval lies above 0 points. The registered rule reads the first top-1 '
                     'difference.'],
              colspec='llll', tex_df=df)
  # ISC round 20 of 2026-12-20: the reference of the L4 Triton and A100 Triton pair is named (rule e5: the larger
  # recompilation rate, RC(AT)), as in rows 1 and 3
  gt = g['flip_top1']
  if gt.reference != 'RC(AT)' or not float(gt.ci_low) < 0 < float(gt.ci_high):
    raise SystemExit(f'{TRI}/default_pairs.csv: HW(GT,AT) top-1 changed; Table S8 row 18 states minus recompile A100 '
                     'Triton with an interval that contains 0')
  FU17_21_ROWS['18'] = ('18', 'Triton attention on the H100 and the A100',
                        '60, 5',
                        f'H100 Triton vs A100 Triton {rate_ci(_one(con, contrast="HW(HT,AT)", statistic="flip_top1"))}, '
                        f'minus recompile H100 Triton {diff_ci(e1)}',
                        f'beyond recompilation; L4 Triton vs A100 Triton minus recompile A100 Triton (the larger '
                        f'reference) {diff_ci(gt)}, interval includes 0, descriptive')   # v2c (B18, r.399)


def fu19_table(out, main_dir):
  """Follow-up 19 (label rcf): RC(Af) and RC(Hf) on the 60 targets, and D_F of (Hf,Af) with RC(Hf) measured."""
  con = read(main_dir, f'{RCF}/contrasts.csv')
  ident = read(main_dir, f'{RCF}/identity.csv')
  dfs = read(main_dir, f'{RCF}/d_f.csv')
  rows = []
  for c, lab, cond in (('RC(Af)', 'Recompile, A100 float32', 'Af'), ('RC(Hf)', 'Recompile, H100 float32', 'Hf')):
    g = {k: _one(con, contrast=c, statistic=k) for k, _ in STAT3}
    idn = ident[(ident.condition == cond) & (ident.targets == 'all 60')]
    if len(idn) != 1:
      raise SystemExit(f'{RCF}: identity row of {cond}, all 60: {len(idn)}')
    rows.append({'Contrast': lab, 'Predictions': int(g['flip_top1'].n), **{l: rate_ci(g[k]) for k, l in STAT3},
                 'Predictions with identical compared files': idn.iloc[0].value.replace(' identical', '').replace('/', ' of ')})
  write_table(out, 'TS_fu19_rc', pd.DataFrame(rows), 'Follow-up 19: float32 recompilation on 60 targets', ROLE_FU1721,
              notes=['Rates are in % with 95% intervals over 60 targets with seeds 1 to 5. Rows compare the first '
                     'runs of Follow-up 14 with the second runs of Follow-ups 15 and 19.'],
              colspec='lrllll')
  rows = []
  for r in dfs.itertuples():
    rows.append({'Version': r.version, 'Statistic': dict(STAT3)[r.statistic], 'D_F (points)': diff_ci(r),
                 'Reading': r.reading})
  top = dfs[dfs.statistic == 'flip_top1']
  if set(top.reading) != {'reduced'}:
    raise SystemExit(f'{RCF}: D_F top-1 readings {set(top.reading)}; the text states reduced, as registered')
  write_table(out, 'TS_fu19_df', pd.DataFrame(rows), 'Follow-up 19: D_F of the H100 and the A100 with recompilation '
              'measured on 60 targets', ROLE_FU1721,
              # ISC round 10 of 2026-12-19: four sentences with a verb each (40 words)
              notes=['D_F compares H100 float32 vs A100 float32 with H100 vs A100, in points. The registered rows set '
                     'float32 recompilation on the H100 to 0% (Follow-up 14). The other rows measure it on the 60 '
                     'targets. Both versions use the same bootstrap draws.'],
              colspec='p{6.8cm}lll')   # ISC version of 2026-12-08 (S87): the registered row on one line, no lone "0"
  af, hf = (_one(con, contrast=c, statistic='flip_top1') for c in ('RC(Af)', 'RC(Hf)'))
  meas = _one(dfs, statistic='flip_top1', version='RC(Hf) measured on the 60 targets')
  FU17_21_ROWS['19'] = ('19', 'float32 recompilation, A100 and H100, 50 more targets', '60, 5',
                        f'recompile A100 float32 {rate_ci(af)}, H100 float32 {rate_ci(hf)}; D_F of H100 vs A100 with '
                        f'recompilation measured {diff_ci(meas)}',
                        'float32 recompilation changes 1 of 300 top-ranked samples on each GPU; D_F reduced, as '
                        'registered')


XVM = f'{AN}/xvm_20261125'


def fu21_table(out, main_dir):
  """Follow-up 21 (label xvm): recompilation on a new VM against the same VM, on the L4 and the A100 (rules e1, e2)."""
  con = read(main_dir, f'{XVM}/contrasts.csv')
  x = read(main_dir, f'{XVM}/x.csv')
  mo = read(main_dir, f'{XVM}/main_output.csv')
  for p in ('G', 'A'):
    r = _one(x, condition=p, statistic='flip_top1')
    if r.reading != 'not distinguishable':
      raise SystemExit(f'{XVM}: X({p}) reads {r.reading}; the text states not distinguishable for the L4 and the A100')
  rows = []
  for p, name in (('G', 'L4'), ('A', 'A100')):
    rows.append({'Contrast': f'\\GROUP {name}'})
    for c, lab in ((f'RC_same({p})', 'Recompile, same VM (r1 vs r2)'), (f'RC_new({p})', 'Recompile, new VM (r1 vs r3)'),
                   (f'RC_new2({p})', 'Recompile, new VM (r2 vs r3)')):
      rows.append({'Contrast': lab, **{l: rate_ci(_one(con, contrast=c, statistic=k)) for k, l in STAT3}})
    g = {k: _one(x, condition=p, statistic=k) for k, _ in STAT3}
    rows.append({'Contrast': 'New VM minus same VM (r1 vs r3 minus r1 vs r2)', **{l: diff_ci(g[k]) for k, l in STAT3}})
    rows.append({'Contrast': '\\INDENT reading', **{l: g[k].reading for k, l in STAT3}})
  tdf = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3])
  plain = []
  grp = None
  for r in rows:
    if r['Contrast'].startswith('\\GROUP '):
      grp = r['Contrast'][7:]
      continue
    plain.append({'Platform': grp, **r})
  m = {(r.condition, r.vm, r.sides): (int(r.main_output_differs), int(r.success_differs)) for r in mo.itertuples()}
  gs, as_ = m[('G', 'same VM', 'G r1 against G r2')], m[('A', 'same VM', 'A r1 against A r2')]
  gn, an = m[('G', 'new VM', 'G r1 against G r3')], m[('A', 'new VM', 'A r1 against A r3')]
  write_table(out, 'TS_fu21', pd.DataFrame(plain), 'Follow-up 21: recompilation on a new VM of the same GPU type',
              ROLE_FU1721,
              notes=['Rates (%) and differences (points) have 95% intervals over 60 targets with seeds 1 to 5. "Not '
                     'distinguishable" means the interval includes 0 points. Runs r1 and r2 come from the main study and '
                     'Follow-up 3.'],
              colspec='llll', tex_df=tdf)
  xg, xa = (_one(x, condition=p, statistic='flip_top1') for p in ('G', 'A'))
  FU17_21_ROWS['21'] = ('21', 'L4 and A100 rerun on new VMs', '60, 5',
                        f'recompile on a new VM minus on the same VM: L4 {diff_ci(xg)}, A100 {diff_ci(xa)}',
                        'not distinguishable on both; the registered recompilation references stand')


def fu20_table(out, main_dir):
  """Follow-up 20 (label aut): the L4 without autotuning (rules e1 to e3), NA(G), HW(V6,Gna) and the cost."""
  con = read(main_dir, f'{AUT}/contrasts.csv')
  rvg = read(main_dir, f'{AUT}/rc_vs_g.csv')
  reg = read(main_dir, f'{AUT}/registered.csv')
  cost = read(main_dir, f'{AUT}/cost.csv')
  ident = read(main_dir, f'{AUT}/identity.csv')
  d1 = _one(rvg, statistic='flip_top1')
  if d1.reading != 'reduced without autotuning':
    raise SystemExit(f'{AUT}: rule 2 reads {d1.reading}; the text states reduced')
  b = _one(con, contrast='RC(Gna)', statistic='bit_identical_fraction')
  if float(b.estimate) != 1.0:
    raise SystemExit(f'{AUT}: RC(Gna) bit-identical fraction {b.estimate}; the text states all 300 bit-identical')
  rows = [{'Contrast': '\\GROUP Rates (%)'}]
  for c, lab, src in (('RC(Gna)', 'Recompile, L4 without autotuning', con), ('RC(G)', 'Recompile, L4 (main study)', reg),
                      ('NA(G)', 'L4 vs L4 without autotuning', con),
                      ('HW(V6,Gna)', 'v6e vs L4 without autotuning', con), ('HW(V6,G)', 'v6e vs L4 (main study)', reg),
                      ('HW(V6,Gd)', 'v6e vs L4 deterministic (main study)', reg)):
    rows.append({'Contrast': lab, **{l: rate_ci(_one(src, contrast=c, statistic=k)) for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP Difference (points)'})
  g = {k: _one(rvg, statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'Recompile, L4 without autotuning minus recompile, L4', **{l: diff_ci(g[k]) for k, l in STAT3}})
  rows.append({'Contrast': '\\INDENT reading', **{l: g[k].reading.replace(' without autotuning', '') for k, l in STAT3}})
  c = _one(cost, new='Gna', reference='G', bucket='all')
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3])
  write_table(out, 'TS_fu20', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 20: the L4 without autotuning', ROLE_FU1721,
              notes=['Rates (%) and differences (points) have 95% intervals over 60 targets with seeds 1 to 5. '
                     'Reduced means that the interval lies below 0 points. The main-study rows are copied as registered.'],
              colspec='llll', tex_df=df)
  FU17_21_ROWS['20'] = ('20', 'XLA\'s autotuning turned off on the L4', '60, 5',
                        f'recompile L4 without autotuning {rate_ci(_one(con, contrast="RC(Gna)", statistic="flip_top1"))}, '
                        f'all 300 bit-identical; minus recompile L4 {diff_ci(d1)}',
                        'turning autotuning off removed the recompilation differences on the L4, consistent with '
                        'kernel selection by timing as their source')
# ---------------------------------------------------------------------------------------------------------------------
# Follow-ups 22 to 27 (section 10, specification rows of 2026-12-03 with OSF addendum tnk2x; completion and analysis
# rows of 2026-12-04; paper v3). One supplementary table per follow-up, one row each in the follow-ups table, and one
# table of their sessions, processes, and recorded spend: they ran after the data freeze of 2026-11-25, so the
# campaign counts of the freeze do not hold them. The readings are copied from each analysis's own outputs and
# checked against the readings the text states.
# Part B of follow-up 22 (the A100, ATd) was not run by 2026-12-04. It ran on 2026-12-11 and 2026-12-12 (section 10,
# completion row of 2026-12-12), and the analysis of parts A and B wrote tdt_20261212 (analysis row of 2026-12-12):
# TDT points at that folder (ISC round 7 of 2026-12-12), and the A100 rows of TS_fu22 and the row of the follow-ups
# table fill in from the same files (identity.csv, contrasts.csv, rc_vs_ref.csv, registered.csv, cost.csv).
TDT = f'{AN}/tdt_20261212'
FEH = f'{AN}/feh_20261204'
TRF = f'{AN}/trf_20261204'
RCH = f'{AN}/rch_20261204'
RCC = f'{AN}/rcc_20261204'
RCO = f'{AN}/rco_20261204'
ROLE_FU2227 = ('follow-ups 22 to 27 (outside the pre-registered study; specified after the results were read; one OSF '
               'addendum registered before their runs; run after the data freeze of 2026-11-25)')
FU22_27_ROWS = {}


def ub0(n):
  """The exact one-sided 95% upper bound (Clopper-Pearson) on a share with no event in n units: 1 - 0.05^(1/n)."""
  return 1 - 0.05 ** (1 / n)


def _zero_rate(r, units='targets'):
  """A rate with no event: the count and the exact one-sided 95% bound over targets in place of the degenerate
  bootstrap interval [0.0, 0.0] (external reviewers of 2026-11-27, point 2, decided on 2026-12-04)."""
  if float(r.estimate) != 0.0 or float(r.ci_high) != 0.0:
    raise SystemExit(f'{r}: not a rate without events')
  return f'0 of {int(r.n)} (bound {pc(ub0(int(r.n_targets)))}%)'   # ISC version of 2026-12-08 (item S22): one bound format, with its unit


def _rate0(r):
  return _zero_rate(r) if float(r.estimate) == 0.0 and float(r.ci_high) == 0.0 else rate_ci(r)


# Part B of follow-up 22 (the A100) and the A100 reading of follow-up 28 (ISC version of 2026-12-08, second round): on
# 2026-12-08, before any run of part B, a registered deviation moved the dates of part B (section 10, row of 2026-12-08,
# "the registered dates are moved, before any run of part B": launch by 2026-12-16, every run finished by 2026-12-17,
# analysis by 2026-12-18; OSF addendum of the same day, next row). While part B has not run, the tables state the moved
# dates and leave the results to the author: RESULTS_B prints as \placeholder{results of part B} in LaTeX (note_refs)
# and as <results of part B> in the CSV. No text anticipates an outcome, names a credit program, or says who pays.
PART_B_DEVIATION = '| 2026-12-08 | Follow-up 22 (label `tdt`), part B: the registered dates are moved, before any run of part B'
PART_B_MOVED = ('On 8 December 2026, before any run of part B, a registered deviation moved part B to a launch by '
                '16 December 2026 and to an analysis by 18 December 2026.')
RESULTS_B = '<results of part B>'


def part_b_moved(main_dir):
  """True when section 10 holds the deviation row of 2026-12-08 that moved the dates of part B before any of its runs."""
  rows = [l for l in text(main_dir, PLAN).splitlines() if l.startswith(PART_B_DEVIATION)]
  if len(rows) > 1:
    raise SystemExit(f'{PLAN}: {len(rows)} deviation rows of part B')
  if rows and not all(d in rows[0] for d in ('a launch by 2026-12-16', 'every run finished by 2026-12-17',
                                             'an analysis due by 2026-12-18')):
    raise SystemExit(f'{PLAN}: the deviation row of part B does not hold the dates of PART_B_MOVED')
  return bool(rows)


def fu22_table(out, main_dir):
  """Follow-up 22 (label tdt): the deterministic flag with Triton attention, part A on the L4 (rules e1 to e3) and part
  B on the A100, printed as not run until its outputs exist."""
  con = read(main_dir, f'{TDT}/contrasts.csv')
  rvr = read(main_dir, f'{TDT}/rc_vs_ref.csv')
  reg = read(main_dir, f'{TDT}/registered.csv')
  ident = read(main_dir, f'{TDT}/identity.csv')
  cost = read(main_dir, f'{TDT}/cost.csv')
  ig = _one(ident, condition='GTd r2 against GTd r1')
  if ig.reading != 'recompilation bit-identical with the deterministic flag and Triton attention':
    raise SystemExit(f'{TDT}: GTd reads {ig.reading}; the text states recompilation bit-identical')
  d1 = _one(rvr, comparison='RC(GTd) minus RC(GT)', statistic='flip_top1')
  if d1.reading != 'reduced with the flag':
    raise SystemExit(f'{TDT}: rule 2 reads {d1.reading}; the text states reduced with the flag')
  ia = _one(ident, condition='ATd r2 against ATd r1')
  a_run = ia.value != 'not run'
  # ISC round 7 of 2026-12-12: part B ran; the text states rule 1 and the reading of rule 2 on the A100 (analysis row of
  # 2026-12-12: 300 of 300 identical, top-1, success, and flips that matter "reduced with the flag")
  if a_run and (ia.reading != 'recompilation bit-identical with the deterministic flag and Triton attention' or
                int(ia.identical) != 300 or int(ia.units) != 300 or
                {_one(rvr, comparison='RC(ATd) minus RC(AT)', statistic=k).reading for k, _ in STAT3}
                != {'reduced with the flag'}):
    raise SystemExit(f'{TDT}: the A100 reads {ia.value}, {ia.reading}; the text states 300 of 300 identical and every '
                     'rate reduced with the flag')
  # ISC round 21 of 2026-12-21: the unit of the rates is in the column heads, as in Table II of the paper, and the note
  # gives the unit of the differences
  rows = [{'Contrast': '\\GROUP L4, part A'}]
  for c, lab, src in (('RC(GTd)', 'Recompile, L4 Triton deterministic (new VM)', con),
                      ('RC(GT)', 'Recompile, L4 Triton (Follow-up 15)', con),
                      ('DT(GT)', 'L4 Triton vs L4 Triton deterministic', con),
                      ('HW(V6,GTd)', 'v6e vs L4 Triton deterministic', con),
                      ('HW(V6,GT)', 'v6e vs L4 Triton (main study)', reg)):
    rows.append({'Contrast': lab, **{l: _rate0(_one(src, contrast=c, statistic=k)) for k, l in STAT3}})
  g = {k: _one(rvr, comparison='RC(GTd) minus RC(GT)', statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'Recompile, L4 Triton deterministic minus recompile, L4 Triton',
               **{l: diff_ci(g[k]) for k, l in STAT3}})
  rows.append({'Contrast': '\\INDENT reading', **{l: g[k].reading.replace(' with the flag', '') for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP A100, part B'})
  if a_run:
    for c, lab, src in (('RC(ATd)', 'Recompile, A100 Triton deterministic (new VM)', con),
                        ('RC(AT)', 'Recompile, A100 Triton (Follow-up 18)', con),
                        ('DT(AT)', 'A100 Triton vs A100 Triton deterministic', con),
                        ('HW(GTd,ATd)', 'L4 Triton deterministic vs A100 Triton deterministic', con),
                        ('HW(GT,AT)', 'L4 Triton vs A100 Triton (Follow-up 18)', reg)):
      rows.append({'Contrast': lab, **{l: _rate0(_one(src, contrast=c, statistic=k)) for k, l in STAT3}})
    ga = {k: _one(rvr, comparison='RC(ATd) minus RC(AT)', statistic=k) for k, _ in STAT3}
    rows.append({'Contrast': 'Recompile, A100 Triton deterministic minus recompile, A100 Triton',
                 **{l: diff_ci(ga[k]) for k, l in STAT3}})
    rows.append({'Contrast': '\\INDENT reading', **{l: ga[k].reading.replace(' with the flag', '') for k, l in STAT3}})
  else:     # ISC version of 2026-12-08, second round: part B has not run yet (dates moved before any run of it)
    rows.append({'Contrast': 'Recompile, A100 Triton deterministic (new VM)',
                 **{l: 'not run yet' for _, l in STAT3}})
  c = _one(cost, new='GTd', reference='GT', bucket='all')
  per = cost[(cost.new == 'GTd') & (cost.reference == 'GT') & (cost.bucket != 'all')]
  wlo, whi = float(per.wall_ratio.min()), float(per.wall_ratio.max())
  # ISC round 7 of 2026-12-12: with part B, four rows pair a deterministic arm with another arm, and all four are descriptive
  # ISC round 10 of 2026-12-19: the bound is over targets (1 - 0.05^(1/60) = 4.9%), as the notes of Follow-ups 26 and 32 say
  notes = ['Differences are in points. Bound is the exact one-sided 95% bound over targets. Reduced means an interval below 0 points. '
           + ('The four rows that compare a deterministic arm with another arm are descriptive. The second rule reads '
              'the two rows of differences.' if a_run else
              'The rows v6e vs L4 Triton deterministic and L4 Triton vs L4 Triton deterministic are descriptive.')]
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3]).fillna('')
  write_table(out, 'TS_fu22', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 22: the deterministic flag with Triton attention', ROLE_FU2227, notes=notes,
              colspec='llll', tex_df=df,
              head=[' & '.join(['Contrast'] + [f'{l} (\\%)' for _, l in STAT3]) + ' \\\\'])
  head = (f'recompile L4 Triton deterministic {_rate0(_one(con, contrast="RC(GTd)", statistic="flip_top1"))}, '
          f'{int(ig.identical)} of {int(ig.units)} identical; minus recompile L4 Triton {diff_ci(d1)}')
  reading = 'L4: recompilation bit-identical with the deterministic flag and Triton attention; reduced with the flag'
  # ISC version of 2026-12-08 (reading of 2026-12-06, item I17; verification of R4): without the flag, recompilation
  # of the L4 Triton had success flips and flips that matter with intervals from 0, so the rule could not read a
  # reduction; the record's words "not reduced" stay (D14) and the cell adds the reason
  ref0 = [_one(con, contrast='RC(GT)', statistic=k) for k in ('flip_success', 'flip_matters')]
  nr = {g[k].reading for k in ('flip_success', 'flip_matters')}
  if nr != {'not reduced'} or any(float(r.ci_low) != 0.0 for r in ref0):
    raise SystemExit(f'{TDT}: success and matters read {nr}, or recompilation of the L4 Triton has an interval that '
                     'does not start at 0; Table S8 row 22 calls the readings inconclusive for that reason')
  reading += ('; success and flips that matter not reduced, inconclusive (without the flag, the intervals of '
              'recompilation of the L4 Triton start at 0)')
  if a_run:
    reading += f'; A100: {ia.reading}; reduced with the flag, also for success and flips that matter'
    ga1 = _one(rvr, comparison='RC(ATd) minus RC(AT)', statistic='flip_top1')
    head += (f'; recompile A100 Triton deterministic {_rate0(_one(con, contrast="RC(ATd)", statistic="flip_top1"))}, '
             f'{int(ia.identical)} of {int(ia.units)} identical; minus recompile A100 Triton {diff_ci(ga1)}')
  else:
    reading += ('; A100 (part B): not run yet; dates moved before any run of part B, launch by 16 December 2026; '
                f'{RESULTS_B}' if part_b_moved(main_dir) else '; A100 (part B): not run yet')
  FU22_27_ROWS['22'] = ('22', 'XLA\'s deterministic flag with Triton attention on the L4 and on the A100' if a_run else
                        'XLA\'s deterministic flag with Triton attention on the L4 (A100: part B)', '60, 5', head, reading)


def fu23_table(out, main_dir):
  """Follow-up 23 (label feh): the model inputs on the host CPU family of the H100 arms against follow-up 5's hosts."""
  hosts = read(main_dir, f'{FEH}/hosts.csv')
  dec = json.loads(text(main_dir, f'{FEH}/decision.json'))
  mi, hs = dec['model_inputs'], dec['host_side']
  if mi['different'] or hs['different'] or mi['compared'] != mi['identical']:
    raise SystemExit(f'{FEH}: model inputs {mi}; the text states every array identical')
  names = {'milan': 'AMD Milan', 'genoa': 'AMD Genoa', 'cascadelake': 'Intel Cascade Lake', 'icelake': 'Intel Ice Lake',
           'sapphirerapids': 'Intel Sapphire Rapids'}
  # ISC version of 2026-12-08 (reading of 2026-12-06, items I51 and S94; R14-04 and R16-03, verified): the arms in the
  # paper's names. HT is the H100 arm with config h100_triton (follow-up 18) and Hfd the H100 arm with config
  # h100_xla_dtp_f32def (follow-up 17), as notes/analysis_plan.md names them; "X r2" is the second run of arm X.
  arm_names = {**ARM_NAME, 'HT': 'H100 Triton', 'Hfd': 'H100 float32 at the default precision'}

  def arms_text(codes):
    codes = [c.strip() for c in str(codes).split(',')]
    out_ = []
    for c in codes:
      if c.endswith(' r2'):
        if c[:-3] not in codes:
          raise SystemExit(f'{FEH}/hosts.csv: {c} without its first run')
        continue
      out_.append(arm_names[c] + (' (two runs)' if f'{c} r2' in codes else ''))
    return ', '.join(out_)
  rows = []
  for r in hosts.itertuples():
    rows.append({'Host CPU family': names[r.family], 'Arms': arms_text(r.arms), 'Machine type': r.machine_type,
                 'vCPUs': int(r.vcpus), 'Python': r.python,
                 'Follow-up': '23' if r.family == 'sapphirerapids' else '5'})
  if list(hosts.family)[-1] != 'sapphirerapids' or len(hosts) != 5:
    raise SystemExit(f'{FEH}: hosts {list(hosts.family)}')
  # ISC round 10 of 2026-12-19: the table lists the host families of Follow-ups 5 and 23, so the caption names both
  write_table(out, 'TS_fu23', pd.DataFrame(rows), 'Follow-up 23: the host CPU families of Follow-ups 5 and 23',
              ROLE_FU2227,
              # ISC round 4 of 2026-12-09, second reading (STY-04): the result left the note; the text of the section says it
              notes=['The Sapphire Rapids host is a CPU-only machine of the family of the H100 hosts.'],
              colspec='lllrlr')
  FU22_27_ROWS['23'] = ('23', 'host input preparation on the CPU family of the H100 hosts (Sapphire Rapids)', '90, 5',
                        f'model-input arrays identical to Follow-up 5: {mi["identical"]} of {mi["compared"]}',
                        'input preparation on the host CPU family of the H100 arms is excluded as a source of the '
                        'hardware differences too (for the CPU family, not the H100 machine)')


def fu24_table(out, main_dir):
  """Follow-up 24 (label trf): the float32 trunk at the highest precision with Triton attention on the L4 (rules e1 to
  e4), with the descriptive D_FT, FT(GT) and RC(GTf)."""
  ag = read(main_dir, f'{TRF}/agree.csv')
  con = read(main_dir, f'{TRF}/contrasts.csv')
  dft = read(main_dir, f'{TRF}/d_ft.csv')
  rc = read(main_dir, f'{TRF}/recompilation.csv')
  suc = read(main_dir, f'{TRF}/success.csv')
  mo = read(main_dir, f'{TRF}/main_output.csv')
  cost = read(main_dir, f'{TRF}/cost.csv')
  mem = read(main_dir, f'{TRF}/memory.csv')
  ident = read(main_dir, f'{TRF}/identity.csv')
  if set(ag.reading) != {'agree'}:
    raise SystemExit(f'{TRF}: readings {set(ag.reading)}; the text states that every pair agrees')
  names = {'V6f': 'v6e float32', 'GTf': 'L4 Triton float32', 'Af': 'A100 float32', 'Hf': 'H100 float32',
           'V5f': 'v5e float32', 'Gf': 'L4 float32'}
  rows = [{'Contrast': '\\GROUP Top-1 rule (rates, %)'}]
  for r in ag.itertuples():
    a, b = re.fullmatch(r'HW\((\w+),(\w+)\)', r.pair).groups()
    role = 'primary' if r.role.startswith('primary') else ('Triton vs xla attention' if r.role == 'DU_f' else 'secondary')
    rows.append({'Contrast': f'{names[a]} vs {names[b]} ({role})',
                 'Top-1 flip': f'{pc(r.flip_top1)} [{pc(r.ci_low)}, {pc(r.ci_high)}]', 'Reading': r.reading})
  rows.append({'Contrast': '\\GROUP Descriptive'})
  d = _one(dft, statistic='flip_top1')
  rows.append({'Contrast': 'v6e float32 vs L4 Triton float32 minus v6e vs L4 Triton (points)', 'Top-1 flip': diff_ci(d),
               'Reading': 'descriptive'})
  ft = _one(con, contrast='FT(GT)', statistic='flip_top1')
  rows.append({'Contrast': 'L4 Triton vs L4 Triton float32', 'Top-1 flip': rate_ci(ft), 'Reading': 'descriptive'})
  r0 = _one(rc, comparison='RC(GTf), 10 pilot targets', statistic='flip_top1')
  rows.append({'Contrast': 'Recompile, L4 Triton float32, 10 pilot targets (new VM)', 'Top-1 flip': _rate0(r0),
               'Reading': 'descriptive'})
  idn = ident.iloc[0]
  s = {r.condition: r for r in suc.itertuples()}
  if {pc(s[k].top1_success_rate) for k in ('GTf', 'Gf', 'V6f', 'Af', 'Hf')} != {pc(s['GTf'].top1_success_rate)}:
    raise SystemExit(f'{TRF}: success rates differ; the text states the same rate on the five float32 arms')
  m = {r.sides: (int(r.main_output_differs), int(r.main_output_success_differs)) for r in mo.itertuples()}
  if any(v[1] for v in m.values()):
    raise SystemExit(f'{TRF}: the success of the main output differs; the text states it never does')
  c_g = _one(cost, new='GTf', reference='Gf', bucket='all')
  c_t = _one(cost, new='GTf', reference='GT', bucket='all')
  pt = cost[(cost.new == 'GTf') & (cost.reference == 'GT') & (cost.bucket != 'all')]
  top = mem.loc[mem.max_compiled_gib.idxmax()]
  df = pd.DataFrame(rows, columns=['Contrast', 'Top-1 flip', 'Reading']).fillna('')
  write_table(out, 'TS_fu24', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 24: the float32 trunk at the highest precision with Triton attention on the L4', ROLE_FU2227,
              notes=['Rates are in % over 60 targets with seeds 1 to 5, and differences are in points. The recompilation '
                     'row uses the 10 pilot targets. A pair agrees when its interval ends below 5%. Bound is the exact '
                     'one-sided 95% bound over targets.'],
              colspec='lll', tex_df=df)
  c = _one(ag, pair='HW(V6f,GTf)')
  FU22_27_ROWS['24'] = ('24', 'float32 trunk at the highest matrix-product precision with Triton attention on the L4',
                        '60, 5',    # ISC version of 2026-12-08 (item S22): "matrix-product precision"
                        f'v6e float32 vs L4 Triton float32 {pc(c.flip_top1)} [{pc(c.ci_low)}, {pc(c.ci_high)}]',
                        'agrees; the three secondary pairs and Triton against xla attention also agree, so '
                        'Recommendation 6 also holds with Triton attention on the L4')



def fu25_table(out, main_dir):
  """Follow-up 25 (label rch): recompilation of V6h and Gh on new VMs (rule e1) and section 11's reading with the
  measured terms (rule e2, descriptive)."""
  rates = read(main_dir, f'{RCH}/rates.csv')
  extra = read(main_dir, f'{RCH}/extra.csv')
  reg = read(main_dir, f'{RCH}/registered.csv')
  ident = read(main_dir, f'{RCH}/identity.csv')
  mo = read(main_dir, f'{RCH}/main_output.csv')
  iv = _one(ident, condition='V6h r2 against V6h r1')
  ig = _one(ident, condition='Gh r2 against Gh r1')
  if iv.reading != 'recompilation bit-identical' or int(ig.identical) == int(ig.units):
    raise SystemExit(f'{RCH}: readings {iv.reading} / {ig.reading}; the text states V6h bit-identical and Gh not')
  rows = [{'Contrast': '\\GROUP Recompilation at the highest precision (rates, %)'}]
  for c, lab in (('RC(V6h)', 'Recompile, v6e highest (new VM)'), ('RC(Gh)', 'Recompile, L4 highest (new VM)')):
    rows.append({'Contrast': lab, **{l: _rate0(_one(rates, contrast=c, targets='this follow-up', statistic=k))
                                     for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP Section 11 with the measured terms (points)'})
  for q, lab in (('HWh(V6,G) minus RC(V6h)', 'v6e highest vs L4 highest minus recompile v6e highest'),
                 ('HWh(V6,G) minus RC(Gh)', 'v6e highest vs L4 highest minus recompile L4 highest')):
    g = {k: _one(extra, quantity=q, statistic=k) for k, _ in STAT3}
    rows.append({'Contrast': lab, **{l: diff_ci(g[k]) for k, l in STAT3}})
    rows.append({'Contrast': '\\INDENT reading', **{l: ('platform' if g[k].reading.startswith('does not') else
                                                         'default precision') for k, l in STAT3}})
  for rcn, lab in (('RC(V6)', 'v6e highest vs L4 highest minus recompile v6e (registered)'),
                   ('RC(G)', 'v6e highest vs L4 highest minus recompile L4 (registered)')):
    g = {k: _one(reg, hardware='HWh(V6,G)', recompilation=rcn, statistic=k, targets='all 60', seeds='1 to 5')
         for k, _ in STAT3}
    rows.append({'Contrast': lab, **{l: diff_ci(g[k]) for k, l in STAT3}})
  g = {k: _one(extra, quantity='RC(Gh) minus RC(G)', statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'Recompile, L4 highest minus recompile, L4', **{l: diff_ci(g[k]) for k, l in STAT3}})
  m = {r.condition: int(r.main_output_differs) for r in mo.itertuples()}
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3]).fillna('')
  write_table(out, 'TS_fu25', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 25: recompilation at the highest matrix-product precision', ROLE_FU2227,
              notes=['Bound is the exact one-sided 95% bound over targets. The descriptive readings say platform for an interval '
                     'above 0 points and default precision for any other interval.'],
              colspec='llll', tex_df=df)
  gr = _one(rates, contrast='RC(Gh)', targets='this follow-up', statistic='flip_top1')
  FU22_27_ROWS['25'] = ('25', 'v6e highest and L4 highest recompiled on new VMs', '60, 5',
                        f'recompile v6e highest {_rate0(_one(rates, contrast="RC(V6h)", targets="this follow-up", statistic="flip_top1"))}, '
                        f'{int(iv.identical)} of {int(iv.units)} identical; recompile L4 highest {rate_ci(gr)}',
                        'v6e: recompilation bit-identical at the highest precision; L4: not bit-identical '
                        f'({int(ig.units) - int(ig.identical)} of {int(ig.units)} differ); Follow-up 12\'s reading stands')


def fu26_table(out, main_dir):
  """Follow-up 26 (label rcc): recompilation of the CPU arm on new VMs (rule e1), with the exact bound."""
  rates = read(main_dir, f'{RCC}/rates.csv')
  extra = read(main_dir, f'{RCC}/extra.csv')
  reg = read(main_dir, f'{RCC}/registered.csv')
  bound = read(main_dir, f'{RCC}/bound.csv')
  ident = read(main_dir, f'{RCC}/identity.csv')
  i = ident.iloc[0]
  if i.reading != 'recompilation bit-identical' or bound.targets_with_a_change.sum() != 0:
    raise SystemExit(f'{RCC}: {i.reading}; the text states Xeon recompilation bit-identical on all 60 targets')
  rows = [{'Contrast': '\\GROUP Recompilation (rates, %)'}]
  for t, lab in (('this follow-up', 'Recompile, Xeon (new VM), 54 targets'),
                 ('60 (with the 6 main-study targets)', 'Recompile, Xeon, 60 targets')):
    rows.append({'Contrast': lab, **{l: _rate0(_one(rates, contrast='RC(C)', targets=t, statistic=k)) for k, l in STAT3}})
  # ISC round 19 of 2026-12-20: the registered row subtracts L4 recompilation on seeds 1 to 5, so the group head
  # no longer names the seeds (the note does)
  rows.append({'Contrast': '\\GROUP Differences, 60 targets (points)'})
  q = 'HW(G,C) minus RC(C), 60 targets, seeds 1 and 2'
  g = {k: _one(extra, quantity=q, statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'L4 vs Xeon minus recompile Xeon', **{l: diff_ci(g[k]) for k, l in STAT3}})
  rows.append({'Contrast': '\\INDENT reading (descriptive)', **{l: g[k].reading.replace(' recompilation', '')
                                                                  for k, l in STAT3}})
  g = {k: _one(reg, hardware='HW(G,C)', recompilation='RC(G)', statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'L4 vs Xeon minus recompile L4 (registered)', **{l: diff_ci(g[k]) for k, l in STAT3}})
  b54 = _one(bound, n_targets=54)
  b60 = _one(bound, n_targets=60)
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3]).fillna('')
  write_table(out, 'TS_fu26', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 26: recompilation on the Xeon', ROLE_FU2227,
              # ISC round 19 of 2026-12-20: the registered row uses L4 recompilation on seeds 1 to 5
              # (results/analysis/rcc_20261204/registered.csv, source follow-up 4 hw_minus_rc.csv)
              notes=['All rows use seeds 1 and 2, except L4 recompilation in the registered row, which uses seeds 1 to 5. '
                     'The 60-target row adds the 12 bit-identical pairs of the 6 main-study targets. Bound is the exact '
                     'one-sided 95% bound over targets.'],
              colspec='llll', tex_df=df)
  FU22_27_ROWS['26'] = ('26', 'Xeon recompiled on new VMs, the 54 targets of Follow-up 4', '60, 2',
                        f'recompile Xeon {_rate0(_one(rates, contrast="RC(C)", targets="60 (with the 6 main-study targets)", statistic="flip_top1"))}, '
                        # ISC round 21 of 2026-12-21: 108 of the 120 pairs are the follow-up's (rcc_20261204/rates.csv)
                        'with the 12 pairs of the 6 main-study targets; '
                        f'targets with a change 0 of 60 (bound {pc(b60.upper_bound_95_one_sided)}%)',   # ISC 2026-12-08, S22
                        'Xeon recompilation bit-identical on all 60 targets; the bound of 39% becomes '
                        f'{pc(b60.upper_bound_95_one_sided)}%')


def fu27_table(out, main_dir):
  """Follow-up 27 (label rco): recompilation of V5o and V6o on new VMs (rule e1) and HW(V5o,V6o) minus RC(V5o) (rule
  e2)."""
  rates = read(main_dir, f'{RCO}/rates.csv')
  extra = read(main_dir, f'{RCO}/extra.csv')
  reg = read(main_dir, f'{RCO}/registered.csv')
  ident = read(main_dir, f'{RCO}/identity.csv')
  mo = read(main_dir, f'{RCO}/main_output.csv')
  if set(ident.reading) != {'recompilation bit-identical'}:
    raise SystemExit(f'{RCO}: readings {set(ident.reading)}; the text states both bit-identical')
  rows = [{'Contrast': '\\GROUP Recompilation with official inputs (rates, %)'}]
  for c, lab in (('RC(V5o)', 'Recompile, v5e official (new VM)'), ('RC(V6o)', 'Recompile, v6e official (new VM)')):
    rows.append({'Contrast': lab, **{l: _rate0(_one(rates, contrast=c, statistic=k)) for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP Differences (points)'})
  for q, lab in (('HW(V5o,V6o) minus RC(V5o)', 'v5e official vs v6e official minus recompile v5e official'),
                 ('HW(V6o,Go) minus RC(V6o)', 'v6e official vs L4 official minus recompile v6e official')):
    g = {k: _one(extra, quantity=q, statistic=k) for k, _ in STAT3}
    rows.append({'Contrast': lab, **{l: diff_ci(g[k]) for k, l in STAT3}})
    rows.append({'Contrast': '\\INDENT reading', **{l: g[k].reading.replace(' recompilation', '') for k, l in STAT3}})
  g = {k: _one(reg, hardware='HW(V6o,Go)', recompilation='RC(Go)', statistic=k, targets='all 60') for k, _ in STAT3}
  rows.append({'Contrast': 'v6e official vs L4 official minus recompile L4 official (registered)',
               **{l: diff_ci(g[k]) for k, l in STAT3}})
  m = {r.sides: int(r.main_output_differs) for r in mo.itertuples()}
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3]).fillna('')
  write_table(out, 'TS_fu27', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 27: recompilation of the TPUs with official inputs', ROLE_FU2227,
              notes=['Official means the inputs of AlphaFold 3\'s own data pipeline (Follow-up 6). Bound is the exact one-sided '
                     '95% bound over targets. Beyond means an interval above 0 points. The second difference is descriptive.'],
              colspec='llll', tex_df=df)
  FU22_27_ROWS['27'] = ('27', 'the TPU arms of Follow-up 6 recompiled on new VMs', '60, 5',
                        # ISC version of 2026-12-08 (item S22): the bound that the Conventions promise for Follow-ups
                        # 22 to 28 (the same 60 targets as the table's note)
                        f'recompile v5e official and v6e official 0 of 300 each (bound {pc(ub0(60))}%), all identical; '
                        'v5e official vs v6e '
                        f'official minus recompile v5e official {diff_ci(_one(extra, quantity="HW(V5o,V6o) minus RC(V5o)", statistic="flip_top1"))}',
                        'recompilation bit-identical with AlphaFold 3\'s own inputs on both TPUs; the v5e and the v6e '
                        'differ beyond recompilation for each flip statistic')


# ---------------------------------------------------------------------------------------------------------------------
# Follow-up 28 (label pyv; section 10, specification row of 2026-12-04 with OSF addendum qud2y; completion rows of
# 2026-12-05 (GTp) and 2026-12-06 (ATp), analysis row of 2026-12-05 (GTp, A_ONLY=1); paper v3 of 2026-12-06). One
# supplementary table, one row of the follow-ups table, and one row of the runs table after the data freeze.
# ATp ran on 2026-12-05, but its reading against ATd r1 is computed after part B of follow-up 22 (item h): the
# analysis of 2026-12-05 lists ATp as not run, and the paper prints "not read yet". When the full analysis runs, it
# writes a new pyv_<DATE> folder: point PYV at that folder, and the A100 row of TS_fu28 and of the follow-ups table fill
# in from the same files (identity.csv, contrasts.csv, bound.csv, cost.csv) with no other change.
# ISC round 7 of 2026-12-12: the analysis of GTp and ATp ran after part B (section 10, analysis row of 2026-12-12) and
# wrote pyv_20261212, so PYV points at that folder.
PYV = f'{AN}/pyv_20261212'
ROLE_FU28 = ('follow-up 28 (outside the pre-registered study; specified after the results were read; OSF addendum '
             'registered before its runs; run after the data freeze of 2026-11-25)')
FU28_ROWS = {}
FU28_READ_L4 = 'the Python patch release did not change the output on the L4'   # rule e1, the registered words
FU28_NOT_READ = 'not read yet'
# ISC round 7 of 2026-12-12: the report labels the reading of ATp "the Python patch release changed the output on the
# A100", but the analysis row of 2026-12-12 attributes the 14 (target, seed) that differ "to the Python install of the
# day, which includes the CPython patch release, and not to the patch release alone" (ATp and ATd r1 also differ in the
# uv release, the CPython build, and the build requirements). The paper prints the attribution of the row.
FU28_REPORT_A100 = 'the Python patch release changed the output on the A100'
FU28_ROW_A100 = ('attributed to the Python install of the day, which includes the CPython patch release, and not to the '
                 'patch release alone')
FU28_READ_A100 = 'the Python install of the day, which includes the patch release, changed the output on the A100'
PART_B_ABANDONED = False     # ISC version of 2026-12-08, second round: True only after a row records that part B will not run


def fu28_atp_complete(main_dir):
  """True when section 10 holds the completion row of ATp (2026-12-06): ATp ran, so an analysis that lists it as not
  run has not read it yet."""
  plan = text(main_dir, PLAN).splitlines()
  rows = [l for l in plan if l.startswith('| 2026-12-06 | Follow-up 28 (label `pyv`), ATp complete.')]
  if len(rows) > 1:
    raise SystemExit(f'{PLAN}: {len(rows)} completion rows of ATp')
  return bool(rows)


def fu28_table(out, main_dir):
  """Follow-up 28 (label pyv): the Python patch release (CPython 3.12.15 against 3.12.16) with the deterministic flag
  and Triton attention, read by the registered rules e0 and e1 on the L4 (GTp against GTd r1) and, once part B of
  follow-up 22 has run, on the A100 (ATp against ATd r1)."""
  ident = read(main_dir, f'{PYV}/identity.csv')
  con = read(main_dir, f'{PYV}/contrasts.csv')
  bound = read(main_dir, f'{PYV}/bound.csv')
  cost = read(main_dir, f'{PYV}/cost.csv')
  py = read(main_dir, f'{PYV}/python.csv')
  rep = text(main_dir, f'{PYV}/report.md')
  g0 = _one(ident, arm='GTp', rule='e0')
  g1 = _one(ident, arm='GTp', rule='e1')
  if g0.detail != 'recompilation bit-identical' or int(g0.identical) != int(g0.units):
    raise SystemExit(f'{PYV}: rule e0 for GTp reads {g0.value}; the text states that it holds (300 of 300)')
  if g1.reading != FU28_READ_L4 or f'GTp: **{FU28_READ_L4}**' not in rep:
    raise SystemExit(f'{PYV}: GTp reads {g1.reading}; the text states "{FU28_READ_L4}"')
  bg = _one(bound, arm='GTp')
  if int(bg.targets_with_a_change) != 0 or int(bg.n_targets) != 60:
    raise SystemExit(f'{PYV}: GTp changed {bg.targets_with_a_change} of {bg.n_targets} targets; the text states 0 of 60')
  a0 = _one(ident, arm='ATp', rule='e0')
  a1 = _one(ident, arm='ATp', rule='e1')
  a_read = a1.value != 'not run'
  a_ran = a_read or fu28_atp_complete(main_dir)
  if not a_read and 'ATp: **ATp: not run**' not in rep:
    raise SystemExit(f'{PYV}: report.md does not list ATp as not run')
  if a_read and f'ATp: **{a1.reading}**' not in rep:
    raise SystemExit(f'{PYV}: report.md does not state the reading of ATp, {a1.reading}')
  if a_read and (not a1.reading.startswith(FU28_REPORT_A100) or
                 not any(l.startswith('| 2026-12-12 | Follow-up 28 (label `pyv`), analysis of GTp and ATp') and
                         FU28_ROW_A100 in l for l in text(main_dir, PLAN).splitlines())):
    raise SystemExit(f'{PYV}: ATp reads {a1.reading}, or the analysis row of 2026-12-12 does not attribute the change to '
                     'the Python install of the day; the text states that attribution')
  # ISC version of 2026-12-08, second round: part B of follow-up 22 moved before any of its runs (deviation row of
  # 2026-12-08), so the reading of ATp waits for part B ("it moves with part B"). Rule e4 ("Without ATd r1, ATp is
  # reported without a reading, because it has no reference") applies only if part B is not run; PART_B_ABANDONED
  # turns that branch on, after a row of section 10 records that part B will not run.
  part_b_ran = _one(read(main_dir, f'{TDT}/identity.csv'), condition='ATd r2 against ATd r1').value != 'not run'
  no_ref = a_ran and not a_read and not part_b_ran and PART_B_ABANDONED

  def targets(b):
    return f'{int(b.targets_with_a_change)} of {int(b.n_targets)} (bound {pc(b.upper_bound_95_one_sided)}%)'   # ISC S22

  rows = [{'Arm': 'L4 Triton deterministic', 'Reference recompiled (rule 0)': f'{int(g0.identical)} of {int(g0.units)}',
           'Identical to the reference': f'{int(g1.identical)} of {int(g1.units)}',
           'Top-1 flip': _rate0(_one(con, contrast='PY(GTd)', statistic='flip_top1')),
           'Targets with a change': targets(bg), 'Reading': g1.reading}]
  if a_read:
    ba = _one(bound, arm='ATp')
    rows.append({'Arm': 'A100 Triton deterministic',
                 'Reference recompiled (rule 0)': (f'{int(a0.identical)} of {int(a0.units)}' if a0.value != 'not run'
                                                   else 'not run (part B)'),
                 'Identical to the reference': (f'{int(a1.identical)} of {int(a1.units)}' if int(a1.units) else 'none'),
                 'Top-1 flip': _rate0(_one(con, contrast='PY(ATd)', statistic='flip_top1')),
                 'Targets with a change': targets(ba), 'Reading': FU28_READ_A100})
  elif no_ref:
    rows.append({'Arm': 'A100 Triton deterministic', 'Reference recompiled (rule 0)': 'did not run (part B)',
                 'Identical to the reference': 'no reference', 'Top-1 flip': 'no reference',
                 'Targets with a change': 'no reference',
                 'Reading': 'no reading, because the A100 arm has no reference (part B of Follow-up 22 did not run)'})
  else:
    w = FU28_NOT_READ if a_ran else 'not run'
    rows.append({'Arm': 'A100 Triton deterministic', 'Reference recompiled (rule 0)': 'not run yet (part B)',
                 'Identical to the reference': w, 'Top-1 flip': w, 'Targets with a change': w,
                 'Reading': (f'{FU28_NOT_READ}: the reading waits for part B of Follow-up 22' if a_ran else 'not run')})
  others = [_one(con, contrast='PY(GTd)', statistic=k) for k in ('flip_success', 'flip_matters')]
  if any(float(r.estimate) != 0.0 or float(r.ci_high) != 0.0 for r in others):
    raise SystemExit(f'{PYV}: PY(GTd) success or matters is not 0; the note states 0 of 300')
  bif = _one(con, contrast='PY(GTd)', statistic='bit_identical_fraction')
  if float(bif.estimate) != 1.0:
    raise SystemExit(f'{PYV}: PY(GTd) bit-identical fraction {bif.estimate}; the note states every sample')
  pg = py[py.condition == 'GTp']
  pd_ = py[py.condition == 'GTd']
  if {(r.uv, r.cpython, int(r.cpython_build)) for r in pg.itertuples()} != {('0.13.0', '3.12.15', 20261009)} or \
     {(r.uv, r.cpython, int(r.cpython_build)) for r in pd_.itertuples()} != {('0.13.12', '3.12.16', 20261201)} or \
     set(pg.pi_exclude_newer) != {'2026-12-03T17:00:00Z'}:
    raise SystemExit(f'{PYV}: python.csv does not hold the installs the note states')
  c = _one(cost, new='GTp', reference='GTd', bucket='all')
  notes = ['Each arm repeats the Triton deterministic arm of Follow-up 22 with Python 3.12.15. Rule 0 requires two '
           'identical reference runs. Identical means that all compared files match. Rates are in %, with 95% intervals. Bound is the exact one-sided 95% '
           'bound over targets.']
  if no_ref:
    notes.append('The A100 arm pinned uv 0.13.1 and ran on 5 December 2026. Part B of Follow-up 22 would have run the '
                 'A100 reference, and it did not run. By the registered rule, the A100 arm is reported without a reading, '
                 'because the A100 arm has no reference.')
  elif not a_read and a_ran:
    pass     # ISC round 4: the A100 status is in the table row, and the moved dates and the placeholder are in the text
  df = pd.DataFrame(rows)
  write_table(out, 'TS_fu28', df, 'Follow-up 28: the Python patch release on the GPUs', ROLE_FU28, notes=notes,
              colspec='llllll')
  head = (f'L4: {int(g1.identical)} of {int(g1.units)} identical to the reference; targets with a change '
          f'{int(bg.targets_with_a_change)} of {int(bg.n_targets)} (bound {pc(bg.upper_bound_95_one_sided)}%)')   # ISC S22
  reading = f'L4: {g1.reading}'
  if a_read:
    ba = _one(bound, arm='ATp')
    head += (f'; A100: {int(a1.identical)} of {int(a1.units)} identical, targets with a change '
             f'{int(ba.targets_with_a_change)} of {int(ba.n_targets)} (bound {pc(ba.upper_bound_95_one_sided)}%)')
    reading += f'; A100: {FU28_READ_A100}'
  elif no_ref:     # rule e4 in the record's words (row of 2026-12-04), and the reason for the missing reference
    reading += ('; A100: ran, reported without a reading, because the A100 arm has no reference (part B of '
                'Follow-up 22 did not run)')
  elif a_ran:
    reading += f'; A100: run, {FU28_NOT_READ} (waits for part B of Follow-up 22)'
  else:
    reading += '; A100: not run'
  FU28_ROWS['28'] = ('28', 'Python 3.12.15 in place of 3.12.16, with the deterministic flag and Triton attention on '
                     'the L4 and on the A100', '60, 5', head, reading)


# (follow-up, label, start of the completion row in section 10, the spend as that row prints it, the cap)
# ISC round 7 of 2026-12-12: the spend of follow-up 22 is that of parts A and B, as the completion row of part B
# (2026-12-12) prints it ("follow-up 22 cost 183.19 USD in all, against the cap of 290"; part A 38.60, part B 144.59)
FU22_27_SPEND = [('22', 'tdt', '| 2026-12-12 | Follow-up 22 (label `tdt`), part B complete', '183.19', '290'),
                 ('23', 'feh', '| 2026-12-04 | Follow-up 23 (label `feh`), complete', '0.87', '10'),
                 ('24', 'trf', '| 2026-12-04 | Follow-up 24 (label `trf`), complete', '38.42', '85'),
                 ('25', 'rch', '| 2026-12-04 | Follow-up 25 (label `rch`), complete', '45.14', '125'),
                 ('26', 'rcc', '| 2026-12-04 | Follow-up 26 (label `rcc`), complete', '58.25', '105'),
                 ('27', 'rco', '| 2026-12-04 | Follow-up 27 (label `rco`), complete', '32.77', '95')]
FU22_27_TOTAL = '214.07'   # follow-ups 22 to 27 together before part B, by the budget rule (completion row of follow-up 27)
FU22_PART_B = '144.59'     # part B of follow-up 22, by the budget rule (completion row of part B, 2026-12-12)


def fu22_27_runs(out, main_dir):
  """Sessions, processes, and recorded spend of follow-ups 22 to 27, which ran after the data freeze: sessions from
  each scripts/analysis_runs/<label>/sessions.txt, processes from check 1 of each analysis, and the spend as each
  completion row of section 10 prints it."""
  plan = text(main_dir, PLAN).splitlines()
  folders = {'tdt': TDT, 'feh': FEH, 'trf': TRF, 'rch': RCH, 'rcc': RCC, 'rco': RCO}
  rows = []
  for fu, lab, title, usd, cap in FU22_27_SPEND:
    line = [l for l in plan if l.startswith(title)]
    want = f'follow-up 22 cost {usd} USD in all, against the cap of {cap}' if fu == '22' else f'{usd} USD against the cap of {cap}'
    if len(line) != 1 or want not in line[0]:
      raise SystemExit(f'{PLAN}: the completion row of follow-up {fu} does not print {usd} USD against the cap of {cap}')
    ses = [s for s in text(main_dir, f'scripts/analysis_runs/{lab}/sessions.txt').splitlines()
           if s.strip() and not s.startswith('#')]
    chk = read(main_dir, f'{folders[lab]}/checks.csv')
    if lab == 'feh':
      procs, units = 0, f'{int(json.loads(text(main_dir, f"{FEH}/decision.json"))["units"])} (target, seed), input preparation'
    else:
      c1 = chk[chk.check.str.startswith('1 every process')]
      ns = [re.match(r'(\d+)/(\d+) exit 0', v).groups() for v in c1.value]
      if any(a != b for a, b in ns):
        raise SystemExit(f'{folders[lab]}: a process did not exit 0')
      procs = sum(int(a) for a, _ in ns)
      units = ''
    rows.append({'FU': fu, 'Label': lab, 'Sessions': len(ses), 'AlphaFold 3 processes': procs,
                 'Spend (USD)': usd, 'Cap (USD)': cap, 'Note': units})
  tot = round(sum(float(r['Spend (USD)']) for r in rows), 2)
  last = [l for l in plan if l.startswith('| 2026-12-04 | Follow-up 27 (label `rco`), complete')][0]
  if f'Follow-ups 22 to 27 together cost {FU22_27_TOTAL} USD by the rule' not in last:
    raise SystemExit(f'{PLAN}: the completion row of follow-up 27 does not print {FU22_27_TOTAL} USD')
  # ISC round 7 of 2026-12-12: no row of section 10 prints the spend of follow-ups 22 to 27 after part B, so the total is
  # the recorded total before part B plus the recorded spend of part B, and the note says so
  pb = [l for l in plan if l.startswith(FU22_27_SPEND[0][2])][0]
  if f'Part B cost {FU22_PART_B} USD for' not in pb:
    raise SystemExit(f'{PLAN}: the completion row of part B does not print {FU22_PART_B} USD')
  both = f'{float(FU22_27_TOTAL) + float(FU22_PART_B):.2f}'
  rows.append({'FU': '22 to 27', 'Label': '', 'Sessions': sum(r['Sessions'] for r in rows),
               'AlphaFold 3 processes': sum(r['AlphaFold 3 processes'] for r in rows),
               'Spend (USD)': both, 'Cap (USD)': '',
               'Note': f'{FU22_27_TOTAL} plus part B {FU22_PART_B}; rounded rows sum to {tot:.2f}'})
  smoke = [l for l in plan if l.startswith('| 2026-12-03 | Follow-ups 22 to 27 (labels `tdt`, `feh`, `trf`, `rch`, `rcc`, '
                                            '`rco`), smoke tests')]
  if len(smoke) != 1 or '0.34 USD in all' not in smoke[0]:
    raise SystemExit(f'{PLAN}: the smoke-test row does not print 0.34 USD in all')
  rows.append(fu28_runs_row(main_dir, plan))
  rows += fu29_33_runs_rows(main_dir, plan)     # ISC round 9 of 2026-12-19: follow-ups 29 to 33 and their total
  df = pd.DataFrame(rows)
  write_table(out, 'TS_fu22_27_runs', df.drop(columns=['Label']), 'Follow-ups 22 to 33: sessions, processes, and spend',
              ROLE_FU2227,
              notes=['Sessions are the complete sessions that each analysis read or that each completion row lists. '
                     'Spend prices each session from VM start to deletion at list price. Spend leaves out smoke tests, '
                     'except for Follow-up 31. ' + EMPTY_NOTE],   # ISC round 13 of 2026-12-19 (note 15)
              colspec='rrrrrl')
  return df


# Follow-up 28: (arm, title of its completion row in section 10, the arm's spend as that row prints it); the spend of
# the follow-up in all and the cap, as the completion row of ATp prints them
FU28_SPEND = [('L4', '| 2026-12-05 | Follow-up 28 (label `pyv`), GTp complete, ATp not launched yet.', '19.11'),
              ('A100', '| 2026-12-06 | Follow-up 28 (label `pyv`), ATp complete.', '73.10')]
FU28_TOTAL, FU28_CAP = '92.20', '145'
FU28_SESSIONS, FU28_PROCESSES = 16, 600


def fu28_runs_row(main_dir, plan):
  """The row of follow-up 28 in the runs table: sessions from scripts/analysis_runs/pyv/sessions.txt, processes and
  spend as the completion rows of section 10 print them (the analysis of 2026-12-05 read the L4 arm only)."""
  for arm, title, usd in FU28_SPEND:
    line = [l for l in plan if l.startswith(title)]
    if len(line) != 1 or (f'{usd} USD for' not in line[0] and f'ATp {usd} USD for' not in line[0]):
      raise SystemExit(f'{PLAN}: the completion row of the {arm} arm of follow-up 28 does not print {usd} USD')
  last = [l for l in plan if l.startswith(FU28_SPEND[-1][1])][0]
  if f'follow-up 28 {FU28_TOTAL} USD in all, against the cap of {FU28_CAP}' not in last or \
     f'({FU28_SESSIONS} sessions, {FU28_PROCESSES} processes' not in last or 'every process exit 0' not in last:
    raise SystemExit(f'{PLAN}: the completion row of ATp does not print {FU28_SESSIONS} sessions, {FU28_PROCESSES} '
                     f'processes, every process exit 0, and {FU28_TOTAL} USD against the cap of {FU28_CAP}')
  ses = [s for s in text(main_dir, 'scripts/analysis_runs/pyv/sessions.txt').splitlines()
         if s.strip() and not s.startswith('#')]
  if len(ses) != FU28_SESSIONS:
    raise SystemExit(f'scripts/analysis_runs/pyv/sessions.txt lists {len(ses)} sessions, not {FU28_SESSIONS}')
  arms = sum(float(u) for _, _, u in FU28_SPEND)
  return {'FU': '28', 'Label': 'pyv', 'Sessions': len(ses), 'AlphaFold 3 processes': FU28_PROCESSES,
          'Spend (USD)': FU28_TOTAL, 'Cap (USD)': FU28_CAP,
          'Note': f'L4 {FU28_SPEND[0][2]}, A100 {FU28_SPEND[1][2]}; sum of the rounded arms {arms:.2f}'}


# ---------------------------------------------------------------------------------------------------------------------
# Follow-ups 29 to 33 (ISC round 9 of 2026-12-19; labels pyh, rcd, cch, f32c, mlf). Section 10 rows of 2026-12-18:
# specifications, one OSF addendum for the five follow-ups registered before their runs, implementations, launches,
# completions, analyses, the corrections of analysis/rcn.py and of check 4a (follow-ups 30 and 32), and the corrected
# count of follow-up 33. One supplementary table each, one row each in the follow-ups table (FU29_33_ROWS, filled by the
# table functions) and in the runs table (fu29_33_runs_rows). Until branch fu29-33 is merged, the plan rows and the
# session lists are not in the main checkout; the table functions read only the analysis outputs, and the runs rows read
# the plan and the session lists when the main checkout holds them (README notes the constants otherwise).
ROLE_FU2933 = ('follow-ups 29 to 33 (outside the pre-registered study; specified after the results were read; one OSF '
               'addendum registered before their runs; run after the data freeze of 2026-12-17)')
ROLE_FU33 = ROLE_FU2933[:-1] + '; a descriptive measurement outside every contrast)'
FU29_33_ROWS = {}


# Follow-up 29 (label pyh): the Python patch release with the deterministic flag and xla attention on the H100 (Hdp
# against Hd r1) and on the A100 (Adp against Ad r1); rules e0, e1, and e5 of its specification row.
PYH = f'{AN}/pyh_20261218'
# (arm, reference arm of follow-up 14, name in the paper, contrast, machine type of the reference arm)
FU29_ARMS = [('Hdp', 'Hd', 'H100 deterministic', 'PY(Hd)', 'a3-highgpu-1g'),
             ('Adp', 'Ad', 'A100 deterministic', 'PY(Ad)', 'a2-ultragpu-1g')]
# rule e1 as report.md labels it, and as the paper prints it ("The paper writes the A100 sentence with `xla` attention,
# as rule 1 says", analysis row of 2026-12-18)
FU29_REPORT = {'Hdp': 'the Python patch release did not change the output on the H100',
               'Adp': 'the Python patch release did not change the output on the A100'}
FU29_READ = {'Hdp': FU29_REPORT['Hdp'], 'Adp': FU29_REPORT['Adp'] + ' with xla attention'}
FU29_STANDS = 'Follow-up 28\'s reading stands'     # item (5) of the analysis row: "The reading of follow-up 28 stands"
# the Python install of each condition as the supplement states it (python.csv; checks 4b and 4c): uv, CPython, build
FU29_PYTHON = {'Hdp': ('0.13.8', '3.12.15', 20261021), 'Adp': ('0.13.8', '3.12.15', 20261021),
               'Hd': ('0.13.8', '3.12.16', 20261110), 'Ad': ('0.13.8', '3.12.16', 20261110)}
FU29_EXCLUDE_NEWER = '2026-11-13T12:00:00Z'
# the cost ratios the supplement prints (median over r1 processes, all buckets, cost.csv to 3 significant digits)
FU29_COST = {'Hdp': ('1.02', '0.991'), 'Adp': ('0.989', '1')}
FU29_STATS = ('flip_top1', 'flip_success', 'flip_matters')


def fu29_table(out, main_dir):
  """Follow-up 29 (label pyh): the Python patch release (CPython 3.12.15 against 3.12.16, with the uv release of the
  reference) with the deterministic flag and xla attention, read by the registered rules e0 and e1 on the H100 (Hdp
  against Hd r1) and on the A100 (Adp against Ad r1). Stops if a check fails or a value differs from the analysis row."""
  ident = read(main_dir, f'{PYH}/identity.csv')
  con = read(main_dir, f'{PYH}/contrasts.csv')
  bound = read(main_dir, f'{PYH}/bound.csv')
  cost = read(main_dir, f'{PYH}/cost.csv')
  py = read(main_dir, f'{PYH}/python.csv')
  chk = read(main_dir, f'{PYH}/checks.csv')
  rep = text(main_dir, f'{PYH}/report.md')
  if 'Completeness: 30 of 30 planned (condition, repetition, seed) cells complete.' not in rep:
    raise SystemExit(f'{PYH}: report.md does not print 30 of 30 complete cells')
  bad = chk[~chk.detail.str.startswith(('pass', 'reported'))]
  if len(bad):
    raise SystemExit(f'{PYH}: checks that do not pass: {list(bad.check)}')
  c4d = chk[chk.check.str.startswith('4d ')]
  if len(c4d) != 2 or set(c4d.detail) != {'reported, differs in python: 3.12.15 (reference 3.12.16)'}:
    raise SystemExit(f'{PYH}: check 4d lists a difference other than Python; the text states Python only')
  for cond, want in FU29_PYTHON.items():
    p = py[py.condition == cond]
    if len(p) != 5 or {(r.uv, r.cpython, int(r.cpython_build)) for r in p.itertuples()} != {want}:
      raise SystemExit(f'{PYH}: python.csv does not hold the install of {cond} that the text states')
    if cond.endswith('p') and set(p.pi_exclude_newer) != {FU29_EXCLUDE_NEWER}:
      raise SystemExit(f'{PYH}: python.csv does not hold the upload time {FU29_EXCLUDE_NEWER} for {cond}')
  rows, heads, reads = [], [], []
  for arm, ref, name, contrast, mt in FU29_ARMS:
    e0, e1 = _one(ident, arm=arm, rule='e0'), _one(ident, arm=arm, rule='e1')
    if e0.detail != 'recompilation bit-identical' or (int(e0.identical), int(e0.units)) != (50, 50):
      raise SystemExit(f'{PYH}: rule e0 for {arm} reads {e0.value}; the text states that it holds (50 of 50)')
    if e1.reading != FU29_REPORT[arm] or f'{arm}: **{FU29_REPORT[arm]}**' not in rep or \
       (int(e1.identical), int(e1.units)) != (50, 50):
      raise SystemExit(f'{PYH}: {arm} reads "{e1.reading}" ({e1.value}); the text states "{FU29_REPORT[arm]}", 50 of 50')
    b = _one(bound, arm=arm)
    if (int(b.n_targets), int(b.targets_with_a_change)) != (10, 0) or pc(b.upper_bound_95_one_sided) != pc(ub0(10)):
      raise SystemExit(f'{PYH}: {arm} changed {b.targets_with_a_change} of {b.n_targets} targets; the text states 0 of '
                       f'10 and the bound {pc(ub0(10))}%')
    st = {s: _one(con, contrast=contrast, statistic=s) for s in FU29_STATS + ('bit_identical_fraction',)}
    bif = st['bit_identical_fraction']
    if any(float(st[s].estimate) != 0.0 or float(st[s].ci_high) != 0.0 for s in FU29_STATS) or \
       float(bif.ci_low) != 1.0 or int(bif.n) != 250:
      raise SystemExit(f'{PYH}: {contrast} has a flip or a sample that is not bit-identical; the text states none')
    c = _one(cost, new=arm, reference=ref, bucket='all')
    if (f'{float(c.wall_ratio):.3g}', f'{float(c.compile_ratio):.3g}') != FU29_COST[arm] or \
       float(c.compiled_memory_ratio) != 1.0:
      raise SystemExit(f'{PYH}: the cost ratios of {arm} differ from the text ({FU29_COST[arm]}, memory 1)')
    if _one(chk, check="2b the machine type is the reference arm's", condition=arm).value != mt:
      raise SystemExit(f'{PYH}: {arm} did not run on {mt}')
    tg = f'{int(b.targets_with_a_change)} of {int(b.n_targets)} (bound {pc(b.upper_bound_95_one_sided)}%)'
    rows.append({'Arm': name, 'Reference recompiled (rule 0)': f'{int(e0.identical)} of {int(e0.units)}',
                 'Identical to the reference': f'{int(e1.identical)} of {int(e1.units)}',
                 'Top-1 flip': _rate0(st['flip_top1']), 'Targets with a change': tg, 'Reading': FU29_READ[arm]})
    gpu = name.split()[0]
    heads.append(f'{gpu}: {int(e1.identical)} of {int(e1.units)} identical to the reference, targets with a change {tg}')
    reads.append(f'{gpu}: {FU29_READ[arm]}')
  notes = ['Each arm repeats the deterministic arm of Follow-up 14 (xla attention) with Python 3.12.15 and the '
           'reference\'s uv release. Rule 0 requires two identical reference runs. Identical means that all compared '
           'files match. Bound is the exact one-sided 95% bound over targets.']
  write_table(out, 'TS_fu29', pd.DataFrame(rows), 'Follow-up 29: the Python patch release on the H100 and on the A100 '
              'with xla attention', ROLE_FU2933, notes=notes, colspec='llllll')
  FU29_33_ROWS['29'] = ('29', 'Python 3.12.15 in place of 3.12.16, with the same uv release, the deterministic flag, and '
                        'xla attention on the H100 and on the A100', '10, 5', '; '.join(heads),
                        '; '.join(reads) + f'; {FU29_STANDS}')


# Follow-up 30 (label rcd): float32 recompilation of the H100 at the default precision on new VMs. The folder without a
# suffix is the analysis of record: rcd_20261218_stopped_check2b and rcd_20261218_check4a_v1 are superseded first runs
# (rows of the two corrections of 2026-12-18).
RCD = f'{AN}/rcd_20261218'
RCD_REPORT_SHA = '3d5731f8f06f195731257c603fd51e47d4f7172fe56a7447b8756f5c7e2edf2a'   # the analysis row of 2026-12-18
# rule e3: follow-up 17's rule on the recomputed D_T and the registered reading, per statistic, as the analysis row of
# 2026-12-18 prints them ("The two readings differ, and the registered reading stands")
FU30_READ = {'flip_top1': ('reduced', 'not reduced'), 'flip_success': ('not reduced', 'not reduced'),
             'flip_matters': ('not reduced', 'not reduced')}
FU30_IDENTICAL = (18, 300)       # rule e1: (target, seed) identical, of 300 (analysis row of 2026-12-18)
FU30_MAIN_OUTPUT = (4, 1)        # main output differs on 4 of 60 targets, its success on 1 (analysis row)


def fu30_dt(main_dir):
  """D_T of (Hfd,Afd) per statistic from follow-up 30's d_t.csv, with the readings of rule e3 checked against the
  analysis row, and the registered value checked against follow-up 17's part_b.csv (copied, not recomputed)."""
  dt_ = read(main_dir, f'{RCD}/d_t.csv')
  pb = read(main_dir, f'{DTP}/part_b.csv')
  out = {}
  for k, _ in STAT3:
    r = _one(dt_, statistic=k)
    if (r.reading_recomputed, r.registered_reading) != FU30_READ[k] or bool(r.same_reading) != (k != 'flip_top1'):
      raise SystemExit(f'{RCD}: D_T {k} reads {r.reading_recomputed} (recomputed) and {r.registered_reading} '
                       f'(registered); the text states {FU30_READ[k]}')
    reg = _one(pb, comparison='D_T of HW(Hfd,Afd)', statistic=k)
    if (abs(float(reg.estimate) - float(r.registered_estimate)) > 1e-9 or reg.reading != r.registered_reading or
        abs(float(reg.ci_low) - float(r.registered_ci_low)) > 1e-9 or
        abs(float(reg.ci_high) - float(r.registered_ci_high)) > 1e-9):
      raise SystemExit(f'{RCD}: the registered D_T {k} differs from {DTP}/part_b.csv')
    out[k] = (r, pd.Series({'estimate': r.registered_estimate, 'ci_low': r.registered_ci_low,
                            'ci_high': r.registered_ci_high}))
  return out


def fu30_table(out, main_dir):
  """Follow-up 30 (label rcd): recompilation of the H100 float32 arm at the default precision on new VMs (rule e1), D_T
  of the H100 and the A100 with this recompilation measured beside the registered value with it set to 0 (rules e2 and
  e3, descriptive: the registered reading of follow-up 17 stands), and follow-up 21's X(G) and X(A) (rule e4)."""
  rep = text(main_dir, f'{RCD}/report.md')
  if SOURCES[f'{RCD}/report.md'] != RCD_REPORT_SHA:
    raise SystemExit(f'{RCD}/report.md is not the report that the analysis row of 2026-12-18 names')
  chk = read(main_dir, f'{RCD}/checks.csv')
  bad = [r.check for r in chk.itertuples()
         if r.detail != 'pass' and not (r.check.startswith('4c ') and
                                        r.detail == 'reported: uv 0.13.9, CPython 3.12.16 (build 20261110)')]
  c1 = _one(chk, check='1 every process exits 0 or its failure is recorded')
  if bad or len(chk) != 9 or not c1.value.startswith('300/300 exit 0'):
    raise SystemExit(f'{RCD}: checks {bad or len(chk)}; the text states that every check passed and 300 of 300 exit 0')
  ident = _one(read(main_dir, f'{RCD}/identity.csv'), condition='Hfd r2 against Hfd r1')
  if (int(ident.identical), int(ident.units)) != FU30_IDENTICAL or not ident.reading.startswith('not bit-identical'):
    raise SystemExit(f'{RCD}: rule e1 reads {ident.value}; the text states 18 of 300 identical, not bit-identical')
  if '**not bit-identical: 282 of 300 (target, seed) differ or lack files' not in rep:
    raise SystemExit(f'{RCD}/report.md does not state the reading of rule e1')
  b = _one(read(main_dir, f'{RCD}/bound.csv'), n_targets=60)
  if int(b.targets_with_a_change) != 60:
    raise SystemExit(f'{RCD}: {b.targets_with_a_change} of 60 targets changed; the text states 60 of 60')
  mo = _one(read(main_dir, f'{RCD}/main_output.csv'), condition='Hfd')
  if (int(mo.main_output_differs), int(mo.success_differs)) != FU30_MAIN_OUTPUT:
    raise SystemExit(f'{RCD}: main output differs on {mo.main_output_differs}, success on {mo.success_differs}')
  rates = read(main_dir, f'{RCD}/rates.csv')
  extra = read(main_dir, f'{RCD}/extra.csv')
  reg = read(main_dir, f'{RCD}/registered.csv')
  for p in ('G', 'A'):
    xs = reg[reg.comparison == f'X({p}) = RC_new({p}) minus RC_same({p})']
    if len(xs) != 3 or set(xs.reading) != {'not distinguishable'}:
      raise SystemExit(f'{RCD}: X({p}) as copied from follow-up 21 does not read not distinguishable')
  if 'The registered reading stands.' not in rep:
    raise SystemExit(f'{RCD}/report.md does not state that the registered reading stands')
  dts = fu30_dt(main_dir)
  rows = [{'Contrast': '\\GROUP Recompilation, float32 trunk at the default precision (rates, %)'}]
  rows.append({'Contrast': 'Recompile, H100 (new VMs, Follow-up 30)',
               **{l: _rate0(_one(rates, contrast='RC(Hfd)', statistic=k)) for k, l in STAT3}})
  rows.append({'Contrast': 'Recompile, L4 (same VM, Follow-up 17)',
               **{l: _rate0(_one(reg, contrast='RC(Gfd)', statistic=k)) for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP Differences, float32 trunk at the default precision (points)'})
  for q, lab in (('RC(Hfd) minus RC(Gfd)', 'Recompile, H100 minus recompile, L4'),
                 ('HW(Hfd,Afd) minus RC(Hfd)', 'H100 vs A100 minus recompile, H100')):
    rows.append({'Contrast': lab, **{l: diff_ci(_one(extra, quantity=q, statistic=k)) for k, l in STAT3}})
  rows.append({'Contrast': 'D_T, H100 vs A100, recompile H100 measured',
               **{l: diff_ci(dts[k][0]) for k, l in STAT3}})
  rows.append({'Contrast': '\\INDENT reading (descriptive)', **{l: FU30_READ[k][0] for k, l in STAT3}})
  rows.append({'Contrast': 'D_T, H100 vs A100, recompile H100 set to 0 (registered)',
               **{l: diff_ci(dts[k][1]) for k, l in STAT3}})
  rows.append({'Contrast': '\\INDENT reading (registered, stands)', **{l: FU30_READ[k][1] for k, l in STAT3}})
  rows.append({'Contrast': '\\GROUP Recompile on a new VM minus on the same VM (Follow-up 21, points)'})
  for p, name in (('G', 'L4'), ('A', 'A100')):
    rows.append({'Contrast': f'New VM minus same VM, {name}',
                 **{l: diff_ci(_one(reg, comparison=f'X({p}) = RC_new({p}) minus RC_same({p})', statistic=k))
                    for k, l in STAT3}})
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3]).fillna('')
  write_table(out, 'TS_fu30', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 30: float32 recompilation on the H100 at the default precision', ROLE_FU2933,
              notes=['Rates (%) and differences (points) have 95% intervals over 60 targets with seeds 1 to 5. The '
                     'rule of Follow-up 17 reads D_T as reduced when the interval lies below 0 points.'],
              colspec='llll', tex_df=df)
  r = _one(rates, contrast='RC(Hfd)', statistic='flip_top1')
  FU29_33_ROWS['30'] = ('30', 'H100 float32 at the default precision of Follow-up 17 recompiled on new VMs', '60, 5',
                        f'recompile H100 float32 at the default precision {rate_ci(r)}, {FU30_IDENTICAL[0]} of '
                        f'{FU30_IDENTICAL[1]} identical; D_T of H100 vs A100 with this recompilation '
                        f'{diff_ci(dts["flip_top1"][0])}, registered with recompilation set to 0 '
                        f'{diff_ci(dts["flip_top1"][1])}',
                        'not bit-identical; the recomputed D_T reads reduced and the registered D_T not reduced, and the '
                        'registered reading stands; success and flips that matter not reduced')


# Follow-up 31 (label cch): part A, the option --jax_compilation_cache_dir alone, without
# JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none (Ga, Gda); part B, a cache shared between VMs, with the option and the
# variable (Gb1 and Gdb1 write on one VM, Gb2 and Gdb2 read on a new VM). Not in the freeze of follow-ups 29, 30, 32,
# and 33 (its own freeze, row of 2026-12-18).
CCH = f'{AN}/cch_20261218'
FU31_READ_A = 'the option alone does not load the executable the fresh run saved'   # item e (1), the registered words
FU31_READ_B = 'a cache shared between VMs loads'                                      # item e (3), the registered words
FU31_STANDS = 'the registered warm-rerun result stands'                               # analysis row of 2026-12-18
FU31_ARMS = [('Ga', 'A', 'L4, option alone'), ('Gda', 'A', 'L4 deterministic, option alone'),
             ('Gb1', 'B', 'L4, writing VM'), ('Gb2', 'B', 'L4, reading VM'),
             ('Gdb1', 'B', 'L4 deterministic, writing VM'), ('Gdb2', 'B', 'L4 deterministic, reading VM')]
FU31_READING = {'Gb2', 'Gdb2'}
# the medians (s) that the supplement prints, one decimal: compile warm, compile first, wall warm, wall first
FU31_TEXT = {'Ga': ('59.0', '63.1', '220.4', '224.2'), 'Gda': ('77.0', '76.8', '241.7', '241.3'),
             'Gb2': ('7.1', '63.6', '167.5', '224.0'), 'Gdb2': ('7.1', '76.7', '172.7', '242.4')}
FU31_PYTHON = 'python: 3.12.16 (main study 3.12.15)'


def fu31_table(out, main_dir):
  """Follow-up 31 (label cch): check 2 of section 6 in its registered order (2a, 2b, then bit-identity only where 2b
  holds) per arm, the readings of item e in the registered words, and the median compile and wall seconds of the warm
  reruns against their first runs (for a reading VM, the first runs of its writing VM)."""
  s = read(main_dir, f'{CCH}/summary.csv')
  chk = read(main_dir, f'{CCH}/checks.csv')
  rep = text(main_dir, f'{CCH}/report.md')
  if list(s.arm) != [a for a, _, _ in FU31_ARMS]:
    raise SystemExit(f'{CCH}: arms {list(s.arm)}; the table expects {[a for a, _, _ in FU31_ARMS]}')
  if _one(chk, check='1 every process exits 0 or its failure is recorded').value != '100/100 exit 0':
    raise SystemExit(f'{CCH}: check 1 is not 100/100 exit 0; the text states that all 100 processes exited 0')
  bad = chk[~chk.detail.str.startswith('pass') & ~chk.detail.str.startswith('reported: ')]
  if len(bad):
    raise SystemExit(f'{CCH}: checks that neither pass nor are reported: {list(bad.check)}')
  stack = chk[chk.check == '4 stack against the main study']
  if len(stack) != 6 or any([p.split(':')[0] for p in d[len('reported: '):].split('; ')] != ['image', 'python'] or
                            not d.endswith(FU31_PYTHON) for d in stack.detail):
    raise SystemExit(f'{CCH}: check 4 reports other differences than the image and Python 3.12.16; the text states '
                     'these two only')
  rows = []
  for arm, part, label in FU31_ARMS:
    r = _one(s, arm=arm)
    if int(r.targets) != 10 or int(r.pass_2a) != 10:
      raise SystemExit(f'{CCH}: {arm} has {r.pass_2a} of {r.targets} targets passing 2a; the text states 10 of 10')
    if part == 'A':
      if (int(r.pass_2b), int(r.bit_identical_where_2b), int(r.identical_without_2b_descriptive)) != (0, 0, 10) or \
         f'- {arm}: {FU31_READ_A} (0/10 targets pass 2b).' not in rep:
        raise SystemExit(f'{CCH}: {arm} does not read "{FU31_READ_A}" with 0 of 10 passing 2b and 10 of 10 '
                         'identical outside the registered order, as the text states')
      ident, reading = 'not read', FU31_READ_A
    else:
      if (int(r.pass_2b), int(r.bit_identical_where_2b)) != (10, 10):
        raise SystemExit(f'{CCH}: {arm} has {r.pass_2b} passing 2b and {r.bit_identical_where_2b} bit-identical; '
                         'the text states 10 of 10')
      if arm in FU31_READING:
        if f'- {arm}: {FU31_READ_B} (10/10 targets pass 2b on the reading VM)' not in rep:
          raise SystemExit(f'{CCH}: report.md does not read "{FU31_READ_B}" for {arm}')
        reading = FU31_READ_B
      else:
        if f'- {arm} (the registered design on the writing VM): 10/10 pass 2a, 10/10 pass 2b, 10/10 bit-identical' \
           not in rep:
          raise SystemExit(f'{CCH}: report.md does not give {arm} as the registered design with 10/10 throughout')
        reading = 'none (main-study design)'
      ident = f'{int(r.bit_identical_where_2b)} of 10'
    med = tuple(f'{float(r[k]):.1f}' for k in ('median_warm_compile_s', 'median_source_compile_s',
                                                'median_warm_wall_s', 'median_source_wall_s'))
    if arm in FU31_TEXT and med != FU31_TEXT[arm]:
      raise SystemExit(f'{CCH}: {arm} medians {med}; the supplement prints {FU31_TEXT[arm]}')
    rows.append({'Arm and cache': label,
                 'First run compiled (2a)': f'{int(r.pass_2a)} of 10' + (' (writing VM)' if arm in FU31_READING else ''),
                 'Warm rerun loaded (2b)': f'{int(r.pass_2b)} of 10',
                 'Identical to the first run': ident,
                 'Compile, warm / first (s)': f'{med[0]} / {med[1]}',
                 'Wall, warm / first (s)': f'{med[2]} / {med[3]}',
                 'Reading': reading})
  df = pd.DataFrame(rows)
  # ISC round 14 of 2026-12-20 (note 14 of Lorenzo, item 9): "none" means elsewhere that nothing changed, so the cell of
  # the writing VMs, which have no registered reading, prints "main-study design"; the CSV twin keeps the words above
  tdf = df.assign(Reading=df.Reading.replace({'none (main-study design)': 'main-study design'}))
  write_table(out, 'TS_fu31', df, 'Follow-up 31: the compilation cache without the environment variable and between VMs',
              ROLE_FU2933, tex_df=tdf,
              notes=['Part A set the option alone. Part B set the option and the variable, and its reading VMs loaded '
                     'the caches of its writing VMs. Identity is read only where 2b holds. Times are medians over the '
                     '10 pilot targets with seed 1.'],
              colspec='lllllll')
  a, b = s[s.arm.isin(['Ga', 'Gda'])], s[s.arm.isin(FU31_READING)]
  FU29_33_ROWS['31'] = ('31', 'compilation cache: AlphaFold 3\'s option alone, without the harness\'s environment variable '
                        '(part A), and a cache shared between VMs (part B), on the L4 and the L4 deterministic arms',
                        '10, 1',
                        f'part A, warm reruns that loaded the saved model: {int(a.pass_2b.max())} of 10 targets on each '
                        f'arm; part B, reading VM: {int(b.pass_2b.min())} of 10 on each arm, all identical to the first '
                        'run on the writing VM',     # fu31_table stopped above unless 10 of 10 are bit-identical
                        f'part A: {FU31_READ_A}; part B: {FU31_READ_B}; {FU31_STANDS}')
  return df


# Follow-up 32 (label f32c): the float32 trunk on the Xeon CPU. The folder without a suffix is the run after the
# correction of check 4a; f32c_20261218_check4a_v1 is superseded.
F32C = f'{AN}/f32c_20261218'
FU32_GENERALITY = ('the float32 trunk at the highest matmul precision makes the Xeon CPU agree with every accelerator '
                   'of the study')     # rule e2, the registered words (report.md and the analysis row of 2026-12-18)
FU32_NAMES = {'V5f': 'v5e float32', 'V6f': 'v6e float32', 'Gf': 'L4 float32', 'Af': 'A100 float32',
              'Hf': 'H100 float32', 'GTf': 'L4 Triton float32', 'Cf': 'Xeon float32'}
FU32_BF16 = {'V5': 'v5e', 'V6': 'v6e', 'G': 'L4'}


def fu32_table(out, main_dir):
  """Follow-up 32 (label f32c): the Xeon float32 arm against the five float32 accelerator arms (primary, rule e1) and
  the L4 Triton float32 arm (secondary), the generality reading (rule e2), and the descriptive F(C) and HW(Pf,Cf)
  minus HW(P,C). The values the supplement's text states are checked here."""
  ag = read(main_dir, f'{F32C}/agree.csv')
  con = read(main_dir, f'{F32C}/contrasts.csv')
  minus = read(main_dir, f'{F32C}/minus_bf16.csv')
  chk = read(main_dir, f'{F32C}/checks.csv')
  comp = read(main_dir, f'{F32C}/completeness.csv')
  cnt = read(main_dir, f'{F32C}/counts.csv')
  cost = read(main_dir, f'{F32C}/cost.csv')
  mem = read(main_dir, f'{F32C}/memory.csv')
  mo = read(main_dir, f'{F32C}/main_output.csv')
  suc = read(main_dir, f'{F32C}/success.csv')
  rep = text(main_dir, f'{F32C}/report.md')
  # checks (item c) and completeness, as the text states them
  c1 = chk[chk.check.str.startswith('1 every process')].iloc[0]
  c4 = chk[chk.check.str.startswith('4a ')].iloc[0]
  if not c1.value.startswith('120/120 exit 0') or c4.value != '120/120 processes' or c4.detail != 'pass' or \
     set(chk[chk.check.str.match(r'^(1|2|2b|4a) ')].detail) != {'pass'}:
    raise SystemExit(f'{F32C}: checks 1, 2, 2b, and 4a do not all pass with 120 of 120 processes')
  if len(comp) != 14 or set(comp.status) != {'complete'} or set(cnt.pairs_used) != {120} or \
     cnt[['excluded_only_a', 'excluded_only_b']].to_numpy().any():
    raise SystemExit(f'{F32C}: not 14 of 14 complete cells and 120 (target, seed) in every contrast')
  # rules e1 and e2
  if len(ag) != 6 or set(ag.reading) != {'agree'} or set(ag.threshold) != {0.05} or set(ag.n) != {120} or \
     sorted(ag.role) != ['primary'] * 5 + ['secondary']:
    raise SystemExit(f'{F32C}: readings {set(ag.reading)}; the text states that the five primary pairs and the '
                     'secondary pair agree')
  if f'Generality (rule e2): {FU32_GENERALITY} (all 5 primary pairs agree)' not in rep:
    raise SystemExit(f'{F32C}: report.md does not write the generality sentence of rule e2')
  rows = []
  for role, head in (('primary', 'Primary pairs, top-1 rule (rates, %)'),
                     ('secondary', 'Secondary pair, top-1 rule (rates, %)')):
    rows.append({'Contrast': f'\\GROUP {head}'})
    for r in ag[ag.role == role].itertuples():
      a, b = re.fullmatch(r'HW\((\w+),(\w+)\)', r.pair).groups()
      g = {k: _one(con, contrast=r.pair, statistic=k) for k, _ in STAT3}
      if (pc(g['flip_top1'].estimate), pc(g['flip_top1'].ci_high)) != (pc(r.flip_top1), pc(r.ci_high)):
        raise SystemExit(f'{F32C}: {r.pair}: agree.csv and contrasts.csv differ')
      rows.append({'Contrast': f'{FU32_NAMES[a]} vs {FU32_NAMES[b]}', **{l: _rate0(g[k]) for k, l in STAT3},
                   'Reading': r.reading})
  if any(float(_one(con, contrast=p, statistic=k).ci_high) != 0.0 for p in ag.pair
         for k in ('flip_success', 'flip_matters')):
    raise SystemExit(f'{F32C}: a success flip or a flip that matters in a pair; the text states 0 of 120 in every pair')
  if set(con[(con.statistic == 'bit_identical_fraction') & con.contrast.isin(list(ag.pair) + ['F(C)'])].estimate) != {0.0}:
    raise SystemExit(f'{F32C}: a bit-identical sample; the text states that no sample kept identical coordinates')
  rows.append({'Contrast': '\\GROUP Descriptive'})
  f = {k: _one(con, contrast='F(C)', statistic=k) for k, _ in STAT3}
  rows.append({'Contrast': 'Xeon vs Xeon float32 (rates, %)', **{l: rate_ci(f[k]) for k, l in STAT3},
               'Reading': 'descriptive'})
  if len(minus) != 3 * len(FU32_BF16):
    raise SystemExit(f'{F32C}: minus_bf16.csv has {len(minus)} rows; the text names the v5e, the v6e, and the L4')
  for p, name in FU32_BF16.items():
    g = {k: _one(minus, comparison=f'HW({p}f,Cf) minus HW({p},C)', statistic=k) for k, _ in STAT3}
    rows.append({'Contrast': f'{name} float32 vs Xeon float32 minus {name} vs Xeon (points)',
                 **{l: diff_ci(g[k]) for k, l in STAT3}, 'Reading': 'descriptive'})
  # main output, success, memory, and cost, as the text states them
  m = {r.sides: (int(r.main_output_differs), int(r.success_differs)) for r in mo.itertuples()}
  if m != {f'Cf r1 against {c} r1': (int(c == 'V5f'), 0) for c in ('V5f', 'Af', 'Hf', 'V6f', 'Gf', 'GTf')}:
    raise SystemExit(f'{F32C}: main output {m}; the text states 1 of 60 targets against the v5e float32 arm, 0 '
                     'against the others, and no change of success')
  sa = suc[suc.targets == 'all targets of the run']
  if len(sa) != 7 or {rate_ci(pd.Series({'estimate': r.top1_success_rate, 'ci_low': r.ci_low, 'ci_high': r.ci_high}))
                      for r in sa.itertuples()} != {'71.7 [61.6, 81.7]'}:
    raise SystemExit(f'{F32C}: the per-seed success rates differ; the text states 71.7 [61.6, 81.7] on all seven arms')
  if f'{mem.max_rss_gib_max.max():.1f}' != '29.8' or int(mem.out_of_memory.sum()) != 0 or \
     [f'{x:.3g}' for x in mem.sort_values('bucket').max_rss_gib_median] != ['9.16', '13.2', '19.6', '28.3']:
    raise SystemExit(f'{F32C}: memory.csv does not hold the max RSS the text states')
  c = _one(cost, new='Cf', reference='C', bucket='all')
  pb = cost[(cost.new == 'Cf') & (cost.bucket != 'all')].sort_values('bucket', key=lambda b: b.astype(int))
  if sig3(c.wall_ratio) != '1.05' or [sig3(x) for x in pb.wall_ratio] != ['0.954', '1.05', '1.06', '1.07'] or \
     f'{c.compiled_memory_ratio:.2f}' != '1.00':
    raise SystemExit(f'{F32C}: cost.csv does not hold the ratios the text states')
  df = pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3] + ['Reading']).fillna('')
  write_table(out, 'TS_fu32', df[~df.Contrast.str.startswith('\\GROUP')].reset_index(drop=True),
              'Follow-up 32: the float32 trunk on the Xeon', ROLE_FU2933,
              notes=['Rates are in % over 120 predictions on 60 targets with seeds 1 and 2, and differences are in '
                     'points. A pair agrees when the upper limit of its top-1 interval lies below 5%. Bound is the exact one-sided 95% '
                     'bound over targets.'],
              colspec='lllll', tex_df=df)
  v5 = _one(con, contrast='HW(V5f,Cf)', statistic='flip_top1')
  zero = {_rate0(_one(con, contrast=f'HW({p},Cf)', statistic='flip_top1')) for p in ('V6f', 'Gf', 'Af', 'Hf', 'GTf')}
  if len(zero) != 1:
    raise SystemExit(f'{F32C}: the five pairs without a top-1 flip print {zero}; the follow-ups table prints one value')
  FU29_33_ROWS['32'] = ('32', 'float32 trunk at the highest matrix-product precision on the Xeon', '60, 2',
                        f'v5e float32 vs Xeon float32 {rate_ci(v5)}; v6e, L4, A100, H100, and L4 Triton float32 vs '
                        f'Xeon float32 {zero.pop()} each',
                        'agree (the five primary pairs of this follow-up and the L4 Triton float32 pair); the float32 '
                        'trunk at the highest '
                        'matrix-product precision makes the Xeon agree with every accelerator of the study')
  # rule e2 in the record's words, with "matrix-product" for "matmul" and "the Xeon" for "the Xeon CPU" (the paper's
  # terms; ISC round 8 of 2026-12-17: the platform reads Xeon in every table)


# Follow-up 33 (label mlf): the memory limit per chip (M7) with the float32 trunk, 7D5C padded with --buckets, one size
# per VM. The values the analysis row of 2026-12-18 prints are constants here, checked against the analysis outputs.
MLF = f'{AN}/mlf_20261218'
# arm -> (reader name, its bfloat16 arm in the measurements of 2026-10-14 and 2026-11-10, largest completed size,
# stopping size, memory the error names (GiB), compiled peak plus arguments at the largest completed size (GiB), device
# limit (GiB), USD per structure at the largest completed size), as the analysis row of 2026-12-18 prints them
FU33_ARMS = {'V5f': ('v5e float32', 'V5', 1536, 2048, '24.24', '15.35', '15.75', '0.345'),
             'V6f': ('v6e float32', 'V6', 2048, 2560, '36.21', '25.34', '31.24', '0.736'),
             'Gf': ('L4 float32', 'G', 2048, 2560, '25.15', '18.89', '20.93', '1.449'),
             'GTf': ('L4 Triton float32', 'GT', 2048, 2560, '22.70', '18.79', '20.93', '0.987'),
             'Af': ('A100 float32', 'A', 4096, 4608, '83.33', '61.21', '75.29', '17.351'),
             'Hf': ('H100 float32', 'H', 4096, 4608, '83.33', '61.21', '75.22', '17.639')}
FU33_PLANNED = {'V5f': 3, 'V6f': 4, 'Gf': 5, 'GTf': 5, 'Af': 9, 'Hf': 9}   # sizes per arm, 35 in all (item b of the row)
FU33_COMPLETED, FU33_OOM = 25, 10        # the count of the correction row of 2026-12-18 (not 27 and 8)


def fu33_table(out, main_dir):
  """Follow-up 33 (label mlf): the memory limit per chip (M7) with the float32 trunk at the highest matrix-product
  precision, 7D5C padded with --buckets, one size per VM. Per arm, the largest completed size and the stopping size with
  its cause and the memory the error names (item e1 of the specification row, in its words), beside the bfloat16 arm of
  the measurements of 2026-10-14 and 2026-11-10 as Table III prints it."""
  sm = read(main_dir, f'{MLF}/summary.csv')
  pr = read(main_dir, f'{MLF}/processes.csv')
  rep = text(main_dir, f'{MLF}/report.md')
  if '35 of 35 planned (arm, size) run.' not in rep:
    raise SystemExit(f'{MLF}/report.md does not report 35 of 35 planned (arm, size) run')
  if list(sm.arm) != list(FU33_ARMS):
    raise SystemExit(f'{MLF}/summary.csv: arms {list(sm.arm)}, expected {list(FU33_ARMS)}')
  new = pr[pr.source == 'memlimit']     # the 35 processes of follow-up 33; the 1024 rows come from follow-ups 13, 14, 24
  per_arm = new.groupby('arm').size().to_dict()
  if per_arm != FU33_PLANNED or new.duplicated(['arm', 'size']).any():
    raise SystemExit(f'{MLF}/processes.csv: sizes per arm {per_arm}, expected {FU33_PLANNED}, one process each')
  done = new[new.exit_code == 0]
  oom = new[(new.exit_code == 1) & (new.failure == 'oom')]
  if (len(done), len(oom)) != (FU33_COMPLETED, FU33_OOM) or len(done) + len(oom) != len(new):
    raise SystemExit(f'{MLF}/processes.csv: {len(done)} exit 0 and {len(oom)} out of memory of {len(new)}; the text '
                     f'states {FU33_COMPLETED} and {FU33_OOM}, and no other failure')
  for arm, g in new.groupby('arm'):
    ok, bad = g[g.exit_code == 0]['size'], g[g.exit_code != 0]['size']
    if len(ok) and len(bad) and ok.max() > bad.min():
      raise SystemExit(f'{MLF}: {arm} completed {ok.max()} above the failed size {bad.min()}; the text states that no '
                       'size completed above a failed size')
  ah = memlimit_ah_summary(main_dir)
  if ah is None:
    raise SystemExit('TS_fu33: the bfloat16 column needs the memory-limit analysis on the A100 and the H100')
  bf = pd.concat([read(main_dir, f'{AN}/memlimit_20261014/summary.csv'), ah], ignore_index=True)
  rows = []
  for r in sm.itertuples():
    name, code, big, stop, err, peak, lim, usd = FU33_ARMS[r.arm]
    gpu = pd.isna(r.error_available_gib)     # the TPU errors name the memory required and available, GPU errors the allocation
    got = (int(r.largest_completed_size), int(r.stopping_size), f'{r.error_required_gib:.2f}',
           f'{r.largest_completed_peak_plus_args_gib:.2f}', f'{r.device_limit_gib:.2f}',
           f'{r.largest_completed_usd_per_structure:.3f}')
    if r.cause != 'oom' or got != (big, stop, err, peak, lim, usd):
      raise SystemExit(f'{MLF}/summary.csv: {r.arm} reads {r.cause} {got}; the analysis row of 2026-12-18 prints '
                       f'{(big, stop, err, peak, lim, usd)}')
    if not gpu and f'{r.error_available_gib:.2f}' != lim:
      raise SystemExit(f'{MLF}/summary.csv: the error of {r.arm} names {r.error_available_gib} GiB available, not the '
                       f'device limit {lim}')
    rows.append({'Arm': name, 'Largest completed (tokens)': str(big), 'Stopping size (tokens)': str(stop),
                 'Memory in the error (GiB)': f'allocation of {err} failed' if gpu else f'{err} required',
                 'Compiled peak + arguments at largest completed (GiB)': peak, 'Device limit (GiB)': lim,
                 'Wall at largest completed (s)': f'{r.largest_completed_wall_s:.0f}',
                 'USD per structure at largest completed': usd, **bf16_sizes(bf[bf.arm == code], code)})
  df = pd.DataFrame(rows)
  # ISC round 10 of 2026-12-19: the bfloat16 sizes of Table III in two columns named as the float32 ones, with "not
  # reached" where no size failed (the A100 and the H100 completed every size up to 5120 tokens)
  write_table(out, 'TS_fu33', df, 'Follow-up 33: the memory limit with the float32 trunk', ROLE_FU33,
              notes=['Each arm stopped out of device memory. TPU errors give the memory required, and GPU errors give '
                     # ISC round 32 of 2026-12-22: the double count on every arm, the TPUs included
                     'the failed allocation. The compiled peak already includes the arguments. Costs use '
                     'on-demand list prices. The last two columns give the bfloat16 sizes.'],
              colspec='lrrlrrrrrr')
  FU29_33_ROWS['33'] = ('33', 'memory limit with the float32 trunk on six arms, 7D5C padded to larger sizes', '1, 1',
                        'largest completed size, tokens: ' + ', '.join(
                            f'{FU33_ARMS[a][0]} {FU33_ARMS[a][2]}' for a in FU33_ARMS),
                        'descriptive; stopping size, out of memory, in the same order: ' +
                        ', '.join(str(FU33_ARMS[a][3]) for a in FU33_ARMS) + ' tokens')
  return df


# The runs table: (follow-up, label, start of its completion row in section 10, the words of that row on the spend, the
# spend, the cap, the parts and processes that its session check prints). Spend by scripts/monitor/fu29_33_budget.py
# spent <label>; follow-up 31 counts its two smoke parts, which stand in its parts file (rows of 2026-12-18).
FU29_33_SPEND = [
    ('29', 'pyh', '| 2026-12-18 | Follow-up 29 (label `pyh`), complete.', 'Follow-up 29 cost 23.47 USD', '23.47', '80',
     10, 100),
    ('30', 'rcd', '| 2026-12-18 | Follow-up 30 (label `rcd`), complete.', 'Follow-up 30 cost 69.33 USD', '69.33', '140',
     8, 300),
    ('31', 'cch', '| 2026-12-18 | Follow-up 31 (label `cch`), complete.',
     'Follow-up 31 cost 13.11 USD, smoke parts included', '13.11', '30', 6, 100),
    ('32', 'f32c', '| 2026-12-18 | Follow-up 32 (label `f32c`), complete.', 'Follow-up 32 cost 71.52 USD', '71.52',
     '325', 120, 120),
    ('33', 'mlf', '| 2026-12-18 | Memory limit with the float32 trunk (M7, label `mlf`, follow-up 33), complete.',
     'Follow-up 33 cost 115.42 USD', '115.42', '310', 35, 35)]
FU29_33_TOTAL = '292.85'
FU29_33_TOTAL_TEXT = ('Follow-ups 29 to 33 cost 292.85 USD in all by the same script (pyh 23.47, rcd 69.33, cch 13.11, '
                      'f32c 71.52, mlf 115.42)')     # completion row of follow-up 31
# the completion row of follow-up 33 printed "27 completed and 8 stopped"; a row of the same day corrected it
FU33_COUNT = ('| 2026-12-18 | Memory limit with the float32 trunk (M7, label `mlf`, follow-up 33), correction of a count',
              f'The correct count is {FU33_COMPLETED} completed and {FU33_OOM} stopped')


def fu29_33_runs_rows(main_dir, plan):
  """The rows of follow-ups 29 to 33 in the runs table, and their total: sessions from
  scripts/analysis_runs/<label>/sessions.txt, processes from check 1 of each analysis (follow-up 33: its processes.csv,
  whose 10 out-of-memory stops are the measurement), and the spend and the cap as each completion row prints them,
  with the parts and processes of its session check. A main checkout without any of these rows and lists (branch
  fu29-33 not merged yet) gives the constants of the rows of 2026-12-18, and README.md says so."""
  folders = {'pyh': PYH, 'rcd': RCD, 'cch': CCH, 'f32c': F32C}
  have = [any(l.startswith(t[2]) for l in plan) for t in FU29_33_SPEND]
  lists = [(main_dir / f'scripts/analysis_runs/{t[1]}/sessions.txt').exists() for t in FU29_33_SPEND]
  if any(have) or any(lists):
    if not (all(have) and all(lists)):
      raise SystemExit(f'{PLAN} and scripts/analysis_runs/: completion rows of follow-ups 29 to 33 {have}, session lists '
                       f'{lists}; the runs table needs all or none')
    checked = True
  else:
    checked = False
    NOTES.append('TS_fu22_27_runs: the main checkout holds neither the section 10 rows of follow-ups 29 to 33 nor their '
                 'session lists (branch fu29-33); their sessions, spend, and caps are the constants of the rows of '
                 '2026-12-18, and their processes come from the analyses.')
  rows = []
  for fu, lab, title, said, usd, cap, nparts, nproc in FU29_33_SPEND:
    nses = nparts
    if checked:
      line = [l for l in plan if l.startswith(title)]
      if len(line) != 1 or said not in line[0] or f'and the cap of {cap} USD' not in line[0] or \
         f'{nparts} of {nparts} parts, {nproc} processes, 0 problems' not in line[0]:
        raise SystemExit(f'{PLAN}: the completion row of follow-up {fu} does not print {nparts} parts, {nproc} '
                         f'processes, {usd} USD and the cap of {cap} USD')
      ses = [s for s in text(main_dir, f'scripts/analysis_runs/{lab}/sessions.txt').splitlines()
             if s.strip() and not s.startswith('#')]
      if len(ses) != nparts:
        raise SystemExit(f'scripts/analysis_runs/{lab}/sessions.txt lists {len(ses)} sessions, not {nparts}')
      nses = len(ses)
    note = ''
    if lab == 'mlf':
      p = read(main_dir, f'{MLF}/processes.csv')
      p = p[p.source == 'memlimit']
      e0 = int((p.exit_code == 0).sum())
      oom = int(((p.exit_code == 1) & (p.failure == 'oom')).sum())
      if len(p) != nproc or e0 + oom != len(p) or (e0, oom) != (FU33_COMPLETED, FU33_OOM) or \
         p.session.nunique() != nses:
        raise SystemExit(f'{MLF}: {len(p)} processes in {p.session.nunique()} sessions, {e0} exit 0, {oom} '
                         f'out-of-memory stops; the corrected count of 2026-12-18 is {FU33_COMPLETED} and {FU33_OOM}')
      if checked:
        fix = [l for l in plan if l.startswith(FU33_COUNT[0])]
        if len(fix) != 1 or FU33_COUNT[1] not in fix[0] or \
           set(p.session.str.rsplit('/', n=1).str[-1]) != set(s.rsplit('/', 1)[-1] for s in ses):
          raise SystemExit(f'{PLAN}: the correction row of follow-up 33 does not print "{FU33_COUNT[1]}", or its '
                           'processes are not the sessions of scripts/analysis_runs/mlf/sessions.txt')
      procs, note = len(p), f'{e0} exit 0, {oom} out-of-memory stops'
    else:
      chk = read(main_dir, f'{folders[lab]}/checks.csv')
      c1 = chk[chk.check.str.startswith('1 every process')]
      ns = [re.match(r'(\d+)/(\d+) exit 0', v).groups() for v in c1.value]
      if any(x != y for x, y in ns):
        raise SystemExit(f'{folders[lab]}: a process did not exit 0')
      procs = sum(int(x) for x, _ in ns)
      if procs != nproc:
        raise SystemExit(f'{folders[lab]}: check 1 counts {procs} processes, the completion row {nproc}')
      if lab == 'cch':
        note = 'spend includes the two smoke parts'
    rows.append({'FU': fu, 'Label': lab, 'Sessions': nses, 'AlphaFold 3 processes': procs,
                 'Spend (USD)': usd, 'Cap (USD)': cap, 'Note': note})
  tot = round(sum(float(r['Spend (USD)']) for r in rows), 2)
  if f'{tot:.2f}' != FU29_33_TOTAL or (checked and FU29_33_TOTAL_TEXT not in
                                       [l for l in plan if l.startswith(FU29_33_SPEND[2][2])][0]):
    raise SystemExit(f'{PLAN}: the completion row of follow-up 31 does not print {FU29_33_TOTAL} USD for follow-ups 29 '
                     f'to 33, or the five rows sum to {tot:.2f}')
  rows.append({'FU': '29 to 33', 'Label': '', 'Sessions': sum(r['Sessions'] for r in rows),
               'AlphaFold 3 processes': sum(r['AlphaFold 3 processes'] for r in rows),
               'Spend (USD)': FU29_33_TOTAL, 'Cap (USD)': '',
               'Note': 'as the completion row of Follow-up 31 prints it'})
  return rows


FOREST_RANGES = []   # Fig. 1: top-1 min, max and success-flip min, max (%), for the text and its % src
SEEDS_FACTS = []     # Fig. 4: estimate min, max (points) and one target in points, for the text


def table_beyond(out, main_dir):
  """Main-text table of Results IV-D (IV-G until 2026-11-19): each follow-up pair's top-1 flip and its excess over recompilation."""
  def con(src):
    rel = f'{src}/contrasts/contrasts.csv' if src.endswith('primary_v2') else f'{src}/contrasts.csv'
    return read(main_dir, rel)
  def hw(src):
    rel = f'{src}/contrasts/hw_minus_rc.csv' if src.endswith('primary_v2') else f'{src}/hw_minus_rc.csv'
    return read(main_dir, rel)
  def rate(src, c, **kw):
    return rate_ci(pick(con(src), contrast=c, statistic='flip_top1', **kw))
  def ex(src, c, rc, **kw):
    return diff_ci(pick(hw(src), hardware=c, recompilation=rc, statistic='flip_top1', **kw))
  A, H, C, R, M, P = (f'{AN}/a100_20261018', f'{AN}/h100_20261104', f'{AN}/cpu60_20261018', f'{AN}/repl_20261106',
                      f'{AN}/msa_20261102', f'{AN}/ppi_20261015')
  # the post hoc L4 vs CPU excess on matched seeds 1 and 2 left this table's note on 2026-11-19 and came back with the
  # v2c of 2026-11-26 (T9/B2), which reversed reading-note items V11 and V14: the note prints it with "(post hoc)", and the
  # supplement's Follow-up 4 section prints it too; this guard holds both sentences (v2k, meta 1.4)
  cm = read(main_dir, f'{AN}/cpu_matched_20261114/matched.csv')
  cm = cm[(cm.pair == 'follow-up 4, 60 targets') & (cm.statistic == 'flip_top1')].iloc[0]
  if diff_ci(cm) != '+14.2 [7.5, 20.8]':
    raise SystemExit(f'cpu_matched: L4 vs Xeon excess on seeds 1 and 2 is {diff_ci(cm)}; the supplement (Follow-up 4) '
                     'prints +14.2 [7.5, 20.8]')
  sw = read(main_dir, f'{AN}/sw_20261102/comparisons.csv')
  sg = pick(sw, software='SW(G)', reference='RC(G)', statistic='flip_top1', targets='all 60')
  rcx = read(main_dir, f'{RCX}/contrasts.csv')
  gvg = read(main_dir, f'{RCX}/rc_gt_vs_g.csv').set_index('statistic')
  r15 = {c: rate_ci(pick(rcx, contrast=c, statistic='flip_top1')) for c in ('RC(GT)',)}
  # R121 (2026-11-16): the float32 recompilation rows of FU15 (A100, H100) left this table; Table IV (TIII_repro)
  # gives them in its float32 column
  # rows in numerical order of the follow-ups
  rows = [   # excess over the larger recompilation rate of the two platforms (a TPU's is 0)
      ('1', 'v6e vs L4, protein-protein', rate(P, 'HW(V6,G)'), ex(P, 'HW(V6,G)', 'RC(G)')),
      ('3', 'L4 vs A100', rate(A, 'HW(G,A)'), ex(A, 'HW(G,A)', 'RC(A)')),
      ('4', 'v5e vs Xeon', rate(C, 'HW(V5,C)'), '= rate'),
      ('4', 'v6e vs Xeon', rate(C, 'HW(V6,C)'), '= rate'),
      ('4', 'L4 vs Xeon', rate(C, 'HW(G,C)'), ex(C, 'HW(G,C)', 'RC(G)')),
      ('6', 'v6e vs L4, official inputs', rate(M, 'HW(V6o,Go)', targets='all 60'), ex(M, 'HW(V6o,Go)', 'RC(Go)', targets='all 60')),
      ('9', 'H100 vs A100', rate(H, 'HW(H,A)', targets='all 60'), ex(H, 'HW(H,A)', 'RC(A)', targets='all 60')),
      ('11', 'v5e vs v6e, new targets', rate(R, 'HW(V5,V6)', targets='all 72'), '= rate'),
      ('11', 'v6e vs L4, new targets', rate(R, 'HW(V6,G)', targets='all 72'), ex(R, 'HW(V6,G)', 'RC(G)', targets='all 72')),
      ('15', 'Recompile, L4 Triton', r15['RC(GT)'], diff_ci(gvg.loc['flip_top1'])),
  ]
  for c, rc in (('HW(G,A)', 'RC(G)'), ('HW(H,A)', 'RC(H)')):   # the larger reference is the one shown
    src = A if c == 'HW(G,A)' else H
    kw = {} if c == 'HW(G,A)' else {'targets': 'all 60'}
    if float(pick(hw(src), hardware=c, recompilation=rc, statistic='flip_top1', **kw).estimate) < \
       float(pick(hw(src), hardware=c, recompilation='RC(A)', statistic='flip_top1', **kw).estimate):
      raise SystemExit(f'Table of IV-D: for {c}, recompilation on the A100 is no longer the larger reference')
  # ISC round 4 of 2026-12-09 (layout E, from layout B): the table moved into the body (Results IV-D) and replaces the
  # follow-up narration there, so it gains the rows of Follow-up 10 (large inputs, 1025 to 1536 tokens), Follow-up 12
  # (both arms at the highest matrix-product precision), and Follow-up 18 (Triton attention on the GPUs), each against
  # the larger recompilation rate of the pair; the post hoc L4 vs CPU excess on seeds 1 and 2 (+14.2, the old note) is
  # an indented row under Follow-up 4 (cpu_matched_20261114/matched.csv, guarded above)
  L, P5 = f'{AN}/large_20261108', f'{AN}/prec5_20261107'
  rcl = {c: pick(con(L), contrast=c, statistic='flip_top1', group='large', targets='all') for c in ('RC(V5)', 'RC(V6)', 'RC(G)')}
  if float(rcl['RC(V5)'].estimate) != 0 or float(rcl['RC(V6)'].estimate) != 0:
    raise SystemExit('Table of IV-D: TPU recompilation in Follow-up 10 is no longer 0')
  rc12 = {c: pick(con(MAINV2), contrast=c, statistic='flip_top1') for c in ('RC(V6)', 'RC(G)')}
  if float(rc12['RC(V6)'].estimate) >= float(rc12['RC(G)'].estimate):
    raise SystemExit('Table of IV-D: for Follow-up 12, recompilation on the L4 is no longer the larger reference')
  tcon, tet = read(main_dir, f'{TRI}/contrasts.csv'), read(main_dir, f'{TRI}/e_t.csv')
  tdp = read(main_dir, f'{TRI}/default_pairs.csv')
  t_ht = _one(tet, comparison='HW(HT,AT) minus the larger of RC(HT) and RC(AT)', statistic='flip_top1')
  rc_t = {c: float(_one(tcon, contrast=c, statistic='flip_top1').estimate) for c in ('RC(HT)', 'RC(AT)')}
  if rc_t['RC(AT)'] <= float(pick(rcx, contrast='RC(GT)', statistic='flip_top1').estimate):
    raise SystemExit('Table of IV-D: for L4 Triton vs A100 Triton, recompilation on the A100 Triton is no longer the larger')
  t_ga = _one(tdp, pair='HW(GT,AT)', statistic='flip_top1')
  if t_ga.reference != 'RC(AT)':
    raise SystemExit(f'Table of IV-D: the L4 Triton vs A100 Triton reference is {t_ga.reference}')
  extra = [
      ('10', 'v5e vs v6e, large inputs', rate(L, 'HW(V5,V6)', group='large', targets='all'), '= rate'),
      ('10', 'v6e vs L4, large inputs', rate(L, 'HW(V6,G)', group='large', targets='all'),
       ex(L, 'HW(V6,G)', 'RC(G)', group='large', targets='all')),
      ('12', 'v6e highest vs L4 highest', rate(P5, 'HWh(V6,G)', targets='all 60', seeds='1 to 5'),
       ex(P5, 'HWh(V6,G)', 'RC(G)', targets='all 60', seeds='1 to 5')),
      ('18', 'H100 Triton vs A100 Triton', rate_ci(_one(tcon, contrast='HW(HT,AT)', statistic='flip_top1')), diff_ci(t_ht)),
      ('18', 'L4 Triton vs A100 Triton', rate_ci(_one(tcon, contrast='HW(GT,AT)', statistic='flip_top1')),
       f'{spc(t_ga.estimate)} [{pc(t_ga.ci_low)}, {pc(t_ga.ci_high)}]'),
  ]
  # ISC round 7 of 2026-12-12: part B of Follow-up 22 gives the same GPU pair with the deterministic flag; recompilation
  # with the flag was 0 of 300 on both arms (rule 1 on the L4 and on the A100), so the row is "= rate" by the note's rule
  tdc = read(main_dir, f'{TDT}/contrasts.csv')
  if any(float(_one(tdc, contrast=c, statistic='flip_top1').estimate) != 0.0 for c in ('RC(GTd)', 'RC(ATd)')):
    raise SystemExit(f'{TDT}: recompilation with the flag is not 0 on both GPUs; the row of Follow-up 22 prints "= rate"')
  extra.append(('22', 'L4 Triton vs A100 Triton, flag', rate_ci(_one(tdc, contrast='HW(GTd,ATd)', statistic='flip_top1')),
                '= rate'))
  cpu_row = [r for r in rows if r[0] == '4' and r[1] == 'L4 vs Xeon'][0]
  rows = sorted(rows + extra, key=lambda r: int(r[0]))     # stable: the order within a follow-up stays
  rows.insert(rows.index(cpu_row) + 1, ('', '\\INDENT reference seeds 1, 2 (post hoc)', cpu_row[2], diff_ci(cm)))
  # ISC round 4 of 2026-12-09 (P1, finding FLOW F19 on layout E): the indented row differs from its parent row by the seeds of the
  # reference (L4 recompilation on seeds 1 and 2), not by the seeds of the CPU, which ran seeds 1 and 2 in both rows
  rows = [(f, 'Recompile, L4 Triton' if f == '15' else lab, a, b) for f, lab, a, b in rows]
  order = [int(f) for f, *_ in rows if f]
  if order != sorted(order):
    raise SystemExit(f'Table of IV-D: follow-ups out of order {order}')
  # headers and labels of 2026-11-17, in words; Style round of 2026-11-19: FU and two-line headers, so the table
  # fits the column at \footnotesize without scaling (it printed at 80% before)
  df = pd.DataFrame(rows, columns=['Follow-up', 'Pair', 'Top-1 flip (%)', 'Beyond recompilation (points)'])
  # ISC round 4 of 2026-12-09 (layout E): the title of layout B, which says what the cells hold
  # ISC round 8 of 2026-12-17: title, header of the last column, and note say which rate is subtracted
  write_table(out, 'T_beyond', df, 'Top-1 Flips and Recompilation in the Follow-Ups', ROLE_FU,
              head=['FU & pair & top-1 flip & minus recompile \\\\', ' &  & (\\%) & (points) \\\\'],
              # options round of 2026-11-19 (Table III B): official inputs and FU15 are defined in Methods (III-D),
              # and the text below the table cites the supplementary table of every reading
              # reading notes of 2026-11-20 (43 words)
              # ISC round 4 of 2026-12-09: FU is defined in Methods (III-D); the FU15 sentence went into the row label;
              # the +14.2 of the post hoc matched seeds is the indented row
              # the decided sentences of the base note stay (FU, "= rate", the CPU pair, FU15)
              # layout E: the note is a legend of at most 40 words; FU is defined in Methods (III-D), the FU15 sentence
              # went into the row label ("Recompile, L4 Triton", after the rename of ISC round 7), and the CPU sentence keeps its reason
              # ISC round 4 of 2026-12-09 (P1, findings FLOW F05 and STY S5 on layout E): the reference of the CPU pairs and FU12, which
              # Results IV-D explained, is in the note, and the reason ``because the CPU ran once'' left (Method III-A says it)
              # second reading of round 4 (STY-01, NU2-3): ``a recompilation rate of 0'', and 43 words
              # ISC round 5 of 2026-12-09 (NU1-02): the FU15 row subtracts RC(G) of the main study (7.3 on seeds 1 to 5,
              # rcx_20261115/rc_gt_vs_g.csv), the smaller rate of its two arms, so FU15 joins the sentence of the CPU pairs
              # and FU12; the headers give the units, so the first sentence reads as in the appendix's Table VI (42 words)
              # ISC round 8 of 2026-12-17: ``measured'', because Follow-up 27 measured TPU recompilation with the
              # inputs of Follow-up 6 later (43 words)
              notes=['Brackets give 95% intervals over targets. The last column subtracts the pair\'s larger measured '
                     'recompilation rate, and "= rate" marks a rate of 0%. Xeon pairs, FU12, and FU15 subtract '
                     'main-study recompilation on seeds 1 to 5, unless a row names its seeds.'],
              colspec='rlll')


def table_e_summary(out, main_dir):
  """Supplementary table of exploratory analysis (e), formatted (replaces the unformatted T16b of paper_assets.py)."""
  e = read(main_dir, f'{EXPL}/e_summary.csv')
  rows = [{'Contrast': clab(r.contrast), 'Separated by PoseBusters': int(r.PoseBusters), 'Separated by RMSD': int(r.RMSD),
           'Flips that matter': int(r.flips_that_matter),
                      # ISC round 20 of 2026-12-20: the column is the median of abs(RMSD A - RMSD B) (analysis/exploratory.py)
           'Median absolute RMSD difference (\u00c5)':
               '' if pd.isna(r.median_rmsd_difference) else f'{float(r.median_rmsd_difference):.3f}'}
          for r in e.itertuples()]
  write_table(out, 'TS_e_summary', pd.DataFrame(rows), 'Exploratory (e): flips that matter, by the criterion that '
              'separates the two top-ranked samples', ROLE_EXPL, colspec='lrrrr',
              notes=['Separated by PoseBusters means that both top-ranked ligands lie within 2 \u00c5 of the '
                     'experimental pose and one fails PoseBusters. Separated by RMSD means that the two top-ranked '
                     'ligands lie on opposite sides of the 2 \u00c5 threshold. ' + EMPTY_NOTE])   # ISC round 13 of 2026-12-19 (note 15)


def table_repro(out, main_dir):
  """Table III of the main text (2026-11-14): the cost of reproducibility per platform.
  Three policies: the default bfloat16 arm, XLA's deterministic flag (GPUs only), and the float32 trunk at the highest
  precision. Residual top-1 flip (recompilation; between platforms), time and compiled memory against the default arm."""
  def flip(src, contrast, **kw):
    df = read(main_dir, src)
    m = df[(df.contrast == contrast) & (df.statistic == 'flip_top1')]
    for k, v in kw.items():
      m = m[m[k] == v]
    if len(m) != 1:
      raise SystemExit(f'Table III (reproducibility): {contrast} in {src}: {len(m)} rows')
    return m.iloc[0]
  mc, a100, h100 = f'{MAINV2}/contrasts/contrasts.csv', f'{AN}/a100_20261018/contrasts.csv', f'{AN}/h100_20261104/contrasts.csv'
  f13c, f13cost = f'{FU13_DIR}/f_contrasts.csv', f'{FU13_DIR}/f_cost.csv'
  f14c, f14cost, f14ag = f'{FU14}/contrasts.csv', f'{FU14}/cost.csv', f'{FU14}/agree.csv'
  cost13, cost14 = read(main_dir, f13cost), read(main_dir, f14cost)

  def ratio(cost, new, col, ref=None):
    m = cost[(cost.new == new) & (cost.bucket.astype(str) == 'all')]
    if ref is not None:
      m = m[m.reference == ref]
    if len(m) != 1:
      raise SystemExit(f'Table III (reproducibility): cost row {new}: {len(m)}')
    return f'{float(m.iloc[0][col]):.2f}'
  cs = read(main_dir, f'{MAINV2}/cost/cost_summary.csv')
  fr = cs[cs.cache == 'fresh']
  g = fr[fr.platform == 'G'].set_index('bucket').median_wall_s
  gd = fr[fr.platform == 'Gd'].set_index('bucket').median_wall_s
  rg = (gd / g).dropna()
  mem = read(main_dir, f'{MAINV2}/cost/memory.csv')
  mg = mem[mem.platform == 'G'].set_index('bucket').compiled_peak_gib
  mgd = mem[mem.platform == 'Gd'].set_index('bucket').compiled_peak_gib
  if not ((mgd / mg).dropna().round(3) == 1.0).all():
    raise SystemExit('Table III (reproducibility): the flag changed the compiled memory on the L4')
  for c in ('Ad', 'Hd'):
    m = cost14[(cost14.new == c) & (cost14.bucket.astype(str) == 'all')]
    if abs(float(m.iloc[0].compiled_memory_ratio) - 1.0) > 0.005:
      raise SystemExit(f'Table III (reproducibility): the flag changed the compiled memory on {c}')
  # ISC version of 2026-12-08 (item M53): the flag's time ratio over the GPUs and the buckets, as the note prints it
  pb = cost14[cost14.new.isin(['Ad', 'Hd']) & (cost14.bucket.astype(str) != 'all')]
  if (pb.compiled_memory_ratio.astype(float).sub(1.0).abs() > 0.005).any():
    raise SystemExit('Table III (reproducibility): the flag changed the compiled memory in a bucket')
  det_r = list(rg.values) + [float(x) for x in pb.wall_ratio]
  det_lo, det_hi = f'{min(det_r):.2f}', f'{max(det_r):.2f}'
  star = lambda r: pc(r.estimate) + '*'  # noqa: E731

  # ISC round 4 of 2026-12-09 (layout E): the flag time of the A100 and the H100 as a range over the token buckets, as
  # the L4 cell already is, so that the body's table shows the 1.03 to 1.27 that the text quotes (finding confirmed in the
  # readings of layouts A, B, and C); the cells are the per-bucket rows of Supplementary Table S99 (TS_fu14_cost)
  def bucket_range(c):
    v = pb[pb.new == c].wall_ratio.astype(float)
    if len(v) != 4:
      raise SystemExit(f'Table of the cost of reproducibility: {c} has {len(v)} buckets')
    return f'{v.min():.2f}--{v.max():.2f}'
  # 2026-12-17: n/a only where the measure does not apply (the flag exists on GPUs only, so the 10 pairs have no range
  # with the flag, and time and memory are ratios of one platform)
  NA = 'n/a'
  rows = [
      {'Platform': 'v5e', 'd_rc': pc(flip(mc, 'RC(V5)').estimate), 'x_rc': NA, 'x_t': NA,
       'f_rc': star(flip(f14c, 'RC(V5f)')), 'f_t': ratio(cost14, 'V5f', 'wall_ratio'),
       'f_m': ratio(cost14, 'V5f', 'compiled_memory_ratio')},
      {'Platform': 'v6e', 'd_rc': pc(flip(mc, 'RC(V6)').estimate), 'x_rc': NA, 'x_t': NA,
       'f_rc': star(flip(f13c, 'RC(V6f)')), 'f_t': ratio(cost13, 'V6f', 'wall_ratio'),
       'f_m': ratio(cost13, 'V6f', 'compiled_memory_ratio')},
      {'Platform': 'L4', 'd_rc': pc(flip(mc, 'RC(G)').estimate), 'x_rc': pc(flip(mc, 'RC(Gd)').estimate),
       'x_t': f'{rg.min():.2f}--{rg.max():.2f}', 'f_rc': pc(flip(f13c, 'RC(Gf)').estimate),
       'f_t': ratio(cost13, 'Gf', 'wall_ratio'), 'f_m': ratio(cost13, 'Gf', 'compiled_memory_ratio')},
      {'Platform': 'A100', 'd_rc': f"{pc(flip(a100, 'RC(A)').estimate)} ({star(flip(f14c, 'RC(A) pilot'))})", 'x_rc': star(flip(f14c, 'RC(Ad)')),
       'x_t': bucket_range('Ad') + '*', 'f_rc': pc(flip(f'{RCF}/contrasts.csv', 'RC(Af)', n=300).estimate), 'f_t': ratio(cost14, 'Af', 'wall_ratio'),
       'f_m': ratio(cost14, 'Af', 'compiled_memory_ratio')},
      {'Platform': 'H100', 'd_rc': f"{pc(flip(h100, 'RC(H)', n=300).estimate)} ({star(flip(f14c, 'RC(H) pilot'))})", 'x_rc': star(flip(f14c, 'RC(Hd)')),
       'x_t': bucket_range('Hd') + '*', 'f_rc': pc(flip(f'{RCF}/contrasts.csv', 'RC(Hf)', n=300).estimate), 'f_t': ratio(cost14, 'Hf', 'wall_ratio'),
       'f_m': ratio(cost14, 'Hf', 'compiled_memory_ratio')},
  ]
  prim = [flip(mc, 'HW(V5,V6)'), flip(mc, 'HW(V6,G)'), flip(h100, 'HW(H,A)', n=300), flip(a100, 'HW(G,A)')]
  ag = read(main_dir, f14ag)
  # v2k-v2m of 2026-11-27 (external reviewers, E6): the bfloat16 range over the same 10 pairs as the float32 range;
  # each bfloat16 rate is the float32 rate of follow-up 14 minus its "HW(Pf,Qf) minus HW(P,Q)" row of secondary.csv
  sec = read(main_dir, f'{FU14}/secondary.csv')
  sec = sec[(sec.statistic == 'flip_top1') & sec.comparison.str.contains(' minus HW\\(')]
  b16 = [float(flip(f14c, c.split(' minus ')[0]).estimate) - float(c_est) for c, c_est in zip(sec.comparison, sec.estimate)]
  if len(b16) != len(ag) or any(min(abs(x - float(q.estimate)) for x in b16) > 1e-9 for q in prim):
    raise SystemExit('Table IV: the 10 bfloat16 pairs no longer include the four pairs of Fig. 2(b)')
  # 'Between platforms' until 2026-11-17
  # ISC round 4 of 2026-12-09: the change of platform in two rows that need no legend, the primary pair v6e vs L4
  # (the flag column is the v6e against the L4 deterministic arm, the float32 column follow-up 13's pair) and the
  # range over the 10 pairs of the five accelerators (as before); the note no longer explains the last row
  v6g_f = flip(f13c, 'HW(V6f,Gf)')
  # ISC round 7 of 2026-12-12: Fig. 3 (the four pairs of Follow-ups 13 and 14 with both trunks) left the
  # body, because panel (b) of the appendix figure repeats it; its four pairs are rows of this table, in its order
  # (v5e vs v6e, v6e vs L4, H100 vs A100, L4 vs A100), with the bfloat16 rate of the main study or of Follow-ups 3 and 9
  # and the float32 rate of Follow-up 14 (Follow-up 13 for v6e vs L4)
  def pair_row(name, b, f32, x_rc, pilot=''):
    return {'Platform': name, 'd_rc': pc(b.estimate) + pilot, 'x_rc': x_rc, 'x_t': NA, 'f_rc': pc(f32.estimate),
            'f_t': NA, 'f_m': NA}
  # post hoc analysis detpairs (section 10 rows of 2026-12-17): both GPUs with the flag, and without it, on the 10 pilot
  # targets with seeds 1 to 5. The double dagger marks these values (ISC round 10 of 2026-12-19: the dagger of Fig. 1
  # marks an arm that ran once). Flips are symmetric, so HW(A,H) is the pair H100 vs A100
  def post_hoc(contrast):
    return pc(flip(f'{DETPAIRS}/rates.csv', contrast, n=50, n_targets=10).estimate) + '\u2021'
  rows.append(pair_row('v5e vs v6e', prim[0], flip(f14c, 'HW(V5f,V6f)'), x_rc=NA))
  rows.append(pair_row('v6e vs L4', prim[1], v6g_f, x_rc=pc(flip(mc, 'HW(V6,Gd)').estimate)))
  rows.append(pair_row('H100 vs A100', prim[2], flip(f14c, 'HW(Hf,Af)'), x_rc=post_hoc('HW(Ad,Hd)'),
                       pilot=f" ({post_hoc('HW(A,H)')})"))
  rows.append(pair_row('L4 vs A100', prim[3], flip(f14c, 'HW(Gf,Af)'), x_rc=post_hoc('HW(Gd,Ad)'),
                       pilot=f" ({post_hoc('HW(G,A)')})"))
  rows.append({'Platform': f'All {len(ag)} pairs', 'd_rc': f'{pc(min(b16))}--{pc(max(b16))}',
               'x_rc': NA, 'x_t': NA,
               'f_rc': f'{pc(ag.flip_top1.min())}--{pc(ag.flip_top1.max())}', 'f_t': NA, 'f_m': NA})
  df = pd.DataFrame(rows)
  if (df.astype(str).apply(lambda col: col.str.strip()) == '').any().any():   # R121: n/a, never an empty cell
    raise SystemExit('Table IV (reproducibility): an empty cell; write n/a where the measure does not apply')
  # two italic group labels, as in Table II
  tdf = pd.DataFrame([{'Platform': '\\GROUP Recompilation on one platform'}] + rows[:-5]
                     + [{'Platform': '\\GROUP Change of platform'}] + rows[-5:])
  tdf = empty_cells(tdf)    # ISC round 13 of 2026-12-19 (notes 1 and 10 of Lorenzo): the CSV keeps n/a (check above)
  if len(ag) != 10:
    raise SystemExit(f'Table IV note: {len(ag)} float32 pairs, the text of IV-C says all 10')
  # ISC round 31 of 2026-12-22 (reading notes, Table IV): "base" in two columns with no space between them. The first
  # holds the number, and the second holds the value in parentheses or the end of the range. The CSV keeps one column
  base_cells = tdf.d_rc.fillna('').str.extract(r'^([\d.]*)(?: (?=\())?(\(.+\)|--[\d.]+|)$')
  if base_cells.isna().any().any():
    raise SystemExit('Table IV: a cell of the column "base" is not a number, a number with parentheses, or a range')
  tdf['d_rc'] = base_cells[0]
  tdf.insert(tdf.columns.get_loc('d_rc') + 1, 'd_more', base_cells[1])
  write_table(out, 'TIII_repro', df, 'Flips, Time, and Memory With Each Mitigation', ROLE_FU14,
              # ISC round 31 of 2026-12-22 (reading notes, Table IV): numbers in line, heads centered over their
              # columns, and 9.6 pt before the float32 columns, where the asterisks of the flag times hang. The table
              # stays within the 252 pt column at 2.8 pt between columns (natural width 249.8 pt)
              colspec='lr@{}lcc@{\\hspace{9.6pt}}ccr', tex_df=tdf,
              align={'d_more': [pad_integers, lambda cells: [f'\\ {c}' if '(' in c else c for c in cells]],
                     'x_rc': [pad_integers, hang_marks], 'x_t': [hang_marks], 'f_rc': [hang_marks, hang_ranges]},
              # ISC round 19 of 2026-12-20: "base" as in Table I (the default attention on GPUs is Triton), and the
              # float32 trunk runs at the highest matrix-product precision
              head=[' & \\multicolumn{2}{c}{base} & \\multicolumn{2}{c}{deterministic flag} & '
                    '\\multicolumn{3}{c}{float32 trunk, highest} \\\\',
                    '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-8}',
                    'platform & \\multicolumn{2}{c}{flip (\\%)} & flip (\\%) & time & flip (\\%) & time & memory \\\\'],   # ISC round 4 of 2026-12-09: units in the heads
              # options round of 2026-11-19 (Table IV B): the flag's pair (21.0) is in Results (IV-D), the float32
              # range in IV-C, Follow-up 15 in IV-E
              # reading notes of 2026-11-20: five short sentences instead of the parenthesis with a semicolon
              # reading notes of 2026-11-23: the asterisk has its own sentence that names the symbol
              # ISC round 4 of 2026-12-09: the table is in the body (Table II); a note of four sentences that
              # describe the cells. Compiled memory is defined in Methods (III-B), the bound of 25.9% for 0 of 10
              # targets is in Methods (III-C), the flag's range of 1.03 to 1.27 over the GPUs and the input sizes and
              # the follow-ups of each row are in Results (IV-D and IV-E); the seeds of the pilot values (seed 1 on the
              # TPUs, seeds 1 to 5 on the GPUs) are in Supplementary Sections VII-M to VII-O
              # second pass of the same round: two lines; the ratios, the ranges, and the follow-ups of the rows and
              # columns moved into Results (IV-D and IV-E)
              # the asterisk keeps a sentence of its own, and the note explains n/a (decided)
              # ISC round 4 of 2026-12-09 (layout E): the note says what time and memory are (ratios to the default
              # arm) and that every flag time is a range over input sizes; the asterisk keeps its own sentence
              # second pass of layout E: 40 words, with the decided asterisk sentence and the n/a legend
              # second reading of round 4 (NU1-05, WR22): the TPU cells with an asterisk use seed 1, and the value in
              # parentheses is the default rate on the pilot targets; 42 words, so the n/a legend and the ``(*)'' left
              # ISC round 8 of 2026-12-17: the ranges of the flag times and of the last row are named apart
              # 2026-12-17: ``per-platform'' and ``GPU-only'' say why cells print n/a; the dagger marks the post hoc
              # analysis detpairs; 37 words
              # ISC round 10 of 2026-12-19: double daggers, because the dagger of Fig. 1 marks an arm that ran once; 38 words
              # 2026-12-21: "per-platform" again, and the double dagger as the sign itself, one word less; 43 words
              notes=['Top-1 flips cover 5 seeds of 60 targets. Asterisks (TPU seed 1) and ‡ (post hoc) mark 10 pilot '
                     'targets. Parentheses give pilot rates. Time and compiled memory are per-platform ratios to base medians. The '
                     # ISC round 13 of 2026-12-19 (notes 1 and 10 of Lorenzo): 41 words, 43 in the n/a version
                     'flag is GPU-only. ' + empty_note()])
  return df


DETPAIRS = f'{AN}/detpairs_20261217'
ROLE_DETPAIRS = ('post hoc analysis of frozen outputs (section 10, rows of 2026-12-17, label detpairs), outside the '
                 'pre-registered study; descriptive, without a reading rule')


def table_detpairs(out, main_dir):
  """Supplementary table: the three GPU pairs with the deterministic flag on both sides, and without it, on the 10 pilot
  targets with seeds 1 to 5 (label detpairs). A rate with no event prints its count and the bound over targets."""
  d = read(main_dir, f'{DETPAIRS}/rates.csv')
  if len(d) != 18 or set(d.n) != {50} or set(d.n_targets) != {10}:
    raise SystemExit(f'{DETPAIRS}: expected 6 contrasts, 3 statistics, 50 predictions, and 10 targets')
  def cell(r):
    if int(r.events) == 0:
      return f'0 of {int(r.n)} (bound {100 * float(r.upper_bound_95_one_sided_targets):.1f}%)'
    return rate_ci(r)
  rows, plain = [], []
  for flag, head, names in (
      ('with the flag', 'With the deterministic flag', {'HW(Ad,Hd)': 'H100 deterministic vs A100 deterministic',
       'HW(Gd,Ad)': 'L4 deterministic vs A100 deterministic', 'HW(Gd,Hd)': 'L4 deterministic vs H100 deterministic'}),
      ('default', 'Without the flag, same targets and seeds', {'HW(A,H)': 'H100 vs A100', 'HW(G,A)': 'L4 vs A100',
       'HW(G,H)': 'L4 vs H100'})):
    rows.append({'Contrast': f'\\GROUP {head}'})
    for c, lab in names.items():
      g = d[(d.flag == flag) & (d.contrast == c)].set_index('statistic')
      ev = {l: f'{int(g.loc[k, "events"])} ({int(g.loc[k, "targets_with_event"])})' for k, l in STAT3}
      rows += [{'Contrast': lab, **{l: cell(g.loc[k]) for k, l in STAT3}},
               {'Contrast': '\\INDENT events (targets)', **ev}]
      plain += [{'Flag': flag, 'Contrast': lab, 'Line': 'rate (%)', **{l: cell(g.loc[k]) for k, l in STAT3}},
                {'Flag': flag, 'Contrast': lab, 'Line': 'events (targets)', **ev}]
  write_table(out, 'TS_detpairs', pd.DataFrame(plain), 'GPU pairs with and without the deterministic flag (post hoc)',
              ROLE_DETPAIRS, colspec='llll', tex_df=pd.DataFrame(rows, columns=['Contrast'] + [l for _, l in STAT3]),
              notes=['Rates are in % of 50 predictions on 10 targets, with 95% intervals. Events gives the flips and, in '
                     'parentheses, the targets with a flip. The bound is the exact one-sided 95% bound on the '
                     'share of targets with a flip.'])

# ISC round 20 of 2026-12-20: the decision inputs of the repeated pilot. The row of the pilot decision
# (notes/analysis_plan.md, 2026-10-12) says that the supplementary material reports them as pilot figures; the
# supplement gives them as these tables. The tables copy the values of the decision folder, formatted, with no new
# analysis. ISC round 21 of 2026-12-21: every contrast of the folder (the secondary pairs, the
# highest-precision pairs, the settings, the warm reruns, and the seeds too), each pair also minus recompilation on its
# second arm where that arm has a second repetition (RC(Q), secondary), the M3 margins of all 7 arms, and a third table
# with the M3 margins of the comparisons with and without a top-1 flip (m3_at_flips.csv).
PILOT_DECISION = f'{AN}/pilot2_20261012/step2/decision'
ROLE_PILOT = ('repeated pilot (pre-registered, section 6 of the plan): decision inputs of the row of 2026-10-12, '
              'not findings')
# group heading, role of its rows in flip_rates.csv, contrasts (primary pairs in the order of Table II)
PILOT_GROUPS = (
    ('Recompilation alone', ('recompilation', 'recompilation, secondary arm'), ('RC(V5)', 'RC(V6)', 'RC(G)', 'RC(Gd)')),
    ('Primary pairs', ('primary pair',), ('HW(V5,V6)', 'HW(V6,G)', 'HW(G,C)')),
    ('Secondary pairs', ('secondary pair',), ('HW(V5,G)', 'HW(V5,C)', 'HW(V6,C)', 'HW(V6,Gd)', 'HW(Gd,C)')),
    ('Highest-precision contrasts', ('matched hardware (section 11)',), ('HWh(V6,G)', 'HWh(G,C)')),
    ('Precision and deterministic flag', ('precision (section 11)', 'deterministic ops (2026-10-11)'),
     ('PR(V6)', 'PR(G)', 'DET')),
    ('Warm reruns, seed 1 only', ('warm-cache check', 'warm-cache check, secondary arm'),
     ('W(V5)', 'W(V6)', 'W(G)', 'W(Gd)')),
    ('Seed 1 against seed 2', ('seed yardstick',), ('SD(V5)', 'SD(V6)', 'SD(G)', 'SD(C)')))
PILOT_SECOND_RUN = ('V5', 'V6', 'G', 'Gd')     # the pilot arms that ran r2
PILOT_ARMS = ('V5', 'V6', 'G', 'C', 'Gd', 'V6h', 'Gh')
# the Xeon has one precision, so the highest-precision pair of the L4 and the Xeon names it without "highest" (as T04)
PILOT_LABEL = {'HWh(G,C)': 'L4 highest vs Xeon'}


def m3_cell(x):
  """A ranking margin with three significant digits and without an exponent, as the relabeled margin tables print it."""
  x = float(x)
  if not x > 0:
    raise SystemExit(f'{PILOT_DECISION}: margin {x} is not positive')
  return f'{x:.{max(0, 2 - math.floor(math.log10(x)))}f}'


def table_pilot_decision(out, main_dir):
  """Supplementary tables TS_pilot_decision, TS_pilot_margins, and TS_pilot_flip_margins: the inputs of the pilot
  decision (Outcome A, row of 2026-10-12). The first gives the flip rates of every pilot contrast and, for each pair,
  the difference from recompilation on its first platform and, where the second arm has a second repetition, on that
  arm; the second gives the M3 margins of the first run of every arm; the third gives the smaller M3 margin of the two
  sides of each comparison, without and with a top-1 flip."""
  fl = read(main_dir, f'{PILOT_DECISION}/flip_rates.csv')
  hr = read(main_dir, f'{PILOT_DECISION}/hw_vs_rc.csv')
  m3 = read(main_dir, f'{PILOT_DECISION}/m3_summary.csv')
  mf = read(main_dir, f'{PILOT_DECISION}/m3_at_flips.csv')
  stats = sorted(k for k, _ in STAT3)
  heads = [l for _, l in STAT3]
  listed = [c for _, _, cs in PILOT_GROUPS for c in cs]
  for name, col in (('flip_rates.csv', fl.contrast), ('m3_at_flips.csv', mf.contrast)):
    if len(set(listed)) != len(listed) or set(col) != set(listed):
      raise SystemExit(f'{PILOT_DECISION}/{name}: contrasts {sorted(set(col) ^ set(listed))} are not in both lists')

  def plab(c):
    return PILOT_LABEL.get(c) or clab(c)

  rows, plain, count, used = [], [], {}, 0
  for head, roles, cs in PILOT_GROUPS:
    rows.append({'Contrast': f'\\GROUP {head}'})
    for c in cs:
      g = fl[fl.contrast == c].set_index('statistic')
      if sorted(g.index) != stats or g.n.nunique() != 1 or g.role.nunique() != 1 or g.role.iloc[0] not in roles:
        raise SystemExit(f'{PILOT_DECISION}/flip_rates.csv: {c} is not one {roles} row per statistic')
      n, nt = int(g.n.iloc[0]), int(g.n_targets.iloc[0])
      count[c] = n, round(float(g.loc['flip_top1'].estimate) * n)
      cells = {l: rate_ci(g.loc[k]) for k, l in STAT3}
      rows.append({'Contrast': plab(c), 'Comparisons': n, **cells})
      plain.append({'Group': head, 'Contrast': plab(c), 'Targets': nt, 'Comparisons': n, **cells})
      m = re.fullmatch(r'(HWh?)\((\w+),(\w+)\)', c)
      if not m:
        continue
      refs = [(m.group(2), 'RC(P)')]
      # the highest-precision arms ran r1 only: the folder subtracts recompilation at the default precision
      if m.group(3) in PILOT_SECOND_RUN:
        refs.append((m.group(3), 'RC(Q), secondary'))
      got = hr[hr.hardware == c]
      if len(got) != len(refs) * len(stats):
        raise SystemExit(f'{PILOT_DECISION}/hw_vs_rc.csv: {c} has {len(got)} rows, not {len(refs) * len(stats)}')
      for p, ref in refs:
        g = got[(got.recompilation == f'RC({p})') & (got.reference == ref)].set_index('statistic')
        if sorted(g.index) != stats or set(g.n_targets) != {nt} or not set(g.role) <= set(roles):
          raise SystemExit(f'{PILOT_DECISION}/hw_vs_rc.csv: {c} minus RC({p}) is not one row per statistic, {nt} targets')
        used += len(g)
        diff = {l: diff_ci(g.loc[k]) for k, l in STAT3}
        lab = f'minus recompile {ARM_NAME[p]} (points)'
        rows.append({'Contrast': f'\\INDENT {lab}', 'Comparisons': n, **diff})
        plain.append({'Group': head, 'Contrast': f'{plab(c)} {lab}', 'Targets': nt, 'Comparisons': n, **diff})
  if used != len(hr):
    raise SystemExit(f'{PILOT_DECISION}/hw_vs_rc.csv: {used} of {len(hr)} rows printed')
  write_table(out, 'TS_pilot_decision', pd.DataFrame(plain), 'Pilot decision inputs: flip rates of the repeated pilot',
              ROLE_PILOT, colspec='lrlll', tex_df=pd.DataFrame(rows, columns=['Contrast', 'Comparisons'] + heads),
              notes=['Rates are in %, with 95% intervals over targets. Indented rows subtract recompilation on the named '
                     'arm, over the targets of the pair. The second indented row of a pair uses a secondary '
                     'reference. The Xeon ran 6 of the 10 pilot targets.'])
  # each arm's margins cover the predictions of a contrast with that arm's first run at every target and seed
  expect = {a: count[c][0] for a, c in (('V5', 'RC(V5)'), ('V6', 'RC(V6)'), ('G', 'RC(G)'), ('Gd', 'RC(Gd)'),
                                        ('V6h', 'HWh(V6,G)'), ('Gh', 'HWh(V6,G)'), ('C', 'HW(G,C)'))}
  m = m3.set_index('condition')
  if sorted(m.index) != sorted(PILOT_ARMS):
    raise SystemExit(f'{PILOT_DECISION}/m3_summary.csv: arms {sorted(m.index)}')
  mrows = []
  for a in PILOT_ARMS:
    r = m.loc[a]
    if int(r['n']) != expect[a]:
      raise SystemExit(f'{PILOT_DECISION}/m3_summary.csv: {a} has {int(r["n"])} predictions, not {expect[a]}')
    mrows.append({'Arm': ARM_NAME[a], 'Predictions': int(r['n']), 'Median': m3_cell(r['median']),
                  '10th percentile': m3_cell(r['p10']), 'Minimum': m3_cell(r['minimum'])})
  write_table(out, 'TS_pilot_margins', pd.DataFrame(mrows),
              'Pilot decision inputs: ranking margins of the repeated pilot', ROLE_PILOT, colspec='lrlll',
              notes=['M3 is the ranking margin, on the first run of each '
                     'arm. Every arm ran seeds 1 and 2, and the Xeon ran 6 of the 10 pilot targets.'])
  # M3 at flips: a contrast without a top-1 flip (or with a flip in every comparison) has no row for the other side; the
  # cells of that side stay empty after its count, 0
  frows, fplain = [], []
  for head, _, cs in PILOT_GROUPS:
    frows.append({'Contrast': f'\\GROUP {head}'})
    for c in cs:
      g = mf[mf.contrast == c].set_index('top1_flipped')
      sides = {f: (int(g.loc[f].pairs) if f in g.index else 0) for f in (False, True)}
      if not g.index.is_unique or (sides[False] + sides[True], sides[True]) != count[c]:
        raise SystemExit(f'{PILOT_DECISION}/m3_at_flips.csv: {c} has {sides}, flip_rates.csv has {count[c]}')
      r = {'Contrast': plab(c)}
      for f, side in ((False, 'no top-1 flip'), (True, 'top-1 flip')):
        r[f'Comparisons, {side}'] = sides[f]
        for k in ('median', 'minimum', 'maximum'):
          r[f'{k.capitalize()}, {side}'] = m3_cell(g.loc[f][k]) if sides[f] else ''
      frows.append(r)
      fplain.append({'Group': head, **r})
  write_table(out, 'TS_pilot_flip_margins', pd.DataFrame(fplain),
              'Pilot decision inputs: ranking margins with and without a top-1 flip', ROLE_PILOT, colspec='lrlllrlll',
              tex_df=pd.DataFrame(frows, columns=[k for k in fplain[0] if k != 'Group']),
              head=[' & \\multicolumn{4}{c}{No top-1 flip} & \\multicolumn{4}{c}{Top-1 flip} \\\\',
                    '\\cmidrule(lr){2-5}\\cmidrule(l){6-9}',
                    'Contrast' + ' & Comparisons & Median & Minimum & Maximum' * 2 + ' \\\\'],
              notes=['The margin of a comparison is the smaller M3 of its two predictions. M3 is the ranking margin of '
                     'one prediction. Where a count is 0, the margin cells are empty.'])


# ---------------------------------------------------------------------------------------------------------------------
# Reporting rules (section 10, row of 2026-11-10, label ranking) and campaign simulation (row of 2026-11-10, label
# campaign): follow-up analyses of frozen outputs, descriptive. The tables copy the outputs' values, formatted.

RANKING = f'{AN}/ranking_20261110'
CAMPAIGN = f'{AN}/campaign_20261110'
ROLE_RULES = ('follow-up analysis of frozen outputs (section 10, row of 2026-11-10, ranking rules), outside the '
              'pre-registered study, descriptive; the resampling model is exploratory')
PRIMARY_NOTE = 'The primary pairs are v5e vs v6e, v6e vs L4, and L4 vs Xeon.'
ARMS_NOTE = 'Each variant arm differs from its device\'s base arm in one setting. USD/h is the on-demand list price.'
MEMORY_NOTE = 'The A100 and the H100 have 80 GB of memory.'   # Table I lost its device column (2026-11-19); v2d space pass: "of memory" dropped
ROLE_CAMP = ('follow-up analysis of frozen outputs (section 10, row of 2026-11-10, campaign simulation), outside the '
             'pre-registered study, descriptive; the shares of jobs moved are assumptions, not measurements')
RULE_PAIRS = ['HW(V5,V6)', 'HW(V6,G)', 'HW(H,A)', 'RC(G)']          # columns of the main-text table
RULE_ALL = ['HW(V5,V6)', 'HW(V6,G)', 'HW(H,A)', 'RC(G)', 'RC(A)', 'RC(H)']
RULE_T_MAIN = [0.0005, 0.001]
POLICY_SHORT = {1: '(1) A100 → L4', 2: '(2) A100 → H100', 3: '(3) L4 → Xeon', 4: '(4) v6e → L4', 5: '(5) v5e → v6e'}
SOURCE_SHORT = {f'{AN}/a100_20261018': 'FU3', f'{AN}/h100_20261104': 'FU9', f'{AN}/cpu60_20261018': 'FU4',
                MAINV2: 'main', f'{AN}/repl_20261106': 'FU11'}


def pts(x):
  """Percentage points already in points, one decimal, with sign."""
  s = f'{float(x):+.1f}'
  return '0.0' if s in ('+0.0', '-0.0') else s


def pts_ci(r):
  return f'{pts(r.estimate)} [{pts(r.ci_low)}, {pts(r.ci_high)}]'.replace('[+', '[').replace(', +', ', ')


def tie_rows(tt, pair, n, t, metric):
  return pick(tt[np.isclose(tt.t, t)], pair=pair, n=n, metric=metric)


def table_rules(out, sc, tt, rd, model, cost):
  """Main-text table: top-1 flip of the reported prediction by rule, at one and five seeds, with the share of units
  in which a tie is declared; supplementary tables with intervals, the seed-consensus series with its cost, the
  rounded score, and the exploratory resampling model."""
  for want, have in ((RULE_ALL, set(tt.pair)), (RULE_ALL, set(rd.pair))):
    if set(want) - have:
      raise SystemExit(f'ranking: pairs {sorted(set(want) - have)} missing')
  rows, tex_rows = [], []
  for n, label in ((1, 'One seed, one process per prediction'), (5, 'Five seeds, five processes per target')):
    tex_rows.append({'Rule': f'\\GROUP {label}'})
    rules = [('Full-precision score', lambda p: pick(rd, pair=p, n=n, ranking='ranking_score',
                                                                     metric='flip_top1'), None),
             ('Two-decimal score', lambda p: pick(rd, pair=p, n=n, ranking='ranking_score_summary',
                                                  metric='flip_top1'), None)]
    for t in RULE_T_MAIN:
      rules.append((f'Tie within {t:g}', lambda p, t=t: tie_rows(tt, p, n, t, 'flip_top1'),
                    lambda p, t=t: tie_rows(tt, p, n, t, 'tie_either')))
    for name, flip, tie in rules:
      row = {'Rule': name}
      for p in RULE_PAIRS:
        r = flip(p)
        row[p] = pc(r.estimate)
        rows.append({'n': n, 'rule': name, 'pair': p, 'flip_top1': r.estimate, 'ci_low': r.ci_low,
                     'ci_high': r.ci_high, 'tie_either': tie(p).estimate if tie else np.nan})
      if tie:
        v = [float(tie(p).estimate) for p in RULE_PAIRS]
        row['Tie'] = f'{pc(min(v))}--{pc(max(v))}'
      else:
        row['Tie'] = ''
      tex_rows.append(row)
  w = {pl: float(pick(cost, platform=pl, n=1, quantity='wall_s_per_prediction').estimate) for pl in ('V5', 'G')}
  # the processes per prediction are n, by the row's definition; checked here
  for n in (1, 2, 5, 10, 20):
    for pl in ('V5', 'G'):
      if float(pick(cost, platform=pl, n=n, quantity='processes_per_prediction').estimate) != n:
        raise SystemExit(f'ranking cost: processes for {pl}, n = {n}')
  tdf = pd.DataFrame(tex_rows, columns=['Rule'] + RULE_PAIRS + ['Tie'])
  head = [' & '.join(['Rule'] + [tex(clab(p)) for p in RULE_PAIRS] + ['Tie (\\%)']) + ' \\\\']
  notes = []
  write_table(out, 'T_rules', pd.DataFrame(rows),
              'Reporting rules: how often the reported prediction differs between two platforms, by rule and number '
              'of seeds (follow-up analysis of frozen outputs, descriptive)', ROLE_RULES, notes=notes,
              colspec='lrrrrr', tex_df=tdf, head=head)

  # supplementary: seed consensus with cost
  srows = []
  for r in sc[sc.metric == 'flip_top1'].itertuples():
    fs = pick(sc, pair=r.pair, n=r.n, metric='flip_success')
    c = {pl: {q: float(pick(cost, platform=pl, n=int(r.n), quantity=q).estimate)
              for q in ('wall_s_per_prediction', 'usd_on_demand_per_prediction', 'usd_spot_per_prediction')}
         for pl in ('V5', 'G')}
    srows.append({'Pair': r.pair, 'n': int(r.n), 'Units': int(r.units), 'Top-1 flip': rate_ci(r),
                  'Minus n = 1': f'{spc(r.difference)} [{pc(r.difference_ci_low)}, {pc(r.difference_ci_high)}]',
                  'Success flip': rate_ci(fs), 'Processes': int(r.n),
                  'Wall v5e (s)': f'{c["V5"]["wall_s_per_prediction"]:.0f}',
                  'Wall L4 (s)': f'{c["G"]["wall_s_per_prediction"]:.0f}',
                  'USD v5e': f'{usd3(c["V5"]["usd_on_demand_per_prediction"])} / {usd3(c["V5"]["usd_spot_per_prediction"])}',
                  'USD L4': f'{usd3(c["G"]["usd_on_demand_per_prediction"])} / {usd3(c["G"]["usd_spot_per_prediction"])}'})
  write_table(out, 'TS_rules_seeds', pd.DataFrame(srows),
              'Ranking rules, seed consensus: top-1 flip of the top-ranked sample across n consecutive seeds (disjoint '
              'blocks of seeds 1 to 20; recompilation on the L4 on seeds 1 to 5), and the cost per reported sample',
              ROLE_RULES,
              notes=['Costs per reported sample depend only on $n$ and the platform (USD on demand / Spot).'],
              # ISC round 31 of 2026-12-22 (reading notes, Table S128): the processes right-aligned with their heading
              colspec='lrrlllrrrrr', tex_df=italic_symbols(pd.DataFrame(srows)))

  # supplementary: tie tolerance (flip with interval; tie share and conflict)
  ts = sorted(tt.t.unique())
  frows, srows2 = [], []
  for p in RULE_ALL:
    for n in (1, 5):
      fr_ = {'Pair': p, 'n': n}
      sr_ = {'Pair': p, 'n': n}
      for t in ts:
        f_ = tie_rows(tt, p, n, t, 'flip_top1')
        fr_[f't = {t:g}'] = rate_ci(f_)
        sr_[f't = {t:g}'] = f'{pc(tie_rows(tt, p, n, t, "tie_either").estimate)} / ' \
                            f'{pc(tie_rows(tt, p, n, t, "conflict").estimate)}'
      frows.append(fr_)
      srows2.append(sr_)
  write_table(out, 'TS_rules_ties', pd.DataFrame(frows),
              'Ranking rules, tie tolerance: top-1 flip of the reported prediction, %, when a tie is declared within t',
              ROLE_RULES, notes=['A unit with a tie on either side counts as no top-1 flip. With $n = 5$ seeds, a unit is a target with '
                                 'seeds 1 to 5.'],
              colspec='lr' + 'l' * len(ts), tex_df=italic_symbols(pd.DataFrame(frows)))
  write_table(out, 'TS_rules_tieshare', pd.DataFrame(srows2),
              'Ranking rules, tie tolerance: % of units with a tie declared on either side / % of units whose reported '
              'sets are disjoint (conflict)', ROLE_RULES, colspec='lr' + 'r' * len(ts),
              tex_df=italic_symbols(pd.DataFrame(srows2)))

  # supplementary: rounded score
  rrows = []
  for p in RULE_ALL:
    for n in (1, 5):
      a = pick(rd, pair=p, n=n, ranking='ranking_score', metric='flip_top1')
      b = pick(rd, pair=p, n=n, ranking='ranking_score_summary', metric='flip_top1')
      rrows.append({'Pair': p, 'n': n, 'Full precision': rate_ci(a), 'Two decimals': rate_ci(b),
                    'Difference': f'{spc(b.difference)} [{pc(b.difference_ci_low)}, {pc(b.difference_ci_high)}]',
                    'Success flip, full': rate_ci(pick(rd, pair=p, n=n, ranking='ranking_score',
                                                       metric='flip_success')),
                    'Success flip, two decimals': rate_ci(pick(rd, pair=p, n=n, ranking='ranking_score_summary',
                                                               metric='flip_success'))})
  write_table(out, 'TS_rules_rounded', pd.DataFrame(rrows),
              'Ranking rules: top-1 flip, %, ranking by the full-precision score and by the two-decimal score (ties to '
              'the lowest seed and sample)', ROLE_RULES, colspec='lrlllll', tex_df=italic_symbols(pd.DataFrame(rrows)))

  # supplementary: models (exploratory)
  mrows = []
  below = above = 0
  for r in model.itertuples():
    below += r.two_sample_model <= r.observed_flip_rate
    above += r.resampling_model >= r.observed_flip_rate
    mrows.append({'Contrast': r.contrast, 'n': int(r.n), 'Units': int(r.units),
                  'Observed': f'{pc(r.observed_flip_rate)} [{pc(r.observed_ci_low)}, {pc(r.observed_ci_high)}]',
                  'Resampling model': f'{pc(r.resampling_model)} [{pc(r.resampling_ci_low)}, {pc(r.resampling_ci_high)}]',
                  'Simple model': f'{pc(r.two_sample_model)} [{pc(r.two_sample_ci_low)}, {pc(r.two_sample_ci_high)}]'})
  write_table(out, 'TS_rules_model', pd.DataFrame(mrows),
              'Exploratory: observed top-1 flip rate, %, against the resampling model (another target\'s score '
              'shifts added to the scores sample by sample and averaged over the other targets) and the two-sample '
              'model of the supplement\'s perturbation figure', ROLE_RULES,
              colspec='lrrlll', tex_df=italic_symbols(pd.DataFrame(mrows)))
  NOTES.append(f'Ranking rules, models: two-sample model at or below the observed rate in {below} of {len(model)} '
               f'rows; resampling model at or above it in {above} of {len(model)}.')
  return {'w': w, 'below': int(below), 'above': int(above), 'rows': len(model)}


def rerun_name(c):
  """The rerun reference of a campaign row: RC(X) prints the device X; anything else gets the general labels."""
  m = re.fullmatch(r'RC\((\w+)\)', str(c))
  return ARM_NAME[m.group(1)] if m else reader_label(c)


CAMP_PAIR = {1: 'HW(G,A)', 2: 'HW(H,A)', 3: 'HW(G,C)', 4: 'HW(V6,G)', 5: 'HW(V5,V6)'}   # the s = 1 contrast of each policy


def registered_top1(main_dir, src, contrast):
  """The registered top-1 flip rate of a contrast in an analysis folder (all targets), or None."""
  rel = f'{src}/contrasts/contrasts.csv' if src.endswith('primary_v2') else f'{src}/contrasts.csv'
  c = read(main_dir, rel)
  if 'targets' in c.columns:
    c = c[c.targets.astype(str).str.startswith('all')]
  r = c[(c.contrast == contrast) & (c.statistic == 'flip_top1')]
  return r.iloc[0] if len(r) == 1 else None


def same_or_registered(x, reg):
  """A campaign cell whose estimate equals the registered rate of the same quantity takes the registered interval, so a
  number printed in two tables has one interval (the campaign's own replicates resample assignments too)."""
  if reg is not None and abs(float(x.estimate) - float(reg.estimate)) < 1e-9:
    return reg
  return x


def table_campaign_sim(out, camp, refs, main_dir=None):
  """Supplementary tables: share of a campaign's reported samples that change, and points of success, by policy, source
  of the pairs, unit and share of jobs moved, with the rerun reference of each policy."""
  def key(pol):
    return int(pol.split(')')[0].strip('('))
  units = {'a': 'prediction', 'b': 'target'}     # the note defines a target job as the target with all its seeds
  for stat, name, fmt, title in (
      ('changed', 'TS_campaign_changed', rate_ci, 'reported samples that change, % of jobs'),
      ('success_points', 'TS_campaign_points', pts_ci, 'success rate of the mixed campaign minus that of the campaign '
                                                       'on the home device, percentage points')):
    rows = []
    for (pol, src, unit), g in camp[camp.statistic == stat].groupby(['policy', 'source', 'unit'], sort=False):
      k = key(pol)
      row = {'Policy': POLICY_SHORT[k], 'Study': SOURCE_SHORT[src], 'Job': units[unit]}
      for s_ in (0.1, 0.25, 0.5, 1.0):
        cell = pick(g[np.isclose(g.share, s_)], statistic=stat)
        if stat == 'changed' and unit == 'a' and s_ == 1.0 and main_dir is not None:
          cell = same_or_registered(cell, registered_top1(main_dir, src, CAMP_PAIR[k]))
        row[f's = {s_:g}'] = fmt(cell)
      rr = refs[(refs.policy == pol) & (refs.unit == unit) & (refs.statistic == stat)]
      if k in (4, 5):
        rr = rr[rr.source == src]
      if stat == 'changed' and unit == 'a' and main_dir is not None:
        cells = [same_or_registered(x, registered_top1(main_dir, x.source, x.contrast)) for x in rr.itertuples()]
        row['Recompile'] = '; '.join(f'{rerun_name(x.contrast)} {fmt(y)}' for x, y in zip(rr.itertuples(), cells))
      else:
        row['Recompile'] = '; '.join(f'{rerun_name(x.contrast)} {fmt(x)}' for x in rr.itertuples())
      rows.append(row)
    write_table(out, name, pd.DataFrame(rows),
                f'Campaign simulation: {title}, when a share s of jobs runs on the other device', ROLE_CAMP,
                # ISC round 10 of 2026-12-19: the Rerun cell of policy 4 names two devices (campaign_20261110,
                # references.csv), so the note says that each rerun is on the device the cell names
                notes=['A job is a prediction or a whole target. Recompile gives the campaign recompiled on the device it names.'],
                colspec='llllllll', tex_df=italic_symbols(pd.DataFrame(rows)))


@functools.lru_cache(maxsize=400000)
def norm(s):
  """Template of a log message, as the campaign ledger normalized it."""
  s = re.sub(r'Autotuning cache miss for (\w+)\(.*', r'Autotuning cache miss for \1(...)', s)
  s = re.sub(r'(Compiling |Finished ).*', lambda m: m.group(1) + '...', s) if s.startswith(('Compiling', 'Finished')) else s
  s = re.sub(r'\b[0-9A-Z]{4}\b', '<id>', s) if re.search(r'fold job|Processing|Predicting|Fold job|for input', s) else s
  s = re.sub(r"/[^ :']*/", '<path>/', s)
  s = re.sub(r'0x[0-9a-fA-F]+', '0xH', s)
  s = re.sub(r'\d+(\.\d+)?(e[-+]?\d+)?', 'N', s)
  return s[:160]


def scan_log(data):
  """Per-process census of one run_alphafold.log (bytes): severity flags, classes, line counts, templates."""
  res = {'W': 0, 'Wc': 0, 'E': 0, 'F': 0, 'done': False, 'classes': collections.Counter(), 'tmpl': collections.Counter()}
  for ln in data.decode('utf-8', errors='replace').splitlines():
    if not ln.strip():
      continue
    m = ABSL.match(ln)
    if m:
      sev, src, msg = m.group(1), m.group(3), m.group(4)
      key = (sev, src, norm(msg))
      if sev == 'W' and src in ('dispatch.py', 'pxla.py') and COMPILE_RE.match(msg):
        res['Wc'] += 1
      elif sev == 'W':
        res['W'] += 1
      elif sev == 'E':
        res['E'] += 1
      elif sev == 'F':
        res['F'] += 1
    else:
      sev, src, msg = 'raw', '', ln
      key = ('raw', '', norm(ln))
    res['tmpl'][key] += 1
    if ln.startswith('Done running 1 fold jobs'):
      res['done'] = True
    for name, f in CLASSES:
      if f(sev, src, msg, ln):
        res['classes'][name] += 1
  return res


def walk_session(task):
  """Every process of one frozen study session: its runs.jsonl record, session.json, and log census; and SHA-256 of
  each file read."""
  main, session, kind = task
  sd = pathlib.Path(main) / 'results' / 'af3' / session
  out = {'session': session, 'kind': kind, 'proc': [], 'tmpl': collections.Counter(), 'tmpl_dev': {}, 'sha': {}}
  for runs in sorted(sd.glob('*/runs.jsonl')):
    rd = runs.parent
    rel = f'results/af3/{session}/{rd.name}'
    raw = runs.read_bytes()
    out['sha'][f'{rel}/runs.jsonl'] = hashlib.sha256(raw).hexdigest()
    sj = rd / 'session.json'
    host = {}
    if sj.exists():
      b = sj.read_bytes()
      out['sha'][f'{rel}/session.json'] = hashlib.sha256(b).hexdigest()
      host = json.loads(b).get('host', {})
    for line in raw.decode().splitlines():
      if not line.strip():
        continue
      r = json.loads(line)
      t = r.get('pdb_id')
      logp = rd / str(t) / 'run_alphafold.log'
      data = logp.read_bytes()
      out['sha'][f'{rel}/{t}/run_alphafold.log'] = hashlib.sha256(data).hexdigest()
      c = scan_log(data)
      dev = r.get('device_kind')
      out['tmpl'].update(c['tmpl'])
      for k in c['tmpl']:
        out['tmpl_dev'].setdefault(k, collections.Counter())[dev] += 1
      out['proc'].append({
          'session': session, 'kind': kind, 'config': r.get('config'), 'target': t, 'device': dev,
          'exit_code': r.get('exit_code'),
          'failure': r.get('failure'), 'timed_out': r.get('timed_out'),
          'n_samples': sum(1 for o in (r.get('outputs') or []) if SAMPLE_RE.search(o)),
          'wall_s': float(r.get('wall_seconds') or 0), 'machine': host.get('gce_machine_type'), 'zone': host.get('gce_zone'),
          'W': c['W'], 'Wc': c['Wc'], 'E': c['E'], 'F': c['F'], 'done': c['done'], 'classes': dict(c['classes'])})
  return out


def walk_study(main, kinds):
  tasks = [(str(main), s, k) for s, k in sorted(kinds.items()) if k in STUDY_LABELS]
  with multiprocessing.Pool(min(8, os.cpu_count() or 1)) as pool:
    res = pool.map(walk_session, tasks, chunksize=2)
  for r in res:
    SOURCES.update(r['sha'])
  check_freeze([p for r in res for p in r['sha']])
  procs = pd.DataFrame([p for r in res for p in r['proc']])
  tmpl, tmpl_dev = collections.Counter(), {}
  for r in res:
    tmpl.update(r['tmpl'])
    for k, v in r['tmpl_dev'].items():
      tmpl_dev.setdefault(k, collections.Counter()).update(v)
  return procs, tmpl, tmpl_dev


def walk_later(main, fz_all):
  """Every process of the 312 sessions of the final freeze outside the counts above (LATER_LABELS: follow-ups 13 to
  16, memlimit_ah, warm_th, follow-ups 17 to 21), read as walk_study reads the others; their files must be in the final
  freeze."""
  later = fz_all[fz_all.kind.isin(LATER_LABELS)]
  tasks = [(str(main), s, k) for s, k in zip(later.session, later.kind)]
  with multiprocessing.Pool(min(8, os.cpu_count() or 1)) as pool:
    res = pool.map(walk_session, tasks, chunksize=2)
  for r in res:
    SOURCES.update(r['sha'])
  check_freeze([p for r in res for p in r['sha']])
  return pd.DataFrame([p for r in res for p in r['proc']])


def vm_hours(main, kinds_freeze, kinds_inv, prices):
  """VM hours and list-price estimate per session from launcher records (SC/arms_vm.py, ported)."""
  price = collections.defaultdict(dict)
  for r in prices.itertuples():
    if not (isinstance(r.usd_per_hour, float) and math.isnan(r.usd_per_hour)):
      price[(r.platform, r.machine_type, r.provisioning)][r.region] = float(r.usd_per_hour)
  af3 = main / 'results' / 'af3'
  seen = {}
  for b in (af3, af3 / '.launcher'):
    for s in sorted(os.listdir(b)):
      if s.startswith('.') or s in seen:
        continue
      if (b / s / 'launcher_events.txt').exists():
        seen[s] = b / s
  # Sessions started after freeze 68923012 and not among the 295 counted sessions (follow-ups 13 to 16, memlimit_ah,
  # warm_th and their attempts, from 2026-11-10) are outside the counts; they are left out and listed in README.md.
  # Since the release of 2026-11-17 (main ee327ab) the inventory lists 385 of them, so the inventory no longer decides.
  later = [s for s in seen if re.match(r'\d{8}T\d{6}Z', s) and s[:16] > COUNT_MADE and s not in kinds_freeze]
  for s in later:
    del seen[s]
  if later:
    NOTES.append(f'vm_hours: {len(later)} session(s) started after freeze 68923012 ({COUNT_MADE}) and not among the '
                 f'295 counted sessions are left out of the launcher-record counts: {", ".join(sorted(later))}')
  rows = []
  for s, d in sorted(seen.items()):
    rel = str((d / 'launcher_events.txt').relative_to(main))
    txt = text(main, rel)
    ev = {}
    for line in txt.splitlines():
      m = re.match(r'(\S+)\s+(\w+): (\w+)', line)
      if m:
        try:
          ev.setdefault(f'{m.group(2)}:{m.group(3)}', dt.datetime.strptime(m.group(1), '%Y-%m-%dT%H:%M:%SZ'))
        except ValueError:
          pass
    start = next((v for k, v in ev.items() if k.startswith('vm:')), None)
    lr = {}
    if (d / 'launch_record.txt').exists():
      for line in text(main, str((d / 'launch_record.txt').relative_to(main))).splitlines():
        if '=' in line:
          k, v = line.split('=', 1)
          lr[k] = v
    end = ev.get('delete:done') or ev.get('delete:the') or ev.get('launcher:exit')
    hours = (end - start).total_seconds() / 3600 if (start and end) else None
    m = re.match(r'\d{8}T\d{6}Z_(v5e|v6e|l4|cpu|a100|h100)', s)
    pl = lr.get('PLATFORM') or (m.group(1) if m else None)
    mt, prov, zone = lr.get('MACHINE_TYPE'), lr.get('PROVISIONING') or 'standard', lr.get('ZONE') or ''
    region = zone.rsplit('-', 1)[0]
    pr = price.get((pl, mt, prov)) or {}
    usd = pr.get(region) or pr.get('europe-west4') or (list(pr.values())[0] if pr else None)
    if usd is None:
      pr = price.get((pl, mt, 'standard')) or {}
      usd = pr.get(region) or pr.get('europe-west4') or (list(pr.values())[0] if pr else None)
    k = kinds_freeze.get(s) or kinds_inv.get(s) or 'unmapped'
    k = 'pilot2_excl' if k.startswith('pilot2, excluded') else k
    rows.append({'session': s, 'kind': k, 'platform': pl, 'provisioning': prov, 'region': region, 'zone': zone,
                 'machine_type': mt, 'has_launch_record': bool(lr), 'has_vm': bool(start),
                 'vm_hours': round(hours, 3) if hours is not None else float('nan'),
                 'usd': round(hours * usd, 3) if (hours is not None and usd) else float('nan')})
  return pd.DataFrame(rows)


# Recorded spend (campaign ledger): (follow-up, item, USD as the row prints it, plan line)
RECORDED = [
    ('FU6', 'Go r1', '27.70', 251), ('FU6', 'V6o', '31.30', 252), ('FU6', 'V5o', '18.50', 253), ('FU6', 'Go r2', '24.53', 254),
    ('FU6', 'smoke tests', '1.02', 254), ('tests', 'eigen_check (outside the follow-up caps)', '0.83', 260),
    ('FU7', 'V6s', '13.28', 266), ('FU7', 'Gs', '17.77', 267), ('FU7', 'sw_smoke', '0.52', 261),
    ('FU8', 'V5x', '40.61', 263), ('FU8', 'Gx', '58.36', 264),
    ('FU9', 'H r1', '54.65', 277), ('FU9', 'H r2', '52.40', 278), ('FU9', 'smoke', '1.08', 277),
    ('FU10', 'V5l', '57.74', 297), ('FU10', 'Gl', '137.15', 298), ('FU10', 'V6l', '37.51', 299),
    ('FU11', 'Gr', '30.77', 287), ('FU11', 'V5r', '33.93', 290), ('FU11', 'V6r', '26.52', 291),
    ('FU12', 'Gh5', '9.11', 293), ('FU12', 'V6h5', '10.54', 294)]
# Sums the rows print themselves, checked against the items: (follow-up, USD, plan line)
RECORDED_SUMS = [('FU6 inference', '102.03', 254, ['Go r1', 'V6o', 'V5o', 'Go r2']),
                 ('FU7', '31.57', 267, ['V6s', 'Gs', 'sw_smoke']), ('FU9', '108.13', 278, ['H r1', 'H r2', 'smoke']),
                 ('FU10', '232.40', 299, ['V5l', 'Gl', 'V6l']), ('FU11', '91.22', 291, ['Gr', 'V5r', 'V6r']),
                 ('FU12', '19.65', 294, ['Gh5', 'V6h5'])]
# Estimated items (not recorded as spend): VM sessions selected from the launcher records
ESTIMATED = [('main', lambda v: v.kind == 'main'), ('pilot2', lambda v: v.kind == 'pilot2'),
             ('superseded, with a launcher record', lambda v: v.kind == 'superseded'),
             ('memlimit', lambda v: v.kind == 'memlimit'), ('ppi (FU1)', lambda v: v.kind == 'ppi'),
             ('embed (FU2)', lambda v: v.kind == 'embed'), ('a100 (FU3)', lambda v: v.kind == 'a100'),
             ('a100 smoke tests', lambda v: (v.kind == 'outside') & v.session.str.contains('_a100_a100_smoke')),
             ('cpu60 (FU4)', lambda v: v.kind == 'cpu60'),
             ('cpu60 preempted', lambda v: (v.kind == 'outside') & v.session.str.contains('_cpu_cpu60_')),
             ('feat (FU5)', lambda v: v.kind == 'feat'), ('failed setup with a VM', lambda v: v.kind == 'attempt')]
LEDGER_COST = {'recorded total': 685.82, 'estimated total': 653.79, 'campaign total': 1339.61}
# ISC version of 2026-12-08 (item S106; verification of R8-02): the H100's VM hours are 16.2506 h, so 16.3 (16.2 was
# a double rounding); paper/research/ledger/campaign_scale.md still prints 16.2
LEDGER_DEVICE = {'TPU v5 lite': (3193, 15960, 128.4, 137.8, 198.94), 'TPU v6 lite': (3064, 15315, 108.8, 113.2, 229.32),
                 'NVIDIA L4': (5480, 27390, 532.8, 587.2, 424.30), 'NVIDIA A100-SXM4-80GB': (1030, 5150, 39.6, 44.1, 225.14),
                 'NVIDIA H100 80GB HBM3': (600, 3000, 14.3, 16.3, 106.25), 'cpu': (132, 660, 202.9, 214.8, 90.79)}


def campaign_counts(out, main, procs, vm, fz, plan_lines, later=None, fz_all=None):
  rows = []

  def add(section, scope, quantity, value, basis='', ledger=None):
    v = value
    agree = '' if ledger is None else ('yes' if (str(ledger) == str(v) or (isinstance(v, float) and
                                                                         abs(float(ledger) - v) < 0.051)) else 'NO')
    rows.append({'section': section, 'scope': scope, 'quantity': quantity, 'value': v, 'basis': basis,
                 'ledger': '' if ledger is None else ledger, 'agrees': agree})
    if agree == 'NO':
      NOTES.append(f'campaign_counts: {section} {scope} {quantity}: {v} against the ledger\'s {ledger}')
  study = procs
  totals = {'processes': len(study), 'exit 0': int((study.exit_code == 0).sum()),
            'exit 1, OOM': int(((study.exit_code == 1) & (study.failure == 'oom')).sum()),
            'samples': int(study.n_samples.sum()), 'distinct targets': study.target.nunique(),
            'frozen sessions': len(fz), 'frozen local files': int(fz.local_files.sum()),
            'frozen local bytes': int(fz.local_bytes.sum())}
  bad = {k: (v, MUST[k]) for k, v in totals.items() if v != MUST[k]}
  if bad:
    raise SystemExit(f'campaign counts do not reproduce the ledger: {bad}')
  other = len(study) - totals['exit 0'] - totals['exit 1, OOM']
  if other:
    raise SystemExit(f'{other} study processes are neither exit 0 nor exit 1 OOM')
  # per label
  kinds_fz = fz.kind.where(~fz.kind.str.startswith('pilot2, excluded'), 'pilot2, excluded')
  vmk = vm[vm.has_vm]
  for k in STUDY_LABELS + ['feat', 'pilot2, excluded']:
    p = study[study.kind == k]
    add('label', k, 'sessions in the freeze', int((kinds_fz == k).sum()), FREEZE_DIR + '/sessions.tsv')
    add('label', k, 'sessions with a process', p.session.nunique(), 'runs.jsonl')
    add('label', k, 'processes', len(p), 'runs.jsonl')
    add('label', k, 'samples', int(p.n_samples.sum()), 'runs.jsonl outputs')
    add('label', k, 'exit 0', int((p.exit_code == 0).sum()), 'runs.jsonl')
    add('label', k, 'exit 1, OOM', int(((p.exit_code == 1) & (p.failure == 'oom')).sum()), 'runs.jsonl')
    add('label', k, 'distinct targets', p.target.nunique(), 'runs.jsonl')
    add('label', k, 'process wall h', round(p.wall_s.sum() / 3600, 2), 'runs.jsonl wall_seconds')
    vv = vmk[vmk.kind == ('pilot2_excl' if k == 'pilot2, excluded' else k)]
    add('label', k, 'VM sessions with a launcher record', len(vv), 'launcher_events.txt')
    add('label', k, 'VM h', round(vv.vm_hours.sum(), 2), 'launcher_events.txt, VM running to deleted')
    f = fz[kinds_fz == k]
    add('label', k, 'frozen local files', int(f.local_files.sum()), FREEZE_DIR + '/sessions.tsv')
    add('label', k, 'frozen local bytes', int(f.local_bytes.sum()), FREEZE_DIR + '/sessions.tsv')
  for k, v in totals.items():
    add('total', 'all', k, v, 'frozen study sessions', MUST[k])
  add('total', 'all', 'sessions with a process', study.session.nunique(), 'runs.jsonl', 284)
  add('total', 'all', 'study sessions (with feat)', int(kinds_fz.isin(STUDY_LABELS + ['feat']).sum()), 'sessions.tsv', 288)
  add('total', 'all', 'exit 0 with 5 samples', int(((study.exit_code == 0) & (study.n_samples == 5)).sum()),
      'runs.jsonl outputs', 13495)
  add('total', 'all', 'timed out', int((study.timed_out == True).sum()), 'runs.jsonl', 0)  # noqa: E712
  add('total', 'all', 'process wall h', round(study.wall_s.sum() / 3600, 1), 'runs.jsonl', 1026.7)
  add('total', 'all', 'frozen bucket objects', int(fz.bucket_objects.sum()), 'sessions.tsv', 348065)
  add('total', 'all', 'frozen bucket bytes', int(fz.bucket_bytes.sum()), 'sessions.tsv', 340549936510)
  oom = study[study.exit_code == 1]
  for r in oom.itertuples():
    add('OOM process', r.session, 'device; failure', f'{r.device}; {r.failure}', 'runs.jsonl')
  # per device
  incl = vmk[vmk.kind.isin(STUDY_LABELS + ['feat'])]
  tot_vm = tot_usd = 0.0
  for dvc in DEVICES:
    p = study[study.device == dvc]
    pl = [k for k, v in PLATFORM_DEVICE.items() if v == dvc][0]
    vv = incl[incl.platform == pl]
    led = LEDGER_DEVICE[dvc]
    add('device', dvc, 'processes', len(p), 'runs.jsonl', led[0])
    add('device', dvc, 'samples', int(p.n_samples.sum()), 'runs.jsonl', led[1])
    add('device', dvc, 'process wall h', round(p.wall_s.sum() / 3600, 1), 'runs.jsonl', led[2])
    # ISC version of 2026-12-08 (reading of 2026-12-06, items S106, R14-23 and R8-02): rounded half up once, as the
    # label rows (h1): the six H100 sessions hold 16.2506 h, which round() printed as 16.2 against 16.3 by label
    add('device', dvc, 'VM h, included sessions', float(h1(vv.vm_hours.sum())), 'launcher_events.txt (with feat on cpu)',
        led[3])
    add('device', dvc, 'list USD, estimate', round(vv.usd.sum(), 2), 'VM h x cloud/prices.csv', led[4])
    tot_vm += vv.vm_hours.sum()
    tot_usd += vv.usd.sum()
    add('device', dvc, 'machine types', ', '.join(sorted(set(p.machine.dropna()))), 'session.json host')
    zones = sorted(set(p.zone.dropna()))
    add('device', dvc, 'zones', len(zones), 'session.json host')
    add('device', dvc, 'regions', ', '.join(sorted({z.rsplit('-', 1)[0] for z in zones})), 'session.json host')
  add('device', 'all', 'VM h, included sessions', round(tot_vm, 1), 'launcher_events.txt', 1113.3)
  add('device', 'all', 'list USD, estimate', round(tot_usd, 2), 'VM h x cloud/prices.csv', 1274.73)
  zones = sorted(set(study.zone.dropna()))
  add('total', 'all', 'zones', len(zones), 'session.json host', 20)
  add('total', 'all', 'regions', len({z.rsplit('-', 1)[0] for z in zones}), 'session.json host', 9)
  add('total', 'all', 'device kinds', study.device.nunique(), 'runs.jsonl', 6)
  # cost: recorded items, each on its plan line
  rec_usd = {}
  for fu, item, usd, line in RECORDED:
    if f'{usd}' not in plan_lines[line - 1]:
      raise SystemExit(f'recorded spend {fu} {item} {usd} not on line {line} of {PLAN}')
    rec_usd[item] = float(usd)
    add('cost, recorded', fu, item, float(usd), f'{PLAN} line {line} (recorded spend, list prices, VM running to deleted)')
  for name, usd, line, items in RECORDED_SUMS:
    if f'{usd} USD' not in plan_lines[line - 1]:
      raise SystemExit(f'recorded sum {name} {usd} not on line {line} of {PLAN}')
    if abs(sum(rec_usd[i] for i in items) - float(usd)) > 0.005:
      raise SystemExit(f'recorded sum {name}: items do not add to {usd}')
    add('cost, recorded', name, 'sum as the row prints it', float(usd), f'{PLAN} line {line}')
  if 'about 99 USD' not in plan_lines[264 - 1]:
    raise SystemExit('FU8 "about 99 USD" not on line 264')
  rt = round(sum(rec_usd.values()), 2)
  add('cost, recorded', 'all', 'recorded total (sum of the items above)', rt, 'sum', LEDGER_COST['recorded total'])
  et = 0.0
  for name, sel in ESTIMATED:
    v = vmk[sel(vmk)]
    add('cost, estimated', name, 'VM sessions', len(v), 'launcher_events.txt')
    add('cost, estimated', name, 'VM h', round(v.vm_hours.sum(), 2), 'launcher_events.txt')
    add('cost, estimated', name, 'list USD, estimate', round(v.usd.sum(), 2),
        'VM h x cloud/prices.csv (session platform, machine, provisioning, region; europe-west4 stand-in)')
    et += round(v.usd.sum(), 2)
  et = round(et, 2)
  add('cost, estimated', 'all', 'estimated total (not recorded as spend)', et, 'sum', LEDGER_COST['estimated total'])
  add('cost', 'all', 'campaign total through Follow-up 12, recorded plus estimated', round(rt + et, 2), 'sum',
      LEDGER_COST['campaign total'])   # v2c of 2026-11-26 (B23): the label names its scope
  add('cost', 'all', 'every session with a launcher record, priced by the rule (check)', round(vmk.usd.sum(), 2),
      'launcher_events.txt', 1336.96)
  # The whole final freeze (decision of 18 November 2026, before arXiv: the Introduction and Section III-H count every
  # run of the paper): the 295 sessions above plus the 312 sessions of LATER_LABELS, read by walk_later
  if later is not None:
    allp = pd.concat([study, later], ignore_index=True)
    odd = allp[~((allp.exit_code == 0) | ((allp.exit_code == 1) & (allp.failure == 'oom')))]
    if len(odd):
      raise SystemExit(f'final freeze: {len(odd)} processes are neither exit 0 nor exit 1 OOM')
    if set(later.session) - set(fz_all.session) or set(later.kind) - set(LATER_LABELS):
      raise SystemExit('final freeze: a later process outside the freeze or its labels')
    basis = f'{FREEZE_DIR}/sessions.tsv ({len(fz_all)} sessions), runs.jsonl'
    add('final freeze', 'all', 'sessions', len(fz_all), f'{FREEZE_DIR}/sessions.tsv')
    add('final freeze', 'all', 'sessions with a process', allp.session.nunique(), basis)
    add('final freeze', 'all', 'processes', len(allp), basis)
    add('final freeze', 'all', 'samples', int(allp.n_samples.sum()), basis + ' outputs')
    add('final freeze', 'all', 'exit 0', int((allp.exit_code == 0).sum()), basis)
    add('final freeze', 'all', 'exit 1, OOM', int(((allp.exit_code == 1) & (allp.failure == 'oom')).sum()), basis)
    add('final freeze', 'all', 'distinct targets', allp.target.nunique(), basis)
    add('final freeze', 'later labels', 'processes', len(later), basis)
    add('final freeze', 'later labels', 'samples', int(later.n_samples.sum()), basis + ' outputs')
    add('final freeze', 'later labels', 'exit 0', int((later.exit_code == 0).sum()), basis)
    for k in LATER_LABELS:
      q = later[later.kind == k]
      add('final freeze', k, 'processes', len(q), basis)
      add('final freeze', k, 'samples', int(q.n_samples.sum()), basis + ' outputs')
      add('final freeze', k, 'exit 0', int((q.exit_code == 0).sum()), basis)
  df = pd.DataFrame(rows)
  write_csv(out, 'campaign_counts', df, ROLE_CAMPAIGN,
            'Campaign counts: per label and in total (sessions, processes, samples, exit codes), per device (processes, '
            'samples, process wall h, VM h, list-price estimate, machine types, regions), frozen files and bytes, and '
            'cost (recorded items on their plan lines; estimated items from VM hours and cloud/prices.csv). Columns '
            'ledger and agrees compare with paper/research/ledger/campaign_scale.md')
  return df


# Supplement tables TS_campaign and TS_provisioning (from the same records as campaign_counts)
CAMPAIGN_ORDER = ['pilot2', 'main', 'memlimit', 'ppi', 'embed', 'a100', 'cpu60', 'feat', 'msa', 'sw', 'seeds', 'h100',
                  'large', 'repl', 'prec5', 'pilot2, excluded']
LABEL_STUDY = {'pilot2': 'repeated pilot (pilot decision and cross-session check)', 'main': 'main study (pre-registered)',
               'memlimit': 'memory limit (M7)', 'ppi': 'FU1', 'embed': 'FU2', 'a100': 'FU3', 'cpu60': 'FU4',
               'feat': 'FU5 (input preparation only)', 'msa': 'FU6', 'sw': 'FU7', 'seeds': 'FU8', 'h100': 'FU9',
               'large': 'FU10', 'repl': 'FU11', 'prec5': 'FU12'}
PROV_NAME = {'standard': 'on demand', 'spot': 'Spot', 'flex_start': 'Flex-start'}
# Arm of a process: (device kind, harness config) gives the base arm; follow-ups 6 to 12 add their suffix (Go, V6s, V5x,
# V5l, V5r, V6h5, ...; supplement section on the platforms).
ARM_BASE = {('TPU v5 lite', 'tpu_xla'): 'V5', ('TPU v6 lite', 'tpu_xla'): 'V6', ('TPU v6 lite', 'tpu_xla_highest'): 'V6h',
            ('NVIDIA L4', 'l4_xla'): 'G', ('NVIDIA L4', 'l4_triton'): 'GT', ('NVIDIA L4', 'l4_xla_det'): 'Gd',
            ('NVIDIA L4', 'l4_xla_highest'): 'Gh', ('NVIDIA A100-SXM4-80GB', 'a100_xla'): 'A',
            ('NVIDIA A100-SXM4-80GB', 'a100_triton'): 'AT', ('NVIDIA A100-SXM4-80GB', 'a100_xla_highest'): 'Ah',
            ('NVIDIA H100 80GB HBM3', 'h100_xla'): 'H', ('cpu', 'cpu_xla'): 'C'}
ARM_ORDER = ['V5', 'V6', 'V6h', 'G', 'GT', 'Gd', 'Gh', 'A', 'AT', 'Ah', 'H', 'C']
ARM_SUFFIX = {'msa': 'o', 'sw': 's', 'seeds': 'x', 'large': 'l', 'repl': 'r', 'prec5': '5'}
# Campaign ledger: (label, arm) -> (sessions, processes, provisioning sessions or None where the ledger has none)
S, F, X = 'standard', 'spot', 'flex_start'
LEDGER_ARMS = {
    ('main', 'C'): (5, 12, {S: 5}), ('main', 'G'): (14, 610, {S: 14}), ('main', 'GT'): (7, 300, {S: 7}),
    ('main', 'Gd'): (16, 610, {S: 16}), ('main', 'Gh'): (3, 120, {S: 3}), ('main', 'V5'): (4, 610, {S: 4}),
    ('main', 'V6'): (3, 610, {S: 3}), ('main', 'V6h'): (1, 120, {S: 1}),
    ('pilot2', 'C'): (4, 12, None), ('pilot2', 'G'): (2, 50, None), ('pilot2', 'Gd'): (2, 50, None),
    ('pilot2', 'Gh'): (2, 20, None), ('pilot2', 'V5'): (1, 50, None), ('pilot2', 'V6'): (1, 50, None),
    ('pilot2', 'V6h'): (1, 20, None),
    ('memlimit', 'G'): (1, 5, {S: 1}), ('memlimit', 'GT'): (1, 5, {S: 1}), ('memlimit', 'V5'): (1, 3, {S: 1}),
    ('memlimit', 'V6'): (1, 4, {S: 1}),
    ('ppi', 'G'): (6, 300, {S: 6}), ('ppi', 'V5'): (1, 150, {S: 1}), ('ppi', 'V6'): (2, 300, {S: 2}),
    ('embed', 'G'): (1, 20, {S: 1}), ('embed', 'Gd'): (1, 10, {S: 1}), ('embed', 'V5'): (1, 10, {S: 1}),
    ('embed', 'V6'): (1, 10, {S: 1}),
    ('cpu60', 'C'): (54, 108, None),
    ('a100', 'A'): (7, 610, {S: 7}), ('a100', 'AT'): (3, 300, {S: 3}), ('a100', 'Ah'): (2, 120, {S: 2}),
    ('msa', 'Go'): (14, 600, {S: 14}), ('msa', 'V5o'): (3, 310, {S: 3}), ('msa', 'V6o'): (3, 310, {S: 3}),
    ('sw', 'Gs'): (7, 300, {F: 7}), ('sw', 'V6s'): (2, 300, {X: 2}),
    ('seeds', 'Gx'): (22, 900, {F: 22}), ('seeds', 'V5x'): (5, 900, {F: 2, S: 3}),
    ('h100', 'H'): (6, 600, {F: 6}),
    ('repl', 'Gr'): (12, 720, {F: 12}), ('repl', 'V5r'): (3, 720, {S: 3}), ('repl', 'V6r'): (3, 720, {X: 3}),
    ('prec5', 'Gh5'): (5, 180, {F: 5}), ('prec5', 'V6h5'): (1, 180, {X: 1}),
    ('large', 'Gl'): (39, 680, {F: 22, S: 17}), ('large', 'V5l'): (6, 440, {S: 6}), ('large', 'V6l'): (4, 440, {X: 4})}
LEDGER_PROVISIONING = {S: 143, F: 134, X: 11}     # campaign ledger, the 288 study sessions


def h1(x):
  """Hours, one decimal, half up from the decimal value (44.05 prints 44.1, as round() gives in campaign_counts)."""
  import decimal
  return str(decimal.Decimal(str(float(x))).quantize(decimal.Decimal('0.1'), rounding=decimal.ROUND_HALF_UP))


def plan_date(plan_lines, line):
  m = re.match(r'\| (\d{4}-\d\d-\d\d) \|', plan_lines[line - 1])
  if not m:
    raise SystemExit(f'{PLAN} line {line} is not a dated row')
  return m.group(1)


def table_campaign(out, cc, procs, fz, plan_lines):
  """TS_campaign: campaign_counts.csv by label, by device, in total, and its cost rows."""
  v = cc.set_index(['section', 'scope', 'quantity']).value
  rows = []

  def row(group, scope, study, sessions='', processes='', samples='', e0='', oom='', wall='', vmh='', usd=''):
    rows.append({'group': group, 'scope': scope, 'description': study, 'sessions': sessions, 'processes': processes,
                 'samples': samples, 'exit 0': e0, 'OOM stops': oom, 'process wall h': wall, 'VM h': vmh,
                 'list USD': usd})
  excl = fz[fz.kind.str.startswith('pilot2, excluded')].kind
  n_int = int(excl.str.contains('interrupted').sum())
  study = dict(LABEL_STUDY, **{'pilot2, excluded': f'pilot2 launches not used ({len(excl) - n_int} ran nothing, '
                                                   f'{n_int} interrupted, its processes and VM h not counted)'})
  vm_sum = 0.0
  for k in CAMPAIGN_ORDER:
    q = lambda name: v['label', k, name]   # noqa: E731
    row('by label', k, study[k], int(q('sessions in the freeze')), int(q('processes')), int(q('samples')),
        int(q('exit 0')), int(q('exit 1, OOM')), h1(q('process wall h')), h1(q('VM h')))
    vm_sum += float(q('VM h'))
  for dvc in DEVICES:
    p = procs[procs.device == dvc]
    q = lambda name: v['device', dvc, name]   # noqa: E731
    row('by device', DEVICE_LABEL[dvc], q('machine types'), p.session.nunique(), int(q('processes')), int(q('samples')),
        int((p.exit_code == 0).sum()), int(((p.exit_code == 1) & (p.failure == 'oom')).sum()), h1(q('process wall h')),
        h1(q('VM h, included sessions')))
  tv = lambda name: v['total', 'all', name]   # noqa: E731
  row('total', 'all', 'sessions through Follow-up 12', int(tv('frozen sessions')),
      int(tv('processes')), int(tv('samples')), int(tv('exit 0')), int(tv('exit 1, OOM')), h1(tv('process wall h')),
      h1(vm_sum))
  dev_vm = float(v['device', 'all', 'VM h, included sessions'])
  if abs(vm_sum - dev_vm - float(v['label', 'pilot2, excluded', 'VM h'])) > 0.06:
    raise SystemExit(f'TS_campaign: VM h by label {vm_sum} is not the device total {dev_vm} plus pilot2, excluded')
  # cost: recorded items grouped as the plan rows sum them, each item with the date of its row
  by_fu = collections.OrderedDict()
  for fu, item, usd, line in RECORDED:
    smoke = fu == 'FU6' and item == 'smoke tests'
    key = ('FU6 smoke tests' if smoke else 'FU6 inference' if fu == 'FU6' else fu)
    by_fu.setdefault(key, []).append((item, usd, plan_date(plan_lines, line)))
  sums = {n: u for n, u, _, _ in RECORDED_SUMS}
  for key, items in by_fu.items():
    tot = round(sum(float(u) for _, u, _ in items), 2)
    if key in sums and abs(tot - float(sums[key])) > 0.005:
      raise SystemExit(f'TS_campaign: {key} items add to {tot}, the row prints {sums[key]}')
    fu = key.split()[0]
    what = '; '.join(f'{recorded_name(i, fu)} {u} (row of {d})' for i, u, d in items)
    row('cost', 'recorded', (f'{fu}: ' if fu != 'tests' else 'engineering check: ') + what, usd=f'{tot:.2f}')
  row('cost', 'recorded', 'total of the recorded items', usd=f'{float(v["cost, recorded", "all", "recorded total (sum of the items above)"]):.2f}')
  for name, _ in ESTIMATED:
    q = lambda n: v['cost, estimated', name, n]   # noqa: E731
    row('cost', 'estimated', name, int(q('VM sessions')), vmh=h1(q('VM h')), usd=f'{float(q("list USD, estimate")):.2f}')
  row('cost', 'estimated', 'total of the estimated items',
      usd=f'{float(v["cost, estimated", "all", "estimated total (not recorded as spend)"]):.2f}')
  row('cost', 'total', 'campaign total through Follow-up 12, recorded plus estimated',
      usd=f'{float(v["cost", "all", "campaign total through Follow-up 12, recorded plus estimated"]):.2f}')
  df = pd.DataFrame(rows)
  heads = {'by label': 'By label', 'by device': 'By device (study processes)', 'total': 'Total',
           'cost': 'Cost: list prices, not a bill, with disks, storage, and network excluded'}
  trows = []
  for g, d in df.groupby('group', sort=False):
    trows.append({'scope': '\\GROUP ' + heads[g]})
    trows += d.drop(columns=['group']).to_dict('records')
  tdf = pd.DataFrame(trows).fillna('')
  write_table(out, 'TS_campaign', df, 'The campaign by label and by device: sessions, processes, samples, exit codes, '
              'process and VM hours; and its cost at list prices (recorded items with the dates of their plan rows, '
              # ISC round 10 of 2026-12-19: the description column is ragged right, as in TS_fu23 and
              # TS_provisioning, and the note spells out the OOM stops of the header
              'estimated items, total)', ROLE_CAMPAIGN, colspec='l>{\\raggedright\\arraybackslash}p{5.0cm}rrrrrrrr',
              tex_df=tdf,
              notes=['VM h covers VM start to deletion, and estimated cost prices VM h at list price. '
                     'Process wall h includes input preparation and compilation. OOM means out-of-memory. '
                     # ISC round 13 of 2026-12-19 (note 15 of Lorenzo): the list USD cells of the count rows and the
                     # count cells of the cost rows are empty because the other block gives them, so the sentence
                     # names the block and not "do not apply"; these cells are empty in both versions of EMPTY_CELL;
                     # the note has 43 words
                     + "Empty cells lie outside their block's scope."])
  return df


def table_provisioning(out, procs, vm, fz):
  """TS_provisioning: per label and arm, sessions, processes, machine type, zones or regions, provisioning model."""
  vs = vm.set_index('session')
  study_fz = fz[fz.kind.isin(STUDY_LABELS + ['feat'])]
  missing = [s for s in study_fz.session if s not in vs.index or not vs.loc[s, 'has_launch_record']]
  if missing:
    raise SystemExit(f'TS_provisioning: {len(missing)} study sessions without a launch record: {missing[:3]}')
  p = procs.copy()
  key = list(zip(p.device, p.config))
  bad = sorted({k for k in key if k not in ARM_BASE})
  if bad:
    raise SystemExit(f'TS_provisioning: no arm for (device, config) {bad}')
  p['arm'] = [ARM_BASE[k] + ARM_SUFFIX.get(lab, '') for k, lab in zip(key, p.kind)]
  per = p.groupby('session').arm.nunique()
  if (per != 1).any():
    raise SystemExit(f'TS_provisioning: sessions with more than one arm: {list(per[per != 1].index)[:3]}')
  p['provisioning'] = p.session.map(vs.provisioning)

  def prov_cell(sessions):
    c = collections.Counter()
    for s in sorted(sessions):          # session names start with their launch time: first model first
      c[vs.loc[s, 'provisioning']] += 1
    if len(c) == 1:
      return PROV_NAME[next(iter(c))], c
    return ', '.join(f'{PROV_NAME[k]} {n}' for k, n in c.items()), c

  def where(zones):
    zones = sorted(set(zones))
    regions = sorted({z.rsplit('-', 1)[0] for z in zones})
    if len(regions) == 1:
      return ', '.join(zones)
    return ', '.join(regions) + f' ({len(zones)} zones)'
  rows = []
  for lab in CAMPAIGN_ORDER[:-1]:
    if lab == 'feat':
      ss = sorted(study_fz[study_fz.kind == 'feat'].session)
      cell, _ = prov_cell(ss)
      rows.append({'label': lab, 'study': LABEL_STUDY[lab], 'arm': 'hosts', 'sessions': len(ss), 'processes': 0,
                   'machine type': ', '.join(sorted(set(vs.loc[ss, 'machine_type']))),
                   'zones or regions': where(vs.loc[ss, 'zone']), 'provisioning': cell})
      continue
    d = p[p.kind == lab]
    arms = sorted(set(d.arm), key=lambda a: (ARM_ORDER.index(a[:-len(ARM_SUFFIX[lab])] if lab in ARM_SUFFIX else a)))
    for arm in arms:
      a = d[d.arm == arm]
      ss = set(a.session)
      cell, c = prov_cell(ss)
      led = LEDGER_ARMS.get((lab, arm))
      if led is None or led[:2] != (len(ss), len(a)) or (led[2] is not None and led[2] != dict(c)):
        raise SystemExit(f'TS_provisioning {lab} {arm}: {len(ss)} sessions, {len(a)} processes, {dict(c)} against the '
                         f'ledger\'s {led}')
      rows.append({'label': lab, 'study': LABEL_STUDY[lab], 'arm': arm, 'sessions': len(ss), 'processes': len(a),
                   'machine type': ', '.join(sorted(set(a.machine.dropna()))), 'zones or regions': where(a.zone.dropna()),
                   'provisioning': cell})
  if {(r['label'], r['arm']) for r in rows if r['arm'] != 'hosts'} != set(LEDGER_ARMS):
    raise SystemExit('TS_provisioning: arms differ from campaign_scale.md 4.1')
  tot = collections.Counter(vs.loc[s, 'provisioning'] for s in study_fz.session)
  if dict(tot) != LEDGER_PROVISIONING:
    raise SystemExit(f'TS_provisioning: provisioning of the study sessions {dict(tot)}')
  rows.append({'label': 'all', 'study': 'study sessions that ran something', 'arm': '', 'sessions': len(study_fz),
               'processes': len(p), 'machine type': '',
               'zones or regions': f'{p.zone.dropna().str.rsplit("-", n=1).str[0].nunique()} regions, '
                                   f'{p.zone.dropna().nunique()} zones',
               'provisioning': ', '.join(f'{PROV_NAME[k]} {tot[k]}' for k in (S, F, X))})
  df = pd.DataFrame(rows)
  trows = []
  for lab, d in df.groupby('label', sort=False):
    if lab != 'all':
      trows.append({'arm': '\\GROUP ' + f'{lab}: {LABEL_STUDY[lab]}'})
    trows += d.drop(columns=['label', 'study']).assign(
        arm=[('all' if lab == 'all' else a if a in ('hosts', '') else prov_arm_name(a, lab)) for a in d.arm]
    ).to_dict('records')
  tdf = pd.DataFrame(trows).fillna('')
  write_table(out, 'TS_provisioning', df, 'Provisioning by arm and follow-up: sessions, processes, machine type, zones '
              'or regions, and provisioning model', ROLE_CAMPAIGN,
              colspec='lrrp{3.0cm}p{5.5cm}l', tex_df=tdf)
  return df


def log_census(out, procs, tmpl, tmpl_dev, has_clash):
  rows = []

  def add(section, item, scope, value, ledger=None):
    agree = '' if ledger is None else ('yes' if ledger == value else 'NO')
    rows.append({'section': section, 'item': item, 'device': scope, 'value': value,
                 'ledger': '' if ledger is None else ledger, 'agrees': agree})
    if agree == 'NO':
      NOTES.append(f'log_census: {section} {item} {scope}: {value} against the ledger\'s {ledger}')
  for i, dvc in enumerate(DEVICES + ['all']):
    p = procs if dvc == 'all' else procs[procs.device == dvc]
    lv = (lambda k: LEDGER_LEVELS[k][i]) if dvc != 'all' else (lambda k: None)
    add('level', 'processes', dvc, len(p))
    add('level', 'warning-level lines (absl W), compile logging excluded', dvc, int(p.W.sum()))
    add('level', 'compile-logging lines (absl W from dispatch.py, pxla.py)', dvc, int(p.Wc.sum()))
    add('level', 'error-level lines (absl E)', dvc, int(p.E.sum()))
    add('level', 'fatal lines (absl F)', dvc, int(p.F.sum()), 0)
    add('level', 'processes with any warning-level line, including compile logging', dvc, int(((p.W + p.Wc) > 0).sum()),
        lv('any warning-level line, including compile logging'))
    add('level', 'processes with any warning-level line, without compile logging', dvc, int((p.W > 0).sum()),
        lv('any warning-level line, without compile logging'))
    add('level', 'processes with any error-level line', dvc, int((p.E > 0).sum()), lv('any error-level line'))
  e0 = procs[procs.exit_code == 0]
  add('exit 0', 'processes', 'all', len(e0), 13495)
  add('exit 0', 'with a warning-level line', 'all', int(((e0.W + e0.Wc) > 0).sum()), 13495)
  add('exit 0', 'with an error-level line', 'all', int((e0.E > 0).sum()), 9323)
  add('exit 0', 'with no error-level line', 'all', int((e0.E == 0).sum()), 4172)
  add('exit 0', 'log ends with "Done running 1 fold jobs."', 'all', int(e0.done.sum()), 13495)
  add('exit 1', 'log has "Done running 1 fold jobs."', 'all', int(procs[procs.exit_code != 0].done.sum()), 0)
  for name, _ in CLASSES:
    for i, dvc in enumerate(DEVICES):
      p = procs[procs.device == dvc]
      n = int(p.classes.map(lambda c: name in c).sum())
      add('message class, processes', name, dvc, n, LEDGER_CLASSES.get(name, (None,) * 6)[i])
    add('message class, lines', name, 'all', int(procs.classes.map(lambda c: c.get(name, 0)).sum()),
        LEDGER_CLASS_LINES[name] if name != 'NotImplementedError: Not supported on <device>' else None)
  add('templates', 'distinct (severity, source, normalized message) templates', 'all', len(tmpl), 590)
  for w in WORDS + WORDS_EXPLAINED:
    hit = [k for k in tmpl if w in k[2].lower() or w in k[1].lower()]
    pr = collections.Counter()
    for k in hit:
      pr.update(tmpl_dev[k])
    add('word search', w, 'all', len(hit), 0 if w in WORDS else None)
    if hit:
      add('word search, lines', w, 'all', int(sum(tmpl[k] for k in hit)))
      add('word search, example template', w, 'all', ' | '.join(hit[0])[:150])
  for name, s in has_clash.items():
    add('has_clash', f'{name}: sample rows', 'all', s[0])
    add('has_clash', f'{name}: rows with has_clash not 0', 'all', s[1], 0)
  add('has_clash', 'all eleven analyses: sample rows', 'all', sum(s[0] for s in has_clash.values()), 65900)
  df = pd.DataFrame(rows)
  write_csv(out, 'log_census', df, ROLE_CAMPAIGN,
            'Log census of the run_alphafold.log of every frozen study process: lines and processes by severity and '
            'device, the message classes of campaign_scale.md 5.5, the word search over normalized templates, and '
            'has_clash over the sample rows of the eleven analyses with samples.csv. Absl severity is the leading letter '
            'of each line; compile logging is the JAX_LOG_COMPILES output the harness sets, logged at warning level')
  return df


# ---------------------------------------------------------------------------------------------------------------------
# C, D, E: exploratory mechanism counts, CPU flips, follow-up 12 post-cutoff targets

MECH = ['HW(V5,V6)', 'HW(V6,G)', 'HW(V6,GT)', 'RC(G)', 'DU', 'DET', 'PR(V6)', 'PR(G)', 'HWh(V6,G)']
LEDGER_MECH = {'HW(V5,V6)': (54, 14, 11, 2), 'HW(V6,G)': (62, 23, 10, 2), 'HW(V6,GT)': (67, 23, 12, 5),
               'RC(G)': (22, 4, 5, 2), 'DU': (41, 11, 8, 3), 'DET': (34, 5, 7, 2), 'PR(V6)': (19, 4, 3, 3),
               'PR(G)': (10, 3, 1, 1), 'HWh(V6,G)': (22, 6, 3, 1), 'nine contrasts': (331, 93, 60, 21)}


def mechanism_extra(out, ps):
  rows = []
  for c in MECH + ['nine contrasts']:
    g = ps[ps.contrast.isin(MECH)] if c == 'nine contrasts' else ps[ps.contrast == c]
    if c == 'nine contrasts':
      flips = big = 0
      for cc in MECH:
        h = ps[ps.contrast == cc]
        flips += int(h.flip_top1.sum())
        big += int((h.flip_top1 & (h.margin_a >= h.margin_a.median())).sum())
      med = float('nan')
    else:
      med = float(g.margin_a.median())
      flips, big = int(g.flip_top1.sum()), int((g.flip_top1 & (g.margin_a >= med)).sum())
    sf = int(g.flip_success.sum())
    snt = int((g.flip_success & ~g.flip_top1).sum())
    ftm = int(g.flip_matters.sum())
    led = LEDGER_MECH[c]
    got = (flips, big, sf, snt)
    rows.append({'contrast': c, 'seed pairs': len(g), 'top-1 flips': flips, 'median margin': med,
                 'flips at or above the median margin': big,
                 'share of flips at or above the median margin (%)': pc(big / flips) if flips else '',
                 'success flips': sf, 'flips that matter': ftm, 'success flips with no top-1 flip': snt,
                 'ledger (flips; at or above median; success flips; with no top-1 flip)': '; '.join(map(str, led)),
                 'agrees': 'yes' if got == led else 'NO'})
    if got != led:
      NOTES.append(f'mechanism_extra {c}: {got} against the ledger {led}')
    assert ftm == sf - snt
  df = pd.DataFrame(rows)
  write_csv(out, 'mechanism_extra', df, ROLE_EXPL + '; ledger-only numbers given a generator here',
            f'Exploratory, post hoc: from {MAINV2}/contrasts/pairs_seed.csv, per contrast: top-1 flips; flips at or above '
            'the contrast\'s median margin of the first condition (margin_a); success flips; flips that matter (success '
            'flips with a top-1 flip); success flips with no top-1 flip. The total over nine contrasts counts pairs that '
            'overlap across contrasts; the at-or-above count uses each contrast\'s own median')
  return df


OVERALL_CONTRASTS = [('HW(V5,V6)', ('V5', 'r1'), ('V6', 'r1')), ('HW(V6,G)', ('V6', 'r1'), ('G', 'r1')),
                     ('RC(G)', ('G', 'r1'), ('G', 'r2')), ('RC(V5)', ('V5', 'r1'), ('V5', 'r2')),
                     ('RC(V6)', ('V6', 'r1'), ('V6', 'r2'))]
LEDGER_OVERALL = {'HW(V5,V6)': 16}     # main_q1.md section 0: "V5 against V6 overall top-1 different on 16 of 60 targets"


def overall_top(s):
  """Per target: the overall top-ranked (seed, sample) over seeds 1 to 5 and whether it is a success, by the rule of
  analysis/contrasts.py (highest full-precision ranking_score over all seeds and samples, stable sort; a missing M1
  counts as not a success)."""
  out = {}
  for t, g in s.groupby('target'):
    if sorted(g.seed.unique()) != [1, 2, 3, 4, 5] or len(g) != 25:
      raise SystemExit(f'overall_top1: {t} has seeds {sorted(g.seed.unique())} and {len(g)} samples')
    if (g.ranking_score == g.ranking_score.max()).sum() != 1:
      raise SystemExit(f'overall_top1: tie at the top on {t}')
    b = g.sort_values(['ranking_score'], ascending=False, kind='mergesort').iloc[0]
    out[t] = ((int(b.seed), int(b['sample'])), bool(b.m1_success == True))  # noqa: E712
  return out


def overall_top1(out, main_samples):
  """Post hoc: targets whose overall top-1 over seeds 1 to 5 differs between the two sides, and whose success does."""
  rows = []
  for c, a, b in OVERALL_CONTRASTS:
    ta, tb = (overall_top(main_samples[(main_samples.platform == p) & (main_samples.repetition == r)]) for p, r in (a, b))
    if set(ta) != set(tb) or len(ta) != 60:
      raise SystemExit(f'overall_top1 {c}: target sets differ or are not 60')
    dt = sum(ta[t][0] != tb[t][0] for t in ta)
    ds = sum(ta[t][1] != tb[t][1] for t in ta)
    led = LEDGER_OVERALL.get(c)
    rows.append({'contrast': c, 'side a': f'{a[0]} {a[1]}', 'side b': f'{b[0]} {b[1]}', 'targets': len(ta),
                 'overall top-1 differs (targets)': dt, 'overall top-1 success differs (targets)': ds,
                 'success a (targets)': sum(v[1] for v in ta.values()), 'success b (targets)': sum(v[1] for v in tb.values()),
                 'ledger': '' if led is None else led, 'agrees': '' if led is None else ('yes' if led == dt else 'NO')})
    if led is not None and led != dt:
      NOTES.append(f'overall_top1 {c}: {dt} targets against the ledger\'s {led}')
  df = pd.DataFrame(rows)
  write_csv(out, 'overall_top1', df, ROLE_EXPL,
            f'Post hoc, main study: from {MAINV2}/samples.csv, per contrast, the targets (of 60) whose overall top-ranked '
            '(seed, sample) over seeds 1 to 5 differs between the two sides, and those whose overall top-1 success '
            'differs; ranking rule of analysis/contrasts.py (highest full-precision ranking_score over all seeds and '
            'samples; a missing M1 is not a success). RC uses r2 as side b. Ledger: main_q1.md section 0')
  return df


def embed_summary(out, emb):
  """Follow-up 2: relative L2 distance of the trunk embeddings per pair, over the rows that are not bit-identical."""
  rows = []
  for pair, g in emb.groupby('pair', sort=False):
    for rep in ('single', 'pair'):
      ident = g[f'{rep}_identical'].astype(str) == 'True'
      x = g.loc[~ident, f'{rep}_rel_l2'].astype(float)
      rows.append({'pair': pair, 'embedding': rep, 'targets': len(g), 'bit-identical': int(ident.sum()),
                   'not bit-identical': len(x), 'rel_l2 min': float(x.min()) if len(x) else float('nan'),
                   'rel_l2 median': float(x.median()) if len(x) else float('nan'),
                   'rel_l2 max': float(x.max()) if len(x) else float('nan')})
  df = pd.DataFrame(rows)
  write_csv(out, 'embed_summary', df, 'follow-up 2 (outside the pre-registered study); post hoc summary',
            f'Post hoc: from {AN}/embed_20261015/embeddings.csv, per pair and embedding (single, pair), the targets, '
            'how many are bit-identical, and min, median and max of the relative L2 distance over the rows that are not')
  return df


def cpu_flips(out, cpu_ps, main_samples):
  six = sorted(main_samples[main_samples.platform == 'C'].target.unique())
  rows = []
  for c in ('HW(V5,C)', 'HW(V6,C)'):
    g = cpu_ps[cpu_ps.contrast == c]
    on6 = g.target.isin(six)
    assert g.target.nunique() == 60 and g[on6].target.nunique() == 6
    for st in ('flip_top1', 'flip_success', 'flip_matters'):
      rows.append({'contrast': c, 'statistic': st, 'pairs': len(g), 'all 60 targets': int(g[st].sum()),
                   'on the 6 targets C ran in both sessions': int(g[on6][st].sum()),
                   'on the other 54 targets': int(g[~on6][st].sum())})
  df = pd.DataFrame(rows)
  t1 = df[df.statistic == 'flip_top1']
  got = list(zip(t1['all 60 targets'], t1['on the other 54 targets']))
  if got != [(21, 21), (19, 19)]:
    NOTES.append(f'cpu_flips: top-1 flips (all, on 54) {got} against the ledger (21, 21), (19, 19)')
  write_csv(out, 'cpu_flips', df, 'follow-up 4 (outside the pre-registered study); split post hoc',
            f'Follow-up 4: flips of HW(V5,C) and HW(V6,C) per (target, seed) pair ({AN}/cpu60_20261018/pairs_seed.csv), '
            f'in total, on the 6 targets C ran in both sessions ({", ".join(six)}; main-study C runs), and on the other 54')
  return df, six


def fu12_cutoff_targets(out, prec_ps, dates):
  post = set(dates[dates.post_cutoff.astype(str) == 'True'].pdb_id)
  assert len(post) == 39
  g = prec_ps[(prec_ps.contrast == 'HWh(V6,G)') & prec_ps.target.isin(post)]
  assert len(g) == 39 * 5
  rows = []
  for st, lab in (('flip_success', 'success flip'), ('flip_matters', 'flip that matters')):
    for r in g[g[st]].sort_values(['target', 'seed_a']).itertuples():
      rows.append({'contrast': 'HWh(V6,G)', 'targets': 'post-cutoff 39', 'seeds': '1 to 5', 'event': lab,
                   'target': r.target, 'seed': int(r.seed_a), 'top-1 flip': bool(r.flip_top1)})
  df = pd.DataFrame(rows)
  ev = {lab: list(zip(df[df.event == lab].target, df[df.event == lab].seed)) for lab in ('success flip', 'flip that matters')}
  want = {'success flip': [('7MGT', 1), ('7MGT', 4), ('7Q5I', 3), ('7U3J', 1)],
          'flip that matters': [('7MGT', 4), ('7Q5I', 3), ('7U3J', 1)]}
  if ev != want:
    NOTES.append(f'fu12_cutoff_targets: {ev} against consistency.md S9 {want}')
  write_csv(out, 'fu12_cutoff_targets', df, 'follow-up 12 (outside the pre-registered study); listing post hoc',
            f'Follow-up 12: HWh(V6,G) success flips and flips that matter on the 39 post-cutoff targets, seeds 1 to 5, with '
            f'target and seed ({AN}/prec5_20261107/pairs_seed.csv; post-cutoff from {MAINV2}/contrasts/release_dates.csv)')
  return df


# ---------------------------------------------------------------------------------------------------------------------
# Captions: sentence text is constant, every number comes from the drawn values

def captions(out, d):
  fr, q, quint, logit, pert, sc, con = d['forest'], d['ecdf'], d['quint'], d['logit'], d['pert'], d['seed'], d['main_con']
  main_c = d['main_samples'][d['main_samples'].platform == 'C']
  cap = collections.OrderedDict()
  hw = fr[fr.kind == 'HW']
  t1, sf = hw[hw.statistic == 'flip_top1'], hw[hw.statistic == 'flip_success']
  dd = fr[fr.kind == 'HW minus RC']
  dt1, dsf = dd[dd.statistic == 'flip_top1'], dd[dd.statistic == 'flip_success']
  exc = dt1[dt1.ci_low <= 0]
  if len(exc) != 1:
    raise SystemExit(f'Fig. 2 caption: {len(exc)} top-1 differences with an interval reaching 0')
  e = exc.iloc[0]
  n0 = int(((dsf.ci_low <= 0) & (dsf.ci_high >= 0)).sum())
  # a row without a band: its reference is 0.0 [0.0, 0.0] (not drawn), or the pair has no recompilation row
  # Style round of 2026-11-19: the caption describes what is drawn; the ranges of the rates (Results, the main study's
  # decision) and the exception L4 vs A100 (Results, beyond the main study) are in the text
  # Options round of 2026-11-19 (Fig. 1 B): the legend and the axes give the markers, the band and the unit; the
  # token ranges of FU10 are in Supplementary Table S8 (the follow-ups), and a row without a band is a rate of 0
  # (Table II) or an arm that ran once (the dagger of the legend)
  # ISC round 4 of 2026-12-09: description only, with a verb in each sentence (44 words); the band of FU4 and FU12
  # (recompilation on the L4 in the main study, seeds 1 to 5, default precision) is stated in Results IV-D
  # ISC round 4 of 2026-12-09 (layout E): the legend names the band (larger recompilation rate of the pair), and
  # Results IV-D says which recompilation the FU4 and FU12 bands show, so the caption no longer describes the band
  cap['capFigForest'] = (
      # ISC round 8 of 2026-12-17: rows without a band are explained; "between platforms" is in the axis labels
      'Panels plot top-1 flips (a) and success flips (b), with 95\\% intervals over targets. FU denotes a follow-up. '
      'Bands at 0 are omitted. FU1 success is a DockQ score~\\cite{basu2016dockq,mirabello2024dockq2} of at least 0.23. '
      'FU4 and FU12 bands use main-study L4 recompilation.')
  # ISC round 4 of 2026-12-09 (P1, finding FLOW F05 on layout E): the band of FU4 and FU12 is said here again (forest_rows: their reference
  # rows are RC(G) of the main study, seeds 1 to 5, default precision), because Results IV-D no longer explains how to
  # read the floats; 42 words without the citation (at most 43)
  FOREST_RANGES[:] = [pc(t1.estimate.min()), pc(t1.estimate.max()), pc(sf.estimate.min()), pc(sf.estimate.max())]
  if e.pair != 'HW(G,A)':
    raise SystemExit(f'Fig. 2 caption: the supplementary table cited is follow-up 3\'s, but the exception is {e.pair}')
  qq = q.set_index('contrast')
  med = {c: pick(con, contrast=c, statistic='m4_ligand_rmsd_median') for c in ('HW(V5,V6)', 'HW(V6,G)', 'SD(V6)')}
  r1, r2 = (float(med['SD(V6)'].estimate) / float(med[c].estimate) for c in ('HW(V5,V6)', 'HW(V6,G)'))
  bits = [pick(con, contrast=c, statistic='bit_identical_fraction') for c in ('HW(V5,V6)', 'HW(V6,G)')]
  assert all(float(b.estimate) == 0 for b in bits) and len({int(b.n) for b in bits}) == 1
  tail = max(qq.loc['HW(V5,V6)', 'max'], qq.loc['HW(V6,G)', 'max'])
  rc5 = [pick(con, contrast=c, statistic='bit_identical_fraction').estimate for c in ('RC(V5)', 'RC(V6)')]
  assert rc5 == [1.0, 1.0]
  ntg = d['ligand_targets']
  cap['capFigEcdf'] = (
      'The figure plots the cumulative distribution of the ligand RMSD between paired samples for two platform '
      'pairs, recompilation on the L4, and a change of seed on the v6e. Zeros are drawn at 0.0001~\\AA{}.')
  lo = {c: pick(logit, contrast=c) for c in ('HW(V5,V6)', 'HW(V6,G)')}
  pe = {c: pick(pert, contrast=c) for c in ('HW(V5,V6)', 'HW(V6,G)')}
  top = {c: quint[(quint.contrast == c) & (quint.quintile == quint.quintile.max())].iloc[0] for c in ('HW(V5,V6)', 'HW(V6,G)')}
  nq = sorted(set(quint[quint.contrast.isin([c for c, *_ in MARGIN_SERIES])].n))
  assert len(nq) == 1, nq

  def orr(r):
    return f'{r.odds_ratio_per_tenfold_margin:.2f} [{r.odds_ratio_ci_low:.2f}, {r.odds_ratio_ci_high:.2f}]'

  def dm(r):
    return f'{r.delta_over_mu:.2f} [{r.ratio_ci_low:.2f}, {r.ratio_ci_high:.2f}]'
  # ISC version of 2026-12-08 (reading of 2026-12-06, items AP19 and M55): full sentences, and "post hoc" as in the
  # assets' role (README: exploratory, post hoc, specified after the main results were read)
  cap['capFigMargin'] = (
      'This analysis is exploratory and post hoc. The figure plots the top-1 flip rate per prediction by quintile of the '
      f'first condition\'s ranking margin, with 95\\% intervals over targets. Each quintile holds {nq[0]} pairs '
      'of predictions. Points are offset sideways to avoid overlap.')
  pp = pert.set_index('contrast')

  def po(c):
    return f'{pc(pp.loc[c, "predicted_flip_rate"])}\\% against {pc(pp.loc[c, "observed_flip_rate"])}\\%'
  under = [c for c in pp.index if pp.loc[c, 'observed_ci_low'] > pp.loc[c, 'predicted_flip_rate']]
  if sorted(under) != sorted(['HW(V5,V6)', 'RC(G)', 'DET', 'DU']):
    raise SystemExit(f'Fig. 4 caption: observed interval above the model for {under}')
  npair = sorted(set(pp.n_seed_pairs.astype(int)))
  if npair != [300]:
    raise SystemExit(f'Fig. 4 caption: seed pairs {npair}')
  key = pd.read_csv(out / 'tables' / 'fig4_perturbation.csv').sort_values('number')
  # Style round of 2026-11-19: what is drawn only; the reading (the rate grows with the shift, platform pairs and
  # arithmetic changes on one curve, descriptive and not causal) is in the text of the main paper and the supplement
  # Options round of 2026-11-19 (Fig. 3 A): the key of the numbered points is drawn in the figure (fig_perturbation),
  # the markers are in its legend, the Follow-up 12 points and the model in the supplement's Analysis (c); the
  # appendix figure (Fig. 3) and the supplement's copy (Fig. S4) have the same caption
  if len(key) != 9 or len(PERT_HW + PERT_ONE) != 9:
    raise SystemExit(f'Fig. 3 caption: {len(key)} numbered points, the caption says nine')
  # v2c of 2026-11-26 (B19/T7): the three Follow-up 12 points at five seeds named again (row of 2026-11-10, r.309 (1)
  # on main: "the caption says so"; the sentence was dropped in 9552550)
  # v2k of 2026-11-27 (meta M-04, R-2): all nine points use seeds 1 to 5 (n_seed_pairs 300 each); the three precision
  # contrasts take seeds 3 to 5 from Follow-up 12
  five = sorted(int(n) for n in key[key.contrast.isin(['PR(V6)', 'PR(G)', 'HWh(V6,G)'])].number)
  if len(five) != 3 or set(key.n_seed_pairs) != {300}:
    raise SystemExit('Fig. 3 caption: not every point uses seeds 1 to 5 any more')
  # ISC version of 2026-12-08 (reading of 2026-12-06, items AP19, M55, and AP10): full sentences, "post hoc", and the
  # model named as each document names it: the main text's "simple model" (Section IV-C) in the appendix, the
  # supplement's two-sample model of Analysis (c) in the supplement; the legend says "Simple model"
  pert_text = ('The figure plots the top-1 flip rate of nine contrasts against the median difference in ranking score, '
               'divided by the median ranking margin. ')
  pert_end = (f'All points use seeds 1 to 5, and points {five[0]}, {five[1]}, and {five[2]} take seeds 3 to 5 from '
              'Follow-up 12. Bars are 95\\% bootstrap intervals over targets.')
  pert_open = 'This analysis is exploratory and post hoc, and we specified it after we had read the main results. '
  # round 4 of 2026-12-09 (CAPS1, with CAPB Fig2): what is drawn only; the axes, the model, and the seeds are in
  # the axis labels, the legend, and Analysis (c)
  cap['capFigPerturbation'] = ('This analysis is exploratory and post hoc. Each point gives one of nine contrasts, '
                               f'and points {five[0]}, {five[1]}, and {five[2]} take seeds 3 to 5 from Follow-up 12. '
                               'Bars are 95\\% intervals over targets.')
  # ISC round 4 of 2026-12-09: the figure is in the body (Fig. 2); description and status only (41 words). The axes
  # name the two quantities, the legend names the model, and Section IV-C describes the model
  # second pass of the same round (35 words, the proposal of the caption reading of 2026-12-09)
  # the decided sentence on the x axis stays while the figure is printed (45 words)
  # ISC round 4 of 2026-12-09 (layout E): at most 43 words; the seeds of points 4, 6, and 7 (seeds 3 to 5 from
  # Follow-up 12) stay in the supplement's caption of the same figure (capFigPerturbation)
  # ISC round 4 of 2026-12-09 (P1, finding BEN F13 on layout E): the caption says the seeds of the nine points (all use seeds 1 to 5;
  # assets/isc/tables/fig4_perturbation.csv, n_seed_pairs 300 each), 42 words
  # ISC round 8 of 2026-12-17: the source of seeds 3 to 5 of three points instead of the seeds of all nine
  # ISC round 19 of 2026-12-20: the axis is the median of the absolute score differences; "x-axis" as in the supplement
  cap['capFigPerturbationApp'] = ('This analysis is exploratory and post hoc. The x-axis is the median absolute ranking-score '
                                  f'difference divided by the median ranking margin. Points {five[0]}, {five[1]}, and {five[2]} '
                                  'take seeds 3 to 5 from Follow-up 12. Bars are 95\\% intervals over targets.')
  inside = sc[(sc.ci_low >= -0.02) & (sc.ci_high <= 0.02)]
  if list(inside.n_seeds) != [2]:
    raise SystemExit(f'Fig. 5: criterion met at n = {list(inside.n_seeds)}')
  r2 = sc[sc.n_seeds == 2].iloc[0]
  later = sc[sc.n_seeds >= 3]
  assert ((later.ci_low < -0.02) | (later.ci_high > 0.02)).all()
  one = 100 / int(sc.n_targets.iloc[0])
  # Style round of 2026-11-19: what is drawn only; the range of the estimate, the answer 2 and its instability, and
  # the resolution of one target (1.67 points) are in the text
  # Options round of 2026-11-19 (Fig. 4 B): the diamond at n = 2 and its interval are written in the figure
  # ISC version of 2026-12-08 (reading of 2026-12-06, items AP14 and M55; R15-15, R13-19): full sentences, italic n,
  # and the hyphen of the compound adjective
  cap['capFigSeeds'] = (
      # ISC round 4 of 2026-12-09 (35 words): the unit is on the y axis, and the band is labeled in the figure and
      # defined in Methods (III-C)
      'Follow-up 8 lies outside the pre-registered study. The figure plots the v5e minus L4 difference in the success '
      'rate of the main output over the first $n$ seeds, with 95\\% intervals over '
      f'{int(sc.n_targets.iloc[0])} targets.')
  SEEDS_FACTS[:] = [spc(sc.estimate.min()), spc(sc.estimate.max()), f'{one:.2f}']
  if d.get('reserve'):
    c = d['cost']
    c = c[(c.cache == 'fresh') & (c.bucket == 1024)].set_index('platform')

    def u(p, col):
      return usd3(c.loc[p, f'median_usd_per_structure_{col}'])
    cap['capFigCost'] = (
        'Per structure, one target, one seed, five samples, fresh cache. At bucket 1024 the cost was '
        f'{u("V5", "standard")} USD on demand, {u("V5", "spot")} Spot and {u("V5", "flex_start")} Flex-start on the '
        f'v5e; {u("V6", "standard")}, {u("V6", "spot")} and {u("V6", "flex_start")} on the v6e; {u("G", "standard")} '
        f'and {u("G", "spot")} on the L4; {u("GT", "standard")} and {u("GT", "spot")} on the L4 Triton arm. All runs were '
        'on demand: Spot and '
        'Flex-start figures are list prices read on 8 and 9 October 2026 applied to these times, excluding VM setup, '
        'idle time and boot disk. Google publishes no Flex-start price for g2-standard-8.')
    rr = d['large_rule'].set_index('pair')
    cap['capFigSize'] = (
        'Follow-up 10, outside the pre-registered study: for both primary pairs, top-1 flip minus recompilation showed no '
        'size difference detected at this sample size: large minus control, '
        f'{tex(diff_ci(rr.loc["HW(V5,V6)"]))} points for the v5e-v6e rate minus recompilation on the v5e and '
        f'{tex(diff_ci(rr.loc["HW(V6,G)"]))} points for the v6e-L4 rate minus recompilation on the v6e '
        f'(interval widths {pc(rr.loc["HW(V5,V6)"].interval_width)} and {pc(rr.loc["HW(V6,G)"].interval_width)}).')
  # numbers that left the captions on 2026-11-19 (style round) and that the text now prints; the text's % src cites
  # this file
  write_csv(out, 'caption_moved', pd.DataFrame(
      [{'figure': 'Fig. 1 (forest)', 'quantity': q, 'value': v} for q, v in
       zip(('top-1 flip, lowest pair (%)', 'top-1 flip, highest pair (%)', 'success flip, lowest pair (%)',
            'success flip, highest pair (%)'), FOREST_RANGES)] +
      [{'figure': 'Fig. 4 (seeds)', 'quantity': q, 'value': v} for q, v in
       zip(('difference, lowest estimate (points)', 'difference, highest estimate (points)', 'one target (points)'),
           SEEDS_FACTS)]), 'captions', 'numbers that left the figure captions on 2026-11-19 and that the text prints')
  lines = ['% Figure and table captions for the ISC paper. Generated by analysis/paper_assets_isc.py; do not edit.',
           '% Each macro holds the caption text after "Fig. N." (LaTeX adds the label).']
  for k, v in list(cap.items()) + list(CAPTIONS.items()):
    lines.append(f'\\newcommand{{\\{k}}}{{{tie_pairs(v)}}}')     # R93: pairs never break
  body = '\n'.join(lines) + '\n'
  no_em_dash(body, 'captions.tex')
  for w in ('chip effect', 'caused by near-ties', 'two seeds suffice', 'no size dependence', 'unchanged', 'no effect'):
    if w in body:
      raise SystemExit(f'captions.tex: forbidden phrase "{w}"')
  (out / 'captions.tex').write_text(body)
  ASSETS['captions.tex'] = ('all', 'one \\newcommand per figure and table caption')
  return cap


# ---------------------------------------------------------------------------------------------------------------------

def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--main', default=str(base.main_checkout()))
  ap.add_argument('--out')
  ap.add_argument('--reserve', action='store_true', help='also write reserve figures R1 (cost) and R2 (size)')
  # ISC round 13 of 2026-12-19 (note 10 of Lorenzo): the sign of the cells that do not apply, empty by default
  ap.add_argument('--empty-cell', choices=('', 'n/a'), default=EMPTY_CELL,
                  help='sign of a cell where the measure does not apply: empty (default) or n/a')
  args = ap.parse_args()
  globals()['EMPTY_CELL'] = args.empty_cell
  main_dir = pathlib.Path(args.main).expanduser().resolve()
  out = pathlib.Path(args.out).expanduser() if args.out else main_dir / 'results' / 'paper_assets_isc'
  out.mkdir(parents=True, exist_ok=True)
  load_freeze(main_dir)
  # analysis outputs
  con = {k: read(main_dir, f'{v}/contrasts.csv') for k, v in FOLDERS.items()}
  hwrc = {k: read(main_dir, f'{v}/hw_minus_rc.csv') for k, v in FOLDERS.items()}
  assert 'primary_v2' in FOLDERS['main']
  sfold = {'main': MAINV2, 'ppi': f'{AN}/ppi_20261015', 'a100': f'{AN}/a100_20261018', 'cpu60': f'{AN}/cpu60_20261018',
           'msa': f'{AN}/msa_20261102', 'sw': f'{AN}/sw_20261102', 'seeds': f'{AN}/seeds_20261102',
           'h100': f'{AN}/h100_20261104', 'repl': f'{AN}/repl_20261106', 'prec5': f'{AN}/prec5_20261107',
           'large': f'{AN}/large_20261108'}
  samples = {k: read(main_dir, f'{v}/samples.csv') for k, v in sfold.items()}
  # an arm has r2 when every target that it ran as r1 also ran as r2 (FU10: r2 on 20 of 68 targets on each TPU)
  has_r2 = {(k, p): set(s[(s.platform == p) & (s.repetition == 'r1')].target)
            <= set(s[(s.platform == p) & (s.repetition == 'r2')].target)
            for k, s in samples.items() for p in s.platform.unique()}
  other = {'memlimit': read(main_dir, f'{AN}/memlimit_20261014/processes.csv'),
           'embed': read(main_dir, f'{AN}/embed_20261015/versus_main.csv'),
           'feat_decision': json.loads(text(main_dir, f'{AN}/feat_20261018/decision.json')),
           'feat_hosts': read(main_dir, f'{AN}/feat_20261018/hosts.csv')}
  runs_tab = fig1_runs(samples, other)
  plt, save = figure_saver(out)
  a100s, h100s = samples['a100'], samples['h100']
  runs = {'table': runs_tab, 'A': (a100s[a100s.platform == 'A'].device_kind.iloc[0],
                                   a100s[a100s.platform == 'A'].machine_type.iloc[0]),
          'H': (h100s.device_kind.iloc[0], h100s.machine_type.iloc[0])}
  table_runs(out, runs, samples['main'], con['main'], samples['large'])
  for stale in ('figures/fig1_design.pdf', 'figures/fig1_design.png', 'tables/TI_arms_primary_note.tex'):
    (out / stale).unlink(missing_ok=True)     # Fig. 1 became Table I(b) on 2026-11-11
  fr = forest_rows(con, hwrc, has_r2)
  fig_forest(out, save, plt, fr)
  pairs = read(main_dir, f'{MAINV2}/contrasts/pairs_sample.csv', usecols=['contrast', 'target', 'm4_ligand_rmsd'])
  q = fig_rmsd_ecdf(out, save, plt, pairs)
  quint = read(main_dir, f'{EXPL}/a_margin_quintiles.csv')
  fig_margin(out, save, plt, quint)
  pert, pert_five = pert_table(main_dir)
  fig_perturbation(out, save, plt, pert)
  table_pert_five(out, pert_five)
  q3 = read(main_dir, f'{AN}/seeds_20261102/q3.csv')
  sc = fig_seeds(out, save, plt, q3)
  # v2o of 2026-11-28: the supplement's variants, 7.16 in wide (SUPP_WIDE), with their text at 8 pt, the size of the
  # supplement's other figures (decision of Lorenzo, 28 November 2026); the column figures keep FS
  with plt.rc_context({k: SUPP_WIDE_FS for k in FS_KEYS}):
    fig_rmsd_ecdf(out, save, plt, pairs, wide=True)
    fig_margin(out, save, plt, quint, wide=True)
    fig_perturbation(out, save, plt, pert, wide=True)
    fig_seeds(out, save, plt, q3, wide=True)
  cost = read(main_dir, f'{MAINV2}/cost/cost_summary.csv')
  large_rule = read(main_dir, f'{AN}/large_20261108/reading_rule.csv')
  if args.reserve:
    fig_cost(out, save, plt, cost)
    fig_size(out, save, plt, hwrc['large'], large_rule)
  # tables
  prices = read(main_dir, 'cloud/prices.csv')
  table_arms(out, samples, prices)
  table_headline(out, con['main'], hwrc['main'], main_dir)
  gpu_cost, gpu_mem = gpu_followup_cost(main_dir, prices)
  used = read(main_dir, f'{MAINV2}/cost/prices_used.csv')
  main_dates = sorted(set(used.read_on.astype(str)))
  fu_dates = {k: sorted(set(prices[prices.platform == k].read_on.astype(str))) for k in ('a100', 'h100')}
  price_dates = {'main': main_dates, 'a100': fu_dates['a100'], 'h100': fu_dates['h100']}
  sys.path.insert(0, str(REPO / 'analysis'))
  import cost as costmod  # noqa: E402
  table_q2(out, cost, read(main_dir, f'{MAINV2}/cost/memory.csv'), read(main_dir, f'{AN}/memlimit_20261014/summary.csv'),
           gpu_cost, gpu_mem, price_dates=price_dates, batch1024=costmod.batch_sizes('subset')(1024),
           memlimit_ah=memlimit_ah_summary(main_dir), warm_th=warm_th_summary(main_dir))
  dates = read(main_dir, f'{MAINV2}/contrasts/release_dates.csv')
  prec_ps = read(main_dir, f'{AN}/prec5_20261107/pairs_seed.csv')
  fu12 = fu12_cutoff_targets(out, prec_ps, dates)
  cross = text(main_dir, CROSS_SESSION).rstrip('\n').splitlines()
  if cross[-1] != CROSS_SESSION_LINE:
    raise SystemExit(f'{CROSS_SESSION}: last line is "{cross[-1]}"')
  seeds_answer = json.loads(text(main_dir, f'{AN}/seeds_20261102/answer.json'))
  if seeds_answer['all 60']['answer'] != 2:
    raise SystemExit('seeds answer.json changed')
  t4 = {'ppi_con': con['ppi'], 'ppi_hw': hwrc['ppi'], 'embed': read(main_dir, f'{AN}/embed_20261015/embeddings.csv'),
        'a100_hw': hwrc['a100'], 'cpu_hw': hwrc['cpu'], 'fu03_a6': read(main_dir, f'{FU03_A6}/results.csv'), 'cpu_con': con['cpu'],
        'main_con': con['main'], 'main_hw': hwrc['main'], 'cross_line': cross[-1],
        'feat_decision': other['feat_decision'], 'msa_hw': hwrc['msa'],
        'msa_rule': read(main_dir, f'{AN}/msa_20261102/reading_rule.csv'),
        'sw_con': read(main_dir, f'{AN}/sw_20261102/contrasts.csv'),
        'sw_cmp': read(main_dir, f'{AN}/sw_20261102/comparisons.csv'),
        'sw_rule': read(main_dir, f'{AN}/sw_20261102/reading_rule.csv'), 'seeds_answer': seeds_answer, 'q3': q3,
        'h100_hw': hwrc['h100'], 'large_rule': large_rule, 'repl_rule': read(main_dir, f'{AN}/repl_20261106/reading_rule.csv'),
        'repl_hw': hwrc['repl'], 'prec_hw': hwrc['prec'], 'prec_rule': read(main_dir, f'{AN}/prec5_20261107/reading_rule.csv')}
  fu1314_rows(main_dir)
  fu15_tables(out, main_dir)
  fu16_tables(out, main_dir)
  fu17_tables(out, main_dir)
  fu18_table(out, main_dir)
  fu19_table(out, main_dir)
  fu20_table(out, main_dir)
  fu21_table(out, main_dir)
  fu22_table(out, main_dir)   # paper v3: follow-ups 22 to 27, before table_followups reads their rows
  fu23_table(out, main_dir)
  fu24_table(out, main_dir)
  fu25_table(out, main_dir)
  fu26_table(out, main_dir)
  fu27_table(out, main_dir)
  fu28_table(out, main_dir)   # paper v3 of 2026-12-06: follow-up 28, before table_followups reads its row
  fu29_table(out, main_dir)   # ISC round 9 of 2026-12-19: follow-ups 29 to 33, before table_followups reads their rows
  fu30_table(out, main_dir)
  fu31_table(out, main_dir)
  fu32_table(out, main_dir)
  fu33_table(out, main_dir)
  fu22_27_runs(out, main_dir)
  table_followups(out, t4, fu12)
  table_fu03_q3_memory(out, read(main_dir, f'{AN}/a100_20261018/q3.csv'),
                      read(main_dir, f'{AN}/a100_20261018/memory.csv'))
  table_fu03_s11(out, main_dir)
  rules =table_rules(out, read(main_dir, f'{RANKING}/seed_consensus.csv'), read(main_dir, f'{RANKING}/tie_tolerance.csv'),
                      read(main_dir, f'{RANKING}/rounded.csv'), read(main_dir, f'{RANKING}/model.csv'),
                      read(main_dir, f'{RANKING}/cost.csv'))
  table_campaign_sim(out, read(main_dir, f'{CAMPAIGN}/campaign.csv'), read(main_dir, f'{CAMPAIGN}/references.csv'),
                     main_dir)
  fu13 = fu13_assets(out, save, plt, main_dir)
  fu14_tables(out, main_dir)
  table_beyond(out, main_dir)
  table_repro(out, main_dir)
  table_e_summary(out, main_dir)
  table_m4_m5(out, con['main'])
  table_returned(out, main_dir)
  table_rare(out, main_dir)
  table_winners(out, main_dir)
  table_winners_ext(out, main_dir)
  table_pb_flips(out, main_dir)
  table_best25(out, main_dir)
  table_gtat(out, main_dir)
  table_detpairs(out, main_dir)
  table_pilot_decision(out, main_dir)     # ISC round 20 of 2026-12-20: inputs of the pilot decision
  table_mainout(out, main_dir)
  table_ties11(out, main_dir)
  if fu13:
    print(f'follow-up 13 assets from {fu13["dir"]}', flush=True)
  # C, D
  ps = read(main_dir, f'{MAINV2}/contrasts/pairs_seed.csv')
  mechanism_extra(out, ps)
  cpu_flips(out, read(main_dir, f'{AN}/cpu60_20261018/pairs_seed.csv'), samples['main'])
  overall_top1(out, samples['main'])
  embed_summary(out, t4['embed'])
  # A, B
  fz_all = read(main_dir, f'{FREEZE_DIR}/sessions.tsv', sep='\t')
  fz = fz_all[~fz_all.kind.isin(LATER_LABELS)].reset_index(drop=True)     # the 295 sessions the counts cover
  fz_old = read(main_dir, f'{COUNT_FREEZE_DIR}/sessions.tsv', sep='\t')
  if list(fz.session) != list(fz_old.session) or list(fz.kind) != list(fz_old.kind):
    raise SystemExit(f'{FREEZE_DIR}: its sessions without {LATER_LABELS} are not those of freeze 68923012')
  if set(fz_all.kind) - set(fz.kind) != set(LATER_LABELS):
    raise SystemExit(f'{FREEZE_DIR}: labels {sorted(set(fz_all.kind) - set(fz.kind))}, expected {LATER_LABELS}')
  inv = read(main_dir, 'results/release/inventory/sessions.csv')
  kinds_fz = dict(zip(fz.session, fz.kind))
  print('walking the frozen study sessions ...', flush=True)
  procs, tmpl, tmpl_dev = walk_study(main_dir, kinds_fz)
  vm = vm_hours(main_dir, kinds_fz, dict(zip(inv.session, inv.kind)), prices)
  plan_lines = text(main_dir, PLAN).splitlines()
  print('walking the later sessions of the final freeze ...', flush=True)
  later = walk_later(main_dir, fz_all)
  cc = campaign_counts(out, main_dir, procs, vm, fz, plan_lines, later=later, fz_all=fz_all)
  table_campaign(out, cc, procs, fz, plan_lines)
  table_provisioning(out, procs, vm, fz)
  has_clash = {k: (len(s), int((s.has_clash.fillna(0) != 0).sum())) for k, s in samples.items()}
  log_census(out, procs, tmpl, tmpl_dev, has_clash)
  # captions
  lg = read(main_dir, f'{AN}/large_20261108/samples.csv', usecols=['target', 'num_tokens'])
  lc = con['large']
  ntok = lg.groupby('target').num_tokens.first()
  large_tokens = (1025, 1536, 1024)     # the group definitions of follow-up 10 (row of 2026-11-04), checked here
  lt = lc[(lc.contrast == 'HW(V5,V6)') & (lc.targets == 'all') & (lc.statistic == 'flip_top1')]
  big = ntok[ntok > 1024]
  assert len(big) == int(lt[lt.group == 'large'].n_targets.iloc[0]) and big.max() <= 1536
  assert int((ntok <= 1024).sum()) == int(lt[lt.group == 'control'].n_targets.iloc[0])
  NOTES.append(f'FU10 token counts: large targets {int(big.min())} to {int(big.max())} tokens, controls up to '
               f'{int(ntok[ntok <= 1024].max())}; the text (IV-D) and Supplementary Table S8 print the group definitions 1025--1536 and at most 1024.')
  ls = samples['large']
  cap_data = {'forest': fr, 'ecdf': q, 'quint': quint, 'logit': read(main_dir, f'{EXPL}/a_logistic.csv'),
              'pert': pert, 'seed': sc, 'main_con': con['main'],
              'main_samples': samples['main'], 'seeds_answer': seeds_answer, 'large_tokens': large_tokens,
              'large_r2_targets': ls[(ls.platform == 'V5') & (ls.repetition == 'r2')].target.nunique(),
              'large_targets': ls.target.nunique(), 'reserve': args.reserve, 'cost': cost, 'large_rule': large_rule,
              'ligand_targets': pairs[(pairs.contrast == 'HW(V5,V6)') & pairs.m4_ligand_rmsd.notna()].target.nunique()}
  captions(out, cap_data)
  if CLIPPED:
    raise SystemExit(f'text cut at the figure edges: {CLIPPED}')
  # sources and README
  lines = ['path\tsha256\tin_freeze']
  for p, h in sorted(SOURCES.items()):
    fr_ = f'yes (freeze {FREEZE_ID[:8]})' if FROZEN.get(p) == h else (f'manifest of freeze {FREEZE_ID[:8]}' if p == (
        f'{FREEZE_DIR}/manifest_sha256.tsv') else 'no')
    lines.append(f'{p}\t{h}\t{fr_}')
  (out / 'sources.tsv').write_text('\n'.join(lines) + '\n')
  readme = ['# Paper assets, ISC 2027 paper', '',
            'Generated by analysis/paper_assets_isc.py (specification: paper/research/figures_guide.md sections 2, 5, 6, 8; '
            'amendments: paper/research/decisions.md). sources.tsv lists every input with its SHA-256, including the Arial '
            'font file the PDFs embed and every run record and log read for the campaign counts and the log census; files '
            f'under results/af3/ of frozen sessions are checked against freeze {FREEZE_ID[:8]} before any output is written.', '',
            'Figures: vector PDF for the paper, PNG for review only. Widths 3.5 or 7.16 in, Arial 9 pt, TrueType embedded. '
            'Each figure has a CSV twin under tables/. Captions are in captions.tex as \\newcommand macros; numbers are '
            'formatted from the drawn values.', '',
            'Derived numbers computed here: Fig. 2 caption ranges and counts (over the rows drawn); Fig. 3 ratios (SD(V6) '
            'median over each HW median, rounded), zero share, tail maximum; Fig. 5 the n at which the interval lies '
            'within plus or minus 2 points; Table IV counts (FU1 pairs, FU2 targets, FU11 reading cells, FU12 targets); '
            'all of campaign_counts.csv, log_census.csv, mechanism_extra.csv, cpu_flips.csv, fu12_cutoff_targets.csv, '
            'overall_top1.csv, embed_summary.csv; Fig. 3 at_least_1A and at_least_2A; TS_campaign and TS_provisioning '
            '(from the campaign records).', '',
            'Each line: asset, [role], what it shows.', '']
  readme += [f'- `{k}` [{role}]: {what}' for k, (role, what) in ASSETS.items()]
  readme += ['', '## Checks and disagreements with the ledgers', '']
  readme += [f'- {n}' for n in NOTES] or ['- none']
  body = '\n'.join(readme) + '\n'
  no_em_dash(body, 'README.md')
  (out / 'README.md').write_text(body)
  print(f'{len(ASSETS)} assets, {len(SOURCES)} inputs -> {out}')
  for n in NOTES:
    print('NOTE', n)


if __name__ == '__main__':
  main()
