"""Save-time steps of relabel_figures.py that make the supplement figures F1 to F15 readable at their printed width
(style round of 2026-11-20), and the dump of the drawn data that shows the steps change no drawn value.

Imported by the boot script that relabel_figures.py runs around each generator; never run alone. Layout only: no step
here changes a drawn value (line data, error bars, bars, points, limits, the strings of texts).
"""
import json
import math

TEXTWIDTH_PT = 516.0     # \textwidth of the supplement (onecolumn IEEEtran)
MIN_PT = 8.0             # smallest printed text
# Markers in order of first appearance of a series label ('x' is kept free: F8 marks a failed size with it), dashes for
# lines without markers, hatches for bars
MARKERS = ['o', 's', '^', 'D', 'v', 'P', '<', '>', 'p', 'h']
DASHES = ['-', (0, (5, 2)), (0, (1, 1.5)), (0, (6, 1.5, 1, 1.5)), (0, (10, 2)), (0, (3, 1.5, 1, 1.5, 1, 1.5))]
HATCHES = ['', '///', '...', 'xxx']
HATCH_LW = 0.6           # line width (pt) of every hatch, bars and legend keys alike
HATCH_COLOR = 'black'
# ISC round 6 of 2026-12-09 (Figs. S9 to S11 read with difficulty in grayscale): kind 'marker_dash' gives each series a
# marker and a dash pattern, in order of first appearance of its label. The patterns leave out the plain dotted line,
# which F8 uses for the step to a failed size, and the markers grow to MARKER_DASH_MS (pt) where smaller, so that their
# shapes read in print
LINE_DASHES = ['-', (0, (5, 2)), (0, (6, 1.5, 1, 1.5)), (0, (2.5, 1.5)), (0, (10, 2)), (0, (6, 1.5, 1, 1.5, 1, 1.5)),
               (0, (10, 2, 2, 2)), (0, (2.5, 1.5, 2.5, 4))]
MARKER_DASH_MS = 4.0
MARKER_DASH_HANDLE = 3.5   # legend key length (in font sizes) of those figures, so that a key shows its dash pattern
LEGEND_KEYS = ('loc', 'ncols', 'ncol', 'frameon', 'bbox_to_anchor', 'handlelength', 'columnspacing', 'handletextpad',
               'borderaxespad', 'title', 'labelspacing')


def record_legends():
  """Keep the arguments of every legend call, so that a legend can be drawn again with larger text and the current
  styles of its handles."""
  import matplotlib.axes
  import matplotlib.figure
  for cls in (matplotlib.axes.Axes, matplotlib.figure.Figure):
    orig = cls.legend
    if getattr(orig, '_relabel_recorded', False):
      continue

    def legend(self, *a, _orig=orig, **k):
      leg = _orig(self, *a, **k)
      leg._relabel_call = (_orig, self, a, dict(k))
      return leg
    legend._relabel_recorded = True
    cls.legend = legend


def glyph_ratio(t):
  """Smallest glyph of a text over its font size: 1 for plain text, 0.7 for a mathtext superscript such as the 10^-4
  of a log axis."""
  s = t.get_text()
  if not s.strip():
    return 1.0
  s2, ismath = t._preprocess_math(s)
  if ismath is not True:
    return 1.0
  from matplotlib.mathtext import MathTextParser
  fp = t.get_fontproperties().copy()
  fp.set_size(10.0)
  g = MathTextParser('path').parse(s2, 72, fp).glyphs
  return min(x[1] for x in g) / 10.0 if g else 1.0


def shown_ticks(axis, which):
  """(location, label) of the tick labels drawn: visible, with text, at a tick inside the view limits."""
  lo, hi = sorted(axis.get_view_interval())
  eps = 1e-9 * abs(hi - lo)
  ticks = axis.get_minor_ticks() if which == 'minor' else axis.get_major_ticks()
  locs = axis.get_minorticklocs() if which == 'minor' else axis.get_majorticklocs()
  out = []
  for k, tk in enumerate(ticks):
    if k >= len(locs) or not (lo - eps <= locs[k] <= hi + eps):
      continue
    for lab in (tk.label1, tk.label2):
      if lab.get_visible() and lab.get_text().strip():
        out.append((float(locs[k]), lab))
  return out


def shown_ticklabels(ax, axis, which):
  return [lab for _, lab in shown_ticks(axis, which)]


def drawn_texts(fig):
  """Every text drawn: (text, kind) with kind 'tick', 'legend' or 'text'."""
  from matplotlib.text import Text
  fig.canvas.draw()
  ticks, hidden = [], set()
  for ax in fig.axes:
    for axis in (ax.xaxis, ax.yaxis):
      for which in ('major', 'minor'):
        shown = shown_ticklabels(ax, axis, which)
        ticks += shown
        allt = axis.get_minor_ticks() if which == 'minor' else axis.get_major_ticks()
        hidden |= {id(x) for tk in allt for x in (tk.label1, tk.label2)} - {id(x) for x in shown}
  legs = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
  inleg = {id(t) for g in legs for t in g.findobj(Text)}
  tick_ids = {id(t) for t in ticks}
  out = [(t, 'tick') for t in ticks]
  for t in fig.findobj(Text):
    if id(t) in tick_ids or id(t) in hidden or not t.get_visible() or not t.get_text().strip():
      continue
    out.append((t, 'legend' if id(t) in inleg else 'text'))
  return out


def up(x):
  return math.ceil(x * 10 - 1e-6) / 10


def series(fig, kind):
  """(label, artist) of every series in drawing order: labeled lines, error bars and bar groups."""
  from matplotlib.container import BarContainer, ErrorbarContainer
  out = []
  for ax in fig.axes:
    if kind == 'hatch':
      out += [(c.get_label(), c) for c in ax.containers if isinstance(c, BarContainer)]
      continue
    inbar = set()
    for c in ax.containers:
      if isinstance(c, ErrorbarContainer) and not c.get_label().startswith('_'):
        out.append((c.get_label(), c.lines[0]))
        inbar.add(id(c.lines[0]))
    out += [(ln.get_label(), ln) for ln in ax.get_lines()
            if id(ln) not in inbar and not ln.get_label().startswith('_')]
  return out


def gray(fig, kind, log, name):
  """One marker, dash or hatch per series label (kind 'marker_dash': a marker and a dash), in order of first
  appearance, the same in every panel."""
  order = {}
  for label, a in series(fig, kind):
    i = order.setdefault(label, len(order))
    if i >= {'marker': len(MARKERS), 'dash': len(DASHES), 'hatch': len(HATCHES),
             'marker_dash': min(len(MARKERS), len(LINE_DASHES))}[kind]:
      raise SystemExit(f'{name}: more series than {kind} styles')
    if kind == 'marker':
      a.set_marker(MARKERS[i])
    elif kind == 'marker_dash':
      a.set_marker(MARKERS[i])
      a.set_linestyle(LINE_DASHES[i])
      a.set_markersize(max(a.get_markersize(), MARKER_DASH_MS))
    elif kind == 'dash':
      a.set_linestyle(DASHES[i])
    else:
      for p in a.patches:
        p.set_hatch(HATCHES[i])
        p.set_hatchcolor(HATCH_COLOR)
        p.set_hatch_linewidth(HATCH_LW)
  log.append((f'series of {name}', f'one {kind} each ({len(order)} labels)'))


def subpaths(path):
  """The separate lines and closed shapes of a hatch path, each as a path of its own."""
  from matplotlib.path import Path
  start = [i for i, c in enumerate(path.codes) if c == Path.MOVETO] + [len(path.codes)]
  return [Path(path.vertices[i:j], path.codes[i:j]) for i, j in zip(start, start[1:])]


def vector_hatches(fig, log, name, edge=False):
  """ISC round 6 of 2026-12-09 (Fig. S12, two bars printed with a heavier hatch): every hatch, on the bars and on the
  legend keys, is drawn as paths of HATCH_LW clipped to its patch, instead of a PDF tiling pattern. Two causes, both of
  the patterns: matplotlib draws a legend key with the default hatch width (1 pt), not the width of its bars (0.6 pt);
  and poppler draws a bar that crosses a vertical edge of the 72 pt pattern tile from a raster of the tile, with heavier
  lines and seams at the tile's horizontal edges (the two bars of F9 that cross x = 144 and 360 pt), while cairo leaves
  out the lines of '///'. The paths are those of the pattern (matplotlib's Path.hatch on a 1 in tile, anchored at the
  top left of the figure, as the PDF backend anchors it), in the hatch colour, filled and stroked as the backend does.
  Run after the layout is final; changes no drawn value (the bars, the legend and their colours stay). edge: each
  hatch in the edge colour of its patch instead of HATCH_COLOR (F8, ISC round 31 of 2026-12-22)."""
  from matplotlib.patches import PathPatch
  from matplotlib.path import Path
  from matplotlib.transforms import Affine2D
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  legs = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
  todo = [(p, 1.0) for ax in fig.axes for p in ax.patches if p.get_hatch()]
  todo += [(p, g.get_zorder() + 0.1) for g in legs for p in g.get_patches() if p.get_hatch()]
  if not todo:
    raise SystemExit(f'{name}: no hatch to draw as paths')
  inv = fig.dpi_scale_trans.inverted()
  H = fig.get_size_inches()[1]
  for p, z in todo:
    bb = p.get_window_extent(r).transformed(inv)
    unit = Path.hatch(p.get_hatch())
    tiles = [unit.transformed(Affine2D().translate(i, H + j))
             for i in range(math.floor(bb.x0), math.ceil(bb.x1))
             for j in range(math.floor(bb.y0 - H), math.ceil(bb.y1 - H))]
    color = p.get_edgecolor() if edge else HATCH_COLOR
    if edge:   # only the lines and dots that meet the patch: the dots of whole tiles would make a PDF of 1 MB
      box = bb.padded(HATCH_LW / 72)
      tiles = [q for t in tiles for q in subpaths(t) if q.get_extents().overlaps(box)]
    art = PathPatch(Path.make_compound_path(*tiles), transform=fig.dpi_scale_trans, facecolor=color,
                    edgecolor=color, linewidth=HATCH_LW, zorder=z)
    art.set_clip_path(p)
    p.set_hatch(None)
    fig.add_artist(art)
  log.append((f'hatches of {name}', f'drawn as paths of {HATCH_LW} pt clipped to {len(todo)} bars and legend keys'))


def redraw_legends(fig, size, below, log, name, handlelength=None):
  """Draw every legend again, with the current styles of its handles and text of at least `size`. below maps the
  index of an axes to the number of columns of its legend drawn under the axes, as a figure legend. handlelength: the
  shortest key length, in font sizes (ISC round 6: the keys of 'marker_dash' figures)."""
  legs = [(g, None) for g in list(fig.legends)] + [(ax.get_legend(), ax) for ax in fig.axes
                                                    if ax.get_legend() is not None]
  for leg, ax in legs:
    call = getattr(leg, '_relabel_call', None)
    if call is None:
      raise SystemExit(f'{name}: a legend was made without the recorded call')
    orig, owner, a, k = call
    k = dict(k)
    fs = leg.get_texts()[0].get_fontsize() if leg.get_texts() else size
    k['fontsize'] = max(fs, size)
    if leg.get_title().get_text().strip():
      k['title_fontsize'] = max(leg.get_title().get_fontsize(), size)
    if handlelength:
      k['handlelength'] = max(k.get('handlelength') or 0, handlelength)
    leg.remove()
    if below and ax is not None and fig.axes.index(ax) in below:
      # the axes legend becomes a figure legend under the axes; the figure grows by its height, so the axes keep
      # their height, and relayout leaves it its room
      h, lab = ax.get_legend_handles_labels()
      kk = {x: k[x] for x in ('frameon', 'fontsize', 'handlelength', 'columnspacing') if x in k}
      g = fig.legend(h, lab, loc='lower center', borderaxespad=0.2, ncols=below[fig.axes.index(ax)], **kk)
      fig.canvas.draw()
      W, H = fig.get_size_inches()
      fig.set_size_inches(W, H + g.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + 4 / 72)
      log.append((f'legend of {name}', 'under the axes (inside the axes it covered points or texts)'))
    else:
      orig(owner, *a, **k)


def relayout(fig):
  """tight_layout, as the generators lay out their figures, with room for a figure legend at the top or bottom."""
  fig.tight_layout()
  if not fig.legends:
    return
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  H = fig.bbox.height
  pad = 4 * fig.dpi / 72
  top, bottom = 1.0, 0.0
  for g in fig.legends:
    bb = g.get_window_extent(r)
    if (bb.y0 + bb.y1) / 2 > H / 2:
      top = min(top, (bb.y0 - pad) / H)
    else:
      bottom = max(bottom, (bb.y1 + pad) / H)
  fig.tight_layout(rect=(0, bottom, 1, top))


def plain_number(v):
  """A log-axis tick as a plain decimal (0.001, 10), as the figures of analysis/paper_assets_isc.py print them."""
  import numpy as np
  return np.format_float_positional(float(v), trim='-')


def freeze_ticks(fig, name, log):
  """v2o of 2026-11-28: before a figure is set wider, its tick locations and labels are fixed as the generator drew
  them, so that the wider axes show the same ticks; a log-axis label in mathtext (10 with a superscript, whose
  exponent would need a base of 11.5 pt to print at 8 pt) is written as the same number in plain decimals, at 8 pt."""
  from matplotlib.ticker import FixedFormatter, FixedLocator
  fig.canvas.draw()
  plain = []
  for ax in fig.axes:
    for axis in (ax.xaxis, ax.yaxis):
      for which in ('major', 'minor'):
        loc = axis.get_majorticklocs() if which == 'major' else axis.get_minorticklocs()
        fmt = axis.get_major_formatter() if which == 'major' else axis.get_minor_formatter()
        labs = list(fmt.format_ticks(loc))
        new = [plain_number(v) if axis.get_scale() == 'log' and '$' in t else t for v, t in zip(loc, labs)]
        plain += [(t, n) for t, n in zip(labs, new) if t != n]
        if which == 'major':
          axis.set_major_locator(FixedLocator(loc))
          axis.set_major_formatter(FixedFormatter(new))
        else:
          axis.set_minor_locator(FixedLocator(loc))
          axis.set_minor_formatter(FixedFormatter(new))
  log.append((f'ticks of {name}', 'fixed as the generator drew them, before the figure is set wider'))
  if plain:
    log.append((f'log-axis tick labels of {name}', 'plain decimals, the same numbers: ' +
                ', '.join(sorted(set(n for _, n in plain), key=float))))


def readable(fig, name, conf, kind, below, log, height=None, freeze=False):
  """The step of the style round of 2026-11-20 (see relabel_figures.py); height (in): v2o of 2026-11-28."""
  import matplotlib.pyplot as plt
  frac, width = conf
  changed = False
  if width and abs(fig.get_size_inches()[0] - width) > 1e-9:
    if freeze:
      freeze_ticks(fig, name, log)
    fig.set_size_inches(width, fig.get_size_inches()[1])
    changed = True
    log.append((f'width of {name}', f'{width} in, printed at {frac} \\textwidth'))
  if height and abs(fig.get_size_inches()[1] - height) > 1e-9:
    fig.set_size_inches(fig.get_size_inches()[0], height)
    changed = True
    log.append((f'height of {name}', f'{height} in'))
  scale = frac * TEXTWIDTH_PT / (fig.get_size_inches()[0] * 72)
  base = plt.rcParams['font.size']

  def need(t):
    return MIN_PT / (scale * glyph_ratio(t))

  texts = drawn_texts(fig)
  raised = []
  for ax in fig.axes:
    for axname, axis in (('x', ax.xaxis), ('y', ax.yaxis)):
      for which in ('major', 'minor'):
        labs = shown_ticklabels(ax, axis, which)
        if not labs:
          continue
        req = max(need(t) for t in labs)
        fs = min(t.get_fontsize() for t in labs)
        if fs < req - 1e-9:
          ax.tick_params(axis=axname, which=which, labelsize=up(max(base, req)))
          raised.append(f'{axname} {which} tick labels {fs:g}')
  leg_size = 0.0
  for t, k in texts:
    if k == 'legend' and t.get_fontsize() < need(t) - 1e-9:
      leg_size = max(leg_size, up(max(base, need(t))))
    elif k == 'text' and t.get_fontsize() < need(t) - 1e-9:
      raised.append(f'{t.get_text()[:20]!r} {t.get_fontsize():g}')
      t.set_fontsize(up(max(base, need(t))))
  if raised or leg_size:
    changed = True
    log.append((f'text of {name}', f'raised to print at {MIN_PT:g} pt or more ({len(raised)} groups'
                f'{", legends" if leg_size else ""})'))
  if kind:
    gray(fig, kind, log, name)
    changed = True
  if kind or leg_size or below:
    redraw_legends(fig, leg_size, below, log, name, MARKER_DASH_HANDLE if kind == 'marker_dash' else None)
    changed = True
  if changed:
    relayout(fig)


def transpose_targets(fig, name, size_in, log):
  """F12 drawn again with the targets on the y axis, so that their names print horizontally (decisions of
  2026-11-21 on the supplement's doubts): the same values with x and y swapped. The generator draws one axes with the
  range of every sample as vertical lines (vlines), one line of markers per condition, the two thresholds as
  horizontal lines with a text each, and the target names as x tick labels at 90 degrees. Here: horizontal range lines
  (hlines), the same markers at (DockQ, target), vertical threshold lines with their text above the axes, the names as
  y tick labels from top to bottom in draw order. Anything else in the figure stops the script."""
  from matplotlib.collections import LineCollection
  if len(fig.axes) != 1 or fig.legends or fig.texts:
    raise SystemExit(f'{name}: expected one axes and no figure legend or text')
  ax = fig.axes[0]
  cols = [c for c in ax.collections]
  if len(cols) != 1 or not isinstance(cols[0], LineCollection) or ax.patches:
    raise SystemExit(f'{name}: expected one collection of range lines and no patch')
  rng = cols[0]
  segs = [s.tolist() for s in rng.get_segments()]
  if any(len(s) != 2 or s[0][0] != s[1][0] for s in segs):
    raise SystemExit(f'{name}: a range line is not vertical')
  pts = [ln for ln in ax.get_lines() if str(ln.get_linestyle()) in ('None', '', ' ')]
  thr = [ln for ln in ax.get_lines() if ln not in pts]
  if any(ln.get_xydata()[:, 1].min() != ln.get_xydata()[:, 1].max() for ln in thr) or len(thr) != len(ax.texts):
    raise SystemExit(f'{name}: expected horizontal threshold lines, one text each')
  ticks = [(float(p), t.get_text()) for p, t in zip(ax.get_xticks(), ax.get_xticklabels())]
  xlim, ylim, xlabel, ylabel = ax.get_xlim(), ax.get_ylim(), ax.get_xlabel(), ax.get_ylabel()
  leg = ax.get_legend()
  call = getattr(leg, '_relabel_call', None) if leg else None
  texts = [(t.get_text(), t.get_position()[1], t.get_fontsize()) for t in ax.texts]
  P = [dict(xy=ln.get_xydata().copy(), marker=ln.get_marker(), ms=ln.get_markersize(), mfc=ln.get_markerfacecolor(),
            mec=ln.get_markeredgecolor(), color=ln.get_color(), label=ln.get_label()) for ln in pts]
  T = [dict(v=float(ln.get_xydata()[0, 1]), color=ln.get_color(), lw=ln.get_linewidth(), ls=ln.get_linestyle())
       for ln in thr]
  fs_tick = ax.get_xticklabels()[0].get_fontsize() if ticks else 8
  fig.clf()
  fig.set_size_inches(*size_in)
  ax = fig.add_subplot()
  ax.hlines([s[0][0] for s in segs], [s[0][1] for s in segs], [s[1][1] for s in segs], colors=rng.get_colors(),
            lw=float(rng.get_linewidths()[0]), label=rng.get_label())
  for p in P:
    ax.plot(p['xy'][:, 1], p['xy'][:, 0], marker=p['marker'], ls='', ms=p['ms'], mfc=p['mfc'], mec=p['mec'],
            color=p['color'], label=p['label'])
  for t in T:
    ax.axvline(t['v'], color=t['color'], lw=t['lw'], ls=t['ls'])
  ax.set_yticks([p for p, _ in ticks], [s for _, s in ticks], fontsize=fs_tick)
  ax.set_ylim(xlim[1], xlim[0])   # the first target of the draw at the top
  ax.set_xlim(*ylim)
  ax.set_xlabel(ylabel)
  ax.set_ylabel(xlabel)
  for (s, v, fs), t in zip(texts, T):
    if abs(v - t['v']) > 1e-12:
      raise SystemExit(f'{name}: the text {s!r} is not at its threshold')
    ax.annotate(s, (v, 1), xycoords=('data', 'axes fraction'), xytext=(0, 2), textcoords='offset points',
                ha='center', va='bottom', fontsize=fs, annotation_clip=False)
  if call is not None:
    _, _, a, k = call
    ax.legend(*a, **k)   # through the recorded legend (record_legends), so that redraw_legends can draw it again
  fig.tight_layout()
  log.append((f'axes of {name}', 'transposed: targets on the y axis, names horizontal (same values, x and y swapped)'))


def check_printed(fig, name, frac):
  """Every drawn text prints at 8 pt or more at the printed width; no axis label is rotated."""
  scale = frac * TEXTWIDTH_PT / (fig.get_size_inches()[0] * 72)
  small = [(t.get_text()[:30], round(t.get_fontsize() * glyph_ratio(t) * scale, 2)) for t, _ in drawn_texts(fig)
           if t.get_fontsize() * glyph_ratio(t) * scale < MIN_PT - 1e-6]
  if small:
    raise SystemExit(f'{name}: text printed below {MIN_PT:g} pt: {small[:4]}')
  for ax in fig.axes:
    for lab in (ax.xaxis.label, ax.yaxis.label):
      if lab.get_visible() and lab.get_text().strip() and round(lab.get_rotation()) % 360:
        raise SystemExit(f'{name}: rotated axis label {lab.get_text()!r}')
  # decisions of 2026-11-21: no text, legend included, may leave the figure (a legend under F12 was cut at the right)
  r = fig.canvas.get_renderer()
  W, H = fig.bbox.width, fig.bbox.height
  out = [t.get_text()[:30] for t, _ in drawn_texts(fig) if (lambda b: b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5
                                                                     or b.y1 > H + 0.5)(t.get_window_extent(r))]
  if out:
    raise SystemExit(f'{name}: text outside the figure: {out[:4]}')


def _num(a):
  import numpy as np
  a = np.ma.filled(np.ma.asarray(a, dtype=float), np.nan)
  return [[None if v != v else float(v) for v in row] for row in np.atleast_2d(a).tolist()]


def dump(fig, name, path):
  """The drawn data of a figure at save time, as JSON: 'data' holds every value a layout step must not change, 'style'
  the series' styles (compared apart) and 'layout' the size and the text sizes."""
  from matplotlib.container import ErrorbarContainer
  from matplotlib.patches import Rectangle
  from matplotlib.text import Annotation
  fig.canvas.draw()
  data, style = [], []
  for ax in fig.axes:
    A = {'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()), 'xscale': ax.get_xscale(),
         'yscale': ax.get_yscale(), 'title': [ax.get_title(loc=x) for x in ('left', 'center', 'right')],
         'xlabel': ax.get_xlabel(), 'ylabel': ax.get_ylabel()}
    A['lines'] = [{'label': ln.get_label(), 'xy': _num(ln.get_xydata())} for ln in ax.get_lines()]
    A['collections'] = [{'type': type(c).__name__, 'label': c.get_label(), 'offsets': _num(c.get_offsets()),
                         'paths': [_num(p.vertices) for p in c.get_paths()]} for c in ax.collections]
    A['patches'] = []
    for p in ax.patches:
      if isinstance(p, Rectangle):
        A['patches'].append({'type': 'Rectangle', 'xywh': [p.get_x(), p.get_y(), p.get_width(), p.get_height()]})
      else:
        A['patches'].append({'type': type(p).__name__,
                             'path': _num(p.get_patch_transform().transform(p.get_path().vertices))})
    A['texts'] = [{'text': t.get_text(), 'xy': list(t.xy) if isinstance(t, Annotation) else list(t.get_position())}
                  for t in ax.texts]
    A['ticks'] = {f'{axn} {w}': [[loc, t.get_text()] for loc, t in shown_ticks(axis, w)]
                  for axn, axis in (('x', ax.xaxis), ('y', ax.yaxis)) for w in ('major', 'minor')}
    A['errorbar containers'] = sum(isinstance(c, ErrorbarContainer) for c in ax.containers)
    leg = ax.get_legend()
    A['legend'] = [t.get_text() for t in leg.get_texts()] if leg else []
    data.append(A)
    st = []
    for ln in ax.get_lines():
      st.append({'label': ln.get_label(), 'color': str(ln.get_color()), 'marker': str(ln.get_marker()),
                 'linestyle': str(ln.get_linestyle()), 'dashes': str(ln._dash_pattern), 'mfc': str(ln.get_mfc())})
    for p in ax.patches:
      st.append({'patch': type(p).__name__, 'facecolor': str(p.get_facecolor()), 'hatch': str(p.get_hatch())})
    style.append(st)
  fig_data = {'axes': data, 'figure legends': [[t.get_text() for t in g.get_texts()] for g in fig.legends],
              'figure texts': [t.get_text() for t in fig.texts]}
  layout = {'size_in': [float(x) for x in fig.get_size_inches()],
            'text sizes': sorted({round(t.get_fontsize() * glyph_ratio(t), 3) for t, _ in drawn_texts(fig)})}
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps({'data': fig_data, 'style': style, 'layout': layout}, indent=1, sort_keys=True,
                             default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
