"""Supplementary table of the AlphaFold 3 user guides of 28 computing centers, and the counts the paper cites.

    python3 paper/tools/center_guides.py paper/research/center_guides.csv paper/assets/derived

Input: paper/research/center_guides.csv, one row per guide (read on 2026-11-09). Columns:
  id, center, systems, url, date_read, page_updated, devices_per_job (as the page's example asks),
  one_device_per_job (yes | no | not stated), gpu_types_on_page,
  same_job_on_several_gpu_types_or_cpu (yes | no | unknown: yes when the page's job script, or a constraint line the
  page gives for it, may run on several GPU types, or the page describes CPU inference (verb of 2026-12-19); a
  CPU-only alignment stage does not count, and the other changes that the page describes for other GPU types are in
  gpu_types_on_page; criterion of 2026-12-17, constraint line of ISC round 14 of 2026-12-20),
  pin (how the example selects the GPU), warning_on_page (numerics or reproducibility, as written on the page),
  warns_same_seed_can_differ (yes | no),
  checked (the day every cell of the row was checked against the page again).
Outputs in the destination folder: TS_guides.tex (a booktabs longtable, cells from the CSV, LaTeX-escaped; laid out
by tools/table_layout.py, which checks that the cells are unchanged), TS_guides_app.tex (the compact copy for the
appendix of the paper: center, guide, and the three counted columns, with a last row of the counts and a note under
the table), and center_guides_counts.csv (the counts the main text cites). Standard library only. Stops on a malformed
row, a value outside the allowed sets, or an em dash.
"""
import collections
import csv
import pathlib
import re
import sys

from table_layout import layout

ALLOWED = {'one_device_per_job': {'yes', 'no', 'not stated'},
           'same_job_on_several_gpu_types_or_cpu': {'yes', 'no', 'unknown'},
           'warns_same_seed_can_differ': {'yes', 'no'}}
EM_DASH = chr(0x2014)
REPO = pathlib.Path(__file__).resolve().parents[2]
TEX = {'\\': '\\textbackslash{}', '&': '\\&', '%': '\\%', '$': '\\$', '#': '\\#', '_': '\\_', '{': '\\{', '}': '\\}',
       '~': '\\textasciitilde{}', '^': '\\textasciicircum{}'}


def tex(s):
  # a pair of straight quotes opens and closes, and "--gres" keeps its two hyphens (LaTeX would print an en dash)
  s = ''.join(TEX.get(c, c) for c in s).replace('--', '-{}-')
  return re.sub(r'"([^"]*)"', r"``\1''", s)


# ISC round 14 of 2026-12-20 (note 14 of Lorenzo, item 9): one sign for a value that the page does not give. The CSV
# writes "Not on page" in three cells and "Not stated" in one, and its column one_device_per_job codes both as "not
# stated", so the table prints "Not stated" for both; the CSV is unchanged. "unknown" stays: it is the third value of
# the yes/no column, a verdict for a page that allows neither yes nor no, and center_guides_counts.csv counts it.
NOT_GIVEN, NOT_GIVEN_PRINTED = 'Not on page', 'Not stated'


def page_cell(v):
  return NOT_GIVEN_PRINTED + v[len(NOT_GIVEN):] if v.startswith(NOT_GIVEN) else v


def url_tex(u):
  # \path breaks long URLs at slashes and dots; % and # are escaped for the argument. The scheme is not printed (ISC round
  # 8 of 2026-12-17: six rows broke the line after "https:"); the CSV keeps the whole URL
  return '\\path{' + u.removeprefix('https://').replace('%', '\\%').replace('#', '\\#') + '}'


def main(src, dest):
  src, dest = pathlib.Path(src), pathlib.Path(dest)
  text = src.read_text()
  if EM_DASH in text:
    raise SystemExit(f'{src}: em dash found')
  rows = list(csv.DictReader(text.splitlines()))
  if [int(r['id']) for r in rows] != list(range(1, len(rows) + 1)):
    raise SystemExit(f'{src}: ids are not 1 to {len(rows)}')
  for r in rows:
    for k, ok in ALLOWED.items():
      if r[k] not in ok:
        raise SystemExit(f'{src}: row {r["id"]}: {k} = {r[k]!r}, not in {sorted(ok)}')
    if not r['url'].startswith('https://'):
      raise SystemExit(f'{src}: row {r["id"]}: url {r["url"]!r}')
    for k in ('date_read', 'checked'):
      if not re.fullmatch(r'\d{4}-\d\d-\d\d', r[k]):
        raise SystemExit(f'{src}: row {r["id"]}: {k} = {r[k]!r}, not a date')
  dest.mkdir(parents=True, exist_ok=True)
  one = collections.Counter(r['one_device_per_job'] for r in rows)
  mix = collections.Counter(r['same_job_on_several_gpu_types_or_cpu'] for r in rows)
  warn = collections.Counter(r['warns_same_seed_can_differ'] for r in rows)
  dates = sorted({r['date_read'] for r in rows})
  counts = [('guides', len(rows)), ('one device per job: yes', one['yes']), ('one device per job: no', one['no']),
            ('one device per job: not stated', one['not stated']),
            ('same job on several GPU types or CPU: yes', mix['yes']),
            ('same job on several GPU types or CPU: no', mix['no']),
            ('same job on several GPU types or CPU: unknown', mix['unknown']),
            ('warns that the same seed can differ: yes', warn['yes'])]
  with open(dest / 'center_guides_counts.csv', 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['count', 'value', 'source', 'date_read'])
    # the source as a path from the repository root, the same in every checkout (until 2026-11-18 the text after the
    # first 'paper/' of the absolute path, which depended on the name of the checkout's folder)
    try:
      where = src.resolve().relative_to(REPO).as_posix()
    except ValueError:
      where = src.as_posix()
    for k, v in counts:
      w.writerow([k, v, where, ';'.join(dates)])
  # column widths: the text width at 8 pt with the default column spacing (style round of 2026-11-20, until then 4.6,
  # 2.9 and 3.2 cm for the guide, GPU types and note columns, printed at 7 pt)
  lines = [f'% TS_guides. Generated by paper/tools/center_guides.py from {src.name}; do not edit.',
           '\\begin{tabular}{@{}r>{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash}p{4.3cm}'
           '>{\\raggedright\\arraybackslash}p{1.6cm}>{\\raggedright\\arraybackslash}p{2.7cm}'
           '>{\\raggedright\\arraybackslash}p{1.3cm}>{\\raggedright\\arraybackslash}p{3.1cm}@{}}',
           '\\toprule',
           '\\# & center & guide & devices per job & GPU types or partitions on the page & several types or CPU & '
           'numerics or reproducibility note \\\\',
           '\\midrule']
  for r in rows:
    lines.append(' & '.join([r['id'], tex(r['center'] + (f', {r["systems"]}' if r['systems'] else '')),
                             url_tex(r['url']), tex(page_cell(r['devices_per_job'])),
                             tex(page_cell(r['gpu_types_on_page'])),
                             tex(r['same_job_on_several_gpu_types_or_cpu']), tex(r['warning_on_page'])]) + ' \\\\')
  lines += ['\\bottomrule', '\\end{tabular}']
  body = '\n'.join(lines) + '\n'
  # a longtable that breaks across pages with its header repeated (taller than a page at 8 pt); cells unchanged
  body = layout(body, longtable=True, name='TS_guides')
  if EM_DASH in body:
    raise SystemExit('TS_guides.tex: em dash')
  (dest / 'TS_guides.tex').write_text(body)
  # ISC round 15 of 2026-12-20 (note 3 of Lorenzo): a compact copy for the appendix of the paper, with only the center,
  # the guide, and the three columns that the text counts; its last row gives the number of "yes" in each of them. The
  # supplement keeps TS_guides.tex, with every column.
  compact = [f'% TS_guides_app. Generated by paper/tools/center_guides.py from {src.name}; do not edit.',
             '\\begin{tabular}{@{}r>{\\raggedright\\arraybackslash}p{2.5cm}>{\\raggedright\\arraybackslash}p{10.0cm}'
             '>{\\centering\\arraybackslash}p{1.2cm}>{\\centering\\arraybackslash}p{1.2cm}'
             '>{\\centering\\arraybackslash}p{1.2cm}@{}}',
             '\\toprule',
             '\\# & center & guide & one device per job & several GPU types or CPU & warns that the same seed can differ '
             '\\\\',
             '\\midrule']
  for r in rows:
    compact.append(' & '.join([r['id'], tex(r['center']), url_tex(r['url']), tex(r['one_device_per_job']),
                               tex(r['same_job_on_several_gpu_types_or_cpu']),
                               tex(r['warns_same_seed_can_differ'])]) + ' \\\\')
  compact += ['\\midrule',
              f' & & guides with yes & {one["yes"]} & {mix["yes"]} & {warn["yes"]} \\\\',
              '\\bottomrule', '\\end{tabular}']
  # ISC round 23 of 2026-12-21: a plain tabular, because the appendix prints it as a page-wide float
  body = layout('\n'.join(compact) + '\n', name='TS_guides_app')
  # ISC round 16 of 2026-12-20 (note 5 of Lorenzo): a note under the compact table with the day the guides were read
  # and the meaning of the two values that are neither yes nor no. The generator stops if a row no longer fits the
  # meaning that the note states.
  if len(dates) != 1:
    raise SystemExit(f'TS_guides_app.tex: the note gives one reading day, the CSV has {dates}')
  for r in rows:
    if r['one_device_per_job'] == 'not stated' and not r['devices_per_job'].startswith(('Not stated', NOT_GIVEN)):
      raise SystemExit(f'TS_guides_app.tex: row {r["id"]}: "not stated" with a number of devices per job')
    unknown = r['same_job_on_several_gpu_types_or_cpu'] == 'unknown'
    if unknown != (r['gpu_types_on_page'].startswith(NOT_GIVEN) and r['pin'] == 'Unknown'):
      raise SystemExit(f'TS_guides_app.tex: row {r["id"]}: "unknown" does not match the GPU types and the pin')
  y, m, d = (int(x) for x in dates[0].split('-'))
  month = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
           'November', 'December'][m - 1]
  body += (f'\\tablenote{{We read each guide on {d}~{month}~{y}. A cell reads ``not stated\'\' when the guide gives no '
           'number of devices per job. A cell reads ``unknown\'\' when the guide names no GPU type and does not say how '
           'a job selects one.}\n')
  if EM_DASH in body:
    raise SystemExit('TS_guides_app.tex: em dash')
  (dest / 'TS_guides_app.tex').write_text(body)
  print(f'   {len(rows)} guides -> TS_guides.tex, TS_guides_app.tex, center_guides_counts.csv')


if __name__ == '__main__':
  if len(sys.argv) != 3:
    raise SystemExit(__doc__)
  main(sys.argv[1], sys.argv[2])
