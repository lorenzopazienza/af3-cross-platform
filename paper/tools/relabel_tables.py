"""Relabeled copies of the generated tables for the paper (paper/assets/relabeled/), from paper/assets/tables/.

    python3 paper/tools/relabel_tables.py paper/assets/tables paper/assets/relabeled

The frozen tables are never edited. This script applies a fixed list of label substitutions to the printed cells
(comment lines are copied unchanged), so the paper says "plan, §11" where the analysis code wrote "section 11",
and the M1 failure of the three glycan targets points to its sensitivity table; in the follow-up tables of
Follow-ups 6 and 9, "primary pair" names the follow-up's own headline pair, not a pre-registered primary pair.

Since 2026-11-11 it also applies the naming decisions D1 and D2 of the paper (reader-facing names instead of codes) and
reading notes R20 and R21:
- D1: the arm codes (V5, V6, G, C, A, H and their variants) become the short platform names (v5e, v6e, L4, Xeon
  (until 2026-12-17 "CPU"), A100, H100, L4 Triton, L4 deterministic, v6e highest, ...), and the contrast notations HW(), RC(), SD(), DU, DET,
  PR(), HWh(), W(), IN(), SW() become short names ("v5e vs v6e", "Recompile, L4", "Seeds, v6e", "L4 Triton vs
  L4" (until 2026-12-12 "Default attention, L4"), "Deterministic flag, L4" (until 2026-12-08 "Determinism flag, L4"), "Precision, v6e", "Warm rerun, v5e
  official", "Inputs, L4", "Software stack, v6e").
  A code at the start of a cell takes the capitalised form ("Recompile, L4"); a code inside a longer cell takes the
  lower-case form ("v6e vs L4 minus recompile L4"). In the reference column of the HW minus RC tables, RC(P) and
  RC(Q) (the recompilation of the pair's first and second platform) become "first platform" and "second platform".
- D2: "(target, seed)" as the unit becomes "predictions".
- R20 and R21: the warm-rerun check and the masked mmCIF line are described in words (the R21 cell in its short
  form, "all outputs except the line recording when each file was written", approved 2026-11-11).
- R35: in T23_feat_hosts, the arms on the Cascade Lake host read "L4 and A100 arms of the main study and of Follow-up 3"
  ("of" added 2026-12-08).
Since 2026-12-08 (ISC version, items of the ISC reading of 2026-12-06): CELLS, PARTS, and DECIMALS below give code
identifiers and Python booleans in words with their units, one unit and one minus sign, and fixed decimals in the price
and RMSD columns; every value cell is compared as numbers before and after (values()), and a CELLS rule that matches no
cell stops the script.
Since 2026-12-19 (ISC round 10): CELLS_1219 and the dated PARTS give the follow-ups by number and the CPU models in
words, SPLIT writes one row per value where a cell held several (Table S65), and INTEGERS and SIGFIG print whole
numbers without ".0" and give back the trailing zeros that the generator's two-significant-digit format dropped; the
values are compared as numbers as before, and a SPLIT row or a PARTS rule of a named table that matches nothing stops
the script.
Every substitution made is listed in the header of the output file, and a rule that matches nothing in a table
where it is expected stops the script.

Since 2026-11-21 (style round of 2026-11-20: no table of the supplement prints below 8 pt), the tables of LAYOUT are
laid out for the supplement's 8 pt by tools/table_layout.py: header cells on several lines, paragraph columns, an
interval under its estimate, a spanning header for a repeated qualifier, or a longtable that breaks across pages. The
cells are unchanged; table_layout.py reads them back from the new text and stops if any differs.

The numbers are never touched. The rules of RULES may only replace text that contains no digit other than those of
section numbers and dates. The D1 names contain digits (v5e, L4, A100), so the D1, D2, R20 and R21 substitutions are
checked instead: in every line, the sequence of numbers before and after them, with the platform names and codes
removed on both sides, must be the same, or the script stops.
"""
import pathlib
import re
import sys

import importlib.util

# table_layout.py is loaded by path, not through sys.path: paper/tools/ also holds numbers.py, which on sys.path hides the
# standard library module numbers (numpy needs it) in the processes that relabel_figures.py starts
_spec = importlib.util.spec_from_file_location('table_layout', pathlib.Path(__file__).resolve().parent / 'table_layout.py')
_table_layout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_table_layout)
layout = _table_layout.layout

# (table or '*', exact old text, new text)
RULES = [
    ('*', 'matched hardware (section 11)', 'both at highest (plan, \\S11)'),   # v2c of 2026-11-26 (B12): no promise of matched precision beyond the setting
    ('*', 'precision (section 11)', 'precision (plan, \\S11)'),
    ('*', 'deterministic ops (2026-10-11)', 'deterministic ops (plan, \\S10, 2026-10-11)'),
    ('T03_checks', 'FAIL, targets: 7OZC, 7WDT, 7WJB', 'FAIL: 3 glycan targets, found after the primary results (Table~\\ref{tab:glycans})'),
    # ISC round 20 of 2026-12-20: check M2 (analysis/contrasts.py, top_model_check) groups by (session, target), one
    # process with one seed, so its top-1 is the process's, not the overall top-1 across seeds; digits unchanged
    ('T03_checks', "M2 overall top-1 is AlphaFold3's top-level model", "M2 top-1 of each process is AlphaFold3's top-level model"),
    ('T25a_msa_contrasts', 'primary pair', 'reading-rule pair'),
    ('T28a_h100_contrasts', 'primary pair', 'headline of the follow-up'),
]
EXPECTED = {'T03_checks': ['FAIL, targets: 7OZC, 7WDT, 7WJB', "M2 overall top-1 is AlphaFold3's top-level model"], 'T04_flip_rates': ['precision (section 11)'],
            'T05_hw_minus_rc': ['matched hardware (section 11)'], 'T25a_msa_contrasts': ['primary pair'],
            'T28a_h100_contrasts': ['primary pair'], 'T23_feat_hosts': ['G, GT, Gd, Gh, A, Ah, AT']}

# ---- D1: arm codes -> short platform names (style guide rule 15) ----
ARMS = {
    'V5': 'v5e', 'V6': 'v6e', 'G': 'L4', 'C': 'Xeon', 'A': 'A100', 'H': 'H100',
    'GT': 'L4 Triton', 'Gd': 'L4 deterministic', 'V6h': 'v6e highest', 'Gh': 'L4 highest', 'Ah': 'A100 highest',
    'AT': 'A100 Triton', 'V6f': 'v6e float32', 'Gf': 'L4 float32', 'V5o': 'v5e official', 'V6o': 'v6e official',
    'Go': 'L4 official', 'V6s': 'v6e older stack', 'Gs': 'L4 older stack',
}
ARM = '|'.join(sorted(ARMS, key=len, reverse=True))
# Tables whose cells hold no arm codes but letters or atom names that look like them (T17: atom names such as
# C1(C), P1(P)); D1 leaves them unchanged.
SKIP_D1 = {'T17_glycan_audit'}
# Text that must keep its letters: follow-up 10's variant A, the C-alpha atoms, the reading codes (P, D, R, N).
PROTECT = ['variant A', 'C-alpha']
# (capitalised form at the start of a cell, lower-case form inside a cell); {x} is the platform name
FORMS = {'RC': ('Recompile, {x}', 'recompile {x}'), 'SD': ('Seeds, {x}', 'seeds {x}'),
         'PR': ('Precision, {x}', 'precision {x}'), 'W': ('Warm rerun, {x}', 'warm rerun {x}'),
         'IN': ('Inputs, {x}', 'inputs {x}'), 'SW': ('Software stack, {x}', 'software stack {x}'),
         'DU': ('{x} Triton vs {x}', '{x} Triton vs {x}')}   # ISC round 7 of 2026-12-12: point 3 as the body names it
# D2, R20, R21: exact cell text (table or '*', old, new)
TEXT = [
    ('*', '2b warm rerun loaded its source executable',
     '2b warm rerun loaded the model compiled by the first run'),
    ('*', 'all outputs (mmCIF timestamp line ignored)',
     'all outputs except the line recording when each file was written'),
    ('*', '(target, seed) units with 5 samples', 'predictions with 5 samples'),
    ('*', '(target, seed) units', 'predictions'),
    ('*', '(target, seed) with a difference', 'predictions with a difference'),
    ('*', ' (target, seed) & ', ' predictions & '),
    ('*', ' (target, seed) \\\\', ' predictions \\\\'),
    ('T33c_large_by_group', 'HW targets & RC targets', 'pair targets & recompile targets'),
    # ISC round 20 of 2026-12-20: 340 = 68 targets x 5 seeds, each matched on the two platforms, not two seeds of one
    # target as in the seed yardstick
    ('T33d_large_logistic', ' & seed pairs & ', ' & target-seed pairs & '),
    ('T19d_ppi_per_target', 'RC(V6) flips', 'recompile v6e flips'),
    ('T19d_ppi_per_target', 'RC(G) flips', 'recompile L4 flips'),
    # R35 (2026-11-11): the host table names the arms on the Cascade Lake host as a group, not one by one
    # ISC 2026-12-08 (item S63/I47): "and of Follow-up 3", the preposition repeated
    ('T23_feat_hosts', ' & G, GT, Gd, Gh, A, Ah, AT & ', ' & L4 and A100 arms of the main study and of Follow-up 3 & '),
]
# Supplement layout at 8 pt (keyword arguments of table_layout.layout). wrap: printed characters per header line;
# spec: column specification (P{w}: ragged-right paragraph column); stack: an interval under its estimate; group: one
# spanning header line per region over the price columns of Follow-up 3 ("USD, spot, us-east5" read back from
# "USD, us-east5" above "spot"); longtable: breaks across pages.
# ISC round 10 of 2026-12-19: the column spacing of a table set in a group around its tabular ({table: length}).
# Table S1, on a rotated page, holds "Follow-up 1" and "Follow-up 2" in its header and would be 687 pt wide at the
# default 6 pt spacing, more than the 672 pt of the rotated page, so \fitrot would print it below 8 pt; at 5 pt it is
# 658 pt wide. The supplement sets 4 pt in the same way for Table S60.
COLSEP = {'T01_platforms': '5pt'}


# ISC round 11 of 2026-12-19 (Table S60): rows that fill only the last columns of a table, under empty cells in the
# others, go into a second block of the same tabular, with a header of their own. {table: (first cell of the rows, number
# of columns of the first block, header of the first column of the second block, column spec of the new tabular)}.
# The second block holds the first cell of each row and its last columns, and the first block keeps its rows without
# their empty last columns. BLOCKS checks every cell: the dropped cells must be empty, and the cells of the new text,
# read in order, must be those of the old text.
# The six columns of Table S60 are wider than the eleven were (110pt and 80pt, from 60pt and 50pt), so that the arms,
# the CPUs, and the entries hold on one or two lines.
# ISC round 31 of 2026-12-22 (reading notes, Table S60): the last column (vCPUs, and predictions with a difference)
# right-aligned with its headings.
BLOCKS = {'T23_feat_hosts': ('all four', 6, 'host families', 'lP{110pt}lP{80pt}lr')}


def blocks(text, name):
  """BLOCKS: the second block of a laid-out tabular. Returns the new text."""
  first, keep, head0, spec = BLOCKS[name]

  def cells(line):     # the cells of a row 'a & b \\\\', empty ones included (None for other lines)
    t = line.strip()
    if not t.endswith('\\\\') or t.startswith('\\multicolumn'):
      return None
    return [c.strip() for c in re.split(r'(?<!\\)&', t[:-2])]
  lines = text.split('\n')
  i0 = next(i for i, l in enumerate(lines) if l.startswith('\\begin{tabular}{'))
  ih = lines.index('\\toprule', i0) + 1
  ib = lines.index('\\bottomrule', ih)
  if lines[ih + 1] != '\\midrule':
    raise SystemExit(f'{name}: BLOCKS expects one header row')
  head = cells(lines[ih])
  body = [cells(l) for l in lines[ih + 2:ib]]
  ncol = len(head)
  if ncol - keep + 1 != keep or any(r is None or len(r) != ncol for r in body):
    raise SystemExit(f'{name}: BLOCKS needs {2 * keep - 1} columns and plain rows')
  top = [r for r in body if r[0] != first]
  low = [r for r in body if r[0] == first]
  if not low or any(c for r in top for c in r[keep:]) or any(c for r in low for c in r[1:keep]):
    raise SystemExit(f'{name}: BLOCKS rows "{first}" not found, or a dropped cell is not empty')
  row = lambda cs: ' & '.join(cs) + ' \\\\'     # noqa: E731
  h0 = _table_layout.nest(_table_layout.wrap_lines(head0, 10), 'l', 'b')
  new = [row(head[:keep]), '\\midrule', *(row(r[:keep]) for r in top), '\\midrule',
         row([h0] + head[keep:]), '\\midrule', *(row(r[:1] + r[keep:]) for r in low)]
  old_cells = [c for r in [head] + body for c in r if c]
  new_cells = [c for l in new if cells(l) for c in cells(l) if c and c != h0]
  if sorted(old_cells) != sorted(new_cells) or [values(c) for c in old_cells if c not in head] != \
      [values(c) for c in new_cells if c not in head]:
    raise SystemExit(f'{name}: BLOCKS changed a cell')
  lines[i0] = '\\begin{tabular}{' + _table_layout.expand_spec(spec) + '}'
  lines[ih:ib] = new
  return '\n'.join(lines)


def colsep(text, length, name):
  """The outer tabular of the file between \\begingroup\\setlength{\\tabcolsep}{length} and \\endgroup."""
  i, j = text.find('\\begin{tabular}{'), text.rfind('\\end{tabular}')
  if i < 0 or j < i:
    raise SystemExit(f'{name}: no tabular for the column spacing')
  j += len('\\end{tabular}')
  return (text[:i] + f'\\begingroup\\setlength{{\\tabcolsep}}{{{length}}}%\n' + text[i:j] + '%\n\\endgroup'
          + text[j:])


T22D_GROUP = (lambda c: re.sub(r'^USD, [^,]+, ', 'USD, ', c) if c.startswith('USD, ') else None,
              lambda c: c.split(', ')[1],
              lambda g, c: g.replace('USD, ', f'USD, {c}, ', 1))
T16C_GROUP = (lambda c: c.split(', ')[0] if c.startswith(('first condition, ', 'second condition, ')) else None,
              lambda c: c.split(', ', 1)[1],
              lambda g, c: f'{g}, {c}')
LAYOUT = {
    'T01_platforms': dict(wrap=12),
    'T03_checks': dict(spec='P{146pt}lP{110pt}P{110pt}', longtable=True),
    'T04_flip_rates': dict(wrap=12, spec='lP{80pt}rllll'),
    'T05_hw_minus_rc': dict(wrap=12, spec='lP{62pt}P{62pt}P{62pt}lll'),
    'T06_m4_m5': dict(wrap=14, spec='P{62pt}P{64pt}rlllllll', stack={j: 'bracket' for j in range(3, 10)},
                      longtable=True),
    'T08_glycans': dict(wrap=12, spec='P{44pt}lP{110pt}P{60pt}P{60pt}P{60pt}'),
    # ISC 2026-12-08: statistic in words; ISC round 10 of 2026-12-19: the condition column wider (100pt, was 72pt) so
    # that "v5e minus v6e (n = 1)" holds on one line, and the reference column narrower (60pt, was 88pt)
    'T12_cutoff_sensitivity': dict(wrap=12, spec='P{58pt}P{100pt}P{88pt}P{60pt}ll', longtable=True,
                                   note=True, keep=1),   # ISC round 20 of 2026-12-20: the note under the last rows
    'T13_exploratory_margin': dict(wrap=12),
    'T15_exploratory_perturbation': dict(wrap=12),
    'T16c_exploratory_flips_list': dict(wrap=10, group=T16C_GROUP),   # ISC 2026-12-08: column names in words
    # ISC round 31 of 2026-12-22 (reading notes, Tables S18, S28, S60, S62, S76, and S78): the columns of numbers with a
    # different number of digits right-aligned with their headings, the "value [interval]" columns left-aligned as before
    'T16a_exploratory_buckets': dict(spec='lrrrr'),
    'T25b_msa_official_minus_colabfold': dict(spec='llllrrll'),
    'T33e_large_success': dict(spec='llllrrl'),
    'T18_memlimit': dict(wrap=12, spec='lrrP{100pt}rrrr'),
    'T18b_memlimit_processes': dict(wrap=10, spec='lrP{36pt}rrrrrrrl'),   # ISC 2026-12-08 (SG4): numbers right-aligned
    'T19b_ppi_contrasts': dict(wrap=12, spec='llP{144pt}ll'),   # ISC 2026-12-08: 144pt (150), no exponents
    'T19c_ppi_hw_minus_rc': dict(wrap=10, spec='lllP{60pt}llll'),
    'T19d_ppi_per_target': dict(wrap=9),
    'T19f_ppi_exploratory_margin': dict(wrap=10),
    'T19g_ppi_exploratory_perturbation': dict(wrap=12),
    'T20a_embed_pairs': dict(wrap=12, spec='P{60pt}rllllllll', stack={j: 'bracket' for j in range(2, 7)}),
    'T20b_embed_per_target': dict(wrap=12, spec='P{55pt}lrlllllll'),
    'T21a_cpu60_contrasts': dict(wrap=12),
    'T22a_a100_checks': dict(spec='P{200pt}lll'),
    'T22b_a100_contrasts': dict(wrap=12, spec='lP{80pt}rllll'),
    'T22d_a100_cost': dict(wrap=9, group=T22D_GROUP),   # ISC 2026-12-08: wrap 9 (12), headers in words
    'T23_feat_hosts': dict(wrap=10, spec='lP{60pt}lP{50pt}lrP{40pt}lllr'),
    'T25a_msa_contrasts': dict(wrap=12),
    'T27_seeds_q3': dict(spec='rrrlrrl'),   # ISC 2026-12-08 (SG4): numbers right-aligned, intervals as elsewhere
    'T31b_repl_hw_minus_rc': dict(wrap=12),
    'T32b_prec5_hw_minus_rc': dict(wrap=12, spec='llP{110pt}llll'),
    'T33b_large_differences': dict(wrap=12, spec='lP{86pt}lllll'),   # ISC 2026-12-08: 86pt (90), minus signs
    'T33c_large_by_group': dict(wrap=12, spec='lllrrllll'),
}

# ---- ISC version of 2026-12-08 (ISC reading of 2026-12-06, items SG3/I40, SG4, S6, S27, S36, S42, S58, S59, S63) ----
# Applied after D1, to every row of a tabular (header and body; comment lines are copied unchanged).
# CELLS: whole printed cells, (table or '*', column index or None, old cell, new cell, row filter or None); the row
# filter is (column index, cell) that the same row must hold. Code identifiers, Python booleans, and check numbers
# become words with their units (SG3/I40, S58, S59), the host families of Follow-up 5 get their names (S63/I47), the
# device names of Table S1 become those of the text (S6), and the quintile columns no longer read like the questions
# Q1 to Q3 (S42). The value cells are never touched by CELLS.
# Units checked against the sources: bit_identical_fraction is printed as a percentage (analysis/paper_assets.py,
# PCT_STATS, pct); M5 is the absolute difference of a score between the two runs (analysis/contrasts.py,
# m5_ranking_score = abs(a - b)); "4.50 allocation" is the size of the single allocation that failed on the GPU
# (analysis/memlimit.py, error_memory); an empty matrix-product precision is the default (harness/configs.yaml: the
# base configurations set no JAX_DEFAULT_MATMUL_PRECISION).
STAT_PCT = {'flip\\_top1': 'top-1 flip (\\%)', 'flip\\_success': 'success flip (\\%)',
            'flip\\_matters': 'flips that matter (\\%)'}
STAT_WORDS = {'flip\\_top1': 'top-1 flip', 'flip\\_success': 'success flip', 'flip\\_matters': 'flips that matter'}
SUCCESS = {'success\\_rate\\_overall\\_top1': 'success, overall top-ranked sample (\\%)',
           'success\\_rate\\_top1\\_per\\_seed': 'success, top-ranked sample per seed (\\%)'}
M45 = {'m4\\_ligand\\_rmsd\\_median': 'M4 ligand RMSD, median (\\AA{})',
       'm4\\_ligand\\_rmsd\\_p90': 'M4 ligand RMSD, 90th percentile (\\AA{})',
       'm4\\_ca\\_rmsd\\_global\\_median': 'M4 C-alpha RMSD, median (\\AA{})',
       'm4\\_ca\\_rmsd\\_global\\_p90': 'M4 C-alpha RMSD, 90th percentile (\\AA{})',
       'm5\\_ranking\\_score\\_median': 'M5 ranking-score difference, median',
       'm5\\_mean\\_plddt\\_median': 'M5 mean pLDDT difference, median',
       'm5\\_iptm\\_median': 'M5 ipTM difference, median'}
STATS_FU4 = ['flip\\_top1', 'flip\\_success', 'flip\\_matters', 'm4\\_ligand\\_rmsd\\_median',
             'm4\\_ca\\_rmsd\\_global\\_median', 'm5\\_ranking\\_score\\_median']   # analysis/cpu60.py, STATS
CELLS = (
    # S6 (Table S1): device names as in the text; an empty precision is the default
    [('T01_platforms', 1, 'TPU v5 lite', 'TPU v5e', None), ('T01_platforms', 1, 'TPU v6 lite', 'TPU v6e', None),
     ('T01_platforms', 1, 'cpu', 'CPU', None), ('T01_platforms', 5, 'matmul precision', 'precision', None),
     ('T01_platforms', 5, '', 'default', None)] +
    # S27 (Table S12) and the other tables of differences beyond recompilation: the names of Table S11
    [(t, None, o, n, None) for t in ('T05_hw_minus_rc', 'T19c_ppi_hw_minus_rc', 'T22c_a100_hw_minus_rc',
                                     'T28b_h100_hw_minus_rc')
     for o, n in (('hardware pair', 'pair'), ('flip top1 (pp)', 'top-1 flip (pp)'),
                  ('flip success (pp)', 'success flip (pp)'), ('flip matters (pp)', 'flips that matter (pp)'))] +
    # SG3/I40, Table S13: column names with units
    [('T06_m4_m5', None, o, n, None) for o, n in M45.items()] +
    # SG3/I40, Table S20: statistics with units
    [('T08_glycans', 2, o, n, None) for o, n in {**SUCCESS, **STAT_PCT}.items() if o != 'flip\\_top1'] +
    [('T08_glycans', 2, '3 success-rate sanity (overall top-1, r1)',
      'check 3, success-rate sanity (overall top-ranked sample, r1)', None),
     ('T08_glycans', 2, '3 success-rate sanity (top-1 per seed, r1; secondary)',
      'check 3, success-rate sanity (top-ranked sample per seed, r1, secondary)', None)] +
    # SG3/I40, Table S22: statistics with units (rates in %, differences in percentage points)
    [('T12_cutoff_sensitivity', 2, o, n, None) for o, n in SUCCESS.items()] +
    [('T12_cutoff_sensitivity', 2, 'success\\_rate', 'success rate (\\%)', None),
     ('T12_cutoff_sensitivity', 2, 'success\\_difference', 'success difference (pp)', None),
     ('T12_cutoff_sensitivity', 2, 'spread\\_max\\_minus\\_min', 'largest minus smallest success rate (pp)', None),
     ('T12_cutoff_sensitivity', 0, 'HW minus RC', 'pair minus recompilation', None)] +
    [('T12_cutoff_sensitivity', 2, o, n, (0, 'primary pair flips')) for o, n in STAT_PCT.items()
     if o != 'flip\\_matters'] +
    [('T12_cutoff_sensitivity', 2, o, STAT_WORDS[o] + ' (pp)', (0, 'HW minus RC')) for o in STAT_PCT
     if o != 'flip\\_matters'] +
    # SG3/I40, Table S30: column names, yes and no
    # (the two sides of the contrast under one spanning header each, T16C_GROUP)
    [('T16c_exploratory_flips_list', None, o, n, None) for o, n in (
        ('seed\\_a', 'seed'), ('top1\\_a', 'first condition, top-ranked sample'),
        ('ligand\\_rmsd\\_a', 'first condition, ligand RMSD (\\AA{})'),
        ('pb\\_valid\\_a', 'first condition, PoseBusters valid'), ('top1\\_b', 'second condition, top-ranked sample'),
        ('ligand\\_rmsd\\_b', 'second condition, ligand RMSD (\\AA{})'),
        ('pb\\_valid\\_b', 'second condition, PoseBusters valid'), ('separated\\_by', 'separated by'),
        ('True', 'yes'), ('False', 'no'))] +
    # SG3/I40 and S59, Table S52: warm rerun yes or no, the provisioning names of the text, the bucket's unit
    [('T22d_a100_cost', None, o, n, None) for o, n in (
        ('warm', 'warm rerun'), ('True', 'yes'), ('False', 'no'), ('bucket', 'bucket (tokens)'))] +
    [('T22d_a100_cost', None, f'USD, {p}, {r}', f'USD, {q}, {r}', None)
     for p, q in (('standard', 'on demand'), ('spot', 'Spot'), ('flex-start', 'Flex-start'))
     for r in ('us-central1', 'us-east5', 'europe-west4', 'us-east4')] +
    # SG3/I40, Tables S57, S61, S62, and S67: statistics in words (S57 with units, the others have the unit in the
    # header)
    [('T21b_cpu60_six_vs_sixty', 1, o, n, None) for o, n in {**STAT_PCT, **M45}.items()
     if o in STATS_FU4] +
    [('T21b_cpu60_six_vs_sixty', 1, 'bit\\_identical\\_fraction', 'bit-identical sample pairs (\\%)', None)] +
    [(t, 3, o, n, None) for t in ('T25b_msa_official_minus_colabfold', 'T25c_msa_hw_minus_rc', 'T26b_sw_comparisons')
     for o, n in STAT_WORDS.items()] +
    # S42, Tables S24 and S43: quintiles of the margin, not the questions Q1 to Q3
    [(t, None, f'Q{i} (\\%)', f'quintile {i} (\\%)', None) for t in ('T13_exploratory_margin',
                                                                     'T19f_ppi_exploratory_margin') for i in range(1, 6)] +
    # S42, Table S42: the quartiles of the margin (analysis/ppi.py: np.percentile 25 and 75), not Q1 and Q3
    [('T19e_ppi_m3', 4, 'Q1', 'first quartile', None), ('T19e_ppi_m3', 5, 'Q3', 'third quartile', None)] +
    # S58, Table S48: the checks in words, without their internal numbers
    [('T22a_a100_checks', 0, o, n, None) for o, n in (
        ('1 exit codes (a100)', 'exit codes'),
        ('2a fresh runs started from an empty cache', 'fresh runs started from an empty cache'),
        ('2b warm rerun loaded the model compiled by the first run',
         'warm rerun loaded the model compiled by the first run'),
        ('2 bit-identity: warm rerun against r1, all outputs except the line recording when each file was written',
         'warm rerun bit-identical to r1, every output except the line that records when each file was written'),
        ('2 warm rerun coordinates identical to r1 (as written; M4)',
         'warm rerun coordinates identical to r1 (as written, M4)'),
        ('2 overall (2a, 2b, then bit-identity)', 'cache and warm-rerun checks, overall'))] +
    # S63/I47, Table S59: the host families of Follow-up 5 by name
    [('T23_feat_hosts', 0, o, n, None) for o, n in (('milan', 'Milan'), ('genoa', 'Genoa'),
                                                    ('cascadelake', 'Cascade Lake'), ('icelake', 'Ice Lake'))] +
    # SG4 (Table S19): the exit status and the failed allocation in words
    [('T18b_memlimit_processes', 2, '1 oom', '1, out of memory', None),
     ('T18b_memlimit_processes', 10, '4.50 allocation', 'failed allocation of 4.50', None)]
)
# ISC round 10 of 2026-12-19: more whole cells, in the same form as CELLS (listed with that date in the file header)
CELLS_1219 = (
    # Tables S1, S2, and S40: the follow-ups by number, not by their session labels (ppi is Follow-up 1, embed is
    # Follow-up 2: Table S3, rows "ppi: FU1" and "embed: FU2"); the column of Table S40 names its 30 targets by kind
    [('T01_platforms', None, 'ppi processes', 'Follow-up 1 processes', None),
     ('T01_platforms', None, 'embed processes', 'Follow-up 2 processes', None),
     ('T02_targets', None, 'ppi targets', 'Follow-up 1 targets', None),
     ('T02_targets', None, 'ppi, shallow alignment', 'Follow-up 1, shallow alignment', None),
     ('T19b_ppi_contrasts', None, 'ppi, 30 targets', 'protein-protein, 30 targets', None)] +
    # Table S49: the list with the serial comma (the cell as D1 writes it from "every A, Ah and AT session")
    [('T22a_a100_checks', 0, 'machine type of every A100, A100 highest and A100 Triton session',
      'machine type of every A100, A100 highest, and A100 Triton session', None)] +
    # Table S60: the CPU model strings of the hosts as the text writes them (the clock speed kept, with its unit)
    [('T23_feat_hosts', 3, 'Intel(R) Xeon(R) CPU @ 3.10GHz', 'Intel Xeon, 3.10 GHz', None),
     ('T23_feat_hosts', 3, 'Intel(R) Xeon(R) CPU @ 2.60GHz', 'Intel Xeon, 2.60 GHz', None)] +
    # Table S63: the pair as in Table S12 (T05), not "hardware"
    [('T25c_msa_hw_minus_rc', 1, 'hardware', 'pair', None)] +
    # Table S65: every value on its own row (SPLIT below), so the first column no longer says "per target"
    [('T25e_msa_inputs', 0, 'quantity (per target, 60 targets)', 'quantity (60 targets)', None)] +
    # Table S69: the symbol n in italics, as in the text
    [('T27_seeds_q3', 0, 'n seeds', '$n$ seeds', None)] +
    # ISC round 12 of 2026-12-19 (decision 3): the symbol n in italics in the other headers that name it (Tables S14
    # and S15, and the "n targets" column of Tables S74 and S80)
    [('T07a_q3_success', None, f'n = {k} (\\%)', f'$n = {k}$ (\\%)', None) for k in range(1, 6)] +
    [('T07b_q3_differences', 0, 'n seeds', '$n$ seeds', None),
     ('T31a_repl_contrasts', 3, 'n targets', '$n$ targets', None),
     ('T33a_large_contrasts', 3, 'n targets', '$n$ targets', None)] +
    # ISC round 12 of 2026-12-19 (decision 4): Table S60, the two kinds of entries named by what the decision rule of
    # Follow-up 5 reads (notes/analysis_plan.md row of 2026-10-18, Follow-up 5 implementation: the rule reads the 59
    # model-input arrays; the 5 host-side entries are compared and reported apart and do not trigger follow-up 5b)
    [('T23_feat_hosts', None, 'model inputs (decide)', 'model inputs (read by the rule)', None),
     ('T23_feat_hosts', None, 'host-side (reported apart)', 'host-side (outside the rule)', None)]
)
DATED = len(CELLS)   # CELLS[DATED:] and PARTS[PARTS_DATED:] are those of 2026-12-19
# ISC round 13 of 2026-12-19 (note 15 of Lorenzo): one sign for each meaning of a cell without a number, in the paper
# and the supplement. A measure that does not apply is an empty cell (S1: libtpu off the TPUs); an arm that did not run
# a seed prints "not run" (S14: the Xeon ran seeds 1 and 2); a quantity not recorded prints "not measured" (S65: the
# ColabFold server) and "not computed" (S40: statistics that the main study did not compute); a yes/no column prints
# "no", as the other yes/no columns (S21 and S42 left those cells empty).
CELLS_1913 = (
    [('T01_platforms', 7, '-', '', None)] +
    [('T07a_q3_success', j, '', 'not run', (0, 'Xeon')) for j in (3, 4, 5)] +
    [('T17_glycan_audit', j, '', 'no', None) for j in (6, 7)] +
    [('T19d_ppi_per_target', 3, '', 'no', None)] +
    [('T25e_msa_inputs', 1, '', 'not measured', None)] +
    [('T19b_ppi_contrasts', 4, '', 'not computed', None)]   # S40: statistics that the main study did not compute
)
CELLS = CELLS + CELLS_1219 + CELLS_1913   # the SPLIT rows of T25e below carry the new cell
DATED_1220 = len(CELLS)   # CELLS[DATED_1220:] are those of 2026-12-20
# ISC round 20 of 2026-12-20: Table S18 (T18_memlimit) as Table S19 writes it: "out of memory" for "oom", the unit after
# the available memory (results/analysis/memlimit_20261014/summary.csv, error_available_gib), a comma for the
# semicolon inside the L4 and L4 Triton cells, and the unit of the sizes (7D5C padded to AlphaFold 3's token buckets)
CELLS_1220 = (
    [('T18_memlimit', 3, f'oom: {a} GiB required, {b} available', f'out of memory: {a} GiB required, {b} GiB available',
      None) for a, b in (('20.95', '15.75'), ('31.82', '31.24'))] +
    [('T18_memlimit', 3, f'oom: allocation of 4.50 GiB failed; compiled peak + args {p} GiB',
      f'out of memory: allocation of 4.50 GiB failed, compiled peak + args {p} GiB', None) for p in ('28.24', '26.64')] +
    [('T18_memlimit', 1, 'largest completed size', 'largest completed size (tokens)', None),
     ('T18_memlimit', 2, 'first failing size', 'first failing size (tokens)', None)]
)
CELLS = CELLS + CELLS_1220
# ISC version of 2026-12-20: Tables S40, S46, and S47 name M5 as the difference of a score, with the labels of
# Tables S13 and S58 (M45 above); M5 is the absolute difference of the score between the two runs (analysis/ppi.py
# through analysis/contrasts.py, analysis/embed.py: abs(ra - rb)); after DATED_1220, so that the comments of the
# regenerated tables date these substitutions 2026-12-20
CELLS = CELLS + [('T19b_ppi_contrasts', 2, 'M5 ranking score median', 'M5 ranking-score difference, median', None),
                 ('T19b_ppi_contrasts', 2, 'M5 ipTM median', 'M5 ipTM difference, median', None),
                 ('T20a_embed_pairs', 6, 'M5 ranking score', 'M5 ranking-score difference', None),
                 ('T20b_embed_per_target', 7, 'M5 ranking score median', 'M5 ranking-score difference, median', None)]
# ISC 2026-12-20: Table S66 (T24) holds rates and differences of rates in the same columns, so its three headers drop
# "(%)"; the note of the table in the supplement gives both units (rates in %, rows marked (pp) in percentage points)
CELLS = CELLS + [('T24_fu67_contrasts', None, STAT_PCT[k], STAT_WORDS[k], None) for k in STAT_PCT]
# ISC round 10 of 2026-12-19 (Table S65): rows that held several values in one cell become one row per value, in the
# same order, with the same numbers ({table: [(old row, [new rows])]}, rows without the closing \\, as printed after
# the substitutions above). SPLIT checks every replacement: in each value column, the numbers of the new rows, read in
# order, are those of the old cell, or the old cell is repeated on every new row (the ColabFold column, which has no
# templates and no pipeline run); the new labels hold no number that the old label does not hold (0.95, 10).
SPLIT = {'T25e_msa_inputs': [
    ('templates in all; own entry; identity $\\geq$ 0.95; entry contains the target ligand & 0 & 240; 0; 100; 21',
     ['templates, all targets & 0 & 240', "templates from the target's own entry & 0 & 0",
      'templates with identity $\\geq$ 0.95 & 0 & 100', 'templates whose entry contains the target ligand & 0 & 21']),
    ('pipeline wall time (s), median; max & not measured & 702; 2847',
     ['pipeline wall time, median (s) & not measured & 702', 'pipeline wall time, maximum (s) & not measured & 2847']),
    ('pipeline peak VM memory (MiB), median; max & not measured & 2361.5; 8890',
     ['pipeline peak VM memory, median (MiB) & not measured & 2361.5', 'pipeline peak VM memory, maximum (MiB) & not measured & 8890']),
    ('determinism, 10 pilot targets: run2 = run1; second host = first & not measured & 10/10; 10/10',
     ['identical output on a second run, 10 pilot targets & not measured & 10/10',
      'identical output on a second host, 10 pilot targets & not measured & 10/10']),
]}
# ISC round 10 of 2026-12-19: value columns printed with fixed digits. INTEGERS ({table: columns}): a value rounded to
# the unit by the generator and printed with ".0" loses the ".0" (Tables S53 and S59, median wall times; any other
# decimal stops the script). SIGFIG ({table: {column: digits}}): every number written with fewer significant digits
# than the generator's format ('{:.2g}' drops trailing zeros) gets its zeros back (Table S26: 0.0002 is 0.00020); only
# zeros are added.
INTEGERS = {'T21c_cpu60_cost_memory': {2}, 'T22d_a100_cost': {3}}
SIGFIG = {'T15_exploratory_perturbation': {1: 2, 2: 2}}
# Parts of cells (table or '*', old, new): one unit and one spelling (SG4, S36), "vs" for a pair of runs and "minus"
# for a difference of success rates (SG4, R13-22)
PARTS = [
    ('*', '(angstrom)', '(\\AA{})'), ('*', 'AlphaFold3', 'AlphaFold 3'), ('*', 'median abs score', 'median absolute score'),
    ('T17_glycan_audit', 'neighbours', 'neighbors'),
    ('T20a_embed_pairs', ' r1 - ', ' r1 vs '), ('T20b_embed_per_target', ' r1 - ', ' r1 vs '),
    ('T27_seeds_q3', 'v5e - L4 (', 'v5e minus L4 ('),
    ('T09_cost', 'bucket', 'bucket (tokens)'), ('T21c_cpu60_cost_memory', 'bucket', 'bucket (tokens)'),
]
PARTS_DATED = len(PARTS)
PARTS += [
    # ISC round 10 of 2026-12-19: "Follow-up N" with a capital, as everywhere else in the paper
    ('T26a_sw_contrasts', '(follow-up 7)', '(Follow-up 7)'), ('T29_fu11_12_main', 'follow-up 11, ', 'Follow-up 11, '),
]
PARTS_1222 = len(PARTS)
PARTS += [
    # ISC round 31 of 2026-12-22 (reading notes, Table S19): the asterisk outside the width of the cell, so that 1024
    # stands in line with the other sizes
    ('T18b_memlimit_processes', '1024*', '1024\\rlap{*}'),
]
DIFF = r'^(v5e|v6e|L4|L4 Triton) - (L4|L4 Triton|v6e|Xeon)'
PARTS_RE = [('T12_cutoff_sensitivity', re.compile(DIFF + r' \(n = (\d)\)$'), r'\1 minus \2 (n = \3)'),
            ('T07b_q3_differences', re.compile(DIFF + r'$'), r'\1 minus \2')]
# ISC round 12 of 2026-12-19 (decision 3): the symbol n in italics in the row labels of Table S22, "(n = 3)" as "($n = 3$)",
# after the rule above
PARTS_RE_1219 = [('T12_cutoff_sensitivity', re.compile(r'\(n = (\d)\)$'), r'($n = \1$)')]
# SG4: the same number in one style. Fixed decimals for the price and RMSD columns ({table: {column: decimals}}; only
# zeros are added, a value with more decimals stops the script); every other value keeps its digits.
DECIMALS = {'T09_cost': {5: 3, 6: 3}, 'T21c_cpu60_cost_memory': {3: 3, 4: 3},
            'T22d_a100_cost': {j: 3 for j in range(4, 16)}, 'T16c_exploratory_flips_list': {4: 2, 7: 2}}
# ISC round 31 of 2026-12-22 (reading notes, Table S17): two decimals in both memory columns, as DECIMALS. The added zeros
# are the digits of results/analysis/main_20261014/primary_v2/cost/memory.csv rounded to two decimals (2.6047 is 2.60,
# 5.1033 and 5.1008 are 5.10, 1.3957 and 1.3975 are 1.40, 1.3025 is 1.30: analysis/tests/test_paper_assets_isc.py).
DECIMALS_1222 = {'T10_memory': {3: 2, 4: 2}}
MINUS = re.compile(r'(?<![\w.$\\{}-])-(?=\d)')           # a hyphen used as a minus sign before a number
EXPONENT = re.compile(r'(?<![\w.])(\d+(?:\.\d+)?e-0\d)(?![\w.])')
BRACKET_PLUS = re.compile(r'(?<=[\[,] )\+(?=\d)|(?<=\[)\+(?=\d)')
VALUE = re.compile(r'-?\d+(?:\.\d+)?(?:e-?\d+)?')


def values(cell):
  """The numbers of a cell as floats, signs included ($-$ and + read as signs)."""
  return [float(v) for v in VALUE.findall(cell.replace('$-$', '-').replace('+', '').replace('AlphaFold 3', 'AlphaFold3'))]


def positional(v):
  """'8.83e-05' -> '0.0000883': the same digits without the exponent (decimal is not imported: paper/tools/numbers.py
  hides the standard library module numbers that it needs)."""
  mant, exp = v.split('e')
  whole, _, frac = mant.partition('.')
  point = len(whole) + int(exp)
  if point > 0:
    raise SystemExit(f'positional: {v}')
  return '0.' + '0' * -point + (whole + frac).lstrip('0')


def pad(cell, digits, name):
  def one(m):
    v = m.group(0)
    d = len(v.split('.')[1]) if '.' in v else 0
    if d > digits:
      raise SystemExit(f'{name}: {v} has more than {digits} decimals')
    return v + ('.' if d == 0 else '') + '0' * (digits - d)
  return re.sub(r'(?<![\w.])\d+(?:\.\d+)?(?![\w.])', one, cell)


def integer(cell, name):
  """'102.0' -> '102' (INTEGERS); a value with a decimal other than .0 stops the script."""
  m = re.fullmatch(r'(-?\d+)\.0', cell)
  if not m:
    if re.fullmatch(r'-?\d+', cell):
      return cell
    raise SystemExit(f'{name}: {cell} is not a whole number written with .0')
  return m.group(1)


def sigfig(cell, digits):
  """Zeros added to every decimal number of the cell written with fewer than `digits` significant digits (SIGFIG);
  whole numbers such as the 0 of '0 [0, 0]' are left as written."""
  def one(m):
    v = m.group(0)
    if '.' not in v:
      return v
    sig = len(v.replace('.', '').lstrip('-').lstrip('0'))
    return v + '0' * max(0, digits - sig) if sig else v
  return re.sub(r'(?<![\w.])\d+\.\d+(?![\w.])', one, cell)


def is_header(cells):
  """A header row of a table: no cell is a number or an interval."""
  return not any(re.fullmatch(r'\$?-?\$?[\d.]+(?: \[.*\])?', c) for c in cells)


def split_rows(name, lines):
  """SPLIT: one row per value, with the checks of SPLIT's comment; returns the new lines and the substitutions."""
  rules, done = list(SPLIT.get(name, [])), []
  out = []
  for line in lines:
    row = re.sub(r'\s*\\\\\s*$', '', line)
    hit = [r for r in rules if r[0] == row]
    if not hit:
      out.append(line)
      continue
    old, new = hit[0]
    rules.remove(hit[0])
    oc = old.split(' & ')
    nc = [r.split(' & ') for r in new]
    if any(len(c) != len(oc) for c in nc):
      raise SystemExit(f'{name}: SPLIT changes the number of columns of {old!r}')
    for j in range(1, len(oc)):
      seq = [v for c in nc for v in values(c[j])]
      if seq != values(oc[j]) and any(c[j] != oc[j] for c in nc):
        raise SystemExit(f'{name}: SPLIT changes the numbers of column {j} of {old!r}')
    if not {v for c in nc for v in numbers(c[0])} <= set(numbers(oc[0])):
      raise SystemExit(f'{name}: SPLIT adds a number to the label {oc[0]!r}')
    out += [r + ' \\\\' for r in new]
    done.append(f'"{oc[0]}" -> one row per value: ' + '; '.join(f'"{c[0]}"' for c in nc) + ' (ISC 2026-12-19)')
  if rules:
    raise SystemExit(f'{name}: SPLIT rows not found: {[r[0] for r in rules]}')
  return out, done


USED = set()      # CELLS rules that matched (each must match somewhere)
PARTS_USED = set()   # PARTS rules that matched (those of a named table must match in it)


def isc_line(name, line, done):
  """The substitutions of the ISC version on one tabular row; the value cells must keep their numbers. done counts
  each substitution made."""
  m = re.match(r'^(.*?)(\s*\\\\.*)?$', line)
  row, end = m.group(1), m.group(2) or ''
  if '&' not in row:
    return line
  # ISC round 13 of 2026-12-19: split on every unescaped &, so that trailing empty cells ("&  &  \\\\") are cells of
  # their own; an unchanged row joins back to the same text
  cells = re.split(r'(?<!\\)&', row)
  stripped = [c.strip() for c in cells]
  out = []
  for j, c in enumerate(cells):
    s = c.strip()
    lead = c[:len(c) - len(c.lstrip())] if s else (' ' if j else '')
    trail = c[len(c.rstrip()):] if s else (' ' if j < len(cells) - 1 else '')
    new, mapped = s, False
    for k, (t, col, old, rep, cond) in enumerate(CELLS):
      if t in ('*', name) and (col is None or col == j) and s == old and \
          (cond is None or (cond[0] < len(stripped) and stripped[cond[0]] == cond[1])):
        new, mapped = rep, True
        USED.add(k)
        date = '2026-12-20' if k >= DATED_1220 else '2026-12-19' if k >= DATED else '2026-12-08'
        key = f'"{old}" -> "{rep}" (ISC {date})'
        done[key] = done.get(key, 0) + 1
        break
    if not mapped:
      for k, (t, old, rep) in enumerate(PARTS):
        if t in ('*', name) and old in new:
          PARTS_USED.add(k)
          new = new.replace(old, rep)
          date = '2026-12-22' if k >= PARTS_1222 else '2026-12-19' if k >= PARTS_DATED else '2026-12-08'
          key = f'"{old}" -> "{rep}" (ISC {date})'
          done[key] = done.get(key, 0) + 1
      for t, rx, rep in PARTS_RE:
        if t == name and rx.search(new):
          key = f'"{rx.pattern}" -> "{rep}" (ISC 2026-12-08)'
          done[key] = done.get(key, 0) + 1
          new = rx.sub(rep, new)
      for t, rx, rep in PARTS_RE_1219:
        if t == name and rx.search(new):
          key = f'"{rx.pattern}" -> "{rep}" (ISC 2026-12-19, round 12)'
          done[key] = done.get(key, 0) + 1
          new = rx.sub(rep, new)
      fmt = EXPONENT.sub(lambda x: positional(x.group(1)), new)
      fmt = BRACKET_PLUS.sub('', fmt)
      fmt = MINUS.sub('$-$', fmt)
      if j in DECIMALS.get(name, {}) and VALUE.fullmatch(s):
        fmt = pad(fmt, DECIMALS[name][j], name)
      if values(fmt) != values(s):
        raise SystemExit(f'{name}: the ISC substitutions changed the numbers of a cell: {s!r} -> {fmt!r}')
      if fmt != new:
        key = 'numbers in one style: minus sign, no exponent, no + in brackets, fixed decimals (ISC 2026-12-08, SG4)'
        done[key] = done.get(key, 0) + 1
      new = fmt
      if j in DECIMALS_1222.get(name, {}) and VALUE.fullmatch(s):
        fmt = pad(new, DECIMALS_1222[name][j], name)
        if fmt != new:
          key = f'trailing zeros to {DECIMALS_1222[name][j]} decimals (ISC 2026-12-22)'
          done[key] = done.get(key, 0) + 1
        new = fmt
      # ISC round 10 of 2026-12-19: whole numbers without ".0", and the significant digits of the generator's format
      if j in INTEGERS.get(name, ()) and VALUE.fullmatch(s) and not is_header(stripped):
        fmt = integer(new, name)
        if fmt != new:
          key = 'a whole number without ".0" (ISC 2026-12-19)'
          done[key] = done.get(key, 0) + 1
        new = fmt
      if j in SIGFIG.get(name, {}) and not is_header(stripped):
        fmt = sigfig(new, SIGFIG[name][j])
        if fmt != new:
          key = f'trailing zeros back to {SIGFIG[name][j]} significant digits (ISC 2026-12-19)'
          done[key] = done.get(key, 0) + 1
        new = fmt
      if values(new) != values(s):
        raise SystemExit(f'{name}: the ISC substitutions changed the numbers of a cell: {s!r} -> {new!r}')
    out.append(lead + new + trail if (s or mapped) else c)
  return '&'.join(out) + end


STRIP = re.compile(r'AlphaFold 3|v5e|v6e|L4|A100|H100|float32|\\S\d+|section \d+|Follow-up \d+|\b(?:' + ARM + r')\b')


def numbers(text):
  return re.findall(r'\d+(?:\.\d+)?', STRIP.sub(' ', text))


def arm(code):
  return ARMS[code]


def contrast(m, start):
  """One contrast code -> its short name; start: the code opens the cell."""
  kind, args = m.group('kind'), m.group('args')
  if kind in ('HW', 'HWh'):
    a, b = args.split(',')
    if kind == 'HWh':
      return ' vs '.join(arm(x) + ('' if x == 'C' else ' highest') for x in (a, b))
    return f'{arm(a)} vs {arm(b)}'
  if kind == 'RC' and args in ('P', 'Q'):
    return ('first platform' if args == 'P' else 'second platform')
  cap, low = FORMS[kind]
  return (cap if start else low).format(x=arm(args))


CONTRAST = re.compile(r'\b(?P<kind>HWh|HW|RC|SD|PR|W|IN|SW|DU)\((?P<args>(?:' + ARM + r'|P|Q)(?:,(?:' + ARM + r'))?)\)')


def relabel_cell(cell):
  lead = len(cell) - len(cell.lstrip())
  body = cell.strip()
  if not body:
    return cell
  keep = {}
  for i, p in enumerate(PROTECT):
    if p in body:
      keep[f'@@{i}@@'] = p
      body = body.replace(p, f'@@{i}@@')
  # contrasts written as codes
  body = CONTRAST.sub(lambda m: contrast(m, m.start() == 0), body)
  # DU and DET without a platform are the L4's
  body = re.sub(r'^DU\b', 'L4 Triton vs L4', body)   # ISC round 7 of 2026-12-12: one name for point 3
  body = re.sub(r'^DET\b', 'Deterministic flag, L4', body)   # ISC 2026-12-08 (SG8): the flag's one name
  body = re.sub(r'\bDU\b', 'L4 Triton vs L4', body)
  body = re.sub(r'\bDET\b', 'deterministic flag L4', body)
  # differences between two arms written as "V5-G": spaced minus between the names
  body = re.sub(r'\b(' + ARM + r')-(' + ARM + r')\b', lambda m: f'{arm(m.group(1))} - {arm(m.group(2))}', body)
  # D2 in figure labels
  body = body.replace('(target, seed) bit-identical', 'predictions bit-identical')
  # figures write "HW(V5,G) - RC(V5)": the same "minus" as the tables
  body = body.replace(' - recompile ', ' minus recompile ')
  # remaining arm codes
  body = re.sub(r'\b(' + ARM + r')\b', lambda m: arm(m.group(1)), body)
  for k, p in keep.items():
    body = body.replace(k, p)
  return cell[:lead] + body + (' ' if cell.endswith(' ') else '')


def relabel_line(line):
  """D1 on every cell of a tabular row; the row end (\\\\) is kept."""
  m = re.match(r'^(.*?)(\s*\\\\.*)?$', line)
  row, end = m.group(1), m.group(2) or ''
  return ' & '.join(relabel_cell(c) for c in row.split(' & ')) + end


# Terms of the paper on the finished table: {table: [(old, new)]}, longest first; every pair must match
TERMS = {'T03_checks': [('M2 top-1 of each process', 'M2 top-ranked sample of each process'), ('(overall top-1, r1)', '(main output, r1)')],
 'T04_flip_rates': [('deterministic ops (plan', 'deterministic flag (plan'),
                    ('both at highest (plan', 'highest-precision contrast (plan'),
                    ('warm-cache check', 'warm rerun'),
                    ('seed yardstick', 'seed contrast'),
                    ('default use', 'default Triton attention')],
 'T05_hw_minus_rc': [('flips that\\\\matter (pp)', 'flips that\\\\matter\\\\(points)'),
                     ('both at highest (plan', 'highest-precision contrast (plan'),
                     ('second platform', 'second-named platform'),
                     ('first platform', 'first-named platform')],
 'T06_m4_m5': [('deterministic ops (plan', 'deterministic flag (plan'), ('both at highest (plan', 'highest-precision contrast (plan')],
 'T07b_q3_differences': [],
 'T08_glycans': [('success, top-ranked sample per seed (\\%)', 'per-seed success rate (\\%)'),
                 ('success, overall top-ranked sample (\\%)', 'success rate of the main output (\\%)'),
                 ('(overall top-ranked sample, r1)', '(main output, r1)')],
 'T09_cost': [('platform & bucket', 'arm & bucket')],
 'T10_memory': [('platform & bucket', 'arm & bucket'), ('peak + args', 'peak + arguments')],
 'T12_cutoff_sensitivity': [('success, top-ranked sample per seed (\\%)', 'per-seed success rate (\\%)'),
                            ('success, overall top-ranked sample (\\%)', 'success rate of the main output (\\%)'),
                            ('success difference (pp)', 'success-rate difference (points)'),
                            ('second platform', 'second-named platform'),
                            ('first platform', 'first-named platform')],
 'T18_memlimit': [('peak + args', 'peak + arguments')],
 'T18b_memlimit_processes': [('peak +\\\\args', 'peak +\\\\arguments')],
 'T19a_ppi_success': [('overall (5 seeds)', 'main output (5 seeds)')],
 'T19b_ppi_contrasts': [('bit-identical sample pairs', 'bit-identical samples'),
                        ('flip, overall top-1 (\\%)', 'flip, main output (\\%)'),
                        ('success flip per seed', 'success flip per prediction'),
                        ('top-1 flip per seed', 'top-1 flip per prediction')],
 'T19c_ppi_hw_minus_rc': [('second platform', 'second-named platform'), ('first platform', 'first-named platform')],
 'T19e_ppi_m3': [('seed units', 'predictions')],
 'T21a_cpu60_contrasts': [('both at highest (plan', 'highest-precision contrast (plan'), ('seed yardstick', 'seed contrast')],
 'T21b_cpu60_six_vs_sixty': [('bit-identical sample pairs', 'bit-identical samples')],
 'T22b_a100_contrasts': [('both at highest (plan', 'highest-precision contrast (plan'),
                         ('warm-cache check', 'warm rerun'),
                         ('seed yardstick', 'seed contrast'),
                         ('default use', 'default Triton attention')],
 'T22c_a100_hw_minus_rc': [('second platform', 'second-named platform'), ('first platform', 'first-named platform')],
 'T24_fu67_contrasts': [('input yardstick', 'input contrast')],
 'T25a_msa_contrasts': [('warm-cache check', 'warm rerun'), ('seed yardstick', 'seed contrast')],
 'T25b_msa_official_minus_colabfold': [],
 'T25c_msa_hw_minus_rc': [],
 'T25d_msa_success_rates': [('top-1 per seed success (\\%)', 'per-seed success rate (\\%)')],
 'T26b_sw_comparisons': [],
 'T27_seeds_q3': [('us L4 (60, pp)', 'us L4 (60, points)'), ('us L4 (39, pp)', 'us L4 (39, points)')],
 'T28a_h100_contrasts': [('seed yardstick', 'seed contrast')],
 'T28b_h100_hw_minus_rc': [('& top-1 flip (pp) & success flip (pp) & flips that matter (pp)',
                            '& \\begin{tabular}[b]{@{}l@{}}top-1 flip\\\\(points)\\end{tabular} & \\begin{tabular}[b]{@{}l@{}}success '
                            'flip\\\\(points)\\end{tabular} & \\begin{tabular}[b]{@{}l@{}}flips that\\\\matter (points)\\end{tabular}'),
                           ('second platform', 'second-named platform'),
                           ('first platform', 'first-named platform')],
 'T29_fu11_12_main': [('& top-1 & success &', '& top-1 flip & success flip &')],
 'T30_fu10_main': [('& top-1 & success &', '& top-1 flip & success flip &')],
 'T31a_repl_contrasts': [('& top-1 (\\%) & success (\\%) &', '& top-1 flip (\\%) & success flip (\\%) &'), ('seed yardstick', 'seed contrast')],
 'T31b_repl_hw_minus_rc': [('& top-1 (pp) & success (pp) &',
                            '& \\begin{tabular}[b]{@{}l@{}}top-1 flip\\\\(points)\\end{tabular} & \\begin{tabular}[b]{@{}l@{}}success '
                            'flip\\\\(points)\\end{tabular} &'),
                           ('\\begin{tabular}{lllllll}', '\\begin{tabular}{ll>{\\raggedright\\arraybackslash}p{66pt}llll}'),
                           ('second platform', 'second-named platform'),
                           ('first platform', 'first-named platform')],
 'T31c_repl_next_to_main': [('& top-1 & success &', '& top-1 flip & success flip &')],
 'T31d_repl_pooled': [('& top-1 & success &', '& top-1 flip & success flip &')],
 'T31e_repl_success': [('success rate of the per-seed top-1 (\\%)', 'per-seed success rate (\\%)')],
 'T32a_prec5_contrasts': [('& top-1 (\\%) & success (\\%) &', '& top-1 flip (\\%) & success flip (\\%) &')],
 'T32b_prec5_hw_minus_rc': [('& top-1 (pp) & success (pp) &',
                             '& \\begin{tabular}[b]{@{}l@{}}top-1 flip\\\\(points)\\end{tabular} & \\begin{tabular}[b]{@{}l@{}}success '
                             'flip\\\\(points)\\end{tabular} &')],
 'T33a_large_contrasts': [('& top-1 (\\%) & success (\\%) &', '& top-1 flip (\\%) & success flip (\\%) &'), ('seed yardstick', 'seed contrast')],
 'T33b_large_differences': [('& top-1 (pp) & success (pp) &',
                             '& \\begin{tabular}[b]{@{}l@{}}top-1 flip\\\\(points)\\end{tabular} & \\begin{tabular}[b]{@{}l@{}}success '
                             'flip\\\\(points)\\end{tabular} &'),
                            ('second platform', 'second-named platform'),
                            ('first platform', 'first-named platform'),
                            ('p{86pt}lllll}', 'p{86pt}>{\\raggedright\\arraybackslash}p{66pt}llll}')],
 'T33c_large_by_group': [('& top-1 (pp) & success (pp) &',
                          '& \\begin{tabular}[b]{@{}l@{}}top-1 flip\\\\(points)\\end{tabular} & \\begin{tabular}[b]{@{}l@{}}success '
                          'flip\\\\(points)\\end{tabular} &'),
                         ('flips that\\\\matter (pp)', 'flips that\\\\matter\\\\(points)')],
 'T33e_large_success': [('success rate of the per-seed top-1 (\\%)', 'per-seed success rate (\\%)')]}
# Differences of two rates carry their sign, as in the other tables of the paper: every "x [a, b]" cell of these
# tables, and in T12 and T24 the rows marked (points); 0.0 has no sign
SIGNED = ['T05_hw_minus_rc', 'T07b_q3_differences', 'T19c_ppi_hw_minus_rc', 'T22c_a100_hw_minus_rc',
 'T25b_msa_official_minus_colabfold', 'T25c_msa_hw_minus_rc', 'T26b_sw_comparisons', 'T27_seeds_q3',
 'T28b_h100_hw_minus_rc', 'T30_fu10_main', 'T33c_large_by_group']
PLUS = re.compile(r'(?<=& )(?!0\.0 )(\d+\.\d+ \[)')


def terms(text, name):
  used, out = set(), []
  for line in text.split('\n'):
    if not line.startswith('%'):
      for old, new in TERMS.get(name, []):
        if old in line:
          used.add(old)
          line = line.replace(old, new)
      line = line.replace('(pp)', '(points)').replace(', pp)', ', points)')
      if name in SIGNED or (name in ('T12_cutoff_sensitivity', 'T24_fu67_contrasts') and '(points)' in line):
        line = PLUS.sub(r'+\1', line)
    out.append(line)
  unused = [old for old, _ in TERMS.get(name, []) if old not in used]
  if unused:
    raise SystemExit(f'{name}: terms that matched nothing: {unused}')
  return '\n'.join(out)


def main():
  src, dest = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
  dest.mkdir(parents=True, exist_ok=True)
  for f in sorted(src.glob('*.tex')):
    lines, done = f.read_text().splitlines(), []
    d1, isc = {}, {}
    for i, line in enumerate(lines):
      if line.startswith('%'):
        continue
      for table, old, new in RULES:
        if table in ('*', f.stem) and old in line:
          n = line.count(old)
          line = line.replace(old, new)
          done.append(f'{n} x "{old}" -> "{new}"')
      before = line
      for table, old, new in TEXT:
        if table in ('*', f.stem) and old in line:
          n = line.count(old)
          line = line.replace(old, new)
          done.append(f'{n} x "{old.strip()}" -> "{new.strip()}"')
      if f.stem not in SKIP_D1 and '&' in line:
        new = relabel_line(line)
        if new != line:
          for o, n in zip(line.split(' & '), new.split(' & ')):
            if o.strip() != n.strip():
              key = (re.sub(r'\s*\\\\.*$', '', o.strip()), re.sub(r'\s*\\\\.*$', '', n.strip()))
              d1[key] = d1.get(key, 0) + 1
          line = new
      if numbers(before) != numbers(line):
        raise SystemExit(f'{f.name}: numbers changed by D1 in line {i + 1}:\n  {before}\n  {line}')
      line = isc_line(f.stem, line, isc)
      lines[i] = line
    lines, split = split_rows(f.stem, lines)
    done += split
    for old in EXPECTED.get(f.stem, []):
      if not any(old in d for d in done):
        raise SystemExit(f'{f.name}: expected substitution of "{old}" did not apply')
    done += [f'{n} x "{o}" -> "{w}" (D1)' for (o, w), n in d1.items()]
    done += [f'{n} x {k}' for k, n in isc.items()]
    head = [f'% Relabeled by paper/tools/relabel_tables.py from assets/tables/{f.name}; numbers unchanged.']
    head += [f'% substitution: {d}' for d in done] or ['% substitution: none']
    text = '\n'.join(head + lines) + '\n'
    if f.stem in LAYOUT:
      opts = LAYOUT[f.stem]
      text = layout(text, name=f.stem, **opts)
      text = text.replace('\n', f'\n% layout for the supplement at 8 pt (tools/table_layout.py, cells unchanged): '
                          f'{", ".join(sorted(opts))}\n', 1)
    if f.stem in BLOCKS:
      text = blocks(text, f.stem)
      text = text.replace('\n', f'\n% second block: the rows "{BLOCKS[f.stem][0]}" under a header of their own, cells '
                          'unchanged (ISC 2026-12-19, round 11)\n', 1)
    if f.stem in COLSEP:
      text = colsep(text, COLSEP[f.stem], f.stem)
      text = text.replace('\n', f'\n% column spacing {COLSEP[f.stem]}, so that the table prints at 8 pt '
                          '(ISC 2026-12-19)\n', 1)
    text = terms(text, f.stem)
    (dest / f.name).write_text(text)
  unused = [CELLS[k][:4] for k in range(len(CELLS)) if k not in USED]
  if unused:
    raise SystemExit(f'ISC substitutions that matched no cell: {unused}')
  unused = [PARTS[k] for k in range(len(PARTS)) if k not in PARTS_USED and PARTS[k][0] != '*']
  if unused:
    raise SystemExit(f'ISC substitutions of parts that matched no cell: {unused}')
  print(f'   {len(list(src.glob("*.tex")))} tables relabeled into {dest.name}/')


if __name__ == '__main__':
  main()
