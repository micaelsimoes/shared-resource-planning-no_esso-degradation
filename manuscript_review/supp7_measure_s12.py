#!/usr/bin/env python3
"""Measure the number of lines of every cell of Table S12 (longtable in s8.tex) with a scratch Tectonic build.

Method: the s8.tex fragment is copied, its longtable column specification is instrumented so that every p-column cell
ends with  \\endgraf\\message{[MEAS <row> <col> \\the\\prevgraf]}  (after the paragraph ends, \\prevgraf = its number
of lines; \\message, not \\typeout: TeX disables \\prevgraf while a \\write is expanded, so \\typeout reads 0) and the first column steps a row counter. The preamble is the supplement's own (supplement.tex up to
\\begin{document}). A control longtable with the same column types and cells forced to 1, 2, 3 and 5 lines
(\\newline) is measured first; the method is valid only if the control reads back exactly.
Usage: supp7_measure_s12.py S8_TEX SUPPLEMENT_TEX WORKDIR [COLSPEC_OVERRIDE]
  environment: MEAS_GEOMETRY='\\newgeometry{...}' replaces the one \\newgeometry line of the fragment (margin sweeps
  of supplement v7); MEAS_ROWS_CSV=PATH also writes the per-row table (no, lines per p column, row maximum, the
  location cell) as CSV; MEAS_FONT / MEAS_LANDSCAPE as below (exploratory only, not used for v7).
Prints JSON: per row (D-number order) the line count of each p column and the row maximum; the text width is read
after the table (so a \\newgeometry inside the fragment is in force); page count, column widths and overfull boxes
from an uninstrumented build of the same fragment.
ZERO SOLVES: imports nothing from the project; runs Tectonic --only-cached only.
Supplement v7 (P5.15 S56, 2026-12-07): copied from the first Worker's scratch tool (sha256 9c627561...) with the
MEAS_GEOMETRY override and the text width read after the table added.
"""
import json
import os
import re
import subprocess
import sys

s8_path, supp_path, work = sys.argv[1:4]
override = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(work, exist_ok=False)
s8 = open(s8_path, encoding='utf-8').read()
pre = open(supp_path, encoding='utf-8').read().split('\\begin{document}')[0]
m = re.search(r'\\begin\{longtable\}\{(.*)\}\n', s8)
spec = m.group(1)
if override:
    s8 = s8.replace('\\begin{longtable}{' + spec + '}', '\\begin{longtable}{' + override + '}')
    spec = override
FONT = os.environ.get('MEAS_FONT')            # e.g. '{\\tiny\\setlength{\\tabcolsep}{2pt}' replaces the table's opening line
LANDSCAPE = os.environ.get('MEAS_LANDSCAPE') == '1'
if FONT:
    old = '{\\scriptsize\\setlength{\\tabcolsep}{2pt}\n\\begin{longtable}'
    assert s8.count(old) == 1
    s8 = s8.replace(old, FONT + '\n\\begin{longtable}')
GEOM = os.environ.get('MEAS_GEOMETRY')
if GEOM:
    gl = [ln for ln in s8.split('\n') if ln.startswith('\\newgeometry{')]
    assert len(gl) == 1, gl
    s8 = s8.replace(gl[0], GEOM)
if LANDSCAPE:     # lscape / pdflscape / rotating are not in the Tectonic cache: the whole measurement page is A4 landscape
    g = '\\usepackage[a4paper,margin=1in]{geometry}'
    assert pre.count(g) == 1
    pre = pre.replace(g, '\\usepackage[a4paper,landscape,margin=1in]{geometry}')


TW = '\\message{[MEAS TEXTWIDTH \\the\\textwidth\\space LINEWIDTH \\the\\linewidth]}'


def instrument(spec):
    # first column: step the row counter; every p{..} column: report its line count
    out = spec.replace('@{}l', '@{}>{\\global\\advance\\measrow by 1\\relax}l', 1)
    k = [0]

    def rep(mm):
        k[0] += 1
        return mm.group(0) + '<{\\endgraf\\message{[MEAS \\the\\measrow\\space ' + str(k[0]) + ' \\the\\prevgraf]}}'
    out = re.sub(r'p\{[^}]*\}', rep, out)
    return out, k[0]


ispec, npcol = instrument(spec)
s8i = s8.replace('\\begin{longtable}{' + spec + '}', '\\begin{longtable}{' + ispec + '}')
assert s8i != s8
assert s8i.count('\\end{longtable}}\n') == 1
s8i = s8i.replace('\\end{longtable}}\n', '\\end{longtable}}\n' + TW + '\n')     # text width in force at the table
ctrl_rows = [('1', 'a', 'a', 'a', 'a'), ('2', 'a\\newline b', 'a', 'a', 'a'), ('3', 'a\\newline b\\newline c', 'a',
             'a\\newline b', 'a'), ('5', 'a\\newline b\\newline c\\newline d\\newline e', 'a', 'a', 'a\\newline b')]
ctrl = ['\\message{[MEAS BEGIN-CONTROL]}', '{\\scriptsize\\begin{longtable}{' + ispec + '}'] + \
       [' & '.join([r[0], r[1], 'x', r[2], r[3], r[4]]) + ' \\\\' for r in ctrl_rows] + ['\\end{longtable}}',
                                                                                        '\\message{[MEAS END-CONTROL]}']
doc = pre + '\\newcount\\measrow\n\\begin{document}\n' + '\n'.join(ctrl) + '\n\\global\\measrow=0\n' + \
    '\\clearpage\\setcounter{section}{7}\\setcounter{table}{11}\n' + \
    '\\input{s8m}' + \
    '\n\\end{document}\n'
open(os.path.join(work, 'meas.tex'), 'w').write(doc)
open(os.path.join(work, 's8m.tex'), 'w').write(s8i)
r = subprocess.run(['/opt/homebrew/bin/tectonic', '--only-cached', '--keep-logs', '--keep-intermediates', 'meas.tex'], cwd=work,
                   capture_output=True, text=True)
# \\message output is wrapped at the log line width: join the lines (the break is a plain inserted newline)
log = open(os.path.join(work, 'meas.log'), encoding='utf-8', errors='replace').read().replace('\n', '')
# keep the last LaTeX pass only: the control block is typed once per pass
last = log.rsplit('MEAS BEGIN-CONTROL', 1)
assert len(last) == 2, 'no measurement found'
body = last[1]
ctrl_txt, table_txt = body.split('MEAS END-CONTROL', 1)
vals = lambda t: [tuple(int(x) for x in mm.groups()) for mm in re.finditer(r'\[MEAS (\d+) (\d+) (\d+)\]', t)]
c = vals(ctrl_txt)
c_rows = {}
for row, col, n in c:
    c_rows.setdefault(row, {})[col] = n
expect = {1: {1: 1, 2: 1, 3: 1, 4: 1}, 2: {1: 2, 2: 1, 3: 1, 4: 1}, 3: {1: 3, 2: 1, 3: 2, 4: 1},
          4: {1: 5, 2: 1, 3: 1, 4: 2}}
t = vals(table_txt)
rows = {}
for row, col, n in t:
    rows.setdefault(row, {})[col] = n
d_lines = [ln for ln in s8.split('\n') if re.match(r'^D\d+ & ', ln)]
res = {'tectonic_exit': r.returncode, 'colspec': spec, 'control_ok': c_rows == expect, 'control': c_rows,
       'n_measured_rows': len(rows), 'n_D_rows': len(d_lines), 'header_rows': {}, 'rows': []}
keys = sorted(rows)
# the two header rows (firsthead, head) come first, then the body rows in source order
for k in keys[:2]:
    res['header_rows'][k] = rows[k]
for k, ln in zip(keys[2:], d_lines):
    res['rows'].append({'no': ln.split(' & ')[0], 'lines': [rows[k][i] for i in sorted(rows[k])],
                        'max': max(rows[k].values())})
res['ok_structure'] = len(keys) == len(d_lines) + 2 and all(len(rows[k]) == npcol for k in keys)
res['row_max'] = max(x['max'] for x in res['rows'])
res['rows_over_3'] = [[x['no'], x['lines']] for x in res['rows'] if x['max'] > 3]
res['pages'] = re.findall(r'Output written on \S+ \((\d+) pages?', log)
res['overfull'] = re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide\)', log)
ap = os.path.join(work, 'meas.aux')     # absent when the PDF stage fails (e.g. a font missing from the cache)
aux = open(ap, encoding='utf-8').read() if os.path.exists(ap) else ''
res['tectonic_stderr_tail'] = r.stderr[-600:] if r.returncode else ''
lt = re.search(r'\\gdef \\LT@ii \{(.*?)\}\s*\n\\', aux, re.S)
ents = [float(x) for x in re.findall(r'\\LT@entry\s*\{\d+\}\{([0-9.]+)pt\}', lt.group(1))] if lt else []
res['S12_column_widths_pt'] = ents
res['S12_total_width_pt'] = round(sum(ents), 3)
mm = re.search(r'\[MEAS TEXTWIDTH ([0-9.]+)pt LINEWIDTH ([0-9.]+)pt\]', log)
res['textwidth_pt'] = float(mm.group(1)) if mm else None
res['fits'] = bool(ents) and res['textwidth_pt'] is not None and sum(ents) <= res['textwidth_pt'] + 0.01
res['font_line'] = FONT or 'as in s8.tex'
res['geometry_line'] = GEOM or ([ln for ln in s8.split('\n') if ln.startswith('\\newgeometry{')] or [None])[0]
res['landscape'] = LANDSCAPE
# page count, table width and boxes from an UNINSTRUMENTED build of the same fragment (the instrumentation drops the
# final strut of each p cell, which changes row depths; line breaks are unaffected)
pw = os.path.join(work, 'plain')
os.makedirs(pw)
open(os.path.join(pw, 's8.tex'), 'w').write(s8)
open(os.path.join(pw, 'p.tex'), 'w').write(pre + '\\begin{document}\\setcounter{section}{7}\\setcounter{table}{11}\n'
                                           '\\input{s8}\n\\end{document}\n')
fmt = ['--outfmt', 'xdv'] if os.environ.get('MEAS_XDV') == '1' else []
r2 = subprocess.run(['/opt/homebrew/bin/tectonic', '--only-cached', '--keep-logs', '--keep-intermediates'] + fmt +
                    ['p.tex'], cwd=pw, capture_output=True, text=True)
plog = open(os.path.join(pw, 'p.log'), encoding='utf-8', errors='replace').read()
paux = open(os.path.join(pw, 'p.aux'), encoding='utf-8').read() if os.path.exists(os.path.join(pw, 'p.aux')) else ''
lt = re.search(r'\\gdef \\LT@i \{(.*?)\}\s*\n\\', paux, re.S)
ents = [float(x) for x in re.findall(r'\\LT@entry\s*\{\d+\}\{([0-9.]+)pt\}', lt.group(1))] if lt else []
res['plain_build'] = {'exit': r2.returncode, 'outfmt': fmt[1] if fmt else 'pdf',
                      'pages': [int(x) for x in re.findall(r'Output written on \S+ \((\d+) pages?', plog)],
                      'overfull_pt': re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide\)', plog),
                      'S12_column_widths_pt': ents, 'S12_total_width_pt': round(sum(ents), 3),
                      'fits_textwidth': bool(ents) and res['textwidth_pt'] is not None and
                      sum(ents) <= res['textwidth_pt'] + 0.01,
                      'stderr_tail': r2.stderr[-400:] if r2.returncode else ''}
res['S8_pages'] = res['plain_build']['pages'][-1] if res['plain_build']['pages'] else None
# strict overfull test: inside a p cell LaTeX sets \hfuzz to 0.5pt, so a word up to 0.5 pt wider than its column is not
# reported; the same uninstrumented fragment again with \hfuzz=0pt in every p cell reports any excess at all
sw = os.path.join(work, 'strict')
os.makedirs(sw)
s8s = s8.replace('\\begin{longtable}{' + spec + '}',
                 '\\begin{longtable}{' + spec.replace('>{\\raggedright', '>{\\hfuzz=0pt\\raggedright') + '}')
assert s8s != s8
open(os.path.join(sw, 's8.tex'), 'w').write(s8s)
open(os.path.join(sw, 'p.tex'), 'w').write(pre + '\\begin{document}\\setcounter{section}{7}\\setcounter{table}{11}\n'
                                           '\\input{s8}\n\\end{document}\n')
r3 = subprocess.run(['/opt/homebrew/bin/tectonic', '--only-cached', '--keep-logs', '--keep-intermediates'] + fmt +
                    ['p.tex'], cwd=sw, capture_output=True, text=True)
slog = open(os.path.join(sw, 'p.log'), encoding='utf-8', errors='replace').read()
res['strict_build'] = {'exit': r3.returncode, 'hfuzz_in_p_cells': '0pt',
                       'overfull_pt': re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide\)', slog),
                       'overfull_in_paragraph_pt': re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide\) in paragraph',
                                                              slog),
                       'pages': [int(x) for x in re.findall(r'Output written on \S+ \((\d+) pages?', slog)]}
rows_csv = os.environ.get('MEAS_ROWS_CSV')
if rows_csv:
    import csv
    where = {ln.split(' & ')[0]: ln.split(' & ')[-1].rstrip(' \\') for ln in d_lines}
    with open(rows_csv, 'x', newline='', encoding='utf-8') as h:
        w = csv.writer(h, lineterminator='\n')
        w.writerow(['no', 'lines_comparison', 'lines_v_or_terms', 'lines_class', 'lines_where_in_the_paper',
                    'row_max_lines', 'where_in_the_paper'])
        for x in res['rows']:
            w.writerow([x['no']] + x['lines'] + [x['max'], where[x['no']]])
print(json.dumps(res, indent=None))
