"""Derive section/subsection/table/figure numbering of main.tex (elsarticle) from source, read only.

Usage: python -I ms_numbering.py main.tex highlights.tex out.csv
Rules (elsarticle.cls, docstripped from the bundled elsarticle.dtx at 43f4a56): \\appendix resets
section/subsection, numbers sections A, B, C and tables \\Alph{section}.\\arabic{table} WITHOUT resetting
the table counter (main.tex resets it explicitly with \\setcounter{table}{0} at Apps B and C).
Starred sections are unnumbered.  Each longtable steps the table counter; main.tex compensates
with \\addtocounter{table}{-1} after each of the three Nomenclature longtables.
Lines starting with % are ignored.  Output: one row per structural element with start/end line.
"""
import re, sys, csv
src, hl, out = sys.argv[1:4]
L = open(src, encoding='utf-8').read().split('\n')
rows = []
sec = sub = tab = fig = 0
app = False
cur = None
begin_doc = next(i for i, l in enumerate(L) if l.startswith('\\begin{document}'))
def secnum():
    return (chr(64 + sec) if app else str(sec))
open_env = None
for i, l in enumerate(L, start=1):
    if i <= begin_doc: continue
    s = l.lstrip()
    if s.startswith('%'): continue
    if s.startswith('\\begin{abstract}'): rows.append(['abstract', 'Abstract', i, None, ''])
    if s.startswith('\\end{abstract}'): rows[-1][3] = i
    if s.startswith('\\begin{highlights}'): rows.append(['highlights', 'Highlights (main.tex)', i, None, ''])
    if s.startswith('\\end{highlights}'): rows[-1][3] = i
    if s.startswith('\\appendix'): app = True; sec = 0; sub = 0
    m = re.match(r'\\section(\*?)\{(.*)', s)
    if m:
        if m.group(1): rows.append(['section*', 'unnumbered', i, None, m.group(2)[:80]]); continue
        sec += 1; sub = 0
        rows.append(['section', ('App.~' if app else '') + secnum(), i, None, m.group(2)[:80]]); continue
    m = re.match(r'\\subsection(\*?)\{(.*)', s)
    if m:
        if m.group(1): continue
        sub += 1
        rows.append(['subsection', f'{secnum()}.{sub}', i, None, m.group(2)[:80]]); continue
    m = re.match(r'\\setcounter\{table\}\{(\d+)\}', s)
    if m: tab = int(m.group(1))
    m = re.match(r'\\setcounter\{figure\}\{(\d+)\}', s)
    if m: fig = int(m.group(1))
    m = re.match(r'\\addtocounter\{table\}\{(-?\d+)\}', s)
    if m: tab += int(m.group(1))
    if s.startswith('\\begin{longtable}'): tab += 1
    m = re.match(r'\\begin\{(table|figure)\*?\}', s)
    if m:
        if m.group(1) == 'table':
            tab += 1; n = f'{secnum()}.{tab}' if app else str(tab)
            rows.append(['table', 'Table~' + n, i, None, '']); open_env = 'table'
        else:
            fig += 1; n = f'{secnum()}.{fig}' if app else str(fig)
            rows.append(['figure', 'Figure~' + n, i, None, '']); open_env = 'figure'
    m = re.match(r'\\end\{(table|figure)\*?\}', s)
    if m and open_env == m.group(1):
        rows[-1][3] = i; open_env = None
    m = re.search(r'\\label\{(tab:[^}]*|fig:[^}]*)\}', s)
    if m and rows and rows[-1][0] in ('table', 'figure') and rows[-1][3] is None: rows[-1][4] = m.group(1)
    if s.startswith('\\end{document}'): break
# section end lines
heads = [r for r in rows if r[0] in ('section', 'subsection', 'section*')]
for k, r in enumerate(heads):
    nxt = [h[2] for h in heads[k+1:] if (h[0] != 'subsection' or r[0] == 'subsection')]
    r[3] = (nxt[0] - 1) if nxt else len(L)
H = open(hl, encoding='utf-8').read().split('\n')
hi = [i for i, l in enumerate(H, 1) if l.strip().startswith('\\item')]
rows.append(['highlights_file', 'Highlights (highlights.tex)', hi[0], hi[-1], 'separate file'])
with open(out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['kind', 'number', 'start_line', 'end_line', 'label_or_title'])
    for r in rows: w.writerow(r)
for r in rows: print(*r, sep=' | ')
