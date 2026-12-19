"""Zero-solve structural comparison of the manuscript main.tex at b5e6550 (v8 final) and 43f4a56.

Usage: python -I ms_structure_b5e6550_vs_43f4a56.py main_b5e6550.tex main_43f4a56.tex
(the two files are `git show <rev>:main.tex` from the Overleaf clone, read only).
Prints, per revision, the \\section / \\subsection sequence with the table and figure
environments in source order. Unnumbered \\section* entries (Highlights etc.) are counted
by the regex as sections without a title, so the printed indices are offset by one
before the Introduction; locators in Table S12 refer to the article's numbering.
"""
import re, sys
for path in sys.argv[1:]:
    t = open(path).read()
    t = t[t.index('\\begin{document}'):]
    s = ss = tab = fig = 0
    print('==', path)
    for m in re.finditer(r'^(?!\s*%).*?\\(section|subsection|begin\{table\*?\}|begin\{figure\*?\})(\{[^\n]*)?', t, re.M):
        k = m.group(1); g = (m.group(2) or '')[:70]
        if k == 'section': s += 1; ss = 0; print(f'{s} {g}')
        elif k == 'subsection': ss += 1; print(f'{s}.{ss} {g}')
        elif k.startswith('begin{table'): tab += 1; print(f'  Table {tab}')
        else: fig += 1; print(f'  Fig {fig}')
