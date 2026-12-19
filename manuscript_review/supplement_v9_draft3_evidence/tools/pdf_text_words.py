"""W-v9d: the PDF text of draft 2 revision 4 vs draft 3 (page text from tools/render.swift --text), read only.
(1) the word multiset difference over pages 1-28 (Sections S1-S8 and the front matter; S9 starts on page 29 in both);
(2) the word multiset difference over the whole document; (3) page counts; (4) former Section 4.2 titles and version
mentions in the draft-3 text.
Usage: python -I pdf_text_words.py REV4_TEXT DRAFT3_TEXT > pdf_text_words_rev4_vs_draft3.txt
"""
import collections, re, sys
a, b = (open(p, encoding='utf-8').read() for p in sys.argv[1:3])


def pages(t):
    return {int(m.group(1)): m.group(2) for m in re.finditer(r'=== page (\d+) ===\n(.*?)(?==== page|\Z)', t, re.S)}


def words(t):
    return collections.Counter(re.findall(r'\S+', t))


pa, pb = pages(a), pages(b)
wa, wb = words(''.join(pa[k] for k in range(1, 29))), words(''.join(pb[k] for k in range(1, 29)))
print('# pages 1-28: words only in revision 4:', sorted((wa - wb).elements()))
print('# pages 1-28: words only in draft 3:', sorted((wb - wa).elements()))
wa, wb = words(a), words(b)
print('# whole document: words only in revision 4 (count):', sum((wa - wb).values()))
print('# whole document: words only in draft 3 (count):', sum((wb - wa).values()))
print('# pages: revision 4', len(pa), 'draft 3', len(pb))
for p in ('Shared ESS Investment Plan', 'Flexibility Prices and Selected Plan', 'Selected plan: operation'):
    print(f'# "{p}" in the draft-3 text:', b.count(p))
print('# version mentions in the draft-3 text:', re.findall(r'Supplement v\d|\bv[78]\b|version 8|version 7|v7_no|previous version|this version', b))
