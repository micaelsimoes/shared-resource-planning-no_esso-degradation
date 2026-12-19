"""W-v9h: the PDF text of revision 3 vs revision 4 (page text from previews/render.swift --text), read only.
The line diff (pdf_text_rev3_vs_rev4.diff) also shows rows of Table S12 that move between pages and lines that rewrap,
because PDFKit's text order follows the layout. This script states the content difference independently of layout:
(1) the word multiset difference over the whole document (words = whitespace-separated tokens); (2) the first page of
every D-row of Table S12 (and of each label-bearing caption) in each revision; (3) the page count.
Usage: python -I pdf_text_words.py REV3_TEXT REV4_TEXT > pdf_text_words_rev3_vs_rev4.txt
"""
import collections, re, sys
a, b = (open(p, encoding='utf-8').read() for p in sys.argv[1:3])


def words(t):
    return collections.Counter(re.findall(r'\S+', t))


def first_page(t):
    out = {}
    for m in re.finditer(r'=== page (\d+) ===\n(.*?)(?==== page|\Z)', t, re.S):
        for d in re.findall(r'(?<![\w(])D(\d{1,3})(?= )', m.group(2)):
            out.setdefault('D' + d, int(m.group(1)))
    return out


wa, wb = words(a), words(b)
print('# words only in revision 3:', sorted((wa - wb).elements()))
print('# words only in revision 4:', sorted((wb - wa).elements()))
pa, pb = first_page(a), first_page(b)
print('# pages: revision 3', len(re.findall(r'=== page \d+ ===', a)), 'revision 4', len(re.findall(r'=== page \d+ ===', b)))
moved = {k: (pa.get(k), pb.get(k)) for k in sorted(set(pa) | set(pb), key=lambda k: int(k[1:])) if pa.get(k) != pb.get(k)}
print('# Table S12 rows whose first page changed (revision 3 -> revision 4):', moved)
for k in ('D57', 'D58', 'D59', 'D60', 'D61'):
    print(f'# {k}: page {pa.get(k)} -> {pb.get(k)}')
