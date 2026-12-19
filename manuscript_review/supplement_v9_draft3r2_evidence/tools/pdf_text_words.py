"""W-v9j: the PDF text of draft 3 vs draft 3 revision 2 (page text from tools/render.swift --text), read only.
(1) page counts and the pages whose text differs; (2) the word-level diff (difflib on the whitespace-split word
sequence of each differing page): every replaced / inserted / deleted word run with a few words of context; (3) the
word multiset difference over the whole document; (4) "available capacity" / "available energy" counts, the S3-C4
sentence (reader form) and the old parenthetical in the revision-2 text. Adapted from
supplement_v9_draft3_evidence/tools/pdf_text_words.py (W-v9d).
Usage: python -I pdf_text_words.py DRAFT3_TEXT DRAFT3R2_TEXT > pdf_text_words_draft3_vs_draft3r2.txt
"""
import collections, difflib, re, sys
a, b = (open(p, encoding='utf-8').read() for p in sys.argv[1:3])


def pages(t):
    return {int(m.group(1)): m.group(2) for m in re.finditer(r'=== page (\d+) ===\n(.*?)(?==== page|\Z)', t, re.S)}


pa, pb = pages(a), pages(b)
print('# pages: draft 3', len(pa), 'revision 2', len(pb))
diffp = [k for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)]
print('# pages whose text differs:', diffp)
for k in diffp:
    wa, wb = re.findall(r'\S+', pa.get(k, '')), re.findall(r'\S+', pb.get(k, ''))
    print(f'## page {k}: {len(wa)} words in draft 3, {len(wb)} in revision 2')
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if op == 'equal':
            continue
        ctx0, ctx1 = ' '.join(wa[max(0, i1 - 6):i1]), ' '.join(wa[i2:i2 + 4])
        print(f'  {op}: [-{" ".join(wa[i1:i2])}-] {{+{" ".join(wb[j1:j2])}+}}   context: ...{ctx0} | ... | {ctx1}...')
ca, cb = collections.Counter(re.findall(r'\S+', a)), collections.Counter(re.findall(r'\S+', b))
print('# whole document: words only in draft 3:', sorted((ca - cb).elements()))
print('# whole document: words only in revision 2:', sorted((cb - ca).elements()))
flat = re.sub(r'\s+', ' ', b)
for p in ('available capacity', 'available energy', '(Section 4.2 of the article)',
          'On the representative summer day of 2030 discussed in Section 4.2 of the article, the unit discharges at '
          'approximately 1 MW during both 07:00\u201308:00 and 20:00\u201321:00.'):
    print(f'# "{p}" in the revision-2 text (whitespace normalised):', flat.count(p))
print('# "available capacity" in the draft-3 text (whitespace normalised):', re.sub(r'\s+', ' ', a).count('available capacity'))
