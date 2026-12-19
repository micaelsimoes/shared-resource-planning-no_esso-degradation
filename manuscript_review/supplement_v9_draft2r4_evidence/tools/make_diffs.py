"""W-v9h: the diffs of supplement v9 draft 2 revision 4 (supplement_v9_draft2r4_43f4a56) against revision 3
(supplement_v9_draft2r3_43f4a56) and supplement v8. Zero solves, read only except OUT_DIR. Adapted from
supplement_v9_draft2r3_evidence/tools/make_diffs.py (W-v9g; itself from W-v9f): S8 columns compared by name (revision
4 removes the column v7_no, listed as removed against revision 3).
Writes OUT_DIR/: tex_<a>_vs_v9_draft2r4.diff (unified, s1-s9.tex and supplement.tex), README_<a>_vs_v9_draft2r4.diff,
SHA256SUMS_<a>_vs_v9_draft2r4.diff, S8_csv_cells_<a>_vs_v9_draft2r4.tsv (every differing cell of the common columns:
no, field, old, new; then the added / removed columns) and csv_members_<a>_vs_v9_draft2r4.txt.
Usage: python -I make_diffs.py REPO OUT_DIR
"""
import csv, difflib, io, os, sys, zipfile
REPO, OUT = sys.argv[1], sys.argv[2]
MR = os.path.join(REPO, 'manuscript_review')
D3 = os.path.join(MR, 'supplement_v9_draft2r4_43f4a56')
SRC = {'v9_draft2r3': os.path.join(MR, 'supplement_v9_draft2r3_43f4a56'), 'v8': os.path.join(MR, 'supplement_v8')}
TEX = ['s1.tex', 's2.tex', 's3.tex', 's4.tex', 's5.tex', 's6.tex', 's7.tex', 's8.tex', 's9.tex', 'supplement.tex']
os.makedirs(OUT, exist_ok=False)


def zmem(d):
    (z,) = [f for f in os.listdir(d) if f.endswith('.zip')]
    with zipfile.ZipFile(os.path.join(d, z)) as zf:
        return z, {n: zf.read(n) for n in zf.namelist()}


z3, m3 = zmem(D3)
for lab, d in SRC.items():
    z1, m1 = zmem(d)
    with open(os.path.join(OUT, f'tex_{lab}_vs_v9_draft2r4.diff'), 'w', encoding='utf-8') as h:
        for f in TEX:
            a = open(os.path.join(d, f), encoding='utf-8').read().splitlines()
            b = open(os.path.join(D3, f), encoding='utf-8').read().splitlines()
            h.writelines(x + '\n' for x in difflib.unified_diff(a, b, f'{lab}/{f}', f'v9_draft2r4/{f}', lineterm=''))
    for f in ('README.md', 'SHA256SUMS.txt'):
        a, b = m1[f].decode('utf-8').splitlines(), m3[f].decode('utf-8').splitlines()
        with open(os.path.join(OUT, f'{f.split(".")[0]}_{lab}_vs_v9_draft2r4.diff'), 'w', encoding='utf-8') as h:
            h.writelines(x + '\n' for x in difflib.unified_diff(a, b, f'{lab}/{z1}/{f}', f'v9_draft2r4/{z3}/{f}',
                                                                  lineterm=''))
    r1 = list(csv.DictReader(io.StringIO(m1['S8_pairwise_comparisons.csv'].decode('utf-8'))))
    r3 = list(csv.DictReader(io.StringIO(m3['S8_pairwise_comparisons.csv'].decode('utf-8'))))
    assert [r['no'] for r in r1] == [r['no'] for r in r3]
    with open(os.path.join(OUT, f'S8_csv_cells_{lab}_vs_v9_draft2r4.tsv'), 'w', encoding='utf-8', newline='') as h:
        w = csv.writer(h, delimiter='\t', lineterminator='\n')
        w.writerow(['no', 'field', lab, 'v9_draft2r4'])
        for a, b in zip(r1, r3):
            for c in a:
                if c in b and a[c] != b[c]:
                    w.writerow([a['no'], c, a[c], b[c]])
        w.writerow(['# columns added', ' '.join(c for c in r3[0] if c not in r1[0]), '', ''])
        w.writerow(['# columns removed', ' '.join(c for c in r1[0] if c not in r3[0]), '', ''])
    with open(os.path.join(OUT, f'csv_members_{lab}_vs_v9_draft2r4.txt'), 'w', encoding='utf-8') as h:
        for n in sorted(set(m1) | set(m3)):
            if not n.endswith('.csv'):
                continue
            s = 'added' if n not in m1 else 'removed' if n not in m3 else 'identical' if m1[n] == m3[n] else 'changed'
            h.write(f'{n}\t{s}\n')
print('wrote', sorted(os.listdir(OUT)))
