"""W-v9j: the diffs of supplement v9 draft 3 revision 2 (supplement_v9_draft3r2_43f4a56) against draft 3
(supplement_v9_draft3_43f4a56), and of the results part results_v9d3r2 against results_v9d3. Zero solves, read only
except OUT_DIR. Adapted from supplement_v9_draft3_evidence/tools/make_diffs.py (W-v9d).
Writes OUT_DIR/: tex_v9_draft3_vs_v9_draft3r2.diff (unified, s1-s9.tex and supplement.tex),
archive_members_v9_draft3_vs_v9_draft3r2.txt (every zip entry: sha256 in each, equal or not; the zip files),
aux_v9_draft3_vs_v9_draft3r2.txt (every label: number and page in each; raw .aux byte equality),
draft_files_v9_draft3_vs_v9_draft3r2.txt (every file of the two draft directories, by sha256),
part_v9d3_vs_v9d3r2.txt (every file of the two results parts, by sha256; the s9.tex unified diff).
Usage: python -I make_diffs.py REPO OUT_DIR
"""
import difflib, hashlib, os, re, sys, zipfile
REPO, OUT = sys.argv[1:3]
MR = os.path.join(REPO, 'manuscript_review')
D3 = os.path.join(MR, 'supplement_v9_draft3_43f4a56')
R2 = os.path.join(MR, 'supplement_v9_draft3r2_43f4a56')
P3 = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d3')
P2 = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d3r2')
TEX = ['s1.tex', 's2.tex', 's3.tex', 's4.tex', 's5.tex', 's6.tex', 's7.tex', 's8.tex', 's9.tex', 'supplement.tex']
os.makedirs(OUT, exist_ok=False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rd(p):
    with open(p, 'rb') as h:
        return h.read()


def zmem(d):
    (z,) = [f for f in os.listdir(d) if f.endswith('.zip')]
    with zipfile.ZipFile(os.path.join(d, z)) as zf:
        return z, sha(rd(os.path.join(d, z))), {n: zf.read(n) for n in zf.namelist()}


def tree(d):
    return {os.path.relpath(os.path.join(r, f), d): sha(rd(os.path.join(r, f))) for r, _s, fs in os.walk(d) for f in fs}


def aux(d):
    t = rd(os.path.join(d, 'logs', 'supplement.aux')).decode('utf-8')
    return {m.group(1): (m.group(2), m.group(3)) for m in
            re.finditer(r'^\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{([^}]*)\}', t, re.M)}


with open(os.path.join(OUT, 'tex_v9_draft3_vs_v9_draft3r2.diff'), 'w', encoding='utf-8') as h:
    for f in TEX:
        a, b = rd(os.path.join(D3, f)).decode('utf-8'), rd(os.path.join(R2, f)).decode('utf-8')
        h.write(f'# {f}: {"identical" if a == b else "DIFFERENT"}\n')
        h.writelines(x + '\n' for x in difflib.unified_diff(a.splitlines(), b.splitlines(), f'draft3/{f}',
                                                            f'draft3r2/{f}', lineterm='', n=0))
(z3, z3s, m3), (z2, z2s, m2) = zmem(D3), zmem(R2)
with open(os.path.join(OUT, 'archive_members_v9_draft3_vs_v9_draft3r2.txt'), 'w', encoding='utf-8') as h:
    h.write(f'# zip draft 3 {z3} {z3s}\n# zip revision 2 {z2} {z2s}\n# zip bytes equal: {z3s == z2s}\n')
    h.write(f'# entries: draft 3 {len(m3)}, revision 2 {len(m2)}, same names {sorted(m3) == sorted(m2)}\n')
    for n in sorted(set(m3) | set(m2)):
        a, b = m3.get(n), m2.get(n)
        h.write(f'{n} {sha(a) if a is not None else None} {sha(b) if b is not None else None} '
                f'{"identical" if a == b else "DIFFERENT"}\n')
    h.write(f'# differing entries: {[n for n in sorted(set(m3) | set(m2)) if m3.get(n) != m2.get(n)]}\n')
a3, a2 = aux(D3), aux(R2)
with open(os.path.join(OUT, 'aux_v9_draft3_vs_v9_draft3r2.txt'), 'w', encoding='utf-8') as h:
    h.write(f'# labels: draft 3 {len(a3)}, revision 2 {len(a2)}; raw .aux byte-identical '
            f'{rd(os.path.join(D3, "logs", "supplement.aux")) == rd(os.path.join(R2, "logs", "supplement.aux"))}\n')
    h.write('# label, draft 3 (number, page), revision 2 (number, page), equal\n')
    for k in sorted(set(a3) | set(a2), key=lambda x: (int((a3.get(x) or a2.get(x))[1]), x)):
        h.write(f'{k} {a3.get(k)} {a2.get(k)} {a3.get(k) == a2.get(k)}\n')
    h.write(f'# labels differing: {[k for k in set(a3) | set(a2) if a3.get(k) != a2.get(k)]}\n')
t3, t2 = tree(D3), tree(R2)
with open(os.path.join(OUT, 'draft_files_v9_draft3_vs_v9_draft3r2.txt'), 'w', encoding='utf-8') as h:
    for f in sorted(set(t3) | set(t2)):
        h.write(f'{f} {t3.get(f)} {t2.get(f)} {"identical" if t3.get(f) == t2.get(f) else "DIFFERENT"}\n')
    h.write(f'# identical {sum(t3.get(f) == t2.get(f) for f in set(t3) | set(t2))} of {len(set(t3) | set(t2))} paths '
            '(the zip and record names differ by their tag; compare the zip bytes above)\n')
q3, q2 = tree(P3), tree(P2)
with open(os.path.join(OUT, 'part_v9d3_vs_v9d3r2.txt'), 'w', encoding='utf-8') as h:
    for f in sorted(set(q3) | set(q2)):
        h.write(f'{f} {q3.get(f)} {q2.get(f)} {"identical" if q3.get(f) == q2.get(f) else "DIFFERENT"}\n')
    h.writelines(x + '\n' for x in difflib.unified_diff(rd(os.path.join(P3, 's9.tex')).decode('utf-8').splitlines(),
                                                        rd(os.path.join(P2, 's9.tex')).decode('utf-8').splitlines(),
                                                        'results_v9d3/s9.tex', 'results_v9d3r2/s9.tex', lineterm='',
                                                        n=0))
print('wrote', sorted(os.listdir(OUT)))
