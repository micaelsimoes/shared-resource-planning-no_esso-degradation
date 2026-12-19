"""W-v9k: the diffs of supplement v9 draft 3 revision 3 (supplement_v9_draft3r3_43f4a56) against revision 2
(supplement_v9_draft3r2_43f4a56), and of the results part results_v9d3r3 against results_v9d3r2. Zero solves, read only
except OUT_DIR. Adapted from supplement_v9_draft3r2_evidence/tools/make_diffs.py (W-v9j).
Writes OUT_DIR/: tex_v9_draft3r2_vs_v9_draft3r3.diff (unified, s1-s9.tex and supplement.tex),
archive_members_v9_draft3r2_vs_v9_draft3r3.txt (every zip entry: sha256 in each, equal or not; the zip files),
readme_v9_draft3r2_vs_v9_draft3r3.diff (unified diff of the archive README.md),
aux_v9_draft3r2_vs_v9_draft3r3.txt (every label: number and page in each; raw .aux byte equality),
draft_files_v9_draft3r2_vs_v9_draft3r3.txt (every file of the two draft directories, by sha256),
part_v9d3r2_vs_v9d3r3.txt (every file of the two results parts, by sha256).
Usage: python -I make_diffs.py REPO OUT_DIR
"""
import difflib, hashlib, os, re, sys, zipfile
REPO, OUT = sys.argv[1:3]
MR = os.path.join(REPO, 'manuscript_review')
D2 = os.path.join(MR, 'supplement_v9_draft3r2_43f4a56')
R3 = os.path.join(MR, 'supplement_v9_draft3r3_43f4a56')
P2 = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d3r2')
P3 = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d3r3')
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


with open(os.path.join(OUT, 'tex_v9_draft3r2_vs_v9_draft3r3.diff'), 'w', encoding='utf-8') as h:
    for f in TEX:
        a, b = rd(os.path.join(D2, f)).decode('utf-8'), rd(os.path.join(R3, f)).decode('utf-8')
        h.write(f'# {f}: {"identical" if a == b else "DIFFERENT"}\n')
        h.writelines(x + '\n' for x in difflib.unified_diff(a.splitlines(), b.splitlines(), f'draft3r2/{f}',
                                                            f'draft3r3/{f}', lineterm='', n=0))
(z2, z2s, m2), (z3, z3s, m3) = zmem(D2), zmem(R3)
with open(os.path.join(OUT, 'archive_members_v9_draft3r2_vs_v9_draft3r3.txt'), 'w', encoding='utf-8') as h:
    h.write(f'# zip revision 2 {z2} {z2s}\n# zip revision 3 {z3} {z3s}\n# zip bytes equal: {z2s == z3s}\n')
    h.write(f'# entries: revision 2 {len(m2)}, revision 3 {len(m3)}, same names {sorted(m2) == sorted(m3)}\n')
    for n in sorted(set(m2) | set(m3)):
        a, b = m2.get(n), m3.get(n)
        h.write(f'{n} {sha(a) if a is not None else None} {sha(b) if b is not None else None} '
                f'{"identical" if a == b else "DIFFERENT"}\n')
    h.write(f'# differing entries: {[n for n in sorted(set(m2) | set(m3)) if m2.get(n) != m3.get(n)]}\n')
with open(os.path.join(OUT, 'readme_v9_draft3r2_vs_v9_draft3r3.diff'), 'w', encoding='utf-8') as h:
    h.writelines(x + '\n' for x in difflib.unified_diff(m2['README.md'].decode('utf-8').splitlines(),
                                                        m3['README.md'].decode('utf-8').splitlines(),
                                                        'draft3r2/README.md', 'draft3r3/README.md', lineterm=''))
a2, a3 = aux(D2), aux(R3)
with open(os.path.join(OUT, 'aux_v9_draft3r2_vs_v9_draft3r3.txt'), 'w', encoding='utf-8') as h:
    h.write(f'# labels: revision 2 {len(a2)}, revision 3 {len(a3)}; raw .aux byte-identical '
            f'{rd(os.path.join(D2, "logs", "supplement.aux")) == rd(os.path.join(R3, "logs", "supplement.aux"))}\n')
    h.write('# label, revision 2 (number, page), revision 3 (number, page), equal\n')
    for k in sorted(set(a2) | set(a3), key=lambda x: (int((a2.get(x) or a3.get(x))[1]), x)):
        h.write(f'{k} {a2.get(k)} {a3.get(k)} {a2.get(k) == a3.get(k)}\n')
    h.write(f'# labels differing: {[k for k in set(a2) | set(a3) if a2.get(k) != a3.get(k)]}\n')
t2, t3 = tree(D2), tree(R3)
with open(os.path.join(OUT, 'draft_files_v9_draft3r2_vs_v9_draft3r3.txt'), 'w', encoding='utf-8') as h:
    for f in sorted(set(t2) | set(t3)):
        h.write(f'{f} {t2.get(f)} {t3.get(f)} {"identical" if t2.get(f) == t3.get(f) else "DIFFERENT"}\n')
    h.write(f'# identical {sum(t2.get(f) == t3.get(f) for f in set(t2) | set(t3))} of {len(set(t2) | set(t3))} paths '
            '(the zip and record names differ by their tag; compare the zip members above)\n')
q2, q3 = tree(P2), tree(P3)
with open(os.path.join(OUT, 'part_v9d3r2_vs_v9d3r3.txt'), 'w', encoding='utf-8') as h:
    for f in sorted(set(q2) | set(q3)):
        h.write(f'{f} {q2.get(f)} {q3.get(f)} {"identical" if q2.get(f) == q3.get(f) else "DIFFERENT"}\n')
print('wrote', sorted(os.listdir(OUT)))
