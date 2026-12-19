"""W-v9d: the diffs of supplement v9 draft 3 (supplement_v9_draft3_43f4a56) against draft 2 revision 4
(supplement_v9_draft2r4_43f4a56) and against the proposal JES_S9 (s9.tex, opening paragraph, the two hourly CSVs).
Zero solves, read only except OUT_DIR. Adapted from supplement_v9_draft2r4_evidence/tools/make_diffs.py (W-v9h).
Writes OUT_DIR/: tex_v9_draft2r4_vs_v9_draft3.diff (unified, s1-s9.tex and supplement.tex),
s9_proposal_vs_v9_draft3.diff, README_v9_draft2r4_vs_v9_draft3.diff, SHA256SUMS_v9_draft2r4_vs_v9_draft3.diff,
csv_members_v9_draft2r4_vs_v9_draft3.txt, aux_v9_draft2r4_vs_v9_draft3.txt (every label: number and page in each),
tn_csv_vs_check_s9.txt (the archive's TN CSV against the proposal copy and check_s9.py's relative and --absolute
outputs, CRLF normalised).
Usage: python -I make_diffs.py REPO OUT_DIR PROPOSAL_DIR CHECK_REL_DIR CHECK_ABS_DIR
"""
import difflib, hashlib, os, re, sys, zipfile
REPO, OUT, PROP, CREL, CABS = sys.argv[1:6]
MR = os.path.join(REPO, 'manuscript_review')
D3 = os.path.join(MR, 'supplement_v9_draft3_43f4a56')
R4 = os.path.join(MR, 'supplement_v9_draft2r4_43f4a56')
TEX = ['s1.tex', 's2.tex', 's3.tex', 's4.tex', 's5.tex', 's6.tex', 's7.tex', 's8.tex', 's9.tex', 'supplement.tex']
TN = 'S9_tn_generation_2030_summer.csv'
os.makedirs(OUT, exist_ok=False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def zmem(d):
    (z,) = [f for f in os.listdir(d) if f.endswith('.zip')]
    with zipfile.ZipFile(os.path.join(d, z)) as zf:
        return z, {n: zf.read(n) for n in zf.namelist()}


def udiff(a, b, la, lb):
    return [x + '\n' for x in difflib.unified_diff(a.splitlines(), b.splitlines(), la, lb, lineterm='')]


z4, m4 = zmem(R4)
z3, m3 = zmem(D3)
with open(os.path.join(OUT, 'tex_v9_draft2r4_vs_v9_draft3.diff'), 'w', encoding='utf-8') as h:
    for f in TEX:
        h.writelines(udiff(open(os.path.join(R4, f), encoding='utf-8').read(),
                           open(os.path.join(D3, f), encoding='utf-8').read(), f'v9_draft2r4/{f}', f'v9_draft3/{f}'))
with open(os.path.join(OUT, 's9_proposal_vs_v9_draft3.diff'), 'w', encoding='utf-8') as h:
    h.writelines(udiff(open(os.path.join(PROP, 's9.tex'), encoding='utf-8').read(),
                       open(os.path.join(D3, 's9.tex'), encoding='utf-8').read(), 'proposal/s9.tex', 'v9_draft3/s9.tex'))
for f in ('README.md', 'SHA256SUMS.txt'):
    with open(os.path.join(OUT, f'{f.split(".")[0]}_v9_draft2r4_vs_v9_draft3.diff'), 'w', encoding='utf-8') as h:
        h.writelines(udiff(m4[f].decode('utf-8'), m3[f].decode('utf-8'), f'v9_draft2r4/{z4}/{f}', f'v9_draft3/{z3}/{f}'))
with open(os.path.join(OUT, 'csv_members_v9_draft2r4_vs_v9_draft3.txt'), 'w', encoding='utf-8') as h:
    for n in sorted(set(m4) | set(m3)):
        s = 'added' if n not in m4 else 'removed' if n not in m3 else 'identical' if m4[n] == m3[n] else 'changed'
        h.write(f'{n}\t{s}\t{sha(m3[n]) if n in m3 else ""}\n')


def aux(d):
    t = open(os.path.join(d, 'logs', 'supplement.aux'), encoding='utf-8').read()
    return {m.group(1): (m.group(2), m.group(3)) for m in
            re.finditer(r'^\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{([^}]*)\}', t, re.M)}


a4, a3 = aux(R4), aux(D3)
with open(os.path.join(OUT, 'aux_v9_draft2r4_vs_v9_draft3.txt'), 'w', encoding='utf-8') as h:
    h.write('label\tnumber_rev4\tpage_rev4\tnumber_draft3\tpage_draft3\tnumber_changed\tpage_changed\n')
    for k in sorted(set(a4) | set(a3), key=lambda x: (int((a4.get(x) or a3[x])[1]), x)):
        n4, p4 = a4.get(k, ('', ''))
        n3, p3 = a3.get(k, ('', ''))
        h.write(f'{k}\t{n4}\t{p4}\t{n3}\t{p3}\t{n4 != n3}\t{p4 != p3}\n')
tn = m3[TN]
CRLF, LF = b'\r\n', b'\n'
rows = []
for lab, p in (('proposal copy (relative form)', os.path.join(PROP, TN)), ('check_s9.py relative', os.path.join(CREL, TN)),
               ('check_s9.py --absolute', os.path.join(CABS, TN))):
    b = open(p, 'rb').read()
    n_crlf, eq = b.count(CRLF), b.replace(CRLF, LF) == tn
    rows.append(f'{lab}\t{p}\tsha256 {sha(b)}\tCRLF {n_crlf}\tequal to the archive after CRLF->LF: {eq}')
with open(os.path.join(OUT, 'tn_csv_vs_check_s9.txt'), 'w', encoding='utf-8') as h:
    n_lf = tn.count(LF)
    h.write(f'archive {TN} sha256 {sha(tn)} (LF, {n_lf} lines)\n' + '\n'.join(rows) + '\n')
print('wrote', sorted(os.listdir(OUT)))
