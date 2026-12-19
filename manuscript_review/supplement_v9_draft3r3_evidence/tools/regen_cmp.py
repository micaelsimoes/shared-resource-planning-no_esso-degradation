"""W-v9k reproduction comparison (zero solves): from supplement_v9_draft3r2_evidence/tools/regen_cmp.py (W-v9j), with
draft 3 revision 2 (results part + draft, scratch) reproduced against the committed revision 2 added. W-v9j: from
supplement_v9_draft3_evidence/tools/regen_cmp.py (W-v9d), with
draft 3 (revision 1: results part + draft, scratch) reproduced against the committed draft 3 added. W-v9d: from supplement_v9_draft2r4_evidence/tools/regen_cmp.py (W-v9h), with
revision 4 of v9 draft 2 (results part + draft, scratch) reproduced against the committed revision 4 in place of the
revision-4 determinism rebuild. W-v9h: regenerated outputs (scratch) vs the committed ones, with the W-v9h
writers (committed c7e78f24); from supplement_v9_draft2r3_evidence/tools/regen_cmp.py (W-v9g), with revision 3 of v9
draft 2 (results part + draft, scratch) reproduced and the revision-4 scratch rebuild (determinism) added. W-v9g: from
supplement_v9_draft2_evidence/tools/regen_cmp.py (W-v9f), with revision 2 of v9 draft 2 (results part + draft, scratch)
and the revision-3 scratch rebuild (determinism) added. Earlier history: Copied from manuscript_review/supplement_v8_final_evidence/regen/regen_cmp.py (W-v8g): the v8 FINAL
(regenerated with --v8-final-at b5e6550, its results part included) is added; the results parts are not regenerated
here (run_regens.sh). Comparison rules unchanged: files byte for byte; for a differing JSON file the differing leaf
paths are listed; for a differing text log the line multiset is compared (same lines, different order) and the
differing lines are listed.

Usage: python regen_cmp.py SCRATCH_ROOT > regen_cmp.txt   (SCRATCH_ROOT holds v2..v7, draft1..draft4 and v8)
"""
import filecmp, hashlib, json, sys
from collections import Counter
from pathlib import Path

REPO = Path('/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation')
MR = REPO / 'manuscript_review'
SKIP = {'gen_launch.log', 'SHA256_INVENTORY.txt'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def leaves(o, path=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f'{path}/{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f'{path}/{i}')
    else:
        yield path, o


def json_diff(a, b):
    la, lb = dict(leaves(json.loads(Path(a).read_text()))), dict(leaves(json.loads(Path(b).read_text())))
    return sorted(k for k in set(la) | set(lb) if la.get(k, '<absent>') != lb.get(k, '<absent>'))


def describe(new, old):
    if filecmp.cmp(new, old, shallow=False):
        return 'identical'
    if new.suffix == '.json':
        d = json_diff(new, old)
        return f'DIFFERENT: {len(d)} JSON leaves differ {d}'
    if new.suffix in ('.log', '.txt', '.tex', '.csv'):
        ln, lo = new.read_text(errors='replace').splitlines(), old.read_text(errors='replace').splitlines()
        if Counter(ln) == Counter(lo):
            return 'same lines, different order'
        only_new = sorted((Counter(ln) - Counter(lo)).elements())
        only_old = sorted((Counter(lo) - Counter(ln)).elements())
        return f'DIFFERENT: lines only in regenerated {only_new}; only in committed {only_old}'
    return 'DIFFERENT (binary)'


def files(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob('*') if p.is_file() and p.name not in SKIP)


def tree(label, new, old, out):
    fn, fo = files(new), files(old)
    out.append(f'# {label}: {new} vs {old} -- file sets equal {fn == fo}'
               + ('' if fn == fo else f'; only regenerated {sorted(set(fn) - set(fo))}; only committed {sorted(set(fo) - set(fn))}'))
    n_id = 0
    for f in fn:
        if f in fo:
            r = describe(new / f, old / f)
            n_id += r == 'identical'
            out.append(f'{label} {f} {r}')
    out.append(f'# {label}: {n_id} of {len(set(fn) & set(fo))} common files identical')


def main(root):
    root = Path(root)
    out = ['# W-v9k reproduction comparison (format of W-v9a E4); scratch root ' + str(root),
           '# columns: version, regenerated zip sha256, committed zip path, committed zip sha256, cmp; then PDFs']
    dirs = [(f'v{n}', f'supplement_v{n}') for n in range(2, 9)] + [
        ('draft1', 'supplement_v8_draft_0094530'), ('draft2', 'supplement_v8_draft2_31667b4'),
        ('draft3', 'supplement_v8_draft3_31667b4'), ('draft4', 'supplement_v8_draft4_31667b4'),
        ('v9d1', 'supplement_v9_draft1_43f4a56')]   # W-v9e: v9 draft 1 added
    for name, d in dirs:
        (z,) = (root / name).glob('*.zip')
        (c,) = (MR / d).glob('*.zip')
        out.append(f'{name} {sha(z)} {c.relative_to(REPO)} {sha(c)} '
                   + ('identical' if filecmp.cmp(z, c, shallow=False) else 'DIFFERENT'))
    for name, d in dirs:
        p, c = root / name / 'supplement.pdf', MR / d / 'supplement.pdf'
        if p.exists() or c.exists():
            out.append(f'{name} PDF {sha(p) if p.exists() else None} {c.relative_to(REPO)} '
                       f'{sha(c) if c.exists() else None} '
                       + ('identical' if p.exists() and c.exists() and filecmp.cmp(p, c, shallow=False) else 'DIFFERENT'))
    for name, d in dirs:
        if (MR / d / 'supplement.tex').exists():
            tree(name, root / name, MR / d, out)
    # the W-v9b revision-1 scratch draft (proposal map and wording; zip 6b4aa150, PDF 080ef840) reproduced
    wb = Path('/private/tmp/claude-501/s/455958068561/scratchpad/w_v9b/build/draft2_e')
    tree('rev1_vs_W-v9b', root / 'draft2_rev1', wb, out)
    # W-v9h: revisions 2 and 3 (committed drafts and parts) reproduced in scratch; revision 4 rebuilt after the commits
    for label, new_, old_ in (('rev2_part', root / 'results_rev2', MR / 'supplement_v9_build/parts/results_v8'),
                              ('rev2', root / 'draft2_rev2', MR / 'supplement_v9_draft2_43f4a56'),
                              ('rev3_part', root / 'results_rev3', MR / 'supplement_v9_build/parts/results_v9d2r3'),
                              ('rev3', root / 'draft2_rev3', MR / 'supplement_v9_draft2r3_43f4a56'),
                              ('rev4_part', root / 'results_rev4', MR / 'supplement_v9_build/parts/results_v9d2r4'),
                              ('rev4', root / 'draft2_rev4', MR / 'supplement_v9_draft2r4_43f4a56'),
                              ('d3_part', root / 'results_d3', MR / 'supplement_v9_build/parts/results_v9d3'),
                              ('d3', root / 'draft3_rev1', MR / 'supplement_v9_draft3_43f4a56'),   # W-v9j
                              ('d3r2_part', root / 'results_d3r2', MR / 'supplement_v9_build/parts/results_v9d3r2'),
                              ('d3r2', root / 'draft3_rev2', MR / 'supplement_v9_draft3r2_43f4a56')):   # W-v9k
        for f in ('supplement.pdf',):
            if (old_ / f).exists():
                out.append(f'{label} PDF {sha(new_ / f)} {(old_ / f).relative_to(REPO)} {sha(old_ / f)} '
                           + ('identical' if filecmp.cmp(new_ / f, old_ / f, shallow=False) else 'DIFFERENT'))
        zs = sorted(new_.glob('*.zip'))
        if zs:
            (z,) = zs
            (c,) = old_.glob('*.zip')
            out.append(f'{label} {sha(z)} {c.relative_to(REPO)} {sha(c)} '
                       + ('identical' if filecmp.cmp(z, c, shallow=False) else 'DIFFERENT'))
        tree(label, new_, old_, out)
    print('\n'.join(out))


if __name__ == '__main__':
    main(sys.argv[1])
