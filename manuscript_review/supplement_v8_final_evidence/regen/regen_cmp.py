"""W-v8g reproduction comparison (zero solves): regenerated outputs (scratch) vs the committed ones, with the W-v8g
writers. Copied from manuscript_review/supplement_v8_draft4_evidence/regen_cmp.py (W-v8f): draft 4 is now a
reproduction; the results parts results_v2..v7 are regenerated (supp6_results.py changed in W-v8g); the inputs parts
are not (supp6_inputs.py unchanged); the zips of drafts 1-4 compared byte for byte. Comparison rules unchanged.

Usage: python regen_cmp.py SCRATCH_ROOT > regen_cmp.txt
SCRATCH_ROOT holds v2..v7, draft1..draft4 and parts/results_v2..v7 (run_regens.sh).
Files are compared byte for byte; for a differing JSON file the differing leaf paths are listed;
for a differing text log the line multiset is compared (same lines, different order) and the
differing lines are listed.
"""
import filecmp, hashlib, json, sys
from collections import Counter
from pathlib import Path

REPO = Path('/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation')
MR = REPO / 'manuscript_review'
PARTS = MR / 'supplement_v6_build' / 'parts'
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
    out = ['# W-v8g reproduction comparison; scratch root ' + str(root),
           '# columns: version, regenerated zip sha256, committed zip path, committed zip sha256, cmp']
    for n in range(2, 8):
        (z,) = (root / f'v{n}').glob('*.zip')
        (c,) = (MR / f'supplement_v{n}').glob('*.zip')
        out.append(f'v{n} {sha(z)} {c.relative_to(REPO)} {sha(c)} '
                   + ('identical' if filecmp.cmp(z, c, shallow=False) else 'DIFFERENT'))
    drafts = (('draft1', 'supplement_v8_draft_0094530'), ('draft2', 'supplement_v8_draft2_31667b4'),
              ('draft3', 'supplement_v8_draft3_31667b4'), ('draft4', 'supplement_v8_draft4_31667b4'))
    for name, d in drafts:
        (z,) = (root / name).glob('*.zip')
        (c,) = (MR / d).glob('*.zip')
        out.append(f'{name} {sha(z)} {c.relative_to(REPO)} {sha(c)} '
                   + ('identical' if filecmp.cmp(z, c, shallow=False) else 'DIFFERENT'))
    for n in (6, 7):
        tree(f'v{n}', root / f'v{n}', MR / f'supplement_v{n}', out)
    for name, d in drafts:
        tree(name, root / name, MR / d, out)
    for name in ('results_v2', 'results_v3', 'results_v4', 'results_v5', 'results_v6', 'results_v7'):
        tree(f'parts/{name}', root / 'parts' / name, PARTS / name, out)
    print('\n'.join(out))


if __name__ == '__main__':
    main(sys.argv[1])
