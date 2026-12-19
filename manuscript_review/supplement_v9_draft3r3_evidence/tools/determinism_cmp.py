"""W-v9k determinism comparison (zero solves): revision-3 rebuilds in scratch vs the canonical part and draft.

Usage: python -I determinism_cmp.py SCRATCH_DET_ROOT HEAD > determinism_v9_draft3r3.txt
SCRATCH_DET_ROOT holds results_v9d3r3_a (supp6 into scratch), draft3r3_a (gen, committed part) and draft3r3_b
(gen, scratch part results_v9d3r3_a). Files compared byte for byte (sha256)."""
import hashlib, sys, datetime
from pathlib import Path

REPO = Path('/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation')
PART = REPO / 'manuscript_review/supplement_v9_build/parts/results_v9d3r3'
DRAFT = REPO / 'manuscript_review/supplement_v9_draft3r3_43f4a56'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def files(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob('*') if p.is_file())


def main(root, head):
    root = Path(root)
    out = [f'determinism, W-v9k, {datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, HEAD {head}']
    a = root / 'results_v9d3r3_a'
    fa, fp = files(a), files(PART)
    same = fa == fp and all(sha(a / f) == sha(PART / f) for f in fa)
    out.append('supp6 --v9-draft3 --v9-draft3-rev 3 into scratch (results_v9d3r3_a) vs committed part results_v9d3r3:')
    out.append(f'  {"identical (every file byte for byte, %d files)" % len(fa) if same else "DIFFERENT"}')
    ok = same
    (cz,) = DRAFT.glob('*.zip')
    for tag, d, what in (('A', root / 'draft3r3_a', 'committed part'), ('B', root / 'draft3r3_b', 'scratch part results_v9d3r3_a')):
        out.append(f'gen rebuild {tag}: --out-dir scratch, {what}, vs canonical draft:')
        names = [cz.name, 'supplement.pdf', 'logs/supplement.aux'] + [f's{i}.tex' for i in range(1, 10)] + ['supplement.tex']
        for n in names:
            x, y = sha(d / n) if (d / n).exists() else None, sha(DRAFT / n)
            ok &= x == y
            out.append(f'  {n} scratch {x} canonical {y} {"EQUAL" if x == y else "DIFFERENT"}')
        figs = [f for f in files(DRAFT) if f.startswith('figures/')]
        feq = figs == [f for f in files(d) if f.startswith('figures/')] and all(sha(d / f) == sha(DRAFT / f) for f in figs)
        ok &= feq
        out.append(f'  figures ({len(figs)}): {"EQUAL" if feq else "DIFFERENT"}')
        rest = [f for f in files(DRAFT) if f not in names and not f.startswith('figures/')]
        for f in rest:
            x = sha(d / f) if (d / f).exists() else None
            out.append(f'  (not required) {f} {"EQUAL" if x == sha(DRAFT / f) else "differs"}')
    out.append(f'VERDICT {"DETERMINISTIC" if ok else "NOT DETERMINISTIC"}')
    print('\n'.join(out))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
