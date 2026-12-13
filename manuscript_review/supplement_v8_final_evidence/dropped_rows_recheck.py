"""W-v8g step 5 (zero solves): the 8 v7 rows of Table S12 dropped in v8 (v7 D10, D11, D12, D14, D23, D24, D50, D51)
re-checked at the final Overleaf commit b5e6550: their v7 anchors (the writer's V8_DROP), their v7 sentences / table
rows (Overleaf 6ecb61b, the v7 commit) and their written values, searched in main.tex and highlights.tex read with
`git show b5e6550:<file>` from the read-only clone. A value token is a hit only as a whole number token (not part of a
longer number or a decimal). Prints every hit with its line; exit 0 when no anchor, sentence or identifying value occurs.
Usage: python dropped_rows_recheck.py > dropped_rows_recheck_b5e6550.txt"""
import re
import subprocess
import sys

CLONE = 'manuscript/6a67305f25e8348fb71380c3'
COMMIT = 'b5e6550bbe50f391ae439ef958efc800ecaeb288'
V7 = '6ecb61b'
# v7 row -> (id, v7 line at 6ecb61b, writer anchor (V8_DROP), phrases, value tokens written in v7)
ROWS = (
    ('D10', 'B7', 1409, '& 744\\,770.3', ['744\\,770.3'], ['0.0']),
    ('D11', 'B1c', 1410, '& 90\\,896.6 (13.9)', ['90\\,896.6', '(13.9)'], ['13.9']),
    ('D12', 'B8', 1413, '& 895\\,049.9', ['895\\,049.9'], ['25.8']),
    ('D14', 'B4c', 1414, '& 241\\,176.2 (36.9)', ['241\\,176.2', '(36.9)'], ['36.9']),
    ('D23', 'F7.1', 1440, 'misses the observed reductions of the node~5 plans at three times by more than 200',
     ['misses the observed reductions', 'No break-even multiplier is interpolated', 'by more than 200'], ['200']),
    ('D24', 'F7.2', 1440, 'misses the observed reductions of the node~5 plans at three times by more than 200',
     ['misses the observed reductions', 'No break-even multiplier is interpolated', 'by more than 200'], ['200']),
    ('D50', 'G6', 1575, 'so the other two settings cycle 44', ['so the other two settings cycle', '44--58'], ['44']),
    ('D51', 'G7', 1575, 'so the other two settings cycle 44', ['so the other two settings cycle', '44--58'], ['58']))


def show(rev, f):
    return subprocess.run(['git', '-C', CLONE, 'show', f'{rev}:{f}'], capture_output=True, text=True,
                          check=True).stdout.split('\n')


def main():
    texts = {f: show(COMMIT, f) for f in ('main.tex', 'highlights.tex')}
    v7 = show(V7, 'main.tex')
    print(f'# W-v8g: dropped v7 rows re-checked at {COMMIT} (main.tex {len(texts["main.tex"])} lines, highlights.tex '
          f'{len(texts["highlights.tex"])} lines); v7 lines from {V7}:main.tex')
    bad = 0
    for no7, pid, ln7, anchor, phrases, values in ROWS:
        v7line = v7[ln7 - 1].strip()
        print(f'\n## v7 {no7} ({pid}); v7 l. {ln7}: {v7line[:200]}')
        for f, lines in texts.items():
            for kind, pats in (('writer anchor', [anchor]), ('v7 line', [v7line]), ('phrase', phrases)):
                for p in pats:
                    hits = [i for i, x in enumerate(lines, 1) if p in x]
                    bad += bool(hits)
                    print(f'{"HIT " if hits else "absent"} {f} {kind}: {p[:90]!r} {hits}')
            for v in values:
                rx = re.compile(r'(?<![\d.,])' + re.escape(v) + r'(?![\d]|[.,]\d)')
                hits = [(i, x.strip()[:160]) for i, x in enumerate(lines, 1) if rx.search(x)]
                print(f'{"value-token" if hits else "absent"} {f} value {v!r}: {len(hits)} lines')
                for h in hits:
                    print(f'      l. {h[0]}: {h[1]}')
    print(f'\n# anchors, v7 lines or identifying phrases found: {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
