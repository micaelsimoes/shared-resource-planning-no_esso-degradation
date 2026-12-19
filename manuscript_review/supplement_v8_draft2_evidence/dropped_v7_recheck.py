#!/usr/bin/env python3
"""Supplement v8 draft 2 (P5.15 S56 W-v8c): re-check, at Overleaf 31667b4, the eight v7 Table S12 rows dropped at
draft 1 (D10, D11, D12, D14, D23, D24, D50, D51; ids B7, B1c, B8, B4c, F7.1, F7.2, G6, G7).
ZERO SOLVES: reads main.tex and highlights.tex of the manuscript clone with `git show <commit>:<path>` only (the clone
is read-only: no checkout), and the V8_DROP anchors from manuscript_review/supp6_results.py by parsing its source (no
import). For each commit (v7 6ecb61b, draft 1 0094530, draft 2 31667b4): the count of each V8_DROP anchor, and every
line holding one of the values the v7 rows printed (VALUES, from parts/results_v3/csv/S8_pairwise_comparisons.csv
written_in_paper and the V8_DROP anchors), with its line number and the matched text in context.
Usage: dropped_v7_recheck.py  (stdout: JSON)"""
import ast
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLONE = os.path.join(REPO, 'manuscript', '6a67305f25e8348fb71380c3')
COMMITS = ('6ecb61b', '0094530', '31667b4')
FILES = ('main.tex', 'highlights.tex')
# value printed by each dropped v7 row (v7 written_in_paper; B7 / B8 by their V8_DROP table anchors)
VALUES = {'D10 (B7)': [r'744\,770.3'], 'D11 (B1c)': ['13.9', r'90\,896.6'], 'D12 (B8)': ['25.8', r'895\,049.9'],
          'D14 (B4c)': ['36.9', r'241\,176.2'], 'D23 (F7.1)': ['more than 200', 'three times by more than'],
          'D24 (F7.2)': ['more than 200', 'three times by more than'], 'D50 (G6)': [r'44\%', 'cycle 44'],
          'D51 (G7)': [r'58\%', 'cycle 44']}


def v8_drop():
    src = open(os.path.join(REPO, 'manuscript_review', 'supp6_results.py'), encoding='utf-8').read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'V8_DROP' for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit('V8_DROP not found')


def show(commit, path):
    r = subprocess.run(['git', '-C', CLONE, 'show', f'{commit}:{path}'], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def main():
    drop = v8_drop()
    out = {'clone': os.path.relpath(CLONE, REPO), 'V8_DROP': drop, 'values': VALUES, 'commits': {}}
    for c in COMMITS:
        texts = {f: show(c, f) for f in FILES}
        anchors = {pid: sum(t.count(a) for t in texts.values() if t) for pid, a in drop.items()}
        hits = {}
        for row, vals in VALUES.items():
            hl = []
            for f, t in texts.items():
                if not t:
                    continue
                for i, line in enumerate(t.splitlines(), 1):
                    for v in vals:
                        for m in re.finditer(r'(?<![\d.,])' + re.escape(v) + r'(?![\d])', line):
                            hl.append([f, i, v, line[max(0, m.start() - 90):m.end() + 60]])
            hits[row] = hl
        out['commits'][c] = {'files_present': {f: t is not None for f, t in texts.items()}, 'anchor_counts': anchors,
                             'value_hits': hits}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    sys.exit(main())
