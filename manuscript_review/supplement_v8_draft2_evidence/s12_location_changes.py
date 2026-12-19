#!/usr/bin/env python3
"""Supplement v8 draft 2 (P5.15 S56 W-v8c): Table S12 "Where in the paper", draft 1 (Overleaf 0094530, one entry per
location) -> draft 2 (Overleaf 31667b4, author decision 2 option b: one entry per section), row by row.
ZERO SOLVES: reads two committed provenance files only. The locations are PROVISIONAL (final commit not yet named).
Columns: no, id, draft-1 cell, draft-2 cell, form changed (cell text differs), the located labels of each draft (the
per-occurrence labels of 'locations', deduplicated in paper order: the location content before the form is applied),
labels only in draft 1 / only in draft 2 (a location that moved, was added or was lost between 0094530 and 31667b4),
and the line numbers of main.tex at each commit.
Usage: s12_location_changes.py OUT_CSV  (stdout: JSON summary)"""
import csv
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D1 = 'manuscript_review/supplement_v6_build/parts/results_v4/provenance.json'
D2 = 'manuscript_review/supplement_v6_build/parts/results_v5/provenance.json'


def labels(r):
    out = []
    for loc in r['locations']:
        lab = loc[2]
        if lab not in out:
            out.append(lab)
    return out


def lines(r):
    return ' '.join(f'{loc[0]}:{loc[1]}' for loc in r['locations'])


def main():
    out = sys.argv[1]
    w1 = json.load(open(os.path.join(REPO, D1)))['s8_where_numbered_v8']
    w2 = json.load(open(os.path.join(REPO, D2)))['s8_where_numbered_v8']
    r1 = {r['no']: r for r in w1['rows']}
    rows = []
    for r in w2['rows']:
        o = r1[r['no']]
        assert o['id'] == r['id'], (r['no'], o['id'], r['id'])
        l1, l2 = labels(o), labels(r)
        c1, c2 = '; '.join(o['entries']), '; '.join(r['entries'])
        rows.append([r['no'], r['id'], c1, c2, c1 != c2, '; '.join(l1), '; '.join(l2),
                     '; '.join(x for x in l1 if x not in l2), '; '.join(x for x in l2 if x not in l1),
                     lines(o), lines(r)])
    with open(out, 'x', newline='', encoding='utf-8') as h:
        w = csv.writer(h, lineterminator='\n')
        w.writerow(['no', 'id', 'where_draft1_0094530', 'where_draft2_31667b4_provisional', 'form_changed',
                    'located_labels_draft1', 'located_labels_draft2', 'labels_only_draft1', 'labels_only_draft2',
                    'lines_0094530', 'lines_31667b4'])
        w.writerows(rows)
    print(json.dumps({
        'inputs_sha256': {p: hashlib.sha256(open(os.path.join(REPO, p), 'rb').read()).hexdigest() for p in (D1, D2)},
        'status_draft1': w1['status'], 'status_draft2': w2['status'], 'form_draft2': w2['form'],
        'rows': len(rows), 'same_row_set': sorted(r1) == sorted(r['no'] for r in w2['rows']),
        'form_changed': [x[0] for x in rows if x[4]],
        'location_changed': [[x[0], x[7], x[8]] for x in rows if x[7] or x[8]],
        'dropped_v7_draft1': w1['dropped_v7'], 'dropped_v7_draft2': w2['dropped_v7']}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    sys.exit(main())
