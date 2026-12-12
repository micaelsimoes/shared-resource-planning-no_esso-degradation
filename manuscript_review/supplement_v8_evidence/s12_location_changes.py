#!/usr/bin/env python3
"""Supplement v8 draft (P5.15 S56 W-v8a): Table S12 "Where in the paper", v7 (Overleaf 6ecb61b) -> v8 draft (0094530),
row by row, against the renumbering rules of the Expert's numbering map (supplement_v8_inputs/NUMBERING_MAP_AND_
CHECKLIST_0094530_2026-12-12.md, sections 1 and 2, written here as MAP_SECTIONS / MAP_TABLES). ZERO SOLVES: reads two
committed provenance files only. The locations are PROVISIONAL (the map is not yet confirmed).
Columns: v8 no, v7 no, comparison id, v7 entries, v8 entries, the v7 entries whose map target holds none of the v8
entries (the value is no longer printed where the renumbering puts it: map and tex disagree, the tex is followed),
and the v8 entries the map does not predict from v7 (added mentions; new sections 4.5 / 4.6, new Tables 6 / 7).
Usage: s12_location_changes.py OUT_CSV"""
import csv
import hashlib
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V7 = 'manuscript_review/supplement_v6_build/parts/results_v3/provenance.json'
V8 = 'manuscript_review/supplement_v6_build/parts/results_v4/provenance.json'
MAP_SECTIONS = {'4.1': {'4.1'}, '4.2': {'4.2', '4.4', 'App.~C'}, '4.3': {'4.3', 'App.~C'}, '4.4': {'4.4', 'App.~C'},
                '4.5': {'4.4', 'App.~C'}, '4.6': {'4.7'}, '2.3.1': {'2.3'}, '2.3.2': {'2.3'}}
MAP_TABLES = {'4': '4', '5': 'C.1', '6': '5', '7': 'C.5', '8': 'C.2', '9': 'C.3', '10': 'C.4'}


def allowed(e):
    m = re.fullmatch(r'([\d.]+|App\.~\w+), Table~(\d+)', e)
    if m:
        t = MAP_TABLES[m.group(2)]
        return {f'Table~{t}'} if t.startswith('C') else {f'{s}, Table~{t}' for s in ('4.1', '4.2', '4.3', '4.4')}
    return MAP_SECTIONS.get(e, {e})


def main():
    out = sys.argv[1]
    v7 = {r['no']: r for r in json.load(open(os.path.join(REPO, V7)))['s8_where_numbered']['rows']}
    v8 = json.load(open(os.path.join(REPO, V8)))['s8_where_numbered_v8']
    rows = []
    for r in v8['rows']:
        o = v7[r['v7_no']]['entries'] if r['v7_no'] else []
        al = set().union(*[allowed(e) for e in o]) if o else set()
        rows.append([r['no'], r['v7_no'] or 'new', r['id'], '; '.join(o), '; '.join(r['entries']),
                     '; '.join(e for e in o if not (allowed(e) & set(r['entries']))),
                     '; '.join(e for e in r['entries'] if r['v7_no'] and e not in al)])
    with open(out, 'x', newline='', encoding='utf-8') as h:
        w = csv.writer(h, lineterminator='\n')
        w.writerow(['v8_no', 'v7_no', 'id', 'v7_where_6ecb61b', 'v8_where_0094530_provisional',
                    'v7_entry_without_mapped_target', 'v8_entry_not_predicted_by_map'])
        w.writerows(rows)
    print(json.dumps({'inputs_sha256': {p: hashlib.sha256(open(os.path.join(REPO, p), 'rb').read()).hexdigest()
                                        for p in (V7, V8)}, 'status': v8['status'], 'rows': len(rows),
                      'changed': sum(1 for x in rows if x[1] != 'new' and x[3] != x[4]),
                      'new': sum(1 for x in rows if x[1] == 'new'),
                      'map_and_tex_disagree': [x[:2] + [x[5]] for x in rows if x[5]],
                      'dropped_v7_rows': sorted(v8['dropped_v7'].items())}))


if __name__ == '__main__':
    sys.exit(main())
