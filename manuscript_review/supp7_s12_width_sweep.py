#!/usr/bin/env python3
"""Supplement v7 (P5.15 S56, Planner ruling 1): the evidence for Table S12's column widths and the S8 side margin.
ZERO SOLVES: runs manuscript_review/supp7_measure_s12.py (Tectonic --only-cached) only; imports nothing from the project.

The line count of a p-column cell depends only on that column's width, so each column is measured on its own:
  (a) coarse: all four p columns at one width W, W = 1.00, 1.05, ..., 9.00 cm -- the row maximum of each column at
      each W (shows that above the threshold no width returns to more than three lines);
  (b) fine: one column at W (0.01 cm steps around its threshold), the other three at the v7 widths, side margin
      1.00 cm (room enough) -- the row maximum of that column and the overfull boxes inside its cells with
      \\hfuzz=0pt (any word wider than the column);
  (c) margin: the v7 widths at side margins 1.45 ... 1.55 cm (0.01 cm steps): table width against text width and the
      overfull boxes (the largest margin with none is the one used).
The minimum width of a column is the smallest fine-grid width at which (i) every row of the column has at most three
lines and no cell of the column is overfull, and (ii) the coarse sweep has no width above it with more than three lines.
Usage: supp7_s12_width_sweep.py S8_TEX SUPPLEMENT_TEX WORKDIR OUT_JSON
"""
import hashlib
import json
import os
import subprocess
import sys

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
MEASURE = os.path.join(HERE, 'supp7_measure_s12.py')
COLS = ('Comparison', 'V or terms', 'Class', 'Where in the paper')
V7 = (7.48, 1.91, 2.07, 3.10)          # the widths of results_v3 (S12_COLSPEC['6ecb61b'])
FINE = {0: (7.40, 7.55), 1: (1.85, 2.00), 2: (1.80, 2.12), 3: (3.00, 3.15)}
MARGINS = [round(1.45 + 0.01 * k, 2) for k in range(11)]
P = r'>{\raggedright\arraybackslash}p{%.2fcm}'


def spec(w):
    return '@{}l' + P % w[0] + 'r' + P % w[1] + P % w[2] + P % w[3] + '@{}'


def measure(s8, supp, work, w, margin):
    env = dict(os.environ, MEAS_GEOMETRY=r'\newgeometry{left=%.2fcm,right=%.2fcm,top=1in,bottom=1in}' % (margin, margin))
    r = subprocess.run([PY, MEASURE, s8, supp, work, spec(w)], capture_output=True, text=True, env=env, check=True)
    j = json.loads(r.stdout)
    assert j['tectonic_exit'] == 0 and j['control_ok'] and j['ok_structure'], work
    return j


def main():
    s8, supp, work, out = sys.argv[1:5]
    os.makedirs(work, exist_ok=False)
    res = {'stage': 'P5.15 S56 Sup-v7: Table S12 width and margin sweep (zero solves)',
           'inputs': {p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (s8, supp, MEASURE,
                                                                                    os.path.abspath(__file__))},
           'columns': COLS, 'v7_widths_cm': V7, 'coarse': {}, 'fine': {}, 'margin': {}}
    for k in range(161):
        W = round(1.0 + 0.05 * k, 2)
        j = measure(s8, supp, os.path.join(work, f'coarse_{W:.2f}'), (W, W, W, W), 1.0)
        res['coarse'][f'{W:.2f}'] = [max(x['lines'][i] for x in j['rows']) for i in range(4)]
    for c, (a, b) in FINE.items():
        res['fine'][COLS[c]] = {}
        for k in range(int(round((b - a) / 0.01)) + 1):
            W = round(a + 0.01 * k, 2)
            w = list(V7)
            w[c] = W
            j = measure(s8, supp, os.path.join(work, f'fine_{c}_{W:.2f}'), w, 1.0)
            res['fine'][COLS[c]][f'{W:.2f}'] = {
                'max_lines': max(x['lines'][c] for x in j['rows']),
                'rows_over_3': [x['no'] for x in j['rows'] if x['lines'][c] > 3],
                'overfull_in_cells_hfuzz0_pt': j['strict_build']['overfull_in_paragraph_pt']}
    minimum = {}
    for c in range(4):
        f = res['fine'][COLS[c]]
        ok = [W for W, v in f.items() if v['max_lines'] <= 3 and not v['overfull_in_cells_hfuzz0_pt']]
        first = min(ok, key=float) if ok else None
        above = [W for W, v in res['coarse'].items() if first and float(W) >= float(first) and v[c] > 3]
        minimum[COLS[c]] = {'min_width_cm': first, 'all_fine_widths_above_ok': bool(first) and all(
            W in ok for W in f if float(W) >= float(first)), 'coarse_widths_above_with_more_than_3_lines': above}
    res['minimum'] = minimum
    for m in MARGINS:
        j = measure(s8, supp, os.path.join(work, f'margin_{m:.2f}'), V7, m)
        res['margin'][f'{m:.2f}'] = {'textwidth_pt': j['textwidth_pt'],
                                     'table_width_pt': j['plain_build']['S12_total_width_pt'],
                                     'overfull_pt': j['plain_build']['overfull_pt'],
                                     'overfull_hfuzz0_pt': j['strict_build']['overfull_pt'],
                                     'row_max': j['row_max'], 'S8_pages': j['S8_pages']}
    fit = [m for m, v in res['margin'].items() if not v['overfull_pt'] and not v['overfull_hfuzz0_pt']
           and v['table_width_pt'] <= v['textwidth_pt'] and v['row_max'] <= 3]
    res['largest_margin_cm'] = max(fit, key=float) if fit else None
    res['v7_widths_equal_minimum'] = [minimum[COLS[c]]['min_width_cm'] for c in range(4)] == [f'{w:.2f}' for w in V7]
    with open(out, 'x', encoding='utf-8') as h:
        h.write(json.dumps(res, indent=1) + '\n')
    print(json.dumps({'minimum': minimum, 'largest_margin_cm': res['largest_margin_cm'],
                      'v7_widths_equal_minimum': res['v7_widths_equal_minimum']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
