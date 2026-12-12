#!/usr/bin/env python3
"""Supplement v8 draft (P5.15 S56 W-v8a): the evidence for Table S12's column widths and S8 side margin at Overleaf
0094530 -- the rule of supplement v7 (manuscript_review/supp7_s12_width_sweep.py) applied to the v8 table.
ZERO SOLVES: runs manuscript_review/supp7_measure_s12.py (Tectonic --only-cached) only; imports nothing from the project.

  (a) fine: one p column at a time (the others at the v7 widths, side margin 1.00 cm): the row maximum of that column,
      the rows above three lines and the overfull boxes inside its cells with \\hfuzz=0pt;
  (b) class without hyphenation: the Class column at 2.07 (v7) / 2.28 / 2.29 cm with \\hyphenpenalty=10000 in its cells
      -- the v8 class names hold '(indistinguishable)' (65.04 pt at \\scriptsize), which v7's 2.07 cm fits only when
      hyphenated;
  (c) candidates: the v7 widths at v7's 1.49 cm margin, and the v8 widths (7.48, 1.91, 2.29, 3.10) at side margins
      1.28 ... 1.33 cm -- table width against text width, overfull boxes, row maximum, pages.
Usage: supp8_s12_width_sweep.py MEASURE_PY S8_TEX SUPPLEMENT_TEX WORKDIR OUT_JSON"""
import hashlib
import json
import os
import subprocess
import sys

PY = sys.executable
COLS = ('Comparison', 'V or terms', 'Class', 'Where in the paper')
V7 = (7.48, 1.91, 2.07, 3.10)
V8 = (7.48, 1.91, 2.29, 3.10)
FINE = {0: (7.20, 7.60, 0.01), 1: (1.70, 1.95, 0.01), 2: (1.90, 2.30, 0.01), 3: (2.70, 6.20, 0.05)}
P = r'>{\raggedright\arraybackslash}p{%.2fcm}'
PNH = r'>{\raggedright\hyphenpenalty=10000\arraybackslash}p{%.2fcm}'


def spec(w, nohyph_class=False):
    return '@{}l' + P % w[0] + 'r' + P % w[1] + (PNH if nohyph_class else P) % w[2] + P % w[3] + '@{}'


def measure(meas, s8, supp, work, w, margin, nohyph_class=False):
    env = dict(os.environ, MEAS_GEOMETRY=r'\newgeometry{left=%.2fcm,right=%.2fcm,top=1in,bottom=1in}' % (margin, margin))
    r = subprocess.run([PY, meas, s8, supp, work, spec(w, nohyph_class)], capture_output=True, text=True, env=env,
                       check=True)
    j = json.loads(r.stdout)
    assert j['tectonic_exit'] == 0 and j['control_ok'] and j['ok_structure'], work
    return j


def summary(j, w, margin):
    return {'widths_cm': list(w), 'margin_cm': margin, 'textwidth_pt': j['textwidth_pt'],
            'table_width_pt': j['plain_build']['S12_total_width_pt'],
            'column_widths_pt': j['plain_build']['S12_column_widths_pt'],
            'overfull_pt': j['plain_build']['overfull_pt'], 'overfull_hfuzz0_pt': j['strict_build']['overfull_pt'],
            'row_max': j['row_max'], 'rows_over_3': j['rows_over_3'], 'S8_pages': j['S8_pages']}


def main():
    meas, s8, supp, work, out = sys.argv[1:6]
    os.makedirs(work, exist_ok=False)
    res = {'stage': 'P5.15 S56 W-v8a: Table S12 width and margin sweep at Overleaf 0094530 (zero solves)',
           'inputs': {p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
                      for p in (meas, s8, supp, os.path.abspath(__file__))},
           'columns': COLS, 'v7_widths_cm': V7, 'v8_widths_cm': V8, 'fine': {}, 'class_no_hyphenation': {},
           'candidates': {}}
    for c, (a, b, step) in FINE.items():
        res['fine'][COLS[c]] = {}
        for k in range(int(round((b - a) / step)) + 1):
            W = round(a + step * k, 2)
            w = list(V7)
            w[c] = W
            j = measure(meas, s8, supp, os.path.join(work, f'fine_{c}_{W:.2f}'), w, 1.0)
            res['fine'][COLS[c]][f'{W:.2f}'] = {
                'max_lines': max(x['lines'][c] for x in j['rows']),
                'rows_over_3': [[x['no'], x['lines'][c]] for x in j['rows'] if x['lines'][c] > 3],
                'overfull_in_cells_hfuzz0_pt': j['strict_build']['overfull_in_paragraph_pt']}
    for W in (2.07, 2.28, 2.29):
        w = list(V7)
        w[2] = W
        j = measure(meas, s8, supp, os.path.join(work, f'nohyph_{W:.2f}'), w, 1.0, nohyph_class=True)
        res['class_no_hyphenation'][f'{W:.2f}'] = {
            'overfull_in_cells_hfuzz0_pt': j['strict_build']['overfull_in_paragraph_pt'],
            'overfull_hfuzz0_pt': j['strict_build']['overfull_pt'], 'class_max_lines': max(x['lines'][2]
                                                                                       for x in j['rows'])}
    j = measure(meas, s8, supp, os.path.join(work, 'cand_v7_1.49'), V7, 1.49)
    res['candidates']['v7 widths, margin 1.49'] = summary(j, V7, 1.49)
    for m in (1.28, 1.29, 1.30, 1.31, 1.32, 1.33):
        j = measure(meas, s8, supp, os.path.join(work, f'cand_v8_{m:.2f}'), V8, m)
        res['candidates'][f'v8 widths, margin {m:.2f}'] = summary(j, V8, m)
    fit = [m for m in (1.28, 1.29, 1.30, 1.31, 1.32, 1.33)
           if not res['candidates'][f'v8 widths, margin {m:.2f}']['overfull_pt'] and
           not res['candidates'][f'v8 widths, margin {m:.2f}']['overfull_hfuzz0_pt'] and
           res['candidates'][f'v8 widths, margin {m:.2f}']['table_width_pt'] <=
           res['candidates'][f'v8 widths, margin {m:.2f}']['textwidth_pt']]
    res['largest_margin_cm_v8_widths'] = max(fit) if fit else None
    with open(out, 'x', encoding='utf-8') as h:
        h.write(json.dumps(res, indent=1) + '\n')
    print(json.dumps({'fine': {k: {W: [v['max_lines'], len(v['rows_over_3']), bool(v['overfull_in_cells_hfuzz0_pt'])]
                                   for W, v in f.items()} for k, f in res['fine'].items()},
                      'class_no_hyphenation': res['class_no_hyphenation'],
                      'candidates': {k: [v['table_width_pt'], v['textwidth_pt'], v['overfull_pt'], v['row_max'],
                                         v['rows_over_3']] for k, v in res['candidates'].items()},
                      'largest_margin_cm_v8_widths': res['largest_margin_cm_v8_widths']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
