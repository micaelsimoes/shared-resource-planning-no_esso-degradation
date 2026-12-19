#!/usr/bin/env python3
"""Supplement v8 draft 3 (P5.15 S56 W-v8e): the evidence for Table S12's column widths and S8 side margin after rulings
R3 (ranges only for three or more consecutive tables) and R6 (the class-only statements of 4.6 and 5 located) at
Overleaf 31667b4 -- the rule of supplement v7 / drafts 1-2 (manuscript_review/supplement_v8_draft2_evidence/
supp8d2_s12_width_sweep.py, copied and re-based on the draft-2 widths) applied to the draft-3 table.
ZERO SOLVES: runs manuscript_review/supp7_measure_s12.py (Tectonic --only-cached) only; imports nothing from the project.

  (a) fine: one p column at a time (the others at the draft-2 widths 7.48 / 1.91 / 2.29 / 3.23 cm, side margin
      1.00 cm): the row maximum of that column, the rows above three lines and the overfull boxes inside its cells
      with \\hfuzz=0pt -- Comparison 7.20 ... 7.60 cm (content unchanged from draft 2, re-checked) and Where
      2.00 ... 4.00 cm (R3 / R6 changed six cells), 0.01 cm steps;
  (b) class without hyphenation: the Class column at 2.28 / 2.29 cm with \\hyphenpenalty=10000 in its cells (content
      unchanged, re-checked);
  (c) candidates: the draft-3 widths (Comparison, V, Class as draft 2; Where = the smallest width at which every row
      measures at most three lines with no word wider than the column) at side margins 1.00 ... 1.49 cm (v7's margin
      is the upper bound): table width against text width, overfull boxes, row maximum, pages; the largest margin that
      holds the table; and the draft-2 widths at the draft-2 margin 1.24 cm.
Usage: supp8d3_s12_width_sweep.py MEASURE_PY S8_TEX SUPPLEMENT_TEX WORKDIR OUT_JSON"""
import hashlib
import json
import os
import subprocess
import sys

PY = sys.executable
COLS = ('Comparison', 'V or terms', 'Class', 'Where in the paper')
D1W = (7.48, 1.91, 2.29, 3.23)            # draft 2 (results_v5, S12_COLSPEC['31667b4']); the base of every sweep
FINE = {0: (7.20, 7.60, 0.01), 3: (2.00, 4.00, 0.01)}
MARGINS = [round(1.00 + 0.01 * k, 2) for k in range(50)]          # 1.00 ... 1.49 cm (v7: 1.49 cm, the upper bound)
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
            'row_max': j['row_max'], 'rows_over_3': j['rows_over_3'], 'S8_pages': j['S8_pages'],
            'rows_by_max_lines': {str(k): sum(1 for x in j['rows'] if x['max'] == k) for k in (1, 2, 3, 4, 5, 6)}}


def main():
    meas, s8, supp, work, out = sys.argv[1:6]
    os.makedirs(work, exist_ok=False)
    res = {'stage': 'P5.15 S56 W-v8e: Table S12 width and margin sweep, draft 3 at Overleaf 31667b4 (zero solves)',
           'inputs': {p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
                      for p in (meas, s8, supp, os.path.abspath(__file__))},
           'columns': COLS, 'draft2_widths_cm': D1W, 'fine': {}, 'class_no_hyphenation': {}, 'candidates': {}}
    for c, (a, b, step) in FINE.items():
        res['fine'][COLS[c]] = {}
        for k in range(int(round((b - a) / step)) + 1):
            W = round(a + step * k, 2)
            w = list(D1W)
            w[c] = W
            j = measure(meas, s8, supp, os.path.join(work, f'fine_{c}_{W:.2f}'), w, 1.0)
            res['fine'][COLS[c]][f'{W:.2f}'] = {
                'max_lines': max(x['lines'][c] for x in j['rows']),
                'rows_over_3': [[x['no'], x['lines'][c]] for x in j['rows'] if x['lines'][c] > 3],
                'overfull_in_cells_hfuzz0_pt': j['strict_build']['overfull_in_paragraph_pt']}
    for W in (2.28, 2.29):
        w = list(D1W)
        w[2] = W
        j = measure(meas, s8, supp, os.path.join(work, f'nohyph_{W:.2f}'), w, 1.0, nohyph_class=True)
        res['class_no_hyphenation'][f'{W:.2f}'] = {
            'overfull_in_cells_hfuzz0_pt': j['strict_build']['overfull_in_paragraph_pt'],
            'overfull_hfuzz0_pt': j['strict_build']['overfull_pt'], 'class_max_lines': max(x['lines'][2]
                                                                                       for x in j['rows'])}
    ok = lambda v: v['max_lines'] <= 3 and not v['overfull_in_cells_hfuzz0_pt']  # noqa: E731
    mins = {k: min((W for W, v in f.items() if ok(v)), key=float, default=None) for k, f in res['fine'].items()}
    res['smallest_width_at_most_3_lines_cm'] = mins
    w2 = (D1W[0], D1W[1], D1W[2], float(mins['Where in the paper']))
    res['draft3_widths_cm'] = w2
    for m in MARGINS:
        j = measure(meas, s8, supp, os.path.join(work, f'cand_d3_{m:.2f}'), w2, m)
        res['candidates'][f'draft-3 widths, margin {m:.2f}'] = summary(j, w2, m)
    fit = [m for m in MARGINS if not res['candidates'][f'draft-3 widths, margin {m:.2f}']['overfull_pt'] and
           not res['candidates'][f'draft-3 widths, margin {m:.2f}']['overfull_hfuzz0_pt'] and
           res['candidates'][f'draft-3 widths, margin {m:.2f}']['table_width_pt'] <=
           res['candidates'][f'draft-3 widths, margin {m:.2f}']['textwidth_pt']]
    res['largest_margin_cm_draft3_widths'] = max(fit) if fit else None
    j = measure(meas, s8, supp, os.path.join(work, 'draft2_widths_1.24'), D1W, 1.24)
    res['candidates']['draft-2 widths, margin 1.24'] = summary(j, D1W, 1.24)
    with open(out, 'x', encoding='utf-8') as h:
        h.write(json.dumps(res, indent=1) + '\n')
    print(json.dumps({'smallest_width_at_most_3_lines_cm': mins, 'draft3_widths_cm': w2,
                      'class_no_hyphenation': {k: bool(v['overfull_in_cells_hfuzz0_pt'])
                                               for k, v in res['class_no_hyphenation'].items()},
                      'candidates': {k: [v['table_width_pt'], v['textwidth_pt'], v['overfull_pt'], v['row_max'],
                                         v['rows_over_3']] for k, v in res['candidates'].items()},
                      'largest_margin_cm_draft3_widths': res['largest_margin_cm_draft3_widths']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
