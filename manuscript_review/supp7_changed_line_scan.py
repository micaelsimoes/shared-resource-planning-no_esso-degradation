#!/usr/bin/env python3
"""Supplement v7 (P5.15 S56, the author's order of 2026-12-07; Planner ruling 3): every changed line of the paper's
main.tex and highlights.tex between the revision the S8 record was built at (15a7c1d) and the revision whose section and
table numbers Table S12 uses (6ecb61b), with its verdict: restates an S8 difference (D-number) or states no S8
difference, with the reason. ZERO SOLVES: imports nothing from the project; reads the Overleaf clone with `git diff`
only (never checks out) and the committed results_v3 provenance.

Each hunk of `git diff -U0 15a7c1d 6ecb61b -- main.tex highlights.tex` gets a verdict declared below (VERDICTS, keyed by
file and first new line). Checked, not asserted:
  * every hunk has exactly one declared verdict and no declared verdict is left unused;
  * the D-numbers declared for a hunk equal the S8 locations that results_v3 placed on the hunk's new lines (the
    numbered locations of provenance.json s8_where_numbered, the added locations included), and a hunk declared
    'no S8 difference' holds no S8 location;
  * the locations added at 6ecb61b (provenance added_locations) are exactly those declared 'added' here.
New differences that are in no S8 row are listed under NEW_DIFFERENCES (none found); they are reported, never added.
Usage: supp7_changed_line_scan.py OUT_JSON
"""
import hashlib
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLONE = os.path.join(REPO, 'manuscript', '6a67305f25e8348fb71380c3')
OLD, NEW = '15a7c1d', '6ecb61b'
PROV = os.path.join(REPO, 'manuscript_review', 'supplement_v6_build', 'parts', 'results_v3', 'provenance.json')
NO = 'no S8 difference'
RE = 'restates S8 difference'
# (file, first line of the hunk at NEW) -> (verdict, D-numbers located on the new lines, D-numbers added, reason)
VERDICTS = {
    ('highlights.tex', 10): (NO, [], [], "wording: 'Shared storage planning' -> 'Storage planning'; no value, no "
                                         "comparison"),
    ('main.tex', 148): (NO, [], [], 'abstract, method and scope: plans selected under expected costs over the '
                                    'investment-cost trajectories; utility-scale lithium-ion storage; no value, no '
                                    'comparison'),
    ('main.tex', 170): (NO, [], [], "highlights environment of main.tex: 'Shared storage planning' -> 'Storage "
                                    "planning'; no value, no comparison"),
    ('main.tex', 949): (NO, [], [], 'new sentence (Section 2): degradation cannot be attributed to either operator; '
                                    'no value, no comparison'),
    ('main.tex', 1163): (NO, [], [], 'classification rule at the search depth: the error allowance becomes '
                                     'max{eps_F, nu(x) + nu(x\')} (the allowance S6 already uses); a rule, no '
                                     'difference reported'),
    ('main.tex', 1315): (NO, [], [], "Table 3 calibration label 'Cycling only' -> 'Cycling aging only' (the name "
                                     "Section 4.3, Table 7 and S8's comparison text use); no value compared"),
    ('main.tex', 1319): (NO, [], [], "Table 3 calibration label 'Cycling aging only' -> 'No aging' (the name Section "
                                     "4.3, Table 7 and S8's comparison text use); no value compared"),
    ('main.tex', 1375): (RE, ['D4', 'D5', 'D6', 'D7'], [], "l. 1375 unchanged but for trailing blanks (90.9 M EUR, "
                                                          "12.2 %); l. 1376 'TN generation' -> 'TSO', 'DN flexibility' "
                                                          "-> 'DSO' (77.2 %, 22.8 %, values unchanged; search key "
                                                          "NUM_ANCHOR); already located at 15a7c1d"),
    ('main.tex', 1438): (RE, ['D21', 'D22', 'D34'], ['D34'],
                         "182.4 (D21) and 408.4 (D22) already located at 15a7c1d; added 'indistinguishable from its "
                         "1.25~MVA variant' restates D34 (class, no value) -> added location '4.2' (Planner ruling 3). "
                         "The unchanged clause 'the same plan remains the lowest-cost option' was not a location of "
                         "D34-D36 at 15a7c1d and is not added (reported to the Planner)"),
    ('main.tex', 1449): (NO, [], [], 'Table 5 column alignment (rrrr -> cccc); formatting'),
    ('main.tex', 1451): (NO, [], [], "Table 5 header cell 'Plan (MVA/MWh, node, year)'; formatting"),
    ('main.tex', 1456): (RE, ['D20', 'D21', 'D22', 'D25', 'D26', 'D27', 'D28', 'D29', 'D30', 'D31', 'D32', 'D33'], [],
                         "Table 5 plan labels shortened ('0.25~MVA/1~MWh' -> '0.25/1'); values unchanged; search keys "
                         "NUM_ANCHOR; already located at 15a7c1d"),
    ('main.tex', 1461): (RE, ['D34', 'D35', 'D36'], [], "Table 5 'Lowest-cost plan' row: 'node~5, 1~MVA' -> '1/4, "
                                                        "node~5' (written form, comparison none; NUM_WRITTEN); already "
                                                        "located at 15a7c1d"),
    ('main.tex', 1493): (NO, [], [], 'Table 6 \\tabcolsep 5pt -> 4pt; formatting'),
    ('main.tex', 1661): (NO, [], [], 'Table 9 \\tabcolsep 4pt -> 3pt; formatting'),
    ('main.tex', 1666): (RE, ['D21', 'D38', 'D39', 'D61', 'D62', 'D63', 'D64', 'D65', 'D66', 'D67', 'D68'], [],
                         "Table 9 row labels ('1~MVA plan' -> '1~MVA'); values unchanged; search keys NUM_ANCHOR; "
                         "already located at 15a7c1d"),
    ('main.tex', 1723): (NO, [], [], 'new sentence (Section 4.6, scope): what the scenarios represent and what is not '
                                     'modelled; no value, no comparison'),
    ('main.tex', 2104): (NO, [], [], 'Appendix A: when the tighter interior-point tolerance applies; a rule, no '
                                     'difference'),
    ('main.tex', 2198): (NO, [], [], 'Appendix: numerical settings cited as Section S4 of the supplementary material '
                                     '(the generator\'s expected reference map, version 7)'),
    ('main.tex', 2211): (NO, [], [], 'Appendix: screening results, evaluations and comparisons cited as Sections S6, '
                                     'S7, S8 (the generator\'s expected reference map, version 7)'),
    ('main.tex', 2251): (NO, [], [], 'end matter added (CRediT statement, competing interests, data availability); no '
                                     'value, no comparison'),
}
NEW_DIFFERENCES = []      # changed lines stating a difference that is in no S8 row: none found


def git(*a):
    return subprocess.run(['git', '-C', CLONE, *a], check=True, capture_output=True).stdout


def hunks():
    out, f = [], None
    for ln in git('diff', '-U0', OLD, NEW, '--', 'main.tex', 'highlights.tex').decode('utf-8').split('\n'):
        m = re.match(r'^\+\+\+ b/(.*)$', ln)
        if m:
            f = m.group(1)
            continue
        m = re.match(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', ln)
        if m:
            o, oc, n, nc = int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)
            out.append({'file': f, 'old_start': o, 'old_count': oc, 'new_start': n, 'new_count': nc, 'removed': [],
                        'added': []})
            continue
        if out and ln.startswith('-') and not ln.startswith('---'):
            out[-1]['removed'].append(ln[1:])
        elif out and ln.startswith('+') and not ln.startswith('+++'):
            out[-1]['added'].append(ln[1:])
    return out


def main():
    out_path = sys.argv[1]
    prov_bytes = open(PROV, 'rb').read()
    prov = json.loads(prov_bytes)
    wn = prov['s8_where_numbered']
    assert wn['rev'] == NEW
    at = {}
    for r in wn['rows']:
        for loc in r['locations']:
            at.setdefault((loc[0], loc[1]), set()).add(r['no'])
    added_prov = sorted(a['no'] for a in wn['added_locations'])
    H = hunks()
    checks, rows, used = [], [], set()
    for h in H:
        key = (h['file'], h['new_start'])
        lines = list(range(h['new_start'], h['new_start'] + h['new_count'])) if h['new_count'] else []
        located = sorted({d for ln in lines for d in at.get((h['file'], ln), set())}, key=lambda d: int(d[1:]))
        v = VERDICTS.get(key)
        ok = v is not None and sorted(v[1], key=lambda d: int(d[1:])) == located and \
            ((v[0] == NO) == (not located))
        used.add(key)
        checks.append({'check': f'{key[0]}:{key[1]} declared verdict consistent with the located S8 rows',
                       'ok': ok, 'located': located, 'declared': v[1] if v else None})
        rows.append({'file': h['file'], 'old_lines': [h['old_start'], h['old_count']],
                     'new_lines': [h['new_start'], h['new_count']], 'removed': h['removed'], 'added': h['added'],
                     'verdict': v[0] if v else None, 'D_located_on_new_lines': located,
                     'D_added_at_6ecb61b': v[2] if v else None, 'reason': v[3] if v else None})
    unused = sorted(set(VERDICTS) - used)
    checks.append({'check': 'every declared verdict belongs to a hunk', 'ok': not unused, 'unused': unused})
    declared_added = sorted(d for v in VERDICTS.values() for d in v[2])
    checks.append({'check': 'locations added at 6ecb61b (results_v3 provenance) = those declared here',
                   'ok': declared_added == added_prov, 'provenance': added_prov, 'declared': declared_added})
    res = {'stage': 'P5.15 S56 Sup-v7: changed-line scan of main.tex and highlights.tex, 15a7c1d -> 6ecb61b '
                    '(Planner ruling 3); zero solves',
           'command': f'git -C manuscript/6a67305f25e8348fb71380c3 diff -U0 {OLD} {NEW} -- main.tex highlights.tex',
           'revisions': {OLD: git('rev-parse', OLD).decode().strip(), NEW: git('rev-parse', NEW).decode().strip()},
           'results_v3_provenance': {'path': os.path.relpath(PROV, REPO),
                                     'sha256': hashlib.sha256(prov_bytes).hexdigest()},
           'script_sha256': hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
           'n_hunks': len(H), 'n_changed_lines_new': sum(h['new_count'] for h in H),
           'n_changed_lines_old': sum(h['old_count'] for h in H),
           'verdict_counts': {k: sum(1 for r in rows if r['verdict'] == k) for k in (RE, NO)},
           'hunks': rows, 'new_differences_not_in_S8': NEW_DIFFERENCES,
           'checks': checks, 'all_ok': all(c['ok'] for c in checks)}
    with open(out_path, 'x', encoding='utf-8') as h:
        h.write(json.dumps(res, indent=1, ensure_ascii=False) + '\n')
    print(f"hunks {len(H)}; restates {res['verdict_counts'][RE]}; no S8 difference {res['verdict_counts'][NO]}; "
          f"checks {sum(c['ok'] for c in checks)}/{len(checks)}; all_ok {res['all_ok']}")
    return 0 if res['all_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
