#!/usr/bin/env python3
"""P5.15 S56 W-v9f: boundary test of the same-plan classification rules of the supplement writer (ZERO SOLVES).

Author ruling 2026-12-19 (TASKS.md, "Supplement v9 -- stage 2"): v9 reporting uses the strict inequality -- a comparison
of the same plan under two settings is resolved iff |difference| > R + 3 kEUR (R = 10 kEUR), V <= R/4 and the limits
met; exactly 13 kEUR stays unresolved, matching the inclusive reporting margin ||dF| - R| <= 3 kEUR of App. A.5.

Tests the production functions of manuscript_review/supp6_results.py (imported, not reimplemented):
  v9_step_class   the v9 rule (strict)                       -- every point must give the expected class;
  band_class      the reporting band of the D44/D96/D97 path -- every point must give the expected class;
  the D44 path    supp6_results l. ~2113: step_cls = band_class(dV), then improvement/worse -> resolved unless the
                  frozen classifier withholds (frozen_class == 'unresolved'). The composition is evaluated here with
                  band_class itself; the test first asserts that the three source lines are present verbatim, so the
                  composition cannot drift from production;
  v8_step_class   the historical v8 rule (>=), retained unchanged for v8 reproducibility: at |d| = 13 kEUR it resolves.
                  That is the recorded v8 behaviour, reported as documentation, not a failure.
Points: |d| = 13 000, 13 000.01, 12 999.99, 7 000, 6 999.99 (V = 100, limits met); 14 000 with V > R/4; 14 000 with the
limits not met; 14 000 with V = R/4 exactly; each also with negative d (symmetry).

Usage (attached, both streams captured; the output JSON must not exist):
  /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/p515_v9_same_plan_boundary_test.py \\
      --out <evidence>/boundary_test/boundary_test.json > <evidence>/boundary_test/stdout.log 2> <...>/stderr.log
Exit: 0 every expectation holds; 3 an expectation failed; 2 refused (nothing written).
"""
import argparse
import hashlib
import json
import os
import sys

MR = os.path.dirname(os.path.abspath(__file__))
if MR not in sys.path:
    sys.path.insert(0, MR)
import supp6_results as S  # noqa: E402  (installs its SolveProfileGuard(permitted=()) and blocks pickle at import)

D44_SOURCE = ("        step_cls = band_class(dV)\n"
              "        if step_cls in ('improvement', 'worse'):\n"
              "            step_cls = 'resolved' if c['frozen_class'] != 'unresolved' else 'unresolved'\n")
LIM_OK = [{'gates_passed': f'{len(S.GATE_NAMES)}/{len(S.GATE_NAMES)}'}] * 2
LIM_BAD = [{'gates_passed': f'{len(S.GATE_NAMES)}/{len(S.GATE_NAMES)}'},
           {'gates_passed': f'{len(S.GATE_NAMES) - 1}/{len(S.GATE_NAMES)}'}]


def d44_path(d, frozen_class):
    """The D44/D96/D97 composition of supp6_results (source lines asserted in main)."""
    step_cls = S.band_class(d)
    if step_cls in ('improvement', 'worse'):
        step_cls = 'resolved' if frozen_class != 'unresolved' else 'unresolved'
    return step_cls


# (label, |d|, V, limits met, frozen class for the D44 path, expected v9_step_class, expected band_class for d > 0,
#  expected D44 path, expected historical v8_step_class)
POINTS = (
    ('exactly R + 3 kEUR', 13000.0, 100.0, True, 'resolved', 'unresolved', 'unresolved', 'unresolved', 'resolved'),
    ('just above R + 3 kEUR', 13000.01, 100.0, True, 'resolved', 'resolved', 'worse', 'resolved', 'resolved'),
    ('just below R + 3 kEUR', 12999.99, 100.0, True, 'resolved', 'unresolved', 'unresolved', 'unresolved',
     'unresolved'),
    ('exactly R - 3 kEUR', 7000.0, 100.0, True, 'resolved', 'unresolved', 'unresolved', 'unresolved', 'unresolved'),
    ('just below R - 3 kEUR', 6999.99, 100.0, True, 'resolved', 'indistinguishable', 'indistinguishable',
     'indistinguishable', 'indistinguishable'),
    ('V > R/4 at 14 kEUR (frozen classifier withholds)', 14000.0, 2500.01, True, 'unresolved', 'unresolved', 'worse',
     'unresolved', 'unresolved'),
    ('limits not met at 14 kEUR (frozen classifier withholds)', 14000.0, 100.0, False, 'unresolved', 'unresolved',
     'worse', 'unresolved', 'unresolved'),
    ('V = R/4 exactly at 14 kEUR', 14000.0, 2500.0, True, 'resolved', 'resolved', 'worse', 'resolved', 'resolved'),
)
SIGN_FLIP = {'worse': 'improvement', 'improvement': 'worse'}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True, help='output JSON (must not exist)')
    a = ap.parse_args()
    if os.path.exists(a.out):
        print(f'REFUSED: {a.out} exists; nothing written', flush=True)
        return 2
    src = open(S.__file__, encoding='utf-8').read()
    src_ok = src.count(D44_SOURCE) == 1
    print(f'supp6_results {S.__file__} sha256 {hashlib.sha256(src.encode()).hexdigest()}; R {S.R}, BAND {S.BAND}; '
          f'D44 path source lines present verbatim: {src_ok}', flush=True)
    rows, fails = [], []
    for lab, ad, v, lim, frozen, e9, eb, e44, e8 in POINTS:
        for sgn in (1, -1):
            d = sgn * ad
            rws = LIM_OK if lim else LIM_BAD
            got = {'v9_step_class': S.v9_step_class(d, v, rws), 'band_class': S.band_class(d),
                   'd44_path': d44_path(d, frozen), 'v8_step_class (historical)': S.v8_step_class(d, v, rws)}
            want = {'v9_step_class': e9, 'band_class': eb if sgn > 0 else SIGN_FLIP.get(eb, eb), 'd44_path': e44,
                    'v8_step_class (historical)': e8}
            ok = {k: got[k] == want[k] for k in got}
            row = {'point': lab, 'd': d, 'V': v, 'limits_met': lim, 'frozen_class': frozen, 'got': got,
                   'expected': want, 'ok': ok}
            rows.append(row)
            fails += [(lab, d, k) for k, x in ok.items() if not x]
    hist = [r for r in rows if abs(r['d']) == 13000.0]
    for r in rows:
        print(f"{r['point']:<58} d {r['d']:>+11.2f} V {r['V']:>8.2f} lim {str(r['limits_met']):<5} | "
              + ' | '.join(f"{k} {r['got'][k]}{'' if r['ok'][k] else ' (EXPECTED ' + r['expected'][k] + ')'}"
                           for k in r['got']), flush=True)
    print('historical v8_step_class at |d| = 13 000: ' + ', '.join(
        f"{r['d']:+.0f} -> {r['got']['v8_step_class (historical)']}" for r in hist)
          + ' (the recorded v8 behaviour, >=; v9 reporting uses v9_step_class, strict)', flush=True)
    S.GUARD.verify(0)
    guard = dict(S.GUARD.counts)
    zero = guard.get('permitted_solve') == 0 and guard.get('blocked_solve') == 0 and \
        S.PICKLE_COUNTS == {'load': 0, 'loads': 0}
    res = {'stage': 'P5.15 S56 W-v9f: same-plan boundary test (zero solves)',
           'ruling': 'author ruling 2026-12-19 (TASKS.md, Supplement v9 stage 2): resolved iff |d| > R + 3 kEUR',
           'supp6_results_sha256': hashlib.sha256(src.encode()).hexdigest(), 'R': S.R, 'BAND': S.BAND,
           'd44_source_present': src_ok, 'points': rows, 'failures': fails,
           'v8_historical_at_13000': [[r['d'], r['got']['v8_step_class (historical)']] for r in hist],
           'guard': guard, 'pickle': dict(S.PICKLE_COUNTS), 'verdict_pass': not fails and src_ok and zero}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'x', encoding='utf-8') as h:
        json.dump(res, h, indent=1, sort_keys=True)
        h.write('\n')
    print(f'guard {guard}; pickle {S.PICKLE_COUNTS}; failures {fails}; wrote {a.out}', flush=True)
    print(f'VERDICT: {"PASS" if res["verdict_pass"] else "FAIL"}', flush=True)
    return 0 if res['verdict_pass'] else 3


if __name__ == '__main__':
    sys.exit(main())
