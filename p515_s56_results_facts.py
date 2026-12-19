"""P5.15 S56 manuscript pass -- RESULTS FACTS for the Results section (zero solves, read-only).

Authority: the Planner's Worker task "results facts" (items 1-8) for manuscript EST-D-26-06323 at Overleaf commit
c47475d. Reads committed / on-disk JSON, CSV, xlsx and tex only (plus `git show c47475d:main.tex`, read-only, in the
Overleaf clone; no checkout). Writes only --out (a NEW directory; refuses when it exists) and, in --finalize mode, the
run logs and one sha256 manifest inside it. No production module is imported; no run is launched; no pickle is read.

PRICE LABELS. The records carry the OLD price labels: old 1.0 (data-based) = new 0.5x; old 1.5 = new 0.75x; old 2.0 =
new 1x (base prices); old 3.0 = new 1.5x. Every fact states both.
OBJECTIVE CONVENTION. F = I + gross - TV, convention (i), EUR of total discounted planning cost; gross = settlement-
excluded gross operational cost. Net saving = F(0) - F(x) (positive = saving); dF = F(x) - F(0).

FORMULAS (preserved in each fact's `formula` and in the output's `formulas`)
  display(v, scale, nd)  = Decimal(repr(v / scale)) rounded ROUND_HALF_UP to nd decimals (scale 1e6 -> M EUR, 1e3 -> k EUR,
                           1e-2 -> percent, 1e3 on MWh -> GWh)
  avoided_DN(x)          = flexibility_cost_internal(x0) - flexibility_cost_internal(x)        (component_levels_terminal
                           /totals_weighted, settlement excluded)
  avoided_TN(x)          = generation_cost(x0) - generation_cost(x)
  avoided_penalty(x)     = detector_penalty_total(x0) - detector_penalty_total(x)  (slack penalties; negative-valued terms)
  closure(x)             = avoided_DN + avoided_TN + TV(x) - I(x);  residual = net_saving - closure
  reopt_c                = dF_noTV_reopt + (dF_c_fixed - dF_noTV_fixed), c in {(iii), (v)}   (tables v5 T5 formula)
  curtailment_GWh        = curtailment_table .../signed_parts/positive_part/mwh_day_weighted / 1000 (report_v3,
                           uncoordinated_benchmark.curtailment_report: probability-weighted, years x days, undiscounted)
Guards: SolveProfileGuard(permitted=()) installed before any other import, verify(0); pickle load/loads blocked.

Launch (attached, both streams captured; logs first to a scratch path, copied in by --finalize):
  python -u p515_s56_results_facts.py --out data/SRP1/Results/P515S56/ms_results_facts_v1 > <scratch>/run_stdout.log \\
      2> <scratch>/run_stderr.log
  python -u p515_s56_results_facts.py --finalize data/SRP1/Results/P515S56/ms_results_facts_v1 \\
      --logs <scratch>/run_stdout.log <scratch>/run_stderr.log
Exit: 0 every check holds; 3 a check failed (outputs written); 2 refused (nothing written).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 manuscript results facts (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('results facts: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('results facts: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import zipfile  # noqa: E402
from decimal import Decimal, ROUND_HALF_UP  # noqa: E402

import openpyxl  # noqa: E402

import gate_result_io  # noqa: E402

REPO = CODE_ROOT
SCRIPT_REL = os.path.basename(__file__)
S56 = 'data/SRP1/Results/P515S56'
S53 = 'data/SRP1/Results/P515S53'
OVERLEAF = 'manuscript/6a67305f25e8348fb71380c3'
MS_COMMIT = 'c47475d'
MAIN_TEX = f'git:{OVERLEAF}@{MS_COMMIT}:main.tex'
SUPP = 'manuscript_review/supplement_v7'
SUPP_ZIP = f'{SUPP}/SRP1_supplement_v7_5982b57c.zip'

# ---- sources ---------------------------------------------------------------------------------------------------------
CB = 's56_cost_breakdown.json'
CL = 'component_levels_terminal.json'
ER = 'evaluation_record.json'
EV_X0_05 = f'{S56}/phase1x_ev_v1/launches/launch_007/evals/cad9c4b0c8e61a8a_x0__settled__ev_1x'
EV_X0_1 = f'{S56}/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1'
EV_X0_15 = f'{S56}/ladder_3x_v1/launches/launch_001/evals/d0d1e73d329ddbb7_x0__settled__ev_3x'
EV_X0_075 = f'{S56}/ladder_1p5x_v1/launches/launch_001/evals/c2129c3a1c88c764_x0__settled__ev_1p5x'
EV_N5_1 = f'{S56}/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'
EV_N5_15 = f'{S56}/ladder_3x_v1/launches/launch_001/evals/ca7e4b1e5a7c30df_n5_y2030_p1_e4__settled__ev_3x'
L075 = f'{S56}/ladder_1p5x_v1/launches/launch_001/evals'
PLANS_075 = [('n7_y2025_p0.25_e1', f'{L075}/e4a039e020416892_n7_y2025_p0_25_e1__settled__ev_1p5x', '+36.6', 'D25', 46),
             ('n5_y2030_p1_e4', f'{L075}/97c566bdd82ce67d_n5_y2030_p1_e4__settled__ev_1p5x', '+49.6', 'D28', 49),
             ('n5_y2030_p1.25_e4', f'{L075}/9da620c69a76cb21_n5_y2030_p1_25_e4__settled__ev_1p5x', '+61.5', 'D29', 50),
             ('n9_y2030_p1_e4', f'{L075}/d5cbc10e508a5d63_n9_y2030_p1_e4__settled__ev_1p5x', '+60.9', 'D32', 53)]
SP_X0_EVAL = f'{S56}/sp2x_v1/eval_x0/sp_eval.json'
SP_N5_EVAL = f'{S56}/sp2x_v1/eval_n5_y2030_p1_e4/sp_eval.json'
SP_X0_DIR = f'{S56}/sp2x_v1/campaign_s56sp2x_v2_x0/evals/b2e0028cc638bb44_x0_sp2x'
SP_N5_DIR = f'{S56}/sp2x_v1/campaign_s56sp2x_v2_n5_y2030_p1_e4/evals/14a5eaa4967780c4_n5_y2030_p1_e4_sp2x'
SP_SPEC = f'{S56}/sp2x_v1/frozen_sp2x_spec_v2_754cf849.json'
TABLES_V5 = f'{S56}/manuscript_tables_v5/tables.json'
TV1 = f'{S56}/tv_repricing_v1/tv_repricing.json'
TV2 = f'{S56}/tv_repricing_v2/tv_repricing_v2.json'
RUN1SUP = f'{S56}/run1_eval_supplement/run1_eval_supplement.json'
BENCH = f'{S53}/w116_benchmark_nrf/report_v3/report_v3.json'
W101_DIR = f'{S53}/w101_srp1_continuation/campaign_s53_w101_srp1_cont_x0/evals/d110bd1a5977df1e_x0'
W101_SPEC = f'{S53}/w101_srp1_continuation/campaign_s53_w101_srp1_cont_x0/campaign_spec_s53_w101_srp1_cont_x0_d1d5c3bc.json'
PILOT_SPEC = f'{S56}/pilot_ev_v1/pilot_spec_92547279.json'
PILOT_CAMPAIGN_SPEC = f'{S56}/pilot_ev_v1/launches/launch_001/campaign_spec_s56pilot_ev_v1_l001_46044c15.json'
STAGED_DIR = f'{S56}/pilot_ev_v1/launches/launch_001/evals/dddc5b8382a39c0a_staged_i1'
STAGED_05_DIR = (f'{S56}/phase1x_ev_v1/launches/launch_007/evals/dd1233660d884286_n5_y2030_p0_5_e1__n7_y2025_p0_25_e1__'
                 f'n7_y2030_p0_25_e0_5__n9_y2035_p0_25_e0_5__settled__ev_1x')
ACC1 = f'{S56}/ms_accounting_v1/ms_accounting.json'
ACC2 = f'{S56}/ms_accounting_v2/ms_accounting_v2.json'
PHASES = {'ev2x_phase_v2': f'{S56}/phase2x_ev_v2/phase_results.json',
          'ev2x_phase_v3': f'{S56}/phase2x_ev_v3/phase_results.json',
          'ev1x_phase': f'{S56}/phase1x_ev_v1/phase_results.json',
          'ev1x_confirm': f'{S56}/phase1x_ev_confirm_v1/phase_results.json'}
EV_PROFILES = f'{S56}/instances_v1/SRP1__s56_srp1grid_3x3_ev_profiles.json'
BUILD_INSTANCES = f'{S56}/instances_v1/build_instances.json'
MARKET_XLSX = 'data/SRP1/MarketData/SRP1_market_data.xlsx'
SRP1_JSON = 'data/SRP1/SRP1.json'

READS = {}
CHECKS = []
FACTS = []
FACT_IDS = set()


# ---- helpers ---------------------------------------------------------------------------------------------------------
def check(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    return bool(ok)


def _record(path, raw):
    READS[path] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    return READS[path]['sha256']


def read_bytes(path):
    with open(os.path.join(REPO, path), 'rb') as fh:
        raw = fh.read()
    _record(path, raw)
    return raw


_JSON = {}


def read_json(path):
    if path not in _JSON:
        _JSON[path] = json.loads(read_bytes(path))
    return _JSON[path]


_MAIN = {}


def main_tex_lines():
    if 'lines' not in _MAIN:
        out = subprocess.run(['git', '-C', OVERLEAF, 'show', f'{MS_COMMIT}:main.tex'], cwd=REPO, capture_output=True,
                             check=True)
        _record(MAIN_TEX, out.stdout)
        _MAIN['lines'] = out.stdout.decode('utf-8').splitlines()
    return _MAIN['lines']


_TEXT = {}


def text_lines(path):
    if path == MAIN_TEX:
        return main_tex_lines()
    if path not in _TEXT:
        _TEXT[path] = read_bytes(path).decode('utf-8').splitlines()
    return _TEXT[path]


def sha_of(path):
    return READS[path]['sha256']


def sha256_file(path):
    h = hashlib.sha256()
    with open(os.path.join(REPO, path), 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


_TOK = re.compile(r'/([^/\[\]]*)|\[(\d+)\]')


def get(obj, key_path):
    """Key path '/a/b[3]/c' (keys may contain '|' or '.'; no '/' or '[' inside a key)."""
    pos = 0
    cur = obj
    while pos < len(key_path):
        m = _TOK.match(key_path, pos)
        if not m:
            raise KeyError(f'bad key path {key_path!r} at {pos}')
        if m.group(1) is not None:
            cur = cur[m.group(1)]
        else:
            cur = cur[int(m.group(2))]
        pos = m.end()
    return cur


def disp(value, scale=1.0, nd=1, signed=False):
    if value is None:
        return None
    d = Decimal(repr(float(value) / scale)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    s = f'{d:,.{nd}f}' if abs(d) >= 1000 else f'{d:.{nd}f}'
    return ('+' + s) if (signed and d > 0) else s


UNIT_SCALE = {'MEUR': 1e6, 'kEUR': 1e3, 'EUR': 1.0, 'pct': 1e-2, 'ratio': 1.0, 'GWh_from_MWh': 1e3, 'h': 1.0,
              'count': 1.0}


def _add(fact):
    if fact['id'] in FACT_IDS:
        raise RuntimeError(f'duplicate fact id {fact["id"]}')
    FACT_IDS.add(fact['id'])
    if fact.get('expected_display') is not None:
        fact['check'] = 'pass' if fact['display'] == fact['expected_display'] else 'FAIL'
        fact.setdefault('expected_from', 'the task statement / main.tex c47475d value')
        check(f'{fact["id"]}: display {fact["display"]} == expected {fact["expected_display"]}',
              fact['check'] == 'pass', [fact['value'], fact['display'], fact['expected_display']])
    else:
        fact.setdefault('check', 'n/a (no stated value to compare)')
    FACTS.append(fact)
    return fact['value']


def src(fid, item, path, key_path, unit='EUR', nd=1, expect=None, label=None, signed=False, note=None, expect_from=None):
    value = get(read_json(path), key_path)
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    return _add({'id': fid, 'item': item, 'kind': 'source', 'label': label, 'value': value,
                 'value_hex': float(value).hex() if numeric else None, 'unit': unit,
                 'display': disp(value, UNIT_SCALE[unit], nd, signed) if numeric and unit != 'count' else (
                     str(value) if unit == 'count' else None),
                 'display_unit': {'MEUR': 'M EUR', 'kEUR': 'k EUR', 'pct': '%', 'GWh_from_MWh': 'GWh'}.get(unit, unit),
                 'expected_display': expect, 'source': {'path': path, 'sha256': sha_of(path), 'key_path': key_path},
                 'formula': None, 'note': note, **({'expected_from': expect_from} if expect_from else {})})


def der(fid, item, value, formula, operands, unit='EUR', nd=1, expect=None, label=None, signed=False, note=None):
    return _add({'id': fid, 'item': item, 'kind': 'derived', 'label': label, 'value': value,
                 'value_hex': float(value).hex() if isinstance(value, float) else None, 'unit': unit,
                 'display': disp(value, UNIT_SCALE[unit], nd, signed) if unit != 'count' else str(value),
                 'display_unit': {'MEUR': 'M EUR', 'kEUR': 'k EUR', 'pct': '%', 'GWh_from_MWh': 'GWh'}.get(unit, unit),
                 'expected_display': expect, 'source': {'operands': operands}, 'formula': formula, 'note': note})


def fact_text(fid, item, statement, citations, value=None):
    """A textual fact; every citation (path, line, substring) is verified by substring at that line."""
    cits = []
    ok_all = True
    for path, line, sub in citations:
        if line is None:  # JSON key path citation: (path, None, (key_path, expected_value))
            kp, exp = sub
            got = get(read_json(path), kp)
            ok = got == exp
            cits.append({'path': path, 'sha256': sha_of(path), 'key_path': kp, 'value': got, 'expected': exp, 'ok': ok})
        else:
            lines = text_lines(path)
            got = lines[line - 1] if 0 < line <= len(lines) else None
            ok = got is not None and sub in got
            cits.append({'path': path, 'sha256': sha_of(path), 'line': line, 'substring': sub, 'ok': ok})
        ok_all &= ok
    check(f'{fid}: every citation verified', ok_all, [c for c in cits if not c['ok']])
    FACTS.append({'id': fid, 'item': item, 'kind': 'text', 'statement': statement, 'value': value,
                  'citations': cits, 'check': 'pass' if ok_all else 'FAIL'})
    FACT_IDS.add(fid)


def git_out(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, check=True, text=True).stdout


def git_head():
    return git_out('rev-parse', 'HEAD').strip()


def equals_head(path):
    return subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', path], cwd=REPO).returncode == 0


def tables_v5_cell(cid):
    cells = read_json(TABLES_V5)['cells']
    return cells.get(cid)


def cross_v5(fid, value, cid):
    c = tables_v5_cell(cid)
    ok = c is not None and c.get('value') == value
    check(f'{fid}: equals tables v5 cell {cid} (bitwise)', ok, [value, c.get('value') if c else 'cell absent'])
    for f in FACTS:
        if f['id'] == fid:
            f['cross_check_tables_v5'] = {'cell': cid, 'value': c.get('value') if c else None, 'equal': ok}


# ---- item 1 ------------------------------------------------------------------------------------------------------------
def item1():
    it = '1'
    f05 = src('1a.F0.new0.5x', it, f'{EV_X0_05}/{CB}', '/total_planning_cost_eur', 'MEUR', 1, '665.2',
              label='F(0), EV, new 0.5x (old 1.0)')
    f1 = src('1a.F0.new1x', it, f'{EV_X0_1}/{CB}', '/total_planning_cost_eur', 'MEUR', 1, '812.0',
             label='F(0), EV, new 1x (old 2.0)')
    f15 = src('1a.F0.new1.5x', it, f'{EV_X0_15}/{CB}', '/total_planning_cost_eur', 'MEUR', 1, '875.8',
              label='F(0), EV, new 1.5x (old 3.0)')
    cross_v5('1a.F0.new0.5x', f05, 'T1.F.1.0.x0')
    cross_v5('1a.F0.new1x', f1, 'T1.F.2.0.x0')
    cross_v5('1a.F0.new1.5x', f15, 'T1.F.3.0.x0')
    for fid, v in (('1a.F0.new0.5x', f05), ('1a.F0.new1x', f1), ('1a.F0.new1.5x', f15)):
        der(fid + '.kEUR', it, v, 'same value in k EUR', [fid], 'kEUR', 1)
    # 1b benchmark
    qc = src('1b.bench.coordinated', it, BENCH, '/coordinated/q', 'MEUR', 1, '653.9',
             label='benchmark coordinated Q (settled cycle-181 cell, reverse flow allowed)')
    qp = src('1b.bench.price_taker', it, BENCH, '/per_arm_nrf/price_taker/q_best', 'MEUR', 1, '744.8',
             label='independent DSO dispatch (price-taker NRF), min over 3 starts')
    qa = src('1b.bench.passive', it, BENCH, '/per_arm_nrf/passive/q_best', 'MEUR', 1, '895.0',
             label='passive DN operation (passive NRF), min over 3 starts')
    for fid, v, e in (('1b.bench.coordinated.kEUR', qc, '653,873.7'), ('1b.bench.price_taker.kEUR', qp, '744,770.3'),
                      ('1b.bench.passive.kEUR', qa, '895,049.9')):
        der(fid, it, v, 'same value in k EUR (Table tab:res_benchmark, main.tex c47475d)', [fid[:-5]], 'kEUR', 1, e)
    d_pt = der('1b.bench.increase.price_taker', it, qp - qc, 'Q_price_taker_NRF - Q_coordinated',
               ['1b.bench.price_taker', '1b.bench.coordinated'], 'MEUR', 1, '90.9')
    d_pa = der('1b.bench.increase.passive', it, qa - qc, 'Q_passive_NRF - Q_coordinated',
               ['1b.bench.passive', '1b.bench.coordinated'], 'MEUR', 1, '241.2')
    r_pt = src('1b.bench.recorded.price_taker_minus_coord', it, BENCH,
               '/claim/decomposition/price_taker_NRF_minus_coordinated_eur', 'kEUR', 1, '90,896.6')
    r_pa = src('1b.bench.recorded.passive_minus_coord', it, BENCH,
               '/claim/decomposition/passive_NRF_minus_coordinated_eur', 'kEUR', 1, '241,176.2')
    check('1b: recomputed increases equal the recorded decomposition (bitwise)', d_pt == r_pt and d_pa == r_pa,
          [d_pt, r_pt, d_pa, r_pa])
    der('1b.bench.increase.price_taker.pct_of_coordinated', it, d_pt / qc, '(Q_pt - Q_c) / Q_c',
        ['1b.bench.increase.price_taker', '1b.bench.coordinated'], 'pct', 1, '13.9',
        note='Table tab:res_benchmark column "Increase over coordinated operation (k EUR, %)"')
    der('1b.bench.increase.passive.pct_of_coordinated', it, d_pa / qc, '(Q_passive - Q_c) / Q_c',
        ['1b.bench.increase.passive', '1b.bench.coordinated'], 'pct', 1, '36.9')
    der('1b.bench.saving.pct_of_price_taker', it, d_pt / qp, '(Q_pt - Q_c) / Q_pt',
        ['1b.bench.increase.price_taker', '1b.bench.price_taker'], 'pct', 1, '12.2',
        note='main.tex c47475d l.1554 "90.9 M EUR (12.2%) relative to independent DSO dispatch": base = Q_pt')
    src('1b.bench.recorded.benefit_relative', it, BENCH, '/claim/benefit_relative', 'pct', 1, '13.9',
        note='recorded base is Q_coordinated')
    src('1b.bench.passive.range_across_starts', it, BENCH, '/per_arm_nrf/passive/multimodality_band_eur', 'kEUR', 1,
        '25.8', expect_from='main.tex c47475d Table tab:res_benchmark, range across solver starts')
    src('1b.bench.objective_convention', it, BENCH, '/objective_convention', 'count')
    # 1c
    i_n5 = src('1c.I.n5.new1x', it, f'{EV_N5_1}/{CB}', '/investment_cost_eur', 'kEUR', 1, '944.7')
    f_n5 = src('1c.F.n5.new1x', it, f'{EV_N5_1}/{CB}', '/total_planning_cost_eur', 'MEUR', 1)
    s1 = der('1c.net_saving.n5.new1x', it, f1 - f_n5, 'F(0) - F(n5_y2030_p1_e4), EV, new 1x',
             ['1a.F0.new1x', '1c.F.n5.new1x'], 'kEUR', 1, '182.4')
    der('1c.saving_over_I', it, s1 / i_n5, 'net_saving / I(n5)', ['1c.net_saving.n5.new1x', '1c.I.n5.new1x'], 'pct', 0,
        '19', note='0.19309 -> 19 %')
    cross_v5('1c.F.n5.new1x', f_n5, 'T2.F.n5_y2030_p1_e4')
    # 1e
    f_n5_15 = src('1e.F.n5.new1.5x', it, f'{EV_N5_15}/{CB}', '/total_planning_cost_eur', 'MEUR', 1)
    s15 = der('1e.net_saving.n5.new1.5x', it, f15 - f_n5_15, 'F(0) - F(n5_y2030_p1_e4), EV, new 1.5x',
              ['1a.F0.new1.5x', '1e.F.n5.new1.5x'], 'kEUR', 2)
    der('1e.net_saving.n5.new1x.2dp', it, s1, 'same as 1c.net_saving.n5.new1x', ['1c.net_saving.n5.new1x'], 'EUR',
        2, '182,404.11')
    der('1e.net_saving.n5.new1.5x.2dp', it, s15, 'same as 1e.net_saving.n5.new1.5x', ['1e.net_saving.n5.new1.5x'],
        'EUR', 2, '408,424.98')
    der('1e.ratio', it, s15 / s1, 'net_saving(1.5x) / net_saving(1x)',
        ['1e.net_saving.n5.new1.5x', '1c.net_saving.n5.new1x'], 'ratio', 2, '2.24')
    c = tables_v5_cell('T1.dF.3.0.n5_y2030_p1_e4')
    check('1e: tables v5 T1.dF.3.0.n5_y2030_p1_e4 equals -(net saving at 1.5x)', c is not None and c['value'] == -s15,
          [c['value'] if c else 'cell absent', -s15])
    # 1d conventions (savings = -dF, n5 vs x0 at new 1x)
    T = '/per_evaluation_table[47]'
    check('1d: tv_repricing_v1 row 47 is n5_y2030_p1_e4 against 142a02890a1d630f_x0_i1',
          get(read_json(TV1), T + '/label') == 'n5_y2030_p1_e4' and '142a02890a1d630f_x0_i1' in json.dumps(
              get(read_json(TV1), T + '/x0_reference')), [get(read_json(TV1), T + '/label'),
                                                          get(read_json(TV1), T + '/x0_reference')])
    conv = {}
    for k, e in (('i_product', '-182.4'), ('ii_min', '-284.5'), ('iii_remaining_life', None),
                 ('iv_product_plus_converter', '-234.5'), ('v_remaining_life_plus_converter', None),
                 ('no_tv', None)):
        conv[k] = src(f'1d.fixed.{k}', it, TV1, f'{T}/dF_vs_x0/{k}', 'kEUR', 1, e,
                      label=f'dF(n5 - x0) at fixed (convention-(i)) dispatch, convention {k}')
    C2 = '/phases/2x/comparisons'
    for k in ('ii_min', 'iii_remaining_life', 'v_remaining_life_plus_converter', 'no_tv'):
        row = get(read_json(TV2), f'{C2}/{k}[65]')
        check(f'1d: tv_repricing_v2 {k}[65] is x0 against ref n5_y2030_p1_e4 at its fixed dF',
              row['ref'] == 'n5_y2030_p1_e4' and row['lo'] == -conv[k], [row['ref'], row['lo'], -conv[k]])
    src('1d.fixed.ii_min.upper_saving', it, TV2, f'{C2}/ii_min[65]/hi', 'kEUR', 1, '388.7',
        label='(ii) fixed-dispatch bracket, larger saving end (one-sided)')
    src('1d.fixed.ii_min.lower_saving', it, TV2, f'{C2}/ii_min[65]/lo', 'kEUR', 1, '284.5',
        label='(ii) fixed-dispatch bracket, smaller saving end (= the fixed-dispatch value)')
    src('1d.fixed.v.upper_saving', it, TV2, f'{C2}/v_remaining_life_plus_converter[65]/hi', 'kEUR', 1)
    nt_re = src('1d.reopt.no_tv', it, RUN1SUP, '/notv_vs_x0/dF_noTV_vs_x0', 'kEUR', 1, '-131.8',
                label='no terminal credit, re-optimised (TV out of the ESSO objective, run 1)')
    r3 = der('1d.reopt.iii', it, nt_re + (conv['iii_remaining_life'] - conv['no_tv']),
             'dF_noTV_reopt + (dF_iii_fixed - dF_noTV_fixed)', ['1d.reopt.no_tv', '1d.fixed.iii_remaining_life',
                                                                 '1d.fixed.no_tv'], 'kEUR', 1, '-338.1')
    r5 = der('1d.reopt.v', it, nt_re + (conv['v_remaining_life_plus_converter'] - conv['no_tv']),
             'dF_noTV_reopt + (dF_v_fixed - dF_noTV_fixed)', ['1d.reopt.no_tv',
                                                             '1d.fixed.v_remaining_life_plus_converter',
                                                             '1d.fixed.no_tv'], 'kEUR', 1, '-390.1')
    cross_v5('1d.reopt.iii', r3, 'T5.n5x0.reopt.iii_remaining_life')
    cross_v5('1d.reopt.v', r5, 'T5.n5x0.reopt.v_remaining_life_plus_converter')
    cross_v5('1d.reopt.no_tv', nt_re, 'T5.n5x0.reopt.no_tv')
    shown = {'(ii) lower': -conv['ii_min'], '(ii) upper': get(read_json(TV2), f'{C2}/ii_min[65]/hi'),
             '(iii) reopt': -r3, '(iv) exact': -conv['iv_product_plus_converter'], '(v) reopt': -r5}
    lo_k = min(shown, key=shown.get)
    hi_k = max(shown, key=shown.get)
    der('1d.range_ii_v.min_saving', it, shown[lo_k], f'min over the Table-5 values (ii)-(v) of the saving; endpoint = '
        f'{lo_k}', ['1d.fixed.ii_min', '1d.fixed.ii_min.upper_saving', '1d.reopt.iii',
                    '1d.fixed.iv_product_plus_converter', '1d.reopt.v'], 'kEUR', 1, '234.5', label=lo_k)
    der('1d.range_ii_v.max_saving', it, shown[hi_k], f'max over the Table-5 values (ii)-(v) of the saving; endpoint = '
        f'{hi_k}', ['1d.fixed.ii_min', '1d.fixed.ii_min.upper_saving', '1d.reopt.iii',
                    '1d.fixed.iv_product_plus_converter', '1d.reopt.v'], 'kEUR', 1, '390.1', label=hi_k)
    check('1d: range endpoints are (iv) exact (min) and (v) re-optimised (max)',
          lo_k == '(iv) exact' and hi_k == '(v) reopt', [lo_k, hi_k])
    fact_text('1d.table5.main_tex', it, 'Table 5 (main.tex c47475d) prints (i) -182.4, (ii) -388.7 to -284.5^a, '
              '(iii) -338.1, (iv) -234.5, (v) -390.1, no credit -131.8 (k EUR, 1 MVA - no storage): (iii), (v) and '
              'no-credit are the re-optimised values, (ii) the fixed-dispatch bracket, (i) and (iv) exact.',
              [(MAIN_TEX, 1488, '& $-182.4$ & $+2.7$'), (MAIN_TEX, 1490, '& $-388.7$ to $-284.5^{\\text{a}}$'),
               (MAIN_TEX, 1492, '& $-338.1$ & $+3.5$'), (MAIN_TEX, 1494, '& $-234.5$ & $-10.3^{\\text{b}}$'),
               (MAIN_TEX, 1496, '& $-390.1$ & $-9.5^{\\text{b}}$'), (MAIN_TEX, 1498, '& $-131.8$ & $+3.5$')])


# ---- item 2 ------------------------------------------------------------------------------------------------------------
COMP = ('generation_cost', 'flexibility_cost_internal', 'load_curtailment_cost', 'res_curtailment_penalty',
        'ess_usage_cost', 'detector_penalty_total')


def closure(model, x0_dir, xn_dir, tv_src, i_src, f_x0, f_xn, expect):
    it = '2'
    p = f'2.{model}'
    lv = {}
    for tag, d in (('x0', x0_dir), ('n5', xn_dir)):
        for k in COMP:
            lv[(tag, k)] = src(f'{p}.{tag}.{k}', it, f'{d}/{CL}', f'/totals_weighted/{k}', 'kEUR', 1)
    dn = der(f'{p}.avoided_DN', it, lv[('x0', 'flexibility_cost_internal')] - lv[('n5', 'flexibility_cost_internal')],
             'flexibility_cost_internal(x0) - flexibility_cost_internal(n5)',
             [f'{p}.x0.flexibility_cost_internal', f'{p}.n5.flexibility_cost_internal'], 'kEUR', 1, expect['dn'])
    tn = der(f'{p}.avoided_TN', it, lv[('x0', 'generation_cost')] - lv[('n5', 'generation_cost')],
             'generation_cost(x0) - generation_cost(n5)', [f'{p}.x0.generation_cost', f'{p}.n5.generation_cost'],
             'kEUR', 1, expect['tn'])
    pen = der(f'{p}.avoided_penalty', it, lv[('x0', 'detector_penalty_total')] - lv[('n5', 'detector_penalty_total')],
              'detector_penalty_total(x0) - detector_penalty_total(n5)  (slack penalties)',
              [f'{p}.x0.detector_penalty_total', f'{p}.n5.detector_penalty_total'], 'EUR', 2)
    others = sum(abs(lv[(t, k)]) for t in ('x0', 'n5') for k in ('load_curtailment_cost', 'res_curtailment_penalty',
                                                                   'ess_usage_cost'))
    check(f'2 {model}: load curtailment, RES curtailment penalty and ESS usage are zero in both', others == 0.0, others)
    tv = src(f'{p}.credit', it, *tv_src, 'kEUR', 1, expect['tv'])
    inv = src(f'{p}.I', it, *i_src, 'kEUR', 1, '944.7')
    net = der(f'{p}.net_saving', it, f_x0 - f_xn, 'F(x0) - F(n5)', [f'{p}.F.x0', f'{p}.F.n5'], 'kEUR', 1,
              expect['net'])
    clo = der(f'{p}.closure', it, dn + tn + tv - inv, 'avoided_DN + avoided_TN + credit - I',
              [f'{p}.avoided_DN', f'{p}.avoided_TN', f'{p}.credit', f'{p}.I'], 'kEUR', 1)
    res = der(f'{p}.closure_residual', it, net - clo, 'net_saving - closure', [f'{p}.net_saving', f'{p}.closure'],
              'EUR', 2)
    der(f'{p}.closure_residual_minus_avoided_penalty', it, net - clo - pen, 'closure_residual - avoided_penalty',
        [f'{p}.closure_residual', f'{p}.avoided_penalty'], 'EUR', 6)
    check(f'2 {model}: closure residual equals the slack-penalty change to < 0.01 EUR', abs(res - pen) < 0.01,
          [res, pen])
    rounded_sum = sum(float(disp(v, 1e3, 1).replace(',', '')) * s for v, s in ((dn, 1), (tn, 1), (tv, 1), (inv, -1)))
    der(f'{p}.closure_of_displayed_components', it, rounded_sum * 1e3,
        'display(avoided_DN) + display(avoided_TN) + display(credit) - display(I), each rounded to 0.1 k EUR first',
        [f'{p}.avoided_DN', f'{p}.avoided_TN', f'{p}.credit', f'{p}.I'], 'kEUR', 1,
        note='compare with display(net_saving); a 0.1 k EUR gap is rounding plus the slack-penalty residual')
    return inv


def item2():
    it = '2'
    fx = src('2.SP.F.x0', it, SP_X0_EVAL, '/F_identity/F_K', 'kEUR', 1)
    fn = src('2.SP.F.n5', it, SP_N5_EVAL, '/F_identity/F_K', 'kEUR', 1)
    g0 = src('2.SP.gross.x0', it, SP_X0_EVAL, '/F_identity/gross_K', 'kEUR', 1)
    gn = src('2.SP.gross.n5', it, SP_N5_EVAL, '/F_identity/gross_K', 'kEUR', 1)
    src('2.SP.breakdown_objective_convention', it, SP_N5_EVAL, '/F_identity/breakdown_objective_convention', 'count')
    i_sp = closure('SP', SP_X0_DIR, SP_N5_DIR, (SP_N5_EVAL, '/F_identity/TV_K'), (SP_N5_EVAL, '/F_identity/I'), fx, fn,
                   {'dn': '782.6', 'tn': '280.6', 'tv': '44.4', 'net': '163.0'})
    f0 = src('2.EV.F.x0', it, f'{EV_X0_1}/{CB}', '/total_planning_cost_eur', 'kEUR', 1)
    f5 = src('2.EV.F.n5', it, f'{EV_N5_1}/{CB}', '/total_planning_cost_eur', 'kEUR', 1)
    i_ev = closure('EV', EV_X0_1, EV_N5_1, (f'{EV_N5_1}/{CB}', '/terminal_value_credit_eur'),
                   (f'{EV_N5_1}/{CB}', '/investment_cost_eur'), f0, f5,
                   {'dn': '845.4', 'tn': '230.6', 'tv': '51.1', 'net': '182.4'})
    i_sp_cb = src('2.SP.I.cost_breakdown', it, f'{SP_N5_DIR}/{CB}', '/investment_cost_eur', 'kEUR', 1)
    i_v5 = tables_v5_cell('T2.I.n5_y2030_p1_e4')['value']
    check('2: I(n5) bitwise identical in EV and SP (EV cost breakdown, SP F_identity, SP cost breakdown, tables v5)',
          float(i_sp).hex() == float(i_ev).hex() == float(i_sp_cb).hex() == float(i_v5).hex(),
          [float(i_ev).hex(), float(i_sp).hex(), float(i_sp_cb).hex(), float(i_v5).hex()])
    # gross identity: gross == sum of the six components (both models, both plans)
    for model, pairs in (('SP', (('x0', SP_X0_DIR, g0), ('n5', SP_N5_DIR, gn))),
                         ('EV', (('x0', EV_X0_1, None), ('n5', EV_N5_1, None)))):
        for tag, d, g in pairs:
            if g is None:
                g = get(read_json(f'{d}/{CB}'), '/gross_operational_cost_eur')
            s = sum(get(read_json(f'{d}/{CL}'), f'/totals_weighted/{k}') for k in COMP)
            der(f'2.{model}.{tag}.gross_minus_component_sum', it, g - s,
                'gross (F_identity gross_K or cost-breakdown gross) - sum of the six totals_weighted components',
                [f'{d}/{CL}', 'gross'], 'EUR', 6)
    fact_text('2.SP.settlement_excluded_and_alpha0', it,
              'SP evaluation: F identity convention settlement_excluded_in_full; per-scenario interface coupling on '
              '(frozen sp2x spec v2); deviation premium alpha 0 and row 18 wired in no DSO block (evaluation record).',
              [(SP_N5_EVAL, None, ('/F_identity/breakdown_objective_convention/gross_operational_cost',
                                   "production _get_operational_recourse_components gross_operational_cost, q_convention "
                                   "'settlement_excluded_in_full'")),
               (SP_SPEC, None, ('/options_common/interface_coupling/per_scenario_interface_coupling', True)),
               (f'{SP_N5_DIR}/{ER}', None, ('/multiscenario_terminal/alpha_in_force', 0.0)),
               (f'{SP_N5_DIR}/{ER}', None, ('/multiscenario_terminal/n_dso_blocks_row18_wired', 0))])


# ---- item 3 ------------------------------------------------------------------------------------------------------------
def item3():
    it = '3'
    UB = 'uncoordinated_benchmark.py'
    SRP = 'shared_resources_planning.py'
    MCH = 'model_construction_helpers.py'
    for p in (UB, SRP, MCH, 'p515_s44_campaign_harness.py'):
        text_lines(p)
        check(f'3: {p} working tree equals HEAD (citations are HEAD lines)', equals_head(p))
    W = f'{W101_DIR}/{ER}'
    fact_text('3.F1.scenario_set', it,
              'Section 2 evaluates a plan over Omega = Omega_M x Omega_O and selects with an expected-profile model; the '
              'benchmark is SRP1, one market and one operation scenario (draw 0 of the 3x3 set), and its code refuses '
              'more than one scenario.',
              [(MAIN_TEX, 523, r'where $\Omega=\Omega_M\times\Omega_O$ is the scenario set'),
               (MAIN_TEX, 992, 'the search uses an expected-profile model'),
               (MAIN_TEX, 1239, 'for a single scenario realization at half the base prices'),
               (UB, 76, 'Single-scenario only (SRP1).'), (UB, 264, 'def require_single_scenario(planning_problem):'),
               (BENCH, None, ('/instance/problem', 'SRP1')),
               (BUILD_INSTANCES, None, ('/gates/a_prefix/checksum_point/holds', True))])
    fact_text('3.F2.price_level', it,
              'Benchmark prices are the data-based flexibility prices (old 1.0 = new 0.5x, "half the base prices"): the '
              'W101 coordinated record carries no flex_price_multiplier key and no S56 option, while every S56 record at '
              'new 1x carries multiplier 2.0 applied in the child.',
              [(MAIN_TEX, 1239, 'at half the base prices'), (MAIN_TEX, 1556, 'at half the base prices'),
               (f'{EV_X0_1}/{ER}', None, ('/flex_price_multiplier', 2.0))],
              value={'w101_has_flex_price_multiplier': 'flex_price_multiplier' in read_json(W),
                     'w101_has_s56_keys': sorted(k for k in read_json(W) if k.startswith('s56_'))})
    check('3.F2: W101 record has no flex_price_multiplier and no s56_* key',
          'flex_price_multiplier' not in read_json(W) and not any(k.startswith('s56_') for k in read_json(W)))
    fact_text('3.F3.no_storage', it,
              'The benchmark is evaluated without shared storage (x = 0 in 2025, all nodes [0, 0]); hence no '
              'investment, no terminal credit and no storage schedules; Section 2 plans carry storage and the credit '
              'C^Salvage, which is also in the shared-ESS agent objective.',
              [(BENCH, None, ('/instance/canonical_candidate', {'investment_year': 2025, 'nodes': {
                  '5': [0.0, 0.0], '7': [0.0, 0.0], '9': [0.0, 0.0]}})),
               (W, None, ('/recourse_components/terminal_salvage_value', 0.0)),
               (MAIN_TEX, 599, r'F(\boldsymbol{x})=I(\boldsymbol{x})+Q(\boldsymbol{x})-C^{\text{Salvage}}(\boldsymbol{x})'),
               (MAIN_TEX, 525, 'this credit is included in the objective of the shared ESS agent')])
    fact_text('3.F4.coupling', it,
              'Section 2 couples interface voltages and exchanges in every scenario with expected exchanges as '
              'commitments; with one scenario the deviations vanish, and production activates the per-scenario '
              'coupling only when a block has more than one scenario (max(counts) > 1); the benchmark adds the '
              'commitment terms with premium alpha 0 ("At one scenario nothing is wired").',
              [(MAIN_TEX, 712, 'coupled between the TN and DN models in every scenario'),
               (MAIN_TEX, 1698, 'With a single scenario, the deviations vanish'),
               (MAIN_TEX, 1863, 'With a single scenario, the deviations are zero'),
               (SRP, 4406, 'def _per_scenario_interface_coupling_active(planning_problem):'),
               (SRP, 4412, 'return max(counts) > 1'),
               (UB, 388, 'At one scenario nothing is wired.'),
               (UB, 389, 'add_scenario_commitment_terms(block, network, distribution_network.params, premium_alpha=0.0)')])
    fact_text('3.F5.static_arrangements', it,
              'The two static arrangements are benchmark-only constructions absent from Section 2: DSO models built '
              'without the initialisation solve and without update_distribution_models_to_admm (no consensus terms); '
              'PASSIVE: settlement weight 0, all flexibility fixed at 0, curtailment tie-breaker 1 EUR/MWh in the '
              'decision (0 in the evaluation); PRICE-TAKER: production local pricing (settlement weight 1); the TSO arm '
              'has interface P and Q fixed to the DSO schedule; a no-reverse-flow row pg_adn >= 0 on the DSO arm.',
              [(UB, 18, 'WITHOUT its initialisation solve and WITHOUT'),
               (UB, 21, '- PASSIVE: build-default pricing (interface settlement weight 0'),
               (UB, 22, 'FIXED AT 0.0'),
               (UB, 26, '- PRICE-TAKER: production'),
               (UB, 27, '1: the DSO pays pi_t for its interface energy'),
               (UB, 36, "'fixed_interface' (THE ARM): interface P and Q fixed to the DSO arm's schedule"),
               (UB, 212, "NO_REVERSE_FLOW_ROW = 'uncoord_no_reverse_flow'"),
               (BENCH, None, ('/tie_breaker/decision/passive_dso', 1.0)),
               (BENCH, None, ('/tie_breaker/evaluation', 0.0)),
               (MAIN_TEX, 1240, 'passive DN operation, which minimizes renewable curtailment without using flexibility'),
               (MAIN_TEX, 1241, 'DN active-power imports are nonnegative and the DN interface schedules are fixed')])
    fact_text('3.F6.coordinated_row_reverse_flow', it,
              'The Coordinated row of Table tab:res_benchmark (653,873.7 k EUR) is the settled cycle-181 cell WITHOUT the '
              'import condition (reverse flow allowed): 4 reverse-flow interface-hours at node 7 are recorded in it; '
              'the NRF condition is imposed on the static arms only.',
              [(BENCH, None, ('/coordinated/q', 653873702.1876609)),
               (BENCH, None, ('/coordinated_reverse_flow_count/per_node/7/strict/count', 4)),
               (BENCH, None, ('/claim/reverse_flow_caveat', 'the coordinated solution has reverse-flow interface-hours '
                                                             '(see coordinated_reverse_flow_count): part of the measured '
                                                             'benefit is the value of allowing reverse flow')),
               (MAIN_TEX, 1241, 'for reference, coordinated operation is also evaluated under the same import condition')])
    fact_text('3.F7.objective_convention', it,
              'Both use the settlement-excluded gross operating cost (transfers excluded); the benchmark Q has no '
              'investment and no credit, Section 2 uses F = I + Q - C^Salvage.',
              [(BENCH, None, ('/objective_convention', get(read_json(BENCH), '/objective_convention'))),
               (MAIN_TEX, 1787, 'are transfers between operators and are excluded from the system cost'),
               (MAIN_TEX, 1793, 'Penalties on storage energy-closure and network-feasibility slacks are included'),
               (MAIN_TEX, 1795, 'Renewable curtailment carries no explicit cost')])
    check('3.F7: benchmark objective convention says settlement excluded',
          'settlement EXCLUDED' in get(read_json(BENCH), '/objective_convention')
          or 'settlement excluded' in get(read_json(BENCH), '/objective_convention'))
    fact_text('3.F8.depth', it,
              'Depth: the coordinated benchmark cell is certified at cycle 181 by the S53 settling criterion (cap 232); '
              'Section 2 comparisons are 300-cycle evaluations; the static arms are not ADMM runs (min over three '
              'solver starts, phase C sequential pass).',
              [(W, None, ('/certification_cycle', 181)),
               (BENCH, None, ('/coordinated_cell/certification_cycle', 181)),
               (MAIN_TEX, 1235, 'based on evaluations with 300 coordination cycles'),
               (MAIN_TEX, 1242, 'The costs of the static arrangements are the minima over three solver starts'),
               (BENCH, None, ('/per_arm_nrf/passive/arm_cost_source_by_start/perturbed', 'phase_C_sequential_pass'))])
    fact_text('3.F9.code_version', it,
              'Code version: the benchmark was produced at git 5d923082 (report_v3) on the W101 cell frozen at 4ca1573d; '
              'S56 evaluations at 06fa2cad (pilot). The production changes in between are option-controlled (per-scenario '
              'coupling, Q convention under coupling, cohort formulation, ESSO slack penalty key, salvage in the ESSO '
              'objective, NRF option), default off -- see commit list in the report (not re-verified here).',
              [(BENCH, None, ('/git_head', get(read_json(BENCH), '/git_head'))),
               (W101_SPEC, None, ('/git_head', get(read_json(W101_SPEC), '/git_head'))),
               (PILOT_CAMPAIGN_SPEC, None, ('/git_head', get(read_json(PILOT_CAMPAIGN_SPEC), '/git_head')))],
              value={'bench_git_head': get(read_json(BENCH), '/git_head'),
                     'w101_spec_git_head': get(read_json(W101_SPEC), '/git_head'),
                     's56_pilot_spec_git_head': get(read_json(PILOT_CAMPAIGN_SPEC), '/git_head')})
    fact_text('3.F10.storage_agent_options', it,
              'The S56 shared-ESS options (cohort formulation independent_units_all_node_years, terminal value in the '
              'ESSO objective, ESSO slack penalty 1e4) are set in every S56 record and absent from the benchmark cell.',
              [(f'{EV_X0_1}/{ER}', None, ('/s56_cohort_formulation', 'independent_units_all_node_years')),
               (f'{EV_X0_1}/{ER}', None, ('/s56_terminal_value_in_objective', True))])
    fact_text('3.F11.anderson', it,
              'Anderson acceleration (memory 5) is effective in the W101 benchmark cell, the S56 EV pilot x0 and the SP '
              'x0 records alike.',
              [(W, None, ('/anderson_acceleration_effective_in_child/enabled', True)),
               (f'{EV_X0_1}/{ER}', None, ('/anderson_acceleration_effective_in_child/enabled', True)),
               (f'{SP_X0_DIR}/{ER}', None, ('/anderson_acceleration_effective_in_child/enabled', True))])
    fact_text('3.F12.flex_pricing_term', it,
              'The flexibility cost term is the same in both (production flexibility_cost: c_flex[p] x baseMVA x '
              '(flex_p_down + flex_q_down), TSO ADN-interface loads skipped); the S56 multiplier scales only the DSO '
              'cost_flex arrays.',
              [(MCH, 2132, 'def flexibility_cost(model, network, s_m, s_o, params):'),
               (MCH, 2135, 'c_flex = network.cost_flex[s_m]'),
               (MCH, 2146, 'if load_is_tso_adn_interface(network, load):'),
               (MCH, 2149, 'flex_cost += c_flex[p] * network.baseMVA * ('),
               (MCH, 2150, 'model.flex_p_down[c, s_m, s_o, p] + model.flex_q_down[c, s_m, s_o, p]'),
               (MAIN_TEX, 1217, 'The multipliers scale the prices of downward active and reactive flexibility')])


# ---- item 4 ------------------------------------------------------------------------------------------------------------
def eval_records_114():
    acc1 = read_json(ACC1)
    recs = []
    for fid in acc1['item9_totals']['families']:
        for e in acc1['families'][fid]['evals']:
            recs.append((fid, e['evaluation_record']))
    for root in ('t5fill_1x_v1', 't5fill_2x_v1'):
        for p in sorted(glob.glob(os.path.join(REPO, S56, root, 'launches', '*', 'evals', '*', ER))):
            recs.append((root, os.path.relpath(p, REPO)))
    return recs


def item4():
    it = '4'
    recs = eval_records_114()
    n_t5 = sum(1 for f, _ in recs if f.startswith('t5fill'))
    check('4: 110 S56 records (ms_accounting v1) + 4 Table-5 completion records', len(recs) == 114 and n_t5 == 4,
          [len(recs), n_t5])
    table = []
    for fam, path in recs:
        r = read_json(path)
        m = r.get('flex_price_multiplier')
        app = r.get('flex_price_applied_in_child')
        term = r.get('flex_price_readback_terminal')
        row = {'family': fam, 'record': path, 'sha256': sha_of(path), 'flex_price_multiplier': m,
               'candidate_label': r.get('candidate_label')}
        if app is not None:
            rb = app.get('readback_pre_run', {})
            blocks = sorted(rb.get('per_block', {}))
            row.update({'applied_checks_all_true': all(v is True for v in app.get('checks', {}).values()),
                        'pre_run_n_blocks': rb.get('n_blocks'), 'pre_run_n_flex_coefficients': rb.get('n_flex_coefficients'),
                        'pre_run_n_bitwise_exact': rb.get('n_bitwise_exact'),
                        'years': sorted({b.split('|')[2] for b in blocks}),
                        'seasons': sorted({b.split('|')[3] for b in blocks}),
                        'dso_nodes': sorted({b.split('|')[1] for b in blocks})})
        if term is not None:
            row.update({'terminal_all_match': term.get('all_match'), 'terminal_n_coefficients': term.get('n_coefficients'),
                        'terminal_n_bitwise_equal_m_times_original': term.get('n_bitwise_equal_m_times_original'),
                        'terminal_multiplier': term.get('flex_price_multiplier'),
                        'terminal_n_bitwise_equal_applied_closed_form': term.get('n_bitwise_equal_applied_closed_form'),
                        'terminal_max_rel_dev_vs_m_times_original': term.get('max_rel_dev_vs_m_times_original'),
                        'terminal_rel_tol': term.get('rel_tol'),
                        'terminal_tso_arrays_still_planning_arrays': term.get('tso_arrays_still_the_planning_arrays')})
        table.append(row)
    by = collections.Counter((r['family'], r['flex_price_multiplier']) for r in table)
    at1x = [r for r in table if r['flex_price_multiplier'] == 2.0]
    ok_1x = [r for r in at1x if r.get('applied_checks_all_true') and r.get('pre_run_n_blocks') == 36
             and r.get('pre_run_n_bitwise_exact') == r.get('pre_run_n_flex_coefficients')
             and r.get('terminal_all_match') is True
             and r.get('terminal_n_bitwise_equal_m_times_original') == r.get('terminal_n_coefficients')
             and r.get('years') == ['2025', '2030', '2035'] and r.get('seasons') == ['Autumn', 'Spring', 'Summer', 'Winter']
             and r.get('dso_nodes') == ['5', '7', '9']]
    missing = [r['record'] for r in table if r.get('applied_checks_all_true') is None or r.get('terminal_all_match') is None]
    der('4.n_records_at_new1x', it, len(at1x), 'count of the 114 records with flex_price_multiplier == 2.0',
        [ACC1, ACC2], 'count')
    der('4.n_records_at_new1x_every_dso_coefficient_2x_bitwise', it, len(ok_1x),
        'count with: applied checks all true; 36 DSO blocks (nodes 5/7/9 x 2025/2030/2035 x 4 seasons); pre-run '
        'n_bitwise_exact == n_flex_coefficients; terminal all_match and n_bitwise_equal_m_times_original == '
        'n_coefficients', ['per-record evaluation_record.json'], 'count')
    ok_all = [r for r in table if r.get('applied_checks_all_true') and r.get('pre_run_n_blocks') == 36
              and r.get('terminal_all_match') is True and r.get('terminal_multiplier') == r['flex_price_multiplier']
              and (r['flex_price_multiplier'] not in (1.0, 2.0) or (
                  r.get('pre_run_n_bitwise_exact') == r.get('pre_run_n_flex_coefficients')
                  and r.get('terminal_n_bitwise_equal_m_times_original') == r.get('terminal_n_coefficients')))]
    der('4.n_records_all_levels_readback_match', it, len(ok_all),
        'count of the 114 records passing: applied checks all true; 36 DSO blocks; terminal all_match (rel_tol as '
        'recorded) at terminal multiplier == record multiplier; and, for m in {1.0, 2.0} (exact in binary), every '
        'coefficient bitwise m x original pre-run and terminal', ['per-record evaluation_record.json'], 'count')
    check('4: all 114 records verify the applied multiplier (bitwise for m = 1.0 / 2.0, within the recorded rel_tol '
          'otherwise)', len(ok_all) == len(table), [r['record'] for r in table if r not in ok_all])
    nb = sorted({(r['flex_price_multiplier'], r.get('terminal_n_bitwise_equal_m_times_original'),
                  r.get('terminal_n_bitwise_equal_applied_closed_form'), r.get('terminal_max_rel_dev_vs_m_times_original'))
                 for r in table if r['flex_price_multiplier'] not in (1.0, 2.0)}, key=str)
    der('4.non_binary_multipliers_bitwise_counts', it, [list(x) for x in nb],
        '(m, n_bitwise_equal_m_times_original, n_bitwise_equal_applied_closed_form, max_rel_dev_vs_m_times_original) '
        'for the m = 1.5 / 3.0 records (55,296 coefficients each)', ['ladder records'], 'count')
    check('4: every new-1x record verifies the 2x scaling bitwise in every DSO block, pre-run and terminal',
          len(ok_1x) == len(at1x) and len(at1x) > 0, [r['record'] for r in at1x if r not in ok_1x])
    sp = [r for r in at1x if r['family'] == 'sp_2x']
    der('4.SP.coefficients_per_record', it, sorted({r.get('terminal_n_coefficients') for r in sp}),
        'terminal readback n_coefficients of the SP records (= 9 scenarios x EV count)', ['sp_2x records'], 'count')
    ev_n = sorted({r.get('terminal_n_coefficients') for r in at1x if r['family'] != 'sp_2x'})
    der('4.EV.coefficients_per_record', it, ev_n, 'terminal readback n_coefficients of the EV records at new 1x',
        ['EV records'], 'count')
    check('4: SP readback covers 9 x the EV coefficient count (every market x operation scenario)',
          len(ev_n) == 1 and {r.get('terminal_n_coefficients') for r in sp} == {9 * ev_n[0]}, [ev_n, sp and
                                                                                             sp[0].get('terminal_n_coefficients')])
    FACTS.append({'id': '4.multiplier_by_family', 'item': it, 'kind': 'table',
                  'value': [{'family': f, 'flex_price_multiplier': m, 'n': n} for (f, m), n in sorted(
                      by.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))],
                  'records_without_readback': missing, 'per_record': table, 'check': 'n/a'})
    FACT_IDS.add('4.multiplier_by_family')
    fact_text('4.mechanism', it,
              'Mechanism: the multiplier m is applied in the child by p515_s44_campaign_harness.apply_flex_price_'
              'multiplier, which replaces every DSO network[year][day].cost_flex with a new array m x original (TSO '
              'arrays and planning.cost_flex untouched); mch.flexibility_cost prices flex_p_down and flex_q_down at '
              'that c_flex. The original arrays are production market scenarios: three synthetic profiles drawn per '
              'year and season from 100 Gaussian-copula/KDE samples of the workbook base profiles, times the growth '
              'factor (1.02)^(y-2025); the EV instance uses their probability-weighted mean.',
              [('p515_s44_campaign_harness.py', 5178, 'def apply_flex_price_multiplier(planning, m):'),
               ('p515_s44_campaign_harness.py', 5199, 'tso_arrays = {(y, d): tso.network[y][d].cost_flex'),
               ('p515_s44_campaign_harness.py', 5226, 'scaled = _scaled_cost_flex(orig, m)'),
               ('p515_s44_campaign_harness.py', 396, "FLEX_PRICE_VARS = ('flex_p_down', 'flex_q_down')"),
               ('shared_resources_planning.py', 9922, 'flexibility_growth_cumul = (1 + flexibility_growth_factor) ** (year - initial_year)'),
               ('shared_resources_planning.py', 9928, "flexibility_selected_profiles = synthetic_profiles['flexibility'][day].sample("),
               ('shared_resources_planning.py', 9936, 'planning_problem.cost_flex[year][day] = np.array(flexibility_selected_profiles * flexibility_growth_cumul)'),
               ('shared_resources_planning.py', 9950, 'def _generate_market_price_scenarios(base_profiles, n_samples=100, bandwidth=0.10'),
               ('shared_resources_planning.py', 9722, 'distribution_network.network[year][day].cost_flex = planning_problem.cost_flex[year][day]')])
    # workbook
    raw = read_bytes(MARKET_XLSX)
    wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    sheets = {}
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        sheets[ws.title] = rows
    flex = sheets.get('Flexibility')
    growth = sheets.get('Growth Factors')
    zx = zipfile.ZipFile(io.BytesIO(raw))
    core = zx.read('docProps/core.xml').decode('utf-8') if 'docProps/core.xml' in zx.namelist() else ''
    core_fields = sorted(set(re.findall(r'<(?:dc|cp|dcterms):(\w+)', core)))
    attest_in_xlsx = [n for n in zx.namelist() if n.endswith('.xml') and b'attest' in zx.read(n).lower()]
    FACTS.append({'id': '4.workbook', 'item': it, 'kind': 'source_summary',
                  'value': {'sheets': {k: [len(v), max((len(r) for r in v), default=0)] for k, v in sheets.items()},
                            'flexibility_header': flex[0] if flex else None, 'growth_rows': growth,
                            'docProps_core_fields_present': core_fields,
                            'xml_parts_mentioning_attest': attest_in_xlsx},
                  'source': {'path': MARKET_XLSX, 'sha256': sha_of(MARKET_XLSX)}, 'check': 'n/a',
                  'note': 'creator value deliberately not copied; the check is whether any part names a source'})
    FACT_IDS.add('4.workbook')
    check('4: workbook contains no part mentioning ATTEST', not attest_in_xlsx, attest_in_xlsx)
    # supplement v7 S1 CSVs vs EV arrays vs workbook base profiles
    zb = read_bytes(SUPP_ZIP)
    zs = zipfile.ZipFile(io.BytesIO(zb))
    scen = list(csv.DictReader(io.TextIOWrapper(zs.open('S1_market_scenarios.csv'), encoding='utf-8')))
    base = list(csv.DictReader(io.TextIOWrapper(zs.open('S1_market_base_profiles.csv'), encoding='utf-8')))
    H = [f'h{h:02d}' for h in range(24)]
    arrays = read_json(EV_PROFILES)['arrays']
    max_ev_diff = 0.0
    max_mean_diff = 0.0
    per_ys = []
    g = 0.02
    for y in ('2025', '2030', '2035'):
        for d in ('Spring', 'Summer', 'Autumn', 'Winter'):
            rows = [r for r in scen if r['year'] == y and r['season'] == d and r['price'] == 'flexibility']
            sc = [r for r in rows if r['profile'].startswith('scenario_')]
            ex = [r for r in rows if r['profile'] == 'expected'][0]
            ev = arrays[f'market|flex|{y}|{d}']
            ev_flat = ev[0] if isinstance(ev[0], list) else ev
            max_ev_diff = max(max_ev_diff, max(abs(float(ex[h]) - float(ev_flat[i])) for i, h in enumerate(H)))
            mean = [sum(float(r['probability']) * float(r[h]) for r in sc) for h in H]
            max_mean_diff = max(max_mean_diff, max(abs(mean[i] - float(ex[h])) / abs(float(ex[h])) for i, h in enumerate(H)))
            bp = [r for r in base if r['price'] == 'flexibility' and r['season'] == d]
            gf = (1 + g) ** (int(y) - 2025)
            devs = []
            for r in sc:
                best = min(max(abs(float(r[h]) - float(b[h]) * gf) / (float(b[h]) * gf) for h in H) for b in bp)
                devs.append(best)
            per_ys.append({'year': y, 'season': d, 'n_scenarios': len(sc), 'probabilities': [float(r['probability'])
                                                                                            for r in sc],
                           'max_rel_dev_scenario_vs_nearest_base_x_growth': devs})
    all_devs = [v for r in per_ys for v in r['max_rel_dev_scenario_vs_nearest_base_x_growth']]
    der('4.S1.expected_vs_EV_arrays.max_abs_diff', it, max_ev_diff,
        'max |S1 expected flexibility row - EV profiles arrays market|flex|y|d| over 12 year-seasons x 24 h',
        [SUPP_ZIP + ':S1_market_scenarios.csv', EV_PROFILES], 'EUR', 12)
    der('4.S1.weighted_mean_vs_expected.max_rel_diff', it, max_mean_diff,
        'max |sum_s w_s scenario_s - expected| / expected', [SUPP_ZIP + ':S1_market_scenarios.csv'], 'ratio', 15)
    der('4.S1.scenario_vs_base_x_growth.min_of_max_rel_dev', it, min(all_devs),
        'min over the 36 scenario rows of [min over the 3 base profiles of max_h |row - base x 1.02^(y-2025)| / '
        '(base x growth)]', [SUPP_ZIP + ':S1_market_scenarios.csv', SUPP_ZIP + ':S1_market_base_profiles.csv'], 'pct', 1)
    der('4.S1.scenario_vs_base_x_growth.max_of_max_rel_dev', it, max(all_devs), 'max of the same', [
        SUPP_ZIP + ':S1_market_scenarios.csv'], 'pct', 1)
    FACTS.append({'id': '4.S1.per_year_season', 'item': it, 'kind': 'table', 'value': per_ys, 'check': 'n/a'})
    FACT_IDS.add('4.S1.per_year_season')
    check('4: S1 expected rows equal the EV arrays exactly', max_ev_diff == 0.0, max_ev_diff)
    # workbook base profiles equal S1 base profiles
    wb_flex = {}
    hdr = flex[0]
    for r in flex[1:]:
        rec = dict(zip(hdr, r))
        if rec.get('Season') is None:
            continue
        wb_flex[(str(rec.get('Season')), str(rec.get('Scenario')))] = [float(rec[h]) for h in range(24)] if 0 in rec \
            else None
    n_eq = 0
    for b in base:
        if b['price'] != 'flexibility':
            continue
        w = wb_flex.get((b['season'], b['base_profile']))
        if w is not None and all(abs(float(b[h]) - w[i]) == 0.0 for i, h in enumerate(H)):
            n_eq += 1
    der('4.S1.base_profiles_equal_workbook', it, n_eq,
        'count of the 12 S1 flexibility base-profile rows equal (exact) to workbook Flexibility rows (Season, Scenario)',
        [MARKET_XLSX, SUPP_ZIP + ':S1_market_base_profiles.csv'], 'count')
    check('4: the 12 S1 flexibility base profiles equal the workbook exactly', n_eq == 12, [n_eq, hdr])
    # ATTEST provenance search (tracked text files + main.tex c47475d)
    files = [p for p in git_out('ls-files').split('\n') if p and not p.startswith('data/')
             and os.path.splitext(p)[1].lower() in ('.md', '.tex', '.py', '.json', '.txt', '.bib', '.csv', '.log')]
    files += [p for p in git_out('ls-files', 'data/SRP1').split('\n') if p.endswith(('.json', '.md', '.txt', '.csv'))
              and os.path.getsize(os.path.join(REPO, p)) < 20_000_000]
    hits = {}
    for p in files:
        full = os.path.join(REPO, p)
        if not os.path.isfile(full):
            continue
        with open(full, 'rb') as fh:
            data = fh.read()
        if b'ATTEST' in data:
            hits[p] = [i + 1 for i, ln in enumerate(data.decode('utf-8', 'replace').splitlines()) if 'ATTEST' in ln]
    ms_hits = [i + 1 for i, ln in enumerate(main_tex_lines()) if 'ATTEST' in ln]
    FACTS.append({'id': '4.attest_search', 'item': it, 'kind': 'search',
                  'scope': 'git ls-files (HEAD index) outside data/ with extensions .md .tex .py .json .txt .bib .csv .log, '
                           'plus tracked data/SRP1 .json .md .txt .csv under 20 MB; plus main.tex at c47475d; plus every '
                           'XML part of the market workbook (case-insensitive there); case-SENSITIVE "ATTEST" in files (the lower-case '
                           'word matches "attestation" in unrelated records)',
                  'n_files_searched': len(files), 'hits': hits, 'main_tex_c47475d_lines': ms_hits, 'check': 'n/a'})
    FACT_IDS.add('4.attest_search')
    fact_text('4.manuscript_statements', it,
              'main.tex c47475d names ATTEST as the source of the flexibility-price profiles (l.1124, with the typo '
              '"are were") and calls the Subsection prices the base prices (1x) at l.1216; no line states that the base '
              'prices are twice the repository values.',
              [(MAIN_TEX, 1124, 'flexibility-price profiles are were obtained from the ATTEST project repository'),
               (MAIN_TEX, 1216, 'the flexibility prices of Subsection~\\ref{subsec:case_study_adns}, hereafter the base prices (1$\\times$)')],
              value={'lines_matching_twice_or_doubl_or_2times': [i + 1 for i, ln in enumerate(main_tex_lines()) if re.search(
                  r'twice|doubl|2\s*\$?\\times|two times', ln, re.I)]})


# ---- item 5 ------------------------------------------------------------------------------------------------------------
def item5():
    it = '5'
    fact_text('5.definition', it,
              'Staged pilot plan (pilot spec entry 2, role staged): increments [P MVA, E MWh] per node-year: node 5 2030 '
              '[0.5, 1.0]; node 7 2025 [0.25, 1.0] and 2030 [0.25, 0.5]; node 9 2035 [0.25, 0.5]; cumulative energy '
              'node 7 1.0 -> 1.5 MWh, node 5 1.0 MWh from 2030, node 9 0.5 MWh from 2035.',
              [(PILOT_SPEC, None, ('/entries[2]/role', 'staged')),
               (PILOT_SPEC, None, ('/entries[2]/options/s56_staged_investment',
                                   {'5': {'2030': [0.5, 1.0]}, '7': {'2025': [0.25, 1.0], '2030': [0.25, 0.5]},
                                    '9': {'2035': [0.25, 0.5]}})),
               (PILOT_SPEC, None, ('/staged_plan_label',
                                   'n5_y2030_p0.5_e1__n7_y2025_p0.25_e1__n7_y2030_p0.25_e0.5__n9_y2035_p0.25_e0.5')),
               (f'{STAGED_DIR}/{ER}', None, ('/candidate_canonical/nodes/7/2030', [0.25, 0.5])),
               (f'{STAGED_DIR}/{ER}', None, ('/s56_investment/cumulative_energy_mwh/7|2030', 1.5)),
               (MAIN_TEX, 2147, 'and one staged plan'),
               (MAIN_TEX, 2222, 'the reference investment and a staged pilot plan')])
    src('5.I.staged', it, f'{STAGED_DIR}/{CB}', '/investment_cost_eur', 'kEUR', 1)
    f1 = src('5.F.staged.new1x', it, f'{STAGED_DIR}/{CB}', '/total_planning_cost_eur', 'kEUR', 1)
    pool = get(read_json(PHASES['ev2x_phase_v3']), '/report/pool/members')
    m = [x for x in pool if x['name'] == 'pilot_staged'][0]
    check('5: staged F at new 1x equals the 1x pool member pilot_staged F_set (bitwise)', m['F_set'] == f1,
          [m['F_set'], f1])
    src('5.pool.new1x.runner_up_margin', it, PHASES['ev2x_phase_v3'], '/report/pool/runner_up/margin_eur', 'kEUR', 1)
    src('5.pool.new1x.runner_up_label', it, PHASES['ev2x_phase_v3'], '/report/pool/runner_up/label', 'count')
    f05 = src('5.F.staged.new0.5x', it, f'{STAGED_05_DIR}/{CB}', '/total_planning_cost_eur', 'kEUR', 1)
    pool05 = get(read_json(PHASES['ev1x_phase']), '/report/pool/members')
    m05 = [x for x in pool05 if x['name'] == 'pilot_staged'][0]
    check('5: staged F at new 0.5x equals the 0.5x pool member pilot_staged F_set (bitwise)', m05['F_set'] == f05,
          [m05['F_set'], f05])


# ---- item 6 ------------------------------------------------------------------------------------------------------------
LEVEL = {'ev2x_pilot': 'new1x', 'ev2x_phase_v2': 'new1x', 'ev2x_phase_v3': 'new1x', 'ev1x_phase': 'new0.5x',
         'ev1x_confirm': 'new0.5x'}


def item6():
    it = '6'
    acc1 = read_json(ACC1)
    fams = acc1['item9_totals']['families']
    tot_e = tot_l = 0
    tot_h = 0.0
    per_family = []
    for fid in fams:
        s = acc1['families'][fid]['summary']
        evs = acc1['families'][fid]['evals']
        keys = []
        for e in evs:
            r = read_json(e['evaluation_record'])
            keys.append(r.get('candidate_key'))
        per_family.append({'family': fid, 'level': LEVEL.get(fid, 'other'), 'n_launches': s['n_launches'],
                           'n_evaluations': s['n_evaluations_run'], 'launch_wall_h': s['launch_wall_h_sum'],
                           'depth': dict(collections.Counter(e.get('depth') for e in evs)),
                           'distinct_plans': len(set(keys)), 'candidate_keys': sorted(set(keys)),
                           'flex_price_multiplier': s.get('flex_price_multiplier')})
        tot_e += s['n_evaluations_run']
        tot_l += s['n_launches']
        tot_h += s['launch_wall_h_sum']
    t = acc1['item9_totals']
    check('6: family sums equal item9_totals (evaluations, launches, hours exact)',
          tot_e == t['n_evaluations_run'] and tot_l == t['n_launches'] and abs(tot_h - t['launch_wall_h_sum']) < 1e-9,
          [tot_e, tot_l, tot_h, t])
    src('6.B2.evaluations', it, ACC1, '/item9_totals/n_evaluations_run', 'count', expect='110')
    src('6.B2.runs', it, ACC1, '/item9_totals/n_launches', 'count', expect='30')
    src('6.B2.hours', it, ACC1, '/item9_totals/launch_wall_h_sum', 'h', 1, '106.6')
    src('6.B2.extra.evaluations', it, ACC2, '/blocks/c/totals/n_evaluations_run', 'count', expect='4')
    src('6.B2.extra.runs', it, ACC2, '/blocks/c/totals/n_launches', 'count', expect='2')
    src('6.B2.extra.hours', it, ACC2, '/blocks/c/totals/launch_wall_h_sum', 'h', 1, '4.4')
    src('6.B2.extra.n_settled', it, ACC2, '/blocks/c/totals/n_settled', 'count', expect='4')
    fact_text('6.B2.main_tex', it, 'main.tex c47475d B.2 accounting sentences.',
              [(MAIN_TEX, 2242, 'comprised 110 evaluations in 30 runs, using 106.6~h of computing time'),
               (MAIN_TEX, 2243, 'four additional 300-cycle evaluations in two runs (4.4~h)')])
    for lvl in ('new1x', 'new0.5x', 'other'):
        rows = [r for r in per_family if r['level'] == lvl]
        keys = set(k for r in rows for k in r['candidate_keys'])
        depth = collections.Counter()
        for r in rows:
            depth.update(r['depth'])
        der(f'6.{lvl}.evaluations', it, sum(r['n_evaluations'] for r in rows), 'sum over the level families',
            [r['family'] for r in rows], 'count')
        der(f'6.{lvl}.runs', it, sum(r['n_launches'] for r in rows), 'sum over the level families',
            [r['family'] for r in rows], 'count')
        der(f'6.{lvl}.hours', it, sum(r['launch_wall_h'] for r in rows), 'sum of launch_wall_h_sum over the level',
            [r['family'] for r in rows], 'h', 3)
        der(f'6.{lvl}.distinct_plans', it, len(keys), 'distinct evaluation_record candidate_key over the level',
            [r['family'] for r in rows], 'count')
        der(f'6.{lvl}.by_depth', it, dict(depth), 'count by ms_accounting depth (exit / settled / settled_K)',
            [r['family'] for r in rows], 'count')
    FACTS.append({'id': '6.per_family', 'item': it, 'kind': 'table', 'value': per_family, 'check': 'n/a',
                  'source': {'path': ACC1, 'sha256': sha_of(ACC1)}})
    FACT_IDS.add('6.per_family')
    # search reports
    P2, P3, P1, PC = (PHASES[k] for k in ('ev2x_phase_v2', 'ev2x_phase_v3', 'ev1x_phase', 'ev1x_confirm'))
    for fid, p in (('v2', P2), ('v3', P3), ('p05', P1), ('confirm05', PC)):
        src(f'6.{fid}.hours', it, p, '/hours/cumulative_h', 'h', 3)
        src(f'6.{fid}.n_launches', it, p, '/n_launches', 'count')
        src(f'6.{fid}.termination', it, p, '/report/termination/reason', 'count')
    for fid, p in (('v2', P2), ('v3', P3), ('p05', P1)):
        src(f'6.{fid}.evaluations_requested', it, p, '/report/evaluations_requested', 'count')
        src(f'6.{fid}.by_stage_depth', it, p, '/report/evaluations_by_stage_depth', 'count')
    src('6.confirm05.evaluations_requested', it, PC, '/report/evaluations_requested', 'count')
    for fid, p in (('v2', P2), ('v3', P3)):
        for ci in (0, 1):
            b = f'/report/candidates[{ci}]'
            src(f'6.{fid}.cand{ci}.label', it, p, f'{b}/label', 'count')
            src(f'6.{fid}.cand{ci}.poll', it, p, f'{b}/poll_report/final_poll/k_of_N', 'count')
            src(f'6.{fid}.cand{ci}.new_evaluations', it, p, f'{b}/poll_report/count_identity/budget_used', 'count')
            src(f'6.{fid}.cand{ci}.n_moves', it, p, f'{b}/poll_report/n_moves', 'count')
            src(f'6.{fid}.cand{ci}.termination', it, p, f'{b}/poll_report/termination/reason', 'count')
    for fid, p in (('v3', P3), ('p05', P1)):
        src(f'6.{fid}.search.poll', it, p, '/report/search_report/final_poll/k_of_N', 'count')
        src(f'6.{fid}.search.new_evaluations', it, p, '/report/search_report/count_identity/budget_used', 'count')
        src(f'6.{fid}.search.cache_hits', it, p, '/report/search_report/evaluations/cache_hits_classified', 'count')
        src(f'6.{fid}.search.n_moves', it, p, '/report/search_report/n_moves', 'count')
        src(f'6.{fid}.search.termination', it, p, '/report/search_report/termination/reason', 'count')
        src(f'6.{fid}.search.final_incumbent', it, p, '/report/search_report/final_incumbent', 'count')
        src(f'6.{fid}.pool.chosen_label', it, p, '/report/pool/chosen_label', 'count')
    src('6.p05.candidates_qualified', it, P1, '/report/candidate_selection/n_qualified', 'count')
    src('6.v2.termination_detail', it, P2, '/report/termination/detail', 'count')
    # reconciliation: per-level + other == total; and per-phase requested == family evaluations
    fam = {r['family']: r for r in per_family}
    check('6: phase v2 requested = family evaluations (41)', get(read_json(P2), '/report/evaluations_requested')
          == fam['ev2x_phase_v2']['n_evaluations'])
    check('6: phase v3 requested = family evaluations (11)', get(read_json(P3), '/report/evaluations_requested')
          == fam['ev2x_phase_v3']['n_evaluations'])
    check('6: phase 0.5x requested = family evaluations (26)', get(read_json(P1), '/report/evaluations_requested')
          == fam['ev1x_phase']['n_evaluations'])
    for fid, p in (('ev2x_phase_v2', P2), ('ev2x_phase_v3', P3), ('ev1x_phase', P1), ('ev1x_confirm', PC)):
        check(f'6: {fid} phase hours equal ms_accounting launch-wall sum (exact)',
              abs(get(read_json(p), '/hours/cumulative_h') - fam[fid]['launch_wall_h']) < 1e-9)


# ---- item 7 ------------------------------------------------------------------------------------------------------------
def item7():
    it = '7'
    f0 = src('7.F0.new0.75x', it, f'{EV_X0_075}/{CB}', '/total_planning_cost_eur', 'kEUR', 1, '749,409.6',
             label='F(0), EV, new 0.75x (old 1.5)')
    cross_v5('7.F0.new0.75x', f0, 'T1.F.1.5.x0')
    for label, d, exp, row, s8line in PLANS_075:
        fx = src(f'7.F.{label}', it, f'{d}/{CB}', '/total_planning_cost_eur', 'kEUR', 1)
        dfv = der(f'7.dF.{label}', it, fx - f0, 'F(x) - F(0), EV, new 0.75x (positive = cost increase)',
                  [f'7.F.{label}', '7.F0.new0.75x'], 'kEUR', 1, exp, signed=True)
        cross_v5(f'7.dF.{label}', dfv, f'T1.dF.1.5.{label}')
        cross_v5(f'7.F.{label}', fx, f'T1.F.1.5.{label}')
        fact_text(f'7.supp_v7.{row}', it, f'Supplement v7 Table S12 (tab:supp-pairs, Section S8) row {row} reports '
                  f'{label} - no storage at "1.5x" (old label = new 0.75x) as {exp}.',
                  [(f'{SUPP}/s8.tex', s8line, f'{row} & '), (f'{SUPP}/s8.tex', s8line, f'& ${exp[0]}${exp[1:]} &'),
                   (f'{SUPP}/s8.tex', s8line, '1.5$\\times$')])
    fact_text('7.supp_v7.S9', it, 'Supplement v7 Table S9 (tab:supp-record-costs, Section S7) rows E9-E13, under the '
              'heading "Expected-profile, 1.5x (old label), price-level evaluations", report F = 749,409.6 (x0), '
              '749,446.2, 749,459.2, 749,471.1, 749,470.5 k EUR.',
              [(f'{SUPP}/s7.tex', 33, 'Expected-profile, 1.5$\\times$, price-level evaluations'),
               (f'{SUPP}/s7.tex', 34, 'E9$^{\\dagger}$ & no storage'), (f'{SUPP}/s7.tex', 34, '749\\,409.6'),
               (f'{SUPP}/s7.tex', 35, '749\\,446.2'), (f'{SUPP}/s7.tex', 36, '749\\,459.2'),
               (f'{SUPP}/s7.tex', 37, '749\\,471.1'), (f'{SUPP}/s7.tex', 38, '749\\,470.5'),
               (f'{SUPP}/logs/supplement.aux', 88, '\\newlabel{tab:supp-record-costs}{{S9}'),
               (f'{SUPP}/logs/supplement.aux', 112, '\\newlabel{tab:supp-pairs}{{S12}')])


# ---- item 8 ------------------------------------------------------------------------------------------------------------
def item8():
    it = '8'
    A = '/curtailment_table/arms_and_variants_phase_A'
    P = '/signed_parts/positive_part/mwh_day_weighted'
    check('8: price-taker best start is warm_from_certified; passive best start is perturbed',
          get(read_json(BENCH), '/per_arm_nrf/price_taker/best_start') == 'warm_from_certified'
          and get(read_json(BENCH), '/per_arm_nrf/passive/best_start') == 'perturbed')
    src('8.curt.price_taker.best', it, BENCH, f'{A}/nrf_arm_price_taker_warm_from_certified_r2{P}', 'GWh_from_MWh', 1,
        '808.3', note='method of the paper value 808.3')
    src('8.curt.coordinated', it, BENCH, f'/curtailment_table/coordinated/settled_cycle_181_signed_parts_from_models'
        f'/positive_part/mwh_day_weighted', 'GWh_from_MWh', 1, '0.7', note='method of the paper value 0.7')
    src('8.curt.passive.best', it, BENCH, f'{A}/nrf_arm_passive_perturbed_r2{P}', 'GWh_from_MWh', 1, '983.0',
        label='passive DN operation, lowest-cost start (perturbed); same method',
        expect_from='supplement v7 s5.tex l.24 (Table S5); not in main.tex c47475d')
    for s in ('cold', 'warm_from_certified'):
        src(f'8.curt.passive.{s}', it, BENCH, f'{A}/nrf_arm_passive_{s}_r2{P}', 'GWh_from_MWh', 1, '983.1',
            expect_from='supplement v7 s5.tex l.22-23 (Table S5)')
    for ag in ('TSO', 'DSO'):
        src(f'8.curt.passive.best.{ag}', it, BENCH, f'{A}/nrf_arm_passive_perturbed_r2/signed_parts/positive_part/'
            f'by_agent/{ag}/mwh_day_weighted', 'GWh_from_MWh', 1)
        src(f'8.curt.price_taker.best.{ag}', it, BENCH, f'{A}/nrf_arm_price_taker_warm_from_certified_r2/signed_parts/'
            f'positive_part/by_agent/{ag}/mwh_day_weighted', 'GWh_from_MWh', 1)
    src('8.curt.passive.best.net', it, BENCH, f'{A}/nrf_arm_passive_perturbed_r2/mwh_day_weighted', 'GWh_from_MWh', 1)
    src('8.curt.passive.best.row_phase', it, BENCH, f'{A}/nrf_arm_passive_perturbed_r2/row_phase', 'count')
    src('8.curt.passive.best.arm_cost_source', it, BENCH, f'{A}/nrf_arm_passive_perturbed_r2/arm_cost_source', 'count')
    fact_text('8.method', it, 'Curtailment method: production gen_curtailment_definitional_value at weight 1, '
              'probability-weighted over scenarios, weighted by years x days (undiscounted); positive part; MWh -> GWh.',
              [('uncoordinated_benchmark.py', 1267, 'def curtailment_report(planning_problem, models):'),
               ('uncoordinated_benchmark.py', 1277, 'probability = network.prob_market_scenarios[s_m] * network.prob_operation_scenarios[s_o]'),
               ('uncoordinated_benchmark.py', 1280, 'day_weight = float(network_data.years[year]) * float(network_data.days[day])'),
               (MAIN_TEX, 1242, 'curtailed energy is computed as the nonnegative difference between available and dispatched renewable power'),
               (MAIN_TEX, 1555, 'renewable curtailment falls from 808.3 to 0.7~GWh'),
               (f'{SUPP}/s5.tex', 22, '983.1'), (f'{SUPP}/s5.tex', 23, '983.1'), (f'{SUPP}/s5.tex', 24, '983.0'),
               (f'{SUPP}/s5.tex', 20, '808.3'), (f'{SUPP}/s5.tex', 17, '0.7')])


# ---- main ------------------------------------------------------------------------------------------------------------
def main_out(out_dir):
    full = os.path.join(REPO, out_dir)
    if os.path.exists(full):
        print(f'REFUSED: {out_dir} exists', file=sys.stderr)
        return 2
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for fn in (item1, item2, item3, item4, item5, item6, item7, item8):
        print(f'[facts] {fn.__name__}', flush=True)
        fn()
    gv = GUARD.verify(0)
    check('guard: zero solves', not gv, gv)
    check('pickle: zero loads', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    prod = sorted(m for m in sys.modules if m.split('.')[0] in (
        'shared_resources_planning', 'network', 'network_data', 'model_construction_helpers', 'uncoordinated_benchmark',
        'p515_s44_campaign_harness', 'p515_s56_search_driver', 'p515_s56_search_policy'))
    check('no production / harness module imported', not prod, prod)
    ext = sorted({os.path.splitext(p.split(':')[-1])[1].lower() for p in READS})
    check('only json / csv / xlsx / tex / zip(csv) / py-source text read', set(ext) <= {
        '.json', '.csv', '.xlsx', '.tex', '.zip', '.py', '.aux'}, ext)
    tracked = set(git_out('ls-files').split('\n'))
    out = {
        'schema': 'p515_s56_results_facts_v1', 'script': SCRIPT_REL, 'script_sha256': sha256_file(SCRIPT_REL),
        'git_head': git_head(), 'manuscript': {'clone': OVERLEAF, 'commit': MS_COMMIT, 'file': 'main.tex',
                                               'sha256': READS.get(MAIN_TEX, {}).get('sha256')},
        'interpreter': sys.executable, 'started_utc': started,
        'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'price_labels': {'old 1.0 (data-based)': 'new 0.5x', 'old 1.5': 'new 0.75x', 'old 2.0': 'new 1x (base)',
                         'old 3.0': 'new 1.5x'},
        'objective_convention': 'F = I + gross - TV, convention (i), EUR of total discounted planning cost; gross = '
                                'settlement-excluded gross operational cost; net saving = F(0) - F(x); dF = F(x) - F(0)',
        'formulas': {
            'display': 'Decimal(repr(v / scale)).quantize(10^-nd, ROUND_HALF_UP); scale M EUR 1e6, k EUR 1e3, % 1e-2, '
                       'GWh 1e3 (on MWh)',
            'avoided_DN': 'flexibility_cost_internal(x0) - flexibility_cost_internal(x)',
            'avoided_TN': 'generation_cost(x0) - generation_cost(x)',
            'avoided_penalty': 'detector_penalty_total(x0) - detector_penalty_total(x)',
            'closure': 'avoided_DN + avoided_TN + TV(x) - I(x); residual = net_saving - closure',
            'reopt_c': 'dF_noTV_reopt + (dF_c_fixed - dF_noTV_fixed), c in {(iii), (v)}',
            'curtailment_GWh': 'positive_part mwh_day_weighted / 1000'},
        'facts': FACTS, 'n_facts': len(FACTS),
        'reads': {p: dict(v, git_tracked=(p in tracked)) for p, v in sorted(READS.items())},
        'checks': CHECKS, 'n_checks': len(CHECKS), 'n_checks_ok': sum(c['ok'] for c in CHECKS),
        'all_checks_ok': all(c['ok'] for c in CHECKS),
        'guard': {'counts': GUARD.counts, 'verify_0': gv}, 'pickle_counts': PICKLE_COUNTS,
        'solve_claim': 'zero solves: SolveProfileGuard(permitted=()) installed before any other import, verify(0); '
                       'pickle load/loads blocked; no production module imported',
    }
    text = gate_result_io.dumps(out, indent=1, sort_keys=False)  # refuses (raises) before anything is written
    os.makedirs(full)
    with open(os.path.join(full, 'facts.json'), 'x', encoding='utf-8') as fh:
        fh.write(text)
    print(json.dumps({'n_facts': out['n_facts'], 'n_checks': out['n_checks'], 'n_checks_ok': out['n_checks_ok'],
                      'failed': [c['check'] for c in CHECKS if not c['ok']]}, indent=1))
    for f in FACTS:
        if f['kind'] in ('source', 'derived'):
            print(f"{f['id']:<58} {f['display']!s:>18} {f.get('display_unit', '')!s:<6} "
                  f"expect={f.get('expected_display')!s:<12} {f['check']}")
    return 0 if out['all_checks_ok'] else 3


def main_finalize(out_dir, logs):
    full = os.path.join(REPO, out_dir)
    man = os.path.join(full, 'manifest_sha256.json')
    if not os.path.isfile(os.path.join(full, 'facts.json')):
        print(f'REFUSED: {out_dir}/facts.json missing', file=sys.stderr)
        return 2
    if os.path.exists(man):
        print(f'REFUSED: {man} exists', file=sys.stderr)
        return 2
    copied = {}
    for src_path, name in zip(logs, ('run_stdout.log', 'run_stderr.log')):
        dst = os.path.join(full, name)
        if os.path.exists(dst):
            print(f'REFUSED: {dst} exists', file=sys.stderr)
            return 2
        with open(src_path, 'rb') as fh:
            raw = fh.read()
        with open(dst, 'xb') as fh:
            fh.write(raw)
        with open(dst, 'rb') as fh:
            ok = hashlib.sha256(fh.read()).hexdigest() == hashlib.sha256(raw).hexdigest()
        if not ok:
            print(f'FAILED: copy of {src_path} differs', file=sys.stderr)
            return 3
        copied[name] = {'copied_from': src_path, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    facts = read_json(os.path.relpath(os.path.join(full, 'facts.json'), REPO))
    files = {}
    for n in sorted(os.listdir(full)):
        rel = os.path.relpath(os.path.join(full, n), REPO)
        files[rel] = {'sha256': sha256_file(rel), 'bytes': os.path.getsize(os.path.join(REPO, rel))}
    files[SCRIPT_REL] = {'sha256': sha256_file(SCRIPT_REL), 'bytes': os.path.getsize(os.path.join(REPO, SCRIPT_REL))}
    doc = {'schema': 'p515_s56_results_facts_manifest_v1',
           'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'git_head': git_head(),
           'outputs': files, 'logs_copied': copied, 'inputs': facts['reads'],
           'facts_script_sha256_at_run': facts['script_sha256'],
           'script_unchanged_since_run': facts['script_sha256'] == files[SCRIPT_REL]['sha256'],
           'guard': {'counts': GUARD.counts, 'verify_0': GUARD.verify(0)}, 'pickle_counts': PICKLE_COUNTS}
    with open(man, 'x', encoding='utf-8') as fh:
        gate_result_io.dump(doc, fh, indent=1)
    print(json.dumps({'manifest': os.path.relpath(man, REPO), 'n_outputs': len(files), 'n_inputs': len(facts['reads']),
                      'script_unchanged_since_run': doc['script_unchanged_since_run']}))
    return 0 if doc['script_unchanged_since_run'] else 3


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out')
    g.add_argument('--finalize')
    ap.add_argument('--logs', nargs=2)
    a = ap.parse_args()
    os.chdir(REPO)
    if a.out:
        sys.exit(main_out(a.out))
    if not a.logs:
        print('REFUSED: --finalize needs --logs STDOUT STDERR', file=sys.stderr)
        sys.exit(2)
    sys.exit(main_finalize(a.finalize, a.logs))
