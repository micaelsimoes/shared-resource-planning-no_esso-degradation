"""P5.15 S56 D3 -- MANUSCRIPT TABLES generator (zero solves). Reads committed evaluation artefacts only; writes only --out
(a NEW directory; refuses when it exists) and, in --manifest mode, one sha256 manifest beside it.

Authority: TASKS.md "S56 final order (author, 2026-12-03)" step D3; the author's order: "price ladder (1x, 1.5x, 2x, 3x),
selected plan with its indistinguishable set and the budget note, degradation ladder, SP vs EV table, TV-convention
disclosure, discount-rate table". Expert rulings of 2026-11-29 (TASKS.md): (1) 1x = "data-based" prices, 2x = "reference
case" (never "baseline"); headline = storage enters BETWEEN 1.5x AND 2x, no interpolated break-even; (3) comparisons
within ~3 kEUR of R are reported "unresolved"; (4) n5_y2030_p1_e4 and n5_y2030_p1.25_e4 are ONE indistinguishable set at
2x; the 2030 timing is budget-limited. Author 2026-12-03 (REVISION_CONTEXT.md): SP and EV levels are never differenced.

TABLES
  T1 price ladder (EV, settled)                         built here
  T2 selected plan at 2x, its indistinguishable set,
     the budget note                                    built here
  T3 degradation ladder (2x EV)                         table_T3: reads data/SRP1/Results/P515S56/degr_ladder_2x_v1*
                                                        evaluator output; REFUSES while absent (D1d not done)
  T4 SP vs EV at 2x                                     built here
  T5 TV-convention disclosure                           built here
  T6 discount-rate table                                table_T6: reads data/SRP1/Results/P515S56/discount_repricing_v1/;
                                                        REFUSES while absent (D2 not done)
  --tables T1,T2,T4,T5 emits that subset. Default: all six (refused while T3 / T6 inputs are absent).

RULES IMPLEMENTED
  * Every number is read from a committed artefact: each source cell records {path, sha256, key_path}; every input file
    is checked tracked by git with the working-tree blob equal to HEAD's (else: looked up in the *_manifest_sha256.json
    files that hash it; else the check fails).
  * Every computed cell records its formula and the ids of its operand cells (CLAUDE.md "preserve the formula").
  * No cell differences an SP level against an EV level (each cell carries its model; a check refuses a mixed formula).
  * Reproduction gate: every value a committed report states for these tables is (a) found verbatim in that report's
    text and (b) equal to the generator's value formatted at the report's precision.

FORMULAS (objective convention: EUR of total discounted planning cost, discount rate r from the case file (2 %);
F = I(x) + gross(K) - TV(K); gross = production gross_operational_cost, interface settlement excluded in full (on the EV
path the settlement is entirely contracted: deviation 0, checked); TV = terminal-value credit, convention (i); K = 300;
every difference is B - A as written):
  dF(x - y)          = F(x) - F(y), same model, same price level, same TV flag
  report_class(dF)   = 'unresolved' if | |dF| - R | <= BAND (Expert ruling 3; BAND = 3,000 EUR);
                       else 'improver' if dF <= -R; 'worse' if dF >= +R; else 'unresolved' (|dF| < R)
  best plan (level)  = the phase search's final incumbent where a search ran (1x, 2x: report_eval.json); else the argmin
                       of F over the settled ladder records at that level (1.5x, 3x: no search was ordered)
  F_noTV             = I + gross_noTV (the no-TV settled run's own I and gross); x0's no-TV value = its (i) record
                       (x0 holds no storage: I = 0, TV = 0; no x0 no-TV run exists)
  budget headroom    = B - I(x)
  decomposition      = dX = X(n5_y2030_p1_e4) - X(x0) for X in {I, generation_cost, flexibility_cost_internal,
                       detector_penalty_total, other gross components (load curtailment, RES curtailment, ESS usage),
                       TV}; dF = dI + dgen + dflex + ddet + dother - dTV (checked)
  TV fixed dispatch  = I, gross and the SoH path of the recorded (i) run; only the credit changes (tv_repricing v1/v2);
                       labels E exact / O one-sided / I indicative and the bounds are tv_repricing_v2's (ruling R-a)
  dF(n5 - x0) bounds = -(bounds of the recorded comparison x0 - n5), reversed
Guards: SolveProfileGuard(permitted=()) installed before any other import, verify(0); pickle load/loads blocked; no
production module is imported (checked at the end on sys.modules).

Launch (attached, both streams captured):
  python -u p515_s56_manuscript_tables.py --tables T1,T2,T4,T5 --out data/SRP1/Results/P515S56/manuscript_tables_v1 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v1_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v1_stderr.log
  python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v1 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v1_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/manuscript_tables_v1_manifest_stderr.log
Exit: 0 every check holds; 3 a check failed (outputs written, all_checks_ok false); 2 refused (nothing written).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 manuscript tables (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('manuscript tables: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('manuscript tables: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io  # noqa: E402  (the one writer for check-bearing JSON; stdlib only)

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_manuscript_tables_v1'
REPO = CODE_ROOT
REL = 'data/SRP1/Results/P515S56'
ALL_TABLES = ('T1', 'T2', 'T3', 'T4', 'T5', 'T6')
PRODUCTION_MODULES = ('shared_resources_planning', 'shared_energy_storage_data', 'shared_energy_storage_parameters',
                      'network', 'model_construction_helpers', 'p515_s56_search_driver', 'p515_s44_campaign_harness')
X0, UNIT, C1, C125, N9 = 'x0', 'n7_y2025_p0.25_e1', 'n5_y2030_p1_e4', 'n5_y2030_p1.25_e4', 'n9_y2030_p1_e4'
LADDER_PLANS = (UNIT, C1, C125, N9)
LEVELS = ('1.0', '1.5', '2.0', '3.0')
LEVEL_HEAD = {'1.0': '1× (data-based)', '1.5': '1.5×', '2.0': '2× (reference case)', '3.0': '3×'}
CONVS = ('i_product', 'ii_min', 'iii_remaining_life', 'iv_product_plus_converter', 'v_remaining_life_plus_converter',
         'no_tv')
CONV_HEAD = {'i_product': '(i)', 'ii_min': '(ii)', 'iii_remaining_life': '(iii)', 'iv_product_plus_converter': '(iv)',
             'v_remaining_life_plus_converter': '(v)', 'no_tv': 'no TV'}
LABEL_LETTER = {'exact': 'E', 'one-sided': 'O', 'indicative': 'I'}

# ---- source paths (relative to the repository root) ----------------------------------------------------------------
P = {
    'ladder15': f'{REL}/ladder_1p5x_v1_eval/fixed_plan_eval.json',
    'ladder3': f'{REL}/ladder_3x_v1_eval/fixed_plan_eval.json',
    'notv': f'{REL}/phase2x_notv_v1_eval/fixed_plan_eval.json',
    'supp': f'{REL}/run1_eval_supplement/run1_eval_supplement.json',
    'p1x': f'{REL}/phase1x_ev_end_report_eval/report_eval.json',
    'p2x': f'{REL}/phase2x_ev_end_report_eval/report_eval.json',
    'tv1': f'{REL}/tv_repricing_v1/tv_repricing.json',
    'tv2': f'{REL}/tv_repricing_v2/tv_repricing_v2.json',
    'fpt': f'{REL}/fixed_plan_tests_v2/fixed_plan_tests.json',
    'case_ess': 'data/SRP1/SharedESS/SRP1_ESS_Params.json',
    'sp_x0': f'{REL}/sp2x_v1/eval_x0/sp_eval.json',
    'sp_n5': f'{REL}/sp2x_v1/eval_n5_y2030_p1_e4/sp_eval.json',
    'sp_n7': f'{REL}/sp2x_v1/eval_n7_y2025_p0.25_e1/sp_eval.json',
    'spc3': f'{REL}/sp2x_v1/compare_n7_three_run/sp_compare.json',
}
SP_KEYS = {X0: 'sp_x0', C1: 'sp_n5', UNIT: 'sp_n7'}
T3_GLOB = f'{REL}/degr_ladder_2x_v1*'
T6_DIR = f'{REL}/discount_repricing_v1'
GROSS_COMPONENTS = ('generation_cost', 'flexibility_cost_internal', 'load_curtailment_cost', 'res_curtailment_penalty',
                    'ess_usage_cost', 'detector_penalty_total')
FORMULAS = {
    'dF': 'dF(x - y) = F(x) - F(y); same model, price level and TV flag',
    'report_class': "'unresolved' if | |dF| - R | <= BAND (Expert ruling 3, 2026-11-29); else 'improver' if dF <= -R; "
                    "'worse' if dF >= +R; else 'unresolved' (|dF| < R)",
    'best_plan': 'search final incumbent where a phase search ran (1x, 2x); else argmin_x F(x) over the settled ladder '
                 'records at the level (1.5x, 3x)',
    'F_noTV': 'F_noTV = I + gross_noTV (no-TV settled run); x0 no-TV = x0 (i) record (I = 0, TV = 0)',
    'gross_from_F': 'gross = F - I + TV (identity of the s56_cost_breakdown; checked against its own field)',
    'headroom': 'B - I(x)',
    'decomposition': 'dX = X(B) - X(A); dF = dI + dgen + dflex + ddet + dother - dTV',
    'negate_bounds': 'dF(n5 - x0) = -dF(x0 - n5); bounds [lo, hi] -> [-hi, -lo]',
}
CHECKS = []
REPRO = []
INPUTS = {}
CELLS = {}
_JSON = {}


class Refused(Exception):
    pass


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} {name}' + (f' -- {str(detail)[:400]}' if not ok and detail is not None else ''))
    return bool(ok)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def git(*args):
    r = subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


# ---- source registry ------------------------------------------------------------------------------------------------
def register(rel):
    if rel in INPUTS:
        return INPUTS[rel]
    absp = os.path.join(REPO, rel)
    if not os.path.isfile(absp):
        raise Refused(f'input missing: {rel}')
    info = {'sha256': sha256(absp), 'bytes': os.path.getsize(absp)}
    rc, _ = git('ls-files', '--error-unmatch', rel)
    info['git_tracked'] = rc == 0
    if info['git_tracked']:
        _, blob_head = git('rev-parse', f'HEAD:{rel}')
        _, blob_wt = git('hash-object', rel)
        info['git_blob_head'] = blob_head
        info['equals_head_blob'] = blob_head == blob_wt
        info['manifest'] = None
    else:
        info['equals_head_blob'] = False
        info['manifest'] = find_in_manifests(rel, info['sha256'])
    INPUTS[rel] = info
    return info


def find_in_manifests(rel, digest):
    for m in sorted(glob.glob(os.path.join(REPO, REL, '**', '*manifest*.json'), recursive=True)):
        try:
            txt = open(m).read()
        except OSError:
            continue
        if rel in txt and digest in txt:
            mrel = os.path.relpath(m, REPO)
            return {'path': mrel, 'sha256': sha256(m)}
    return None


def jload(rel):
    if rel not in _JSON:
        register(rel)
        with open(os.path.join(REPO, rel)) as f:
            _JSON[rel] = json.load(f)
    return _JSON[rel]


def jlines(rel):
    register(rel)
    with open(os.path.join(REPO, rel)) as f:
        return [json.loads(x) for x in f if x.strip()]


def dig(obj, keypath):
    for k in keypath:
        obj = obj[k]
    return obj


def kp_text(keypath):
    return ''.join(f'[{k}]' if isinstance(k, int) else f'/{k}' for k in keypath)


def src_cell(cid, rel, keypath, model=None, note=None):
    v = dig(jload(rel), keypath)
    CELLS[cid] = {'id': cid, 'value': v, 'model': model, 'kind': 'source',
                  'source': {'path': rel, 'sha256': INPUTS[rel]['sha256'], 'key_path': kp_text(keypath)},
                  'note': note}
    return cid


def fx_cell(cid, formula, operands, value, model=None, note=None):
    models = {CELLS[o]['model'] for o in operands.values() if CELLS[o]['model'] is not None}
    if len(models) > 1:
        raise Refused(f'cell {cid}: formula mixes models {sorted(models)} (SP and EV levels are never differenced)')
    if model is None and models:
        model = models.pop()
    CELLS[cid] = {'id': cid, 'value': value, 'model': model, 'kind': 'formula', 'formula': formula,
                  'operands': dict(operands), 'note': note}
    return cid


def text_cell(cid, text, reason=None, sources=None):
    CELLS[cid] = {'id': cid, 'value': None, 'kind': 'text', 'text': text, 'reason': reason, 'sources': sources or []}
    return cid


def V(cid):
    return CELLS[cid]['value']


def diff_cell(cid, b, a, model=None):
    return fx_cell(cid, f'{b} - {a}', {'B': b, 'A': a}, V(b) - V(a), model=model)


# ---- formatting and classes -----------------------------------------------------------------------------------------
def fmt(v, dp=2, sign=False):
    r = round(v, dp)
    s = f'{abs(r):,.{dp}f}'
    if r < 0:
        return '−' + s
    if sign and r > 0:
        return '+' + s
    return s


def sci(cid):
    return f'{V(cid):.2e}'.replace('-', '−', 1) if V(cid) < 0 else f'{V(cid):.2e}'


def report_class(dF, R, band):
    a = abs(dF)
    if abs(a - R) <= band:
        return 'unresolved', 'within 3 k€ of R'
    if dF <= -R:
        return 'improver', None
    if dF >= R:
        return 'worse', None
    return 'unresolved', '|ΔF| < R'


def class_cell(cid, dcid):
    R, band = V('R'), V('BAND')
    c, why = report_class(V(dcid), R, band)
    CELLS[cid] = {'id': cid, 'value': c, 'kind': 'class', 'formula': FORMULAS['report_class'],
                  'operands': {'dF': dcid, 'R': 'R', 'BAND': 'BAND'}, 'reason': why}
    return cid


def show(cid, dp=2, sign=False):
    c = CELLS[cid]
    if c['kind'] == 'text':
        return c['text']
    if c['kind'] == 'class':
        return c['value'] + (f' ({c["reason"]})' if c.get('reason') else '')
    v = c['value']
    if isinstance(v, str):
        return v
    if isinstance(v, int) and not isinstance(v, bool):
        return f'{v:,}'
    return fmt(v, dp, sign)


# ---- reproduction gate ----------------------------------------------------------------------------------------------
def repro(cid, report, text, dp, negate=False, note=None):
    """(a) `text` appears verbatim in `report` (hyphen-minus accepted for U+2212); (b) the cell's value, formatted at
    `dp` decimals with an explicit sign iff `text` carries one, equals `text`."""
    rtxt = open(os.path.join(REPO, report), encoding='utf-8').read()
    variants = {text, text.replace('−', '-')}
    found = any(v in rtxt for v in variants)
    v = V(cid)
    if negate:
        v = -v
    mine = fmt(v, dp, sign=text[:1] in '+−-')
    norm = text.replace('-', '−')
    ok = found and mine == norm
    REPRO.append({'cell': cid, 'report': report, 'report_sha256': sha256(os.path.join(REPO, report)),
                  'reported_text': text, 'decimals': dp, 'negated': negate, 'generator_text': mine,
                  'generator_value': V(cid), 'found_in_report': found, 'match': mine == norm, 'ok': ok, 'note': note})
    log(f'{"PASS" if ok else "FAIL"} repro {cid}: report {text!r} vs generator {mine!r}'
        + ('' if found else f' (NOT FOUND in {report})'))
    return ok


# ---- common constants (sourced) -------------------------------------------------------------------------------------
def common():
    src_cell('R', P['spc3'], ['R'], note='classification resolution R (EUR)')
    src_cell('K', P['spc3'], ['K'], note='settled cycle count K')
    src_cell('BAND', P['spc3'], ['pairs', 'n7_minus_x0', 'class_at_R', 'expert_ruling_3_band', 'band_eur'],
             note='Expert ruling 3 (2026-11-29): differences within ~3 kEUR of R reported unresolved')
    src_cell('r_disc', P['tv2'], ['rates_and_constants', 'r'], note='discount rate (case file DiscountFactor)')
    ck('R = 10,000 EUR, K = 300, band = 3,000 EUR, r = 0.02',
       V('R') == 10000.0 and V('K') == 300 and V('BAND') == 3000.0 and V('r_disc') == 0.02,
       {k: V(k) for k in ('R', 'K', 'BAND', 'r_disc')})


def convention_line(extra=''):
    return (f'Objective convention: F = I(x) + gross(K) − TV(K), € of total discounted planning cost (discount rate '
            f'{V("r_disc") * 100:.0f} %); gross = operational cost with the interface settlement excluded in full; '
            f'TV = terminal-value credit, convention (i) (remaining-life fraction × SoH headroom); settled at K = '
            f'{V("K")} ADMM cycles; R = {fmt(V("R"), 0)} €; differences within ≈ {fmt(V("BAND") / 1000, 0)} k€ of R '
            f'are reported "unresolved" (Expert ruling 3, 2026-11-29).' + (f' {extra}' if extra else ''))


# ---- T1 price ladder ------------------------------------------------------------------------------------------------
def ev_breakdown_check(label, lev, eval_dir, F_cid):
    bd = f'{eval_dir}/s56_cost_breakdown.json'
    if not os.path.isfile(os.path.join(REPO, bd)):
        return ck(f'T1 {label} @{lev}: s56_cost_breakdown.json present in {eval_dir}', False)
    b = jload(bd)
    tot = b['total_planning_cost_eur']
    return ck(f'T1 {label} @{lev}: settled_by_level F_set == s56_cost_breakdown total_planning_cost_eur, and the EV '
              f'settlement deviation is 0 (contracted-excluded = excluded in full)',
              abs(tot - V(F_cid)) <= 1e-6 and b['recourse_components']['interface_settlement_deviation_tso'] == 0.0
              and b['recourse_components']['interface_settlement_deviation_total'] == 0.0,
              {'F_set': V(F_cid), 'breakdown_total': tot})


def table_T1():
    lad = jload(P['ladder15'])
    sbl = lad['extra']['settled_by_level']
    dfx = lad['extra']['dF_set_vs_x0_by_level']
    ck('T1 settled_by_level holds exactly the levels 1, 1.5, 2, 3', sorted(sbl) == sorted(LEVELS), sorted(sbl))
    frozen = {}   # (level, label) -> (class, V_pair, source cid)
    for lev, key in (('1.5', 'ladder15'), ('3.0', 'ladder3')):
        ev = jload(P[key])
        ck(f'T1 {key}: evaluator all_checks_ok, reference x0, price level {lev}, TV in objective',
           ev['all_checks_ok'] is True and ev['reference']['label'] == X0 and float(ev['price_level']) == float(lev)
           and ev['tv_in_objective'] is True)
        for i, row in enumerate(ev['table']):
            if row['label'] != X0:
                frozen[(lev, row['label'])] = (P[key], ['table', i])
    for lev in LEVELS:
        for lab in (X0,) + LADDER_PLANS:
            if lab not in sbl[lev]:
                continue
            fc = src_cell(f'T1.F.{lev}.{lab}', P['ladder15'], ['extra', 'settled_by_level', lev, lab, 'F_set'],
                          model='EV')
            CELLS[fc]['eval_dir'] = sbl[lev][lab]['eval_dir']
            CELLS[fc]['where'] = sbl[lev][lab]['where']
            ev_breakdown_check(lab, lev, sbl[lev][lab]['eval_dir'], fc)
    rows = []
    rows.append({'label': 'F(x0) (no storage), €', 'cells': [f'T1.F.{lev}.{X0}' for lev in LEVELS]})
    for lab in LADDER_PLANS:
        cells = []
        for lev in LEVELS:
            if lab in sbl[lev]:
                d = diff_cell(f'T1.dF.{lev}.{lab}', f'T1.F.{lev}.{lab}', f'T1.F.{lev}.{X0}')
                ck(f'T1 dF {lab} @{lev} recomputed == evaluator dF_set_vs_x0_by_level',
                   abs(V(d) - dfx[lev][lab]) <= 1e-6, {'mine': V(d), 'evaluator': dfx[lev][lab]})
                c = class_cell(f'T1.class.{lev}.{lab}', d)
                if (lev, lab) in frozen:
                    rel, kp = frozen[(lev, lab)]
                    row = dig(jload(rel), kp)
                    CELLS[c]['frozen_classifier'] = {'class_settled': row['class_settled'], 'V_pair': row['V_pair'],
                                                     'source': {'path': rel, 'sha256': INPUTS[rel]['sha256'],
                                                                'key_path': kp_text(kp)}}
                    ck(f'T1 {lab} @{lev}: reporting class == frozen class_settled ({row["class_settled"]})',
                       V(c) == row['class_settled'], {'reporting': V(c), 'frozen': row['class_settled']})
                cells.append((d, c))
            else:
                cells.append(text_cell(f'T1.dF.{lev}.{lab}', '—', reason='not ordered: no settled record of this '
                                       'plan at this level in any committed phase or fixed-plan root (settled_by_level '
                                       'searched phase1x_ev_v1, phase2x_ev_v3 + cache, ladder_1p5x_v1, ladder_3x_v1, '
                                       'phase2x_ev_v2 by exact eval key)'))
        rows.append({'label': f'ΔF({lab} − x0), €', 'cells': cells})
    # frozen classes at 2x and 1x where a committed evaluation holds them
    tv2 = jload(P['tv2'])
    for i, e in enumerate(tv2['phases']['2x']['comparisons']['i_product']):
        if e['where'] == 'candidate_confirmation_settled' and e['ref'] == X0 and e['x'] in (C1, UNIT):
            c = f'T1.class.2.0.{e["x"]}'
            CELLS[c]['frozen_classifier'] = {'class_settled': e['face_class'], 'V_pair': e['v1_V_pair'],
                                             'source': {'path': P['tv2'], 'sha256': INPUTS[P['tv2']]['sha256'],
                                                        'key_path': kp_text(['phases', '2x', 'comparisons',
                                                                             'i_product', i])}}
            ck(f'T1 {e["x"]} @2.0: reporting class == frozen class ({e["face_class"]})', V(c) == e['face_class'])
    p1 = jload(P['p1x'])
    hit = [i for i, row in enumerate(p1['results']['table']['rows']) if row['label'] == UNIT]
    ck('T1 1x report_eval: exactly one table row of the unit, with a settled record', len(hit) == 1
       and p1['results']['table']['rows'][hit[0]]['settled']['status'] == 'settled')
    s1 = p1['results']['table']['rows'][hit[0]]['settled']
    CELLS[f'T1.class.1.0.{UNIT}']['frozen_classifier'] = {
        'class_settled': s1['class_vs_x0'], 'V_pair': s1['V_pair_vs_x0'],
        'source': {'path': P['p1x'], 'sha256': INPUTS[P['p1x']]['sha256'],
                   'key_path': kp_text(['results', 'table', 'rows', hit[0], 'settled'])}}
    ck(f'T1 unit @1.0: reporting class == frozen class_vs_x0 ({s1["class_vs_x0"]}) and dF equal',
       V(f'T1.class.1.0.{UNIT}') == s1['class_vs_x0'] and abs(s1['dF_set_vs_x0'] - V(f'T1.dF.1.0.{UNIT}')) <= 1e-6)
    # best plan per level
    best = []
    finals = {'1.0': (P['p1x'], ['results', 'pool_search', 'search', 'final_incumbent_label']),
              '2.0': (P['p2x'], ['results', 'E', 'search', 'final_incumbent_label'])}
    for lev in LEVELS:
        labs = [lab for lab in (X0,) + LADDER_PLANS if lab in sbl[lev]]
        amin = min(labs, key=lambda lab: V(f'T1.F.{lev}.{lab}'))
        if lev in finals:
            rel, kp = finals[lev]
            b = src_cell(f'T1.best.{lev}', rel, kp, note='phase search final incumbent')
            ck(f'T1 best @{lev}: search final ({V(b)}) == argmin of F over the settled ladder records ({amin})',
               V(b) == amin, {'final': V(b), 'argmin': amin})
            CELLS[b]['display'] = f'{V(b)} (search)'
        else:
            b = fx_cell(f'T1.best.{lev}', FORMULAS['best_plan'],
                        {lab: f'T1.F.{lev}.{lab}' for lab in labs}, amin, model='EV')
            CELLS[b]['display'] = f'{amin} (lowest F; no search ordered)'
        best.append(b)
    ck('T1 headline: best plan is x0 at 1.5x and a storage plan at 2x (storage enters between 1.5x and 2x)',
       V('T1.best.1.5') == X0 and V('T1.best.2.0') != X0 and V('T1.best.1.0') == X0)
    rows.append({'label': 'best plan', 'cells': best})
    # 3x: the indistinguishable neighbour of the best plan; n9 margin
    d3 = diff_cell('T1.n.3.0.p125_minus_p1', f'T1.F.3.0.{C125}', f'T1.F.3.0.{C1}')
    class_cell('T1.n.3.0.p125_minus_p1.class', d3)
    d9 = diff_cell('T1.n.3.0.n9_minus_p1', f'T1.F.3.0.{N9}', f'T1.F.3.0.{C1}')
    class_cell('T1.n.3.0.n9_minus_p1.class', d9)
    d15a = diff_cell('T1.n.1.5.p125_minus_p1', f'T1.F.1.5.{C125}', f'T1.F.1.5.{C1}')
    d15b = diff_cell('T1.n.1.5.n9_minus_p1', f'T1.F.1.5.{N9}', f'T1.F.1.5.{C1}')
    d2 = diff_cell('T1.n.2.0.p125_minus_p1', f'T1.F.2.0.{C125}', f'T1.F.2.0.{C1}')
    vps, nofrozen = [], []
    for lev in LEVELS:
        for lab in LADDER_PLANS:
            c = CELLS.get(f'T1.class.{lev}.{lab}')
            if c is None:
                continue
            if c.get('frozen_classifier'):
                vps.append(c['frozen_classifier']['V_pair'])
            else:
                nofrozen.append(f'{lab} at {LEVEL_HEAD[lev].split(" ")[0]}')
    class_cell('T1.n.2.0.p125_minus_p1.class', d2)
    foot = [
        'Headline: storage enters the plan between 1.5× and 2× the data-based flexibility prices. No break-even price '
        'is interpolated: ΔF is strongly non-linear in the price multiplier (Expert ruling 1, 2026-11-29).',
        '"—": not ordered (no settled record of the plan at that price level exists in any committed root).',
        f'At 3×, n5_y2030_p1.25_e4 is {show(d3, 2, True)} € above n5_y2030_p1_e4 '
        f'(class: {show("T1.n.3.0.p125_minus_p1.class")})'
        f' and n9_y2030_p1_e4 is {show(d9, 2, True)} € above it (class: {show("T1.n.3.0.n9_minus_p1.class")}).',
        f'At 2×, n5_y2030_p1.25_e4 is {show(d2, 2, True)} € above the selected plan '
        f'(class: {show("T1.n.2.0.p125_minus_p1.class")}); the two form one indistinguishable set (Table 2).',
        'Best plan at 1× and 2× is the phase search\'s final plan; at 1.5× and 3× no search was ordered and the best is '
        'the lowest F among the five settled records at that level.',
        'Classes are the reporting classes (R and the 3 k€ band). Where a committed evaluation holds the frozen '
        'settled classifier\'s class, it is equal and recorded in tables.json with its V_pair (V_pair '
        f'{fmt(min(vps), 2)}–{fmt(max(vps), 2)} €); cells without one: {", ".join(nofrozen) or "none"}.',
    ]
    return {'id': 'T1', 'title': 'Flexibility-price ladder (expected-profile model, settled)',
            'caption': 'Table 1. Total planning cost of the no-storage plan x0 and cost difference ΔF of four storage '
                       'plans against x0 at four flexibility-price levels (multiples of the data-based prices), '
                       f'expected-profile (EV) model, settled at K = {V("K")}. Storage enters the plan between '
                       '1.5× and 2×.',
            'convention': convention_line(),
            'columns': ['', *[LEVEL_HEAD[lev] for lev in LEVELS]], 'rows': rows, 'footnotes': foot,
            'aux_cells': [d15a, d15b]}


# ---- T2 selected plan, indistinguishable set, budget note ------------------------------------------------------------
def table_T2():
    lad = jload(P['ladder15'])
    sbl = lad['extra']['settled_by_level']['2.0']
    rows = []
    for lab in (C1, C125):
        ed = sbl[lab]['eval_dir']
        bd = f'{ed}/s56_cost_breakdown.json'
        i = src_cell(f'T2.I.{lab}', bd, ['investment_cost_eur'], model='EV')
        g = src_cell(f'T2.gross.{lab}', bd, ['gross_operational_cost_eur'], model='EV')
        t = src_cell(f'T2.TV.{lab}', bd, ['terminal_value_credit_eur'], model='EV')
        f = src_cell(f'T2.F.{lab}', bd, ['total_planning_cost_eur'], model='EV')
        ck(f'T2 {lab}: F == I + gross - TV (breakdown identity) and F == T1 settled F_set',
           abs(V(i) + V(g) - V(t) - V(f)) <= 1e-6 and abs(V(f) - V(f'T1.F.2.0.{lab}')) <= 1e-6)
        d = diff_cell(f'T2.dF_x0.{lab}', f, f'T1.F.2.0.{X0}')
        c = class_cell(f'T2.class_x0.{lab}', d)
        rows.append({'label': lab, 'cells': [i, g, t, f, d, c]})
    pair = diff_cell('T2.pair.i', f'T2.F.{C125}', f'T2.F.{C1}')
    pc = class_cell('T2.pair.i.class', pair)
    tv2 = jload(P['tv2'])
    vp = src_cell('T2.pair.i.Vpair', P['tv2'], ['summaries', 'flip_2x_p1.25_vs_p1_e4', 'i_product', 'V_pair'])
    ck('T2 pair (i): recomputed == tv_repricing_v2 flip summary dF',
       abs(V(pair) - tv2['summaries']['flip_2x_p1.25_vs_p1_e4']['i_product']['dF']) <= 1e-6)
    # V_pair of n5 vs x0 (2x candidate confirmation, settled)
    for k, e in enumerate(tv2['phases']['2x']['comparisons']['i_product']):
        if e['where'] == 'candidate_confirmation_settled' and e['x'] == C1 and e['ref'] == X0:
            src_cell('T2.Vpair_x0.' + C1, P['tv2'], ['phases', '2x', 'comparisons', 'i_product', k, 'v1_V_pair'])
    # no-TV rows (2x, TV out of the objective; settled re-optimisation)
    nt = jload(P['notv'])
    ck('T2 no-TV evaluator: all_checks_ok, reference n5_y2030_p1_e4, price level 2, TV not in the objective',
       nt['all_checks_ok'] is True and nt['reference']['label'] == C1 and float(nt['price_level']) == 2.0
       and nt['tv_in_objective'] is False)
    ntrows = []
    for lab in (C1, C125):
        ti = [k for k, r in enumerate(nt['table']) if r['label'] == lab][0]
        i = src_cell(f'T2.noTV.I.{lab}', P['notv'], ['table', ti, 'I'], model='EV')
        g = src_cell(f'T2.noTV.gross.{lab}', P['notv'], ['verdicts', 'P1', 'per_plan', lab, 'gross_noTV'], model='EV')
        f = fx_cell(f'T2.noTV.F.{lab}', FORMULAS['F_noTV'], {'I': i, 'gross_noTV': g}, V(i) + V(g))
        t = text_cell(f'T2.noTV.TV.{lab}', 'not in objective')
        d = diff_cell(f'T2.noTV.dF_x0.{lab}', f, f'T1.F.2.0.{X0}')
        c = class_cell(f'T2.noTV.class_x0.{lab}', d)
        ntrows.append({'label': f'{lab}, TV out of the objective', 'cells': [i, g, t, f, d, c]})
    sup = jload(P['supp'])
    ck('T2 no-TV dF(n5 - x0) == run1 supplement notv_vs_x0.dF_noTV_vs_x0, and x0_i1 is the T1 2x x0 record',
       abs(V(f'T2.noTV.dF_x0.{C1}') - sup['notv_vs_x0']['dF_noTV_vs_x0']) <= 1e-6
       and abs(sup['notv_vs_x0']['F_x0_i1'] - V(f'T1.F.2.0.{X0}')) <= 1e-6
       and sup['notv_vs_x0']['x0_i1_I'] == 0.0 and sup['notv_vs_x0']['x0_i1_TV_K'] == 0.0)
    npair = diff_cell('T2.pair.noTV', f'T2.noTV.F.{C125}', f'T2.noTV.F.{C1}')
    npc = class_cell('T2.pair.noTV.class', npair)
    rp = [e for e in nt['verdicts']['R-pairs']['vs_reference'] if e['x'] == C125]
    ck('T2 no-TV pair recomputed == no-TV evaluator R-pairs vs_reference dF_noTV_reopt',
       len(rp) == 1 and abs(V(npair) - rp[0]['dF_noTV_reopt']) <= 1e-6, rp)
    ti = [k for k, r in enumerate(nt['table']) if r['label'] == C125][0]
    nvp = src_cell('T2.pair.noTV.Vpair', P['notv'], ['table', ti, 'V_pair'])
    piv = src_cell('T2.pair.iv', P['tv2'], ['summaries', 'flip_2x_p1.25_vs_p1_e4', 'iv_product_plus_converter', 'dF'],
                   model='EV', note='convention (iv), exact')
    pv = src_cell('T2.pair.v_reopt', P['notv'], ['verdicts', 'R-conv', 'dF_reopt_vs_reference', C125,
                                                'v_remaining_life_plus_converter'], model='EV',
                  note='convention (v), re-optimised (no-TV run + plan constants)')
    for c in (piv, pv):
        class_cell(c + '.class', c)
        ck(f'T2 {c}: inside the 3 kEUR band of R (Expert ruling 4: one indistinguishable set)',
           CELLS[c + '.class']['reason'] == 'within 3 k€ of R')
    # budget note
    B = src_cell('T2.B', P['case_ess'], ['budget'], note='case file budget B (EUR)')
    fpt = jload(P['fpt'])
    k = [n for n, c in enumerate(fpt['checks']) if c['check'].startswith('the ladder limitation: every 2025 1 MVA')][0]
    i25 = src_cell('T2.I.n5_y2025_p1_e4', P['fpt'], ['checks', k, 'detail', 'n5_y2025_p1_e4'],
                   note='lattice investment_cost of the 2025 equivalent (1 MVA / 4 MWh, node 5, 2025)')
    det = fpt['checks'][k]['detail']
    ck('T2 budget: fixed_plan_tests check ok; the 2025 1 MVA / 4 MWh plan has the same I at nodes 5, 7, 9; I > B',
       fpt['checks'][k]['ok'] is True and len({det[x] for x in det}) == 1 and V(i25) > V(B), det)
    ck('T2 budget: I(selected) <= B and I(n5_y2030_p1.25_e4) <= B',
       V(f'T2.I.{C1}') <= V(B) and V(f'T2.I.{C125}') <= V(B))
    for lab in (C1, C125):
        fx_cell(f'T2.headroom.{lab}', FORMULAS['headroom'], {'B': B, 'I': f'T2.I.{lab}'}, V(B) - V(f'T2.I.{lab}'))
    fx_cell('T2.over.n5_y2025_p1_e4', 'I(n5_y2025_p1_e4) - B', {'I': i25, 'B': B}, V(i25) - V(B))
    ck('T2 B source equals tv_repricing_v2 flip summary B_eur', V(B) == tv2['summaries']['flip_2x_p1.25_vs_p1_e4']
       ['B_eur'])
    rows_all = rows + [{'label': 'pair n5_y2030_p1.25_e4 − n5_y2030_p1_e4', 'cells': [None, None, None, None, pair, pc],
                        'note_cells': [vp]}] + ntrows + [
        {'label': 'pair, TV out of the objective', 'cells': [None, None, None, None, npair, npc],
         'note_cells': [nvp]}]
    foot = [
        f'The two plans form one indistinguishable set at 2× (Expert ruling 4, 2026-11-29): their difference is '
        f'{show(pair, 2, True)} € under convention (i) (V_pair {show(vp)} €) and {show(npair, 2, True)} € with TV out of '
        f'the objective (V_pair {show(nvp)} €); under the converter-inclusive conventions it is {show(piv, 2, True)} € '
        f'((iv), exact) and {show(pv, 2, True)} € ((v), re-optimised), both inside the 3 k€ band of R (Table 5). '
        f'The converter size '
        f'1–1.25 MVA is therefore not resolved.',
        f'Budget note: B = {show(B, 0)} € (case file). The selected plan uses I = {show(f"T2.I.{C1}")} € (headroom '
        f'{show(f"T2.headroom.{C1}")} €); n5_y2030_p1.25_e4 uses {show(f"T2.I.{C125}")} € (headroom '
        f'{show(f"T2.headroom.{C125}")} €). The 2025 equivalent of the selected plan (1 MVA / 4 MWh installed in 2025, '
        f'at any of nodes 5, 7, 9) has I = {show(i25)} € > B, so the 2030 timing is budget-limited, not a '
        f'budget-independent timing optimum.',
        'TV out of the objective: the run re-optimises dispatch with no terminal credit (F = I + gross); x0\'s value is '
        'read from its convention-(i) record (x0 holds no storage: I = 0, TV = 0); no x0 run without TV exists.',
        f'Resolution of ΔF(n5_y2030_p1_e4 − x0): V_pair {show("T2.Vpair_x0." + C1)} € (candidate confirmation, settled).',
    ]
    return {'id': 'T2', 'title': 'Selected plan at 2× (reference case), its indistinguishable set, and the budget note',
            'caption': 'Table 2. The plan selected at 2× (n5_y2030_p1_e4: 1 MVA / 4 MWh at node 5, installed 2030) '
                       'and the plan indistinguishable from it (n5_y2030_p1.25_e4), expected-profile model, settled.',
            'convention': convention_line(),
            'columns': ['plan', 'I, €', 'gross, €', 'TV, €', 'F, €', 'ΔF vs x0, €', 'class'],
            'rows': rows_all, 'footnotes': foot}


# ---- T4 SP vs EV --------------------------------------------------------------------------------------------------
def table_T4():
    lad = jload(P['ladder15'])
    sbl = lad['extra']['settled_by_level']['2.0']
    spc = jload(P['spc3'])
    rows = []
    for lab in (X0, C1, UNIT):
        rel = P[SP_KEYS[lab]]
        e = jload(rel)
        ck(f'T4 SP {lab}: evaluator all_checks_ok, settled, lattice label, cap 300',
           e['all_checks_ok'] is True and e['settled_view']['settled_status_restated'] == 'settled'
           and e['instance']['lattice_label'] == lab and e['instance']['cap'] == V('K'))
        f = src_cell(f'T4.SP.F.{lab}', rel, ['F_identity', 'F_K'], model='SP')
        i = src_cell(f'T4.SP.I.{lab}', rel, ['F_identity', 'I'], model='SP')
        g = src_cell(f'T4.SP.gross.{lab}', rel, ['F_identity', 'gross_K'], model='SP')
        t = src_cell(f'T4.SP.TV.{lab}', rel, ['F_identity', 'TV_K'], model='SP')
        k = src_cell(f'T4.SP.kstar.{lab}', rel, ['certification', 'k_star'], model='SP')
        src_cell(f'T4.SP.S.{lab}', rel, ['settled_view', 'S_eur'], model='SP')
        src_cell(f'T4.SP.resets.{lab}', rel, ['certification', 'streak_resets_after_convergence'], model='SP')
        ck(f'T4 SP {lab}: F == I + gross - TV exactly; == sp_compare three_run_table F',
           V(i) + V(g) - V(t) == V(f) or abs(V(i) + V(g) - V(t) - V(f)) <= 1e-6)
        ck(f'T4 SP {lab}: F equals the three-run comparison', spc['three_run_table'][lab]['F'] == V(f))
        if abs(V(t)) < 1e-20:
            CELLS[t]['display'] = '0'
        rows.append({'label': lab, 'cells': [f, i, g, t, k]})
        # AA off under coupling (every cycle), from the eval dir sidecar
        ed = f'{REL}/sp2x_v1/{e["instance"]["eval_dir_rel"]}'
        aa = jlines(f'{ed}/aa_per_cycle.jsonl')
        ck(f'T4 SP {lab}: aa_enabled False on every one of the {len(aa)} cycles (aa_per_cycle.jsonl)',
           len(aa) == V('K') and all(r['aa_enabled'] is False for r in aa))
    # EV levels at 2x (settled) for the same three plans: the T1 records
    for lab in (X0, C1, UNIT):
        ed = sbl[lab]['eval_dir']
        bd = f'{ed}/s56_cost_breakdown.json'
        src_cell(f'T4.EV.I.{lab}', bd, ['investment_cost_eur'], model='EV')
        src_cell(f'T4.EV.TV.{lab}', bd, ['terminal_value_credit_eur'], model='EV')
        src_cell(f'T4.EV.gross.{lab}', bd, ['gross_operational_cost_eur'], model='EV')
        fx_cell(f'T4.EV.F.{lab}', 'F = I + gross - TV', {'I': f'T4.EV.I.{lab}', 'gross': f'T4.EV.gross.{lab}',
                                                       'TV': f'T4.EV.TV.{lab}'},
                V(f'T4.EV.I.{lab}') + V(f'T4.EV.gross.{lab}') - V(f'T4.EV.TV.{lab}'))
        ck(f'T4 EV {lab}: I + gross - TV == T1 settled F_set (2x)',
           abs(V(f'T4.EV.F.{lab}') - V(f'T1.F.2.0.{lab}')) <= 1e-6)
    pairs = ((C1, X0, 'n5_minus_x0'), (UNIT, X0, 'n7_minus_x0'), (UNIT, C1, 'n7_minus_n5'))
    prow = []
    for b, a, key in pairs:
        dsp = diff_cell(f'T4.dF.SP.{key}', f'T4.SP.F.{b}', f'T4.SP.F.{a}', model='SP')
        dev = diff_cell(f'T4.dF.EV.{key}', f'T1.F.2.0.{b}', f'T1.F.2.0.{a}', model='EV')
        csp = class_cell(f'T4.class.SP.{key}', dsp)
        cev = class_cell(f'T4.class.EV.{key}', dev)
        ref = spc['sp_vs_ev_dF_table'][key]
        ck(f'T4 {key}: dF_SP and dF_EV equal the three-run comparison',
           abs(V(dsp) - ref['dF_SP']) <= 1e-6 and abs(V(dev) - ref['dF_EV']) <= 1e-6)
        comp = spc['pairs'][key]['class_at_R']
        CELLS[csp]['sp_computable_terms_class'] = {
            'class_on_computable_terms': comp['class_on_computable_terms'], 'S_pair': comp['S_pair'],
            'not_computable': comp['not_computable'],
            'source': {'path': P['spc3'], 'sha256': INPUTS[P['spc3']]['sha256'],
                       'key_path': kp_text(['pairs', key, 'class_at_R'])}}
        src_cell(f'T4.Spair.{key}', P['spc3'], ['pairs', key, 'class_at_R', 'S_pair'], model='SP')
        prow.append({'label': f'{b} − {a}', 'cells': [dsp, csp, dev, cev]})
    # decomposition n5 - x0
    comps = {}
    for model, recs in (('SP', {lab: f'{REL}/sp2x_v1/{jload(P[SP_KEYS[lab]])["instance"]["eval_dir_rel"]}'
                                for lab in (X0, C1)}),
                        ('EV', {lab: sbl[lab]['eval_dir'] for lab in (X0, C1)})):
        for lab, ed in recs.items():
            cl = f'{ed}/component_levels_terminal.json'
            for comp in GROSS_COMPONENTS:
                src_cell(f'T4.{model}.{comp}.{lab}', cl, ['totals_weighted', comp], model=model)
            gsum = sum(V(f'T4.{model}.{comp}.{lab}') for comp in GROSS_COMPONENTS)
            comps[(model, lab)] = gsum
            ck(f'T4 {model} {lab}: sum of the six gross components == gross (tolerance 1e-5 EUR)',
               abs(gsum - V(f'T4.{model}.gross.{lab}')) <= 1e-5, {'sum': gsum, 'gross': V(f'T4.{model}.gross.{lab}')})
    drows = []
    for model in ('SP', 'EV'):
        cells = []
        dI = diff_cell(f'T4.dec.{model}.dI', f'T4.{model}.I.{C1}', f'T4.{model}.I.{X0}', model=model)
        dgen = diff_cell(f'T4.dec.{model}.dgen', f'T4.{model}.generation_cost.{C1}',
                         f'T4.{model}.generation_cost.{X0}', model=model)
        dflex = diff_cell(f'T4.dec.{model}.dflex', f'T4.{model}.flexibility_cost_internal.{C1}',
                          f'T4.{model}.flexibility_cost_internal.{X0}', model=model)
        ddet = diff_cell(f'T4.dec.{model}.ddet', f'T4.{model}.detector_penalty_total.{C1}',
                         f'T4.{model}.detector_penalty_total.{X0}', model=model)
        oth = [c for c in GROSS_COMPONENTS if c not in ('generation_cost', 'flexibility_cost_internal',
                                                        'detector_penalty_total')]
        dother = fx_cell(f'T4.dec.{model}.dother', 'sum over {load_curtailment_cost, res_curtailment_penalty, '
                         'ess_usage_cost} of X(n5) - X(x0)',
                         {f'{c}.{lab}': f'T4.{model}.{c}.{lab}' for c in oth for lab in (X0, C1)},
                         sum(V(f'T4.{model}.{c}.{C1}') - V(f'T4.{model}.{c}.{X0}') for c in oth))
        dTV = diff_cell(f'T4.dec.{model}.dTV', f'T4.{model}.TV.{C1}', f'T4.{model}.TV.{X0}', model=model)
        dFc = 'T4.dF.SP.n5_minus_x0' if model == 'SP' else 'T4.dF.EV.n5_minus_x0'
        rec = V(dI) + V(dgen) + V(dflex) + V(ddet) + V(dother) - V(dTV)
        ck(f'T4 decomposition {model}: dI + dgen + dflex + ddet + dother - dTV == dF(n5 - x0) (tolerance 1e-4 EUR); '
           f'dother == 0', abs(rec - V(dFc)) <= 1e-4 and V(dother) == 0.0, {'recombined': rec, 'dF': V(dFc),
                                                                            'dother': V(dother)})
        cells = [dI, dgen, dflex, ddet, dTV, dFc]
        drows.append({'label': model, 'cells': cells})
    n5 = jload(P['sp_n5'])
    ck('T4 n5 SP: k* 188, one streak reset after convergence at cycle 284, would not certify on each of 291-300',
       V(f'T4.SP.kstar.{C1}') == 188 and V(f'T4.SP.resets.{C1}') == [284]
       and n5['certification']['would_certify_each_of_last_window'] is False)
    foot = [
        'SP and EV cost levels are never differenced (Expert-confirmed reporting form (i)): the scenarios carry '
        'uncertain prices as well as uncertain demand and generation, and operation is re-optimised per scenario, so '
        'the expected-profile cost is neither an upper nor a lower bound on the stochastic cost. Plans are compared '
        'within each model only.',
        f'n5_y2030_p1_e4 (SP) is reported at production\'s certification cycle k* = {show(f"T4.SP.kstar.{C1}")}; its '
        f'certification streak lapsed once after convergence, at cycle {V(f"T4.SP.resets.{C1}")[0]}, and its '
        f'settled range over the last 10 cycles ({V("K") - 9}–{V("K")}) is S = {show(f"T4.SP.S.{C1}")} € '
        f'(x0: {show(f"T4.SP.S.{X0}")} €; n7_y2025_p0.25_e1: {show(f"T4.SP.S.{UNIT}")} €).',
        'SP classes are "on the computable terms": |ΔF| ≥ R and S_A + S_B ≤ R/4; the priced residual, gate and '
        'acceleration terms of the settled rule are not computable on the SP path. The 3 k€ band is applied on top: '
        f'n7_y2025_p0.25_e1 − x0 = {show("T4.dF.SP.n7_minus_x0", 2, True)} € is beyond R by less than 3 k€ and is '
        'reported unresolved.',
        f'Anderson acceleration is off under the per-scenario coupling on the SP path (aa_enabled false on all '
        f'{V("K")} cycles of all three runs); the EV exit error e_EV was measured with it on and is not applied to SP.',
        f'TV of n7_y2025_p0.25_e1 is numerically zero in both models ({sci(f"T4.SP.TV.{UNIT}")} € SP, '
        f'{sci(f"T4.EV.TV.{UNIT}")} € EV).',
        'Decomposition: ΔTV is the terminal-value credit, which enters F with a minus sign; generation is the TSO '
        'cost, flexibility the DSO internal flexibility cost; the remaining gross components (load curtailment, RES '
        'curtailment, ESS usage) are zero in all four runs.',
    ]
    return {'id': 'T4', 'title': 'Stochastic (SP) against expected-profile (EV) evaluation at 2× (reference case)',
            'caption': 'Table 4. Stochastic-programme (SP, 3 market × 3 operation scenarios) evaluation of x0, the '
                       f'selected plan and the reference unit at 2×, settled at K = {V("K")}; within-model differences '
                       'beside the expected-profile (EV) ones; and the decomposition of ΔF(n5_y2030_p1_e4 − x0).',
            'convention': convention_line('On the SP path the interface settlement is excluded in full; on the EV '
                                          'path it is entirely contracted (deviation 0), so the two coincide.'),
            'sub': [
                {'title': '(a) SP evaluations', 'columns': ['plan', 'F, €', 'I, €', 'gross, €', 'TV, €', 'k*'],
                 'rows': rows},
                {'title': '(b) Within-model differences (SP beside EV; no SP − EV level difference)',
                 'columns': ['pair', 'ΔF SP, €', 'class SP (computable terms)', 'ΔF EV, €', 'class EV'],
                 'rows': prow},
                {'title': '(c) Decomposition of ΔF(n5_y2030_p1_e4 − x0), €',
                 'columns': ['model', 'ΔI', 'Δ generation', 'Δ flexibility', 'Δ detector', 'ΔTV', 'ΔF'],
                 'rows': drows},
            ], 'footnotes': foot}


# ---- T5 TV-convention disclosure ----------------------------------------------------------------------------------
def tv2_comparison(x, ref, where, conv):
    tv2 = jload(P['tv2'])
    lst = tv2['phases']['2x']['comparisons'][conv]
    hits = [k for k, e in enumerate(lst) if e['x'] == x and e['ref'] == ref and e['where'] == where]
    if len(hits) != 1:
        raise Refused(f'tv_repricing_v2: {len(hits)} comparisons for ({x}, {ref}, {where}, {conv})')
    return ['phases', '2x', 'comparisons', conv, hits[0]], lst[hits[0]]


def table_T5():
    tv1 = jload(P['tv1'])
    tv2 = jload(P['tv2'])
    defs = []
    for conv in CONVS:
        src_cell(f'T5.def.{conv}', P['tv2'], ['conventions', conv])
        defs.append(f'{CONV_HEAD[conv]}: {V(f"T5.def.{conv}")}')
    # per-evaluation table (v1) entry of the settled selected plan
    pet = tv1['per_evaluation_table']
    n5k = [k for k, r in enumerate(pet) if r['label'] == C1 and r['depth'] == 'settled' and r['multiplier'] == 2.0]
    ck('T5 v1 per_evaluation_table: exactly one settled 2x record of n5_y2030_p1_e4 (eval key 241b04a8)',
       len(n5k) == 1 and pet[n5k[0]]['eval_key16'] == '241b04a8d9d43881')
    rows = []
    # row 1: dF(n5 - x0), fixed dispatch
    r1, r1b = [], []
    for conv in CONVS:
        c = src_cell(f'T5.n5x0.fixed.{conv}', P['tv1'], ['per_evaluation_table', n5k[0], 'dF_vs_x0', conv])
        kp, e = tv2_comparison(X0, C1, 'search_poll', conv)
        ck(f'T5 n5-x0 {conv}: v1 per-evaluation dF == -(v2 search-poll dF of x0 vs n5)',
           abs(V(c) + e['dF']) <= 1e-6)
        lab = e['label'] if e['label'] in LABEL_LETTER else e['label'].split(' ')[0]
        CELLS[c]['label'] = lab
        CELLS[c]['bounds'] = None if lab == 'exact' else [-e['hi'], -e['lo']]
        CELLS[c]['bounds_source'] = {'path': P['tv2'], 'sha256': INPUTS[P['tv2']]['sha256'], 'key_path': kp_text(kp),
                                     'formula': FORMULAS['negate_bounds']}
        CELLS[c]['robust'] = e['robust']
        class_cell(f'T5.n5x0.fixed.{conv}.class', c)
        if CELLS[c]['bounds']:
            lo, hi = CELLS[c]['bounds']
            CELLS[c]['class_at_bounds'] = [report_class(lo, V('R'), V('BAND'))[0],
                                           report_class(hi, V('R'), V('BAND'))[0]]
        r1.append(c)
    rows.append({'label': 'ΔF(n5_y2030_p1_e4 − x0), fixed dispatch', 'cells': r1, 'kind': 'fixed'})
    # row 2: dF(n5 - x0), re-optimised
    r2 = []
    for conv in CONVS:
        if conv in ('i_product', 'iv_product_plus_converter'):
            c = fx_cell(f'T5.n5x0.reopt.{conv}', 'exact: the (i) runs are the re-optimised (i) and (iv) runs (the '
                        'converter residual is a plan constant)', {'fixed': f'T5.n5x0.fixed.{conv}'},
                        V(f'T5.n5x0.fixed.{conv}'))
            CELLS[c]['label'] = 'exact'
        elif conv == 'no_tv':
            c = src_cell('T5.n5x0.reopt.no_tv', P['supp'], ['notv_vs_x0', 'dF_noTV_vs_x0'],
                         note="x0's no-TV value read from its (i) record (no x0 no-TV run)")
            CELLS[c]['label'] = 're-optimised (settled no-TV run)'
            ck('T5 no-TV re-optimised dF(n5 - x0) == T2 no-TV dF', abs(V(c) - V(f'T2.noTV.dF_x0.{C1}')) <= 1e-6)
        else:
            c = text_cell(f'T5.n5x0.reopt.{conv}', '—', reason='not computed: no committed artefact states the '
                          're-optimised value against x0 under this convention (the R-conv identity was evaluated '
                          'for pairs against n5_y2030_p1_e4 only; no run under (ii))')
        if CELLS[c]['kind'] != 'text':
            class_cell(f'T5.n5x0.reopt.{conv}.class', c)
        r2.append(c)
    rows.append({'label': 'ΔF(n5_y2030_p1_e4 − x0), re-optimised', 'cells': r2, 'kind': 'reopt'})
    # row 3: dF(p1.25 - p1), fixed dispatch
    r3 = []
    for conv in CONVS:
        kp, e = tv2_comparison(C125, C1, 'search_poll', conv)
        c = src_cell(f'T5.pair.fixed.{conv}', P['tv2'], kp + ['dF'])
        lab = e['label'] if e['label'] in LABEL_LETTER else e['label'].split(' ')[0]
        CELLS[c]['label'] = lab
        CELLS[c]['bounds'] = None if lab == 'exact' else [e['lo'], e['hi']]
        CELLS[c]['robust'] = e['robust']
        class_cell(f'T5.pair.fixed.{conv}.class', c)
        if CELLS[c]['bounds']:
            CELLS[c]['class_at_bounds'] = [report_class(b, V('R'), V('BAND'))[0] for b in CELLS[c]['bounds']]
        r3.append(c)
    ck('T5 pair fixed (i) == T2 pair (i)', abs(V('T5.pair.fixed.i_product') - V('T2.pair.i')) <= 1e-6)
    flip = tv2['summaries']['flip_2x_p1.25_vs_p1_e4']
    ck('T5 (iv) flip == tv_repricing_v2 flip summary (exact, margin beyond R 347.03)',
       abs(V('T5.pair.fixed.iv_product_plus_converter') - flip['iv_product_plus_converter']['dF']) <= 1e-9
       and flip['iv_product_plus_converter']['label'] == 'exact')
    rows.append({'label': 'ΔF(n5_y2030_p1.25_e4 − n5_y2030_p1_e4), fixed dispatch', 'cells': r3, 'kind': 'fixed'})
    # row 4: pair re-optimised
    nt = jload(P['notv'])
    r4 = []
    for conv in CONVS:
        if conv in ('i_product', 'iv_product_plus_converter'):
            c = fx_cell(f'T5.pair.reopt.{conv}', 'exact: equal to the fixed-dispatch value (the (i) runs; converter '
                        'residual a plan constant)', {'fixed': f'T5.pair.fixed.{conv}'}, V(f'T5.pair.fixed.{conv}'))
            CELLS[c]['label'] = 'exact'
        elif conv in ('iii_remaining_life', 'v_remaining_life_plus_converter'):
            c = src_cell(f'T5.pair.reopt.{conv}', P['notv'],
                         ['verdicts', 'R-conv', 'dF_reopt_vs_reference', C125, conv],
                         note='no-TV settled run + the plan constants (R-conv identity)')
            CELLS[c]['label'] = 're-optimised (no-TV run + plan constants)'
        elif conv == 'no_tv':
            c = fx_cell('T5.pair.reopt.no_tv', 'equal to T2.pair.noTV', {'pair': 'T2.pair.noTV'}, V('T2.pair.noTV'))
            CELLS[c]['label'] = 're-optimised (settled no-TV run)'
        else:
            c = text_cell(f'T5.pair.reopt.{conv}', '—', reason='not run: no re-optimisation under (ii) was ordered')
        if CELLS[c]['kind'] != 'text':
            class_cell(f'T5.pair.reopt.{conv}.class', c)
        r4.append(c)
    rows.append({'label': 'ΔF(n5_y2030_p1.25_e4 − n5_y2030_p1_e4), re-optimised', 'cells': r4, 'kind': 'reopt'})
    # row 5: 1x best-plan verdict
    pp = tv2['phases']['1x']['per_pricing']
    cnt = tv2['summaries']['counts_1x_table']
    r5 = []
    for conv in CONVS:
        end = pp[conv]['end']
        lab = pp[conv]['label']
        ncc = cnt[conv]['classes'].get('confirm_candidate', {}).get('n_robust', 0)
        if end.get('reason') == 'phase_complete':
            txt = f'x0 ({lab.split(" ")[0]})'
        else:
            txt = (f'not established: {ncc} robust confirm-candidate{"s" if ncc != 1 else ""}; departs at '
                   f'{end["stage"].replace("_", " ")} ({lab.split(" ")[0]})')
        c = text_cell(f'T5.1x.{conv}', txt, sources=[
            {'path': P['tv2'], 'sha256': INPUTS[P['tv2']]['sha256'],
             'key_path': kp_text(['phases', '1x', 'per_pricing', conv, 'end'])},
            {'path': P['tv2'], 'sha256': INPUTS[P['tv2']]['sha256'],
             'key_path': kp_text(['phases', '1x', 'per_pricing', conv, 'label'])},
            {'path': P['tv2'], 'sha256': INPUTS[P['tv2']]['sha256'],
             'key_path': kp_text(['summaries', 'counts_1x_table', conv, 'classes', 'confirm_candidate', 'n_robust'])}])
        CELLS[c]['n_robust_confirm_candidates'] = ncc
        CELLS[c]['end'] = end
        r5.append(c)
    rows.append({'label': '1× best plan (data-based prices)', 'cells': r5, 'kind': 'verdict'})
    robust = all(CELLS[f'T5.n5x0.fixed.{c}.class']['value'] == 'improver' for c in CONVS) and all(
        report_class(b, V('R'), V('BAND'))[0] == 'improver' for c in CONVS
        for b in (CELLS[f'T5.n5x0.fixed.{c}'].get('bounds') or []))
    ck('T5 robust statement: n5_y2030_p1_e4 beats x0 at 2x under every convention, at both ends of every bound',
       robust)
    foot = [
        'Conventions (the TV credit enters only the storage operator\'s objective; the feasible set does not depend '
        'on the convention): ' + '; '.join(defs) + '. Convention (i) is the convention of record.',
        'Fixed dispatch: I, gross and the state-of-health path of the recorded (i) run, only the credit changed. '
        'Labels: E exact ((i), and (iv) since the converter residual is a plan constant, so the (i) runs are the '
        're-optimised (iv) runs); O one-sided (one side carries a late cohort; the re-optimised value lies in the '
        'bracket shown); I indicative (both sides carry a late cohort; not interpretable near a threshold).',
        'Re-optimised: the settled run with TV out of the objective; (iii) and (v) add plan constants to it (their '
        'credit does not depend on the state of health). x0\'s value without TV is read from its (i) record.',
        'Robust under every convention: the 2× selected plan beats x0 (at both ends of every bracket). '
        f'Convention-dependent: the converter size — under (iv) ΔF(n5_y2030_p1.25_e4 − n5_y2030_p1_e4) = '
        f'{show("T5.pair.fixed.iv_product_plus_converter", 2, True)} € (exact), under (v) re-optimised '
        f'{show("T5.pair.reopt.v_remaining_life_plus_converter", 2, True)} €; both are inside the 3 k€ band of R '
        f'(marked †), so the two plans are reported as one indistinguishable set (Table 2).',
        '1×: under (ii)–(v) the data-based-price result "x0 is the best plan" is not established at zero solves: the '
        'repriced phase would request evaluations that were never run (robust confirm-candidates against x0 shown; '
        'fixed dispatch, classes from the 1× exit table).',
    ]
    return {'id': 'T5', 'title': 'Terminal-value convention disclosure',
            'caption': 'Table 5. Sensitivity of the reported comparisons to the terminal-value (salvage) convention, '
                       f'expected-profile model; 2× rows settled at K = {V("K")}.',
            'convention': convention_line('Only the TV credit changes between columns.'),
            'columns': ['quantity', *[CONV_HEAD[c] for c in CONVS]], 'rows': rows, 'footnotes': foot}


# ---- T3 / T6 (inputs produced by D1d / D2; not yet present) --------------------------------------------------------
T3_IMPLEMENTED = False      # D3 part 2: set True once table_T3 builds from the D1d evaluator output
T6_IMPLEMENTED = False      # D3 part 2: set True once table_T6 builds from the D2 repricing output


def t3_inputs():
    hits = sorted(h for h in glob.glob(os.path.join(REPO, T3_GLOB))
                  if glob.glob(os.path.join(h, '**', '*.json'), recursive=True) and h.endswith('_eval'))
    return [os.path.relpath(h, REPO) for h in hits]


def t6_inputs():
    d = os.path.join(REPO, T6_DIR)
    return sorted(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(d, '*.json'))) if os.path.isdir(d) else []


def table_T3():
    found = t3_inputs()
    if not found:
        raise Refused(f'T3 (degradation ladder) requested, but no evaluator output exists under {T3_GLOB}_eval/ '
                      f'(step D1d not done). Emit the available subset with --tables T1,T2,T4,T5.')
    raise Refused(f'T3 inputs now exist ({found}); the T3 builder is to be written against the evaluator\'s schema '
                  f'(D3 part 2). Nothing written.')


def table_T6():
    found = t6_inputs()
    if not found:
        raise Refused(f'T6 (discount-rate table) requested, but {T6_DIR}/ holds no JSON output (step D2 not done). '
                      f'Emit the available subset with --tables T1,T2,T4,T5.')
    raise Refused(f'T6 inputs now exist ({found}); the T6 builder is to be written against the repricing\'s schema '
                  f'(D3 part 2). Nothing written.')


BUILDERS = {'T1': table_T1, 'T2': table_T2, 'T3': table_T3, 'T4': table_T4, 'T5': table_T5, 'T6': table_T6}


# ---- reproduction list --------------------------------------------------------------------------------------------
def reproduction(tables):
    HB = 'P5_15_S56_EXPERT_HANDBACK_2026-11-29.md'
    R1 = 'P5_15_S56_RUN1_EVAL_REPORT.md'
    RII = 'P5_15_S56_REPORT_ii.md'
    V1 = 'P5_15_S56_TV_REPRICING_REPORT.md'
    V2 = 'P5_15_S56_TV_REPRICING_V2_REPORT.md'
    SPR = 'P5_15_S56_SP_REPORT.md'
    N5 = 'P5_15_S56_SP_N5_RESULT_REPORT.md'
    N7 = 'P5_15_S56_SP_N7_RESULT_REPORT.md'
    P2 = 'P5_15_S56_PHASE2X_REPORT.md'
    if 'T1' in tables:
        for (lev, lab), t in {('1.0', UNIT): '+78,737.79', ('1.5', UNIT): '+36,642.29', ('2.0', UNIT): '−21,851.61',
                              ('3.0', UNIT): '−83,300.63', ('1.5', C1): '+49,617.94', ('2.0', C1): '−182,404.11',
                              ('3.0', C1): '−408,424.98', ('1.5', C125): '+61,496.31', ('2.0', C125): '−179,736.03',
                              ('3.0', C125): '−407,236.08', ('1.5', N9): '+60,900.45',
                              ('3.0', N9): '−391,120.90'}.items():
            repro(f'T1.dF.{lev}.{lab}', HB, t, 2)
        for lev, t, rep in (('1.0', '665,242,478.81', RII), ('1.5', '749,409,557.75', R1),
                            ('2.0', '812,007,610.45', RII), ('3.0', '875,787,430.06', R1)):
            repro(f'T1.F.{lev}.{X0}', rep, t, 2)
        repro('T1.n.3.0.p125_minus_p1', HB, '+1,188.90', 2)
        repro('T1.n.3.0.n9_minus_p1', HB, '+17,304.08', 2)
        repro('T1.n.1.5.p125_minus_p1', R1, '11,878.37', 2, note='report states "n5_y2030_p1_e4 beats p1.25_e4 by"')
        repro('T1.n.1.5.n9_minus_p1', R1, '11,282.51', 2, note='report states "and n9 by"')
        repro('T1.n.2.0.p125_minus_p1', RII, '+2,668.08', 2)
    if 'T2' in tables:
        repro(f'T2.I.{C1}', RII, '944,672.09', 2)
        repro(f'T2.I.{C125}', V2, '992,268.11', 2)
        repro(f'T2.F.{C1}', RII, '811,825,206.34', 2)
        repro(f'T2.F.{C125}', 'P5_15_S56_LADDER_NOTV_READY_REPORT.md', '811,827,874.42', 2)
        repro(f'T2.TV.{C1}', R1, '51,071.49', 2)
        repro('T2.pair.i', P2, '+2,668.08', 2)
        repro('T2.pair.i.Vpair', V2, '1,386.16', 2)
        repro(f'T2.noTV.F.{C1}', R1, '811,875,798.34', 2)
        repro(f'T2.noTV.F.{C125}', R1, '811,879,293.88', 2)
        repro(f'T2.noTV.dF_x0.{C1}', R1, '−131,812.11', 2)
        repro('T2.pair.noTV', R1, '+3,495.54', 2)
        repro('T2.pair.noTV.Vpair', R1, '1,492.70', 2)
        repro('T2.B', V2, '1,000,000', 0)
        repro('T2.I.n5_y2025_p1_e4', HB, '1,271,828.03', 2)
        repro(f'T2.headroom.{C125}', V2, '7,731.89', 2)
        repro('T2.Vpair_x0.' + C1, P2, '469.36', 2)
    if 'T4' in tables:
        for lab, t in ((X0, '808,187,368.23'), (C1, '808,024,388.61'), (UNIT, '808,177,340.80')):
            repro(f'T4.SP.F.{lab}', SPR, t, 2)
        repro(f'T4.SP.I.{C1}', SPR, '944,672.09', 2)
        repro(f'T4.SP.I.{UNIT}', SPR, '317,957.01', 2)
        for lab, t in ((X0, '808,187,368.23'), (C1, '807,124,145.24'), (UNIT, '807,859,383.79')):
            repro(f'T4.SP.gross.{lab}', SPR, t, 2)
        repro(f'T4.SP.TV.{C1}', SPR, '44,428.71', 2)
        repro(f'T4.SP.S.{C1}', SPR, '1,893.41', 2)
        repro(f'T4.SP.S.{X0}', SPR, '12.42', 2)
        repro(f'T4.SP.S.{UNIT}', SPR, '87.68', 2)
        for key, tsp, tev in (('n5_minus_x0', '−162,979.62', '−182,404.11'),
                              ('n7_minus_x0', '−10,027.43', '−21,851.61'),
                              ('n7_minus_n5', '+152,952.19', '+160,552.50')):
            repro(f'T4.dF.SP.{key}', SPR, tsp, 2)
            repro(f'T4.dF.EV.{key}', SPR, tev, 2)
        for m, cid, t in (('SP', 'dgen', '−280,633.87'), ('EV', 'dgen', '−230,627.25'),
                          ('SP', 'dflex', '−782,567.75'), ('EV', 'dflex', '−845,364.86'),
                          ('SP', 'ddet', '−21.37'), ('EV', 'ddet', '−12.60'),
                          ('SP', 'dTV', '+44,428.71'), ('EV', 'dTV', '+51,071.49')):
            repro(f'T4.dec.{m}.{cid}', N5, t, 2)
        for m, cid, t in (('SP', 'dI', '+944,672'), ('SP', 'dgen', '−280,634'), ('EV', 'dgen', '−230,627'),
                          ('SP', 'dflex', '−782,568'), ('EV', 'dflex', '−845,365'), ('SP', 'ddet', '−21'),
                          ('EV', 'ddet', '−13'), ('SP', 'dTV', '+44,429'), ('EV', 'dTV', '+51,071')):
            repro(f'T4.dec.{m}.{cid}', SPR, t, 0, note='SP report section 2, rounded to the euro')
        repro('T4.Spair.n7_minus_x0', N7, '100.11', 2)
    if 'T5' in tables:
        for conv, t in (('i_product', '−182,404.1'), ('ii_min', '−284,547.1'), ('iii_remaining_life', '−337,592.2'),
                        ('iv_product_plus_converter', '−234,464.5'), ('v_remaining_life_plus_converter', '−389,652.7'),
                        ('no_tv', '−131,332.6')):
            repro(f'T5.n5x0.fixed.{conv}', V1, t, 1)
        for conv, t in (('i_product', '+182,404'), ('ii_min', '+284,547'), ('iii_remaining_life', '+337,592'),
                        ('iv_product_plus_converter', '+234,465'), ('v_remaining_life_plus_converter', '+389,653'),
                        ('no_tv', '+131,333')):
            repro(f'T5.n5x0.fixed.{conv}', V2, t, 0, negate=True, note='v2 section 5 x0 row = dF(x0 - n5)')
        for conv, t in (('i_product', '+2,668'), ('ii_min', '+6,040'), ('iii_remaining_life', '+982'),
                        ('iv_product_plus_converter', '-10,347'), ('v_remaining_life_plus_converter', '-12,033'),
                        ('no_tv', '+982')):
            repro(f'T5.pair.fixed.{conv}', V2, t, 0)
        repro('T5.pair.fixed.iv_product_plus_converter', V2, '−10,347.03', 2)
        repro('T5.pair.reopt.v_remaining_life_plus_converter', R1, '−9,519.56', 2)
        repro('T5.pair.reopt.iii_remaining_life', R1, '+3,495.54', 2)
        repro('T5.n5x0.reopt.no_tv', HB, '−131,812.11', 2)
        # bounds (v2 section 5): text checks on the cells' bounds
        bnd = {('ii_min', 'pair'): ('-101,449', '+110,156'), ('iii_remaining_life', 'pair'): ('-48,403', '+52,054'),
               ('v_remaining_life_plus_converter', 'pair'): ('-61,419', '+39,039'),
               ('no_tv', 'pair'): ('-48,403', '+52,054'),
               ('ii_min', 'x0'): ('+284,547', '+388,664'), ('iii_remaining_life', 'x0'): ('+337,592', '+388,664'),
               ('v_remaining_life_plus_converter', 'x0'): ('+389,653', '+440,724'),
               ('no_tv', 'x0'): ('+131,333', '+182,404')}
        rtxt = open(os.path.join(REPO, V2), encoding='utf-8').read()
        for (conv, which), (lo_t, hi_t) in bnd.items():
            cid = f'T5.pair.fixed.{conv}' if which == 'pair' else f'T5.n5x0.fixed.{conv}'
            b = CELLS[cid]['bounds']
            if which == 'x0':          # report shows x0 - n5: [-hi, -lo] of the n5 - x0 bounds
                b = [-b[1], -b[0]]
            mine = f'[{fmt(b[0], 0, True)}, {fmt(b[1], 0, True)}]'.replace('−', '-')
            rep = f'[{lo_t}, {hi_t}]'
            ok = rep in rtxt and mine == rep
            REPRO.append({'cell': cid + '.bounds', 'report': V2, 'report_sha256': sha256(os.path.join(REPO, V2)),
                          'reported_text': rep, 'decimals': 0, 'negated': which == 'x0', 'generator_text': mine,
                          'generator_value': CELLS[cid]['bounds'], 'found_in_report': rep in rtxt,
                          'match': mine == rep, 'ok': ok, 'note': 'R-a bounds'})
            log(f'{"PASS" if ok else "FAIL"} repro {cid}.bounds: report {rep} vs generator {mine}')
        for conv, n in (('ii_min', 3), ('iii_remaining_life', 7), ('iv_product_plus_converter', 1),
                        ('v_remaining_life_plus_converter', 13)):
            got = CELLS[f'T5.1x.{conv}']['n_robust_confirm_candidates']
            rtxt = open(os.path.join(REPO, HB), encoding='utf-8').read()
            ok = got == n and '3/7/1/13' in rtxt
            REPRO.append({'cell': f'T5.1x.{conv}', 'report': HB, 'report_sha256': sha256(os.path.join(REPO, HB)),
                          'reported_text': '3/7/1/13', 'decimals': 0, 'negated': False, 'generator_text': str(got),
                          'generator_value': got, 'found_in_report': '3/7/1/13' in rtxt, 'match': got == n, 'ok': ok,
                          'note': f'(ii)/(iii)/(iv)/(v) robust 1x confirm-candidates; this convention expects {n}'})
            log(f'{"PASS" if ok else "FAIL"} repro T5.1x.{conv}: expected {n}, generator {got}')


# ---- rendering ----------------------------------------------------------------------------------------------------
SIGNED_PREFIXES = ('T1.dF.', 'T1.n.', 'T2.dF_x0.', 'T2.pair.', 'T2.noTV.dF_x0.', 'T4.dF.', 'T4.dec.', 'T5.n5x0.',
                   'T5.pair.')


def render_cell(c, kind=None):
    if c is None:
        return ''
    if isinstance(c, tuple):
        d, cl = c
        return f'{show(d, 2, True)} · {CELLS[cl]["value"]}' + (f' ({CELLS[cl]["reason"]})'
                                                               if CELLS[cl].get('reason') else '')
    cell = CELLS[c]
    if 'display' in cell:
        return cell['display']
    if cell['kind'] == 'text':
        return cell['text']
    if cell['kind'] == 'class':
        return show(c)
    v = cell['value']
    signed = c.startswith(SIGNED_PREFIXES) and not c.endswith('Vpair')
    txt = show(c, 2, signed and isinstance(v, float))
    if c.startswith('T5.') and cell['kind'] != 'text':
        lab = cell.get('label')
        letter = LABEL_LETTER.get(lab, 'R' if lab and lab.startswith('re-optimised') else '')
        b = cell.get('bounds')
        cls = CELLS.get(c + '.class', {}).get('value')
        txt += f' {letter}' if letter else ''
        if b:
            txt += f' [{fmt(b[0], 0, True)}, {fmt(b[1], 0, True)}]'
        if cls:
            txt += f' · {cls}' + ('†' if CELLS[c + '.class'].get('reason') == 'within 3 k€ of R' else '')
    return txt


def md_table(columns, rows):
    out = ['| ' + ' | '.join(columns) + ' |', '|' + '|'.join('---' for _ in columns) + '|']
    for r in rows:
        out.append('| ' + ' | '.join([r['label']] + [render_cell(c) for c in r['cells']]) + ' |')
    return out


def render_md(tables, meta):
    L = [f'# P5.15 S56 manuscript tables ({", ".join(t["id"] for t in tables)})', '',
         f'Generated by `{SCRIPT}` (sha256 `{meta["script_sha256"][:12]}…`) at git HEAD `{meta["git_head"][:8]}`, '
         f'{meta["finished_utc"][:19]}Z. Every number is read from a committed evaluation artefact or computed by a '
         f'formula recorded in `tables.json` (cell id → path, sha256, key path; or formula and operands). Zero solves.',
         '']
    for t in tables:
        L += [f'## {t["id"]}. {t["title"]}', '', f'*{t["caption"]}*', '', t['convention'], '']
        if 'sub' in t:
            for s in t['sub']:
                L += [f'**{s["title"]}**', ''] + md_table(s['columns'], s['rows']) + ['']
        else:
            L += md_table(t['columns'], t['rows']) + ['']
        if t['id'] == 'T5':
            L += ['Cell legend: value, label (E exact; O one-sided; I indicative; R re-optimised), the bracket '
                  '[lo, hi] where not exact, and the class at R (face value); † = within 3 k€ of R.', '']
        L += ['Notes:', ''] + [f'{n + 1}. {f}' for n, f in enumerate(t['footnotes'])] + ['']
    return '\n'.join(L)


def strip_rows(rows):
    out = []
    for r in rows:
        cells = []
        for c in r['cells']:
            cells.append(list(c) if isinstance(c, tuple) else c)
        d = {'label': r['label'], 'cells': cells}
        for k in ('note_cells', 'kind'):
            if k in r:
                d[k] = r[k]
        out.append(d)
    return out


# ---- manifest mode ------------------------------------------------------------------------------------------------
def write_manifest(out_rel):
    out_abs = os.path.join(REPO, out_rel)
    target = out_abs.rstrip('/') + '_manifest_sha256.json'
    if os.path.exists(target):
        raise Refused(f'{os.path.relpath(target, REPO)} exists')
    tj = json.load(open(os.path.join(out_abs, 'tables.json')))
    files = {}
    for root, dirs, fs in os.walk(out_abs):
        dirs.sort()
        for n in sorted(fs):
            rel = os.path.relpath(os.path.join(root, n), REPO)
            files[rel] = {'sha256': sha256(os.path.join(REPO, rel)), 'bytes': os.path.getsize(os.path.join(REPO, rel))}
    for suf in ('_stdout.log', '_stderr.log'):
        rel = out_rel.rstrip('/') + suf
        if os.path.isfile(os.path.join(REPO, rel)):
            files[rel] = {'sha256': sha256(os.path.join(REPO, rel)), 'bytes': os.path.getsize(os.path.join(REPO, rel))}
    files[SCRIPT] = {'sha256': sha256(os.path.join(REPO, SCRIPT)), 'bytes': os.path.getsize(os.path.join(REPO, SCRIPT))}
    base = {}
    for rel, info in sorted(tj['inputs'].items()):
        now = sha256(os.path.join(REPO, rel))
        base[rel] = dict(info, sha256_now=now, unchanged=now == info['sha256'])
    ok = all(v['unchanged'] for v in base.values()) and files[SCRIPT]['sha256'] == tj['script_sha256']
    _, head = git('rev-parse', 'HEAD')
    obj = {'schema': 'p515_s56_manuscript_tables_manifest_v1', 'utc': datetime.now(timezone.utc).isoformat(),
           'git_head': head, 'output_files': files, 'evidence_base_files': base,
           'evidence_base_unchanged_and_script_equal': ok,
           'note': 'output files, logs and the script are committed with this manifest; the evidence base is the set '
                   'of committed artefacts tables.json read (sha256 at generation and now)'}
    with open(target, 'x') as f:
        gate_result_io.dump(obj, f, indent=1, sort_keys=True)
    log(f'manifest -> {os.path.relpath(target, REPO)} {sha256(target)}; {len(files)} output files, {len(base)} inputs; '
        f'unchanged {ok}')
    return ok


# ---- main ---------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=f'{REL}/manuscript_tables_v1')
    ap.add_argument('--tables', default=','.join(ALL_TABLES))
    ap.add_argument('--manifest', default=None, help='write the sha256 manifest of an existing output dir and exit')
    a = ap.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    os.chdir(REPO)
    try:
        if a.manifest:
            ok = write_manifest(a.manifest)
            v = GUARD.verify(0)
            log(f'guard verify(0): {v}')
            return 0 if ok and v == [] else 3
        want = [t.strip() for t in a.tables.split(',') if t.strip()]
        bad = [t for t in want if t not in ALL_TABLES]
        if bad or not want:
            raise Refused(f'unknown tables {bad}; choose from {ALL_TABLES}')
        want = [t for t in ALL_TABLES if t in want]
        out_abs = os.path.join(REPO, a.out)
        if os.path.exists(out_abs):
            raise Refused(f'--out {a.out} exists (write-once)')
        # refuse T3 / T6 BEFORE any work: while their inputs are absent, or while their builder is not implemented
        if 'T3' in want and not (t3_inputs() and T3_IMPLEMENTED):
            table_T3()
        if 'T6' in want and not (t6_inputs() and T6_IMPLEMENTED):
            table_T6()
        common()
        built = []
        if any(t in want for t in ('T2', 'T4')) and 'T1' not in want:
            table_T1()            # T2 / T4 reuse the T1 2x records; built, not emitted
        for t in want:
            log(f'building {t}')
            built.append(BUILDERS[t]())
        reproduction(want)
        md_probe = render_md(built, {'script_sha256': '0' * 64, 'git_head': '0' * 8, 'finished_utc': started})
        ck('no table text uses the word "baseline" (Expert ruling 1)', 'baseline' not in md_probe.lower())
        ck('every source input is git-tracked with the working-tree blob equal to HEAD, or hash-recorded in a '
           'manifest', all(i['equals_head_blob'] or i['manifest'] for i in INPUTS.values()),
           {k: v for k, v in INPUTS.items() if not (v['equals_head_blob'] or v['manifest'])})
        mixed = [c['id'] for c in CELLS.values() if c['kind'] == 'formula' and len(
            {CELLS[o].get('model') for o in c['operands'].values()} - {None}) > 1]
        ck('no formula cell differences an SP level against an EV level', mixed == [], mixed)
        loaded = sorted(m for m in PRODUCTION_MODULES if m in sys.modules)
        ck('no production or harness module imported', loaded == [], loaded)
        ck('pickle load/loads never called', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
        gv = GUARD.verify(0)
        ck('SolveProfileGuard verify(0): zero solves', gv == [], gv)
    except Refused as e:
        log(f'REFUSED: {e}')
        print(f'REFUSED: {e}', file=sys.stderr, flush=True)
        return 2
    _, head = git('rev-parse', 'HEAD')
    finished = datetime.now(timezone.utc).isoformat()
    meta = {'script_sha256': sha256(os.path.join(REPO, SCRIPT)), 'git_head': head, 'finished_utc': finished}
    all_ok = all(c['ok'] for c in CHECKS) and all(r['ok'] for r in REPRO)
    payload = {
        'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': meta['script_sha256'], 'git_head': head,
        'interpreter': sys.executable, 'started_utc': started, 'finished_utc': finished,
        'tables_emitted': [t['id'] for t in built],
        'tables_not_emitted': {t: ('T3: degradation-ladder evaluator output absent (D1d)' if t == 'T3' else
                                   'T6: discount repricing output absent (D2)') for t in ALL_TABLES
                               if t not in [b['id'] for b in built] and t in ('T3', 'T6')},
        'objective_convention': convention_line(),
        'formulas': FORMULAS,
        'tables': [dict({k: v for k, v in t.items() if k not in ('rows', 'sub')},
                        **({'rows': strip_rows(t['rows'])} if 'rows' in t else {}),
                        **({'sub': [dict(s, rows=strip_rows(s['rows'])) for s in t['sub']]} if 'sub' in t else {}))
                   for t in built],
        'cells': CELLS, 'inputs': INPUTS, 'checks': CHECKS, 'reproduction': REPRO,
        'n_checks': len(CHECKS), 'n_checks_ok': sum(c['ok'] for c in CHECKS),
        'n_reproduction': len(REPRO), 'n_reproduction_ok': sum(r['ok'] for r in REPRO),
        'all_checks_ok': all_ok,
        'guard': {'counts': GUARD.counts, 'verify_0': GUARD.verify(0)}, 'pickle_counts': PICKLE_COUNTS,
        'solve_claim': 'zero solves: SolveProfileGuard(permitted=()) installed before any other import, verify(0); '
                       'pickle load/loads blocked; no production module imported',
    }
    os.makedirs(out_abs)
    with open(os.path.join(out_abs, 'tables.json'), 'x') as f:
        gate_result_io.dump(payload, f, indent=1, sort_keys=False)
    with open(os.path.join(out_abs, 'tables.md'), 'x', encoding='utf-8') as f:
        f.write(render_md(built, meta) + '\n')
    log(f'wrote {a.out}/tables.json and tables.md; checks {payload["n_checks_ok"]}/{payload["n_checks"]}; '
        f'reproduction {payload["n_reproduction_ok"]}/{payload["n_reproduction"]}; all ok {all_ok}')
    return 0 if all_ok else 3


if __name__ == '__main__':
    sys.exit(main())
