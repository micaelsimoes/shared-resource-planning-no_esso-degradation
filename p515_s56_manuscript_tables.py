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
  T3 degradation ladder (2x EV)                         built here (D3 part 3) from the D1d evaluator output
                                                        data/SRP1/Results/P515S56/degr_ladder_2x_eval_v2/degr_ladder_eval.json
                                                        and its supplement degr_ladder_2x_d1d_supplement_v1/ (commit
                                                        4bdb46f5); REFUSES while either is absent
  T4 SP vs EV at 2x                                     built here
  T5 TV-convention disclosure                           built here
  T6 discount-rate table (2x EV, fixed operation)       built here (D3 part 2) from
                                                        data/SRP1/Results/P515S56/discount_repricing_v1/discount_repricing.json
                                                        (D2, commit 864a1b37); REFUSES while that file is absent
  --tables T1,T2,T4,T5,T6 emits that subset. Default: all six (refused while the T3 input is absent).
  --predecessor <tables.json>: records the predecessor output's path and sha256 in tables.json and diffs every cell
  against it (D3 part 2: v2 records v1; D3 part 3: v3 records v2; v4 records v3). The checks are those of the CURRENT
  version: v4 admits no added or removed cell, every cell value identical, display changes only on the two T6 unit
  class cells at 5 and 8 %, T3's row labels and column header relabelled, and text equal to the predecessor's text
  under V4_TEXT_EDITS (the v2 -> v3 checks are recorded in v3's tables.json, commit 74f9cdc5; v1 -> v2 in v2's).

MANUSCRIPT-FACING TEXT (D3 part 3, Planner ruling): captions, conventions and notes carry no internal plan reference
(plan section / step / addendum identifiers) and no ruling attribution. TEXT_CLEANUP lists every substring removed from
the displayed text of the predecessor; each removed attribution is kept in the table's `provenance` in tables.json.
The T5 convention definitions drop their plan-section pointers through DEF_CUTS (the recorded source text stays in the
cell's value).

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
  reopt (iii)/(v)    = dF_c*(x - y) = dF_noTV*(x - y) + [dF_c^fixed(x - y) - dF_noTV^fixed(x - y)], c in {(iii), (v)}: the
                       added term is the plan constant -(TV_c(x) - TV_c(y)), SoH-independent under (iii)/(v) (the R-conv
                       identity of phase2x_notv_v1; Advisor); for y = x0 (no storage) TV_c(x0) = 0. Not formed under (ii)
                       (its credit min(rlf, headroom) depends on the SoH path)
  T3 (D1d output, 2x EV, settled, plan n7_y2025_p0.25_e1, each row against the same settled x0 record):
                       Value(x) = value_i = gross(x0) - gross(x) + TV(x) (read); Value - I = Value - I(x) (checked equal
                       to the evaluator's margin and to -dF_set(x - x0)); class = report_class(dF_set(x - x0));
                       EFC/day, AE (PV-weighted), min SoH, floor binds read; k = N D / (-ln R) of the declared
                       calibration (checked against the D1a k)
  T6 (D2 output, 2x EV, operation fixed at the 2 % settled dispatch; rate r in {0, 2, 5, 8 %}):
                       F(x; r) = I(x; r) + gross(x; r) - TV(x; r) (read); dF(x - x0; r) = F(x; r) - F(x0; r);
                       Value(x; r) = gross(x0; r) - gross(x; r) + TV(x; r); Value - I = -dF; value/I = Value / I(x; r)
Guards: SolveProfileGuard(permitted=()) installed before any other import, verify(0); pickle load/loads blocked; no
production module is imported (checked at the end on sys.modules).

Launch (attached, both streams captured). v1 (part 1, commit f5921d5d):
  python -u p515_s56_manuscript_tables.py --tables T1,T2,T4,T5 --out data/SRP1/Results/P515S56/manuscript_tables_v1 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v1_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v1_stderr.log
  python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v1 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v1_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/manuscript_tables_v1_manifest_stderr.log
v2 (part 2: T6 built; T5 corrections):
  python -u p515_s56_manuscript_tables.py --tables T1,T2,T4,T5,T6 --out data/SRP1/Results/P515S56/manuscript_tables_v2 \\
      --predecessor data/SRP1/Results/P515S56/manuscript_tables_v1/tables.json \\
      > data/SRP1/Results/P515S56/manuscript_tables_v2_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v2_stderr.log
  python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v2 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v2_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/manuscript_tables_v2_manifest_stderr.log
v3 (part 3: T3 built; manuscript-facing text cleanup):
  python -u p515_s56_manuscript_tables.py --out data/SRP1/Results/P515S56/manuscript_tables_v3 \\
      --predecessor data/SRP1/Results/P515S56/manuscript_tables_v2/tables.json \\
      > data/SRP1/Results/P515S56/manuscript_tables_v3_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v3_stderr.log
  python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v3 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v3_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/manuscript_tables_v3_manifest_stderr.log
v4 (D3 v4 emit, TASKS.md fefd1673: two display rulings, every value identical to v3):
  Expert, T6: the reference unit's class cells at 5 and 8 % are one-sided -> displayed "not established (fixed
  operation)" (cell value = the face-value classifier output, unchanged); its break-even is stated "at least 3.3 %"
  (the sourced 3.335 % stays in tables.json); notes 1 and 6 of T6 adjusted to match (V4_TEXT_EDITS).
  Author, T3: row labels "Cycling and calendar aging" / "Cycling aging only" / "No aging"; T3's caption, column header
  and notes use the same labels and the "aging" spelling (V4_TEXT_EDITS). The predecessor diff admits exactly these.
  python -u p515_s56_manuscript_tables.py --out data/SRP1/Results/P515S56/manuscript_tables_v4 \\
      --predecessor data/SRP1/Results/P515S56/manuscript_tables_v3/tables.json \\
      > data/SRP1/Results/P515S56/manuscript_tables_v4_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v4_stderr.log
  python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v4 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v4_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/manuscript_tables_v4_manifest_stderr.log
v5 (TASKS.md "Expert decision on handback 87919bf1", 2026-12-10; --v5, every addition gated, the v4 path unchanged):
  T1 (manuscript Table 5): the four v4 "—" cells filled from the Table 5 completion runs (t5fill_1x_v1, t5fill_2x_v1,
  read through t5fill_v1_eval/t5fill_eval.json), their F and class cells (reporting class = cell value; frozen classifier
  = separate field), the 0.5x pairs and the 1x node-9 pairs as aux cells; T2 (manuscript Table 6): node-9 plan and pair
  rows, V(x, x') and frozen-classifier columns; display in manuscript terms (price labels 0.5x/0.75x/1x/1.5x, table
  numbers 5-10, plan names; identifiers and record levels stay in tables.json); the within-R converter alternative is
  distinguished from the unresolved node-9 comparison. The predecessor diff asserts every v4 non-null value bitwise.
  python -u p515_s56_manuscript_tables.py --out <scratch>/v4_repro --predecessor \\
      data/SRP1/Results/P515S56/manuscript_tables_v3/tables.json            # the v4 path, regenerated into scratch
  python -u p515_s56_manuscript_tables.py --compare-v4 <scratch>/v4_repro --compare-out <scratch>/v4_repro_compare.json
  python -u p515_s56_manuscript_tables.py --v5 --out data/SRP1/Results/P515S56/manuscript_tables_v5 \\
      --predecessor data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json \\
      > data/SRP1/Results/P515S56/manuscript_tables_v5_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v5_stderr.log
  python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v5 \\
      > data/SRP1/Results/P515S56/manuscript_tables_v5_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/manuscript_tables_v5_manifest_stderr.log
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
import re  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io  # noqa: E402  (the one writer for check-bearing JSON; stdlib only)

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_manuscript_tables_v4'   # v4: T6 unit 5/8 % class display, T3 labels (v3: T3, text cleanup; v2: T6)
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
    'notv_pred': f'{REL}/phase2x_notv_v1_predictions.json',
    'd2': f'{REL}/discount_repricing_v1/discount_repricing.json',
    'd1d': f'{REL}/degr_ladder_2x_eval_v2/degr_ladder_eval.json',
    'd1d_supp': f'{REL}/degr_ladder_2x_d1d_supplement_v1/degr_ladder_supplement.json',
    'd1a_models': f'{REL}/degr_ladder_2x_checks_v1/models.json',
    'd1_pred': f'{REL}/degr_ladder_2x_v1_predictions.json',
}
D2_REPORT = 'P5_15_S56_DISCOUNT_REPRICING_REPORT.md'
D1D_REPORT = 'P5_15_S56_DEGR_LADDER_RESULT_REPORT.md'
SP_KEYS = {X0: 'sp_x0', C1: 'sp_n5', UNIT: 'sp_n7'}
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
    'reopt_plan_constant': 'dF_c*(x - y) = dF_noTV*(x - y) + [dF_c^fixed(x - y) - dF_noTV^fixed(x - y)], c in {(iii), (v)}; '
                           'the added term = -(TV_c(x) - TV_c(y)), SoH-independent under (iii)/(v); TV_c(x0) = 0',
    'T6_dF': 'dF(x - x0; r) = F(x; r) - F(x0; r) (D2 fixed-operation levels at rate r)',
    'T6_value': 'Value(x; r) = gross(x0; r) - gross(x; r) + TV(x; r)',
    'T6_value_minus_I': 'Value(x; r) - I(x; r) (= -dF(x - x0; r))',
    'T6_value_to_cost': 'Value(x; r) / I(x; r)',
    'T3_value_minus_I': 'Value(x) - I(x), Value = value_i = gross(x0) - gross(x) + TV(x) (D1d evaluator); = -dF_set(x - x0)',
    'T3_k': 'k = N D / (-ln R): N cycles to end of life at depth of discharge D, end-of-life retention R (declared '
            'calibration)',
    'T3_ladder_step': 'Value - I of the upper row minus Value - I of the lower row (= F_set(lower) - F_set(upper), same x0)',
    'T6_break_even_display': 'displayed "at least {floor(10 r*) / 10:.1f} %", r* = T6.be.unit_minus_x0.pct (the single '
                             'fixed-operation root, a lower bound on the re-optimised break-even); the floor keeps the '
                             'displayed figure a lower bound (v4, Expert ruling on T6, TASKS.md fefd1673)',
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
                if V5 and (lev, lab) in V5_NEW_T1:
                    v5_t1_F_cell(lev, lab)       # v5: settled record of the Table 5 completion runs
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
            elif V5 and (lev, lab) in V5_NEW_T1:
                cells.append(v5_t1_new_cell(lev, lab))   # v5: the v4 "—" cell filled (null -> value)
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
        labs = [lab for lab in (X0,) + LADDER_PLANS if lab in sbl[lev] or (V5 and (lev, lab) in V5_NEW_T1)]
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
    t = {'id': 'T1', 'title': 'Flexibility-price ladder (expected-profile model, settled)',
         'caption': 'Table 1. Total planning cost of the no-storage plan x0 and cost difference ΔF of four storage '
                    'plans against x0 at four flexibility-price levels (multiples of the data-based prices), '
                    f'expected-profile (EV) model, settled at K = {V("K")}. Storage enters the plan between '
                    '1.5× and 2×.',
         'convention': convention_line(),
         'columns': ['', *[LEVEL_HEAD[lev] for lev in LEVELS]], 'rows': rows, 'footnotes': foot,
         'aux_cells': [d15a, d15b]}
    if V5:
        v5_extend_T1(t)
    return t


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
    t = {'id': 'T2', 'title': 'Selected plan at 2× (reference case), its indistinguishable set, and the budget note',
         'caption': 'Table 2. The plan selected at 2× (n5_y2030_p1_e4: 1 MVA / 4 MWh at node 5, installed 2030) '
                    'and the plan indistinguishable from it (n5_y2030_p1.25_e4), expected-profile model, settled.',
         'convention': convention_line(),
         'columns': ['plan', 'I, €', 'gross, €', 'TV, €', 'F, €', 'ΔF vs x0, €', 'class'],
         'rows': rows_all, 'footnotes': foot}
    if V5:
        v5_extend_T2(t)
    return t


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


# D3 part 2: qualifiers removed from the displayed convention definitions (recorded source text kept in the cell)
# D3 part 3: the plan-section pointers are removed as well (manuscript-facing text; Planner ruling)
DEF_CUTS = {'v_remaining_life_plus_converter': ('INFORMATION ONLY: ', ' at fixed dispatch',
                                                ' (plan v4.1 section 3a.2 convention)'),
            'no_tv': (', fixed dispatch', ' (section 3a.4(a))')}


def reopt_by_plan_constant(which, conv, check_only=False):
    """dF_c* = dF_noTV* + [dF_c^fixed - dF_noTV^fixed] for c in {(iii), (v)} (FORMULAS['reopt_plan_constant']).
    which = 'n5x0' (n5_y2030_p1_e4 - x0) or 'pair' (n5_y2030_p1.25_e4 - n5_y2030_p1_e4)."""
    fixed_c, fixed_n, reopt_n = (f'T5.{which}.fixed.{conv}', f'T5.{which}.fixed.no_tv', f'T5.{which}.reopt.no_tv')
    const = fx_cell(f'T5.{which}.const.{conv}', f'{fixed_c} - {fixed_n} (= -(TV_c(x) - TV_c(y)), SoH-independent)',
                    {'fixed_c': fixed_c, 'fixed_noTV': fixed_n}, V(fixed_c) - V(fixed_n), model='EV')
    cid = f'T5.{which}.reopt_formula.{conv}' if check_only else f'T5.{which}.reopt.{conv}'
    fx_cell(cid, FORMULAS['reopt_plan_constant'], {'reopt_noTV': reopt_n, 'constant': const},
            V(reopt_n) + V(const), model='EV',
            note=None if check_only else 'D3 part 2: formed by the formula that fills the re-optimised pair cells')
    if not check_only:
        CELLS[cid]['label'] = 're-optimised (no-TV run + plan constant)'
    return cid


def table_T5():
    tv1 = jload(P['tv1'])
    tv2 = jload(P['tv2'])
    defs = []
    for conv in CONVS:
        c = src_cell(f'T5.def.{conv}', P['tv2'], ['conventions', conv])
        # D3 part 2 (Planner): the definition text describes the convention only; whether a value is fixed-dispatch or
        # re-optimised is said by the row labels. The recorded source text is kept in the cell; the displayed text
        # removes the recorded status / dispatch qualifiers, each of which must occur exactly once in the source text.
        cuts = DEF_CUTS.get(conv, ())
        txt = V(c)
        for cut in cuts:
            ck(f'T5 definition {conv}: qualifier {cut!r} occurs exactly once in the source text',
               txt.count(cut) == 1, txt)
            txt = txt.replace(cut, '', 1)
        if cuts:
            CELLS[c]['display'] = txt
            CELLS[c]['display_rule'] = ('source text with the recorded qualifiers removed (the definition describes '
                                        'the convention only; rows say fixed dispatch vs re-optimised) and, from v3, '
                                        'the internal plan-section pointer removed (manuscript-facing text)')
            CELLS[c]['removed'] = list(cuts)
        ck(f'T5 definition {conv}: displayed text names neither "fixed dispatch" nor "INFORMATION ONLY" nor a plan '
           f'section', 'fixed dispatch' not in txt and 'INFORMATION ONLY' not in txt and 'section' not in txt, txt)
        defs.append(f'{CONV_HEAD[conv]}: {txt}')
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
        elif conv in ('iii_remaining_life', 'v_remaining_life_plus_converter'):
            c = None          # filled below, after the no-TV cell exists (same formula as the pair cells)
        else:
            c = text_cell(f'T5.n5x0.reopt.{conv}', '—', reason='not formed: the (ii) credit min(remaining-life '
                          'fraction, SoH headroom) depends on the SoH path, so it is not a plan constant; no '
                          're-optimisation under (ii) was run')
        if c is not None and CELLS[c]['kind'] != 'text':
            class_cell(f'T5.n5x0.reopt.{conv}.class', c)
        r2.append(c)
    for k, conv in enumerate(CONVS):
        if conv in ('iii_remaining_life', 'v_remaining_life_plus_converter'):
            r2[k] = reopt_by_plan_constant('n5x0', conv)
            class_cell(f'T5.n5x0.reopt.{conv}.class', r2[k])
            # the added term is -(n5 credit under c) (x0 holds no storage: TV_c(x0) = 0); cross-check against the
            # credit tv_repricing_v1 recorded for the same record
            tvc = src_cell(f'T5.TVc.{conv}.{C1}', P['tv1'], ['per_evaluation_table', n5k[0], 'tv', conv], model='EV')
            const = V(f'T5.n5x0.const.{conv}')
            ck(f'T5 n5-x0 plan constant {conv} == -TV_{conv}(n5_y2030_p1_e4) (tv_repricing_v1 credit; x0 credit 0)',
               abs(const + V(tvc)) <= 1e-6, {'constant': const, 'TV_c': V(tvc)})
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
    pending_pair_formula_checks = []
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
            pending_pair_formula_checks.append(conv)
        elif conv == 'no_tv':
            c = fx_cell('T5.pair.reopt.no_tv', 'equal to T2.pair.noTV', {'pair': 'T2.pair.noTV'}, V('T2.pair.noTV'))
            CELLS[c]['label'] = 're-optimised (settled no-TV run)'
        else:
            c = text_cell(f'T5.pair.reopt.{conv}', '—', reason='not run: no re-optimisation under (ii) was ordered')
        if CELLS[c]['kind'] != 'text':
            class_cell(f'T5.pair.reopt.{conv}.class', c)
        r4.append(c)
    # the formula that fills the n5 - x0 cells reproduces the already-filled (sourced) pair cells
    pred = jload(P['notv_pred'])
    for conv in pending_pair_formula_checks:
        f = reopt_by_plan_constant('pair', conv, check_only=True)
        ck(f'T5 formula reproduces the sourced pair cell {conv}: no-TV re-optimised pair + (fixed {conv} - fixed no-TV) '
           f'== R-conv dF_reopt_vs_reference (tolerance 1e-6 EUR)', abs(V(f) - V(f'T5.pair.reopt.{conv}')) <= 1e-6,
           {'formula': V(f), 'sourced': V(f'T5.pair.reopt.{conv}'), 'diff': V(f) - V(f'T5.pair.reopt.{conv}')})
        pc = src_cell(f'T5.pair.const_recorded.{conv}', P['notv_pred'],
                      ['derived_from_existing_data', 'plan_constants_iii_v_vs_n5_y2030_p1_e4', C125, conv])
        ck(f'T5 pair plan constant {conv} (fixed {conv} - fixed no-TV) == the constant phase2x_notv_v1 recorded '
           f'before its run (tolerance 1e-6 EUR)', abs(V(f'T5.pair.const.{conv}') - V(pc)) <= 1e-6,
           {'mine': V(f'T5.pair.const.{conv}'), 'recorded': V(pc)})
    ck('T5 phase2x_notv_v1 predictions: reference n5_y2030_p1_e4', pred['reference'] == C1
       or (isinstance(pred['reference'], dict) and pred['reference'].get('label') == C1), pred['reference'])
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
        'Re-optimised: the settled run with TV out of the objective. (iii) and (v) add a plan constant to it, because '
        'their credit does not depend on the state of health: ΔF_c(re-optimised) = ΔF_noTV(re-optimised) + '
        '[ΔF_c(fixed dispatch) − ΔF_noTV(fixed dispatch)], where the added term equals −(TV_c(x) − TV_c(y)); x0 holds '
        'no storage, so its credit is 0. The same formula reproduces the pair cells (checked). (ii) is not formed: its '
        'credit depends on the state-of-health path. x0\'s value without TV is read from its (i) record.',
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


# ---- T3 (D1d output) / T6 (D2 output) ------------------------------------------------------------------------------
T3_IMPLEMENTED = True       # D3 part 3: table_T3 builds from the D1d evaluator output and its supplement
T6_IMPLEMENTED = True       # D3 part 2: table_T6 builds from the D2 repricing output (discount_repricing_v1)
T3_ARMS = ('baseline', 'cycling_only', 'no_ageing')   # the evaluator's arm keys (record labels; never displayed)
T3_ROW = {'baseline': 'Cycling and calendar aging', 'cycling_only': 'Cycling aging only',   # v4: author's labels
          'no_ageing': 'No aging'}                                                       # (TASKS.md fefd1673)
T3_ROW_V3 = {'baseline': 'cycling and calendar ageing (case file)', 'cycling_only': 'cycling ageing only',
             'no_ageing': 'no ageing'}   # v3's labels: used only by the v4 predecessor check


def t3_inputs():
    return [P[k] for k in ('d1d', 'd1d_supp') if os.path.isfile(os.path.join(REPO, P[k]))]


def t6_inputs():
    d = os.path.join(REPO, T6_DIR)
    return sorted(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(d, '*.json'))) if os.path.isdir(d) else []


def t3_precheck():
    if len(t3_inputs()) != 2:
        raise Refused(f'T3 (degradation ladder) requested, but {P["d1d"]} and/or {P["d1d_supp"]} is absent (step D1d '
                      f'not done). Emit the available subset with --tables T1,T2,T4,T5,T6.')


def e2(v):
    """2-significant-decimal scientific text in the T4 note's form: leading minus U+2212, exponent without zero padding
    (e.g. −5.06e-36, 1.52e-4)."""
    m, e = f'{v:.2e}'.split('e')
    return f'{m.replace("-", "−")}e{int(e)}'


def table_T3():
    """Degradation ladder at 2x (reference case), EV, settled: the reference unit n7_y2025_p0.25_e1 under the case-file
    ageing (cycling + calendar), cycling ageing only and no ageing, each against the same settled x0 record (D1d
    evaluator output + supplement, commit 4bdb46f5). Form of the earlier manuscript ageing table (Value, Value - I,
    EFC/day, AE, floor binds) with the class vs x0 and min SoH added."""
    import math
    t3_precheck()
    rel, srel, mrel = P['d1d'], P['d1d_supp'], P['d1a_models']
    ev, sp, md = jload(rel), jload(srel), jload(mrel)
    ck('T3 D1d evaluator: 30/30 checks, none failed, no error, not a dry run, every guard verified at 0, pickle 0',
       ev['n_checks'] == 30 and ev['n_failed'] == 0 and 'error' not in ev and ev['dry_run'] is False
       and all(not g['verify_0'] for g in ev['guards'].values()) and ev['pickle_counts'] == {'load': 0, 'loads': 0},
       {k: ev.get(k) for k in ('n_checks', 'n_failed', 'dry_run')})
    ck('T3 D1d supplement: 25/25 checks, none failed, guard verified at 0, pickle 0; predictions M, S1, S2 HELD',
       sp['n_checks'] == 25 and sp['n_failed'] == 0 and not sp['guard_verify_0']
       and sp['pickle_counts'] == {'load': 0, 'loads': 0}
       and all(sp['predictions_scored'][k]['outcome'] == 'HELD' for k in ('M', 'S1', 'S2')),
       {k: sp['predictions_scored'][k]['outcome'] for k in sp['predictions_scored']})
    ck('T3 supplement read this evaluator output (sha256 recorded in the supplement == the input)',
       sp['inputs']['eval']['path'] == rel and sp['inputs']['eval']['sha256'] == INPUTS[rel]['sha256'])
    ck('T3 D1a models check: 65/65, all pass', md['summary']['all_pass'] is True and md['summary']['n_pass'] == 65)
    idx = {t['arm']: i for i, t in enumerate(ev['table'])}
    ridx = {r['label']: i for i, r in enumerate(ev['rows'])}
    ck('T3 evaluator rows: exactly the arms baseline, no_ageing, cycling_only, plan n7_y2025_p0.25_e1',
       sorted(idx) == sorted(T3_ARMS) and sorted(ridx) == sorted(T3_ARMS)
       and all(t['plan'] == UNIT for t in ev['table']), sorted(idx))
    # instance identity: the case-file row and x0 are the 2x settled records T1 reads
    sbl = jload(P['ladder15'])['extra']['settled_by_level']['2.0']
    dfx = jload(P['ladder15'])['extra']['dF_set_vs_x0_by_level']['2.0']
    b_row, x_row = ev['rows'][ridx['baseline']], ev['x0']
    ck('T3 instance: the case-file row and x0 are the 2x settled records of T1 (same eval dirs, same F_set)',
       b_row['eval_dir'] == sbl[UNIT]['eval_dir'] and x_row['eval_dir'] == sbl[X0]['eval_dir']
       and b_row['F_set'] == sbl[UNIT]['F_set'] and x_row['F_set'] == sbl[X0]['F_set'],
       {'baseline': (b_row['eval_dir'], sbl[UNIT]['eval_dir']), 'x0': (x_row['eval_dir'], sbl[X0]['eval_dir'])})
    ck('T3 case-file row: dF_set(unit - x0) == the 2x ladder value (float equality)',
       ev['table'][idx['baseline']]['dF_set_vs_x0'] == dfx[UNIT], [ev['table'][idx['baseline']]['dF_set_vs_x0'],
                                                                   dfx[UNIT]])
    instance = {T3_ROW[a]: {f: ev['rows'][ridx[a]][f] for f in ('eval_dir', 'eval_key', 'record_sha256',
                                                                'candidate_key', 'model_variant_record')}
                for a in T3_ARMS}
    instance['x0 (reference)'] = {f: x_row[f] for f in ('eval_dir', 'eval_key', 'record_sha256', 'candidate_key')}
    # ageing settings: declared calibration, k by formula (checked against D1a), per-arm phi / D-row form from D1a
    cal = ['ess_ageing_baseline_declared', 'calibration']
    Nc = src_cell('T3.cal.cycles_n', rel, cal + ['cycles_n'], note='cycles to end of life (declared calibration)')
    Dc = src_cell('T3.cal.reference_dod_d', rel, cal + ['reference_dod_d'], note='reference depth of discharge')
    Rc = src_cell('T3.cal.eol_retention_r', rel, cal + ['eol_retention_r'], note='end-of-life retention')
    phi_case = src_cell('T3.cal.calendar_retention_per_year', rel, ['ess_ageing_baseline_declared',
                                                                     'calendar_retention_per_year'])
    smin = src_cell('T3.cal.minimum_soh', rel, ['ess_ageing_baseline_declared', 'minimum_soh'])
    kc = fx_cell('T3.k', FORMULAS['T3_k'], {'N': Nc, 'D': Dc, 'R': Rc}, V(Nc) * V(Dc) / (-math.log(V(Rc))))
    kd = src_cell('T3.k_D1a', mrel, ['k_from_formula'], note='k of the D1a model check (same formula)')
    ck('T3 k = N D / (-ln R) equals the D1a k (relative 1e-12) and rounds to 35,851',
       abs(V(kc) - V(kd)) <= 1e-12 * V(kd) and round(V(kc)) == 35851, [V(kc), V(kd)])
    arm_set = {}
    for a in T3_ARMS:
        base = ['arms', UNIT, a, 'esso', '7', 'cohorts', '2025', 'triples']
        trip = dig(md, base)
        arm_set[a] = {'phi': src_cell(f'T3.set.phi.{a}', mrel, base + ['0', 'phi']),
                      'd_row_form': src_cell(f'T3.set.d_row_form.{a}', mrel, base + ['0', 'd_row_form']),
                      'k': src_cell(f'T3.set.k.{a}', mrel, base + ['0', 'k']),
                      'floor': src_cell(f'T3.set.floor_lower.{a}', mrel, base + ['0', 'floor_lower'])}
        ck(f'T3 settings {a}: the same phi, D-row form, k and floor in every block of the live cohort; rows active',
           len({(t['phi'], t['d_row_form'], t['k'], t['floor_lower']) for t in trip.values()}) == 1
           and all(all(t['rows_active_D_SoH_floor']) for t in trip.values()), trip)
        if ev['variants'][a] is not None:
            src_cell(f'T3.set.variant.{a}', rel, ['variants', a])
    ck('T3 settings: case file phi 0.985 with the cycling law at k; cycling only phi 1 with the same law and k; no '
       'ageing phi 1 and D == 0; floor 0.70 in every arm (= declared minimum SoH)',
       V(arm_set['baseline']['phi']) == V(phi_case) == 0.985
       and V(arm_set['baseline']['d_row_form']) == V(arm_set['cycling_only']['d_row_form']) == 'D * 2kE == 365 n avg'
       and V(arm_set['baseline']['k']) == V(arm_set['cycling_only']['k']) == V(kd)
       and V(arm_set['cycling_only']['phi']) == 1.0 and V(arm_set['no_ageing']['phi']) == 1.0
       and V(arm_set['no_ageing']['d_row_form']) == 'D == 0'
       and all(V(arm_set[a]['floor']) == V(smin) == 0.7 for a in T3_ARMS),
       {a: {k: V(c) for k, c in arm_set[a].items()} for a in T3_ARMS})
    ck('T3 variants: case-file row has none; cycling only = calendar retention 1, ageing on; no ageing = ageing off',
       ev['variants']['baseline'] is None and ev['variants']['cycling_only']['calendar_retention_per_year'] == 1.0
       and ev['variants']['cycling_only']['ageing_enabled'] is True
       and ev['variants']['no_ageing']['ageing_enabled'] is False, ev['variants'])
    xi = src_cell('T3.x0_variant_identity', mrel, ['x0_variant_identity'])
    ck('T3 x0 unchanged by the ageing settings: ESSO NL and two stubbed ADMM cycles identical in every variant',
       all(v['esso_nl_identical'] is True and v['stub_admm_nl_and_diagnostics_identical'] is True
           for v in V(xi).values()) and {'no_ageing', 'cycling_only'} <= set(V(xi)), V(xi))
    # rows
    rows, tv_ids, vp_ids = [], {}, {}
    for a in T3_ARMS:
        i = idx[a]
        kp = ['table', i]
        val = src_cell(f'T3.value.{a}', rel, kp + ['value_i'], model='EV')
        Ic = src_cell(f'T3.I.{a}', rel, kp + ['I'], model='EV')
        vmi = fx_cell(f'T3.vmi.{a}', FORMULAS['T3_value_minus_I'], {'value': val, 'I': Ic}, V(val) - V(Ic))
        mrec = src_cell(f'T3.aux.margin_recorded.{a}', rel, kp + ['margin_value_minus_I'], model='EV')
        dF = src_cell(f'T3.dF.{a}', rel, kp + ['dF_set_vs_x0'], model='EV')
        ck(f'T3 {a}: Value - I == evaluator margin (1e-6 EUR) == -dF_set(x - x0) (1e-6 EUR)',
           abs(V(vmi) - V(mrec)) <= 1e-6 and abs(V(vmi) + V(dF)) <= 1e-6, [V(vmi), V(mrec), V(dF)])
        vno = src_cell(f'T3.aux.value_noTV.{a}', rel, kp + ['value_noTV'], model='EV')
        tv_ids[a] = src_cell(f'T3.TV.{a}', rel, kp + ['TV'], model='EV')
        ck(f'T3 {a}: |TV| < 1 EUR and Value with TV == Value without TV (exactly)',
           abs(V(tv_ids[a])) < 1.0 and V(vno) == V(val), [V(tv_ids[a]), V(val), V(vno)])
        cl = class_cell(f'T3.class.{a}', dF)
        fr = src_cell(f'T3.aux.frozen_class.{a}', rel, kp + ['class_settled_vs_x0'])
        ck(f'T3 {a}: report class == the frozen settled classifier class', V(cl) == V(fr), [V(cl), V(fr)])
        vp_ids[a] = src_cell(f'T3.aux.Vpair.{a}', rel, kp + ['V_pair'])
        efc = src_cell(f'T3.efc.{a}', rel, kp + ['EFC_per_day_pv'])
        ae = src_cell(f'T3.ae.{a}', rel, kp + ['AE_pv'])
        ms = src_cell(f'T3.minsoh.{a}', rel, kp + ['min_soh'])
        fl = src_cell(f'T3.floor.{a}', rel, kp + ['floor_binds'])
        for c, dp in ((efc, 4), (ae, 4), (ms, 4)):
            CELLS[c]['display'] = f'{V(c):.{dp}f}'
        CELLS[fl]['display'] = str(V(fl))
        src_cell(f'T3.aux.gross.{a}', rel, kp + ['gross'], model='EV')
        for j, y in enumerate(('2025', '2030', '2035')):
            src_cell(f'T3.aux.block.{a}.{y}.efc_per_day', rel, kp + ['per_block', j, 'efc_per_day'])
            src_cell(f'T3.aux.block.{a}.{y}.soh_end', rel, kp + ['per_block', j, 'soh_end'])
            ck(f'T3 {a}: per-block entry {j} is block year {y}', ev['table'][i]['per_block'][j]['block_year'] == int(y))
        src_cell(f'T3.aux.tstep_ratio.{a}', srel, ['convergence', a, 'terminal_step_over_threshold'])
        src_cell(f'T3.aux.k_star.{a}', srel, ['convergence', a, 'k_star'])
        rows.append({'label': T3_ROW[a], 'cells': [val, vmi, cl, efc, ae, ms, fl]})
    src_cell(f'T3.aux.tstep_ratio.{X0}', srel, ['convergence', X0, 'terminal_step_over_threshold'])
    ck('T3 no-ageing row: SoH 1 in every block (1e-9), AE 1, floor never',
       all(abs(V(f'T3.aux.block.no_ageing.{y}.soh_end') - 1.0) <= 1e-9 for y in ('2025', '2030', '2035'))
       and V('T3.ae.no_ageing') == 1.0 and V('T3.floor.no_ageing') == 'never')
    # ladder steps (aux; in a note), each against the supplement's difference and bar
    steps = {}
    for up, lo in (('cycling_only', 'baseline'), ('no_ageing', 'cycling_only')):
        key = f'{up} - {lo}'
        st = fx_cell(f'T3.step.{up}_minus_{lo}', FORMULAS['T3_ladder_step'],
                     {'upper': f'T3.vmi.{up}', 'lower': f'T3.vmi.{lo}'}, V(f'T3.vmi.{up}') - V(f'T3.vmi.{lo}'))
        sd = src_cell(f'T3.aux.step_recorded.{up}_minus_{lo}', srel, ['ladder_differences', key, 'margin_difference'])
        vp = src_cell(f'T3.aux.step_Vpair.{up}_minus_{lo}', srel, ['ladder_differences', key, 'V_pair'])
        ck(f'T3 ladder step {key}: == the supplement difference (1e-6 EUR); > 0 and |step| > R + 3 kEUR',
           abs(V(st) - V(sd)) <= 1e-6 and V(st) > V('R') + V('BAND'), [V(st), V(sd)])
        steps[(up, lo)] = (st, vp)
    vmax = fx_cell('T3.aux.Vpair_max', 'max over the rows of V_pair(x, x0)', {a: vp_ids[a] for a in T3_ARMS},
                   max(V(c) for c in vp_ids.values()))
    rmax = fx_cell('T3.aux.tstep_ratio_max', 'max over the rows and x0 of the terminal step / threshold',
                   {a: f'T3.aux.tstep_ratio.{a}' for a in T3_ARMS + (X0,)},
                   max(V(f'T3.aux.tstep_ratio.{a}') for a in T3_ARMS + (X0,)))
    # footnotes, each with its sources
    es, ss, ms_ = INPUTS[rel]['sha256'], INPUTS[srel]['sha256'], INPUTS[mrel]['sha256']

    def S(*kp):
        return {'path': rel, 'sha256': es, 'key_path': kp_text(list(kp))}

    def SS(*kp):
        return {'path': srel, 'sha256': ss, 'key_path': kp_text(list(kp))}

    def SM(*kp):
        return {'path': mrel, 'sha256': ms_, 'key_path': kp_text(list(kp))}
    pred_rel = P['d1_pred']
    register(pred_rel)
    foot, fsrc = [], []

    foot.append(
        f'Aging settings. Cycling and calendar aging: cycling-aging calibration C2, k = '
        f'{fmt(V(kc), 0)} (k = N·D/(−ln R) with N = {V(Nc):,} cycles at depth of discharge {V(Dc)} to retention '
        f'{V(Rc)}), calendar retention φ_cal = {V(phi_case)} per year, minimum SoH {V(smin):.2f}. Cycling aging only: '
        f'the same calibration and minimum SoH, φ_cal = 1 (no calendar fade). No aging: no capacity fade '
        f'(degradation fixed at zero, φ_cal = 1, SoH = 1). The rows differ from each other only in these settings: '
        f'same plan, instance, flexibility price (2×), terminal-value convention and K.')
    fsrc.append([S('ess_ageing_baseline_declared'), S('variants'), SM('arms', UNIT),
                 SM('k_from_formula'),
                 {'path': pred_rel, 'sha256': INPUTS[pred_rel]['sha256'],
                  'key_path': '/basis/old_ladder_1x_pre_S56', 'note': 'source of the calibration label C2'}])
    foot.append(
        f'TV(K) of n7_y2025_p0.25_e1 is numerically zero in every row ({e2(V(tv_ids["baseline"]))}, '
        f'{e2(V(tv_ids["cycling_only"]))} and {e2(V(tv_ids["no_ageing"]))} €, in row order), so Value is the same '
        f'with and without the terminal credit.')
    fsrc.append([S('table', idx[a], 'TV') for a in T3_ARMS] + [S('table', idx[a], 'value_noTV') for a in T3_ARMS])
    (s1, v1), (s2, v2) = steps[('cycling_only', 'baseline')], steps[('no_ageing', 'cycling_only')]
    foot.append(
        f'Value = gross(x0) − gross(x) + TV(x) against the settled x0 evaluation at the same price level; Value − I = '
        f'−ΔF(x − x0), the margin over the investment cost I = {fmt(V("T3.I.baseline"), 2)} €. Classes at R = '
        f'{fmt(V("R"), 0)} € with the 3 k€ band; the resolution bars of the differences against x0 are at most '
        f'{fmt(V(vmax), 2)} €. Steps of the ladder: {fmt(V(s1), 2, True)} € (cycling aging only against cycling and '
        f'calendar aging; bar {fmt(V(v1), 2)} €) and {fmt(V(s2), 2, True)} € (no aging against cycling aging only; bar '
        f'{fmt(V(v2), 2)} €). Every evaluation settled at K = {V("K")} with its terminal step at most '
        f'{e2(V(rmax))} of its stopping threshold.')
    fsrc.append([S('table'), SS('ladder_differences'), SS('convergence')])
    foot.append(
        'x0 holds no storage: its built model is identical under the three aging settings (checked on the storage '
        'operators\' models and over two ADMM cycles), so one settled x0 evaluation is the reference of every row.')
    fsrc.append([SM('x0_variant_identity'), S('x0', 'eval_key'), S('x0', 'record_sha256')])
    foot.append(
        'EFC/day: equivalent full cycles per day, average daily throughput / (2 × rated energy); AE: available '
        'energy / rated energy; both PV-weighted over the 2025, 2030 and 2035 blocks with weights 1/1.02^(y − 2025). '
        'min SoH: the lowest end-of-block state of health; floor binds: the first block year whose end-of-block SoH '
        f'is at the minimum SoH ({V(smin):.2f}), "never" if none.')
    fsrc.append([S('old_table_definitions'), S('pv_weights')])
    foot.append(
        'The earlier aging table (data-based prices, 1×, the model before the present formulation) is a different '
        'instance and is not compared with these rows.')
    fsrc.append([{'path': pred_rel, 'sha256': INPUTS[pred_rel]['sha256'], 'key_path': '/basis/old_ladder_1x_pre_S56'}])
    return {'id': 'T3', 'title': 'Degradation ladder at 2× (reference case)',
            'caption': 'Table 3. Value of the reference storage unit n7_y2025_p0.25_e1 (0.25 MVA / 1 MWh at node 7, '
                       'installed 2025) against x0 under three aging settings, expected-profile model at 2× '
                       f'(reference case), settled at K = {V("K")}.',
            'convention': convention_line('Value = gross(x0) − gross(x) + TV(x); Value − I = −ΔF(x − x0).'),
            'columns': ['aging', 'Value, €', 'Value − I, €', 'class vs x0', 'EFC/day (PV-weighted)',
                        'AE (PV-weighted)', 'min SoH', 'floor binds'],
            'rows': rows, 'footnotes': foot, 'footnote_sources': fsrc, 'instance': instance,
            'aux_cells': sorted(c for c in CELLS if c.startswith('T3.aux.') or c.startswith('T3.step.')),
            'source_commit': '4bdb46f5 (D1d evidence, evaluator v2 and supplement); evaluator fix c636748f; '
                             'supplement 51a23c50; D1a models 3b8d68db/df727f28',
            'display_rulings': [{'version': 'v4', 'source': 'TASKS.md, commit fefd1673 (author, T3 labels)',
                                 'ruling': 'row labels "Cycling and calendar aging" / "Cycling aging only" / "No aging" '
                                           '(no "case file"); caption, column header and notes use these labels and '
                                           'the "aging" spelling; values unchanged',
                                 'v3_row_labels': dict(T3_ROW_V3), 'v4_row_labels': dict(T3_ROW)}]}


def t6_precheck():
    if P['d2'] not in t6_inputs():
        raise Refused(f'T6 (discount-rate table) requested, but {P["d2"]} is absent (step D2 not done). '
                      f'Emit the available subset with --tables T1,T2,T4,T5.')


D2_PLANS = ('x0', 'unit', 'n5')
T6_ONE_SIDED_DISPLAY = 'not established (fixed operation)'   # v4: Expert ruling on T6 (TASKS.md fefd1673)
PCT = {0.0: '0', 0.02: '2', 0.05: '5', 0.08: '8'}


def table_T6():
    """Discount-rate table, 2x reference case, EV, operation fixed at the 2 % settled dispatch (D2 output). Form of the
    manuscript's tab:res_year_ladder (b) (Value, Value - I) with value/I beside (Planner ruling 3 on D2)."""
    import math
    t6_precheck()
    rel = P['d2']
    d2 = jload(rel)
    res = d2['result']
    ck('T6 D2 output: all_pass true, 115/115 checks, no failed check, no error, guards 0 and pickle 0',
       d2['all_pass'] is True and d2['n_checks'] == 115 and d2['failed_checks'] == [] and d2['error'] is None
       and all(all(v == 0 for v in g['counts'].values()) and g['verify_0_failures'] == []
               for g in d2['solve_profile_guards'].values())
       and d2['pickle_guard'] == {'load': 0, 'loads': 0})
    ck('T6 D2 output: rates [0, 0.02, 0.05, 0.08]; production rate 0.02 == the tables\' r',
       d2['rates'] == [0.0, 0.02, 0.05, 0.08] and d2['production_rate'] == 0.02 == V('r_disc'))
    lab = {k: res['instance'][k]['label'] for k in D2_PLANS}
    ck('T6 D2 instance labels: x0, n7_y2025_p0.25_e1, n5_y2030_p1_e4; 2x; 300 cycles; one case',
       lab == {'x0': X0, 'unit': UNIT, 'n5': C1}
       and all(res['instance'][k]['flex_price_multiplier'] == 2.0 and res['instance'][k]['cycles_run'] == V('K')
               for k in D2_PLANS)
       and len({res['instance'][k]['case_sha256'] for k in D2_PLANS}) == 1, lab)
    # instance identity: the D2 records are the 2x settled records of T1 (same eval dirs)
    sbl = jload(P['ladder15'])['extra']['settled_by_level']['2.0']
    same = {k: res['instance'][k]['eval_dir'] == sbl[lab[k]]['eval_dir'] for k in D2_PLANS}
    ck('T6 instance: each D2 record is the 2x settled record T1 reads (same eval dir)', all(same.values()),
       {k: (res['instance'][k]['eval_dir'], sbl[lab[k]]['eval_dir']) for k in D2_PLANS})
    instance = {lab[k]: {f: res['instance'][k][f] for f in ('eval_key', 'record_sha256', 'eval_dir', 'case',
                                                           'case_sha256', 'candidate_key')} for k in D2_PLANS}
    B = src_cell('T6.B', P['case_ess'], ['budget'], note='case file budget B (EUR)')
    rows, ratio_go, over_B = [], {}, []
    for i, row in enumerate(res['table']):
        r = row['rate']
        rp = PCT[r]
        for k in D2_PLANS:
            kp = ['result', 'table', i, 'plans', k]
            cid = {f: src_cell(f'T6.{f}.{rp}.{lab[k]}', rel, kp + [f], model='EV') for f in ('I', 'gross', 'TV', 'F')}
            ck(f'T6 r={rp} % {lab[k]}: F == I + gross - TV (tolerance 1e-6 EUR)',
               abs(V(cid['I']) + V(cid['gross']) - V(cid['TV']) - V(cid['F'])) <= 1e-6)
            inb = src_cell(f'T6.I_within_budget.{rp}.{lab[k]}', rel, kp + ['I_within_budget'])
            ck(f'T6 r={rp} % {lab[k]}: recorded I_within_budget == (I <= B)', V(inb) == (V(cid['I']) <= V(B)))
            if not V(inb):
                over_B.append((rp, lab[k]))
                CELLS[cid['I']]['display'] = f'{fmt(V(cid["I"]), 2)} ‡'
            if r == 0.02 and f'T1.F.2.0.{lab[k]}' in CELLS:
                ck(f'T6 r=2 % {lab[k]}: F == T1 settled F_set at 2x (tolerance 1e-6 EUR)',
                   abs(V(cid['F']) - V(f'T1.F.2.0.{lab[k]}')) <= 1e-6, {'T6': V(cid['F']),
                                                                       'T1': V(f'T1.F.2.0.{lab[k]}')})
            plan_txt = text_cell(f'T6.plan.{rp}.{lab[k]}', lab[k])
            if k == 'x0':
                dash = [text_cell(f'T6.{f}.{rp}.{X0}', '—', reason='reference plan') for f in
                        ('dF', 'class', 'value', 'vmi', 'ratio')]
                rows.append({'label': f'{rp} %', 'cells': [plan_txt, cid['I'], cid['gross'], cid['TV'], cid['F'],
                                                          *dash[:2], *dash[2:]]})
                continue
            x0F, x0g = f'T6.F.{rp}.{X0}', f'T6.gross.{rp}.{X0}'
            dF = fx_cell(f'T6.dF.{rp}.{lab[k]}', FORMULAS['T6_dF'], {'F_x': cid['F'], 'F_x0': x0F},
                         V(cid['F']) - V(x0F))
            val = fx_cell(f'T6.value.{rp}.{lab[k]}', FORMULAS['T6_value'],
                          {'gross_x0': x0g, 'gross_x': cid['gross'], 'TV_x': cid['TV']},
                          V(x0g) - V(cid['gross']) + V(cid['TV']))
            vmi = fx_cell(f'T6.vmi.{rp}.{lab[k]}', FORMULAS['T6_value_minus_I'], {'value': val, 'I': cid['I']},
                          V(val) - V(cid['I']))
            rat = fx_cell(f'T6.ratio.{rp}.{lab[k]}', FORMULAS['T6_value_to_cost'], {'value': val, 'I': cid['I']},
                          V(val) / V(cid['I']))
            CELLS[rat]['display'] = f'{V(rat):.4f}'
            rgo = src_cell(f'T6.aux.ratio_gross_only.{rp}.{lab[k]}', rel, kp + ['value_to_cost_gross_only'], model='EV')
            ratio_go[(rp, lab[k])] = rgo
            rec = row['plans'][k]
            ck(f'T6 r={rp} % {lab[k]}: dF, Value, Value - I, value/I == D2 recorded (tolerance 1e-6 EUR / 1e-12); '
               f'Value - I == -dF (1e-6 EUR)',
               abs(V(dF) - rec['dF_vs_x0']) <= 1e-6 and abs(V(val) - rec['value']) <= 1e-6
               and abs(V(vmi) - rec['value_minus_I']) <= 1e-6 and abs(V(rat) - rec['value_to_cost']) <= 1e-12
               and abs(V(vmi) + V(dF)) <= 1e-6,
               {'dF': (V(dF), rec['dF_vs_x0']), 'value': (V(val), rec['value']),
                'vmi': (V(vmi), rec['value_minus_I']), 'ratio': (V(rat), rec['value_to_cost'])})
            cmp_key = f'{k}_minus_x0'
            ck(f'T6 r={rp} % {lab[k]} - x0: dF == D2 comparisons[{cmp_key}].dF (tolerance 1e-6 EUR)',
               abs(V(dF) - row['comparisons'][cmp_key]['dF']) <= 1e-6)
            cl = class_cell(f'T6.class.{rp}.{lab[k]}', dF)
            if V(dF) > 0:
                # v4 (Expert ruling on T6, TASKS.md fefd1673): a positive fixed-operation dF vs x0 is one-sided (an upper
                # bound on the re-optimised dF), so the class is not established; the cell value stays the face-value
                # classifier output (v3: displayed f'{value} §')
                CELLS[cl]['one_sided'] = True
                CELLS[cl]['display'] = T6_ONE_SIDED_DISPLAY
                CELLS[cl]['display_rule'] = ('v4: one-sided (fixed-operation dF > 0 bounds the re-optimised dF from '
                                             'above) -> displayed "not established (fixed operation)"; value = '
                                             'face-value report_class, unchanged (Expert ruling on T6, TASKS.md '
                                             'fefd1673)')
            rows.append({'label': f'{rp} %', 'cells': [plan_txt, cid['I'], cid['gross'], cid['TV'], cid['F'], dF, cl,
                                                      val, vmi, rat]})
    ck('T6 budget: exactly one plan-rate above B, n5_y2030_p1_e4 at 0 %', over_B == [('0', C1)], over_B)
    # every |dF| beyond R + band (D2 report states it); resolution bars far below R
    allf = [V(f'T6.dF.{PCT[r]}.{lab[k]}') for r in d2['rates'] for k in ('unit', 'n5')]
    ck('T6 every |dF vs x0| >= R + BAND', all(abs(x) >= V('R') + V('BAND') for x in allf), allf)
    # ---- aux cells (in tables.json; reproduced against the D2 report; not rendered in the main table)
    aux = []
    for i, row in enumerate(res['table']):
        rp = PCT[row['rate']]
        aux.append(diff_cell(f'T6.aux.n5_minus_unit.{rp}', f'T6.F.{rp}.{C1}', f'T6.F.{rp}.{UNIT}', model='EV'))
        ck(f'T6 aux r={rp} %: n5 - unit dF == D2 comparisons n5_minus_unit (1e-6 EUR)',
           abs(V(aux[-1]) - row['comparisons']['n5_minus_unit']['dF']) <= 1e-6)
        for cmp_key in ('unit_minus_x0', 'n5_minus_x0'):
            aux.append(src_cell(f'T6.aux.pairbar.{cmp_key}.{rp}', rel,
                                ['result', 'table', i, 'comparisons', cmp_key, 'resolution_bar_sum_conservative']))
    for cmp_key in ('unit_minus_x0', 'n5_minus_x0'):
        ids = {PCT[r]: f'T6.aux.pairbar.{cmp_key}.{PCT[r]}' for r in d2['rates']}
        aux.append(fx_cell(f'T6.aux.pairbar_max.{cmp_key}', 'max over r of the conservative pair bar', ids,
                           max(V(c) for c in ids.values())))
    for k in D2_PLANS:
        aux.append(src_cell(f'T6.aux.bar.{lab[k]}', rel, ['result', 'bars', 'bar_per_record', k]))
        aux.append(src_cell(f'T6.aux.tstep_ratio.{lab[k]}', rel,
                            ['result', 'bars', 'terminal_steps', k, 'terminal_step_over_threshold']))
    for rk in res['tv_terminal_discount_by_rate']:
        aux.append(src_cell(f'T6.aux.discT.{PCT[float(rk)]}', rel, ['result', 'tv_terminal_discount_by_rate', rk]))
    coh = res['undiscounted_inputs']['n5']['TV_cohorts_at_2pct']
    ck('T6 aux: n5 has exactly one TV cohort (node 5, 2030)', len(coh) == 1 and coh[0]['node'] == '5'
       and coh[0]['investment_year'] == 2030)
    for f in ('expected_energy_cost_installation_year_eur_per_mwh', 'soh_terminal', 'residual_energy_mwh'):
        aux.append(src_cell(f'T6.aux.n5_cohort.{f}', rel, ['result', 'undiscounted_inputs', 'n5', 'TV_cohorts_at_2pct',
                                                            0, f]))
    aux.append(src_cell('T6.aux.I_undiscounted.n5', rel, ['result', 'undiscounted_inputs', 'n5',
                                                          'I_undiscounted_per_cohort', '5|2030',
                                                          'undiscounted_expected_cost_eur'], model='EV'))
    ck('T6 aux: I(n5; 0 %) == undiscounted I of the 2030 cohort (1e-6 EUR)',
       abs(V('T6.aux.I_undiscounted.n5') - V(f'T6.I.0.{C1}')) <= 1e-6)
    for cmp_key in ('unit_minus_x0', 'n5_minus_x0'):
        for j, e in enumerate(res['decomposition'][cmp_key]):
            rp = PCT[e['rate']]
            base = ['result', 'decomposition', cmp_key, j]
            aux.append(src_cell(f'T6.aux.dec.{cmp_key}.{rp}.dI', rel, base + ['dI'], model='EV'))
            aux.append(src_cell(f'T6.aux.dec.{cmp_key}.{rp}.minus_dTV', rel, base + ['minus_dTV'], model='EV'))
            for y in ('2025', '2030', '2035'):
                aux.append(src_cell(f'T6.aux.dec.{cmp_key}.{rp}.dgross_{y}', rel, base + ['dgross_by_year', y],
                                    model='EV'))
            parts = (V(f'T6.aux.dec.{cmp_key}.{rp}.dI') + V(f'T6.aux.dec.{cmp_key}.{rp}.minus_dTV')
                     + sum(V(f'T6.aux.dec.{cmp_key}.{rp}.dgross_{y}') for y in ('2025', '2030', '2035')))
            x = 'n7_y2025_p0.25_e1' if cmp_key == 'unit_minus_x0' else C1
            ck(f'T6 aux decomposition {cmp_key} r={rp} %: dI - dTV + sum_y dgross_y == T6 dF (1e-4 EUR)',
               abs(parts - V(f'T6.dF.{rp}.{x}')) <= 1e-4, {'parts': parts, 'dF': V(f'T6.dF.{rp}.{x}')})
            if rp == '2':
                for y, kinds in e['dgross_by_year_and_kind'].items():
                    for kind in kinds:
                        aux.append(src_cell(f'T6.aux.net.{cmp_key}.{y}.{kind}', rel,
                                            base + ['dgross_by_year_and_kind', y, kind], model='EV'))
    be = {}
    for cmp_key in ('unit_minus_x0', 'n5_minus_x0', 'n5_minus_unit'):
        src_cell(f'T6.be.{cmp_key}.roots', rel, ['result', 'break_even', cmp_key, 'roots_fixed_operation'])
        src_cell(f'T6.be.{cmp_key}.roots_in_grid', rel, ['result', 'break_even', cmp_key, 'roots_within_0_to_8pct'])
        be[cmp_key] = V(f'T6.be.{cmp_key}.roots')
    ck('T6 break-even: unit - x0 one root inside the grid; n5 - x0 one root, outside the grid; n5 - unit none',
       len(be['unit_minus_x0']) == 1 and V('T6.be.unit_minus_x0.roots_in_grid') == be['unit_minus_x0']
       and len(be['n5_minus_x0']) == 1 and V('T6.be.n5_minus_x0.roots_in_grid') == [] and be['n5_minus_x0'][0] > 0.08
       and be['n5_minus_unit'] == [], be)
    for cmp_key in ('unit_minus_x0', 'n5_minus_x0'):
        fx_cell(f'T6.be.{cmp_key}.pct', '100 x the single fixed-operation root', {'roots': f'T6.be.{cmp_key}.roots'},
                100.0 * be[cmp_key][0])
    # signs, as the footnote states them (computed, then checked against D2's recorded signs)
    sg = {cmp_key: {PCT[r]: ('−' if V(f'T6.dF.{PCT[r]}.{x}') < 0 else '+') for r in d2['rates']}
          for cmp_key, x in (('unit_minus_x0', UNIT), ('n5_minus_x0', C1))}
    ck('T6 signs of dF vs x0 == D2 break_even signs_at_rates',
       all(sg[c][PCT[float(r)]] == ('−' if v == '-' else '+')
           for c in sg for r, v in res['break_even'][c]['signs_at_rates'].items()), sg)
    ck('T6 signs: n5 - x0 negative at every rate; unit - x0 negative at 0 and 2 %, positive at 5 and 8 %',
       set(sg['n5_minus_x0'].values()) == {'−'}
       and sg['unit_minus_x0'] == {'0': '−', '2': '−', '5': '+', '8': '+'}, sg)
    # ---- footnotes, each with its sources in D2's output (and the D2 report where the JSON does not state it)
    d2s = INPUTS[rel]['sha256']
    rep_sha = sha256(os.path.join(REPO, D2_REPORT))

    def S(*kp):
        return {'path': rel, 'sha256': d2s, 'key_path': kp_text(list(kp))}
    be_u, be_n = V('T6.be.unit_minus_x0.pct'), V('T6.be.n5_minus_x0.pct')
    be_u_lb = math.floor(10.0 * be_u) / 10.0     # FORMULAS['T6_break_even_display'] (v4)
    ck('T6 note 1 break-even display: floor(10 r*)/10 <= r* and reads 3.3 (Expert ruling: "at least 3.3 %")',
       be_u_lb <= be_u and f'{be_u_lb:.1f}' == '3.3', [be_u, be_u_lb])
    foot, fsrc = [], []
    foot.append(
        'Fixed operation: each rate re-weights the settled 2 % evaluation of each plan — dispatch, interface flows, '
        'storage throughput, state-of-health path and terminal state of health are held at the 2 % record; only the '
        'discount weights of the operating cost, the investment cost and the terminal credit change. The rate enters '
        'the operating problem only through objective weights (the budget row constrains the plan, not its operation), '
        'so the 2 % operation is feasible at every rate and F(r) at fixed '
        'operation is an upper bound on each plan\'s re-optimised F(r). x0 holds no storage: its operation separates '
        'by year and representative day, so its reweighting is exact. ΔF(x − x0) at fixed operation therefore bounds '
        'the re-optimised ΔF from above: n5_y2030_p1_e4 − x0 is negative at every rate and remains negative after '
        're-optimisation; n7_y2025_p0.25_e1 − x0 is negative at 0 and 2 % and remains negative there; its positive '
        'values at 5 and 8 % are one-sided and do not establish the sign after re-optimisation; its break-even rate is '
        f'at least {be_u_lb:.1f} % (the fixed-operation break-even is a lower bound on the re-optimised one). The '
        'separability '
        'premise for x0 (no constraint row couples years or days) was inspected, not exhaustively verified. The bound '
        'refers to a global re-optimisation; the 2 % operation is the settled ADMM iterate, not an exact optimum.')
    fsrc.append([S('result', 'caveat_fixed_operation'), S('result', 'break_even', 'unit_minus_x0'),
                 S('result', 'break_even', 'n5_minus_x0', 'signs_at_rates'),
                 {'path': D2_REPORT, 'sha256': rep_sha, 'section': 'Not confirmed, item 1 (premise inspected, not '
                  'exhaustively); Planner ruling 1 on D2, TASKS.md D2 line (commit 36bf821c)'},
                 {'cell': 'T6.be.unit_minus_x0.pct', 'formula': FORMULAS['T6_break_even_display'],
                  'note': 'v4: break-even displayed as "at least 3.3 %" (Expert ruling on T6, TASKS.md fefd1673); the '
                          'sourced root stays in the cell'}])
    foot.append(
        f'‡ I(n5_y2030_p1_e4; 0 %) = {fmt(V(f"T6.I.0.{C1}"), 2)} € > B = {fmt(V(B), 0)} € (case file): the plan is not '
        'admissible to a search at 0 %; it is priced here at fixed operation as ordered. Every other entry has '
        'I(r) ≤ B.')
    fsrc.append([S('result', 'table', 0, 'plans', 'n5', 'I'), S('result', 'table', 0, 'plans', 'n5', 'I_within_budget'),
                 S('result', 'budget_note'),
                 {'path': P['case_ess'], 'sha256': INPUTS[P['case_ess']]['sha256'], 'key_path': '/budget'}])
    foot.append(
        'n5_y2030_p1_e4 − x0 keeps its sign on the grid; its closed-form fixed-operation ΔF(r) crosses zero at '
        f'{be_n:.2f} %, outside the grid (fixed operation).')
    fsrc.append([S('result', 'break_even', 'n5_minus_x0'), S('result', 'break_even_note')])
    foot.append(
        'Value = gross(x0) − gross(x) + TV(x) = I − ΔF, so Value − I = −ΔF; value/I = Value / I(r). I(r) is discounted '
        'from the installation year (constant in r for the 2025 unit; (1 + r)^−5 for the 2030 plan); TV(r) depends on '
        'r only through the terminal discount (1 + r)^−15.')
    fsrc.append([S('result', 'formula', 'value'), S('result', 'formula', 'I'), S('result', 'formula', 'TV')])
    foot.append(
        'The discount-rate rows of the earlier manuscript table (tab:res_year_ladder, panel (b)) are a different '
        'instance — single scenario, data-based prices (1×), the objective '
        'before the present formulation — and are not compared with these rows. The definition of Value is the same; '
        'for n5_y2030_p1_e4, installed in 2030, I(r) is discounted from 2030 and Value includes TV(r).')
    fsrc.append([S('result', 'old_tables', 'new_vs_old_definition'), S('result', 'old_tables', 'manuscript'),
                 S('result', 'old_tables', 'definition_common')])
    foot.append(
        f'Classes at R = {fmt(V("R"), 0)} € with the 3 k€ band, on the fixed-operation ΔF vs x0; where that ΔF is '
        f'positive it is one-sided (note 1), and the class is "{T6_ONE_SIDED_DISPLAY}". '
        f'Every |ΔF| exceeds R + 3 k€; the conservative resolution bars of the differences are at most '
        f'{fmt(V("T6.aux.pairbar_max.n5_minus_x0"), 2)} € (n5_y2030_p1_e4 − x0) and '
        f'{fmt(V("T6.aux.pairbar_max.unit_minus_x0"), 2)} € (n7_y2025_p0.25_e1 − x0).')
    fsrc.append([S('result', 'bars'), S('result', 'table', 0, 'comparisons')])
    conv = ('Objective convention: F(r) = I(x; r) + gross(r) − TV(r), € of total discounted planning cost at rate r; '
            'gross = operational cost with the interface settlement excluded in full; TV = terminal-value credit, '
            'convention (i); 2× reference case, expected-profile (EV) model; operation fixed at the settled 2 % '
            f'evaluations (K = {V("K")}); the production rate is 2 %, the other rates are a sensitivity; ΔF = F(x) − '
            'F(x0) at the same rate.')
    return {'id': 'T6', 'title': 'Discount-rate sensitivity at 2× (reference case), fixed operation',
            'caption': 'Table 6. Total planning cost of x0, the reference unit n7_y2025_p0.25_e1 and the selected plan '
                       'n5_y2030_p1_e4 at four discount rates, with ΔF against x0, the value of storage (Value), its '
                       'margin over investment (Value − I) and value/I; expected-profile model at 2×, operation fixed '
                       'at the settled 2 % evaluations.',
            'convention': conv,
            'columns': ['r', 'plan', 'I, €', 'gross, €', 'TV, €', 'F, €', 'ΔF vs x0, €', 'class', 'Value, €',
                        'Value − I, €', 'value/I'],
            'rows': rows, 'footnotes': foot, 'footnote_sources': fsrc, 'instance': instance,
            'aux_cells': aux,
            'source_commit': '864a1b37 (D2); Planner rulings 36bf821c',
            'display_rulings': [{'version': 'v4', 'source': 'TASKS.md, commit fefd1673 (Expert ruling on T6)',
                                 'ruling': 'reading confirmed; the reference unit\'s 5 % and 8 % class cells are '
                                           'one-sided -> "not established (fixed operation)", not "worse"; break-even '
                                           'stated as "at least 3.3 %"; values unchanged',
                                 'cells': sorted(c for c in CELLS if c.startswith('T6.class.')
                                                 and CELLS[c].get('one_sided'))}]}


# ==== tables v5 (TASKS.md "Expert decision on handback 87919bf1", 2026-12-10) =========================================
# Every v5 addition is gated by V5 (set by --v5): with V5 False the generator runs the v4 path unchanged (the v4
# reproduction is compared byte for byte by --compare-v4). v5 adds, from committed records only:
#   T1: the four cells empty in v4 (0.5x: n5_y2030_p1_e4, n5_y2030_p1.25_e4, n9_y2030_p1_e4; 1x: n9_y2030_p1_e4), their F
#       cells and their classes in both forms (reporting class = the cell value; frozen classifier = a separate field);
#       the pair comparisons at 0.5x and the node-9 pairs at 1x as aux cells (reporting and frozen classes in separate
#       cells), all read from the t5fill evaluator output (map_record / classify_settled values, never recomputed);
#   T2: the node-9 plan row, the two node-9 pair rows, and two columns (V(x, x'), frozen-classifier class);
#   display: manuscript price labels (record level 1.0/1.5/2.0/3.0 -> 0.5x/0.75x/1x/1.5x), manuscript table numbers,
#       manuscript plan names (identifiers stay in tables.json), and the Expert's distinction between the within-R
#       converter alternative and the unresolved node-9 comparison (V5_TEXT_EDITS; v5_dynamic_edits).
V5 = False
SCHEMA_V5 = 'p515_s56_manuscript_tables_v5'
T5FILL = f'{REL}/t5fill_v1_eval/t5fill_eval.json'
T5FILL_REPORT = 'P5_15_S56_T5FILL_RESULT_REPORT.md'
T5FILL_HANDBACK = 'P5_15_S56_T5FILL_HANDBACK_2026-12-10.md'
V5_PRED = f'{REL}/manuscript_tables_v4/tables.json'
V4_DIR = f'{REL}/manuscript_tables_v4'
# (record level, plan) -> (t5fill root, id of the comparison against x0 in t5fill_eval.json)
V5_NEW_T1 = {('1.0', C1): ('A', 'A.n5_p1-x0'), ('1.0', C125): ('A', 'A.n5_p1.25-x0'), ('1.0', N9): ('A', 'A.n9-x0'),
             ('2.0', N9): ('B', 'B.n9-x0')}
V5_FILLED = sorted(f'T1.dF.{lev}.{lab}' for lev, lab in V5_NEW_T1)
# pair aux cells: (cell id, record level, x, y, t5fill comparison id); dF = F(x) - F(y)
V5_PAIRS = (('T1.n.1.0.p125_minus_p1', '1.0', C125, C1, 'A.n5_p1.25-n5_p1'),
            ('T1.n.1.0.n9_minus_p1', '1.0', N9, C1, 'A.n9-n5_p1'),
            ('T1.n.2.0.n9_minus_p1', '2.0', N9, C1, 'B.n9-n5_p1'),
            ('T1.n.2.0.n9_minus_p125', '2.0', N9, C125, 'B.n9-n5_p1.25'))
V5_PRICE_LABELS = {'1.0': '0.5×', '1.5': '0.75×', '2.0': '1×', '3.0': '1.5×'}   # record level -> manuscript label
V5_MULT = {'1': '0.5', '1.5': '0.75', '2': '1', '3': '1.5'}   # v4 displayed multiplier -> manuscript multiplier
V5_TABLE_NO = {'1': '5', '2': '6', '3': '7', '4': '8', '5': '9', '6': '10'}   # Overleaf 9698d54 table numbering
V5_PLAN_NAMES = ((C125, '1.25 MVA/4 MWh, node 5, 2030'), (C1, '1 MVA/4 MWh, node 5, 2030'),
                 (N9, '1 MVA/4 MWh, node 9, 2030'), (UNIT, '0.25 MVA/1 MWh, node 7, 2025'))
V5_NO_STORAGE = '𝟎'           # the manuscript's no-storage plan (bold zero); whole-cell 'x0' reads 'no storage'
# phrase rules, applied in order after the multiplier relabel (old-label phrases already carry the new multipliers)
V5_PHRASES = (('multiples of the data-based prices', 'multiples of the reference flexibility prices'),
              ('× the data-based flexibility prices', '× the reference flexibility prices'),
              ('data-based-price result', 'half-reference-price result'),
              ('data-based prices', 'half the reference prices'),
              (' (data-based)', ''),
              ('1× reference case', '1× (reference prices)'),
              ('(reference case)', '(reference prices)'),
              ('gross_operational_cost', 'gross'),
              ('V_pair', 'V(x, x′)'))
# patterns no displayed v5 table text may contain (internal code names, retired labels, internal table ids)
V5_CODE_PATTERNS = (r'n\d+_y\d{4}_p', r'(?<![\w])x0(?![\w])', r'aa_enabled', r'gross_operational_cost', r'tab:',
                    r'V_pair', r'e_EV', r'data-based', r'reference case', r'\bC2\b', r'(?<![\d.])[23]×',
                    r'\bT[1-6]\b', r'tables\.json', r'\brlf\b', r'disc_T', r'E_m\[')
# static field edits: (table, field) -> [(old, new)], applied after the multiplier/table-number relabel and before the
# plan-name and phrase rules; each old must occur exactly once in the relabelled v4 field
V5_TEXT_EDITS = {
    ('T1', 'footnote 3'): [('At 1.5×, n5_y2030_p1.25_e4 is', 'At 1.5×, the plan n5_y2030_p1.25_e4 is'),
                           ('above n5_y2030_p1_e4 (class', 'above the plan n5_y2030_p1_e4 (class'),
                           ('and n9_y2030_p1_e4 is', 'and the plan n9_y2030_p1_e4 is')],
    ('T1', 'footnote 6'): [('it is equal and recorded in tables.json with its V_pair (V_pair ', 'the two are equal (V_pair '),
                           ('cells without one: n5_y2030_p1.25_e4 at 1×.',
                            'cells without one: n5_y2030_p1.25_e4 at 1×. Notes 4 and 7 state both classes, separately; '
                            'they differ only for the node-9 comparisons at 1×.')],
    ('T2', 'title'): [('its indistinguishable set', 'its alternatives')],
    ('T2', 'caption'): [('The plan selected at 1× (n5_y2030_p1_e4: 1 MVA / 4 MWh at node 5, installed 2030) and the plan '
                         'indistinguishable from it (n5_y2030_p1.25_e4), expected-profile model, settled.',
                         'The plan selected at 1× (1 MVA / 4 MWh at node 5, installed 2030; the numerically lowest), its '
                         'converter alternative (1.25 MVA / 4 MWh at node 5, 2030; within R of it) and the node-9 '
                         'alternative (1 MVA / 4 MWh at node 9, 2030; not resolved from it), expected-profile model, '
                         'settled.')],
    ('T2', 'column 6'): [('class', 'reporting class')],
    ('T2', 'footnote 1'): [('The two plans form one indistinguishable set at 1×: their difference is',
                            'The selected plan and its converter alternative are indistinguishable at the stated '
                            'resolution at 1× (|ΔF| < R): their difference is')],
    ('T3', 'caption'): [('reference storage unit n7_y2025_p0.25_e1 (0.25 MVA / 1 MWh at node 7, installed 2025)',
                         'reference storage unit (0.25 MVA / 1 MWh at node 7, installed 2025)')],
    ('T3', 'footnote 1'): [('cycling-aging calibration C2, k =', 'cycling-aging calibration, k =')],
    ('T3', 'footnote 2'): [('TV(K) of n7_y2025_p0.25_e1 is', 'TV(K) of the reference unit is')],
    ('T4', 'footnote 2'): [("n5_y2030_p1_e4 (SP) is reported at production's certification cycle",
                            'The selected plan (SP) is reported at its certification cycle')],
    ('T4', 'footnote 4'): [('(aa_enabled false on all', '(disabled on all'),
                           ('the EV exit error e_EV was measured', 'the EV exit error was measured')],
    ('T4', 'footnote 5'): [('TV of n7_y2025_p0.25_e1 is', 'TV of the reference unit is')],
    ('T5', 'footnote 1'): [(' (production credit)', ''),
                           ('plus the converter residual disc_T E_m[c^S] rlf P', 'plus a converter residual value')],
    ('T5', 'footnote 4'): [('so the two plans are reported as one indistinguishable set (Table 6).',
                            'so the converter alternative is not resolved from the selected plan under these '
                            'conventions either (Table 6).')],
    ('T6', 'caption'): [('x0, the reference unit n7_y2025_p0.25_e1 and the selected plan n5_y2030_p1_e4',
                         'no storage (𝟎), the reference unit (0.25 MVA/1 MWh, node 7, 2025) and the selected plan '
                         '(1 MVA/4 MWh, node 5, 2030)')],
    ('T6', 'footnote 5'): [('(tab:res_year_ladder, panel (b))', '(panel (b))'),
                           ('for n5_y2030_p1_e4, installed in 2030', 'for the selected plan, installed in 2030')],
}
V5_CREATED = []       # ids of the cells the v5 functions create (the predecessor diff requires added == this list)
V5_TEXT_LOG = []      # every displayed v4 text field with its v5 text and the field edits applied
V5_FORMULAS = {
    'frozen_class': 'class_settled_frozen = P.classify_settled(x, y, R) as recorded by the t5fill evaluator '
                    '(p515_s56_t5fill_eval.py) in t5fill_eval.json; read, never recomputed; kept in a field or cell '
                    'separate from the reporting class',
    'display_v5': 'displayed text = terms(edits(relabel(v4 text))): relabel = record-level multipliers 1x/1.5x/2x/3x -> '
                  '0.5x/0.75x/1x/1.5x and table numbers 1-6 -> 5-10 (one simultaneous pass); edits = V5_TEXT_EDITS and '
                  'v5_dynamic_edits (each old text exactly once); terms = V5_PHRASES, then V5_PLAN_NAMES, then x0 -> '
                  'bold zero (a whole-cell x0 reads "no storage")',
}


def v5_reg(cid):
    V5_CREATED.append(cid)
    return cid


def canon(o):
    """Bitwise-comparable form of a JSON value: every float by its hex form (so 0.0 != -0.0 and no tolerance)."""
    if isinstance(o, float):
        return ['<float>', o.hex()]
    if isinstance(o, dict):
        return {k: canon(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [canon(v) for v in o]
    return o


def same_bits(a, b):
    return json.dumps(canon(a), sort_keys=True) == json.dumps(canon(b), sort_keys=True)


def v5_cmp(cmp_id):
    ev = jload(T5FILL)
    hits = [i for i, c in enumerate(ev['comparisons']) if c['id'] == cmp_id]
    if len(hits) != 1:
        raise Refused(f'{T5FILL}: {len(hits)} comparisons with id {cmp_id!r}')
    return hits[0], ev['comparisons'][hits[0]]


def v5_src(rel, kp):
    return {'path': rel, 'sha256': INPUTS[rel]['sha256'], 'key_path': kp_text(kp)}


def v5_name(lab):
    for code, name in V5_PLAN_NAMES:
        if lab == code:
            return name
    return 'no storage' if lab == X0 else lab


def v5_inputs_check():
    ev = jload(T5FILL)
    v4sha = sha256(os.path.join(REPO, V5_PRED))
    ck('v5 t5fill evaluator output: all_checks_ok, no failed check, guard verify(0) empty, pickle 0, and it read the v4 '
       'tables.json this version extends (sha256 equal)',
       ev['all_checks_ok'] is True and ev['failed_checks'] == [] and ev['guards']['verify_0'] == []
       and ev['guards']['pickle'] == {'load': 0, 'loads': 0} and ev['tables_v4']['path'] == V5_PRED
       and ev['tables_v4']['sha256'] == v4sha, {'tables_v4': ev['tables_v4'], 'v4_sha256_now': v4sha})


def v5_t1_F_cell(lev, lab):
    """F of a plan at a level with no ladder record: the t5fill evaluator's re-read of the settled record (map_record)."""
    root, cmp_id = V5_NEW_T1[(lev, lab)]
    ev = jload(T5FILL)
    rec = ev['roots'][root]['plans'][lab]
    fc = v5_reg(src_cell(f'T1.F.{lev}.{lab}', T5FILL, ['roots', root, 'plans', lab, 'costs', 'F'], model='EV',
                         note='Table 5 completion run (settled EV evaluation; t5fill evaluator re-read of map_record)'))
    i, cm = v5_cmp(cmp_id)
    CELLS[fc]['eval_dir'] = rec['eval_dir']
    CELLS[fc]['where'] = cm['x']['where']
    CELLS[fc]['instance'] = {k: cm['x'][k] for k in ('label', 'eval_key', 'evaluation_record_sha256',
                                                     'staged_plan_sha256', 'eval_dir')}
    CELLS[fc]['price_label'] = {'record_level': lev, 'manuscript_label': V5_PRICE_LABELS[lev]}
    ck(f'T1 v5 {lab} @{lev}: t5fill root {root} plan record settled, every M item true, record level {lev}, label '
       f'equal; F bitwise == comparison {cmp_id} x.F; the comparison x is this record (eval dir)',
       rec['status_settled'] == 'settled' and all(v is True for v in rec['M_items'].values())
       and float(rec['level_old']) == float(lev) and rec['label'] == lab and cm['x']['label'] == lab
       and same_bits(rec['costs']['F'], cm['x']['F']) and cm['x']['eval_dir'] == rec['eval_dir']
       and float(cm['level_old']) == float(lev) and ev['roots'][root]['price_level_old'] == float(lev),
       {'status': rec['status_settled'], 'M_items': rec['M_items'], 'F': rec['costs']['F'], 'x': cm['x']})
    ev_breakdown_check(lab, lev, rec['eval_dir'], fc)
    return fc


def v5_attach_frozen(c, i, cm):
    CELLS[c]['frozen_classifier'] = {'class_settled': cm['class_settled_frozen'], 'V_pair': cm['V_pair'],
                                     'source': v5_src(T5FILL, ['comparisons', i])}


def v5_t1_new_cell(lev, lab):
    """dF(x - x0) of a v4 '—' cell, formed against the existing T1 x0 cell; checked bitwise against the evaluator."""
    root, cmp_id = V5_NEW_T1[(lev, lab)]
    i, cm = v5_cmp(cmp_id)
    x0c = f'T1.F.{lev}.{X0}'
    ck(f'T1 v5 {lab} @{lev}: comparison {cmp_id} y is x0 with F bitwise == the existing cell {x0c} and the same eval dir',
       cm['y']['label'] == X0 and same_bits(cm['y']['F'], V(x0c)) and cm['y']['eval_dir'] == CELLS[x0c]['eval_dir'],
       {'y': cm['y'], 'x0_cell': V(x0c), 'x0_eval_dir': CELLS[x0c]['eval_dir']})
    d = diff_cell(f'T1.dF.{lev}.{lab}', f'T1.F.{lev}.{lab}', x0c)     # same id as the v4 '—' cell: null -> value
    CELLS[d]['note'] = 'v5: filled from the Table 5 completion run (the v4 cell was "—", value null)'
    c = v5_reg(class_cell(f'T1.class.{lev}.{lab}', d))
    v5_attach_frozen(c, i, cm)
    fit = jload(T5FILL)['tables_v4_fit']['new_cells'][d]
    ck(f'T1 v5 {d}: dF bitwise == evaluator comparison dF == tables_v4_fit dF; reporting class == evaluator report_class; '
       f'frozen class (classify_settled, read) == reporting class, as for every T1 cell',
       same_bits(V(d), cm['dF']) and same_bits(V(d), fit['dF']) and V(c) == cm['report_class'] == fit['report_class']
       and cm['class_settled_frozen'] == cm['classify_settled']['class'] == fit['class_settled_frozen'] == V(c),
       {'dF': V(d), 'evaluator': cm['dF'], 'reporting': V(c), 'frozen': cm['class_settled_frozen']})
    return (d, c)


def v5_extend_T1(t):
    """T1 v5: pair aux cells (0.5x pairs; 1x node-9 pairs; the 1x converter pair's V and frozen class), the T1 notes
    that change (dynamic edits), the 0.5x-pairs note, and the record-level <-> manuscript-label map."""
    aux = []
    for cid, lev, b, a, cmp_id in V5_PAIRS:
        i, cm = v5_cmp(cmp_id)
        d = v5_reg(diff_cell(cid, f'T1.F.{lev}.{b}', f'T1.F.{lev}.{a}'))
        c = v5_reg(class_cell(cid + '.class', d))
        v5_attach_frozen(c, i, cm)
        vp = v5_reg(src_cell(cid + '.Vpair', T5FILL, ['comparisons', i, 'V_pair']))
        fr = v5_reg(src_cell(cid + '.frozen_class', T5FILL, ['comparisons', i, 'class_settled_frozen'],
                             note='frozen settled classifier (classify_settled), read; separate from the reporting '
                                  'class in ' + cid + '.class'))
        ck(f'T1 v5 {cid}: dF bitwise == evaluator {cmp_id} dF (x {b}, y {a}); reporting class and reason == evaluator; '
           f'frozen class == classify_settled class',
           cm['x']['label'] == b and cm['y']['label'] == a and same_bits(V(d), cm['dF'])
           and V(c) == cm['report_class'] and CELLS[c]['reason'] == cm['report_class_reason']
           and V(fr) == cm['classify_settled']['class'] and same_bits(V(vp), cm['V_pair']),
           {'dF': V(d), 'evaluator': cm['dF'], 'reporting': [V(c), CELLS[c]['reason']],
            'evaluator_reporting': [cm['report_class'], cm['report_class_reason']], 'frozen': V(fr)})
        aux += [d, c, vp, fr]
    i, cm = v5_cmp('B.n5_p1.25-n5_p1')
    vp = v5_reg(src_cell('T1.n.2.0.p125_minus_p1.Vpair', T5FILL, ['comparisons', i, 'V_pair']))
    fr = v5_reg(src_cell('T1.n.2.0.p125_minus_p1.frozen_class', T5FILL, ['comparisons', i, 'class_settled_frozen'],
                         note='frozen settled classifier (classify_settled), read; separate from the reporting class '
                              'in T1.n.2.0.p125_minus_p1.class'))
    ck('T1 v5: the 1x converter pair (v4 cell T1.n.2.0.p125_minus_p1) is bitwise the evaluator comparison '
       'B.n5_p1.25-n5_p1 dF (x n5_y2030_p1.25_e4, y n5_y2030_p1_e4); its reporting class equals the evaluator',
       cm['x']['label'] == C125 and cm['y']['label'] == C1 and same_bits(V('T1.n.2.0.p125_minus_p1'), cm['dF'])
       and V('T1.n.2.0.p125_minus_p1.class') == cm['report_class'],
       {'cell': V('T1.n.2.0.p125_minus_p1'), 'evaluator': cm['dF']})
    aux += [vp, fr]
    t['aux_cells_v5'] = aux
    # the ruling's distinction, checked on the cells before any text states it
    p125, n9a, n9b = 'T1.n.2.0.p125_minus_p1', 'T1.n.2.0.n9_minus_p1', 'T1.n.2.0.n9_minus_p125'
    ck('T1 v5 ruling: at 1x the converter pair is |dF| < R (reporting unresolved, |ΔF| < R; frozen unresolved); both '
       'node-9 pairs are R <= dF < R + 3 kEUR (reporting unresolved, within 3 kEUR of R; frozen worse); the selected '
       'plan has the lowest F at 1x',
       abs(V(p125)) < V('R') and CELLS[p125 + '.class']['reason'] == '|ΔF| < R'
       and V(p125 + '.frozen_class') == 'unresolved'
       and all(V('R') <= V(x) < V('R') + V('BAND') and CELLS[x + '.class']['value'] == 'unresolved'
               and CELLS[x + '.class']['reason'] == 'within 3 k€ of R' and V(x + '.frozen_class') == 'worse'
               for x in (n9a, n9b))
       and min((X0, UNIT, C1, C125, N9), key=lambda lab: V(f'T1.F.2.0.{lab}')) == C1)
    q1, q9 = 'T1.n.1.0.p125_minus_p1', 'T1.n.1.0.n9_minus_p1'
    ck('T1 v5: at 0.5x every storage plan is worse than x0 (reporting and frozen); the converter pair is worse '
       '(resolved, beyond R + 3 kEUR); the node-9 pair is unresolved (within 3 kEUR of R) under both classifiers',
       all(V(f'T1.class.1.0.{lab}') == 'worse' for lab in LADDER_PLANS)
       and V(q1 + '.class') == 'worse' and V(q1) >= V('R') + V('BAND') and V(q1 + '.frozen_class') == 'worse'
       and V(q9 + '.class') == 'unresolved' and V(q9 + '.frozen_class') == 'unresolved')
    dash = [c for r in t['rows'] for c in r['cells'] if isinstance(c, str) and CELLS[c]['kind'] == 'text'
            and CELLS[c].get('text') == '—']
    t['v5_dash_cells_remaining'] = dash

    def cls(x):
        return show(x + '.class')
    nm = dict(V5_PLAN_NAMES)
    note2 = ('"—": no settled record of the plan at that price level. ' + (
        'It is not used: every cell holds a settled evaluation.' if not dash else
        'Remaining: ' + ', '.join(dash) + '.'))
    note4 = (f'At 1×, the converter alternative {nm[C125]} is {show(p125, 2, True)} € above the selected plan (class: '
             f'{cls(p125)}; frozen classifier: {V(p125 + ".frozen_class")}; V(x, x′) {show(p125 + ".Vpair")} €): within '
             f'R, indistinguishable at the stated resolution. The node-9 alternative {nm[N9]} is {show(n9a, 2, True)} € '
             f'above the selected plan (V(x, x′) {show(n9a + ".Vpair")} €) and {show(n9b, 2, True)} € above the '
             f'converter alternative (V(x, x′) {show(n9b + ".Vpair")} €); class: {cls(n9a)} for both; frozen '
             f'classifier: {V(n9a + ".frozen_class")} for both. These differences exceed R by less than 3 k€, so the '
             f'node-9 comparison is not resolved. The selected plan is the numerically lowest at 1× (Table 6).')
    note7 = (f'At 0.5×, every storage plan evaluated is worse than 𝟎. The converter alternative {nm[C125]} is '
             f'{show(q1, 2, True)} € above {nm[C1]} (class: {cls(q1)}; frozen classifier: {V(q1 + ".frozen_class")}; '
             f'V(x, x′) {show(q1 + ".Vpair")} €), so the two converter sizes are resolved at 0.5×; {nm[N9]} is '
             f'{show(q9, 2, True)} € above {nm[C1]} (class: {cls(q9)}; frozen classifier: '
             f'{V(q9 + ".frozen_class")}; V(x, x′) {show(q9 + ".Vpair")} €).')
    t['v5_edits'] = {
        'footnote 2': [('"—": not ordered (no settled record of the plan at that price level exists in any committed '
                        'root).', note2)],
        'footnote 4': [('At 1×, n5_y2030_p1.25_e4 is +2,668.08 € above the selected plan (class: unresolved (|ΔF| < '
                        'R)); the two form one indistinguishable set (Table 6).', note4)],
    }
    t['v5_new_footnotes'] = [note7]
    t['columns_price_labels'] = [{'record_level': lev, 'v4_label': LEVEL_HEAD[lev],
                                  'manuscript_label': V5_PRICE_LABELS[lev]} for lev in LEVELS]


def v5_extend_T2(t):
    """T2 v5: the node-9 plan row and the two node-9 pair rows (each: dF, V(x, x'), frozen-classifier class, reporting
    class, in separate cells), two new columns (V(x, x'), frozen-classifier class), filled where a committed evaluation
    records them."""
    lab = N9
    ed = CELLS[f'T1.F.2.0.{lab}']['eval_dir']
    bd = f'{ed}/s56_cost_breakdown.json'
    i_ = v5_reg(src_cell(f'T2.I.{lab}', bd, ['investment_cost_eur'], model='EV'))
    g = v5_reg(src_cell(f'T2.gross.{lab}', bd, ['gross_operational_cost_eur'], model='EV'))
    tv = v5_reg(src_cell(f'T2.TV.{lab}', bd, ['terminal_value_credit_eur'], model='EV'))
    f = v5_reg(src_cell(f'T2.F.{lab}', bd, ['total_planning_cost_eur'], model='EV'))
    ck(f'T2 v5 {lab}: F == I + gross - TV (breakdown identity, 1e-6 EUR) and F bitwise == T1 settled F (t5fill); '
       f'I == I of the selected plan (same unit, other node)',
       abs(V(i_) + V(g) - V(tv) - V(f)) <= 1e-6 and same_bits(V(f), V(f'T1.F.2.0.{lab}'))
       and same_bits(V(i_), V(f'T2.I.{C1}')), {'F': V(f), 'T1': V(f'T1.F.2.0.{lab}')})
    d = v5_reg(diff_cell(f'T2.dF_x0.{lab}', f, f'T1.F.2.0.{X0}'))
    c = v5_reg(class_cell(f'T2.class_x0.{lab}', d))
    i7, cm7 = v5_cmp('B.n9-x0')
    vx = v5_reg(src_cell(f'T2.Vpair_x0.{lab}', T5FILL, ['comparisons', i7, 'V_pair']))
    fx = v5_reg(src_cell(f'T2.frozen_x0.{lab}', T5FILL, ['comparisons', i7, 'class_settled_frozen']))
    ck(f'T2 v5 {lab} - x0: dF bitwise == evaluator B.n9-x0; reporting class == evaluator; frozen read',
       same_bits(V(d), cm7['dF']) and V(c) == cm7['report_class'] and V(fx) == cm7['classify_settled']['class'])
    # frozen class of the selected plan vs x0 (the tv_repricing_v2 record v4 attaches to T1.class.2.0.n5_y2030_p1_e4)
    tv2 = jload(P['tv2'])
    k5 = [k for k, e in enumerate(tv2['phases']['2x']['comparisons']['i_product'])
          if e['where'] == 'candidate_confirmation_settled' and e['x'] == C1 and e['ref'] == X0]
    f5 = v5_reg(src_cell(f'T2.frozen_x0.{C1}', P['tv2'], ['phases', '2x', 'comparisons', 'i_product', k5[0],
                                                           'face_class']))
    ck('T2 v5: selected plan vs x0 frozen class == the frozen classifier v4 records on T1.class.2.0.n5_y2030_p1_e4',
       len(k5) == 1 and V(f5) == CELLS[f'T1.class.2.0.{C1}']['frozen_classifier']['class_settled'])
    # the converter pair (i): frozen class from the evaluator's re-read of the same two records
    i10, cm10 = v5_cmp('B.n5_p1.25-n5_p1')
    fp = v5_reg(src_cell('T2.pair.i.frozen', T5FILL, ['comparisons', i10, 'class_settled_frozen']))
    ck('T2 v5 pair (i): evaluator B.n5_p1.25-n5_p1 dF bitwise == T2.pair.i and V bitwise == T2.pair.i.Vpair',
       same_bits(cm10['dF'], V('T2.pair.i')) and same_bits(cm10['V_pair'], V('T2.pair.i.Vpair')))
    # the pair without terminal credit: frozen class recorded by the no-TV evaluator
    nt = jload(P['notv'])
    ti = [k for k, r in enumerate(nt['table']) if r['label'] == C125][0]
    fn = v5_reg(src_cell('T2.pair.noTV.frozen', P['notv'], ['table', ti, 'class_settled']))
    # node-9 pair rows
    prow = []
    for cid, y, cmp_id in (('T2.pair.n9_minus_p1', C1, 'B.n9-n5_p1'), ('T2.pair.n9_minus_p125', C125, 'B.n9-n5_p1.25')):
        i, cm = v5_cmp(cmp_id)
        dp = v5_reg(diff_cell(cid, f'T2.F.{lab}', f'T2.F.{y}'))
        cp = v5_reg(class_cell(cid + '.class', dp))
        vp = v5_reg(src_cell(cid + '.Vpair', T5FILL, ['comparisons', i, 'V_pair']))
        fr = v5_reg(src_cell(cid + '.frozen', T5FILL, ['comparisons', i, 'class_settled_frozen'],
                             note='frozen settled classifier (classify_settled), read; separate from ' + cid + '.class'))
        ck(f'T2 v5 {cid}: dF bitwise == evaluator {cmp_id} and == the T1 aux pair; reporting class unresolved (within 3 '
           f'kEUR of R) == evaluator; frozen class worse (read)',
           same_bits(V(dp), cm['dF']) and same_bits(V(dp), V(cid.replace('T2.pair.', 'T1.n.2.0.')))
           and V(cp) == cm['report_class'] == 'unresolved' and CELLS[cp]['reason'] == 'within 3 k€ of R'
           and V(fr) == 'worse' and same_bits(V(vp), cm['V_pair']))
        prow.append({'label': f'pair {v5_name(lab)} − {v5_name(y)}', 'cells': [None, None, None, None, dp, cp, vp, fr],
                     'v5_new': True})
    rows = t['rows']
    want = [C1, C125, f'pair {C125} − {C1}', f'{C1}, TV out of the objective', f'{C125}, TV out of the objective',
            'pair, TV out of the objective']
    ck('T2 v5: the v4 rows are in the v4 order', [r['label'] for r in rows] == want, [r['label'] for r in rows])
    ext = {0: [f'T2.Vpair_x0.{C1}', f5], 1: [None, None], 2: ['T2.pair.i.Vpair', fp], 3: [None, None],
           4: [None, None], 5: ['T2.pair.noTV.Vpair', fn]}
    for k, r in enumerate(rows):
        r['cells'] = list(r['cells']) + ext[k]
    n9row = {'label': v5_name(lab), 'cells': [i_, g, tv, f, d, c, vx, fx], 'v5_new': True}
    t['rows'] = rows[:2] + [n9row] + rows[2:3] + prow + rows[3:]
    t['v5_new_columns'] = ['V(x, x′), €', 'frozen-classifier class']
    nm = dict(V5_PLAN_NAMES)
    a, b = 'T2.pair.n9_minus_p1', 'T2.pair.n9_minus_p125'
    t['v5_new_footnotes'] = [
        f'Node-9 alternative: {nm[N9]} has the same investment cost as the selected plan (I = {show(i_)} €). It is '
        f'{show(a, 2, True)} € above the selected plan (V(x, x′) {show(a + ".Vpair")} €) and {show(b, 2, True)} € above '
        f'the converter alternative (V(x, x′) {show(b + ".Vpair")} €). Both differences exceed R = {fmt(V("R"), 0)} € '
        f'by less than 3 k€, so their reporting class is {V(a + ".class")}; the frozen settled classifier, which '
        f'applies |ΔF| ≥ R and V(x, x′) ≤ R/4 without the 3 k€ band, classes both {V(a + ".frozen")}. The selected plan '
        f'is the numerically lowest; the converter alternative is within R of it, indistinguishable at the stated '
        f'resolution; the node-9 comparison is not resolved at the stated resolution.',
        'V(x, x′): the combined numerical variation of the comparison in the row (against 𝟎 in the plan rows); '
        'frozen-classifier class: the class of the frozen settled classifier for the same comparison, read from its '
        'committed evaluation. The reporting class adds the 3 k€ band. Both are blank where no committed evaluation '
        'records them (the converter alternative against 𝟎; the plan rows without terminal credit).',
    ]


def v5_relabel(s):
    s = re.sub(r'(?<![\d.])(1\.5|1|2|3)×', lambda m: V5_MULT[m.group(1)] + '×', s)
    return re.sub(r'\bTable ([1-6])\b', lambda m: 'Table ' + V5_TABLE_NO[m.group(1)], s)


def v5_terms(s):
    if s == X0:
        return 'no storage'
    if s.startswith(X0 + ' ('):
        s = 'no storage' + s[len(X0):]
    for old, new in V5_PHRASES:
        s = s.replace(old, new)
    for code, name in V5_PLAN_NAMES:
        s = s.replace(code, name)
    return re.sub(r'(?<![\w])x0(?![\w])', V5_NO_STORAGE, s)


def v5_pipeline(text, edits=()):
    """FORMULAS['display_v5']. Returns (v5 text, [(old, occurrences in the relabelled text)])."""
    if text is None:
        return None, []
    s = v5_relabel(text)
    used = []
    for old, new in edits:
        used.append((old, s.count(old)))
        s = s.replace(old, new, 1)
    return v5_terms(s), used


def v5_all_edits(built):
    E = {}
    for (tid, field), lst in V5_TEXT_EDITS.items():
        E.setdefault(tid, {}).setdefault(field, []).extend(lst)
    for t in built:
        for field, lst in (t.get('v5_edits') or {}).items():
            E.setdefault(t['id'], {}).setdefault(field, []).extend(lst)
    return E


def v5_fields(t):
    """(field name, getter, setter) over every displayed v4-origin text field of a built table (new rows / columns /
    notes excluded: they are written in manuscript terms directly)."""
    out = []
    for f in ('title', 'caption', 'convention'):
        if t.get(f) is not None:
            out.append((f, t[f]))
    for i, x in enumerate(t.get('footnotes', [])):
        out.append((f'footnote {i + 1}', x))
    for i, c in enumerate(t.get('columns') or []):
        out.append((f'column {i}', c))
    k = 0
    for r in t.get('rows', []):
        if not r.get('v5_new'):
            out.append((f'row {k} label', r['label']))
            k += 1
    for i, s in enumerate(t.get('sub', [])):
        out.append((f'sub {i} title', s['title']))
        for j, c in enumerate(s['columns']):
            out.append((f'sub {i} column {j}', c))
        for j, r in enumerate(s['rows']):
            out.append((f'sub {i} row {j} label', r['label']))
    return out


def apply_v5_display(built, edits, pred_ids):
    for t in built:
        tid = t['id']
        E = edits.get(tid, {})
        new = {}
        for field, text in v5_fields(t):
            v5, used = v5_pipeline(text, E.get(field, ()))
            new[field] = v5
            V5_TEXT_LOG.append({'table': tid, 'field': field, 'v4': text, 'v5': v5, 'changed': v5 != text,
                                'edits': [{'old': o, 'occurrences': n} for o, n in used]})
        for f in ('title', 'caption', 'convention'):
            if f in new:
                t[f] = new[f]
        t['footnotes'] = [new[f'footnote {i + 1}'] for i in range(len(t.get('footnotes', [])))] + \
            t.pop('v5_new_footnotes', [])
        if t.get('columns') is not None:
            t['columns'] = [new[f'column {i}'] for i in range(len(t['columns']))] + t.pop('v5_new_columns', [])
        k = 0
        for r in t.get('rows', []):
            if not r.get('v5_new'):
                r['label'] = new[f'row {k} label']
                k += 1
        for i, s in enumerate(t.get('sub', [])):
            s['title'] = new[f'sub {i} title']
            s['columns'] = [new[f'sub {i} column {j}'] for j in range(len(s['columns']))]
            for j, r in enumerate(s['rows']):
                r['label'] = new[f'sub {i} row {j} label']
        t['manuscript_table'] = f'Table {V5_TABLE_NO[tid[1:]]}'
        t.pop('v5_edits', None)
    # cells: the displayed text of every v4 cell (its display field, or its rendering when it is rendered in a row)
    rendered = set()
    for t in built:
        for r in t.get('rows', []) + [r for s in t.get('sub', []) for r in s['rows']]:
            rendered.update(c for c in r['cells'] if isinstance(c, str))
    for cid in sorted(pred_ids & set(CELLS)):
        cell = CELLS[cid]
        if 'display' in cell:
            old = cell['display']
        elif cid in rendered:
            old = render_cell(cid)
        else:
            continue
        v5, _ = v5_pipeline(old)
        if v5 != old:
            cell['display_v4'] = old
            cell['display'] = v5


def reproduction_v5():
    """The new values against P5_15_S56_T5FILL_RESULT_REPORT.md (and the handback's comparison table)."""
    Rr, HB = T5FILL_REPORT, T5FILL_HANDBACK
    for (lev, lab), t in {('1.0', C1): '+238,474.72', ('1.0', C125): '+254,286.28', ('1.0', N9): '+247,975.83',
                          ('2.0', N9): '−169,614.87'}.items():
        repro(f'T1.dF.{lev}.{lab}', Rr, t, 2)
        repro(f'T1.dF.{lev}.{lab}', HB, t, 2, note='handback comparison table')
    for (lev, lab), t in {('1.0', C1): '665,480,953.53', ('1.0', C125): '665,496,765.08', ('1.0', N9): '665,490,454.64',
                          ('2.0', N9): '811,837,995.58'}.items():
        repro(f'T1.F.{lev}.{lab}', Rr, t, 2)
    for cid, t, vp in (('T1.n.1.0.p125_minus_p1', '+15,811.56', '770.50'), ('T1.n.1.0.n9_minus_p1', '+9,501.12', '309.37'),
                       ('T1.n.2.0.n9_minus_p1', '+12,789.24', '512.69'),
                       ('T1.n.2.0.n9_minus_p125', '+10,121.16', '1,120.69')):
        repro(cid, Rr, t, 2)
        repro(cid, HB, t, 2, note='handback comparison table')
        repro(cid + '.Vpair', Rr, vp, 2)
    repro('T1.n.2.0.p125_minus_p1.Vpair', Rr, '1,386.16', 2)
    for (lev, lab), t in {('1.0', C1): '297.39', ('1.0', C125): '641.80', ('1.0', N9): '177.81',
                          ('2.0', N9): '203.89'}.items():
        v = CELLS[f'T1.class.{lev}.{lab}']['frozen_classifier']['V_pair']
        rtxt = open(os.path.join(REPO, Rr), encoding='utf-8').read()
        mine = fmt(v, 2)
        ok = t in rtxt and mine == t
        REPRO.append({'cell': f'T1.class.{lev}.{lab}.frozen_classifier.V_pair', 'report': Rr,
                      'report_sha256': sha256(os.path.join(REPO, Rr)), 'reported_text': t, 'decimals': 2,
                      'negated': False, 'generator_text': mine, 'generator_value': v, 'found_in_report': t in rtxt,
                      'match': mine == t, 'ok': ok, 'note': 'frozen-classifier V_pair of the filled cell'})
        log(f'{"PASS" if ok else "FAIL"} repro T1.class.{lev}.{lab}.frozen_classifier.V_pair: report {t!r} vs '
            f'generator {mine!r}')
    for cid, t in ((f'T2.I.{N9}', '944,672.09'), (f'T2.gross.{N9}', '810,944,404.79'), (f'T2.TV.{N9}', '51,081.30'),
                   (f'T2.F.{N9}', '811,837,995.58'), (f'T2.dF_x0.{N9}', '−169,614.87'), (f'T2.Vpair_x0.{N9}', '203.89'),
                   ('T2.pair.n9_minus_p1', '+12,789.24'), ('T2.pair.n9_minus_p1.Vpair', '512.69'),
                   ('T2.pair.n9_minus_p125', '+10,121.16'), ('T2.pair.n9_minus_p125.Vpair', '1,120.69')):
        repro(cid, Rr, t, 2)


def predecessor_record_v5(rel, built, edits):
    """v4 -> v5 diff and assertions. Cells: none removed; added == the cells the v5 functions created; every v4 cell
    with a non-null value has the bitwise-identical value; the only value changes are the four v4 '—' cells (null ->
    value); every other changed cell differs only in its displayed text (display / display_v4). Text: every displayed
    v4 text field equals the v5 pipeline applied to the predecessor's text; v4 rows, columns, aux cells and provenance
    are kept (T1: the four filled positions; T2: two appended column cells per v4 row); new rows, columns and notes are
    listed."""
    info = register(rel)
    prev = json.load(open(os.path.join(REPO, rel)))
    pc = prev['cells']
    nc = json.loads(gate_result_io.dumps(CELLS))
    added, removed = sorted(set(nc) - set(pc)), sorted(set(pc) - set(nc))
    unchanged, filled, text_changed, bad = [], [], {}, {}
    for cid in sorted(set(pc) & set(nc)):
        a, b = pc[cid], nc[cid]
        if same_bits(a, b):
            unchanged.append(cid)
            continue
        if (cid in V5_FILLED and a['kind'] == 'text' and a['value'] is None and a.get('text') == '—'
                and isinstance(b['value'], float)):
            filled.append(cid)
            continue
        keys = sorted(k for k in set(a) | set(b) if not same_bits(a.get(k, '<absent>'), b.get(k, '<absent>')))
        if set(keys) <= {'display', 'display_v4'}:
            text_changed[cid] = {'v4': a.get('display', a.get('text')), 'v5': b.get('display'),
                                 'v4_display_field': 'display' in a}
        else:
            bad[cid] = keys
    nonnull = [cid for cid, a in pc.items() if a.get('value') is not None]
    numeric = [cid for cid in nonnull if isinstance(pc[cid]['value'], (int, float))
               and not isinstance(pc[cid]['value'], bool)]
    bitwise_bad = [cid for cid in nonnull if cid not in nc or not same_bits(pc[cid]['value'], nc[cid]['value'])]
    ck('v5 predecessor (v4 tables.json) is git-tracked with the working-tree blob equal to HEAD',
       info['git_tracked'] and info['equals_head_blob'])
    ck('v5 cell diff: no v4 cell removed', removed == [], removed)
    ck(f'v5 BITWISE PRESERVATION: every v4 cell with a non-null value ({len(nonnull)} cells, {len(numeric)} numeric) has '
       f'the bitwise-identical value in v5 (floats compared by their hex form)', bitwise_bad == [], bitwise_bad)
    ck('v5 cell diff: the value changes are exactly the four v4 "—" cells (null -> value)', filled == V5_FILLED,
       {'filled': filled, 'expected': V5_FILLED})
    ck('v5 cell diff: every other changed v4 cell differs only in its displayed text (display, display_v4)', bad == {},
       bad)
    ck('v5 cell diff: the added cells are exactly the cells the v5 functions created', added == sorted(V5_CREATED),
       {'unexpected': sorted(set(added) - set(V5_CREATED)), 'missing': sorted(set(V5_CREATED) - set(added))})
    # text and structure
    text_bad, struct_bad, once_bad, tables = [], [], [], {}
    for t in prev['tables']:
        nb = [b for b in built if b['id'] == t['id']]
        if not nb:
            struct_bad.append(f'{t["id"]} not emitted')
            continue
        nb = nb[0]
        E = edits.get(t['id'], {})
        pf = dict(v5_fields(t))
        nf = dict(v5_fields(nb))
        changed = {}
        for field, x in pf.items():
            exp, used = v5_pipeline(x, E.get(field, ()))
            once_bad += [(t['id'], field, o) for o, n in used if n != 1]
            got = nf.get(field)
            if field.startswith('column ') and nb.get('columns') is not None:
                got = nb['columns'][int(field.split()[1])]
            if field.startswith('footnote '):
                got = nb['footnotes'][int(field.split()[1]) - 1]
            if got != exp:
                text_bad.append(f'{t["id"]} {field}')
            if got != x:
                changed[field] = {'v4': x, 'v5': got, 'field_edits': [o for o, _ in E.get(field, ())]}
        unused = [f for f in E if f not in pf]
        if unused:
            once_bad += [(t['id'], f, 'field absent') for f in unused]
        n_prev_notes = len(t.get('footnotes', []))
        new_notes = nb['footnotes'][n_prev_notes:]
        new_cols = (nb.get('columns') or [])[len(t.get('columns') or []):]
        # rows: v4 rows kept in order; cells equal except the filled positions (T1) and appended cells (T2)
        rows_ok, new_rows, filled_pos = True, [], []
        if 'rows' in t:
            nr = json.loads(gate_result_io.dumps(strip_rows(nb['rows'])))
            old_rows = [r for r in nr if not r.get('v5_new')]
            new_rows = [r for r in nr if r.get('v5_new')]
            if len(old_rows) != len(t['rows']):
                rows_ok = False
            for r0, r1 in zip(t['rows'], old_rows):
                c0, c1 = r0['cells'], r1['cells']
                if len(c1) != len(c0) + len(new_cols):
                    rows_ok = False
                for k, (x, y) in enumerate(zip(c0, c1)):
                    if x != y:
                        if isinstance(x, str) and x in V5_FILLED and isinstance(y, list) and y[0] == x:
                            filled_pos.append({'row': r0['label'], 'position': k, 'cell': x, 'v5': y})
                        else:
                            rows_ok = False
                if r0.get('note_cells') != r1.get('note_cells') or r0.get('kind') != r1.get('kind'):
                    rows_ok = False
        if 'sub' in t:
            rows_ok = rows_ok and len(t['sub']) == len(nb['sub']) and all(
                json.loads(gate_result_io.dumps(strip_rows(y['rows']))) == [dict(r, label=r1['label']) for r, r1 in
                                                                            zip(x['rows'], y['rows'])]
                for x, y in zip(t['sub'], nb['sub']))
        same = (rows_ok and t.get('aux_cells') == nb.get('aux_cells')
                and t.get('provenance') == json.loads(gate_result_io.dumps(nb.get('provenance'))))
        if not same:
            struct_bad.append(t['id'])
        tables[t['id']] = {'manuscript_table': nb.get('manuscript_table'), 'text_fields_changed': changed,
                           'notes_added': new_notes, 'columns_added': new_cols,
                           'rows_added': [{'label': r['label'], 'cells': r['cells']} for r in new_rows],
                           'filled_positions': filled_pos, 'aux_cells_v5': nb.get('aux_cells_v5', []),
                           'rows_columns_aux_provenance_kept': same}
    ck('v5 text: every displayed v4 text field (titles, captions, conventions, notes, columns, row labels, sub-table '
       'titles) equals the v5 pipeline applied to the predecessor text (no other text change)', text_bad == [], text_bad)
    ck('v5 text: every field edit applies to a v4 field and its old text occurs exactly once there', once_bad == [],
       once_bad)
    ck('v5 structure: v4 rows kept in order (cells equal except the four filled positions and the appended T2 column '
       'cells), aux cells, note cells and cleanup provenance identical', struct_bad == [], struct_bad)
    summary = {'v4_cells': len(pc), 'v5_cells': len(nc), 'added': len(added), 'filled': len(filled),
               'text_changed': len(text_changed), 'unchanged': len(unchanged), 'removed': len(removed),
               'value_changed_other': len(bad), 'v4_nonnull_values': len(nonnull), 'v4_numeric_values': len(numeric),
               'v4_nonnull_values_bitwise_identical': len(nonnull) - len(bitwise_bad)}
    log(f'v5 cell diff: {summary}')
    return {'path': rel, 'sha256': info['sha256'], 'git_blob_head': info.get('git_blob_head'),
            'schema': prev.get('schema'), 'git_head': prev.get('git_head'),
            'cell_diff_summary': summary, 'cells_added': added, 'cells_filled': filled,
            'cells_filled_values': {c: nc[c]['value'] for c in filled},
            'cells_text_changed': text_changed, 'cells_value_or_field_changed_other': bad,
            'cells_value_not_bitwise_identical': bitwise_bad, 'tables': tables,
            'v5_text_edits': [{'table': tid, 'field': f, 'old': o, 'new': n} for tid, F in edits.items()
                              for f, lst in F.items() for o, n in lst],
            'v5_phrases': [list(p) for p in V5_PHRASES], 'v5_plan_names': [list(p) for p in V5_PLAN_NAMES],
            'v5_multipliers': V5_MULT, 'v5_table_numbers': V5_TABLE_NO}


V5_HEADER = ('Version 5. Price levels carry the manuscript labels 0.5×, 0.75×, 1× and 1.5× of the reference flexibility '
             'prices (record levels 1.0, 1.5, 2.0 and 3.0, kept in `tables.json`); plans are written MVA/MWh, node, '
             'installation year, and 𝟎 is the plan without storage (plan identifiers are kept in `tables.json`); table '
             'numbers follow the manuscript (Overleaf 9698d54). Reporting classes and frozen-classifier classes are '
             'separate labels.')


def v5_md_checks(body):
    hits = sorted({m.group(0) for pat in V5_CODE_PATTERNS for m in re.finditer(pat, body)})
    ck('v5 display: no internal code name, retired price label or internal table id in any displayed table text '
       '(V5_CODE_PATTERNS)', hits == [], hits)
    bad = [w for w in ('indistinguishable set', 'numerically equivalent', 'are equivalent', 'is equivalent',
                       'equivalent plans', 'the three plans') if w in body.lower()]
    ck('v5 display: the alternatives are never described as one set or as equivalent ("indistinguishable set", '
       '"numerically equivalent", "are/is equivalent", "equivalent plans", "the three plans" absent; the remaining '
       '"equivalent" words are "2025 equivalent" (T2 budget note) and "equivalent full cycles" (T3 note 5))',
       bad == [], bad)
    s5 = body.split('Table 5.', 1)[1].split('\n## ', 1)[0]
    s6 = body.split('\n## Table 6.', 1)[1].split('\n## ', 1)[0]
    rows5 = [ln for ln in s5.split('\n') if ln.startswith('| ')]
    ck('v5 Table 5: no "—" cell remains; the four filled cells are displayed with their classes',
       not any('| — |' in ln or ln.endswith('| — |') for ln in rows5)
       and all(x in s5 for x in ('+238,474.72 · worse', '+254,286.28 · worse', '+247,975.83 · worse',
                                 '−169,614.87 · improver')), rows5)
    pr = {}
    for ln in s6.split('\n'):
        if ln.startswith('| pair 1 MVA/4 MWh, node 9, 2030 − '):
            pr[ln.split('|')[1].strip()] = [c.strip() for c in ln.strip('|').split('|')]
    want = {'pair 1 MVA/4 MWh, node 9, 2030 − 1 MVA/4 MWh, node 5, 2030': ('+12,789.24', '512.69'),
            'pair 1 MVA/4 MWh, node 9, 2030 − 1.25 MVA/4 MWh, node 5, 2030': ('+10,121.16', '1,120.69')}
    ck('v5 Table 6: each node-9 pair row shows ΔF, the reporting class "unresolved (within 3 k€ of R)", V(x, x′) and '
       'the frozen-classifier class "worse" in separate columns',
       set(pr) == set(want) and all(pr[k][5] == want[k][0] and pr[k][6] == 'unresolved (within 3 k€ of R)'
                                    and pr[k][7] == want[k][1] and pr[k][8] == 'worse' for k in want), pr)
    ck('v5 Tables 5 and 6: the converter alternative is stated within R and the node-9 comparison not resolved; the '
       'selected plan is stated numerically lowest',
       all(('within R' in x and 'not resolved' in x and 'numerically lowest' in x) for x in (s5, s6)))


def v5_payload(pred):
    return {
        'scope': 'tables v5: TASKS.md "Expert decision on handback 87919bf1" (2026-12-10), Tables v5 line; zero solves',
        'price_labels': [{'record_level': lev, 'v4_label': LEVEL_HEAD[lev], 'manuscript_label': V5_PRICE_LABELS[lev]}
                         for lev in LEVELS],
        'plan_display_names': dict(V5_PLAN_NAMES, **{X0: f'{V5_NO_STORAGE} in expressions; "no storage" as a whole '
                                                         f'cell'}),
        'manuscript_table_numbers': {f'T{k}': f'Table {v}' for k, v in V5_TABLE_NO.items()},
        'manuscript_reference': 'Overleaf 9698d54 main.tex (read-only; table order 5 tab:res_value_ladder ... 10 '
                                'tab:res_discount_rate)',
        'classification_fields': 'reporting class = the class cell value (report_class: R and the 3 kEUR band); frozen '
                                 'classifier = the frozen_classifier field of a class cell, or the separate cells '
                                 '*.frozen_class / *.frozen (classify_settled, read from the evaluation record); never '
                                 'merged',
        'display_rules': {'formula': V5_FORMULAS['display_v5'], 'multipliers': V5_MULT, 'table_numbers': V5_TABLE_NO,
                          'phrases': [list(p) for p in V5_PHRASES], 'plan_names': [list(p) for p in V5_PLAN_NAMES],
                          'code_patterns_absent': list(V5_CODE_PATTERNS)},
        'cells_created': list(V5_CREATED),
        'text_changes': V5_TEXT_LOG,
        'cell_diff_summary': (pred or {}).get('cell_diff_summary'),
    }


RUN_META_KEYS = ('script_sha256', 'git_head', 'started_utc', 'finished_utc')
MD_META_RE = re.compile(r'^Generated by `p515_s56_manuscript_tables\.py` \(sha256 `[0-9a-f]{12}…`\) at git HEAD '
                        r'`[0-9a-f]{8}`, \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\. ')


def compare_v4(cand_dir, out):
    """Byte comparison of a v4 regeneration (cand_dir) with the committed manuscript_tables_v4/: the only lines allowed
    to differ are the run-metadata lines (tables.json top-level script_sha256, git_head, started_utc, finished_utc;
    tables.md line 3, the 'Generated by' header, in its sha / HEAD / time tokens only). Masking those lines with the
    reference's must give the reference bytes (sha256 equal)."""
    res = {'schema': 'p515_s56_manuscript_tables_v4_reproduction_compare_v1', 'utc': datetime.now(timezone.utc).isoformat(),
           'git_head': git('rev-parse', 'HEAD')[1], 'script_sha256': sha256(os.path.join(REPO, SCRIPT)),
           'reference_dir': V4_DIR, 'candidate_dir': cand_dir,
           'rule': 'byte-identical except the run-metadata lines; masked candidate sha256 == reference sha256',
           'masked_json_keys': list(RUN_META_KEYS), 'masked_md': 'line 3 (Generated by ...): sha, HEAD, time tokens',
           'files': {}}
    ok = True
    for name in ('tables.json', 'tables.md'):
        rp, cp = os.path.join(REPO, V4_DIR, name), os.path.join(cand_dir, name)
        rb, cb = open(rp, 'rb').read(), open(cp, 'rb').read()
        rl, cl = rb.split(b'\n'), cb.split(b'\n')
        diffs, allowed = [], True
        for i in range(max(len(rl), len(cl))):
            x = rl[i] if i < len(rl) else None
            y = cl[i] if i < len(cl) else None
            if x == y:
                continue
            xs, ys = (x or b'').decode('utf-8'), (y or b'').decode('utf-8')
            if name == 'tables.json':
                keys = [k for k in RUN_META_KEYS if xs.startswith(f' "{k}": ') and ys.startswith(f' "{k}": ')]
                why = keys[0] if keys else None
            else:
                why = ('md header' if i == 2 and MD_META_RE.match(xs) and MD_META_RE.match(ys)
                       and MD_META_RE.sub('', xs) == MD_META_RE.sub('', ys) else None)
            diffs.append({'line': i + 1, 'reference': xs, 'candidate': ys, 'allowed_as': why})
            allowed = allowed and why is not None
        masked = list(cl)
        for d in diffs:
            if d['allowed_as']:
                masked[d['line'] - 1] = rl[d['line'] - 1]
        mb = b'\n'.join(masked)
        info = {'reference_sha256': hashlib.sha256(rb).hexdigest(), 'candidate_sha256': hashlib.sha256(cb).hexdigest(),
                'reference_bytes': len(rb), 'candidate_bytes': len(cb), 'reference_lines': len(rl),
                'candidate_lines': len(cl), 'byte_identical': rb == cb, 'differing_lines': diffs,
                'all_differences_are_run_metadata': allowed,
                'masked_candidate_sha256': hashlib.sha256(mb).hexdigest(),
                'masked_candidate_equals_reference_bytes': mb == rb}
        if name == 'tables.json':
            rj, cj = json.loads(rb), json.loads(cb)
            for k in RUN_META_KEYS:
                cj[k] = rj[k]
            info['json_equal_bitwise_after_masking_run_metadata'] = same_bits(rj, cj)
            info['run_metadata'] = {'reference': {k: json.loads(rb)[k] for k in RUN_META_KEYS},
                                    'candidate': {k: json.loads(cb)[k] for k in RUN_META_KEYS}}
            ok = ok and info['json_equal_bitwise_after_masking_run_metadata']
        ok = ok and allowed and mb == rb and len(rl) == len(cl)
        res['files'][name] = info
    res['v4_reproduces'] = ok
    with open(out, 'x') as f:
        gate_result_io.dump(res, f, indent=1, sort_keys=False)
    log(f'compare-v4 {cand_dir} vs {V4_DIR}: v4_reproduces {ok}; ' + '; '.join(
        f'{n}: byte_identical {i["byte_identical"]}, differing lines {[d["line"] for d in i["differing_lines"]]}, '
        f'masked == reference {i["masked_candidate_equals_reference_bytes"]}' for n, i in res['files'].items()))
    return ok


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


    if 'T3' in tables:
        reproduction_T3()
    if 'T6' in tables:
        reproduction_T6()


def repro_text(cid, report, reported, mine, note=None):
    """Reproduction entry whose generator text is built by the caller (a whole table line, or a non-decimal format):
    ok iff `reported` is found verbatim in `report` and `mine` == `reported`."""
    rtxt = open(os.path.join(REPO, report), encoding='utf-8').read()
    found = reported in rtxt
    ok = found and mine == reported
    REPRO.append({'cell': cid, 'report': report, 'report_sha256': sha256(os.path.join(REPO, report)),
                  'reported_text': reported, 'decimals': None, 'negated': False, 'generator_text': mine,
                  'generator_value': V(cid) if cid in CELLS else None, 'found_in_report': found,
                  'match': mine == reported, 'ok': ok, 'note': note})
    log(f'{"PASS" if ok else "FAIL"} repro {cid}: report {reported!r} vs generator {mine!r}'
        + ('' if found else f' (NOT FOUND in {report})'))
    return ok


def reproduction_T3():
    """Every T3 value (and its notes' values) against P5_15_S56_DEGR_LADDER_RESULT_REPORT.md: Value, Value - I, I, the
    ageing-column table line of each row rebuilt from the generator's cells (EFC/day, AE, min SoH, floor binds, per-block
    EFC/day and SoH_end), V_pair, the ladder steps and their bars, TV, the terminal-ratio maximum and k."""
    D = D1D_REPORT
    for a, v, m in (('baseline', '339,808.62', '+21,851.61'), ('cycling_only', '386,319.21', '+68,362.20'),
                    ('no_ageing', '429,742.17', '+111,785.16')):
        repro(f'T3.value.{a}', D, v, 2)
        repro(f'T3.vmi.{a}', D, m, 2)
    repro('T3.I.baseline', D, '317,957.01', 2)
    for a, t in (('baseline', '48.57'), ('cycling_only', '71.80'), ('no_ageing', '101.18')):
        repro(f'T3.aux.Vpair.{a}', D, t, 2)
    for a in ('baseline', 'cycling_only', 'no_ageing'):
        ys = ('2025', '2030', '2035')
        line = ('| ' + ' | '.join([a, f'{V(f"T3.efc.{a}"):.4f}', f'{V(f"T3.ae.{a}"):.4f}', f'{V(f"T3.minsoh.{a}"):.5f}',
                                   str(V(f'T3.floor.{a}')),
                                   ' / '.join(f'{V(f"T3.aux.block.{a}.{y}.efc_per_day"):.4f}' for y in ys),
                                   ' / '.join(f'{V(f"T3.aux.block.{a}.{y}.soh_end"):.4f}' for y in ys)]) + ' |')
        repro_text(f'T3.ageing_row.{a}', D, line, line, note='ageing-columns table line rebuilt from the generator '
                   'cells (EFC/day, AE, min SoH at 5 dp, floor binds, per-block EFC/day and SoH_end)')
    for key, t, b in (('cycling_only_minus_baseline', '+46,510.59', '65.05'),
                      ('no_ageing_minus_cycling_only', '+43,422.96', '105.14')):
        repro(f'T3.step.{key}', D, t, 2)
        repro(f'T3.aux.step_Vpair.{key}', D, b, 2)
    repro_text('T3.TV.baseline', D, e2(V('T3.TV.baseline')), e2(V('T3.TV.baseline')), note='values table')
    t = f'{e2(V("T3.TV.no_ageing"))} / {e2(V("T3.TV.cycling_only"))}'
    repro_text('T3.TV.ladder_arms', D, t, t, note='Q6 line (no ageing / cycling only)')
    repro_text('T3.aux.tstep_ratio_max', D, f'**{e2(V("T3.aux.tstep_ratio_max"))}**',
               f'**{e2(V("T3.aux.tstep_ratio_max"))}**', note='x0 terminal step / threshold, the maximum')
    repro('T3.k', D, '35,851.36', 2)


def reproduction_T6():
    """Every value of P5_15_S56_DISCOUNT_REPRICING_REPORT.md sections 2 and 4 that T6, its footnotes or its aux cells
    carry: the section-4 table line by line (each line rebuilt from the generator's cells), the n5 - unit row, the
    bars, the break-even rates, the decomposition table line by line, the 2 % network split, the TV inputs."""
    D = D2_REPORT
    for r in ('0', '2', '5', '8'):
        for lab in (X0, UNIT, C1):
            Ic = f'T6.I.{r}.{lab}'
            Itxt = fmt(V(Ic), 2) + (' (**> B**)' if CELLS[Ic].get('display', '').endswith('‡') else '')
            cells = [Itxt, fmt(V(f'T6.gross.{r}.{lab}'), 2), fmt(V(f'T6.TV.{r}.{lab}'), 2),
                     fmt(V(f'T6.F.{r}.{lab}'), 2)]
            if lab == X0:
                cells += ['—'] * 4
            else:
                cells += [f'**{fmt(V(f"T6.dF.{r}.{lab}"), 2, True)}**', fmt(V(f'T6.value.{r}.{lab}'), 2),
                          f'{V(f"T6.ratio.{r}.{lab}"):.4f}', f'{V(f"T6.aux.ratio_gross_only.{r}.{lab}"):.4f}']
            line = '| ' + ' | '.join([f'{r} %', lab] + cells) + ' |'
            repro_text(f'T6.row.{r}.{lab}', D, line, line, note='section 4 table line rebuilt from the generator '
                       'cells (I, gross, TV, F, dF, Value, value/I, value/I gross-only)')
            if lab != X0:
                repro(f'T6.vmi.{r}.{lab}', D, fmt(V(f'T6.dF.{r}.{lab}'), 2, True), 2, negate=True,
                      note='Value - I = -dF; the report prints dF')
    t = ' / '.join(fmt(V(f'T6.aux.n5_minus_unit.{r}'), 2, True) for r in ('0', '2', '5', '8'))
    repro_text('T6.aux.n5_minus_unit', D, f'**n5 − unit ΔF:** {t} €', f'**n5 − unit ΔF:** {t} €')
    t = (f'x0 {fmt(V(f"T6.aux.bar.{X0}"), 2)} €, unit {fmt(V(f"T6.aux.bar.{UNIT}"), 2)} €, '
         f'n5 {fmt(V(f"T6.aux.bar.{C1}"), 2)} €')
    repro_text('T6.aux.bar', D, t, t)
    for key, nm in (('unit_minus_x0', 'unit − x0'), ('n5_minus_x0', 'n5 − x0')):
        t = (f'{nm}: {fmt(V(f"T6.aux.pairbar.{key}.2"), 2)} € at 2 %, at most '
             f'{fmt(V(f"T6.aux.pairbar_max.{key}"), 2)} €')
        repro_text(f'T6.aux.pairbar.{key}', D, t, t)

    def e1(v):
        m, e = f'{v:.1e}'.split('e')
        return f'{m}e{int(e)}'
    t = (f'x0 {e1(V(f"T6.aux.tstep_ratio.{X0}"))}, unit {e1(V(f"T6.aux.tstep_ratio.{UNIT}"))}, '
         f'n5 {e1(V(f"T6.aux.tstep_ratio.{C1}"))}')
    repro_text('T6.aux.tstep_ratio', D, f'Terminal step / threshold: {t}.', f'Terminal step / threshold: {t}.')
    t = f'**r\\* = {V("T6.be.unit_minus_x0.pct"):.3f} %**'
    repro_text('T6.be.unit_minus_x0.pct', D, t, t)
    t = f'the closed form crosses at {V("T6.be.n5_minus_x0.pct"):.2f} %'
    repro_text('T6.be.n5_minus_x0.pct', D, t, t)
    t = f'I(n5_y2030_p1_e4; 0 %) = {fmt(V(f"T6.I.0.{C1}"), 2)} € > B = {fmt(V("T6.B"), 0)} €'
    repro_text(f'T6.I.0.{C1}', D, t, t, note='budget note (Blocked 2 of the D2 report)')
    repro('T6.aux.I_undiscounted.n5', D, '1,042,994.32', 2)
    repro(f'T6.I.2.{UNIT}', D, '317,957.01', 2)
    t = ' / '.join(['1'] + [f'{V(f"T6.aux.discT.{r}"):.6f}' for r in ('2', '5', '8')])
    ok0 = V('T6.aux.discT.0') == 1.0
    repro_text('T6.aux.discT', D, f'disc_T at 0 / 2 / 5 / 8 % = {t}.',
               f'disc_T at 0 / 2 / 5 / 8 % = {t}.' if ok0 else 'disc_T(0) != 1')
    repro('T6.aux.n5_cohort.expected_energy_cost_installation_year_eur_per_mwh', D, '208,198.72', 2)
    t = (f'SoH_T {V("T6.aux.n5_cohort.soh_terminal"):.5f}, residual '
         f'{V("T6.aux.n5_cohort.residual_energy_mwh"):.5f} MWh')
    repro_text('T6.aux.n5_cohort', D, t, t)
    for key, nm, x in (('unit_minus_x0', 'unit − x0', UNIT), ('n5_minus_x0', 'n5 − x0', C1)):
        for r in ('0', '2', '5', '8'):
            b = f'T6.aux.dec.{key}.{r}'
            mdtv = V(f'{b}.minus_dTV')
            cells = [fmt(V(f'{b}.dI'), 2), '0' if mdtv == 0 else fmt(mdtv, 2, True)]
            cells += [fmt(V(f'{b}.dgross_{y}'), 2, True) for y in ('2025', '2030', '2035')]
            cells += [fmt(V(f'T6.dF.{r}.{x}'), 2, True)]
            line = '| ' + ' | '.join([f'{nm}, {r} %'] + cells) + ' |'
            repro_text(f'{b}', D, line, line, note='section 4 decomposition line rebuilt from the generator cells')

    def k(cid):
        return fmt(V(cid) / 1000.0, 1, True)
    t = ('unit − x0: TSO ' + ' / '.join(k(f'T6.aux.net.unit_minus_x0.{y}.TSO') for y in ('2025', '2030', '2035'))
         + ' k€ in 2025 / 2030 / 2035')
    repro_text('T6.aux.net.unit_minus_x0.TSO', D, t, t)
    for y in ('2030', '2035'):
        t = (f'n5 − x0, {y}: ' + ', '.join(f'{kind} {k(f"T6.aux.net.n5_minus_x0.{y}.{kind}")}'
                                         for kind in ('TSO', 'DSO5', 'DSO7', 'DSO9')) + ' k€.')
        repro_text(f'T6.aux.net.n5_minus_x0.{y}', D, t, t)
    t = (f'The smallest are n5 − x0 at 8 % ({fmt(abs(V(f"T6.dF.8.{C1}")), 0)} €) and unit − x0 at 2 % '
         f'({fmt(abs(V(f"T6.dF.2.{UNIT}")), 0)} €)')
    repro_text(f'T6.dF.8.{C1}', D, t, t, note='smallest |dF| (euro)')
    repro(f'T6.dF.2.{C1}', D, '−182,404.11', 2)
    repro(f'T6.dF.2.{UNIT}', D, '−21,851.61', 2)


# ---- rendering ----------------------------------------------------------------------------------------------------
SIGNED_PREFIXES = ('T3.vmi.', 'T3.step.', 'T1.dF.', 'T1.n.', 'T2.dF_x0.', 'T2.pair.', 'T2.noTV.dF_x0.', 'T4.dF.', 'T4.dec.', 'T5.n5x0.',
                   'T5.pair.', 'T6.dF.', 'T6.vmi.')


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
    if meta.get('v5_header'):         # v5 only (the v4 header is unchanged)
        L += [meta['v5_header'], '']
    for t in tables:
        L += [f'## {t.get("manuscript_table", t["id"])}. {t["title"]}', '', f'*{t["caption"]}*', '', t['convention'],
              '']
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
        for k in ('note_cells', 'kind', 'v5_new'):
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


# ---- predecessor record and cell diff (D3 part 2) -----------------------------------------------------------------
def _cell_core(c):
    return {k: c.get(k) for k in ('value', 'kind', 'model', 'text', 'formula', 'operands', 'source', 'display', 'label',
                                  'bounds', 'reason', 'note')}


# v4 (D3 v4 emit, TASKS.md fefd1673): the only displayed-text changes admitted against v3. Each (old, new) must occur
# exactly once in the predecessor's field; the field must then equal the new text exactly.
T6_V3_ONE_SIDED_DISPLAY = 'worse §'
V4_TEXT_EDITS = {
    ('T3', 'caption'): [('three ageing settings', 'three aging settings')],
    ('T3', 'footnote 1'): [('Ageing settings. Cycling and calendar ageing (case file): cycling-ageing calibration',
                            'Aging settings. Cycling and calendar aging: cycling-aging calibration'),
                           ('Cycling ageing only:', 'Cycling aging only:'),
                           ('No ageing: no capacity fade', 'No aging: no capacity fade')],
    ('T3', 'footnote 3'): [('(cycling ageing only against the case-file ageing;',
                            '(cycling aging only against cycling and calendar aging;'),
                           ('(no ageing against cycling ageing only;', '(no aging against cycling aging only;')],
    ('T3', 'footnote 4'): [('three ageing settings', 'three aging settings')],
    ('T3', 'footnote 6'): [('The earlier ageing table', 'The earlier aging table')],
    ('T6', 'footnote 1'): [(' at 5 and 8 % (§) are one-sided', ' at 5 and 8 % are one-sided'),
                           ('its fixed-operation break-even rate, 3.335 %, is a lower bound on the re-optimised one.',
                            'its break-even rate is at least 3.3 % (the fixed-operation break-even is a lower bound on '
                            'the re-optimised one).')],
    ('T6', 'footnote 6'): [(' on the fixed-operation ΔF vs x0 (§: one-sided, note 1).',
                            ' on the fixed-operation ΔF vs x0; where that ΔF is positive it is one-sided (note 1), and '
                            'the class is "not established (fixed operation)".')],
}
V4_COLUMN_EDITS = {'T3': {0: ('ageing', 'aging')}}


def predecessor_record(rel, built):
    """Record the predecessor tables.json (path, sha256, git status) and diff every cell id and every table text field
    against it. v4 checks (D3 v4 emit; v3's checks against v2 are recorded in v3's tables.json): the predecessor is
    tracked and clean; no cell added or removed; every cell value identical; the only changed cells are the T6 class
    cells of the reference unit at 5 and 8 %, whose display alone changed ('worse §' -> 'not established (fixed
    operation)'); every table keeps its aux cells, note count and rows (T3's row labels mapped v3 -> v4), columns
    identical except V4_COLUMN_EDITS; every text field equals the predecessor's under V4_TEXT_EDITS, each edit used
    exactly once; the predecessor text already carries no TEXT_CLEANUP entry and every table's cleanup provenance is
    unchanged."""
    info = register(rel)
    prev = json.load(open(os.path.join(REPO, rel)))
    pc, nc = prev['cells'], CELLS
    added = sorted(set(nc) - set(pc))
    removed = sorted(set(pc) - set(nc))
    changed, value_diff = {}, []
    for cid in sorted(set(pc) & set(nc)):
        a, b = _cell_core(pc[cid]), json.loads(gate_result_io.dumps(_cell_core(nc[cid])))
        diff = {k: {'prev': a[k], 'new': b[k]} for k in a if a[k] != b[k]}
        if diff:
            changed[cid] = diff
        if a['value'] != b['value']:
            value_diff.append(cid)
    ck('predecessor tables.json is git-tracked with the working-tree blob equal to HEAD',
       info['git_tracked'] and info['equals_head_blob'], {k: info.get(k) for k in ('git_tracked', 'equals_head_blob')})
    ck('predecessor diff: no cell added, no cell removed', added == [] and removed == [],
       {'added': added, 'removed': removed})
    ck(f'predecessor diff: every cell value identical to the predecessor ({len(set(pc) & set(nc))} cells)',
       value_diff == [], value_diff)
    want = {f'T6.class.{r}.{UNIT}' for r in ('5', '8')}
    ok_changed = (set(changed) == want and all(
        set(changed[c]) == {'display'} and changed[c]['display']['prev'] == T6_V3_ONE_SIDED_DISPLAY
        and changed[c]['display']['new'] == T6_ONE_SIDED_DISPLAY for c in want))
    ck('predecessor diff: the only changed cells are T6 n7_y2025_p0.25_e1 class at 5 and 8 %, display alone '
       f'({T6_V3_ONE_SIDED_DISPLAY!r} -> {T6_ONE_SIDED_DISPLAY!r}); value and every other field unchanged',
       ok_changed, changed)
    tdiff, text_bad, struct_bad = {}, [], []
    used = {k: 0 for k in V4_TEXT_EDITS}
    once_bad = []
    for t in prev['tables']:
        nb = [b for b in built if b['id'] == t['id']]
        if not nb:
            tdiff[t['id']] = 'not emitted in this version'
            struct_bad.append(t['id'])
            continue
        nb = nb[0]
        fields = {}
        pairs = [(f, t.get(f), nb.get(f)) for f in ('title', 'caption', 'convention')]
        pairs += [(f'footnote {i + 1}', x, y) for i, (x, y) in enumerate(zip(t.get('footnotes', []),
                                                                            nb.get('footnotes', [])))]
        if 'sub' in t:
            pairs += [(f'sub {i} title', x['title'], y['title']) for i, (x, y) in enumerate(zip(t['sub'], nb['sub']))]
        for f, x, y in pairs:
            exp = x
            for old, new in V4_TEXT_EDITS.get((t['id'], f), []):
                used[(t['id'], f)] += 1
                if (x or '').count(old) != 1:
                    once_bad.append((t['id'], f, old))
                exp = (exp or '').replace(old, new)
            if x != y:
                fields[f] = {'prev': x, 'new': y, 'equal_under_v4_edits': exp == y}
            if (exp or '') != (y or ''):
                text_bad.append(f'{t["id"]} {f}')
        cols_exp = list(t.get('columns') or [])
        for i, (old, new) in V4_COLUMN_EDITS.get(t['id'], {}).items():
            if cols_exp[i] != old:
                struct_bad.append(f'{t["id"]} column {i}')
            cols_exp[i] = new
        rows_prev = t.get('rows')
        if t['id'] == 'T3' and rows_prev is not None:
            lab = {T3_ROW_V3[a]: T3_ROW[a] for a in T3_ARMS}
            rows_prev = [dict(r, label=lab[r['label']]) if r['label'] in lab else dict(r, label=None)
                         for r in rows_prev]
        same_struct = (len(t.get('footnotes', [])) == len(nb.get('footnotes', []))
                       and (t.get('columns') is None or cols_exp == nb.get('columns'))
                       and t.get('aux_cells') == nb.get('aux_cells')
                       and t.get('provenance') == json.loads(gate_result_io.dumps(nb.get('provenance'))))
        if 'rows' in t:
            same_struct = same_struct and json.loads(gate_result_io.dumps(strip_rows(nb['rows']))) == rows_prev
        if 'sub' in t:
            same_struct = same_struct and len(t['sub']) == len(nb['sub']) and all(
                x['columns'] == y['columns'] and json.loads(gate_result_io.dumps(strip_rows(y['rows']))) == x['rows']
                for x, y in zip(t['sub'], nb['sub']))
        if not same_struct:
            struct_bad.append(t['id'])
        tdiff[t['id']] = {'text_fields_changed': fields, 'columns_rows_aux_provenance_identical': same_struct,
                          'columns_prev': t.get('columns'), 'columns_new': nb.get('columns'),
                          'row_labels_prev': [r['label'] for r in t.get('rows', [])],
                          'row_labels_new': [r['label'] for r in nb.get('rows', [])]}
    ck('predecessor diff: every predecessor table emitted with identical aux cells, note count, cleanup provenance, '
       'rows (T3 labels mapped v3 -> v4) and columns (except V4_COLUMN_EDITS)', struct_bad == [], struct_bad)
    ck('predecessor diff: every text field equals the predecessor text under V4_TEXT_EDITS (no other text change)',
       text_bad == [], text_bad)
    ck('V4_TEXT_EDITS: every edit applies to an emitted field and its old text occurs exactly once there',
       all(n >= 1 for n in used.values()) and once_bad == [], {'unused': [k for k, n in used.items() if n == 0],
                                                               'not_once': once_bad})
    ptext = json.dumps([[t.get(f) for f in ('title', 'caption', 'convention')] + t.get('footnotes', [])
                        + [s['title'] for s in t.get('sub', [])] for t in prev['tables']], ensure_ascii=False)
    ck('TEXT_CLEANUP: the predecessor\'s displayed text already carries no entry (v3 cleaned it)',
       all(old not in ptext for old, _ in TEXT_CLEANUP), [old for old, _ in TEXT_CLEANUP if old in ptext])
    log(f'predecessor {rel}: {len(added)} cells added, {len(removed)} removed, {len(changed)} changed (display only); '
        f'{sum(len(v["text_fields_changed"]) for v in tdiff.values() if isinstance(v, dict))} text fields changed')
    return {'path': rel, 'sha256': info['sha256'], 'git_blob_head': info.get('git_blob_head'),
            'schema': prev.get('schema'), 'git_head': prev.get('git_head'),
            'cells_added': added, 'cells_removed': removed, 'cells_changed': changed,
            'cells_value_differs': value_diff, 'tables': tdiff,
            'v4_text_edits': [{'table': k[0], 'field': k[1], 'old': o, 'new': n} for k, v in V4_TEXT_EDITS.items()
                              for o, n in v],
            'v4_column_edits': {k: {str(i): list(e) for i, e in v.items()} for k, v in V4_COLUMN_EDITS.items()}}


# ---- manuscript-facing text (D3 part 3, Planner ruling) --------------------------------------------------------------
# Each entry: (substring removed from the displayed text, its provenance kept in tables.json). Applied to every table's
# title, caption, convention, sub-table titles and notes after the build; the T5 definitions drop the last two through
# DEF_CUTS (their cells keep the recorded source text), so those two occur only in the predecessor's text.
TEXT_CLEANUP = (
    (' (Expert ruling 3, 2026-11-29)', 'Expert ruling 3 (2026-11-29 handback): comparisons within ~3 kEUR of R are '
                                       'reported unresolved (reporting rule; the frozen classifiers are unchanged)'),
    (' (Expert ruling 1, 2026-11-29)', 'Expert ruling 1 (2026-11-29): headline = storage enters between 1.5x and 2x; '
                                       'no interpolated break-even'),
    (' (Expert ruling 4, 2026-11-29)', 'Expert ruling 4 (2026-11-29): n5_y2030_p1_e4 and n5_y2030_p1.25_e4 are one '
                                       'indistinguishable set at 2x'),
    (' (Expert-confirmed reporting form (i))', 'Expert-confirmed reporting form (i) for the SP vs EV table'),
    (' (plan v4.1 section 3a.2 convention)', 'convention (v) as defined in S56_PLAN_v4_1.md section 3a.2'),
    (' (section 3a.4(a))', 'no-TV convention as defined in S56_PLAN_v4_1.md section 3a.4(a)'),
)
INTERNAL_REF_PATTERNS = (r'[Ee]xpert', r'[Rr]uling', r'[Pp]lanner', r'[Aa]ddendum', r'\bplan v\d', r'\bsection \d',
                         r'\bTASKS\b', r'\bstep [A-Z0-9]', r'\bD[123][a-d]?\b', r'\bW\d{2,3}\b')


def clean_text(t):
    for old, _prov in TEXT_CLEANUP:
        t = t.replace(old, '')
    return t


def apply_text_cleanup(built):
    """Remove TEXT_CLEANUP substrings from every displayed text field; record what was removed, where, and its
    provenance in the table's `provenance` (tables.json only)."""
    for t in built:
        prov = []

        def one(where, text):
            for old, why in TEXT_CLEANUP:
                n = text.count(old)
                if n:
                    prov.append({'field': where, 'removed_text': old.strip(), 'occurrences': n, 'provenance': why})
            return clean_text(text)
        for f in ('title', 'caption', 'convention'):
            if t.get(f):
                t[f] = one(f, t[f])
        t['footnotes'] = [one(f'footnote {i + 1}', x) for i, x in enumerate(t.get('footnotes', []))]
        for i, s in enumerate(t.get('sub', [])):
            s['title'] = one(f'sub {i} title', s['title'])
        defs = [{'cell': c, 'removed_from_display': CELLS[c].get('removed')} for c in sorted(CELLS)
                if c.startswith(f'{t["id"]}.def.') and CELLS[c].get('removed')]
        t['provenance'] = {'removed_from_displayed_text': prov, 'definition_cells_display_cuts': defs,
                           'rule': 'manuscript-facing text carries no internal plan reference and no ruling '
                                   'attribution (Planner ruling, D3 part 3); attributions are kept here'}


# ---- main ---------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=f'{REL}/manuscript_tables_v1')
    ap.add_argument('--tables', default=','.join(ALL_TABLES))
    ap.add_argument('--manifest', default=None, help='write the sha256 manifest of an existing output dir and exit')
    ap.add_argument('--predecessor', default=None, help='tables.json of the previous version: its path and sha256 are '
                    'recorded and every cell is diffed against it')
    ap.add_argument('--v5', action='store_true', help='tables v5 (Table 5 completion cells, node-9 pairs, manuscript '
                    'display terms); requires --predecessor ' + V5_PRED)
    ap.add_argument('--compare-v4', default=None, help='compare a v4 regeneration dir with the committed '
                    'manuscript_tables_v4/ byte for byte (run metadata masked) and exit; needs --compare-out')
    ap.add_argument('--compare-out', default=None, help='write-once JSON path of the --compare-v4 summary')
    a = ap.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    os.chdir(REPO)
    global V5
    try:
        if a.compare_v4:
            if not a.compare_out or os.path.exists(a.compare_out):
                raise Refused('--compare-v4 needs a --compare-out path that does not exist')
            ok = compare_v4(a.compare_v4, a.compare_out)
            v = GUARD.verify(0)
            log(f'guard verify(0): {v}')
            return 0 if ok and v == [] else 3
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
        if 'T3' in want:
            t3_precheck()
        if 'T6' in want:
            t6_precheck()
        if a.predecessor and not os.path.isfile(os.path.join(REPO, a.predecessor)):
            raise Refused(f'--predecessor {a.predecessor} does not exist')
        pred_ids = set()
        if a.v5:
            if a.predecessor != V5_PRED or want != list(ALL_TABLES):
                raise Refused(f'--v5 requires --predecessor {V5_PRED} and all six tables')
            V5 = True
            pred_ids = set(json.load(open(os.path.join(REPO, V5_PRED)))['cells'])
        common()
        if V5:
            v5_inputs_check()
        built = []
        if any(t in want for t in ('T2', 'T4')) and 'T1' not in want:
            table_T1()            # T2 / T4 reuse the T1 2x records; built, not emitted
        for t in want:
            log(f'building {t}')
            built.append(BUILDERS[t]())
        apply_text_cleanup(built)      # manuscript-facing text (D3 part 3); attributions kept in each table's provenance
        v5_edits = None
        if V5:
            v5_edits = v5_all_edits(built)
            apply_v5_display(built, v5_edits, pred_ids)
        reproduction(want)
        if V5:
            reproduction_v5()
            pred = predecessor_record_v5(a.predecessor, built, v5_edits)
        else:
            pred = predecessor_record(a.predecessor, built) if a.predecessor else None
        md_probe = render_md(built, {'script_sha256': '0' * 64, 'git_head': '0' * 8, 'finished_utc': started,
                                     'v5_header': V5_HEADER if V5 else None})
        ck('no table text uses the word "baseline" (Expert ruling 1)', 'baseline' not in md_probe.lower())
        sec = {'T3': '\n## Table 7.', 'T6': '\n## Table 10.'} if V5 else {'T3': '\n## T3.', 'T6': '\n## T6.'}
        unit_disp = v5_name(UNIT) if V5 else UNIT
        if 'T6' in want:      # v4: Expert ruling on T6 (TASKS.md fefd1673)
            t6md = md_probe.split(sec['T6'], 1)[1]
            unit_rows = {r: [ln for ln in t6md.split('\n') if ln.startswith(f'| {r} % | {unit_disp} |')]
                         for r in PCT.values()}
            cls = {r: render_cell(f'T6.class.{r}.{UNIT}') for r in PCT.values()}
            ck('T6 n7_y2025_p0.25_e1 class at 5 and 8 % reads exactly "not established (fixed operation)" (cell and '
               'rendered row); at 0 and 2 % "improver"; n5_y2030_p1_e4 "improver" at every rate',
               cls['5'] == cls['8'] == 'not established (fixed operation)' and cls['0'] == cls['2'] == 'improver'
               and all(len(v) == 1 for v in unit_rows.values())
               and all('| not established (fixed operation) |' in unit_rows[r][0] for r in ('5', '8'))
               and all(render_cell(f'T6.class.{r}.{C1}') == 'improver' for r in PCT.values()), cls)
            ck('T6 displayed text: no "§", no "worse", no "3.335"; note 1 states "at least 3.3 %"',
               '§' not in t6md and 'worse' not in t6md and '3.335' not in t6md and 'at least 3.3 %' in t6md)
        if 'T3' in want:      # v4: author's T3 labels (TASKS.md fefd1673)
            t3md = md_probe.split(sec['T3'], 1)[1].split('\n## ', 1)[0]
            ck('T3 displayed text: row labels exactly "Cycling and calendar aging" / "Cycling aging only" / "No aging"; '
               'no "ageing", no "case file" / "case-file"',
               all(f'\n| {lab} | ' in t3md for lab in ('Cycling and calendar aging', 'Cycling aging only', 'No aging'))
               and 'ageing' not in t3md.lower()
               and 'case file' not in t3md and 'case-file' not in t3md,
               [w for w in ('ageing', 'case file', 'case-file') if w in t3md.lower()])
        body = md_probe.split('\n## ', 1)[1] if '\n## ' in md_probe else md_probe
        hits = sorted({m.group(0) for pat in INTERNAL_REF_PATTERNS for m in re.finditer(pat, body)})
        ck('manuscript-facing text: no internal plan reference or ruling attribution in any table title, caption, '
           'convention, cell or note (patterns INTERNAL_REF_PATTERNS)', hits == [], hits)
        if V5:
            v5_md_checks(body)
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
    if V5:
        meta['v5_header'] = V5_HEADER
    all_ok = all(c['ok'] for c in CHECKS) and all(r['ok'] for r in REPRO)
    payload = {
        'schema': SCHEMA_V5 if V5 else SCHEMA, 'script': SCRIPT, 'script_sha256': meta['script_sha256'], 'git_head': head,
        'interpreter': sys.executable, 'started_utc': started, 'finished_utc': finished,
        'tables_emitted': [t['id'] for t in built],
        'tables_not_emitted': {t: 'not requested' for t in ALL_TABLES if t not in [b['id'] for b in built]},
        'text_cleanup': {'rule': 'TEXT_CLEANUP substrings removed from displayed text; provenance per table',
                         'entries': [{'removed_text': o.strip(), 'provenance': w} for o, w in TEXT_CLEANUP],
                         'internal_ref_patterns': list(INTERNAL_REF_PATTERNS)},
        'predecessor': pred,
        'objective_convention': convention_line(),
        'formulas': dict(FORMULAS, **V5_FORMULAS) if V5 else FORMULAS,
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
    if V5:
        payload['v5'] = v5_payload(pred)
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
