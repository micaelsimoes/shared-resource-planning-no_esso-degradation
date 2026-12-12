"""P5.15 S56 step 4 CALIBRATION RE-RUN: derive the frozen spec v4 from spec v3 0b3a0989 (zero solves, reads only).

Why: TASKS.md order 6b (author, 2026-11-26, on report (ii)): calibration (a) re-run spec v4 -- (1) NEW roots (v3's A
root `step4_calib_v1/campaign_s56s4calib_v3_calib_A` exists, stopped by the Planner at ~cycle 35; nothing is written
into step4_calib_v1/); (2) C6 re-defined -> C9 fraction-at-limit as the discriminating test (production-depth IPOPT
returns V multipliers 1e-4-3e-3 on entries below 1.1 pu); (3) the launcher's SIGTERM handler; (4) M1 at the adopted
tolerance and P7 = Q - price + dual diagnostic only (Expert rulings 2, 3 -- already v3's text, carried verbatim).
Every other v3 choice is kept: v4 = v3 loaded verbatim, then ONLY the key paths in `CHANGED_TOP` / `CHANGED_I` /
`CHANGED_DEEP` are set or added; a key-path diff checks that nothing else changed and `UNCHANGED_MUST_HOLD` is compared
equal explicitly. Serialisation as v1-v3 (json.dumps indent 1, sort_keys, default=str); the file name carries the
first 8 hex digits of the text's sha256. Predecessor: v3 (path, sha256).

MODES (all zero-solve; SolveProfileGuard(permitted=()) installed before any project import, verified at 0):
  --derive-c9 --out-dir D           C9's step 4 derivation: per cycle and side, the count of interface V entries at the
                                    limit within the frozen D-3 tolerance (1e-8 x max(1, |v_max|)), from step 4 main
                                    V-1's per-cycle capture (A 1..46, B 1..107), with the evaluator's `c9_from_capture`
                                    (imported); beside: the same at v3's 1.1e-6 (reproduces v3's C9 basis), and the
                                    sidecar-vs-capture cross-check on the stopped v3 A partial (cycles 1..38, hash-
                                    recorded, read only). Writes D/c9_derivation_<stamp>.json (write-once).
  --draft --c9-option O --c9-evidence P --out-dir D   a DRAFT v4 (`draft_step4_calib_spec_v4_<sha8>.json`, tests only)
  --freeze --c9-option O --c9-evidence P              the frozen v4 into the v4 main dir (refuses if one exists)
C9 options implemented (`C9_OPTIONS`): see the dict. The Planner chooses one before the freeze.
Usage: <canonical python> p515_s56_step4_calib_spec_v4_derive.py --freeze --c9-option <O> --c9-evidence <P>
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 calibration spec v4 derivation (zero-solve)').install()

import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
from copy import deepcopy  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

RES = os.path.join('data', 'SRP1', 'Results', 'P515S56')
V3_DIR = os.path.join(RES, 'step4_calib_v1')
V3 = os.path.join(V3_DIR, 'frozen_step4_calib_spec_v3_0b3a0989.json')
V3_SHA8 = '0b3a0989'
V4_DIR = os.path.join(RES, 'step4_calib_v2')
V4_PREFIX = 'frozen_step4_calib_spec_v4_'
DRAFT_PREFIX = 'draft_step4_calib_spec_v4_'
TAG = 'v4'
PHASE = 'calib'
K_OLD = {'A': 46, 'B': 107}
TOL_V4 = 1e-8
TOL_V3 = 1e-6
STOPPED_A_EVAL = os.path.join(V3_DIR, 'campaign_s56s4calib_v3_calib_A', 'evals')
STOPPED_NOTE = os.path.join(V3_DIR, 'STOPPED_BY_PLANNER_NOTE.md')
D3_SPEC = os.path.join(RES, 'step4_diag_v1', 'frozen_step4_diag_spec_v2_ff466289.json')
STEP4_SPEC_V2 = os.path.join(RES, 'step4_main_v2', 'frozen_step4_main_spec_v2_7ca210fb.json')
LAUNCHER = 'p515_s56_step4_calib.py'
EVALUATOR = 'p515_s56_step4_calib_evaluate.py'
HARNESS = 'p515_s44_campaign_harness.py'

UNCHANGED_MUST_HOLD = ('ii_central_and_allowance', 'iii_tail_depth_only', 'objective_convention', 'memory_rule',
                       'measured_vs_projected', 'kind', 'coupling_gates_literals_source', 'cap', 'labels', 'launcher',
                       'solves', 'concurrency_per_campaign', 'v_continuation', 'prefix_gate', 'stop_key',
                       'v_multiplier_capture', 'i_arms_instances_cap.alpha', 'i_arms_instances_cap.arms',
                       'i_arms_instances_cap.cap', 'i_arms_instances_cap.configuration',
                       'i_arms_instances_cap.execution_order', 'i_arms_instances_cap.instances',
                       'i_arms_instances_cap.required_consecutive_cycles', 'i_arms_instances_cap.sigma_fixed_expected',
                       'i_arms_instances_cap.stopping', 'i_arms_instances_cap.v2_declaration', 'i_arms_instances_cap.x0',
                       'decision_rule.verbatim', 'decision_rule.K_old', 'stops.prefix', 'stops.harness_fault',
                       'stops.projection')
CHANGED_TOP = ('version', 'predecessor', 'why_v4', 'stage', 'authority', 'cites', 'roots', 'harness', 'failure_policy',
               'not_permitted', 'captures', 'collision_scan', 'nl_identity_check', 'vi_predictions', 'evaluation')
CHANGED_I = ('i_arms_instances_cap.runs',)
CHANGED_DEEP = ('decision_rule.operational.C6', 'decision_rule.operational.C9', 'decision_rule.c9', 'stops.sigterm')

# The C9 comparisons the Planner chooses from (P5_15_S56_CALIB_V4_READY_REPORT.md, "Blocked on Planner"). Each keeps
# the C9 QUANTITY fixed (the Planner's: fraction of interface V entries at the limit within 1e-8 x max(1, |v_max|)).
C9_OPTIONS = {
    'a_equal_step4_count': {
        'summary': ('held iff, at the terminal cycle (the cap), the at-limit COUNT on every (instance, side) equals step 4 '
                    'main V-1\'s count at its old exit (K_old); parameter-free, read from the derivation'),
        'kind': 'equal_count', 'sides': ['tso', 'dso']},
    'd_recorded_only': {
        'summary': ('no prediction: the at-limit count and fraction are recorded per (instance, side) at the cap, with '
                    'step 4\'s values beside; nothing is held or failed'),
        'kind': 'recorded_only', 'sides': ['tso', 'dso']},
}


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _git(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def paths(obj, prefix=()):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out.update(paths(v, prefix + (str(k),)))
        return out
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(paths(v, prefix + (str(i),)))
        return out
    return {'.'.join(prefix): obj}


def get(obj, dotted):
    for part in dotted.split('.'):
        obj = obj[part]
    return obj


def root(inst):
    return os.path.join(REPO, V4_DIR, f'campaign_s56s4calib_{TAG}_{PHASE}_{inst}')


# ======================================================================================================================
#  C9 derivation from the step 4 records (zero solves)
# ======================================================================================================================
def d3_form_counts(run):
    """At the old exit (the run's last capture line), the post-diagnostics D3 form of v3's C9 basis: per side, the count
    of entries with v_max - v <= 1e-6 x max(1, 1.0) pu (p515_s56_step4_postdiag._box_entry with bound_abs 1.0)."""
    import p515_s56_step4_main_evaluate as E
    import p515_s56_step4_postdiag as PD
    import p515_s56_step4_calib_evaluate as EV
    vb = {'tso': E.v_base(run), 'dso': PD.v_base_dso(run)}
    vmax = EV.v_max_by_block(run)
    ln = run.cap[-1]
    out = {}
    for side in ('tso', 'dso'):
        pe, pd = ln['primal_expectation'][side]['v'], ln['primal_deviation'][side]['v']
        n = 0
        for bi, (node, year, day) in enumerate(run.blocks):
            for si in range(len(run.cap_header['deviation_scenarios'])):
                for t in range(len(pe[bi])):
                    v = (pe[bi][t] + pd[bi][si][t]) / vb[side][node]['v_b_kv']
                    n += (vmax[(node, year, day)] - v) <= TOL_V3 * max(1.0, 1.0)
        out[side] = n
    out['cycle'] = ln['cycle']
    return out


def derive_c9(out_dir):
    import p515_s56_step4_main as L
    import p515_s56_step4_main_evaluate as E
    import p515_s56_step4_postdiag as PD
    import p515_s56_step4_calib_evaluate as EV
    spec2, s2, r2 = L._spec(STEP4_SPEC_V2)
    d3 = _load(D3_SPEC)
    res = {'schema': 'p515_s56_step4_calib_v4_c9_derivation_v1', 'utc': _utc(), 'script': os.path.basename(__file__),
           'script_sha256': sha(os.path.abspath(__file__)), 'git_head': _git('rev-parse', 'HEAD'),
           'evaluator': {'path': EVALUATOR, 'sha256': sha(EVALUATOR)},
           'step4_spec_v2': {'path': r2, 'sha256': s2},
           'tolerance': {'rel': TOL_V4, 'form': 'v_max - v <= 1e-8 x max(1, |v_max|)',
                         'source': {'path': D3_SPEC, 'sha256': sha(D3_SPEC),
                                    'D3_boxes_text': [v for k, v in paths(d3).items() if k.endswith('D3_boxes')]}},
           'definition': ('per side (tso = the TN interface bus of each DN, dso = the DN reference bus), entries = every '
                          '(block, scenario, period); v = V from the per-cycle capture (expectation + deviation copy, kV) / '
                          'v_base kV (E.v_base, PD.v_base_dso); v_max per block from interface_voltage_terminal.json; '
                          'n_at_limit = #entries with v_max - v <= tol_rel x max(1, |v_max|) '
                          '(p515_s56_step4_calib_evaluate.c9_from_capture, imported)'),
           'instances': {}}
    for inst in ('A', 'B'):
        run = E.Run(spec2, 'main', inst, 'V1')
        vmax = EV.v_max_by_block(run)
        s8 = EV.c9_capture_series(run, TOL_V4)
        s6 = EV.c9_capture_series(run, TOL_V3)   # v3's evaluator C9 form: 1e-6 x max(1, 1.1) = 1.1e-6 pu
        d3_form = d3_form_counts(run)              # v3's C9 BASIS numbers (post-diagnostics D3): margin <= 1e-6 pu
        tail = [r for r in s8 if r['tail_depth']]
        prod = [r for r in s8 if not r['tail_depth']]
        k_old = K_OLD[inst]
        at_k = next(r for r in s8 if r['cycle'] == k_old)
        at_k6 = next(r for r in s6 if r['cycle'] == k_old)
        res['instances'][inst] = {
            'eval_dir': os.path.relpath(run.ev, REPO), 'n_cycles': len(s8), 'tail_depth_cycles': run.tail_cycles,
            'v_max_values': sorted(set(vmax.values())),
            'files_sha256': {n: sha(os.path.join(run.ev, n)) for n in ('s56_cycle_capture.jsonl',
                                                                      'interface_voltage_terminal.json',
                                                                      'network_ipopt_solve_records_append.jsonl')},
            'K_old': k_old,
            'at_K_old_tol_1e-8': {side: at_k[side] for side in ('tso', 'dso')},
            'at_K_old_v3_evaluator_form_1.1e-6': {side: at_k6[side] for side in ('tso', 'dso')},
            'at_K_old_d3_form_1e-6_v3_basis': d3_form,
            'tail_depth_cycles_counts_tol_1e-8': {side: sorted({r[side]['n_at_limit'] for r in tail})
                                                  for side in ('tso', 'dso')},
            'production_depth_cycles_counts_tol_1e-8': {side: sorted({r[side]['n_at_limit'] for r in prod})
                                                        for side in ('tso', 'dso')},
            'tail_depth_min_margin_pu': {side: min(r[side]['min_margin_pu'] for r in tail) for side in ('tso', 'dso')},
            'tail_depth_dso_min_margin_pu_max_over_cycles': max(r['dso']['min_margin_pu'] for r in tail),
            'sensitivity_at_K_old_count_by_tol_rel': {
                repr(tol): {side: r[side]['n_at_limit'] for side in ('tso', 'dso')}
                for tol in (0.5e-8, 1e-8, 2e-8, 5e-8, 1e-7, 1e-6)
                for r in [next(x for x in EV.c9_capture_series(run, tol) if x['cycle'] == k_old)]},
            'per_cycle_tol_1e-8': s8,
            'per_cycle_v3_evaluator_form_1.1e-6': [{'cycle': r['cycle'], 'tso': r['tso']['n_at_limit'],
                                                    'dso': r['dso']['n_at_limit']} for r in s6],
        }
    # cross-check on the stopped v3 A partial (bitwise = step 4 main V-1 on cycles 1..38): sidecar sqrt(vmag_sqr) vs the
    # capture V, entry by entry, at both tolerances; the multiplier pattern (beside)
    evs = sorted(glob.glob(os.path.join(STOPPED_A_EVAL, '*')))
    if len(evs) != 1:
        raise SystemExit(f'expected one stopped-A eval dir, got {evs}')
    side_path = os.path.join(evs[0], 's56_interface_v_multipliers.jsonl')
    with open(side_path, encoding='utf-8') as handle:
        lines = [json.loads(t) for t in handle if t.strip()]
    header, body = lines[0], {x['cycle']: x for x in lines[1:] if not x.get('header')}
    runA = E.Run(spec2, 'main', 'A', 'V1')
    vbT, vbD = E.v_base(runA), PD.v_base_dso(runA)
    vmaxA = EV.v_max_by_block(runA)
    cap_by = {x['cycle']: x for x in runA.cap}
    xc = {'sidecar': {'path': side_path, 'sha256': sha(side_path), 'n_cycle_lines': len(body),
                      'cycles': [min(body), max(body)], 'class': 'hash-recorded only (untracked, preserved root)'},
          'stopped_note': {'path': STOPPED_NOTE, 'sha256': sha(STOPPED_NOTE)}, 'per_cycle': [], 'max_abs_v_diff_pu': {},
          'classification_mismatches': {}}
    for tol in (TOL_V4, 1.1e-6):
        xc['classification_mismatches'][repr(tol)] = 0
    for side in ('tso', 'dso'):
        xc['max_abs_v_diff_pu'][side] = 0.0
    for k in sorted(body):
        if k not in cap_by or not body[k].get('captured'):
            continue
        row = {'cycle': k, 'tail_depth_in_step4': k in runA.tail_cycles}
        for side, vb in (('tso', vbT), ('dso', vbD)):
            cs = EV.c9_side(body[k], header, side, TOL_V4)
            cc = EV.c9_from_capture(runA, cap_by[k], side, TOL_V4, vb, vmaxA)
            row[side] = {'sidecar_n_at_limit': cs['n_at_limit'], 'capture_n_at_limit': cc['n_at_limit'],
                         'm_at_limit_min': cs['beside_m_at_limit_min'], 'm_other_max': cs['beside_m_other_max'],
                         'm_times_margin_median': cs['beside_m_times_margin_median'],
                         'm_times_margin_p10_p90': cs['beside_m_times_margin_p10_p90']}
            ln, cl = body[k][side], cap_by[k]
            for bi, (node, year, day) in enumerate(runA.blocks):
                vmax = vmaxA[(node, year, day)]
                for si in range(len(header['scenarios'])):
                    for t in range(header['n_periods']):
                        v_s = math.sqrt(max(ln['vmag_sqr'][bi][si][t], 0.0))
                        v_c = (cl['primal_expectation'][side]['v'][bi][t]
                               + cl['primal_deviation'][side]['v'][bi][si][t]) / vb[node]['v_b_kv']
                        xc['max_abs_v_diff_pu'][side] = max(xc['max_abs_v_diff_pu'][side], abs(v_s - v_c))
                        for tol in (TOL_V4, 1.1e-6):
                            a = (vmax - v_s) <= tol * max(1.0, vmax)
                            b = (vmax - v_c) <= tol * max(1.0, vmax)
                            xc['classification_mismatches'][repr(tol)] += a != b
        xc['per_cycle'].append(row)
    xc['header_v_max_pu'] = sorted({v['v_max_pu'] for v in header['per_block'].values()})
    res['stopped_A_sidecar_cross_check'] = xc
    A, B = res['instances']['A'], res['instances']['B']
    res['step4_reference_counts_at_K_old_tol_1e-8'] = {
        inst: {side: r['at_K_old_tol_1e-8'][side]['n_at_limit'] for side in ('tso', 'dso')}
        for inst, r in (('A', A), ('B', B))}
    res['step4_reference_n_entries'] = {inst: {side: r['at_K_old_tol_1e-8'][side]['n_entries']
                                               for side in ('tso', 'dso')} for inst, r in (('A', A), ('B', B))}
    res['v3_basis_reproduced_d3_form_1e-6'] = {
        'A_tso_186_of_648': A['at_K_old_d3_form_1e-6_v3_basis']['tso'] == 186,
        'A_dso_116_of_648': A['at_K_old_d3_form_1e-6_v3_basis']['dso'] == 116,
        'B_tso_253_of_1296': B['at_K_old_d3_form_1e-6_v3_basis']['tso'] == 253,
        'B_dso_179_of_1296': B['at_K_old_d3_form_1e-6_v3_basis']['dso'] == 179}
    res['note_v3_c9_forms'] = ('v3\'s C9 basis numbers are the post-diagnostics D3 counts (margin <= 1e-6 x max(1, 1.0) '
                               '= 1e-6 pu); v3\'s evaluator C9 used 1e-6 x max(1, v_max) = 1.1e-6 pu; both recorded')
    res['guard'] = {'counts': dict(GUARD.counts), 'verify_failures': GUARD.verify(0)}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'c9_derivation_{_stamp()}.json')
    import gate_result_io as GRIO
    with open(path, 'x', encoding='utf-8') as handle:
        GRIO.dump(res, handle, indent=1, default=GRIO.json_default_item)
    print(json.dumps({'path': path, 'sha256': sha(path),
                      'reference_counts_tol_1e-8': res['step4_reference_counts_at_K_old_tol_1e-8'],
                      'n_entries': res['step4_reference_n_entries'],
                      'tail_depth_counts': {i: res['instances'][i]['tail_depth_cycles_counts_tol_1e-8'] for i in 'AB'},
                      'production_depth_counts': {i: res['instances'][i]['production_depth_cycles_counts_tol_1e-8']
                                                  for i in 'AB'},
                      'v3_basis_reproduced': res['v3_basis_reproduced_d3_form_1e-6'],
                      'v3_evaluator_form_counts_at_K_old': {i: {sd: res['instances'][i][
                          'at_K_old_v3_evaluator_form_1.1e-6'][sd]['n_at_limit'] for sd in ('tso', 'dso')}
                          for i in 'AB'},
                      'cross_check_mismatches': xc['classification_mismatches'],
                      'max_abs_v_diff_pu': xc['max_abs_v_diff_pu'], 'guard': res['guard']}, indent=1))
    return 0 if not res['guard']['verify_failures'] else 2


# ======================================================================================================================
#  the v4 spec
# ======================================================================================================================
def build_v4(c9_option, c9_evidence):
    if c9_option not in C9_OPTIONS:
        raise SystemExit(f'--c9-option must be one of {sorted(C9_OPTIONS)} (the Planner chooses; report "Blocked on '
                         f'Planner")')
    v3_sha = sha(V3)
    if not v3_sha.startswith(V3_SHA8):
        raise SystemExit(f'v3 sha256 {v3_sha} is not {V3_SHA8}')
    v3 = _load(V3)
    ev = _load(c9_evidence)
    if ev.get('schema') != 'p515_s56_step4_calib_v4_c9_derivation_v1' or ev['guard']['verify_failures']:
        raise SystemExit(f'{c9_evidence} is not a clean C9 derivation record')
    ref_counts = ev['step4_reference_counts_at_K_old_tol_1e-8']
    ref_n = ev['step4_reference_n_entries']
    opt = C9_OPTIONS[c9_option]
    comparison = {'kind': opt['kind'], 'sides': list(opt['sides']), 'option': c9_option}
    if opt['kind'] == 'equal_count':
        comparison['reference'] = deepcopy(ref_counts)
    v4 = deepcopy(v3)
    v4['version'] = 4
    v4['predecessor'] = {'path': V3, 'sha256': v3_sha,
                         'relation': ('spec v3 0b3a0989 (committed c330ec3b; instance A launched 2026-11-23 18:57 UTC and '
                                      'stopped by the Planner at ~cycle 35, root preserved, B never launched). v4 is v3 '
                                      'with: new roots under step4_calib_v2/ (root tag v4), C6 retired as a prediction '
                                      'and C9 re-defined (fraction of interface V entries at the limit within the frozen '
                                      'D-3 tolerance 1e-8 x max(1, |v_max|), compared as decision_rule.c9 declares), the '
                                      'launcher SIGTERM handler (stops.sigterm), a collision scan excluding the run\'s own '
                                      'main dir, the required-quantity capture-path map, the current harness sha256. '
                                      'Every v3 key not listed in why_v4 is verbatim')}
    v4['why_v4'] = {
        'reason': ('TASKS.md order 6b (author, 2026-11-26, on report (ii)): calibration (a) re-run spec v4 -- new roots '
                   '(v3\'s A root exists); C6 re-defined -> C9 fraction-at-limit as the discriminating test, since '
                   'production-depth IPOPT returns V multipliers 1e-4-3e-3 on entries below 1.1 pu; launcher SIGTERM '
                   'handler so the monitor record survives an external kill; caps 140 / 320 and the Expert\'s frozen '
                   'decision rule unchanged'),
        'changed_top_level': list(CHANGED_TOP), 'changed_in_i_arms_instances_cap': list(CHANGED_I),
        'changed_deep': list(CHANGED_DEEP), 'unchanged_checked_equal': list(UNCHANGED_MUST_HOLD),
        'derivation_script': os.path.basename(__file__),
        'differences_v3_to_v4': [
            'roots: main_dir step4_calib_v1 -> step4_calib_v2, root_tag v3 -> v4, campaign roots '
            'campaign_s56s4calib_v4_calib_A / _B (and i_arms_instances_cap.runs[*].campaign_root)',
            'decision_rule.operational.C6: the nonzero-multiplier prediction is RETIRED; its statistics are recorded '
            'beside, formula unchanged',
            'decision_rule.operational.C9 + decision_rule.c9: tolerance 1e-6 x max(1, v_max) -> the frozen D-3 tolerance '
            '1e-8 x max(1, |v_max|); comparison [0.10, 0.40] -> decision_rule.c9.comparison (option ' + c9_option + ')',
            'vi_predictions: C6 retired, C9 re-written with basis and on_failure; classification must-hold (stop) vs '
            'recorded; C1-C5, C7, C8, C10 and M1 verbatim',
            'stops.sigterm (new): an external SIGTERM -> the harness interrupt path, lock released, launcher record '
            'written, exit 143; the run is reported as stopped by an external signal',
            'failure_policy: + the SIGTERM stop',
            'captures: + required_quantities (the launcher refuses, naming the quantity, when a capture path is missing)',
            'collision_scan (new): identifiers, name-scan root, predecessor main dirs, what is searched',
            'not_permitted: + writes into step4_calib_v1/ (v3 root and the stopped A partial)',
            'harness: the current harness sha256 (4 harness commits since v3, EV-plan keys only, default absent); the '
            'calibration entry\'s eval key is re-checked at zero solves',
            'nl_identity_check: v3\'s evidence kept; + the v4 zero-solve re-check on the current harness',
            'cites: + v3 spec, the stopped-A note, the C9 derivation, the v4 harness re-check; v3\'s cites verbatim',
            'evaluation.output: step4_calib_v2',
            'stage, authority: v4 wording',
        ],
        'kept_from_v3_explicitly': ['caps A 140 / B 320', 'prefix 46 / 107 bitwise and its excluded keys',
                                    'the frozen decision rule (verbatim)', 'M1 at the adopted tolerance (v3 text)',
                                    'o2 = Q - price + dual, diagnostic only (v3 text)', 'the B 4.5 h projection stop',
                                    'C1-C5, C7, C8, C10', 'serial A then B, one lock per checkout'],
    }
    v4['stage'] = ('P5.15 S56 validation step 4 CALIBRATION RE-RUN, spec v4 (Expert decision 1 (a); TASKS order 6b): arm '
                   'V-1 only on instance A (2025|Winter) and instance B ({2025, 2035} x Summer); x0, alpha 0; '
                   'certification stop disabled; caps A 140, B 320; prefix 1..46 / 1..107 bitwise against step 4 main '
                   'V-1; frozen decision rule; interface V upper-bound multipliers captured; C9 fraction-at-limit; '
                   'SIGTERM-safe launcher record; new roots under step4_calib_v2/')
    v4['authority'] = list(v3['authority']) + [
        'TASKS.md "Order (author, 2026-11-26, on report (ii))" item 6b and the "Deferred to idle time" line (new roots; '
        'C6 -> C9 fraction-at-limit; launcher SIGTERM handler; caps 140/320; Expert frozen decision rule)',
        'Planner task 2026-11-26 (calibration (a) spec v4 build), C9 comparison option ' + c9_option + ' (Planner)']
    cites = deepcopy(v3['cites'])
    cites['spec_v3'] = {'path': V3, 'sha256': v3_sha}
    cites['stopped_A_note'] = {'path': STOPPED_NOTE, 'sha256': sha(STOPPED_NOTE)}
    cites['c9_derivation'] = {'path': c9_evidence, 'sha256': sha(c9_evidence)}
    cites['d3_tolerance_spec_ff466289'] = {'path': D3_SPEC, 'sha256': sha(D3_SPEC)}
    hc = sorted(glob.glob(os.path.join(V4_DIR, 'harness_checks_v4', 'stub', 'compare_*.json')))
    if len(hc) != 1:
        raise SystemExit(f'expected one v4 harness re-check compare file, got {hc}')
    cites['harness_recheck_v4_compare'] = {'path': hc[0], 'sha256': sha(hc[0])}
    cites['tasks'] = {'path': 'TASKS.md', 'sha256_at_freeze': sha('TASKS.md'),
                      'items': 'Order (author, 2026-11-26, on report (ii)) item 6b; "Deferred to idle time" line; '
                               '"Expert rulings on handback 3 (2026-11-23)" items 1-3'}
    v4['cites'] = cites
    v4['roots'] = {'main_dir': V4_DIR, 'root_tag': TAG, 'campaign_roots': {PHASE: {i: root(i) for i in ('A', 'B')}}}
    for r in v4['i_arms_instances_cap']['runs']:
        r['campaign_root'] = root(r['instance'])
    v4['harness'] = {'path': HARNESS, 'sha256': sha(HARNESS),
                     'commit_of_calibration_keys': v3['harness']['commit_of_calibration_keys'],
                     'commit_of_pinned_capture_key': v3['harness']['commit_of_pinned_capture_key'],
                     'predecessor_sha256_in_v3': v3['harness']['sha256'],
                     'commits_since_v3': _git('log', '--format=%h', f"c330ec3b..HEAD", '--', HARNESS).split(),
                     'drift_note': ('harness commits since v3 add the S56 EV-plan keys / settled key / pricing capture '
                                    '(default absent; option-off identity recorded by their own gates). No production '
                                    'module changed since v3 (git log c330ec3b..HEAD on the harness production file '
                                    'list). The V-1 eval key under this harness equals step 4 main\'s on A and B (zero-'
                                    'solve scratch freeze, P5_15_S56_CALIB_V4_READY_REPORT.md), and the live prefix gate '
                                    'checks the trajectory')}
    v4['failure_policy'] = (v3['failure_policy'] + '; v4: an external SIGTERM (stops.sigterm) ends the run as stopped, '
                            'recorded; B is then refused (A must exit 0 with no stop and no SIGTERM)')
    v4['not_permitted'] = list(v3['not_permitted']) + [
        'writes into step4_calib_v1/ (v3\'s main dir: the v3 A root, the stopped A partial, the stale-lock copy)',
        'launching from a draft spec']
    caps = deepcopy(v3['captures'])
    caps['capture_path_assertion'] = (
        'before launch the launcher asserts a capture path for every quantity in required_quantities (each mapped to '
        'named checks of p515_s56_step4_calib.prelaunch; a missing path refuses the launch, naming the quantity), plus '
        'v3\'s list (the main launcher checklist, the two harness key paths, the post hoc sources and functions, the '
        'prefix references and their hashes, the NL identity check)')
    caps['required_quantities'] = {
        'e_b': ['post_hoc_capture_paths.e_b_source_q_blocks', 'main_launcher_capture_path_checklist'],
        'o1': ['post_hoc_capture_paths.o1_price_source_settlement_parts'],
        'o2': ['post_hoc_capture_paths.o2_dual_split_sources', 'post_hoc_capture_paths.o2_dual_split_function',
               'post_hoc_capture_paths.interface_dual_deviation_fields'],
        'interface_dP_omega_rms': ['post_hoc_capture_paths.mismatch_dP_dQ_dV_function',
                                   'post_hoc_capture_paths.v_base_function'],
        'interface_V_upper_multipliers': ['interface_v_multiplier_path'],
        'C9_inputs': ['interface_v_multiplier_path', 'c9_inputs'],
        'per_cycle_records': ['post_hoc_capture_paths.cycle_wall_s_per_cycle', 'per_cycle_records'],
        'terminal_step_to_threshold': ['post_hoc_capture_paths.terminal_step_to_threshold'],
        'tail_depth_rule': ['post_hoc_capture_paths.tail_depth_rule'],
    }
    caps['every_cycle_live'] = (v3['captures']['every_cycle_live'] + '; the C9 inputs (vmag_sqr per entry and side, the '
                                'header\'s per-block v_max_pu) are in the same sidecar')
    v4['captures'] = caps
    v4['collision_scan'] = {
        'identifiers': [f's56s4calib_{TAG}_{PHASE}_A', f's56s4calib_{TAG}_{PHASE}_B', os.path.basename(V4_DIR),
                        V4_PREFIX],
        'name_scan_root': RES,
        'predecessor_main_dirs': [V3_DIR, os.path.join(RES, 'step4_main_v1'), os.path.join(RES, 'step4_main_v2')],
        'excluded': 'the run\'s own main dir (roots.main_dir): its spec, build evidence and records',
        'searched': ('tracked files under data/ (git grep -F, every file type) outside the run\'s own main dir; file and '
                     'directory NAMES under data/SRP1/Results/P515S56 on disk (tracked or not) outside it; the campaign '
                     'roots\' existence. Not searched: contents of untracked files, other branches, '
                     '.claude/worktrees/. The V-1 eval key is NOT an identifier: it equals step 4 main\'s by design (the '
                     'prefix gate\'s premise); eval dirs live under the new roots'),
        'how': 'p515_s56_step4_calib.collision_scan, run by --check and before every --run; refusals name the check',
    }
    hcon = sorted(glob.glob(os.path.join(V4_DIR, 'harness_checks_v4', 'stub', 'compare_*.json')))[0]
    v4['nl_identity_check'] = deepcopy(v3['nl_identity_check'])
    v4['nl_identity_check']['v4_recheck_current_harness'] = {
        'compare': {'path': hcon, 'sha256': sha(hcon)},
        'what': ('the v3 zero-solve stub checks (--stub-run --keys off / on, --compare) re-run on the current harness '
                 '(the v3 checks script, unchanged): keys off vs on identical except the declared field, NL identical, '
                 'multiplier capture = stub values bitwise; and the NL hashes compared with v3\'s stub runs')}
    # decision rule: C6 retired, C9 re-defined
    op = v4['decision_rule']['operational']
    op['C6'] = ('RETIRED as a prediction in v4 (TASKS order 6b: production-depth IPOPT returns V multipliers 1e-4-3e-3 on '
                'entries below 1.1 pu, so a nonzero fraction does not discriminate). Recorded beside, not deciding, '
                'formula unchanged: ' + v3['decision_rule']['operational']['C6'].split('. Held iff')[0] + '; the '
                'nonzero fraction, the absolute-threshold fractions, the joint table and the carrying component')
    ctext = {
        'equal_count': ('held iff n_at_limit equals decision_rule.c9.comparison.reference[instance][side] on every '
                        '(instance, side) in comparison.sides'),
        'recorded_only': 'no held / failed: recorded per (instance, side) with the step 4 reference counts beside',
    }[opt['kind']]
    op['C9'] = ('per instance and side (tso = the TN interface bus of each DN, dso = the DN reference bus), at the '
                'terminal cycle of the multiplier sidecar (the cap), entries = every (block, scenario, period); v = '
                'sqrt(vmag_sqr) (pu); AT THE LIMIT iff v_max_pu - v <= 1e-8 x max(1, |v_max_pu|) (the frozen D-3 '
                'tolerance of ff466289: IPOPT\'s default bound_relax_factor), v_max_pu from the sidecar header per block '
                'and side; n_at_limit and fraction = n_at_limit / n_entries (p515_s56_step4_calib_evaluate.c9_side). '
                'Compared: ' + ctext + '. Recorded beside (not deciding): the terminal cycle\'s tail-depth flag; the same '
                'count from the per-cycle capture (c9_from_capture); v3\'s 1.1e-6 fraction; the multiplier of the '
                'at-limit and other entries and the complementarity product m x margin')
    v4['decision_rule']['c9'] = {
        'quantity': 'fraction (and count) of interface V entries at the upper limit, per (instance, side)',
        'tolerance_rel': TOL_V4,
        'tolerance_form': 'v_max_pu - v <= tolerance_rel x max(1, |v_max_pu|), v = sqrt(vmag_sqr)',
        'tolerance_source': {'path': D3_SPEC, 'sha256': sha(D3_SPEC),
                             'text': 'D3_boxes: a value is outside when -margin > 1e-8 x max(1, |bound|) '
                                     '(d3.bound_tol_rel, IPOPT default bound_relax_factor)'},
        'evaluated_at': 'the terminal cycle of the multiplier sidecar (the cap), as v3\'s C6 / C9',
        'functions': {'sidecar': f'{EVALUATOR}:c9_side', 'capture_beside': f'{EVALUATOR}:c9_from_capture'},
        'comparison': comparison,
        'option_summary': opt['summary'],
        'derivation': {'evidence': {'path': c9_evidence, 'sha256': sha(c9_evidence)},
                       'step4_reference_counts_at_K_old': ref_counts, 'step4_n_entries': ref_n,
                       'tail_depth_counts_constant': {i: ev['instances'][i]['tail_depth_cycles_counts_tol_1e-8']
                                                      for i in ('A', 'B')},
                       'production_depth_counts': {i: ev['instances'][i]['production_depth_cycles_counts_tol_1e-8']
                                                   for i in ('A', 'B')},
                       'tail_depth_min_margin_pu': {i: ev['instances'][i]['tail_depth_min_margin_pu']
                                                    for i in ('A', 'B')},
                       'stopped_A_cross_check_mismatches': ev['stopped_A_sidecar_cross_check'][
                           'classification_mismatches'],
                       'stopped_A_cross_check_max_abs_v_diff_pu': ev['stopped_A_sidecar_cross_check'][
                           'max_abs_v_diff_pu']},
    }
    v4['stops'] = deepcopy(v3['stops'])
    v4['stops']['sigterm'] = ('an external SIGTERM to the launcher (v4 SigtermHandler): the harness interrupt path '
                              '(SIGTERM and reap the child, records so far kept), the lock released if this process '
                              'holds it, the monitor stopped, the launcher record written with the signal times, exit '
                              '143. A second SIGTERM is recorded only; one before the launch prevents the launch. SIGKILL '
                              'cannot be handled (no record; the lock would stay, as in v3)')
    # predictions
    recorded = deepcopy(v3['vi_predictions']['recorded'])
    recorded['C6'] = ('RETIRED in v4 (not a prediction): the multiplier statistics are recorded beside. v3 text: '
                      + v3['vi_predictions']['recorded']['C6'])
    A_t, A_d = ref_counts['A']['tso'], ref_counts['A']['dso']
    B_t, B_d = ref_counts['B']['tso'], ref_counts['B']['dso']
    basis = (f'step 4 main V-1 records (zero solves, {c9_evidence}): at the old exit the at-limit counts within 1e-8 x '
             f'max(1, 1.1) were A tso {A_t}/{ref_n["A"]["tso"]}, dso {A_d}/{ref_n["A"]["dso"]}; B tso {B_t}/'
             f'{ref_n["B"]["tso"]}, dso {B_d}/{ref_n["B"]["dso"]}, the SAME on every tail-depth cycle (A '
             f'{ev["instances"]["A"]["tail_depth_cycles_counts_tol_1e-8"]}, B '
             f'{ev["instances"]["B"]["tail_depth_cycles_counts_tol_1e-8"]}) and 0 on every production-depth cycle; the '
             f'DSO side\'s smallest tail-depth margin is {ev["instances"]["A"]["tail_depth_min_margin_pu"]["dso"]:.2e} / '
             f'{ev["instances"]["B"]["tail_depth_min_margin_pu"]["dso"]:.2e} pu (> the tolerance); on the stopped v3 A '
             f'(cycles 1-38) the sidecar and the capture classify every entry alike')
    if opt['kind'] == 'equal_count':
        c9_text = (f'at the cap, the at-limit count within 1e-8 x max(1, |v_max|) equals step 4\'s old-exit count on '
                   f'every (instance, side): A tso {A_t}, dso {A_d}; B tso {B_t}, dso {B_d}.')
    else:
        c9_text = ('no prediction: the at-limit count and fraction within 1e-8 x max(1, |v_max|) are recorded per '
                   '(instance, side) at the cap, with step 4\'s old-exit counts beside.')
    recorded['C9'] = c9_text + ' Basis: ' + basis + '.'
    v4['vi_predictions'] = {
        'recorded': recorded,
        'recorded_failure': v3['vi_predictions']['recorded_failure'],
        'M1_adopted_tolerance': v3['vi_predictions']['M1_adopted_tolerance'],
        'also_record': list(v3['vi_predictions']['also_record']) + [
            'the SIGTERM record (signal times) when a signal arrived', 'C9 beside fields (capture count, v3 fraction, '
            'multipliers, m x margin)'],
        'changed_in_v4': {
            'C6': {'text': recorded['C6'], 'basis': 'TASKS order 6b; the stopped v3 A sidecar (production depth: '
                                                    'multiplier median 1e-3-1e-2 on entries below the limit)',
                   'on_failure': 'not applicable (retired)'},
            'C9': {'text': c9_text, 'basis': basis,
                   'on_failure': 'recorded, not a stop (as v3\'s C9); reported with the beside fields'},
        },
        'unchanged_verbatim_from_v3': ['C1', 'C2', 'C3', 'C4', 'C5', 'C7', 'C8', 'C10', 'M1'],
        'classification': {
            'must_hold_stop': {'C1': 'the prefix is bitwise (stops.prefix: a difference stops the run)',
                               'harness_fault': 'stops.harness_fault', 'B_projection': 'stops.projection (> 4.5 h)',
                               'sigterm': 'stops.sigterm (external)'},
            'recorded_not_stop': ['C2', 'C3', 'C4', 'C5', 'C7', 'C8', 'C9', 'C10', 'M1', 'the decision-rule verdict'],
            'retired': ['C6']},
    }
    v4['evaluation'] = {'script': (f'{EVALUATOR} (zero-solve; spec-driven: v4 C6 retired, C9 per decision_rule.c9; '
                                   'committed with the evidence)'), 'output': V4_DIR}
    # ---- the key-path check
    for k in UNCHANGED_MUST_HOLD:
        if get(v3, k) != get(v4, k):
            raise SystemExit(f'{k} changed')
    p3, p4 = paths(v3), paths(v4)
    changed = sorted(k for k in set(p3) | set(p4) if p3.get(k, '<absent>') != p4.get(k, '<absent>'))
    bad = [k for k in changed if not (k.split('.')[0] in CHANGED_TOP
                                      or any(k == c or k.startswith(c + '.') for c in CHANGED_I + CHANGED_DEEP)
                                      or (k.startswith('i_arms_instances_cap.runs.') and k.endswith('.campaign_root')))]
    if bad:
        raise SystemExit(f'unexpected changes from v3: {bad}')
    return v4, changed


def write_spec(v4, changed, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    if any(f.startswith(prefix) for f in os.listdir(out_dir)):
        raise SystemExit(f'a spec with prefix {prefix} already exists in {out_dir}')
    text = json.dumps(v4, indent=1, sort_keys=True, default=str)
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = os.path.join(out_dir, f'{prefix}{digest[:8]}.json')
    with open(path, 'x', encoding='utf-8') as handle:
        handle.write(text)
    print(json.dumps({'path': path, 'sha256': digest, 'n_changed_paths_vs_v3': len(changed),
                      'changed_top_level': sorted({k.split('.')[0] for k in changed}),
                      'c9_comparison': v4['decision_rule']['c9']['comparison'],
                      'guard': {'counts': dict(GUARD.counts), 'verify_failures': GUARD.verify(0)}}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--derive-c9', action='store_true')
    ap.add_argument('--draft', action='store_true')
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--c9-option')
    ap.add_argument('--c9-evidence')
    ap.add_argument('--out-dir')
    a = ap.parse_args()
    if a.derive_c9 and a.out_dir:
        return derive_c9(a.out_dir)
    if (a.draft and a.out_dir) or a.freeze:
        if not a.c9_evidence:
            ap.error('--c9-evidence P is required')
        v4, changed = build_v4(a.c9_option, a.c9_evidence)
        if a.freeze:
            return write_spec(v4, changed, V4_DIR, V4_PREFIX)
        return write_spec(v4, changed, a.out_dir, DRAFT_PREFIX)
    ap.error('--derive-c9 --out-dir D | --draft --c9-option O --c9-evidence P --out-dir D | --freeze --c9-option O '
             '--c9-evidence P')


if __name__ == '__main__':
    sys.exit(main())
