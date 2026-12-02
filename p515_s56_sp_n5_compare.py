"""P5.15 S56 run-2 evaluation -- the SP n5 COMPARISON: zero-solve scoring of the run-2 predictions N1-N8, the within-SP
result dF_SP = F_SP(n5_y2030_p1_e4) - F_SP(x0) with its resolution and decomposition (EV pair beside), and the projected
re-pricing of run 3 (n7_y2025_p0.25_e1) from the two measured SP runs. Read-only on every input; writes only --out (a
NEW directory; refuses when it exists).

Why a separate script: the committed SP evaluator `p515_s56_sp_eval.py` (f0a01f40) evaluates ONE run and scores the
P1-P8 schema; the run-2 predictions use the N1-N8 schema (`sp2x_v2_predictions_n5_v1.json`) and the result is a
difference of two runs. The evaluator ran unchanged on n5 (`sp2x_v1/eval_n5_y2030_p1_e4/`); this script reads its
output and the x0 output (`sp2x_v1/eval_x0/`) and the two runs' production artefacts.

INPUTS (relative to the repository root; each listed with bytes and sha256 in the output):
  SP x0 / n5 evaluator outputs  sp2x_v1/eval_x0/sp_eval.json, sp2x_v1/eval_n5_y2030_p1_e4/sp_eval.json
  SP x0 / n5 eval dirs          <sp2x_v1>/<instance.eval_dir_rel>/ s56_cost_breakdown.json, component_levels_terminal.json
                                (n5 also network_failures_s39_D.jsonl)
  EV x0 / n5 settled (beside)   pilot_ev_v1 launch_001 x0_i1 (the x0 F_set 812,007,610.45 of P4), phase2x_ev_v2
                                launch_006 n5_y2030_p1_e4 settled (F_set 811,825,206.34; dF_EV -182,404.11)
  predictions                   sp2x_v1/sp2x_v2_predictions_n5_v1.json (Planner, recorded before the n5 launch)
  n7 preflight                  sp2x_v1/preflight/<ts>_n7_y2025_p0_25_e1/preflight.json (main copy)

FORMULAS (objective convention: EUR of total discounted cost; gross = production gross_operational_cost, settlement-
excluded in full on the coupled arm; F = I + gross(K) - TV(K); K = 300):
  dF_SP           = F_n5(K) - F_x0(K); dI, dgross, dTV likewise (dF = dI + dgross - dTV, checked to
                    D.identity_tolerance of the six summands)
  dgross by component = d of component_levels_terminal.totals_weighted {generation_cost, flexibility_cost_internal,
                    detector_penalty_total}; per (year, network) d of sum over blocks of weighted (generation +
                    flexibility_internal + detector); gross == generation + flexibility_internal + detector is checked per
                    run to D.identity_tolerance (N1)
  d settlement    = d of s56_cost_breakdown.recourse_components.interface_settlement_deviation_tso (the price-exchange
                    covariance term; not part of gross, which excludes the settlement in full), and of
                    interface_settlement_total
  resolution      = terminal step |F(K) - F(K-1)| of each run, bar_K (max step over the last W = 10) of each run, S (max
                    - min F over the last W) of each run (all from the evaluator outputs); |dF| / sum of bars, |dF| / sum
                    of S; per-cycle dF(k) = F_n5(k) - F_x0(k) over k in [k_lo, K], k_lo = max(k*_x0, k*_n5): min, max,
                    range; dF at the exit views (F_n5(k*_n5) - F_x0(k*_x0)); tail drift F(K) - F(200) of each run and
                    the least-squares slope of F over the stated windows; d of the 2025 blocks (no storage in 2025 in
                    either plan) as an observed same-problem difference
  class at R      = plan section 3 settled rule restricted to the terms computable on the SP path: |dF| >= R and
                    S(n5) + S(x0) <= R/4 (R = P.R_EUR); PR, G, A and gates are NOT computable (the settled view refuses
                    SP dirs: no s56_pricing_terminal.json), so the class is reported as 'on the computable terms only';
                    Expert ruling 3 band: |dF| within 3,000 EUR of R -> unresolved
  re-pricing      = PROJECTED. Measured r_SP(n5) = mean cycle_wall_s(2..K) n5 / x0; SP/EV factor f = r_SP(n5) /
                    r_EV(n5) for each same-launch EV n5 ratio (eval_x0 repricing table); n7 central r = r_EV(n7) x f over
                    every (EV n7 ratio, f) pair; bracket [min EV n7 ratio, max(central max, SP probe max ratio)];
                    wall(r) = x0 fixed + r x x0 scalable (the 7b-3 formula); disk low = x0 P8 x r_low, high = n5 P8 x
                    r_high / r_SP(n5); RSS = max(x0, n5 peak tree RSS) x SP probe RSS ratio
Guards: SolveProfileGuard(permitted=()) installed before any repository import, verify(0); pickle load/loads blocked.
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 SP n5 comparison (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('SP n5 comparison: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('SP n5 comparison: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_sp_n5_compare_v1'
REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
SP = os.path.join(REL, 'sp2x_v1')
DEFAULTS = {
    'sp_x0_eval': os.path.join(SP, 'eval_x0', 'sp_eval.json'),
    'sp_n5_eval': os.path.join(SP, 'eval_n5_y2030_p1_e4', 'sp_eval.json'),
    'ev_x0_dir': os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1'),
    'ev_n5_dir': os.path.join(REL, 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                              '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'),
    'predictions': os.path.join(SP, 'sp2x_v2_predictions_n5_v1.json'),
}
DF_EV_REPORTED = -182404.11          # P5_15_S56_PHASE2X_REPORT.md (dF_set, candidate 1), checked to the cent
E_EV = 17494.05                      # EV exit error (pilot, AA on) -- reported beside, NOT applied to SP
EXPERT_BAND_EUR = 3000.0             # Expert ruling 3 (2026-11-29): comparisons within ~3 kEUR of R are unresolved
COMPONENTS = ('generation_cost', 'flexibility_cost_internal', 'detector_penalty_total')
CHECKS = []
READ = {}


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} {name}' + (f' -- {str(detail)[:400]}' if not ok and detail is not None else ''))
    return bool(ok)


class Refused(Exception):
    pass


def rd(rel):
    p = os.path.join(CODE_ROOT, rel)
    if not os.path.isfile(p):
        raise Refused(f'input missing: {rel}')
    if rel not in READ:
        READ[rel] = {'bytes': os.path.getsize(p), 'sha256': D.sha256_file(p)}
    return p


def rj(rel):
    return D.load_json(rd(rel))


def slope(points):
    """Least-squares slope (EUR / cycle) of [(k, F)]."""
    n = len(points)
    mk = sum(k for k, _ in points) / n
    mf = sum(f for _, f in points) / n
    return sum((k - mk) * (f - mf) for k, f in points) / sum((k - mk) ** 2 for k, _ in points)


def run_levels(eval_dir_rel):
    bd = rj(os.path.join(eval_dir_rel, 's56_cost_breakdown.json'))
    cl = rj(os.path.join(eval_dir_rel, 'component_levels_terminal.json'))
    tw = cl['totals_weighted']
    by = {}
    for b in cl['blocks'].values():
        net = 'TSO' if b['kind'] == 'TSO' else f"DSO{b['node_id']}"
        w = b['weighted']
        by.setdefault(f"{b['year']}|{net}", 0.0)
        by[f"{b['year']}|{net}"] += sum(w[c] for c in COMPONENTS)
    rc = bd['recourse_components']
    comp = {c: tw[c] for c in COMPONENTS}
    gsum = sum(comp.values())
    return {'eval_dir': eval_dir_rel, 'I': bd['investment_cost_eur'], 'gross': bd['gross_operational_cost_eur'],
            'TV': bd['terminal_value_credit_eur'], 'F': bd['total_planning_cost_eur'], 'components': comp,
            'components_sum': gsum, 'gross_minus_components_sum': bd['gross_operational_cost_eur'] - gsum,
            'components_identity_tolerance': D.identity_tolerance(list(comp.values())),
            'flexibility_per_dso_active_down': {k: v.get('flex_p_down') for k, v in
                                                ((bd.get('flexibility_cost_eur') or {}).get('per_dso') or {}).items()},
            'interface_settlement_deviation_tso': rc.get('interface_settlement_deviation_tso'),
            'interface_settlement_total': rc.get('interface_settlement_total'),
            'q_convention': rc.get('q_convention'), 'leak_detector_priced_loss_eur':
                (bd.get('leak_detector') or {}).get('priced_loss_eur'),
            'by_year_network': by}


def delta(a, b):
    """b - a for the run_levels dicts (b = plan, a = x0)."""
    out = {k: b[k] - a[k] for k in ('I', 'gross', 'TV', 'F')}
    out['components'] = {c: b['components'][c] - a['components'][c] for c in COMPONENTS}
    out['settlement_deviation_tso'] = (b['interface_settlement_deviation_tso'] or 0.0) - (
        a['interface_settlement_deviation_tso'] or 0.0)
    out['settlement_total'] = (b['interface_settlement_total'] or 0.0) - (a['interface_settlement_total'] or 0.0)
    out['by_year_network'] = {k: b['by_year_network'][k] - a['by_year_network'][k] for k in sorted(a['by_year_network'])}
    out['by_year'] = {}
    for k, v in out['by_year_network'].items():
        y = k.split('|')[0]
        out['by_year'][y] = out['by_year'].get(y, 0.0) + v
    out['flexibility_per_dso_active_down'] = {k: (b['flexibility_per_dso_active_down'].get(k) or 0.0) - (
        a['flexibility_per_dso_active_down'].get(k) or 0.0) for k in a['flexibility_per_dso_active_down']}
    out['recombination_dI_plus_dgross_minus_dTV'] = out['I'] + out['gross'] - out['TV']
    out['recombination_abs_diff'] = abs(out['recombination_dI_plus_dgross_minus_dTV'] - out['F'])
    out['recombination_tolerance'] = D.identity_tolerance([a['I'], a['gross'], a['TV'], b['I'], b['gross'], b['TV']])
    out['dgross_component_sum'] = sum(out['components'].values())
    return out


def compare(a):
    ex0, ex5 = rj(a.sp_x0_eval), rj(a.sp_n5_eval)
    pred = rj(a.predictions)
    for name, e in (('x0', ex0), ('n5', ex5)):
        ck(f'SP {name} evaluator output: all_checks_ok', e['all_checks_ok'] is True,
           [c for c in e['checks'] if not c['ok']])
    K = ex5['instance']['cap']
    ck('both runs at the same cap K and frozen spec', K == ex0['instance']['cap'] and
       ex5['instance']['frozen_spec'] == ex0['instance']['frozen_spec'], [K, ex0['instance']['cap']])
    sp0 = run_levels(os.path.join(SP, ex0['instance']['eval_dir_rel']))
    sp5 = run_levels(os.path.join(SP, ex5['instance']['eval_dir_rel']))
    ev0, ev5 = run_levels(a.ev_x0_dir), run_levels(a.ev_n5_dir)
    for name, r, e in (('SP x0', sp0, ex0), ('SP n5', sp5, ex5)):
        ck(f'{name}: breakdown F == evaluator F_K', r['F'] == e['F_identity']['F_K'], [r['F'], e['F_identity']['F_K']])
    dsp, dev = delta(sp0, sp5), delta(ev0, ev5)
    for name, d in (('SP', dsp), ('EV', dev)):
        ck(f'{name}: dF == dI + dgross - dTV (identity tolerance)', d['recombination_abs_diff'] <=
           d['recombination_tolerance'], [d['recombination_abs_diff'], d['recombination_tolerance']])
    ck('EV dF_set reproduces the reported -182,404.11', round(dev['F'], 2) == DF_EV_REPORTED, dev['F'])

    # ---- resolution
    F0 = {t['cycle']: t['F_eur'] for t in ex0['trajectory']}
    F5 = {t['cycle']: t['F_eur'] for t in ex5['trajectory']}
    k0, k5 = ex0['certification']['k_star'], ex5['certification']['k_star']
    k_lo = max(k0, k5)
    dk = {k: F5[k] - F0[k] for k in range(k_lo, K + 1)}
    windows = {'x0_251_300': (F0, 251, 300), 'n5_251_300': (F5, 251, 300), 'x0_200_283': (F0, 200, 283),
               'n5_200_283_pre_lapse': (F5, 200, 283), 'n5_289_300_post_lapse': (F5, 289, 300)}
    slopes = {n: slope([(k, f[k]) for k in range(lo, hi + 1)]) for n, (f, lo, hi) in windows.items()}
    res = {
        'terminal_step_eur': {'x0': ex0['terminal_step']['step_eur'], 'n5': ex5['terminal_step']['step_eur']},
        'terminal_step_over_threshold': {'x0': ex0['terminal_step']['ratio'], 'n5': ex5['terminal_step']['ratio']},
        'bar_K_eur': {'x0': ex0['settled_view']['bar_K_eur'], 'n5': ex5['settled_view']['bar_K_eur']},
        'S_eur': {'x0': ex0['settled_view']['S_eur'], 'n5': ex5['settled_view']['S_eur']},
        'k_star': {'x0': k0, 'n5': k5},
        'exit_view_F': {'x0': ex0['exit_view_at_k_star']['F'], 'n5': ex5['exit_view_at_k_star']['F']},
        'exit_view_bar': {'x0': ex0['exit_view_at_k_star']['bar'], 'n5': ex5['exit_view_at_k_star']['bar']},
        'tail_drift_F_K_minus_F_200': {'x0': F0[K] - F0[200], 'n5': F5[K] - F5[200]},
        'least_squares_slope_eur_per_cycle': slopes,
        'per_cycle_dF': {'window': [k_lo, K], 'min': min(dk.values()), 'argmin': min(dk, key=dk.get),
                         'max': max(dk.values()), 'argmax': max(dk, key=dk.get),
                         'range': max(dk.values()) - min(dk.values()),
                         'last_W': {k: dk[k] for k in range(K - 9, K + 1)},
                         'last_W_range': max(dk[k] for k in range(K - 9, K + 1)) - min(dk[k] for k in range(K - 9, K + 1))},
        'dF_exit_views': ex5['exit_view_at_k_star']['F'] - ex0['exit_view_at_k_star']['F'],
        'dF_2025_blocks_SP': dsp['by_year'].get('2025'), 'dF_2025_blocks_EV': dev['by_year'].get('2025'),
        'e_EV_not_transferred': {'e_EV': E_EV, 'note': 'measured on EV pair offsets with AA on; SP runs AA off under '
                                 'the coupling; no SP replicate exists -- not applied'}}
    res['sum_terminal_steps'] = sum(res['terminal_step_eur'].values())
    res['sum_bars'] = sum(res['bar_K_eur'].values())
    res['sum_S'] = sum(res['S_eur'].values())
    res['abs_dF_over_sum_bars'] = abs(dsp['F']) / res['sum_bars']
    res['abs_dF_over_sum_S'] = abs(dsp['F']) / res['sum_S']
    R = P.R_EUR
    cls = {'R': R, 'abs_dF_ge_R': abs(dsp['F']) >= R, 'S_pair': res['sum_S'], 'S_pair_le_R_over_4':
           res['sum_S'] <= P.V_PAIR_FRACTION * R, 'R_over_4': P.V_PAIR_FRACTION * R,
           'margin_R_over_4_minus_S_pair': P.V_PAIR_FRACTION * R - res['sum_S'],
           'not_computable': ['PR', 'G', 'A', 'gates (settled view refuses SP dirs: no s56_pricing_terminal.json)'],
           'expert_band': {'abs_dF_minus_R': abs(dsp['F']) - R, 'within_3k_of_R': abs(abs(dsp['F']) - R) <=
                           EXPERT_BAND_EUR},
           'production_priced_residual_pr_beside': {'x0': None, 'n5': None, 'note': 'production per-cycle '
                                                    'priced_residual_pr (P-deviation price only; harness: "mixed-'
                                                    'convention reporting field, read by no acceptance test") -- NOT '
                                                    'the plan section 3 PR'}}
    for name, e in (('x0', ex0), ('n5', ex5)):
        bdp = rj(os.path.join(SP, e['instance']['eval_dir_rel'], 's56_cost_breakdown.json'))
        cls['production_priced_residual_pr_beside'][name] = (bdp.get('priced_residual_pr') or {}).get(
            'value_terminal_cycle')
    cls['class_on_computable_terms'] = ('improver' if cls['abs_dF_ge_R'] and cls['S_pair_le_R_over_4'] and dsp['F'] < 0
                                        else 'worse' if cls['abs_dF_ge_R'] and cls['S_pair_le_R_over_4']
                                        else 'unresolved')

    # ---- failures (n5)
    nf = D._jsonl(rd(os.path.join(SP, ex5['instance']['eval_dir_rel'], 'network_failures_s39_D.jsonl')))
    fsum = {}
    for x in nf:
        key = f"{x.get('agent')}|{x.get('node_id')}|{x.get('year')}|{x.get('day')}|{x.get('class')}"
        fsum.setdefault(key, []).append(x.get('cycle'))
    non_opt = {int(k): v['non_optimal'] for k, v in ex5['ipopt_by_cycle'].items() if v['non_optimal']}
    non_prim = {int(k): v['non_primary_attempts'] for k, v in ex5['ipopt_by_cycle'].items() if v['non_primary_attempts']}
    failures = {'n_events': len(nf), 'by_agent_node_year_day_class': {k: {'n': len(v), 'cycles': v}
                                                                     for k, v in sorted(fsum.items())},
                'primary_terminations': sorted({x.get('primary_termination') for x in nf}),
                'ipopt_non_optimal_by_cycle': non_opt, 'ipopt_non_primary_attempts_by_cycle': non_prim,
                'evaluator_failures': ex5['failures']}

    # ---- predictions N1-N8
    P5 = pred['predictions']
    fl5 = ex5['failures']
    sc = {}

    def put(pid, ok, measured, statement):
        sc[pid] = {'role': P5[pid]['role'], 'text': P5[pid]['text'], 'statement': statement, 'measured': measured,
                   'outcome': 'HELD' if ok else 'FAILED'}

    n1 = all(abs(r['gross_minus_components_sum']) <= r['components_identity_tolerance'] for r in (sp0, sp5)) and \
        all(e['F_identity']['identity_abs_diff_eur'] == 0.0 for e in (ex0, ex5))
    put('N1_identity', n1, {'x0_gross_minus_components': sp0['gross_minus_components_sum'],
                            'n5_gross_minus_components': sp5['gross_minus_components_sum'],
                            'tolerances': [sp0['components_identity_tolerance'], sp5['components_identity_tolerance']],
                            'F_identity_abs_diff': [ex0['F_identity']['identity_abs_diff_eur'],
                                                    ex5['F_identity']['identity_abs_diff_eur']]},
        'gross == generation + flexibility_internal + detector (to D.identity_tolerance) on both runs; |total - (I + '
        'gross - TV)| == 0 on both')
    put('N2_investment', sp5['I'] == 944672.0860765042 and sp5['TV'] > 0, {'I': sp5['I'], 'TV': sp5['TV']},
        'I == 944672.0860765042 (float equality) and TV(K) > 0')
    put('N3_mechanism', (sp5['interface_settlement_deviation_tso'] or 0) > 0,
        {'n5': sp5['interface_settlement_deviation_tso'], 'x0': sp0['interface_settlement_deviation_tso']},
        'interface_settlement_deviation_tso > 0')
    put('N4_settlement', abs(sp5['interface_settlement_total']) <= 10000.0,
        {'n5': sp5['interface_settlement_total'], 'x0': sp0['interface_settlement_total']},
        '|SP interface_settlement_total| <= 10,000 EUR')
    put('N5_result_sign', dsp['F'] < 0, dsp['F'], 'dF_SP(n5 - x0) < 0')
    put('N6_certification', k5 is not None and k5 <= K, {
        'k_star': k5, 'production_certified': ex5['certification']['production_recorded_certification'].get('certified'),
        'would_certify_each_of_last_W': ex5['certification']['would_certify_each_of_last_window'],
        'streak_resets_after_convergence': ex5['certification']['streak_resets_after_convergence']},
        'k* <= 300 (certifies by 300)')
    wall_h, rss, disk = ex5['walls']['child_wall_h'], ex5['rss']['record_peak_tree_rss_gib'], ex5['disk'][
        'P8_eval_plus_ipopt_logs_gib']
    n7p = {'wall_18.8_20.7_h': 18.8 <= wall_h <= 20.7, 'rss_le_16.5_gib': rss <= 16.5, 'disk_3.1_3.6_gib':
           3.1 <= disk <= 3.6}
    put('N7_resources', all(n7p.values()), {'child_wall_h': wall_h, 'peak_tree_rss_gib': rss, 'disk_gib': disk,
                                            'parts': n7p}, 'wall 18.8-20.7 h; peak tree RSS <= 16.5 GiB; disk 3.1-3.6 GiB')
    put('N8_failures', fl5['unrecovered'] == 0 and (sp5['leak_detector_priced_loss_eur'] or 0) <= 25.0,
        {'unrecovered': fl5['unrecovered'], 'network_failure_classes': fl5['network_failure_classes'],
         'esso_recovery_events': fl5['n_esso_recovery_events'], 'local_solve_failures': fl5['local_solve_failures'],
         'leak_priced_loss_eur': sp5['leak_detector_priced_loss_eur']},
        '0 unrecovered failures; ESSO recovery events reported; leak <= 25 EUR')

    # ---- re-pricing n7 (PROJECTED)
    rp0 = ex0['repricing']
    w0, w5 = ex0['walls'], ex5['walls']
    fixed0 = w0['build_s'] + w0['terminal_phase_s'] + w0['other_s']
    scal0 = w0['init_round_s'] + w0['sum_cycles_s']
    fixed5 = w5['build_s'] + w5['terminal_phase_s'] + w5['other_s']
    scal5 = w5['init_round_s'] + w5['sum_cycles_s']
    r_sp_n5 = w5['mean_2_to_K'] / w0['mean_2_to_K']
    ev_n5 = [v['n5_y2030_p1_e4']['ratio_to_x0'] for v in rp0['ev_same_launch'].values() if 'n5_y2030_p1_e4' in v]
    ev_n7 = [v['n7_y2025_p0.25_e1']['ratio_to_x0'] for v in rp0['ev_same_launch'].values() if 'n7_y2025_p0.25_e1' in v]
    f = [r_sp_n5 / x for x in ev_n5]
    central = [x * y for x in ev_n7 for y in f]
    r_lo, r_hi = min(ev_n7), max(max(central), rp0['sp_probe_max_ratio'])

    def wall(r):
        return (fixed0 + r * scal0) / 3600.0

    held_out = {'n5_projected_7b3_h': [rp0['entries']['n5_y2030_p1_e4']['projected_wall_h_low'],
                                       rp0['entries']['n5_y2030_p1_e4']['projected_wall_h_high']],
                'n5_measured_h': wall_h, 'n5_projection_at_measured_r_h': wall(r_sp_n5)}
    held_out['n5_inside_7b3_projection'] = held_out['n5_projected_7b3_h'][0] <= wall_h <= held_out[
        'n5_projected_7b3_h'][1]
    d0 = ex0['disk']['P8_eval_plus_ipopt_logs_gib']
    rss_peak = max(ex0['rss']['record_peak_tree_rss_gib'], rss)
    pf_rel = a.n7_preflight
    pf = rj(pf_rel) if pf_rel else None
    rep = {'label': 'PROJECTED (measured SP x0 and n5 phases; EV same-launch ratios; SP probe), not measured',
           'measured': {'x0': {'child_wall_h': ex0['walls']['child_wall_h'], 'fixed_s': fixed0, 'scalable_s': scal0,
                               'mean_cycle_2_K_s': w0['mean_2_to_K'], 'peak_tree_rss_gib':
                                   ex0['rss']['record_peak_tree_rss_gib'], 'disk_gib': d0},
                        'n5': {'child_wall_h': wall_h, 'fixed_s': fixed5, 'scalable_s': scal5,
                               'mean_cycle_2_K_s': w5['mean_2_to_K'], 'peak_tree_rss_gib': rss, 'disk_gib': disk}},
           'r_SP_n5_over_x0_mean_cycle': r_sp_n5, 'r_SP_n5_over_x0_scalable': scal5 / scal0,
           'ev_same_launch_n5_ratios': ev_n5, 'sp_over_ev_factor_n5': f, 'ev_same_launch_n7_ratios': ev_n7,
           'n7_central_r': [min(central), max(central)], 'n7_bracket_r': [r_lo, r_hi],
           'sp_probe_max_ratio': rp0['sp_probe_max_ratio'],
           'n7_projected_wall_h': {'bracket': [wall(r_lo), wall(r_hi)], 'central': [wall(min(central)),
                                                                                  wall(max(central))]},
           'n7_projected_disk_gib': [d0 * r_lo, disk * r_hi / r_sp_n5],
           'n7_projected_peak_tree_rss_gib': rss_peak * rp0['sp_probe_max_rss_ratio'],
           'held_out_check_of_7b3_method_on_n5': held_out,
           'wall_ceiling_x0_n5_h': 30.0,
           'disk': {'launcher_min_free_gib_at_launch': 21.0,
                    'free_gib_n7_preflight': (pf or {}).get('checks', {}).get('disk_free_gib'),
                    'n7_preflight_status': (pf or {}).get('status'), 'n7_preflight_refusals': (pf or {}).get('refusals'),
                    'n7_preflight_zero_solves': (pf or {}).get('zero_solves')}}
    fr = rep['disk']['free_gib_n7_preflight']
    if fr is not None:
        rep['disk']['margin_over_refusal_gib'] = fr - 21.0
        rep['disk']['free_after_n7_gib_range'] = [fr - rep['n7_projected_disk_gib'][1],
                                                  fr - rep['n7_projected_disk_gib'][0]]
    return {'dF_SP': dsp, 'dF_EV_beside': dev, 'levels': {'SP_x0': sp0, 'SP_n5': sp5, 'EV_x0': ev0, 'EV_n5': ev5},
            'dF_SP_minus_dF_EV': dsp['F'] - dev['F'],
            'dF_SP_minus_dF_EV_note': 'difference of two within-model differences; its resolution is not determined '
                                      '(no SP replicate; e_EV does not transfer); sign not predicted (N5)',
            'resolution': res, 'class_at_R': cls, 'failures_n5': failures, 'predictions_scored': sc,
            'repricing_n7': rep, 'K': K}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for k, v in DEFAULTS.items():
        ap.add_argument('--' + k.replace('_', '-'), default=v)
    ap.add_argument('--n7-preflight')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        log(f'REFUSED: --out exists: {out}')
        return 2
    started = datetime.now(timezone.utc).isoformat()
    try:
        payload = compare(a)
    except Refused as error:
        log(f'REFUSED: {error}')
        return 2
    gf = GUARD.verify(0)
    ck('SolveProfileGuard(permitted=()) verify(0) == []', not gf, gf)
    ck('pickle load/loads 0', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=CODE_ROOT, capture_output=True, text=True).stdout.strip()
    payload.update({'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
                    'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
                    'git_head': head, 'interpreter': sys.executable, 'formulas': __doc__, 'inputs': READ,
                    'objective_convention': 'EUR of total discounted cost; gross = production gross_operational_cost, '
                                            'settlement-excluded in full on the coupled arm; F = I + gross(K) - TV(K)',
                    'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) before any repository '
                                   'import, verify(0)); pickle blocked (0); nothing written outside --out',
                    'guards': {'counts': dict(GUARD.counts), 'verify_0': gf, 'pickle': dict(PICKLE_COUNTS)},
                    'checks': CHECKS, 'all_checks_ok': all(c['ok'] for c in CHECKS)})
    os.makedirs(out)
    sha = D.write_once_json(os.path.join(out, 'sp_compare.json'), payload)
    d = payload['dF_SP']
    log(f"dF_SP {d['F']:.2f} (dI {d['I']:.2f} dgross {d['gross']:.2f} dTV {d['TV']:.2f}); dF_EV "
        f"{payload['dF_EV_beside']['F']:.2f}; class on computable terms {payload['class_at_R']['class_on_computable_terms']}")
    for pid, s in payload['predictions_scored'].items():
        log(f"{pid} {s['outcome']}: {s['statement']} -- measured {s['measured']}")
    log(f"checks {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} ok; sp_compare.json sha256 {sha}")
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
