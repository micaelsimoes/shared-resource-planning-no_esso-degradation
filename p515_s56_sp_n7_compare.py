"""P5.15 S56 run-3 evaluation -- the SP n7 COMPARISON: zero-solve scoring of the run-3 predictions M1-M7, the two
within-SP results dF_SP(n7_y2025_p0.25_e1 - x0) and dF_SP(n7_y2025_p0.25_e1 - n5_y2030_p1_e4) with their resolution and
decomposition (EV pairs beside), the three-run SP table (x0, n5_y2030_p1_e4, n7_y2025_p0.25_e1) and the SP vs EV dF
table. Read-only on every input; writes only --out (a NEW directory; refuses when it exists).

Why a separate script: the committed SP evaluator `p515_s56_sp_eval.py` (f0a01f40) evaluates ONE run and scores the
P1-P8 schema; the run-3 predictions use the M1-M7 schema (`sp2x_v2_predictions_n7_v1.json`) and the results are
differences of runs. The run-2 comparison `p515_s56_sp_n5_compare.py` (97e2b3c7) is hard-wired to the n5 - x0 pair and
the n7 re-pricing; this script extends its formulas to any pair of the three runs. Its helpers `run_levels`, `delta`
and `slope` are carried over with the same formulas (not imported: importing that module would install a second
SolveProfileGuard and a second pickle block at import time). The evaluator ran unchanged on n7
(`sp2x_v1/eval_n7_y2025_p0.25_e1/`).

INPUTS (relative to the repository root; each listed with bytes and sha256 in the output):
  SP evaluator outputs   sp2x_v1/eval_x0/sp_eval.json, sp2x_v1/eval_n5_y2030_p1_e4/sp_eval.json,
                         sp2x_v1/eval_n7_y2025_p0.25_e1/sp_eval.json
  SP eval dirs           <sp2x_v1>/<instance.eval_dir_rel>/ s56_cost_breakdown.json, component_levels_terminal.json,
                         network_failures_s39_D.jsonl, network_ipopt_solve_records.jsonl, esso_recovery_events_s39_D.jsonl
  EV settled (beside)    x0: pilot_ev_v1 launch_001 x0_i1 (F_set 812,007,610.45); n5: phase2x_ev_v2 launch_006
                         n5_y2030_p1_e4 settled (dF_EV -182,404.11); n7: pilot_ev_v1 launch_001 unit_i1 (the settled
                         record of the reference unit, dF_EV -21,851.61; P5_15_S56_PHASE2X_REPORT.md section 3)
  predictions            sp2x_v1/sp2x_v2_predictions_n7_v1.json (Planner, recorded before the n7 launch)
  run-2 comparison       sp2x_v1/compare_n5_vs_x0/sp_compare.json (dF_SP(n5 - x0) cross-check only)

FORMULAS (objective convention: EUR of total discounted cost; gross = production gross_operational_cost, settlement-
excluded in full on the coupled arm; F = I + gross(K) - TV(K); K = 300; every pair is B - A):
  levels          = s56_cost_breakdown {investment_cost_eur, gross_operational_cost_eur, terminal_value_credit_eur,
                    total_planning_cost_eur}; components = component_levels_terminal.totals_weighted {generation_cost,
                    flexibility_cost_internal, detector_penalty_total}; per (year, network) sum over blocks of weighted
                    (generation + flexibility_internal + detector); flexibility per DSO = flexibility_cost_eur.per_dso
                    .flex_p_down; settlement = recourse_components.interface_settlement_deviation_tso and
                    interface_settlement_total (not part of gross)
  dF              = F_B(K) - F_A(K); dI, dgross, dTV likewise; dF == dI + dgross - dTV checked to
                    D.identity_tolerance of the six summands; dgross by component, by (year, network), by year
  resolution      = per run: terminal step |F(K) - F(K-1)| and its ratio to the threshold, bar_K (max step over the last
                    W = 10), S (max - min F over the last W), exit view F(k*) and its bar (all from the evaluator
                    outputs); per pair: sums of terminal steps, bars and S, |dF| / each sum; per-cycle dF(k) = F_B(k) -
                    F_A(k) over k in [k_lo, K], k_lo = max(k*_A, k*_B): min, argmin, max, argmax, range, last-W values
                    and range, the count of cycles in [k_lo, K] with |dF(k)| >= R and with |dF(k)| < R; dF at the exit
                    views (F_B(k*_B) - F_A(k*_A)); dF(k) at k = 100, 150, 200; tail drift F(K) - F(200) and least-
                    squares slopes of F (EUR / cycle) over [200, K], [251, K], [k*, K], [K-11, K] for each run
  class at R      = plan section 3 settled rule restricted to the terms computable on the SP path (as ruled for n5):
                    |dF| >= R and S_A + S_B <= R/4 (R = P.R_EUR, R/4 = P.V_PAIR_FRACTION x R) -> 'improver' (dF < 0) or
                    'worse' (dF > 0), else 'unresolved'; PR, G, A and gates NOT computable (no
                    s56_pricing_terminal.json on the SP path). Beside it, Expert ruling 3 (2026-11-29, reporting rule):
                    | |dF| - R | <= 3,000 EUR -> 'unresolved in the text' (the frozen classifiers are unchanged)
  convergence     = per run: lapses = cycles k > first converged cycle with cycle_convergence False (trajectory), streak
                    resets (evaluator), tail-active cycles; network failures by (agent, node, year, day, class) with
                    cycles; IPOPT exits over network_ipopt_solve_records by (attempt, exit), and every non-'Optimal' exit
                    located by (agent, year, day, attempt, exit, compl_inf_tol_in_force) with its rounds; ESSO recovery
                    events (line count of esso_recovery_events_s39_D.jsonl)
  three-run table = per run: F, I, gross, TV, net, k*, terminal step and ratio, bar_K, S, lapses, recovered / unrecovered
                    network failures, ESSO events, child wall (h), mean cycle wall 2..K, peak tree RSS (GiB), P8 disk
                    (eval dir + IPOPT logs, GiB), IPOPT iterations summed over cycles 1..K (ipopt_by_cycle)
  SP vs EV table  = for each pair (n5 - x0, n7 - x0, n7 - n5): dF_SP, dF_EV (settled, 2x; beside), dF_SP - dF_EV; SP and EV
                    levels are never differenced; e_EV (17,494.05, AA on) is not transferred to SP (AA off)
PREDICTIONS M1-M7 (each scored HELD / FAILED with its numbers; a failed margin or sign prediction is flagged):
  M1 gross == generation + flexibility_internal + detector (D.identity_tolerance) and |total - (I + gross - TV)| == 0
  M2 I == 317,957.0085035586 (float equality) AND TV(K) > 0 (each part scored)
  M3 dF_SP(n7 - n5) > R (sign / margin on a reported ranking)
  M4 dF_SP(n7 - x0): sign not predicted -> 'REPORTED' with its resolution
  M5 k* <= K (certification-status; fallback = uncertified reporting form)
  M6 child wall 19.2-20.7 h; peak tree RSS <= 16.5 GiB; P8 disk 3.1-3.6 GiB
  M7 0 unrecovered network failures; recovered failures and ESSO events reported
Guards: SolveProfileGuard(permitted=()) installed before any repository import, verify(0); pickle load/loads blocked.
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 SP n7 comparison (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('SP n7 comparison: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('SP n7 comparison: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_sp_n7_compare_v1'
REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
SP = os.path.join(REL, 'sp2x_v1')
RUNS = ('x0', 'n5', 'n7')
LABELS = {'x0': 'x0', 'n5': 'n5_y2030_p1_e4', 'n7': 'n7_y2025_p0.25_e1'}
PAIRS = (('x0', 'n5'), ('x0', 'n7'), ('n5', 'n7'))       # (A, B): dF = F_B - F_A
DEFAULTS = {
    'sp_x0_eval': os.path.join(SP, 'eval_x0', 'sp_eval.json'),
    'sp_n5_eval': os.path.join(SP, 'eval_n5_y2030_p1_e4', 'sp_eval.json'),
    'sp_n7_eval': os.path.join(SP, 'eval_n7_y2025_p0.25_e1', 'sp_eval.json'),
    'ev_x0_dir': os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1'),
    'ev_n5_dir': os.path.join(REL, 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                              '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'),
    'ev_n7_dir': os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', 'fe40736832cfbdba_unit_i1'),
    'predictions': os.path.join(SP, 'sp2x_v2_predictions_n7_v1.json'),
    'n5_compare': os.path.join(SP, 'compare_n5_vs_x0', 'sp_compare.json'),
}
DF_EV_REPORTED = {('x0', 'n5'): -182404.11, ('x0', 'n7'): -21851.61}   # P5_15_S56_PHASE2X_REPORT.md, to the cent
I_N7 = 317957.0085035586                                             # M2 (EV records)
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
    """Least-squares slope (EUR / cycle) of [(k, F)] (as p515_s56_sp_n5_compare.slope)."""
    n = len(points)
    mk = sum(k for k, _ in points) / n
    mf = sum(f for _, f in points) / n
    return sum((k - mk) * (f - mf) for k, f in points) / sum((k - mk) ** 2 for k, _ in points)


def run_levels(eval_dir_rel):
    """Terminal levels of one run (same formulas as p515_s56_sp_n5_compare.run_levels)."""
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
            'per_cohort_throughput': bd.get('per_cohort_throughput'),
            'by_year_network': by}


def delta(a, b):
    """b - a for the run_levels dicts (same formulas as p515_s56_sp_n5_compare.delta)."""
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


def f_by_cycle(ex):
    return {t['cycle']: t['F_eur'] for t in ex['trajectory']}


def slopes_of(ex, K):
    F = f_by_cycle(ex)
    ks = ex['certification']['k_star']
    win = {'200_K': (200, K), '251_K': (251, K), 'kstar_K': (ks, K), 'last12': (K - 11, K)}
    return {n: {'window': [lo, hi], 'slope_eur_per_cycle': slope([(k, F[k]) for k in range(lo, hi + 1)])}
            for n, (lo, hi) in win.items()}


def resolution(exA, exB, dF, K, R):
    FA, FB = f_by_cycle(exA), f_by_cycle(exB)
    kA, kB = exA['certification']['k_star'], exB['certification']['k_star']
    k_lo = max(kA, kB)
    dk = {k: FB[k] - FA[k] for k in range(k_lo, K + 1)}
    lastW = {k: dk[k] for k in range(K - 9, K + 1)}
    res = {
        'terminal_step_eur': {'A': exA['terminal_step']['step_eur'], 'B': exB['terminal_step']['step_eur']},
        'terminal_step_over_threshold': {'A': exA['terminal_step']['ratio'], 'B': exB['terminal_step']['ratio']},
        'bar_K_eur': {'A': exA['settled_view']['bar_K_eur'], 'B': exB['settled_view']['bar_K_eur']},
        'S_eur': {'A': exA['settled_view']['S_eur'], 'B': exB['settled_view']['S_eur']},
        'k_star': {'A': kA, 'B': kB},
        'exit_view_F': {'A': exA['exit_view_at_k_star']['F'], 'B': exB['exit_view_at_k_star']['F']},
        'exit_view_bar': {'A': exA['exit_view_at_k_star']['bar'], 'B': exB['exit_view_at_k_star']['bar']},
        'tail_drift_F_K_minus_F_200': {'A': FA[K] - FA[200], 'B': FB[K] - FB[200]},
        'per_cycle_dF': {'window': [k_lo, K], 'min': min(dk.values()), 'argmin': min(dk, key=dk.get),
                         'max': max(dk.values()), 'argmax': max(dk, key=dk.get),
                         'range': max(dk.values()) - min(dk.values()),
                         'n_cycles': len(dk), 'n_abs_ge_R': sum(1 for v in dk.values() if abs(v) >= R),
                         'n_abs_lt_R': sum(1 for v in dk.values() if abs(v) < R),
                         'cycles_abs_lt_R': [k for k, v in dk.items() if abs(v) < R],
                         'last_W': lastW, 'last_W_range': max(lastW.values()) - min(lastW.values())},
        'dF_at': {str(k): FB[k] - FA[k] for k in (100, 150, 200)},
        'dF_exit_views': exB['exit_view_at_k_star']['F'] - exA['exit_view_at_k_star']['F'],
        'e_EV_not_transferred': {'e_EV': E_EV, 'note': 'measured on EV pair offsets with AA on; SP runs AA off under '
                                 'the coupling; no SP replicate exists -- not applied'}}
    res['sum_terminal_steps'] = sum(res['terminal_step_eur'].values())
    res['sum_bars'] = sum(res['bar_K_eur'].values())
    res['sum_S'] = sum(res['S_eur'].values())
    res['sum_exit_view_bars'] = sum(res['exit_view_bar'].values())
    res['abs_dF_over_sum_terminal_steps'] = abs(dF) / res['sum_terminal_steps']
    res['abs_dF_over_sum_bars'] = abs(dF) / res['sum_bars']
    res['abs_dF_over_sum_S'] = abs(dF) / res['sum_S']
    res['abs_dF_over_per_cycle_range'] = abs(dF) / res['per_cycle_dF']['range']
    return res


def class_at_R(dF, sum_S, R):
    cls = {'R': R, 'dF': dF, 'abs_dF_ge_R': abs(dF) >= R, 'S_pair': sum_S, 'S_pair_le_R_over_4':
           sum_S <= P.V_PAIR_FRACTION * R, 'R_over_4': P.V_PAIR_FRACTION * R,
           'margin_R_over_4_minus_S_pair': P.V_PAIR_FRACTION * R - sum_S, 'abs_dF_minus_R': abs(dF) - R,
           'not_computable': ['PR', 'G', 'A', 'gates (settled view refuses SP dirs: no s56_pricing_terminal.json)']}
    cls['class_on_computable_terms'] = ('improver' if cls['abs_dF_ge_R'] and cls['S_pair_le_R_over_4'] and dF < 0
                                        else 'worse' if cls['abs_dF_ge_R'] and cls['S_pair_le_R_over_4']
                                        else 'unresolved')
    within = abs(abs(dF) - R) <= EXPERT_BAND_EUR
    cls['expert_ruling_3_band'] = {'band_eur': EXPERT_BAND_EUR, 'within_band_of_R': within,
                                   'reading': 'unresolved in the text (reporting rule; frozen classifiers unchanged)'
                                   if within else 'outside the band'}
    return cls


def convergence(ex, eval_dir_rel):
    traj = ex['trajectory']
    first = ex['certification']['first_converged_cycle']
    lapses = [t['cycle'] for t in traj if first is not None and t['cycle'] > first and not t['cycle_convergence']]
    nf = D._jsonl(rd(os.path.join(eval_dir_rel, 'network_failures_s39_D.jsonl')))
    fsum = {}
    for x in nf:
        key = f"{x.get('agent')}|{x.get('node_id')}|{x.get('year')}|{x.get('day')}|{x.get('class')}"
        fsum.setdefault(key, []).append(x.get('cycle'))
    exits, located = {}, {}
    for x in D._jsonl(rd(os.path.join(eval_dir_rel, 'network_ipopt_solve_records.jsonl'))):
        k = f"{x.get('attempt')}|{x.get('exit')}"
        exits[k] = exits.get(k, 0) + 1
        if x.get('exit') != 'Optimal Solution Found.':
            lk = (f"{x.get('agent')}|{x.get('year')}|{x.get('day')}|{x.get('attempt')}|{x.get('exit')}|"
                  f"{x.get('compl_inf_tol_in_force')}")
            located.setdefault(lk, []).append(x.get('round'))
    esso_path = rd(os.path.join(eval_dir_rel, 'esso_recovery_events_s39_D.jsonl'))
    with open(esso_path, encoding='utf-8') as h:
        esso_lines = sum(1 for line in h if line.strip())
    tail_rounds = [r for v in located.values() for r in v if r >= (ex['tail_depth'].get('first_active_cycle') or 10 ** 9)]
    return {'first_converged_cycle': first, 'lapses_cycle_convergence_false_after_first': lapses,
            'streak_resets_after_convergence': ex['certification']['streak_resets_after_convergence'],
            'tail_first_active_cycle': ex['tail_depth'].get('first_active_cycle'),
            'tail_n_active_cycles': ex['tail_depth'].get('n_active_cycles'),
            'tail_active_contiguous_to_K': ex['tail_depth'].get('active_contiguous_to_K'),
            'network_failures': {'n_events': len(nf), 'classes': ex['failures']['network_failure_classes'],
                                 'by_agent_node_year_day_class': {k: {'n': len(v), 'cycles': v}
                                                                  for k, v in sorted(fsum.items())},
                                 'primary_terminations': sorted({str(x.get('primary_termination')) for x in nf})},
            'ipopt_exits_by_attempt': dict(sorted(exits.items())),
            'ipopt_non_optimal_located': {k: {'n': len(v), 'rounds': sorted(v)} for k, v in sorted(located.items())},
            'ipopt_non_optimal_in_tail_active_rounds': len(tail_rounds),
            'esso_recovery_events': esso_lines, 'esso_recovery_events_evaluator': ex['failures']['n_esso_recovery_events'],
            'local_solve_failures': ex['failures']['local_solve_failures'],
            'solve_profile': {k: ex['failures']['solve_profile'].get(k) for k in
                              ('base_solves', 'expected_solves', 'retry_solves_credited', 'identity_holds')},
            'solve_profile_observed': ex['failures']['solve_profile'].get('observed')}


def compare(a):
    ex = {'x0': rj(a.sp_x0_eval), 'n5': rj(a.sp_n5_eval), 'n7': rj(a.sp_n7_eval)}
    pred = rj(a.predictions)
    n5c = rj(a.n5_compare)
    for r in RUNS:
        ck(f'SP {r} evaluator output: all_checks_ok', ex[r]['all_checks_ok'] is True,
           [c for c in ex[r]['checks'] if not c['ok']])
    K = ex['n7']['instance']['cap']
    ck('all three runs at the same cap K and frozen spec',
       all(ex[r]['instance']['cap'] == K and ex[r]['instance']['frozen_spec'] == ex['n7']['instance']['frozen_spec']
           for r in RUNS), {r: ex[r]['instance']['cap'] for r in RUNS})
    ck('n7 instance is n7_y2025_p0.25_e1 (staged plan node 7, 2025, 0.25 MVA / 1 MWh, nothing else)',
       ex['n7']['instance']['lattice_label'] == 'n7_y2025_p0.25_e1' and
       all(ex['n7']['instance']['staged_plan'][n][y] == ([0.25, 1.0] if (n, y) == ('7', '2025') else [0.0, 0.0])
           for n in ex['n7']['instance']['staged_plan'] for y in ex['n7']['instance']['staged_plan'][n]),
       ex['n7']['instance']['staged_plan'])
    sp = {r: run_levels(os.path.join(SP, ex[r]['instance']['eval_dir_rel'])) for r in RUNS}
    ev = {'x0': run_levels(a.ev_x0_dir), 'n5': run_levels(a.ev_n5_dir), 'n7': run_levels(a.ev_n7_dir)}
    for r in RUNS:
        ck(f'SP {r}: breakdown F == evaluator F_K', sp[r]['F'] == ex[r]['F_identity']['F_K'],
           [sp[r]['F'], ex[r]['F_identity']['F_K']])
    R = P.R_EUR
    pairs = {}
    for A, B in PAIRS:
        name = f'{B}_minus_{A}'
        dsp, dev = delta(sp[A], sp[B]), delta(ev[A], ev[B])
        for tag, d in (('SP', dsp), ('EV', dev)):
            ck(f'{tag} {name}: dF == dI + dgross - dTV (identity tolerance)', d['recombination_abs_diff'] <=
               d['recombination_tolerance'], [d['recombination_abs_diff'], d['recombination_tolerance']])
        if (A, B) in DF_EV_REPORTED:
            ck(f'EV {name} reproduces the reported {DF_EV_REPORTED[(A, B)]:,.2f}',
               round(dev['F'], 2) == DF_EV_REPORTED[(A, B)], dev['F'])
        res = resolution(ex[A], ex[B], dsp['F'], K, R)
        pairs[name] = {'A': LABELS[A], 'B': LABELS[B], 'dF_SP': dsp, 'dF_EV_beside': dev,
                       'dF_SP_minus_dF_EV': dsp['F'] - dev['F'],
                       'dF_SP_minus_dF_EV_note': 'difference of two within-model differences; resolution not '
                                                 'determined (no SP replicate; e_EV does not transfer)',
                       'resolution': res, 'class_at_R': class_at_R(dsp['F'], res['sum_S'], R)}
    ck('SP n5 - x0 reproduces the run-2 comparison dF_SP exactly',
       pairs['n5_minus_x0']['dF_SP']['F'] == n5c['dF_SP']['F'], [pairs['n5_minus_x0']['dF_SP']['F'], n5c['dF_SP']['F']])
    ck('SP pair closure: (n7 - x0) - (n5 - x0) == (n7 - n5) to identity tolerance',
       abs(pairs['n7_minus_x0']['dF_SP']['F'] - pairs['n5_minus_x0']['dF_SP']['F'] - pairs['n7_minus_n5']['dF_SP']['F'])
       <= D.identity_tolerance([sp[r]['F'] for r in RUNS]), None)

    conv = {r: convergence(ex[r], os.path.join(SP, ex[r]['instance']['eval_dir_rel'])) for r in RUNS}

    # ---- three-run table
    table = {}
    for r in RUNS:
        e, lv, cv = ex[r], sp[r], conv[r]
        ipopt_sum = sum(v['sum'] for k, v in e['ipopt_by_cycle'].items() if 1 <= int(k) <= K)
        table[LABELS[r]] = {
            'F': lv['F'], 'I': lv['I'], 'gross': lv['gross'], 'TV': lv['TV'], 'net': lv['gross'] - lv['TV'],
            'k_star': e['certification']['k_star'], 'production_certified':
                e['certification']['production_recorded_certification'].get('certified'),
            'would_certify_each_of_last_W': e['certification']['would_certify_each_of_last_window'],
            'terminal_step_eur': e['terminal_step']['step_eur'], 'terminal_step_over_threshold': e['terminal_step']['ratio'],
            'bar_K_eur': e['settled_view']['bar_K_eur'], 'S_eur': e['settled_view']['S_eur'],
            'exit_view_F': e['exit_view_at_k_star']['F'], 'exit_view_bar': e['exit_view_at_k_star']['bar'],
            'lapses': cv['lapses_cycle_convergence_false_after_first'],
            'streak_resets': cv['streak_resets_after_convergence'],
            'network_failures_recovered': e['failures']['network_failure_classes']['recovered'],
            'network_failures_unrecovered': e['failures']['network_failure_classes']['unrecovered'],
            'esso_recovery_events': e['failures']['n_esso_recovery_events'],
            'child_wall_h': e['walls']['child_wall_h'], 'mean_cycle_wall_2_K_s': e['walls']['mean_2_to_K'],
            'peak_tree_rss_gib': e['rss']['record_peak_tree_rss_gib'],
            'disk_P8_gib': e['disk']['P8_eval_plus_ipopt_logs_gib'], 'ipopt_iterations_cycles_1_K': ipopt_sum,
            'eval_key': e['instance']['eval_key'], 'candidate_key': e['instance']['candidate_key']}

    sp_vs_ev = {n: {'pair': f"{p['B']} - {p['A']}", 'dF_SP': p['dF_SP']['F'], 'dF_EV': p['dF_EV_beside']['F'],
                    'dF_SP_minus_dF_EV': p['dF_SP_minus_dF_EV']} for n, p in pairs.items()}

    # ---- predictions M1-M7
    PM = pred['predictions']
    e7, s7 = ex['n7'], sp['n7']
    sc = {}

    def put(pid, outcome, measured, statement, flag=None):
        sc[pid] = {'role': PM[pid]['role'], 'text': PM[pid]['text'], 'statement': statement, 'measured': measured,
                   'outcome': outcome, 'margin_or_sign_failure_flag': flag}

    m1 = abs(s7['gross_minus_components_sum']) <= s7['components_identity_tolerance'] and \
        e7['F_identity']['identity_abs_diff_eur'] == 0.0
    put('M1_identity', 'HELD' if m1 else 'FAILED',
        {'n7_gross_minus_components': s7['gross_minus_components_sum'], 'tolerance': s7['components_identity_tolerance'],
         'F_identity_abs_diff': e7['F_identity']['identity_abs_diff_eur']},
        'gross == generation + flexibility_internal + detector (to D.identity_tolerance); |total - (I + gross - TV)| == 0')
    m2_parts = {'I_equals_317957.0085035586': s7['I'] == I_N7, 'TV_K_gt_0': s7['TV'] > 0}
    put('M2_investment', 'HELD' if all(m2_parts.values()) else 'FAILED',
        {'I': s7['I'], 'TV': s7['TV'], 'parts': m2_parts, 'EV_n7_TV_beside': ev['n7']['TV'],
         'n7_per_cohort_throughput': (s7['per_cohort_throughput'] or {}).get('7')},
        'I == 317957.0085035586 (float equality) AND TV(K) > 0')
    d75 = pairs['n7_minus_n5']['dF_SP']['F']
    m3 = d75 > R
    put('M3_ranking', 'HELD' if m3 else 'FAILED', {'dF_SP_n7_minus_n5': d75, 'margin_over_R': d75 - R,
                                                   'dF_EV_n7_minus_n5': pairs['n7_minus_n5']['dF_EV_beside']['F']},
        'dF_SP(n7 - n5) > R = 10,000 EUR', None if m3 else 'sign/margin prediction FAILED')
    d70 = pairs['n7_minus_x0']['dF_SP']['F']
    put('M4_vs_x0', 'REPORTED', {'dF_SP_n7_minus_x0': d70, 'sign': 'negative' if d70 < 0 else 'positive',
                                 'abs_dF_minus_R': abs(d70) - R,
                                 'class_at_R': pairs['n7_minus_x0']['class_at_R']},
        'sign not predicted; recorded with its resolution')
    k7 = e7['certification']['k_star']
    put('M5_certification', 'HELD' if (k7 is not None and k7 <= K) else 'FAILED',
        {'k_star': k7, 'production_certified': e7['certification']['production_recorded_certification'].get('certified'),
         'would_certify_each_of_last_W': e7['certification']['would_certify_each_of_last_window'],
         'streak_resets_after_convergence': e7['certification']['streak_resets_after_convergence']},
        'k* <= 300 (certifies by 300); fallback = uncertified reporting form (Addendum 62)')
    wall_h, rss, disk = e7['walls']['child_wall_h'], e7['rss']['record_peak_tree_rss_gib'], e7['disk'][
        'P8_eval_plus_ipopt_logs_gib']
    m6p = {'wall_19.2_20.7_h': 19.2 <= wall_h <= 20.7, 'rss_le_16.5_gib': rss <= 16.5,
           'disk_3.1_3.6_gib': 3.1 <= disk <= 3.6}
    put('M6_resources', 'HELD' if all(m6p.values()) else 'FAILED',
        {'child_wall_h': wall_h, 'peak_tree_rss_gib': rss, 'disk_gib': disk, 'parts': m6p},
        'child wall 19.2-20.7 h; peak tree RSS <= 16.5 GiB; disk 3.1-3.6 GiB')
    fl7 = e7['failures']
    put('M7_failures', 'HELD' if fl7['unrecovered'] == 0 else 'FAILED',
        {'unrecovered': fl7['unrecovered'], 'network_failure_classes': fl7['network_failure_classes'],
         'esso_recovery_events': fl7['n_esso_recovery_events'], 'local_solve_failures': fl7['local_solve_failures'],
         'by_agent_node_year_day_class': conv['n7']['network_failures']['by_agent_node_year_day_class']},
        '0 unrecovered failures; recovered failures and ESSO events reported')

    slopes = {LABELS[r]: slopes_of(ex[r], K) for r in RUNS}
    last_steps = {LABELS[r]: ex[r]['settled_view']['bar_K_steps'] for r in RUNS}
    return {'K': K, 'R': R, 'levels': {'SP': {LABELS[r]: sp[r] for r in RUNS}, 'EV': {LABELS[r]: ev[r] for r in RUNS}},
            'pairs': pairs, 'three_run_table': table, 'sp_vs_ev_dF_table': sp_vs_ev,
            'least_squares_slopes': slopes, 'last_W_steps': last_steps,
            'convergence': {LABELS[r]: conv[r] for r in RUNS}, 'predictions_scored': sc}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for k, v in DEFAULTS.items():
        ap.add_argument('--' + k.replace('_', '-'), default=v)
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
    for n, p in payload['pairs'].items():
        log(f"{n}: dF_SP {p['dF_SP']['F']:.2f} (dI {p['dF_SP']['I']:.2f} dgross {p['dF_SP']['gross']:.2f} dTV "
            f"{p['dF_SP']['TV']:.2f}); dF_EV {p['dF_EV_beside']['F']:.2f}; class on computable terms "
            f"{p['class_at_R']['class_on_computable_terms']}; Expert band {p['class_at_R']['expert_ruling_3_band']['reading']}")
    for pid, s in payload['predictions_scored'].items():
        log(f"{pid} {s['outcome']}: {s['statement']} -- measured {str(s['measured'])[:300]}")
    log(f"checks {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} ok; sp_compare.json sha256 {sha}")
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
