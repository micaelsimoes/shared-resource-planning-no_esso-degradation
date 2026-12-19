"""P5.15 S56 order 7b-3 -- the SP EVALUATOR: zero-solve evaluation of one SP fixed-plan launch (p515_s56_sp_launch.py,
2x flexibility price, certification stop disabled, cap K), from its preserved artefacts. Read-only on every input root;
writes only --out (a NEW directory; refuses when it exists).

INPUTS (each file is read from --main-dir when present there, else from the same relative path under --fallback-dir --
the pinned clone, where files > 50 MB stay; every file read is listed with its root, bytes and sha256):
  <main>/<cid>_launcher.json                 the launcher record (record_ok = the launcher's own `record_ok`)
  <main>/<cid>_live_per_cycle.jsonl          the live per-cycle record (tree RSS, IPOPT sums, would_certify flags)
  <main>/<cid>_samples.jsonl                 the 5 s tree samples
  <eval>/ per_cycle_record.jsonl, evaluation_record.json, convergence_depth_tail_state.json, s56_cost_breakdown.json,
          exit_code.txt, esso_recovery_events_*.jsonl     (read by D.read_eval_files)
  <eval>/ s56_cycle_capture.jsonl            (q_blocks per_year_day, tail_compl_inf_tol, rho; streamed line by line)
  <eval>/ network_ipopt_solve_records.jsonl  (IPOPT iterations / exits / compl_inf_tol_in_force per network solve)
  <eval> = <main>/relpath(record.campaign.eval_dir, dirname(record.campaign.root)).

REUSED BY IMPORT (the EV evaluator's functions; never reimplemented):
  p515_s56_search_driver (D): read_eval_files, f_series (F(k) = I + recourse(k), recourse == gross - TV checked per
  cycle), would_be_certification_cycle, bar_at, triangle_bound, guards_exact, solve_profile_reconciliation,
  map_record (the EXIT view, called with read_cycle = k*), identity_tolerance, write_once_json (the shared gate writer).
  p515_s56_sp_launch (L): record_ok (the launcher's definition of an ok launch).
  ADAPTED (stated): the EV SETTLED view (D.map_record at depth 'settled') cannot read an SP eval dir -- it requires
  s56_pricing_terminal.json, which the SP harness path does not write (map_record returns harness_error "missing
  ['pricing']"). Its S is an inline expression of map_record (no function to call), so it is evaluated here on the
  series D.f_series returns, with map_record's own formula:  S(K) = max - min of F(k) over k in [max(1, K-W+1), K],
  W = D.MAPPING_PARAMETERS['W'] = 10. The test suite checks this expression equals map_record's V['S'] bitwise on an
  EV settled record. The settled checks are restated with map_record's definitions; the SP stop-disabled flag is
  `s56_certification_stop_disabled` (EV: `s56_settled_stop_disabled`).

FORMULAS (K = evaluation_record.cap, W = 10, required = certification.required_consecutive_cycles):
  k*                  = D.would_be_certification_cycle(rows, required): the first cycle with
                        consecutive_converged_cycles >= required (production's certification rule, as recorded)
  would_certify_291_300 (generally: the last W cycles) = for every k in [K-W+1, K]: consecutive_converged_cycles(k)
                        >= required AND cycle_convergence(k) is True; the live record's would_certify flags beside
  exit view at k*     = D.map_record(files, 'exit', read_cycle=k*): F(k*), bar_F(k*) = max |F(k) - F(k-1)| over the W
                        cycles ending at k*, triangle bound
  tail depth          = convergence_depth_tail_state.json per_cycle[k].active (tail engaged at cycle k), its first
                        active cycle, the count, whether each of the last W cycles is active; per cycle the max and min
                        of compl_inf_tol_in_force over that round's network solve records; the first cycle from which
                        every record ran at compl_inf_tol_tail; IPOPT floor_status counts over the last W cycles
  S                   = as above; bar_K = D.bar_at(F, K, W); triangle_K = D.triangle_bound(rows, K, W)
  settled checks      = reached_K (cycles_run == K == len(rows)), last_W_at_tail_depth, would_have_certified_each_of_
                        last_W (cycle_convergence), guards_exact_and_no_local_failure (all D.guards_exact),
                        stop_disabled_declared (s56_certification_stop_disabled is True), K_at_least_W
  terminal step       = row K objective_change_abs; threshold = row K objective_tolerance; ratio = step / threshold
                        (checked equal to the row's objective_change_ratio and to evaluation_record.rule_ten); |F(K) -
                        F(K-1)| from D.f_series beside
  Boyd at K           = row K boyd_{v,pf,ess}_{primal,dual}_ratio, boyd_all_pass, rho_{v,pf,ess}_after
  F                   = I + gross(K) - TV(K); I = evaluation_record.s56_investment.investment_cost_eur; gross(K) = row K
                        gross_operational_cost (= gross_operational_cost_settlement_excluded_in_full on the coupled
                        arm, checked); TV(K) = row K terminal_salvage_value. Identity: |total_planning_cost_eur (cost
                        breakdown) - (I + gross - TV)| == 0, F(K) of D.f_series == total; gross(K) == record
                        terminal_gross_operational_cost == launcher results.terminal_gross_operational_cost
  gross per cycle     = row k gross_operational_cost; beside it Q_capture(k) = sum over the 12 (year|day) blocks of
                        s56_cycle_capture q_blocks.per_year_day[*].settlement_excluded_in_full, checked |gross -
                        Q_capture| <= D.identity_tolerance(those 12 summands)
  RSS                 = child RSS per cycle (row rss_bytes, production), tree RSS at the cycle INFO line (live), tree
                        RSS samples per phase (build: child create -> first IPOPT; init: -> init_round_drained; cycle k:
                        INFO(k-1) -> INFO(k); terminal: INFO(K) -> child end). Plateau, two stated measures:
                        peak_reached_cycle = the first cycle whose in-cycle sample max reaches >= (1 - 0.02) x the
                        run's in-cycle sample max; windowed table = per 25-cycle window max tree sample and median
                        child RSS; growth_after_50 = max in-cycle tree sample over cycles 51..K minus over 1..50
  walls               = row k cycle_wall_s (production): mean over 2..K, over the tail-active cycles, over 1..50 and
                        K-49..K, median 2..K; build / init / terminal from the launcher record walls; child wall =
                        results.wall_s_parent_view (P1's quantity); other_s = child wall - (build + init + sum_k wall_k
                        + terminal)
  IPOPT               = network_ipopt_solve_records.jsonl grouped by `round` (round 0 = initialisation, round k = cycle
                        k): n, sum / median / max iterations, non-'Optimal Solution Found.' exits, non-primary
                        attempts; the live record's per-cycle sum checked equal (ESSO solves are not in these records)
  disk                = under --disk-root (the checkout the run ran in): apparent bytes (sum of file sizes) and du -sk
                        of the IPOPT log dir (record.ipopt_log_dir), the precheck working dir, the campaign root, the
                        eval dir, and the launcher's main-dir run files; P8's quantity = eval dir + IPOPT log dir
                        (apparent bytes); df -k free now
PREDICTIONS (--predictions): each scored HELD / FAILED with its numbers (module function `score_predictions`); a failed
  margin or sign prediction is flagged (CLAUDE.md stop condition); certification-status carries its fallback.
RE-PRICING (--repricing, real spec only): projected SP walls of the spec's other entries, from this run's measured
  phases and EV evidence on plan / x0 wall ratios (mean cycle_wall_s over cycles 2..300, same launch, so same
  contention), plus the SP memory probe (staged 4-cohort plan) over the smoke x0 at cycles 1-2. PROJECTED, not measured:
    wall(r) = build + terminal + other + r x (init + sum_k wall_k),  r in [r_low, r_high],
    r_low = min of the plan's same-launch EV ratios, r_high = max(the plan's same-launch EV ratios, SP probe ratios);
    disk(r) = r x (x0 P8 disk) + ESSO-capture bound (probe bytes per cycle x (K + 1)).

Guards: SolveProfileGuard(permitted=()) installed before any repository import, verify(0); pickle load/loads blocked.
Exit: 0 every check holds; 3 a check failed; 2 refused (--out exists or an input is missing).
Objective convention: EUR of total discounted cost; gross settlement-excluded in full; F = I + gross(K) - TV(K).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 SP evaluator (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('SP evaluator: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('SP evaluator: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402
import p515_s56_sp_launch as L  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_sp_eval_v1'
GIB = float(2 ** 30)
W = D.MAPPING_PARAMETERS['W']
PEAK_FRACTION = 0.02
RSS_WINDOW = 25
OPTIMAL_EXIT = 'Optimal Solution Found.'
OBJECTIVE_CONVENTION = ('EUR of total discounted cost; gross = production gross_operational_cost, settlement-excluded '
                        'in full on the coupled arm; F = I + gross(K) - TV(K); net = gross - TV')
# EV evidence for the re-pricing: same-launch plan / x0 pairs (relative to the repository root; committed records)
REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
EV_SAME_LAUNCH = {
    '2x pilot launch_001 (concurrency 5)': {
        'x0': os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1'),
        'n7_y2025_p0.25_e1': os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals',
                                          'fe40736832cfbdba_unit_i1'),
        'staged_4cohort': os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals',
                                       'dddc5b8382a39c0a_staged_i1')},
    '3x ladder launch_001 (concurrency 5)': {
        'x0': os.path.join(REL, 'ladder_3x_v1', 'launches', 'launch_001', 'evals', 'd0d1e73d329ddbb7_x0__settled__ev_3x'),
        'n5_y2030_p1_e4': os.path.join(REL, 'ladder_3x_v1', 'launches', 'launch_001', 'evals',
                                       'ca7e4b1e5a7c30df_n5_y2030_p1_e4__settled__ev_3x'),
        'n7_y2025_p0.25_e1': os.path.join(REL, 'ladder_3x_v1', 'launches', 'launch_001', 'evals',
                                          '76531242d0d9a939_n7_y2025_p0_25_e1__settled__ev_3x')},
    '1.5x ladder launch_001 (concurrency 5)': {
        'x0': os.path.join(REL, 'ladder_1p5x_v1', 'launches', 'launch_001', 'evals',
                           'c2129c3a1c88c764_x0__settled__ev_1p5x'),
        'n5_y2030_p1_e4': os.path.join(REL, 'ladder_1p5x_v1', 'launches', 'launch_001', 'evals',
                                       '97c566bdd82ce67d_n5_y2030_p1_e4__settled__ev_1p5x'),
        'n7_y2025_p0.25_e1': os.path.join(REL, 'ladder_1p5x_v1', 'launches', 'launch_001', 'evals',
                                          'e4a039e020416892_n7_y2025_p0_25_e1__settled__ev_1p5x')},
    '1x phase launch_007 (concurrency 3)': {
        'x0': os.path.join(REL, 'phase1x_ev_v1', 'launches', 'launch_007', 'evals', 'cad9c4b0c8e61a8a_x0__settled__ev_1x'),
        'n7_y2025_p0.25_e1': os.path.join(REL, 'phase1x_ev_v1', 'launches', 'launch_007', 'evals',
                                          '353293e6343e38d7_n7_y2025_p0_25_e1__settled__ev_1x')},
}
# beside, NOT used in the bracket (different launches, so different contention)
EV_CROSS_LAUNCH_2X_N5 = {
    'n5 2x settled (phase2x_ev_v2 launch_006, the only evaluation of its launch)':
        os.path.join(REL, 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                     '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'),
    'n5 2x no-TV settled (phase2x_notv_v1 launch_001, concurrency 5)':
        os.path.join(REL, 'phase2x_notv_v1', 'launches', 'launch_001', 'evals',
                     'fc26835384f0c04b_n5_y2030_p1_e4__settled__ev_2x_notv'),
}
SP_PROBE_EVAL = os.path.join(REL, 'memory_probe_v1', 'srp1grid', 'campaign_s56memprobe_v1_srp1grid', 'evals',
                             '2bddebff662eb9ca_staged_sp')
SP_SMOKE_EVAL = os.path.join(REL, 'sp2x_smoke_v1', 'campaign_s56sp2xsmoke_v2_x0', 'evals', '9ef7f0648f5ba856_x0_sp2x')
# the Planner's post-smoke projection (TASKS.md 7b-2 sub-bullet, commit 7d76ef08), recorded BESIDE P1-P8
POST_SMOKE_PROJECTION = {
    'source': 'TASKS.md item 7b-2, Planner post-smoke projection (commit 7d76ef08), recorded before the real run',
    'wall_h': [18.5, 20.7], 'wall_h_upper_with_tail': 22.6, 'disk_gib': [3.1, 3.7],
    'P5_expected': 'fail low (gross(3) already 890.8 MEUR and falling)'}
CHECKS = []


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} {name}' + (f' -- {str(detail)[:400]}' if detail is not None and not ok else ''))
    return bool(ok)


class Refused(Exception):
    pass


# ======================================================================================================================
#  inputs
# ======================================================================================================================
class Inputs:
    """Resolves a path relative to the main dir, falling back to --fallback-dir; records every file read."""

    def __init__(self, main_dir, fallback_dir=None):
        self.main, self.fallback = os.path.abspath(main_dir), (os.path.abspath(fallback_dir) if fallback_dir else None)
        self.read = {}

    def path(self, rel, required=True):
        for tag, root in (('main', self.main), ('fallback', self.fallback)):
            if root and os.path.isfile(os.path.join(root, rel)):
                p = os.path.join(root, rel)
                if rel not in self.read:
                    self.read[rel] = {'root': tag, 'path': p, 'bytes': os.path.getsize(p), 'sha256': D.sha256_file(p)}
                return p
        if required:
            raise Refused(f'input missing under main and fallback: {rel}')
        return None


def _jsonl(path):
    with open(path) as handle:
        return [json.loads(t) for t in handle if t.strip()]


def stream_capture(path):
    """(header, {cycle: {'q_sum', 'q_summands', 'tail_compl_inf_tol', 'captured', 'rho_distinct'}}) from
    s56_cycle_capture.jsonl, one line at a time (the file is ~1.15 MB per cycle)."""
    header, out = None, {}
    with open(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get('header'):
                header = {k: v for k, v in obj.items() if k not in ('blocks',)}
                continue
            pyd = ((obj.get('q_blocks') or {}).get('per_year_day') or {})
            summands = [v['settlement_excluded_in_full'] for _k, v in sorted(pyd.items())]
            rho = obj.get('rho') or {}
            out[obj['cycle']] = {
                'captured': obj.get('captured'), 'q_summands': summands, 'q_sum': sum(summands) if summands else None,
                'q_salvage_block': (obj.get('q_blocks') or {}).get('salvage_block'),
                'tail_compl_inf_tol': obj.get('tail_compl_inf_tol'),
                'rho_pf_distinct': sorted({v.get('rho_pf') for v in rho.values()}, key=str),
                'rho_v_distinct': sorted({v.get('rho_v') for v in rho.values()}, key=str)}
    return header, out


# ======================================================================================================================
#  pure computations (each tested on synthetic inputs)
# ======================================================================================================================
def s_over_window(F, K, window=W):
    """map_record's S: max - min of F over [max(1, K-W+1), K] (None if any value is missing)."""
    win = list(range(max(1, K - window + 1), K + 1))
    vals = [F.get(k) for k in win]
    return ((max(vals) - min(vals)) if vals and all(v is not None for v in vals) else None), len(win)


def certification_view(rows, required, K, window=W):
    k_star = D.would_be_certification_cycle(rows, required)
    by = {r['cycle']: r for r in rows}
    last = list(range(K - window + 1, K + 1)) if K >= window else []
    per = {k: {'consecutive_converged_cycles': (by.get(k) or {}).get('consecutive_converged_cycles'),
               'cycle_convergence': (by.get(k) or {}).get('cycle_convergence')} for k in last}
    each = bool(last) and all(isinstance(v['consecutive_converged_cycles'], int)
                              and v['consecutive_converged_cycles'] >= required and v['cycle_convergence'] is True
                              for v in per.values())
    resets = [r['cycle'] for prev, r in zip(rows, rows[1:])
              if isinstance(prev.get('consecutive_converged_cycles'), int)
              and isinstance(r.get('consecutive_converged_cycles'), int)
              and prev['consecutive_converged_cycles'] >= 1 and r['consecutive_converged_cycles'] == 0]
    first_conv = next((r['cycle'] for r in rows if r.get('cycle_convergence') is True), None)
    return {'k_star': k_star, 'required': required, 'first_converged_cycle': first_conv,
            'streak_resets_after_convergence': resets,
            'last_window': [last[0], last[-1]] if last else None, 'last_window_rows': per,
            'would_certify_each_of_last_window': each,
            'consecutive_converged_cycles_K': (by.get(K) or {}).get('consecutive_converged_cycles')}


def tail_view(tail_state, solve_rounds, K, compl_tail, window=W):
    act = {p.get('cycle'): bool(p.get('active')) for p in (tail_state.get('per_cycle') or [])}
    active = sorted(k for k, v in act.items() if v)
    per_round = {}
    for rnd, recs in ((k, v) for k, v in solve_rounds.items() if k is not None):
        vals = [r.get('compl_inf_tol_in_force') for r in recs if isinstance(r.get('compl_inf_tol_in_force'),
                                                                            (int, float))]
        per_round[rnd] = {'max': max(vals) if vals else None, 'min': min(vals) if vals else None, 'n': len(recs),
                          'n_with_value': len(vals)}
    at_tail = sorted(k for k, v in per_round.items() if k >= 1 and v['n_with_value'] == v['n'] and v['n'] > 0
                     and v['max'] == compl_tail and v['min'] == compl_tail)
    first_all = None
    for k in range(1, K + 1):
        if all(j in at_tail for j in range(k, K + 1)):
            first_all = k
            break
    last = list(range(K - window + 1, K + 1)) if K >= window else []
    floor = {}
    for k in last:
        for r in solve_rounds.get(k, []):
            floor[str(r.get('floor_status'))] = floor.get(str(r.get('floor_status')), 0) + 1
    return {'compl_inf_tol_tail': compl_tail, 'first_active_cycle': active[0] if active else None,
            'n_active_cycles': len(active), 'active_contiguous_to_K': bool(active) and active == list(
                range(active[0], K + 1)),
            'last_W_at_tail_depth': bool(last) and all(act.get(k) is True for k in last),
            'first_cycle_from_which_every_record_ran_at_tail_tol': first_all,
            'compl_inf_tol_in_force_by_cycle': {k: per_round[k] for k in sorted(per_round)},
            'floor_status_counts_last_W': floor}


def ipopt_view(solve_rounds, live_by_cycle):
    out, mismatch = {}, []
    for rnd in sorted(k for k in solve_rounds if k is not None):
        recs = solve_rounds[rnd]
        it = [r.get('iterations') for r in recs if isinstance(r.get('iterations'), int)]
        d = {'n': len(recs), 'sum': sum(it), 'median': statistics.median(it) if it else None,
             'max': max(it) if it else None,
             'non_optimal': sum(1 for r in recs if r.get('exit') != OPTIMAL_EXIT),
             'non_primary_attempts': sum(1 for r in recs if r.get('attempt') != 'primary'),
             'iterations_missing': len(recs) - len(it)}
        out[rnd] = d
        lv = (live_by_cycle.get(rnd) or {}).get('ipopt') if rnd >= 1 else None
        if lv is not None and (lv.get('sum') != d['sum'] or lv.get('n') != d['n']):
            mismatch.append({'cycle': rnd, 'records': [d['n'], d['sum']], 'live': [lv.get('n'), lv.get('sum')]})
    return out, mismatch


def wall_view(rows, tail_active, walls, child_wall_s, K):
    w = {r['cycle']: r.get('cycle_wall_s') for r in rows}
    ok = all(D._fin(w.get(k)) for k in range(1, K + 1))

    def mean(ks):
        v = [w[k] for k in ks if D._fin(w.get(k))]
        return (sum(v) / len(v)) if v else None

    tail_ks = [k for k in range(1, K + 1) if tail_active.get(k)]
    total = sum(w[k] for k in range(1, K + 1)) if ok else None
    fixed = [walls.get('build_s'), walls.get('init_round_s'), walls.get('terminal_phase_s')]
    other = (child_wall_s - sum(fixed) - total) if ok and all(D._fin(x) for x in fixed + [child_wall_s]) else None
    return {'definition': 'production per_cycle_record cycle_wall_s', 'all_cycles_present': ok,
            'mean_2_to_K': mean(range(2, K + 1)), 'median_2_to_K': statistics.median(
                [w[k] for k in range(2, K + 1)]) if ok and K >= 2 else None,
            'mean_tail_active': mean(tail_ks), 'n_tail_active': len(tail_ks),
            'mean_pre_tail_2_to_first_active_minus_1': mean(range(2, tail_ks[0])) if tail_ks else None,
            'mean_first_50': mean(range(1, min(50, K) + 1)), 'mean_last_50': mean(range(max(1, K - 49), K + 1)),
            'cycle_1_s': w.get(1), 'sum_cycles_s': total, 'build_s': walls.get('build_s'),
            'init_round_s': walls.get('init_round_s'), 'terminal_phase_s': walls.get('terminal_phase_s'),
            'child_wall_s_parent_view': child_wall_s, 'child_wall_h': child_wall_s / 3600.0 if D._fin(
                child_wall_s) else None,
            'other_s': other,
            'other_definition': 'child wall - (build + init + sum of cycle walls + terminal): time outside the '
                                'production cycle clock (between rounds, hooks)'}


def rss_view(rows, live_by_cycle, samples, t_child, t_ipopt, t_init, info_t, t_end, record_peak_bytes, K):
    bounds = [('build', t_child, t_ipopt), ('init_round', t_ipopt, t_init)]
    lo = t_init
    for k in range(1, K + 1):
        if k in info_t:
            bounds.append((k, lo, info_t[k]))
            lo = info_t[k]
    bounds.append(('terminal_phase', lo, t_end))
    phase = {}
    for name, a0, a1 in bounds:
        s = [x['tree_rss'] for x in samples if a0 is not None and a1 is not None and a0 <= x['t'] < a1]
        phase[name] = {'n_samples': len(s), 'max_tree_rss_gib': (max(s) / GIB) if s else None}
    cyc_max = {k: phase[k]['max_tree_rss_gib'] for k in range(1, K + 1) if k in phase
               and phase[k]['max_tree_rss_gib'] is not None}
    run_max = max(cyc_max.values()) if cyc_max else None
    reached = next((k for k in sorted(cyc_max) if cyc_max[k] >= (1 - PEAK_FRACTION) * run_max), None) \
        if run_max else None
    child = {r['cycle']: r.get('rss_bytes') / GIB for r in rows if D._fin(r.get('rss_bytes'))}
    tree_info = {k: v.get('tree_rss_bytes') / GIB for k, v in live_by_cycle.items() if D._fin(v.get('tree_rss_bytes'))}
    windows = []
    for a in range(1, K + 1, RSS_WINDOW):
        ks = range(a, min(a + RSS_WINDOW - 1, K) + 1)
        cm = [cyc_max[k] for k in ks if k in cyc_max]
        ch = [child[k] for k in ks if k in child]
        windows.append({'cycles': [ks[0], ks[-1]], 'max_in_cycle_tree_gib': max(cm) if cm else None,
                        'median_child_rss_gib': statistics.median(ch) if ch else None})
    first50 = [cyc_max[k] for k in cyc_max if k <= 50]
    after50 = [cyc_max[k] for k in cyc_max if k > 50]
    return {'phase_peaks': {str(k): v for k, v in phase.items()},
            'in_cycle_tree_max_gib': run_max, 'in_cycle_tree_max_cycle': max(cyc_max, key=cyc_max.get)
            if cyc_max else None,
            'terminal_phase_tree_max_gib': phase['terminal_phase']['max_tree_rss_gib'],
            'record_peak_tree_rss_gib': record_peak_bytes / GIB if D._fin(record_peak_bytes) else None,
            'peak_reached_cycle': reached,
            'peak_reached_definition': f'first cycle whose in-cycle tree sample max >= (1 - {PEAK_FRACTION}) x the '
                                       f'run in-cycle max',
            'growth_after_50_gib': (max(after50) - max(first50)) if first50 and after50 else None,
            'windows': windows, 'child_rss_gib_by_cycle': child, 'tree_rss_gib_at_info_line': tree_info}


def dir_bytes(path):
    n, total = 0, 0
    for r, _d, ns in os.walk(path):
        for name in ns:
            p = os.path.join(r, name)
            if os.path.isfile(p) and not os.path.islink(p):
                n += 1
                total += os.path.getsize(p)
    return {'files': n, 'apparent_bytes': total, 'apparent_gib': total / GIB}


def du_k(path):
    r = subprocess.run(['du', '-sk', path], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else None


def free_gib(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / GIB


def _status(ok):
    return 'HELD' if ok else 'FAILED'


def score_predictions(pred, q):
    """HELD / FAILED for P1-P8 on the measured quantities q (keys documented inline). Pure."""
    by = {p['id']: p for p in pred['predictions']}
    out = {}

    def put(pid, ok, measured, statement, **extra):
        p = by[pid]
        kind = p.get('kind')
        flag = None
        if not ok:
            flag = ('MARGIN/SIGN FAILURE -- CLAUDE.md stop condition (campaigns stop on a failed margin or sign '
                    'prediction)' if kind in ('margin', 'sign') else
                    f"certification-status failure: fallback = {p.get('fallback')}" if kind == 'certification-status'
                    else f'{kind} failure')
        out[pid] = dict({'kind': kind, 'statement': statement, 'measured': measured, 'outcome': _status(ok),
                         'flag': flag}, **extra)

    p1 = by['P1']['range']
    put('P1', p1[0] <= q['child_wall_h'] <= p1[1], q['child_wall_h'], f'child wall (parent view) in {p1} h',
        direction=('below' if q['child_wall_h'] < p1[0] else 'above' if q['child_wall_h'] > p1[1] else 'inside'))
    p2 = by['P2']['range_gib']
    ok_rss = p2[0] <= q['peak_tree_rss_gib'] <= p2[1]
    ok_pl = q['peak_reached_cycle'] is not None and q['peak_reached_cycle'] <= by['P2']['plateau_by_cycle']
    put('P2', ok_rss and ok_pl, {'peak_tree_rss_gib': q['peak_tree_rss_gib'], 'peak_reached_cycle':
                                 q['peak_reached_cycle']},
        f"peak tree RSS in {p2} GiB and plateau by cycle {by['P2']['plateau_by_cycle']}",
        parts={'rss_range': _status(ok_rss), 'plateau_by_cycle': _status(ok_pl)},
        direction=('below' if q['peak_tree_rss_gib'] < p2[0] else 'above' if q['peak_tree_rss_gib'] > p2[1]
                   else 'inside'))
    p3 = by['P3']['range']
    ks = q['k_star']
    put('P3', ks is not None and p3[0] <= ks <= p3[1], ks, f'k* in {p3} (certifies by 300)',
        certified_by_K=ks is not None)
    ref = q['ev_x0_F_set']
    put('P4', q['gross_K'] >= ref, {'gross_SP_x0': q['gross_K'], 'EV_x0_F_set': ref,
                                    'difference_SP_minus_EV': q['gross_K'] - ref},
        f'gross_SP(x0) >= {ref}', caveat=by['P4'].get('caveat'), comparability=pred.get('comparability'))
    p5 = by['P5']['range_eur']
    put('P5', p5[0] <= q['gross_K'] <= p5[1], q['gross_K'], f'gross in {p5} EUR (low confidence)',
        direction=('below' if q['gross_K'] < p5[0] else 'above' if q['gross_K'] > p5[1] else 'inside'))
    put('P6', q['TV_K'] == 0.0 and q['I'] == 0.0 and q['leak_priced_loss_eur'] == 0.0,
        {'TV': q['TV_K'], 'I': q['I'], 'leak_priced_loss_eur': q['leak_priced_loss_eur']}, 'TV = 0, I = 0, leak 0')
    put('P7', q['unrecovered'] == 0, {'unrecovered': q['unrecovered'], 'local_solve_failures':
                                      q['local_solve_failures'], 'esso_recovery_events': q['esso_events'],
                                      'network_failure_classes': q['network_failure_classes']},
        '0 unrecovered local-solve failures')
    p8 = by['P8']['range_gib']
    put('P8', p8[0] <= q['disk_gib'] <= p8[1], q['disk_gib'], f'disk (eval dir + IPOPT log dir) in {p8} GiB',
        direction=('below' if q['disk_gib'] < p8[0] else 'above' if q['disk_gib'] > p8[1] else 'inside'))
    return out


def score_post_smoke(q):
    ps = POST_SMOKE_PROJECTION
    return {'source': ps['source'],
            'wall_h': {'projected': ps['wall_h'], 'upper_with_tail': ps['wall_h_upper_with_tail'],
                       'measured': q['child_wall_h'],
                       'outcome': _status(ps['wall_h'][0] <= q['child_wall_h'] <= ps['wall_h'][1]),
                       'within_upper_with_tail': q['child_wall_h'] <= ps['wall_h_upper_with_tail']},
            'disk_gib': {'projected': ps['disk_gib'], 'measured': q['disk_gib'],
                         'outcome': _status(ps['disk_gib'][0] <= q['disk_gib'] <= ps['disk_gib'][1])},
            'P5': {'projected': ps['P5_expected'], 'measured': q['gross_K'],
                   'outcome': _status(q['gross_K'] < 0.95e9)}}


def mean_wall_2_to_K(eval_dir):
    rows = _jsonl(os.path.join(eval_dir, 'per_cycle_record.jsonl'))
    v = [r['cycle_wall_s'] for r in rows if r['cycle'] >= 2 and D._fin(r.get('cycle_wall_s'))]
    return (sum(v) / len(v)) if v else None, len(rows)


def repricing(code_root, wv, disk_x0_bytes, K, spec, free_now_gib, rss_peak_gib, esso_bytes_per_cycle_bound):
    pairs = {}
    ratios = {}
    for launch, members in EV_SAME_LAUNCH.items():
        m = {name: mean_wall_2_to_K(os.path.join(code_root, rel)) for name, rel in members.items()}
        x0 = m['x0'][0]
        pairs[launch] = {name: {'eval_dir': members[name], 'mean_cycle_wall_s_2_to_K': v[0], 'n_rows': v[1],
                                'ratio_to_x0': v[0] / x0} for name, v in m.items()}
        for name, v in m.items():
            if name != 'x0':
                ratios.setdefault(name, []).append(v[0] / x0)
    cross = {lab: {'eval_dir': rel, 'mean_cycle_wall_s_2_to_K': mean_wall_2_to_K(os.path.join(code_root, rel))[0]}
             for lab, rel in EV_CROSS_LAUNCH_2X_N5.items()}
    x0_2x = pairs['2x pilot launch_001 (concurrency 5)']['x0']['mean_cycle_wall_s_2_to_K']
    for v in cross.values():
        v['ratio_to_2x_pilot_x0_NOT_same_launch'] = v['mean_cycle_wall_s_2_to_K'] / x0_2x
    pr = _jsonl(os.path.join(code_root, SP_PROBE_EVAL, 'per_cycle_record.jsonl'))
    sm = _jsonl(os.path.join(code_root, SP_SMOKE_EVAL, 'per_cycle_record.jsonl'))
    probe = {r['cycle']: {'probe_staged_s': r['cycle_wall_s'], 'smoke_x0_s': s['cycle_wall_s'],
                          'ratio': r['cycle_wall_s'] / s['cycle_wall_s'],
                          'probe_child_rss_gib': r['rss_bytes'] / GIB, 'smoke_child_rss_gib': s['rss_bytes'] / GIB,
                          'rss_ratio': r['rss_bytes'] / s['rss_bytes']}
             for r, s in zip(pr, sm)}
    probe_max = max(v['ratio'] for v in probe.values())
    probe_rss_max = max(v['rss_ratio'] for v in probe.values())
    scal = wv['init_round_s'] + wv['sum_cycles_s']
    fixed = wv['build_s'] + wv['terminal_phase_s'] + wv['other_s']
    entries = {}
    for name in sorted(spec['entries'], key=lambda n: spec['entries'][n]['order']):
        if name == 'x0':
            continue
        ev = ratios.get(name, [])
        r_lo = min(ev) if ev else 1.0
        r_hi = max(ev + [probe_max])
        wall = {f'r={r:.4f}': (fixed + r * scal) / 3600.0 for r in (r_lo, r_hi)}
        d_lo = r_lo * disk_x0_bytes / GIB
        d_hi = (r_hi * disk_x0_bytes + esso_bytes_per_cycle_bound * (K + 1)) / GIB
        entries[name] = {'ev_same_launch_ratios': ev, 'r_low': r_lo, 'r_high': r_hi,
                         'r_high_source': 'SP probe (staged 4-cohort, cycles 1-2)' if probe_max >= max(ev or [0])
                         else 'EV same-launch max',
                         'projected_wall_h_low': (fixed + r_lo * scal) / 3600.0,
                         'projected_wall_h_high': (fixed + r_hi * scal) / 3600.0, 'projected_wall_h': wall,
                         'projected_disk_gib_low': d_lo, 'projected_disk_gib_high': d_hi,
                         'projected_peak_tree_rss_gib': [rss_peak_gib, rss_peak_gib * probe_rss_max],
                         'label': 'PROJECTED (EV and probe ratios applied to the measured x0 SP phases), not measured'}
    order = [n for n in sorted(spec['entries'], key=lambda n: spec['entries'][n]['order']) if n != 'x0']
    seq, free = [], free_now_gib
    for name in order:
        e = entries[name]
        seq.append({'before_launch_of': name, 'free_gib': free, 'launcher_min_free_gib': spec['disk'][
            'min_free_gib_at_launch'], 'launchable_on_disk': free >= spec['disk']['min_free_gib_at_launch']})
        free_lo, free = free - e['projected_disk_gib_low'], free - e['projected_disk_gib_high']
        seq[-1]['free_after_gib_range'] = [free, free_lo]
    seq.append({'after_all': True, 'free_gib_worst': free})
    return {'formula': 'wall(r) = build + terminal + other + r x (init + sum of cycle walls); disk(r) = r x x0 disk '
                       '(+ ESSO capture bound at r_high); r_low = min same-launch EV ratio of the plan, r_high = '
                       'max(same-launch EV ratios, SP probe cycle-1/2 ratios)',
            'x0_measured': {'fixed_s': fixed, 'scalable_s': scal, 'disk_gib': disk_x0_bytes / GIB},
            'ev_same_launch': pairs, 'ev_cross_launch_2x_n5_beside_not_used': cross,
            'sp_probe_vs_smoke_x0': probe, 'sp_probe_max_ratio': probe_max, 'sp_probe_max_rss_ratio': probe_rss_max,
            'esso_capture_bound_bytes_per_cycle': esso_bytes_per_cycle_bound,
            'entries': entries, 'disk_sequence_projected': seq,
            'rss_threshold_bracket_gib': 19.0,
            'rss_x0_peak_tree_gib_vs_19': {'peak': rss_peak_gib, 'at_or_below_19': rss_peak_gib <= 19.0}}


# ======================================================================================================================
#  main
# ======================================================================================================================
def evaluate(a):
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat()
    inp = Inputs(a.main_dir, a.fallback_dir)
    cid = a.campaign_id
    rec_l = D.load_json(inp.path(f'{cid}_launcher.json'))
    live = _jsonl(inp.path(f'{cid}_live_per_cycle.jsonl'))
    samples = _jsonl(inp.path(f'{cid}_samples.jsonl'))
    eval_rel = os.path.relpath(rec_l['campaign']['eval_dir'], os.path.dirname(rec_l['campaign']['root']))
    for name in ('per_cycle_record.jsonl', 'evaluation_record.json', 'convergence_depth_tail_state.json',
                 's56_cost_breakdown.json', 'exit_code.txt'):
        inp.path(os.path.join(eval_rel, name))
    eval_dir = os.path.dirname(inp.path(os.path.join(eval_rel, 'evaluation_record.json')))
    files = D.read_eval_files(eval_dir)
    rec, rows, tail_state, bd = files['record'], files['rows'], files['tail'], files['breakdown']
    if files.get('esso_recovery_events_file'):
        inp.path(os.path.join(eval_rel, files['esso_recovery_events_file']))
    capture_header, capture = stream_capture(inp.path(os.path.join(eval_rel, 's56_cycle_capture.jsonl')))
    solve_recs = _jsonl(inp.path(os.path.join(eval_rel, 'network_ipopt_solve_records.jsonl')))
    K = rec['cap']
    required = int((rec.get('certification') or {}).get('required_consecutive_cycles') or
                   rec.get('required_consecutive_cycles'))
    by = {r['cycle']: r for r in rows}
    live_by = {x['cycle']: x for x in live}
    rounds = {}
    for r in solve_recs:
        rounds.setdefault(r.get('round'), []).append(r)

    # ---- instance, record
    inv_rec = rec.get('s56_investment') or {}
    instance = {'campaign_id': cid, 'eval_key': rec.get('eval_key'), 'candidate_key': rec.get('candidate_key'),
                'lattice_label': inv_rec.get('lattice_label'), 'staged_plan': rec.get('s56_staged_investment'),
                'campaign_spec': rec_l['campaign']['spec'], 'frozen_spec': rec_l.get('spec'),
                'launcher_git_head': rec_l.get('git_head'), 'cap': K, 'eval_dir_rel': eval_rel,
                'case': inv_rec.get('case')}
    ck('launcher record_ok (L.record_ok)', L.record_ok(rec_l), {k: rec_l.get(k) for k in ('error', 'refusals')})
    ck('cycles 1..K present in per_cycle_record', [r['cycle'] for r in rows] == list(range(1, K + 1)),
       [len(rows), K])
    ck('live per-cycle record has cycles 1..K', sorted(live_by) == list(range(1, K + 1)), len(live_by))
    ck('capture has cycles 1..K, all captured', sorted(capture) == list(range(1, K + 1)) and all(
        v['captured'] is True for v in capture.values()), len(capture))
    ck('solve records: rounds 0..K', sorted(k for k in rounds if k is not None) == list(range(0, K + 1)),
       sorted(rounds)[:5])
    guards = D.guards_exact(rec, files)
    recon = D.solve_profile_reconciliation(rec, files)
    ck('D.guards_exact all True', all(guards.values()), guards)

    # ---- F series, certification, exit view
    inv, F, bad = D.f_series(rec, rows)
    ck('D.f_series: recourse == gross - TV on every cycle', not bad, bad[:10])
    cert = certification_view(rows, required, K)
    live_wc = {k: live_by[k].get('would_certify') for k in range(max(1, K - W + 1), K + 1) if k in live_by}
    cert['live_would_certify_last_window'] = live_wc
    cert['production_recorded_certification'] = rec.get('certification')
    cert['stop_disabled_summary'] = rec.get('s56_certification_stop_summary')
    exit_view = D.map_record(files, P.DEPTH_EXIT, read_cycle=cert['k_star']) if cert['k_star'] else None
    if exit_view:
        exit_view = {k: exit_view.get(k) for k in ('status', 'F', 'bar', 'read_cycle', 'read_at', 'bar_triangle_bound',
                                                   'bar_within_triangle_bound', 'bar_steps_n')}
        exit_view['read_cycle_supplied'] = ('k* (the would-be certification cycle), passed as read_cycle; map_record '
                                            'labels a supplied cycle "certification cycle" on a record without the EV '
                                            'flag s56_settled_stop_disabled')

    # ---- tail
    tv = tail_view(tail_state, rounds, K, tail_state.get('compl_inf_tol_tail'))
    tv['capture_tail_compl_inf_tol_at_K'] = (capture.get(K) or {}).get('tail_compl_inf_tol')
    tv['live_tail_engaged_last_window'] = {k: (live_by[k].get('tail') or {}).get('engaged')
                                           for k in range(max(1, K - W + 1), K + 1) if k in live_by}
    tail_active = {p.get('cycle'): bool(p.get('active')) for p in (tail_state.get('per_cycle') or [])}

    # ---- S, bar, settled checks
    S, s_n = s_over_window(F, K)
    bar_K, bar_steps = D.bar_at(F, K, W)
    tri_K = D.triangle_bound(rows, K, W)
    settled_checks = {
        'reached_K': rec.get('cycles_run') == K and len(rows) == K,
        'last_W_at_tail_depth': tv['last_W_at_tail_depth'],
        'would_have_certified_each_of_last_W': K >= W and all(by[k].get('cycle_convergence') is True
                                                             for k in range(K - W + 1, K + 1)),
        'guards_exact_and_no_local_failure': all(guards.values()),
        'stop_disabled_declared': rec.get('s56_certification_stop_disabled') is True,
        'K_at_least_W': K >= W}
    settled = {'S_eur': S, 'S_window_cycles': s_n, 'W': W, 'bar_K_eur': bar_K, 'bar_K_steps': bar_steps,
               'triangle_bound_K_eur': tri_K, 'settled_checks': settled_checks,
               'settled_status_restated': 'settled' if all(settled_checks.values()) else 'not_settled',
               'S_definition': 'max - min F over [max(1, K-W+1), K] (D.map_record formula; S on D.f_series output)',
               'settled_view_adaptation': 'D.map_record(depth settled) refuses SP dirs: s56_pricing_terminal.json is '
                                          'not written on the SP path (PR/A/G and gates therefore not computed)'}

    # ---- terminal step, Boyd
    rk = by[K]
    step, tol = rk.get('objective_change_abs'), rk.get('objective_tolerance')
    ratio = step / tol if D._fin(step) and D._fin(tol) and tol > 0 else None
    terminal_step = {'step_eur': step, 'threshold_eur': tol, 'ratio': ratio,
                     'row_objective_change_ratio': rk.get('objective_change_ratio'),
                     'F_series_step_eur': abs(F[K] - F[K - 1]) if K >= 2 else None,
                     'rule_ten': rec.get('rule_ten')}
    ck('terminal ratio == row objective_change_ratio == rule_ten', ratio is not None and abs(
        ratio - rk['objective_change_ratio']) <= 1e-12 * max(1.0, ratio) and abs(
        ratio - (rec.get('rule_ten') or {}).get('terminal_step_over_threshold', float('nan'))) <= 1e-12 * max(1.0, ratio),
       [ratio, rk.get('objective_change_ratio'), (rec.get('rule_ten') or {}).get('terminal_step_over_threshold')])
    boyd = {k: rk.get(k) for k in ('boyd_v_primal_ratio', 'boyd_v_dual_ratio', 'boyd_pf_primal_ratio',
                                   'boyd_pf_dual_ratio', 'boyd_ess_primal_ratio', 'boyd_ess_dual_ratio',
                                   'boyd_all_pass', 'rho_v_after', 'rho_pf_after', 'rho_ess_after',
                                   'rho_freeze_active')}
    num = {k: v for k, v in boyd.items() if k.endswith('_ratio') and D._fin(v)}
    boyd['max_ratio'] = max(num.values()) if num else None
    boyd['argmax'] = max(num, key=num.get) if num else None

    # ---- F identity
    I_, G_, TV_ = bd['investment_cost_eur'], bd['gross_operational_cost_eur'], bd['terminal_value_credit_eur']
    total = bd['total_planning_cost_eur']
    cap_K = capture.get(K) or {}
    cap_tol = D.identity_tolerance(cap_K.get('q_summands') or [0.0])
    identity = {'I': I_, 'gross_K': G_, 'TV_K': TV_, 'net_K': bd.get('net_operational_recourse_eur'),
                'F_K': I_ + G_ - TV_, 'total_planning_cost_eur': total,
                'identity_abs_diff_eur': abs(total - (I_ + G_ - TV_)),
                'F_series_K_equals_total': F.get(K) == total,
                'gross_equals_row_K_gross': G_ == rk.get('gross_operational_cost'),
                'gross_equals_row_K_settlement_excluded_in_full': G_ == rk.get(
                    'gross_operational_cost_settlement_excluded_in_full'),
                'gross_equals_record_terminal_gross': G_ == rec.get('terminal_gross_operational_cost'),
                'gross_equals_launcher_terminal_gross': G_ == (rec_l.get('results') or {}).get(
                    'terminal_gross_operational_cost'),
                'I_equals_record_investment': I_ == inv,
                'capture_q_sum_K': cap_K.get('q_sum'), 'capture_q_sum_abs_diff_eur': abs(G_ - cap_K['q_sum'])
                if cap_K.get('q_sum') is not None else None, 'capture_identity_tolerance_eur': cap_tol,
                'leak_detector': bd.get('leak_detector'), 'cost_breakdown_checks': bd.get('checks'),
                'objective_convention': OBJECTIVE_CONVENTION, 'breakdown_objective_convention':
                    bd.get('objective_convention')}
    ck('total == I + gross - TV exactly', identity['identity_abs_diff_eur'] == 0.0, identity['identity_abs_diff_eur'])
    for key in ('F_series_K_equals_total', 'gross_equals_row_K_gross', 'gross_equals_row_K_settlement_excluded_in_full',
                'gross_equals_record_terminal_gross', 'gross_equals_launcher_terminal_gross', 'I_equals_record_investment'):
        ck(f'identity: {key}', identity[key] is True, identity[key])

    # ---- per-cycle trajectory
    traj, cap_bad = [], []
    for k in range(1, K + 1):
        r = by[k]
        c = capture.get(k) or {}
        g = r.get('gross_operational_cost')
        qd = abs(g - c['q_sum']) if c.get('q_sum') is not None and D._fin(g) else None
        qt = D.identity_tolerance(c.get('q_summands') or [0.0])
        if qd is None or qd > qt:
            cap_bad.append(k)
        s_k = s_over_window(F, k)[0] if k >= W else None
        rd = rounds.get(k, [])
        cif = [x.get('compl_inf_tol_in_force') for x in rd if D._fin(x.get('compl_inf_tol_in_force'))]
        lv = live_by.get(k) or {}
        traj.append({'cycle': k, 'gross_eur': g, 'capture_q_sum_eur': c.get('q_sum'), 'capture_abs_diff_eur': qd,
                     'TV_eur': r.get('terminal_salvage_value'), 'F_eur': F.get(k),
                     'step_F_eur': abs(F[k] - F[k - 1]) if k >= 2 and F.get(k - 1) is not None else None,
                     'objective_change_ratio': r.get('objective_change_ratio'), 'S_last_W_eur': s_k,
                     'consecutive_converged_cycles': r.get('consecutive_converged_cycles'),
                     'cycle_convergence': r.get('cycle_convergence'), 'boyd_all_pass': r.get('boyd_all_pass'),
                     'boyd_max_ratio': max((r[x] for x in r if x.startswith('boyd_') and x.endswith('_ratio')
                                            and D._fin(r[x])), default=None),
                     'rho_v_after': r.get('rho_v_after'), 'rho_pf_after': r.get('rho_pf_after'),
                     'tail_active': tail_active.get(k), 'compl_inf_tol_in_force_max': max(cif) if cif else None,
                     'cycle_wall_s': r.get('cycle_wall_s'),
                     'child_rss_gib': r['rss_bytes'] / GIB if D._fin(r.get('rss_bytes')) else None,
                     'tree_rss_gib_info_line': lv['tree_rss_bytes'] / GIB if D._fin(lv.get('tree_rss_bytes')) else None,
                     'ipopt_iterations_sum': sum(x.get('iterations') or 0 for x in rd),
                     'ipopt_non_optimal': sum(1 for x in rd if x.get('exit') != OPTIMAL_EXIT),
                     'live_would_certify': lv.get('would_certify'), 'local_solves_ok': r.get('local_solves_ok')})
    ck('capture q_sum == gross on every cycle (within D.identity_tolerance)', not cap_bad, cap_bad[:10])
    gross_milestones = {}
    for thr in (1.0e9, 0.9e9, 0.82e9, 0.812e9, 0.81e9, 0.809e9, 0.8085e9):
        gross_milestones[f'first_cycle_gross_below_{thr:.4e}'] = next(
            (t['cycle'] for t in traj if D._fin(t['gross_eur']) and t['gross_eur'] < thr), None)

    # ---- IPOPT
    ip, ip_mm = ipopt_view(rounds, live_by)
    ck('IPOPT per-cycle (n, sum) records == live record', not ip_mm, ip_mm[:5])

    # ---- walls
    child_wall = (rec_l.get('results') or {}).get('wall_s_parent_view')
    wv = wall_view(rows, tail_active, rec_l.get('walls') or {}, child_wall, K)

    # ---- RSS
    mem = rec_l.get('memory') or {}
    info_t = {int(k): v for k, v in (rec_l.get('monitor') or {}).get('info_line_t_obs_epoch', {}).items()}
    t_end = [x['t'] for x in (rec_l.get('batch_info') or {}).get('timeline', []) if x.get('event') == 'end']
    rv = rss_view(rows, live_by, samples, (mem.get('harness_child') or {}).get('create_time'),
                  (mem.get('first_ipopt') or {}).get('create_time'),
                  datetime.fromisoformat(rec_l['walls']['init_round_drained_utc']).timestamp()
                  if (rec_l.get('walls') or {}).get('init_round_drained_utc') else None,
                  info_t, t_end[-1] if t_end else None, mem.get('peak_tree_rss_bytes'), K)
    rv['record_memory'] = {k: mem.get(k) for k in ('peak_tree_rss_gib', 'peak_tree_rss_utc', 'peak_tree_footprint',
                                                   'peak_single_process', 'max_swap_used_gib',
                                                   'max_swapout_delta_bytes', 'min_free_plus_inactive_gib',
                                                   'max_compressor_occupied_gib', 'max_concurrent_ipopt',
                                                   'harness_child_lifetime_max_phys_footprint_gib')}
    rv['peak_rss_record'] = rec.get('peak_rss')

    # ---- disk
    disk = {'disk_root': os.path.abspath(a.disk_root) if a.disk_root else None}
    if a.disk_root:
        dr = os.path.abspath(a.disk_root)
        wd = (rec_l.get('campaign') or {}).get('working_dir_ids') or {}
        paths = {'ipopt_log_dir': rec_l.get('ipopt_log_dir'),
                 'precheck_working_dir': os.path.join('data', 'SRP1', 'Results', 'P56A', 'evals', wd.get('precheck', '')),
                 'run_working_dir': os.path.join('data', 'SRP1', 'Results', 'P56A', 'evals', wd.get('run', '')),
                 'campaign_root': rec_l['campaign']['root'], 'eval_dir': rec_l['campaign']['eval_dir']}
        for name, rel in paths.items():
            p = os.path.join(dr, rel)
            disk[name] = dict(dir_bytes(p), rel=rel, du_kib=du_k(p)) if rel and os.path.isdir(p) else None
        entry = rec_l.get('entry')
        main_files = [f'{cid}_launcher.json', f'{cid}_live_per_cycle.jsonl', f'{cid}_samples.jsonl',
                      f'{cid}_launcher_pid.txt', f'run_{entry}_launch_stdout.log', f'run_{entry}_launch_stderr.log']
        md = os.path.join(dr, os.path.dirname(rec_l['campaign']['root']))
        disk['main_dir_run_files'] = {n: os.path.getsize(os.path.join(md, n)) for n in main_files
                                      if os.path.isfile(os.path.join(md, n))}
        if disk.get('eval_dir') and disk.get('ipopt_log_dir'):
            disk['P8_eval_plus_ipopt_logs_bytes'] = disk['eval_dir']['apparent_bytes'] + disk['ipopt_log_dir'][
                'apparent_bytes']
            disk['P8_eval_plus_ipopt_logs_gib'] = disk['P8_eval_plus_ipopt_logs_bytes'] / GIB
            disk['all_written_bytes'] = (disk['campaign_root']['apparent_bytes'] + disk['run_working_dir'][
                'apparent_bytes'] + (disk['precheck_working_dir'] or {}).get('apparent_bytes', 0) + sum(
                disk['main_dir_run_files'].values()))
            disk['all_written_gib'] = disk['all_written_bytes'] / GIB
        disk['free_gib_now'] = free_gib(dr)
        disk['free_gib_before_launch'] = rec_l.get('disk_free_bytes_before', 0) / GIB
        disk['live_last_disk'] = (live_by.get(K) or {}).get('disk')
        # clone-only inventory: files the main dir does not hold (> 50 MB) and the IPOPT logs, hash-recorded
        inv_files = {}
        if a.fallback_dir:
            fb_eval = os.path.join(os.path.abspath(a.fallback_dir), eval_rel)
            for r_, _d, ns in os.walk(os.path.dirname(fb_eval)):
                for n in sorted(ns):
                    p = os.path.join(r_, n)
                    rel = os.path.relpath(p, os.path.abspath(a.fallback_dir))
                    if not os.path.exists(os.path.join(os.path.abspath(a.main_dir), rel)):
                        inv_files[os.path.relpath(p, dr)] = {'sha256': D.sha256_file(p), 'bytes': os.path.getsize(p),
                                                             'committed': False, 'kind': 'eval file kept in the clone'}
        if disk.get('ipopt_log_dir'):
            ld = os.path.join(dr, rec_l['ipopt_log_dir'])
            for n in sorted(os.listdir(ld)):
                p = os.path.join(ld, n)
                if os.path.isfile(p):
                    inv_files[os.path.relpath(p, dr)] = {'sha256': D.sha256_file(p), 'bytes': os.path.getsize(p),
                                                         'committed': False, 'kind': 'IPOPT log'}
        disk['clone_only_inventory_n_files'] = len(inv_files)
        disk['clone_only_inventory_bytes'] = sum(v['bytes'] for v in inv_files.values())
    else:
        inv_files = None

    # ---- failures / P7 inputs
    nfs = rec.get('network_failures_summary') or {}
    classes = nfs.get('classes') or {}
    failures = {'network_failure_classes': classes, 'n_blocks': nfs.get('n_blocks'),
                'n_esso_recovery_events': nfs.get('n_esso_recovery_events'),
                'esso_recovery_events_lines': None if files.get('esso_recovery_events') is None else len(
                    files['esso_recovery_events']),
                'local_solve_failures': rec.get('local_solve_failures'),
                'unrecovered': (classes.get('unrecovered') or 0) + (classes.get('not_attempted') or 0) + (
                    classes.get('indeterminate') or 0),
                'solve_profile': rec.get('solve_profile'), 'solve_profile_reconciliation': recon}

    payload = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
               'started_utc': started, 'objective_convention': OBJECTIVE_CONVENTION, 'formulas': __doc__,
               'instance': instance, 'inputs': inp.read, 'capture_header': capture_header,
               'certification': cert, 'exit_view_at_k_star': exit_view, 'tail_depth': tv, 'settled_view': settled,
               'terminal_step': terminal_step, 'boyd_at_K': boyd, 'F_identity': identity,
               'gross_milestones': gross_milestones, 'walls': wv, 'rss': rv,
               'ipopt_by_cycle': ip, 'disk': disk, 'failures': failures,
               'trajectory': traj}
    if exit_view:
        payload['offset_exit_minus_K'] = {'F_k_star': exit_view['F'], 'F_K': F[K], 'offset_eur': exit_view['F'] - F[K],
                                          'bar_k_star_eur': exit_view['bar'], 'bar_K_eur': bar_K}

    # ---- predictions
    if a.predictions:
        pred = D.load_json(a.predictions)
        payload['predictions_file'] = {'path': os.path.relpath(os.path.abspath(a.predictions), CODE_ROOT),
                                       'sha256': D.sha256_file(a.predictions)}
        ev_ref = None
        if a.ev_reference_dir:
            ev_files = D.read_eval_files(os.path.abspath(a.ev_reference_dir))
            ev_map = D.map_record(ev_files, P.DEPTH_SETTLED)
            ev_ref = {'eval_dir': os.path.relpath(os.path.abspath(a.ev_reference_dir), CODE_ROOT),
                      'status': ev_map.get('status'), 'F_set': ev_map.get('F'), 'S': (ev_map.get('V') or {}).get('S'),
                      'K': ev_map.get('K'), 'exit_view': ev_map.get('exit_view'),
                      'bar_K': D.bar_at(D.f_series(ev_files['record'], ev_files['rows'])[1], ev_map.get('K'), W)[0],
                      'terminal_step_eur': ev_files['rows'][-1].get('objective_change_abs')}
            ck('EV x0 reference: settled and F_set rounds to the predictions text (812,007,610.45)',
               ev_ref['status'] == 'settled' and round(ev_ref['F_set'], 2) == 812007610.45, ev_ref['F_set'])
            payload['ev_x0_reference'] = ev_ref
        q = {'child_wall_h': wv['child_wall_h'], 'peak_tree_rss_gib': rv['record_peak_tree_rss_gib'],
             'peak_reached_cycle': rv['peak_reached_cycle'], 'k_star': cert['k_star'], 'gross_K': G_, 'TV_K': TV_,
             'I': I_, 'leak_priced_loss_eur': (bd.get('leak_detector') or {}).get('priced_loss_eur'),
             'ev_x0_F_set': ev_ref['F_set'] if ev_ref else None, 'unrecovered': failures['unrecovered'],
             'local_solve_failures': failures['local_solve_failures'], 'esso_events': failures['n_esso_recovery_events'],
             'network_failure_classes': classes, 'disk_gib': disk.get('P8_eval_plus_ipopt_logs_gib')}
        payload['predictions_scored'] = score_predictions(pred, q)
        payload['post_smoke_projection_scored'] = score_post_smoke(q)
        if ev_ref:
            diff = G_ - ev_ref['F_set']
            res = bar_K + ev_ref['bar_K']
            payload['P4_resolution'] = {
                'difference_gross_SP_minus_EV_F_set_eur': diff, 'SP_bar_K_eur': bar_K, 'EV_bar_K_eur': ev_ref['bar_K'],
                'sum_of_bars_eur': res, 'ratio_abs_difference_to_sum_of_bars': abs(diff) / res if res else None,
                'SP_S_eur': S, 'EV_S_eur': ev_ref['S'],
                'note': 'stopping slack only (CLAUDE.md rule ten refinement); the levels are not comparable as a '
                        'result (SP AA forced off under the coupling vs EV AA on) -- the defined comparison is '
                        'within-SP dF(plan - x0)'}
    if a.repricing:
        spec = D.load_json(a.spec)
        probe_dir = os.path.join(CODE_ROOT, SP_PROBE_EVAL, 'esso_capture')
        probe_bytes = dir_bytes(probe_dir)['apparent_bytes']
        probe_rounds = len(_jsonl(os.path.join(CODE_ROOT, SP_PROBE_EVAL, 'per_cycle_record.jsonl'))) + 1
        payload['repricing'] = repricing(CODE_ROOT, wv, disk['P8_eval_plus_ipopt_logs_bytes'], K, spec,
                                         disk['free_gib_now'], rv['record_peak_tree_rss_gib'],
                                         probe_bytes / probe_rounds)
        payload['repricing']['spec'] = {'path': os.path.relpath(os.path.abspath(a.spec), CODE_ROOT),
                                        'sha256': D.sha256_file(a.spec)}
        payload['repricing']['esso_capture_bound_source'] = {
            'dir': os.path.relpath(probe_dir, CODE_ROOT), 'bytes': probe_bytes, 'rounds': probe_rounds,
            'note': 'the memory probe staged plan (cohorts at nodes 5, 7 and 9) wrote this per round; x0 writes 0'}

    gf = GUARD.verify(0)
    lgf = L.GUARD.verify(0)
    ck('SolveProfileGuard(permitted=()) verify(0) == [] (this module and the launcher module)', not gf and not lgf,
       [gf, lgf])
    ck('pickle load/loads 0', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=CODE_ROOT, capture_output=True, text=True).stdout.strip()
    payload.update({'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_s': time.time() - t0,
                    'interpreter': sys.executable, 'git_head': head,
                    'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) before any repository '
                                   'import, verify(0)); pickle blocked (0); nothing written outside --out',
                    'guards': {'counts': dict(GUARD.counts), 'verify_0': gf, 'launcher_module_verify_0': lgf,
                               'pickle': dict(PICKLE_COUNTS)},
                    'checks': CHECKS, 'all_checks_ok': all(c['ok'] for c in CHECKS)})
    return payload, inv_files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--main-dir', required=True)
    ap.add_argument('--campaign-id', required=True)
    ap.add_argument('--fallback-dir')
    ap.add_argument('--disk-root')
    ap.add_argument('--predictions')
    ap.add_argument('--ev-reference-dir')
    ap.add_argument('--repricing', action='store_true')
    ap.add_argument('--spec')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        log(f'REFUSED: --out exists: {out}')
        return 2
    if a.repricing and not (a.spec and a.disk_root):
        log('REFUSED: --repricing needs --spec and --disk-root')
        return 2
    try:
        payload, inv_files = evaluate(a)
    except Refused as error:
        log(f'REFUSED: {error}')
        return 2
    os.makedirs(out)
    rsha = D.write_once_json(os.path.join(out, 'sp_eval.json'), payload)
    if inv_files is not None:
        D.write_once_json(os.path.join(out, 'clone_only_inventory.json'), {
            'schema': SCHEMA + '_clone_only_inventory', 'utc': datetime.now(timezone.utc).isoformat(),
            'disk_root': os.path.abspath(a.disk_root),
            'rule': 'IPOPT logs and eval files > 50 MB stay in the clone, hash-recorded only (7b-3 order)',
            'n_files': len(inv_files), 'total_bytes': sum(v['bytes'] for v in inv_files.values()),
            'files': inv_files})
    c, t = payload['certification'], payload['F_identity']
    log(f"k* {c['k_star']}; would certify last W {c['would_certify_each_of_last_window']}; F(K) {t['F_K']} "
        f"(I {t['I']} gross {t['gross_K']} TV {t['TV_K']}); S {payload['settled_view']['S_eur']}; step/threshold "
        f"{payload['terminal_step']['ratio']}; wall {payload['walls']['child_wall_h']} h")
    for pid, s in (payload.get('predictions_scored') or {}).items():
        log(f"{pid} {s['outcome']}: {s['statement']} -- measured {s['measured']}" + (f" [{s['flag']}]" if s['flag']
                                                                                     else ''))
    log(f"checks {sum(x['ok'] for x in CHECKS)}/{len(CHECKS)} ok; sp_eval.json sha256 {rsha}")
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
