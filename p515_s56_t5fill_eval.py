"""P5.15 S56 T5-c -- ZERO-SOLVE EVALUATION of the Table 5 completion launches (TASKS.md "Table 5 completion runs
(author order, 2026-12-09)", step T5-c): t5fill_1x_v1 (spec 666e41b3; old record level 1.0 = new 0.5x; n5_y2030_p1_e4,
n5_y2030_p1.25_e4, n9_y2030_p1_e4; reference x0 served from the cache root phase1x_ev_v1) and t5fill_2x_v1 (spec
fc717aea; old 2.0 = new 1x; n9_y2030_p1_e4; x0 = the DECLARED comparator pilot_ev_v1 x0_i1). Read-only on every root;
writes only --out (a NEW directory) in the evaluation mode, and one manifest beside it in --manifest mode.

Objective convention (every value): F = I(x) + gross_operational_cost - TV credit (convention (i), TV in the objective),
EUR of total discounted planning cost, discount rate 2 % (instance), oracle mapping v2; dF(x - y) = F(x) - F(y), the
same price level and TV flag, both settled at K = 300.

PER ROOT (the checks of p515_s56_fixed_plan_eval.py A-D, with the same production / search functions):
  A  the spec: a fixed-plan spec whose name carries its hash; NO CODE DRIFT against its code_sha256 (start and end).
  B  the launch checks (`F.verify_fixed_at_launch`): cache root re-verified equal to the freeze; module committed clean.
  C  the chain: `D.phase_cache` + `D.phase_replay` re-derive the root; the replayed state plus one `F.fixed_step` is
     terminated and equals the results' state; exactly ONE launch, a settled block of exactly the declared plans in order.
  D  `F.fixed_terminal_report` and `F.fixed_prediction_inputs` recomputed equal the results' (byte-equal); an
     independent re-read of each eval dir (`D.map_record(D.read_eval_files(dir), settled, spec mapping)`) equals the
     replayed summary.
  I  identity: per plan the evaluation record's eval key == the spec's settled eval key == the oracle's recomputed key;
     candidate key == the spec's; staged plan sha256 = sha256(canonical_json(record s56_staged_investment)) == the
     spec's t5fill.instances staged_plan_sha256 == sha256(canonical_json(D.staged_plan_of(lattice, z))).
COMPARATORS (each re-verified BEFORE it is read: evaluation_record.json sha256 == the declaring frozen artefact's,
eval key == the declared key == the key recomputed by the oracle of the spec that declares it, eval dir named by key16):
  x0 @1.0      phase1x_ev_v1 launch 7 cad9c4b0...  declared: t5fill_1x_v1 spec t5fill.comparator + cache_sources
  unit @1.0    phase1x_ev_v1 launch 7 353293e6...  declared: t5fill_1x_v1 spec cache_sources (same launch; for A3)
  x0 @2.0      pilot_ev_v1 x0_i1 142a0289...       declared: t5fill_2x_v1 spec t5fill.comparator
  n5 p1 @2.0   phase2x_ev_v2 launch 6 241b04a8...  declared: phase2x_ev_v3/phase_spec_600bbceb cache_sources and the
                                                    predictions file (settled_2x_n5_y2030_p1_e4)
  n5 p1.25 @2.0 phase2x_ev_v2 launch 7 bda68ee7... declared: phase2x_ev_v3/phase_spec_600bbceb cache_sources (the record
                                                    tables v4 T1.F.2.0.n5_y2030_p1.25_e4 reads)
  Each comparator's F is also checked bitwise against the tables v4 cell that reads it (T1.F.<level>.<label>).

PER EVALUATION (formulas; `row K` = per_cycle_record.jsonl at K = evaluation_record.cap):
  settled checks / status / gates     the settled summary (D.map_record) -- unchanged production mapping
  F, I                                summary F, I; gross, TV = row K gross_operational_cost, terminal_salvage_value;
                                      identity residual F - (I + gross - TV)
  nu, Pi, A, G                        summary V.S (10-cycle range of F), V.PR, V.A, V.G
  five limits (value, threshold)      status_ok_and_guards_exact: every guard true and record status certified /
                                      not_certified; interface_p_ceiling_12p5kw: interface_max_abs.dP_mw <= 0.0125 MW;
                                      esso_slack_gate: esso_slack_max_abs_net <= esso_slack_tol; network_closure_slack:
                                      closure_max_abs_net_pu (D.pricing_components) <= tau_cl_pu; d1_efficiency_equality:
                                      D.d1_gate per-node pairs, pass
  failures                            evaluation_record local_solve_failures; network_failures_summary classes by tier;
                                      lines of esso_recovery_events_*.jsonl
  k*                                  summary exit_view.read_cycle (would-be certification cycle; stop disabled)
  terminal step / threshold           row K objective_change_abs / row K objective_tolerance (== row K
                                      objective_change_ratio, checked; |F(K) - F(K-1)| from D.f_series beside)
  trajectory capture                  per_cycle_record rows == cycles 1..K; per_cycle_response n_lines == K;
                                      aa_per_cycle n_rows == K; interface duals cycle lines == K
  operation                           F.terminal_components: EFC/day and SoH per cohort, min SoH, the SoH-floor rows at
                                      K (active iff |SoH - soh_min| <= 1e-6) -> the cohort years where the floor binds
  resources                           wall = record wall_time_s.child_process_s (and wait4 parent view); RSS = record
                                      peak_rss child ru_maxrss (bytes) and wait4 ru_maxrss; disk = du -sk of the eval dir
                                      + du -sk of data/SRP1/Results/P56A/evals/<record working_dir_ids run, precheck>
COMPARISONS  dF(x - y) = F(x) - F(y); V_pair = P.v_pair(V_x, V_y) = S_x + S_y + |PR_x - PR_y| + G_x + G_y;
             A_sum = A_x + A_y; frozen class = P.classify_settled(x, y, R); reporting class =
             p515_s56_manuscript_tables.report_class(dF, R, BAND) (R 10,000 EUR, BAND 3,000 EUR); resolution: the
             two terminal steps' sum, |dF| / V_pair, |dF| / step sum; class-boundary margins: reporting_margin =
             |dF| - (R + BAND) (resolved iff > 0), frozen_margin = |dF| - R, each over V_pair (and the step sum);
             exit-view context: dF_exit_view = F(x at its k*) - F(y at its k*) (path context, not a result).
PREDICTIONS  by the frozen `evaluated_as` of t5fill_v1_predictions.json (8b4f381d) with the Planner's T5-a ruling (3):
             'resolved' = the reporting class; B3 read twice (interval [5, 25] kEUR; ranking: the selected plan stays
             the unique lowest iff report_class(d) == 'worse', else contrary -> manuscript review).
TABLES v4 FIT  the four null cells T1.dF.1.0.{n5 p1, n5 p1.25, n9} and T1.dF.2.0.n9 computed against the SAME x0
             cells T1.F.1.0.x0 / T1.F.2.0.x0 (bitwise-equal comparator F); the per-level argmin and the T1 headline check
             re-evaluated with the new cells added; no existing cell is recomputed or changed.

Guards: SolveProfileGuard(permitted=()) installed before any repository import (and the guards of the modules imported),
verify(0); pickle load/loads blocked (0); subprocess spawning limited to git / du / df (every spawn recorded).

Launch (attached, both streams captured):
  python -u p515_s56_t5fill_eval.py --out data/SRP1/Results/P515S56/t5fill_v1_eval
      > data/SRP1/Results/P515S56/t5fill_v1_eval_stdout.log 2> data/SRP1/Results/P515S56/t5fill_v1_eval_stderr.log
  python -u p515_s56_t5fill_eval.py --manifest --out data/SRP1/Results/P515S56/t5fill_v1_eval
      > data/SRP1/Results/P515S56/t5fill_v1_eval_manifest_stdout.log 2> ..._manifest_stderr.log
Exit: 0 every check holds and M held; 5 every check holds but M failed; 3 a check failed; 2 refused (nothing written).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 T5-c evaluation (never solves)').install()

import subprocess  # noqa: E402

ALLOWED_PROGRAMS = ('git', 'du', 'df')
SPAWNS = []
_POPEN = subprocess.Popen


class _GuardedPopen(_POPEN):
    """Every child process this evaluation spawns is recorded; anything but git / du / df raises."""

    def __init__(self, args, *a, **k):
        first = args[0] if isinstance(args, (list, tuple)) else str(args).split()[0]
        prog = os.path.basename(str(first))
        SPAWNS.append(prog)
        if prog not in ALLOWED_PROGRAMS:
            raise RuntimeError(f'T5-c evaluation: spawning {prog!r} is blocked (allowed {ALLOWED_PROGRAMS})')
        super().__init__(args, *a, **k)


subprocess.Popen = _GuardedPopen

import p515_s56_manuscript_tables as MT  # noqa: E402  (report_class; installs its own blocking guard and pickle block)
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('T5-c evaluation: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('T5-c evaluation: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_fixed_plan as F  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

F.install()
SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_t5fill_eval_v1'
REL = D.RESULTS_PARENT_REL
CHECKS = []
X0, UNIT, C1, C125, N9 = 'x0', 'n7_y2025_p0.25_e1', 'n5_y2030_p1_e4', 'n5_y2030_p1.25_e4', 'n9_y2030_p1_e4'
ROOTS = {'A': 't5fill_1x_v1', 'B': 't5fill_2x_v1'}
SPEC_SHA8 = {'A': '666e41b3', 'B': 'fc717aea'}
LEVEL = {'A': 1.0, 'B': 2.0}
LABEL_NEW = {'A': '0.5x', 'B': '1x'}
PRED_REL = os.path.join(REL, 't5fill_v1_predictions.json')
PRED_SHA = '8b4f381d316bf1732b9e1d92c0e84973e0457f5e4d7cd233b9f402a59a9bcfb0'
TABLES_REL = os.path.join(REL, 'manuscript_tables_v4', 'tables.json')
TABLES_SHA = '026cd6201340e9d9b6f935972b6493819dc8787b706e95e05e27b1f078bc9111'
SPEC_600 = os.path.join(REL, 'phase2x_ev_v3', 'phase_spec_600bbceb.json')
QUEUE_LOG = os.path.join(REL, 's56_overnight_queue_logs', 't5fill_queue_20261209T185416Z_57731.log')
P56A = os.path.join('data', 'SRP1', 'Results', 'P56A', 'evals')
# the comparators of this order: (role key, level, label, declaring artefact, how it is declared)
COMPARATORS = (
    ('x0_1.0', 'A', X0, 'cad9c4b0c8e61a8a', 'spec_comparator'),
    ('unit_1.0', 'A', UNIT, '353293e6343e38d7', 'spec_cache'),
    ('x0_2.0', 'B', X0, '142a02890a1d630f', 'spec_comparator'),
    ('n5_p1_2.0', 'B', C1, '241b04a8d9d43881', 'spec_600_cache'),
    ('n5_p1.25_2.0', 'B', C125, 'bda68ee7f6267b4d', 'spec_600_cache'),
)
GIB = 1 << 30


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(part, name, ok, detail=None):
    CHECKS.append({'part': part, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{part}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def du_k(path):
    if not os.path.exists(path):
        return None
    r = subprocess.run(['du', '-sk', path], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else None


def git(data_root, *args):
    return subprocess.run(['git', *args], cwd=data_root, capture_output=True, text=True).stdout


def jhash(obj):
    return D.sha256_text(P.canonical_json(obj))


# ======================================================================================================================
#  per evaluation
# ======================================================================================================================
def per_eval(data_root, ed_abs, summary, spec_mapping, with_disk):
    """The quantities of one settled eval dir (module docstring formulas). `summary` = its settled summary."""
    files = D.read_eval_files(ed_abs)
    rec, rows = files['record'], files['rows']
    K = rec.get('cap')
    by = {r['cycle']: r for r in rows}
    rk = by.get(K) or {}
    _inv, Fser, _bad = D.f_series(rec, rows)
    step_f = abs(Fser[K] - Fser[K - 1]) if Fser.get(K) is not None and Fser.get(K - 1) is not None else None
    step, tol = rk.get('objective_change_abs'), rk.get('objective_tolerance')
    ratio = (step / tol) if D._fin(step) and D._fin(tol) and tol > 0 else None
    boyd = {k: v for k, v in rk.items() if k.startswith('boyd_') and k.endswith('_ratio') and D._fin(v)}
    gross, tv = rk.get('gross_operational_cost'), rk.get('terminal_salvage_value')
    inv = summary.get('I')
    pc = D.pricing_components(files['pricing'], files['breakdown'], rec, spec_mapping)
    d1 = D.d1_gate(rec, files['pricing'])
    guards = summary.get('guards') or {}
    W = spec_mapping['W']
    comps = F.terminal_components(ed_abs, W)
    cohorts = []
    for n, per in (comps.get('per_cohort_soh') or {}).items():
        for c, v in (per or {}).items():
            cohorts.append({'node': n, 'cohort_investment|block_year': c, 'efc_per_day': v.get('efc_per_day'),
                            'soh_cumul': v.get('soh_cumul'), 'e_available_mwh': v.get('e_available_mwh')})
    fl = comps.get('soh_floor') or {}
    staged = rec.get('s56_staged_investment')
    years = sorted({y for per in (staged or {}).values() for y in per})
    nfs = rec.get('network_failures_summary') or {}
    ev = files.get('esso_recovery_events')
    rr = rec.get('per_cycle_response') or {}
    aa = rec.get('aa_per_cycle') or {}
    idc = rec.get('interface_dual_capture') or {}
    w4p = os.path.join(ed_abs, 'wait4_rusage.json')
    w4 = D.load_json(w4p) if os.path.isfile(w4p) else {}
    prss = rec.get('peak_rss') or {}
    out = {
        'eval_dir': os.path.relpath(ed_abs, data_root),
        'identity': {'eval_key': rec.get('eval_key'), 'candidate_key': rec.get('candidate_key'),
                     'candidate_label': rec.get('candidate_label'), 'campaign_id': rec.get('campaign_id'),
                     'staged_plan_sha256': jhash(staged) if staged is not None else None,
                     'staged_plan': staged, 'flex_price_multiplier': rec.get('flex_price_multiplier'),
                     's56_terminal_value_in_objective': rec.get('s56_terminal_value_in_objective'),
                     'evaluation_record_sha256': D.sha256_file(os.path.join(ed_abs, 'evaluation_record.json')),
                     's56_cost_breakdown_sha256': D.sha256_file(os.path.join(ed_abs, 's56_cost_breakdown.json')),
                     'per_cycle_record_sha256': D.sha256_file(os.path.join(ed_abs, 'per_cycle_record.jsonl')),
                     'derived_instance_case_sha256': (rec.get('derived_instance') or {}).get('case_sha256'),
                     'ev_scenario_checksum': (rec.get('s56_ev_profiles') or {}).get('ev_scenario_checksum')},
        'status_settled': summary.get('status'), 'settled_checks': summary.get('settled_checks'),
        'not_settled_reasons': summary.get('not_settled_reasons'), 'K': summary.get('K'),
        'cycles_run': rec.get('cycles_run'), 'cap': K,
        'costs': {'F': summary.get('F'), 'I': inv, 'gross_K': gross, 'TV_K': tv,
                  'identity_residual_F_minus_I_plus_gross_minus_TV': (summary['F'] - (inv + gross - tv))
                  if all(D._fin(v) for v in (summary.get('F'), inv, gross, tv)) else None,
                  'F_equals_breakdown_total': summary.get('F_equals_breakdown_total'),
                  'breakdown': comps.get('breakdown')},
        'terms': {'nu_S_10cycle_range': (summary.get('V') or {}).get('S'), 'Pi_PR': (summary.get('V') or {}).get('PR'),
                  'A': (summary.get('V') or {}).get('A'), 'G': (summary.get('V') or {}).get('G'),
                  'S_window_cycles': summary.get('S_window_cycles')},
        'limits': {
            'gates': summary.get('gates'), 'gates_pass': summary.get('gates_pass'),
            'status_ok_and_guards_exact': {'value': {'guards': guards, 'record_status': rec.get('status')},
                                           'threshold': "all guards true and status in ('certified', 'not_certified')",
                                           'pass': (summary.get('gates') or {}).get('status_ok_and_guards_exact')},
            'interface_p_ceiling_12p5kw': {'value_mw': pc['interface_max_abs']['dP_mw'],
                                           'threshold_mw': spec_mapping['interface_p_ceiling_mw'],
                                           'pass': pc['interface_max_abs']['dP_mw'] <=
                                           spec_mapping['interface_p_ceiling_mw'],
                                           'dQ_mvar': pc['interface_max_abs']['dQ_mvar'],
                                           'dV_kv': pc['interface_max_abs']['dV_kv']},
            'esso_slack_gate': {'value': pc['esso_slack_max_abs_net'], 'threshold': spec_mapping['esso_slack_tol'],
                                'pass': pc['esso_slack_max_abs_net'] <= spec_mapping['esso_slack_tol']},
            'network_closure_slack_le_tau_cl': {'value_pu': pc['closure_max_abs_net_pu'],
                                                'value_mwh': pc['closure_max_abs_net_mwh'],
                                                'threshold_pu': spec_mapping['tau_cl_pu'],
                                                'pass': pc['closure_max_abs_net_pu'] <= spec_mapping['tau_cl_pu']},
            'd1_efficiency_equality': {'value': d1.get('per_node_pairs'), 'applies': d1.get('applies'),
                                       'cohort_formulation': d1.get('cohort_formulation'), 'pass': d1.get('pass'),
                                       'threshold': 'D.d1_gate (charge / discharge efficiency equality per cohort)'},
            'leak': summary.get('leak')},
        'failures': {'local_solve_failures': rec.get('local_solve_failures'),
                     'local_solve_failures_total_certification': (rec.get('certification') or {}).get(
                         'local_solve_failures_total'),
                     'network_failure_blocks': nfs.get('n_blocks'), 'network_failure_classes': nfs.get('classes'),
                     'n_frozen_snapshots': nfs.get('n_frozen_snapshots'),
                     'n_esso_recovery_events_summary': nfs.get('n_esso_recovery_events'),
                     'esso_recovery_events_lines': None if ev is None else len(ev),
                     'solve_profile_reconciliation': summary.get('solve_profile_reconciliation'),
                     'solve_profile_observed': (rec.get('solve_profile') or {}).get('observed')},
        'convergence': {'k_star': (summary.get('exit_view') or {}).get('read_cycle'), 'exit_view': summary.get('exit_view'),
                        'exit_view_F_minus_F_K': ((summary.get('exit_view') or {}).get('F') - summary['F'])
                        if D._fin((summary.get('exit_view') or {}).get('F')) and D._fin(summary.get('F')) else None,
                        'terminal_step_eur': step, 'terminal_step_F_series_eur': step_f, 'threshold_eur': tol,
                        'terminal_step_to_threshold_ratio': ratio,
                        'objective_change_ratio_row_K': rk.get('objective_change_ratio'),
                        'rule_ten_record': rec.get('rule_ten'),
                        'boyd_max_ratio_K': max(boyd.values()) if boyd else None,
                        'boyd_argmax_K': max(boyd, key=boyd.get) if boyd else None,
                        'consecutive_converged_cycles_K': rk.get('consecutive_converged_cycles')},
        'trajectory_capture': {'per_cycle_record_cycles_1_to_K': sorted(by) == list(range(1, K + 1))
                               if isinstance(K, int) else False,
                               'per_cycle_record_rows': len(rows), 'per_cycle_response_n_lines': rr.get('n_lines'),
                               'aa_per_cycle_n_rows': aa.get('n_rows'),
                               'interface_dual_cycle_lines': idc.get('cycle_lines_written')},
        'operation': {'cohorts': cohorts,
                      'efc_per_day_max': max((c['efc_per_day'] for c in cohorts if D._fin(c['efc_per_day'])),
                                             default=None),
                      'min_soh': fl.get('min_soh'), 'soh_min_floor': sorted({e.get('soh_min')
                                                                             for e in fl.get('entries_with_cohort') or []
                                                                             if e.get('soh_min') is not None}),
                      'floor_rows_at_K': fl.get('entries_with_cohort'), 'floor_any_active': fl.get('any_active'),
                      'floor_binds': [dict(e, block_year=years[int(e['y'])] if str(e.get('y')).isdigit()
                                           and int(e['y']) < len(years) else None)
                                      for e in fl.get('entries_with_cohort') or [] if e.get('active') is True],
                      'floor_binds_year_rule': 'block_year = sorted staged-plan years [y] (y 0-based; 2030|2030 '
                                               'cohort = y 1, 2030|2035 = y 2 on these plans)',
                      'floor_rule': fl.get('rule'), 'TV_K': tv, 'leak_detector': comps.get('leak_detector')},
        'resources': {'wall_child_process_s': (rec.get('wall_time_s') or {}).get('child_process_s'),
                      'wall_parent_view_s': w4.get('wall_s_parent_view'),
                      'peak_rss_child_bytes': prss.get('child_python_process_ru_maxrss'),
                      'peak_rss_child_gib': (prss['child_python_process_ru_maxrss'] / GIB)
                      if D._fin(prss.get('child_python_process_ru_maxrss')) else None,
                      'peak_rss_production_state_bytes': prss.get('production_state_peak_rss_ru_maxrss'),
                      'peak_rss_solver_subprocesses_max_bytes': prss.get('solver_subprocesses_max_ru_maxrss'),
                      'wait4_ru_maxrss_bytes': (w4.get('rusage') or {}).get('ru_maxrss')},
    }
    if with_disk:
        wd = rec.get('working_dir_ids') or {}
        run_d = os.path.join(data_root, P56A, wd.get('run', '')) if wd.get('run') else None
        pre_d = os.path.join(data_root, P56A, wd.get('precheck', '')) if wd.get('precheck') else None
        e_k, r_k, p_k = du_k(ed_abs), du_k(run_d) if run_d else None, du_k(pre_d) if pre_d else None
        tot = sum(v for v in (e_k, r_k, p_k) if v is not None)
        out['disk'] = {'eval_dir_kib': e_k, 'p56a_run_dir': os.path.relpath(run_d, data_root) if run_d else None,
                       'p56a_run_dir_kib': r_k,
                       'p56a_precheck_dir': os.path.relpath(pre_d, data_root) if pre_d else None,
                       'p56a_precheck_dir_kib': p_k, 'written_kib': tot, 'written_gib': tot * 1024 / GIB,
                       'formula': 'du -sk eval dir + du -sk P56A run dir + du -sk P56A precheck dir (KiB)'}
    return out


def settled_ok_items(q, summary):
    """M's items on one evaluation (predictions file M evaluated_as)."""
    g = summary.get('gates') or {}
    return {'exit_code_0_and_child_exit_0': (summary.get('guards') or {}).get('child_exit_0') is True,
            'status_settled': summary.get('status') == D.SETTLED_STATUS,
            'every_settled_check_true': bool(summary.get('settled_checks')) and all(
                v is True for v in summary['settled_checks'].values()),
            'K_cycles_run_cap_300': q['K'] == 300 and q['cycles_run'] == 300 and q['cap'] == 300,
            'gates_pass_5_of_5': summary.get('gates_pass') is True and len(g) == 5 and all(v is True
                                                                                         for v in g.values()),
            'local_solve_failures_0': q['failures']['local_solve_failures'] == 0,
            'reconciliation_holds': (summary.get('solve_profile_reconciliation') or {}).get('holds') is True}


# ======================================================================================================================
#  comparisons
# ======================================================================================================================
def compare(cid, x, y, R, BAND, level, title):
    """x, y: {'label', 'summary', 'q', 'where'} -> the comparison record (module docstring)."""
    sx, sy = x['summary'], y['summary']
    dF = float(sx['F']) - float(sy['F'])
    vx, vy = sx['V'], sy['V']
    vp = P.v_pair(vx, vy)
    try:
        cls = P.classify_settled(sx, sy, R)
    except P.PolicyError as error:
        cls = {'class': None, 'error': str(error)}
    rc, why = MT.report_class(dF, R, BAND)
    steps = [x['q']['convergence']['terminal_step_eur'], y['q']['convergence']['terminal_step_eur']]
    ssum = sum(steps) if all(D._fin(s) for s in steps) else None
    ex, ey = (x['q']['convergence']['exit_view'] or {}).get('F'), (y['q']['convergence']['exit_view'] or {}).get('F')
    m_rep, m_fro = abs(dF) - (R + BAND), abs(dF) - R
    return {'id': cid, 'title': title, 'level_old': level, 'level_new': {1.0: '0.5x', 2.0: '1x'}[level],
            'x': {'label': x['label'], 'where': x['where'], 'eval_dir': x['q']['eval_dir'],
                  'eval_key': x['q']['identity']['eval_key'],
                  'evaluation_record_sha256': x['q']['identity']['evaluation_record_sha256'],
                  'staged_plan_sha256': x['q']['identity']['staged_plan_sha256'], 'F': sx['F']},
            'y': {'label': y['label'], 'where': y['where'], 'eval_dir': y['q']['eval_dir'],
                  'eval_key': y['q']['identity']['eval_key'],
                  'evaluation_record_sha256': y['q']['identity']['evaluation_record_sha256'],
                  'staged_plan_sha256': y['q']['identity']['staged_plan_sha256'], 'F': sy['F']},
            'dF': dF, 'formula': 'dF = F(x) - F(y); F = I + gross - TV (convention (i)), EUR total discounted, 2 %',
            'V_pair': vp, 'V_pair_terms': {'S_x': vx['S'], 'S_y': vy['S'], 'abs_PR_x_minus_PR_y': abs(vx['PR'] - vy['PR']),
                                           'G_x': vx['G'], 'G_y': vy['G']},
            'A_sum': vx['A'] + vy['A'], 'class_settled_frozen': cls.get('class'), 'classify_settled': cls,
            'report_class': rc, 'report_class_reason': why, 'R': R, 'BAND': BAND,
            'resolution': {'terminal_steps_eur': steps, 'terminal_step_sum_eur': ssum,
                           'abs_dF_over_V_pair': abs(dF) / vp if vp else None,
                           'abs_dF_over_terminal_step_sum': abs(dF) / ssum if ssum else None,
                           'note': 'the step sum bounds stopping slack only (CLAUDE.md rule ten refinement); V_pair is '
                                   'the frozen determinacy term'},
            'class_boundary_margins': {
                'reporting_margin_eur': m_rep, 'reporting_margin_over_V_pair': m_rep / vp if vp else None,
                'reporting_margin_over_terminal_step_sum': m_rep / ssum if ssum else None,
                'frozen_margin_eur': m_fro, 'frozen_margin_over_V_pair': m_fro / vp if vp else None,
                'formula': 'reporting_margin = |dF| - (R + BAND): the reporting class is resolved (improver / worse) '
                           'iff > 0 (|dF| <= R + BAND is unresolved, inside the band or below R); frozen_margin = '
                           '|dF| - R (the classify_settled |dF| >= R condition; its V_pair <= R/4, A_sum <= R/2 and '
                           'gate conditions are in classify_settled)'},
            'exit_view_context': {
                'F_exit_view_x': ex, 'F_exit_view_y': ey,
                'k_star_x': x['q']['convergence']['k_star'], 'k_star_y': y['q']['convergence']['k_star'],
                'dF_exit_view': (ex - ey) if D._fin(ex) and D._fin(ey) else None,
                'dF_settled_minus_dF_exit_view': (dF - (ex - ey)) if D._fin(ex) and D._fin(ey) else None,
                'note': 'F at each run\'s own would-be certification cycle k* (stop disabled), from the settled run; '
                        'path context only (rule ten refinement: path divergence, not stopping slack); not a result'}}


# ======================================================================================================================
#  evaluation
# ======================================================================================================================
def evaluate(args, data_root, out):
    started, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    head = git(data_root, 'rev-parse', 'HEAD').strip()
    lattice, _inst = D.build_lattice(data_root)
    pred_abs = os.path.join(data_root, PRED_REL)
    ck('P', 'predictions file sha256 == the recorded 8b4f381d (committed before any freeze)',
       D.sha256_file(pred_abs) == PRED_SHA, D.sha256_file(pred_abs))
    pred = D.load_json(pred_abs)
    tabs_abs = os.path.join(data_root, TABLES_REL)
    ck('P', 'tables v4 tables.json sha256 == 026cd620 (read only)', D.sha256_file(tabs_abs) == TABLES_SHA)
    tabs = D.load_json(tabs_abs)
    R_src = pred['derived_from_existing_data']['R_BAND_source']
    spc = os.path.join(data_root, R_src['R']['path'])
    spcj = D.load_json(spc)
    R = float(spcj['R'])
    BAND = float(spcj['pairs']['n7_minus_x0']['class_at_R']['expert_ruling_3_band']['band_eur'])
    ck('P', 'R and BAND re-read from their recorded source (sha256 as recorded): R 10,000, BAND 3,000',
       D.sha256_file(spc) == R_src['R']['sha256'] and R == 10000.0 and BAND == 3000.0, [R, BAND])
    roots, summaries = {}, {}
    for L, name in ROOTS.items():
        absr = os.path.join(data_root, REL, name)
        spec_path, sha, spec = D.load_phase_spec(absr)
        ck(f'{L}.A', f'{name}: the spec name carries its hash ({SPEC_SHA8[L]}); a fixed-plan spec',
           os.path.basename(spec_path) == f'phase_spec_{sha[:8]}.json' and sha[:8] == SPEC_SHA8[L] and F.is_fixed(spec))
        emb = dict(spec['predictions_recorded_before_run'])
        ck(f'{L}.A', f'{name}: spec t5fill.predictions_file sha256 == 8b4f381d; embedded predictions == the file '
                     f'(plus the embedding\'s source_file_sha256 == 8b4f381d)',
           spec['t5fill']['predictions_file']['sha256'] == PRED_SHA and emb.pop('source_file_sha256', None) == PRED_SHA
           and P.canonical_json(emb) == P.canonical_json(pred))
        drift0 = D.code_drift(spec)
        ck(f'{L}.A', f'{name}: no code drift against the spec code_sha256 (start)', not drift0, drift0)
        try:
            F.verify_fixed_at_launch(spec, data_root)
            b_ok, b_err = True, None
        except D.Refused as error:
            b_ok, b_err = False, error.reasons
        ck(f'{L}.B', f'{name}: the launch checks hold (cache root re-verified equal to the freeze; module clean)',
           b_ok, b_err)
        oracle = D.make_oracle(spec, lattice, None)
        cache = D.phase_cache(spec, oracle, data_root, lattice)
        env = D.LatticeEnv(lattice)
        state, records, chain, _states = D.phase_replay(absr, spec, sha, lattice, env, oracle, cache)
        state, last = F.fixed_step(state, records, env)
        rp, rm = os.path.join(absr, D.PHASE_RESULTS_FILE), os.path.join(absr, D.PHASE_RESULTS_MANIFEST)
        res = D.load_json(rp)
        fp = spec['phase'][F.FIXED_FIELD]
        ck(f'{L}.C', f'{name}: results manifest holds the results sha256',
           D.load_json(rm).get(D.PHASE_RESULTS_FILE) == D.sha256_file(rp))
        ck(f'{L}.C', f'{name}: the replayed chain plus one step: terminated, equal to the results state (byte-equal)',
           state['terminated'] and last['kind'] == 'terminated'
           and P.canonical_json(state) == P.canonical_json(res['state']))
        lr = D.load_json(D.launch_paths(absr, 1)[1]) if chain else {}
        act = lr.get('action') or {}
        ck(f'{L}.C', f'{name}: exactly one launch: a settled block of exactly the declared plans, in the declared order',
           len(chain) == 1 and res['n_launches'] == 1 and act.get('depth') == P.DEPTH_SETTLED
           and act.get('zs') == [p['z'] for p in fp['plans']] and len(lr.get('records') or []) == len(fp['plans']),
           {'n_launches': len(chain), 'action': act})
        ck(f'{L}.C', f'{name}: termination confirmation_complete',
           res['report']['termination']['reason'] == 'confirmation_complete', res['report']['termination'])
        rep = F.fixed_terminal_report(spec, state, records)
        ck(f'{L}.D', f'{name}: the report recomputed equals the results report (byte-equal)',
           P.canonical_json(rep) == P.canonical_json(res['report']))
        pin = F.fixed_prediction_inputs(spec, rep, absr, chain)
        ck(f'{L}.D', f'{name}: the prediction inputs recomputed equal the results prediction inputs (byte-equal)',
           P.canonical_json(pin) == P.canonical_json(res['prediction_inputs']))
        inst = {p['label']: p for p in spec['t5fill']['instances']['plans']}
        plans = {}
        for r in lr['records']:
            z = tuple(r['z'])
            lab = lattice.label(z)
            ed = os.path.join(absr, r['eval_dir'])
            files = D.read_eval_files(ed)
            s = D.map_record(files, P.DEPTH_SETTLED, spec['mapping'])
            ck(f'{L}.D', f'{name} {lab}: independent re-read map_record(files, settled) == the replayed summary',
               P.canonical_json(s) == P.canonical_json(records.get((z, P.DEPTH_SETTLED))))
            q = per_eval(data_root, ed, s, spec['mapping'], with_disk=True)
            pl = next(p for p in fp['plans'] if tuple(p['z']) == z)
            idn = q['identity']
            ck(f'{L}.I', f'{name} {lab}: eval key == spec settled key == oracle key; dir named key16; candidate key',
               idn['eval_key'] == pl['settled_eval_key'] == oracle.eval_key(z, P.DEPTH_SETTLED) == r['eval_key']
               and os.path.basename(ed).startswith(idn['eval_key'][:16]) and idn['candidate_key'] == pl['key']
               == lattice.key(z))
            ck(f'{L}.I', f'{name} {lab}: staged plan sha256 (record) == spec t5fill.instances == staged_plan_of(z)',
               idn['staged_plan_sha256'] == inst[lab]['staged_plan_sha256'] == jhash(D.staged_plan_of(lattice, z)),
               [idn['staged_plan_sha256'], inst[lab]['staged_plan_sha256']])
            ck(f'{L}.I', f'{name} {lab}: record sha256 == launch record; price level {LEVEL[L]}; TV in objective',
               idn['evaluation_record_sha256'] == r['record_sha256'] and idn['flex_price_multiplier'] == LEVEL[L]
               and idn['s56_terminal_value_in_objective'] is True)
            ck(f'{L}.I', f'{name} {lab}: I == the spec investment cost; F identity residual within 1e-6 EUR',
               s.get('I') == pl['investment_cost_eur'] and q['costs']['identity_residual_F_minus_I_plus_gross_minus_TV']
               is not None and abs(q['costs']['identity_residual_F_minus_I_plus_gross_minus_TV']) <= 1e-6,
               q['costs']['identity_residual_F_minus_I_plus_gross_minus_TV'])
            cv = q['convergence']
            ck(f'{L}.K', f'{name} {lab}: objective_change_abs == |F(K) - F(K-1)| (1e-6 EUR); ratio == row ratio',
               D._fin(cv['terminal_step_eur']) and D._fin(cv['terminal_step_F_series_eur'])
               and abs(cv['terminal_step_eur'] - cv['terminal_step_F_series_eur']) <= 1e-6
               and abs(cv['terminal_step_to_threshold_ratio'] - cv['objective_change_ratio_row_K'])
               <= 1e-12 * max(1.0, abs(cv['objective_change_ratio_row_K'])))
            tc = q['trajectory_capture']
            ck(f'{L}.K', f'{name} {lab}: per-cycle trajectory captured for cycles 1..300 (record, response, AA, duals)',
               tc['per_cycle_record_cycles_1_to_K'] and tc['per_cycle_response_n_lines'] == 300
               and tc['aa_per_cycle_n_rows'] == 300 and tc['interface_dual_cycle_lines'] == 300, tc)
            ck(f'{L}.K', f'{name} {lab}: ESSO event file lines == the summary count',
               q['failures']['esso_recovery_events_lines'] == q['failures']['n_esso_recovery_events_summary'])
            ck(f'{L}.K', f'{name} {lab}: five limits recomputed from values == the summary gates',
               all(q['limits'][g]['pass'] == (s.get('gates') or {}).get(g) for g in
                   ('status_ok_and_guards_exact', 'interface_p_ceiling_12p5kw', 'esso_slack_gate',
                    'network_closure_slack_le_tau_cl', 'd1_efficiency_equality')))
            row = next(x for x in rep['rows'] if x['label'] == lab)
            q.update({'label': lab, 'root': name, 'level_old': LEVEL[L], 'level_new': LABEL_NEW[L],
                      'launch_record_eval_dir': r['eval_dir'], 'summary': s,
                      'report_row': {k: row.get(k) for k in ('dF_set', 'class_settled', 'class_dF_band', 'V_pair',
                                                             'A_sum', 'is_reference')},
                      'M_items': settled_ok_items(q, s)})
            plans[lab] = q
            summaries[(L, lab)] = {'label': lab, 'summary': s, 'q': q, 'where': f'{name} launch 1'}
        roots[L] = {'root': os.path.relpath(absr, data_root), 'phase_spec': os.path.basename(spec_path),
                    'phase_spec_sha256': sha, 'phase_id': spec['phase_id'], 'spec_git_head': spec['git_head'],
                    'results_sha256': D.sha256_file(rp),
                    'phase_state_sha256': D.sha256_file(os.path.join(absr, 'phase_state.json')),
                    'launch_001_record_sha256': D.sha256_file(D.launch_paths(absr, 1)[1]),
                    'launch_001_manifest_sha256': D.sha256_file(D.launch_paths(absr, 1)[2]),
                    'price_level_old': LEVEL[L], 'price_label_new': LABEL_NEW[L],
                    'reference': rep['reference'], 'termination': rep['termination'], 'pairs_in_results': rep['pairs'],
                    'summary_in_results': rep['summary'], 'hours': res['hours'], 'projection': pin['projection'],
                    'launch_stdout_bytes': os.path.getsize(os.path.join(absr, 'launch_001_stdout.log')),
                    'launch_stderr_bytes': os.path.getsize(os.path.join(absr, 'launch_001_stderr.log')),
                    'root_kib': du_k(absr), 'plans': plans, 'spec': spec, 'oracle': oracle, 'records': records}
        ck(f'{L}.C', f'{name}: launch stderr log empty', roots[L]['launch_stderr_bytes'] == 0)
        drift1 = D.code_drift(spec)
        ck(f'{L}.A', f'{name}: no code drift at the end of the root evaluation', not drift1, drift1)
    # ---- comparators -------------------------------------------------------------------------------------------------
    specA, specB = roots['A']['spec'], roots['B']['spec']
    s600_abs = os.path.join(data_root, SPEC_600)
    s600 = D.load_json(s600_abs)
    orc600 = D.HarnessOracle(s600, lattice, lock_path=None)
    comps = {}
    for cid, L, lab, k16, how in COMPARATORS:
        spec = roots[L]['spec']
        orc = roots[L]['oracle']
        if how == 'spec_comparator':
            c = spec['t5fill']['comparator']
            decl = {'eval_dir': c['eval_dir'], 'eval_key': c['eval_key'], 'record_sha256': c['evaluation_record_sha256'],
                    'z': list(lattice.x0()), 'declared_in': f"{roots[L]['phase_spec']} t5fill.comparator",
                    'declared_F': c['F_set']}
        elif how == 'spec_cache':
            e = [e for src in spec['cache_sources'] for e in src['entries'] if os.path.basename(
                e['eval_dir']).startswith(k16) and e['depth'] == P.DEPTH_SETTLED]
            ck('CMP', f'{cid}: exactly one settled entry in the {roots[L]["phase_spec"]} cache index', len(e) == 1)
            e = e[0]
            decl = {'eval_dir': e['eval_dir'], 'eval_key': e['eval_key'], 'record_sha256': e['record_sha256'],
                    'z': e['z'], 'declared_in': f"{roots[L]['phase_spec']} cache_sources", 'declared_F': None}
        else:
            e = [e for src in s600['cache_sources'] for e in src['entries'] if os.path.basename(
                e['eval_dir']).startswith(k16) and e['depth'] == P.DEPTH_SETTLED]
            ck('CMP', f'{cid}: exactly one settled entry in the phase_spec_600bbceb cache index', len(e) == 1)
            e = e[0]
            decl = {'eval_dir': e['eval_dir'], 'eval_key': e['eval_key'], 'record_sha256': e['record_sha256'],
                    'z': e['z'], 'declared_in': 'phase2x_ev_v3/phase_spec_600bbceb.json cache_sources',
                    'declared_F': None, 'spec_600bbceb_sha256': D.sha256_file(s600_abs)}
        ed = os.path.join(data_root, decl['eval_dir'])
        recp = os.path.join(ed, 'evaluation_record.json')
        z = tuple(decl['z'])
        rec_now = D.load_json(recp)
        keys = {'declared': decl['eval_key'], 'record': rec_now.get('eval_key'),
                'oracle_of_this_order_spec': orc.eval_key(z, P.DEPTH_SETTLED)}
        if how == 'spec_600_cache':
            keys['oracle_of_600bbceb'] = orc600.eval_key(z, P.DEPTH_SETTLED)
        ok_id = (D.sha256_file(recp) == decl['record_sha256'] and len(set(keys.values())) == 1
                 and os.path.basename(ed).startswith(decl['eval_key'][:16]) and lattice.label(z) == lab
                 and rec_now.get('candidate_key') == lattice.key(z))
        ck('CMP', f'{cid} ({lab} @{LEVEL[L]}): re-verified BEFORE reading: record sha256 == declared, eval key == '
                  f'declared == recomputed, dir named key16, candidate key', ok_id,
           {'sha_now': D.sha256_file(recp), 'declared': decl['record_sha256'], 'keys': keys})
        if not ok_id:
            continue
        s = D.map_record(D.read_eval_files(ed), P.DEPTH_SETTLED, spec['mapping'])
        q = per_eval(data_root, ed, s, spec['mapping'], with_disk=False)
        if decl['declared_F'] is not None:
            ck('CMP', f'{cid}: F_set == the declared F_set (bitwise)', s['F'] == decl['declared_F'],
               [s['F'], decl['declared_F']])
        cell = f'T1.F.{LEVEL[L]}.{lab}'
        tc = tabs['cells'].get(cell) or {}
        ck('CMP', f'{cid}: F_set == tables v4 {cell} (bitwise) and the cell reads this eval dir',
           tc.get('value') == s['F'] and tc.get('eval_dir') == decl['eval_dir'], [s['F'], tc.get('value'),
                                                                                    tc.get('eval_dir')])
        if cid == 'x0_1.0':
            ck('CMP', 'x0_1.0: F_set == the t5fill_1x_v1 results reference F_set (the cache-served record)',
               s['F'] == roots['A']['reference']['F_set'])
        if cid == 'n5_p1_2.0':
            dd = pred['derived_from_existing_data']['settled_2x_n5_y2030_p1_e4']
            ck('CMP', 'n5_p1_2.0: == predictions file settled_2x_n5_y2030_p1_e4 (eval key, record sha256, F bitwise)',
               dd['eval_key'] == decl['eval_key'] and dd['evaluation_record_sha256'] == decl['record_sha256']
               and dd['F_set'] == s['F'])
        tracked = bool(git(data_root, 'ls-files', recp).strip())
        clean = not git(data_root, 'status', '--porcelain', '--untracked-files=no', '--', ed).strip()
        ck('CMP', f'{cid}: the comparator eval dir is tracked and clean (unchanged since commit)', tracked and clean)
        q.update({'label': lab, 'role': cid, 'level_old': LEVEL[L], 'declared': decl, 'keys': keys, 'summary': s,
                  'M_items': settled_ok_items(q, s)})
        comps[cid] = q
        summaries[('C', cid)] = {'label': lab, 'summary': s, 'q': q,
                                 'where': f"{decl['eval_dir'].split('/')[4]} ({decl['declared_in']})"}
    # ---- comparisons -------------------------------------------------------------------------------------------------
    A, B = (lambda lab: summaries[('A', lab)]), (lambda lab: summaries[('B', lab)])
    Cm = (lambda cid: summaries[('C', cid)])
    cmp_list = [
        compare('A.n5_p1-x0', A(C1), Cm('x0_1.0'), R, BAND, 1.0, 'n5_y2030_p1_e4 - x0 at 0.5x'),
        compare('A.n5_p1.25-x0', A(C125), Cm('x0_1.0'), R, BAND, 1.0, 'n5_y2030_p1.25_e4 - x0 at 0.5x'),
        compare('A.n9-x0', A(N9), Cm('x0_1.0'), R, BAND, 1.0, 'n9_y2030_p1_e4 - x0 at 0.5x'),
        compare('A.n5_p1.25-n5_p1', A(C125), A(C1), R, BAND, 1.0, 'n5_y2030_p1.25_e4 - n5_y2030_p1_e4 at 0.5x'),
        compare('A.n9-n5_p1', A(N9), A(C1), R, BAND, 1.0, 'n9_y2030_p1_e4 - n5_y2030_p1_e4 at 0.5x'),
        compare('A.n5_p1-unit', A(C1), Cm('unit_1.0'), R, BAND, 1.0,
                'n5_y2030_p1_e4 - reference unit n7_y2025_p0.25_e1 at 0.5x (A3)'),
        compare('A.unit-x0', Cm('unit_1.0'), Cm('x0_1.0'), R, BAND, 1.0,
                'reference unit - x0 at 0.5x (A3 threshold operand; = tables v4 T1.dF.1.0.unit)'),
        compare('B.n9-x0', B(N9), Cm('x0_2.0'), R, BAND, 2.0, 'n9_y2030_p1_e4 - x0 at 1x'),
        compare('B.n9-n5_p1', B(N9), Cm('n5_p1_2.0'), R, BAND, 2.0, 'n9_y2030_p1_e4 - n5_y2030_p1_e4 at 1x'),
        compare('B.n9-n5_p1.25', B(N9), Cm('n5_p1.25_2.0'), R, BAND, 2.0, 'n9_y2030_p1_e4 - n5_y2030_p1.25_e4 at 1x'),
        compare('B.n5_p1.25-n5_p1', Cm('n5_p1.25_2.0'), Cm('n5_p1_2.0'), R, BAND, 2.0,
                'n5_y2030_p1.25_e4 - n5_y2030_p1_e4 at 1x (existing pair; = tables v4 T1.n.2.0.p125_minus_p1, '
                're-read for context only)'),
        compare('B.n5_p1-x0', Cm('n5_p1_2.0'), Cm('x0_2.0'), R, BAND, 2.0,
                'n5_y2030_p1_e4 - x0 at 1x (existing; = tables v4 T1.dF.2.0.n5_y2030_p1_e4, context only)'),
    ]
    cmp_ = {c['id']: c for c in cmp_list}
    # consistency with the results reports and tables v4 (no recomputation of a published cell: equality only)
    repA = {r['label']: r for r in roots['A']['plans'].values()}
    for lab, cid in ((C1, 'A.n5_p1-x0'), (C125, 'A.n5_p1.25-x0'), (N9, 'A.n9-x0')):
        rr = repA[lab]['report_row']
        ck('CMP', f'{cid}: dF == the t5fill_1x_v1 results row dF_set (bitwise) and class == the row class_settled',
           cmp_[cid]['dF'] == rr['dF_set'] and cmp_[cid]['class_settled_frozen'] == rr['class_settled'])
    pa = {(p['x'], p['ref']): p for p in roots['A']['pairs_in_results']}
    for cid, x, y in (('A.n5_p1.25-n5_p1', C125, C1), ('A.n9-n5_p1', N9, C1)):
        p = pa.get((y, x))
        ck('CMP', f'{cid}: dF == - (results pair {y} vs {x}).dF_set (bitwise), V_pair equal',
           p is not None and cmp_[cid]['dF'] == -p['dF_set'] and cmp_[cid]['V_pair'] == p['V_pair'])
    for cid, cell in (('A.unit-x0', 'T1.dF.1.0.n7_y2025_p0.25_e1'), ('B.n5_p1.25-n5_p1', 'T1.n.2.0.p125_minus_p1'),
                      ('B.n5_p1-x0', 'T1.dF.2.0.n5_y2030_p1_e4')):
        ck('CMP', f'{cid}: == tables v4 {cell} (bitwise; context only, not recomputed for publication)',
           cmp_[cid]['dF'] == tabs['cells'][cell]['value'], [cmp_[cid]['dF'], tabs['cells'][cell]['value']])
    # ---- predictions -------------------------------------------------------------------------------------------------
    pr = pred['predictions']
    V = {}
    per_m = {f"{roots[L]['root'].split('/')[-1]} {lab}": q['M_items'] for L in ROOTS for lab, q in
             roots[L]['plans'].items()}
    per_mc = {cid: q['M_items'] for cid, q in comps.items()}
    V['M'] = {'statement': pr['M']['statement'], 'type': pr['M']['type'],
              'per_evaluation': per_m, 'comparators_same_items': per_mc,
              'held': len(per_m) == 4 and all(all(v.values()) for v in per_m.values()),
              'comparators_all_items_true': all(all(v.values()) for v in per_mc.values()),
              'recovered_network_events': {k: q['failures']['network_failure_classes']
                                           for k, q in [(f"{L} {lab}", q) for L in ROOTS
                                                        for lab, q in roots[L]['plans'].items()]},
              'threshold': pr['M']['threshold']}
    a1 = {lab: {'dF': cmp_[c]['dF'], 'report_class': cmp_[c]['report_class'],
                'class_settled_frozen': cmp_[c]['class_settled_frozen'], 'V_pair': cmp_[c]['V_pair']}
          for lab, c in ((C1, 'A.n5_p1-x0'), (C125, 'A.n5_p1.25-x0'), (N9, 'A.n9-x0'))}
    V['A1'] = {'statement': pr['A1']['statement'], 'type': pr['A1']['type'], 'per_plan': a1,
               'threshold': 'report_class == worse (dF > R + BAND = 13,000 EUR)',
               'held': all(v['report_class'] == 'worse' for v in a1.values())}
    d = cmp_['A.n5_p1-x0']['dF']
    t = pr['A2']['threshold']
    V['A2'] = {'statement': pr['A2']['statement'], 'type': pr['A2']['type'], 'value': d,
               'threshold': [t['dF_min_eur'], t['dF_max_eur']], 'held': t['dF_min_eur'] <= d <= t['dF_max_eur']}
    thr = pr['A3']['threshold']['dF_above_eur']
    V['A3'] = {'statement': pr['A3']['statement'], 'type': pr['A3']['type'], 'value': d, 'threshold_above': thr,
               'unit_dF_recomputed_from_records': cmp_['A.unit-x0']['dF'],
               'threshold_equals_unit_dF_recomputed': thr == cmp_['A.unit-x0']['dF'],
               'n5_minus_unit_dF': cmp_['A.n5_p1-unit']['dF'], 'held': d > thr}
    for pid, cid in (('A4', 'A.n5_p1.25-n5_p1'), ('A5', 'A.n9-n5_p1')):
        t = pr[pid]['threshold']
        v = cmp_[cid]['dF']
        V[pid] = {'statement': pr[pid]['statement'], 'type': pr[pid]['type'], 'value': v,
                  'threshold': [t['d_min_eur'], t['d_max_eur']], 'held': t['d_min_eur'] <= v <= t['d_max_eur'],
                  'V_pair': cmp_[cid]['V_pair'], 'class_settled_frozen': cmp_[cid]['class_settled_frozen'],
                  'report_class': cmp_[cid]['report_class']}
    c = cmp_['B.n9-x0']
    V['B1'] = {'statement': pr['B1']['statement'], 'type': pr['B1']['type'], 'value': c['dF'],
               'report_class': c['report_class'], 'class_settled_frozen': c['class_settled_frozen'],
               'V_pair': c['V_pair'], 'threshold': 'report_class == improver (dF < -(R + BAND) = -13,000 EUR)',
               'held': c['report_class'] == 'improver'}
    t = pr['B2']['threshold']
    V['B2'] = {'statement': pr['B2']['statement'], 'type': pr['B2']['type'], 'value': c['dF'],
               'threshold': [t['dF_min_eur'], t['dF_max_eur']], 'held': t['dF_min_eur'] <= c['dF'] <= t['dF_max_eur']}
    c3 = cmp_['B.n9-n5_p1']
    t = pr['B3']['threshold']
    ck('P', 'B3 operand: the n5 @2.0 F re-read == the predictions file n5_settled_2x_F_eur (bitwise)',
       Cm('n5_p1_2.0')['summary']['F'] == t['n5_settled_2x_F_eur'])
    V['B3-interval'] = {'statement': pr['B3']['statement'], 'type': 'margin (B3 reading 1, Planner ruling 3)',
                        'value': c3['dF'], 'threshold': [t['d_min_eur'], t['d_max_eur']],
                        'held': t['d_min_eur'] <= c3['dF'] <= t['d_max_eur']}
    V['B3-ranking'] = {'statement': pr['B3']['statement'], 'type': 'ranking (B3 reading 2, Planner ruling 3)',
                       'value': c3['dF'], 'report_class': c3['report_class'],
                       'report_class_reason': c3['report_class_reason'],
                       'class_settled_frozen': c3['class_settled_frozen'], 'V_pair': c3['V_pair'],
                       'stays_lowest_numerically': c3['dF'] > 0,
                       'threshold': 'held iff report_class(d) == worse (d > R + BAND = 13,000 EUR); else contrary '
                                    '(n9 within the 3 kEUR band of R, below R, or better) -> manuscript review',
                       'contrary': c3['report_class'] != 'worse', 'held': c3['report_class'] == 'worse',
                       'n9_minus_n5_p1.25': {'dF': cmp_['B.n9-n5_p1.25']['dF'],
                                             'report_class': cmp_['B.n9-n5_p1.25']['report_class'],
                                             'class_settled_frozen': cmp_['B.n9-n5_p1.25']['class_settled_frozen']}}
    # T
    qlog = os.path.join(data_root, QUEUE_LOG)
    qtext = open(qlog).read()
    free = [int(m) for m in re.findall(r'disk free (\d+) GiB', qtext)]
    wA, wB = roots['A']['projection']['launch_walls_h'], roots['B']['projection']['launch_walls_h']
    t = pr['T']['threshold']
    disk = {f"{L} {lab}": q['disk'] for L in ROOTS for lab, q in roots[L]['plans'].items()}
    cap = t['written_gib_per_evaluation_max']
    V['T'] = {'statement': pr['T']['statement'], 'type': pr['T']['type'], 'launch_walls_h': {'A': wA, 'B': wB},
              'wall_A_within': len(wA) == 1 and t['wall_h_A'][0] <= wA[0] <= t['wall_h_A'][1],
              'wall_B_within': len(wB) == 1 and t['wall_h_B'][0] <= wB[0] <= t['wall_h_B'][1],
              'written_gib_per_evaluation': {k: v['written_gib'] for k, v in disk.items()},
              'written_within': all(v['written_gib'] <= cap for v in disk.values()),
              'queue_free_disk_gib_before_steps': free, 'free_disk_gib_stated': t['free_disk_gib_stated'],
              'threshold': t}
    V['T']['held'] = V['T']['wall_A_within'] and V['T']['wall_B_within'] and V['T']['written_within']
    for k in V:
        V[k]['evaluated_as'] = pr[k.split('-')[0]]['evaluated_as']
    ck('E', 'every prediction id of the predictions file evaluated (B3 twice)',
       {k.split('-')[0] for k in V} == set(pr), sorted({k.split('-')[0] for k in V} ^ set(pr)))
    # ---- tables v4 fit -----------------------------------------------------------------------------------------------
    cells = tabs['cells']
    new = {'T1.dF.1.0.n5_y2030_p1_e4': cmp_['A.n5_p1-x0'], 'T1.dF.1.0.n5_y2030_p1.25_e4': cmp_['A.n5_p1.25-x0'],
           'T1.dF.1.0.n9_y2030_p1_e4': cmp_['A.n9-x0'], 'T1.dF.2.0.n9_y2030_p1_e4': cmp_['B.n9-x0']}
    nulls = pred['derived_from_existing_data']['tables_v4']['null_cells_this_order_fills']
    fit = {'null_cells_before': {k: {'value': cells[k]['value'], 'reason': cells[k].get('reason')} for k in nulls},
           'new_cells': {}, 'x0_cells_used': {}, 'best_per_level_after': {}, 'checks': {}}
    ck('FIT', 'the four cells this order fills are null in tables v4 (value None)',
       sorted(new) == sorted(nulls) and all(cells[k]['value'] is None for k in nulls))
    for k, c in new.items():
        lev = '1.0' if '.1.0.' in k else '2.0'
        x0c = cells[f'T1.F.{lev}.x0']
        fit['x0_cells_used'][lev] = {'cell': f'T1.F.{lev}.x0', 'value': x0c['value'], 'eval_dir': x0c['eval_dir']}
        same_x0 = x0c['value'] == c['y']['F'] and x0c['eval_dir'] == c['y']['eval_dir']
        fit['new_cells'][k] = {'F_cell_value': c['x']['F'], 'dF': c['dF'], 'report_class': c['report_class'],
                               'class_settled_frozen': c['class_settled_frozen'], 'V_pair': c['V_pair'],
                               'x0_operand_is_the_existing_T1_x0_cell': same_x0,
                               'reporting_class_equals_frozen_class': c['report_class'] == c['class_settled_frozen'],
                               'record': c['x']}
        ck('FIT', f'{k}: computed against the existing x0 cell (same record, bitwise F)', same_x0)
    best_changes = {}
    for lev, adds in (('1.0', {C1: cmp_['A.n5_p1-x0']['x']['F'], C125: cmp_['A.n5_p1.25-x0']['x']['F'],
                               N9: cmp_['A.n9-x0']['x']['F']}),
                      ('2.0', {N9: cmp_['B.n9-x0']['x']['F']})):
        exist = {k.split(f'T1.F.{lev}.')[1]: v['value'] for k, v in cells.items() if k.startswith(f'T1.F.{lev}.')}
        allv = dict(exist, **adds)
        amin = min(allv, key=lambda lab: allv[lab])
        order = sorted(allv, key=lambda lab: allv[lab])
        fit['best_per_level_after'][lev] = {'existing_F_cells': exist, 'added': adds, 'argmin_after': amin,
                                            'order_after': order, 'T1.best': cells[f'T1.best.{lev}']['value']}
        best_changes[lev] = amin != cells[f'T1.best.{lev}']['value']
        ck('FIT', f'T1.best.{lev} ({cells[f"T1.best.{lev}"]["value"]}) is still the argmin with the new cells added',
           not best_changes[lev], {'argmin': amin})
    fit['checks']['headline_best_1.0_is_x0_and_best_2.0_is_storage_unchanged'] = (
        fit['best_per_level_after']['1.0']['argmin_after'] == X0 and fit['best_per_level_after']['2.0']['argmin_after']
        != X0)
    fit['checks']['no_existing_cell_value_changes'] = 'by construction: the new values are four new cells and their ' \
                                                      'classes; existing F cells are the same records (bitwise)'
    fit['would_add_beyond_the_four'] = {
        'T1.n.2.0.n9_minus_p1 (new, not in v4)': {'dF': cmp_['B.n9-n5_p1']['dF'],
                                                  'report_class': cmp_['B.n9-n5_p1']['report_class'],
                                                  'class_settled_frozen': cmp_['B.n9-n5_p1']['class_settled_frozen']},
        'text': ['T1 footnote "cells without one: ..." (cells lacking a frozen classifier record) lists cells; four '
                 'new cells would carry one from this evaluation',
                 'T1 "—" footnote and the four "not ordered" reasons no longer apply to these cells',
                 'T2 / T1 text "the two form one indistinguishable set" at 2x: see claims (n9 at 1x)']}
    ck('FIT', 'the T1 headline check (best 1.0 = x0, best 1.5 = x0, best 2.0 = storage) still holds with the new cells',
       fit['checks']['headline_best_1.0_is_x0_and_best_2.0_is_storage_unchanged'] and cells['T1.best.1.5']['value'] == X0)
    # ---- published claims --------------------------------------------------------------------------------------------
    set2 = {'n9-n5_p1': cmp_['B.n9-n5_p1'], 'n9-n5_p1.25': cmp_['B.n9-n5_p1.25']}
    claims = {
        'no storage is best at the source prices (0.5x)': {
            'evaluated': 'every plan with a settled 0.5x record (unit, n5 p1, n5 p1.25, n9) vs x0: report_class',
            'per_plan': {lab: cmp_[c]['report_class'] for lab, c in ((UNIT, 'A.unit-x0'), (C1, 'A.n5_p1-x0'),
                                                                     (C125, 'A.n5_p1.25-x0'), (N9, 'A.n9-x0'))},
            'supported': all(cmp_[c]['report_class'] == 'worse' for c in ('A.unit-x0', 'A.n5_p1-x0', 'A.n5_p1.25-x0',
                                                                          'A.n9-x0'))},
        'storage enters between 0.75x and 1x': {
            'evaluated': 'at 0.5x no evaluated storage plan beats x0 (all worse, resolved); at 1x n9 beats x0 '
                         '(resolved) beside the published n5 p1 / p1.25',
            'at_0.5x_all_worse': all(cmp_[c]['report_class'] == 'worse' for c in ('A.n5_p1-x0', 'A.n5_p1.25-x0',
                                                                                  'A.n9-x0')),
            'at_1x_n9_improver': cmp_['B.n9-x0']['report_class'] == 'improver',
            'supported': None,
            'note': 'the 0.75x cells are not re-evaluated here; no new value contradicts the bracket'},
        'the selected plan {n5 p1_e4, n5 p1.25_e4} is the lowest at 1x, one indistinguishable set': {
            'n5_p1_numerically_lowest_at_1x_with_n9_added': fit['best_per_level_after']['2.0']['argmin_after'] == C1,
            'n9_vs_set': {k: {'dF': v['dF'], 'report_class': v['report_class'], 'reason': v['report_class_reason'],
                              'class_settled_frozen': v['class_settled_frozen'], 'V_pair': v['V_pair']}
                          for k, v in set2.items()},
            'n9_joins_the_indistinguishable_set_under_the_reporting_rule': all(
                v['report_class'] == 'unresolved' for v in set2.values()),
            'note': 'reporting rule: a pair is indistinguishable when report_class == unresolved (|dF| < R or within '
                    'the 3 kEUR band of R); the frozen classifier P.classify_settled is reported beside. Not resolved '
                    'here: for manuscript review'},
    }
    claims['storage enters between 0.75x and 1x']['supported'] = (
        claims['storage enters between 0.75x and 1x']['at_0.5x_all_worse']
        and claims['storage enters between 0.75x and 1x']['at_1x_n9_improver'])
    # ---- resources ---------------------------------------------------------------------------------------------------
    df = subprocess.run(['df', '-k', data_root], capture_output=True, text=True).stdout
    p56 = os.path.join(data_root, P56A)
    wd_all = sorted(glob.glob(os.path.join(p56, 'p515s44_s56t5fill_*')))
    resources = {'per_launch': {L: {'wall_h': roots[L]['projection']['launch_walls_h'],
                                    'peak_child_rss_gib': roots[L]['projection']['peak_child_rss_gib'],
                                    'root_kib': roots[L]['root_kib'], 'hours': roots[L]['hours']} for L in ROOTS},
                 'queue_log': {'path': QUEUE_LOG, 'sha256': D.sha256_file(qlog), 'text': qtext},
                 'p56a_working_dirs_kib': {os.path.basename(p): du_k(p) for p in wd_all},
                 'df_k_now': df}
    ck('RES', 'P56A working dirs: exactly 4 run + 4 precheck for the two phase ids', len(wd_all) == 8,
       [os.path.basename(p) for p in wd_all])
    # ---- guards and payload ------------------------------------------------------------------------------------------
    for L in ROOTS:
        for k in ('spec', 'oracle', 'records'):
            roots[L].pop(k)
    gf, gm = GUARD.verify(0), MT.GUARD.verify(0)
    ck('guards', 'SolveProfileGuard(permitted=()) verify(0) == [] (this evaluation and the imported tables module)',
       not gf and not gm, [gf, gm])
    ck('guards', 'pickle load/loads 0', PICKLE_COUNTS == {'load': 0, 'loads': 0} and
       MT.PICKLE_COUNTS == {'load': 0, 'loads': 0}, [PICKLE_COUNTS, MT.PICKLE_COUNTS])
    ck('guards', 'child processes spawned: only git / du / df', all(s in ALLOWED_PROGRAMS for s in SPAWNS),
       sorted(set(SPAWNS)))
    payload = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
               'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
               'wall_s': time.time() - t0, 'interpreter': sys.executable, 'python': platform.python_version(),
               'git_head': head, 'formulas': __doc__,
               'objective_convention': 'F = I(x) + gross_operational_cost - TV credit (convention (i), TV in the '
                                       'objective), EUR of total discounted planning cost, discount rate 2 %, oracle '
                                       'mapping v2; dF(x - y) = F(x) - F(y), same price level, settled at K = 300',
               'price_labels': 'old record level 1.0 = new 0.5x; old 2.0 = new 1x (record identifiers keep the old '
                               'levels)',
               'R': R, 'BAND': BAND, 'predictions_file': {'path': PRED_REL, 'sha256': PRED_SHA},
               'tables_v4': {'path': TABLES_REL, 'sha256': TABLES_SHA},
               'roots': roots, 'comparators': comps, 'comparisons': cmp_list, 'verdicts': V, 'tables_v4_fit': fit,
               'claims': claims, 'resources': resources,
               'code_sha256_now': D.code_hashes(),
               'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) before any repository '
                              'import, verify(0); the imported tables module\'s guard verify(0)); pickle blocked (0); '
                              'child processes limited to git / du / df; nothing written outside --out',
               'guards': {'counts': dict(GUARD.counts), 'verify_0': gf, 'tables_module_verify_0': gm,
                          'pickle': dict(PICKLE_COUNTS), 'spawned_programs': sorted(set(SPAWNS)),
                          'n_spawns': len(SPAWNS)},
               'checks': CHECKS, 'failed_checks': [f"[{c['part']}] {c['check']}" for c in CHECKS if not c['ok']],
               'all_checks_ok': all(c['ok'] for c in CHECKS)}
    os.makedirs(out)
    rsha = D.write_once_json(os.path.join(out, 't5fill_eval.json'), payload)
    for L in ROOTS:
        for lab, q in roots[L]['plans'].items():
            cv = q['convergence']
            log(f"{ROOTS[L]} {lab}: {q['status_settled']} F {q['costs']['F']} I {q['costs']['I']} gross "
                f"{q['costs']['gross_K']} TV {q['costs']['TV_K']} nu {q['terms']['nu_S_10cycle_range']} Pi "
                f"{q['terms']['Pi_PR']} A {q['terms']['A']} G {q['terms']['G']} k* {cv['k_star']} step/thr "
                f"{cv['terminal_step_eur']}/{cv['threshold_eur']} = {cv['terminal_step_to_threshold_ratio']}; "
                f"network {q['failures']['network_failure_classes']}; disk {q['disk']['written_gib']:.3f} GiB")
    for c in cmp_list:
        log(f"{c['id']}: dF {c['dF']} V_pair {c['V_pair']} frozen {c['class_settled_frozen']} report "
            f"{c['report_class']} ({c['report_class_reason']})")
    for k, v in V.items():
        log(f"{k}: held {v.get('held')}" + (f" value {v['value']}" if 'value' in v else ''))
    log(f"claims: {json.dumps({k: v.get('supported', v.get('n9_joins_the_indistinguishable_set_under_the_reporting_rule')) for k, v in claims.items()})}")
    log(f"checks {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} ok; record sha256 {rsha}")
    if not payload['all_checks_ok']:
        return 3
    return 0 if V['M']['held'] else 5


# ======================================================================================================================
#  manifest (the run-1 eval manifest precedent: p515_s56_run1_eval_manifest_v1)
# ======================================================================================================================
def manifest(args, data_root, out):
    import p515_s56_ev_harness_tests as T  # committed_by_rule (the S56 selection rule); installs its own guard
    rel_out = os.path.relpath(out, data_root)
    target = os.path.join(data_root, f'{rel_out}_manifest_sha256.json')
    if os.path.exists(target):
        log(f'REFUSE: {target} exists (write-once)')
        return 2
    if not os.path.isfile(os.path.join(out, 't5fill_eval.json')):
        log('REFUSE: the evaluation has not been written')
        return 2
    tracked = set(git(data_root, 'ls-files', REL).split('\n'))

    def walk(rel_dir):
        res = []
        for r, dirs, files in os.walk(os.path.join(data_root, rel_dir)):
            dirs.sort()
            for n in sorted(files):
                res.append(os.path.relpath(os.path.join(r, n), data_root))
        return res

    ev = {}
    for rel in walk(rel_out) + [f'{rel_out}_stdout.log', f'{rel_out}_stderr.log']:
        p = os.path.join(data_root, rel)
        ev[rel] = {'sha256': D.sha256_file(p), 'bytes': os.path.getsize(p), 'committed': True}
    bases = {}
    for L, name in ROOTS.items():
        base, nb, ncr = {}, 0, 0
        for rel in walk(os.path.join(REL, name)):
            p = os.path.join(data_root, rel)
            s = os.path.getsize(p)
            r = T.committed_by_rule(rel, s)
            base[rel] = {'sha256': D.sha256_file(p), 'bytes': s, 'tracked': rel in tracked, 'committed_by_s56_rule': r}
            nb += s
            ncr += int(r)
        bases[os.path.join(REL, name)] = {
            'files': base, 'totals': {'files': len(base), 'bytes': nb, 'would_commit_by_s56_rule': ncr,
                                      'bytes_by_rule': sum(v['bytes'] for v in base.values()
                                                           if v['committed_by_s56_rule']),
                                      'tracked': sum(1 for v in base.values() if v['tracked'])}}
    extra = {}
    for rel in (QUEUE_LOG, PRED_REL):
        p = os.path.join(data_root, rel)
        extra[rel] = {'sha256': D.sha256_file(p), 'bytes': os.path.getsize(p), 'tracked': rel in tracked,
                      'committed': True}
    head = git(data_root, 'rev-parse', 'HEAD').strip()
    obj = {'schema': 'p515_s56_t5fill_eval_manifest_v1', 'utc': datetime.now(timezone.utc).isoformat(),
           'git_head': head, 'script': SCRIPT, 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
           'evaluation': rel_out, 'evaluation_files': ev, 'evidence_base': bases, 'other_files': extra,
           'selection_rule': {'function': 'p515_s56_ev_harness_tests.committed_by_rule',
                              'excluded_parts': list(T.COMMIT_EXCLUDED_PARTS),
                              'excluded_suffixes': list(T.COMMIT_EXCLUDED_SUFFIXES), 'max_bytes': T.COMMIT_MAX_BYTES},
           'note': 'evaluation files are committed with this manifest; evidence-base files are recorded by sha256 '
                   '(tracked = already in git; committed_by_s56_rule = the S56 selection rule, the run-1 precedent: '
                   'those files are committed with the report, every other file is recorded here by sha256 only); '
                   'the P56A working dirs (gitignored) are recorded by du in t5fill_eval.json, not hashed'}
    gf = GUARD.verify(0)
    if gf or T.GUARD.verify(0) or PICKLE_COUNTS != {'load': 0, 'loads': 0} or \
            any(s not in ALLOWED_PROGRAMS for s in SPAWNS):
        log(f'FAIL: guards {gf} {T.GUARD.verify(0)} pickle {PICKLE_COUNTS} spawns {sorted(set(SPAWNS))}')
        return 3
    obj['guards'] = {'verify_0': gf, 'pickle': dict(PICKLE_COUNTS), 'spawned_programs': sorted(set(SPAWNS))}
    with open(target, 'x') as handle:
        json.dump(obj, handle, indent=1, sort_keys=True)
    for k, v in bases.items():
        log(f"{k}: {v['totals']}")
    log(f'{len(ev)} evaluation files; manifest {os.path.relpath(target, data_root)} {D.sha256_file(target)}')
    log('guards verify(0) ok; pickle 0; spawns ' + str(sorted(set(SPAWNS))))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', action='store_true')
    ap.add_argument('--data-root', default=CODE_ROOT)
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    out = args.out if os.path.isabs(args.out) else os.path.join(data_root, args.out)
    if args.manifest:
        return manifest(args, data_root, out)
    if os.path.exists(out):
        log(f'REFUSE: --out exists (write-once): {out}')
        return 2
    return evaluate(args, data_root, out)


if __name__ == '__main__':
    sys.exit(main())
