"""P5.15 S56 Part C (C4) -- ZERO-SOLVE EVALUATION of the selected plan's ageing entries at record level 2.0 (paper 1x)
(TASKS.md "Author decisions on 27b86687 (2026-12-12)", Part C). Read-only on every eval dir; writes only --out (a NEW
directory). To be run AFTER the author's launch of degr_ladder_n5_2x_v1; --dry-run exercises every code path now on the
existing records.

OBJECTIVE CONVENTION (every value): EUR of total discounted planning cost at K = 300 (discount rate 2 %), record price
level 2.0 (paper 1x). gross = gross_operational_cost (settlement excluded) at K; TV = terminal_salvage_value at K (in the
objective for n5_no_ageing / n5_cycling_only and for the baseline; a REPORTING value for n5_cycling_only_notv and the
no-credit record, whose objective excludes it); I = I(x) = s56_investment.investment_cost_eur; F = I + gross - TV
(`map_record`); F_noTV = I + gross.

ROWS: x0 142a0289 (reference of every saving), baseline 241b04a8 (case-file ageing, TV in), notv fc26835384 (case-file
ageing, TV out), and the three entries A n5_no_ageing, B n5_cycling_only, C n5_cycling_only_notv.
PER ROW (formulas):
  operating_saving          = gross(x0) - gross(row)
  dn_flexibility_saving     = sum over DSO blocks of component_levels_terminal.json totals_weighted.flexibility_cost_
                              internal, x0 minus row (the B3 definition, p515_s56_ms_figures_v2.build_b3)
  tn_generation_saving      = totals_weighted.generation_cost, x0 minus row
  other_components_saving   = operating_saving - dn_flexibility_saving - tn_generation_saving (the residual, reported)
  TV_K                      = terminal_salvage_value at K
  net_saving_with_credit    = F(x0) - F(row)                    (= operating_saving + TV(row) - I when TV(x0) = 0)
  net_saving_no_credit      = F_noTV(x0) - F_noTV(row) = F(x0) - (I + gross(row))   (F_noTV(x0) = F(x0): I = TV = 0)
  per planning period (cohort 2030 of node 5, blocks 2030 = 2030-34 and 2035 = 2035-39), from s56_cost_breakdown.json
  per_cohort_throughput['5']['2030|<y>'] (the tables v4 T3 / B3 unit formula): efc_per_day; E_rated = avg / (2 efc);
  available_energy_fraction AE = e_available_mwh / E_rated; soh_end = soh_cumul (end of block); D_solved.
  V_pair (vs x0)            = P.v_pair(V_row, V_x0) = S_row + S_x0 + |PR_row - PR_x0| + G_row + G_x0 (map_record V)
  class_settled_vs_x0       = P.classify_settled(row, x0, R = 10,000 EUR) (frozen classifier) and the reporting class
                              (p515_s56_manuscript_tables.report_class, BAND 3,000 EUR, Expert ruling 3)
  no-credit convention      (C, notv): the same with F := F_noTV and S := S_noTV (range of I + gross over the last W)
  tv_per_cycle              = min / max / range of terminal_salvage_value over cycles 1..K and its range / 206,259.63
  TV flag read-back         = record s56_terminal_value_in_objective; cost-breakdown salvage_objective_kappa per node
                              (None iff TV not in the objective) and its kappa_built_iff_tv_declared check
  M items                   cycles_run == cap == K == 300; status settled with every settled check true; 5/5 gates;
                              local_solve_failures == 0 and no unrecovered / not-attempted / indeterminate network block;
                              TV flag read back == spec; (A) max|D_solved| == 0 and max|soh_end - 1| <= 1e-9
  convergence               terminal step / threshold (row K objective_change_abs / objective_tolerance), k*
  resources                 wall (wait4 parent view and record child_process_s), peak RSS (wait4 ru_maxrss), disk
                              (du -sk of the eval dir and its P56A run / precheck working dirs)
COMPARISONS: vs_baseline (each entry: dF, d operating saving, d net saving, V_pair); vs_notv (C: d no-credit net
saving, V_pair map and no-credit form); A vs C no credit; A vs B and B vs baseline gross (S2).
PREDICTIONS: every id of the predictions file (sha256 5576d107...) scored against its evaluated_as; P5 read from the
committed C2 check output models.json.

IDENTITY (real mode, --root): the frozen spec (name carries its hash; Part C field); no code drift in the files the
launch ran (the evaluator itself reported, not refused); launch 1 complete, manifest hashes hold, the records hold the
frozen labels and keys; per entry the record eval key == spec == recomposed (`p515_s56_degr_ladder_n5_checks.
compose_key`), candidate key, model_variant, TV flag; the references' record sha256 == the spec's and keys recomposed;
the predictions file sha256 == the spec's == predictions_at_launch.json.
--dry-run (no --root): the three entries are bound to STAND-IN records (A, B <- the baseline record; C <- the no-credit
record), flagged stand_in in every output: their identity is not asserted and their prediction verdicts are code-path
exercises, NOT results. The reference rows must reproduce, to the cent: baseline net saving 182,404.11; no-credit net
saving 131,812.11; operating savings 1,076,004.71 and 1,076,484.20; gross(x0) 812,007,610.45; and the baseline DN / TN
split = the B3 totals 845,364.86 / 230,627.25.

Guards: SolveProfileGuard(permitted=()) before any repository import, verified at 0 with every imported module's guard;
pickle.load / loads blocked (0 calls).
Usage (attached, both streams captured):
  <python> -u p515_s56_degr_ladder_n5_eval.py --root data/SRP1/Results/P515S56/degr_ladder_n5_2x_v1 --out <new dir> \\
      > <out>_stdout.log 2> <out>_stderr.log
  <python> -u p515_s56_degr_ladder_n5_eval.py --dry-run --out <new dir> > ... 2> ...
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 Part C evaluation (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('Part C evaluation: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('Part C evaluation: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_degr_ladder_n5_checks as N5C  # noqa: E402  (installs its own guard; imports the frozen ladder checks)
import p515_s56_degr_ladder_n5 as W  # noqa: E402
import p515_s56_fixed_plan as FP  # noqa: E402
import p515_s56_manuscript_tables as MT  # noqa: E402  (report_class; installs its own guard and pickle block)
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

pickle.load, pickle.loads = _blocked_load, _blocked_loads   # re-armed after MT (counted here)

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_degr_ladder_n5_eval_v1'
CHECKS = []
NODE, COHORT = N5C.LIVE
PERIODS = {'2030': '2030-34', '2035': '2035-39'}
BAND = 3000.0                          # Expert ruling 3 (2026-11-29): within ~3 kEUR of R unresolved (reporting rule)
TV_SOH1 = N5C.TV_AT_SOH1               # 206,259.62538540162 (predictions S1)
P56A = os.path.join('data', 'SRP1', 'Results', 'P56A', 'evals')
GIB = float(1 << 30)
# reproduction targets of the dry run (predictions basis; tables v4 / B3, committed)
REPRO = {'baseline_net_saving_with_credit': 182404.11, 'notv_net_saving_no_credit': 131812.11,
         'baseline_operating_saving': 1076004.71, 'notv_operating_saving': 1076484.20, 'x0_gross': 812007610.45,
         'baseline_TV_K': 51071.49, 'baseline_dn_flexibility_saving': 845364.86,
         'baseline_tn_generation_saving': 230627.25}
STAND_IN = {'n5_no_ageing': 'baseline', 'n5_cycling_only': 'baseline', 'n5_cycling_only_notv': 'notv'}


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(part, name, ok, detail=None):
    CHECKS.append({'part': part, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{part}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def _fin(v):
    return D._fin(v)


def du_k(path):
    if not path or not os.path.exists(path):
        return None
    r = subprocess.run(['du', '-sk', path], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else None


def cents(v):
    return round(v, 2) if _fin(v) else None


# ======================================================================================================================
#  one row
# ======================================================================================================================
def read_row(label, ed_abs):
    W_ = D.MAPPING_PARAMETERS['W']
    files = D.read_eval_files(ed_abs)
    rec, rows = files['record'], files['rows']
    s = D.map_record(files, P.DEPTH_SETTLED, D.MAPPING_PARAMETERS)
    tc = FP.terminal_components(ed_abs, W_)
    cb = D.load_json(os.path.join(ed_abs, 's56_cost_breakdown.json'))
    cl = D.load_json(os.path.join(ed_abs, 'component_levels_terminal.json'))
    K = rec.get('cap')
    by = {r['cycle']: r for r in rows}
    rk = by.get(K) or {}
    step, tol = rk.get('objective_change_abs'), rk.get('objective_tolerance')
    tvs = [by[c].get('terminal_salvage_value') for c in sorted(by)]
    w4p = os.path.join(ed_abs, 'wait4_rusage.json')
    w4 = D.load_json(w4p) if os.path.isfile(w4p) else {}
    pct = (cb.get('per_cohort_throughput') or {}).get(NODE) or {}
    periods = {}
    for y in PERIODS:
        c = pct.get(f'{COHORT}|{y}')
        if c is None:
            continue
        e_rated = c['avg_throughput_mwh_per_day'] / (2.0 * c['efc_per_day']) if c.get('efc_per_day') else None
        periods[y] = {'period': PERIODS[y], 'efc_per_day': c['efc_per_day'],
                      'avg_throughput_mwh_per_day': c['avg_throughput_mwh_per_day'], 'e_rated_mwh_derived': e_rated,
                      'e_available_mwh': c['e_available_mwh'],
                      'available_energy_fraction': (c['e_available_mwh'] / e_rated) if e_rated else None,
                      'soh_end': c['soh_cumul'], 'D_solved': c.get('D_solved'),
                      'D_abs_diff_own_throughput': c.get('abs_diff'),
                      'source_key_path': f'/per_cohort_throughput/{NODE}/{COHORT}|{y}'}
    nfs = rec.get('network_failures_summary') or {}
    cls = nfs.get('classes') or {}
    wd = rec.get('working_dir_ids') or {}
    run_d = os.path.join(REPO, P56A, wd['run']) if wd.get('run') else None
    pre_d = os.path.join(REPO, P56A, wd['precheck']) if wd.get('precheck') else None
    e_k, r_k, p_k = du_k(ed_abs), du_k(run_d), du_k(pre_d)
    wb = rec.get('operational_workbook') or {}
    xl = os.path.join(ed_abs, 'results', 'SRP1_distributed_terminal.xlsx')
    kappa = cb.get('salvage_objective_kappa') or {}
    row = {
        'label': label, 'eval_dir': os.path.relpath(ed_abs, REPO),
        'identity': {'eval_key': rec.get('eval_key'), 'candidate_key': rec.get('candidate_key'),
                     'candidate_label': rec.get('candidate_label'), 'model_variant': rec.get('model_variant'),
                     's56_terminal_value_in_objective': rec.get('s56_terminal_value_in_objective'),
                     'flex_price_multiplier': rec.get('flex_price_multiplier'),
                     'evaluation_record_sha256': D.sha256_file(os.path.join(ed_abs, 'evaluation_record.json')),
                     'campaign_id': rec.get('campaign_id')},
        'summary': s, 'status_settled': s.get('status'), 'settled_checks': s.get('settled_checks'),
        'K': s.get('K'), 'cap': K, 'cycles_run': rec.get('cycles_run'), 'exit_code': files.get('exit_code'),
        'F': s.get('F'), 'I': tc['I'], 'gross_K': tc['gross_operational_cost'], 'TV_K': tc['terminal_salvage_value'],
        'F_noTV': tc['F_noTV'], 'S_noTV': tc['S_noTV'], 'V': s.get('V'),
        'F_identity_residual': (s['F'] - tc['F_i_convention']) if _fin(s.get('F')) and _fin(tc['F_i_convention'])
        else None,
        'gates': s.get('gates'), 'gates_pass': s.get('gates_pass'),
        'component_totals_weighted': {k: (cl.get('totals_weighted') or {}).get(k)
                                      for k in ('flexibility_cost_internal', 'generation_cost')},
        'component_blocksum_minus_totals': {
            k: sum(b['weighted'][k] for b in (cl.get('blocks') or {}).values()) - (cl.get('totals_weighted') or {})[k]
            for k in ('flexibility_cost_internal', 'generation_cost')},
        'per_period': periods,
        'tv_per_cycle': {'n': len(tvs), 'cycles_1_to_K': sorted(by) == list(range(1, K + 1)) if isinstance(K, int)
                         else False,
                         'min': min(tvs) if tvs and all(_fin(v) for v in tvs) else None,
                         'max': max(tvs) if tvs and all(_fin(v) for v in tvs) else None},
        'tv_flag_readback': {'record': rec.get('s56_terminal_value_in_objective'),
                             'kappa_per_node': {n: (None if v is None else v.get('kappa')) for n, v in kappa.items()},
                             'kappa_built_nodes': sorted(n for n, v in kappa.items() if v is not None),
                             'kappa_built_iff_tv_declared': (cb.get('checks') or {}).get('kappa_built_iff_tv_declared'),
                             'kappa_equals_a_over_sigma_where_built': (cb.get('checks') or {}).get(
                                 'kappa_equals_a_over_sigma_where_built')},
        'failures': {'local_solve_failures': rec.get('local_solve_failures'), 'network_failure_classes': cls,
                     'n_unrecovered': sum(int(cls.get(k) or 0) for k in ('unrecovered', 'not_attempted',
                                                                           'indeterminate')),
                     'n_esso_recovery_events': nfs.get('n_esso_recovery_events'),
                     'solve_profile_reconciliation_holds': (s.get('solve_profile_reconciliation') or {}).get('holds')},
        'convergence': {'k_star': (s.get('exit_view') or {}).get('read_cycle'), 'terminal_step_eur': step,
                        'threshold_eur': tol,
                        'terminal_step_to_threshold_ratio': (step / tol) if _fin(step) and _fin(tol) and tol else None},
        'ageing_trajectory_terminal_present': rec.get('ageing_trajectory_terminal') is not None,
        'xlsx': {'status': wb.get('status'), 'sha256_record': wb.get('sha256'), 'exists': os.path.isfile(xl),
                 'sha256_file': D.sha256_file(xl) if os.path.isfile(xl) else None},
        'resources': {'wall_parent_view_s': w4.get('wall_s_parent_view'),
                      'wall_child_process_s': (rec.get('wall_time_s') or {}).get('child_process_s'),
                      'wait4_ru_maxrss_bytes': (w4.get('rusage') or {}).get('ru_maxrss'),
                      'peak_rss_gib': ((w4.get('rusage') or {}).get('ru_maxrss') or 0) / GIB if w4 else None,
                      'disk_kib': {'eval_dir': e_k, 'p56a_run': r_k, 'p56a_precheck': p_k},
                      'written_gib': sum(v for v in (e_k, r_k, p_k) if v is not None) * 1024 / GIB,
                      'p56a_dirs': [os.path.relpath(p, REPO) for p in (run_d, pre_d) if p]},
    }
    if row['tv_per_cycle']['min'] is not None:
        row['tv_per_cycle']['range'] = row['tv_per_cycle']['max'] - row['tv_per_cycle']['min']
        row['tv_per_cycle']['range_over_tv_soh1'] = row['tv_per_cycle']['range'] / 206259.63
    return row


def vs_x0(r, x0):
    t = {'operating_saving': x0['gross_K'] - r['gross_K'],
         'dn_flexibility_saving': x0['component_totals_weighted']['flexibility_cost_internal']
         - r['component_totals_weighted']['flexibility_cost_internal'],
         'tn_generation_saving': x0['component_totals_weighted']['generation_cost']
         - r['component_totals_weighted']['generation_cost'],
         'TV_K': r['TV_K'], 'I': r['I'],
         'net_saving_with_credit': x0['F'] - r['F'],
         'net_saving_no_credit': x0['F_noTV'] - r['F_noTV']}
    t['other_components_saving'] = t['operating_saving'] - t['dn_flexibility_saving'] - t['tn_generation_saving']
    t['net_saving_identity_residual'] = t['net_saving_with_credit'] - (t['operating_saving'] + r['TV_K'] - r['I']
                                                                        - x0['TV_K'])
    s, sx = r['summary'], x0['summary']
    t['V_pair'] = P.v_pair(r['V'], x0['V'])
    try:
        c = P.classify_settled(s, sx, P.R_EUR)
    except P.PolicyError as error:
        c = {'class': None, 'error': str(error)}
    t['class_settled_vs_x0'] = c.get('class')
    t['classify_settled'] = c
    t['report_class_vs_x0'] = MT.report_class(r['F'] - x0['F'], P.R_EUR, BAND)
    # the no-credit form: F := I + gross, S := range of I + gross over the last W (x0: TV = 0, identical)
    vn = dict(r['V'], S=r['S_noTV'])
    xn = dict(x0['V'], S=x0['S_noTV'])
    t['V_pair_no_credit_form'] = P.v_pair(vn, xn)
    try:
        cn = P.classify_settled(dict(s, F=r['F_noTV'], V=vn), dict(sx, F=x0['F_noTV'], V=xn), P.R_EUR)
    except P.PolicyError as error:
        cn = {'class': None, 'error': str(error)}
    t['class_settled_vs_x0_no_credit_form'] = cn.get('class')
    t['report_class_vs_x0_no_credit_form'] = MT.report_class(r['F_noTV'] - x0['F_noTV'], P.R_EUR, BAND)
    return t


def pair(a, b, ta, tb, title):
    """a vs b (rows), ta / tb their vs_x0 terms."""
    return {'title': title, 'a': a['label'], 'b': b['label'], 'dF': a['F'] - b['F'],
            'd_gross': a['gross_K'] - b['gross_K'],
            'd_operating_saving': ta['operating_saving'] - tb['operating_saving'],
            'd_dn_flexibility_saving': ta['dn_flexibility_saving'] - tb['dn_flexibility_saving'],
            'd_tn_generation_saving': ta['tn_generation_saving'] - tb['tn_generation_saving'],
            'd_TV': a['TV_K'] - b['TV_K'],
            'd_net_saving_with_credit': ta['net_saving_with_credit'] - tb['net_saving_with_credit'],
            'd_net_saving_no_credit': ta['net_saving_no_credit'] - tb['net_saving_no_credit'],
            'V_pair': P.v_pair(a['V'], b['V']),
            'V_pair_no_credit_form': P.v_pair(dict(a['V'], S=a['S_noTV']), dict(b['V'], S=b['S_noTV'])),
            'terminal_step_sum_eur': ((a['convergence']['terminal_step_eur'] or 0.0)
                                      + (b['convergence']['terminal_step_eur'] or 0.0)),
            'note': 'V_pair = S_a + S_b + |PR_a - PR_b| + G_a + G_b (map_record V); the no-credit form uses S over '
                    'I + gross; the terminal-step sum bounds stopping slack only (CLAUDE.md rule ten)'}


# ======================================================================================================================
#  predictions
# ======================================================================================================================
def m_items(r, tv_declared, is_a):
    s = r['summary']
    pp = r['per_period']
    out = {'cycles_run_cap_K_300': r['cycles_run'] == 300 and r['cap'] == 300 and r['K'] == 300,
           'status_settled_all_checks': s.get('status') == D.SETTLED_STATUS and bool(s.get('settled_checks'))
           and all(v is True for v in s['settled_checks'].values()),
           'gates_5_of_5': s.get('gates_pass') is True and len(s.get('gates') or {}) == 5
           and all(v is True for v in s['gates'].values()),
           'local_solve_failures_0_and_n_unrecovered_0': r['failures']['local_solve_failures'] == 0
           and r['failures']['n_unrecovered'] == 0,
           'tv_flag_readback_equals_spec': r['tv_flag_readback']['record'] is tv_declared
           and r['tv_flag_readback']['kappa_built_iff_tv_declared'] is True
           and ((len(r['tv_flag_readback']['kappa_built_nodes']) > 0) is tv_declared)}
    if is_a:
        ds = [abs(p['D_solved']) for p in pp.values() if _fin(p.get('D_solved'))]
        ss = [abs(p['soh_end'] - 1.0) for p in pp.values() if _fin(p.get('soh_end'))]
        out['A_max_abs_D_eq_0'] = len(ds) == 2 and max(ds) == 0.0
        out['A_max_abs_soh_minus_1_le_1e-9'] = len(ss) == 2 and max(ss) <= 1e-9
        out['A_values'] = {'max_abs_D': max(ds) if ds else None, 'max_abs_soh_minus_1': max(ss) if ss else None}
    return out


def in_k(v, lo, hi):
    return _fin(v) and lo <= v / 1e3 <= hi


def score(pred, rows, terms, pairs, models_p5, launch_res, stand_in):
    A, B, C = rows['n5_no_ageing'], rows['n5_cycling_only'], rows['n5_cycling_only_notv']
    tA, tB, tC = terms['n5_no_ageing'], terms['n5_cycling_only'], terms['n5_cycling_only_notv']
    tBase, tN = terms['baseline'], terms['notv']
    out = {}
    m = {lab: m_items(rows[lab], N5C.ENTRIES[lab]['tv'], lab == 'n5_no_ageing') for lab in N5C.ENTRIES}
    out['M'] = {'items': m, 'holds': all(v for it in m.values() for k, v in it.items() if k != 'A_values')}
    tvr = A['tv_per_cycle']
    s1a = abs(A['TV_K'] / TV_SOH1 - 1.0) if _fin(A['TV_K']) else None
    s1b = tvr.get('range_over_tv_soh1')
    out['S1'] = {'TV_K_A': A['TV_K'], 'rel_dev_vs_206259.63': s1a, 'per_cycle_range_over_206259.63': s1b,
                 'per_cycle_n': tvr['n'], 'holds': s1a is not None and s1a <= 1e-6 and s1b is not None and s1b <= 1e-6
                 and tvr['n'] == 300}
    pab, pbb = pairs['A_vs_B'], pairs['B_vs_baseline']
    out['S2'] = {'gross_A': A['gross_K'], 'gross_B': B['gross_K'], 'gross_baseline': rows['baseline']['gross_K'],
                 'V_pair_A_B': pab['V_pair'], 'V_pair_B_baseline': pbb['V_pair'],
                 'A_le_B_plus_V': A['gross_K'] <= B['gross_K'] + pab['V_pair'],
                 'B_le_baseline_plus_V': B['gross_K'] <= rows['baseline']['gross_K'] + pbb['V_pair']}
    out['S2']['holds'] = out['S2']['A_le_B_plus_V'] and out['S2']['B_le_baseline_plus_V']
    pcn, pac = pairs['C_vs_notv'], pairs['A_vs_C']
    out['S3'] = {'net_saving_no_credit_C': tC['net_saving_no_credit'],
                 'net_saving_no_credit_notv_record': tN['net_saving_no_credit'],
                 'net_saving_no_credit_A': tA['net_saving_no_credit'],
                 'V_pair_C_notv': pcn['V_pair'], 'V_pair_A_C': pac['V_pair'],
                 'V_pair_no_credit_form_C_notv': pcn['V_pair_no_credit_form'],
                 'V_pair_no_credit_form_A_C': pac['V_pair_no_credit_form'],
                 'C_ge_131812.11_minus_V': tC['net_saving_no_credit'] >= tN['net_saving_no_credit'] - pcn['V_pair'],
                 'A_ge_C_minus_V': tA['net_saving_no_credit'] >= tC['net_saving_no_credit'] - pac['V_pair'],
                 'note': 'V_pair = the map_record form (the evaluator\'s V_pair); the no-credit form beside'}
    out['S3']['holds'] = out['S3']['C_ge_131812.11_minus_V'] and out['S3']['A_ge_C_minus_V']
    out['P1'] = {'operating_saving_kEUR_B': tB['operating_saving'] / 1e3, 'operating_saving_kEUR_A': tA['operating_saving'] / 1e3,
                 'B_in_1100_1250': in_k(tB['operating_saving'], 1100, 1250),
                 'A_in_1150_1350': in_k(tA['operating_saving'], 1150, 1350)}
    out['P1']['holds'] = out['P1']['B_in_1100_1250'] and out['P1']['A_in_1150_1350']
    soh_b = (B['per_period'].get('2035') or {}).get('soh_end')
    out['P2'] = {'terminal_soh_B': soh_b, 'TV_K_B_kEUR': B['TV_K'] / 1e3 if _fin(B['TV_K']) else None,
                 'soh_in_0.84_0.92': _fin(soh_b) and 0.84 <= soh_b <= 0.92, 'TV_in_90_160': in_k(B['TV_K'], 90, 160)}
    out['P2']['holds'] = out['P2']['soh_in_0.84_0.92'] and out['P2']['TV_in_90_160']
    base_ns = tBase['net_saving_with_credit']
    out['P3'] = {'net_saving_with_credit_kEUR_A': tA['net_saving_with_credit'] / 1e3,
                 'net_saving_with_credit_kEUR_B': tB['net_saving_with_credit'] / 1e3,
                 'baseline_net_saving_with_credit': base_ns,
                 'A_in_411.6_611.6': in_k(tA['net_saving_with_credit'], 411.6, 611.6),
                 'B_in_245.3_465.3': in_k(tB['net_saving_with_credit'], 245.3, 465.3),
                 'A_minus_baseline': tA['net_saving_with_credit'] - base_ns,
                 'B_minus_baseline': tB['net_saving_with_credit'] - base_ns,
                 'R': P.R_EUR, 'V_pair_A_baseline': pairs['A_vs_baseline']['V_pair'],
                 'V_pair_B_baseline': pairs['B_vs_baseline']['V_pair']}
    out['P3']['A_resolved_improvement_ge_R'] = out['P3']['A_minus_baseline'] >= P.R_EUR
    out['P3']['B_resolved_improvement_ge_R'] = out['P3']['B_minus_baseline'] >= P.R_EUR
    out['P3']['holds'] = all(out['P3'][k] for k in ('A_in_411.6_611.6', 'B_in_245.3_465.3',
                                                    'A_resolved_improvement_ge_R', 'B_resolved_improvement_ge_R'))
    out['P4'] = {'net_saving_no_credit_kEUR_C': tC['net_saving_no_credit'] / 1e3,
                 'holds': in_k(tC['net_saving_no_credit'], 155, 305)}
    out['P5'] = dict(models_p5 or {'holds': None, 'note': 'models.json not available'})
    out['T'] = launch_res
    for k, v in out.items():
        v['statement'] = pred['predictions'][k]['statement']
        v['evaluated_as'] = pred['predictions'][k]['evaluated_as']
        v['on_failure'] = pred['predictions'][k]['on_failure']
        if stand_in:
            v['stand_in'] = True
            v['verdict_meaning'] = 'DRY RUN on stand-in records: the code path is exercised; this is not a result'
    missing = sorted(set(pred['predictions']) - set(out))
    return out, missing


def p5_from_models(data_root):
    p = os.path.join(data_root, W.CHECKS_REL, 'models.json')
    if not os.path.isfile(p):
        return None
    j = D.load_json(p)
    items = {c: v['ok'] for c, v in (j.get('checks') or {}).items() if c.startswith('P5 ')}
    return {'source': os.path.join(W.CHECKS_REL, 'models.json'), 'sha256': D.sha256_file(p), 'items': items,
            'P5_record': j.get('P5'), 'zero_solve_verified': j.get('zero_solve_verified'),
            'holds': bool(items) and all(items.values()) and j.get('zero_solve_verified') is True}


# ======================================================================================================================
#  main
# ======================================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', help='the launched Part C root (real mode)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--predictions', default=W.PREDICTIONS_REL)
    args = ap.parse_args(argv)
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    if os.path.exists(out_dir):
        log(f'REFUSED: {out_dir} exists (write-once)')
        return 2
    if bool(args.root) == bool(args.dry_run):
        log('REFUSED: exactly one of --root (real) and --dry-run')
        return 2
    os.makedirs(out_dir)
    res = {'schema': SCHEMA, 'started_utc': datetime.now(timezone.utc).isoformat(), 'dry_run': args.dry_run,
           'git_head': D._git_head(REPO), 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
           'interpreter': sys.executable,
           'objective_convention': ('EUR of total discounted planning cost at K = 300, discount rate 2 %, record level '
                                    '2.0 (paper 1x); gross = gross_operational_cost (settlement excluded); TV = credit '
                                    'at K; F = I + gross - TV (map_record); F_noTV = I + gross; savings = x0 minus '
                                    'row; net_saving_with_credit = F(x0) - F; net_saving_no_credit = F(x0) - (I + '
                                    'gross)'),
           'formulas': __doc__.split('PER ROW (formulas):')[1].split('IDENTITY')[0]}
    try:
        pred_abs = os.path.join(REPO, args.predictions)
        pred_sha = D.sha256_file(pred_abs)
        pred = D.load_json(pred_abs)
        ck('P', 'predictions file sha256 == 5576d107... (recorded before any freeze)', pred_sha == W.PREDICTIONS_SHA256,
           pred_sha)
        hz, _decl, variants, lattice, by_label, orc = N5C.settled_context(REPO)
        z_plan, z_x0 = by_label[N5C.PLAN], by_label[N5C.X0]
        spec = None
        launch = None
        if args.root:
            root = args.root if os.path.isabs(args.root) else os.path.join(REPO, args.root)
            sp, sha, spec = D.load_pilot_spec(root)
            ck('I', 'the frozen spec: a Part C spec whose name carries its hash', W.is_n5(spec)
               and os.path.basename(sp) == f'pilot_spec_{sha[:8]}.json', os.path.basename(sp))
            drift = sorted(k for k, v in spec['code_sha256'].items()
                           if D.sha256_file(os.path.join(REPO, k)) != v)
            res['code_drift_vs_spec'] = drift
            ck('I', 'no code drift against the spec in any file the launch ran (the evaluator itself reported)',
               not [k for k in drift if k != W.EVAL_MODULE], drift)
            ck('I', 'predictions sha256 == the spec slot == predictions_at_launch.json',
               spec[W.FIELD]['predictions_slot']['sha256'] == pred_sha
               == D.load_json(os.path.join(root, 'predictions_at_launch.json')).get('sha256'))
            idx, complete = D._complete_indices(root)
            ld, rec_p, man_p = D.launch_paths(root, 1)
            lr = D.load_json(rec_p)
            man = D.load_json(man_p)
            ck('I', 'exactly one complete launch; its manifest hashes hold; the records are the frozen block with the '
                    'frozen keys', complete == [1] and all(D.sha256_file(os.path.join(root, f)) == h
                                                           for f, h in man.items())
               and {r['label']: r['eval_key'] for r in lr['records']} == {e['label']: e['eval_key']
                                                                          for e in spec['entries']},
               {'complete': complete, 'records': lr.get('records')})
            launch = {'wall_s': lr.get('wall_s'), 'records': lr['records']}
            entry_dirs = {r['label']: os.path.join(root, r['eval_dir']) for r in lr['records']}
        else:
            entry_dirs = {lab: os.path.join(REPO, N5C.REFERENCES[STAND_IN[lab]]['eval_dir']) for lab in N5C.ENTRIES}
        rows = {}
        for ref, d in N5C.REFERENCES.items():
            r = read_row(ref, os.path.join(REPO, d['eval_dir']))
            z = by_label[d['plan']]
            key = N5C.compose_key(hz, lattice, z, N5C.entry_options(orc, z, variants, None, d['tv']))
            want_sha = (spec[W.FIELD]['references_not_rerun'][ref]['record_sha256'] if spec else None)
            ck('I', f'{ref}: record eval key == recomposed ({d["eval_key16"]}); candidate key; no variant; TV flag '
                    f'{d["tv"]}' + ('; record sha256 == the spec\'s' if spec else ''),
               r['identity']['eval_key'] == key and key.startswith(d['eval_key16'])
               and r['identity']['candidate_key'] == lattice.key(tuple(z)) and r['identity']['model_variant'] is None
               and (ref == 'x0' or r['identity']['s56_terminal_value_in_objective'] is d['tv'])
               and (want_sha is None or r['identity']['evaluation_record_sha256'] == want_sha),
               r['identity'])
            rows[ref] = r
        for lab, d in N5C.ENTRIES.items():
            r = read_row(lab, entry_dirs[lab])
            opts = N5C.entry_options(orc, z_plan, variants, d['variant'], d['tv'])
            key = N5C.compose_key(hz, lattice, z_plan, opts)
            r['eval_key_expected'] = key
            if args.dry_run:
                r['stand_in'] = {'bound_to': STAND_IN[lab], 'expected_eval_key16': key[:16],
                                 'note': 'dry run: identity NOT asserted; values are the stand-in record\'s'}
            else:
                se = next(e for e in spec['entries'] if e['label'] == lab)
                ck('I', f'{lab}: record eval key == spec == recomposed; dir named key16; candidate key; model_variant '
                        f'{d["variant"]}; TV flag {d["tv"]}',
                   r['identity']['eval_key'] == se['eval_key'] == key
                   and os.path.basename(entry_dirs[lab]).startswith(key[:16])
                   and r['identity']['candidate_key'] == lattice.key(tuple(z_plan))
                   and r['identity']['model_variant'] == variants[d['variant']]
                   and r['identity']['s56_terminal_value_in_objective'] is d['tv'], r['identity'])
            rows[lab] = r
        x0 = rows['x0']
        ck('R', 'x0: I = 0 and TV = 0 (so F_noTV(x0) = F(x0))', x0['I'] == 0.0 and x0['TV_K'] == 0.0
           and x0['F_noTV'] == x0['F'], [x0['I'], x0['TV_K']])
        for lab, r in rows.items():
            ck('R', f'{lab}: F (map_record) == I + gross - TV at K (1e-6 EUR); component block sums == totals_weighted '
                    f'(1e-6 EUR)', _fin(r['F_identity_residual']) and abs(r['F_identity_residual']) <= 1e-6
               and all(abs(v) <= 1e-6 for v in r['component_blocksum_minus_totals'].values()),
               [r['F_identity_residual'], r['component_blocksum_minus_totals']])
            if lab != 'x0':
                pp = r['per_period']
                ck('R', f'{lab}: per period: the live cohort (node 5, 2030) in both blocks; E_rated derived == 4 MWh '
                        f'(1e-9)', sorted(pp) == ['2030', '2035'] and all(
                            _fin(p['e_rated_mwh_derived']) and abs(p['e_rated_mwh_derived'] - 4.0) <= 1e-9
                            for p in pp.values()), pp)
        terms = {lab: vs_x0(r, x0) for lab, r in rows.items() if lab != 'x0'}
        for lab, t in terms.items():
            ck('R', f'{lab}: net saving with credit == operating saving + TV - I (TV(x0) = 0; 1e-6 EUR)',
               abs(t['net_saving_identity_residual']) <= 1e-6, t['net_saving_identity_residual'])
        rw = rows
        pairs = {
            'A_vs_baseline': pair(rw['n5_no_ageing'], rw['baseline'], terms['n5_no_ageing'], terms['baseline'],
                                  'no ageing vs the baseline record (case-file ageing), TV in'),
            'B_vs_baseline': pair(rw['n5_cycling_only'], rw['baseline'], terms['n5_cycling_only'], terms['baseline'],
                                  'cycling only vs the baseline record, TV in'),
            'C_vs_baseline': pair(rw['n5_cycling_only_notv'], rw['baseline'], terms['n5_cycling_only_notv'],
                                  terms['baseline'], 'cycling only TV out vs the baseline record (TV in)'),
            'C_vs_notv': pair(rw['n5_cycling_only_notv'], rw['notv'], terms['n5_cycling_only_notv'], terms['notv'],
                              'cycling only vs the no-credit record (case-file ageing), both TV out'),
            'A_vs_C': pair(rw['n5_no_ageing'], rw['n5_cycling_only_notv'], terms['n5_no_ageing'],
                           terms['n5_cycling_only_notv'], 'no ageing (TV in) vs cycling only (TV out): no-credit'),
            'A_vs_B': pair(rw['n5_no_ageing'], rw['n5_cycling_only'], terms['n5_no_ageing'], terms['n5_cycling_only'],
                           'no ageing vs cycling only, TV in'),
            'B_vs_C': pair(rw['n5_cycling_only'], rw['n5_cycling_only_notv'], terms['n5_cycling_only'],
                           terms['n5_cycling_only_notv'], 'cycling only: TV in vs TV out')}
        table = []
        for lab, r in rows.items():
            t = terms.get(lab, {})
            table.append({'row': lab, 'stand_in': r.get('stand_in'), 'eval_key16': str(r['identity']['eval_key'])[:16],
                          'evaluation_record_sha256': r['identity']['evaluation_record_sha256'],
                          'tv_in_objective': r['identity']['s56_terminal_value_in_objective'],
                          'model_variant': r['identity']['model_variant'], 'I': r['I'], 'gross_K': r['gross_K'],
                          'TV_K': r['TV_K'], 'F': r['F'], 'F_noTV': r['F_noTV'], **t,
                          'vs_baseline': pairs.get({'n5_no_ageing': 'A_vs_baseline', 'n5_cycling_only':
                                                    'B_vs_baseline', 'n5_cycling_only_notv': 'C_vs_baseline'}.get(lab)),
                          'vs_notv': pairs['C_vs_notv'] if lab == 'n5_cycling_only_notv' else None,
                          'per_period': r['per_period'], 'tv_per_cycle': r['tv_per_cycle'],
                          'tv_flag_readback': r['tv_flag_readback'], 'convergence': r['convergence'],
                          'resources': r['resources'], 'failures': r['failures'], 'gates': r['gates']})
        res['table'] = table
        res['pairs'] = pairs
        res['rows'] = {lab: {k: v for k, v in r.items() if k != 'summary'} for lab, r in rows.items()}
        res['summaries'] = {lab: r['summary'] for lab, r in rows.items()}
        # reproduction (every mode): the reference rows against the committed values (cent)
        repro = {'baseline_net_saving_with_credit': terms['baseline']['net_saving_with_credit'],
                 'notv_net_saving_no_credit': terms['notv']['net_saving_no_credit'],
                 'baseline_operating_saving': terms['baseline']['operating_saving'],
                 'notv_operating_saving': terms['notv']['operating_saving'], 'x0_gross': x0['gross_K'],
                 'baseline_TV_K': rows['baseline']['TV_K'],
                 'baseline_dn_flexibility_saving': terms['baseline']['dn_flexibility_saving'],
                 'baseline_tn_generation_saving': terms['baseline']['tn_generation_saving']}
        res['reproduction'] = {k: {'value': v, 'cents': cents(v), 'target': REPRO[k], 'equal': cents(v) == REPRO[k]}
                               for k, v in repro.items()}
        for k, v in res['reproduction'].items():
            ck('D', f'reproduction to the cent: {k} = {REPRO[k]:,.2f}', v['equal'], v)
        bp = rows['baseline']['per_period']
        ck('D', 'reproduction (4 dp, predictions basis): baseline SoH 0.8782 / 0.7743, EFC/day 1.0676 / 0.9888',
           [round(bp[y]['soh_end'], 4) for y in ('2030', '2035')] == [0.8782, 0.7743]
           and [round(bp[y]['efc_per_day'], 4) for y in ('2030', '2035')] == [1.0676, 0.9888],
           {y: (bp[y]['soh_end'], bp[y]['efc_per_day']) for y in bp})
        ck('D', 'TV flag read-back paths: baseline record True with kappa on every node; no-credit record False with '
                'kappa absent (None) on every node; both kappa_built_iff_tv_declared True',
           m_items(rows['baseline'], True, False)['tv_flag_readback_equals_spec']
           and m_items(rows['notv'], False, False)['tv_flag_readback_equals_spec'],
           [rows['baseline']['tv_flag_readback'], rows['notv']['tv_flag_readback']])
        # T (resources) from the launch (real) / not available (dry run)
        if launch is not None:
            ents = [rows[lab] for lab in N5C.ENTRIES]
            t_res = {'launch_wall_h': launch['wall_s'] / 3600.0 if _fin(launch['wall_s']) else None,
                     'max_child_wall_h': max(r['resources']['wall_parent_view_s'] or 0 for r in ents) / 3600.0,
                     'peak_rss_gib_per_slot': {r['label']: r['resources']['peak_rss_gib'] for r in ents},
                     'written_gib_per_evaluation': {r['label']: r['resources']['written_gib'] for r in ents}}
            t_res['holds'] = (_fin(t_res['launch_wall_h']) and t_res['launch_wall_h'] <= 3.1
                              and all(_fin(v) and v <= 3.3 for v in t_res['peak_rss_gib_per_slot'].values())
                              and all(_fin(v) and v <= 2.6 for v in t_res['written_gib_per_evaluation'].values()))
        else:
            t_res = {'holds': None, 'note': 'dry run: no launch record (wall_s from launches/launch_001.json at C4)',
                     'stand_in_resources': {lab: rows[lab]['resources'] for lab in N5C.ENTRIES}}
        scored, missing = score(pred, rows, terms, pairs, p5_from_models(REPO), t_res, args.dry_run)
        res['predictions_scored'] = scored
        ck('P', 'every prediction id of the file is scored', not missing, missing)
    except (D.Refused, OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        import traceback
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
        ck('E', 'evaluation ran without error', False, res['error'])
    guards = {'own': GUARD.verify(0), 'p515_s56_degr_ladder_n5_checks': N5C.GUARD.verify(0),
              'p515_s56_degr_ladder_checks': N5C.DC.GUARD.verify(0)}
    if getattr(MT, 'GUARD', None) is not None:
        guards['p515_s56_manuscript_tables'] = MT.GUARD.verify(0)
    res['guards'] = {k: {'verify_0': v} for k, v in guards.items()}
    res['pickle_counts'] = dict(PICKLE_COUNTS)
    ck('E', 'zero solves: every guard verified at 0; pickle load / loads 0',
       all(not v for v in guards.values()) and not any(PICKLE_COUNTS.values()), {'guards': guards,
                                                                                   'pickle': PICKLE_COUNTS})
    res['checks'] = CHECKS
    res['n_checks'] = len(CHECKS)
    res['n_failed'] = sum(1 for c in CHECKS if not c['ok'])
    res['finished_utc'] = datetime.now(timezone.utc).isoformat()
    with open(os.path.join(out_dir, 'degr_ladder_n5_eval.json'), 'x') as handle:
        GRIO.dump(res, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)
    for t in res.get('table') or []:
        if t['row'] == 'x0':
            continue
        log(f"{t['row']:>21}{' (STAND-IN)' if t.get('stand_in') else ''}: op saving {t['operating_saving']:,.2f} "
            f"(DN {t['dn_flexibility_saving']:,.2f} / TN {t['tn_generation_saving']:,.2f} / other "
            f"{t['other_components_saving']:,.2f}); TV {t['TV_K']:,.2f}; I {t['I']:,.2f}; net with credit "
            f"{t['net_saving_with_credit']:,.2f}; no credit {t['net_saving_no_credit']:,.2f}; V_pair {t['V_pair']:.2f}; "
            f"class {t['class_settled_vs_x0']}")
    for k, v in (res.get('predictions_scored') or {}).items():
        log(f"prediction {k}: holds {v.get('holds')}{' (stand-in, not a result)' if v.get('stand_in') else ''}")
    log(f"{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks hold")
    return 0 if res['n_failed'] == 0 else 3


if __name__ == '__main__':
    sys.exit(main())
