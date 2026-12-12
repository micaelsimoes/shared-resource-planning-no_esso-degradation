"""P5.15 S56 Part C (C4) -- ZERO-SOLVE SUPPLEMENT to the Part C evaluation (p515_s56_degr_ladder_n5_eval.py): the
convergence, failure, resource, manifest and prediction-verdict columns the evaluator does not compute, read from the
preserved artefacts of the same records. Read-only on every input; writes only --out (a NEW directory).

INPUTS: --eval <the evaluator's degr_ladder_n5_eval.json> (its rows name every eval dir: x0, baseline 241b04a8, notv
fc26835384, n5_no_ageing (A), n5_cycling_only (B), n5_cycling_only_notv (C), and each row's P56A working dirs);
--root (the Part C campaign root, read only); --predictions (the Planner's file, sha256 pinned by the frozen spec).

REUSED BY IMPORT (never reimplemented, never edited): p515_s56_degr_ladder_supplement (DS, the D1d precedent):
convergence (k*, terminal step / threshold, bar_K, S, exit view at k*, guards_exact, solve-profile reconciliation,
failure records joined to network_ipopt_solve_records.jsonl, ESSO event lines, wait4), verify_manifest, du_k,
apparent_bytes; p515_s56_search_driver (D): read_eval_files, f_series, bar_at, would_be_certification_cycle, _fin;
p515_s56_search_policy (P): v_pair, R_EUR; gate_result_io (GRIO): the shared writer.

NOT REUSED: DS.ipopt_exit_line reads the LAST 'EXIT:' line of a whole log file. The harness APPENDS every attempt of a
(network, year, day) to one log file and records each attempt's byte range (`log_bytes` [start, end)). In this launch
several recovery logs hold more than one attempt, so the last line of the file is not the attempt's line. This script
reads the EXIT line inside each attempt's own byte range (`exit_line_in_range`) and checks it against the solve
record's `exit` field; DS's last-match line is kept beside it, labelled, for comparison only.

FORMULAS (K = record cap = 300; W = D.MAPPING_PARAMETERS['W'] = 10):
  k*, terminal step, threshold, ratio, bar_K, S, exit view   as DS.convergence (on F = I + gross - TV, map_record F)
  bar_K_noTV, S_noTV      the same two statistics on F_noTV(k) = I + gross(k) (the no-credit objective of C / notv)
  k*_evaluator            the evaluator's exit_view read_cycle (checked == DS k*)
  failures per row        network_failures_s39_D.jsonl lines; class (recovered_tier1 / recovered_tier2 / ...),
                          joined per attempt (primary / recovery / recovery_tier2) with iterations, exit, warm start and
                          the EXIT line in the attempt's byte range; final attempt = the last attempt of the join;
                          recovered = class startswith 'recovered'; unrecovered = classes unrecovered + not_attempted +
                          indeterminate (the record's network_failures_summary)
  ESSO events             lines of esso_recovery_events_s39_D.jsonl (D.read_eval_files) and the record's count
  other components        operating saving - DN flexibility - TN generation (the evaluator's residual), decomposed into
                          component_levels_terminal.json totals_weighted detector components, x0 minus row; identity
                          gross == generation_cost + flexibility_cost_internal + detector_penalty_total checked per row
  TV last-W range         max - min of per_cycle_record terminal_salvage_value over cycles K-W+1..K; for a TV-in row with
                          TV = TV(SoH=1) (SoH_T - 0.7)/0.3 it maps to a terminal-SoH spread 0.3 x range / 206,259.63
                          (reported as a resolution proxy for P2's SoH; not a frozen bar)
  resources               launch record wall_s; per child wait4 ru_maxrss (bytes) and wall_s_parent_view; disk = du -sk
                          and apparent bytes of --root and of each entry's P56A run / precheck dir
  manifests               launches/launch_001_manifest_sha256.json (base --root) and each entry's
                          child_manifest_sha256.json (base repo) re-hashed on disk (0 mismatches required)
PREDICTION VERDICTS (stated rule, applied per clause; a prediction holds iff every clause holds):
  a numeric clause on a quantity q with resolution bar b (the bar named per clause in the output) is HELD if it holds
  and the distance of q to the nearest boundary exceeds b, FAILED if it fails and the distance exceeds b, INDETERMINATE
  if the distance is <= b (CLAUDE.md rule "report a difference with its resolution"); a clause with no bar (an
  identity, a flag, a tolerance written into the statement, a resource measurement) is HELD / FAILED.
Guards: SolveProfileGuard(permitted=()) before any repository import, verified at 0 (and DS's own guard);
pickle.load / loads blocked (0 calls).
Command (repo root, canonical interpreter, attached, both streams captured):
  <python> -u p515_s56_degr_ladder_n5_supplement.py --eval <eval json> --root <Part C root> --predictions <file> \\
      --out <new dir> > <out>_stdout.log 2> <out>_stderr.log
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 Part C supplement (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('Part C supplement: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('Part C supplement: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_degr_ladder_supplement as DS  # noqa: E402  (installs its own guard and pickle block)
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

pickle.load, pickle.loads = _blocked_load, _blocked_loads   # re-armed after DS (counted here)

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_degr_ladder_n5_supplement_v1'
CHECKS = []
W = D.MAPPING_PARAMETERS['W']
GIB = 2.0 ** 30
TV_SOH1 = 206259.62538540162
X0_LABEL = 'x0'
ENTRIES = ('n5_no_ageing', 'n5_cycling_only', 'n5_cycling_only_notv')
REFS = ('baseline', 'notv')
DETECTOR_KEYS = ('voltage_slack', 'node_balance_slack', 'branch_flow_slack', 'flexibility_p_day_balance_slack',
                 'local_ess_day_balance_slack', 'shared_ess_day_balance_slack')


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok else ''))
    return bool(ok)


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def exit_line_in_range(log_path, log_bytes):
    """The last 'EXIT:' line inside [start, end) of an appended IPOPT log (None if absent)."""
    if not log_path or not os.path.isfile(log_path) or not isinstance(log_bytes, (list, tuple)) or len(log_bytes) != 2:
        return None
    start, end = int(log_bytes[0]), int(log_bytes[1])
    with open(log_path, 'rb') as handle:
        handle.seek(start)
        chunk = handle.read(max(0, end - start)).decode('utf-8', errors='replace')
    last = None
    for line in chunk.splitlines():
        if line.startswith('EXIT:'):
            last = line.strip()
    return last


def failures_detail(conv):
    """Per failure record: attempts with their in-range EXIT line; final status; counts."""
    out, n_line_mismatch = [], 0
    for f in conv['network_failures']:
        atts = []
        for s in f['solve_records']:
            line = exit_line_in_range(s.get('log_path'), s.get('log_bytes'))
            agrees = line is not None and s.get('exit') is not None and line == f"EXIT: {s.get('exit')}"
            n_line_mismatch += 0 if agrees else 1
            atts.append({'attempt': s.get('attempt'), 'warm_start': s.get('warm_start'),
                         'iterations': s.get('iterations'), 'exit': s.get('exit'), 'log_bytes': s.get('log_bytes'),
                         'log_file': os.path.basename(s.get('log_path') or ''), 'exit_line_in_range': line,
                         'exit_line_agrees_with_record': agrees})
        order = {'primary': 0, 'recovery': 1, 'recovery_tier2': 2}
        atts.sort(key=lambda a: order.get(a['attempt'], 9))
        final = atts[-1] if atts else {}
        out.append({'cycle': f['cycle'], 'agent': f['agent'], 'node_id': f['node_id'], 'network': f['network'],
                    'year': f['year'], 'day': f['day'], 'class': f['class'], 'termination': f['termination'],
                    'primary_termination': f['primary_termination'], 'tier2_attempted': f['tier2_attempted'],
                    'recovery_termination_field': f['recovery_termination_field'],
                    'recovered': str(f.get('class') or '').startswith('recovered'),
                    'final_attempt': final.get('attempt'), 'final_exit': final.get('exit'),
                    'final_exit_acceptable_level': final.get('exit') == 'Solved To Acceptable Level.',
                    'attempts': atts,
                    'ds_last_match_recovery_exit_line_NOT_USED': f.get('recovery_log_exit_line')})
    counts = {'n': len(out), 'recovered': sum(1 for f in out if f['recovered']),
              'not_recovered': sum(1 for f in out if not f['recovered']),
              'by_class': {}, 'by_agent': {}, 'by_final_exit': {}, 'tier2': sum(1 for f in out if f['tier2_attempted']),
              'final_at_acceptable_level': sum(1 for f in out if f['final_exit_acceptable_level']),
              'attempt_exit_line_mismatches': n_line_mismatch}
    for f in out:
        for key, val in (('by_class', f['class']), ('by_agent', f['agent']), ('by_final_exit', f['final_exit'])):
            counts[key][str(val)] = counts[key].get(str(val), 0) + 1
    return out, counts


def window_stats(files, K):
    """bar_K and S of F_noTV = I + gross; TV range over the last W cycles."""
    rec, rows = files['record'], files['rows']
    inv = rec['s56_investment']['investment_cost_eur']
    by = {r['cycle']: r for r in rows}
    fn = {k: inv + r['gross_operational_cost'] for k, r in by.items() if D._fin(r.get('gross_operational_cost'))}
    bar_n, _steps = D.bar_at(fn, K, W)
    win = [fn[k] for k in range(K - W + 1, K + 1)]
    tvw = [by[k]['terminal_salvage_value'] for k in range(K - W + 1, K + 1)]
    return {'bar_K_noTV_eur': bar_n, 'S_noTV_last_W_eur': max(win) - min(win),
            'TV_last_W_range_eur': max(tvw) - min(tvw),
            'TV_last_W_range_as_soh_spread': 0.3 * (max(tvw) - min(tvw)) / TV_SOH1}


def other_components(row_cl, x0_cl, row, x0, terms):
    tw, tx = row_cl['totals_weighted'], x0_cl['totals_weighted']
    per = {k: tx[k] - tw[k] for k in DETECTOR_KEYS}
    ident = {lab: c['totals_weighted']['generation_cost'] + c['totals_weighted']['flexibility_cost_internal']
             + c['totals_weighted']['detector_penalty_total'] - g
             for lab, c, g in (('row', row_cl, row['gross_K']), ('x0', x0_cl, x0['gross_K']))}
    det_sum = sum(tw[k] for k in DETECTOR_KEYS) - tw['detector_penalty_total']
    return {'detector_component_saving_x0_minus_row': per,
            'detector_penalty_total_saving_x0_minus_row': tx['detector_penalty_total'] - tw['detector_penalty_total'],
            'other_components_saving_evaluator': terms['other_components_saving'],
            'other_minus_detector_total_saving': terms['other_components_saving']
            - (tx['detector_penalty_total'] - tw['detector_penalty_total']),
            'gross_identity_residual_gen_plus_flex_plus_detector_minus_gross': ident,
            'detector_components_sum_minus_total_row': det_sum,
            'row_detector_components': {k: tw[k] for k in DETECTOR_KEYS + ('detector_penalty_total',)},
            'note': 'sign as recorded in component_levels_terminal.json totals_weighted (weighted, EUR)'}


def clause(name, value, ok, boundary_distance, bar, bar_name):
    if bar is None or boundary_distance is None:
        verdict = 'HELD' if ok else 'FAILED'
    elif abs(boundary_distance) <= bar:
        verdict = 'INDETERMINATE'
    else:
        verdict = 'HELD' if ok else 'FAILED'
    return {'clause': name, 'value': value, 'condition_holds': bool(ok), 'distance_to_boundary': boundary_distance,
            'bar': bar, 'bar_name': bar_name, 'verdict': verdict,
            'distance_over_bar': (abs(boundary_distance) / bar) if bar and boundary_distance is not None else None}


def range_clause(name, v, lo, hi, bar, bar_name, scale=1.0):
    d = min(v / scale - lo, hi - v / scale) * scale
    return clause(name, v, lo <= v / scale <= hi, d, bar, bar_name)


def overall(clauses):
    vs = [c['verdict'] for c in clauses]
    if 'FAILED' in vs:
        return 'FAILED'
    if 'INDETERMINATE' in vs:
        return 'INDETERMINATE'
    return 'HELD'


def verdicts(pred, ev, conv, wst):
    tab = {t['row']: t for t in ev['table']}
    pr = ev['pairs']
    ps = ev['predictions_scored']
    A, B, C, base = tab['n5_no_ageing'], tab['n5_cycling_only'], tab['n5_cycling_only_notv'], tab['baseline']
    notv = tab['notv']
    out = {}

    def put(pid, clauses, measured):
        out[pid] = {'statement': pred[pid]['statement'], 'evaluated_as': pred[pid]['evaluated_as'],
                    'on_failure': pred[pid]['on_failure'], 'clauses': clauses, 'measured': measured,
                    'verdict': overall(clauses), 'evaluator_holds': ps[pid].get('holds')}
    m = ps['M']['items']
    put('M', [clause(f'{lab}: {k}', v, v is True, None, None, None) for lab, it in m.items() for k, v in it.items()
              if k != 'A_values'], {'A_values': m['n5_no_ageing'].get('A_values')})
    s1 = ps['S1']
    put('S1', [clause('|TV_K(A)/206,259.63 - 1| <= 1e-6', s1['rel_dev_vs_206259.63'], s1['rel_dev_vs_206259.63'] <= 1e-6,
                      None, None, None),
               clause('(max - min TV over 300 cycles)/206,259.63 <= 1e-6', s1['per_cycle_range_over_206259.63'],
                      s1['per_cycle_range_over_206259.63'] <= 1e-6 and s1['per_cycle_n'] == 300, None, None, None)],
        {'TV_K_A': s1['TV_K_A'], 'per_cycle_n': s1['per_cycle_n']})
    s2 = ps['S2']
    put('S2', [clause('gross(A) <= gross(B) + V_pair(A,B)', s2['gross_A'] - s2['gross_B'], s2['A_le_B_plus_V'],
                      None, None, 'V_pair in the statement'),
               clause('gross(B) <= gross(baseline) + V_pair(B,baseline)', s2['gross_B'] - s2['gross_baseline'],
                      s2['B_le_baseline_plus_V'], None, None, 'V_pair in the statement')],
        {'gross_A_minus_gross_B': s2['gross_A'] - s2['gross_B'], 'V_pair_A_B': s2['V_pair_A_B'],
         'gross_B_minus_gross_baseline': s2['gross_B'] - s2['gross_baseline'],
         'V_pair_B_baseline': s2['V_pair_B_baseline']})
    s3 = ps['S3']
    put('S3', [clause('no-credit net saving (C) >= 131,812.11 - V_pair(C, notv)', s3['net_saving_no_credit_C'],
                      s3['C_ge_131812.11_minus_V'], None, None, 'V_pair in the statement'),
               clause('no-credit net saving (A) >= (C) - V_pair(A, C)', s3['net_saving_no_credit_A'],
                      s3['A_ge_C_minus_V'], None, None, 'V_pair in the statement')],
        {'C_minus_notv_record': s3['net_saving_no_credit_C'] - s3['net_saving_no_credit_notv_record'],
         'A_minus_C': s3['net_saving_no_credit_A'] - s3['net_saving_no_credit_C'], 'V_pair_C_notv': s3['V_pair_C_notv'],
         'V_pair_A_C': s3['V_pair_A_C'], 'V_pair_no_credit_form_C_notv': s3['V_pair_no_credit_form_C_notv'],
         'V_pair_no_credit_form_A_C': s3['V_pair_no_credit_form_A_C']})
    put('P1', [range_clause('operating saving (B) in [1,100, 1,250] kEUR', B['operating_saving'], 1100, 1250,
                            B['V_pair'], 'V_pair(B, x0)', 1e3),
               range_clause('operating saving (A) in [1,150, 1,350] kEUR', A['operating_saving'], 1150, 1350,
                            A['V_pair'], 'V_pair(A, x0)', 1e3)],
        {'B_kEUR': B['operating_saving'] / 1e3, 'A_kEUR': A['operating_saving'] / 1e3})
    soh_b = B['per_period']['2035']['soh_end']
    put('P2', [range_clause('terminal SoH (B) in [0.84, 0.92]', soh_b, 0.84, 0.92,
                            wst['n5_cycling_only']['TV_last_W_range_as_soh_spread'],
                            'SoH spread implied by the TV range over the last W cycles (proxy)'),
               range_clause('TV(B) in [90, 160] kEUR', B['TV_K'], 90, 160, wst['n5_cycling_only']['TV_last_W_range_eur'],
                            'TV range over the last W cycles', 1e3)],
        {'terminal_soh_B': soh_b, 'TV_K_B_kEUR': B['TV_K'] / 1e3})
    put('P3', [range_clause('net saving with credit (A) in [411.6, 611.6] kEUR', A['net_saving_with_credit'], 411.6,
                            611.6, A['V_pair'], 'V_pair(A, x0)', 1e3),
               range_clause('net saving with credit (B) in [245.3, 465.3] kEUR', B['net_saving_with_credit'], 245.3,
                            465.3, B['V_pair'], 'V_pair(B, x0)', 1e3),
               clause('(A) - baseline net saving >= R = 10,000', A['net_saving_with_credit'] - base['net_saving_with_credit'],
                      A['net_saving_with_credit'] - base['net_saving_with_credit'] >= P.R_EUR,
                      A['net_saving_with_credit'] - base['net_saving_with_credit'] - P.R_EUR,
                      pr['A_vs_baseline']['V_pair'], 'V_pair(A, baseline)'),
               clause('(B) - baseline net saving >= R = 10,000', B['net_saving_with_credit'] - base['net_saving_with_credit'],
                      B['net_saving_with_credit'] - base['net_saving_with_credit'] >= P.R_EUR,
                      B['net_saving_with_credit'] - base['net_saving_with_credit'] - P.R_EUR,
                      pr['B_vs_baseline']['V_pair'], 'V_pair(B, baseline)')],
        {'A_kEUR': A['net_saving_with_credit'] / 1e3, 'B_kEUR': B['net_saving_with_credit'] / 1e3,
         'baseline_kEUR': base['net_saving_with_credit'] / 1e3})
    put('P4', [range_clause('no-credit net saving (C) in [155, 305] kEUR', C['net_saving_no_credit'], 155, 305,
                            C['V_pair_no_credit_form'], 'V_pair no-credit form (C, x0)', 1e3)],
        {'C_kEUR': C['net_saving_no_credit'] / 1e3, 'notv_record_kEUR': notv['net_saving_no_credit'] / 1e3})
    p5 = ps['P5']
    put('P5', [clause(k, v, v is True, None, None, None) for k, v in p5['items'].items()],
        {'source': p5.get('source'), 'sha256': p5.get('sha256'), 'zero_solve_verified': p5.get('zero_solve_verified')})
    t = ps['T']
    put('T', [clause('launch wall <= 3.1 h', t['launch_wall_h'], t['launch_wall_h'] <= 3.1, None, None, None)]
        + [clause(f'peak RSS {k} <= 3.3 GiB', v, v <= 3.3, None, None, None)
           for k, v in t['peak_rss_gib_per_slot'].items()]
        + [clause(f'written {k} <= 2.6 GiB', v, v <= 2.6, None, None, None)
           for k, v in t['written_gib_per_evaluation'].items()], {k: t[k] for k in t if k not in (
            'statement', 'evaluated_as', 'on_failure', 'holds')})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out_dir = _abs(args.out)
    if os.path.exists(out_dir):
        log(f'REFUSED: {out_dir} exists (write-once)')
        return 2
    os.makedirs(out_dir)
    res = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
           'started_utc': datetime.now(timezone.utc).isoformat(), 'interpreter': sys.executable,
           'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                                      text=True).stdout.strip(),
           'formulas': __doc__,
           'objective_convention': ('EUR of total discounted planning cost at K = 300, discount rate 2 %, record level '
                                    '2.0 (paper 1x); gross = gross_operational_cost (settlement excluded); TV = credit '
                                    'at K; F = I + gross - TV (map_record); F_noTV = I + gross; savings = x0 minus row')}
    try:
        ev_path = _abs(args.eval)
        ev = D.load_json(ev_path)
        pred_path = _abs(args.predictions)
        res['inputs'] = {'eval': {'path': os.path.relpath(ev_path, REPO), 'sha256': D.sha256_file(ev_path)},
                         'predictions': {'path': os.path.relpath(pred_path, REPO), 'sha256': D.sha256_file(pred_path)}}
        ck('evaluator output: real mode, every check held', ev.get('n_failed') == 0 and ev.get('dry_run') is False,
           [ev.get('n_checks'), ev.get('n_failed'), ev.get('dry_run')])
        root = _abs(args.root)
        pal = D.load_json(os.path.join(root, 'predictions_at_launch.json'))
        ck('predictions file sha256 == predictions_at_launch.json', pal['sha256'] == res['inputs']['predictions'][
            'sha256'], [pal['sha256'], res['inputs']['predictions']['sha256']])
        rows = ev['rows']
        tab = {t['row']: t for t in ev['table']}
        x0 = rows[X0_LABEL]
        conv, fails, counts, wst, other = {}, {}, {}, {}, {}
        x0_cl = D.load_json(os.path.join(_abs(x0['eval_dir']), 'component_levels_terminal.json'))
        for lab in (X0_LABEL,) + REFS + ENTRIES:
            r = rows[lab]
            ed = _abs(r['eval_dir'])
            c = DS.convergence(lab, ed, {'gates_pass': r['gates_pass'], 'F_set': r['F']})
            fails[lab], counts[lab] = failures_detail(c)
            c = {k: v for k, v in c.items() if k != 'network_failures'}
            conv[lab] = c
            files = D.read_eval_files(ed)
            wst[lab] = window_stats(files, c['K'])
            ck(f'{lab}: DS k* == evaluator k* (exit view read cycle)', c['k_star'] == r['convergence']['k_star'],
               [c['k_star'], r['convergence']['k_star']])
            ck(f'{lab}: failure count == record classes (recovered + unrecovered + not_attempted + indeterminate); every '
               f'attempt EXIT line in its byte range == the solve record exit',
               counts[lab]['n'] == sum(int(c['network_failure_classes'].get(k) or 0) for k in (
                   'recovered', 'unrecovered', 'not_attempted', 'indeterminate'))
               and counts[lab]['attempt_exit_line_mismatches'] == 0,
               [counts[lab]['n'], c['network_failure_classes'], counts[lab]['attempt_exit_line_mismatches']])
            if lab != X0_LABEL:
                cl = D.load_json(os.path.join(ed, 'component_levels_terminal.json'))
                other[lab] = other_components(cl, x0_cl, r, x0, tab[lab])
                o = other[lab]
                ck(f'{lab}: gross == generation + flexibility + detector_penalty_total (row and x0, 1e-3 EUR); the '
                   f'residual "other" == the detector-penalty saving (1e-6 EUR)',
                   all(abs(v) <= 1e-3 for v in o['gross_identity_residual_gen_plus_flex_plus_detector_minus_gross']
                       .values()) and abs(o['other_minus_detector_total_saving']) <= 1e-6,
                   [o['gross_identity_residual_gen_plus_flex_plus_detector_minus_gross'],
                    o['other_minus_detector_total_saving']])
        res['convergence'] = conv
        res['window_noTV_and_TV'] = wst
        res['failures'] = fails
        res['failure_counts'] = counts
        res['other_components'] = other
        # pairs with resolution (evaluator differences; DS bars)
        pr = {}
        for name, p in ev['pairs'].items():
            a, b = p['a'], p['b']
            bk = (conv[a]['bar_K_eur'] or 0) + (conv[b]['bar_K_eur'] or 0)
            bkn = (wst[a]['bar_K_noTV_eur'] or 0) + (wst[b]['bar_K_noTV_eur'] or 0)
            pr[name] = {'a': a, 'b': b, 'd_net_saving_with_credit': p['d_net_saving_with_credit'],
                        'd_net_saving_no_credit': p['d_net_saving_no_credit'],
                        'd_operating_saving': p['d_operating_saving'], 'd_TV': p['d_TV'], 'V_pair': p['V_pair'],
                        'V_pair_no_credit_form': p['V_pair_no_credit_form'],
                        'terminal_step_sum_eur': conv[a]['terminal_step_eur'] + conv[b]['terminal_step_eur'],
                        'bar_K_sum_eur': bk, 'bar_K_noTV_sum_eur': bkn,
                        'abs_d_net_with_credit_over_V_pair': abs(p['d_net_saving_with_credit']) / p['V_pair'],
                        'abs_d_net_no_credit_over_V_pair_no_credit_form':
                            abs(p['d_net_saving_no_credit']) / p['V_pair_no_credit_form'],
                        'abs_d_net_with_credit_over_terminal_step_sum':
                            abs(p['d_net_saving_with_credit'])
                            / (conv[a]['terminal_step_eur'] + conv[b]['terminal_step_eur'])}
        res['pairs_with_resolution'] = pr
        # (A) specific
        A = tab['n5_no_ageing']
        res['A_checks'] = {'D_solved_per_period': {y: p['D_solved'] for y, p in A['per_period'].items()},
                           'soh_end_per_period': {y: p['soh_end'] for y, p in A['per_period'].items()},
                           'tv_per_cycle': A['tv_per_cycle'], 'kappa_readback': A['tv_flag_readback'],
                           'kappa_note': 'salvage_objective_kappa (shared_energy_storage_data.py:931, Param initialised '
                                         '0.0 at build, set to a/sigma when TV is in the objective) read back from '
                                         's56_cost_breakdown.json; P5 kappa_at_build 0.0 is the same Param before set'}
        ck('(A): D_solved == 0 and SoH == 1 exactly in both planning periods; TV range over 300 cycles == 0; kappa '
           'built on every node and == a/sigma',
           all(v == 0.0 for v in res['A_checks']['D_solved_per_period'].values())
           and all(v == 1.0 for v in res['A_checks']['soh_end_per_period'].values())
           and A['tv_per_cycle']['range'] == 0.0 and A['tv_per_cycle']['n'] == 300
           and A['tv_flag_readback']['kappa_built_nodes'] == ['5', '7', '9']
           and A['tv_flag_readback']['kappa_equals_a_over_sigma_where_built'] is True, res['A_checks'])
        # resources
        lr = D.load_json(os.path.join(root, 'launches', 'launch_001.json'))
        disk = {'root': {'path': os.path.relpath(root, REPO), 'du_k': DS.du_k(root),
                         'apparent_bytes': DS.apparent_bytes(root)}}
        per_entry = {}
        for lab in ENTRIES:
            r = rows[lab]
            ent = {'eval_dir_du_k': DS.du_k(_abs(r['eval_dir'])), 'p56a': {}}
            for p in r['resources']['p56a_dirs']:
                pa = _abs(p)
                ent['p56a'][os.path.basename(p)] = {'path': p, 'du_k': DS.du_k(pa) if os.path.isdir(pa) else None,
                                                    'apparent_bytes': DS.apparent_bytes(pa) if os.path.isdir(pa)
                                                    else None}
                disk[os.path.basename(p)] = ent['p56a'][os.path.basename(p)]
            ent['written_gib_du'] = (ent['eval_dir_du_k'] + sum(v['du_k'] or 0 for v in ent['p56a'].values())) \
                * 1024 / GIB
            ent['wait4_ru_maxrss_gib'] = conv[lab]['child_ru_maxrss_gib']
            ent['wall_s_parent_view'] = conv[lab]['child_wall_s']
            per_entry[lab] = ent
        tot_k = sum(v['du_k'] or 0 for v in disk.values())
        tot_b = sum(v['apparent_bytes'] or 0 for v in disk.values())
        stderr_p = os.path.join(root, 'launch_001_stderr.log')
        stdout_p = os.path.join(root, 'launch_001_stdout.log')
        with open(stdout_p) as handle:
            last = handle.read().strip().splitlines()[-1]
        res['resources'] = {'launch_wall_s': lr.get('wall_s'), 'launch_wall_h': lr.get('wall_s') / 3600.0,
                            'launch_started_utc': (lr.get('lock') or {}).get('started_utc'),
                            'launch_record_exit_codes': {r['label']: r.get('exit_code') for r in lr['records']},
                            'launch_stderr_bytes': os.path.getsize(stderr_p), 'launch_stdout_last_line': last,
                            'per_entry': per_entry, 'disk': disk, 'disk_written_du_gib': tot_k * 1024 / GIB,
                            'disk_written_apparent_gib': tot_b / GIB,
                            'disk_note': 'root includes the frozen spec, predictions_at_launch.json and the launch '
                                         'logs (< 100 KiB)'}
        ck('launch record: every child exit_code 0 (int of the recorded text); launch stderr 0 B',
           all(int(v) == 0 for v in res['resources']['launch_record_exit_codes'].values())
           and res['resources']['launch_stderr_bytes'] == 0, res['resources']['launch_record_exit_codes'])
        # manifests
        mans = [DS.verify_manifest(os.path.join(root, 'launches', 'launch_001_manifest_sha256.json'), root)]
        for lab in ENTRIES:
            mans.append(DS.verify_manifest(os.path.join(_abs(rows[lab]['eval_dir']), 'child_manifest_sha256.json'),
                                           REPO))
        res['manifest_verification'] = mans
        for mv in mans:
            ck(f'manifest {mv["manifest"]}: every entry re-hashed on disk', mv['n_mismatch_or_absent'] == 0, mv)
        pred = D.load_json(pred_path)['predictions']
        res['prediction_verdicts'] = verdicts(pred, ev, conv, wst)
        ck('every prediction id scored; verdict consistent with the evaluator holds where no clause is indeterminate',
           set(res['prediction_verdicts']) == set(pred)
           and all((v['verdict'] == 'HELD') == (v['evaluator_holds'] is True)
                   for v in res['prediction_verdicts'].values() if v['verdict'] != 'INDETERMINATE'),
           {k: [v['verdict'], v['evaluator_holds']] for k, v in res['prediction_verdicts'].items()})
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, D.Refused) as error:
        import traceback
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
        ck('supplement ran without error', False, res['error'])
    res['ds_checks'] = DS.CHECKS
    ck('DS.convergence checks all held (terminal ratio == rule_ten; F(K) == evaluator F; f_series identity; joins)',
       all(c['ok'] for c in DS.CHECKS) and len(DS.CHECKS) > 0, [c for c in DS.CHECKS if not c['ok']])
    g, gds = GUARD.verify(0), DS.GUARD.verify(0)
    res['guards'] = {'own_verify_0': g, 'p515_s56_degr_ladder_supplement_verify_0': gds}
    res['pickle_counts'] = {'own': dict(PICKLE_COUNTS), 'ds': dict(DS.PICKLE_COUNTS)}
    ck('zero solves: both guards verified at 0; pickle load / loads 0',
       not g and not gds and not any(PICKLE_COUNTS.values()) and not any(DS.PICKLE_COUNTS.values()), res['guards'])
    res['checks'] = CHECKS
    res['n_checks'] = len(CHECKS)
    res['n_failed'] = sum(1 for c in CHECKS if not c['ok'])
    res['finished_utc'] = datetime.now(timezone.utc).isoformat()
    with open(os.path.join(out_dir, 'degr_ladder_n5_supplement.json'), 'x') as handle:
        GRIO.dump(res, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)
    for lab, c in (res.get('convergence') or {}).items():
        w = res['window_noTV_and_TV'][lab]
        fc = res['failure_counts'][lab]
        log(f"{lab:>21}: k* {c['k_star']}; step/threshold {c['terminal_step_over_threshold']:.3e} "
            f"({c['terminal_step_eur']:.2f} / {c['threshold_eur']:.2f}); bar_K {c['bar_K_eur']:.2f} S {c['S_last_W_eur']:.2f}"
            f"; noTV bar {w['bar_K_noTV_eur']:.2f} S {w['S_noTV_last_W_eur']:.2f}; F(k*)-F(K) "
            f"{c['F_k_star_minus_F_K']:.2f}; failures {fc['n']} rec {fc['recovered']} unrec {fc['not_recovered']} "
            f"tier2 {fc['tier2']} acceptable-final {fc['final_at_acceptable_level']}; ESSO events "
            f"{c['esso_recovery_events_lines']}")
    for pid, p in (res.get('prediction_verdicts') or {}).items():
        log(f'{pid}: {p["verdict"]}')
    log(f"{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks hold")
    return 0 if res['n_failed'] == 0 else 3


if __name__ == '__main__':
    sys.exit(main())
