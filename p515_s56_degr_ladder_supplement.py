"""P5.15 S56 D1d -- ZERO-SOLVE SUPPLEMENT to the degradation-ladder evaluation (p515_s56_degr_ladder_eval.py): the
convergence, failure, resource and prediction columns the evaluator does not compute, from the preserved artefacts of
the same records. Read-only on every input; writes only --out (a NEW directory).

INPUTS: --eval <the evaluator's degr_ladder_eval.json> (its rows name every eval dir: x0, baseline, no_ageing,
cycling_only; its table gives the margins); --root (the ladder campaign root); --predictions (the Planner's file);
--p56a (the P56A working dirs of the two ladder arms, for disk and IPOPT logs).

REUSED BY IMPORT (never reimplemented): p515_s56_search_driver (D): read_eval_files, f_series, would_be_certification_
cycle, bar_at, triangle_bound, guards_exact, solve_profile_reconciliation, map_record (exit view at k*), MAPPING_
PARAMETERS; p515_s56_search_policy (P): v_pair, R_EUR; gate_result_io (GRIO): the shared writer.

FORMULAS (K = record cap = 300; W = D.MAPPING_PARAMETERS['W'] = 10; required = record required_consecutive_cycles):
  k*               = D.would_be_certification_cycle(rows, required) (first cycle with consecutive_converged_cycles >=
                     required; the certification stop is disabled in these runs, so k* is the would-be cycle)
  terminal step    = row K objective_change_abs; threshold = row K objective_tolerance; ratio = step / threshold
                     (checked equal to record.rule_ten.terminal_step_over_threshold); |F(K) - F(K-1)| from D.f_series
  bar_K            = D.bar_at(F, K, W) (max |F(k) - F(k-1)| over the last W cycles); S = max - min F over the last W
  exit view at k*  = D.map_record(files, 'exit', read_cycle=k*): F(k*), its bar
  gates            = map_record settled gates_pass (from the evaluator row) AND every D.guards_exact flag
  solve identity   = record.solve_profile.identity_holds (and D.solve_profile_reconciliation)
  unrecovered      = record.network_failures_summary.classes: unrecovered + not_attempted + indeterminate (the SP
                     evaluator's definition); each network_failures_s39_D.jsonl record joined to its
                     network_ipopt_solve_records.jsonl attempts (same network / year / day / round = cycle) with exit
                     and iterations; the recovery attempt's IPOPT log EXIT line read beside (P56A logs)
  ESSO events      = lines of esso_recovery_events_s39_D.jsonl (and record n_esso_recovery_events)
  ladder diff      = margin(A) - margin(B) = F_set(B) - F_set(A); resolution bars: V_pair(A, B) = P.v_pair(V_A, V_B)
                     (S_A + S_B + |PR_A - PR_B| + G_A + G_B), the sum of terminal steps, the sum of bar_K; |diff| / bar
  resources        = launch record wall_s (launches/launch_001.json); per child wait4 ru_maxrss (bytes, macOS) and
                     record peak_rss; disk = du -sk and apparent bytes of --root and each --p56a dir
  manifests        = every entry of launches/launch_001_manifest_sha256.json and of each child_manifest_sha256.json
                     re-hashed on disk (0 mismatches required)
PREDICTIONS: each scored HELD / FAILED against its `evaluated_as`, with the measured numbers.
Guards: SolveProfileGuard(permitted=()) before any repository import, verified at 0; pickle.load / loads blocked.
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 D1d degradation-ladder supplement (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('degradation-ladder supplement: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('degradation-ladder supplement: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_degr_ladder_supplement_v1'
CHECKS = []
W = D.MAPPING_PARAMETERS['W']
GIB = 2.0 ** 30
BAND = 3000.0


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok else ''))
    return bool(ok)


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def _jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def du_k(path):
    out = subprocess.run(['du', '-sk', path], capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def apparent_bytes(path):
    return sum(os.path.getsize(os.path.join(r, n)) for r, _d, ns in os.walk(path) for n in ns)


def ipopt_exit_line(log_path):
    if not log_path or not os.path.isfile(log_path):
        return None
    last = None
    with open(log_path, errors='replace') as handle:
        for line in handle:
            if line.startswith('EXIT:'):
                last = line.strip()
    return last


def convergence(label, eval_dir, evaluator_row):
    files = D.read_eval_files(eval_dir)
    rec, rows = files['record'], files['rows']
    K = rec['cap']
    required = int((rec.get('certification') or {}).get('required_consecutive_cycles')
                   or rec.get('required_consecutive_cycles'))
    _inv, F, bad = D.f_series(rec, rows)
    by = {r['cycle']: r for r in rows}
    k_star = D.would_be_certification_cycle(rows, required)
    step, thr = by[K]['objective_change_abs'], by[K]['objective_tolerance']
    ratio = step / thr
    bar_K, _steps = D.bar_at(F, K, W)
    window = [F[k] for k in range(K - W + 1, K + 1)]
    ev = D.map_record(files, P.DEPTH_EXIT, read_cycle=k_star) if k_star else {}
    guards = D.guards_exact(rec, files)
    recon = D.solve_profile_reconciliation(rec, files)
    nfs = rec.get('network_failures_summary') or {}
    classes = nfs.get('classes') or {}
    esso_lines = files.get('esso_recovery_events')
    nf_path = os.path.join(eval_dir, 'network_failures_s39_D.jsonl')
    nf_records = _jsonl(nf_path) if os.path.isfile(nf_path) else []
    solves = _jsonl(os.path.join(eval_dir, 'network_ipopt_solve_records.jsonl'))
    exits = {}
    for s in solves:
        exits[s.get('exit')] = exits.get(s.get('exit'), 0) + 1
    failures = []
    for f in nf_records:
        att = [s for s in solves if s.get('network') == f.get('network_name') and str(s.get('year')) == str(f.get('year'))
               and s.get('day') == f.get('day') and s.get('round') == f.get('cycle')]
        failures.append({
            'cycle': f.get('cycle'), 'agent': f.get('agent'), 'node_id': f.get('node_id'),
            'network': f.get('network_name'), 'year': f.get('year'), 'day': f.get('day'),
            'primary_termination': f.get('primary_termination'), 'recovery_attempted': f.get('recovery_attempted'),
            'recovery_termination_field': f.get('recovery_termination'), 'tier2_attempted': f.get('tier2_attempted'),
            'termination': f.get('termination'), 'class': f.get('class'),
            'solve_records': [{k: s.get(k) for k in ('attempt', 'warm_start', 'iterations', 'exit', 'mu_final',
                                                     'floor_status', 'log_path', 'log_bytes')} for s in att],
            'recovery_log_exit_line': next((ipopt_exit_line(s.get('log_path')) for s in att
                                            if s.get('attempt') == 'recovery'), None)})
    unrecovered = (classes.get('unrecovered') or 0) + (classes.get('not_attempted') or 0) + \
        (classes.get('indeterminate') or 0)
    rus = D.load_json(os.path.join(eval_dir, 'wait4_rusage.json')) if os.path.isfile(
        os.path.join(eval_dir, 'wait4_rusage.json')) else None
    out = {
        'label': label, 'eval_dir': os.path.relpath(eval_dir, REPO), 'K': K, 'cycles_run': rec.get('cycles_run'),
        'exit_code': files.get('exit_code'), 'required_consecutive_cycles': required, 'k_star': k_star,
        'terminal_step_eur': step, 'threshold_eur': thr, 'terminal_step_over_threshold': ratio,
        'rule_ten': rec.get('rule_ten'), 'dF_terminal_abs': abs(F[K] - F[K - 1]), 'F_K': F[K], 'bar_K_eur': bar_K,
        'S_last_W_eur': max(window) - min(window), 'triangle_K_eur': D.triangle_bound(rows, K, W),
        'exit_view_at_k_star': {k: ev.get(k) for k in ('status', 'F', 'bar', 'read_cycle', 'read_at')},
        'F_k_star_minus_F_K': (ev.get('F') - F[K]) if D._fin(ev.get('F')) else None,
        'recourse_identity_bad_cycles': bad,
        'gates_pass_settled': evaluator_row.get('gates_pass'), 'guards_exact': guards,
        'solve_profile': {k: (rec.get('solve_profile') or {}).get(k) for k in
                          ('observed', 'identity_holds', 'base_solves', 'retry_solves_credited', 'expected_solves')},
        'solve_profile_reconciliation': recon, 'local_solve_failures': rec.get('local_solve_failures'),
        'network_failure_classes': classes, 'n_network_failure_blocks': nfs.get('n_blocks'),
        'network_failures': failures, 'unrecovered': unrecovered,
        'esso_recovery_events_lines': None if esso_lines is None else len(esso_lines),
        'n_esso_recovery_events_record': nfs.get('n_esso_recovery_events'),
        'ipopt_exits_all_rounds': exits, 'n_network_solve_records': len(solves),
        'certification_record': rec.get('certification'),
        'settled_stop_disabled': rec.get('s56_settled_stop_disabled'),
        'wait4_rusage': rus, 'peak_rss_record': rec.get('peak_rss'),
        'child_ru_maxrss_gib': (rus['rusage']['ru_maxrss'] / GIB) if rus else None,
        'child_wall_s': rus.get('wall_s_parent_view') if rus else None}
    ck(f'{label}: terminal ratio = record rule_ten ratio (exact)',
       (rec.get('rule_ten') or {}).get('terminal_step_over_threshold') == ratio,
       [ratio, (rec.get('rule_ten') or {}).get('terminal_step_over_threshold')])
    ck(f'{label}: F(K) (D.f_series) = evaluator F_set', F[K] == evaluator_row.get('F_set'),
       [F[K], evaluator_row.get('F_set')])
    ck(f'{label}: f_series recourse == gross - TV every cycle', not bad, bad[:10])
    ck(f'{label}: failure records joined to their solve records (primary + recovery each)',
       all(len(f['solve_records']) >= 2 for f in failures), [len(f['solve_records']) for f in failures])
    return out


def verify_manifest(path, base):
    m = D.load_json(path)
    bad, n = [], 0
    for rel, h in m.items():
        p = os.path.join(base, rel)
        n += 1
        if not os.path.isfile(p) or _sha(p) != h:
            bad.append(rel)
    return {'manifest': os.path.relpath(path, REPO), 'n_entries': n, 'n_mismatch_or_absent': len(bad),
            'mismatch_first': bad[:10]}


def score(pred, q):
    out = {}

    def put(pid, ok, measured):
        out[pid] = {'statement': pred[pid]['statement'], 'evaluated_as': pred[pid]['evaluated_as'],
                    'on_failure': pred[pid]['on_failure'], 'measured': measured, 'outcome': 'HELD' if ok else 'FAILED'}
    arms = ('no_ageing', 'cycling_only')
    m_meas = {'launcher_exit_code': q['launcher_exit'], 'per_arm': {}}
    m_ok = q['launcher_exit']['launch_record_both_exit_0']
    for a in arms:
        c = q['conv'][a]
        per = {'cycles_run': c['cycles_run'], 'cycles_run_eq_300': c['cycles_run'] == 300,
               'gates_pass_settled': c['gates_pass_settled'], 'guards_exact_all': all(c['guards_exact'].values()),
               'solve_identity_holds': c['solve_profile']['identity_holds'] is True,
               'unrecovered': c['unrecovered'], 'esso_recovery_events': c['esso_recovery_events_lines'],
               'n_esso_recovery_events_record': c['n_esso_recovery_events_record'],
               'recovered_network_failures': c['network_failure_classes'].get('recovered')}
        m_meas['per_arm'][a] = per
        m_ok = m_ok and per['cycles_run_eq_300'] and per['gates_pass_settled'] is True and per['guards_exact_all'] \
            and per['solve_identity_holds'] and per['unrecovered'] == 0 and per['esso_recovery_events'] == 0 \
            and per['n_esso_recovery_events_record'] == 0
    put('M', m_ok, m_meas)
    mg = q['margin']
    d1 = mg['cycling_only'] - mg['baseline']
    d2 = mg['no_ageing'] - mg['cycling_only']
    put('S1', d1 > -BAND, {'margin_cycling_only': mg['cycling_only'], 'margin_baseline': mg['baseline'],
                            'difference': d1, 'threshold': -BAND})
    put('S2', d2 > -BAND, {'margin_no_ageing': mg['no_ageing'], 'margin_cycling_only': mg['cycling_only'],
                            'difference': d2, 'threshold': -BAND})
    put('Q1', 30000.0 <= mg['cycling_only'] <= 80000.0, {'margin_cycling_only': mg['cycling_only'],
                                                           'range': [30000.0, 80000.0]})
    put('Q2', 50000.0 <= mg['no_ageing'] <= 115000.0, {'margin_no_ageing': mg['no_ageing'],
                                                         'range': [50000.0, 115000.0]})
    thr = P.R_EUR + BAND
    put('Q3', all(mg[a] > thr for a in arms), {a: mg[a] for a in arms} | {'threshold': thr})
    ag = q['ageing']
    na_soh = [b['soh_end'] for b in ag['no_ageing']['per_block']]
    co = ag['cycling_only']
    q4a = all(abs(s - 1.0) <= 1e-9 for s in na_soh)
    q4b = 0.84 <= co['per_block'][-1]['soh_end'] <= 0.91 and co['per_block'][-1]['block_year'] == 2035
    q4c = co['floor_binds'] == 'never'
    put('Q4', q4a and q4b and q4c, {'no_ageing_soh_end_per_block': na_soh, 'no_ageing_all_1_within_1e-9': q4a,
                                    'cycling_only_soh_end_2035': co['per_block'][-1]['soh_end'],
                                    'cycling_only_min_soh': co['min_soh'], 'cycling_only_in_[0.84,0.91]': q4b,
                                    'cycling_only_floor_binds': co['floor_binds'], 'floor_not_binding': q4c})
    efc_thr = 0.8528 - 0.03
    q5 = {a: ag[a]['EFC_per_day_pv'] for a in arms}
    q5ok = all(v >= efc_thr for v in q5.values()) and abs(ag['no_ageing']['AE_pv'] - 1.0) <= 1e-12 \
        and 0.88 <= ag['cycling_only']['AE_pv'] <= 0.96
    put('Q5', q5ok, {'EFC_per_day_pv': q5, 'EFC_threshold': efc_thr, 'AE_pv_no_ageing': ag['no_ageing']['AE_pv'],
                     'AE_pv_cycling_only': ag['cycling_only']['AE_pv'], 'AE_cycling_only_range': [0.88, 0.96]})
    tv = {a: q['TV'][a] for a in arms}
    put('Q6', all(abs(v) < 1.0 for v in tv.values()), {'TV_K': tv, 'value_i_eq_value_noTV': q['value_i_eq_noTV']})
    r = q['resources']
    rss = {a: q['conv'][a]['child_ru_maxrss_gib'] for a in arms}
    q7 = {'launch_wall_h': r['launch_wall_s'] / 3600.0, 'wall_range_h': [2.3, 3.1], 'child_ru_maxrss_gib': rss,
          'rss_limit_gib': 3.5, 'disk_written_gib_du': r['disk_written_du_gib'],
          'disk_written_gib_apparent': r['disk_written_apparent_gib'], 'disk_range_gib': [4.4, 5.5]}
    q7['wall_ok'] = 2.3 <= q7['launch_wall_h'] <= 3.1
    q7['rss_ok'] = all(v <= 3.5 for v in rss.values())
    q7['disk_ok'] = 4.4 <= r['disk_written_du_gib'] <= 5.5
    put('Q7', q7['wall_ok'] and q7['rss_ok'] and q7['disk_ok'], q7)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--p56a', action='append', default=[])
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out_dir = _abs(args.out)
    if os.path.exists(out_dir):
        log(f'REFUSED: {out_dir} exists (write-once)')
        return 2
    os.makedirs(out_dir)
    res = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': _sha(os.path.abspath(__file__)),
           'started_utc': datetime.now(timezone.utc).isoformat(),
           'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                                      text=True).stdout.strip(),
           'formulas': __doc__,
           'objective_convention': ('EUR of total discounted cost at K = 300; F = I + gross - TV, gross = '
                                    'gross_operational_cost (settlement excluded), TV in the objective (convention '
                                    '(i)); margin = value_i - I = -(F_set(x) - F_set(x0))')}
    try:
        ev_path = _abs(args.eval)
        ev = D.load_json(ev_path)
        res['inputs'] = {'eval': {'path': os.path.relpath(ev_path, REPO), 'sha256': _sha(ev_path)},
                         'predictions': {'path': args.predictions, 'sha256': _sha(_abs(args.predictions))}}
        ck('evaluator output: every check held', ev.get('n_failed') == 0, [ev.get('n_checks'), ev.get('n_failed')])
        root = _abs(args.root)
        pal = D.load_json(os.path.join(root, 'predictions_at_launch.json'))
        ck('predictions file sha256 = predictions_at_launch.json', pal['sha256'] == res['inputs']['predictions'][
            'sha256'], [pal['sha256'], res['inputs']['predictions']['sha256']])
        res['predictions_at_launch'] = pal
        rows = {r['label']: r for r in [ev['x0']] + ev['rows']}
        table = {t['arm']: t for t in ev['table']}
        conv = {lab: convergence(lab, _abs(r['eval_dir']), r) for lab, r in rows.items()}
        res['convergence'] = conv
        # ladder differences
        diffs = {}
        for a, b in (('cycling_only', 'baseline'), ('no_ageing', 'cycling_only'), ('no_ageing', 'baseline')):
            d = table[a]['margin_value_minus_I'] - table[b]['margin_value_minus_I']
            dF = rows[b]['F_set'] - rows[a]['F_set']
            vp = P.v_pair(rows[a]['V'], rows[b]['V'])
            ts = conv[a]['terminal_step_eur'] + conv[b]['terminal_step_eur']
            bk = conv[a]['bar_K_eur'] + conv[b]['bar_K_eur']
            diffs[f'{a} - {b}'] = {'margin_difference': d, 'F_set_B_minus_F_set_A': dF, 'V_pair': vp,
                                   'abs_over_V_pair': abs(d) / vp, 'terminal_step_sum': ts, 'abs_over_terminal_step_sum':
                                   abs(d) / ts, 'bar_K_sum': bk, 'abs_over_bar_K_sum': abs(d) / bk,
                                   'gross_difference_B_minus_A': rows[b]['gross'] - rows[a]['gross']}
            ck(f'ladder {a} - {b}: margin difference = F_set(B) - F_set(A) (1e-6 EUR)', abs(d - dF) <= 1e-6, [d, dF])
        res['ladder_differences'] = diffs
        res['relaxation_order_gross'] = {
            'gross_no_ageing <= gross_cycling_only': rows['no_ageing']['gross'] <= rows['cycling_only']['gross'],
            'gross_cycling_only <= gross_baseline': rows['cycling_only']['gross'] <= rows['baseline']['gross']}
        # resources
        lr = D.load_json(os.path.join(root, 'launches', 'launch_001.json'))
        p56a = [_abs(p) for p in args.p56a]
        disk = {'root': {'path': os.path.relpath(root, REPO), 'du_k': du_k(root), 'apparent_bytes': apparent_bytes(root)}}
        for p in p56a:
            disk[os.path.basename(p)] = {'path': os.path.relpath(p, REPO), 'du_k': du_k(p),
                                         'apparent_bytes': apparent_bytes(p)}
        tot_k = sum(v['du_k'] for v in disk.values())
        tot_b = sum(v['apparent_bytes'] for v in disk.values())
        res['resources'] = {'launch_wall_s': lr.get('wall_s'), 'launch_started_utc': (lr.get('lock') or {}).get(
            'started_utc'), 'launch_records_exit_codes': [r.get('exit_code') for r in lr.get('records') or []],
            'disk': disk, 'disk_written_du_gib': tot_k * 1024 / GIB, 'disk_written_apparent_gib': tot_b / GIB,
            'disk_note': 'root includes the pre-launch frozen spec and predictions_at_launch.json (< 20 KiB)'}
        stderr_p = os.path.join(root, 'launch_001_stderr.log')
        stdout_p = os.path.join(root, 'launch_001_stdout.log')
        last = open(stdout_p).read().strip().splitlines()[-1]
        launcher = {'launcher_exit_code_artefact': None,
                    'launcher_exit_code_reported': '0 (the author\'s Terminal echo "launch 001 exit 0", TASKS.md D1c; '
                                                   'the echo is not written to a file)',
                    'launch_stderr_bytes': os.path.getsize(stderr_p), 'launch_stdout_last_line': last,
                    # the launch record stores each child's exit_code as the TEXT '0' (driver convention): int() it
                    'launch_record_exit_code_types': [type(r.get('exit_code')).__name__ for r in lr.get('records') or []],
                    'launch_record_both_exit_0': [int(r.get('exit_code')) for r in lr.get('records') or []] == [0, 0]}
        # manifests
        mans = [verify_manifest(os.path.join(root, 'launches', 'launch_001_manifest_sha256.json'), root)]
        for lab in ('no_ageing', 'cycling_only'):
            mans.append(verify_manifest(os.path.join(_abs(rows[lab]['eval_dir']), 'child_manifest_sha256.json'), REPO))
        res['manifest_verification'] = mans
        for m in mans:
            ck(f'manifest {m["manifest"]}: every entry re-hashed on disk', m['n_mismatch_or_absent'] == 0, m)
        q = {'launcher_exit': launcher, 'conv': conv,
             'margin': {a: table[a]['margin_value_minus_I'] for a in table},
             'ageing': {a: table[a] for a in table}, 'TV': {a: table[a]['TV'] for a in table},
             'value_i_eq_noTV': {a: table[a]['value_i'] == table[a]['value_noTV'] for a in table},
             'resources': res['resources']}
        pred = D.load_json(_abs(args.predictions))['predictions']
        res['predictions_scored'] = score(pred, q)
        res['launcher'] = launcher
    except (OSError, ValueError, KeyError, TypeError, D.Refused) as error:
        import traceback
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
        ck('supplement ran without error', False, res['error'])
    g = GUARD.verify(0)
    res['guard_verify_0'] = g
    res['pickle_counts'] = dict(PICKLE_COUNTS)
    ck('zero solves: guard verified at 0; pickle load / loads 0', not g and not any(PICKLE_COUNTS.values()),
       {'guard': g, 'pickle': PICKLE_COUNTS})
    res['checks'] = CHECKS
    res['n_checks'] = len(CHECKS)
    res['n_failed'] = sum(1 for c in CHECKS if not c['ok'])
    res['finished_utc'] = datetime.now(timezone.utc).isoformat()
    with open(os.path.join(out_dir, 'degr_ladder_supplement.json'), 'x') as handle:
        GRIO.dump(res, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)
    for pid, p in (res.get('predictions_scored') or {}).items():
        log(f'{pid}: {p["outcome"]}')
    log(f"{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks hold")
    return 0 if res['n_failed'] == 0 else 3


if __name__ == '__main__':
    sys.exit(main())
