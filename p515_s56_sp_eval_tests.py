"""P5.15 S56 order 7b-3 -- zero-solve tests of p515_s56_sp_eval.py (the SP evaluator).

  T1  end-to-end on the committed SP smoke (x0, cap 3; p515_s56_sp_eval.py CLI in a child, attached): exit 0, every
      check ok; the values the smoke report (P5_15_S56_SP_SMOKE_REPORT.md) states: gross(3) 890,819,080.84 EUR, total
      = I + gross - TV exactly, IPOPT iterations 3,677 / 2,881 / 2,231, cycle walls 392.0 / 271.9 / 218.5 s, terminal
      phase 581.0 s, peak tree RSS 15.51 GiB in the terminal phase; k* None and not settled (K = 3 < W); the clone-only
      IPOPT inventory equals the smoke's committed run_x0_ipopt_logs_sha256.json file by file
  T2  the evaluator's S expression equals D.map_record's settled V['S'] bitwise on three committed EV settled records
  T3  certification_view on synthetic rows (k*, last window, a reset, K < W)
  T4  tail_view on synthetic tail state and solve records
  T5  ipopt_view: per-round sums, non-optimal count, live mismatch detection
  T6  wall_view on synthetic walls (means, other_s)
  T7  rss_view on synthetic samples (phases, peak-reached cycle)
  T8  score_predictions / score_post_smoke on synthetic quantities (boundaries, the sign flag, the
      certification-status fallback)
  T9  refusals: --out exists (exit 2, nothing written); a missing input (exit 2, nothing written)
  T10 SolveProfileGuard(permitted=()) verify(0) in this process; pickle blocked (0)

Writes only --out (a NEW directory): sp_eval_tests.json and the T1 child's evaluation and logs.
Usage: python -u p515_s56_sp_eval_tests.py --out data/SRP1/Results/P515S56/sp_eval_tests_v1
Exit 0 all pass; 1 a test failed; 2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

import p515_s56_sp_eval as E  # noqa: E402  (installs its SolveProfileGuard and the pickle block before any import)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

D, P = E.D, E.P
RES = os.path.join('data', 'SRP1', 'Results', 'P515S56')
CLONE = '/Users/micaelsimoes/Projects/s56_sp_clone_6b73641b'
RESULTS = []


def t(name, ok, detail=None):
    RESULTS.append({'test': name, 'ok': bool(ok), 'detail': detail})
    print(f'{"PASS" if ok else "FAIL"} {name}' + (f' -- {str(detail)[:300]}' if not ok and detail is not None else ''),
          flush=True)
    return bool(ok)


def run_cli(args, out_log):
    with open(out_log + '.stdout.log', 'x') as so, open(out_log + '.stderr.log', 'x') as se:
        return subprocess.run([sys.executable, '-u', os.path.join(CODE_ROOT, 'p515_s56_sp_eval.py')] + args,
                              cwd=CODE_ROOT, stdout=so, stderr=se).returncode


def t1(out):
    od = os.path.join(out, 't1_smoke_eval')
    rc = run_cli(['--main-dir', os.path.join(RES, 'sp2x_smoke_v1'), '--campaign-id', 's56sp2xsmoke_v2_x0',
                  '--fallback-dir', os.path.join(CLONE, RES, 'sp2x_smoke_v1'), '--disk-root', CLONE, '--out', od],
                 os.path.join(out, 't1_smoke_eval'))
    t('T1 exit 0', rc == 0, rc)
    p = D.load_json(os.path.join(od, 'sp_eval.json'))
    t('T1 all checks ok', p['all_checks_ok'] is True, [c for c in p['checks'] if not c['ok']])
    fi = p['F_identity']
    t('T1 gross(3) = 890,819,080.84 and total = I + gross - TV exactly',
      round(fi['gross_K'], 2) == 890819080.84 and fi['identity_abs_diff_eur'] == 0.0 and fi['I'] == 0.0
      and fi['TV_K'] == 0.0, [fi['gross_K'], fi['identity_abs_diff_eur']])
    it = [p['ipopt_by_cycle'][str(k)]['sum'] for k in (1, 2, 3)]
    t('T1 IPOPT iterations 3677 / 2881 / 2231', it == [3677, 2881, 2231], it)
    walls = [round(x['cycle_wall_s'], 1) for x in p['trajectory']]
    t('T1 cycle walls 392.0 / 271.9 / 218.5 s', walls == [392.0, 271.9, 218.5], walls)
    t('T1 terminal phase 581.0 s', round(p['walls']['terminal_phase_s'], 1) == 581.0, p['walls']['terminal_phase_s'])
    t('T1 peak tree RSS 15.51 GiB, in the terminal phase',
      round(p['rss']['record_peak_tree_rss_gib'], 2) == 15.51
      and p['rss']['terminal_phase_tree_max_gib'] == p['rss']['record_peak_tree_rss_gib'],
      [p['rss']['record_peak_tree_rss_gib'], p['rss']['terminal_phase_tree_max_gib']])
    c, s = p['certification'], p['settled_view']
    t('T1 k* None, not settled, S over all 3 cycles', c['k_star'] is None and s['settled_status_restated'] ==
      'not_settled' and s['S_window_cycles'] == 3 and p['exit_view_at_k_star'] is None, [c['k_star'], s])
    t('T1 S over 3 cycles = max F - min F', s['S_eur'] == max(x['F_eur'] for x in p['trajectory'])
      - min(x['F_eur'] for x in p['trajectory']), s['S_eur'])
    inv = D.load_json(os.path.join(od, 'clone_only_inventory.json'))
    ref = D.load_json(os.path.join(CODE_ROOT, RES, 'sp2x_smoke_v1', 'run_x0_ipopt_logs_sha256.json'))
    mine = {os.path.basename(k): v['sha256'] for k, v in inv['files'].items() if v['kind'] == 'IPOPT log'}
    theirs = {k: v['sha256'] for k, v in ref['files'].items()}
    t('T1 clone-only IPOPT inventory == committed smoke inventory (60 files)', mine == theirs and len(mine) == 60,
      [len(mine), len(theirs)])
    t('T1 no clone-only eval file for the smoke (its main copy is complete)',
      not [k for k, v in inv['files'].items() if v['kind'] != 'IPOPT log'])
    return {'out': os.path.relpath(od, CODE_ROOT), 'sp_eval_sha256': D.sha256_file(os.path.join(od, 'sp_eval.json'))}


def t2():
    dirs = [os.path.join(RES, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1'),
            os.path.join(RES, 'ladder_3x_v1', 'launches', 'launch_001', 'evals', 'd0d1e73d329ddbb7_x0__settled__ev_3x'),
            os.path.join(RES, 'ladder_3x_v1', 'launches', 'launch_001', 'evals',
                         'ca7e4b1e5a7c30df_n5_y2030_p1_e4__settled__ev_3x')]
    out = {}
    for d in dirs:
        f = D.read_eval_files(os.path.join(CODE_ROOT, d))
        m = D.map_record(f, P.DEPTH_SETTLED)
        _i, F, _b = D.f_series(f['record'], f['rows'])
        s, n = E.s_over_window(F, f['record']['cap'])
        out[d] = [s, m['V']['S'], n, m['S_window_cycles']]
        t(f'T2 S == map_record V[S] bitwise: {os.path.basename(d)}', s == m['V']['S'] and n == m['S_window_cycles'],
          out[d])
    return out


def row(k, consec, conv, wall=10.0, rss=2 ** 30):
    return {'cycle': k, 'consecutive_converged_cycles': consec, 'cycle_convergence': conv, 'cycle_wall_s': wall,
            'rss_bytes': rss}


def t3():
    consec = [0] * 5 + [1, 2, 0] + list(range(1, 23))       # 30 cycles; consec 10 at cycle 18
    rows = [row(k + 1, c, c > 0) for k, c in enumerate(consec)]
    v = E.certification_view(rows, 10, 30)
    t('T3 k* = first cycle with consec >= 10', v['k_star'] == 18, v['k_star'])
    t('T3 first converged cycle 6; reset at 8', v['first_converged_cycle'] == 6
      and v['streak_resets_after_convergence'] == [8], v)
    t('T3 last window 21..30 would certify', v['would_certify_each_of_last_window'] is True
      and v['last_window'] == [21, 30], v['last_window'])
    rows2 = [dict(r) for r in rows]
    rows2[24]['cycle_convergence'] = False      # cycle 25: consec field kept >= 10, convergence False
    t('T3 a non-converged cycle in the window fails it', E.certification_view(rows2, 10, 30)[
        'would_certify_each_of_last_window'] is False)
    v3 = E.certification_view(rows[:3], 10, 3)
    t('T3 K < W: no window, k* None', v3['k_star'] is None and v3['last_window'] is None
      and v3['would_certify_each_of_last_window'] is False, v3)


def t4():
    K = 15
    tail = {'per_cycle': [{'cycle': k, 'active': k >= 6} for k in range(1, K + 1)]}
    rounds = {k: [{'compl_inf_tol_in_force': (1e-6 if k >= 6 else 5e-4), 'floor_status': 'at' if k % 2 else 'above'}
                  for _ in range(4)] for k in range(0, K + 1)}
    rounds[7][2]['compl_inf_tol_in_force'] = 5e-4          # one record off-depth at cycle 7
    v = E.tail_view(tail, rounds, K, 1e-6, window=5)
    t('T4 first active 6, 10 active, contiguous, last W at tail depth', v['first_active_cycle'] == 6
      and v['n_active_cycles'] == 10 and v['active_contiguous_to_K'] and v['last_W_at_tail_depth'], v)
    t('T4 every record at the tail tol from cycle 8 (cycle 7 has one off)',
      v['first_cycle_from_which_every_record_ran_at_tail_tol'] == 8, v['first_cycle_from_which_every_record_ran_at_tail_tol'])
    t('T4 floor status counted over the last W (cycles 11-15: 3 odd x 4, 2 even x 4)',
      v['floor_status_counts_last_W'] == {'at': 12, 'above': 8}, v['floor_status_counts_last_W'])


def t5():
    rounds = {0: [{'iterations': 5, 'exit': E.OPTIMAL_EXIT, 'attempt': 'primary'}],
              1: [{'iterations': 3, 'exit': E.OPTIMAL_EXIT, 'attempt': 'primary'},
                  {'iterations': 4, 'exit': 'Solved To Acceptable Level.', 'attempt': 'recovery'}]}
    v, mm = E.ipopt_view(rounds, {1: {'ipopt': {'n': 2, 'sum': 7}}})
    t('T5 sums, medians, non-optimal, non-primary', v[1]['sum'] == 7 and v[1]['non_optimal'] == 1
      and v[1]['non_primary_attempts'] == 1 and v[0]['sum'] == 5 and not mm, [v, mm])
    _v, mm2 = E.ipopt_view(rounds, {1: {'ipopt': {'n': 2, 'sum': 8}}})
    t('T5 live mismatch detected', mm2 == [{'cycle': 1, 'records': [2, 7], 'live': [2, 8]}], mm2)


def t6():
    rows = [row(k, 0, False, wall=100.0 if k == 1 else 10.0) for k in range(1, 61)]
    tail = {k: k >= 41 for k in range(1, 61)}
    v = E.wall_view(rows, tail, {'build_s': 5.0, 'init_round_s': 7.0, 'terminal_phase_s': 3.0}, 1000.0, 60)
    t('T6 means', v['mean_2_to_K'] == 10.0 and v['mean_tail_active'] == 10.0 and v['n_tail_active'] == 20
      and abs(v['mean_first_50'] - (100 + 49 * 10) / 50) < 1e-12 and v['mean_last_50'] == 10.0, v)
    t('T6 other_s = child - (build + init + sum + terminal)', v['sum_cycles_s'] == 690.0 and v['other_s'] == 1000.0
      - 15.0 - 690.0, v['other_s'])


def t7():
    K = 60
    info_t = {k: 100.0 + 10.0 * k for k in range(1, K + 1)}
    samples = []
    for k in range(1, K + 1):
        level = min(k, 20) / 20.0 * 10 * 2 ** 30
        samples.append({'t': info_t[k] - 5.0, 'tree_rss': level})
    samples.append({'t': 2.0, 'tree_rss': 1 * 2 ** 30})          # build
    samples.append({'t': 50.0, 'tree_rss': 4 * 2 ** 30})         # init
    samples.append({'t': info_t[K] + 3.0, 'tree_rss': 12 * 2 ** 30})  # terminal
    rows = [row(k, 0, False, rss=(k + 1) * 2 ** 20) for k in range(1, K + 1)]
    v = E.rss_view(rows, {}, samples, 0.0, 10.0, 100.0, info_t, info_t[K] + 10.0, 12 * 2 ** 30, K)
    t('T7 phases: build 1, init 4, terminal 12 GiB', v['phase_peaks']['build']['max_tree_rss_gib'] == 1.0
      and v['phase_peaks']['init_round']['max_tree_rss_gib'] == 4.0 and v['terminal_phase_tree_max_gib'] == 12.0, v[
        'phase_peaks'])
    t('T7 in-cycle max 10 GiB; reached (>= 98 %) at cycle 20', v['in_cycle_tree_max_gib'] == 10.0
      and v['peak_reached_cycle'] == 20, [v['in_cycle_tree_max_gib'], v['peak_reached_cycle']])
    t('T7 growth after 50 = 0', v['growth_after_50_gib'] == 0.0, v['growth_after_50_gib'])


def t8():
    pred = D.load_json(os.path.join(CODE_ROOT, RES, 'sp2x_v1', 'sp2x_v2_predictions.json'))
    base = {'child_wall_h': 26.0, 'peak_tree_rss_gib': 18.0, 'peak_reached_cycle': 40, 'k_star': 200,
            'gross_K': 1.0e9, 'TV_K': 0.0, 'I': 0.0, 'leak_priced_loss_eur': 0.0, 'ev_x0_F_set': 812007610.45,
            'unrecovered': 0, 'local_solve_failures': 0, 'esso_events': 0, 'network_failure_classes': {},
            'disk_gib': 5.0}
    s = E.score_predictions(pred, base)
    t('T8 all held on in-range quantities', all(v['outcome'] == 'HELD' and v['flag'] is None for v in s.values()),
      {k: v['outcome'] for k, v in s.items()})
    low = dict(base, child_wall_h=18.0, gross_K=808e6, k_star=None, peak_reached_cycle=60, disk_gib=24.0)
    s2 = E.score_predictions(pred, low)
    t('T8 P1 below range -> FAILED, margin flag', s2['P1']['outcome'] == 'FAILED' and 'MARGIN/SIGN' in s2['P1'][
        'flag'] and s2['P1']['direction'] == 'below', s2['P1'])
    t('T8 P4 gross < reference -> FAILED, sign flag', s2['P4']['outcome'] == 'FAILED' and 'MARGIN/SIGN' in s2['P4'][
        'flag'] and s2['P4']['measured']['difference_SP_minus_EV'] < 0, s2['P4'])
    t('T8 P3 no k* -> FAILED with the uncertified-form fallback', s2['P3']['outcome'] == 'FAILED'
      and 'fallback' in s2['P3']['flag'] and 'uncertified' in s2['P3']['flag'], s2['P3'])
    t('T8 P2 plateau after cycle 50 fails the plateau part only', s2['P2']['parts'] == {
        'rss_range': 'HELD', 'plateau_by_cycle': 'FAILED'}, s2['P2'])
    t('T8 P8 above range', s2['P8']['outcome'] == 'FAILED' and s2['P8']['direction'] == 'above', s2['P8'])
    edge = dict(base, child_wall_h=24.0, gross_K=812007610.45, k_star=150, peak_tree_rss_gib=20.5, disk_gib=7.0)
    s3 = E.score_predictions(pred, edge)
    t('T8 closed boundaries held (P1 24.0, P2 20.5, P3 150, P4 equality, P8 7.0)', all(
        s3[k]['outcome'] == 'HELD' for k in ('P1', 'P2', 'P3', 'P4', 'P8')), {k: v['outcome'] for k, v in s3.items()})
    ps = E.score_post_smoke(dict(low, child_wall_h=19.0, disk_gib=3.2))
    t('T8 post-smoke projection scored', ps['wall_h']['outcome'] == 'HELD' and ps['disk_gib']['outcome'] == 'HELD'
      and ps['P5']['outcome'] == 'HELD', ps)


def t9(out):
    od = os.path.join(out, 't9_exists')
    os.makedirs(od)
    rc = run_cli(['--main-dir', os.path.join(RES, 'sp2x_smoke_v1'), '--campaign-id', 's56sp2xsmoke_v2_x0',
                  '--out', od], os.path.join(out, 't9_exists'))
    t('T9 --out exists -> exit 2, nothing written', rc == 2 and os.listdir(od) == [], [rc, os.listdir(od)])
    od2 = os.path.join(out, 't9_missing')
    rc2 = run_cli(['--main-dir', os.path.join(RES, 'sp2x_smoke_v1'), '--campaign-id', 'no_such_campaign',
                   '--out', od2], os.path.join(out, 't9_missing'))
    t('T9 missing input -> exit 2, --out not created', rc2 == 2 and not os.path.exists(od2), rc2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        print(f'REFUSED: {out} exists', flush=True)
        return 2
    os.makedirs(out)
    started = datetime.now(timezone.utc).isoformat()
    t1_out = t1(out)
    t2_out = t2()
    t3()
    t4()
    t5()
    t6()
    t7()
    t8()
    t9(out)
    gf = E.GUARD.verify(0)
    t('T10 SolveProfileGuard verify(0) == [] and pickle blocked 0', not gf and E.PICKLE_COUNTS == {'load': 0,
                                                                                              'loads': 0},
      [gf, E.PICKLE_COUNTS])
    n_ok = sum(r['ok'] for r in RESULTS)
    D.write_once_json(os.path.join(out, 'sp_eval_tests.json'), {
        'schema': 'p515_s56_sp_eval_tests_v1', 'started_utc': started,
        'finished_utc': datetime.now(timezone.utc).isoformat(), 'evaluator_sha256': D.sha256_file(
            os.path.join(CODE_ROOT, 'p515_s56_sp_eval.py')), 'tests_sha256': D.sha256_file(os.path.abspath(__file__)),
        'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=CODE_ROOT, capture_output=True,
                                   text=True).stdout.strip(),
        't1': t1_out, 't2_S_vs_map_record': t2_out, 'guards': {'counts': dict(E.GUARD.counts), 'verify_0': gf,
                                                                'pickle': dict(E.PICKLE_COUNTS)},
        'results': RESULTS, 'n_pass': n_ok, 'n_tests': len(RESULTS), 'all_pass': n_ok == len(RESULTS)})
    print(f'{n_ok}/{len(RESULTS)} PASS', flush=True)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
