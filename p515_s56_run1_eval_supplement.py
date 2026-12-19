"""P5.15 S56 OVERNIGHT RUN 1 -- ZERO-SOLVE SUPPLEMENT to the four committed evaluations (phase1x_ev_confirm_v1,
ladder_3x_v1, ladder_1p5x_v1, phase2x_notv_v1). Read-only on every root; writes only --out (a NEW directory).

The committed evaluators (`p515_s56_phase1x_confirm_eval.py`, `p515_s56_fixed_plan_eval.py`) give the verdicts and the
classes. This script records, from the same eval dirs, the per-plan quantities the report also states and the
evaluators do not write, each with its formula (CLAUDE.md: preserve the formula):
  k*            = the settled summary's exit_view.read_cycle (the would-be certification cycle; stop disabled), from
                  phase_results.json report.rows[*].exit_view (or the cache record for a reference served from a cache)
  terminal_step = per_cycle_record.jsonl row K (K = evaluation_record.cap = 300): objective_change_abs
                  (= |F(K) - F(K-1)| on the recourse; checked against D.f_series |F(K) - F(K-1)|)
  threshold     = row K objective_tolerance; ratio = objective_change_abs / objective_tolerance (also the row's own
                  objective_change_ratio, checked equal)
  boyd_max_ratio_K = max over the row-K boyd_*_primal_ratio / boyd_*_dual_ratio fields (the per-channel Boyd tests,
                  information; pass <= 1)
  wall_h        = evaluation_record.wall_time_s.child_process_s / 3600
  ESSO recovery events = the number of lines of the eval dir's esso_recovery_events_*.jsonl (D.read_eval_files), beside
                  evaluation_record.network_failures_summary.n_esso_recovery_events and its network classes
  gross_K, TV_K = row K gross_operational_cost, terminal_salvage_value; I = evaluation_record s56_investment cost;
                  F_noTV = I + gross_K
  no-TV vs x0   = F_noTV(n5_y2030_p1_e4, phase2x_notv_v1) - F(x0_i1); x0_i1 = the 2x pilot settled x0 record (the
                  reference of the v2 repricing's no-TV bracket); x0 holds no storage (I = 0; its TV_K is recorded here)
  disk          = `du -sk` of the 20 run and 20 precheck working dirs under data/SRP1/Results/P56A/evals whose names
                  carry the four phase ids and l001, of the four roots and of the four evaluation dirs; `df -k` of the
                  data volume

Guards: SolveProfileGuard(permitted=()) installed before any repository import, verify(0); pickle load/loads blocked (0).

Launch (attached, both streams captured):
  python -u p515_s56_run1_eval_supplement.py --out data/SRP1/Results/P515S56/run1_eval_supplement
      > data/SRP1/Results/P515S56/run1_eval_supplement_stdout.log 2> data/SRP1/Results/P515S56/run1_eval_supplement_stderr.log
Exit: 0 every check holds; 3 a check failed; 2 refused (--out exists).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 run 1 evaluation supplement (never solve)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('run 1 supplement: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('run 1 supplement: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import glob  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_run1_eval_supplement_v1'
REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
ROOTS = ('phase1x_ev_confirm_v1', 'ladder_3x_v1', 'ladder_1p5x_v1', 'phase2x_notv_v1')
PHASE_IDS = {'phase1x_ev_confirm_v1': 's56phase1x_ev_confirm_v1', 'ladder_3x_v1': 's56ladder_3x_v1',
             'ladder_1p5x_v1': 's56ladder_1p5x_v1', 'phase2x_notv_v1': 's56phase2x_notv_v1'}
EVAL_FILES = {'phase1x_ev_confirm_v1': 'confirm_eval.json'}
# references served from outside the four roots (exact paths, from the committed predictions files)
X0_1X = os.path.join(REL, 'phase1x_ev_v1', 'launches', 'launch_007', 'evals', 'cad9c4b0c8e61a8a_x0__settled__ev_1x')
X0_2X = os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1')
CHECKS = []


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok else ''))
    return bool(ok)


def per_dir(data_root, rel_dir):
    """The per-plan quantities of one settled eval dir (module docstring formulas)."""
    files = D.read_eval_files(os.path.join(data_root, rel_dir))
    rec, rows = files['record'], files['rows']
    K = rec.get('cap')
    by = {r['cycle']: r for r in rows}
    rk = by.get(K) or {}
    _inv, F, _bad = D.f_series(rec, rows)
    step_f = abs(F[K] - F[K - 1]) if F.get(K) is not None and F.get(K - 1) is not None else None
    tol = rk.get('objective_tolerance')
    step = rk.get('objective_change_abs')
    ratio = (step / tol) if D._fin(step) and D._fin(tol) and tol > 0 else None
    boyd = {k: v for k, v in rk.items() if k.startswith('boyd_') and k.endswith('_ratio') and D._fin(v)}
    inv = (rec.get('s56_investment') or {}).get('investment_cost_eur')
    gross, tv = rk.get('gross_operational_cost'), rk.get('terminal_salvage_value')
    nfs = rec.get('network_failures_summary') or {}
    ev = files.get('esso_recovery_events')
    wall = (rec.get('wall_time_s') or {}).get('child_process_s')
    rss = (rec.get('peak_rss') or {}).get('child_python_process_ru_maxrss')
    return {'eval_dir': rel_dir, 'eval_key': rec.get('eval_key'), 'K': K, 'cycles_run': rec.get('cycles_run'),
            'terminal_step_eur': step, 'terminal_step_F_series_eur': step_f, 'threshold_eur': tol,
            'terminal_step_to_threshold_ratio': ratio, 'objective_change_ratio_row_K': rk.get('objective_change_ratio'),
            'consecutive_converged_cycles_K': rk.get('consecutive_converged_cycles'),
            'cycle_convergence_K': rk.get('cycle_convergence'),
            'boyd_ratios_K': boyd, 'boyd_max_ratio_K': max(boyd.values()) if boyd else None,
            'boyd_argmax_K': max(boyd, key=boyd.get) if boyd else None,
            'I': inv, 'gross_K': gross, 'TV_K': tv,
            'F_K': F.get(K), 'F_noTV_K': (inv + gross) if D._fin(inv) and D._fin(gross) else None,
            'wall_h': wall / 3600.0 if D._fin(wall) else None,
            'peak_rss_gib': rss / 2 ** 30 if D._fin(rss) else None,
            'esso_recovery_events_lines': None if ev is None else len(ev),
            'esso_recovery_events_file': files.get('esso_recovery_events_file'),
            'n_esso_recovery_events_summary': nfs.get('n_esso_recovery_events'),
            'network_failure_classes': nfs.get('classes'), 'network_failure_blocks': nfs.get('n_blocks'),
            'local_solve_failures': rec.get('local_solve_failures'), 'exit_code': files.get('exit_code')}


def du_k(path):
    r = subprocess.run(['du', '-sk', path], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    out = args.out if os.path.isabs(args.out) else os.path.join(data_root, args.out)
    if os.path.exists(out):
        log(f'REFUSE: --out exists (write-once): {out}')
        return 2
    started, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    roots = {}
    for name in ROOTS:
        absr = os.path.join(data_root, REL, name)
        res = D.load_json(os.path.join(absr, D.PHASE_RESULTS_FILE))
        lr = D.load_json(D.launch_paths(absr, 1)[1])
        evf = os.path.join(data_root, REL, f'{name}_eval', EVAL_FILES.get(name, 'fixed_plan_eval.json'))
        ev = D.load_json(evf)
        rows = {tuple(r['z']): r for r in res['report']['rows']}
        plans = []
        for r in lr['records']:
            row = rows[tuple(r['z'])]
            # the settled run's exit view: fixed-plan rows carry `exit_view`; confirmation rows carry it inside
            # `exit_view_check` (status there = the 1x exit run's `status_exit`)
            xv = row.get('exit_view') or (row.get('exit_view_check') or {}).get('exit_view') or {}
            q = per_dir(data_root, os.path.relpath(os.path.join(absr, r['eval_dir']), data_root))
            q.update({'label': row['label'], 'served_as': 'this launch', 'F_set': row['F_set'], 'dF_set': row['dF_set'],
                      'V_pair': row['V_pair'], 'class_settled': row['class_settled'],
                      'class_dF_band': row.get('class_dF_band'), 'is_reference': row.get('is_reference'),
                      'k_star': xv.get('read_cycle'), 'exit_view_status': xv.get('status', row.get('status_exit')),
                      'exit_view_F': xv.get('F'), 'exit_view_bar': xv.get('bar'),
                      'wall_s_row': row.get('wall_s')})
            ck(f'{name} {row["label"]}: F_set == F(K) of the files', q['F_set'] == q['F_K'], [q['F_set'], q['F_K']])
            ck(f'{name} {row["label"]}: objective_change_abs == |F(K) - F(K-1)| (1e-6 EUR)',
               q['terminal_step_eur'] is not None and q['terminal_step_F_series_eur'] is not None and
               abs(q['terminal_step_eur'] - q['terminal_step_F_series_eur']) <= 1e-6,
               [q['terminal_step_eur'], q['terminal_step_F_series_eur']])
            ck(f'{name} {row["label"]}: ratio == the row\'s objective_change_ratio (1e-12 rel)',
               q['terminal_step_to_threshold_ratio'] is not None and
               abs(q['terminal_step_to_threshold_ratio'] - q['objective_change_ratio_row_K']) <=
               1e-12 * max(1.0, abs(q['objective_change_ratio_row_K'])))
            ck(f'{name} {row["label"]}: ESSO event file lines == the summary count',
               q['esso_recovery_events_lines'] == q['n_esso_recovery_events_summary'],
               [q['esso_recovery_events_lines'], q['n_esso_recovery_events_summary']])
            plans.append(q)
        ref = None
        if name == 'phase1x_ev_confirm_v1':
            ref = per_dir(data_root, X0_1X)
            rr = res['report']['reference']
            xv = (rr.get('exit_view_check') or {}).get('exit_view') or {}
            ref.update({'label': 'x0', 'served_as': 'cache record (phase1x_ev_v1 launch 7)', 'F_set': rr['F_set'],
                        'dF_set': 0.0, 'k_star': xv.get('read_cycle'), 'exit_view_F': xv.get('F'),
                        'exit_view_bar': xv.get('bar'), 'exit_view_status': rr.get('status_exit')})
            ck('phase1x_ev_confirm_v1 x0: the cache record F_set == F(K) of its files', rr['F_set'] == ref['F_K'],
               [rr['F_set'], ref['F_K']])
        roots[name] = {'phase_results_sha256': D.sha256_file(os.path.join(absr, D.PHASE_RESULTS_FILE)),
                       'evaluation_file': os.path.relpath(evf, data_root), 'evaluation_sha256': D.sha256_file(evf),
                       'launch_wall_h': (res.get('prediction_inputs') or {}).get('projection', {}).get('launch_walls_h'),
                       'reference_label': (res['report'].get('reference') or {}).get('label', 'x0'),
                       'plans': plans, 'reference_from_cache': ref,
                       'evaluation_verdicts_held': {k: v.get('held') for k, v in ev['verdicts'].items()}}
    # no-TV against x0 (the v2 repricing's bracket reference x0_i1)
    x0 = per_dir(data_root, X0_2X)
    files = D.read_eval_files(os.path.join(data_root, X0_2X))
    mp = D.load_phase_spec(os.path.join(data_root, REL, 'phase2x_notv_v1'))[2]['mapping']
    sx0 = D.map_record(files, P.DEPTH_SETTLED, mp)
    nt = {p['label']: p for p in roots['phase2x_notv_v1']['plans']}
    c1 = nt['n5_y2030_p1_e4']
    ntres = D.load_json(os.path.join(data_root, REL, 'phase2x_notv_v1', D.PHASE_RESULTS_FILE))
    c1row = next(r for r in ntres['report']['rows'] if r['label'] == 'n5_y2030_p1_e4')
    tcomp = (ntres['prediction_inputs'].get('terminal_components') or {}).get('n5_y2030_p1_e4') or {}
    sg_x0 = None
    Fx = {r['cycle']: (x0['I'] or 0.0) + r['gross_operational_cost'] for r in files['rows']
          if D._fin(r.get('gross_operational_cost'))}
    K0 = x0['K']
    win = [Fx.get(k) for k in range(K0 - mp['W'] + 1, K0 + 1)]
    if win and all(v is not None for v in win):
        sg_x0 = max(win) - min(win)
    vstd = P.v_pair(c1row['V'], sx0['V']) if sx0.get('V') else None
    vg = (tcomp.get('S_noTV') + sg_x0 + abs(c1row['V']['PR'] - sx0['V']['PR']) + c1row['V']['G'] + sx0['V']['G']) \
        if D._fin(tcomp.get('S_noTV')) and sg_x0 is not None and sx0.get('V') else None
    d_notv = c1['F_noTV_K'] - x0['F_K'] if c1['F_noTV_K'] is not None and x0['F_K'] is not None else None
    ip = D.load_json(os.path.join(data_root, REL, 'phase2x_notv_v1_predictions.json'))
    i1 = ip['derived_from_existing_data']['i_settled_2x']['n5_y2030_p1_e4']
    bracket = [i1['F_set'] - x0['F_K'], i1['F_noTV_fixed'] - x0['F_K']]
    notv_vs_x0 = {
        'formula': 'F_noTV(n5_y2030_p1_e4) = I + gross_K of the no-TV settled run; minus F_set(x0_i1) (x0: I = 0, '
                   'TV_K recorded; its no-TV value read as its (i) value, no x0 no-TV run exists)',
        'F_noTV_n5_y2030_p1_e4': c1['F_noTV_K'], 'F_x0_i1': x0['F_K'], 'x0_i1_TV_K': x0['TV_K'], 'x0_i1_I': x0['I'],
        'x0_i1_status': sx0.get('status'), 'x0_i1_eval_dir': X0_2X, 'x0_i1_eval_key': x0['eval_key'],
        'dF_noTV_vs_x0': d_notv, 'V_pair_standard': vstd, 'V_pair_gross_S': vg, 'S_g_x0': sg_x0,
        'S_noTV_n5_y2030_p1_e4': tcomp.get('S_noTV'),
        'bracket_v2_repricing_eur': bracket,
        'bracket_source': '[dF_i, dF_noTV^fixed] = [F_set, F_noTV_fixed] of phase2x_notv_v1_predictions.json '
                          'derived_from_existing_data.i_settled_2x.n5_y2030_p1_e4 minus F(x0_i1); = '
                          'P5_15_S56_TV_REPRICING_V2_REPORT.md section 9 (R-e) [-182,404.11, -131,332.62] EUR',
        'inside_bracket': d_notv is not None and bracket[0] <= d_notv <= bracket[1],
        'reopt_change_vs_fixed_eur': (c1['F_noTV_K'] - i1['F_noTV_fixed']) if c1['F_noTV_K'] is not None else None,
        'reopt_change_formula': 'F_noTV(no-TV run) - F_noTV_fixed (I + gross_K of the (i) record, phase2x_ev_v2 '
                                'launch 6); negative = the free dispatch lowered I + gross'}
    ck('no-TV bracket ends reproduce the v2 repricing report to the cent',
       round(bracket[0], 2) == -182404.11 and round(bracket[1], 2) == -131332.62, bracket)
    ck('x0_i1 settled summary status settled', sx0.get('status') == D.SETTLED_STATUS, sx0.get('status'))
    ck('x0_i1 I == 0', x0['I'] == 0.0, x0['I'])
    # disk
    p56 = os.path.join(data_root, 'data', 'SRP1', 'Results', 'P56A', 'evals')
    disk = {'p56a_evals_dir': os.path.relpath(p56, data_root), 'per_root': {}}
    for name in ROOTS:
        pid = PHASE_IDS[name]
        runs = sorted(glob.glob(os.path.join(p56, f'p515s44_{pid}_l001_*_run')))
        pre = sorted(glob.glob(os.path.join(p56, f'p515s44_{pid}_l001_*_precheck')))
        disk['per_root'][name] = {
            'p56a_run_dirs_kib': {os.path.basename(p): du_k(p) for p in runs},
            'p56a_precheck_dirs_kib': {os.path.basename(p): du_k(p) for p in pre},
            'root_kib': du_k(os.path.join(data_root, REL, name)),
            'root_eval_dirs_kib': {os.path.basename(p): du_k(p) for p in
                                   sorted(glob.glob(os.path.join(data_root, REL, name, 'launches', 'launch_001',
                                                                 'evals', '*')))},
            'evaluation_dir_kib': du_k(os.path.join(data_root, REL, f'{name}_eval'))}
        ck(f'{name}: 5 run and 5 precheck working dirs under P56A/evals', len(runs) == 5 and len(pre) == 5,
           [len(runs), len(pre)])
    df = subprocess.run(['df', '-k', data_root], capture_output=True, text=True).stdout
    disk['df_k'] = df
    tot_run = sum(v for r in disk['per_root'].values() for v in r['p56a_run_dirs_kib'].values() if v)
    tot_pre = sum(v for r in disk['per_root'].values() for v in r['p56a_precheck_dirs_kib'].values() if v)
    tot_root = sum(r['root_kib'] or 0 for r in disk['per_root'].values())
    disk['totals_kib'] = {'p56a_run_dirs': tot_run, 'p56a_precheck_dirs': tot_pre, 'roots': tot_root,
                          'per_evaluation_mean_p56a_run': tot_run / 20.0,
                          'per_evaluation_mean_root_eval_dir': sum(
                              v for r in disk['per_root'].values() for v in r['root_eval_dirs_kib'].values() if v) / 20.0,
                          'queue_estimate_per_evaluation_kib': 550 * 1024}
    gf = GUARD.verify(0)
    ck('SolveProfileGuard(permitted=()) verify(0) == []', not gf, gf)
    ck('pickle load/loads 0', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=data_root, capture_output=True, text=True).stdout.strip()
    payload = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
               'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
               'wall_s': time.time() - t0, 'interpreter': sys.executable, 'git_head': head,
               'formulas': __doc__, 'objective_convention': (
                   'F = I(x) + gross_operational_cost - TV credit (oracle mapping v2), EUR of total discounted '
                   'planning cost; gross settlement-excluded; at TV False the credit is the reporting credit (not in '
                   'the objective) and F_noTV = I + gross_K'),
               'roots': roots, 'notv_vs_x0': notv_vs_x0, 'x0_2x_i1': x0, 'disk': disk,
               'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) before any repository '
                              'import, verify(0)); pickle blocked (0); nothing written outside --out',
               'guards': {'counts': dict(GUARD.counts), 'verify_0': gf, 'pickle': dict(PICKLE_COUNTS)},
               'checks': CHECKS, 'all_checks_ok': all(c['ok'] for c in CHECKS)}
    os.makedirs(out)
    rsha = D.write_once_json(os.path.join(out, 'run1_eval_supplement.json'), payload)
    for name, r in roots.items():
        for q in ([r['reference_from_cache']] if r['reference_from_cache'] else []) + r['plans']:
            log(f"{name} {q['label']}: F_set {q['F_set']} dF {q.get('dF_set')} k* {q.get('k_star')} step "
                f"{q['terminal_step_eur']} / {q['threshold_eur']} = {q['terminal_step_to_threshold_ratio']}; boyd max "
                f"{q['boyd_max_ratio_K']}; wall {q['wall_h']} h; ESSO events {q['esso_recovery_events_lines']}; "
                f"network {q['network_failure_classes']}")
    log(f"no-TV vs x0: {notv_vs_x0['dF_noTV_vs_x0']} (V_pair {vstd} / {vg}); inside {notv_vs_x0['inside_bracket']}")
    log(f"disk totals KiB: {disk['totals_kib']}")
    log(f"checks {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} ok; record sha256 {rsha}")
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
