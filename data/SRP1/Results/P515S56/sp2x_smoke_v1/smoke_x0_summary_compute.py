"""P5.15 S56 7b-2: zero-solve summary of the SP smoke x0 (cap 3), from its preserved artefacts.

Evidence-preservation script (CLAUDE.md "preserve the formula"): every derived number in smoke_x0_summary.json is
computed here, with its formula string recorded beside it. Reads only; imports no project module; runs no solve.

Usage (canonical interpreter, from anywhere):
  python -I smoke_x0_summary_compute.py --ipopt-log-dir <clone>/data/SRP1/Results/P56A/evals/<run>/logs \
      --ipopt-inventory-out run_x0_ipopt_logs_sha256.json --out smoke_x0_summary.json
Both outputs are write-once (refuse when present).
"""
import argparse
import hashlib
import json
import os
import statistics
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
GIB = float(2 ** 30)
CID = 's56sp2xsmoke_v2_x0'
EVAL_REL = os.path.join('campaign_' + CID, 'evals', '9ef7f0648f5ba856_x0_sp2x')
PROBE = {'source': 'P5_15_S56_MEMORY_PROBE_REPORT.md (srp1grid, cap 2, staged 4-cohort plan, not x0) and '
                   'sp2x_v2_predictions.json P1/P2 basis',
         'cycle_wall_s': [452.0477077960968, 307.57364892959595],
         'child_rss_gib_after_cycle': [12.38238525390625, 12.806106567382812],
         'peak_tree_rss_gib': 15.03, 'build_s': 131.7}
REAL_CAP = 300


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def jl(path):
    with open(path) as f:
        return [json.loads(t) for t in f if t.strip()]


def ipopt_inventory(log_dir, out):
    files = {}
    for r, _d, ns in os.walk(log_dir):
        for n in sorted(ns):
            p = os.path.join(r, n)
            files[os.path.relpath(p, log_dir)] = {'sha256': sha(p), 'bytes': os.path.getsize(p), 'committed': False}
    obj = {'schema': 'p515_s56_sp_smoke_ipopt_logs_inventory_v1', 'utc': datetime.now(timezone.utc).isoformat(),
           'log_dir_absolute': os.path.abspath(log_dir),
           'rule': 'IPOPT logs hash-recorded only, never committed (7b-2 order); they stay in the pinned clone',
           'n_files': len(files), 'total_bytes': sum(v['bytes'] for v in files.values()), 'files': files}
    with open(out, 'x') as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ipopt-log-dir', required=True)
    ap.add_argument('--ipopt-inventory-out', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'REFUSED: {a.out} exists (write-once)')
    inv = ipopt_inventory(a.ipopt_log_dir, a.ipopt_inventory_out)

    rec_p = os.path.join(HERE, CID + '_launcher.json')
    live_p = os.path.join(HERE, CID + '_live_per_cycle.jsonl')
    samp_p = os.path.join(HERE, CID + '_samples.jsonl')
    ed = os.path.join(HERE, EVAL_REL)
    rec = json.load(open(rec_p))
    live = jl(live_p)
    samples = jl(samp_p)
    pcr = jl(os.path.join(ed, 'per_cycle_record.jsonl'))
    cb = json.load(open(os.path.join(ed, 's56_cost_breakdown.json')))
    ev = json.load(open(os.path.join(ed, 'evaluation_record.json')))
    mem = rec['memory']
    w = rec['walls']
    res = rec['results']

    # ---- per cycle
    info_t = {int(k): v for k, v in rec['monitor']['info_line_t_obs_epoch'].items()}
    per_cycle = []
    prev_log = prev_eval = None
    for L, P in zip(live, pcr):
        assert L['cycle'] == P['cycle']
        k = L['cycle']
        d = {'cycle': k, 'cycle_wall_s_production': P['cycle_wall_s'],
             'info_line_interval_s': (info_t[k] - info_t[k - 1]) if (k - 1) in info_t else None,
             'child_rss_gib': P['rss_bytes'] / GIB, 'child_ru_maxrss_gib': P['ru_maxrss_bytes'] / GIB,
             'tree_rss_gib_at_info_line': L['tree_rss_bytes'] / GIB,
             'tree_rss_peak_gib_so_far': L['tree_rss_peak_bytes_so_far'] / GIB,
             'ipopt_network_solves': {x: L['ipopt'][x] for x in ('n', 'sum', 'median', 'max', 'non_optimal',
                                                                    'non_primary_attempts')},
             'ipopt_iterations': L['ipopt']['iterations'],
             'boyd': {ch: {'primal_ratio': P[f'boyd_{c}_primal_ratio'], 'dual_ratio': P[f'boyd_{c}_dual_ratio']}
                      for ch, c in (('V', 'v'), ('PF', 'pf'), ('ESS', 'ess'))},
             'boyd_all_pass': P['boyd_all_pass'],
             'rho_after': {'V': P['rho_v_after'], 'PF': P['rho_pf_after'], 'ESS': P['rho_ess_after']},
             'gross_operational_cost_eur': P['gross_operational_cost'],
             'gross_settlement_excluded_in_full_eur': P['gross_operational_cost_settlement_excluded_in_full'],
             'objective_change_abs': P['objective_change_abs'], 'objective_tolerance': P['objective_tolerance'],
             'terminal_step_to_threshold_ratio': P['objective_change_ratio'],
             'consecutive_converged_cycles': P['consecutive_converged_cycles'],
             'cycle_convergence': P['cycle_convergence'], 'local_solves_ok': P['local_solves_ok'],
             'would_certify': L['would_certify'], 'tail_engaged': L['tail']['engaged'],
             'interface_coupling_active': P['interface_coupling_active'],
             'interface_coupling_aa_forced_off': P['interface_coupling_aa_forced_off'],
             'log_dir_bytes': L['disk']['log_dir_bytes'], 'eval_dir_bytes': L['disk']['eval_dir_bytes'],
             'log_dir_bytes_delta': None if prev_log is None else L['disk']['log_dir_bytes'] - prev_log,
             'eval_dir_bytes_delta': None if prev_eval is None else L['disk']['eval_dir_bytes'] - prev_eval,
             'log_bytes_per_ipopt_iteration': None if prev_log is None else
             (L['disk']['log_dir_bytes'] - prev_log) / L['ipopt']['sum'],
             'compressor_gib': L['vm']['compressor_occupied_gib'], 'swap_used_bytes': L['vm']['swap_used_bytes'],
             'swapout_delta_bytes': L['vm']['swapout_delta_bytes'], 'child_cpu_over_wall': L['child_cpu']['cpu_over_wall']}
        prev_log, prev_eval = L['disk']['log_dir_bytes'], L['disk']['eval_dir_bytes']
        per_cycle.append(d)

    # ---- tree RSS by phase, from the 5 s samples
    t_child = mem['harness_child']['create_time']
    t_ipopt = mem['first_ipopt']['create_time']
    t_init = datetime.fromisoformat(w['init_round_drained_utc']).timestamp()
    t_end = [x['t'] for x in rec['batch_info']['timeline'] if x['event'] == 'end'][-1]
    bounds = [('build', t_child, t_ipopt), ('init_round', t_ipopt, t_init)]
    lo = t_init
    for k in sorted(info_t):
        bounds.append((f'cycle_{k}', lo, info_t[k]))
        lo = info_t[k]
    bounds.append(('terminal_phase', lo, t_end))
    phase_rss = {}
    for name, a0, a1 in bounds:
        s = [x for x in samples if a0 <= x['t'] < a1]
        phase_rss[name] = {'n_samples': len(s), 'max_tree_rss_gib': max((x['tree_rss'] for x in s), default=0) / GIB,
                           'max_compressor_gib': max((x['compressor_occupied_gib'] for x in s), default=None)}

    # ---- terminal cost identity
    I_, G_, TV = cb['investment_cost_eur'], cb['gross_operational_cost_eur'], cb['terminal_value_credit_eur']
    total = cb['total_planning_cost_eur']
    terminal = {'objective_convention': cb['objective_convention'], 'investment_cost_eur': I_,
                'gross_operational_cost_eur': G_, 'terminal_value_credit_eur': TV,
                'net_operational_recourse_eur': cb['net_operational_recourse_eur'], 'total_planning_cost_eur': total,
                'identity': 'total_planning_cost_eur == I + gross(K) - TV(K)',
                'identity_abs_diff_eur': abs(total - (I_ + G_ - TV)),
                'gross_equals_per_cycle_settlement_excluded_in_full_at_K':
                    G_ == pcr[-1]['gross_operational_cost_settlement_excluded_in_full'],
                'gross_equals_record_terminal_gross': G_ == res['terminal_gross_operational_cost'],
                'leak_detector': cb['leak_detector'], 'cost_breakdown_checks': cb['checks'],
                'rule_ten': ev.get('rule_ten')}

    # ---- projections to the real x0 (cap 300)
    walls_ = [c['cycle_wall_s_production'] for c in per_cycle]
    fixed = w['build_s'] + w['init_round_s'] + w['terminal_phase_s']
    rates = {'cycle_3_only': walls_[2], 'mean_cycles_2_3': statistics.mean(walls_[1:3])}
    proj_wall = {n: {'s_per_cycle': r, 'projected_s': REAL_CAP * r + fixed, 'projected_h': (REAL_CAP * r + fixed) / 3600}
                 for n, r in rates.items()}
    log = [c['log_dir_bytes'] for c in per_cycle]
    # per-cycle eval-dir growth: the per-cycle-appended files only (the cycle-3 eval_dir_bytes sample already includes
    # terminal files written before the cycle-3 INFO line), measured as the mean of their last-cycle line sizes
    per_cycle_files = ['interface_duals_per_cycle.jsonl', 's56_cycle_capture.jsonl', 'pf_entry_stride_s39_D.jsonl',
                       'ess_entry_stride_baseline.jsonl', 'network_ipopt_solve_records.jsonl',
                       'network_ipopt_solve_records_append.jsonl', 'per_cycle_record.jsonl',
                       'per_cycle_response.jsonl', 'recourse_jump_sidecar_baseline.jsonl',
                       'soh_floor_sidecar_baseline.jsonl', 'leak_classification_s39_D.jsonl', 'aa_per_cycle.jsonl']
    eval_per_cycle = 0
    pcf = {}
    for n in per_cycle_files:
        p = os.path.join(ed, n)
        b = os.path.getsize(p)
        rounds = 4 if n in ('interface_duals_per_cycle.jsonl', 'network_ipopt_solve_records.jsonl',
                            'network_ipopt_solve_records_append.jsonl', 'leak_classification_s39_D.jsonl') else 3
        pcf[n] = {'bytes': b, 'rounds_divisor': rounds, 'bytes_per_cycle': b / rounds}
        eval_per_cycle += b / rounds
    eval_total_end = sum(os.path.getsize(os.path.join(r, n)) for r, _d, ns in os.walk(os.path.join(HERE, 'campaign_' + CID))
                         for n in ns)
    once = eval_total_end - sum(v['bytes'] for v in pcf.values())
    main_dir_per_cycle = (os.path.getsize(live_p) / len(live))
    sample_bytes = os.path.getsize(samp_p) / len(samples)
    disk = {}
    for n, lpc in (('log_rate_cycle_3', log[2] - log[1]), ('log_rate_cycle_2', log[1] - log[0])):
        tot = (log[0] + (REAL_CAP - 1) * lpc + once + REAL_CAP * eval_per_cycle + REAL_CAP * main_dir_per_cycle
               + (proj_wall['mean_cycles_2_3']['projected_s'] / 5.0) * sample_bytes)
        disk[n] = {'log_bytes_per_cycle': lpc, 'projected_bytes': tot, 'projected_gib': tot / GIB}
    projections = {
        'wall_formula': 'REAL_CAP x s_per_cycle + build_s + init_round_s + terminal_phase_s (all measured on the smoke)',
        'fixed_s': {'build_s': w['build_s'], 'init_round_s': w['init_round_s'],
                    'terminal_phase_s': w['terminal_phase_s'], 'sum': fixed},
        'wall': proj_wall,
        'disk_formula': ('log_c1 (init + cycle 1) + (REAL_CAP-1) x log_bytes_per_cycle + once (eval-dir files not '
                         'appended per cycle, incl. terminal xlsx) + REAL_CAP x eval_bytes_per_cycle (per-cycle '
                         'files: bytes / rounds) + REAL_CAP x live-record bytes/line + samples (projected wall / 5 s '
                         'x bytes/sample)'),
        'disk_inputs': {'log_c1': log[0], 'once_bytes': once, 'eval_bytes_per_cycle': eval_per_cycle,
                        'per_cycle_files': pcf, 'live_record_bytes_per_cycle': main_dir_per_cycle,
                        'sample_bytes': sample_bytes, 'eval_root_bytes_at_end': eval_total_end},
        'disk': disk,
        'caveat': 'three cycles; s/cycle fell 392 -> 272 -> 219 s with IPOPT iterations 3677 -> 2881 -> 2231; '
                  'no steady state is identified by this run',
    }

    out = {'schema': 'p515_s56_sp_smoke_summary_v1', 'utc': datetime.now(timezone.utc).isoformat(),
           'zero_solves': True, 'script_sha256': sha(os.path.abspath(__file__)),
           'inputs_sha256': {os.path.relpath(p, HERE): sha(p) for p in (
               rec_p, live_p, samp_p, os.path.join(ed, 'per_cycle_record.jsonl'),
               os.path.join(ed, 's56_cost_breakdown.json'), os.path.join(ed, 'evaluation_record.json'))},
           'instance': {'spec': rec['spec'], 'campaign_id': rec['campaign_id'], 'entry': rec['entry'],
                        'campaign': rec['campaign'], 'eval_dir': res['eval_dir']},
           'exit': {'launcher_exit_code_shell': 0, 'child_exit_code': res['exit_code'], 'status': res['status'],
                    'cycles_run': res['cycles_run'], 'record_ok': rec['record_ok'], 'error': rec['error'],
                    'refusals': rec['refusals'], 'monitor_fires': rec['monitor']['fires'],
                    'signals': rec['signals']['n_received'], 'guards_any_failure': rec['guards']['any_failure']},
           'solve_identity': {'declared': rec['result_summary']['base_solves_declared'],
                              'observed': res['solve_profile']['observed'],
                              'identity_holds': res['solve_profile']['identity_holds'],
                              'retry_solves_credited': res['solve_profile']['retry_solves_credited'],
                              'network_failures_classes': res['network_failures_summary']['classes'],
                              'local_solve_failures': res['local_solve_failures']},
           'walls': {**w, 'child_wall_s_parent_view': res['wall_s_parent_view'], 'launcher_wall_s': rec['wall_s']},
           'memory': {'peak_tree_rss_gib': mem['peak_tree_rss_gib'], 'peak_tree_rss_utc': mem['peak_tree_rss_utc'],
                      'peak_single_process': mem['peak_single_process'],
                      'peak_tree_footprint_gib': mem['peak_tree_footprint']['tree_footprint_gib'],
                      'child_ru_maxrss_gib': res['peak_rss']['child_python_process_ru_maxrss'] / GIB,
                      'production_state_ru_maxrss_gib': res['peak_rss']['production_state_peak_rss_ru_maxrss'] / GIB,
                      'max_swap_used_gib': mem['max_swap_used_gib'], 'max_swapout_delta_bytes':
                          mem['max_swapout_delta_bytes'], 'max_compressor_gib': mem['max_compressor_occupied_gib'],
                      'min_free_plus_inactive_gib': mem['min_free_plus_inactive_gib'],
                      'max_concurrent_ipopt': mem['max_concurrent_ipopt'], 'n_samples': mem['n_samples'],
                      'by_phase': phase_rss, 'sp_flags': mem['sp_flags'], 'sp_triggered': mem['sp_triggered']},
           'per_cycle': per_cycle,
           'terminal': terminal,
           'required_quantities_prelaunch': rec['prelaunch_checks']['required_quantities'],
           'ipopt_logs': {'inventory': os.path.basename(a.ipopt_inventory_out), 'n_files': inv['n_files'],
                          'total_bytes': inv['total_bytes']},
           'probe_comparison': PROBE,
           'projections_real_x0': projections}
    with open(a.out, 'x') as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps({'per_cycle_walls': walls_, 'projections': {k: v['projected_h'] for k, v in proj_wall.items()},
                      'disk_gib': {k: v['projected_gib'] for k, v in disk.items()},
                      'identity_abs_diff_eur': terminal['identity_abs_diff_eur'], 'phase_rss': phase_rss}, indent=1))


if __name__ == '__main__':
    main()
