"""P5.15 S56 CALIBRATION (a) UNDER SPEC v5 -- ZERO-SOLVE SUPPLEMENT to the committed evaluation
(`p515_s56_step4_calib_evaluate.py --spec <v5>`): the SP-pricing quantities the evaluator does not write.
Read-only on both campaign roots; writes ONE new JSON (open mode 'x') at --out.

Inputs (sha256 recorded): the evaluation JSON (--evaluation), the frozen spec v5 it names, the two launcher records
`v5_calib_{A,B}_launcher.json`, and each run's eval-dir `per_cycle_record.jsonl` and `evaluation_record.json`.

Definitions (every one stated operationally; k = ADMM cycle, 1..cap; b = block; "calibrated block" = 2025|Winter on A,
2035|Summer on B; 2025|Summer on B is merged-only, used only where a rule reads "every block of the instance"):
  dP_b(k)       = the evaluation's per-block series dP_omega_rms_MW (spec decision_rule.operational.interface_mismatch,
                  computed by the evaluator with p515_s56_step4_main_evaluate.capture_scenario_mismatch), MW
  e_b(k), price_b(k), o1_b(k) = the evaluation's series (EUR of total discounted cost; Q_b = settlement excluded in full)
  allowance_b   = the evaluation's decision.allowance_eur (228.64 2025|Winter, 187.56 2035|Summer)
  L_b           = the evaluation's decision.measured_level_dP_omega_rms_MW; L* = verdict.proposed_level_MW
                  (asserted == max(L_2025|Winter, L_2035|Summer))
  stay_b        = decision.first_cycle_of_the_final_within_allowance_stretch (smallest k0 with |e_b(k)| <= allowance_b
                  for every k in [k0, cap]); k_in_b = decision.k_in
  ccc(k)        = per_cycle_record row k consecutive_converged_cycles (production's own count; a cycle converges iff
                  every Boyd channel passes and every local solve succeeded); cert_N(k) iff ccc(k) >= N.
                  Production's certificate is cert_10 (spec required_consecutive_cycles 10); asserted: the first k with
                  cert_10(k) == K_old (46 A, 107 B)
  step(k)       = per_cycle_record row k objective_change_abs / objective_tolerance (rule ten: the step-to-threshold
                  ratio, here at every cycle; at k = cap it equals evaluation_record rule_ten.terminal_step_over_threshold,
                  asserted)
  stopping rules, each = the FIRST cycle k in [1, cap] satisfying (None if no such k):
    S0  production certification (old rule)          cert_10(k)
    S1  proposal added to S0, calibrated block       cert_10(k) and dP_calib(k) <= L*
    S1a proposal added to S0, every block            cert_10(k) and max_b dP_b(k) <= L*
    S2  S1a with persistence                         cert_10(k) and max_b dP_b(j) <= L* for every j in [k-9, k]
    S3  own-block level added to S0                  cert_10(k) and dP_calib(k) <= L_calib (the block's own level)
    S4  proposal alone (no certificate), calibrated  dP_calib(k) <= L*
    S5  production's instance-level mismatch         cert_10(k) and per_cycle_record scenario_mismatch_p_rms_mw(k) <= L*
        (beside: production's own field, aggregated over the instance's blocks; not the spec's per-block quantity)
    S6  raised certification length (handback 3 option): N_min = the smallest N >= 10 with
        first{k: cert_N(k)} >= stay_calib; the rule's stop cycle = first{k: cert_N_min(k)}
    S7  (r2) the SMALLER level added to S0, every block: cert_10(k) and max_b dP_b(k) <= L_min,
        L_min = min(L_2025|Winter, L_2035|Summer) (the alternative to the frozen proposal's larger level)
    oracle  k_in_calib (the decision rule's own entry cycle; needs the whole run to the cap, so not a stopping rule)
  at each stop cycle s, per block: e_b(s), |e_b(s)| / allowance_b (calibrated blocks), inside = |e_b(s)| <= allowance_b,
    stays = s >= stay_b, price_b(s), o1_b(s); step(s); s / K_old; s / 300; measured wall to s = sum_{j<=s} cycle_wall_s(j)
  max_excursion_b = max over k in [k_in_b, cap] of |e_b(k)| (and its cycle, its ratio to allowance_b): how close the
    calibrated block came back to its allowance after entering
  walls (MEASURED): per-cycle cycle_wall_s mean / median / min / max over all cycles, over production-depth cycles and
    over tail-depth cycles (the evaluation's tail_depth_cycles); launcher wall_s; child wall = batch_info end - start
  SP t_SP (PROJECTED, not measured): t_SP(n) = n x [307.6, 452.0] s (report (ii): memory probe cycle-2 / cycle-1 walls of
    the SRP1-grid 3 x 3 SP instance), evaluated at n = 300 and at n = each rule's stop cycle (the latter assumes the SP
    would stop at the calibration instance's cycle: unmeasured), and, as a second reading, the EV exit-read cycle
    ranges (1x 79-88, 2x 119-185; report (ii)) scaled by the rule's s / K_old ratio (unmeasured transfer)

Guards: SolveProfileGuard(permitted=()) installed before any repository import, verify(0); pickle load/loads blocked.

Launch (attached, both streams captured):
  python -u p515_s56_calib_v5_supplement.py --evaluation <calib_evaluation_*.json> --out <new json>
      > <stdout log> 2> <stderr log>
Exit: 0 every check holds; 3 a check failed; 2 refused (--out exists).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)
os.chdir(CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 calibration v5 supplement (never solve)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('calib v5 supplement: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('calib v5 supplement: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_calib_v5_supplement_v1'   # r2 (adds S7; S0-S6 unchanged from r1, 64e67962)
CALIBRATED = {'A': '2025|Winter', 'B': '2035|Summer'}
CERT_N = 10
K_SP = 300
T_SP_S_PER_CYCLE = (307.6, 452.0)      # report (ii): memory probe cycle 2 (low) / cycle 1 (high), SRP1-grid 3 x 3 SP
EV_EXIT_CYCLES = {'1x': (79, 88), '2x': (119, 185)}   # report (ii): measured EV exit read cycles
CHECKS = []


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} [S56 calib v5 supplement] {msg}', flush=True)


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _jsonl(path):
    with open(path, encoding='utf-8') as handle:
        return [json.loads(x) for x in handle if x.strip()]


def check(name, ok, detail=None):
    CHECKS.append({'check': name, 'held': bool(ok), 'detail': detail})
    if not ok:
        _log(f'CHECK FAILED: {name}: {detail}')


def first(ks, pred):
    return next((k for k in ks if pred(k)), None)


def wall_stats(xs):
    return ({'n': len(xs), 'mean_s': sum(xs) / len(xs), 'median_s': statistics.median(xs), 'min_s': min(xs),
             'max_s': max(xs)} if xs else {'n': 0})


def at_cycle(s, series, blocks, inst, K_old, rows, decisions):
    if s is None:
        return None
    out = {'cycle': s, 'cycles_over_K_old': s / K_old, 'cycles_over_300': s / K_SP,
           'step_to_threshold': rows[s]['objective_change_abs'] / rows[s]['objective_tolerance'],
           'measured_wall_to_cycle_s': sum(rows[j]['cycle_wall_s'] for j in range(1, s + 1)),
           't_SP_projected_h_at_this_cycle_count': [s * x / 3600.0 for x in T_SP_S_PER_CYCLE],
           't_SP_projected_note': ('PROJECTED: assumes the SP would stop at this cycle (unmeasured); t_SP(n) = n x '
                                   '[307.6, 452.0] s (report (ii))'),
           'ev_exit_cycles_scaled_by_ratio': {lvl: [round(c * s / K_old, 1) for c in rng]
                                              for lvl, rng in EV_EXIT_CYCLES.items()},
           'ev_exit_scaled_note': 'PROJECTED: EV exit read cycles x (s / K_old) (unmeasured transfer)',
           'blocks': {}}
    for bk in blocks:
        r = series[bk][s]
        e = {'e_b': r['e_b'], 'price_b': r['price_b'], 'o1': r['o1'], 'dP_omega_rms_MW': r['dP_omega_rms_MW'],
             'tail_depth': r['tail_depth']}
        d = decisions.get(bk)
        if d is not None:
            e['allowance_eur'] = d['allowance_eur']
            e['abs_e_over_allowance'] = abs(r['e_b']) / d['allowance_eur']
            e['inside'] = abs(r['e_b']) <= d['allowance_eur']
            stay = d['first_cycle_of_the_final_within_allowance_stretch']
            e['stays_to_cap'] = stay is not None and s >= stay
        out['blocks'][bk] = e
    return out


def instance(inst, ev, spec, verdict, levels):
    res = ev['instances'][inst]
    cap = res['cap']
    K_old = spec['decision_rule']['K_old'][inst]
    ed = res['eval_dir']
    pcr_path = os.path.join(ed, 'per_cycle_record.jsonl')
    rec_path = os.path.join(ed, 'evaluation_record.json')
    rows_l = _jsonl(pcr_path)
    rows = {r['cycle']: r for r in rows_l}
    rec = _load(rec_path)
    ks = list(range(1, cap + 1))
    check(f'{inst}: per_cycle_record has cycles 1..cap', sorted(rows) == ks, len(rows))
    blocks = list(res['blocks'])
    series = {bk: {x['cycle']: x for x in res['blocks'][bk]['series']} for bk in blocks}
    check(f'{inst}: every block series has cycles 1..cap', all(sorted(series[bk]) == ks for bk in blocks))
    decisions = {bk: res['blocks'][bk]['decision'] for bk in blocks if 'decision' in res['blocks'][bk]}
    cal = CALIBRATED[inst]
    d = decisions[cal]
    L_star = verdict['proposed_level_MW']
    L_own = d['measured_level_dP_omega_rms_MW']
    stay = d['first_cycle_of_the_final_within_allowance_stretch']
    ccc = {k: rows[k]['consecutive_converged_cycles'] for k in ks}
    cert = {k: ccc[k] >= CERT_N for k in ks}
    s0 = first(ks, lambda k: cert[k])
    check(f'{inst}: first cert_10 cycle == K_old', s0 == K_old, {'first_cert_10': s0, 'K_old': K_old})
    step_cap = rows[cap]['objective_change_abs'] / rows[cap]['objective_tolerance']
    check(f'{inst}: step(cap) == record rule_ten.terminal_step_over_threshold',
          abs(step_cap - rec['rule_ten']['terminal_step_over_threshold']) <= 1e-12 * max(1.0, step_cap),
          {'step_cap': step_cap, 'record': rec['rule_ten']['terminal_step_over_threshold']})
    dpmax = {k: max(series[bk][k]['dP_omega_rms_MW'] for bk in blocks) for k in ks}
    dpcal = {k: series[cal][k]['dP_omega_rms_MW'] for k in ks}
    prod_dp = {k: rows[k].get('scenario_mismatch_p_rms_mw') for k in ks}
    rules = {
        'S0_production_certification': s0,
        'S1_proposal_plus_cert_calibrated_block': first(ks, lambda k: cert[k] and dpcal[k] <= L_star),
        'S1a_proposal_plus_cert_every_block': first(ks, lambda k: cert[k] and dpmax[k] <= L_star),
        'S2_proposal_plus_cert_every_block_10_consecutive': first(
            ks, lambda k: cert[k] and k >= 10 and all(dpmax[j] <= L_star for j in range(k - 9, k + 1))),
        'S3_own_level_plus_cert_calibrated_block': first(ks, lambda k: cert[k] and dpcal[k] <= L_own),
        'S4_proposal_alone_calibrated_block': first(ks, lambda k: dpcal[k] <= L_star),
        'S5_production_instance_mismatch_plus_cert': first(
            ks, lambda k: cert[k] and prod_dp[k] is not None and prod_dp[k] <= L_star),
    }
    # S6: raised certification length
    n_min, s6 = None, None
    if stay is not None:
        for N in range(CERT_N, cap + 1):
            kN = first(ks, lambda k, N=N: ccc[k] >= N)
            if kN is None:
                break
            if kN >= stay:
                n_min, s6 = N, kN
                break
    rules['S6_raised_certification_length'] = s6
    L_min = min(levels.values())
    rules['S7_min_level_plus_cert_every_block'] = first(ks, lambda k: cert[k] and dpmax[k] <= L_min)
    rules['oracle_k_in'] = d['k_in']
    out = {'cap': cap, 'K_old': K_old, 'calibrated_block': cal, 'L_star_MW': L_star, 'L_own_MW': L_own, 'L_min_MW': L_min,
           'stay_from_cycle': stay, 'k_in': d['k_in'], 'S6_N_min': n_min,
           'rules': {name: at_cycle(s, series, blocks, inst, K_old, rows, decisions) for name, s in rules.items()}}
    # the calibrated block's excursion after entry
    for bk, dd in decisions.items():
        if dd.get('k_in') is not None:
            rng = [k for k in ks if k >= dd['k_in']]
            kx = max(rng, key=lambda k: abs(series[bk][k]['e_b']))
            out.setdefault('max_excursion_after_k_in', {})[bk] = {
                'cycle': kx, 'abs_e_b': abs(series[bk][kx]['e_b']),
                'over_allowance': abs(series[bk][kx]['e_b']) / dd['allowance_eur']}
    # production's instance-level mismatch vs the evaluator's per-block quantity (beside)
    if len(blocks) == 1:
        diffs = [abs(prod_dp[k] - dpcal[k]) / max(abs(dpcal[k]), 1e-300) for k in ks if prod_dp[k] is not None]
        out['production_scenario_mismatch_p_rms_vs_evaluator_single_block'] = {
            'max_rel_diff': max(diffs) if diffs else None, 'n': len(diffs)}
    else:
        out['production_scenario_mismatch_p_rms_vs_evaluator_single_block'] = {
            'not_applicable': 'instance has two blocks; production aggregates over both'}
    out['dP_series_at'] = {k: {'production_scenario_mismatch_p_rms_mw': prod_dp[k],
                               **{f'dP_{bk}': series[bk][k]['dP_omega_rms_MW'] for bk in blocks}}
                           for k in sorted({K_old, d['k_in'] or K_old, cap} | {s for s in rules.values() if s})}
    # walls (MEASURED)
    tail = set(res['tail_depth_cycles'])
    walls = [rows[k]['cycle_wall_s'] for k in ks]
    lrec = _load(res['launcher_record']['path'])
    tl = lrec['batch_info']['timeline']
    out['walls_measured'] = {
        'all_cycles': wall_stats(walls),
        'production_depth_cycles': wall_stats([rows[k]['cycle_wall_s'] for k in ks if k not in tail]),
        'tail_depth_cycles': wall_stats([rows[k]['cycle_wall_s'] for k in ks if k in tail]),
        'sum_cycle_wall_s': sum(walls), 'launcher_wall_s': lrec['wall_s'],
        'child_wall_s_batch_timeline': tl[-1]['t'] - tl[0]['t'],
        'monitor_projection': (lrec.get('monitor') or {}).get('projection'),
    }
    out['terminal'] = {'cycle': cap, 'step_to_threshold': step_cap,
                       'boyd_terminal_ratio_max_per_channel': rec['rule_ten']['boyd_terminal_ratio_max_per_channel'],
                       'blocks': {bk: {'e_b': series[bk][cap]['e_b'], 'price_b': series[bk][cap]['price_b'],
                                       'o1': series[bk][cap]['o1']} for bk in blocks}}
    out['at_K_old'] = at_cycle(K_old, series, blocks, inst, K_old, rows, decisions)
    out['inputs'] = {'per_cycle_record': {'path': pcr_path, 'sha256': _sha(pcr_path)},
                     'evaluation_record': {'path': rec_path, 'sha256': _sha(rec_path)},
                     'launcher_record': {'path': res['launcher_record']['path'],
                                         'sha256': _sha(res['launcher_record']['path'])}}
    check(f'{inst}: launcher record sha == evaluation', out['inputs']['launcher_record']['sha256']
          == res['launcher_record']['sha256'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evaluation', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        _log(f'REFUSED: {a.out} exists')
        return 2
    ev = _load(a.evaluation)
    spec_path = ev['spec']['path']
    spec = _load(spec_path)
    check('spec sha256 == evaluation', _sha(spec_path) == ev['spec']['sha256'])
    check('evaluation has no errors', not ev['errors'], ev['errors'])
    verdict = ev['decision_rule_verdict']
    lv = {CALIBRATED[i]: ev['instances'][i]['blocks'][CALIBRATED[i]]['decision']['measured_level_dP_omega_rms_MW']
          for i in ('A', 'B')}
    check('L* == max of the two measured levels', verdict.get('proposed_level_MW') == max(lv.values()),
          {'L_star': verdict.get('proposed_level_MW'), 'levels': lv})
    res = {'schema': SCHEMA, 'utc': _utc(), 'script': SCRIPT, 'script_sha256': _sha(SCRIPT),
           'evaluation': {'path': a.evaluation, 'sha256': _sha(a.evaluation)},
           'spec': {'path': spec_path, 'sha256': ev['spec']['sha256']},
           'objective_convention': ('EUR of total discounted cost; Q_b = settlement excluded in full (V-1 primary; pin '
                                    'excluded, salvage separate); e_b = Q_b - w_b C_central; price_b = -sum_agents(b) w '
                                    'settlement_total; o1 = e_b - price_b (the evaluation\'s convention)'),
           'verdict_outcome': verdict['outcome'], 'levels_MW': lv, 'L_star_MW': verdict.get('proposed_level_MW'),
           't_SP_basis': {'s_per_cycle': list(T_SP_S_PER_CYCLE), 'at_K_300_h': [K_SP * x / 3600.0
                                                                                for x in T_SP_S_PER_CYCLE],
                          'source': 'P5_15_S56_REPORT_ii.md (t_SP extrapolation; PROJECTED)',
                          'ev_exit_read_cycles': EV_EXIT_CYCLES},
           'definitions': __doc__, 'instances': {}}
    for inst in ('A', 'B'):
        res['instances'][inst] = instance(inst, ev, spec, verdict, lv)
    res['checks'] = CHECKS
    res['guard'] = {'counts': dict(GUARD.counts), 'verify_failures': GUARD.verify(0), 'pickle_counts': PICKLE_COUNTS}
    ok = all(c['held'] for c in CHECKS) and not res['guard']['verify_failures'] and not any(PICKLE_COUNTS.values())
    res['all_checks_held'] = ok
    with open(a.out, 'x', encoding='utf-8') as handle:
        GRIO.dump(res, handle, indent=1, default=GRIO.json_default_item)
    _log(f'-> {a.out} ({_sha(a.out)}); checks {sum(c["held"] for c in CHECKS)}/{len(CHECKS)}; guard {GUARD.counts}')
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())
