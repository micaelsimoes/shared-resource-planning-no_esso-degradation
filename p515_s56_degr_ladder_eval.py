"""P5.15 S56 D1d -- ZERO-SOLVE EVALUATION of the degradation ladder at 2x (TASKS.md "S56 final order (author,
2026-12-03)": D1d -- value, value - I, EFC/day, min SoH; TV convention stated). Read-only on every eval dir; writes
only --out (a NEW directory). Vehicle-agnostic: it reads settled eval dirs given on the command line, so the same
script evaluates the baseline record now (the dry run) and the ladder arms after their launch.

ROWS. One per arm: 'baseline' (the settled 2x record of n7_y2025_p0.25_e1, no model variant), 'no_ageing',
'cycling_only' (the harness model variants of `p515_s56_degr_ladder_checks.settled_config`). Each against the settled
2x record of x0 (the reference; the model variant does not change x0's built model: check 3 of D1a).

IDENTITY (rule: record the instance). Each eval dir's evaluation_record.json must carry the eval key the D1a
configuration composes for (plan, arm) (`p515_s56_search_driver.compose_eval_key` under the 2x settled configuration,
+ the arm's model_variant) and the plan's candidate key; the record's model_variant (if any) must equal the arm's.

THE OLD TABLE (the manuscript's ageing table: W160 export T8 / Overleaf Table 11 "Ageing arms at minimum SoH 0.70,
fixed plan (unit at node 7, 0.25 MVA / 1 MWh), gross"; columns built by `p515_s53_w160_step6_freeze_export.py` T8 from
`p515_s53_w157_step6_tables.ageing`, values from `p515_s53_w135_resettle_ext_campaign.py` DEFINITIONS['per_cell']):
  value          = Q(0) - Q(x), gross (settlement excluded), EUR of total discounted cost
  value - I      = value - I(x)
  floor binds    = the first block year whose cohort-2025 floor row is active (|SoH - soh_min| <= 1e-6); 'never'
  AE (PV-wtd)    = p515_s46_ageing_mechanism.pv(SoH_used per block) = sum_y w_y SoH_used[y] / sum_y w_y,
                   w_y = 1 / 1.02**(y - 2025), SoH_used = E_available / E_rated of node 7, cohort 2025
  EFC/day (PV-wtd) = p515_s46_ageing_mechanism.pv(efc_per_day per block), efc_per_day = avg / (2 E_rated)
Here the per-block values are read from what a settled S56 run preserves: `s56_cost_breakdown.json`
`per_cohort_throughput` (`p515_s56_cohort_diagnostics.cohort_degradation`: avg throughput from the cohort's own power
values -- eta_ch pch dt + pdch dt / eta_dch, day-weighted --, efc_per_day = avg / (2 E_rated), soh_cumul = END-of-block
SoH, e_available_mwh = the model's E_available); E_rated = avg / (2 efc_per_day). Where a record also carries the old
source (`ageing_trajectory_terminal`, written for model-variant entries), both are compared per block.
  min SoH        = min over the blocks of the END-of-block SoH (soh_cumul) of the live cohort (= its 2035 value, SoH
                   being non-increasing); beside it the SoH-floor sidecar's minimum at K.
The weights w_y are the old definition's literal; the instance's DiscountFactor (the derived case file) is read and
must give the same w_y (checked).

VALUE (objective convention, stated on every row: EUR of total discounted cost at K = 300; gross =
gross_operational_cost, settlement excluded; TV = the terminal value credit at K, in the objective (convention (i)):
  value_i        = net(x0) - net(x) = (gross(x0) - TV(x0)) - (gross(x) - TV(x))   [= gross(x0) - gross(x) + TV(x) when
                   TV(x0) = 0, checked]
  value_noTV     = gross(x0) - gross(x)            (beside; the plan was optimised with TV in the objective)
  margin         = value_i - I(x) = -(F_set(x) - F_set(x0)), F = I + gross - TV (`map_record`); both computed, equal
  resolution     = V_pair = P.v_pair(V_x, V_x0), R = 10,000 EUR, P.classify_settled(x, x0); the Expert's reporting rule
                   (comparisons within ~3 kEUR of R unresolved) is quoted, not applied.

--dry-run: the baseline row must reproduce the committed 2x phase value dF_set(unit - x0) of phase2x_ev_v3/
phase_results.json (report.candidates, label n7_y2025_p0.25_e1, confirmation.dF_set) exactly (float equality).

Guards: SolveProfileGuard(permitted=()) before any repository import, verified at 0 with the imported modules' guards;
pickle.load / loads blocked (0 calls).
Usage (attached, both streams captured):
  <python> -u p515_s56_degr_ladder_eval.py --x0-dir <x0 settled eval dir> --arm baseline=<dir> [--arm no_ageing=<dir>
      --arm cycling_only=<dir>] --out <new dir> [--dry-run] > <out>_stdout.log 2> <out>_stderr.log
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 D1d degradation-ladder evaluation (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('degradation-ladder evaluation: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('degradation-ladder evaluation: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s46_ageing_mechanism as M46A  # noqa: E402  -- the old table's pv() and weights (installs its own guard)
import p515_s56_degr_ladder_checks as DC  # noqa: E402  -- the arms (settled_config, arm_entry_options)
import p515_s56_fixed_plan as FP  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_degr_ladder_eval_v1'
CHECKS = []
LIVE = ('7', '2025')                 # the reference unit's live cohort (node 7, cohort 2025), asserted from the record
FLOOR_TOL = FP.FLOOR_ACTIVE_TOL      # 1e-6, the sidecar writer's rule and the old table's
PHASE2X_RESULTS_REL = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'phase2x_ev_v3', 'phase_results.json')
EXPERT_REPORTING_RULE = ('Expert ruling 3 (2026-11-29 handback): in the text, comparisons within ~3 kEUR of R are '
                         'unresolved (reporting rule; the frozen classifiers are unchanged)')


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


def _fin(v):
    return D._fin(v)


def pv_weights_check(hz):
    """The old weights against the instance's DiscountFactor (derived case file of the 2x configuration)."""
    case = os.path.join(REPO, hz['by_depth']['settled']['configuration']['derived_instance']['case_path'])
    r = float(json.load(open(case))['DiscountFactor'])
    w_inst = [1.0 / (1.0 + r) ** (y - M46A.YEARS[0]) for y in M46A.YEARS]
    return {'years': list(M46A.YEARS), 'w_old_definition': list(M46A.W), 'discount_factor_instance': r,
            'w_instance': w_inst, 'equal': w_inst == list(M46A.W), 'case_file': os.path.relpath(case, REPO)}


def ageing_columns(eval_dir, rec, soh_min):
    """Per block of the live cohort, from s56_cost_breakdown.json per_cohort_throughput (+ the old source when the
    record carries it); the PV-weighted AE / EFC/day; min SoH; the floor year; the sidecar's min."""
    bk = D.load_json(os.path.join(eval_dir, 's56_cost_breakdown.json'))
    pct = bk.get('per_cohort_throughput') or {}
    live = [(n, k.split('|')[0]) for n, per in pct.items() for k in (per or {})]
    live = sorted(set(live))
    out = {'source': 's56_cost_breakdown.json per_cohort_throughput (p515_s56_cohort_diagnostics.cohort_degradation)',
           'live_cohorts': [list(x) for x in live]}
    if live != [LIVE]:
        out['error'] = f'live cohorts {live} != [{LIVE}]'
        return out
    per = pct[LIVE[0]]
    blocks = []
    for y in M46A.YEARS:
        c = per.get(f'{LIVE[1]}|{y}')
        if c is None:
            out['error'] = f'block {y} missing for cohort {LIVE}'
            return out
        e_rated = c['avg_throughput_mwh_per_day'] / (2.0 * c['efc_per_day']) if c['efc_per_day'] else None
        blocks.append({'block_year': y, 'efc_per_day': c['efc_per_day'], 'soh_end': c['soh_cumul'],
                       'e_available_mwh': c['e_available_mwh'], 'e_rated_mwh_derived': e_rated,
                       'soh_used': (c['e_available_mwh'] / e_rated) if e_rated else None,
                       'D_solved': c['D_solved'], 'avg_throughput_mwh_per_day': c['avg_throughput_mwh_per_day'],
                       'D_abs_diff_own_throughput': c['abs_diff']})
    out['blocks'] = blocks
    out['AE_pv'] = M46A.pv([b['soh_used'] for b in blocks]) if all(_fin(b['soh_used']) for b in blocks) else None
    out['EFC_per_day_pv'] = M46A.pv([b['efc_per_day'] for b in blocks])
    out['min_soh'] = min(b['soh_end'] for b in blocks)
    out['terminal_soh'] = blocks[-1]['soh_end']
    out['floor_year'] = next((b['block_year'] for b in blocks if abs(b['soh_end'] - soh_min) <= FLOOR_TOL), None)
    out['soh_min'] = soh_min
    tc = FP.terminal_components(eval_dir, D.MAPPING_PARAMETERS['W'])
    out['sidecar'] = {k: tc['soh_floor'].get(k) for k in ('cycle', 'min_soh', 'any_active', 'source', 'rule')}
    att = rec.get('ageing_trajectory_terminal')
    if att:
        cells = sorted([c for c in ((att.get('nodes') or {}).get(LIVE[0]) or {}).get('cells') or []
                        if str(c.get('investment_year')) == LIVE[1]], key=lambda c: int(c['y']))
        out['old_source'] = {'available_energy_soh_point': att.get('available_energy_soh_point'),
                             'ageing_enabled': att.get('ageing_enabled'),
                             'per_block': [{k: c.get(k) for k in ('block_year', 'efc_per_day',
                                                                  'soh_used_for_available_energy', 'soh_end', 'D',
                                                                  'phi_cal_in_model', 'cl_eff')} for c in cells]}
        if [str(c['block_year']) for c in cells] == [str(y) for y in M46A.YEARS]:
            out['old_source']['AE_pv'] = M46A.pv([c['soh_used_for_available_energy'] for c in cells])
            out['old_source']['EFC_per_day_pv'] = M46A.pv([c['efc_per_day'] for c in cells])
            out['old_source']['max_abs_diff_vs_breakdown'] = {
                'efc_per_day': max(abs(c['efc_per_day'] - b['efc_per_day']) for c, b in zip(cells, blocks)),
                'soh_used': max(abs(c['soh_used_for_available_energy'] - b['soh_used']) for c, b in zip(cells, blocks)),
                'soh_end': max(abs(c['soh_end'] - b['soh_end']) for c, b in zip(cells, blocks))}
    return out


def read_row(label, eval_dir, plan_label, orc, lattice, by_label, variant, hz):
    import p515_s44_campaign_harness as H
    z = by_label[plan_label]
    rp = os.path.join(eval_dir, 'evaluation_record.json')
    rec = D.load_json(rp)
    opts = DC.arm_entry_options(orc, z, variant)
    bd = hz['by_depth']['settled']
    key = D.compose_eval_key(H, bd['configuration'], opts, int(bd['cap']),
                             H.candidate_key(lattice.canonical_of_z(tuple(z))))
    summ = D.map_record(D.read_eval_files(eval_dir), P.DEPTH_SETTLED)
    tc = FP.terminal_components(eval_dir, D.MAPPING_PARAMETERS['W'])
    row = {'label': label, 'plan': plan_label, 'z': list(z), 'eval_dir': os.path.relpath(eval_dir, REPO),
           'record_sha256': _sha(rp), 'eval_key': rec.get('eval_key'), 'eval_key_expected': key,
           'candidate_key': rec.get('candidate_key'), 'candidate_key_expected': lattice.key(tuple(z)),
           'model_variant_record': rec.get('model_variant'), 'model_variant_arm': variant,
           'exit_code': int(open(os.path.join(eval_dir, 'exit_code.txt')).read().strip()),
           'status_settled': summ.get('status'), 'F_set': summ.get('F'), 'V': summ.get('V'),
           'gates_pass': summ.get('gates_pass'), 'K': tc['K'], 'cycles_run': rec.get('cycles_run'),
           'I': tc['I'], 'gross': tc['gross_operational_cost'], 'TV': tc['terminal_salvage_value'],
           'F_i_convention': tc['F_i_convention'], 'F_noTV': tc['F_noTV'], 'S_noTV_last_W': tc['S_noTV'],
           'TV_range_last_W': tc['TV_range_last_W'], 'breakdown': tc['breakdown'], 'summary': summ}
    return row, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--x0-dir', required=True)
    ap.add_argument('--arm', action='append', default=[], help='LABEL=EVAL_DIR, LABEL in baseline/no_ageing/'
                                                                'cycling_only')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    out_dir = os.path.join(REPO, args.out) if not os.path.isabs(args.out) else args.out
    if os.path.exists(out_dir):
        log(f'REFUSED: {out_dir} exists (write-once)')
        return 2
    arms = {}
    for a in args.arm:
        lab, _, d = a.partition('=')
        if lab not in ('baseline',) + DC.LADDER_ARMS or not d or lab in arms:
            log(f'REFUSED: --arm {a!r}')
            return 2
        arms[lab] = d if os.path.isabs(d) else os.path.join(REPO, d)
    if not arms:
        log('REFUSED: no --arm')
        return 2
    os.makedirs(out_dir)
    res = {'schema': SCHEMA, 'started_utc': datetime.now(timezone.utc).isoformat(), 'dry_run': args.dry_run,
           'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                                      text=True).stdout.strip(),
           'script_sha256': _sha(os.path.abspath(__file__)), 'interpreter': sys.executable,
           'objective_convention': ('EUR of total discounted cost at K; gross = gross_operational_cost (settlement '
                                    'excluded); TV = terminal value credit at K, IN the objective (convention (i)); '
                                    'value_i = net(x0) - net(x), net = gross - TV; value_noTV = gross(x0) - gross(x); '
                                    'margin = value_i - I(x) = -(F_set(x) - F_set(x0)), F = I + gross - TV'),
           'old_table_definitions': {
               'source': 'manuscript ageing table = W160 export T8 (p515_s53_w160_step6_freeze_export.py, T8 columns) '
                         'from p515_s53_w157_step6_tables.ageing; AE / EFC defined in p515_s53_w135_resettle_ext_'
                         'campaign.py DEFINITIONS per_cell and p515_s46_ageing_mechanism.py (pv, W)',
               'AE': 'pv(SoH_used per block), w_y = 1/1.02**(y-2025), SoH_used = E_available / E_rated (node 7, '
                     'cohort 2025)',
               'EFC_per_day': 'pv(efc_per_day per block), efc_per_day = avg / (2 E_rated)',
               'floor_binds': 'first block year with |SoH_end - soh_min| <= 1e-6, else never',
               'min_soh': 'min over blocks of the END-of-block SoH of the live cohort (added by D1; the old table '
                          'had the floor-binds column)'},
           'expert_reporting_rule': EXPERT_REPORTING_RULE}
    try:
        hz, decl, variants = DC.settled_config(REPO)
        soh_min = float(decl['minimum_soh'])
        res['variants'] = {k: variants[k] for k in ('baseline',) + DC.LADDER_ARMS}
        res['ess_ageing_baseline_declared'] = decl
        w = pv_weights_check(hz)
        res['pv_weights'] = w
        ck('the old weights w_y = 1/1.02**(y-2025) equal the instance DiscountFactor\'s (bitwise)', w['equal'], w)
        lattice = D.build_lattice(REPO)[0]
        by_label = {lattice.label(z): z for z in D.enumerate_domain(lattice)}
        orc = D.HarnessOracle({'harness': hz, 'oracle': {'kind': 'harness'}, 'search_id': 'degr_eval',
                               'arm': 'degr_eval', 'mapping': D.MAPPING_PARAMETERS}, lattice, lock_path=None)
        x0_dir = args.x0_dir if os.path.isabs(args.x0_dir) else os.path.join(REPO, args.x0_dir)
        x0, _x0rec = read_row('x0', x0_dir, DC.X0, orc, lattice, by_label, None, hz)
        res['x0'] = x0
        rows = []
        for lab in ('baseline',) + DC.LADDER_ARMS:
            if lab not in arms:
                continue
            row, rec = read_row(lab, arms[lab], DC.UNIT, orc, lattice, by_label, variants[lab], hz)
            row['ageing'] = ageing_columns(arms[lab], rec, soh_min)
            rows.append(row)
        for r in [x0] + rows:
            ck(f'{r["label"]}: record identity (eval key = the D1a composition for ({r["plan"]}, {r["label"]}); '
               f'candidate key; model variant as declared)',
               r['eval_key'] == r['eval_key_expected'] and r['candidate_key'] == r['candidate_key_expected']
               and r['model_variant_record'] == r['model_variant_arm'],
               {'eval_key16': [str(r['eval_key'])[:16], r['eval_key_expected'][:16]]})
            ck(f'{r["label"]}: exit 0, settled at K = cycles_run = 300, gates pass',
               r['exit_code'] == 0 and r['status_settled'] == D.SETTLED_STATUS and r['K'] == 300
               and r['cycles_run'] == 300 and r['gates_pass'] is True,
               {k: r[k] for k in ('exit_code', 'status_settled', 'K', 'cycles_run', 'gates_pass')})
            ck(f'{r["label"]}: F_set (map_record) == I + gross - TV at K (the convention-(i) reconstruction)',
               _fin(r['F_set']) and _fin(r['F_i_convention'])
               and abs(r['F_set'] - r['F_i_convention']) <= 1e-6 * max(1.0, abs(r['F_set'])),
               [r['F_set'], r['F_i_convention']])
        ck('x0: no storage investment (I = 0) and TV(x0) = 0', x0['I'] == 0.0 and x0['TV'] == 0.0,
           {'I': x0['I'], 'TV': x0['TV']})
        table = []
        for r in rows:
            v_i = (x0['gross'] - x0['TV']) - (r['gross'] - r['TV'])
            v_task = x0['gross'] - r['gross'] + r['TV']
            v_no = x0['gross'] - r['gross']
            margin = v_i - r['I']
            dF = r['F_set'] - x0['F_set']
            vp = P.v_pair(r['V'], x0['V']) if isinstance(r['V'], dict) and isinstance(x0['V'], dict) else None
            try:
                cls = P.classify_settled(r['summary'], x0['summary'], P.R_EUR)
            except P.PolicyError as error:
                cls = {'class': None, 'reason': str(error)}
            ag = r['ageing']
            t = {'arm': r['label'], 'plan': r['plan'], 'eval_key16': r['eval_key'][:16], 'I': r['I'],
                 'gross': r['gross'], 'TV': r['TV'], 'value_i': v_i, 'value_task_form': v_task, 'value_noTV': v_no,
                 'margin_value_minus_I': margin, 'dF_set_vs_x0': dF, 'margin_noTV': v_no - r['I'],
                 'V_pair': vp, 'R': P.R_EUR, 'class_settled_vs_x0': cls.get('class'),
                 'within_3k_of_R': (abs(abs(dF) - P.R_EUR) < 3000.0) if _fin(dF) else None,
                 'S_noTV_last_W_x': r['S_noTV_last_W'], 'S_noTV_last_W_x0': x0['S_noTV_last_W'],
                 'EFC_per_day_pv': ag.get('EFC_per_day_pv'), 'AE_pv': ag.get('AE_pv'), 'min_soh': ag.get('min_soh'),
                 'terminal_soh': ag.get('terminal_soh'), 'floor_binds': ag.get('floor_year') or 'never',
                 'per_block': ag.get('blocks')}
            table.append(t)
            ck(f'{r["label"]}: margin = value_i - I equals -(F_set(x) - F_set(x0)) (relative 1e-9)',
               abs(margin + dF) <= 1e-9 * max(1.0, abs(margin)), [margin, -dF])
            ck(f'{r["label"]}: value_i equals the task form gross(x0) - gross(x) + TV(x) (TV(x0) = 0)',
               v_i == v_task or abs(v_i - v_task) <= 1e-6, [v_i, v_task])
            # Scoped per arm (D1d fix): the D-consistency clause compares D solved with the CYCLING-LAW D from the
            # cohort's own throughput; the no_ageing arm's D row is 'D == 0' by design (D1a check 1), so for an arm
            # whose variant has ageing_enabled False the clause is D solved == 0 exactly in every block instead.
            ageing_off = (r['model_variant_arm'] or {}).get('ageing_enabled') is False
            d_clause = ((lambda b: b['D_solved'] == 0.0) if ageing_off
                        else (lambda b: b['D_abs_diff_own_throughput'] <= 1e-9))
            ck(f'{r["label"]}: ageing columns computed from preserved artefacts (one live cohort, node 7 / 2025; '
               f'three blocks; E_rated = 1 MWh derived; '
               + ('D solved == 0 exactly (ageing off: D row is D == 0)' if ageing_off
                  else 'D solved = D from own throughput <= 1e-9') + ')',
               'error' not in ag and all(abs(b['e_rated_mwh_derived'] - 1.0) <= 1e-9 for b in ag['blocks'])
               and all(d_clause(b) for b in ag['blocks']),
               ag.get('error') or {'ageing_off': ageing_off,
                                   'D_solved': [b['D_solved'] for b in ag.get('blocks') or []],
                                   'D_abs_diff_own_throughput': [b['D_abs_diff_own_throughput']
                                                                 for b in ag.get('blocks') or []]})
            ck(f'{r["label"]}: min SoH (breakdown) equals the SoH-floor sidecar minimum at K (1e-9)',
               _fin(ag.get('min_soh')) and _fin(ag['sidecar'].get('min_soh'))
               and abs(ag['min_soh'] - ag['sidecar']['min_soh']) <= 1e-9 and ag['sidecar']['cycle'] == r['K'],
               [ag.get('min_soh'), ag['sidecar']])
            if ag.get('old_source'):
                d = ag['old_source'].get('max_abs_diff_vs_breakdown') or {}
                ck(f'{r["label"]}: the old source (ageing_trajectory_terminal) agrees with the breakdown per block '
                   f'(efc_per_day, SoH_used, SoH_end <= 1e-9)', d and all(v <= 1e-9 for v in d.values()), d)
        res['table'] = table
        res['rows'] = rows
        if args.dry_run:
            pr = D.load_json(os.path.join(REPO, PHASE2X_RESULTS_REL))
            hit = [c for c in pr['report']['candidates'] if c.get('label') == DC.UNIT]
            ref = (hit[0].get('confirmation') or {}).get('dF_set') if len(hit) == 1 else None
            base = next((t for t in table if t['arm'] == 'baseline'), None)
            res['dry_run_reference'] = {'file': PHASE2X_RESULTS_REL, 'sha256': _sha(os.path.join(REPO,
                                                                                                PHASE2X_RESULTS_REL)),
                                        'path': f'report.candidates[label={DC.UNIT}].confirmation.dF_set',
                                        'dF_set': ref, 'reproduced_dF_set': base and base['dF_set_vs_x0']}
            ck('dry run: the baseline dF_set(unit - x0) reproduces the committed 2x phase value (float equality)',
               base is not None and ref is not None and base['dF_set_vs_x0'] == ref,
               res['dry_run_reference'])
    except (D.Refused, OSError, ValueError, KeyError, TypeError) as error:
        import traceback
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
        ck('evaluation ran without error', False, res['error'])
    guards = {'own': GUARD.verify(0), 'p515_s46_ageing_mechanism': M46A.GUARD.verify(0),
              'p515_s56_degr_ladder_checks': DC.GUARD.verify(0)}
    res['guards'] = {k: {'verify_0': v} for k, v in guards.items()}
    res['pickle_counts'] = dict(PICKLE_COUNTS)
    ck('zero solves: every guard verified at 0; pickle load / loads 0',
       all(not v for v in guards.values()) and not any(PICKLE_COUNTS.values()), {'guards': guards,
                                                                                   'pickle': PICKLE_COUNTS})
    res['checks'] = CHECKS
    res['n_checks'] = len(CHECKS)
    res['n_failed'] = sum(1 for c in CHECKS if not c['ok'])
    res['finished_utc'] = datetime.now(timezone.utc).isoformat()
    with open(os.path.join(out_dir, 'degr_ladder_eval.json'), 'x') as handle:
        GRIO.dump(res, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)
    for t in res.get('table') or []:
        log(f"{t['arm']:>13}: value_i {t['value_i']:,.2f}  value_noTV {t['value_noTV']:,.2f}  I {t['I']:,.2f}  "
            f"margin {t['margin_value_minus_I']:,.2f}  V_pair {t['V_pair']}  class {t['class_settled_vs_x0']}  "
            f"EFC/day(pv) {t['EFC_per_day_pv']}  AE(pv) {t['AE_pv']}  min SoH {t['min_soh']}  "
            f"floor {t['floor_binds']}")
    log(f"{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks hold")
    return 0 if res['n_failed'] == 0 else 3


if __name__ == '__main__':
    sys.exit(main())
