"""P5.15 S56 FIXED-PLAN SETTLED LAUNCHES -- ZERO-SOLVE EVALUATION of a fixed-plan root (TASKS.md step 6f: ladder_3x_v1,
ladder_1p5x_v1, phase2x_notv_v1). Read-only on every root; writes only --out (a NEW directory). It is also the
read-only check of the one launch after the run.

With the driver's own code and the fixed-plan routing (`p515_s56_fixed_plan.install`):
  A  the spec: a fixed-plan spec whose name carries its hash; NO CODE DRIFT against its code_sha256 (start and end).
  B  the launch checks (`verify_fixed_at_launch`): cache root and comparison roots re-verified equal to the freeze.
  C  the chain: `phase_cache` + `phase_replay` re-derive the root; the replayed state plus one step is terminated and
     equals the results' state; exactly ONE launch, a settled block of exactly the declared plans in order.
  D  the report and the prediction inputs recomputed (`fixed_terminal_report`, `fixed_prediction_inputs`) equal the
     results' (byte-equal); harness oracle: an independent re-read of each settled eval dir (`map_record` settled == the
     summary; the terminal step |F(K) - F(K-1)| on F and on I + gross).
  E  the recorded predictions by their frozen `evaluated_as`: M (MUST HOLD; failure -> exit 5) and, by id, L3-a,
     L3-b, L3-T (ladder 3x), L15-a, L15-b (ladder 1.5x; the settled values at the other price levels read from the
     committed roots by exact eval key), P1, P2, R-pairs, R-conv, R-soh (no-TV; the (i) eval dirs of the spec's
     comparison index re-read), and the projection.

Guards: SolveProfileGuard(permitted=()) before any repository import, verify(0); pickle load/loads blocked (0).
Stub-children (test-only) roots: SYNTHETIC values; file-based parts skipped; predictions from --predictions.

Launch (attached, both streams captured):
  python -u p515_s56_fixed_plan_eval.py --root data/SRP1/Results/P515S56/<root> --out <new dir>
      > <new dir>_stdout.log 2> <new dir>_stderr.log
Exit: 0 every check holds and M held; 5 every check holds but M failed (stop for the Planner); 3 a check failed;
2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 fixed-plan evaluation (never solve)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('fixed-plan evaluation: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('fixed-plan evaluation: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_fixed_plan as F  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

F.install()
SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_fixed_plan_eval_v1'
CHECKS = []
LEVEL_ROOTS = ('phase1x_ev_v1', 'phase2x_ev_v3', 'ladder_1p5x_v1', 'ladder_3x_v1', 'phase2x_ev_v2')
X0, UNIT, C1, C125, N9 = 'x0', 'n7_y2025_p0.25_e1', 'n5_y2030_p1_e4', 'n5_y2030_p1.25_e4', 'n9_y2030_p1_e4'


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(part, name, ok, detail=None):
    CHECKS.append({'part': part, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{part}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def settled_by_level(data_root, lattice, labels):
    """{level: {label: (F_set, source)}} -- settled, gate-passing records with TV True of the labels in the committed
    phase / fixed-plan roots (LEVEL_ROOTS, those present), indexed by exact eval key: each root's records are keyed by
    its own frozen harness configuration, and only records whose eval key recomputes under it are read. The 2x
    phase's cached pilot records (x0, the unit) come from phase2x_ev_v3's frozen cache index."""
    out = {}
    want = set(labels)
    for name in LEVEL_ROOTS:
        absr = os.path.join(data_root, D.RESULTS_PARENT_REL, name)
        if not os.path.isdir(absr):
            continue
        try:
            _sp, sha, spec = D.load_phase_spec(absr)
        except D.Refused:
            continue
        if not spec.get('harness') or spec['oracle']['kind'] != 'harness':
            continue
        flex, tv = F.declared_levels(spec['harness'])
        if tv is not True:
            continue
        orc = D.HarnessOracle(spec, lattice, lock_path=None)
        entries = []
        for n in D._complete_indices(absr)[1]:
            for r in D.load_json(D.launch_paths(absr, n)[1])['records']:
                entries.append((tuple(r['z']), r['depth'], r['eval_key'], os.path.join(absr, r['eval_dir']),
                                f'{name} launch {n}'))
        for src in spec.get('cache_sources') or []:
            for e in src['entries']:
                entries.append((tuple(e['z']), e['depth'], e['eval_key'], os.path.join(data_root, e['eval_dir']),
                                f"{src['root']} (cache index of {name})"))
        for z, d, k, ed, where in entries:
            lab = lattice.label(z)
            if d != P.DEPTH_SETTLED or lab not in want or k != orc.eval_key(z, d):
                continue
            s = D.map_record(D.read_eval_files(ed), P.DEPTH_SETTLED, spec.get('mapping') or D.MAPPING_PARAMETERS)
            if s.get('status') != D.SETTLED_STATUS or not D._fin(s.get('F')):
                continue
            out.setdefault(float(flex), {}).setdefault(lab, (float(s['F']), os.path.relpath(ed, data_root),
                                                              where, sha[:8]))
    return out


def break_even(points):
    """points: [(m, dF)] sorted by m. -> the zero of the linear interpolation between the first consecutive pair whose
    values bracket 0, with the held-out error at every level not used by that fit; None when no sign change."""
    pts = sorted(points)
    for (ma, da), (mb, db) in zip(pts, pts[1:]):
        if da == db or da * db > 0:
            continue
        m_star = ma - da * (mb - ma) / (db - da)
        line = (lambda m: da + (db - da) * (m - ma) / (mb - ma))
        held = [{'m': m, 'measured': d, 'fit': line(m), 'error': d - line(m)} for m, d in pts if m not in (ma, mb)]
        return {'m_star': m_star, 'fit_levels': [ma, mb], 'held_out': held}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    ap.add_argument('--predictions', help='test-only roots: a predictions file (a real spec embeds its own)')
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    root = args.root if os.path.isabs(args.root) else os.path.join(data_root, args.root)
    out = args.out if os.path.isabs(args.out) else os.path.join(data_root, args.out)
    if os.path.exists(out):
        log(f'REFUSE: --out exists (write-once): {out}')
        return 2
    started, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    try:
        spec_path, sha, spec = D.load_phase_spec(root)
    except D.Refused as error:
        log(f'REFUSE: {error.reasons}')
        return 2
    if not F.is_fixed(spec):
        log('REFUSE: not a fixed-plan spec (phase.fixed_plan absent)')
        return 2
    real = spec['oracle']['kind'] == 'harness'
    if real and args.predictions:
        log('REFUSE: a real fixed-plan root evaluates the predictions embedded in its spec')
        return 2
    if not real and not args.predictions:
        log('REFUSE: a test-only root needs --predictions')
        return 2
    pred = spec['predictions_recorded_before_run'] if real else D.load_json(args.predictions)
    pred_src = None if real else {'file': args.predictions, 'sha256': D.sha256_file(args.predictions)}
    rp, rm = os.path.join(root, D.PHASE_RESULTS_FILE), os.path.join(root, D.PHASE_RESULTS_MANIFEST)
    if not (os.path.isfile(rp) and os.path.isfile(rm)):
        log('REFUSE: the root has no results (not terminated): nothing to evaluate')
        return 2
    fp = spec['phase'][F.FIXED_FIELD]
    # A
    ck('A', 'the spec name carries its hash; a fixed-plan spec', os.path.basename(spec_path) ==
       f'phase_spec_{sha[:8]}.json' and F.is_fixed(spec))
    drift0 = D.code_drift(spec)
    ck('A', 'no code drift against the spec code_sha256 (start)', not drift0, drift0)
    # B
    try:
        F.verify_fixed_at_launch(spec, data_root)
        b_ok, b_err = True, None
    except D.Refused as error:
        b_ok, b_err = False, error.reasons
    ck('B', 'the launch checks hold (cache / comparison roots re-verified equal to the freeze)', b_ok, b_err)
    # C
    lattice, _inst = D.build_lattice(data_root)
    oracle = D.make_oracle(spec, lattice, None)
    cache = D.phase_cache(spec, oracle, data_root, lattice)
    env = D.LatticeEnv(lattice)
    state, records, chain, _states = D.phase_replay(root, spec, sha, lattice, env, oracle, cache)
    state, last = F.fixed_step(state, records, env)
    res = D.load_json(rp)
    ck('C', 'results manifest holds the results sha256', D.load_json(rm).get(D.PHASE_RESULTS_FILE) == D.sha256_file(rp))
    ck('C', 'the replayed chain plus one step: terminated, equal to the results state (byte-equal)',
       state['terminated'] and last['kind'] == 'terminated' and P.canonical_json(state) == P.canonical_json(res['state']))
    lr = D.load_json(D.launch_paths(root, 1)[1]) if chain else {}
    act = lr.get('action') or {}
    ck('C', 'exactly one launch: a settled block of exactly the declared plans, in the declared order',
       len(chain) == 1 and res['n_launches'] == 1 and act.get('depth') == P.DEPTH_SETTLED
       and act.get('zs') == [p['z'] for p in fp['plans']] and len(lr.get('records') or []) == len(fp['plans']),
       {'n_launches': len(chain), 'action': act})
    # D
    rep = F.fixed_terminal_report(spec, state, records)
    ck('D', 'the report recomputed equals the results report (byte-equal)',
       P.canonical_json(rep) == P.canonical_json(res['report']))
    pin = F.fixed_prediction_inputs(spec, rep, root, chain)
    ck('D', 'the prediction inputs recomputed equal the results prediction inputs (byte-equal)',
       P.canonical_json(pin) == P.canonical_json(res['prediction_inputs']))
    ind = {}
    if real:
        for r in lr['records']:
            lab = lattice.label(tuple(r['z']))
            files = D.read_eval_files(os.path.join(root, r['eval_dir']))
            s = D.map_record(files, P.DEPTH_SETTLED, spec['mapping'])
            _inv, Fs, _bad = D.f_series(files['record'], files['rows'])
            K = files['record'].get('cap')
            g = {x['cycle']: x.get('gross_operational_cost') for x in files['rows']}
            ind[lab] = {'summary_rereads_equal': P.canonical_json(s) == P.canonical_json(records.get(
                (tuple(r['z']), P.DEPTH_SETTLED))),
                'terminal_step_F_eur': abs(Fs[K] - Fs[K - 1]) if Fs.get(K) is not None and Fs.get(K - 1) is not None
                else None,
                'terminal_step_gross_eur': abs(g[K] - g[K - 1]) if D._fin(g.get(K)) and D._fin(g.get(K - 1)) else None}
        ck('D', 'independent re-read: map_record(files, settled) on each eval dir equals the settled summary',
           all(v['summary_rereads_equal'] for v in ind.values()), {k: v['summary_rereads_equal'] for k, v in ind.items()})
    # E
    R = spec['policy']['R']
    k_ev = spec['policy']['k_ev']
    pr = pred['predictions']
    rows = {r['label']: r for r in rep['rows']}
    verdicts, extra = {}, {}
    per = {}
    for lab, r in rows.items():
        ev = next(e for e in pin['M']['per_evaluation'] if e['z'] == r['z'])
        g = r['guards'] or {}
        items = {'exit_code_0': ev['exit_code'] == 0 and (not real or g.get('child_exit_0') is True),
                 'local_solve_failures_0': (not real) or ev['local_solve_failures'] == 0,
                 'reconciliation_exact': (not real) or r['reconciliation_holds'] is True,
                 'settled_at_K': r['status_settled'] == D.SETTLED_STATUS and (not real or (
                     r['K'] == k_ev and r['cycles_run'] == k_ev and ev['cycles_run'] == k_ev and ev['cap'] == k_ev))}
        per[lab] = {'items': items, 'held': all(items.values()), 'reconciliation_via': r['reconciliation_via']}
    verdicts['M'] = {'statement': pr['M']['statement'], 'held': all(v['held'] for v in per.values())
                     and len(per) == len(fp['plans']), 'per_plan': per,
                     'note': None if real else 'stub records: exit code and settled status only (SYNTHETIC)'}
    dF = {lab: r['dF_set'] for lab, r in rows.items()}
    Fs = {lab: r['F_set'] for lab, r in rows.items()}
    pair = {(p['x'], p['ref']): p for p in rep['pairs']}

    def pdiff(a, b):
        return (Fs[a] - Fs[b]) if Fs.get(a) is not None and Fs.get(b) is not None else None

    def pcls(a, b):
        p = pair.get((a, b)) or pair.get((b, a))
        return None if p is None else {'x': p['x'], 'ref': p['ref'], 'class': p['class_settled_x_vs_ref'],
                                       'V_pair': p['V_pair'], 'dF_set': p['dF_set']}
    if 'L3-a' in pr:
        thr = pr['L3-a']['threshold']['dF_set_below_eur']
        verdicts['L3-a'] = {'statement': pr['L3-a']['statement'], 'value': dF.get(C1), 'threshold': thr,
                            'held': dF.get(C1) is not None and dF[C1] < thr}
    if 'L3-b' in pr:
        thr = pr['L3-b']['threshold']['dF_set_below_eur']
        verdicts['L3-b'] = {'statement': pr['L3-b']['statement'], 'value': dF.get(UNIT), 'threshold': thr,
                            'held': dF.get(UNIT) is not None and dF[UNIT] < thr}
    if 'L3-T' in pr:
        a, b, c = pdiff(N9, C1), pdiff(C1, X0), pdiff(C125, C1)
        fires = (a is not None and a <= -R) or (b is not None and b > -R)
        verdicts['L3-T'] = {'statement': pr['L3-T']['statement'], 'n9_minus_n5_p1_e4': a, 'n5_p1_e4_minus_x0': b,
                            'n5_p1.25_e4_minus_n5_p1_e4': c, 'fires': bool(fires),
                            'complete': a is not None and b is not None,
                            'same_family_budget_limited': c is not None and c <= -R,
                            'classes_beside': {'n9_vs_n5_p1_e4': pcls(N9, C1), 'n5_p1_e4_vs_x0': pcls(C1, X0),
                                               'n5_p1.25_vs_n5_p1_e4': pcls(C125, C1)},
                            'held': None, 'note': 'a trigger, not a prediction: fires -> a full 3x phase is proposed '
                                                  'to the author'}
    if 'L15-a' in pr or 'L15-b' in pr:
        lv = settled_by_level(data_root, lattice, list(rows)) if real else {}
        per_level = {}
        for m, recs in sorted(lv.items()):
            if X0 in recs:
                per_level[m] = {lab: recs[lab][0] - recs[X0][0] for lab in recs}
        extra['settled_by_level'] = {str(m): {lab: {'F_set': v[0], 'eval_dir': v[1], 'where': v[2], 'spec8': v[3]}
                                              for lab, v in recs.items()} for m, recs in sorted(lv.items())}
        extra['dF_set_vs_x0_by_level'] = {str(m): v for m, v in per_level.items()}
        if 'L15-a' in pr:
            th = pr['L15-a']['threshold']
            v = dF.get(UNIT)
            err = (v - th['interpolation_eur']) if v is not None else None
            verdicts['L15-a'] = {'statement': pr['L15-a']['statement'], 'value': v,
                                 'interpolation': th['interpolation_eur'], 'held_out_error': err,
                                 'held': err is not None and abs(err) <= th['R_eur']}
        if 'L15-b' in pr:
            be = {}
            for lab in rows:
                pts = [(m, d[lab]) for m, d in per_level.items() if lab in d]
                be[lab] = {'points': pts, 'break_even': break_even(pts) if lab != X0 else None}
            verdicts['L15-b'] = {'statement': pr['L15-b']['statement'], 'n5_y2030_p1_e4_dF_set': dF.get(C1),
                                 'sign': (None if dF.get(C1) is None else ('negative' if dF[C1] < 0 else
                                                                            'positive' if dF[C1] > 0 else 'zero')),
                                 'break_even_per_plan': be, 'held': None, 'note': 'reported; no direction predicted'}
    if any(k in pr for k in ('P1', 'P2', 'R-pairs', 'R-conv', 'R-soh')):
        tcmp = fp.get('tv_comparison') or {}
        irec = {r['label']: r for r in tcmp.get('records') or []}
        tcomp = pin.get('terminal_components') or {}
        W = spec['mapping']['W']
        icomp = {}
        if real:
            for lab, r in irec.items():
                icomp[lab] = F.terminal_components(os.path.join(data_root, r['eval_dir']), W)
        extra['i_terminal_components'] = icomp
        p1, p2 = {}, {}
        for lab, r in rows.items():
            a, b = tcomp.get(lab) or {}, icomp.get(lab) or {}
            xs, xi = r.get('V'), (irec.get(lab) or {}).get('V')
            if not (real and xs and xi and all(D._fin(v) for v in (a.get('gross_operational_cost'),
                                                                     b.get('gross_operational_cost'),
                                                                     a.get('terminal_salvage_value'),
                                                                     b.get('terminal_salvage_value'),
                                                                     a.get('S_noTV'), b.get('S_noTV')))):
                p1[lab] = p2[lab] = {'held': None, 'reason': 'inputs unavailable (stub or missing)'}
                continue
            vp_g = a['S_noTV'] + b['S_noTV'] + abs(xs['PR'] - xi['PR']) + xs['G'] + xi['G']
            vp_std = P.v_pair(xs, xi)
            ga, gb = a['gross_operational_cost'], b['gross_operational_cost']
            ta, tb = a['terminal_salvage_value'], b['terminal_salvage_value']
            p1[lab] = {'gross_noTV': ga, 'gross_i': gb, 'V_pair_gross_S': vp_g, 'V_pair_standard': vp_std,
                       'lhs_minus_rhs': ga - (gb + vp_g), 'held': ga <= gb + vp_g,
                       'held_with_standard_V_pair': ga <= gb + vp_std}
            p2[lab] = {'gross_minus_TV_noTV': ga - ta, 'gross_minus_TV_i': gb - tb, 'V_pair_standard': vp_std,
                       'V_pair_gross_S': vp_g, 'lhs_minus_rhs': (ga - ta) - (gb - tb - vp_std),
                       'held': (ga - ta) >= (gb - tb - vp_std), 'held_with_gross_S_V_pair': (ga - ta) >= (gb - tb - vp_g)}
        if 'P1' in pr:
            verdicts['P1'] = {'statement': pr['P1']['statement'], 'per_plan': p1,
                              'held': all(v['held'] is True for v in p1.values()) if real else None}
        if 'P2' in pr:
            verdicts['P2'] = {'statement': pr['P2']['statement'], 'per_plan': p2,
                              'held': all(v['held'] is True for v in p2.values()) if real else None}
        ref = fp['reference']['label']
        Fn = {lab: (tcomp.get(lab) or {}).get('F_noTV') for lab in rows}
        Ff = {lab: (icomp.get(lab) or {}).get('F_noTV') for lab in rows}
        Fi = {lab: (irec.get(lab) or {}).get('F_set') for lab in rows}
        labs = [p['label'] for p in fp['plans']]
        pairs = []
        for i, x in enumerate(labs):
            for y in labs[i + 1:]:
                d = (lambda M: (M[x] - M[y]) if M.get(x) is not None and M.get(y) is not None else None)
                pairs.append({'x': x, 'y': y, 'dF_noTV_reopt': d(Fn), 'dF_noTV_fixed': d(Ff), 'dF_i': d(Fi),
                              'change_reopt_minus_fixed': (d(Fn) - d(Ff)) if d(Fn) is not None and d(Ff) is not None
                              else None})
        vs_ref = []
        for x in labs:
            if x == ref:
                continue
            dn = (Fn[x] - Fn[ref]) if Fn.get(x) is not None and Fn.get(ref) is not None else None
            df = (Ff[x] - Ff[ref]) if Ff.get(x) is not None and Ff.get(ref) is not None else None
            vs_ref.append({'x': x, 'dF_noTV_reopt': dn, 'dF_noTV_fixed': df,
                           'change': (dn - df) if dn is not None and df is not None else None})
        fires = any(v['change'] is not None and abs(v['change']) > R for v in vs_ref)
        if 'R-pairs' in pr:
            verdicts['R-pairs'] = {'statement': pr['R-pairs']['statement'], 'pairs': pairs, 'vs_reference': vs_ref,
                                   'section_3a4c_triggered': bool(fires),
                                   'complete': all(v['change'] is not None for v in vs_ref), 'held': None}
        if 'R-conv' in pr:
            const = ((pred.get('derived_from_existing_data') or {}).get('plan_constants_iii_v_vs_n5_y2030_p1_e4')
                     or {})
            conv = {}
            for v in vs_ref:
                c = const.get(v['x']) or {}
                conv[v['x']] = {k: (v['dF_noTV_reopt'] + c[k]) if v['dF_noTV_reopt'] is not None and k in c else None
                                for k in ('iii_remaining_life', 'v_remaining_life_plus_converter')}
            verdicts['R-conv'] = {'statement': pr['R-conv']['statement'], 'dF_reopt_vs_reference': conv,
                                  'held': None}
        if 'R-soh' in pr:
            verdicts['R-soh'] = {'statement': pr['R-soh']['statement'], 'held': None,
                                 'per_plan': {lab: {'no_tv': {k: (tcomp.get(lab) or {}).get(k)
                                                              for k in ('per_cohort_soh', 'soh_floor', 'leak_detector')},
                                                    'i': {k: (icomp.get(lab) or {}).get(k)
                                                          for k in ('per_cohort_soh', 'soh_floor', 'leak_detector')}}
                                              for lab in rows}}
    pj = pr.get('projection') or {}
    walls = pin['projection']['launch_walls_h']
    lo, hi = (pj.get('threshold') or {}).get('wall_h', [None, None])
    rss = pin['projection']['peak_child_rss_gib']
    if pj:
        verdicts['projection'] = {'statement': pj.get('statement'), 'launch_walls_h': walls,
                                  'wall_within': bool(walls) and lo is not None and all(lo <= w <= hi for w in walls),
                                  'peak_child_rss_gib': rss,
                                  'rss_within': rss is not None and rss <= (pj.get('threshold') or {}).get(
                                      'peak_child_rss_gib_max', -1)}
        verdicts['projection']['held'] = verdicts['projection']['wall_within'] and verdicts['projection']['rss_within']
    ck('E', 'every prediction id of the predictions file evaluated', set(verdicts) == set(pr), sorted(set(pr) ^
                                                                                                    set(verdicts)))
    table = [{k: r[k] for k in ('label', 'status_settled', 'F_set', 'I', 'dF_set', 'V_pair', 'gates_pass',
                                'class_settled', 'class_dF_band', 'leak_priced_loss_eur')} for r in rep['rows']]
    drift1 = D.code_drift(spec)
    ck('A', 'no code drift at the end of the evaluation', not drift1, drift1)
    gf = GUARD.verify(0)
    ck('guards', 'SolveProfileGuard(permitted=()) verify(0) == []', not gf, gf)
    ck('guards', 'pickle load/loads 0', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=data_root, capture_output=True, text=True).stdout.strip()
    payload = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': D.sha256_file(os.path.abspath(__file__)),
               'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
               'wall_s': time.time() - t0, 'interpreter': sys.executable, 'python': platform.python_version(),
               'git_head': head, 'root': os.path.relpath(root, data_root), 'phase_spec': os.path.basename(spec_path),
               'phase_spec_sha256': sha, 'results_sha256': D.sha256_file(rp), 'oracle': spec['oracle']['kind'],
               'price_level': fp['price_level'], 'tv_in_objective': fp['tv_in_objective'],
               'values_note': None if real else 'SYNTHETIC values (stub children; test-only root)',
               'objective_convention': rep['conventions'], 'reference': rep['reference'], 'table': table,
               'pairs': rep['pairs'], 'summary': rep['summary'], 'independent_reread': ind,
               'predictions_source': pred_src, 'verdicts': verdicts, 'extra': extra,
               'code_sha256_now': D.code_hashes(),
               'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) before any repository '
                              'import, verify(0)); pickle blocked (0); nothing written outside --out',
               'guards': {'counts': dict(GUARD.counts), 'verify_0': gf, 'pickle': dict(PICKLE_COUNTS)},
               'checks': CHECKS, 'failed_checks': [f"[{c['part']}] {c['check']}" for c in CHECKS if not c['ok']],
               'all_checks_ok': all(c['ok'] for c in CHECKS)}
    os.makedirs(out)
    rsha = D.write_once_json(os.path.join(out, 'fixed_plan_eval.json'), payload)
    for t in table:
        log(f"{t['label']}: {t['status_settled']} F_set {t['F_set']} dF_set {t['dF_set']} V_pair {t['V_pair']} "
            f"class {t['class_settled']} / {t['class_dF_band']}; leak {t['leak_priced_loss_eur']}")
    for k, v in verdicts.items():
        log(f"{k}: held {v.get('held')} -- {v.get('statement')}")
    log(f"checks {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} ok; record sha256 {rsha}")
    if not payload['all_checks_ok']:
        return 3
    return 0 if verdicts['M']['held'] else 5


if __name__ == '__main__':
    sys.exit(main())
