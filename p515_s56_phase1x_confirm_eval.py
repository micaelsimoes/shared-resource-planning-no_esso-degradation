"""P5.15 S56 1x SETTLED CONFIRMATION -- ZERO-SOLVE EVALUATION of a confirmation root (TASKS.md "Order (author,
2026-11-26, on report (ii))" step 6a; P5_15_S56_REPORT_ii.md Decision 1 (a)). Read-only on every root; writes only --out
(a NEW directory). It is also the read-only check of the one launch after the run.

What it does, with the driver's own code (`p515_s56_search_driver`, confirmation section):
  A  the spec: a confirmation spec whose name carries its hash; NO CODE DRIFT against its code_sha256 (at the start and
     again at the end).
  B  the cache root (phase1x_ev_v1): re-verified and re-indexed equal to the frozen index (`verify_confirm_cache_at_launch`).
  C  the chain: `phase_cache` + `phase_replay` re-derive the confirmation root (every launch record, manifest, hash chain,
     eval key and record hash); the replayed state is terminated and equals the results' state; exactly ONE launch, a
     settled block of exactly the declared plans in the declared order; the reference x0 is not among the launched plans
     and its settled and exit records are served from the cache root ('cache_record').
  D  the output per plan, recomputed from the records (`confirm_terminal_report`) and equal to the results' report:
     F_set, dF_set vs x0 settled, V_pair / A_sum / gates and the plan v4.1 section 3 class (`P.classify_settled`), the
     dF-only band (improver dF_set <= -R, worse >= +R, else indistinguishable within R), the exit view of the settled run
     against the 1x exit record (bitwise, as Q7), offset = F_set - F_exit, pair offset = dF_set - dF_exit (vs x0's
     offset), the leak. Harness oracle only, an INDEPENDENT re-read: `map_record(files, 'exit')` on each settled eval
     dir equals the settled summary's exit view and the 1x exit run, bitwise; the settled run's F(k) against the exit
     run's F(k) on every exit-run cycle (prefix identity, information); the terminal step |F(K) - F(K-1)|; exit_code.txt,
     local_solve_failures, cycles_run and cap from the files.
  E  the recorded predictions P-a..P-d and the projection, each by its frozen `evaluated_as` (verdicts here, not in the
     driver). P-c is MUST HOLD: its failure gives exit 5 (stop for the Planner).

Guards: SolveProfileGuard(permitted=()) installed before any repository import, verify(0); pickle load/loads blocked
(0). Stub-children (test-only) roots: the values are SYNTHETIC; D's independent re-read is skipped (stub records carry no
trajectory); predictions come from --predictions (a test file) because a test spec embeds none.

Launch (attached, both streams captured):
  python -u p515_s56_phase1x_confirm_eval.py --root data/SRP1/Results/P515S56/phase1x_ev_confirm_v1 --out <new dir>
      > <new dir>_stdout.log 2> <new dir>_stderr.log
Exit: 0 every check holds and P-c held; 5 every check holds but P-c failed (stop for the Planner); 3 a check failed;
2 refused (not a terminated confirmation root, --out exists, ...).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 1x confirmation evaluation (never solve)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('confirmation evaluation: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('confirmation evaluation: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_phase1x_confirm_eval_v1'
CHECKS = []
UNIT_LABEL = 'n7_y2025_p0.25_e1'   # the reference unit: its 1x table row's e is P-d's threshold


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(part, name, ok, detail=None):
    CHECKS.append({'part': part, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{part}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def bits(v):
    return P._bitwise(v)


def independent(spec, root, rec, x_exit, x_set, data_root):
    """Harness oracle only: the settled eval dir and the 1x exit eval dir re-read from their files (section D)."""
    ed = os.path.join(root, rec['eval_dir'])
    files = D.read_eval_files(ed)
    ev = D.map_record(files, P.DEPTH_EXIT, spec['mapping'])
    fields = P.EXIT_VIEW_FIELDS
    sv = (x_set or {}).get('exit_view') or {}
    eq_view = all(bits(ev.get(f)) == bits(sv.get(f)) for f in fields)
    eq_exit = all(bits(ev.get(f)) == bits((x_exit or {}).get(f)) for f in fields)
    _inv, F, _bad = D.f_series(files['record'], files['rows'])
    K = files['record'].get('cap')
    term = abs(F[K] - F[K - 1]) if isinstance(K, int) and F.get(K) is not None and F.get(K - 1) is not None else None
    # the 1x exit run's own files (the cache root's exit eval dir named in the spec)
    plan = next(p for p in spec['phase']['confirmation_only']['plans'] if list(p['z']) == list(rec['z']))
    xf = D.read_eval_files(os.path.join(data_root, plan['exit_cache_eval_dir']))
    _i2, Fx, _b2 = D.f_series(xf['record'], xf['rows'])
    common = sorted(k for k in Fx if Fx[k] is not None)
    same = [k for k in common if F.get(k) is not None and bits(F[k]) == bits(Fx[k])]
    return {'eval_dir': rec['eval_dir'], 'exit_code_file': files.get('exit_code'),
            'local_solve_failures': files['record'].get('local_solve_failures'),
            'cycles_run': files['record'].get('cycles_run'), 'cap': K, 'status_record': files['record'].get('status'),
            'exit_view_reread': {f: ev.get(f) for f in fields},
            'exit_view_reread_equals_settled_summary_exit_view': eq_view,
            'exit_view_reread_equals_1x_exit_run': eq_exit,
            'terminal_step_eur': term,
            'prefix_identity_information': {'exit_run_cycles': len(common), 'bitwise_equal_cycles': len(same),
                                            'first_differing_cycle': next((k for k in common if k not in same), None)}}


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
    if not D._is_confirm(spec):
        log('REFUSE: not a confirmation spec (phase.confirmation_only absent)')
        return 2
    real = spec['oracle']['kind'] == 'harness'
    pred_src = None
    if real:
        if args.predictions:
            log('REFUSE: a real confirmation evaluates the predictions embedded in its spec')
            return 2
        pred = spec['predictions_recorded_before_run']
    else:
        if not args.predictions:
            log('REFUSE: a test-only root needs --predictions')
            return 2
        pred = D.load_json(args.predictions)
        pred_src = {'file': args.predictions, 'sha256': D.sha256_file(args.predictions)}
    # A
    ck('A', 'the spec name carries its hash; a confirmation spec', os.path.basename(spec_path) ==
       f'phase_spec_{sha[:8]}.json' and D._is_confirm(spec))
    drift0 = D.code_drift(spec)
    ck('A', 'no code drift against the spec code_sha256 (start)', not drift0, drift0)
    # B
    lattice, _inst = D.build_lattice(data_root)
    oracle = D.make_oracle(spec, lattice, None)
    try:
        D.verify_confirm_cache_at_launch(spec, oracle, lattice, data_root)
        b_ok, b_err = True, None
    except D.Refused as error:
        b_ok, b_err = False, error.reasons
    ck('B', 'the cache root re-verified and re-indexed equal to the frozen index', b_ok, b_err)
    # C
    cache = D.phase_cache(spec, oracle, data_root, lattice)
    env = D.LatticeEnv(lattice)
    state, records, chain, _states = D.phase_replay(root, spec, sha, lattice, env, oracle, cache)
    state, _last = D._phase_stepper(spec)(state, records, env)   # the step after the last launch (as phase_run's)
    rp, rm = os.path.join(root, D.PHASE_RESULTS_FILE), os.path.join(root, D.PHASE_RESULTS_MANIFEST)
    if not (os.path.isfile(rp) and os.path.isfile(rm)):
        log('REFUSE: the confirmation has no results (not terminated): nothing to evaluate')
        return 2
    res = D.load_json(rp)
    ck('C', 'results manifest holds the results sha256', D.load_json(rm).get(D.PHASE_RESULTS_FILE) == D.sha256_file(rp))
    ck('C', 'the replayed chain plus one step: terminated, and equal to the results state (byte-equal)',
       state['terminated'] and _last['kind'] == 'terminated' and
       P.canonical_json(state) == P.canonical_json(res['state']))
    co = spec['phase']['confirmation_only']
    lr = D.load_json(D.launch_paths(root, 1)[1]) if chain else {}
    act = lr.get('action') or {}
    ck('C', 'exactly one launch: a settled block of exactly the declared plans, in the declared order',
       len(chain) == 1 and res['n_launches'] == 1 and act.get('depth') == P.DEPTH_SETTLED
       and act.get('zs') == [p['z'] for p in co['plans']] and len(lr.get('records') or []) == len(co['plans']),
       {'n_launches': len(chain), 'action': act})
    rz = list(co['reference']['z'])
    ck('C', 'the reference x0 was not launched; its settled and exit records are served from the cache root',
       rz not in (act.get('zs') or []) and all((records.get((tuple(rz), d)) or {}).get('served_as') == 'cache_record'
                                                for d in P.DEPTHS),
       {d: (records.get((tuple(rz), d)) or {}).get('served_as') for d in P.DEPTHS})
    # D
    rep = D.confirm_terminal_report(spec, state, records)
    ck('D', 'the report recomputed from the records equals the results report (byte-equal)',
       P.canonical_json(rep) == P.canonical_json(res['report']))
    pin = D.confirm_prediction_inputs(spec, rep, root, chain)
    ck('D', 'the prediction inputs recomputed equal the results prediction inputs (byte-equal)',
       P.canonical_json(pin) == P.canonical_json(res['prediction_inputs']))
    ind = {}
    if real:
        for r in lr['records']:
            row = next(x for x in rep['rows'] if x['z'] == r['z'])
            ind[row['label']] = independent(spec, root, r, records.get((tuple(r['z']), P.DEPTH_EXIT)),
                                            records.get((tuple(r['z']), P.DEPTH_SETTLED)), data_root)
        ck('D', 'independent re-read: map_record(files, exit) on each settled eval dir equals its settled summary\'s '
                'exit view, bitwise', all(v['exit_view_reread_equals_settled_summary_exit_view'] for v in ind.values()),
           {k: v['exit_view_reread'] for k, v in ind.items()})
    # E
    R = spec['policy']['R']
    pr = pred['predictions']
    rows = rep['rows']
    verdicts = {}
    dfs = [r['dF_set'] for r in rows]
    verdicts['P-a'] = {'statement': pr['P-a']['statement'],
                       'held': all(v is not None for v in dfs) and not any(v <= -R for v in dfs if v is not None),
                       'n_dF_set_le_minus_R': sum(1 for v in dfs if v is not None and v <= -R),
                       'without_dF_set': [r['label'] for r in rows if r['dF_set'] is None],
                       'dF_set': {r['label']: r['dF_set'] for r in rows},
                       'class_settled': {r['label']: r['class_settled'] for r in rows}}
    nmin = pr['P-b']['threshold']['n_positive_min']
    npos = sum(1 for r in rows if r['pair_offset'] is not None and r['pair_offset'] > 0)
    verdicts['P-b'] = {'statement': pr['P-b']['statement'], 'held': npos >= nmin, 'n_positive': npos,
                       'threshold': nmin, 'pair_offset': {r['label']: r['pair_offset'] for r in rows}}
    k_ev = spec['policy']['k_ev']
    per = {}
    for r in rows:
        ev = next(e for e in pin['P-c']['per_evaluation'] if e['z'] == r['z'])
        g = r['guards'] or {}
        i = ind.get(r['label']) or {}
        items = {'exit_code_0': ev['exit_code'] == 0 and (not real or (g.get('child_exit_0') is True
                                                                        and i.get('exit_code_file') == 0)),
                 'local_solve_failures_0': (not real) or (ev['local_solve_failures'] == 0
                                                          and i.get('local_solve_failures') == 0),
                 'reconciliation_exact': (not real) or r['reconciliation_holds'] is True,
                 'settled_at_K': r['status_settled'] == D.SETTLED_STATUS and (not real or (
                     r['K'] == k_ev and r['cycles_run'] == k_ev and ev['cycles_run'] == k_ev and ev['cap'] == k_ev))}
        per[r['label']] = {'items': items, 'held': all(items.values()), 'reconciliation_via': r['reconciliation_via']}
    verdicts['P-c'] = {'statement': pr['P-c']['statement'], 'held': all(v['held'] for v in per.values()) and
                       len(per) == len(co['plans']), 'per_plan': per,
                       'note': None if real else 'stub records: exit code and settled status only (SYNTHETIC)'}
    thr = pr['P-d']['threshold']['max_abs_pair_offset_eur']
    mx = rep['summary']['max_abs_pair_offset']
    verdicts['P-d'] = {'statement': pr['P-d']['statement'], 'held': mx is not None and mx <= thr,
                       'max_abs_pair_offset': mx, 'argmax_label': rep['summary']['max_abs_pair_offset_label'],
                       'threshold': thr}
    cres = D.load_json(os.path.join(data_root, spec['cache_sources'][0]['root'], D.PHASE_RESULTS_FILE))
    urow = next((x for x in ((cres.get('report') or {}).get('marginal_value_table') or {}).get('rows') or []
                 if x['label'] == UNIT_LABEL), None)
    if real:
        ck('E', 'P-d threshold = the unit row\'s e in the 1x marginal-value table, bitwise',
           urow is not None and bits(urow['e']) == bits(thr), {'unit_e': (urow or {}).get('e'), 'threshold': thr})
    pj = pred.get('projection') or {}
    walls = pin['projection']['launch_walls_h']
    lo, hi = (pj.get('threshold') or {}).get('wall_h', [None, None])
    rss = pin['projection']['peak_child_rss_gib']
    verdicts['projection'] = {'statement': pj.get('statement'), 'launch_walls_h': walls,
                              'wall_within': bool(walls) and lo is not None and all(lo <= w <= hi for w in walls),
                              'peak_child_rss_gib': rss,
                              'rss_within': rss is not None and rss <= (pj.get('threshold') or {}).get(
                                  'peak_child_rss_gib_max', -1),
                              'interrupted_h': pin['projection']['interrupted_h']}
    verdicts['projection']['held'] = verdicts['projection']['wall_within'] and verdicts['projection']['rss_within']
    ck('E', 'every prediction evaluated (P-a..P-d and the projection)', set(verdicts) == {'P-a', 'P-b', 'P-c', 'P-d',
                                                                                          'projection'})
    ref = rep['reference']
    table = [{k: r[k] for k in ('label', 'status_settled', 'F_set', 'dF_set', 'V_pair', 'gates_pass', 'class_settled',
                                'class_dF_band', 'class_exit_1x', 'F_exit', 'dF_exit', 'offset', 'pair_offset',
                                'leak_priced_loss_eur')}
             for r in rows]
    for t, r in zip(table, rows):
        t['exit_view_equal'] = (r['exit_view_check'] or {}).get('equal')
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
               'values_note': None if real else 'SYNTHETIC values (stub children; test-only root)',
               'objective_convention': rep['conventions'], 'reference': ref, 'table': table, 'rows': rows,
               'summary': rep['summary'], 'independent_reread': ind, 'predictions_source': pred_src,
               'verdicts': verdicts, 'cache_root': spec['cache_sources'][0]['cache_phase'],
               'unit_row_1x': urow, 'code_sha256_now': D.code_hashes(),
               'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) before any repository '
                              'import, verify(0)); pickle blocked (0); nothing written outside --out',
               'guards': {'counts': dict(GUARD.counts), 'verify_0': gf, 'pickle': dict(PICKLE_COUNTS)},
               'checks': CHECKS, 'failed_checks': [f"[{c['part']}] {c['check']}" for c in CHECKS if not c['ok']],
               'all_checks_ok': all(c['ok'] for c in CHECKS)}
    os.makedirs(out)
    rsha = D.write_once_json(os.path.join(out, 'confirm_eval.json'), payload)
    log(f"reference x0: F_set {ref['F_set']} F_exit {ref['F_exit']} offset {ref['offset']}")
    for t in table:
        log(f"{t['label']}: {t['status_settled']} F_set {t['F_set']} dF_set {t['dF_set']} V_pair {t['V_pair']} "
            f"class {t['class_settled']} / {t['class_dF_band']} (exit 1x {t['class_exit_1x']}); offset {t['offset']} "
            f"pair {t['pair_offset']}; exit view equal {t['exit_view_equal']}; leak {t['leak_priced_loss_eur']}")
    for k, v in verdicts.items():
        log(f"{k}: {'HELD' if v['held'] else 'NOT HELD'} -- {v.get('statement')}")
    log(f"checks {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} ok; record sha256 {rsha}")
    if not payload['all_checks_ok']:
        return 3
    return 0 if verdicts['P-c']['held'] else 5


if __name__ == '__main__':
    sys.exit(main())
