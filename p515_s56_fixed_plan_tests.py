"""P5.15 S56 FIXED-PLAN SETTLED LAUNCHES -- ZERO-SOLVE TESTS of `p515_s56_fixed_plan` and `s56_overnight_queue.sh`
(TASKS.md step 6f; engineering build: a script with pass/fail checks). Every objective value in F1 and F5-F10 is
SYNTHETIC (crafted summaries or stub children); F2-F4 build REAL specs / configurations in process and write no root
(F2 freezes harness probes in a scratch dir outside the repository, removed).

Guards: the phase tests' module (`p515_s56_phase_tests`, imported FIRST) installs SolveProfileGuard(permitted=()) before
any other repository import and blocks pickle load/loads; every driver / module subprocess arms its own guard.

TESTS
  F1 pure units: the routing (install idempotent; the five functions delegate for non-fixed specs -- a phase spec gets
     P.phase_step, a confirmation spec confirm_step; code_hashes = the driver's + this module); `fixed_flex_level`;
     `fixed_step` (one settled block in order; a cached reference refused when absent; a plan settled record present
     refused; complete -> exit 0, not settled -> exit 5; an undelivered block refused); `fixed_terminal_report` on
     crafted summaries (dF_set vs a reference in the block; the reference row; P.classify_settled classes at -R / +R /
     inside; every pair with P.v_pair; no exit record -> no exit-view check).
  F2 harness acceptance (zero solves): multipliers 1.5 and 3.0 with TV True, and 2.0 with TV False, on S56 EV entries:
     the parent validators accept; freeze_campaign_spec freezes x0 and a plan at both depths (scratch dir); keys
     recompute; the entries carry the multiplier. The eval keys of the whole domain at 1.5x, 3x and 2x no-TV are
     74,084 distinct each and share none with each other, with the 1x keys or with the 2x (i) keys.
  F3 the three REAL specs built in process (no root): ladder 3x, ladder 1.5x (x0 a plan, reference x0, no cache), the
     2x no-TV (reference n5_y2030_p1_e4, no cache source, comparison roots phase2x_ev_v2/v3: one (i) settled record per
     plan, the isolation proof on every plan and depth); I(x) <= B on every plan, and every 2025 1 MVA / 4 MWh plan above
     B; the freeze collision scan 0 collisions; the disk scan 0 hits; the capture checklist; refusals (a no-TV spec with
     a cache root; comparison roots on a TV-True spec; 4 plans; level 2.5; a reference neither a plan nor cached; a
     plan over B; a no-TV plan without an (i) settled record -- the Planner's stop).
  F4 identity: the driver file equals its blob at 6a249e3d and at 3639bb96 (unedited); with the routing installed the
     driver rebuilds feb487b7 (1x), 600bbceb (2x v3), 18a224d1 (2x v2) and c01db7c8 (the 6a confirmation) equal to the
     committed specs in every field except the volatile ones and collision_scan (c01db7c8: also its disk-scan count);
     fixed_harness_config(1.0 / 2.0, TV True) equals those specs' harness; the fixed-plan spec with 6a's declaration
     gives c01db7c8's harness, plan settled keys and reference keys; the 6a resume check (unchanged script, the driver
     alone) still passes on the frozen 6a root -- the queued 6a launch is not affected by this build.
  F5 stub end to end (3x level, x0 a plan): CLI freeze; the dry first action; the author's single-launch command (exact
     text, scratch lock): exit 0, one launch, state == in process; re-issued -> "not re-run"; a bare --phase-run exits 0;
     the evaluation script exits 0 and refuses an existing --out.
  F6 stub no-TV: a stub TV-True fixed root run as the comparison root; the no-TV stub spec freezes with it (records
     located, isolation holds), runs to exit 0, evaluates (exit 0); refusals: a no-TV spec with a cache root, a
     comparison root missing a plan's settled record.
  F7 kill and resume of the one launch at every transition: state and results byte-equal to F5's.
  F8 review and ceiling: a plan not settled -> exit 5 (and the evaluation exits 5, M not held); a test ceiling below
     the settled projection -> exit 6, nothing launched.
  F9 commands: the single-launch command, the evaluation command and the queue (name and contents) carry no harness
     hazard string; the module refuses driver modes other than --phase-run.
  F10 the queue end to end on stub roots (S56Q_* environment; stub calibration launcher): the read-only --check form
     (before: every step "would run", nothing written; after: every step done); all six steps -> exit 0,
     one UTC line per step; re-run -> every step skipped, no new log; stop on failure (a not-settled plan at step 2 ->
     exit 5, steps 3-6 not run); resume after a kill during step 1 (the driver's next invocation, then the rest); a
     calibration A failure stops before B; refusals before step 1 (disk need above free, a dirty checkout, a second
     queue running) run nothing; the calibration pre-check (the launcher's --check) failing stops the queue (exit 65)
     before the launcher runs; the test outputs carry none of the calibration v4 collision identifiers.

Launch (attached, both streams captured):
  python -u p515_s56_fixed_plan_tests.py --out <new dir> > <dir>_stdout.log 2> <dir>_stderr.log
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

import p515_s56_phase_tests as PT  # noqa: E402  (FIRST: installs the guard and blocks pickle)

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_fixed_plan as F  # noqa: E402
import p515_s56_phase1x_confirm_tests as CT  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
CHECKS = []
REVS_6A = ('6a249e3d', '3639bb96')
QUEUE = 's56_overnight_queue.sh'
EVAL_SCRIPT = 'p515_s56_fixed_plan_eval.py'
R56 = D.RESULTS_PARENT_REL
LADDER = ['x0', 'n7_y2025_p0.25_e1', 'n5_y2030_p1_e4', 'n5_y2030_p1.25_e4', 'n9_y2030_p1_e4']
NOTV = ['n5_y2030_p1_e4', 'n5_y2030_p1.25_e4', 'n5_y2030_p1_e3.5', 'n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5',
        'n5_y2030_p0.75_e3']
CMP_ROOTS = [os.path.join(R56, 'phase2x_ev_v2'), os.path.join(R56, 'phase2x_ev_v3')]
LABELS_6A = list(CT.REAL_LABELS)


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(test, name, ok, detail=None):
    CHECKS.append({'test': test, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{test}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def refused(fn, **kw):
    try:
        fn(**kw)
        return None
    except D.Refused as error:
        return error.reasons


def fdrv(argv, data_root, log_prefix, env_extra=None):
    env = dict(os.environ)
    env.pop(D.KILL_ENV, None)
    env.update(env_extra or {})
    with open(log_prefix + '_stdout.log', 'w') as so, open(log_prefix + '_stderr.log', 'w') as se:
        p = subprocess.run([sys.executable, '-u', os.path.join(CODE_ROOT, F.MODULE_NAME), *argv, '--data-root',
                            data_root], stdout=so, stderr=se, env=env, cwd=CODE_ROOT, start_new_session=True)
    return p.returncode


def run_fixed(root, data_root, lock, logs, kill=None, env_extra=None):
    """Re-issue --phase-run (the module) until the code is not 4; `kill` = (transition, launch[, delay])."""
    codes, killed = [], False
    for i in range(10):
        extra = dict(env_extra or {})
        if kill and not killed:
            extra[D.KILL_ENV] = f'{kill[0]}:{kill[1]}:{kill[2] if len(kill) > 2 else 0.3}'
        argv = ['--phase-run', '--root', root, '--lock-path', lock]
        if killed:
            argv.append('--take-over-stale-lock')
        rc = fdrv(argv, data_root, os.path.join(logs, f'run_{i:03d}'), extra)
        codes.append(rc)
        if rc == -9:
            killed = True
            continue
        if rc != D.EXIT_SUSPENDED:
            return rc, codes
    return None, codes


def stub_hz(flex, tv):
    import p515_s44_campaign_harness as H
    hz = PT.stub_harness_config()
    for d in P.DEPTHS:
        hz['by_depth'][d]['entry_options']['flex_price_multiplier'] = float(flex)
        hz['by_depth'][d]['entry_options'][H.S56_TV_IN_OBJECTIVE_KEY] = bool(tv)
    hz['note'] = f'TEST-ONLY configuration at {flex:g}x, TV {tv}, caps 500 / 400'
    return hz


def stub_tc(scan_root, flex=3.0, tv=True, knobs=None, **extra):
    tc = {'harness': stub_hz(flex, tv), 'k_ev': 400, 'ceiling_h': 1000.0, 'disk_scan_root': scan_root,
          'landscape': {'seed': 'f6', 'alpha': 30000.0, 'target': None, 'knobs': dict(knobs or {})}}
    tc.update(extra)
    return tc


def freeze_fixed(base, tag, data_root, labels, reference, tc, flex=3.0, tv=True, cache=(), comparison=(),
                 phase_id=None):
    root = os.path.join(base, tag)
    logs = os.path.join(base, f'{tag}_logs')
    os.makedirs(logs)
    tcp = os.path.join(base, f'{tag}_test_config.json')
    tc = copy.deepcopy(tc)
    if tc['landscape'].get('target') is None:
        tc['landscape'].pop('target')
    D.write_once_json(tcp, tc)
    argv = ['--fixed-freeze', '--root', root, '--phase-id', phase_id or f'fx_{tag}'[:40], '--oracle', 'stub_children',
            '--test-only', '--phase-test-config', tcp, '--flex', str(flex), '--tv-in-objective',
            'true' if tv else 'false', '--reference', reference]
    for v in labels:
        argv += ['--label', v]
    for c in cache:
        argv += ['--cache-root', c]
    for c in comparison:
        argv += ['--comparison-root', c]
    rc = fdrv(argv, data_root, os.path.join(logs, 'freeze'))
    return root, logs, rc


def stub_predictions(base, name, ids=('M', 'L3-a', 'L3-b', 'L3-T', 'projection'), src='ladder_3x_v1'):
    real = D.load_json(os.path.join(CODE_ROOT, R56, f'{src}_predictions.json'))
    p = os.path.join(base, f'{name}_predictions.json')
    D.write_once_json(p, {'predictions': {k: real['predictions'][k] for k in ids},
                          'derived_from_existing_data': real.get('derived_from_existing_data'),
                          'note': 'TEST: the real statements and thresholds evaluated on SYNTHETIC stub values'})
    return p


def run_eval(root, out, data_root, pred_path):
    p = subprocess.run([sys.executable, '-u', os.path.join(CODE_ROOT, EVAL_SCRIPT), '--root', root, '--out', out,
                        '--data-root', data_root, '--predictions', pred_path], capture_output=True, text=True,
                       cwd=CODE_ROOT)
    with open(out + '_stdout.log', 'w') as h:
        h.write(p.stdout)
    with open(out + '_stderr.log', 'w') as h:
        h.write(p.stderr)
    fp = os.path.join(out, 'fixed_plan_eval.json')
    return p.returncode, (D.load_json(fp) if os.path.isfile(fp) else None)


# ======================================================================================================================
#  F1 pure units
# ======================================================================================================================
def _set(F_, S=100.0, PR=0.0, G=0.0, A=0.0, gates=True, status='settled'):
    return {'depth': 'settled', 'status': status, 'F': F_, 'V': {'S': S, 'PR': PR, 'G': G, 'A': A},
            'gates_pass': gates}


def _unit_spec(lat, plans, ref, source):
    return {'phase_id': 'u', 'arm': 'ev_3x', 'policy': {'R': P.R_EUR, 'e_ev': 17494.0, 'k_ev': 300},
            'phase': {'fixed_plan': {
                'price_level': 3.0, 'tv_in_objective': True,
                'reference': {'label': lat.label(ref), 'z': list(ref), 'source': source},
                'plans': [{'label': lat.label(z), 'z': list(z), 'investment_cost_eur': lat.investment_cost(z)}
                          for z in plans]}}}


def f1(lat):
    R = P.R_EUR
    F.install()
    F.install()
    ck('F1', 'routing installed and idempotent; code_hashes = the driver\'s files + this module',
       F.installed() and set(D.code_hashes()) == set(F._ORIG['code_hashes']()) | {F.MODULE_NAME},
       sorted(D.code_hashes()))
    ph = {'phase': {'screen': []}}
    cf = {'phase': {'confirmation_only': {'reference': {}}}}
    fx = {'phase': {'fixed_plan': {'x': 1}}}
    ck('F1', 'routing delegates: a phase spec -> P.phase_step; a confirmation spec -> confirm_step; a fixed-plan spec '
             '-> fixed_step', D._phase_stepper(ph) is P.phase_step and D._phase_stepper(cf) is D.confirm_step
       and D._phase_stepper(fx) is F.fixed_step)
    r_lv = [refused(F.fixed_flex_level, flex_price=v) for v in (2.5, True, '3')]
    ck('F1', 'price levels {1.0, 1.5, 2.0, 3.0} accepted; 2.5, a bool and a string refused',
       [F.fixed_flex_level(v) for v in (1, 1.5, 2.0, 3)] == [1.0, 1.5, 2.0, 3.0] and all(r_lv), r_lv)
    x0 = tuple(lat.x0())
    zs = [x0] + [tuple(lat.with_pair(lat.x0(), n, 2030, 1, 1)) for n in (5, 7, 9)]
    S = 'settled'
    spec = _unit_spec(lat, zs, x0, 'plan')
    st0 = F.fixed_initial_state(spec)
    st1, a1 = F.fixed_step(st0, {})
    r_pre = refused(F.fixed_step, state=st0, records={(zs[2], S): _set(1.0)})
    spec_c = _unit_spec(lat, zs[1:], x0, 'cache')
    r_cache = refused(F.fixed_step, state=F.fixed_initial_state(spec_c), records={})
    ck('F1', 'fixed_step: ONE settled block of exactly the plans in order (x0 among them, reference in the block); a '
             'plan settled record present -> refused; a cached reference absent -> refused',
       a1['kind'] == 'evaluate' and a1['depth'] == S and a1['zs'] == [list(z) for z in zs] and r_pre and r_cache,
       {'a1': a1, 'pre': r_pre, 'cache': r_cache})
    fx0 = 812e6
    vals = {zs[0]: 0.0, zs[1]: -R, zs[2]: R, zs[3]: R / 2}
    full = {(z, S): _set(fx0 + d, S=50.0 + i, PR=10.0 * i, G=1.0, A=100.0) for i, (z, d) in enumerate(vals.items())}
    r_und = refused(F.fixed_step, state=st1, records={(zs[0], S): full[(zs[0], S)]})
    st2, a2 = F.fixed_step(st1, full)
    ns = dict(full)
    ns[(zs[3], S)] = _set(fx0, status='not_settled')
    st3, a3 = F.fixed_step(st1, ns)
    ck('F1', 'after the block: confirmation_complete -> exit 0; a plan not settled -> confirmation_not_all_settled -> '
             'exit 5; an undelivered block refused', r_und and a2['termination']['reason'] == 'confirmation_complete'
       and D._phase_code(st2) == D.EXIT_TERMINATED and a3['termination']['reason'] == 'confirmation_not_all_settled'
       and D._phase_code(st3) == D.EXIT_REVIEW, {'a2': a2['termination']['reason'], 'a3': a3['termination']['reason']})
    rep = F.fixed_terminal_report(spec, st2, full)
    rows = rep['rows']
    vp = P.v_pair(full[(zs[1], S)]['V'], full[(zs[0], S)]['V'])
    ck('F1', 'report: the reference row (class reference, dF 0); dF_set -R / +R / +R/2 -> improver / worse / unresolved '
             '(P.classify_settled) with the dF band; V_pair == P.v_pair; no exit record -> no exit-view check, no '
             'offset', [r['class_settled'] for r in rows] == ['reference', 'improver', 'worse', 'unresolved']
       and rows[0]['dF_set'] == 0.0 and [r['class_dF_band'] for r in rows[1:]] == ['improver', 'worse',
                                                                                  'indistinguishable_within_R']
       and rows[1]['V_pair'] == vp and all(r['exit_view_check'] is None and r['offset'] is None for r in rows),
       [(r['label'], r['class_settled'], r['dF_set']) for r in rows])
    pr = {(p['x'], p['ref']): p for p in rep['pairs']}
    l = [lat.label(z) for z in zs]
    ck('F1', 'every pair (6 of 4 plans): dF_set = F(x) - F(ref), V_pair = P.v_pair, the class of x against ref',
       len(rep['pairs']) == 6 and abs(pr[(l[1], l[2])]['dF_set'] - (-2 * R)) < 1e-6
       and pr[(l[1], l[2])]['V_pair'] == P.v_pair(full[(zs[1], S)]['V'], full[(zs[2], S)]['V'])
       and pr[(l[1], l[2])]['class_settled_x_vs_ref'] == 'improver'
       and rep['summary']['lowest_F_set_label'] == l[1], rep['pairs'][:3])
    return {'n_rows': len(rows)}


# ======================================================================================================================
#  F2 harness acceptance and key isolation
# ======================================================================================================================
def f2(lat, data_root):
    res = {}
    tmp = tempfile.mkdtemp(prefix='s56_f2_harness_accept_')
    try:
        unit = D.named_start(lat, 'reference_unit')
        for flex, tv in ((1.5, True), (3.0, True), (2.0, False)):
            try:
                a = F.harness_acceptance(data_root, flex, tv, os.path.join(tmp, f'{flex}_{tv}'), lat,
                                         [lat.x0(), unit])
                res[f'{flex}_{tv}'] = a
            except D.Refused as error:
                res[f'{flex}_{tv}'] = {'accepted': False, 'refused': error.reasons}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for k, a in res.items():
        flex = float(k.split('_')[0])
        ck('F2', f'harness accepts {k} (multiplier / TV) on S56 EV entries: parent validators; frozen at both depths for '
                 f'x0 and the unit; keys recompute; entries carry {flex:g}; scratch dir outside the repository, removed',
           a.get('accepted') is True and all(v['flex_in_entries'] == [flex, flex] for v in a['by_depth'].values())
           and a['validate_flex_price_multiplier'] == flex and not os.path.exists(tmp)
           and ((a['s56_ev_plan_in_key'] or {}).get('s56_terminal_value_in_objective') is (True if k.endswith('True')
                                                                                          else None)), a)
    t0 = time.time()
    keys = {}
    for name, (flex, tv) in {'1x': (1.0, True), '2x_i': (2.0, True), '1p5x': (1.5, True), '3x': (3.0, True),
                             '2x_notv': (2.0, False)}.items():
        orc = D.HarnessOracle({'harness': F.fixed_harness_config(data_root, flex, tv), 'oracle': {'kind': 'harness'},
                               'search_id': 'k', 'arm': 'k', 'mapping': D.MAPPING_PARAMETERS}, lat, lock_path=None)
        keys[name] = {orc.eval_key(z, d) for z in D.enumerate_domain(lat) for d in P.DEPTHS}
    sizes = {k: len(v) for k, v in keys.items()}
    names = sorted(keys)
    shared = {f'{a}&{b}': len(keys[a] & keys[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    ck('F2', 'the eval keys of the domain (37,042 plans x 2 depths) at 1x, 2x (i), 1.5x, 3x and 2x no-TV: 74,084 '
             'distinct each; no key shared between any two configurations',
       all(v == 2 * D.DOMAIN_SIZE for v in sizes.values()) and not any(shared.values()),
       {'sizes': sizes, 'shared': shared, 'wall_s': time.time() - t0})
    return {'acceptance': res, 'key_sets': {'sizes': sizes, 'shared': shared}}


# ======================================================================================================================
#  F3 the REAL specs (in process)
# ======================================================================================================================
def _pred(data_root, name):
    pp = os.path.join(data_root, R56, f'{name}_predictions.json')
    return dict(D.load_json(pp), source_file_sha256=D.sha256_file(pp))


def f3(lat, data_root, out_dir):
    out = {}
    builds = {
        'ladder_3x_v1': dict(labels=LADDER, reference='x0', flex_price=3.0, tv_in_objective=True),
        'ladder_1p5x_v1': dict(labels=LADDER, reference='x0', flex_price=1.5, tv_in_objective=True),
        'phase2x_notv_v1': dict(labels=NOTV, reference='n5_y2030_p1_e4', flex_price=2.0, tv_in_objective=False,
                                comparison_roots=CMP_ROOTS)}
    specs = {}
    for name, kw in builds.items():
        t0 = time.time()
        spec = F.fixed_spec(phase_id=f's56{name}', oracle='harness', test_only=False, data_root=data_root,
                            predictions=_pred(data_root, name), **kw)
        fp = spec['phase']['fixed_plan']
        own = os.path.join(data_root, R56, name)
        scan = D.freeze_collision_scan(spec, lat, own, data_root)
        specs[name] = spec
        out[name] = {'wall_s': time.time() - t0, 'collision_scan': scan, 'arm': spec['arm'],
                     'investment_cost_eur': {p['label']: p['investment_cost_eur'] for p in fp['plans']},
                     'settled_keys16': {p['label']: p['settled_eval_key'][:16] for p in fp['plans']},
                     'disk_scan_n': fp['disk_key_scan']['n_evaluation_records_scanned']}
        ck('F3', f'{name}: levels ({kw["flex_price"]}, TV {kw["tv_in_objective"]}) at both depths; the plans in order, '
                 f'each I(x) <= B; reference {kw["reference"]} ({fp["reference"]["source"]}); no cache source; ceiling '
                 f'4 h; K 300; capture checklist all true; must-hold M embedded; disk scan 0 hits; collision scan 0',
           F.declared_levels(spec['harness']) == (kw['flex_price'], kw['tv_in_objective'])
           and [p['label'] for p in fp['plans']] == kw['labels']
           and all(p['investment_cost_eur'] <= fp['budget_eur'] for p in fp['plans'])
           and fp['reference']['source'] == 'plan' and spec['cache_sources'] == []
           and spec['phase']['ceiling']['ceiling_h'] == 4.0 and spec['policy']['k_ev'] == 300
           and all(spec['capture_path_checklist'].values()) and 'M' in spec['predictions_recorded_before_run'][
               'predictions'] and fp['disk_key_scan']['hits'] == [] and scan['collisions'] == []
           and F.MODULE_NAME in spec['code_sha256'], out[name])
    tcmp = specs['phase2x_notv_v1']['phase']['fixed_plan']['tv_comparison']
    recs = {r['label']: r for r in tcmp['records']}
    ck('F3', 'no-TV: one (i) settled record per plan, located in phase2x_ev_v2 (launches 6-8), status settled, the (i) '
             'key = the record\'s; isolation on every plan and depth: no-TV key != (i) key, == the TV-absent key; no '
             'comparison record carries a no-TV key; never served (no cache source)',
       sorted(recs) == sorted(NOTV) and all(r['status'] == 'settled' and r['root'].endswith('phase2x_ev_v2')
                                            and r['launch'] in (6, 7, 8) for r in recs.values())
       and all(x['no_tv_differs_from_tv_true'] and x['no_tv_equals_tv_absent'] for x in tcmp['isolation']['per_plan'])
       and tcmp['isolation']['no_tv_keys_carried_by_comparison_records'] == []
       and specs['phase2x_notv_v1']['cache_sources'] == [],
       {k: (r['launch'], r['tv_true_settled_key'][:16], r['F_set']) for k, r in recs.items()})
    out['notv_isolation'] = tcmp['isolation']
    x0 = lat.x0()
    over = {lat.label(lat.with_pair(x0, n, 2025, 4, 8)): lat.investment_cost(lat.with_pair(x0, n, 2025, 4, 8))
            for n in (5, 7, 9)}
    ck('F3', 'the ladder limitation: every 2025 1 MVA / 4 MWh single-node plan exceeds B (I = 1,271,828.03 EUR)',
       all(v > lat.inst.budget_eur for v in over.values()), over)
    pred = _pred(data_root, 'ladder_3x_v1')
    kw = dict(phase_id='r', oracle='harness', test_only=False, data_root=data_root, predictions=pred)
    cases = {
        'notv_with_cache_root': dict(kw, labels=NOTV, reference='n5_y2030_p1_e4', flex_price=2.0,
                                     tv_in_objective=False, cache_roots=[os.path.join(R56, 'phase2x_ev_v3')]),
        'comparison_on_tv_true': dict(kw, labels=LADDER, reference='x0', flex_price=3.0, tv_in_objective=True,
                                      comparison_roots=CMP_ROOTS),
        'four_plans': dict(kw, labels=LADDER[:4], reference='x0', flex_price=3.0, tv_in_objective=True),
        'level_2p5': dict(kw, labels=LADDER, reference='x0', flex_price=2.5, tv_in_objective=True),
        'reference_not_plan_no_cache': dict(kw, labels=LADDER[1:] + ['n5_y2035_p1_e4'], reference='x0',
                                            flex_price=3.0, tv_in_objective=True),
        'plan_over_budget': dict(kw, labels=LADDER[:4] + ['n5_y2025_p1_e4'], reference='x0', flex_price=3.0,
                                 tv_in_objective=True),
        'notv_plan_without_i_record': dict(kw, labels=NOTV[:4] + ['n9_y2030_p1_e4'], reference='n5_y2030_p1_e4',
                                           flex_price=2.0, tv_in_objective=False, comparison_roots=CMP_ROOTS),
        'no_must_hold': dict(kw, labels=LADDER, reference='x0', flex_price=3.0, tv_in_objective=True,
                             predictions={'predictions': {'L3-a': pred['predictions']['L3-a']}}),
    }
    got = {k: refused(F.fixed_spec, **v) for k, v in cases.items()}
    out['refusals'] = got
    ck('F3', 'fixed_spec refuses: a no-TV spec with a cache root; comparison roots on a TV-True spec; 4 plans; level '
             '2.5; a reference neither a plan nor cached; a plan over B; a no-TV plan without an (i) settled record '
             '(the Planner\'s stop); predictions without M', all(got.values()), got)
    D.write_once_json(os.path.join(out_dir, 'f3_real_specs_built.json'),
                      {'note': 'the three real fixed-plan specs as built in process by F3 (not frozen)', 'specs': specs})
    return out


# ======================================================================================================================
#  F4 identity
# ======================================================================================================================
def f4(lat, data_root, out_dir):
    res = {}
    blob = {}
    for rev in REVS_6A:
        txt = subprocess.run(['git', 'show', f'{rev}:p515_s56_search_driver.py'], cwd=CODE_ROOT, capture_output=True,
                             check=True).stdout
        import hashlib
        blob[rev] = hashlib.sha256(txt).hexdigest()
    now = D.sha256_file(D.__file__)
    res['driver_sha256'] = {'now': now, **blob}
    ck('F4', 'the driver file is unedited: its sha256 equals its blob at 6a249e3d and at 3639bb96 (the 6a specs\' '
             'code_sha256 entry)', all(v == now for v in blob.values()), res['driver_sha256'])
    c01 = D.load_json(os.path.join(data_root, R56, 'phase1x_ev_confirm_v1', 'phase_spec_c01db7c8.json'))
    ck('F4', 'c01db7c8 froze this driver file and no fixed-plan module (its launch reads the driver alone)',
       c01['code_sha256'].get('p515_s56_search_driver.py') == now and F.MODULE_NAME not in c01['code_sha256'])
    strip = (lambda s: {k: v for k, v in PT._stable(s).items() if k != 'collision_scan'})
    v1 = os.path.join(R56, 'phase2x_ev_v1')
    v2 = os.path.join(R56, 'phase2x_ev_v2')
    p2 = os.path.join(data_root, R56, 'phase2x_ev_v2_predictions.json')
    p1 = os.path.join(data_root, R56, 'phase1x_ev_v1_predictions.json')
    pc = os.path.join(data_root, CT.PRED_REL)
    cases = {
        'feb487b7': (lambda: D.phase_spec(phase_id='s56phase1x_ev_v1', oracle='harness', test_only=False,
                                          data_root=data_root, predictions=dict(D.load_json(p1),
                                                                                source_file_sha256=D.sha256_file(p1)),
                                          flex_price=1.0, pilot_exit_views=False),
                     os.path.join(R56, 'phase1x_ev_v1', 'phase_spec_feb487b7.json')),
        '600bbceb': (lambda: D.phase_spec(phase_id='s56phase2x_ev_v3', oracle='harness', test_only=False,
                                          data_root=data_root, predictions=dict(D.load_json(p2),
                                                                                source_file_sha256=D.sha256_file(p2)),
                                          unlaunched_predecessors=[(v1, 'de4e947e')],
                                          continuation_of=[(v2, '18a224d1')]),
                     os.path.join(R56, 'phase2x_ev_v3', 'phase_spec_600bbceb.json')),
        '18a224d1': (lambda: D.phase_spec(phase_id='s56phase2x_ev_v2', oracle='harness', test_only=False,
                                          data_root=data_root, predictions=dict(D.load_json(p2),
                                                                                source_file_sha256=D.sha256_file(p2)),
                                          unlaunched_predecessors=[(v1, 'de4e947e')]),
                     os.path.join(R56, 'phase2x_ev_v2', 'phase_spec_18a224d1.json')),
        'c01db7c8': (lambda: D.confirm_spec(phase_id='s56phase1x_ev_confirm_v1', oracle='harness', test_only=False,
                                            data_root=data_root, labels=LABELS_6A, cache_roots=[CT.CACHE_ROOT_REL],
                                            predictions=dict(D.load_json(pc), source_file_sha256=D.sha256_file(pc))),
                     os.path.join(R56, 'phase1x_ev_confirm_v1', 'phase_spec_c01db7c8.json')),
    }
    built = {}
    for name, (fn, rel) in cases.items():
        t0 = time.time()
        committed = D.load_json(os.path.join(data_root, rel))
        try:
            s = fn()
            err = None
        except D.Refused as error:
            s, err = None, error.reasons
        built[name] = s
        diff = PT._diff_paths(strip(committed), strip(s)) if s is not None else None
        allowed = ['/phase/confirmation_only/disk_key_scan/n_evaluation_records_scanned'] if name == 'c01db7c8' else []
        res[name] = {'refused': err, 'differing_paths': diff, 'wall_s': time.time() - t0}
        ck('F4', f'{name}: rebuilt by the driver with the routing installed == the committed spec in every field except '
                 f'{list(PT.SPEC_VOLATILE)} and collision_scan' + (f' (and {allowed})' if allowed else ''),
           s is not None and set(diff) <= set(allowed), res[name])
    hz1 = F.fixed_harness_config(data_root, 1.0, True)
    hz2 = F.fixed_harness_config(data_root, 2.0, True)
    eq = {'1x_feb487b7': P.canonical_json(hz1) == P.canonical_json(D.load_json(os.path.join(
        data_root, R56, 'phase1x_ev_v1', 'phase_spec_feb487b7.json'))['harness']),
        '1x_c01db7c8': P.canonical_json(hz1) == P.canonical_json(c01['harness']),
        '2x_600bbceb': P.canonical_json(hz2) == P.canonical_json(D.load_json(os.path.join(
            data_root, R56, 'phase2x_ev_v3', 'phase_spec_600bbceb.json'))['harness']),
        '2x_18a224d1': P.canonical_json(hz2) == P.canonical_json(D.load_json(os.path.join(
            data_root, R56, 'phase2x_ev_v2', 'phase_spec_18a224d1.json'))['harness'])}
    ck('F4', 'fixed_harness_config(1.0, TV True) == the harness of feb487b7 and c01db7c8; (2.0, TV True) == that of '
             '600bbceb and 18a224d1', all(eq.values()), eq)
    pred = _pred(data_root, 'ladder_3x_v1')
    s6 = F.fixed_spec(phase_id='f4_6a_as_fixed', oracle='harness', test_only=False, data_root=data_root,
                      labels=LABELS_6A, reference='x0', flex_price=1.0, tv_in_objective=True,
                      cache_roots=[CT.CACHE_ROOT_REL], predictions=pred)
    fp, co = s6['phase']['fixed_plan'], c01['phase']['confirmation_only']
    same = (P.canonical_json(s6['harness']) == P.canonical_json(c01['harness'])
            and [p['settled_eval_key'] for p in fp['plans']] == [p['settled_eval_key'] for p in co['plans']]
            and [p['exit_eval_key'] for p in fp['plans']] == [p['exit_eval_key'] for p in co['plans']]
            and [p['exit_cache_eval_dir'] for p in fp['plans']] == [p['exit_cache_eval_dir'] for p in co['plans']]
            and fp['reference']['settled_eval_key'] == co['reference']['settled_eval_key']
            and fp['reference']['settled_cache_eval_dir'] == co['reference']['settled_cache_eval_dir']
            and P.canonical_json(s6['cache_sources']) == P.canonical_json(c01['cache_sources']))
    ck('F4', 'the fixed-plan mode with 6a\'s declaration (1.0, TV True, the 5 labels, x0 cached from phase1x_ev_v1) gives '
             'c01db7c8\'s harness, plan settled / exit keys, exit dirs, reference keys and cache index', same)
    out = os.path.join(out_dir, 'f4_6a_resume_check')
    p = subprocess.run([sys.executable, '-u', os.path.join(CODE_ROOT, 'p515_s56_phase1x_confirm_resume_check.py'),
                        '--root', os.path.join(R56, 'phase1x_ev_confirm_v1'), '--out', out], cwd=CODE_ROOT,
                       capture_output=True, text=True)
    with open(out + '_stdout.log', 'w') as h:
        h.write(p.stdout)
    with open(out + '_stderr.log', 'w') as h:
        h.write(p.stderr)
    rc6 = D.load_json(os.path.join(out, 'resume_check.json')) if os.path.isfile(os.path.join(out,
                                                                                            'resume_check.json')) else {}
    ck('F4', 'the 6a resume check (unchanged script, the driver alone, no routing) on the frozen 6a root: exit 0, every '
             'check (incl. no code drift) holds -- the queued 6a launch is unaffected',
       p.returncode == 0 and rc6.get('all_checks_ok') is True, {'rc': p.returncode,
                                                                'failed': rc6.get('failed_checks')})
    res['six_a_resume_check'] = {'rc': p.returncode, 'n_checks': len(rc6.get('checks') or []),
                                 'failed': rc6.get('failed_checks')}
    return res


# ======================================================================================================================
#  F5 stub end to end; F7 kill / resume; F8 review and ceiling
# ======================================================================================================================
def f5(lat, data_root, out_dir):
    base = os.path.join(out_dir, 'f5')
    os.makedirs(base)
    root, logs, rcf = freeze_fixed(base, 'ladder', data_root, LADDER, 'x0', stub_tc(base))
    spec = D.load_phase_spec(root)[2] if rcf == 0 else {}
    fp = (spec.get('phase') or {}).get('fixed_plan') or {}
    ck('F5', 'CLI freeze of a stub 3x fixed-plan spec: exit 0; the 5 plans in order; reference x0 (a plan); no cache '
             'source; the module hash in code_sha256; collision scan clean; disk scan 0 hits',
       rcf == 0 and [p['label'] for p in fp['plans']] == LADDER and fp['reference']['source'] == 'plan'
       and spec['cache_sources'] == [] and F.MODULE_NAME in spec['code_sha256']
       and not spec['collision_scan']['collisions'] and not fp['disk_key_scan']['hits'], {'rcf': rcf})
    F.install()
    sp, sha, spec = D.load_phase_spec(root)
    orc = D.make_oracle(spec, lat, None)
    st, recs, chain, _s = D.phase_replay(root, spec, sha, lat, D.LatticeEnv(lat), orc, D.phase_cache(spec, orc,
                                                                                                    data_root, lat))
    _st, action = D._phase_stepper(spec)(st, recs, None)
    ck('F5', 'the dry first action: ONE settled block of exactly the 5 (x0 among them)', chain == []
       and action['depth'] == 'settled' and action['zs'] == [p['z'] for p in fp['plans']], action)
    lock = os.path.join(base, 'lock')
    cmd = F.single_launch_command(data_root, os.path.relpath(root, data_root), n=1, python=sys.executable,
                                  extra_args=f' --lock-path {lock}')
    env = dict(os.environ)
    env.pop(D.KILL_ENV, None)
    env[D.STUB_DELAY_ENV] = '0.2:0.6:f5'
    p = subprocess.run(['zsh', '-c', cmd], capture_output=True, text=True, env=env)
    p2 = subprocess.run(['zsh', '-c', cmd], capture_output=True, text=True, env=env)
    lrs = PT.launch_records(root)
    f = PT.final(root)
    ref_state, _rec = F.fixed_in_process(D.load_phase_spec(root)[2], lat)
    ck('F5', 'the author\'s single-launch command: "launch 001 exit 0"; ONE launch of the 5; stderr empty; state == '
             'results state == in process; re-issued: "not re-run"',
       'launch 001 exit 0' in p.stdout and len(lrs) == 1 and len(lrs[0]['records']) == 5
       and os.path.getsize(os.path.join(root, 'launch_001_stderr.log')) == 0
       and f['state'] == P.canonical_json(ref_state) == f['results_state'] and 'not re-run' in p2.stdout,
       {'stdout': p.stdout[-300:], 'stderr': open(os.path.join(root, 'launch_001_stderr.log')).read()[-600:]})
    rc3 = fdrv(['--phase-run', '--root', root, '--lock-path', lock], data_root, os.path.join(logs, 'reissue'))
    rep = (f['results'] or {}).get('report') or {}
    ck('F5', 'a bare --phase-run on the finished root: exit 0, no new launch; results: 5 rows, 10 pairs, '
             'confirmation_complete', rc3 == 0 and len(PT.launch_records(root)) == 1 and len(rep.get('rows') or []) == 5
       and len(rep.get('pairs') or []) == 10 and rep['termination']['reason'] == 'confirmation_complete', rc3)
    pred = stub_predictions(base, 'l3')
    erc, ev = run_eval(root, os.path.join(base, 'eval'), data_root, pred)
    ck('F5', 'the evaluation script on the stub root: exit 0; every check ok; M, L3-a, L3-b, L3-T, projection '
             'evaluated; values SYNTHETIC', erc == 0 and ev and ev['all_checks_ok']
       and set(ev['verdicts']) == {'M', 'L3-a', 'L3-b', 'L3-T', 'projection'} and ev['values_note'],
       {'erc': erc, 'failed': (ev or {}).get('failed_checks')})
    erc2, _ = run_eval(root, os.path.join(base, 'eval'), data_root, pred)
    ck('F5', 'the evaluation refuses an existing --out (exit 2)', erc2 == 2, erc2)
    return {'root': root, 'command': cmd}


def f7(lat, data_root, out_dir, ref):
    base = os.path.join(out_dir, 'f7')
    os.makedirs(base)
    ref_f = PT.final(ref['root'])
    rows = []
    for k, tgt in enumerate(D.KILL_TRANSITIONS):
        root, logs, rcf = freeze_fixed(base, f'kill_{k:02d}_{tgt}', data_root, LADDER, 'x0', stub_tc(base),
                                       phase_id='fx_ladder')
        rc, codes = run_fixed(root, data_root, os.path.join(base, f'lock_{k:02d}'), logs, kill=(tgt, 1, 0.3),
                              env_extra={D.STUB_DELAY_ENV: '1.0:2.0:f7'})
        f = PT.final(root)
        idir = os.path.join(root, 'interrupted')
        irecs = [D.load_json(os.path.join(idir, n)) for n in sorted(os.listdir(idir))
                 if n.endswith('.json')] if os.path.isdir(idir) else []
        same = f['state'] == ref_f['state'] and f['results_state'] == ref_f['results_state'] and f['n_launches'] == 1
        rows.append({'transition': tgt, 'freeze': rcf, 'exit': rc, 'codes': codes, 'same': same,
                     'killed_evaluations': sum(len(r['killed_evaluations']) for r in irecs),
                     'stale': os.path.isdir(os.path.join(root, 'stale_locks'))})
        ck('F7', f'kill at {tgt} + resume: state and results byte-equal to F5\'s; killed evaluations uncounted; stale '
                 f'lock taken over', rcf == 0 and rc == 0 and -9 in codes and same and rows[-1]['stale']
           and all(not e['counted'] for r in irecs for e in r['killed_evaluations']), rows[-1])
    return {'targets': rows}


def f8(lat, data_root, out_dir):
    base = os.path.join(out_dir, 'f8')
    os.makedirs(base)
    zn = next(z for z in D.enumerate_domain(lat) if lat.label(z) == LADDER[2])
    root, logs, rcf = freeze_fixed(base, 'not_settled', data_root, LADDER, 'x0',
                                   stub_tc(base, knobs={'not_settled': [list(zn)]}))
    rc, _codes = run_fixed(root, data_root, os.path.join(base, 'lock_a'), logs,
                           env_extra={D.STUB_DELAY_ENV: '0.1:0.3:f8'})
    term = (((PT.final(root)['results'] or {}).get('report')) or {}).get('termination') or {}
    erc, ev = run_eval(root, os.path.join(base, 'eval_ns'), data_root, stub_predictions(base, 'ns'))
    ck('F8', 'a plan not settled: exit 5 (confirmation_not_all_settled, the plan named); the evaluation exits 5 (M not '
             'held, every check ok)', rcf == 0 and rc == D.EXIT_REVIEW
       and term.get('reason') == 'confirmation_not_all_settled'
       and term['detail']['settled_status'][LADDER[2]] == 'not_settled' and erc == 5 and ev and ev['all_checks_ok']
       and ev['verdicts']['M']['held'] is False, {'rc': rc, 'term': term, 'erc': erc})
    ri, li, rci0 = freeze_fixed(base, 'ceiling', data_root, LADDER, 'x0', stub_tc(base, ceiling_h=1.0))
    rci = fdrv(['--phase-run', '--root', ri, '--lock-path', os.path.join(base, 'lock_i')], data_root,
               os.path.join(li, 'run'))
    cdir = os.path.join(ri, 'ceiling')
    stops = sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []
    ck('F8', 'a test ceiling of 1 h against the 3.09 h settled projection: exit 6, a ceiling-stop record, nothing '
             'launched', rci0 == 0 and rci == D.EXIT_CEILING and stops == ['ceiling_stop_001.json']
       and not os.path.isdir(os.path.join(ri, 'launches')), [rci0, rci, stops])
    return {'not_settled': [rc, erc], 'ceiling': [rci0, rci]}


# ======================================================================================================================
#  F6 stub no-TV
# ======================================================================================================================
def f6(lat, data_root, out_dir):
    base = os.path.join(out_dir, 'f6')
    os.makedirs(base)
    croot, clogs, rc0 = freeze_fixed(base, 'cmp_tv_true', data_root, NOTV, NOTV[0], stub_tc(base, flex=2.0, tv=True),
                                     flex=2.0, tv=True)
    rc1, _c = run_fixed(croot, data_root, os.path.join(base, 'lock_c'), clogs,
                        env_extra={D.STUB_DELAY_ENV: '0.1:0.3:f6'})
    ck('F6', 'the stub TV-True comparison root (2x, the 5 no-TV plans): freeze 0, run to exit 0', rc0 == 0 and rc1 == 0,
       [rc0, rc1])
    tc = stub_tc(base, flex=2.0, tv=False, comparison_harness=stub_hz(2.0, True))
    root, logs, rcf = freeze_fixed(base, 'notv', data_root, NOTV, NOTV[0], tc, flex=2.0, tv=False, comparison=[croot])
    spec = D.load_phase_spec(root)[2] if rcf == 0 else {}
    tcmp = ((spec.get('phase') or {}).get('fixed_plan') or {}).get('tv_comparison') or {}
    ck('F6', 'the stub no-TV spec freezes with the comparison root: 5 records located (launch 1); isolation holds on '
             'every plan; no cache source', rcf == 0 and len(tcmp.get('records') or []) == 5
       and all(r['launch'] == 1 for r in tcmp['records']) and spec['cache_sources'] == []
       and all(x['no_tv_differs_from_tv_true'] and x['no_tv_equals_tv_absent'] for x in tcmp['isolation']['per_plan']),
       {'rcf': rcf})
    rc, _codes = run_fixed(root, data_root, os.path.join(base, 'lock_n'), logs,
                           env_extra={D.STUB_DELAY_ENV: '0.1:0.3:f6'})
    pred = stub_predictions(base, 'notv', ids=('M', 'P1', 'P2', 'R-pairs', 'R-conv', 'R-soh', 'projection'),
                            src='phase2x_notv_v1')
    erc, ev = run_eval(root, os.path.join(base, 'eval'), data_root, pred)
    ck('F6', 'the no-TV stub root runs to exit 0 (one launch, the 5 plans) and evaluates (exit 0; M, P1, P2, R-pairs, '
             'R-conv, R-soh, projection present)', rc == 0 and len(PT.launch_records(root)) == 1 and erc == 0
       and set(ev['verdicts']) == {'M', 'P1', 'P2', 'R-pairs', 'R-conv', 'R-soh', 'projection'},
       {'rc': rc, 'erc': erc, 'failed': (ev or {}).get('failed_checks')})
    ra, la, rca = freeze_fixed(base, 'notv_cache', data_root, NOTV, NOTV[0], tc, flex=2.0, tv=False, cache=[croot],
                               comparison=[croot])
    rb, lb, rcb = freeze_fixed(base, 'notv_missing', data_root, NOTV[:4] + ['n9_y2030_p1_e4'], NOTV[0], tc, flex=2.0,
                               tv=False, comparison=[croot])
    ma, mb = open(os.path.join(la, 'freeze_stdout.log')).read(), open(os.path.join(lb, 'freeze_stdout.log')).read()
    ck('F6', 'refused (exit 2, nothing written): a no-TV spec with a cache root; a plan without a TV-True settled record '
             'in the comparison roots', rca == 2 and rcb == 2 and not os.path.exists(ra) and not os.path.exists(rb)
       and 'declares no cache root' in ma and '(i) settled record' in mb, [ma[-300:], mb[-300:]])
    return {'root': root, 'comparison_root': croot}


# ======================================================================================================================
#  F9 commands; F10 the queue
# ======================================================================================================================
def f9(data_root):
    cmds = [F.single_launch_command('/repo', os.path.join(R56, n)) for n in ('ladder_3x_v1', 'ladder_1p5x_v1',
                                                                              'phase2x_notv_v1')]
    cmds += [f'cd /repo && {D.CANONICAL_PYTHON} -u {EVAL_SCRIPT} --root x --out y']
    qtxt = open(os.path.join(CODE_ROOT, QUEUE)).read()
    ck('F9', 'no command line, nor the queue\'s name or contents, carries the harness hazard string',
       all(PT.HAZARD not in c for c in cmds) and PT.HAZARD not in QUEUE and PT.HAZARD not in qtxt)
    logs = tempfile.mkdtemp(prefix='s56_f9_')
    try:
        r = [fdrv(a, data_root, os.path.join(logs, f'm{i}')) for i, a in enumerate((
            ['--dry-run', '--out', os.path.join(logs, 'x')], ['--phase-freeze', '--root', os.path.join(logs, 'y')],
            ['--pilot-run', '--root', os.path.join(logs, 'z')]))]
    finally:
        shutil.rmtree(logs, ignore_errors=True)
    ck('F9', 'the module refuses driver modes other than --phase-run / --fixed-freeze (exit 2)', r == [2, 2, 2], r)
    return {'commands': cmds}


STUB_CALIB = r'''
import json, os, sys
a = sys.argv[1:]
if '--check' in a:   # the launcher's read-only check (stub): fails when the test asks
    print('stub calibration --check')
    sys.exit(2 if os.environ.get('S56Q_TEST_CALIB_CHECK_FAIL') else 0)
spec, inst = a[a.index('--spec') + 1], a[a.index('--instance') + 1]
d = os.path.dirname(spec)
fail = os.environ.get('S56Q_TEST_CALIB_FAIL', '')
ok = inst not in fail.split(',')
rec = {'schema': 'TEST stub calibration launcher record', 'instance': inst, 'error': None,
       'result_summary': {'all_exit_0': ok, 'reached_cap': ok}, 'prefix_gate_post_run': {'held': ok},
       'monitor': {'stop_fired': None}, 'guard': {'verify_failures': []}, 'sigterm': {'n_received': 0}}
with open(os.path.join(d, f'v4_calib_{inst}_launcher.json'), 'x') as h:
    json.dump(rec, h)
print(f'stub calibration {inst}: {"ok" if ok else "not ok"}')
sys.exit(0 if ok else 2)
'''


def _queue_base(out_dir, tag, data_root, lat, fixed_ref, pred_root_1x, labels_1x, knobs2=None):
    """A stub queue tree: the four phase roots (step 1 a stub confirmation through the driver, steps 2-4 stub fixed
    roots through the module), a calibration dir with a stub spec file and the stub launcher."""
    base = os.path.join(out_dir, 'f10', tag)
    res = os.path.join(base, 'results')
    os.makedirs(res)
    tcp = os.path.join(base, 'confirm_tc.json')
    D.write_once_json(tcp, CT.conf_tc(base))
    lg = os.path.join(base, 'freeze_logs')
    os.makedirs(lg)
    argv = ['--phase-freeze', '--confirm-only', '--root', os.path.join(res, 'phase1x_ev_confirm_v1'), '--phase-id',
            'q_confirm', '--oracle', 'stub_children', '--test-only', '--phase-test-config', tcp, '--phase-flex', '1.0',
            '--cache-root', pred_root_1x]
    for v in labels_1x:
        argv += ['--confirm-label', v]
    rcs = [PT.drv(argv, data_root, os.path.join(lg, 'confirm'))]
    for name, flex, tv, kn in (('ladder_3x_v1', 3.0, True, knobs2), ('ladder_1p5x_v1', 1.5, True, None),
                               ('phase2x_notv_v1', 2.0, False, None)):
        tc = stub_tc(base, flex=flex, tv=tv, knobs=kn)
        comp = []
        if not tv:
            tc['comparison_harness'] = stub_hz(2.0, True)
            comp = [fixed_ref]
        tcp2 = os.path.join(base, f'{name}_tc.json')
        if tc['landscape'].get('target') is None:
            tc['landscape'].pop('target')
        D.write_once_json(tcp2, tc)
        labels = NOTV if not tv else LADDER
        a2 = ['--fixed-freeze', '--root', os.path.join(res, name), '--phase-id', f'q_{name}', '--oracle',
              'stub_children', '--test-only', '--phase-test-config', tcp2, '--flex', str(flex), '--tv-in-objective',
              'true' if tv else 'false', '--reference', labels[0]]
        for v in labels:
            a2 += ['--label', v]
        for c in comp:
            a2 += ['--comparison-root', c]
        rcs.append(fdrv(a2, data_root, os.path.join(lg, name)))
    cal = os.path.join(base, 'calib')
    os.makedirs(cal)
    with open(os.path.join(cal, 'stub_calib_spec_test.json'), 'w') as h:
        h.write('{"note": "TEST stub spec"}\n')
    sc = os.path.join(base, 'stub_calib.py')
    with open(sc, 'w') as h:
        h.write(STUB_CALIB)
    return base, res, cal, sc, rcs


def run_queue(base, res, cal, sc, data_root, env_extra=None, git_check=None, lock_dir=None, new_session=True,
              args=()):
    env = dict(os.environ)
    env.pop(D.KILL_ENV, None)
    env.update({'S56Q_REPO': data_root, 'S56Q_PY': sys.executable, 'S56Q_RESULTS': res,
                'S56Q_PHASE_EXTRA': f'--lock-path {os.path.join(base, "lock")}', 'S56Q_CALIB_DIR': cal,
                'S56Q_CALIB_SPEC': os.path.join(cal, 'stub_calib_spec_test.json'),
                'S56Q_CALIB_SCRIPT': sc, 'S56Q_LOCK_DIR': lock_dir or os.path.join(base, 'queue_lock.d'),
                'S56Q_NO_CAFFEINATE': '1', D.STUB_DELAY_ENV: '0.1:0.3:q'})
    if git_check:
        env['S56Q_GIT_CHECK_DIR'] = git_check
    env.update(env_extra or {})
    p = subprocess.run(['/bin/bash', os.path.join(CODE_ROOT, QUEUE), *args], capture_output=True, text=True, env=env,
                       cwd=CODE_ROOT, start_new_session=new_session)
    return p.returncode, p.stdout, p.stderr


def _logs(res):
    out = {}
    for name in ('phase1x_ev_confirm_v1', 'ladder_3x_v1', 'ladder_1p5x_v1', 'phase2x_notv_v1'):
        r = os.path.join(res, name)
        out[name] = sorted(n for n in os.listdir(r) if n.startswith('launch_') and n.endswith('.log')) \
            if os.path.isdir(r) else None
    return out


def f10(lat, data_root, out_dir, cf, f6res):
    os.makedirs(os.path.join(out_dir, 'f10'))
    pbase = os.path.join(out_dir, 'f10', 'pred1x')
    os.makedirs(pbase)
    pred_root, plogs, rc0 = PT.freeze(pbase, 'pred1x', data_root, CT.stub_tc_1x(cf), oracle='stub_children',
                                      phase_id='q_pred1x', extra=PT.FLAG_1X)
    rc, _codes = PT.run_phase(pred_root, data_root, os.path.join(pbase, 'lock'), plogs,
                              env_extra={D.STUB_DELAY_ENV: '0.05:0.2:q'})
    recs = {(tuple(r['z']), r['depth']) for lr in PT.launch_records(pred_root) for r in lr['records']}
    spec_p = D.load_phase_spec(pred_root)[2]
    pick = [z for z in (tuple(r['z']) for r in spec_p['phase']['screen'])
            if (z, 'exit') in recs and (z, 'settled') not in recs][:5]
    labels_1x = [lat.label(z) for z in pick]
    ck('F10', 'the stub 1x predecessor (cache root of the queue\'s step-1 stub confirmation): exit 0; 5 plans picked',
       rc0 == 0 and rc == 0 and len(labels_1x) == 5, [rc0, rc, labels_1x])
    fixed_ref = f6res['comparison_root']
    res_all = {}
    # Q1: the whole queue, then a re-run
    b, r, cal, sc, rcs = _queue_base(out_dir, 'q1_all', data_root, lat, fixed_ref, pred_root, labels_1x)
    c0, co0, _ = run_queue(b, r, cal, sc, data_root, args=('--check',))
    ck('F10', 'Q0 the read-only form before the run (--check): exit 0; per step "would run" (4 phase steps with their '
              'spec, 2 calibration steps with the pre-check now: exit 0); nothing written', c0 == 0
       and co0.count('would run') == 6 and co0.count('now: exit 0') == 2
       and 'check complete: nothing run' in co0 and all(v == [] for v in _logs(r).values())
       and not os.path.exists(os.path.join(cal, 'v4_calib_A_launcher.json')), co0[-1500:])
    qrc, qo, qe = run_queue(b, r, cal, sc, data_root)
    lines = [x for x in qo.splitlines() if ' step ' in x and (' exit ' in x)]
    logs1 = _logs(r)
    ck('F10', 'Q1 the whole queue on stub roots: freezes 0; exit 0; one UTC "exit 0" line per step (6); each phase root '
              'launch_001 logs only; both calibration records written; "queue complete"',
       rcs == [0, 0, 0, 0] and qrc == 0 and len(lines) == 6 and all(x.split()[0].endswith('Z') and x.endswith('exit 0')
                                                                     for x in lines)
       and all(v == ['launch_001_stderr.log', 'launch_001_stdout.log'] for v in logs1.values())
       and os.path.isfile(os.path.join(cal, 'v4_calib_A_launcher.json'))
       and os.path.isfile(os.path.join(cal, 'v4_calib_B_launcher.json')) and 'queue complete' in qo,
       {'rcs': rcs, 'qrc': qrc, 'stdout': qo[-1500:], 'stderr': qe[-800:]})
    qrc2, qo2, _ = run_queue(b, r, cal, sc, data_root)
    ck('F10', 'Q1 re-run: exit 0; every step skipped with a message; no new log',
       qrc2 == 0 and qo2.count('skipped') == 6 and _logs(r) == logs1, qo2[-1200:])
    c1, co1, _ = run_queue(b, r, cal, sc, data_root, args=('--check',))
    ck('F10', 'Q1 --check after the run: 4 phase steps "done (skip)", both calibration records ok', c1 == 0
       and co1.count('done (skip)') == 4 and co1.count('record exists (ok: 1)') == 2, co1[-1200:])
    res_all['q1'] = {'stdout': qo, 'rerun_stdout': qo2}
    # Q2: stop on failure at step 2 (a plan not settled)
    zn = next(z for z in D.enumerate_domain(lat) if lat.label(z) == LADDER[2])
    b, r, cal, sc, rcs = _queue_base(out_dir, 'q2_fail', data_root, lat, fixed_ref, pred_root, labels_1x,
                                     knobs2={'not_settled': [list(zn)]})
    qrc, qo, _ = run_queue(b, r, cal, sc, data_root)
    lg = _logs(r)
    ck('F10', 'Q2 stop on failure: step 2 exits 5 (a plan not settled) -> the queue exits 5; steps 3-6 not run (no '
              'logs, no calibration record)', qrc == 5 and 'queue stopped at step 2 (exit 5)' in qo
       and lg['ladder_1p5x_v1'] == [] and lg['phase2x_notv_v1'] == []
       and not os.path.exists(os.path.join(cal, 'v4_calib_A_launcher.json')), {'qrc': qrc, 'stdout': qo[-800:]})
    qrc2, qo2, _ = run_queue(b, r, cal, sc, data_root)
    ck('F10', 'Q2 re-run: step 1 skipped, step 2 terminated not-settled -> the queue stops again (exit 5), nothing run',
       qrc2 == 5 and 'not a success' in qo2 and _logs(r) == lg, qo2[-600:])
    res_all['q2'] = {'stdout': qo}
    # Q3: a kill during step 1, then resume
    b, r, cal, sc, rcs = _queue_base(out_dir, 'q3_kill', data_root, lat, fixed_ref, pred_root, labels_1x)
    qrc, qo, _ = run_queue(b, r, cal, sc, data_root, env_extra={D.KILL_ENV: 'during_evaluate:1:0.3',
                                                                 D.STUB_DELAY_ENV: '1.0:2.0:q3'})
    lg_k = _logs(r)
    qrc2, qo2, _ = run_queue(b, r, cal, sc, data_root)
    lg2 = _logs(r)
    ck('F10', 'Q3 a kill during step 1 (the queue killed with it): on re-run the queue takes the stale lock over, '
              'resumes step 1 with invocation 002 (the driver moves the interrupted launch aside), then runs steps '
              '2-6; exit 0', qrc == -9 and lg_k['phase1x_ev_confirm_v1'] == ['launch_001_stderr.log',
                                                                             'launch_001_stdout.log']
       and qrc2 == 0 and 'resuming with invocation 002' in qo2 and 'stale queue lock' in qo2
       and lg2['phase1x_ev_confirm_v1'] == ['launch_001_stderr.log', 'launch_001_stdout.log', 'launch_002_stderr.log',
                                            'launch_002_stdout.log']
       and os.path.isdir(os.path.join(r, 'phase1x_ev_confirm_v1', 'interrupted')),
       {'qrc': qrc, 'qrc2': qrc2, 'stdout2': qo2[-1500:]})
    res_all['q3'] = {'stdout_rerun': qo2}
    # Q4: calibration A fails -> B not run
    b, r, cal, sc, rcs = _queue_base(out_dir, 'q4_calib', data_root, lat, fixed_ref, pred_root, labels_1x)
    qrc, qo, _ = run_queue(b, r, cal, sc, data_root, env_extra={'S56Q_TEST_CALIB_FAIL': 'A'})
    ck('F10', 'Q4 calibration A not ok (exit 2) -> the queue stops at step 5; B not run',
       qrc == 2 and 'queue stopped at step 5 (exit 2)' in qo
       and not os.path.exists(os.path.join(cal, 'v4_calib_B_launcher.json')), qo[-600:])
    # Q6: the calibration pre-check (--check) fails -> the launcher is not run, nothing written in the calibration dir
    b, r, cal, sc, rcs = _queue_base(out_dir, 'q6_precheck', data_root, lat, fixed_ref, pred_root, labels_1x)
    qrc, qo, _ = run_queue(b, r, cal, sc, data_root, env_extra={'S56Q_TEST_CALIB_CHECK_FAIL': '1'})
    ck('F10', 'Q6 the calibration pre-check (the launcher\'s --check) fails -> the queue exits 65 at step 5 after '
              'steps 1-4; no launcher record, no launch log in the calibration dir; the pre-check logs in the queue '
              'log dir', qrc == 65 and 'queue stopped at step 5 (exit 65)' in qo
       and sorted(os.listdir(cal)) == ['stub_calib_spec_test.json']
       and any(n.startswith('calib_A_precheck_') for n in os.listdir(os.path.join(r, 's56_overnight_queue_logs'))),
       qo[-800:])
    # Q5: refusals before step 1
    b, r, cal, sc, rcs = _queue_base(out_dir, 'q5_refuse', data_root, lat, fixed_ref, pred_root, labels_1x)
    before = _logs(r)
    qa, oa, _ = run_queue(b, r, cal, sc, data_root, env_extra={'S56Q_EVAL_MIB': str(10 ** 9)})
    dirty = os.path.join(b, 'dirty_repo')
    os.makedirs(dirty)
    subprocess.run(['git', 'init', '-q'], cwd=dirty, check=True)
    with open(os.path.join(dirty, 'f.txt'), 'w') as h:
        h.write('a\n')
    subprocess.run(['git', 'add', 'f.txt'], cwd=dirty, check=True)
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 't'], cwd=dirty, check=True)
    with open(os.path.join(dirty, 'f.txt'), 'w') as h:
        h.write('b\n')
    qb, ob, _ = run_queue(b, r, cal, sc, data_root, git_check=dirty)
    ld = os.path.join(b, 'held_lock.d')
    os.makedirs(ld)
    sleeper = subprocess.Popen(['sleep', '60'])
    with open(os.path.join(ld, 'pid'), 'w') as h:
        h.write(f'{sleeper.pid}\n')
    qc, oc, _ = run_queue(b, r, cal, sc, data_root, lock_dir=ld)
    sleeper.send_signal(signal.SIGTERM)
    sleeper.wait()
    ck('F10', 'Q5 refusals before step 1 (exit 64, nothing run): disk need above free; a dirty checkout (tracked file '
              'modified); a second queue running (live lock pid)',
       qa == 64 and 'free disk' in oa and qb == 64 and 'not clean' in ob and qc == 64 and 'another queue' in oc
       and _logs(r) == before and
       not os.path.exists(os.path.join(cal, 'v4_calib_A_launcher.json')), [oa[-300:], ob[-300:], oc[-300:]])
    res_all['q5'] = [oa, ob, oc]
    idents = ('s56s4calib_v4_calib_A', 's56s4calib_v4_calib_B', 'step4_calib_v2', 'frozen_step4_calib_spec_v4_')
    texts = [v for q in res_all.values() for v in (q.values() if isinstance(q, dict) else q)]
    names = [n for d, ds, fs in os.walk(os.path.join(out_dir, 'f10')) for n in ds + fs]
    ck('F10', 'the test outputs (queue stdout recorded in this file; every file and directory name of the queue test '
              'trees) carry none of the calibration v4 collision identifiers (its launcher refuses a tracked file or a '
              'name under P515S56 that does)', not any(i in t for i in idents for t in texts)
       and not any(i in n for i in idents for n in names),
       {'text_hits': [i for i in idents for t in texts if i in t][:5],
        'name_hits': [n for n in names if any(i in n for i in idents)][:5]})
    return res_all


# ======================================================================================================================
#  main
# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    ap.add_argument('--tests', default='1,2,3,4,5,6,7,8,9,10')
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(data_root, args.out)
    if os.path.exists(out_dir) and [n for n in os.listdir(out_dir) if not n.endswith('.log')]:
        log(f'REFUSE: {out_dir} exists and holds non-log files')
        return 2
    os.makedirs(out_dir, exist_ok=True)
    tests = [t.strip() for t in args.tests.split(',') if t.strip()]
    started, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    F.install()
    lat, inst = D.build_lattice(data_root)
    cf = PT.configs(lat)
    res = {}
    if '1' in tests:
        res['F1'] = f1(lat)
    if '2' in tests:
        res['F2'] = f2(lat, data_root)
    if '3' in tests:
        res['F3'] = f3(lat, data_root, out_dir)
    if '4' in tests:
        res['F4'] = f4(lat, data_root, out_dir)
    if any(t in tests for t in ('5', '7')):
        res['F5'] = f5(lat, data_root, out_dir)
    if any(t in tests for t in ('6', '10')):
        res['F6'] = f6(lat, data_root, out_dir)
    if '7' in tests:
        res['F7'] = f7(lat, data_root, out_dir, res['F5'])
    if '8' in tests:
        res['F8'] = f8(lat, data_root, out_dir)
    if '9' in tests:
        res['F9'] = f9(data_root)
    if '10' in tests:
        res['F10'] = f10(lat, data_root, out_dir, cf, res['F6'])
    gf = PT.GUARD.verify(0)
    ck('guards', 'SolveProfileGuard(permitted=()) verify(0) == []', not gf, gf)
    ck('guards', 'pickle load/loads 0', PT.PICKLE_COUNTS == {'load': 0, 'loads': 0}, PT.PICKLE_COUNTS)
    code = {n: D.sha256_file(os.path.join(CODE_ROOT, n)) for n in (
        SCRIPT, F.MODULE_NAME, EVAL_SCRIPT, 'p515_s56_fixed_plan_resume_check.py', QUEUE, 'p515_s56_phase_tests.py',
        'p515_s56_phase1x_confirm_tests.py', 'p515_s56_search_driver.py', 'p515_s56_search_policy.py',
        'p515_s56_neighbourhood.py', 'p516_lattice.py', 'p515_s44_campaign_harness.py', 'gate_result_io.py',
        'p513_solve_profile_guard.py')}
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=data_root, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', *code], cwd=CODE_ROOT, capture_output=True,
                           text=True).stdout
    payload = {'schema': 'p515_s56_fixed_plan_tests_v1', 'script': SCRIPT, 'started_utc': started,
               'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_s': time.time() - t0,
               'interpreter': sys.executable, 'python': platform.python_version(), 'git_head': head,
               'code_files_dirty_vs_head': dirty, 'instance': inst, 'tests': tests,
               'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) installed by the phase '
                              'tests module before any other repository import, verify(0)); pickle blocked (0); every '
                              'driver / module subprocess arms its own guard and exits non-zero on a failed verify',
               'values_note': 'F1 and F5-F10 objective values are SYNTHETIC (crafted or stub children); F2-F4 build '
                              'real configurations / specs in process and write no root',
               'results': res, 'guards': {'counts': dict(PT.GUARD.counts), 'verify_0': gf,
                                          'pickle': dict(PT.PICKLE_COUNTS)},
               'code_files': code, 'checks': CHECKS,
               'failed_checks': [f"[{c['test']}] {c['check']}" for c in CHECKS if not c['ok']],
               'all_checks_ok': all(c['ok'] for c in CHECKS)}
    sha = D.write_once_json(os.path.join(out_dir, 'fixed_plan_tests.json'), payload)
    files = [f for f in D.files_under(out_dir) if os.path.basename(f) != 'fixed_plan_tests.json']
    D.write_once_json(os.path.join(out_dir, 'manifest_sha256.json'),
                      {'fixed_plan_tests.json': sha, 'files': {os.path.relpath(f, out_dir): D.sha256_file(f)
                                                               for f in files},
                       'code_files': code, 'note': 'test trees (f5..f10) are scratch roots: hash-recorded only'})
    log(f'checks {sum(c["ok"] for c in CHECKS)}/{len(CHECKS)} ok; wall {time.time() - t0:.0f} s; failed '
        f'{payload["failed_checks"]}')
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
