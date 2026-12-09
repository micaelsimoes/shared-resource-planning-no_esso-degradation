"""P5.15 S56 T5-a -- ZERO-SOLVE TESTS of the Table 5 completion freeze (`p515_s56_t5fill_freeze.py`) and its queue
(`s56_t5fill_queue.sh`) (TASKS.md "Table 5 completion runs (author order, 2026-12-09)"). F2-F3 values are SYNTHETIC (stub
children); T1-T2 build the REAL specs in process and write no root.

Guards: the phase tests' module (`p515_s56_phase_tests`, imported FIRST) installs SolveProfileGuard(permitted=()) before
any other repository import and blocks pickle load/loads; every module / queue subprocess arms its own guard.

TESTS
  T1 the comparator decision and the two real specs (built in process, `build`, no root): Launch A = 3 plans at 1.0,
     reference x0 served from the cache root phase1x_ev_v1 (the module's 6a form); Launch B = n9 at 2.0, no cache
     source, the declared comparator pilot x0_i1. For each: the x0 settled key of the reference phase spec's own harness
     (feb487b7 / 600bbceb) == the built spec's == the comparator record's eval_key; the summary the spec's cache serves
     (A) / the 2x phase served (B, phase_cache of 600bbceb) == map_record of the comparator dir now (byte-equal, served_as
     apart); F == the order's F; config equality (diffs empty); capture paths; isolation (plan-scoped scan 0; domain
     scan collisions only in same-level roots); instance identity; the module unchanged (sha256 == its blob at
     223c92c2 and == the value frozen in the three committed fixed-plan specs, which show no code drift); the module's
     plan-count constant restored to 5.
  T2 refusals: the module alone refuses 3 plans (its rule intact); x0 added to Launch B is refused (its settled key is on
     disk: the pilot record -- x0 is not re-run); plan_count outside 1..5; a root holding a file; a comparator whose key
     is another level's; a harness differing in one settled field; a capture checklist with a false item.
  T3 the queue on stub roots (S5T_* environment; two stub fixed roots of 3 and 1 plans through the unchanged module):
     --check before (2 x "would run", nothing written) and after (2 x "done (skip)"); the whole queue -> exit 0, one
     launch per root, both streams per root, the queue log; re-run -> both skipped, no new log; stop on failure (a plan
     not settled in step 1 -> exit 5, step 2 not run); free disk short before step 1 -> exit 66, nothing launched;
     refusals before step 1 (exit 64, nothing run): dirty checkout, a live T5 queue lock, a live overnight-queue lock, the
     harness campaign lock held by a live pid, a live process matching the campaign pattern; a kill during step 1 then
     resume (stale queue lock taken over, invocation 002, then step 2).
  T4 commands: the queue's name and contents and the freeze / launch commands carry no harness hazard string.

Launch (attached, both streams captured):
  python -u p515_s56_t5fill_tests.py --out <new dir> > <dir>_stdout.log 2> <dir>_stderr.log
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
import platform  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_fixed_plan as F  # noqa: E402
import p515_s56_fixed_plan_tests as FT  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402
import p515_s56_t5fill_freeze as T5  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
QUEUE = 's56_t5fill_queue.sh'
R56 = D.RESULTS_PARENT_REL
FIXED_SPECS = {'ladder_3x_v1': 'a856b252', 'ladder_1p5x_v1': 'c0ba857d', 'phase2x_notv_v1': 'a025204c'}
MODULE_REV = '223c92c2'
CHECKS = []


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(test, name, ok, detail=None):
    CHECKS.append({'test': test, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{test}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def refused(fn, *a, **kw):
    try:
        fn(*a, **kw)
        return None
    except D.Refused as error:
        return error.reasons


def _no_served_as(s):
    return {k: v for k, v in s.items() if k != 'served_as'}


# ======================================================================================================================
#  T1 the comparator decision and the real specs
# ======================================================================================================================
def t1(lat, data_root, out_dir):
    out = {}
    pred = os.path.join(data_root, T5.PRED_REL)
    specs = {}
    for L in ('A', 'B'):
        t0 = time.time()
        root = os.path.join(data_root, T5.LAUNCHES[L]['root'])
        spec = T5.build(L, data_root, root, pred)
        specs[L] = spec
        t = spec['t5fill']
        fp = spec['phase'][F.FIXED_FIELD]
        lv = T5.LAUNCHES[L]['flex']
        rspec = D.load_json(os.path.join(data_root, T5.REF_SPECS[lv]))
        rorc = D.HarnessOracle(dict(rspec, oracle={'kind': 'harness'}), lat, None)
        k_ref = rorc.eval_key(lat.x0(), P.DEPTH_SETTLED)
        comp = t['comparator']
        ed = os.path.join(data_root, comp['eval_dir'])
        now = D.map_record(D.read_eval_files(ed), P.DEPTH_SETTLED, spec['mapping'])
        if L == 'A':
            orc = D.make_oracle(spec, lat, None)
            served = D.phase_cache(spec, orc, data_root, lat)[(tuple(lat.x0()), P.DEPTH_SETTLED)]
            served_how = 'the built spec\'s own cache (phase_cache of t5fill_1x_v1 as built)'
        else:
            sp600 = D.load_json(os.path.join(data_root, T5.REF_SPECS[2.0]))
            orc600 = D.make_oracle(sp600, lat, None)
            served = D.phase_cache(sp600, orc600, data_root, lat)[(tuple(lat.x0()), P.DEPTH_SETTLED)]
            served_how = 'the 2x phase\'s cache (phase_cache of phase_spec_600bbceb)'
        out[L] = {'wall_s': time.time() - t0, 'x0_settled_key_reference_spec': k_ref,
                  'x0_settled_key_built_spec': comp['spec_x0_settled_eval_key'], 'comparator_eval_key': comp['eval_key'],
                  'served_summary_equals_map_record_now': P.canonical_json(_no_served_as(served)) == P.canonical_json(
                      _no_served_as(now)), 'served_how': served_how, 'F_comparator': now['F'],
                  'plans': [(p['label'], p['settled_eval_key'][:16], p['investment_cost_eur']) for p in fp['plans']],
                  'reference': {k: fp['reference'].get(k) for k in ('label', 'source', 'settled_cache_eval_dir')},
                  'domain_scan_by_root': t['isolation']['domain_scan_information']['colliding_files_by_root']}
        ck('T1', f'{L}: the x0 settled key of the reference phase spec\'s own harness == the built spec\'s == the '
                 f'comparator record\'s eval_key ({comp["eval_key"][:16]})',
           k_ref == comp['spec_x0_settled_eval_key'] == comp['eval_key'], out[L])
        ck('T1', f'{L}: the comparator summary as served ({served_how}) == map_record of its eval dir now (byte-equal, '
                 f'served_as apart); F == the order\'s ({T5.LAUNCHES[L]["comparator"]["F_order_eur"]:,.2f})',
           out[L]['served_summary_equals_map_record_now'] and abs(now['F'] - T5.LAUNCHES[L]['comparator']['F_order_eur'])
           <= 0.005)
        ck('T1', f'{L}: every comparator check true ({comp["mode"]})', all(comp['checks'].values()), comp['checks'])
        ck('T1', f'{L}: config equality: the harness == the reference spec\'s at {lv:g} (diff empty) and the settled '
                 f'depth == the other level\'s with {T5.PRICE_KEYS} masked (diff empty)',
           t['config_equality']['all_empty'] and all(
               not r['settled_diff_price_keys_masked'] and not r.get('harness_diff_unmasked')
               for r in t['config_equality']['reference_specs'].values())
           and len(t['config_equality']['reference_specs']) == 2, t['config_equality'])
        ck('T1', f'{L}: capture paths: static all true; every quantity extracted from real eval dirs '
                 f'({", ".join(T5.QUANTITIES)})', all(t['capture_paths']['static'].values()) and all(
               all(r['extracted'].values()) for r in t['capture_paths']['functional'].values()))
        same = {'A': {'phase1x_ev_confirm_v1'}, 'B': {'phase2x_ev_v1', 'phase2x_ev_v2', 'phase2x_ev_v3',
                                                      'pilot_ev_v1'}}[L]
        ck('T1', f'{L}: isolation: every check true; the plan-scoped scan 0 collisions over the tracked artefacts; the '
                 f'domain-wide scan (information) collides only in same-level roots {sorted(same)}',
           all(t['isolation']['checks'].values()) and spec['collision_scan']['collisions'] == []
           and spec['collision_scan']['n_files_scanned'] > 400
           and set(t['isolation']['domain_scan_information']['colliding_files_by_root']) <= same,
           {'checks': t['isolation']['checks'], 'by_root': out[L]['domain_scan_by_root']})
        ck('T1', f'{L}: plans in the order\'s order, each within B; instance identity per plan (staged plan, keys); '
                 f'the module plan count restored to 5; TV (i) at the declared level',
           [p['label'] for p in fp['plans']] == T5.LAUNCHES[L]['labels'] and all(
               p['investment_cost_eur'] <= fp['budget_eur'] for p in fp['plans'])
           and [x['label'] for x in t['instances']['plans']] == T5.LAUNCHES[L]['labels']
           and all(x['staged_plan_sha256'] and x['nonzero_node_years'] for x in t['instances']['plans'])
           and F.FIXED_N_PLANS_REAL == 5 and t['plan_count']['module_constant_restored'] == 5
           and F.declared_levels(spec['harness']) == (lv, True) and fp['reference']['label'] ==
           T5.LAUNCHES[L]['reference'])
    import hashlib
    blob = subprocess.run(['git', 'show', f'{MODULE_REV}:{F.MODULE_NAME}'], cwd=CODE_ROOT, capture_output=True,
                          check=True).stdout
    now = D.sha256_file(os.path.join(CODE_ROOT, F.MODULE_NAME))
    frozen, drift = {}, {}
    for name, h in FIXED_SPECS.items():
        s = D.load_json(os.path.join(data_root, R56, name, f'phase_spec_{h}.json'))
        frozen[name] = s['code_sha256'].get(F.MODULE_NAME)
        drift[name] = D.code_drift(s)
    out['module'] = {'now': now, 'blob': hashlib.sha256(blob).hexdigest(), 'frozen': frozen, 'drift': drift}
    ck('T1', f'the fixed-plan module is unchanged: sha256 == its blob at {MODULE_REV} == the value frozen in the three '
             f'committed fixed-plan specs; none of them shows code drift', now == out['module']['blob']
       and all(v == now for v in frozen.values()) and not any(drift.values()), out['module'])
    D.write_once_json(os.path.join(out_dir, 't1_real_specs_built.json'),
                      {'note': 'the two T5 specs as built in process by T1 (not frozen; frozen_utc differs from the '
                               'frozen specs)', 'specs': specs})
    return out


# ======================================================================================================================
#  T2 refusals
# ======================================================================================================================
def t2(lat, data_root, out_dir):
    pred_p = os.path.join(data_root, T5.PRED_REL)
    pred = dict(D.load_json(pred_p), source_file_sha256=D.sha256_file(pred_p))
    got = {}
    A = T5.LAUNCHES['A']
    got['module_alone_refuses_3_plans'] = refused(
        F.fixed_spec, phase_id='r', oracle='harness', test_only=False, data_root=data_root, labels=A['labels'],
        reference='x0', flex_price=1.0, tv_in_objective=True, cache_roots=A['cache_roots'], predictions=pred)

    def x0_in_b():
        with T5.plan_count(2):
            F.fixed_spec(phase_id='r', oracle='harness', test_only=False, data_root=data_root,
                         labels=['x0', 'n9_y2030_p1_e4'], reference='x0', flex_price=2.0, tv_in_objective=True,
                         predictions=pred)
    got['x0_added_to_B'] = refused(x0_in_b)
    got['plan_count_0'] = refused(lambda: T5.plan_count(0).__enter__())
    got['plan_count_6'] = refused(lambda: T5.plan_count(6).__enter__())
    restored = F.FIXED_N_PLANS_REAL == 5
    tmp_root = os.path.join(out_dir, 't2_root_with_file')
    os.makedirs(tmp_root)
    with open(os.path.join(tmp_root, 'x.json'), 'w') as h:
        h.write('{}\n')
    got['root_holding_a_file'] = refused(T5.build, 'B', data_root, tmp_root, pred_p)
    saved = copy.deepcopy(T5.LAUNCHES['A']['comparator'])
    try:
        T5.LAUNCHES['A']['comparator'].update(eval_dir=T5.LAUNCHES['B']['comparator']['eval_dir'])
        got['comparator_of_another_level'] = refused(T5.build, 'A', data_root,
                                                     os.path.join(out_dir, 't2_absent_A'), pred_p)
    finally:
        T5.LAUNCHES['A']['comparator'] = saved
    spec = D.load_json(os.path.join(out_dir, 't1_real_specs_built.json'))['specs']['B']
    bad = copy.deepcopy(spec)
    bad['harness']['by_depth']['settled']['cap'] = 299
    got['harness_differs_in_one_settled_field'] = refused(T5.config_equality, bad, data_root, 2.0)
    bad2 = copy.deepcopy(spec)
    bad2['capture_path_checklist'][sorted(bad2['capture_path_checklist'])[0]] = False
    got['capture_checklist_false_item'] = refused(T5.capture_paths, bad2, data_root, 'B')
    ck('T2', 'refusals: the module alone (3 plans, its rule intact); x0 added to Launch B (its settled key is on disk: '
             'the pilot record); plan_count 0 / 6; a root holding a file; a comparator of another level; a harness '
             'differing in one settled field; a capture checklist with a false item',
       all(got.values()) and restored and 'a real fixed-plan launch holds exactly 5 plans, got 3' in
       str(got['module_alone_refuses_3_plans']) and 'already exist on disk' in str(got['x0_added_to_B'])
       and '142a02890a1d630f' in str(got['x0_added_to_B']) or False,
       {k: str(v)[:300] for k, v in got.items()})
    return {k: str(v)[:2000] for k, v in got.items()}


# ======================================================================================================================
#  T3 the queue on stub roots
# ======================================================================================================================
PATTERN_MARK = 't5fill_test_marker_campaign'


def _clean_git(base):
    g = os.path.join(base, 'clean_repo')
    os.makedirs(g)
    subprocess.run(['git', 'init', '-q'], cwd=g, check=True)
    with open(os.path.join(g, 'f.txt'), 'w') as h:
        h.write('a\n')
    subprocess.run(['git', 'add', 'f.txt'], cwd=g, check=True)
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 't'], cwd=g, check=True)
    return g


def _queue_base(out_dir, tag, data_root, lat, knobs_a=None):
    base = os.path.join(out_dir, 't3', tag)
    res = os.path.join(base, 'results')
    os.makedirs(res)
    rcs = []
    for name, flex, labels, kn in (('t5fill_1x_v1', 1.0, T5.LAUNCHES['A']['labels'], knobs_a),
                                   ('t5fill_2x_v1', 2.0, T5.LAUNCHES['B']['labels'], None)):
        tc = FT.stub_tc(base, flex=flex, tv=True, knobs=kn)
        _root, _logs, rc = FT.freeze_fixed(res, name, data_root, labels, labels[0], tc, flex=flex, tv=True,
                                           phase_id=f'q5_{name}')
        rcs.append(rc)
    return base, res, rcs, _clean_git(base)


def run_queue(base, res, data_root, git_check, env_extra=None, args=(), new_session=True):
    env = dict(os.environ)
    env.pop(D.KILL_ENV, None)
    env.update({'S5T_REPO': data_root, 'S5T_PY': sys.executable, 'S5T_RESULTS': res,
                'S5T_PHASE_EXTRA': f'--lock-path {os.path.join(base, "lock")}', 'S5T_GIT_CHECK_DIR': git_check,
                'S5T_LOCK_DIR': os.path.join(base, 'queue_lock.d'),
                'S5T_OVERNIGHT_LOCK_DIR': os.path.join(base, 'overnight_lock.d'),
                'S5T_CAMPAIGN_LOCK': os.path.join(base, 'campaign.lock'), 'S5T_CAMPAIGN_PATTERN': PATTERN_MARK,
                'S5T_NO_CAFFEINATE': '1', D.STUB_DELAY_ENV: '0.1:0.3:t5'})
    env.update(env_extra or {})
    p = subprocess.run(['/bin/bash', os.path.join(CODE_ROOT, QUEUE), *args], capture_output=True, text=True, env=env,
                       cwd=CODE_ROOT, start_new_session=new_session)
    return p.returncode, p.stdout, p.stderr


def _logs(res):
    out = {}
    for name in ('t5fill_1x_v1', 't5fill_2x_v1'):
        r = os.path.join(res, name)
        out[name] = sorted(n for n in os.listdir(r) if n.startswith('launch_') and n.endswith('.log'))
    return out


def _qlogs(res):
    d = os.path.join(res, 's56_overnight_queue_logs')
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def t3(lat, data_root, out_dir):
    os.makedirs(os.path.join(out_dir, 't3'))
    res_all = {}
    b, r, rcs, g = _queue_base(out_dir, 'q1_all', data_root, lat)
    c0, co0, ce0 = run_queue(b, r, data_root, g, args=('--check',))
    ck('T3', 'Q0 --check before the run: exit 0; 2 x "would run" (3 and 1 evaluations, with the disk need); nothing '
             'written (no launch log, no queue log)', rcs == [0, 0] and c0 == 0 and co0.count('would run') == 2
       and '3 evaluation(s); disk need 11 GiB' in co0 and '1 evaluation(s); disk need 5 GiB' in co0
       and all(v == [] for v in _logs(r).values()) and _qlogs(r) == [], {'rcs': rcs, 'out': co0[-1200:], 'err': ce0})
    qrc, qo, qe = run_queue(b, r, data_root, g)
    lines = [x for x in qo.splitlines() if ' step ' in x and ' exit ' in x]
    logs1 = _logs(r)
    ql = _qlogs(r)
    qtext = open(os.path.join(r, 's56_overnight_queue_logs', ql[0])).read() if len(ql) == 1 else ''
    ck('T3', 'Q1 the whole queue: exit 0; one UTC "launch 001 exit 0" line per step (2); disk line before each step; '
             'each root launch_001 stdout + stderr only; one queue log holding the same lines; "queue complete"',
       qrc == 0 and len(lines) == 2 and all(x.split()[0].endswith('Z') and 'launch 001 exit 0' in x for x in lines)
       and qo.count('disk free') == 2 and all(v == ['launch_001_stderr.log', 'launch_001_stdout.log']
                                               for v in logs1.values())
       and len(ql) == 1 and ql[0].startswith('t5fill_queue_') and all(x in qtext for x in lines)
       and 'queue complete: 2/2 steps done' in qo, {'qrc': qrc, 'stdout': qo[-1500:], 'stderr': qe[-800:]})
    qrc2, qo2, _ = run_queue(b, r, data_root, g)
    ck('T3', 'Q1 re-run: exit 0; both steps skipped; no new launch log',
       qrc2 == 0 and qo2.count('skipped') == 2 and _logs(r) == logs1, qo2[-800:])
    c1, co1, _ = run_queue(b, r, data_root, g, args=('--check',))
    ck('T3', 'Q1 --check after: both "done (skip)"', c1 == 0 and co1.count('done (skip)') == 2, co1[-800:])
    res_all['q1'] = {'stdout': qo, 'rerun': qo2, 'check_before': co0, 'check_after': co1}
    # Q2 stop on failure
    zn = next(z for z in D.enumerate_domain(lat) if lat.label(z) == T5.LAUNCHES['A']['labels'][1])
    b, r, rcs, g = _queue_base(out_dir, 'q2_fail', data_root, lat, knobs_a={'not_settled': [list(zn)]})
    qrc, qo, _ = run_queue(b, r, data_root, g)
    lg = _logs(r)
    ck('T3', 'Q2 stop on failure: step 1 exits 5 (a plan not settled) -> the queue exits 5; step 2 not run (no logs)',
       qrc == 5 and 'queue stopped at step 1 (exit 5)' in qo and lg['t5fill_2x_v1'] == [], qo[-800:])
    qrc2, qo2, _ = run_queue(b, r, data_root, g)
    ck('T3', 'Q2 re-run: step 1 terminated not-settled -> the queue stops again (exit 5), nothing run',
       qrc2 == 5 and 'not a success' in qo2 and _logs(r) == lg, qo2[-600:])
    res_all['q2'] = {'stdout': qo}
    # Q3 disk short, refusals
    b, r, rcs, g = _queue_base(out_dir, 'q3_refuse', data_root, lat)
    before = _logs(r)
    qa, oa, _ = run_queue(b, r, data_root, g, env_extra={'S5T_EVAL_GIB': str(10 ** 6)})
    dirty = os.path.join(b, 'dirty_repo')
    os.makedirs(dirty)
    subprocess.run(['git', 'init', '-q'], cwd=dirty, check=True)
    with open(os.path.join(dirty, 'f.txt'), 'w') as h:
        h.write('a\n')
    subprocess.run(['git', 'add', 'f.txt'], cwd=dirty, check=True)
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 't'], cwd=dirty, check=True)
    with open(os.path.join(dirty, 'f.txt'), 'w') as h:
        h.write('b\n')
    qb, ob, _ = run_queue(b, r, data_root, dirty)
    sleeper = subprocess.Popen(['sleep', '120'])
    outs = {}
    try:
        for tag, setup in (('t5_queue_lock', 'queue_lock.d'), ('overnight_lock', 'overnight_lock.d')):
            d = os.path.join(b, setup)
            os.makedirs(d)
            with open(os.path.join(d, 'pid'), 'w') as h:
                h.write(f'{sleeper.pid}\n')
            outs[tag] = run_queue(b, r, data_root, g)
            os.remove(os.path.join(d, 'pid'))
            os.rmdir(d)
        with open(os.path.join(b, 'campaign.lock'), 'w') as h:
            h.write('{"pid": %d, "campaign_id": "test"}' % sleeper.pid)
        outs['campaign_lock'] = run_queue(b, r, data_root, g)
        os.remove(os.path.join(b, 'campaign.lock'))
        marker = subprocess.Popen([sys.executable, '-c', 'import time, sys; time.sleep(120)', PATTERN_MARK])
        try:
            time.sleep(0.5)
            outs['campaign_process'] = run_queue(b, r, data_root, g)
        finally:
            marker.send_signal(signal.SIGTERM)
            marker.wait()
    finally:
        sleeper.send_signal(signal.SIGTERM)
        sleeper.wait()
    ck('T3', 'Q3 free disk short before step 1 -> exit 66, nothing launched; refusals before step 1 (exit 64, nothing '
             'run): a dirty checkout, a live T5 queue lock, a live overnight-queue lock, the harness campaign lock held '
             'by a live pid, a live process matching the campaign pattern',
       qa == 66 and 'free disk' in oa and 'not launched' in oa and qb == 64 and 'not clean' in ob
       and outs['t5_queue_lock'][0] == 64 and 'another T5 queue' in outs['t5_queue_lock'][1]
       and outs['overnight_lock'][0] == 64 and 'overnight queue is running' in outs['overnight_lock'][1]
       and outs['campaign_lock'][0] == 64 and 'campaign lock is held' in outs['campaign_lock'][1]
       and outs['campaign_process'][0] == 64 and PATTERN_MARK in outs['campaign_process'][1]
       and _logs(r) == before, {'disk': oa[-300:], 'dirty': ob[-300:],
                                **{k: v[1][-300:] for k, v in outs.items()}})
    res_all['q3'] = {'disk': oa, 'dirty': ob, **{k: v[1] for k, v in outs.items()}}
    # Q4 kill during step 1, then resume
    b, r, rcs, g = _queue_base(out_dir, 'q4_kill', data_root, lat)
    qrc, qo, _ = run_queue(b, r, data_root, g, env_extra={D.KILL_ENV: 'during_evaluate:1:0.3',
                                                          D.STUB_DELAY_ENV: '1.0:2.0:t5k'})
    lg_k = _logs(r)
    qrc2, qo2, _ = run_queue(b, r, data_root, g)
    lg2 = _logs(r)
    ck('T3', 'Q4 a kill during step 1 (the queue killed with it): the re-run takes the stale queue lock over, resumes '
             'step 1 with invocation 002 (the driver moves the interrupted launch aside), then runs step 2; exit 0',
       qrc == -9 and lg_k['t5fill_1x_v1'] == ['launch_001_stderr.log', 'launch_001_stdout.log']
       and qrc2 == 0 and 'resuming with invocation 002' in qo2 and 'stale queue lock' in qo2
       and lg2['t5fill_1x_v1'] == ['launch_001_stderr.log', 'launch_001_stdout.log', 'launch_002_stderr.log',
                                   'launch_002_stdout.log']
       and lg2['t5fill_2x_v1'] == ['launch_001_stderr.log', 'launch_001_stdout.log']
       and os.path.isdir(os.path.join(r, 't5fill_1x_v1', 'interrupted')),
       {'qrc': qrc, 'qrc2': qrc2, 'stdout2': qo2[-1500:]})
    res_all['q4'] = {'stdout': qo, 'rerun': qo2}
    return res_all


# ======================================================================================================================
#  T4 commands
# ======================================================================================================================
def t4():
    qtxt = open(os.path.join(CODE_ROOT, QUEUE)).read()
    cmds = [f'cd /repo && bash {QUEUE}', f'cd /repo && bash {QUEUE} --check']
    cmds += [F.single_launch_command('/repo', os.path.join(R56, n)) for n in ('t5fill_1x_v1', 't5fill_2x_v1')]
    cmds += [f'{D.CANONICAL_PYTHON} -u {T5.SCRIPT} --launch {L}' for L in ('A', 'B')]
    ck('T4', 'no command line, nor the queue\'s name or contents, carries the harness hazard string',
       all(PT.HAZARD not in c for c in cmds) and PT.HAZARD not in QUEUE and PT.HAZARD not in qtxt
       and PT.HAZARD not in T5.SCRIPT and PT.HAZARD not in SCRIPT, cmds)
    return {'commands': cmds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    ap.add_argument('--tests', default='1,2,3,4')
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
    res = {}
    if '1' in tests or '2' in tests:
        res['T1'] = t1(lat, data_root, out_dir)
    if '2' in tests:
        res['T2'] = t2(lat, data_root, out_dir)
    if '3' in tests:
        res['T3'] = t3(lat, data_root, out_dir)
    if '4' in tests:
        res['T4'] = t4()
    gf = PT.GUARD.verify(0)
    gf5 = T5.GUARD.verify(0)
    ck('guards', 'SolveProfileGuard(permitted=()) verify(0) == [] (the tests\' and the freeze module\'s)', not gf and not gf5,
       [gf, gf5])
    ck('guards', 'pickle load/loads 0', PT.PICKLE_COUNTS == {'load': 0, 'loads': 0}
       and T5.PICKLE_COUNTS == {'load': 0, 'loads': 0}, [PT.PICKLE_COUNTS, T5.PICKLE_COUNTS])
    code = {n: D.sha256_file(os.path.join(CODE_ROOT, n)) for n in (
        SCRIPT, T5.SCRIPT, QUEUE, F.MODULE_NAME, 'p515_s56_fixed_plan_eval.py', 'p515_s56_fixed_plan_resume_check.py',
        'p515_s56_fixed_plan_tests.py', 'p515_s56_phase_tests.py', 'p515_s56_search_driver.py',
        'p515_s56_search_policy.py', 'p516_lattice.py', 'p515_s44_campaign_harness.py', 'p513_solve_profile_guard.py')}
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=data_root, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', *code], cwd=CODE_ROOT, capture_output=True,
                           text=True).stdout
    payload = {'schema': 'p515_s56_t5fill_tests_v1', 'script': SCRIPT, 'started_utc': started,
               'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_s': time.time() - t0,
               'interpreter': sys.executable, 'python': platform.python_version(), 'git_head': head,
               'code_files_dirty_vs_head': dirty, 'instance': inst, 'tests': tests,
               'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) installed by the phase '
                              'tests module before any other repository import, and by the freeze module, verify(0)); '
                              'pickle blocked (0); every module / queue subprocess arms its own guard',
               'values_note': 'T3 objective values are SYNTHETIC (stub children); T1-T2 build real specs in process '
                              'and write no root',
               'results': res, 'guards': {'counts': dict(PT.GUARD.counts), 'verify_0': gf, 'freeze_module_verify_0': gf5,
                                          'pickle': dict(PT.PICKLE_COUNTS)},
               'code_files': code, 'checks': CHECKS,
               'failed_checks': [f"[{c['test']}] {c['check']}" for c in CHECKS if not c['ok']],
               'all_checks_ok': all(c['ok'] for c in CHECKS)}
    sha = D.write_once_json(os.path.join(out_dir, 't5fill_tests.json'), payload)
    files = [f for f in D.files_under(out_dir) if os.path.basename(f) != 't5fill_tests.json']
    D.write_once_json(os.path.join(out_dir, 'manifest_sha256.json'),
                      {'t5fill_tests.json': sha, 'files': {os.path.relpath(f, out_dir): D.sha256_file(f)
                                                           for f in files},
                       'code_files': code, 'note': 'test trees (t2_*, t3/) are scratch roots: hash-recorded only'})
    log(f'checks {sum(c["ok"] for c in CHECKS)}/{len(CHECKS)} ok; wall {time.time() - t0:.0f} s; failed '
        f'{payload["failed_checks"]}')
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
