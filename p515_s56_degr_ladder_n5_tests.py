"""P5.15 S56 Part C (C2) -- ZERO-SOLVE TESTS of `p515_s56_degr_ladder_n5` (the launch of the selected plan's ageing
entries through the driver's pilot path) and of its queue `s56_partc_queue.sh`. Every objective value is SYNTHETIC
(harness stub children: no model import). The real spec is built in process only (no root under the repository); stub
roots, their locks, the queue's locks and logs live in a scratch directory outside the repository.

TESTS
  N1 the real spec in process: three entries (n5_no_ageing, n5_cycling_only, n5_cycling_only_notv) of n5_y2030_p1_e4;
     each entry's options = the 2x settled options of the driver's HarnessOracle (staged plan included) + exactly the
     model_variant (A, B) or the model_variant and the TV flag False (C); keys = the C2 keys.json keys, distinct from
     each other and from the baseline / no-credit keys; references (baseline 241b04a8, no-credit fc26835384, x0
     142a0289) located by exact key with their record sha256; one block of 3 (concurrency 3); k_pilot 300; ceiling
     projection <= 4 h; disk need measured for 3; capture checklist all true; predictions slot = the committed file with
     its sha256 5576d107..., status at freeze clean and valid; the C2 check outputs recorded (all pass).
  N2 refusals: a real spec without a predictions slot; a real spec with another predictions path; a stub spec not
     test-only; a harness spec test-only; the predictions slot (unit level): a tampered frozen sha256, a missing file.
  N3 the freeze scans on the real entries: 0 collisions in committed specs / launch records (the new root excluded) and
     0 evaluation_record.json hits.
  N4 stub end to end: CLI --freeze (stub, test-only) into a scratch root; --run with a scratch lock -> exit 0; ONE
     launch, its record holds the three labels with the frozen keys, the three children exit 0; the three children
     overlapped in time (concurrency 3); the launch harness spec carries each entry's model_variant with the variant
     label and the TV flag (C False, A / B True), concurrency 3; the manifest holds; re-run -> exit 0, no second launch.
  N5 launch-check refusals (nothing launched): tampered code_sha256 (drift) -> exit 2; projection above the ceiling ->
     exit 6; a pilot-schema spec without the Part C field -> exit 2; the reference-unit ladder wrapper refuses a Part C
     spec (no 'degradation_ladder' field) -> exit 2.
  N6 the queue on stub roots (SPC_* environment): --check before ("would run", nothing written) and after ("done
     (skip)"); the whole queue -> exit 0, one launch, both streams in the root, the queue log, the child exit codes; re-run
     -> skipped; refusals before the step (exit 64, nothing run): a dirty checkout, a live Part C queue lock, a live
     overnight-queue lock, a live T5 queue lock, the harness campaign lock held by a live pid, a live process matching the
     campaign pattern; free disk short -> exit 66, nothing launched; no root -> exit 2.
  N7 kill and resume through the queue: the queue's process group killed (SIGKILL) while the three children run; the
     next queue run takes over the stale queue lock, resumes with invocation 002 (the driver moves the killed launch aside
     into interrupted/) -> exit 0, launch 1 complete with three records.
  N8 the author's command and the queue text: attached (no screen / nohup / disown / background &), both streams
     captured, NLP_SOLVER_PATH set, caffeinate, the wrapper's --run with --take-over-stale-lock; neither the queue's name
     nor its contents carry the harness process-scan hazard string.
Guards: SolveProfileGuard(permitted=()) installed before any repository import, verified 0 (with the imported modules'
guards); every subprocess (wrapper CLI, queue) arms its own and exits 1 on a solve.
Usage: <python> -u p515_s56_degr_ladder_n5_tests.py --out-dir <new dir> --scratch <new dir outside the repo>
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 Part C tests (never solve)').install()

import argparse  # noqa: E402
import copy  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_degr_ladder_n5 as W  # noqa: E402
import p515_s56_degr_ladder_n5_checks as N5C  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402

PY = D.CANONICAL_PYTHON
CHECKS = []
QUEUE = W.QUEUE_SCRIPT
PATTERN_MARK = 'partc_test_marker_campaign'
HAZARD = 'p515_s' + '4'


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(test, name, ok, detail=None):
    CHECKS.append({'test': test, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"PASS" if ok else "FAIL"} [{test}] {name}' + ('' if ok else f' -- {str(detail)[:500]}'))
    return bool(ok)


def cli(args, env=None, **kw):
    e = dict(os.environ)
    e.pop('NLP_SOLVER_PATH', None)
    e.update(env or {})
    return subprocess.run([PY, '-u', W.MODULE_NAME] + args, cwd=REPO, capture_output=True, text=True, env=e, **kw)


def refused(fn):
    try:
        fn()
    except D.Refused as error:
        return str(error)
    return None


# ======================================================================================================================
def t_real_spec(res):
    import p515_s44_campaign_harness as H
    spec = W.n5_spec(ladder_id='n5_test_inproc', oracle='harness', test_only=False, data_root=REPO,
                     predictions_path=W.PREDICTIONS_REL)
    fl = spec[W.FIELD]
    keys = D.load_json(os.path.join(REPO, W.CHECKS_REL, 'keys.json'))['keys']
    hz, _decl, variants, lat, by, orc = N5C.settled_context(REPO)
    base_opts = orc.entry_options(by[N5C.PLAN], 'settled')
    ents = {e['label']: e for e in spec['entries']}
    ck('N1', 'three entries in order, one block of 3, k_pilot 300, concurrency 3',
       list(ents) == list(N5C.ENTRIES) and spec['blocks'] == [list(ents)] and spec['k_pilot'] == 300
       and fl['concurrency'] == 3, {'labels': list(ents), 'blocks': spec['blocks']})
    want_diff = {'n5_no_ageing': ['model_variant'], 'n5_cycling_only': ['model_variant'],
                 'n5_cycling_only_notv': ['model_variant', 's56_terminal_value_in_objective']}
    for lab, d in N5C.ENTRIES.items():
        e = ents[lab]
        diff = sorted(k for k in set(e['options']) | set(base_opts) if e['options'].get(k) != base_opts.get(k))
        ck('N1', f'{lab}: options = the 2x settled options + {want_diff[lab]}; variant {d["variant"]}; TV {d["tv"]}',
           diff == want_diff[lab] and e['options']['model_variant'] == H.validate_model_variant(variants[d['variant']])
           and e['options'][H.S56_TV_IN_OBJECTIVE_KEY] is d['tv'], diff)
        ck('N1', f'{lab}: eval key = the C2 keys.json key', e['eval_key'] == keys[lab]['eval_key'],
           [e['eval_key'][:16], keys[lab]['eval_key'][:16]])
    refs = fl['references_not_rerun']
    ck('N1', 'references located by exact key: baseline 241b04a8, no-credit fc26835384, x0 142a0289; each with its '
             'record sha256', {k: v['eval_key'][:16] for k, v in refs.items()}
       == {'baseline': '241b04a8d9d43881', 'notv': 'fc26835384f0c04b', 'x0': '142a02890a1d630f'}
       and all(len(v['record_sha256']) == 64 for v in refs.values()), {k: v['eval_key'][:16] for k, v in refs.items()})
    ck('N1', 'five keys distinct (A, B, C, baseline, no-credit)',
       len({e['eval_key'] for e in spec['entries']} | {refs['baseline']['eval_key'], refs['notv']['eval_key']}) == 5)
    ck('N1', 'variants: no_ageing = case file with ageing off; cycling_only = case file with phi 1.0',
       fl['entries']['n5_no_ageing']['model_variant'] == {'eol_retention_r': 0.8, 'calendar_retention_per_year': 0.985,
                                                          'available_energy_soh_point': 'end', 'ageing_enabled': False}
       and fl['entries']['n5_cycling_only']['model_variant'] == fl['entries']['n5_cycling_only_notv']['model_variant']
       == {'eol_retention_r': 0.8, 'calendar_retention_per_year': 1.0, 'available_energy_soh_point': 'end',
           'ageing_enabled': True}, fl['entries'])
    ck('N1', 'ceiling: frozen projection <= 4 h', fl['ceiling']['projected_wall_h'] <= W.CEILING_H, fl['ceiling'])
    ck('N1', 'disk need measured (> 0) for 3 evaluations', fl['disk']['need_gib'] > 0 and fl['disk']['n_evaluations']
       == 3, fl['disk'])
    ck('N1', 'memory: 3.29 GiB per slot (the phase rule) at concurrency 3', spec['memory_per_slot_gib'] == 3.29)
    ck('N1', 'capture checklist all true', spec['capture_path_checklist']
       and all(spec['capture_path_checklist'].values()), spec['capture_path_checklist'])
    st = fl['predictions_slot']['status_at_freeze']
    ck('N1', 'predictions slot: the committed file, sha256 5576d107..., committed clean, valid',
       fl['predictions_slot']['path'] == W.PREDICTIONS_REL and fl['predictions_slot']['sha256'] == W.PREDICTIONS_SHA256
       and st['sha256'] == W.PREDICTIONS_SHA256 and st['committed'] and st['clean'] and st['valid']
       and not st['problems'], st)
    ck('N1', 'configuration = the 2x settled configuration; the C2 check outputs recorded (3, all pass)',
       spec['configuration'] == hz['by_depth']['settled']['configuration']
       and sorted(fl['c2_checks']) == sorted(W.CHECK_OUTPUTS))
    res['real_spec_keys16'] = {e['label']: e['eval_key'][:16] for e in spec['entries']}
    res['real_spec_field'] = {k: fl[k] for k in ('ceiling', 'disk', 'references_not_rerun', 'entries')}
    return spec


def t_refusals(spec):
    r1 = refused(lambda: W.n5_spec(ladder_id='x', oracle='harness', test_only=False, data_root=REPO))
    r2 = refused(lambda: W.n5_spec(ladder_id='x', oracle='harness', test_only=False, data_root=REPO,
                                   predictions_path='data/SRP1/Results/P515S56/degr_ladder_2x_v1_predictions.json'))
    r3 = refused(lambda: W.n5_spec(ladder_id='x', oracle='stub_children', test_only=False, data_root=REPO))
    r4 = refused(lambda: W.n5_spec(ladder_id='x', oracle='harness', test_only=True, data_root=REPO,
                                   predictions_path=W.PREDICTIONS_REL))
    ck('N2', 'refused: real spec without a predictions slot', r1 and 'predictions slot' in r1, r1)
    ck('N2', 'refused: real spec with another predictions path', r2 and 'predictions slot is' in r2, r2)
    ck('N2', 'refused: stub spec not test-only', r3 and 'test-only' in r3, r3)
    ck('N2', 'refused: harness spec test-only', r4 and 'real one' in r4, r4)
    s1 = copy.deepcopy(spec)
    s1[W.FIELD]['predictions_slot']['sha256'] = '0' * 64
    r5 = refused(lambda: W.predictions_status(s1, REPO, require=True))
    s2 = copy.deepcopy(spec)
    s2[W.FIELD]['predictions_slot']['path'] = 'data/SRP1/Results/P515S56/no_such_predictions.json'
    r6 = refused(lambda: W.predictions_status(s2, REPO, require=True))
    ok = W.predictions_status(spec, REPO, require=True)
    rep = W.predictions_status(s1, REPO, require=False)
    ck('N2', 'predictions slot: a tampered frozen sha256 refused; a missing file refused; the real slot passes; '
             '--preflight-only form reports without refusing',
       r5 and 'predictions sha256' in r5 and r6 and 'does not exist' in r6 and not ok['problems']
       and rep['problems'], [r5, r6, ok['problems'], rep['problems']])


def t_scans(spec):
    sc = W.freeze_scans(spec, os.path.join(REPO, W.ROOT_REL), REPO)
    ck('N3', 'freeze scans: 0 collisions (new root excluded), 0 disk hits',
       not sc['collisions'] and not sc['disk_key_scan']['hits'],
       {'n_files_scanned': sc['n_files_scanned'], 'collisions': sc['collisions']})


def _freeze_stub(root, ladder_id):
    return cli(['--freeze', '--root', root, '--ladder-id', ladder_id, '--oracle', 'stub_children', '--test-only'])


def _check_launch(test, root, spec, res_key, res):
    import p515_s44_campaign_harness as H
    ldir, rec_p, man_p = D.launch_paths(root, 1)
    lr = D.load_json(rec_p)
    want = {e['label']: e['eval_key'] for e in spec['entries']}
    got = {r['label']: r['eval_key'] for r in lr['records']}
    ck(test, 'the launch record holds the three labels with the frozen keys; the three children exit 0',
       got == want and all(str(r['exit_code']) == '0' for r in lr['records']), lr['records'])
    starts, ends = [], []
    for r in lr['records']:
        ed = os.path.join(root, r['eval_dir'])
        starts.append(D.load_json(os.path.join(ed, 'launch.json'))['started_utc'])
        ends.append(os.path.getmtime(os.path.join(ed, 'evaluation_record.json')))
    st = [datetime.fromisoformat(s).timestamp() for s in starts]
    ck(test, 'concurrency 3: the three children started before any finished', max(st) < min(ends),
       {'starts': starts, 'ends': ends})
    hs = [n for n in os.listdir(ldir) if n.startswith('campaign_spec_')]
    hspec = D.load_json(os.path.join(ldir, hs[0]))
    mv = {c['label']: (c.get('model_variant'), c.get('model_variant_label'), c.get(H.S56_TV_IN_OBJECTIVE_KEY))
          for c in hspec['candidates']}
    ck(test, 'the launch harness spec carries each entry\'s model_variant + label and TV flag; concurrency 3',
       hspec.get('model_variant_label') == H.MODEL_VARIANT_LABEL and hspec['concurrency'] == 3
       and all(mv[e['label']] == (e['options']['model_variant'], H.MODEL_VARIANT_LABEL, e['tv_in_objective'])
               for e in spec['entries']) and mv['n5_cycling_only_notv'][2] is False, mv)
    man = D.load_json(man_p)
    ck(test, 'the manifest holds (every file hash)',
       all(D.sha256_file(os.path.join(root, f)) == h for f, h in man.items()), len(man))
    res[res_key] = {'records': lr['records'], 'wall_s': lr['wall_s']}


def t_stub_end_to_end(scratch, res):
    root = os.path.join(scratch, 'stub_root_1')
    lock = os.path.join(scratch, 'lock_1.lock')
    p = _freeze_stub(root, 'n5_stub_1')
    ck('N4', 'stub freeze exit 0', p.returncode == 0, p.stdout[-800:] + p.stderr[-800:])
    _sp, _sha, spec = D.load_pilot_spec(root)
    p = cli(['--run', '--root', root, '--lock-path', lock], env={D.STUB_DELAY_ENV: '3:4:s1'})
    res['stub_run_stdout_tail'] = p.stdout[-3000:]
    ck('N4', 'stub --run exit 0', p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:])
    ck('N4', 'exactly one complete launch', D._complete_indices(root) == ([1], [1]), D._complete_indices(root))
    _check_launch('N4', root, spec, 'stub_launch_record', res)
    p = cli(['--run', '--root', root, '--lock-path', lock])
    ck('N4', 're-run: exit 0, no second launch', p.returncode == 0 and D._complete_indices(root) == ([1], [1]),
       p.stdout[-600:])


def _freeze_tampered(root, mutate, ladder_id):
    spec = W.n5_spec(ladder_id=ladder_id, oracle='stub_children', test_only=True, data_root=REPO)
    mutate(spec)
    return D.pilot_freeze(root, spec)


def t_launch_refusals(scratch):
    lock = os.path.join(scratch, 'lock_3.lock')
    r1 = os.path.join(scratch, 'stub_root_drift')
    _freeze_tampered(r1, lambda s: s['code_sha256'].__setitem__(W.MODULE_NAME, '0' * 64), 'n5_stub_drift')
    p = cli(['--run', '--root', r1, '--lock-path', lock])
    ck('N5', 'code drift -> exit 2, nothing launched', p.returncode == 2 and 'code drift' in p.stdout
       and not os.path.isdir(os.path.join(r1, 'launches')), p.stdout[-600:])
    r2 = os.path.join(scratch, 'stub_root_ceiling')
    _freeze_tampered(r2, lambda s: s[W.FIELD]['ceiling'].__setitem__('projected_wall_h', 4.5), 'n5_stub_ceil')
    p = cli(['--run', '--root', r2, '--lock-path', lock])
    ck('N5', 'projection above the ceiling -> exit 6, nothing launched', p.returncode == 6
       and not os.path.isdir(os.path.join(r2, 'launches')), p.stdout[-600:])
    r3 = os.path.join(scratch, 'stub_root_nofield')
    _freeze_tampered(r3, lambda s: s.pop(W.FIELD), 'n5_stub_nofield')
    p = cli(['--run', '--root', r3, '--lock-path', lock])
    ck('N5', 'a pilot-schema spec without the Part C field -> exit 2', p.returncode == 2
       and 'not a Part C spec' in p.stdout and not os.path.isdir(os.path.join(r3, 'launches')), p.stdout[-600:])
    r4 = os.path.join(scratch, 'stub_root_for_old_wrapper')
    _freeze_tampered(r4, lambda s: None, 'n5_stub_old')
    e = dict(os.environ)
    e.pop('NLP_SOLVER_PATH', None)
    p = subprocess.run([PY, '-u', 'p515_s56_degr_ladder.py', '--run', '--root', r4, '--lock-path', lock], cwd=REPO,
                       capture_output=True, text=True, env=e)
    ck('N5', 'the reference-unit ladder wrapper refuses a Part C spec -> exit 2, nothing launched',
       p.returncode == 2 and 'not a degradation-ladder spec' in p.stdout
       and not os.path.isdir(os.path.join(r4, 'launches')), p.stdout[-600:])


# ---- the queue ------------------------------------------------------------------------------------------------------
def _clean_git(base):
    g = os.path.join(base, 'clean_repo')
    os.makedirs(g)
    subprocess.run(['git', 'init', '-q'], cwd=g, check=True)
    with open(os.path.join(g, 'f.txt'), 'w') as h:
        h.write('a\n')
    subprocess.run(['git', 'add', 'f.txt'], cwd=g, check=True)
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 't'], cwd=g, check=True)
    return g


def _queue_base(scratch, tag, freeze=True):
    base = os.path.join(scratch, 'queue', tag)
    res = os.path.join(base, 'results')
    os.makedirs(res)
    if freeze:
        p = _freeze_stub(os.path.join(res, 'stub_partc'), f'q_{tag}')
        if p.returncode != 0:
            raise RuntimeError(f'stub freeze failed: {p.stdout[-600:]} {p.stderr[-600:]}')
    return base, res, _clean_git(base)


def run_queue(base, res, git_check, env_extra=None, args=(), popen=False):
    env = dict(os.environ)
    env.pop('NLP_SOLVER_PATH', None)
    env.update({'SPC_REPO': REPO, 'SPC_PY': PY, 'SPC_RESULTS': res, 'SPC_ROOT_NAME': 'stub_partc',
                'SPC_RUN_EXTRA': f'--lock-path {os.path.join(base, "lock")}', 'SPC_GIT_CHECK_DIR': git_check,
                'SPC_LOCK_DIR': os.path.join(base, 'queue_lock.d'),
                'SPC_OVERNIGHT_LOCK_DIR': os.path.join(base, 'overnight_lock.d'),
                'SPC_T5_LOCK_DIR': os.path.join(base, 't5_lock.d'),
                'SPC_CAMPAIGN_LOCK': os.path.join(base, 'campaign.lock'), 'SPC_CAMPAIGN_PATTERN': PATTERN_MARK,
                'SPC_NO_CAFFEINATE': '1', D.STUB_DELAY_ENV: '0.5:1.0:pc'})
    env.update(env_extra or {})
    cmd = ['/bin/bash', os.path.join(REPO, QUEUE), *args]
    if popen:
        out = open(os.path.join(base, 'killed_queue_stdout.log'), 'w')
        err = open(os.path.join(base, 'killed_queue_stderr.log'), 'w')
        return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=err, start_new_session=True), out, err
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=REPO, start_new_session=True)
    return p.returncode, p.stdout, p.stderr


def _logs(res):
    r = os.path.join(res, 'stub_partc')
    return sorted(n for n in os.listdir(r) if n.startswith('launch_') and n.endswith('.log')) if os.path.isdir(r) else []


def _qlogs(res):
    d = os.path.join(res, 's56_overnight_queue_logs')
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def t_queue(scratch, res):
    out = {}
    b, r, g = _queue_base(scratch, 'q1_all')
    c0, co0, ce0 = run_queue(b, r, g, args=('--check',))
    ck('N6', 'Q0 --check before the run: exit 0; "would run" (3 evaluations at concurrency 3, disk need 11 GiB); '
             'nothing written', c0 == 0 and 'would run' in co0 and '3 evaluation(s) at concurrency 3; disk need 11 GiB'
       in co0 and _logs(r) == [] and _qlogs(r) == [], {'out': co0[-1200:], 'err': ce0})
    qrc, qo, qe = run_queue(b, r, g)
    ql = _qlogs(r)
    qtext = open(os.path.join(r, 's56_overnight_queue_logs', ql[0])).read() if len(ql) == 1 else ''
    ck('N6', 'Q1 the whole queue: exit 0; "launch 001 exit 0"; disk line; launch_001 stdout + stderr only in the root; '
             'one queue log holding the lines; child exit codes 0; "queue complete"',
       qrc == 0 and 'launch 001 exit 0' in qo and 'disk free' in qo
       and _logs(r) == ['launch_001_stderr.log', 'launch_001_stdout.log'] and len(ql) == 1
       and ql[0].startswith('partc_queue_') and 'launch 001 exit 0' in qtext
       and 'n5_no_ageing=0 n5_cycling_only=0 n5_cycling_only_notv=0' in qo and 'queue complete: 1/1' in qo,
       {'qrc': qrc, 'stdout': qo[-1500:], 'stderr': qe[-800:]})
    _sp, _sha, spec = D.load_pilot_spec(os.path.join(r, 'stub_partc'))
    _check_launch('N6', os.path.join(r, 'stub_partc'), spec, 'queue_launch_record', res)
    qrc2, qo2, _ = run_queue(b, r, g)
    ck('N6', 'Q1 re-run: exit 0; skipped; no new launch log', qrc2 == 0 and 'skipped' in qo2
       and _logs(r) == ['launch_001_stderr.log', 'launch_001_stdout.log'], qo2[-800:])
    c1, co1, _ = run_queue(b, r, g, args=('--check',))
    ck('N6', 'Q1 --check after: "done (skip)"', c1 == 0 and 'done (skip)' in co1, co1[-800:])
    out['q1'] = {'stdout': qo, 'rerun': qo2, 'check_before': co0, 'check_after': co1}
    # refusals
    b, r, g = _queue_base(scratch, 'q3_refuse')
    qa, oa, _ = run_queue(b, r, g, env_extra={'SPC_EVAL_GIB': str(10 ** 6)})
    dirty = os.path.join(b, 'dirty_repo')
    os.makedirs(dirty)
    subprocess.run(['git', 'init', '-q'], cwd=dirty, check=True)
    with open(os.path.join(dirty, 'f.txt'), 'w') as h:
        h.write('a\n')
    subprocess.run(['git', 'add', 'f.txt'], cwd=dirty, check=True)
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 't'], cwd=dirty, check=True)
    with open(os.path.join(dirty, 'f.txt'), 'w') as h:
        h.write('b\n')
    qb, ob, _ = run_queue(b, r, dirty)
    sleeper = subprocess.Popen(['sleep', '120'])
    outs = {}
    try:
        for tag, setup in (('partc_queue_lock', 'queue_lock.d'), ('overnight_lock', 'overnight_lock.d'),
                           ('t5_lock', 't5_lock.d')):
            d = os.path.join(b, setup)
            os.makedirs(d)
            with open(os.path.join(d, 'pid'), 'w') as h:
                h.write(f'{sleeper.pid}\n')
            outs[tag] = run_queue(b, r, g)
            os.remove(os.path.join(d, 'pid'))
            os.rmdir(d)
        with open(os.path.join(b, 'campaign.lock'), 'w') as h:
            h.write('{"pid": %d, "campaign_id": "test"}' % sleeper.pid)
        outs['campaign_lock'] = run_queue(b, r, g)
        os.remove(os.path.join(b, 'campaign.lock'))
        marker = subprocess.Popen([sys.executable, '-c', 'import time, sys; time.sleep(120)', PATTERN_MARK])
        try:
            time.sleep(0.5)
            outs['campaign_process'] = run_queue(b, r, g)
        finally:
            marker.send_signal(signal.SIGTERM)
            marker.wait()
    finally:
        sleeper.send_signal(signal.SIGTERM)
        sleeper.wait()
    b2, r2, g2 = _queue_base(scratch, 'q3_noroot', freeze=False)
    qn, on, _ = run_queue(b2, r2, g2)
    ck('N6', 'Q3 free disk short -> exit 66, nothing launched; refusals before the step (exit 64, nothing run): a dirty '
             'checkout, a live Part C queue lock, a live overnight-queue lock, a live T5 queue lock, the harness '
             'campaign lock held by a live pid, a live process matching the campaign pattern; no root -> exit 2',
       qa == 66 and 'free disk' in oa and 'not launched' in oa and qb == 64 and 'not clean' in ob
       and outs['partc_queue_lock'][0] == 64 and 'another Part C queue' in outs['partc_queue_lock'][1]
       and outs['overnight_lock'][0] == 64 and 'a queue is running' in outs['overnight_lock'][1]
       and outs['t5_lock'][0] == 64 and 'a queue is running' in outs['t5_lock'][1]
       and outs['campaign_lock'][0] == 64 and 'campaign lock is held' in outs['campaign_lock'][1]
       and outs['campaign_process'][0] == 64 and PATTERN_MARK in outs['campaign_process'][1]
       and _logs(r) == [] and qn == 2 and 'no root' in on,
       {'disk': oa[-300:], 'dirty': ob[-300:], 'noroot': on[-300:], **{k: v[1][-300:] for k, v in outs.items()}})
    out['q3'] = {'disk': oa, 'dirty': ob, 'noroot': on, **{k: v[1] for k, v in outs.items()}}
    res['queue'] = out


def t_kill_resume(scratch, res):
    b, r, g = _queue_base(scratch, 'q4_kill')
    root = os.path.join(r, 'stub_partc')
    proc, o, e = run_queue(b, r, g, env_extra={D.STUB_DELAY_ENV: '60:61:k1'}, popen=True)
    evals = os.path.join(D.launch_paths(root, 1)[0], 'evals')
    t0 = time.time()
    while time.time() - t0 < 120:
        if os.path.isdir(evals) and len([n for n in os.listdir(evals)
                                         if os.path.isfile(os.path.join(evals, n, 'launch.json'))]) == 3:
            break
        time.sleep(0.5)
    three = os.path.isdir(evals) and len(os.listdir(evals)) == 3
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    o.close()
    e.close()
    ck('N7', 'the queue\'s process group killed while the three children ran', three and proc.returncode != 0,
       {'three_started': three, 'rc': proc.returncode})
    ck('N7', 'after the kill: launch 1 incomplete; launch_001 logs exist; the queue lock left behind (stale)',
       D._complete_indices(root) == ([1], []) and _logs(r) == ['launch_001_stderr.log', 'launch_001_stdout.log']
       and os.path.isdir(os.path.join(b, 'queue_lock.d')), [D._complete_indices(root), _logs(r)])
    qrc, qo, qe = run_queue(b, r, g, env_extra={D.STUB_DELAY_ENV: '0.5:1.0:k2'})
    ck('N7', 'resume: the stale queue lock taken over; invocation 002; exit 0; launch 1 complete; the killed launch '
             'moved aside (interrupted/)',
       qrc == 0 and 'stale queue lock' in qo and 'resuming with invocation 002' in qo and 'launch 002 exit 0' in qo
       and D._complete_indices(root) == ([1], [1]) and os.path.isdir(os.path.join(root, 'interrupted')),
       {'stdout': qo[-1500:], 'stderr': qe[-600:]})
    lr = D.load_json(D.launch_paths(root, 1)[1])
    ck('N7', 'resume: three records with exit 0', len(lr['records']) == 3
       and all(str(x['exit_code']) == '0' for x in lr['records']), lr['records'])
    res['kill_resume'] = {'interrupted': sorted(os.listdir(os.path.join(root, 'interrupted'))), 'stdout': qo}


def t_command(res):
    cmd = f'cd {REPO} && bash {QUEUE}'
    res['author_command'] = cmd
    text = open(os.path.join(REPO, QUEUE)).read()
    run_line = [x for x in text.splitlines() if x.lstrip().startswith('"$PY" -u "$WRAPPER" --run')]
    ck('N8', 'command: attached (no screen / nohup / disown / &); the queue runs the wrapper\'s --run with '
             '--take-over-stale-lock, stdout and stderr captured, NLP_SOLVER_PATH exported, under caffeinate -i',
       not any(s in cmd for s in ('screen', 'nohup', ' & ', 'disown')) and len(run_line) == 1
       and '> "$root/launch_${n}_stdout.log" 2> "$root/launch_${n}_stderr.log"' in run_line[0]
       and '--take-over-stale-lock' in run_line[0] and not run_line[0].rstrip().endswith('&')
       and 'export NLP_SOLVER_PATH=/usr/local/bin/ipopt' in text and 'exec caffeinate -i /bin/bash' in text
       and 'nohup' not in text and 'screen -' not in text and 'disown' not in text, {'cmd': cmd, 'run': run_line})
    ck('N8', 'neither the queue\'s name nor its contents nor the command carry the harness hazard string',
       HAZARD not in QUEUE and HAZARD not in text and HAZARD not in cmd)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--scratch', required=True)
    args = ap.parse_args(argv)
    out_dir = os.path.join(REPO, args.out_dir)
    scratch = os.path.abspath(args.scratch)
    if os.path.exists(out_dir) or os.path.exists(scratch) or scratch.startswith(REPO + os.sep):
        log('REFUSED: --out-dir / --scratch must be new; scratch outside the repository')
        return 2
    os.makedirs(out_dir)
    os.makedirs(scratch)
    res = {'schema': 'p515_s56_degr_ladder_n5_tests_v1', 'started_utc': datetime.now(timezone.utc).isoformat(),
           'git_head': D._git_head(REPO), 'code_sha256': W.code_hashes(), 'scratch': scratch, 'error': None,
           'note': 'SYNTHETIC values (stub children); the real spec built in process only'}
    try:
        spec = t_real_spec(res)
        t_refusals(spec)
        t_scans(spec)
        t_stub_end_to_end(scratch, res)
        t_launch_refusals(scratch)
        t_queue(scratch, res)
        t_kill_resume(scratch, res)
        t_command(res)
    except Exception as error:  # noqa: BLE001 -- recorded
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
    fails = list(GUARD.verify(0)) + list(N5C.GUARD.verify(0)) + list(N5C.DC.GUARD.verify(0))
    res['guard_verify_0'] = fails
    res['checks'] = CHECKS
    res['n_checks'] = len(CHECKS)
    res['n_failed'] = sum(1 for c in CHECKS if not c['ok'])
    res['finished_utc'] = datetime.now(timezone.utc).isoformat()
    with open(os.path.join(out_dir, 'degr_ladder_n5_tests.json'), 'x') as handle:
        GRIO.dump(res, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)
    ok = res['error'] is None and res['n_failed'] == 0 and not fails
    log(f"{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks; error {res['error']}; zero solves "
        f"{not fails}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())
