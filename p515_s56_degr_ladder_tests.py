"""P5.15 S56 D1a -- ZERO-SOLVE TESTS of `p515_s56_degr_ladder` (the degradation-ladder launch through the driver's
pilot path). Every objective value is SYNTHETIC (harness stub children: no model import). Real specs are built in
process only (no root under the repository); stub roots, their locks and their children's files live in a scratch
directory outside the repository.

TESTS
  L1 the real spec in process: two entries (unit_no_ageing, unit_cycling_only) of the reference unit; each entry's
     options = the 2x settled options of the driver's HarnessOracle (staged plan included) + exactly the arm's
     model_variant; keys = the D1a check's keys (keys.json), distinct from each other and from the baseline's; the
     references (unit_i1, x0_i1) located by exact key; one block of 2 (concurrency 2); k_pilot 300; ceiling projection
     <= 4 h; disk need measured; capture checklist all true; predictions slot declared with its schema.
  L2 refusals: a real spec without a predictions slot; a stub spec not test-only; a harness spec test-only.
  L3 the freeze scans on the real entries: 0 collisions in committed specs / launch records (the new root excluded)
     and 0 evaluation_record.json hits.
  L4 stub end to end: CLI --freeze (stub, test-only) into a scratch root; --run with a scratch lock -> exit 0; ONE
     launch, its record holds both labels with the frozen keys, both children exit 0; both children overlapped in time
     (concurrency 2: launch.json start times vs record end times); the harness spec of the launch carries each entry's
     model_variant with the variant label; the manifest holds; re-run -> exit 0, no second launch.
  L5 kill and resume: a stub root run with slow stub children, killed (process group, SIGKILL) while both children
     run; the next --run moves the incomplete launch aside (interrupted/) and runs the block again -> exit 0, launch 1
     complete with both records.
  L6 launch-check refusals (nothing launched): a spec with a tampered code_sha256 (drift) -> exit 2; a spec whose
     frozen projection exceeds the ceiling -> exit 6; a pilot-schema spec without the ladder field -> exit 2.
  L7 the author's command text: attached (no screen / nohup / &), both streams captured, NLP_SOLVER_PATH set, the
     refuse-if-logs-exist guard, --take-over-stale-lock, this module's --run.
Guards: SolveProfileGuard(permitted=()) installed before any repository import, verified 0; every subprocess (the
wrapper CLI) arms its own and exits 1 on a solve.
Usage: <python> -u p515_s56_degr_ladder_tests.py --out-dir <new dir> --scratch <new dir outside the repo>
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 D1a degradation-ladder tests (never solve)').install()

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_degr_ladder as L  # noqa: E402
import p515_s56_degr_ladder_checks as DC  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402

PY = D.CANONICAL_PYTHON
CHECKS = []
NEW_ROOT_REL = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'degr_ladder_2x_v1')
PRED_REL = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'degr_ladder_2x_v1_predictions.json')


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
    return subprocess.run([PY, '-u', L.MODULE_NAME] + args, cwd=REPO, capture_output=True, text=True, env=e, **kw)


def refused(fn):
    try:
        fn()
    except D.Refused as error:
        return str(error)
    return None


def t_real_spec(res):
    import p515_s44_campaign_harness as H
    spec = L.ladder_spec(ladder_id='degr_test_inproc', oracle='harness', test_only=False, data_root=REPO,
                         predictions_path=PRED_REL)
    fl = spec[L.FIELD]
    keys = D.load_json(os.path.join(REPO, L.CHECKS_REL, 'keys.json'))['keys']
    hz, _decl, variants = DC.settled_config(REPO)
    lat = D.build_lattice(REPO)[0]
    z = {lat.label(x): x for x in D.enumerate_domain(lat)}[L.UNIT]
    orc = D.HarnessOracle({'harness': hz, 'oracle': {'kind': 'harness'}, 'search_id': 't', 'arm': 't',
                           'mapping': D.MAPPING_PARAMETERS}, lat, lock_path=None)
    base_opts = orc.entry_options(z, 'settled')
    ents = {e['label']: e for e in spec['entries']}
    ck('L1', 'two entries, labels unit_no_ageing / unit_cycling_only, one block of 2, k_pilot 300',
       list(ents) == ['unit_no_ageing', 'unit_cycling_only'] and spec['blocks'] == [list(ents)]
       and spec['k_pilot'] == 300, {'labels': list(ents), 'blocks': spec['blocks']})
    for arm in L.ARMS:
        e = ents[L.LABELS[arm]]
        diff = sorted(k for k in set(e['options']) | set(base_opts) if e['options'].get(k) != base_opts.get(k))
        ck('L1', f'{arm}: options = the 2x settled options + exactly the model_variant',
           diff == ['model_variant'] and e['options']['model_variant'] == H.validate_model_variant(variants[arm]),
           diff)
        ck('L1', f'{arm}: eval key = the D1a keys.json key', e['eval_key'] == keys[f'{L.UNIT}/{arm}']['eval_key'],
           [e['eval_key'][:16], keys[f'{L.UNIT}/{arm}']['eval_key'][:16]])
    refs = fl['references_not_rerun']
    ck('L1', 'references located by exact key: unit_i1 fe407368..., x0_i1 142a0289...',
       refs[L.UNIT]['eval_key'][:16] == 'fe40736832cfbdba' and refs['x0']['eval_key'][:16] == '142a02890a1d630f',
       {k: v['eval_key'][:16] for k, v in refs.items()})
    ck('L1', 'variant values: no_ageing = case file with ageing off; cycling_only = case file with phi 1.0',
       fl['arms']['no_ageing']['model_variant'] == {'eol_retention_r': 0.8, 'calendar_retention_per_year': 0.985,
                                                    'available_energy_soh_point': 'end', 'ageing_enabled': False}
       and fl['arms']['cycling_only']['model_variant'] == {'eol_retention_r': 0.8, 'calendar_retention_per_year': 1.0,
                                                           'available_energy_soh_point': 'end',
                                                           'ageing_enabled': True}, fl['arms'])
    ck('L1', 'ceiling: frozen projection <= 4 h', fl['ceiling']['projected_wall_h'] <= L.CEILING_H, fl['ceiling'])
    ck('L1', 'disk need measured (> 0) for 2 evaluations', fl['disk']['need_gib'] > 0, fl['disk'])
    ck('L1', 'capture checklist all true', spec['capture_path_checklist']
       and all(spec['capture_path_checklist'].values()), spec['capture_path_checklist'])
    ck('L1', 'predictions slot declared with its schema and validator', fl['predictions_slot']['path'] == PRED_REL
       and 'M' in fl['predictions_slot']['schema']['predictions'], fl['predictions_slot'])
    ck('L1', 'configuration = the 2x settled configuration; the D1a checks recorded',
       spec['configuration'] == hz['by_depth']['settled']['configuration']
       and sorted(fl['d1a_checks']) == ['keys.json', 'models.json'])
    res['real_spec_keys16'] = {e['label']: e['eval_key'][:16] for e in spec['entries']}
    res['real_spec_ladder_field'] = {k: fl[k] for k in ('ceiling', 'disk', 'references_not_rerun', 'arms')}
    return spec


def t_refusals():
    r1 = refused(lambda: L.ladder_spec(ladder_id='x', oracle='harness', test_only=False, data_root=REPO))
    r2 = refused(lambda: L.ladder_spec(ladder_id='x', oracle='stub_children', test_only=False, data_root=REPO))
    r3 = refused(lambda: L.ladder_spec(ladder_id='x', oracle='harness', test_only=True, data_root=REPO,
                                       predictions_path=PRED_REL))
    ck('L2', 'refused: real spec without a predictions slot', r1 and 'predictions slot' in r1, r1)
    ck('L2', 'refused: stub spec not test-only', r2 and 'test-only' in r2, r2)
    ck('L2', 'refused: harness spec test-only', r3 and 'real one' in r3, r3)


def t_scans(spec):
    sc = L.freeze_scans(spec, os.path.join(REPO, NEW_ROOT_REL), REPO)
    ck('L3', 'freeze scans: 0 collisions (new root excluded), 0 disk hits',
       not sc['collisions'] and not sc['disk_key_scan']['hits'],
       {'n_files_scanned': sc['n_files_scanned'], 'collisions': sc['collisions']})


def _freeze_stub(root, ladder_id):
    p = cli(['--freeze', '--root', root, '--ladder-id', ladder_id, '--oracle', 'stub_children', '--test-only'])
    return p


def t_stub_end_to_end(scratch, res):
    root = os.path.join(scratch, 'stub_root_1')
    lock = os.path.join(scratch, 'lock_1.lock')
    p = _freeze_stub(root, 'degr_stub_1')
    ck('L4', 'stub freeze exit 0', p.returncode == 0, p.stdout[-800:] + p.stderr[-800:])
    _sp, sha, spec = D.load_pilot_spec(root)
    p = cli(['--run', '--root', root, '--lock-path', lock], env={D.STUB_DELAY_ENV: '3:4:s1'})
    res['stub_run_stdout_tail'] = p.stdout[-3000:]
    ck('L4', 'stub --run exit 0', p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:])
    idx, complete = D._complete_indices(root)
    ck('L4', 'exactly one complete launch', idx == [1] and complete == [1], [idx, complete])
    ldir, rec_p, man_p = D.launch_paths(root, 1)
    lr = D.load_json(rec_p)
    want = {e['label']: e['eval_key'] for e in spec['entries']}
    got = {r['label']: r['eval_key'] for r in lr['records']}
    ck('L4', 'the launch record holds both labels with the frozen keys; both children exit 0',
       got == want and all(str(r['exit_code']) == '0' for r in lr['records']), lr['records'])
    starts, ends = [], []
    for r in lr['records']:
        ed = os.path.join(root, r['eval_dir'])
        starts.append(D.load_json(os.path.join(ed, 'launch.json'))['started_utc'])
        ends.append(os.path.getmtime(os.path.join(ed, 'evaluation_record.json')))
    st = [datetime.fromisoformat(s).timestamp() for s in starts]
    ck('L4', 'concurrency 2: both children started before either finished', max(st) < min(ends),
       {'starts': starts, 'ends': ends})
    hs = [n for n in os.listdir(ldir) if n.startswith('campaign_spec_')]
    hspec = D.load_json(os.path.join(ldir, hs[0]))
    import p515_s44_campaign_harness as H
    mv = {c['label']: (c.get('model_variant'), c.get('model_variant_label')) for c in hspec['candidates']}
    ck('L4', 'the launch harness spec carries each entry\'s model_variant and the variant label (spec and entry)',
       hspec.get('model_variant_label') == H.MODEL_VARIANT_LABEL
       and all(mv[e['label']] == (e['options']['model_variant'], H.MODEL_VARIANT_LABEL) for e in spec['entries'])
       and hspec['concurrency'] == 2, mv)
    man = D.load_json(man_p)
    ck('L4', 'the manifest holds (every file hash)',
       all(D.sha256_file(os.path.join(root, f)) == h for f, h in man.items()), len(man))
    p = cli(['--run', '--root', root, '--lock-path', lock])
    ck('L4', 're-run: exit 0, no second launch', p.returncode == 0 and D._complete_indices(root) == ([1], [1]),
       p.stdout[-600:])
    res['stub_launch_record'] = {'records': lr['records'], 'wall_s': lr['wall_s']}


def t_kill_resume(scratch, res):
    root = os.path.join(scratch, 'stub_root_2')
    lock = os.path.join(scratch, 'lock_2.lock')
    p = _freeze_stub(root, 'degr_stub_2')
    ck('L5', 'stub freeze exit 0', p.returncode == 0, p.stderr[-600:])
    e = dict(os.environ)
    e.pop('NLP_SOLVER_PATH', None)
    e[D.STUB_DELAY_ENV] = '60:61:s2'
    out = open(os.path.join(scratch, 'kill_run_stdout.log'), 'w')
    err = open(os.path.join(scratch, 'kill_run_stderr.log'), 'w')
    proc = subprocess.Popen([PY, '-u', L.MODULE_NAME, '--run', '--root', root, '--lock-path', lock], cwd=REPO,
                            env=e, stdout=out, stderr=err, start_new_session=True)
    evals = os.path.join(D.launch_paths(root, 1)[0], 'evals')
    t0 = time.time()
    while time.time() - t0 < 120:
        if os.path.isdir(evals) and len([n for n in os.listdir(evals)
                                         if os.path.isfile(os.path.join(evals, n, 'launch.json'))]) == 2:
            break
        time.sleep(0.5)
    both = os.path.isdir(evals) and len(os.listdir(evals)) == 2
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    out.close()
    err.close()
    ck('L5', 'killed while both children ran (process group SIGKILL)', both and proc.returncode != 0,
       {'both_started': both, 'rc': proc.returncode})
    idx, complete = D._complete_indices(root)
    ck('L5', 'after the kill: launch 1 incomplete', idx == [1] and complete == [], [idx, complete])
    if os.path.exists(lock):   # the killed parent's lock: its pid is dead; --take-over-stale-lock moves it aside
        pass
    p = cli(['--run', '--root', root, '--lock-path', lock, '--take-over-stale-lock'], env={D.STUB_DELAY_ENV: '1:2:s3'})
    ck('L5', 'resume: exit 0; launch 1 complete; the killed launch moved aside (interrupted/)',
       p.returncode == 0 and D._complete_indices(root) == ([1], [1])
       and os.path.isdir(os.path.join(root, 'interrupted')), p.stdout[-1200:] + p.stderr[-600:])
    lr = D.load_json(D.launch_paths(root, 1)[1])
    ck('L5', 'resume: both records present with exit 0', len(lr['records']) == 2
       and all(str(r['exit_code']) == '0' for r in lr['records']), lr['records'])
    res['kill_resume'] = {'interrupted': sorted(os.listdir(os.path.join(root, 'interrupted')))}


def _freeze_tampered(root, mutate, ladder_id):
    spec = L.ladder_spec(ladder_id=ladder_id, oracle='stub_children', test_only=True, data_root=REPO)
    mutate(spec)
    return D.pilot_freeze(root, spec)


def t_launch_refusals(scratch, res):
    lock = os.path.join(scratch, 'lock_3.lock')
    r1 = os.path.join(scratch, 'stub_root_drift')
    _freeze_tampered(r1, lambda s: s['code_sha256'].__setitem__(L.MODULE_NAME, '0' * 64), 'degr_stub_drift')
    p = cli(['--run', '--root', r1, '--lock-path', lock])
    ck('L6', 'code drift -> exit 2, nothing launched', p.returncode == 2 and 'code drift' in p.stdout
       and not os.path.isdir(os.path.join(r1, 'launches')), p.stdout[-600:])
    r2 = os.path.join(scratch, 'stub_root_ceiling')
    _freeze_tampered(r2, lambda s: s[L.FIELD]['ceiling'].__setitem__('projected_wall_h', 4.5), 'degr_stub_ceil')
    p = cli(['--run', '--root', r2, '--lock-path', lock])
    ck('L6', 'projection above the ceiling -> exit 6, nothing launched', p.returncode == 6
       and not os.path.isdir(os.path.join(r2, 'launches')), p.stdout[-600:])
    r3 = os.path.join(scratch, 'stub_root_nofield')
    _freeze_tampered(r3, lambda s: s.pop(L.FIELD), 'degr_stub_nofield')
    p = cli(['--run', '--root', r3, '--lock-path', lock])
    ck('L6', 'a pilot-schema spec without the ladder field -> exit 2', p.returncode == 2
       and 'not a degradation-ladder spec' in p.stdout and not os.path.isdir(os.path.join(r3, 'launches')),
       p.stdout[-600:])


def t_command(res):
    cmd = L.single_launch_command(REPO, NEW_ROOT_REL)
    res['author_command'] = cmd
    ck('L7', 'command: attached, both streams captured, NLP_SOLVER_PATH, refuse-if-logs-exist, --take-over-stale-lock',
       all(s in cmd for s in ('> "$R/launch_${n}_stdout.log"', '2> "$R/launch_${n}_stderr.log"',
                              'NLP_SOLVER_PATH=/usr/local/bin/ipopt', 'logs exist: not re-run',
                              '--take-over-stale-lock', f'{L.MODULE_NAME} --run', 'caffeinate -i'))
       and not any(s in cmd for s in ('screen', 'nohup', ' & ', 'disown')), cmd)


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
    res = {'schema': 'p515_s56_degr_ladder_tests_v1', 'started_utc': datetime.now(timezone.utc).isoformat(),
           'git_head': D._git_head(REPO), 'code_sha256': L.code_hashes(), 'scratch': scratch, 'error': None,
           'note': 'SYNTHETIC values (stub children); real specs built in process only'}
    try:
        spec = t_real_spec(res)
        t_refusals()
        t_scans(spec)
        t_stub_end_to_end(scratch, res)
        t_kill_resume(scratch, res)
        t_launch_refusals(scratch, res)
        t_command(res)
    except Exception as error:  # noqa: BLE001 -- recorded
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
    res['guard_verify_0'] = GUARD.verify(0)
    res['checks'] = CHECKS
    res['n_checks'] = len(CHECKS)
    res['n_failed'] = sum(1 for c in CHECKS if not c['ok'])
    res['finished_utc'] = datetime.now(timezone.utc).isoformat()
    with open(os.path.join(out_dir, 'degr_ladder_tests.json'), 'x') as handle:
        GRIO.dump(res, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)
    ok = res['error'] is None and res['n_failed'] == 0 and not res['guard_verify_0']
    log(f"{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks; error {res['error']}; zero solves "
        f"{not res['guard_verify_0']}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())
