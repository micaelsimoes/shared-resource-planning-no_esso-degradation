"""P5.15 S56 1x SETTLED CONFIRMATION -- ZERO-SOLVE TESTS of the confirmation-only phase mode (TASKS.md "Order (author,
2026-11-26, on report (ii))" step 6a; engineering build: a script with pass/fail checks). Every objective value in C1-C5
and C8 is SYNTHETIC (crafted summaries, the landscape or stub children); C6 and C7 build REAL specs in process and write
no root.

Guards: the phase tests' module (`p515_s56_phase_tests`, imported FIRST) installs SolveProfileGuard(permitted=()) before
any other repository import and blocks pickle load/loads; this script reuses its guard, its fixtures (stub harness
configuration, landscapes, the freeze / run helpers) and verifies the guard at 0 at the end. Every driver subprocess
arms its own guard (`p515_s56_search_driver.main`).

TESTS
  C1 pure units: `confirm_step` (refuses without the reference's settled record; refuses when a plan's settled record
     is present; one settled block of exactly the plans in order; terminates 'confirmation_complete' / '..._not_all_
     settled' -> exit 0 / 5; refuses an undelivered block); `confirm_terminal_report` on crafted summaries (dF_set at -R,
     +R and inside; the class = P.classify_settled, the dF band; offset and pair offset signs and values; V_pair ==
     P.v_pair; the exit-view check bitwise: equal, one ulp in F, read_cycle + 1).
  C2 stub end to end: a stub 1x phase (the predecessor, 1x flags) run to exit 0; 5 screen plans without a settled record
     chosen from it; the confirmation frozen through the CLI with it as cache root; the zero-solve resume/dry check (the
     first action = ONE settled block of exactly the 5, x0's settled and exit records served from the cache); the run
     by the author's single-launch command (exact text, scratch lock): one launch, exit 0, x0 not launched; state ==
     the in-process confirmation; re-issued: refuses to re-run (logs exist) and a bare --phase-run exits 0 with no new
     launch; the evaluation script on the stub root (exit 0; 5 rows; every prediction evaluated) and its write-once
     --out refusal.
  C3 kill and resume of the one launch at every transition (after_lock, after_launch_dir, during_evaluate,
     after_evaluate, after_launch_record, after_manifest, after_state_view, after_results): state and results state
     byte-equal to C2's; killed evaluations uncounted; stale lock taken over.
  C4 review and recording: a plan not settled -> exit 5 'confirmation_not_all_settled', the evaluation exits 5 (P-c);
     an exit-view mismatch (one ulp in F) is recorded (equal False), the confirmation completes (exit 0).
  C5 refusals (exit 2, nothing written): a plan with a settled record in the cache root; a cache root without x0's
     settled record (a predecessor stopped at its x0 exit); a cache root not terminated; another harness configuration;
     a plan's settled key found by the disk scan; --confirm-label without --confirm-only; --confirm-only with a
     continuation flag; two cache roots; a synthetic oracle; duplicate / unknown labels, x0 as a plan, more than 5; at
     LAUNCH: the cache root gained a launch after the freeze; the ceiling: a test ceiling below the settled projection
     -> exit 6, nothing launched.
  C6 the REAL confirmation spec built in process (harness oracle; no root written): the harness configuration equals
     phase1x_ev_v1's (feb487b7) field for field; R, e_EV, K_EV equal; the reference x0's settled key is the 1x launch-7
     record's, its exit key launch 1's; the 5 plans in the declared order, each with its 1x exit record and no settled
     record; the cache index = 26 records, none ignored; the cache-root audit ok (26/26 tracked keys indexed); the disk
     scan finds none of the 5 settled keys; the freeze collision scan with the cache root declared: 0 collisions; without
     it: collisions (the report (ii) finding); the capture checklist; P-a..P-d embedded; ceiling 4 h; refusals of the
     real path (4 plans; price level 2.0).
  C7 identity (T17 type): the driver at PRE_CONFIRM_REV (the commit before this build) and the working tree build the
     REAL 1x spec (the feb487b7 declaration), the REAL 2x spec as v2 and as v3, a stub and a synthetic spec equal in
     every field except frozen_utc, code_sha256 and git_head; the working-tree 1x build equals the COMMITTED
     phase_spec_feb487b7.json except those and collision_scan; non-vacuous (the driver files differ).
  C8 the author's commands for the real root (single launch, check) carry no harness hazard string.

Launch (attached, both streams captured):
  python -u p515_s56_phase1x_confirm_tests.py --out <new dir> > <dir>_stdout.log 2> <dir>_stderr.log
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
import math  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
CHECKS = []
PRE_CONFIRM_REV = '0b725f3f'   # the commit before this build: the identity of C7 compares against it
REAL_ROOT_REL = os.path.join(D.RESULTS_PARENT_REL, 'phase1x_ev_confirm_v1')
CACHE_ROOT_REL = os.path.join(D.RESULTS_PARENT_REL, 'phase1x_ev_v1')
PRED_REL = os.path.join(D.RESULTS_PARENT_REL, 'phase1x_ev_confirm_v1_predictions.json')
REAL_LABELS = ('n9_y2030_p0.25_e0.5', 'n5_y2030_p0.25_e0.5', 'n7_y2030_p0.25_e0.5', 'n5_y2030_p0.25_e1',
               'n9_y2030_p0.25_e1')
EVAL_SCRIPT = 'p515_s56_phase1x_confirm_eval.py'
PHASE_ID_STUB = 'ph_confirm_stub'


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


# ======================================================================================================================
#  C1 pure units
# ======================================================================================================================
def _unit_spec(lat, plans):
    x0 = lat.x0()
    return {'phase_id': 'u', 'arm': 'ev_1x', 'policy': {'R': P.R_EUR, 'e_ev': 17494.0, 'k_ev': 300},
            'phase': {'confirmation_only': {
                'reference': {'name': 'x0', 'label': lat.label(x0), 'z': list(x0)},
                'plans': [{'label': lat.label(z), 'z': list(z)} for z in plans]}}}


def _set(F, S=100.0, PR=0.0, G=0.0, A=0.0, gates=True, status='settled', view=None):
    out = {'depth': 'settled', 'status': status, 'F': F, 'V': {'S': S, 'PR': PR, 'G': G, 'A': A}, 'gates_pass': gates}
    if view is not None:
        out['exit_view'] = view
    return out


def _ex(F, bar=1000.0, rc=85):
    return {'depth': 'exit', 'status': 'certified', 'F': F, 'bar': bar, 'read_cycle': rc}


def c1(lat):
    R = P.R_EUR
    zs = [lat.with_pair(lat.x0(), n, 2030, 1, 1) for n in (5, 7, 9)]
    spec = _unit_spec(lat, zs)
    st0 = D.confirm_initial_state(spec)
    x0 = tuple(lat.x0())
    S, E = 'settled', 'exit'
    base = {(x0, S): _set(665e6), (x0, E): _ex(665e6 - 10000.0)}
    r_noref = refused(D.confirm_step, state=st0, records={(x0, E): base[(x0, E)]})
    r_pre = refused(D.confirm_step, state=st0, records={**base, (tuple(zs[1]), S): _set(1.0)})
    st1, a1 = D.confirm_step(st0, base)
    ck('C1', 'confirm_step: refuses without the reference settled record; refuses when a plan settled record is '
             'present; else ONE settled block of exactly the plans in order (purpose settled_confirmation)',
       r_noref and r_pre and a1['kind'] == 'evaluate' and a1['depth'] == S and a1['zs'] == [list(z) for z in zs]
       and a1['purpose'] == 'settled_confirmation' and st1['pending'] is not None and len(st1['evaluated']) == 3,
       {'noref': r_noref, 'pre': r_pre, 'action': a1})
    r_und = refused(D.confirm_step, state=st1, records={**base, (tuple(zs[0]), S): _set(1.0)})
    full = {**base, **{(tuple(z), S): _set(665e6 + 1.0) for z in zs}}
    st2, a2 = D.confirm_step(st1, full)
    ns = {**full, (tuple(zs[2]), S): _set(665e6, status='not_settled')}
    st3, a3 = D.confirm_step(st1, ns)
    st4, a4 = D.confirm_step(st2, full)
    ck('C1', 'after the block: confirmation_complete (exit 0) / confirmation_not_all_settled (exit 5); an undelivered '
             'block refused; a terminated state stays terminated',
       r_und and a2['kind'] == 'terminated' and a2['termination']['reason'] == 'confirmation_complete'
       and D._phase_code(st2) == D.EXIT_TERMINATED and a3['termination']['reason'] == 'confirmation_not_all_settled'
       and D._phase_code(st3) == D.EXIT_REVIEW and a4 == a2 and P.canonical_json(st4) == P.canonical_json(st2),
       {'und': r_und, 'a2': a2, 'a3': a3})
    # the report on crafted summaries: x0 offset +10,000; plans at dF_set -R, +R, +R/2
    fx = 665e6
    rec = {(x0, S): _set(fx, S=50.0, PR=100.0, G=1.0, A=200.0), (x0, E): _ex(fx - 10000.0, bar=13215.0)}
    want = []
    for z, dset, dexit in zip(zs, (-R, R, R / 2), (30000.0, 35935.2, -5000.0)):
        xe = _ex(fx - 10000.0 + dexit, bar=12000.0, rc=84)
        rec[(tuple(z), E)] = xe
        rec[(tuple(z), S)] = _set(fx + dset, S=60.0, PR=140.0, G=2.0, A=245.0,
                                  view={'status': 'certified', 'F': xe['F'], 'bar': xe['bar'], 'read_cycle': 84})
        want.append((dset, dexit))
    rec[(tuple(zs[1]), S)]['exit_view']['F'] = math.nextafter(rec[(tuple(zs[1]), E)]['F'], math.inf)
    rec[(tuple(zs[2]), S)]['exit_view']['read_cycle'] = 85
    before = {k: v for k, v in rec.items() if k[1] == E or k == (x0, S)}   # the cache: no plan settled yet
    st_t, _a = D.confirm_step(D.confirm_step(st0, before)[0], rec)
    rep = D.confirm_terminal_report(spec, st_t, rec)
    rows = rep['rows']
    vp = P.v_pair(rec[(tuple(zs[0]), S)]['V'], rec[(x0, S)]['V'])
    ok_vals = all(abs(r['dF_set'] - d) < 1e-6 and abs(r['dF_exit'] - e) < 1e-6
                  and abs(r['pair_offset'] - (d - e)) < 1e-6 and abs(r['offset'] - (r['F_set'] - r['F_exit'])) < 1e-9
                  for r, (d, e) in zip(rows, want))
    ck('C1', 'report: dF_set, dF_exit, offset = F_set - F_exit, pair offset = dF_set - dF_exit = offset(x) - offset(x0) '
             '(x0 offset +10,000); V_pair == P.v_pair',
       ok_vals and abs(rep['reference']['offset'] - 10000.0) < 1e-9 and rows[0]['V_pair'] == vp
       and all(abs(r['pair_offset'] - (r['offset'] - rep['reference']['offset'])) < 1e-6 for r in rows),
       [(r['dF_set'], r['dF_exit'], r['offset'], r['pair_offset']) for r in rows])
    ck('C1', 'report classes: dF_set = -R -> improver (P.classify_settled and band); +R -> worse; +R/2 -> unresolved / '
             'indistinguishable_within_R; the summary counts', [r['class_settled'] for r in rows] ==
       ['improver', 'worse', 'unresolved'] and [r['class_dF_band'] for r in rows] ==
       ['improver', 'worse', 'indistinguishable_within_R'] and rep['summary']['n_dF_set_le_minus_R'] == 1
       and rep['summary']['n_pair_offset_positive'] == 1 and rep['summary']['classes_dF_band'] ==
       {'improver': 1, 'indistinguishable_within_R': 1, 'worse': 1},
       [(r['class_settled'], r['class_dF_band']) for r in rows])
    ck('C1', 'report exit-view check bitwise: equal; one ulp in F -> differs [F]; read_cycle + 1 -> differs '
             '[read_cycle]', [r['exit_view_check']['differing'] for r in rows] == [[], ['F'], ['read_cycle']]
       and rep['summary']['n_exit_view_equal'] == 1, [r['exit_view_check']['differing'] for r in rows])
    return {'n_rows': len(rows)}


# ======================================================================================================================
#  stub fixtures
# ======================================================================================================================
def stub_tc_1x(cf):
    tc = copy.deepcopy(cf['exit_move'])
    tc['k_ev'] = 400
    tc['harness'] = PT.stub_harness_config()
    tc['ceiling_h'] = 1000.0
    return tc


def conf_tc(scan_root, **extra):
    tc = {'harness': PT.stub_harness_config(), 'k_ev': 400, 'ceiling_h': 1000.0, 'disk_scan_root': scan_root}
    tc.update(extra)
    return tc


def freeze_confirm(base, tag, data_root, cache_root, labels, tc, phase_id=PHASE_ID_STUB, extra=()):
    root = os.path.join(base, tag)
    logs = os.path.join(base, f'{tag}_logs')
    os.makedirs(logs)
    tcp = os.path.join(base, f'{tag}_test_config.json')
    D.write_once_json(tcp, tc)
    argv = ['--phase-freeze', '--confirm-only', '--root', root, '--phase-id', phase_id, '--oracle', 'stub_children',
            '--test-only', '--phase-test-config', tcp, '--phase-flex', '1.0', '--cache-root', cache_root]
    for v in labels:
        argv += ['--confirm-label', v]
    rc = PT.drv(argv + list(extra), data_root, os.path.join(logs, 'freeze'))
    return root, logs, rc


def stub_predictions(base):
    p = os.path.join(base, 'stub_predictions.json')
    real = D.load_json(os.path.join(CODE_ROOT, PRED_REL))
    D.write_once_json(p, {'predictions': real['predictions'], 'projection': real['projection'],
                          'note': 'TEST: the real statements and thresholds, evaluated on SYNTHETIC stub values'})
    return p


def run_eval(root, out, data_root, pred_path):
    p = subprocess.run([sys.executable, '-u', os.path.join(CODE_ROOT, EVAL_SCRIPT), '--root', root, '--out', out,
                        '--data-root', data_root, '--predictions', pred_path], capture_output=True, text=True,
                       cwd=CODE_ROOT)
    with open(out + '_stdout.log', 'w') as h:
        h.write(p.stdout)
    with open(out + '_stderr.log', 'w') as h:
        h.write(p.stderr)
    res = D.load_json(os.path.join(out, 'confirm_eval.json')) if os.path.isfile(os.path.join(out, 'confirm_eval.json')) \
        else None
    return p.returncode, res


def dry_first_action(root, data_root, lat):
    """The zero-solve resume / dry check: the driver's own cache, replay and step on the frozen root."""
    _sp, sha, spec = D.load_phase_spec(root)
    orc = D.make_oracle(spec, lat, None)
    D.verify_confirm_cache_at_launch(spec, orc, lat, data_root)
    cache = D.phase_cache(spec, orc, data_root, lat)
    state, records, chain, _s = D.phase_replay(root, spec, sha, lat, D.LatticeEnv(lat), orc, cache)
    st, action = D._phase_stepper(spec)(state, records, D.LatticeEnv(lat))
    return spec, cache, chain, action


# ======================================================================================================================
#  C2 stub end to end
# ======================================================================================================================
def c2(lat, data_root, out_dir, cf):
    base = os.path.join(out_dir, 'c2')
    os.makedirs(base)
    pred_root, plogs, rc0 = PT.freeze(base, 'pred1x', data_root, stub_tc_1x(cf), oracle='stub_children',
                                      phase_id='ph_pred1x', extra=PT.FLAG_1X)
    rc, codes = PT.run_phase(pred_root, data_root, os.path.join(base, 'pred_lock'), plogs,
                             env_extra={D.STUB_DELAY_ENV: '0.05:0.2:c2'})
    ck('C2', 'the stub 1x predecessor (the cache root): freeze 0, run to exit 0', rc0 == 0 and rc == 0,
       {'rc0': rc0, 'rc': rc, 'n': len(codes)})
    recs = {(tuple(r['z']), r['depth']) for lr in PT.launch_records(pred_root) for r in lr['records']}
    spec_p = D.load_phase_spec(pred_root)[2]
    screen = [tuple(r['z']) for r in spec_p['phase']['screen']]
    pick = [z for z in screen if (z, 'exit') in recs and (z, 'settled') not in recs][:5]
    with_settled = [z for z in screen if (z, 'settled') in recs]
    x0 = tuple(lat.x0())
    ck('C2', 'the predecessor holds x0 at both depths, 5 screen plans with an exit and no settled record, and a screen '
             'plan with a settled record (for C5)', (x0, 'settled') in recs and (x0, 'exit') in recs and len(pick) == 5
       and with_settled, {'pick': [lat.label(z) for z in pick], 'with_settled': [lat.label(z) for z in with_settled]})
    labels = [lat.label(z) for z in pick]
    root, logs, rcf = freeze_confirm(base, 'confirm', data_root, pred_root, labels, conf_tc(pred_root))
    spec = D.load_phase_spec(root)[2] if rcf == 0 else {}
    co = (spec.get('phase') or {}).get('confirmation_only') or {}
    src = (spec.get('cache_sources') or [{}])[0]
    ck('C2', 'confirmation freeze through the CLI: exit 0; one cache source (kind confirmation_cache_root, the '
             'predecessor, every launch record indexed, none ignored); the 5 plans in order; the reference x0 with its '
             'settled and exit cache dirs; disk scan 0 hits; collision scan clean; ceiling 1000 (test)',
       rcf == 0 and src.get('kind') == 'confirmation_cache_root' and len(src['entries']) == len(recs)
       and not src['ignored'] and [p['label'] for p in co['plans']] == labels
       and co['reference']['settled_cache_eval_dir'] and co['reference']['exit_cache_eval_dir']
       and not co['disk_key_scan']['hits'] and not spec['collision_scan']['collisions']
       and spec['phase']['ceiling']['ceiling_h'] == 1000.0, {'rcf': rcf})
    # the zero-solve resume / dry check before the run
    _spec, cache, chain, action = dry_first_action(root, data_root, lat)
    ck('C2', 'resume/dry check before the run: empty chain; the first action = ONE settled block of exactly the 5 '
             '(declared order); x0 settled and exit served from the cache (cache_record); no plan settled in the cache',
       chain == [] and action['kind'] == 'evaluate' and action['depth'] == 'settled'
       and action['zs'] == [list(z) for z in pick] and cache[(x0, 'settled')].get('served_as') == 'cache_record'
       and cache[(x0, 'exit')].get('served_as') == 'cache_record'
       and not any((z, 'settled') in cache for z in pick), action)
    # the author's single-launch command, exact text (scratch lock)
    lock = os.path.join(base, 'lock')
    rel = os.path.relpath(root, data_root)
    cmd = D.phase_single_launch_command(data_root, rel, n=1, python=sys.executable, extra_args=f' --lock-path {lock}')
    env = dict(os.environ)
    env.pop(D.KILL_ENV, None)
    env[D.STUB_DELAY_ENV] = '0.2:0.6:c2'
    p = subprocess.run(['zsh', '-c', cmd], capture_output=True, text=True, env=env)
    p2 = subprocess.run(['zsh', '-c', cmd], capture_output=True, text=True, env=env)
    lrs = PT.launch_records(root)
    f = PT.final(root)
    ref_state, _rec = D.phase_in_process(D.load_phase_spec(root)[2], lat)
    errlog = os.path.join(root, 'launch_001_stderr.log')
    ck('C2', 'the author\'s single-launch command: prints "launch 001 exit 0"; ONE launch (settled, exactly the 5, x0 '
             'not launched); stderr log empty; final state == results state == the in-process confirmation; re-issued: '
             '"logs exist: not re-run"',
       'launch 001 exit 0' in p.stdout and len(lrs) == 1 and lrs[0]['action']['zs'] == [list(z) for z in pick]
       and lrs[0]['action']['depth'] == 'settled' and len(lrs[0]['records']) == 5
       and list(x0) not in lrs[0]['action']['zs'] and os.path.getsize(errlog) == 0
       and f['state'] == P.canonical_json(ref_state) == f['results_state'] and 'not re-run' in p2.stdout,
       {'stdout': p.stdout[-300:], 'stdout2': p2.stdout[-200:], 'n_launches': len(lrs)})
    rc3 = PT.drv(['--phase-run', '--root', root, '--lock-path', lock], data_root, os.path.join(logs, 'reissue'))
    rep = (f['results'] or {}).get('report') or {}
    ck('C2', 'a bare --phase-run on the finished confirmation: exit 0, no new launch; the results report holds 5 rows, '
             'the reference served from the cache, termination confirmation_complete',
       rc3 == 0 and len(PT.launch_records(root)) == 1 and len(rep.get('rows') or []) == 5
       and rep['reference']['served_as_settled'] == 'cache_record'
       and rep['termination']['reason'] == 'confirmation_complete', {'rc3': rc3})
    pred_path = stub_predictions(base)
    erc, ev = run_eval(root, os.path.join(base, 'eval'), data_root, pred_path)
    ck('C2', 'the evaluation script on the stub root: exit 0; every check ok; 5 table rows; P-a..P-d and the projection '
             'evaluated; values marked SYNTHETIC', erc == 0 and ev and ev['all_checks_ok'] and len(ev['table']) == 5
       and set(ev['verdicts']) == {'P-a', 'P-b', 'P-c', 'P-d', 'projection'} and ev['values_note'],
       {'erc': erc, 'failed': (ev or {}).get('failed_checks')})
    erc2, _ev2 = run_eval(root, os.path.join(base, 'eval'), data_root, pred_path)
    ck('C2', 'the evaluation refuses an existing --out (exit 2, write-once)', erc2 == 2, erc2)
    return {'pred_root': pred_root, 'root': root, 'labels': labels, 'pick': [list(z) for z in pick],
            'with_settled': [lat.label(z) for z in with_settled], 'pred_path': pred_path, 'command': cmd,
            'eval_verdicts': (ev or {}).get('verdicts')}


# ======================================================================================================================
#  C3 kill and resume
# ======================================================================================================================
def c3(lat, data_root, out_dir, ref):
    base = os.path.join(out_dir, 'c3')
    os.makedirs(base)
    ref_f = PT.final(ref['root'])
    rows = []
    for k, tgt in enumerate(D.KILL_TRANSITIONS):
        root, logs, rcf = freeze_confirm(base, f'kill_{k:02d}_{tgt}', data_root, ref['pred_root'], ref['labels'],
                                         conf_tc(ref['pred_root']))
        rc, codes = PT.run_phase(root, data_root, os.path.join(base, f'lock_{k:02d}'), logs, kill=(tgt, 1, 0.3),
                                 env_extra={D.STUB_DELAY_ENV: '1.0:2.0:c3'})
        f = PT.final(root)
        idir = os.path.join(root, 'interrupted')
        irecs = [D.load_json(os.path.join(idir, n)) for n in sorted(os.listdir(idir))
                 if n.endswith('.json')] if os.path.isdir(idir) else []
        stale = os.path.isdir(os.path.join(root, 'stale_locks'))
        same = f['state'] == ref_f['state'] and f['results_state'] == ref_f['results_state'] and f['n_launches'] == 1
        rows.append({'transition': tgt, 'freeze': rcf, 'exit': rc, 'codes': codes, 'same': same,
                     'interrupted_records': len(irecs),
                     'killed_evaluations': sum(len(r['killed_evaluations']) for r in irecs), 'stale': stale})
        ck('C3', f'kill at {tgt} + resume: state and results byte-equal to the uninterrupted confirmation; killed '
                 f'evaluations uncounted; stale lock taken over; one launch in the chain',
           rcf == 0 and rc == 0 and -9 in codes and same and stale
           and all(not e['counted'] for r in irecs for e in r['killed_evaluations']), rows[-1])
    return {'targets': rows}


# ======================================================================================================================
#  C4 review and recording
# ======================================================================================================================
def c4(lat, data_root, out_dir, ref):
    base = os.path.join(out_dir, 'c4')
    os.makedirs(base)
    z2 = ref['pick'][1]
    root, logs, rcf = freeze_confirm(base, 'not_settled', data_root, ref['pred_root'], ref['labels'],
                                     conf_tc(ref['pred_root'], extra_knobs={'not_settled': [z2]}))
    rc, codes = PT.run_phase(root, data_root, os.path.join(base, 'lock_a'), logs,
                             env_extra={D.STUB_DELAY_ENV: '0.1:0.3:c4'})
    f = PT.final(root)
    term = ((f['results'] or {}).get('report') or {}).get('termination') or {}
    erc, ev = run_eval(root, os.path.join(base, 'eval_not_settled'), data_root, ref['pred_path'])
    ck('C4', 'a plan not settled: the confirmation exits 5 (confirmation_not_all_settled, its status named); the '
             'evaluation exits 5 (P-c not held, every check ok)',
       rcf == 0 and rc == D.EXIT_REVIEW and term.get('reason') == 'confirmation_not_all_settled'
       and term['detail']['settled_status'][lat.label(tuple(z2))] == 'not_settled' and erc == 5 and ev
       and ev['all_checks_ok'] and ev['verdicts']['P-c']['held'] is False, {'rc': rc, 'term': term, 'erc': erc})
    z3 = ref['pick'][2]
    root2, logs2, rcf2 = freeze_confirm(base, 'view_mismatch', data_root, ref['pred_root'], ref['labels'],
                                        conf_tc(ref['pred_root'], extra_knobs={'exit_view_mismatch': [[z3, 'F']]}))
    rc2, _codes2 = PT.run_phase(root2, data_root, os.path.join(base, 'lock_b'), logs2,
                                env_extra={D.STUB_DELAY_ENV: '0.1:0.3:c4'})
    rows = (((PT.final(root2)['results'] or {}).get('report') or {}).get('rows')) or []
    evc = {r['label']: (r['exit_view_check'] or {}).get('differing') for r in rows}
    ck('C4', 'an exit-view mismatch (one ulp in F) is recorded per plan (differing [F]); the others equal; the '
             'confirmation completes (exit 0)', rcf2 == 0 and rc2 == 0 and evc.get(lat.label(tuple(z3))) == ['F']
       and all(v == [] for k, v in evc.items() if k != lat.label(tuple(z3))), {'rc2': rc2, 'evc': evc})
    return {'not_settled': {'rc': rc, 'eval': erc}, 'view_mismatch': evc}


# ======================================================================================================================
#  C5 refusals
# ======================================================================================================================
def c5(lat, data_root, out_dir, cf, ref):
    base = os.path.join(out_dir, 'c5')
    os.makedirs(base)
    res = {}
    # (a) a plan with a settled record in the cache root
    lab_a = list(ref['labels'][:4]) + [ref['with_settled'][0]]
    ra, la, rca = freeze_confirm(base, 'plan_settled_present', data_root, ref['pred_root'], lab_a,
                                 conf_tc(ref['pred_root']))
    msg_a = open(os.path.join(la, 'freeze_stdout.log')).read()
    res['plan_settled_present'] = rca
    ck('C5', 'a plan with a settled record in the cache root: freeze refused (exit 2), root not created, named',
       rca == 2 and not os.path.exists(ra) and 'settled record already exists' in msg_a, msg_a[-400:])
    # (b) a cache root without x0's settled record: a 1x predecessor stopped at x0's exit (uncertified)
    tcb = PT.with_knobs(stub_tc_1x(cf), exit_uncertified=[list(lat.x0())])
    pb, plb, rcb0 = PT.freeze(base, 'pred_x0_uncert', data_root, tcb, oracle='stub_children', phase_id='ph_pred_b',
                              extra=PT.FLAG_1X)
    rcb1, _c = PT.run_phase(pb, data_root, os.path.join(base, 'lock_pb'), plb)
    rb, lb, rcb = freeze_confirm(base, 'no_x0_settled', data_root, pb, ref['labels'], conf_tc(pb))
    msg_b = open(os.path.join(lb, 'freeze_stdout.log')).read()
    res['no_x0_settled'] = [rcb0, rcb1, rcb]
    ck('C5', 'a cache root without x0\'s settled record (a predecessor stopped at its x0 exit, exit 5): freeze refused '
             '(exit 2), nothing written, named', rcb0 == 0 and rcb1 == D.EXIT_REVIEW and rcb == 2
       and not os.path.exists(rb) and 'the reference x0 has no settled record' in msg_b, msg_b[-400:])
    # (c) a cache root not terminated (a copy without its results manifest)
    pc = os.path.join(base, 'pred_unterminated')
    shutil.copytree(ref['pred_root'], pc)
    os.remove(os.path.join(pc, D.PHASE_RESULTS_MANIFEST))
    rc_, lc, rcc = freeze_confirm(base, 'unterminated', data_root, pc, ref['labels'], conf_tc(pc))
    res['unterminated'] = rcc
    ck('C5', 'a cache root not terminated: freeze refused (exit 2), nothing written',
       rcc == 2 and not os.path.exists(rc_) and 'not terminated' in open(os.path.join(lc, 'freeze_stdout.log')).read())
    # (d) another harness configuration
    tcd = conf_tc(ref['pred_root'])
    tcd['harness']['by_depth']['exit']['cap'] = 450
    rd, ld, rcd = freeze_confirm(base, 'other_harness', data_root, ref['pred_root'], ref['labels'], tcd)
    res['other_harness'] = rcd
    ck('C5', 'another harness configuration than the cache root\'s: freeze refused (exit 2), nothing written',
       rcd == 2 and not os.path.exists(rd) and 'harness configuration differs' in
       open(os.path.join(ld, 'freeze_stdout.log')).read())
    # (e) the disk scan finds a plan's settled key
    probe = D.load_phase_spec(ref['root'])[2]
    key = probe['phase']['confirmation_only']['plans'][0]['settled_eval_key']
    scan = os.path.join(base, 'scan_root')
    os.makedirs(os.path.join(scan, 'x', 'evals', 'planted'))
    D.write_once_json(os.path.join(scan, 'x', 'evals', 'planted', 'evaluation_record.json'), {'eval_key': key})
    re_, le, rce = freeze_confirm(base, 'disk_hit', data_root, ref['pred_root'], ref['labels'], conf_tc(scan))
    res['disk_hit'] = rce
    ck('C5', 'a plan\'s settled key found by the disk scan: freeze refused (exit 2), nothing written',
       rce == 2 and not os.path.exists(re_) and 'already exist on disk' in
       open(os.path.join(le, 'freeze_stdout.log')).read())
    # (f) CLI flag refusals
    logs = os.path.join(base, 'cli_logs')
    os.makedirs(logs)
    r1 = PT.drv(['--phase-freeze', '--root', os.path.join(base, 'cli1'), '--phase-id', 'x', '--oracle', 'stub_children',
                 '--test-only', '--confirm-label', ref['labels'][0]], data_root, os.path.join(logs, 'label_only'))
    rf, _lf, r2 = freeze_confirm(base, 'cli_cont', data_root, ref['pred_root'], ref['labels'],
                                 conf_tc(ref['pred_root']), extra=('--continuation-of', f"{ref['pred_root']}@abcdef12"))
    res['cli'] = [r1, r2]
    ck('C5', '--confirm-label without --confirm-only, and --confirm-only with --continuation-of: exit 2, nothing '
             'written', r1 == 2 and r2 == 2 and not os.path.exists(os.path.join(base, 'cli1'))
       and not os.path.exists(rf), [r1, r2])
    # (g) in-process refusals of confirm_spec
    kw = dict(phase_id='r', oracle='stub_children', test_only=True, data_root=data_root,
              test_config=conf_tc(ref['pred_root']), flex_price=1.0)
    x0l = lat.label(lat.x0())
    cases = {
        'two_cache_roots': dict(kw, labels=ref['labels'], cache_roots=[ref['pred_root'], ref['pred_root']]),
        'no_cache_root': dict(kw, labels=ref['labels'], cache_roots=[]),
        'synthetic_oracle': dict(kw, oracle='synthetic', labels=ref['labels'], cache_roots=[ref['pred_root']]),
        'stub_not_test_only': dict(kw, test_only=False, labels=ref['labels'], cache_roots=[ref['pred_root']]),
        'duplicate_labels': dict(kw, labels=[ref['labels'][0]] * 2, cache_roots=[ref['pred_root']]),
        'unknown_label': dict(kw, labels=['n4_y2030_p0.25_e1'], cache_roots=[ref['pred_root']]),
        'x0_as_plan': dict(kw, labels=[x0l], cache_roots=[ref['pred_root']]),
        'six_plans': dict(kw, labels=list(ref['labels']) + [ref['with_settled'][0]], cache_roots=[ref['pred_root']]),
    }
    got = {k: refused(D.confirm_spec, **v) for k, v in cases.items()}
    res['in_process'] = got
    ck('C5', 'confirm_spec refuses: two / no cache roots, a synthetic oracle, a stub spec not test-only, duplicate / '
             'unknown labels, x0 as a plan, 6 plans', all(got.values()), got)
    # (h) at launch: the cache root gained a launch after the freeze
    ph = os.path.join(base, 'pred_grows')
    shutil.copytree(ref['pred_root'], ph)
    rh, lh, rch0 = freeze_confirm(base, 'cache_grows', data_root, ph, ref['labels'], conf_tc(ph))
    os.makedirs(D.launch_paths(ph, len(D._complete_indices(ph)[1]) + 1)[0])
    before = sorted(D.files_under(rh))
    rch = PT.drv(['--phase-run', '--root', rh, '--lock-path', os.path.join(base, 'lock_h')], data_root,
                 os.path.join(lh, 'run'))
    msg_h = open(os.path.join(lh, 'run_stdout.log')).read()
    res['cache_grows'] = [rch0, rch]
    ck('C5', 'at launch: the cache root gained a launch after the freeze -> --phase-run refused (exit 2), nothing '
             'written', rch0 == 0 and rch == 2 and sorted(D.files_under(rh)) == before
       and 'confirmation cache root' in msg_h, msg_h[-400:])
    # (i) the ceiling: a test ceiling below the frozen settled projection
    ri, li, rci0 = freeze_confirm(base, 'ceiling', data_root, ref['pred_root'], ref['labels'],
                                  conf_tc(ref['pred_root'], ceiling_h=1.0))
    rci = PT.drv(['--phase-run', '--root', ri, '--lock-path', os.path.join(base, 'lock_i')], data_root,
                 os.path.join(li, 'run'))
    cdir = os.path.join(ri, 'ceiling')
    stops = sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []
    res['ceiling'] = [rci0, rci, stops]
    ck('C5', 'a ceiling below the settled projection (test 1 h vs 3.09 h): exit 6, a ceiling-stop record, nothing '
             'launched', rci0 == 0 and rci == D.EXIT_CEILING and stops == ['ceiling_stop_001.json']
       and not os.path.isdir(os.path.join(ri, 'launches')), res['ceiling'])
    return res


# ======================================================================================================================
#  C6 the REAL confirmation spec (in process; no root written)
# ======================================================================================================================
def c6(lat, data_root, out_dir):
    pp = os.path.join(data_root, PRED_REL)
    pred = dict(D.load_json(pp), source_file_sha256=D.sha256_file(pp))
    t0 = time.time()
    spec = D.confirm_spec(phase_id='s56phase1x_ev_confirm_v1', oracle='harness', test_only=False, data_root=data_root,
                          labels=list(REAL_LABELS), cache_roots=[CACHE_ROOT_REL], predictions=pred)
    wall = time.time() - t0
    s1 = D.load_json(os.path.join(data_root, CACHE_ROOT_REL, 'phase_spec_feb487b7.json'))
    co = spec['phase']['confirmation_only']
    src = spec['cache_sources'][0]
    lr7 = D.load_json(D.launch_paths(os.path.join(data_root, CACHE_ROOT_REL), 7)[1])
    lr1 = D.load_json(D.launch_paths(os.path.join(data_root, CACHE_ROOT_REL), 1)[1])
    x0_set = next(r for r in lr7['records'] if r['z'] == list(lat.x0()))
    ck('C6', 'real spec: harness configuration == phase1x_ev_v1 (feb487b7) field for field; R, e_EV, K_EV equal; arm '
             'ev_1x; flex 1.0 at both depths; ceiling 4 h; projection the phase\'s settled block (kappa psi t_300)',
       P.canonical_json(spec['harness']) == P.canonical_json(s1['harness'])
       and all(spec['policy'][k] == s1['policy'][k] for k in ('R', 'e_ev', 'k_ev')) and spec['arm'] == 'ev_1x'
       and D.phase_flex_of(spec) == 1.0 and spec['phase']['ceiling']['ceiling_h'] == 4.0
       and spec['phase']['ceiling']['projection_h'] == s1['phase']['ceiling']['projection_h'],
       {'wall_s': wall, 'projection_h': spec['phase']['ceiling']['projection_h']})
    ck('C6', 'real spec: the reference x0\'s settled key = the 1x launch-7 record\'s (served, never re-run), its exit '
             'key = launch 1\'s', co['reference']['settled_eval_key'] == x0_set['eval_key']
       and co['reference']['exit_eval_key'] == lr1['records'][0]['eval_key']
       and co['reference']['settled_cache_eval_dir'].endswith(x0_set['eval_dir']),
       co['reference'])
    exit_dirs = {tuple(r['z']): r['eval_dir'] for n in range(2, 6)
                 for r in D.load_json(D.launch_paths(os.path.join(data_root, CACHE_ROOT_REL), n)[1])['records']}
    ck('C6', 'real spec: the 5 plans in the declared order, each with its 1x exit record (screen launches 2-5) and no '
             'settled record in the index', [p['label'] for p in co['plans']] == list(REAL_LABELS)
       and all(p['exit_cache_eval_dir'].endswith(exit_dirs[tuple(p['z'])]) for p in co['plans'])
       and not any((tuple(p['z']), 'settled') in {(tuple(e['z']), e['depth']) for e in src['entries']}
                   for p in co['plans']), [(p['label'], p['settled_eval_key'][:16]) for p in co['plans']])
    ck('C6', 'real spec: the cache index = the 26 records of the 7 launches, none ignored; terminated phase_complete; '
             'the cache-root audit ok (26 tracked keys, all indexed, no plan settled key); disk scan 0 hits',
       len(src['entries']) == 26 and not src['ignored'] and src['cache_phase']['termination'] == 'phase_complete'
       and src['cache_phase']['n_launches'] == 7 and spec['cache_root_key_audit']['ok']
       and spec['cache_root_key_audit']['n_indexed_found'] == 26 and not co['disk_key_scan']['hits']
       and co['disk_key_scan']['n_evaluation_records_scanned'] > 0,
       {'audit': spec['cache_root_key_audit'], 'disk': {k: v for k, v in co['disk_key_scan'].items()
                                                        if k != 'keys16'}})
    own = os.path.join(data_root, REAL_ROOT_REL)
    scan = D.freeze_collision_scan(spec, lat, own, data_root)
    oracle = D.HarnessOracle(spec, lat, lock_path=None)
    keys = {oracle.eval_key(z, d) for z in D.enumerate_domain(lat) for d in P.DEPTHS}
    raw = D.collision_scan(D.committed_spec_files(data_root), keys, own)
    ck('C6', 'real spec: the freeze collision scan with phase1x_ev_v1 declared: 0 collisions; without it: collisions '
             '(report (ii) found 7 launch records alone)', scan['collisions'] == [] and scan['n_excluded_cache_roots']
       > 0 and len(raw['collisions']) > 0,
       {'declared': scan, 'undeclared_n': len(raw['collisions']),
        'undeclared_files': [c['file'] for c in raw['collisions']]})
    ck('C6', 'real spec: capture checklist all true; predictions P-a..P-d embedded with their source sha256',
       all(spec['capture_path_checklist'].values()) and set(D.CONFIRM_PREDICTION_IDS) <=
       set(spec['predictions_recorded_before_run']['predictions'])
       and spec['predictions_recorded_before_run']['source_file_sha256'] == D.sha256_file(pp),
       sorted(k for k, v in spec['capture_path_checklist'].items() if not v))
    kw = dict(phase_id='r', oracle='harness', test_only=False, data_root=data_root, cache_roots=[CACHE_ROOT_REL],
              predictions=pred)
    r4 = refused(D.confirm_spec, labels=list(REAL_LABELS[:4]), **kw)
    r2x = refused(D.confirm_spec, labels=list(REAL_LABELS), flex_price=2.0, **kw)
    ck('C6', 'real path refuses 4 plans and price level 2.0', r4 and r2x, {'4': r4, '2x': r2x})
    out = os.path.join(out_dir, 'c6_real_spec_built.json')
    D.write_once_json(out, {'note': 'the real confirmation spec as built in process by C6 (not frozen; frozen_utc, '
                                    'git_head and the collision scan are the freeze\'s)', 'spec': spec,
                            'collision_scan_declared': scan,
                            'collision_scan_undeclared': {'n': len(raw['collisions']),
                                                          'files': [c['file'] for c in raw['collisions']]}})
    return {'wall_s': wall, 'collision_scan_declared': scan, 'undeclared_collisions': len(raw['collisions']),
            'disk_scan_n': co['disk_key_scan']['n_evaluation_records_scanned']}


# ======================================================================================================================
#  C7 identity of the 1x and 2x specs (T17 type)
# ======================================================================================================================
def c7(lat, data_root, out_dir, cf):
    base = os.path.join(out_dir, 'c7')
    os.makedirs(base)
    old, old_sha = PT._load_head_module('pre_confirm_driver', 'p515_s56_search_driver.py', base, rev=PRE_CONFIRM_REV)
    old.CODE_ROOT = CODE_ROOT
    ck('C7', f'non-vacuous: the driver at {PRE_CONFIRM_REV} differs from the working-tree driver',
       old_sha != D.sha256_file(D.__file__), [old_sha, D.sha256_file(D.__file__)])
    v1 = os.path.join(D.RESULTS_PARENT_REL, 'phase2x_ev_v1')
    v2 = os.path.join(D.RESULTS_PARENT_REL, 'phase2x_ev_v2')
    pp2 = os.path.join(data_root, D.RESULTS_PARENT_REL, 'phase2x_ev_v2_predictions.json')
    pred_v3 = dict(D.load_json(pp2), source_file_sha256=D.sha256_file(pp2))
    pp1 = os.path.join(data_root, D.RESULTS_PARENT_REL, 'phase1x_ev_v1_predictions.json')
    pred_1x = dict(D.load_json(pp1), source_file_sha256=D.sha256_file(pp1))
    tc_stub = copy.deepcopy(cf['exit_move'])
    tc_stub['k_ev'] = 400
    tc_stub['harness'] = PT.stub_harness_config()
    cases = {
        'real_1x_feb487b7': dict(phase_id='s56phase1x_ev_v1', oracle='harness', test_only=False, data_root=data_root,
                                 predictions=pred_1x, flex_price=1.0, pilot_exit_views=False),
        'real_2x_as_v2': dict(phase_id='t17_2x', oracle='harness', test_only=False, data_root=data_root,
                              predictions=PT.dummy_predictions()),
        'real_2x_as_v3': dict(phase_id='s56phase2x_ev_v3', oracle='harness', test_only=False, data_root=data_root,
                              predictions=pred_v3, unlaunched_predecessors=[(v1, 'de4e947e')],
                              continuation_of=[(v2, '18a224d1')]),
        'stub_2x': dict(phase_id='t17_stub', oracle='stub_children', test_only=True, data_root=data_root,
                        test_config=tc_stub),
        'synthetic_1x': dict(phase_id='t17_syn1x', oracle='synthetic', test_only=True, data_root=data_root,
                             test_config=cf['exit_move'], flex_price=1.0, pilot_exit_views=False),
    }
    res, built = {}, {}
    for name, kw in cases.items():
        t0 = time.time()
        s_new, e_new = PT._build(D, **kw)
        s_old, e_old = PT._build(old, **kw)
        both = s_new is not None and s_old is not None
        diff = PT._diff_paths(PT._stable(s_new), PT._stable(s_old)) if both else None
        res[name] = {'built_new': s_new is not None, 'built_old': s_old is not None, 'refused_new': e_new,
                     'refused_old': e_old, 'differing_paths': diff, 'wall_s': time.time() - t0}
        built[name] = s_new
        ck('C7', f'{name}: built by the working tree == built by {PRE_CONFIRM_REV} in every field except '
                 f'{list(PT.SPEC_VOLATILE)}', both and diff == [], res[name])
    committed = D.load_json(os.path.join(data_root, CACHE_ROOT_REL, 'phase_spec_feb487b7.json'))
    strip = (lambda s: {k: v for k, v in PT._stable(s).items() if k != 'collision_scan'})
    d1 = PT._diff_paths(strip(committed), strip(built['real_1x_feb487b7'])) if built['real_1x_feb487b7'] else None
    res['real_1x_vs_committed_feb487b7'] = {'differing_paths': d1}
    ck('C7', 'the working-tree 1x build == the COMMITTED phase_spec_feb487b7.json in every field except the volatile '
             'ones and collision_scan', d1 == [], d1)
    v3c = D.load_json(os.path.join(data_root, D.RESULTS_PARENT_REL, 'phase2x_ev_v3', 'phase_spec_600bbceb.json'))
    d3 = PT._diff_paths(strip(v3c), strip(built['real_2x_as_v3'])) if built['real_2x_as_v3'] else None
    res['information_only_v3_vs_committed_600bbceb'] = {'differing_paths': (d3 or [])[:60], 'n': len(d3 or [])}
    return res


# ======================================================================================================================
#  C8 commands
# ======================================================================================================================
def c8(data_root):
    cmds = [D.phase_single_launch_command('/repo', REAL_ROOT_REL),
            f'cd /repo && {D.CANONICAL_PYTHON} -u {EVAL_SCRIPT} --root {REAL_ROOT_REL} --out x']
    ck('C8', 'no author command line (single launch, the evaluation / check) for the real root contains the harness '
             'hazard string', all(PT.HAZARD not in c for c in cmds), cmds)
    return {'commands': cmds}


# ======================================================================================================================
#  main
# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    ap.add_argument('--tests', default='1,2,3,4,5,6,7,8')
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(data_root, args.out)
    if os.path.exists(out_dir) and [n for n in os.listdir(out_dir) if not n.endswith('.log')]:
        log(f'REFUSE: {out_dir} exists and holds non-log files')
        return 2
    os.makedirs(out_dir, exist_ok=True)
    tests = [t.strip() for t in args.tests.split(',') if t.strip()]
    started, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    lat, inst = D.build_lattice(data_root)
    cf = PT.configs(lat)
    res = {}
    if '1' in tests:
        res['C1'] = c1(lat)
    if '6' in tests:
        res['C6'] = c6(lat, data_root, out_dir)
    if '7' in tests:
        res['C7'] = c7(lat, data_root, out_dir, cf)
    if any(t in tests for t in ('2', '3', '4', '5')):
        res['C2'] = c2(lat, data_root, out_dir, cf)
    if '3' in tests:
        res['C3'] = c3(lat, data_root, out_dir, res['C2'])
    if '4' in tests:
        res['C4'] = c4(lat, data_root, out_dir, res['C2'])
    if '5' in tests:
        res['C5'] = c5(lat, data_root, out_dir, cf, res['C2'])
    if '8' in tests:
        res['C8'] = c8(data_root)
    gf = PT.GUARD.verify(0)
    ck('guards', 'SolveProfileGuard(permitted=()) verify(0) == []', not gf, gf)
    ck('guards', 'pickle load/loads 0', PT.PICKLE_COUNTS == {'load': 0, 'loads': 0}, PT.PICKLE_COUNTS)
    code = {n: D.sha256_file(os.path.join(CODE_ROOT, n)) for n in (
        SCRIPT, EVAL_SCRIPT, 'p515_s56_phase_tests.py', 'p515_s56_search_driver.py', 'p515_s56_search_policy.py',
        'p515_s56_neighbourhood.py', 'p516_lattice.py', 'p515_s44_campaign_harness.py', 'gate_result_io.py',
        'p513_solve_profile_guard.py')}
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=data_root, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', *code], cwd=CODE_ROOT, capture_output=True,
                           text=True).stdout
    payload = {'schema': 'p515_s56_phase1x_confirm_tests_v1', 'script': SCRIPT, 'started_utc': started,
               'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_s': time.time() - t0,
               'interpreter': sys.executable, 'python': platform.python_version(), 'git_head': head,
               'code_files_dirty_vs_head': dirty, 'instance': inst, 'tests': tests,
               'solve_claim': 'ZERO SOLVES, guard-verified (SolveProfileGuard(permitted=()) installed by the phase '
                              'tests module before any other repository import, verify(0)); pickle blocked (0); every '
                              'driver subprocess arms its own guard and exits non-zero on a failed verify',
               'values_note': 'C1-C5 objective values are SYNTHETIC (crafted, landscape or stub children); C6 / C7 '
                              'build real specs in process and write no root',
               'results': res, 'guards': {'counts': dict(PT.GUARD.counts), 'verify_0': gf,
                                          'pickle': dict(PT.PICKLE_COUNTS)},
               'code_files': code, 'checks': CHECKS,
               'failed_checks': [f"[{c['test']}] {c['check']}" for c in CHECKS if not c['ok']],
               'all_checks_ok': all(c['ok'] for c in CHECKS)}
    sha = D.write_once_json(os.path.join(out_dir, 'confirm_tests.json'), payload)
    files = [f for f in D.files_under(out_dir) if os.path.basename(f) != 'confirm_tests.json']
    D.write_once_json(os.path.join(out_dir, 'manifest_sha256.json'),
                      {'confirm_tests.json': sha, 'files': {os.path.relpath(f, out_dir): D.sha256_file(f)
                                                            for f in files},
                       'code_files': code, 'note': 'test trees (c2..c5) are scratch roots: hash-recorded only'})
    log(f'checks {sum(c["ok"] for c in CHECKS)}/{len(CHECKS)} ok; wall {time.time() - t0:.0f} s; failed '
        f'{payload["failed_checks"]}')
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
