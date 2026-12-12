"""P5.15 S56 1x SETTLED CONFIRMATION -- ZERO-SOLVE RESUME / DRY CHECK of the frozen confirmation root (TASKS.md "Order
(author, 2026-11-26, on report (ii))" step 6a), before any launch. Read-only on every root; writes only --out.

  A  the spec as frozen: its name carries its hash; a confirmation spec (phase.confirmation_only); arm ev_1x; price level
     1.0 at both harness depths; the harness configuration equal, field for field, to the cache root's frozen spec
     (phase1x_ev_v1 / feb487b7); R, e_EV, K_EV equal to it; ceiling 4 h, carried 0; the predictions P-a..P-d embedded
     with the predictions file's sha256; capture checklist all true; freeze collision scan 0 collisions with the cache
     root declared; cache-root audit ok; disk scan 0 hits; NO CODE DRIFT against its code_sha256.
  B  the root holds only the spec and its freeze logs (no launch, no state view, no results).
  C  the resume point, with the driver's own code: the cache root re-verified equal to the frozen index; the cache
     (`phase_cache`) serves x0's settled and exit records ('cache_record') and the 5 plans' exit records, and no plan's
     settled record; the replay of the empty chain = the initial state; one step -> the first action = ONE settled block
     of exactly the 5 plans in the declared order (x0 not in it); the ceiling check before it passes; MEMORY for the
     block (`memory_preflight` at 5 x 3.29 GiB, read now -- the author runs with the app closed); DISK: free space against
     5 x the largest settled eval dir of the 1x root.

Guards: SolveProfileGuard(permitted=()) installed before any repository import, verify(0); pickle load/loads blocked
(0).

Launch (attached, both streams captured):
  python -u p515_s56_phase1x_confirm_resume_check.py --root data/SRP1/Results/P515S56/phase1x_ev_confirm_v1
      --out <new dir> > <new dir>_stdout.log 2> <new dir>_stderr.log
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 1x confirmation resume check (never solve)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('confirmation resume check: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('confirmation resume check: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
CHECKS = []
LABELS = ('n9_y2030_p0.25_e0.5', 'n5_y2030_p0.25_e0.5', 'n7_y2030_p0.25_e0.5', 'n5_y2030_p0.25_e1',
          'n9_y2030_p0.25_e1')
PRED_REL = os.path.join(D.RESULTS_PARENT_REL, 'phase1x_ev_confirm_v1_predictions.json')


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(part, name, ok, detail=None):
    CHECKS.append({'part': part, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{part}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def du(path):
    return sum(os.path.getsize(f) for f in D.files_under(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    root = args.root if os.path.isabs(args.root) else os.path.join(data_root, args.root)
    out = args.out if os.path.isabs(args.out) else os.path.join(data_root, args.out)
    if os.path.exists(out):
        log(f'REFUSE: --out exists (write-once): {out}')
        return 2
    started, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    names_before = sorted(D.files_under(root))
    spec_path, sha, spec = D.load_phase_spec(root)
    co = spec['phase'].get('confirmation_only') or {}
    src = (spec.get('cache_sources') or [{}])[0]
    cabs = os.path.join(data_root, src.get('root', ''))
    _cp, csha, cspec = D.load_phase_spec(cabs)
    pp = os.path.join(data_root, PRED_REL)
    # A
    ck('A', 'spec name carries its hash; a confirmation spec; harness oracle; not test-only',
       os.path.basename(spec_path) == f'phase_spec_{sha[:8]}.json' and D._is_confirm(spec)
       and spec['oracle']['kind'] == 'harness' and spec['test_only'] is False)
    ck('A', 'arm ev_1x; price level 1.0 at both depths; harness == the cache root spec\'s (feb487b7) field for field; '
            'R, e_EV, K_EV equal to it', spec['arm'] == 'ev_1x' and D.phase_flex_of(spec) == 1.0
       and csha.startswith('feb487b7') and P.canonical_json(spec['harness']) == P.canonical_json(cspec['harness'])
       and all(spec['policy'][k] == cspec['policy'][k] for k in ('R', 'e_ev', 'k_ev')),
       {'cache_spec': csha[:16], 'policy': {k: spec['policy'][k] for k in ('R', 'e_ev', 'k_ev')}})
    ck('A', 'the declared plans, in order; ceiling 4 h, carried 0', [p['label'] for p in co.get('plans', [])] ==
       list(LABELS) and spec['phase']['ceiling']['ceiling_h'] == 4.0 and spec['phase']['ceiling']['carried_h'] == 0.0,
       [p['label'] for p in co.get('plans', [])])
    pr = spec.get('predictions_recorded_before_run') or {}
    ck('A', 'predictions P-a..P-d (and the projection) embedded; source sha256 = the predictions file\'s',
       set(D.CONFIRM_PREDICTION_IDS) <= set(pr.get('predictions') or {}) and pr.get('projection')
       and pr.get('source_file_sha256') == D.sha256_file(pp), pr.get('source_file_sha256'))
    ck('A', 'capture checklist all true; collision scan 0 collisions (cache root declared); cache-root audit ok; disk '
            'scan 0 hits', all(spec['capture_path_checklist'].values()) and spec['collision_scan']['collisions'] == []
       and spec['cache_root_key_audit']['ok'] and co['disk_key_scan']['hits'] == [],
       {'scan': spec['collision_scan'], 'audit': spec['cache_root_key_audit']})
    drift = D.code_drift(spec)
    ck('A', 'no code drift against the spec code_sha256', not drift, drift)
    # B
    names = sorted(n for n in os.listdir(root) if n not in D.IGNORED_FILE_NAMES)
    ck('B', 'the root holds only the spec and its freeze logs', set(names) <= {os.path.basename(spec_path),
                                                                               'freeze_stdout.log',
                                                                               'freeze_stderr.log'}, names)
    # C
    lattice, _inst = D.build_lattice(data_root)
    oracle = D.make_oracle(spec, lattice, None)
    try:
        D.verify_confirm_cache_at_launch(spec, oracle, lattice, data_root)
        cv, cerr = True, None
    except D.Refused as error:
        cv, cerr = False, error.reasons
    ck('C', 'the cache root re-verified equal to the frozen index', cv, cerr)
    cache = D.phase_cache(spec, oracle, data_root, lattice)
    x0 = tuple(co['reference']['z'])
    zs = [tuple(p['z']) for p in co['plans']]
    served = {f'{lattice.label(z)}|{d}': s.get('served_as') for (z, d), s in cache.items()}
    ck('C', 'the cache serves x0 settled and exit (cache_record, status settled / certified), the 5 plans\' exit '
            'records, and no plan\'s settled record', cache[(x0, 'settled')].get('served_as') == 'cache_record'
       and cache[(x0, 'settled')].get('status') == 'settled' and cache[(x0, 'exit')].get('status') == 'certified'
       and all((z, 'exit') in cache for z in zs) and not any((z, 'settled') in cache for z in zs),
       {'n_cache': len(cache)})
    env = D.LatticeEnv(lattice)
    state, records, chain, _s = D.phase_replay(root, spec, sha, lattice, env, oracle, cache)
    init = D._phase_initial(spec)
    st1, action = D._phase_stepper(spec)(state, records, env)
    ck('C', 'replay of the empty chain = the initial state; first action = ONE settled block of exactly the 5 plans in '
            'the declared order (x0 not in it)', chain == [] and P.canonical_json(state) == P.canonical_json(init)
       and action['kind'] == 'evaluate' and action['depth'] == 'settled' and action['zs'] == [list(z) for z in zs]
       and list(x0) not in action['zs'], action)
    hours = D.phase_hours(root, 0)
    cc = D.ceiling_check(spec, hours, action['depth'])
    ck('C', 'the ceiling check before the block passes (0 h + projected settled block <= 4 h)', not cc['stop'], cc)
    mem = D.memory_preflight(spec['harness']['concurrency'], spec['harness']['memory_per_slot_gib'])
    ck('C', 'memory for the block: 5 x 3.29 GiB available now (read with this session open; the author runs with the '
            'app closed)', mem.get('pass') is True, mem)
    lr7 = D.load_json(D.launch_paths(cabs, 7)[1])
    sizes = [du(os.path.join(cabs, r['eval_dir'])) for r in lr7['records']]
    free = shutil.disk_usage(data_root).free
    need = 5 * max(sizes)
    ck('C', 'disk: free space >= 5 x the largest settled eval dir of the 1x root', free >= need,
       {'free_gib': free / D.GIB, 'need_gib': need / D.GIB})
    ck('C', 'nothing written under the root by this check', sorted(D.files_under(root)) == names_before)
    gf = GUARD.verify(0)
    ck('guards', 'SolveProfileGuard(permitted=()) verify(0) == []', not gf, gf)
    ck('guards', 'pickle load/loads 0', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=data_root, capture_output=True, text=True).stdout.strip()
    payload = {'schema': 'p515_s56_phase1x_confirm_resume_check_v1', 'script': SCRIPT,
               'script_sha256': D.sha256_file(os.path.abspath(__file__)), 'started_utc': started,
               'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_s': time.time() - t0,
               'interpreter': sys.executable, 'python': platform.python_version(), 'git_head': head,
               'root': os.path.relpath(root, data_root), 'phase_spec': os.path.basename(spec_path),
               'phase_spec_sha256': sha, 'first_action': action, 'first_action_labels': [lattice.label(tuple(z))
                                                                                       for z in action['zs']],
               'cache_served': served, 'ceiling_check': cc, 'memory': mem,
               'disk': {'free_bytes': free, 'settled_eval_dir_bytes_1x': sizes, 'need_bytes': need},
               'solve_claim': 'ZERO SOLVES, guard-verified; pickle blocked (0); nothing written outside --out',
               'guards': {'counts': dict(GUARD.counts), 'verify_0': gf, 'pickle': dict(PICKLE_COUNTS)},
               'checks': CHECKS, 'failed_checks': [f"[{c['part']}] {c['check']}" for c in CHECKS if not c['ok']],
               'all_checks_ok': all(c['ok'] for c in CHECKS)}
    os.makedirs(out)
    rsha = D.write_once_json(os.path.join(out, 'resume_check.json'), payload)
    log(f"checks {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} ok; record sha256 {rsha}")
    return 0 if payload['all_checks_ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
