"""P5.15 S56 FIXED-PLAN SETTLED LAUNCHES -- ZERO-SOLVE RESUME / DRY CHECK of a frozen fixed-plan root (TASKS.md step
6f), before any launch. Read-only on every root; writes only --out.

  A  the spec as frozen: its name carries its hash; a fixed-plan spec; harness oracle, not test-only; the declared
     price level and TV flag at both harness depths, equal to `fixed_harness_config` now (and, at 1.0 / 2.0 with TV
     True, to the driver's phase configuration); the plans in order, each within B (I(x) recorded); the reference;
     R, e_EV, K_EV; ceiling 4 h, carried 0; the predictions embedded with the file's sha256 and the must-hold M;
     capture checklist all true; collision scan 0 collisions; disk scan 0 hits; no-TV: no cache source, the comparison
     index (one (i) settled record per plan) and the isolation proof; NO CODE DRIFT (driver files + this module).
  B  the root holds only the spec and its freeze logs.
  C  the resume point, with the driver's own code and the routing: the launch checks (`verify_fixed_at_launch`, the
     this module committed clean); the cache (`phase_cache`) serves nothing for the
     plans; the replay of the empty chain = the initial state; one step -> ONE settled block of exactly the plans in the
     declared order; the ceiling check passes; memory (5 x 3.29 GiB, read now); disk (5 x the largest settled eval dir
     measured at 1x / 2x).

Guards: SolveProfileGuard(permitted=()) before any repository import, verify(0); pickle load/loads blocked (0).

Launch (attached, both streams captured):
  python -u p515_s56_fixed_plan_resume_check.py --root data/SRP1/Results/P515S56/<root> --out <new dir>
      > <new dir>_stdout.log 2> <new dir>_stderr.log
Exit: 0 every check holds; 3 a check failed; 2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 fixed-plan resume check (never solve)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('fixed-plan resume check: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('fixed-plan resume check: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_fixed_plan as F  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

F.install()
SCRIPT = os.path.basename(os.path.abspath(__file__))
CHECKS = []
# measured settled eval-dir sizes (bytes) the disk check uses: the largest 1x and 2x settled eval dirs on disk
SIZE_ROOTS = ('phase1x_ev_v1', 'phase2x_ev_v2', 'phase2x_ev_v3')


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(part, name, ok, detail=None):
    CHECKS.append({'part': part, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{part}] {name}' + (f' -- {str(detail)[:600]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def du(path):
    return sum(os.path.getsize(f) for f in D.files_under(path))


def largest_settled_eval_dir(data_root):
    best = (0, None)
    for name in SIZE_ROOTS:
        absr = os.path.join(data_root, D.RESULTS_PARENT_REL, name)
        for n in D._complete_indices(absr)[1]:
            for r in D.load_json(D.launch_paths(absr, n)[1])['records']:
                if r['depth'] == P.DEPTH_SETTLED:
                    b = du(os.path.join(absr, r['eval_dir']))
                    if b > best[0]:
                        best = (b, os.path.join(name, r['eval_dir']))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    ap.add_argument('--predictions', required=True, help='the predictions file the spec embeds (its sha256 checked)')
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    root = args.root if os.path.isabs(args.root) else os.path.join(data_root, args.root)
    out = args.out if os.path.isabs(args.out) else os.path.join(data_root, args.out)
    pp = args.predictions if os.path.isabs(args.predictions) else os.path.join(data_root, args.predictions)
    if os.path.exists(out):
        log(f'REFUSE: --out exists (write-once): {out}')
        return 2
    started, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    names_before = sorted(D.files_under(root))
    spec_path, sha, spec = D.load_phase_spec(root)
    if not F.is_fixed(spec):
        log('REFUSE: not a fixed-plan spec')
        return 2
    fp = spec['phase'][F.FIXED_FIELD]
    lattice, _inst = D.build_lattice(data_root)
    # A
    ck('A', 'spec name carries its hash; a fixed-plan spec; harness oracle; not test-only',
       os.path.basename(spec_path) == f'phase_spec_{sha[:8]}.json' and spec['oracle']['kind'] == 'harness'
       and spec['test_only'] is False)
    lv = F.declared_levels(spec['harness'])
    now = F.fixed_harness_config(data_root, fp['price_level'], fp['tv_in_objective'])
    same_driver = (fp['price_level'] in D.PHASE_FLEX_LEVELS and fp['tv_in_objective'] is True)
    ck('A', 'the declared price level and TV flag at both depths; the harness configuration equals fixed_harness_config '
            'now (and the driver\'s phase configuration at 1.0 / 2.0 with TV True)',
       lv == (fp['price_level'], fp['tv_in_objective']) and P.canonical_json(spec['harness']) == P.canonical_json(now)
       and (not same_driver or P.canonical_json(now) == P.canonical_json(D.phase_harness_config(
           data_root, fp['price_level']))), {'levels': lv})
    plans = fp['plans']
    ck('A', 'the plans: each in the domain, I(x) <= B (recorded), labels and keys recompute; the reference recorded',
       all(lattice.label(tuple(p['z'])) == p['label'] and not lattice.reasons(tuple(p['z']))
           and abs(lattice.investment_cost(tuple(p['z'])) - p['investment_cost_eur']) <= 1e-6
           and p['investment_cost_eur'] <= fp['budget_eur'] for p in plans) and fp['reference']['label']
       and lattice.label(tuple(fp['reference']['z'])) == fp['reference']['label'],
       [(p['label'], p['investment_cost_eur']) for p in plans])
    ck('A', 'R, e_EV, K_EV; ceiling 4 h, carried 0', spec['policy']['R'] == P.R_EUR
       and round(spec['policy']['e_ev']) == D.PHASE_E_EV_ROUNDED and spec['policy']['k_ev'] == D.PHASE_K_EV
       and spec['phase']['ceiling']['ceiling_h'] == F.FIXED_CEILING_H and spec['phase']['ceiling']['carried_h'] == 0.0)
    pr = spec.get('predictions_recorded_before_run') or {}
    ck('A', 'predictions embedded (must-hold M present); source sha256 = the predictions file\'s',
       F.MUST_HOLD_ID in (pr.get('predictions') or {}) and pr.get('source_file_sha256') == D.sha256_file(pp),
       {'embedded': pr.get('source_file_sha256'), 'file': D.sha256_file(pp)})
    ck('A', 'capture checklist all true; collision scan 0 collisions; disk scan 0 hits',
       all(spec['capture_path_checklist'].values()) and spec['collision_scan']['collisions'] == []
       and fp['disk_key_scan']['hits'] == [], {'scan': spec['collision_scan'], 'disk': fp['disk_key_scan']['hits']})
    if fp['tv_in_objective'] is False:
        tc = fp.get('tv_comparison') or {}
        iso = tc.get('isolation') or {}
        ck('A', 'no-TV: no cache source; one (i) settled record per plan in the comparison roots; isolation: no-TV key '
                '!= (i) key and == the TV-absent key on every plan and depth; no comparison record carries a no-TV '
                'key', spec['cache_sources'] == [] and len(tc.get('records') or []) == len(plans)
           and all(r['status'] == D.SETTLED_STATUS for r in tc['records'])
           and all(x['no_tv_differs_from_tv_true'] and x['no_tv_equals_tv_absent'] for x in iso.get('per_plan') or [])
           and iso.get('no_tv_keys_carried_by_comparison_records') == [],
           {'records': [(r['label'], r['root'], r['launch']) for r in tc.get('records') or []]})
    drift = D.code_drift(spec)
    ck('A', 'no code drift against the spec code_sha256 (the driver files and the fixed-plan module)', not drift
       and F.MODULE_NAME in spec['code_sha256'], drift)
    # B
    names = sorted(n for n in os.listdir(root) if n not in D.IGNORED_FILE_NAMES)
    ck('B', 'the root holds only the spec and its freeze logs', set(names) <= {os.path.basename(spec_path),
                                                                               'freeze_stdout.log',
                                                                               'freeze_stderr.log'}, names)
    # C
    try:
        F.verify_fixed_at_launch(spec, data_root)
        lc, lerr = True, None
    except D.Refused as error:
        lc, lerr = False, error.reasons
    ck('C', 'the launch checks hold (cache / comparison roots re-verified; this module committed clean)', lc, lerr)
    oracle = D.make_oracle(spec, lattice, None)
    cache = D.phase_cache(spec, oracle, data_root, lattice)
    zs = [tuple(p['z']) for p in plans]
    ck('C', 'the cache serves no settled record of any plan', not any((z, P.DEPTH_SETTLED) in cache for z in zs),
       {'n_cache': len(cache)})
    env = D.LatticeEnv(lattice)
    state, records, chain, _s = D.phase_replay(root, spec, sha, lattice, env, oracle, cache)
    init = D._phase_initial(spec)
    _st1, action = D._phase_stepper(spec)(state, records, env)
    ck('C', 'replay of the empty chain = the initial state; first action = ONE settled block of exactly the plans in '
            'the declared order', chain == [] and P.canonical_json(state) == P.canonical_json(init)
       and action['kind'] == 'evaluate' and action['depth'] == P.DEPTH_SETTLED and action['zs'] == [list(z) for z in zs],
       action)
    hours = D.phase_hours(root, 0)
    cc = D.ceiling_check(spec, hours, action['depth'])
    ck('C', 'the ceiling check before the block passes (0 h + projected settled block <= 4 h)', not cc['stop'], cc)
    mem = D.memory_preflight(spec['harness']['concurrency'], spec['harness']['memory_per_slot_gib'])
    ck('C', 'memory for the block: 5 x 3.29 GiB available now (read with this session open)', mem.get('pass') is True,
       mem)
    big, where = largest_settled_eval_dir(data_root)
    free = shutil.disk_usage(data_root).free
    need = len(zs) * big
    ck('C', 'disk: free space >= n plans x the largest settled eval dir measured at 1x / 2x', free >= need,
       {'free_gib': free / D.GIB, 'need_gib': need / D.GIB, 'largest': where})
    ck('C', 'nothing written under the root by this check', sorted(D.files_under(root)) == names_before)
    gf = GUARD.verify(0)
    ck('guards', 'SolveProfileGuard(permitted=()) verify(0) == []', not gf, gf)
    ck('guards', 'pickle load/loads 0', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=data_root, capture_output=True, text=True).stdout.strip()
    payload = {'schema': 'p515_s56_fixed_plan_resume_check_v1', 'script': SCRIPT,
               'script_sha256': D.sha256_file(os.path.abspath(__file__)), 'started_utc': started,
               'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_s': time.time() - t0,
               'interpreter': sys.executable, 'python': platform.python_version(), 'git_head': head,
               'root': os.path.relpath(root, data_root), 'phase_spec': os.path.basename(spec_path),
               'phase_spec_sha256': sha, 'price_level': fp['price_level'], 'tv_in_objective': fp['tv_in_objective'],
               'first_action': action, 'first_action_labels': [lattice.label(tuple(z)) for z in action['zs']],
               'ceiling_check': cc, 'memory': mem,
               'disk': {'free_bytes': free, 'largest_settled_eval_dir_bytes': big, 'largest_settled_eval_dir': where,
                        'need_bytes': need},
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
