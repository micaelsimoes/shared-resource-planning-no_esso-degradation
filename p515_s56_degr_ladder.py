"""P5.15 S56 D1a -- THE DEGRADATION-LADDER LAUNCH at 2x (TASKS.md "S56 final order (author, 2026-12-03)": D1a build,
D1c run by the author, D1d evaluation by `p515_s56_degr_ladder_eval.py`).

ONE launch = ONE block of exactly two settled evaluations of the reference unit n7_y2025_p0.25_e1, run CONCURRENTLY
(harness concurrency 2), each at the 2x settled configuration (the driver's `phase_harness_config(2.0)`: stop-disabled +
pricing capture to K = 300, rho0 x 1, the EV instance, TV in the objective -- convention (i)) plus ONE harness model
variant (Addenda 28-29, W20; keyed):
  unit_no_ageing      {ageing_enabled False; eol_retention_r, calendar_retention_per_year, soh point at the case file's}
  unit_cycling_only   {ageing_enabled True, calendar_retention_per_year 1.0, eol_retention_r the case file's, 'end'}
The variants come from `p515_s56_degr_ladder_checks.settled_config` (the case-file values read from the configuration's
`ess_ageing_baseline` declaration). The baseline arm (no variant) and x0 are NOT re-run: their settled 2x records
(pilot_ev_v1 launch 1: unit_i1 fe40736832cfbdba, x0_i1 142a02890a1d630f) carry exactly this configuration's keys, and the
variant leaves x0's built model unchanged (D1a check 3); both are recorded in the spec by key and sha256.

WHY THE DRIVER'S PILOT LAUNCH PATH (Worker's decision, logged in the ready report): the fixed-plan / phase path keys
every record by (z, depth) and gives one harness configuration per depth, so it cannot carry two entries of the SAME
plan in one launch. The driver's PILOT path does exactly that -- labelled entries, each with its own frozen options and
eval key, in blocks of <= 5, one attached launch per block (`pilot_run`: the campaign lock, `real_launch_preflight`
with the memory rule, `handle_interruptions`, the hash-chained launch record and manifest, the harness-frozen keys
re-checked against the spec, `H.evaluate` at concurrency = the block size, --preflight-only) -- and it ran the 2x
pilot whose records are this ladder's baseline. So this module builds a pilot-schema spec (marker field
`degradation_ladder`) and its --run is the driver's own `--pilot-run` after this module's launch checks:
  - the spec is a degradation-ladder spec (its name carries its hash, `load_pilot_spec`);
  - NO CODE DRIFT: every file in the spec's code_sha256 (the driver's `code_hashes` + this module + the checks module
    + the evaluator) hashes as frozen;
  - real spec: this module, the checks module and the evaluator committed clean;
  - the ceiling: the frozen projected wall <= 4 h (exit 6 otherwise, nothing launched); the disk: free >= the frozen
    need (2 x the measured settled evaluation footprint, eval dir + oracle working dir).
Neither the driver nor the harness is edited; nothing else is routed.

CLI
  --freeze --root R --ladder-id ID --oracle harness|stub_children [--test-only] [--predictions-path F (real)]
  --run --root R [--take-over-stale-lock] [--preflight-only --out D] [--lock-path P (test-only)]
EXIT CODES (the driver's pilot): 0 the block done; 2 refused (nothing written); 6 ceiling / disk (nothing launched);
1 crash.
"""

import argparse
import copy
import os
import shutil
import subprocess
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

MODULE_NAME = os.path.basename(os.path.abspath(__file__))
CHECKS_MODULE = 'p515_s56_degr_ladder_checks.py'
EVAL_MODULE = 'p515_s56_degr_ladder_eval.py'
FIELD = 'degradation_ladder'
UNIT = 'n7_y2025_p0.25_e1'
ARMS = ('no_ageing', 'cycling_only')
LABELS = {a: f'unit_{a}' for a in ARMS}
CEILING_H = 4.0
GIB = float(2 ** 30)
CHECKS_REL = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'degr_ladder_2x_checks_v1')
WORK_DIR_REL = os.path.join('data', 'SRP1', 'Results', 'P56A', 'evals')   # p56a_oracle.WORK_DIR (the oracle's)
AUTHORITY = [
    'TASKS.md "S56 final order (author, 2026-12-03)" D1a: degradation ladder in the corrected EV model at 2x -- the '
    'reference unit with no ageing and with cycling only (baseline exists), x0 at 2x if not already settled; run in '
    'parallel, ~2.5 h; value, investment margin, EFC/day and min SoH as in the old table',
    'configuration: phase2x_ev_v3/phase_spec_600bbceb.json harness (= p515_s56_search_driver.phase_harness_config(2.0)) '
    '+ the harness model variant (Addenda 28-29, W20)',
    'launch path: p515_s56_search_driver --pilot-run (the 2x pilot pilot_ev_v1 ran through it)']


# ======================================================================================================================
#  the spec
# ======================================================================================================================
def code_hashes():
    out = D.code_hashes()
    for name in (MODULE_NAME, CHECKS_MODULE, EVAL_MODULE):
        out[name] = D.sha256_file(os.path.join(CODE_ROOT, name))
    return out


def capture_checklist(H):
    """Rule eleven: a capture path exists, before the run, for every quantity D1d reports (value, value - I, EFC/day,
    min SoH, the resolution) and for the variant's own read-backs; plus the pilot path's checklist."""
    import inspect
    hsrc = inspect.getsource(H)
    with open(os.path.join(CODE_ROOT, EVAL_MODULE)) as handle:   # read, not imported (it blocks pickle on import)
        esrc = handle.read()
    cdsrc = inspect.getsource(__import__('p515_s56_cohort_diagnostics').cohort_degradation)
    checks = {
        'pilot path checklist (mapping, per-cycle F terms, record fields)': bool(D.pilot_capture_checklist(H)),
        'value: gross_operational_cost and terminal_salvage_value per cycle, I(x) in the record':
            {'gross_operational_cost', 'terminal_salvage_value'} <= set(H.PER_CYCLE_TRAJECTORY_FIELDS)
            and "'s56_investment'" in hsrc,
        'EFC/day and SoH per cohort-block in the cost breakdown (per_cohort_throughput: efc_per_day, soh_cumul, '
        'e_available_mwh, avg throughput)': 'per_cohort_throughput' in H.S56_COST_BREAKDOWN_FIELDS
            and all(f"'{k}'" in cdsrc for k in ('efc_per_day', 'soh_cumul', 'e_available_mwh',
                                                  'avg_throughput_mwh_per_day')),
        'the old table\'s own source written for variant entries (ageing_trajectory_terminal, '
        'model_variant_readback_terminal)': "holder['ageing_trajectory_terminal'] = ageing_trajectory_terminal(" in hsrc
            and "holder['model_variant_readback_terminal'] = model_variant_readback_models(" in hsrc
            and "'ageing_trajectory_terminal': holder.get('ageing_trajectory_terminal')" in hsrc,
        'min SoH cross-check: the SoH-floor sidecar at K': "'soh_floor_sidecar_baseline.jsonl'" in hsrc
            or 'soh_floor_sidecar_baseline.jsonl' in hsrc,
        'the evaluator computes value_i, value_noTV, margin, EFC/day (pv), AE (pv), min SoH, floor year, V_pair':
            all(s in esrc for s in ("'value_i'", "'value_noTV'", "'margin_value_minus_I'", "'EFC_per_day_pv'",
                                    "'AE_pv'", "'min_soh'", "'floor_binds'", "'V_pair'")),
        'the model variant applied and read back in the child before any solve': 'apply_model_variant(sed, '
            'model_variant)' in hsrc and "if not readback['all_match']:" in hsrc,
    }
    failed = sorted(k for k, v in checks.items() if not v)
    if failed:
        raise D.Refused(f'degradation-ladder capture path missing: {failed}')
    return checks


def reference_records(data_root, orc, lattice, by_label):
    """The settled 2x records of the baseline unit and x0 (not re-run), located by exact eval key; record sha256."""
    import p515_s56_degr_ladder_checks as DC
    out = {}
    for lab, rel in DC.SETTLED_RECORDS.items():
        z = by_label[lab]
        rp = os.path.join(data_root, rel, 'evaluation_record.json')
        rec = D.load_json(rp)
        key = orc.eval_key(z, P.DEPTH_SETTLED)
        if rec.get('eval_key') != key or not os.path.basename(rel).startswith(key[:16]):
            raise D.Refused(f'{lab}: the settled 2x record {rel} does not carry this configuration\'s key')
        out[lab] = {'eval_dir': rel, 'eval_key': key, 'record_sha256': D.sha256_file(rp),
                    'cap': rec.get('cap'), 'cycles_run': rec.get('cycles_run'),
                    'role': 'baseline arm (no variant)' if lab == UNIT else 'reference of every value (x0)'}
    return out


def disk_need(data_root, refs):
    """2 x the measured footprint of the baseline unit's settled evaluation (eval dir + its oracle working dir)."""
    rel = refs[UNIT]['eval_dir']
    ed = os.path.join(data_root, rel)
    rec = D.load_json(os.path.join(ed, 'evaluation_record.json'))
    wid = (rec.get('working_dir_ids') or {}).get('run')
    wd = os.path.join(data_root, WORK_DIR_REL, wid) if wid else None
    size = (lambda p: sum(os.path.getsize(f) for f in D.files_under(p)) if p and os.path.isdir(p) else 0)
    per = size(ed) + size(wd)
    return {'per_evaluation_gib': per / GIB, 'eval_dir_gib': size(ed) / GIB, 'work_dir_gib': size(wd) / GIB,
            'n_evaluations': len(ARMS), 'need_gib': len(ARMS) * per / GIB,
            'measured_on': [rel, os.path.relpath(wd, data_root) if wd else None]}


def predictions_status(spec, data_root, require):
    """The predictions slot (D1b, the Planner's): the file at the frozen path, committed clean, valid
    (`p515_s56_fixed_plan.validate_fixed_predictions`: {"predictions": {...}} with the must-hold 'M', each with
    statement / evaluated_as / on_failure). `require` False (--preflight-only): reported, never refused."""
    import p515_s56_fixed_plan as FP
    slot = spec[FIELD]['predictions_slot']
    path = os.path.join(data_root, slot['path'])
    out = {'path': slot['path'], 'exists': os.path.isfile(path)}
    problems = []
    if not out['exists']:
        problems.append(f"predictions file {slot['path']} does not exist (D1b: the Planner commits it before the launch)")
    else:
        out['sha256'] = D.sha256_file(path)
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', '--', slot['path']], cwd=data_root,
                                 capture_output=True, text=True).returncode == 0
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', slot['path']], cwd=data_root,
                               capture_output=True, text=True).stdout.strip()
        out.update(committed=tracked, clean=not dirty)
        if not tracked or dirty:
            problems.append(f"predictions file {slot['path']} is not committed clean")
        try:
            FP.validate_fixed_predictions(D.load_json(path))
            out['valid'] = True
        except (D.Refused, ValueError) as error:
            out['valid'] = False
            problems.append(f'predictions invalid: {error}')
    out['problems'] = problems
    if require and problems:
        raise D.Refused(problems)
    return out


def ladder_spec(*, ladder_id, oracle, test_only, data_root, predictions_path=None):
    import p515_s44_campaign_harness as H
    import p515_s56_degr_ladder_checks as DC
    import p515_s56_fixed_plan as FP
    if oracle not in ('stub_children', 'harness'):
        raise D.Refused(f'oracle {oracle!r}')
    if oracle == 'harness' and test_only:
        raise D.Refused('a harness degradation-ladder spec is a real one (not test-only)')
    if oracle == 'stub_children' and not test_only:
        raise D.Refused('a stub-children degradation-ladder spec must be test-only')
    hz, decl, variants = DC.settled_config(data_root)
    lattice = D.build_lattice(data_root)[0]
    by_label = {lattice.label(z): z for z in D.enumerate_domain(lattice)}
    z = by_label[UNIT]
    orc = D.HarnessOracle({'harness': hz, 'oracle': {'kind': 'harness'}, 'search_id': ladder_id, 'arm': ladder_id,
                           'mapping': D.MAPPING_PARAMETERS}, lattice, lock_path=None)
    bd = hz['by_depth']['settled']
    cfg = copy.deepcopy(bd['configuration'])
    ck = H.candidate_key(lattice.canonical_of_z(tuple(z)))
    if ck != lattice.key(tuple(z)):
        raise D.Refused('the unit\'s candidate key differs between the harness and the lattice')
    entries = []
    for arm in ARMS:
        opts = DC.arm_entry_options(orc, z, variants[arm])
        entries.append({'label': LABELS[arm], 'role': 'unit', 'init': arm, 'rho0_scale': 1.0, 'arm': arm,
                        'model_variant': variants[arm], 'options': opts, 'candidate_key': ck,
                        'eval_key': D.compose_eval_key(H, cfg, opts, int(bd['cap']), ck)})
    keys = [e['eval_key'] for e in entries]
    refs = reference_records(data_root, orc, lattice, by_label)
    if len(set(keys + [refs[UNIT]['eval_key']])) != 3:
        raise D.Refused('the arms\' keys are not distinct from each other and from the baseline\'s')
    proj = D.phase_projection_inputs(data_root)
    capture = None
    if oracle == 'harness':
        if not predictions_path:
            raise D.Refused('a real degradation-ladder spec declares its predictions slot (--predictions-path)')
        capture = capture_checklist(H)
    spec = {
        'schema': D.PILOT_SCHEMA, 'pilot_id': ladder_id, 'frozen_utc': D._utc(), 'grid': 'srp1grid',
        'test_only': bool(test_only), 'grid_note': 'D1a degradation ladder (not a pilot): the driver\'s pilot launch path',
        'oracle': {'kind': oracle}, 'k_pilot': int(bd['cap']), 'flex_price_multiplier': D.PHASE_FLEX,
        'configuration': cfg, 'required_consecutive_cycles': hz['required_consecutive_cycles'], 'entries': entries,
        'blocks': [[e['label'] for e in entries]], 'staged_plan_label': None,
        'memory_per_slot_gib': D.PHASE_MEMORY_PER_SLOT_GIB, 'mapping': D.MAPPING_PARAMETERS,
        FIELD: {
            'plan': UNIT, 'z': list(z), 'investment_cost_eur': lattice.investment_cost(tuple(z)),
            'price_level': D.PHASE_FLEX, 'tv_in_objective': True, 'K': int(bd['cap']),
            'arms': {arm: {'label': LABELS[arm], 'model_variant': variants[arm]} for arm in ARMS},
            'ess_ageing_baseline_declared': decl,
            'harness_configuration': hz,
            'references_not_rerun': refs,
            'x0_rule': 'x0 is not re-run: its settled 2x record carries this configuration\'s key and the variant '
                       'leaves x0\'s built model unchanged (D1a check 3, degr_ladder_2x_checks_v1/models.json)',
            'concurrency': len(entries),
            'ceiling': {'ceiling_h': CEILING_H, 'projected_wall_h': proj['projection_h'][P.DEPTH_SETTLED],
                        'projection_inputs': proj,
                        'rule': 'before the launch: the frozen settled-block projection (kappa psi t_300, a block of '
                                '5; a block of 2 has no more contention) <= ceiling_h; otherwise exit 6, nothing '
                                'launched'},
            'disk': disk_need(data_root, refs),
            'evaluation': f'{EVAL_MODULE} --x0-dir <x0 record> --arm baseline=<unit record> --arm no_ageing=<eval dir> '
                          f'--arm cycling_only=<eval dir> --out <new dir>',
            'objective_convention': 'EUR of total discounted cost at K = 300; F = I + gross - TV (TV in the objective, '
                                    'convention (i)); gross settlement-excluded',
            'predictions_slot': {
                'path': predictions_path,
                'schema': {'predictions': {'M': {'statement': 'str (must hold)', 'evaluated_as': 'str (the formula, '
                                                 'on the D1d evaluation output)', 'on_failure': 'str'},
                                           '<id>': {'statement': 'str', 'evaluated_as': 'str', 'on_failure': 'str'}}},
                'validator': 'p515_s56_fixed_plan.validate_fixed_predictions',
                'rule': 'the Planner commits the file (D1b) before the launch; --run refuses unless it exists, is '
                        'committed clean and validates; its sha256 is then recorded write-once in '
                        '<root>/predictions_at_launch.json before the driver runs; --preflight-only reports it'}},
        'capture_path_checklist': capture, 'predictions_recorded_before_run': None,
        'authority': AUTHORITY, 'code_sha256': code_hashes(), 'git_head': D._git_head(data_root),
        'interpreter': sys.executable}
    if oracle == 'harness':
        cpath = os.path.join(data_root, CHECKS_REL)
        spec[FIELD]['d1a_checks'] = {n: {'path': os.path.join(CHECKS_REL, n),
                                         'sha256': D.sha256_file(os.path.join(cpath, n))}
                                     for n in ('models.json', 'keys.json') if os.path.isfile(os.path.join(cpath, n))}
        if sorted(spec[FIELD]['d1a_checks']) != ['keys.json', 'models.json']:
            raise D.Refused(f'the D1a check outputs are missing under {CHECKS_REL}')
        bad = [n for n in ('models.json', 'keys.json')
               if not ((D.load_json(os.path.join(cpath, n)).get('summary') or {}).get('all_pass') is True
                       and D.load_json(os.path.join(cpath, n)).get('zero_solve_verified') is True
                       and D.load_json(os.path.join(cpath, n)).get('error') is None)]
        if bad:
            raise D.Refused(f'the D1a checks did not all pass at zero solves: {bad}')
    return spec


def freeze_scans(spec, root, data_root):
    """At freeze: the entries' keys against every committed campaign / search / phase spec and launch record (this
    root excluded, W105), and against every evaluation_record.json under data/SRP1/Results (raw text)."""
    keys = {e['eval_key'] for e in spec['entries']}
    res = D.collision_scan(D.committed_spec_files(data_root), keys, root)
    if res['refusals']:
        raise D.Refused(res['refusals'])
    disk = D.confirm_disk_key_scan(data_root, D.CONFIRM_DISK_SCAN_REL, sorted(keys))
    if disk['hits']:
        raise D.Refused(f"evaluation(s) of the ladder keys already exist on disk: {disk['hits']}")
    return {'n_files_scanned': res['n_files_scanned'], 'n_excluded_own_root': len(res['excluded_own_root']),
            'collisions': res['collisions'], 'disk_key_scan': disk,
            'scope': 'git ls-files data/SRP1/Results: campaign_spec_* / search_spec_* / phase_spec_* / '
                     'launches/launch_*.json, this root excluded; raw scan of evaluation_record.json under '
                     'data/SRP1/Results'}


# ======================================================================================================================
#  the launch checks (before the driver's --pilot-run)
# ======================================================================================================================
def is_ladder(spec):
    return isinstance((spec or {}).get(FIELD), dict)


def launch_checks(root, data_root, preflight_only=False):
    _sp, sha, spec = D.load_pilot_spec(root)
    if not is_ladder(spec):
        raise D.Refused(f'{root}: not a degradation-ladder spec (no {FIELD!r} field)')
    drift = {k: (v[:12] if v else v) for k, v in spec['code_sha256'].items()
             if D.sha256_file(os.path.join(CODE_ROOT, k)) != v}
    if drift:
        raise D.Refused(f'code drift against the frozen code_sha256: {sorted(drift)}')
    if spec['oracle']['kind'] == 'harness':
        r = subprocess.run(['git', 'status', '--porcelain', '--', MODULE_NAME, CHECKS_MODULE, EVAL_MODULE],
                           cwd=CODE_ROOT, capture_output=True, text=True)
        if r.returncode != 0 or r.stdout.strip():
            raise D.Refused(f'not committed clean: {r.stdout.strip() or r.stderr.strip()}')
    fl = spec[FIELD]
    out = {'spec_sha256': sha, 'code_drift': drift}
    if spec['oracle']['kind'] == 'harness':
        out['predictions'] = predictions_status(spec, data_root, require=not preflight_only)
    if fl['ceiling']['projected_wall_h'] > fl['ceiling']['ceiling_h']:
        return dict(out, stop='ceiling', detail=fl['ceiling'])
    free = shutil.disk_usage(data_root).free / GIB
    out['disk_free_gib'] = free
    if spec['oracle']['kind'] == 'harness' and free < fl['disk']['need_gib']:
        return dict(out, stop='disk', detail={'free_gib': free, 'need_gib': fl['disk']['need_gib']})
    return out


def single_launch_command(repo, root_rel, n=1, python=D.CANONICAL_PYTHON):
    """The author's ONE invocation (attached, both streams captured; refuses if its stdout log exists)."""
    one = (f'R={root_rel}; n={n:03d}; if [ -e "$R/launch_${{n}}_stdout.log" ]; then echo "launch_${{n}} logs exist: '
           f'not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt {python} -u {MODULE_NAME} --run '
           f'--root "$R" --take-over-stale-lock > "$R/launch_${{n}}_stdout.log" 2> "$R/launch_${{n}}_stderr.log"; '
           f'rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launch $n exit $rc"; fi')
    return f"cd {repo} && caffeinate -i zsh -c '{one}'"


# ======================================================================================================================
#  CLI
# ======================================================================================================================
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', action='store_true')
    mode.add_argument('--run', action='store_true')
    ap.add_argument('--root', required=True)
    ap.add_argument('--ladder-id')
    ap.add_argument('--oracle', choices=('harness', 'stub_children'))
    ap.add_argument('--test-only', action='store_true')
    ap.add_argument('--predictions-path', help='--freeze (real): the predictions slot, relative to --data-root')
    ap.add_argument('--take-over-stale-lock', action='store_true')
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--lock-path')
    ap.add_argument('--data-root', default=CODE_ROOT)
    args = ap.parse_args(argv)
    data_root = os.path.abspath(args.data_root)
    root = args.root if os.path.isabs(args.root) else os.path.join(data_root, args.root)
    from p513_solve_profile_guard import SolveProfileGuard
    guard = SolveProfileGuard(permitted=(), label='P5.15 S56 degradation-ladder parent (never solves)').install()
    code = D.EXIT_FAILED
    try:
        if args.freeze:
            if not args.ladder_id or not args.oracle:
                raise D.Refused('--freeze needs --ladder-id and --oracle')
            spec = ladder_spec(ladder_id=args.ladder_id, oracle=args.oracle, test_only=args.test_only,
                               data_root=data_root, predictions_path=args.predictions_path)
            spec['collision_scan'] = freeze_scans(spec, root, data_root)
            path, digest = D.pilot_freeze(root, spec)
            D._log(f'degradation ladder frozen {path} ({digest}): block {spec["blocks"]}; keys '
                   f'{[e["eval_key"][:16] for e in spec["entries"]]}')
            code = D.EXIT_TERMINATED
        else:
            chk = launch_checks(root, data_root, preflight_only=args.preflight_only)
            D._log(f"launch checks: spec {chk['spec_sha256'][:12]}; no code drift; disk free "
                   f"{chk.get('disk_free_gib', float('nan')):.1f} GiB")
            if chk.get('stop'):
                D._log(f"STOP ({chk['stop']}): {chk['detail']}; nothing launched")
                code = D.EXIT_CEILING
            else:
                pr = chk.get('predictions')
                if pr is not None and not args.preflight_only:   # recorded before the driver runs (write-once)
                    pa = os.path.join(root, 'predictions_at_launch.json')
                    rec = {'path': pr['path'], 'sha256': pr['sha256'], 'spec_sha256': chk['spec_sha256']}
                    if os.path.exists(pa):
                        if D.load_json(pa) != rec:
                            raise D.Refused(f'{pa} exists and differs: the predictions changed after a launch')
                    else:
                        D.write_once_json(pa, rec)
                elif pr is not None:
                    D._log(f"predictions slot: {pr}")
                dargs = ['--pilot-run', '--root', root, '--data-root', data_root]
                if args.take_over_stale_lock:
                    dargs.append('--take-over-stale-lock')
                if args.preflight_only:
                    dargs += ['--preflight-only', '--out', args.out or '']
                elif args.out:
                    raise D.Refused('--out is for --preflight-only')
                if args.lock_path:
                    dargs += ['--lock-path', args.lock_path]
                code = D.main(dargs)
    except D.Refused as error:
        for r in error.reasons:
            D._log(f'REFUSED: {r}')
        code = D.EXIT_REFUSED
    fails = guard.verify(0)
    if fails:
        D._log(f'SOLVE GUARD FAILED: {fails}')
        code = D.EXIT_FAILED
    return code


if __name__ == '__main__':
    sys.exit(main())
