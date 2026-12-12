"""P5.15 S56 Part C -- THE LAUNCH of the selected plan's ageing entries at record level 2.0 (paper 1x) (TASKS.md "Author
decisions on 27b86687 (2026-12-12)", Part C: C2 build / freeze / preflight by the Worker, C3 the author's launch, C4 the
evaluation by `p515_s56_degr_ladder_n5_eval.py`). Predictions: data/SRP1/Results/P515S56/
degr_ladder_n5_2x_v1_predictions.json (commit bb565a37, sha256 5576d107...; recorded before any freeze).

ONE launch = ONE block of exactly three settled evaluations of n5_y2030_p1_e4 (1 MVA / 4 MWh at node 5, installed
2030), run CONCURRENTLY (harness concurrency 3 = the block size), each at the 2x settled configuration (the driver's
`phase_harness_config(2.0)`: stop disabled + pricing capture to K = 300, rho0 x 1, the EV instance) plus one harness
model variant (Addenda 28-29, W20; keyed) and the TV flag set explicitly:
  n5_no_ageing          variant no_ageing     TV in the objective (True)
  n5_cycling_only       variant cycling_only  TV in the objective (True)
  n5_cycling_only_notv  variant cycling_only  TV NOT in the objective (False, explicit)
The entries' options come from `p515_s56_degr_ladder_n5_checks.entry_options` (the frozen ladder's `arm_entry_options`
+ the explicit flag). Not re-run, recorded by key and sha256: the baseline plan record 241b04a8 (phase2x_ev_v2 launch
6), the no-credit record fc26835384 (phase2x_notv_v1 launch 1) and x0 142a0289 (pilot_ev_v1 launch 1).

THE VEHICLE is the driver's pilot path, exactly as the reference-unit ladder (p515_s56_degr_ladder.py, frozen in
pilot_spec_5303388a and not edited): labelled entries with per-entry options in one block, one attached launch
(`pilot_run`: campaign lock, `real_launch_preflight` with the memory rule at concurrency = the block size,
`handle_interruptions`, hash-chained launch record and manifest, harness-frozen keys re-checked against the spec,
`H.evaluate`, --preflight-only). This module builds a pilot-schema spec (marker field `degradation_ladder_n5`, so the
reference-unit wrapper refuses it) and its --run is the driver's own `--pilot-run` after these launch checks:
  - the spec is this module's (its name carries its hash, `load_pilot_spec`);
  - NO CODE DRIFT: every file in the spec's code_sha256 (the driver's `code_hashes` + this module, the checks module,
    the evaluator, the queue script and the frozen ladder checks module it imports) hashes as frozen;
  - real spec: those files committed clean;
  - the predictions slot (real --run): the file exists, is committed clean, validates
    (`p515_s56_fixed_plan.validate_fixed_predictions`, key M) and its sha256 equals the frozen 5576d107...; recorded
    write-once in <root>/predictions_at_launch.json before the driver runs;
  - the ceiling (frozen projected wall <= 4 h, else exit 6, nothing launched) and the disk (free >= 3 x the measured
    settled footprint of the baseline record, eval dir + its P56A working dirs; else exit 6).
Neither the driver nor the harness is edited.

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
CHECKS_MODULE = 'p515_s56_degr_ladder_n5_checks.py'
EVAL_MODULE = 'p515_s56_degr_ladder_n5_eval.py'
QUEUE_SCRIPT = 's56_partc_queue.sh'
LADDER_CHECKS_MODULE = 'p515_s56_degr_ladder_checks.py'   # frozen (pilot_spec_5303388a); imported, never edited
OWN_FILES = (MODULE_NAME, CHECKS_MODULE, EVAL_MODULE, QUEUE_SCRIPT, LADDER_CHECKS_MODULE)
FIELD = 'degradation_ladder_n5'
CEILING_H = 4.0
GIB = float(2 ** 30)
REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
ROOT_REL = os.path.join(REL, 'degr_ladder_n5_2x_v1')
CHECKS_REL = os.path.join(REL, 'degr_ladder_n5_2x_checks_v1')
CHECK_OUTPUTS = ('models.json', 'keys.json', 'code_diff.json')
PREDICTIONS_REL = os.path.join(REL, 'degr_ladder_n5_2x_v1_predictions.json')
PREDICTIONS_SHA256 = '5576d107db4268ae1005685052dd8c966bde4ee88183694e1df23b9759792686'
WORK_DIR_REL = os.path.join('data', 'SRP1', 'Results', 'P56A', 'evals')   # p56a_oracle.WORK_DIR (the oracle's)
AUTHORITY = [
    'TASKS.md "Author decisions on 27b86687 (2026-12-12)", Part C: selected plan n5_y2030_p1_e4, EV, 1x (record level '
    '2.0), 300 coordination cycles, "No aging" and "Cycling aging only" (TV as of record), plus one no-credit '
    'evaluation of "Cycling aging only"; one launch at concurrency 3 (C0 design: no_ageing TV-in; cycling_only TV-in; '
    'cycling_only TV-out)',
    'predictions: data/SRP1/Results/P515S56/degr_ladder_n5_2x_v1_predictions.json (bb565a37, sha256 5576d107...)',
    'configuration: p515_s56_search_driver.phase_harness_config(2.0) (= the baseline record 241b04a8\'s and the '
    'no-credit record fc26835384\'s keys) + the harness model variant (Addenda 28-29, W20) + the TV flag explicit',
    'launch path: p515_s56_search_driver --pilot-run (the reference-unit ladder degr_ladder_2x_v1 ran through it)']


def _n5c():
    import p515_s56_degr_ladder_n5_checks as N5C   # installs its own SolveProfileGuard(permitted=()) at import
    return N5C


# ======================================================================================================================
#  the spec
# ======================================================================================================================
def code_hashes():
    out = D.code_hashes()
    for name in OWN_FILES:
        out[name] = D.sha256_file(os.path.join(CODE_ROOT, name))
    return out


def _src(path):
    with open(os.path.join(CODE_ROOT, path)) as handle:
        return handle.read()


def capture_checklist(H, data_root):
    """Rule eleven: before the run, a capture path exists for every quantity the frozen predictions and the C4
    evaluation read -- by the committed harness's source and on real eval dirs of the same configuration and harness
    (the baseline 241b04a8, the no-credit fc26835384, and a ladder model-variant record) -- and the evaluator computes
    each reported field. Raises Refused naming the failed items."""
    import inspect
    N5C = _n5c()
    hsrc = inspect.getsource(H)
    cbsrc = inspect.getsource(H.s56_cost_breakdown)
    cdsrc = inspect.getsource(__import__('p515_s56_cohort_diagnostics').cohort_degradation)
    esrc = _src(EVAL_MODULE)   # read, not imported (it blocks pickle on import)
    refs = {k: os.path.join(data_root, v['eval_dir']) for k, v in N5C.REFERENCES.items()}
    lad = os.path.join(data_root, REL, 'degr_ladder_2x_v1', 'launches', 'launch_001', 'evals',
                       '2885372a6cee37ef_unit_no_ageing')

    def real(ed, fn):
        p = os.path.join(ed, fn)
        return D.load_json(p) if os.path.isfile(p) else None

    rec_b, rec_n = real(refs['baseline'], 'evaluation_record.json'), real(refs['notv'], 'evaluation_record.json')
    cb_b, cb_n = real(refs['baseline'], 's56_cost_breakdown.json'), real(refs['notv'], 's56_cost_breakdown.json')
    cl_b = real(refs['baseline'], 'component_levels_terminal.json')
    rows_b = D._jsonl(os.path.join(refs['baseline'], 'per_cycle_record.jsonl'))
    rec_l = real(lad, 'evaluation_record.json')
    pct_fields = ('efc_per_day', 'soh_cumul', 'e_available_mwh', 'avg_throughput_mwh_per_day', 'D_solved', 'abs_diff')
    checks = {
        'pilot path checklist (mapping, per-cycle F terms, record fields)': bool(D.pilot_capture_checklist(H)),
        'TV flag read back per entry: the record carries s56_terminal_value_in_objective (True on 241b04a8, False on '
        'fc26835384); the cost breakdown carries salvage_objective_kappa per node (built on 241b04a8, absent = None on '
        'fc26835384) and its kappa_built_iff_tv_declared check':
            "'salvage_objective_kappa': kappa" in cbsrc and "'kappa_built_iff_tv_declared'" in cbsrc
            and (rec_b or {}).get('s56_terminal_value_in_objective') is True
            and (rec_n or {}).get('s56_terminal_value_in_objective') is False
            and all(v is not None for v in ((cb_b or {}).get('salvage_objective_kappa') or {'x': None}).values())
            and all(v is None for v in ((cb_n or {}).get('salvage_objective_kappa') or {'x': 0}).values())
            and ((cb_n or {}).get('checks') or {}).get('kappa_built_iff_tv_declared') is True,
        'per-cycle TV series (S1 constancy): terminal_salvage_value in every per_cycle_record row 1..300':
            'terminal_salvage_value' in H.PER_CYCLE_TRAJECTORY_FIELDS and len(rows_b) == 300
            and all(D._fin(r.get('terminal_salvage_value')) for r in rows_b),
        'gross, I and TV at K: gross_operational_cost and terminal_salvage_value per cycle; I(x) = s56_investment':
            {'gross_operational_cost', 'terminal_salvage_value'} <= set(H.PER_CYCLE_TRAJECTORY_FIELDS)
            and "'s56_investment'" in hsrc and D._fin(((rec_b or {}).get('s56_investment') or {}).get(
                'investment_cost_eur')),
        'settled-rule terms vs x0 (map_record: F, V = S / PR / A / G, settled checks, 5 gates)':
            bool(D.assert_mapping_capture_paths(H)),
        'per_cohort_throughput for node 5 (cohort 2030, blocks 2030 and 2035: efc_per_day, soh_cumul, e_available_mwh, '
        'avg throughput, D_solved)': 'per_cohort_throughput' in H.S56_COST_BREAKDOWN_FIELDS
            and all(f"'{k}'" in cdsrc for k in pct_fields[:5])
            and set(((cb_b or {}).get('per_cohort_throughput') or {}).get('5') or {}) == {'2030|2030', '2030|2035'}
            and all(k in cb_b['per_cohort_throughput']['5'][b] for k in pct_fields for b in ('2030|2030', '2030|2035')),
        'component levels for the DN flexibility / TN generation split (component_levels_terminal.json totals_weighted '
        'and blocks: flexibility_cost_internal, generation_cost)':
            'write_component_levels_terminal' in hsrc and "'component_levels_terminal.json'" in hsrc
            and all(k in ((cl_b or {}).get('totals_weighted') or {}) for k in ('flexibility_cost_internal',
                                                                                'generation_cost'))
            and len((cl_b or {}).get('blocks') or {}) == 48,
        'xlsx results (operational_workbook written by production; sha256 recorded)':
            "holder['operational_workbook'] = write_operational_workbook(" in hsrc
            and ((rec_b or {}).get('operational_workbook') or {}).get('status') == 'written'
            and os.path.isfile(os.path.join(refs['baseline'], 'results', 'SRP1_distributed_terminal.xlsx')),
        'wait4_rusage.json (wall, RSS of each child)': "'wait4_rusage.json'" in hsrc
            and os.path.isfile(os.path.join(refs['baseline'], 'wait4_rusage.json')),
        'model-variant read-backs written for variant entries (ageing_trajectory_terminal, '
        'model_variant_readback_terminal; real on the ladder record 2885372a)':
            "holder['ageing_trajectory_terminal'] = ageing_trajectory_terminal(" in hsrc
            and "holder['model_variant_readback_terminal'] = model_variant_readback_models(" in hsrc
            and (rec_l or {}).get('ageing_trajectory_terminal') is not None
            and (rec_l or {}).get('model_variant') is not None,
        'the model variant applied and read back in the child before any solve':
            'apply_model_variant(sed, model_variant)' in hsrc and "if not readback['all_match']:" in hsrc,
        'SoH-floor sidecar at K': 'soh_floor_sidecar_baseline.jsonl' in hsrc,
        'the evaluator computes every reported field (operating saving split DN / TN, TV, net saving with and without '
        'credit, EFC/day, AE, SoH per period, V_pair, settled class vs x0, comparisons, predictions scored)':
            all(s in esrc for s in ("'operating_saving'", "'dn_flexibility_saving'", "'tn_generation_saving'",
                                    "'TV_K'", "'net_saving_with_credit'", "'net_saving_no_credit'", "'efc_per_day'",
                                    "'available_energy_fraction'", "'soh_end'", "'V_pair'", "'class_settled_vs_x0'",
                                    "'tv_per_cycle'", "'predictions_scored'", "'vs_baseline'", "'vs_notv'")),
    }
    failed = sorted(k for k, v in checks.items() if not v)
    if failed:
        raise D.Refused(f'Part C capture path missing: {failed}')
    return checks


def reference_records(data_root, hz, lattice, by_label, orc, variants):
    """The baseline, no-credit and x0 records (not re-run), located by exact recomposed eval key; record sha256."""
    N5C = _n5c()
    out = {}
    for ref, d in N5C.REFERENCES.items():
        z = by_label[d['plan']]
        opts = N5C.entry_options(orc, z, variants, None, d['tv'])
        key = N5C.compose_key(hz, lattice, z, opts)
        rp = os.path.join(data_root, d['eval_dir'], 'evaluation_record.json')
        rec = D.load_json(rp)
        if rec.get('eval_key') != key or not os.path.basename(d['eval_dir']).startswith(key[:16]):
            raise D.Refused(f'{ref}: the record {d["eval_dir"]} does not carry this configuration\'s key')
        out[ref] = {'eval_dir': d['eval_dir'], 'eval_key': key, 'record_sha256': D.sha256_file(rp),
                    'cap': rec.get('cap'), 'cycles_run': rec.get('cycles_run'), 'tv_in_objective': d['tv'],
                    'git_head_of_its_launch': d['git_head'], 'role': d['role']}
    return out


def disk_need(data_root, refs, n_eval):
    """n_eval x the measured footprint of the baseline record (eval dir + its P56A run and precheck dirs)."""
    rel = refs['baseline']['eval_dir']
    ed = os.path.join(data_root, rel)
    rec = D.load_json(os.path.join(ed, 'evaluation_record.json'))
    wd = rec.get('working_dir_ids') or {}
    size = (lambda p: sum(os.path.getsize(f) for f in D.files_under(p)) if p and os.path.isdir(p) else 0)
    run_d = os.path.join(data_root, WORK_DIR_REL, wd['run']) if wd.get('run') else None
    pre_d = os.path.join(data_root, WORK_DIR_REL, wd['precheck']) if wd.get('precheck') else None
    per = size(ed) + size(run_d) + size(pre_d)
    return {'per_evaluation_gib': per / GIB, 'eval_dir_gib': size(ed) / GIB, 'work_run_gib': size(run_d) / GIB,
            'work_precheck_gib': size(pre_d) / GIB, 'n_evaluations': n_eval, 'need_gib': n_eval * per / GIB,
            'measured_on': [rel] + [os.path.relpath(p, data_root) for p in (run_d, pre_d) if p]}


def check_outputs(data_root):
    """The C2 zero-solve check outputs: each present, all checks pass, zero solves verified, no error."""
    cpath = os.path.join(data_root, CHECKS_REL)
    out, bad = {}, []
    for n in CHECK_OUTPUTS:
        p = os.path.join(cpath, n)
        if not os.path.isfile(p):
            bad.append(f'{n} missing')
            continue
        j = D.load_json(p)
        out[n] = {'path': os.path.join(CHECKS_REL, n), 'sha256': D.sha256_file(p),
                  'n_checks': (j.get('summary') or {}).get('n_checks'), 'n_pass': (j.get('summary') or {}).get('n_pass')}
        if not ((j.get('summary') or {}).get('all_pass') is True and j.get('zero_solve_verified') is True
                and j.get('error') is None):
            bad.append(f'{n}: not all pass at zero solves')
    if bad:
        raise D.Refused(f'the Part C check outputs under {CHECKS_REL}: {bad}')
    return out


def n5_spec(*, ladder_id, oracle, test_only, data_root, predictions_path=None):
    import p515_s44_campaign_harness as H
    N5C = _n5c()
    if oracle not in ('stub_children', 'harness'):
        raise D.Refused(f'oracle {oracle!r}')
    if oracle == 'harness' and test_only:
        raise D.Refused('a harness Part C spec is a real one (not test-only)')
    if oracle == 'stub_children' and not test_only:
        raise D.Refused('a stub-children Part C spec must be test-only')
    hz, decl, variants, lattice, by_label, orc = N5C.settled_context(data_root)
    z = by_label[N5C.PLAN]
    bd = hz['by_depth']['settled']
    cfg = copy.deepcopy(bd['configuration'])
    ck = H.candidate_key(lattice.canonical_of_z(tuple(z)))
    if ck != lattice.key(tuple(z)):
        raise D.Refused('the plan\'s candidate key differs between the harness and the lattice')
    entries = []
    for label, d in N5C.ENTRIES.items():
        opts = N5C.entry_options(orc, z, variants, d['variant'], d['tv'])
        entries.append({'label': label, 'role': 'plan', 'init': d['variant'], 'rho0_scale': 1.0, 'arm': d['variant'],
                        'tag': d['tag'], 'model_variant': variants[d['variant']], 'tv_in_objective': d['tv'],
                        'options': opts, 'candidate_key': ck, 'eval_key': N5C.compose_key(hz, lattice, z, opts)})
    refs = reference_records(data_root, hz, lattice, by_label, orc, variants)
    keys = [e['eval_key'] for e in entries]
    if len(set(keys + [refs['baseline']['eval_key'], refs['notv']['eval_key']])) != len(entries) + 2:
        raise D.Refused('the entries\' keys are not distinct from each other and from the baseline / no-credit keys')
    proj = D.phase_projection_inputs(data_root)
    capture = None
    if oracle == 'harness':
        if not predictions_path:
            raise D.Refused('a real Part C spec declares its predictions slot (--predictions-path)')
        if os.path.normpath(predictions_path) != PREDICTIONS_REL:
            raise D.Refused(f'the predictions slot is {PREDICTIONS_REL}, not {predictions_path}')
        capture = capture_checklist(H, data_root)
    spec = {
        'schema': D.PILOT_SCHEMA, 'pilot_id': ladder_id, 'frozen_utc': D._utc(), 'grid': 'srp1grid',
        'test_only': bool(test_only),
        'grid_note': 'Part C selected-plan ageing entries (not a pilot): the driver\'s pilot launch path',
        'oracle': {'kind': oracle}, 'k_pilot': int(bd['cap']), 'flex_price_multiplier': D.PHASE_FLEX,
        'configuration': cfg, 'required_consecutive_cycles': hz['required_consecutive_cycles'], 'entries': entries,
        'blocks': [[e['label'] for e in entries]], 'staged_plan_label': None,
        'memory_per_slot_gib': D.PHASE_MEMORY_PER_SLOT_GIB, 'mapping': D.MAPPING_PARAMETERS,
        FIELD: {
            'plan': N5C.PLAN, 'z': list(z), 'candidate_key': ck, 'investment_cost_eur': lattice.investment_cost(tuple(z)),
            'price_level_record': D.PHASE_FLEX, 'price_level_paper': '1x', 'K': int(bd['cap']),
            'entries': {e['label']: {'tag': e['tag'], 'model_variant': e['model_variant'],
                                     'tv_in_objective': e['tv_in_objective'], 'eval_key': e['eval_key']}
                        for e in entries},
            'ess_ageing_baseline_declared': decl,
            'harness_configuration': hz,
            'references_not_rerun': refs,
            'x0_rule': 'x0 is not re-run: its settled 2x record 142a0289 carries this configuration\'s key (TV True); the '
                       'variants leave x0\'s built model unchanged (the reference-unit ladder\'s check 3, '
                       'degr_ladder_2x_checks_v1/models.json); the no-credit comparisons read F(x0) of the same record '
                       '(x0 has no storage: TV(x0) = 0), as the predictions define',
            'concurrency': len(entries),
            'ceiling': {'ceiling_h': CEILING_H, 'projected_wall_h': proj['projection_h'][P.DEPTH_SETTLED],
                        'projection_inputs': proj,
                        'rule': 'before the launch: the frozen settled-block projection (kappa psi t_300, a block of '
                                '5; a block of 3 has no more contention) <= ceiling_h; otherwise exit 6, nothing '
                                'launched'},
            'disk': disk_need(data_root, refs, len(entries)),
            'memory_rule': f'real_launch_preflight at concurrency {len(entries)} x {D.PHASE_MEMORY_PER_SLOT_GIB} GiB '
                           f'per slot (D.PHASE_MEMORY_PER_SLOT_GIB) = {len(entries) * D.PHASE_MEMORY_PER_SLOT_GIB:.2f} '
                           f'GiB available required',
            'evaluation': (f'{EVAL_MODULE} --root {ROOT_REL} --out <new dir> (reads the frozen spec, the launch record '
                           f'and manifest, the three entries, the references and the predictions file)'),
            'objective_convention': 'EUR of total discounted planning cost at K = 300, discount rate 2 %; F = I + gross '
                                    '- TV (map_record; TV = the credit at K, in the objective for A and B, a reporting '
                                    'value for C); no-credit F_noTV = I + gross; gross settlement-excluded',
            'predictions_slot': {
                'path': predictions_path, 'sha256': PREDICTIONS_SHA256 if oracle == 'harness' else None,
                'committed_in': 'bb565a37',
                'validator': 'p515_s56_fixed_plan.validate_fixed_predictions',
                'rule': 'recorded by the Planner before the freeze; --run refuses unless the file exists, is committed '
                        'clean, validates and its sha256 equals the frozen value; recorded write-once in '
                        '<root>/predictions_at_launch.json before the driver runs; --preflight-only reports it'}},
        'capture_path_checklist': capture, 'predictions_recorded_before_run': None,
        'authority': AUTHORITY, 'code_sha256': code_hashes(), 'git_head': D._git_head(data_root),
        'interpreter': sys.executable}
    if oracle == 'harness':
        spec[FIELD]['c2_checks'] = check_outputs(data_root)
        st = predictions_status(spec, data_root, require=True)
        spec[FIELD]['predictions_slot']['status_at_freeze'] = st
    return spec


def freeze_scans(spec, root, data_root):
    """At freeze: the entries' keys against every committed campaign / search / phase / pilot spec and launch record
    (this root excluded, W105), and against every evaluation_record.json under data/SRP1/Results (raw text)."""
    keys = {e['eval_key'] for e in spec['entries']}
    res = D.collision_scan(D.committed_spec_files(data_root), keys, root)
    if res['refusals']:
        raise D.Refused(res['refusals'])
    disk = D.confirm_disk_key_scan(data_root, D.CONFIRM_DISK_SCAN_REL, sorted(keys))
    if disk['hits']:
        raise D.Refused(f"evaluation(s) of the entry keys already exist on disk: {disk['hits']}")
    return {'n_files_scanned': res['n_files_scanned'], 'n_excluded_own_root': len(res['excluded_own_root']),
            'collisions': res['collisions'], 'disk_key_scan': disk,
            'scope': 'git ls-files data/SRP1/Results: campaign_spec_* / search_spec_* / phase_spec_* / pilot_spec_* / '
                     'launches/launch_*.json, this root excluded; raw scan of evaluation_record.json under '
                     'data/SRP1/Results'}


# ======================================================================================================================
#  the launch checks (before the driver's --pilot-run)
# ======================================================================================================================
def is_n5(spec):
    return isinstance((spec or {}).get(FIELD), dict)


def predictions_status(spec, data_root, require):
    """The predictions slot: exists, committed clean, valid (key M), sha256 == the frozen value. `require` False
    (--preflight-only): reported, never refused."""
    import p515_s56_fixed_plan as FP
    slot = spec[FIELD]['predictions_slot']
    path = os.path.join(data_root, slot['path'])
    out = {'path': slot['path'], 'exists': os.path.isfile(path), 'sha256_frozen': slot.get('sha256')}
    problems = []
    if not out['exists']:
        problems.append(f"predictions file {slot['path']} does not exist")
    else:
        out['sha256'] = D.sha256_file(path)
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', '--', slot['path']], cwd=data_root,
                                 capture_output=True, text=True).returncode == 0
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', slot['path']], cwd=data_root,
                               capture_output=True, text=True).stdout.strip()
        out.update(committed=tracked, clean=not dirty)
        if not tracked or dirty:
            problems.append(f"predictions file {slot['path']} is not committed clean")
        if out['sha256'] != slot.get('sha256'):
            problems.append(f"predictions sha256 {out['sha256'][:12]} != the frozen {str(slot.get('sha256'))[:12]}")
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


def launch_checks(root, data_root, preflight_only=False):
    _sp, sha, spec = D.load_pilot_spec(root)
    if not is_n5(spec):
        raise D.Refused(f'{root}: not a Part C spec (no {FIELD!r} field)')
    drift = {k: (v[:12] if v else v) for k, v in spec['code_sha256'].items()
             if D.sha256_file(os.path.join(CODE_ROOT, k)) != v}
    if drift:
        raise D.Refused(f'code drift against the frozen code_sha256: {sorted(drift)}')
    if spec['oracle']['kind'] == 'harness':
        r = subprocess.run(['git', 'status', '--porcelain', '--', *OWN_FILES], cwd=CODE_ROOT, capture_output=True,
                           text=True)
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
    guard = SolveProfileGuard(permitted=(), label='P5.15 S56 Part C parent (never solves)').install()
    code = D.EXIT_FAILED
    try:
        if args.freeze:
            if not args.ladder_id or not args.oracle:
                raise D.Refused('--freeze needs --ladder-id and --oracle')
            spec = n5_spec(ladder_id=args.ladder_id, oracle=args.oracle, test_only=args.test_only,
                           data_root=data_root, predictions_path=args.predictions_path)
            spec['collision_scan'] = freeze_scans(spec, root, data_root)
            path, digest = D.pilot_freeze(root, spec)
            D._log(f'Part C frozen {path} ({digest}): block {spec["blocks"]}; keys '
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
    fails = list(guard.verify(0))
    for mod in ('p515_s56_degr_ladder_n5_checks', 'p515_s56_degr_ladder_checks'):   # their import-time guards
        if sys.modules.get(mod) is not None:
            fails += list(sys.modules[mod].GUARD.verify(0))
    if fails:
        D._log(f'SOLVE GUARD FAILED: {fails}')
        code = D.EXIT_FAILED
    return code


if __name__ == '__main__':
    sys.exit(main())
