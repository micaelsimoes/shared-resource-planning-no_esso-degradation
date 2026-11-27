"""P5.15 S56 FIXED-PLAN SETTLED LAUNCHES -- the confirmation-only phase mode of `p515_s56_search_driver` (TASKS.md step 6a)
generalised to fixed plans at a declared price level and terminal-value flag (TASKS.md "Order (author, 2026-11-26, on
report (ii))" step 6f; "Author decisions (2026-11-26, later)": the 2x no-TV settled run (6d) and the price-level ladder
at 1.5x and 3x, option (c)).

ONE launch = ONE settled block of exactly the declared plans (<= 5, the declared order), K = K_EV = 300, the settled
configuration of the 1x / 2x phases (spec feb487b7 / 600bbceb: stop-disabled + pricing capture, rho0 x 1, the EV
instance) with
  - the declared price level `flex_price_multiplier` in FIXED_FLEX_LEVELS = {1.0, 1.5, 2.0, 3.0} at both depths;
  - the declared `s56_terminal_value_in_objective` flag (True = as of record; False = the no-TV re-optimisation).
The reference of every dF_set is a declared label: either one of the plans (its settled run is in the block: the
ladders' x0, the no-TV run's n5_y2030_p1_e4) or x0 served from ONE declared cache root by exact eval key (the 6a form).
An exit record is served (and the exit-view check / offsets reported) only where the cache root holds one; with no cache
root there is no exit record and no exit-view check.
No-TV (tv False): the (i) settled records of the same plans at the same price level (TV True) are located in declared
COMPARISON roots, read for the report only and NEVER served: the spec declares no cache source, and the isolation is
proven at the freeze, at zero solves, on every plan (`tv_comparison_index`).

WHY A SEPARATE MODULE (Worker's decision, logged in the ready report): every --phase-run refuses on code drift against
the spec's frozen `code_sha256`, which holds the driver's sha256. The frozen 6a spec (phase1x_ev_confirm_v1 /
c01db7c8, queued first, not yet launched) froze the driver of 6a249e3d; an edit of p515_s56_search_driver.py would make
that launch refuse (exit 2). So the driver is NOT edited: this module imports it and, for specs that carry
`phase.fixed_plan` ONLY, routes five of its module-level functions to the fixed-plan versions below (`install`):
  code_hashes                    + this module's sha256 (the fixed-plan specs freeze it; drift on this file refuses)
  verify_predecessors_at_launch  + the fixed-plan launch checks (cache root and comparison roots re-verified, this
                                   module committed clean for a real spec)
  _phase_initial, _phase_stepper the fixed-plan state and decision function (`fixed_step`)
  _write_phase_results           the fixed-plan report and prediction inputs
Every other spec runs the driver's own functions unchanged (each wrapper delegates). The launch path is therefore the
driver's own, tested `phase_run` (lock, code-drift refusal, hash-chained launch records and manifests, interruption
handling and resume, the ceiling, --preflight-only, write-once results) and `HarnessOracle` (keys recomputed, per-child
stdout / stderr), with mapping v2. The frozen 6a spec keeps running from `p515_s56_search_driver.py` directly.

CLI
  --fixed-freeze --root R --phase-id ID --oracle harness|stub_children [--test-only --phase-test-config F]
      --flex M --tv-in-objective true|false --label L (x1..5, launch order) --reference L
      [--cache-root ROOT] [--comparison-root ROOT ...] [--predictions F] [--arm A]
  --phase-run --root R [--take-over-stale-lock] [--preflight-only --out D] [--lock-path P (test-only)]
      (passed to the driver's main with the routing installed; no other driver mode is accepted here)
EXIT CODES (as the phase): 0 complete; 5 a plan not settled (review, the must-hold stop); 6 ceiling; 2 refused (nothing
written); 1 crash.
"""

import argparse
import copy
import json
import os
import subprocess
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

MODULE_NAME = os.path.basename(os.path.abspath(__file__))
FIXED_FIELD = 'fixed_plan'
FIXED_STATE_SCHEMA = 'p515_s56_fixed_plan_state_v1'
FIXED_FLEX_LEVELS = (1.0, 1.5, 2.0, 3.0)
FIXED_CEILING_H = 4.0          # the CLAUDE.md threshold above which a run is the author's (as 6a)
FIXED_N_PLANS_REAL = 5
MUST_HOLD_ID = 'M'             # every real fixed-plan predictions file carries the must-hold prediction under 'M'
TERMINATIONS = D.CONFIRM_TERMINATIONS   # ('confirmation_complete', 'confirmation_not_all_settled'): exit 0 / 5 by the
#                                         driver's own _phase_code (the second is in CONFIRM_REVIEW_TERMINATIONS)
FLOOR_ACTIVE_TOL = 1e-6        # p515_g_g1_g4_admm_gates SoH-floor sidecar rule: active iff |SoH - soh_min| <= 1e-6
AUTHORITY = [
    'TASKS.md "Order (author, 2026-11-26, on report (ii))" step 6f: fixed-plan settled launches (extend the 6a fixed-'
    'list confirmation mode: declared price level {1.5, 3.0} and TV-in-objective off; one frozen spec per launch; new '
    'roots; cache isolation asserted)',
    'TASKS.md "Author decisions (2026-11-26, later)": (1) 2x no-TV settled run (6d) authorized; (2) price-level '
    'sensitivity option (c): fixed-plan settled ladder at 1.5x and 3x',
    'configuration: the settled configuration of phase1x_ev_v1/phase_spec_feb487b7.json and phase2x_ev_v3/'
    'phase_spec_600bbceb.json (stop-disabled + pricing capture, rho0 x 1, K_EV 300) at the declared price level and TV '
    'flag; mapping v2 with the extended solve-count reconciliation (4030508f) and the identity tolerance (28ce9f08)',
    'S56_PLAN_v4_1.md section 3 (the settled rule, P.classify_settled)']

_ORIG = {}


# ======================================================================================================================
#  routing (section "WHY A SEPARATE MODULE")
# ======================================================================================================================
def is_fixed(spec):
    return bool(((spec or {}).get('phase') or {}).get(FIXED_FIELD))


def _code_hashes():
    out = _ORIG['code_hashes']()
    out[MODULE_NAME] = D.sha256_file(os.path.abspath(__file__))
    return out


def _verify_predecessors_at_launch(spec, data_root):
    _ORIG['verify_predecessors_at_launch'](spec, data_root)
    if is_fixed(spec):
        verify_fixed_at_launch(spec, data_root)


def _phase_initial(spec):
    return fixed_initial_state(spec) if is_fixed(spec) else _ORIG['_phase_initial'](spec)


def _phase_stepper(spec):
    return fixed_step if is_fixed(spec) else _ORIG['_phase_stepper'](spec)


def _write_phase_results(root, spec, spec_sha, state, records, chain, hooks, data_root):
    if not is_fixed(spec):
        return _ORIG['_write_phase_results'](root, spec, spec_sha, state, records, chain, hooks, data_root)
    rep = fixed_terminal_report(spec, state, records)
    pin = fixed_prediction_inputs(spec, rep, root, chain)
    payload = {'schema': D.PHASE_RESULTS_SCHEMA, 'phase_id': spec['phase_id'], 'phase_spec_sha256': spec_sha,
               'oracle': spec['oracle'], 'n_launches': len(chain),
               'last_launch_manifest_sha256': chain[-1]['manifest_sha256'] if chain else None,
               'report': rep, 'hours': D.phase_hours(root, len(chain)), 'prediction_inputs': pin, 'state': state,
               'objective_convention': ('F = I(x) + gross_operational_cost - TV credit (oracle mapping '
                                        f'{D.MAPPING_SCHEMA}), EUR of total discounted planning cost; with the TV flag '
                                        'False the credit is the reporting credit production still evaluates (not in '
                                        'the objective): F_noTV = I(x) + gross is in prediction_inputs'
                                        if spec['oracle']['kind'] == 'harness' else
                                        'SYNTHETIC values (stub-children oracle)')}
    res = os.path.join(root, D.PHASE_RESULTS_FILE)
    sha = D.write_once_json(res, payload)
    hooks.at('after_results')
    D.write_once_json(os.path.join(root, D.PHASE_RESULTS_MANIFEST), {D.PHASE_RESULTS_FILE: sha})
    D._log(f'phase terminated: {state["termination"]["reason"]}; results written')


_ROUTED = {'code_hashes': _code_hashes, 'verify_predecessors_at_launch': _verify_predecessors_at_launch,
           '_phase_initial': _phase_initial, '_phase_stepper': _phase_stepper,
           '_write_phase_results': _write_phase_results}


def install():
    """Route the five driver functions (idempotent). -> the names routed."""
    for name, fn in _ROUTED.items():
        cur = getattr(D, name)
        if cur is fn:
            continue
        _ORIG[name] = cur
        setattr(D, name, fn)
    return sorted(_ROUTED)


def installed():
    return all(getattr(D, n) is fn for n, fn in _ROUTED.items())


# ======================================================================================================================
#  configuration
# ======================================================================================================================
def fixed_flex_level(flex_price):
    if isinstance(flex_price, bool) or not isinstance(flex_price, (int, float)) or \
            float(flex_price) not in FIXED_FLEX_LEVELS:
        raise D.Refused(f'fixed-plan price level {flex_price!r} not in {FIXED_FLEX_LEVELS}')
    return float(flex_price)


def fixed_harness_config(data_root, flex_price, tv_in_objective):
    """The settled / exit harness configuration at the declared price level and TV flag. At (1.0 or 2.0, TV True) it IS
    the driver's `phase_harness_config` (the 1x / 2x phases' field, unchanged). Otherwise: the 2x configuration (the
    pilot x0_i1 entry, unchanged) with `flex_price_multiplier` set to the level and `s56_terminal_value_in_objective` set
    to the flag at both depths; nothing else changed."""
    import p515_s44_campaign_harness as H
    flex = fixed_flex_level(flex_price)
    if not isinstance(tv_in_objective, bool):
        raise D.Refused(f'the TV flag must be a bool, got {tv_in_objective!r}')
    if flex in D.PHASE_FLEX_LEVELS and tv_in_objective:
        return D.phase_harness_config(data_root, flex)
    hz = D.phase_harness_config(data_root, D.PHASE_FLEX)
    for d in P.DEPTHS:
        eo = hz['by_depth'][d]['entry_options']
        if eo.get(H.S56_TV_IN_OBJECTIVE_KEY) is not True or eo.get('flex_price_multiplier') != D.PHASE_FLEX:
            raise D.Refused('the 2x phase configuration is not TV-in-objective True at 2.0')
        eo['flex_price_multiplier'] = flex
        eo[H.S56_TV_IN_OBJECTIVE_KEY] = tv_in_objective
    hz['source']['fixed_plan'] = (f'TASKS 6f: flex_price_multiplier set to {flex:g} and {H.S56_TV_IN_OBJECTIVE_KEY} '
                                  f'set to {tv_in_objective} at both depths (the pilot ran at {D.PHASE_FLEX:g}, TV '
                                  f'True); nothing else changed')
    return hz


def declared_levels(hz):
    """(price level, TV flag) of a harness configuration, equal at both depths; raises Refused otherwise."""
    import p515_s44_campaign_harness as H
    lv = {(hz['by_depth'][d]['entry_options'].get('flex_price_multiplier'),
           hz['by_depth'][d]['entry_options'].get(H.S56_TV_IN_OBJECTIVE_KEY)) for d in P.DEPTHS}
    if len(lv) != 1:
        raise D.Refused(f'price level / TV flag differ across depths: {sorted(map(str, lv))}')
    return lv.pop()


def harness_acceptance(data_root, flex_price, tv_in_objective, scratch_dir, lattice=None, zs=None):
    """Zero solves: the harness accepts the configuration on S56 EV entries -- `freeze_campaign_spec` freezes the
    entries of `zs` (default x0) at both depths in `scratch_dir` (outside the repository; the caller removes it) and every
    key recomputes with `compose_eval_key`; the parent-side validators accept the multiplier and the TV flag. -> record;
    raises Refused on any refusal."""
    import p515_s44_campaign_harness as H
    lattice = lattice or D.build_lattice(data_root)[0]
    hz = fixed_harness_config(data_root, flex_price, tv_in_objective)
    zs = [tuple(z) for z in (zs or [lattice.x0()])]
    spec = {'harness': hz, 'oracle': {'kind': 'harness'}, 'search_id': 'acceptance', 'arm': 'acceptance',
            'mapping': D.MAPPING_PARAMETERS}
    orc = D.HarnessOracle(spec, lattice, lock_path=None)
    out = {'flex_price_multiplier': flex_price, 'tv_in_objective': tv_in_objective, 'by_depth': {}}
    try:
        out['validate_flex_price_multiplier'] = H.validate_flex_price_multiplier(flex_price)
        out['flex_price_multiplier_in_key'] = H.flex_price_multiplier_in_key(flex_price)
        out['validate_s56_ev_plan'] = H.validate_s56_ev_plan(orc.entry_options(zs[0], P.DEPTH_SETTLED))
        out['s56_ev_plan_in_key'] = H.s56_ev_plan_in_key(out['validate_s56_ev_plan'])
        for d in P.DEPTHS:
            bd = hz['by_depth'][d]
            cands = [(D.eval_label(lattice, z, d, 'acceptance'), None, orc.entry_options(z, d)) for z in zs]
            cfg = dict(copy.deepcopy(bd['configuration']), name=f'fixed-plan harness acceptance {d} (zero solves)')
            _sp, sha, hspec = H.freeze_campaign_spec(os.path.join(scratch_dir, d), f'fixed_plan_acceptance_{d}', cands,
                                                     cfg, bd['cap'], 1, AUTHORITY,
                                                     required_consecutive_cycles=hz['required_consecutive_cycles'],
                                                     extra={'test_only_probe': 'fixed-plan harness acceptance'})
            ents = hspec['candidates']
            out['by_depth'][d] = {
                'frozen': True, 'campaign_spec_sha256': sha,
                'keys_recompute': [e['eval_key'] for e in ents] == [orc.eval_key(z, d) for z in zs],
                'eval_keys16': [e['eval_key'][:16] for e in ents],
                'flex_in_entries': [e.get('flex_price_multiplier') for e in ents],
                'flex_label_in_entries': [e.get('flex_price_label') for e in ents]}
    except Exception as error:   # any refusal of the harness (ValueError, RuntimeError, ...)
        raise D.Refused(f'the harness refuses price level {flex_price} / TV {tv_in_objective}: '
                        f'{type(error).__name__}: {error}')
    out['accepted'] = all(v['frozen'] and v['keys_recompute'] for v in out['by_depth'].values())
    return out


# ======================================================================================================================
#  the comparison records of a no-TV spec (read only; never served)
# ======================================================================================================================
def _root_records(absr):
    """Every record of the COMPLETE launches of a phase root, each launch record's hash checked against its manifest
    and each record file's hash against the launch record. -> [(launch, record)]; raises Refused."""
    _idx, complete = D._complete_indices(absr)
    out = []
    for n in complete:
        _ldir, rec_p, man_p = D.launch_paths(absr, n)
        man = D.load_json(man_p)
        if man.get(os.path.relpath(rec_p, absr)) != D.sha256_file(rec_p):
            raise D.Refused(f'{absr} launch {n}: the manifest does not hold the launch record hash')
        for r in D.load_json(rec_p).get('records') or []:
            rf = os.path.join(absr, r['record_file'])
            if not os.path.isfile(rf) or D.sha256_file(rf) != r['record_sha256']:
                raise D.Refused(f'{absr} launch {n}: record file of {r["eval_dir"]} does not hold its hash')
            out.append((n, r))
    return out


def tv_comparison_index(spec, orc, lattice, data_root, roots, plans, hz_i=None):
    """No-TV spec (tv False): the (i) records -- the same plans, the same price level, TV True -- in the declared roots,
    and the isolation proof (module docstring). Each plan must have exactly one (i) settled record (else Refused: the
    Planner's stop). Isolation, per plan and depth: the no-TV key != the (i) key; the no-TV key == the key of the entry
    WITHOUT the TV option (the harness keys the flag only when True); no record of the comparison roots carries any
    no-TV key; and the spec declares no cache source (checked by the caller)."""
    import p515_s44_campaign_harness as H
    flex, tv = declared_levels(spec['harness'])
    if tv is not False:
        raise D.Refused('a comparison index is for a no-TV spec')
    hz_i = copy.deepcopy(hz_i) if hz_i is not None else fixed_harness_config(data_root, flex, True)
    if declared_levels(hz_i) != (flex, True):
        raise D.Refused(f'the comparison configuration declares {declared_levels(hz_i)}, not ({flex}, True)')
    strip = (lambda hz: {d: {'cap': hz['by_depth'][d]['cap'], 'configuration': hz['by_depth'][d]['configuration'],
                             'entry_options': {k: v for k, v in hz['by_depth'][d]['entry_options'].items()
                                               if k != H.S56_TV_IN_OBJECTIVE_KEY}} for d in P.DEPTHS})
    if P.canonical_json(strip(hz_i)) != P.canonical_json(strip(spec['harness'])):
        raise D.Refused('the comparison configuration differs from this spec\'s in more than the TV flag')
    orc_i = D.HarnessOracle(dict(spec, harness=hz_i), lattice, lock_path=None)
    hz_abs = copy.deepcopy(spec['harness'])
    for d in P.DEPTHS:
        hz_abs['by_depth'][d]['entry_options'].pop(H.S56_TV_IN_OBJECTIVE_KEY, None)
    orc_abs = D.HarnessOracle(dict(spec, harness=hz_abs), lattice, lock_path=None)
    roots_rec, all_recs = [], []
    for rel in roots:
        absr = rel if os.path.isabs(rel) else os.path.join(data_root, rel)
        sp, digest, rspec = D.load_phase_spec(absr)
        if P.canonical_json(rspec.get('harness')) != P.canonical_json(hz_i):
            raise D.Refused(f'comparison root {rel}: its harness configuration is not the (i) configuration at '
                            f'{flex:g} (TV True)')
        recs = _root_records(absr)
        roots_rec.append({'root': os.path.relpath(absr, data_root), 'phase_spec': os.path.basename(sp),
                          'spec_sha256': digest, 'n_complete_launches': len(D._complete_indices(absr)[1]),
                          'n_records': len(recs)})
        all_recs += [(os.path.relpath(absr, data_root), n, r) for n, r in recs]
    S, E = P.DEPTH_SETTLED, P.DEPTH_EXIT
    notv_keys = {orc.eval_key(p['z'], d) for p in plans for d in P.DEPTHS}
    carried = sorted({r['eval_key'][:16] for _rt, _n, r in all_recs} & {k[:16] for k in notv_keys})
    rows, missing, iso = [], [], []
    for p in plans:
        z = tuple(p['z'])
        k_i = orc_i.eval_key(z, S)
        hits = [(rt, n, r) for rt, n, r in all_recs if tuple(r['z']) == z and r['depth'] == S and r['eval_key'] == k_i]
        per = {d: {'no_tv': orc.eval_key(z, d), 'tv_true': orc_i.eval_key(z, d), 'tv_absent': orc_abs.eval_key(z, d)}
               for d in P.DEPTHS}
        iso.append({'label': p['label'],
                    'keys16': {d: {k: v[:16] for k, v in per[d].items()} for d in P.DEPTHS},
                    'no_tv_differs_from_tv_true': all(per[d]['no_tv'] != per[d]['tv_true'] for d in P.DEPTHS),
                    'no_tv_equals_tv_absent': all(per[d]['no_tv'] == per[d]['tv_absent'] for d in P.DEPTHS)})
        if len(hits) != 1:
            missing.append(f"{p['label']}: {len(hits)} (i) settled record(s) at {flex:g} in {list(roots)} (needs one)")
            continue
        rt, n, r = hits[0]
        s = r['summary']
        rows.append({'label': p['label'], 'z': list(z), 'root': rt, 'launch': n,
                     'eval_dir': os.path.join(rt, r['eval_dir']), 'tv_true_settled_key': k_i,
                     'record_sha256': r['record_sha256'], 'status': s.get('status'), 'F_set': s.get('F'),
                     'V': s.get('V'), 'gates_pass': s.get('gates_pass'), 'I': s.get('I')})
    if missing:
        raise D.Refused(missing)
    bad = [x['label'] for x in iso if not (x['no_tv_differs_from_tv_true'] and x['no_tv_equals_tv_absent'])]
    if bad or carried:
        raise D.Refused(f'cache isolation does not hold: keys {bad}; no-TV keys carried by comparison records {carried}')
    return {'kind': 'tv_true_comparison', 'price_level': flex, 'roots': roots_rec, 'records': rows,
            'comparison_harness': hz_i, 'differs_from_this_spec_only_in': H.S56_TV_IN_OBJECTIVE_KEY,
            'isolation': {'per_plan': iso, 'no_tv_keys_carried_by_comparison_records': carried,
                          'harness_rule': 'p515_s44_campaign_harness.s56_ev_plan_in_key keys the TV flag only when '
                                          'True: the no-TV key is the key of the entry without the flag and differs '
                                          'from the (i) key',
                          'served': 'never: the spec declares no cache source; the records are read for the report'},
            'rule': 'read only, for the report; never served as a record of this spec'}


# ======================================================================================================================
#  the spec
# ======================================================================================================================
def fixed_capture_checklist(H):
    """Rule eleven: the 1x phase checklist (mapping, guards, leak, the price-level read-back, the ESSO reconciliation)
    plus the paths the fixed-plan predictions read."""
    import inspect
    checks = dict(D.phase_capture_checklist(H, price_level_1x=True))
    rep = inspect.getsource(fixed_terminal_report)
    pin = inspect.getsource(fixed_prediction_inputs)
    tc = inspect.getsource(terminal_components)
    hsrc = inspect.getsource(H)
    checks.update({
        'fixed: F_set, dF_set vs the reference, P.classify_settled, V_pair, gates per plan': "'dF_set'" in rep
        and 'P.classify_settled(' in rep and "'V_pair'" in rep and "'gates_pass'" in rep,
        'fixed: every pair difference among the plans with its V_pair': "'pairs'" in rep and 'P.v_pair(' in rep,
        'fixed: the exit-view check where an exit record exists': 'P.exit_view_check(' in rep,
        'fixed: P-c inputs per evaluation (exit code, local-solve failures, reconciliation, cycles_run, cap)':
            "'exit_code'" in pin and "'local_solve_failures'" in pin and "'reconciliation_holds'" in rep
            and "'cycles_run'" in pin and "'cap'" in pin,
        'fixed: I, gross and the TV credit at K per plan (F_noTV = I + gross; S over the last W of I + gross)':
            "'gross_operational_cost'" in tc and "'terminal_salvage_value'" in tc and "'F_noTV'" in tc
            and "'S_noTV'" in tc and 'gross_operational_cost' in H.PER_CYCLE_TRAJECTORY_FIELDS
            and 'terminal_salvage_value' in H.PER_CYCLE_TRAJECTORY_FIELDS,
        'fixed: realized SoH per cohort and whether the floor binds (SoH-floor sidecar at K)':
            "'soh_floor_sidecar_baseline.jsonl'" in tc and "'es_soh_per_unit_cumul'" in tc
            and "'soh_floor_sidecar_baseline.jsonl'" in hsrc and 'per_cohort_throughput' in H.S56_COST_BREAKDOWN_FIELDS,
        'fixed: the cohort complementarity diagnostic (within-cohort simultaneity, leak_detector) per plan':
            "'leak_detector'" in tc and 'leak_detector' in H.S56_COST_BREAKDOWN_FIELDS,
        'fixed: the TV flag applied and read back in the child (settings_ok)':
            "after['salvage_value_in_objective'] == declared.get(S56_TV_IN_OBJECTIVE_KEY" in hsrc,
    })
    failed = sorted(k for k, v in checks.items() if not v)
    if failed:
        raise D.Refused(f'fixed-plan capture path missing: {failed}')
    return checks


def validate_fixed_predictions(pred):
    if not isinstance(pred, dict) or not isinstance(pred.get('predictions'), dict):
        raise D.Refused('the predictions file must hold {"predictions": {...}}')
    D.validate_phase_predictions(pred, tuple(pred['predictions']))
    if MUST_HOLD_ID not in pred['predictions']:
        raise D.Refused(f'the predictions carry no must-hold prediction {MUST_HOLD_ID!r}')
    return pred


def fixed_spec(*, phase_id, oracle, test_only, data_root, labels, reference, flex_price, tv_in_objective,
               cache_roots=(), comparison_roots=(), predictions=None, test_config=None, arm=None):
    """Build the fixed-plan spec (module docstring). Real: oracle 'harness', not test-only, exactly 5 plans, e_EV
    17,494 EUR, K_EV 300, ceiling 4 h, the predictions with the must-hold 'M', the disk scan of data/SRP1/Results.
    Test-only: 'stub_children' with a test config (harness, landscape, k_ev, ceiling_h, disk_scan_root)."""
    import p515_s44_campaign_harness as H
    install()   # the spec freezes this module's sha256 with the driver's (code_hashes routed)
    flex = fixed_flex_level(flex_price)
    if not isinstance(tv_in_objective, bool):
        raise D.Refused(f'the TV flag must be a bool, got {tv_in_objective!r}')
    tc = copy.deepcopy(test_config or {})
    if oracle not in ('stub_children', 'harness'):
        raise D.Refused(f'a fixed-plan launch runs harness children: oracle {oracle!r} refused')
    if oracle == 'harness' and (test_only or tc):
        raise D.Refused('a harness fixed-plan spec is a real one: not test-only, no test config')
    if oracle != 'harness' and not test_only:
        raise D.Refused('a stub-children fixed-plan spec must be test-only')
    cache_roots, comparison_roots = list(cache_roots), list(comparison_roots)
    if len(cache_roots) > 1:
        raise D.Refused(f'a fixed-plan spec declares at most one cache root, got {len(cache_roots)}')
    if comparison_roots and tv_in_objective:
        raise D.Refused('comparison roots are for a no-TV spec (the (i) records of the same plans)')
    if not tv_in_objective and cache_roots:
        raise D.Refused('a no-TV spec declares no cache root (no record may be served for a no-TV key)')
    lattice, inst = D.build_lattice(data_root)
    labels = [str(v) for v in labels]
    domain = D.enumerate_domain(lattice)
    by_label = {lattice.label(z): z for z in domain}
    x0 = lattice.x0()
    bad = []
    unknown = [v for v in labels + [reference] if v not in by_label]
    if unknown:
        bad.append(f'labels not in the domain (I(x) <= B and the C5 rules): {unknown}')
    if len(set(labels)) != len(labels):
        bad.append(f'duplicate labels: {labels}')
    if not 1 <= len(labels) <= P.BLOCK:
        bad.append(f'{len(labels)} plans: one block holds 1..{P.BLOCK}')
    if not test_only and len(labels) != FIXED_N_PLANS_REAL:
        bad.append(f'a real fixed-plan launch holds exactly {FIXED_N_PLANS_REAL} plans, got {len(labels)}')
    ref_in_plans = reference in labels
    if not ref_in_plans and not (cache_roots and reference == lattice.label(x0)):
        bad.append(f'the reference {reference!r} is neither a plan of the block nor x0 served from a cache root')
    if bad:
        raise D.Refused(bad)
    zs = [by_label[v] for v in labels]
    why = {v: lattice.reasons(z) for v, z in zip(labels, zs) if lattice.reasons(z)}
    if why:
        raise D.Refused(f'inadmissible plans: {why}')
    proj = D.phase_projection_inputs(data_root)
    e_ev = float(tc.get('e_ev', proj['e_EV']))
    k_ev = int(tc.get('k_ev', D.PHASE_K_EV))
    ceiling_h = float(tc.get('ceiling_h', FIXED_CEILING_H))
    if not test_only and (round(e_ev) != D.PHASE_E_EV_ROUNDED or k_ev != D.PHASE_K_EV or ceiling_h != FIXED_CEILING_H):
        raise D.Refused('a real fixed-plan launch uses e_EV 17,494 EUR, K_EV 300 and the 4 h ceiling')
    tag = {1.0: '1x', 1.5: '1p5x', 2.0: '2x', 3.0: '3x'}[flex]
    spec = {
        'schema': D.PHASE_SPEC_SCHEMA, 'phase_id': phase_id, 'search_id': phase_id,
        'arm': arm or (f'ev_{tag}' + ('' if tv_in_objective else '_notv')), 'frozen_utc': D._utc(),
        'authority': AUTHORITY, 'test_only': bool(test_only),
        'start': {'name': 'reference', 'z': list(by_label[reference]), 'label': reference,
                  'key': lattice.key(by_label[reference]),
                  'note': 'the reference of every dF_set (a plan of the block, or x0 served from the cache root)'},
        'policy': {'R': P.R_EUR, 'e_ev': e_ev, 'k_ev': k_ev, 'block': P.BLOCK,
                   'classification': 'P.classify_settled(x settled, reference settled) -- plan v4.1 section 3: '
                                     'improver dF_set <= -R, worse dF_set >= R, each with V_pair <= R/4, A_sum <= R/2 '
                                     'and every gate of both passing; otherwise unresolved; not_settled / harness_error '
                                     'listed. Beside it the dF-only band and every pair difference with its V_pair',
                   'exit_view_check': 'record, only where the cache root holds an exit record of the plan',
                   'note': 'R, e_EV and K_EV as the 1x / 2x phases (the cache root\'s when one is declared)'},
        'phase': {
            'x0': list(x0), 'pilot_exit_views': False,
            'ceiling': {'ceiling_h': ceiling_h, 'raised_by_continuation': None, 'carried_h': 0.0,
                        'projection_h': proj['projection_h'], 'projection_inputs': proj,
                        'simulated_walls': bool(test_only and tc.get('simulated_walls', True)),
                        'rule': ('before the block: cumulative measured hours (completed launch walls + interrupted '
                                 'launch walls) + projected wall of the block (max(frozen settled projection, largest '
                                 'measured wall of a completed launch at that depth)) <= ceiling_h; otherwise exit 6 '
                                 'with an hours summary; ceiling 4 h = the CLAUDE.md threshold of an author-level run')},
            'exit_codes': {'more_work': D.EXIT_SUSPENDED, 'complete': D.EXIT_TERMINATED, 'review': D.EXIT_REVIEW,
                           'ceiling': D.EXIT_CEILING, 'refused': D.EXIT_REFUSED, 'crash': D.EXIT_FAILED},
            'review_stops': list(D.CONFIRM_REVIEW_TERMINATIONS)},
        'instance': inst, 'domain_size': D.DOMAIN_SIZE, 'oracle': {'kind': oracle}, 'mapping': D.MAPPING_PARAMETERS,
        'cache_sources': [], 'code_sha256': D.code_hashes(), 'git_head': D._git_head(data_root),
        'interpreter': sys.executable,
        'predecessors': {'unlaunched': [], 'continuation': [], 'rule': 'none (a fixed-plan spec declares at most one '
                                                                        'cache root and, no-TV, comparison roots)'}}
    if oracle == 'harness':
        validate_fixed_predictions(predictions)
        spec['harness'] = fixed_harness_config(data_root, flex, tv_in_objective)
        spec['capture_path_checklist'] = fixed_capture_checklist(H)
        spec['predictions_recorded_before_run'] = predictions
        spec['oracle']['precached'] = []
    else:
        cspec = None
        if cache_roots:
            cabs = cache_roots[0] if os.path.isabs(cache_roots[0]) else os.path.join(data_root, cache_roots[0])
            cspec = D.load_phase_spec(cabs)[2]
        if cspec is not None:   # the cache root's landscape, so its records re-derive identically
            spec['oracle'].update({k: copy.deepcopy(cspec['oracle'][k]) for k in ('seed', 'target', 'alpha', 'f0')})
            knobs = copy.deepcopy((cspec['oracle'] or {}).get('knobs') or {})
        else:
            land = tc.get('landscape') or {}
            spec['oracle'].update({'seed': str(land.get('seed', 'fixed')),
                                   'target': [int(v) for v in land.get('target', list(x0))],
                                   'alpha': float(land.get('alpha', 30000.0)), 'f0': float(land.get('f0', 810.0e6))})
            knobs = copy.deepcopy(land.get('knobs') or {})
        for k, v in (tc.get('extra_knobs') or {}).items():
            knobs[k] = copy.deepcopy(v)
        spec['oracle'].update({'knobs': knobs, 'precached': [],
                               'note': 'SYNTHETIC VALUES -- the landscape of the test config (or of the cache root)'})
        hc = copy.deepcopy(tc['harness'])
        if hc['by_depth']['settled']['cap'] != k_ev:
            raise D.Refused('stub fixed-plan spec: the settled cap must equal K_EV')
        spec['harness'] = hc
    if declared_levels(spec['harness']) != (flex, tv_in_objective):
        raise D.Refused(f'the harness configuration declares {declared_levels(spec["harness"])}, not '
                        f'({flex}, {tv_in_objective})')
    orc = D.HarnessOracle(spec, lattice, lock_path=None)
    S, E = P.DEPTH_SETTLED, P.DEPTH_EXIT
    idx = {}
    if cache_roots:
        src = D.confirm_cache_source(orc, data_root, cache_roots[0])
        spec['cache_sources'] = [src]
        idx = {(tuple(e['z']), e['depth']): e for e in src['entries']}
        pre = [f"{v}: a settled record already exists in the cache root ({idx[(tuple(z), S)]['eval_dir']})"
               for v, z in zip(labels, zs) if (tuple(z), S) in idx]
        if not ref_in_plans and (tuple(x0), S) not in idx:
            pre.append('the reference x0 has no settled record in the cache root')
        if pre:
            raise D.Refused(pre)
    plans = [{'label': v, 'z': list(z), 'key': lattice.key(tuple(z)), 'investment_cost_eur': lattice.investment_cost(z),
              'settled_eval_key': orc.eval_key(z, S), 'exit_eval_key': orc.eval_key(z, E),
              'exit_cache_eval_dir': (idx.get((tuple(z), E)) or {}).get('eval_dir')}
             for v, z in zip(labels, zs)]
    scan_rel = D.CONFIRM_DISK_SCAN_REL if not test_only else tc.get('disk_scan_root')
    if not scan_rel:
        raise D.Refused('a test fixed-plan spec declares disk_scan_root')
    disk = D.confirm_disk_key_scan(data_root, scan_rel, [p['settled_eval_key'] for p in plans])
    if disk['hits']:
        raise D.Refused(f"settled evaluation(s) of the plans already exist on disk: {disk['hits']}")
    rz = by_label[reference]
    ref_rec = {'name': 'reference', 'label': reference, 'z': list(rz), 'key': lattice.key(rz),
               'source': 'plan' if ref_in_plans else 'cache',
               'settled_eval_key': orc.eval_key(rz, S)}
    if not ref_in_plans:
        ref_rec.update(settled_cache_eval_dir=idx[(tuple(rz), S)]['eval_dir'],
                       exit_cache_eval_dir=(idx.get((tuple(rz), E)) or {}).get('eval_dir'))
    spec['phase'][FIXED_FIELD] = {
        'price_level': flex, 'tv_in_objective': tv_in_objective, 'reference': ref_rec, 'plans': plans,
        'depth': S, 'n_plans': len(plans), 'disk_key_scan': disk,
        'budget_eur': lattice.inst.budget_eur,
        'rule': 'ONE settled block of exactly these plans (declared order); the reference a plan of the block or x0 '
                'served from the cache root; refused if a plan settled record is present (cache) before the block'}
    if not tv_in_objective:
        spec['phase'][FIXED_FIELD]['tv_comparison'] = tv_comparison_index(
            spec, orc, lattice, data_root, comparison_roots, plans,
            hz_i=tc.get('comparison_harness') if test_only else None)
    if oracle == 'harness' and cache_roots:
        audit = D.confirm_cache_root_key_audit(dict(spec, phase=dict(spec['phase'], confirmation_only={
            'plans': plans})), orc, data_root, domain)
        spec['cache_root_key_audit'] = audit
        if not audit['ok']:
            raise D.Refused(f'fixed-plan cache-root key audit: {audit}')
    return spec


def verify_fixed_at_launch(spec, data_root):
    """Every --phase-run of a fixed-plan spec (routed through verify_predecessors_at_launch): the cache root re-indexed
    equal to the frozen index; the comparison roots' records re-located equal; a real spec's module committed clean."""
    lattice = D.build_lattice(data_root)[0]
    orc = D.HarnessOracle(spec, lattice, lock_path=None)
    for src in spec.get('cache_sources') or []:
        now = D.confirm_cache_source(orc, data_root, src['root'])
        if P.canonical_json(now) != P.canonical_json(src):
            raise D.Refused(f"fixed-plan cache root {src['root']}: it no longer equals the index frozen in the spec")
    fp = spec['phase'][FIXED_FIELD]
    if fp.get('tv_comparison'):
        tcmp = fp['tv_comparison']
        now = tv_comparison_index(spec, orc, lattice, data_root, [r['root'] for r in tcmp['roots']], fp['plans'],
                                  hz_i=tcmp['comparison_harness'])
        if P.canonical_json(now['records']) != P.canonical_json(tcmp['records']) or \
                P.canonical_json(now['isolation']) != P.canonical_json(tcmp['isolation']):
            raise D.Refused('fixed-plan comparison records changed since the freeze')
    if spec['oracle']['kind'] == 'harness':
        r = subprocess.run(['git', 'status', '--porcelain', '--', MODULE_NAME], cwd=CODE_ROOT, capture_output=True,
                           text=True)
        if r.returncode != 0 or r.stdout.strip():
            raise D.Refused(f'{MODULE_NAME} is not committed clean: {r.stdout.strip() or r.stderr.strip()}')


# ======================================================================================================================
#  the decision function and the report
# ======================================================================================================================
def fixed_initial_state(spec):
    fp = spec['phase'][FIXED_FIELD]
    cfg = {'phase_id': spec['phase_id'], 'arm': spec['arm'], 'reference_z': list(fp['reference']['z']),
           'reference_source': fp['reference']['source'], 'labels': [p['label'] for p in fp['plans']],
           'zs': [list(p['z']) for p in fp['plans']], 'depth': P.DEPTH_SETTLED, 'k_ev': spec['policy']['k_ev'],
           'price_level': fp['price_level'], 'tv_in_objective': fp['tv_in_objective']}
    return {'schema': FIXED_STATE_SCHEMA, 'config': cfg, 'stage': 'fixed_plan', 'pending': None, 'n_actions': 0,
            'evaluated': [], 'log': [], 'terminated': False, 'termination': None}


def fixed_step(state, records, env=None):
    """Pure: (state, records) -> (new state, action). First call: ONE settled block of exactly the plans (refused when
    a plan's settled record is already present, or when the reference is served from the cache and its settled record
    is absent). After the block: confirmation_complete (exit 0) iff every plan's settled summary is 'settled', else
    confirmation_not_all_settled (exit 5)."""
    state = copy.deepcopy(state)
    if state['terminated']:
        return state, {'kind': 'terminated', 'termination': copy.deepcopy(state['termination'])}
    cfg = state['config']
    S = P.DEPTH_SETTLED
    keys = [(tuple(z), S) for z in cfg['zs']]
    if state['pending'] is None:
        if cfg['reference_source'] == 'cache' and (tuple(cfg['reference_z']), S) not in records:
            raise D.Refused('fixed plan: the reference settled record is not among the cached records')
        pre = [v for v, k in zip(cfg['labels'], keys) if k in records]
        if pre:
            raise D.Refused(f'fixed plan: settled record(s) already present for {pre}: nothing is re-run')
        action = {'kind': 'evaluate', 'depth': S, 'zs': [list(z) for z in cfg['zs']], 'purpose': 'fixed_plan_settled',
                  'stage': 'fixed_plan', 'action_index': 0, 'sub_action': None}
        state.update(pending=copy.deepcopy(action), n_actions=1,
                     evaluated=[{'z': list(z), 'depth': S, 'stage': 'fixed_plan', 'role': 'fixed_plan_settled'}
                                for z in cfg['zs']])
        return state, action
    missing = [v for v, k in zip(cfg['labels'], keys) if k not in records]
    if missing:
        raise D.Refused(f'fixed plan: the settled block was not delivered for {missing}')
    status = {v: records[k].get('status') for v, k in zip(cfg['labels'], keys)}
    reason = TERMINATIONS[0] if all(s == D.SETTLED_STATUS for s in status.values()) else TERMINATIONS[1]
    state.update(terminated=True, pending=None,
                 termination={'reason': reason, 'stage': 'fixed_plan',
                              'detail': {'settled_status': status,
                                         'rule': 'confirmation_complete iff every plan\'s settled summary has status '
                                                 '\'settled\'; else confirmation_not_all_settled (exit 5, review)'}})
    return state, {'kind': 'terminated', 'termination': copy.deepcopy(state['termination'])}


def _f(s):
    return float(s['F']) if isinstance(s, dict) and D._fin(s.get('F')) else None


def _minus(a, b):
    return a - b if a is not None and b is not None else None


def _vok(s):
    v = (s or {}).get('V')
    return isinstance(v, dict) and all(D._fin(v.get(k)) for k in ('S', 'PR', 'G', 'A'))


def fixed_terminal_report(spec, state, records):
    """The fixed-plan record from the terminated state and the records. Pure."""
    if not state.get('terminated'):
        raise D.Refused('fixed_terminal_report on a fixed-plan phase that has not terminated')
    fp, pol = spec['phase'][FIXED_FIELD], spec['policy']
    R = pol['R']
    S, E = P.DEPTH_SETTLED, P.DEPTH_EXIT
    rz = tuple(fp['reference']['z'])
    rs, rx = records.get((rz, S)), records.get((rz, E))
    rF_set, rF_exit = _f(rs), _f(rx)
    ref_ok = P.settled_incumbent_ok(rs)
    reference = {'label': fp['reference']['label'], 'source': fp['reference']['source'],
                 'status_settled': (rs or {}).get('status'), 'F_set': rF_set, 'F_exit': rF_exit,
                 'offset': _minus(rF_set, rF_exit), 'V': (rs or {}).get('V'), 'gates_pass': (rs or {}).get('gates_pass'),
                 'served_as_settled': (rs or {}).get('served_as'), 'usable_as_reference': ref_ok,
                 'exit_view_check': P.exit_view_check(rx, rs) if rs and rx else None}
    rows = []
    for p in fp['plans']:
        z = tuple(p['z'])
        xs, xe = records.get((z, S)) or {}, records.get((z, E)) or {}
        F_set, F_exit = _f(xs), _f(xe)
        dF_set = _minus(F_set, rF_set)
        is_ref = z == rz
        if is_ref:
            cls = {'class': 'reference', 'reason': 'the reference itself'}
        elif ref_ok and xs.get('depth') == S:
            cls = P.classify_settled(xs, rs, R)
        else:
            cls = {'class': None, 'reason': 'the reference is not usable or the plan has no settled summary'}
        band = None if (dF_set is None or is_ref) else ('improver' if dF_set <= -R else 'worse' if dF_set >= R
                                                        else 'indistinguishable_within_R')
        rec = xs.get('solve_profile_reconciliation') or {}
        leak = xs.get('leak') or {}
        rows.append({
            'label': p['label'], 'z': list(z), 'is_reference': is_ref, 'investment_cost_eur': p['investment_cost_eur'],
            'status_settled': xs.get('status'), 'F_set': F_set, 'I': xs.get('I'), 'dF_set': dF_set,
            'class_settled': cls.get('class'), 'classify_settled': cls, 'class_dF_band': band,
            'V': xs.get('V'), 'V_pair': cls.get('V_pair'), 'A_sum': cls.get('A_sum'), 'gates_pass': xs.get('gates_pass'),
            'gates': xs.get('gates'), 'settled_checks': xs.get('settled_checks'),
            'not_settled_reasons': xs.get('not_settled_reasons'), 'K': xs.get('K'), 'cycles_run': xs.get('cycles_run'),
            'guards': xs.get('guards'), 'reconciliation_holds': rec.get('holds'), 'reconciliation_via': rec.get('via'),
            'leak_priced_loss_eur': leak.get('priced_loss_eur'), 'leak_within_ceiling': leak.get('within_ceiling'),
            'exit_record': bool(xe), 'F_exit': F_exit, 'dF_exit': _minus(F_exit, rF_exit),
            'offset': _minus(F_set, F_exit), 'pair_offset': _minus(dF_set, _minus(F_exit, rF_exit)),
            'exit_view_check': P.exit_view_check(xe, xs) if xe and xs else None,
            'exit_view': xs.get('exit_view'), 'wall_s': xs.get('wall_s')})
    pairs = []
    for i, a in enumerate(fp['plans']):
        for b in fp['plans'][i + 1:]:
            sa, sb = records.get((tuple(a['z']), S)) or {}, records.get((tuple(b['z']), S)) or {}
            try:
                c = P.classify_settled(sa, sb, R)['class'] if P.settled_incumbent_ok(sb) and sa.get('depth') == S \
                    else None
            except P.PolicyError:
                c = None
            pairs.append({'x': a['label'], 'ref': b['label'], 'dF_set': _minus(_f(sa), _f(sb)),
                          'V_pair': P.v_pair(sa['V'], sb['V']) if _vok(sa) and _vok(sb) else None,
                          'class_settled_x_vs_ref': c})
    num = [r for r in rows if r['F_set'] is not None and r['status_settled'] == D.SETTLED_STATUS]
    best = min(num, key=lambda r: (r['F_set'], r['label'])) if num else None
    count = (lambda k: {c: sum(1 for r in rows if str(r[k]) == c) for c in sorted({str(r[k]) for r in rows})})
    summary = {'n_plans': len(rows), 'n_settled': sum(1 for r in rows if r['status_settled'] == D.SETTLED_STATUS),
               'classes_settled': count('class_settled'), 'classes_dF_band': count('class_dF_band'),
               'lowest_F_set_label': best['label'] if best else None, 'lowest_F_set': best['F_set'] if best else None,
               'n_exit_records': sum(1 for r in rows if r['exit_record']),
               'max_leak_priced_loss_eur': max((r['leak_priced_loss_eur'] for r in rows
                                                if D._fin(r['leak_priced_loss_eur'])), default=None)}
    return {'termination': state['termination'], 'reference': reference, 'rows': rows, 'pairs': pairs,
            'summary': summary, 'price_level': fp['price_level'], 'tv_in_objective': fp['tv_in_objective'],
            'conventions': {
                'objective': 'F = I(x) + gross_operational_cost - TV credit (oracle mapping v2), EUR of total '
                             'discounted planning cost; gross settlement-excluded. With the TV flag False the credit '
                             'is the reporting credit (not in the objective); F_noTV = I + gross in the prediction '
                             'inputs',
                'dF_set': 'F_set(x) - F_set(reference), both at K_EV, the same price level and TV flag',
                'pairs': 'dF_set = F_set(x) - F_set(ref) for every pair of plans (x before ref in the declared order), '
                         'V_pair = P.v_pair(V_x, V_ref), class = P.classify_settled(x, ref)',
                'class_dF_band': 'improver dF_set <= -R; worse dF_set >= +R; else indistinguishable_within_R',
                'exit_view_check': 'only where the cache root holds an exit record of the plan'},
            'evaluations_requested': len(state['evaluated']), 'log': state['log']}


def _jsonl_last(path):
    last = None
    with open(path) as handle:
        for t in handle:
            if t.strip():
                last = t
    return None if last is None else json.loads(last)


def terminal_components(eval_dir, W):
    """Per settled eval dir, from its files (no model import): I, gross and the TV credit at K (per-cycle record);
    F_noTV = I + gross; S_noTV = max - min of I + gross over the last W cycles; the cost breakdown's totals; realized
    SoH per cohort (`per_cohort_throughput`) and the SoH-floor rows at K (`soh_floor_sidecar_baseline.jsonl`: active iff
    |SoH - soh_min| <= 1e-6); the within-cohort simultaneity diagnostic (`leak_detector`)."""
    rec = D.load_json(os.path.join(eval_dir, 'evaluation_record.json'))
    rows = D._jsonl(os.path.join(eval_dir, 'per_cycle_record.jsonl'))
    by = {r['cycle']: r for r in rows}
    K = rec.get('cap')
    inv = ((rec.get('s56_investment') or {}).get('investment_cost_eur'))
    out = {'K': K, 'I': inv}
    rk = by.get(K) or {}
    g, tv = rk.get('gross_operational_cost'), rk.get('terminal_salvage_value')
    out.update({'gross_operational_cost': g, 'terminal_salvage_value': tv,
                'F_noTV': (inv + g) if D._fin(inv) and D._fin(g) else None,
                'F_i_convention': (inv + g - tv) if all(D._fin(v) for v in (inv, g, tv)) else None})
    win = [by.get(k, {}).get('gross_operational_cost') for k in range(K - W + 1, K + 1)] if isinstance(K, int) else []
    out['S_noTV'] = (max(win) - min(win)) if win and all(D._fin(v) for v in win) else None
    tvw = [by.get(k, {}).get('terminal_salvage_value') for k in range(K - W + 1, K + 1)] if isinstance(K, int) else []
    out['TV_range_last_W'] = (max(tvw) - min(tvw)) if tvw and all(D._fin(v) for v in tvw) else None
    bp = os.path.join(eval_dir, 's56_cost_breakdown.json')
    bk = D.load_json(bp) if os.path.isfile(bp) else {}
    out['breakdown'] = {k: bk.get(k) for k in ('investment_cost_eur', 'gross_operational_cost_eur',
                                               'terminal_value_credit_eur', 'net_operational_recourse_eur',
                                               'total_planning_cost_eur')}
    out['per_cohort_soh'] = {n: {c: {'soh_cumul': v.get('soh_cumul'), 'efc_per_day': v.get('efc_per_day'),
                                     'e_available_mwh': v.get('e_available_mwh')} for c, v in (per or {}).items()}
                             for n, per in (bk.get('per_cohort_throughput') or {}).items()}
    out['leak_detector'] = {k: (bk.get('leak_detector') or {}).get(k) for k in ('L_weighted_mwh', 'priced_eur',
                                                                                'priced_loss_eur',
                                                                                'max_simultaneous_mw')}
    fp = os.path.join(eval_dir, 'soh_floor_sidecar_baseline.jsonl')
    fl = _jsonl_last(fp) if os.path.isfile(fp) else None
    ent = (fl or {}).get('entries') or []
    out['soh_floor'] = {'cycle': (fl or {}).get('cycle'), 'source': 'soh_floor_sidecar_baseline.jsonl',
                        'entries_with_cohort': [{k: e.get(k) for k in ('node_id', 'y_inv', 'y', 'es_soh_per_unit_cumul',
                                                                       'soh_min', 'active', 'dual')}
                                                for e in ent if e.get('efc_per_day') is not None],
                        'any_active': any(e.get('active') is True for e in ent),
                        'min_soh': min((e['es_soh_per_unit_cumul'] for e in ent
                                        if D._fin(e.get('es_soh_per_unit_cumul'))), default=None),
                        'rule': f'active iff |SoH - soh_min| <= {FLOOR_ACTIVE_TOL} (the sidecar writer\'s rule)'}
    return out


def fixed_prediction_inputs(spec, report, root, chain):
    """The measured quantities the recorded predictions read (no verdict here: the evaluation script computes them)."""
    harness = spec['oracle']['kind'] == 'harness'
    W = (spec.get('mapping') or D.MAPPING_PARAMETERS)['W']
    per, rss, comps = [], [], {}
    for n in range(1, len(chain) + 1):
        lr = D.load_json(D.launch_paths(root, n)[1])
        for r in lr['records']:
            ed = os.path.join(root, r['eval_dir'])
            rp, ep = os.path.join(ed, 'evaluation_record.json'), os.path.join(ed, 'exit_code.txt')
            rec = D.load_json(rp) if harness and os.path.isfile(rp) else {}
            with open(ep) as handle:
                code = int(handle.read().strip())
            b = (rec.get('peak_rss') or {}).get('child_python_process_ru_maxrss')
            if D._fin(b):
                rss.append(b / D.GIB)
            per.append({'launch': n, 'z': r['z'], 'eval_dir': r['eval_dir'], 'exit_code': code,
                        'local_solve_failures': rec.get('local_solve_failures') if harness else None,
                        'cycles_run': rec.get('cycles_run') if harness else None,
                        'cap': rec.get('cap') if harness else None,
                        'peak_rss_gib': b / D.GIB if D._fin(b) else None})
            if harness and code == 0 and os.path.isfile(rp):
                lab = next(x['label'] for x in report['rows'] if x['z'] == r['z'])
                try:
                    comps[lab] = terminal_components(ed, W)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    comps[lab] = {'error': f'{type(error).__name__}: {error}'}
    rows = report['rows']
    hours = D.phase_hours(root, len(chain))
    return {
        'M': {'per_evaluation': per, 'status_settled': {r['label']: r['status_settled'] for r in rows},
              'reconciliation_holds': {r['label']: r['reconciliation_holds'] for r in rows},
              'K': {r['label']: r['K'] for r in rows}, 'cycles_run': {r['label']: r['cycles_run'] for r in rows},
              'guards': {r['label']: r['guards'] for r in rows}},
        'dF_set_vs_reference': {r['label']: r['dF_set'] for r in rows},
        'terminal_components': comps,
        'projection': {'launch_walls_h': [p['wall_s'] / 3600.0 for p in hours['per_launch']],
                       'cumulative_h': hours['cumulative_h'], 'interrupted_h': hours['interrupted_launches_h'],
                       'peak_child_rss_gib': max(rss) if rss else None, 'n_records_with_rss': len(rss)}}


# ======================================================================================================================
#  commands, in-process reference (tests), CLI
# ======================================================================================================================
def single_launch_command(repo, root_rel, n=1, python=D.CANONICAL_PYTHON, extra_args=''):
    """The author's ONE invocation of --phase-run of this module (as the driver's `phase_single_launch_command`):
    refuses to run if that invocation's stdout log exists."""
    one = (f'R={root_rel}; n={n:03d}; if [ -e "$R/launch_${{n}}_stdout.log" ]; then echo "launch_${{n}} logs exist: '
           f'not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt {python} -u {MODULE_NAME} --phase-run '
           f'--root "$R" --take-over-stale-lock{extra_args} > "$R/launch_${{n}}_stdout.log" 2> '
           f'"$R/launch_${{n}}_stderr.log"; rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launch $n exit $rc"; fi')
    return f"cd {repo} && caffeinate -i zsh -c '{one}'"


def fixed_in_process(spec, lattice):
    """Zero solves, stub specs only: the fixed-plan phase in process (no files) -> (state, records)."""
    if spec['oracle']['kind'] != 'stub_children':
        raise D.Refused('in-process fixed plan: stub landscapes only')
    land = D.synthetic_landscape_of(spec, lattice)
    records = {}
    for src in spec.get('cache_sources') or []:
        for e in src['entries']:
            records[(tuple(e['z']), e['depth'])] = land.summary(e['z'], e['depth'])
    state = fixed_initial_state(spec)
    for _ in range(3):
        state, action = fixed_step(state, records)
        if action['kind'] == 'terminated':
            return state, records
        for z in action['zs']:
            records[(tuple(z), action['depth'])] = land.summary(z, action['depth'])
    raise D.Refused('in-process fixed plan: did not terminate')


def _bool(text):
    if text not in ('true', 'false'):
        raise argparse.ArgumentTypeError('true or false')
    return text == 'true'


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    install()
    if '--fixed-freeze' not in argv:
        if '--phase-run' not in argv or any(a in argv for a in ('--dry-run', '--freeze', '--run', '--pilot-freeze',
                                                                 '--pilot-run', '--pilot-evaluate', '--project',
                                                                 '--phase-freeze')):
            D._log(f'REFUSED: {MODULE_NAME} takes --fixed-freeze or --phase-run only')
            return D.EXIT_REFUSED
        return D.main(argv)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fixed-freeze', action='store_true', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--phase-id', required=True)
    ap.add_argument('--oracle', required=True, choices=('harness', 'stub_children'))
    ap.add_argument('--test-only', action='store_true')
    ap.add_argument('--phase-test-config')
    ap.add_argument('--flex', type=float, required=True)
    ap.add_argument('--tv-in-objective', type=_bool, required=True)
    ap.add_argument('--label', action='append', default=[])
    ap.add_argument('--reference', required=True)
    ap.add_argument('--cache-root', action='append', default=[])
    ap.add_argument('--comparison-root', action='append', default=[])
    ap.add_argument('--predictions')
    ap.add_argument('--arm')
    ap.add_argument('--data-root', default=CODE_ROOT)
    args = ap.parse_args(argv)
    data_root = os.path.abspath(args.data_root)
    from p513_solve_profile_guard import SolveProfileGuard
    guard = SolveProfileGuard(permitted=(), label='P5.15 S56 fixed-plan freeze (never solves)').install()
    try:
        root = args.root if os.path.isabs(args.root) else os.path.join(data_root, args.root)
        pred = tc = None
        if args.predictions:
            pp = args.predictions if os.path.isabs(args.predictions) else os.path.join(data_root, args.predictions)
            pred = dict(D.load_json(pp), source_file_sha256=D.sha256_file(pp))
        if args.phase_test_config:
            tc = D.load_json(args.phase_test_config)
        spec = fixed_spec(phase_id=args.phase_id, oracle=args.oracle, test_only=args.test_only, data_root=data_root,
                          labels=args.label, reference=args.reference, flex_price=args.flex,
                          tv_in_objective=args.tv_in_objective, cache_roots=args.cache_root,
                          comparison_roots=args.comparison_root, predictions=pred, test_config=tc, arm=args.arm)
        lat = D.build_lattice(data_root)[0]
        spec['collision_scan'] = D.freeze_collision_scan(spec, lat, root, data_root)
        path, digest = D.phase_freeze(root, spec)
        D._log(f'fixed-plan phase frozen {path} ({digest})')
        code = D.EXIT_TERMINATED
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
