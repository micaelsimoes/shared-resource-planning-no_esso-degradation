"""P5.15 S56 Part C -- the selected plan's ageing entries at record level 2.0 (paper 1x): the ZERO-SOLVE build checks
(TASKS.md "Author decisions on 27b86687 (2026-12-12)", Part C, step C2; predictions
data/SRP1/Results/P515S56/degr_ladder_n5_2x_v1_predictions.json, commit bb565a37, sha256 5576d107...).

The plan is n5_y2030_p1_e4 (1 MVA / 4 MWh at node 5, installed 2030). Three entries, one launch at concurrency 3:
  n5_no_ageing           model_variant no_ageing    {ageing_enabled False, the other three keys at the case file's}
                         s56_terminal_value_in_objective True
  n5_cycling_only        model_variant cycling_only {ageing_enabled True, calendar_retention_per_year 1.0, eol 0.8, end}
                         s56_terminal_value_in_objective True
  n5_cycling_only_notv   model_variant cycling_only, s56_terminal_value_in_objective False -- set EXPLICITLY (the oracle's
                         settled entry options carry True; `p515_s56_degr_ladder_checks.arm_entry_options` inherits it)
Every other option is the 2x settled configuration (`p515_s56_degr_ladder_checks.settled_config` = the driver's
`phase_harness_config(2.0)`), which composes the baseline record's key 241b04a8... (TV True, no variant) and the
no-credit record's key fc26835384... (TV False, no variant) -- checked here. The variants are the ladder's (read from the
configuration's `ess_ageing_baseline` declaration, never typed). Nothing of the frozen ladder files is edited: their
functions are imported (`settled_config`, `arm_entry_options`, `_child_like`, `esso_readback`, `triple_readback`,
`_holder_view`).

MODES (one per invocation; attached, both streams captured; SolveProfileGuard(permitted=()) installed before any
repository import and verified at 0 together with every imported module's guard; no IPOPT call):
  --models --out-dir D --scratch S    the entries + baseline (no variant, TV True) + notv_baseline (no variant, TV False)
        + control (variant at the case-file values, TV True) built exactly as the child builds them (the ladder's
        `_child_like`: declaration, arm construction, the harness's own configuration hook), then the ESSO models by
        production (`_build_subproblem` + `_update_model_with_candidate_solution`); per arm: the hook's read-backs, the
        production switch, the (D, SoH, floor) triples of every cohort (`DC.esso_readback`), the TV wiring (kappa /
        salvage_credit_obj present iff TV declared; the harness's `s56_salvage_credit_readback`), the credit's variables
        and throughput coefficients, the NL hash of every ESSO model. Prediction P5 on n5_no_ageing: the credit depends
        only on SoH[cohort 2030, terminal]; throughput coefficients all (0, 0); D == 0 and phi == 1 on both blocks of
        the live cohort; the credit at SoH = 1 equals -206,259.62538540162 (relative 1e-6). Cross-check: the baseline
        model's credit at the baseline record's terminal SoH equals -TV of that record.
  --keys --out-dir D --scratch S --new-root R    the eval keys of the three entries, baseline, notv_baseline and x0,
        composed by the driver's `compose_eval_key` and recomputed by a scratch `freeze_campaign_spec`; the reference
        records carry theirs; the five keys {A, B, C, 241b04a8, fc26835384} are distinct; no committed spec / launch
        record (the new root excluded, W105) and no evaluation_record.json under data/SRP1/Results carries A, B or C.
  --code-diff --out-dir D    production-code identity: the static import closure of the child
        (p515_s44_campaign_harness.py, every import statement anywhere in a module, plus every string literal that names
        a repository module -- the `import_disarmed_diagnostic` / `importlib.import_module` constants), and the parent
        side the launch and the evaluator import; `git diff` of every file between each reference record's head
        (baseline d5f77b02, x0 06fa2cad, no-credit bf1b54be, ladder cbdeb20c) and HEAD, and HEAD against the working
        tree; the case / instance inputs likewise. PASS iff the child closure and the inputs show no change.
Output: <out-dir>/{models,keys,code_diff}.json (write-once). Scratch outside the repository.
Usage:
  NLP_SOLVER_PATH=/usr/local/bin/ipopt <python> -u p515_s56_degr_ladder_n5_checks.py --models \\
      --out-dir data/SRP1/Results/P515S56/degr_ladder_n5_2x_checks_v1 --scratch <new dir outside the repo> > log 2> err
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault('MPLBACKEND', 'Agg')

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 Part C n5 ageing-entry checks (this process never solves)'
                          ).install()

import argparse  # noqa: E402
import ast  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_degr_ladder_checks as DC  # noqa: E402  -- frozen ladder checks (imported, never edited)

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_degr_ladder_n5_checks_v1'
PLAN = 'n5_y2030_p1_e4'
X0 = 'x0'
LIVE = ('5', '2030')                 # node, cohort (investment year) of the plan's only storage
LIVE_BLOCKS = ('2030', '2035')       # the live cohort's blocks (2030|2030, 2030|2035)
FLEX = DC.FLEX                       # record level 2.0 (paper 1x)
# The three entries of the launch (label -> ladder variant name, TV flag set explicitly)
ENTRIES = {'n5_no_ageing': {'variant': 'no_ageing', 'tv': True, 'tag': 'A'},
           'n5_cycling_only': {'variant': 'cycling_only', 'tv': True, 'tag': 'B'},
           'n5_cycling_only_notv': {'variant': 'cycling_only', 'tv': False, 'tag': 'C'}}
# Built in --models beside the entries (never launched)
CHECK_ARMS = {'baseline': {'variant': None, 'tv': True}, 'notv_baseline': {'variant': None, 'tv': False},
              'control': {'variant': 'control', 'tv': True}}
REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
# The reference records (not re-run): settled at K = 300, record level 2.0, the same harness sha256
REFERENCES = {
    'baseline': {'eval_dir': os.path.join(REL, 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                                          '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'),
                 'eval_key16': '241b04a8d9d43881', 'plan': PLAN, 'variant': None, 'tv': True,
                 'git_head': 'd5f77b02f1e247168a55661034b7da2c3924f8a2',
                 'role': 'baseline plan record (case-file ageing, TV in the objective)'},
    'notv': {'eval_dir': os.path.join(REL, 'phase2x_notv_v1', 'launches', 'launch_001', 'evals',
                                      'fc26835384f0c04b_n5_y2030_p1_e4__settled__ev_2x_notv'),
             'eval_key16': 'fc26835384f0c04b', 'plan': PLAN, 'variant': None, 'tv': False,
             'git_head': 'bf1b54bed9d448050b00cfab22a24a159aaf63ce',
             'role': 'no-credit record (case-file ageing, TV NOT in the objective; phase spec a025204c)'},
    'x0': {'eval_dir': os.path.join(REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1'),
           'eval_key16': '142a02890a1d630f', 'plan': X0, 'variant': None, 'tv': True,
           'git_head': '06fa2cadfe6fe85f695f4e7fbe1e0fe18b81db2b',
           'role': 'x0 (no storage), the reference of every saving'}}
LADDER_HEAD = 'cbdeb20c939a931f3f62040b2232440259fc6964'   # the reference-unit ladder's launch (degr_ladder_2x_v1)
TV_AT_SOH1 = 206259.62538540162      # predictions file, S1 evaluated_as (= 51,071.49 / 0.24760779)
RTOL = 1e-12


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def _git(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def _provenance():
    out = DC._provenance()
    out['script_sha256'] = DC._sha(os.path.abspath(__file__))
    out['ladder_checks_sha256'] = DC._sha(os.path.join(REPO, 'p515_s56_degr_ladder_checks.py'))
    return out


def _finish(res, ck, out_path, extra_guards=()):
    res['checks'] = ck.items
    res['summary'] = ck.summary()
    guards = {'own': {'label': GUARD.label, 'counts': dict(GUARD.counts), 'verify_0': GUARD.verify(0)},
              'p515_s56_degr_ladder_checks': {'label': DC.GUARD.label, 'counts': dict(DC.GUARD.counts),
                                              'verify_0': DC.GUARD.verify(0)}}
    for label, g in extra_guards:
        guards[label] = {'label': g.label, 'counts': dict(g.counts), 'verify_0': g.verify(0)}
    res['guards'] = guards
    res['zero_solve_verified'] = all(not g['verify_0'] for g in guards.values())
    res['finished_utc'] = _utc()
    with open(out_path, 'x') as handle:
        GRIO.dump(res, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)
    ok = res.get('error') is None and res['summary']['all_pass'] and res['zero_solve_verified']
    _log(f"[{os.path.basename(out_path)}] {'PASS' if ok else 'FAIL'}: {res['summary']['n_pass']}/"
         f"{res['summary']['n_checks']} checks; failed {res['summary']['failed'][:12]}; error {res.get('error')}; "
         f"zero solves {res['zero_solve_verified']}")
    return 0 if ok else 2


# ======================================================================================================================
#  the entries (shared with the launch wrapper and the evaluator)
# ======================================================================================================================
def settled_context(data_root=REPO):
    """-> (hz, decl, variants, lattice, by_label, orc): the 2x settled configuration (ladder `settled_config`), the
    lattice and the driver's HarnessOracle over it."""
    import p515_s56_search_driver as D
    hz, decl, variants = DC.settled_config(data_root)
    lattice = D.build_lattice(data_root)[0]
    by_label = {lattice.label(z): z for z in D.enumerate_domain(lattice)}
    orc = D.HarnessOracle({'harness': hz, 'oracle': {'kind': 'harness'}, 'search_id': 'n5_ageing',
                           'arm': 'n5_ageing', 'mapping': D.MAPPING_PARAMETERS}, lattice, lock_path=None)
    return hz, decl, variants, lattice, by_label, orc


def entry_options(orc, z, variants, variant_name, tv):
    """The ladder's `arm_entry_options` (2x settled options + the variant) with the TV flag SET EXPLICITLY."""
    import p515_s44_campaign_harness as H
    opts = DC.arm_entry_options(orc, z, None if variant_name is None else variants[variant_name])
    opts[H.S56_TV_IN_OBJECTIVE_KEY] = bool(tv)
    return opts


def compose_key(hz, lattice, z, opts):
    import p515_s44_campaign_harness as H
    import p515_s56_search_driver as D
    bd = hz['by_depth']['settled']
    return D.compose_eval_key(H, bd['configuration'], opts, int(bd['cap']),
                              H.candidate_key(lattice.canonical_of_z(tuple(z))))


def all_arm_options(data_root=REPO):
    """-> (ctx, {name: (variant_name, tv, opts, eval_key)}) for the three entries and the check arms."""
    ctx = settled_context(data_root)
    hz, _decl, variants, lattice, by_label, orc = ctx
    z = by_label[PLAN]
    out = {}
    for name, d in list(ENTRIES.items()) + list(CHECK_ARMS.items()):
        opts = entry_options(orc, z, variants, d['variant'], d['tv'])
        out[name] = (d['variant'], d['tv'], opts, compose_key(hz, lattice, z, opts))
    return ctx, out


# ======================================================================================================================
#  --models
# ======================================================================================================================
def credit_readback(model, sed, node_id, live_yinv, terminal):
    """Zero solves, on a CLONE of a built ESSO model: the TV wiring and the credit's structure (prediction P5)."""
    import pyomo.environ as pe
    from pyomo.core.expr.visitor import identify_variables
    from pyomo.repn import generate_standard_repn
    import p515_s44_campaign_harness as H
    out = {'has_kappa': hasattr(model, 'salvage_objective_kappa'),
           'has_salvage_credit_obj': hasattr(model, 'salvage_credit_obj'),
           'salvage_value_in_objective_param': bool(getattr(sed.params.salvage_value, 'in_objective', False))}
    if not out['has_salvage_credit_obj']:
        return out
    out['kappa_at_build'] = float(pe.value(model.salvage_objective_kappa))
    out['harness_s56_salvage_credit_readback'] = H.s56_salvage_credit_readback(model, sed, node_id)
    raw = sorted(v.name for v in identify_variables(model.salvage_credit_obj.expr, include_fixed=True))
    raw_unfixed = sorted(v.name for v in identify_variables(model.salvage_credit_obj.expr, include_fixed=False))
    out['identify_variables_include_fixed'] = raw
    out['identify_variables_unfixed'] = raw_unfixed
    tp = getattr(model, '_salvage_throughput_coefficients', None) or {}
    out['throughput_coefficients'] = {f'{k[0]}|{k[1]}|{k[2]}': list(v) for k, v in sorted(tp.items())}
    out['throughput_coefficients_all_zero'] = bool(tp) and all(tuple(v) == (0.0, 0.0) for v in tp.values())
    clone = model.clone()
    for (yi, y) in clone.es_soh_per_unit_cumul:   # unfix on the CLONE so the repn reads every Var, not a constant
        clone.es_soh_per_unit_cumul[yi, y].unfix()
    repn = generate_standard_repn(clone.salvage_credit_obj.expr, compute_values=True)
    out['repn_linear_terms_nonzero'] = {v.name: float(c) for v, c in zip(repn.linear_vars, repn.linear_coefs)
                                        if float(c) != 0.0}
    out['repn_linear_terms_all'] = {v.name: float(c) for v, c in zip(repn.linear_vars, repn.linear_coefs)}
    out['repn_constant'] = float(repn.constant or 0.0)
    out['repn_is_linear'] = repn.nonlinear_expr is None and not repn.quadratic_vars
    live_var = clone.es_soh_per_unit_cumul[live_yinv, terminal]
    out['live_terminal_soh_var'] = model.es_soh_per_unit_cumul[live_yinv, terminal].name
    live_var.set_value(1.0, skip_validation=True)
    out['credit_at_live_soh_1'] = float(pe.value(clone.salvage_credit_obj.expr))
    # every OTHER variable identify_variables returns (fixed ones included): its fixed flag and value on the ORIGINAL
    # model, its cohort's E (Param) and its coefficient in the credit by difference (the credit is linear: value at
    # v = 1 minus value at v = 0, on the clone, the rest held)
    others = {}
    by_name = {v.name: (v, k) for k, v in model.es_soh_per_unit_cumul.items()}
    for name in raw:
        if name == out['live_terminal_soh_var'] or name not in by_name:
            continue
        v, (yi, _y) = by_name[name]
        cv = clone.es_soh_per_unit_cumul[yi, _y]
        cv.set_value(1.0, skip_validation=True)
        f1 = float(pe.value(clone.salvage_credit_obj.expr))
        cv.set_value(0.0, skip_validation=True)
        f0 = float(pe.value(clone.salvage_credit_obj.expr))
        others[name] = {'fixed_on_model': bool(v.fixed), 'value_on_model': v.value,
                        'cohort_year': str(list(sed.years)[yi]),
                        'cohort_inactive': bool(model._esso_cohort_inactive.get(yi)),
                        'cohort_E_investment_param': float(pe.value(model.es_e_investment_fixed[yi])),
                        'coefficient_by_difference': f1 - f0}
    out['other_variables'] = others
    del clone
    return out


def credit_at(model, live_yinv, terminal, soh):
    """The built credit evaluated at a given terminal SoH of the live cohort (on a clone; zero solves)."""
    import pyomo.environ as pe
    clone = model.clone()
    clone.es_soh_per_unit_cumul[live_yinv, terminal].unfix()
    clone.es_soh_per_unit_cumul[live_yinv, terminal].set_value(float(soh), skip_validation=True)
    v = float(pe.value(clone.salvage_credit_obj.expr))
    del clone
    return v


def models_mode(args):
    out_path = os.path.join(REPO, args.out_dir, 'models.json')
    if os.path.exists(out_path):
        raise SystemExit(f'REFUSED: {out_path} exists (write-once)')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    scratch = os.path.abspath(args.scratch)
    if scratch.startswith(REPO + os.sep) or os.path.exists(scratch):
        raise SystemExit(f'REFUSED: scratch {scratch} must lie outside the repository and not exist')
    os.makedirs(scratch)
    ck = DC.Checks()
    res = {'schema': SCHEMA + '_models', 'started_utc': _utc(), 'provenance': _provenance(), 'error': None,
           'scratch': scratch, 'plan': PLAN, 'entries': ENTRIES, 'check_arms': CHECK_ARMS, 'arms': {}}
    extra = []
    try:
        import p515_s56_search_driver as D
        import p515_s44_campaign_harness as H
        import p515_g_g1_g4_admm_gates as G
        import shared_energy_storage_data as SED
        import p515_s56_ev_injection as EVI
        from p515_s40_polish_gap import _build_floor_rows
        G.O.WORK_DIR = os.path.join(scratch, 'work')   # the oracle's working dirs out of the repository
        (hz, decl, variants, lattice, by_label, orc), arms = all_arm_options()
        res['ess_ageing_baseline_declared'] = decl
        res['variants'] = variants
        bd = hz['by_depth']['settled']
        z = by_label[PLAN]
        ev_decl = bd['entry_options'][H.S56_EV_PROFILES_KEY]
        profiles = EVI.load_profiles(os.path.join(REPO, ev_decl['profiles_path']),
                                     expected_sha256=ev_decl['profiles_sha256'])
        ev_rec = {}
        installed = H.install_derived_instance(H.validate_derived_instance(bd['configuration']['derived_instance']),
                                               os.path.join(scratch, 'derived'), ev_profiles=profiles,
                                               ev_record=ev_rec)
        res['derived_installed'] = {k: installed[k] for k in ('case_path', 'case_sha256_in_child',
                                                              'scenario_checksum_in_child', 'instance_label')}
        ck('EV derived instance installed with one injection; checksum = the declaration',
           installed['scenario_checksum_in_child'] == bd['configuration']['derived_instance']['scenario_checksum']
           and ev_rec.get('hook_calls') == 1 and (ev_rec.get('assertion_post_read') or {}).get('ok') is True)
        _cc, floor_rows, _fc = _build_floor_rows('p515s56n5_precheck')
        base_rec = D.load_json(os.path.join(REPO, REFERENCES['baseline']['eval_dir'], 's56_cost_breakdown.json'))
        built, credit_models = {}, {}
        for name, (vname, tv, opts, key) in arms.items():
            tag = f'n5_{name}'
            _log(f'--- {PLAN} / {name} (variant {vname}, TV {tv})')
            cfg = dict(copy.deepcopy(bd['configuration']), name=f'Part C checks {tag} (zero solves)')
            _sp, _sha, hspec = H.freeze_campaign_spec(
                os.path.join(scratch, 'specs', tag), f'n5_checks_{tag}', [(tag, None, opts)], cfg, bd['cap'], 1,
                ['P5.15 S56 Part C zero-solve checks'], required_consecutive_cycles=hz['required_consecutive_cycles'],
                extra={'test_only_probe': 'Part C n5 ageing-entry checks (zero solves)'})
            entry = hspec['candidates'][0]
            planning, sed, candidate, holder, report, inv_year = DC._child_like(
                H, G, hspec, entry, floor_rows, scratch, tag, None)
            settings = SED._esso_ageing_model_settings(sed)
            models = {n: SED._build_subproblem(sed, n) for n in sed.active_distribution_network_nodes}
            for n, m in models.items():
                SED._update_model_with_candidate_solution(sed, {n: m}, {n: candidate['investment'][n]})
            nl_dir = os.path.join(scratch, 'nl', tag)
            os.makedirs(nl_dir)
            rb = DC.esso_readback(models, sed, nl_dir)
            years = [str(y) for y in sed.years]
            terminal = len(years) - 1
            live_yinv = years.index(LIVE[1])
            credit = {str(n): credit_readback(m, sed, n, live_yinv, terminal) for n, m in models.items()}
            if name == 'baseline':   # the cross-check: the built credit at the baseline record's terminal SoH
                soh_t = base_rec['per_cohort_throughput'][LIVE[0]][f'{LIVE[1]}|{years[terminal]}']['soh_cumul']
                credit['_baseline_record_crosscheck'] = {
                    'record_terminal_soh': soh_t,
                    'record_tv_eur': base_rec['terminal_value_credit_eur'],
                    'credit_at_record_soh': credit_at(models[int(LIVE[0])] if int(LIVE[0]) in models
                                                      else models[LIVE[0]], live_yinv, terminal, soh_t)}
            term = {}
            if entry.get('model_variant') is not None:
                mrt = H.model_variant_readback_models(models, sed, entry['model_variant'], inv_year, clone=True)
                term['model_variant_readback_all_match'] = mrt['all_match']
            att = H.ageing_trajectory_terminal(models, sed)
            term['ageing_trajectory_terminal_ok'] = isinstance(att, dict) and 'nodes' in att
            del models
            built[name] = {'eval_key': entry['eval_key'], 'eval_key_composed': key,
                           'eval_key_recomputes': entry['eval_key'] == key, 'variant_name': vname, 'tv_declared': tv,
                           'entry_tv_flag': entry.get(H.S56_TV_IN_OBJECTIVE_KEY),
                           'model_variant': entry.get('model_variant'), 'investment_year': inv_year,
                           'production_settings_in_force': {'available_energy_soh_point': settings[0],
                                                            'ageing_enabled': settings[1]},
                           'salvage_in_objective_in_force': bool(sed.params.salvage_value.in_objective),
                           'cohort_formulation_in_force': getattr(sed.params, 'cohort_formulation', None),
                           'hook': DC._holder_view(holder), 'esso': rb, 'credit': credit,
                           'terminal_capture_rehearsal': term, 'years': years}
            res['arms'][name] = built[name]
            del planning, sed, candidate
        evaluate_models(ck, built, variants, res, decl)
    except Exception as error:  # noqa: BLE001 -- recorded
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
    return _finish(res, ck, out_path, extra_guards=extra)


def _close(a, b, rtol=RTOL):
    return a is not None and b is not None and abs(a - b) <= rtol * max(abs(a), abs(b), 1.0)


def _triples(row, node=None):
    for n, nd in row['esso'].items():
        if node is not None and n != node:
            continue
        for coh, cd in nd['cohorts'].items():
            for y, t in cd['triples'].items():
                yield n, coh, y, cd, t


def evaluate_models(ck, built, variants, res, decl):
    import math
    case = variants['control']
    for name, r in built.items():
        h = r['hook']
        ck(f'{name}: the child hook accepted the entry (S56 settings + staged write + row inventory + TV read-back all '
           f'ok; floor rows = precheck; order EV -> settings -> multiplier; multiplier {FLEX})',
           h['s56_ev_plan_all_ok'] is True and h['s56_ev_plan_floor_rows_identical_to_precheck'] is True
           and h['hook_order'] == ['ev_assertion', 'esso_settings_and_staged_write', 'flex_price_multiplier']
           and h['flex_price_multiplier'] == FLEX and all(v is True for v in h['s56_ev_plan_probe_tv_ok'].values()),
           {k: h[k] for k in ('s56_ev_plan_all_ok', 'hook_order', 's56_ev_plan_probe_tv_ok')})
        ck(f'{name}: eval key = the driver composition = the scratch freeze_campaign_spec key', r['eval_key_recomputes'])
        ck(f'{name}: TV flag read back: the entry declares it explicitly ({r["tv_declared"]}); salvage_value.in_objective '
           f'in force = the flag; every ESSO model has kappa and salvage_credit_obj iff the flag',
           r['entry_tv_flag'] is r['tv_declared'] and r['salvage_in_objective_in_force'] is r['tv_declared']
           and all((c['has_kappa'] is r['tv_declared']) and (c['has_salvage_credit_obj'] is r['tv_declared'])
                   for n, c in r['credit'].items() if not n.startswith('_')),
           {n: [c['has_kappa'], c['has_salvage_credit_obj']] for n, c in r['credit'].items() if not n.startswith('_')})
        ck(f'{name}: the corrected cohort model is built (independent_units_all_node_years in force; registry present)',
           all(nd['cohort_formulation'] == r['cohort_formulation_in_force'] == 'independent_units_all_node_years'
               and nd['has_cohort_units_registry'] for nd in r['esso'].values()))
        want = variants[r['variant_name']] if r['variant_name'] else case
        ck(f'{name}: production switch _esso_ageing_model_settings reads the arm',
           r['production_settings_in_force'] == {'available_energy_soh_point': want['available_energy_soh_point'],
                                                 'ageing_enabled': want['ageing_enabled']},
           r['production_settings_in_force'])
        if r['variant_name'] is not None:
            ck(f'{name}: apply_model_variant checks and its probe read-back all match; post-run capture rehearsed on '
               f'clones (model_variant_readback_models all match)',
               all((h['model_variant_apply_checks'] or {}).values())
               and h['model_variant_readback_pre_run_all_match'] is True
               and r['terminal_capture_rehearsal'].get('model_variant_readback_all_match') is True,
               h['model_variant_apply_checks'])
        ck(f'{name}: ageing_trajectory_terminal runs on the corrected models',
           r['terminal_capture_rehearsal']['ageing_trajectory_terminal_ok'])
        if r['tv_declared']:
            ck(f'{name}: the harness TV read-back (s56_salvage_credit_readback) ok on every ESSO model; kappa 0 at build '
               f'(set by the ADMM update)',
               all(c['harness_s56_salvage_credit_readback'].get('ok') is True and c['kappa_at_build'] == 0.0
                   for n, c in r['credit'].items() if not n.startswith('_')),
               {n: c['harness_s56_salvage_credit_readback'].get('ok') for n, c in r['credit'].items()
                if not n.startswith('_')})
    # the plan: one live cohort (node 5, 2030, E 4 MWh), rows active in blocks 2030 and 2035
    base = built['baseline']
    live = [(n, c) for n, nd in base['esso'].items() for c, cd in nd['cohorts'].items() if not cd['inactive']]
    lc = base['esso'][LIVE[0]]['cohorts'][LIVE[1]]
    ck(f'{PLAN}: exactly one live cohort (node 5, 2030, E = 4 MWh); its D / SoH / floor rows active in blocks 2030 and '
       f'2035 and nowhere else',
       live == [LIVE] and lc['E_investment'] == 4.0
       and sorted(t['block_year'] for t in lc['triples'].values()) == list(LIVE_BLOCKS)
       and all(t['rows_active_D_SoH_floor'] == [True, True, True] for t in lc['triples'].values()), live)
    tri_b = {(n, c, y): t for n, c, y, _cd, t in _triples(base)}
    ks = {t['k'] for t in tri_b.values()}
    cal = decl['calibration']
    k_formula = cal['cycles_n'] * cal['reference_dod_d'] / (-math.log(cal['eol_retention_r']))
    ck('baseline: every triple has the ageing D row with one k = N D / (-ln R) (rel 1e-12) and phi = the case file\'s',
       all(t['d_row_form'] == 'D * 2kE == 365 n avg' for t in tri_b.values()) and len(ks) == 1
       and _close(next(iter(ks)), k_formula)
       and all(_close(t['phi'], case['calendar_retention_per_year']) for t in tri_b.values()),
       {'k': sorted(ks), 'k_formula': k_formula})
    res['k_case_file'] = next(iter(ks)) if len(ks) == 1 else None
    nb = built['notv_baseline']
    ck('notv_baseline: triples identical to the baseline\'s (the TV flag does not touch the ageing rows)',
       {(n, c, y): t for n, c, y, _cd, t in _triples(nb)} == tri_b)
    ct = built['control']
    ck('control: every ESSO NL file and every triple read-back identical to the baseline\'s (variant at the case-file '
       'values)', all(ct['esso'][n]['nl_sha256'] == base['esso'][n]['nl_sha256'] for n in base['esso'])
       and {(n, c, y): t for n, c, y, _cd, t in _triples(ct)} == tri_b)
    a, b, c = built['n5_no_ageing'], built['n5_cycling_only'], built['n5_cycling_only_notv']
    tri_a = list(_triples(a))
    ck('n5_no_ageing: every cohort / block-year D row is D == 0 and phi == 1 (exactly); floor bounds unchanged',
       all(t['d_row_form'] == 'D == 0' and t['phi'] == 1.0 for _n, _c, _y, _cd, t in tri_a)
       and all(t['floor_lower'] == tri_b[(n, c_, y)]['floor_lower'] for n, c_, y, _cd, t in tri_a)
       and len(tri_a) == len(tri_b), {'n_triples': len(tri_a)})
    for lab, row in (('n5_cycling_only', b), ('n5_cycling_only_notv', c)):
        tri = list(_triples(row))
        ck(f'{lab}: every triple phi == 1 (exactly); the D row unchanged (form, k, n, coefficients at E = 1 bitwise '
           f'the baseline\'s); floor bounds unchanged',
           all(t['phi'] == 1.0 and t['d_row_form'] == tri_b[(n, c_, y)]['d_row_form'] and t['k'] == tri_b[(n, c_, y)]['k']
               and t['n_from_d_row'] == tri_b[(n, c_, y)]['n_from_d_row']
               and t['d_row_coefs_at_E1'] == tri_b[(n, c_, y)]['d_row_coefs_at_E1']
               and t['floor_lower'] == tri_b[(n, c_, y)]['floor_lower'] for n, c_, y, _cd, t in tri)
           and len(tri) == len(tri_b), {'n_triples': len(tri)})
    ck('n5_cycling_only_notv: triples identical to n5_cycling_only\'s (only the TV flag differs)',
       {(n, c_, y): t for n, c_, y, _cd, t in _triples(c)} == {(n, c_, y): t for n, c_, y, _cd, t in _triples(b)})
    for lab, row, ref in (('n5_no_ageing', a, base), ('n5_cycling_only', b, base), ('n5_cycling_only_notv', c, nb)):
        ck(f'{lab}: the ESSO NL differs from its no-variant twin ({"notv_baseline" if ref is nb else "baseline"}) at '
           f'node 5 (the live cohort) and only there',
           row['esso'][LIVE[0]]['nl_sha256'] != ref['esso'][LIVE[0]]['nl_sha256']
           and all(row['esso'][n]['nl_sha256'] == ref['esso'][n]['nl_sha256'] for n in ref['esso'] if n != LIVE[0]),
           {n: [ref['esso'][n]['nl_sha256'][:12], row['esso'][n]['nl_sha256'][:12]] for n in ref['esso']})
    # P5 (n5_no_ageing): the credit's structure and value at SoH = 1
    ca = a['credit'][LIVE[0]]
    live_name = ca['live_terminal_soh_var']
    lt = a['esso'][LIVE[0]]['cohorts'][LIVE[1]]['triples']
    p5 = {
        'credit_depends_only_on_live_terminal_soh': list(ca['repn_linear_terms_nonzero']) == [live_name],
        'identify_variables_include_fixed': ca['identify_variables_include_fixed'],
        'identify_variables_unfixed': ca['identify_variables_unfixed'],
        'identify_variables_equals_live_terminal_soh_only': ca['identify_variables_include_fixed'] == [live_name],
        'identify_variables_unfixed_equals_live_terminal_soh_only': ca['identify_variables_unfixed'] == [live_name],
        'other_variables': ca['other_variables'],
        'other_variables_fixed_inactive_zero_E_zero_coefficient': all(
            o['fixed_on_model'] and o['cohort_inactive'] and o['cohort_E_investment_param'] == 0.0
            and o['coefficient_by_difference'] == 0.0 for o in ca['other_variables'].values()),
        'literal_form_note': ('pyomo identify_variables defaults to include_fixed=True; the literal form '
                              'identify_variables(salvage_credit_obj) is recorded as returned. A variable beyond '
                              'SoH[cohort 2030, terminal] there is reported with its fixed flag, its cohort\'s E and its '
                              'coefficient; the Planner rules whether P5 holds on that reading'),
        'throughput_coefficients_all_zero': ca['throughput_coefficients_all_zero'],
        'n_throughput_coefficients': len(ca['throughput_coefficients']),
        'live_cohort_D_row_is_D_eq_0_both_blocks': [t['d_row_form'] for t in lt.values()] == ['D == 0', 'D == 0'],
        'live_cohort_phi_eq_1_both_blocks': [t['phi'] for t in lt.values()] == [1.0, 1.0],
        'live_cohort_rows_active': [t['rows_active_D_SoH_floor'] for t in lt.values()],
        'credit_at_soh_1_eur': ca['credit_at_live_soh_1'], 'expected_eur': -TV_AT_SOH1,
        'credit_rel_dev': abs(ca['credit_at_live_soh_1'] / -TV_AT_SOH1 - 1.0),
        'credit_is_linear': ca['repn_is_linear'], 'kappa_at_build': ca['kappa_at_build'],
        'soh_chain': 'SoH[2030] = 1 * exp(-D) * phi**n with D == 0 and phi == 1 -> 1; SoH[2035] = SoH[2030] * 1 -> 1 '
                     '(the SoH row residual read back at SoH 0, D 0, prev 1 gives -phi**n = -1 exactly)'}
    res['P5'] = p5
    ck('P5 (n5_no_ageing): the credit depends only on SoH[cohort 2030, terminal] (nonzero linear terms of the built '
       'expression; identify_variables recorded beside)', p5['credit_depends_only_on_live_terminal_soh'],
       {'nonzero': ca['repn_linear_terms_nonzero'], 'identify_variables': ca['identify_variables_include_fixed']})
    ck('P5 (n5_no_ageing): identify_variables(salvage_credit_obj, include_fixed=False) == {SoH[cohort 2030, '
       'terminal]} exactly (the literal default form, include_fixed=True, is recorded in P5 and in the report)',
       p5['identify_variables_unfixed_equals_live_terminal_soh_only'], ca['identify_variables_unfixed'])
    ck('P5 (n5_no_ageing): every other variable identify_variables(include_fixed=True) returns is FIXED on the model, '
       'belongs to an inactive cohort with E = 0 and has coefficient exactly 0 in the credit',
       p5['other_variables_fixed_inactive_zero_E_zero_coefficient'], ca['other_variables'])
    ck('P5 (n5_no_ageing): every throughput coefficient (c_ch, c_dch) is (0, 0)', p5['throughput_coefficients_all_zero'],
       ca['throughput_coefficients'])
    ck('P5 (n5_no_ageing): the live cohort\'s D rows are D == 0 and phi == 1 in blocks 2030 and 2035 (SoH pinned to 1)',
       p5['live_cohort_D_row_is_D_eq_0_both_blocks'] and p5['live_cohort_phi_eq_1_both_blocks'], lt)
    ck('P5 (n5_no_ageing): the credit at SoH = 1 equals -206,259.62538540162 (relative 1e-6)',
       p5['credit_rel_dev'] <= 1e-6, [ca['credit_at_live_soh_1'], -TV_AT_SOH1])
    cb_ = b['credit'][LIVE[0]]
    ck('n5_cycling_only: the credit has the same single variable, nonzero throughput coefficients and the same value at '
       'SoH = 1 (relative 1e-12)', list(cb_['repn_linear_terms_nonzero']) == [live_name]
       and not cb_['throughput_coefficients_all_zero'] and _close(cb_['credit_at_live_soh_1'], ca['credit_at_live_soh_1']),
       [cb_['credit_at_live_soh_1'], ca['credit_at_live_soh_1']])
    xc = base['credit']['_baseline_record_crosscheck']
    ck('baseline: the built credit at the baseline record\'s terminal SoH equals -TV of that record (relative 1e-9)',
       _close(xc['credit_at_record_soh'], -xc['record_tv_eur'], 1e-9), xc)
    ck('n5_cycling_only_notv: no kappa and no salvage_credit_obj on any ESSO model (TV not in the objective)',
       all(not cc['has_kappa'] and not cc['has_salvage_credit_obj'] for n, cc in c['credit'].items()
           if not n.startswith('_')))


# ======================================================================================================================
#  --keys
# ======================================================================================================================
def keys_mode(args):
    out_path = os.path.join(REPO, args.out_dir, 'keys.json')
    if os.path.exists(out_path):
        raise SystemExit(f'REFUSED: {out_path} exists (write-once)')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    scratch = os.path.abspath(args.scratch)
    if scratch.startswith(REPO + os.sep) or os.path.exists(scratch):
        raise SystemExit(f'REFUSED: scratch {scratch} must lie outside the repository and not exist')
    os.makedirs(scratch)
    ck = DC.Checks()
    res = {'schema': SCHEMA + '_keys', 'started_utc': _utc(), 'provenance': _provenance(), 'error': None,
           'new_root': args.new_root}
    try:
        import p515_s56_search_driver as D
        import p515_s44_campaign_harness as H
        (hz, _decl, variants, lattice, by_label, orc), arms = all_arm_options()
        bd = hz['by_depth']['settled']
        keys = {}
        for name, (vname, tv, opts, k) in arms.items():
            tag = f'n5_{name}'
            _sp, _sha8, hspec = H.freeze_campaign_spec(
                os.path.join(scratch, tag), f'n5_keys_{tag}', [(tag, None, opts)],
                dict(copy.deepcopy(bd['configuration']), name=f'Part C keys {tag}'), bd['cap'], 1,
                ['P5.15 S56 Part C key check'], required_consecutive_cycles=hz['required_consecutive_cycles'],
                extra={'test_only_probe': 'Part C key check'})
            keys[name] = {'eval_key': k, 'frozen_eval_key': hspec['candidates'][0]['eval_key'], 'variant': vname,
                          'tv': tv, 'model_variant': opts.get('model_variant')}
        keys['x0'] = {'eval_key': orc.eval_key(by_label[X0], 'settled'), 'variant': None, 'tv': True}
        res['keys'] = keys
        ck('every composed key equals the key a scratch freeze_campaign_spec gives',
           all(v['eval_key'] == v['frozen_eval_key'] for n, v in keys.items() if n != 'x0'))
        # the options: B and C differ in exactly the TV flag; each entry = the 2x settled options + variant + flag
        base_opts = orc.entry_options(by_label[PLAN], 'settled')
        diffs = {n: sorted(k for k in set(arms[n][2]) | set(base_opts) if arms[n][2].get(k) != base_opts.get(k))
                 for n in arms}
        res['options_diff_vs_settled_oracle_options'] = diffs
        ck('options: A and B differ from the oracle\'s 2x settled options in exactly model_variant; C in model_variant '
           'and s56_terminal_value_in_objective (False); baseline in nothing; notv_baseline in the TV flag only',
           diffs['n5_no_ageing'] == ['model_variant'] and diffs['n5_cycling_only'] == ['model_variant']
           and diffs['n5_cycling_only_notv'] == ['model_variant', 's56_terminal_value_in_objective']
           and arms['n5_cycling_only_notv'][2]['s56_terminal_value_in_objective'] is False
           and diffs['baseline'] == [] and diffs['notv_baseline'] == ['s56_terminal_value_in_objective'], diffs)
        located = {}
        for ref, d in REFERENCES.items():
            rp = os.path.join(REPO, d['eval_dir'], 'evaluation_record.json')
            rec = json.load(open(rp))
            want = keys['baseline' if ref == 'baseline' else 'notv_baseline' if ref == 'notv' else 'x0']['eval_key']
            located[ref] = {'eval_dir': d['eval_dir'], 'record_eval_key': rec.get('eval_key'), 'composed': want,
                            'record_sha256': DC._sha(rp), 'cap': rec.get('cap'), 'cycles_run': rec.get('cycles_run'),
                            'record_tv_flag': rec.get('s56_terminal_value_in_objective'),
                            'record_model_variant': rec.get('model_variant'),
                            'record_flex': rec.get('flex_price_multiplier')}
            ck(f'{ref}: the record carries the key this configuration composes ({d["eval_key16"]}), cap = cycles_run = '
               f'300, TV flag {d["tv"]}, no model variant, flex 2.0',
               rec.get('eval_key') == want and want.startswith(d['eval_key16'])
               and os.path.basename(d['eval_dir']).startswith(d['eval_key16']) and rec.get('cap') == 300
               and rec.get('cycles_run') == 300 and rec.get('model_variant') is None
               and (ref == 'x0' or (rec.get('s56_terminal_value_in_objective') is d['tv']
                                    and rec.get('flex_price_multiplier') == FLEX)), located[ref])
        res['references'] = located
        five = [keys[n]['eval_key'] for n in ENTRIES] + [located['baseline']['record_eval_key'],
                                                          located['notv']['record_eval_key']]
        res['five_keys16'] = [k[:16] for k in five]
        ck('the five keys {A, B, C, 241b04a8 (baseline), fc26835384 (no-credit)} are distinct', len(set(five)) == 5,
           res['five_keys16'])
        ck('control (variant at case-file values) is keyed apart from the baseline (recorded, not an entry)',
           keys['control']['eval_key'] != keys['baseline']['eval_key'])
        entry_keys = {keys[n]['eval_key'] for n in ENTRIES}
        new_root = os.path.join(REPO, args.new_root)
        scan = D.collision_scan(D.committed_spec_files(REPO), entry_keys, new_root, allowed_roots=[],
                                predecessor_roots=[])
        res['collision_scan'] = {'n_files_scanned': scan['n_files_scanned'],
                                 'n_excluded_own_root': len(scan['excluded_own_root']),
                                 'collisions': scan['collisions'], 'refusals': scan['refusals'],
                                 'scope': 'git ls-files data/SRP1/Results: campaign_spec_* / search_spec_* / '
                                          'phase_spec_* / pilot_spec_* / launches/launch_*.json (D.committed_spec_files);'
                                          ' the new root excluded (W105)'}
        ck('no committed spec / launch record carries an entry key (new root excluded)',
           not scan['collisions'] and not scan['refusals'], scan['collisions'])
        disk = D.confirm_disk_key_scan(REPO, D.CONFIRM_DISK_SCAN_REL, sorted(entry_keys))
        res['disk_key_scan'] = disk
        ck('no evaluation_record.json under data/SRP1/Results carries an entry key', not disk['hits'], disk['hits'])
    except Exception as error:  # noqa: BLE001
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
    return _finish(res, ck, out_path)


# ======================================================================================================================
#  --code-diff
# ======================================================================================================================
CHILD_ROOT_MODULE = 'p515_s44_campaign_harness'
PARENT_MODULES = ('p515_s56_degr_ladder_n5', 'p515_s56_degr_ladder_n5_eval', SCRIPT[:-3])
INPUT_PATHS = ('data/SRP1/SRP1.json', 'data/SRP1/SharedESS', os.path.join(REL, 'instances_v1'))


def import_closure(repo, roots):
    """Static transitive closure of repository modules from `roots`: every `import` / `from ... import` anywhere in a
    module (function bodies included), and every string literal equal to a repository module name (the dynamic
    `importlib.import_module` / `import_disarmed_diagnostic` constants) -- an over-approximation, which only widens the
    identity claim."""
    local = {f[:-3] for f in os.listdir(repo) if f.endswith('.py')}
    seen, todo, via = set(), list(roots), {r: 'root' for r in roots}
    while todo:
        m = todo.pop()
        if m in seen or m not in local:
            continue
        seen.add(m)
        tree = ast.parse(open(os.path.join(repo, m + '.py')).read())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split('.')[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module.split('.')[0]]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in local:
                names = [node.value]
            for n in names:
                if n in local and n not in seen:
                    via.setdefault(n, m)
                    todo.append(n)
    return sorted(seen), {k: v for k, v in via.items() if k in seen}


def _diff_hunks(a, b, files):
    if not files:
        return {}
    stat = subprocess.run(['git', 'diff', '--numstat', a, b, '--', *files] if b else
                          ['git', 'diff', '--numstat', a, '--', *files], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout
    out = {}
    for line in stat.splitlines():
        add, rem, path = line.split('\t')
        heads = subprocess.run(['git', 'diff', '-U0', a, *([b] if b else []), '--', path], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout
        hunks = [h.split('@@')[2].strip() for h in heads.splitlines() if h.startswith('@@') and h.count('@@') >= 2]
        out[path] = {'added': add, 'removed': rem, 'n_hunks': len(hunks),
                     'hunk_contexts': sorted(set(hunks))}
    return out


def code_diff_mode(args):
    out_path = os.path.join(REPO, args.out_dir, 'code_diff.json')
    if os.path.exists(out_path):
        raise SystemExit(f'REFUSED: {out_path} exists (write-once)')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ck = DC.Checks()
    res = {'schema': SCHEMA + '_code_diff', 'started_utc': _utc(), 'provenance': _provenance(), 'error': None}
    try:
        head = _git('rev-parse', 'HEAD').strip()
        child, via = import_closure(REPO, [CHILD_ROOT_MODULE])
        parent, pvia = import_closure(REPO, list(PARENT_MODULES))
        child_files = [m + '.py' for m in child]
        parent_only = [m + '.py' for m in parent if m not in child]
        untracked = [f for f in child_files + parent_only
                     if subprocess.run(['git', 'ls-files', '--error-unmatch', '--', f], cwd=REPO,
                                       capture_output=True).returncode != 0]
        res.update({'head': head, 'child_closure': child_files, 'child_closure_via': via,
                    'parent_side_not_in_child': parent_only, 'parent_via': pvia, 'untracked': untracked,
                    'inputs': list(INPUT_PATHS),
                    'method': 'static AST closure (module docstring); git diff --numstat <ref> HEAD -- <files>, and '
                              'git diff --numstat HEAD -- <files> (working tree); hunk contexts = git diff -U0 @@ '
                              'headers (the enclosing def / class)'})
        heads = {'baseline_241b04a8': REFERENCES['baseline']['git_head'], 'x0_142a0289': REFERENCES['x0']['git_head'],
                 'notv_fc26835384': REFERENCES['notv']['git_head'], 'ladder_degr_2x_v1': LADDER_HEAD}
        res['reference_heads'] = heads
        per = {}
        for lab, h in heads.items():
            per[lab] = {'head': h, 'child_closure': _diff_hunks(h, head, child_files),
                        'inputs': _diff_hunks(h, head, list(INPUT_PATHS)),
                        'parent_side': _diff_hunks(h, head, [f for f in parent_only
                                                             if subprocess.run(['git', 'cat-file', '-e', f'{h}:{f}'],
                                                                               cwd=REPO, capture_output=True
                                                                               ).returncode == 0]),
                        'parent_side_absent_at_ref': [f for f in parent_only
                                                      if subprocess.run(['git', 'cat-file', '-e', f'{h}:{f}'],
                                                                        cwd=REPO, capture_output=True).returncode != 0]}
        per['HEAD_vs_working_tree'] = {'head': head, 'child_closure': _diff_hunks(head, None, child_files),
                                       'inputs': _diff_hunks(head, None, list(INPUT_PATHS)),
                                       'parent_side': _diff_hunks(head, None, parent_only)}
        res['diffs'] = per
        ck(f'the child closure ({len(child_files)} modules) is tracked in git', not [f for f in child_files
                                                                                      if f in untracked], untracked)
        for lab, d in per.items():
            ck(f'{lab}: no change in any child-closure module ({d["head"][:8]} -> '
               f'{"working tree" if lab == "HEAD_vs_working_tree" else "HEAD"})', not d['child_closure'],
               d['child_closure'])
            ck(f'{lab}: no change in the case / instance inputs {list(INPUT_PATHS)}', not d['inputs'], d['inputs'])
        res['harness_sha256_now'] = DC._sha(os.path.join(REPO, 'p515_s44_campaign_harness.py'))
        hs = {}
        for ref, d in REFERENCES.items():
            ld = os.path.dirname(os.path.dirname(os.path.join(REPO, d['eval_dir'])))
            sp = [n for n in os.listdir(ld) if n.startswith('campaign_spec_') and n.endswith('.json')]
            hs[ref] = json.load(open(os.path.join(ld, sp[0])))['harness']['sha256'] if len(sp) == 1 else None
        res['harness_sha256_in_reference_launch_specs'] = hs
        ck('the harness sha256 frozen in each reference launch\'s campaign spec equals the harness now',
           all(v == res['harness_sha256_now'] for v in hs.values()), hs)
    except Exception as error:  # noqa: BLE001
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
    return _finish(res, ck, out_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--models', action='store_true')
    g.add_argument('--keys', action='store_true')
    g.add_argument('--code-diff', action='store_true')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--scratch')
    ap.add_argument('--new-root')
    args = ap.parse_args(argv)
    if args.code_diff:
        return code_diff_mode(args)
    if not args.scratch:
        ap.error('--models / --keys need --scratch')
    if args.keys:
        if not args.new_root:
            ap.error('--keys needs --new-root')
        return keys_mode(args)
    return models_mode(args)


if __name__ == '__main__':
    sys.exit(main())
