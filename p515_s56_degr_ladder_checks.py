"""P5.15 S56 D1a -- degradation ladder at 2x: the ZERO-SOLVE build checks (TASKS.md "S56 final order (author,
2026-12-03)", D1a; the author's order: the reference unit n7_y2025_p0.25_e1 with no ageing and with cycling only, in
the corrected EV model at 2x, TV (i), settled K = 300).

The arms are the harness's existing ageing MODEL VARIANT (Addenda 28-29, W20; `p515_s44_campaign_harness.
validate_model_variant`), carried per entry and keyed:
  no_ageing      {ageing_enabled False, the other three keys at the case-file values}
  cycling_only   {ageing_enabled True, calendar_retention_per_year 1.0, eol_retention_r = the case file's (0.80),
                  available_energy_soh_point 'end'}
  control        {ageing_enabled True, every key at the case-file value} -- must build the baseline's model
  baseline       no variant (the configuration of the settled 2x record of the unit)
The case-file values are read from the 2x settled configuration's `ess_ageing_baseline` declaration (never typed).

MODES (one per invocation; attached, both streams captured; this process's SolveProfileGuard(permitted=()) is
installed before any repository import and verified at 0 with every imported module's guard; no IPOPT call):
  --models --out-dir D   checks 1 and 3. For each (plan in {unit, x0}) x (arm in {baseline, no_ageing, cycling_only,
                         control}): a scratch harness spec frozen with the 2x settled entry options of the driver's own
                         `HarnessOracle.entry_options` (+ the variant), the child declaration, the EV derived instance
                         installed ONCE (with the injection, as the child), the floor-row precheck, production's arm
                         construction (`_construct_arm_planning`) and the harness's OWN configuration hook
                         (`_config_hook_factory`: ESS ageing declaration check, `apply_model_variant` + its probe
                         read-back, the S56 EV settings + staged write + row inventory / TV read-back, the 2x
                         multiplier) -- exactly the child's order. Then the ESSO models are built by production
                         (`_build_subproblem` + `_update_model_with_candidate_solution`, the corrected cohort
                         formulation in force) and, per node / cohort / block year, the D row (standard repn at E = 1:
                         k and n, or the 'D == 0' form), phi from the SoH row (residual at SoH = 0, D = 0, previous
                         SoH = 1), the floor row's bound and each row's active flag are read back (on clones); every
                         ESSO model's NL file (labels off, the production form) is hashed. For x0 additionally two
                         stubbed ADMM cycles (`p515_s56_ev_harness_tests._stub_admm`, the NL-identity precedent) hash
                         every TSO / DSO / ESSO NL file of cycles 1-2.
  --keys --out-dir D --new-root R   check 2: the settled eval keys of the arms (composed by the driver's
                         `compose_eval_key`, recomputed by a scratch `freeze_campaign_spec`), distinct from each other
                         and from the baseline's; the baseline / x0 keys equal the pilot records' (the settled 2x
                         records located); no collision with any committed campaign / search / phase spec or launch
                         record (the new root excluded -- W105), and no evaluation_record.json under data/SRP1/Results
                         carries an arm key.
Output: <out-dir>/models.json, <out-dir>/keys.json (write-once). Scratch (planning reads, working dirs, scratch specs,
NL files) under $TMPDIR / a scratch dir outside the repository, removed by the caller.
Usage:
  NLP_SOLVER_PATH=/usr/local/bin/ipopt <python> -u p515_s56_degr_ladder_checks.py --models \\
      --out-dir data/SRP1/Results/P515S56/degr_ladder_2x_checks_v1 --scratch <dir outside the repo> > log 2> err
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault('MPLBACKEND', 'Agg')

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 D1a degradation-ladder checks (this process never solves)'
                          ).install()

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_degr_ladder_checks_v1'
UNIT = 'n7_y2025_p0.25_e1'
X0 = 'x0'
FLEX = 2.0
ARMS = ('baseline', 'no_ageing', 'cycling_only', 'control')
LADDER_ARMS = ('no_ageing', 'cycling_only')
PILOT_ROOT_REL = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'pilot_ev_v1')
SETTLED_RECORDS = {   # the settled 2x records (pilot_ev_v1, launch 1; the 2x phase served them from this cache root)
    UNIT: os.path.join(PILOT_ROOT_REL, 'launches', 'launch_001', 'evals', 'fe40736832cfbdba_unit_i1'),
    X0: os.path.join(PILOT_ROOT_REL, 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1')}
RTOL = 1e-12


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _git(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def _provenance():
    return {'git_head': _git('rev-parse', 'HEAD').strip(), 'interpreter': sys.executable,
            'nlp_solver_path': os.environ.get('NLP_SOLVER_PATH'), 'script_sha256': _sha(os.path.abspath(__file__)),
            'harness_sha256': _sha(os.path.join(REPO, 'p515_s44_campaign_harness.py')),
            'driver_sha256': _sha(os.path.join(REPO, 'p515_s56_search_driver.py')),
            'production_sha256': {f: _sha(os.path.join(REPO, f)) for f in (
                'shared_energy_storage_data.py', 'shared_resources_planning.py', 'shared_energy_storage_parameters.py')},
            'dirty_tracked': _git('status', '--porcelain', '--untracked-files=no').splitlines()}


class Checks:
    def __init__(self):
        self.items = {}

    def __call__(self, name, ok, detail=None):
        ok = bool(ok)
        self.items[name] = {'ok': ok, 'detail': detail}
        _log(f'{"PASS" if ok else "FAIL"} {name}' + ('' if ok else f' -- {str(detail)[:600]}'))
        return ok

    def summary(self):
        failed = sorted(k for k, v in self.items.items() if not v['ok'])
        return {'n_checks': len(self.items), 'n_pass': len(self.items) - len(failed), 'failed': failed,
                'all_pass': bool(self.items) and not failed}


def _finish(res, ck, out_path, extra_guards=()):
    res['checks'] = ck.items
    res['summary'] = ck.summary()
    guards = {'own': {'label': GUARD.label, 'counts': dict(GUARD.counts), 'verify_0': GUARD.verify(0)}}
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
#  the arms (variants from the declared case-file ageing values)
# ======================================================================================================================
def settled_config(data_root=REPO):
    """The 2x settled harness configuration (the driver's `phase_harness_config(2.0)`, = the fixed-plan module's at
    (2.0, TV True)) and the variants built from its `ess_ageing_baseline` declaration."""
    import p515_s56_search_driver as D
    import p515_s56_fixed_plan as FP
    hz = FP.fixed_harness_config(data_root, FLEX, True)
    if FP.declared_levels(hz) != (FLEX, True):
        raise RuntimeError(f'the 2x settled configuration declares {FP.declared_levels(hz)}')
    hz_phase = D.phase_harness_config(data_root, FLEX)
    if json.dumps(hz, sort_keys=True) != json.dumps(hz_phase, sort_keys=True):
        raise RuntimeError('fixed_harness_config(2.0, True) differs from phase_harness_config(2.0)')
    decl = hz['by_depth']['settled']['configuration']['ess_ageing_baseline']
    case = {'eol_retention_r': float(decl['calibration']['eol_retention_r']),
            'calendar_retention_per_year': float(decl['calendar_retention_per_year']),
            'available_energy_soh_point': 'end', 'ageing_enabled': True}
    variants = {'baseline': None,
                'no_ageing': dict(case, ageing_enabled=False),
                'cycling_only': dict(case, calendar_retention_per_year=1.0),
                'control': dict(case)}
    return hz, decl, variants


def arm_entry_options(orc, z, variant):
    import p515_s44_campaign_harness as H
    opts = orc.entry_options(z, 'settled')
    if variant is not None:
        opts['model_variant'] = H.validate_model_variant(variant)
    return opts


# ======================================================================================================================
#  read-backs on built ESSO models (clones; zero solves)
# ======================================================================================================================
def triple_readback(model, sed, y_inv):
    """Per block year y of cohort y_inv (every (D, SoH, floor) triple production registered in
    `_esso_cohort_constraints`, via the harness's `_degradation_triples`), on a CLONE: the D row's standard repn at
    E = 1 (form 'D == 0' or 'D * 2kE == 365 n avg', k, n), phi from the SoH row (residual at SoH = 0, D = 0, previous
    SoH = 1: -phi**n), the floor row's lower bound, and each row's active flag on the ORIGINAL model."""
    import pyomo.environ as pe
    from pyomo.repn import generate_standard_repn
    import p515_s44_campaign_harness as H
    years = list(sed.years)
    n_data = sed.years[years[y_inv]]
    orig = H._degradation_triples(model, y_inv)
    active = {y: [bool(r.active) for r in rows] for y, rows in orig.items()}
    clone = model.clone()
    triples = H._degradation_triples(clone, y_inv)
    clone.es_e_investment_fixed[y_inv].set_value(1.0)
    for y in triples:   # an inactive cohort's Vars are FIXED (D 0, SoH 1, avg 0): unfixed on the CLONE so the rows'
        for var in (clone.es_D_per_unit[y_inv, y], clone.es_avg_ch_dch_per_unit[y_inv, y],   # form is read, not
                    clone.es_soh_per_unit_cumul[y_inv, y]):                                  # folded into constants
            var.unfix()
    out = {}
    for y in sorted(triples):
        d_row, soh_row, floor_row = triples[y]
        repn = generate_standard_repn(d_row.body, compute_values=True)
        coefs = {v.local_name if hasattr(v, 'local_name') else v.name: float(c)
                 for v, c in zip(repn.linear_vars, repn.linear_coefs)}
        d_name = clone.es_D_per_unit[y_inv, y].name
        a_name = clone.es_avg_ch_dch_per_unit[y_inv, y].name
        names = {v.name: float(c) for v, c in zip(repn.linear_vars, repn.linear_coefs)}
        c_d, c_a = names.get(d_name, 0.0), names.get(a_name, 0.0)
        const = float(repn.constant or 0.0)
        lo = None if d_row.lower is None else float(pe.value(d_row.lower))
        up = None if d_row.upper is None else float(pe.value(d_row.upper))
        other = sorted(k for k in names if k not in (d_name, a_name))
        if c_a == 0.0 and c_d == 1.0 and const == 0.0 and lo == 0.0 and up == 0.0 and not other \
                and repn.nonlinear_expr is None:
            form, k, n = 'D == 0', None, None
        else:
            form = 'D * 2kE == 365 n avg' if (repn.nonlinear_expr is None and not other and c_d > 0.0
                                              and c_a < 0.0) else 'unrecognized'
            k, n = c_d / 2.0, -c_a / 365.0
        s_var = clone.es_soh_per_unit_cumul[y_inv, y]
        d_var = clone.es_D_per_unit[y_inv, y]
        s_var.set_value(0.0, skip_validation=True)
        d_var.set_value(0.0, skip_validation=True)
        if y > y_inv:
            clone.es_soh_per_unit_cumul[y_inv, y - 1].set_value(1.0, skip_validation=True)
        phi_pow_n = -H._eq_residual(soh_row)
        phi = phi_pow_n ** (1.0 / n_data) if phi_pow_n > 0.0 else None
        out[str(y)] = {'block_year': str(years[y]), 'd_row_form': form, 'k': k, 'n_from_d_row': n,
                       'd_row_coefs_at_E1': {'D': c_d, 'avg': c_a, 'const': const, 'other_vars': other},
                       'phi_pow_n': phi_pow_n, 'phi': phi, 'n_years_data': n_data,
                       'floor_lower': None if floor_row.lower is None else float(pe.value(floor_row.lower)),
                       'rows_active_D_SoH_floor': active[y]}
    del clone
    return out


def esso_readback(models, sed, nl_dir):
    import pyomo.environ as pe  # noqa: F401
    out = {}
    for node_id, m in models.items():
        cohorts = {}
        for y_inv in m.years:
            cohorts[str(list(sed.years)[y_inv])] = {
                'inactive': bool(m._esso_cohort_inactive.get(y_inv)),
                'E_investment': float(m.es_e_investment_fixed[y_inv].value),
                'triples': triple_readback(m, sed, y_inv)}
        path = os.path.join(nl_dir, f'esso_{node_id}.nl')
        m.write(path, format='nl', io_options={'symbolic_solver_labels': False})
        nl = _sha(path)
        os.remove(path)
        out[str(node_id)] = {'cohort_formulation': getattr(m, '_esso_cohort_formulation', None),
                             'has_cohort_units_registry': hasattr(m, '_esso_cohort_units_rows'),
                             'nl_sha256': nl, 'cohorts': cohorts}
    return out


# ======================================================================================================================
#  --models
# ======================================================================================================================
def _child_like(H, G, hspec, entry, floor_rows, scratch, tag, floor_identity):
    """The child's order up to the run: declaration, arm construction, the configuration hook. -> (planning, sed,
    candidate, holder, report)."""
    plan = H.s56_child_declaration(hspec, entry)
    inv_map = H.investment_map_from_canonical(entry['canonical'])
    inv_year = H.investment_year_from_canonical(entry['canonical'])
    eff_overrides = H.validate_overrides(entry['overrides'] if 'overrides' in entry
                                         else (hspec['configuration'].get('overrides') or {}))
    mv = H.validate_model_variant(entry.get('model_variant'))
    if mv is not None and (hspec.get('model_variant_label') != H.MODEL_VARIANT_LABEL
                           or entry.get('model_variant_label') != H.MODEL_VARIANT_LABEL):
        raise RuntimeError('model variant without its label at spec and entry level')
    report, holder = {}, {}
    planning, sed, candidate = G._construct_arm_planning(
        hspec['configuration']['arm_label'], os.path.join(scratch, f'arm_{tag}'), report, investment_map=inv_map,
        eval_id=f'p515s56degr_{tag}', num_max_iters_override=int(hspec['cap']), apply_rho=False,
        investment_year=inv_year)   # the child passes the spec cap (the hook checks num_max_iters == cap)
    hook = H._config_hook_factory(
        hspec, holder, overrides=eff_overrides, model_variant=mv, investment_year=inv_year,
        expected_floor_rows=floor_rows,
        flex_price_multiplier=H.validate_flex_price_multiplier(entry.get('flex_price_multiplier')),
        interface_coupling=H.validate_interface_coupling(entry.get('interface_coupling')), s56_ev_plan=plan)
    hook(planning=planning, sed=sed, candidate=candidate, report=report)
    return planning, sed, candidate, holder, report, inv_year


def _holder_view(holder):
    mv = holder.get('model_variant_applied') or {}
    rb = holder.get('model_variant_readback_pre_run') or {}
    ev = holder.get('s56_ev_plan_applied') or {}
    ea = holder.get('ess_ageing_verified_pre_run') or {}
    return {'model_variant_apply_checks': mv.get('checks'),
            'model_variant_expected_in_model': mv.get('expected_in_model'),
            'model_variant_readback_pre_run_all_match': rb.get('all_match'),
            'model_variant_readback_pre_run': {n: {'readback': {k: v['readback'].get(k) for k in (
                'd_row_form', 'k', 'phi_cal_in_model', 'available_energy_soh_point', 'floor_row_lower')},
                'checks': v['checks']} for n, v in (rb.get('per_node') or {}).items()},
            'ess_ageing_checks': ea.get('checks'),
            'ess_ageing_readback_all_match': (ea.get('readback_pre_run') or {}).get('all_match'),
            's56_ev_plan_all_ok': ev.get('all_ok'), 's56_ev_plan_in_force': ev.get('in_force'),
            's56_ev_plan_floor_rows_identical_to_precheck': ev.get('floor_rows_identical_to_precheck'),
            's56_ev_plan_probe_tv_ok': {n: v.get('tv_ok') for n, v in (ev.get('probe_readback') or {}).items()},
            's56_ev_plan_row_inventory_ok': {n: v.get('row_inventory_ok')
                                             for n, v in (ev.get('probe_readback') or {}).items()},
            'hook_order': holder.get('s56_hook_order'),
            'flex_price_multiplier': (holder.get('flex_price_applied') or {}).get('flex_price_multiplier')}


def models_mode(args):
    out_path = os.path.join(REPO, args.out_dir, 'models.json')
    if os.path.exists(out_path):
        raise SystemExit(f'REFUSED: {out_path} exists (write-once)')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    scratch = os.path.abspath(args.scratch)
    if scratch.startswith(REPO + os.sep):
        raise SystemExit('REFUSED: the scratch dir must lie outside the repository')
    if os.path.exists(scratch):
        raise SystemExit(f'REFUSED: scratch {scratch} exists')
    os.makedirs(scratch)
    ck = Checks()
    res = {'schema': SCHEMA + '_models', 'started_utc': _utc(), 'provenance': _provenance(), 'error': None,
           'scratch': scratch, 'arms': {}, 'plans': [UNIT, X0]}
    extra = []
    try:
        import p515_s56_search_driver as D
        import p515_s44_campaign_harness as H
        import p515_g_g1_g4_admm_gates as G
        import shared_energy_storage_data as SED
        import p515_s56_ev_harness_tests as T
        from p515_s40_polish_gap import _build_floor_rows
        extra.append(('p515_s56_ev_harness_tests', T.GUARD))
        G.O.WORK_DIR = os.path.join(scratch, 'work')   # the oracle's working dirs out of the repository
        hz, decl, variants = settled_config()
        res['ess_ageing_baseline_declared'] = decl
        res['variants'] = variants
        lattice = D.build_lattice(REPO)[0]
        by_label = {lattice.label(z): z for z in D.enumerate_domain(lattice)}
        spec_like = {'harness': hz, 'oracle': {'kind': 'harness'}, 'search_id': 'degr_checks', 'arm': 'degr_checks',
                     'mapping': D.MAPPING_PARAMETERS}
        orc = D.HarnessOracle(spec_like, lattice, lock_path=None)
        bd = hz['by_depth']['settled']
        # the derived EV instance, installed ONCE (the child's first step; identical for every arm)
        ev_decl = bd['entry_options'][H.S56_EV_PROFILES_KEY]
        import p515_s56_ev_injection as EVI
        profiles = EVI.load_profiles(os.path.join(REPO, ev_decl['profiles_path']),
                                     expected_sha256=ev_decl['profiles_sha256'])
        ev_rec = {}
        installed = H.install_derived_instance(H.validate_derived_instance(bd['configuration']['derived_instance']),
                                               os.path.join(scratch, 'derived'), ev_profiles=profiles,
                                               ev_record=ev_rec)
        res['derived_installed'] = {k: installed[k] for k in ('case_path', 'case_sha256_in_child',
                                                              'scenario_checksum_in_child', 'instance_label')}
        res['ev_injection_at_read'] = ev_rec
        ck('EV derived instance installed with one injection; checksum = the declaration',
           installed['scenario_checksum_in_child'] == bd['configuration']['derived_instance']['scenario_checksum']
           and ev_rec.get('hook_calls') == 1 and (ev_rec.get('assertion_post_read') or {}).get('ok') is True)
        _cc, floor_rows, _fc = _build_floor_rows('p515s56degr_precheck')
        built = {}
        for plan_label in (UNIT, X0):
            z = by_label[plan_label]
            for arm in ARMS:
                tag = f'{plan_label}_{arm}'.replace('.', 'p')
                _log(f'--- {plan_label} / {arm}')
                opts = arm_entry_options(orc, z, variants[arm])
                cfg = dict(copy.deepcopy(bd['configuration']), name=f'D1a checks {tag} (zero solves)')
                _sp, sha, hspec = H.freeze_campaign_spec(
                    os.path.join(scratch, 'specs', tag), f'degr_checks_{tag}', [(tag, None, opts)], cfg, bd['cap'], 1,
                    ['P5.15 S56 D1a zero-solve checks'], required_consecutive_cycles=hz['required_consecutive_cycles'],
                    extra={'test_only_probe': 'D1a degradation-ladder checks (zero solves)'})
                entry = hspec['candidates'][0]
                key = orc.eval_key(z, 'settled') if variants[arm] is None else D.compose_eval_key(
                    H, bd['configuration'], opts, int(bd['cap']), H.candidate_key(lattice.canonical_of_z(tuple(z))))
                planning, sed, candidate, holder, report, inv_year = _child_like(
                    H, G, hspec, entry, floor_rows, scratch, tag, None)
                settings = SED._esso_ageing_model_settings(sed)
                models = {n: SED._build_subproblem(sed, n) for n in sed.active_distribution_network_nodes}
                for n, m in models.items():
                    SED._update_model_with_candidate_solution(sed, {n: m}, {n: candidate['investment'][n]})
                nl_dir = os.path.join(scratch, 'nl', tag)
                os.makedirs(nl_dir)
                rb = esso_readback(models, sed, nl_dir)
                # the child's post-run variant captures, rehearsed on these corrected-cohort models (clones; the
                # harness's own functions): an exception here would surface after a 2.5 h run
                term = {}
                if entry.get('model_variant') is not None:
                    mrt = H.model_variant_readback_models(models, sed, entry['model_variant'], inv_year, clone=True)
                    term['model_variant_readback_all_match'] = mrt['all_match']
                    term['model_variant_readback_checks'] = {n: v['checks'] for n, v in mrt['per_node'].items()}
                att = H.ageing_trajectory_terminal(models, sed)
                term['ageing_trajectory_terminal_ok'] = isinstance(att, dict) and 'nodes' in att
                term['ageing_trajectory_terminal_switches'] = {k: att.get(k) for k in ('available_energy_soh_point',
                                                                                     'ageing_enabled')}
                del models
                row = {'eval_key': entry['eval_key'], 'eval_key_recomposed': key,
                       'eval_key_recomputes': entry['eval_key'] == key, 'investment_year': inv_year,
                       'model_variant': entry.get('model_variant'),
                       'production_settings_in_force': {'available_energy_soh_point': settings[0],
                                                        'ageing_enabled': settings[1]},
                       'cohort_formulation_in_force': getattr(sed.params, 'cohort_formulation', None),
                       'hook': _holder_view(holder), 'esso': rb, 'terminal_capture_rehearsal': term,
                       'investment_written': {str(n): {str(y): dict(v) for y, v in per.items()}
                                              for n, per in candidate['investment'].items()}}
                if plan_label == X0 and args.stub_admm:
                    planning.params.admm.num_max_iters = 2   # two stubbed cycles (after the hook's cap check)
                    stubs = T.NLStubs(nl_dir)
                    _models, state = T._stub_admm(planning, sed, candidate, stubs, 2)
                    row['stub_admm'] = {'n_cycles': len((state or {}).get('admm_diagnostics') or []),
                                        'nl_hashes': stubs.nl_hashes, 'stub_calls': stubs.calls,
                                        'diagnostics': [T._diag(e) for e in (state or {}).get('admm_diagnostics')
                                                        or []]}
                    del _models
                built[(plan_label, arm)] = row
                res['arms'].setdefault(plan_label, {})[arm] = row
                del planning, sed, candidate
        evaluate_models(ck, built, variants, res)
    except Exception as error:  # noqa: BLE001 -- recorded
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
    return _finish(res, ck, out_path, extra_guards=extra)


def _all_triples(row):
    for node, nd in row['esso'].items():
        for coh, cd in nd['cohorts'].items():
            for y, t in cd['triples'].items():
                yield node, coh, y, cd, t


def _close(a, b):
    return a is not None and b is not None and abs(a - b) <= RTOL * max(abs(a), abs(b), 1.0)


def evaluate_models(ck, built, variants, res):
    import math
    case = variants['control']
    for plan in (UNIT, X0):
        for arm in ARMS:
            r = built[(plan, arm)]
            h = r['hook']
            ck(f'{plan}/{arm}: the child hook accepted the entry (S56 settings + staged write + row inventory + TV '
               f'read-back all ok; floor rows = precheck; order EV -> settings -> multiplier; multiplier 2.0)',
               h['s56_ev_plan_all_ok'] is True and h['s56_ev_plan_floor_rows_identical_to_precheck'] is True
               and h['hook_order'] == ['ev_assertion', 'esso_settings_and_staged_write', 'flex_price_multiplier']
               and h['flex_price_multiplier'] == FLEX, {k: h[k] for k in ('s56_ev_plan_all_ok', 'hook_order')})
            ck(f'{plan}/{arm}: eval key recomputed by the driver composition', r['eval_key_recomputes'])
            ck(f'{plan}/{arm}: the corrected cohort model is built (cohort_formulation in force on every ESSO model = '
               f'the 2x configuration\'s; the cohort-units registry present)',
               all(nd['cohort_formulation'] == r['cohort_formulation_in_force'] == 'independent_units_all_node_years'
                   and nd['has_cohort_units_registry'] for nd in r['esso'].values()),
               {n: nd['cohort_formulation'] for n, nd in r['esso'].items()})
            if variants[arm] is not None:
                ck(f'{plan}/{arm}: apply_model_variant checks and its probe read-back all match',
                   all((h['model_variant_apply_checks'] or {}).values())
                   and h['model_variant_readback_pre_run_all_match'] is True, h['model_variant_apply_checks'])
            tr = r['terminal_capture_rehearsal']
            ck(f'{plan}/{arm}: the post-run captures run on the corrected models (ageing_trajectory_terminal'
               + ('; model_variant_readback_models all match on clones)' if variants[arm] is not None else ')'),
               tr['ageing_trajectory_terminal_ok'] and (variants[arm] is None
                                                        or tr.get('model_variant_readback_all_match') is True), tr)
            want = (variants[arm] or case)
            ck(f'{plan}/{arm}: production switch _esso_ageing_model_settings reads the arm',
               r['production_settings_in_force'] == {'available_energy_soh_point': want['available_energy_soh_point'],
                                                     'ageing_enabled': want['ageing_enabled']},
               r['production_settings_in_force'])
    base = built[(UNIT, 'baseline')]
    k_case = None
    for plan in (UNIT, X0):
        b = built[(plan, 'baseline')]
        tri_b = {(n, c, y): t for n, c, y, _cd, t in _all_triples(b)}
        ks = {t['k'] for t in tri_b.values()}
        phis = [t['phi'] for t in tri_b.values()]
        k_case = next(iter(ks)) if len(ks) == 1 else None
        ck(f'{plan}/baseline: every triple has the ageing D row with one k and phi = the case file\'s '
           f'{case["calendar_retention_per_year"]}',
           all(t['d_row_form'] == 'D * 2kE == 365 n avg' for t in tri_b.values()) and len(ks) == 1
           and all(_close(p, case['calendar_retention_per_year']) for p in phis),
           {'k': sorted(ks), 'phi_range': [min(phis), max(phis)], 'n_triples': len(tri_b)})
        res.setdefault('k_case_file', {})[plan] = k_case
        na = built[(plan, 'no_ageing')]
        tri = list(_all_triples(na))
        ck(f'{plan}/no_ageing: every cohort / block-year D row is D == 0 and phi == 1 (exactly), floor bound '
           f'unchanged',
           all(t['d_row_form'] == 'D == 0' and t['phi'] == 1.0 for _n, _c, _y, _cd, t in tri)
           and all(t['floor_lower'] == tri_b[(n, c, y)]['floor_lower'] for n, c, y, _cd, t in tri)
           and len(tri) == len(tri_b), {'n_triples': len(tri)})
        co = built[(plan, 'cycling_only')]
        tri = list(_all_triples(co))
        ck(f'{plan}/cycling_only: every triple phi == 1 (exactly); the D row unchanged (same form, k, n and '
           f'coefficients at E = 1 as the baseline, bitwise); floor bound unchanged',
           all(t['phi'] == 1.0 and t['d_row_form'] == tri_b[(n, c, y)]['d_row_form']
               and t['k'] == tri_b[(n, c, y)]['k'] and t['n_from_d_row'] == tri_b[(n, c, y)]['n_from_d_row']
               and t['d_row_coefs_at_E1'] == tri_b[(n, c, y)]['d_row_coefs_at_E1']
               and t['floor_lower'] == tri_b[(n, c, y)]['floor_lower'] for n, c, y, _cd, t in tri)
           and len(tri) == len(tri_b), {'n_triples': len(tri)})
        ct = built[(plan, 'control')]
        ck(f'{plan}/control: every ESSO model NL file identical to the baseline\'s (variant at the case-file values)',
           all(ct['esso'][n]['nl_sha256'] == b['esso'][n]['nl_sha256'] for n in b['esso']),
           {n: [b['esso'][n]['nl_sha256'][:12], ct['esso'][n]['nl_sha256'][:12]] for n in b['esso']})
        ck(f'{plan}/control: every triple read-back identical to the baseline\'s',
           {(n, c, y): t for n, c, y, _cd, t in _all_triples(ct)} == tri_b)
    # the unit: which cohort is live, and the ESSO NL of the arms differs from the baseline at node 7 only
    live = [(n, c) for n, nd in base['esso'].items() for c, cd in nd['cohorts'].items() if not cd['inactive']]
    ck(f'{UNIT}: exactly one live cohort (node 7, 2025, E = 1 MWh); its D / SoH / floor rows active in every block',
       live == [('7', '2025')] and base['esso']['7']['cohorts']['2025']['E_investment'] == 1.0
       and all(t['rows_active_D_SoH_floor'] == [True, True, True]
               for t in base['esso']['7']['cohorts']['2025']['triples'].values()), live)
    for arm in LADDER_ARMS:
        r = built[(UNIT, arm)]
        ck(f'{UNIT}/{arm}: the ESSO NL differs from the baseline at node 7 (the live cohort) and only there',
           r['esso']['7']['nl_sha256'] != base['esso']['7']['nl_sha256']
           and all(r['esso'][n]['nl_sha256'] == base['esso'][n]['nl_sha256'] for n in base['esso'] if n != '7'),
           {n: r['esso'][n]['nl_sha256'][:12] for n in r['esso']})
    k_formula = None
    if k_case is not None:
        cal = res['ess_ageing_baseline_declared']['calibration']
        k_formula = cal['cycles_n'] * cal['reference_dod_d'] / (-math.log(cal['eol_retention_r']))
        ck('baseline k = N D / (-ln R) of the declaration (relative 1e-12)', _close(k_case, k_formula),
           {'k_model': k_case, 'k_formula': k_formula})
    # check 3: x0
    b = built[(X0, 'baseline')]
    ck('x0: every cohort at every node inactive (no storage), so every D / SoH / floor row deactivated',
       all(cd['inactive'] for nd in b['esso'].values() for cd in nd['cohorts'].values())
       and all(t['rows_active_D_SoH_floor'] == [False, False, False] for _n, _c, _y, _cd, t in _all_triples(b)))
    x0_same = {}
    for arm in ARMS[1:]:
        r = built[(X0, arm)]
        same_esso = all(r['esso'][n]['nl_sha256'] == b['esso'][n]['nl_sha256'] for n in b['esso'])
        same_stub = None
        if 'stub_admm' in r and 'stub_admm' in b:
            same_stub = (r['stub_admm']['nl_hashes'] == b['stub_admm']['nl_hashes']
                         and r['stub_admm']['diagnostics'] == b['stub_admm']['diagnostics'])
        x0_same[arm] = {'esso_nl_identical': same_esso, 'stub_admm_nl_and_diagnostics_identical': same_stub,
                        'n_stub_nl': len((r.get('stub_admm') or {}).get('nl_hashes') or {})}
        ck(f'x0/{arm}: the built model is unchanged by the variant (every ESSO NL identical to the baseline\'s'
           + ('; two stubbed ADMM cycles: every TSO / DSO / ESSO NL file and the per-cycle diagnostics identical)'
              if same_stub is not None else ')'),
           same_esso and same_stub is not False, x0_same[arm])
    res['x0_variant_identity'] = x0_same
    res['k_from_formula'] = k_formula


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
    ck = Checks()
    res = {'schema': SCHEMA + '_keys', 'started_utc': _utc(), 'provenance': _provenance(), 'error': None,
           'new_root': args.new_root}
    try:
        import p515_s56_search_driver as D
        import p515_s44_campaign_harness as H
        hz, _decl, variants = settled_config()
        lattice = D.build_lattice(REPO)[0]
        by_label = {lattice.label(z): z for z in D.enumerate_domain(lattice)}
        orc = D.HarnessOracle({'harness': hz, 'oracle': {'kind': 'harness'}, 'search_id': 'degr_keys',
                               'arm': 'degr_keys', 'mapping': D.MAPPING_PARAMETERS}, lattice, lock_path=None)
        bd = hz['by_depth']['settled']
        keys = {}
        for plan_label in (UNIT, X0):
            z = by_label[plan_label]
            ck_ = H.candidate_key(lattice.canonical_of_z(tuple(z)))
            for arm in ARMS:
                opts = arm_entry_options(orc, z, variants[arm])
                k = D.compose_eval_key(H, bd['configuration'], opts, int(bd['cap']), ck_)
                tag = f'{plan_label}_{arm}'.replace('.', 'p')
                _sp, _sha8, hspec = H.freeze_campaign_spec(
                    os.path.join(scratch, tag), f'degr_keys_{tag}', [(tag, None, opts)],
                    dict(copy.deepcopy(bd['configuration']), name=f'D1a keys {tag}'), bd['cap'], 1,
                    ['P5.15 S56 D1a key check'], required_consecutive_cycles=hz['required_consecutive_cycles'],
                    extra={'test_only_probe': 'D1a key check'})
                keys[(plan_label, arm)] = {'eval_key': k, 'frozen_eval_key': hspec['candidates'][0]['eval_key'],
                                           'candidate_key': ck_}
        res['keys'] = {f'{p}/{a}': v for (p, a), v in keys.items()}
        ck('every composed key equals the key a scratch freeze_campaign_spec gives',
           all(v['eval_key'] == v['frozen_eval_key'] for v in keys.values()))
        # the settled 2x records located (pilot_ev_v1 launch 1) by exact key
        located = {}
        for plan_label, rel in SETTLED_RECORDS.items():
            rec = json.load(open(os.path.join(REPO, rel, 'evaluation_record.json')))
            located[plan_label] = {'eval_dir': rel, 'record_eval_key': rec.get('eval_key'),
                                   'record_sha256': _sha(os.path.join(REPO, rel, 'evaluation_record.json')),
                                   'cap': rec.get('cap'), 'cycles_run': rec.get('cycles_run')}
            ck(f'{plan_label}: the settled 2x record carries the baseline key of this configuration',
               rec.get('eval_key') == keys[(plan_label, 'baseline')]['eval_key'],
               [rec.get('eval_key', '')[:16], keys[(plan_label, 'baseline')]['eval_key'][:16]])
        res['settled_records'] = located
        unit = {a: keys[(UNIT, a)]['eval_key'] for a in ARMS}
        ck('unit: the two ladder arms\' keys differ from each other and from the baseline\'s',
           len({unit['baseline'], unit['no_ageing'], unit['cycling_only']}) == 3)
        ck('unit: the control (variant at case-file values) is keyed apart from the baseline (a variant always enters '
           'the key) -- recorded, not a ladder arm', unit['control'] != unit['baseline'])
        arm_keys = {unit['no_ageing'], unit['cycling_only']}
        new_root = os.path.join(REPO, args.new_root)
        files = D.committed_spec_files(REPO)
        scan = D.collision_scan(files, arm_keys, new_root, allowed_roots=[], predecessor_roots=[])
        res['collision_scan'] = {'n_files_scanned': scan['n_files_scanned'],
                                 'n_excluded_own_root': len(scan['excluded_own_root']),
                                 'collisions': scan['collisions'], 'refusals': scan['refusals'],
                                 'scope': 'git ls-files data/SRP1/Results: campaign_spec_* / search_spec_* / '
                                          'phase_spec_* / launches/launch_*.json; the new root excluded (W105)'}
        ck('no committed spec / launch record carries a ladder-arm key (new root excluded)',
           not scan['collisions'] and not scan['refusals'], scan['collisions'])
        disk = D.confirm_disk_key_scan(REPO, D.CONFIRM_DISK_SCAN_REL, sorted(arm_keys))
        res['disk_key_scan'] = disk
        ck('no evaluation_record.json under data/SRP1/Results carries a ladder-arm key', not disk['hits'],
           disk['hits'])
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
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--scratch', required=True)
    ap.add_argument('--new-root')
    ap.add_argument('--no-stub-admm', dest='stub_admm', action='store_false')
    args = ap.parse_args(argv)
    if args.keys:
        if not args.new_root:
            ap.error('--keys needs --new-root')
        return keys_mode(args)
    return models_mode(args)


if __name__ == '__main__':
    sys.exit(main())
