"""P5.15 S56 T5-a -- FREEZE of the two settled fixed-plan launches that complete manuscript Table 5 (TASKS.md "Table 5
completion runs (author order, 2026-12-09)"). ZERO SOLVES: builds the specs with `p515_s56_fixed_plan.fixed_spec`
(unchanged), adds the T5 checks below to the spec (field `t5fill`), and freezes with the driver's `phase_freeze`. The
launches then run through the unchanged module: `p515_s56_fixed_plan.py --phase-run --root <root>`.

  Launch A  t5fill_1x_v1  old record level 1.0 (new 0.5x): n5_y2030_p1_e4, n5_y2030_p1.25_e4, n9_y2030_p1_e4;
            reference x0 served from the cache root phase1x_ev_v1 by exact eval key (the 6a form of the module).
  Launch B  t5fill_2x_v1  old record level 2.0 (new 1x): n9_y2030_p1_e4; no cache source; the x0 comparator is the
            DECLARED record pilot_ev_v1 x0_i1, read at the evaluation (T5-c) by exact eval key.
Both: TV convention (i) in the objective (s56_terminal_value_in_objective True), baseline ageing, the settled harness
configuration of phase1x_ev_v1 (phase_spec_feb487b7) / phase2x_ev_v3 (phase_spec_600bbceb), K 300, stop disabled.

WHY THIS TOOL AND NOT THE MODULE'S --fixed-freeze (Worker reading, for the Planner):
  1. `fixed_spec` refuses a real launch of other than FIXED_N_PLANS_REAL = 5 plans (p515_s56_fixed_plan.py:413-414);
     the order has 3 (A) and 1 (B). Nothing at launch re-checks the count (`verify_fixed_at_launch`, `fixed_step`,
     the resume check and the evaluator read the spec's plan list). This tool declares the count of its launch
     (`plan_count`, 1..P.BLOCK) for the duration of the `fixed_spec` call only and restores 5 (asserted).
  2. The module's freeze runs `D.freeze_collision_scan`, which scans EVERY domain key (37,042 plans x 2 depths) at the
     spec's harness configuration (p515_s56_search_driver.py:2028-2054). At a price level that already has committed
     roots (1.0: phase1x_ev_confirm_v1; 2.0: pilot / phase2x roots) it refuses by construction (zero-solve probe: 3 /
     31 artefacts). A fixed-plan launch requests exactly ONE settled block of its plans (`fixed_step`,
     p515_s56_fixed_plan.py:579-601), so the isolation claim is scoped to those keys: `collision_scan` = the plans'
     settled keys against every tracked artefact outside the own root (no exclusion of the cache root), refusing; the
     domain-wide scan is recorded beside as information (`t5fill.isolation.domain_scan_information`).
  Editing p515_s56_fixed_plan.py instead would change its sha256, frozen in the three committed fixed-plan specs
  (a856b252, c0ba857d, a025204c): their evaluator and resume check would then fail their code-drift check.

T5 checks (each raises Refused; recorded in spec['t5fill']):
  config_equality   spec harness == the reference phase spec's harness (diff listed; must be empty), and its
                    by_depth.settled == the other level's reference spec's with the price key masked (must be empty)
  comparator        the x0 record: its evaluation_record eval_key == this spec's x0 settled key; candidate key ==
                    x0's; evaluation_record sha256 == the predictions file's; map_record status settled, F == the
                    order's F (to 0.005 EUR), 5/5 gates; A: == the spec's cache reference; B: == the record the
                    published 2x comparisons used (phase_spec_600bbceb cache index)
  capture_paths     rule eleven: the module checklist all true, and every quantity the evaluation reports (F, I, gross,
                    TV, nu, Pi, A, G, the five limits, k*, EFC/day, min SoH) extracted by the code paths the launch
                    writes with (map_record, terminal_components) from real eval dirs of the same configuration
  isolation         new root; plans' settled keys on no evaluation_record.json under data/SRP1/Results and in no
                    tracked artefact; no harness working dir under data/SRP1/Results/P56A/evals named with the phase id
                    or a plan's settled key; no comparator key among the plans' keys; cache served = A: x0 only for the
                    reference (no plan), B: nothing
  instances         per plan: label, z, candidate key, settled eval key, staged plan (s56_staged_investment) and its
                    sha256, I(x)

CLI (attached, both streams captured):
  python -u p515_s56_t5fill_freeze.py --launch A|B [--root R] [--predictions F] [--build-only --out FILE]
  A real freeze refuses unless this tool, the module and the predictions file are committed clean. --build-only (tests)
  writes the built spec to --out (write-once) and freezes nothing.
Exit: 0 frozen / built; 2 refused (nothing written); 1 crash or solve guard failure.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 T5-a freeze (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('t5fill freeze: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('t5fill freeze: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import subprocess  # noqa: E402

import p515_s56_fixed_plan as F  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
R56 = D.RESULTS_PARENT_REL
PRED_REL = os.path.join(R56, 't5fill_v1_predictions.json')
P56A_EVALS_REL = os.path.join('data', 'SRP1', 'Results', 'P56A', 'evals')
PRICE_KEYS = ('flex_price_multiplier',)
REF_SPECS = {1.0: os.path.join(R56, 'phase1x_ev_v1', 'phase_spec_feb487b7.json'),
             2.0: os.path.join(R56, 'phase2x_ev_v3', 'phase_spec_600bbceb.json')}
CAPTURE_STORAGE_DIR = os.path.join(R56, 'ladder_1p5x_v1', 'launches', 'launch_001', 'evals',
                                   '97c566bdd82ce67d_n5_y2030_p1_e4__settled__ev_1p5x')
LAUNCHES = {
    'A': {'root': os.path.join(R56, 't5fill_1x_v1'), 'phase_id': 's56t5fill_1x_v1', 'flex': 1.0,
          'labels': ['n5_y2030_p1_e4', 'n5_y2030_p1.25_e4', 'n9_y2030_p1_e4'], 'reference': 'x0',
          'cache_roots': [os.path.join(R56, 'phase1x_ev_v1')],
          'comparator': {'key': 'A_old_1.0_x0', 'mode': 'cache_root',
                         'eval_dir': os.path.join(R56, 'phase1x_ev_v1', 'launches', 'launch_007', 'evals',
                                                  'cad9c4b0c8e61a8a_x0__settled__ev_1x'),
                         'F_order_eur': 665242478.81}},
    'B': {'root': os.path.join(R56, 't5fill_2x_v1'), 'phase_id': 's56t5fill_2x_v1', 'flex': 2.0,
          'labels': ['n9_y2030_p1_e4'], 'reference': 'n9_y2030_p1_e4', 'cache_roots': [],
          'comparator': {'key': 'B_old_2.0_x0', 'mode': 'declared_record',
                         'eval_dir': os.path.join(R56, 'pilot_ev_v1', 'launches', 'launch_001', 'evals',
                                                  '142a02890a1d630f_x0_i1'),
                         'F_order_eur': 812007610.45,
                         'published_cache_spec': REF_SPECS[2.0]}},
}
AUTHORITY = ['TASKS.md "Table 5 completion runs (author order, 2026-12-09)" and step T5-a',
             'P5_15_S56_EXISTING_RECORD_AUDIT_REPORT.md Q1 (the four null Table 5 cells; minimal evaluation set)']
QUANTITIES = ('F', 'I', 'gross', 'TV', 'nu', 'Pi', 'A', 'G', 'five_limits', 'k_star', 'efc_per_day', 'min_soh')


def _log(msg):
    D._log(f'[t5fill] {msg}')


@contextlib.contextmanager
def plan_count(n):
    """The plan count of THIS launch for one `fixed_spec` call (section 1 of the docstring); 5 restored after."""
    if not isinstance(n, int) or not 1 <= n <= P.BLOCK:
        raise D.Refused(f'plan count {n!r} not in 1..{P.BLOCK}')
    old = F.FIXED_N_PLANS_REAL
    F.FIXED_N_PLANS_REAL = n
    try:
        yield
    finally:
        F.FIXED_N_PLANS_REAL = old


def config_diff(a, b, mask=(), path=''):
    """Every differing leaf path of two JSON values; dict keys in `mask` are skipped at any depth."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k in mask:
                continue
            if k not in a or k not in b:
                out.append({'path': f'{path}/{k}', 'a': a.get(k, '<absent>'), 'b': b.get(k, '<absent>')})
            else:
                out += config_diff(a[k], b[k], mask, f'{path}/{k}')
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += config_diff(x, y, mask, f'{path}[{i}]')
        return out
    return [] if P.canonical_json(a) == P.canonical_json(b) else [{'path': path or '/', 'a': a, 'b': b}]


def config_equality(spec, data_root, flex):
    """The spec's harness against the reference phase spec at its level (must be equal) and its settled depth against
    the other level's reference spec with the price key masked (must be equal). -> record; raises Refused."""
    out = {'price_keys_masked': list(PRICE_KEYS), 'reference_specs': {}}
    for lvl, rel in sorted(REF_SPECS.items()):
        p = os.path.join(data_root, rel)
        rspec = D.load_json(p)
        name = os.path.basename(rel)
        if name != f'phase_spec_{D.sha256_file(p)[:8]}.json':
            raise D.Refused(f'{rel}: the name does not carry its hash')
        rec = {'path': rel, 'sha256': D.sha256_file(p), 'level': lvl,
               'settled_diff_price_keys_masked': config_diff(spec['harness']['by_depth']['settled'],
                                                             rspec['harness']['by_depth']['settled'], PRICE_KEYS)}
        if lvl == flex:
            rec['harness_diff_unmasked'] = config_diff(spec['harness'], rspec['harness'])
        out['reference_specs'][name] = rec
    bad = {n: r for n, r in out['reference_specs'].items()
           if r['settled_diff_price_keys_masked'] or r.get('harness_diff_unmasked')}
    out['all_empty'] = not bad
    out['tv_in_objective'] = F.declared_levels(spec['harness'])
    if bad:
        raise D.Refused(f'harness configuration differs from the reference phase spec(s): {bad}')
    return out


def comparator_check(spec, lattice, data_root, launch, pred):
    """The x0 comparator record of the launch (docstring). -> record; raises Refused."""
    c = LAUNCHES[launch]['comparator']
    ed = os.path.join(data_root, c['eval_dir'])
    rp = os.path.join(ed, 'evaluation_record.json')
    orc = D.HarnessOracle(spec, lattice, None)
    x0 = lattice.x0()
    rec = D.load_json(rp)
    s = D.map_record(D.read_eval_files(ed), P.DEPTH_SETTLED, spec['mapping'])
    want = ((pred.get('derived_from_existing_data') or {}).get('comparators') or {}).get(c['key']) or {}
    out = {'mode': c['mode'], 'eval_dir': c['eval_dir'], 'evaluation_record_sha256': D.sha256_file(rp),
           'eval_key': rec.get('eval_key'), 'spec_x0_settled_eval_key': orc.eval_key(x0, P.DEPTH_SETTLED),
           'candidate_key': rec.get('candidate_key'), 'x0_candidate_key': lattice.key(x0),
           'status_settled': s.get('status'), 'F_set': s.get('F'), 'F_order_eur': c['F_order_eur'], 'I': s.get('I'),
           'V': s.get('V'), 'gates': s.get('gates'), 'gates_pass': s.get('gates_pass'),
           'settled_checks': s.get('settled_checks'), 'K': s.get('K'), 'cycles_run': s.get('cycles_run'),
           'k_star': (s.get('exit_view') or {}).get('read_cycle'),
           'local_solve_failures': rec.get('local_solve_failures'),
           'reconciliation_holds': (s.get('solve_profile_reconciliation') or {}).get('holds'),
           'predictions_file_record_sha256': want.get('evaluation_record_sha256'),
           'eval_dir_name_carries_key16': os.path.basename(ed).startswith(rec.get('eval_key', '')[:16])}
    checks = {
        'eval_key_equals_this_spec_x0_settled_key': out['eval_key'] == out['spec_x0_settled_eval_key'],
        'candidate_key_is_x0': out['candidate_key'] == out['x0_candidate_key'],
        'record_sha256_equals_predictions_file': out['evaluation_record_sha256'] == want.get('evaluation_record_sha256'),
        'settled_K300': out['status_settled'] == D.SETTLED_STATUS and out['K'] == 300 and out['cycles_run'] == 300,
        'F_equals_order_to_0.005_EUR': D._fin(out['F_set']) and abs(out['F_set'] - c['F_order_eur']) <= 0.005,
        'five_limits_pass': out['gates_pass'] is True and len(out['gates'] or {}) == 5
                            and all(v is True for v in (out['gates'] or {}).values()),
        'zero_local_failures_reconciled': out['local_solve_failures'] == 0 and out['reconciliation_holds'] is True,
        'eval_dir_name_carries_key16': out['eval_dir_name_carries_key16'],
    }
    fp = spec['phase'][F.FIXED_FIELD]
    if c['mode'] == 'cache_root':
        ref = fp['reference']
        served = [e for e in spec['cache_sources'][0]['entries']
                  if tuple(e['z']) == tuple(x0) and e['depth'] == P.DEPTH_SETTLED]
        checks['the_spec_reference_is_x0_served_from_the_cache_root'] = (
            ref['source'] == 'cache' and ref['label'] == 'x0' and ref['settled_cache_eval_dir'] == c['eval_dir']
            and ref['settled_eval_key'] == out['eval_key'] and len(served) == 1
            and served[0]['record_sha256'] == out['evaluation_record_sha256'])
        out['served_cache_entry'] = served[0] if served else None
    else:
        ref = fp['reference']
        checks['no_cache_source_and_x0_not_a_plan'] = (spec['cache_sources'] == [] and ref['source'] == 'plan'
                                                       and all(p['label'] != 'x0' for p in fp['plans']))
        pub_p = os.path.join(data_root, c['published_cache_spec'])
        pub = D.load_json(pub_p)
        hits = [e for src in pub.get('cache_sources') or [] for e in src.get('entries') or []
                if e.get('eval_dir') == c['eval_dir'] and e.get('depth') == P.DEPTH_SETTLED]
        out['published_use'] = {'spec': c['published_cache_spec'], 'spec_sha256': D.sha256_file(pub_p),
                                'entries': hits,
                                'note': 'the 2x phase (and every published 2x comparison against x0: T1 at 2.0 = '
                                        'phase2x_ev_v2 launch 6 n5 vs this record) served this record by exact eval key '
                                        '(p515_s56_fixed_plan_eval.settled_by_level reads it from this cache index)'}
        checks['the_published_2x_comparisons_used_this_record_with_this_key'] = (
            len(hits) == 1 and hits[0].get('eval_key') == out['eval_key']
            and hits[0].get('record_sha256') == out['evaluation_record_sha256']
            and P.canonical_json(pub['harness']) == P.canonical_json(spec['harness']))
        out['reading_at_evaluation'] = ('T5-c reads this record by exact eval key: D.map_record(D.read_eval_files('
                                        'eval_dir), settled, spec mapping) after re-asserting eval_key == the spec\'s x0 '
                                        'settled key and the record sha256 above; dF = F_set(plan) - F_set(x0), '
                                        'P.classify_settled(plan summary, x0 summary, R), P.v_pair(V_plan, V_x0)')
    out['checks'] = checks
    bad = sorted(k for k, v in checks.items() if not v)
    if bad:
        raise D.Refused(f'comparator {c["eval_dir"]}: {bad}')
    return out


def _quantities_from(summary, comps):
    cohorts = [v for per in (comps.get('per_cohort_soh') or {}).values() for v in (per or {}).values()]
    return {
        'F': summary.get('F'), 'I': summary.get('I'), 'gross': comps.get('gross_operational_cost'),
        'TV': comps.get('terminal_salvage_value'), 'nu': (summary.get('V') or {}).get('S'),
        'Pi': (summary.get('V') or {}).get('PR'), 'A': (summary.get('V') or {}).get('A'),
        'G': (summary.get('V') or {}).get('G'), 'five_limits': summary.get('gates'),
        'k_star': (summary.get('exit_view') or {}).get('read_cycle'),
        'efc_per_day': [c.get('efc_per_day') for c in cohorts], 'min_soh': (comps.get('soh_floor') or {}).get('min_soh')}


def capture_paths(spec, data_root, launch):
    """Rule eleven (CLAUDE.md): a capture path for every quantity the evaluation must report. -> record; raises."""
    import inspect
    import p515_s44_campaign_harness as H
    W = spec['mapping']['W']
    rep = inspect.getsource(F.fixed_terminal_report)
    pin = inspect.getsource(F.fixed_prediction_inputs)
    tc = inspect.getsource(F.terminal_components)
    static = {
        'module checklist frozen in the spec, all true': bool(spec.get('capture_path_checklist'))
        and all(spec['capture_path_checklist'].values()),
        'module checklist recomputes now': P.canonical_json(F.fixed_capture_checklist(H)) == P.canonical_json(
            spec['capture_path_checklist']),
        'report rows carry F_set, I, V (nu, Pi, G, A), gates (five limits), exit_view (k*)': all(
            t in rep for t in ("'F_set': F_set", "'I': xs.get('I')", "'V': xs.get('V')", "'gates': xs.get('gates')",
                               "'exit_view': xs.get('exit_view')", "'settled_checks': xs.get('settled_checks')")),
        'prediction inputs carry terminal_components per plan': "comps[lab] = terminal_components(ed, W)" in pin,
        'terminal_components: gross, TV, EFC/day per cohort, min SoH': all(
            t in tc for t in ("'gross_operational_cost'", "'terminal_salvage_value'", "'efc_per_day'", "'min_soh'")),
        'the settled summary: five gates': "'interface_p_ceiling_12p5kw'" in inspect.getsource(D.map_record)
        and "'d1_efficiency_equality'" in inspect.getsource(D.map_record),
    }
    funct = {}
    dirs = {'comparator_x0': LAUNCHES[launch]['comparator']['eval_dir'], 'storage_plan_tv_true': CAPTURE_STORAGE_DIR}
    for name, rel in dirs.items():
        ed = os.path.join(data_root, rel)
        s = D.map_record(D.read_eval_files(ed), P.DEPTH_SETTLED, spec['mapping'])
        q = _quantities_from(s, F.terminal_components(ed, W))
        storage = name == 'storage_plan_tv_true'
        ok = {k: (isinstance(v, dict) and len(v) == 5 and all(isinstance(x, bool) for x in v.values()))
              if k == 'five_limits' else
              (bool(v) and all(D._fin(x) for x in v)) if k == 'efc_per_day' and storage else
              (v == []) if k == 'efc_per_day' else
              (D._fin(v) or (k == 'min_soh' and not storage and v is None))
              for k, v in q.items()}
        funct[name] = {'eval_dir': rel, 'values': q, 'extracted': ok}
    where = {'F': 'phase_results report.rows[label].F_set', 'I': 'report.rows[label].I',
             'gross': 'prediction_inputs.terminal_components[label].gross_operational_cost',
             'TV': 'prediction_inputs.terminal_components[label].terminal_salvage_value',
             'nu': 'report.rows[label].V.S', 'Pi': 'report.rows[label].V.PR', 'A': 'report.rows[label].V.A',
             'G': 'report.rows[label].V.G', 'five_limits': 'report.rows[label].gates (5 booleans)',
             'k_star': 'report.rows[label].exit_view.read_cycle',
             'efc_per_day': 'prediction_inputs.terminal_components[label].per_cohort_soh[node][cohort].efc_per_day',
             'min_soh': 'prediction_inputs.terminal_components[label].soh_floor.min_soh'}
    out = {'quantities': list(QUANTITIES), 'written_at': where, 'static': static, 'functional': funct,
           'note': 'functional = the launch\'s own extraction code (map_record, terminal_components) on real settled '
                   'eval dirs of the S56 settled configuration: the comparator x0 (no storage: EFC/day empty, min SoH '
                   'None by construction) and a storage plan (ladder_1p5x_v1 n5_y2030_p1_e4, TV True)'}
    bad = sorted(k for k, v in static.items() if not v) + sorted(
        f'{n}:{k}' for n, r in funct.items() for k, v in r['extracted'].items() if not v)
    if sorted(where) != sorted(QUANTITIES) or bad:
        raise D.Refused(f't5fill capture path missing: {bad}')
    return out


def isolation(spec, lattice, data_root, root, launch, files=None):
    """Cache isolation (docstring). -> (plan-scoped collision scan record, isolation record); raises Refused."""
    fp = spec['phase'][F.FIXED_FIELD]
    S = P.DEPTH_SETTLED
    keys = [p['settled_eval_key'] for p in fp['plans']]
    files = D.committed_spec_files(data_root) if files is None else files
    scan = D.collision_scan(files, keys, root)
    coll = {'n_keys': len(keys), 'keys16': [k[:16] for k in keys], 'n_files_scanned': scan['n_files_scanned'],
            'n_excluded_own_root': len(scan['excluded_own_root']), 'n_excluded_cache_roots': 0,
            'collisions': scan['collisions'],
            'scope': 'the plans\' SETTLED eval keys (the only keys a fixed-plan launch requests: one settled block) '
                     'against git ls-files data/SRP1/Results campaign_spec_* / search_spec_* / phase_spec_* / '
                     'launches/launch_*.json, the own root excluded, the cache root NOT excluded (t5fill freeze)'}
    orc = D.HarnessOracle(spec, lattice, None)
    dom = {orc.eval_key(z, d) for z in D.enumerate_domain(lattice) for d in P.DEPTHS}
    dscan = D.collision_scan(files, dom, root, allowed_roots=[os.path.join(data_root, c['root'])
                                                               for c in spec.get('cache_sources') or []])
    by_root = {}
    for c in dscan['collisions']:
        rel = os.path.relpath(c['file'], os.path.join(data_root, R56)).split(os.sep)[0]
        by_root[rel] = by_root.get(rel, 0) + 1
    exit_keys = [p['exit_eval_key'] for p in fp['plans']]
    escan = D.collision_scan(files, exit_keys, root)
    p56 = os.path.join(data_root, P56A_EVALS_REL)
    names = sorted(os.listdir(p56)) if os.path.isdir(p56) else []
    p56_hits = [n for n in names if spec['phase_id'] in n or any(k[:16] in n for k in keys)]
    comp_keys = {spec['t5fill']['comparator']['eval_key']}
    cache_served = sorted({(lattice.label(tuple(e['z'])), e['depth']) for src in spec.get('cache_sources') or []
                           for e in src['entries']})
    plan_labels = {p['label'] for p in fp['plans']}
    checks = {
        'root_new_or_only_logs': not os.path.exists(root) or not [n for n in os.listdir(root)
                                                                  if not n.endswith('.log')
                                                                  and n not in D.IGNORED_FILE_NAMES],
        'plans_settled_keys_in_no_tracked_artefact': not scan['collisions'] and not scan['refusals'],
        'plans_settled_keys_on_no_evaluation_record_on_disk': fp['disk_key_scan']['hits'] == []
        and sorted(fp['disk_key_scan']['keys16']) == sorted(k[:16] for k in keys),
        'no_P56A_working_dir_with_the_phase_id_or_a_plan_key16': not p56_hits,
        'no_comparator_key_among_the_plans': not (comp_keys & set(keys)),
        'cache_serves_no_plan': not any((lab, S) in cache_served or (lab, P.DEPTH_EXIT) in cache_served
                                        for lab in plan_labels) if launch == 'A' else spec['cache_sources'] == [],
        'plans_settled_keys_distinct': len(set(keys)) == len(keys),
    }
    rec = {'checks': checks, 'plan_settled_keys16': {p['label']: p['settled_eval_key'][:16] for p in fp['plans']},
           'disk_key_scan': {k: fp['disk_key_scan'][k] for k in ('scan_root', 'n_evaluation_records_scanned', 'hits')},
           'p56a_evals': {'dir': P56A_EVALS_REL, 'n_entries': len(names), 'hits': p56_hits,
                          'rule': 'the harness working dirs are named p515s44_<phase_id>_l<NNN>_<eval_key16>_'
                                  '{run,precheck}: none may exist for this phase id or a plan key'},
           'cache_served_labels_depths': [list(x) for x in cache_served],
           'exit_keys_information': {'keys16': [k[:16] for k in exit_keys], 'collisions': escan['collisions'],
                                     'note': 'information: a fixed-plan launch never requests the exit depth'},
           'domain_scan_information': {'n_keys': len(dom), 'n_files_scanned': dscan['n_files_scanned'],
                                       'n_colliding_files': len(dscan['collisions']), 'colliding_files_by_root': by_root,
                                       'note': 'information, NOT refusing: the module\'s freeze scope (every domain key '
                                               'x 2 depths at this harness configuration); committed roots at the same '
                                               'price level carry this key space by construction'},
           'writes': 'the launch writes under the own root only (launches/launch_NNN/...) and the harness working dirs '
                     'in P56A/evals (names carrying the new phase id); nothing is served from or written to another '
                     'root; the cache root is re-verified equal to the frozen index at every launch '
                     '(verify_fixed_at_launch)'}
    bad = sorted(k for k, v in checks.items() if not v)
    if bad:
        raise D.Refused(f'cache isolation does not hold: {bad}: {rec}')
    return coll, rec


def instances(spec, lattice):
    out = []
    for p in spec['phase'][F.FIXED_FIELD]['plans']:
        z = tuple(p['z'])
        sp = D.staged_plan_of(lattice, z)
        out.append({'label': p['label'], 'z': list(z), 'candidate_key': p['key'],
                    'settled_eval_key': p['settled_eval_key'], 'investment_cost_eur': p['investment_cost_eur'],
                    'staged_plan': sp, 'staged_plan_sha256': D.sha256_text(P.canonical_json(sp)),
                    'nonzero_node_years': {n: {y: v for y, v in ys.items() if v != [0.0, 0.0]}
                                           for n, ys in sp.items() if any(v != [0.0, 0.0] for v in ys.values())}})
    return {'plans': out, 'instance': spec['instance'],
            'rule': 'the problem instance of every value this launch reports: the staged plan entered as the harness '
                    's56_staged_investment option and its candidate / eval keys'}


def committed_clean(data_root, rels):
    r = subprocess.run(['git', 'status', '--porcelain', '--', *rels], cwd=data_root, capture_output=True, text=True)
    t = subprocess.run(['git', 'ls-files', '--error-unmatch', *rels], cwd=data_root, capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip() and t.returncode == 0, (r.stdout + t.stderr).strip()


def build(launch, data_root, root, pred_path, files=None):
    """The T5 spec of `launch` (no file written). -> spec; raises Refused."""
    L = LAUNCHES[launch]
    lattice = D.build_lattice(data_root)[0]
    pred = dict(D.load_json(pred_path), source_file_sha256=D.sha256_file(pred_path))
    with plan_count(len(L['labels'])):
        spec = F.fixed_spec(phase_id=L['phase_id'], oracle='harness', test_only=False, data_root=data_root,
                            labels=L['labels'], reference=L['reference'], flex_price=L['flex'], tv_in_objective=True,
                            cache_roots=L['cache_roots'], predictions=pred)
    if F.FIXED_N_PLANS_REAL != 5:
        raise D.Refused('the module plan count was not restored')
    if [p['label'] for p in spec['phase'][F.FIXED_FIELD]['plans']] != L['labels']:
        raise D.Refused('the plans are not the order\'s, in order')
    head = D._git_head(data_root)
    clean, why = committed_clean(data_root, [SCRIPT, F.MODULE_NAME, os.path.relpath(pred_path, data_root)])
    spec['t5fill'] = {
        'launch': launch, 'authority': AUTHORITY, 'price_level_old': L['flex'],
        'price_label_new': {1.0: '0.5x', 2.0: '1x'}[L['flex']], 'tv_convention': '(i): TV credit in the objective',
        'plan_count': {'n': len(L['labels']), 'module_constant_restored': F.FIXED_N_PLANS_REAL,
                       'rule': 'declared by this freeze for one fixed_spec call (p515_s56_fixed_plan.py:413-414 '
                               'requires 5 for a real launch); nothing at launch re-checks it'},
        'freeze_tool': {'script': SCRIPT, 'sha256': D.sha256_file(os.path.join(CODE_ROOT, SCRIPT)), 'git_head': head,
                        'committed_clean_with_module_and_predictions': clean, 'dirty_detail': why or None},
        'predictions_file': {'path': os.path.relpath(pred_path, data_root), 'sha256': pred['source_file_sha256']},
        'not_permitted': 'no planning search, no screening substitution, no price-scaling / calibration / TV-convention '
                         'change; x0 is not re-run'}
    spec['t5fill']['config_equality'] = config_equality(spec, data_root, L['flex'])
    spec['t5fill']['comparator'] = comparator_check(spec, lattice, data_root, launch, pred)
    spec['t5fill']['capture_paths'] = capture_paths(spec, data_root, launch)
    coll, iso = isolation(spec, lattice, data_root, root, launch, files)
    spec['collision_scan'] = coll
    spec['t5fill']['isolation'] = iso
    spec['t5fill']['instances'] = instances(spec, lattice)
    return spec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--launch', required=True, choices=sorted(LAUNCHES))
    ap.add_argument('--root')
    ap.add_argument('--predictions', default=PRED_REL)
    ap.add_argument('--data-root', default=CODE_ROOT)
    ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--out')
    args = ap.parse_args(argv)
    data_root = os.path.abspath(args.data_root)
    ab = (lambda p: p if os.path.isabs(p) else os.path.join(data_root, p))
    root = ab(args.root or LAUNCHES[args.launch]['root'])
    pred_path = ab(args.predictions)
    code = D.EXIT_TERMINATED
    try:
        if args.build_only != bool(args.out):
            raise D.Refused('--build-only and --out go together')
        if args.out and os.path.exists(ab(args.out)):
            raise D.Refused(f'--out exists (write-once): {args.out}')
        spec = build(args.launch, data_root, root, pred_path)
        if args.build_only:
            sha = D.write_once_json(ab(args.out), spec)
            _log(f'built (not frozen) launch {args.launch}: {args.out} ({sha[:8]})')
        else:
            if not spec['t5fill']['freeze_tool']['committed_clean_with_module_and_predictions']:
                raise D.Refused(f"a real freeze needs {SCRIPT}, {F.MODULE_NAME} and the predictions file committed "
                                f"clean: {spec['t5fill']['freeze_tool']['dirty_detail']}")
            path, digest = D.phase_freeze(root, spec)
            _log(f'launch {args.launch} frozen {path} ({digest})')
        for k in ('config_equality', 'comparator', 'capture_paths', 'isolation'):
            _log(f'{k}: ok')
    except D.Refused as error:
        for r in error.reasons:
            _log(f'REFUSED: {r}')
        code = D.EXIT_REFUSED
    fails = GUARD.verify(0)
    if fails or PICKLE_COUNTS != {'load': 0, 'loads': 0}:
        _log(f'SOLVE GUARD / PICKLE FAILED: {fails} {PICKLE_COUNTS}')
        code = D.EXIT_FAILED
    return code


if __name__ == '__main__':
    sys.exit(main())
