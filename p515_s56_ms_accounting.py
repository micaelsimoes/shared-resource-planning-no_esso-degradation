"""P5.15 S56 manuscript pass, task Q-C -- RUN RECORDS AND ACCOUNTING (zero solves, read-only).

Authority: TASKS.md "Manuscript-pass questions (author + Expert, 2026-12-03)", line "Q-C records/accounting" (items 3, 6,
7(d), 7(e), 9, 10). Reads committed / on-disk records only; writes only --out (a NEW directory; refuses when it exists)
and, in --manifest mode, one sha256 manifest beside it. No production module is imported; no run is launched.

WHAT IS READ (every value below comes from a record, never from report prose)
  * Launch records:
      - phase-path roots (schema p515_s56_phase_launch_record_v1): <root>/launches/launch_NNN.json
        -> started_utc, finished_utc, wall_s, accounted_wall_s, action.stage/purpose/depth,
           real_launch_preflight.memory.{concurrency, hw_memsize_gib}, records[].{eval_dir, depth}
      - pilot-path roots (schema p515_s56_pilot_launch_v1): <root>/launches/launch_NNN.json
        -> lock.started_utc, wall_s, records[].eval_dir, real_launch_preflight.memory.concurrency
      - single-campaign launchers (SP, SP smoke, calibration v5, step 4 main): <...>_launcher.json
        -> utc_start, utc_end, wall_s, batch_info.max_concurrent_observed (when recorded)
  * Evaluation records: <eval_dir>/evaluation_record.json -> status, cycles_run, certification_cycle,
    wall_time_s.child_process_s, flex_price_multiplier, s56_terminal_value_in_objective, s56_settled_stop_disabled,
    candidate_label, peak_rss; <eval_dir>/launch.json -> started_utc (child start); <eval_dir>/wait4_rusage.json ->
    wall_s_parent_view.
  * Phase results: <root>/phase_results.json -> hours, report (evaluations_requested, evaluations_by_stage_depth,
    marginal-value table served_as, candidate poll / search report evaluation counts).
  * Phase specs (frozen): screen list, ladder candidate points, policy (N_max note), ceiling.
  * Benchmark (item 6): P515S53/w116_benchmark_nrf/report_v3/report_v3.json; the coordinated cell's evaluation record;
    the S56 instance build gate a_prefix; uncoordinated_benchmark.curtailment_report (source lines quoted, not imported).
  * Centralised comparisons (item 9): step3_central_v1, step4_diag_v1, step3_v3 results; calibration v5 evaluation
    series; the pre-S56 2025 check P515S55/central_check/run_v1/central_check_results.json.
  * Tables v4 (item 10): manuscript_tables_v4/tables.json (inputs, cells, formulas).

FORMULAS (preserved here and in the output's `formulas`)
  child_wall_h(e)        = evaluation_record.wall_time_s.child_process_s / 3600
  child_interval(e)      = [launch.json started_utc, started_utc + child_process_s]
  concurrency(e)         = over child_interval(e): max and time-weighted mean of the number of S56 child intervals in
                           THIS accounting (every family below) that contain the instant (e itself included)
  launch_wall_h(family)  = sum over the family's launches of the launch record's wall_s / 3600
  child_h(family)        = sum over the family's evaluations of child_wall_h
  depth(e)               = launch record's records[].depth where present; else 'settled_K' when the record's
                           s56_settled_stop_disabled is true or s56_certification_stop_summary set the certification
                           length to >= 1e9 (both run to the cap), else 'production_stop'
  e_b(k)                 = Q_b(k) - w_b C_central(b) (calibration evaluation series, as written there); per day
                           e_b / w_b
Guards: SolveProfileGuard(permitted=()) installed before any other import, verify(0); pickle load/loads blocked.

Launch (attached, both streams captured):
  python -u p515_s56_ms_accounting.py --out data/SRP1/Results/P515S56/ms_accounting_v1 \\
      > data/SRP1/Results/P515S56/ms_accounting_v1_stdout.log 2> data/SRP1/Results/P515S56/ms_accounting_v1_stderr.log
  python -u p515_s56_ms_accounting.py --manifest data/SRP1/Results/P515S56/ms_accounting_v1 \\
      > data/SRP1/Results/P515S56/ms_accounting_v1_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/ms_accounting_v1_manifest_stderr.log
Exit: 0 every check holds; 3 a check failed (outputs written); 2 refused (nothing written).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 manuscript-pass accounting (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('ms accounting: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('ms accounting: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import datetime  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402

import gate_result_io  # noqa: E402

REPO = CODE_ROOT
S56 = 'data/SRP1/Results/P515S56'
SCRIPT_REL = os.path.basename(__file__)

# ---------------------------------------------------------------------------------------------------------------------
# families (root, path kind, label used in the report)
# ---------------------------------------------------------------------------------------------------------------------
FAMILIES = [
    {'id': 'ev2x_pilot', 'label': 'EV 2x pilot', 'kind': 'pilot_path', 'root': f'{S56}/pilot_ev_v1'},
    {'id': 'ev2x_phase_v1', 'label': 'EV 2x phase v1 (spec only)', 'kind': 'phase_path', 'root': f'{S56}/phase2x_ev_v1'},
    {'id': 'ev2x_phase_v2', 'label': 'EV 2x phase v2', 'kind': 'phase_path', 'root': f'{S56}/phase2x_ev_v2'},
    {'id': 'ev2x_phase_v3', 'label': 'EV 2x phase v3 (continuation)', 'kind': 'phase_path',
     'root': f'{S56}/phase2x_ev_v3'},
    {'id': 'ev1x_phase', 'label': 'EV 1x phase', 'kind': 'phase_path', 'root': f'{S56}/phase1x_ev_v1'},
    {'id': 'ev1x_confirm', 'label': 'EV 1x settled confirmations', 'kind': 'phase_path',
     'root': f'{S56}/phase1x_ev_confirm_v1'},
    {'id': 'ladder_1p5x', 'label': 'price ladder 1.5x', 'kind': 'phase_path', 'root': f'{S56}/ladder_1p5x_v1'},
    {'id': 'ladder_3x', 'label': 'price ladder 3x', 'kind': 'phase_path', 'root': f'{S56}/ladder_3x_v1'},
    {'id': 'notv_2x', 'label': '2x no-TV', 'kind': 'phase_path', 'root': f'{S56}/phase2x_notv_v1'},
    {'id': 'degr_ladder_2x', 'label': 'degradation ladder 2x', 'kind': 'pilot_path',
     'root': f'{S56}/degr_ladder_2x_v1'},
    {'id': 'sp_smoke', 'label': 'SP smoke (x0, cap 3)', 'kind': 'launcher', 'root': f'{S56}/sp2x_smoke_v1',
     'launchers': [f'{S56}/sp2x_smoke_v1/s56sp2xsmoke_v2_x0_launcher.json'],
     'eval_glob': f'{S56}/sp2x_smoke_v1/campaign_*/evals/*/evaluation_record.json'},
    {'id': 'sp_2x', 'label': 'SP 2x (three runs)', 'kind': 'launcher', 'root': f'{S56}/sp2x_v1',
     'launchers': [f'{S56}/sp2x_v1/s56sp2x_v2_x0_launcher.json',
                   f'{S56}/sp2x_v1/s56sp2x_v2_n5_y2030_p1_e4_launcher.json',
                   f'{S56}/sp2x_v1/s56sp2x_v2_n7_y2025_p0_25_e1_launcher.json'],
     'eval_glob': f'{S56}/sp2x_v1/campaign_*/evals/*/evaluation_record.json'},
    {'id': 'step4_main', 'label': 'step 4 main (central-comparison ADMM arms, production stop)', 'kind': 'launcher',
     'root': f'{S56}/step4_main_v2',
     'launchers': [f'{S56}/step4_main_v2/v2_main_A_launcher.json', f'{S56}/step4_main_v2/v2_main_B_launcher.json'],
     'eval_glob': f'{S56}/step4_main_v2/campaign_*/evals/*/evaluation_record.json'},
    {'id': 'calib_v5', 'label': 'calibration (a) v5 (V-1 to caps 140 / 320)', 'kind': 'launcher',
     'root': f'{S56}/step4_calib_v2',
     'launchers': [f'{S56}/step4_calib_v2/v5_calib_A_launcher.json', f'{S56}/step4_calib_v2/v5_calib_B_launcher.json'],
     'eval_glob': f'{S56}/step4_calib_v2/campaign_*/evals/*/evaluation_record.json'},
]

CENTRAL_RESULTS = {
    'step3_central_v1': f'{S56}/step3_central_v1/run_v1/central_ms_x0_results.json',
    'step4_diag_v1': f'{S56}/step4_diag_v1/run_v1/step4_diag_results.json',
    'step3_v3': f'{S56}/step3_v3/run_v1/step3_v3_results.json',
}
CALIB_EVAL = f'{S56}/step4_calib_v2/calib_evaluation_20261130T082247.json'
OLD_CENTRAL = 'data/SRP1/Results/P515S55/central_check/run_v1/central_check_results.json'
OLD_CENTRAL_SPEC = 'data/SRP1/Results/P515S55/central_check/frozen_central_check_spec_v1_0e00f6a8.json'
BENCH_REPORT = 'data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json'
BENCH_SPEC = 'data/SRP1/Results/P515S53/w116_benchmark_nrf/frozen_s53_benchmark_spec_v5_bca69f97.json'
BUILD_INSTANCES = f'{S56}/instances_v1/build_instances.json'
AUDIT_A = f'{S56}/input_audit_A/input_audit_A.json'
BENCH_MODULE = 'uncoordinated_benchmark.py'
TABLES_V4 = f'{S56}/manuscript_tables_v4/tables.json'
PHASE_SPECS = {
    '2x_v3': f'{S56}/phase2x_ev_v3/phase_spec_600bbceb.json',
    '2x_v2': f'{S56}/phase2x_ev_v2/phase_spec_18a224d1.json',
    '2x_v1': f'{S56}/phase2x_ev_v1/phase_spec_de4e947e.json',
    '1x': f'{S56}/phase1x_ev_v1/phase_spec_feb487b7.json',
}
SEARCH_POLICY = 'p515_s56_search_policy.py'
SEARCH_DRIVER = 'p515_s56_search_driver.py'

READS = {}
CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    return bool(ok)


def sha256_file(path):
    h = hashlib.sha256()
    with open(os.path.join(REPO, path), 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    full = os.path.join(REPO, path)
    with open(full, 'rb') as fh:
        raw = fh.read()
    READS[path] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    return json.loads(raw)


def parse_utc(text):
    return datetime.datetime.fromisoformat(text).timestamp()


def iso(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat()


def git_tracked_set():
    out = subprocess.run(['git', 'ls-files', '-z', 'data/SRP1/Results/P515S56', 'data/SRP1/Results/P515S53',
                          'data/SRP1/Results/P515S55', 'data/SRP1/SharedESS'], cwd=REPO, capture_output=True,
                         check=True)
    return set(p for p in out.stdout.decode().split('\0') if p)


def git_head():
    out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, check=True, text=True)
    return out.stdout.strip()


def git_blob_equals_head(path):
    """True when the working-tree bytes equal HEAD's blob (git diff --quiet HEAD -- path)."""
    res = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', path], cwd=REPO)
    return res.returncode == 0


def stats(values):
    if not values:
        return None
    return {'n': len(values), 'min': min(values), 'median': statistics.median(values), 'max': max(values),
            'mean': statistics.fmean(values), 'sum': sum(values)}


# ---------------------------------------------------------------------------------------------------------------------
# evaluations and launches
# ---------------------------------------------------------------------------------------------------------------------
def read_eval(eval_dir_rel, depth_from_launch=None):
    rec_path = f'{eval_dir_rel}/evaluation_record.json'
    rec = read_json(rec_path)
    launch_path = f'{eval_dir_rel}/launch.json'
    lj = read_json(launch_path) if os.path.exists(os.path.join(REPO, launch_path)) else None
    w4_path = f'{eval_dir_rel}/wait4_rusage.json'
    w4 = read_json(w4_path) if os.path.exists(os.path.join(REPO, w4_path)) else None
    wall = rec.get('wall_time_s') or {}
    child_s = wall.get('child_process_s')
    stop_disabled = rec.get('s56_settled_stop_disabled')
    css = rec.get('s56_certification_stop_summary') or {}
    cert_stop_disabled = bool(css.get('ok') is True and (css.get('length_set') or 0) >= 10 ** 9)
    if depth_from_launch is not None:
        depth = depth_from_launch
    elif stop_disabled is True or cert_stop_disabled:
        depth = 'settled_K'
    else:
        depth = 'production_stop'
    start = parse_utc(lj['started_utc']) if lj and lj.get('started_utc') else None
    peak = rec.get('peak_rss') or {}
    return {
        'eval_dir': eval_dir_rel,
        'evaluation_record': rec_path,
        'evaluation_record_sha256': READS[rec_path]['sha256'],
        'label': rec.get('candidate_label'),
        'status': rec.get('status'),
        'cycles_run': rec.get('cycles_run'),
        'certification_cycle': rec.get('certification_cycle'),
        'depth': depth,
        's56_settled_stop_disabled': stop_disabled,
        'certification_stop_disabled_length_1e9': cert_stop_disabled,
        'flex_price_multiplier': rec.get('flex_price_multiplier'),
        's56_terminal_value_in_objective': rec.get('s56_terminal_value_in_objective'),
        's56_cohort_formulation': rec.get('s56_cohort_formulation'),
        'child_process_s': child_s,
        'child_wall_h': child_s / 3600.0 if child_s is not None else None,
        'wall_s_parent_view': (w4 or {}).get('wall_s_parent_view'),
        'child_started_utc': lj.get('started_utc') if lj else None,
        'child_start_ts': start,
        'child_end_ts': start + child_s if (start is not None and child_s is not None) else None,
        'child_python_ru_maxrss_bytes': peak.get('child_python_process_ru_maxrss'),
        'nlp_solver_path_in_child': rec.get('nlp_solver_path_in_child'),
        'thread_caps_seen_by_child': rec.get('thread_caps_seen_by_child'),
        'working_dir_ids': rec.get('working_dir_ids'),
    }


def launches_of(root):
    return sorted(glob.glob(os.path.join(REPO, root, 'launches', 'launch_[0-9][0-9][0-9].json')))


def family_phase_or_pilot(fam):
    out = {'launches': [], 'evals': []}
    for full in launches_of(fam['root']):
        rel = os.path.relpath(full, REPO)
        lr = read_json(rel)
        mem = ((lr.get('real_launch_preflight') or {}).get('memory') or {})
        if fam['kind'] == 'phase_path':
            started = lr.get('started_utc')
            finished = lr.get('finished_utc')
            action = lr.get('action') or {}
            stage, purpose, depth = action.get('stage'), action.get('purpose'), action.get('depth')
        else:
            started = (lr.get('lock') or {}).get('started_utc')
            finished = iso(parse_utc(started) + lr['wall_s']) if started and lr.get('wall_s') is not None else None
            stage, purpose, depth = 'pilot_block', None, None
        recs = lr.get('records') or []
        entry = {
            'launch_record': rel, 'launch_record_sha256': READS[rel]['sha256'], 'launch_index': lr.get('launch_index'),
            'schema': lr.get('schema'), 'started_utc': started, 'finished_utc': finished, 'wall_s': lr.get('wall_s'),
            'accounted_wall_s': lr.get('accounted_wall_s'), 'stage': stage, 'purpose': purpose, 'depth': depth,
            'declared_concurrency': mem.get('concurrency'), 'hw_memsize_gib': mem.get('hw_memsize_gib'),
            'n_records': len(recs), 'block': lr.get('block'),
        }
        out['launches'].append(entry)
        for r in recs:
            ev = read_eval(f"{fam['root']}/{r['eval_dir']}", depth_from_launch=r.get('depth'))
            ev['launch_index'] = lr.get('launch_index')
            ev['launch_stage'] = stage
            ev['launch_purpose'] = purpose
            ev['launch_declared_concurrency'] = mem.get('concurrency')
            ev['n_in_launch'] = len(recs)
            out['evals'].append(ev)
    pr_path = f"{fam['root']}/phase_results.json"
    if os.path.exists(os.path.join(REPO, pr_path)):
        pr = read_json(pr_path)
        out['phase_results'] = pr_path
        out['phase_results_hours'] = pr.get('hours')
        rep = pr.get('report') or {}
        out['report_counts'] = phase_report_counts(rep)
        out['termination'] = rep.get('termination')
    specs = sorted(glob.glob(os.path.join(REPO, fam['root'], '*_spec_*.json')))
    out['specs'] = [os.path.relpath(s, REPO) for s in specs]
    return out


def phase_report_counts(rep):
    res = {'evaluations_requested': rep.get('evaluations_requested'),
           'evaluations_by_stage_depth': rep.get('evaluations_by_stage_depth')}
    mvt = rep.get('marginal_value_table')
    if isinstance(mvt, dict) and isinstance(mvt.get('rows'), list):
        served = {}
        for row in mvt['rows']:
            key = str(row.get('served_as'))
            served[key] = served.get(key, 0) + 1
        res['marginal_value_table_rows'] = len(mvt['rows'])
        res['marginal_value_table_served_as'] = served
        res['marginal_value_table_x0_served_as'] = (mvt.get('x0') or {}).get('served_as')
    cands = []
    for c in rep.get('candidates') or []:
        pr = c.get('poll_report') or {}
        ev = pr.get('evaluations') or {}
        cands.append({'label': c.get('label'), 'confirmed': c.get('confirmed'),
                      'poll_budget_used': ev.get('budget_used'), 'poll_by_role': ev.get('by_role'),
                      'poll_cache_hits_classified': ev.get('cache_hits_classified'), 'n_max': ev.get('n_max'),
                      'final_poll': pr.get('final_poll'), 'n_moves': pr.get('n_moves'),
                      'termination': pr.get('termination')})
    if cands:
        res['candidates'] = cands
    sr = rep.get('search_report')
    if isinstance(sr, dict):
        ev = sr.get('evaluations') or {}
        res['search'] = {'budget_used': ev.get('budget_used'), 'by_role': ev.get('by_role'),
                         'cache_hits_classified': ev.get('cache_hits_classified'), 'n_max': ev.get('n_max'),
                         'final_poll': sr.get('final_poll'), 'n_moves': sr.get('n_moves'),
                         'distinct_plans_evaluated': sr.get('distinct_plans_evaluated'),
                         'termination': sr.get('termination')}
    pool = rep.get('pool')
    if isinstance(pool, dict):
        res['pool'] = {'chosen_label': pool.get('chosen_label'),
                       'members_served_as': {m.get('label'): m.get('served_as') for m in pool.get('members') or []}}
    ref = rep.get('reference')
    if isinstance(ref, dict):
        res['reference'] = {'label': ref.get('label'), 'served_as_settled': ref.get('served_as_settled'),
                            'served_as_exit': ref.get('served_as_exit'), 'source': ref.get('source')}
    if isinstance(rep.get('rows'), list):
        res['fixed_rows'] = len(rep['rows'])
    return res


def family_launcher(fam):
    out = {'launches': [], 'evals': []}
    for rel in fam['launchers']:
        lr = read_json(rel)
        bi = lr.get('batch_info') or {}
        out['launches'].append({'launch_record': rel, 'launch_record_sha256': READS[rel]['sha256'],
                                'started_utc': lr.get('utc_start'), 'finished_utc': lr.get('utc_end'),
                                'wall_s': lr.get('wall_s'),
                                'max_concurrent_observed': bi.get('max_concurrent_observed'),
                                'wall_ceiling_h': lr.get('wall_ceiling_h'), 'error': lr.get('error')})
    for full in sorted(glob.glob(os.path.join(REPO, fam['eval_glob']))):
        rel_dir = os.path.relpath(os.path.dirname(full), REPO)
        out['evals'].append(read_eval(rel_dir))
    return out


def add_concurrency(all_evals):
    intervals = [(e['child_start_ts'], e['child_end_ts'], e['eval_dir']) for e in all_evals
                 if e['child_start_ts'] is not None and e['child_end_ts'] is not None]
    for e in all_evals:
        if e['child_start_ts'] is None or e['child_end_ts'] is None:
            e['concurrency'] = None
            continue
        a, b = e['child_start_ts'], e['child_end_ts']
        pts = {a, b}
        for s, t, _d in intervals:
            if s < b and t > a:
                pts.add(max(s, a))
                pts.add(min(t, b))
        pts = sorted(pts)
        tw, mx = 0.0, 0
        overlapping_dirs = set()
        for i in range(len(pts) - 1):
            mid = 0.5 * (pts[i] + pts[i + 1])
            n = 0
            for s, t, d in intervals:
                if s <= mid < t:
                    n += 1
                    overlapping_dirs.add(d)
            mx = max(mx, n)
            tw += n * (pts[i + 1] - pts[i])
        e['concurrency'] = {'max': mx, 'time_weighted_mean': tw / (b - a) if b > a else None,
                            'n_distinct_overlapping_children_incl_self': len(overlapping_dirs)}


def uniq(values):
    """Distinct values in first-seen order, types kept (JSON booleans stay booleans)."""
    seen, out = set(), []
    for v in values:
        k = json.dumps(v, sort_keys=True)
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def summarize_family(fam, data):
    ev = data['evals']
    by_depth = {}
    for e in ev:
        by_depth.setdefault(e['depth'], []).append(e)
    depth_summary = {}
    for d, lst in sorted(by_depth.items(), key=lambda kv: str(kv[0])):
        walls = [x['child_wall_h'] for x in lst if x['child_wall_h'] is not None]
        conc_max = [x['concurrency']['max'] for x in lst if x.get('concurrency')]
        conc_mean = [x['concurrency']['time_weighted_mean'] for x in lst if x.get('concurrency')]
        depth_summary[str(d)] = {'n': len(lst), 'child_wall_h': stats(walls),
                                 'cycles_run': sorted(set(x['cycles_run'] for x in lst)),
                                 'status': uniq(x['status'] for x in lst),
                                 'concurrency_max_range': [min(conc_max), max(conc_max)] if conc_max else None,
                                 'concurrency_time_weighted_mean_range': [min(conc_mean), max(conc_mean)]
                                 if conc_mean else None}
    lw = [x['wall_s'] for x in data['launches'] if x.get('wall_s') is not None]
    starts = [parse_utc(x['started_utc']) for x in data['launches'] if x.get('started_utc')]
    ends = [parse_utc(x['finished_utc']) for x in data['launches'] if x.get('finished_utc')]
    return {
        'n_launches': len(data['launches']), 'n_evaluations_run': len(ev),
        'launch_wall_h_sum': sum(lw) / 3600.0 if lw else 0.0,
        'child_h_sum': sum(x['child_wall_h'] for x in ev if x['child_wall_h'] is not None),
        'first_start_utc': iso(min(starts)) if starts else None, 'last_end_utc': iso(max(ends)) if ends else None,
        'elapsed_calendar_h': (max(ends) - min(starts)) / 3600.0 if starts and ends else None,
        'by_depth': depth_summary,
        'flex_price_multiplier': uniq(x['flex_price_multiplier'] for x in ev),
        'tv_in_objective': uniq(x['s56_terminal_value_in_objective'] for x in ev),
        'declared_concurrency': uniq(x.get('declared_concurrency') for x in data['launches']),
    }


# ---------------------------------------------------------------------------------------------------------------------
# item 7(d), 7(e)
# ---------------------------------------------------------------------------------------------------------------------
def unit_row(p):
    return {'label': p['label'], 'node': p['node'], 'year': p['year'], 'p_mva': p['p_mva'], 'e_mwh': p['e_mwh'],
            'duration_h': p['e_mwh'] / p['p_mva'] if p.get('p_mva') else None,
            'investment_cost_eur': p.get('investment_cost_eur'), 'zp': p.get('zp'), 'ze': p.get('ze')}


def item7(fam_data):
    res = {}
    specs = {k: read_json(v) for k, v in PHASE_SPECS.items()}
    for key, spec_key, results_root in (('2x', '2x_v3', 'ev2x_phase_v2'), ('1x', '1x', 'ev1x_phase')):
        spec = specs[spec_key]
        ph = spec['phase']
        screen = [unit_row(p) for p in ph['screen']]
        pts = {p['label']: p for p in ph['ladder']['all_possible_points']}
        pr = read_json(fam_data[results_root]['phase_results'])
        lad = pr['report']['ladder']
        ladder = []
        for p in lad['plans']:
            src = pts.get(p['label'])
            row = unit_row(src) if src else {'label': p['label'], 'node': p['node'], 'year': p['year'],
                                             'p_mva': 0.25 * p['zp'], 'e_mwh': 0.5 * p['ze']}
            ladder.append(row)
        res[key] = {'phase_spec': PHASE_SPECS[spec_key], 'phase_spec_sha256': READS[PHASE_SPECS[spec_key]]['sha256'],
                    'screen': screen, 'ladder_source': fam_data[results_root]['phase_results'],
                    'ladder_rule': lad.get('rule'), 'ladder_best_duration': lad.get('best_duration'),
                    'ladder_node_years': lad.get('node_years'), 'ladder': ladder,
                    'ladder_zp_declared': ph['ladder'].get('zp'),
                    'ladder_inadmissible_points': ph['ladder'].get('inadmissible_possible_points'),
                    'policy': spec.get('policy'), 'ceiling_h': ph['ceiling'].get('ceiling_h'),
                    'domain_size': spec.get('domain_size')}
        check(f'7d {key}: screen has 18 entries', len(screen) == 18, len(screen))
        check(f'7d {key}: ladder has 4 entries', len(ladder) == 4, len(ladder))
        check(f'7d {key}: every ladder label found among the spec ladder points', all(p['label'] in pts for p in
                                                                                     lad['plans']))
    # 2x screens equal across v1/v2/v3 specs
    labels = {k: [p['label'] for p in specs[k]['phase']['screen']] for k in ('2x_v1', '2x_v2', '2x_v3')}
    check('7d 2x: screen labels identical in specs v1/v2/v3', labels['2x_v1'] == labels['2x_v2'] == labels['2x_v3'])
    check('7d: 1x screen labels == 2x screen labels', labels['2x_v3'] == [p['label'] for p in specs['1x']['phase'][
        'screen']])
    # v3 ladder equals v2 ladder
    pr3 = read_json(fam_data['ev2x_phase_v3']['phase_results'])
    check('7d 2x: v3 ladder plans == v2 ladder plans', [p['label'] for p in pr3['report']['ladder']['plans']] ==
          [p['label'] for p in res['2x']['ladder']])
    return res


def grep_lines(path, needles):
    hits = []
    with open(os.path.join(REPO, path), encoding='utf-8') as fh:
        for i, line in enumerate(fh, 1):
            for n in needles:
                if n in line:
                    hits.append({'line': i, 'needle': n, 'text': line.rstrip()[:240]})
    READS[path] = {'sha256': sha256_file(path), 'bytes': os.path.getsize(os.path.join(REPO, path))}
    return hits


# ---------------------------------------------------------------------------------------------------------------------
# item 6
# ---------------------------------------------------------------------------------------------------------------------
def item6():
    rep = read_json(BENCH_REPORT)
    cell = rep['coordinated_cell']
    rec = read_json(cell['evaluation_record'])
    bld = read_json(BUILD_INSTANCES)
    aud = read_json(AUDIT_A)
    spec = read_json(BENCH_SPEC)
    spec_text = json.dumps(spec)
    a_prefix = bld['gates']['a_prefix']['checksum_point']
    audit_checks = [c for c in aud['checks'] if 'scenario index 0' in c.get('check', '')]
    pt = rep['per_arm_nrf']['price_taker']
    ps = rep['per_arm_nrf']['passive']
    curt = rep['curtailment_table']
    arms_a = {k: {kk: v.get(kk) for kk in ('eur_at_1_block_weighted', 'mwh_day_weighted', 'mwh_rep_day_sum',
                                            'row_phase')}
              for k, v in curt['arms_and_variants_phase_A'].items()}
    code_hits = grep_lines(BENCH_MODULE, ['def require_single_scenario', 'def curtailment_report',
                                          'probability = network.prob_market_scenarios[s_m]',
                                          "day_weight = float(network_data.years[year])",
                                          'block_weight = srp._get_admm_block_weight'])
    res = {
        'record': BENCH_REPORT, 'record_sha256': READS[BENCH_REPORT]['sha256'],
        'coordinated_q_eur': rep['coordinated']['q'], 'coordinated_q_hex': rep['coordinated'].get('q_hex'),
        'coordinated_q_keur_1dp': round(rep['coordinated']['q'] / 1e3, 1),
        'coordinated_source': rep['coordinated'].get('source'),
        'coordinated_band_eur': rep['coordinated'].get('reproducibility_band_eur'),
        'claim': rep['claim'], 'price_taker_q_best': pt['q_best'], 'passive_q_best': ps['q_best'],
        'instance': rep['instance'], 'objective_convention': rep['objective_convention'],
        'coordinated_cell_eval_record': cell['evaluation_record'],
        'coordinated_cell_eval_record_sha256': READS[cell['evaluation_record']]['sha256'],
        'coordinated_cell': {'eval_key': cell['eval_key'], 'certification_cycle': cell['certification_cycle'],
                             'evidence_commit': cell.get('evidence_commit')},
        'coordinated_cell_record_fields': {
            'flex_price_multiplier': rec.get('flex_price_multiplier'), 'flex_price_label': rec.get('flex_price_label'),
            'derived_instance': rec.get('derived_instance'), 'case_file': (rec.get('configuration') or {}).get(
                'case_file'), 'case_file_sha256_in_child': rec.get('case_file_sha256_in_child'),
            'status': rec.get('status'), 'cycles_run': rec.get('cycles_run'),
            'certification_cycle': rec.get('certification_cycle'),
            's56_ev_profiles': rec.get('s56_ev_profiles'), 'candidate_label': rec.get('candidate_label')},
        'benchmark_spec': BENCH_SPEC, 'benchmark_spec_sha256': READS[BENCH_SPEC]['sha256'],
        'benchmark_spec_mentions_flex_price_multiplier': 'flex_price_multiplier' in spec_text,
        'srp1_single_equals_3x3_row0': {'source': BUILD_INSTANCES, 'gate': 'gates.a_prefix.checksum_point',
                                       'definition': a_prefix.get('definition'), 'n_arrays': a_prefix.get('n_arrays'),
                                       'n_equal': a_prefix.get('n_equal'),
                                       'n_equal_by_year': a_prefix.get('n_equal_by_year')},
        'audit_A_row0_checks': audit_checks,
        'curtailment_weighting': curt.get('weighting'),
        'curtailment_signed_parts_definition': curt.get('signed_parts_definition'),
        'curtailment_coordinated': curt.get('coordinated'),
        'curtailment_arms_phase_A': arms_a,
        'curtailment_code_lines': {'path': BENCH_MODULE, 'sha256': READS[BENCH_MODULE]['sha256'], 'hits': code_hits},
    }
    check('6: coordinated Q rounds to 653,873.7 kEUR', res['coordinated_q_keur_1dp'] == 653873.7,
          res['coordinated_q_keur_1dp'])
    check('6: instance is x0 on SRP1', rep['instance'].get('label') == 'x0' and rep['instance'].get('problem') ==
          'SRP1')
    check('6: coordinated cell has no flex price multiplier (case-file prices)', rec.get('flex_price_multiplier') is
          None)
    check('6: coordinated cell has no derived instance (canonical SRP1 case)', rec.get('derived_instance') is None)
    check('6: SRP1 single row == 3x3 row 0, every array every year', a_prefix.get('n_equal') == a_prefix.get(
        'n_arrays') == 7728)
    check('6: benefit = price-taker - coordinated', abs(rep['claim']['benefit_eur'] - (pt['q_best'] -
                                                                                      rep['coordinated']['q'])) < 1e-3)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# item 9: centralised comparisons
# ---------------------------------------------------------------------------------------------------------------------
def item9_central():
    out = {}
    for k, p in CENTRAL_RESULTS.items():
        d = read_json(p)
        entry = {'path': p, 'sha256': READS[p]['sha256'], 'total_wall_s': d.get('total_wall_s'),
                 'objective_convention': d.get('objective_convention'), 'utc_start': d.get('utc_start'),
                 'utc_end': d.get('utc_end'), 'git_head': d.get('git_head')}
        solves = d.get('solves')
        if isinstance(solves, dict):
            entry['solves'] = {kk: vv for kk, vv in solves.items() if not isinstance(vv, (list, dict))}
        elif isinstance(solves, list):
            entry['solves_n'] = len(solves)
        if k == 'step3_central_v1':
            entry['blocks'] = d.get('blocks')
            entry['instance'] = d.get('instance')
        if k in ('step4_diag_v1', 'step3_v3'):
            entry['central'] = d.get('central')
        out[k] = entry
    cal = read_json(CALIB_EVAL)
    calib = {'path': CALIB_EVAL, 'sha256': READS[CALIB_EVAL]['sha256'], 'blocks': {}}
    k_old = {'A': 46, 'B': 107}
    for inst in ('A', 'B'):
        I = cal['instances'][inst]
        for b, blk in I['blocks'].items():
            series = {row['cycle']: row for row in blk['series']}
            cap = I['cap']
            row_cap = series[cap]
            row_old = series.get(k_old[inst])
            calib['blocks'][f'{inst}|{b}'] = {
                'w_b': blk['w_b'], 'w_b_C_central_eur': blk['w_b_C_central_eur'],
                'C_central_per_day': blk['w_b_C_central_eur'] / blk['w_b'], 'C_central_status': blk['C_central_status'],
                'cap': cap, 'Q_b_cap': row_cap['Q_b'], 'e_b_cap': row_cap['e_b'], 'e_b_cap_per_day': row_cap['e_b'] /
                blk['w_b'], 'e_b_cap_rel': row_cap['e_b'] / blk['w_b_C_central_eur'],
                'K_old': k_old[inst], 'Q_b_K_old': row_old['Q_b'] if row_old else None,
                'e_b_K_old': row_old['e_b'] if row_old else None,
                'e_b_K_old_per_day': row_old['e_b'] / blk['w_b'] if row_old else None,
                'price_b_cap': row_cap.get('price_b'), 'dP_omega_rms_MW_cap': row_cap.get('dP_omega_rms_MW'),
                'last10_e_b': [series[c]['e_b'] for c in range(cap - 9, cap + 1)],
            }
    out['calibration_v5'] = calib
    old = read_json(OLD_CENTRAL)
    days = {}
    for day, dd in old['days'].items():
        prim = dd['primary']
        days[day] = {kk: vv for kk, vv in prim.items() if kk in ('diff_eur', 'diff_pct', 'diff_in_bars', 'status',
                                                                 'C_central', 'C_merged', 'iterations')}
        days[day]['comparator_gen_plus_flex'] = old['comparator']['days'][day]['gen_plus_flex']
    out['old_2025_check'] = {'path': OLD_CENTRAL, 'sha256': READS[OLD_CENTRAL]['sha256'], 'utc_start':
                             old.get('utc_start'), 'git_head': old.get('git_head'), 'spec': old.get('spec'),
                             'comparator': {'path': old['comparator']['path'], 'sha256': old['comparator']['sha256']},
                             'certified_models': old.get('certified_models'), 'days': days,
                             'total_wall_s': old.get('total_wall_s')}
    check('9: old 2025 check compared against the W101 x0 certified models',
          'w101_srp1_continuation' in old['certified_models']['path'])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# item 10: supplement list
# ---------------------------------------------------------------------------------------------------------------------
def collect_eval_refs(obj, acc):
    if isinstance(obj, dict):
        for v in obj.values():
            collect_eval_refs(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_eval_refs(v, acc)
    elif isinstance(obj, str) and '/evals/' in obj and obj.startswith('data/'):
        parts = obj.split('/evals/')
        head = parts[0]
        tail = parts[1].split('/')[0]
        acc.add(f'{head}/evals/{tail}')


def item10(tracked):
    t = read_json(TABLES_V4)
    inputs = []
    for p, info in t['inputs'].items():
        on_disk = os.path.exists(os.path.join(REPO, p))
        sha_now = sha256_file(p) if on_disk else None
        inputs.append({'path': p, 'sha256_tables_v4': info.get('sha256'), 'sha256_now': sha_now,
                       'equal': sha_now == info.get('sha256'), 'git_tracked': p in tracked,
                       'bytes': info.get('bytes')})
    check('10: every tables-v4 input on disk with its recorded sha256', all(x['equal'] for x in inputs),
          [x['path'] for x in inputs if not x['equal']])
    # cells -> tables, sources, eval dirs, formulas
    per_table = {}
    named_eval_dirs = {}
    for cid, c in t['cells'].items():
        table = cid.split('.')[0] if '.' in cid else '_global'
        pt = per_table.setdefault(table, {'sources': set(), 'eval_dirs': set(), 'differences': []})
        src = c.get('source') or {}
        if src.get('path'):
            pt['sources'].add(src['path'])
            if '/evals/' in src['path']:
                d = src['path'].split('/evals/')[0] + '/evals/' + src['path'].split('/evals/')[1].split('/')[0]
                pt['eval_dirs'].add(d)
                named_eval_dirs.setdefault(d, set()).add(cid)
        if c.get('eval_dir'):
            pt['eval_dirs'].add(c['eval_dir'])
            named_eval_dirs.setdefault(c['eval_dir'], set()).add(cid)
        if c.get('kind') == 'formula':
            f = c.get('formula') or ''
            if ' - ' in f and ('dF' in cid or '.d' in cid or 'diff' in cid.lower() or 'minus' in cid.lower()
                               or 'Value' in cid or 'value' in cid):
                pt['differences'].append({'cell': cid, 'formula': f, 'operands': c.get('operands'),
                                          'value': c.get('value'), 'model': c.get('model')})
    per_table_out = {}
    for k, v in sorted(per_table.items()):
        per_table_out[k] = {'sources': sorted(v['sources']), 'eval_dirs': sorted(v['eval_dirs']),
                            'n_difference_cells': len(v['differences']), 'difference_cells': v['differences']}
    # second level: eval dirs referenced inside the direct inputs
    referenced = {}
    for x in inputs:
        if x['path'].endswith('.json'):
            acc = set()
            collect_eval_refs(read_json(x['path']), acc)
            for d in acc:
                referenced.setdefault(d, set()).add(x['path'])
    all_dirs = sorted(set(named_eval_dirs) | set(referenced))
    eval_rows = []
    working_dirs = []
    for d in all_dirs:
        rec = f'{d}/evaluation_record.json'
        cb = f'{d}/s56_cost_breakdown.json'
        exists = os.path.exists(os.path.join(REPO, rec))
        if not exists and '/P56A/evals/' in d:
            # an IPOPT working directory (solver logs) named inside an input, not an evaluation record
            working_dirs.append({'dir': d, 'referenced_by_inputs': sorted(referenced.get(d, [])),
                                 'on_disk': os.path.isdir(os.path.join(REPO, d))})
            continue
        eval_rows.append({
            'eval_dir': d, 'named_by_cells': sorted(named_eval_dirs.get(d, [])),
            'referenced_by_inputs': sorted(referenced.get(d, [])),
            'evaluation_record_exists': exists,
            'evaluation_record_sha256': sha256_file(rec) if exists else None,
            'evaluation_record_git_tracked': rec in tracked,
            'cost_breakdown_sha256': sha256_file(cb) if os.path.exists(os.path.join(REPO, cb)) else None,
            'cost_breakdown_git_tracked': cb in tracked})
    check('10: every evaluation directory named or referenced holds an evaluation record',
          all(r['evaluation_record_exists'] for r in eval_rows),
          [r['eval_dir'] for r in eval_rows if not r['evaluation_record_exists']])
    return {'tables': TABLES_V4, 'tables_sha256': READS[TABLES_V4]['sha256'], 'git_head_of_tables': t.get('git_head'),
            'inputs': inputs, 'per_table': per_table_out, 'eval_dirs': eval_rows,
            'ipopt_working_dirs_referenced': working_dirs,
            'n_eval_dirs_named_by_cells': len(named_eval_dirs),
            'n_eval_dirs_referenced_by_inputs': len([d for d in referenced if '/P56A/evals/' not in d]),
            'n_eval_records_total': len(eval_rows),
            'n_eval_records_git_tracked': sum(1 for r in eval_rows if r['evaluation_record_git_tracked'])}


# ---------------------------------------------------------------------------------------------------------------------
# hardware (read-only)
# ---------------------------------------------------------------------------------------------------------------------
def hardware():
    def run(cmd):
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r.stdout.strip()
    keys = ['hw.model', 'machdep.cpu.brand_string', 'hw.memsize', 'hw.ncpu', 'hw.physicalcpu',
            'hw.perflevel0.physicalcpu', 'hw.perflevel1.physicalcpu']
    sysctl = {k: run(['sysctl', '-n', k]) for k in keys}
    prof = run(['system_profiler', 'SPHardwareDataType'])
    keep = []
    for line in prof.splitlines():
        low = line.lower()
        if any(s in low for s in ('serial', 'uuid', 'udid', 'provisioning', 'activation lock')):
            continue
        if line.strip():
            keep.append(line.strip())
    sw = run(['sw_vers'])
    ipopt_line = None
    sample = f'{S56}/step3_central_v1/run_v1/logs/2025_Winter/single_00/optim_log_case9_2025_Winter.log'
    if os.path.exists(os.path.join(REPO, sample)):
        with open(os.path.join(REPO, sample), encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if 'This is Ipopt version' in line:
                    ipopt_line = line.strip()
                    break
    return {'sysctl_now': sysctl, 'system_profiler_hardware_now': keep, 'sw_vers_now': sw,
            'note': 'read at accounting time (2026-12-03); run-time memory is the launch records hw_memsize_gib',
            'ipopt_version_sample': {'path': sample, 'line': ipopt_line}}


def ipopt_versions(all_evals):
    """First 'This is Ipopt version' line of one IPOPT log per evaluation working dir found under P56A (on disk)."""
    found = {}
    for e in all_evals:
        wid = (e.get('working_dir_ids') or {}).get('run')
        if not wid:
            continue
        logs = os.path.join(REPO, 'data/SRP1/Results/P56A/evals', wid, 'logs')
        if not os.path.isdir(logs):
            found[e['eval_dir']] = None
            continue
        line = None
        for name in sorted(os.listdir(logs))[:3]:
            try:
                with open(os.path.join(logs, name), encoding='utf-8', errors='replace') as fh:
                    for i, ln in enumerate(fh):
                        if 'This is Ipopt version' in ln:
                            line = ln.strip()
                            break
                        if i > 40:
                            break
            except OSError:
                continue
            if line:
                break
        found[e['eval_dir']] = line
    versions = {}
    for v in found.values():
        versions[str(v)] = versions.get(str(v), 0) + 1
    return {'by_version_line': versions, 'n_evals': len(found)}


EV_FAMILIES = ['ev2x_pilot', 'ev2x_phase_v2', 'ev2x_phase_v3', 'ev1x_phase', 'ev1x_confirm', 'ladder_1p5x', 'ladder_3x',
               'notv_2x', 'degr_ladder_2x']
MS_FAMILIES = EV_FAMILIES + ['sp_2x']


def item3(all_evals):
    """EV child walls grouped by (depth class, price level, max concurrency); SP per run."""
    groups = {}
    for e in all_evals:
        if e['family'] not in EV_FAMILIES:
            continue
        depth = 'settled_K300' if e['cycles_run'] == 300 else 'exit'
        key = f"{depth}|{e['flex_price_multiplier']}|conc_max={e['concurrency']['max']}"
        groups.setdefault(key, []).append(e)
    out = {}
    for k in sorted(groups):
        lst = groups[k]
        out[k] = {'n': len(lst), 'child_wall_h': stats([x['child_wall_h'] for x in lst]),
                  'cycles_run': stats([x['cycles_run'] for x in lst]),
                  'concurrency_time_weighted_mean': stats([x['concurrency']['time_weighted_mean'] for x in lst]),
                  'families': uniq(x['family'] for x in lst)}
    settled = [x for x in all_evals if x['family'] in EV_FAMILIES and x['cycles_run'] == 300]
    exit_2x = [x for x in all_evals if x['family'] in EV_FAMILIES and x['cycles_run'] != 300
               and x['flex_price_multiplier'] == 2.0]
    exit_1x = [x for x in all_evals if x['family'] in EV_FAMILIES and x['cycles_run'] != 300
               and x['flex_price_multiplier'] == 1.0]
    sp = [{'label': x['label'], 'eval_dir': x['eval_dir'], 'child_process_s': x['child_process_s'],
           'child_wall_h': x['child_wall_h'], 'wall_s_parent_view': x['wall_s_parent_view'],
           'cycles_run': x['cycles_run'], 'status': x['status'], 'child_started_utc': x['child_started_utc'],
           'concurrency': x['concurrency'], 'child_python_ru_maxrss_bytes': x['child_python_ru_maxrss_bytes']}
          for x in all_evals if x['family'] == 'sp_2x']
    return {'groups': out,
            'ev_settled_K300_all': {'child_wall_h': stats([x['child_wall_h'] for x in settled]),
                                    'concurrency_max': stats([x['concurrency']['max'] for x in settled])},
            'ev_exit_2x': {'child_wall_h': stats([x['child_wall_h'] for x in exit_2x]),
                           'cycles_run': stats([x['cycles_run'] for x in exit_2x])},
            'ev_exit_1x': {'child_wall_h': stats([x['child_wall_h'] for x in exit_1x]),
                           'cycles_run': stats([x['cycles_run'] for x in exit_1x])},
            'sp_runs': sp}


def item9_totals(summaries):
    tot = {'launch_wall_h_sum': 0.0, 'child_h_sum': 0.0, 'n_launches': 0, 'n_evaluations_run': 0}
    for fid in MS_FAMILIES:
        s = summaries[fid]
        for k in tot:
            tot[k] += s[k]
    tot['families'] = list(MS_FAMILIES)
    return tot


# ---------------------------------------------------------------------------------------------------------------------
def main_out(out_dir):
    if os.path.exists(os.path.join(REPO, out_dir)):
        print(f'REFUSED: {out_dir} exists', file=sys.stderr)
        return 2
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tracked = git_tracked_set()
    fam_data = {}
    for fam in FAMILIES:
        if fam['kind'] == 'launcher':
            fam_data[fam['id']] = family_launcher(fam)
        else:
            fam_data[fam['id']] = family_phase_or_pilot(fam)
        for x in fam_data[fam['id']]['launches']:
            x['family'] = fam['id']
        for e in fam_data[fam['id']]['evals']:
            e['family'] = fam['id']
            e['evaluation_record_git_tracked'] = e['evaluation_record'] in tracked
            for x in fam_data[fam['id']]['launches']:
                if e.get('launch_index') is not None and x.get('launch_index') == e['launch_index']:
                    e['declared_concurrency'] = x.get('declared_concurrency')
    all_evals = [e for f in fam_data.values() for e in f['evals']]
    add_concurrency(all_evals)
    summaries = {fam['id']: dict(label=fam['label'], root=fam['root'], kind=fam['kind'],
                                 **summarize_family(fam, fam_data[fam['id']])) for fam in FAMILIES}
    for fam in FAMILIES:
        fam_data[fam['id']]['summary'] = summaries[fam['id']]
    # cross-family launch overlap (launch windows)
    windows = []
    for fid, f in fam_data.items():
        for x in f['launches']:
            if x.get('started_utc') and x.get('finished_utc'):
                windows.append((parse_utc(x['started_utc']), parse_utc(x['finished_utc']), fid,
                                x.get('launch_index', x.get('launch_record'))))
    overlaps = []
    for i in range(len(windows)):
        for j in range(i + 1, len(windows)):
            a, b = windows[i], windows[j]
            if a[2] != b[2] and a[0] < b[1] and b[0] < a[1]:
                overlaps.append({'a': [a[2], a[3]], 'b': [b[2], b[3]],
                                 'overlap_h': (min(a[1], b[1]) - max(a[0], b[0])) / 3600.0})
    # checks on hours
    for fid in ('ev2x_phase_v2', 'ev2x_phase_v3', 'ev1x_phase', 'ev1x_confirm', 'ladder_1p5x', 'ladder_3x',
                'notv_2x'):
        h = (fam_data[fid].get('phase_results_hours') or {}).get('cumulative_h')
        check(f'9: {fid} launch-wall sum equals phase_results hours.cumulative_h',
              h is not None and abs(h - summaries[fid]['launch_wall_h_sum']) < 1e-9,
              [h, summaries[fid]['launch_wall_h_sum']])
    check('9: every evaluation has a child wall', all(e['child_process_s'] is not None for e in all_evals),
          [e['eval_dir'] for e in all_evals if e['child_process_s'] is None])
    check('9: every evaluation has a child start time', all(e['child_start_ts'] is not None for e in all_evals),
          [e['eval_dir'] for e in all_evals if e['child_start_ts'] is None])
    check('9: phase2x_ev_v1 has no launch (spec only)', summaries['ev2x_phase_v1']['n_launches'] == 0)
    res7 = item7(fam_data)
    res3 = item3(all_evals)
    res9t = item9_totals(summaries)
    res6 = item6()
    res9c = item9_central()
    res10 = item10(tracked)
    policy_hits = {p: grep_lines(p, ['n_max', 'N_max']) [:40] for p in (SEARCH_POLICY, SEARCH_DRIVER)}
    hw = hardware()
    ipv = ipopt_versions(all_evals)
    for e in all_evals:
        e.pop('working_dir_ids', None)
    gv = GUARD.verify(0)
    check('guard: zero solves', not gv, gv)
    check('pickle: zero loads', PICKLE_COUNTS == {'load': 0, 'loads': 0}, PICKLE_COUNTS)
    prod = sorted(m for m in sys.modules if m.split('.')[0] in (
        'shared_resources_planning', 'network', 'network_data', 'model_construction_helpers', 'uncoordinated_benchmark',
        'p515_s44_campaign_harness', 'p515_s56_search_driver', 'p515_s56_search_policy'))
    check('no production / harness module imported', not prod, prod)
    out = {
        'schema': 'p515_s56_ms_accounting_v1', 'script': SCRIPT_REL, 'script_sha256': sha256_file(SCRIPT_REL),
        'git_head': git_head(), 'interpreter': sys.executable, 'started_utc': started,
        'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'formulas': {
            'child_wall_h': 'evaluation_record.wall_time_s.child_process_s / 3600',
            'child_interval': '[launch.json started_utc, + child_process_s]',
            'concurrency': 'over child_interval(e): max and time-weighted mean count of S56 child intervals in this '
                           'accounting containing the instant (self included)',
            'launch_wall_h_sum': 'sum of launch-record wall_s / 3600 over the family launches',
            'child_h_sum': 'sum of child_wall_h over the family evaluations',
            'depth': "launch record records[].depth; else 'settled_K' if s56_settled_stop_disabled true or the "
                     "certification-stop length was set >= 1e9; else "
                     "'production_stop'",
            'e_b': 'Q_b(k) - w_b C_central(b) (calibration evaluation series); per day e_b / w_b'},
        'families': fam_data, 'summaries': summaries, 'cross_family_launch_overlaps': overlaps,
        'item3': res3, 'item9_totals': res9t,
        'item7': res7, 'item6': res6, 'item9_central': res9c, 'item10': res10,
        'search_policy_n_max_lines': policy_hits, 'hardware': hw, 'ipopt_versions_P56A': ipv,
        'reads': READS, 'checks': CHECKS, 'n_checks': len(CHECKS), 'n_checks_ok': sum(c['ok'] for c in CHECKS),
        'all_checks_ok': all(c['ok'] for c in CHECKS),
        'guard': {'counts': GUARD.counts, 'verify_0': gv}, 'pickle_counts': PICKLE_COUNTS,
        'solve_claim': 'zero solves: SolveProfileGuard(permitted=()) installed before any other import, verify(0); '
                       'pickle load/loads blocked; no production module imported',
    }
    text = gate_result_io.dumps(out, indent=1, sort_keys=False)  # refuses (raises) before anything is written
    os.makedirs(os.path.join(REPO, out_dir))
    with open(os.path.join(REPO, out_dir, 'ms_accounting.json'), 'x', encoding='utf-8') as fh:
        fh.write(text)
    print(json.dumps({'n_checks': out['n_checks'], 'n_checks_ok': out['n_checks_ok'],
                      'failed': [c['check'] for c in CHECKS if not c['ok']]}, indent=1))
    for fid, s in summaries.items():
        print(fid, s['n_launches'], s['n_evaluations_run'], round(s['launch_wall_h_sum'], 3),
              round(s['child_h_sum'], 3))
    return 0 if out['all_checks_ok'] else 3


def main_manifest(out_dir):
    man = f'{out_dir}_manifest_sha256.json'
    if os.path.exists(os.path.join(REPO, man)):
        print(f'REFUSED: {man} exists', file=sys.stderr)
        return 2
    files = {}
    for root, _dirs, names in os.walk(os.path.join(REPO, out_dir)):
        for n in sorted(names):
            rel = os.path.relpath(os.path.join(root, n), REPO)
            files[rel] = {'sha256': sha256_file(rel), 'bytes': os.path.getsize(os.path.join(REPO, rel))}
    for extra in (f'{out_dir}_stdout.log', f'{out_dir}_stderr.log', SCRIPT_REL):
        if os.path.exists(os.path.join(REPO, extra)):
            files[extra] = {'sha256': sha256_file(extra), 'bytes': os.path.getsize(os.path.join(REPO, extra))}
    doc = {'schema': 'p515_s56_ms_accounting_manifest_v1', 'utc': datetime.datetime.now(
        datetime.timezone.utc).isoformat(), 'git_head': git_head(), 'files': files,
           'guard': {'counts': GUARD.counts, 'verify_0': GUARD.verify(0)}}
    with open(os.path.join(REPO, man), 'x', encoding='utf-8') as fh:
        gate_result_io.dump(doc, fh, indent=1)
    print(json.dumps({'manifest': man, 'n_files': len(files)}))
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out')
    g.add_argument('--manifest')
    a = ap.parse_args()
    os.chdir(REPO)
    sys.exit(main_out(a.out) if a.out else main_manifest(a.manifest))
