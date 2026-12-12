"""P5.15 S56 -- APPENDIX B.2 ACCOUNTING v2 (zero solves, read-only).

Authority: TASKS.md "Expert decision on handback 87919bf1" (2026-12-10), line "Appendix B.2 accounting": the
statement "110 evaluations in 30 runs, 106.6 h" (Overleaf 9698d54 main.tex l. 2275; source ms_accounting_v1, ee5cf065)
must be updated or scoped to the original campaign, with the Table 5 completion work reported separately.

METHOD: v1's, unchanged. This script imports p515_s56_ms_accounting (v1) -- which installs its
SolveProfileGuard(permitted=()) and blocks pickle.load/loads at import, before any other repository import -- and calls
v1's own functions (family_phase_or_pilot, family_launcher, add_concurrency, summarize_family, read_eval, read_json,
sha256_file). v1 itself is not modified. Definitions (v1, preserved in the output `formulas`):
  run              = one launch record (phase/pilot path: <root>/launches/launch_NNN.json; launcher path: *_launcher.json)
  evaluation       = one evaluation record listed by a launch record (records[].eval_dir) or matched by a launcher glob
  computing time   = launch_wall_h_sum = sum over the block's launches of the launch record's wall_s / 3600
  child-h          = child_h_sum = sum over the block's evaluations of evaluation_record.wall_time_s.child_process_s / 3600
  exit / settled   = depth == 'exit' / depth in ('settled', 'settled_K') (v1 depth rule; cross-checked against
                     cycles_run != 300 / == 300)

BLOCKS
  (a) original campaign: v1's MS_FAMILIES (p515_s56_ms_accounting.py l. 786-788), recomputed from the records and
      checked equal, family by family and in total, to the committed v1 output.
  (b) solve work after the v1 record snapshot and before the Table 5 completion queue, not in (a): established by
      scoped searches (evaluation records, launch records, launchers, P56A working directories, git additions,
      filesystem mtimes), each recorded with what it searched.
  (c) Table 5 completion runs: roots t5fill_1x_v1 and t5fill_2x_v1 (phase path), with the queue log as a bracket.

Launch (attached, both streams captured; v1 regenerated into scratch first, see the report):
  python -u p515_s56_ms_accounting_v2.py --out data/SRP1/Results/P515S56/ms_accounting_v2 \\
      --v1-repro <scratch>/ms_accounting_v1_repro \\
      > data/SRP1/Results/P515S56/ms_accounting_v2_stdout.log 2> data/SRP1/Results/P515S56/ms_accounting_v2_stderr.log
  python -u p515_s56_ms_accounting_v2.py --manifest data/SRP1/Results/P515S56/ms_accounting_v2 \\
      > data/SRP1/Results/P515S56/ms_accounting_v2_manifest_stdout.log \\
      2> data/SRP1/Results/P515S56/ms_accounting_v2_manifest_stderr.log
Exit: 0 every check holds; 3 a check failed (outputs written); 2 refused (nothing written).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

import p515_s56_ms_accounting as v1  # noqa: E402  (installs the zero-solve guard and the pickle block first)

import argparse  # noqa: E402
import datetime  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402

import gate_result_io  # noqa: E402

REPO = v1.REPO
S56 = v1.S56
SCRIPT_REL = os.path.basename(__file__)
V1_SCRIPT = 'p515_s56_ms_accounting.py'
V1_OUT = f'{S56}/ms_accounting_v1/ms_accounting.json'
V1_STDOUT = f'{S56}/ms_accounting_v1_stdout.log'
V1_MANIFEST = f'{S56}/ms_accounting_v1_manifest_sha256.json'
V1_COMMIT = 'ee5cf065'
QUEUE_LOG = f'{S56}/s56_overnight_queue_logs/t5fill_queue_20261209T185416Z_57731.log'
T5_EVAL = f'{S56}/t5fill_v1_eval/t5fill_eval.json'
DEGR_ROOT = f'{S56}/degr_ladder_2x_v1'
DISCOUNT = f'{S56}/discount_repricing_v1/discount_repricing.json'
BENCH_REPORT = v1.BENCH_REPORT
P56A = 'data/SRP1/Results/P56A/evals'

C_FAMILIES = [
    {'id': 't5fill_1x', 'label': 'Table 5 completion, old 1.0 (half the reference prices), launch A', 'kind': 'phase_path',
     'root': f'{S56}/t5fill_1x_v1', 'queue_step': '1', 'eval_key': 'A'},
    {'id': 't5fill_2x', 'label': 'Table 5 completion, old 2.0 (reference prices), launch B', 'kind': 'phase_path',
     'root': f'{S56}/t5fill_2x_v1', 'queue_step': '2', 'eval_key': 'B'},
]

CHECKS = v1.CHECKS  # one check list: v1 helpers (if any) and v2 checks land in the same place
check = v1.check
read_json = v1.read_json
READS = v1.READS


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def raw_json(path):
    """Read without registering in READS (used only by the wide scans; each scan records its own path-list hash)."""
    with open(os.path.join(REPO, path), 'rb') as fh:
        return json.loads(fh.read())


def ts(text):
    return v1.parse_utc(text.replace('Z', '+00:00')) if isinstance(text, str) else None


def git(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def exit_settled(evals):
    n_exit = sum(1 for e in evals if e['depth'] == 'exit')
    n_settled = sum(1 for e in evals if e['depth'] in ('settled', 'settled_K'))
    n_k300 = sum(1 for e in evals if e['cycles_run'] == 300)
    return {'n_exit': n_exit, 'n_settled': n_settled, 'n_cycles_run_300': n_k300,
            'n_other_depth': len(evals) - n_exit - n_settled}


def block_rows(fam_ids, fam_data, summaries):
    rows = {}
    for fid in fam_ids:
        s = summaries[fid]
        ev = fam_data[fid]['evals']
        rows[fid] = {'label': s['label'], 'root': s['root'], 'n_launches': s['n_launches'],
                     'n_evaluations_run': s['n_evaluations_run'], **exit_settled(ev),
                     'launch_wall_h_sum': s['launch_wall_h_sum'], 'child_h_sum': s['child_h_sum'],
                     'first_start_utc': s['first_start_utc'], 'last_end_utc': s['last_end_utc'],
                     'launches': [{'launch_record': x['launch_record'], 'sha256': x['launch_record_sha256'],
                                   'started_utc': x['started_utc'], 'finished_utc': x['finished_utc'],
                                   'wall_s': x['wall_s']} for x in fam_data[fid]['launches']]}
    return rows


def block_totals(rows):
    keys = ('n_launches', 'n_evaluations_run', 'n_exit', 'n_settled', 'n_cycles_run_300', 'launch_wall_h_sum',
            'child_h_sum')
    return {k: sum(r[k] for r in rows.values()) for k in keys}


# ---------------------------------------------------------------------------------------------------------------------
# scope of v1 (task 1): code lines, dates
# ---------------------------------------------------------------------------------------------------------------------
def scope_of_v1(v1_out, fam_data):
    code = v1.grep_lines(V1_SCRIPT, ["{'id': '", 'EV_FAMILIES = [', 'MS_FAMILIES = ', 'def item9_totals',
                                     "'launch_wall_h_sum': sum(lw)", "'child_h_sum': sum(x['child_wall_h']",
                                     'def family_phase_or_pilot', 'def family_launcher'])
    commit_iso = git('show', '-s', '--format=%cI', V1_COMMIT).strip()
    degr = fam_data['degr_ladder_2x']
    disc = read_json(DISCOUNT)
    bench = read_json(BENCH_REPORT)
    in_ms = list(v1.MS_FAMILIES)
    outside = [f['id'] for f in v1.FAMILIES if f['id'] not in in_ms]
    res = {
        'v1_script': V1_SCRIPT, 'v1_script_sha256': v1.sha256_file(V1_SCRIPT), 'v1_commit': V1_COMMIT,
        'v1_commit_utc': commit_iso, 'v1_run_started_utc': v1_out['started_utc'],
        'v1_run_git_head': v1_out['git_head'],
        'code_lines': code,
        'ms_total_families': in_ms, 'families_computed_but_outside_ms_total': outside,
        'definitions': {
            'runs': 'n_launches = number of launch records (v1 summarize_family)',
            'evaluations': 'n_evaluations_run = evaluation records listed by the launch records / launcher globs',
            'computing_time_h': 'launch_wall_h_sum = sum of launch-record wall_s / 3600 (NOT child-h); the '
                                'manuscript number audit maps "106.6 h" to item9_totals/launch_wall_h_sum',
        },
        'degradation_ladder': {
            'family': 'degr_ladder_2x', 'in_ms_total': 'degr_ladder_2x' in in_ms,
            'root': DEGR_ROOT, 'launches': [{k: x[k] for k in ('launch_record', 'launch_record_sha256', 'started_utc',
                                                                'finished_utc', 'wall_s')} for x in degr['launches']],
            'n_evaluations': len(degr['evals'])},
        'discount_repricing': {'path': DISCOUNT, 'sha256': READS[DISCOUNT]['sha256'],
                               'started_utc': disc.get('started_utc'), 'wall_s': disc.get('wall_s'),
                               'solve_profile_guards': disc.get('solve_profile_guards'),
                               'pickle_guard': disc.get('pickle_guard'),
                               'in_any_v1_family': False,
                               'note': 'zero-solve repricing of existing records (guard counts 0); not a run'},
        'static_benchmark': {'report': BENCH_REPORT, 'sha256': READS[BENCH_REPORT]['sha256'], 'utc': bench.get('utc'),
                             'git_head': bench.get('git_head'),
                             'in_any_v1_family': any('P515S53' in f['root'] for f in v1.FAMILIES),
                             'note': 'pre-S56 P5.15 S53 W116-W122 benchmark; v1 reads only its report (item 6)'},
        'scenario_set_runs': {'sp_2x_in_ms_total': 'sp_2x' in in_ms, 'sp_smoke_in_ms_total': 'sp_smoke' in in_ms},
    }
    check('scope: degradation ladder is inside the v1 manuscript total', res['degradation_ladder']['in_ms_total'])
    check('scope: degradation ladder launch finished before the v1 run started',
          all(ts(x['finished_utc']) < ts(v1_out['started_utc']) for x in degr['launches']))
    check('scope: SP 2x (three runs) inside, SP smoke outside the v1 total',
          res['scenario_set_runs'] == {'sp_2x_in_ms_total': True, 'sp_smoke_in_ms_total': False})
    check('scope: static benchmark root is not a v1 family', res['static_benchmark']['in_any_v1_family'] is False)
    g = disc.get('solve_profile_guards') or {}
    check('scope: discount repricing guard counts all zero',
          bool(g) and all(all(v == 0 for v in (x.get('counts') or {'x': 1}).values()) for x in g.values()), g)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# block (b): scoped searches
# ---------------------------------------------------------------------------------------------------------------------
def scan_eval_records(known_dirs, w2_start, w1_start, w1_end):
    """Every evaluation_record.json under data/ (on disk). Classify; list anything with a child process whose child
    start lies in [w2_start, w1_end) and that is not in a known family."""
    paths = []
    classes = {}
    candidates = []
    wd_referenced = set()
    for root, _dirs, files in os.walk(os.path.join(REPO, 'data')):
        if 'evaluation_record.json' not in files:
            continue
        rel = os.path.relpath(root, REPO)
        paths.append(rel)
        try:
            rec = raw_json(f'{rel}/evaluation_record.json')
        except (OSError, ValueError) as exc:
            classes.setdefault('unreadable', []).append(rel)
            candidates.append({'eval_dir': rel, 'reason': f'unreadable: {exc}'})
            continue
        wid = (rec.get('working_dir_ids') or {})
        for v in wid.values():
            if isinstance(v, str):
                wd_referenced.add(v)
        lj = f'{rel}/launch.json'
        start = None
        if os.path.exists(os.path.join(REPO, lj)):
            try:
                start = raw_json(lj).get('started_utc')
            except (OSError, ValueError):
                start = None
        child = (rec.get('wall_time_s') or {}).get('child_process_s')
        if rel in known_dirs:
            cls = known_dirs[rel]
        elif rec.get('stub') is True:
            cls = 'stub_record'
        elif child is None:
            cls = 'no_child_process'
        else:
            cls = 'other_with_child_process'
        if cls == 'other_with_child_process':
            t = ts(start)
            if t is None:
                cls = 'other_with_child_process_no_start'
            elif t >= w2_start:
                candidates.append({'eval_dir': rel, 'child_started_utc': start, 'child_process_s': child,
                                   'window': 'W1' if w1_start <= t < w1_end else ('W2' if t < w1_start else 'after')})
            else:
                cls = 'other_with_child_process_before_W2'
        classes.setdefault(cls, []).append(rel)
        # stub / no-child records inside W1 are listed by root (test fixtures)
    paths.sort()
    w1_test_roots = {}
    for cls in ('stub_record', 'no_child_process'):
        for rel in classes.get(cls, []):
            lj = f'{rel}/launch.json'
            if os.path.exists(os.path.join(REPO, lj)):
                try:
                    t = ts(raw_json(lj).get('started_utc'))
                except (OSError, ValueError):
                    t = None
                if t is not None and w1_start <= t < w1_end:
                    key = '/'.join(rel.split('/')[:5])
                    w1_test_roots[key] = w1_test_roots.get(key, 0) + 1
    return {'searched': 'os.walk(data/) for evaluation_record.json (on disk, tracked or not)',
            'n_scanned': len(paths), 'scanned_paths_sha256': hashlib.sha256('\n'.join(paths).encode()).hexdigest(),
            'by_class': {k: len(v) for k, v in sorted(classes.items())},
            'candidates_with_child_process_in_W2_or_W1_not_in_known_families': candidates,
            'W1_records_without_child_process_by_root': w1_test_roots}, wd_referenced


def scan_launch_records(known_launches, w2_start, w1_end):
    found = sorted(glob.glob(os.path.join(REPO, 'data', '**', 'launches', 'launch_[0-9][0-9][0-9].json'),
                             recursive=True))
    launchers = sorted(glob.glob(os.path.join(REPO, 'data', '**', '*_launcher.json'), recursive=True))
    cand, n_in_window, by_root, no_start = [], 0, {}, 0
    for full in found:
        rel = os.path.relpath(full, REPO)
        if rel in known_launches:
            continue
        try:
            lr = raw_json(rel)
        except (OSError, ValueError):
            cand.append({'launch_record': rel, 'reason': 'unreadable'})
            continue
        start = lr.get('started_utc') or (lr.get('lock') or {}).get('started_utc')
        t = ts(start)
        if t is None:
            no_start += 1
            continue
        if not (w2_start <= t < w1_end):
            continue
        n_in_window += 1
        root = rel.split('/launches/')[0]
        # real child processes among its records?
        real = []
        for r in lr.get('records') or []:
            d = f"{root}/{r.get('eval_dir')}" if r.get('eval_dir') else None
            p = os.path.join(REPO, d, 'evaluation_record.json') if d else None
            if p and os.path.exists(p):
                rec = raw_json(f'{d}/evaluation_record.json')
                if rec.get('stub') is not True and (rec.get('wall_time_s') or {}).get('child_process_s') is not None:
                    real.append(d)
        by_root.setdefault(root, {'n': 0, 'n_with_real_child': 0})
        by_root[root]['n'] += 1
        if real:
            by_root[root]['n_with_real_child'] += 1
            cand.append({'launch_record': rel, 'started_utc': start, 'real_child_evals': real})
    lcand, ltest = [], []
    for full in launchers:
        rel = os.path.relpath(full, REPO)
        if rel in known_launches:
            continue
        try:
            lr = raw_json(rel)
        except (OSError, ValueError):
            lcand.append({'launcher': rel, 'reason': 'unreadable'})
            continue
        t = ts(lr.get('utc_start'))
        if t is not None and w2_start <= t < w1_end:
            row = {'launcher': rel, 'utc_start': lr.get('utc_start'), 'wall_s': lr.get('wall_s'),
                   'mode': lr.get('mode')}
            # a launcher that declares itself a sleeper-child test ('TEST ONLY ... zero solves') is listed, not a candidate
            (ltest if 'TEST ONLY' in str(lr.get('mode')) else lcand).append(row)
    return {'searched': "glob data/**/launches/launch_NNN.json and data/**/*_launcher.json (on disk)",
            'n_launch_records_scanned': len(found), 'n_launchers_scanned': len(launchers),
            'n_launch_records_without_start': no_start,
            'n_launch_records_in_W2_W1_not_known': n_in_window, 'by_root_in_window': by_root,
            'launch_record_candidates_with_real_child': cand, 'launcher_candidates_in_window': lcand,
            'launcher_test_only_in_window': ltest}


def scan_p56a(wd_referenced):
    names = sorted(os.listdir(os.path.join(REPO, P56A)))
    s56 = [n for n in names if 's56' in n]
    unref = [n for n in s56 if n not in wd_referenced]
    rows = []
    for n in unref:
        newest = 0.0
        for root, _d, files in os.walk(os.path.join(REPO, P56A, n)):
            for f in files:
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(root, f)))
                except OSError:
                    pass
        rows.append({'dir': n, 'newest_file_mtime_utc': v1.iso(newest) if newest else None})
    return {'searched': f'{P56A}/* directory names containing "s56"; referenced = named by working_dir_ids of any '
                        'evaluation record scanned', 'n_dirs': len(names), 'n_s56_dirs': len(s56),
            'n_s56_unreferenced': len(unref), 's56_unreferenced': rows,
            'note': 'newest_file_mtime_utc is a filesystem time, not a record; used only to place each unreferenced '
                    'working directory relative to the windows'}


def scan_git_additions():
    out = git('log', '--diff-filter=A', '--name-only', '--format=@@%h %cI', f'{V1_COMMIT}..HEAD', '--', 'data')
    commits, cur = {}, None
    pat = re.compile(r'(evaluation_record\.json|launches/launch_\d{3}\.json|_launcher\.json)$')
    for line in out.splitlines():
        if line.startswith('@@'):
            cur = line[2:]
            continue
        if line and pat.search(line):
            commits.setdefault(cur, []).append(line)
    return {'searched': f'git log --diff-filter=A --name-only {V1_COMMIT}..HEAD -- data (evaluation_record.json, '
                        'launches/launch_NNN.json, *_launcher.json)', 'head': git('rev-parse', 'HEAD').strip(),
            'added_by_commit': commits}


def scan_mtime(cutoff_ts, own_prefix):
    groups = {}
    flagged = []
    pat = re.compile(r'(evaluation_record\.json|launches/launch_\d{3}\.json|_launcher\.json|optim_log_.*\.log)$')
    for root, _d, files in os.walk(os.path.join(REPO, 'data')):
        for f in files:
            full = os.path.join(root, f)
            try:
                m = os.path.getmtime(full)
            except OSError:
                continue
            if m <= cutoff_ts:
                continue
            rel = os.path.relpath(full, REPO)
            if rel.startswith(own_prefix):
                continue
            key = _root_key(rel)
            groups[key] = groups.get(key, 0) + 1
            if pat.search(rel):
                flagged.append(rel)
    return {'searched': 'os.walk(data/): files with filesystem mtime after the v1 run start (own output excluded)',
            'note': 'filesystem mtimes, not records; a cross-check on the record scans only',
            'groups': dict(sorted(groups.items())), 'n_record_or_ipopt_log_files': len(flagged),
            'record_or_ipopt_log_files_by_root': _count_by_root(flagged)}


def _root_key(p):
    """Stage root of a data/ path: data/SRP1/Results/<stage>/<root>, or P56A/evals/<working dir>."""
    return '/'.join(p.split('/')[:6 if p.startswith(P56A + '/') else 5])


def _count_by_root(paths):
    out = {}
    for p in paths:
        k = _root_key(p)
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------------------------------
# block (c): queue log and evaluator cross-checks
# ---------------------------------------------------------------------------------------------------------------------
def parse_queue_log():
    with open(os.path.join(REPO, QUEUE_LOG), 'rb') as fh:
        raw = fh.read()
    READS[QUEUE_LOG] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    steps = {}
    complete = None
    for line in raw.decode().splitlines():
        m = re.match(r'^(\S+Z) step (\d+) (\S+): launch (\d{3}) (start|exit (\d+))', line)
        if m:
            st = steps.setdefault(m.group(2), {'root': m.group(3), 'launch': m.group(4)})
            if m.group(5) == 'start':
                st['start_utc'] = m.group(1)
            else:
                st['exit_utc'] = m.group(1)
                st['exit_code'] = int(m.group(6))
        m2 = re.match(r'^(\S+Z) queue complete: (\d+)/(\d+) steps done', line)
        if m2:
            complete = {'utc': m2.group(1), 'done': int(m2.group(2)), 'of': int(m2.group(3))}
        m3 = re.match(r'^(\S+Z) queue start', line)
        if m3:
            steps.setdefault('_queue', {})['start_utc'] = m3.group(1)
    for k, st in steps.items():
        if 'start_utc' in st and 'exit_utc' in st:
            st['bracket_s'] = ts(st['exit_utc']) - ts(st['start_utc'])
    return {'path': QUEUE_LOG, 'sha256': READS[QUEUE_LOG]['sha256'], 'steps': steps, 'complete': complete}


def block_c_checks(fam_data, summaries, queue):
    t5 = read_json(T5_EVAL)
    res_t5 = t5.get('resources') or {}
    out = {'t5fill_eval': T5_EVAL, 't5fill_eval_sha256': READS[T5_EVAL]['sha256']}
    check('c: queue log reports 2/2 steps done', queue['complete'] is not None and queue['complete']['done'] == 2 ==
          queue['complete']['of'], queue['complete'])
    check('c: t5fill_eval queue_log sha256 equals the queue log now',
          (res_t5.get('queue_log') or {}).get('sha256') == queue['sha256'])
    for fam in C_FAMILIES:
        fid = fam['id']
        d = fam_data[fid]
        s = summaries[fid]
        st = queue['steps'].get(fam['queue_step']) or {}
        root_name = fam['root'].split('/')[-1]
        check(f'c {fid}: queue step {fam["queue_step"]} names this root, launch 001, exit 0',
              st.get('root') == root_name and st.get('launch') == '001' and st.get('exit_code') == 0, st)
        check(f'c {fid}: one launch record', s['n_launches'] == 1, s['n_launches'])
        lr = d['launches'][0]
        qs, qe = ts(st.get('start_utc')), ts(st.get('exit_utc'))
        ls_, le = ts(lr['started_utc']), ts(lr['finished_utc'])
        check(f'c {fid}: launch record window lies inside the queue-log bracket (1 s resolution)',
              None not in (qs, qe, ls_, le) and qs <= ls_ and le <= qe + 1.0, [st, lr['started_utc'],
                                                                                 lr['finished_utc']])
        h = (d.get('phase_results_hours') or {}).get('cumulative_h')
        check(f'c {fid}: launch-wall sum equals phase_results hours.cumulative_h',
              h is not None and abs(h - s['launch_wall_h_sum']) < 1e-9, [h, s['launch_wall_h_sum']])
        h_eval = (((res_t5.get('per_launch') or {}).get(fam['eval_key']) or {}).get('hours') or {}).get('cumulative_h')
        check(f'c {fid}: equals t5fill_eval resources.per_launch.{fam["eval_key"]}.hours.cumulative_h',
              h_eval is not None and abs(h_eval - s['launch_wall_h_sum']) < 1e-12, [h_eval, s['launch_wall_h_sum']])
        es = exit_settled(d['evals'])
        check(f'c {fid}: every evaluation settled to K=300 (depth settled, cycles_run 300)',
              es['n_settled'] == len(d['evals']) == es['n_cycles_run_300'] and es['n_exit'] == 0, es)
        # launch manifest: launch record and evaluation records hashed at launch time
        man_path = f"{fam['root']}/launches/launch_001_manifest_sha256.json"
        man = read_json(man_path)
        rel = lambda p: os.path.relpath(os.path.join(REPO, p), os.path.join(REPO, fam['root']))  # noqa: E731
        ok_l = man.get(rel(lr['launch_record'])) == lr['launch_record_sha256']
        ok_e = all(man.get(rel(e['evaluation_record'])) == e['evaluation_record_sha256'] for e in d['evals'])
        check(f'c {fid}: launch record and evaluation records equal the launch manifest sha256', ok_l and ok_e,
              [ok_l, ok_e])
        out[fid] = {'queue_step': st, 'queue_bracket_h': st.get('bracket_s', 0) / 3600.0,
                    'launch_record_wall_h': s['launch_wall_h_sum'], 'phase_results_cumulative_h': h,
                    't5fill_eval_cumulative_h': h_eval, 'launch_manifest': man_path,
                    'launch_manifest_sha256': READS[man_path]['sha256'],
                    'evaluations': [{k: e[k] for k in ('eval_dir', 'evaluation_record_sha256', 'label', 'status',
                                                       'cycles_run', 'depth', 'child_process_s', 'child_wall_h',
                                                       'child_started_utc', 'flex_price_multiplier', 'concurrency')}
                                    for e in d['evals']]}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# v1 reproduction comparison
# ---------------------------------------------------------------------------------------------------------------------
ALLOWED_V1_DIFFS = {'$/git_head', '$/started_utc', '$/finished_utc'}


def compare_v1_repro(repro_dir):
    repro_json = os.path.join(repro_dir, 'ms_accounting.json')
    with open(repro_json, 'rb') as fh:
        raw = fh.read()
    b = json.loads(raw)
    a = raw_json(V1_OUT)
    diffs = []

    def walk(x, y, p):
        if type(x) is not type(y):
            diffs.append({'path': p, 'kind': 'type'})
            return
        if isinstance(x, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    diffs.append({'path': f'{p}/{k}', 'kind': 'missing', 'in_v1': k in x, 'in_repro': k in y})
                else:
                    walk(x[k], y[k], f'{p}/{k}')
        elif isinstance(x, list):
            if len(x) != len(y):
                diffs.append({'path': p, 'kind': 'len', 'v1': len(x), 'repro': len(y)})
                return
            for i, (u, w) in enumerate(zip(x, y)):
                walk(u, w, f'{p}[{i}]')
        elif x != y:
            diffs.append({'path': p, 'kind': 'value', 'v1': x, 'repro': y})
    walk(a, b, '$')
    logs = {}
    base = repro_dir.rstrip('/')
    for suffix in ('_stdout.log', '_stderr.log'):
        p = base + suffix
        if os.path.exists(p):
            with open(p, 'rb') as fh:
                data = fh.read()
            logs[suffix] = {'path': p, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    with open(os.path.join(REPO, V1_STDOUT), 'rb') as fh:
        v1_stdout = fh.read()
    stdout_equal = logs.get('_stdout.log', {}).get('sha256') == hashlib.sha256(v1_stdout).hexdigest()
    paths = {d['path'] for d in diffs}
    res = {'schema': 'p515_s56_ms_accounting_v1_reproduction_v1',
           'v1_committed': V1_OUT, 'v1_committed_sha256': v1.sha256_file(V1_OUT),
           'v1_manifest': V1_MANIFEST, 'v1_manifest_sha256': v1.sha256_file(V1_MANIFEST),
           'v1_manifest_lists_v1_output_sha256': raw_json(V1_MANIFEST)['files'][V1_OUT]['sha256'],
           'v1_script': V1_SCRIPT, 'v1_script_sha256': v1.sha256_file(V1_SCRIPT),
           'v1_script_sha256_in_v1_manifest': raw_json(V1_MANIFEST)['files'][V1_SCRIPT]['sha256'],
           'repro_dir': repro_dir, 'repro_json_sha256': hashlib.sha256(raw).hexdigest(), 'repro_json_bytes': len(raw),
           'repro_logs': logs, 'repro_stdout_equals_v1_stdout_log': stdout_equal,
           'n_differences': len(diffs), 'differences': diffs, 'allowed_differences': sorted(ALLOWED_V1_DIFFS),
           'reproduces': paths <= ALLOWED_V1_DIFFS and stdout_equal,
           'command': f'python -u {V1_SCRIPT} --out {repro_dir} > {base}_stdout.log 2> {base}_stderr.log'}
    check('v1 repro: committed v1 output sha256 equals the v1 manifest',
          res['v1_committed_sha256'] == res['v1_manifest_lists_v1_output_sha256'])
    check('v1 repro: v1 script unchanged since the v1 manifest',
          res['v1_script_sha256'] == res['v1_script_sha256_in_v1_manifest'])
    check('v1 repro: regenerated v1 differs from the committed v1 only in git_head / started_utc / finished_utc',
          paths <= ALLOWED_V1_DIFFS, sorted(paths - ALLOWED_V1_DIFFS)[:20])
    check('v1 repro: regenerated stdout equals the committed v1 stdout log byte for byte', stdout_equal)
    check('v1 repro: regenerated stderr empty', logs.get('_stderr.log', {}).get('bytes') == 0)
    return res


# ---------------------------------------------------------------------------------------------------------------------
def main_out(out_dir, repro_dir):
    if os.path.exists(os.path.join(REPO, out_dir)):
        print(f'REFUSED: {out_dir} exists', file=sys.stderr)
        return 2
    if not repro_dir or not os.path.isfile(os.path.join(repro_dir, 'ms_accounting.json')):
        print('REFUSED: --v1-repro must name a directory holding a regenerated ms_accounting.json', file=sys.stderr)
        return 2
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    v1_out = read_json(V1_OUT)

    # ---- block (a): v1's families, v1's functions, v1's loop
    fam_data = {}
    for fam in v1.FAMILIES:
        fam_data[fam['id']] = (v1.family_launcher(fam) if fam['kind'] == 'launcher' else
                               v1.family_phase_or_pilot(fam))
        for x in fam_data[fam['id']]['launches']:
            x['family'] = fam['id']
        for e in fam_data[fam['id']]['evals']:
            e['family'] = fam['id']
    a_all = [e for f in fam_data.values() for e in f['evals']]
    v1.add_concurrency(a_all)
    summaries = {fam['id']: dict(label=fam['label'], root=fam['root'], kind=fam['kind'],
                                 **v1.summarize_family(fam, fam_data[fam['id']])) for fam in v1.FAMILIES}
    for fam in v1.FAMILIES:
        fid = fam['id']
        check(f'a {fid}: recomputed summary equals committed v1 summary (canonical JSON)',
              canon(summaries[fid]) == canon(v1_out['summaries'][fid]))
        same_l = [x['launch_record_sha256'] for x in fam_data[fid]['launches']] == \
                 [x['launch_record_sha256'] for x in v1_out['families'][fid]['launches']]
        same_e = [e['evaluation_record_sha256'] for e in fam_data[fid]['evals']] == \
                 [e['evaluation_record_sha256'] for e in v1_out['families'][fid]['evals']]
        check(f'a {fid}: launch and evaluation record sha256 equal v1', same_l and same_e, [same_l, same_e])
    a_rows = block_rows(v1.MS_FAMILIES, fam_data, summaries)
    a_tot = block_totals(a_rows)
    v1t = v1_out['item9_totals']
    check('a: totals equal v1 item9_totals bitwise (launches, evaluations, launch-h, child-h)',
          (a_tot['n_launches'], a_tot['n_evaluations_run']) == (v1t['n_launches'], v1t['n_evaluations_run']) and
          v1.item9_totals(summaries)['launch_wall_h_sum'] == v1t['launch_wall_h_sum'] and
          v1.item9_totals(summaries)['child_h_sum'] == v1t['child_h_sum'],
          [a_tot, {k: v1t[k] for k in ('n_launches', 'n_evaluations_run', 'launch_wall_h_sum', 'child_h_sum')}])
    check('a: 30 launches, 110 evaluations, 44 exit / 66 settled',
          (a_tot['n_launches'], a_tot['n_evaluations_run'], a_tot['n_exit'], a_tot['n_settled']) == (30, 110, 44, 66),
          a_tot)
    check('a: settled count equals the cycles_run == 300 count', a_tot['n_settled'] == a_tot['n_cycles_run_300'])
    a_tot['launch_wall_h_sum_v1_item9'] = v1t['launch_wall_h_sum']
    a_tot['child_h_sum_v1_item9'] = v1t['child_h_sum']
    outside_rows = block_rows([f['id'] for f in v1.FAMILIES if f['id'] not in v1.MS_FAMILIES], fam_data, summaries)

    # ---- block (c)
    for fam in C_FAMILIES:
        fam_data[fam['id']] = v1.family_phase_or_pilot(fam)
        for x in fam_data[fam['id']]['launches']:
            x['family'] = fam['id']
        for e in fam_data[fam['id']]['evals']:
            e['family'] = fam['id']
    conc_before = {e['eval_dir']: canon(e['concurrency']) for e in a_all}
    c_all = [e for fam in C_FAMILIES for e in fam_data[fam['id']]['evals']]
    v1.add_concurrency(a_all + c_all)
    check('c: adding block (c) children leaves every block (a) concurrency value unchanged',
          all(conc_before[e['eval_dir']] == canon(e['concurrency']) for e in a_all))
    for fam in C_FAMILIES:
        summaries[fam['id']] = dict(label=fam['label'], root=fam['root'], kind=fam['kind'],
                                    **v1.summarize_family(fam, fam_data[fam['id']]))
    c_rows = block_rows([f['id'] for f in C_FAMILIES], fam_data, summaries)
    c_tot = block_totals(c_rows)
    check('c: 2 launches, 4 evaluations, 0 exit / 4 settled',
          (c_tot['n_launches'], c_tot['n_evaluations_run'], c_tot['n_exit'], c_tot['n_settled']) == (2, 4, 0, 4),
          c_tot)
    queue = parse_queue_log()
    c_detail = block_c_checks(fam_data, summaries, queue)
    q0 = (queue['steps'].get('_queue') or {}).get('start_utc')
    q_end = (queue['complete'] or {}).get('utc')
    c_tot['queue_span_h'] = (ts(q_end) - ts(q0)) / 3600.0 if q0 and q_end else None
    c_tot['queue_bracket_h_sum'] = sum(c_detail[f['id']]['queue_bracket_h'] for f in C_FAMILIES)

    # ---- block (b): scoped searches
    known_dirs = {}
    for fid, d in fam_data.items():
        cls = ('a' if fid in v1.MS_FAMILIES else ('c' if fid in [f['id'] for f in C_FAMILIES]
                                                    else 'v1_outside_ms_total'))
        for e in d['evals']:
            known_dirs[e['eval_dir']] = f'known_{cls}'
    known_launches = {x['launch_record'] for d in fam_data.values() for x in d['launches']}
    w2_start = min(e['child_start_ts'] for e in a_all if e['family'] in v1.MS_FAMILIES)
    w1_start = ts(v1_out['started_utc'])
    w1_end = ts(q0)
    windows = {'W2': {'from_utc': v1.iso(w2_start), 'to_utc': v1_out['started_utc'],
                      'meaning': 'first child start of block (a) -> v1 record snapshot (v1 run start)'},
               'W1': {'from_utc': v1_out['started_utc'], 'to_utc': v1.iso(w1_end),
                      'meaning': 'v1 record snapshot -> Table 5 completion queue start'}}
    s_eval, wd_ref = scan_eval_records(known_dirs, w2_start, w1_start, w1_end)
    s_launch = scan_launch_records(known_launches, w2_start, w1_end)
    s_p56a = scan_p56a(wd_ref)
    s_git = scan_git_additions()
    s_mtime = scan_mtime(w1_start, f'{S56}/ms_accounting_v2')
    git_added = [p for v in s_git['added_by_commit'].values() for p in v]
    git_unknown = [p for p in git_added if not any(p.startswith(f['root'] + '/') for f in C_FAMILIES)
                   and not any(p.startswith(fa['root'] + '/') for fa in v1.FAMILIES)]
    check('b: no evaluation record with a child process in W2 or W1 outside the known families',
          not s_eval['candidates_with_child_process_in_W2_or_W1_not_in_known_families'],
          s_eval['candidates_with_child_process_in_W2_or_W1_not_in_known_families'][:20])
    check('b: no launch record in W2/W1 outside the known families lists a real child process',
          not s_launch['launch_record_candidates_with_real_child'],
          s_launch['launch_record_candidates_with_real_child'][:20])
    check('b: no launcher record starts in W2/W1 outside the known families',
          not s_launch['launcher_candidates_in_window'], s_launch['launcher_candidates_in_window'][:20])
    check('b: every record added to data/ by git since ee5cf065 belongs to block (c) or a v1 family',
          not git_unknown, git_unknown[:20])
    allowed_mtime_roots = {f'{S56}/{n}' for n in ('t5fill_1x_v1', 't5fill_2x_v1', 't5fill_tests_v1')}
    allowed_mtime_roots |= {f'{P56A}/{n}' for n in os.listdir(os.path.join(REPO, P56A)) if 's56t5fill' in n}
    extra_mtime = {k: v for k, v in s_mtime['record_or_ipopt_log_files_by_root'].items()
                   if k not in allowed_mtime_roots}
    check('b: every record or IPOPT log file modified after the v1 snapshot lies under the T5 roots or their tests '
          '(filesystem mtime)', not extra_mtime, extra_mtime)
    w1_unref = [r for r in s_p56a['s56_unreferenced'] if r['newest_file_mtime_utc'] and
                ts(r['newest_file_mtime_utc']) >= w1_start]
    check('b: no unreferenced S56 P56A working directory has a file newer than the v1 snapshot', not w1_unref, w1_unref)
    b_tot = {'n_launches': 0, 'n_evaluations_run': 0, 'n_exit': 0, 'n_settled': 0, 'n_cycles_run_300': 0,
             'launch_wall_h_sum': 0.0, 'child_h_sum': 0.0}

    totals = {k: a_tot[k] + b_tot[k] + c_tot[k] for k in b_tot}

    gv = v1.GUARD.verify(0)
    check('guard: zero solves (v1 SolveProfileGuard(permitted=()), installed at v1 import)', not gv, gv)
    check('pickle: zero loads', v1.PICKLE_COUNTS == {'load': 0, 'loads': 0}, v1.PICKLE_COUNTS)
    prod = sorted(m for m in sys.modules if m.split('.')[0] in (
        'shared_resources_planning', 'network', 'network_data', 'model_construction_helpers', 'uncoordinated_benchmark',
        'p515_s44_campaign_harness', 'p515_s56_search_driver', 'p515_s56_search_policy', 'p515_s56_fixed_plan'))
    check('no production / harness module imported', not prod, prod)

    scope = scope_of_v1(v1_out, fam_data)
    repro = compare_v1_repro(repro_dir)
    for e in a_all + c_all:
        e.pop('working_dir_ids', None)
    out = {
        'schema': 'p515_s56_ms_accounting_v2', 'script': SCRIPT_REL, 'script_sha256': v1.sha256_file(SCRIPT_REL),
        'v1_script': V1_SCRIPT, 'v1_script_sha256': v1.sha256_file(V1_SCRIPT),
        'git_head': v1.git_head(), 'interpreter': sys.executable, 'started_utc': started,
        'formulas': {
            'runs': 'n_launches: number of launch records (phase/pilot launches/launch_NNN.json; launcher *_launcher.json)',
            'evaluations': 'n_evaluations_run: evaluation records listed by those launch records / launcher globs',
            'exit': "depth == 'exit' (v1 depth rule)",
            'settled': "depth in ('settled', 'settled_K'); cross-check cycles_run == 300",
            'launch_wall_h_sum': 'sum of launch-record wall_s / 3600 (= manuscript "computing time")',
            'child_h_sum': 'sum of evaluation_record.wall_time_s.child_process_s / 3600',
            'concurrency': v1_out['formulas']['concurrency'],
            'totals': '(a) + (b) + (c), each key summed',
            'queue_bracket_h': 'queue-log "launch 001 exit" minus "launch 001 start" (1 s resolution), per step',
            'queue_span_h': 'queue-log "queue complete" minus "queue start"'},
        'scope_of_v1': scope,
        'windows': windows,
        'blocks': {
            'a': {'definition': 'v1 MS_FAMILIES, recomputed with v1 functions, checked equal to committed v1',
                  'v1_output': V1_OUT, 'v1_output_sha256': READS[V1_OUT]['sha256'], 'families': a_rows,
                  'totals': a_tot},
            'b': {'definition': 'solve work with a record in W1 (or in W2 outside the v1 families), not in (a) or (c)',
                  'result': 'empty: no such work found in the searched scope', 'families': {}, 'totals': b_tot,
                  'searches': {'evaluation_records': s_eval, 'launch_records': s_launch, 'p56a_working_dirs': s_p56a,
                               'git_additions_since_v1_commit': s_git, 'filesystem_mtime_after_v1_snapshot': s_mtime}},
            'c': {'definition': 'Table 5 completion roots t5fill_1x_v1 and t5fill_2x_v1 (author order 2026-12-09)',
                  'families': c_rows, 'totals': c_tot, 'detail': c_detail, 'queue_log': queue},
        },
        'totals_a_b_c': totals,
        'v1_computed_outside_ms_total': {'families': outside_rows, 'totals': block_totals(outside_rows)},
        'v1_reproduction': {'file': 'v1_reproduction_comparison.json', 'reproduces': repro['reproduces']},
        'reads': READS, 'checks': CHECKS, 'n_checks': len(CHECKS), 'n_checks_ok': sum(c['ok'] for c in CHECKS),
        'all_checks_ok': all(c['ok'] for c in CHECKS),
        'guard': {'counts': v1.GUARD.counts, 'verify_0': gv}, 'pickle_counts': v1.PICKLE_COUNTS,
        'solve_claim': 'zero solves: v1 SolveProfileGuard(permitted=()) installed at v1 import, before any other '
                       'repository import, verify(0); pickle load/loads blocked; no production module imported',
    }
    out['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    text = gate_result_io.dumps(out, indent=1, sort_keys=False)  # refuses (raises) before anything is written
    text_r = gate_result_io.dumps(repro, indent=1, sort_keys=False)
    os.makedirs(os.path.join(REPO, out_dir))
    with open(os.path.join(REPO, out_dir, 'ms_accounting_v2.json'), 'x', encoding='utf-8') as fh:
        fh.write(text)
    with open(os.path.join(REPO, out_dir, 'v1_reproduction_comparison.json'), 'x', encoding='utf-8') as fh:
        fh.write(text_r)
    print(json.dumps({'n_checks': out['n_checks'], 'n_checks_ok': out['n_checks_ok'],
                      'failed': [c['check'] for c in CHECKS if not c['ok']]}, indent=1))
    for name, tot in (('a', a_tot), ('b', b_tot), ('c', c_tot), ('a+b+c', totals)):
        print(name, tot['n_launches'], tot['n_evaluations_run'], f"{tot['n_exit']}/{tot['n_settled']}",
              round(tot['launch_wall_h_sum'], 3), round(tot['child_h_sum'], 3))
    print('v1 reproduces:', repro['reproduces'])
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
            files[rel] = {'sha256': v1.sha256_file(rel), 'bytes': os.path.getsize(os.path.join(REPO, rel))}
    for extra in (f'{out_dir}_stdout.log', f'{out_dir}_stderr.log', SCRIPT_REL, V1_SCRIPT):
        if os.path.exists(os.path.join(REPO, extra)):
            files[extra] = {'sha256': v1.sha256_file(extra), 'bytes': os.path.getsize(os.path.join(REPO, extra))}
    doc = {'schema': 'p515_s56_ms_accounting_v2_manifest_v1', 'utc': datetime.datetime.now(
        datetime.timezone.utc).isoformat(), 'git_head': v1.git_head(), 'files': files,
           'guard': {'counts': v1.GUARD.counts, 'verify_0': v1.GUARD.verify(0)}}
    with open(os.path.join(REPO, man), 'x', encoding='utf-8') as fh:
        gate_result_io.dump(doc, fh, indent=1)
    print(json.dumps({'manifest': man, 'n_files': len(files)}))
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out')
    g.add_argument('--manifest')
    ap.add_argument('--v1-repro', help='directory holding a regenerated v1 ms_accounting.json (scratch)')
    a = ap.parse_args()
    os.chdir(REPO)
    sys.exit(main_out(a.out, a.v1_repro) if a.out else main_manifest(a.manifest))
