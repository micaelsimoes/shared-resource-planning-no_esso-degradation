"""P5.15 S56 step 4 CALIBRATION RE-RUN, spec v5 (TASKS order 6g): ZERO-SOLVE tests of the launcher's per-instance root
check, B-after-A sequencing, --check semantics, and of spec v5 against v4.

This process never solves (SolveProfileGuard(permitted=()) installed before any project import, verified at 0); its
subprocesses are the launcher's read-only --check and the evaluator's --dry-run-step4 (zero-solve, their own guards).
Every output goes under --out-dir (NEW; inside step4_calib_v2/, the run's own main dir) or a scratch dir; the real v5
campaign roots and launcher records are never created (W12 checks). Synthetic files (records, draft specs, roots,
name-scan trees) carry none of the three v5-tagged identifiers (W13 checks; the 6f lesson); `step4_calib_v2` (the main
dir, also an identifier) appears only inside the main dir, which every scan excludes as the run's own.

  W1  spec v5: version 5; predecessor v4 cd6e4c52 (file sha256 matches); the v4 -> v5 key-path diff, recomputed here,
      lies only in identifiers / roots / names / pins / predecessor; caps 140/320, instances, decision rule, C9
      recorded_only, required quantities, predictions, stops (projection 4.5 h, sigterm), prefix gate byte-equal to v4;
      roots tag v5 under step4_calib_v2/; no v4-tagged identifier left; the build diff file equals the recomputed diff
  W2  real tree: `--check` on v5 exits 0; A launchable, B launchable_after_A; every required quantity held; root check
      scope = the instance; tracked_artefacts / file_names / main_dir_not_a_predecessor pass
  W3  A refused when A's root exists (prelaunch and check_report; refusal names root_absent:A)
  W4  B passes the root check with A's root present and A's record ok (collision_scan(spec, 'B'), b_after_a run and
      check modes, check_report: A recorded_ok, B launchable)
  W5  B refused with A's root present and A's record ABSENT, or present and NOT ok (7 variants), in --run mode and in
      --check mode; record_ok == the queue's calib_record_ok (its Python, extracted from s56_overnight_queue.sh) on
      every synthetic record
  W6  B refused when B's root exists
  W7  the collision scan excludes the run's own main dir (tree and names; a sibling dir is flagged), and the root check
      never looks at a sibling instance's root
  W8  the v4 behaviour (a) reproduced: on the real tree (read only) v4 fails tracked_artefacts + file_names naming the
      6f tests-v1 files while v5 passes; and on a COPY (a scratch git repo holding copies of the two committed tests-v1
      files and a stub of the same name) v4 fails both checks and v5 passes
  W9  end-to-end `--check` subprocess on synthetic DRAFT copies of v5 (own synthetic main dir, neutral identifiers) in
      four states: before A (exit 0; A launchable, B launchable_after_A), after A ok (exit 0; A recorded_ok, B
      launchable), A root without record (exit 2), A record not ok (exit 2)
  W10 run() wiring: run() calls b_after_a(spec, 'run'); prelaunch passes the instance to collision_scan
  W11 the evaluator's --dry-run-step4 under v5 equals the committed v4 frozen-test dry run (instances, predictions,
      verdict; the key 'spec_version' excluded, declared in advance), i.e. reproduces step 4 as v4 did
  W12 the real v5 roots and records absent before and after; step4_calib_v1/ unchanged
  W13 no synthetic file carries a v5-tagged identifier
Usage: NLP_SOLVER_PATH=/usr/local/bin/ipopt <canonical python> -u p515_s56_step4_calib_v5_tests.py --spec S --out-dir D
       --scratch-dir X
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 calibration v5 tests (zero-solve)').install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
import uuid  # noqa: E402
from copy import deepcopy  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_step4_calib as C  # noqa: E402
import p515_s56_step4_calib_spec_v5_derive as DV  # noqa: E402

PY = sys.executable
RES = os.path.join('data', 'SRP1', 'Results', 'P515S56')
MAIN = os.path.join(RES, 'step4_calib_v2')
V4 = os.path.join(MAIN, 'frozen_step4_calib_spec_v4_cd6e4c52.json')
V3_DIR = os.path.join(RES, 'step4_calib_v1')
V4_DRYRUN = os.path.join(MAIN, 'build_v4', 'tests_frozen', 'dryrun_step4_v4.json')
QUEUE = 's56_overnight_queue.sh'
TESTS_V1 = os.path.join(RES, 'fixed_plan_tests_v1')
TESTS_V1_COMMITTED = ('fixed_plan_tests.json', 'manifest_sha256.json')
V5_IDS = ('s56s4calib_v5_calib_A', 's56s4calib_v5_calib_B', 'frozen_step4_calib_spec_v5_')
CHECKS = {}
DETAIL = {}
SYNTHETIC = []   # every synthetic file / dir written (W13)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} [S56 calib v5 tests] {msg}', flush=True)


def check(name, ok, detail=None):
    CHECKS[name] = bool(ok)
    if detail is not None:
        DETAIL[name] = detail
    _log(f'{"PASS" if ok else "FAIL"} {name}' + (f' -- {str(detail)[:400]}' if detail is not None and not ok else ''))


def write_synthetic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'x', encoding='utf-8') as handle:
        if isinstance(obj, str):
            handle.write(obj)
        else:
            json.dump(obj, handle, indent=1, sort_keys=True)
    SYNTHETIC.append(path)
    return path


def mkdir_synthetic(path):
    os.makedirs(path)
    SYNTHETIC.append(path)
    return path


def tree_state(top):
    out = {}
    for dirpath, _d, files in os.walk(top):
        for f in files:
            p = os.path.join(dirpath, f)
            st = os.stat(p)
            out[p] = [st.st_size, st.st_mtime_ns]
    return out


# ---- synthetic launcher records ---------------------------------------------------------------------------------------
def ok_record():
    """The fields `record_ok` / calib_record_ok read, with the values of a successful run (synthetic; neutral)."""
    return {'schema': 'p515_s56_step4_calib_launcher_v1', 'synthetic_test_record': True, 'error': None,
            'result_summary': {'all_exit_0': True, 'reached_cap': True}, 'prefix_gate_post_run': {'held': True},
            'monitor': {'stop_fired': None}, 'guard': {'verify_failures': []}, 'sigterm': {'n_received': 0}}


def not_ok_variants():
    out = {}
    r = ok_record(); r['error'] = {'error': 'Terminated: synthetic'}; out['error'] = r
    r = ok_record(); r['result_summary']['all_exit_0'] = False; out['exit_not_0'] = r
    r = ok_record(); r['result_summary']['reached_cap'] = False; out['cap_not_reached'] = r
    r = ok_record(); r['prefix_gate_post_run']['held'] = False; out['prefix_not_held'] = r
    r = ok_record(); r['monitor']['stop_fired'] = {'reason': 'synthetic'}; out['stop_fired'] = r
    r = ok_record(); r['guard']['verify_failures'] = ['synthetic']; out['guard_failure'] = r
    r = ok_record(); r['sigterm']['n_received'] = 1; out['sigterm'] = r
    out['refusal_record'] = {'schema': 'p515_s56_step4_calib_launcher_v1', 'synthetic_test_record': True,
                             'refusals': ['synthetic'], 'error': None, 'guard': {'verify_failures': []},
                             'sigterm': {'n_received': 0}}
    return out


def queue_record_ok_snippet():
    """The Python of calib_record_ok in s56_overnight_queue.sh, verbatim."""
    text = open(QUEUE, encoding='utf-8').read()
    m = re.search(r"calib_record_ok\(\) \{.*?\"\$PY\" -c '(.*?)' \"\$1\"", text, re.S)
    if not m:
        raise RuntimeError('calib_record_ok snippet not found in the queue')
    return m.group(1)


def queue_record_ok(snippet, path):
    out = subprocess.run([PY, '-c', snippet, path], capture_output=True, text=True)
    return out.stdout.strip() == '1'


# ---- spec copies -------------------------------------------------------------------------------------------------------
def with_roots(spec, a_root, b_root):
    s = deepcopy(spec)
    s['roots']['campaign_roots']['calib'] = {'A': a_root, 'B': b_root}
    return s


def set_calib_dir(path):
    C.CALIB_DIR = path


# ======================================================================================================================
def w1_spec(spec, spec_path, v4):
    check('W1.version_5', spec['version'] == 5)
    check('W1.predecessor_v4_cd6e4c52', spec['predecessor']['path'] == V4
          and spec['predecessor']['sha256'] == _sha(V4) and _sha(V4).startswith('cd6e4c52'))
    code_pins = [d for d, p in DV.pins(spec) if p.endswith('.py')]
    rows, bad = DV.diff(v4, spec, code_pins)
    outside_why = sorted(r['path'] for r in rows if not r['path'].startswith('why_v5.'))
    DETAIL['W1.changed_paths_outside_why_v5'] = outside_why
    DETAIL['W1.n_changed_paths'] = len(rows)
    check('W1.diff_only_allowed_categories', not bad, bad)
    expect = {'version', 'predecessor.path', 'predecessor.sha256', 'predecessor.relation', 'roots.root_tag',
              'roots.campaign_roots.calib.A', 'roots.campaign_roots.calib.B',
              'i_arms_instances_cap.runs.0.campaign_root', 'i_arms_instances_cap.runs.1.campaign_root',
              'collision_scan.identifiers.0', 'collision_scan.identifiers.1', 'collision_scan.identifiers.3'}
    pin_changes = {r['path'] for r in rows if r['category'] == 'pins'}
    check('W1.changed_paths_outside_why_v5_as_expected', set(outside_why) - pin_changes == expect,
          sorted(set(outside_why) ^ expect))
    DETAIL['W1.pins_changed'] = sorted(pin_changes)
    for k in ('cap', 'decision_rule', 'vi_predictions', 'stops', 'prefix_gate', 'captures', 'objective_convention',
              'ii_central_and_allowance', 'iii_tail_depth_only', 'solves', 'stop_key', 'v_multiplier_capture',
              'failure_policy', 'not_permitted', 'stage', 'authority', 'evaluation', 'nl_identity_check', 'why_v4',
              'i_arms_instances_cap.instances', 'i_arms_instances_cap.arms', 'i_arms_instances_cap.configuration',
              'i_arms_instances_cap.cap', 'collision_scan.name_scan_root', 'collision_scan.predecessor_main_dirs',
              'collision_scan.searched', 'roots.main_dir'):
        a, b = v4, spec
        for part in k.split('.'):
            a, b = a[part], b[part]
        check(f'W1.byte_equal_v4:{k}', json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True))
    check('W1.caps_140_320', spec['cap']['calib'] == {'A': 140, 'B': 320})
    check('W1.c9_recorded_only', spec['decision_rule']['c9']['comparison']['kind'] == 'recorded_only')
    check('W1.projection_4.5h_cycle_20', spec['stops']['projection']['limit_h'] == 4.5
          and spec['stops']['projection']['at_cycle'] == 20 and spec['stops']['projection']['instances'] == ['B'],
          spec['stops']['projection'])
    roots = spec['roots']
    check('W1.roots_v5', roots['main_dir'] == MAIN and roots['root_tag'] == 'v5'
          and all(r == os.path.join(REPO, MAIN, f'campaign_s56s4calib_v5_calib_{i}')
                  for i, r in roots['campaign_roots']['calib'].items())
          and all(r['campaign_root'] == roots['campaign_roots']['calib'][r['instance']]
                  for r in spec['i_arms_instances_cap']['runs']))
    check('W1.identifiers_v5', spec['collision_scan']['identifiers'] == ['s56s4calib_v5_calib_A',
                                                                       's56s4calib_v5_calib_B', 'step4_calib_v2',
                                                                       'frozen_step4_calib_spec_v5_'])
    check('W1.derivation_script_v5', spec['why_v5']['derivation_script'] == 'p515_s56_step4_calib_spec_v5_derive.py')
    dfiles = [f for f in os.listdir(os.path.join(MAIN, 'build_v5'))
              if f.startswith('spec_diff_v4_to_v5_') and _sha(spec_path).startswith(f.split('_')[-1].split('.')[0])]
    if dfiles:
        d = _load(os.path.join(MAIN, 'build_v5', dfiles[0]))
        check('W1.build_diff_equals_recomputed', sorted(r['path'] for r in d['changed']) == sorted(r['path'] for r in rows)
              and d['outside_allowed_categories'] == [] and d['to']['sha256'] == _sha(spec_path))
    else:
        check('W1.build_diff_present', False, os.listdir(os.path.join(MAIN, 'build_v5')))


def w2_real_check(spec_path, out_dir, env):
    so, se = os.path.join(out_dir, 'w2_check_stdout.log'), os.path.join(out_dir, 'w2_check_stderr.log')
    with open(so, 'w') as o, open(se, 'w') as e:
        rc = subprocess.run([PY, '-u', 'p515_s56_step4_calib.py', '--check', '--spec', spec_path], cwd=REPO, env=env,
                            stdout=o, stderr=e).returncode
    lines = [x for x in open(so).read().splitlines() if ' --check ' in x]
    payload = json.loads(lines[-1].split(': ', 1)[1].rsplit('; guard', 1)[0]) if lines else {}
    DETAIL['W2.payload'] = payload
    check('W2.check_exit_0', rc == 0, rc)
    A, B = payload.get('A', {}), payload.get('B', {})
    check('W2.A_launchable', A.get('status') == 'launchable' and not A.get('refusals'), A.get('refusals'))
    check('W2.B_launchable_after_A', B.get('status') == 'launchable_after_A' and not B.get('refusals'),
          [B.get('status'), B.get('refusals')])
    check('W2.required_quantities_all_held', all(v.get('required_quantities') and all(v['required_quantities'].values())
                                                 for v in (A, B)))
    check('W2.root_scope_per_instance', A.get('collision_scan', {}).get('root_absent:A') is True
          and 'root_absent:B' not in A.get('collision_scan', {})
          and B.get('collision_scan', {}).get('root_absent:B') is True and 'root_absent:A' not in B.get('collision_scan', {}))
    check('W2.scans_pass', all(v.get('collision_scan', {}).get(k) is True for v in (A, B)
                               for k in ('tracked_artefacts', 'file_names', 'main_dir_not_a_predecessor')))


def w3_to_w7(spec, syn):
    a_root, b_root = os.path.join(syn, 'root_inst_A'), os.path.join(syn, 'root_inst_B')
    recs = os.path.join(syn, 'records')
    os.makedirs(recs)
    SYNTHETIC.append(recs)
    s = with_roots(spec, a_root, b_root)
    # ---- W3: A refused when A's root exists
    mkdir_synthetic(a_root)
    set_calib_dir(recs)
    _c, r = C.prelaunch(s, 'A')
    check('W3.A_refused_root_absent_A', any('check root_absent:A failed' in x for x in r), r)
    rep = C.check_report(s)
    check('W3.check_report_A_refused', rep['A']['status'] == 'refused'
          and any('root_absent:A' in x for x in rep['A']['refusals']), rep['A'])
    # ---- W5 (record absent, A root present): B refused in both modes
    st, why = C.b_after_a(s, 'run')
    check('W5.absent.run_refused', why is not None and 'no A launcher record' in why, [st, why])
    st, why = C.b_after_a(s, 'check')
    check('W5.absent.check_refused_A_root_present', why is not None and st['a_root_exists'] is True, [st, why])
    check('W5.absent.check_report_B_refused', rep['B']['status'] == 'refused', rep['B'])
    # ---- W7 (part): B's root check ignores A's existing root
    cs, r = C.collision_scan(s, 'B')
    check('W4.B_root_check_passes_with_A_root_present', cs.get('root_absent:B') is True and 'root_absent:A' not in cs
          and not any('root_absent' in x for x in r), [cs.get('root_absent_scope'), r])
    cs_all, r_all = C.collision_scan(s)
    check('W7.no_instance_checks_every_root_as_v4', any('root_absent:A failed' in x for x in r_all)
          and cs_all.get('root_absent_scope') == ['A', 'B'], r_all)
    # ---- W4: A record ok -> B passes
    snippet = queue_record_ok_snippet()
    rp = os.path.join(recs, f"{spec['roots']['root_tag']}_calib_A_launcher.json")
    write_synthetic(rp, ok_record())
    check('W5.record_ok_equals_queue_calib_record_ok:ok', C.record_ok(_load(rp)) is True and queue_record_ok(snippet, rp))
    st, why = C.b_after_a(s, 'run')
    check('W4.run_mode_B_allowed_with_A_record_ok', why is None and st['a_record_ok'] is True and st['a_root_exists'],
          [st, why])
    st, why = C.b_after_a(s, 'check')
    check('W4.check_mode_B_allowed_with_A_record_ok', why is None, [st, why])
    rep = C.check_report(s)
    DETAIL['W4.check_report'] = rep
    check('W4.check_report_A_recorded_ok_B_launchable', rep['A']['status'] == 'recorded_ok' and not rep['A']['refusals']
          and rep['B']['status'] == 'launchable' and not rep['B']['refusals'], [rep['A'], rep['B'].get('refusals')])
    # ---- W6: B refused when B's root exists (A ok)
    mkdir_synthetic(b_root)
    _c, r = C.prelaunch(s, 'B')
    check('W6.B_refused_root_absent_B', any('check root_absent:B failed' in x for x in r)
          and not any('root_absent:A' in x for x in r), r)
    rep = C.check_report(s)
    check('W6.check_report_B_refused', rep['B']['status'] == 'refused', rep['B'].get('refusals'))
    os.rmdir(b_root)   # synthetic, created above by this test
    SYNTHETIC.remove(b_root)
    # ---- W5: A record not ok (each variant) -> B refused in both modes; record_ok == queue
    os.remove(rp)
    SYNTHETIC.remove(rp)
    for name, rec in not_ok_variants().items():
        vdir = os.path.join(syn, f'records_variant_{name}')
        vp = write_synthetic(os.path.join(vdir, f"{spec['roots']['root_tag']}_calib_A_launcher.json"), rec)
        set_calib_dir(vdir)
        st_r, why_r = C.b_after_a(s, 'run')
        st_c, why_c = C.b_after_a(s, 'check')
        q = queue_record_ok(snippet, vp)
        check(f'W5.not_ok.{name}.refused_run_and_check', why_r is not None and why_c is not None
              and st_r['a_record_ok'] is False, [why_r, why_c])
        check(f'W5.record_ok_equals_queue_calib_record_ok:{name}', C.record_ok(rec) is False and q is False, q)
        rep = C.check_report(s)
        check(f'W5.not_ok.{name}.check_report_A_recorded_not_ok_B_refused',
              rep['A']['status'] == 'recorded_not_ok' and rep['B']['status'] == 'refused', [rep['A'], rep['B']['status']])
    # ---- before A: no A root, no record -> B launchable_after_A (check) but refused (run)
    os.rmdir(a_root)
    SYNTHETIC.remove(a_root)
    set_calib_dir(recs)
    st, why = C.b_after_a(s, 'check')
    check('W5.before_A.check_mode_pending_not_refusal', why is None and 'launchable_after_A' in st['b'], [st, why])
    st, why = C.b_after_a(s, 'run')
    check('W5.before_A.run_mode_refused', why is not None, [st, why])


def w7_names(spec, syn):
    """The name scan excludes the run's own main dir (entry and subtree) but flags a sibling."""
    tok = 'zq6g' + uuid.uuid4().hex[:12]
    base = os.path.join(syn, 'namescan')
    own = os.path.join(base, 'own_main')
    write_synthetic(os.path.join(own, 'sub', f'{tok}_inside_own.txt'), 'synthetic')
    s = deepcopy(spec)
    s['roots']['main_dir'] = os.path.relpath(own, REPO)
    s['collision_scan']['identifiers'] = [tok]
    s['collision_scan']['name_scan_root'] = os.path.relpath(base, REPO)
    s['roots']['campaign_roots']['calib'] = {'A': os.path.join(syn, 'none_A'), 'B': os.path.join(syn, 'none_B')}
    cs, r = C.collision_scan(s, 'A')
    check('W7.own_main_dir_excluded_from_name_scan', cs['file_names'] is True and not r, r)
    write_synthetic(os.path.join(base, 'sibling', f'{tok}_outside_own.txt'), 'synthetic')
    cs, r = C.collision_scan(s, 'A')
    check('W7.sibling_flagged_by_name', cs['file_names'] is False
          and any('check file_names failed' in x and 'sibling' in x for x in r), r)
    DETAIL['W7.token'] = tok


def w8_v4_behaviour(spec, v4, scratch):
    # (i) real tree, read only
    c4, r4 = C.collision_scan(v4, 'A')
    c5, r5 = C.collision_scan(spec, 'A')
    hits = c4.get('tracked_artefacts_naming_an_identifier_outside_own') or []
    check('W8.real_tree.v4_fails_tracked_and_names', c4['tracked_artefacts'] is False and c4['file_names'] is False
          and sorted(hits) == sorted(os.path.join(TESTS_V1, f) for f in TESTS_V1_COMMITTED), [hits, r4])
    check('W8.real_tree.v5_passes', c5['tracked_artefacts'] is True and c5['file_names'] is True and not r5, r5)
    DETAIL['W8.real_tree.v4_refusals'] = r4
    # (ii) a COPY: a scratch git repo with copies of the two committed tests-v1 files and a stub of the same name
    repo = os.path.join(scratch, 'copy_repo')
    os.makedirs(repo)
    for f in TESTS_V1_COMMITTED:
        dst = os.path.join(repo, TESTS_V1, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(TESTS_V1, f), dst)
    stub = os.path.join(repo, TESTS_V1, 'f10', 'q1_all', 'calib', 'frozen_step4_calib_spec_v4_test.json')
    os.makedirs(os.path.dirname(stub))
    with open(stub, 'x') as handle:
        handle.write('{}')
    g = ['git', '-C', repo, '-c', 'user.name=t', '-c', 'user.email=t@invalid', '-c', 'commit.gpgsign=false']
    subprocess.run(g[:3] + ['init', '-q'], check=True)
    subprocess.run(g + ['add', '--', os.path.join(TESTS_V1, TESTS_V1_COMMITTED[0]),
                        os.path.join(TESTS_V1, TESTS_V1_COMMITTED[1])], check=True)
    subprocess.run(g + ['commit', '-q', '-m', 'copy'], check=True)
    out = {}
    saved = C.REPO
    try:
        C.REPO = repo
        for tag, sp in (('v4', v4), ('v5', spec)):
            s = deepcopy(sp)
            s['collision_scan']['name_scan_root'] = os.path.join(repo, RES)
            s['roots']['campaign_roots']['calib'] = {'A': os.path.join(repo, 'none_A'), 'B': os.path.join(repo, 'none_B')}
            cs, r = C.collision_scan(s, 'A')
            out[tag] = {'tracked_artefacts': cs['tracked_artefacts'], 'file_names': cs['file_names'], 'refusals': r}
    finally:
        C.REPO = saved
    DETAIL['W8.copy'] = out
    check('W8.copy.v4_fails_tracked_and_names', out['v4']['tracked_artefacts'] is False
          and out['v4']['file_names'] is False, out['v4'])
    check('W8.copy.v5_passes', out['v5']['tracked_artefacts'] is True and out['v5']['file_names'] is True
          and not out['v5']['refusals'], out['v5'])


def scrub(obj, tok):
    """Replace the three v5-tagged identifiers in every string of a spec copy by neutral tokens (W13)."""
    text = json.dumps(obj)
    for i, x in enumerate(V5_IDS):
        text = text.replace(x, f'{tok}_id{i}_')
    return json.loads(text)


def w9_end_to_end(spec, syn, env, out_dir):
    tok = 'zq6g' + uuid.uuid4().hex[:12]
    states = {'before_A': (False, None, 0, {'A': 'launchable', 'B': 'launchable_after_A'}),
              'after_A_ok': (True, 'ok', 0, {'A': 'recorded_ok', 'B': 'launchable'}),
              'A_root_without_record': (True, None, 2, {'A': 'refused', 'B': 'refused'}),
              'A_record_not_ok': (True, 'not_ok', 2, {'A': 'recorded_not_ok', 'B': 'refused'})}
    res = {}
    for name, (a_root_exists, rec_kind, want_rc, want_status) in states.items():
        main = os.path.join(syn, f'e2e_{name}')
        mkdir_synthetic(main)
        d = scrub(spec, tok)
        d['roots']['main_dir'] = os.path.relpath(main, REPO)
        d['collision_scan']['identifiers'] = [f'{tok}_{name}_A', f'{tok}_{name}_B', f'{tok}_{name}_main']
        d['collision_scan']['name_scan_root'] = os.path.relpath(main, REPO)
        d['roots']['campaign_roots']['calib'] = {i: os.path.join(main, f'root_inst_{i}') for i in ('A', 'B')}
        if a_root_exists:
            mkdir_synthetic(os.path.join(main, 'root_inst_A'))
        if rec_kind:
            write_synthetic(os.path.join(main, f"{d['roots']['root_tag']}_calib_A_launcher.json"),
                            ok_record() if rec_kind == 'ok' else not_ok_variants()['cap_not_reached'])
        text = json.dumps(d, indent=1, sort_keys=True, default=str)
        dp = write_synthetic(os.path.join(main, f'draft_step4_calib_spec_v5_{hashlib.sha256(text.encode()).hexdigest()[:8]}'
                                                f'.json'), text)
        so, se = os.path.join(out_dir, f'w9_{name}_stdout.log'), os.path.join(out_dir, f'w9_{name}_stderr.log')
        with open(so, 'w') as o, open(se, 'w') as e:
            rc = subprocess.run([PY, '-u', 'p515_s56_step4_calib.py', '--check', '--spec', dp, '--allow-draft'],
                                cwd=REPO, env=env, stdout=o, stderr=e).returncode
        lines = [x for x in open(so).read().splitlines() if ' --check ' in x]
        payload = json.loads(lines[-1].split(': ', 1)[1].rsplit('; guard', 1)[0]) if lines else {}
        got = {i: payload.get(i, {}).get('status') for i in ('A', 'B')}
        res[name] = {'exit': rc, 'status': got, 'refusals': {i: payload.get(i, {}).get('refusals') for i in ('A', 'B')}}
        check(f'W9.{name}.exit_{want_rc}', rc == want_rc, res[name])
        check(f'W9.{name}.status', got == want_status, res[name])
    DETAIL['W9'] = res


def w10_wiring():
    run_src = inspect.getsource(C.run)
    pre_src = inspect.getsource(C.prelaunch)
    check('W10.run_calls_b_after_a_run_mode', "b_after_a(spec, 'run')" in run_src
          and 'instance B runs only after instance A exited 0 with its prefix gate held and no stop' not in run_src)
    check('W10.prelaunch_passes_instance_to_collision_scan', 'collision_scan(spec, inst)' in pre_src)
    check('W10.check_uses_check_report', 'check_report(spec)' in inspect.getsource(C.check))
    check('W10.run_record_path_equals_launcher_record_path',
          "f'{tag}_launcher.json'" in run_src and "f\"{spec['roots']['root_tag']}_{PHASE}_{inst}_launcher.json\"" in
          inspect.getsource(C.launcher_record_path))


def strip_keys(obj, keys):
    if isinstance(obj, dict):
        return {k: strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [strip_keys(v, keys) for v in obj]
    return obj


def find_key(obj, key):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                out.append(v)
            out += find_key(v, key)
    elif isinstance(obj, list):
        for v in obj:
            out += find_key(v, key)
    return out


def w11_dryrun(spec_path, out_dir, env):
    out = os.path.join(out_dir, 'dryrun_step4_v5.json')
    with open(os.path.join(out_dir, 'w11_dryrun_stdout.log'), 'w') as o, \
            open(os.path.join(out_dir, 'w11_dryrun_stderr.log'), 'w') as e:
        rc = subprocess.run([PY, '-u', 'p515_s56_step4_calib_evaluate.py', '--dry-run-step4', '--out', out, '--spec',
                             spec_path], cwd=REPO, env=env, stdout=o, stderr=e).returncode
    check('W11.dryrun_exit_0', rc == 0, rc)
    if rc != 0 or not os.path.exists(out):
        return
    d5, d4 = _load(out), _load(V4_DRYRUN)
    for k in ('instances', 'predictions', 'decision_rule_verdict'):
        # declared in advance: the only key allowed to differ is 'spec_version' (4 vs 5, echoed by c9_definition)
        a, b = strip_keys(d5[k], ('spec_version',)), strip_keys(d4[k], ('spec_version',))
        check(f'W11.equal_v4_frozen_dryrun:{k}', json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True))
    DETAIL['W11.spec_version_fields'] = sorted({str(v) for v in find_key(d5, 'spec_version')})
    check('W11.guard_zero', d5['guard']['verify_failures'] == [])
    DETAIL['W11'] = {'v4_dryrun': {'path': V4_DRYRUN, 'sha256': _sha(V4_DRYRUN)},
                     'v5_dryrun': {'path': os.path.relpath(out, REPO), 'sha256': _sha(out)},
                     'v4_script_sha256': d4.get('script_sha256'), 'v5_script_sha256': d5.get('script_sha256')}


def real_state(spec):
    return {'roots': {i: os.path.exists(r) for i, r in spec['roots']['campaign_roots']['calib'].items()},
            'records': {i: os.path.exists(os.path.join(MAIN, f'v5_calib_{i}_launcher.json')) for i in ('A', 'B')},
            'logs': sorted(f for f in os.listdir(MAIN) if f.startswith('v5_calib_'))}


def w13_no_v5_identifier():
    bad = []
    for p in SYNTHETIC:
        names = [p] if os.path.isfile(p) else []
        if os.path.isdir(p):
            for dirpath, dirnames, files in os.walk(p):
                names += [os.path.join(dirpath, f) for f in files]
                bad += [os.path.join(dirpath, x) for x in dirnames if any(i in x for i in V5_IDS)]
        for f in names:
            if any(i in os.path.basename(f) for i in V5_IDS):
                bad.append(f)
            with open(f, encoding='utf-8', errors='replace') as handle:
                t = handle.read()
            if any(i in t for i in V5_IDS):
                bad.append(f)
    check('W13.no_synthetic_file_carries_a_v5_identifier', not bad, bad[:10])
    DETAIL['W13.n_synthetic_paths'] = len(SYNTHETIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--scratch-dir', required=True)
    a = ap.parse_args()
    out_dir = os.path.abspath(a.out_dir)
    os.makedirs(out_dir)   # new
    scratch = os.path.abspath(a.scratch_dir)
    os.makedirs(scratch)   # new
    syn = os.path.join(out_dir, 'synthetic')
    os.makedirs(syn)
    env = dict(os.environ)
    if env.get('NLP_SOLVER_PATH') != '/usr/local/bin/ipopt':
        raise SystemExit('NLP_SOLVER_PATH must be /usr/local/bin/ipopt')
    v1_before = tree_state(V3_DIR)
    spec, spec_sha, spec_rel = C.load_spec(a.spec)
    main_dir_loaded = C.CALIB_DIR
    v4 = _load(V4)
    state_before = real_state(spec)
    res = {'schema': 'p515_s56_step4_calib_v5_tests_v1', 'utc_start': _utc(), 'spec': {'path': spec_rel,
                                                                                     'sha256': spec_sha},
           'script': os.path.basename(__file__), 'script_sha256': _sha(os.path.abspath(__file__)),
           'launcher_sha256': _sha('p515_s56_step4_calib.py'), 'evaluator_sha256': _sha('p515_s56_step4_calib_evaluate.py'),
           'derive_sha256': _sha('p515_s56_step4_calib_spec_v5_derive.py'), 'queue_sha256': _sha(QUEUE),
           'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
           'scratch_dir': scratch, 'errors': {}}
    tests = [('W1', lambda: w1_spec(spec, a.spec, v4)), ('W2', lambda: w2_real_check(a.spec, out_dir, env)),
             ('W3_W7', lambda: w3_to_w7(spec, syn)), ('W7names', lambda: w7_names(spec, syn)),
             ('W8', lambda: w8_v4_behaviour(spec, v4, scratch)), ('W9', lambda: w9_end_to_end(spec, syn, env, out_dir)),
             ('W10', w10_wiring), ('W11', lambda: w11_dryrun(a.spec, out_dir, env))]
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001
            res['errors'][name] = traceback.format_exc()
            check(f'{name}.raised', False, res['errors'][name][-600:])
        finally:
            C.CALIB_DIR = main_dir_loaded
    state_after = real_state(spec)
    DETAIL['W12'] = {'before': state_before, 'after': state_after}
    check('W12.real_v5_roots_records_logs_absent_before_and_after',
          not any(state_before['roots'].values()) and not any(state_before['records'].values())
          and state_before == state_after and not state_after['logs'], DETAIL['W12'])
    check('W12.step4_calib_v1_unchanged', v1_before == tree_state(V3_DIR))
    w13_no_v5_identifier()
    res['checks'] = CHECKS
    res['detail'] = DETAIL
    res['n_checks'] = len(CHECKS)
    res['n_passed'] = sum(CHECKS.values())
    res['failed'] = sorted(k for k, v in CHECKS.items() if not v)
    res['synthetic_paths'] = [os.path.relpath(p, REPO) for p in SYNTHETIC]
    res['guard'] = {'counts': dict(GUARD.counts), 'verify_failures': GUARD.verify(0)}
    res['utc_end'] = _utc()
    path = os.path.join(out_dir, 'v5_tests.json')
    with open(path, 'x', encoding='utf-8') as handle:
        GRIO.dump(res, handle, indent=1, default=GRIO.json_default_item)
    _log(f"{res['n_passed']}/{res['n_checks']} passed; failed {res['failed']}; errors {list(res['errors'])}; guard "
         f"{res['guard']} -> {path}")
    return 0 if not res['failed'] and not res['errors'] and not res['guard']['verify_failures'] else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
