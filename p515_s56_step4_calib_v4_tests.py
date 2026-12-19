"""P5.15 S56 step 4 CALIBRATION RE-RUN, spec v4 build (TASKS order 6b): ZERO-SOLVE engineering tests.

This process never solves (SolveProfileGuard(permitted=()) installed before any project import, verified at 0); the
subprocesses it starts are the launcher's --sigterm-test (a sleeper child, no model import) and the evaluator's
--dry-run-step4 (zero-solve, its own guard). Every output goes under --out-dir (new; inside the v4 main dir's build
evidence); nothing is written into step4_calib_v1/ (T14 checks it).

  T1  spec (draft or frozen v4): predecessor v3 0b3a0989; every v3 key path outside the declared changes verbatim; caps,
      prefix gate, decision rule, M1 / o2 text, stops of v3 unchanged; roots under step4_calib_v2/ (tag v4)
  T2  collision scan: passes on the spec; NEGATIVE controls name the failing check (an identifier present in committed
      artefacts -> tracked_artefacts + file_names; an existing root -> root_absent; own dir as predecessor)
  T3  capture-path assertion: --check exit 0 with every required quantity held; NEGATIVE control: a required quantity
      mapped to a missing check is refused by name
  T4  SIGTERM while the (sleeper) child runs: exit 143, record written, Terminated recorded, lock released and absent,
      monitor summary present, the child SIGTERMed and reaped (exit_code.txt -15, parent barrier record), guard 0
  T5  two SIGTERMs 0.3 s apart: as T4, both recorded, the record still written
  T6  SIGTERM before arming (--pre-arm-wait): no child launched, no lock taken, record written, exit 143
  T7  evaluator dry run on the step 4 records under the v4 spec reproduces step 4 values (post-diagnostics D1 rows,
      step 4 evaluation e_b_K / e_b_last_10 / terminal dP dQ dV omega-RMS, R_eff on A, S_b) and C9's derivation counts
  T8  the same dry run under the v3 spec: the per-block series are identical to T7's (only C6 / C9 semantics differ)
  T9  the calibration entry's eval key under the CURRENT harness equals step 4 main V-1's on A and on B (scratch freeze)
  T10 cross-harness: the v4 stub re-check (current harness) vs v3's stub runs: NL hashes, capture lines, diagnostics equal
  T11 launcher spec-driven names: v3 -> step4_calib_v1 / v3 derive script; v4 -> step4_calib_v2 / v4 derive script
  T12 the C9 derivation record: v3's basis reproduced; tail-depth counts constant; sidecar/capture cross-check 0 mismatch
  T13 lock safety: the launcher never releases a lock held by another pid
  T14 nothing under step4_calib_v1/ changed (names, sizes, mtimes before vs after)
  T15 the evaluator's v4 C9 path (vmult + predictions) on the stopped v3 A sidecar (real data, read only)
Usage: NLP_SOLVER_PATH=/usr/local/bin/ipopt <canonical python> -u p515_s56_step4_calib_v4_tests.py --spec S
       [--allow-draft] --c9-evidence P --out-dir D
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 calibration v4 build tests (zero-solve)').install()

import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from copy import deepcopy  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import gate_result_io as GRIO  # noqa: E402
import p515_s56_step4_calib as C  # noqa: E402
import p515_s56_step4_smoke as SM  # noqa: E402

PY = sys.executable
RES = os.path.join('data', 'SRP1', 'Results', 'P515S56')
V3 = os.path.join(RES, 'step4_calib_v1', 'frozen_step4_calib_spec_v3_0b3a0989.json')
V3_DIR = os.path.join(RES, 'step4_calib_v1')
STEP4 = os.path.join(RES, 'step4_main_v2')
STEP4_EVAL = os.path.join(STEP4, 'step4_main_evaluation_20261123T163553.json')
POSTDIAG = os.path.join(RES, 'step4_postdiag_v1', 'postdiag_results_20261123T170607.json')
V3_STUB = os.path.join(V3_DIR, 'harness_checks', 'stub')
V4_STUB = os.path.join(RES, 'step4_calib_v2', 'harness_checks_v4', 'stub')
CALIB = {'A': '2025|Winter', 'B': '2035|Summer'}
SERIES_FIELDS = ('e_b', 'price_b', 'exp_p', 'exp_q', 'exp_v', 'dev_p', 'dev_q', 'dev_v', 'o1', 'o2', 'Q_b')
CHECKS = {}
DETAIL = {}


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
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} [S56 calib v4 tests] {msg}', flush=True)


def check(name, ok, detail=None):
    CHECKS[name] = bool(ok)
    if detail is not None:
        DETAIL[name] = detail
    _log(f'{"PASS" if ok else "FAIL"} {name}' + (f' -- {str(detail)[:300]}' if detail is not None and not ok else ''))


def paths(obj, prefix=()):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out.update(paths(v, prefix + (str(k),)))
        return out
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(paths(v, prefix + (str(i),)))
        return out
    return {'.'.join(prefix): obj}


def tree_state(top):
    out = {}
    for dirpath, _d, files in os.walk(top):
        for f in files:
            p = os.path.join(dirpath, f)
            st = os.stat(p)
            out[p] = [st.st_size, st.st_mtime_ns]
    return out


# ======================================================================================================================
def t1_spec(spec, v3):
    why = spec['why_v4']
    declared_top = set(why['changed_top_level'])
    declared = tuple(why['changed_in_i_arms_instances_cap']) + tuple(why['changed_deep'])
    p3, p4 = paths(v3), paths(spec)
    changed = sorted(k for k in set(p3) | set(p4) if p3.get(k, '<absent>') != p4.get(k, '<absent>'))
    undeclared = [k for k in changed if not (k.split('.')[0] in declared_top
                                             or any(k == c or k.startswith(c + '.') for c in declared))]
    check('T1.predecessor_is_v3_0b3a0989', spec['predecessor']['sha256'].startswith('0b3a0989')
          and _sha(spec['predecessor']['path']) == spec['predecessor']['sha256'])
    check('T1.version_4', spec['version'] == 4)
    check('T1.no_undeclared_change_vs_v3', not undeclared, undeclared[:20])
    for k in ('cap', 'prefix_gate', 'decision_rule.verbatim', 'decision_rule.K_old', 'stop_key', 'v_multiplier_capture',
              'ii_central_and_allowance', 'iii_tail_depth_only', 'objective_convention', 'solves',
              'stops.prefix', 'stops.harness_fault', 'stops.projection', 'decision_rule.operational.M1',
              'decision_rule.operational.price_o1_o2', 'i_arms_instances_cap.arms', 'i_arms_instances_cap.configuration'):
        a, b = v3, spec
        for part in k.split('.'):
            a, b = a[part], b[part]
        check(f'T1.unchanged:{k}', a == b)
    for c in ('C1', 'C2', 'C3', 'C4', 'C5', 'C7', 'C8', 'C10'):
        check(f'T1.prediction_verbatim:{c}', spec['vi_predictions']['recorded'][c] == v3['vi_predictions']['recorded'][c])
    check('T1.caps_140_320', spec['cap']['calib'] == {'A': 140, 'B': 320})
    roots = spec['roots']
    check('T1.roots_new', roots['main_dir'] == os.path.join(RES, 'step4_calib_v2') and roots['root_tag'] == 'v4'
          and all(r == os.path.join(REPO, roots['main_dir'], f'campaign_s56s4calib_v4_calib_{i}')
                  for i, r in roots['campaign_roots']['calib'].items())
          and all(r['campaign_root'] == roots['campaign_roots']['calib'][r['instance']]
                  for r in spec['i_arms_instances_cap']['runs']))
    check('T1.no_root_in_v3_dir', not any(V3_DIR in r for r in roots['campaign_roots']['calib'].values()))
    check('T1.c9_tolerance_1e-8', spec['decision_rule']['c9']['tolerance_rel'] == 1e-8)
    check('T1.sigterm_stop_declared', 'sigterm' in spec['stops'])
    check('T1.harness_sha_current', spec['harness']['sha256'] == _sha('p515_s44_campaign_harness.py'))
    DETAIL['T1.changed_paths_n'] = len(changed)


def t2_collision(spec):
    checks, refusals = C.collision_scan(spec)
    check('T2.passes_on_spec', not refusals, refusals)
    bad = deepcopy(spec)
    bad['collision_scan']['identifiers'] = ['s56s4calib_v3_calib_A']
    _c, r = C.collision_scan(bad)
    check('T2.neg_identifier_in_committed_artefact_named',
          any('check tracked_artefacts failed' in x for x in r) and any('check file_names failed' in x for x in r), r)
    bad = deepcopy(spec)
    bad['roots']['campaign_roots']['calib']['A'] = os.path.join(REPO, V3_DIR)
    _c, r = C.collision_scan(bad)
    check('T2.neg_existing_root_named', any('check root_absent:A failed' in x for x in r), r)
    bad = deepcopy(spec)
    bad['collision_scan']['predecessor_main_dirs'].append(spec['roots']['main_dir'])
    _c, r = C.collision_scan(bad)
    check('T2.neg_own_dir_as_predecessor_named', any('check main_dir_not_a_predecessor failed' in x for x in r), r)
    DETAIL['T2.scan'] = {k: v for k, v in checks.items() if k != 'tracked_artefacts_naming_an_identifier_outside_own'}


def t3_capture(spec_path, allow_draft, out_dir, env):
    args = [PY, '-u', 'p515_s56_step4_calib.py', '--check', '--spec', spec_path] + (['--allow-draft'] if allow_draft
                                                                                    else [])
    with open(os.path.join(out_dir, 't3_check_stdout.log'), 'w') as o, \
            open(os.path.join(out_dir, 't3_check_stderr.log'), 'w') as e:
        rc = subprocess.run(args, cwd=REPO, env=env, stdout=o, stderr=e).returncode
    lines = [x for x in open(os.path.join(out_dir, 't3_check_stdout.log')).read().splitlines() if ' --check ' in x]
    check('T3.check_exit_0', rc == 0, rc)
    payload = json.loads(lines[-1].split(': ', 1)[1].rsplit('; guard', 1)[0]) if lines else {}
    rq = {i: payload.get(i, {}).get('required_quantities') for i in ('A', 'B')}
    need = set(['e_b', 'o1', 'o2', 'interface_dP_omega_rms', 'interface_V_upper_multipliers', 'C9_inputs',
                'per_cycle_records'])
    check('T3.required_quantities_all_held', all(v and need <= set(v) and all(v.values()) for v in rq.values()), rq)
    spec, _s, _r = C.load_spec(spec_path, allow_draft=allow_draft)
    bad = deepcopy(spec)
    bad['captures']['required_quantities']['o2'] = ['post_hoc_capture_paths.no_such_check']
    _checks, refusals = C.prelaunch(bad, 'A')
    check('T3.neg_missing_capture_path_refused_by_name', any(x.startswith('required quantity o2:') for x in refusals),
          refusals)


def sigterm_case(name, spec_path, allow_draft, out_dir, env, n_signals, pre_arm):
    d = os.path.join(out_dir, f'sigterm_{name}')
    args = [PY, '-u', 'p515_s56_step4_calib.py', '--sigterm-test', '--spec', spec_path, '--out-dir', d] + \
        (['--allow-draft'] if allow_draft else []) + (['--pre-arm-wait', '30'] if pre_arm else [])
    so, se = os.path.join(out_dir, f'sigterm_{name}_stdout.log'), os.path.join(out_dir, f'sigterm_{name}_stderr.log')
    with open(so, 'w') as o, open(se, 'w') as e:
        proc = subprocess.Popen(args, cwd=REPO, env=env, stdout=o, stderr=e, stdin=subprocess.DEVNULL)
        lock = os.path.join(d, 'test_campaign.lock')
        child_pid, t0, ready = None, time.time(), False
        while time.time() - t0 < 300 and proc.poll() is None:
            if pre_arm:
                ready = os.path.exists(os.path.join(d, 'ready_pre_arm.txt'))
            else:
                lj = glob.glob(os.path.join(d, 'campaign_sigterm_test_A', 'evals', '*', 'launch.json'))
                ready = bool(lj) and os.path.exists(lock)
                if ready:
                    child_pid = _load(lj[0])['pid']
            if ready:
                break
            time.sleep(0.5)
        detail = {'ready': ready, 'child_pid': child_pid, 'waited_s': time.time() - t0}
        if not ready:
            proc.kill()
            proc.wait()
            check(f'T{name}.reached_the_signal_point', False, detail)
            return
        time.sleep(1.0)
        for _i in range(n_signals):
            proc.send_signal(signal.SIGTERM)
            time.sleep(0.3)
        try:
            rc = proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = 'timeout'
    detail['exit_code'] = rc
    rp = os.path.join(d, 'sigterm_test_launcher.json')
    rec = _load(rp) if os.path.exists(rp) else None
    DETAIL[f'T{name}.record'] = {k: (rec or {}).get(k) for k in ('error', 'sigterm', 'lock_released',
                                                                 'lock_file_present_after_release', 'monitor_started',
                                                                 'eval_key_equals_step4_main_v1', 'guard', 'results')}
    DETAIL[f'T{name}.run'] = detail
    check(f'T{name}.exit_143', rc == 143, rc)
    check(f'T{name}.record_written', rec is not None)
    if rec is None:
        return
    check(f'T{name}.error_is_Terminated', 'Terminated' in ((rec.get('error') or {}).get('error') or ''), rec.get('error'))
    check(f'T{name}.all_signals_recorded', (rec.get('sigterm') or {}).get('n_received') == n_signals, rec.get('sigterm'))
    check(f'T{name}.monitor_summary_in_record', isinstance(rec.get('monitor'), dict) and 'mismatches' in rec['monitor'])
    check(f'T{name}.lock_absent_after', not os.path.exists(os.path.join(d, 'test_campaign.lock'))
          and rec.get('lock_file_present_after_release') is False)
    check(f'T{name}.guard_zero', rec.get('guard', {}).get('verify_failures') == [])
    check(f'T{name}.eval_key_equals_step4_main_A', rec.get('eval_key_equals_step4_main_v1') is True)
    evs = glob.glob(os.path.join(d, 'campaign_sigterm_test_A', 'evals', '*'))
    if pre_arm:
        check(f'T{name}.no_child_launched', not evs, evs)
        check(f'T{name}.no_lock_taken', 'lock' not in rec and rec.get('lock_released') is False)
        check(f'T{name}.monitor_not_started', rec.get('monitor_started') is False)
    else:
        check(f'T{name}.lock_released_by_launcher', rec.get('lock_released') is True)
        ec = os.path.join(evs[0], 'exit_code.txt') if evs else None
        code = open(ec).read().strip() if ec and os.path.exists(ec) else None
        check(f'T{name}.child_sigtermed_and_reaped', code == '-15', code)
        check(f'T{name}.parent_barrier_record', bool(evs) and os.path.exists(os.path.join(evs[0],
                                                                                          'parent_barrier_record.json')))
        alive = True
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
        check(f'T{name}.child_not_alive', not alive)


def t7_t8_dryrun(spec_path, allow_draft, out_dir, env, c9_ev):
    res = {}
    for tag, sp, draft in (('v4', spec_path, allow_draft), ('v3', V3, False)):
        out = os.path.join(out_dir, f'dryrun_step4_{tag}.json')
        args = [PY, '-u', 'p515_s56_step4_calib_evaluate.py', '--dry-run-step4', '--out', out, '--spec', sp] + \
            (['--allow-draft'] if draft else [])
        with open(os.path.join(out_dir, f'dryrun_{tag}_stdout.log'), 'w') as o, \
                open(os.path.join(out_dir, f'dryrun_{tag}_stderr.log'), 'w') as e:
            rc = subprocess.run(args, cwd=REPO, env=env, stdout=o, stderr=e).returncode
        check(f'T{"7" if tag == "v4" else "8"}.dryrun_{tag}_exit_0', rc == 0, rc)
        res[tag] = _load(out) if os.path.exists(out) else None
    d4, d3 = res['v4'], res['v3']
    if d4 is None:
        return
    ev = _load(STEP4_EVAL)
    pdg = _load(POSTDIAG)
    derived = _load(c9_ev)
    for inst in ('A', 'B'):
        bk = CALIB[inst]
        I = d4['instances'][inst]
        ser = {r['cycle']: r for r in I['blocks'][bk]['series']}
        rows = pdg['D1'][f'{inst}|V1'][bk]['rows_ge_21']
        diffs = [(r['cycle'], f) for r in rows for f in SERIES_FIELDS if f in r and ser[r['cycle']][f] != r[f]]
        check(f'T7.{inst}.postdiag_D1_rows_bitwise', not diffs and len(rows) > 0, diffs[:10])
        sb = ev['instances'][inst]['runs']['V1']['blocks']
        for b, blk in sb.items():
            s = {r['cycle']: r for r in I['blocks'][b]['series']}
            K = blk['K']
            check(f'T7.{inst}.{b}.e_b_K_bitwise', s[K]['e_b'] == blk['e_b_K'], [s[K]['e_b'], blk['e_b_K']])
            check(f'T7.{inst}.{b}.e_b_last_10_bitwise', all(s[int(k)]['e_b'] == v for k, v in blk['e_b_last_10'].items()))
            dv = ev['instances'][inst]['runs']['V1']['dV_terminal_per_block'][b]
            check(f'T7.{inst}.{b}.terminal_dPdQdV_omega_rms_bitwise',
                  s[K]['dP_omega_rms_MW'] == dv['p']['omega_rms'] and s[K]['dQ_omega_rms_MVAr'] == dv['q']['omega_rms']
                  and s[K]['dV_omega_rms_kV'] == dv['v']['omega_rms'],
                  [s[K]['dP_omega_rms_MW'], dv['p']['omega_rms']])
        dec = I['blocks'][bk]['decision']
        p3 = ev['instances'][inst]['P3'][bk]
        sbt = sb[bk]['S_b_tail_depth_cycles']
        DETAIL[f'T7.{inst}.S_b'] = {'dry_run_on_e_b': dec['terminal_settling_bar_e_b'].get('S_b'),
                                    'step4_on_Q_b': sbt.get('S_b'),
                                    'abs_diff': abs((dec['terminal_settling_bar_e_b'].get('S_b') or 0) - sbt['S_b'])}
        check(f'T7.{inst}.S_b_matches_step4_to_1e-6_EUR', DETAIL[f'T7.{inst}.S_b']['abs_diff'] <= 1e-6,
              DETAIL[f'T7.{inst}.S_b'])
        if inst == 'A':
            check('T7.A.R_eff_equals_step4_P3', dec['R_eff_eur'] == p3['R_eff_eur'], [dec['R_eff_eur'], p3['R_eff_eur']])
        else:
            DETAIL['T7.B.R_eff'] = {'dry_run_min_k_ge_107': dec['R_eff_eur'], 'step4_P3_min_tail': p3['R_eff_eur']}
        cb = I.get('c9_capture_beside', {}).get('terminal') or {}
        ref = derived['step4_reference_counts_at_K_old_tol_1e-8'][inst]
        check(f'T7.{inst}.c9_capture_terminal_equals_derivation',
              all((cb.get(sd) or {}).get('n_at_limit') == ref[sd] for sd in ('tso', 'dso')), [cb, ref])
        check(f'T7.{inst}.M1_adopted_held', I['M1_adopted']['held'] is True, I['M1_adopted'].get('worst_ratio'))
        DETAIL[f'T7.{inst}.M1_worst_ratio'] = I['M1_adopted'].get('worst_ratio')
    check('T7.C6_retired_in_v4', d4['predictions']['C6'].get('held') is None and 'retired_in_v4' in d4['predictions']['C6'])
    check('T7.guard_zero', d4['guard']['verify_failures'] == [])
    if d3 is None:
        return
    same = all(d3['instances'][i]['blocks'][b]['series'] == d4['instances'][i]['blocks'][b]['series']
               for i in ('A', 'B') for b in d4['instances'][i]['blocks'])
    check('T8.v3_and_v4_dry_runs_same_series', same)
    check('T8.v3_semantics_kept', 'retired_in_v4' not in d3['predictions']['C6']
          and 'definition' not in d3['predictions']['C9'])
    check('T8.guard_zero', d3['guard']['verify_failures'] == [])


def t9_eval_keys(spec, out_dir):
    import p515_s44_campaign_harness as H
    out = {}
    for inst in ('A', 'B'):
        root = os.path.join(out_dir, f't9_scratch_freeze_{inst}')
        options = C.calib_options(spec)
        cfg, cands, req = C._campaign_inputs(spec, inst, int(spec['cap']['calib'][inst]), options)
        _p, _s, cs = H.freeze_campaign_spec(root, f't9_{inst}', cands, cfg, int(spec['cap']['calib'][inst]), 1,
                                            ['TEST ONLY: eval key check'], required_consecutive_cycles=req)
        out[inst] = {'eval_key': cs['candidates'][0]['eval_key'],
                     'step4_main_v1': spec['prefix_gate']['reference'][inst]['eval_key']}
        check(f'T9.{inst}.eval_key_equals_step4_main_V1', out[inst]['eval_key'] == out[inst]['step4_main_v1'], out[inst])
    DETAIL['T9'] = out


def t10_cross_harness():
    out = {}
    for k in ('off', 'on'):
        a = _load(os.path.join(V3_STUB, f'stub_run_keys_{k}.json'))
        b = _load(os.path.join(V4_STUB, f'stub_run_keys_{k}.json'))
        out[k] = {'harness_v3': a['harness_sha256'][:8], 'harness_v4': b['harness_sha256'][:8], 'n_nl': len(a['nl_hashes'])}
        check(f'T10.{k}.nl_hashes_equal_v3', a['nl_hashes'] == b['nl_hashes'] and len(a['nl_hashes']) == 12)
        for f in [x for x in a if x.startswith('sha256_lines_without_capture_s')]:
            check(f'T10.{k}.{f.split(":")[1]}_equal_v3', a[f] == b.get(f))
        check(f'T10.{k}.diagnostics_hex_equal_v3',
              [x['hex'] for x in a['admm_diagnostics']] == [x['hex'] for x in b['admm_diagnostics']])
    cmp_ = sorted(glob.glob(os.path.join(V4_STUB, 'compare_*.json')))
    check('T10.v4_compare_holds', len(cmp_) == 1 and _load(cmp_[0])['holds'] is True)
    DETAIL['T10'] = out


def t11_names(spec_path, allow_draft):
    C.load_spec(V3)
    ok3 = (C.CALIB_DIR == V3_DIR and C.DERIVE_SCRIPT == 'p515_s56_step4_calib_spec_v3_derive.py'
           and C.spec_prefix(3) == C.SPEC_PREFIX)
    C.load_spec(spec_path, allow_draft=allow_draft)
    ok4 = (C.CALIB_DIR == os.path.join(RES, 'step4_calib_v2')
           and C.DERIVE_SCRIPT == 'p515_s56_step4_calib_spec_v4_derive.py')
    check('T11.v3_names', ok3)
    check('T11.v4_names', ok4)
    refused = False
    if allow_draft:
        try:
            C.load_spec(spec_path, allow_draft=False)
        except RuntimeError:
            refused = True
        check('T11.draft_refused_without_allow_draft', refused)


def t12_derivation(c9_ev):
    d = _load(c9_ev)
    check('T12.v3_basis_reproduced', all(d['v3_basis_reproduced_d3_form_1e-6'].values()), d['v3_basis_reproduced_d3_form_1e-6'])
    check('T12.tail_depth_counts_constant', all(len(v) == 1 for i in ('A', 'B')
                                                for v in d['instances'][i]['tail_depth_cycles_counts_tol_1e-8'].values()))
    check('T12.cross_check_no_mismatch', all(v == 0 for v in d['stopped_A_sidecar_cross_check']
                                             ['classification_mismatches'].values()))
    check('T12.guard_zero', d['guard']['verify_failures'] == [])
    DETAIL['T12'] = {'reference': d['step4_reference_counts_at_K_old_tol_1e-8'],
                     'tail_min_margin': {i: d['instances'][i]['tail_depth_min_margin_pu'] for i in ('A', 'B')},
                     'max_abs_v_diff_pu': d['stopped_A_sidecar_cross_check']['max_abs_v_diff_pu']}


def t15_c9_on_sidecar(spec):
    """The evaluator's v4 C9 path on REAL sidecar data: the stopped v3 A partial's multiplier sidecar (read only; its
    terminal line is cycle 38, the first tail-depth cycle, = step 4 main V-1 cycle 38), through `vmult` and the real
    `predictions` with a minimal instance record (A only; B absent, so C9's overall verdict is not 'held')."""
    import p515_s56_step4_calib_evaluate as EV
    from types import SimpleNamespace
    evs = glob.glob(os.path.join(V3_DIR, 'campaign_s56s4calib_v3_calib_A', 'evals', '*'))
    vm = EV.vmult(SimpleNamespace(ev=evs[0]), spec['decision_rule']['c9']['tolerance_rel'])
    res = {'instances': {'A': {'v_multipliers': vm, 'tail_depth_cycles': [38], 'launcher': {}, 'record': {},
                               'mean_cycle_wall_s': None, 'blocks': {'2025|Winter': {'series': []}}}}}
    pr = EV.predictions(spec, res)
    c9 = pr['C9']['by_instance_side']
    kind = spec['decision_rule']['c9']['comparison']['kind']
    DETAIL['T15'] = {'terminal_cycle': vm['terminal_cycle'], 'C9': c9, 'C9_held': pr['C9']['held'], 'kind': kind}
    check('T15.sidecar_terminal_cycle_38', vm['terminal_cycle'] == 38)
    check('T15.counts_24_and_0', c9['A|tso']['n_at_limit'] == 24 and c9['A|dso']['n_at_limit'] == 0, c9)
    check('T15.capture_beside_absent_is_tolerated', 'A|tso' in c9)
    if kind == 'equal_count':
        check('T15.equal_count_per_side_held', c9['A|tso']['held'] is True and c9['A|dso']['held'] is True, c9)
        check('T15.overall_not_held_with_B_absent', pr['C9']['held'] is False)
    else:
        check('T15.recorded_only_no_verdict', c9['A|tso']['held'] is None and pr['C9']['held'] is None, c9)
    check('T15.C6_retired', pr['C6']['held'] is None and c9['A|tso']['beside_m_at_limit_min'] is not None)


def t13_lock(out_dir):
    p = os.path.join(out_dir, 't13_foreign.lock')
    with open(p, 'x') as handle:
        json.dump({'pid': 1, 'campaign_id': 'foreign'}, handle)
    released = C._release_own_lock(p)
    check('T13.foreign_lock_untouched', released is False and os.path.exists(p))
    os.remove(p)
    with open(p, 'x') as handle:
        json.dump({'pid': os.getpid(), 'campaign_id': 'own'}, handle)
    check('T13.own_lock_released', C._release_own_lock(p) is True and not os.path.exists(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--allow-draft', action='store_true')
    ap.add_argument('--c9-evidence', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    out_dir = os.path.abspath(a.out_dir)
    os.makedirs(out_dir)   # new
    env = dict(os.environ)
    if env.get('NLP_SOLVER_PATH') != '/usr/local/bin/ipopt':
        raise SystemExit('NLP_SOLVER_PATH must be /usr/local/bin/ipopt')
    before = tree_state(V3_DIR)
    spec, spec_sha, spec_rel = C.load_spec(a.spec, allow_draft=a.allow_draft)
    v3 = _load(V3)
    res = {'schema': 'p515_s56_step4_calib_v4_tests_v1', 'utc_start': _utc(), 'spec': {'path': spec_rel,
                                                                                     'sha256': spec_sha},
           'draft': a.allow_draft, 'c9_evidence': {'path': a.c9_evidence, 'sha256': _sha(a.c9_evidence)},
           'script': os.path.basename(__file__), 'script_sha256': _sha(os.path.abspath(__file__)),
           'launcher_sha256': _sha('p515_s56_step4_calib.py'),
           'evaluator_sha256': _sha('p515_s56_step4_calib_evaluate.py'),
           'derive_sha256': _sha('p515_s56_step4_calib_spec_v4_derive.py'),
           'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
           'errors': {}}
    tests = [('T1', lambda: t1_spec(spec, v3)), ('T2', lambda: t2_collision(spec)),
             ('T3', lambda: t3_capture(a.spec, a.allow_draft, out_dir, env)),
             ('T4', lambda: sigterm_case('4', a.spec, a.allow_draft, out_dir, env, 1, False)),
             ('T5', lambda: sigterm_case('5', a.spec, a.allow_draft, out_dir, env, 2, False)),
             ('T6', lambda: sigterm_case('6', a.spec, a.allow_draft, out_dir, env, 1, True)),
             ('T7_T8', lambda: t7_t8_dryrun(a.spec, a.allow_draft, out_dir, env, a.c9_evidence)),
             ('T9', lambda: t9_eval_keys(spec, out_dir)), ('T10', t10_cross_harness),
             ('T11', lambda: t11_names(a.spec, a.allow_draft)), ('T12', lambda: t12_derivation(a.c9_evidence)),
             ('T13', lambda: t13_lock(out_dir)), ('T15', lambda: t15_c9_on_sidecar(spec))]
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001
            res['errors'][name] = traceback.format_exc()
            check(f'{name}.raised', False, res['errors'][name][-500:])
    after = tree_state(V3_DIR)
    check('T14.step4_calib_v1_unchanged', before == after,
          sorted(set(before) ^ set(after))[:10] + [p for p in before if p in after and before[p] != after[p]][:10])
    res['checks'] = CHECKS
    res['detail'] = DETAIL
    res['n_checks'] = len(CHECKS)
    res['n_passed'] = sum(CHECKS.values())
    res['failed'] = sorted(k for k, v in CHECKS.items() if not v)
    res['guard'] = {'counts': dict(GUARD.counts), 'verify_failures': GUARD.verify(0)}
    res['utc_end'] = _utc()
    path = os.path.join(out_dir, 'v4_build_tests.json')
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
