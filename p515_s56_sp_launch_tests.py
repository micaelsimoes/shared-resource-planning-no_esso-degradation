"""P5.15 S56 order 7b-1 -- zero-solve tests of the SP fixed-plan launcher `p515_s56_sp_launch.py`.

ZERO SOLVES: SolveProfileGuard(permitted=()) installed before any repository import and verified at 0, with the guards
of every module the launcher imports (`p515_s56_sp_launch.guards_report`). Subprocesses (the CLI refusal and the
signal tests) record their own guards in their outputs.

TESTS (each a named pass/fail check; module docstring of the launcher for the mechanisms):
  T1  spec freeze / recompute: name = sha8 of content; each entry's candidate key, eval key, eval dir, canonical and
      s56_investment recomputed by a zero-solve harness freeze in a scratch root; code pins = the working tree; the
      predictions file and the smoke spec hash to the real spec's pins; instance prefixes 71d34849 / 73d0a230 and equal
      the memory probe's declaration.
  T2  entry options equal the probe's except the plan and the stop key; the smoke x0 options equal the real x0 options;
      caps 300 / 3 and the eval keys differ (the cap is keyed).
  T3  plan injection: I(x) of x0, n5_y2030_p1_e4, n7_y2025_p0.25_e1 equals the EV records bitwise; labels.
  T4  refusal without the wall ceiling (function; CLI exit 3 with nothing written); the smoke's spec-fixed ceiling.
  T5  refusal on code drift (a pin altered in a spec copy) and none without it.
  T6  refusal on an existing campaign root (a spec copy pointing at an existing directory) and none without it.
  T7  refusal when another `p515_s4` process exists (positive control: a sleeper whose command line carries it) and
      none after it is gone; refusal when another copy of this launcher runs with --run.
  T8  SIGTERM and SIGHUP write the launcher record (the real execute / finish code, sleeper child, scratch lock):
      exits 143 / 129, the signal recorded, the lock released, the sleeper reaped.
  T9  the live per-cycle appender on a synthetic capture stream (60 cycles): one line per cycle, would-certify /
      cycle-convergence / tail / IPOPT / Boyd fields, the reports at 20 and 50, the projection stop, the live prefix gate
      (held on an identical reference, fires on a changed cycle-2 line).
  T10 the sampler stop logic: tree RSS >= 28 GiB and swap used >= 16 GiB trigger; swap-out >= 1 GiB is a flag only.
  T11 the required-quantity assertion: holds on the code; fails, naming the quantity, when a capture path is removed.
  T12 no frozen identifier of the real or smoke roots in any test output.
Usage (repo root, canonical interpreter, attached, both streams captured):
  NLP_SOLVER_PATH=/usr/local/bin/ipopt LP_SOLVER_PATH=/Users/micaelsimoes/coin-or/dist/bin/clp <python> -u \\
      p515_s56_sp_launch_tests.py --real-spec R --smoke-spec S --out-dir D [--allow-draft]
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 SP launcher tests (this process never solves)').install()

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from copy import deepcopy  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import p515_s56_sp_launch as S  # noqa: E402

GIB = 2 ** 30


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} [SP launch tests] {msg}', flush=True)


class Checks:
    def __init__(self):
        self.items = {}

    def __call__(self, name, ok, detail=None):
        ok = bool(ok)
        self.items[name] = {'ok': ok, 'detail': detail}
        _log(f'{"PASS" if ok else "FAIL"} {name}' + ('' if ok else f' -- {str(detail)[:700]}'))
        return ok


def _names(refusals):
    return sorted({r.split(':', 1)[0] for r in refusals})


def _env():
    env = dict(os.environ)
    env['NLP_SOLVER_PATH'] = S.SOLVER_PATH
    env['LP_SOLVER_PATH'] = S.LP_SOLVER_PATH
    return env


# ======================================================================================================================
def t1_t2_t3(ck, real, real_sha, smoke, smoke_sha, args, H, T, M, out):
    for kind, spec, sha, path in (('real', real, real_sha, args.real_spec), ('smoke', smoke, smoke_sha,
                                                                             args.smoke_spec)):
        text = open(path, encoding='utf-8').read()
        import gate_result_io as GRIO
        ck(f'T1 {kind}: file name carries the sha8 of its content and the content re-serialises identically',
           os.path.basename(path).endswith(f'{sha[:8]}.json') and GRIO.dumps(spec, indent=1, sort_keys=True) == text)
        ck(f'T1 {kind}: cap', spec['cap'] == S.KINDS[kind]['cap'], spec['cap'])
        order = sorted(spec['entries'], key=lambda n: spec['entries'][n]['order'])
        ck(f'T1 {kind}: entries and their launch order', order == list(S.KINDS[kind]['entries']), order)
        drift = S.code_drift(spec)
        ck(f'T1 {kind}: code pins equal the working tree ({spec["code"]["n_pins"]} root *.py)', not drift, drift[:5])
        d = spec['instance']['derived_instance']
        ck(f'T1 {kind}: instance prefixes 71d34849 / 73d0a230 and equal to the probe declaration',
           d['case_sha256'].startswith('71d34849') and d['scenario_checksum'].startswith('73d0a230')
           and json.dumps(d, sort_keys=True) == json.dumps(S._load(os.path.join(REPO, S.PROBE_RECORD))[
               'configuration']['derived_instance'], sort_keys=True))
        ck(f'T1 {kind}: inputs hash to the spec', all(S._sha(os.path.join(REPO, r)) == h
                                                     for r, h in spec['inputs_sha256'].items()))
        for i, (name, e) in enumerate(spec['entries'].items()):
            facts, _cs, _ce = S.scratch_freeze(H, os.path.join(out, 'scratch', f'{kind}_{i}'), f'test_scratch_{i}',
                                               e['label'], e['options'], S._cfg_of(spec, name), spec['cap'],
                                               spec['required_consecutive_cycles'], spec['authority'])
            same = {k: json.dumps(facts[k], sort_keys=True) == json.dumps(e['expected'][k], sort_keys=True)
                    for k in ('candidate_key', 'eval_key', 'eval_dir', 'canonical')}
            same['s56_investment_without_path_dependent_fields'] = json.dumps(
                S.investment_view(facts['s56_investment']), sort_keys=True) == json.dumps(
                S.investment_view(e['expected']['s56_investment']), sort_keys=True)
            ck(f'T1 {kind}/{name}: keys and I(x) recomputed by a zero-solve harness freeze equal the spec', all(
                same.values()), same)
            d2, cfg, req, opts = S.construct(name, spec['cap'], H, T, M)
            ck(f'T1 {kind}/{name}: options and configuration reconstructed from the probe build equal the spec',
               json.dumps(opts, sort_keys=True) == json.dumps(e['options'], sort_keys=True)
               and json.dumps(cfg, sort_keys=True) == json.dumps(S._cfg_of(spec, name), sort_keys=True)
               and req == spec['required_consecutive_cycles'] == 10)
            diff = S.options_differ_from_probe_only_by(e['options'], H, T, M)
            ck(f'T2 {kind}/{name}: options differ from the probe entry only by the plan and the stop key',
               set(diff) <= {H.S56_STAGED_INVESTMENT_KEY, H.S56_CERTIFICATION_STOP_DISABLED_KEY}
               and e['options'][H.S56_CERTIFICATION_STOP_DISABLED_KEY] is True
               and H.S56_INTERFACE_V_MULTIPLIER_CAPTURE_KEY not in e['options'] and 'rho0_scale' not in e['options'],
               diff)
            ev = S._load(os.path.join(REPO, S.EV_I_REFERENCE[name]))
            evi = ev['s56_investment']
            want = {'x0': 0.0, 'n5_y2030_p1_e4': 944672.0860765042, 'n7_y2025_p0.25_e1': 317957.0085035586}[name]
            got = facts['s56_investment']['investment_cost_eur']
            ck(f'T3 {kind}/{name}: I(x) = {got!r} equals the EV record bitwise ({want!r}), label {name}',
               got == evi['investment_cost_eur'] == want
               and facts['s56_investment']['lattice_label'] == evi['lattice_label'] == name,
               {'got': got, 'ev': evi['investment_cost_eur'], 'labels': [facts['s56_investment']['lattice_label'],
                                                                         evi['lattice_label']]})
            ck(f'T3 {kind}/{name}: the staged plan injected is the declared plan',
               e['options'][H.S56_STAGED_INVESTMENT_KEY] == S.plan_of(name, T) == e['staged_plan'])
    for kind, spec in (('real', real), ('smoke', smoke)):
        pd = spec['predecessor']
        ck(f'T1 {kind}: version {S.VERSION}; the predecessor v1 spec is preserved and hashes to the recorded sha256',
           spec['version'] == S.VERSION and S._sha(os.path.join(REPO, pd['path'])) == pd['sha256']
           and pd['sha256_verified_at_freeze'] is True)
    pr = real['predictions']
    ck('T1 real: predictions file hashes to the spec pin', S._sha(os.path.join(REPO, pr['path'])) == pr['sha256'])
    ss = real['prefix_gate']['reference']['smoke_spec']
    ck('T1 real: the smoke spec named by the real spec hashes to its pin and is the smoke spec under test',
       S._sha(os.path.join(REPO, ss['path'])) == ss['sha256'] == smoke_sha)
    ck('T2: smoke x0 options equal real x0 options; caps 3 / 300; eval keys differ (the cap is keyed)',
       json.dumps(smoke['entries']['x0']['options'], sort_keys=True) == json.dumps(real['entries']['x0']['options'],
                                                                                   sort_keys=True)
       and smoke['cap'] == 3 and real['cap'] == 300
       and smoke['entries']['x0']['expected']['eval_key'] != real['entries']['x0']['expected']['eval_key']
       and smoke['entries']['x0']['expected']['candidate_key'] == real['entries']['x0']['expected']['candidate_key']
       and smoke['entries']['x0']['expected']['s56_cycle_cap_keyed'] == 3
       and real['entries']['x0']['expected']['s56_cycle_cap_keyed'] == 300)


def t4_ceiling(ck, real, smoke, args, out):
    c, why = S.resolve_ceiling(real, None)
    ck('T4 real: no ceiling argument -> refusal naming wall_ceiling', c is None and why.startswith('wall_ceiling'), why)
    c, why = S.resolve_ceiling(real, 27.5)
    ck('T4 real: a ceiling argument is accepted', why is None and c == 27.5 * 3600.0)
    c, why = S.resolve_ceiling(smoke, None)
    ck('T4 smoke: the spec fixes the ceiling (1.5 h)', why is None and c == 1.5 * 3600.0)
    c, why = S.resolve_ceiling(smoke, 2.0)
    ck('T4 smoke: an argument is refused (the spec fixes it)', c is None and why.startswith('wall_ceiling'))
    mdir = S.main_dir_abs(real)
    before = sorted(os.listdir(mdir)) if os.path.isdir(mdir) else None
    cmd = [sys.executable, '-u', os.path.join(REPO, S.SCRIPT), '--run', '--spec', args.real_spec, '--entry', 'x0']
    if args.allow_draft:
        cmd.append('--allow-draft')
    with open(os.path.join(out, 't4_cli_stdout.log'), 'w') as o, open(os.path.join(out, 't4_cli_stderr.log'), 'w') as e:
        rc = subprocess.run(cmd, cwd=REPO, env=_env(), stdout=o, stderr=e).returncode
    after = sorted(os.listdir(mdir)) if os.path.isdir(mdir) else None
    text = open(os.path.join(out, 't4_cli_stdout.log')).read()
    if args.allow_draft:
        ck('T4 CLI: --run refuses a draft spec (no launch from a draft) with nothing written', rc != 0 and before ==
           after, {'rc': rc})
    else:
        ck('T4 CLI: --run without --wall-ceiling-h exits 3 naming wall_ceiling, nothing written in the main dir',
           rc == 3 and 'wall_ceiling' in text and before == after, {'rc': rc, 'stdout_tail': text[-300:]})


def _refusals(spec, sha, rel, name, mode='test', ceiling=None):
    checks, refusals, status = S.prelaunch(spec, sha, rel, name, ceiling, mode)
    return checks, refusals


def t5_t6_t7(ck, real, real_sha, real_rel, out):
    _c, base = _refusals(real, real_sha, real_rel, 'x0')
    ck('T5/T6 baseline (main checkout): no code_drift, no root_absent refusal; provenance refuses (not the clone)',
       'code_drift' not in _names(base) and 'root_absent' not in _names(base) and 'provenance' in _names(base),
       _names(base))
    drift = deepcopy(real)
    drift['code']['pins_sha256']['p515_s44_campaign_harness.py'] = '0' * 64
    _c, ref = _refusals(drift, real_sha, real_rel, 'x0')
    ck('T5: an altered pin -> code_drift refusal naming the file', any(
        r.startswith('code_drift') and 'p515_s44_campaign_harness.py' in r for r in ref), _names(ref))
    existing = os.path.join(out, 'existing_root')
    os.makedirs(existing)
    ex = deepcopy(real)
    ex['entries']['x0']['campaign_root'] = os.path.relpath(existing, S.HERE)
    _c, ref = _refusals(ex, real_sha, real_rel, 'x0')
    ck('T6: an existing campaign root -> root_absent and the harness precondition refuse', 'root_absent' in _names(ref)
       and any(r.startswith('harness_preconditions') and 'already exists' in r for r in ref), _names(ref))
    # T7 positive control: a live process whose command line carries 'p515_s4'
    sleeper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', 'p515_s4_positive_control'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.0)
        _c, ref = _refusals(real, real_sha, real_rel, 'x0')
        hit = [r for r in ref if r.startswith('harness_preconditions') and 'forbidden process' in r
               and str(sleeper.pid) in r]
        ck('T7: a live p515_s4 process -> harness_preconditions refusal naming it (positive control)', bool(hit),
           _names(ref))
    finally:
        sleeper.kill()
        sleeper.wait()
    _c, ref = _refusals(real, real_sha, real_rel, 'x0')
    ck('T7: the sleeper gone -> no forbidden-process refusal (negative control)',
       not any('forbidden process' in r for r in ref), [r[:120] for r in ref if 'forbidden' in r])
    fake = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(120)', S.SCRIPT, '--run'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.0)
        _c, ref = _refusals(real, real_sha, real_rel, 'x0')
        ck('T7: another copy of this launcher with --run -> other_copies refusal', 'other_copies' in _names(ref),
           _names(ref))
    finally:
        fake.kill()
        fake.wait()
    return base


def t8_signals(ck, smoke_path, out, allow_draft):
    res = {}
    for sig, code in (('TERM', 143), ('HUP', 129)):
        d = os.path.join(out, f'signal_{sig}')
        cmd = [sys.executable, '-u', os.path.join(REPO, S.SCRIPT), '--signal-test', '--spec', smoke_path, '--out-dir', d,
               '--signal', sig] + (['--allow-draft'] if allow_draft else [])
        so = open(os.path.join(out, f'signal_{sig}_stdout.log'), 'w')
        se = open(os.path.join(out, f'signal_{sig}_stderr.log'), 'w')
        proc = subprocess.Popen(cmd, cwd=REPO, env=_env(), stdout=so, stderr=se)
        launch = None
        t0 = time.time()
        while time.time() - t0 < 180 and proc.poll() is None:
            hits = glob.glob(os.path.join(d, 'campaign_signal_test_x0', 'evals', '*', 'launch.json'))
            if hits:
                launch = hits[0]
                break
            time.sleep(0.5)
        child_pid = None
        if launch:
            time.sleep(2.0)
            child_pid = json.load(open(launch))['pid']
            proc.send_signal(getattr(signal, f'SIG{sig}'))
        try:
            rc = proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        so.close()
        se.close()
        rp = os.path.join(d, 'signal_test_launcher.json')
        rec = json.load(open(rp)) if os.path.exists(rp) else {}
        alive = None
        if child_pid:
            try:
                os.kill(child_pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
        sigs = (rec.get('signals') or {}).get('received') or []
        ok = (launch is not None and rc == code and bool(rec) and sigs and sigs[0].get('signal') == f'SIG{sig}'
              and 'Terminated' in ((rec.get('error') or {}).get('error') or '') and rec.get('lock_released') is True
              and rec.get('lock_file_present_after_release') is False and alive is False
              and not (rec.get('guards') or {}).get('any_failure'))
        res[sig] = {'rc': rc, 'record_written': bool(rec), 'signal': sigs[0].get('signal') if sigs else None,
                    'lock_released': rec.get('lock_released'), 'sleeper_alive_after': alive,
                    'error_head': ((rec.get('error') or {}).get('error') or '')[:80]}
        ck(f'T8 SIG{sig}: exit {code}, record written with the signal, lock released, sleeper reaped', ok, res[sig])
    return res


# ======================================================================================================================
#  T9 -- the live per-cycle appender on a synthetic capture stream
# ======================================================================================================================
def _syn_cycle_files(d, k, stable, tail, vary=None):
    """Append cycle k's lines in production's order: capture + duals (Boyd), response (local check), network round
    drain, then the stdout Boyd and INFO prints."""
    cap_line = {'cycle': k, 'captured': True, 'error': None, 'rho': {'v': 0.1 * k}, 'tail_compl_inf_tol': {'TSO': 1e-6},
                'q_blocks': {'total': 1000.0 + k}, 'capture_s': time.time()}
    if vary and k == vary:
        cap_line['q_blocks'] = {'total': -1.0}
    with open(os.path.join(d, 's56_cycle_capture.jsonl'), 'a') as h:
        h.write(json.dumps(cap_line) + '\n')
    with open(os.path.join(d, 'interface_duals_per_cycle.jsonl'), 'a') as h:
        h.write(json.dumps({'cycle': k, 'lambda': [k, 2 * k], 'utc': time.time()}) + '\n')
    with open(os.path.join(d, 'per_cycle_response.jsonl'), 'a') as h:
        h.write(json.dumps({'response_cycle': k, 'cycle_wall_s': 0.05, 'rss_bytes': (12 + k / 100.0) * GIB,
                            'response_captured': True}) + '\n')
    with open(os.path.join(d, 'network_ipopt_solve_records_append.jsonl'), 'a') as h:
        for j in range(48):
            h.write(json.dumps({'round': k, 'agent': 'TSO' if j < 12 else 'DSO', 'network': 'n', 'year': 2025,
                                'day': 'd', 'attempt': 'primary', 'iterations': 10 + k, 'exit': 'Optimal Solution Found.',
                                'compl_inf_tol_in_force': 1e-6 if tail else 5e-4, 'log_path': f'/x/{time.time()}'})
                    + '\n')
    with open(os.path.join(d, 'logs', 'optim_log.log'), 'a') as h:
        h.write('x' * 1000)
    with open(os.path.join(d, 'child_stdout.log'), 'a') as h:
        for ch, p, q in (('V', 10.0 / k, 1.0 / k), ('PF', 20.0 / k, 2.0 / k), ('ESS', 0.5, 0.25)):
            h.write(f'[ADMM RHO BOYD] {ch} | r=1e-03 | s=1e-04 | eps_pri=1e-03 | eps_dual=1e-04 | primal_ratio={p:.6e} | '
                    f'dual_ratio={q:.6e} | dual_ratio_balance={q:.6e} | rho_before=1 | rho_after=1 | action=held\n')
        h.write(f'[INFO]\t\t - ADMM cycle {k} | Primal (V max/mean | PF max/mean | ESS max/mean) = 0/0 | 0/0 | 0/0 | '
                f'Dual (V max/mean | PF max/mean | ESS max/mean) = 0/0 | 0/0 | 0/0 | Recourse change = 1 (tol. 1) | '
                f'Stable cycles = {stable}/1000000000 | Penalty actions (V/PF/ESS) = held/held/held\n')


def _syn_writer(d, n, period, vary=None):
    os.makedirs(os.path.join(d, 'logs'), exist_ok=True)
    with open(os.path.join(d, 'launch.json'), 'w') as h:
        json.dump({'pid': os.getpid()}, h)
    with open(os.path.join(d, 's56_cycle_capture.jsonl'), 'w') as h:
        h.write(json.dumps({'header': True, 'schema': 's56_cycle_capture_v1'}) + '\n')
    with open(os.path.join(d, 'interface_duals_per_cycle.jsonl'), 'w') as h:
        h.write(json.dumps({'header': True}) + '\n')
    for k in range(1, n + 1):
        _syn_cycle_files(d, k, max(0, k - 15), k >= 30, vary)
        time.sleep(period)


class _FakeSampler:
    def __init__(self):
        self.latest = {'tree_rss': 15 * GIB, 'swapout_delta_bytes': 0}
        self.peak = {'tree_rss': 16 * GIB, 'processes': []}


def t9_live(ck, C, out):
    Monitor = S.make_monitor_class(C)
    keys = S.PREFIX_EXCLUDED_KEYS
    ref = os.path.join(out, 'synthetic_reference')
    os.makedirs(ref)
    _syn_writer(ref, 3, 0.0)
    ref_items = C.reference_items(ref, 3, keys)
    results = {}
    for tag, vary in (('identical', None), ('changed_cycle_2', 2)):
        d = os.path.join(out, f'synthetic_run_{tag}')
        os.makedirs(d)
        fired = []
        fake = _FakeSampler()
        live = os.path.join(out, f'synthetic_{tag}_live_per_cycle.jsonl')
        mon = Monitor(f'syn_{tag}', d, ref, ref_items, 3, 100000, keys, {}, live_path=live,
                      log_dir=os.path.join(d, 'logs'), ceiling_s=360.0, required=10, tail_tol=1e-6,
                      n_network_per_round=48, sampler_ref=lambda: fake, fire_action=fired.append, poll_s=0.2)
        n = 60 if vary is None else 6
        w = threading.Thread(target=_syn_writer, args=(d, n, 0.05, vary))
        mon.start()
        w.start()
        w.join()
        time.sleep(1.0)
        mon.stop_event.set()
        mon.join(timeout=30)
        mon.flush()
        lines = [json.loads(t) for t in open(live)] if os.path.exists(live) else []
        results[tag] = {'n_lines': len(lines), 'fires': fired, 'mismatches': len(mon.mismatches),
                        'compared': dict(mon.compared), 'reports': sorted(mon.reports), 'errors': mon.errors[:5]}
        if vary is None:
            by = {x['cycle']: x for x in lines}
            ck('T9: one live line per cycle, cycles 1..60 in order', [x['cycle'] for x in lines] == list(range(1, 61)),
               [x['cycle'] for x in lines][:10])
            ck('T9: cycle convergence from stable >= 1 (False at 15, True at 16)',
               by[15]['cycle_convergence'] is False and by[16]['cycle_convergence'] is True)
            ck('T9: would-certify from stable >= 10 (False at 24, True at 25)',
               by[24]['would_certify'] is False and by[25]['would_certify'] is True)
            ck('T9: tail flag from the round records (False at 29, True at 30), 48 records per round',
               by[29]['tail']['engaged'] is False and by[30]['tail']['engaged'] is True
               and by[30]['tail']['round_records_n'] == 48)
            ck('T9: IPOPT iterations per solve captured (n 48, sum 48 x (10 + k))',
               by[7]['ipopt']['n'] == 48 and by[7]['ipopt']['sum'] == 48 * 17 and by[7]['ipopt']['non_optimal'] == 0)
            ck('T9: Boyd ratios parsed per channel', abs(by[5]['boyd']['V']['primal_ratio'] - 2.0) < 1e-12
               and abs(by[5]['boyd']['PF']['dual_ratio'] - 0.4) < 1e-12 and by[5]['boyd']['ESS']['primal_ratio'] == 0.5)
            ck('T9: production cycle wall and child RSS from the response line; observation times recorded',
               by[3]['cycle_wall_s'] == 0.05 and by[3]['child_rss_bytes'] == (12.03) * GIB
               and all(by[3]['t_obs_epoch'][k] is not None for k in ('capture_line', 'response_line', 'info_line')))
            ck('T9: tree RSS, child CPU, outside processes, vm and disk fields present', all(
                k in by[10] for k in ('tree_rss_bytes', 'tree_rss_peak_bytes_so_far', 'child_cpu', 'outside_ge_1gib',
                                      'vm', 'disk')) and by[10]['disk']['log_dir_bytes'] >= 10 * 1000)
            ck('T9: reports at cycles 20 and 50 with projected wall, RSS plateau, disk projection, residual trends',
               sorted(mon.reports) == [20, 50] and all(k in mon.reports[50] for k in (
                   'projected_wall', 'rss_plateau', 'disk_projection', 'residual_trends')), sorted(mon.reports))
            ck('T9: projection stop fires at cycle 20 (projection > ceiling), the elapsed stop does not',
               bool(fired) and fired[0].startswith('projection') and 'at cycle 20' in fired[0]
               and not any(f.startswith('elapsed') for f in fired), fired[:3])
            ck('T9: live prefix gate held on an identical reference (3 + 3 + 144 items compared, 0 mismatches)',
               not mon.mismatches and mon.compared == {'s56_cycle_capture.jsonl': 3,
                                                       'interface_duals_per_cycle.jsonl': 3,
                                                       'network_ipopt_solve_records_append.jsonl': 144}
               and not any(f.startswith('prefix') for f in fired), mon.compared)
        else:
            ck('T9: live prefix gate fires on a changed cycle-2 capture line',
               any(f.startswith('prefix') for f in fired) and len(mon.mismatches) >= 1
               and mon.mismatches[0].get('file') == 's56_cycle_capture.jsonl', fired[:2])
    return results


def t10_sampler(ck, M, out):
    Sampler = S.make_sampler_class(M)
    smp = Sampler(os.path.join(out, 't10_samples.jsonl'), lambda r: None,
                  {'tree_rss_gib': 28.0, 'swap_used_gib': 16.0, 'swapout_flag_gib': 1.0})
    base = {'tree_rss': 20 * GIB, 'swapout_delta_bytes': 0, 'utc': 'x'}
    ck('T10: normal sample -> no trigger', smp.check(dict(base), 0.5 * GIB) is None)
    r = smp.check(dict(base, swapout_delta_bytes=2 * GIB), 0.5 * GIB)
    ck('T10: swap-out 2 GiB since launch -> FLAG only, no trigger', r is None and smp.flags
       and smp.flags[0]['flag'] == 'swapout', smp.flags)
    ck('T10: swap used 17 GiB -> trigger', (smp.check(dict(base), 17 * GIB) or '').startswith('swap used'))
    ck('T10: tree RSS 28.5 GiB -> trigger', (smp.check(dict(base, tree_rss=28.5 * GIB), 0.0) or '').startswith(
        'tree RSS'))
    ck('T10: swapusage parser', S.swap_used_bytes('total = 2048.00M  used = 1536.25M  free = 511.75M  (encrypted)')
       == 1536.25 * 2 ** 20 and S.swap_used_bytes('total = 0.00M  used = 0.00M  free = 0.00M') == 0.0)


def t11_required(ck, H, spec):
    cp = S.capture_path_checks(H)
    held, ref = S.required_quantity_refusals(spec['required_quantities'], cp)
    ck('T11: every required quantity has its capture path on the code as committed', not ref and all(
        v['held'] for v in held.values()), {'refusals': ref, 'errors': cp.get('_errors')})
    ck('T11: the spec required quantities are the launcher map',
       spec['required_quantities'] == S.REQUIRED_QUANTITIES)
    saved = H.PER_CYCLE_TRAJECTORY_FIELDS
    try:
        H.PER_CYCLE_TRAJECTORY_FIELDS = tuple(f for f in saved if f != 'consecutive_converged_cycles')
        _h, ref = S.required_quantity_refusals(spec['required_quantities'], S.capture_path_checks(H))
    finally:
        H.PER_CYCLE_TRAJECTORY_FIELDS = saved
    ck('T11: consecutive_converged_cycles removed -> refuses naming k_star and would_certify_291_300',
       any('k_star' in r for r in ref) and any('would_certify_291_300' in r for r in ref), ref)
    saved = H.PER_CYCLE_RESPONSE_FIELDS
    try:
        H.PER_CYCLE_RESPONSE_FIELDS = tuple(f for f in saved if f != 'cycle_wall_s')
        _h, ref = S.required_quantity_refusals(spec['required_quantities'], S.capture_path_checks(H))
    finally:
        H.PER_CYCLE_RESPONSE_FIELDS = saved
    ck('T11: cycle_wall_s removed -> refuses naming per_cycle_trajectory and live_per_cycle_record',
       any('per_cycle_trajectory' in r for r in ref) and any('live_per_cycle_record' in r for r in ref), ref)
    _h, ref = S.required_quantity_refusals(spec['required_quantities'], S.capture_path_checks(H))
    ck('T11: restored -> holds again', not ref, ref)


def identifiers(*specs):
    out = set()
    for spec in specs:
        out |= set(spec['collision_scan']['identifiers'])
        out |= {os.path.basename(r) for r in spec['roots']['campaign_roots'].values()}
    return sorted(out)


def scan_for(paths_root, idents, extra_text=()):
    hits = []
    for root, _ds, names in os.walk(paths_root):
        for n in names + _ds:
            if any(i in n for i in idents):
                hits.append(os.path.join(root, n))
        for n in names:
            p = os.path.join(root, n)
            try:
                text = open(p, encoding='utf-8', errors='replace').read()
            except OSError:
                continue
            if any(i in text for i in idents):
                hits.append(p)
    for label, text in extra_text:
        if any(i in text for i in idents):
            hits.append(label)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real-spec', required=True)
    ap.add_argument('--smoke-spec', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--allow-draft', action='store_true')
    a = ap.parse_args()
    out = os.path.abspath(a.out_dir)
    os.makedirs(out)   # must not exist
    os.chdir(REPO)
    ck = Checks()
    res = {'schema': 'p515_s56_sp_launch_tests_v1', 'utc_start': datetime.now(timezone.utc).isoformat(),
           'git_head': S._git('rev-parse', 'HEAD').strip(), 'interpreter': sys.executable,
           'launcher_sha256': S._sha(os.path.join(REPO, S.SCRIPT)),
           'tests_sha256': S._sha(os.path.abspath(__file__)), 'error': None}
    try:
        H, T, M, C = S._modules()
        real, real_sha, real_rel = S.load_spec(a.real_spec, allow_draft=a.allow_draft)
        smoke, smoke_sha, smoke_rel = S.load_spec(a.smoke_spec, allow_draft=a.allow_draft)
        res['specs'] = {'real': {'path': real_rel, 'sha256': real_sha}, 'smoke': {'path': smoke_rel,
                                                                                  'sha256': smoke_sha}}
        ck('T0: the specs load (name = sha8, kinds real / smoke)', real['kind'] == 'real' and smoke['kind'] == 'smoke')
        t1_t2_t3(ck, real, real_sha, smoke, smoke_sha, a, H, T, M, out)
        t4_ceiling(ck, real, smoke, a, out)
        base = t5_t6_t7(ck, real, real_sha, real_rel, out)
        res['baseline_refusal_names_main_checkout'] = _names(base)
        res['signals'] = t8_signals(ck, a.smoke_spec, out, a.allow_draft)
        res['synthetic'] = t9_live(ck, C, out)
        t10_sampler(ck, M, out)
        t11_required(ck, H, real)
        idents = identifiers(real, smoke)
        res['identifier_scan'] = {'n_identifiers': len(idents), 'what': 'campaign ids and campaign root names of both '
                                                                         'specs (the collision-scan identifiers)'}
    except Exception as error:  # noqa: BLE001
        res['error'] = f'{type(error).__name__}: {error}'
        res['traceback'] = traceback.format_exc()
        traceback.print_exc()
        idents = None
    gd, zero = S.guards_report()
    gd['tests'] = {'label': GUARD.label, 'counts': dict(GUARD.counts), 'verify_0': GUARD.verify(0)}
    zero = zero and not gd['tests']['verify_0']
    ck('T12/guards: zero solves in this process (every installed guard at 0)', zero, gd)
    res['guards'] = gd
    res['checks'] = ck.items
    failed = sorted(k for k, v in ck.items.items() if not v['ok'])
    res['summary'] = {'n_checks': len(ck.items) + 1, 'n_pass': len(ck.items) - len(failed), 'failed': failed}
    import gate_result_io as GRIO
    text = GRIO.dumps(res, indent=1, sort_keys=True, default=GRIO.json_default_item)
    if idents:
        hits = scan_for(out, idents, extra_text=(('test record', text),))
        ok = not hits
        res['checks']['T12: no frozen identifier of the real or smoke roots in any test output'] = {'ok': ok,
                                                                                                   'detail': hits[:20]}
        _log(f'{"PASS" if ok else "FAIL"} T12: no frozen identifier of the real or smoke roots in any test output'
             + ('' if ok else f' -- {hits[:5]}'))
        if not ok:
            failed.append('T12')
        res['summary'] = {'n_checks': len(res['checks']), 'n_pass': len(res['checks']) - len(failed),
                          'failed': sorted(failed)}
        text = GRIO.dumps(res, indent=1, sort_keys=True, default=GRIO.json_default_item)
    with open(os.path.join(out, 'sp_launch_tests.json'), 'x', encoding='utf-8') as handle:
        handle.write(text)
    allok = res['error'] is None and not failed
    _log(f"{'PASS' if allok else 'FAIL'}: {res['summary']['n_pass']}/{res['summary']['n_checks']} checks; failed "
         f"{res['summary']['failed']}; error {res['error']}")
    return 0 if allok else 2


if __name__ == '__main__':
    sys.exit(main())
