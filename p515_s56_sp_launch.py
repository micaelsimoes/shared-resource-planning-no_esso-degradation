"""P5.15 S56 order 7b -- the SP FIXED-PLAN LAUNCHER at 2x flexibility price: one stochastic (SP) evaluation of one
fixed plan per launch, run to K = 300 with production's certification stop disabled, from a pinned clone.

Authority: TASKS.md S56 "Expert ruling on 81113fef, Decision 1" (no SP stopping criterion; every SP evaluation runs to
K = 300), author decision 2 (SP at 2x only: x0 -> n5_y2030_p1_e4 -> n7_y2025_p0.25_e1, each launch named by the
author), item 7a (Advisor design review, Planner-accepted: one new launcher reusing the probe's entry build and the
calibration launcher's signal handler / monitor / record code; pinned durable clone; 3-cycle smoke; run 1 alone).

REUSED BY IMPORT (never reimplemented):
  p515_s56_memory_probe (M)    `build_entry` (the SP entry: V-1 coupling COUPLING_V1_NOQ, cohort mode
                               'independent_units_all_node_years', TV in objective, ESSO slack 1e4, flex x2; the step 4
                               configuration via `p515_s56_ev_harness_tests._spec_like`), `TreeSampler` (subclassed:
                               this launcher's stop levels), `vmstat`, `swapusage`, `top_processes`, `rusage_v4`,
                               `read_record` (the probe's record read-backs, recorded beside), `lattice_key_check`;
                               the clone method of its `--export` (git clone --shared --no-checkout, detached checkout,
                               root-file byte identity, EXPORT_PROVENANCE.json) -- re-stated here without the overlay,
                               since this launcher is tracked at the clone commit.
  p515_s56_step4_calib (C)     `SigtermHandler` / `Terminated` (subclassed: + SIGHUP), `Monitor` (subclassed: its live
                               prefix gate `_check_file` / `_fire`), `TailReader`, `reference_items`,
                               `post_run_prefix_gate`, `_release_own_lock`, `collision_scan` (through a shim of this
                               spec's roots), `_check_holds`; the execute / finish structure of its
                               `execute_campaign` / `finish_record` (label, sampler and live record added).
  p515_s56_ev_harness_tests (T) `X0_STAGED`, `REF_UNIT`, `sp_declaration`, `COUPLING_V1_NOQ`.
  p515_s44_campaign_harness (H) `S56_CERTIFICATION_STOP_DISABLED_KEY` (cap 300, concurrency 1), freeze / lock /
                               evaluate / preconditions, every capture-path assertion. No harness, production or
                               formulation edit; no V-multiplier capture; no rho0_scale.

SPECS (one launcher, two frozen specs; `--freeze`):
  real   data/SRP1/Results/P515S56/sp2x_v1/frozen_sp2x_spec_v2_<sha8>.json        entries x0, n5_y2030_p1_e4,
         n7_y2025_p0.25_e1; cap 300; predictions sp2x_v2_predictions.json (sha256 pinned in the spec)
  smoke  data/SRP1/Results/P515S56/sp2x_smoke_v1/frozen_sp2x_smoke_spec_v2_<sha8>.json   the exact x0 entry at cap 3
         (the cap is in the eval key of an S56 EV-plan entry, so no collision); its cycles 1-3 are the live bitwise
         prefix reference of the real x0 run.

STOPS (declared in the spec; the monitor raises SIGINT in this process -- the harness interrupt path: SIGTERM and reap
the child, records so far kept):
  harness fault (exception, guard mismatch, child exit != 0) -- recorded; prefix mismatch (real x0, cycles 1-3, live);
  wall: elapsed > ceiling at any time, or projection > ceiling at every cycle k >= 20; tree RSS >= 28 GiB; swap used
  >= 16 GiB (sysctl vm.swapusage). Swap-outs >= 1 GiB since launch is a recorded FLAG, never a stop. A trigger that
  does not end the tree within 120 s falls back to the probe's `_stop_tree` (SIGTERM then SIGKILL every descendant).
  External SIGTERM / SIGHUP: the interrupt path, record written, exit 143 / 129.

LIVE PER-CYCLE RECORD (<main_dir>/<campaign_id>_live_per_cycle.jsonl; the harness writes per_cycle_record.jsonl only at
the end): observation times of the capture / response / INFO lines, production cycle_wall_s and child rss_bytes
(per_cycle_response.jsonl), tree RSS, tail flag (round records all at the tail tolerance), stable count / cycle
convergence / would-certify (the cycle INFO print), Boyd primal / dual ratios per channel (the [ADMM RHO BOYD] prints),
IPOPT iterations per network solve (network_ipopt_solve_records_append.jsonl), child CPU vs wall, other processes
>= 1 GiB, compressor, swap, IPOPT log-directory and eval-dir bytes. Reports at cycles 20 and 50 (projected wall, RSS
plateau, disk projection, residual trends) into the launcher log and the record. Build, initialisation-round and
terminal-phase walls in the launcher record.

MODES
  --freeze --kind real|smoke --scratch D [--out-dir D2] [--draft]   main checkout, zero solves (D2 / --draft: a draft
                                                                      outside the data tree, test use only)
  --export --commit C --dest D                                       main checkout, zero solves, no project import
  --preflight --spec S --entry E [--wall-ceiling-h H] [--allow-draft]  clone, zero solves: every pre-launch assertion
  --run --spec S --entry E [--wall-ceiling-h H]                      clone; THE SOLVED RUN; attached, alone, both
                                                                      streams captured by the caller
  --signal-test --spec S --out-dir D --signal TERM|HUP [--allow-draft]  TEST ONLY, zero solves, sleeper child
  --manifest --out F --dirs D [D ...]                                sha256 of every file (> 50 MB never committed)
Usage (clone root, canonical interpreter, attached, both streams captured):
  NLP_SOLVER_PATH=/usr/local/bin/ipopt LP_SOLVER_PATH=/Users/micaelsimoes/coin-or/dist/bin/clp <python> -u \\
      p515_s56_sp_launch.py --run --spec <spec> --entry x0 --wall-ceiling-h <author ceiling> > <stdout> 2> <stderr>
Objective convention: EUR of total discounted cost; gross = production gross_operational_cost (coupled entry:
settlement excluded in full, pin excluded, salvage separate); net = gross - TV credit; total_planning_cost_eur =
I(x) + gross(K) - TV(K).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 SP launcher (this process never solves)').install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from copy import deepcopy  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_sp_launch_v1'
SPEC_SCHEMA = 'p515_s56_sp_launch_spec_v1'
RES_REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
MAIN_CHECKOUT = '/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation'
PROVENANCE_FILE = 'EXPORT_PROVENANCE.json'
SOLVER_PATH = '/usr/local/bin/ipopt'
LP_SOLVER_PATH = '/Users/micaelsimoes/coin-or/dist/bin/clp'
INTERPRETER = '/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python'
GRID = 'srp1grid'
GIB = float(2 ** 30)
# Spec VERSION 2 (supersedes v1 real bcc4162a / smoke f2cc8aa4, never launched): the v1 preflight in the pinned clone
# refused on `s56_investment_equals_spec`, because `s56_investment.lattice_instance_sha256` hashes
# p516_lattice.describe(), whose 'sources' carry ABSOLUTE paths, so it differs per checkout (eval key, candidate key and
# I(x) were equal). v2 compares s56_investment without that field and records both values (`investment_view`). The
# main dirs stay sp2x_v1 / sp2x_smoke_v1 (the roots the order names; v1's specs stay there, unchanged); the campaign ids,
# roots, spec and predictions names carry v2.
VERSION = 2
KINDS = {
    'real': {'main_dir': os.path.join(RES_REL, 'sp2x_v1'), 'spec_prefix': f'frozen_sp2x_spec_v{VERSION}_',
             'campaign_tag': f's56sp2x_v{VERSION}', 'cap': 300,
             'entries': ('x0', 'n5_y2030_p1_e4', 'n7_y2025_p0.25_e1'),
             'predictions': f'sp2x_v{VERSION}_predictions.json',
             'predecessor': {'name': 'frozen_sp2x_spec_v1_bcc4162a.json',
                             'sha256': 'bcc4162a11272c8b0f7871b5c7bf9a602ac2aeaf3eb0ba91ed943892df9b3492'}},
    'smoke': {'main_dir': os.path.join(RES_REL, 'sp2x_smoke_v1'), 'spec_prefix': f'frozen_sp2x_smoke_spec_v{VERSION}_',
              'campaign_tag': f's56sp2xsmoke_v{VERSION}', 'cap': 3, 'entries': ('x0',), 'predictions': None,
              'predecessor': {'name': 'frozen_sp2x_smoke_spec_v1_f2cc8aa4.json',
                              'sha256': 'f2cc8aa43a7e857a002d2a8c5d96c22684b89e076d463266c1db8e4930508b76'}},
}
PATH_DEPENDENT_INVESTMENT_FIELDS = ('lattice_instance_sha256',)


def investment_view(inv):
    """s56_investment without its checkout-path-dependent field(s) (see VERSION 2 above)."""
    return {k: v for k, v in (inv or {}).items() if k not in PATH_DEPENDENT_INVESTMENT_FIELDS}
DRAFT_PREFIX = 'draft_'
# the three fixed plans, as staged plans (every other node-year zero); x0 and the unit are the EV harness tests' forms
N5_Y2030_P1_E4 = {'5': {'2030': [1.0, 4.0]}}
# the EV records whose I(x) each plan's I(x) must equal (2x, settled; committed)
EV_I_REFERENCE = {
    'x0': os.path.join(RES_REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1',
                       'evaluation_record.json'),
    'n5_y2030_p1_e4': os.path.join(RES_REL, 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                                   '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x', 'evaluation_record.json'),
    'n7_y2025_p0.25_e1': os.path.join(RES_REL, 'pilot_ev_v1', 'launches', 'launch_001', 'evals',
                                      'fe40736832cfbdba_unit_i1', 'evaluation_record.json'),
}
PROBE_RECORD = os.path.join(RES_REL, 'memory_probe_v1', 'srp1grid', 'memory_probe_srp1grid.json')
EXPECTED_CASE_SHA_PREFIX = '71d34849'
EXPECTED_SCENARIO_CHECKSUM_PREFIX = '73d0a230'
# stops / flags / monitor (declared in the spec; the launcher reads them from the spec at run time)
STOP_TREE_RSS_GIB = 28.0
STOP_SWAP_USED_GIB = 16.0
FLAG_SWAPOUT_GIB = 1.0
PROJECTION_FROM_CYCLE = 20
REPORT_CYCLES = (20, 50)
FALLBACK_KILL_AFTER_S = 120.0
POLL_S = 5.0
SAMPLE_S = 5.0
MIN_FREE_DISK_GIB = 21.0          # 3 x the upper disk prediction (7 GiB)
SMOKE_CEILING_H = 1.5             # the smoke's wall ceiling (spec-fixed; Planner authorised the smoke at ~0.5 h)
PREFIX_CYCLES = 3
PREFIX_EXCLUDED_KEYS = ('cycle_wall_s', 'rss_bytes', 'ru_maxrss_bytes', 'response_capture_s', 'capture_s', 'log_path',
                        'log_bytes', 'utc', 'pid', 'timestamp_utc', 'wall_s')   # = calibration spec v5 prefix_gate
EXIT_SIGNAL = {'SIGTERM': 143, 'SIGHUP': 129}
MAX_COMMIT_BYTES = 50 * 2 ** 20
COMMIT_EXCLUDED_SUFFIXES = ('.pkl', '.xlsx', '.pdf', '.png', '.nl')
COMMIT_EXCLUDED_PARTS = ('/scratch', '/planning_read/', '/results/', '/esso_capture/')


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} [S56 SP launch] {msg}', flush=True)


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _git(*args, cwd=HERE, binary=False, check=True):
    out = subprocess.run(['git', *args], cwd=cwd, capture_output=True, check=check)
    return out.stdout if binary else out.stdout.decode()


def _load(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as handle:
        return [json.loads(t) for t in handle if t.strip()]


def write_json(path, obj):
    import gate_result_io as GRIO
    with open(path, 'x', encoding='utf-8') as handle:
        GRIO.dump(obj, handle, indent=1, sort_keys=True, default=GRIO.json_default_item)


def append_jsonl(path, obj):
    import gate_result_io as GRIO
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(GRIO.dumps(obj, sort_keys=True, default=GRIO.json_default_item) + '\n')
        handle.flush()


def _modules():
    """The reused modules (each installs its own permitted=() guard at import; verified at 0 with ours)."""
    import p515_s44_campaign_harness as H
    import p515_s56_ev_harness_tests as T
    import p515_s56_memory_probe as M
    import p515_s56_step4_calib as C
    M.SCRIPT = SCRIPT   # M.TreeSampler classifies the process whose command names M.SCRIPT as 'launcher'
    return H, T, M, C


def guards_report():
    out = {'own': {'label': GUARD.label, 'counts': dict(GUARD.counts), 'verify_0': GUARD.verify(0)}}
    for name in ('p515_s56_ev_harness_tests', 'p515_s56_memory_probe', 'p515_s56_step4_calib', 'p515_s56_step4_smoke',
                 'p515_s56_step4_main'):
        mod = sys.modules.get(name)
        g = getattr(mod, 'GUARD', None) if mod is not None else None
        if g is not None:
            out[name] = {'label': g.label, 'counts': dict(g.counts), 'verify_0': g.verify(0)}
    return out, all(not v['verify_0'] for v in out.values())


# ======================================================================================================================
#  the entries (the probe's SP construction with the plan injected and the certification stop disabled)
# ======================================================================================================================
def plan_of(name, T):
    return {'x0': deepcopy(T.X0_STAGED), 'n5_y2030_p1_e4': deepcopy(N5_Y2030_P1_E4),
            'n7_y2025_p0.25_e1': deepcopy(T.REF_UNIT)}[name]


def label_of(name):
    return name.replace('.', '_') + '_sp2x'


def campaign_id_of(kind_tag, name):
    return f"{kind_tag}_{name.replace('.', '_')}"


def construct(name, cap, H, T, M):
    """(derived, cfg, required, options) for entry `name`: `M.build_entry(T, H, 'srp1grid')` (the probe's SP entry and
    configuration), its staged plan REPLACED by the entry's plan, plus the certification-stop key True. The cfg name is
    replaced (the name enters no key)."""
    derived, cfg, required, _probe_plan, options = M.build_entry(T, H, GRID)
    options = deepcopy(options)
    options[H.S56_STAGED_INVESTMENT_KEY] = plan_of(name, T)
    options[H.S56_CERTIFICATION_STOP_DISABLED_KEY] = True
    cfg = deepcopy(cfg)
    cfg['name'] = (f'S56 SP 2x fixed plan ({name}): corrected SP, V-1 per-scenario coupling, alpha 0, cohort all '
                   f'node-years, TV, slack 1e4, flex x2, certification stop disabled, cap {cap}')
    return derived, cfg, required, options


def options_differ_from_probe_only_by(options, H, T, M):
    """The keys on which `options` differ from the probe's entry options (expected: the plan and the stop key)."""
    _d, _c, _r, _p, probe = M.build_entry(T, H, GRID)
    keys = sorted(set(options) | set(probe))
    return [k for k in keys if json.dumps(options.get(k), sort_keys=True) != json.dumps(probe.get(k), sort_keys=True)]


def scratch_freeze(H, root, campaign_id, label, options, cfg, cap, required, authority):
    """A zero-solve harness freeze into a scratch root: the entry's candidate key, eval key, eval dir, canonical and
    s56_investment as the harness computes them."""
    spec_path, csha, cspec = H.freeze_campaign_spec(root, campaign_id, [(label, None, options)], cfg, cap, 1, authority,
                                                    required_consecutive_cycles=required,
                                                    extra={'scratch_freeze': True, 'campaign_script': SCRIPT})
    e = cspec['candidates'][0]
    return {'campaign_spec': os.path.relpath(spec_path, HERE), 'campaign_spec_sha256': csha,
            'candidate_key': e['key'], 'eval_key': e['eval_key'], 'eval_dir': e['eval_dir'], 'canonical': e['canonical'],
            's56_investment': e.get('s56_investment'), 's56_cycle_cap_keyed': e.get('s56_cycle_cap_keyed'),
            'working_dir_ids_pattern': 'H.eval_ids(campaign_id, eval_key)'}, cspec, e


def pinned_code(cwd=HERE, rev='HEAD'):
    """sha256 of every root-level tracked *.py at `rev` (read from the working tree; `dirty` lists those that differ
    from `git show rev:file`)."""
    names = [p for p in _git('ls-tree', '--name-only', rev, cwd=cwd).splitlines() if p.endswith('.py')]
    pins, dirty = {}, []
    for rel in sorted(names):
        path = os.path.join(cwd, rel)
        if not os.path.isfile(path):
            dirty.append(f'{rel}: missing')
            continue
        pins[rel] = _sha(path)
        if hashlib.sha256(_git('show', f'{rev}:{rel}', cwd=cwd, binary=True)).hexdigest() != pins[rel]:
            dirty.append(rel)
    return pins, dirty


def ipopt_identity(path=SOLVER_PATH):
    real = os.path.realpath(path)
    ver = subprocess.run([path, '--version'], capture_output=True, text=True).stdout.strip().splitlines()
    return {'path': path, 'realpath': real, 'sha256': _sha(real), 'version': ver[0] if ver else None}


# ======================================================================================================================
#  capture paths (rule eleven) and the required-quantity map
# ======================================================================================================================
REQUIRED_QUANTITIES = {
    'k_star': ['trajectory_fields.consecutive_converged_cycles', 'evaluator_functions.would_be_certification_cycle',
               'certification_stop_path'],
    'would_certify_291_300': ['trajectory_fields.cycle_convergence', 'trajectory_fields.local_solves_ok',
                              'trajectory_fields.consecutive_converged_cycles', 'tail.tail_state_file_written'],
    'tail_depth': ['tail.append_file_written_per_round', 'tail.compl_inf_tol_in_force_recorded',
                   'tail.tail_state_file_written'],
    'S_over_last_W': ['trajectory_fields.recourse', 'trajectory_fields.gross_operational_cost',
                      'trajectory_fields.terminal_salvage_value', 'evaluator_functions.f_series', 'bar_window_is_W'],
    'terminal_step_to_threshold': ['trajectory_fields.objective_change_abs', 'trajectory_fields.objective_tolerance',
                                   'trajectory_fields.objective_change_ratio', 'record_fields.rule_ten'],
    'total_planning_cost_eur': ['cost_breakdown', 'gross_settlement_excluded_in_full'],
    'per_cycle_trajectory': ['record_fields.per_cycle_record', 'response_fields', 'cycle_capture_path',
                             'coupling_fields'],
    'live_per_cycle_record': ['live_sources', 'response_fields', 'tail.append_file_written_per_round'],
}


def capture_path_checks(H):
    """Zero-solve checks of every capture path the SP evaluator and the live record need (imports production; never
    solves). Each value a bool or a dict of bools; an exception in a check is recorded as False with its message."""
    import inspect
    import p515_s56_search_driver as SD
    out, errors = {}, {}
    traj = set(H.PER_CYCLE_TRAJECTORY_FIELDS)
    out['trajectory_fields'] = {f: f in traj for f in (
        'cycle', 'local_solves_ok', 'recourse', 'gross_operational_cost', 'terminal_salvage_value',
        'objective_change_abs', 'objective_tolerance', 'objective_change_ratio', 'cycle_convergence',
        'consecutive_converged_cycles', 'boyd_all_pass', 'boyd_v_primal_ratio', 'boyd_v_dual_ratio',
        'boyd_pf_primal_ratio', 'boyd_pf_dual_ratio', 'boyd_ess_primal_ratio', 'boyd_ess_dual_ratio')}
    out['response_fields'] = {f: f in set(H.PER_CYCLE_RESPONSE_FIELDS) for f in ('cycle_wall_s', 'rss_bytes',
                                                                                  'response_cycle')}
    out['response_fields']['file_name'] = H.PER_CYCLE_RESPONSE_FILE == 'per_cycle_response.jsonl'
    out['coupling_fields'] = {f: f in set(H.PER_CYCLE_INTERFACE_COUPLING_FIELDS) for f in (
        'interface_coupling_active', 'interface_coupling_aa_forced_off',
        'gross_operational_cost_settlement_excluded_in_full')}
    try:
        rec_src = inspect.getsource(H.build_evaluation_record)
        out['record_fields'] = {'rule_ten': "'rule_ten'" in inspect.getsource(H),
                                'per_cycle_record': 'per_cycle_record.jsonl' in inspect.getsource(H),
                                'certification': "'certification'" in rec_src, 'cycles_run': "'cycles_run'" in rec_src,
                                'solve_profile': "'solve_profile'" in rec_src}
    except Exception as error:  # noqa: BLE001
        out['record_fields'] = False
        errors['record_fields'] = f'{type(error).__name__}: {error}'
    try:
        out['tail'] = {
            'tail_state_file_written': 'CONVERGENCE_DEPTH_TAIL_STATE_FILE' in inspect.getsource(
                H.persist_convergence_depth_capture),
            'append_file_written_per_round': H.NETWORK_IPOPT_SOLVE_RECORDS_APPEND_FILE
            == 'network_ipopt_solve_records_append.jsonl' and 'records_path' in inspect.getsource(
                H.ConvergenceDepthAppender),
            'compl_inf_tol_in_force_recorded': "'compl_inf_tol_in_force'" in open(os.path.join(HERE, 'network.py'),
                                                                                   encoding='utf-8').read(),
            'iterations_recorded': "record['iterations']" in open(os.path.join(HERE, 'network.py'),
                                                                   encoding='utf-8').read()}
    except Exception as error:  # noqa: BLE001
        out['tail'] = False
        errors['tail'] = f'{type(error).__name__}: {error}'
    out['cost_breakdown'] = {f: f in set(H.S56_COST_BREAKDOWN_FIELDS) for f in (
        'investment_cost_eur', 'gross_operational_cost_eur', 'terminal_value_credit_eur', 'total_planning_cost_eur',
        'leak_detector')}
    out['gross_settlement_excluded_in_full'] = (
        H.S56_CYCLE_CAPTURE_Q_PRIMARY.get(H.S56_CAPTURE_ARM_COUPLED) == 'settlement_excluded_in_full')
    out['bar_window_is_W'] = H.BAR_WINDOW == 10
    out['evaluator_functions'] = {n: callable(getattr(SD, n, None)) for n in ('would_be_certification_cycle',
                                                                              'f_series', 'bar_at')}
    try:
        H.assert_s56_certification_stop_path({'tail_enabled_for_this_run': True}, 10)
        out['certification_stop_path'] = True
    except Exception as error:  # noqa: BLE001
        out['certification_stop_path'] = False
        errors['certification_stop_path'] = f'{type(error).__name__}: {error}'
    try:
        H.assert_s56_cycle_capture_path()
        out['cycle_capture_path'] = True
    except Exception as error:  # noqa: BLE001
        out['cycle_capture_path'] = False
        errors['cycle_capture_path'] = f'{type(error).__name__}: {error}'
    try:
        with open(os.path.join(HERE, 'shared_resources_planning.py'), encoding='utf-8') as handle:
            srp = handle.read()
        out['live_sources'] = {'boyd_print': "[ADMM RHO BOYD]" in srp and 'primal_ratio=' in srp
                               and 'dual_ratio=' in srp,
                               'stable_cycles_print': "Stable cycles = " in srp,
                               'cycle_info_print': 'ADMM cycle ' in srp,
                               'parser_matches_probe_log': _parser_selftest()}
    except Exception as error:  # noqa: BLE001
        out['live_sources'] = False
        errors['live_sources'] = f'{type(error).__name__}: {error}'
    out['_errors'] = errors
    return out


def required_quantity_refusals(required, checks):
    """C._check_holds over each quantity's checks; a refusal names the quantity and the failing checks."""
    import p515_s56_step4_calib as C
    held, refusals = {}, []
    for quantity, paths in sorted(required.items()):
        missing = [p for p in paths if not C._check_holds(checks, p)]
        held[quantity] = {'checks': list(paths), 'held': not missing, 'missing': missing}
        if missing:
            refusals.append(f'required quantity {quantity}: capture-path check(s) {missing} do not hold')
    if not required:
        refusals.append('the spec declares no required_quantities')
    return held, refusals


# ======================================================================================================================
#  live parsing of the child's files
# ======================================================================================================================
RE_INFO = re.compile(r'ADMM cycle (\d+) \|.*Stable cycles = (\d+)/(\d+)')
RE_BOYD = re.compile(r'\[ADMM RHO BOYD\] (V|PF|ESS) \|.*?primal_ratio=([^ |]+) \| dual_ratio=([^ |]+)')


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


class TextTail:
    """Incremental reader of a growing text file: complete lines only."""

    def __init__(self, path):
        self.path, self.offset, self.buf = path, 0, b''

    def new_lines(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, 'rb') as handle:
            handle.seek(self.offset)
            data = handle.read()
        self.offset += len(data)
        self.buf += data
        parts = self.buf.split(b'\n')
        self.buf = parts[-1]
        return [p.decode('utf-8', errors='replace') for p in parts[:-1]]


class StdoutParser:
    """The cycle INFO print (stable count) and the [ADMM RHO BOYD] prints preceding it, per cycle."""

    def __init__(self):
        self.pending = {}
        self.cycles = {}

    def feed(self, line, t):
        m = RE_BOYD.search(line)
        if m:
            self.pending[m.group(1)] = {'primal_ratio': _float(m.group(2)), 'dual_ratio': _float(m.group(3))}
            return None
        m = RE_INFO.search(line)
        if m:
            k = int(m.group(1))
            self.cycles[k] = {'stable': int(m.group(2)), 'length_in_force': int(m.group(3)), 't_obs': t,
                              'boyd': dict(self.pending)}
            self.pending = {}
            return k
        return None


def _parser_selftest():
    """The parser on two lines of the probe's committed srp1grid child log (format check; zero solves)."""
    p = StdoutParser()
    p.feed('[ADMM RHO BOYD] V | r=2.985099e+00 | s=2.218887e-02 | eps_pri=3.399033e-03 | eps_dual=2.954477e-04 | '
           'primal_ratio=8.782202e+02 | dual_ratio=7.510254e+01 | dual_ratio_balance=7.510254e+01 | rho_before=7e-03',
           0.0)
    k = p.feed('[INFO]\t\t - ADMM cycle 1 | Primal (V max/mean | PF max/mean | ESS max/mean) = 0.18/0.08 | 1.1/0.4 | '
               '0.04/0.002 | Dual (V max/mean | PF max/mean | ESS max/mean) = 0.001/0.0004 | 0.39/0.09 | 0.0002/'
               '0.00001 | Recourse change = N/A (tol. N/A) | Stable cycles = 0/10 | Penalty actions (V/PF/ESS) = '
               'increased/held/exempt (fixed)', 1.0)
    return (k == 1 and p.cycles[1]['stable'] == 0 and p.cycles[1]['length_in_force'] == 10
            and p.cycles[1]['boyd'] == {'V': {'primal_ratio': 878.2202, 'dual_ratio': 75.10254}})


def dir_bytes(path):
    total = 0
    for root, _dirs, names in os.walk(path):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(root, n))
            except OSError:
                pass
    return total


def swap_used_bytes(text):
    m = re.search(r'used = ([0-9.]+)([KMGT])', text or '')
    if not m:
        return None
    return float(m.group(1)) * {'K': 2 ** 10, 'M': 2 ** 20, 'G': 2 ** 30, 'T': 2 ** 40}[m.group(2)]


def projection_s(t_launch, t1, tk, k, cap):
    """Projected child wall: elapsed to cycle k + the mean s/cycle over cycles 2..k x the cycles left (the terminal
    phase is NOT included: never measured for this key set before the smoke)."""
    mean = (tk - t1) / (k - 1)
    return (tk - t_launch) + mean * (cap - k), mean


# ======================================================================================================================
#  the sampler (M.TreeSampler with this launcher's stop levels) and the monitor (C.Monitor + the live record)
# ======================================================================================================================
def make_sampler_class(M):
    class SpTreeSampler(M.TreeSampler):
        """M.TreeSampler with the declared stops: tree RSS >= stop_rss, swap used >= stop_swap (both -> `on_trigger`,
        i.e. the monitor's interrupt path; the probe's `_stop_tree` after `fallback_s` if the tree is still alive);
        swap-outs since launch >= flag level is a FLAG only. `latest` holds the last sample."""

        def __init__(self, samples_path, on_trigger, stops, period_s=SAMPLE_S, fallback_s=FALLBACK_KILL_AFTER_S):
            super().__init__(samples_path, period_s=period_s)
            self.on_trigger = on_trigger
            self.stop_rss = stops['tree_rss_gib'] * GIB
            self.stop_swap = stops['swap_used_gib'] * GIB
            self.flag_swapout = stops['swapout_flag_gib'] * GIB
            self.fallback_s = fallback_s
            self.latest = None
            self.triggered = None
            self.flags = []
            self.max_swap_used = 0.0
            self.swap_reads = 0

        def check(self, s, swap_used):
            """The stop / flag decision for one sample (pure; tested). Returns the trigger reason or None."""
            if swap_used is not None:
                self.max_swap_used = max(self.max_swap_used, swap_used)
            if s['swapout_delta_bytes'] >= self.flag_swapout and not any(f['flag'] == 'swapout' for f in self.flags):
                self.flags.append({'flag': 'swapout', 'utc': s.get('utc'), 'swapout_delta_gib':
                                   s['swapout_delta_bytes'] / GIB})
            if self.triggered is not None:
                return None
            if s['tree_rss'] >= self.stop_rss:
                return f"tree RSS {s['tree_rss'] / GIB:.2f} GiB >= {self.stop_rss / GIB:.0f} GiB"
            if swap_used is not None and swap_used >= self.stop_swap:
                return f'swap used {swap_used / GIB:.2f} GiB >= {self.stop_swap / GIB:.0f} GiB'
            return None

        def run(self):
            M_ = sys.modules['p515_s56_memory_probe']
            while True:
                try:
                    s = self._sample()
                    self.latest = s
                    swap_used = swap_used_bytes(M_.swapusage())
                    self.swap_reads += 1
                    reason = self.check(s, swap_used)
                    if reason is not None:
                        self.triggered = {'reason': reason, 'utc': _utc(), 't': time.time()}
                        _log(f'SAMPLER STOP: {reason}')
                        self.on_trigger(reason)
                    elif (self.triggered is not None and self.stopped is None
                          and time.time() - self.triggered['t'] >= self.fallback_s
                          and len(self.me.children(recursive=True)) > 0):
                        self._stop_tree(f"fallback after {self.fallback_s:.0f} s: {self.triggered['reason']}", s)
                except Exception as error:  # noqa: BLE001 -- recorded
                    self.errors.append(f'{type(error).__name__}: {error}')
                if self._halt.wait(self.period_s):
                    return

        def stop(self):
            out = super().stop()
            out.update({'sp_stops': {'tree_rss_stop_gib': self.stop_rss / GIB, 'swap_used_stop_gib': self.stop_swap / GIB,
                                     'swapout_flag_gib': self.flag_swapout / GIB, 'fallback_s': self.fallback_s},
                        'sp_triggered': self.triggered, 'sp_flags': self.flags,
                        'max_swap_used_gib': self.max_swap_used / GIB, 'swap_reads': self.swap_reads})
            return out
    return SpTreeSampler


def make_monitor_class(C):
    class LiveMonitor(C.Monitor):
        """C.Monitor's live prefix gate (its `_check_file` over the reference items) + the live per-cycle record, the
        wall stops and the cycle-20/50 reports. `fire` goes through C.Monitor._fire (SIGINT to this process) only while
        `fire_armed` (the evaluation is running); a test passes `fire_action` instead."""

        def __init__(self, name, eval_dir, ref_dir, ref_items, prefix, cap, keys, rec, *, live_path, log_dir,
                     ceiling_s, required, tail_tol, n_network_per_round, sampler_ref=None, fire_action=None,
                     poll_s=POLL_S, projection_from=PROJECTION_FROM_CYCLE, report_cycles=REPORT_CYCLES):
            super().__init__(name, eval_dir, ref_dir, ref_items, prefix, cap, keys, None, rec)
            self.live_path, self.log_dir, self.ceiling_s = live_path, log_dir, ceiling_s
            self.required, self.tail_tol, self.n_network = required, tail_tol, n_network_per_round
            self.sampler_ref = sampler_ref or (lambda: None)
            self.fire_action = fire_action
            self.fire_armed = False
            self.poll_s = poll_s
            self.projection_from, self.report_cycles = projection_from, tuple(report_cycles)
            self.stdout_tail = TextTail(os.path.join(eval_dir, 'child_stdout.log'))
            self.resp_tail = C.TailReader(os.path.join(eval_dir, 'per_cycle_response.jsonl'))
            self.cap_tail = C.TailReader(os.path.join(eval_dir, 's56_cycle_capture.jsonl'))
            self.net_tail = C.TailReader(os.path.join(eval_dir, 'network_ipopt_solve_records_append.jsonl'))
            self.parser = StdoutParser()
            self.resp, self.capt, self.net = {}, {}, {}
            self.t_resp, self.t_capt = {}, {}
            self.emitted = []
            self.lines = {}
            self.reports = {}
            self.projections = []
            self.fires = []
            self.t_launch_obs = None
            self.child_pid = None

        # -- stops ------------------------------------------------------------------------------------------------
        def fire(self, reason):
            self.fires.append({'utc': _utc(), 'reason': reason})
            if self.fire_action is not None:
                self.fire_action(reason)
                return
            if self.fire_armed:
                self._fire(reason)
            else:
                _log(f'STOP condition after the evaluation returned (recorded only): {reason}')

        # -- the per-cycle record ----------------------------------------------------------------------------------
        def _poll_files(self):
            now = time.time()
            for line in self.stdout_tail.new_lines():
                self.parser.feed(line, now)
            for x in self.resp_tail.new_lines():
                k = x.get('response_cycle')
                if k is not None:
                    self.resp[k] = x
                    self.t_resp.setdefault(k, now)
            for x in self.cap_tail.new_lines():
                if not x.get('header') and x.get('cycle') is not None:
                    self.capt[x['cycle']] = {'tail_compl_inf_tol': x.get('tail_compl_inf_tol'),
                                             'captured': x.get('captured'), 'error': x.get('error')}
                    self.t_capt.setdefault(x['cycle'], now)
            for x in self.net_tail.new_lines():
                r = x.get('round')
                if r is not None:
                    self.net.setdefault(r, []).append({k: x.get(k) for k in (
                        'agent', 'network', 'year', 'day', 'attempt', 'iterations', 'exit', 'compl_inf_tol_in_force')})

        def _child_cpu(self):
            try:
                import psutil
                if self.child_pid is None:
                    launch = os.path.join(self.eval_dir, 'launch.json')
                    if os.path.exists(launch):
                        self.child_pid = C._load(launch).get('pid')
                if self.child_pid is None:
                    return None
                p = psutil.Process(self.child_pid)
                ct = p.cpu_times()
                cpu = ct.user + ct.system + getattr(ct, 'children_user', 0.0) + getattr(ct, 'children_system', 0.0)
                wall = time.time() - p.create_time()
                return {'cpu_s': cpu, 'wall_s': wall, 'cpu_over_wall': cpu / wall if wall > 0 else None,
                        'note': 'user + system + reaped children (IPOPT) of the harness child'}
            except Exception as error:  # noqa: BLE001
                return {'error': f'{type(error).__name__}: {error}'}

        def _outside(self):
            try:
                import psutil
                s = self.sampler_ref()
                tree = {r['pid'] for r in ((getattr(s, 'peak', None) or {}).get('processes') or [])}
                me = psutil.Process(os.getpid())
                tree |= {os.getpid()} | {p.pid for p in me.children(recursive=True)}
                rows = []
                for p in psutil.process_iter(['pid', 'name', 'memory_info']):
                    try:
                        if p.info['pid'] in tree or p.info['memory_info'].rss < GIB:
                            continue
                        rows.append({'pid': p.info['pid'], 'name': p.info['name'],
                                     'rss_gib': p.info['memory_info'].rss / GIB})
                    except Exception:  # noqa: BLE001
                        continue
                return sorted(rows, key=lambda r: -r['rss_gib'])
            except Exception as error:  # noqa: BLE001
                return [{'error': f'{type(error).__name__}: {error}'}]

        def _vm(self):
            M_ = sys.modules.get('p515_s56_memory_probe')
            try:
                v = M_.vmstat()
                sw = M_.swapusage()
                s = self.sampler_ref()
                return {'compressor_occupied_gib': v['compressor_occupied_gib'],
                        'free_plus_inactive_gib': v['free_plus_inactive_gib'], 'swapusage': sw,
                        'swap_used_bytes': swap_used_bytes(sw),
                        'swapout_delta_bytes': ((getattr(s, 'latest', None) or {}).get('swapout_delta_bytes'))}
            except Exception as error:  # noqa: BLE001
                return {'error': f'{type(error).__name__}: {error}'}

        def cycle_line(self, k):
            info = self.parser.cycles.get(k) or {}
            resp = self.resp.get(k) or {}
            recs = self.net.get(k) or []
            its = [r['iterations'] for r in recs if isinstance(r.get('iterations'), int)]
            s = self.sampler_ref()
            latest = getattr(s, 'latest', None) or {}
            peak = getattr(s, 'peak', None) or {}
            stable = info.get('stable')
            line = {
                'cycle': k, 'utc_emitted': _utc(),
                't_obs_epoch': {'capture_line': self.t_capt.get(k), 'response_line': self.t_resp.get(k),
                                'info_line': info.get('t_obs')},
                'cycle_wall_s': resp.get('cycle_wall_s'), 'child_rss_bytes': resp.get('rss_bytes'),
                'child_ru_maxrss_bytes': resp.get('ru_maxrss_bytes'),
                'response_captured': resp.get('response_captured'),
                'tree_rss_bytes': latest.get('tree_rss'), 'tree_rss_peak_bytes_so_far': peak.get('tree_rss'),
                'stable_cycles': stable, 'length_in_force': info.get('length_in_force'),
                'cycle_convergence': (stable >= 1) if isinstance(stable, int) else None,
                'would_certify': (stable >= self.required) if isinstance(stable, int) else None,
                'boyd': info.get('boyd'),
                'tail': {'round_records_n': len(recs), 'expected_n': self.n_network,
                         'engaged': bool(recs) and all(r.get('compl_inf_tol_in_force') == self.tail_tol
                                                       for r in recs),
                         'capture_tail_compl_inf_tol_next': (self.capt.get(k) or {}).get('tail_compl_inf_tol')},
                'ipopt': {'n': len(recs), 'iterations': [r.get('iterations') for r in recs],
                          'sum': sum(its) if its else None, 'max': max(its) if its else None,
                          'median': sorted(its)[len(its) // 2] if its else None,
                          'non_optimal': sum(1 for r in recs if r.get('exit') != 'Optimal Solution Found.'),
                          'non_primary_attempts': sum(1 for r in recs if r.get('attempt') != 'primary')},
                'capture_ok': (self.capt.get(k) or {}).get('captured'),
                'child_cpu': self._child_cpu(), 'outside_ge_1gib': self._outside(), 'vm': self._vm(),
                'disk': {'log_dir_bytes': dir_bytes(self.log_dir) if self.log_dir else None,
                         'eval_dir_bytes': dir_bytes(self.eval_dir),
                         'free_bytes': shutil.disk_usage(self.eval_dir if os.path.exists(self.eval_dir)
                                                         else HERE).free},
            }
            return line

        def _emit_ready(self):
            for k in sorted(self.parser.cycles):
                if k in self.lines:
                    continue
                line = self.cycle_line(k)
                self.lines[k] = line
                self.emitted.append(k)
                append_jsonl(self.live_path, line)
                b = line['boyd'] or {}
                _log(f"cycle {k}: wall {line['cycle_wall_s']} s, tree RSS "
                     f"{(line['tree_rss_bytes'] or 0) / GIB:.2f} GiB, stable {line['stable_cycles']}, would-certify "
                     f"{line['would_certify']}, tail {line['tail']['engaged']}, ipopt it sum {line['ipopt']['sum']}, "
                     f"Boyd p/d V {(b.get('V') or {}).get('primal_ratio')}/{(b.get('V') or {}).get('dual_ratio')}")
                self._after_cycle(k)

        def _after_cycle(self, k):
            t1 = (self.lines.get(1) or {}).get('t_obs_epoch', {}).get('info_line')
            tk = self.lines[k]['t_obs_epoch']['info_line']
            if self.t_launch is not None and t1 is not None and tk is not None and k >= self.projection_from and k > 1:
                proj, mean = projection_s(self.t_launch, t1, tk, k, self.cap)
                p = {'cycle': k, 'projected_s': proj, 'projected_h': proj / 3600.0, 'mean_s_per_cycle_2_to_k': mean,
                     'ceiling_h': self.ceiling_s / 3600.0, 'fires': proj > self.ceiling_s}
                self.projections.append(p)
                if p['fires']:
                    self.fire(f"projection {proj / 3600.0:.2f} h > ceiling {self.ceiling_s / 3600.0:.2f} h at cycle {k}")
            if k in self.report_cycles:
                self.reports[k] = self.report(k)
                _log(f'REPORT at cycle {k}: ' + json.dumps(self.reports[k], sort_keys=True, default=str))

        def report(self, k):
            L = self.lines
            t1 = (L.get(1) or {}).get('t_obs_epoch', {}).get('info_line')
            tk = L[k]['t_obs_epoch']['info_line']
            out = {'cycle': k, 'cap': self.cap}
            if self.t_launch is not None and t1 is not None and tk is not None and k > 1:
                proj, mean = projection_s(self.t_launch, t1, tk, k, self.cap)
                out['projected_wall'] = {'projected_h': proj / 3600.0, 'mean_s_per_cycle_2_to_k': mean,
                                         'elapsed_h': (tk - self.t_launch) / 3600.0,
                                         'definition': 'elapsed(k) + mean s/cycle over 2..k x (cap - k); terminal '
                                                       'phase not included', 'ceiling_h': self.ceiling_s / 3600.0}
            back = max(1, k - 10)
            r_k, r_b = L[k].get('tree_rss_bytes'), (L.get(back) or {}).get('tree_rss_bytes')
            out['rss_plateau'] = {'tree_rss_gib_at_k': (r_k or 0) / GIB, f'tree_rss_gib_at_{back}': (r_b or 0) / GIB,
                                  'growth_last_10': (r_k / r_b - 1.0) if r_k and r_b else None,
                                  'plateau_lt_2pct': (abs(r_k / r_b - 1.0) < 0.02) if r_k and r_b else None,
                                  'peak_tree_rss_gib_so_far': (L[k].get('tree_rss_peak_bytes_so_far') or 0) / GIB}
            lb_k, lb_b = L[k]['disk']['log_dir_bytes'], (L.get(back) or {}).get('disk', {}).get('log_dir_bytes')
            eb_k, eb_b = L[k]['disk']['eval_dir_bytes'], (L.get(back) or {}).get('disk', {}).get('eval_dir_bytes')
            if lb_k is not None and lb_b is not None and k > back:
                slope = ((lb_k - lb_b) + ((eb_k or 0) - (eb_b or 0))) / (k - back)
                out['disk_projection'] = {'bytes_per_cycle_last_10': slope,
                                          'projected_gib_at_cap': ((lb_k + (eb_k or 0)) + slope * (self.cap - k)) / GIB,
                                          'free_gib_now': L[k]['disk']['free_bytes'] / GIB}
            trend = {}
            for ch in ('V', 'PF', 'ESS'):
                a = ((L[k].get('boyd') or {}).get(ch) or {})
                b = (((L.get(back) or {}).get('boyd') or {}).get(ch) or {})
                trend[ch] = {'primal_ratio': [b.get('primal_ratio'), a.get('primal_ratio')],
                             'dual_ratio': [b.get('dual_ratio'), a.get('dual_ratio')]}
            out['residual_trends'] = {'cycles': [back, k], 'boyd': trend,
                                      'cycle_convergence_last_10': sum(1 for j in range(back + 1, k + 1)
                                                                       if (L.get(j) or {}).get('cycle_convergence')),
                                      'stable_at_k': L[k].get('stable_cycles')}
            return out

        def run(self):
            while not self.stop_event.is_set():
                try:
                    if self.t_launch is None and os.path.exists(os.path.join(self.eval_dir, 'launch.json')):
                        self.t_launch = os.path.getmtime(os.path.join(self.eval_dir, 'launch.json'))
                    for name in self.ref:
                        self._check_file(name)
                    if self.mismatches and not any(f['reason'].startswith('prefix') for f in self.fires):
                        self.fire(f'prefix differs: {self.mismatches[:3]}')
                    self._poll_files()
                    self._emit_ready()
                    if (self.t_launch is not None and time.time() - self.t_launch > self.ceiling_s
                            and not any(f['reason'].startswith('elapsed') for f in self.fires)):
                        self.fire(f'elapsed {(time.time() - self.t_launch) / 3600.0:.2f} h > ceiling '
                                  f'{self.ceiling_s / 3600.0:.2f} h')
                except Exception as error:  # noqa: BLE001 -- recorded; the monitor keeps going
                    self.errors.append(f'{type(error).__name__}: {error}')
                self.stop_event.wait(self.poll_s)

        def flush(self):
            """After the child ended: read the files once more and emit every remaining cycle."""
            try:
                self._poll_files()
                self._emit_ready()
            except Exception as error:  # noqa: BLE001
                self.errors.append(f'flush: {type(error).__name__}: {error}')

        def live_summary(self):
            out = self.summary()
            out.update({'live_record': os.path.relpath(self.live_path, HERE), 'n_cycle_lines': len(self.emitted),
                        'cycles_emitted_first_last': [self.emitted[0], self.emitted[-1]] if self.emitted else None,
                        'reports': self.reports, 'projections_last': self.projections[-3:],
                        'n_projections': len(self.projections), 'fires': self.fires,
                        'info_line_t_obs_epoch': {str(k): v['t_obs'] for k, v in sorted(self.parser.cycles.items())}})
            return out
    return LiveMonitor


def make_handler_class(C):
    class SignalHandler(C.SigtermHandler):
        """C.SigtermHandler for SIGTERM AND SIGHUP (the same semantics; the signal name recorded)."""
        SIGNALS = (signal.SIGTERM, signal.SIGHUP)

        def install(self):
            self.previous = {s: signal.signal(s, self._handle) for s in self.SIGNALS}
            return self

        def _handle(self, signum, frame):  # noqa: ARG002
            name = signal.Signals(signum).name
            self.received.append({'utc': _utc(), 'armed': self.armed, 'signal': name})
            _log(f'{name} received (armed {self.armed}; {len(self.received)} so far)')
            if self.armed:
                self.armed = False
                self.raised = _utc()
                raise C.Terminated(f'{name} received at {self.received[-1]["utc"]}')

        def summary(self):
            return {'installed': {signal.Signals(s).name: signal.getsignal(s) == self._handle for s in self.SIGNALS},
                    'received': list(self.received), 'n_received': len(self.received), 'raised_utc': self.raised}
    return SignalHandler


# ======================================================================================================================
#  the spec
# ======================================================================================================================
def spec_kind_of(spec):
    return spec['kind']


def load_spec(path, allow_draft=False):
    spec = _load(path)
    sha = _sha(path)
    base = os.path.basename(path)
    kind = spec.get('kind')
    if kind not in KINDS or spec.get('schema') != SPEC_SCHEMA:
        raise RuntimeError(f'spec {path}: not a {SPEC_SCHEMA} spec')
    prefixes = [KINDS[kind]['spec_prefix']] + ([DRAFT_PREFIX + KINDS[kind]['spec_prefix']] if allow_draft else [])
    tag = base.rsplit('_', 1)[-1].split('.')[0]
    if not any(base.startswith(p) for p in prefixes) or not sha.startswith(tag):
        raise RuntimeError(f'spec {path}: name / sha256 {sha[:8]} mismatch (accepted prefixes {prefixes})')
    if base.startswith(DRAFT_PREFIX) and not spec.get('draft'):
        raise RuntimeError(f'spec {path}: draft name without the draft flag')
    if spec.get('draft') and not allow_draft:
        raise RuntimeError(f'spec {path}: a draft spec (test use only)')
    return spec, sha, os.path.relpath(os.path.abspath(path), HERE)


def main_dir_abs(spec):
    return os.path.join(HERE, spec['roots']['main_dir'])


def campaign_root_abs(spec, name):
    return os.path.join(HERE, spec['entries'][name]['campaign_root'])


def launcher_record_path(spec, name):
    return os.path.join(main_dir_abs(spec), f"{spec['entries'][name]['campaign_id']}_launcher.json")


def freeze(args):
    """--freeze (main checkout; zero solves): the spec of `kind` (and, for real, its predictions file first)."""
    H, T, M, C = _modules()
    kind = args.kind
    K = KINDS[kind]
    draft = bool(args.draft)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(HERE, K['main_dir'])
    if draft and not args.out_dir:
        raise SystemExit('REFUSED: a draft needs --out-dir outside the data tree')
    if not draft and os.path.realpath(HERE) != os.path.realpath(MAIN_CHECKOUT):
        raise SystemExit('REFUSED: --freeze runs in the main checkout')
    scratch = os.path.abspath(args.scratch)
    if os.path.exists(scratch):
        raise SystemExit(f'REFUSED: scratch {scratch} exists')
    head = _git('rev-parse', 'HEAD').strip()
    pins, dirty = pinned_code()
    if dirty and not draft:
        raise SystemExit(f'REFUSED: pinned code differs from HEAD {head[:8]}: {dirty[:20]}')
    if (SCRIPT not in pins or 'p515_s56_sp_launch_tests.py' not in pins) and not draft:
        raise SystemExit('REFUSED: the launcher and its tests must be committed before the freeze')
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if f.startswith((K['spec_prefix'], DRAFT_PREFIX + K['spec_prefix']))]
    if existing:
        raise SystemExit(f'REFUSED: a spec of this kind exists in {out_dir}: {existing}')
    cap = K['cap']
    derived = T.sp_declaration(GRID)
    probe = _load(os.path.join(HERE, PROBE_RECORD))
    probe_derived = probe['configuration']['derived_instance']
    inst_checks = {
        'case_sha256_prefix': derived['case_sha256'].startswith(EXPECTED_CASE_SHA_PREFIX),
        'scenario_checksum_prefix': derived['scenario_checksum'].startswith(EXPECTED_SCENARIO_CHECKSUM_PREFIX),
        'equals_probe_record_declaration': json.dumps(derived, sort_keys=True) == json.dumps(probe_derived,
                                                                                            sort_keys=True),
        'case_file_hashes_to_declaration': _sha(os.path.join(HERE, derived['case_path'])) == derived['case_sha256'],
    }
    if not all(inst_checks.values()):
        raise SystemExit(f'REFUSED: instance checks {inst_checks}')
    authority = [
        'TASKS.md S56 "Expert ruling on 81113fef, Decision 1": no SP stopping criterion; every SP evaluation runs to '
        'K = 300',
        'TASKS.md S56 author decision 2 (commit 4824b75d): SP at 2x only -- x0, n5_y2030_p1_e4, the unit '
        '(n7_y2025_p0.25_e1); each launch named by the author',
        'TASKS.md S56 item 7a (Advisor design review, Planner-accepted): new launcher, pinned clone, 3-cycle smoke, '
        'run 1 alone; item 7b-1 (this build)',
    ]
    entries, scratch_records = {}, {}
    prev = None
    for i, name in enumerate(K['entries']):
        d2, cfg, required, options = construct(name, cap, H, T, M)
        if json.dumps(d2, sort_keys=True) != json.dumps(derived, sort_keys=True):
            raise SystemExit('REFUSED: the probe construction gives another derived instance')
        diff = options_differ_from_probe_only_by(options, H, T, M)
        allowed = sorted({H.S56_STAGED_INVESTMENT_KEY, H.S56_CERTIFICATION_STOP_DISABLED_KEY})
        if not set(diff) <= set(allowed):
            raise SystemExit(f'REFUSED: options differ from the probe on {diff}')
        facts, _cs, centry = scratch_freeze(H, os.path.join(scratch, f'freeze_{kind}_{i}'), f'freeze_scratch_{i}',
                                            label_of(name), options, cfg, cap, required, authority)
        ref_path = EV_I_REFERENCE[name]
        ev = _load(os.path.join(HERE, ref_path))
        ev_inv = (ev.get('s56_investment') or {})
        inv = facts['s56_investment'] or {}
        i_check = {'ev_record': ref_path, 'ev_record_sha256': _sha(os.path.join(HERE, ref_path)),
                   'ev_lattice_label': ev_inv.get('lattice_label'), 'ev_investment_cost_eur': ev_inv.get(
                       'investment_cost_eur'), 'sp_lattice_label': inv.get('lattice_label'),
                   'sp_investment_cost_eur': inv.get('investment_cost_eur'),
                   'equal_bitwise': ev_inv.get('investment_cost_eur') == inv.get('investment_cost_eur'),
                   'label_equal': ev_inv.get('lattice_label') == inv.get('lattice_label') == name,
                   'ev_flex_price_multiplier': ev.get('flex_price_multiplier'),
                   'note': 'the EV record is on the EV twin case (lattice instance '
                           f"{(ev_inv.get('lattice_instance_sha256') or '')[:8]}); the SP lattice instance is "
                           f"{(inv.get('lattice_instance_sha256') or '')[:8]}"}
        if not (i_check['equal_bitwise'] and i_check['label_equal']):
            raise SystemExit(f'REFUSED: I(x) of {name} differs from its EV record: {i_check}')
        lk = M.lattice_key_check(H, centry, derived)
        if not lk['equal'] or lk['c5_reasons']:
            raise SystemExit(f'REFUSED: staged key of {name} != general lattice key or C5 reasons: {lk}')
        campaign_id = campaign_id_of(K['campaign_tag'], name)
        after = None if kind == 'smoke' else ('smoke x0 launcher record ok' if prev is None
                                              else f'{prev} launcher record ok')
        entries[name] = {
            'order': i + 1, 'label': label_of(name), 'campaign_id': campaign_id,
            'campaign_root': os.path.join(K['main_dir'], f'campaign_{campaign_id}'),
            'staged_plan': plan_of(name, T), 'options': options,
            'options_differ_from_probe_entry_only_by': diff,
            'expected': {k: facts[k] for k in ('candidate_key', 'eval_key', 'eval_dir', 'canonical', 's56_investment',
                                               's56_cycle_cap_keyed')},
            'investment_check': i_check, 'staged_key_check': {k: lk[k] for k in ('lattice_key', 'equal',
                                                                                 'lattice_label', 'c5_reasons')},
            'after': after,
        }
        scratch_records[name] = facts['campaign_spec']
        prev = name
    first = entries[K['entries'][0]]
    d0, cfg0, required0, opt0 = construct(K['entries'][0], cap, H, T, M)
    options_common = {k: v for k, v in opt0.items() if k != H.S56_STAGED_INVESTMENT_KEY}
    per_round = (1 + 3) * 3 * 4 + 3
    stops = {'tree_rss_gib': STOP_TREE_RSS_GIB, 'swap_used_gib': STOP_SWAP_USED_GIB, 'swapout_flag_gib': FLAG_SWAPOUT_GIB}
    spec = {
        'schema': SPEC_SCHEMA, 'kind': kind, 'version': VERSION, 'draft': draft,
        'predecessor': {'path': os.path.join(K['main_dir'], K['predecessor']['name']),
                        'sha256': K['predecessor']['sha256'],
                        'sha256_verified_at_freeze': _sha(os.path.join(HERE, K['main_dir'], K['predecessor']['name']))
                        == K['predecessor']['sha256'],
                        'relation': ('v1 (committed e6170060) NEVER launched: its preflight in the pinned clone '
                                     's56_sp_clone_e6170060 refused on s56_investment_equals_spec only -- '
                                     's56_investment.lattice_instance_sha256 hashes p516_lattice.describe(), whose '
                                     "'sources' carry absolute paths, so it differs per checkout (eval key, candidate "
                                     'key and I(x) equal). v2 = v1 with the launcher fix (investment_view), the code '
                                     'pins re-read, the campaign ids / roots / spec and predictions names carrying v2. '
                                     'Every other key is built by the same code from the same inputs')},
        'stage': (f"P5.15 S56 order 7b: SP fixed-plan evaluation at 2x, {'the 3-cycle SMOKE of the x0 entry' if kind == 'smoke' else 'three entries, one launch each, x0 first'}; "
                  f'certification stop disabled to the cap {cap}; concurrency 1; zero-solve launcher'),
        'authority': authority,
        'launcher': {'path': SCRIPT, 'tests': 'p515_s56_sp_launch_tests.py'},
        'code': {'code_commit': head, 'pins_sha256': pins, 'n_pins': len(pins),
                 'pin_rule': 'sha256 of every root-level tracked *.py at the code commit; at every preflight / launch '
                             'each pinned file in the clone must hash to its pin (code-drift refusal)'},
        'instance': {'grid': GRID, 'derived_instance': derived, 'checks': inst_checks,
                     'expected_prefixes': {'case_sha256': EXPECTED_CASE_SHA_PREFIX,
                                           'scenario_checksum': EXPECTED_SCENARIO_CHECKSUM_PREFIX},
                     'probe_record': {'path': PROBE_RECORD, 'sha256': _sha(os.path.join(HERE, PROBE_RECORD))}},
        'inputs_sha256': {rel: _sha(os.path.join(HERE, rel)) for rel in (
            derived['case_path'], T.SRP1GRID_SP_RECORD, H.CASE_FILE_REL, H.ESS_PARAMS_FILE_REL,
            derived['source_case_path'])},
        'configuration': cfg0, 'required_consecutive_cycles': required0,
        'aa': {'declaration': cfg0.get('case_file_anderson_acceleration'),
               'statement': 'the case-file AA declaration as in the probe / calibration; production FORCES AA OFF under '
                            'the per-scenario coupling: per_cycle_record field interface_coupling_aa_forced_off is '
                            'expected True on every cycle (recorded; the probe saw it on both of its cycles)'},
        'tail': cfg0.get('convergence_depth_tail'),
        'ageing_baseline': {'label': cfg0.get('ess_ageing_baseline_label'), 'value': cfg0.get('ess_ageing_baseline')},
        'options_common': options_common,
        'options_basis': ('p515_s56_memory_probe.build_entry(T, H, "srp1grid") entry options (V-1 coupling '
                          'COUPLING_V1_NOQ, cohort independent_units_all_node_years, TV in objective, ESSO slack 1e4, '
                          'flex x2) with the staged plan REPLACED by the entry plan and '
                          f'{H.S56_CERTIFICATION_STOP_DISABLED_KEY} True; no V-multiplier capture, no rho0_scale, no '
                          'interface_deviation_premium (alpha 0.0 production default)'),
        'cap': cap, 'concurrency': 1,
        'entries': entries,
        'scratch_freeze_note': 'expected keys from a zero-solve harness freeze into a scratch root outside the data tree '
                               '(campaign ids freeze_scratch_<i>; the eval key does not depend on the campaign id)',
        'solves': {'per_round': per_round, 'derivation': '(1 + n_dso) x n_years x n_days + n_esso_nodes = (1 + 3) x 3 '
                                                         'x 4 + 3', 'base_per_run': per_round * (cap + 1),
                   'per_run': 'base + every recovery retry actually attempted (the solve_profile identity)',
                   'launcher_parent': 0},
        'thread_caps': dict(H.THREAD_CAP_ENV),
        'interpreter': {'path': INTERPRETER, 'version': sys.version, 'freeze_ran_with': sys.executable},
        'ipopt': ipopt_identity(),
        'env_required': {'NLP_SOLVER_PATH': SOLVER_PATH, 'LP_SOLVER_PATH': LP_SOLVER_PATH},
        'roots': {'main_dir': K['main_dir'], 'campaign_roots': {n: e['campaign_root'] for n, e in entries.items()}},
        'clone': {'required': True, 'provenance_file': PROVENANCE_FILE,
                  'dest_pattern': '/Users/micaelsimoes/Projects/s56_sp_clone_<commit8>',
                  'method': f'{SCRIPT} --export (the memory probe clone method without overlay): git clone --shared '
                            '--no-checkout <main checkout> <dest>; git checkout --detach <commit>; root-level tracked '
                            'files byte-identical to git show; EXPORT_PROVENANCE.json'},
        'wall_ceiling': ({'source': 'spec', 'h': SMOKE_CEILING_H,
                          'basis': 'smoke authorised by the Planner as a smoke run (~0.5 h, TASKS 7a); the memory probe '
                                   'ran 2 cycles of this model in a 1,074 s child wall'}
                         if kind == 'smoke' else
                         {'source': 'argument', 'argument': '--wall-ceiling-h', 'required': True,
                          'basis': 'author-named per launch; --run refuses without it (no default)'}),
        'stops': {'harness_fault': 'an exception, a guard mismatch, a child exit != 0 (recorded)',
                  'prefix': ('real x0 only: cycles 1-3 differ from the smoke x0 (live; SIGINT, the harness interrupt '
                             'path)') if kind == 'real' else 'none (the smoke is the reference)',
                  'wall': f'elapsed > ceiling at any time; projection > ceiling at every cycle k >= '
                          f'{PROJECTION_FROM_CYCLE} (projection = elapsed(k) + mean s/cycle over 2..k x (cap - k), '
                          'terminal phase excluded)',
                  'memory': stops,
                  'memory_rule': f'tree RSS >= {STOP_TREE_RSS_GIB:g} GiB or swap used (sysctl vm.swapusage) >= '
                                 f'{STOP_SWAP_USED_GIB:g} GiB -> the interrupt path; the probe _stop_tree after '
                                 f'{FALLBACK_KILL_AFTER_S:g} s if the tree is still alive',
                  'signals': 'external SIGTERM / SIGHUP: the interrupt path, the lock released, the record written, '
                             'exit 143 / 129; one before the launch prevents the launch'},
        'flags': {'swapout_since_launch_gib': FLAG_SWAPOUT_GIB, 'note': 'recorded, never a stop (the probe stopped at '
                                                                        '1 GiB swap-out; this run does not)'},
        'monitor': {'poll_s': POLL_S, 'sample_s': SAMPLE_S, 'reports_at_cycles': list(REPORT_CYCLES),
                    'projection_from_cycle': PROJECTION_FROM_CYCLE,
                    'live_record': '<main_dir>/<campaign_id>_live_per_cycle.jsonl, one line per cycle (module '
                                   'docstring, LiveMonitor.cycle_line)',
                    'samples': '<main_dir>/<campaign_id>_samples.jsonl (M.TreeSampler, every sample_s)'},
        'prefix_gate': (None if kind == 'smoke' else {
            'entries': ['x0'], 'prefix_cycles': PREFIX_CYCLES,
            'reference': {'kind': 'smoke', 'entry': 'x0',
                          'resolution': f"the smoke spec (sp2x_smoke_v1, the only {KINDS['smoke']['spec_prefix']}* file) "
                                        'and its x0 launcher record (must be record_ok); the eval dir from that '
                                        'record; the reference file hashes recorded at launch'},
            'excluded_keys_declared_in_advance': list(PREFIX_EXCLUDED_KEYS),
            'files_live': ['s56_cycle_capture.jsonl', 'interface_duals_per_cycle.jsonl',
                           'network_ipopt_solve_records_append.jsonl'],
            'files_post_run': ['per_cycle_record.jsonl', 's56_cycle_capture.jsonl', 'interface_duals_per_cycle.jsonl',
                               'network_ipopt_solve_records_append.jsonl'],
            'equality': 'p515_s56_step4_calib.canon: json.dumps(sort_keys=True) with the excluded keys removed '
                        'recursively', 'on_difference': 'stop (live) and report'}),
        'sequence': ({} if kind == 'smoke' else {n: e['after'] for n, e in entries.items()}),
        'required_quantities': REQUIRED_QUANTITIES,
        'collision_scan': {'identifiers': [e['campaign_id'] for e in entries.values()],
                           'name_scan_root': RES_REL, 'predecessor_main_dirs': [],
                           'how': 'p515_s56_step4_calib.collision_scan through a shim of this spec (root absent for '
                                  'the entry launched; git grep -F of tracked data/ outside the own main dir; file '
                                  'names under the results tree outside it)',
                           'searched': 'tracked files under data/ (every type) outside the own main dir; file and '
                                       'directory names under data/SRP1/Results/P515S56 on disk outside it; the entry '
                                       'campaign root. Not searched: untracked file contents, other branches, '
                                       '.claude/worktrees/'},
        'disk': {'min_free_gib_at_launch': MIN_FREE_DISK_GIB, 'basis': '3 x the upper disk prediction (7 GiB)'},
        'objective_convention': ('EUR of total discounted cost. gross = production gross_operational_cost (coupled '
                                 'entry: settlement excluded in full, pin excluded, salvage separate); net = gross - TV '
                                 'credit; total_planning_cost_eur = I(x) + gross(K) - TV(K)'),
        'comparability': ('SP levels are NOT comparable with EV levels: AA is forced off under the coupling in SP, on '
                          'in EV. The defined comparison is within-SP dF(plan - x0) = F_SP(plan) - F_SP(x0), read '
                          'beside dF_EV = -182,404.11 EUR (n5_y2030_p1_e4 - x0, 2x settled, P5_15_S56_PHASE2X_REPORT.md)'
                          '; the EV thresholds (e_EV 17,494.05 EUR, S share 500 EUR) are reported, not tested'),
        'resolution_caveat': ('Expert ruling (TASKS S56, Decision 1): calibration entered the allowance but did not '
                              'settle; SP comparisons carry this resolution caveat; within ~3 kEUR of R unresolved'),
        'evidence_policy': {'max_commit_bytes': MAX_COMMIT_BYTES, 'rule': 'files > 50 MB (xlsx, sidecars, IPOPT logs) '
                            'are never committed; the evidence manifest hash-records them',
                            'excluded_suffixes': list(COMMIT_EXCLUDED_SUFFIXES)},
        'not_permitted': ['harness / production / driver / fixed-plan / calibration-launcher edits', 'detached runs',
                          'concurrent SP runs (run 1 alone)', 'cap changes', 'launching from a draft spec',
                          'overwriting committed artefacts', 'a launch not named by the author'],
    }
    if kind == 'real':
        pred = predictions_doc(first)
        ppath = os.path.join(out_dir, (DRAFT_PREFIX if draft else '') + K['predictions'])
        write_json(ppath, pred)
        spec['predictions'] = {'path': os.path.relpath(ppath, HERE), 'sha256': _sha(ppath)}
        if draft:
            sp = os.path.abspath(args.smoke_spec) if args.smoke_spec else None
        else:
            sdir = os.path.join(HERE, KINDS['smoke']['main_dir'])
            found = sorted(f for f in os.listdir(sdir) if f.startswith(KINDS['smoke']['spec_prefix'])) if \
                os.path.isdir(sdir) else []
            if len(found) != 1:
                raise SystemExit(f'REFUSED: freeze the smoke spec first (found {found})')
            sp = os.path.join(sdir, found[0])
        if sp:
            smoke = _load(sp)
            if json.dumps(smoke['entries']['x0']['options'], sort_keys=True) != json.dumps(
                    entries['x0']['options'], sort_keys=True):
                raise SystemExit('REFUSED: the smoke x0 options differ from the real x0 options')
            spec['prefix_gate']['reference']['smoke_spec'] = {'path': os.path.relpath(sp, HERE), 'sha256': _sha(sp),
                                                              'smoke_x0_options_equal': True}
    else:
        spec['predictions'] = {'statement': 'no prediction file (a smoke run); its checks are the launcher record '
                                            'checks (exit 0, cycles 3, solve count 204 exactly, read-backs)'}
    text = __import__('gate_result_io').dumps(spec, indent=1, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = os.path.join(out_dir, f"{DRAFT_PREFIX if draft else ''}{K['spec_prefix']}{digest[:8]}.json")
    with open(path, 'x', encoding='utf-8') as handle:
        handle.write(text)
    if _sha(path) != digest:
        raise RuntimeError('spec hash mismatch after write')
    gd, zero = guards_report()
    _log(f'frozen {os.path.relpath(path, HERE)} ({digest}); entries {list(entries)}; scratch freezes {scratch_records}; '
         f'guards zero {zero}')
    return 0 if zero else 2


def predictions_doc(x0_entry):
    return {
        'schema': 'p515_s56_sp2x_predictions_v1', 'utc': _utc(),
        'scope': f'the real x0 entry (spec v{VERSION}, main dir sp2x_v1), run alone (concurrency 1, no other campaign on the machine)',
        'source': 'Advisor design review (TASKS S56 item 7a), Planner-accepted; recorded before any SP run to K = 300',
        'instance': {'eval_key_expected': x0_entry['expected']['eval_key'],
                     'plan': x0_entry['staged_plan'], 'lattice_label': 'x0'},
        'objective_convention': 'EUR of total discounted cost; gross settlement-excluded in full; '
                                'total = I + gross(K) - TV(K)',
        'predictions': [
            {'id': 'P1', 'kind': 'margin', 'quantity': 'harness child wall (parent_view wall_s), hours',
             'range': [24.0, 30.0], 'central': 26.5,
             'basis': 'memory probe srp1grid (cap 2): cycle walls 452.0 s (cycle 1) and 307.6 s (cycle 2), build 131.7 '
                      's; 300 cycles at ~300-310 s/cycle ~ 25-26 h plus build, initialisation round and terminal phase; '
                      'the 37.7 h upper end of the pricing report is not supported (7a)'},
            {'id': 'P2', 'kind': 'margin', 'quantity': 'peak tree RSS (GiB = 2^30 bytes), and the cycle of its plateau',
             'range_gib': [17.0, 20.5], 'plateau_by_cycle': 50,
             'basis': 'probe: child RSS 12.38 / 12.81 GiB after cycles 1 / 2 (per_cycle_response rss_bytes), peak tree '
                      '15.03 GiB; growth x1.18-1.42 to a plateau by ~cycle 50 (7a)'},
            {'id': 'P3', 'kind': 'certification-status',
             'quantity': 'k* = the first cycle with consecutive_converged_cycles >= 10 (would-be certification)',
             'range': [150, 260], 'p_no_certification_by_300': 0.25,
             'fallback': 'the uncertified reporting form (Addendum 62): recorded, the campaign carries on',
             'basis': 'EV 2x certified at 119-185 cycles; SP converges more slowly (AA forced off under the coupling) '
                      '(7a)'},
            {'id': 'P4', 'kind': 'sign', 'statement': 'gross_SP(x0) >= 812,007,610.45 EUR',
             'reference': 'EV x0 settled F_set = 812,007,610.45 EUR (pilot x0_i1; I = 0, TV = 0; '
                          'P5_15_S56_PHASE2X_REPORT.md section 2)',
             'basis': 'Jensen: the expected recourse over the scenarios is >= the recourse at the expected profiles when '
                      'the recourse is convex in the profiles',
             'caveat': 'AC power flow is nonconvex, so Jensen is not guaranteed; and SP runs with AA forced off vs AA on '
                       'in EV (levels not comparable, see comparability)'},
            {'id': 'P5', 'kind': 'range (low confidence)', 'quantity': 'gross_SP(x0) at K = 300, EUR',
             'range_eur': [0.95e9, 1.15e9], 'confidence': 'low', 'basis': '7a'},
            {'id': 'P6', 'kind': 'identity', 'statement': 'TV = 0, I = 0, leak 0 EUR for x0',
             'basis': 'x0 builds no cohort: no salvage credit, no investment, no within-cohort leak'},
            {'id': 'P7', 'kind': 'margin', 'statement': '0 unrecovered local-solve failures',
             'basis': 'the EV 2x runs and the probe: 0 unrecovered'},
            {'id': 'P8', 'kind': 'margin', 'quantity': 'disk written by the run (eval dir + IPOPT log dir), GiB',
             'range_gib': [4.0, 7.0], 'basis': '7a'},
        ],
        'comparability': ('levels are not comparable with EV (AA forced off under the coupling in SP vs AA on in EV); '
                          'the defined comparison is within-SP dF(plan - x0), read beside dF_EV = -182,404.11 EUR '
                          '(n5_y2030_p1_e4 - x0, 2x settled); the EV thresholds (e_EV 17,494.05 EUR, S share) are '
                          'reported, not tested'),
        'resolution_caveat': ('no SP stopping criterion (Expert ruling); every SP evaluation runs to K = 300; comparisons '
                              'within ~3 kEUR of R are unresolved'),
    }


# ======================================================================================================================
#  --export (main checkout; zero solves; no project import)
# ======================================================================================================================
def export(a):
    repo = HERE
    if os.path.exists(a.dest):
        print(f'REFUSE: {a.dest} exists', flush=True)
        return 1
    commit = _git('rev-parse', a.commit, cwd=repo).strip()
    if subprocess.run(['git', 'cat-file', '-e', f'{commit}:{SCRIPT}'], cwd=repo, capture_output=True).returncode != 0:
        print(f'REFUSE: {SCRIPT} is not tracked at {commit}', flush=True)
        return 2
    subprocess.run(['git', 'clone', '--quiet', '--shared', '--no-checkout', repo, a.dest], check=True)
    subprocess.run(['git', '-c', 'advice.detachedHead=false', 'checkout', '--quiet', '--detach', commit], cwd=a.dest,
                   check=True)
    head = _git('rev-parse', 'HEAD', cwd=a.dest).strip()
    status = _git('status', '--porcelain', cwd=a.dest)
    root_tracked = [p for p in _git('ls-tree', '--name-only', commit, cwd=repo).splitlines()
                    if os.path.isfile(os.path.join(a.dest, p))]
    mismatch, root_files = [], {}
    for rel in root_tracked:
        sha_blob = hashlib.sha256(_git('show', f'{commit}:{rel}', cwd=repo, binary=True)).hexdigest()
        sha_file = _sha(os.path.join(a.dest, rel))
        root_files[rel] = sha_file
        if sha_blob != sha_file:
            mismatch.append(rel)
    inputs = {}
    for rel in (os.path.join(RES_REL, 'instances_v1', 'SRP1__s56_srp1grid_3x3.json'),
                os.path.join(RES_REL, 'instances_v1', 'instance_record.json'),
                os.path.join('data', 'SRP1', 'SRP1_params.json'),
                os.path.join('data', 'SRP1', 'SharedESS', 'SRP1_ESS_Params.json')):
        inputs[rel] = {'sha256_in_clone': _sha(os.path.join(a.dest, rel)),
                       'sha256_at_commit': hashlib.sha256(_git('show', f'{commit}:{rel}', cwd=repo,
                                                               binary=True)).hexdigest()}
    prov = {'export_commit': commit, 'head_in_clone': head, 'utc': _utc(),
            'method': ('git clone --shared --no-checkout <main checkout> <dest>; git checkout --detach <commit> '
                       '(the p515_s56_memory_probe --export method; no overlay: the launcher is tracked at the commit)'),
            'git_status_porcelain_after_checkout': status, 'clean': status.strip() == '',
            'root_tracked_files_sha256': root_files, 'root_files_differing_from_git_show': mismatch,
            'results_inputs': inputs, 'export_script': SCRIPT,
            'export_script_sha256_in_main_checkout': _sha(os.path.abspath(__file__)),
            'disk_free_bytes_after': shutil.disk_usage(a.dest).free}
    with open(os.path.join(a.dest, PROVENANCE_FILE), 'x', encoding='utf-8') as handle:
        json.dump(prov, handle, indent=1, sort_keys=True)
    ok = head == commit and status.strip() == '' and not mismatch and all(
        v['sha256_in_clone'] == v['sha256_at_commit'] for v in inputs.values())
    print(f'export {commit} -> {a.dest}: head {head}, clean {status.strip() == ""}, {len(root_files)} root files, '
          f'{len(mismatch)} differing, inputs equal {all(v["sha256_in_clone"] == v["sha256_at_commit"] for v in inputs.values())}; '
          f'free {prov["disk_free_bytes_after"] / GIB:.1f} GiB; ok {ok}', flush=True)
    return 0 if ok else 3


# ======================================================================================================================
#  pre-launch assertions (zero solves)
# ======================================================================================================================
def provenance(spec):
    out = {'here': HERE, 'interpreter': sys.executable, 'nlp_solver_path_env': os.environ.get('NLP_SOLVER_PATH'),
           'lp_solver_path_env': os.environ.get('LP_SOLVER_PATH')}
    bad = []
    path = os.path.join(HERE, PROVENANCE_FILE)
    if os.path.realpath(HERE) == os.path.realpath(MAIN_CHECKOUT):
        bad.append('provenance: running from the main checkout (the run needs the pinned clone)')
    if not os.path.exists(path):
        bad.append(f'provenance: {PROVENANCE_FILE} missing (not a provenance-recorded clone)')
        return out, bad
    prov = _load(path)
    out['export'] = {k: prov.get(k) for k in ('export_commit', 'utc', 'method', 'clean')}
    head = _git('rev-parse', 'HEAD').strip()
    out['git_head'] = head
    out['git_status_tracked'] = _git('status', '--porcelain', '--untracked-files=no')
    if head != prov.get('export_commit'):
        bad.append(f'provenance: HEAD {head} != export commit {prov.get("export_commit")}')
    if out['git_status_tracked'].strip():
        bad.append(f'provenance: tracked files modified in the clone: {out["git_status_tracked"][:300]}')
    return out, bad


def code_drift(spec):
    drift = []
    for rel, sha in sorted(spec['code']['pins_sha256'].items()):
        p = os.path.join(HERE, rel)
        if not os.path.isfile(p) or _sha(p) != sha:
            drift.append(rel)
    return drift


def resolve_ceiling(spec, given_h):
    """(ceiling_s, refusal or None): the smoke's from its spec; the real run's from the argument (required)."""
    wc = spec['wall_ceiling']
    if wc['source'] == 'spec':
        if given_h is not None:
            return None, f"wall_ceiling: the {spec['kind']} spec fixes the ceiling ({wc['h']} h); no argument accepted"
        return float(wc['h']) * 3600.0, None
    if given_h is None:
        return None, 'wall_ceiling: --wall-ceiling-h (author-named) is required for this launch; refused without it'
    if not (isinstance(given_h, float) and given_h > 0):
        return None, f'wall_ceiling: {given_h!r} is not a positive number of hours'
    return float(given_h) * 3600.0, None


def other_copies():
    ps = subprocess.run(['ps', '-A', '-o', 'pid=,command='], capture_output=True, text=True, check=True).stdout
    import p515_s44_campaign_harness as H
    mine = H._ancestor_pids()
    out = []
    for ln in ps.splitlines():
        tok = ln.split()
        if len(tok) < 2 or int(tok[0]) in mine:
            continue
        if any(os.path.basename(t) == SCRIPT for t in tok[1:6]) and '--run' in tok:
            out.append(ln.strip()[:300])
    return out


def record_ok(rec):
    rs = rec.get('result_summary') or {}
    pg = rec.get('prefix_gate_post_run')
    return (rec.get('error') is None and not rec.get('refusals') and rs.get('exit_0') is True
            and rs.get('reached_cap') is True and rs.get('solve_identity_holds') is True
            and (pg is None or pg.get('held') is True)
            and not (rec.get('monitor') or {}).get('fires')
            and not (rec.get('guards') or {}).get('any_failure')
            and not (rec.get('signals') or {}).get('n_received'))


def smoke_reference(spec):
    """The real x0's prefix reference: the smoke spec named by the real spec, its x0 launcher record (record_ok) and
    eval dir. Returns (info, refusal or None)."""
    ref = spec['prefix_gate']['reference']
    ss = ref.get('smoke_spec') or {}
    info = {'smoke_spec': ss}
    p = os.path.join(HERE, ss.get('path', ''))
    if not ss or not os.path.isfile(p) or _sha(p) != ss.get('sha256'):
        return info, 'prefix_reference: the smoke spec named by this spec is missing or its sha256 differs'
    smoke = _load(p)
    rp = launcher_record_path(smoke, 'x0')
    info['smoke_launcher_record_exists'] = os.path.exists(rp)   # its path names the smoke campaign id: not recorded here
    if not os.path.exists(rp):
        return info, 'prefix_reference: no smoke x0 launcher record (run the smoke first)'
    srec = _load(rp)
    info['smoke_record_ok'] = record_ok(srec)
    if not info['smoke_record_ok']:
        return info, 'prefix_reference: the smoke x0 launcher record is not ok (record_ok)'
    ed = os.path.join(HERE, srec['campaign']['eval_dir'])
    info['eval_dir'] = os.path.relpath(ed, HERE)
    missing = [n for n in spec['prefix_gate']['files_post_run'] if not os.path.exists(os.path.join(ed, n))]
    if missing:
        return info, f'prefix_reference: reference files missing {missing}'
    info['files_sha256'] = {n: _sha(os.path.join(ed, n)) for n in spec['prefix_gate']['files_post_run']}
    return info, None


def sequence_state(spec, name):
    """(state, refusal-for-run or None). Real entries run in order: x0 after the smoke (its prefix reference), each later
    entry after its predecessor's launcher record is ok."""
    if spec['kind'] == 'smoke':
        return {'requires': None}, None
    order = sorted(spec['entries'], key=lambda n: spec['entries'][n]['order'])
    i = order.index(name)
    if i == 0:
        info, why = smoke_reference(spec)
        return {'requires': 'smoke x0 record ok', **info}, why
    prev = order[i - 1]
    rp = launcher_record_path(spec, prev)
    st = {'requires': f'{prev} launcher record ok', 'record': os.path.relpath(rp, HERE), 'exists': os.path.exists(rp)}
    if not st['exists']:
        return st, f'sequence: {prev} has no launcher record (entries run in order {order})'
    st['ok'] = record_ok(_load(rp))
    return st, None if st['ok'] else f'sequence: {prev} launcher record is not ok'


def collision(spec, name, C):
    shim = {'collision_scan': spec['collision_scan'],
            'roots': {'main_dir': spec['roots']['main_dir'],
                      'campaign_roots': {C.PHASE: {name: campaign_root_abs(spec, name)}}}}
    return C.collision_scan(shim, name)


def extra_clean_files(spec_rel, spec):
    files = [SCRIPT, 'p515_s56_memory_probe.py', 'p515_s56_step4_calib.py', 'p515_s56_ev_harness_tests.py',
             'p515_s56_step4_smoke.py', 'p515_s56_step4_main.py', 'p515_s56_search_driver.py',
             'p515_s56_search_policy.py', 'p516_lattice.py', 'p513_solve_profile_guard.py', 'p515_s56_coupling_gates.py',
             spec_rel]
    if (spec.get('predictions') or {}).get('path'):
        files.append(spec['predictions']['path'])
    return tuple(files)


def prelaunch(spec, spec_sha, spec_rel, name, ceiling_h, mode):
    """Every pre-launch assertion (zero solves). mode 'run' | 'preflight' | 'test' ('test' skips nothing; the caller
    reads the named refusals). Returns (checks, refusals, status)."""
    H, T, M, C = _modules()
    checks, refusals = {}, []
    status = 'launchable'
    e = spec['entries'].get(name)
    if e is None:
        return checks, [f'entry: {name!r} is not in the spec {sorted(spec["entries"])}'], 'refused'
    prov, bad = provenance(spec)
    checks['provenance'] = prov
    refusals += bad
    drift = code_drift(spec)
    checks['code_drift'] = drift
    if drift:
        refusals.append(f'code_drift: {len(drift)} pinned file(s) differ from the spec: {drift[:10]}')
    for var, want in spec['env_required'].items():
        if os.environ.get(var) != want:
            refusals.append(f'env: {var} is {os.environ.get(var)!r}, not {want}')
    checks['interpreter'] = sys.executable
    if sys.executable != spec['interpreter']['path']:
        refusals.append(f"interpreter: {sys.executable} != {spec['interpreter']['path']}")
    try:
        ip = ipopt_identity(spec['ipopt']['path'])
        checks['ipopt'] = ip
        if ip['sha256'] != spec['ipopt']['sha256'] or ip['version'] != spec['ipopt']['version']:
            refusals.append(f'ipopt: binary sha256 / version differ from the spec: {ip}')
    except Exception as error:  # noqa: BLE001
        refusals.append(f'ipopt: {type(error).__name__}: {error}')
    for rel, sha in spec['inputs_sha256'].items():
        if not os.path.isfile(os.path.join(HERE, rel)) or _sha(os.path.join(HERE, rel)) != sha:
            refusals.append(f'inputs: {rel} missing or sha256 differs')
    try:
        derived, cfg, required, options = construct(name, spec['cap'], H, T, M)
        checks['reconstruction'] = {
            'derived_equal': json.dumps(derived, sort_keys=True) == json.dumps(spec['instance']['derived_instance'],
                                                                              sort_keys=True),
            'cfg_equal': json.dumps(cfg, sort_keys=True) == json.dumps(_cfg_of(spec, name), sort_keys=True),
            'options_equal': json.dumps(options, sort_keys=True) == json.dumps(e['options'], sort_keys=True),
            'required_equal': required == spec['required_consecutive_cycles'],
            'options_diff_vs_probe': options_differ_from_probe_only_by(options, H, T, M)}
        bad_r = [k for k in ('derived_equal', 'cfg_equal', 'options_equal', 'required_equal')
                 if checks['reconstruction'][k] is not True]
        if bad_r:
            refusals.append(f'reconstruction: {bad_r} differ from the spec')
    except Exception as error:  # noqa: BLE001
        refusals.append(f'reconstruction: {type(error).__name__}: {error}')
    root = campaign_root_abs(spec, name)
    checks['root_absent'] = not os.path.exists(root)
    if not checks['root_absent']:
        refusals.append(f'root_absent: the campaign root exists: {os.path.relpath(root, HERE)}')
    rp = launcher_record_path(spec, name)
    checks['launcher_record_absent'] = not os.path.exists(rp)
    if not checks['launcher_record_absent']:
        refusals.append(f'launcher_record_absent: {os.path.relpath(rp, HERE)} exists (write-once)')
    try:
        cs, cs_ref = collision(spec, name, C)
        checks['collision_scan'] = {k: v for k, v in cs.items() if isinstance(v, bool)}
        refusals += cs_ref
    except Exception as error:  # noqa: BLE001
        refusals.append(f'collision_scan: {type(error).__name__}: {error}')
    seq, why = sequence_state(spec, name)
    checks['sequence'] = seq
    if why:
        if mode == 'run':
            refusals.append(why)
        else:
            status = f"launchable_after ({seq.get('requires')}): {why}"
    others = other_copies()
    checks['other_copies_of_this_launcher'] = others
    if others:
        refusals.append(f'other_copies: another copy of this launcher is running: {others}')
    hp = H.check_campaign_preconditions(root, extra_clean_files=extra_clean_files(spec_rel, spec))
    checks['harness_preconditions'] = hp
    refusals += [f'harness_preconditions: {f}' for f in hp]
    try:
        cp = capture_path_checks(H)
        checks['capture_paths'] = cp
        held, rq = required_quantity_refusals(spec['required_quantities'], cp)
        checks['required_quantities'] = held
        refusals += rq
    except Exception as error:  # noqa: BLE001
        refusals.append(f'required_quantities: {type(error).__name__}: {error}')
    free = shutil.disk_usage(HERE).free
    checks['disk_free_gib'] = free / GIB
    if free < spec['disk']['min_free_gib_at_launch'] * GIB:
        refusals.append(f"disk: {free / GIB:.1f} GiB free < {spec['disk']['min_free_gib_at_launch']} GiB")
    ceiling_s, why = resolve_ceiling(spec, ceiling_h)
    checks['wall_ceiling_s'] = ceiling_s
    if why:
        if mode == 'run':
            refusals.append(why)
        else:
            checks['wall_ceiling_note'] = why
    _gd, zero = guards_report()
    checks['guards_zero'] = zero
    if not zero:
        refusals.append('guards: a solve was counted in the launcher process')
    return checks, refusals, ('refused' if refusals else status)


def _cfg_of(spec, name):
    cfg = deepcopy(spec['configuration'])
    cfg['name'] = (f'S56 SP 2x fixed plan ({name}): corrected SP, V-1 per-scenario coupling, alpha 0, cohort all '
                   f"node-years, TV, slack 1e4, flex x2, certification stop disabled, cap {spec['cap']}")
    return cfg


def preflight(args):
    spec, sha, rel = load_spec(args.spec, allow_draft=args.allow_draft)
    H, T, M, C = _modules()
    name = args.entry
    utc = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    out_dir = os.path.join(main_dir_abs(spec), 'preflight', f'{utc}_{name.replace(".", "_")}')
    os.makedirs(out_dir)
    checks, refusals, status = prelaunch(spec, sha, rel, name, args.wall_ceiling_h, 'preflight')
    # the eval key as the harness computes it now (zero-solve freeze into a scratch root inside the own main dir)
    try:
        e = spec['entries'][name]
        facts, cspec, centry = scratch_freeze(H, os.path.join(out_dir, 'scratch_freeze'), f'preflight_scratch',
                                              e['label'], e['options'], _cfg_of(spec, name), spec['cap'],
                                              spec['required_consecutive_cycles'], spec['authority'])
        checks['eval_key_equals_spec'] = facts['eval_key'] == e['expected']['eval_key']
        checks['candidate_key_equals_spec'] = facts['candidate_key'] == e['expected']['candidate_key']
        checks['s56_investment_equals_spec'] = json.dumps(investment_view(facts['s56_investment']),
                                                          sort_keys=True) == json.dumps(
            investment_view(e['expected']['s56_investment']), sort_keys=True)
        checks['s56_investment_path_dependent_fields'] = {
            f: {'spec': (e['expected']['s56_investment'] or {}).get(f), 'here': (facts['s56_investment'] or {}).get(f)}
            for f in PATH_DEPENDENT_INVESTMENT_FIELDS}
        for k in ('eval_key_equals_spec', 'candidate_key_equals_spec', 's56_investment_equals_spec'):
            if not checks[k]:
                refusals.append(f'{k}: False')
        s56plan = H.s56_child_declaration(cspec, centry)
        checklist = H.assert_s56_ev_plan_capture_path(s56plan)
        checks['ev_plan_capture_path'] = all(v for v in checklist.values() if isinstance(v, bool))
        if not checks['ev_plan_capture_path']:
            refusals.append('ev_plan_capture_path: a check is False')
    except Exception as error:  # noqa: BLE001
        refusals.append(f'scratch_freeze / ev_plan_capture_path: {type(error).__name__}: {error}')
    gd, zero = guards_report()
    if not zero:
        refusals.append('guards: a solve was counted')
    status = 'refused' if refusals else status
    res = {'schema': SCHEMA + '_preflight', 'utc': _utc(), 'spec': {'path': rel, 'sha256': sha}, 'kind': spec['kind'],
           'entry': name, 'status': status, 'refusals': refusals, 'checks': checks, 'guards': gd,
           'zero_solves': zero, 'script_sha256': _sha(os.path.abspath(__file__))}
    write_json(os.path.join(out_dir, 'preflight.json'), res)
    _log(f"PREFLIGHT {spec['kind']} {name}: {'PASS' if not refusals else 'FAIL'} status {status}; refusals {refusals}; "
         f"disk free {checks.get('disk_free_gib', 0):.1f} GiB; guards zero {zero}; -> "
         f"{os.path.relpath(os.path.join(out_dir, 'preflight.json'), HERE)}")
    return 0 if not refusals else 2


# ======================================================================================================================
#  one campaign (the calibration launcher's execute / finish structure; label, sampler and live record added)
# ======================================================================================================================
def execute(rec, cspec, csha, spec_path, root, label, monitor, sampler, handler, lock_path, H, C):
    records = None
    monitor.sigterm_handler = handler
    try:
        handler.arm()
        try:
            rec['lock'] = H.acquire_campaign_lock(cspec['campaign_id'], csha, lock_path=lock_path)
            _log(f"lock {rec['lock']}; campaign spec {os.path.relpath(spec_path, HERE)}; entry {label}")
            sampler.start()
            monitor.start()
            ctx = H.CampaignContext(root, spec_path, csha, cspec, log=_log)
            monitor.fire_armed = True
            try:
                records = H.evaluate([label], ctx)
            finally:
                monitor.fire_armed = False
            rec['batch_info'] = getattr(H.evaluate, 'last_batch_info', None)
        finally:
            handler.disarm()
    except BaseException as error:  # noqa: BLE001 -- a harness fault, a declared stop (SIGINT) or a signal, recorded
        monitor.fire_armed = False
        rec['error'] = {'error': f'{type(error).__name__}: {error}', 'traceback': traceback.format_exc()}
        _log(f'HARNESS FAULT / STOP: {rec["error"]["error"]}')
    rec['t_evaluate_returned_epoch'] = time.time()
    try:
        rec['lock_released'] = C._release_own_lock(lock_path)
    except Exception as error:  # noqa: BLE001
        rec['lock_released'] = False
        rec['lock_release_error'] = f'{type(error).__name__}: {error}'
    rec['lock_file_present_after_release'] = os.path.exists(lock_path)
    if monitor.ident is not None:
        time.sleep(min(monitor.poll_s, 5.0))
        monitor.stop_event.set()
        monitor.join(timeout=120)
        monitor.flush()
    rec['monitor'] = monitor.live_summary()
    rec['monitor_started'] = monitor.ident is not None
    if sampler.ident is not None:
        rec['memory'] = sampler.stop()
    rec['signals'] = handler.summary()
    return records


def walls(rec, eval_dir, memory, monitor):
    out = {}
    child = (memory or {}).get('harness_child') or {}
    first = (memory or {}).get('first_ipopt') or {}
    out['build_s'] = (first['create_time'] - child['create_time']) if first.get('create_time') and child.get(
        'create_time') else None
    out['build_definition'] = 'harness child creation -> first IPOPT process (the probe definition)'
    drained0 = None
    for ev in _jsonl(os.path.join(eval_dir, 'convergence_depth_append_events.jsonl')):
        if ev.get('event') == 'drained' and ev.get('round') == 0:
            drained0 = ev.get('utc')
            break
    out['init_round_drained_utc'] = drained0
    if drained0 and first.get('create_time'):
        t = datetime.fromisoformat(drained0).timestamp()
        out['init_round_s'] = t - first['create_time']
    out['init_round_definition'] = 'first IPOPT process -> production drained round 0 (convergence_depth_append_events)'
    tl = ((rec.get('batch_info') or {}).get('timeline')) or []
    ends = [x['t'] for x in tl if x.get('event') == 'end']
    t_last = None
    cycles = monitor.parser.cycles
    if cycles:
        t_last = cycles[max(cycles)]['t_obs']
        out['last_cycle_observed'] = max(cycles)
    out['terminal_phase_s'] = (ends[-1] - t_last) if ends and t_last else None
    out['terminal_phase_definition'] = ('observation of the last cycle INFO line -> the harness child end (harness '
                                        'timeline); includes the post-run hooks, record and models; None if interrupted')
    return out


def finish(rec, rec_path, records, eval_dir, ref_dir, spec, name, monitor, handler, t0, M, H):
    r = (records or [None])[0] or {}
    cap = spec['cap']
    sp_ = r.get('solve_profile') or {}
    base = spec['solves']['per_round'] * (cap + 1)
    rec['results'] = {'status': r.get('status'), 'cycles_run': r.get('cycles_run'),
                      'exit_code': (r.get('parent_view') or {}).get('exit_code'),
                      'wall_s_parent_view': (r.get('parent_view') or {}).get('wall_s'), 'solve_profile': sp_,
                      'peak_rss': r.get('peak_rss'), 'eval_dir': r.get('eval_dir'),
                      'local_solve_failures': r.get('local_solve_failures'),
                      'network_failures_summary': r.get('network_failures_summary'),
                      's56_certification_stop_summary': r.get('s56_certification_stop_summary'),
                      'certification': r.get('certification'),
                      'terminal_gross_operational_cost': r.get('terminal_gross_operational_cost'),
                      'terminal_net_operational_recourse': r.get('terminal_net_operational_recourse')}
    rec['result_summary'] = {'exit_0': bool(records) and rec['results']['exit_code'] == 0,
                             'reached_cap': r.get('cycles_run') == cap,
                             'solve_identity_holds': sp_.get('identity_holds') is True,
                             'base_solves_declared': base, 'base_solves_observed': sp_.get('base_solves'),
                             'base_solves_equal': sp_.get('base_solves') == base}
    try:
        M.CAP = cap   # M.read_record checks cycles_run == M.CAP and len(per_cycle) == M.CAP
        c2, r2 = M.read_record(H, r, eval_dir, GRID, base)
        rec['probe_record_checks'] = {'note': "M.read_record with M.CAP = this cap ('cycles_run_2' reads cycles_run == "
                                              "cap); recorded beside, not gating", 'checks': c2, 'readings': r2}
    except Exception as error:  # noqa: BLE001
        rec['probe_record_checks'] = {'error': f'{type(error).__name__}: {error}'}
    if spec.get('prefix_gate') and name in spec['prefix_gate']['entries']:
        import p515_s56_step4_calib as C
        try:
            rec['prefix_gate_post_run'] = C.post_run_prefix_gate(eval_dir, ref_dir, spec['prefix_gate']['prefix_cycles'],
                                                                 tuple(spec['prefix_gate'][
                                                                     'excluded_keys_declared_in_advance']))
        except Exception as error:  # noqa: BLE001
            rec['prefix_gate_post_run'] = {'held': False, 'error': f'{type(error).__name__}: {error}'}
    else:
        rec['prefix_gate_post_run'] = None
    rec['walls'] = walls(rec, eval_dir, rec.get('memory'), monitor)
    try:
        M_ = sys.modules['p515_s56_memory_probe']
        rec['vm_stat_after'] = M_.vmstat()
        rec['swapusage_after'] = M_.swapusage()
        rec['top_processes_after'] = M_.top_processes()
    except Exception as error:  # noqa: BLE001
        rec['vm_after_error'] = str(error)
    gd, zero = guards_report()
    rec['guards'] = {'detail': gd, 'any_failure': not zero}
    rec['wall_s'] = time.time() - t0
    rec['utc_end'] = _utc()
    rec['signals'] = handler.summary()
    rec['record_ok'] = record_ok(rec)
    write_json(rec_path, rec)
    _log(f"{name}: exit {rec['results']['exit_code']} cycles {r.get('cycles_run')} status {r.get('status')}; solve "
         f"identity {rec['result_summary']['solve_identity_holds']} base {sp_.get('base_solves')}/{base}; prefix "
         f"{(rec['prefix_gate_post_run'] or {}).get('held')}; fires {rec['monitor']['fires']}; signals "
         f"{rec['signals']['n_received']}; walls {rec['walls']}; record_ok {rec['record_ok']} -> {rec_path}")
    if handler.received:
        return EXIT_SIGNAL.get(handler.received[0].get('signal'), 143)
    return 0 if rec['record_ok'] else 2


def run(args, handler, test=None):
    """The launch (mode 'run'), or the signal test (`test` = {'out_dir', 'sleeper'}): the same code, the test with a
    scratch root, a scratch lock and a sleeper child."""
    t0 = time.time()
    H, T, M, C = _modules()
    spec, sha, rel = load_spec(args.spec, allow_draft=bool(test) and args.allow_draft)
    name = args.entry if not test else 'x0'
    ceiling_s, why = resolve_ceiling(spec, args.wall_ceiling_h if not test else None)
    if test:
        ceiling_s = 3600.0
    elif why:
        _log(f'REFUSED before anything is written (zero solves): {why}')
        return 3
    e = spec['entries'][name]
    mdir = os.path.abspath(test['out_dir']) if test else main_dir_abs(spec)
    if test:
        os.makedirs(mdir)
    campaign_id = e['campaign_id'] if not test else 'signal_test_x0'
    root = campaign_root_abs(spec, name) if not test else os.path.join(mdir, 'campaign_signal_test_x0')
    rec_path = launcher_record_path(spec, name) if not test else os.path.join(mdir, 'signal_test_launcher.json')
    lock_path = H.CAMPAIGN_LOCK_PATH if not test else os.path.join(mdir, 'test_campaign.lock')
    if os.path.exists(rec_path):
        _log(f'REFUSED: {rec_path} exists (write-once)')
        return 1
    rec = {'schema': SCHEMA, 'mode': 'signal_test (TEST ONLY; sleeper child; zero solves)' if test else 'run',
           'kind': spec['kind'], 'entry': name, 'campaign_id': campaign_id, 'cap': spec['cap'], 'utc_start': _utc(),
           'pid': os.getpid(), 'spec': {'path': rel, 'sha256': sha}, 'script': SCRIPT,
           'script_sha256': _sha(os.path.abspath(__file__)), 'git_head': _git('rev-parse', 'HEAD').strip(),
           'interpreter': sys.executable, 'nlp_solver_path': os.environ.get('NLP_SOLVER_PATH'),
           'wall_ceiling_h': ceiling_s / 3600.0, 'refusals': [], 'error': None}
    os.makedirs(mdir, exist_ok=True)
    if not test:
        checks, refusals, status = prelaunch(spec, sha, rel, name, args.wall_ceiling_h, 'run')
        rec['prelaunch_checks'] = checks
        rec['refusals'] = refusals
        if refusals:
            _log(f'REFUSED before launch (zero solves): {refusals}')
            rec['guards'] = {'detail': guards_report()[0], 'any_failure': not guards_report()[1]}
            rec['signals'] = handler.summary()
            write_json(rec_path, rec)
            return 3
    M_ = M
    rec['vm_stat_before'] = M_.vmstat()
    rec['swapusage_before'] = M_.swapusage()
    rec['top_processes_before'] = M_.top_processes()
    rec['disk_free_bytes_before'] = shutil.disk_usage(HERE).free
    cfg = _cfg_of(spec, name)
    spec_path, csha, cspec = H.freeze_campaign_spec(
        root, campaign_id, [(e['label'], None, e['options'])], cfg, spec['cap'], 1, spec['authority'],
        required_consecutive_cycles=spec['required_consecutive_cycles'],
        extra={'sp_launch_spec': {'path': rel, 'sha256': sha}, 'entry': name, 'campaign_script': SCRIPT,
               'campaign_script_sha256': rec['script_sha256'], 'objective_convention': spec['objective_convention'],
               **({'test_only': True} if test else {})})
    centry = cspec['candidates'][0]
    eval_dir = os.path.join(root, 'evals', centry['eval_dir'])
    rec['campaign'] = {'root': os.path.relpath(root, HERE), 'spec': {'path': os.path.relpath(spec_path, HERE),
                                                                     'sha256': csha},
                       'label': centry['label'], 'eval_key': centry['eval_key'],
                       'eval_dir': os.path.relpath(eval_dir, HERE), 'working_dir_ids': centry.get('working_dir_ids')}
    late = []
    if centry['eval_key'] != e['expected']['eval_key']:
        late.append(f"eval_key: {centry['eval_key'][:16]} != spec {e['expected']['eval_key'][:16]}")
    try:
        s56plan = H.s56_child_declaration(cspec, centry)
        checklist = H.assert_s56_ev_plan_capture_path(s56plan)
        rec['ev_plan_capture_path'] = all(v for v in checklist.values() if isinstance(v, bool))
        if not rec['ev_plan_capture_path']:
            late.append('ev_plan_capture_path: a check is False')
    except Exception as error:  # noqa: BLE001
        late.append(f'ev_plan_capture_path: {type(error).__name__}: {error}')
    ref_dir, ref_items = None, {}
    pg = spec.get('prefix_gate')
    if pg and name in pg['entries']:
        if test:
            ref_dir = None
        else:
            info, why = smoke_reference(spec)
            rec['prefix_reference'] = info
            if why:
                late.append(why)
            else:
                ref_dir = os.path.join(HERE, info['eval_dir'])
                ref_items = C.reference_items(ref_dir, pg['prefix_cycles'], tuple(pg['excluded_keys_declared_in_advance']))
                rec['reference_prefix_items'] = {n: len(v) for n, v in ref_items.items()}
    if late:
        rec['refusals'] = late
        _log(f'REFUSED after the campaign freeze, before the lock (zero solves): {late}')
        rec['guards'] = {'detail': guards_report()[0], 'any_failure': not guards_report()[1]}
        rec['signals'] = handler.summary()
        write_json(rec_path, rec)
        return 3
    if not test:
        with open(os.path.join(mdir, f'{campaign_id}_launcher_pid.txt'), 'x') as handle:
            handle.write(f'{os.getpid()}\n')
    ids = centry.get('working_dir_ids') or H.eval_ids(campaign_id, centry['eval_key'])
    log_dir = os.path.join(HERE, 'data', 'SRP1', 'Results', 'P56A', 'evals', ids['run'], 'logs')
    rec['ipopt_log_dir'] = os.path.relpath(log_dir, HERE)
    tail_tol = (spec['configuration'].get('convergence_depth_tail') or {}).get('compl_inf_tol')
    Monitor = make_monitor_class(C)
    Sampler = make_sampler_class(M)
    holder = {}
    monitor = Monitor(name, eval_dir, ref_dir, ref_items, (pg or {}).get('prefix_cycles', 0), spec['cap'],
                      tuple((pg or {}).get('excluded_keys_declared_in_advance', PREFIX_EXCLUDED_KEYS)), rec,
                      live_path=os.path.join(mdir, f'{campaign_id}_live_per_cycle.jsonl'), log_dir=log_dir,
                      ceiling_s=ceiling_s, required=spec['required_consecutive_cycles'], tail_tol=tail_tol,
                      n_network_per_round=(1 + 3) * 3 * 4, sampler_ref=lambda: holder.get('sampler'),
                      poll_s=(1.0 if test else POLL_S))
    sampler = Sampler(os.path.join(mdir, f'{campaign_id}_samples.jsonl'), monitor.fire,
                      spec['stops']['memory'], period_s=(1.0 if test else SAMPLE_S))
    holder['sampler'] = sampler
    if test:
        sleeper = [sys.executable, '-c', test['sleeper']]
        H._child_command = lambda ctx, entry: list(sleeper)   # TEST ONLY: this process exits after the test
        rec['test_child_command'] = sleeper
    records = execute(rec, cspec, csha, spec_path, root, centry['label'], monitor, sampler, handler, lock_path, H, C)
    return finish(rec, rec_path, records, eval_dir, ref_dir, spec, name, monitor, handler, t0, M, H)


# ======================================================================================================================
#  --manifest
# ======================================================================================================================
def committed_by_rule(rel, size):
    if any(part in '/' + rel for part in COMMIT_EXCLUDED_PARTS) or rel.endswith(COMMIT_EXCLUDED_SUFFIXES):
        return False
    return size <= MAX_COMMIT_BYTES


def manifest(a):
    target = os.path.abspath(a.out)
    if os.path.exists(target):
        raise SystemExit(f'REFUSED: {target} exists (write-once)')
    files = {}
    for d in a.dirs:
        base = os.path.abspath(d)
        paths = [base] if os.path.isfile(base) else [os.path.join(r, n) for r, _ds, ns in os.walk(base) for n in ns]
        for path in sorted(paths):
            rel = os.path.relpath(path, HERE)
            if os.path.abspath(path) == target:
                continue
            size = os.path.getsize(path)
            files[rel] = {'sha256': _sha(path), 'bytes': size, 'committed': committed_by_rule(rel, size)}
    obj = {'schema': SCHEMA + '_manifest', 'utc': _utc(), 'git_head': _git('rev-parse', 'HEAD').strip(),
           'selection_rule': {'max_bytes': MAX_COMMIT_BYTES, 'excluded_suffixes': list(COMMIT_EXCLUDED_SUFFIXES),
                              'excluded_parts': list(COMMIT_EXCLUDED_PARTS),
                              'rule': 'files > 50 MB are never committed; hash-recorded here'},
           'inputs': list(a.dirs), 'n_files': len(files), 'n_committed': sum(1 for v in files.values() if v['committed']),
           'files': dict(sorted(files.items()))}
    with open(target, 'x', encoding='utf-8') as handle:
        json.dump(obj, handle, indent=1, sort_keys=True)
    _log(f'manifest: {len(files)} files ({obj["n_committed"]} committed by rule) -> {os.path.relpath(target, HERE)} '
         f'({_sha(target)})')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    for flag in ('--freeze', '--export', '--preflight', '--run', '--signal-test', '--manifest', '--draft',
                 '--allow-draft'):
        ap.add_argument(flag, action='store_true')
    ap.add_argument('--kind', choices=tuple(KINDS))
    ap.add_argument('--scratch')
    ap.add_argument('--out-dir')
    ap.add_argument('--smoke-spec')
    ap.add_argument('--commit')
    ap.add_argument('--dest')
    ap.add_argument('--spec')
    ap.add_argument('--entry')
    ap.add_argument('--wall-ceiling-h', type=float)
    ap.add_argument('--signal', choices=('TERM', 'HUP'))
    ap.add_argument('--out')
    ap.add_argument('--dirs', nargs='+')
    a = ap.parse_args(argv)
    if a.freeze and a.kind and a.scratch:
        return freeze(a)
    if a.export and a.commit and a.dest:
        return export(a)
    if a.preflight and a.spec and a.entry:
        os.chdir(HERE)
        return preflight(a)
    if a.run and a.spec and a.entry:
        os.chdir(HERE)
        C = _modules()[3]
        return run(a, make_handler_class(C)().install())
    if a.signal_test and a.spec and a.out_dir:
        os.chdir(HERE)
        C = _modules()[3]
        return run(a, make_handler_class(C)().install(), test={'out_dir': a.out_dir,
                                                                 'sleeper': 'import time; time.sleep(600)'})
    if a.manifest and a.out and a.dirs:
        return manifest(a)
    ap.error('one mode with its arguments (module docstring)')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
