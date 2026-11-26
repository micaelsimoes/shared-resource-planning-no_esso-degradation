"""P5.15 S56 -- TERMINAL-VALUE REPRICING OF EVERY EVALUATED PLAN (ZERO SOLVES; read only on every phase root).

Authority: TASKS.md step 6c ("TV repricing, zero-solve: plan v4.1 section 3a.1 four conventions on every evaluated
plan, section 3a.3 late-cohort check, section 3a.4(a) no-TV fixed-dispatch level"); author order 2026-11-26 on report
(ii); S56_PLAN_v4_1.md section 3a items 1, 3, 4(a). Every number in P5_15_S56_TV_REPRICING_REPORT.md that is not a
field copied from a phase record is defined here (CLAUDE.md: preserve the formula, not only the inputs).

INPUTS (read only): the four roots pilot_ev_v1, phase2x_ev_v2, phase2x_ev_v3, phase1x_ev_v1 (every eval dir holding an
evaluation record: 85); the 2x governing spec (v3, 600bbceb, cache = pilot + v2) and the 1x spec (feb487b7); the
step 0 gate record step0_gates_v2/step0_gates.json (TV coefficients and converter residual, cross-checked bitwise);
the EV case SRP1__s56_srp1grid_3x3_ev.json (Years, DiscountFactor), SRP1_ESS_Params.json and SRP1_ESS.xlsx (read
through production's own readers).

OBJECTIVE CONVENTION (every EUR figure): F = I(x) + gross_operational_cost - TV credit, EUR of total discounted
planning cost (oracle mapping v2; gross settlement-excluded). Only the TV credit is changed by a convention; I(x), gross
and the realized dispatch / SoH path are those of the recorded evaluation (fixed dispatch, no re-optimisation).

THE CONVENTIONS (per cohort c of the plan alive at the terminal block T with remaining-life fraction rlf_c > 0; E_c, P_c
the plan's MWh / MVA; SoH_c the cohort's END-of-block SoH at T in the evaluation at the read cycle; production helpers
of shared_energy_storage_data on production-read inputs; f = energy_recovery_fraction, floor = recycling floor):
  base_c  = disc_T * f * E_m[c^E(y_inv)]                                   (EUR per MWh)
  unit_c  = disc_T * f * E_m[c^E(y_inv)] * rlf_c                           (production's factor order)
  usable_c = (E_c * SoH_c - soh_min * E_c) / (1 - soh_min)                (production: (e_available - soh_min e_rated)
                                                                           / (1 - soh_min), e_available = E SoH at 'end')
  h_c     = usable_c / E_c                                                (normalised health above the floor)
  (i)   product          TV = sum_c unit_c * (floor * E_c + (1 - floor) * usable_c)        [= production's credit]
  (ii)  min              TV = sum_c base_c * min(rlf_c, floor + (1 - floor) * h_c) * E_c
  (iii) remaining life   TV = sum_c base_c * rlf_c * E_c                                    (health factor 1)
  (iv)  product + conv   TV = (i) + sum_c conv_c,  conv_c = disc_T * E_m[c^S(y_inv)] * rlf_c * P_c  (step 0 formula)
  (v)   INFORMATION ONLY (plan v4.1 section 3a.2's re-optimisation convention, priced here at fixed dispatch):
        remaining life + conv  TV = (iii) + sum_c conv_c
  no-TV (section 3a.4(a))  TV = 0, i.e. F_noTV = I(x) + gross_operational_cost at the read cycle.
At a read cycle k of an evaluation: F_c(k) = F_rec(k) - (TV_c(k) - TV_i(k)), with TV_c and TV_i from the same SoH
values (soh_floor_sidecar_baseline.jsonl, row k), so (i) leaves F_rec unchanged bitwise; F_noTV(k) = I + gross(k).
Read cycles: exit summary -> its read_cycle; settled summary -> K (= 300) and its exit_view's read_cycle.

REPRODUCTION GATE (the task's stop condition): the recomputed (i) credit must reproduce the recorded credit within the
adopted identity tolerance max(64 u sum|summands|, 1e-6 EUR), u = 2^-53 (summands = the per-cohort credit terms), at
  (G1) every terminal record: production's formula on the run's own terminal cells (ageing_trajectory_terminal:
       e_rated, e_available) vs s56_cost_breakdown.terminal_value_credit_eur and vs each node's salvage_value;
  (G2) every read cycle used: the sidecar route above vs per_cycle_record terminal_salvage_value at that cycle.
A failure of G1 or G2 is reported and the script exits 3 (STOP).

RANKING / CLASS DECISIONS (the same rules and e as the phases): for each phase (2x: v3 spec, records = pilot + v2 cache
+ v3 launches, re-mapped as the v3 replay serves them; 1x: feb487b7) and each convention, the phase's summaries are
re-priced (F of every exit summary at its read cycle; F and exit_view.F of every settled summary) with bar, S, PR, G,
A, gates and every status unchanged, and the phase state machine `P.phase_step` is re-run from the initial state on
the re-priced records. It either terminates (its decisions are then compared, element by element, with the recorded
run) or requests an evaluation that does not exist (the decision path departs from the recorded one: reported with the
stage and the plans it would need). The baseline (recorded summaries) must reproduce phase_results.json's decisions.
Because a departing re-run stops at its first missing evaluation, every comparison the RECORDED run made is also
re-classified on the re-priced records (`recorded_path`): the 22-row table vs x0 (P._table_row, e unchanged), the
efficiency branch, the ladder and the candidate picks those rows give, the candidate confirmations (P.confirm with the
recorded e), every candidate-poll and search-poll entry against its poll's incumbent (P.classify_settled on the
settled-direct branch; P.classify_exit with e_floor = e_EV, then P.confirm where both settled records exist, on the
exit-then-confirm branch), and the start pool's order. Under (i) it must reproduce every recorded class and dF.
Beside it: the indistinguishable set (plan v4.1 section 4) of the recorded final plan under each convention.

LATE-COHORT CHECK (section 3a.3): the per-cohort credits of every late cohort (installation 2030, 2035) under each
convention are written. The operating-margin side is NOT computed: the records do not define a cohort's last-block
operating margin without a judgement (candidate definitions in the report; Planner to choose).

PROJECTIONS (PROJECTED, from measured launch walls of both phases): sections 3a.2 and 3a.4(b) re-optimisations.

GUARDS: SolveProfileGuard(permitted=()) installed before any repository import, verify(0) at the end; pickle load /
loads blocked and counted (0 expected: no model is loaded). Every phase root is listed (path, size, mtime) before and
after: unchanged. Writes only --out (a NEW directory holding only its two launch logs). The code is imported from
this script's directory; run it from a clean export of HEAD (other Workers edit the checkout's driver in parallel) with
--data-root the checkout; every imported module is checked equal to its HEAD blob at the start and the end.
Launch (repository root, canonical interpreter, attached, both streams captured; EX = a new scratch directory):
  git archive HEAD | tar -x -C $EX && mkdir data/SRP1/Results/P515S56/tv_repricing_v1 && \\
  /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u $EX/p515_s56_tv_repricing.py --data-root $PWD \\
      --out data/SRP1/Results/P515S56/tv_repricing_v1 \\
      > data/SRP1/Results/P515S56/tv_repricing_v1/stdout.log 2> data/SRP1/Results/P515S56/tv_repricing_v1/stderr.log
Exit: 0 written and every check holds; 3 written with a failed check; 2 refused before computing.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)
DATA_ROOT = CODE_ROOT          # --data-root (main): the checkout holding data/; every data path is relative to it
os.environ.setdefault('MPLBACKEND', 'Agg')

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 TV repricing (zero solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('TV repricing: pickle.load is blocked (no model is loaded)')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('TV repricing: pickle.loads is blocked (no model is loaded)')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import gate_result_io as GIO  # noqa: E402
import p515_s56_search_driver as D  # noqa: E402
import p515_s56_search_policy as P  # noqa: E402

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_tv_repricing_v1'
REL = os.path.join('data', 'SRP1', 'Results', 'P515S56')
ROOTS = ('pilot_ev_v1', 'phase2x_ev_v2', 'phase2x_ev_v3', 'phase1x_ev_v1')
PHASES = {
    '2x': {'root': os.path.join(REL, 'phase2x_ev_v3'),
           'spec_sha': '600bbceb98b8d88a3a487f95ba8201bd037759b7696e1c182bc4c21a423facd7', 'multiplier': 2.0},
    '1x': {'root': os.path.join(REL, 'phase1x_ev_v1'),
           'spec_sha': 'feb487b788c9a769113a1e24e32c4db8e8c296375553168aa12bcee118d8c0ac', 'multiplier': 1.0},
}
V2_ROOT = os.path.join(REL, 'phase2x_ev_v2')
STEP0 = os.path.join(REL, 'step0_gates_v2', 'step0_gates.json')
STEP0_SHA_PREFIX = 'fdb12d38'                    # TASKS.md step 0 (v2 from a clean export of fbdc87b3)
EV_CASE = os.path.join(REL, 'instances_v1', 'SRP1__s56_srp1grid_3x3_ev.json')
EV_CASE_SHA = '45e8e700a547de22b2c9cd2f9373c4307da30764461e647424eca7eb2d1594b3'   # step 0 reads (pinned there)
ESS_DIR = os.path.join('data', 'SRP1', 'SharedESS')
SOH_SIDECAR = 'soh_floor_sidecar_baseline.jsonl'
EVAL_FILES_READ = ('evaluation_record.json', 'per_cycle_record.jsonl', 'convergence_depth_tail_state.json',
                   's56_cost_breakdown.json', 's56_pricing_terminal.json', 'exit_code.txt',
                   'esso_recovery_events_s39_D.jsonl', SOH_SIDECAR)
IDENTITY_C, IDENTITY_U, IDENTITY_FLOOR = 64, 2.0 ** -53, 1e-6
CONVENTIONS = ('i_product', 'ii_min', 'iii_remaining_life', 'iv_product_plus_converter')
INFO_CONVENTIONS = ('v_remaining_life_plus_converter',)
NO_TV = 'no_tv'
ALL_PRICINGS = CONVENTIONS + INFO_CONVENTIONS + (NO_TV,)
CONVENTION_TEXT = {
    'i_product': 'current product: remaining-life fraction x SoH headroom (production credit)',
    'ii_min': 'min(remaining-life fraction, SoH headroom)',
    'iii_remaining_life': 'remaining life only (headroom factor 1)',
    'iv_product_plus_converter': 'current product plus the converter residual disc_T E_m[c^S] rlf P',
    'v_remaining_life_plus_converter': ('INFORMATION ONLY: remaining life plus converter residual (plan v4.1 '
                                        'section 3a.2 convention) at fixed dispatch'),
    'no_tv': 'no terminal value: F = I(x) + gross_operational_cost (section 3a.4(a), fixed dispatch)',
}
OBJECTIVE_CONVENTION = ('F = I(x) + gross_operational_cost - TV credit, EUR of total discounted planning cost (oracle '
                        'mapping v2; gross settlement-excluded); only the TV credit changes with the convention; '
                        'dispatch and SoH path fixed at the recorded evaluation')
CHECKS = []
INPUTS = {}
CJ = P.canonical_json


def log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def ck(part, name, ok, detail=None):
    CHECKS.append({'part': part, 'check': name, 'ok': bool(ok), 'detail': detail})
    log(f'{"OK  " if ok else "FAIL"} [{part}] {name}' + (f' -- {str(detail)[:800]}' if detail is not None and not ok
                                                          else ''))
    return bool(ok)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def note_input(path):
    rel = os.path.relpath(os.path.abspath(path), DATA_ROOT)
    if rel not in INPUTS:
        INPUTS[rel] = {'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}
    return INPUTS[rel]['sha256']


def rd_json(path):
    note_input(path)
    with open(path) as handle:
        return json.load(handle)


def rd_jsonl(path):
    note_input(path)
    with open(path) as handle:
        return [json.loads(t) for t in handle if t.strip()]


def identity_tol(summands):
    return max(IDENTITY_C * IDENTITY_U * sum(abs(v) for v in summands), IDENTITY_FLOOR)


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _git(*args):
    r = subprocess.run(['git', *args], cwd=DATA_ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _git_bytes(*args):
    r = subprocess.run(['git', *args], cwd=DATA_ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


CODE_FILES = ('p515_s56_search_driver.py', 'p515_s56_search_policy.py', 'p515_s56_neighbourhood.py', 'p516_lattice.py',
              'p515_s44_campaign_harness.py', 'gate_result_io.py', 'p513_solve_profile_guard.py',
              'shared_energy_storage_data.py', 'shared_energy_storage_parameters.py', 'solver_parameters.py',
              SCRIPT)


def code_provenance():
    """sha256 of every repository module this run imports from CODE_ROOT, against the same path at HEAD of the data
    checkout (a clean export of HEAD gives equality on every file)."""
    out = {}
    for name in CODE_FILES:
        now = sha256_file(os.path.join(CODE_ROOT, name))
        blob = _git_bytes('show', f'HEAD:{name}')
        head = hashlib.sha256(blob).hexdigest() if blob is not None else None
        out[name] = {'code_root': now, 'head': head, 'equal': now == head}
    return out


def root_listing():
    out = {}
    for r in ROOTS:
        for d, _dirs, files in os.walk(os.path.join(REL, r)):
            for f in files:
                p = os.path.join(d, f)
                st = os.stat(p)
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


# ======================================================================================================================
#  PART A -- TV coefficients from production's readers and helpers; cross-check with step 0 (bitwise)
# ======================================================================================================================
def part_a():
    # the params reader requires a solver path to exist (never used here: zero solves); with the code imported from a
    # clean export, the data checkout's .env supplies it (keys NLP_SOLVER_PATH / LP_SOLVER_PATH; values not recorded)
    from dotenv import load_dotenv
    load_dotenv(os.path.join(DATA_ROOT, '.env'))
    import shared_energy_storage_data as SED
    import shared_energy_storage_parameters as SEP
    s0_sha = note_input(STEP0)
    ck('A', f'step 0 record sha256 starts {STEP0_SHA_PREFIX}', s0_sha.startswith(STEP0_SHA_PREFIX), s0_sha)
    s0 = rd_json(STEP0)
    case_sha = note_input(EV_CASE)
    ck('A', 'EV case sha256 = the step 0 pinned value', case_sha == EV_CASE_SHA, case_sha)
    case = rd_json(EV_CASE)
    params_path = os.path.join(ESS_DIR, case['SharedEnergyStorage']['params_file'])
    xlsx_path = os.path.join(ESS_DIR, case['SharedEnergyStorage']['data_file'])
    p_sha, x_sha = note_input(params_path), note_input(xlsx_path)
    s0_src = s0['item3_h3_derating']['instance']['sources']
    ck('A', 'ESS params file sha256 = step 0 params sha256', p_sha == s0_src['params_file']['sha256'], p_sha)
    ck('A', 'ESS cost workbook sha256 = step 0 workbook sha256', x_sha == s0_src['cost_file']['sha256'], x_sha)
    years = [int(y) for y in case['Years']]
    shim = SimpleNamespace(years={int(y): int(w) for y, w in case['Years'].items()},
                           discount_factor=float(case['DiscountFactor']))
    SED._read_shared_energy_storage_data_from_file(shim, xlsx_path)        # production's ESS workbook reader
    params = SEP.SharedEnergyStorageParameters()
    params.read_parameters_from_file(params_path)                          # production's params reader
    ess = params.ageing.apply_to(SimpleNamespace())
    sv = params.salvage_value
    disc = SED._get_terminal_discount_factor(shim)
    T = len(years) - 1
    coef = {}
    s0c = s0['item2_terminal_value']['srp1grid']['cohorts']
    s0r = s0['item4_repricing']['srp1grid']['per_year']
    for y_inv, year in enumerate(years):
        age, rem, rlf = SED._get_remaining_calendar_life(shim, y_inv, ess)
        c_e = SED._get_expected_energy_investment_cost(shim, year)
        c_s = sum(p * shim.cost_investment['power'][m][year] for m, p in enumerate(shim.prob_market_scenarios))
        n = shim.years[year]
        tcal_norm = round(ess.t_cal / n)
        alive_at_T = y_inv <= T < min(y_inv + tcal_norm, len(years))
        coef[str(year)] = {
            'y_inv': y_inv, 'rlf': rlf, 'age_at_terminal_y': age, 'remaining_life_y': rem, 'alive_at_T': alive_at_T,
            'eligible': bool(alive_at_T and rem > 0.0 and rlf > 0.0),
            'disc_T': disc, 'f': sv.energy_recovery_fraction, 'floor': sv.recycling_floor_fraction,
            'soh_min': ess.soh_min, 'expected_energy_cost_eur_per_mwh': c_e, 'expected_power_cost_eur_per_mva': c_s,
            'base_eur_per_mwh': disc * sv.energy_recovery_fraction * c_e,
            'unit_eur_per_mwh': disc * sv.energy_recovery_fraction * c_e * rlf,      # production's factor order
            'conv_eur_per_mva': disc * c_s * rlf}                                    # step 0's factor order
        s = s0c[str(year)]
        r = s0r[str(year)]
        pairs = {'rlf': (rlf, s['rlf']), 'disc_T': (disc, s['terminal_discount_factor']),
                 'c_e': (c_e, s['expected_energy_cost_installation_year_eur_per_mwh']),
                 'c_s': (c_s, s['expected_power_cost_installation_year_eur_per_mva']),
                 'unit': (coef[str(year)]['unit_eur_per_mwh'], s['tv_unit_eur_per_mwh_at_normalised_health_1']),
                 'conv_per_mva': (coef[str(year)]['conv_eur_per_mva'], r['converter_residual_eur_per_mva']),
                 'soh_min': (ess.soh_min, s['soh_min']), 'alive': (alive_at_T, s['alive_at_terminal_block_by_window'])}
        bad = {k: [a, b] for k, (a, b) in pairs.items() if a != b}
        ck('A', f'cohort {year}: rlf, disc_T, E_m[c^E], E_m[c^S], TV unit, converter per MVA == step 0 (bitwise)',
           not bad, bad)
    ck('A', 'salvage enabled, f = 1, floor = 0, cost basis EXPECTED_INSTALLATION_ENERGY_COST (the frozen convention)',
       sv.enabled and sv.energy_recovery_fraction == 1.0 and sv.recycling_floor_fraction == 0.0
       and sv.cost_basis == 'EXPECTED_INSTALLATION_ENERGY_COST', vars(sv))
    ck('A', 'converter residual per 0.25 MVA == step 0 (13,015 EUR 2030; 24,093 EUR 2035)',
       0.25 * coef['2030']['conv_eur_per_mva'] == s0r['2030']['converter_residual_eur_per_0p25_mva']
       and 0.25 * coef['2035']['conv_eur_per_mva'] == s0r['2035']['converter_residual_eur_per_0p25_mva'],
       [0.25 * coef['2030']['conv_eur_per_mva'], 0.25 * coef['2035']['conv_eur_per_mva']])
    return {'years': [str(y) for y in years], 'terminal_index': T, 'coefficients': coef,
            'sources': {'case': EV_CASE, 'params_file': params_path, 'cost_workbook': xlsx_path, 'step0': STEP0},
            'production_functions': ['shared_energy_storage_data._read_shared_energy_storage_data_from_file',
                                     'shared_energy_storage_parameters.SharedEnergyStorageParameters.'
                                     'read_parameters_from_file', 'EnergyStorageAgeingParameters.apply_to',
                                     'shared_energy_storage_data._get_terminal_discount_factor',
                                     'shared_energy_storage_data._get_remaining_calendar_life',
                                     'shared_energy_storage_data._get_expected_energy_investment_cost']}


# ======================================================================================================================
#  PART B -- per evaluation: plan, TV under every convention at every read cycle; reproduction gates G1, G2
# ======================================================================================================================
class Evaluation:
    """One eval dir: its record, rows, SoH sidecar and plan; TV / F under every pricing at a cycle."""

    def __init__(self, eval_dir, tv):
        self.dir = eval_dir
        self.rec = rd_json(os.path.join(eval_dir, 'evaluation_record.json'))
        self.rows = {r['cycle']: r for r in rd_jsonl(os.path.join(eval_dir, 'per_cycle_record.jsonl'))}
        self.side = {r['cycle']: r for r in rd_jsonl(os.path.join(eval_dir, SOH_SIDECAR))}
        bd_p = os.path.join(eval_dir, 's56_cost_breakdown.json')
        self.breakdown = rd_json(bd_p) if os.path.isfile(bd_p) else None
        for name in EVAL_FILES_READ:
            p = os.path.join(eval_dir, name)
            if os.path.isfile(p):
                note_input(p)
        self.tv = tv
        self.I = self.rec['s56_investment']['investment_cost_eur']
        self.label = self.rec['s56_investment']['lattice_label']
        self.multiplier = self.rec.get('flex_price_multiplier')
        self.staged = self.rec['s56_staged_investment']
        self.cohorts = []
        for node, by_year in sorted(self.staged.items(), key=lambda kv: int(kv[0])):
            for year, (p_mva, e_mwh) in by_year.items():
                if e_mwh > 0.0 or p_mva > 0.0:
                    self.cohorts.append({'node': int(node), 'year': year, 'P_mva': p_mva, 'E_mwh': e_mwh,
                                         'y_inv': tv['coefficients'][year]['y_inv']})
        self.depth = P.DEPTH_SETTLED if self.rec.get('s56_settled_stop_disabled') is True else P.DEPTH_EXIT
        self._cache = {}

    def soh_T(self, k):
        T = str(self.tv['terminal_index'])
        by = {(int(e['node_id']), int(e['y_inv'])): e['es_soh_per_unit_cumul'] for e in self.side[k]['entries']
              if e['y'] == T}
        return {(c['node'], c['y_inv']): by.get((c['node'], c['y_inv'])) for c in self.cohorts}

    def pricing(self, k):
        """TV under every convention at cycle k (sidecar SoH), per cohort and total; the (i) gate against the row."""
        if k in self._cache:
            return self._cache[k]
        soh = self.soh_T(k)
        per, tot = [], {c: 0.0 for c in CONVENTIONS + INFO_CONVENTIONS}
        for c in self.cohorts:
            co = self.tv['coefficients'][c['year']]
            E, Pm = c['E_mwh'], c['P_mva']
            row = {'node': c['node'], 'year': c['year'], 'P_mva': Pm, 'E_mwh': E, 'rlf': co['rlf'],
                   'eligible': co['eligible'], 'soh_T': soh[(c['node'], c['y_inv'])]}
            if co['eligible']:
                s = row['soh_T']
                if not _fin(s):
                    raise RuntimeError(f'{self.dir}: no terminal SoH for cohort {c} at cycle {k}')
                smin, fl = co['soh_min'], co['floor']
                usable = (E * s - smin * E) / (1.0 - smin)
                h = usable / E
                cred = {'i_product': co['unit_eur_per_mwh'] * (fl * E + (1.0 - fl) * usable),
                        'ii_min': co['base_eur_per_mwh'] * min(co['rlf'], fl + (1.0 - fl) * h) * E,
                        'iii_remaining_life': co['base_eur_per_mwh'] * co['rlf'] * E}
                conv = co['conv_eur_per_mva'] * Pm
                cred['iv_product_plus_converter'] = cred['i_product'] + conv
                cred['v_remaining_life_plus_converter'] = cred['iii_remaining_life'] + conv
                row.update(h=h, converter_residual_eur=conv, credit=cred,
                           binding_in_min=('rlf' if co['rlf'] <= fl + (1.0 - fl) * h else 'headroom'))
            else:
                row.update(h=None, converter_residual_eur=0.0,
                           credit={c2: 0.0 for c2 in CONVENTIONS + INFO_CONVENTIONS})
            for c2 in tot:
                tot[c2] += row['credit'][c2]
            per.append(row)
        r = self.rows[k]
        tv_rec = r['terminal_salvage_value']
        tol = identity_tol([x['credit']['i_product'] for x in per])
        out = {'cycle': k, 'tv_recorded': tv_rec, 'tv': tot, 'per_cohort': per,
               'gate_G2': {'recomputed_i': tot['i_product'], 'recorded': tv_rec,
                           'abs_diff': abs(tot['i_product'] - tv_rec), 'tolerance': tol,
                           'pass': abs(tot['i_product'] - tv_rec) <= tol},
               'gross': r['gross_operational_cost'], 'net': r['recourse']}
        F_rec = self.I + r['recourse']
        out['F'] = {c2: F_rec - (tot[c2] - tot['i_product']) for c2 in CONVENTIONS + INFO_CONVENTIONS}
        out['F']['i_product'] = F_rec
        out['F'][NO_TV] = self.I + r['gross_operational_cost']
        out['F_recorded'] = F_rec
        self._cache[k] = out
        return out

    def gate_g1(self):
        """Production's formula on the terminal cells vs the breakdown credit and each node's salvage value."""
        at = self.rec.get('ageing_trajectory_terminal') or {}
        T = self.tv['terminal_index']
        total, terms, per_node = 0.0, [], {}
        for node in sorted(at.get('nodes', {}), key=int):
            nv = 0.0
            for cell in at['nodes'][node]['cells']:
                if cell['y'] != T:
                    continue
                co = self.tv['coefficients'][cell['investment_year']]
                if not co['eligible']:
                    continue
                usable = (cell['e_available'] - co['soh_min'] * cell['e_rated']) / (1.0 - co['soh_min'])
                term = co['unit_eur_per_mwh'] * (co['floor'] * cell['e_rated'] + (1.0 - co['floor']) * usable)
                nv += term
                terms.append(term)
            rec_n = at['nodes'][node]['salvage_value']
            per_node[node] = {'recomputed': nv, 'recorded': rec_n, 'abs_diff': abs(nv - rec_n)}
            total += nv
        tol = identity_tol(terms)
        rec_tv = (self.breakdown or {}).get('terminal_value_credit_eur')
        last = self.rows[max(self.rows)]
        out = {'recomputed': total, 'breakdown_terminal_value_credit_eur': rec_tv,
               'abs_diff_breakdown': None if rec_tv is None else abs(total - rec_tv), 'tolerance': tol,
               'per_node': per_node, 'terminal_cycle': max(self.rows),
               'breakdown_equals_last_row_bitwise': rec_tv == last['terminal_salvage_value']}
        out['pass'] = (rec_tv is not None and abs(total - rec_tv) <= tol
                       and all(v['abs_diff'] <= tol for v in per_node.values())
                       and out['breakdown_equals_last_row_bitwise'])
        return out


def find_eval_dirs():
    out = []
    for r in ROOTS:
        for d, _dirs, files in os.walk(os.path.join(REL, r)):
            if 'evaluation_record.json' in files and os.path.basename(os.path.dirname(d)) == 'evals':
                out.append(d)
    return sorted(out)


def part_b(tv, mappings):
    """Every eval dir of the four roots, at its own depth; F under every pricing; G1 and G2."""
    dirs = find_eval_dirs()
    ck('B', '85 eval dirs with an evaluation record in the four roots (pilot 7, 2x v2 41, v3 11, 1x 26)',
       len(dirs) == 85 and [sum(1 for d in dirs if f'/{r}/' in d + '/') for r in ROOTS] == [7, 41, 11, 26],
       [len(dirs), [sum(1 for d in dirs if f'/{r}/' in d + '/') for r in ROOTS]])
    evs, rows, g1_fail, g2_fail = {}, [], [], []
    for d in dirs:
        ev = Evaluation(d, tv)
        evs[d] = ev
        mapping = mappings['1x'] if '/phase1x_ev_v1/' in d else mappings['2x']
        summ = D.map_record(D.read_eval_files(d), ev.depth, mapping)
        g1 = ev.gate_g1()
        if not g1['pass']:
            g1_fail.append({'eval_dir': d, **g1})
        points = []
        if ev.depth == P.DEPTH_EXIT:
            points.append(('exit', summ.get('read_cycle'), summ.get('F')))
        else:
            points.append(('settled', summ.get('K'), summ.get('F')))
            xv = summ.get('exit_view') or {}
            points.append(('exit_view', xv.get('read_cycle'), xv.get('F')))
        pr = {}
        for kind, k, F_summ in points:
            p = ev.pricing(k)
            if not p['gate_G2']['pass']:
                g2_fail.append({'eval_dir': d, 'cycle': k, **p['gate_G2']})
            pr[kind] = {'read_cycle': k, 'F_summary': F_summ, 'F_recorded_from_row': p['F_recorded'],
                        'F_summary_equals_row_bitwise': F_summ == p['F_recorded'],
                        'tv_recorded': p['tv_recorded'], 'tv': p['tv'], 'F': p['F'], 'gate_G2': p['gate_G2'],
                        'per_cohort': p['per_cohort']}
        rows.append({'eval_dir': d, 'root': next(r for r in ROOTS if f'/{r}/' in d + '/'), 'label': ev.label,
                     'eval_key': ev.rec.get('eval_key'), 'candidate_key': ev.rec.get('candidate_key'),
                     'flex_price_multiplier': ev.multiplier, 'depth': ev.depth, 'status': summ.get('status'),
                     'I_x_eur': ev.I, 'cohorts': ev.cohorts, 'cycles_run': ev.rec.get('cycles_run'),
                     'gate_G1': g1, 'pricing': pr})
    ck('B', 'G1: recomputed (i) credit == recorded terminal credit (breakdown, per node) within the identity tolerance, '
            'breakdown == last row bitwise, on every evaluation', not g1_fail, g1_fail[:5])
    ck('B', 'G2: sidecar-route (i) credit == recorded per-cycle credit within the identity tolerance at every read '
            'cycle used', not g2_fail, g2_fail[:5])
    ck('B', 'the mapped F equals the row F (I + recourse) bitwise at every read cycle',
       all(v['F_summary_equals_row_bitwise'] for r in rows for v in r['pricing'].values()),
       [(r['label'], k) for r in rows for k, v in r['pricing'].items() if not v['F_summary_equals_row_bitwise']])
    ck('B', 'exit runs stop at their read cycle (cycles_run == read_cycle)',
       all(r['cycles_run'] == r['pricing']['exit']['read_cycle'] for r in rows if r['depth'] == P.DEPTH_EXIT))
    ck('B', 'price levels: 1x root at 1.0, the other roots at 2.0',
       all((r['flex_price_multiplier'] == 1.0) == (r['root'] == 'phase1x_ev_v1') for r in rows),
       sorted({(r['root'], r['flex_price_multiplier']) for r in rows}))
    for r in rows:
        if not r['cohorts']:
            ok = all(v['tv_recorded'] == 0.0 and all(t == 0.0 for t in v['tv'].values()) for v in r['pricing'].values())
            ck('B', f'x0 ({r["eval_dir"].split("/")[-1][:16]}): TV 0 under every convention (no cohort)', ok)
    return evs, rows, {'G1_failures': g1_fail, 'G2_failures': g2_fail}


def x0_refs(rows):
    """The x0 reference per (price level, depth) as the phases used it."""
    by = {}
    for r in rows:
        if r['cohorts']:
            continue
        name = r['eval_dir'].split('/')[-1]
        if r['root'] == 'phase1x_ev_v1':
            by[(1.0, r['depth'])] = (r, r['depth'])
        elif name.endswith('_x0_i1'):
            by[(2.0, P.DEPTH_SETTLED)] = (r, 'settled')
            by[(2.0, P.DEPTH_EXIT)] = (r, 'exit_view')
    return by


def per_eval_table(rows):
    refs = x0_refs(rows)
    ck('B', 'x0 references found: 2x exit (exit view of pilot x0_i1), 2x settled (x0_i1), 1x exit, 1x settled',
       set(refs) == {(2.0, 'exit'), (2.0, 'settled'), (1.0, 'exit'), (1.0, 'settled')}, sorted(refs))
    out = []
    for r in rows:
        kind = 'exit' if r['depth'] == P.DEPTH_EXIT else 'settled'
        ref_row, ref_kind = refs[(r['flex_price_multiplier'], r['depth'])]
        me, x0 = r['pricing'][kind], ref_row['pricing'][ref_kind]
        out.append({'label': r['label'], 'root': r['root'], 'eval_key16': (r['eval_key'] or '')[:16],
                    'candidate_key': r['candidate_key'], 'multiplier': r['flex_price_multiplier'],
                    'depth': r['depth'], 'read_cycle': me['read_cycle'], 'status': r['status'], 'I_x_eur': r['I_x_eur'],
                    'x0_reference': ref_row['eval_dir'].split('/')[-1] + (' (exit view)' if ref_kind == 'exit_view'
                                                                         else ''),
                    'tv': me['tv'], 'tv_recorded': me['tv_recorded'], 'F': me['F'],
                    'dF_vs_x0': {c: me['F'][c] - x0['F'][c] for c in ALL_PRICINGS},
                    'late_cohorts': [c for c in me['per_cohort'] if c['eligible']]})
    return out


# ======================================================================================================================
#  PART C -- the phase decisions under every convention (P.phase_step re-run on re-priced records)
# ======================================================================================================================
def load_phase(name):
    ph = PHASES[name]
    root = ph['root']
    _sp, sha, spec = D.load_phase_spec(root)
    note_input(_sp)
    ck('C', f'{name}: spec sha256 = {ph["spec_sha"][:8]}', sha == ph['spec_sha'], sha)
    drift = D.code_drift(spec)
    other = [d for d in drift if d['file'] != 'p515_s56_search_driver.py']
    ck('C', f'{name}: no code drift against the spec code_sha256 (start) in policy, neighbourhood, lattice, harness, '
            f'gate_result_io' + ('' if name == '2x' else ', driver'), not (other if name == '2x' else drift), drift)
    if name == '2x':
        log(f'2x: driver drift recorded (the 1x build changed the driver after the 2x spec; the replay below must '
            f'reproduce phase_results.json): {drift}')
    lattice, _inst = D.build_lattice(DATA_ROOT)
    env = D.LatticeEnv(lattice)
    oracle = D.make_oracle(spec, lattice, lock_path=None)
    cache = D.phase_cache(spec, oracle, DATA_ROOT, lattice)
    state, records, chain, _states = D.phase_replay(root, spec, sha, lattice, env, oracle, cache)
    state, action = P.phase_step(state, records, env)
    res = rd_json(os.path.join(root, D.PHASE_RESULTS_FILE))
    note_input(os.path.join(root, D.PHASE_RESULTS_MANIFEST))
    ck('C', f'{name}: the replay terminates phase_complete and equals phase_results.json state',
       action.get('kind') == 'terminated' and (action.get('termination') or {}).get('reason') == 'phase_complete'
       and CJ(state) == CJ(res['state']))
    # (z, depth) -> eval dir (launch records of this root; cache entries; exit views of cached settled records)
    where = {}
    for n in [c['n'] for c in chain]:
        _ld, rec_p, man_p = D.launch_paths(root, n)
        lr = rd_json(rec_p)
        note_input(man_p)
        for r in lr.get('records') or []:
            where[(tuple(r['z']), r['depth'])] = os.path.join(root, r['eval_dir'])
    for src in spec.get('cache_sources') or []:
        for e in src['entries']:
            where.setdefault((tuple(e['z']), e['depth']), e['eval_dir'])
    for k, s in records.items():
        if s.get('served_as') == 'exit_view_of_settled_cache_record':
            where[k] = s['settled_eval_dir']
    missing = [k for k in records if k not in where]
    ck('C', f'{name}: every record ({len(records)}) has its eval dir', not missing, missing[:3])
    return {'name': name, 'spec': spec, 'lattice': lattice, 'env': env, 'records': records, 'state': state,
            'res': res, 'where': where, 'drift_start': drift}


def reprice_records(ph, evs, pricing):
    """Copies of the phase records with F (and a settled summary's exit_view.F) re-priced; everything else unchanged."""
    out = {}
    for k, s in ph['records'].items():
        s2 = copy.deepcopy(s)
        ev = evs[os.path.normpath(ph['where'][k])]
        if _fin(s.get('F')):
            cyc = s.get('K') if k[1] == P.DEPTH_SETTLED else s.get('read_cycle')
            p = ev.pricing(cyc)
            if p['F_recorded'] != s['F']:
                raise RuntimeError(f'{ph["name"]} {k}: summary F != row F at cycle {cyc}')
            s2['F'] = p['F'][pricing]
        xv = s.get('exit_view')
        if isinstance(xv, dict) and _fin(xv.get('F')):
            p = ev.pricing(xv['read_cycle'])
            if p['F_recorded'] != xv['F']:
                raise RuntimeError(f'{ph["name"]} {k}: exit_view F != row F at cycle {xv["read_cycle"]}')
            s2['exit_view'] = dict(xv, F=p['F'][pricing])
        out[k] = s2
    return out


def run_phase(ph, records):
    state = P.phase_initial_state(D.phase_config(ph['spec']))
    for _ in range(100000):
        state, action = P.phase_step(state, records, ph['env'])
        if action['kind'] == 'terminated':
            return state, {'kind': 'terminated', 'reason': action['termination']['reason'],
                           'stage': action['termination'].get('stage')}
        if action['kind'] == 'evaluate':
            lat = ph['lattice']
            miss = [lat.label(tuple(z)) for z in action['zs'] if (tuple(z), action['depth']) not in records]
            return state, {'kind': 'departs', 'stage': action['stage'], 'purpose': action['purpose'],
                           'depth': action['depth'], 'would_need': miss,
                           'n_would_need': len(miss)}
    raise RuntimeError('phase_step did not terminate')


def _poll_digest(ps):
    polls = (ps or {}).get('polls', []) + ([ps['poll']] if (ps or {}).get('poll') else [])
    return [[{'label': e['label'], 'class': e.get('settled_class') or e.get('exit_class'),
              'dF': e.get('dF_set') if e.get('dF_set') is not None else e.get('dF_exit'),
              'confirmation': (e.get('confirmation') or {}).get('result')} for e in p['classified']] for p in polls]


def digest(state):
    """The decisions of a phase state, element by element."""
    t = state.get('table') or {}
    eff = state.get('efficiency') or {}
    sel = state.get('candidate_selection') or {}
    pool = state.get('pool') or {}
    srch = ((state.get('search') or {}).get('state')) or {}
    return {
        'termination': (state.get('termination') or {}).get('reason'),
        'x0_F_exit': (t.get('x0') or {}).get('F_exit'),
        'table': [{'label': r['label'], 'class': r['class'], 'dF_exit': r['dF_exit'], 'e': r['e']}
                  for r in t.get('rows', [])],
        'table_classes': [[r['label'], r['class']] for r in t.get('rows', [])],
        'efficiency': {'branch': eff.get('branch'), 'n_not_worse': eff.get('n_not_worse'),
                       'class_counts': eff.get('class_counts')},
        'ladder': [p['label'] for p in (state.get('ladder') or {}).get('plans', [])],
        'candidates_picked': sel.get('picked'),
        'candidates': [{'label': c['label'], 'confirmation': (c.get('confirmation') or {}).get('result'),
                        'dF_set': (c.get('confirmation') or {}).get('dF_set'),
                        'offset': (c.get('confirmation') or {}).get('offset'), 'confirmed': c.get('confirmed'),
                        'poll': _poll_digest(c.get('poll_state'))} for c in state.get('candidates') or []],
        'pool': {'chosen_label': pool.get('chosen_label'),
                 'ranking': [[m['label'], m['F_set']] for m in sorted(
                     (m for m in pool.get('members', []) if m.get('eligible')),
                     key=lambda m: (float(m['F_set']), m['label']))]},
        'search': {'start': srch.get('config', {}).get('start'), 'final': srch.get('incumbent'),
                   'n_moves': max(0, len(srch.get('incumbent_history', [])) - 1),
                   'termination': (srch.get('termination') or {}).get('reason'),
                   'terminal_poll': _poll_digest(srch)[-1:] if srch else None},
    }


def decision_view(dg, lattice):
    """The parts of a digest that are DECISIONS (classes, picks, choices), not values."""
    lab = (lambda z: lattice.label(tuple(z)) if z is not None else None)
    return {
        'termination': dg['termination'],
        'table_classes': dg['table_classes'],
        'efficiency_branch': dg['efficiency']['branch'],
        'ladder': dg['ladder'],
        'candidates_picked': dg['candidates_picked'],
        'candidate_confirmations': [[c['label'], c['confirmation'], c['confirmed']] for c in dg['candidates']],
        'candidate_poll_classes': [[c['label'], [[[e['label'], e['class'], e['confirmation']] for e in p]
                                                 for p in c['poll']]] for c in dg['candidates']],
        'pool_chosen': dg['pool']['chosen_label'],
        'pool_order': [m[0] for m in dg['pool']['ranking']],
        'search_start': lab(dg['search']['start']), 'search_final': lab(dg['search']['final']),
        'search_moves': dg['search']['n_moves'], 'search_termination': dg['search']['termination'],
        'terminal_poll_classes': [[[e['label'], e['class'], e['confirmation']] for e in p]
                                  for p in (dg['search']['terminal_poll'] or [])],
    }


def diff_views(a, b):
    return {k: {'recorded': a[k], 'convention': b.get(k)} for k in a if CJ(a[k]) != CJ(b.get(k))}


def indistinguishable(ph, records, final_z, R, e_ev):
    """plan v4.1 section 4 (as the phase reports): every plan with a record within R of the final plan; settled
    against settled; exit-only plans exit against exit (P.classify_exit, e_floor = e_EV)."""
    lat = ph['lattice']
    inc = tuple(final_z)
    inc_set = records.get((inc, P.DEPTH_SETTLED))
    inc_exit = records.get((inc, P.DEPTH_EXIT))
    plans = {}
    for (z, d), s in records.items():
        plans.setdefault(z, {})[d] = s
    near = []
    for z, by in sorted(plans.items(), key=lambda kv: lat.label(kv[0])):
        if z == inc:
            continue
        if P.DEPTH_SETTLED in by and by[P.DEPTH_SETTLED].get('status') == 'settled' and inc_set is not None:
            c = P.classify_settled(by[P.DEPTH_SETTLED], inc_set, R)
            if abs(c['dF']) < R:
                near.append({'label': lat.label(z), 'depth': 'settled', 'dF': c['dF'], 'class': c['class'],
                             'V_pair': c['V_pair']})
        elif P.DEPTH_EXIT in by and by[P.DEPTH_EXIT].get('status') == 'certified' and inc_exit is not None:
            c = P.classify_exit(by[P.DEPTH_EXIT], inc_exit, R, e_ev)
            if abs(c['dF']) < R:
                near.append({'label': lat.label(z), 'depth': 'exit only', 'dF': c['dF'], 'class': c['class'],
                             'e': c['e']})
    nearest = {}
    for d in (P.DEPTH_SETTLED, P.DEPTH_EXIT):
        ref = inc_set if d == P.DEPTH_SETTLED else inc_exit
        if ref is None:
            continue
        cand = [(float(by[d]['F']) - float(ref['F']), lat.label(z)) for z, by in plans.items()
                if z != inc and d in by and _fin(by[d].get('F'))
                and by[d].get('status') in ('settled', 'certified')]
        if cand:
            m = min(cand, key=lambda t: abs(t[0]))
            nearest[d] = {'label': m[1], 'dF': m[0]}
    return {'final': lat.label(inc), 'within_R': near, 'nearest_by_depth': nearest}


def _reclass_entry(recs, z, z_inc, settled, R, e_ev):
    """One recorded comparison re-classified on re-priced records (settled-direct: P.classify_settled; exit:
    P.classify_exit with e_floor = e_EV and, for a confirm-candidate, P.confirm when both settled records exist)."""
    if settled:
        c = P.classify_settled(recs[(z, P.DEPTH_SETTLED)], recs[(z_inc, P.DEPTH_SETTLED)], R)
        return {'class': c['class'], 'dF': c['dF'], 'V_pair': c['V_pair'], 'failed': c['failed'],
                'confirmation': None}
    c = P.classify_exit(recs[(z, P.DEPTH_EXIT)], recs[(z_inc, P.DEPTH_EXIT)], R, e_ev)
    out = {'class': c['class'], 'dF': c['dF'], 'e': c['e'], 'confirmation': None}
    if c['class'] == 'confirm_candidate':
        if (z, P.DEPTH_SETTLED) in recs and (z_inc, P.DEPTH_SETTLED) in recs:
            conf = P.confirm(recs[(z, P.DEPTH_SETTLED)], recs[(z_inc, P.DEPTH_SETTLED)], recs[(z, P.DEPTH_EXIT)],
                             recs[(z_inc, P.DEPTH_EXIT)], c['e'], R)
            out['confirmation'] = conf['result']
            out['dF_set'] = conf['dF_set']
        else:
            out['confirmation'] = 'needs a settled confirmation that was never run'
    return out


def recorded_path(ph, recs):
    """Every comparison the RECORDED run made, re-classified on re-priced records (no new decision path is followed):
    the marginal-value table vs x0 (and the efficiency branch, the ladder and the candidate selection those rows would
    give), the candidate confirmations, every candidate-poll and search-poll entry against its poll's incumbent, the
    start pool's order."""
    st = ph['res']['state']
    cfg = st['config']
    lat = ph['lattice']
    R, e_ev = cfg['R'], cfg['e_ev']
    x0 = tuple(cfg['x0'])
    x0e = recs[(x0, P.DEPTH_EXIT)]
    rows, table_changes = [], []
    for r in st['table']['rows']:
        z = tuple(r['z'])
        new = P._table_row(lat, z, r['source'], recs[(z, P.DEPTH_EXIT)], x0e, R, e_ev)
        rows.append(new)
        if new['class'] != r['class']:
            table_changes.append({'label': r['label'], 'recorded': r['class'], 'convention': new['class'],
                                  'dF_exit_recorded': r['dF_exit'], 'dF_exit_convention': new['dF_exit'], 'e': new['e']})
    eff = P.efficiency_rule(rows, e_ev)
    sel, _picked = P.select_candidates(rows, cfg['n_candidates'])
    lad = P.ladder_plan(lat, cfg, [r for r in rows if r['source'] == 'screen'])
    confs = []
    for c in st['candidates']:
        z = tuple(c['z'])
        res = P.confirm(recs[(z, P.DEPTH_SETTLED)], recs[(x0, P.DEPTH_SETTLED)], recs[(z, P.DEPTH_EXIT)], x0e, c['e'], R)
        confs.append({'label': c['label'], 'recorded': c['confirmation']['result'], 'convention': res['result'],
                      'dF_set': res['dF_set'], 'dF_exit': res['dF_exit'], 'offset': res['offset'], 'e': c['e'],
                      'failed': res['failed']})

    def polls_of(ps, settled):
        out = []
        for p in ps['polls'] + ([ps['poll']] if ps.get('poll') else []):
            z_inc = tuple(p['z_inc'])
            ent = []
            for e in p['classified']:
                new = _reclass_entry(recs, tuple(e['z']), z_inc, settled, R, e_ev)
                rec_cls = e.get('settled_class') if settled else e.get('exit_class')
                rec_conf = (e.get('confirmation') or {}).get('result')
                ent.append({'label': e['label'], 'recorded': rec_cls, 'recorded_confirmation': rec_conf,
                            'recorded_dF': e.get('dF_set') if settled else e.get('dF_exit'), **new,
                            'changed': new['class'] != rec_cls or (not settled and new['confirmation'] != rec_conf)})
            out.append({'incumbent': lat.label(z_inc), 'entries': ent})
        return out

    settled_branch = st['efficiency']['branch'] == P.BRANCH_SETTLED_DIRECT
    cpolls = [{'candidate': c['label'], 'polls': polls_of(c['poll_state'], settled_branch)}
              for c in st['candidates'] if c.get('poll_state')]
    spolls = polls_of(st['search']['state'], settled_branch)
    members = []
    for m in st['pool']['members']:
        s = recs[(tuple(m['z']), P.DEPTH_SETTLED)]
        members.append({'name': m['name'], 'label': m['label'], 'eligible': m['eligible'],
                        'F_set_recorded': m['F_set'], 'F_set_convention': s['F']})
    order = sorted((m for m in members if m['eligible']), key=lambda m: (float(m['F_set_convention']), m['label']))
    rec_order = sorted((m for m in members if m['eligible']), key=lambda m: (float(m['F_set_recorded']), m['label']))
    return {
        'table': [{k: r[k] for k in ('label', 'source', 'F_exit', 'bar', 'dF_exit', 'e', 'class')} for r in rows],
        'table_changes': table_changes,
        'efficiency': {'branch': eff['branch'], 'recorded_branch': st['efficiency']['branch'],
                       'n_not_worse': eff['n_not_worse'], 'class_counts': eff['class_counts']},
        'candidate_selection': {'picked': sel['picked'], 'recorded_picked': st['candidate_selection']['picked'],
                                'qualified': sel['qualified']},
        'ladder': {'plans': [p['label'] for p in lad['plans']], 'recorded': [p['label'] for p in st['ladder']['plans']],
                   'best_duration': lad['best_duration'], 'node_years': lad['node_years']},
        'candidate_confirmations': confs,
        'candidate_polls': cpolls, 'search_polls': spolls,
        'pool': {'members': members, 'order': [m['label'] for m in order],
                 'recorded_order': [m['label'] for m in rec_order],
                 'chosen': order[0]['label'] if order else None, 'recorded_chosen': st['pool']['chosen_label']},
    }


def recorded_path_changes(rp):
    ch = {}
    if rp['table_changes']:
        ch['table_classes'] = [[t['label'], t['recorded'], t['convention']] for t in rp['table_changes']]
    if rp['efficiency']['branch'] != rp['efficiency']['recorded_branch']:
        ch['efficiency_branch'] = [rp['efficiency']['recorded_branch'], rp['efficiency']['branch']]
    if rp['candidate_selection']['picked'] != rp['candidate_selection']['recorded_picked']:
        ch['candidate_selection'] = [rp['candidate_selection']['recorded_picked'], rp['candidate_selection']['picked']]
    if rp['ladder']['plans'] != rp['ladder']['recorded']:
        ch['ladder'] = [rp['ladder']['recorded'], rp['ladder']['plans']]
    cc = [[c['label'], c['recorded'], c['convention']] for c in rp['candidate_confirmations']
          if c['recorded'] != c['convention']]
    if cc:
        ch['candidate_confirmations'] = cc
    for key in ('candidate_polls', 'search_polls'):
        items = rp[key] if key == 'search_polls' else [p for c in rp[key] for p in c['polls']]
        lst = [[p['incumbent'], e['label'], [e['recorded'], e['recorded_confirmation']], [e['class'], e['confirmation']]]
               for p in items for e in p['entries'] if e['changed']]
        if lst:
            ch[key] = lst
    if rp['pool']['order'] != rp['pool']['recorded_order']:
        ch['pool_order'] = [rp['pool']['recorded_order'], rp['pool']['order']]
    if rp['pool']['chosen'] != rp['pool']['recorded_chosen']:
        ch['pool_chosen'] = [rp['pool']['recorded_chosen'], rp['pool']['chosen']]
    return ch


def part_c(evs):
    out = {}
    for name in ('2x', '1x'):
        ph = load_phase(name)
        cfg = ph['state']['config']
        R, e_ev = cfg['R'], cfg['e_ev']
        base_state, base_end = run_phase(ph, ph['records'])
        rec_view = decision_view(digest(ph['res']['state']), ph['lattice'])
        base_view = decision_view(digest(base_state), ph['lattice'])
        ck('C', f'{name}: baseline re-run on the recorded summaries terminates phase_complete with the recorded '
                f'decisions (every element)', base_end.get('reason') == 'phase_complete'
           and not diff_views(rec_view, base_view), diff_views(rec_view, base_view))
        final_rec = ph['res']['state']['search']['state']['incumbent']
        per = {}
        for pricing in ALL_PRICINGS:
            recs = reprice_records(ph, evs, pricing)
            st, end = run_phase(ph, recs)
            dg = digest(st)
            view = decision_view(dg, ph['lattice'])
            changes = diff_views(rec_view, view) if end['kind'] == 'terminated' else None
            rp = recorded_path(ph, recs)
            per[pricing] = {'end': end, 'decisions_changed': (None if changes is None else sorted(changes)),
                            'changes': changes, 'digest': dg, 'recorded_path': rp,
                            'recorded_path_changes': recorded_path_changes(rp),
                            'indistinguishable_of_recorded_final': indistinguishable(ph, recs, final_rec, R, e_ev)}
            if end['kind'] == 'terminated' and view['search_final'] is not None and \
                    view['search_final'] != ph['lattice'].label(tuple(final_rec)):
                per[pricing]['indistinguishable_of_new_final'] = indistinguishable(
                    ph, recs, st['search']['state']['incumbent'], R, e_ev)
            log(f'{name} {pricing}: {end} changed={per[pricing]["decisions_changed"]}')
        ck('C', f'{name}: convention (i) re-run == baseline (no decision changes; (i) leaves F bitwise)',
           per['i_product']['end'].get('reason') == 'phase_complete' and per['i_product']['changes'] == {},
           per['i_product']['changes'])
        ck('C', f'{name}: recorded-path re-classification under (i) reproduces every recorded class, the branch, the '
                f'ladder, the picks, the confirmations and the pool order (no change)',
           per['i_product']['recorded_path_changes'] == {}, per['i_product']['recorded_path_changes'])
        rp_i = per['i_product']['recorded_path']
        ck('C', f'{name}: recorded-path re-classification under (i) reproduces every recorded dF bitwise',
           all(e['dF'] == e['recorded_dF'] for p in rp_i['search_polls'] + [q for c in rp_i['candidate_polls']
                                                                         for q in c['polls']] for e in p['entries'])
           and all(t['dF_exit'] == r['dF_exit'] for t, r in zip(rp_i['table'], ph['res']['state']['table']['rows'])))
        drift = D.code_drift(ph['spec'])
        other = [d for d in drift if d['file'] != 'p515_s56_search_driver.py']
        ck('C', f'{name}: code drift at the end == at the start (no file changed during the run)',
           not (other if name == '2x' else drift) and CJ(drift) == CJ(ph['drift_start']), drift)
        out[name] = {'spec_sha256': PHASES[name]['spec_sha'], 'root': PHASES[name]['root'], 'R': R, 'e_ev': e_ev,
                     'n_records': len(ph['records']), 'recorded_decisions': rec_view,
                     'recorded_digest': digest(ph['res']['state']), 'per_pricing': per,
                     'hours': ph['res']['hours']}
    return out


# ======================================================================================================================
#  PART D -- late cohorts (credit side only) and projections (PROJECTED)
# ======================================================================================================================
def part_d(table):
    late = []
    for r in table:
        for c in r['late_cohorts']:
            late.append({'label': r['label'], 'root': r['root'], 'eval_key16': r['eval_key16'],
                         'multiplier': r['multiplier'], 'depth': r['depth'], 'read_cycle': r['read_cycle'],
                         'node': c['node'], 'year': c['year'], 'P_mva': c['P_mva'], 'E_mwh': c['E_mwh'],
                         'rlf': c['rlf'], 'soh_T': c['soh_T'], 'h': c['h'], 'binding_in_min': c['binding_in_min'],
                         'converter_residual_eur': c['converter_residual_eur'], 'credit': c['credit']})
    return {'operating_margin': 'NOT COMPUTED: no definition of a cohort\'s last-block operating margin is supported '
                                'by the records without a judgement (candidate definitions in the report; Planner)',
            'late_cohort_credits': late}


def part_e(c_out):
    walls = {}
    v2 = rd_json(os.path.join(V2_ROOT, D.PHASE_RESULTS_FILE))       # the 2x v2 launches (v3 carries their hours)
    for name, ph in c_out.items():
        pl = ph['hours']['per_launch'] + (v2['hours']['per_launch'] if name == '2x' else [])
        walls[name] = {d: [x['wall_s'] / 3600.0 for x in pl if x['depth'] == d] for d in P.DEPTHS}
    s2, s1 = walls['2x']['settled'], walls['1x']['settled']
    e2, e1 = walls['2x']['exit'], walls['1x']['exit']
    allset = s2 + s1
    rng = lambda v: [min(v), max(v)] if v else None   # noqa: E731
    return {
        'basis': 'measured launch walls (phase_results.json hours.per_launch: 2x v2 + v3, 1x), both phases; one '
                 'launch = a block of up to 5 evaluations run in parallel; PROJECTED = n_launches x [min, max] '
                 'measured wall',
        'measured_walls_h': {'2x_settled': rng(s2), '1x_settled': rng(s1), '2x_exit': rng(e2), '1x_exit': rng(e1),
                             'n': {'2x_settled': len(s2), '1x_settled': len(s1), '2x_exit': len(e2),
                                   '1x_exit': len(e1)}},
        'one_settled_launch_h_PROJECTED': rng(allset),
        'two_settled_launches_h_PROJECTED': [2 * min(allset), 2 * max(allset)],
        'one_exit_launch_h_PROJECTED': rng(e2 + e1),
    }


# ======================================================================================================================
def main():
    global DATA_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT,
                    help='the checkout holding data/ (default: this script\'s directory); the code is imported from '
                         'this script\'s directory, e.g. a clean export of HEAD')
    a = ap.parse_args()
    DATA_ROOT = os.path.abspath(a.data_root)
    out_dir = os.path.abspath(a.out)
    os.chdir(DATA_ROOT)
    if not os.path.isdir(out_dir):
        print(f'refused: {out_dir} does not exist (the launch command creates it)', file=sys.stderr)
        return 2
    extra = sorted(set(os.listdir(out_dir)) - {'stdout.log', 'stderr.log'})
    if extra:
        print(f'refused: {out_dir} holds {extra}', file=sys.stderr)
        return 2
    if any(os.path.abspath(out_dir).startswith(os.path.abspath(os.path.join(REL, r))) for r in ROOTS):
        print('refused: --out inside a phase root', file=sys.stderr)
        return 2
    started = datetime.now(timezone.utc).isoformat()
    log(f'{SCRIPT}: zero solves; guard armed; pickle blocked')
    before = root_listing()
    errors = None
    result = {}
    prov_start = code_provenance()
    ck('0', 'every imported repository module equals its HEAD blob (code from a clean export of HEAD; this script '
            'itself is committed with its output, its sha256 recorded here)',
       all(v['equal'] for k, v in prov_start.items() if k != SCRIPT),
       {k: v for k, v in prov_start.items() if not v['equal'] and k != SCRIPT})
    try:
        tv = part_a()
        mappings = {}
        for name in ('2x', '1x'):
            _sp, _sha, spec = D.load_phase_spec(PHASES[name]['root'])
            mappings[name] = spec.get('mapping') or D.MAPPING_PARAMETERS
        evs, rows, gates = part_b(tv, mappings)
        evs = {os.path.normpath(k): v for k, v in evs.items()}
        table = per_eval_table(rows)
        gate_ok = not gates['G1_failures'] and not gates['G2_failures']
        result.update(tv_coefficients=tv, reproduction_gate={'pass': gate_ok, **gates}, evaluations=rows,
                      per_evaluation_table=table)
        if gate_ok:
            c_out = part_c(evs)
            result['phases'] = c_out
            result['late_cohort_check'] = part_d(table)
            result['projections'] = part_e(c_out)
        else:
            result['phases'] = 'NOT RUN: the reproduction gate failed (STOP, report)'
    except Exception as error:  # noqa: BLE001 -- recorded and reported; exit 3
        errors = {'error': f'{type(error).__name__}: {error}', 'traceback': traceback.format_exc()}
        print(errors['traceback'], file=sys.stderr, flush=True)
    after = root_listing()
    prov_end = code_provenance()
    ck('Z', 'code provenance unchanged during the run', CJ(prov_start) == CJ(prov_end))
    result['code_provenance'] = {'code_root': CODE_ROOT, 'data_root': DATA_ROOT, 'files': prov_start}
    ck('Z', 'no file inside the four phase roots was created, removed or modified (path, size, mtime)',
       before == after, {'n_before': len(before), 'n_after': len(after),
                         'changed': sorted(set(before.items()) ^ set(after.items()))[:5]})
    guard_fail = GUARD.verify(0)
    ck('Z', 'SolveProfileGuard verify(0): zero solves', not guard_fail, guard_fail)
    ck('Z', 'pickle load / loads: 0 calls', PICKLE_COUNTS == {'load': 0, 'loads': 0}, dict(PICKLE_COUNTS))
    n_ok = sum(c['ok'] for c in CHECKS)
    doc = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': sha256_file(os.path.abspath(__file__)),
           'git_head': _git('rev-parse', 'HEAD'), 'interpreter': sys.executable, 'started_utc': started,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'objective_convention': OBJECTIVE_CONVENTION,
           'conventions': CONVENTION_TEXT, 'solve_claim': 'zero solves: SolveProfileGuard(permitted=()) installed '
           'before any repository import, verified at 0; pickle.load/loads blocked and counted',
           'guard': {'counts': dict(GUARD.counts), 'verify_0_failures': guard_fail},
           'pickle_counts': dict(PICKLE_COUNTS), 'errors': errors, **result,
           'checks': CHECKS, 'n_checks': len(CHECKS), 'n_checks_ok': n_ok, 'all_checks_ok': n_ok == len(CHECKS)}
    path = os.path.join(out_dir, 'tv_repricing.json')
    with open(path, 'x') as handle:
        handle.write(GIO.dumps(doc, indent=1, sort_keys=True))
    inv = {'schema': 'p515_s56_tv_repricing_inputs_v1', 'note': 'sha256 and size of every input record this script '
           'read directly (the phase replay additionally verified every launch manifest hash)',
           'n_files': len(INPUTS), 'files': dict(sorted(INPUTS.items()))}
    ipath = os.path.join(out_dir, 'inputs_sha256.json')
    with open(ipath, 'x') as handle:
        handle.write(GIO.dumps(inv, indent=1, sort_keys=True))
    log(f'wrote {path} ({sha256_file(path)}); inputs {ipath} ({sha256_file(ipath)}, {len(INPUTS)} files); '
        f'checks {n_ok}/{len(CHECKS)}; guard {dict(GUARD.counts)} {guard_fail}; pickle {PICKLE_COUNTS}')
    return 0 if (n_ok == len(CHECKS) and errors is None) else 3


if __name__ == '__main__':
    sys.exit(main())
