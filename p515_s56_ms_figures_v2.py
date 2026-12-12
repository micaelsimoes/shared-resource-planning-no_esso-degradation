"""P5.15 S56, results restructuring material (author, 2026-12-12), Part B: operational illustration of the selected plan
n5_y2030_p1_e4 (1 MVA / 4 MWh at node 5, installed 2030) from the settled 300-cycle expected-profile (EV) evaluation at
the new 1x flexibility price (record label flex_price_multiplier 2.0), with the matching no-storage (x0) evaluation.
ZERO SOLVES, NO MODEL BUILD, NO PICKLE LOAD. A new file: nothing earlier is edited.

RECORDS (instance identity checked, C1-C3):
  plan  data/SRP1/Results/P515S56/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x
  x0    data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1
Representative years 2025 / 2030 / 2035 (each a 5-year block 2025-29, 2030-34, 2035-39), days Spring / Summer / Autumn /
Winter; EV = one scenario per block.

STYLE. The plotting module of the Section 4 storage figures is IMPORTED (manuscript_review/fig_storage_profiles.py, --us
mode which implies --v2): style(), _axes() geometry convention, the seasonal page width and axes x-extent, the colours
C_YEAR, BOUND_DASH, line widths, printed font sizes (_fs). The figures here need a second (lower) panel, so the drawing
functions below are variants of `draw_seasonal`: same page WIDTH (so the same inclusion scale and printed font sizes),
same left/right axes extent, the upper panel at the seasonal axes height (96.624 pt), and a lower panel added below it
(the page is taller). The summer/winter files use the SoH page width (388.512 pt, 1.00 textwidth; font scale _fs('soh')).

B1  fig_b1_unit_operation_<Season>.pdf (0.48 textwidth) and fig_b1_unit_operation_summer_winter.pdf (1.00 textwidth).
    Upper panel: stored energy (MWh) of the node-5 unit over each representative day of 2030 and 2035.
      series  multiscenario_terminal.json /blocks/TSO|<y>|<day>/shared_ess_schedule/5/soc_mwh (the TSO network model's
              shared_es_soc at the scenario-free copy x baseMVA, terminal cycle K = 300); x = h is the state at the end of
              hour h; x = 0 is INIT x E_av(y) (the initial condition of sess_soc_rule; not a recorded variable), as in v1.
      limits  MIN x E_av(y), MAX x E_av(y) dashed (definitions.ENERGY_STORAGE_MIN/MAX_ENERGY_STORED, imported);
              E_av(y) = evaluation_record.json /storage_per_node/5/published_available_capacity_terminal/<y>/e_available.
    Lower panel: net active power (MW), positive = charging, drawn as hourly steps (period p over [p, p+1)).
      series  multiscenario_terminal.json /blocks/TSO|<y>|<day>/shared_ess_schedule/5/pnet_mw = shared_es_pnet x baseMVA,
              with sess_pnet_rule (model_construction_helpers.py): shared_es_pnet == shared_es_pch - shared_es_pdch.
    2030 is drawn in the module's first-year colour (C_YEAR['2025']); 2035 keeps C_YEAR['2035'].
B2  fig_b2_displaced_flexibility_<Season>.pdf (0.48) and fig_b2_displaced_flexibility_summer_winter.pdf (1.00).
    Hourly DOWNWARD active-power flexibility procured in the ADN at node 5, 2035, without storage (x0) and with the
    selected unit; lower panel: displaced = x0 - plan (MW). Hourly steps.
      series  SRP1_distributed_terminal.xlsx sheet 'Consumption', rows Operator 'DSO', ADN Node ID 5, Year 2035, Quantity
              'Pc_flex, [MW]', Market Scenario 'Expected' (== scenario 0 rows, checked); network.py writes
              Pc_flex = (flex_p_up - flex_p_down) x baseMVA, so the downward part per load and hour is max(-Pc_flex, 0),
              summed over the ADN's loads. Valid only if up and down are not both nonzero in an hour (checked, B2b:
              sum |Pc_flex| against per_scenario_costs flexibility.p = sum (up + down)).
      cost    per_scenario_costs cost_flexibility = sum_h c_flex[h] baseMVA (flex_p_down + flex_q_down)
              (network._compute_cost_flexibility_per_scenario); c_flex = m x MarketData 'Flexibility' (the DSO arrays are
              m x the planning arrays, record flex_price_applied_in_child; m read from the record). Check B2c.
      reactive  'Qc_flex, [MVAr]' rows; material iff the downward reactive quantity exceeds 1 % of the downward active
              quantity over the plotted blocks (the two are priced at the same c_flex): then it would be drawn.
B3  table_b3_savings.csv, table_b3_unit.csv. Avoided DN flexibility cost and avoided TN generation cost (x0 - plan, EUR of
    total discounted planning cost, weighted = unweighted x admm_block_weight) per planning period x season, from
    component_levels_terminal.json /blocks/<block>/weighted/{flexibility_cost_internal (DSO blocks), generation_cost (TSO
    blocks)}; totals checked against tables v4 T4.dec.EV.dflex / T4.dec.EV.dgen and the records' totals_weighted (cent).
    Unit per period: the tables v4 T3 per-block quantities (p515_s56_degr_ladder_eval.ageing_columns) from
    s56_cost_breakdown.json per_cohort_throughput['5']['2030|<y>']: efc_per_day; E_rated = avg / (2 efc_per_day);
    AE = e_available_mwh / E_rated; SoH = soh_cumul (end of block).

SOURCES verified against every manifest that lists them before anything is drawn (child manifests, the phase2x end
evidence manifest, the pilot manifest, the D1d evidence manifest, the tables v4 manifest). GUARDS: SolveProfileGuard
(permitted=()) installed before any project import, verified at exactly 0; pickle.load / loads / Unpickler blocked (0
calls); pyomo Model.__init__ blocked (0 builds).

OUTPUT data/SRP1/Results/P515S56/ms_figures_v2/ (must exist and hold only run_stdout.log / run_stderr.log; every output
opened 'x'): PDFs (each drawn twice, equal sha256 required), previews, CSVs, ms_figures_v2_data.json, CAPTIONS.md,
manifest_inputs_sha256.json (before any figure), manifest_sha256.json. --post-run writes manifest_post_run_sha256.json.

Command (repo root, canonical interpreter, attached, both streams captured):
    mkdir data/SRP1/Results/P515S56/ms_figures_v2 && \\
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v2.py \\
        > data/SRP1/Results/P515S56/ms_figures_v2/run_stdout.log 2> data/SRP1/Results/P515S56/ms_figures_v2/run_stderr.log
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v2.py --post-run
Exit: 0 = every item written and every check holds; 3 = a check failed (its item not written); 1 = fault/refusal.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 Part B ms figures v2 (never solves)').install()

PICKLE_COUNTS = {'load': 0, 'loads': 0, 'Unpickler': 0}


def _blocked(kind):
    def f(*_a, **_k):
        PICKLE_COUNTS[kind] += 1
        raise RuntimeError(f'Part B: pickle.{kind} called -- no pickle loads are permitted')
    return f


pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')

from pyomo.core.base.PyomoModel import Model as _PyomoModel  # noqa: E402

BUILD_COUNTS = {'Model.__init__': 0}


def _blocked_model_init(*_a, **_k):
    BUILD_COUNTS['Model.__init__'] += 1
    raise RuntimeError('Part B: pyomo Model.__init__ called -- no model builds are permitted')


_PyomoModel.__init__ = _blocked_model_init

import definitions as DEFS  # noqa: E402 -- constants only
import gate_result_io as GRIO  # noqa: E402

sys.path.insert(0, os.path.join(REPO, 'manuscript_review'))
import fig_storage_profiles as FSP  # noqa: E402 -- the Section 4 figure module (style, geometry, fonts, colours)

pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import openpyxl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

S56 = os.path.join('data', 'SRP1', 'Results', 'P515S56')
OUT_DEFAULT = os.path.join(S56, 'ms_figures_v2')
P_DIR = os.path.join(S56, 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                     '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x')
X_DIR = os.path.join(S56, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1')
DIRS = {'plan': P_DIR, 'x0': X_DIR}
MAN_PHASE = os.path.join(S56, 'phase2x_ev_end_evidence_manifest_sha256.json')
MAN_PILOT = os.path.join(S56, 'pilot_ev_v1', 'manifest_sha256.json')
MAN_D1D = os.path.join(S56, 'degr_ladder_2x_d1d_evidence_manifest_sha256.json')
MAN_TABLES = os.path.join(S56, 'manuscript_tables_v4_manifest_sha256.json')
PHASE_V3 = os.path.join(S56, 'phase2x_ev_v3', 'phase_results.json')
EVAL_JSON = os.path.join(S56, 'degr_ladder_2x_eval_v2', 'degr_ladder_eval.json')
TABLES_JSON = os.path.join(S56, 'manuscript_tables_v4', 'tables.json')

EXPECT = {'plan': {'eval_key16': '241b04a8d9d43881', 'label': 'n5_y2030_p1_e4',
                   'F': 811825206.34, 'I': 944672.09, 'TV': 51071.49},
          'x0': {'eval_key16': '142a02890a1d630f', 'label': 'x0', 'F': 812007610.45, 'I': 0.0, 'TV': 0.0}}
NODE = '5'
DAYS = FSP.DAYS
YEARS_ALL = ('2025', '2030', '2035')
YEARS_B1 = ('2030', '2035')
YEAR_B2 = '2035'
PERIOD = {'2025': '2025-2029', '2030': '2030-2034', '2035': '2035-2039'}
DSO_NODES = ('5', '7', '9')
C_UNIT = {'2030': FSP.C_YEAR['2025'], '2035': FSP.C_YEAR['2035']}
C_X0 = '#777777'
CONTACT_TOL_MWH = 1e-4
# B1b: TSO / DSO-5 copies of the shared ESS, MWh and MW. Scratch trial 1 declared 1e-4 (copied from v1 A3, a 1 MWh
# unit) and measured 5.96e-4 MWh (SoC) / 1.80e-4 MW (pnet): the copies differ by the ADMM ESS consensus residual at
# K = 300 (the run's ESS primal tolerance is 0.1 x 2.5 MVA normalisation; worst ESS difference 1.21e-4 MW). Re-declared
# at 1e-3 after that trial (< 1/30 of a printed point on the energy axis); the measured values are recorded beside it.
COPY_TOL = 1e-3
# B1c: the network models' SoC denominator (xlsx SoC[MVAh] / SoC[%]) against the published E_av. v1 A5b used rel 1e-6;
# scratch trial 1 measured 2.66e-6 (2030) and 5.22e-6 (2035): the network models' terminal shared_es_e_rated_fixed is
# the E_av published one ESSO update earlier (v1 Blocked item 2; here neither year is at the SoH floor). Re-declared at
# rel 1e-5 after that trial; measured values recorded.
DEN_REL_TOL = 1e-5
SIGN_TOL_MWH = 1e-4             # B1f: SoC increments vs eta_ch pnet+ - pnet- / eta_dch
FLEX_ABS_TOL_MWH = 0.01         # B2b: sum |Pc_flex| vs flexibility.p (up + down), per block-day
FLEX_COST_TOL_EUR = 1.0         # B2c: hourly reconstruction vs per_scenario cost_flexibility, per block-day (unweighted)
REACTIVE_MATERIAL_SHARE = 0.01  # B2e
CENT = 0.005
LOG_NAMES = ('run_stdout.log', 'run_stderr.log')
OUT_DATA = 'ms_figures_v2_data.json'
OUT_MAN_IN = 'manifest_inputs_sha256.json'
OUT_MAN = 'manifest_sha256.json'
OUT_POST = 'manifest_post_run_sha256.json'
OUT_CAPTIONS = 'CAPTIONS.md'
PDF_META = {'Creator': 'p515_s56_ms_figures_v2.py (style: manuscript_review/fig_storage_profiles.py --us)',
            'CreationDate': None, 'ModDate': None}

# Geometry (pt). Seasonal files: the module's seasonal page width and axes x-extent; the upper panel at the module's
# seasonal axes height; a lower panel below. Two-panel files: the module's SoH page width (1.00 textwidth).
SEAS_W = FSP.SEASONAL_PAGE_PT[0]
AX_X, AX_W = FSP.SEASONAL_AXES_PT[0], FSP.SEASONAL_AXES_PT[2]
LOW_Y, LOW_H, GAP, UP_H = FSP.SEASONAL_AXES_PT[1], 54.0, 7.0, FSP.SEASONAL_AXES_PT[3]
LEG_ROOM = FSP.SEASONAL_PAGE_PT[1] - FSP.SEASONAL_AXES_PT[1] - FSP.SEASONAL_AXES_PT[3]
SEAS_H = LOW_Y + LOW_H + GAP + UP_H + LEG_ROOM
SW_W = FSP.SOH_PAGE_PT[0]
# right margin 6 -> 12 after scratch trial 1 ('24:00' clipped); column gap 14 -> 28 after trial 3 (left '24:00' and right
# '00:00' tick labels overlapped)
SW_COLGAP, SW_RIGHT, SW_TITLE, SW_LEG = 28.0, 12.0, 12.0, 16.0
SW_COLW = (SW_W - AX_X - SW_COLGAP - SW_RIGHT) / 2.0
SW_H = LOW_Y + LOW_H + GAP + UP_H + SW_TITLE + SW_LEG


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def _sha(rel):
    h = hashlib.sha256()
    with open(os.path.join(REPO, rel), 'rb') as handle:
        for blk in iter(lambda: handle.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _git(*args):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def _tracked(rel):
    return bool(_git('ls-files', '--', rel))


def _json(rel):
    with open(os.path.join(REPO, rel), encoding='utf-8') as h:
        return json.load(h)


def _maxabs(a, b):
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


# ------------------------------------------------------------------------------------------------------------- sources
def _manifest_entry(man_rel, path):
    m = _json(man_rel)
    if isinstance(m.get('files'), dict):
        e = m['files'].get(path)
        return None if e is None else (e['sha256'] if isinstance(e, dict) else e)
    if isinstance(m.get('output_files'), dict) and path in m['output_files']:
        e = m['output_files'][path]
        return e['sha256'] if isinstance(e, dict) else e
    v = m.get(path)
    return v if isinstance(v, str) else None


def source_plan():
    child = lambda d: os.path.join(d, 'child_manifest_sha256.json')  # noqa: E731
    plan = []
    for arm, d in DIRS.items():
        top = MAN_PHASE if arm == 'plan' else MAN_PILOT
        for f in ('multiscenario_terminal.json', 'evaluation_record.json', 's56_cost_breakdown.json',
                  'component_levels_terminal.json', os.path.join('results', 'SRP1_distributed_terminal.xlsx')):
            plan.append((os.path.join(d, f), [child(d), top]))
    plan.append((os.path.join(P_DIR, 'esso_capture', 's39_D', 'node5_cycle300.jsonl'), [child(P_DIR), MAN_PHASE]))
    plan.append((PHASE_V3, [MAN_PHASE]))
    plan.append((EVAL_JSON, [MAN_D1D]))
    plan.append((TABLES_JSON, [MAN_TABLES]))
    return plan


def verify_sources():
    rows, ok = [], True
    for path, mans in source_plan():
        if not os.path.exists(os.path.join(REPO, path)):
            rows.append({'path': path, 'exists': False, 'ok': False})
            ok = False
            continue
        sha = _sha(path)
        listed = []
        for man in mans:
            exp = _manifest_entry(man, path)
            listed.append({'manifest': man, 'manifest_sha256': _sha(man), 'manifest_tracked': _tracked(man),
                           'listed': exp is not None, 'expected': exp, 'equal': exp == sha})
        good = all(x['listed'] and x['equal'] for x in listed)
        ok &= good
        rows.append({'path': path, 'exists': True, 'sha256': sha, 'bytes': os.path.getsize(os.path.join(REPO, path)),
                     'tracked_in_git': _tracked(path), 'manifests': listed, 'ok': good})
    return ok, rows


# ------------------------------------------------------------------------------------------------------------- checks
class Checks:
    def __init__(self):
        self.items = []

    def add(self, item, name, ok, detail):
        self.items.append({'item': item, 'check': name, 'ok': bool(ok), 'detail': detail})
        _log(f'[{"ok" if ok else "FAIL"}] ({item}) {name}')

    def failed(self, item):
        return [c['check'] for c in self.items if c['item'] == item and not c['ok']]


# ------------------------------------------------------------------------------------------------------------- loading
def load_all():
    rec = {}
    for arm, d in DIRS.items():
        rec[arm] = {'er': _json(os.path.join(d, 'evaluation_record.json')),
                    'cb': _json(os.path.join(d, 's56_cost_breakdown.json')),
                    'ms': _json(os.path.join(d, 'multiscenario_terminal.json')),
                    'cl': _json(os.path.join(d, 'component_levels_terminal.json'))}
        wb = openpyxl.load_workbook(os.path.join(REPO, d, 'results', 'SRP1_distributed_terminal.xlsx'),
                                    read_only=True, data_only=True)
        rec[arm]['xl'] = {name: list(wb[name].iter_rows(values_only=True))
                          for name in ('Consumption', 'MarketData', 'SharedESS', 'Capacity Available', 'Run Metadata')}
        wb.close()
    return rec


# ------------------------------------------------------------------------------------------------------------- identity
def check_identity(rec, checks):
    ident = {}
    ok_all = True
    phase = _json(PHASE_V3)
    pool = [m for m in phase['report']['pool']['members'] if m.get('label') == EXPECT['plan']['label']]
    ev = _json(EVAL_JSON)
    for arm in ('plan', 'x0'):
        er, cb = rec[arm]['er'], rec[arm]['cb']
        inv = er['s56_investment']
        e = EXPECT[arm]
        F, I, TV = cb['total_planning_cost_eur'], cb['investment_cost_eur'], cb['terminal_value_credit_eur']
        d = {'eval_key': er['eval_key'], 'eval_dir_name': os.path.basename(DIRS[arm]),
             'lattice_label': inv['lattice_label'], 'candidate_label': er['candidate_label'],
             'candidate_canonical': er['candidate_canonical'], 'candidate_key': er['candidate_key'],
             'flex_price_multiplier': er['flex_price_multiplier'], 'cycles_run': er['cycles_run'],
             'status': er['status'], 'local_solve_failures': er['local_solve_failures'],
             's56_cohort_formulation': er['s56_cohort_formulation'],
             'available_energy_soh_point': er['ess_ageing_readback_terminal']['expected']['available_energy_soh_point'],
             'F_total_planning_cost_eur': F, 'I_eur': I, 'TV_eur': TV,
             'F_identity_I_plus_gross_minus_TV_abs': abs(I + cb['gross_operational_cost_eur'] - TV - F),
             'case': inv['case'], 'lattice_instance_sha256': inv['lattice_instance_sha256'],
             'ev_scenario_checksum': er['s56_ev_profiles']['ev_scenario_checksum'],
             'case_file_sha256': er['configuration'].get('case_file_sha256'),
             'xlsx_combined_scenario_sha256': [r[1] for r in rec[arm]['xl']['Run Metadata']
                                               if r[0] == 'Combined Scenario SHA-256'][0],
             'n_scenarios_per_block': sorted({b['n_scenarios'] for b in rec[arm]['ms']['blocks'].values()})}
        if arm == 'plan':
            d['phase2x_ev_v3_pool'] = [{'label': m['label'], 'status': m['status'], 'F_set': m['F_set'],
                                        'kind': m.get('kind')} for m in pool]
            settled = len(pool) == 1 and pool[0]['status'] == 'settled' and pool[0]['F_set'] == F
            canon_ok = (er['candidate_canonical']['nodes']['5']['2030'] == [1.0, 4.0]
                        and sum(sum(v) for n, by in er['candidate_canonical']['nodes'].items()
                                for v in by.values()) == 5.0)
        else:
            x = ev['x0']
            d['degr_ladder_eval_x0'] = {'status_settled': x['status_settled'], 'record_sha256': x['record_sha256'],
                                        'eval_key': x['eval_key'], 'F_set': x['F_set']}
            settled = (x['status_settled'] == 'settled' and x['eval_key'] == er['eval_key'] and x['F_set'] == F
                       and x['record_sha256'] == _sha(os.path.join(X_DIR, 'evaluation_record.json')))
            canon_ok = all(v == [0.0, 0.0] for by in er['candidate_canonical']['nodes'].values() for v in by.values())
        ok = (er['eval_key'].startswith(e['eval_key16']) and os.path.basename(DIRS[arm]).startswith(e['eval_key16'])
              and inv['lattice_label'] == e['label'] and canon_ok
              and er['flex_price_multiplier'] == 2.0 and er['cycles_run'] == 300 and er['status'] == 'certified'
              and er['local_solve_failures'] == 0 and settled
              and round(F, 2) == e['F'] and round(I, 2) == e['I'] and round(TV, 2) == e['TV']
              and d['F_identity_I_plus_gross_minus_TV_abs'] <= 1e-6 and d['n_scenarios_per_block'] == [1]
              and d['available_energy_soh_point'] == 'end')
        ident[arm] = d
        ok_all &= ok
        checks.add('id', f'C{1 if arm == "plan" else 2} identity {arm}: eval key {e["eval_key16"]}..., plan '
                         f'{e["label"]}, flex x2.0 (old label; new 1x), K = 300, certified, settled, 0 local failures, '
                         f'one scenario per block, F/I/TV = {e["F"]:,.2f} / {e["I"]:,.2f} / {e["TV"]:,.2f} to the cent',
                   ok, d)
    same = {k: [ident['plan'][k], ident['x0'][k]] for k in ('case', 'lattice_instance_sha256', 'ev_scenario_checksum',
                                                             'case_file_sha256', 'xlsx_combined_scenario_sha256',
                                                             's56_cohort_formulation')}
    ok3 = all(a == b for a, b in same.values())
    checks.add('id', 'C3 same instance: case, lattice instance, EV scenario checksum, case-file sha, xlsx combined '
                     'scenario sha, cohort formulation equal in both records', ok3, same)
    case = _json(ident['plan']['case'])
    years, days = list(case['Years'].keys()), list(case['Days'].keys())
    ok4 = tuple(years) == YEARS_ALL and tuple(days) == DAYS
    checks.add('id', 'C4 case-file year / day order (ESSO capture indices y, d)', ok4,
               {'case': ident['plan']['case'], 'case_sha256': _sha(ident['plan']['case']), 'years': years,
                'days': days, 'Years': case['Years'], 'Days': case['Days'], 'DiscountFactor': case['DiscountFactor']})
    return ident, case, ok_all and ok3 and ok4


# ------------------------------------------------------------------------------------------------------------- B1
def build_b1(rec, case, sha, checks):
    er, cb, ms, xl = rec['plan']['er'], rec['plan']['cb'], rec['plan']['ms'], rec['plan']['xl']
    ms_rel = os.path.join(P_DIR, 'multiscenario_terminal.json')
    er_rel = os.path.join(P_DIR, 'evaluation_record.json')
    es_rel = os.path.join(P_DIR, 'esso_capture', 's39_D', 'node5_cycle300.jsonl')
    lo_f, hi_f, init_f = (DEFS.ENERGY_STORAGE_MIN_ENERGY_STORED, DEFS.ENERGY_STORAGE_MAX_ENERGY_STORED,
                          DEFS.ENERGY_STORAGE_RELATIVE_INIT_SOC)
    # E_av (B1a)
    cap = {(r[0], r[1]): dict(zip((2025, 2030, 2035), r[2:5])) for r in xl['Capacity Available'][1:] if r[0] == 5}
    e_av, e_src = {}, {}
    for y in YEARS_B1:
        v_er = er['storage_per_node'][NODE]['published_available_capacity_terminal'][y]['e_available']
        v_cb = cb['per_cohort_throughput'][NODE][f'2030|{y}']['e_available_mwh']
        v_e6 = [bd['per_cohort']['1']['e_available_mwh'] for k, bd in
                cb['exit_certificate_e6']['per_node'][NODE]['block_day'].items() if k.startswith(y)]
        v_xl = cap[(5, 'Eavailable, [MVAh]')][int(y)]
        e_av[y] = v_er
        e_src[y] = {'evaluation_record': v_er, 's56_cost_breakdown_per_cohort_throughput': v_cb,
                    'exit_certificate_e6_per_day': v_e6, 'xlsx_capacity_available': v_xl,
                    'xlsx_rel_diff': abs(v_xl - v_er) / v_er}
    ok_a = all(d['evaluation_record'] == d['s56_cost_breakdown_per_cohort_throughput']
               and all(v == d['evaluation_record'] for v in d['exit_certificate_e6_per_day'])
               and d['xlsx_rel_diff'] <= 1e-12 for d in e_src.values())
    checks.add('b1', 'B1a E_av(y) = published available capacity: evaluation_record == s56_cost_breakdown == e6 '
                     'certificate (exact) == xlsx Capacity Available (rel 1e-12)', ok_a, e_src)
    bounds = {y: (lo_f * e_av[y], hi_f * e_av[y]) for y in YEARS_B1}

    soc, pnet, copies, data_series = {}, {}, {}, []
    for d in DAYS:
        for y in YEARS_B1:
            tso = ms['blocks'][f'TSO|{y}|{d}']['shared_ess_schedule'][NODE]
            dblk = ms['blocks'][f'DSO|{NODE}|{y}|{d}']['shared_ess_schedule']
            dk = list(dblk.keys())
            dso = dblk[dk[0]]
            s = [float(v) for v in tso['soc_mwh']]
            p = [float(v) for v in tso['pnet_mw']]
            assert len(s) == 24 and len(p) == 24, (y, d)
            soc[(d, y)], pnet[(d, y)] = s, p
            copies[f'{y}|{d}'] = {'dso_keys': dk, 'soc_tso_minus_dso_mwh': _maxabs(s, dso['soc_mwh']),
                                  'pnet_tso_minus_dso_mw': _maxabs(p, dso['pnet_mw']),
                                  'pnet_na_minus_expected_mw': tso['max_abs_na_minus_expected_p_mw']}
            start = init_f * e_av[y]
            data_series.append({
                'day': d, 'year': y, 'x_hour_soc': list(range(25)), 'soc_mwh': [start] + s,
                'x0_point': {'value_mwh': start, 'definition': 'ENERGY_STORAGE_RELATIVE_INIT_SOC x E_av(y)'},
                'pnet_mw_per_period_1_24': p,
                'soc_source': {'path': ms_rel, 'sha256': sha[ms_rel],
                               'key_path': f'/blocks/TSO|{y}|{d}/shared_ess_schedule/{NODE}/soc_mwh'},
                'pnet_source': {'path': ms_rel, 'sha256': sha[ms_rel],
                                'key_path': f'/blocks/TSO|{y}|{d}/shared_ess_schedule/{NODE}/pnet_mw'}})
    w_soc = max(v['soc_tso_minus_dso_mwh'] for v in copies.values())
    w_p = max(v['pnet_tso_minus_dso_mw'] for v in copies.values())
    checks.add('b1', 'B1b DSO-5 copy agrees with the plotted TSO copy within 1e-3 (SoC MWh, pnet MW; re-declared after '
                     'scratch trial 1, which used v1\'s 1e-4); one shared ESS in the DSO block', w_soc <= COPY_TOL and w_p <= COPY_TOL
               and all(len(v['dso_keys']) == 1 for v in copies.values()),
               {'worst_soc_mwh': w_soc, 'worst_pnet_mw': w_p, 'per_block': copies})

    # B1c xlsx SharedESS (TSO, node 5, Expected): SoC and P equal to the plotted series; network denominator vs E_av
    rows = xl['SharedESS']
    b1c = {}
    for d in DAYS:
        for y in YEARS_B1:
            sel = {r[4]: [float(v) for v in r[7:31]] for r in rows[1:]
                   if r[0] == int(NODE) and r[1] == 'TSO' and r[2] == int(y) and r[3] == d and r[5] == 'Expected'}
            esso = {r[4]: [float(v) for v in r[7:31]] for r in rows[1:]
                    if r[0] == int(NODE) and r[1] == 'ESSO' and r[2] == int(y) and r[3] == d}
            den = [a / b for a, b in zip(sel['SoC, [MVAh]'], sel['SoC, [%]']) if abs(b) > 1e-6]
            b1c[f'{y}|{d}'] = {'soc_xlsx_minus_plotted_mwh': _maxabs(sel['SoC, [MVAh]'], soc[(d, y)]),
                               'p_xlsx_minus_plotted_mw': _maxabs(sel['P, [MW]'], pnet[(d, y)]),
                               'denominator_max_rel_diff_vs_E_av': max(abs(x - e_av[y]) / e_av[y] for x in den),
                               'n_hours_denominator': len(den),
                               'esso_xlsx_p_minus_tso_pnet_mw': _maxabs(esso['P, [MW]'], pnet[(d, y)])}
    ok_c = (all(v['soc_xlsx_minus_plotted_mwh'] <= 1e-9 and v['p_xlsx_minus_plotted_mw'] <= 1e-9
                and v['denominator_max_rel_diff_vs_E_av'] <= DEN_REL_TOL for v in b1c.values())
            and list(rows[0][7:31]) == list(range(24)))
    checks.add('b1', 'B1c xlsx SharedESS TSO rows (node 5, Expected): SoC[MVAh] and P[MW] == plotted (1e-9); network '
                     'denominator SoC[MVAh]/SoC[%] == E_av within rel 1e-5 (re-declared after scratch trial 1, which used the v1 value '
                     '1e-6)', ok_c, {'worst_denominator_rel': max(v['denominator_max_rel_diff_vs_E_av'] for v in b1c.values()),
                                     'per_block': b1c})

    # B1d (reported) margins, contacts, closure
    b1d = {}
    for d in DAYS:
        for y in YEARS_B1:
            s = soc[(d, y)]
            lo, hi = bounds[y]
            b1d[f'{y}|{d}'] = {'min_soc_minus_lower_mwh': min(v - lo for v in s),
                               'min_upper_minus_soc_mwh': min(hi - v for v in s),
                               'hours_at_lower': sum(abs(v - lo) <= CONTACT_TOL_MWH for v in s),
                               'hours_at_upper': sum(abs(v - hi) <= CONTACT_TOL_MWH for v in s),
                               'soc_min_fraction_of_E_av': min(s) / e_av[y], 'soc_max_fraction_of_E_av': max(s) / e_av[y],
                               'closure_soc24_minus_init_mwh': s[-1] - init_f * e_av[y],
                               'max_abs_pnet_mw': max(abs(v) for v in pnet[(d, y)]),
                               'charged_mwh_grid_side': sum(max(v, 0.0) for v in pnet[(d, y)]),
                               'discharged_mwh_grid_side': sum(max(-v, 0.0) for v in pnet[(d, y)])}
    worst = min(min(v['min_soc_minus_lower_mwh'], v['min_upper_minus_soc_mwh']) for v in b1d.values())
    worst_cl = max(abs(v['closure_soc24_minus_init_mwh']) for v in b1d.values())
    checks.add('b1', 'B1d (reported) signed margins to the 10 % / 90 % lines, contacts at 1e-4 MWh, closure SoC(24) - '
                     '50 % E_av', True, {'worst_signed_margin_mwh': worst, 'worst_abs_closure_mwh': worst_cl,
                                         'per_day': b1d})

    # B1e (reported) ESSO cohort schedule (capture cycle 300) against the TSO copy; B1f sign convention
    esso = {}
    with open(os.path.join(REPO, es_rel), encoding='utf-8') as h:
        for line in h:
            r = json.loads(line)
            esso[(r['y_inv'], r['y'], r['d'], r['p'])] = r
    years, days = list(case['Years'].keys()), list(case['Days'].keys())
    yinv = years.index('2030')
    b1e, b1f = {}, {}
    for d in DAYS:
        for y in YEARS_B1:
            bd = cb['exit_certificate_e6']['per_node'][NODE]['block_day'][f'{y}|{d}']
            eta_ch, eta_dch = bd['eta_ch'], bd['eta_dch']
            e = init_f * e_av[y]
            recn, pn, pid = [], [], []
            for p in range(24):
                r = esso[(yinv, years.index(y), days.index(d), p)]
                e = e + eta_ch * r['pch'] - r['pdch'] / eta_dch
                recn.append(e)
                pn.append(r['pnet'])
                pid.append(abs(r['pnet'] - (r['pch'] - r['pdch'])))
            b1e[f'{y}|{d}'] = {'eta_ch': eta_ch, 'eta_dch': eta_dch,
                               'esso_recursion_soc_minus_tso_soc_mwh': _maxabs(recn, soc[(d, y)]),
                               'esso_pnet_minus_tso_pnet_mw': _maxabs(pn, pnet[(d, y)]),
                               'esso_window_fraction_min_e6': bd['per_cohort']['1']['window_fraction_min'],
                               'esso_window_fraction_max_e6': bd['per_cohort']['1']['window_fraction_max']}
            prev = init_f * e_av[y]
            res = []
            for s, p in zip(soc[(d, y)], pnet[(d, y)]):
                res.append(abs((s - prev) - (eta_ch * max(p, 0.0) - max(-p, 0.0) / eta_dch)))
                prev = s
            b1f[f'{y}|{d}'] = {'max_abs_esso_pnet_minus_pch_minus_pdch_mw': max(pid),
                               'max_abs_soc_increment_residual_mwh': max(res)}
    checks.add('b1', 'B1e (reported) ESSO cohort (y_inv 2030) schedule from the cycle-300 capture (recursion of ESSO row 3)'
                     ' and its pnet against the TSO copy', True,
               {'worst_soc_mwh': max(v['esso_recursion_soc_minus_tso_soc_mwh'] for v in b1e.values()),
                'worst_pnet_mw': max(v['esso_pnet_minus_tso_pnet_mw'] for v in b1e.values()),
                'per_block': b1e, 'source': {'path': es_rel, 'sha256': sha[es_rel]}})
    w_pid = max(v['max_abs_esso_pnet_minus_pch_minus_pdch_mw'] for v in b1f.values())
    w_res = max(v['max_abs_soc_increment_residual_mwh'] for v in b1f.values())
    checks.add('b1', 'B1f sign convention: ESSO capture pnet == pch - pdch (1e-9 MW) and the plotted TSO SoC increments == '
                     'eta_ch max(pnet,0) - max(-pnet,0)/eta_dch (1e-4 MWh): positive pnet = charging',
               w_pid <= 1e-9 and w_res <= SIGN_TOL_MWH,
               {'worst_pnet_identity_mw': w_pid, 'worst_soc_increment_residual_mwh': w_res, 'per_block': b1f,
                'model_rule': 'model_construction_helpers.sess_pnet_rule: shared_es_pnet == shared_es_pch - '
                              'shared_es_pdch; sess_soc_rule: soc += eta_ch pch dt - pdch dt / eta_dch'})
    data = {'figure': 'fig_b1_unit_operation_<Season>.pdf (4) and fig_b1_unit_operation_summer_winter.pdf',
            'record': 'network side: TSO model copy of the node-5 shared ESS at the scenario-free copy x baseMVA, '
                      'terminal capture at K = 300 (cohort installed 2030)',
            'units': 'SoC MWh (x = h: end of hour h, x = 0 initial condition); pnet MW per hour period 1..24, '
                     'drawn as steps over [h-1, h]; positive = charging (pch - pdch)',
            'series': data_series,
            'limits': [{'year': y, 'E_av_mwh': e_av[y], 'lower_mwh': bounds[y][0], 'upper_mwh': bounds[y][1],
                        'init_mwh': init_f * e_av[y],
                        'source': {'path': er_rel, 'sha256': sha[er_rel],
                                   'key_path': f'/storage_per_node/{NODE}/published_available_capacity_terminal/{y}'
                                               f'/e_available'}} for y in YEARS_B1],
            'constants': {'ENERGY_STORAGE_MIN_ENERGY_STORED': lo_f, 'ENERGY_STORAGE_MAX_ENERGY_STORED': hi_f,
                          'ENERGY_STORAGE_RELATIVE_INIT_SOC': init_f, 'source': 'definitions.py',
                          'sha256': _sha('definitions.py')},
            'colours': {'2030': C_UNIT['2030'] + " (fig_storage_profiles.C_YEAR['2025'])",
                        '2035': C_UNIT['2035'] + " (fig_storage_profiles.C_YEAR['2035'])"}}
    return {'soc': soc, 'pnet': pnet, 'bounds': bounds, 'e_av': e_av, 'init': init_f}, data


# ------------------------------------------------------------------------------------------------------------- B2
def _flex_rows(xl, node, y, d, qty, scen):
    return [r for r in xl['Consumption'][1:] if r[0] == 'DSO' and r[1] == int(node) and r[4] == int(y)
            and r[5] == d and r[6] == qty and r[7] == scen]


def build_b2(rec, sha, checks):
    m = {arm: rec[arm]['er']['flex_price_multiplier'] for arm in DIRS}
    assert m['plan'] == m['x0']
    mult = m['plan']
    down, b2a, b2b, b2c, react, data_rows = {}, {}, {}, {}, {}, []
    hdr_ok = {}
    for arm in ('x0', 'plan'):
        xl, ms = rec[arm]['xl'], rec[arm]['ms']
        hdr = xl['Consumption'][0]
        hdr_ok[arm] = list(hdr[9:33]) == list(range(24))
        price = {(r[0], r[1]): [float(v) for v in r[4:28]] for r in xl['MarketData'][1:]
                 if r[2] == 'Flexibility' and r[3] == 0}
        for d in DAYS:
            pf = _flex_rows(xl, NODE, YEAR_B2, d, 'Pc_flex, [MW]', 'Expected')
            qf = _flex_rows(xl, NODE, YEAR_B2, d, 'Qc_flex, [MVAr]', 'Expected')
            pf0 = _flex_rows(xl, NODE, YEAR_B2, d, 'Pc_flex, [MW]', 0)
            qf0 = _flex_rows(xl, NODE, YEAR_B2, d, 'Qc_flex, [MVAr]', 0)
            b2a[f'{arm}|{d}'] = {'n_loads': len(pf), 'load_ids_equal': [r[2] for r in pf] == [r[2] for r in pf0],
                                 'max_abs_expected_minus_s0_p': max(_maxabs(a[9:33], b[9:33]) for a, b in zip(pf, pf0)),
                                 'max_abs_expected_minus_s0_q': max(_maxabs(a[9:33], b[9:33]) for a, b in zip(qf, qf0))}
            pdn = [sum(max(-float(r[9 + h]), 0.0) for r in pf) for h in range(24)]
            pup = [sum(max(float(r[9 + h]), 0.0) for r in pf) for h in range(24)]
            qdn = [sum(max(-float(r[9 + h]), 0.0) for r in qf) for h in range(24)]
            qup = [sum(max(float(r[9 + h]), 0.0) for r in qf) for h in range(24)]
            down[(arm, d)] = pdn
            blk = ms['blocks'][f'DSO|{NODE}|{YEAR_B2}|{d}']
            sc = blk['per_scenario_costs']['0_0']
            w = blk['admm_block_weight']
            c = [mult * v for v in price[(int(YEAR_B2), d)]]
            cost = sum(c[h] * (pdn[h] + qdn[h]) for h in range(24))
            b2b[f'{arm}|{d}'] = {'sum_abs_pc_flex_mwh': sum(pdn) + sum(pup), 'flexibility_p_up_plus_down_mwh':
                                 sc['flexibility']['p'], 'abs_diff_mwh': abs(sum(pdn) + sum(pup) - sc['flexibility']['p']),
                                 'sum_down_mwh': sum(pdn), 'sum_up_mwh': sum(pup)}
            b2c[f'{arm}|{d}'] = {'hourly_reconstructed_cost_eur_per_day': cost,
                                 'per_scenario_cost_flexibility_eur_per_day': sc['cost_flexibility'],
                                 'abs_diff_eur_per_day': abs(cost - sc['cost_flexibility']),
                                 'rel_diff': abs(cost - sc['cost_flexibility']) / max(1.0, abs(sc['cost_flexibility'])),
                                 'admm_block_weight': w, 'hourly_reconstructed_weighted_eur': cost * w,
                                 'component_levels_weighted_flexibility_cost_internal_eur':
                                     rec[arm]['cl']['blocks'][f'DSO|{NODE}|{YEAR_B2}|{d}']['weighted'][
                                         'flexibility_cost_internal'],
                                 'abs_diff_weighted_eur': abs(cost * w - rec[arm]['cl']['blocks'][
                                     f'DSO|{NODE}|{YEAR_B2}|{d}']['weighted']['flexibility_cost_internal'])}
            react[f'{arm}|{d}'] = {'q_down_mvarh': sum(qdn), 'q_up_mvarh': sum(qup), 'p_down_mwh': sum(pdn)}
            for h in range(24):
                data_rows.append({'arm': arm, 'day': d, 'hour_period': h + 1, 'p_down_mw': pdn[h], 'p_up_mw': pup[h],
                                  'q_down_mvar': qdn[h], 'q_up_mvar': qup[h], 'c_flex_eur_per_mwh': c[h]})
    ok_a = all(v['n_loads'] == 32 and v['load_ids_equal'] and v['max_abs_expected_minus_s0_p'] == 0.0
               and v['max_abs_expected_minus_s0_q'] == 0.0 for v in b2a.values()) and all(hdr_ok.values())
    checks.add('b2', 'B2a xlsx Consumption DSO-5 2035 Pc_flex / Qc_flex: 32 loads, Expected rows == scenario-0 rows '
                     '(exact), hour columns 0..23', ok_a, b2a)
    w_b = max(v['abs_diff_mwh'] for v in b2b.values())
    checks.add('b2', f'B2b no material simultaneous up/down: sum |Pc_flex| == flexibility.p (up + down) within '
                     f'{FLEX_ABS_TOL_MWH} MWh per block-day', w_b <= FLEX_ABS_TOL_MWH, {'worst_mwh': w_b, 'per_block': b2b})
    w_c = max(v['abs_diff_eur_per_day'] for v in b2c.values())
    checks.add('b2', f'B2c hourly reconstruction sum_h m c_flex[h] (p_down + q_down) == per_scenario cost_flexibility '
                     f'within {FLEX_COST_TOL_EUR} EUR per block-day (x admm_block_weight reported against component '
                     f'levels)', w_c <= FLEX_COST_TOL_EUR,
               {'worst_abs_eur_per_day': w_c, 'worst_rel': max(v['rel_diff'] for v in b2c.values()),
                'worst_abs_weighted_eur': max(v['abs_diff_weighted_eur'] for v in b2c.values()),
                'flex_price_multiplier_from_records': m, 'per_block': b2c,
                'note': 'the record evaluates flex_p_down + flex_q_down directly, including barrier-level negative '
                        'values (~-1e-10 pu) that the net xlsx quantity cannot separate; hence a tolerance, not equality'})
    qd = sum(v['q_down_mvarh'] for v in react.values())
    pd = sum(v['p_down_mwh'] for v in react.values())
    cbq = {arm: rec[arm]['cb']['flexibility_cost_eur']['per_dso'][NODE] for arm in DIRS}
    share = qd / pd if pd else None
    material = share is not None and share >= REACTIVE_MATERIAL_SHARE
    checks.add('b2', f'B2e (reported) reactive materiality: downward reactive / downward active quantity over the plotted '
                     f'blocks = {share:.3g} (material iff >= {REACTIVE_MATERIAL_SHARE}); not material -> not drawn',
               True, {'share': share, 'material': material, 'q_down_mvarh_total': qd, 'p_down_mwh_total': pd,
                      'per_block': react, 's56_cost_breakdown_per_dso_5_all_blocks_weighted_eur': cbq})
    disp = {d: [a - b for a, b in zip(down[('x0', d)], down[('plan', d)])] for d in DAYS}
    data = {'figure': 'fig_b2_displaced_flexibility_<Season>.pdf (4) and fig_b2_displaced_flexibility_summer_winter.pdf',
            'quantity': 'hourly downward active-power flexibility procured by the DSO of the ADN at node 5, 2035, sum '
                        'over its 32 loads; MW per hour period 1..24 (= MWh in that hour); drawn as steps over [h-1, h]',
            'definition': 'p_down[h] = sum_loads max(-Pc_flex[load, h], 0); Pc_flex = (flex_p_up - flex_p_down) x '
                          'baseMVA (network.py process_results); displaced = p_down(x0) - p_down(plan)',
            'sources': {arm: {'path': os.path.join(DIRS[arm], 'results', 'SRP1_distributed_terminal.xlsx'),
                              'sha256': sha[os.path.join(DIRS[arm], 'results', 'SRP1_distributed_terminal.xlsx')],
                              'key_path': "sheet 'Consumption': Operator == 'DSO', ADN Node ID == 5, Year == 2035, "
                                          "Day == <day>, Quantity == 'Pc_flex, [MW]' (and 'Qc_flex, [MVAr]'), Market "
                                          "Scenario == 'Expected'; columns J..AG = hours 0..23",
                              'price_key_path': "sheet 'MarketData': Year == 2035, Day == <day>, Quantity == "
                                                "'Flexibility', Market Scenario == 0; x flex_price_multiplier"}
                        for arm in DIRS},
            'hourly': {d: {'x0_p_down_mw': down[('x0', d)], 'plan_p_down_mw': down[('plan', d)],
                           'displaced_mw': disp[d], 'daily_displaced_mwh': sum(disp[d])} for d in DAYS},
            'rows': data_rows}
    return {'down': down, 'disp': disp, 'rows': data_rows}, data


# ------------------------------------------------------------------------------------------------------------- B3
def build_b3(rec, case, sha, checks):
    cl = {arm: rec[arm]['cl'] for arm in DIRS}
    ms = {arm: rec[arm]['ms'] for arm in DIRS}
    cl_rel = {arm: os.path.join(DIRS[arm], 'component_levels_terminal.json') for arm in DIRS}
    tj = _json(TABLES_JSON)
    t4 = {'dflex': tj['cells']['T4.dec.EV.dflex'], 'dgen': tj['cells']['T4.dec.EV.dgen']}
    # weights: same in both records; equal to Years x Days / (1 + r)^(y - y0)
    keys = sorted(cl['plan']['blocks'].keys())
    wchk = {}
    for k in keys:
        b0, b1 = cl['plan']['blocks'][k], cl['x0']['blocks'][k]
        y, d = b0['year'], b0['day']
        w_case = float(case['Years'][y]) * float(case['Days'][d]) / (1.0 + float(case['DiscountFactor'])) ** (
            int(y) - int(YEARS_ALL[0]))
        wchk[k] = {'plan': b0['admm_block_weight'], 'x0': b1['admm_block_weight'], 'case_formula': w_case,
                   'multiscenario_plan': ms['plan']['blocks'][k]['admm_block_weight']}
    ok_w = (set(keys) == set(cl['x0']['blocks'].keys()) and len(keys) == 48
            and all(v['plan'] == v['x0'] == v['multiscenario_plan'] and abs(v['plan'] - v['case_formula'])
                    <= 1e-12 * v['plan'] for v in wchk.values()))
    checks.add('b3', 'B3a block set (48) and admm_block_weight equal in both records and == Years[y] x Days[d] / '
                     '1.02^(y - 2025) (rel 1e-12)', ok_w, {'weight_convention': cl['plan']['weight_convention'],
                                                            'per_block': wchk})
    # per-block consistency: weighted == unweighted per_scenario x weight; DSO generation 0; TSO flex 0
    cons = {}
    for arm in DIRS:
        for k in keys:
            b = cl[arm]['blocks'][k]
            sc = ms[arm]['blocks'][k]['per_scenario_costs']['0_0']
            w = b['admm_block_weight']
            if b['kind'] == 'DSO':
                cons[f'{arm}|{k}'] = {'flex_weighted_minus_cost_flexibility_x_w': b['weighted']['flexibility_cost_internal']
                                      - sc['cost_flexibility'] * w, 'generation_cost_weighted': b['weighted']['generation_cost']}
            else:
                cons[f'{arm}|{k}'] = {'gen_weighted_minus_conventional_cost_x_w': b['weighted']['generation_cost']
                                      - sc['generation_conventional_cost'] * w,
                                      'flexibility_cost_internal_weighted': b['weighted']['flexibility_cost_internal']}
    ok_c = all(abs(v.get('flex_weighted_minus_cost_flexibility_x_w', 0.0)) <= 1e-6
               and abs(v.get('gen_weighted_minus_conventional_cost_x_w', 0.0)) <= 1e-6
               and v.get('generation_cost_weighted', 0.0) == 0.0 and v.get('flexibility_cost_internal_weighted', 0.0) == 0.0
               for v in cons.values())
    checks.add('b3', 'B3b per block: weighted flexibility_cost_internal (DSO) == per_scenario cost_flexibility x w and '
                     'weighted generation_cost (TSO) == generation_conventional_cost x w (1e-6 EUR); DSO generation 0, '
                     'TSO flexibility 0', ok_c, {'worst_flex_eur': max(abs(v.get('flex_weighted_minus_cost_flexibility_x_w',
                                                                                 0.0)) for v in cons.values()),
                                                 'worst_gen_eur': max(abs(v.get('gen_weighted_minus_conventional_cost_x_w',
                                                                                0.0)) for v in cons.values()),
                                                 'per_block': cons})
    rows, sums = [], {'dflex': 0.0, 'dgen': 0.0}
    grid = {}
    for y in YEARS_ALL:
        for d in DAYS:
            r = {'period': PERIOD[y], 'block_year': y, 'season': d,
                 'admm_block_weight': cl['plan']['blocks'][f'TSO|{y}|{d}']['admm_block_weight']}
            r['tn_generation_cost_x0_eur'] = cl['x0']['blocks'][f'TSO|{y}|{d}']['weighted']['generation_cost']
            r['tn_generation_cost_plan_eur'] = cl['plan']['blocks'][f'TSO|{y}|{d}']['weighted']['generation_cost']
            r['avoided_tn_generation_cost_eur'] = r['tn_generation_cost_x0_eur'] - r['tn_generation_cost_plan_eur']
            tot = 0.0
            for n in DSO_NODES:
                a = cl['x0']['blocks'][f'DSO|{n}|{y}|{d}']['weighted']['flexibility_cost_internal']
                b = cl['plan']['blocks'][f'DSO|{n}|{y}|{d}']['weighted']['flexibility_cost_internal']
                r[f'dn{n}_flexibility_cost_x0_eur'] = a
                r[f'dn{n}_flexibility_cost_plan_eur'] = b
                r[f'avoided_dn{n}_flexibility_cost_eur'] = a - b
                tot += a - b
            r['avoided_dn_flexibility_cost_eur'] = tot
            sums['dflex'] += tot
            sums['dgen'] += r['avoided_tn_generation_cost_eur']
            grid[(y, d)] = r
            rows.append(r)
    rec_tot = {q: cl['x0']['totals_weighted'][f] - cl['plan']['totals_weighted'][f]
               for q, f in (('dflex', 'flexibility_cost_internal'), ('dgen', 'generation_cost'))}
    blocksum = {arm: {f: sum(b['weighted'][f] for b in cl[arm]['blocks'].values()) - cl[arm]['totals_weighted'][f]
                      for f in ('flexibility_cost_internal', 'generation_cost')} for arm in DIRS}
    tot_chk = {q: {'sum_of_table_cells_eur': sums[q], 'record_totals_weighted_x0_minus_plan_eur': rec_tot[q],
                   'tables_v4_cell': t4[q]['id'], 'tables_v4_value_plan_minus_x0_eur': t4[q]['value'],
                   'abs_diff_vs_record_eur': abs(sums[q] - rec_tot[q]),
                   'abs_diff_vs_tables_v4_eur': abs(sums[q] + t4[q]['value']),
                   'sum_cents': round(sums[q], 2), 'tables_v4_cents': round(-t4[q]['value'], 2),
                   'k_eur_1dp': round(sums[q] / 1000.0, 1)} for q in sums}
    ok_t = (all(v['abs_diff_vs_record_eur'] < CENT and v['abs_diff_vs_tables_v4_eur'] < CENT
                and v['sum_cents'] == v['tables_v4_cents'] for v in tot_chk.values())
            and tot_chk['dflex']['k_eur_1dp'] == 845.4 and tot_chk['dgen']['k_eur_1dp'] == 230.6
            and all(abs(v) <= 1e-6 for a in blocksum.values() for v in a.values()))
    checks.add('b3', 'B3c table sums == record totals_weighted differences == tables v4 T4.dec.EV.dflex / dgen (negated) '
                     'to the cent; 845.4 and 230.6 kEUR; block sums == totals_weighted in each record (1e-6 EUR)', ok_t,
               {'totals': tot_chk, 'blocksum_minus_totals_weighted': blocksum,
                'tables_v4_cells': {q: t4[q] for q in t4}})
    # unit per period (tables v4 T3 per-block quantities)
    cb = rec['plan']['cb']
    er = rec['plan']['er']
    cap = {r[1]: dict(zip((2025, 2030, 2035), r[2:5])) for r in rec['plan']['xl']['Capacity Available'][1:]
           if r[0] == 5}
    pct = cb['per_cohort_throughput'][NODE]
    unit, uchk = [], {}
    cb_rel = os.path.join(P_DIR, 's56_cost_breakdown.json')
    for y in YEARS_B1:
        c = pct[f'2030|{y}']
        e_rated = c['avg_throughput_mwh_per_day'] / (2.0 * c['efc_per_day'])
        ae = c['e_available_mwh'] / e_rated
        unit.append({'period': PERIOD[y], 'block_year': y, 'efc_per_day': c['efc_per_day'],
                     'avg_throughput_mwh_per_day': c['avg_throughput_mwh_per_day'], 'e_rated_mwh_derived': e_rated,
                     'e_available_mwh': c['e_available_mwh'], 'available_energy_fraction': ae,
                     'soh_end_of_block': c['soh_cumul'],
                     'source': {'path': cb_rel, 'sha256': sha[cb_rel],
                                'key_path': f'/per_cohort_throughput/{NODE}/2030|{y}'}})
        key = {'2030': '(1, 1)', '2035': '(1, 2)'}[y]
        uchk[y] = {'e_rated_minus_4_mwh': e_rated - 4.0,
                   'efc_vs_evaluation_record': c['efc_per_day']
                   - er['storage_per_node'][NODE]['efc_per_day_per_cohort_year'][key],
                   'soh_vs_evaluation_record': c['soh_cumul']
                   - er['storage_per_node'][NODE]['terminal_soh_per_active_cohort_year'][key],
                   'soh_vs_xlsx_capacity_available': c['soh_cumul'] - cap['SoH, [%]'][int(y)],
                   'ae_minus_soh': ae - c['soh_cumul']}
    ok_u = (set(pct.keys()) == {'2030|2030', '2030|2035'}
            and all(abs(v['e_rated_minus_4_mwh']) <= 1e-9 and abs(v['efc_vs_evaluation_record']) <= 1e-12
                    and v['soh_vs_evaluation_record'] == 0.0 and abs(v['soh_vs_xlsx_capacity_available']) <= 1e-12
                    and abs(v['ae_minus_soh']) <= 1e-9 for v in uchk.values()))
    checks.add('b3', 'B3d unit per period (T3 per-block formula): one live cohort (5, 2030); E_rated derived == 4 MWh '
                     '(1e-9); efc and SoH == evaluation_record storage_per_node; SoH == xlsx Capacity Available; AE == '
                     'SoH (end point)', ok_u, {'per_period': uchk, 'live_cohort_blocks': sorted(pct.keys())})
    data = {'table': 'B3', 'objective_convention': 'EUR of total discounted planning cost, discount rate 2 %; weighted = '
                     'unweighted x admm_block_weight = Years[y] x Days[d] / 1.02^(y - 2025) (component_levels_terminal '
                     'weight_convention); avoided = x0 - plan (positive = saving); gross operational cost components, '
                     'interface settlement excluded; TV and I not included in these two components',
            'source_key_paths': {'dn_flexibility': '/blocks/DSO|<n>|<y>|<day>/weighted/flexibility_cost_internal',
                                 'tn_generation': '/blocks/TSO|<y>|<day>/weighted/generation_cost'},
            'sources': {arm: {'path': cl_rel[arm], 'sha256': sha[cl_rel[arm]]} for arm in DIRS},
            'rows': rows, 'totals': tot_chk, 'unit': unit,
            'unit_formula': 'tables v4 T3 per-block (p515_s56_degr_ladder_eval.ageing_columns): efc_per_day = avg / (2 '
                            'E_rated); E_rated = avg / (2 efc_per_day); AE = e_available_mwh / E_rated; SoH = soh_cumul '
                            '(end of block); EFC/day is the block average over the representative days (day-weighted), '
                            'AE and SoH are end-of-block values applied to the whole block (SoH point "end")'}
    return {'grid': grid, 'rows': rows, 'unit': unit, 'totals': tot_chk}, data


# ------------------------------------------------------------------------------------------------------------- drawing
def _fs(kind):
    return FSP._fs('seasonal' if kind == 'seasonal' else 'soh')


def _add(fig, rect, page):
    w, h = page
    x, y, aw, ah = rect
    return fig.add_axes([x / w, y / h, aw / w, ah / h])


def _hour_axis(ax, labels, fs):
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_locator(FixedLocator([0, 6, 12, 18, 24]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f'{int(round(v)):02d}:00'))
    if not labels:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel('Hour', labelpad=2.0, fontsize=fs['label'])


def _num(fmt):
    """Tick formatter with the typographic minus (U+2212; axes.unicode_minus does not reach a FuncFormatter)."""
    return FuncFormatter(lambda v, _p=None: format(v, fmt).replace('-', '\u2212'))


def _steps(ax, vals, **kw):
    ax.step(list(range(25)), list(vals) + [vals[-1]], where='post', **kw)


def _b1_panels(ax_e, ax_p, day, b1, fs, ylabels=True, xlabels=True):
    ax_e.grid(True)
    ax_p.grid(True)
    for y in YEARS_B1:
        ax_e.hlines(b1['bounds'][y], 0, 24, colors=C_UNIT[y], lw=0.7, linestyles=[FSP.BOUND_DASH])
    for y in YEARS_B1:
        ax_e.plot(range(25), [b1['init'] * b1['e_av'][y]] + b1['soc'][(day, y)], color=C_UNIT[y], lw=1.4,
                  solid_capstyle='round', zorder=3)
        _steps(ax_p, b1['pnet'][(day, y)], color=C_UNIT[y], lw=1.0, zorder=3)
    ax_p.axhline(0.0, color='#555555', lw=0.5, zorder=2)
    ax_e.set_ylim(0, 3.6)
    ax_e.yaxis.set_major_locator(FixedLocator([0.0, 1.0, 2.0, 3.0]))
    ax_e.yaxis.set_major_formatter(_num('.1f'))
    ax_p.set_ylim(-1.2, 1.2)
    ax_p.yaxis.set_major_locator(FixedLocator([-1.0, 0.0, 1.0]))
    ax_p.yaxis.set_major_formatter(_num('.1f'))
    for ax in (ax_e, ax_p):
        ax.tick_params(labelsize=fs['tick'])
    _hour_axis(ax_e, False, fs)
    _hour_axis(ax_p, xlabels, fs)
    if ylabels:
        ax_e.set_ylabel('Stored energy (MWh)', labelpad=3.0, fontsize=fs['label'])
        ax_p.set_ylabel('Net power (MW)', labelpad=3.0, fontsize=fs['label'])
    else:
        ax_e.tick_params(labelleft=False)
        ax_p.tick_params(labelleft=False)


def _b1_handles():
    return [Line2D([], [], color=C_UNIT['2030'], lw=1.4, label='2030'),
            Line2D([], [], color=C_UNIT['2035'], lw=1.4, label='2035'),
            Line2D([], [], color='#555555', lw=0.7, ls=FSP.BOUND_DASH, label=FSP.LABELS['current']['bound'])]


B2_UP_LIM, B2_LOW_LIM = (0.0, 50.0), (-0.3, 1.2)


def _b2_panels(ax_f, ax_d, day, b2, fs, ylabels=True, xlabels=True):
    ax_f.grid(True)
    ax_d.grid(True)
    _steps(ax_f, b2['down'][('x0', day)], color=C_X0, lw=1.4, zorder=3)
    _steps(ax_f, b2['down'][('plan', day)], color=FSP.C_YEAR['2035'], lw=0.8, zorder=4)
    _steps(ax_d, b2['disp'][day], color=FSP.C_YEAR['2035'], lw=1.0, zorder=3)
    ax_d.axhline(0.0, color='#555555', lw=0.5, zorder=2)
    ax_f.set_ylim(*B2_UP_LIM)
    ax_f.yaxis.set_major_locator(FixedLocator([0, 10, 20, 30, 40, 50]))
    ax_f.yaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f'{int(round(v))}'))
    ax_d.set_ylim(*B2_LOW_LIM)
    ax_d.yaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
    ax_d.yaxis.set_major_formatter(_num('.1f'))
    for ax in (ax_f, ax_d):
        ax.tick_params(labelsize=fs['tick'])
    _hour_axis(ax_f, False, fs)
    _hour_axis(ax_d, xlabels, fs)
    if ylabels:
        ax_f.set_ylabel('Flexibility (MW)', labelpad=3.0, fontsize=fs['label'])
        ax_d.set_ylabel('Displaced (MW)', labelpad=3.0, fontsize=fs['label'])
    else:
        ax_f.tick_params(labelleft=False)
        ax_d.tick_params(labelleft=False)


def _b2_handles():
    return [Line2D([], [], color=C_X0, lw=1.4, label='No storage'),
            Line2D([], [], color=FSP.C_YEAR['2035'], lw=0.8, label='With the selected unit')]


def draw_seasonal2(kind, day, payload):
    page = (SEAS_W, SEAS_H)
    fig = plt.figure(figsize=(SEAS_W * FSP.PT, SEAS_H * FSP.PT))
    ax_lo = _add(fig, (AX_X, LOW_Y, AX_W, LOW_H), page)
    ax_up = _add(fig, (AX_X, LOW_Y + LOW_H + GAP, AX_W, UP_H), page)
    fs = _fs('seasonal')
    if kind == 'b1':
        _b1_panels(ax_up, ax_lo, day, payload, fs)
        handles = _b1_handles()
    else:
        _b2_panels(ax_up, ax_lo, day, payload, fs)
        handles = _b2_handles()
    fig.align_ylabels([ax_up, ax_lo])
    ax_up.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0,
                 fontsize=fs['legend'], handlelength=1.8, handletextpad=0.5, labelspacing=0.2)
    return fig


def draw_summer_winter(kind, payload):
    page = (SW_W, SW_H)
    fig = plt.figure(figsize=(SW_W * FSP.PT, SW_H * FSP.PT))
    fs = _fs('soh')
    axes = []
    for i, day in enumerate(('Summer', 'Winter')):
        x = AX_X + i * (SW_COLW + SW_COLGAP)
        ax_lo = _add(fig, (x, LOW_Y, SW_COLW, LOW_H), page)
        ax_up = _add(fig, (x, LOW_Y + LOW_H + GAP, SW_COLW, UP_H), page)
        if kind == 'b1':
            _b1_panels(ax_up, ax_lo, day, payload, fs, ylabels=(i == 0))
        else:
            _b2_panels(ax_up, ax_lo, day, payload, fs, ylabels=(i == 0))
        ax_up.set_title(day, loc='left', fontsize=fs['label'], pad=2.0)
        axes.append((ax_up, ax_lo))
    fig.align_ylabels([axes[0][0], axes[0][1]])
    handles = _b1_handles() if kind == "b1" else _b2_handles()
    top = (LOW_Y + LOW_H + GAP + UP_H + SW_TITLE) / SW_H
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(AX_X / SW_W, top), borderaxespad=0.0, ncol=3,
               fontsize=fs['legend'], handlelength=1.8, handletextpad=0.5, columnspacing=1.2, frameon=False)
    return fig


# ------------------------------------------------------------------------------------------------------------- output
def _write_x(out_dir, name, data, mode='w'):
    with open(os.path.join(out_dir, name), 'x' if mode == 'w' else 'xb',
              **({'encoding': 'utf-8'} if mode == 'w' else {})) as h:
        h.write(data)


def _write_csv(out_dir, name, header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(header)
    for r in rows:
        w.writerow([('' if r.get(k) is None else (repr(r[k]) if isinstance(r[k], float) else r[k])) for k in header])
    _write_x(out_dir, name, buf.getvalue())
    return name


def _pdf_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', metadata=PDF_META)
    return buf.getvalue()


def _png_bytes(fig, frac):
    buf = io.BytesIO()
    scale = frac * FSP.TEXTWIDTH_PT / fig.get_figwidth() / 72.0
    fig.savefig(buf, format='png', dpi=300 * scale)
    return buf.getvalue()


def _compose(pngs, out_dir, name):
    """2 x 2 layout of the four seasonal files at 0.48 textwidth (as fig_storage_profiles.preview)."""
    from PIL import Image, ImageDraw
    px = lambda pt: int(round(pt / 72.0 * 300))  # noqa: E731
    tw = px(FSP.TEXTWIDTH_PT)
    ims = [Image.open(io.BytesIO(b)) for b in pngs]
    w, h = ims[0].size
    gap_v = px(12)
    canvas = Image.new('RGB', (tw + 2 * px(6), 2 * h + gap_v + 2 * px(6)), 'white')
    for i, im in enumerate(ims):
        canvas.paste(im, (px(6) + (0 if i % 2 == 0 else tw - w), px(6) + (i // 2) * (h + gap_v)))
    ImageDraw.Draw(canvas).rectangle([px(6) - 1, 0, px(6) + tw, canvas.size[1] - 1], outline=(200, 200, 200))
    buf = io.BytesIO()
    canvas.save(buf, format='png', dpi=(300, 300))
    _write_x(out_dir, name, buf.getvalue(), mode='b')


def captions_md(ident, b1, b2, b3, d_b2, written, script_sha, head):
    t = b3['totals']
    g = b3['grid']
    lines = ['# Part B (author, 2026-12-12): figures B1, B2 and table B3 -- caption proposals', '',
             f'Generated by `p515_s56_ms_figures_v2.py` (sha256 `{script_sha}`), run at git HEAD `{head}`. The script '
             'is uncommitted at run time: its commit hash is the commit that adds it (to be recorded by the Planner).',
             '', 'Records (eval keys; flexibility price recorded as multiplier 2.0 = the new 1x label):', '',
             f'- selected plan n5_y2030_p1_e4: `{ident["plan"]["eval_key"]}` ({P_DIR})',
             f'- no storage x0: `{ident["x0"]["eval_key"]}` ({X_DIR})', '',
             'Objective convention (B3): EUR of total discounted planning cost (2 %), block weight = years x days / '
             '1.02^(y - 2025); avoided = x0 - plan.', '',
             '## B1 -- operation of the selected unit', '',
             '**Proposal.** Stored energy (top) and net active power (bottom, positive = charging) of the selected unit '
             '(1 MVA / 4 MWh at node 5, installed 2030) over the representative days of 2030 and 2035, expected-profile '
             'evaluation at the reference flexibility price, settled at K = 300.',
             f'Dashed lines: 10 % and 90 % of the available energy E_av = {b1["e_av"]["2030"]:.3f} MWh (2030) and '
             f'{b1["e_av"]["2035"]:.3f} MWh (2035), end-of-block state of health; each day starts and ends at 50 % of '
             'E_av.', '',
             'Files: ' + ', '.join(f'`{n}`' for n in written if n.startswith('fig_b1')), '',
             '## B2 -- displaced flexibility', '',
             '**Proposal.** Downward active-power flexibility procured hourly in the active distribution network at node '
             '5 in 2035, without storage and with the selected unit (top), and the difference (bottom).',
             'Expected-profile evaluations at the reference flexibility price, settled at K = 300; the unit reduces the '
             'procured downward flexibility by ' + ', '.join(f'{sum(b2["disp"][d]):.2f}' for d in DAYS)
             + ' MWh on the spring, summer, autumn and winter days.', '',
             'Files: ' + ', '.join(f'`{n}`' for n in written if n.startswith('fig_b2')), '',
             '## B3 -- where the savings arise', '',
             '**Proposal.** Avoided distribution-network flexibility cost and avoided transmission-network generation '
             'cost of the selected plan against no storage, by planning period and representative season (kEUR, '
             'discounted), and the operation of the unit in each period.',
             'Expected-profile evaluations at the reference flexibility price, settled at K = 300; equivalent full '
             'cycles per day are block averages, available-energy fraction and SoH are end-of-block values.', '']
    for q, title in (('avoided_dn_flexibility_cost_eur', 'Avoided DN flexibility cost (kEUR)'),
                     ('avoided_tn_generation_cost_eur', 'Avoided TN generation cost (kEUR)')):
        lines += [f'**{title}**', '', '| period | ' + ' | '.join(DAYS) + ' | total |', '|---' * 6 + '|']
        for y in YEARS_ALL:
            vals = [g[(y, d)][q] for d in DAYS]
            lines.append(f'| {PERIOD[y]} | ' + ' | '.join(f'{v / 1000:.1f}' for v in vals) + f' | {sum(vals) / 1000:.1f} |')
        cols = [sum(g[(y, d)][q] for y in YEARS_ALL) for d in DAYS]
        lines.append('| total | ' + ' | '.join(f'{v / 1000:.1f}' for v in cols) + f' | {sum(cols) / 1000:.1f} |')
        lines.append('')
    lines += [f'Totals to the cent: DN flexibility {t["dflex"]["sum_cents"]:,.2f} EUR (tables v4 T4.dec.EV.dflex '
              f'{t["dflex"]["tables_v4_value_plan_minus_x0_eur"]:,.2f}); TN generation {t["dgen"]["sum_cents"]:,.2f} EUR '
              f'(T4.dec.EV.dgen {t["dgen"]["tables_v4_value_plan_minus_x0_eur"]:,.2f}). Cells rounded independently.', '',
              '**Selected unit, per period**', '', '| period | EFC/day | AE | SoH (end) |', '|---|---|---|---|']
    for u in b3['unit']:
        lines.append(f'| {u["period"]} | {u["efc_per_day"]:.4f} | {u["available_energy_fraction"]:.4f} | '
                     f'{u["soh_end_of_block"]:.4f} |')
    split = {n: sum(r[f'avoided_dn{n}_flexibility_cost_eur'] for r in b3['rows']) for n in DSO_NODES}
    lines += ['', 'Avoided DN flexibility cost by network (kEUR, all periods): '
              + ', '.join(f'DN {n} {v / 1000:.1f}' for n, v in split.items()) + '.', '',
              'Files: `table_b3_savings.csv`, `table_b3_unit.csv`; per-DN columns in the CSV.', '']
    return '\n'.join(lines) + '\n'


def post_run(out_dir):
    files = sorted(f for f in os.listdir(out_dir) if f != OUT_POST)
    man = {'created_utc': _utc(), 'script': os.path.basename(__file__), 'script_sha256': _sha(os.path.basename(__file__)),
           'files': {f: _sha(os.path.join(out_dir, f)) for f in files}}
    _write_x(out_dir, OUT_POST, json.dumps(man, indent=1, sort_keys=True) + '\n')
    print(f'wrote {os.path.join(out_dir, OUT_POST)} ({len(files)} files)')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', default=OUT_DEFAULT)
    ap.add_argument('--post-run', action='store_true')
    args = ap.parse_args()
    out = args.out_dir
    if args.post_run:
        return post_run(out)
    if not os.path.isdir(out):
        print(f'refused: output dir {out} does not exist (create it, attached run)', file=sys.stderr)
        return 1
    extra = [f for f in os.listdir(out) if f not in LOG_NAMES]
    if extra:
        print(f'refused: output dir {out} holds {extra} (only {LOG_NAMES} allowed)', file=sys.stderr)
        return 1
    lock = os.path.join(out, '.run.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)   # refuses a concurrent copy
    os.close(fd)
    started = _utc()
    try:
        FSP.V2['on'] = True
        FSP.US['on'] = True
        FSP.style()
        ok_src, src_rows = verify_sources()
        for r in src_rows:
            _log(f'[{"ok" if r["ok"] else "FAIL"}] source {r["path"]} {r.get("sha256", "")[:16]}')
        sha = {r['path']: r['sha256'] for r in src_rows if r.get('exists')}
        head = _git('rev-parse', 'HEAD')
        script_sha = _sha(os.path.basename(__file__))
        man_in = {'created_utc': _utc(), 'git_head': head, 'sources': src_rows,
                  'style_module': {'path': 'manuscript_review/fig_storage_profiles.py',
                                   'sha256': _sha('manuscript_review/fig_storage_profiles.py'),
                                   'tracked_in_git': _tracked('manuscript_review/fig_storage_profiles.py')},
                  'script': {'path': os.path.basename(__file__), 'sha256': script_sha,
                             'tracked_in_git': _tracked(os.path.basename(__file__))}}
        _write_x(out, OUT_MAN_IN, GRIO.dumps(man_in, indent=1, sort_keys=True, default=GRIO.json_default_item) + '\n')
        if not ok_src:
            print('refused: a source is missing or differs from a manifest listing', file=sys.stderr)
            return 1

        checks = Checks()
        rec = load_all()
        ident, case, ok_id = check_identity(rec, checks)
        b1, data_b1 = build_b1(rec, case, sha, checks)
        b2, data_b2 = build_b2(rec, sha, checks)
        b3, data_b3 = build_b3(rec, case, sha, checks)
        id_fail = bool(checks.failed('id'))

        figs = []
        if not id_fail and not checks.failed('b1'):
            figs += [(f'fig_b1_unit_operation_{d}', 'b1', 0.48, lambda d=d: draw_seasonal2('b1', d, b1)) for d in DAYS]
            figs.append(('fig_b1_unit_operation_summer_winter', 'b1', 1.00, lambda: draw_summer_winter('b1', b1)))
        if not id_fail and not checks.failed('b2'):
            figs += [(f'fig_b2_displaced_flexibility_{d}', 'b2', 0.48, lambda d=d: draw_seasonal2('b2', d, b2))
                     for d in DAYS]
            figs.append(('fig_b2_displaced_flexibility_summer_winter', 'b2', 1.00,
                         lambda: draw_summer_winter('b2', b2)))
        written, determinism, previews = {}, {}, {}
        for name, item, frac, maker in figs:
            f1 = maker()
            clip = FSP.clipped_text(f1)
            p1 = _pdf_bytes(f1)
            png = _png_bytes(f1, frac)
            plt.close(f1)
            f2 = maker()
            p2 = _pdf_bytes(f2)
            plt.close(f2)
            s1, s2 = hashlib.sha256(p1).hexdigest(), hashlib.sha256(p2).hexdigest()
            determinism[name] = {'sha256_first': s1, 'sha256_second': s2, 'equal': s1 == s2, 'clipped': clip}
            checks.add(item, f'{name}: deterministic PDF (drawn twice, equal sha256) and no clipped text',
                       s1 == s2 and not clip, determinism[name])
            if s1 == s2 and not clip:
                _write_x(out, f'{name}.pdf', p1, mode='b')
                pn = f'preview_{name}_{frac:.2f}textwidth.png'
                _write_x(out, pn, png, mode='b')
                previews[name] = png
                written[f'{name}.pdf'] = s1
                _log(f'wrote {name}.pdf {s1[:16]}')
        for kind, stem in (('b1', 'fig_b1_unit_operation'), ('b2', 'fig_b2_displaced_flexibility')):
            names = [f'{stem}_{d}' for d in DAYS]
            if all(n in previews for n in names):
                _compose([previews[n] for n in names], out, f'preview_{stem}_four_seasons_0.48textwidth.png')

        csvs = []
        if not id_fail and not checks.failed('b1'):
            rows = []
            for s in data_b1['series']:
                lim = [x for x in data_b1['limits'] if x['year'] == s['year']][0]
                for h in range(25):
                    rows.append({'year': s['year'], 'day': s['day'], 'hour': h, 'soc_mwh': s['soc_mwh'][h],
                                 'soc_is_initial_condition': h == 0,
                                 'pnet_mw_period_ending_this_hour': None if h == 0 else s['pnet_mw_per_period_1_24'][h - 1],
                                 'e_available_mwh': lim['E_av_mwh'], 'lower_10pct_mwh': lim['lower_mwh'],
                                 'upper_90pct_mwh': lim['upper_mwh']})
            csvs.append(_write_csv(out, 'fig_b1_unit_operation.csv',
                                   ['year', 'day', 'hour', 'soc_mwh', 'soc_is_initial_condition',
                                    'pnet_mw_period_ending_this_hour', 'e_available_mwh', 'lower_10pct_mwh',
                                    'upper_90pct_mwh'], rows))
        if not id_fail and not checks.failed('b2'):
            rows = []
            for d in DAYS:
                for h in range(24):
                    x = [r for r in b2['rows'] if r['arm'] == 'x0' and r['day'] == d and r['hour_period'] == h + 1][0]
                    p = [r for r in b2['rows'] if r['arm'] == 'plan' and r['day'] == d and r['hour_period'] == h + 1][0]
                    rows.append({'year': YEAR_B2, 'adn_node': NODE, 'day': d, 'hour_period': h + 1,
                                 'p_down_no_storage_mw': x['p_down_mw'], 'p_down_with_unit_mw': p['p_down_mw'],
                                 'displaced_mw': x['p_down_mw'] - p['p_down_mw'],
                                 'q_down_no_storage_mvar': x['q_down_mvar'], 'q_down_with_unit_mvar': p['q_down_mvar'],
                                 'p_up_no_storage_mw': x['p_up_mw'], 'p_up_with_unit_mw': p['p_up_mw'],
                                 'c_flex_eur_per_mwh_applied': p['c_flex_eur_per_mwh']})
            csvs.append(_write_csv(out, 'fig_b2_displaced_flexibility.csv', list(rows[0].keys()), rows))
        if not id_fail and not checks.failed('b3'):
            csvs.append(_write_csv(out, 'table_b3_savings.csv', list(b3['rows'][0].keys()), b3['rows']))
            ucols = [k for k in b3['unit'][0].keys() if k != 'source']
            csvs.append(_write_csv(out, 'table_b3_unit.csv', ucols, b3['unit']))
        n_expected_csv = 4
        all_items_ok = not any(checks.failed(i) for i in ('id', 'b1', 'b2', 'b3'))
        if all_items_ok:
            _write_x(out, OUT_CAPTIONS, captions_md(ident, b1, b2, b3, data_b2, sorted(written), script_sha, head))

        rec_out = {'schema': 'p515_s56_ms_figures_v2', 'task': 'P5.15 S56 results restructuring material, Part B '
                   '(author, 2026-12-12): figures B1, B2, table B3', 'started_utc': started, 'finished_utc': _utc(),
                   'git_head': head, 'interpreter': sys.executable, 'script_sha256': script_sha,
                   'instance': ident,
                   'price_label_note': 'records carry flex_price_multiplier 2.0 (the old 2x label); the manuscript now '
                                       'labels this level 1x (author, 2026-12-12)',
                   'objective_convention': data_b3['objective_convention'],
                   'figure_b1': data_b1, 'figure_b2': data_b2, 'table_b3': data_b3,
                   'layout': {'b1': 'two stacked panels sharing the hour axis: stored energy (upper, module seasonal '
                                    'axes height) and net power (lower, steps); per-season pages at the module seasonal '
                                    'page width (0.48 textwidth), summer/winter page at the module SoH page width '
                                    '(1.00 textwidth) with two columns sharing y',
                              'b2': 'two stacked panels: downward flexibility without storage (grey, 1.4 pt) and with '
                                    'the unit (orange, 0.8 pt, on top) and the displaced difference (lower); common '
                                    'y-limits over the four seasons',
                              'geometry_pt': {'seasonal_page': [SEAS_W, SEAS_H], 'summer_winter_page': [SW_W, SW_H],
                                              'lower_axes_height': LOW_H, 'gap': GAP, 'upper_axes_height': UP_H}},
                   'checks': checks.items, 'n_checks': len(checks.items),
                   'n_failed': sum(not c['ok'] for c in checks.items),
                   'determinism': determinism, 'written_pdfs': written, 'csvs': csvs,
                   'guards': {'solve_guard_counts': dict(GUARD.counts), 'solve_guard_verify': GUARD.verify(0),
                              'pickle_counts': dict(PICKLE_COUNTS), 'build_counts': dict(BUILD_COUNTS)},
                   'style': {'module': 'manuscript_review/fig_storage_profiles.py', 'mode': '--us (implies --v2)'}}
        _write_x(out, OUT_DATA, GRIO.dumps(rec_out, indent=1, sort_keys=True, default=GRIO.json_default_item) + '\n')
        outs = sorted(f for f in os.listdir(out) if f not in LOG_NAMES + (OUT_MAN, '.run.lock'))
        man = {'created_utc': _utc(), 'files': {f: _sha(os.path.join(out, f)) for f in outs},
               'note': 'outputs; the logs and the script are hashed by --post-run (manifest_post_run_sha256.json)'}
        _write_x(out, OUT_MAN, json.dumps(man, indent=1, sort_keys=True) + '\n')

        gfail = GUARD.verify(0)
        guards_ok = (not gfail and all(v == 0 for v in PICKLE_COUNTS.values()) and BUILD_COUNTS['Model.__init__'] == 0)
        _log(f'guards: solve {GUARD.counts} verify {gfail}; pickle {PICKLE_COUNTS}; builds {BUILD_COUNTS}')
        _log(f'checks: {len(checks.items) - rec_out["n_failed"]}/{len(checks.items)} ok; written {len(written)}/10 PDFs, '
             f'{len(csvs)}/{n_expected_csv} CSVs')
        if not guards_ok:
            return 1
        return 0 if rec_out['n_failed'] == 0 and len(written) == 10 and len(csvs) == n_expected_csv else 3
    finally:
        os.remove(lock)


if __name__ == '__main__':
    sys.exit(main())
