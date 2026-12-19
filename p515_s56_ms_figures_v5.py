"""P5.15 S56, cross-network figure (author order 2026-12-13): the shared ESS at node 5 and the ADN at node 7 on the
representative SUMMER day of 2030, with and without the selected unit, from EXISTING evaluation records only.
ZERO SOLVES, NO MODEL BUILD, NO PICKLE LOAD. A new file: p515_s56_ms_figures_v2.py (IMPORTED for its loaders, identity
checks C1-C4, drawing helpers and style geometry), its outputs, supplement v8 and the manuscript are read, never edited.

RECORDS (identity checked: v2's C1-C4 and I1-I2 below)
  E14  x0 (no storage)  data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1
  E23  1 MVA / 4 MWh at node 5, installed 2030, cycling + calendar aging, terminal credit in the objective
       data/SRP1/Results/P515S56/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x
  Both: expected-profile model (one scenario per block), record flex_price_multiplier 2.0 = paper 1x, 300 cycles.
  I1: supplement v8 S7_evaluation_record.csv rows E14 / E23 (F to the cent, price, level, aging, credit, cycles, plan).

QUANTITIES (year 2030, day Summer, periods 0..23 zero-based = manuscript t = 1..24 = plotted interval [t-1, t] h)
  Q1 ESS net active power at node 5, positive = charging: multiscenario_terminal.json /blocks/TSO|2030|Summer/
     shared_ess_schedule/5/pnet_mw (TSO copy x baseMVA; the source of the manuscript Figure fig_b1, v2 B1);
     sess_pnet_rule: shared_es_pnet == shared_es_pch - shared_es_pdch. E14 has no unit (0, checked in the xlsx).
  Q2 ADN imports at the TN-DN interface (positive = TN -> ADN): xlsx 'Interface PF' P rows, Market Scenario 'Expected'.
     DSO side = pg_adn = pg[ref] - (shared ESS at the reference bus) (model_construction_helpers.
     interface_pf_p_distribution_def); TSO side = pc_adn = pc + interface_delta_p (+ legs, fixed 0 on the ADMM path)
     (interface_pf_p_transmission_def). PLOTTED: the DSO side; both sides and their residual reported per hour.
  Q3 ADN flexibility, 32 loads per ADN: xlsx 'Consumption' DSO rows, Quantity 'Pc_flex, [MW]', 'Expected';
     network.py process_results writes Pc_flex = (flex_p_up - flex_p_down) x baseMVA; flex_p_up enters the node demand
     with + (more consumption = UPWARD), flex_p_down with - (load reduction = DOWNWARD). Per hour: up = sum max(Pc_flex,
     0), down = sum max(-Pc_flex, 0).
  Q5 hour-by-hour attribution budget (interpretation; not plotted) and limits at bound (voltage, branch, interface,
     TN conventional generation, ESS converter and SoC); Q6 daily energies per ADN; Q7 per-network horizon split of the
     avoided DN flexibility cost (component_levels_terminal.json weighted flexibility_cost_internal, x0 - plan).
  CROSS-CHECKS only (never sources): supplement v8 S9 CSVs, ms_figures_v3 fig_b2_per_adn_hourly.csv.

FIGURES fig_b4_alt{A,B,C}_storage_adn7_summer_2030.pdf at 1.00 textwidth (page width = the module's SoH page width,
388.512 pt; fonts FSP._fs('soh'), i.e. as fig_b1_unit_operation_summer_winter.pdf, drawn by v2); three vertically
aligned panels (a)(b)(c) on a shared hourly axis, hourly steps, zero lines, a light band marking period 21.
  A absolute   (a) ESS net power; (b) ADN 7 import, no storage / with the unit; (c) ADN 7 upward (+) and downward (-)
               flexibility, no storage / with the unit.
  B incremental (a) ESS net power; (b) d import = import(E23) - import(E14); (c) d up = up(E23) - up(E14), d down =
               down(E23) - down(E14) (negative = less activated); all three on one scale.
  C combined   A's three panels with a difference strip under (b) (d import) and under (c) (d up, d down).
Each PDF drawn twice (equal sha256 required), no clipped text, every plotted value inside its axis limits; a PNG preview
at the printed width (colour) and a grayscale PNG.

OUTPUT data/SRP1/Results/P515S56/ms_figures_v5/ (created here; REFUSES if it exists; every output opened 'x'):
ms_figures_v5_data.json, S9_adn7_interaction_2030_summer.csv (+ _README.md), attribution_budget_2030_summer.csv,
the three PDFs + previews, CAPTIONS.md (proposal), manifest_inputs_sha256.json (before anything is drawn),
manifest_sha256.json; --post-run writes manifest_post_run_sha256.json (outputs, both sibling logs, the script).
GUARDS: SolveProfileGuard(permitted=()) installed before any project import, verified at exactly 0 (and v2's);
pickle.load / loads / Unpickler and pyomo Model.__init__ blocked with 0 calls (v5's and v2's counters).
Command (repo root, canonical interpreter, attached, both streams captured):
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v5.py \\
        > data/SRP1/Results/P515S56/ms_figures_v5_stdout.log 2> data/SRP1/Results/P515S56/ms_figures_v5_stderr.log
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v5.py --post-run
Exit: 0 = every item written and every check holds (predictions P1-P4 are reported, never gating); 3 = a check failed
(figures not written); 1 = fault / refusal / guard.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import pickle
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 ms figures v5, ADN 7 / shared ESS summer 2030 (never solves)'
                          ).install()

PICKLE_COUNTS = {'load': 0, 'loads': 0, 'Unpickler': 0}


def _blocked(kind):
    def f(*_a, **_k):
        PICKLE_COUNTS[kind] += 1
        raise RuntimeError(f'v5: pickle.{kind} called -- no pickle loads are permitted')
    return f


pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')

from pyomo.core.base.PyomoModel import Model as _PyomoModel  # noqa: E402

BUILD_COUNTS = {'Model.__init__': 0}


def _blocked_model_init(*_a, **_k):
    BUILD_COUNTS['Model.__init__'] += 1
    raise RuntimeError('v5: pyomo Model.__init__ called -- no model builds are permitted')


_PyomoModel.__init__ = _blocked_model_init

import p515_s56_ms_figures_v2 as V2  # noqa: E402 -- installs its own (nested) guard and blockers; read-only reuse

pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')
_PyomoModel.__init__ = _blocked_model_init

import definitions as DEFS  # noqa: E402 -- constants only
import gate_result_io as GRIO  # noqa: E402

FSP = V2.FSP
plt = V2.plt
import openpyxl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

S56 = V2.S56
OUT_DEFAULT = os.path.join(S56, 'ms_figures_v5')
DIRS = {'x0': V2.X_DIR, 'plan': V2.P_DIR}
ARMS = ('x0', 'plan')
ROW = {'x0': 'E14', 'plan': 'E23'}
ARM_LABEL = {'x0': 'No storage', 'plan': 'With the selected unit'}
YEAR, DAY = '2030', 'Summer'
Y = int(YEAR)
T = 24
ADNS = ('5', '7', '9')
FOCUS = '7'
NODE_ESS = '5'
N_LOADS = 32
P21 = 20                                   # zero-based index of manuscript period 21
SUPP = os.path.join('manuscript_review', 'supplement_v8')
SUPP_INV = os.path.join(SUPP, 'SHA256_INVENTORY.txt')
SUPP_CSV = os.path.join(SUPP, 'parts', 'results', 'csv')
S7_CSV = os.path.join(SUPP_CSV, 'S7_evaluation_record.csv')
S9_UNIT = os.path.join(SUPP_CSV, 'S9_unit_operation.csv')
S9_DISP = os.path.join(SUPP_CSV, 'S9_displaced_flexibility_daily.csv')
S9_DN = os.path.join(SUPP_CSV, 'S9_dn_savings_by_network.csv')
V3_OUT = os.path.join(S56, 'ms_figures_v3')
V3_CSV = os.path.join(V3_OUT, 'fig_b2_per_adn_hourly.csv')
V3_MAN = os.path.join(V3_OUT, 'manifest_sha256.json')
V3_POST = os.path.join(V3_OUT, 'manifest_post_run_sha256.json')
INSTANCE = os.path.join(S56, 'instances_v1', 'SRP1__s56_srp1grid_3x3_ev.json')
NET_CASE = {'TSO': os.path.join('data', 'SRP1', 'case9', 'case9_2030.json'),
            '5': os.path.join('data', 'SRP1', 'case33_1', 'case33_1_2030.json'),
            '7': os.path.join('data', 'SRP1', 'case33_2', 'case33_2_2030.json'),
            '9': os.path.join('data', 'SRP1', 'case33_3', 'case33_3_2030.json')}
NET_NAME = {'5': 'case33_1', '7': 'case33_2', '9': 'case33_3'}
EXTRA_REC = ('response_terminal.json', 's56_pricing_terminal.json', 'interface_settlement_detail_s31c.json')
XLSX = os.path.join('results', 'SRP1_distributed_terminal.xlsx')
SHEETS = ('Interface PF', 'SharedESS', 'Consumption', 'Generation', 'Branch Losses', 'Branch Loading', 'Voltage',
          'Relaxation Slacks TSO, DSOs', 'Capacity Available', 'Run Metadata', 'MarketData')
EXPECT_S7 = {'x0': {'F': 812007610.45, 'plan': 'no storage'},
             'plan': {'F': 811825206.34, 'plan': '1 MVA/4 MWh at node 5 in 2030'}}
EXPECT_DFLEX = 845364.86
# tolerances (declared before the run)
XTOL = 1e-9            # same production value reached through two writers (v2 B1c convention)
CONS_GATE_MW = 0.0125  # S7 gate 'interface mismatch <= 12.5 kW' (applied here to the plotted day and ADNs)
FLEX_ABS_TOL_MWH = V2.FLEX_ABS_TOL_MWH     # 0.01 MWh per block-day (v2 B2b)
S9_TOL = 1e-9          # daily displaced energy against the supplement v8 CSV (same formula, same inputs)
EUR_TOL = 1e-6         # per-network split against S9_dn_savings_by_network.csv
V_BOUND_TOL = 1e-6     # p.u., a voltage is "at bound" within this distance of Vmin / Vmax
GEN_BOUND_TOL_MW = 1e-4  # MW, a conventional generator is "at bound" within this of (Pmin - eps) / (Pmax + eps) x base
LOADING_AT_LIMIT = 1.0 - 1e-4   # branch / interface / converter loading fraction regarded as at limit
SOC_CONTACT_TOL_MWH = V2.CONTACT_TOL_MWH   # 1e-4 MWh (v2 B1d)
# predictions recorded by the Planner before the run (TASKS.md, commit 63461484); reported, never gating
PRED = {'P2': {'ess_net_p21_mw': -0.999, 'adn7_import_p21_mw': {'x0': 13.089, 'plan': 14.096},
               'adn7_down_p21_mw': {'x0': 27.894, 'plan': 26.895}},
        'P3': {'up_eq_down_tol_mwh': 1e-4, 'daily_mwh': {'x0': 76.568, 'plan': 75.186}, 'diff_mwh_3dp': 1.382,
               's9_value_printed': 1.38211, 's9_tol': 1e-6},
        'P4': {'dn5_share_pct': 38.2, 'others_share_pct': 61.8}}
# Axis limits declared after a zero-draw exploration of the two records (scratchpad an.py / an3.py, 2026-12-13): ESS net
# power -0.999 .. +0.539 MW; ADN 7 import 13.089 .. 49.265 MW; ADN 7 up max 16.451, down max 27.894 MW; d import
# -0.272 .. +1.007 MW; d up -0.267 .. 0; d down -0.999 .. 0 MW. Check F1 verifies every plotted value lies inside.
LIM = {'ess': ((-1.2, 1.2), (-1.0, 0.0, 1.0), '.0f'),
       'imp': ((0.0, 60.0), (0, 20, 40, 60), '.0f'),
       'flex': ((-32.0, 20.0), (-30, -20, -10, 0, 10, 20), '.0f'),
       'dB': ((-1.2, 1.2), (-1.0, 0.0, 1.0), '.0f'),
       'dimp_strip': ((-0.6, 1.2), (0.0, 1.0), '.0f'),
       'dflex_strip': ((-1.2, 0.6), (-1.0, 0.0), '.0f')}
C_UNIT = V2.C_UNIT['2030']          # fig_b1 colour of the 2030 series (FSP.C_YEAR['2025'], blue)
C_X0 = V2.C_X0                      # v2/v3 grey of the no-storage series
C_DOWN = FSP.C_YEAR['2035']         # orange, second difference series
BAND = '#e6e6e6'
STY = {'x0': dict(color=C_X0, lw=1.5, ls=(0, (4, 2)), zorder=3),
       'plan': dict(color=C_UNIT, lw=0.9, ls='-', zorder=4),
       'ess': dict(color=C_UNIT, lw=1.0, ls='-', zorder=4),
       'd_imp': dict(color=C_UNIT, lw=1.0, ls='-', zorder=4),
       'd_up': dict(color=C_UNIT, lw=1.0, ls='-', zorder=4),
       # C's difference strips: near-black, so that they differ from the 'with unit' series in grayscale (trial 3)
       'd_strip': dict(color='#222222', lw=1.0, ls='-', zorder=4),
       'd_down': dict(color=C_DOWN, lw=1.0, ls=(0, (4, 1.5)), zorder=5)}
# geometry (pt): page width = the module's SoH page width (1.00 textwidth, as fig_b1); left margin widened for the
# two-line y labels; right margin as v2 (SW_RIGHT)
PAGE_W = FSP.SOH_PAGE_PT[0]
LEFT, RIGHT = 50.0, V2.SW_RIGHT
AXW = PAGE_W - LEFT - RIGHT
BOTTOM = V2.LOW_Y
# panel height 70 -> 88 pt after scratch trial 1 (adjacent y labels overlapped); C legend in two rows after trial 1
# (one row was clipped at the page edge)
PANEL_H, GAP, LEG_H, LEG_H_C = 88.0, 8.0, 18.0, 30.0
STRIP_H, STRIP_GAP = 34.0, 3.0
STEM = 'fig_b4_alt{}_storage_adn7_summer_2030'
MAIN_NAME = 'fig_b4_storage_adn7_summer_2030.pdf'
OUT_DATA = 'ms_figures_v5_data.json'
OUT_CSV = 'S9_adn7_interaction_2030_summer.csv'
OUT_README = 'S9_adn7_interaction_2030_summer_README.md'
OUT_ATTR = 'attribution_budget_2030_summer.csv'
OUT_CAPTIONS = 'CAPTIONS.md'
OUT_MAN_IN = 'manifest_inputs_sha256.json'
OUT_MAN = 'manifest_sha256.json'
OUT_POST = 'manifest_post_run_sha256.json'
PDF_META = {'Creator': 'p515_s56_ms_figures_v5.py (style: manuscript_review/fig_storage_profiles.py --us; '
                       'p515_s56_ms_figures_v2.py fig_b1)', 'CreationDate': None, 'ModDate': None}

_sha, _json, _tracked, _git, _log = V2._sha, V2._json, V2._tracked, V2._git, V2._log


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _logs_for(out_dir):
    o = out_dir.rstrip('/')
    return o + '_stdout.log', o + '_stderr.log'


def _maxabs(a, b):
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _sub(a, b):
    return [float(x) - float(y) for x, y in zip(a, b)]


# ------------------------------------------------------------------------------------------------------------- sources
def _inventory_entry(inv_rel, path):
    base = os.path.dirname(inv_rel)
    with open(os.path.join(REPO, inv_rel), encoding='utf-8') as h:
        for line in h:
            parts = line.rstrip('\n').split('  ', 1)
            if len(parts) == 2 and os.path.normpath(os.path.join(base, parts[1])) == os.path.normpath(path):
                return parts[0]
    return None


def _git_blob_equal(path):
    """A tracked input file: the working copy equals the HEAD blob (git hash-object vs rev-parse HEAD:path)."""
    try:
        head_blob = _git('rev-parse', f'HEAD:{path}')
    except Exception:  # noqa: BLE001 -- not in HEAD
        return None, None
    return head_blob, _git('hash-object', '--', path)


def source_plan():
    child = lambda d: os.path.join(d, 'child_manifest_sha256.json')  # noqa: E731
    plan = [(p, mans, 'manifest') for p, mans in V2.source_plan()]
    for arm, d in DIRS.items():
        top = V2.MAN_PHASE if arm == 'plan' else V2.MAN_PILOT
        for f in EXTRA_REC:
            plan.append((os.path.join(d, f), [child(d), top], 'manifest'))
    for p in (S7_CSV, S9_UNIT, S9_DISP, S9_DN):
        plan.append((p, [SUPP_INV], 'inventory'))
    plan.append((V3_CSV, [V3_MAN, V3_POST], 'v3'))
    for p in (INSTANCE,) + tuple(NET_CASE.values()):
        plan.append((p, [], 'git'))
    return plan


def verify_sources():
    rows, ok = [], True
    for path, mans, kind in source_plan():
        if not os.path.exists(os.path.join(REPO, path)):
            rows.append({'path': path, 'exists': False, 'ok': False})
            ok = False
            continue
        sha = _sha(path)
        listed = []
        if kind == 'git':
            hb, wb = _git_blob_equal(path)
            listed.append({'manifest': 'git HEAD blob', 'listed': hb is not None, 'expected': hb, 'working_blob': wb,
                           'equal': hb is not None and hb == wb})
        for man in mans:
            if kind == 'inventory':
                exp = _inventory_entry(man, path)
            elif kind == 'v3':
                exp = _json(man)['files'].get(os.path.basename(path))
            else:
                exp = V2._manifest_entry(man, path)
            listed.append({'manifest': man, 'manifest_sha256': _sha(man), 'manifest_tracked': _tracked(man),
                           'listed': exp is not None, 'expected': exp, 'equal': exp == sha})
        good = bool(listed) and all(x['listed'] and x['equal'] for x in listed)
        ok &= good
        rows.append({'path': path, 'kind': kind, 'exists': True, 'sha256': sha,
                     'bytes': os.path.getsize(os.path.join(REPO, path)), 'tracked_in_git': _tracked(path),
                     'manifests': listed, 'ok': good})
    return ok, rows


# ------------------------------------------------------------------------------------------------------------- loading
def _read_xlsx(rel):
    wb = openpyxl.load_workbook(os.path.join(REPO, rel), read_only=True, data_only=True)
    out = {}
    for name in SHEETS:
        rows = list(wb[name].iter_rows(values_only=True))
        hdr = rows[0]
        if 'Year' in hdr and 'Day' in hdr:
            yi, di = hdr.index('Year'), hdr.index('Day')
            rows = [hdr] + [r for r in rows[1:] if r[yi] == Y and r[di] == DAY]
        out[name] = rows
    wb.close()
    return out


def load_all():
    rec = {}
    for arm, d in DIRS.items():
        rec[arm] = {'er': _json(os.path.join(d, 'evaluation_record.json')),
                    'cb': _json(os.path.join(d, 's56_cost_breakdown.json')),
                    'ms': _json(os.path.join(d, 'multiscenario_terminal.json')),
                    'cl': _json(os.path.join(d, 'component_levels_terminal.json')),
                    'rt': _json(os.path.join(d, 'response_terminal.json')),
                    'pr': _json(os.path.join(d, 's56_pricing_terminal.json')),
                    'sd': _json(os.path.join(d, 'interface_settlement_detail_s31c.json')),
                    'xl': _read_xlsx(os.path.join(d, XLSX))}
    return rec


class Sheet:
    """Row selection on a loaded xlsx sheet; hour columns located by the header (values 0..23)."""

    def __init__(self, rows, name):
        self.name = name
        self.hdr = list(rows[0])
        self.rows = rows[1:]
        self.i0 = self.hdr.index(0)
        self.hours_ok = self.hdr[self.i0:self.i0 + T] == list(range(T))
        self.cols = f'{get_column_letter(self.i0 + 1)}..{get_column_letter(self.i0 + T)}'

    def sel(self, **cond):
        keys = {k.replace('__', ' '): v for k, v in cond.items()}
        out = []
        for r in self.rows:
            if all(r[self.hdr.index(k)] == v for k, v in keys.items()):
                out.append((dict(zip(self.hdr[:self.i0], r[:self.i0])), [float(v) for v in r[self.i0:self.i0 + T]]))
        return out

    def one(self, **cond):
        s = self.sel(**cond)
        if len(s) != 1:
            raise KeyError(f'{self.name}: {len(s)} rows for {cond}')
        return s[0][1]

    def key(self, **cond):
        c = ', '.join(f"{k.replace('__', ' ')} == {v!r}" for k, v in cond.items())
        return f"sheet '{self.name}': {c}, Year == {Y}, Day == '{DAY}'; columns {self.cols} = periods 0..23"


def sheets(rec, arm):
    return {n: Sheet(rec[arm]['xl'][n], n) for n in SHEETS if 0 in rec[arm]['xl'][n][0]}


# ------------------------------------------------------------------------------------------------------------- capture
def assert_capture_paths(rec, checks):
    """Every quantity the task requires has a capture path in both records -- asserted before any extraction."""
    req, miss = {}, []
    for arm in ARMS:
        sh = sheets(rec, arm)
        ms, rt, pr, sd, cl = (rec[arm][k] for k in ('ms', 'rt', 'pr', 'sd', 'cl'))
        tests = {
            'Q1 ESS pnet TSO copy': lambda: len(ms['blocks'][f'TSO|{YEAR}|{DAY}']['shared_ess_schedule'][NODE_ESS]
                                                ['pnet_mw']) == T,
            'Q1 ESS xlsx SharedESS TSO P': lambda: len(sh['SharedESS'].sel(Node__ID=int(NODE_ESS), Operator='TSO',
                                                                         Quantity='P, [MW]',
                                                                         Market__Scenario='Expected')) == 1,
            'Q2 interface P/Q both sides, 3 ADNs': lambda: all(
                len(sh['Interface PF'].sel(Node__ID=int(n), Operator=op, Quantity=q, Market__Scenario='Expected')) == 1
                for n in ADNS for op in ('TSO', 'DSO') for q in ('P, [MW]', 'Q, [MVAr]')),
            'Q2 s56_pricing interface p_tso/p_dso': lambda: all(
                any(e['node_id'] == int(n) and e['year'] == Y and e['day'] == DAY for e in pr['interface'])
                for n in ADNS),
            'Q2 settlement detail p_int per period': lambda: all(
                f'{YEAR}|{DAY}|{t}' in sd['interface_consensus_residual_per_dso'][n]['periods']
                for n in ADNS for t in range(T)),
            'Q3 Pc_flex/Qc_flex 32 loads per ADN': lambda: all(
                len(sh['Consumption'].sel(Operator='DSO', ADN__Node__ID=int(n), Quantity=q,
                                          Market__Scenario='Expected')) == N_LOADS
                for n in ADNS for q in ('Pc_flex, [MW]', 'Qc_flex, [MVAr]')),
            'Q3 response_terminal daily up/down': lambda: all(
                f'DSO|{n}|{YEAR}|{DAY}' in rt['flexibility_by_dso_block'] for n in ADNS),
            'Q5 TN generation per generator': lambda: len(sh['Generation'].sel(Operator='TSO', Quantity='Pg, [MW]',
                                                                              Market__Scenario='Expected')) > 0,
            'Q5 losses TN and ADN 7': lambda: len(sh['Branch Losses'].sel(Operator='TSO',
                                                                         Market__Scenario='Expected')) > 0
            and len(sh['Branch Losses'].sel(Operator='DSO', ADN__Node__ID=int(FOCUS), Market__Scenario='Expected')) > 0,
            'Q5 RES curtailment TN and ADN 7': lambda: len(sh['Generation'].sel(Quantity='Sg_curt, [MVA]',
                                                                               Market__Scenario='Expected')) > 0,
            'Q5 voltages, branch loading': lambda: len(sh['Voltage'].sel(Quantity='Vmag, [p.u.]',
                                                                        Market__Scenario='Expected')) > 0
            and len(sh['Branch Loading'].rows) > 0,
            'Q7 component levels DSO blocks': lambda: all(
                f'DSO|{n}|{y}|{d}' in cl['blocks'] for n in ADNS for y in V2.YEARS_ALL for d in V2.DAYS),
            'T time header 0..23 in every hourly sheet': lambda: all(s.hours_ok for s in sh.values()),
        }
        for name, fn in tests.items():
            try:
                good = bool(fn())
            except Exception as exc:  # noqa: BLE001 -- recorded and failed
                good = False
                req[f'{arm}|{name}|error'] = repr(exc)
            req[f'{arm}|{name}'] = good
            if not good:
                miss.append(f'{arm}|{name}')
    checks.add('cap', 'CAP every required quantity has a capture path in both records (asserted before extraction)',
               not miss, {'per_quantity': req, 'missing': miss})
    return not miss


# ------------------------------------------------------------------------------------------------------------- identity
def check_identity_v5(rec, checks):
    with open(os.path.join(REPO, S7_CSV), encoding='utf-8', newline='') as h:
        s7 = {r['row']: r for r in csv.DictReader(h)}
    det, ok = {}, True
    for arm in ARMS:
        r = s7[ROW[arm]]
        er, cb = rec[arm]['er'], rec[arm]['cb']
        F = cb['total_planning_cost_eur']
        rb = er['ess_ageing_readback_terminal']['expected']
        d = {'s7_row': ROW[arm], 's7': {k: r[k] for k in ('model', 'record_price_multiplier', 'price_level', 'aging',
                                                         'terminal_credit', 'plan', 'F_eur', 'cycles')},
             'record': {'eval_key': er['eval_key'], 'candidate_key': er['candidate_key'],
                        'flex_price_multiplier': er['flex_price_multiplier'], 'cycles_run': er['cycles_run'],
                        's56_terminal_value_in_objective': er['s56_terminal_value_in_objective'],
                        'model_variant': er.get('model_variant'), 'ageing_enabled': rb['ageing_enabled'],
                        'phi_cal_in_model': rb['phi_cal_in_model'], 'F_eur': F,
                        'active_cohorts': er['s56_investment']['active_cohorts']}}
        good = (r['model'] == 'Expected-profile' and float(r['record_price_multiplier']) == 2.0
                and r['price_level'] == '1x' and r['aging'] == 'Cycling and calendar aging'
                and r['terminal_credit'] == 'in objective' and int(r['cycles']) == 300
                and r['plan'] == EXPECT_S7[arm]['plan'] and round(float(r['F_eur']), 2) == EXPECT_S7[arm]['F']
                and round(F, 2) == EXPECT_S7[arm]['F'] and er['flex_price_multiplier'] == 2.0
                and er['cycles_run'] == 300 and er['s56_terminal_value_in_objective'] is True
                and er.get('model_variant') is None and rb['ageing_enabled'] is True
                and rb['phi_cal_in_model'] < 1.0
                and er['s56_investment']['active_cohorts'] == ([[5, 2030]] if arm == 'plan' else []))
        det[arm] = d
        ok &= good
    checks.add('id', 'I1 S7 rows E14 / E23 == the records: expected-profile, record price 2.0 = 1x, cycling + calendar '
                     'aging (ageing on, calendar retention < 1), terminal credit in the objective, 300 cycles, plan, F '
                     'to the cent (812,007,610.45 / 811,825,206.34); active cohorts [] / [[5, 2030]]', ok, det)
    ok2 = det['x0']['record']['candidate_key'] != det['plan']['record']['candidate_key']
    checks.add('id', 'I2 two distinct candidate keys (x0, plan)', ok2,
               {arm: det[arm]['record']['candidate_key'] for arm in ARMS})
    return ok and ok2, det


# ------------------------------------------------------------------------------------------------------------- extract
def extract(rec, sha, checks):
    S = {arm: sheets(rec, arm) for arm in ARMS}
    xsrc = {arm: os.path.join(DIRS[arm], XLSX) for arm in ARMS}
    src = lambda arm, f: {'path': os.path.join(DIRS[arm], f), 'sha256': sha[os.path.join(DIRS[arm], f)]}  # noqa: E731
    out = {'sources': {arm: {'xlsx': {'path': xsrc[arm], 'sha256': sha[xsrc[arm]]}} for arm in ARMS}}

    # ---- Q1 ESS net power (TSO copy), positive = charging
    ess, ess_chk = {}, {}
    for arm in ARMS:
        blk = rec[arm]['ms']['blocks'][f'TSO|{YEAR}|{DAY}']['shared_ess_schedule']
        x_p = S[arm]['SharedESS'].one(Node__ID=int(NODE_ESS), Operator='TSO', Quantity='P, [MW]',
                                       Market__Scenario='Expected')
        x_p0 = S[arm]['SharedESS'].one(Node__ID=int(NODE_ESS), Operator='TSO', Quantity='P, [MW]', Market__Scenario=0)
        if NODE_ESS in blk:
            p = [float(v) for v in blk[NODE_ESS]['pnet_mw']]
            dso = rec[arm]['ms']['blocks'][f'DSO|{NODE_ESS}|{YEAR}|{DAY}']['shared_ess_schedule']
            dk = list(dso.keys())
            dso_p = [float(v) for v in dso[dk[0]]['pnet_mw']] if dk else None
        else:
            p, dso_p = None, None
        ess_chk[arm] = {'ms_has_node5': p is not None, 'xlsx_tso_p': x_p,
                        'ms_minus_xlsx_mw': _maxabs(p, x_p) if p is not None else None,
                        'expected_minus_s0_mw': _maxabs(x_p, x_p0),
                        'dso_copy_minus_tso_copy_mw': _maxabs(dso_p, p) if (p and dso_p) else None}
        ess[arm] = p if p is not None else [0.0] * T
    with open(os.path.join(REPO, S9_UNIT), encoding='utf-8', newline='') as h:
        s9u = [r for r in csv.DictReader(h) if r['year'] == YEAR and r['season'] == DAY]
    s9p = {int(r['hour']): float(r['net_power_MW']) for r in s9u if r['initial_condition'] == 'no'}
    s9_vs = max(abs(s9p[t + 1] - ess['plan'][t]) for t in range(T)) if sorted(s9p) == list(range(1, T + 1)) else None
    ok1 = (ess_chk['plan']['ms_has_node5'] and ess_chk['plan']['ms_minus_xlsx_mw'] <= XTOL
           and max(abs(v) for v in ess_chk['x0']['xlsx_tso_p']) == 0.0
           and (not ess_chk['x0']['ms_has_node5'] or max(abs(v) for v in ess['x0']) == 0.0)
           and s9_vs is not None and s9_vs <= XTOL
           and all(v['expected_minus_s0_mw'] == 0.0 for v in ess_chk.values()))
    checks.add('x', 'X1 ESS net power (TSO copy) == xlsx SharedESS TSO P (1e-9 MW) == supplement v8 S9_unit_operation '
                    'net_power_MW 2030 Summer hour h = index h-1 (1e-9); E14: exactly 0; Expected == scenario 0', ok1,
               {'per_run': ess_chk, 's9_max_abs_diff_mw': s9_vs, 's9_rows': len(s9p)})
    out['Q1_ess_net_power'] = {
        'quantity': 'net active power of the shared ESS at node 5 (MW), positive = charging (pch - pdch)',
        'values_mw': ess,
        'source': {arm: {**src(arm, 'multiscenario_terminal.json'),
                         'key_path': f'/blocks/TSO|{YEAR}|{DAY}/shared_ess_schedule/{NODE_ESS}/pnet_mw'}
                   for arm in ('plan',)},
        'source_x0': {'value': 'zero (no unit)', 'check': {**out['sources']['x0']['xlsx'],
                                                          'key_path': S['x0']['SharedESS'].key(
                                                              Node__ID=5, Operator='TSO', Quantity='P, [MW]',
                                                              Market__Scenario='Expected')}},
        'cross_check': {'path': S9_UNIT, 'sha256': sha[S9_UNIT], 'key_path': 'year == 2030, season == Summer, hour '
                        '1..24 (hour 0 = initial condition), column net_power_MW', 'max_abs_diff_mw': s9_vs},
        'convention_code': 'model_construction_helpers.py sess_pnet_rule: shared_es_pnet == shared_es_pch - '
                           'shared_es_pdch; node balance Pd += shared_es_pnet (load convention)'}

    # ---- Q2 interface imports, all three ADNs, both sides
    imp, qex, x2 = {}, {}, {}
    for arm in ARMS:
        ip = S[arm]['Interface PF']
        pr = {e['node_id']: e for e in rec[arm]['pr']['interface'] if e['year'] == Y and e['day'] == DAY}
        sd = rec[arm]['sd']['interface_consensus_residual_per_dso']
        for n in ADNS:
            v = {}
            for op in ('TSO', 'DSO'):
                v[op] = ip.one(Node__ID=int(n), Operator=op, Quantity='P, [MW]', Market__Scenario='Expected')
                v[op + '_s0'] = ip.one(Node__ID=int(n), Operator=op, Quantity='P, [MW]', Market__Scenario=0)
                qex[(arm, n, op)] = ip.one(Node__ID=int(n), Operator=op, Quantity='Q, [MVAr]', Market__Scenario='Expected')
            ms_p = [float(x) for x in rec[arm]['ms']['blocks'][f'DSO|{n}|{YEAR}|{DAY}']['interface_profiles']
                    ['per_scenario']['0_0']['p']]
            sd_t = [sd[n]['periods'][f'{YEAR}|{DAY}|{t}']['p_int_tso_expected_mw'] for t in range(T)]
            sd_d = [sd[n]['periods'][f'{YEAR}|{DAY}|{t}']['p_int_dso_expected_mw'] for t in range(T)]
            imp[(arm, n, 'TSO')], imp[(arm, n, 'DSO')] = v['TSO'], v['DSO']
            res = _sub(v['TSO'], v['DSO'])
            x2[f'{arm}|{n}'] = {
                'expected_minus_s0_mw': max(_maxabs(v['TSO'], v['TSO_s0']), _maxabs(v['DSO'], v['DSO_s0'])),
                'dso_xlsx_minus_multiscenario_mw': _maxabs(v['DSO'], ms_p),
                'dso_xlsx_minus_pricing_p_dso_mw': _maxabs(v['DSO'], pr[int(n)]['p_dso']),
                'tso_xlsx_minus_pricing_p_tso_mw': _maxabs(v['TSO'], pr[int(n)]['p_tso']),
                'tso_xlsx_minus_settlement_detail_mw': _maxabs(v['TSO'], sd_t),
                'dso_xlsx_minus_settlement_detail_mw': _maxabs(v['DSO'], sd_d),
                'max_abs_residual_tso_minus_dso_mw': max(abs(r) for r in res),
                'rating_mva': pr[int(n)]['rating_mva']}
    ok2 = all(v['expected_minus_s0_mw'] == 0.0 and v['dso_xlsx_minus_multiscenario_mw'] <= XTOL
              and v['dso_xlsx_minus_pricing_p_dso_mw'] <= XTOL and v['tso_xlsx_minus_pricing_p_tso_mw'] <= XTOL
              and v['tso_xlsx_minus_settlement_detail_mw'] <= XTOL and v['dso_xlsx_minus_settlement_detail_mw'] <= XTOL
              for v in x2.values())
    checks.add('x', 'X2 interface P per ADN and run: xlsx Interface PF (Expected == scenario 0) == multiscenario '
                    'interface_profiles (DSO) == s56_pricing p_tso / p_dso == settlement-detail p_int_* (1e-9 MW)', ok2,
               x2)
    worst_res = max(v['max_abs_residual_tso_minus_dso_mw'] for v in x2.values())
    checks.add('x', f'X2b TSO-DSO interface residual on this day <= {CONS_GATE_MW * 1000:.1f} kW (the S7 interface gate '
                    f'threshold), every ADN and run: worst {worst_res * 1000:.4f} kW', worst_res <= CONS_GATE_MW,
               {k: v['max_abs_residual_tso_minus_dso_mw'] for k, v in x2.items()})
    out['Q2_interface_imports'] = {
        'quantity': 'active power at the TN-DN interface of each ADN (MW), positive = from the TN into the ADN',
        'plotted_side': 'DSO (pg_adn, ADN 7); the TSO side (pc_adn) and the residual TSO - DSO are reported per hour',
        'values_mw': {f'{arm}|{n}|{op}': imp[(arm, n, op)] for arm in ARMS for n in ADNS for op in ('TSO', 'DSO')},
        'residual_tso_minus_dso_mw': {f'{arm}|{n}': _sub(imp[(arm, n, 'TSO')], imp[(arm, n, 'DSO')])
                                      for arm in ARMS for n in ADNS},
        'source': {arm: {**out['sources'][arm]['xlsx'],
                         'key_path': S[arm]['Interface PF'].key(Node__ID='<n>', Operator='<TSO|DSO>',
                                                                Quantity='P, [MW]', Market__Scenario='Expected')}
                   for arm in ARMS},
        'cross_checks': {arm: [{**src(arm, 'multiscenario_terminal.json'),
                                'key_path': f'/blocks/DSO|<n>|{YEAR}|{DAY}/interface_profiles/per_scenario/0_0/p'},
                               {**src(arm, 's56_pricing_terminal.json'),
                                'key_path': f'/interface[node_id=<n>, year={Y}, day={DAY}]/p_tso | p_dso'},
                               {**src(arm, 'interface_settlement_detail_s31c.json'),
                                'key_path': f'/interface_consensus_residual_per_dso/<n>/periods/{YEAR}|{DAY}|<t>/'
                                            'p_int_tso_expected_mw | p_int_dso_expected_mw'}] for arm in ARMS},
        'checks': x2,
        'convention_code': 'TSO: network.py _process_results_interface pf_p = pc_adn x baseMVA, pc_adn = '
                           'model_construction_helpers.interface_pf_p_transmission_def (a load at the TN node: + = TN '
                           'delivers to the ADN); DSO: pf_p = pg_adn x baseMVA, pg_adn = interface_pf_p_distribution_def '
                           '= pg[reference generator] - shared ESS pnet at the reference bus (+ = the ADN takes from '
                           'the TN)'}

    # ---- Q3 flexibility, per ADN, Expected rows, 32 loads
    flex, x3 = {}, {}
    for arm in ARMS:
        cons = S[arm]['Consumption']
        for n in ADNS:
            pf = cons.sel(Operator='DSO', ADN__Node__ID=int(n), Quantity='Pc_flex, [MW]', Market__Scenario='Expected')
            pf0 = cons.sel(Operator='DSO', ADN__Node__ID=int(n), Quantity='Pc_flex, [MW]', Market__Scenario=0)
            qf = cons.sel(Operator='DSO', ADN__Node__ID=int(n), Quantity='Qc_flex, [MVAr]', Market__Scenario='Expected')
            up = [sum(max(v[t], 0.0) for _m, v in pf) for t in range(T)]
            dn = [sum(max(-v[t], 0.0) for _m, v in pf) for t in range(T)]
            qup = [sum(max(v[t], 0.0) for _m, v in qf) for t in range(T)]
            qdn = [sum(max(-v[t], 0.0) for _m, v in qf) for t in range(T)]
            flex[(arm, n)] = {'up': up, 'down': dn, 'q_up': qup, 'q_down': qdn,
                              'net': [sum(v[t] for _m, v in pf) for t in range(T)],
                              'load_ids': [m['Load ID'] for m, _v in pf]}
            blk = rec[arm]['ms']['blocks'][f'DSO|{n}|{YEAR}|{DAY}']['per_scenario_costs']['0_0']
            rt = rec[arm]['rt']['flexibility_by_dso_block'][f'DSO|{n}|{YEAR}|{DAY}']
            x3[f'{arm}|{n}'] = {
                'n_loads': len(pf), 'n_loads_q': len(qf),
                'expected_equals_s0': [m['Load ID'] for m, _v in pf] == [m['Load ID'] for m, _v in pf0]
                and all(a == b for (_m, a), (_n, b) in zip(pf, pf0)),
                'sum_abs_pc_flex_mwh': sum(up) + sum(dn), 'multiscenario_flexibility_p_mwh': blk['flexibility']['p'],
                'abs_diff_sum_abs_vs_flexibility_p_mwh': abs(sum(up) + sum(dn) - blk['flexibility']['p']),
                'xlsx_daily_up_mwh': sum(up), 'xlsx_daily_down_mwh': sum(dn),
                'response_terminal_p_up_mwh': rt['p_up_mwh'], 'response_terminal_p_down_mwh': rt['p_down_mwh'],
                'abs_diff_up_vs_response_mwh': abs(sum(up) - rt['p_up_mwh']),
                'abs_diff_down_vs_response_mwh': abs(sum(dn) - rt['p_down_mwh']),
                'hours_with_both_aggregate_up_and_down_gt_1e-6': [t for t in range(T) if up[t] > 1e-6 and dn[t] > 1e-6]}
    ids_eq = all(flex[('x0', n)]['load_ids'] == flex[('plan', n)]['load_ids'] for n in ADNS)
    ok3 = ids_eq and all(v['n_loads'] == N_LOADS and v['n_loads_q'] == N_LOADS and v['expected_equals_s0']
                         and v['abs_diff_sum_abs_vs_flexibility_p_mwh'] <= FLEX_ABS_TOL_MWH
                         and v['abs_diff_up_vs_response_mwh'] <= FLEX_ABS_TOL_MWH
                         and v['abs_diff_down_vs_response_mwh'] <= FLEX_ABS_TOL_MWH for v in x3.values())
    checks.add('x', f'X3 flexibility per ADN and run: {N_LOADS} loads (P and Q), Expected == scenario 0 (exact), same '
                    f'load ids in both runs; daily sum |Pc_flex| == multiscenario flexibility.p and daily up / down == '
                    f'response_terminal p_up_mwh / p_down_mwh (model variables) within {FLEX_ABS_TOL_MWH} MWh (v2 B2b)',
               ok3, x3)
    with open(os.path.join(REPO, V3_CSV), encoding='utf-8', newline='') as h:
        v3r = [r for r in csv.DictReader(h) if r['year'] == YEAR and r['day'] == DAY]
    mism = []
    for r in v3r:
        t = int(r['hour_period']) - 1
        f = flex[(r['run'], r['adn_node'])]
        for col, key in (('p_down_mw', 'down'), ('p_up_mw', 'up'), ('q_down_mvar', 'q_down'), ('q_up_mvar', 'q_up')):
            if float(r[col]) != f[key][t]:
                mism.append((r['run'], r['adn_node'], t + 1, col))
    ok3b = len(v3r) == 2 * len(ADNS) * T and not mism
    checks.add('x', 'X3b hourly up / down (P and Q) per ADN and run == ms_figures_v3 fig_b2_per_adn_hourly.csv 2030 '
                    'Summer (exact; 144 rows)', ok3b, {'n_rows': len(v3r), 'mismatches': mism})
    out['Q3_flexibility'] = {
        'quantity': 'hourly active (and reactive) flexibility per ADN, summed over its 32 flexible loads, scenario '
                    "'Expected'; up = sum_l max(Pc_flex, 0) (consumption increase), down = sum_l max(-Pc_flex, 0) "
                    '(consumption decrease); MW per period (= MWh in that hour)',
        'values_mw': {f'{arm}|{n}|{k}': flex[(arm, n)][k] for arm in ARMS for n in ADNS
                      for k in ('up', 'down', 'q_up', 'q_down')},
        'source': {arm: {**out['sources'][arm]['xlsx'],
                         'key_path': S[arm]['Consumption'].key(Operator='DSO', ADN__Node__ID='<n>',
                                                               Quantity='Pc_flex, [MW] (Qc_flex, [MVAr])',
                                                               Market__Scenario='Expected')} for arm in ARMS},
        'cross_checks': {arm: [{**src(arm, 'response_terminal.json'),
                                'key_path': f'/flexibility_by_dso_block/DSO|<n>|{YEAR}|{DAY}/p_up_mwh | p_down_mwh'},
                               {**src(arm, 'multiscenario_terminal.json'),
                                'key_path': f'/blocks/DSO|<n>|{YEAR}|{DAY}/per_scenario_costs/0_0/flexibility/p'},
                               {'path': V3_CSV, 'sha256': sha[V3_CSV],
                                'key_path': 'run, adn_node, year == 2030, day == Summer, hour_period 1..24'}]
                         for arm in ARMS},
        'checks': x3}

    # ---- Q4 time index
    x4 = {'xlsx_hour_headers_0_23': {arm: {n: s.hours_ok for n, s in S[arm].items()} for arm in ARMS},
          'multiscenario_lists_len_24': all(len(rec[arm]['ms']['blocks'][f'DSO|{n}|{YEAR}|{DAY}']['interface_profiles']
                                                ['per_scenario']['0_0']['p']) == T for arm in ARMS for n in ADNS),
          's9_hour_h_equals_index_h_minus_1': s9_vs is not None and s9_vs <= XTOL}
    ok4 = all(all(v.values()) for v in x4['xlsx_hour_headers_0_23'].values()) and x4['multiscenario_lists_len_24'] \
        and x4['s9_hour_h_equals_index_h_minus_1']
    checks.add('x', 'X4 time index: every hourly xlsx sheet has columns 0..23, record lists have 24 entries, S9 hour h '
                    '(1..24) == zero-based index h-1', ok4, x4)
    out['Q4_time_index'] = {
        'mapping': 'zero-based model index p = 0..23 <-> manuscript operating period t = p + 1 (1..24) <-> plotted '
                   'interval [p, p + 1] h, i.e. the hour ending at (p + 1):00; period 21 = index 20 = 20:00-21:00',
        'code_evidence': ['network.py: model.periods = range(network.num_instants) (24)',
                          'model_construction_helpers.py sess_soc_rule: p == 0 uses the initial SoC, so the SoC at p is '
                          'the end of interval p (manuscript eq. soc_recursion with t - 1 -> t)',
                          'shared_resources_planning.py _write_interface_results_to_excel: column p + 8 headed p (0..23)',
                          'p515_s56_ms_figures_v2.py _steps: ax.step(range(25), v + [v[-1]], where="post") draws index '
                          'p over [p, p + 1] (fig_b1)',
                          'supplement v8 S9_unit_operation.csv: hour 0 = initial condition, hour h = index h - 1 '
                          '(check X4)'],
        'checks': x4}

    # ---- Q5 attribution budget and limits
    budget = attribution(rec, S, ess, imp, qex, flex, sha, checks)
    out['Q5_attribution'] = budget['data']

    # ---- Q6 daily
    daily = {}
    for n in ADNS:
        d = {arm: {'up_mwh': sum(flex[(arm, n)]['up']), 'down_mwh': sum(flex[(arm, n)]['down'])} for arm in ARMS}
        for arm in ARMS:
            d[arm]['abs_up_minus_down_mwh'] = abs(d[arm]['up_mwh'] - d[arm]['down_mwh'])
        d['d_up_mwh'] = d['plan']['up_mwh'] - d['x0']['up_mwh']
        d['d_down_mwh'] = d['plan']['down_mwh'] - d['x0']['down_mwh']
        d['displaced_down_x0_minus_plan_mwh'] = d['x0']['down_mwh'] - d['plan']['down_mwh']
        daily[n] = d
    with open(os.path.join(REPO, S9_DISP), encoding='utf-8', newline='') as h:
        s9d = [r for r in csv.DictReader(h) if r['year'] == YEAR and r['season'] == DAY]
    s9d_cmp = {n: {'s9': float(s9d[0][f'displaced_adn{n}_MWh']), 'here': daily[n]['displaced_down_x0_minus_plan_mwh'],
                   'abs_diff': abs(float(s9d[0][f'displaced_adn{n}_MWh'])
                                   - daily[n]['displaced_down_x0_minus_plan_mwh'])} for n in ADNS} if len(s9d) == 1 \
        else None
    ok6 = s9d_cmp is not None and all(v['abs_diff'] <= S9_TOL for v in s9d_cmp.values())
    checks.add('x', f'X6 daily displaced downward energy (no storage - with unit) per ADN == supplement v8 '
                    f'S9_displaced_flexibility_daily.csv 2030 Summer ({S9_TOL})', ok6, s9d_cmp)
    out['Q6_daily'] = {'per_adn': daily, 's9_cross_check': {'path': S9_DISP, 'sha256': sha[S9_DISP],
                                                            'key_path': 'year == 2030, season == Summer, '
                                                                        'displaced_adn<n>_MWh', 'values': s9d_cmp},
                       'definition': 'daily energy = sum over the 24 periods of the hourly MW (1 h periods); d = E23 - '
                                     'E14; S9 displaced = E14 - E23 (= -d_down)'}

    # ---- Q7 per-network horizon split
    cl = {arm: rec[arm]['cl'] for arm in ARMS}
    split, per_period = {}, {}
    for n in ADNS:
        split[n] = sum(cl['x0']['blocks'][f'DSO|{n}|{y}|{d}']['weighted']['flexibility_cost_internal']
                       - cl['plan']['blocks'][f'DSO|{n}|{y}|{d}']['weighted']['flexibility_cost_internal']
                       for y in V2.YEARS_ALL for d in V2.DAYS)
        for y in V2.YEARS_ALL:
            per_period[f'{n}|{y}'] = sum(cl['x0']['blocks'][f'DSO|{n}|{y}|{d}']['weighted']['flexibility_cost_internal']
                                         - cl['plan']['blocks'][f'DSO|{n}|{y}|{d}']['weighted'][
                                             'flexibility_cost_internal'] for d in V2.DAYS)
    tot = sum(split.values())
    with open(os.path.join(REPO, S9_DN), encoding='utf-8', newline='') as h:
        s9n = {r['planning_period']: r for r in csv.DictReader(h)}
    cmp7 = {}
    for n in ADNS:
        cmp7[f'total|{n}'] = abs(float(s9n['total'][f'DN{n}_eur']) - split[n])
        for y in V2.YEARS_ALL:
            cmp7[f'{V2.PERIOD[y]}|{n}'] = abs(float(s9n[V2.PERIOD[y]][f'DN{n}_eur']) - per_period[f'{n}|{y}'])
    shares = {n: split[n] / tot for n in ADNS}
    ok7 = round(tot, 2) == EXPECT_DFLEX and all(v <= EUR_TOL for v in cmp7.values())
    checks.add('x', f'X7 per-network split of the avoided DN flexibility cost (component_levels weighted '
                    f'flexibility_cost_internal, E14 - E23, all periods and seasons) sums to {EXPECT_DFLEX:,.2f} EUR to '
                    f'the cent and equals supplement v8 S9_dn_savings_by_network.csv per network and period '
                    f'({EUR_TOL} EUR)', ok7, {'split_eur': split, 'total_eur': tot, 'abs_diffs_vs_s9_eur': cmp7})
    out['Q7_network_split'] = {
        'split_eur': split, 'per_period_eur': per_period, 'total_eur': tot,
        'shares': shares, 'share_dn5': shares['5'], 'share_dn7_plus_dn9': shares['7'] + shares['9'],
        'objective_convention': 'EUR of total discounted planning cost (2 %), weighted = unweighted x admm_block_weight;'
                                ' avoided = E14 - E23 (positive = saving); DN flexibility cost component only',
        'source': {arm: {**src(arm, 'component_levels_terminal.json'),
                         'key_path': '/blocks/DSO|<n>|<y>|<day>/weighted/flexibility_cost_internal'} for arm in ARMS},
        'cross_check': {'path': S9_DN, 'sha256': sha[S9_DN], 'abs_diffs_eur': cmp7}}
    return {'ess': ess, 'imp': imp, 'flex': flex, 'daily': daily, 'split': split, 'shares': shares, 'tot': tot,
            'budget': budget, 's9d': s9d_cmp}, out


def attribution(rec, S, ess, imp, qex, flex, sha, checks):
    """Hour-by-hour budget (d = E23 - E14) and the limits at bound on the plotted day (reported)."""
    case = {k: _json(p) for k, p in NET_CASE.items()}
    inst = _json(INSTANCE)
    mapping = {str(dn['connection_node_id']): dn['name'] for dn in inst['DistributionNetworks']}
    ok_map = mapping == NET_NAME and inst['TransmissionNetwork']['name'] == 'case9' \
        and _sha(INSTANCE) == rec['plan']['er']['configuration']['derived_instance']['case_sha256']
    checks.add('x', 'X5a network files: instance connection_node_id -> case33_1/2/3 at nodes 5/7/9, TN case9; instance '
                    'sha == the record\'s derived_instance case_sha256; year files <name>_2030.json (network.py: '
                    '{name}_{year}.json)', ok_map, {'mapping': mapping, 'instance_sha256': _sha(INSTANCE)})
    base = {k: float(c['baseMVA']) for k, c in case.items()}
    eps = DEFS.EQUALITY_TOLERANCE
    per = {}
    for arm in ARMS:
        sh = S[arm]
        g = {}
        for m, v in sh['Generation'].sel(Operator='TSO', Quantity='Pg, [MW]', Market__Scenario='Expected'):
            g[(int(m['Generator ID']), int(m['Node ID']), m['Type'])] = v
        curt_tn = [sum(v[t] for _m, v in sh['Generation'].sel(Operator='TSO', Quantity='Sg_curt, [MVA]',
                                                              Market__Scenario='Expected')) for t in range(T)]
        curt7 = [sum(v[t] for _m, v in sh['Generation'].sel(Operator='DSO', ADN__Node__ID=int(FOCUS),
                                                            Quantity='Sg_curt, [MVA]', Market__Scenario='Expected'))
                 for t in range(T)]
        res7 = [sum(v[t] for m, v in sh['Generation'].sel(Operator='DSO', ADN__Node__ID=int(FOCUS), Quantity='Pg, [MW]',
                                                         Market__Scenario='Expected') if m['Type'] != 'Reference (TN)')
                for t in range(T)]
        ref7 = [sum(v[t] for m, v in sh['Generation'].sel(Operator='DSO', ADN__Node__ID=int(FOCUS), Quantity='Pg, [MW]',
                                                         Market__Scenario='Expected') if m['Type'] == 'Reference (TN)')
                for t in range(T)]
        loss_tn = [sum(v[t] for _m, v in sh['Branch Losses'].sel(Operator='TSO', Market__Scenario='Expected'))
                   for t in range(T)]
        loss7 = [sum(v[t] for _m, v in sh['Branch Losses'].sel(Operator='DSO', ADN__Node__ID=int(FOCUS),
                                                              Market__Scenario='Expected')) for t in range(T)]
        pcnet7 = [sum(v[t] for _m, v in sh['Consumption'].sel(Operator='DSO', ADN__Node__ID=int(FOCUS),
                                                             Quantity='Pc_net, [MW]', Market__Scenario='Expected'))
                  for t in range(T)]
        pc7 = [sum(v[t] for _m, v in sh['Consumption'].sel(Operator='DSO', ADN__Node__ID=int(FOCUS),
                                                          Quantity='Pc, [MW]', Market__Scenario='Expected'))
               for t in range(T)]
        tso_loads = {m['Load ID']: v for m, v in sh['Consumption'].sel(Operator='TSO', Quantity='Pc_net, [MW]',
                                                                       Market__Scenario='Expected')}
        ess_q = sh['SharedESS'].one(Node__ID=int(NODE_ESS), Operator='TSO', Quantity='Q, [MVAr]',
                                    Market__Scenario='Expected')
        ess_s = sh['SharedESS'].one(Node__ID=int(NODE_ESS), Operator='TSO', Quantity='S, [MVA]',
                                    Market__Scenario='Expected')
        gsum = [sum(v[t] for v in g.values()) for t in range(T)]
        imp_tso = [sum(imp[(arm, n, 'TSO')][t] for n in ADNS) for t in range(T)]
        tn_bal = [gsum[t] - imp_tso[t] - ess[arm][t] - loss_tn[t] for t in range(T)]
        adn7_bal = [imp[(arm, FOCUS, 'DSO')][t] + res7[t] - pcnet7[t] - loss7[t] for t in range(T)]
        per[arm] = {'gen': g, 'gsum': gsum, 'curt_tn': curt_tn, 'curt7': curt7, 'res7': res7, 'ref7': ref7,
                    'loss_tn': loss_tn, 'loss7': loss7, 'pcnet7': pcnet7, 'pc7': pc7, 'tso_loads': tso_loads,
                    'ess_q': ess_q, 'ess_s': ess_s, 'tn_bal': tn_bal, 'adn7_bal': adn7_bal,
                    'ref7_minus_import_dso_mw': _maxabs(ref7, imp[(arm, FOCUS, 'DSO')]),
                    'pcnet7_minus_pc_minus_flexnet_mw': _maxabs(pcnet7, [pc7[t] + flex[(arm, FOCUS)]['net'][t]
                                                                         for t in range(T)]),
                    'tso_adn_load_pcnet_minus_interface_tso_mw': {
                        n: _maxabs(tso_loads[f'ADN_{n}'], imp[(arm, n, 'TSO')]) for n in ADNS
                        if f'ADN_{n}' in tso_loads}}
    rep = {arm: {'tn_balance_max_abs_mw': max(abs(x) for x in per[arm]['tn_bal']),
                 'adn7_balance_max_abs_mw': max(abs(x) for x in per[arm]['adn7_bal']),
                 'tso_loads': sorted(per[arm]['tso_loads']),
                 'ref7_minus_import_dso_mw': per[arm]['ref7_minus_import_dso_mw'],
                 'pcnet7_minus_pc_minus_flexnet_mw': per[arm]['pcnet7_minus_pc_minus_flexnet_mw'],
                 'tso_adn_load_pcnet_minus_interface_tso_mw': per[arm]['tso_adn_load_pcnet_minus_interface_tso_mw']}
           for arm in ARMS}
    pc_same = _maxabs(per['x0']['pc7'], per['plan']['pc7'])
    rep['pc7_max_abs_diff_across_runs_mw'] = pc_same
    checks.add('x', 'X5b (reported) power balances on the day: TN sum Pg = sum_n import_TSO(n) + P_ESS + TN losses; '
                    'ADN 7 import_DSO + RES = sum Pc_net + losses; ADN-7 reference generator == DSO import; Pc_net = Pc + '
                    'Pc_flex; ADN 7 Pc equal in both runs. Also reported, not asserted: max |TSO Consumption-sheet '
                    'ADN_n Pc_net - interface P (TSO side)| -- the sheet row carries the load pc only, without the '
                    'ADMM-path interface_delta_p that the TN node balance adds (model_construction_helpers.py, '
                    'node balance, load_is_tso_adn_interface); the TN balance above uses the interface P',
                    True, rep)
    # limits
    lim = {}
    for arm in ARMS:
        sh = S[arm]
        vb = []
        for m, v in sh['Voltage'].sel(Quantity='Vmag, [p.u.]', Market__Scenario='Expected'):
            net = 'TSO' if m['Operator'] == 'TSO' else str(m['ADN Node ID'])
            nodes = {int(x['bus_i']): x for x in case[net]['nodes']}
            nd = nodes[int(m['Network Node ID'])]
            for t in range(T):
                if v[t] >= nd['Vmax'] - V_BOUND_TOL:
                    vb.append((net, int(m['Network Node ID']), t, 'upper', v[t]))
                elif v[t] <= nd['Vmin'] + V_BOUND_TOL:
                    vb.append((net, int(m['Network Node ID']), t, 'lower', v[t]))
        load = sh['Branch Loading'].sel(Market__Scenario='Expected')
        lmax = max((max(v), m['Operator'], m['ADN Node ID'], m['Branch ID'], m['Quantity']) for m, v in load)
        lhit = [(m['Operator'], m['ADN Node ID'], m['Branch ID'], t) for m, v in load for t in range(T)
                if v[t] >= LOADING_AT_LIMIT]
        iface = {}
        for n in ADNS:
            rating = [e['rating_mva'] for e in rec[arm]['pr']['interface'] if e['node_id'] == int(n)][0]
            s = [math.hypot(imp[(arm, n, 'TSO')][t], qex[(arm, n, 'TSO')][t]) / rating for t in range(T)]
            iface[n] = {'rating_mva': rating, 'max_loading_fraction': max(s),
                        'hours_at_limit': [t for t in range(T) if s[t] >= LOADING_AT_LIMIT]}
        genb = {}
        gens = {int(x['gen_id']): x for x in case['TSO']['generators']}
        for (gid, bus, typ), v in per[arm]['gen'].items():
            gc = gens[gid]
            if typ != 'Conventional':
                continue
            lo = (gc['Pmin'] / base['TSO'] - eps) * base['TSO']
            hi = (gc['Pmax'] / base['TSO'] + eps) * base['TSO']
            genb[str(gid)] = {'bus': bus, 'bus_case': gc['bus'], 'pmin_mw': gc['Pmin'], 'pmax_mw': gc['Pmax'],
                              'hours_at_lower': [t for t in range(T) if abs(v[t] - lo) <= GEN_BOUND_TOL_MW
                                                 or v[t] < lo],
                              'hours_at_upper': [t for t in range(T) if abs(v[t] - hi) <= GEN_BOUND_TOL_MW
                                                 or v[t] > hi]}
        cap_rows = rec[arm]['xl']['Capacity Available']
        srated = [r for r in cap_rows[1:] if r[0] == int(NODE_ESS) and r[1] == 'Srated, [MVA]']
        srated_v = float(dict(zip(cap_rows[0], srated[0]))[Y]) if srated else 0.0
        conv = {'s_rated_mva': srated_v,
                'hours_at_rating': [t for t in range(T) if srated_v > 0 and per[arm]['ess_s'][t] / srated_v
                                    >= LOADING_AT_LIMIT],
                'max_s_over_rated': max(per[arm]['ess_s']) / srated_v if srated_v > 0 else None}
        soc = None
        if arm == 'plan':
            e_av = rec[arm]['er']['storage_per_node'][NODE_ESS]['published_available_capacity_terminal'][YEAR][
                'e_available']
            sv = [float(x) for x in rec[arm]['ms']['blocks'][f'TSO|{YEAR}|{DAY}']['shared_ess_schedule'][NODE_ESS][
                'soc_mwh']]
            lo_e = DEFS.ENERGY_STORAGE_MIN_ENERGY_STORED * e_av
            hi_e = DEFS.ENERGY_STORAGE_MAX_ENERGY_STORED * e_av
            soc = {'e_available_mwh': e_av, 'soc_end_of_period_mwh': sv,
                   'periods_ending_at_lower': [t for t in range(T) if abs(sv[t] - lo_e) <= SOC_CONTACT_TOL_MWH],
                   'periods_ending_at_upper': [t for t in range(T) if abs(sv[t] - hi_e) <= SOC_CONTACT_TOL_MWH]}
        slk = {}
        for m, v in sh['Relaxation Slacks TSO, DSOs'].sel(Market__Scenario=0):
            k = f"{m['Operator']}|{m['ADN Node ID']}|{m['Quantity']}"
            slk[k] = max(slk.get(k, 0.0), max(abs(x) for x in v))
        nhr = {k: v for k, v in rec[arm]['rt']['network_hour_rows'].items() if f'|{YEAR}|{DAY}|' in k}
        lim[arm] = {'voltage_at_bound': vb, 'n_voltage_at_bound': len(vb),
                    'voltage_at_bound_by_network': {net: sum(1 for x in vb if x[0] == net)
                                                    for net in ('TSO',) + ADNS},
                    'voltage_at_bound_adn7_hours': sorted({x[2] for x in vb if x[0] == FOCUS}),
                    'branch_max_loading': lmax, 'branch_at_limit': lhit, 'interface': iface,
                    'tn_conventional_generation': genb, 'ess_converter': conv, 'ess_soc': soc,
                    'relaxation_slacks_max_abs': slk,
                    'response_terminal_network_hour_rows': {
                        'scope': 'captured by the campaign harness only for network-hours that carry a curtailment '
                                 'entry (p515_s44_campaign_harness.py ~7244); absence is not evidence of no binding row',
                        'rows': nhr}}
    vset = {arm: {(x[0], x[1], x[2], x[3]) for x in lim[arm]['voltage_at_bound']} for arm in ARMS}
    lim['voltage_bound_set_equal_across_runs'] = vset['x0'] == vset['plan']
    lim['voltage_bound_only_in'] = {'x0': sorted(vset['x0'] - vset['plan']), 'plan': sorted(vset['plan'] - vset['x0'])}
    checks.add('x', 'X5c (reported) limits at bound on the day, both runs: voltages (case Vmin/Vmax, 1e-6 p.u.), branch '
                    'loading (>= 1 - 1e-4 of rating), interface |S| / rating, TN conventional generators at (Pmin - eps) '
                    '/ (Pmax + eps), ESS converter |S| / S_rated, ESS SoC contacts (1e-4 MWh), relaxation slacks',
               True, {arm: {k: v for k, v in lim[arm].items() if k not in ('voltage_at_bound',
                                                                          'response_terminal_network_hour_rows')}
                      for arm in ARMS})
    # hour-by-hour budget, d = E23 - E14
    d = lambda a, b: _sub(b, a)  # noqa: E731 -- d(x0 series, plan series)
    rows = []
    for t in range(T):
        r = {'period': t + 1, 'index': t, 'd_p_ess_mw': ess['plan'][t] - ess['x0'][t]}
        for n in ADNS:
            r[f'd_import_adn{n}_tso_mw'] = imp[('plan', n, 'TSO')][t] - imp[('x0', n, 'TSO')][t]
            r[f'd_import_adn{n}_dso_mw'] = imp[('plan', n, 'DSO')][t] - imp[('x0', n, 'DSO')][t]
        for key in sorted(per['x0']['gen']):
            r[f'd_tn_gen_{key[0]}_bus{key[1]}_{key[2].split(" ")[0].lower()}_mw'] = (per['plan']['gen'][key][t]
                                                                                    - per['x0']['gen'][key][t])
        r['d_tn_gen_total_mw'] = per['plan']['gsum'][t] - per['x0']['gsum'][t]
        r['d_tn_losses_mw'] = per['plan']['loss_tn'][t] - per['x0']['loss_tn'][t]
        r['d_adn7_losses_mw'] = per['plan']['loss7'][t] - per['x0']['loss7'][t]
        r['d_tn_res_curtailment_mva'] = per['plan']['curt_tn'][t] - per['x0']['curt_tn'][t]
        r['d_adn7_res_curtailment_mva'] = per['plan']['curt7'][t] - per['x0']['curt7'][t]
        r['d_adn7_up_mw'] = flex[('plan', FOCUS)]['up'][t] - flex[('x0', FOCUS)]['up'][t]
        r['d_adn7_down_mw'] = flex[('plan', FOCUS)]['down'][t] - flex[('x0', FOCUS)]['down'][t]
        r['d_adn7_q_exchange_dso_mvar'] = qex[('plan', FOCUS, 'DSO')][t] - qex[('x0', FOCUS, 'DSO')][t]
        r['d_adn7_q_down_flex_mvar'] = flex[('plan', FOCUS)]['q_down'][t] - flex[('x0', FOCUS)]['q_down'][t]
        r['ess_q_mvar_with_unit'] = per['plan']['ess_q'][t]
        r['tn_balance_residual_d_mw'] = r['d_tn_gen_total_mw'] - (sum(r[f'd_import_adn{n}_tso_mw'] for n in ADNS)
                                                                   + r['d_p_ess_mw'] + r['d_tn_losses_mw'])
        r['adn7_budget_residual_d_mw'] = r['d_import_adn7_dso_mw'] - (r['d_adn7_up_mw'] - r['d_adn7_down_mw']
                                                                       + r['d_adn7_losses_mw']
                                                                       - (per['plan']['res7'][t] - per['x0']['res7'][t]))
        r['d_import_adn7_plus_d_p_ess_mw'] = r['d_import_adn7_dso_mw'] + r['d_p_ess_mw']
        for arm in ARMS:
            L = lim[arm]
            r[f'{arm}_tn_conv_gens_at_lower'] = ','.join(k for k, v in L['tn_conventional_generation'].items()
                                                        if t in v['hours_at_lower'])
            r[f'{arm}_voltage_at_bound_n'] = sum(1 for x in L['voltage_at_bound'] if x[2] == t)
            r[f'{arm}_voltage_at_bound_adn7_n'] = sum(1 for x in L['voltage_at_bound'] if x[2] == t and x[0] == FOCUS)
        r['plan_ess_converter_at_rating'] = t in lim['plan']['ess_converter']['hours_at_rating']
        r['plan_ess_soc_at_lower_end_of_period'] = t in (lim['plan']['ess_soc']['periods_ending_at_lower'])
        r['plan_ess_soc_at_upper_end_of_period'] = t in (lim['plan']['ess_soc']['periods_ending_at_upper'])
        rows.append(r)
    worst_tn = max(abs(r['tn_balance_residual_d_mw']) for r in rows)
    worst_a7 = max(abs(r['adn7_budget_residual_d_mw']) for r in rows)
    checks.add('x', f'X5d (reported) budget closure per period: d TN generation - (sum_n d import_TSO + d P_ESS + d TN '
                    f'losses) worst {worst_tn:.3g} MW; d import_7(DSO) - (d up - d down + d losses_7 - d RES_7) worst '
                    f'{worst_a7:.3g} MW', True, {'worst_tn_mw': worst_tn, 'worst_adn7_mw': worst_a7})
    data = {'definition': 'd = E23 - E14 (with the unit - no storage), per period; TN quantities from the TSO model, ADN '
                          '7 quantities from the DSO-7 model; curtailment Sg_curt [MVA]',
            'rows': rows, 'balances': rep, 'limits': lim, 'mapping': mapping,
            'sources': {arm: {'path': os.path.join(DIRS[arm], XLSX), 'sha256': sha[os.path.join(DIRS[arm], XLSX)],
                              'key_paths': ["sheet 'Generation' Operator TSO Quantity 'Pg, [MW]' / 'Sg_curt, [MVA]'; "
                                            "Operator DSO ADN 7 'Pg, [MW]', 'Sg_curt, [MVA]'",
                                            "sheet 'Branch Losses' Operator TSO / DSO ADN 7, 'P, [MW]'",
                                            "sheet 'Interface PF' 'Q, [MVAr]'", "sheet 'SharedESS' TSO node 5 Q, S",
                                            "sheet 'Voltage' 'Vmag, [p.u.]'; 'Branch Loading'; 'Relaxation Slacks'",
                                            "sheet 'Consumption' DSO ADN 7 'Pc, [MW]', 'Pc_net, [MW]', 'Qc_flex, "
                                            "[MVAr]'"],
                              'all_Expected_rows': True} for arm in ARMS},
            'network_files': {k: {'path': p, 'sha256': sha[p]} for k, p in NET_CASE.items()},
            'instance': {'path': INSTANCE, 'sha256': sha[INSTANCE]}}
    return {'rows': rows, 'lim': lim, 'per': per, 'data': data}


# ------------------------------------------------------------------------------------------------------------- predictions
def predictions(ident, ex, checks):
    p = []
    p1 = all(ident[arm]['record']['flex_price_multiplier'] == 2.0 and ident[arm]['record']['cycles_run'] == 300
             for arm in ARMS)
    p.append({'id': 'P1', 'prediction': 'identities: E14 = no storage, expected-profile, record price 2.0 = 1x, 300 '
                                        'cycles; E23 = 1 MVA / 4 MWh n5 2030, both agings, credit in objective, 300 '
                                        'cycles; record dirs as v3', 'outcome': {'I1_I2_and_C1_C4': 'see checks id'},
              'held': p1 and not checks.failed('id')})
    t = P21
    ess21 = ex['ess']['plan'][t]
    im = {arm: ex['imp'][(arm, FOCUS, 'DSO')][t] for arm in ARMS}
    imt = {arm: ex['imp'][(arm, FOCUS, 'TSO')][t] for arm in ARMS}
    dn = {arm: ex['flex'][(arm, FOCUS)]['down'][t] for arm in ARMS}
    held2 = (round(ess21, 3) == PRED['P2']['ess_net_p21_mw']
             and all(round(im[a], 3) == PRED['P2']['adn7_import_p21_mw'][a] for a in ARMS)
             and all(round(imt[a], 3) == PRED['P2']['adn7_import_p21_mw'][a] for a in ARMS)
             and all(round(dn[a], 3) == PRED['P2']['adn7_down_p21_mw'][a] for a in ARMS))
    p.append({'id': 'P2', 'prediction': PRED['P2'],
              'outcome': {'ess_net_p21_mw': ess21, 'adn7_import_dso_p21_mw': im, 'adn7_import_tso_p21_mw': imt,
                          'adn7_down_p21_mw': dn, 'rounded_3dp': {'ess': round(ess21, 3),
                                                                  'import_dso': {a: round(im[a], 3) for a in ARMS},
                                                                  'import_tso': {a: round(imt[a], 3) for a in ARMS},
                                                                  'down': {a: round(dn[a], 3) for a in ARMS}}},
              'held': held2})
    d7 = ex['daily'][FOCUS]
    diff = d7['x0']['down_mwh'] - d7['plan']['down_mwh']
    s9v = ex['s9d'][FOCUS]['s9'] if ex['s9d'] else None
    held3 = (all(d7[a]['abs_up_minus_down_mwh'] <= PRED['P3']['up_eq_down_tol_mwh'] for a in ARMS)
             and all(round(d7[a]['up_mwh'], 3) == PRED['P3']['daily_mwh'][a]
                     and round(d7[a]['down_mwh'], 3) == PRED['P3']['daily_mwh'][a] for a in ARMS)
             and round(diff, 3) == PRED['P3']['diff_mwh_3dp'] and s9v is not None
             and abs(diff - s9v) <= PRED['P3']['s9_tol'])
    p.append({'id': 'P3', 'prediction': PRED['P3'],
              'outcome': {'daily_up_mwh': {a: d7[a]['up_mwh'] for a in ARMS},
                          'daily_down_mwh': {a: d7[a]['down_mwh'] for a in ARMS},
                          'abs_up_minus_down_mwh': {a: d7[a]['abs_up_minus_down_mwh'] for a in ARMS},
                          'diff_down_x0_minus_plan_mwh': diff, 's9_csv_value': s9v,
                          'abs_diff_vs_s9_csv': abs(diff - s9v) if s9v is not None else None,
                          'abs_diff_vs_printed_1.38211': abs(diff - PRED['P3']['s9_value_printed']),
                          'note': 'evaluated against the S9 CSV value (full precision); the printed 1.38211 is its '
                                  '5-decimal display'},
              'held': held3})
    sh = ex['shares']
    held4 = (round(100 * sh['5'], 1) == PRED['P4']['dn5_share_pct']
             and round(100 * (sh['7'] + sh['9']), 1) == PRED['P4']['others_share_pct'])
    p.append({'id': 'P4', 'prediction': PRED['P4'],
              'outcome': {'share_dn5_pct': 100 * sh['5'], 'share_dn7_pct': 100 * sh['7'], 'share_dn9_pct': 100 * sh['9'],
                          'share_dn7_plus_dn9_pct': 100 * (sh['7'] + sh['9']), 'split_eur': ex['split'],
                          'total_eur': ex['tot'],
                          'reading': '38.2 % / 61.8 % read as DN 5 (hosting the unit) / DN 7 + DN 9 (the manuscript '
                                     'ff4bfeb: "only 38%" / "the remaining 62% ... nodes 7 and 9")'},
              'held': held4})
    for x in p:
        _log(f'[{"held" if x["held"] else "FAILED"}] prediction {x["id"]}')
    return p


# ------------------------------------------------------------------------------------------------------------- drawing
def _fs():
    return FSP._fs('soh')


def _ax(fig, page_h, y, h):
    return fig.add_axes([LEFT / PAGE_W, y / page_h, AXW / PAGE_W, h / page_h])


def _fmt_axis(ax, key, fs, xlabels):
    (lo, hi), ticks, fmt = LIM[key]
    ax.grid(True)
    ax.axvspan(P21, P21 + 1, color=BAND, lw=0, zorder=0.5)
    ax.axhline(0.0, color='#555555', lw=0.5, zorder=2)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(list(ticks)))
    ax.yaxis.set_major_formatter(V2._num(fmt))
    ax.tick_params(labelsize=fs['tick'])
    V2._hour_axis(ax, xlabels, fs)
    ax.xaxis.set_minor_locator(FixedLocator(list(range(T + 1))))
    ax.tick_params(axis='x', which='minor', length=1.2, width=0.4)


def _label(ax, s, fs):
    ax.text(0.006, 0.95, s, transform=ax.transAxes, ha='left', va='top', fontsize=fs['label'], zorder=6)


def _ylabel(ax, s, fs):
    ax.set_ylabel(s, labelpad=3.0, fontsize=fs['label'], linespacing=1.1)


def _legend(fig, page_h, top_y, handles, fs, ncol):
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(LEFT / PAGE_W, (top_y + 4.0) / page_h),
               borderaxespad=0.0, ncol=ncol, fontsize=fs['legend'], handlelength=2.4, handletextpad=0.5,
               columnspacing=1.4, frameon=False)


def overlapping_labels(fig):
    """Pairs of axis labels / panel labels / legend texts whose rendered extents intersect (tolerance 0.5 px)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = []
    for ax in fig.axes:
        for t in (ax.yaxis.label, ax.xaxis.label):
            if t.get_visible() and t.get_text():
                items.append((t.get_text(), t.get_window_extent(r)))
        for t in ax.texts:
            items.append((t.get_text(), t.get_window_extent(r)))
        if ax.get_legend():
            items += [(t.get_text(), t.get_window_extent(r)) for t in ax.get_legend().get_texts()]
    for lg in fig.legends:
        items += [(t.get_text(), t.get_window_extent(r)) for t in lg.get_texts()]
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5:
                bad.append([items[i][0], items[j][0]])
    return bad


def _h(key, label):
    s = STY[key]
    return Line2D([], [], color=s['color'], lw=s['lw'], ls=s['ls'], label=label)


def _abs_panels(ax_b, ax_c, S, fs, xl_c):
    for arm in ARMS:
        V2._steps(ax_b, S['imp'][arm], **STY[arm])
        V2._steps(ax_c, S['up'][arm], **STY[arm])
        V2._steps(ax_c, [-v for v in S['down'][arm]], **STY[arm])
    _fmt_axis(ax_b, 'imp', fs, False)
    _fmt_axis(ax_c, 'flex', fs, xl_c)
    _ylabel(ax_b, 'Import (MW)', fs)
    _ylabel(ax_c, 'Flexibility (MW)\nup +, down −', fs)


def _ess_panel(ax, S, fs):
    V2._steps(ax, S['ess'], **STY['ess'])
    _fmt_axis(ax, 'ess', fs, False)
    _ylabel(ax, 'ESS power (MW)\ncharging +', fs)


def draw(alt, S):
    fs = _fs()
    if alt in ('A', 'B'):
        page_h = BOTTOM + 3 * PANEL_H + 2 * GAP + (LEG_H + 4.0 if alt == 'A' else 6.0)   # B: legend inside (c)
        fig = plt.figure(figsize=(PAGE_W * FSP.PT, page_h * FSP.PT))
        y_c = BOTTOM
        y_b = y_c + PANEL_H + GAP
        y_a = y_b + PANEL_H + GAP
        ax_a, ax_b, ax_c = _ax(fig, page_h, y_a, PANEL_H), _ax(fig, page_h, y_b, PANEL_H), _ax(fig, page_h, y_c, PANEL_H)
        _ess_panel(ax_a, S, fs)
        if alt == 'A':
            _abs_panels(ax_b, ax_c, S, fs, True)
            handles = [_h('x0', ARM_LABEL['x0']), _h('plan', ARM_LABEL['plan'])]
        else:
            V2._steps(ax_b, S['d_imp'], **STY['d_imp'])
            V2._steps(ax_c, S['d_up'], **STY['d_up'])
            V2._steps(ax_c, S['d_down'], **STY['d_down'])
            _fmt_axis(ax_b, 'dB', fs, False)
            _fmt_axis(ax_c, 'dB', fs, True)
            _ylabel(ax_b, 'Δ import (MW)', fs)
            _ylabel(ax_c, 'Δ flexibility (MW)', fs)
            ax_c.legend(handles=[_h('d_up', 'Δ upward'), _h('d_down', 'Δ downward')], loc='lower left',
                        bbox_to_anchor=(0.0, 0.02), ncol=2, fontsize=fs['legend'], handlelength=2.4,
                        handletextpad=0.5, columnspacing=1.4, frameon=False)
            handles = None
        axes = [ax_a, ax_b, ax_c]
        top = y_a + PANEL_H
    else:
        page_h = BOTTOM + 3 * PANEL_H + 2 * STRIP_H + 2 * STRIP_GAP + 2 * GAP + LEG_H_C + 4.0
        fig = plt.figure(figsize=(PAGE_W * FSP.PT, page_h * FSP.PT))
        y_cs = BOTTOM
        y_c = y_cs + STRIP_H + STRIP_GAP
        y_bs = y_c + PANEL_H + GAP
        y_b = y_bs + STRIP_H + STRIP_GAP
        y_a = y_b + PANEL_H + GAP
        ax_a, ax_b, ax_bs = _ax(fig, page_h, y_a, PANEL_H), _ax(fig, page_h, y_b, PANEL_H), _ax(fig, page_h, y_bs,
                                                                                              STRIP_H)
        ax_c, ax_cs = _ax(fig, page_h, y_c, PANEL_H), _ax(fig, page_h, y_cs, STRIP_H)
        _ess_panel(ax_a, S, fs)
        _abs_panels(ax_b, ax_c, S, fs, False)
        V2._steps(ax_bs, S['d_imp'], **STY['d_strip'])
        V2._steps(ax_cs, S['d_up'], **STY['d_strip'])
        V2._steps(ax_cs, S['d_down'], **STY['d_down'])
        _fmt_axis(ax_bs, 'dimp_strip', fs, False)
        _fmt_axis(ax_cs, 'dflex_strip', fs, True)
        _ylabel(ax_bs, 'Δ (MW)', fs)
        _ylabel(ax_cs, 'Δ (MW)', fs)
        handles = [_h('x0', ARM_LABEL['x0']), _h('plan', ARM_LABEL['plan']), _h('d_strip', 'Δ import, Δ upward'),
                   _h('d_down', 'Δ downward')]
        axes = [ax_a, ax_b, ax_bs, ax_c, ax_cs]
        top = y_a + PANEL_H
    for ax, s in zip((ax_a, ax_b, ax_c), ('(a)', '(b)', '(c)')):
        _label(ax, s, fs)
    fig.align_ylabels(axes)
    if handles:
        _legend(fig, page_h, top, handles, fs, ncol=2 if alt == 'C' else len(handles))
    return fig


def plotted(alt, S):
    """The plotted values per axis key (for check F1)."""
    v = {'ess': S['ess']}
    if alt in ('A', 'C'):
        v['imp'] = S['imp']['x0'] + S['imp']['plan']
        v['flex'] = S['up']['x0'] + S['up']['plan'] + [-x for x in S['down']['x0'] + S['down']['plan']]
    if alt == 'B':
        v['dB'] = S['d_imp'] + S['d_up'] + S['d_down']
    if alt == 'C':
        v['dimp_strip'] = S['d_imp']
        v['dflex_strip'] = S['d_up'] + S['d_down']
    return {k: {'min': min(x), 'max': max(x), 'lim': LIM[k][0],
                'inside': LIM[k][0][0] < min(x) and max(x) < LIM[k][0][1]} for k, x in v.items()}


def _pdf_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', metadata=PDF_META)
    return buf.getvalue()


def _gray(png):
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert('L')
    buf = io.BytesIO()
    im.save(buf, format='png', dpi=(300, 300))
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------------------- texts
CSV_COLS = ('year', 'season', 'period', 'ess_net_power_n5_MW', 'adn7_import_no_storage_MW', 'adn7_import_with_unit_MW',
            'd_adn7_import_MW', 'adn7_up_no_storage_MW', 'adn7_up_with_unit_MW', 'adn7_down_no_storage_MW',
            'adn7_down_with_unit_MW', 'd_up_MW', 'd_down_MW')


def csv_rows(S):
    rows = []
    for t in range(T):
        rows.append({'year': Y, 'season': DAY, 'period': t + 1, 'ess_net_power_n5_MW': S['ess'][t],
                     'adn7_import_no_storage_MW': S['imp']['x0'][t], 'adn7_import_with_unit_MW': S['imp']['plan'][t],
                     'd_adn7_import_MW': S['d_imp'][t], 'adn7_up_no_storage_MW': S['up']['x0'][t],
                     'adn7_up_with_unit_MW': S['up']['plan'][t], 'adn7_down_no_storage_MW': S['down']['x0'][t],
                     'adn7_down_with_unit_MW': S['down']['plan'][t], 'd_up_MW': S['d_up'][t],
                     'd_down_MW': S['d_down'][t]})
    return rows


def readme(sha, checks, ex, csv_sha):
    xs = {arm: os.path.join(DIRS[arm], XLSX) for arm in ARMS}
    ms = os.path.join(DIRS['plan'], 'multiscenario_terminal.json')
    cl = [c for c in checks.items if c['item'] in ('id', 'cap', 'x')]
    lines = ['# S9_adn7_interaction_2030_summer.csv — data dictionary (proposed supplement data)', '',
             f'File sha256 `{csv_sha}`. Generated by `p515_s56_ms_figures_v5.py` from existing evaluation records '
             '(zero solves). One row per operating period of the representative summer day of 2030 (24 rows).', '',
             '## Evaluations', '',
             '- **No storage** (E14 in Table S7): expected-profile model, base flexibility prices (1×; record '
             'flex_price_multiplier 2.0), 300 coordination cycles; `' + DIRS['x0'] + '`.',
             '- **With the selected unit** (E23 in Table S7): 1 MVA / 4 MWh at node 5, installed in 2030, cycling and '
             'calendar aging, terminal credit in the objective, expected-profile model, 1×, 300 coordination cycles; `'
             + DIRS['plan'] + '`.', '',
             '## Columns', '',
             '| column | unit | definition |', '|---|---|---|',
             '| year, season | – | 2030, Summer (representative day of the 2030–2034 planning period) |',
             '| period | – | operating period t = 1..24; the interval [t − 1, t] h (model index t − 1) |',
             '| ess_net_power_n5_MW | MW | net active power of the shared ESS at node 5, positive = charging '
             '(P_ch − P_dch); the with-unit evaluation (the no-storage evaluation has no unit) |',
             '| adn7_import_no_storage_MW, adn7_import_with_unit_MW | MW | active power at the TN–DN interface of the '
             'ADN at node 7, positive = from the TN into the ADN (DSO-side value; the TSO-side value differs by the '
             'interface consensus residual, below) |',
             '| d_adn7_import_MW | MW | with unit − no storage |',
             '| adn7_up_*_MW | MW | upward flexibility (increase of consumption) activated in ADN 7: sum over its 32 '
             'flexible loads of max(Pc_flex, 0) |',
             '| adn7_down_*_MW | MW | downward flexibility (reduction of consumption) activated in ADN 7: sum over its '
             '32 flexible loads of max(−Pc_flex, 0); a positive number |',
             '| d_up_MW, d_down_MW | MW | with unit − no storage; negative = less flexibility activated with the unit |',
             '', 'Each value is the hourly mean power; with 1 h periods it equals the energy (MWh) of that period.',
             '', '## Sign conventions and formulation (production code)', '',
             '- ESS: `model_construction_helpers.py` `sess_pnet_rule`: shared_es_pnet = shared_es_pch − shared_es_pdch; '
             'the node balance adds shared_es_pnet as a load.',
             '- Flexibility: `network.py` creates flex_p_up and flex_p_down ≥ 0 per load; the node balance adds '
             'flex_p_up − flex_p_down to the demand (`model_construction_helpers.py`, node active-power balance); the '
             'results writer stores Pc_flex = (flex_p_up − flex_p_down) × baseMVA. Each flexible load must be '
             'energy-neutral over the day (flex_energy_balance_p: Σ_t up = Σ_t down, with a penalized slack bounded by '
             '0.01 p.u.). Only the downward direction is priced (flexibility_cost: c_flex × (flex_p_down + '
             'flex_q_down)).',
             '- Interface: DSO side pg_adn = reference-generator output − shared ESS at the reference bus; TSO side '
             'pc_adn = the ADN load at the TN node; both positive for power from the TN into the ADN.', '',
             '## Sources (sha256 and key paths)', '',
             f'- `{xs["x0"]}` sha256 `{sha[xs["x0"]]}`',
             f'- `{xs["plan"]}` sha256 `{sha[xs["plan"]]}`',
             "  - imports: sheet 'Interface PF', Node ID 7, Operator 'DSO', Quantity 'P, [MW]', Market Scenario "
             "'Expected', Year 2030, Day 'Summer', columns H..AE = periods 1..24",
             "  - flexibility: sheet 'Consumption', Operator 'DSO', ADN Node ID 7, Quantity 'Pc_flex, [MW]', Market "
             "Scenario 'Expected', Year 2030, Day 'Summer' (32 rows), columns J..AG = periods 1..24",
             f'- `{ms}` sha256 `{sha[ms]}`: /blocks/TSO|2030|Summer/shared_ess_schedule/5/pnet_mw (ESS net power)', '',
             '## Reconstruction checks (all run before this file was written)', '',
             '| check | outcome |', '|---|---|']
    for c in cl:
        lines.append(f'| {c["check"].replace("|", chr(92) + "|")} | {"pass" if c["ok"] else "FAIL"} |')
    d7 = ex['daily'][FOCUS]
    r7 = max(abs(ex['imp'][(arm, FOCUS, 'TSO')][t] - ex['imp'][(arm, FOCUS, 'DSO')][t])
             for arm in ARMS for t in range(len(ex['imp'][(arm, FOCUS, 'DSO')])))
    lines += ['', '## Interface consensus residual', '',
              f'Largest |TSO side − DSO side| of the ADN 7 import over the 24 periods of both evaluations: '
              f'{r7 * 1000:.4f} kW (TSO-side values are in `ms_figures_v5_data.json`, Q2_interface_imports).']
    lines += ['', '## Daily totals (MWh)', '',
              f'- upward = downward in each run (daily energy neutrality): no storage {d7["x0"]["up_mwh"]:.4f} / '
              f'{d7["x0"]["down_mwh"]:.4f}; with unit {d7["plan"]["up_mwh"]:.4f} / {d7["plan"]["down_mwh"]:.4f}',
              f'- downward flexibility displaced by the unit (no storage − with unit): '
              f'{-ex["daily"][FOCUS]["d_down_mwh"]:.5f} MWh (= supplement v8 S9_displaced_flexibility_daily.csv, ADN 7, 2030 Summer)', '']
    return '\n'.join(lines) + '\n'


def captions(ex):
    return ['# Caption proposals (not decided; the Planner / author choose the text)', '',
            '## Alternative A (absolute)', '',
            'Operation of the shared ESS at node 5 and response of the ADN connected at node 7 on the representative '
            'summer day of 2030: (a) net active power of the ESS (positive when charging); (b) active-power import of '
            'ADN 7 from the transmission network; (c) upward (positive) and downward (negative) flexibility activated '
            'in ADN 7, without storage and with the selected unit. The shaded interval marks period 21.', '',
            '## Alternative B (incremental)', '',
            'Changes on the representative summer day of 2030 due to the selected unit: (a) net active power of the '
            'ESS at node 5 (positive when charging); (b) change in the active-power import of ADN 7; (c) change in the '
            'upward and downward flexibility activated in ADN 7 (with the unit minus without storage; negative values '
            'mean less flexibility activated). The shaded interval marks period 21.', '',
            '## Alternative C (combined)', '',
            'As Alternative A, with the changes (with the unit minus without storage) shown below panels (b) and (c).',
            '', 'Worker remarks (not caption text): expected-profile evaluations at the base flexibility prices (1×) '
            'after 300 coordination cycles; daily energy displaced in ADN 7 '
            f'{-ex["daily"][FOCUS]["d_down_mwh"]:.2f} MWh.', '']


# ------------------------------------------------------------------------------------------------------------- output
def post_run(out_dir):
    files = sorted(f for f in os.listdir(out_dir) if f != OUT_POST)
    logs = _logs_for(out_dir)
    man = {'created_utc': _utc(), 'script': os.path.basename(__file__), 'script_sha256': _sha(os.path.basename(__file__)),
           'files': {f: _sha(os.path.join(out_dir, f)) for f in files},
           'logs': {p: _sha(p) for p in logs if os.path.exists(os.path.join(REPO, p))}}
    V2._write_x(out_dir, OUT_POST, json.dumps(man, indent=1, sort_keys=True) + '\n')
    print(f'wrote {os.path.join(out_dir, OUT_POST)} ({len(files)} files, {len(man["logs"])} logs)')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', default=OUT_DEFAULT)
    ap.add_argument('--post-run', action='store_true')
    args = ap.parse_args()
    out = args.out_dir
    if args.post_run:
        return post_run(out)
    if os.path.exists(out):
        print(f'refused: output dir {out} exists (v5 creates it; never re-run onto an existing output)', file=sys.stderr)
        return 1
    os.makedirs(out)
    lock = os.path.join(out, '.run.lock')
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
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
                  'imported_modules': {p: {'sha256': _sha(p), 'tracked_in_git': _tracked(p)}
                                       for p in ('p515_s56_ms_figures_v2.py', 'manuscript_review/fig_storage_profiles.py',
                                                 'p513_solve_profile_guard.py', 'gate_result_io.py', 'definitions.py')},
                  'script': {'path': os.path.basename(__file__), 'sha256': script_sha,
                             'tracked_in_git': _tracked(os.path.basename(__file__))}}
        V2._write_x(out, OUT_MAN_IN, GRIO.dumps(man_in, indent=1, sort_keys=True, default=GRIO.json_default_item) + '\n')
        if not ok_src:
            print('refused: a source is missing or differs from a manifest listing', file=sys.stderr)
            for r in src_rows:
                if not r['ok']:
                    print(f'  failed source: {r["path"]}', file=sys.stderr)
            return 1

        checks = V2.Checks()
        rec = load_all()
        if not assert_capture_paths(rec, checks):
            print('refused: a required quantity has no capture path in the records', file=sys.stderr)
            return 1
        ident_v2, _case, _ok = V2.check_identity(rec, checks)
        _ok5, ident = check_identity_v5(rec, checks)
        ex, data = extract(rec, sha, checks)
        preds = predictions(ident, ex, checks)
        S = {'ess': ex['ess']['plan'],
             'imp': {arm: ex['imp'][(arm, FOCUS, 'DSO')] for arm in ARMS},
             'up': {arm: ex['flex'][(arm, FOCUS)]['up'] for arm in ARMS},
             'down': {arm: ex['flex'][(arm, FOCUS)]['down'] for arm in ARMS}}
        S['d_imp'] = _sub(S['imp']['plan'], S['imp']['x0'])
        S['d_up'] = _sub(S['up']['plan'], S['up']['x0'])
        S['d_down'] = _sub(S['down']['plan'], S['down']['x0'])
        data_ok = not any(checks.failed(i) for i in ('cap', 'id', 'x'))

        written, determinism, inside = {}, {}, {}
        if data_ok:
            for alt in ('A', 'B', 'C'):
                name = STEM.format(alt)
                inside[alt] = plotted(alt, S)
                f1 = draw(alt, S)
                clip = FSP.clipped_text(f1)
                ovl = overlapping_labels(f1)
                p1 = _pdf_bytes(f1)
                png = V2._png_bytes(f1, 1.00)
                plt.close(f1)
                f2 = draw(alt, S)
                p2 = _pdf_bytes(f2)
                plt.close(f2)
                s1, s2 = hashlib.sha256(p1).hexdigest(), hashlib.sha256(p2).hexdigest()
                ok_in = all(v['inside'] for v in inside[alt].values())
                determinism[name] = {'sha256_first': s1, 'sha256_second': s2, 'equal': s1 == s2, 'clipped': clip,
                                     'overlapping_labels': ovl, 'values_inside_limits': ok_in}
                good_f = s1 == s2 and not clip and not ovl and ok_in
                checks.add('f', f'F1 {name}: deterministic PDF (drawn twice, equal sha256), no clipped text, no '
                                f'overlapping labels, every plotted value inside its axis limits', good_f,
                           {**determinism[name], 'plotted_ranges': inside[alt]})
                if good_f:
                    V2._write_x(out, f'{name}.pdf', p1, mode='b')
                    V2._write_x(out, f'preview_{name}_1.00textwidth.png', png, mode='b')
                    V2._write_x(out, f'preview_{name}_1.00textwidth_grayscale.png', _gray(png), mode='b')
                    written[f'{name}.pdf'] = s1
                    _log(f'wrote {name}.pdf {s1[:16]}')
        csv_written = None
        if data_ok:
            csv_written = V2._write_csv(out, OUT_CSV, list(CSV_COLS), csv_rows(S))
            csv_sha = _sha(os.path.join(out, OUT_CSV))
            V2._write_x(out, OUT_README, readme(sha, checks, ex, csv_sha))
            arows = ex['budget']['rows']
            V2._write_csv(out, OUT_ATTR, list(arows[0].keys()), arows)
            V2._write_x(out, OUT_CAPTIONS, '\n'.join(captions(ex)))
        n_fail = sum(not c['ok'] for c in checks.items)
        rec_out = {'schema': 'p515_s56_ms_figures_v5',
                   'task': 'P5.15 S56 cross-network figure (author order 2026-12-13): shared ESS at node 5 and ADN 7, '
                           'representative summer day of 2030; W-fig5',
                   'started_utc': started, 'finished_utc': _utc(), 'git_head': head, 'interpreter': sys.executable,
                   'script_sha256': script_sha,
                   'instance': {'E14_x0': ident['x0'], 'E23_plan': ident['plan'], 'v2_identity': ident_v2,
                                'year': YEAR, 'day': DAY, 'eval_dirs': DIRS},
                   'objective_convention': 'figure and CSV in MW (hourly means = MWh per 1 h period); Q7 in EUR of '
                                           'total discounted planning cost (2 %), avoided = E14 - E23',
                   'difference_convention': 'd = E23 - E14 (with the unit - no storage) throughout, except the S9 '
                                            '"displaced" columns (= E14 - E23 of downward flexibility)',
                   'data': data, 'predictions': preds,
                   'plotted': {'ess_mw': S['ess'], 'adn7_import_dso_mw': S['imp'], 'adn7_up_mw': S['up'],
                               'adn7_down_mw': S['down'], 'd_import_mw': S['d_imp'], 'd_up_mw': S['d_up'],
                               'd_down_mw': S['d_down'], 'axis_limits': {k: list(v[0]) for k, v in LIM.items()},
                               'styles': {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
                                          for k, v in STY.items()},
                               'geometry_pt': {'page_w': PAGE_W, 'left': LEFT, 'right': RIGHT, 'bottom': BOTTOM,
                                               'panel_h': PANEL_H, 'gap': GAP, 'strip_h': STRIP_H},
                               'period_21_band': [P21, P21 + 1], 'textwidth_pt': FSP.TEXTWIDTH_PT,
                               'include_width': '1.00\\textwidth', 'main_filename_proposed': MAIN_NAME},
                   'checks': checks.items, 'n_checks': len(checks.items), 'n_failed': n_fail,
                   'determinism': determinism, 'written_pdfs': written, 'csv': csv_written,
                   'guards': {'solve_guard_counts': dict(GUARD.counts), 'solve_guard_verify': GUARD.verify(0),
                              'v2_solve_guard_counts': dict(V2.GUARD.counts), 'v2_solve_guard_verify': V2.GUARD.verify(0),
                              'pickle_counts': dict(PICKLE_COUNTS), 'build_counts': dict(BUILD_COUNTS),
                              'v2_pickle_counts': dict(V2.PICKLE_COUNTS), 'v2_build_counts': dict(V2.BUILD_COUNTS)},
                   'style': {'module': 'manuscript_review/fig_storage_profiles.py', 'mode': '--us (implies --v2)',
                             'reference_figure': 'fig_b1_unit_operation_summer_winter.pdf (p515_s56_ms_figures_v2.py; '
                                                 'sha256 equal to manuscript/6a67305f25e8348fb71380c3 copy)'}}
        V2._write_x(out, OUT_DATA, GRIO.dumps(rec_out, indent=1, sort_keys=True, default=GRIO.json_default_item) + '\n')
        outs = sorted(f for f in os.listdir(out) if f not in (OUT_MAN, '.run.lock'))
        man = {'created_utc': _utc(), 'files': {f: _sha(os.path.join(out, f)) for f in outs},
               'note': 'outputs; the sibling logs and the script are hashed by --post-run (manifest_post_run_sha256.json)'}
        V2._write_x(out, OUT_MAN, json.dumps(man, indent=1, sort_keys=True) + '\n')
        gfail = GUARD.verify(0) + V2.GUARD.verify(0)
        guards_ok = (not gfail and all(v == 0 for v in PICKLE_COUNTS.values()) and BUILD_COUNTS['Model.__init__'] == 0
                     and all(v == 0 for v in V2.PICKLE_COUNTS.values()) and V2.BUILD_COUNTS['Model.__init__'] == 0)
        _log(f'guards: solve {GUARD.counts} / v2 {V2.GUARD.counts} verify {gfail}; pickle {PICKLE_COUNTS} / v2 '
             f'{V2.PICKLE_COUNTS}; builds {BUILD_COUNTS} / v2 {V2.BUILD_COUNTS}')
        _log(f'checks: {len(checks.items) - n_fail}/{len(checks.items)} ok; written {len(written)}/3 PDFs; CSV '
             f'{"written" if csv_written else "NOT written"}; predictions held: '
             + ', '.join(f'{p["id"]} {p["held"]}' for p in preds))
        for c in checks.items:
            if not c['ok']:
                _log(f'FAILED: ({c["item"]}) {c["check"]}')
        if not guards_ok:
            return 1
        return 0 if (n_fail == 0 and len(written) == 3 and csv_written) else 3
    finally:
        os.remove(lock)


if __name__ == '__main__':
    sys.exit(main())
