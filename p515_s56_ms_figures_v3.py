"""P5.15 S56, supplement material after the author's decisions of 2026-12-12 on P5_15_S56_RESULTS_MATERIAL_REPORT.md:
B2 redrawn as the TOTAL over the three ADNs (nodes 5, 7, 9), full B3 supplement tables (period x season, per-network
split, 2025-2029 footnote), and B1/B2/B3 captions in the manuscript's wording ("base flexibility prices", "planning
period", "300 coordination cycles", "net saving" = F(0) - F(x); price levels 0.5x / 0.75x / 1x / 1.5x, record label
flex_price_multiplier 2.0 = paper 1x). ZERO SOLVES, NO MODEL BUILD, NO PICKLE LOAD. A new file: p515_s56_ms_figures_v2.py
and its output ms_figures_v2/ are read, never edited (v2 is IMPORTED for its loaders, identity checks C1-C4, B1 checks
(caption numbers only; B1 is not redrawn), B3 builder B3a-B3d and drawing helpers).

RECORDS (same as v2, identity checked by v2's C1-C4)
  plan  data/SRP1/Results/P515S56/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x
  x0    data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1

B2  fig_b2_displaced_flexibility_total_<Season>.pdf (0.48 textwidth) and fig_b2_displaced_flexibility_total_summer_winter.pdf
    (1.00 textwidth); v2 layout (upper: procured downward active flexibility without storage and with the selected unit;
    lower: displaced = no storage - with unit; hourly steps; representative days of 2035), the series SUMMED over the ADNs
    at nodes 5, 7 and 9. Per ADN n, load l, hour h: p_down = max(-Pc_flex, 0) from SRP1_distributed_terminal.xlsx sheet
    'Consumption' (Operator 'DSO', ADN Node ID n, Quantity 'Pc_flex, [MW]', Market Scenario 'Expected'), as v2.
    v2's checks B2a (32 loads, Expected == scenario 0, hour header), B2b (sum |Pc_flex| == flexibility.p, 0.01 MWh per
    block-day) and B2c (sum_h m c_flex[h] (p_down + q_down) == per_scenario cost_flexibility, 1 EUR per block-day) are
    run per ADN on every block of every year (2025, 2030, 2035), not only the plotted ones. B2d (reported): per ADN, the
    weighted active part over all 12 blocks against s56_cost_breakdown flexibility_cost_eur/per_dso/<n>/flex_p_down.
    B2e (reported): reactive materiality per ADN (downward reactive / downward active over the plotted blocks, material
    iff >= 1 %). B2v: the ADN-5 2035 hourly series equal v2's fig_b2_displaced_flexibility.csv exactly. B2f: every plotted
    value inside the declared axis limits. 2030 daily displaced energies per ADN and total are reported in the data JSON
    (the author asked for 2035; 2030 is not drawn).
B3  v2's build_b3 (B3a-B3d) plus B3e (per-network split sums to the DN total to the cent, each network against the
    records' per_dso readback, reported), B3f (reported: displayed 0.1 kEUR cells against displayed totals), B3g (net
    saving F(0) - F(x) = 182,404.11 to the cent and its reconciliation gross difference - I + TV). Tables in CAPTIONS.md
    (Markdown and LaTeX), CSVs.
W1  caption wording: the caption texts contain the new terms and none of the retired ones.

GUARDS: SolveProfileGuard(permitted=()) installed before any other project import, verified at exactly 0 (v2's own guard,
installed when v2 is imported, is verified at 0 as well); pickle.load / loads / Unpickler and pyomo Model.__init__
blocked with 0 calls (both v3's and v2's counters).

OUTPUT data/SRP1/Results/P515S56/ms_figures_v3/: created by this script (REFUSES if it exists; every output opened 'x').
The two logs are siblings, <out>_stdout.log / <out>_stderr.log, because the directory must not exist at launch.
manifest_inputs_sha256.json is written before any figure; manifest_sha256.json after; --post-run writes
manifest_post_run_sha256.json (outputs, both logs, the script).

Command (repo root, canonical interpreter, attached, both streams captured):
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v3.py \\
        > data/SRP1/Results/P515S56/ms_figures_v3_stdout.log 2> data/SRP1/Results/P515S56/ms_figures_v3_stderr.log
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v3.py --post-run
Exit: 0 = every item written and every check holds; 3 = a check failed (its item not written); 1 = fault/refusal.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 supplement ms figures v3 (never solves)').install()

PICKLE_COUNTS = {'load': 0, 'loads': 0, 'Unpickler': 0}


def _blocked(kind):
    def f(*_a, **_k):
        PICKLE_COUNTS[kind] += 1
        raise RuntimeError(f'v3: pickle.{kind} called -- no pickle loads are permitted')
    return f


pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')

from pyomo.core.base.PyomoModel import Model as _PyomoModel  # noqa: E402

BUILD_COUNTS = {'Model.__init__': 0}


def _blocked_model_init(*_a, **_k):
    BUILD_COUNTS['Model.__init__'] += 1
    raise RuntimeError('v3: pyomo Model.__init__ called -- no model builds are permitted')


_PyomoModel.__init__ = _blocked_model_init

import p515_s56_ms_figures_v2 as V2  # noqa: E402 -- installs its own (nested) guard and blockers; read-only reuse

# re-arm v3's own blockers over v2's (both counters are verified at 0)
pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')
_PyomoModel.__init__ = _blocked_model_init

import gate_result_io as GRIO  # noqa: E402

FSP = V2.FSP
plt = V2.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

S56 = V2.S56
OUT_DEFAULT = os.path.join(S56, 'ms_figures_v3')
V2_OUT = V2.OUT_DEFAULT
V2_MAN = os.path.join(V2_OUT, 'manifest_sha256.json')
V2_POST = os.path.join(V2_OUT, 'manifest_post_run_sha256.json')
V2_SCRIPT = 'p515_s56_ms_figures_v2.py'
V2_B2_CSV = os.path.join(V2_OUT, 'fig_b2_displaced_flexibility.csv')
V2_B1_PDFS = tuple(f'fig_b1_unit_operation_{d}.pdf' for d in FSP.DAYS) + ('fig_b1_unit_operation_summer_winter.pdf',)
V2_B1_CSV = 'fig_b1_unit_operation.csv'
P_DIR, X_DIR, DIRS = V2.P_DIR, V2.X_DIR, V2.DIRS
DAYS = FSP.DAYS
YEARS_ALL = V2.YEARS_ALL
YEAR_PLOT = '2035'
YEAR_REPORT = '2030'
PERIOD = V2.PERIOD
ADNS = V2.DSO_NODES               # ('5', '7', '9')
N_LOADS = 32
FLEX_ABS_TOL_MWH = V2.FLEX_ABS_TOL_MWH     # 0.01, as v2 (B2b)
FLEX_COST_TOL_EUR = V2.FLEX_COST_TOL_EUR   # 1.0, as v2 (B2c)
REACTIVE_MATERIAL_SHARE = V2.REACTIVE_MATERIAL_SHARE
CENT = V2.CENT
EXPECT_DFLEX, EXPECT_DGEN = 845364.86, 230627.25
EXPECT_NET_SAVING = 182404.11
R_KEUR = 10
C_X0 = V2.C_X0
C_UNIT = FSP.C_YEAR['2035']
# Axis limits declared after the zero-draw exploration of the totals (scratchpad explore2.py, 2026-12-12): upper
# panel max 129.14 MW (2035 Summer, no storage); displaced min -0.194 / max 3.199 MW (2035 Spring / Winter). Common
# over the four seasons (v2 convention); B2f checks every plotted value lies inside.
UP_LIM, UP_TICKS = (0.0, 140.0), (0, 40, 80, 120)
LOW_LIM, LOW_TICKS = (-0.6, 3.6), (0, 1, 2, 3)
OUT_DATA = 'ms_figures_v3_data.json'
OUT_MAN_IN = 'manifest_inputs_sha256.json'
OUT_MAN = 'manifest_sha256.json'
OUT_POST = 'manifest_post_run_sha256.json'
OUT_CAPTIONS = 'CAPTIONS.md'
STEM = 'fig_b2_displaced_flexibility_total'
PDF_META = {'Creator': 'p515_s56_ms_figures_v3.py (style: manuscript_review/fig_storage_profiles.py --us)',
            'CreationDate': None, 'ModDate': None}
RETIRED_TERMS = ('reference flexibility price', 'block', 'K = 300', 'K=300')
NEW_TERMS = {'B1': ('base flexibility prices', '300 coordination cycles', 'planning period'),
             'B2': ('base flexibility prices', '300 coordination cycles'),
             'B3': ('base flexibility prices', '300 coordination cycles', 'planning period', 'net saving')}

_sha, _json, _tracked, _git, _log = V2._sha, V2._json, V2._tracked, V2._git, V2._log


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _logs_for(out_dir):
    o = out_dir.rstrip('/')
    return o + '_stdout.log', o + '_stderr.log'


# ------------------------------------------------------------------------------------------------------------- sources
def source_plan():
    plan = list(V2.source_plan())
    for f in V2_B1_PDFS + (V2_B1_CSV, 'fig_b2_displaced_flexibility.csv', 'CAPTIONS.md', 'ms_figures_v2_data.json'):
        plan.append((os.path.join(V2_OUT, f), [V2_MAN, V2_POST]))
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
            if man in (V2_MAN, V2_POST):
                exp = _json(man)['files'].get(os.path.basename(path))
            else:
                exp = V2._manifest_entry(man, path)
            listed.append({'manifest': man, 'manifest_sha256': _sha(man), 'manifest_tracked': _tracked(man),
                           'listed': exp is not None, 'expected': exp, 'equal': exp == sha})
        good = all(x['listed'] and x['equal'] for x in listed)
        ok &= good
        rows.append({'path': path, 'exists': True, 'sha256': sha, 'bytes': os.path.getsize(os.path.join(REPO, path)),
                     'tracked_in_git': _tracked(path), 'manifests': listed, 'ok': good})
    # the v2 script itself: equal to the sha its post-run manifest and its CAPTIONS.md record
    v2s = _sha(V2_SCRIPT)
    post = _json(V2_POST)
    with open(os.path.join(REPO, V2_OUT, 'CAPTIONS.md'), encoding='utf-8') as h:
        cap_has = v2s in h.read()
    good = post.get('script_sha256') == v2s and cap_has
    ok &= good
    rows.append({'path': V2_SCRIPT, 'exists': True, 'sha256': v2s, 'tracked_in_git': _tracked(V2_SCRIPT),
                 'manifests': [{'manifest': V2_POST, 'key': 'script_sha256', 'expected': post.get('script_sha256'),
                                'equal': post.get('script_sha256') == v2s},
                               {'manifest': os.path.join(V2_OUT, 'CAPTIONS.md'), 'contains_sha': cap_has}],
                 'ok': good})
    return ok, rows


# ------------------------------------------------------------------------------------------------------------- B2
def build_b2_total(rec, sha, checks):
    m = {arm: rec[arm]['er']['flex_price_multiplier'] for arm in DIRS}
    assert m['plan'] == m['x0']
    mult = m['plan']
    hourly = {}          # (arm, n, y, d) -> dict of 24-lists
    b2a, b2b, b2c, react = {n: {} for n in ADNS}, {n: {} for n in ADNS}, {n: {} for n in ADNS}, {n: {} for n in ADNS}
    hdr_ok, load_ids = {}, {}
    for arm in ('x0', 'plan'):
        xl, ms, cl = rec[arm]['xl'], rec[arm]['ms'], rec[arm]['cl']
        hdr_ok[arm] = list(xl['Consumption'][0][9:33]) == list(range(24))
        price = {(r[0], r[1]): [float(v) for v in r[4:28]] for r in xl['MarketData'][1:]
                 if r[2] == 'Flexibility' and r[3] == 0}
        for n in ADNS:
            for y in YEARS_ALL:
                for d in DAYS:
                    pf = V2._flex_rows(xl, n, y, d, 'Pc_flex, [MW]', 'Expected')
                    qf = V2._flex_rows(xl, n, y, d, 'Qc_flex, [MVAr]', 'Expected')
                    pf0 = V2._flex_rows(xl, n, y, d, 'Pc_flex, [MW]', 0)
                    qf0 = V2._flex_rows(xl, n, y, d, 'Qc_flex, [MVAr]', 0)
                    load_ids[(arm, n, y, d)] = [r[2] for r in pf]
                    b2a[n][f'{arm}|{y}|{d}'] = {
                        'n_loads_p': len(pf), 'n_loads_q': len(qf), 'n_loads_p_s0': len(pf0), 'n_loads_q_s0': len(qf0),
                        'load_ids_equal_expected_vs_s0': [r[2] for r in pf] == [r[2] for r in pf0]
                        and [r[2] for r in qf] == [r[2] for r in qf0] and [r[2] for r in pf] == [r[2] for r in qf],
                        'max_abs_expected_minus_s0_p': max(V2._maxabs(a[9:33], b[9:33]) for a, b in zip(pf, pf0)),
                        'max_abs_expected_minus_s0_q': max(V2._maxabs(a[9:33], b[9:33]) for a, b in zip(qf, qf0))}
                    pdn = [sum(max(-float(r[9 + h]), 0.0) for r in pf) for h in range(24)]
                    pup = [sum(max(float(r[9 + h]), 0.0) for r in pf) for h in range(24)]
                    qdn = [sum(max(-float(r[9 + h]), 0.0) for r in qf) for h in range(24)]
                    qup = [sum(max(float(r[9 + h]), 0.0) for r in qf) for h in range(24)]
                    c = [mult * v for v in price[(int(y), d)]]
                    hourly[(arm, n, y, d)] = {'p_down': pdn, 'p_up': pup, 'q_down': qdn, 'q_up': qup, 'c_flex': c}
                    key = f'DSO|{n}|{y}|{d}'
                    blk = ms['blocks'][key]
                    sc = blk['per_scenario_costs']['0_0']
                    w = blk['admm_block_weight']
                    cost = sum(c[h] * (pdn[h] + qdn[h]) for h in range(24))
                    cost_p = sum(c[h] * pdn[h] for h in range(24))
                    clw = cl['blocks'][key]['weighted']['flexibility_cost_internal']
                    b2b[n][f'{arm}|{y}|{d}'] = {'sum_abs_pc_flex_mwh': sum(pdn) + sum(pup),
                                                'flexibility_p_up_plus_down_mwh': sc['flexibility']['p'],
                                                'abs_diff_mwh': abs(sum(pdn) + sum(pup) - sc['flexibility']['p']),
                                                'sum_down_mwh': sum(pdn), 'sum_up_mwh': sum(pup)}
                    b2c[n][f'{arm}|{y}|{d}'] = {
                        'hourly_reconstructed_cost_eur_per_day': cost, 'hourly_active_part_eur_per_day': cost_p,
                        'per_scenario_cost_flexibility_eur_per_day': sc['cost_flexibility'],
                        'abs_diff_eur_per_day': abs(cost - sc['cost_flexibility']),
                        'rel_diff': abs(cost - sc['cost_flexibility']) / max(1.0, abs(sc['cost_flexibility'])),
                        'admm_block_weight': w, 'hourly_reconstructed_weighted_eur': cost * w,
                        'component_levels_weighted_flexibility_cost_internal_eur': clw,
                        'abs_diff_weighted_eur': abs(cost * w - clw)}
                    react[n][f'{arm}|{y}|{d}'] = {'q_down_mvarh': sum(qdn), 'q_up_mvarh': sum(qup),
                                                  'p_down_mwh': sum(pdn), 'p_up_mwh': sum(pup),
                                                  'flexibility_q_up_plus_down_record_mvarh': sc['flexibility']['q']}
    ids_arm_equal = all(load_ids[('x0', n, y, d)] == load_ids[('plan', n, y, d)]
                        for n in ADNS for y in YEARS_ALL for d in DAYS)
    for n in ADNS:
        v = b2a[n]
        ok = (all(x['n_loads_p'] == N_LOADS and x['n_loads_q'] == N_LOADS and x['n_loads_p_s0'] == N_LOADS
                  and x['n_loads_q_s0'] == N_LOADS and x['load_ids_equal_expected_vs_s0']
                  and x['max_abs_expected_minus_s0_p'] == 0.0 and x['max_abs_expected_minus_s0_q'] == 0.0
                  for x in v.values()) and all(hdr_ok.values()) and ids_arm_equal)
        checks.add('b2', f'B2a ADN {n}: xlsx Consumption Pc_flex / Qc_flex, every block (3 years x 4 days x 2 runs): '
                         f'{N_LOADS} loads, Expected rows == scenario-0 rows (exact), same load ids in both runs, hour '
                         f'columns 0..23', ok, {'per_block': v, 'header_ok': hdr_ok, 'load_ids_equal_across_runs':
                                                ids_arm_equal})
    for n in ADNS:
        w_b = max(x['abs_diff_mwh'] for x in b2b[n].values())
        checks.add('b2', f'B2b ADN {n}: no material simultaneous up/down: sum |Pc_flex| == flexibility.p (up + down) '
                         f'within {FLEX_ABS_TOL_MWH} MWh per block-day (v2 tolerance), every block',
                   w_b <= FLEX_ABS_TOL_MWH, {'worst_mwh': w_b, 'per_block': b2b[n]})
    for n in ADNS:
        w_c = max(x['abs_diff_eur_per_day'] for x in b2c[n].values())
        checks.add('b2', f'B2c ADN {n}: hourly reconstruction sum_h m c_flex[h] (p_down + q_down) == per_scenario '
                         f'cost_flexibility within {FLEX_COST_TOL_EUR} EUR per block-day (v2 tolerance), every block; '
                         f'x admm_block_weight reported against component levels', w_c <= FLEX_COST_TOL_EUR,
                   {'worst_abs_eur_per_day': w_c, 'worst_rel': max(x['rel_diff'] for x in b2c[n].values()),
                    'worst_abs_weighted_eur': max(x['abs_diff_weighted_eur'] for x in b2c[n].values()),
                    'flex_price_multiplier_from_records': m, 'per_block': b2c[n]})
    # B2d (reported) active part over all blocks against the records' per_dso flex_p_down readback
    b2d = {}
    for arm in DIRS:
        per_dso = rec[arm]['cb']['flexibility_cost_eur']['per_dso']
        for n in ADNS:
            s = sum(b2c[n][f'{arm}|{y}|{d}']['hourly_active_part_eur_per_day'] * b2c[n][f'{arm}|{y}|{d}']['admm_block_weight']
                    for y in YEARS_ALL for d in DAYS)
            b2d[f'{arm}|{n}'] = {'hourly_active_weighted_eur': s, 'record_per_dso_flex_p_down_eur': per_dso[n]['flex_p_down'],
                                 'record_per_dso_flex_q_down_eur': per_dso[n]['flex_q_down'],
                                 'abs_diff_eur': abs(s - per_dso[n]['flex_p_down']),
                                 'rel_diff': abs(s - per_dso[n]['flex_p_down']) / abs(per_dso[n]['flex_p_down'])}
    checks.add('b2', 'B2d (reported) per ADN and run: sum over the 12 blocks of w x sum_h m c_flex[h] p_down (the '
                     'plotted quantity, priced) against s56_cost_breakdown flexibility_cost_eur/per_dso/<n>/flex_p_down',
               True, {'worst_rel': max(v['rel_diff'] for v in b2d.values()),
                      'worst_abs_eur': max(v['abs_diff_eur'] for v in b2d.values()), 'per_adn_run': b2d})
    # B2e (reported) reactive materiality per ADN, plotted year (and the 2030 year, reported)
    b2e = {}
    for n in ADNS:
        for y in (YEAR_PLOT, YEAR_REPORT):
            qd = sum(react[n][f'{arm}|{y}|{d}']['q_down_mvarh'] for arm in DIRS for d in DAYS)
            pd = sum(react[n][f'{arm}|{y}|{d}']['p_down_mwh'] for arm in DIRS for d in DAYS)
            qu = sum(react[n][f'{arm}|{y}|{d}']['q_up_mvarh'] for arm in DIRS for d in DAYS)
            share = qd / pd if pd else None
            b2e[f'{n}|{y}'] = {'q_down_mvarh': qd, 'p_down_mwh': pd, 'q_up_mvarh': qu, 'share_q_down_over_p_down': share,
                               'material': share is not None and share >= REACTIVE_MATERIAL_SHARE}
    any_mat = any(v['material'] for k, v in b2e.items() if k.endswith(YEAR_PLOT))
    checks.add('b2', f'B2e (reported) reactive materiality per ADN: downward reactive / downward active quantity over the '
                     f'plotted blocks (2035, both runs) = '
                     + ', '.join(f'ADN {n} {b2e[f"{n}|{YEAR_PLOT}"]["share_q_down_over_p_down"]:.3g}' for n in ADNS)
                     + f' (material iff >= {REACTIVE_MATERIAL_SHARE}); ' + ('MATERIAL' if any_mat else
                                                                            'not material -> not drawn'),
               True, {'per_adn_year': b2e, 'per_block': react,
                      'record_reactive_down_eur': {arm: rec[arm]['cb']['flexibility_cost_eur']['reactive_down_eur']
                                                   for arm in DIRS}})
    # plotted totals (2035) and the reported 2030 / 2025 daily energies
    tot = {}
    daily = {}
    for y in YEARS_ALL:
        for d in DAYS:
            for arm in DIRS:
                tot[(arm, y, d)] = [sum(hourly[(arm, n, y, d)]['p_down'][h] for n in ADNS) for h in range(24)]
            per = {n: sum(hourly[('x0', n, y, d)]['p_down']) - sum(hourly[('plan', n, y, d)]['p_down']) for n in ADNS}
            disp_tot = [a - b for a, b in zip(tot[('x0', y, d)], tot[('plan', y, d)])]
            daily[f'{y}|{d}'] = {'year': y, 'day': d,
                                 'displaced_mwh_per_adn': per, 'displaced_mwh_total': sum(disp_tot),
                                 'total_minus_sum_of_adns_mwh': sum(disp_tot) - sum(per.values()),
                                 'p_down_no_storage_mwh_total': sum(tot[('x0', y, d)]),
                                 'p_down_with_unit_mwh_total': sum(tot[('plan', y, d)]),
                                 'peak_hourly_displaced_mw': max(disp_tot), 'min_hourly_displaced_mw': min(disp_tot)}
    down = {(arm, d): tot[(arm, YEAR_PLOT, d)] for arm in DIRS for d in DAYS}
    disp = {d: [a - b for a, b in zip(down[('x0', d)], down[('plan', d)])] for d in DAYS}
    # B2v: ADN 5 / 2035 equals v2's CSV exactly
    with open(os.path.join(REPO, V2_B2_CSV), encoding='utf-8', newline='') as h:
        v2rows = list(csv.DictReader(h))
    mism = []
    for r in v2rows:
        d, hh = r['day'], int(r['hour_period']) - 1
        for col, arm in (('p_down_no_storage_mw', 'x0'), ('p_down_with_unit_mw', 'plan')):
            if float(r[col]) != hourly[(arm, '5', YEAR_PLOT, d)]['p_down'][hh]:
                mism.append((d, hh + 1, col))
    checks.add('b2', "B2v ADN 5, 2035: the per-ADN hourly downward series equal v2's fig_b2_displaced_flexibility.csv "
                     "(exact, 96 hours x 2 runs)", len(v2rows) == 96 and not mism,
               {'n_rows_v2_csv': len(v2rows), 'mismatches': mism, 'v2_csv': V2_B2_CSV, 'v2_csv_sha256': sha[V2_B2_CSV]})
    # B2f: plotted values within the declared axis limits
    up_vals = [v for k, s in down.items() for v in s]
    lo_vals = [v for s in disp.values() for v in s]
    ok_f = (UP_LIM[0] <= min(up_vals) and max(up_vals) <= UP_LIM[1] and LOW_LIM[0] <= min(lo_vals)
            and max(lo_vals) <= LOW_LIM[1])
    checks.add('b2', f'B2f plotted values inside the declared axis limits: upper {UP_LIM} MW, lower {LOW_LIM} MW',
               ok_f, {'upper_min': min(up_vals), 'upper_max': max(up_vals), 'lower_min': min(lo_vals),
                      'lower_max': max(lo_vals), 'upper_lim': UP_LIM, 'lower_lim': LOW_LIM})
    xsrc = {arm: os.path.join(DIRS[arm], 'results', 'SRP1_distributed_terminal.xlsx') for arm in DIRS}
    data = {'figure': f'{STEM}_<Season>.pdf (4) and {STEM}_summer_winter.pdf',
            'quantity': 'hourly downward active-power flexibility procured by the DSOs of the three ADNs (nodes 5, 7, 9), '
                        'summed over the ADNs and their 32 loads each; 2035 representative days; MW per hour period '
                        '1..24 (= MWh in that hour); drawn as steps over [h-1, h]',
            'definition': 'p_down[n, h] = sum_loads max(-Pc_flex[load, h], 0); total = sum_n p_down[n, h]; Pc_flex = '
                          '(flex_p_up - flex_p_down) x baseMVA (network.py process_results); displaced = p_down(no '
                          'storage) - p_down(with the selected unit)',
            'sources': {arm: {'path': xsrc[arm], 'sha256': sha[xsrc[arm]],
                              'key_path': "sheet 'Consumption': Operator == 'DSO', ADN Node ID in {5, 7, 9}, Year, Day, "
                                          "Quantity == 'Pc_flex, [MW]' (and 'Qc_flex, [MVAr]'), Market Scenario == "
                                          "'Expected'; columns J..AG = hours 0..23",
                              'price_key_path': "sheet 'MarketData': Year, Day, Quantity == 'Flexibility', Market "
                                                "Scenario == 0; x flex_price_multiplier",
                              'cost_key_path': "multiscenario_terminal.json /blocks/DSO|<n>|<y>|<day>/per_scenario_costs/"
                                               "0_0/cost_flexibility; component_levels_terminal.json /blocks/DSO|<n>|<y>|"
                                               "<day>/weighted/flexibility_cost_internal"}
                        for arm in DIRS},
            'plotted_year': YEAR_PLOT,
            'hourly_total_2035': {d: {'no_storage_p_down_mw': down[('x0', d)], 'with_unit_p_down_mw': down[('plan', d)],
                                      'displaced_mw': disp[d], 'daily_displaced_mwh': sum(disp[d])} for d in DAYS},
            'daily_displaced_mwh': daily,
            'daily_displaced_note': '2035 is drawn (author). 2030 (the unit is installed in 2030) and 2025 (no storage '
                                    'in either run: re-dispatch between the two runs) are reported, not drawn.',
            'flex_price_multiplier_from_records': m}
    return {'down': down, 'disp': disp, 'hourly': hourly, 'daily': daily, 'b2c': b2c}, data


# ------------------------------------------------------------------------------------------------------------- B3 extra
def _k(v):
    return f'{v / 1000:.1f}'


def b3_tables(b3):
    g = b3['grid']
    t = {}
    for q in ('avoided_dn_flexibility_cost_eur', 'avoided_tn_generation_cost_eur'):
        rows = []
        for y in YEARS_ALL:
            vals = [g[(y, d)][q] for d in DAYS]
            rows.append({'period': PERIOD[y], 'cells': vals, 'total': sum(vals)})
        cols = [sum(g[(y, d)][q] for y in YEARS_ALL) for d in DAYS]
        rows.append({'period': 'total', 'cells': cols, 'total': sum(cols)})
        t[q] = {'columns': list(DAYS), 'rows': rows}
    rows = []
    for y in YEARS_ALL:
        vals = [sum(g[(y, d)][f'avoided_dn{n}_flexibility_cost_eur'] for d in DAYS) for n in ADNS]
        rows.append({'period': PERIOD[y], 'cells': vals, 'total': sum(vals)})
    cols = [sum(g[(y, d)][f'avoided_dn{n}_flexibility_cost_eur'] for y in YEARS_ALL for d in DAYS) for n in ADNS]
    rows.append({'period': 'total', 'cells': cols, 'total': sum(cols)})
    t['by_network'] = {'columns': [f'DN {n}' for n in ADNS], 'rows': rows}
    return t


def b3_extra(rec, b3, tabs, checks):
    g = b3['grid']
    # B3e per-network split
    split = {n: sum(g[(y, d)][f'avoided_dn{n}_flexibility_cost_eur'] for y in YEARS_ALL for d in DAYS) for n in ADNS}
    s = sum(split.values())
    per_dso = {n: {arm: rec[arm]['cb']['flexibility_cost_eur']['per_dso'][n] for arm in DIRS} for n in ADNS}
    rb = {n: {'component_levels_split_eur': split[n],
              'per_dso_readback_x0_minus_plan_eur': (per_dso[n]['x0']['flex_p_down'] + per_dso[n]['x0']['flex_q_down'])
              - (per_dso[n]['plan']['flex_p_down'] + per_dso[n]['plan']['flex_q_down'])} for n in ADNS}
    for n in ADNS:
        rb[n]['abs_diff_eur'] = abs(rb[n]['component_levels_split_eur'] - rb[n]['per_dso_readback_x0_minus_plan_eur'])
    ok_e = round(s, 2) == EXPECT_DFLEX and abs(s - b3['totals']['dflex']['sum_of_table_cells_eur']) < 1e-6 \
        and abs(tabs['by_network']['rows'][-1]['total'] - s) < 1e-9
    checks.add('b3', f'B3e per-network split (DN 5 / 7 / 9, all periods and seasons) sums to {EXPECT_DFLEX:,.2f} EUR to '
                     f'the cent; each network against the records\' per_dso readback (reported)', ok_e,
               {'split_eur': split, 'sum_eur': s, 'sum_cents': round(s, 2), 'readback': rb,
                'worst_readback_abs_diff_eur': max(v['abs_diff_eur'] for v in rb.values())})
    ok_c = (round(b3['totals']['dflex']['sum_of_table_cells_eur'], 2) == EXPECT_DFLEX
            and round(b3['totals']['dgen']['sum_of_table_cells_eur'], 2) == EXPECT_DGEN)
    checks.add('b3', f'B3s table sums == {EXPECT_DFLEX:,.2f} (DN flexibility) and {EXPECT_DGEN:,.2f} (TN generation) EUR '
                     f'to the cent', ok_c, {q: b3['totals'][q]['sum_of_table_cells_eur'] for q in ('dflex', 'dgen')})
    # B3f (reported) displayed cells against displayed totals
    disp_mm = []
    for name, tb in tabs.items():
        for r in tb['rows']:
            rs = round(sum(float(_k(v)) for v in r['cells']), 1)
            if rs != float(_k(r['total'])):
                disp_mm.append({'table': name, 'row': r['period'], 'sum_of_displayed_cells': rs,
                                'displayed_total': float(_k(r['total']))})
        for j, c in enumerate(tb['columns'] + ['total']):
            col = [r['cells'][j] if j < len(tb['columns']) else r['total'] for r in tb['rows'][:-1]]
            last = tb['rows'][-1]['cells'][j] if j < len(tb['columns']) else tb['rows'][-1]['total']
            cs = round(sum(float(_k(v)) for v in col), 1)
            if cs != float(_k(last)):
                disp_mm.append({'table': name, 'column': c, 'sum_of_displayed_cells': cs,
                                'displayed_total': float(_k(last))})
    checks.add('b3', f'B3f (reported) displayed 0.1 kEUR cells against displayed totals: {len(disp_mm)} rows/columns '
                     f'differ by rounding', True, {'mismatches': disp_mm})
    # B3g net saving
    cb = {arm: rec[arm]['cb'] for arm in DIRS}
    F = {arm: cb[arm]['total_planning_cost_eur'] for arm in DIRS}
    net = F['x0'] - F['plan']
    dgross = cb['x0']['gross_operational_cost_eur'] - cb['plan']['gross_operational_cost_eur']
    I, TV = cb['plan']['investment_cost_eur'], cb['plan']['terminal_value_credit_eur']
    other = dgross - b3['totals']['dflex']['sum_of_table_cells_eur'] - b3['totals']['dgen']['sum_of_table_cells_eur']
    cl = {arm: rec[arm]['cl']['totals_weighted'] for arm in DIRS}
    comp_diff = {k: cl['x0'][k] - cl['plan'][k] for k in cl['x0'] if isinstance(cl['x0'][k], (int, float))}
    ok_g = round(net, 2) == EXPECT_NET_SAVING and abs(net - (dgross - I + TV)) <= 1e-6 \
        and cb['x0']['investment_cost_eur'] == 0.0 and cb['x0']['terminal_value_credit_eur'] == 0.0
    netd = {'net_saving_F0_minus_Fx_eur': net, 'net_saving_cents': round(net, 2), 'F0_eur': F['x0'], 'Fx_eur': F['plan'],
            'avoided_gross_operational_cost_eur': dgross, 'investment_cost_eur': I, 'terminal_value_credit_eur': TV,
            'identity_abs_eur': abs(net - (dgross - I + TV)),
            'avoided_dn_flexibility_eur': b3['totals']['dflex']['sum_of_table_cells_eur'],
            'avoided_tn_generation_eur': b3['totals']['dgen']['sum_of_table_cells_eur'],
            'other_gross_components_eur': other, 'totals_weighted_x0_minus_plan_all_components': comp_diff,
            'convention': 'F = I + gross - TV (objective convention (i)); net saving = F(0) - F(x) = avoided gross '
                          'operational cost - I + TV; EUR of total discounted planning cost (2 %)'}
    checks.add('b3', f'B3g net saving F(0) - F(x) == {EXPECT_NET_SAVING:,.2f} EUR to the cent and == avoided gross - I + TV '
                     f'(1e-6); x0 has I = TV = 0', ok_g, netd)
    return {'split': split, 'net': netd, 'display_mismatches': disp_mm}


# ------------------------------------------------------------------------------------------------------------- drawing
def _b2_panels(ax_f, ax_d, day, b2, fs, ylabels=True, xlabels=True):
    ax_f.grid(True)
    ax_d.grid(True)
    V2._steps(ax_f, b2['down'][('x0', day)], color=C_X0, lw=1.4, zorder=3)
    V2._steps(ax_f, b2['down'][('plan', day)], color=C_UNIT, lw=0.8, zorder=4)
    V2._steps(ax_d, b2['disp'][day], color=C_UNIT, lw=1.0, zorder=3)
    ax_d.axhline(0.0, color='#555555', lw=0.5, zorder=2)
    ax_f.set_ylim(*UP_LIM)
    ax_f.yaxis.set_major_locator(FixedLocator(list(UP_TICKS)))
    ax_f.yaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f'{int(round(v))}'))
    ax_d.set_ylim(*LOW_LIM)
    ax_d.yaxis.set_major_locator(FixedLocator(list(LOW_TICKS)))
    ax_d.yaxis.set_major_formatter(V2._num('.0f'))
    for ax in (ax_f, ax_d):
        ax.tick_params(labelsize=fs['tick'])
    V2._hour_axis(ax_f, False, fs)
    V2._hour_axis(ax_d, xlabels, fs)
    if ylabels:
        ax_f.set_ylabel('Flexibility (MW)', labelpad=3.0, fontsize=fs['label'])
        ax_d.set_ylabel('Displaced (MW)', labelpad=3.0, fontsize=fs['label'])
    else:
        ax_f.tick_params(labelleft=False)
        ax_d.tick_params(labelleft=False)


def _b2_handles():
    return [Line2D([], [], color=C_X0, lw=1.4, label='No storage'),
            Line2D([], [], color=C_UNIT, lw=0.8, label='With the selected unit')]


def draw_seasonal(day, payload):
    page = (V2.SEAS_W, V2.SEAS_H)
    fig = plt.figure(figsize=(V2.SEAS_W * FSP.PT, V2.SEAS_H * FSP.PT))
    ax_lo = V2._add(fig, (V2.AX_X, V2.LOW_Y, V2.AX_W, V2.LOW_H), page)
    ax_up = V2._add(fig, (V2.AX_X, V2.LOW_Y + V2.LOW_H + V2.GAP, V2.AX_W, V2.UP_H), page)
    fs = V2._fs('seasonal')
    _b2_panels(ax_up, ax_lo, day, payload, fs)
    fig.align_ylabels([ax_up, ax_lo])
    ax_up.legend(handles=_b2_handles(), loc='lower left', bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0,
                 fontsize=fs['legend'], handlelength=1.8, handletextpad=0.5, labelspacing=0.2)
    return fig


def draw_summer_winter(payload):
    page = (V2.SW_W, V2.SW_H)
    fig = plt.figure(figsize=(V2.SW_W * FSP.PT, V2.SW_H * FSP.PT))
    fs = V2._fs('soh')
    axes = []
    for i, day in enumerate(('Summer', 'Winter')):
        x = V2.AX_X + i * (V2.SW_COLW + V2.SW_COLGAP)
        ax_lo = V2._add(fig, (x, V2.LOW_Y, V2.SW_COLW, V2.LOW_H), page)
        ax_up = V2._add(fig, (x, V2.LOW_Y + V2.LOW_H + V2.GAP, V2.SW_COLW, V2.UP_H), page)
        _b2_panels(ax_up, ax_lo, day, payload, fs, ylabels=(i == 0))
        ax_up.set_title(day, loc='left', fontsize=fs['label'], pad=2.0)
        axes.append((ax_up, ax_lo))
    fig.align_ylabels([axes[0][0], axes[0][1]])
    top = (V2.LOW_Y + V2.LOW_H + V2.GAP + V2.UP_H + V2.SW_TITLE) / V2.SW_H
    fig.legend(handles=_b2_handles(), loc='lower left', bbox_to_anchor=(V2.AX_X / V2.SW_W, top), borderaxespad=0.0,
               ncol=3, fontsize=fs['legend'], handlelength=1.8, handletextpad=0.5, columnspacing=1.2, frameon=False)
    return fig


def _pdf_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', metadata=PDF_META)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------------------- captions
def _md_num(v):
    return _k(v).replace('-', '−')


def _tex_num(v):
    s = _k(v)
    return f'$-${s[1:]}' if s.startswith('-') else s


def caption_texts(b1, b2, extra):
    dd = {d: b2['daily'][f'{YEAR_PLOT}|{d}'] for d in DAYS}
    net = extra['net']
    cap = {
        'B1': ['Operation of the selected unit (1 MVA / 4 MWh at node 5, installed in 2030) on the representative days '
               'of 2030 and 2035: stored energy (top) and net active power (bottom, positive = charging), '
               'expected-profile evaluation at the base flexibility prices (1×) after 300 coordination cycles.',
               f'Dashed lines: 10 % and 90 % of the available energy, {b1["e_av"]["2030"]:.3f} MWh (2030) and '
               f'{b1["e_av"]["2035"]:.3f} MWh (2035), at the state of health reached at the end of each planning '
               'period; each day starts and ends at 50 % of the available energy.'],
        'B2': ['Downward active-power flexibility procured hourly in the three active distribution networks (nodes 5, 7 '
               'and 9, summed) on the representative days of 2035, without storage and with the selected unit (top), '
               'and the flexibility displaced by the unit (bottom).',
               'Expected-profile evaluations at the base flexibility prices (1×) after 300 coordination cycles; the unit '
               'displaces ' + ', '.join(f'{dd[d]["displaced_mwh_total"]:.2f}' for d in DAYS[:3])
               + f' and {dd[DAYS[3]]["displaced_mwh_total"]:.2f} MWh of downward flexibility on the spring, summer, '
               'autumn and winter days.'],
        'B3': ['Avoided distribution-network (DN) flexibility cost and avoided transmission-network (TN) generation cost '
               'of the selected plan relative to no storage, by planning period and representative season, and the '
               'avoided DN flexibility cost by network (k€, discounted at 2 %).',
               'Expected-profile evaluations at the base flexibility prices (1×) after 300 coordination cycles; with the '
               f'other operating terms the avoided operating cost is {net["avoided_gross_operational_cost_eur"] / 1000:,.1f} k€, '
               f'and after the investment cost ({net["investment_cost_eur"] / 1000:.1f} k€) and the terminal value '
               f'({net["terminal_value_credit_eur"] / 1000:.1f} k€) the net saving F(0) − F(x) is '
               f'{net["net_saving_F0_minus_Fx_eur"] / 1000:.1f} k€. '
               f'Cells sum to the totals; individual cells are not separately resolved (R = {R_KEUR} k€).']}
    return cap


def check_wording(cap, checks):
    det = {}
    ok = True
    for item, lines in cap.items():
        txt = ' '.join(lines)
        bad = [t for t in RETIRED_TERMS if t.lower() in txt.lower()]
        missing = [t for t in NEW_TERMS[item] if t not in txt]
        det[item] = {'retired_terms_found': bad, 'new_terms_missing': missing, 'n_lines': len(lines)}
        ok &= not bad and not missing and len(lines) == 2
    checks.add('w', 'W1 caption wording: two lines per item; contains "base flexibility prices", "300 coordination '
                    'cycles", "planning period" (B1, B3), "net saving" (B3); none of "reference flexibility price", '
                    '"block", "K = 300"', ok, det)
    return ok


def _footnote(b3):
    g = b3['grid']
    dn = sum(g[('2025', d)]['avoided_dn_flexibility_cost_eur'] for d in DAYS)
    tn = sum(g[('2025', d)]['avoided_tn_generation_cost_eur'] for d in DAYS)
    return dn, tn, dn + tn


def tables_md(tabs, b3, extra):
    dn, tn, net = _footnote(b3)
    note = f'Cells sum to the totals; individual cells are not separately resolved (R = {R_KEUR} k€).'
    foot = (f'a) 2025–2029: re-dispatch differences between the two runs before the unit is installed (2030); net value '
            f'(DN flexibility {_md_num(dn)} k€ + TN generation {_md_num(tn)} k€) = '
            f'{format(net, ",.0f").replace("-", chr(0x2212))} €.')
    out = []
    titles = {'avoided_dn_flexibility_cost_eur': 'Table S-B3a. Avoided DN flexibility cost (k€, discounted), by planning '
                                                 'period and representative season',
              'avoided_tn_generation_cost_eur': 'Table S-B3b. Avoided TN generation cost (k€, discounted), by planning '
                                                'period and representative season',
              'by_network': 'Table S-B3c. Avoided DN flexibility cost by network (k€, discounted), by planning period'}
    for name in ('avoided_dn_flexibility_cost_eur', 'avoided_tn_generation_cost_eur', 'by_network'):
        tb = tabs[name]
        out += [f'**{titles[name]}**', '', '| planning period | ' + ' | '.join(tb['columns']) + ' | total |',
                '|---' + '|---:' * (len(tb['columns']) + 1) + '|']
        for r in tb['rows']:
            lab = r['period'].replace('-', '–') + (' a)' if r['period'] == PERIOD['2025'] else '')
            if r['period'] == 'total':
                lab = '**total**'
            out.append(f'| {lab} | ' + ' | '.join(_md_num(v) for v in r['cells']) + f' | {_md_num(r["total"])} |')
        out += ['', note, '', foot, '']
    return '\n'.join(out), foot, note


def tables_tex(tabs, b3):
    dn, tn, net = _footnote(b3)
    netf = f'{net:,.0f}'.replace(',', '\\,')
    netf = f'$-${netf[1:]}' if netf.startswith('-') else netf
    labels = {'avoided_dn_flexibility_cost_eur': ('tab:supp_b3_dn_flexibility',
                                                  'Avoided DN flexibility cost of the selected plan relative to no '
                                                  'storage, by planning period and representative season (k\\euro{}, '
                                                  'discounted).'),
              'avoided_tn_generation_cost_eur': ('tab:supp_b3_tn_generation',
                                                 'Avoided TN generation cost of the selected plan relative to no storage, '
                                                 'by planning period and representative season (k\\euro{}, discounted).'),
              'by_network': ('tab:supp_b3_dn_by_network',
                             'Avoided DN flexibility cost of the selected plan relative to no storage, by planning '
                             'period and distribution network (k\\euro{}, discounted).')}
    out = ['% generated by p515_s56_ms_figures_v3.py; needs \\usepackage{booktabs} and \\usepackage{eurosym}']
    for name in ('avoided_dn_flexibility_cost_eur', 'avoided_tn_generation_cost_eur', 'by_network'):
        tb = tabs[name]
        lab, cap = labels[name]
        out += ['\\begin{table}[t]', '\\centering',
                f'\\caption{{{cap} Cells sum to the totals; individual cells are not separately resolved '
                f'($R = 10$~k\\euro{{}}).}}', f'\\label{{{lab}}}',
                '\\begin{tabular}{l' + 'r' * (len(tb['columns']) + 1) + '}', '\\toprule',
                'Planning period & ' + ' & '.join(tb['columns']) + ' & Total \\\\', '\\midrule']
        for r in tb['rows']:
            if r['period'] == 'total':
                out.append('\\midrule')
                lab_r = 'Total'
            else:
                lab_r = r['period'].replace('-', '--') + ('\\textsuperscript{a}' if r['period'] == PERIOD['2025'] else '')
            out.append(f'{lab_r} & ' + ' & '.join(_tex_num(v) for v in r['cells']) + f' & {_tex_num(r["total"])} \\\\')
        out += ['\\bottomrule', '\\end{tabular}', '',
                '\\smallskip\\footnotesize\\textsuperscript{a}Re-dispatch differences between the two runs before the '
                f'unit is installed (2030); net value (DN flexibility {_tex_num(dn)} k\\euro{{}} $+$ TN generation '
                f'{_tex_num(tn)} k\\euro{{}}) $=$ {netf}~\\euro{{}}.', '\\end{table}', '']
    return '\n'.join(out)


def captions_md(ident, cap, b2, b3, tabs, extra, written, script_sha, head, v2_b1):
    md_tabs, foot, note = tables_md(tabs, b3, extra)
    dly = b2['daily']
    lines = ['# Supplement material (author decisions of 2026-12-12): B1, B2 (three-ADN total) and B3 captions and tables',
             '', f'Generated by `p515_s56_ms_figures_v3.py` (sha256 `{script_sha}`), run at git HEAD `{head}`. The script '
             'is uncommitted at run time: its commit hash is the commit that adds it (to be recorded by the Planner).', '',
             'Price labels: the paper labels the flexibility price levels 0.5×, 0.75×, 1×, 1.5× (record labels '
             'flex_price_multiplier 1.0, 1.5, 2.0, 3.0). Both records below carry 2.0 = the base flexibility prices (1×).',
             '', f'- selected plan n5_y2030_p1_e4: `{ident["plan"]["eval_key"]}` ({P_DIR})',
             f'- no storage x0: `{ident["x0"]["eval_key"]}` ({X_DIR})', '',
             'Objective convention: F = I + gross − TV, € of total discounted planning cost (2 %); weight of a planning '
             'period\'s representative day = years × days / 1.02^(y − 2025); avoided = x0 − plan; net saving = F(0) − F(x).',
             '', '## B1 — operation of the selected unit (figure unchanged from v2)', '', cap['B1'][0], cap['B1'][1], '',
             'Files (v2, not redrawn; sha256 verified against `ms_figures_v2/manifest_sha256.json`): '
             + ', '.join(f'`{V2_OUT}/{n}` ({s[:16]})' for n, s in v2_b1.items()), '',
             '## B2 — displaced flexibility, three ADNs (supplement)', '', cap['B2'][0], cap['B2'][1], '',
             'Daily displaced downward energy (MWh) by ADN — reported values (rounding 0.01 MWh):', '',
             '| year | day | ADN 5 | ADN 7 | ADN 9 | total |', '|---|---|---:|---:|---:|---:|']
    for y in (YEAR_REPORT, YEAR_PLOT):
        for d in DAYS:
            v = dly[f'{y}|{d}']
            lines.append(f'| {y} | {d} | ' + ' | '.join(f'{v["displaced_mwh_per_adn"][n]:.2f}' for n in ADNS)
                         + f' | {v["displaced_mwh_total"]:.2f} |')
    lines += ['', f'2035 is drawn (author); 2030 is reported only. Files: '
              + ', '.join(f'`{n}`' for n in written), '',
              '## B3 — where the savings arise (supplement tables)', '', cap['B3'][0], cap['B3'][1], '',
              md_tabs, '', 'Totals to the cent: DN flexibility '
              f'{b3["totals"]["dflex"]["sum_cents"]:,.2f} €; TN generation {b3["totals"]["dgen"]["sum_cents"]:,.2f} €; '
              'per-network split '
              + ' + '.join(f'{extra["split"][n]:,.2f}' for n in ADNS)
              + f' = {sum(extra["split"].values()):,.2f} €. Net saving F(0) − F(x) = '
              f'{extra["net"]["net_saving_cents"]:,.2f} €.', '']
    if extra['display_mismatches']:
        lines += ['Worker remark (not caption text): the cells are rounded independently, so the displayed cells of '
                  'these rows/columns do not add up to the displayed total: '
                  + '; '.join(f'{m["table"]} {m.get("row", m.get("column"))}: {m["sum_of_displayed_cells"]:.1f} vs '
                              f'{m["displayed_total"]:.1f}' for m in extra['display_mismatches'])
                  + '. "Cells sum to the totals" holds for the unrounded values.', '']
    lines += ['**Selected unit, per planning period** (as v2)', '', '| planning period | EFC/day | AE (end) | SoH (end) |',
              '|---|---:|---:|---:|']
    for u in b3['unit']:
        lines.append(f'| {u["period"].replace("-", "–")} | {u["efc_per_day"]:.4f} | {u["available_energy_fraction"]:.4f}'
                     f' | {u["soh_end_of_block"]:.4f} |')
    lines += ['', '### LaTeX (supplement tables S-B3a–c)', '', '```latex', tables_tex(tabs, b3), '```', '',
              'Files: `table_b3_dn_flexibility.csv`, `table_b3_tn_generation.csv`, `table_b3_dn_by_network.csv`, '
              '`table_b3_cells.csv` (period × season × network), `table_b3_unit.csv`.', '']
    return '\n'.join(lines) + '\n'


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
        print(f'refused: output dir {out} exists (v3 creates it; never re-run onto an existing output)', file=sys.stderr)
        return 1
    os.mkdir(out)   # raises if created concurrently
    lock = os.path.join(out, '.run.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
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
                  'imported_modules': {p: {'sha256': _sha(p), 'tracked_in_git': _tracked(p)}
                                       for p in (V2_SCRIPT, 'manuscript_review/fig_storage_profiles.py',
                                                 'p513_solve_profile_guard.py', 'gate_result_io.py', 'definitions.py')},
                  'script': {'path': os.path.basename(__file__), 'sha256': script_sha,
                             'tracked_in_git': _tracked(os.path.basename(__file__))}}
        V2._write_x(out, OUT_MAN_IN, GRIO.dumps(man_in, indent=1, sort_keys=True, default=GRIO.json_default_item) + '\n')
        if not ok_src:
            print('refused: a source is missing or differs from a manifest listing', file=sys.stderr)
            return 1

        checks = V2.Checks()
        rec = V2.load_all()
        ident, case, _ok_id = V2.check_identity(rec, checks)
        b1, _data_b1 = V2.build_b1(rec, case, sha, checks)     # caption numbers (E_av) and B1 checks; not redrawn
        b2, data_b2 = build_b2_total(rec, sha, checks)
        b3, data_b3 = V2.build_b3(rec, case, sha, checks)
        tabs = b3_tables(b3)
        extra = b3_extra(rec, b3, tabs, checks)
        cap = caption_texts(b1, b2, extra)
        check_wording(cap, checks)
        id_fail = bool(checks.failed('id'))

        figs = []
        if not id_fail and not checks.failed('b2'):
            figs += [(f'{STEM}_{d}', 0.48, lambda d=d: draw_seasonal(d, b2)) for d in DAYS]
            figs.append((f'{STEM}_summer_winter', 1.00, lambda: draw_summer_winter(b2)))
        written, determinism, previews = {}, {}, {}
        for name, frac, maker in figs:
            f1 = maker()
            clip = FSP.clipped_text(f1)
            p1 = _pdf_bytes(f1)
            png = V2._png_bytes(f1, frac)
            plt.close(f1)
            f2 = maker()
            p2 = _pdf_bytes(f2)
            plt.close(f2)
            s1, s2 = hashlib.sha256(p1).hexdigest(), hashlib.sha256(p2).hexdigest()
            determinism[name] = {'sha256_first': s1, 'sha256_second': s2, 'equal': s1 == s2, 'clipped': clip}
            checks.add('b2', f'{name}: deterministic PDF (drawn twice, equal sha256) and no clipped text',
                       s1 == s2 and not clip, determinism[name])
            if s1 == s2 and not clip:
                V2._write_x(out, f'{name}.pdf', p1, mode='b')
                V2._write_x(out, f'preview_{name}_{frac:.2f}textwidth.png', png, mode='b')
                previews[name] = png
                written[f'{name}.pdf'] = s1
                _log(f'wrote {name}.pdf {s1[:16]}')
        names = [f'{STEM}_{d}' for d in DAYS]
        if all(n in previews for n in names):
            V2._compose([previews[n] for n in names], out, f'preview_{STEM}_four_seasons_0.48textwidth.png')

        csvs = []
        if not id_fail and not checks.failed('b2'):
            rows = []
            for d in DAYS:
                for h in range(24):
                    r = {'year': YEAR_PLOT, 'day': d, 'hour_period': h + 1,
                         'p_down_no_storage_total_mw': b2['down'][('x0', d)][h],
                         'p_down_with_unit_total_mw': b2['down'][('plan', d)][h], 'displaced_total_mw': b2['disp'][d][h]}
                    for n in ADNS:
                        r[f'p_down_no_storage_adn{n}_mw'] = b2['hourly'][('x0', n, YEAR_PLOT, d)]['p_down'][h]
                        r[f'p_down_with_unit_adn{n}_mw'] = b2['hourly'][('plan', n, YEAR_PLOT, d)]['p_down'][h]
                    rows.append(r)
            csvs.append(V2._write_csv(out, f'{STEM}.csv', list(rows[0].keys()), rows))
            rows = []
            for (arm, n, y, d), v in b2['hourly'].items():
                for h in range(24):
                    rows.append({'run': arm, 'adn_node': n, 'year': y, 'day': d, 'hour_period': h + 1,
                                 'p_down_mw': v['p_down'][h], 'p_up_mw': v['p_up'][h], 'q_down_mvar': v['q_down'][h],
                                 'q_up_mvar': v['q_up'][h], 'c_flex_eur_per_mwh_applied': v['c_flex'][h]})
            csvs.append(V2._write_csv(out, 'fig_b2_per_adn_hourly.csv', list(rows[0].keys()), rows))
            rows = []
            for k, v in b2['daily'].items():
                r = {'year': v['year'], 'day': v['day']}
                for n in ADNS:
                    r[f'displaced_adn{n}_mwh'] = v['displaced_mwh_per_adn'][n]
                r['displaced_total_mwh'] = v['displaced_mwh_total']
                r['peak_hourly_displaced_total_mw'] = v['peak_hourly_displaced_mw']
                r['drawn'] = v['year'] == YEAR_PLOT
                rows.append(r)
            csvs.append(V2._write_csv(out, 'fig_b2_daily_displaced.csv', list(rows[0].keys()), rows))
            rows = []
            for n in ADNS:
                for k, v in b2['b2c'][n].items():
                    arm, y, d = k.split('|')
                    rows.append({'run': arm, 'adn_node': n, 'year': y, 'day': d, **v})
            csvs.append(V2._write_csv(out, 'fig_b2_block_flex_costs.csv', list(rows[0].keys()), rows))
        if not id_fail and not checks.failed('b3'):
            for name, fn in (('avoided_dn_flexibility_cost_eur', 'table_b3_dn_flexibility.csv'),
                             ('avoided_tn_generation_cost_eur', 'table_b3_tn_generation.csv'),
                             ('by_network', 'table_b3_dn_by_network.csv')):
                tb = tabs[name]
                rows = []
                for r in tb['rows']:
                    d = {'planning_period': r['period']}
                    for c, v in zip(tb['columns'], r['cells']):
                        d[f'{c.replace(" ", "")}_eur'] = v
                    d['total_eur'] = r['total']
                    rows.append(d)
                csvs.append(V2._write_csv(out, fn, list(rows[0].keys()), rows))
            csvs.append(V2._write_csv(out, 'table_b3_cells.csv', list(b3['rows'][0].keys()), b3['rows']))
            ucols = [k for k in b3['unit'][0].keys() if k != 'source']
            csvs.append(V2._write_csv(out, 'table_b3_unit.csv', ucols, b3['unit']))
        n_expected_csv = 9
        v2_b1 = {n: sha[os.path.join(V2_OUT, n)] for n in V2_B1_PDFS}
        all_items_ok = not any(checks.failed(i) for i in ('id', 'b1', 'b2', 'b3', 'w'))
        if all_items_ok:
            V2._write_x(out, OUT_CAPTIONS, captions_md(ident, cap, b2, b3, tabs, extra, sorted(written), script_sha, head,
                                                       v2_b1))
        rec_out = {'schema': 'p515_s56_ms_figures_v3', 'task': 'P5.15 S56 supplement material (author decisions of '
                   '2026-12-12): B2 three-ADN total, B3 supplement tables, B1/B2/B3 captions in the manuscript wording',
                   'started_utc': started, 'finished_utc': _utc(), 'git_head': head, 'interpreter': sys.executable,
                   'script_sha256': script_sha, 'instance': ident,
                   'price_label_note': 'records carry flex_price_multiplier 2.0 (old 2x label) = paper 1x (base '
                                       'flexibility prices); levels 0.5x / 0.75x / 1x / 1.5x = records 1.0 / 1.5 / 2.0 / 3.0',
                   'objective_convention': data_b3['objective_convention'],
                   'captions': cap,
                   'figure_b1': {'redrawn': False, 'files_v2': {os.path.join(V2_OUT, n): s for n, s in v2_b1.items()},
                                 'e_av_mwh': b1['e_av'],
                                 'e_av_key_path': '/storage_per_node/5/published_available_capacity_terminal/<y>/'
                                                  'e_available (evaluation_record.json of the plan)'},
                   'figure_b2': data_b2, 'table_b3': data_b3,
                   'table_b3_supplement': {'tables': tabs, 'per_network_split_eur': extra['split'],
                                           'footnote_2025_2029': dict(zip(('dn_eur', 'tn_eur', 'net_eur'), _footnote(b3))),
                                           'display_rounding_mismatches': extra['display_mismatches'],
                                           'net_saving': extra['net']},
                   'layout': {'b2': 'v2 layout: two stacked panels sharing the hour axis; upper = downward flexibility '
                                    'summed over ADNs 5, 7, 9, no storage (grey, 1.4 pt) and with the unit (orange, 0.8 '
                                    'pt, on top); lower = displaced total (steps); common y-limits over the four seasons '
                                    f'(upper {UP_LIM} MW, lower {LOW_LIM} MW); 2035 drawn, 2030 reported only',
                              'geometry_pt': {'seasonal_page': [V2.SEAS_W, V2.SEAS_H],
                                              'summer_winter_page': [V2.SW_W, V2.SW_H]}},
                   'checks': checks.items, 'n_checks': len(checks.items),
                   'n_failed': sum(not c['ok'] for c in checks.items),
                   'determinism': determinism, 'written_pdfs': written, 'csvs': csvs,
                   'guards': {'solve_guard_counts': dict(GUARD.counts), 'solve_guard_verify': GUARD.verify(0),
                              'v2_solve_guard_counts': dict(V2.GUARD.counts), 'v2_solve_guard_verify': V2.GUARD.verify(0),
                              'pickle_counts': dict(PICKLE_COUNTS), 'build_counts': dict(BUILD_COUNTS),
                              'v2_pickle_counts': dict(V2.PICKLE_COUNTS), 'v2_build_counts': dict(V2.BUILD_COUNTS)},
                   'style': {'module': 'manuscript_review/fig_storage_profiles.py', 'mode': '--us (implies --v2)'}}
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
        _log(f'checks: {len(checks.items) - rec_out["n_failed"]}/{len(checks.items)} ok; written {len(written)}/5 PDFs, '
             f'{len(csvs)}/{n_expected_csv} CSVs; captions {"written" if all_items_ok else "NOT written"}')
        for c in checks.items:
            if not c['ok']:
                _log(f'FAILED: ({c["item"]}) {c["check"]}')
        if not guards_ok:
            return 1
        return 0 if (rec_out['n_failed'] == 0 and len(written) == 5 and len(csvs) == n_expected_csv
                     and all_items_ok) else 3
    finally:
        os.remove(lock)


if __name__ == '__main__':
    sys.exit(main())
