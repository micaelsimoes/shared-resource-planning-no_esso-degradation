"""P5.15 S56 -- TERMINAL-VALUE REPRICING v2 (ZERO SOLVES; read only on every phase root).

Authority: TASKS.md step 6c, continued after the Advisor review of v1 (a898e759); the Planner's rulings R-a to R-e on
P5_15_S56_TV_REPRICING_REPORT.md. v1 (p515_s56_tv_repricing.py) is IMPORTED, never edited: every v1 function runs as
committed, and its results are checked equal to the committed v1 output before anything is added. Every number in
P5_15_S56_TV_REPRICING_V2_REPORT.md that is not a field copied from a record is defined here.

OBJECTIVE CONVENTION (every EUR figure): F = I(x) + gross_operational_cost - TV credit, EUR of total discounted planning
cost (oracle mapping v2; gross settlement-excluded). F_c^fixed = the v1 fixed-dispatch repricing under convention c.
F_c*(x) = the optimum of I + gross - TV_c over the same feasible set (the TV term enters only the ESSO objective,
shared_energy_storage_data.py ~938-941; the SoH floor makes TV_i >= 0). The recorded (i) run is taken as F_i*(x) (the
local-solution caveat applies to every bound below).

R-a  BOUNDS AND LABELS. Per side x of a comparison, at its read cycle (settled: K; exit: read cycle), with u_i the
     recorded (i) dispatch, TV_i(x) its credit, late(x) = x has a cohort with remaining-life fraction > 0 (2030, 2035):
       (i), (iv), or late(x) false:   F*(x) = F^fixed(x)                                   (point; (iv) = (i) - conv(x))
       (iii), (v), no-TV:             F*(x) in [F_c^fixed(x) - TV_i(x), F_c^fixed(x)]
           (TV_c independent of SoH: F_c* = G* - K_c with G* = min gross; G* <= gross(u_i); G* >= F_i* = gross(u_i)
            - TV_i(u_i) because TV_i >= 0. So 0 <= F_c^fixed - F_c* <= TV_i(x; u_i).)
       (ii):                          F*(x) in [F_iii^fixed(x) - TV_i(x), F_ii^fixed(x)]
           (upper: fixed dispatch is feasible. lower: TV_ii <= TV_iii pointwise, so F_ii* >= F_iii*, and the (iii)
            bound. WORKER DERIVATION, beside the Planner's ruling, which states only the upper bound for (ii).)
     dF bounds of x against ref: [lo_x - hi_ref, hi_x - lo_ref]. Label: 'exact' (both sides points), 'one-sided' (one
     side an interval, e.g. any late plan against x0), 'indicative' (both late: plan against plan; not interpretable
     near a threshold). The class is evaluated at both ends with the phase's own rule (P.classify_exit with e =
     max(e_EV, bar sum), or P.classify_settled); 'robust' iff both ends give the same class.
     (ii) LEVELS are bracketed F_v* <= F_iii* <= F_ii* <= F_i*; its RANKINGS are not (its wear price is higher).
     Decision-level changes (`decision_rankings`): a changed candidate pick is ranked against the recorded pick it
     displaces, a changed ladder best screen plan against the recorded one (kind 'rank': 'robust' iff both ends of
     the bounds give the same sign), every pair of pool members likewise, and the efficiency branch is evaluated
     with the table rows' classes at the lo end and at the hi end of their bounds.
R-b  BARS AND S PER CONVENTION. bar_c = max |F_c(k) - F_c(k-1)| over the bar window ending at the read cycle and S_c =
     max - min of F_c over the last W cycles at K (the mapping's own D.bar_at and window), with F_c(k) = v1's
     Evaluation.pricing(k)['F'][c] at EVERY cycle (the SoH sidecar holds every cycle of every run; v1's G2 is checked at
     every cycle). (i) and (iv): the recorded bars and S (F_iv = F_i - a plan constant); the recomputation of (i) must
     equal the recorded summaries bitwise. e = max(e_EV, bar sum), e_EV the (i)-calibrated constant, unchanged.
     The phases are re-classified (recorded path) and the state machine re-run with the recomputed bars.
R-c  The 2x candidate-2 departure: n9_y2035_p0.25_e1 against n5_y2030_p1_e4, both exit records, under every convention,
     with the R-a bounds: 'cannot displace' iff its class is 'worse' at the favourable end.
R-d  LATE-COHORT CHECK, definition M1 (the Planner's). Per pair (x, x-) at the same price level and depth (settled where
     both exist), x- = x without cohort c (x0 for a single-cohort plan), both read at the terminal cycle (= read cycle):
       Delta_b = weighted gross_b(x-) - weighted gross_b(x), gross_b = sum of GROSS_COMPONENTS (read from
       p515_s46_zero_solve_reports.GROSS_COMPONENTS by ast; = p515_s47's) of component_levels_terminal.json block b.
       GATE (first; STOP on failure): sum over ALL blocks of Delta_b == gross(x-) - gross(x) of the per-cycle records at
       the read cycle, within max(64 u sum|summands|, 1e-6 EUR) (summands: every block component of both runs and the
       two record values). Also per run: sum_b gross_b == recourse_components.gross_operational_cost == the row's.
       M_c = sum of Delta_b over the terminal-year (2035) blocks (TSO and every DSO, all days).
       Annual margin a_c = M_c / (n_T disc_35) (undiscounted, EUR/yr); n_T = years represented by the 2035 block,
       disc_35 = its discount factor (production _get_admm_block_weight / (n_years n_days)).
       V_c (primary) = a_c L_c disc_T: calendar remaining life L_c (production _get_remaining_calendar_life) as one
       block at the credit's terminal discount disc_T = (1+r)^-H, H = sum of represented years. Beside: end-of-year
       V_c^eoy = a_c sum_{j=1..L} (1+r)^-(H+j). Fade: primary flat; beside, L truncated at the year the cohort's SoH
       reaches soh_min at its own last-block fade, production's multiplicative law: rho = (SoH_T / SoH_start)^(1/n_T),
       SoH_start = 1 (installed in T) or SoH(T-1); tau = ln(soh_min / SoH_T) / ln rho (linear tau reported beside).
       Statistic: credit_c / V under each convention; 'carried by salvage' iff credit_c > V (calendar V); flagged when
       > only the truncated V. RESOLUTION: null blocks = the years before the cohort's installation (identical
       subproblems); null residual per null year Y = |sum_{b in Y} Delta_b| scaled by W_T / W_Y (W = sum of block
       weights of the year); n_M = max over Y; on V: n_V = n_M x V / M. |V - credit| < 3 n_V -> indeterminate.
       The sum-of-|Delta_b| variant is reported beside. Multi-cohort: leave-one-out only where x minus c was evaluated;
       otherwise a plan-level aggregate against x minus every late cohort (if evaluated), labelled not attributable,
       valued with the smallest and the largest L of its late cohorts. 1x late plans: exit only -> indicative.
       Bias: the margin is measured on the (i) dispatch (wear priced), so it understates a free-wear margin.
R-e  No-TV bracket against x0: [dF_i, dF_noTV^fixed] (= the R-a no-TV bounds when x0 has no credit).

GUARDS (v1's, installed by importing v1 before any other repository import): SolveProfileGuard(permitted=()) verified
at 0; pickle.load/loads blocked and counted (0). The four phase roots and the v1 output are listed before and after:
unchanged. Writes only --out (a new directory holding only its launch logs). Code imported from this script's directory
(a clean export of HEAD plus this script); every imported repository module equals its HEAD blob (start and end).
Launch (repository root, canonical interpreter, attached, both streams captured; EX = a new scratch directory):
  git archive HEAD | tar -x -C $EX && cp p515_s56_tv_repricing_v2.py $EX/ && \\
  mkdir data/SRP1/Results/P515S56/tv_repricing_v2 && \\
  /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u $EX/p515_s56_tv_repricing_v2.py --data-root $PWD \\
      --out data/SRP1/Results/P515S56/tv_repricing_v2 \\
      > data/SRP1/Results/P515S56/tv_repricing_v2/stdout.log 2> data/SRP1/Results/P515S56/tv_repricing_v2/stderr.log
Exit: 0 written and every check holds; 3 written with a failed check or a failed gate (STOP); 2 refused.
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)
os.environ.setdefault('MPLBACKEND', 'Agg')

import p515_s56_tv_repricing as V1  # noqa: E402  -- installs the guard and the pickle block before any other import

GUARD = V1.GUARD

import argparse  # noqa: E402
import ast  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from fractions import Fraction  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import gate_result_io as GIO  # noqa: E402

D, P = V1.D, V1.P
ck, log, CJ = V1.ck, V1.log, V1.CJ

SCRIPT = os.path.basename(os.path.abspath(__file__))
SCHEMA = 'p515_s56_tv_repricing_v2'
REL = V1.REL
V1_OUT = os.path.join(REL, 'tv_repricing_v1', 'tv_repricing.json')
V1_OUT_SHA = 'e9309dd2'
V1_SCRIPT_SHA = 'e485e8d8'
I, II, III, IV, V5, NOTV = ('i_product', 'ii_min', 'iii_remaining_life', 'iv_product_plus_converter',
                            'v_remaining_life_plus_converter', 'no_tv')
PRICINGS = V1.ALL_PRICINGS
EXACT_CONV = (I, IV)
B_EUR = 1.0e6
CODE_FILES = tuple(V1.CODE_FILES) + ('shared_resources_planning.py', 'p515_s46_zero_solve_reports.py',
                                     'p515_s47_tso_marginal_cost.py', SCRIPT)
RULINGS = {
    'R-a': 'classification of every convention result: (iv) exact; no late cohort on either side exact; against x0 '
           'one-sided [dF - TV_i(x), dF] for (iii)/(v)/no-TV ((ii): upper bound; lower bound a Worker derivation); '
           'plan against plan among late plans indicative [dF - TV_i(x), dF + TV_i(x\')]; (ii) levels bracketed, '
           'rankings not',
    'R-b': 'bars and S per convention recomputed at zero solves; e = max(e_EV, bar sum), e_EV the (i)-calibrated '
           'constant',
    'R-c': 'close the 2x candidate-2 departure at exit depth under every convention',
    'R-d': 'late-cohort check, definition M1, gate first, annualisation from the case file / production code',
    'R-e': 'plan-level no-TV bracket against x0 [dF_i, dF_noTV^fixed]',
}
STATE = {'stop': None}


def _fin(v):
    return V1._fin(v)


def code_provenance():
    out = {}
    for name in CODE_FILES:
        p = os.path.join(CODE_ROOT, name)
        now = V1.sha256_file(p) if os.path.isfile(p) else None
        blob = V1._git_bytes('show', f'HEAD:{name}')
        head = V1.hashlib.sha256(blob).hexdigest() if blob is not None else None
        out[name] = {'code_root': now, 'head': head, 'equal': now == head}
    return out


def guarded_listing():
    out = V1.root_listing()
    for f in os.listdir(os.path.join(REL, 'tv_repricing_v1')):
        p = os.path.join(REL, 'tv_repricing_v1', f)
        st = os.stat(p)
        out[p] = (st.st_size, st.st_mtime_ns)
    return out


# ======================================================================================================================
#  PART R -- rates and constants from the case file and production (cited by file and line, found by text)
# ======================================================================================================================
def _line_of(path, text):
    with open(path) as handle:
        hits = [i + 1 for i, line in enumerate(handle.read().splitlines()) if text in line]
    return hits


def gross_components():
    out = {}
    for name in ('p515_s46_zero_solve_reports.py', 'p515_s47_tso_marginal_cost.py'):
        tree = ast.parse(open(os.path.join(CODE_ROOT, name)).read())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'GROSS_COMPONENTS' for t in node.targets):
                out[name] = {'value': list(ast.literal_eval(node.value)), 'line': node.lineno}
    ck('R', 'GROSS_COMPONENTS read (ast) from p515_s46 and p515_s47; the two tuples are equal',
       len(out) == 2 and out['p515_s46_zero_solve_reports.py']['value'] == out['p515_s47_tso_marginal_cost.py']['value'],
       out)
    return tuple(out['p515_s46_zero_solve_reports.py']['value']), out


def part_rates(tv):
    import shared_energy_storage_parameters as SEP
    import shared_resources_planning as SRP
    case = V1.rd_json(V1.EV_CASE)
    params_path = os.path.join(V1.ESS_DIR, case['SharedEnergyStorage']['params_file'])
    params = SEP.SharedEnergyStorageParameters()
    params.read_parameters_from_file(params_path)
    ess = params.ageing.apply_to(SimpleNamespace())
    r = float(case['DiscountFactor'])
    years = {int(y): int(n) for y, n in case['Years'].items()}
    days = {str(d): int(n) for d, n in case['Days'].items()}
    shim = SimpleNamespace(years=years, days=days, discount_factor=r)
    weights = {f'{y}|{d}': SRP._get_admm_block_weight(shim, y, d) for y in years for d in days}
    ylist = sorted(years)
    T = ylist[-1]
    H = sum(years.values())
    disc_year = {y: weights[f'{y}|{next(iter(days))}'] / (years[y] * days[next(iter(days))]) for y in ylist}
    disc_T = tv['coefficients'][str(T)]['disc_T']
    srp = os.path.join(CODE_ROOT, 'shared_resources_planning.py')
    sed = os.path.join(CODE_ROOT, 'shared_energy_storage_data.py')
    sep = os.path.join(CODE_ROOT, 'shared_energy_storage_parameters.py')
    cites = {
        'r_case_key': {'file': V1.EV_CASE, 'text': '"DiscountFactor"', 'lines': _line_of(V1.EV_CASE, '"DiscountFactor"'),
                       'value': r},
        'r_reader': {'file': 'shared_resources_planning.py',
                     'text': "planning_problem.discount_factor = planning_data['DiscountFactor']",
                     'lines': _line_of(srp, "planning_problem.discount_factor = planning_data['DiscountFactor']")},
        'r_to_ess': {'file': 'shared_resources_planning.py',
                     'text': 'shared_ess_data.discount_factor = planning_problem.discount_factor',
                     'lines': _line_of(srp, 'shared_ess_data.discount_factor = planning_problem.discount_factor')},
        'block_weight': {'file': 'shared_resources_planning.py', 'text': 'def _get_admm_block_weight(network_data, year, day):',
                         'lines': _line_of(srp, 'def _get_admm_block_weight(network_data, year, day):'),
                         'formula': 'years[year] * days[day] / (1 + r)^(year - year_0)'},
        'terminal_discount': {'file': 'shared_energy_storage_data.py',
                              'text': 'def _get_terminal_discount_factor(shared_ess_data):',
                              'lines': _line_of(sed, 'def _get_terminal_discount_factor(shared_ess_data):'),
                              'formula': '(1 + r)^-(sum of represented years)'},
        'remaining_life': {'file': 'shared_energy_storage_data.py',
                           'text': 'def _get_remaining_calendar_life(shared_ess_data, investment_year_idx, '
                                   'shared_energy_storage):',
                           'lines': _line_of(sed, 'def _get_remaining_calendar_life(shared_ess_data, '
                                                  'investment_year_idx, shared_energy_storage):')},
        'soh_law': {'file': 'shared_energy_storage_data.py',
                    'text': '== prev_soh * pe.exp(-model.es_D_per_unit[y_inv, y]) * (phi_cal ** num_years))',
                    'lines': _line_of(sed, '== prev_soh * pe.exp(-model.es_D_per_unit[y_inv, y]) * (phi_cal ** '
                                           'num_years))')},
        't_cal_params': {'file': params_path, 'text': '"calendar_life_years"',
                         'lines': _line_of(params_path, '"calendar_life_years"'), 'value': ess.t_cal},
        't_cal_reader': {'file': 'shared_energy_storage_parameters.py',
                         'text': "self.t_cal = _read_optional_number(params_data, 'calendar_life_years', self.t_cal)",
                         'lines': _line_of(sep, "self.t_cal = _read_optional_number(params_data, "
                                                "'calendar_life_years', self.t_cal)")},
        'soh_min_params': {'file': params_path, 'text': '"minimum_soh"', 'lines': _line_of(params_path, '"minimum_soh"'),
                           'value': ess.soh_min},
        'soh_min_reader': {'file': 'shared_energy_storage_parameters.py',
                           'text': "self.soh_min = _read_optional_number(params_data, 'minimum_soh', self.soh_min)",
                           'lines': _line_of(sep, "self.soh_min = _read_optional_number(params_data, 'minimum_soh', "
                                                  "self.soh_min)")},
        'budget_params': {'file': params_path, 'text': '"budget"', 'lines': _line_of(params_path, '"budget"'),
                          'value': params.budget if hasattr(params, 'budget') else None},
        'credit_in_esso_objective': {'file': 'shared_energy_storage_data.py',
                                     'text': 'expr=model.feasibility_penalty + model.salvage_objective_kappa * '
                                             'model.salvage_credit_obj,',
                                     'lines': _line_of(sed, 'expr=model.feasibility_penalty + '
                                                            'model.salvage_objective_kappa * model.salvage_credit_obj,')},
    }
    ck('R', 'every cited line found exactly once', all(len(v['lines']) == 1 for v in cites.values()),
       {k: v['lines'] for k, v in cites.items() if len(v['lines']) != 1})
    ck('R', 'disc_T (v1, production helper) == (1 + r)^-H bitwise and soh_min == v1 coefficient',
       disc_T == 1.00 / ((1.00 + r) ** H) and ess.soh_min == tv['coefficients'][str(T)]['soh_min'],
       [disc_T, 1.00 / ((1.00 + r) ** H), ess.soh_min])
    ck('R', 'per-year discount factor from production block weights == (1 + r)^-(y - y0) within 1e-15 relative',
       all(abs(disc_year[y] - 1.0 / ((1.0 + r) ** (y - ylist[0]))) <= 1e-15 for y in ylist), disc_year)
    rem = {y: tv['coefficients'][str(y)]['remaining_life_y'] for y in ylist}
    ck('R', 'remaining life (production) = t_cal - age: 2030 -> 5 y, 2035 -> 10 y',
       rem[2030] == 5.0 and rem[2035] == 10.0 and ess.t_cal == 15, [rem, ess.t_cal])
    return {'r': r, 'years': {str(k): v for k, v in years.items()}, 'days': days, 'H_years': H, 'terminal_year': T,
            'n_T': years[T], 'disc_T': disc_T, 'disc_year': {str(k): v for k, v in disc_year.items()},
            'block_weights': weights, 't_cal': ess.t_cal, 'soh_min': ess.soh_min,
            'calendar_retention_per_year': ess.phi_cal, 'remaining_life_y': {str(k): v for k, v in rem.items()},
            'citations': cites, 'production_functions': ['shared_resources_planning._get_admm_block_weight',
                                                         'shared_energy_storage_parameters.SharedEnergyStorageParameters'
                                                         '.read_parameters_from_file']}


# ======================================================================================================================
#  PART V1 -- reproduce v1 (its functions, as committed) and check equality with the committed v1 output
# ======================================================================================================================
def _norm(obj):
    return json.loads(GIO.dumps(obj, sort_keys=True))


def check_v1(table, c_v1):
    sha = V1.note_input(V1_OUT)
    ck('V1', f'committed v1 output sha256 starts {V1_OUT_SHA}', sha.startswith(V1_OUT_SHA), sha)
    v1 = V1.rd_json(V1_OUT)
    ck('V1', f'v1 script (code root) sha256 starts {V1_SCRIPT_SHA} and equals the sha recorded in the v1 output',
       V1.sha256_file(os.path.join(CODE_ROOT, V1.SCRIPT)) == v1['script_sha256']
       and v1['script_sha256'].startswith(V1_SCRIPT_SHA), v1['script_sha256'])
    a = [{'label': r['label'], 'eval_key16': r['eval_key16'], 'F': r['F'], 'dF': r['dF_vs_x0']} for r in _norm(table)]
    b = [{'label': r['label'], 'eval_key16': r['eval_key16'], 'F': r['F'], 'dF': r['dF_vs_x0']}
         for r in v1['per_evaluation_table']]
    ck('V1', 'per-evaluation F and dF (85 x 6 pricings) == committed v1 output (exact)', a == b and len(a) == 85)
    bad = []
    for name in ('2x', '1x'):
        for p in PRICINGS:
            mine = _norm({'end': c_v1[name][p]['end'], 'ch': c_v1[name][p]['recorded_path_changes']})
            theirs = {'end': v1['phases'][name]['per_pricing'][p]['end'],
                      'ch': v1['phases'][name]['per_pricing'][p]['recorded_path_changes']}
            if mine != theirs:
                bad.append([name, p])
    ck('V1', 're-run ends and recorded-path changes under every pricing == committed v1 output', not bad, bad)
    return v1


# ======================================================================================================================
#  PART B2 -- R-b: F series, bars and S per convention
# ======================================================================================================================
SERIES = {}


def conv_series(ev):
    d = os.path.normpath(ev.dir)
    if d in SERIES:
        return SERIES[d]
    F = {p: {} for p in PRICINGS}
    g2_fail, worst = [], 0.0
    for k in sorted(ev.rows):
        if ev.rows[k].get('recourse') is None:
            for p in PRICINGS:
                F[p][k] = None
            continue
        pr = ev.pricing(k)
        g = pr['gate_G2']
        worst = max(worst, g['abs_diff'])
        if not g['pass']:
            g2_fail.append(k)
        for p in PRICINGS:
            F[p][k] = pr['F'][p]
    SERIES[d] = {'F': F, 'g2_fail': g2_fail, 'g2_max_abs_diff': worst, 'n_cycles': len(ev.rows)}
    return SERIES[d]


def bar_of(ev, p, c, mapping):
    b, _steps = D.bar_at(conv_series(ev)['F'][p], c, mapping['bar_window'])
    return b


def s_of(ev, p, K, mapping):
    F = conv_series(ev)['F'][p]
    win = range(max(1, K - mapping['W'] + 1), K + 1)
    vals = [F.get(k) for k in win]
    return (max(vals) - min(vals)) if vals and all(v is not None for v in vals) else None


def part_b2(evs, mappings):
    """Bars and S of every evaluation at its own read points under every pricing; (i) vs the mapped summaries."""
    out, g2_any, i_bad = {}, [], []
    for d, ev in sorted(evs.items()):
        mapping = mappings['1x'] if '/phase1x_ev_v1/' in d else mappings['2x']
        s = conv_series(ev)
        if s['g2_fail']:
            g2_any.append([d, s['g2_fail'][:5]])
        summ = D.map_record(D.read_eval_files(d), ev.depth, mapping)
        pts = {}
        if ev.depth == P.DEPTH_EXIT:
            pts['exit'] = summ['read_cycle']
            rec_bar = {'exit': summ['bar']}
        else:
            pts['settled'] = summ['K']
            pts['exit_view'] = summ['exit_view']['read_cycle']
            rec_bar = {'exit_view': summ['exit_view']['bar'], 'S': summ['V']['S'] if summ.get('V') else None}
        row = {'depth': ev.depth, 'label': ev.label, 'points': pts, 'n_cycles': s['n_cycles'],
               'sidecar_every_cycle': sorted(ev.side) == sorted(ev.rows) == list(range(1, max(ev.rows) + 1)),
               'g2_all_cycles_max_abs_diff': s['g2_max_abs_diff'], 'g2_all_cycles_fail': s['g2_fail'],
               'recorded': rec_bar, 'per_pricing': {}}
        for p in PRICINGS:
            q = {}
            for kind, c in pts.items():
                if kind == 'settled':
                    q['S'] = s_of(ev, p, c, mapping)
                else:
                    q[kind] = bar_of(ev, p, c, mapping)
            row['per_pricing'][p] = q
        ri = row['per_pricing'][I]
        if any(ri[k] != v for k, v in rec_bar.items()):
            i_bad.append([d, rec_bar, ri])
        iv = row['per_pricing'][IV]
        row['iv_literal_minus_recorded_max_abs'] = max(abs(iv[k] - ri[k]) for k in ri if _fin(iv[k]) and _fin(ri[k])) \
            if ri else None
        out[d] = row
    ck('B2', 'the SoH sidecar holds every cycle of every run (1..cycles_run), so (ii) bars are available everywhere',
       all(r['sidecar_every_cycle'] for r in out.values()),
       [d for d, r in out.items() if not r['sidecar_every_cycle']][:5])
    ck('B2', 'v1 gate G2 (sidecar (i) credit == recorded per-cycle credit) holds at EVERY cycle of every run',
       not g2_any, g2_any[:5])
    ck('B2', '(i) bars and S recomputed from the v1 series == the mapped summaries bitwise (85 evaluations)',
       not i_bad and len(out) == 85, i_bad[:3])
    return out


def effective(p):
    """(i) and (iv) carry the recorded bars and S (ruling R-a: F_iv = F_i - a plan constant)."""
    return I if p in EXACT_CONV else p


def reprice_v2(ph, evs, pricing, mapping):
    """v1's repricing of F, then the bars and S of the convention (R-b)."""
    recs = V1.reprice_records(ph, evs, pricing)
    src = effective(pricing)
    bad = []
    for k, s in ph['records'].items():
        ev = evs[os.path.normpath(ph['where'][k])]
        s2 = recs[k]
        if k[1] == P.DEPTH_EXIT:
            if _fin(s.get('bar')):
                if bar_of(ev, I, s['read_cycle'], mapping) != s['bar']:
                    bad.append([k, 'bar'])
                s2['bar'] = bar_of(ev, src, s['read_cycle'], mapping)
        else:
            v = s.get('V')
            if isinstance(v, dict) and _fin(v.get('S')):
                if s_of(ev, I, s['K'], mapping) != v['S']:
                    bad.append([k, 'S'])
                s2['V'] = dict(v, S=s_of(ev, src, s['K'], mapping))
            xv = s.get('exit_view')
            if isinstance(xv, dict) and _fin(xv.get('bar')):
                if bar_of(ev, I, xv['read_cycle'], mapping) != xv['bar']:
                    bad.append([k, 'exit_view bar'])
                s2['exit_view'] = dict(s2['exit_view'], bar=bar_of(ev, src, xv['read_cycle'], mapping))
    if bad:
        raise RuntimeError(f'{ph["name"]} {pricing}: (i) bar / S recomputation != record: {bad[:3]}')
    return recs


def recorded_path_v2(ph, recs):
    """v1's recorded-path re-classification; candidate confirmations re-run with the e of the re-classified table row
    (v1 passed the recorded e, which the recomputed bars change)."""
    rp = V1.recorded_path(ph, recs)
    st = ph['res']['state']
    cfg = st['config']
    x0 = tuple(cfg['x0'])
    e_by = {t['label']: t['e'] for t in rp['table']}
    confs = []
    for c in st['candidates']:
        z = tuple(c['z'])
        e = e_by.get(c['label'], c['e'])
        res = P.confirm(recs[(z, P.DEPTH_SETTLED)], recs[(x0, P.DEPTH_SETTLED)], recs[(z, P.DEPTH_EXIT)],
                        recs[(x0, P.DEPTH_EXIT)], e, cfg['R'])
        confs.append({'label': c['label'], 'recorded': c['confirmation']['result'], 'convention': res['result'],
                      'dF_set': res['dF_set'], 'dF_exit': res['dF_exit'], 'offset': res['offset'], 'e': e,
                      'failed': res['failed'], 'V_pair': res['V_pair']})
    rp['candidate_confirmations'] = confs
    return rp


# ======================================================================================================================
#  PART A2 -- R-a: bounds, labels and the classes at both ends of every recorded comparison
# ======================================================================================================================
def side_info(ph, evs, key, recs_i):
    s = recs_i[key]
    cyc = s.get('K') if key[1] == P.DEPTH_SETTLED else s.get('read_cycle')
    if cyc is None or not _fin(s.get('F')):
        return None
    ev = evs[os.path.normpath(ph['where'][key])]
    pr = ev.pricing(cyc)
    return {'tv_i': pr['tv'][I], 'tv_iii': pr['tv'][III], 'late': any(c['eligible'] for c in pr['per_cohort']),
            'cycle': cyc, 'label': ev.label}


def side_bounds(conv, key, RECS, si):
    F = RECS[conv][key]['F']
    if conv in EXACT_CONV or not si['late']:
        return F, F, True
    if conv == II:
        return RECS[III][key]['F'] - si['tv_i'], F, False
    return F - si['tv_i'], F, False


def compare(ph, evs, RECS, conv, xk, rk, kind):
    cfg = ph['res']['state']['config']
    R, e_ev = cfg['R'], cfg['e_ev']
    recs = RECS[conv]
    x, ref = recs.get(xk), recs.get(rk)
    lat = ph['lattice']
    out = {'x': lat.label(xk[0]), 'ref': lat.label(rk[0]), 'kind': kind, 'convention': conv}
    if x is None or ref is None:
        return dict(out, missing=True)
    sx, sr = side_info(ph, evs, xk, RECS[I]), side_info(ph, evs, rk, RECS[I])
    if sx is None or sr is None:
        return dict(out, face_only=True, dF=None)
    xlo, xhi, xe = side_bounds(conv, xk, RECS, sx)
    rlo, rhi, re_ = side_bounds(conv, rk, RECS, sr)
    n_int = (not xe) + (not re_)
    label = 'exact' if n_int == 0 else ('one-sided' if n_int == 1 else 'indicative')
    dF = float(x['F']) - float(ref['F'])
    lo, hi = xlo - rhi, xhi - rlo
    out.update(dF=dF, lo=lo, hi=hi, label=label, tv_i_x=sx['tv_i'], tv_i_ref=sr['tv_i'], late_x=sx['late'],
               late_ref=sr['late'])
    if kind == 'exit':
        def cls(b):
            return P.classify_exit(dict(x, F=float(ref['F']) + b), ref, R, e_ev)['class']
        face = P.classify_exit(x, ref, R, e_ev)
        out.update(e=face['e'], face_class=face['class'], class_lo=cls(lo), class_hi=cls(hi),
                   thresholds={'worse_if_dF_ge': R + face['e'] if face['e'] is not None else None,
                               'confirm_candidate_if_dF_le': -R + face['e'] if face['e'] is not None else None})
    elif kind == 'settled':
        try:
            face = P.classify_settled(x, ref, R)

            def cls(b):
                return P.classify_settled(dict(x, F=float(ref['F']) + b), ref, R)['class']
            out.update(V_pair=face['V_pair'], A_sum=face['A_sum'], face_class=face['class'], class_lo=cls(lo),
                       class_hi=cls(hi), failed=face['failed'])
        except P.PolicyError as error:
            out.update(face_class='incumbent_not_ok', class_lo=None, class_hi=None, reason=str(error))
    else:   # rank: x against the chosen member
        out.update(face_class='higher' if dF > 0 else 'lower', class_lo='higher' if lo > 0 else 'not_higher',
                   class_hi='higher' if hi > 0 else 'not_higher')
    out['robust'] = out.get('class_lo') == out.get('class_hi')
    return out


def _polls(ps):
    return (ps or {}).get('polls', []) + ([ps['poll']] if (ps or {}).get('poll') else [])


def walk(ph):
    """Every comparison of the recorded run: (where, x key, ref key, kind, recorded class)."""
    st = ph['res']['state']
    x0 = tuple(st['config']['x0'])
    items = []
    for r in st['table']['rows']:
        items.append(('table', (tuple(r['z']), P.DEPTH_EXIT), (x0, P.DEPTH_EXIT), 'exit', r['class']))
    for c in st['candidates']:
        items.append(('candidate_confirmation_settled', (tuple(c['z']), P.DEPTH_SETTLED), (x0, P.DEPTH_SETTLED),
                      'settled', c['confirmation']['result']))
    settled = st['efficiency']['branch'] == P.BRANCH_SETTLED_DIRECT
    dep = P.DEPTH_SETTLED if settled else P.DEPTH_EXIT
    for c in st['candidates']:
        for p in _polls(c.get('poll_state')):
            for e in p['classified']:
                items.append((f'candidate_poll[{c["label"]}]', (tuple(e['z']), dep), (tuple(p['z_inc']), dep),
                              'settled' if settled else 'exit', e.get('settled_class') if settled else e.get('exit_class')))
    for p in _polls(st['search']['state']):
        for e in p['classified']:
            items.append(('search_poll', (tuple(e['z']), dep), (tuple(p['z_inc']), dep),
                          'settled' if settled else 'exit', e.get('settled_class') if settled else e.get('exit_class')))
    chosen = next((tuple(m['z']) for m in st['pool']['members'] if m['label'] == st['pool'].get('chosen_label')),
                  None)
    for m in st['pool']['members']:
        if m['eligible'] and chosen is not None and tuple(m['z']) != chosen:
            items.append(('pool_rank_vs_chosen', (tuple(m['z']), P.DEPTH_SETTLED), (chosen, P.DEPTH_SETTLED), 'rank',
                          'higher'))
    elig = [m for m in st['pool']['members'] if m['eligible']]
    for a_i, a in enumerate(elig):           # every pair of pool members (the pool ORDER), a against b
        for b in elig[a_i + 1:]:
            items.append(('pool_pair', (tuple(a['z']), P.DEPTH_SETTLED), (tuple(b['z']), P.DEPTH_SETTLED), 'rank',
                          'higher' if a['F_set'] > b['F_set'] else 'lower'))
    return items


def decision_rankings(ph, evs, RECS, per, comps):
    """The decision-level changes of v1 restated with R-a bounds: the candidate picks (rank of the new pick against the
    recorded pick it displaces, exit), the ladder's best screen plan (rank, exit), and the efficiency branch evaluated
    with the row classes at the lo and at the hi end of every table row's bounds."""
    st = ph['res']['state']
    lat = ph['lattice']
    by = {lat.label(z): z for (z, d) in ph['records']}
    rec_picks = st['candidate_selection']['picked']
    rec_rows = {r['label']: r for r in st['table']['rows']}
    out = {}
    for p in PRICINGS:
        rp = per[p]['recorded_path']
        picks = rp['candidate_selection']['picked']
        pk = []
        for new, old in zip(picks, rec_picks + [None] * len(picks)):
            if new != old and old is not None:
                pk.append(compare(ph, evs, RECS, p, (by[new], P.DEPTH_EXIT), (by[old], P.DEPTH_EXIT), 'rank'))
        extra = [x for x in picks if x not in rec_picks]
        screen = [t for t in rp['table'] if t['source'] == 'screen' and t['F_exit'] is not None]
        best = min(screen, key=lambda t: (float(t['F_exit']), t['label']))['label'] if screen else None
        rec_best = min((r for r in st['table']['rows'] if r['source'] == 'screen' and r['F_exit'] is not None),
                       key=lambda r: (float(r['F_exit']), r['label']))['label']
        lad = None if best == rec_best else compare(ph, evs, RECS, p, (by[best], P.DEPTH_EXIT),
                                                    (by[rec_best], P.DEPTH_EXIT), 'rank')
        tab = [c for c in comps[p] if c['where'] == 'table']
        ends = {}
        for end in ('class_lo', 'class_hi'):
            k = sum(1 for c in tab if c[end] in P.EFFICIENCY_NOT_WORSE_CLASSES)
            ends[end] = {'n_not_worse': k, 'n_rows': len(tab),
                         'branch': P.BRANCH_SETTLED_DIRECT if Fraction(k, len(tab)) > P.EFFICIENCY_THRESHOLD
                         else P.BRANCH_EXIT_THEN_CONFIRM,
                         'picks_from_confirm_candidates_at_this_end': sorted(
                             c['x'] for c in tab if c[end] == 'confirm_candidate')}
        out[p] = {'picks': picks, 'recorded_picks': rec_picks, 'new_picks_not_recorded': extra,
                  'pick_rank_vs_displaced': pk, 'ladder_best_screen_plan': best, 'recorded_best_screen_plan': rec_best,
                  'ladder_best_rank_vs_recorded': lad,
                  'ladder_best_duration': rp['ladder']['best_duration'],
                  'recorded_ladder_rows': [rec_rows[x]['label'] for x in rec_rows if rec_rows[x]['source'] == 'ladder'],
                  'efficiency_branch_face': rp['efficiency']['branch'], 'efficiency_branch_at_ends': ends}
    return out


def part_a2(ph, evs, RECS, RECS_V1):
    items = walk(ph)
    out = {}
    for conv in PRICINGS:
        rows = []
        for where, xk, rk, kind, rec_cls in items:
            c = compare(ph, evs, RECS, conv, xk, rk, kind)
            c1 = compare(ph, evs, RECS_V1, conv, xk, rk, kind)
            c.update(where=where, recorded_class=rec_cls, v1_class=c1.get('face_class'), v1_dF=c1.get('dF'),
                     v1_e=c1.get('e'), v1_V_pair=c1.get('V_pair'))
            rows.append(c)
        out[conv] = rows
    return out


# ======================================================================================================================
#  PART C2 -- the phases: v1 mode (recorded bars, v1 functions) and v2 mode (recomputed bars), labels
# ======================================================================================================================
def part_c2(evs, mappings):
    out, c_v1, phs = {}, {}, {}
    for name in ('2x', '1x'):
        ph = V1.load_phase(name)
        phs[name] = ph
        mapping = mappings[name]
        cfg = ph['state']['config']
        R, e_ev = cfg['R'], cfg['e_ev']
        rec_view = V1.decision_view(V1.digest(ph['res']['state']), ph['lattice'])
        final_rec = ph['res']['state']['search']['state']['incumbent']
        RECS, RECS_V1, per, c_v1[name] = {}, {}, {}, {}
        for p in PRICINGS:
            r1 = V1.reprice_records(ph, evs, p)
            RECS_V1[p] = r1
            st1, end1 = V1.run_phase(ph, r1)
            rp1 = V1.recorded_path(ph, r1)
            c_v1[name][p] = {'end': end1, 'recorded_path_changes': V1.recorded_path_changes(rp1)}
            r2 = reprice_v2(ph, evs, p, mapping)
            RECS[p] = r2
            st2, end2 = V1.run_phase(ph, r2)
            dg = V1.digest(st2)
            view = V1.decision_view(dg, ph['lattice'])
            rp2 = recorded_path_v2(ph, r2)
            per[p] = {'label': 'exact' if p in EXACT_CONV else 'indicative (fixed dispatch; R-a)',
                      'end': end2, 'changes': V1.diff_views(rec_view, view) if end2['kind'] == 'terminated' else None,
                      'digest': dg, 'recorded_path': rp2, 'recorded_path_changes': V1.recorded_path_changes(rp2),
                      'indistinguishable_of_recorded_final': V1.indistinguishable(ph, r2, final_rec, R, e_ev),
                      'v1_end': end1, 'v1_recorded_path_changes': c_v1[name][p]['recorded_path_changes']}
            log(f'{name} {p}: v2 {end2} | v1 {end1}')
        ck('C2', f'{name}: (i) v2 re-run == recorded (phase_complete, no change) and recorded path unchanged',
           per[I]['end'].get('reason') == 'phase_complete' and per[I]['changes'] == {}
           and per[I]['recorded_path_changes'] == {}, [per[I]['end'], per[I]['changes'], per[I]['recorded_path_changes']])
        ck('C2', f'{name}: (iv) v2 (recorded bars by ruling) == v1 (iv): same end and recorded-path changes',
           CJ(per[IV]['end']) == CJ(per[IV]['v1_end'])
           and CJ(per[IV]['recorded_path_changes']) == CJ(per[IV]['v1_recorded_path_changes']))
        comps = part_a2(ph, evs, RECS, RECS_V1)
        decisions = decision_rankings(ph, evs, RECS, per, comps)
        ck('C2', f'{name}: every recorded comparison under (i) reproduces its recorded class (labels exact)',
           all(c['label'] == 'exact' and (c['kind'] == 'rank' or c['face_class'] == c['recorded_class']
                                          or c['where'] == 'candidate_confirmation_settled')
               for c in comps[I]),
           [(c['where'], c['x'], c['face_class'], c['recorded_class']) for c in comps[I]
            if not (c['kind'] == 'rank' or c['face_class'] == c['recorded_class']
                    or c['where'] == 'candidate_confirmation_settled')][:5])
        ck('C2', f'{name}: (iv) comparisons are all exact and robust (point bounds)',
           all(c['label'] == 'exact' and c['robust'] for c in comps[IV] if 'lo' in c))
        out[name] = {'R': R, 'e_ev': e_ev, 'e_ev_note': 'e_EV is the (i)-calibrated constant of the pilot (unchanged)',
                     'per_pricing': per, 'comparisons': comps, 'decision_rankings': decisions, '_recs': RECS}
    return out, c_v1, phs


# ======================================================================================================================
#  PART F -- R-a summaries (1x counts, 2x flip), R-c, R-e
# ======================================================================================================================
def counts_1x(comps, R):
    out = {}
    for p in PRICINGS:
        rows = [c for c in comps[p] if c['where'] == 'table']
        cnt = {}
        for c in rows:
            q = cnt.setdefault(c['face_class'], {'n': 0, 'n_dF_le_minus_R_face': 0, 'n_robust': 0,
                                                 'n_lo_end_confirm_candidate': 0})
            q['n'] += 1
            q['n_dF_le_minus_R_face'] += int(c['dF'] <= -R)
            q['n_robust'] += int(c['robust'])
            q['n_lo_end_confirm_candidate'] += int(c['class_lo'] == 'confirm_candidate')
        out[p] = {'classes': cnt, 'n_rows': len(rows), 'n_dF_le_minus_R_face': sum(int(c['dF'] <= -R) for c in rows),
                  'labels': sorted({c['label'] for c in rows})}
    return out


def flip_2x(ph, evs, C):
    lat = ph['lattice']
    by = {lat.label(z): z for (z, d) in ph['records']}
    zf, zp = by['n5_y2030_p1_e4'], by['n5_y2030_p1.25_e4']
    R = C['R']
    out = {}
    for p in PRICINGS:
        c = compare(ph, evs, {q: C['_recs'][q] for q in PRICINGS}, p, (zp, P.DEPTH_SETTLED), (zf, P.DEPTH_SETTLED),
                    'settled')
        out[p] = {k: c.get(k) for k in ('dF', 'lo', 'hi', 'label', 'face_class', 'class_lo', 'class_hi', 'robust',
                                        'V_pair', 'A_sum', 'failed')}
        out[p]['margin_beyond_R'] = abs(c['dF']) - R
    ev = evs[os.path.normpath(ph['where'][(zp, P.DEPTH_SETTLED)])]
    out['I_p1.25_eur'] = ev.I
    out['B_eur'] = B_EUR
    out['B_minus_I'] = B_EUR - ev.I
    ck('F', '2x: I(n5_y2030_p1.25_e4) rounds to 992,268.11 EUR and is <= B', round(ev.I, 2) == 992268.11 and ev.I <= B_EUR,
       ev.I)
    ck('F', '2x: (iv) n5_y2030_p1.25_e4 vs n5_y2030_p1_e4 is exact; dF rounds to -10,347; (i) V_pair rounds to 1,386',
       out[IV]['label'] == 'exact' and round(out[IV]['dF']) == -10347 and round(out[I]['V_pair']) == 1386,
       [out[IV]['label'], out[IV]['dF'], out[I]['V_pair']])
    return out


def candidate2_2x(ph, evs, C):
    lat = ph['lattice']
    by = {lat.label(z): z for (z, d) in ph['records']}
    zn, zf = by['n9_y2035_p0.25_e1'], by['n5_y2030_p1_e4']
    x0 = tuple(ph['res']['state']['config']['x0'])
    RE = {q: C['_recs'][q] for q in PRICINGS}
    out = {}
    for p in PRICINGS:
        c = compare(ph, evs, RE, p, (zn, P.DEPTH_EXIT), (zf, P.DEPTH_EXIT), 'exit')
        c0 = compare(ph, evs, RE, p, (zn, P.DEPTH_EXIT), (x0, P.DEPTH_EXIT), 'exit')
        f0 = compare(ph, evs, RE, p, (zf, P.DEPTH_EXIT), (x0, P.DEPTH_EXIT), 'exit')
        cu = compare(ph, evs, RE, p, (zn, P.DEPTH_EXIT), (by['n7_y2025_p0.25_e1'], P.DEPTH_EXIT), 'rank')
        out[p] = {'vs_n5_y2030_p1_e4_exit': c, 'n9_y2035_vs_x0_exit': c0, 'n5_y2030_p1_e4_vs_x0_exit': f0,
                  'pick_rank_vs_unit_exit': cu,
                  'verdict': ('cannot displace (worse at the favourable end)' if c.get('class_lo') == 'worse'
                              else 'not excluded at exit depth')}
    return out


def no_tv_bracket(phs, evs, C2):
    out = {}
    # 2x selected plan vs x0, settled
    ph = phs['2x']
    lat = ph['lattice']
    by = {lat.label(z): z for (z, d) in ph['records']}
    x0 = tuple(ph['res']['state']['config']['x0'])
    RE = {q: C2['2x']['_recs'][q] for q in PRICINGS}
    c = compare(ph, evs, RE, NOTV, (by['n5_y2030_p1_e4'], P.DEPTH_SETTLED), (x0, P.DEPTH_SETTLED), 'settled')
    ci = compare(ph, evs, RE, I, (by['n5_y2030_p1_e4'], P.DEPTH_SETTLED), (x0, P.DEPTH_SETTLED), 'settled')
    out['2x_selected'] = {'plan': 'n5_y2030_p1_e4', 'depth': 'settled', 'dF_i': ci['dF'], 'dF_noTV_fixed': c['dF'],
                          'bracket': [c['lo'], c['hi']], 'class_lo': c['class_lo'], 'class_hi': c['class_hi'],
                          'robust': c['robust'], 'lo_minus_dF_i': c['lo'] - ci['dF']}
    rows = []
    for c in C2['1x']['comparisons'][NOTV]:
        if c['where'] != 'table':
            continue
        ci = next(q for q in C2['1x']['comparisons'][I] if q['where'] == 'table' and q['x'] == c['x'])
        rows.append({'plan': c['x'], 'depth': 'exit', 'dF_i': ci['dF'], 'dF_noTV_fixed': c['dF'],
                     'bracket': [c['lo'], c['hi']], 'e_noTV': c['e'], 'class_lo': c['class_lo'],
                     'class_hi': c['class_hi'], 'robust': c['robust'], 'lo_minus_dF_i': c['lo'] - ci['dF']})
    out['1x_rows'] = rows
    allb = [out['2x_selected']] + rows
    ck('F', 'R-e: the no-TV lower bound equals dF_i within 1e-6 EUR (x0 has no credit) on every bracket',
       all(abs(b['lo_minus_dF_i']) <= 1e-6 for b in allb), [b['lo_minus_dF_i'] for b in allb][:5])
    return out


# ======================================================================================================================
#  PART L -- R-d late-cohort check (M1)
# ======================================================================================================================
def plan_key(cohorts):
    return tuple(sorted((c['node'], c['year'], c['P_mva'], c['E_mwh']) for c in cohorts))


def block_levels(row, ev, gross_comp, rates):
    d = row['eval_dir']
    cl = V1.rd_json(os.path.join(d, 'component_levels_terminal.json'))
    blocks, summ = {}, []
    for key, b in cl['blocks'].items():
        gw = 0.0
        for c in gross_comp:
            v = b['weighted'][c]
            gw += v
            summ.append(v)
        blocks[key] = {'kind': b['kind'], 'node': b['node_id'], 'year': int(b['year']), 'day': b['day'],
                       'w': b['admm_block_weight'], 'g_w': gw}
    k = cl['cycles_run']
    total = sum(v['g_w'] for v in blocks.values())
    rc = cl['recourse_components']['gross_operational_cost']
    rowg = ev.rows[k]['gross_operational_cost']
    tol = V1.identity_tol(summ + [rc, rowg])
    wbad = [key for key, v in blocks.items() if v['w'] != rates['block_weights'][f'{v["year"]}|{v["day"]}']]
    return {'blocks': blocks, 'cycle': k, 'sum_blocks': total, 'recourse_gross': rc, 'row_gross': rowg,
            'summands': summ, 'recon_ok': abs(total - rc) <= tol and abs(total - rowg) <= tol,
            'recon_abs_diff': [abs(total - rc), abs(total - rowg)], 'tol': tol, 'weights_bad': wbad}


def eoy_sum(L, r, H):
    n = int(math.floor(L))
    s = sum((1.0 + r) ** -(H + j) for j in range(1, n + 1))
    if L > n:
        s += (L - n) * (1.0 + r) ** -(H + n + 1)
    return s


def valuation(M, n_M, credit, L_cal, soh_T, soh_start, rates):
    r, H, nT = rates['r'], rates['H_years'], rates['n_T']
    T = str(rates['terminal_year'])
    d35, dT, smin = rates['disc_year'][T], rates['disc_T'], rates['soh_min']
    a = M / (nT * d35)
    out = {'M_eur': M, 'annual_margin_undiscounted_eur_per_y': a, 'annual_margin_at_block_discount_eur_per_y': M / nT,
           'L_calendar_y': L_cal, 'soh_T': soh_T, 'soh_start_of_T': soh_start}
    rho = (soh_T / soh_start) ** (1.0 / nT) if soh_start > 0 else None
    tau = math.log(smin / soh_T) / math.log(rho) if rho is not None and 0 < rho < 1 else math.inf
    rate_lin = (soh_start - soh_T) / nT
    tau_lin = (soh_T - smin) / rate_lin if rate_lin > 0 else math.inf
    L_tr = min(L_cal, tau)
    out.update(fade_retention_per_y=rho, years_to_soh_min_multiplicative=tau, years_to_soh_min_linear=tau_lin,
               L_truncated_y=L_tr)
    V = {'calendar_block': a * L_cal * dT, 'calendar_eoy': a * eoy_sum(L_cal, r, H),
         'truncated_block': a * L_tr * dT, 'truncated_eoy': a * eoy_sum(L_tr, r, H)}
    noise = {k: (n_M * v / M if M != 0 else None) for k, v in V.items()}
    out['V'] = V
    out['noise_on_V_3x'] = {k: (3.0 * v if v is not None else None) for k, v in noise.items()}
    res = {}
    for conv, cr in credit.items():
        q = {'credit': cr}
        for k, v in V.items():
            q[f'ratio_{k}'] = cr / v if v > 0 else None
            q[f'carried_{k}'] = cr > v
            q[f'determinate_{k}'] = (noise[k] is not None and abs(v - cr) >= 3.0 * abs(noise[k]))
        q['verdict'] = ('carried by salvage' if q['carried_calendar_block'] else
                        ('FLAG: carried only vs truncated V' if q['carried_truncated_block'] else 'not carried'))
        q['verdict_determinate'] = q['determinate_calendar_block'] if q['carried_calendar_block'] or \
            not q['carried_truncated_block'] else q['determinate_truncated_block']
        res[conv] = q
    out['per_convention'] = res
    return out


def part_l(rows, evs, tv, rates, gross_comp):
    years = sorted(int(y) for y in rates['years'])
    T = rates['terminal_year']
    idx = {}
    for r in rows:
        k = (r['flex_price_multiplier'], r['depth'], plan_key(r['cohorts']))
        name = r['eval_dir'].split('/')[-1]
        prev = idx.get(k)
        if prev is None or (name.endswith('_i1') and not prev['eval_dir'].endswith('_i1')):
            idx[k] = r
    dup = {}
    for r in rows:
        k = (r['flex_price_multiplier'], r['depth'], plan_key(r['cohorts']))
        dup.setdefault(k, []).append(r['eval_dir'].split('/')[-1])
    dups = {str(k): v for k, v in dup.items() if len(v) > 1}
    ck('L', 'duplicate (level, depth, plan) evaluations are only the pilot replicates; the _i1 run is used',
       all(all('/pilot_ev_v1/' in q['eval_dir'] for q in rows
               if (q['flex_price_multiplier'], q['depth'], plan_key(q['cohorts'])) == k)
           and idx[k]['eval_dir'].endswith('_i1') for k, v in dup.items() if len(v) > 1), dups)
    LV = {}

    def lv(r):
        d = r['eval_dir']
        if d not in LV:
            LV[d] = block_levels(r, evs[os.path.normpath(d)], gross_comp, rates)
        return LV[d]

    pairs, unpaired = [], []
    for r in rows:
        late = [c for c in r['cohorts'] if tv['coefficients'][c['year']]['eligible']]
        if not late:
            continue
        mult, depth = r['flex_price_multiplier'], r['depth']
        jobs = []
        for c in late:
            minus = plan_key([q for q in r['cohorts'] if q is not c])
            if (mult, depth, minus) in idx:
                jobs.append(('attributable', [c], idx[(mult, depth, minus)]))
            else:
                unpaired.append({'plan': r['label'], 'multiplier': mult, 'depth': depth,
                                 'cohort': [c['node'], c['year'], c['P_mva'], c['E_mwh']],
                                 'reason': 'x minus this cohort was not evaluated at this level and depth'})
        if len(late) > 1:
            minus_all = plan_key([q for q in r['cohorts'] if q not in late])
            if (mult, depth, minus_all) in idx:
                jobs.append(('not attributable (plan-level aggregate)', late, idx[(mult, depth, minus_all)]))
            else:
                unpaired.append({'plan': r['label'], 'multiplier': mult, 'depth': depth, 'cohort': 'all late',
                                 'reason': 'x minus every late cohort was not evaluated'})
        for kind, cs, m in jobs:
            ex, em = evs[os.path.normpath(r['eval_dir'])], evs[os.path.normpath(m['eval_dir'])]
            Lx, Lm = lv(r), lv(m)
            keys = sorted(Lx['blocks'])
            same_keys = keys == sorted(Lm['blocks'])
            delta = {b: Lm['blocks'][b]['g_w'] - Lx['blocks'][b]['g_w'] for b in keys}
            s_all = sum(delta.values())
            ref = Lm['row_gross'] - Lx['row_gross']
            tol = V1.identity_tol(Lx['summands'] + Lm['summands'] + [Lx['row_gross'], Lm['row_gross']])
            read_x = r['pricing']['exit' if depth == P.DEPTH_EXIT else 'settled']['read_cycle']
            read_m = m['pricing']['exit' if depth == P.DEPTH_EXIT else 'settled']['read_cycle']
            gate = {'sum_all_blocks_delta': s_all, 'record_gross_difference': ref, 'abs_diff': abs(s_all - ref),
                    'tolerance': tol, 'same_block_keys': same_keys,
                    'terminal_cycle_is_read_cycle': Lx['cycle'] == read_x and Lm['cycle'] == read_m,
                    'per_run_reconstruction_ok': Lx['recon_ok'] and Lm['recon_ok'],
                    'per_run_reconstruction_abs_diff': [Lx['recon_abs_diff'], Lm['recon_abs_diff']],
                    'block_weights_equal_production': not Lx['weights_bad'] and not Lm['weights_bad']}
            gate['pass'] = (abs(s_all - ref) <= tol and same_keys and gate['terminal_cycle_is_read_cycle']
                            and gate['per_run_reconstruction_ok'] and gate['block_weights_equal_production'])
            per_year = {y: sum(v for b, v in delta.items() if Lx['blocks'][b]['year'] == y) for y in years}
            abs_year = {y: sum(abs(v) for b, v in delta.items() if Lx['blocks'][b]['year'] == y) for y in years}
            W = {y: sum(Lx['blocks'][b]['w'] for b in keys if Lx['blocks'][b]['year'] == y) for y in years}
            y_c = min(int(c['year']) for c in cs)
            null = [y for y in years if y < y_c]
            n_signed = max((abs(per_year[y]) * W[T] / W[y] for y in null), default=None)
            n_abs = max((abs_year[y] * W[T] / W[y] for y in null), default=None)
            M = per_year[T]
            tvT = str(tv['terminal_index'])
            pr = ex.pricing(read_x)
            side_x = {(int(e['node_id']), int(e['y_inv']), e['y']): e['es_soh_per_unit_cumul']
                      for e in ex.side[read_x]['entries']}
            vals = []
            for c in cs:
                co = tv['coefficients'][c['year']]
                pc = next(q for q in pr['per_cohort'] if q['node'] == c['node'] and q['year'] == c['year'])
                y_inv = co['y_inv']
                soh_T = pc['soh_T']
                soh_start = 1.0 if y_inv == int(tvT) else side_x[(c['node'], y_inv, str(int(tvT) - 1))]
                vals.append({'cohort': [c['node'], c['year'], c['P_mva'], c['E_mwh']], 'credit': pc['credit'],
                             'L': co['remaining_life_y'], 'soh_T': soh_T, 'soh_start': soh_start})
            if kind == 'attributable':
                v0 = vals[0]
                val = valuation(M, n_signed, v0['credit'], v0['L'], v0['soh_T'], v0['soh_start'], rates)
                val_abs_noise = valuation(M, n_abs, v0['credit'], v0['L'], v0['soh_T'], v0['soh_start'], rates)
                valuations = {'primary': val, 'noise_abs_sum_variant': {
                    k: val_abs_noise['per_convention'][k]['determinate_calendar_block'] for k in PRICINGS if k != NOTV}}
            else:
                credit = {k: sum(v['credit'][k] for v in vals) for k in vals[0]['credit']}
                Ls = sorted({v['L'] for v in vals})
                agg = {}
                for L in Ls:
                    # the truncated variant: the late cohort with this L whose own fade reaches soh_min first
                    cands = [valuation(M, n_signed, credit, L, v['soh_T'], v['soh_start'], rates)
                             for v in vals if v['L'] == L]
                    agg[str(L)] = min(cands, key=lambda q: q['L_truncated_y'])
                valuations = {'aggregate_by_L': agg,
                              'note': 'not attributable: credit = sum of the late cohorts; M = the plan-level margin; '
                                      'V at the smallest and the largest L of the late cohorts; the truncated variant '
                                      'at each L uses the late cohort of that L whose own last-block fade reaches '
                                      'soh_min first (indicative only)'}
            pairs.append({'kind': kind, 'plan': r['label'], 'plan_eval_key16': (r['eval_key'] or '')[:16],
                          'x_minus': m['label'], 'x_minus_eval_key16': (m['eval_key'] or '')[:16],
                          'multiplier': mult, 'depth': depth, 'read_cycles': [read_x, read_m],
                          'column_label': ('indicative (1x: exit depth only)' if mult == 1.0 and depth == P.DEPTH_EXIT
                                           else ('settled' if depth == P.DEPTH_SETTLED else 'exit')),
                          'cohorts': vals, 'gate': gate, 'per_year_delta': {str(y): v for y, v in per_year.items()},
                          'per_year_abs_delta': {str(y): v for y, v in abs_year.items()},
                          'year_weight_sum': {str(y): v for y, v in W.items()}, 'null_years': null,
                          'null_residual_scaled_signed': n_signed, 'null_residual_scaled_abs_sum': n_abs,
                          'valuations': valuations})
    gate_fail = [{'plan': p['plan'], 'x_minus': p['x_minus'], 'depth': p['depth'], **p['gate']} for p in pairs
                 if not p['gate']['pass']]
    ok = ck('L', f'GATE: sum over all blocks of Delta_b == gross(x-) - gross(x) at the read cycle within the identity '
                 f'tolerance, per-run reconstruction, block weights == production, read cycle == terminal ({len(pairs)} '
                 f'pairs)', not gate_fail and len(pairs) > 0, gate_fail[:3])
    if not ok:
        STATE['stop'] = 'R-d gate failed'
    return {'definition': 'M1 (Planner ruling R-d)', 'gross_components': list(gross_comp), 'pairs': pairs,
            'unpaired': unpaired, 'gate_pass': ok,
            'bias_note': ('the margin is measured on the (i) dispatch, where wear is priced; it understates the '
                          'margin of a free-wear dispatch, so a "not carried" verdict is conservative'),
            'resolution': ('null residual per null year Y = |sum_{b in Y} Delta_b| x W_T / W_Y; n_M = max over Y; '
                           'on V: n_V = n_M V / M; indeterminate iff |V - credit| < 3 n_V; the sum-|Delta_b| '
                           'variant is reported beside (noise_abs_sum_variant)')}


# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=CODE_ROOT)
    a = ap.parse_args()
    data_root = os.path.abspath(a.data_root)
    V1.DATA_ROOT = data_root
    out_dir = os.path.abspath(a.out)
    os.chdir(data_root)
    if not os.path.isdir(out_dir):
        print(f'refused: {out_dir} does not exist (the launch command creates it)', file=sys.stderr)
        return 2
    extra = sorted(set(os.listdir(out_dir)) - {'stdout.log', 'stderr.log'})
    if extra:
        print(f'refused: {out_dir} holds {extra}', file=sys.stderr)
        return 2
    if any(out_dir.startswith(os.path.abspath(os.path.join(REL, r))) for r in V1.ROOTS + ('tv_repricing_v1',)):
        print('refused: --out inside a phase root or the v1 output', file=sys.stderr)
        return 2
    started = datetime.now(timezone.utc).isoformat()
    log(f'{SCRIPT}: zero solves; v1 guard armed; pickle blocked')
    before = guarded_listing()
    prov_start = code_provenance()
    ck('0', 'every imported repository module equals its HEAD blob (this v2 script excepted: committed with its output)',
       all(v['equal'] for k, v in prov_start.items() if k != SCRIPT),
       {k: v for k, v in prov_start.items() if not v['equal'] and k != SCRIPT})
    errors, result = None, {}
    try:
        tv = V1.part_a()
        mappings = {}
        for name in ('2x', '1x'):
            _sp, _sha, spec = D.load_phase_spec(V1.PHASES[name]['root'])
            mappings[name] = spec.get('mapping') or D.MAPPING_PARAMETERS
        evs, rows, gates = V1.part_b(tv, mappings)
        evs = {os.path.normpath(k): v for k, v in evs.items()}
        table = V1.per_eval_table(rows)
        gate_ok = not gates['G1_failures'] and not gates['G2_failures']
        ck('V1', 'v1 reproduction gates G1 and G2 pass', gate_ok)
        rates = part_rates(tv)
        gross_comp, gross_src = gross_components()
        result.update(rulings=RULINGS, rates_and_constants=rates, gross_components_source=gross_src)
        if not gate_ok:
            raise RuntimeError('v1 reproduction gate failed')
        bars = part_b2(evs, mappings)
        result['bars_per_convention'] = bars
        C2, c_v1, phs = part_c2(evs, mappings)
        check_v1(table, c_v1)
        summ = {'counts_1x_table': counts_1x(C2['1x']['comparisons'], C2['1x']['R']),
                'flip_2x_p1.25_vs_p1_e4': flip_2x(phs['2x'], evs, C2['2x']),
                'candidate2_2x_departure': candidate2_2x(phs['2x'], evs, C2['2x']),
                'no_tv_bracket': no_tv_bracket(phs, evs, C2)}
        for name in ('2x', '1x'):
            C2[name].pop('_recs')
        result.update(phases=C2, summaries=summ)
        result['late_cohort_check'] = part_l(rows, evs, tv, rates, gross_comp)
    except Exception as error:  # noqa: BLE001 -- recorded and reported; exit 3
        errors = {'error': f'{type(error).__name__}: {error}', 'traceback': traceback.format_exc()}
        print(errors['traceback'], file=sys.stderr, flush=True)
    after = guarded_listing()
    prov_end = code_provenance()
    ck('Z', 'code provenance unchanged during the run', CJ(prov_start) == CJ(prov_end))
    result['code_provenance'] = {'code_root': CODE_ROOT, 'data_root': data_root, 'files': prov_start}
    ck('Z', 'no file inside the four phase roots or tv_repricing_v1 was created, removed or modified',
       before == after, {'n_before': len(before), 'n_after': len(after),
                         'changed': sorted(set(before.items()) ^ set(after.items()))[:5]})
    guard_fail = GUARD.verify(0)
    ck('Z', 'SolveProfileGuard verify(0): zero solves', not guard_fail, guard_fail)
    ck('Z', 'pickle load / loads: 0 calls', V1.PICKLE_COUNTS == {'load': 0, 'loads': 0}, dict(V1.PICKLE_COUNTS))
    n_ok = sum(c['ok'] for c in V1.CHECKS)
    doc = {'schema': SCHEMA, 'script': SCRIPT, 'script_sha256': V1.sha256_file(os.path.abspath(__file__)),
           'v1_script_sha256': V1.sha256_file(os.path.join(CODE_ROOT, V1.SCRIPT)),
           'git_head': V1._git('rev-parse', 'HEAD'), 'interpreter': sys.executable, 'started_utc': started,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'objective_convention': V1.OBJECTIVE_CONVENTION,
           'conventions': V1.CONVENTION_TEXT, 'solve_claim': 'zero solves: v1 SolveProfileGuard(permitted=()) installed '
           'before any repository import (by importing v1 first), verified at 0; pickle.load/loads blocked and counted',
           'guard': {'counts': dict(GUARD.counts), 'verify_0_failures': guard_fail},
           'pickle_counts': dict(V1.PICKLE_COUNTS), 'errors': errors, 'stop': STATE['stop'], **result,
           'checks': V1.CHECKS, 'n_checks': len(V1.CHECKS), 'n_checks_ok': n_ok, 'all_checks_ok': n_ok == len(V1.CHECKS)}
    path = os.path.join(out_dir, 'tv_repricing_v2.json')
    with open(path, 'x') as handle:
        handle.write(GIO.dumps(doc, indent=1, sort_keys=True))
    inv = {'schema': 'p515_s56_tv_repricing_v2_inputs', 'note': 'sha256 and size of every input record this script '
           'read directly (the phase replay additionally verified every launch manifest hash)',
           'n_files': len(V1.INPUTS), 'files': dict(sorted(V1.INPUTS.items()))}
    ipath = os.path.join(out_dir, 'inputs_sha256.json')
    with open(ipath, 'x') as handle:
        handle.write(GIO.dumps(inv, indent=1, sort_keys=True))
    log(f'wrote {path} ({V1.sha256_file(path)}); inputs {ipath} ({V1.sha256_file(ipath)}, {len(V1.INPUTS)} files); '
        f'checks {n_ok}/{len(V1.CHECKS)}; guard {dict(GUARD.counts)} {guard_fail}; pickle {V1.PICKLE_COUNTS}; '
        f'stop {STATE["stop"]}')
    return 0 if (n_ok == len(V1.CHECKS) and errors is None and STATE['stop'] is None) else 3


if __name__ == '__main__':
    sys.exit(main())
