"""P5.15 S56 task D2 -- DISCOUNT-RATE REPRICING (0, 2, 5, 8 %) of x0, the reference unit and the selected plan at 2x,
from their settled EV records, at FIXED OPERATION. ZERO SOLVES, NO MODEL LOADS.

Authority: TASKS.md "S56 final order (author, 2026-12-03)", item D2: "Zero-solve: discount-rate repricing (0, 2, 5, 8 %)
of x0, the unit and the selected plan at 2x from their settled records." Method: the W153 / W19 precedent
(p515_s53_w153_step5_zero_solve_rows.py, p515_s46_zero_solve_reports.py Z3; Addendum 28 ruling "re-weight the
per-representative-year components ... at fixed operation"), extended to the S56 objective F = I(x) + gross - TV.

GUARDS. An armed `SolveProfileGuard(permitted=())` is installed BEFORE any other project import; the zero-permit guard
of every imported module that carries one is collected; all are verified at exactly 0 at the end. `pickle.load` and
`pickle.loads` are replaced by blocking counters before any project import, for the whole run, and verified at 0.
Only JSON records, the case file, the ESS parameter file and the ESS cost workbook are read; every record is
sha256-verified against the committed manifest that lists it and against the 2x phase spec's cache source pin.

THE PLANS (settled 2x EV records, TV convention (i), K = 300; the records the 2x phase v3 used as cache records):
  x0                  pilot_ev_v1 launch_001 142a0289 (x0_i1)
  n7_y2025_p0.25_e1   pilot_ev_v1 launch_001 fe407368 (unit_i1)  -- the reference unit
  n5_y2030_p1_e4      phase2x_ev_v2 launch_006 241b04a8           -- the selected plan

FORMULAS (written into the output as well; r = the discount rate; y0 = 2025; production rate 0.02 = case DiscountFactor)
  gross(x; r) = sum_b u_b(x) * w_b(r),  u_b = sum over GROSS_COMPONENTS of the block's 'unweighted' level
               (component_levels_terminal.json), w_b(r) = shared_resources_planning._get_admm_block_weight(ns_r, y, d)
               = num_years[y] * num_days[d] / (1 + r)^(y - y0)   (W19 Z3 / W153 formula, re-weighted per block)
  I(x; r)     = sum_n sum_y (1 + r)^-(y - y0) sum_m omega_m (c^S_{m,y} P_{n,y} + c^E_{m,y} E_{n,y})
               (master investment_cost, shared_energy_storage_data.py l.391-406; p516_lattice.GeneralLattice
               .investment_cost; c undiscounted from the ESS cost workbook)
  TV(x; r)    = sum_cohorts disc_T(r) * f * cbar^E(y_inv) * rlf(y_inv) * [floor * E + (1 - floor) * (E_avail_T
               - soh_min * E) / (1 - soh_min)],  disc_T(r) = (1 + r)^-H, H = sum num_years = 15
               (shared_energy_storage_data._build_terminal_salvage_value_expression l.958-999; r enters ONLY through
               disc_T; cbar^E is the UNDISCOUNTED expected installation-year energy cost; rlf, E_avail_T fixed)
  F(x; r)     = I(x; r) + gross(x; r) - TV(x; r);  dF(x - x0; r) = F(x; r) - F(x0; r)
  value(x; r) = gross(x0; r) - gross(x; r) + TV(x; r);  value_to_cost = value / I(x; r);  value - I = -dF

OUTPUT (write-once, new directory data/SRP1/Results/P515S56/discount_repricing_v1/):
  discount_repricing.json; stdout.log / stderr.log beside (launch); manifest_sha256.json by the --manifest invocation.
Launch (attached, alone, both streams captured), then the manifest:
    mkdir data/SRP1/Results/P515S56/discount_repricing_v1 && \\
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_discount_repricing.py \\
        > data/SRP1/Results/P515S56/discount_repricing_v1/stdout.log \\
        2> data/SRP1/Results/P515S56/discount_repricing_v1/stderr.log
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_discount_repricing.py --manifest \\
        > data/SRP1/Results/P515S56/discount_repricing_v1/manifest_stdout.log \\
        2> data/SRP1/Results/P515S56/discount_repricing_v1/manifest_stderr.log
"""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from types import SimpleNamespace

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault('MPLBACKEND', 'Agg')

# ---- the no-model-load guard: pickle.load / pickle.loads raise for the whole run (installed before any project import)
PICKLE_COUNTS = {'load': 0, 'loads': 0}
_PICKLE_ORIG = (pickle.load, pickle.loads)


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('D2: pickle.load called -- no model loads are permitted')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('D2: pickle.loads called -- no model loads are permitted')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 D2 discount repricing (never solves)').install()

import gate_result_io as GRIO  # noqa: E402 -- the one JSON writer (W100)
import p515_s46_zero_solve_reports as S46  # noqa: E402 -- W19's Z3 formula (_per_year, GROSS_COMPONENTS, RATES)
import p515_s44_campaign_harness as H  # noqa: E402 -- DERIVED_INSTANCE_DATA_DIR_REL (the harness's lattice read)
import p516_lattice as L  # noqa: E402 -- GeneralLattice.investment_cost (the recorded I(x))


def _dedupe(pairs):
    seen, out = set(), []
    for name, g in pairs:
        if g is not None and id(g) not in seen:
            seen.add(id(g))
            out.append((name, g))
    return tuple(out)


GUARDS = _dedupe((('d2_discount_repricing', GUARD), ('s46_zero_solve_reports', S46.GUARD),
                  ('p515_s44_campaign_harness', getattr(H, 'GUARD', None))))

STAGE = 'P5.15 S56 D2 -- discount-rate repricing at 2x, fixed operation (zero solves)'
S56 = os.path.join('data', 'SRP1', 'Results', 'P515S56')
OUT_DIR_REL = os.path.join(S56, 'discount_repricing_v1')
OUT_JSON = 'discount_repricing.json'
OUT_MAN = 'manifest_sha256.json'
LAUNCH_LOGS = ('stdout.log', 'stderr.log')

RATES = tuple(S46.RATES)                    # (0.0, 0.02, 0.05, 0.08) -- the W19 / W153 grid, unchanged
PRODUCTION_RATE = S46.PRODUCTION_RATE       # 0.02
GROSS_COMPONENTS = tuple(S46.GROSS_COMPONENTS)

CASE_REL = os.path.join(S56, 'instances_v1', 'SRP1__s56_srp1grid_3x3_ev.json')
CASE_SHA = '45e8e700a547de22b2c9cd2f9373c4307da30764461e647424eca7eb2d1594b3'
INSTANCES_MANIFEST = os.path.join(S56, 'instances_v1', 'manifest_sha256.json')
ESS_DIR = os.path.join('data', 'SRP1', 'SharedESS')

PHASE2X_V3 = os.path.join(S56, 'phase2x_ev_v3')
PHASE_SPEC = os.path.join(PHASE2X_V3, 'phase_spec_600bbceb.json')
PHASE_SPEC_SHA_PREFIX = '600bbceb'
PHASE_RESULTS = os.path.join(PHASE2X_V3, 'phase_results.json')
PHASE_RESULTS_MANIFEST = os.path.join(PHASE2X_V3, 'phase_results_manifest_sha256.json')
PILOT_MANIFEST = os.path.join(S56, 'pilot_ev_v1', 'manifest_sha256.json')
V2_L006_MANIFEST = os.path.join(S56, 'phase2x_ev_v2', 'launches', 'launch_006_manifest_sha256.json')
V2_ROOT = os.path.join(S56, 'phase2x_ev_v2')

PLANS = (
    {'tag': 'x0', 'label': 'x0', 'pool_name': 'x0',
     'eval_dir': os.path.join(S56, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', '142a02890a1d630f_x0_i1'),
     'eval_key': '142a02890a1d630f97785b9356621b3d99e7260bb9d5baa8e18c841683621382',
     'record_sha256': 'd135656e548a1a2c7f9dcab972df480421611541e475e014c0d8d5db32dcea6b',
     'manifest': PILOT_MANIFEST, 'manifest_base': ''},
    {'tag': 'unit', 'label': 'n7_y2025_p0.25_e1', 'pool_name': 'reference_unit',
     'eval_dir': os.path.join(S56, 'pilot_ev_v1', 'launches', 'launch_001', 'evals', 'fe40736832cfbdba_unit_i1'),
     'eval_key': 'fe40736832cfbdbaa15dc7eb4f69135b185c1829f494b082e125b73f860b1625',
     'record_sha256': '6627f0e1440898c3f38813be09f295bb912494976632ee8e9e7deb88244f906a',
     'manifest': PILOT_MANIFEST, 'manifest_base': ''},
    {'tag': 'n5', 'label': 'n5_y2030_p1_e4', 'pool_name': 'candidate_1',
     'eval_dir': os.path.join(V2_ROOT, 'launches', 'launch_006', 'evals',
                              '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'),
     'eval_key': '241b04a8d9d43881c717b9e5446054e2e729bb234916f3367a6e2203dd25b00d',
     'record_sha256': '907ff744f25d8825ebfb0342eed8cdd5cfbf4e58a1cada3e2386e04d34ebdd13',
     'manifest': V2_L006_MANIFEST, 'manifest_base': V2_ROOT},
)
STORAGE_TAGS = ('unit', 'n5')

# the 2x values the reports cite (P5_15_S56_REPORT_ii.md, P5_15_S56_RUN1_EVAL_REPORT.md), rounded to the cent there
CITED_DF_2PCT = {'n5': -182404.11, 'unit': -21851.61}
CITED_TOL_EUR = 0.005 + 1e-9                 # rounding of a cent-rounded citation

# reproduction-gate tolerances (stated before the run; precedent: W153 blocks-reconcile 0.01 EUR; TV v1 G1 1e-6 EUR)
TOL_GROSS_EUR = 0.01
TOL_I_EUR = 1e-6
TOL_TV_EUR = 1e-6
TOL_F_EUR = 0.01

# old tables (definition source)
W19_OUT = {'path': os.path.join('data', 'SRP1', 'Results', 'P515S46', 'zero_solve_reports', 'zero_solve_reports.json'),
           'manifest': os.path.join('data', 'SRP1', 'Results', 'P515S46', 'zero_solve_reports', 'manifest_sha256.json'),
           'script': 'p515_s46_zero_solve_reports.py', 'commit': 'dd3afa6e',
           'report': 'P5_15_ADDENDUM28_AGEING_REPORT.md (Z3); REVISION_CONTEXT.md l.484; PLANNER_BRIEF l.1328'}
W153_OUT = {'path': os.path.join('data', 'SRP1', 'Results', 'P515S53', 'w153_step5_rows', 'w153_discount_row.json'),
            'manifest': os.path.join('data', 'SRP1', 'Results', 'P515S53', 'w153_step5_rows', 'manifest_sha256.json'),
            'script': 'p515_s53_w153_step5_zero_solve_rows.py'}
MANUSCRIPT_TEX = os.path.join('manuscript_review', 'main_46c9d77_round9c.tex')

# reporting thresholds (read by no decision here; stated for the reader)
R_EUR = 10000.0                    # the phase's R (2x spec v3), unchanged
EXPERT_BAND_EUR = 3000.0           # Expert ruling 3 (2026-11-29): comparisons within ~3 kEUR of R are unresolved

BREAK_EVEN_SCAN = (0.0, 0.5, 0.0005)   # (lo, hi, step) scan for sign changes of fixed-operation dF(r); then bisection

INPUTS = {}
CHECKS = {}


# ======================================================================================================================
#  helpers
# ======================================================================================================================
def _utc():
    return datetime.now(timezone.utc).isoformat()


def _log(msg):
    print(f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}', flush=True)


def _sha(rel):
    h = hashlib.sha256()
    with open(os.path.join(REPO, rel), 'rb') as handle:
        for b in iter(lambda: handle.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _git(args):
    return subprocess.run(['git'] + list(args), cwd=REPO, capture_output=True, text=True, check=True).stdout


def ck(name, ok, detail=None):
    ok = bool(ok)
    if name in CHECKS:
        raise RuntimeError(f'duplicate check name {name}')
    CHECKS[name] = {'ok': ok, 'detail': detail}
    if not ok:
        _log(f'CHECK FAILED: {name}: {detail}')
    return ok


_MANIFESTS = {}


def _manifest_entry(man, key):
    if key in man and isinstance(man[key], str):
        return man[key]
    for section in ('files', 'outputs'):
        files = man.get(section) if isinstance(man.get(section), dict) else {}
        v = files.get(key)
        if isinstance(v, dict):
            return v.get('sha256')
        if isinstance(v, str):
            return v
    return None


def _verified(rel, manifest_rel, base=''):
    """Read-side pin: rel's sha256 must equal its entry (keyed relative to `base`) in the committed manifest."""
    if manifest_rel not in _MANIFESTS:
        with open(os.path.join(REPO, manifest_rel)) as handle:
            _MANIFESTS[manifest_rel] = json.load(handle)
        INPUTS[manifest_rel] = _sha(manifest_rel)
    key = os.path.relpath(rel, base) if base else rel
    want = _manifest_entry(_MANIFESTS[manifest_rel], key)
    got = _sha(rel)
    if want != got:
        raise RuntimeError(f'{rel}: sha256 {got} != manifest {manifest_rel} entry {want}')
    INPUTS[rel] = got
    return rel


def _load(rel, manifest_rel=None, base=''):
    if manifest_rel is not None:
        _verified(rel, manifest_rel, base)
    else:
        INPUTS[rel] = _sha(rel)
    with open(os.path.join(REPO, rel)) as handle:
        return json.load(handle)


def _tracked(rel):
    return bool(_git(['ls-files', '--', rel]).strip())


# ======================================================================================================================
#  production reads (no model is built)
# ======================================================================================================================
def production_reads(case):
    # the params reader requires a solver path to exist (never used: zero solves); .env supplies it (values not recorded)
    from dotenv import load_dotenv
    load_dotenv(os.path.join(REPO, '.env'))
    import shared_energy_storage_data as SED
    import shared_energy_storage_parameters as SEP
    import shared_resources_planning as SRP
    params_rel = os.path.join(ESS_DIR, case['SharedEnergyStorage']['params_file'])
    xlsx_rel = os.path.join(ESS_DIR, case['SharedEnergyStorage']['data_file'])
    INPUTS[params_rel] = _sha(params_rel)
    INPUTS[xlsx_rel] = _sha(xlsx_rel)
    ck('inputs_ess_params_and_workbook_tracked', _tracked(params_rel) and _tracked(xlsx_rel), [params_rel, xlsx_rel])
    years = {int(y): int(w) for y, w in case['Years'].items()}
    days = {d: int(n) for d, n in case['Days'].items()}
    shim = SimpleNamespace(years=dict(years), discount_factor=float(case['DiscountFactor']))
    SED._read_shared_energy_storage_data_from_file(shim, os.path.join(REPO, xlsx_rel))    # production's workbook reader
    params = SEP.SharedEnergyStorageParameters()
    params.read_parameters_from_file(os.path.join(REPO, params_rel))                      # production's params reader
    ess = params.ageing.apply_to(SimpleNamespace())
    return SimpleNamespace(SED=SED, SRP=SRP, shim=shim, params=params, ess=ess, years=years, days=days,
                           params_rel=params_rel, xlsx_rel=xlsx_rel)


def _ns(pr, rate):
    """A plain namespace standing in for network_data / shared_ess_data at discount rate `rate` (no model)."""
    ns = SimpleNamespace(years=dict(pr.years), days=dict(pr.days), discount_factor=float(rate))
    ns.prob_market_scenarios = pr.shim.prob_market_scenarios
    ns.cost_investment = pr.shim.cost_investment
    return ns


# ======================================================================================================================
#  per-plan pieces
# ======================================================================================================================
def load_plans(spec, results):
    cache = {}

    def _walk(o):
        if isinstance(o, dict):
            if 'eval_dir' in o and o.get('depth') == 'settled':
                yield o
            for v in o.values():
                yield from _walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from _walk(v)

    for src in _walk(spec):
        cache.setdefault(src['eval_dir'], []).append(src)
    pool = {m['name']: m for m in results['report']['pool']['members']}
    plans = {}
    for p in PLANS:
        tag = p['tag']
        rec_rel = os.path.join(p['eval_dir'], 'evaluation_record.json')
        rec = _load(rec_rel, p['manifest'], p['manifest_base'])
        lv = _load(os.path.join(p['eval_dir'], 'component_levels_terminal.json'), p['manifest'], p['manifest_base'])
        cb = _load(os.path.join(p['eval_dir'], 's56_cost_breakdown.json'), p['manifest'], p['manifest_base'])
        ck(f'{tag}_record_sha256_pinned', INPUTS[rec_rel] == p['record_sha256'], INPUTS[rec_rel])
        srcs = cache.get(p['eval_dir'], [])
        ck(f'{tag}_record_is_a_settled_cache_source_of_2x_spec_v3_with_this_sha_and_key',
           len(srcs) >= 1 and all(s['record_sha256'] == p['record_sha256'] and s['eval_key'] == p['eval_key']
                                  for s in srcs), srcs)
        ck(f'{tag}_eval_key', rec['eval_key'] == p['eval_key'], rec['eval_key'])
        ck(f'{tag}_settled_300_cycles_certified_status', rec['cycles_run'] == 300 and lv['cycles_run'] == 300
           and rec['status'] == 'certified' and rec['cap'] == 300, [rec['cycles_run'], lv['cycles_run'], rec['status']])
        ck(f'{tag}_flex_price_multiplier_2', rec['flex_price_multiplier'] == 2.0, rec['flex_price_multiplier'])
        ck(f'{tag}_tv_convention_i_in_objective', rec['s56_terminal_value_in_objective'] is True,
           rec['s56_terminal_value_in_objective'])
        ck(f'{tag}_instance_case_sha', rec['derived_instance']['case_sha256'] == CASE_SHA
           and rec['derived_instance']['case_path'] == CASE_REL, rec['derived_instance']['case_sha256'])
        ck(f'{tag}_lattice_label', rec['s56_investment']['lattice_label'] == p['label'],
           rec['s56_investment']['lattice_label'])
        ck(f'{tag}_48_blocks', len(lv['blocks']) == 48, len(lv['blocks']))
        ck(f'{tag}_component_levels_gross_equals_record_gross',
           lv['recourse_components']['gross_operational_cost'] == rec['recourse_components']['gross_operational_cost'],
           [lv['recourse_components']['gross_operational_cost'], rec['recourse_components']['gross_operational_cost']])
        m = pool[p['pool_name']]
        ck(f'{tag}_2x_v3_pool_member_label_and_status', m['label'] == p['label'] and m['status'] == 'settled', m['label'])
        plans[tag] = {'spec': p, 'rec': rec, 'lv': lv, 'cb': cb, 'pool': m}
    return plans


def gross_pieces(plan, pr):
    """Per-block undiscounted levels and their re-weighting; the W19 per-year split (CALLED) for the record."""
    lv = plan['lv']
    blocks = {}
    max_w_dev = 0.0
    n_w_bitwise = 0
    ns2 = _ns(pr, PRODUCTION_RATE)
    for key, blk in lv['blocks'].items():
        y, d = int(blk['year']), blk['day']
        w_prod = pr.SRP._get_admm_block_weight(ns2, y, d)
        max_w_dev = max(max_w_dev, abs(blk['admm_block_weight'] - w_prod))
        n_w_bitwise += int(blk['admm_block_weight'] == w_prod)
        u = sum(blk['unweighted'][c] for c in GROSS_COMPONENTS)
        wsum = sum(blk['weighted'][c] for c in GROSS_COMPONENTS)
        blocks[key] = {'kind': blk['kind'], 'node_id': blk['node_id'], 'year': y, 'day': d, 'u_unweighted': u,
                       'weighted_recorded': wsum, 'admm_block_weight_recorded': blk['admm_block_weight'],
                       'admm_block_weight_production_2pct': w_prod,
                       'undiscounted': u * pr.years[y] * pr.days[d]}
    planning = SimpleNamespace(transmission_network=SimpleNamespace(
        years=dict(pr.years), days=dict(pr.days), discount_factor=PRODUCTION_RATE))
    per_year, total_w, w_dev_s46 = S46._per_year(lv, planning)
    return blocks, {'max_abs_weight_dev_vs_production': max_w_dev, 'n_weights_bitwise_equal': n_w_bitwise,
                    'n_blocks': len(blocks), 's46_per_year': per_year, 's46_sum_weighted_r2': total_w,
                    's46_max_block_weight_deviation': w_dev_s46}


def gross_at(blocks, pr, rate):
    ns = _ns(pr, rate)
    per_block = {k: b['u_unweighted'] * pr.SRP._get_admm_block_weight(ns, b['year'], b['day'])
                 for k, b in blocks.items()}
    return sum(per_block.values()), per_block


def investment_at(plan, pr, case, rate):
    """I(x; r) two ways: the harness lattice (p516_lattice, the recorded I's own function) on the case with
    DiscountFactor = r, and the master formula on production's workbook read."""
    staged = plan['rec']['s56_staged_investment']
    case_r = dict(case)
    case_r['DiscountFactor'] = rate
    inst = L.load_instance_from_case_dict(case_r, os.path.join(REPO, H.DERIVED_INSTANCE_DATA_DIR_REL),
                                          case_source={'path': CASE_REL, 'sha256': CASE_SHA})
    lat = L.GeneralLattice(inst)
    z = tuple(int(v) for v in plan['pool']['z'])
    i_lat = lat.investment_cost(z)
    ns = _ns(pr, rate)
    years = list(pr.years)
    i_master = 0.0
    per_cohort = {}
    for n in sorted(staged, key=int):
        for y in years:
            s_v, e_v = staged[n][str(y)]
            if s_v == 0.0 and e_v == 0.0:
                continue
            ann = 1 / ((1 + ns.discount_factor) ** (int(y) - int(years[0])))
            undis = 0.0
            c = 0.0
            for m, om in enumerate(ns.prob_market_scenarios):
                c += ann * om * s_v * ns.cost_investment['power'][m][y]
                c += ann * om * e_v * ns.cost_investment['energy'][m][y]
                undis += om * (s_v * ns.cost_investment['power'][m][y] + e_v * ns.cost_investment['energy'][m][y])
            i_master += c
            per_cohort[f'{n}|{y}'] = {'P_mva': s_v, 'E_mwh': e_v, 'annualization': ann,
                                      'undiscounted_expected_cost_eur': undis, 'discounted_cost_eur': c}
    return {'I_lattice': i_lat, 'I_master_formula': i_master, 'per_cohort': per_cohort, 'lattice_label': lat.label(z),
            'budget_eur': inst.budget_eur, 'within_budget': i_lat <= inst.budget_eur,
            'lattice_instance_sha256': hashlib.sha256(json.dumps(inst.describe(), sort_keys=True,
                                                                 default=str).encode()).hexdigest()}


def tv_at(plan, pr, rate):
    """Production's reporting TV at the record's terminal cells, with the terminal discount at rate r."""
    SED, ess, sv = pr.SED, pr.ess, pr.params.salvage_value
    ns = _ns(pr, rate)
    disc_t = SED._get_terminal_discount_factor(ns)
    years = list(pr.years)
    t_idx = len(years) - 1
    traj = plan['rec']['ageing_trajectory_terminal']
    total = 0.0
    per_node = {}
    cohorts = []
    for node, nd in traj['nodes'].items():
        node_total = 0.0
        for cell in nd['cells']:
            if int(cell['y']) != t_idx:
                continue
            y_inv = int(cell['y_inv'])
            year_inv = years[y_inv]
            age, rem, rlf = SED._get_remaining_calendar_life(ns, y_inv, ess)
            c_e = SED._get_expected_energy_investment_cost(ns, year_inv)
            e_rated, e_avail = cell['e_rated'], cell['e_available']
            soh_min = ess.soh_min
            usable = (e_avail - soh_min * e_rated) / (1.00 - soh_min)
            residual = sv.recycling_floor_fraction * e_rated + (1.00 - sv.recycling_floor_fraction) * usable
            val = disc_t * sv.energy_recovery_fraction * c_e * rlf * residual    # production's factor order
            node_total += val
            cohorts.append({'node': node, 'investment_year': year_inv, 'terminal_block': years[t_idx],
                            'e_rated_mwh': e_rated, 'e_available_terminal_mwh': e_avail,
                            'soh_terminal': cell['soh_end'], 'soh_min': soh_min, 'remaining_life_fraction': rlf,
                            'age_at_terminal_years': age, 'expected_energy_cost_installation_year_eur_per_mwh': c_e,
                            'f': sv.energy_recovery_fraction, 'floor': sv.recycling_floor_fraction,
                            'disc_T': disc_t, 'residual_energy_mwh': residual, 'tv_eur': val})
        per_node[node] = node_total
        total += node_total
    return {'TV': total, 'disc_T': disc_t, 'per_node': per_node, 'cohorts': cohorts}


# ======================================================================================================================
#  main computation
# ======================================================================================================================
def compute():
    out = {}
    # ---- instance, records, production reads
    INPUTS[CASE_REL] = _sha(CASE_REL)
    ck('case_sha256_is_the_ev_instance', INPUTS[CASE_REL] == CASE_SHA, INPUTS[CASE_REL])
    _verified(CASE_REL, INSTANCES_MANIFEST, os.path.dirname(CASE_REL))
    with open(os.path.join(REPO, CASE_REL)) as handle:
        case = json.load(handle)
    ck('case_discount_factor_is_production_rate_0_02', float(case['DiscountFactor']) == PRODUCTION_RATE,
       case['DiscountFactor'])
    spec = _load(PHASE_SPEC)
    ck('phase_spec_sha_prefix', INPUTS[PHASE_SPEC].startswith(PHASE_SPEC_SHA_PREFIX), INPUTS[PHASE_SPEC])
    ck('phase_spec_tracked', _tracked(PHASE_SPEC), PHASE_SPEC)
    results = _load(PHASE_RESULTS, PHASE_RESULTS_MANIFEST, PHASE2X_V3)
    plans = load_plans(spec, results)
    pr = production_reads(case)
    for tag, p in plans.items():
        ck(f'{tag}_ess_params_file_sha_equals_child_read', INPUTS[pr.params_rel] == p['rec']['ess_params_sha256_in_child'],
           [INPUTS[pr.params_rel], p['rec']['ess_params_sha256_in_child']])
    sv = pr.params.salvage_value
    ck('salvage_convention_i_frozen_parameters', sv.enabled and sv.energy_recovery_fraction == 1.0
       and sv.recycling_floor_fraction == 0.0 and sv.cost_basis == 'EXPECTED_INSTALLATION_ENERGY_COST'
       and sv.health_basis == 'NORMALIZED_ABOVE_MINIMUM_SOH' and sv.calendar_life_basis == 'REMAINING_FRACTION_AT_TERMINAL',
       {k: getattr(sv, k) for k in ('enabled', 'energy_recovery_fraction', 'recycling_floor_fraction', 'cost_basis',
                                    'health_basis', 'calendar_life_basis')})
    ck('x0_has_no_storage_anywhere', not any(v['has_storage'] for v in plans['x0']['rec']['storage_per_node'].values())
       and all(not nd['cells'] for nd in plans['x0']['rec']['ageing_trajectory_terminal']['nodes'].values()), None)

    out['instance'] = {
        tag: {'label': p['spec']['label'], 'eval_key': p['rec']['eval_key'], 'candidate_key': p['rec']['candidate_key'],
              'record_sha256': INPUTS[os.path.join(p['spec']['eval_dir'], 'evaluation_record.json')],
              'eval_dir': p['spec']['eval_dir'], 'campaign_id': p['rec']['campaign_id'],
              'candidate_canonical': p['rec']['candidate_canonical'], 's56_staged_investment':
                  p['rec']['s56_staged_investment'], 'lattice_z': p['pool']['z'],
              'cycles_run': p['rec']['cycles_run'], 'flex_price_multiplier': p['rec']['flex_price_multiplier'],
              'case': CASE_REL, 'case_sha256': CASE_SHA,
              'served_in_2x_phase_v3_as': p['pool'].get('served_as'), 'pool_name_2x_v3': p['spec']['pool_name'],
              'F_set_2x_v3_pool': p['pool']['F_set']}
        for tag, p in plans.items()}

    # ---- gross pieces and the per-block weight check (production's _get_admm_block_weight)
    blocks, wchk = {}, {}
    for tag, p in plans.items():
        blocks[tag], wchk[tag] = gross_pieces(p, pr)
        ck(f'{tag}_block_weights_equal_production_get_admm_block_weight_bitwise',
           wchk[tag]['n_weights_bitwise_equal'] == wchk[tag]['n_blocks'] == 48,
           {k: wchk[tag][k] for k in ('n_weights_bitwise_equal', 'max_abs_weight_dev_vs_production')})
        ck(f'{tag}_s46_per_year_weights_match', wchk[tag]['s46_max_block_weight_deviation'] < 1e-9,
           wchk[tag]['s46_max_block_weight_deviation'])
    out['block_weight_check'] = {tag: {k: v for k, v in w.items() if k != 's46_per_year'} for tag, w in wchk.items()}

    # ---- per rate
    rows = {}
    for r in RATES:
        row = {}
        for tag, p in plans.items():
            g, g_blocks = gross_at(blocks[tag], pr, r)
            inv = investment_at(p, pr, case, r)
            tv = tv_at(p, pr, r)
            i_v = inv['I_lattice']
            row[tag] = {'I': i_v, 'gross': g, 'TV': tv['TV'], 'F': i_v + g - tv['TV'],
                        'I_master_formula': inv['I_master_formula'], 'I_per_cohort': inv['per_cohort'],
                        'within_budget': inv['within_budget'], 'budget_eur': inv['budget_eur'],
                        'lattice_instance_sha256': inv['lattice_instance_sha256'],
                        'TV_detail': tv, 'gross_per_block': g_blocks}
            ck(f'{tag}_r{r}_I_lattice_equals_master_formula', abs(i_v - inv['I_master_formula']) <= TOL_I_EUR,
               [i_v, inv['I_master_formula']])
            ck(f'{tag}_r{r}_lattice_label', inv['lattice_label'] == p['spec']['label'], inv['lattice_label'])
        rows[r] = row

    # ---- reproduction gate at the production rate
    r2 = rows[PRODUCTION_RATE]
    gate = {}
    for tag, p in plans.items():
        rec, cb = p['rec'], p['cb']
        g_rec = rec['recourse_components']['gross_operational_cost']
        i_rec = rec['s56_investment']['investment_cost_eur']
        tv_rec = rec['recourse_components']['terminal_salvage_value']
        f_rec = cb['total_planning_cost_eur']
        g_wsum = sum(b['weighted_recorded'] for b in blocks[tag].values())
        g_s46 = wchk[tag]['s46_sum_weighted_r2']
        g_s46_re = sum(v['undiscounted'] / (1 + PRODUCTION_RATE) ** (int(y) - min(pr.years))
                       for y, v in wchk[tag]['s46_per_year'].items())
        tv_nodes = {n: nd['salvage_value'] for n, nd in rec['ageing_trajectory_terminal']['nodes'].items()}
        d = {'gross_recorded': g_rec, 'gross_reweighted_per_block_production_weight': r2[tag]['gross'],
             'gross_sum_recorded_weighted_blocks': g_wsum, 'gross_s46_per_year_weighted': g_s46,
             'gross_s46_per_year_undiscounted_reweighted': g_s46_re,
             'I_recorded': i_rec, 'I_reconstructed': r2[tag]['I'], 'I_master_formula': r2[tag]['I_master_formula'],
             'TV_recorded': tv_rec, 'TV_recorded_cost_breakdown': cb['terminal_value_credit_eur'],
             'TV_reconstructed': r2[tag]['TV'], 'TV_recorded_per_node': tv_nodes,
             'TV_reconstructed_per_node': r2[tag]['TV_detail']['per_node'],
             'F_recorded_cost_breakdown': f_rec, 'F_2x_v3_pool': p['pool']['F_set'], 'F_reconstructed': r2[tag]['F'],
             'lattice_instance_sha256_recorded': rec['s56_investment']['lattice_instance_sha256'],
             'lattice_instance_sha256_here': r2[tag]['lattice_instance_sha256']}
        d['abs_err'] = {'gross': abs(r2[tag]['gross'] - g_rec), 'gross_weighted_blocks': abs(g_wsum - g_rec),
                        'gross_s46': abs(g_s46 - g_rec), 'gross_s46_reweighted': abs(g_s46_re - g_rec),
                        'I': abs(r2[tag]['I'] - i_rec), 'I_master': abs(r2[tag]['I_master_formula'] - i_rec),
                        'TV': abs(r2[tag]['TV'] - tv_rec),
                        'TV_per_node_max': max(abs(r2[tag]['TV_detail']['per_node'].get(n, 0.0) - v)
                                               for n, v in tv_nodes.items()),
                        'F': abs(r2[tag]['F'] - f_rec), 'F_pool': abs(r2[tag]['F'] - p['pool']['F_set'])}
        e = d['abs_err']
        ck(f'G_{tag}_gross_within_{TOL_GROSS_EUR}', max(e['gross'], e['gross_weighted_blocks'], e['gross_s46'],
                                                         e['gross_s46_reweighted']) <= TOL_GROSS_EUR, e)
        ck(f'G_{tag}_I_within_{TOL_I_EUR}', max(e['I'], e['I_master']) <= TOL_I_EUR, [e['I'], e['I_master']])
        ck(f'G_{tag}_TV_within_{TOL_TV_EUR}', max(e['TV'], e['TV_per_node_max']) <= TOL_TV_EUR
           and tv_rec == cb['terminal_value_credit_eur'], [e['TV'], e['TV_per_node_max']])
        ck(f'G_{tag}_F_within_{TOL_F_EUR}', max(e['F'], e['F_pool']) <= TOL_F_EUR
           and f_rec == p['pool']['F_set'], [e['F'], e['F_pool']])
        ck(f'G_{tag}_record_identity_F_eq_I_plus_gross_minus_TV',
           abs(i_rec + g_rec - tv_rec - f_rec) <= TOL_F_EUR, i_rec + g_rec - tv_rec - f_rec)
        d['lattice_instance_sha256_equal'] = (d['lattice_instance_sha256_recorded']
                                              == d['lattice_instance_sha256_here'])
        gate[tag] = d
    for tag in STORAGE_TAGS:
        df_rec = plans[tag]['cb']['total_planning_cost_eur'] - plans['x0']['cb']['total_planning_cost_eur']
        df_here = r2[tag]['F'] - r2['x0']['F']
        gate[f'dF_{tag}_minus_x0'] = {'recorded': df_rec, 'reconstructed': df_here, 'cited': CITED_DF_2PCT[tag],
                                      'abs_err': abs(df_here - df_rec)}
        ck(f'G_dF_{tag}_minus_x0_reproduced_and_matches_citation', abs(df_here - df_rec) <= 2 * TOL_F_EUR
           and abs(df_rec - CITED_DF_2PCT[tag]) <= CITED_TOL_EUR, gate[f'dF_{tag}_minus_x0'])
    cand = results['report']['candidates'][0]
    ck('G_dF_n5_equals_2x_v3_confirmation_dF_set', cand['label'] == 'n5_y2030_p1_e4'
       and abs(cand['confirmation']['dF_set'] - gate['dF_n5_minus_x0']['recorded']) <= 1e-6,
       [cand['confirmation']['dF_set'], gate['dF_n5_minus_x0']['recorded']])
    out['reproduction_gate'] = {
        'tolerances_eur': {'gross': TOL_GROSS_EUR, 'I': TOL_I_EUR, 'TV': TOL_TV_EUR, 'F': TOL_F_EUR,
                           'dF': 2 * TOL_F_EUR, 'citation_rounding': CITED_TOL_EUR},
        'per_plan': gate,
        'all_pass': all(v['ok'] for k, v in CHECKS.items() if k.startswith('G_'))}

    # ---- table
    bars = {tag: p['rec']['bar']['value'] for tag, p in plans.items()}
    steps = {tag: {'terminal_objective_change_abs': p['rec']['rule_ten']['terminal_objective_change_abs'],
                   'terminal_step_over_threshold': p['rec']['rule_ten']['terminal_step_over_threshold']}
             for tag, p in plans.items()}
    y0 = min(pr.years)
    table = []
    for r in RATES:
        row = rows[r]
        scale = max(((1 + PRODUCTION_RATE) / (1 + r)) ** (y - y0) for y in pr.years)
        ent = {'rate': r, 'plans': {}, 'comparisons': {}}
        for tag in plans:
            x = row[tag]
            e = {'I': x['I'], 'gross': x['gross'], 'TV': x['TV'], 'F': x['F'],
                 'I_within_budget': x['within_budget']}
            if tag != 'x0':
                value = row['x0']['gross'] - x['gross'] + x['TV']
                e.update({'dF_vs_x0': x['F'] - row['x0']['F'], 'value': value,
                          'value_gross_only': row['x0']['gross'] - x['gross'],
                          'value_to_cost': value / x['I'], 'value_minus_I': value - x['I'],
                          'value_to_cost_gross_only': (row['x0']['gross'] - x['gross']) / x['I']})
            ent['plans'][tag] = e
        for a, b in (('unit', 'x0'), ('n5', 'x0'), ('n5', 'unit')):
            dfv = row[a]['F'] - row[b]['F']
            bar = (bars[a] + bars[b]) * scale
            ent['comparisons'][f'{a}_minus_{b}'] = {
                'dF': dfv, 'dI': row[a]['I'] - row[b]['I'], 'dgross': row[a]['gross'] - row[b]['gross'],
                'dTV': row[a]['TV'] - row[b]['TV'],
                'resolution_bar_sum_conservative': bar, 'abs_dF_over_bar': abs(dfv) / bar if bar else None,
                'abs_dF_minus_R': abs(dfv) - R_EUR,
                'beyond_R_plus_expert_band': abs(dfv) >= R_EUR + EXPERT_BAND_EUR}
        ent['bar_scale_max_over_years'] = scale
        table.append(ent)
    out['table'] = table
    out['bars'] = {'bar_per_record': bars, 'terminal_steps': steps,
                   'definition': ("bar = max |gross step| over the record's last 10 cycles (record 'bar'); a "
                                  'comparison carries bar_x + bar_y, scaled conservatively by max_y ((1.02/(1+r))^'
                                  '(y-2025)) away from 2 % (the W19 Z3 / W153 convention; the per-year split of a bar '
                                  'is not recorded). R = 10,000 EUR (2x phase) and the Expert band (ruling 3, '
                                  '2026-11-29: comparisons within ~3 kEUR of R are unresolved) are stated for the '
                                  'reader; no classifier is applied here.')}

    # ---- per-block / per-year decomposition of each dF(r)
    decomp = {}
    for a, b in (('unit', 'x0'), ('n5', 'x0'), ('n5', 'unit')):
        per_r = []
        for r in RATES:
            row = rows[r]
            dblk = {k: row[a]['gross_per_block'][k] - row[b]['gross_per_block'][k] for k in blocks[a]}
            by_year_kind = {}
            for k, v in dblk.items():
                bk = blocks[a][k]
                kind = 'TSO' if bk['kind'] == 'TSO' else f"DSO{bk['node_id']}"
                yk = str(bk['year'])
                by_year_kind.setdefault(yk, {}).setdefault(kind, 0.0)
                by_year_kind[yk][kind] += v
            by_year = {yk: sum(v.values()) for yk, v in by_year_kind.items()}
            d_i = row[a]['I'] - row[b]['I']
            d_tv = row[a]['TV'] - row[b]['TV']
            total = d_i + sum(dblk.values()) - d_tv
            dfv = row[a]['F'] - row[b]['F']
            per_r.append({'rate': r, 'dI': d_i, 'minus_dTV': -d_tv, 'dgross_total': sum(dblk.values()),
                          'dgross_by_year': by_year, 'dgross_by_year_and_kind': by_year_kind,
                          'dgross_by_block': dblk, 'sum_of_parts': total, 'dF': dfv,
                          'abs_parts_minus_dF': abs(total - dfv)})
            ck(f'decomp_{a}_minus_{b}_r{r}_sums_to_dF', abs(total - dfv) <= 1e-4, abs(total - dfv))
        decomp[f'{a}_minus_{b}'] = per_r
    out['decomposition'] = decomp

    # ---- break-even (fixed operation)
    und = {tag: {k: b['undiscounted'] for k, b in blocks[tag].items()} for tag in plans}
    ycol = {k: b['year'] for k, b in blocks['x0'].items()}
    # closed form in r (r-free pieces from the 2 % computation; checked against the full path at the four rates)
    cf = {}
    for tag in plans:
        x2 = rows[PRODUCTION_RATE][tag]
        cf[tag] = {'i_undis_by_year': {}, 'tv_base': sum(c['tv_eur'] / c['disc_T'] for c in x2['TV_detail']['cohorts'])}
        for key, c in x2['I_per_cohort'].items():
            y = int(key.split('|')[1])
            cf[tag]['i_undis_by_year'][y] = cf[tag]['i_undis_by_year'].get(y, 0.0) + c['undiscounted_expected_cost_eur']
    horizon = sum(pr.years.values())

    def _F(tag, r):
        g = sum(b['u_unweighted'] * pr.SRP._get_admm_block_weight(_ns(pr, r), b['year'], b['day'])
                for b in blocks[tag].values())
        i_v = sum(v / (1 + r) ** (y - y0) for y, v in cf[tag]['i_undis_by_year'].items())
        return i_v + g - cf[tag]['tv_base'] / (1 + r) ** horizon

    for r in RATES:
        for tag in plans:
            ck(f'closed_form_F_{tag}_r{r}_equals_full_path', abs(_F(tag, r) - rows[r][tag]['F']) <= 1e-6,
               _F(tag, r) - rows[r][tag]['F'])

    def _dF(a, b, r):
        return _F(a, r) - _F(b, r)

    lo, hi, step = BREAK_EVEN_SCAN
    n_steps = int(round((hi - lo) / step))
    grid = [lo + i * step for i in range(n_steps + 1)]
    be = {}
    for a, b in (('unit', 'x0'), ('n5', 'x0'), ('n5', 'unit')):
        vals = [_dF(a, b, r) for r in grid]
        roots = []
        for i in range(len(grid) - 1):
            if vals[i] == 0.0 or (vals[i] < 0) != (vals[i + 1] < 0):
                xl, xh, fl = grid[i], grid[i + 1], vals[i]
                for _ in range(60):
                    xm = 0.5 * (xl + xh)
                    fm = _dF(a, b, xm)
                    if (fm < 0) == (fl < 0):
                        xl, fl = xm, fm
                    else:
                        xh = xm
                roots.append(0.5 * (xl + xh))
        signs = [('-' if _dF(a, b, r) < 0 else '+') for r in RATES]
        be[f'{a}_minus_{b}'] = {'signs_at_rates': dict(zip([str(r) for r in RATES], signs)),
                                'sign_changes_within_0_to_8pct': len(set(signs)) > 1,
                                'roots_fixed_operation': roots,
                                'roots_within_0_to_8pct': [x for x in roots if 0.0 <= x <= 0.08],
                                'scan': {'lo': lo, 'hi': hi, 'step': step}}
    out['break_even'] = be
    out['break_even_note'] = ('Roots of the fixed-operation dF(r) (closed form in r: the dispatch, the terminal SoH and '
                              'x held at the 2 % record). Scanned on [0, 50 %] in 0.05 pp steps, refined by bisection. '
                              'A root outside [0, 8 %] is an extrapolation of the same closed form, beyond the asked '
                              'grid. Stated as fixed-operation; see the caveat for its one-sidedness.')

    # ---- undiscounted pieces (r-free) for the formula
    out['undiscounted_inputs'] = {
        tag: {'gross_undiscounted_per_year': {str(y): sum(v for k, v in und[tag].items() if ycol[k] == y)
                                              for y in pr.years},
              'I_undiscounted_per_cohort': rows[PRODUCTION_RATE][tag]['I_per_cohort'],
              'TV_cohorts_at_2pct': rows[PRODUCTION_RATE][tag]['TV_detail']['cohorts']}
        for tag in plans}
    out['tv_terminal_discount_by_rate'] = {str(r): rows[r]['x0']['TV_detail']['disc_T'] for r in RATES}

    # ---- old tables: definition and source
    w19 = _load(W19_OUT['path'], W19_OUT['manifest'])
    w153 = _load(W153_OUT['path'], W153_OUT['manifest'])
    INPUTS[MANUSCRIPT_TEX] = _sha(MANUSCRIPT_TEX)
    z3 = w19['Z3']
    w153d = w153['result']
    out['old_tables'] = {
        'W19_Z3': {'source': f"{W19_OUT['path']} Z3 (script {W19_OUT['script']}, commit {W19_OUT['commit']}); cited in "
                             f"{W19_OUT['report']}",
                   'formula': z3['formula'], 'I_x_eur': z3['I_x_eur'], 'I_x_source': z3['I_x_source'],
                   'rows': [{'rate': x['rate'], 'V': x['V'], 'value_to_cost': x['value_to_cost']} for x in z3['table']],
                   'instance': ('SRP1 single-scenario, 1x flexibility price, Phase A: unit n7 0.25 MVA / 1 MWh installed '
                                '2025 (eval 7eb1ce62) vs x0 (eval 7aa017f0); pre-TV objective')},
        'W153_settled_row': {'source': f"{W153_OUT['path']} result.table (script {W153_OUT['script']})",
                             'formula': w153d['formula'],
                             'rows': [{'rate': x['rate'], 'V': x['V'], 'I': x['I'], 'value_to_cost': x['value_to_cost'],
                                       'value_minus_I': x['value_minus_I']} for x in w153d['table']],
                             'instance': ('SRP1 single-scenario, 1x, settled: unit n7_4h_e1 eval 3f084f2f vs x0 eval '
                                          'd110bd1a')},
        'manuscript': {'file': MANUSCRIPT_TEX, 'sha256': INPUTS[MANUSCRIPT_TEX],
                       'table': ('tab:res_year_ladder panel (b) "Discount rate, installation in 2025" (Table 15 before '
                                 'the round-8 renumbering, Table 11 after): Value 277.1 / 253.5 / 225.2 / 203.4 kEUR, '
                                 'Value - I -40.8 / -64.4 / -92.7 / -114.6 kEUR, I = 318.0 kEUR paid in 2025 -- the '
                                 'W153 settled row; the 0.905 / 0.823 / 0.726 / 0.651 value-to-cost figures are the '
                                 'W19 Z3 row (Addendum 28 report, REVISION_CONTEXT l.484)')},
        'definition_common': ('value(r) = sum_y [Q_y(x0) - Q_y(x)]_undiscounted / (1 + r)^(y - 2025) (gross, settlement '
                              'excluded); value_to_cost(r) = value(r) / I(x); I(x) paid in 2025, constant in r; no '
                              'terminal-value term (the old unit installs in 2025: its remaining calendar life at the '
                              'terminal date is 0, so its credit is 0 under convention (i))'),
        'new_vs_old_definition': ('IDENTICAL for the unit n7_y2025_p0.25_e1 (installed 2025: I constant in r, TV = 0). '
                                  'For n5_y2030_p1_e4 the asked definition differs in two places, both forced by the '
                                  'plan: I(r) is discounted from 2030 (I(r) = I_undiscounted / (1 + r)^5), and value '
                                  'adds TV(r). value_to_cost_gross_only = [gross(x0) - gross(x)] / I(r) is reported '
                                  'beside it. The old rows are a different instance (SRP1 single scenario, 1x, the '
                                  'pre-S56 objective) and are not numerically comparable with these 2x EV rows.')}

    # ---- the formula and the caveat (preserved in the output)
    out['formula'] = {
        'objective_convention': ('F = I(x) + gross_operational_cost - TV credit, EUR of total discounted planning cost '
                                 '(TV convention (i), the production reporting expression; gross settlement-excluded in '
                                 'full); dF(x - x0) = F(x) - F(x0); value = gross(x0) - gross(x) + TV(x) = I(x) - dF'),
        'gross': ('gross(x; r) = sum_b u_b(x) * w_b(r); u_b = sum over ' + ' + '.join(GROSS_COMPONENTS) +
                  " of the block's 'unweighted' level in component_levels_terminal.json (the 2 % record, cycle 300); "
                  'w_b(r) = shared_resources_planning._get_admm_block_weight(ns_r, y, d) = num_years[y] * num_days[d] / '
                  '(1 + r)^(y - 2025) (shared_resources_planning.py l.3958-3961): ONE discount factor per '
                  'representative year applied to its 5 years (W19 Z3 production_convention)'),
        'I': ('I(x; r) = sum_n sum_y (1 + r)^-(y - 2025) sum_m omega_m (c^S_{m,y} P_{n,y} + c^E_{m,y} E_{n,y}) -- the '
              'master investment_cost (shared_energy_storage_data.py l.391-406), p516_lattice.GeneralLattice.'
              'investment_cost (l.253) on the case with DiscountFactor = r; c undiscounted from SRP1_ESS.xlsx (production '
              'reader). r enters through the installation-year factor only: n7_y2025 has factor 1 (I constant in r); '
              'n5_y2030 has (1 + r)^-5.'),
        'TV': ('TV(x; r) = sum over cohorts alive in the terminal block of disc_T(r) * f * cbar^E(y_inv) * rlf(y_inv) * '
               '[floor * E_rated + (1 - floor) * (E_avail_T - soh_min * E_rated) / (1 - soh_min)] -- '
               'shared_energy_storage_data._build_terminal_salvage_value_expression (l.958-999) with '
               '_get_terminal_discount_factor (l.1074-1076): disc_T(r) = (1 + r)^-H, H = sum of num_years = 15 '
               '(terminal date 2040). r enters ONLY through disc_T: cbar^E(y_inv) = sum_m omega_m c^E_{m,y_inv} is the '
               'UNDISCOUNTED expected installation-year energy cost (_get_expected_energy_investment_cost l.1089), '
               'rlf = max(t_cal - age_at_terminal, 0) / t_cal (_get_remaining_calendar_life l.1079; 2025: 0, 2030: '
               '1/3, 2035: 2/3), and E_avail_T = E_rated * SoH_T from the record (fixed operation). Convention (i): '
               'f = 1, floor = 0, soh_min = 0.70 (SRP1_ESS_Params.json salvage_value / ageing).'),
        'F': 'F(x; r) = I(x; r) + gross(x; r) - TV(x; r)',
        'value': ('value(x; r) = gross(x0; r) - gross(x; r) + TV(x; r); value_to_cost = value / I(x; r); '
                  'value - I = -dF(x - x0; r)'),
    }
    out['caveat_fixed_operation'] = (
        'Operation is fixed at the 2 %-optimised dispatch of each record (dispatch, interface flows, ESS throughput, '
        'SoH path and terminal SoH unchanged); only the weights move. Degradation and the TV term couple the years of a '
        'storage plan, so re-optimising at r could change its dispatch. ONE-SIDEDNESS: r enters production only '
        'through objective weights (block annualisation in _get_admm_block_weight, the terminal discount in the '
        'salvage term, and the investment annualisation, which is constant for a fixed plan); the operational '
        'feasible set O(x) of a fixed plan does not depend on r (the only other use of the rate is the investment '
        'budget row, which constrains x, not operation). Hence for each plan F*(x; r) = min over o in O(x) of F(x, o; '
        'r) <= F(x, o_2; r) = F_fixed(x; r), because the 2 % dispatch o_2 is feasible at every r: the fixed-operation '
        'F(r) is an UPPER BOUND on each plan\'s own re-optimised F(r) (for a global minimiser; equality at r = 2 %). '
        'A difference of two upper bounds has no sign guarantee in general (n5 - unit: none). Against x0 the bound is '
        'one-sided: x0 holds no storage (no cohort, no ageing cell, I = TV = 0), so its operational problem separates '
        'into the 12 (year, day) blocks, each re-weighted by a positive constant, whose minimisers do not move; F*(x0; '
        'r) = F_fixed(x0; r) and therefore dF*(x - x0; r) <= dF_fixed(x - x0; r). A negative fixed-operation dF vs x0 '
        'stays negative under re-optimisation; a positive one is indeterminate; a fixed-operation break-even rate r* '
        'vs x0 is a LOWER bound on the re-optimised one. Limits of the argument: the 2 % operation is an ADMM terminal '
        'iterate (consensus residuals small but non-zero; bars above), not an exact optimum, and the AC operational '
        'problem is non-convex, so a re-run at r by a local method need not attain the global minimum the bound '
        'refers to.')
    out['rate_statement'] = 'Production rate stays 2 % (case DiscountFactor); the other rates are a sensitivity, not tuned.'
    out['budget_note'] = ('I(x; r) is checked against B = budget (production admissibility uses the same discounted '
                          'I): a plan with I(r) > B would be inadmissible in a search at that rate.')
    return out


# ======================================================================================================================
#  run
# ======================================================================================================================
def _guards_report():
    return {name: {'counts': dict(g.counts), 'verify_0_failures': g.verify(0)} for name, g in GUARDS}


def _print(out):
    gate = out['reproduction_gate']
    for tag, d in gate['per_plan'].items():
        _log(f"GATE {tag}: {json.dumps(d.get('abs_err'), default=str)}")
    _log(f"GATE all_pass {gate['all_pass']}")
    for ent in out['table']:
        r = ent['rate']
        for tag, e in ent['plans'].items():
            extra = ''
            if tag != 'x0':
                extra = (f" dF_vs_x0 {e['dF_vs_x0']:,.2f} value {e['value']:,.2f} value/I {e['value_to_cost']:.4f} "
                         f"(gross-only {e['value_to_cost_gross_only']:.4f})")
            _log(f"r {r:.2f} {tag}: I {e['I']:,.2f} gross {e['gross']:,.2f} TV {e['TV']:,.2f} F {e['F']:,.2f} "
                 f"budget_ok {e['I_within_budget']}{extra}")
        for k, c in ent['comparisons'].items():
            _log(f"r {r:.2f} {k}: dF {c['dF']:,.2f} = dI {c['dI']:,.2f} + dgross {c['dgross']:,.2f} - dTV "
                 f"{c['dTV']:,.2f}; bar {c['resolution_bar_sum_conservative']:.2f}; beyond R+3k "
                 f"{c['beyond_R_plus_expert_band']}")
    for k, v in out['break_even'].items():
        _log(f"BREAK-EVEN {k}: signs {v['signs_at_rates']} roots {v['roots_fixed_operation']}")


def main(out_dir=None):
    t0 = time.time()
    out_dir = out_dir or os.path.join(REPO, OUT_DIR_REL)
    if not os.path.isdir(out_dir):
        raise RuntimeError(f'{out_dir} must exist (created by the launch command, which writes the logs there)')
    for n in (OUT_JSON, OUT_MAN):
        if os.path.exists(os.path.join(out_dir, n)):
            raise RuntimeError(f'{n} exists in {out_dir}: write-once, refusing')
    head = _git(['rev-parse', 'HEAD']).strip()
    porcelain = _git(['status', '--porcelain', '--untracked-files=no'])
    _log(f'{STAGE}; git HEAD {head}; tracked changes: {porcelain.strip() or "none"}')
    doc = {'stage': STAGE, 'git_HEAD': head, 'git_status_porcelain_tracked': porcelain,
           'script': {'path': os.path.basename(__file__), 'sha256': _sha(os.path.basename(__file__))},
           'authority': ['TASKS.md "S56 final order (author, 2026-12-03)" item D2',
                         'PLANNER_BRIEF_2026-09-13.md Addendum 28 (discount ruling: re-weight at fixed operation)'],
           'rates': list(RATES), 'production_rate': PRODUCTION_RATE, 'started_utc': _utc()}
    result, error = None, None
    try:
        result = compute()
    except Exception:
        error = traceback.format_exc()
        _log(f'ERROR:\n{error}')
    guards = _guards_report()
    failed = [k for k, v in CHECKS.items() if not v['ok']]
    pickle_ok = PICKLE_COUNTS == {'load': 0, 'loads': 0}
    ok = (error is None and not failed and pickle_ok and all(not v['verify_0_failures'] for v in guards.values()))
    doc.update({'result': result, 'checks': CHECKS, 'n_checks': len(CHECKS), 'failed_checks': failed, 'error': error,
                'solve_profile_guards': guards, 'pickle_guard': dict(PICKLE_COUNTS), 'all_pass': ok,
                'ended_utc': _utc(), 'wall_s': time.time() - t0, 'inputs_sha256': dict(sorted(INPUTS.items()))})
    with open(os.path.join(out_dir, OUT_JSON), 'x') as handle:
        GRIO.dump(doc, handle, indent=1)
    if result is not None:
        _print(result)
    _log(f'checks {len(CHECKS) - len(failed)}/{len(CHECKS)}; failed {failed}; pickle {PICKLE_COUNTS}; guards '
         f"{({k: v['verify_0_failures'] for k, v in guards.items()})}; inputs {len(INPUTS)}; wall {time.time() - t0:.1f} s")
    _log(f'all_pass {ok}')
    for _n, g in reversed(GUARDS):
        g.uninstall()
    pickle.load, pickle.loads = _PICKLE_ORIG
    sys.exit(0 if ok else 1)


def write_manifest():
    out_dir = os.path.join(REPO, OUT_DIR_REL)
    if os.path.exists(os.path.join(out_dir, OUT_MAN)):
        raise RuntimeError(f'{OUT_MAN} exists: write-once, refusing')
    with open(os.path.join(out_dir, OUT_JSON)) as handle:
        inputs = json.load(handle)['inputs_sha256']
    files = [os.path.basename(__file__)] + [os.path.join(OUT_DIR_REL, n) for n in (OUT_JSON,) + LAUNCH_LOGS]
    man = {rel: _sha(rel) for rel in files}
    man.update(inputs)
    with open(os.path.join(out_dir, OUT_MAN), 'x') as handle:
        GRIO.dump(dict(sorted(man.items())), handle, indent=1)
    guards = _guards_report()
    _log(f'manifest: {len(man)} entries ({len(files)} produced, {len(inputs)} inputs); guards '
         f"{({k: v['verify_0_failures'] for k, v in guards.items()})}; pickle {PICKLE_COUNTS}")
    ok = PICKLE_COUNTS == {'load': 0, 'loads': 0} and all(not v['verify_0_failures'] for v in guards.values())
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    if '--manifest' in sys.argv[1:]:
        write_manifest()
    elif '--out-dir' in sys.argv[1:]:   # dry runs only (e.g. a scratch directory); the default is OUT_DIR_REL
        main(os.path.abspath(sys.argv[sys.argv.index('--out-dir') + 1]))
    else:
        main()
