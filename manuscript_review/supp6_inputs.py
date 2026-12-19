#!/usr/bin/env python3
"""Supplementary material v6, sections S1-S4 (input data and numerical settings). ZERO SOLVES.

WHAT IT WRITES (only under the output directory, default manuscript_review/supplement_v6_build/parts/inputs_v2/;
the first build, parts/inputs/ (d906a2f9), is kept unchanged and is reproduced by this script at that commit):
    s1.tex ... s4.tex     LaTeX fragments, each starting with \\section{...}; labels sec:supp-s1 ... and tab:supp-...
                          (cross-references by \\ref, never a hard-coded "S1" / "Table S3"). Packages used: booktabs,
                          longtable, graphicx, amsmath, amssymb, array, caption. Figures are included by bare file name
                          (the assembler sets \\graphicspath to figures/).
    figures/*.pdf         every figure regenerated (the earlier PDFs show the ensemble mean +- std of an older scenario
                          configuration, so none is reusable unchanged); deterministic PDFs (no creation date).
    csv/S1_*.csv ...      full-precision data behind every table and figure (repr of the stored float).
    provenance.json       every CSV column and every table cell -> source path + sha256 + key / column; the formulas.
    checks.json           every check of this build (all must hold; exit 1 otherwise).
The directory must be absent or hold nothing but build_stdout.log / build_stderr.log (the launch logs).
``--out-dir DIR`` writes the same bytes into a scratch DIR OUTSIDE the repository (determinism check).

HOW THE NUMBERS ARE OBTAINED (nothing is typed; values that come from a document are cross-checked against it).
  * Scenario arrays: production's own read of the scenario-set instance (the 3 x 3 derived case the scenario-set
    evaluations used), through p515_s44_scale_measurement.read_planning_from_derived_case, with a pass-through capture
    hook (p515_s56_ev_injection.ScenarioPointHook) at the production scenario-checksum point; the checksum must equal
    the instance record's.
  * Expected profiles: production's read of the expected-profile instance with the committed profiles injected
    (the route every expected-profile evaluation used), asserted with p515_s56_ev_injection.assert_ev_arrays
    (post_read, with the recorded checksum); the injected arrays must equal, bitwise, the probability-weighted means
    of the scenario arrays (p515_s56_expected_profiles.compute_means) and the committed profiles file.
  * Base profiles and network data: manuscript_review/gen_supplement.build_appendices_B_D (production readers;
    imported, never edited); the rows reused must equal the v5 supplement's CSV entries.
  * Numerical settings: the parameter files as production reads them (planning.params / network params / ESS params
    of the reads), the code constants (module attributes + file:line), and the frozen campaign specifications of the
    expected-profile phase and the scenario-set evaluations (JSON key paths). kappa^E and the median block weight are
    computed with production's functions on both reads and checked against the tracked scenario-set child log.

GUARDS. SolveProfileGuard(permitted=()) installed BEFORE any project import; pickle.load / pickle.loads blocked for the
whole run; every guard (this script's and those installed by the imported modules) verified at exactly 0 solves and
0 process launches. Refuses to run beside another copy of itself. Run attached with both streams captured:
    mkdir -p manuscript_review/supplement_v6_build/parts/inputs_v2 && \\
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/supp6_inputs.py \\
        > manuscript_review/supplement_v6_build/parts/inputs_v2/build_stdout.log \\
        2> manuscript_review/supplement_v6_build/parts/inputs_v2/build_stderr.log
--v9-draft1 (supplement v9 draft 1, task W-v9a): the inputs_v7 part into manuscript_review/supplement_v9_build/parts/
inputs_v7/: the new S1-S4 text only (build_v9_draft1); every CSV and figure copied byte for byte from inputs_v6, no
production read, nothing regenerated or resampled.
Exit: 0 = written and every check holds; 1 = precondition, guard or check failure.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(REPO)
os.environ.setdefault('MPLBACKEND', 'Agg')

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402  (pyomo only)

GUARD = SolveProfileGuard(permitted=(), label='supplement v6 S1-S4 inputs builder (never solves)').install()

import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('supp6_inputs: pickle.load called -- no model loads are permitted')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('supp6_inputs: pickle.loads called -- no model loads are permitted')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402
from contextlib import contextmanager, redirect_stdout  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import pyomo.version as PYOMO_VERSION  # noqa: E402
import gate_result_io as GRIO  # noqa: E402
import gen_supplement as GS  # noqa: E402  (installs its own permitted=() guard; build_appendices_B_D, fmt, helpers)
import definitions as DEF  # noqa: E402
import network as NET  # noqa: E402
import model_construction_helpers as MCH  # noqa: E402
import shared_energy_storage_data as ESSD  # noqa: E402
import shared_resources_planning as SRP  # noqa: E402
import p515_s44_scale_measurement as S  # noqa: E402  (production read of a derived case)
import p515_s56_expected_profiles as AA  # noqa: E402  (snapshot / compute_means; installs its own permitted=() guard)
import p515_s56_ev_injection as EVI  # noqa: E402

pickle.load, pickle.loads = _blocked_load, _blocked_loads   # re-bound after the imports

# ======================================================================================================================
#  constants
# ======================================================================================================================
SCRIPT_REL = os.path.join('manuscript_review', 'supp6_inputs.py')
# inputs_v2 (Sup-C2): euro sign in the LaTeX and the figure axes, figure legend = the drawing; parts/inputs/ kept
OUT_DEFAULT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'inputs_v2')
# ---- inputs_v3 (supplement v8 draft, the author's order of 2026-12-12; Planner rulings for the build): --v8-base-level
# draws the flexibility-price figure (Fig. S2) and writes the flexibility rows of S1_market_scenarios.csv at the base
# price level of the paper (1x) = the base-level evaluations' multiplier (read from the frozen phase specification of
# the base-level search, never typed) x the arrays of the instances, with production's own arithmetic
# (p515_s44_campaign_harness._scaled_cost_flex); S1 says so; the CSV states the level in a column. Every other output
# (s2-s4, every other CSV and figure) is asserted byte-identical to inputs_v2. Off by default: the default run
# reproduces inputs_v2 byte for byte.
V8_OUT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'inputs_v3')
V8 = False
V8_MULT_KEYS = ('/harness/by_depth/settled/entry_options/flex_price_multiplier',
                '/harness/by_depth/exit/entry_options/flex_price_multiplier')
V8_BASE_RECORD = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                              '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x', 'evaluation_record.json')
V8_SPOT = (('Spring', 0), '48.90', '97.80')     # the Planner's spot value (task W-v8a): expected 2025 profile, h00
V8_CHANGED = {'s1.tex', 'csv/S1_market_scenarios.csv', 'figures/S1_flexibility_prices_2025.pdf'}
# ---- inputs_v4 (supplement v8 draft 2, task W-v8c; author decision 1 on the v8 draft report 9953539c): --v8-draft2
# = --v8-base-level plus the author's S1 wording ("Flexibility procurement prices are based on profiles from the ATTEST
# project repository, scaled to the base level of the case study (1x)"; the 0.5x / x2 sentence removed) and the
# flexibility rows of S1_market_base_profiles.csv at the base level (1x) = the same multiplier (read, never typed) x
# the values of the data, labelled so in its column description; wholesale rows unchanged. Every other output is
# asserted byte-identical to inputs_v3 (draft 1). Off by default: --v8-base-level reproduces inputs_v3 byte for byte.
V8D2 = False
V8D2_OUT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'inputs_v4')
V8D2_CHANGED = {'s1.tex', 'csv/S1_market_base_profiles.csv'}
# ---- inputs_v5 (supplement v8 draft 3, task W-v8e; Planner ruling R1 on the draft-2 report): --v8-draft3 = --v8-draft2
# with the price_level column description of S1_market_scenarios.csv in the author's form (ruling 4 of 12 Dec applied
# to the data dictionary): "the base price level of the paper (1x)" plus the uniform scaling of the other levels, no
# "multiplied by 2". Only the description changes (provenance.json); every other output is asserted byte-identical to
# inputs_v4 (draft 2). Off by default: --v8-draft2 reproduces inputs_v4 byte for byte.
V8D3 = False
V8D3_OUT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'inputs_v5')
V8D3_LEVEL_DESC = ('flexibility rows: the base price level of the paper (1x); the levels 0.5x, 0.75x and 1.5x scale '
                   'these values uniformly; energy rows: empty (wholesale prices are not scaled)')
# ---- inputs_v6 (supplement v8 draft 4, task W-v8f; the draft-4 changes are all in the results part): --v8-draft4 =
# --v8-draft3, its own output directory; every output (CSVs, figures, fragments) and every file description of
# provenance.json is asserted identical to inputs_v5 (draft 3). Off by default: --v8-draft3 reproduces inputs_v5.
V8D4 = False
V8D4_OUT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'inputs_v6')
# ---- inputs_v7 (supplement v9 draft 1, task W-v9a; author order of 2026-12-19, Overleaf 43f4a56): --v9-draft1 writes
# the new S1-S4 text (the external proposal JES_S1-S4 with the Planner's corrections C1-C3) into the v9 draft's own
# build path. NOTHING IS READ FROM PRODUCTION AND NOTHING IS REGENERATED: every CSV and figure is copied byte for byte
# from inputs_v6 (each asserted = inputs_v6's provenance sha256, inputs_v6 committed and clean); the table and figure
# environments of the fragments are inputs_v6's s1-s4.tex verbatim, with the three re-worded captions replaced (each
# old caption asserted = inputs_v6's provenance caption and replaced exactly once); the values in the prose are read
# from inputs_v6's CSVs (growth rates, transformer ratings, loads, scenario counts, S4 settings rows) and from
# definitions.EQUALITY_TOLERANCE, never typed. Off by default: no other mode reaches build_v9_draft1.
V9D1 = False
V9D1_OUT = os.path.join('manuscript_review', 'supplement_v9_build', 'parts', 'inputs_v7')
V9D1_SRC = V8D4_OUT
V9D1_CAPTIONS = {     # label -> (inputs_v6 caption, v9 draft 1 caption); '{n_joint}' = market x operating scenarios
    'tab:supp-adn-res-generators': ('RES generators of the ADNs and installed capacity in each representative year.',
                                    'Renewable generators in each ADN and their installed capacities by '
                                    'representative year.'),
    'tab:supp-adn-loads': ('Flexible loads of the ADNs (identical in the three ADNs): bus and flexible-load ratio.',
                           'Load locations and flexible-load allocation ratios common to the three ADNs.'),
    'tab:supp-numerical-settings': ('Numerical settings of the evaluations. Where the expected-profile evaluations and '
                                    'the evaluations under the scenario set differ, both values are given.',
                                    'Numerical settings of the evaluations with expected profiles and with '
                                    '{n_joint} joint scenarios.'),     # Planner correction C2
}
V9D1_WORDS = {3: 'three', 6: 'six', 9: 'nine', 10: 'ten'}
EURO_PROVIDE = r'\providecommand{\euro}{\texteuro}% euro sign; a definition in the preamble takes precedence'
LAUNCH_LOGS = {'build_stdout.log', 'build_stderr.log'}

INST = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'instances_v1')
SP_CASE = os.path.join(INST, 'SRP1__s56_srp1grid_3x3.json')
SP_CASE_SHA = '71d348492a31daa3b203459a52e97209f68fe61ff9d1e2e299f1c576eafc64e1'
SP_RECORD = os.path.join(INST, 'instance_record.json')
EV_CASE = os.path.join(INST, 'SRP1__s56_srp1grid_3x3_ev.json')
EV_PROFILES = os.path.join(INST, 'SRP1__s56_srp1grid_3x3_ev_profiles.json')
EV_RECORD = os.path.join(INST, 'ev_instance_record.json')
BUILD_INSTANCES = os.path.join(INST, 'build_instances.json')
S56 = os.path.join('data', 'SRP1', 'Results', 'P515S56')
PHASE_SPEC = os.path.join(S56, 'phase2x_ev_v3', 'phase_spec_600bbceb.json')
PILOT_SPEC = os.path.join(S56, 'pilot_ev_v1', 'pilot_spec_92547279.json')
SP_SPEC = os.path.join(S56, 'sp2x_v1', 'frozen_sp2x_spec_v2_754cf849.json')
SP_COMPARE = os.path.join(S56, 'sp2x_v1', 'compare_n5_vs_x0', 'sp_compare.json')
SP_CHILD_LOG = os.path.join(S56, 'sp2x_v1', 'campaign_s56sp2x_v2_x0', 'evals', 'b2e0028cc638bb44_x0_sp2x',
                            'child_stdout.log')
W159 = os.path.join('data', 'SRP1', 'Results', 'P515S53', 'w159_closing_reads', 'w159_closing_reads.json')
SRP1_PARAMS = os.path.join('data', 'SRP1', 'SRP1_params.json')
ESS_PARAMS = os.path.join('data', 'SRP1', 'SharedESS', 'SRP1_ESS_Params.json')
V5_ZIP = os.path.join('manuscript_review', 'supplement_v5', 'SRP1_supplement_v5_d2fa2172.zip')
MANUSCRIPT = os.path.join('manuscript', '6a67305f25e8348fb71380c3', 'main.tex')
TN = GS.TN
ADNS = GS.ADNS                                       # (('case33_1', 5), ('case33_2', 7), ('case33_3', 9))
ADN_OF_HOLDER = {f'DSO{k}': (n, k) for n, k in ADNS}
YEARS = (2025, 2030, 2035)
DAYS = ('Spring', 'Summer', 'Autumn', 'Winter')
FIG_YEAR = 2025
HOURS = [f'h{h:02d}' for h in range(24)]
GEN_LABEL = {DEF.GEN_CONV: 'Conventional', DEF.GEN_RES_WIND: 'Wind', DEF.GEN_RES_SOLAR: 'Solar PV'}
JSON_GEN_LABEL = {'CONV': 'Conventional', 'WIND': 'Wind', 'PV': 'Solar PV'}
N_SCEN = 3
N_TABLES_EXPECTED = 4      # the manuscript cites "Table S5" for the first table of S5: S1-S4 hold exactly four tables

CHECKS = []
SOURCES = {}               # rel path -> sha256 (every input read)


def _log(msg):
    print(f'[supp6_inputs] {msg}', flush=True)


def _ck(name, ok, expected=None, observed=None):
    ok = bool(ok)
    CHECKS.append({'check': name, 'ok': ok, 'expected': expected, 'observed': observed})
    _log(f'{"PASS" if ok else "FAIL"}  {name}' + ('' if ok else f'  expected={expected!r} observed={observed!r}'))
    return ok


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _src(rel):
    """Register an input file and return its sha256."""
    if rel not in SOURCES:
        with open(os.path.join(REPO, rel), 'rb') as h:
            SOURCES[rel] = _sha_bytes(h.read())
    return SOURCES[rel]


def _json(rel):
    _src(rel)
    with open(os.path.join(REPO, rel), encoding='utf-8') as h:
        return json.load(h)


def jwalk(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from jwalk(v, f'{path}/{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from jwalk(v, f'{path}/{i}')
    else:
        yield path, obj


def jget(rel, path):
    """Value at a '/'-separated key path of a JSON file; returns (value, source record)."""
    d = _json(rel)
    cur = d
    for part in path.strip('/').split('/'):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur, {'path': rel, 'sha256': _src(rel), 'key': path}


def jsubtree_paths(rel, suffix):
    """Every leaf path of a JSON file ending in `suffix`, with its value."""
    return [(p, v) for p, v in jwalk(_json(rel)) if p.endswith(suffix)]


def code_line(rel, pattern):
    """The single line of `rel` matching `pattern` -> source record with line number and text."""
    with open(os.path.join(REPO, rel), encoding='utf-8') as h:
        lines = h.read().split('\n')
    hits = [(i + 1, ln) for i, ln in enumerate(lines) if re.search(pattern, ln)]
    if len(hits) != 1:
        raise RuntimeError(f'{rel}: pattern {pattern!r} matched {len(hits)} lines')
    return {'path': rel, 'sha256': _src(rel), 'line': hits[0][0], 'text': hits[0][1].strip()}


def fmt(v):
    return GS.fmt(v)


def csv_bytes(header, rows):
    return GS.csv_bytes(header, rows)


def _bitwise(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


# ======================================================================================================================
#  production reads
# ======================================================================================================================
class _Stages:
    @contextmanager
    def stage(self, _name):
        yield


def capture_meta(planning):
    """Device metadata at the checksum point: per holder / year / day, the generators and loads production built."""
    meta = {}
    for hname, holder in EVI.holders(planning):
        for year in sorted(holder.years):
            for day in holder.days:
                net = holder.network[year][day]
                meta[(hname, int(year), str(day))] = {
                    'baseMVA': float(net.baseMVA),
                    'generators': [(i, int(g.gen_id), int(g.bus), int(g.gen_type), float(g.pmax))
                                   for i, g in enumerate(net.generators)],
                    'loads': [(i, int(ld.load_id), int(ld.bus)) for i, ld in enumerate(net.loads)],
                }
    return meta


def production_read(case_rel, label, profiles=None):
    tmp = tempfile.mkdtemp(prefix=f'supp6_read_{label}_')
    snaps, metas, point_checks = [], [], []

    def on_point(planning):
        snaps.append(AA.snapshot(planning))
        metas.append(capture_meta(planning))
        if profiles is not None:
            try:
                point_checks.append(EVI.assert_ev_arrays(planning, profiles, point='checksum'))
            except EVI.EvInjectionMismatch as exc:
                point_checks.append({'ok': False, 'error': str(exc)[:2000]})

    hook = EVI.ScenarioPointHook(profiles=profiles, on_point=on_point).install()
    stream = io.StringIO()
    try:
        with redirect_stdout(stream):
            planning = S.read_planning_from_derived_case({'derived_case': {'path': case_rel}}, tmp, _Stages())
    finally:
        hook.uninstall()
        shutil.rmtree(tmp, ignore_errors=True)
    text = stream.getvalue()
    if hook.calls != 1 or len(snaps) != 1:
        raise RuntimeError(f'{label}: checksum hook called {hook.calls} times (expected 1)')
    rec = {'case_path': case_rel, 'case_sha256': _src(case_rel),
           'scenario_checksum': planning.scenario_metadata['combined_scenario_checksum'],
           'production_stdout_sha256': _sha_bytes(text.encode('utf-8')),
           'production_stdout_lines': text.count('\n'), 'injection': hook.inject_counts,
           'assertion_at_checksum_point': point_checks}
    _log(f'{label} read: checksum {rec["scenario_checksum"]}, {rec["production_stdout_lines"]} production stdout lines')
    return planning, snaps[0], metas[0], rec


# ======================================================================================================================
#  LaTeX helpers
# ======================================================================================================================
def tex_sci(v):
    """1e-05 -> $10^{-5}$, 5e-4 -> $5\\times10^{-4}$."""
    v = float(v)
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if abs(m - round(m)) < 1e-9:
        m = int(round(m))
    else:
        m = float(f'{m:.6g}')
    return f'$10^{{{e}}}$' if m == 1 else f'${m}\\times10^{{{e}}}$'


def plain_sci(v):
    v = float(v)
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    m = int(round(m)) if abs(m - round(m)) < 1e-9 else float(f'{m:.6g}')
    return f'1e{e}' if m == 1 else f'{m}e{e}'


def tex_int(v):
    """93635360 -> 93{,}635{,}360."""
    s = f'{int(round(v)):,}'
    return s.replace(',', '{,}')


def tex_cap(v):
    v = float(v)
    return f'{v:.0f}' if v == int(v) else f'{v:.2f}'


TEX_FORBIDDEN = [
    (r'n\d+_y\d{4}', 'plan code'),
    (r'(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])\b[0-9a-f]{8,}\b', 'hash / key'),
    (r'(?:[\w.-]+/){2,}[\w.-]+|[\w-]+/[\w-]+\.[a-z]{2,4}\b', 'file path'),
    (r'\.(py|json|xlsx|pkl|log|md)\b', 'file name'),
    (r'\b[a-z][a-z0-9]*_[a-z0-9_]+\(', 'function name'),
    (r'\b_[a-z][a-z0-9_]+\b', 'private name'),
    (r'Addendum', 'Addendum'), (r'\b[Rr]uling', 'ruling'), (r'\bW\d{2,3}\b', 'task code'), (r'\bspecs?\b', 'spec'),
    (r'phase2x', 'phase2x'), (r'P5\.15', 'P5.15'), (r'\bS56\b', 'S56'), (r'\bExpert\b', 'Expert'),
    (r'\bPlanner\b', 'Planner'), (r'\bESSO\b', 'ESSO'), (r'\bSRP1\b', 'case name'), (r'case33|case9', 'case name'),
    (r'\bEV\b', 'EV'), (r'\bSP\b', 'SP'), (r'\bAA\b', 'AA'), (r'\bx0\b', 'x0'), (r'\bDSO\d\b', 'holder code'),
    (r'independent_units|cohort_formulation', 'code option'),
]


def scan_text(text, where):
    hits = []
    for pat, what in TEX_FORBIDDEN:
        for m in re.finditer(pat, text):
            hits.append({'where': where, 'what': what, 'match': m.group(0)})
    return hits


# ======================================================================================================================
#  figures
# ======================================================================================================================
SCEN_STYLES = (':', '--', '-.')


def _axes_style(ax):
    xt = np.arange(0, 24, 4)
    ax.set_xticks(xt)
    ax.set_xticklabels([f'{h:02d}:00' for h in xt], fontsize=10)
    ax.set_xlim(0, 23)
    ax.grid(True)
    ax.tick_params(axis='y', labelsize=10)


def plot_seasons(path, panels, ylabel, quantities):
    """panels: season -> list of (quantity label, scenario array (3 x 24), expected array (24,)).
    quantities: ordered list of (label, colour)."""
    colour = dict(quantities)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True)
    hours = np.arange(24)
    for ax, season in zip(axes.flat, DAYS):
        for qlabel, scen, exp in panels[season]:
            for s in range(scen.shape[0]):
                ax.plot(hours, scen[s], color=colour[qlabel], linestyle=SCEN_STYLES[s], linewidth=1.1, alpha=0.9)
            ax.plot(hours, exp, color=colour[qlabel], linestyle='-', linewidth=2.4)
        ax.set_title(f'{season} {FIG_YEAR}', fontsize=12)
        _axes_style(ax)
    for ax in axes[1]:
        ax.set_xlabel('Hour', fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=12)
    # legend = the drawing: the colour names the quantity (a colour patch, not a line); the line style names the
    # profile, drawn in neutral grey (thin dotted / dashed / dash-dotted: scenarios 1-3; thick solid: expected profile)
    handles = [Patch(facecolor=c, edgecolor=c, label=lbl) for lbl, c in quantities]
    handles += [Line2D([0], [0], color='0.35', linestyle=SCEN_STYLES[s], linewidth=1.1, label=f'Scenario {s + 1}')
                for s in range(N_SCEN)]
    handles += [Line2D([0], [0], color='0.35', linestyle='-', linewidth=2.4, label='Expected profile')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, format='pdf', metadata={'CreationDate': None})
    plt.close(fig)


# ======================================================================================================================
#  main build
# ======================================================================================================================
def resolve_out_dir(args):
    if args.out_dir:
        out = os.path.abspath(args.out_dir)
        if out == REPO or out.startswith(REPO + os.sep):
            raise SystemExit('--out-dir must be outside the repository')
        return out, False
    return os.path.join(REPO, V8D4_OUT if V8D4 else V8D3_OUT if V8D3 else V8D2_OUT if V8D2 else V8_OUT if V8 else
                        OUT_DEFAULT), True


def v5_rows(name):
    _src(V5_ZIP)
    with zipfile.ZipFile(os.path.join(REPO, V5_ZIP)) as z:
        text = z.read(name).decode('utf-8')
    rows = list(csv.reader(io.StringIO(text)))
    return rows[0], rows[1:]


def build(out_dir):
    files = {}            # rel (in out_dir) -> bytes
    prov_files = {}       # rel -> provenance record
    tables = {}           # label -> {'caption', 'rows': [[cell provenance]], 'n_rows', 'n_cols'}
    findings = []

    # ------------------------------------------------------------------ inputs pinned by the frozen specifications
    phase_prof = jsubtree_paths(PHASE_SPEC, '/s56_ev_profiles/profiles_sha256')
    phase_ck = jsubtree_paths(PHASE_SPEC, '/s56_ev_profiles/ev_scenario_checksum')
    phase_path = jsubtree_paths(PHASE_SPEC, '/s56_ev_profiles/profiles_path')
    _ck('expected-profile phase: one profiles file / checksum pinned at every depth',
        len({v for _p, v in phase_prof}) == 1 and len({v for _p, v in phase_ck}) == 1
        and {v for _p, v in phase_path} == {EV_PROFILES}, EV_PROFILES, [phase_prof, phase_ck, phase_path])
    ev_prof_sha, ev_checksum = phase_prof[0][1], phase_ck[0][1]
    sp_inst, _ = jget(SP_SPEC, '/instance/derived_instance')
    sp_checksum_rec, _ = jget(SP_RECORD, '/derived_instance_declaration/scenario_checksum')
    _ck('scenario-set evaluations: derived instance = the scenario-set case file (path and sha256)',
        sp_inst.get('case_path') == SP_CASE and sp_inst.get('case_sha256') == SP_CASE_SHA == _src(SP_CASE),
        [SP_CASE, SP_CASE_SHA], [sp_inst.get('case_path'), sp_inst.get('case_sha256')])
    sp_inst_ck = [v for p, v in jwalk(sp_inst) if p.endswith('scenario_checksum')]
    _ck('scenario-set evaluations: instance scenario checksum = the instance record',
        sp_inst_ck == [sp_checksum_rec], sp_checksum_rec, sp_inst_ck)
    ev_rec_ck, _ = jget(EV_RECORD, '/scenario_checksum')
    ev_rec_sha, _ = jget(EV_RECORD, '/profiles_sha256')
    _ck('expected-profile instance record: checksum and profiles sha256 = the phase pins',
        ev_rec_ck == ev_checksum and ev_rec_sha == ev_prof_sha == _src(EV_PROFILES),
        [ev_checksum, ev_prof_sha], [ev_rec_ck, ev_rec_sha, _src(EV_PROFILES)])

    # ------------------------------------------------------------------ production reads
    p_sp, snap_sp, meta_sp, rec_sp = production_read(SP_CASE, 'scenario_set')
    _ck('scenario-set read: production checksum = the instance record', rec_sp['scenario_checksum'] == sp_checksum_rec,
        sp_checksum_rec, rec_sp['scenario_checksum'])
    prof = EVI.load_profiles(os.path.join(REPO, EV_PROFILES), expected_sha256=ev_prof_sha)
    p_ev, snap_ev, meta_ev, rec_ev = production_read(EV_CASE, 'expected_profile', profiles=prof)
    _ck('expected-profile read: production checksum = the pinned checksum', rec_ev['scenario_checksum'] == ev_checksum,
        ev_checksum, rec_ev['scenario_checksum'])
    try:
        post = EVI.assert_ev_arrays(p_ev, prof, point='post_read', expected_scenario_checksum=ev_checksum)
        ok_post = post.get('ok') is True
    except EVI.EvInjectionMismatch as exc:
        post, ok_post = {'ok': False, 'error': str(exc)[:2000]}, False
    _ck('expected-profile read: injection assertion passes (post_read, pinned checksum)', ok_post, True,
        post.get('failures', post.get('error')))
    pt = rec_ev['assertion_at_checksum_point']
    _ck('expected-profile read: injection assertion passes at the checksum point',
        len(pt) == 1 and pt[0].get('ok') is True, True, pt)
    means = AA.compute_means(snap_sp)
    keys = list(snap_sp)
    _ck('key lists of the two reads are identical and ordered', list(snap_ev) == keys, len(keys), len(snap_ev))
    nonA5 = [k for k in keys if not EVI.is_a5(k)]
    ok_means = all(_bitwise(snap_ev[k]['A'], means[k]) for k in nonA5)
    ok_file = all(_bitwise(prof['arrays'][AA.key_str(k)], means[k]) for k in nonA5) \
        and set(prof['arrays']) == {AA.key_str(k) for k in nonA5}
    _ck('expected profiles = probability-weighted means of the scenario arrays, bitwise (every injected array)',
        ok_means, len(nonA5), ok_means)
    _ck('expected profiles = the committed profiles file, bitwise (every array, same key set)', ok_file, True, ok_file)
    _ck('device metadata identical in the two reads', meta_sp == meta_ev, True, meta_sp == meta_ev)
    for k in keys:
        if snap_sp[k]['A'].shape != (N_SCEN, 24) or snap_ev[k]['A'].shape != (1, 24):
            raise RuntimeError(f'{k}: shapes {snap_sp[k]["A"].shape} / {snap_ev[k]["A"].shape}')
    probs = {k: snap_sp[k]['w'] for k in keys}
    _ck('every scenario probability is 1/3 (market and operation)',
        all(np.array_equal(w, np.full(N_SCEN, 1.0 / N_SCEN)) for w in probs.values()), 1.0 / 3, None)
    bi_pair, src_pair = jget(BUILD_INSTANCES, '/gates/c_blocks_probabilities/pair_probability_value')
    _ck('joint scenario probability recorded 1/9', bi_pair == 1.0 / 9, 1.0 / 9, bi_pair)

    def sp_A(key):
        return snap_sp[key]['A']

    def ev_A(key):
        return snap_ev[key]['A'][0]

    # ------------------------------------------------------------------ base data via gen_supplement (unchanged reuse)
    bd_rows, bd_sources, bd_checks = GS.build_appendices_B_D()
    for s in bd_sources:
        _src(s)
    for name, rows in bd_rows.items():
        hdr_v5, rows_v5 = v5_rows(name)
        hdr = [c[0] for c in GS.COLUMN_SPECS[name]['columns']]
        _ck(f'reused rows equal the v5 supplement entry {os.path.basename(name)}', hdr == hdr_v5 and rows == rows_v5,
            len(rows_v5), len(rows))
    findings.append({'gen_supplement_checks': bd_checks})

    def colsrc(path, key, extra=None):
        d = {'path': path, 'sha256': _src(path), 'key': key}
        if extra:
            d.update(extra)
        return d

    def add_csv(rel, header, rows, columns, note=None):
        """columns: list of (name, unit, description, [source records], formula or None) aligned with header."""
        if [c[0] for c in columns] != header:
            raise RuntimeError(f'{rel}: column specs != header')
        b = csv_bytes(header, rows)
        files[rel] = b
        prov_files[rel] = {'sha256': _sha_bytes(b), 'n_rows': len(rows), 'n_columns': len(header),
                           'columns': [{'name': n, 'unit': u, 'description': d, 'sources': s, 'formula': f}
                                       for n, u, d, s, f in columns]}
        if note:
            prov_files[rel]['note'] = note
        return b

    def hour_cols(unit, desc, sources, formula=None):
        return [(h, unit, f'{desc} at hour {int(h[1:])}', sources, formula) for h in HOURS]

    market_xlsx = GS.MARKET_XLSX
    net_xlsx = {n: GS.net_xlsx(n) for n in [TN] + [a for a, _ in ADNS]}
    net_json = {(n, y): GS.net_json(n, y) for n in [TN] + [a for a, _ in ADNS] for y in YEARS}
    for p in [market_xlsx] + list(net_xlsx.values()) + list(net_json.values()):
        _src(p)
    read_route = ('production read of the scenario-set instance (p515_s44_scale_measurement.'
                  'read_planning_from_derived_case), arrays captured at the entry of shared_resources_planning.'
                  '_compute_scenario_metadata (p515_s56_expected_profiles.snapshot)')
    ev_route = ('production read of the expected-profile instance with the committed profiles injected '
                '(p515_s56_ev_injection.ScenarioPointHook), arrays at the same point; equal bitwise to '
                'p515_s56_expected_profiles.compute_means of the scenario-set arrays and to the profiles file')
    sp_read_src = [colsrc(SP_CASE, 'production read'), {'route': read_route, 'scenario_checksum': rec_sp['scenario_checksum']}]
    ev_read_src = [colsrc(EV_CASE, 'production read'), colsrc(EV_PROFILES, 'arrays'),
                   {'route': ev_route, 'scenario_checksum': rec_ev['scenario_checksum']}]
    mean_formula = 'expected[t] = sum_s w_s A[s, t], numpy float64 np.sum(w[:, None] * A, axis=0), w = (1/3, 1/3, 1/3)'

    # ================================================================================================== S1 market
    mk_rows = bd_rows['appendices_B_D/B_market_prices.csv']
    # v8: the base price level of the paper (1x) = multiplier m of the base-level evaluations x the instance arrays
    v8m = None
    if V8:
        import p515_s44_campaign_harness as H      # stdlib + gate_result_io at import; only its arithmetic is used
        mults = [jget(PHASE_SPEC, k) for k in V8_MULT_KEYS]
        v8m = H.validate_flex_price_multiplier(mults[0][0])
        rec_m, _ = jget(V8_BASE_RECORD, '/flex_price_multiplier')
        _ck('v8: base price level = the multiplier of the base-level search (settled and exit depth agree) = the '
            'multiplier recorded by the selected plan\'s base-level evaluation', len({v for v, _s in mults}) == 1
            and float(rec_m) == v8m, [v for v, _s in mults], rec_m)

        def v8_scale(A):
            return H._scaled_cost_flex(A, v8m)
        findings.append({'v8_base_level': {'multiplier': v8m, 'sources': [s for _v, s in mults] +
                                           [{'path': V8_BASE_RECORD, 'sha256': _src(V8_BASE_RECORD),
                                             'key': '/flex_price_multiplier'}],
                                           'arithmetic': 'p515_s44_campaign_harness._scaled_cost_flex: '
                                                         'np.asarray(A, dtype=np.float64) * m (production)'}})
    lvl_txt = ('; flexibility rows: the profiles as provided by the data, which correspond to the 0.5x price level '
               'of the paper (the base level, 1x, is these values multiplied by 2)') if V8 else ''
    bp_rows, bp_hour_src, bp_formula = mk_rows, [colsrc(market_xlsx, 'hour columns 0-23')], None
    if V8D2:    # draft 2 (author decision 1): flexibility rows at the base level (1x); wholesale rows unchanged
        lvl_txt = '; flexibility rows at the base price level of the case study (1x)'
        bp_rows = [r[:3] + [fmt(v) for v in v8_scale([float(x) for x in r[3:]])] if r[0] == 'flexibility' else r
                   for r in mk_rows]
        flex_i = [i for i, r in enumerate(mk_rows) if r[0] == 'flexibility']
        _ck('v8 draft 2: S1_market_base_profiles.csv -- every flexibility cell = the base-level multiplier x the value '
            'of the data (bitwise, every row and hour; shortest repr round-trips), every energy row unchanged',
            len(flex_i) == 12 and all(bp_rows[i] == mk_rows[i] for i in range(len(mk_rows)) if i not in flex_i)
            and all(float(a) == v8m * float(b) and repr(float(a)) == a for i in flex_i
                    for a, b in zip(bp_rows[i][3:], mk_rows[i][3:])), [12, v8m], [len(flex_i)])
        bp_hour_src = bp_hour_src + [{'path': PHASE_SPEC, 'sha256': _src(PHASE_SPEC), 'key': V8_MULT_KEYS[0]}]
        bp_formula = ('flexibility rows: m x the value of the data, m = the base-level multiplier (production '
                      'arithmetic, p515_s44_campaign_harness._scaled_cost_flex); energy rows: the value of the data')
        findings.append({'v8_draft2_base_profiles_1x': {'multiplier': v8m, 'flexibility_rows': len(flex_i),
                                                         'energy_rows': len(mk_rows) - len(flex_i)}})
    add_csv('csv/S1_market_base_profiles.csv', ['price', 'season', 'base_profile'] + HOURS, bp_rows,
            [('price', '', 'energy (wholesale) or flexibility (procurement)' + lvl_txt, [colsrc(market_xlsx, 'sheet names Energy / Flexibility')], None),
             ('season', '', 'representative day', [colsrc(market_xlsx, 'column Season')], None),
             ('base_profile', '', 'base profile (1-3); not a model scenario' if V8D2 else 'base profile of the data (1-3); not a model scenario', [colsrc(market_xlsx, 'column Scenario')], None)]
            + hour_cols('EUR/MWh', 'price of the base profile, 2025', bp_hour_src, bp_formula),
            note='rows identical to the v5 supplement entry appendices_B_D/B_market_prices.csv (column scenario renamed base_profile)')
    mk = SRP._read_market_base_profiles(os.path.join(REPO, market_xlsx))
    gf = mk['growth_factors']
    g_rows = []
    growth = {}
    for r in gf.itertuples(index=False):
        g_rows.append([{'Energy': 'energy', 'Flexibility': 'flexibility'}[r[0]], fmt(float(r[1]))])
        growth[r[0]] = float(r[1])
    add_csv('csv/S1_market_growth_rates.csv', ['price', 'annual_growth_rate'], g_rows,
            [('price', '', 'energy or flexibility', [colsrc(market_xlsx, "sheet 'Growth Factors', column 'Growth factors'")], None),
             ('annual_growth_rate', 'fraction per year', 'annual price growth applied from 2025',
              [colsrc(market_xlsx, "sheet 'Growth Factors', column 'Value, [%]' (stored as a fraction)")], None)])
    _ck('market growth rates 2.50 % and 2.00 % (manuscript Section 3)', growth == {'Energy': 0.025, 'Flexibility': 0.02},
        {'Energy': 0.025, 'Flexibility': 0.02}, growth)
    rows = []
    for y in YEARS:
        for d in DAYS:
            for price, kk in (('energy', 'energy'), ('flexibility', 'flex')):
                key = ('market', kk, y, d)
                A, w = sp_A(key), probs[key]
                E = ev_A(key)
                lv = []
                if V8:                    # v8: flexibility at the base level (1x); energy prices are not scaled
                    if kk == 'flex':
                        A, E = v8_scale(A), v8_scale(E)
                    lv = ['1x' if kk == 'flex' else '']
                for s in range(N_SCEN):
                    rows.append([str(y), d, price] + lv + [f'scenario_{s + 1}', fmt(w[s])] + [fmt(v) for v in A[s]])
                rows.append([str(y), d, price] + lv + ['expected', ''] + [fmt(v) for v in E])
    v8_cols = []
    if V8:
        v8_cols = [('price_level', '', V8D3_LEVEL_DESC if V8D3 else
                    'flexibility rows: the base price level of the paper (1x), the arrays of the '
                    'evaluation instances multiplied by 2 (as in the base-level evaluations); the levels 0.5x, 0.75x '
                    'and 1.5x scale these values uniformly; energy rows: empty (wholesale prices are not scaled)',
                    sp_read_src + [{'path': PHASE_SPEC, 'sha256': _src(PHASE_SPEC), 'key': V8_MULT_KEYS[0]}],
                    'flexibility values = np.asarray(A, dtype=np.float64) * m, m = the base-level multiplier '
                    '(production arithmetic, p515_s44_campaign_harness._scaled_cost_flex)')]
    add_csv('csv/S1_market_scenarios.csv', ['year', 'season', 'price'] + [c[0] for c in v8_cols] +
            ['profile', 'probability'] + HOURS, rows,
            [('year', '', 'representative year', sp_read_src, None),
             ('season', '', 'representative day', sp_read_src, None),
             ('price', '', 'energy (wholesale) or flexibility (procurement)' if V8 else
              'energy (wholesale) or flexibility (procurement, data-based)', sp_read_src, None)] + v8_cols +
            [('profile', '', 'scenario_1..3 (market scenarios of the scenario set) or expected (expected-profile instance)', sp_read_src + ev_read_src, None),
             ('probability', '', 'scenario probability (empty for the expected profile)', sp_read_src, None)]
            + hour_cols('EUR/MWh', 'price', sp_read_src + ev_read_src, mean_formula + ' (expected rows)'))
    if V8:
        (sd, sh), lo, hi = V8_SPOT
        ev_spot = ev_A(('market', 'flex', FIG_YEAR, sd))[sh]
        v8_spot = v8_scale(ev_A(('market', 'flex', FIG_YEAR, sd)))[sh]
        _ck(f'v8: expected flexibility price, {FIG_YEAR} {sd} h{sh:02d}: {lo} at the instance level, {hi} at the base '
            'level (the Planner\'s spot value)', f'{ev_spot:.2f}' == lo and f'{v8_spot:.2f}' == hi, [lo, hi],
            [ev_spot, v8_spot])
        _ck('v8: every flexibility value = multiplier x the instance value (bitwise, every row and hour)',
            all(_bitwise(v8_scale(sp_A(('market', 'flex', y, d))), np.asarray(sp_A(('market', 'flex', y, d))) * v8m)
                for y in YEARS for d in DAYS), True, None)
    fig_rel = {}
    for price, kk, ylabel, col in (('energy', 'energy', 'Wholesale energy price, [€/MWh]', 0),
                                    ('flexibility', 'flex', 'Flexibility price, [€/MWh]', 1)):
        panels = {d: [(price.capitalize(), sp_A(('market', kk, FIG_YEAR, d)), ev_A(('market', kk, FIG_YEAR, d)))]
                  for d in DAYS}
        if V8 and kk == 'flex':      # v8: Fig. S2 at the base level (1x)
            panels = {d: [(q, v8_scale(a), v8_scale(e))] for d, ((q, a, e),) in panels.items()}
        rel = f'figures/S1_{price}_prices_{FIG_YEAR}.pdf'
        plot_seasons(os.path.join(out_dir, rel), panels, ylabel, [(price.capitalize(), cm.tab10(col))])
        fig_rel[f'S1_{price}'] = rel
        prov_files[rel] = {'data': 'csv/S1_market_scenarios.csv', 'filter': f'year {FIG_YEAR}, price {price}',
                           'plotted': 'scenario_1..3 thin (dotted, dashed, dash-dotted), expected thick solid'}
        if V8 and kk == 'flex':
            prov_files[rel]['price_level'] = ('base level 1x = multiplier x the instance arrays (the values of the '
                                              'CSV rows plotted)')

    # ================================================================================================== S2 TN
    def gens_from_json(n):
        out = {}
        for y in YEARS:
            for g in _json(net_json[(n, y)])['generators']:
                out.setdefault(int(g['gen_id']), {})[y] = g
        return out
    tn_g = gens_from_json(TN)
    rows = []
    for gid in sorted(tn_g):
        per = tn_g[gid]
        if len({(g['bus'], g['type']) for g in per.values()}) != 1:
            raise RuntimeError(f'TN generator {gid} changes bus / type')
        g0 = per[YEARS[0]]
        rows.append([fmt(gid), fmt(g0['bus']), JSON_GEN_LABEL[g0['type']]] + [fmt(per[y]['Pmax']) for y in YEARS])
    tn_gen_rows = rows
    add_csv('csv/S2_tn_generators.csv', ['generator_id', 'node_id', 'type'] + [f'capacity_{y}_MW' for y in YEARS], rows,
            [('generator_id', '', 'generator identifier', [colsrc(net_json[(TN, y)], 'generators[].gen_id') for y in YEARS], None),
             ('node_id', '', 'TN node', [colsrc(net_json[(TN, y)], 'generators[].bus') for y in YEARS], None),
             ('type', '', 'Conventional, Wind or Solar PV', [colsrc(net_json[(TN, y)], 'generators[].type (CONV / WIND / PV)') for y in YEARS], None)]
            + [(f'capacity_{y}_MW', 'MW', f'installed capacity in {y} (maximum active power)', [colsrc(net_json[(TN, y)], 'generators[].Pmax')], None)
               for y in YEARS])
    # cross-check with the read (pmax p.u. x baseMVA)
    ok = True
    for y in YEARS:
        m = meta_sp[('TSO', y, 'Spring')]
        for i, gid, bus, gt, pmax in m['generators']:
            g = tn_g[gid][y]
            ok &= (bus == g['bus'] and abs(pmax * m['baseMVA'] - float(g['Pmax'])) < 1e-9 and GEN_LABEL[gt] == JSON_GEN_LABEL[g['type']])
    _ck('TN generator table = the generators production read (bus, type, capacity, every year)', ok, True, ok)
    tn_res_base = bd_rows['appendices_B_D/C_tn_res_profiles.csv']
    add_csv('csv/S2_tn_res_base_profiles.csv', ['gen_type', 'season', 'base_profile'] + HOURS, tn_res_base,
            [('gen_type', '', 'PV or Wind', [colsrc(net_xlsx[TN], "sheet Pg, column GenType")], None),
             ('season', '', 'representative day', [colsrc(net_xlsx[TN], 'sheet Pg, column Season')], None),
             ('base_profile', '', 'base profile of the data (1-3); not a model scenario', [colsrc(net_xlsx[TN], 'sheet Pg, column Scenario')], None)]
            + hour_cols('p.u. of installed capacity', 'available generation of the base profile', [colsrc(net_xlsx[TN], 'sheet Pg, hour columns')]),
            note='rows identical to the v5 supplement entry appendices_B_D/C_tn_res_profiles.csv (column scenario renamed base_profile)')

    def res_scen_rows(hname, prefix):
        out = []
        for y in YEARS:
            for d in DAYS:
                m = meta_sp[(hname, y, d)]
                for i, gid, bus, gt, pmax in m['generators']:
                    if gt not in (DEF.GEN_RES_WIND, DEF.GEN_RES_SOLAR):
                        continue
                    key = (hname, y, d, 'gen', i, gt, 'pg')
                    A, w = sp_A(key), probs[key]
                    base = [*prefix, str(y), d, fmt(gid), fmt(bus), GEN_LABEL[gt]]
                    for s in range(N_SCEN):
                        out.append(base + [f'scenario_{s + 1}', fmt(w[s]), fmt(m['baseMVA'])] + [fmt(v) for v in A[s]])
                    out.append(base + ['expected', '', fmt(m['baseMVA'])] + [fmt(v) for v in ev_A(key)])
        return out
    res_cols = [('year', '', 'representative year', sp_read_src, None),
                ('season', '', 'representative day', sp_read_src, None),
                ('generator_id', '', 'generator identifier', sp_read_src, None),
                ('node_id', '', 'node of the generator', sp_read_src, None),
                ('type', '', 'Wind or Solar PV', sp_read_src, None),
                ('profile', '', 'scenario_1..3 (operation scenarios) or expected (expected-profile instance)', sp_read_src + ev_read_src, None),
                ('probability', '', 'scenario probability (empty for the expected profile)', sp_read_src, None),
                ('base_MVA', 'MVA', 'power base of the network model; MW = value x base_MVA', sp_read_src, None)] \
        + hour_cols('p.u.', 'available active generation', sp_read_src + ev_read_src,
                    'scenario rows: sampled profile (p.u. of capacity) x installed capacity of the year / base_MVA; '
                    'expected rows: ' + mean_formula)
    add_csv('csv/S2_tn_res_scenarios.csv', [c[0] for c in res_cols], res_scen_rows('TSO', []), res_cols)

    def type_totals(hname, y, d):
        """MW totals by technology: (scenario 3 x 24, expected 24)."""
        m = meta_sp[(hname, y, d)]
        out = {}
        for i, gid, bus, gt, pmax in m['generators']:
            if gt not in (DEF.GEN_RES_WIND, DEF.GEN_RES_SOLAR):
                continue
            key = (hname, y, d, 'gen', i, gt, 'pg')
            sc, ex = out.setdefault(GEN_LABEL[gt], [np.zeros((N_SCEN, 24)), np.zeros(24)])
            sc += sp_A(key) * m['baseMVA']
            ex += ev_A(key) * m['baseMVA']
        return out
    res_q = [('Wind', cm.tab10(0)), ('Solar PV', cm.tab10(1))]

    def res_panels(hname):
        return {d: [(lbl, *type_totals(hname, FIG_YEAR, d)[lbl]) for lbl, _c in res_q] for d in DAYS}
    rel = f'figures/S2_tn_res_{FIG_YEAR}.pdf'
    plot_seasons(os.path.join(out_dir, rel), res_panels('TSO'), 'Available generation, [MW]', res_q)
    fig_rel['S2_res'] = rel
    prov_files[rel] = {'data': 'csv/S2_tn_res_scenarios.csv', 'filter': f'year {FIG_YEAR}',
                       'formula': 'sum over the generators of each type of value x base_MVA (MW)',
                       'plotted': 'scenario_1..3 thin (dotted, dashed, dash-dotted), expected thick solid'}

    # ================================================================================================== S3 ADNs
    adn_g = {k: gens_from_json(n) for n, k in ADNS}
    rows = []
    for n, k in ADNS:
        for gid in sorted(adn_g[k]):
            per = adn_g[k][gid]
            g0 = per[YEARS[0]]
            if g0['type'] not in ('WIND', 'PV'):
                continue
            if len({(g['bus'], g['type']) for g in per.values()}) != 1:
                raise RuntimeError(f'ADN {k} generator {gid} changes bus / type')
            rows.append([str(k), fmt(gid), fmt(g0['bus']), JSON_GEN_LABEL[g0['type']]] + [fmt(per[y]['Pmax']) for y in YEARS])
    adn_gen_rows = rows
    add_csv('csv/S3_adn_res_generators.csv', ['adn_node', 'generator_id', 'node_id', 'type'] + [f'capacity_{y}_MW' for y in YEARS], rows,
            [('adn_node', '', 'TN node the ADN is connected to', [colsrc(c, 'DistributionNetworks[].connection_node_id') for c in GS.CONFIG_FILES], None),
             ('generator_id', '', 'generator identifier', [colsrc(net_json[(n, y)], 'generators[].gen_id') for n, _k in ADNS for y in YEARS], None),
             ('node_id', '', 'ADN bus', [colsrc(net_json[(n, y)], 'generators[].bus') for n, _k in ADNS for y in YEARS], None),
             ('type', '', 'Wind or Solar PV', [colsrc(net_json[(n, y)], 'generators[].type (WIND / PV)') for n, _k in ADNS for y in YEARS], None)]
            + [(f'capacity_{y}_MW', 'MW', f'installed capacity in {y}', [colsrc(net_json[(n, y)], 'generators[].Pmax') for n, _k in ADNS], None)
               for y in YEARS])
    # RES capacity sums vs the manuscript's tab:res_capacity_summary
    _src(MANUSCRIPT)
    with open(os.path.join(REPO, MANUSCRIPT), encoding='utf-8') as h:
        ms = h.read().split('\n')
    i0 = next(i for i, ln in enumerate(ms) if '\\label{tab:res_capacity_summary}' in ln)
    i1 = next(i for i in range(i0, len(ms)) if '\\end{tabular}' in ms[i])
    printed, net_lbl = {}, None
    for ln in ms[i0:i1]:
        t = ln.strip()
        if not t.endswith('\\\\'):
            continue
        cells = [c.strip() for c in t[:-2].split('&')]
        if len(cells) != 5 or cells[1] not in ('Wind', 'Solar PV'):
            continue
        if cells[0]:
            net_lbl = 'TN' if cells[0] == 'TN' else int(re.search(r'node~(\d)', cells[0]).group(1))
        printed[(net_lbl, cells[1])] = [float(c) for c in cells[2:]]
    sums = {}
    for r in tn_gen_rows:
        if r[2] in ('Wind', 'Solar PV'):
            sums.setdefault(('TN', r[2]), [0.0] * 3)
            sums[('TN', r[2])] = [a + float(b) for a, b in zip(sums[('TN', r[2])], r[3:])]
    for r in adn_gen_rows:
        key = (int(r[0]), r[3])
        sums.setdefault(key, [0.0] * 3)
        sums[key] = [a + float(b) for a, b in zip(sums[key], r[4:])]
    _ck('RES capacities sum to the manuscript table tab:res_capacity_summary (every network, technology, year)',
        len(printed) == 8 and printed == sums, {str(k): v for k, v in printed.items()},
        {str(k): v for k, v in sums.items()})
    # loads table (v5 rows) and growth rates
    loads_rows = bd_rows['appendices_B_D/D_ieee33_loads.csv']
    loads_hdr = [c[0] for c in GS.COLUMN_SPECS['appendices_B_D/D_ieee33_loads.csv']['columns']]
    char_src = [colsrc(net_xlsx[n], "sheet Characterization (LoadID, Pc, Qc, FL Ratio)") for n, _k in ADNS]
    add_csv('csv/S3_adn_loads.csv', loads_hdr, loads_rows,
            [('load_id', '', 'load identifier (identical in the three ADNs)', [colsrc(GS.net_json('case33_1', 2025), 'loads[].load_id')], None),
             ('bus_id', '', 'ADN bus of the load', [colsrc(GS.net_json('case33_1', 2025), 'loads[].bus')], None),
             ('fl_ratio', 'fraction', 'flexible-load ratio: share of the ADN flexible-load profile and flexibility limits allocated to the load (identical in the three ADNs)', char_src, None)]
            + [c for _n, k in ADNS for c in (
                (f'pc_base_adn_node{k}_MW', 'MW', f'base active load of the ADN at TN node {k}', char_src, None),
                (f'qc_base_adn_node{k}_MVAr', 'MVAr', f'base reactive load of the ADN at TN node {k}', char_src, None))],
            note='rows identical to the v5 supplement entry appendices_B_D/D_ieee33_loads.csv')
    opd = {n: GS.ND._read_network_base_profiles(os.path.join(REPO, net_xlsx[n])) for n, _k in ADNS}
    g_rows, adn_growth = [], {}
    for n, k in ADNS:
        df = opd[n]['growth_factors']
        for r in df.itertuples(index=False):
            g_rows.append([str(k), {'Load': 'static_demand', 'Flexible Load': 'flexible_demand'}[r[0]], fmt(float(r[1]))])
            adn_growth[(k, r[0])] = float(r[1])
    add_csv('csv/S3_adn_growth_rates.csv', ['adn_node', 'quantity', 'annual_growth_rate'], g_rows,
            [('adn_node', '', 'TN node the ADN is connected to', [colsrc(c, 'DistributionNetworks[].connection_node_id') for c in GS.CONFIG_FILES], None),
             ('quantity', '', 'static_demand (base loads) or flexible_demand (flexible-load profile and flexibility limits)',
              [colsrc(net_xlsx[n], "sheet 'Growth Factors', column 'Growth Factor'") for n, _k in ADNS], None),
             ('annual_growth_rate', 'fraction per year', 'annual growth applied from 2025',
              [colsrc(net_xlsx[n], "sheet 'Growth Factors', column 'Value, [%]' (stored as a fraction)") for n, _k in ADNS], None)])
    _ck('ADN growth rates 1.25 % (static) and 3.00 % (flexible) in every ADN (manuscript Section 3)',
        all(adn_growth[(k, 'Load')] == 0.0125 and adn_growth[(k, 'Flexible Load')] == 0.03 for _n, k in ADNS),
        [0.0125, 0.03], {str(k): v for k, v in adn_growth.items()})
    # base profiles (v5 rows, network column dropped)
    for name, rel, lead, desc, unit, sheet in (
            ('appendices_B_D/D_adn_res_profiles.csv', 'csv/S3_adn_res_base_profiles.csv',
             [('gen_type', '', 'PV or Wind')], 'available generation of the base profile', 'p.u. of installed capacity', 'Pg'),
            ('appendices_B_D/D_adn_load_profiles.csv', 'csv/S3_adn_load_base_profiles.csv',
             [('quantity', '', 'Pc (active) or Qc (reactive)'), ('load_id', '', 'load identifier')],
             'multiplier of the base load of the base profile', 'p.u. of the base load', 'Pc / Qc'),
            ('appendices_B_D/D_adn_flexibility_profiles.csv', 'csv/S3_adn_flexibility_base_profiles.csv',
             [('type', '', 'Flexible Load, [MW] (flexible-load profile of the ADN); Maximum / Minimum Flexible Load, [MW] '
                           '(upward / downward flexibility limit of the ADN, the minimum stored as a negative value)')],
             'ADN-level value of the base profile', 'MW', 'Flex')):
        src_rows = bd_rows[name]
        rr = [[r[0]] + r[2:] for r in src_rows]
        hdr = ['adn_node'] + [c[0] for c in lead] + ['season', 'base_profile'] + HOURS
        add_csv(rel, hdr, rr,
                [('adn_node', '', 'TN node the ADN is connected to', [colsrc(c, 'DistributionNetworks[].connection_node_id') for c in GS.CONFIG_FILES], None)]
                + [(c[0], c[1], c[2], [colsrc(net_xlsx[n], f'sheet {sheet}') for n, _k in ADNS], None) for c in lead]
                + [('season', '', 'representative day', [colsrc(net_xlsx[n], f'sheet {sheet}, column Season') for n, _k in ADNS], None),
                   ('base_profile', '', 'base profile of the data (1-3); not a model scenario', [colsrc(net_xlsx[n], f'sheet {sheet}, column Scenario') for n, _k in ADNS], None)]
                + hour_cols(unit, desc, [colsrc(net_xlsx[n], f'sheet {sheet}, hour columns') for n, _k in ADNS]),
                note=f'rows of the v5 supplement entry {name} without its network column (scenario renamed base_profile)')
    # network tables (v5 rows)
    for name, rel, drop in (('appendices_B_D/D_ieee33_buses.csv', 'csv/S3_ieee33_buses.csv', None),
                            ('appendices_B_D/D_ieee33_branches.csv', 'csv/S3_ieee33_branches.csv', None),
                            ('appendices_B_D/D_ieee33_tn_connection.csv', 'csv/S3_ieee33_tn_connection.csv', 1)):
        spec = GS.COLUMN_SPECS[name]['columns']
        rr = bd_rows[name]
        if drop is not None:
            spec = [c for i, c in enumerate(spec) if i != drop]
            rr = [[v for i, v in enumerate(r) if i != drop] for r in rr]
        descr = {'bus_i': 'bus identifier', 'type (3: reference, 1: PQ)': 'bus type code (3: reference bus, 1: PQ bus)',
                 'Ref. or PQ, as printed': 'Ref. or PQ', 'Gs': 'shunt conductance', 'Bs': 'shunt susceptance',
                 'baseKV': 'base voltage', 'Vmax': 'maximum voltage magnitude', 'Vmin': 'minimum voltage magnitude',
                 'branch_id': 'branch identifier', 'transformer or line': 'transformer (branch 1, the interface transformer) or line',
                 'fbus': 'from bus', 'tbus': 'to bus', 'r': 'series resistance', 'x': 'series reactance', 'b': 'shunt susceptance',
                 'TN node the ADN connects to': 'TN node the ADN is connected to', 'gen_id': 'identifier of the interface (reference) generator',
                 'bus': 'ADN bus of the interface', 'Pmax': 'maximum active power', 'Pmin': 'minimum active power',
                 'Qmax': 'maximum reactive power', 'Qmin': 'minimum reactive power', 'Vg': 'voltage set point'}
        cols = []
        for c in spec:
            d = c[2]
            if d.startswith('rating in case33_'):
                kk = re.search(r'TN node (\d)', d).group(1)
                d = f'thermal rating in the ADN at TN node {kk}'
            d = descr.get(d, d)
            cols.append((c[0], c[1], d, [colsrc(GS.net_json(n, 2025), 'nodes / transformers / lines / generators (REF)') for n, _k in ADNS], None))
        add_csv(rel, [c[0] for c in spec], rr, cols,
                note=f'rows of the v5 supplement entry {name}' + (' without its network column' if drop is not None else ''))
    # scenario CSVs
    rows = []
    for n, k in ADNS:
        rows += res_scen_rows(f'DSO{k}', [str(k)])
    add_csv('csv/S3_adn_res_scenarios.csv', ['adn_node'] + [c[0] for c in res_cols], rows,
            [('adn_node', '', 'TN node the ADN is connected to', sp_read_src, None)] + res_cols)
    qty = (('pd', 'active_demand'), ('qd', 'reactive_demand'), ('flex_p_up', 'upward_flexibility'),
           ('flex_p_down', 'downward_flexibility'))
    rows = []
    for n, k in ADNS:
        h = f'DSO{k}'
        for y in YEARS:
            for d in DAYS:
                m = meta_sp[(h, y, d)]
                for i, lid, bus in m['loads']:
                    for field, qname in qty:
                        key = (h, y, d, 'load', i, field)
                        A, w = sp_A(key), probs[key]
                        base = [str(k), str(y), d, fmt(lid), fmt(bus), qname]
                        for s in range(N_SCEN):
                            rows.append(base + [f'scenario_{s + 1}', fmt(w[s]), fmt(m['baseMVA'])] + [fmt(v) for v in A[s]])
                        rows.append(base + ['expected', '', fmt(m['baseMVA'])] + [fmt(v) for v in ev_A(key)])
    dem_formula = ('scenario rows, per load (dy = year - 2025): active_demand = (Pc x m_P x 1.0125^dy + F x FL ratio x 1.03^dy) / base_MVA, '
                   'reactive_demand = Qc x m_Q x 1.0125^dy / base_MVA, upward / downward_flexibility = F_max / F_min x FL ratio x 1.03^dy / base_MVA, '
                   'with m_P, m_Q, F, F_max, F_min the sampled profiles (production network.py, operational data update); '
                   'expected rows: ' + mean_formula)
    add_csv('csv/S3_adn_demand_scenarios.csv',
            ['adn_node', 'year', 'season', 'load_id', 'node_id', 'quantity', 'profile', 'probability', 'base_MVA'] + HOURS, rows,
            [('adn_node', '', 'TN node the ADN is connected to', sp_read_src, None),
             ('year', '', 'representative year', sp_read_src, None),
             ('season', '', 'representative day', sp_read_src, None),
             ('load_id', '', 'load identifier', sp_read_src, None),
             ('node_id', '', 'ADN bus of the load', sp_read_src, None),
             ('quantity', '', 'active_demand, reactive_demand, upward_flexibility or downward_flexibility (downward stored as a negative value; '
                              'the model uses its magnitude)', sp_read_src, None),
             ('profile', '', 'scenario_1..3 (operation scenarios) or expected (expected-profile instance)', sp_read_src + ev_read_src, None),
             ('probability', '', 'scenario probability (empty for the expected profile)', sp_read_src, None),
             ('base_MVA', 'MVA', 'power base of the network model; MW or MVAr = value x base_MVA', sp_read_src, None)]
            + hour_cols('p.u.', 'value', sp_read_src + ev_read_src, dem_formula))

    def load_totals(h, y, d, field):
        m = meta_sp[(h, y, d)]
        sc, ex = np.zeros((N_SCEN, 24)), np.zeros(24)
        for i, lid, bus in m['loads']:
            key = (h, y, d, 'load', i, field)
            sc += sp_A(key) * m['baseMVA']
            ex += ev_A(key) * m['baseMVA']
        return sc, ex
    for n, k in ADNS:
        h = f'DSO{k}'
        rel = f'figures/S3_adn{k}_res_{FIG_YEAR}.pdf'
        plot_seasons(os.path.join(out_dir, rel), res_panels(h), 'Available generation, [MW]', res_q)
        fig_rel[f'S3_{k}_res'] = rel
        prov_files[rel] = {'data': 'csv/S3_adn_res_scenarios.csv', 'filter': f'adn_node {k}, year {FIG_YEAR}',
                           'formula': 'sum over the generators of each type of value x base_MVA (MW)',
                           'plotted': 'scenario_1..3 thin (dotted, dashed, dash-dotted), expected thick solid'}
        q = [('Active demand [MW]', cm.tab10(2)), ('Reactive demand [MVAr]', cm.tab10(4))]
        panels = {d: [(q[0][0], *load_totals(h, FIG_YEAR, d, 'pd')), (q[1][0], *load_totals(h, FIG_YEAR, d, 'qd'))] for d in DAYS}
        rel = f'figures/S3_adn{k}_demand_{FIG_YEAR}.pdf'
        plot_seasons(os.path.join(out_dir, rel), panels, 'Total demand, [MW] / [MVAr]', q)
        fig_rel[f'S3_{k}_demand'] = rel
        prov_files[rel] = {'data': 'csv/S3_adn_demand_scenarios.csv',
                           'filter': f'adn_node {k}, year {FIG_YEAR}, quantity active_demand / reactive_demand',
                           'formula': 'sum over the 32 loads of value x base_MVA',
                           'plotted': 'scenario_1..3 thin (dotted, dashed, dash-dotted), expected thick solid'}
        q = [('Upward flexibility', cm.tab10(3)), ('Downward flexibility', cm.tab10(5))]
        panels = {d: [(q[0][0], *load_totals(h, FIG_YEAR, d, 'flex_p_up')), (q[1][0], *load_totals(h, FIG_YEAR, d, 'flex_p_down'))]
                  for d in DAYS}
        rel = f'figures/S3_adn{k}_flexibility_{FIG_YEAR}.pdf'
        plot_seasons(os.path.join(out_dir, rel), panels, 'Flexibility limit, [MW]', q)
        fig_rel[f'S3_{k}_flex'] = rel
        prov_files[rel] = {'data': 'csv/S3_adn_demand_scenarios.csv',
                           'filter': f'adn_node {k}, year {FIG_YEAR}, quantity upward_flexibility / downward_flexibility',
                           'formula': 'sum over the 32 loads of value x base_MVA (downward plotted as stored, negative)',
                           'plotted': 'scenario_1..3 thin (dotted, dashed, dash-dotted), expected thick solid'}
    # observation: the flexibility copula pools the base profiles of all seasons (production network_data)
    flex_line = code_line('network_data.py', r"pc_df = flex_df\[flex_df\['Type'\]=='Flexible Load, \[MW\]'\]")
    fdf = opd[ADNS[0][0]]['flex']
    seasons_differ = any(
        not np.array_equal(fdf[fdf['Season'] == a].iloc[:, 3:].to_numpy(), fdf[fdf['Season'] == b].iloc[:, 3:].to_numpy())
        for a in DAYS for b in DAYS if a < b)
    findings.append({'flexibility_profiles_pool_all_seasons': {
        'code': flex_line, 'base_profiles_differ_between_seasons': bool(seasons_differ),
        'statement': ('generate_flexibility_profiles fits each season\'s copula to the Flex rows of ALL seasons (the '
                      'Type filter has no Season filter), so the flexible-load scenarios of every season are drawn '
                      'from the pooled twelve base profiles; the base profiles do differ between seasons')}})
    _ck('observation recorded: flexibility base profiles differ between seasons (pooled by the generator)', seasons_differ,
        True, seasons_differ)

    # ================================================================================================== S4 settings
    settings = []

    def srow(group, symbol_tex, symbol_plain, setting_tex, setting_plain, ev_tex, ev_plain, sp_tex=None, sp_plain=None,
             sources=None):
        settings.append({'group': group, 'symbol_tex': symbol_tex, 'symbol': symbol_plain, 'setting_tex': setting_tex,
                         'setting': setting_plain, 'ev_tex': ev_tex, 'ev': ev_plain,
                         'sp_tex': ev_tex if sp_tex is None else sp_tex, 'sp': ev_plain if sp_plain is None else sp_plain,
                         'same': sp_tex is None, 'sources': sources or []})

    admm = p_sp.params.admm
    admm_ev = p_ev.params.admm
    tn_opts = p_sp.transmission_network.params.solver_params.options
    dn_opts = {k: p_sp.distribution_networks[k].params.solver_params.options for _n, k in ADNS}
    tn_rec = p_sp.transmission_network.params.solver_params.recovery_options
    dn_rec = {k: p_sp.distribution_networks[k].params.solver_params.recovery_options for _n, k in ADNS}
    ess_sp = p_sp.shared_ess_data.params.solver_params
    params_of = {TN: os.path.join('data', 'SRP1', TN, f'{TN}_params.json')}
    params_of.update({n: os.path.join('data', 'SRP1', n, f'{n}_params.json') for n, _k in ADNS})
    for rel in params_of.values():
        _src(rel)
    # the two reads read the same parameter files
    same_params = (vars(admm) == vars(admm_ev)
                   and p_ev.transmission_network.params.solver_params.options == tn_opts
                   and all(p_ev.distribution_networks[k].params.solver_params.options == dn_opts[k] for _n, k in ADNS)
                   and p_ev.shared_ess_data.params.solver_params.options == ess_sp.options)
    _ck('both reads carry identical ADMM, network-solver and storage-solver parameters', same_params, True, same_params)

    # -- solver
    ipopt_v, src_ipopt = jget(SP_SPEC, '/ipopt/version')
    _ck('IPOPT version 3.14.18 recorded for the scenario-set evaluations', ipopt_v.startswith('Ipopt 3.14.18'), '3.14.18', ipopt_v)
    pyv = PYOMO_VERSION.version
    _ck('Pyomo version of the canonical environment is 6.9.5', pyv == '6.9.5', '6.9.5', pyv)
    hsl, src_hsl = jget(W159, '/c/c4/binary_archive')
    _ck('CoinHSL archive 2023.11.17 recorded', 'CoinHSL.v2023.11.17' in hsl, '2023.11.17', os.path.basename(hsl))
    lin = {n: _json(r)['solver']['options']['linear_solver'] for n, r in params_of.items()}
    lin_ess = _json(ESS_PARAMS)['solver']['options']['linear_solver']
    _ck('linear solvers: MA97 in every network model, MA57 in the storage agents',
        set(lin.values()) == {'ma97'} and lin_ess == 'ma57' and all(o['linear_solver'] == 'ma97' for o in [tn_opts, *dn_opts.values()])
        and ess_sp.options['linear_solver'] == 'ma57', ['ma97', 'ma57'], [lin, lin_ess])
    G = 'Interior-point solver'
    srow(G, '', '', 'Solver', 'Solver', 'IPOPT 3.14.18 through Pyomo 6.9.5', 'IPOPT 3.14.18 through Pyomo 6.9.5',
         sources=[src_ipopt, {'runtime': 'pyomo.version.version', 'value': pyv}])
    srow(G, '', '', 'Linear solver (CoinHSL 2023.11.17)', 'Linear solver (CoinHSL 2023.11.17)',
         'MA97 (network models); MA57 (shared ESS agents)', 'MA97 (network models); MA57 (shared ESS agents)',
         sources=[colsrc(r, '/solver/options/linear_solver') for r in params_of.values()]
         + [colsrc(ESS_PARAMS, '/solver/options/linear_solver'), src_hsl])
    tol = {n: _json(r)['solver']['options'] for n, r in params_of.items()}
    t_tol = {o['tol'] for o in tol.values()}
    t_acc = {(o['acceptable_tol'], o['acceptable_iter']) for o in tol.values()}
    _ck('network models: one tol and one acceptable (tol, iter) setting, as read',
        len(t_tol) == 1 and len(t_acc) == 1 and tn_opts['tol'] in t_tol, 1, [t_tol, t_acc])
    tol_v = t_tol.pop()
    acc_v, acc_it = t_acc.pop()
    srow(G, '', '', 'Network models: convergence tolerance', 'Network models: convergence tolerance',
         tex_sci(tol_v), plain_sci(tol_v), sources=[colsrc(r, '/solver/options/tol') for r in params_of.values()])
    srow(G, '', '', 'Network models: acceptable tolerance', 'Network models: acceptable tolerance',
         f'{tex_sci(acc_v)} after {acc_it} iterations', f'{plain_sci(acc_v)} after {acc_it} iterations',
         sources=[colsrc(r, '/solver/options/acceptable_tol') for r in params_of.values()]
         + [colsrc(r, '/solver/options/acceptable_iter') for r in params_of.values()])
    cit_tn = tol[TN].get('compl_inf_tol')
    cit_dn = {n: tol[n].get('compl_inf_tol') for n, _k in ADNS}
    _ck('complementarity tolerance: TN case file sets it, no DN case file does (the solver default applies)',
        cit_tn == tn_opts.get('compl_inf_tol') and set(cit_dn.values()) == {None}
        and all('compl_inf_tol' not in o for o in dn_opts.values()), [5e-4, None], [cit_tn, cit_dn])
    srow(G, '', '', 'Network models: complementarity tolerance', 'Network models: complementarity tolerance',
         f'TN {tex_sci(cit_tn)}; DNs {tex_sci(NET.IPOPT_DEFAULT_COMPL_INF_TOL)} (solver default)',
         f'TN {plain_sci(cit_tn)}; DNs {plain_sci(NET.IPOPT_DEFAULT_COMPL_INF_TOL)} (solver default)',
         sources=[colsrc(params_of[TN], '/solver/options/compl_inf_tol')]
         + [colsrc(params_of[n], '/solver/options (no compl_inf_tol key)') for n, _k in ADNS]
         + [code_line('network.py', r'^IPOPT_DEFAULT_COMPL_INF_TOL = ')])
    tail_ev = jsubtree_paths(PHASE_SPEC, '/convergence_depth_tail/compl_inf_tol')
    tail_ev_on = jsubtree_paths(PHASE_SPEC, '/convergence_depth_tail/enabled')
    tail_sp, src_tail_sp = jget(SP_SPEC, '/tail/compl_inf_tol')
    tail_sp_cfg, src_tail_sp_cfg = jget(SP_SPEC, '/configuration/convergence_depth_tail')
    _ck('tightened complementarity tolerance 1e-6 declared and enabled in both campaigns',
        {v for _p, v in tail_ev} == {1e-6} and {v for _p, v in tail_ev_on} == {True} and tail_sp == 1e-6
        and tail_sp_cfg.get('enabled') is True and tail_sp_cfg.get('compl_inf_tol') == 1e-6,
        1e-6, [tail_ev, tail_ev_on, tail_sp, tail_sp_cfg])
    srow(G, '', '', 'Network models: complementarity tolerance in cycles following a cycle that satisfies the residual test',
         'Network models: complementarity tolerance in cycles following a cycle that satisfies the residual test',
         f'{tex_sci(1e-6)} (all network models)', '1e-6 (all network models)',
         sources=[colsrc(PHASE_SPEC, p) for p, _v in tail_ev + tail_ev_on] + [src_tail_sp, src_tail_sp_cfg,
                  code_line('shared_resources_planning.py', r'^def _convergence_depth_tail_next_state')])
    mi_net = code_line('network.py', r"options\['max_iter'\] = 500")
    mi_ess = code_line('shared_energy_storage_data.py', r"options\['max_iter'\] = 500")
    _ck('no case or storage parameter file overrides the iteration limit',
        all('max_iter' not in o for o in tol.values()) and 'max_iter' not in _json(ESS_PARAMS)['solver']['options'], True, None)
    srow(G, '', '', 'Iteration limit per solve', 'Iteration limit per solve', '500 (network models and shared ESS agents)',
         '500 (network models and shared ESS agents)', sources=[mi_net, mi_ess])
    bp = {n: (o['bound_push'], o['bound_frac'], o['slack_bound_push'], o['slack_bound_frac']) for n, o in tol.items()}
    _ck('initial-point bound push / fraction: one value per network, equal for the four options',
        all(len(set(v)) == 1 for v in bp.values()) and len({bp[n] for n, _k in ADNS}) == 1, True, bp)
    bp_tn, bp_dn = bp[TN][0], bp[ADNS[0][0]][0]
    srow(G, '', '', 'Network models: initial-point bound push and fraction (also for slacks)',
         'Network models: initial-point bound push and fraction (also for slacks)',
         f'TN {tex_sci(bp_tn)}; DNs {tex_sci(bp_dn)}', f'TN {plain_sci(bp_tn)}; DNs {plain_sci(bp_dn)}',
         sources=[colsrc(r, '/solver/options/bound_push, bound_frac, slack_bound_push, slack_bound_frac') for r in params_of.values()])
    ess_opts = _json(ESS_PARAMS)['solver']['options']
    ov = ESSD.ESSO_TOL_OVERRIDES
    _ck('storage agents: tolerance override applied to every solve', ov == {'tol': 1e-10, 'acceptable_tol': 1e-9}
        and ess_opts['acceptable_iter'] == 5, {'tol': 1e-10, 'acceptable_tol': 1e-9, 'acceptable_iter': 5}, [ov, ess_opts])
    srow(G, '', '', 'Shared ESS agents: convergence and acceptable tolerances',
         'Shared ESS agents: convergence and acceptable tolerances',
         f'{tex_sci(ov["tol"])}; {tex_sci(ov["acceptable_tol"])} after {ess_opts["acceptable_iter"]} iterations',
         f'{plain_sci(ov["tol"])}; {plain_sci(ov["acceptable_tol"])} after {ess_opts["acceptable_iter"]} iterations',
         sources=[code_line('shared_energy_storage_data.py', r'^ESSO_TOL_OVERRIDES = '),
                  code_line('shared_energy_storage_data.py', r'option_overrides=ESSO_TOL_OVERRIDES'),
                  colsrc(ESS_PARAMS, '/solver/options/acceptable_iter')])
    ess_rec = _json(ESS_PARAMS)['solver']['recovery_options']
    _ck('retry settings as read: TN acceptable 1e-4 after 1 iteration; DNs none; agents acceptable after 1 iteration',
        tn_rec == {'acceptable_tol': 1e-4, 'acceptable_iter': 1} and not any(dn_rec.values())
        and ess_rec == {'acceptable_tol': 1e-4, 'acceptable_iter': 1}, None, [tn_rec, dn_rec, ess_rec])
    retry_tex = ('Cold start on an iteration-limit, infeasibility or solver-error termination: TN acceptable tolerance '
                 f'{tex_sci(1e-4)} after 1 iteration; DNs primary settings; shared ESS agents acceptable tolerance '
                 f'{tex_sci(1e-9)} after 1 iteration. If the retry fails in the same way, a second cold start with '
                 'the adaptive barrier-parameter update')
    retry_plain = ('Cold start on an iteration-limit, infeasibility or solver-error termination: TN acceptable tolerance '
                   '1e-4 after 1 iteration; DNs primary settings; shared ESS agents acceptable tolerance 1e-9 after 1 '
                   'iteration. If the retry fails in the same way, a second cold start with the adaptive barrier-parameter update')
    srow(G, '', '', 'Retry of a failed local solve', 'Retry of a failed local solve', retry_tex, retry_plain,
         sources=[colsrc(params_of[TN], '/solver/recovery_options')] + [colsrc(params_of[n], '/solver (recovery_options absent or empty)') for n, _k in ADNS]
         + [colsrc(ESS_PARAMS, '/solver/recovery_options'),
            code_line('network.py', r"recovery_options\['warm_start_init_point'\] = 'no'"),
            code_line('network.py', r"tier2_options\['mu_strategy'\] = 'adaptive'"),
            code_line('shared_energy_storage_data.py', r"recovery_options\['warm_start_init_point'\] = 'no'"),
            code_line('shared_energy_storage_data.py', r"tier2_options\['mu_strategy'\] = 'adaptive'"),
            code_line('shared_energy_storage_data.py', r'recovery_options.update\(esso_option_overrides\)'),
            code_line('network.py', r'po.TerminationCondition.internalSolverError,')])

    # -- normalization
    G = 'Normalization'
    sigma = admm.objective_scale
    sig_src = [(p, v) for p, v in jwalk(_json(SRP1_PARAMS)) if p.endswith('/objective_scale')]
    _ck('sigma: one objective_scale key, equal to the value read', len(sig_src) == 1 and sig_src[0][1] == sigma, sigma, sig_src)
    srow(G, '$\\sigma$', 'sigma', 'Common objective scale', 'Common objective scale', f'{tex_int(sigma)}', fmt(sigma),
         sources=[colsrc(SRP1_PARAMS, sig_src[0][0])])
    med_sp = SRP._compute_median_admm_block_weight(p_sp)
    med_ev = SRP._compute_median_admm_block_weight(p_ev)
    kappa = sigma / med_sp
    with open(os.path.join(REPO, SP_CHILD_LOG), encoding='utf-8') as h:
        _src(SP_CHILD_LOG)
        log_lines = [ln.strip() for ln in h if ln.startswith('[ADMM ESSO AL SCALE]')]
    expect_line = (f'[ADMM ESSO AL SCALE] mode=sigma_over_median_block_weight | sigma={sigma:.6e} | '
                   f'median_block_weight={med_sp:.6e} | al_scale_esso={kappa:.6e}')
    _ck('median block weight equal in the two reads; kappa^E reproduces the scenario-set child log line',
        med_sp == med_ev and len(log_lines) >= 1 and set(log_lines) == {expect_line}, expect_line, log_lines[:3])
    esso_mode = admm.esso_al_scale
    _ck('storage-agent scaling mode sigma over median block weight (case file)',
        esso_mode.get('mode') == 'sigma_over_median_block_weight' and esso_mode.get('source') == 'case_file', None, esso_mode)
    srow(G, '$w_{y,d}$', 'w_yd', 'Median block weight over the TN and DN models',
         'Median block weight over the TN and DN models', f'{med_sp:.4f}', fmt(med_sp),
         sources=[{'runtime': 'shared_resources_planning._compute_median_admm_block_weight on both reads', 'value': med_sp},
                  code_line('shared_resources_planning.py', r'^def _compute_median_admm_block_weight')])
    srow(G, '$\\kappa^{\\text{E}}$', 'kappa_E', 'Scale of the shared ESS agents\' consensus terms, $\\sigma/\\operatorname{median}_{y,d} w_{y,d}$',
         "Scale of the shared ESS agents' consensus terms, sigma / median w_yd", tex_int(kappa), fmt(kappa),
         sources=[{'runtime': 'sigma / median block weight', 'value': kappa}, colsrc(SP_CHILD_LOG, '[ADMM ESSO AL SCALE] line'),
                  colsrc(SRP1_PARAMS, [p for p, _v in jwalk(_json(SRP1_PARAMS)) if p.endswith('/esso_al_scale')][0])])
    sref = admm.shared_ess_reference_rating_mva
    sref_src = [(p, v) for p, v in jwalk(_json(SRP1_PARAMS)) if p.endswith('/shared_ess_reference_rating_mva')]
    _ck('S^ref: one key, equal to the value read', len(sref_src) == 1 and sref_src[0][1] == sref, sref, sref_src)
    srow(G, '$S^{\\text{ref}}$', 'S_ref', 'Reference converter rating (storage powers divided by $2S^{\\text{ref}}$)',
         'Reference converter rating (storage powers divided by 2 S_ref)', f'{sref:g}~MVA', f'{sref:g} MVA',
         sources=[colsrc(SRP1_PARAMS, sref_src[0][0])])
    ri = {}
    for n, k in ADNS:
        vals = set()
        for y in p_sp.distribution_networks[k].years:
            for d in p_sp.distribution_networks[k].days:
                vals.add((p_sp.distribution_networks[k].network[y][d].get_interface_branch_rating(),
                          p_sp.transmission_network.network[y][d].baseMVA))
        ri[k] = vals
    _ck('R^I: one interface rating and one TN base per ADN across all blocks', all(len(v) == 1 for v in ri.values()), 1, ri)
    ri = {k: next(iter(v)) for k, v in ri.items()}
    ri_tex = '; '.join(f'node~{k}: {r:g}~MVA ({r / b:g}~p.u.)' for k, (r, b) in ri.items())
    ri_plain = '; '.join(f'node {k}: {r:g} MVA ({r / b:g} p.u.)' for k, (r, b) in ri.items())
    srow(G, '$R^{\\text{I}}_i$', 'R_I_i', 'Interface-transformer rating of the DN at TN node $i$ (p.u. on the 100~MVA TN base)',
         'Interface-transformer rating of the DN at TN node i (p.u. on the 100 MVA TN base)', ri_tex, ri_plain,
         sources=[{'runtime': 'network.get_interface_branch_rating() on every block of both reads', 'value': {str(k): v for k, v in ri.items()}},
                  code_line('network.py', r'^    def get_interface_branch_rating'),
                  ] + [colsrc(GS.net_json(n, y), '/transformers/0/rating') for n, _k in ADNS for y in YEARS])

    # -- penalties
    G = 'Penalties and adaptation'
    rho = {kind: {h: v for h, v in admm.rho[kind].items()} for kind in ('v', 'pf', 'ess')}
    rho1 = {kind: set(v.values()) for kind, v in rho.items()}
    _ck('initial penalties: one value per channel over all agents', all(len(s) == 1 for s in rho1.values()), 1, rho)
    r_v, r_pf, r_e = (rho1['v'].pop(), rho1['pf'].pop(), rho1['ess'].pop())
    init_variants, src_iv = jget(PILOT_SPEC, '/init_variants/values')
    _ck('pilot initial-penalty factors 1, 0.5, 2', [v for _l, v in init_variants] == [1.0, 0.5, 2.0], [1.0, 0.5, 2.0], init_variants)
    srow(G, '$\\rho^{\\text{V}}$, $\\rho^{\\text{PF}}$, $\\rho^{\\text{E}}$', 'rho_V, rho_PF, rho_E',
         'Initial penalties (all agents)', 'Initial penalties (all agents)',
         f'{r_v:g}, {r_pf:g}, {r_e:g}; pilot evaluations for $\\varepsilon^{{\\text{{F}}}}$ also with all initial penalties multiplied by 0.5 and by 2',
         f'{r_v:g}, {r_pf:g}, {r_e:g}; pilot evaluations for eps_F also with all initial penalties multiplied by 0.5 and by 2',
         f'{r_v:g}, {r_pf:g}, {r_e:g}', f'{r_v:g}, {r_pf:g}, {r_e:g}',
         sources=[colsrc(SRP1_PARAMS, p) for p, _v in jwalk(_json(SRP1_PARAMS)) if '/rho/' in p] + [src_iv])
    pu = admm.penalty_update
    _ck('adaptive penalties on (case file)', admm.adaptive_penalty is True, True, admm.adaptive_penalty)
    pu_src = [colsrc(SRP1_PARAMS, p) for p, _v in jwalk(_json(SRP1_PARAMS)) if '/penalty_update/' in p]
    srow(G, '', '', 'Residual balancing: ratio of normalized residuals that triggers a change',
         'Residual balancing: ratio of normalized residuals that triggers a change',
         f'{pu["residual_balance_ratio"]:g} ({pu["residual_balance_ratio_pf_decrease"]:g} for decreasing $\\rho^{{\\text{{PF}}}}$)',
         f'{pu["residual_balance_ratio"]:g} ({pu["residual_balance_ratio_pf_decrease"]:g} for decreasing rho_PF)', sources=pu_src
         + [code_line('shared_resources_planning.py', r'^def _update_admm_penalties')])
    _ck('increase and decrease factors equal', pu['increase_factor'] == pu['decrease_factor'], pu['increase_factor'], pu['decrease_factor'])
    srow(G, '', '', 'Residual balancing: multiplication or division factor; penalty bounds',
         'Residual balancing: multiplication or division factor; penalty bounds',
         f'{pu["increase_factor"]:g}; $[{tex_sci(pu["min"]).strip("$")}, {tex_sci(pu["max"]).strip("$")}]$',
         f'{pu["increase_factor"]:g}; [{plain_sci(pu["min"])}, {plain_sci(pu["max"])}]', sources=pu_src)
    srow(G, '', '', 'End of adaptation', 'End of adaptation',
         f'per channel after {pu["freeze_after_unchanged_cycles"]} cycles without change; all channels at cycle {pu["freeze_backstop_cycle"]}',
         f'per channel after {pu["freeze_after_unchanged_cycles"]} cycles without change; all channels at cycle {pu["freeze_backstop_cycle"]}',
         sources=pu_src)
    ex = pu['balancing_exempt_until']
    _ck('storage channel held until its dual-residual ratio stays below 1 for 5 cycles',
        set(ex) == {'ess'} and ex['ess'] == {'dual_ratio_below': 1.0, 'consecutive_cycles': 5}, None, ex)
    srow(G, '', '', 'Storage channel', 'Storage channel',
         f'penalty held at its initial value until its dual residual is below its tolerance for {ex["ess"]["consecutive_cycles"]} consecutive cycles',
         f'penalty held at its initial value until its dual residual is below its tolerance for {ex["ess"]["consecutive_cycles"]} consecutive cycles',
         sources=pu_src)

    # -- residual test and stopping
    G = 'Residual test and stopping'
    boyd = admm.tol['boyd']
    _ck('Boyd tolerances from the case file', admm.boyd_eps_source == 'case_file', 'case_file', admm.boyd_eps_source)
    srow(G, '$\\varepsilon_{\\text{abs}}$, $\\varepsilon_{\\text{rel}}$', 'eps_abs, eps_rel', 'Absolute and relative residual tolerances',
         'Absolute and relative residual tolerances', f'{tex_sci(boyd["eps_abs"])}, {tex_sci(boyd["eps_rel"])}',
         f'{plain_sci(boyd["eps_abs"])}, {plain_sci(boyd["eps_rel"])}',
         sources=[colsrc(SRP1_PARAMS, p) for p, _v in jwalk(_json(SRP1_PARAMS)) if '/boyd/' in p])
    rcc_ev, src_rcc_ev = jget(PHASE_SPEC, '/harness/required_consecutive_cycles')
    rcc_sp, src_rcc_sp = jget(SP_SPEC, '/required_consecutive_cycles')
    caps_ev = jsubtree_paths(PHASE_SPEC, '/cap')
    caps_ev = [(p, v) for p, v in caps_ev if p.startswith('/harness/by_depth/')]
    cap_sp, src_cap_sp = jget(SP_SPEC, '/cap')
    stop_ev = jsubtree_paths(PHASE_SPEC, '/s56_settled_stop_disabled')
    stop_sp = jsubtree_paths(SP_SPEC, '/s56_certification_stop_disabled')
    _ck('stopping rule: 10 consecutive cycles; cycle limit 300 at every depth; settled depth and every scenario-set entry '
        'run with the stopping rule disabled',
        rcc_ev == 10 and rcc_sp == 10 and {v for _p, v in caps_ev} == {300} and len(caps_ev) == 2 and cap_sp == 300
        and [p for p, v in stop_ev if v is True] == ['/harness/by_depth/settled/entry_options/s56_settled_stop_disabled']
        and len(stop_sp) >= 1 and all(v is True for _p, v in stop_sp)
        and len([p for p, _v in stop_sp if p.startswith('/entries/')]) == len(_json(SP_SPEC)['entries']),
        None, [rcc_ev, rcc_sp, caps_ev, cap_sp, stop_ev, stop_sp])
    srow(G, '', '', 'Stopping rule', 'Stopping rule',
         f'{rcc_ev} consecutive cycles satisfying the residual test (evaluations that classify search neighbors)',
         f'{rcc_ev} consecutive cycles satisfying the residual test (evaluations that classify search neighbors)',
         'not used', 'not used', sources=[src_rcc_ev, src_rcc_sp] + [colsrc(SP_SPEC, p) for p, _v in stop_sp])
    srow(G, '', '', 'Cycle limit; evaluations for acceptance and reporting', 'Cycle limit; evaluations for acceptance and reporting',
         f'{cap_sp} cycles; acceptance and reported evaluations run all {cap_sp} cycles with the stopping rule disabled',
         f'{cap_sp} cycles; acceptance and reported evaluations run all {cap_sp} cycles with the stopping rule disabled',
         f'{cap_sp} cycles, all evaluations with the stopping rule disabled',
         f'{cap_sp} cycles, all evaluations with the stopping rule disabled',
         sources=[colsrc(PHASE_SPEC, p) for p, _v in caps_ev + stop_ev] + [src_cap_sp] + [colsrc(SP_SPEC, p) for p, _v in stop_sp])
    aa_ev = jsubtree_paths(PHASE_SPEC, '/case_file_anderson_acceleration/enabled')
    aa_mem = jsubtree_paths(PHASE_SPEC, '/case_file_anderson_acceleration/memory')
    aa_reg = jsubtree_paths(PHASE_SPEC, '/case_file_anderson_acceleration/regularization')
    aa_sp_stmt, src_aa_sp = jget(SP_SPEC, '/aa/statement')
    _ck('acceleration: enabled with memory 5, regularization 1e-10 in the expected-profile phase; forced off under the '
        'scenario-wise coupling', {v for _p, v in aa_ev} == {True} and {v for _p, v in aa_mem} == {5}
        and {v for _p, v in aa_reg} == {1e-10} and admm.anderson_acceleration.get('memory') == 5
        and 'FORCES AA OFF' in aa_sp_stmt, None, [aa_ev, aa_mem, aa_reg, aa_sp_stmt[:120]])
    srow(G, '', '', 'Type-II Anderson acceleration', 'Type-II Anderson acceleration',
         f'memory 5, regularization {tex_sci(1e-10)}; history kept when a step is rejected',
         'memory 5, regularization 1e-10; history kept when a step is rejected', 'not used', 'not used',
         sources=[colsrc(PHASE_SPEC, p) for p, _v in aa_ev + aa_mem + aa_reg] + [src_aa_sp]
         + [colsrc(SRP1_PARAMS, p) for p, _v in jwalk(_json(SRP1_PARAMS)) if '/anderson_acceleration/' in p])
    R, src_R = jget(PHASE_SPEC, '/policy/R')
    e_ev, src_e = jget(PHASE_SPEC, '/policy/e_ev')
    R_sp, src_R_sp = jget(SP_COMPARE, '/class_at_R/R')
    _ck('resolution R = 10 kEUR in both', R == R_sp == 10000.0, 10000.0, [R, R_sp])
    srow(G, '$R$, $\\varepsilon^{\\text{F}}$', 'R, eps_F', 'Comparison resolution; error allowance at the stopping-rule depth',
         'Comparison resolution; error allowance at the stopping-rule depth',
         f'{R / 1000:g}~k\\euro{{}}; {e_ev / 1000:.2f}~k\\euro{{}}', f'{R / 1000:g} kEUR; {e_ev / 1000:.2f} kEUR',
         f'{R / 1000:g}~k\\euro{{}}; not used', f'{R / 1000:g} kEUR; not used', sources=[src_R, src_e, src_R_sp])
    mp = {k: jget(PHASE_SPEC, f'/mapping/{k}') for k in ('interface_p_ceiling_mw', 'esso_slack_tol', 'tau_cl_pu')}
    nc, src_nc = jget(SP_COMPARE, '/class_at_R/not_computable')
    _ck('acceptance limits 12.5 kW, 1e-5, tau^Cl 1e-5 (expected-profile phase); not computed for the scenario set',
        mp['interface_p_ceiling_mw'][0] == 0.0125 and mp['esso_slack_tol'][0] == 1e-5 and mp['tau_cl_pu'][0] == 1e-5
        and any(x.startswith('gates') for x in nc), None, [{k: v[0] for k, v in mp.items()}, nc])
    dn_base = {float(p_sp.distribution_networks[k].network[y][d].baseMVA) for _n, k in ADNS
               for y in p_sp.distribution_networks[k].years for d in p_sp.distribution_networks[k].days}
    dn_base |= {float(p_sp.transmission_network.network[y][d].baseMVA) for y in p_sp.transmission_network.years
                for d in p_sp.transmission_network.days}
    _ck('every network block has a 100 MVA base', dn_base == {100.0}, {100.0}, dn_base)
    srow(G, '$\\tau^{\\text{Cl}}$', 'tau_Cl',
         'Acceptance limits: interface active-power mismatch; shared ESS slacks; network closure slacks',
         'Acceptance limits: interface active-power mismatch; shared ESS slacks; network closure slacks',
         f'{mp["interface_p_ceiling_mw"][0] * 1000:g}~kW; {tex_sci(mp["esso_slack_tol"][0])}~MW or MVAr; '
         f'$\\tau^{{\\text{{Cl}}}}={tex_sci(mp["tau_cl_pu"][0]).strip("$")}$~p.u. of the 100~MVA block base',
         f'{mp["interface_p_ceiling_mw"][0] * 1000:g} kW; {plain_sci(mp["esso_slack_tol"][0])} MW or MVAr; '
         f'tau_Cl = {plain_sci(mp["tau_cl_pu"][0])} p.u. of the 100 MVA block base',
         'not applied', 'not applied', sources=[v[1] for v in mp.values()] + [src_nc])

    # -- storage-model numerical settings
    G = 'Storage-model numerical settings'
    srow(G, '$\\varepsilon^{\\text{C}}$', 'eps_C', 'Tolerance of the normalized complementarity condition (network models and cohort rows of the shared ESS agents)',
         'Tolerance of the normalized complementarity condition (network models and cohort rows of the shared ESS agents)',
         tex_sci(DEF.ESS_COMPLEMENTARITY_TOLERANCE), plain_sci(DEF.ESS_COMPLEMENTARITY_TOLERANCE),
         sources=[code_line('definitions.py', r'^ESS_COMPLEMENTARITY_TOLERANCE = '), code_line('definitions.py', r'^SMALL_TOLERANCE = '),
                  code_line('model_construction_helpers.py', r'shared_es_pdch_hat\[e, s_m0, s_o0, p\]\) <= ESS_COMPLEMENTARITY_TOLERANCE'),
                  code_line('shared_energy_storage_data.py', r'\(pch / s_hat_base\) \* \(pdch / s_hat_base\) <= ESS_COMPLEMENTARITY_TOLERANCE')])
    srow(G, '$\\varepsilon^{\\text{Cl}}$', 'eps_Cl', 'Bound of the daily closure slacks in the network models, as a fraction of $E^{\\text{Av}}_{e,y}$',
         'Bound of the daily closure slacks in the network models, as a fraction of E_Av',
         f'{MCH.ESS_DAY_BALANCE_SLACK_FRACTION:g} (plus {tex_sci(DEF.EQUALITY_TOLERANCE)}~p.u.)',
         f'{MCH.ESS_DAY_BALANCE_SLACK_FRACTION:g} (plus {plain_sci(DEF.EQUALITY_TOLERANCE)} p.u.)',
         sources=[code_line('model_construction_helpers.py', r'^ESS_DAY_BALANCE_SLACK_FRACTION = '),
                  code_line('model_construction_helpers.py', r'slack_ub = 0.0 if inactive else e_capacity \* ESS_DAY_BALANCE_SLACK_FRACTION \+ EQUALITY_TOLERANCE'),
                  code_line('definitions.py', r'^EQUALITY_TOLERANCE = ')])
    _ck('closure slacks of the shared ESS enabled in every network model',
        all(p.slacks.shared_ess.day_balance for p in [p_sp.transmission_network.params] + [p_sp.distribution_networks[k].params for _n, k in ADNS]),
        True, None)
    srow(G, '$c^{\\text{Cl}}$', 'c_Cl', 'Price of the daily closure slacks in the network models',
         'Price of the daily closure slacks in the network models', f'{tex_int(DEF.PENALTY_SHARED_ESS_BALANCE)}~\\euro{{}}/MWh',
         f'{fmt(DEF.PENALTY_SHARED_ESS_BALANCE)} EUR/MWh',
         sources=[code_line('definitions.py', r'^PENALTY_SHARED_ESS_BALANCE = '),
                  code_line('model_construction_helpers.py', r'total \+= base \* PENALTY_SHARED_ESS_BALANCE')]
         + [colsrc(r, '/slacks/shared_ess/day_balance') for r in params_of.values()])
    pen_ev = jsubtree_paths(PHASE_SPEC, '/s56_esso_slack_penalty')
    pen_sp = jsubtree_paths(SP_SPEC, '/s56_esso_slack_penalty')
    _ck('shared ESS slack penalty 1e4 in every expected-profile depth and every scenario-set entry',
        {v for _p, v in pen_ev} == {1e4} and len(pen_ev) == 2 and {v for _p, v in pen_sp} == {1e4}
        and len([p for p, _v in pen_sp if p.startswith('/entries/')]) == len(_json(SP_SPEC)['entries']),
        1e4, [pen_ev, pen_sp])
    srow(G, '$c^{\\sigma}$', 'c_sigma', 'Penalty of the shared ESS agents\' slacks, per MW or MVAr and interval',
         "Penalty of the shared ESS agents' slacks, per MW or MVAr and interval", tex_int(1e4), '10000',
         sources=[colsrc(PHASE_SPEC, p) for p, _v in pen_ev] + [colsrc(SP_SPEC, p) for p, _v in pen_sp]
         + [code_line('shared_energy_storage_data.py', r"esso_slack_penalty = getattr\(shared_ess_data.params, 'esso_slack_penalty', PENALTY_ESSO_SLACK\)")])
    srow(G, '$\\varepsilon^{\\text{E}}$', 'eps_E', 'Throughput weight of the shared ESS agents, per MW of charging or discharging and interval',
         'Throughput weight of the shared ESS agents, per MW of charging or discharging and interval',
         tex_sci(DEF.EPS_ESSO_THROUGHPUT), plain_sci(DEF.EPS_ESSO_THROUGHPUT),
         sources=[code_line('definitions.py', r'^EPS_ESSO_THROUGHPUT = '),
                  code_line('shared_energy_storage_data.py', r'slack_penalty \+= EPS_ESSO_THROUGHPUT \* throughput')])

    # -- scenario-wise coupling
    G = 'Scenario-wise coupling'
    ic, src_ic = jget(SP_SPEC, '/options_common/interface_coupling')
    _ck('scenario-wise coupling declared for every scenario-set entry, per-scenario voltage',
        ic.get('per_scenario_interface_coupling') is True and ic.get('per_scenario_voltage_mode') == 'per_scenario'
        and all(e['options'].get('interface_coupling') == ic for e in _json(SP_SPEC)['entries'].values())
        and admm.per_scenario_interface_coupling is False, ic, None)
    srow(G, '$\\omega_s$', 'omega_s', 'Scenarios and probabilities',
         'Scenarios and probabilities', '1 (expected profiles)', '1 (expected profiles)',
         '3 market $\\times$ 3 operation scenarios; $\\omega_s=1/9$', '3 market x 3 operation scenarios; omega_s = 1/9',
         sources=[src_pair, colsrc(SP_CASE, '/NumMarketScenarios, num_operation_scenarios'), colsrc(EV_CASE, '/NumMarketScenarios, num_operation_scenarios')])
    srow(G, '', '', 'Interface consensus channels', 'Interface consensus channels',
         'voltage; active and reactive exchange', 'voltage; active and reactive exchange',
         'voltage of each scenario; active and reactive commitment; active and reactive deviation of each scenario; '
         'scenario terms weighted by $\\omega_s$',
         'voltage of each scenario; active and reactive commitment; active and reactive deviation of each scenario; '
         'scenario terms weighted by omega_s',
         sources=[src_ic, code_line('shared_resources_planning.py', r'^def _wire_per_scenario_interface_coupling')])
    srow(G, '', '', 'Penalties of the interface channels', 'Penalties of the interface channels',
         '$\\rho^{\\text{V}}$, $\\rho^{\\text{PF}}$', 'rho_V, rho_PF',
         'the same $\\rho^{\\text{V}}$ and $\\rho^{\\text{PF}}$ for all scenarios, commitments and deviations; one adaptation per channel, '
         'on the combined residual $r^2=\\bar r^2+\\sum_{s}\\omega_s r_s^2$',
         'the same rho_V and rho_PF for all scenarios, commitments and deviations; one adaptation per channel, '
         'on the combined residual r^2 = rbar^2 + sum_s omega_s r_s^2',
         sources=[src_ic, code_line('shared_resources_planning.py', r'^def _interface_deviation_boyd_sumsq'),
                  code_line('shared_resources_planning.py', r'wired it\): r\^2 = rbar\^2 \+ sum_s omega_s')])

    # ---- the S4 CSV
    rows = [[str(i + 1), r['group'], r['symbol'], r['setting'], r['ev'], r['sp']] for i, r in enumerate(settings)]
    add_csv('csv/S4_numerical_settings.csv', ['row', 'group', 'symbol', 'setting', 'expected_profile', 'scenario_set'], rows,
            [('row', '', 'row number of the settings table', [], None),
             ('group', '', 'group of settings', [], None),
             ('symbol', '', 'manuscript symbol in plain text (empty where the manuscript defines none)', [], None),
             ('setting', '', 'setting', [], None),
             ('expected_profile', '', 'value in the expected-profile evaluations', [], None),
             ('scenario_set', '', 'value in the evaluations under the scenario set', [], None)],
            note='per-row sources in provenance.json, settings[]')

    # ================================================================================================== LaTeX
    def tabcells(label, caption, rows_cells):
        tables[label] = {'caption': caption, 'n_rows': len(rows_cells), 'n_cols': len(rows_cells[0]) if rows_cells else 0,
                         'cells': rows_cells}

    # Table: TN generators
    t_rows, cells = [], []
    for i, r in enumerate(tn_gen_rows):
        t = [r[0], r[1], r[2]] + [tex_cap(v) for v in r[3:]]
        t_rows.append(' & '.join(t) + ' \\\\')
        cells.append([{'text': c, 'csv': 'csv/S2_tn_generators.csv', 'csv_row': i + 1, 'column': h}
                      for c, h in zip(t, ['generator_id', 'node_id', 'type'] + [f'capacity_{y}_MW' for y in YEARS])])
    cap_tn = 'Generators of the TN and installed capacity in each representative year.'
    tabcells('tab:supp-tn-generators', cap_tn, cells)
    tab_tn = '\n'.join([
        '\\begin{table}[htbp]', '\\centering', f'\\caption{{{cap_tn}}}', '\\label{tab:supp-tn-generators}',
        '\\begin{tabular}{cclrrr}', '\\toprule',
        'Generator & Node & Type & \\multicolumn{3}{c}{Installed capacity, [MW]} \\\\', '\\cmidrule(lr){4-6}',
        '& & & ' + ' & '.join(str(y) for y in YEARS) + ' \\\\', '\\midrule', *t_rows, '\\bottomrule',
        '\\end{tabular}', '\\end{table}'])
    # Table: ADN RES generators
    t_rows, cells, last = [], [], None
    for i, r in enumerate(adn_gen_rows):
        if last is not None and r[0] != last:
            t_rows.append('\\midrule')
        first = r[0] != last
        last = r[0]
        t = [f'Node~{r[0]}' if first else '', r[1], r[2], r[3]] + [tex_cap(v) for v in r[4:]]
        t_rows.append(' & '.join(t) + ' \\\\')
        cells.append([{'text': c, 'csv': 'csv/S3_adn_res_generators.csv', 'csv_row': i + 1, 'column': h}
                      for c, h in zip(t, ['adn_node', 'generator_id', 'node_id', 'type'] + [f'capacity_{y}_MW' for y in YEARS])])
    cap_adn = 'RES generators of the ADNs and installed capacity in each representative year.'
    tabcells('tab:supp-adn-res-generators', cap_adn, cells)
    tab_adn = '\n'.join([
        '\\begin{table}[htbp]', '\\centering', f'\\caption{{{cap_adn}}}', '\\label{tab:supp-adn-res-generators}',
        '\\begin{tabular}{lcclrrr}', '\\toprule',
        'ADN at TN & Generator & Bus & Type & \\multicolumn{3}{c}{Installed capacity, [MW]} \\\\', '\\cmidrule(lr){5-7}',
        '& & & & ' + ' & '.join(str(y) for y in YEARS) + ' \\\\', '\\midrule', *t_rows, '\\bottomrule',
        '\\end{tabular}', '\\end{table}'])
    # Table: loads (three blocks of load, bus, FL ratio)
    n_l = len(loads_rows)
    per = math.ceil(n_l / 3)
    t_rows, cells = [], []
    for i in range(per):
        t, c = [], []
        for b in range(3):
            j = b * per + i
            if b:
                t.append('')
                c.append({'text': '', 'note': 'block separator'})
            if j < n_l:
                r = loads_rows[j]
                vals = [r[0], r[1], f'{float(r[2]) * 100:.2f}']
                t += vals
                c += [{'text': v, 'csv': 'csv/S3_adn_loads.csv', 'csv_row': j + 1, 'column': h,
                       **({'formula': '100 x fl_ratio, 2 decimals'} if h == 'fl_ratio' else {})}
                      for v, h in zip(vals, ['load_id', 'bus_id', 'fl_ratio'])]
            else:
                t += ['', '', '']
                c += [{'text': '', 'note': 'empty'}] * 3
        t_rows.append(' & '.join(t) + ' \\\\')
        cells.append(c)
    cap_ld = 'Flexible loads of the ADNs (identical in the three ADNs): bus and flexible-load ratio.'
    tabcells('tab:supp-adn-loads', cap_ld, cells)
    tab_ld = '\n'.join([
        '\\begin{table}[htbp]', '\\centering', '\\small', '\\setlength{\\tabcolsep}{4pt}',
        f'\\caption{{{cap_ld}}}', '\\label{tab:supp-adn-loads}',
        '\\begin{tabular}{ccr c ccr c ccr}', '\\toprule',
        ' & & '.join(['Load & Bus & FL ratio'] * 3) + ' \\\\',
        ' & & '.join([' &  & [\\%]'] * 3) + ' \\\\',
        '\\cmidrule(lr){1-3} \\cmidrule(lr){5-7} \\cmidrule(lr){9-11}', *t_rows, '\\bottomrule',
        '\\end{tabular}', '\\end{table}'])
    # Table: S4 settings (longtable)
    lt_rows, cells, last_g = [], [], None
    for i, r in enumerate(settings):
        if r['group'] != last_g:
            if last_g is not None:
                lt_rows.append('\\midrule')
            lt_rows.append(f'\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{r["group"]}}}}} \\\\')
            last_g = r['group']
        if r['same']:
            t = f'{r["symbol_tex"]} & {r["setting_tex"]} & \\multicolumn{{2}}{{>{{\\raggedright\\arraybackslash}}p{{0.42\\textwidth}}}}{{{r["ev_tex"]}}} \\\\'
            c = [{'text': r['symbol_tex'], 'settings_row': i + 1, 'field': 'symbol'},
                 {'text': r['setting_tex'], 'settings_row': i + 1, 'field': 'setting'},
                 {'text': r['ev_tex'], 'settings_row': i + 1, 'field': 'expected_profile = scenario_set'}]
        else:
            t = f'{r["symbol_tex"]} & {r["setting_tex"]} & {r["ev_tex"]} & {r["sp_tex"]} \\\\'
            c = [{'text': r['symbol_tex'], 'settings_row': i + 1, 'field': 'symbol'},
                 {'text': r['setting_tex'], 'settings_row': i + 1, 'field': 'setting'},
                 {'text': r['ev_tex'], 'settings_row': i + 1, 'field': 'expected_profile'},
                 {'text': r['sp_tex'], 'settings_row': i + 1, 'field': 'scenario_set'}]
        lt_rows.append(t)
        cells.append(c)
    cap_s4 = ('Numerical settings of the evaluations. Where the expected-profile evaluations and the evaluations under '
              'the scenario set differ, both values are given.')
    tabcells('tab:supp-numerical-settings', cap_s4, cells)
    head = ('Symbol & Setting & Expected profiles & Scenario set \\\\')
    tab_s4 = '\n'.join([
        '{\\small', '\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.11\\textwidth}>{\\raggedright\\arraybackslash}p{0.33\\textwidth}'
        '>{\\raggedright\\arraybackslash}p{0.20\\textwidth}>{\\raggedright\\arraybackslash}p{0.20\\textwidth}@{}}',
        f'\\caption{{{cap_s4}}}\\label{{tab:supp-numerical-settings}} \\\\', '\\toprule', head, '\\midrule', '\\endfirsthead',
        '\\caption[]{(continued)} \\\\', '\\toprule', head, '\\midrule', '\\endhead',
        '\\midrule', '\\multicolumn{4}{r}{(continued on the next page)} \\\\', '\\endfoot', '\\bottomrule', '\\endlastfoot',
        *lt_rows, '\\end{longtable}', '}'])

    def fig_env(rel, caption, label):
        return '\n'.join(['\\begin{figure}[htbp]', '\\centering',
                          f'\\includegraphics[width=\\textwidth]{{{os.path.basename(rel)}}}',
                          f'\\caption{{{caption}}}', f'\\label{{{label}}}', '\\end{figure}'])

    sty = 'Thin lines: the three scenarios (dotted, dashed, dash-dotted); thick lines: expected profile used in the planning search.'
    s1 = '\n'.join([
        '\\section{Market prices}', '\\label{sec:supp-s1}', '',
        ('Wholesale energy prices were obtained from the Portuguese TSO platform. Flexibility procurement prices are '
         'based on profiles from the ATTEST project repository, scaled to the base level of the case study '
         '(1$\\times$). For each price and each of the four seasonal representative days, three base profiles of 24 '
         'hourly prices for 2025 are used.' if V8D2 else
         'Wholesale energy prices were obtained from the Portuguese TSO platform and flexibility procurement prices from '
         'the ATTEST project repository. For each of the four seasonal representative days, the data provide three '
         'base profiles of 24 hourly prices for 2025.'),
        '',
        'Market scenarios are generated from these base profiles separately for each price and season. A Gaussian '
        'copula with Gaussian kernel-density marginals (bandwidth factor 0.10) is fitted to the standardized base profiles, '
        'and 100 synthetic daily profiles are sampled with a fixed random seed. For each representative year and day, '
        'three of these profiles are drawn as the market scenarios, each with probability 1/3, and multiplied by the '
        f'annual growth factors from 2025, {growth["Energy"] * 100:.2f}\\% for wholesale prices and '
        f'{growth["Flexibility"] * 100:.2f}\\% for flexibility prices. '
        'TN conventional generation is priced at the wholesale energy price of each scenario.',
        '',
        'The expected profiles used in the planning search are the probability-weighted means of the three market '
        'scenarios for each representative year, day and hour. '
        f'Figures~\\ref{{fig:supp-energy-prices}} and~\\ref{{fig:supp-flexibility-prices}} show the {FIG_YEAR} '
        + ('scenarios and expected profiles. The flexibility prices shown are the base prices of the case study '
           '(1$\\times$). The other price levels (0.5$\\times$, 0.75$\\times$ and 1.5$\\times$) scale the base prices '
           'uniformly over all hours, days and years; wholesale energy prices are not scaled. ' if V8D2 else
           'scenarios and expected profiles. The flexibility prices shown are the base prices of the case study '
           '(1$\\times$): the profiles generated from the data correspond to the 0.5$\\times$ level, and the base '
           'prices are these profiles multiplied by 2. The other price levels '
           '(0.5$\\times$, 0.75$\\times$ and 1.5$\\times$) scale the base prices uniformly over all hours, days and '
           'years; wholesale energy prices are not scaled. ' if V8 else
           'scenarios and expected profiles. The flexibility prices shown are the data-based prices; evaluations at '
           'multiples of the data-based prices scale them uniformly over all hours, days and years. ') +
        'The base profiles, the growth rates and the scenario and expected profiles of all representative years are '
        'provided as CSV files accompanying this supplement.',
        '',
        fig_env(fig_rel['S1_energy'], f'Wholesale energy prices of the market scenarios, {FIG_YEAR}. {sty}', 'fig:supp-energy-prices'),
        '',
        fig_env(fig_rel['S1_flexibility'],
                (f'Flexibility procurement prices of the market scenarios at the base level (1$\\times$), {FIG_YEAR}. {sty}'
                 if V8 else f'Data-based flexibility procurement prices of the market scenarios, {FIG_YEAR}. {sty}'),
                'fig:supp-flexibility-prices'), '', '\\clearpage', ''])
    s2 = '\n'.join([
        '\\section{Transmission network}', '\\label{sec:supp-s2}', '',
        'The TN is the IEEE 9-bus system. '
        'Table~\\ref{tab:supp-tn-generators} lists its generators: three conventional generators, priced at the '
        'wholesale energy price of each scenario, and six RES generators whose installed capacity changes between '
        'representative years.',
        '',
        tab_tn, '',
        'For each technology and season, the data provide three base profiles of available generation per unit of '
        'installed capacity. Operation scenarios are generated as for the market prices, with a Gaussian copula with '
        'kernel-density marginals (bandwidth factor 0.10) fitted to the min--max normalized base profiles of each technology '
        'and season and 100 sampled profiles. For each representative year and day, each generator draws three of '
        'these profiles, which are multiplied by its installed capacity in that year. The three operation scenarios '
        'have probability 1/3 each. The operation scenarios of the TN and of each ADN are drawn independently and are '
        'paired by index. The expected profiles are the probability-weighted means for each representative year, day '
        'and hour.',
        '',
        f'Figure~\\ref{{fig:supp-tn-res}} shows the available TN wind and solar PV generation in {FIG_YEAR}, summed over '
        'the generators of each technology. The base profiles and the profiles of every generator in all '
        'representative years are provided as CSV files.',
        '',
        fig_env(fig_rel['S2_res'], f'Available TN wind and solar PV generation, {FIG_YEAR}, summed over generators. {sty}',
                'fig:supp-tn-res'), '', '\\clearpage', ''])
    s3_figs = []
    for n, k in ADNS:
        s3_figs += [fig_env(fig_rel[f'S3_{k}_res'], f'ADN at TN node~{k}: available wind and solar PV generation, {FIG_YEAR}, summed over generators. {sty}', f'fig:supp-adn{k}-res'), '',
                    fig_env(fig_rel[f'S3_{k}_demand'], f'ADN at TN node~{k}: total active and reactive demand of the 32 flexible loads, {FIG_YEAR}. {sty}', f'fig:supp-adn{k}-demand'), '',
                    fig_env(fig_rel[f'S3_{k}_flex'], f'ADN at TN node~{k}: total upward and downward flexibility limits of the 32 flexible loads, {FIG_YEAR}; downward limits are shown as negative values. {sty}', f'fig:supp-adn{k}-flexibility'), '']
    ri_text = ', '.join(f'{r:g}' for _k, (r, _b) in ri.items())
    s3 = '\n'.join([
        '\\section{Distribution networks}', '\\label{sec:supp-s3}', '',
        'The three ADNs, connected to TN nodes ' + ', '.join(str(k) for _n, k in ADNS[:-1]) + f' and {ADNS[-1][1]}, are based on the IEEE 33-bus '
        'system and share its topology, line data and loads. They differ in their RES generators '
        f'(Table~\\ref{{tab:supp-adn-res-generators}}) and in the rating of the interface transformer, {ri_text}~MVA, respectively. '
        'Bus, branch and interface data are provided as CSV files.',
        '',
        tab_adn, '',
        'Every ADN bus except bus~1 supplies a flexible load. The active demand of a load consists of a static part '
        'and a flexible part. The static part is the base active load of the bus multiplied by an hourly profile; the '
        'reactive demand is obtained in the same way from the base reactive load. The flexible part, and the upward and '
        'downward flexibility limits of the load, are the ADN-level flexible-load profile and flexibility limits '
        'multiplied by the flexible-load ratio of the load (Table~\\ref{tab:supp-adn-loads}). The static and reactive '
        f'parts grow by {adn_growth[(5, "Load")] * 100:.2f}\\% per year and the flexible part and the flexibility limits '
        f'by {adn_growth[(5, "Flexible Load")] * 100:.2f}\\% per year from 2025. Reactive-power flexibility is not '
        f'offered: its limits are set to {tex_sci(DEF.EQUALITY_TOLERANCE)}~p.u.',
        '',
        tab_ld, '',
        'The data provide three base profiles per season for the hourly load multipliers of every load, for the '
        'ADN-level flexible-load profile and flexibility limits, and for the available RES generation per unit of '
        'installed capacity. Operation scenarios are generated with a Gaussian copula with kernel-density marginals '
        '(bandwidth factor 0.10, 100 sampled profiles, min--max normalization): jointly for the active and reactive '
        'multipliers of each load and season, jointly for the flexible-load profile and the two flexibility limits, '
        'and for each RES technology and season as in the TN. The copula of the flexible-load profile and limits is '
        'fitted to the base profiles of all four seasons together. For each representative year and day, every load '
        'and generator draws its own three profiles. The three operation scenarios have probability 1/3 each and are '
        'drawn independently of those of the TN and the other ADNs. The expected profiles are the '
        'probability-weighted means for each representative year, day and hour.',
        '',
        f'Figures~\\ref{{fig:supp-adn5-res}}--\\ref{{fig:supp-adn9-flexibility}} show the {FIG_YEAR} profiles of the '
        'three ADNs, summed over generators or loads. The base profiles, base loads, and the scenario and expected '
        'profiles of every generator and load in all representative years are provided as CSV files.',
        '', *s3_figs, '\\clearpage', ''])
    s4 = '\n'.join([
        '\\section{Numerical settings}', '\\label{sec:supp-s4}', '',
        f'Table~\\ref{{tab:supp-numerical-settings}} lists the solver tolerances, normalization factors, initial '
        'penalties and adaptation parameters, residual tolerances, storage-model numerical settings and the settings '
        'of the scenario-wise coupling used in the evaluations. Symbols follow the nomenclature of the main text. '
        'The same parameter files are used for the expected-profile evaluations and for the evaluations under the '
        'scenario set; the second and third columns differ only where the configuration of the evaluations differs.',
        '', tab_s4, ''])
    first, rest = s4.split('\n', 1)
    s4 = first + '\n' + EURO_PROVIDE + '\n' + rest     # the results fragments' line, after the \section line
    texs = {'s1.tex': s1, 's2.tex': s2, 's3.tex': s3, 's4.tex': s4}
    for name, t in texs.items():
        files[name] = (t + '\n').encode('utf-8')

    # ================================================================================================== checks on outputs
    all_tex = '\n'.join(texs.values())
    n_tables = len(re.findall(r'\\begin\{(table|longtable)\}', all_tex))
    _ck('S1-S4 hold exactly four tables (the manuscript cites Table S5 for the first table of S5)',
        n_tables == N_TABLES_EXPECTED, N_TABLES_EXPECTED, n_tables)
    labels = re.findall(r'\\label\{([^}]+)\}', all_tex)
    refs = re.findall(r'\\ref\{([^}]+)\}', all_tex)
    _ck('labels unique; every \\ref resolves to a label of these fragments', len(labels) == len(set(labels))
        and set(refs) <= set(labels), sorted(set(refs) - set(labels)), sorted(labels))
    _ck('every table and figure is referenced in the text', {l for l in labels if l.startswith(('tab:', 'fig:'))}
        - set(refs) <= {f'fig:supp-adn{k}-{w}' for _n, k in ADNS for w in ('res', 'demand', 'flexibility')}
        - {'fig:supp-adn5-res', 'fig:supp-adn9-flexibility'}, set(), sorted({l for l in labels if l.startswith(('tab:', 'fig:'))} - set(refs)))
    _ck('no hard-coded supplement numbering ("S1".."S8", "Table S") in the fragments',
        not re.search(r'\bS[1-8]\b|Table~?S\d', all_tex), None, re.findall(r'\bS[1-8]\b|Table~?S\d', all_tex))
    pkgs_cmds = set(re.findall(r'\\(usepackage|documentclass|subfloat|subfigure|resizebox)', all_tex))
    _ck('no preamble commands, subfigures or resizebox in the fragments', not pkgs_cmds, set(), pkgs_cmds)
    for name in texs:
        _ck(f'{name} starts with \\section', texs[name].startswith('\\section{'), True, texs[name][:30])
        qp = GS.v6_quote_paren_faults(texs[name])
        _ck(f'{name}: every line balances its LaTeX quotes and parentheses', not qp, [], qp[:10])
    missed = [t for t in GS.V6_QP_PLANTS if not GS.v6_quote_paren_faults(t)]
    _ck('quote / parenthesis balance check: every planted defect flagged (negative control)', not missed, [], missed)
    eur = [(n, m.start()) for n, t in texs.items() for m in re.finditer(r'EUR', t)]
    _ck('no "EUR" in the LaTeX fragments (the euro sign is \\euro, as in S5-S8)', not eur, [], eur)
    _ck('\\euro defined by the fragment that uses it (\\providecommand, as in S5-S8)',
        all(EURO_PROVIDE in t for t in texs.values() if '\\euro' in t.replace(EURO_PROVIDE, '')), True, None)
    figs_in_tex = set(re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', all_tex))
    figs_made = {os.path.basename(r) for r in fig_rel.values()}
    _ck('every generated figure is included exactly once and nothing else is included',
        figs_in_tex == figs_made and len(re.findall(r'\\includegraphics', all_tex)) == len(figs_made), sorted(figs_made), sorted(figs_in_tex))
    hits = []
    for name, t in texs.items():
        hits += scan_text(t, name)
    for rel, b in files.items():
        if rel.endswith('.csv'):
            text = b.decode('utf-8')
            rr = list(csv.reader(io.StringIO(text)))
            hits += scan_text(','.join(rr[0]), f'{rel} header')
            cats = set()
            for r in rr[1:]:
                for v in r:
                    try:
                        float(v)
                    except ValueError:
                        cats.add(v)
            hits += scan_text(' | '.join(sorted(cats)), f'{rel} text cells')
    for rel, p in prov_files.items():
        for c in p.get('columns', []):
            hits += scan_text(c['description'], f'{rel} column {c["name"]} description')
    _ck('terminology scan: no internal code names, plan codes, keys, paths or process terms in the LaTeX, CSV headers, '
        'CSV text cells or column descriptions', not hits, [], hits[:20])
    # tex vs csv cell agreement for the generator tables
    ok = all(float(c['text']) == float(next(r for j, r in enumerate(tn_gen_rows) if j + 1 == c['csv_row'])[
        ['generator_id', 'node_id', 'type', *[f'capacity_{y}_MW' for y in YEARS]].index(c['column'])])
        for row in tables['tab:supp-tn-generators']['cells'] for c in row if c['column'].startswith('capacity'))
    _ck('printed TN capacities equal the CSV values', ok, True, ok)
    return files, prov_files, tables, settings, {'scenario_set': rec_sp, 'expected_profile': rec_ev}, findings, fig_rel


# ======================================================================================================================
#  inputs_v7: supplement v9 draft 1 (--v9-draft1). Text only; every number and every data / figure file from inputs_v6.
# ======================================================================================================================
V9D1_ENV_RX = re.compile(r'\\begin\{(table|figure)\}\[htbp\]\n.*?\\end\{\1\}|'
                         r'\{\\small\n\\begin\{longtable\}.*?\\end\{longtable\}\n\}', re.S)
V9D1_ENV_COUNTS = {'s1.tex': 2, 's2.tex': 2, 's3.tex': 11, 's4.tex': 1}


def _v9_rows(src_dir, name):
    with open(os.path.join(REPO, src_dir, 'csv', name), encoding='utf-8', newline='') as h:
        return list(csv.DictReader(h))


def _v9_word(n):
    if n not in V9D1_WORDS:
        raise RuntimeError(f'no word for {n}')
    return V9D1_WORDS[n]


def _v9_call_keywords(rel, func, called):
    """Keyword names passed in every call of `called` inside the function `func` of the file `rel` (ast; read only)."""
    import ast
    tree = ast.parse(open(os.path.join(REPO, rel), encoding='utf-8').read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func]
    if len(fn) != 1:
        raise RuntimeError(f'{rel}: function {func} found {len(fn)} times')
    calls = [n for n in ast.walk(fn[0]) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == called]
    return [sorted(k.arg for k in c.keywords) for c in calls], [len(c.args) for c in calls]


def build_v9_draft1():
    """The inputs_v7 part (supplement v9 draft 1): returns (files {rel: bytes}, provenance dict). Reads only inputs_v6
    (committed) and two production source files (ast, the sampling defaults); writes nothing."""
    import inspect
    import network_data as NDATA
    src = V9D1_SRC
    ref_prov = _json(os.path.join(src, 'provenance.json'))
    ref_checks = _json(os.path.join(src, 'checks.json'))
    _ck('v9 draft 1: inputs_v6 checks.json all_ok', ref_checks.get('all_ok') is True, True, ref_checks.get('all_ok'))
    src_files = sorted(os.path.relpath(os.path.join(r, f), os.path.join(REPO, src))
                       for r, _d, fs in os.walk(os.path.join(REPO, src)) for f in fs if f not in LAUNCH_LOGS)
    dirty = [f for f in src_files if not GS._committed_clean(os.path.join(src, f))]
    _ck('v9 draft 1: every file of inputs_v6 is committed and clean', not dirty, [], dirty)
    data = {}
    for rel in src_files:
        if rel.startswith(('csv/', 'figures/')):
            data[rel] = open(os.path.join(REPO, src, rel), 'rb').read()
            _src(os.path.join(src, rel))
    bad = [rel for rel, b in data.items() if ref_prov['files'].get(rel, {}).get('sha256') != _sha_bytes(b)]
    _ck('v9 draft 1: every CSV and figure of inputs_v6 = its provenance sha256 (copied byte for byte, never '
        'regenerated)', not bad and set(data) == set(ref_prov['files']), [], bad + sorted(set(data) ^ set(ref_prov['files'])))
    old = {n: open(os.path.join(REPO, src, n), encoding='utf-8').read() for n in ('s1.tex', 's2.tex', 's3.tex', 's4.tex')}
    for n in old:
        _src(os.path.join(src, n))

    # ---- values, read from inputs_v6's CSVs (never typed) -----------------------------------------------------------
    g = {r['price']: float(r['annual_growth_rate']) for r in _v9_rows(src, 'S1_market_growth_rates.csv')}
    _ck('v9 draft 1: market growth rates for energy and flexibility', set(g) == {'energy', 'flexibility'}, None, g)
    ag = {}
    for r in _v9_rows(src, 'S3_adn_growth_rates.csv'):
        ag.setdefault(r['quantity'], set()).add(float(r['annual_growth_rate']))
    _ck('v9 draft 1: ADN growth rates (static, flexible) are the same in the three ADNs',
        set(ag) == {'static_demand', 'flexible_demand'} and all(len(v) == 1 for v in ag.values()), None,
        {k: sorted(v) for k, v in ag.items()})
    adn_nodes = [k for _n, k in ADNS]
    br = [r for r in _v9_rows(src, 'S3_ieee33_branches.csv') if r['branch_id'] == '1']
    ri = [float(br[0][f'rating_adn_node{k}_MVA']) for k in adn_nodes] if len(br) == 1 else []
    _ck('v9 draft 1: branch 1 of the IEEE 33-bus data is the interface transformer, rated per ADN',
        len(br) == 1 and br[0]['element'] == 'transformer' and len(ri) == 3, None, br)
    loads = _v9_rows(src, 'S3_adn_loads.csv')
    buses = [int(r['bus_id']) for r in loads]
    fl_sum = math.fsum(float(r['fl_ratio']) for r in loads)
    _ck('v9 draft 1: one load at each bus from 2 to the last bus; ratios sum to one (|sum - 1| < 1e-12)',
        buses == list(range(2, 2 + len(loads))) and abs(fl_sum - 1) < 1e-12, None,
        {'n_loads': len(loads), 'buses': [buses[0], buses[-1]], 'fl_ratio_sum': fl_sum})
    n_bus = len(_v9_rows(src, 'S3_ieee33_buses.csv'))
    _ck('v9 draft 1: 33 buses in the IEEE 33-bus data (bus 1 + one load bus each)', n_bus == 33 == len(loads) + 1, 33,
        n_bus)
    tn = _v9_rows(src, 'S2_tn_generators.csv')
    n_conv = sum(r['type'] == 'Conventional' for r in tn)
    n_res = sum(r['type'] in ('Wind', 'Solar PV') for r in tn)
    _ck('v9 draft 1: TN generators = conventional + wind / solar PV', n_conv + n_res == len(tn), len(tn),
        [n_conv, n_res])
    scen = {}
    for name in ('S1_market_scenarios.csv', 'S2_tn_res_scenarios.csv', 'S3_adn_demand_scenarios.csv',
                 'S3_adn_res_scenarios.csv'):
        rr = _v9_rows(src, name)
        scen[name] = (sorted({r['profile'] for r in rr if r['profile'].startswith('scenario_')}),
                      sorted({r['probability'] for r in rr if r['profile'].startswith('scenario_')}))
    n_m = len(scen['S1_market_scenarios.csv'][0])
    n_o = {len(v[0]) for k, v in scen.items() if not k.startswith('S1_')}
    _ck('v9 draft 1: three market and three operating scenarios, each with probability 1/3 (as stored)',
        n_m == 3 and n_o == {3} and all(v[1] == [repr(1 / 3)] for v in scen.values()), None, scen)
    n_o = n_o.pop()
    n_joint = n_m * n_o
    st = {int(r['row']): r for r in _v9_rows(src, 'S4_numerical_settings.csv')}
    stop_n = int(st[22]['expected_profile'].split()[0])
    cyc = int(st[23]['expected_profile'].split()[0])
    _ck('v9 draft 1: S4 settings rows: stopping rule "<n> consecutive cycles"; cycle limit "<n> cycles"; scenario-set '
        'probability omega_s = 1/(market x operation)',
        st[22]['setting'] == 'Stopping rule' and st[22]['expected_profile'].startswith(f'{stop_n} consecutive cycles')
        and st[23]['expected_profile'].startswith(f'{cyc} cycles') and
        st[32]['scenario_set'] == f'{n_m} market x {n_o} operation scenarios; omega_s = 1/{n_joint}', None,
        [st[22]['expected_profile'], st[23]['expected_profile'], st[32]['scenario_set']])
    nbase = {}
    for name in ('S1_market_base_profiles.csv', 'S2_tn_res_base_profiles.csv', 'S3_adn_load_base_profiles.csv',
                 'S3_adn_flexibility_base_profiles.csv', 'S3_adn_res_base_profiles.csv'):
        rr = _v9_rows(src, name)
        nbase[name] = sorted({r['base_profile'] for r in rr})
    _ck('v9 draft 1: three base profiles in every base-profile CSV', all(v == ['1', '2', '3'] for v in nbase.values()),
        None, nbase)
    n_hours = sum(1 for c in _v9_rows(src, 'S1_market_base_profiles.csv')[0] if re.fullmatch(r'h\d\d', c))
    _ck('v9 draft 1: 24 hourly values per profile', n_hours == 24, 24, n_hours)
    # the typed constants of the sampling description (bandwidth factor 0.10, 100 synthetic profiles): production's
    # defaults, and the two call sites pass neither
    sig_m = inspect.signature(SRP._generate_market_price_scenarios).parameters
    sig_o = inspect.signature(NDATA._generate_operational_scenarios).parameters
    kw_m = _v9_call_keywords('shared_resources_planning.py', '_read_market_data_from_file',
                             '_generate_market_price_scenarios')
    kw_o = _v9_call_keywords('network_data.py', '_read_network_data', '_generate_operational_scenarios')
    sampling = {'market_defaults': [sig_m['n_samples'].default, sig_m['bandwidth'].default],
                'operational_defaults': [sig_o['n_samples'].default, sig_o['bandwidth'].default],
                'market_call_keywords': kw_m, 'operational_call_keywords': kw_o,
                'sources': [_src('shared_resources_planning.py'), _src('network_data.py')]}
    _ck('v9 draft 1: 100 synthetic profiles and bandwidth factor 0.10 = production\'s defaults; the market and '
        'operational call sites pass neither (one call each, one positional argument, random_seed only)',
        sampling['market_defaults'] == [100, 0.10] and sampling['operational_defaults'] == [100, 0.10] and
        kw_m == ([['random_seed']], [1]) and kw_o == ([['random_seed']], [1]), None, sampling)
    pct = lambda v: f'{v * 100:.2f}'
    nodes_tilde = '~' + ', '.join(str(k) for k in adn_nodes[:-1]) + f' and~{adn_nodes[-1]}'
    ri_text = ', '.join(f'{r:g}' for r in ri[:-1]) + f' and {ri[-1]:g}'
    W3, WJ = _v9_word(n_m), _v9_word(n_joint)

    # ---- environments of inputs_v6, verbatim (three captions re-worded) ---------------------------------------------
    envs = {}
    for n, t in old.items():
        e = [m.group(0) for m in V9D1_ENV_RX.finditer(t)]
        _ck(f'v9 draft 1: {n} of inputs_v6 holds {V9D1_ENV_COUNTS[n]} table / figure environments, each once',
            len(e) == V9D1_ENV_COUNTS[n] and all(t.count(x) == 1 for x in e), V9D1_ENV_COUNTS[n], len(e))
        envs[n] = e
    caps = {}
    for lab, (c_old, c_new) in V9D1_CAPTIONS.items():
        c_new = c_new.format(n_joint=WJ)
        hit = [(n, i) for n, es in envs.items() for i, x in enumerate(es) if f'\\label{{{lab}}}' in x]
        ok = len(hit) == 1 and ref_prov['tables'][lab]['caption'] == c_old
        if ok:
            n, i = hit[0]
            x = envs[n][i]
            ok = x.count(f'\\caption{{{c_old}}}') == 1
            envs[n][i] = x.replace(f'\\caption{{{c_old}}}', f'\\caption{{{c_new}}}')
        _ck(f'v9 draft 1: caption of {lab} = inputs_v6 provenance caption, replaced exactly once', ok, c_old,
            ref_prov['tables'].get(lab, {}).get('caption'))
        caps[lab] = {'inputs_v6': c_old, 'v9_draft1': c_new}
    E = envs

    # ---- the text (external proposal JES_S1-S4 with the Planner's corrections C1-C3) --------------------------------
    s1 = '\n'.join([
        '\\section{Market Prices and Scenario Generation}', '\\label{sec:supp-s1}', '',
        'Wholesale energy prices were obtained from the Portuguese transmission system operator\'s platform. Prices for '
        'downward demand flexibility were derived from the ATTEST project profiles, scaled to the base level of the '
        'case study (1$\\times$). '      # Planner correction C1 (the author's ruling of 2026-12-13)
        'Figures~\\ref{fig:supp-energy-prices} and~\\ref{fig:supp-flexibility-prices} show the '
        f'{W3} market scenarios and their expected hourly prices for each representative day in {FIG_YEAR}.',
        '',
        'For each price series and season, a Gaussian copula with Gaussian kernel density marginals (bandwidth factor '
        f'0.10) was fitted to {_v9_word(len(nbase["S1_market_base_profiles.csv"]))} standardized {n_hours}-hour '
        'profiles. Each fitted model generated 100 synthetic daily profiles using a fixed random seed. For each '
        f'representative year and day, {W3} profiles were drawn separately for each price series and paired by index '
        f'to form {W3} equally probable market scenarios. The annual growth rates relative to 2025 were '
        f'{pct(g["energy"])}\\% for wholesale prices and {pct(g["flexibility"])}\\% for flexibility prices. '
        'Conventional generation in the transmission network (TN) was valued at the corresponding hourly wholesale '
        'price.',
        '',
        'The investment search used the probability-weighted mean price in each hour. The flexibility prices in '
        'Figure~\\ref{fig:supp-flexibility-prices} define the base case ($1\\times$). The alternative price levels '
        '($0.5\\times$, $0.75\\times$ and $1.5\\times$) scale the base flexibility prices uniformly across all hours, '
        'days and years, leaving wholesale prices unchanged. The archive provides the base profiles, annual growth '
        'rates, scenario prices and expected prices for all representative years.',
        '', E['s1.tex'][0], '', E['s1.tex'][1], '', '\\clearpage', ''])
    s2 = '\n'.join([
        '\\section{Transmission Network Data}', '\\label{sec:supp-s2}', '',
        f'Table~\\ref{{tab:supp-tn-generators}} lists the {_v9_word(n_conv)} conventional generators and '
        f'{_v9_word(n_res)} renewable generators in the IEEE 9-bus TN. The installed capacities of the wind and solar '
        'photovoltaic (PV) generators vary across planning periods.',
        '', E['s2.tex'][0], '',
        f'For each technology and season, {_v9_word(len(nbase["S2_tn_res_base_profiles.csv"]))} profiles of available '
        'power per unit of installed capacity were normalized using min--max scaling. A Gaussian copula with kernel '
        'density marginals (bandwidth factor 0.10) was fitted to these profiles to generate 100 synthetic daily '
        f'profiles. For each representative year and day, {_v9_word(n_o)} profiles were drawn for each generator and '
        'scaled by its installed capacity in that year.',
        '',
        f'Figure~\\ref{{fig:supp-tn-res}} shows the available wind and solar PV generation in {FIG_YEAR}, aggregated by '
        'technology. The archive provides the base profiles and the scenario and expected profiles for each generator '
        'in all representative years.',
        '', E['s2.tex'][1], '', '\\clearpage', ''])
    s3 = '\n'.join([
        '\\section{Distribution Network Data and Demand Flexibility}', '\\label{sec:supp-s3}', '',
        f'The active distribution networks (ADNs) connected to TN nodes{nodes_tilde} share the IEEE {n_bus}-bus '
        'topology, line parameters and load locations. Their base demands and renewable generation portfolios differ. '
        'Table~\\ref{tab:supp-adn-res-generators} lists the renewable generators in each ADN. The interface '
        f'transformers at nodes{nodes_tilde} are rated at {ri_text}~MVA, respectively. The archive provides the bus, '
        'branch and interface data.',
        '', E['s3.tex'][0], '',
        f'Each ADN supplies {len(loads)} flexible loads (FLs), one at each bus from {buses[0]} to {buses[-1]}. Hourly '
        'multipliers applied to the base active and reactive demands determine the static component of active demand '
        'and the reactive demand, respectively. Table~\\ref{tab:supp-adn-loads} gives the share of the ADN-level '
        'flexible demand and of the upward and downward flexibility limits allocated to each load. These shares are '
        f'common to all {_v9_word(len(adn_nodes))} ADNs and sum to one within each network.',
        '',
        f'From 2025 onwards, static active demand and reactive demand grow by {pct(ag["static_demand"].copy().pop())}\\% '
        f'per year. Flexible demand and both activation limits grow by {pct(ag["flexible_demand"].copy().pop())}\\% per '
        'year. Each FL can shift demand between hours while preserving its daily energy consumption. Only downward '
        f'activation is remunerated. The model sets the reactive flexibility limits to {tex_sci(DEF.EQUALITY_TOLERANCE)}'
        '~p.u. to represent the absence of this service.',
        '', E['s3.tex'][1], '',
        f'The input data include {_v9_word(len(nbase["S3_adn_load_base_profiles.csv"]))} daily profiles per season for '
        'each demand multiplier, the flexible component of demand, both activation limits and renewable generation per '
        'unit of capacity. For each load and season, a joint model was fitted to the active and reactive demand '
        'multipliers. For flexible demand and its two activation limits, the joint model used observations pooled '
        'across all four seasons. Each fit used min--max normalization and a Gaussian copula with kernel density '
        'marginals (bandwidth factor 0.10) to generate 100 synthetic profiles. For each representative year and day, '
        f'{_v9_word(n_o)} profiles per load were then sampled separately for each quantity. Renewable generation '
        'profiles were obtained as described in Section~\\ref{sec:supp-s2}.',
        '',
        f'The TN and the {_v9_word(len(adn_nodes))} ADNs were sampled independently. Pairing their profiles by index '
        f'yielded {_v9_word(n_o)} equally probable operating scenarios. Market and operating scenarios were assumed '
        f'independent. Their {WJ} combinations therefore have probability $1/{n_joint}$ each. The expected operating '
        f'profiles are the hourly probability-weighted means of the {_v9_word(n_o)} operating scenarios.',
        '',
        f'Figures~\\ref{{fig:supp-adn5-res}}--\\ref{{fig:supp-adn9-flexibility}} show the {FIG_YEAR} profiles of '
        'renewable generation, demand and flexibility limits aggregated within each ADN. The archive provides the '
        'underlying base data and the scenario and expected profiles for each load and generator in all '
        'representative years.',
        '', *[x for e in E['s3.tex'][2:] for x in (e, '')], '\\clearpage', ''])
    s4 = '\n'.join([
        '\\section{Numerical and Coordination Settings}', EURO_PROVIDE, '\\label{sec:supp-s4}', '',
        'Table~\\ref{tab:supp-numerical-settings} gives the solver and coordination settings for the investment '
        'evaluations described in Appendix~A of the main article. '
        'Symbols follow the nomenclature of the main article. '      # Planner correction C3
        f'The two rightmost columns distinguish evaluations using expected profiles from those using all {WJ} joint '
        'scenarios. A single entry spanning both columns applies to both formulations.',
        '',
        'During screening, a plan can be classified once the residual test is satisfied for '
        f'{_v9_word(stop_n)} consecutive coordination cycles. Evaluations used to confirm investment decisions and '
        f'report storage savings run for {cyc} cycles. The {WJ}-scenario evaluations use a common storage schedule and '
        'day-ahead interface commitments across scenarios. The physical acceptance checks used for the '
        'expected-profile comparisons do not apply to these evaluations (Appendix~A.5).',
        '', E['s4.tex'][0], ''])
    texs = {'s1.tex': s1, 's2.tex': s2, 's3.tex': s3, 's4.tex': s4}

    # ---- checks on the fragments (the v6 builder's, on the new text) -------------------------------------------------
    all_tex = '\n'.join(texs.values())
    for n, t in texs.items():
        env_new = [m.group(0) for m in V9D1_ENV_RX.finditer(t)]
        _ck(f'v9 draft 1: {n}: its environments = inputs_v6\'s, in order, the re-worded captions apart',
            env_new == E[n], len(E[n]), len(env_new))
        _ck(f'{n} starts with \\section', t.startswith('\\section{'), True, t[:30])
        qp = GS.v6_quote_paren_faults(t)
        _ck(f'{n}: every line balances its LaTeX quotes and parentheses', not qp, [], qp[:10])
    n_tables = len(re.findall(r'\\begin\{(table|longtable)\}', all_tex))
    _ck('S1-S4 hold exactly four tables (the manuscript cites Table S5 for the first table of S5)',
        n_tables == N_TABLES_EXPECTED, N_TABLES_EXPECTED, n_tables)
    labels = re.findall(r'\\label\{([^}]+)\}', all_tex)
    refs = re.findall(r'\\ref\{([^}]+)\}', all_tex)
    old_labels = re.findall(r'\\label\{([^}]+)\}', '\n'.join(old.values()))
    _ck('labels = inputs_v6\'s labels, in order; unique; every \\ref resolves to a label of these fragments',
        labels == old_labels and len(labels) == len(set(labels)) and set(refs) <= set(labels),
        sorted(set(refs) - set(labels)), labels)
    _ck('every table and figure is referenced in the text', {l for l in labels if l.startswith(('tab:', 'fig:'))}
        - set(refs) <= {f'fig:supp-adn{k}-{w}' for _n, k in ADNS for w in ('res', 'demand', 'flexibility')}
        - {'fig:supp-adn5-res', 'fig:supp-adn9-flexibility'}, set(),
        sorted({l for l in labels if l.startswith(('tab:', 'fig:'))} - set(refs)))
    _ck('no hard-coded supplement numbering ("S1".."S8", "Table S") in the fragments',
        not re.search(r'\bS[1-8]\b|Table~?S\d', all_tex), None, re.findall(r'\bS[1-8]\b|Table~?S\d', all_tex))
    pkgs_cmds = set(re.findall(r'\\(usepackage|documentclass|subfloat|subfigure|resizebox)', all_tex))
    _ck('no preamble commands, subfigures or resizebox in the fragments', not pkgs_cmds, set(), pkgs_cmds)
    missed = [t for t in GS.V6_QP_PLANTS if not GS.v6_quote_paren_faults(t)]
    _ck('quote / parenthesis balance check: every planted defect flagged (negative control)', not missed, [], missed)
    eur = [(n, m.start()) for n, t in texs.items() for m in re.finditer(r'EUR', t)]
    _ck('no "EUR" in the LaTeX fragments (the euro sign is \\euro, as in S5-S8)', not eur, [], eur)
    figs_in_tex = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', all_tex)
    _ck('every figure of inputs_v6 is included exactly once and nothing else is included',
        sorted(figs_in_tex) == sorted(os.path.basename(r) for r in data if r.startswith('figures/')),
        sorted(os.path.basename(r) for r in data if r.startswith('figures/')), sorted(figs_in_tex))
    hits = []
    for n, t in texs.items():
        hits += scan_text(t, n)
    _ck('terminology scan: no internal code names, plan codes, keys, paths or process terms in the LaTeX', not hits,
        [], hits[:20])
    c123 = {'C1': 'Prices for downward demand flexibility were derived from the ATTEST project profiles, scaled to the '
                  'base level of the case study (1$\\times$).' in s1,
            'C2': f'\\caption{{Numerical settings of the evaluations with expected profiles and with {WJ} joint '
                  'scenarios.}' in s4,
            'C3': 'Appendix~A of the main article. Symbols follow the nomenclature of the main article. The two '
                  'rightmost' in s4}
    _ck('v9 draft 1: the Planner\'s corrections C1-C3 are in the text verbatim', all(c123.values()), None, c123)

    files = {**data, **{n: (t + '\n').encode('utf-8') for n, t in texs.items()}}
    prov = json.loads(json.dumps(ref_prov))
    for lab, c in caps.items():
        prov['tables'][lab]['caption'] = c['v9_draft1']
    prov['v9_draft1'] = {
        'source_part': src, 'source_commit': GS._git('log', '-1', '--format=%H', '--', src),
        'source_provenance_sha256': _src(os.path.join(src, 'provenance.json')),
        'copied_byte_for_byte': sorted(data),
        'fragments_inputs_v6_sha256': {n: _src(os.path.join(src, n)) for n in old},
        'fragments_sha256': {n: _sha_bytes(files[n]) for n in texs},
        'captions': caps,
        'values_read': {'market_growth': g, 'adn_growth': {k: sorted(v) for k, v in ag.items()},
                        'interface_transformer_MVA': dict(zip(adn_nodes, ri)), 'n_loads': len(loads),
                        'load_buses': [buses[0], buses[-1]], 'fl_ratio_sum': fl_sum, 'n_buses': n_bus,
                        'tn_generators': {'conventional': n_conv, 'renewable': n_res}, 'n_market': n_m,
                        'n_operating': n_o, 'n_joint': n_joint, 'stopping_rule_cycles': stop_n, 'cycle_limit': cyc,
                        'base_profiles': nbase, 'n_hours': n_hours, 'equality_tolerance': DEF.EQUALITY_TOLERANCE,
                        'sampling_constants': sampling, 'fig_year': FIG_YEAR},
        'text': 'the external proposal JES_S1-S4 (manuscript_review/supplement_v9_proposals/JES_S1-S4_proposal.zip) '
                'with the Planner corrections C1-C3, written in build_v9_draft1 of this script',
        'corrections_present': c123,
    }
    prov['findings'] = list(prov.get('findings', [])) + [{'v9_draft1': 'text only; every CSV and figure copied from '
                                                                       'inputs_v6; three captions re-worded'}]
    return files, prov


def main_v9_draft1(args):
    """--v9-draft1: the inputs_v7 part into V9D1_OUT (or --out-dir, scratch). Writes only when every check holds."""
    copies = GS.other_copies('supp6_inputs.py')
    if copies:
        _log(f'refused: another copy is running: {copies}')
        return 1
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
        if out_dir == REPO or out_dir.startswith(REPO + os.sep):
            raise SystemExit('--out-dir must be outside the repository')
        canonical = False
    else:
        out_dir, canonical = os.path.join(REPO, V9D1_OUT), True
    if os.path.exists(out_dir) and set(os.listdir(out_dir)) - LAUNCH_LOGS:
        _log(f'refused: {out_dir} holds {sorted(set(os.listdir(out_dir)) - LAUNCH_LOGS)[:5]}; never overwritten')
        return 1
    _log(f'v9 draft 1 (inputs_v7): out_dir = {out_dir} (canonical: {canonical}); source {V9D1_SRC}')
    try:
        files, prov = build_v9_draft1()
    except Exception:
        traceback.print_exc()
        _log('FAILED during the build; nothing written')
        return 1
    guards = {'own': GUARD, 'gen_supplement': GS.GUARD, 'expected_profiles': AA.GUARD}
    gfail = {k: g.verify(0) for k, g in guards.items()}
    _ck('every armed guard at exactly 0 solves and 0 process launches', not any(gfail.values()), {}, gfail)
    _ck('pickle.load / pickle.loads never called', PICKLE_COUNTS == {'load': 0, 'loads': 0}, {'load': 0, 'loads': 0},
        dict(PICKLE_COUNTS))
    all_ok = all(c['ok'] for c in CHECKS)
    if not all_ok:
        _log(f'refused: {sum(not c["ok"] for c in CHECKS)} check(s) failed; nothing written')
        return 1
    with open(os.path.abspath(__file__), 'rb') as h:
        script_sha = _sha_bytes(h.read())
    prov['script'] = {'path': SCRIPT_REL, 'sha256': script_sha, 'committed_clean': GS._committed_clean(SCRIPT_REL),
                      'mode': '--v9-draft1'}
    prov['git_head'] = GS._git('rev-parse', 'HEAD')
    prov['v9_draft1']['inputs_sha256_this_build'] = dict(sorted(SOURCES.items()))
    prov_text = GRIO.dumps(prov, indent=1, default=GRIO.json_default_item)
    checks_text = GRIO.dumps({'schema': 'supplement_v6_inputs_checks_v1', 'all_ok': all_ok, 'n_checks': len(CHECKS),
                              'n_failed': sum(not c['ok'] for c in CHECKS), 'checks': CHECKS,
                              'guards': {k: dict(g.counts) for k, g in guards.items()},
                              'pickle_counts': dict(PICKLE_COUNTS)}, indent=1, default=GRIO.json_default_item)
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'csv'), exist_ok=True)
    for rel, b in sorted(files.items()):
        with open(os.path.join(out_dir, rel), 'xb') as h:
            h.write(b)
    for name, text in (('provenance.json', prov_text), ('checks.json', checks_text)):
        with open(os.path.join(out_dir, name), 'x') as h:
            h.write(text + '\n')
    _log(f'{len(CHECKS)} checks, 0 failed; wrote {len(files)} files + provenance.json + checks.json')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', help='scratch output directory OUTSIDE the repository (determinism checks)')
    ap.add_argument('--v8-base-level', action='store_true',
                    help=f'inputs_v3 (supplement v8 draft): Fig. S2 and the flexibility rows of S1_market_scenarios.csv '
                         f'at the base price level (1x); default output {V8_OUT}; every other output byte-identical '
                         f'to {OUT_DEFAULT}')
    ap.add_argument('--v8-draft2', action='store_true',
                    help=f'inputs_v4 (supplement v8 draft 2): --v8-base-level with the author\'s S1 wording (decision 1) '
                         f'and the flexibility rows of S1_market_base_profiles.csv at the base level (1x); default '
                         f'output {V8D2_OUT}; every other output byte-identical to {V8_OUT}')
    ap.add_argument('--v8-draft3', action='store_true',
                    help=f'inputs_v5 (supplement v8 draft 3): --v8-draft2 with the price_level description of '
                         f'S1_market_scenarios.csv in the author\'s form (ruling R1); default output {V8D3_OUT}; every '
                         f'output but provenance.json / checks.json byte-identical to {V8D2_OUT}')
    ap.add_argument('--v8-draft4', action='store_true',
                    help=f'inputs_v6 (supplement v8 draft 4): --v8-draft3 into {V8D4_OUT}; every output and every file '
                         f'description identical to {V8D3_OUT}')
    ap.add_argument('--v9-draft1', action='store_true',
                    help=f'inputs_v7 (supplement v9 draft 1): the new S1-S4 text into {V9D1_OUT}; every CSV and figure '
                         f'copied byte for byte from {V9D1_SRC} (no production read, nothing regenerated)')
    args = ap.parse_args()
    global V8, V8D2, V8D3, V8D4, V9D1
    if args.v9_draft1:
        if args.v8_draft4 or args.v8_draft3 or args.v8_draft2 or args.v8_base_level:
            _log('refused: --v9-draft1 excludes the --v8-* modes')
            return 1
        V9D1 = True
        return main_v9_draft1(args)
    if sum(map(bool, (args.v8_draft4, args.v8_draft3, args.v8_draft2, args.v8_base_level))) > 1:
        _log('refused: --v8-draft4 includes --v8-draft3, which includes --v8-draft2, which includes --v8-base-level; '
             'give one of them')
        return 1
    V8D4 = bool(args.v8_draft4)
    V8D3 = bool(args.v8_draft3) or V8D4
    V8D2 = bool(args.v8_draft2) or V8D3
    V8 = bool(args.v8_base_level) or V8D2
    copies = GS.other_copies('supp6_inputs.py')
    if copies:
        _log(f'refused: another copy is running: {copies}')
        return 1
    out_dir, canonical = resolve_out_dir(args)
    if os.path.exists(out_dir):
        extra = sorted(set(os.listdir(out_dir)) - LAUNCH_LOGS)
        if extra:
            _log(f'refused: {out_dir} holds {extra[:5]}; outputs are never overwritten')
            return 1
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'csv'), exist_ok=True)
    _log(f'out_dir = {out_dir} (canonical: {canonical})')
    try:
        files, prov_files, tables, settings, reads, findings, fig_rel = build(out_dir)
    except Exception:
        traceback.print_exc()
        _log('FAILED during the build; nothing but figures may have been written')
        return 1
    for rel, b in sorted(files.items()):
        with open(os.path.join(out_dir, rel), 'xb') as h:
            h.write(b)
    for rel in fig_rel.values():
        with open(os.path.join(out_dir, rel), 'rb') as h:
            prov_files[rel]['sha256'] = _sha_bytes(h.read())
    if V8D2:    # inputs_v4: every output but s1.tex and S1_market_base_profiles.csv is byte-identical to inputs_v3
        ref = os.path.join(REPO, V8_OUT)
        outs = sorted(list(files) + list(fig_rel.values()))
        refs = sorted(os.path.relpath(os.path.join(r, f), ref) for r, _d, fs in os.walk(ref) for f in fs
                      if f not in LAUNCH_LOGS and f not in ('provenance.json', 'checks.json'))
        _ck('v8 draft 2: the output file set equals inputs_v3', outs == refs, refs, outs)
        same, diff = [], []
        for rel in outs:
            with open(os.path.join(out_dir, rel), 'rb') as h:
                a = h.read()
            b = open(os.path.join(ref, rel), 'rb').read() if os.path.isfile(os.path.join(ref, rel)) else None
            (same if a == b else diff).append(rel)
        _ck('v8 draft 2: every output except s1.tex and S1_market_base_profiles.csv is byte-identical to inputs_v3 '
            '(draft 1; Fig. S2 and S1_market_scenarios.csv included)', set(diff) == V8D2_CHANGED,
            sorted(V8D2_CHANGED), sorted(diff))
        findings.append({'v8_draft2_identical_to_inputs_v3': {'reference': V8_OUT, 'identical': same, 'changed': diff}})
        s1t = files['s1.tex'].decode('utf-8')
        author = ('Flexibility procurement prices are based on profiles from the ATTEST project repository, scaled to '
                  'the base level of the case study (1$\\times$).')
        _ck('v8 draft 2: s1.tex holds the author\'s sentence verbatim; no 0.5x / x2 sentence; the other levels scale the '
            'base prices; wholesale prices not scaled', author in s1t and 'correspond to the 0.5' not in s1t and
            'multiplied by 2' not in s1t and 'the data provide' not in s1t and
            '(0.5$\\times$, 0.75$\\times$ and 1.5$\\times$) scale the base prices' in s1t and
            'wholesale energy prices are not scaled' in s1t, True, None)
        bpc = [c for c in prov_files['csv/S1_market_base_profiles.csv']['columns'] if c['name'] == 'price'][0]
        _ck('v8 draft 2: the price column of S1_market_base_profiles.csv labels the flexibility rows as the base level '
            '(1x)', bpc['description'].endswith('flexibility rows at the base price level of the case study (1x)')
            and 'multiplied' not in bpc['description'] and '0.5x' not in bpc['description'], True,
            bpc['description'])
    if V8D3:    # inputs_v5: every output (CSVs, figures, fragments) is byte-identical to inputs_v4; only the description
        ref = os.path.join(REPO, V8D2_OUT)
        outs = sorted(list(files) + list(fig_rel.values()))
        refs = sorted(os.path.relpath(os.path.join(r, f), ref) for r, _d, fs in os.walk(ref) for f in fs
                      if f not in LAUNCH_LOGS and f not in ('provenance.json', 'checks.json'))
        _ck('v8 draft 3: the output file set equals inputs_v4', outs == refs, refs, outs)
        same, diff = [], []
        for rel in outs:
            with open(os.path.join(out_dir, rel), 'rb') as h:
                a = h.read()
            b = open(os.path.join(ref, rel), 'rb').read() if os.path.isfile(os.path.join(ref, rel)) else None
            (same if a == b else diff).append(rel)
        _ck('v8 draft 3: every output (CSVs, figures, fragments) is byte-identical to inputs_v4 (draft 2)', not diff,
            [], sorted(diff))
        findings.append({'v8_draft3_identical_to_inputs_v4': {'reference': V8D2_OUT, 'identical': same,
                                                               'changed': diff}})
        ref_prov = json.load(open(os.path.join(ref, 'provenance.json'), encoding='utf-8'))
        lvl = {rel: [c['description'] for c in p.get('columns', []) if c['name'] == 'price_level']
               for rel, p in prov_files.items()}
        lvl = {k: v for k, v in lvl.items() if v}
        dchg = [[rel, c0['name'], c0['description'], c1['description']]
                for rel, p in sorted(prov_files.items()) for c1 in p.get('columns', [])
                for c0 in ref_prov['files'].get(rel, {}).get('columns', []) if c0['name'] == c1['name'] and
                c0['description'] != c1['description']]
        _ck('v8 draft 3: the one changed column description is price_level of S1_market_scenarios.csv, in the author\'s '
            'form (base level 1x, the other levels scale uniformly; no "multiplied", "divided", "x 2")',
            lvl == {'csv/S1_market_scenarios.csv': [V8D3_LEVEL_DESC]} and
            [d[:2] for d in dchg] == [['csv/S1_market_scenarios.csv', 'price_level']] and
            not re.search(r'multipl|divided|\b2\b', V8D3_LEVEL_DESC), [['csv/S1_market_scenarios.csv', 'price_level']],
            dchg)
        findings.append({'v8_draft3_description_changes': dchg})
    if V8D4:    # inputs_v6: every output and every file description identical to inputs_v5 (draft 3)
        ref = os.path.join(REPO, V8D3_OUT)
        outs = sorted(list(files) + list(fig_rel.values()))
        refs = sorted(os.path.relpath(os.path.join(r, f), ref) for r, _d, fs in os.walk(ref) for f in fs
                      if f not in LAUNCH_LOGS and f not in ('provenance.json', 'checks.json'))
        _ck('v8 draft 4: the output file set equals inputs_v5', outs == refs, refs, outs)
        same, diff = [], []
        for rel in outs:
            with open(os.path.join(out_dir, rel), 'rb') as h:
                a = h.read()
            b = open(os.path.join(ref, rel), 'rb').read() if os.path.isfile(os.path.join(ref, rel)) else None
            (same if a == b else diff).append(rel)
        _ck('v8 draft 4: every output (CSVs, figures, fragments) is byte-identical to inputs_v5 (draft 3)', not diff,
            [], sorted(diff))
        ref_files = json.load(open(os.path.join(ref, 'provenance.json'), encoding='utf-8'))['files']
        mine = json.loads(GRIO.dumps(dict(sorted(prov_files.items())), default=GRIO.json_default_item))
        fdiff = sorted(k for k in set(ref_files) | set(mine) if ref_files.get(k) != mine.get(k))
        _ck('v8 draft 4: every file entry of provenance.json (descriptions, sources, sha256) equals inputs_v5', not fdiff,
            [], fdiff)
        findings.append({'v8_draft4_identical_to_inputs_v5': {'reference': V8D3_OUT, 'identical': same,
                                                               'changed': diff, 'provenance_files_changed': fdiff}})
    if V8 and not V8D2:      # inputs_v3: every output but the three v8 changes is byte-identical to inputs_v2
        ref = os.path.join(REPO, OUT_DEFAULT)
        outs = sorted(list(files) + list(fig_rel.values()))
        refs = sorted(os.path.relpath(os.path.join(r, f), ref) for r, _d, fs in os.walk(ref) for f in fs
                      if f not in LAUNCH_LOGS and f not in ('provenance.json', 'checks.json'))
        _ck('v8: the output file set equals inputs_v2', outs == refs, refs, outs)
        same, diff = [], []
        for rel in outs:
            with open(os.path.join(out_dir, rel), 'rb') as h:
                a = h.read()
            b = open(os.path.join(ref, rel), 'rb').read() if os.path.isfile(os.path.join(ref, rel)) else None
            (same if a == b else diff).append(rel)
        _ck('v8: every output except s1.tex, S1_market_scenarios.csv and the flexibility-price figure is byte-identical '
            'to inputs_v2 (the energy-price figure and S1_market_base_profiles.csv included)', set(diff) == V8_CHANGED,
            sorted(V8_CHANGED), sorted(diff))
        findings.append({'v8_identical_to_inputs_v2': {'reference': OUT_DEFAULT, 'identical': same, 'changed': diff}})
    if V8:
        dbs = [(n, m.start()) for n in ('s1.tex', 's2.tex', 's3.tex', 's4.tex')
               for m in re.finditer(r'data-based|Data-based', files[n].decode('utf-8'))]
        dbs += [(f'{rel} column {c["name"]}', 0) for rel, p in prov_files.items() for c in p.get('columns', [])
                if re.search(r'data-based', c['description'], re.I)]
        _ck('v8: no "data-based" in the fragments or the column descriptions', not dbs, [], dbs)
    guards = {'own': GUARD, 'gen_supplement': GS.GUARD, 'expected_profiles': AA.GUARD}
    gfail = {k: g.verify(0) for k, g in guards.items()}
    _ck('every armed guard at exactly 0 solves and 0 process launches', not any(gfail.values()), {}, gfail)
    _ck('pickle.load / pickle.loads never called', PICKLE_COUNTS == {'load': 0, 'loads': 0}, {'load': 0, 'loads': 0},
        dict(PICKLE_COUNTS))
    head = GS._git('rev-parse', 'HEAD')
    with open(os.path.abspath(__file__), 'rb') as h:
        script_sha = _sha_bytes(h.read())
    prov = {
        'schema': 'supplement_v6_inputs_provenance_v1',
        'script': {'path': SCRIPT_REL, 'sha256': script_sha}, 'git_head': head,
        'inputs_sha256': dict(sorted(SOURCES.items())),
        'reads': {k: {kk: vv for kk, vv in v.items()} for k, v in reads.items()},
        'files': dict(sorted(prov_files.items())),
        'tables': tables,
        'settings': [{'row': i + 1, **{k: v for k, v in r.items()}} for i, r in enumerate(settings)],
        'findings': findings,
        'formulas': {
            'expected_profile': 'expected[t] = sum_s w_s A[s, t] (numpy float64, np.sum(w[:, None] * A, axis=0)); w = production probabilities (1/3 each)',
            'kappa_E': 'sigma / median over the 48 TN and DN blocks of w_yd = Y_y D_d / (1 + r)^(y - 2025)',
            'figure_totals': 'sum over generators (by technology) or loads of the p.u. value x base_MVA',
            'fl_ratio_percent': '100 x fl_ratio, printed with 2 decimals',
        },
    }
    all_ok = all(c['ok'] for c in CHECKS)
    prov_text = GRIO.dumps(prov, indent=1, default=GRIO.json_default_item)
    checks_text = GRIO.dumps({'schema': 'supplement_v6_inputs_checks_v1', 'all_ok': all_ok, 'n_checks': len(CHECKS),
                   'n_failed': sum(not c['ok'] for c in CHECKS), 'checks': CHECKS,
                   'guards': {k: dict(g.counts) for k, g in guards.items()}, 'pickle_counts': dict(PICKLE_COUNTS)},
                             indent=1, default=GRIO.json_default_item)
    for name, text in (('provenance.json', prov_text), ('checks.json', checks_text)):
        with open(os.path.join(out_dir, name), 'x') as h:
            h.write(text + '\n')
    _log(f'{len(CHECKS)} checks, {sum(not c["ok"] for c in CHECKS)} failed; wrote {len(files)} files + '
         f'{len(fig_rel)} figures + provenance.json + checks.json')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
