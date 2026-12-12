"""P5.15 S56, author item 1c (2026-12-12): end-of-planning-period SoH of the SELECTED unit (plan n5_y2030_p1_e4, 1 MVA /
4 MWh at node 5, installed in 2030) under the three aging settings, from the Part C records and the baseline record.
ZERO SOLVES, NO MODEL BUILD, NO PICKLE LOAD. A new file: nothing earlier is edited.

STYLE. As ms_figures_v1/fig_soh_reference_unit_t3.pdf: `manuscript_review/fig_storage_profiles.py` (FSP) is IMPORTED
with its --us mode on (implies --v2) -- page and axes rectangles, fonts and printed sizes, y limits and ticks, line
widths, markers, legend placement, the 0.70 line style and its legend text; the series colours are imported from
`p515_s56_ms_figures.py` (SOH_STYLE). `draw_soh_n5` below is p515_s56_ms_figures.draw_soh_t3 with the x points of the
selected unit (2030, 2035, 2040) in place of FSP.SOH_X (2025, 2030, 2035, 2040) and the x limits shifted accordingly
(the same 0.6-year margin each side: 2029.4 .. 2040.6). Nothing else differs.

SERIES (x = 2030 installation, 2035 = end of the 2030-2034 planning period, 2040 = end of 2035-2039):
  "Cycling and calendar aging"  baseline record 241b04a8 (case-file ageing, TV in the objective)
  "Cycling aging only"          Part C entry B n5_cycling_only 83636293 (ageing on, calendar retention 1.0, TV in)
  "No aging"                    Part C entry A n5_no_ageing c52b52b1 (ageing off, TV in)
  values  degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json /table[i]/per_period/<2030|2035>/soh_end, i by `row`
          (the evaluator's per-period SoH = s56_cost_breakdown per_cohort_throughput['5']['2030|<y>'].soh_cumul); the
          2030 point = 1.0 = the cohort's SoH chain initial value (prev_soh = 1.00 at y == y_inv,
          shared_energy_storage_data.py), as the 2025 point of the reference figure. Straight segments between
          end-of-period values (the reference figure's convention; not modelled intra-period values).
  floor   0.70 = FSP.SOH_MIN_LINE, checked equal to each record's node-5 floor_row_lower read-back.
CHECKS: N0 the evaluator output is the real-mode run with every check held; N1 soh_end == s56_cost_breakdown soh_cumul
(exact) per series and period; N2 identity (eval key16, candidate key of the plan, model_variant, TV flag in);
N3 floor read-back == 0.70 == the drawn line; N4 record terminal_soh_min_over_active_cohort_years == min(series);
N5 legend labels == manuscript_tables_v4/tables.json T3 row labels (baseline / cycling_only / no_ageing); N6 every
plotted value inside the y limits; N7 deterministic PDF (drawn twice, equal sha256) and no clipped text; W1 caption
wording ("base flexibility prices (1×)", "planning period", "300 coordination cycles", "net saving"; none of
"reference flexibility price", "block", "K = 300").
SOURCES are verified against EVERY manifest that lists them (the eval dir's child_manifest_sha256.json; the Part C
evidence manifest degr_ladder_n5_2x_evidence_manifest_sha256.json; manuscript_tables_v4_manifest_sha256.json); a source
missing from a listing, or whose sha256 differs, stops the run before any figure.
GUARDS: SolveProfileGuard(permitted=()) installed before any project import, verified at exactly 0 (and the imported
v1 module's guard); pickle.load / loads / Unpickler and pyomo Model.__init__ blocked with 0 calls (both counters).
OUTPUT data/SRP1/Results/P515S56/ms_figures_v4/ (created here; REFUSES if it exists; every output opened 'x'):
fig_soh_selected_unit_n5.pdf, preview_fig_soh_selected_unit_n5_1.00textwidth.png (not a deliverable),
fig_soh_selected_unit_n5.csv, ms_figures_v4_data.json (every plotted value with source path, sha256 and key path; the
checks), CAPTIONS.md (caption proposal), manifest_inputs_sha256.json (written before the figure), manifest_sha256.json;
`--post-run` writes manifest_post_run_sha256.json (outputs, both logs, this script).
Command (repo root, canonical interpreter, attached, both streams captured):
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v4.py \\
        > data/SRP1/Results/P515S56/ms_figures_v4_stdout.log 2> data/SRP1/Results/P515S56/ms_figures_v4_stderr.log
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures_v4.py --post-run
Exit: 0 = figure written and every check holds; 3 = a check failed (figure not written); 1 = fault / refusal.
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

GUARD = SolveProfileGuard(permitted=(), label='P5.15 S56 ms figures v4, selected-unit SoH (never solves)').install()

PICKLE_COUNTS = {'load': 0, 'loads': 0, 'Unpickler': 0}


def _blocked(kind):
    def f(*_a, **_k):
        PICKLE_COUNTS[kind] += 1
        raise RuntimeError(f'v4: pickle.{kind} called -- no pickle loads are permitted')
    return f


pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')

from pyomo.core.base.PyomoModel import Model as _PyomoModel  # noqa: E402

BUILD_COUNTS = {'Model.__init__': 0}


def _blocked_model_init(*_a, **_k):
    BUILD_COUNTS['Model.__init__'] += 1
    raise RuntimeError('v4: pyomo Model.__init__ called -- no model builds are permitted')


_PyomoModel.__init__ = _blocked_model_init

import p515_s56_ms_figures as MS1  # noqa: E402 -- installs its own guard and blockers; read-only reuse

pickle.load, pickle.loads, pickle.Unpickler = _blocked('load'), _blocked('loads'), _blocked('Unpickler')
_PyomoModel.__init__ = _blocked_model_init

import gate_result_io as GRIO  # noqa: E402

FSP = MS1.FSP
plt = MS1.plt
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

S56 = MS1.S56
OUT_DEFAULT = os.path.join(S56, 'ms_figures_v4')
EVAL_JSON = os.path.join(S56, 'degr_ladder_n5_2x_eval_v1', 'degr_ladder_n5_eval.json')
MAN_N5 = os.path.join(S56, 'degr_ladder_n5_2x_evidence_manifest_sha256.json')
TABLES_JSON = MS1.TABLES_JSON
MAN_TABLES = MS1.MAN_TABLES
PART_C = os.path.join(S56, 'degr_ladder_n5_2x_v1', 'launches', 'launch_001', 'evals')
DIRS = {'baseline': os.path.join(S56, 'phase2x_ev_v2', 'launches', 'launch_006', 'evals',
                                 '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'),
        'cycling_only': os.path.join(PART_C, '83636293ff524c31_n5_cycling_only'),
        'no_ageing': os.path.join(PART_C, 'c52b52b11d972308_n5_no_ageing')}
EVAL_ROW = {'baseline': 'baseline', 'cycling_only': 'n5_cycling_only', 'no_ageing': 'n5_no_ageing'}
KEY16 = {'baseline': '241b04a8d9d43881', 'cycling_only': '83636293ff524c31', 'no_ageing': 'c52b52b11d972308'}
VARIANT = {'baseline': None,
           'cycling_only': {'ageing_enabled': True, 'available_energy_soh_point': 'end',
                            'calendar_retention_per_year': 1.0, 'eol_retention_r': 0.8},
           'no_ageing': {'ageing_enabled': False, 'available_energy_soh_point': 'end',
                         'calendar_retention_per_year': 0.985, 'eol_retention_r': 0.8}}
FLOOR_PATH = {'baseline': ('ess_ageing_verified_pre_run', 'readback_pre_run', 'per_node', '5', 'readback',
                           'floor_row_lower'),
              'cycling_only': ('model_variant_readback_pre_run', 'per_node', '5', 'readback', 'floor_row_lower'),
              'no_ageing': ('model_variant_readback_pre_run', 'per_node', '5', 'readback', 'floor_row_lower')}
LABELS = {'baseline': 'Cycling and calendar aging', 'cycling_only': 'Cycling aging only', 'no_ageing': 'No aging'}
ARMS = MS1.T3_ARMS                       # ('baseline', 'cycling_only', 'no_ageing'): drawing order of the reference
SOH_STYLE = MS1.SOH_STYLE
NODE, COHORT, PERIODS = '5', '2030', ('2030', '2035')
SOH_X_N5 = (2030, 2035, 2040)            # installation (start of 2030); ends of the 2030-34 and 2035-39 planning periods
XLIM_N5 = (2029.4, 2040.6)               # the reference's 0.6-year margins (2024.4 .. 2040.6) about the new x points
YLIM = (0.56, 1.02)                      # the reference's y limits (draw_soh_t3 / FSP.draw_soh)
STEM = 'fig_soh_selected_unit_n5'
OUT_DATA = 'ms_figures_v4_data.json'
OUT_CSV = f'{STEM}.csv'
OUT_CAPTIONS = 'CAPTIONS.md'
OUT_MAN_IN = 'manifest_inputs_sha256.json'
OUT_MAN = 'manifest_sha256.json'
OUT_POST = 'manifest_post_run_sha256.json'
LOGS = (os.path.join(S56, 'ms_figures_v4_stdout.log'), os.path.join(S56, 'ms_figures_v4_stderr.log'))
PDF_META = {'Creator': 'p515_s56_ms_figures_v4.py (style: manuscript_review/fig_storage_profiles.py --us)',
            'CreationDate': None, 'ModDate': None}
RETIRED_TERMS = ('reference flexibility price', 'block', 'K = 300', 'K=300')
NEW_TERMS = ('base flexibility prices (1×)', 'planning period', '300 coordination cycles', 'net saving')

_sha, _json, _tracked, _git, _log, _manifest_entry = MS1._sha, MS1._json, MS1._tracked, MS1._git, MS1._log, \
    MS1._manifest_entry


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write_x(out_dir, name, data, mode='w'):
    with open(os.path.join(out_dir, name), 'x' if mode == 'w' else 'xb',
              **({'encoding': 'utf-8', 'newline': ''} if mode == 'w' else {})) as h:
        h.write(data)


def source_plan():
    child = lambda d: os.path.join(d, 'child_manifest_sha256.json')  # noqa: E731
    plan = [(EVAL_JSON, [MAN_N5]), (TABLES_JSON, [MAN_TABLES])]
    for arm in ARMS:
        d = DIRS[arm]
        mans = [child(d)] + ([MAN_N5] if arm != 'baseline' else [])
        plan += [(os.path.join(d, 's56_cost_breakdown.json'), mans), (os.path.join(d, 'evaluation_record.json'), mans)]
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


def _dig(obj, path):
    for k in path:
        obj = obj[k]
    return obj


def build(sha, checks):
    ev = _json(EVAL_JSON)
    checks.add('b', 'N0 evaluator output: real mode, every check held', ev.get('dry_run') is False
               and ev.get('n_failed') == 0, [ev.get('dry_run'), ev.get('n_checks'), ev.get('n_failed')])
    tj = _json(TABLES_JSON)
    t3 = [t for t in tj['tables'] if t['id'] == 'T3']
    t3_labels = {}
    for r in t3[0]['rows']:
        arms = {c.rsplit('.', 1)[1] for c in r['cells']}
        t3_labels[arms.pop()] = r['label']
    sohs, series, n1, n2, n3, n4 = {}, [], {}, {}, {}, {}
    for arm in ARMS:
        lab = EVAL_ROW[arm]
        ti = [i for i, t in enumerate(ev['table']) if t['row'] == lab]
        assert len(ti) == 1, arm
        t = ev['table'][ti[0]]
        row = ev['rows'][lab]
        vals = [t['per_period'][y]['soh_end'] for y in PERIODS]
        sohs[arm] = [1.0] + vals
        cb_rel = os.path.join(DIRS[arm], 's56_cost_breakdown.json')
        rec_rel = os.path.join(DIRS[arm], 'evaluation_record.json')
        cb, rec = _json(cb_rel), _json(rec_rel)
        cbv = [cb['per_cohort_throughput'][NODE][f'{COHORT}|{y}']['soh_cumul'] for y in PERIODS]
        n1[arm] = {'evaluator': vals, 's56_cost_breakdown': cbv, 'equal': vals == cbv}
        n2[arm] = {'eval_dir': row['eval_dir'], 'eval_key16': t['eval_key16'], 'expected_key16': KEY16[arm],
                   'candidate_key': row['identity']['candidate_key'], 'model_variant': row['identity']['model_variant'],
                   'tv_in_objective': row['identity']['s56_terminal_value_in_objective']}
        n3[arm] = {'floor_row_lower': _dig(rec, FLOOR_PATH[arm]), 'key_path': '/' + '/'.join(FLOOR_PATH[arm])}
        n4[arm] = {'terminal_soh_min_over_active_cohort_years':
                   rec['storage_per_node'][NODE]['terminal_soh_min_over_active_cohort_years'], 'min_series': min(vals)}
        series.append({'arm': arm, 'label': LABELS[arm], 'eval_key16': t['eval_key16'], 'x_year': list(SOH_X_N5),
                       'soh': sohs[arm],
                       'x2030_point': {'value': 1.0, 'definition': 'initial value of the cohort SoH chain (prev_soh = '
                                       '1.00 at y == y_inv, shared_energy_storage_data.py); installation, start of 2030'},
                       'sources': [{'x_year': 2035 + 5 * j, 'planning_period': t['per_period'][y]['period'],
                                    'value': vals[j], 'path': EVAL_JSON, 'sha256': sha[EVAL_JSON],
                                    'key_path': f'/table[{ti[0]}]/per_period/{y}/soh_end',
                                    'cross_check': {'path': cb_rel, 'sha256': sha[cb_rel],
                                                    'key_path': f'/per_cohort_throughput/{NODE}/{COHORT}|{y}/soh_cumul',
                                                    'value': cbv[j]}}
                                   for j, y in enumerate(PERIODS)]})
    checks.add('b', 'N1 soh_end == s56_cost_breakdown per_cohort_throughput soh_cumul per series and period (exact)',
               all(v['equal'] for v in n1.values()), n1)
    cand = {v['candidate_key'] for v in n2.values()}
    checks.add('b', 'N2 identity: eval key16 = the expected record per series and the dir name; one candidate key '
                    '(the plan); model_variant as frozen; TV in the objective in all three',
               all(v['eval_key16'] == v['expected_key16'] and os.path.basename(v['eval_dir']).startswith(v['eval_key16'])
                   and v['model_variant'] == VARIANT[a] and v['tv_in_objective'] is True for a, v in n2.items())
               and len(cand) == 1 and all(n2[a]['eval_dir'] == DIRS[a] for a in ARMS), n2)
    checks.add('b', 'N3 floor read-back (node 5 floor_row_lower) == 0.70 == the drawn line FSP.SOH_MIN_LINE',
               all(v['floor_row_lower'] == FSP.SOH_MIN_LINE for v in n3.values()) and FSP.SOH_MIN_LINE == 0.70, n3)
    checks.add('b', 'N4 record terminal_soh_min_over_active_cohort_years == min of the plotted end-of-period values',
               all(v['terminal_soh_min_over_active_cohort_years'] == v['min_series'] for v in n4.values()), n4)
    checks.add('b', 'N5 legend labels == manuscript_tables_v4 T3 row labels (same three aging settings)',
               t3_labels == LABELS, {'T3': t3_labels, 'drawn': LABELS})
    allv = [v for s in sohs.values() for v in s]
    checks.add('b', 'N6 every plotted value inside the y limits', all(YLIM[0] < v < YLIM[1] for v in allv),
               {'min': min(allv), 'max': max(allv), 'ylim': YLIM})
    tab = {t['row']: t for t in ev['table']}
    net = {arm: {'net_saving_with_credit_eur': tab[EVAL_ROW[arm]]['net_saving_with_credit'],
                 'net_saving_no_credit_eur': tab[EVAL_ROW[arm]]['net_saving_no_credit'],
                 'TV_K_eur': tab[EVAL_ROW[arm]]['TV_K'], 'I_eur': tab[EVAL_ROW[arm]]['I'],
                 'operating_saving_eur': tab[EVAL_ROW[arm]]['operating_saving'],
                 'source': {'path': EVAL_JSON, 'sha256': sha[EVAL_JSON],
                            'key_path': f'/table[row={EVAL_ROW[arm]}]/net_saving_with_credit | net_saving_no_credit'}}
           for arm in ARMS}
    data = {'figure': f'{STEM}.pdf', 'series': series,
            'floor': {'value': FSP.SOH_MIN_LINE, 'legend': FSP.SOH_MIN_STYLE['label'], 'per_series_readback': n3},
            'labels': LABELS, 'labels_cross_check': {'path': TABLES_JSON, 'sha256': sha[TABLES_JSON],
                                                     'key_path': '/tables[id=T3]/rows[*]/label'},
            'net_saving_for_caption': net,
            'joining': 'straight segments between end-of-period values (the reference figure convention); the model '
                       'has end-of-period SoH only, so the segments are not modelled intra-period values'}
    return sohs, data, net


def draw_soh_n5(sohs):
    """p515_s56_ms_figures.draw_soh_t3 with the selected unit's x points (2030, 2035, 2040)."""
    fig, ax = FSP._axes(FSP.SOH_PAGE_PT, FSP.SOH_AXES_PT)
    ax.grid(True)
    for arm in ARMS:
        c, ls, mk = SOH_STYLE[arm]
        ax.plot(SOH_X_N5, sohs[arm], color=c, ls=ls, lw=1.4, marker=mk, ms=3.5, mfc='white', mec=c, mew=1.0,
                label=LABELS[arm])
    ax.axhline(FSP.SOH_MIN_LINE, zorder=1.5, **FSP.SOH_MIN_STYLE)
    ax.set_xlim(*XLIM_N5)
    ax.set_ylim(*YLIM)
    ax.xaxis.set_major_locator(FixedLocator(list(SOH_X_N5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f'{int(round(v))}'))
    ax.yaxis.set_major_locator(FixedLocator([0.6, 0.7, 0.8, 0.9, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f'{v:.2f}'))
    fs = FSP._fs('soh')
    ax.tick_params(labelsize=fs['tick'])
    ax.set_xlabel('Year', labelpad=3.0, fontsize=fs['label'])
    ax.set_ylabel('SoH (–)', fontsize=fs['label'])
    ax.legend(loc='lower left', ncol=2, fontsize=fs['legend'], borderaxespad=0.4, handlelength=2.4,
              labelspacing=0.3, columnspacing=1.2)
    return fig


def _pdf_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', metadata=PDF_META)
    return buf.getvalue()


def caption(sohs, net):
    k = lambda v: f'{v / 1000:.1f}'  # noqa: E731
    return ['State of health (SoH) of the selected unit (1 MVA / 4 MWh at node 5, installed in 2030) at installation '
            'and at the end of each planning period (2030–2034 and 2035–2039) under three aging settings: cycling and '
            'calendar aging, cycling aging only, and no aging; the dash-dotted line marks the minimum SoH, 0.70.',
            'Expected-profile evaluations at the base flexibility prices (1×) after 300 coordination cycles; the SoH '
            f'at the end of the second planning period is {sohs["baseline"][2]:.3f}, {sohs["cycling_only"][2]:.3f} and '
            f'{sohs["no_ageing"][2]:.3f}, and the net saving F(0) − F(x), with the terminal value of the remaining '
            f'capacity credited, is {k(net["baseline"]["net_saving_with_credit_eur"])}, '
            f'{k(net["cycling_only"]["net_saving_with_credit_eur"])} and '
            f'{k(net["no_ageing"]["net_saving_with_credit_eur"])} k€.']


def check_wording(cap, checks):
    txt = ' '.join(cap)
    bad = [t for t in RETIRED_TERMS if t.lower() in txt.lower()]
    missing = [t for t in NEW_TERMS if t not in txt]
    checks.add('w', 'W1 caption wording: two lines; contains "base flexibility prices (1×)", "planning period", '
                    '"300 coordination cycles", "net saving"; none of "reference flexibility price", "block", "K = 300"',
               not bad and not missing and len(cap) == 2, {'retired_found': bad, 'missing': missing})


def captions_md(cap, sohs, net, written, script_sha, head):
    lines = ['# Caption proposal: SoH of the selected unit under three aging settings (author item 1c, 2026-12-12)', '',
             f'Figure `{STEM}.pdf` (sha256 `{written.get(STEM + ".pdf", "")}`), 1.00 \\textwidth, drawn by '
             f'`p515_s56_ms_figures_v4.py` (sha256 `{script_sha}`) at git HEAD `{head}`.', '',
             '## Caption (proposal; the Planner / author decide the text)', '', cap[0] + ' ' + cap[1], '',
             '## Values behind the caption (not caption text)', '',
             '| setting | record | SoH 2030 | SoH 2035 (end 2030–34) | SoH 2040 (end 2035–39) | net saving with credit '
             '(k€) | net saving without credit (k€) |', '|---|---|---|---|---|---|---|']
    for arm in ARMS:
        lines.append(f'| {LABELS[arm]} | {KEY16[arm][:8]} | {sohs[arm][0]:.4f} | {sohs[arm][1]:.4f} | '
                     f'{sohs[arm][2]:.4f} | {net[arm]["net_saving_with_credit_eur"] / 1000:.2f} | '
                     f'{net[arm]["net_saving_no_credit_eur"] / 1000:.2f} |')
    lines += ['', 'Objective convention: EUR of total discounted planning cost at 300 coordination cycles, 2 %, record '
              'level 2.0 (paper 1×); net saving with credit = F(0) − F(x), F = I + gross − TV; without credit = '
              'F(0) − (I + gross). Source: `degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json`.', '',
              'Worker remark (not caption text): the 2030 point is the installation value 1.0 (initial value of the '
              'SoH chain), as the 2025 point of the reference-unit figure; segments join end-of-period values and are '
              'not modelled intra-period values.', '']
    return '\n'.join(lines)


class Checks(MS1.Checks):
    pass


def post_run(out_dir):
    files = sorted(f for f in os.listdir(out_dir) if f != OUT_POST)
    man = {'created_utc': _utc(), 'script': os.path.basename(__file__), 'script_sha256': _sha(os.path.basename(__file__)),
           'files': {f: _sha(os.path.join(out_dir, f)) for f in files},
           'logs': {p: _sha(p) for p in LOGS if os.path.exists(os.path.join(REPO, p))}}
    _write_x(out_dir, OUT_POST, json.dumps(man, indent=1, sort_keys=True) + '\n')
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
        print(f'refused: output dir {out} exists (write-once)', file=sys.stderr)
        return 1
    os.makedirs(out)
    started = _utc()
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
              'imported_module': {'path': 'p515_s56_ms_figures.py', 'sha256': _sha('p515_s56_ms_figures.py'),
                                  'tracked_in_git': _tracked('p515_s56_ms_figures.py')},
              'script': {'path': os.path.basename(__file__), 'sha256': script_sha}}
    _write_x(out, OUT_MAN_IN, GRIO.dumps(man_in, indent=1, sort_keys=True, default=GRIO.json_default_item) + '\n')
    if not ok_src:
        print('refused: a source is missing or differs from a manifest listing', file=sys.stderr)
        return 1
    checks = Checks()
    sohs, data, net = build(sha, checks)
    cap = caption(sohs, net)
    check_wording(cap, checks)
    written, determinism, clipping = {}, {}, {}
    if not checks.failed('b'):
        f1 = draw_soh_n5(sohs)
        clip = FSP.clipped_text(f1)
        b1 = _pdf_bytes(f1)
        frac = FSP.INCLUDE_FRAC['soh']
        scale = frac * FSP.TEXTWIDTH_PT / f1.get_figwidth() / 72.0
        pbuf = io.BytesIO()
        f1.savefig(pbuf, format='png', dpi=300 * scale)
        plt.close(f1)
        f2 = draw_soh_n5(sohs)
        b2 = _pdf_bytes(f2)
        plt.close(f2)
        s1, s2 = hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest()
        determinism[STEM] = {'sha256_first': s1, 'sha256_second': s2, 'equal': s1 == s2}
        clipping[STEM] = clip
        checks.add('b', 'N7 deterministic PDF (drawn twice, equal sha256) and no clipped text', s1 == s2 and not clip,
                   {'sha256': [s1, s2], 'clipped': clip})
        if s1 == s2 and not clip:
            _write_x(out, f'{STEM}.pdf', b1, mode='b')
            _write_x(out, f'preview_{STEM}_{frac:.2f}textwidth.png', pbuf.getvalue(), mode='b')
            written[f'{STEM}.pdf'] = s1
            _log(f'wrote {STEM}.pdf {s1[:16]}')
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(['setting', 'arm', 'eval_key16', 'x_year', 'point', 'soh'])
    for arm in ARMS:
        for x, v, p in zip(SOH_X_N5, sohs[arm], ('installation', 'end of 2030-2034', 'end of 2035-2039')):
            w.writerow([LABELS[arm], arm, KEY16[arm], x, p, repr(v)])
    _write_x(out, OUT_CSV, buf.getvalue())
    rec = {'schema': 'p515_s56_ms_figures_v4', 'task': 'P5.15 S56 author item 1c (2026-12-12): selected-unit SoH',
           'started_utc': started, 'finished_utc': _utc(), 'git_head': head, 'interpreter': sys.executable,
           'script_sha256': script_sha,
           'instance': {'plan': 'n5_y2030_p1_e4', 'flex_price_multiplier': 2.0, 'paper_price_level': '1x', 'K': 300,
                        'eval_dirs': DIRS},
           'objective_convention': 'the figure shows SoH (-) only; the caption net savings are EUR of total discounted '
                                   'planning cost at K = 300, 2 %, F = I + gross - TV, net saving = F(0) - F(x)',
           'figure': data, 'caption': cap, 'checks': checks.items, 'n_checks': len(checks.items),
           'n_failed': sum(not c['ok'] for c in checks.items), 'determinism': determinism, 'clipping': clipping,
           'written': written,
           'guards': {'solve_guard_counts': dict(GUARD.counts), 'solve_guard_verify': GUARD.verify(0),
                      'ms1_solve_guard_verify': MS1.GUARD.verify(0), 'pickle_counts': dict(PICKLE_COUNTS),
                      'ms1_pickle_counts': dict(MS1.PICKLE_COUNTS), 'build_counts': dict(BUILD_COUNTS),
                      'ms1_build_counts': dict(MS1.BUILD_COUNTS)},
           'style': {'module': 'manuscript_review/fig_storage_profiles.py', 'mode': '--us (implies --v2)',
                     'soh': 'draw_soh_n5 (p515_s56_ms_figures.draw_soh_t3 with x = 2030, 2035, 2040)'}}
    _write_x(out, OUT_DATA, GRIO.dumps(rec, indent=1, sort_keys=True, default=GRIO.json_default_item) + '\n')
    if written:
        _write_x(out, OUT_CAPTIONS, captions_md(cap, sohs, net, written, script_sha, head))
    outs = sorted(f for f in os.listdir(out) if f != OUT_MAN)
    man = {'created_utc': _utc(), 'files': {f: _sha(os.path.join(out, f)) for f in outs},
           'note': 'outputs; the logs and the script are hashed by --post-run (manifest_post_run_sha256.json)'}
    _write_x(out, OUT_MAN, json.dumps(man, indent=1, sort_keys=True) + '\n')
    gfail = GUARD.verify(0) or MS1.GUARD.verify(0)
    guards_ok = (not gfail and not any(PICKLE_COUNTS.values()) and not any(MS1.PICKLE_COUNTS.values())
                 and BUILD_COUNTS['Model.__init__'] == 0 and MS1.BUILD_COUNTS['Model.__init__'] == 0)
    _log(f'guards: solve {GUARD.counts} verify {GUARD.verify(0)} / v1 {MS1.GUARD.verify(0)}; pickle {PICKLE_COUNTS} '
         f'{MS1.PICKLE_COUNTS}; builds {BUILD_COUNTS} {MS1.BUILD_COUNTS}')
    _log(f'checks: {len(checks.items) - rec["n_failed"]}/{len(checks.items)} ok; written {len(written)}/1 PDF')
    if not guards_ok:
        return 1
    return 0 if rec['n_failed'] == 0 and len(written) == 1 else 3


if __name__ == '__main__':
    sys.exit(main())
