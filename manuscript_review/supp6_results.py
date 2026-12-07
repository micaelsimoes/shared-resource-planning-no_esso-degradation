#!/usr/bin/env python3
"""Supplementary material v6, results part: sections S5-S8 as LaTeX fragments, CSVs, provenance and checks. ZERO SOLVES.

WHAT IT WRITES (into --out, default manuscript_review/supplement_v6_build/parts/results_v2/; the directory must be absent
or hold only this builder's logs directory -- an existing build is never overwritten):
    s5.tex  coordination benchmark: costs per solver start (original-submission formulation, draw 0, data-based prices)
    s6.tex  screening results at 1x and 2x: the marginal-value table at the stopping-rule (exit) depth, with class
    s7.tex  evaluation record: every settled expected-profile evaluation the manuscript tables rest on, and the three
            scenario-set evaluations
    s8.tex  pairwise comparisons: every difference the manuscript (Overleaf HEAD 15a7c1d) reports, with V or its terms
    csv/S5_*.csv ... csv/S8_*.csv, provenance.json (every CSV column and cell -> source path + sha256 + key path, or
    formula + operands), checks.json (every check of this build, the agreement with tables v4 included).
Each fragment starts with \\section{...}; tables carry \\label{tab:supp-...}; numbering is the assembler's.

READS (read-only): manuscript_tables_v4/tables.json; ms_accounting_v1/ms_accounting.json (the evaluation directories);
the evaluation directories themselves (through the search driver's frozen mapping `read_eval_files` / `map_record`,
the same functions that produced every committed settled summary); the 1x / 2x phase results and end-report
evaluations; the scenario-set evaluations (sp_eval.json, sp_compare.json, per_cycle_record.jsonl); the benchmark
records (report_v3.json, w130_benchmark_addendum.json, a89 claims); the confirmation and ladder evaluations; the
pilot result; the centralized checks; the manuscript main.tex and highlights.tex at 15a7c1d via `git show` (the
local clone is never written).

ZERO SOLVES: SolveProfileGuard(permitted=()) is installed before any project import and verified at 0 at the end;
pickle.load / pickle.loads are blocked and counted.

Launch (attached, both streams captured):
  /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/supp6_results.py \\
      > <logs>/supp6_results_stdout.log 2> <logs>/supp6_results_stderr.log
  optional: --out DIR (scratch copy for the determinism check), --compile-test SCRATCH_DIR (tectonic compile of the
  four fragments inside a throwaway wrapper written to SCRATCH_DIR, outside the repository; result in checks.json).
  results_v3 (supplement v7, the author's order of 2026-12-07): --numbered-locations-at 6ecb61b writes
  manuscript_review/supplement_v6_build/parts/results_v3/ -- Table S12's "Where in the paper" column as the paper's
  section and table numbers at 6ecb61b (NUM_*), the locations added at 6ecb61b (NUM_ADDED), the S8 page layout
  (S12_LAYOUT, \\newgeometry) and the measured column widths (S12_COLSPEC); s5-s7 and every CSV are asserted
  byte-identical to results_v2. Without the option the run reproduces results_v2 byte for byte.
Exit: 0 every check holds; 3 a check failed (outputs written); 2 refused (nothing written).
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='supplement v6 results part (never solves)').install()
import pickle  # noqa: E402

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('supp6 results: pickle.load is blocked')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('supp6 results: pickle.loads is blocked')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402

import p515_s56_search_driver as SD  # noqa: E402  (stdlib + gate_result_io + search policy at import)
import p515_s56_search_policy as P  # noqa: E402  (stdlib only)

REPO = CODE_ROOT
os.chdir(REPO)
# results_v2 (Sup-C2): the S7 closing quote fixed at this writer; the first build, parts/results/ (3dd2f21c), is kept
# unchanged and is reproduced by this script at that commit
DEFAULT_OUT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'results_v2')
MS_DIR = os.path.join('manuscript', '6a67305f25e8348fb71380c3')
MS_HEAD = '15a7c1d'
# ---- results_v3 (supplement v7, the author's order of 2026-12-07): the "Where in the paper" column of Table S12 in the
# form of the paper's section and table numbers at a later Overleaf commit (--numbered-locations-at). Off by default:
# the default run reproduces results_v2 byte for byte. With the option, the record of the build is unchanged -- every
# CSV (S8_pairwise_comparisons.csv's where_in_paper and written_in_paper included), the D-numbering and the checks at
# MS_HEAD -- and every S8 location is located AGAIN at NUM_HEAD, its value as written checked again there, and given
# its section number (and table number when inside a table environment); only s8.tex shows that form.
NUM_HEAD = None
V7_OUT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'results_v3')
V7_IDENTICAL = ('s5.tex', 's6.tex', 's7.tex')     # with every CSV: byte-identical to DEFAULT_OUT (results_v2)
# the paper's structure at NUM_HEAD, as the author mapped it (sections: number -> (title, line of the heading);
# tables: number -> (label, section number)); the numbering derived from the source must equal it
NUM_EXPECTED = {'6ecb61b': {
    'sections': {'1': ('Introduction', 357), '3.3': ('Experimental Design and Evaluation', 1326),
                 '4': ('Results', 1359), '4.1': ('Value of Coordination', 1371),
                 '4.2': ('Flexibility Prices and Selected Plan', 1430), '4.3': ('Effect of Battery Degradation', 1526),
                 '4.4': ('Evaluation Under Operational Uncertainty', 1600),
                 '4.5': ('Terminal Value and Discount Rate', 1646), '4.6': ('Scope and Limitations', 1716),
                 '5': ('Conclusions', 1740), 'A.5': ('Numerical Acceptance and Comparison Criteria', 2113),
                 'B.2': ('Numerical Record', 2236)},
    'tables': {1: ('tab:res_capacity_summary', '3.1'), 2: ('tab:investment_cost', '3.2'),
               3: ('tab:ageing_calibrations', '3.2'), 4: ('tab:res_benchmark', '4.1'),
               5: ('tab:res_value_ladder', '4.2'), 6: ('tab:res_selected_plan', '4.2'), 7: ('tab:res_ageing', '4.3'),
               8: ('tab:res_stochastic', '4.4'), 9: ('tab:res_tv_conventions', '4.5'),
               10: ('tab:res_discount_rate', '4.5')}}}
# search keys whose text the paper changed between MS_HEAD and NUM_HEAD (anchors only: the values are unchanged)
NUM_ANCHOR = {'6ecb61b': {
    'Lower TN generation costs account for 77.2': 'Lower TSO costs account for 77.2',
    '0.25~MVA/1~MWh, node~7, 2025$^{\\text{a}}$ &': '0.25/1, node~7, 2025$^{\\text{a}}$ &',
    '0.25~MVA/1~MWh, node~7, 2025$^{\\text{a}}$ & $+78.7$': '0.25/1, node~7, 2025$^{\\text{a}}$ & $+78.7$',
    '1~MVA/4~MWh, node~5, 2030$^{\\text{b}}$ &': '1/4, node~5, 2030$^{\\text{b}}$ &',
    '1.25~MVA/4~MWh, node~5, 2030 & --- &': '1.25/4, node~5, 2030 & --- &',
    '1~MVA/4~MWh, node~9, 2030 & --- &': '1/4, node~9, 2030 & --- &',
    '1~MVA plan $-$ no storage   & $-182.4$': '1~MVA $-$ no storage & $-182.4$',
    '1.25~MVA $-$ 1~MVA plan     & $+2.7$': '1.25~MVA $-$ 1~MVA & $+2.7$',
    'Lowest-cost plan & none & none & node~5, 1~MVA & node~5, 1~MVA':
        'Lowest-cost plan & none & none & 1/4, node~5 & 1/4, node~5'}}
# written forms the paper changed (non-numeric only: each must belong to a location whose comparison is 'none')
NUM_WRITTEN = {'6ecb61b': {('Lowest-cost plan & none & none & node~5, 1~MVA & node~5, 1~MVA', 'node~5, 1~MVA'):
                           '1/4, node~5'}}
# locations that exist at NUM_HEAD only (Planner ruling 3, supplement v7): text that NUM_HEAD added and that restates an
# S8 difference; they join the S12 column only (the CSV keeps MS_HEAD's where_in_paper and written_in_paper). Each is
# located once at NUM_HEAD, shown absent at MS_HEAD, and checked as written: here no value is written (comparison
# 'none'), so the class word written is checked against the class of the comparison instead.
NUM_ADDED = {'6ecb61b': (
    {'id': 'F6.n5_y2030_p1.25_e4', 'no': 'D34', 'file': 'main.tex',
     'anchor': 'indistinguishable from its 1.25~MVA variant', 'written': 'indistinguishable', 'comparison': 'none',
     'class_written': 'indistinguishable',
     'why': 'Section 4.2 text: at three times the prices the selected plan is "indistinguishable from its 1.25~MVA '
            'variant" -- the class of the comparison 1.25 MVA/4 MWh at node 5 in 2030 minus the selected plan at 3x; '
            'no value is written, so the written class is checked instead of a value'},)}
# Table S12 page layout (Planner ruling 1, supplement v7): narrower equal side margins on the S8 pages only, through
# \newgeometry (geometry is already loaded by the supplement's preamble, margin=1in); top and bottom margins unchanged.
# v6 (default): no layout lines. The margin is the largest at which every S12 row measures at most three lines
# (manuscript_review/supp7_measure_s12.py).
S12_LAYOUT = {None: ((), ()),
              '6ecb61b': ((r'\newgeometry{left=1.49cm,right=1.49cm,top=1in,bottom=1in}',), (r'\restoregeometry',))}
# Table S12 column specification: v6 (default) and the widths measured for v7 (every row at most three lines)
S12_COLSPEC = {None: (r'{\scriptsize\setlength{\tabcolsep}{2pt}',
                      r'\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{3.25cm}r>{\raggedright\arraybackslash}'
                      r'p{1.5cm}>{\raggedright\arraybackslash}p{2.1cm}>{\raggedright\arraybackslash}p{1.8cm}@{}}'),
               # v7: the smallest width (0.01 cm steps) at which each column holds every row in at most three lines
               # and no word is wider than the column (\hfuzz=0pt) -- Comparison 7.48, V or terms 1.91, Class 2.07
               # ('indistinguishable', 58.79 pt), Where 3.10 cm -- at the largest side margin (0.01 cm steps) whose
               # text width holds the table: 1.49 cm (512.72 pt >= 512.61 pt; 1.50 cm: 512.15 pt). The spare width,
               # 0.11 pt, is below the 0.01 cm step, so Comparison keeps 7.48 cm
               '6ecb61b': (r'{\scriptsize\setlength{\tabcolsep}{2pt}',
                           r'\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{7.48cm}r>{\raggedright'
                           r'\arraybackslash}p{1.91cm}>{\raggedright\arraybackslash}p{2.07cm}>{\raggedright'
                           r'\arraybackslash}p{3.10cm}@{}}')}
S56 = 'data/SRP1/Results/P515S56'
TABLES_V4 = f'{S56}/manuscript_tables_v4/tables.json'
ACCOUNTING = f'{S56}/ms_accounting_v1/ms_accounting.json'
BENCH = 'data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json'
BENCH_SPLIT = 'data/SRP1/Results/P515S53/w130_benchmark_addendum/w130_benchmark_addendum.json'
BENCH_NRF = 'data/SRP1/Results/P515S55/a89_w184_w185_claims/a89_w184_w185_claims.json'
PH1 = f'{S56}/phase1x_ev_v1/phase_results.json'
PH2_V2 = f'{S56}/phase2x_ev_v2/phase_results.json'
PH2_V3 = f'{S56}/phase2x_ev_v3/phase_results.json'
REP1 = f'{S56}/phase1x_ev_end_report_eval/report_eval.json'
REP2 = f'{S56}/phase2x_ev_end_report_eval/report_eval.json'
CONFIRM = f'{S56}/phase1x_ev_confirm_v1_eval/confirm_eval.json'
DEGR = f'{S56}/degr_ladder_2x_eval_v2/degr_ladder_eval.json'
DEGR_SUPP = f'{S56}/degr_ladder_2x_d1d_supplement_v1/degr_ladder_supplement.json'
PILOT_SPEC = f'{S56}/pilot_ev_v1/pilot_spec_92547279.json'
PILOT_RESULT = f'{S56}/pilot_ev_v1_result_r2/pilot_result.json'
SP_COMPARE = f'{S56}/sp2x_v1/compare_n7_three_run/sp_compare.json'
SP_EVAL = {'x0': f'{S56}/sp2x_v1/eval_x0/sp_eval.json',
           'n5_y2030_p1_e4': f'{S56}/sp2x_v1/eval_n5_y2030_p1_e4/sp_eval.json',
           'n7_y2025_p0.25_e1': f'{S56}/sp2x_v1/eval_n7_y2025_p0.25_e1/sp_eval.json'}
CALIB = f'{S56}/step4_calib_v2/calib_evaluation_20261130T082247.json'
OLD_CHECK = 'data/SRP1/Results/P515S55/central_check/run_v1/central_check_results.json'
TV_REPRICING_V2 = f'{S56}/tv_repricing_v2/tv_repricing_v2.json'

R = 10000.0
BAND = 3000.0
SEL, P125, N9, UNIT, X0 = 'n5_y2030_p1_e4', 'n5_y2030_p1.25_e4', 'n9_y2030_p1_e4', 'n7_y2025_p0.25_e1', 'x0'
PRICE_TXT = {1.0: '1x', 1.5: '1.5x', 2.0: '2x', 3.0: '3x'}
AGING_TXT = {'cc': 'Cycling and calendar aging', 'cyc': 'Cycling aging only', 'none': 'No aging'}
CLASS_TXT = {'resolved': 'resolved', 'improvement': 'improvement', 'worse': 'worse', 'indistinguishable': 'indistinguishable',
             'unresolved': 'unresolved', 'candidate': 'candidate', 'n/a': 'not classified'}
GATE_NAMES = (('interface_p_ceiling_12p5kw', 'gate_interface_mismatch_le_12p5kW'),
              ('esso_slack_gate', 'gate_shared_ess_slack_le_1e-5'),
              ('network_closure_slack_le_tau_cl', 'gate_closure_slack_le_tau_cl'),
              ('status_ok_and_guards_exact', 'gate_local_solves_and_status'),
              ('d1_efficiency_equality', 'gate_cohort_efficiency_consistency'))

# ======================================================================================================================
#  inputs: every file read is hashed once
# ======================================================================================================================
SHA = {}
_JSON = {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha(path):
    if path not in SHA:
        SHA[path] = sha256_file(path)
    return SHA[path]


def J(path):
    if path not in _JSON:
        with open(path, encoding='utf-8') as fh:
            _JSON[path] = json.load(fh)
        sha(path)
    return _JSON[path]


def ptr(doc, key):
    cur = doc
    for part in key.lstrip('/').split('/'):
        if part == '':
            continue
        part = part.replace('~1', '/').replace('~0', '~')
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def src(path, key):
    """Value at `key` of json `path`, with its provenance."""
    return ptr(J(path), key), {'path': path, 'sha256': sha(path), 'key_path': key}


def jsonl_row(path, cycle):
    sha(path)
    row = None
    with open(path, encoding='utf-8') as fh:
        for ln in fh:
            if ln.strip():
                d = json.loads(ln)
                if d.get('cycle') == cycle:
                    row = d
    if row is None:
        raise KeyError(f'{path}: no row for cycle {cycle}')
    return row


def git_show(rev_path):
    return subprocess.run(['git', '-C', MS_DIR, 'show', rev_path], check=True, capture_output=True).stdout


CHECKS = []


def check(cid, text, ok, detail=None):
    CHECKS.append({'id': cid, 'check': text, 'ok': bool(ok), 'detail': detail})
    if not ok:
        print(f'CHECK FAILED {cid}: {text} :: {json.dumps(detail, default=str)[:600]}', flush=True)
    return ok


QP_TOKEN = re.compile(r"\\.|``|''|[()]")
QP_PLANTS = ("None = No aging; ``no credit = re-optimized (then $F$).", 'a (b', 'a) b', "``a (b'' c)", "x'' y")


def quote_paren_faults(tex):
    """Unbalanced LaTeX quotes (``...'') and parentheses, line by line, in nesting order: a closer must match the last
    opener of its line and every opener must be closed on its line. Escaped characters (\\(, \\), \\%, ...) are
    skipped. Returns [(line, fault, context)]; empty when every line balances."""
    out = []
    for i, ln in enumerate(tex.split('\n'), 1):
        stack = []
        for m in QP_TOKEN.finditer(ln):
            t = m.group(0)
            if t.startswith('\\'):
                continue
            if t in ('``', '('):
                stack.append((t, m.start()))
            elif stack and stack[-1][0] == {"''": '``', ')': '('}[t]:
                stack.pop()
            else:
                out.append((i, f'unmatched {t}', ln[max(0, m.start() - 50):m.start() + 30]))
        out += [(i, f'unclosed {t}', ln[max(0, p - 30):p + 60]) for t, p in stack]
    return out


def feq(a, b, tol=1e-6):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


# ======================================================================================================================
#  plan labels -> manuscript terminology
# ======================================================================================================================
COHORT_RE = re.compile(r'n(\d+)_y(\d{4})_p([0-9.]+)_e([0-9.]+)')


def cohorts_of(label):
    if label in ('x0', '', None):
        return []
    out = []
    for part in label.split('__'):
        m = COHORT_RE.fullmatch(part)
        if not m:
            raise ValueError(f'cannot parse plan label part {part!r}')
        out.append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))))
    return out


def num(x):
    return f'{x:g}'


def plan_text(label, latex=False):
    cs = cohorts_of(label)
    if not cs:
        return 'no storage (x = 0)' if not latex else r'no storage ($\boldsymbol{x}=\boldsymbol{0}$)'
    dash = '--' if latex else '-'
    parts = [f'{n}{dash}{y}{dash}{num(p)}/{num(e)}' for n, y, p, e in cs]
    txt = ' + '.join(parts)
    if label == SEL:
        txt += ' (selected plan)'
    elif label == UNIT:
        txt += ' (reference investment)'
    return txt


def plan_words(label):
    cs = cohorts_of(label)
    if not cs:
        return 'no storage'
    return ' + '.join(f'{num(p)} MVA/{num(e)} MWh at node {n} in {y}' for n, y, p, e in cs)


# ======================================================================================================================
#  LaTeX helpers
# ======================================================================================================================
def esc(s):
    s = str(s)
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('_', r'\_')):
        s = s.replace(a, b)
    return s


def group3(intpart):
    s = str(intpart)
    out = ''
    while len(s) > 3:
        out = r'\,' + s[-3:] + out
        s = s[:-3]
    return s + out


def fmt(v, d=1, sign=False, scale=1.0, dash='---'):
    """LaTeX number: thousands '\\,', minus '$-$', optional '$+$'."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return dash
    x = float(v) / scale
    s = f'{abs(x):.{d}f}'
    if s.strip('0.') == '':
        neg = False
    else:
        neg = x < 0
    ip, _, fp = s.partition('.')
    body = group3(ip) + ('.' + fp if fp else '')
    if neg:
        return '$-$' + body
    return ('$+$' + body) if sign else body


def fmt_sci(v, d=1):
    if v is None:
        return '---'
    if v == 0:
        return '0'
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    ms = f'{m:.{d}f}'
    if ms.startswith('10'):
        e += 1
        ms = f'{m / 10:.{d}f}'
    return f'${ms}\\times10^{{{e}}}$'


def latex_plain(s):
    """Plain comparison text -> LaTeX (times sign, minus, escapes)."""
    t = esc(s)
    t = re.sub(r'(\d(?:\.\d+)?)x\b', r'\1$\\times$', t)
    t = t.replace(' - ', ' $-$ ').replace('EUR', r'\euro{}')
    t = t.replace('nu(', r'$\nu$(').replace('Pi(', r'$\Pi$(')
    return t


# ======================================================================================================================
#  CSV + provenance writer
# ======================================================================================================================
PROV = {'schema': 'supplement_v6_results_provenance_v1', 'manuscript_head': MS_HEAD, 'csv': {}, 'tables': {},
        'formulas': {}, 'inputs': {}}


def write_csv(out, name, columns, rows, row_prov, col_desc):
    """columns: list of names; rows: list of dicts; row_prov: list of {col: provenance}; col_desc: {col: text}."""
    path = os.path.join(out, 'csv', name)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(columns)
    for r in rows:
        w.writerow(['' if r.get(c) is None else (repr(float(r[c])) if isinstance(r.get(c), float) else r[c])
                    for c in columns])
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        fh.write(buf.getvalue())
    missing = [c for c in columns if c not in col_desc]
    check(f'csv_cols_described::{name}', f'every column of {name} is described', not missing, missing)
    PROV['csv'][name] = {'columns': {c: col_desc[c] for c in columns},
                         'rows': [{c: p.get(c) for c in columns if p.get(c) is not None} for p in row_prov]}
    unprov = [(i, c) for i, (r, p) in enumerate(zip(rows, row_prov)) for c in columns
              if r.get(c) not in (None, '') and p.get(c) is None]
    check(f'csv_cells_provenanced::{name}', f'every non-empty cell of {name} has a provenance entry', not unprov,
          unprov[:20])
    return path


# ======================================================================================================================
#  evaluation summaries through the frozen mapping
# ======================================================================================================================
EVAL_FILES = ('evaluation_record.json', 'per_cycle_record.jsonl', 'convergence_depth_tail_state.json',
              's56_cost_breakdown.json', 's56_pricing_terminal.json', 'exit_code.txt')
_SUMMARY = {}


def eval_summary(eval_dir):
    """settled + exit view of one EV eval dir, via the search driver's mapping (read_eval_files / map_record)."""
    if eval_dir in _SUMMARY and 'settled' in _SUMMARY[eval_dir]:
        return _SUMMARY[eval_dir]
    files = SD.read_eval_files(eval_dir)
    st = SD.map_record(files, P.DEPTH_SETTLED)
    ex = SD.map_record(files, P.DEPTH_EXIT)
    hashes = {f: sha(os.path.join(eval_dir, f)) for f in EVAL_FILES if os.path.isfile(os.path.join(eval_dir, f))}
    rec, bk = files['record'], files['breakdown']
    # nu over I + gross (no credit) for the runs with the credit out of the objective
    nu_no_credit = None
    if rec.get('s56_terminal_value_in_objective') is False:
        inv = rec['s56_investment']['investment_cost_eur']
        K = rec['cap']
        rows = {r['cycle']: r for r in files['rows']}
        win = [inv + rows[k]['gross_operational_cost'] for k in range(K - 9, K + 1)]
        nu_no_credit = max(win) - min(win)
    out = {'files': hashes, 'settled': st, 'exit': ex, 'record': rec, 'breakdown': bk, 'nu_no_credit': nu_no_credit}
    _SUMMARY[eval_dir] = out
    return out


def eval_exit_only(eval_dir):
    """exit view of an exit-depth eval dir (no pricing capture)."""
    if eval_dir in _SUMMARY:
        return _SUMMARY[eval_dir]
    files = SD.read_eval_files(eval_dir)
    ex = SD.map_record(files, P.DEPTH_EXIT)
    hashes = {f: sha(os.path.join(eval_dir, f)) for f in EVAL_FILES if os.path.isfile(os.path.join(eval_dir, f))}
    out = {'files': hashes, 'exit': ex, 'record': files['record']}
    _SUMMARY[eval_dir] = out
    return out


def mapping_prov(eval_dir, field):
    s = _SUMMARY[eval_dir]
    return {'formula': f'frozen settled/exit mapping of the evaluation directory (search driver read_eval_files + '
                       f'map_record); field {field}', 'eval_dir': eval_dir, 'files_sha256': s['files']}


# ======================================================================================================================
#  class rules
# ======================================================================================================================
def band_class(dF):
    """reporting class (tables v4 formula), in manuscript terms."""
    if abs(abs(dF) - R) <= BAND:
        return 'unresolved'
    if dF <= -R:
        return 'improvement'
    if dF >= R:
        return 'worse'
    return 'indistinguishable'


V4_CLASS = {'improver': 'improvement', 'worse': 'worse'}


def v4_class_to_ms(cell):
    v = cell['value']
    if v in V4_CLASS:
        return V4_CLASS[v]
    if v == 'unresolved':
        return 'indistinguishable' if (cell.get('reason') or '').startswith('|') else 'unresolved'
    raise ValueError(f'unknown v4 class {v!r}')


def classify_ev_pair(x_dir, y_dir, dF):
    """frozen settled classifier (search policy) on the two summaries + the 3 kEUR reporting band."""
    sx, sy = _SUMMARY[x_dir]['settled'], _SUMMARY[y_dir]['settled']
    fz = P.classify_settled(sx, sy)
    vp = P.v_pair(sx['V'], sy['V'])
    rep = band_class(dF)
    if rep in ('improvement', 'worse') and fz['class'] == 'unresolved':
        rep = 'unresolved'
    return {'V_pair': vp, 'A_sum': sx['V']['A'] + sy['V']['A'], 'nu_sum': sx['V']['S'] + sy['V']['S'],
            'dPi_abs': abs(sx['V']['PR'] - sy['V']['PR']), 'G_sum': sx['V']['G'] + sy['V']['G'],
            'frozen_class': fz['class'], 'frozen_failed': fz['failed'], 'class': rep}


# ======================================================================================================================
#  S5 coordination benchmark
# ======================================================================================================================
START_TXT = {'cold': 'cold start (initial point of the model)',
             'warm_from_certified': 'warm start (coordinated solution)',
             'perturbed': 'perturbed warm start (5 %, fixed seed)'}
START_ORDER = ('cold', 'warm_from_certified', 'perturbed')


def build_s5(out):
    rep = J(BENCH)
    q_coord, p_qc = src(BENCH, '/coordinated/q')
    k_coord, p_kc = src(BENCH, '/coordinated_cell/certification_cycle')
    curt_c, p_cc = src(BENCH, '/curtailment_table/coordinated/settled_cycle_181_signed_parts_from_models/'
                              'positive_part/mwh_day_weighted')
    q_nrf, p_qn = src(BENCH_NRF, '/part1_w184_section_4_4/instances/C_NRF/Q')
    k_nrf, p_kn = src(BENCH_NRF, '/part1_w184_section_4_4/instances/C_NRF/k_star')
    d_nrf, p_dn = src(BENCH_NRF, '/part1_w184_section_4_4/differences_eur/Q_C_NRF_minus_Q_C_OPEN')
    check('s5_nrf_difference', 'coordinated NRF minus coordinated = Q(C_NRF) - Q(coordinated)',
          feq(d_nrf, q_nrf - q_coord, 1e-6), [d_nrf, q_nrf - q_coord])
    check('s5_coordinated_same_record', 'the NRF claim record uses the same coordinated Q as the benchmark',
          feq(src(BENCH_NRF, '/part1_w184_section_4_4/instances/C_OPEN/Q')[0], q_coord, 0.0))
    rows, prov = [], []
    rows.append({'arrangement': 'Coordinated', 'solver_start': 'settled coordinated evaluation',
                 'coordination_cycles': k_coord, 'Q_eur': q_coord, 'Q_minus_best_start_eur': None,
                 'increase_over_coordinated_eur': None, 'increase_over_coordinated_pct': None,
                 'curtailed_res_GWh': curt_c / 1e3, 'lowest_of_starts': None})
    prov.append({'arrangement': p_qc, 'solver_start': p_kc, 'coordination_cycles': p_kc, 'Q_eur': p_qc,
                 'curtailed_res_GWh': dict(p_cc, formula='MWh / 1000; non-negative part of (available - dispatched)'
                                                         ' renewable power, weighted by days and years, undiscounted')})
    rows.append({'arrangement': 'Coordinated, no DN-to-TN active power flow', 'solver_start':
                 'settled coordinated evaluation', 'coordination_cycles': k_nrf, 'Q_eur': q_nrf,
                 'Q_minus_best_start_eur': None, 'increase_over_coordinated_eur': d_nrf,
                 'increase_over_coordinated_pct': 100 * d_nrf / q_coord, 'curtailed_res_GWh': None,
                 'lowest_of_starts': None})
    prov.append({'arrangement': p_qn, 'solver_start': p_kn, 'coordination_cycles': p_kn, 'Q_eur': p_qn,
                 'increase_over_coordinated_eur': p_dn,
                 'increase_over_coordinated_pct': {'formula': '100 * increase / Q(coordinated)',
                                                   'operands': {'increase': p_dn, 'Q(coordinated)': p_qc}}})
    for arm, name in (('price_taker', 'Price-taker NRF'), ('passive', 'Passive NRF')):
        best, p_best = src(BENCH, f'/per_arm_nrf/{arm}/q_best')
        best_start, _ = src(BENCH, f'/per_arm_nrf/{arm}/best_start')
        band, p_band = src(BENCH, f'/per_arm_nrf/{arm}/multimodality_band_eur')
        qs = []
        for st in START_ORDER:
            q, pq = src(BENCH, f'/per_arm_nrf/{arm}/q_by_start/{st}')
            q2, _ = src(BENCH_SPLIT, f'/task1/arm_Q_per_start/{arm}/{st}')
            check(f's5_q_two_records::{arm}:{st}', 'Q per start equal in the benchmark report and its addendum',
                  q == q2, [q, q2])
            run = f'nrf_arm_{arm}_{st}_r2'
            cu, pcu = src(BENCH, f'/curtailment_table/arms_and_variants_phase_A/{run}/signed_parts/positive_part/'
                                 'mwh_day_weighted')
            qs.append(q)
            rows.append({'arrangement': name, 'solver_start': START_TXT[st], 'coordination_cycles': None,
                         'Q_eur': q, 'Q_minus_best_start_eur': q - best,
                         'increase_over_coordinated_eur': q - q_coord,
                         'increase_over_coordinated_pct': 100 * (q - q_coord) / q_coord,
                         'curtailed_res_GWh': cu / 1e3, 'lowest_of_starts': 'yes' if st == best_start else 'no'})
            prov.append({'arrangement': pq, 'solver_start': pq, 'Q_eur': pq,
                         'Q_minus_best_start_eur': {'formula': 'Q(start) - min over the three starts',
                                                    'operands': {'Q(start)': pq, 'min': p_best}},
                         'increase_over_coordinated_eur': {'formula': 'Q(start) - Q(coordinated)',
                                                           'operands': {'Q(start)': pq, 'Q(coordinated)': p_qc}},
                         'increase_over_coordinated_pct': {'formula': '100 * (Q(start) - Q(coordinated)) / '
                                                                      'Q(coordinated)',
                                                           'operands': {'Q(start)': pq, 'Q(coordinated)': p_qc}},
                         'curtailed_res_GWh': dict(pcu, formula='MWh / 1000; non-negative part, day- and '
                                                                'year-weighted, undiscounted'),
                         'lowest_of_starts': src(BENCH, f'/per_arm_nrf/{arm}/best_start')[1]})
        check(f's5_best::{arm}', 'the reported Q is the minimum over the three starts', min(qs) == best, qs)
        check(f's5_band::{arm}', 'the range across starts = max - min', feq(max(qs) - min(qs), band, 1e-6),
              [max(qs) - min(qs), band])
    cols = ['arrangement', 'solver_start', 'coordination_cycles', 'Q_eur', 'Q_minus_best_start_eur',
            'increase_over_coordinated_eur', 'increase_over_coordinated_pct', 'curtailed_res_GWh', 'lowest_of_starts']
    desc = {'arrangement': 'operating arrangement without shared storage (NRF: no DN-to-TN active power flow)',
            'solver_start': 'solver start of the static arrangement, or the settled coordinated evaluation',
            'coordination_cycles': 'coordination cycle at which the coordinated evaluation was accepted',
            'Q_eur': 'discounted operating cost over the 15-year horizon at 2 %, interface settlement excluded '
                     '(EUR); no investment, no terminal credit',
            'Q_minus_best_start_eur': 'Q of this start less the lowest Q over the three starts (EUR)',
            'increase_over_coordinated_eur': 'Q less the coordinated Q (EUR)',
            'increase_over_coordinated_pct': 'increase over the coordinated Q (% of the coordinated Q)',
            'curtailed_res_GWh': 'curtailed renewable energy over the horizon (GWh): non-negative difference of '
                                 'available and dispatched renewable power, weighted by days and years, undiscounted',
            'lowest_of_starts': 'yes: the start whose Q is reported for the arrangement'}
    write_csv(out, 'S5_coordination_benchmark_starts.csv', cols, rows, prov, desc)
    # by network (best start)
    split_rows, split_prov = [], []
    for key, name in (('coordinated', 'Coordinated'), ('price_taker_best', 'Price-taker NRF'),
                      ('passive_best', 'Passive NRF')):
        tot = J(BENCH_SPLIT)['task1']['totals'][key]
        tn, ptn = src(BENCH_SPLIT, f'/task1/totals/{key}/TSO')
        dn = sum(tot[f'DSO_{n}'] for n in (5, 7, 9))
        total, ptot = src(BENCH_SPLIT, f'/task1/totals/{key}/total')
        check(f's5_split_sum::{key}', 'TN + DN = total', feq(tn + dn, total, 1e-4), [tn + dn, total])
        r = {'arrangement': name, 'TN_operating_cost_eur': tn, 'DN_operating_cost_eur': dn, 'Q_eur': total}
        p = {'arrangement': ptot, 'TN_operating_cost_eur': ptn,
             'DN_operating_cost_eur': {'formula': 'sum over the DNs at nodes 5, 7, 9',
                                       'operands': {f'DN {n}': src(BENCH_SPLIT, f'/task1/totals/{key}/DSO_{n}')[1]
                                                    for n in (5, 7, 9)}},
             'Q_eur': ptot}
        if key != 'coordinated':
            bkey = 'benefit_price_taker' if key == 'price_taker_best' else 'benefit_passive'
            btn, pbtn = src(BENCH_SPLIT, f'/task1/totals/{bkey}/TSO')
            bdn, pbdn = src(BENCH_SPLIT, f'/task1/totals/{bkey}/DSO')
            bt, pbt = src(BENCH_SPLIT, f'/task1/totals/{bkey}/total')
            r.update({'TN_increase_over_coordinated_eur': btn, 'DN_increase_over_coordinated_eur': bdn,
                      'TN_share_of_increase_pct': 100 * btn / bt, 'DN_share_of_increase_pct': 100 * bdn / bt})
            p.update({'TN_increase_over_coordinated_eur': pbtn, 'DN_increase_over_coordinated_eur': pbdn,
                      'TN_share_of_increase_pct': {'formula': '100 * TN increase / total increase',
                                                   'operands': {'TN': pbtn, 'total': pbt}},
                      'DN_share_of_increase_pct': {'formula': '100 * DN increase / total increase',
                                                   'operands': {'DN': pbdn, 'total': pbt}}})
        split_rows.append(r)
        split_prov.append(p)
    cols2 = ['arrangement', 'TN_operating_cost_eur', 'DN_operating_cost_eur', 'Q_eur', 'TN_increase_over_coordinated_eur',
             'DN_increase_over_coordinated_eur', 'TN_share_of_increase_pct', 'DN_share_of_increase_pct']
    desc2 = {'arrangement': 'operating arrangement (static arrangements at their lowest-cost start)',
             'TN_operating_cost_eur': 'operating cost of the TN model (TSO), discounted, EUR',
             'DN_operating_cost_eur': 'operating cost of the three DN models (DSOs), discounted, EUR',
             'Q_eur': 'total discounted operating cost, EUR',
             'TN_increase_over_coordinated_eur': 'TN cost less the coordinated TN cost, EUR',
             'DN_increase_over_coordinated_eur': 'DN cost less the coordinated DN cost, EUR',
             'TN_share_of_increase_pct': 'TN part of the cost increase, % of the total increase',
             'DN_share_of_increase_pct': 'DN part of the cost increase, % of the total increase'}
    write_csv(out, 'S5_coordination_benchmark_networks.csv', cols2, split_rows, split_prov, desc2)
    BENCH_VALUES.update({'q_coord': (q_coord, p_qc), 'rows': rows, 'split': split_rows, 'q_nrf': (q_nrf, p_qn),
                         'd_nrf': (d_nrf, p_dn), 'curt_c': curt_c})
    # LaTeX
    L = [r'\section{Coordination benchmark}', r'\label{sec:supp-benchmark}', '',
         'This section gives the costs behind the comparison of coordinated operation with the two static '
         'arrangements in the results (Value of Coordination). The benchmark was evaluated with the formulation of '
         'the original submission, for a single realization of the market and operation scenarios (draw 0) at the '
         'data-based prices, without shared storage. Each static arrangement prohibits DN-to-TN active power flow '
         '(NRF) and was solved from three solver starts; the lowest cost is the one reported in the paper. '
         'The coordinated cost is a single settled coordinated evaluation. The coordinated arrangement with the '
         'same NRF prohibition is shown for the statement on its cost.', '',
         r'\begin{table}[htbp]', r'\centering',
         r'\caption{Coordination benchmark: operating cost per solver start. Original-submission formulation, '
         r'single realization (draw 0), data-based prices, no shared storage. $Q$: discounted operating cost over '
         r'the 15-year horizon at 2\,\%, interface settlement excluded; no investment and no terminal credit. '
         r'Curtailment: non-negative difference of available and dispatched renewable power, weighted by days and '
         r'years, undiscounted. NRF: no DN-to-TN active power flow. $^{\ast}$Lowest of the three starts (reported in '
         r'the paper).}',
         r'\label{tab:supp-benchmark-starts}', r'\scriptsize', r'\setlength{\tabcolsep}{2.5pt}',
         r'\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{1.95cm}rrrrr@{}}',
         r'\toprule',
         r'Arrangement & Start & $Q$ (k\euro{}) & \shortstack{$Q$ less lowest\\start (k\euro{})} & '
         r'\shortstack{Increase over\\coordinated (k\euro{})} & (\%) & \shortstack{Curtailment\\(GWh)} \\',
         r'\midrule']
    for r in rows:
        start = {'settled coordinated evaluation': f"settled, cycle {r['coordination_cycles']}",
                 'cold start (initial point of the model)': 'cold',
                 'warm start (coordinated solution)': 'warm (coordinated)',
                 'perturbed warm start (5 %, fixed seed)': 'perturbed warm'}[r['solver_start']]
        mark = r'$^{\ast}$' if r['lowest_of_starts'] == 'yes' else ''
        arr = {'Coordinated, no DN-to-TN active power flow': 'Coordinated NRF'}.get(r['arrangement'],
                                                                                    r['arrangement'])
        L.append(' & '.join([esc(arr), esc(start) + mark, fmt(r['Q_eur'], 1, scale=1e3),
                             fmt(r['Q_minus_best_start_eur'], 3, scale=1e3),
                             fmt(r['increase_over_coordinated_eur'], 1, scale=1e3),
                             fmt(r['increase_over_coordinated_pct'], 3),
                             fmt(r['curtailed_res_GWh'], 1)]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
          r'\begin{table}[htbp]', r'\centering',
          r'\caption{Coordination benchmark by network: operating cost of the TN model (TSO) and of the three DN '
          r'models (DSOs), coordinated and static arrangements at their lowest-cost start, and the part of each cost '
          r'increase over coordinated operation that arises in the TN and in the DNs. Same instance and objective '
          r'convention as Table~\ref{tab:supp-benchmark-starts}.}',
          r'\label{tab:supp-benchmark-networks}', r'\scriptsize', r'\setlength{\tabcolsep}{2.5pt}',
          r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
          r'Arrangement & TN (k\euro{}) & DNs (k\euro{}) & $Q$ (k\euro{}) & '
          r'\shortstack{TN part of\\increase (\%)} & \shortstack{DN part of\\increase (\%)} \\', r'\midrule']
    for r in split_rows:
        L.append(' & '.join([esc(r['arrangement']), fmt(r['TN_operating_cost_eur'], 1, scale=1e3),
                             fmt(r['DN_operating_cost_eur'], 1, scale=1e3), fmt(r['Q_eur'], 1, scale=1e3),
                             fmt(r.get('TN_share_of_increase_pct'), 1), fmt(r.get('DN_share_of_increase_pct'), 1)])
                 + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(L) + '\n'


BENCH_VALUES = {}
EURO_PROVIDE = r'\providecommand{\euro}{\texteuro}% euro sign; a definition in the preamble takes precedence'


# ======================================================================================================================
#  S6 screening
# ======================================================================================================================
def exit_dir_index(rep_path):
    idx = {}
    for e in J(rep_path)['results']['evaluations']:
        if e['depth'] == 'exit':
            idx[e['label']] = e
    return idx


def build_s6(out):
    e_eps, p_eps = src(PILOT_RESULT, '/e_EV')
    tables = {}
    rows_all = {}
    sources = {1.0: (PH1, REP1), 2.0: (PH2_V3, REP2)}
    pilot_dirs = pilot_dir_index()
    for lvl, (ph, rep) in sources.items():
        mv = J(ph)['report']['marginal_value_table']
        check(f's6_rule::{lvl}', 'marginal-value table: R and e_EV as recorded', mv['R'] == R and
              feq(mv['e_ev'], e_eps, 0.0), [mv['R'], mv['e_ev'], e_eps])
        idx = exit_dir_index(rep)
        rows, prov = [], []
        # x0 reference row
        x0r = mv['x0']
        if lvl == 1.0:
            x0dir = idx['x0']['eval_dir']
        else:
            x0dir = pilot_dirs['x0_i1']
        ex0 = eval_exit_only(x0dir)['exit']
        check(f's6_x0_exit::{lvl}', 'reference exit value = exit view of its evaluation', feq(ex0['F'], x0r['F_exit'],
              0.0) and feq(ex0['bar'], x0r['bar'], 0.0), [ex0['F'], x0r['F_exit'], ex0['bar'], x0r['bar']])
        base = f'/report/marginal_value_table'
        rows.append({'price_multiplier': lvl, 'stage': 'reference', 'plan': plan_words('x0'), 'node': None,
                     'installation_year': None, 'power_MVA': None, 'energy_MWh': None, 'duration_h': None,
                     'I_eur': 0.0, 'F_exit_eur': x0r['F_exit'], 'dF_exit_eur': None, 'nu_exit_eur': x0r['bar'],
                     'error_allowance_eur': None, 'class': 'reference', 'class_with_epsF_only': None,
                     'exit_cycle': ex0['read_cycle'],
                     'evaluated_at': 'stopping-rule depth' if lvl == 1.0 else
                     'stopping-rule view of the settled pilot evaluation'})
        prov.append({'price_multiplier': src(ph, '/report/marginal_value_table/x0')[1],
                     'stage': src(ph, f'{base}/x0')[1], 'plan': src(ph, f'{base}/x0')[1],
                     'I_eur': {'formula': 'no storage: I = 0'},
                     'F_exit_eur': src(ph, f'{base}/x0/F_exit')[1], 'nu_exit_eur': src(ph, f'{base}/x0/bar')[1],
                     'class': src(ph, f'{base}/x0')[1], 'exit_cycle': mapping_prov(x0dir, 'exit view read_cycle'),
                     'evaluated_at': src(ph, f'{base}/x0/served_as')[1]})
        n_screen = n_ladder = 0
        for i, r in enumerate(mv['rows']):
            lab = r['label']
            if r['source'] == 'screen':
                n_screen += 1
            elif r['source'] == 'ladder':
                n_ladder += 1
            served = r.get('served_as')
            if lab in idx:
                edir = idx[lab]['eval_dir']
                where = 'stopping-rule depth'
            elif lvl == 2.0 and lab == UNIT:
                edir = pilot_dirs['unit_i1']
                where = 'stopping-rule view of the settled pilot evaluation'
            else:
                raise RuntimeError(f'no exit evaluation for {lab} at {lvl}')
            ex = eval_exit_only(edir)['exit']
            rec = _SUMMARY[edir]['record']
            check(f's6_exit_view::{lvl}:{lab}', 'table F_exit and range = exit view of the evaluation directory',
                  feq(ex['F'], r['F_exit'], 0.0) and feq(ex['bar'], r['bar'], 0.0) and ex['status'] == r['status'],
                  [ex['F'], r['F_exit'], ex['bar'], r['bar'], ex['status'], r['status']])
            if lab in idx:
                check(f's6_exit_cycle::{lvl}:{lab}', 'exit cycle = end-report read cycle',
                      ex['read_cycle'] == idx[lab]['read_cycle'], [ex['read_cycle'], idx[lab]['read_cycle']])
            (n, y, pw, en), = cohorts_of(lab)
            inv = rec['s56_investment']['investment_cost_eur']
            dF = r['dF_exit']
            check(f's6_dF::{lvl}:{lab}', 'dF_exit = F_exit(x) - F_exit(no storage)',
                  feq(dF, r['F_exit'] - x0r['F_exit'], 1e-6))
            cls = {'worse': 'worse', 'confirm_candidate': 'candidate', 'unresolved': 'unresolved'}[r['class']]
            cls_eps = 'worse' if dF >= R + e_eps else ('candidate' if dF <= -R + e_eps else 'unresolved')
            rows.append({'price_multiplier': lvl, 'stage': r['source'], 'plan': plan_words(lab), 'node': n,
                         'installation_year': y, 'power_MVA': pw, 'energy_MWh': en,
                         'duration_h': en / pw, 'I_eur': inv, 'F_exit_eur': r['F_exit'], 'dF_exit_eur': dF,
                         'nu_exit_eur': r['bar'], 'error_allowance_eur': r['e'], 'class': cls,
                         'class_with_epsF_only': cls_eps, 'exit_cycle': ex['read_cycle'], 'evaluated_at': where})
            rp = f'{base}/rows/{i}'
            prov.append({'price_multiplier': src(ph, rp)[1], 'stage': src(ph, f'{rp}/source')[1],
                         'plan': src(ph, f'{rp}/label')[1], 'node': src(ph, f'{rp}/node')[1],
                         'installation_year': src(ph, f'{rp}/year')[1],
                         'power_MVA': src(ph, f'{rp}/label')[1], 'energy_MWh': src(ph, f'{rp}/label')[1],
                         'duration_h': {'formula': 'energy / power', 'operands': {'label': src(ph, f'{rp}/label')[1]}},
                         'I_eur': {'path': os.path.join(edir, 'evaluation_record.json'),
                                   'sha256': sha(os.path.join(edir, 'evaluation_record.json')),
                                   'key_path': '/s56_investment/investment_cost_eur'},
                         'F_exit_eur': src(ph, f'{rp}/F_exit')[1], 'dF_exit_eur': src(ph, f'{rp}/dF_exit')[1],
                         'nu_exit_eur': src(ph, f'{rp}/bar')[1], 'error_allowance_eur': src(ph, f'{rp}/e')[1],
                         'class': src(ph, f'{rp}/class')[1],
                         'class_with_epsF_only': {'formula': 'worse if dF >= R + eps_F; candidate if dF <= -R + eps_F;'
                                                             ' else unresolved (eps_F alone, without the range sum)',
                                                  'operands': {'dF': src(ph, f'{rp}/dF_exit')[1], 'eps_F': p_eps}},
                         'exit_cycle': mapping_prov(edir, 'exit view read_cycle'),
                         'evaluated_at': src(ph, f'{rp}/served_as')[1]})
        check(f's6_counts::{lvl}', '18 screen + 4 ladder rows', (n_screen, n_ladder) == (18, 4), [n_screen, n_ladder])
        lad = sorted((r['node'], r['installation_year'], r['power_MVA'], r['energy_MWh']) for r in rows
                     if r['stage'] == 'ladder')
        ratio = 4.0 if lvl == 2.0 else 2.0
        want = sorted((n, 2030, pw, pw * ratio) for n in (5, 9) for pw in (0.5, 1.0))
        check(f's6_ladder_as_described::{lvl}', 'ladder = 0.5 and 1 MVA at nodes 5 and 9 in 2030, energy as stated in '
              'the text (2 and 4 MWh at 2x; 1 and 2 MWh at 1x)', lad == want, lad)
        scr = sorted((r['node'], r['installation_year'], r['power_MVA'], r['energy_MWh']) for r in rows
                     if r['stage'] == 'screen')
        check(f's6_screen_as_described::{lvl}', 'screen = 0.25 MVA with 0.5 and 1 MWh at every node and year',
              scr == sorted((n, y, 0.25, e_) for n in (5, 7, 9) for y in (2025, 2030, 2035) for e_ in (0.5, 1.0)), scr)
        rows_all[lvl] = rows
        name = 'S6_screening_data_based_prices.csv' if lvl == 1.0 else 'S6_screening_twice_data_based_prices.csv'
        cols = ['price_multiplier', 'stage', 'plan', 'node', 'installation_year', 'power_MVA', 'energy_MWh',
                'duration_h', 'I_eur', 'F_exit_eur', 'dF_exit_eur', 'nu_exit_eur', 'error_allowance_eur', 'class',
                'class_with_epsF_only', 'exit_cycle', 'evaluated_at']
        desc = {'price_multiplier': 'flexibility price as a multiple of the data-based prices',
                'stage': 'screen (smallest units, minimum and maximum energy-to-converter ratio) or ladder (larger '
                         'units at the two lowest-cost node-year combinations); reference = plan without storage',
                'plan': 'converter rating, energy capacity, node and installation year',
                'node': 'interface node', 'installation_year': 'installation year',
                'power_MVA': 'converter rating (MVA)', 'energy_MWh': 'energy capacity (MWh)',
                'duration_h': 'energy-to-converter ratio (h)', 'I_eur': 'expected discounted investment cost (EUR)',
                'F_exit_eur': 'evaluated total cost F = I + Q - C_Salvage at the stopping-rule (exit) depth (EUR)',
                'dF_exit_eur': 'F_exit(x) - F_exit(no storage) at the same price level (EUR)',
                'nu_exit_eur': 'range of F over the last ten cycles before the stopping-rule cycle (EUR)',
                'error_allowance_eur': 'error allowance used: the larger of eps_F = 17,494.05 EUR and the sum of the '
                                       'two ranges (plan and plan without storage), EUR',
                'class': 'class at the stopping-rule depth against the plan without storage: worse if dF >= R + e, '
                         'candidate if dF <= -R + e, unresolved otherwise (R = 10,000 EUR, e = error allowance)',
                'class_with_epsF_only': 'the same rule with e = eps_F alone (for comparison with the wording of the '
                                        'paper)',
                'exit_cycle': 'coordination cycle at which the residual-based stopping rule was met',
                'evaluated_at': 'how the stopping-rule value was obtained'}
        write_csv(out, name, cols, rows, prov, desc)
        tables[lvl] = rows
    # v2 and v3 2x tables agree
    v2 = J(PH2_V2)['report']['marginal_value_table']['rows']
    v3 = J(PH2_V3)['report']['marginal_value_table']['rows']
    diff = [(a['label'], a['class'], b['class']) for a, b in zip(v2, v3)
            if (a['label'], a['F_exit'], a['class']) != (b['label'], b['F_exit'], b['class'])]
    same_f = [(a['label'], a['F_exit']) for a in v2] == [(b['label'], b['F_exit']) for b in v3]
    check('s6_2x_v2_vs_v3', 'the 2x table of the continuation (corrected recovery accounting) differs from the table '
          'as run only in the one documented row: n9 2025 0.25/0.5, not certified as run, unresolved after correction',
          same_f and diff == [('n9_y2025_p0.25_e0.5', 'uncertified', 'unresolved')], diff)
    S6_INFO['v2_v3_diff'] = diff
    n_worse_2x = sum(1 for r in tables[2.0] if r['class'] == 'worse')
    check('s6_2x_none_worse', 'at 2x no screened plan is worse at the stopping-rule depth (Planning-Search Settings)',
          n_worse_2x == 0, n_worse_2x)
    S6_INFO.update({'tables': tables, 'eps': e_eps})
    # LaTeX
    L = [r'\section{Screening results}', r'\label{sec:supp-screening}', '',
         'The screening stage of the planning search (Planning-Search Settings, in the appendix of the paper) '
         'evaluates 18 plans at each price level: a 0.25~MVA unit with 0.5 and 1~MWh at every candidate node '
         '(5, 7, 9) and installation year (2025, 2030, 2035). It then evaluates four larger units (the ladder): '
         '0.5 and 1~MVA at nodes~5 and~9 in 2030, the two node--year combinations with the lowest screened costs, '
         'with 2 and 4~MWh at twice the data-based prices and 1 and 2~MWh at the data-based prices. '
         'Each table therefore has 22 rows, plus the plan without storage as reference. All values are at the '
         'stopping-rule (exit) depth; they are used only to classify plans and to select the starting candidates, '
         'never as reported costs. At twice the data-based prices the plan without storage and the reference '
         'investment were taken from the stopping-rule view of their settled pilot evaluations. One screened plan '
         'at twice the data-based prices, 0.25~MVA/0.5~MWh at node~9 in 2025, was recorded while the search ran '
         'as not having met the stopping rule, because recovered local solves were then not fully accounted for; '
         'with that accounting corrected it meets the rule and is unresolved, and the table gives the corrected '
         'class. The correction changes no other row and no selection of the search.', '',
         'The class is the one recorded by the search: worse if $\\Delta F \\ge R + e$, candidate if '
         '$\\Delta F \\le -R + e$, unresolved otherwise, with $R = 10$~k\\euro{} and $e$ the larger of '
         '$\\varepsilon^{\\text{F}} = 17.49$~k\\euro{} and the sum of the two ranges $\\nu$ at the exit depth. '
         'The CSV files also give the class with $e = \\varepsilon^{\\text{F}}$ alone.', '']
    for lvl in (1.0, 2.0):
        rows = tables[lvl]
        which = 'data-based prices' if lvl == 1.0 else 'twice the data-based prices'
        lab = 'tab:supp-screening-1x' if lvl == 1.0 else 'tab:supp-screening-2x'
        L += [r'\begin{table}[htbp]', r'\centering',
              r'\caption{Screening results at ' + which + r', expected-profile model, at the stopping-rule depth. '
              r'$F = I + Q - C^{\text{Salvage}}$, \euro{} of total discounted planning cost (2\,\%); '
              r'$\Delta F = F(\boldsymbol{x}) - F(\boldsymbol{0})$; $\nu$: range of $F$ over the ten cycles before '
              r'the stopping-rule cycle; $e$: error allowance; $R = 10\,000$~\euro{}. '
              r'Exit cycle: cycle at which the residual-based stopping rule was met.}',
              r'\label{' + lab + '}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
              r'\begin{tabular}{@{}rrrrrrrlr@{}}', r'\toprule',
              r'Node & Year & MVA/MWh & $I$ (k\euro{}) & $F$ (k\euro{}) & $\Delta F$ (k\euro{}) & '
              r'$\nu$ (k\euro{}) & Class & Cycle \\', r'\midrule']
        last_stage = None
        for r in rows:
            if r['stage'] == 'reference':
                L.append(' & '.join([r'\multicolumn{3}{@{}l}{No storage (reference)}', fmt(0.0, 1),
                                     fmt(r['F_exit_eur'], 1, scale=1e3), '---', fmt(r['nu_exit_eur'], 1, scale=1e3),
                                     '---', str(r['exit_cycle'])]) + r' \\')
                continue
            if r['stage'] != last_stage:
                L.append(r'\multicolumn{9}{@{}l}{\emph{' + {'screen': 'Screening: 0.25~MVA units',
                                                              'ladder': 'Ladder: larger units'}[r['stage']] + r'}}\\')
                last_stage = r['stage']
            L.append(' & '.join([str(r['node']), str(r['installation_year']),
                                 f"{num(r['power_MVA'])}/{num(r['energy_MWh'])}", fmt(r['I_eur'], 1, scale=1e3),
                                 fmt(r['F_exit_eur'], 1, scale=1e3), fmt(r['dF_exit_eur'], 1, sign=True, scale=1e3),
                                 fmt(r['nu_exit_eur'], 1, scale=1e3), r['class'], str(r['exit_cycle'])]) + r' \\')
        L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(L) + '\n'


S6_INFO = {}


def pilot_dir_index():
    acc = J(ACCOUNTING)
    out = {}
    for e in acc['item10']['eval_dirs']:
        d = e['eval_dir']
        if '/pilot_ev_v1/' in d:
            out[os.path.basename(d).split('_', 1)[1]] = d          # '<key>_x0_i1' -> 'x0_i1'
    return out


# ======================================================================================================================
#  S7 evaluation record
# ======================================================================================================================
FAMILY = (  # (root dir, family id, model, role)
    ('pilot_ev_v1', 'pilot', 'Expected-profile', 'error-allowance pilot'),
    ('phase1x_ev_v1', 'search1', 'Expected-profile', 'planning search'),
    ('phase1x_ev_confirm_v1', 'confirm1', 'Expected-profile', 'closest neighbors, re-evaluated'),
    ('ladder_1p5x_v1', 'ladder', 'Expected-profile', 'price-level evaluation'),
    ('phase2x_ev_v2', 'search2', 'Expected-profile', 'planning search'),
    ('phase2x_ev_v3', 'search2', 'Expected-profile', 'planning search'),
    ('degr_ladder_2x_v1', 'aging', 'Expected-profile', 'aging setting'),
    ('phase2x_notv_v1', 'nocredit', 'Expected-profile', 'without terminal credit'),
    ('ladder_3x_v1', 'ladder', 'Expected-profile', 'price-level evaluation'),
    ('sp2x_v1', 'sp', 'Scenario set', 'evaluation under the scenario set'),
)


def build_neighbour_sets(rep2):
    lat, _info = SD.build_lattice(REPO)
    import p515_s56_neighbourhood as NB
    cands = {}
    for c in J(PH2_V3)['report']['candidates']:
        pts = NB.s56_neighbourhood(lat, tuple(c['z']), keep_points=True)
        cands[c['label']] = {tuple(p['z']) for p in pts['points'] if p['class'] in NB.CLASS_ORDER}
        check(f's7_nb_size::{c["label"]}', 'neighbourhood size = the recorded final-poll N',
              len(cands[c['label']]) == c['poll_report']['final_poll']['N'],
              [len(cands[c['label']]), c['poll_report']['final_poll']['N']])
    return cands


def build_s7(out):
    acc = J(ACCOUNTING)
    dirs = [e['eval_dir'] for e in acc['item10']['eval_dirs']]
    rep1 = {e['eval_dir']: e for e in J(REP1)['results']['evaluations']}
    rep2 = {e['eval_dir']: e for e in J(REP2)['results']['evaluations']}
    nb = build_neighbour_sets(rep2)
    pilot_spec = {e['label']: e for e in J(PILOT_SPEC)['entries']}
    degr = {r['eval_dir']: r for r in J(DEGR)['rows']}
    confirm_labels = {r['label'] for r in J(CONFIRM)['rows']}
    recs = []
    excluded = []
    n_exit = []
    for d in dirs:
        name = os.path.basename(d)
        root = d.split('/')[4]
        fam = [f for f in FAMILY if f[0] == root]
        if not fam:
            excluded.append({'eval_dir': d, 'reason': 'not an evaluation of the manuscript record (memory probe)'})
            continue
        _root, famid, model, role = fam[0]
        if famid != 'sp' and '__exit__' in name:
            n_exit.append(d)
            continue                      # exit-depth evaluations: the screening section
        recs.append((famid, model, role, d))
    check('s7_excluded', 'the only referenced directory outside the record is the memory probe',
          len(excluded) == 1 and 'memory_probe' in excluded[0]['eval_dir'], excluded)
    rows, prov = [], []
    for famid, model, role, d in recs:
        if famid == 'sp':
            continue
        s = eval_summary(d)
        st, ex, rec, bk = s['settled'], s['exit'], s['record'], s['breakdown']
        check(f's7_settled::{d}', 'settled, gates pass, 300 cycles', st['status'] == 'settled' and
              st['gates_pass'] is True and rec['cycles_run'] == 300, [st['status'], st['gates_pass'],
                                                                       rec['cycles_run']])
        label = rec['s56_investment'].get('lattice_label') or 'x0'
        price = float(rec['flex_price_multiplier'])
        credit = rec.get('s56_terminal_value_in_objective') is True
        aging = 'cc'
        init = ''
        role_txt = role
        if famid == 'aging':
            a = degr[d]['label']
            aging = {'cycling_only': 'cyc', 'no_ageing': 'none'}[a]
            check(f's7_aging_variant::{d}', 'aging variant recorded in the evaluation equals the arm',
                  degr[d]['model_variant_arm'] == degr[d]['model_variant_record'])
        if famid == 'pilot':
            cl = rec['candidate_label']
            init = cl.rsplit('_', 1)[1]
            scale = (pilot_spec[cl]['options'] or {}).get('rho0_scale', 1.0)
            role_txt = f'error-allowance pilot, initial penalties multiplied by {num(scale)}'
        if famid == 'search2':
            e2 = rep2[d]
            if e2['purpose'] == 'candidate_confirmation':
                role_txt = 'starting candidate, re-evaluated'
            else:
                z = tuple(e2['z'])
                ins = [k for k, v in nb.items() if z in v]
                if ins == [SEL]:
                    role_txt = 'neighbor of the selected plan'
                elif ins == [UNIT]:
                    role_txt = 'neighbor of the reference investment'
                else:
                    raise RuntimeError(f'{d}: neighbour of {ins}')
        if famid == 'search1':
            role_txt = 'start pool of the search'
        if famid == 'confirm1':
            check(f's7_confirm_label::{d}', 'confirmation plan is one of the five', label in confirm_labels)
        inv = bk['investment_cost_eur']
        gross = bk['gross_operational_cost_eur']
        tv = bk['terminal_value_credit_eur']
        if credit:
            F = bk['total_planning_cost_eur']
            check(f's7_F::{d}', 'F (cost breakdown) = F at cycle 300 of the mapping', feq(F, st['F'], 1e-9 * abs(F)),
                  [F, st['F']])
            check(f's7_identity::{d}', 'F = I + Q - C_Salvage', feq(F, inv + gross - tv, 1e-6))
            pF = {'path': os.path.join(d, 's56_cost_breakdown.json'), 'sha256': s['files']['s56_cost_breakdown.json'],
                  'key_path': '/total_planning_cost_eur'}
        else:
            F = inv + gross
            pF = {'formula': 'I + Q (terminal credit not in the objective)',
                  'operands': {'I': '/investment_cost_eur', 'Q': '/gross_operational_cost_eur'},
                  'path': os.path.join(d, 's56_cost_breakdown.json'),
                  'sha256': s['files']['s56_cost_breakdown.json']}
        V = st['V']
        g = st['gates']
        row = {'model': model, 'price_multiplier': price, 'aging': AGING_TXT[aging],
               'terminal_credit': 'in objective' if credit else 'not in objective (re-optimized without it)',
               'role': role_txt, 'plan': plan_words(label), 'F_eur': F, 'I_eur': inv, 'Q_eur': gross,
               'C_salvage_eur': tv if credit else None,
               'C_salvage_reported_not_in_objective_eur': None if credit else tv,
               'cycles': rec['cycles_run'], 'k_star': ex['read_cycle'], 'nu_eur': V['S'],
               'nu_without_credit_eur': s['nu_no_credit'], 'Pi_eur': V['PR'], 'A_eur': V['A'], 'G_eur': V['G'],
               'settled': 'yes' if st['status'] == 'settled' else 'no',
               'gates_passed': f"{sum(1 for k, _n in GATE_NAMES if g[k])}/{len(GATE_NAMES)}",
               'interface_mismatch_max_kW': st['interface_max_abs']['dP_mw'] * 1e3,
               'interface_mismatch_rms_kW': None,
               'shared_ess_slack_max': st['esso_slack_max_abs_net'],
               'closure_slack_max_MWh': st['closure_max_abs_net_mwh']}
        for k, n in GATE_NAMES:
            row[n] = 'pass' if g[k] else 'fail'
        bkp = os.path.join(d, 's56_cost_breakdown.json')
        pb = lambda key: {'path': bkp, 'sha256': s['files']['s56_cost_breakdown.json'], 'key_path': key}  # noqa
        rp = {'path': os.path.join(d, 'evaluation_record.json'), 'sha256': s['files']['evaluation_record.json']}
        p = {'model': dict(rp, key_path='/s56_ev_profiles'), 'price_multiplier': dict(rp, key_path='/flex_price_multiplier'),
             'aging': (src(DEGR, '/rows')[1] if famid == 'aging' else dict(rp, key_path='/ess_ageing_baseline')),
             'terminal_credit': dict(rp, key_path='/s56_terminal_value_in_objective'),
             'role': {'formula': 'family of the evaluation directory; search role from the end-report evaluation '
                                 'purpose and the neighbourhood of each starting candidate (lattice)',
                      'eval_dir': d},
             'plan': dict(rp, key_path='/s56_investment/lattice_label'), 'F_eur': pF,
             'I_eur': pb('/investment_cost_eur'), 'Q_eur': pb('/gross_operational_cost_eur'),
             'C_salvage_eur': pb('/terminal_value_credit_eur') if credit else None,
             'C_salvage_reported_not_in_objective_eur': None if credit else pb('/terminal_value_credit_eur'),
             'cycles': dict(rp, key_path='/cycles_run'), 'k_star': mapping_prov(d, 'exit view read_cycle'),
             'nu_eur': mapping_prov(d, 'V.S'), 'Pi_eur': mapping_prov(d, 'V.PR'), 'A_eur': mapping_prov(d, 'V.A'),
             'G_eur': mapping_prov(d, 'V.G'), 'settled': mapping_prov(d, 'status'),
             'gates_passed': mapping_prov(d, 'gates'),
             'nu_without_credit_eur': (mapping_prov(d, 'range of I + gross over cycles 291-300 of '
                                                       'per_cycle_record.jsonl') if s['nu_no_credit'] is not None
                                       else None),
             'interface_mismatch_max_kW': mapping_prov(d, 'interface_max_abs.dP_mw x 1000'),
             'shared_ess_slack_max': mapping_prov(d, 'esso_slack_max_abs_net'),
             'closure_slack_max_MWh': mapping_prov(d, 'closure_max_abs_net_mwh')}
        for k, n in GATE_NAMES:
            p[n] = mapping_prov(d, f'gates.{k}')
        row['_key'] = (famid, price, label, aging, credit, init)
        row['_dir'] = d
        row['_label'] = label
        rows.append(row)
        prov.append(p)
    # scenario-set runs
    for famid, model, role, d in recs:
        if famid != 'sp':
            continue
        lab = {'b2e0028cc638bb44_x0_sp2x': X0, '14a5eaa4967780c4_n5_y2030_p1_e4_sp2x': SEL,
               '8b2ac9681cd3d207_n7_y2025_p0_25_e1_sp2x': UNIT}[os.path.basename(d)]
        ep = SP_EVAL[lab]
        F, pF = src(ep, '/F_identity/F_K')
        I, pI = src(ep, '/F_identity/I')
        Q, pQ = src(ep, '/F_identity/gross_K')
        TV, pTV = src(ep, '/F_identity/TV_K')
        ks, pks = src(ep, '/certification/k_star')
        S, pS = src(ep, '/settled_view/S_eur')
        check(f's7_sp_identity::{lab}', 'scenario set: F = I + Q - C_Salvage', feq(F, I + Q - TV, 1e-6))
        pc = os.path.join(d, 'per_cycle_record.jsonl')
        r300 = jsonl_row(pc, 300)
        rec = J(os.path.join(d, 'evaluation_record.json'))
        pr = os.path.join(d, 'per_cycle_record.jsonl')
        pk = lambda key: {'path': pr, 'sha256': sha(pr), 'key_path': f'row cycle 300 {key}'}  # noqa
        argmax_dn = max(r300['scenario_mismatch_by_dn'], key=lambda k: r300['scenario_mismatch_by_dn'][k]['p_max_mw'])
        row = {'model': model, 'price_multiplier': float(rec['flex_price_multiplier']), 'aging': AGING_TXT['cc'],
               'terminal_credit': 'in objective', 'role': 'evaluation under the scenario set',
               'plan': plan_words(lab), 'F_eur': F, 'I_eur': I, 'Q_eur': Q, 'C_salvage_eur': TV,
               'C_salvage_reported_not_in_objective_eur': None,
               'cycles': rec['cycles_run'], 'k_star': ks, 'nu_eur': S, 'nu_without_credit_eur': None,
               'Pi_eur': r300['priced_residual_pr'], 'A_eur': None, 'G_eur': None, 'settled': 'yes',
               'gates_passed': 'not applied', 'interface_mismatch_max_kW': r300['scenario_mismatch_p_max_mw'] * 1e3,
               'interface_mismatch_rms_kW': r300['scenario_mismatch_p_rms_mw'] * 1e3,
               'interface_mismatch_max_dn_node': int(argmax_dn),
               'shared_ess_slack_max': None, 'closure_slack_max_MWh': None}
        for _k, n in GATE_NAMES:
            row[n] = 'not applied'
        check(f's7_sp_settled::{lab}', 'scenario-set run settled (restated) and 300 cycles',
              src(ep, '/settled_view/settled_status_restated')[0] == 'settled' and rec['cycles_run'] == 300)
        rp = {'path': os.path.join(d, 'evaluation_record.json'), 'sha256': sha(os.path.join(d, 'evaluation_record.json'))}
        p = {'model': src(ep, '/instance')[1], 'price_multiplier': dict(rp, key_path='/flex_price_multiplier'),
             'aging': dict(rp, key_path='/ess_ageing_baseline'),
             'terminal_credit': dict(rp, key_path='/s56_terminal_value_in_objective'),
             'role': {'formula': 'family of the evaluation directory', 'eval_dir': d}, 'plan': src(ep, '/instance')[1],
             'F_eur': pF, 'I_eur': pI, 'Q_eur': pQ, 'C_salvage_eur': pTV, 'cycles': dict(rp, key_path='/cycles_run'),
             'k_star': pks, 'nu_eur': pS, 'Pi_eur': pk('/priced_residual_pr'), 'settled':
             src(ep, '/settled_view/settled_status_restated')[1],
             'gates_passed': {'formula': 'physical limits not applied to scenario-set evaluations (paper, appendix)'},
             'interface_mismatch_max_kW': dict(pk('/scenario_mismatch_p_max_mw'), formula='MW x 1000'),
             'interface_mismatch_rms_kW': dict(pk('/scenario_mismatch_p_rms_mw'), formula='MW x 1000'),
             'interface_mismatch_max_dn_node': dict(pk('/scenario_mismatch_by_dn'), formula='argmax p_max_mw')}
        for _k, n in GATE_NAMES:
            p[n] = p['gates_passed']
        row['_key'] = ('sp', 2.0, lab, 'cc', True, '')
        row['_dir'] = d
        row['_label'] = lab
        row['_sp_eval'] = ep
        rows.append(row)
        prov.append(p)
    # order
    fam_order = {'search1': 0, 'confirm1': 1, 'ladder': 2, 'pilot': 3, 'aging': 4, 'search2': 5, 'nocredit': 6,
                 'sp': 7}
    role_order = {'starting candidate, re-evaluated': 0, 'neighbor of the selected plan': 1,
                  'neighbor of the reference investment': 2}

    def sortkey(i):
        r = rows[i]
        famid, price, label, aging, credit, init = r['_key']
        return (r['model'] != 'Expected-profile', price, fam_order[famid], role_order.get(r['role'], 9),
                {'x0': 0, UNIT: 1, SEL: 2, P125: 3, N9: 4}.get(label, 5), len(cohorts_of(label)), label,
                {'cc': 0, 'cyc': 1, 'none': 2}[aging], init)
    order = sorted(range(len(rows)), key=sortkey)
    rows = [rows[i] for i in order]
    prov = [prov[i] for i in order]
    for i, r in enumerate(rows, 1):
        r['row'] = f'E{i}'
    for p in prov:
        p['row'] = {'formula': 'row number in this record (order: model, price level, group, plan)'}
    n_ev = sum(1 for r in rows if r['model'] == 'Expected-profile')
    n_sp = sum(1 for r in rows if r['model'] == 'Scenario set')
    check('s7_counts', '63 settled expected-profile evaluations + 3 scenario-set evaluations', (n_ev, n_sp) == (63, 3),
          [n_ev, n_sp])
    s6_dirs = sorted({d for d in _SUMMARY if '__exit__' in os.path.basename(d)})
    check('s6_s7_cover_110', '44 stopping-rule evaluations (all of them in the screening tables) + 66 = 110, the '
          'count of the paper; the only other referenced directory is the memory probe',
          len(n_exit) == 44 and sorted(n_exit) == s6_dirs and n_ev + n_sp + len(n_exit) == 110,
          {'exit_dirs': len(n_exit), 'exit_dirs_in_s6': len(s6_dirs), 'total': n_ev + n_sp + len(n_exit)})
    cols = ['row', 'model', 'price_multiplier', 'aging', 'terminal_credit', 'role', 'plan', 'F_eur', 'I_eur', 'Q_eur',
            'C_salvage_eur', 'C_salvage_reported_not_in_objective_eur', 'cycles', 'k_star', 'nu_eur',
            'nu_without_credit_eur', 'Pi_eur', 'A_eur', 'G_eur', 'settled', 'gates_passed'] + \
           [n for _k, n in GATE_NAMES] + ['interface_mismatch_max_kW', 'interface_mismatch_rms_kW',
                                          'interface_mismatch_max_dn_node', 'shared_ess_slack_max',
                                          'closure_slack_max_MWh']
    desc = {'row': 'row number (E1, E2, ...), referred to in the pairwise comparisons',
            'model': 'expected-profile model or full scenario set',
            'price_multiplier': 'flexibility price as a multiple of the data-based prices',
            'aging': 'aging setting of the storage model',
            'terminal_credit': 'whether the terminal credit enters the objective',
            'role': 'why the evaluation was run',
            'plan': 'cohorts: converter rating, energy capacity, node, installation year',
            'F_eur': 'evaluated total cost F = I + Q - C_Salvage at cycle 300 (I + Q where the credit is not in the '
                     'objective), EUR of total discounted planning cost at 2 %',
            'I_eur': 'expected discounted investment cost, EUR', 'Q_eur': 'evaluated expected discounted operating '
            'cost, interface settlement excluded, EUR', 'C_salvage_eur': 'terminal credit (convention of record), EUR',
            'C_salvage_reported_not_in_objective_eur': 'terminal credit of the recorded dispatch, reported only '
                                                       '(not in the objective of the run), EUR',
            'cycles': 'coordination cycles run (stopping rule disabled)',
            'k_star': 'cycle at which the residual-based stopping rule would have stopped the evaluation',
            'nu_eur': 'stability term nu: range of the evaluated cost over the last ten cycles (EUR); for runs '
                      'without the credit, computed on I + Q - C (reported credit) as in the comparison rule',
            'nu_without_credit_eur': 'range of I + Q over the last ten cycles (runs without the credit only), EUR',
            'Pi_eur': 'priced consensus residual Pi (EUR); scenario set: value at cycle 300, reported only (not used '
                      'in any classification)',
            'A_eur': 'absolute priced consensus residual A (EUR); not computable on the scenario set',
            'G_eur': 'priced residual physical slacks G (EUR); not computable on the scenario set',
            'settled': 'yes: in each of the last ten cycles the residual test is met with the tightened solver '
                       'tolerance and every local solve succeeds',
            'gates_passed': 'number of evaluation limits satisfied (scenario set: not applied)',
            'gate_interface_mismatch_le_12p5kW': 'largest TN-DN interface active power mismatch <= 12.5 kW',
            'gate_shared_ess_slack_le_1e-5': 'every shared ESS slack <= 1e-5 MW or MVAr',
            'gate_closure_slack_le_tau_cl': 'every network closure slack <= 1e-5 p.u. of the block base',
            'gate_local_solves_and_status': 'every local solve terminated successfully; solve accounting exact',
            'gate_cohort_efficiency_consistency': 'cohorts at one node use one pair of efficiencies',
            'interface_mismatch_max_kW': 'largest TN-DN interface active power mismatch (kW); scenario set: over '
                                         'all blocks, scenarios and hours at cycle 300',
            'interface_mismatch_rms_kW': 'root-mean-square TN-DN interface active power mismatch over all blocks, '
                                         'scenarios and hours at cycle 300 (scenario set only), kW',
            'interface_mismatch_max_dn_node': 'node of the DN holding the largest mismatch (scenario set only)',
            'shared_ess_slack_max': 'largest net shared ESS slack (MW or MVAr)',
            'closure_slack_max_MWh': 'largest net network closure slack (MWh)'}
    S7_PENDING.update({'cols': cols, 'prov': prov, 'desc': desc})
    S7_ROWS.extend(rows)
    return rows


S7_PENDING = {}
PAPER_TABLE = {'T1': 'price-level table', 'T2': 'selected-plan table', 'T3': 'aging table',
               'T4': 'scenario-set table', 'T6': 'discount-rate table'}


def write_s7_csv(out, compared):
    rows, prov = S7_ROWS, S7_PENDING['prov']
    used = {}
    for c in compared:
        used.setdefault(c['row'], set()).add(PAPER_TABLE[c['cell'].split('.')[0]])
    for r, p in zip(rows, prov):
        r['in_paper_tables'] = '; '.join(sorted(used.get(r['row'], ()))) or 'none'
        p['in_paper_tables'] = {'formula': 'tables of the paper whose cells (tables v4) equal this row',
                                'path': TABLES_V4, 'sha256': sha(TABLES_V4),
                                'cells': sorted(c['cell'] for c in compared if c['row'] == r['row'])}
    cols = S7_PENDING['cols'][:7] + ['in_paper_tables'] + S7_PENDING['cols'][7:]
    desc = dict(S7_PENDING['desc'], in_paper_tables='tables of the paper that use this evaluation (none: supporting '
                                                    'evaluation only)')
    write_csv(out, 'S7_evaluation_record.csv', cols, rows, prov, desc)
    n_used = sum(1 for r in rows if r['in_paper_tables'] != 'none')
    S7_PENDING['n_used'] = {'expected_profile': sum(1 for r in rows if r['in_paper_tables'] != 'none'
                                                    and r['model'] == 'Expected-profile'),
                            'scenario_set': sum(1 for r in rows if r['in_paper_tables'] != 'none'
                                                and r['model'] == 'Scenario set'), 'total': n_used}


S7_ROWS = []


def find_row(model='Expected-profile', price=2.0, label='x0', aging='cc', credit=True, fam=None):
    hits = [r for r in S7_ROWS if r['model'] == model and r['_key'][1] == price and r['_label'] == label
            and r['_key'][3] == aging and r['_key'][4] == credit and (fam is None or r['_key'][0] == fam)
            and r['_key'][5] in ('', 'i1')]
    if len(hits) != 1:
        raise RuntimeError(f'find_row({model}, {price}, {label}, {aging}, {credit}, {fam}): {len(hits)} hits')
    return hits[0]


def s7_latex(rows):
    groups = []
    for r in rows:
        famid = r['_key'][0]
        if r['model'] == 'Scenario set':
            g = 'Scenario set, 2$\\times$, evaluation under the full scenario set'
        else:
            pr = f"{num(r['_key'][1])}$\\times$"
            g = {'search1': f'Expected-profile, {pr}, planning search: start pool',
                 'confirm1': f'Expected-profile, {pr}, the five neighbors closest to an improvement, re-evaluated',
                 'ladder': f'Expected-profile, {pr}, price-level evaluations',
                 'pilot': f'Expected-profile, {pr}, error-allowance pilot (initial penalties $\\times$1, '
                          f'$\\times$0.5, $\\times$2)',
                 'aging': f'Expected-profile, {pr}, reference investment under the alternative aging settings',
                 'search2': f'Expected-profile, {pr}, planning search: ' + latex_plain(r['role']),
                 'nocredit': f'Expected-profile, {pr}, re-optimized without the terminal credit'}[famid]
        groups.append(g)
    head_cost = (r'No. & Plan & Setting & $F$ (k\euro{}) & $I$ (k\euro{}) & $Q$ (k\euro{}) & '
                 r'$C^{\text{Salvage}}$ (k\euro{}) \\')
    L = [r'\section{Evaluation record}', r'\label{sec:supp-record}', '',
         'This section lists every evaluation continued to 300 coordination cycles with the stopping rule disabled '
         'that underlies the results of the paper: 63 expected-profile evaluations and the three evaluations under '
         'the full scenario set. Together with the 44 stopping-rule (exit) evaluations of the screening stage '
         '(Section~\\ref{sec:supp-screening}) they make up the 110 evaluations of the study. '
         'Table~\\ref{tab:supp-record-costs} gives the costs and Table~\\ref{tab:supp-record-terms} the numerical '
         'acceptance terms of each evaluation; Table~\\ref{tab:supp-record-scenario} gives the interface terms '
         'of the scenario-set evaluations. Rows are numbered E1, E2, \\dots; the pairwise comparisons of '
         'Section~\\ref{sec:supp-pairs} refer to these numbers.', '',
         'A plan is written as cohorts node--year--MVA/MWh joined by +; for example, 5--2030--1/4 is the selected '
         'plan (1~MVA/4~MWh at node~5, installed in 2030) and 7--2025--0.25/1 the reference investment. '
         'Setting: aging setting and terminal credit; C\\&C = Cycling and calendar aging, Cyc = Cycling aging '
         'only, None = No aging; ``no credit\'\' = re-optimized without the terminal credit (then $F = I + Q$ and '
         '$C^{\\text{Salvage}}$ is not in the objective).', '',
         r'{\scriptsize\setlength{\tabcolsep}{3pt}',
         r'\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{3.3cm}lrrrr@{}}',
         r'\caption{Evaluation record: costs at cycle 300. $F = I + Q - C^{\text{Salvage}}$, \euro{} of total '
         r'discounted planning cost (2\,\%); $Q$: evaluated expected discounted operating cost, interface settlement '
         r'excluded; $C^{\text{Salvage}}$: terminal credit (convention of record); n.o.: not in the objective. '
         r'$^{\dagger}$Evaluation entering a table of the paper. $R = 10\,000$~\euro{}; '
         r'differences within about 3~k\euro{} of $R$ are reported as unresolved.}\label{tab:supp-record-costs}\\',
         r'\toprule', head_cost, r'\midrule', r'\endfirsthead',
         r'\multicolumn{7}{@{}l}{\emph{(continued)}}\\', r'\toprule', head_cost, r'\midrule', r'\endhead',
         r'\bottomrule', r'\endfoot']
    last = None
    for r, g in zip(rows, groups):
        if g != last:
            L.append(r'\multicolumn{7}{@{}l}{\emph{' + g + r'}}\\')
            last = g
        setting = {'Cycling and calendar aging': 'C\\&C', 'Cycling aging only': 'Cyc', 'No aging': 'None'}[r['aging']]
        if r['terminal_credit'] != 'in objective':
            setting += ', no credit'
        if r['_key'][0] == 'pilot':
            setting += f", $\\times${num(J(PILOT_SPEC) and ({'i1': 1.0, 'i2': 0.5, 'i3': 2.0}[r['_key'][5]]))}"
        tv = r['C_salvage_eur'] if r['C_salvage_eur'] is not None else None
        dag = r'$^{\dagger}$' if r['in_paper_tables'] != 'none' else ''
        L.append(' & '.join([r['row'] + dag, plan_text(r['_label'], latex=True), setting,
                             fmt(r['F_eur'], 1, scale=1e3),
                             fmt(r['I_eur'], 1, scale=1e3), fmt(r['Q_eur'], 1, scale=1e3),
                             fmt(tv, 1, scale=1e3) if tv is not None else 'n.o.']) + r' \\')
    L += [r'\end{longtable}}', '']
    head_terms = (r'No. & Plan & $k^{\ast}$ & $\nu$ (\euro{}) & $\Pi$ (\euro{}) & $A$ (\euro{}) & $G$ (\euro{}) & '
                  r'Limits \\')
    L += [r'{\scriptsize\setlength{\tabcolsep}{3pt}',
          r'\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{3.3cm}rrrrrl@{}}',
          r'\caption{Evaluation record: numerical acceptance terms at cycle 300 (definitions in the appendix of the '
          r'paper). $k^{\ast}$: cycle at which the residual-based stopping rule would have stopped the evaluation; '
          r'$\nu$: range of the evaluated cost over the last ten cycles; $\Pi$: priced consensus residual; $A$: '
          r'absolute priced consensus residual; $G$: priced residual physical slacks; Limits: number of evaluation '
          r'limits met (interface mismatch $\le 12.5$~kW, shared ESS slacks $\le 10^{-5}$, closure slacks '
          r'$\le \tau^{\text{Cl}}$, local solves successful, consistent cohort efficiencies). Every expected-profile '
          r'evaluation is settled. Under the scenario set only $\nu$ enters the comparison rule; $\Pi$ is the value '
          r'at cycle 300, reported only; $A$ and $G$ are not computable and the limits are not applied.}'
          r'\label{tab:supp-record-terms}\\',
          r'\toprule', head_terms, r'\midrule', r'\endfirsthead',
          r'\multicolumn{8}{@{}l}{\emph{(continued)}}\\', r'\toprule', head_terms, r'\midrule', r'\endhead',
          r'\bottomrule', r'\endfoot']
    last = None
    for r, g in zip(rows, groups):
        if g != last:
            L.append(r'\multicolumn{8}{@{}l}{\emph{' + g + r'}}\\')
            last = g
        sp = r['model'] == 'Scenario set'
        L.append(' & '.join([r['row'], plan_text(r['_label'], latex=True), str(r['k_star']), fmt(r['nu_eur'], 1),
                             fmt(r['Pi_eur'], 1), 'n.c.' if sp else fmt(r['A_eur'], 1),
                             'n.c.' if sp else fmt(r['G_eur'], 1),
                             'not applied' if sp else r['gates_passed']]) + r' \\')
    L += [r'\end{longtable}}', '']
    sp_rows = [r for r in rows if r['model'] == 'Scenario set']
    L += [r'\begin{table}[htbp]', r'\centering',
          r'\caption{Evaluations under the full scenario set at twice the data-based prices: interface terms at '
          r'cycle 300. Largest and root-mean-square TN--DN interface active power mismatch over all blocks, '
          r'scenarios and hours; DN holding the largest mismatch; priced consensus residual $\Pi$ (reported only, '
          r'not used in any classification). The physical limits of the expected-profile evaluations are not '
          r'applied to these evaluations.}', r'\label{tab:supp-record-scenario}', r'\scriptsize',
          r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}rlrrrr@{}}', r'\toprule',
          r'No. & Plan & Largest (kW) & RMS (kW) & DN at node & $\Pi$ (\euro{}) \\', r'\midrule']
    for r in sp_rows:
        L.append(' & '.join([r['row'], plan_text(r['_label'], latex=True), fmt(r['interface_mismatch_max_kW'], 1),
                             fmt(r['interface_mismatch_rms_kW'], 2), str(r['interface_mismatch_max_dn_node']),
                             fmt(r['Pi_eur'], 1)]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(L) + '\n'


# ======================================================================================================================
#  S8 pairwise comparisons
# ======================================================================================================================
MAIN_TEX = None
HIGHLIGHTS_TEX = None
SECTION_OF = {}


def ms_load():
    global MAIN_TEX, HIGHLIGHTS_TEX
    MAIN_TEX = git_show(f'{MS_HEAD}:main.tex').decode('utf-8').split('\n')
    HIGHLIGHTS_TEX = git_show(f'{MS_HEAD}:highlights.tex').decode('utf-8').split('\n')
    PROV['inputs']['manuscript'] = {
        'main.tex': {'git': f'{MS_HEAD}:main.tex', 'sha256': hashlib.sha256('\n'.join(MAIN_TEX).encode()).hexdigest()},
        'highlights.tex': {'git': f'{MS_HEAD}:highlights.tex',
                           'sha256': hashlib.sha256('\n'.join(HIGHLIGHTS_TEX).encode()).hexdigest()}}
    head = subprocess.run(['git', '-C', MS_DIR, 'rev-parse', MS_HEAD], check=True, capture_output=True,
                          text=True).stdout.strip()
    PROV['inputs']['manuscript']['head_full'] = head
    # section of each line
    cur = 'Front matter'
    in_table = False
    in_abs = in_hl = False
    hd = re.compile(r'^\\(section|subsection|subsubsection)\*?\{(.*)\}\s*$')
    for i, line in enumerate(MAIN_TEX, 1):
        s = line.strip()
        if s.startswith(r'\begin{abstract}'):
            in_abs = True
        if s.startswith(r'\end{abstract}'):
            in_abs = False
        if s.startswith(r'\begin{highlights}'):
            in_hl = True
        if s.startswith(r'\end{highlights}'):
            in_hl = False
        m = hd.match(s)
        if m:
            t = m.group(2)
            t = re.sub(r'\\textcolor\{blue\}\{(.*)\}', r'\1', t)
            cur = t.replace('--', '-')
        if s.startswith(r'\begin{table'):
            in_table = True
        name = 'Abstract' if in_abs else ('Highlights' if in_hl else cur)
        SECTION_OF[i] = (name, in_table)
        if s.startswith(r'\end{table'):
            in_table = False
    if NUM_HEAD:
        num_load()


# ---- results_v3: section and table numbers at NUM_HEAD ---------------------------------------------------------------
NUM_TEX = {}           # file -> lines at NUM_HEAD
NUM_OF = {}            # line of main.tex at NUM_HEAD -> (section number / 'Abstract' / 'Highlights' / None, table no.)
NUM_HEADINGS = {}      # section number -> (title, line) at NUM_HEAD


def num_load():
    """main.tex and highlights.tex at NUM_HEAD; the section and table numbering derived from the source by counting the
    unstarred \\section / \\subsection commands (letters after \\appendix) and the table environments, comments
    skipped; checked against the author's mapping NUM_EXPECTED."""
    blobs = {}
    for f in ('main.tex', 'highlights.tex'):
        raw = git_show(f'{NUM_HEAD}:{f}')
        NUM_TEX[f] = raw.decode('utf-8').split('\n')
        blob = subprocess.run(['git', '-C', MS_DIR, 'rev-parse', f'{NUM_HEAD}:{f}'], check=True, capture_output=True,
                              text=True).stdout.strip()
        blobs[f] = {'git': f'{NUM_HEAD}:{f}', 'blob': blob, 'sha256': hashlib.sha256(raw).hexdigest(),
                    'lines': len(NUM_TEX[f])}
    head = subprocess.run(['git', '-C', MS_DIR, 'rev-parse', NUM_HEAD], check=True, capture_output=True,
                          text=True).stdout.strip()
    hd = re.compile(r'^\\(section|subsection)(\*?)\{(.*)\}\s*$')
    sec = sub = 0
    appendix = in_abs = in_hl = False
    cur, table, n_tab = None, None, 0
    headings, tables = {}, {}
    for i, line in enumerate(NUM_TEX['main.tex'], 1):
        s = re.sub(r'(?<!\\)%.*$', '', line).strip()
        if s.startswith(r'\begin{abstract}'):
            in_abs = True
        if s.startswith(r'\begin{highlights}'):
            in_hl = True
        if s == r'\appendix':
            appendix, sec = True, 0
        m = hd.match(s)
        if m:
            title = re.sub(r'\\textcolor\{blue\}\{(.*)\}', r'\1', m.group(3))
            if m.group(2):
                cur = None                                  # unstarred numbering only; starred headings carry none
            elif m.group(1) == 'section':
                sec, sub = sec + 1, 0
                cur = chr(64 + sec) if appendix else str(sec)
            else:
                sub += 1
                cur = f'{chr(64 + sec) if appendix else sec}.{sub}'
            if cur:
                headings[cur] = (title, i)
        if re.match(r'\\begin\{table\*?\}', s):
            n_tab += 1
            table = n_tab
            tables[n_tab] = {'line': i, 'section': cur, 'label': None}
        lab = re.search(r'\\label\{(tab:[^}]*)\}', s)
        if lab and table:
            tables[table]['label'] = lab.group(1)
        NUM_OF[i] = ('Abstract' if in_abs else 'Highlights' if in_hl else cur, table)
        if re.match(r'\\end\{table\*?\}', s):
            table = None
        if s.startswith(r'\end{abstract}'):
            in_abs = False
        if s.startswith(r'\end{highlights}'):
            in_hl = False
    exp = NUM_EXPECTED[NUM_HEAD]
    got_secs = {k: headings.get(k) for k in exp['sections']}
    check(f'num_sections@{NUM_HEAD}', 'section numbers derived from main.tex = the author\'s mapping (title and line '
          'of each heading)', got_secs == exp['sections'], {k: [got_secs[k], exp['sections'][k]] for k in got_secs
                                                            if got_secs[k] != exp['sections'][k]})
    got_tabs = {k: (v['label'], v['section']) for k, v in tables.items()}
    check(f'num_tables@{NUM_HEAD}', 'table numbers derived from main.tex (table environments in source order) = the '
          'author\'s mapping (label and section of each table), no other table', got_tabs == exp['tables'],
          [got_tabs, exp['tables']])
    NUM_HEADINGS.update(headings)
    PROV['inputs']['manuscript_numbered_locations'] = {
        'rev': NUM_HEAD, 'head_full': head, 'files': blobs,
        'numbering': {'rule': 'unstarred \\section / \\subsection counted in source order (letters after \\appendix); '
                              'table environments counted in source order; comments skipped; abstract and highlights '
                              'environments named', 'sections': {k: list(v) for k, v in headings.items()},
                      'tables': {str(k): v for k, v in tables.items()}},
        'anchor_changes': NUM_ANCHOR[NUM_HEAD],
        'written_changes': [[a, w, n] for (a, w), n in NUM_WRITTEN[NUM_HEAD].items()]}


def num_entry(fname, line):
    """the location in the paper's form: 'Abstract', 'Highlights', '4.4' (text) or '4.4, Table~8' (inside a table)."""
    if fname == 'highlights.tex':
        return 'Highlights', 'Highlights', None
    sec, tab = NUM_OF.get(line, (None, None)) if line else (None, None)
    if sec is None:
        return None, sec, tab
    if sec in ('Abstract', 'Highlights'):
        return sec, sec, tab
    s = f'App.~{sec}' if sec[0].isalpha() else sec
    return (f'{s}, Table~{tab}' if tab else s), sec, tab


def num_locate(fname, anchor, written):
    a = NUM_ANCHOR[NUM_HEAD].get(anchor, anchor)
    w = NUM_WRITTEN[NUM_HEAD].get((anchor, written), written)
    lines = NUM_TEX[fname]
    hits = [i for i, ln in enumerate(lines, 1) if a in ln]
    ok = len(hits) == 1 and w in lines[hits[0] - 1]
    ln = hits[0] if hits else None
    entry, sec, tab = num_entry(fname, ln)
    check(f'ms_anchor@{NUM_HEAD}::{fname}:{a[:40]}', f'anchor found once at {NUM_HEAD} with the written value {w!r}, '
          f'in a numbered place of the paper', ok and entry is not None, {'hits': hits, 'entry': entry})
    return {'rev': NUM_HEAD, 'file': fname, 'line': ln, 'section_number': sec, 'table_number': tab, 'entry': entry,
            'anchor': a, 'written': w}


def locate(fname, anchor, written):
    lines = MAIN_TEX if fname == 'main.tex' else HIGHLIGHTS_TEX
    hits = [i for i, ln in enumerate(lines, 1) if anchor in ln]
    ok = len(hits) == 1 and written in lines[hits[0] - 1]
    check(f'ms_anchor::{fname}:{anchor[:40]}', f'anchor found once at {MS_HEAD} with the written value {written!r}',
          ok, {'hits': hits})
    ln = hits[0] if hits else None
    if fname == 'highlights.tex':
        sec, tab = 'Highlights', False
    else:
        sec, tab = SECTION_OF.get(ln, ('?', False))
    res = {'file': fname, 'line': ln, 'section': sec, 'in_table': tab, 'written': written, 'anchor': anchor}
    if NUM_HEAD:
        res['numbered'] = num_locate(fname, anchor, written)
    return res


def parse_written(w):
    t = w.replace(r'\,', '').replace('$', '').replace('{', '').replace('}', '').replace('\\%', '').strip()
    t = t.replace('\u2212', '-')
    signed = t.startswith('+') or t.startswith('-')
    v = float(t)
    d = len(t.split('.')[1]) if '.' in t else 0
    return v, d, signed


def written_ok(value, w, unit, cmp='num'):
    scale = {'keur': 1e3, 'meur': 1e6, 'eur': 1.0, 'pct': 1.0, 'gwh': 1.0, 'kw': 1.0, 'x': 1.0}[unit]
    x = value / scale
    if cmp == 'none':
        return True
    try:
        v, d, signed = parse_written(w)
    except ValueError:
        return False
    if cmp == 'gt':
        return abs(x) > abs(v)
    if cmp == 'ge':
        return x >= v - 0.5 * 10 ** (-d) - 1e-9
    if cmp == 'le':
        return x <= v + 0.5 * 10 ** (-d) + 1e-9
    if not signed:
        x = abs(x)
    return abs(x - v) <= 0.5 * 10 ** (-d) + 1e-9


S8 = []


def add_pair(pid, comp, value, unit_written, locs, *, model, price, operands, terms_txt, terms, cls, v4=None,
             v4_class=None, prov=None, note=None, cmp='num', kind='cost'):
    """locs: [(file, anchor, written[, unit as written])]."""
    L = []
    for item in locs:
        f, a, w = item[:3]
        u = item[3] if len(item) > 3 and item[3] else unit_written
        cm = item[4] if len(item) > 4 else cmp
        loc = locate(f, a, w)
        ok = written_ok(value, w, u, cm)
        check(f'ms_written::{pid}:{loc["line"]}:{w}', f'{w!r} as written agrees with the record value', ok,
              {'value': value, 'unit': u})
        loc['agrees'] = ok
        if NUM_HEAD:
            n = loc['numbered']
            n['agrees'] = written_ok(value, n['written'], u, cm)
            n['comparison'] = cm
            check(f'ms_written@{NUM_HEAD}::{pid}:{n["line"]}:{n["written"]}', f'{n["written"]!r} as written at '
                  f'{NUM_HEAD} agrees with the record value', n['agrees'], {'value': value, 'unit': u})
        L.append(loc)
    if v4 is not None:
        cell = J(TABLES_V4)['cells'][v4]
        tol = 1e-3 if v4.startswith('T6') else 1e-6
        check(f'v4_value::{pid}:{v4}', 'S8 value equals the tables v4 cell', feq(cell['value'], value, tol),
              [cell['value'], value])
    if v4_class is not None:
        cell = J(TABLES_V4)['cells'][v4_class]
        mc = v4_class_to_ms(cell)
        if cell.get('display') == 'not established (fixed operation)':
            mc = 'not established (fixed operation)'
        check(f'v4_class::{pid}:{v4_class}', 'S8 class equals the tables v4 class (manuscript terms)', mc == cls,
              [cell['value'], cell.get('reason'), mc, cls])
    S8.append({'id': pid, 'comparison': comp, 'model': model, 'price': price, 'operands': operands, 'value': value,
               'unit_written': unit_written, 'locations': L, 'terms_txt': terms_txt, 'terms': terms, 'class': cls,
               'v4_cell': v4, 'v4_class_cell': v4_class, 'prov': prov or {}, 'note': note, 'kind': kind})


def tv_label(lab):
    """label of a repriced terminal-credit value, in the terms of the paper."""
    if lab is None:
        return 'value of record'
    if lab.startswith('re-optimised (settled no-TV run)'):
        return 're-optimized: run without the credit, repriced'
    if lab.startswith('re-optimised'):
        return 're-optimized: run without the credit, repriced, plus plan constants'
    return {'exact': 'exact', 'one-sided': 'one-sided (fixed dispatch)',
            'indicative': 'indicative (fixed dispatch)'}[lab]


def ev_pair(x, y):
    """S7 rows x, y (EV): dF, class info, provenance."""
    dF = x['F_eur'] - y['F_eur']
    c = classify_ev_pair(x['_dir'], y['_dir'], dF)
    return dF, c


def terms_ev(c):
    return (f"V = {fmt(c['V_pair'], 1)}", {'V_pair_eur': c['V_pair'], 'nu_sum_eur': c['nu_sum'],
                                           'abs_dPi_eur': c['dPi_abs'], 'G_sum_eur': c['G_sum'],
                                           'A_sum_eur': c['A_sum'], 'frozen_rule_class': c['frozen_class']})


def build_s8(out):
    e = find_row
    PR = {}
    # ---------------- coordination benchmark ----------------
    bq, bp = BENCH_VALUES['q_coord']
    pt_best = [r for r in BENCH_VALUES['rows'] if r['arrangement'] == 'Price-taker NRF' and r['lowest_of_starts'] == 'yes'][0]
    pa_best = [r for r in BENCH_VALUES['rows'] if r['arrangement'] == 'Passive NRF' and r['lowest_of_starts'] == 'yes'][0]
    band_c, _ = src(BENCH, '/coordinated/reproducibility_band_eur')
    band_pt, _ = src(BENCH, '/per_arm_nrf/price_taker/multimodality_band_eur')
    band_pa, _ = src(BENCH, '/per_arm_nrf/passive/multimodality_band_eur')
    benefit, p_benefit = src(BENCH, '/claim/decomposition/price_taker_NRF_minus_coordinated_eur')
    check('s8_bench_benefit', 'benefit = Q(price-taker best) - Q(coordinated)',
          feq(benefit, pt_best['Q_eur'] - bq, 1e-6))
    pct_pt = 100 * benefit / pt_best['Q_eur']
    add_pair('B1', 'Price-taker NRF (lowest start) - coordinated', benefit, 'meur',
             [('main.tex', 'reduces discounted operating costs by 90.9', '90.9'),
              ('main.tex', '& 90\\,896.6 (13.9)', '90\\,896.6', 'keur')],
             model='benchmark (original-submission formulation, draw 0)', price=1.0,
             operands='coordination benchmark, cost per start', kind='benchmark',
             terms_txt=f'starts {fmt(band_pt, 3)}; repr. {fmt(band_c, 0)}',
             terms={'range_across_starts_eur': band_pt, 'coordinated_reproducibility_band_eur': band_c}, cls='n/a',
             prov={'value': p_benefit})
    # relative statements of B1
    add_pair('B1r', 'Price-taker NRF - coordinated, % of the price-taker cost', pct_pt, 'pct',
             [('main.tex', 'reduces discounted operating costs by 90.9', '12.2'),
              ('main.tex', 'reduced discounted operating costs by 12.2', '12.2')],
             model='benchmark', price=1.0, operands='difference / price-taker cost', kind='relative',
             terms_txt='---', terms={}, cls='n/a', prov={'formula': '100 * B1 / Q(price-taker NRF, lowest start)'})
    add_pair('B1c', 'Price-taker NRF - coordinated, % of the coordinated cost', 100 * benefit / bq, 'pct',
             [('main.tex', '& 90\\,896.6 (13.9)', '13.9')], model='benchmark', price=1.0,
             operands='difference / coordinated cost', kind='relative', terms_txt='---', terms={}, cls='n/a',
             prov={'formula': '100 * B1 / Q(coordinated)'})
    sp = [r for r in BENCH_VALUES['split'] if r['arrangement'].startswith('Price-taker')][0]
    add_pair('B2', 'TN part of the price-taker NRF - coordinated difference (TSO model)', sp['TN_increase_over_coordinated_eur'], 'pct',
             [], model='benchmark', price=1.0, operands='coordination benchmark by network', kind='benchmark', terms_txt='---',
             terms={}, cls='n/a', prov={'value': src(BENCH_SPLIT, '/task1/totals/benefit_price_taker/TSO')[1]})
    S8[-1]['locations'] = [dict(locate('main.tex', 'Lower TN generation costs account for 77.2', '77.2'),
                                agrees=written_ok(sp['TN_share_of_increase_pct'], '77.2', 'pct'))]
    check('ms_written::B2:77.2', '77.2 % as written = TN share', S8[-1]['locations'][0]['agrees'])
    S8[-1]['unit_written'] = 'eur'
    S8[-1]['relative_pct'] = sp['TN_share_of_increase_pct']
    S8[-1]['note'] = 'percentage: share of the price-taker NRF - coordinated difference'
    add_pair('B3', 'DN part of the price-taker NRF - coordinated difference (DSO models)', sp['DN_increase_over_coordinated_eur'], 'pct', [],
             model='benchmark', price=1.0, operands='coordination benchmark by network', kind='benchmark', terms_txt='---',
             terms={}, cls='n/a', prov={'value': src(BENCH_SPLIT, '/task1/totals/benefit_price_taker/DSO')[1]})
    S8[-1]['locations'] = [dict(locate('main.tex', 'Lower TN generation costs account for 77.2', '22.8'),
                                agrees=written_ok(sp['DN_share_of_increase_pct'], '22.8', 'pct'))]
    check('ms_written::B3:22.8', '22.8 % as written = DN share', S8[-1]['locations'][0]['agrees'])
    S8[-1]['unit_written'] = 'eur'
    S8[-1]['relative_pct'] = sp['DN_share_of_increase_pct']
    S8[-1]['note'] = 'percentage: share of the price-taker NRF - coordinated difference'
    gap_pa, p_gap_pa = src(BENCH, '/claim/decomposition/passive_NRF_minus_coordinated_eur')
    add_pair('B4', 'Passive NRF (lowest start) - coordinated', gap_pa, 'keur',
             [('main.tex', '& 241\\,176.2 (36.9)', '241\\,176.2')], model='benchmark', price=1.0,
             operands='coordination benchmark, cost per start', kind='benchmark',
             terms_txt=f'starts {fmt(band_pa, 0)}; repr. {fmt(band_c, 0)}',
             terms={'range_across_starts_eur': band_pa, 'coordinated_reproducibility_band_eur': band_c}, cls='n/a',
             prov={'value': p_gap_pa})
    add_pair('B4c', 'Passive NRF - coordinated, % of the coordinated cost', 100 * gap_pa / bq, 'pct',
             [('main.tex', '& 241\\,176.2 (36.9)', '36.9')], model='benchmark', price=1.0, operands='difference / coordinated cost',
             kind='relative', terms_txt='---', terms={}, cls='n/a', prov={'formula': '100 * B4 / Q(coordinated)'})
    curt_pt = pt_best['curtailed_res_GWh']
    curt_c = BENCH_VALUES['curt_c'] / 1e3
    add_pair('B5', 'Curtailed renewable energy, price-taker NRF (lowest start) - coordinated (GWh)', curt_pt - curt_c,
             'gwh', [], model='benchmark', price=1.0, operands='coordination benchmark, curtailment', kind='energy',
             terms_txt='---', terms={'price_taker_GWh': curt_pt, 'coordinated_GWh': curt_c}, cls='n/a',
             prov={'formula': 'curtailment(price-taker, lowest start) - curtailment(coordinated)'})
    S8[-1]['locations'] = [dict(locate('main.tex', 'Renewable curtailment also falls from 808.3', '808.3'),
                                agrees=written_ok(curt_pt, '808.3', 'gwh')),
                           dict(locate('main.tex', 'Renewable curtailment also falls from 808.3', '0.7'),
                                agrees=written_ok(curt_c, '0.7', 'gwh'))]
    check('ms_written::B5', 'curtailment levels as written', all(x['agrees'] for x in S8[-1]['locations']))
    dn, pdn = BENCH_VALUES['d_nrf']
    bw = src(BENCH_NRF, '/part1_w184_section_4_4/instances/C_NRF/band_width')[0]
    bw0 = src(BENCH_NRF, '/part1_w184_section_4_4/instances/C_OPEN/band_width')[0]
    thr, p_thr = src(BENCH_NRF, '/part1_w184_section_4_4/resolution/share_numerator_rule_v6/threshold')
    verdict = src(BENCH_NRF, '/part1_w184_section_4_4/resolution/share_numerator_rule_v6/verdict')[0]
    add_pair('B6', 'Coordinated with no DN-to-TN flow - coordinated', dn, 'keur',
             [('main.tex', 'increases its cost by only 20.5', '20.5')], model='benchmark', price=1.0,
             operands='coordination benchmark, cost per start', kind='benchmark',
             terms_txt=f'ranges {fmt(bw, 0)}, {fmt(bw0, 0)}; threshold {fmt(thr, 0)}',
             terms={'settling_range_nrf_eur': bw, 'settling_range_coordinated_eur': bw0,
                    'resolution_threshold_eur': thr, 'verdict': verdict}, cls='n/a',
             prov={'value': pdn, 'threshold': p_thr},
             note='determinate: the difference exceeds three times the larger settling range')
    check('s8_nrf_determinate', 'coordinated NRF difference exceeds its recorded resolution threshold',
          verdict == 'determinate' and dn > thr, [dn, thr, verdict])
    for pid, arm, name, anchor_prev, w in (('B7', 'price_taker', 'Price-taker NRF', '& 744\\,770.3', '0.0'),
                                           ('B8', 'passive', 'Passive NRF', '& 895\\,049.9', '25.8')):
        band_, pband = src(BENCH, f'/per_arm_nrf/{arm}/multimodality_band_eur')
        # the range is printed on the line after the Q of the arrangement (table of the paper)
        qline = [i for i, ln in enumerate(MAIN_TEX, 1) if anchor_prev in ln]
        nxt = MAIN_TEX[qline[0]].strip() if len(qline) == 1 else ''
        ok_line = len(qline) == 1 and nxt.startswith('& ' + w)
        check(f'ms_table_cell::{pid}', 'the range is the cell after the Q of the arrangement in the benchmark table',
              ok_line, {'q_line': qline, 'next': nxt})
        sec, tab = SECTION_OF.get(qline[0] + 1, ('?', False)) if qline else ('?', False)
        agrees = written_ok(band_, w, 'keur')
        check(f'ms_written::{pid}:{w}', f'{w} as written = range across starts', agrees, band_)
        add_pair(pid, f'{name}: highest - lowest cost across the three solver starts', band_, 'keur', [],
                 model='benchmark (original-submission formulation, draw 0)', price=1.0,
                 operands='coordination benchmark, cost per start', kind='range', terms_txt='---', terms={},
                 cls='n/a', prov={'value': pband})
        S8[-1]['locations'] = [{'file': 'main.tex', 'line': qline[0] + 1 if qline else None, 'section': sec,
                                'in_table': tab, 'written': w, 'anchor': nxt, 'agrees': agrees}]
        if NUM_HEAD:     # the same cell at NUM_HEAD: the line after the Q of the arrangement, starting with the range
            ql = [i for i, ln in enumerate(NUM_TEX['main.tex'], 1) if anchor_prev in ln]
            nx = NUM_TEX['main.tex'][ql[0]].strip() if len(ql) == 1 else ''
            ok_n = len(ql) == 1 and nx.startswith('& ' + w)
            entry, nsec, ntab = num_entry('main.tex', ql[0] + 1 if ql else None)
            check(f'ms_table_cell@{NUM_HEAD}::{pid}', 'the range is the cell after the Q of the arrangement in the '
                  'benchmark table', ok_n and entry is not None, {'q_line': ql, 'next': nx, 'entry': entry})
            S8[-1]['locations'][0]['numbered'] = {
                'rev': NUM_HEAD, 'file': 'main.tex', 'line': ql[0] + 1 if ql else None, 'section_number': nsec,
                'table_number': ntab, 'entry': entry, 'anchor': nx, 'written': w}
    # ---------------- 1x ----------------
    x1 = e(price=1.0, label=X0)
    conf = J(CONFIRM)
    for i, cr in enumerate(conf['rows']):
        xr = e(price=1.0, label=cr['label'], fam='confirm1')
        dF, c = ev_pair(xr, x1)
        check(f's8_confirm_dF::{cr["label"]}', 'dF and V_pair = the committed confirmation evaluation',
              feq(dF, cr['dF_set'], 1e-6) and feq(c['V_pair'], cr['V_pair'], 1e-6), [dF, cr['dF_set'], c['V_pair'],
                                                                                    cr['V_pair']])
        anc = 'the five closest to an improvement increase total cost by 38.6'
        locs = [('main.tex', anc, '38.6', None, 'num' if feq(dF, min(r['dF_set'] for r in conf['rows']), 0) else 'ge'),
                ('main.tex', anc, '60.8', None, 'num' if feq(dF, max(r['dF_set'] for r in conf['rows']), 0) else 'le')]
        tt, tm = terms_ev(c)
        add_pair(f'F1.{i + 1}', f'{plan_words(cr["label"])} - no storage, 1x (closest neighbor)', dF, 'keur', locs,
                 model='expected-profile', price=1.0, operands=f"{xr['row']} - {x1['row']}", terms_txt=tt, terms=tm,
                 cls=c['class'], prov={'value': {'formula': 'F(x) - F(no storage)', 'rows': [xr['row'], x1['row']]},
                                       'committed': src(CONFIRM, f'/rows/{i}/dF_set')[1]},
                 note='range 38.6 to 60.8 kEUR as written: the smallest and largest of the five')
        check(f's8_confirm_class::{cr["label"]}', 'class = the committed settled class of the confirmation',
              {'worse': 'worse', 'improver': 'improvement', 'unresolved': 'unresolved'}[cr['class_settled']] == c['class'],
              [cr['class_settled'], c['class']])
    u1 = e(price=1.0, label=UNIT, fam='search1')
    dF, c = ev_pair(u1, x1)
    tt, tm = terms_ev(c)
    add_pair('F2', 'Reference investment - no storage, 1x', dF, 'keur',
             [('main.tex', 'The reference unit increases total cost by 78.7', '78.7'),
              ('main.tex', '0.25~MVA/1~MWh, node~7, 2025$^{\\text{a}}$ & $+78.7$', '+78.7')],
             model='expected-profile', price=1.0, operands=f"{u1['row']} - {x1['row']}", terms_txt=tt, terms=tm,
             cls=c['class'], v4='T1.dF.1.0.n7_y2025_p0.25_e1', v4_class='T1.class.1.0.n7_y2025_p0.25_e1')
    # ---------------- price ladder 1.5x / 2x / 3x vs no storage ----------------
    ladder_rows = {
        1.5: [(UNIT, '$+36.6$', '+36.6'), (SEL, '$+49.6$', '+49.6'), (P125, '$+61.5$', '+61.5'),
              (N9, '$+60.9$', '+60.9')],
        2.0: [(UNIT, '$-21.9$', '-21.9'), (SEL, '$-182.4$', '-182.4'), (P125, '$-179.7$', '-179.7')],
        3.0: [(UNIT, '$-83.3$', '-83.3'), (SEL, '$-408.4$', '-408.4'), (P125, '$-407.2$', '-407.2'),
              (N9, '$-391.1$', '-391.1')]}
    row_anchor = {UNIT: '0.25~MVA/1~MWh, node~7, 2025$^{\\text{a}}$ &', SEL: '1~MVA/4~MWh, node~5, 2030$^{\\text{b}}$ &',
                  P125: '1.25~MVA/4~MWh, node~5, 2030 & --- &', N9: '1~MVA/4~MWh, node~9, 2030 & --- &'}
    extra_locs = {
        (2.0, SEL): [('main.tex', 'which reduces total cost by 182.4', '182.4'),
                     ('main.tex', '1~MVA/4~MWh, node~5, 2030    & 944.7', '-182.4'),
                     ('main.tex', '1~MVA plan $-$ no storage   & $-182.4$', '-182.4'),
                     ('main.tex', '2 & $-21.9$ & $-182.4$', '-182.4'),
                     ('main.tex', 'Selected plan $-$ no storage           & $-163.0$ & $-182.4$', '-182.4')],
        (2.0, P125): [('main.tex', '1.25~MVA/4~MWh, node~5, 2030 & 992.3', '-179.7')],
        (2.0, UNIT): [('main.tex', 'but its margin falls from 111.8 to 21.9', '21.9'),
                      ('main.tex', 'Cycling and calendar aging & 339.8 & 21.9', '21.9'),
                      ('main.tex', '2 & $-21.9$ & $-182.4$', '-21.9'),
                      ('main.tex', 'Reference unit $-$ no storage          & $-10.0^{\\text{a}}$ & $-21.9$', '-21.9')],
        (3.0, SEL): [('main.tex', 'the reduction reaches 408.4', '408.4')]}
    v4c = {UNIT: 'n7_y2025_p0.25_e1', SEL: 'n5_y2030_p1_e4', P125: 'n5_y2030_p1.25_e4', N9: 'n9_y2030_p1_e4'}
    for lvl, items in ladder_rows.items():
        x0r = e(price=lvl, label=X0) if lvl != 2.0 else e(price=2.0, label=X0, fam='pilot')
        for lab, tok_l, tok in items:
            fam = 'pilot' if (lvl == 2.0 and lab == UNIT) else None
            xr = e(price=lvl, label=lab, fam=fam)
            dF, c = ev_pair(xr, x0r)
            tt, tm = terms_ev(c)
            col = {1.5: 1, 2.0: 2, 3.0: 3}[lvl]
            anchor_line = [ln for ln in MAIN_TEX if row_anchor[lab] in ln]
            locs = [('main.tex', row_anchor[lab], tok)] if anchor_line and tok_l in anchor_line[0] else []
            check(f's8_ladder_cell::{lvl}:{lab}', 'ladder table row holds the written value', bool(locs),
                  anchor_line[:1])
            locs += extra_locs.get((lvl, lab), [])
            pid = {1.5: 'F3', 2.0: 'F4', 3.0: 'F5'}[lvl] + '.' + str(len([s for s in S8 if s['id'].startswith(
                {1.5: 'F3', 2.0: 'F4', 3.0: 'F5'}[lvl])]) + 1)
            add_pair(pid, f'{plan_words(lab)} - no storage, {PRICE_TXT[lvl]}', dF, 'keur', locs,
                     model='expected-profile', price=lvl, operands=f"{xr['row']} - {x0r['row']}", terms_txt=tt,
                     terms=tm, cls=c['class'], v4=f'T1.dF.{lvl}.{v4c[lab]}', v4_class=f'T1.class.{lvl}.{v4c[lab]}')
            PR[(lvl, lab)] = (xr, x0r, dF)
    # implied comparisons behind 'lowest-cost plan' at 3x
    s3 = e(price=3.0, label=SEL)
    for lab, v4id, v4cls in ((P125, 'T1.n.3.0.p125_minus_p1', 'T1.n.3.0.p125_minus_p1.class'),
                             (N9, 'T1.n.3.0.n9_minus_p1', 'T1.n.3.0.n9_minus_p1.class'), (UNIT, None, None)):
        xr = e(price=3.0, label=lab)
        dF, c = ev_pair(xr, s3)
        tt, tm = terms_ev(c)
        add_pair(f'F6.{lab}', f'{plan_words(lab)} - selected plan, 3x (implied by "lowest-cost plan")', dF, 'keur',
                 [('main.tex', 'Lowest-cost plan & none & none & node~5, 1~MVA & node~5, 1~MVA', 'node~5, 1~MVA')],
                 model='expected-profile', price=3.0, operands=f"{xr['row']} - {s3['row']}", terms_txt=tt, terms=tm,
                 cls=c['class'], v4=v4id, v4_class=v4cls, cmp='none')
    # straight-line misses
    for lab, pid in ((SEL, 'F7.1'), (P125, 'F7.2')):
        d15, d2, d3 = PR[(1.5, lab)][2], PR[(2.0, lab)][2], PR[(3.0, lab)][2]
        miss = abs(d3 - (d2 + (d2 - d15) * (3.0 - 2.0) / (2.0 - 1.5)))
        add_pair(pid, f'{plan_words(lab)}: observed dF at 3x - straight line through 1.5x and 2x', miss, 'keur',
                 [('main.tex', 'misses the observed reductions of the node~5 plans at three times by more than 200',
                   '200')], model='expected-profile', price=3.0,
                 operands=f"{PR[(3.0, lab)][0]['row']}, {PR[(2.0, lab)][0]['row']}, {PR[(1.5, lab)][0]['row']} "
                          f"(each against no storage)", kind='extrapolation', terms_txt='---', terms={}, cls='n/a',
                 cmp='gt', prov={'formula': '|dF(3x) - [dF(2x) + 2 (dF(2x) - dF(1.5x))]|'})
    # 2x: selected-plan set and components
    s2 = e(price=2.0, label=SEL)
    p2 = e(price=2.0, label=P125)
    x2 = e(price=2.0, label=X0, fam='pilot')
    u2 = e(price=2.0, label=UNIT, fam='pilot')
    dF, c = ev_pair(p2, s2)
    tt, tm = terms_ev(c)
    check('s8_pair_vpair_v4', 'V of the 1.25 - 1 MVA pair = tables v4', feq(c['V_pair'],
          J(TABLES_V4)['cells']['T2.pair.i.Vpair']['value'], 1e-6), [c['V_pair']])
    add_pair('F8', '1.25 MVA/4 MWh - 1 MVA/4 MWh at node 5 in 2030, 2x', dF, 'keur',
             [('main.tex', 'and the same energy capacity costs 2.7', '2.7'),
              ('main.tex', '1.25~MVA $-$ 1~MVA plan     & $+2.7$', '+2.7')],
             model='expected-profile', price=2.0, operands=f"{p2['row']} - {s2['row']}", terms_txt=tt, terms=tm,
             cls=c['class'], v4='T2.pair.i', v4_class='T2.pair.i.class')
    dF, c = ev_pair(u2, s2)
    tt, tm = terms_ev(c)
    add_pair('F9', 'Reference investment - selected plan, 2x', dF, 'keur',
             [('main.tex', 'Reference unit $-$ selected plan       & $+153.0$ & $+160.6$', '+160.6')],
             model='expected-profile', price=2.0, operands=f"{u2['row']} - {s2['row']}", terms_txt=tt, terms=tm,
             cls=c['class'], v4='T4.dF.EV.n7_minus_n5', v4_class='T4.class.EV.n7_minus_n5')
    # Delta Q of the two plans
    for lab, xr, tok, anchor, v4q in ((SEL, s2, '-1\\,076.0', '1~MVA/4~MWh, node~5, 2030    & 944.7', None),
                                      (P125, p2, '-1\\,122.6', '1.25~MVA/4~MWh, node~5, 2030 & 992.3', None)):
        dQ = xr['Q_eur'] - x2['Q_eur']
        add_pair(f'F10.{lab}', f'Operating cost Q: {plan_words(lab)} - no storage, 2x', dQ, 'keur',
                 [('main.tex', anchor, tok)], model='expected-profile', price=2.0,
                 operands=f"{xr['row']} - {x2['row']}", kind='component', terms_txt='---', terms={}, cls='n/a',
                 prov={'formula': 'Q(x) - Q(no storage)'})
    # components EV (decomposition) and SP
    comp = J(TABLES_V4)['cells']
    for mid, v4id, words, locs in (
            ('F11.flex', 'T4.dec.EV.dflex', 'DN flexibility cost: selected plan - no storage, 2x',
             [('main.tex', 'avoided DN flexibility costs fall from 845.4', '845.4')]),
            ('F11.gen', 'T4.dec.EV.dgen', 'TN generation cost: selected plan - no storage, 2x',
             [('main.tex', 'while avoided TN generation costs rise from 230.6', '230.6')]),
            ('F11.tv', 'T4.dec.EV.dTV', 'Terminal credit: selected plan - no storage, 2x',
             [('main.tex', 'and the terminal credit falls from 51.1', '51.1')])):
        add_pair(mid, words, comp[v4id]['value'], 'keur', locs, model='expected-profile', price=2.0,
                 operands=f"{s2['row']} - {x2['row']} (components)", kind='component', terms_txt='---', terms={},
                 cls='n/a', v4=v4id)
    fl, ge, de = comp['T4.dec.EV.dflex']['value'], comp['T4.dec.EV.dgen']['value'], comp['T4.dec.EV.ddet']['value']
    add_pair('F11.share', 'DN flexibility share of the operating savings of the selected plan, 2x (%)',
             100 * fl / (fl + ge + de), 'pct', [('main.tex', 'lower DN flexibility costs account for 79', '79')],
             model='expected-profile', price=2.0, operands=f"{s2['row']} - {x2['row']} (components)", kind='relative', terms_txt='---',
             terms={}, cls='n/a', prov={'formula': '100 dflex / (dflex + dgen + ddet): changes in DN flexibility cost, TN generation cost and '
                                  'the leak-detector penalty (tables v4 T4.dec.EV.*); equals 100 dflex / dQ since '
                                  'the other operating terms do not change'})
    # no credit
    sn = e(price=2.0, label=SEL, credit=False)
    pn = e(price=2.0, label=P125, credit=False)
    for lab, xr, pid, locs, v4id, v4cls in (
            (SEL, sn, 'F12.1', [('main.tex', 'it still reduces total cost by 131.8', '131.8'),
                                ('main.tex', '1~MVA/4~MWh, node~5, 2030    & 944.7', '-131.8'),
                                ('main.tex', '1~MVA plan $-$ no storage   & $-182.4$', '-131.8'),
                                ('main.tex', 'by between 131.8', '131.8')],
             'T2.noTV.dF_x0.n5_y2030_p1_e4', 'T2.noTV.class_x0.n5_y2030_p1_e4'),
            (P125, pn, 'F12.2', [('main.tex', '1.25~MVA/4~MWh, node~5, 2030 & 992.3', '-128.3')],
             'T2.noTV.dF_x0.n5_y2030_p1.25_e4', 'T2.noTV.class_x0.n5_y2030_p1.25_e4')):
        dF, c = ev_pair(xr, x2)
        dF = xr['F_eur'] - x2['F_eur']
        c['class'] = band_class(dF) if c['class'] != 'unresolved' or band_class(dF) == 'unresolved' else 'unresolved'
        tt, tm = terms_ev(c)
        add_pair(pid, f'{plan_words(lab)}, re-optimized without the terminal credit - no storage, 2x', dF, 'keur',
                 locs, model='expected-profile', price=2.0, operands=f"{xr['row']} - {x2['row']}", terms_txt=tt,
                 terms=tm, cls=c['class'], v4=v4id, v4_class=v4cls,
                 note='F without credit = I + Q; nu as in the comparison rule')
    dF = pn['F_eur'] - sn['F_eur']
    _d, c = ev_pair(pn, sn)
    c['class'] = 'unresolved' if band_class(dF) == 'unresolved' else (
        band_class(dF) if c['frozen_class'] != 'unresolved' or band_class(dF) == 'indistinguishable' else 'unresolved')
    tt, tm = terms_ev(c)
    check('s8_notv_pair_vpair_v4', 'V of the pair without credit = tables v4', feq(c['V_pair'],
          J(TABLES_V4)['cells']['T2.pair.noTV.Vpair']['value'], 1e-6), [c['V_pair']])
    add_pair('F13', '1.25 MVA - 1 MVA plan, both re-optimized without the terminal credit, 2x', dF, 'keur',
             [('main.tex', '1.25~MVA $-$ 1~MVA plan     & $+2.7$', '+3.5')], model='expected-profile', price=2.0,
             operands=f"{pn['row']} - {sn['row']}", terms_txt=tt, terms=tm, cls=c['class'], v4='T5.pair.reopt.no_tv',
             v4_class='T5.pair.reopt.no_tv.class')
    # ---------------- aging ----------------
    ac = e(price=2.0, label=UNIT, aging='cyc')
    an = e(price=2.0, label=UNIT, aging='none')
    cc = u2
    val = {k: x2['Q_eur'] - r['Q_eur'] + (r['C_salvage_eur'] or 0.0) for k, r in (('cc', cc), ('cyc', ac), ('none', an))}
    for k, cell in (('cc', 'T3.value.baseline'), ('cyc', 'T3.value.cycling_only'), ('none', 'T3.value.no_ageing')):
        check(f's8_value_v4::{k}', 'Value = Q(no storage) - Q(x) + C_Salvage(x) equals tables v4',
              feq(val[k], comp[cell]['value'], 1e-6), [val[k], comp[cell]['value']])
    for pid, r_, cell, locs in (
            ('G0.cc', cc, 'T3.value.baseline', [('main.tex', 'Cycling and calendar aging & 339.8 & 21.9', '339.8'),
                                                ('main.tex', 'together they reduce it by 21', '339.8')]),
            ('G0.cyc', ac, 'T3.value.cycling_only', [('main.tex', 'Cycling aging only         & 386.3 & 68.4',
                                                      '386.3')]),
            ('G0.none', an, 'T3.value.no_ageing', [('main.tex', 'Without aging, its value is 429.7', '429.7'),
                                                   ('main.tex', 'No aging                   & 429.7 & 111.8',
                                                    '429.7')])):
        add_pair(pid, f'Value of the reference investment ({r_["aging"]}), 2x: operating cost avoided relative to no '
                      f'storage plus terminal credit', val[r_['_key'][3]], 'keur', locs, model='expected-profile',
                 price=2.0, operands=f"Q({x2['row']}) - Q({r_['row']}) + terminal credit({r_['row']})",
                 kind='value', terms_txt='---', terms={}, cls='n/a', v4=cell,
                 note='classified through the margin (value less investment), listed separately')
    for pid, a, b, words, locs, v4id, vpcell in (
            ('G1', an, ac, 'Value: No aging - Cycling aging only, reference investment, 2x',
             [('main.tex', 'Relative to this value, cycling aging reduces it by 10', '10')],
             'T3.step.no_ageing_minus_cycling_only', 'T3.aux.step_Vpair.no_ageing_minus_cycling_only'),
            ('G2', ac, cc, 'Value: Cycling aging only - Cycling and calendar aging, reference investment, 2x',
             [('main.tex', 'Relative to this value, cycling aging reduces it by 10', '11')],
             'T3.step.cycling_only_minus_baseline', 'T3.aux.step_Vpair.cycling_only_minus_baseline'),
            ('G3', an, cc, 'Value: No aging - Cycling and calendar aging, reference investment, 2x',
             [('main.tex', 'Relative to this value, cycling aging reduces it by 10', '21'),
              ('main.tex', 'Battery aging reduces the operating value of the reference unit by 21', '21'),
              ('main.tex', "Battery aging removes 21\\% of the reference unit's operating value", '21'),
              ('highlights.tex', "Battery aging removes 21\\% of the reference unit's operating value", '21'),
              ('main.tex', 'Battery aging reduced the operating value of the reference unit by 21', '21')],
             None, None)):
        dV = val[a['_key'][3]] - val[b['_key'][3]]
        dF = b['F_eur'] - a['F_eur']                      # Value difference = F(b) - F(a) (same x0, same I)
        _x, c = ev_pair(b, a)
        tt, tm = terms_ev(c)
        if vpcell:
            check(f's8_step_vpair::{pid}', 'V of the aging step = tables v4', feq(c['V_pair'], comp[vpcell]['value'],
                  1e-6), [c['V_pair'], comp[vpcell]['value']])
        rel = 100 * dV / val['none']
        check(f's8_step_identity::{pid}', 'value difference = F difference (same plan, same reference)',
              feq(dV, dF, 1e-6), [dV, dF])
        step_cls = band_class(dV)
        if step_cls in ('improvement', 'worse'):
            step_cls = 'resolved' if c['frozen_class'] != 'unresolved' else 'unresolved'
        add_pair(pid, words, dV, 'pct', [], model='expected-profile', price=2.0,
                 operands=f"value({a['row']}) - value({b['row']}) = F({b['row']}) - F({a['row']})",
                 terms_txt=tt, terms=tm, cls=step_cls, v4=v4id,
                 note='same plan under two aging settings: resolved = |difference| >= R with V <= R/4 and the '
                      'limits met; percentage relative to the value without aging')
        S8[-1]['locations'] = []
        for f, an_, w in locs:
            loc = locate(f, an_, w)
            loc['agrees'] = written_ok(rel, w, 'pct')
            check(f'ms_written::{pid}:{f}:{loc["line"]}', f'{w} % as written', loc['agrees'], rel)
            S8[-1]['locations'].append(loc)
        S8[-1]['unit_written'] = 'eur'
        S8[-1]['relative_pct'] = rel
    for pid, a, tok_txt, tok_tab, v4id, v4cls in (
            ('G4', ac, None, ('Cycling aging only         & 386.3 & 68.4', '68.4'), 'T3.dF.cycling_only',
             'T3.class.cycling_only'),
            ('G5', an, ('but its margin falls from 111.8', '111.8'), ('No aging                   & 429.7 & 111.8',
                                                                     '111.8'), 'T3.dF.no_ageing', 'T3.class.no_ageing')):
        dF, c = ev_pair(a, x2)
        tt, tm = terms_ev(c)
        locs = [('main.tex', tok_tab[0], tok_tab[1])] + ([('main.tex', tok_txt[0], tok_txt[1])] if tok_txt else [])
        add_pair(pid, f'Reference investment ({a["aging"]}) - no storage, 2x (margin = -dF)', dF, 'keur', locs,
                 model='expected-profile', price=2.0, operands=f"{a['row']} - {x2['row']}", terms_txt=tt, terms=tm,
                 cls=c['class'], v4=v4id, v4_class=v4cls)
    efc = {k: comp[f'T3.efc.{k}']['value'] for k in ('baseline', 'cycling_only', 'no_ageing')}
    for pid, k, w in (('G6', 'cycling_only', '44'), ('G7', 'no_ageing', '58')):
        rel = 100 * (efc[k] / efc['baseline'] - 1)
        add_pair(pid, f'Equivalent full cycles per day: {AGING_TXT["cyc" if k == "cycling_only" else "none"]} vs '
                      f'Cycling and calendar aging (% more)', rel, 'pct',
                 [('main.tex', 'so the other two settings cycle 44', w)], model='expected-profile', price=2.0,
                 operands=f"{ac['row'] if k == 'cycling_only' else an['row']} vs {cc['row']}", kind='utilization', terms_txt='---', terms={},
                 cls='n/a', prov={'formula': '100 (EFC(setting) / EFC(cycling and calendar) - 1)',
                                  'operands': {kk: f'T3.efc.{kk}' for kk in efc}})
    # ---------------- scenario set ----------------
    spc = J(SP_COMPARE)
    sx, ss, su = e(model='Scenario set', label=X0), e(model='Scenario set', label=SEL), e(model='Scenario set', label=UNIT)
    for pid, a, b, key, words, locs, v4id, v4cls in (
            ('U1', ss, sx, 'n5_minus_x0', 'Selected plan - no storage, scenario set, 2x',
             [('main.tex', 'it reduces the expected total cost by 163', '163'),
              ('main.tex', 'the selected plan reduces the expected total cost by 163.0', '163.0'),
              ('main.tex', 'Selected plan $-$ no storage           & $-163.0$', '-163.0')],
             'T4.dF.SP.n5_minus_x0', 'T4.class.SP.n5_minus_x0'),
            ('U2', su, sx, 'n7_minus_x0', 'Reference investment - no storage, scenario set, 2x',
             [('main.tex', 'The reference unit reduces cost by 10.0', '10.0'),
              ('main.tex', 'Reference unit $-$ no storage          & $-10.0^{\\text{a}}$', '-10.0')],
             'T4.dF.SP.n7_minus_x0', 'T4.class.SP.n7_minus_x0'),
            ('U3', su, ss, 'n7_minus_n5', 'Reference investment - selected plan, scenario set, 2x',
             [('main.tex', 'Reference unit $-$ selected plan       & $+153.0$', '+153.0')],
             'T4.dF.SP.n7_minus_n5', 'T4.class.SP.n7_minus_n5')):
        dF = a['F_eur'] - b['F_eur']
        sp_ = spc['pairs'][key]['class_at_R']
        s_pair = a['nu_eur'] + b['nu_eur']
        check(f's8_sp_pair::{key}', 'scenario-set pair: dF and nu sum = committed comparison',
              feq(dF, sp_['dF'], 1e-6) and feq(s_pair, sp_['S_pair'], 1e-6), [dF, sp_['dF'], s_pair, sp_['S_pair']])
        comp_cls = 'improvement' if (abs(dF) >= R and s_pair <= R / 4 and dF <= -R) else (
            'worse' if (abs(dF) >= R and s_pair <= R / 4) else ('indistinguishable' if abs(dF) < R else 'unresolved'))
        cls = 'unresolved' if abs(abs(dF) - R) <= BAND else comp_cls
        dpi = abs(a['Pi_eur'] - b['Pi_eur'])
        add_pair(pid, words, dF, 'keur', locs, model='scenario set', price=2.0, operands=f"{a['row']} - {b['row']}",
                 terms_txt=f"nu sum {fmt(s_pair, 1)}", terms={'nu_sum_eur': s_pair, 'abs_dPi_at_300_eur_reported_only':
                                                               dpi, 'computable_terms_class':
                                                               sp_['class_on_computable_terms']},
                 cls=cls, v4=v4id, v4_class=v4cls)
    rel = 100 * (comp['T4.dF.EV.n5_minus_x0']['value'] - comp['T4.dF.SP.n5_minus_x0']['value']) / \
        comp['T4.dF.EV.n5_minus_x0']['value']
    add_pair('U4', 'Reduction of the selected plan: scenario set vs expected profiles (% smaller)', rel, 'pct',
             [('main.tex', 'it reduces the expected total cost by 163', '11'),
              ('main.tex', "Under scenario uncertainty, its saving is 11", '11'),
              ('highlights.tex', "Under scenario uncertainty, its saving is 11", '11'),
              ('main.tex', '163.0~k\\euro{}, 11\\% less than with expected profiles', '11'),
              ('main.tex', 'with an 11\\% smaller cost reduction', '11')],
             model='both models (differences only)', price=2.0, operands=f"({ss['row']} - {sx['row']}) vs ({s2['row']} - {x2['row']}), within each model",
             kind='relative', terms_txt='---', terms={}, cls='n/a',
             prov={'formula': '100 (dF_expected - dF_scenario) / dF_expected'},
             note='cost levels of the two models are not compared')
    for mid, v4id, words, locs in (
            ('U5.flex', 'T4.dec.SP.dflex', 'DN flexibility cost: selected plan - no storage, scenario set',
             [('main.tex', 'avoided DN flexibility costs fall from 845.4', '782.6')]),
            ('U5.gen', 'T4.dec.SP.dgen', 'TN generation cost: selected plan - no storage, scenario set',
             [('main.tex', 'while avoided TN generation costs rise from 230.6', '280.6')]),
            ('U5.tv', 'T4.dec.SP.dTV', 'Terminal credit: selected plan - no storage, scenario set',
             [('main.tex', 'and the terminal credit falls from 51.1', '44.4')])):
        add_pair(mid, words, comp[v4id]['value'], 'keur', locs, model='scenario set', price=2.0,
                 operands=f"{ss['row']} - {sx['row']} (components)", kind='component', terms_txt='---', terms={},
                 cls='n/a', v4=v4id)
    # ---------------- terminal credit conventions ----------------
    for pid, v4id, v4cls, words, tok, basis in (
            ('T1.ii', 'T5.n5x0.fixed.ii_min', 'T5.n5x0.fixed.ii_min.class', 'convention (ii), fixed dispatch',
             '-284.5', 'fixed dispatch'),
            ('T1.iii', 'T5.n5x0.reopt.iii_remaining_life', 'T5.n5x0.reopt.iii_remaining_life.class',
             'convention (iii), re-optimized', '-338.1', 'no-credit runs'),
            ('T1.iv', 'T5.n5x0.reopt.iv_product_plus_converter', 'T5.n5x0.reopt.iv_product_plus_converter.class',
             'convention (iv), exact', '-234.5', 'runs of record'),
            ('T1.v', 'T5.n5x0.reopt.v_remaining_life_plus_converter',
             'T5.n5x0.reopt.v_remaining_life_plus_converter.class', 'convention (v), re-optimized', '-390.1',
             'no-credit runs')):
        cell = comp[v4id]
        locs = [('main.tex', '1~MVA plan $-$ no storage   & $-182.4$', tok)]
        if pid == 'T1.v':
            locs.append(('main.tex', 'and 390.1', '390.1'))
        if pid == 'T1.ii':
            locs.append(('main.tex', '1~MVA plan $-$ no storage   & $-182.4$', '-388.7'))
        basis_pair = (s2, x2) if basis != 'no-credit runs' else (sn, x2)
        _d, c = ev_pair(*basis_pair)
        tt, tm = terms_ev(c)
        if cell.get('bounds'):
            tt = f"range {fmt(cell['bounds'][0] / 1e3, 1)} to {fmt(cell['bounds'][1] / 1e3, 1)} k\\euro{{}}"
            tm = dict(tm, bracket_eur=cell['bounds'])
        cls = v4_class_to_ms(comp[v4cls])
        add_pair(pid, f'Selected plan - no storage, 2x, {words}', cell['value'], 'keur', [], model='expected-profile',
                 price=2.0, operands=f"{basis_pair[0]['row']} - {basis_pair[1]['row']}, credit repriced",
                 terms_txt=tt, terms=tm, cls=cls, v4=v4id, v4_class=v4cls,
                 note=f"{tv_label(cell.get('label'))}; V of the underlying settled runs")
        S8[-1]['locations'] = []
        for f, an_, w in locs:
            loc = locate(f, an_, w)
            val_ = cell['bounds'][0] if w == '-388.7' else cell['value']
            loc['agrees'] = written_ok(val_, w, 'keur')
            check(f'ms_written::{pid}:{w}', f'{w} as written', loc['agrees'], val_)
            S8[-1]['locations'].append(loc)
    for pid, v4id, v4cls, words, tok, basis in (
            ('T2.iii', 'T5.pair.reopt.iii_remaining_life', 'T5.pair.reopt.iii_remaining_life.class',
             'convention (iii), re-optimized', '+3.5', 'no-credit runs'),
            ('T2.iv', 'T5.pair.reopt.iv_product_plus_converter', 'T5.pair.reopt.iv_product_plus_converter.class',
             'convention (iv), exact', '-10.3', 'runs of record'),
            ('T2.v', 'T5.pair.reopt.v_remaining_life_plus_converter',
             'T5.pair.reopt.v_remaining_life_plus_converter.class', 'convention (v), re-optimized', '-9.5',
             'no-credit runs')):
        cell = comp[v4id]
        locs = [('main.tex', '1.25~MVA $-$ 1~MVA plan     & $+2.7$', tok)]
        if pid == 'T2.iv':
            locs.append(('main.tex', 'favors the larger converter by 9.5', '10.3'))
        if pid == 'T2.v':
            locs.append(('main.tex', 'favors the larger converter by 9.5', '9.5'))
        basis_pair = (p2, s2) if basis != 'no-credit runs' else (pn, sn)
        _d, c = ev_pair(*basis_pair)
        tt, tm = terms_ev(c)
        cls = v4_class_to_ms(comp[v4cls])
        add_pair(pid, f'1.25 MVA - 1 MVA plan at node 5 in 2030, 2x, {words}', cell['value'], 'keur', locs,
                 model='expected-profile', price=2.0,
                 operands=f"{basis_pair[0]['row']} - {basis_pair[1]['row']}, credit repriced", terms_txt=tt, terms=tm,
                 cls=cls, v4=v4id, v4_class=v4cls, note=f"{tv_label(cell.get('label'))}; V of the underlying settled runs")
    # ---------------- discount rates ----------------
    for r_ in (0, 5, 8):
        for lab, key, tok in ((UNIT, 'n7_y2025_p0.25_e1', None), (SEL, 'n5_y2030_p1_e4', None)):
            cell = comp[f'T6.dF.{r_}.{key}']
            ccell = comp[f'T6.class.{r_}.{key}']
            cls = 'not established (fixed operation)' if ccell.get('display') else v4_class_to_ms(ccell)
            bar = comp[f"T6.aux.pairbar.{'unit' if lab == UNIT else 'n5'}_minus_x0.{r_}"]['value']
            v = cell['value']
            tokw = f"{'+' if v > 0 else '-'}{abs(v) / 1e3:.1f}"
            anchor = {0: '0 & $-60.0$ & $-273.8^{\\text{a}}$', 5: '5 & $+23.8^{\\text{b}}$ & $-85.7$',
                      8: '8 & $+59.0^{\\text{b}}$ & $-22.7$'}[r_]
            locs = [('main.tex', anchor, tokw)]
            add_pair(f'R{r_}.{"unit" if lab == UNIT else "sel"}',
                     f'{"Reference investment" if lab == UNIT else "Selected plan"} - no storage, 2x, discount rate '
                     f'{r_} % (operation fixed at 2 %)', v, 'keur', locs, model='expected-profile', price=2.0,
                     operands=f"{(u2 if lab == UNIT else s2)['row']} - {x2['row']}, reweighted",
                     terms_txt=f'bar {fmt(bar, 1)}', terms={'pair_resolution_bar_eur': bar}, cls=cls,
                     v4=f'T6.dF.{r_}.{key}', v4_class=f'T6.class.{r_}.{key}')
    # ---------------- numerical acceptance and record (appendices) ----------------
    pis = {k: r['Pi_eur'] for k, r in (('x0', sx), ('sel', ss), ('unit', su))}
    mx = max(abs(pis['sel'] - pis['x0']), abs(pis['unit'] - pis['x0']), abs(pis['unit'] - pis['sel']))
    add_pair('A1', 'Priced consensus residual at cycle 300: largest difference between the compared scenario-set '
                   'evaluations', mx, 'keur', [('main.tex', 'The corresponding priced residual differs between the '
                                                            'compared plans by at most 2.2', '2.2')],
             model='scenario set', price=2.0, operands=f"{sx['row']}, {ss['row']}, {su['row']}", kind='numerical',
             terms_txt='---', terms={'Pi_eur': {sx['row']: pis['x0'], ss['row']: pis['sel'], su['row']: pis['unit']}}, cls='n/a', prov={'formula': 'max |Pi(a) - Pi(b)| over the pairs'})
    off, p_off = src(PILOT_RESULT, '/max_pair_offset')
    keV, _ = src(PILOT_RESULT, '/K_EV')
    add_pair('A2', f'Pilot: error allowance, twice the largest difference between a pair cost difference at the '
                   f'stopping-rule depth and after {keV} cycles', 2 * off, 'keur',
             [('main.tex', 'This gives $\\varepsilon^{\\text{F}} = 17.49', '17.49')], model='expected-profile',
             price=2.0, operands=', '.join(r['row'] for r in S7_ROWS if r['_key'][0] == 'pilot'), kind='numerical', terms_txt='---',
             terms={'max_pair_offset_eur': off}, cls='n/a', prov={'value': p_off, 'formula': '2 x max pair offset'})
    for pid, blk, cap, w, wrel in (('C1', 'A', '2025|Winter', '16.7', '2\\times10^{-7}'),
                                   ('C2', 'B', '2035|Summer', '114.7', '2\\times10^{-6}')):
        eb, peb = src(CALIB, f'/instances/{blk}/blocks/{cap}/decision/terminal/e_b')
        wc, pwc = src(CALIB, f'/instances/{blk}/blocks/{cap}/w_b_C_central_eur')
        add_pair(pid, f'Coordinated - centralized cost, no storage, scenario set at the data-based prices, '
                      f'{cap.split("|")[1].lower()} {cap.split("|")[0]} (EUR of discounted cost)', eb, 'eur',
                 [('main.tex', 'The coordinated costs exceed the centralized costs by 16.7', w)],
                 model='scenario set (no storage)', price=1.0, operands='centralized multi-period AC OPF',
                 kind='numerical', terms_txt=f'relative {fmt_sci(eb / wc)}', terms={'relative': eb / wc,
                                                                                     'w_b_C_central_eur': wc},
                 cls='n/a', prov={'value': peb, 'base': pwc})
        m_, e_ = f'{eb / wc:.0e}'.split('e')
        relw = f'{int(m_)}\\times10^{{{int(e_)}}}'
        loc = locate('main.tex', 'relative to the centralized cost of each block', wrel)
        check(f'ms_quantity::{pid}_relative', f'relative difference {eb / wc:.3e} written as {wrel}', relw == wrel,
              [relw, wrel])
        MS_QUANTITIES.append(dict(loc, id=f'{pid}_relative', value=eb / wc, unit='relative', agrees=relw == wrel))
    days = J(OLD_CHECK)['days']
    mxd = max(abs(days[dd]['primary']['diff_eur']) for dd in days)
    add_pair('C3', 'Coordinated - centralized cost per representative day of 2025, benchmark realization: largest '
                   'absolute difference (EUR per day)', mxd, 'eur',
             [('main.tex', 'the four representative days of 2025 agree within 0.12', '0.12')],
             model='benchmark (original-submission formulation, draw 0)', price=1.0,
             operands='centralized multi-period AC OPF', kind='numerical', terms_txt='---',
             terms={'per_day_eur': {dd: days[dd]['primary']['diff_eur'] for dd in days}}, cls='n/a',
             prov={'value': {'path': OLD_CHECK, 'sha256': sha(OLD_CHECK), 'key_path': '/days/*/primary/diff_eur'},
                   'formula': 'max |diff| over the four days'})
    # break-even discount rate of the reference investment (fixed operation)
    be, _pbe = comp['T6.be.unit_minus_x0.pct']['value'], None
    add_pair('R.be', 'Reference investment - no storage, 2x: discount rate at which the fixed-operation difference '
                     'is zero (%)', be, 'pct', [('main.tex', 'its break-even rate is at least 3.3', '3.3', None, 'ge')],
             model='expected-profile', price=2.0, operands=f"{u2['row']} - {x2['row']}, reweighted", kind='threshold',
             terms_txt='---', terms={}, cls='n/a', v4='T6.be.unit_minus_x0.pct',
             note='a lower bound: re-optimization can only lower the plan cost at the other rates')
    # quantities stated with the comparisons (not differences): checked against the record, not listed
    sps = [sx, su, ss]
    for cid, anchor, w, val_, unit, cm in (
            ('sp_mismatch_max_low', 'the largest interface mismatch settles at 110', '110',
             min(r['interface_mismatch_max_kW'] for r in sps), 'kw', 'num'),
            ('sp_mismatch_max_high', 'the largest interface mismatch settles at 110', '124',
             max(r['interface_mismatch_max_kW'] for r in sps), 'kw', 'num'),
            ('sp_mismatch_rms_low', 'root-mean-square value over all blocks, scenarios and hours is 2.6', '2.6',
             min(r['interface_mismatch_rms_kW'] for r in sps), 'kw', 'num'),
            ('sp_mismatch_rms_high', 'root-mean-square value over all blocks, scenarios and hours is 2.6', '3.8',
             max(r['interface_mismatch_rms_kW'] for r in sps), 'kw', 'num'),
            ('sp_selected_nu', 'The evaluation of the selected plan has a cost range of 1.9', '1.9', ss['nu_eur'],
             'keur', 'num')):
        loc = locate('main.tex', anchor, w)
        ok = written_ok(val_, w, unit, cm)
        check(f'ms_quantity::{cid}', f'{w!r} as written at line {loc["line"]} agrees with the evaluation record', ok,
              {'value': val_, 'unit': unit})
        MS_QUANTITIES.append(dict(loc, id=cid, value=val_, unit=unit, agrees=ok))
    nodes = {r['interface_mismatch_max_dn_node'] for r in sps}
    loc = locate('main.tex', 'the largest interface mismatch settles at 110', 'node~5')
    check('ms_quantity::sp_mismatch_node', 'largest mismatch in the DN at node 5 in all three evaluations',
          nodes == {5}, sorted(nodes))
    MS_QUANTITIES.append(dict(loc, id='sp_mismatch_node', value=sorted(nodes), unit='node', agrees=nodes == {5}))
    return S8


MS_QUANTITIES = []


def num_order_key(n):
    """paper order of a location: abstract, highlights, then main.tex by line."""
    if n['entry'] == 'Abstract':
        return 0, n['line']
    if n['entry'] == 'Highlights':
        return 1, (n['line'] or 0) + (0 if n['file'] == 'main.tex' else 10 ** 6)
    return 2, n['line']


def num_where():
    """results_v3: every S8 location at NUM_HEAD -- present, its value as written checked there, in the order of the
    D-numbering -- and the S8 'Where in the paper' entries: one per location, no repeats, in paper order."""
    missing, recheck = [], []
    for s in S8:
        for l in s['locations']:
            n = l.get('numbered')
            if n is None:
                missing.append([s['id'], l.get('line')])
                continue
            if 'agrees' not in n:     # located outside add_pair: the written token must be the one checked at MS_HEAD
                same = n['written'] == l['written']
                n['agrees'] = bool(l['agrees']) and same
                recheck.append(s['id'])
                check(f'ms_written@{NUM_HEAD}::{s["id"]}:{n["line"]}:{n["written"]}',
                      f'{n["written"]!r} as written at {NUM_HEAD} is the token checked against the record at {MS_HEAD}',
                      n['agrees'], {'written_at_ms_head': l['written'], 'agrees_at_ms_head': l['agrees']})
            elif n['written'] != l['written']:
                check(f'num_written_change_nonnumeric::{s["id"]}:{n["line"]}', 'a written form changed between the '
                      'two revisions only where the comparison is none (no value compared)', n.get('comparison') == 'none',
                      [l['written'], n['written'], n.get('comparison')])
    check(f'num_every_location@{NUM_HEAD}', f'every S8 location located again at {NUM_HEAD}', not missing, missing)
    # the same place of the paper at both revisions: the section title of the number at NUM_HEAD is the section name
    # recorded at MS_HEAD, and both agree on whether the location lies inside a table environment
    moved = []
    for s in S8:
        for l in s['locations']:
            n = l.get('numbered')
            if n is None:
                continue
            sec = n['section_number']
            name = sec if sec in ('Abstract', 'Highlights') else NUM_HEADINGS.get(sec, ('?',))[0].replace('--', '-')
            if name != l['section'] or bool(n['table_number']) != bool(l['in_table']):
                moved.append([s['id'], l['line'], l['section'], l['in_table'], n['line'], n['entry']])
    check(f'num_same_place@{NUM_HEAD}', f'every location lies in the same section, inside or outside a table, at '
          f'{MS_HEAD} and {NUM_HEAD}', not moved, moved[:20])
    if missing:          # the build fails (exit 3); the column is marked rather than guessed
        for s in S8:
            s['where_numbered'] = ['?']
        return
    for q in MS_QUANTITIES:
        n = q.get('numbered')
        check(f'ms_quantity@{NUM_HEAD}::{q["id"]}', f'quantity stated with the comparisons: located at {NUM_HEAD} with '
              f'the token checked against the record at {MS_HEAD}', n is not None and n['entry'] is not None and
              n['written'] == q['written'] and bool(q['agrees']), {'numbered': n, 'agrees': q['agrees']})
    by_no = sorted(S8, key=lambda s: int(s['no'][1:]))
    order_n = sorted(S8, key=lambda s: (min([l['numbered']['line'] or 10 ** 6 for l in s['locations']] or [10 ** 6]),
                                        s['id']))
    check(f'num_order@{NUM_HEAD}', f'order of first appearance at {NUM_HEAD} = the D-numbering (same sort key as at '
          f'{MS_HEAD})', [s['id'] for s in order_n] == [s['id'] for s in by_no],
          [[a['id'], b['id']] for a, b in zip(order_n, by_no) if a['id'] != b['id']][:10])
    # locations that exist at NUM_HEAD only (NUM_ADDED): S12 column only; the D-numbering above stays MS_HEAD's
    by_id = {s['id']: s for s in S8}
    for a in NUM_ADDED[NUM_HEAD]:
        s = by_id.get(a['id'])
        check(f'num_added_row@{NUM_HEAD}::{a["id"]}', 'the comparison of an added location exists and carries the '
              'D-number declared with it', s is not None and s['no'] == a['no'], [a['no'], s and s['no']])
        if s is None:
            continue
        absent = [i for i, ln in enumerate(MAIN_TEX if a['file'] == 'main.tex' else HIGHLIGHTS_TEX, 1)
                  if a['anchor'] in ln]
        check(f'num_added_absent@{MS_HEAD}::{a["id"]}', f'the added location\'s anchor does not occur at {MS_HEAD} '
              f'(a location of {NUM_HEAD} only)', not absent, absent)
        n = num_locate(a['file'], a['anchor'], a['written'])
        n['comparison'] = a['comparison']
        n['added_at'] = NUM_HEAD
        n['why'] = a['why']
        n['agrees'] = written_ok(s['value'], n['written'], s['unit_written'], a['comparison']) and \
            a['class_written'] == s['class'] and a['class_written'] in NUM_TEX[a['file']][(n['line'] or 1) - 1]
        check(f'ms_written@{NUM_HEAD}::{a["id"]}:{n["line"]}:{n["written"]}', f'added location: no value written '
              f'(comparison none); the class written {a["class_written"]!r} = the class of the comparison',
              n['agrees'], {'class': s['class'], 'class_written': a['class_written']})
        s.setdefault('numbered_added', []).append(n)
    rows = []
    for s in by_no:
        ns = sorted([l['numbered'] for l in s['locations']] + s.get('numbered_added', []), key=num_order_key)
        entries = []
        for n in ns:
            if n['entry'] not in entries:
                entries.append(n['entry'])
        s['where_numbered'] = entries
        rows.append({'no': s['no'], 'id': s['id'], 'entries': entries,
                     'locations': [[n['file'], n['line'], n['entry'], n['written']] + (['added at ' + n['added_at']]
                                                                                       if n.get('added_at') else [])
                                   for n in ns]})
    check(f'num_entries@{NUM_HEAD}', 'every comparison has at least one location entry; none empty; plain text only',
          all(r['entries'] and all(e and re.fullmatch(r'[A-Za-z0-9.,~ ]+', e) for e in r['entries']) for r in rows),
          [[r['no'], r['entries']] for r in rows if not (r['entries'] and all(r['entries']))])
    PROV['s8_where_numbered'] = {
        'rev': NUM_HEAD, 'form': "'Abstract', 'Highlights', '<section>' for the text, '<section>, Table~<n>' inside a "
                                "table environment, 'App.~<A.n>' in the appendices; one entry per location, no "
                                "repeats, in paper order (abstract, highlights, then main.tex by line)",
        'csv_where_in_paper': f'unchanged: subsection names at {MS_HEAD} (the CSVs are byte-identical to results_v2)',
        'rows': rows, 'rechecked_outside_add_pair': sorted(set(recheck)),
        'added_locations': [dict(a, line=n['line'], entry=n['entry'], agrees=n['agrees']) for s in by_no
                            for a, n in zip([x for x in NUM_ADDED[NUM_HEAD] if x['id'] == s['id']],
                                            s.get('numbered_added', []))]}


def s8_csv_and_latex(out):
    rows, prov = [], []
    for i, s in enumerate(sorted(S8, key=lambda s: (min([l['line'] or 10 ** 6 for l in s['locations']] or [10 ** 6]),
                                                     s['id'])), 1):
        s['no'] = f'D{i}'
        secs = []
        for l in s['locations']:
            nm = l['section'] + (' (table)' if l['in_table'] else '')
            if nm not in secs:
                secs.append(nm)
        s['where'] = secs
        rows.append({'no': s['no'], 'comparison': s['comparison'], 'model': s['model'],
                     'price_multiplier': s['price'], 'operands': s['operands'], 'difference': s['value'],
                     'difference_unit': {'gwh': 'GWh'}.get(s['unit_written'], '%' if s['unit_written'] == 'pct'
                                                          else 'EUR'),
                     'relative_pct': s.get('relative_pct'),
                     'written_in_paper': '; '.join(sorted({l['written'].replace('\\,', ',').replace('~', ' ')
                                                           for l in s['locations']})),
                     'where_in_paper': '; '.join(secs),
                     'V_pair_eur': s['terms'].get('V_pair_eur'), 'nu_sum_eur': s['terms'].get('nu_sum_eur'),
                     'abs_dPi_eur': s['terms'].get('abs_dPi_eur', s['terms'].get('abs_dPi_at_300_eur_reported_only')),
                     'G_sum_eur': s['terms'].get('G_sum_eur'), 'A_sum_eur': s['terms'].get('A_sum_eur'),
                     'other_terms': json.dumps({k: v for k, v in s['terms'].items() if k not in
                                                ('V_pair_eur', 'nu_sum_eur', 'abs_dPi_eur', 'G_sum_eur', 'A_sum_eur',
                                                 'abs_dPi_at_300_eur_reported_only', 'frozen_rule_class')},
                                               sort_keys=True) if s['terms'] else '',
                     'class': CLASS_TXT.get(s['class'], s['class']), 'note': s['note'] or ''})
        p = {'no': {'formula': 'row number, in order of first appearance in the paper'},
             'comparison': {'formula': 'descriptive'}, 'model': {'formula': 'descriptive'},
             'price_multiplier': {'formula': 'descriptive'}, 'operands': {'formula': 'rows of the evaluation record'},
             'difference': (dict(s['prov'].get('value', {}), v4_cell=s['v4_cell']) if s['v4_cell'] or s['prov']
                            else {'formula': 'F(first) - F(second) from the evaluation record'}),
             'difference_unit': {'formula': 'descriptive'},
             'written_in_paper': {'manuscript': f'{MS_HEAD}', 'locations': s['locations']},
             'where_in_paper': {'manuscript': f'{MS_HEAD}', 'lines': [(l['file'], l['line']) for l in s['locations']]},
             'class': {'formula': 'manuscript classes; expected-profile pairs: frozen settled comparison rule + 3 kEUR '
                                  'reporting band; scenario set: |dF| >= R and nu sum <= R/4 + band; else the tables '
                                  'v4 class', 'v4_class_cell': s['v4_class_cell']},
             'note': {'formula': 'descriptive'}}
        if s.get('relative_pct') is not None:
            p['relative_pct'] = {'formula': '100 x difference / value without aging'}
        for k in ('V_pair_eur', 'nu_sum_eur', 'abs_dPi_eur', 'G_sum_eur', 'A_sum_eur', 'other_terms'):
            p[k] = {'formula': 'V = nu(x) + nu(y) + |Pi(x) - Pi(y)| + G(x) + G(y) from the evaluation record rows; '
                               'other terms from the sources named', 'terms': s['terms'], 'prov': s['prov']}
        if s['v4_cell']:
            p['difference']['tables_v4'] = {'path': TABLES_V4, 'sha256': sha(TABLES_V4),
                                            'key_path': f"/cells/{s['v4_cell']}/value"}
        prov.append(p)
    cols = ['no', 'comparison', 'model', 'price_multiplier', 'operands', 'difference', 'difference_unit',
            'relative_pct', 'written_in_paper', 'where_in_paper', 'V_pair_eur', 'nu_sum_eur', 'abs_dPi_eur',
            'G_sum_eur', 'A_sum_eur', 'other_terms', 'class', 'note']
    desc = {'no': 'comparison number (D1, D2, ...), in order of first appearance in the paper',
            'comparison': 'what is compared (first minus second)', 'model': 'model of the evaluations',
            'price_multiplier': 'flexibility price as a multiple of the data-based prices',
            'operands': 'rows of the evaluation record (E-numbers) or the table of Section S5',
            'difference': 'difference as computed from the records, full precision (unit in difference_unit)',
            'difference_unit': 'unit of the difference', 'relative_pct': 'difference relative to the value '
            'without aging (%), where the paper states it so',
            'written_in_paper': 'the value(s) as printed in the paper', 'where_in_paper': 'section(s) of the paper',
            'V_pair_eur': 'numerical variation V of the pair (EUR), expected-profile settled pairs',
            'nu_sum_eur': 'nu(x) + nu(y) (EUR)', 'abs_dPi_eur': '|Pi(x) - Pi(y)| (EUR); scenario set: at cycle 300, '
            'reported only', 'G_sum_eur': 'G(x) + G(y) (EUR)', 'A_sum_eur': 'A(x) + A(y) (EUR)',
            'other_terms': 'other resolution terms available for this comparison (JSON)',
            'class': 'class in the terms of the paper (improvement, worse, indistinguishable, unresolved, not '
                     'established (fixed operation), not classified)', 'note': 'remarks'}
    write_csv(out, 'S8_pairwise_comparisons.csv', cols, rows, prov, desc)
    if NUM_HEAD:
        num_where()
    # LaTeX
    head = (r'No. & Comparison & $\Delta$ (k\euro{}) & $V$ or terms (\euro{}) & Class & Where in the paper \\')
    L = [*S12_LAYOUT[NUM_HEAD][0], r'\section{Pairwise comparisons}', r'\label{sec:supp-pairs}', '',
         'This section lists every difference reported in the paper, in order of first appearance, with its '
         'operands (rows of Table~\\ref{tab:supp-record-costs}, E-numbers, or the benchmark of '
         'Section~\\ref{sec:supp-benchmark}), its value from the records, the numerical variation '
         '$V(\\boldsymbol{x},\\boldsymbol{x}^{\\prime})$ of the pair or the terms available, and its class. Differences '
         'between plans are $\\Delta F$ of the first minus the second. Classes follow the paper: improvement '
         '($\\Delta F \\le -R$), worse ($\\Delta F \\ge R$), indistinguishable ($|\\Delta F| < R$), unresolved '
         '(within 3~k\\euro{} of $R$, or a comparison criterion not met); ``not established (fixed operation)\'\' '
         'marks a positive fixed-operation value that re-optimization can only reduce. Under the scenario set the '
         'class uses $|\\Delta F| \\ge R$ and the stability term ($\\nu$ sum $\\le R/4$) only. Components, shares, '
         'utilization, extrapolation checks and comparisons with the centralized solution are listed for '
         'completeness and are not classified (---). For the coordination benchmark the terms are the range of the '
         'static arrangement across its three solver starts (starts), the reproducibility band of the coordinated '
         'cost (repr.) and, for the coordinated arrangement with the NRF prohibition, the settling ranges of the two '
         'coordinated evaluations and the resulting resolution threshold (three times the larger range).', '',
         *S12_COLSPEC[NUM_HEAD],
         r'\caption{Pairwise comparisons reported in the paper. $\Delta F$ in k\euro{} of total discounted planning '
         r'cost (2\,\%), $F = I + Q - C^{\text{Salvage}}$, unless the comparison states another quantity '
         r'(\% or GWh). $V = \nu(\boldsymbol{x}) + \nu(\boldsymbol{x}^{\prime}) + |\Pi(\boldsymbol{x}) - '
         r'\Pi(\boldsymbol{x}^{\prime})| + G(\boldsymbol{x}) + G(\boldsymbol{x}^{\prime})$; acceptance requires $V \le R/4$ and '
         r'$A(\boldsymbol{x}) + A(\boldsymbol{x}^{\prime}) \le R/2$. $R = 10\,000$~\euro{}; differences within about '
         r'3~k\euro{} of $R$ are reported as unresolved.}\label{tab:supp-pairs}\\',
         r'\toprule', head, r'\midrule', r'\endfirsthead',
         r'\multicolumn{6}{@{}l}{\emph{(continued)}}\\', r'\toprule', head, r'\midrule', r'\endhead',
         r'\bottomrule', r'\endfoot']
    for s in sorted(S8, key=lambda s: int(s['no'][1:])):
        u = s['unit_written']
        if u in ('pct',):
            val = fmt(s['value'], 1) + r'\,\%'
        elif u == 'gwh':
            val = fmt(s['value'], 1) + r'~GWh'
        elif s['kind'] == 'numerical' and u == 'eur':
            val = fmt(s['value'], 3) + r'~\euro{}'
        else:
            val = fmt(s['value'], 2 if abs(s['value']) < 1e4 else 1,
                      sign=s['kind'] in ('cost', 'benchmark', 'component'), scale=1e3)
        if s.get('relative_pct') is not None:
            val += r' (' + fmt(s['relative_pct'], 1) + r'\,\%)'
        comp = latex_plain(s['comparison']) + r' \emph{[' + latex_plain(s['operands']) + ']}'
        terms = s['terms_txt']
        terms = terms.replace('nu sum', r'$\Sigma\nu$').replace('V = ', '$V$ = ')
        cls = {'n/a': '---'}.get(s['class'], s['class'])
        where = '; '.join(s['where_numbered']) if NUM_HEAD else esc('; '.join(s['where']))
        L.append(' & '.join([s['no'], comp, val, terms, cls, where]) + r' \\')
    L += [r'\end{longtable}}', *S12_LAYOUT[NUM_HEAD][1], '']
    return '\n'.join(L) + '\n'


# ======================================================================================================================
#  agreement of the evaluation record with tables v4
# ======================================================================================================================
def v4_agreement_s7():
    cells = J(TABLES_V4)['cells']
    pat = [
        (re.compile(r'^T1\.F\.(\d\.\d)\.(.+)$'), lambda m: (float(m.group(1)), m.group(2), 'cc', True), 'F_eur'),
        (re.compile(r'^T2\.(I|gross|TV|F)\.(n5_y2030_p1(?:\.25)?_e4)$'), lambda m: (2.0, m.group(2), 'cc', True),
         None),
        (re.compile(r'^T2\.noTV\.(I|gross|F)\.(n5_y2030_p1(?:\.25)?_e4)$'), lambda m: (2.0, m.group(2), 'cc', False),
         None),
        (re.compile(r'^T4\.EV\.(I|TV|gross|F)\.(.+)$'), lambda m: (2.0, m.group(2), 'cc', True), None),
        (re.compile(r'^T4\.SP\.(F|I|gross|TV|kstar|S)\.(.+)$'), None, None),
        (re.compile(r'^T6\.(I|gross|TV|F)\.2\.(.+)$'), lambda m: (2.0, m.group(2), 'cc', True), None),
        (re.compile(r'^T3\.aux\.(gross|k_star)\.(baseline|cycling_only|no_ageing)$'), None, None),
        (re.compile(r'^T3\.(I|TV)\.(baseline|cycling_only|no_ageing)$'), None, None)]
    fld = {'I': 'I_eur', 'gross': 'Q_eur', 'TV': 'C_salvage_eur', 'F': 'F_eur', 'kstar': 'k_star', 'S': 'nu_eur',
           'k_star': 'k_star'}
    compared, bad = [], []
    for cid, cell in cells.items():
        for rx, keyf, field in pat:
            m = rx.match(cid)
            if not m:
                continue
            if cid.startswith('T4.SP'):
                r = find_row(model='Scenario set', label=m.group(2))
                f = fld[m.group(1)]
            elif cid.startswith('T3'):
                aging = {'baseline': 'cc', 'cycling_only': 'cyc', 'no_ageing': 'none'}[m.group(2)]
                r = find_row(price=2.0, label=UNIT, aging=aging, fam='pilot' if aging == 'cc' else 'aging')
                f = fld[m.group(1)]
            else:
                price, label, aging, credit = keyf(m)
                fam = 'pilot' if (price == 2.0 and label in (X0, UNIT) and credit) else None
                r = find_row(price=price, label=label, aging=aging, credit=credit, fam=fam)
                f = field or fld[m.group(1)]
            mine = r[f]
            if mine is None and f == 'C_salvage_eur':
                mine = 0.0 if r['_label'] == X0 else r['C_salvage_reported_not_in_objective_eur']
            v = cell['value']
            if isinstance(v, str):
                break
            ok = feq(mine, v, 1e-6 * max(1.0, abs(v)) if cid.startswith('T6') else 1e-6)
            compared.append({'cell': cid, 'v4': v, 'record': mine, 'row': r['row'], 'ok': ok})
            if not ok:
                bad.append(compared[-1])
            break
    check('v4_agreement_s7', 'every tables v4 cost / cycle cell of an evaluation equals the evaluation record',
          not bad and len(compared) > 0, {'n_compared': len(compared), 'mismatches': bad})
    return compared


# ======================================================================================================================
#  terminology scan
# ======================================================================================================================
FORBIDDEN = [
    ('plan code', re.compile(r'n\d+_y\d{4}_p')), ('hash or key', re.compile(r'(?<![\d.])\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{12,64}\b(?![-+.])')),
    ('file path', re.compile(r'data/|\.json\b|\.jsonl\b|\.py\b|\.pkl\b|/Users/|P515S5')),
    ('function name', re.compile(r'\b(map_record|read_eval_files|classify_settled|v_pair|pricing_components|'
                                 r'build_lattice|s56_neighbourhood)\b|\b[a-z_]+\(\)')),
    ('Addendum', re.compile(r'Addendum', re.I)), ('ruling', re.compile(r'\bruling', re.I)),
    ('work item', re.compile(r'\bW1\d\d\b')), ('spec', re.compile(r'\bspec\b', re.I)),
    ('phase code', re.compile(r'phase\dx', re.I)), ('programme code', re.compile(r'P5\.15|\bS56\b')),
    ('role name', re.compile(r'\bExpert\b|\bPlanner\b', re.I)), ('internal plan name', re.compile(r'\bx0\b')),
    ('internal model code', re.compile(r'\bEV\b|\bSP\b')), ('internal credit code', re.compile(r'\bTV\b')),
    ('internal code', re.compile(r'\bNoTV\b|\bnotv\b|_i[123]\b'))]


def scan_text(txt):
    hits = []
    for name, rx in FORBIDDEN:
        for m in rx.finditer(txt):
            hits.append((name, m.group(0)))
    return hits


def terminology_check(out):
    # negative control: the scanner must catch planted strings
    planted = ['n5_y2030_p1_e4', 'see Addendum 9', 'phase2x', 'eval 241b04a8d9d43881', 'W116', 'x0', 'SP run',
               'Planner', 'data/SRP1/x.json', 'the spec', 'TV credit']
    missed = [p for p in planted if not scan_text(p)]
    check('terminology_negative_control', 'the scanner flags every planted forbidden string', not missed, missed)
    found = {}
    for root, _d, files in os.walk(out):
        for f in sorted(files):
            if f.endswith('.tex') or f.endswith('.csv'):
                p = os.path.join(root, f)
                with open(p, encoding='utf-8') as fh:
                    h = scan_text(fh.read())
                if h:
                    found[os.path.relpath(p, out)] = h[:20]
    check('terminology_scan', 'no internal code name, plan code, key, path, function name or ruling reference in '
                              'any LaTeX or CSV output', not found, found)
    return found


# ======================================================================================================================
#  compile test
# ======================================================================================================================
def compile_test(out, scratch):
    os.makedirs(scratch, exist_ok=True)
    wrapper = '\n'.join([r'\documentclass{article}', r'\usepackage{booktabs}', r'\usepackage{longtable}',
                         r'\usepackage{graphicx}', r'\usepackage{amsmath}', r'\usepackage{amssymb}',
                         r'\usepackage{array}', r'\usepackage{caption}',
                         # results_v3: the S8 page layout (\newgeometry) needs the supplement's geometry package
                         *([r'\usepackage[a4paper,margin=1in]{geometry}'] if S12_LAYOUT[NUM_HEAD][0] else []),
                         r'\renewcommand{\thesection}{S\arabic{section}}', r'\renewcommand{\thetable}{S\arabic{table}}',
                         r'\begin{document}'] + [r'\setcounter{section}{4}'] +
                        [r'\input{' + os.path.abspath(os.path.join(out, f)) + '}' for f in
                         ('s5.tex', 's6.tex', 's7.tex', 's8.tex')] + [r'\end{document}', ''])
    wp = os.path.join(scratch, 'wrapper.tex')
    with open(wp, 'w') as fh:
        fh.write(wrapper)
    res = subprocess.run(['/opt/homebrew/bin/tectonic', '--only-cached', '--keep-logs', '--outdir', scratch, wp],
                         capture_output=True, text=True)      # --only-cached: no network fetch (supplement v7)
    log = ''
    lp = os.path.join(scratch, 'wrapper.log')
    if os.path.isfile(lp):
        log = open(lp, encoding='utf-8', errors='replace').read()
    errors = len(re.findall(r'^! ', log, re.M))
    undef = re.findall(r"(?:Reference|Citation) `([^']+)' on page \d+ undefined", log)
    overfull = re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide\)', log)
    ver = subprocess.run(['/opt/homebrew/bin/tectonic', '--version'], capture_output=True, text=True).stdout.strip()
    pages = re.findall(r'Output written on [^(]+\((\d+) pages?', log)
    info = {'tectonic': ver, 'exit_code': res.returncode, 'latex_errors': errors, 'undefined_references':
            sorted(set(undef)), 'overfull_hbox_pt': [float(x) for x in overfull], 'pages': pages,
            'wrapper_sha256': hashlib.sha256(wrapper.replace(os.path.abspath(out), '<OUT>').encode()).hexdigest(),
            'note': 'wrapper: article class + the allowed packages only; \\euro comes from the fragments '
                    '(\\providecommand to \\texteuro)'}
    check('compile_test', 'tectonic compiles the four fragments: exit 0, zero LaTeX errors, no undefined reference',
          res.returncode == 0 and errors == 0 and not undef,
          info if res.returncode == 0 else dict(info, stderr_tail=res.stderr[-1500:]))
    return info


# ======================================================================================================================
#  main
# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help=f'default {DEFAULT_OUT}; with --numbered-locations-at {V7_OUT}')
    ap.add_argument('--compile-test', default=None)
    ap.add_argument('--numbered-locations-at', choices=sorted(NUM_EXPECTED), default=None,
                    help='results_v3 (supplement v7): the S8 "Where in the paper" column as section and table numbers '
                         'of the paper at this Overleaf commit; every other output must equal results_v2 byte for byte')
    a = ap.parse_args()
    global NUM_HEAD
    NUM_HEAD = a.numbered_locations_at
    out = a.out or (V7_OUT if NUM_HEAD else DEFAULT_OUT)
    if os.path.exists(out) and set(os.listdir(out)) - {'logs'}:
        print(f'REFUSED: {out} exists and holds more than the logs directory; nothing written', flush=True)
        return 2
    print(f'git HEAD {subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}',
          flush=True)
    ms_load()
    os.makedirs(os.path.join(out, 'csv'), exist_ok=True)
    s5 = build_s5(out)
    print('S5 built', flush=True)
    s6 = build_s6(out)
    print('S6 built', flush=True)
    rows = build_s7(out)
    compared = v4_agreement_s7()
    write_s7_csv(out, compared)
    s7 = s7_latex(rows)
    print(f'S7 built: {len(rows)} rows; in paper tables {S7_PENDING["n_used"]}', flush=True)
    build_s8(out)
    s8 = s8_csv_and_latex(out)
    print(f'S8 built: {len(S8)} comparisons', flush=True)
    for name, txt in (('s5.tex', s5), ('s6.tex', s6), ('s7.tex', s7), ('s8.tex', s8)):
        # results_v3: the S8 page-layout line (S12_LAYOUT) precedes the section; none in the default build
        lead = ''.join(x + '\n' for x in S12_LAYOUT[NUM_HEAD][0]) if name == 's8.tex' else ''
        assert txt.startswith(lead)
        first, rest = txt[len(lead):].split('\n', 1)
        txt = lead + first + '\n' + EURO_PROVIDE + '\n' + rest
        with open(os.path.join(out, name), 'w', encoding='utf-8') as fh:
            fh.write(txt)
        check(f'fragment_starts_with_section::{name}', 'fragment starts with \\section{' +
              (' after its page-layout line' if lead else ''), txt[len(lead):].startswith('\\section{'))
        check(f'no_hard_coded_table_number::{name}', 'no hard-coded "Table S<n>"', not re.search(r'(Table|Section|Sect\.)[~ ]?S\d', txt))
        qp = quote_paren_faults(txt)
        if name == 's5.tex':
            missed = [t for t in QP_PLANTS if not quote_paren_faults(t)]
            check('quotes_and_parentheses_negative_control', 'the balance check flags every planted defect (the S7 '
                  'unclosed quote of the first build among them)', not missed, missed)
        check(f'quotes_and_parentheses_balanced::{name}', 'every line balances its LaTeX quotes (``...\'\') and '
              'parentheses, in nesting order', not qp, qp[:10])
    terminology_check(out)
    # S8 count by section
    by_sec = {}
    for s in S8:
        for w in s['where']:
            by_sec[w] = by_sec.get(w, 0) + 1
    summary = {'s7_rows': len(rows), 's7_by_family': {}, 's8_n': len(S8), 's8_by_section': by_sec,
               's6_rows': {str(k): len(v) - 1 for k, v in S6_INFO['tables'].items()}}
    for r in rows:
        k = f"{r['model']}|{r['_key'][0]}|{r['price_multiplier']}"
        summary['s7_by_family'][k] = summary['s7_by_family'].get(k, 0) + 1
    if NUM_HEAD:
        by_num = {}
        for s in S8:
            for w in s['where_numbered']:
                by_num[w] = by_num.get(w, 0) + 1
        summary['s8_by_location_numbered'] = {'rev': NUM_HEAD, 'counts': by_num}
        # every output but s8.tex, checks.json, provenance.json and the logs: byte-identical to results_v2
        ref = DEFAULT_OUT
        names = list(V7_IDENTICAL) + [os.path.join('csv', f) for f in sorted(os.listdir(os.path.join(ref, 'csv')))]
        mine = sorted(os.path.join('csv', f) for f in os.listdir(os.path.join(out, 'csv')))
        check('v7_csv_set_equals_results_v2', 'the CSV file set equals results_v2', mine == names[len(V7_IDENTICAL):],
              [mine, names[len(V7_IDENTICAL):]])
        for f in names:
            same = os.path.isfile(os.path.join(out, f)) and sha256_file(os.path.join(out, f)) == \
                sha256_file(os.path.join(ref, f))
            check(f'v7_identical_to_results_v2::{f}', f'{f} byte-identical to {ref}', same,
                  {'reference_sha256': sha256_file(os.path.join(ref, f))})
        PROV['v7_identical_to_results_v2'] = {'reference': ref, 'files': {f: sha256_file(os.path.join(ref, f))
                                                                          for f in names}}
    if a.compile_test:
        summary['compile_test'] = compile_test(out, a.compile_test)
    GUARD.verify(0)
    check('zero_solves', 'SolveProfileGuard verified at 0 solves; pickle blocked and never called',
          GUARD.counts['permitted_solve'] == 0 and GUARD.counts['blocked_solve'] == 0 and
          PICKLE_COUNTS == {'load': 0, 'loads': 0}, {'guard': GUARD.counts, 'pickle': PICKLE_COUNTS})
    PROV['inputs']['files_sha256'] = dict(sorted(SHA.items()))
    PROV['tables'] = {
        'tab:supp-benchmark-starts': {'csv': 'S5_coordination_benchmark_starts.csv', 'rows': 'every row',
                                      'cells': 'columns arrangement, solver_start (+cycles), Q_eur, '
                                               'Q_minus_best_start_eur, increase_over_coordinated_eur / _pct, '
                                               'curtailed_res_GWh; k EUR = EUR / 1000'},
        'tab:supp-benchmark-networks': {'csv': 'S5_coordination_benchmark_networks.csv', 'rows': 'every row'},
        'tab:supp-screening-1x': {'csv': 'S6_screening_data_based_prices.csv', 'rows': 'every row'},
        'tab:supp-screening-2x': {'csv': 'S6_screening_twice_data_based_prices.csv', 'rows': 'every row'},
        'tab:supp-record-costs': {'csv': 'S7_evaluation_record.csv', 'cells': 'row, plan, aging/terminal_credit, '
                                  'F_eur, I_eur, Q_eur, C_salvage_eur (k EUR)'},
        'tab:supp-record-terms': {'csv': 'S7_evaluation_record.csv', 'cells': 'row, plan, k_star, nu_eur, Pi_eur, '
                                  'A_eur, G_eur, gates_passed'},
        'tab:supp-record-scenario': {'csv': 'S7_evaluation_record.csv', 'cells': 'interface_mismatch_max_kW, '
                                     'interface_mismatch_rms_kW, interface_mismatch_max_dn_node, Pi_eur'},
        'tab:supp-pairs': {'csv': 'S8_pairwise_comparisons.csv', 'cells': 'no, comparison + operands, difference, '
                           'V_pair_eur or the terms, class, where_in_paper'}}
    PROV['summary'] = summary
    PROV['formulas'] = {
        'F': 'F = I + Q - C_Salvage (I + Q where the credit is not in the objective)',
        'V_pair': 'V = nu(x) + nu(y) + |Pi(x) - Pi(y)| + G(x) + G(y) (search policy v_pair)',
        'class_ev': 'frozen settled rule: |dF| >= R, V <= R/4, A(x) + A(y) <= R/2, limits pass; reporting: '
                    'unresolved if ||dF| - R| <= 3000; improvement dF <= -R; worse dF >= R; else indistinguishable; '
                    'improvement/worse downgraded to unresolved when the frozen rule withholds',
        'class_exit': 'worse if dF >= R + e; candidate if dF <= -R + e; else unresolved; e = max(eps_F, nu_x + nu_0)',
        'value': 'Value = Q(no storage) - Q(x) + C_Salvage(x)'}
    with open(os.path.join(out, 'provenance.json'), 'w', encoding='utf-8') as fh:
        json.dump(PROV, fh, indent=1, sort_keys=True, default=str)
        fh.write('\n')
    n_ok = sum(1 for c in CHECKS if c['ok'])
    with open(os.path.join(out, 'checks.json'), 'w', encoding='utf-8') as fh:
        json.dump({'schema': 'supplement_v6_results_checks_v1', 'n_checks': len(CHECKS), 'n_ok': n_ok,
                   'all_ok': n_ok == len(CHECKS), 'summary': summary, 'checks': CHECKS}, fh, indent=1, sort_keys=True,
                  default=str)
        fh.write('\n')
    print(f'checks {n_ok}/{len(CHECKS)}', flush=True)
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return 0 if n_ok == len(CHECKS) else 3


if __name__ == '__main__':
    sys.exit(main())
