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
  results_v4 (supplement v8 draft 1): --v8-at 0094530; results_v5 (supplement v8 draft 2, task W-v8c): --v8-at 31667b4
  (the commit is the parameter; each commit's configuration is its own, so draft 1 reproduces byte for byte).
  results_v6 (supplement v8 draft 3, task W-v8e): --v8-at 31667b4 --v8-rev 3 (rulings R1, R3, R5, R6 on the draft-2
  report; without --v8-rev the run reproduces results_v5 byte for byte).
  results_v7 (supplement v8 draft 4, task W-v8f): --v8-at 31667b4 --v8-rev 4 (three further class-only statements of
  4.6 and 5 located; --v8-rev 3 still reproduces results_v6). FINAL (called by gen_supplement.py --v8-final-at):
  --v8-final-at <commit> --out DIR -- the draft-4 configuration at that commit, status "final -- Overleaf <commit>".
  results_v8 (supplement v9 draft 2, task W-v9b): --v9-draft2 [--locmap MAP.csv] [--out DIR] -- S5-S8 with the text of
  the proposal JES_S5-S8 at Overleaf 43f4a56, Table S12's location column (and where_in_paper of the S8 CSV) from the
  map (default manuscript_review/supplement_v9_build/s12_location_map_draft2_proposal.csv), the new
  S5_centralized_cost_check.csv from the records; every other CSV, figure and s9.tex copied from supplement_v8's part.
  That configuration is --v9-draft2-rev 1 (reproducible into scratch with --out). results_v8 as committed (task W-v9e):
  --v9-draft2 [--v9-draft2-rev 2] [--locmap MAP.csv] [--out DIR] -- revision 2: the map
  manuscript_review/supplement_v9_build/s12_location_map_draft2_final.csv (audited map + author rulings of 2026-12-19;
  Table S12 cell = column location, CSV where_in_paper = column location_csv), the declared D71 exception of the author
  (other_terms.per_day_eur as coordinated - centralized, written_in_paper), the Planner corrections C4-C8 of the
  proposal wording and the CSV column operating_cost_weight (was discounted_block_weight; values unchanged). W-v9f
  (TASKS 93b00e14): CSV where_in_paper in the tilde style (Table~S13, Table~S9); the strict same-plan boundary (author
  ruling 2026-12-19: v9_step_class, resolved iff |d| > R + 3 kEUR; six S8 notes, provenance strings, one s9.tex sentence;
  no class changes, checked); the D-number order wording (as in v8, not the order of first appearance).
  results_v9d2r3 (task W-v9g): --v9-draft2 --v9-draft2-rev 3 [--out DIR] -- revision 3 (author order of 2026-12-19):
  revision 2 plus the author's numbering sentence, written_in_paper refreshed against main.tex at 43f4a56 with the new
  last S8 column paper_status (reported / derived / supplement_only), the D19 operands (E14 - E23) / I(E23); checked
  against the committed revision-2 part results_v8 (never overwritten). The default stays revision 2.
  results_v9d2r4 (task W-v9h): --v9-draft2 --v9-draft2-rev 4 [--out DIR] -- revision 4 (author rulings of 2026-12-19
  on revision 3): revision 3 plus the relative_pct column description, the D58-D60 comparison text "(comparison of the
  plans in Table C.1)" (CSV, Table S12, provenance), the author's numbering sentence in the S8 text introducing Table
  S12, and the column v7_no removed from the S8 CSV (the D -> v7 mapping kept in the provenance only); checked against
  the committed revision-3 part results_v9d2r3 (never overwritten). The default stays revision 2.
  results_v9d3 (task W-v9d, supplement v9 stage 3): --v9-draft3 [--out DIR] -- the committed revision-4 part
  (s5-s8.tex, every CSV and figure byte for byte) with s9.tex from the proposal JES_S9 (its five table environments
  from revision 4, the proposal's captions; Planner corrections S3-C1 and S3-C2) and two hourly datasets: the ADN 7
  interaction CSV copied byte for byte from data/SRP1/Results/P515S56/ms_figures_v5/ and the TN conventional-generation
  CSV built from the ms_figures_v5 attribution budget and the two archived evaluation workbooks (openpyxl, read only).
  Refused if the output exists; every other mode unchanged.
  results_v9d3r2 (task W-v9j): --v9-draft3 --v9-draft3-rev 2 [--out DIR] -- draft 3 revision 2 (author rulings of
  2026-12-19 on draft 3): the committed draft-3 part results_v9d3 byte for byte except s9.tex, which carries exactly the
  S3-C4 sentence and the two S3-C5 replacements ("available capacity" -> "available energy"); checked against
  results_v9d3 (never overwritten). The default revision stays 1 (--v9-draft3 alone reproduces results_v9d3).
  results_v9d3r3 (task W-v9k, stage 3.5): --v9-draft3 --v9-draft3-rev 3 [--out DIR] -- draft 3 revision 3 (author order
  of 2026-12-19, TASKS.md "Supplement v9 -- stage 3.5"): the committed revision-2 part results_v9d3r2 byte for byte plus
  csv/S8_comparison_inputs.csv, the 27 inputs of the 17 comparisons D49-D52, D62, D63, D65, D66, D68, D85-D87,
  D89-D93, written by v9d3r3_comparison_inputs from four source JSONs under data/SRP1/Results/P515S56/ (each hashed
  against provenance.txt of the committed proposal JES_S8_reproducibility_proposal.zip before it is parsed; every label
  asserted against its S7 row); compared with the proposal's CSV (data). Refused if the output exists.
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
# ---- results_v4 (supplement v8 draft at Overleaf 0094530, the author's order of 2026-12-12; Planner rulings for the
# build): --v8-at 0094530. Off by default: the default run reproduces results_v2 and --numbered-locations-at 6ecb61b
# results_v3, byte for byte. With the option: price levels relabelled to the paper's (record multiplier / the base-level
# multiplier, read from the frozen phase specification of the base-level search); the wording of the paper at V8; the
# four evaluations that complete the price-level table (t5fill) and the three evaluations of the selected plan under the
# alternative aging settings (Part C) join S7 and their reported comparisons S8; scenario-set Pi -> n.c.; the screening
# allowance described as the largest one-cycle change; Table S12's location column regenerated at V8 (provisional);
# the new section S9 (figures B1, B2, tables B3, Part C). Every number is read from the records; every record number
# printed in v7 is asserted unchanged (the CSV columns of results_v2).
V8 = None
V8_OUT = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'results_v4')
V8_PHASE_SPEC = f'{S56}/phase2x_ev_v3/phase_spec_600bbceb.json'
V8_MULT_KEY = '/harness/by_depth/settled/entry_options/flex_price_multiplier'
V8_BASE = {}                      # {'m': base-level multiplier, 'prov': source}
TABLES_V5 = f'{S56}/manuscript_tables_v5/tables.json'
T5FILL = f'{S56}/t5fill_v1_eval/t5fill_eval.json'
ACCOUNTING_V2 = f'{S56}/ms_accounting_v2/ms_accounting_v2.json'
PARTC = f'{S56}/degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json'
PARTC_SUPP = f'{S56}/degr_ladder_n5_2x_supplement_v1/degr_ladder_n5_supplement.json'
MSF = {2: f'{S56}/ms_figures_v2', 3: f'{S56}/ms_figures_v3', 4: f'{S56}/ms_figures_v4'}
V8_LOCATION_STATUS = 'provisional — Overleaf 0094530, map not yet confirmed'
# ---- results_v5 (supplement v8 draft 2, task W-v8c; author/Expert decisions on the v8 draft report 9953539c):
# --v8-at 31667b4. The commit is the parameter of the v8 writer; each commit carries its own configuration (output,
# location status, numbering, anchors, S12 layout) and its draft number. Draft 2 adds, over draft 1: Table S12's
# location form (author decision 2, option b: one entry per section, its text and tables merged; appendix C tables
# grouped with ranges); the credit form of V in Table S16's no-credit pairs and the convention sentence in the S7, S8
# and S16 captions (Planner ruling, agreed by the Expert); the natural wording "twice" / "three times" restored outside
# price levels and the term scan narrowed to price-level phrases; locations at Overleaf 31667b4 (provisional).
V8_OUT_AT = {'0094530': V8_OUT, '31667b4': os.path.join('manuscript_review', 'supplement_v6_build', 'parts',
                                                        'results_v5')}
V8_STATUS_AT = {'0094530': V8_LOCATION_STATUS,
                '31667b4': 'provisional — Overleaf 31667b4, final commit not yet named'}
V8_DRAFT_AT = {'0094530': 1, '31667b4': 2}
V8D2 = False                      # draft 2 or later (set from V8_DRAFT_AT by main)
V8D2_CREDIT_SENTENCE = (r'For evaluations re-optimized without the terminal credit, $\nu$ and $V$ are those of '
                        r'$F = I + Q - C^{\text{Salvage}}$, the convention of the classifier of record.')
# ---- results_v6 (supplement v8 draft 3, task W-v8e; Planner rulings R1-R6 on the draft-2 report): --v8-at 31667b4
# --v8-rev 3. Over draft 2: (R1) record_price_multiplier described only as a record-identifier lookup (no "divided by
# 2"); (R3) table ranges only for three or more consecutive numbers ('Tables~C.1, C.2, C.4, C.5'); (R5) the two V
# columns of S9_aging_selected_plan.csv described by form (credit form = the V printed in Table S15; no-credit form);
# (R6) the class-only statements of 4.6 and 5 located (explicit anchors at 31667b4). Same commit, same location status
# (provisional). Without --v8-rev the run reproduces results_v4 / results_v5 byte for byte.
V8_REV_OUT = {('31667b4', 3): os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'results_v6')}
V8D3 = False                      # draft 3 (set by main from --v8-rev 3)
V8D3_DESC_PRICE = ('record identifier of the flexibility-price level, kept to match each row to its evaluation '
                   'record; the level it denotes is the column price_level (lookup: 1.0 = 0.5x, 1.5 = 0.75x, 2.0 = '
                   '1x, 3.0 = 1.5x; see Conventions)')
V8D3_V_DESC = {
    'V_pair_eur': 'numerical variation V of the comparison with no storage, credit form: nu of F = I + Q - C_Salvage '
                  'for every evaluation, including those re-optimized without the credit (the convention of the '
                  'classifier of record; the V printed in Table S15 and used for every class), EUR',
    'V_pair_without_credit_eur': 'numerical variation V of the same comparison, no-credit form: nu of I + Q for every '
                                 'evaluation (not printed; not used for any class), EUR'}
# ---- results_v7 (supplement v8 draft 4, task W-v8f; Planner rulings on the draft-3 report): --v8-at 31667b4
# --v8-rev 4 = draft 3 plus three further class-only statements located in Table S12 (explicit anchors, each found
# exactly once in its stated section): 4.6 discount-rate sentence -> R5.sel, R8.sel; 5 "every terminal-credit
# convention" -> T1.ii, T1.iii, T1.iv, T1.v; 5 "more than twice its net saving" -> F5.2. Same commit, same location
# status (provisional). Without --v8-rev 4 the run reproduces results_v4 / results_v5 / results_v6 byte for byte.
# The FINAL mode (--v8-final-at <commit> --out DIR, called by gen_supplement.py --v8-final-at): the draft-4
# configuration at any commit of the clone -- the section titles and table labels of the 31667b4 map (heading lines
# recorded, not compared), the 31667b4 anchors (a missing or repeated anchor fails a check, exit 3), the draft-4 S12
# layout, status "final -- Overleaf <commit>" and no "provisional" wording in Table S12 or its column description.
V8_REV_OUT[('31667b4', 4)] = os.path.join('manuscript_review', 'supplement_v6_build', 'parts', 'results_v7')
V8D4 = False                      # draft 4 or final (set by main from --v8-rev 4 / --v8-final-at)
V8_FINAL = False                  # final mode (set by main from --v8-final-at)
V8_FINAL_BASE = '31667b4'         # the configuration the final mode carries to its commit
V8_FINAL_FULL = None              # the full hash of the final commit
# the three statements of draft 4: (section, anchor at 31667b4, [(comparison id, written, options)])
V8D4_LOCS = (
    ('4.6', 'savings also remain positive at the tested discount rates up to 8\\% for which the plan meets the budget',
     [(pid, 'remain positive', {'cmp': 'pos', 'sign': -1}) for pid in ('R5.sel', 'R8.sel')]),
    ('5', 'retained positive savings under every terminal-credit convention examined',
     [(pid, 'positive savings', {'cmp': 'pos', 'sign': -1}) for pid in ('T1.ii', 'T1.iii', 'T1.iv', 'T1.v')]),
    ('5', 'the same fixed investment yielded more than twice its net saving at the base prices',
     [('F5.2', 'more than twice', {'cmp': 'ratio_gt', 'sign': -1, 'ref': 'F4.2', 'k': 2.0})]))
V8D4_WANT = {'R5.sel': ['4.6'], 'R8.sel': ['4.6'], 'T1.ii': ['5'], 'T1.iii': ['5'], 'T1.iv': ['5'], 'T1.v': ['5'],
             'F5.2': ['5']}
# ---- FINAL at Overleaf b5e6550 (task W-v8g; the author named b5e6550 the final commit, 2026-12-13): the anchor
# alternatives of the final commit -- the sentences b5e6550 reworded ("unresolved" -> "undetermined", author's class-word
# edit on the Planner's suggestion), each the class-only location of D20 / D21 (F8, F14) in its section. Applied in the
# final mode at that commit only, over the 31667b4 configuration (NUM_ANCHOR / NUM_WRITTEN); each new anchor must occur
# exactly once at the commit, in its stated section (check v8_final_anchor_alternative). Every other mode is unchanged.
# commit -> {anchor of v8_locs: (anchor at the commit, section, {written of v8_locs: written at the commit})}
V8_FINAL_ALT = {'b5e6550': {
    'leave both the converter rating and the location unresolved':
        ('leave the preferred converter rating and location undetermined', '4.2', {'unresolved': 'undetermined'}),
    'Its converter rating and location remain unresolved among the closest alternatives evaluated':
        ('The preferred converter rating and location remain undetermined among the closest alternatives evaluated',
         '4.6', {'unresolved': 'undetermined'}),
    'Its converter rating and location remained unresolved among the closest alternatives evaluated':
        ('The preferred converter rating and location remained undetermined among the closest alternatives evaluated',
         '5', {'unresolved': 'undetermined'})}}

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
    if V8:      # v8: the paper's names of the arrangements and of the import condition (0094530, Section 3.3)
        desc = dict(desc, arrangement='operating arrangement without shared storage; in the static arrangements and in '
                                      'the second coordinated row, DN active-power imports are nonnegative',
                    Q_eur='discounted operating cost over the 15-year horizon at 2 %, interface settlement excluded '
                          '(EUR); no investment, no terminal credit; single scenario realization, flexibility prices '
                          'at 0.5x')
    write_csv(out, 'S5_coordination_benchmark_starts.csv', cols, v8_arr_rows(rows), prov, desc)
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
    write_csv(out, 'S5_coordination_benchmark_networks.csv', cols2, v8_arr_rows(split_rows), split_prov, desc2)
    BENCH_VALUES.update({'q_coord': (q_coord, p_qc), 'rows': rows, 'split': split_rows, 'q_nrf': (q_nrf, p_qn),
                         'd_nrf': (d_nrf, p_dn), 'curt_c': curt_c})
    # LaTeX
    if V8:
        return v8_s5_latex(rows, split_rows)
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
            if V8:      # v8 (queued item 2): the recorded 'bar' is the largest one-cycle change over the ten cycles
                check(f'v8_s6_bar_is_largest_step::{lvl}:{lab}', 'the recorded value is max |F(k) - F(k-1)| over the '
                      'ten cycles ending at the stopping-rule cycle (search driver bar_at, ten steps)',
                      ex.get('bar_steps_n') == SD.MAPPING_PARAMETERS['bar_window'] == 10 and feq(ex['bar'], r['bar'], 0.0),
                      [ex.get('bar_steps_n'), ex['bar'], r['bar']])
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
        if V8:
            name, cols, rows_w, prov, desc = v8_s6_csv(lvl, cols, rows, prov, desc)
            write_csv(out, name, cols, rows_w, prov, desc)
        else:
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
    if V8:
        return v8_s6_latex(tables)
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
    if V8:      # v8: the completion of the price-level table and the selected plan under the alternative aging settings
        recs += v8_s7_extra_dirs()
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
        if famid == 'aging_sel':          # v8: Part C, the arm label of the Part C record
            a = V8_PARTC_ARM[d]
            aging = {'n5_cycling_only': 'cyc', 'n5_cycling_only_notv': 'cyc', 'n5_no_ageing': 'none'}[a]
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
             'aging': (src(DEGR, '/rows')[1] if famid == 'aging' else src(PARTC, '/rows')[1] if famid == 'aging_sel'
                       else dict(rp, key_path='/ess_ageing_baseline')),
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
               'Pi_eur': None if V8 else r300['priced_residual_pr'], 'A_eur': None, 'G_eur': None, 'settled': 'yes',
               'gates_passed': 'not applied', 'interface_mismatch_max_kW': r300['scenario_mismatch_p_max_mw'] * 1e3,
               'interface_mismatch_rms_kW': r300['scenario_mismatch_p_rms_mw'] * 1e3,
               'interface_mismatch_max_dn_node': int(argmax_dn),
               'shared_ess_slack_max': None, 'closure_slack_max_MWh': None}
        for _k, n in GATE_NAMES:
            row[n] = 'not applied'
        if V8:      # v8 (queued item 1): the reporting diagnostic of the paper (Appendix A.5), not Pi
            row['priced_interface_mismatch_eur'] = r300['priced_residual_pr']
        check(f's7_sp_settled::{lab}', 'scenario-set run settled (restated) and 300 cycles',
              src(ep, '/settled_view/settled_status_restated')[0] == 'settled' and rec['cycles_run'] == 300)
        rp = {'path': os.path.join(d, 'evaluation_record.json'), 'sha256': sha(os.path.join(d, 'evaluation_record.json'))}
        p = {'model': src(ep, '/instance')[1], 'price_multiplier': dict(rp, key_path='/flex_price_multiplier'),
             'aging': dict(rp, key_path='/ess_ageing_baseline'),
             'terminal_credit': dict(rp, key_path='/s56_terminal_value_in_objective'),
             'role': {'formula': 'family of the evaluation directory', 'eval_dir': d}, 'plan': src(ep, '/instance')[1],
             'F_eur': pF, 'I_eur': pI, 'Q_eur': pQ, 'C_salvage_eur': pTV, 'cycles': dict(rp, key_path='/cycles_run'),
             'k_star': pks, 'nu_eur': pS, 'Pi_eur': None if V8 else pk('/priced_residual_pr'), 'settled':
             src(ep, '/settled_view/settled_status_restated')[1],
             'gates_passed': {'formula': 'physical limits not applied to scenario-set evaluations (paper, appendix)'},
             'interface_mismatch_max_kW': dict(pk('/scenario_mismatch_p_max_mw'), formula='MW x 1000'),
             'interface_mismatch_rms_kW': dict(pk('/scenario_mismatch_p_rms_mw'), formula='MW x 1000'),
             'interface_mismatch_max_dn_node': dict(pk('/scenario_mismatch_by_dn'), formula='argmax p_max_mw')}
        for _k, n in GATE_NAMES:
            p[n] = p['gates_passed']
        if V8:
            p['priced_interface_mismatch_eur'] = pk('/priced_residual_pr')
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

    if V8:      # v8: appended after E1-E66, which keep their numbers (completion, then Part C)
        fam_order.update({'complete': 8, 'aging_sel': 9})

    def sortkey(i):
        r = rows[i]
        famid, price, label, aging, credit, init = r['_key']
        if V8 and famid in ('complete', 'aging_sel'):
            return (2, fam_order[famid], price, {'x0': 0, UNIT: 1, SEL: 2, P125: 3, N9: 4}.get(label, 5), label,
                    {'cc': 0, 'none': 1, 'cyc': 2}[aging], not credit)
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
    if V8:
        n_add = v8_s7_counts(rows)
        n_ev -= n_add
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
    if V8:
        cols, desc = v8_s7_columns(rows, prov, cols, desc)
    S7_PENDING.update({'cols': cols, 'prov': prov, 'desc': desc})
    S7_ROWS.extend(rows)
    return rows


S7_PENDING = {}
PAPER_TABLE = {'T1': 'price-level table', 'T2': 'selected-plan table', 'T3': 'aging table',
               'T4': 'scenario-set table', 'T6': 'discount-rate table'}


def write_s7_csv(out, compared):
    rows, prov = S7_ROWS, S7_PENDING['prov']
    if V8:      # v8: the completion cells of tables v5 and the Part C record also place evaluations in the paper
        compared = compared + v8_s7_paper_cells()
    tables_name = dict(PAPER_TABLE, **(V8_PAPER_TABLE if V8 else {}))
    used = {}
    for c in compared:
        used.setdefault(c['row'], set()).add(tables_name[c['cell'].split('.')[0]])
    for r, p in zip(rows, prov):
        r['in_paper_tables'] = '; '.join(sorted(used.get(r['row'], ()))) or 'none'
        p['in_paper_tables'] = {'formula': 'tables of the paper whose cells (tables v4) equal this row',
                                'path': TABLES_V4, 'sha256': sha(TABLES_V4),
                                'cells': sorted(c['cell'] for c in compared if c['row'] == r['row'])}
        if V8:
            p['in_paper_tables']['v8_sources'] = {'tables_v5': {'path': TABLES_V5, 'sha256': sha(TABLES_V5)},
                                                  'part_c': {'path': PARTC, 'sha256': sha(PARTC)}}
    k = S7_PENDING['cols'].index('plan') + 1          # after 'plan' (= 7 in the v6 / v7 column order)
    cols = S7_PENDING['cols'][:k] + ['in_paper_tables'] + S7_PENDING['cols'][k:]
    desc = dict(S7_PENDING['desc'], in_paper_tables='tables of the paper that use this evaluation (none: supporting '
                                                    'evaluation only)')
    if V8:
        desc['in_paper_tables'] = desc['in_paper_tables'] + '; ' + V8_PAPER_TABLE_NOTE
    write_csv(out, 'S7_evaluation_record.csv', cols, rows, prov, desc)
    n_used = sum(1 for r in rows if r['in_paper_tables'] != 'none')
    S7_PENDING['n_used'] = {'expected_profile': sum(1 for r in rows if r['in_paper_tables'] != 'none'
                                                    and r['model'] == 'Expected-profile'),
                            'scenario_set': sum(1 for r in rows if r['in_paper_tables'] != 'none'
                                                and r['model'] == 'Scenario set'), 'total': n_used}


S7_ROWS = []


def s7_pi(r):
    """the value recorded as priced_residual_pr at cycle 300 of a scenario-set row: Pi_eur in v6 / v7; at V8 the
    column is the priced interface active-power mismatch (a reporting diagnostic, Appendix A.5), Pi is n.c."""
    return r['priced_interface_mismatch_eur'] if V8 else r['Pi_eur']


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
    tab_prefix = None             # v8: tables of an appendix numbered after \setcounter{table}{0} (none at 6ecb61b)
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
        if appendix and s == r'\setcounter{table}{0}':
            n_tab, tab_prefix = 0, chr(64 + sec)
        if re.match(r'\\begin\{table\*?\}', s):
            n_tab += 1
            table = f'{tab_prefix}.{n_tab}' if tab_prefix else n_tab
            tables[table] = {'line': i, 'section': cur, 'label': None}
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
    if V8_FINAL:    # final mode: the titles of the map; the heading lines of the final commit are recorded, not compared
        got_t = {k: v and v[0] for k, v in got_secs.items()}
        exp_t = {k: v[0] for k, v in exp['sections'].items()}
        check(f'num_sections@{NUM_HEAD}', 'section numbers derived from main.tex = the author\'s mapping (title of '
              'each heading; lines recorded)', got_t == exp_t, {k: [got_t[k], exp_t[k]] for k in got_t
                                                                if got_t[k] != exp_t[k]})
    else:
        check(f'num_sections@{NUM_HEAD}', 'section numbers derived from main.tex = the author\'s mapping (title and '
              'line of each heading)', got_secs == exp['sections'], {k: [got_secs[k], exp['sections'][k]]
                                                                     for k in got_secs
                                                                     if got_secs[k] != exp['sections'][k]})
    got_tabs = {k: (v['label'], v['section']) for k, v in tables.items()}
    check(f'num_tables@{NUM_HEAD}', 'table numbers derived from main.tex (table environments in source order) = the '
          'author\'s mapping (label and section of each table), no other table', got_tabs == exp['tables'],
          [got_tabs, exp['tables']] if all(isinstance(k, int) for k in got_tabs) else    # v8: 'C.1' with 1
          [{str(k): v for k, v in got_tabs.items()}, {str(k): v for k, v in exp['tables'].items()}])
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
        dpi = abs(s7_pi(a) - s7_pi(b))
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
    pis = {k: s7_pi(r) for k, r in (('x0', sx), ('sel', ss), ('unit', su))}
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
#  v8 (results_v4: supplement v8 draft at Overleaf 0094530). Reached only with --v8-at; the default and the
#  --numbered-locations-at paths never call anything below.
# ======================================================================================================================
V8_ARR = {'Price-taker NRF': 'Independent DSO dispatch', 'Passive NRF': 'Passive DN operation',
          'Coordinated, no DN-to-TN active power flow': 'Coordinated, nonnegative DN imports'}
V8_PARTC_ARM = {}                 # Part C evaluation directory -> arm label of the Part C record
V8_PAPER_TABLE = {'T3': 'aging table (reference unit)', 'PC': 'aging table (selected plan)'}
V8_PAPER_TABLE_NOTE = ('the four evaluations completing the price-level table and the three evaluations of the '
                       'selected plan under the alternative aging settings are placed by their record values')
V8_DROP = {     # v7 comparisons no longer reported at V8: id -> the v7 anchor that is absent at V8
    'B1c': '& 90\\,896.6 (13.9)', 'B4c': '& 241\\,176.2 (36.9)', 'B7': '& 744\\,770.3', 'B8': '& 895\\,049.9',
    'F7.1': 'misses the observed reductions of the node~5 plans at three times by more than 200',
    'F7.2': 'misses the observed reductions of the node~5 plans at three times by more than 200',
    'G6': 'so the other two settings cycle 44', 'G7': 'so the other two settings cycle 44'}
V8_CLASS_TXT = {'indistinguishable': 'not significant (indistinguishable)', 'unresolved': 'not significant (unresolved)',
                'improvement': 'improvement', 'worse': 'worse', 'resolved': 'resolved',
                'not established (fixed operation)': 'not established (fixed operation)', 'n/a': 'not classified'}
NUM_EXPECTED['0094530'] = {
    'sections': {'1': ('Introduction', 358), '2.3': ('Solution and Evaluation Procedure', 990),
                 '3.3': ('Experimental Design and Evaluation', 1224), '4': ('Results', 1260),
                 '4.1': ('Coordinated Operation Without Storage', 1272), '4.2': ('Shared ESS Investment Plan', 1314),
                 '4.3': ('Effect of Battery Degradation', 1394), '4.4': ('Sensitivity Analysis', 1470),
                 '4.5': ('Computational Performance', 1541), '4.6': ('Discussion', 1556),
                 '4.7': ('Scope and Limitations', 1572), '5': ('Conclusions', 1604),
                 'A.5': ('Numerical Acceptance and Comparison Criteria', 2048),
                 'B.1': ('Planning-Search Settings', 2186), 'B.2': ('Numerical Record', 2209),
                 'C': ('Detailed Sensitivity Results', 2223)},
    'tables': {1: ('tab:res_capacity_summary', '3.1'), 2: ('tab:investment_cost', '3.2'),
               3: ('tab:ageing_calibrations', '3.2'), 4: ('tab:res_benchmark', '4.1'),
               5: ('tab:res_selected_plan', '4.2'), 6: ('tab:res_ageing', '4.3'),
               7: ('tab:res_sensitivity_summary', '4.4'), 'C.1': ('tab:res_value_ladder', 'C'),
               'C.2': ('tab:res_stochastic', 'C'), 'C.3': ('tab:res_tv_conventions', 'C'),
               'C.4': ('tab:res_discount_rate', 'C'), 'C.5': ('tab:res_ageing_reference', 'C')}}
NUM_ANCHOR['0094530'] = {}
NUM_WRITTEN['0094530'] = {}
# Table S12 at V8, measured with supp7_measure_s12.py (sweep: supplement_v8_evidence/): the v7 rule (each column at its
# smallest width holding every row in at most three lines with no word wider than the column; then the largest equal
# side margin whose text width holds the table). Comparison 7.48 and V or terms 1.91 cm as in v7; Class 2.29 cm, the
# width of '(indistinguishable)' at \scriptsize (65.04 pt; 2.28 cm leaves it 0.16 pt overfull when not hyphenated);
# Where 3.10 cm: at 0094530 no width that fits the page holds every row in three lines (D1 needs 5.25 cm), and from
# 3.10 cm only D1 exceeds three lines (5 lines). The No. column is wider than in v7 (D100). Largest side margin that
# holds the 522.85 pt table: 1.31 cm (522.96 pt; 1.32 cm: 522.39 pt).
S12_LAYOUT['0094530'] = ((r'\newgeometry{left=1.31cm,right=1.31cm,top=1in,bottom=1in}',), (r'\restoregeometry',))
S12_COLSPEC['0094530'] = (r'{\scriptsize\setlength{\tabcolsep}{2pt}',
                          r'\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{7.48cm}r>{\raggedright'
                          r'\arraybackslash}p{1.91cm}>{\raggedright\arraybackslash}p{2.29cm}>{\raggedright'
                          r'\arraybackslash}p{3.10cm}@{}}')
# ---- draft 2 at Overleaf 31667b4 (provisional; the Expert compiled a71ec3e, whose numbering equals the 0094530 map,
# and 31667b4 is its successor with the author's edits at l. 1523 and l. 1556): the same section titles and table
# labels as at 0094530 (checked: v8_numbering_identical_to_0094530), headings at the lines of 31667b4
NUM_EXPECTED['31667b4'] = {
    'sections': {'1': ('Introduction', 358), '2.3': ('Solution and Evaluation Procedure', 990),
                 '3.3': ('Experimental Design and Evaluation', 1224), '4': ('Results', 1263),
                 '4.1': ('Coordinated Operation Without Storage', 1275), '4.2': ('Shared ESS Investment Plan', 1317),
                 '4.3': ('Effect of Battery Degradation', 1397), '4.4': ('Sensitivity Analysis', 1475),
                 '4.5': ('Computational Performance', 1546), '4.6': ('Discussion', 1561),
                 '4.7': ('Scope and Limitations', 1583), '5': ('Conclusions', 1615),
                 'A.5': ('Numerical Acceptance and Comparison Criteria', 2065),
                 'B.1': ('Planning-Search Settings', 2203), 'B.2': ('Numerical Record', 2226),
                 'C': ('Detailed Sensitivity Results', 2242)},
    'tables': dict(NUM_EXPECTED['0094530']['tables'])}
# anchors of 0094530 whose sentence 31667b4 rewrote (Sections 4.3, 4.6, 5 and Appendix C); each new anchor is located
# exactly once at 31667b4 and its line holds every value the old anchor carried (checked as written by num_locate)
NUM_ANCHOR['31667b4'] = {
    'The operating savings of the selected plan are 1\\,268.0': 'Operating savings decline from 1\\,268.0',
    'Cycling aging thus reduces them by 7': 'cycling alone reduces these savings by 7',
    'without terminal credit, it falls from 323.3': 'Without terminal credit, the net saving falls from 323.3',
    'With the credit included, the net saving would be 362.8': 'The corresponding net savings with credit are 182.4',
    'in that case, cycling and calendar aging reduce the operating savings by 21': 'Its operating savings are 21',
    'since 62': '62\\% of the avoided flexibility cost occurs outside the host ADN',
    'reduce the operating savings of the selected plan by 15':
        'cycling and calendar aging reduce operating savings by 15',
    'with a net saving of 182.4': 'It saved 182.4',
    'Under the scenario set, the net saving was 163.0':
        'Under the scenario set with common storage schedules, the net saving was 163.0',
    'the reduction in operating savings was 21': 'recorded a 21',
    'coordinated operation reduced operating costs by 12.2': 'coordination reduced operating costs by 12.2',
    'its operating savings are 339.8': 'Cycling alone reduces operating savings by 10',
    'its net saving falls from 111.8': 'with net savings falling from 111.8',
    'the SoH of the unit is 0.878': 'SoH falls to 0.878'}
NUM_WRITTEN['31667b4'] = {}
# Table S12 at 31667b4 (draft 2, the location form of author decision 2), measured with supp7_measure_s12.py
# (sweep: supplement_v8_draft2_evidence/supp8d2_s12_width_sweep.py): the v7 rule as in draft 1 -- Comparison 7.48
# (its smallest width holding every row in three lines, unchanged), V or terms 1.91 and Class 2.29 cm as in draft 1
# (content unchanged; 2.29 cm holds '(indistinguishable)' unhyphenated, 2.28 cm does not); Where 3.23 cm, the smallest
# width (0.01 cm steps) at which every row measures at most three lines with no word wider than the column (3.22 cm:
# D1 four lines). Largest equal side margin (0.01 cm steps, at most v7's 1.49 cm) whose text width holds the
# 526.55 pt table: 1.24 cm (526.94 pt; 1.25 cm: 526.38 pt, overfull).
S12_LAYOUT['31667b4'] = ((r'\newgeometry{left=1.24cm,right=1.24cm,top=1in,bottom=1in}',), (r'\restoregeometry',))
S12_COLSPEC['31667b4'] = (r'{\scriptsize\setlength{\tabcolsep}{2pt}',
                          r'\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{7.48cm}r>{\raggedright'
                          r'\arraybackslash}p{1.91cm}>{\raggedright\arraybackslash}p{2.29cm}>{\raggedright'
                          r'\arraybackslash}p{3.23cm}@{}}')


def v8_base():
    """the base-level multiplier: the flexibility-price multiplier of the frozen phase specification of the search at
    the base prices (settled and exit entries), equal to the multiplier recorded by the selected plan's evaluation."""
    if not V8_BASE:
        m, p = src(V8_PHASE_SPEC, V8_MULT_KEY)
        m2, p2 = src(V8_PHASE_SPEC, V8_MULT_KEY.replace('/settled/', '/exit/'))
        bdir = J(PARTC)['rows']['baseline']['eval_dir']
        m3, p3 = src(os.path.join(bdir, 'evaluation_record.json'), '/flex_price_multiplier')
        check('v8_base_multiplier', 'base-level multiplier: settled and exit entries of the phase specification agree '
              'and equal the multiplier recorded by the selected plan\'s evaluation', float(m) == float(m2) == float(m3)
              and float(m) > 0, [m, m2, m3])
        V8_BASE.update({'m': float(m), 'prov': {'settled': p, 'exit': p2, 'selected_plan_record': p3}})
    return V8_BASE['m']


def lv(m):
    """paper label of a record multiplier: m / base, e.g. 2.0 -> '1x'."""
    return f'{num(float(m) / v8_base())}x'


def lv_tex(m):
    return f'{num(float(m) / v8_base())}$\\times$'


def lv_prov(col='price_level'):
    return {'formula': f'{col} = record multiplier / base-level multiplier, written as <value>x',
            'base_level_multiplier': V8_BASE['prov']}


V8_RX_LEVEL = re.compile(r'(?<![\w.])(1\.5|1|2|3)x\b')


def v8_relabel(s):
    """plain comparison / model text at V8: price levels as the paper's labels, the paper's names of the
    arrangements, no reference to the original submission."""
    if s is None:
        return s
    s = V8_RX_LEVEL.sub(lambda m: lv(float(m.group(1))), s)
    for a, b in (('benchmark (original-submission formulation, draw 0)', 'benchmark (single scenario realization, '
                  + lv(1.0) + ')'),
                 ('scenario set at the data-based prices', 'scenario set at ' + lv(1.0)),
                 ('Price-taker NRF', 'Independent DSO dispatch'), ('price-taker NRF', 'independent DSO dispatch'),
                 ('Passive NRF', 'Passive DN operation'),
                 ('Coordinated with no DN-to-TN flow', 'Coordinated with nonnegative DN imports'),
                 ('the price-taker cost', 'the cost of independent DSO dispatch'),
                 ('price-taker cost', 'cost of independent DSO dispatch')) + (() if V8D2 else (
                 # draft 1 only: reworded for its over-broad term scan; draft 2 restores the natural wording (Planner
                 # ruling on the v8 draft report, agreed by the Expert)
                 ('twice the largest difference', 'two times the largest difference'),
                 ('exceeds three times the larger settling range',
                  'exceeds the larger settling range multiplied by three'))):
        s = s.replace(a, b)
    return s


# ---- S5 ------------------------------------------------------------------------------------------------------------
def v8_arr_rows(rows):
    """identity unless V8; at V8 copies with the paper's arrangement names (the CSV values are unchanged)."""
    if not V8:
        return rows
    return [dict(r, arrangement=V8_ARR.get(r['arrangement'], r['arrangement'])) for r in rows]


def v8_s5_latex(rows, split_rows):
    h = lv_tex(1.0)
    L = [r'\section{Coordination benchmark}', r'\label{sec:supp-benchmark}', '',
         'This section gives the costs behind the comparison of coordinated operation with the two static '
         'arrangements in the results (Coordinated Operation Without Storage). As in the paper, the benchmark was '
         'evaluated without shared storage, for a single realization of the market and operation scenarios, at '
         + h + ' (half the base flexibility prices); its costs are therefore not comparable with those of '
         'Sections~\\ref{sec:supp-screening}--\\ref{sec:supp-pairs}. In both static arrangements, passive DN '
         'operation and independent DSO dispatch, DN active-power imports are nonnegative; each was solved from '
         'three solver starts, and the lowest cost is the one reported in the paper. The coordinated cost is a single '
         'settled coordinated evaluation. Coordinated operation under the same nonnegative import condition is shown '
         'for the statement on its cost.', '',
         r'\begin{table}[htbp]', r'\centering',
         r'\caption{Coordination benchmark: operating cost per solver start. Single scenario realization, ' + h +
         r' (half the base flexibility prices), no shared storage. $Q$: discounted operating cost over the '
         r'15-year horizon at 2\,\%, interface settlement excluded; no investment and no terminal credit. '
         r'Curtailment: nonnegative difference of available and dispatched renewable power, weighted by days and '
         r'years, undiscounted. Nonneg.\ imports: DN active-power imports nonnegative. $^{\ast}$Lowest of the three '
         r'starts (reported in the paper).}',
         r'\label{tab:supp-benchmark-starts}', r'\scriptsize', r'\setlength{\tabcolsep}{2.5pt}',
         r'\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{1.95cm}rrrrr@{}}',
         r'\toprule',
         r'Arrangement & Start & $Q$ (k\euro{}) & \shortstack{$Q$ less lowest\\start (k\euro{})} & '
         r'\shortstack{Increase over\\coordinated (k\euro{})} & (\%) & \shortstack{Curtailment\\(GWh)} \\',
         r'\midrule']
    for r in v8_arr_rows(rows):
        start = {'settled coordinated evaluation': f"settled, cycle {r['coordination_cycles']}",
                 'cold start (initial point of the model)': 'cold',
                 'warm start (coordinated solution)': 'warm (coordinated)',
                 'perturbed warm start (5 %, fixed seed)': 'perturbed warm'}[r['solver_start']]
        mark = r'$^{\ast}$' if r['lowest_of_starts'] == 'yes' else ''
        arr = {'Coordinated, nonnegative DN imports': 'Coordinated, nonneg.\\ imports'}.get(r['arrangement'],
                                                                                           esc(r['arrangement']))
        L.append(' & '.join([arr, esc(start) + mark, fmt(r['Q_eur'], 1, scale=1e3),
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
    for r in v8_arr_rows(split_rows):
        L.append(' & '.join([esc(r['arrangement']), fmt(r['TN_operating_cost_eur'], 1, scale=1e3),
                             fmt(r['DN_operating_cost_eur'], 1, scale=1e3), fmt(r['Q_eur'], 1, scale=1e3),
                             fmt(r.get('TN_share_of_increase_pct'), 1), fmt(r.get('DN_share_of_increase_pct'), 1)])
                 + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(L) + '\n'


# ---- S6 ------------------------------------------------------------------------------------------------------------
V8_S6_NAME = {1.0: 'S6_screening_half_base_prices.csv', 2.0: 'S6_screening_base_prices.csv'}
V8_RENAME = {'price_multiplier': 'record_price_multiplier', 'nu_exit_eur': 'largest_step_exit_eur'}
V8_DESC_PRICE = ('record identifier of the flexibility-price level: the multiplier applied to the flexibility-price '
                 'arrays of the case-study files (the paper\'s level, price_level, is this value divided by the '
                 'base-level multiplier 2)')
V8_DESC_LEVEL = 'flexibility-price level as in the paper, a multiple of the base flexibility prices (1x)'


def v8_rename_cols(cols, rows, prov, desc, level_of):
    """rename the record-identifier columns, add price_level after the price column; values are not changed."""
    cols2 = []
    for c in cols:
        cols2.append(V8_RENAME.get(c, c))
        if c == 'price_multiplier':
            cols2.append('price_level')
    rows2 = []
    for r in rows:
        r2 = {V8_RENAME.get(k, k): v for k, v in r.items()}
        r2['price_level'] = level_of(r)
        rows2.append(r2)
    prov2 = []
    for p in prov:
        p2 = {V8_RENAME.get(k, k): v for k, v in p.items()}
        p2['price_level'] = lv_prov()
        prov2.append(p2)
    desc2 = {V8_RENAME.get(k, k): v for k, v in desc.items()}
    desc2['record_price_multiplier'] = V8_DESC_PRICE
    desc2['price_level'] = V8_DESC_LEVEL
    return cols2, rows2, prov2, desc2


def v8_s6_csv(lvl, cols, rows, prov, desc):
    cols2, rows2, prov2, desc2 = v8_rename_cols(cols, rows, prov, desc, lambda r: lv(lvl))
    desc2.update({
        'largest_step_exit_eur': 'largest absolute one-cycle change of F over the ten cycles ending at the '
                                 'stopping-rule cycle (EUR)',
        'error_allowance_eur': 'allowance used: the larger of eps_F = 17,494.05 EUR and the sum of the two largest '
                               'one-cycle changes (plan and plan without storage), EUR',
        'class': 'class at the stopping-rule depth against the plan without storage: worse if dF >= R + allowance, '
                 'candidate if dF <= -R + allowance, unresolved otherwise (R = 10,000 EUR)',
        'class_with_epsF_only': 'the same rule with the allowance eps_F alone'})
    return V8_S6_NAME[lvl], cols2, rows2, prov2, desc2


def v8_s6_latex(tables):
    h, b = lv_tex(1.0), lv_tex(2.0)
    L = [r'\section{Screening results}', r'\label{sec:supp-screening}', '',
         'Cost differences in this section are $\\Delta F = F(\\boldsymbol{x}) - F(\\boldsymbol{0})$; the net saving '
         'of the paper, $F(\\boldsymbol{0}) - F(\\boldsymbol{x})$, is its negative.', '',
         'The screening stage of the planning search (Planning-Search Settings, in the appendix of the paper) '
         'evaluates 18 plans at each price level: a 0.25~MVA unit with 0.5 and 1~MWh at every candidate node '
         '(5, 7, 9) and installation year (2025, 2030, 2035). It then evaluates four larger units (the ladder): '
         '0.5 and 1~MVA at nodes~5 and~9 in 2030, the two node--year combinations with the lowest screened costs, '
         'with 2 and 4~MWh at the base flexibility prices (' + b + ') and 1 and 2~MWh at half these prices (' + h +
         '). Each table therefore has 22 rows, plus the plan without storage as reference. All values are at the '
         'stopping-rule (exit) depth; they are used only to classify plans and to select the starting candidates, '
         'never as reported costs. At the base prices the plan without storage and the reference investment were '
         'taken from the stopping-rule view of their settled pilot evaluations. One screened plan at the base '
         'prices, 0.25~MVA/0.5~MWh at node~9 in 2025, was recorded while the search ran as not having met the '
         'stopping rule, because recovered local solves were then not fully accounted for; with that accounting '
         'corrected it meets the rule and is unresolved, and the table gives the corrected class. The correction '
         'changes no other row and no selection of the search.', '',
         'The class is the one recorded by the search: worse if $\\Delta F \\ge R + \\bar{\\varepsilon}$, candidate '
         'if $\\Delta F \\le -R + \\bar{\\varepsilon}$, unresolved otherwise, with $R = 10$~k\\euro{} and the '
         'allowance $\\bar{\\varepsilon}$ the larger of $\\varepsilon^{\\text{F}} = 17.49$~k\\euro{} and the sum of '
         'the two evaluations\' largest absolute one-cycle changes $\\delta$ of $F$ over the ten cycles ending at '
         'the stopping-rule cycle. The CSV files also give the class with $\\bar{\\varepsilon} = '
         '\\varepsilon^{\\text{F}}$ alone.', '']
    for lvl in (1.0, 2.0):
        rows = tables[lvl]
        which = (f'half the base flexibility prices ({h})' if lvl == 1.0 else
                 f'the base flexibility prices ({b})')
        lab = 'tab:supp-screening-half-base' if lvl == 1.0 else 'tab:supp-screening-base'
        L += [r'\begin{table}[htbp]', r'\centering',
              r'\caption{Screening results at ' + which + r', expected-profile evaluations at the stopping-rule '
              r'depth. $F = I + Q - C^{\text{Salvage}}$, \euro{} of total discounted planning cost (2\,\%); '
              r'$\Delta F = F(\boldsymbol{x}) - F(\boldsymbol{0})$; $\delta$: largest absolute one-cycle change of $F$ '
              r'over the ten cycles ending at the stopping-rule cycle; $R = 10\,000$~\euro{}. '
              r'Cycle: cycle at which the residual-based stopping rule was met.}',
              r'\label{' + lab + '}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
              r'\begin{tabular}{@{}rrrrrrrlr@{}}', r'\toprule',
              r'Node & Year & MVA/MWh & $I$ (k\euro{}) & $F$ (k\euro{}) & $\Delta F$ (k\euro{}) & '
              r'$\delta$ (k\euro{}) & Class & Cycle \\', r'\midrule']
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


# ---- S7 ------------------------------------------------------------------------------------------------------------
def v8_s7_extra_dirs():
    """the four evaluations completing the price-level table (t5fill record) and the three Part C evaluations."""
    out = []
    t5 = J(T5FILL)
    for root in ('A', 'B'):
        for lab in sorted(t5['roots'][root]['plans']):
            d, _p = src(T5FILL, f'/roots/{root}/plans/{lab}/eval_dir')
            out.append(('complete', 'Expected-profile', 'completion of the price-level table', d))
    pc = J(PARTC)['rows']
    for arm in ('n5_no_ageing', 'n5_cycling_only', 'n5_cycling_only_notv'):
        d = pc[arm]['eval_dir']
        V8_PARTC_ARM[d] = arm
        out.append(('aging_sel', 'Expected-profile', 'selected plan under an alternative aging setting', d))
    check('v8_s7_extra_dirs', 'four completion evaluations and three Part C evaluations, every directory present',
          len(out) == 7 and sum(1 for o in out if o[0] == 'complete') == 4 and all(os.path.isdir(o[3]) for o in out),
          [o[3] for o in out])
    return out


def v8_s7_counts(rows):
    add = [r for r in rows if r['_key'][0] in ('complete', 'aging_sel')]
    lab_ok = all(r['_label'] == SEL for r in add if r['_key'][0] == 'aging_sel')
    check('v8_s7_counts', 'the record adds 4 completion and 3 Part C expected-profile evaluations, after E1-E66 '
          '(which keep their numbers); the Part C evaluations are of the selected plan',
          len(add) == 7 and all(r['model'] == 'Expected-profile' for r in add) and lab_ok and
          [r['row'] for r in rows[-7:]] == [r['row'] for r in add] and rows[-8]['row'] == 'E66',
          [(r['row'], r['_key'][0], r['_label']) for r in add])
    return len(add)


def v8_s7_columns(rows, prov, cols, desc):
    for r, p in zip(rows, prov):
        r['record_price_multiplier'] = r['price_multiplier']
        r['price_level'] = lv(r['price_multiplier'])
        p['record_price_multiplier'] = p['price_multiplier']
        p['price_level'] = lv_prov()
    cols2 = []
    for c in cols:
        if c == 'price_multiplier':
            cols2 += ['record_price_multiplier', 'price_level']
        elif c == 'Pi_eur':
            cols2 += ['Pi_eur', 'priced_interface_mismatch_eur']
        else:
            cols2.append(c)
    d = {k: v for k, v in desc.items() if k != 'price_multiplier'}
    d.update({'record_price_multiplier': V8_DESC_PRICE, 'price_level': V8_DESC_LEVEL,
              'model': 'expected-profile evaluation or evaluation under the full scenario set (scenario-set '
                       'evaluation)',
              'Pi_eur': 'priced consensus residual Pi (EUR); not computed for the scenario-set evaluations',
              'priced_interface_mismatch_eur': 'scenario-set evaluations only: the interface active-power mismatch '
                                               'valued at the scenario energy price plus the TSO-side dual variable '
                                               'of the active-power deviation channel, at cycle 300 (EUR); a '
                                               'reporting diagnostic, differs from Pi and is not used in acceptance '
                                               'checks',
              'role': 'why the evaluation was run'})
    return cols2, d


def v8_s7_paper_cells():
    """cells of the paper's tables that the added evaluations supply, checked against the S7 rows."""
    out = []
    c5 = J(TABLES_V5)['cells']
    for price, lab in ((1.0, SEL), (1.0, P125), (1.0, N9), (2.0, N9)):
        r = find_row(price=price, label=lab, fam='complete')
        cid = f'T1.F.{price}.{lab}'
        ok = feq(c5[cid]['value'], r['F_eur'], 1e-6)
        check(f'v8_v5_cell::{cid}', 'tables v5 cell = the evaluation record (S7)', ok, [c5[cid]['value'], r['F_eur']])
        out.append({'cell': cid, 'v4': c5[cid]['value'], 'record': r['F_eur'], 'row': r['row'], 'ok': ok})
    r = find_row(price=2.0, label=N9, fam='complete')
    ok = feq(c5['T2.F.n9_y2030_p1_e4']['value'], r['F_eur'], 1e-6)
    check('v8_v5_cell::T2.F.n9_y2030_p1_e4', 'tables v5 cell = the evaluation record (S7)', ok)
    out.append({'cell': 'T2.F.n9_y2030_p1_e4', 'v4': c5['T2.F.n9_y2030_p1_e4']['value'], 'record': r['F_eur'],
                'row': r['row'], 'ok': ok})
    pc = J(PARTC)
    by_dir = {r['_dir']: r for r in S7_ROWS}
    for i, t in enumerate(pc['table']):
        d = pc['rows'][t['row']]['eval_dir']
        r = by_dir.get(d)
        if r is None:
            check(f'v8_partc_row::{t["row"]}', 'every Part C table row is an evaluation of the record', False, d)
            continue
        val = t['F'] if t['tv_in_objective'] else t['F_noTV']
        ok = feq(val, r['F_eur'], 1e-6)
        check(f'v8_partc_cell::{t["row"]}', 'Part C record F (F = I + Q without credit) = the evaluation record (S7)',
              ok, [val, r['F_eur'], r['row']])
        out.append({'cell': f'PC.F.{t["row"]}', 'v4': val, 'record': r['F_eur'], 'row': r['row'], 'ok': ok})
    return out


def v8_s7_latex(rows):
    v8_base()
    groups = []
    for r in rows:
        famid = r['_key'][0]
        if r['model'] == 'Scenario set':
            g = f'Scenario-set evaluations, {lv_tex(2.0)}'
        else:
            pr = lv_tex(r['_key'][1])
            g = {'search1': f'Expected-profile, {pr}, planning search: start pool',
                 'confirm1': f'Expected-profile, {pr}, the five neighbors closest to an improvement, re-evaluated',
                 'ladder': f'Expected-profile, {pr}, price-level evaluations',
                 'pilot': f'Expected-profile, {pr}, error-allowance pilot (initial penalties $\\times$1, '
                          f'$\\times$0.5, $\\times$2)',
                 'aging': f'Expected-profile, {pr}, reference investment under the alternative aging settings',
                 'search2': f'Expected-profile, {pr}, planning search: ' + latex_plain(r['role']),
                 'nocredit': f'Expected-profile, {pr}, re-optimized without the terminal credit',
                 'complete': f'Expected-profile, {pr}, completion of the price-level table',
                 'aging_sel': f'Expected-profile, {pr}, selected plan under the alternative aging settings'}[famid]
        groups.append(g)
    main_rows = [r for r in rows if r['_key'][0] not in ('complete', 'aging_sel')]
    comp = [r['row'] for r in rows if r['_key'][0] == 'complete']
    agsel = [r['row'] for r in rows if r['_key'][0] == 'aging_sel']
    n_ev = sum(1 for r in main_rows if r['model'] == 'Expected-profile')
    n_sp = sum(1 for r in main_rows if r['model'] == 'Scenario set')
    n_exit = len(S6_INFO['tables'][1.0]) + len(S6_INFO['tables'][2.0]) - 2
    check('v8_s7_text_counts', 'counts stated in the S7 text: settled expected-profile + scenario-set + stopping-rule '
          'evaluations of the main campaign = 110 (the count of the paper, Computational Performance); 4 completion '
          'and 3 Part C evaluations', (n_ev, n_sp, n_ev + n_sp + n_exit, len(comp), len(agsel)) ==
          (63, 3, 110, 4, 3), [n_ev, n_sp, n_exit, len(comp), len(agsel)])
    head_cost = (r'No. & Plan & Setting & $F$ (k\euro{}) & $I$ (k\euro{}) & $Q$ (k\euro{}) & '
                 r'$C^{\text{Salvage}}$ (k\euro{}) \\')
    L = [r'\section{Evaluation record}', r'\label{sec:supp-record}', '',
         'Cost differences derived from this record in Sections~\\ref{sec:supp-pairs} and~\\ref{sec:supp-selected-plan} are '
         '$\\Delta F = F(\\boldsymbol{x}) - F(\\boldsymbol{x}^{\\prime})$; against no storage, the net saving of the '
         'paper, $F(\\boldsymbol{0}) - F(\\boldsymbol{x})$, is the negative of $\\Delta F$.', '',
         f'This section lists every evaluation continued to 300 coordination cycles with the stopping rule disabled '
         f'that underlies the results of the paper. The main campaign comprises {n_ev} expected-profile evaluations '
         f'and the {n_sp} scenario-set evaluations listed here and the {n_exit} stopping-rule (exit) evaluations of '
         f'the screening stage (Section~\\ref{{sec:supp-screening}}): {n_ev + n_sp + n_exit} evaluations, as stated '
         f'in the paper (Computational Performance). Rows {comp[0]}--{comp[-1]} are the four further evaluations '
         f'that complete the price-level table of the paper, and rows {agsel[0]}--{agsel[-1]} the three evaluations '
         f'of the selected plan under the alternative aging settings (Section~\\ref{{sec:supp-selected-plan}}). '
         'Table~\\ref{tab:supp-record-costs} gives the costs and Table~\\ref{tab:supp-record-terms} the numerical '
         'acceptance terms of each evaluation; Table~\\ref{tab:supp-record-scenario} gives the interface terms '
         'of the scenario-set evaluations. Rows are numbered E1, E2, \\dots; the pairwise comparisons of '
         'Section~\\ref{sec:supp-pairs} refer to these numbers.', '',
         'A plan is written as cohorts node--year--MVA/MWh joined by +; for example, 5--2030--1/4 is the selected '
         'plan (1~MVA/4~MWh at node~5, installed in 2030) and 7--2025--0.25/1 the reference investment. '
         'Price levels are multiples of the base flexibility prices (1$\\times$). '
         'Setting: aging setting and terminal credit; C\\&C = Cycling and calendar aging, Cyc = Cycling aging '
         'only, None = No aging; ``no credit\'\' = re-optimized without the terminal credit (then $F = I + Q$ and '
         '$C^{\\text{Salvage}}$ is not in the objective).', '',
         r'{\scriptsize\setlength{\tabcolsep}{3pt}',
         r'\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{3.3cm}lrrrr@{}}',
         r'\caption{Evaluation record: costs at cycle 300. $F = I + Q - C^{\text{Salvage}}$, \euro{} of total '
         r'discounted planning cost (2\,\%); $Q$: evaluated expected discounted operating cost, interface settlement '
         r'excluded; $C^{\text{Salvage}}$: terminal credit (convention of record); n.o.: not in the objective. '
         r'$^{\dagger}$Evaluation entering a table of the paper. $R = 10\,000$~\euro{}; '
         r'differences within about 3~k\euro{} of $R$ are reported as not significant.}'
         r'\label{tab:supp-record-costs}\\',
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
            setting += f", $\\times${num({'i1': 1.0, 'i2': 0.5, 'i3': 2.0}[r['_key'][5]])}"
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
          r'evaluation is settled. Scenario-set comparisons use only $\nu$; $\Pi$, $A$ and $G$ were not computed '
          r'(n.c.) and the limits are not applied.' + (' ' + V8D2_CREDIT_SENTENCE if V8D2 else '') + '}'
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
                             'n.c.' if sp else fmt(r['Pi_eur'], 1), 'n.c.' if sp else fmt(r['A_eur'], 1),
                             'n.c.' if sp else fmt(r['G_eur'], 1),
                             'not applied' if sp else r['gates_passed']]) + r' \\')
    L += [r'\end{longtable}}', '']
    sp_rows = [r for r in rows if r['model'] == 'Scenario set']
    L += [r'\begin{table}[htbp]', r'\centering',
          r'\caption{Scenario-set evaluations at the base flexibility prices (' + lv_tex(2.0) + r'): interface terms '
          r'at cycle 300. Largest and root-mean-square TN--DN interface active-power mismatch over all blocks, '
          r'scenarios and hours; DN holding the largest mismatch; priced interface mismatch: the mismatch valued at '
          r'the scenario energy price plus the TSO-side dual variable of the active-power deviation channel, a '
          r'reporting diagnostic that covers only interface active power, differs from $\Pi$ and is not used in '
          r'acceptance checks. The physical limits of the expected-profile evaluations are not applied to these '
          r'evaluations.}', r'\label{tab:supp-record-scenario}', r'\scriptsize',
          r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}rlrrrr@{}}', r'\toprule',
          r'No. & Plan & Largest (kW) & RMS (kW) & DN at node & \shortstack{Priced interface\\mismatch (\euro{})} \\',
          r'\midrule']
    for r in sp_rows:
        L.append(' & '.join([r['row'], plan_text(r['_label'], latex=True), fmt(r['interface_mismatch_max_kW'], 1),
                             fmt(r['interface_mismatch_rms_kW'], 2), str(r['interface_mismatch_max_dn_node']),
                             fmt(r['priced_interface_mismatch_eur'], 1)]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(L) + '\n'


# ---- S8 ------------------------------------------------------------------------------------------------------------
V8_V7_PROV = os.path.join(V7_OUT, 'provenance.json')
MSF3 = {k: os.path.join(MSF[3], f'table_b3_{k}.csv') for k in ('dn_flexibility', 'tn_generation', 'dn_by_network', 'unit')}


def csv_read(path):
    sha(path)
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def csv_cell(path, i, col):
    """value of a record CSV cell (float when numeric) with its provenance."""
    rows = csv_read(path)
    v = rows[i][col]
    try:
        v = float(v)
    except ValueError:
        pass
    return v, {'path': path, 'sha256': sha(path), 'key_path': f'row {i} (0-based, after the header) column {col}'}


def v8_s8_v7_numbering():
    """the v7 D-number of every comparison (order of first appearance at MS_HEAD, as s8_csv_and_latex), checked against
    the committed results_v3 provenance."""
    order = sorted(S8, key=lambda s: (min([l['line'] or 10 ** 6 for l in s['locations']] or [10 ** 6]), s['id']))
    mine = {s['id']: f'D{i}' for i, s in enumerate(order, 1)}
    ref = {r['id']: r['no'] for r in J(V8_V7_PROV)['s8_where_numbered']['rows']}
    check('v8_v7_numbering', 'the D-numbers of v7 are reproduced by this build (results_v3 provenance)', mine == ref,
          sorted(set(mine.items()) ^ set(ref.items()))[:10])
    for s in S8:
        s['v7_no'] = mine[s['id']]


def v8_add(pid, comp, value, unit_written, *, model, price, operands, terms_txt='---', terms=None, cls='n/a',
           prov=None, note=None, kind='cost', rel=None, v5=None, v5_class=None):
    """a comparison reported at V8 only (no location at MS_HEAD); value and class checked against tables v5 where the
    cell exists."""
    if v5 is not None:
        cell = J(TABLES_V5)['cells'][v5]
        check(f'v8_v5_value::{pid}:{v5}', 'S8 value equals the tables v5 cell', feq(cell['value'], value, 1e-6),
              [cell['value'], value])
    if v5_class is not None:
        mc = v4_class_to_ms(J(TABLES_V5)['cells'][v5_class])
        check(f'v8_v5_class::{pid}:{v5_class}', 'S8 class equals the tables v5 class (manuscript terms)', mc == cls,
              [mc, cls])
    S8.append({'id': pid, 'comparison': comp, 'model': model, 'price': price, 'operands': operands, 'value': value,
               'unit_written': unit_written, 'locations': [], 'terms_txt': terms_txt, 'terms': terms or {},
               'class': cls, 'v4_cell': None, 'v4_class_cell': None, 'v5_cell': v5, 'v5_class_cell': v5_class,
               'prov': prov or {}, 'note': note, 'kind': kind, 'v8_new': True})
    if rel is not None:
        S8[-1]['relative_pct'] = rel
    return S8[-1]


# v8_step_class is the historical v8 rule (|difference| >= R + 3 kEUR resolves), retained unchanged for the
# reproducibility of v8 and earlier releases; v9 reporting uses v9_step_class (strict >, author ruling 2026-12-19).
def v8_step_class(d, vp, rows_):
    """same-plan comparisons (aging steps): resolved iff |difference| >= R + 3 kEUR, V <= R/4 and the limits met."""
    limits = all(r['gates_passed'] == f'{len(GATE_NAMES)}/{len(GATE_NAMES)}' for r in rows_)
    if abs(d) >= R + BAND and vp <= R / 4 and limits:
        return 'resolved'
    return 'unresolved' if abs(d) >= R - BAND else 'indistinguishable'


def v9_step_class(d, vp, rows_):
    """v9 reporting of same-plan comparisons (author ruling 2026-12-19, strict boundary): resolved iff
    |difference| > R + 3 kEUR (outside the inclusive reporting margin ||d| - R| <= 3 kEUR of App. A.5), V <= R/4 and the
    limits met; otherwise unresolved if |difference| >= R - 3 kEUR, else indistinguishable. Exactly 13 kEUR stays
    unresolved."""
    limits = all(r['gates_passed'] == f'{len(GATE_NAMES)}/{len(GATE_NAMES)}' for r in rows_)
    if abs(d) > R + BAND and vp <= R / 4 and limits:
        return 'resolved'
    return 'unresolved' if abs(d) >= R - BAND else 'indistinguishable'


def v8_s8_add():
    e = find_row
    t5 = J(T5FILL)
    tc = {c['id']: (i, c) for i, c in enumerate(t5['comparisons'])}
    rep = {'worse': 'worse', 'improver': 'improvement', 'unresolved': 'unresolved'}
    x1 = e(price=1.0, label=X0)
    x2 = e(price=2.0, label=X0, fam='pilot')
    s2 = e(price=2.0, label=SEL)
    p2 = e(price=2.0, label=P125)
    check('v8_t5_comparators', 'the comparators of the completion record are the S7 rows used here',
          x1['_dir'] == t5['comparators']['x0_1.0']['eval_dir'] and x2['_dir'] == t5['comparators']['x0_2.0']['eval_dir']
          and s2['_dir'] == t5['comparators']['n5_p1_2.0']['eval_dir'], [x1['_dir'], x2['_dir'], s2['_dir']])
    # ---- completion of the price-level table: the comparisons the paper reports
    for pid, price, lab, ref, cid, v5 in (
            ('F0.1', 1.0, SEL, x1, 'A.n5_p1-x0', 'T1.dF.1.0.n5_y2030_p1_e4'),
            ('F0.2', 1.0, P125, x1, 'A.n5_p1.25-x0', 'T1.dF.1.0.n5_y2030_p1.25_e4'),
            ('F0.3', 1.0, N9, x1, 'A.n9-x0', 'T1.dF.1.0.n9_y2030_p1_e4'),
            ('F4.4', 2.0, N9, x2, 'B.n9-x0', 'T1.dF.2.0.n9_y2030_p1_e4'),
            ('F14', 2.0, N9, s2, 'B.n9-n5_p1', 'T1.n.2.0.n9_minus_p1')):
        xr = e(price=price, label=lab, fam='complete')
        dF, c = ev_pair(xr, ref)
        i, rc = tc[cid]
        check(f'v8_t5_pair::{pid}', 'dF, V and class = the committed completion evaluation',
              feq(dF, rc['dF'], 1e-6) and feq(c['V_pair'], rc['V_pair'], 1e-6) and rep[rc['report_class']] == c['class'],
              [dF, rc['dF'], c['V_pair'], rc['V_pair'], rc['report_class'], c['class']])
        tt, tm = terms_ev(c)
        cls_cell = v5 + '.class' if v5.startswith('T1.n.') else v5.replace('.dF.', '.class.')
        what = ('no storage' if ref is not s2 else 'selected plan')
        v8_add(pid, f'{plan_words(lab)} - {what}, {PRICE_TXT[price]}', dF, 'keur', model='expected-profile',
               price=price, operands=f"{xr['row']} - {ref['row']}", terms_txt=tt, terms=tm, cls=c['class'],
               prov={'value': {'formula': 'F(x) - F(y)', 'rows': [xr['row'], ref['row']]},
                     'committed': src(T5FILL, f'/comparisons/{i}/dF')[1]}, v5=v5, v5_class=cls_cell)
    # ---- net saving relative to the investment cost (19 %)
    f42 = [s for s in S8 if s['id'] == 'F4.2'][0]
    v8_add('F4.2r', 'Net saving of the selected plan, 2x, % of its investment cost', 100 * -f42['value'] / s2['I_eur'],
           'pct', model='expected-profile', price=2.0, operands=f"({s2['row']} - {x2['row']}) / I({s2['row']})",
           kind='relative', prov={'value': {'formula': '100 (F(no storage) - F(x)) / I(x)',
                                             'rows': [s2['row'], x2['row']]}})
    # ---- terminal credit of the converter alternative (Table 5 of the paper)
    v8_add('F11.tv125', 'Terminal credit: 1.25 MVA/4 MWh at node 5 in 2030 - no storage, 2x',
           p2['C_salvage_eur'] - (x2['C_salvage_eur'] or 0.0), 'keur', model='expected-profile', price=2.0,
           operands=f"{p2['row']} - {x2['row']} (components)", kind='component',
           prov={'value': {'formula': 'C_Salvage(x) - C_Salvage(no storage)', 'rows': [p2['row'], x2['row']]}})
    # ---- where the savings arise (B3 of the paper's results, Shared ESS Investment Plan)
    pdn, ptn, pnet = MSF3['dn_flexibility'], MSF3['tn_generation'], MSF3['dn_by_network']
    dn_rows, tn_rows, net_rows = csv_read(pdn), csv_read(ptn), csv_read(pnet)
    cells = J(TABLES_V4)['cells']
    check('v8_b3_totals', 'B3 totals = tables v4 components (DN flexibility, TN generation): avoided = -(plan - no '
          'storage)', feq(float(dn_rows[-1]['total_eur']), -cells['T4.dec.EV.dflex']['value'], 1e-3) and
          feq(float(tn_rows[-1]['total_eur']), -cells['T4.dec.EV.dgen']['value'], 1e-3) and
          feq(float(net_rows[-1]['total_eur']), -cells['T4.dec.EV.dflex']['value'], 1e-3),
          [dn_rows[-1]['total_eur'], tn_rows[-1]['total_eur'], net_rows[-1]['total_eur']])
    for path, rows_, comp_name, tag in ((pdn, dn_rows, 'DN flexibility cost', 'dn'),
                                        (ptn, tn_rows, 'TN generation cost', 'tn')):
        for i, r in enumerate(rows_):
            if r['planning_period'] not in ('2030-2034', '2035-2039'):
                continue
            v, p = csv_cell(path, i, 'total_eur')
            v8_add(f'H1.{tag}.{r["planning_period"][:4]}', f'{comp_name}: selected plan - no storage, 2x, planning '
                   f'period {r["planning_period"]}', -v, 'keur', model='expected-profile', price=2.0,
                   operands=f"{s2['row']} - {x2['row']} (components by planning period)", kind='component',
                   prov={'value': dict(p, formula='-(avoided cost) of the record')},
                   note='decomposition of the comparison of the selected plan with no storage; not separately '
                        'resolved')
    tot = [r for r in net_rows if r['planning_period'] == 'total'][0]
    ti = net_rows.index(tot)
    share5 = 100 * float(tot['DN5_eur']) / float(tot['total_eur'])
    v8_add('H1.dn5share', 'Avoided DN flexibility cost of the selected plan, 2x: part arising in the DN at node 5 (%)',
           share5, 'pct', model='expected-profile', price=2.0, operands=f"{s2['row']} - {x2['row']} (components by "
           f"network)", kind='relative', prov={'value': {'formula': '100 DN5 / total', 'operands': {
               'DN5': csv_cell(pnet, ti, 'DN5_eur')[1], 'total': csv_cell(pnet, ti, 'total_eur')[1]}}})
    v8_add('H1.dn79share', 'Avoided DN flexibility cost of the selected plan, 2x: part arising in the DNs at nodes 7 '
           'and 9 (%)', 100 * (float(tot['DN7_eur']) + float(tot['DN9_eur'])) / float(tot['total_eur']), 'pct',
           model='expected-profile', price=2.0, operands=f"{s2['row']} - {x2['row']} (components by network)",
           kind='relative', prov={'value': {'formula': '100 (DN7 + DN9) / total', 'operands': {
               'DN7': csv_cell(pnet, ti, 'DN7_eur')[1], 'DN9': csv_cell(pnet, ti, 'DN9_eur')[1],
               'total': csv_cell(pnet, ti, 'total_eur')[1]}}})
    # ---- Part C: the selected plan under the alternative aging settings
    pc = J(PARTC)
    tab = {t['row']: (i, t) for i, t in enumerate(pc['table'])}
    by_dir = {r['_dir']: r for r in S7_ROWS}
    rowof = {arm: by_dir[pc['rows'][arm]['eval_dir']] for arm in ('n5_no_ageing', 'n5_cycling_only',
                                                                  'n5_cycling_only_notv')}
    check('v8_partc_x0', 'the no-storage row of the Part C record is the S7 row used here',
          pc['rows']['x0']['eval_dir'] == x2['_dir'] and pc['rows']['baseline']['eval_dir'] == s2['_dir'])
    setting = {'n5_no_ageing': 'No aging', 'n5_cycling_only': 'Cycling aging only',
               'n5_cycling_only_notv': 'Cycling aging only'}
    for arm in ('n5_no_ageing', 'n5_cycling_only'):
        i, t = tab[arm]
        xr = rowof[arm]
        sp = lambda k: src(PARTC, f'/table/{i}/{k}')[1]  # noqa
        for tag, words, val, key in (('op', 'Operating cost Q', -t['operating_saving'], 'operating_saving'),
                                     ('dn', 'DN flexibility cost', -t['dn_flexibility_saving'], 'dn_flexibility_saving'),
                                     ('tn', 'TN generation cost', -t['tn_generation_saving'], 'tn_generation_saving'),
                                     ('tv', 'Terminal credit', t['TV_K'], 'TV_K')):
            if tag == 'op':
                check(f'v8_partc_dQ::{arm}', 'operating saving of the record = Q(no storage) - Q(x) of S7',
                      feq(val, xr['Q_eur'] - x2['Q_eur'], 1e-6), [val, xr['Q_eur'] - x2['Q_eur']])
            if tag == 'tv':
                check(f'v8_partc_tv::{arm}', 'terminal credit of the record = S7', feq(val, xr['C_salvage_eur'], 1e-6))
            v8_add(f'PC.{tag}.{arm}', f'{words}: selected plan ({setting[arm]}) - no storage, 2x', val, 'keur',
                   model='expected-profile', price=2.0, operands=f"{xr['row']} - {x2['row']} (components)",
                   kind='component', prov={'value': dict(sp(key), formula='-(saving) of the record' if tag != 'tv'
                                                         else 'credit of the plan (no storage: none)')})
        dF, c = ev_pair(xr, x2)
        check(f'v8_partc_ns::{arm}', 'F(x) - F(no storage) and V = the Part C record; class = its reporting class',
              feq(dF, -t['net_saving_with_credit'], 1e-6) and feq(c['V_pair'], t['V_pair'], 1e-6) and
              rep[t['report_class_vs_x0'][0]] == c['class'], [dF, t['net_saving_with_credit'], c['V_pair'],
                                                              t['V_pair'], t['report_class_vs_x0'], c['class']])
        tt, tm = terms_ev(c)
        v8_add(f'PC.ns.{arm}', f'Selected plan ({setting[arm]}) - no storage, 2x', dF, 'keur',
               model='expected-profile', price=2.0, operands=f"{xr['row']} - {x2['row']}", terms_txt=tt, terms=tm,
               cls=c['class'], prov={'value': {'formula': 'F(x) - F(no storage)', 'rows': [xr['row'], x2['row']]},
                                     'committed': sp('net_saving_with_credit')})
    # net saving without credit: no aging (credit constant, the same evaluation) and cycling only (re-optimized)
    i, t = tab['n5_no_ageing']
    xr = rowof['n5_no_ageing']
    d = (xr['I_eur'] + xr['Q_eur']) - x2['F_eur']
    vp = t['V_pair_no_credit_form']
    cls = band_class(d)
    check('v8_partc_nc::n5_no_ageing', '(I + Q)(x) - F(no storage) = -(net saving without credit) of the record; '
          'class = its reporting class (no-credit form)', feq(d, -t['net_saving_no_credit'], 1e-6) and
          rep[t['report_class_vs_x0_no_credit_form'][0]] == cls and vp <= R / 4, [d, t['net_saving_no_credit'], cls])
    v8_add('PC.nc.n5_no_ageing', 'Selected plan (No aging), credit omitted from F (constant credit, same evaluation) '
           '- no storage, 2x', d, 'keur', model='expected-profile', price=2.0,
           operands=f"I + Q of {xr['row']} - F({x2['row']})", terms_txt=f'V = {fmt(vp, 1)}',
           terms={'V_pair_eur': vp, 'form': 'no-credit form: nu over I + Q'}, cls=cls,
           prov={'value': dict(src(PARTC, f'/table/{i}/net_saving_no_credit')[1],
                               formula='-(net saving without credit) of the record = (I + Q)(x) - F(no storage)',
                               rows=[xr['row'], x2['row']]),
                 'V_pair': src(PARTC, f'/table/{i}/V_pair_no_credit_form')[1]},
           note='without aging the credit is constant, so the value follows from the same evaluation')
    i, t = tab['n5_cycling_only_notv']
    xr = rowof['n5_cycling_only_notv']
    dF, c = ev_pair(xr, x2)
    check('v8_partc_nc::n5_cycling_only_notv', 'F(x) - F(no storage) of the run without credit and V = the Part C '
          'record; class = its reporting class', feq(dF, -t['net_saving_no_credit'], 1e-6) and
          feq(c['V_pair'], t['V_pair'], 1e-6) and rep[t['report_class_vs_x0'][0]] == c['class'],
          [dF, t['net_saving_no_credit'], c['V_pair'], t['V_pair'], c['class']])
    tt, tm = terms_ev(c)
    v8_add('PC.nc.n5_cycling_only_notv', 'Selected plan (Cycling aging only), re-optimized without the terminal credit '
           '- no storage, 2x', dF, 'keur', model='expected-profile', price=2.0, operands=f"{xr['row']} - {x2['row']}",
           terms_txt=tt, terms=tm, cls=c['class'], note='F without credit = I + Q; nu as in the comparison rule',
           prov={'value': {'formula': 'F(x) - F(no storage)', 'rows': [xr['row'], x2['row']]},
                 'committed': src(PARTC, f'/table/{i}/net_saving_no_credit')[1]})
    # aging steps of the operating savings, % of the no-aging operating savings
    op_a = tab['n5_no_ageing'][1]['operating_saving']
    for pid, key, a, b, words in (('PCP.AB', 'A_vs_B', 'n5_no_ageing', 'n5_cycling_only',
                                   'No aging - Cycling aging only'),
                                  ('PCP.Bbase', 'B_vs_baseline', 'n5_cycling_only', None,
                                   'Cycling aging only - Cycling and calendar aging'),
                                  ('PCP.Abase', 'A_vs_baseline', 'n5_no_ageing', None,
                                   'No aging - Cycling and calendar aging')):
        pr = pc['pairs'][key]
        ra, rb = rowof[a], (rowof[b] if b else s2)
        dq = ra['Q_eur'] - rb['Q_eur']
        vp = P.v_pair(_SUMMARY[ra['_dir']]['settled']['V'], _SUMMARY[rb['_dir']]['settled']['V'])
        check(f'v8_partc_pair::{pid}', 'Q difference and V = the Part C record pair', feq(dq, pr['d_gross'], 1e-6) and
              feq(vp, pr['V_pair'], 1e-6), [dq, pr['d_gross'], vp, pr['V_pair']])
        cls = v8_step_class(dq, vp, [ra, rb])
        v8_add(pid, f'Operating cost Q of the selected plan: {words}, 2x', dq, 'pct', model='expected-profile',
               price=2.0, operands=f"Q({ra['row']}) - Q({rb['row']})", terms_txt=f'V = {fmt(vp, 1)}',
               terms={'V_pair_eur': vp}, cls=cls, rel=100 * -dq / op_a, kind='cost',
               prov={'value': src(PARTC, f'/pairs/{key}/d_gross')[1], 'V_pair': src(PARTC, f'/pairs/{key}/V_pair')[1],
                     'relative_to': src(PARTC, f'/table/{tab["n5_no_ageing"][0]}/operating_saving')[1]},
               note='same plan under two aging settings: resolved = |difference| >= R + 3 kEUR with V <= R/4 and the '
                    'limits met; percentage of the operating savings without aging')
        S8[-1]['unit_written'] = 'eur'


N_ = {'sign': -1}             # the paper writes the net saving (or a saving): -(value) as written
P_ = {'sign': 1}              # the paper writes a cost increase: +(value) as written
REL = {'q': 'rel', 'u': 'pct'}
NSIG = {'cmp': 'nsig'}
A_, CF, HL = '1.00    & 4.00 & 5 & 2030$^{\\text{a}}$', '1.25    & 4.00 & 5 & 2030', '1.00    & 4.00 & 9 & 2030'
RU = '0.25    & 1.00 & 7 & 2025$^{\\text{b}}$'
SELQ, P125Q = 'F10.n5_y2030_p1_e4', 'F10.n5_y2030_p1.25_e4'
F6P, F6N, F6U = 'F6.n5_y2030_p1.25_e4', 'F6.n9_y2030_p1_e4', 'F6.n7_y2025_p0.25_e1'
PA, PB, PCn = 'n5_no_ageing', 'n5_cycling_only', 'n5_cycling_only_notv'


def v8_locs():
    """every location at V8 (main.tex / highlights.tex at 0094530) of every S8 comparison:
    (id, file, anchor (found exactly once), written token, options). Options: sign (+1 cost increase written, -1 net
    saving or saving written; an unsigned token then also requires sign x value > 0), q ('rel' or 't:<term>[:i]'), u
    (unit of the token), cmp ('num', 'ge', 'le', 'pos': sign x value > 0 with no number written, 'nsig': the class is
    not significant, 'sig': the class is significant)."""
    M, H = 'main.tex', 'highlights.tex'
    L = []

    def at(f, anchor, *items):
        for it in items:
            pid, w = it[:2]
            o = it[2] if len(it) > 2 else {}
            L.append((pid, f, anchor, w, o))
    # abstract and highlights
    at(M, 'the selected plan reduces the total discounted planning cost by 182.4', ('F4.2', '182.4', N_))
    at(M, 'reduce the operating-cost savings by 15', ('PCP.Abase', '15', REL))
    for f in (M, H):
        at(f, 'unit installed in 2030 reduces total planning cost by 182.4', ('F4.2', '182.4', N_))
        at(f, 'of the avoided flexibility cost arises in networks not hosting the unit', ('H1.dn79share', '62'))
        at(f, "Cycling and calendar aging reduce the plan's operating savings by 15", ('PCP.Abase', '15', REL))
    # 4.1
    at(M, 'coordination lowers discounted operating cost by 90.9', ('B1', '90.9', {'u': 'meur'}), ('B1r', '12.2'),
       ('B5', '808.3', {'q': 't:price_taker_GWh'}), ('B5', '0.7', {'q': 't:coordinated_GWh'}))
    at(M, 'Lower TSO and DSO costs account for 77.2', ('B2', '77.2', REL), ('B3', '22.8', REL))
    at(M, '& 653.9 & ---   & 0.7', ('B5', '0.7', {'q': 't:coordinated_GWh'}))
    at(M, '& 744.8 & 90.9  & 808.3', ('B1', '90.9', {'u': 'meur'}), ('B5', '808.3', {'q': 't:price_taker_GWh'}))
    at(M, '& 895.0 & 241.2 & 983.0', ('B4', '241.2', {'u': 'meur'}))
    at(M, 'raises its cost by only 20.5', ('B6', '20.5', P_))
    # 4.2 (Table 5 and text)
    at(M, '& 1\\,076.0  & 1\\,122.6', (SELQ, '1\\,076.0', N_), (P125Q, '1\\,122.6', N_))
    at(M, '& 51.1      & 49.4', ('F11.tv', '51.1'), ('F11.tv125', '49.4'))
    at(M, '& 182.4     & 179.7', ('F4.2', '182.4', N_), ('F4.3', '179.7', N_))
    at(M, '& 131.8     & 128.3', ('F12.1', '131.8', N_), ('F12.2', '128.3', N_))
    at(M, 'Operating savings of 1\\,076.0', (SELQ, '1\\,076.0', N_))
    at(M, 'accounts for 79', ('F11.share', '79'))
    at(M, 'With a terminal credit of 51.1', ('F11.tv', '51.1'), ('F4.2', '182.4', N_), ('F4.2r', '19'))
    at(M, 'Re-optimizing operation without the terminal credit still yields a net saving of 131.8',
       ('F12.1', '131.8', N_))
    at(M, 'Its net saving is 2.7', ('F8', '2.7', P_))
    at(M, 'gives a net saving of 169.6', ('F4.4', '169.6', N_), ('F14', '12.8', P_), ('F14', 'not significant', NSIG))
    at(M, 'leave both the converter rating and the location unresolved', ('F8', 'unresolved', NSIG),
       ('F14', 'unresolved', NSIG))
    at(M, 'Avoided DN flexibility costs are 403.1', ('H1.dn.2030', '403.1', N_), ('H1.dn.2035', '439.6', N_),
       ('H1.tn.2030', '150.4', N_), ('H1.tn.2035', '82.9', N_))
    at(M, 'The ADN at node~5 accounts for 38', ('H1.dn5share', '38'), ('H1.dn79share', '62'))
    # 4.3 (Table 6 and text)
    at(M, '& 1\\,268.0 & 1\\,174.9 & 1\\,076.0', (f'PC.op.{PA}', '1\\,268.0', N_), (f'PC.op.{PB}', '1\\,174.9', N_),
       (SELQ, '1\\,076.0', N_))
    at(M, '& 975.3    & 902.4    & 845.4', (f'PC.dn.{PA}', '975.3', N_), (f'PC.dn.{PB}', '902.4', N_),
       ('F11.flex', '845.4', N_))
    at(M, '& 292.6    & 272.5    & 230.6', (f'PC.tn.{PA}', '292.6', N_), (f'PC.tn.{PB}', '272.5', N_),
       ('F11.gen', '230.6', N_))
    at(M, '& 323.3    & 229.5    & 131.8', (f'PC.nc.{PA}', '323.3', N_), (f'PC.nc.{PCn}', '229.5', N_),
       ('F12.1', '131.8', N_))
    at(M, '& 206.3    & 132.6    & 51.1', (f'PC.tv.{PA}', '206.3'), (f'PC.tv.{PB}', '132.6'), ('F11.tv', '51.1'))
    at(M, '& 529.5    & 362.8    & 182.4', (f'PC.ns.{PA}', '529.5', N_), (f'PC.ns.{PB}', '362.8', N_),
       ('F4.2', '182.4', N_))
    at(M, 'The operating savings of the selected plan are 1\\,268.0', (f'PC.op.{PA}', '1\\,268.0', N_),
       (f'PC.op.{PB}', '1\\,174.9', N_), (SELQ, '1\\,076.0', N_))
    at(M, 'Cycling aging thus reduces them by 7', ('PCP.AB', '7', REL), ('PCP.Bbase', '8', REL),
       ('PCP.Abase', '15', REL))
    at(M, 'without terminal credit, it falls from 323.3', (f'PC.nc.{PA}', '323.3', N_), (f'PC.nc.{PCn}', '229.5', N_),
       ('F12.1', '131.8', N_))
    at(M, 'it increases from 51.1', ('F11.tv', '51.1'), (f'PC.tv.{PB}', '132.6'), (f'PC.tv.{PA}', '206.3'))
    at(M, 'With the credit included, the net saving would be 362.8', (f'PC.ns.{PB}', '362.8', N_),
       (f'PC.ns.{PA}', '529.5', N_), ('F4.2', '182.4', N_))
    at(M, 'in that case, cycling and calendar aging reduce the operating savings by 21', ('G3', '21', REL))
    # 4.4 (Table 7 and text)
    at(M, '{Base case}', ('F4.2', '182.4', N_))
    at(M, '{0.5 times the base prices}', ('F0.1', '-238.5', N_))
    at(M, '{0.75 times the base prices}', ('F3.2', '-49.6', N_))
    at(M, '{1.5 times the base prices}', ('F5.2', '408.4', N_))
    at(M, '{Scenario set instead of expected profiles}', ('U1', '163.0', N_))
    at(M, '\\quad\\textcolor{blue}{No terminal credit}', ('F12.1', '131.8', N_))
    at(M, '{Alternative conventions}', ('T1.iv', '234.5', N_), ('T1.v', '390.1', N_))
    at(M, '\\quad\\textcolor{blue}{5\\%}', ('R5.sel', '85.7', N_))
    at(M, '\\quad\\textcolor{blue}{8\\%}', ('R8.sel', '22.7', N_))
    at(M, 'the selected plan would increase total planning cost by 238.5', ('F0.1', '238.5', P_))
    f1 = sorted((s for s in S8 if s['id'].startswith('F1.')), key=lambda s: s['value'])
    for s in f1:
        at(M, 'The five lowest-cost neighbors raise cost by 38.6',
           (s['id'], '38.6', {'sign': 1, 'cmp': 'num' if s is f1[0] else 'ge'}),
           (s['id'], '60.8', {'sign': 1, 'cmp': 'num' if s is f1[-1] else 'le'}))
    at(M, 'the selected plan still raises cost by 49.6', ('F3.2', '49.6', P_))
    at(M, 'its net saving rises to 408.4', ('F5.2', '408.4', N_),
       *[(pid, 'the highest among the four fixed plans', {'cmp': 'pos', 'sign': 1}) for pid in (F6P, F6N, F6U)])
    if V8D2:    # 31667b4 (author decision 3): the 1.25 MVA alternative at 1.5x is not significantly below
        at(M, 'although not significantly above that of its 1.25~MVA converter alternative',
           (F6P, 'not significantly above', NSIG))
    if V8D3:    # draft 3 (ruling R6): the class-only statements of 4.6 and 5 at 31667b4, located in their rows
        # 4.6 l. 1567: the net saving of the fixed investment at 1.5x more than doubles its net saving at 1x
        at(M, 'At 1.5 times the base prices, the net saving of the same fixed investment more than doubles',
           ('F5.2', 'more than doubles', {'cmp': 'ratio_gt', 'sign': -1, 'ref': 'F4.2', 'k': 2.0}))
        # 4.6 l. 1572 and 5 l. 1628: converter rating (D20, F8) and location (D21, F14) not significant
        at(M, 'Its converter rating and location remain unresolved among the closest alternatives evaluated',
           ('F8', 'unresolved', NSIG), ('F14', 'unresolved', NSIG))
        at(M, 'Its converter rating and location remained unresolved among the closest alternatives evaluated',
           ('F8', 'unresolved', NSIG), ('F14', 'unresolved', NSIG))
        # 5 l. 1634: positive savings at the tested discount rates up to 8 % at which the plan meets the budget (5 %
        # and 8 %; 2 % is the base case, already located in 5; 0 % exceeds the budget, Table C.4 note a)
        at(M, 'at the tested discount rates up to 8\\% for which the plan met the budget',
           *[(pid, 'positive savings', {'cmp': 'pos', 'sign': -1}) for pid in ('R5.sel', 'R8.sel')])
    if V8D4:    # draft 4 (Planner ruling on the draft-3 report): three further class-only statements of 4.6 and 5
        for _sec, anchor, its in V8D4_LOCS:
            at(M, anchor, *its)
    at(M, 'Under the scenario set, the selected plan yields a net saving of 163.0', ('U1', '163.0', N_), ('U4', '11'))
    at(M, 'Avoided DN flexibility costs fall from 845.4', ('F11.flex', '845.4', N_), ('U5.flex', '782.6', N_),
       ('F11.tv', '51.1'), ('U5.tv', '44.4'), ('F11.gen', '230.6', N_), ('U5.gen', '280.6', N_))
    at(M, 'yields a positive net saving relative to no storage under every terminal-credit convention',
       *[(pid, 'positive net saving', {'cmp': 'pos', 'sign': -1}) for pid in ('F4.2', 'T1.ii', 'T1.iii', 'T1.iv',
                                                                            'T1.v', 'F12.1')])
    at(M, 'The saving ranges from 131.8', ('F12.1', '131.8', N_), ('T1.v', '390.1', N_))
    at(M, 'The selected plan saves 85.7', ('R5.sel', '85.7', N_), ('R8.sel', '22.7', N_))
    # 4.6, 5
    at(M, 'since 62', ('H1.dn79share', '62'))
    at(M, 'reduce the operating savings of the selected plan by 15', ('PCP.Abase', '15', REL),
       (f'PC.nc.{PA}', '323.3', N_), ('F12.1', '131.8', N_))
    at(M, 'with a net saving of 182.4', ('F4.2', '182.4', N_))
    at(M, 'Under the scenario set, the net saving was 163.0', ('U1', '163.0', N_), ('U4', '11'))
    at(M, 'cycling and calendar aging reduced operating savings by 15', ('PCP.Abase', '15', REL),
       (f'PC.nc.{PA}', '323.3', N_), ('F12.1', '131.8', N_))
    at(M, 'the reduction in operating savings was 21', ('G3', '21', REL))
    at(M, 'coordinated operation reduced operating costs by 12.2', ('B1r', '12.2'))
    # appendices A.5, B.2
    at(M, 'gives a reporting diagnostic whose difference between plans is at most 2.2', ('A1', '2.2'))
    at(M, 'This gives $\\varepsilon^{\\text{F}} = 17.49', ('A2', '17.49'))
    at(M, 'The coordinated costs exceed the corresponding centralized costs by 16.7', ('C1', '16.7'), ('C2', '114.7'))
    at(M, 'the four representative days of 2025 agree within 0.12', ('C3', '0.12'))
    # appendix C
    at(M, 'All four raise total planning cost at 0.5 and 0.75 times the base prices',
       *[(pid, 'raise total planning cost', {'cmp': 'pos', 'sign': 1}) for pid in
         ('F0.1', 'F0.2', 'F0.3', 'F2', 'F3.1', 'F3.2', 'F3.3', 'F3.4')],
       (F6P, 'again not significant', NSIG))
    at(M, A_, ('F0.1', '-238.5', N_), ('F3.2', '-49.6', N_), ('F4.2', '182.4', N_), ('F5.2', '408.4', N_))
    at(M, CF, ('F0.2', '-254.3', N_), ('F3.3', '-61.5', N_), ('F4.3', '179.7', N_), ('F5.3', '407.2', N_))
    at(M, HL, ('F0.3', '-248.0', N_), ('F3.4', '-60.9', N_), ('F4.4', '169.6', N_), ('F5.4', '391.1', N_))
    at(M, RU, ('F2', '-78.7', N_), ('F3.1', '-36.6', N_), ('F4.1', '21.9', N_), ('F5.1', '83.3', N_))
    at(M, "The reference unit's net saving of 10.0", ('U2', '10.0', N_), ('U2', 'not significant', NSIG),
       ('F4.1', 'significant saving', {'cmp': 'sig'}))
    at(M, 'The selected plan costs 153.0', ('U3', '153.0', P_), ('F9', '160.6', P_))
    at(M, '& 845.4 & 782.6', ('F11.flex', '845.4', N_), ('U5.flex', '782.6', N_))
    at(M, '& 230.6 & 280.6', ('F11.gen', '230.6', N_), ('U5.gen', '280.6', N_))
    at(M, '& 51.1  & 44.4', ('F11.tv', '51.1'), ('U5.tv', '44.4'))
    at(M, '& 182.4 & 163.0', ('F4.2', '182.4', N_), ('U1', '163.0', N_))
    at(M, '& 21.9  & $10.0^', ('F4.1', '21.9', N_), ('U2', '10.0', N_))
    at(M, 'less costly by 9.5 to 10.3', ('T2.v', '9.5', N_), ('T2.iv', '10.3', N_),
       ('T2.iv', 'neither difference is significant', NSIG), ('T2.v', 'neither difference is significant', NSIG))
    at(M, '& 182.4 & $+2.7$', ('F4.2', '182.4', N_), ('F8', '+2.7'))
    at(M, '& 284.5 to $388.7^', ('T1.ii', '284.5', N_), ('T1.ii', '388.7', {'sign': -1, 'q': 't:bracket_eur:0'}))
    at(M, '& 338.1 & $+3.5$', ('T1.iii', '338.1', N_), ('T2.iii', '+3.5'))
    at(M, '& 234.5 & $-10.3^', ('T1.iv', '234.5', N_), ('T2.iv', '-10.3'))
    at(M, '& 390.1 & $-9.5^', ('T1.v', '390.1', N_), ('T2.v', '-9.5'))
    at(M, '& 131.8 & $+3.5$', ('F12.1', '131.8', N_), ('F13', '+3.5'))
    at(M, "The reference unit's net saving is positive at 0 and 2", ('R0.unit', 'positive', {'cmp': 'pos', 'sign': -1}),
       ('F4.1', 'positive', {'cmp': 'pos', 'sign': -1}), ('R.be', '3.3', {'cmp': 'ge'}))
    at(M, 'The negative values at 5 and 8', ('R5.unit', 'negative', {'cmp': 'pos', 'sign': 1}),
       ('R8.unit', 'negative', {'cmp': 'pos', 'sign': 1}))
    at(M, '0\\% & $273.8^', ('R0.sel', '273.8', N_), ('R0.unit', '60.0', N_))
    at(M, '2\\% & 182.4 & 21.9', ('F4.2', '182.4', N_), ('F4.1', '21.9', N_))
    at(M, '5\\% & 85.7  & $-23.8', ('R5.sel', '85.7', N_), ('R5.unit', '-23.8', N_))
    at(M, '8\\% & 22.7  & $-59.0', ('R8.sel', '22.7', N_), ('R8.unit', '-59.0', N_))
    at(M, 'its operating savings are 339.8', ('G0.cc', '339.8'), ('G3', '21', REL), ('G0.none', '429.7'),
       ('G1', '10', REL), ('G2', '11', REL))
    at(M, 'its net saving falls from 111.8', ('G5', '111.8', N_), ('F4.1', '21.9', N_))
    at(M, '& 429.7 & 111.8', ('G0.none', '429.7'), ('G5', '111.8', N_))
    at(M, '& 386.3 & 68.4', ('G0.cyc', '386.3'), ('G4', '68.4', N_))
    at(M, '& 339.8 & 21.9', ('G0.cc', '339.8'), ('F4.1', '21.9', N_))
    return L


def v8_q(s, q):
    if q in (None, 'value'):
        return s['value']
    if q == 'rel':
        return s['relative_pct']
    parts = q.split(':')
    v = s['terms'][parts[1]]
    return v[int(parts[2])] if len(parts) > 2 else v


def v8_agrees(s, w, o):
    cm = o.get('cmp', 'num')
    x = v8_q(s, o.get('q'))
    sign = o.get('sign')
    if cm == 'pos':
        return sign * x > 0
    if cm == 'nsig':
        return s['class'] in ('indistinguishable', 'unresolved')
    if cm == 'ratio_gt':        # draft 3: sign x value > k x sign x value of the comparison named by 'ref'
        ref = [t for t in S8 if t['id'] == o['ref']]
        return len(ref) == 1 and sign * x > o['k'] * sign * v8_q(ref[0], o.get('q'))
    if cm == 'sig':
        return s['class'] in ('improvement', 'worse', 'resolved')
    unit = o.get('u') or ('pct' if o.get('q') == 'rel' else 'gwh' if (o.get('q') or '').endswith('GWh')
                          else s['unit_written'])
    if sign:
        x = sign * x
    ok = written_ok(x, w, unit, cm)
    if ok and sign and cm == 'num' and not parse_written(w)[2]:
        ok = x > 0
    return ok


def v8_s8_transform():
    """drop the v7 comparisons not reported at V8, add the V8 comparisons, locate every comparison at V8 and number
    them in the order of first appearance at V8."""
    by_id = {s['id']: s for s in S8}
    for pid, anchor in V8_DROP.items():
        hits = [i for i, ln in enumerate(NUM_TEX['main.tex'], 1) if anchor in ln]
        check(f'v8_dropped::{pid}', 'a v7 comparison not reported at V8: its v7 anchor does not occur at V8',
              pid in by_id and not hits, hits)
    S8[:] = [s for s in S8 if s['id'] not in V8_DROP]
    v8_s8_add()
    for s in S8:
        if 'abs_dPi_at_300_eur_reported_only' in s['terms']:     # scenario set: the priced mismatch, not Pi
            s['terms']['abs_d_priced_interface_mismatch_at_300_eur_reported_only'] = \
                s['terms'].pop('abs_dPi_at_300_eur_reported_only')
        if s['id'] == 'A1':
            s['comparison'] = ('Priced interface active-power mismatch (reporting diagnostic) at cycle 300: largest '
                               'difference between the compared scenario-set evaluations')
            s['terms'] = {'priced_interface_mismatch_eur': s['terms']['Pi_eur']}
        if s['id'].startswith('F6.'):
            s['comparison'] = s['comparison'].replace('(implied by "lowest-cost plan")',
                                                      '(implied by "the highest among the four fixed plans")')
        s['comparison'] = v8_relabel(s['comparison'])
        s['operands'] = v8_relabel(s['operands'])
        s['model'] = v8_relabel(s['model'])
        s['note'] = v8_relabel(s['note'])
    by_id = {s['id']: s for s in S8}
    check('v8_ids_unique', 'comparison ids unique', len(by_id) == len(S8))
    for s in S8:
        s['v8_locations'] = []
    unknown, unlocated = [], []
    for pid, f, anchor, w, o in v8_locs():
        s = by_id.get(pid)
        if s is None:
            unknown.append(pid)
            continue
        n = num_locate(f, anchor, w)
        n['agrees'] = v8_agrees(s, w, o)
        n['options'] = o
        check(f'v8_written::{pid}:{f}:{n["line"]}:{w}', f'{w!r} as written at {V8} agrees with the record '
              f'({o})', n['agrees'], {'value': s['value'], 'relative_pct': s.get('relative_pct'), 'class': s['class']})
        if n['line'] is None or n['entry'] is None:
            # W-v8g: an anchor not found (its ms_anchor check has failed) is not a location; it is listed and the run
            # carries on to report every later check instead of stopping at the S8 sort. Never the case in a passing
            # run (num_locate fails its check whenever the line or the entry is missing)
            unlocated.append([pid, f, n['anchor'], n['written'], n['line'], n['entry']])
            continue
        s['v8_locations'].append(n)
    check('v8_locations_known', 'every location names an S8 comparison', not unknown, unknown)
    if unlocated:
        check('v8_every_anchor_located', f'every anchor of the S8 locations is found at {V8} in a numbered place',
              False, unlocated)
    check('v8_every_comparison_located', f'every S8 comparison has at least one location at {V8}',
          all(s['v8_locations'] for s in S8), [s['id'] for s in S8 if not s['v8_locations']])
    # a comparison left with no location (its check above has failed) sorts last instead of stopping the run (W-v8g)
    order = sorted(S8, key=lambda s: (min((num_order_key(n) for n in s['v8_locations']), default=(9, 0)), s['id']))
    for i, s in enumerate(order, 1):
        s['no'] = f'D{i}'
        ns = sorted(s['v8_locations'], key=num_order_key)
        if V8D2:
            s['where_numbered'] = v8d2_entries(ns)
            continue
        entries = []
        for n in ns:
            # a table of an appendix is named by its own number ('Table~C.1'), which already names the appendix:
            # 'App.~C, Table~C.1' would repeat it (Table S12 width, P5.15 S56 W-v8a)
            e = f"Table~{n['table_number']}" if isinstance(n['table_number'], str) else n['entry']
            if e not in entries:
                entries.append(e)
        s['where_numbered'] = entries
    S8[:] = order
    check('v8_entries', 'every comparison has at least one location entry; plain text only',
          all(s['where_numbered'] and all(x and re.fullmatch(r'[A-Za-z0-9.,~ -]+' if V8D2 else r'[A-Za-z0-9.,~ ]+', x)
                                          for x in s['where_numbered']) for s in S8))
    if V8D2:
        rep_sec = {s['no']: [n for n in {v8d2_entry_section(e) for e in s['where_numbered']}
                             if [v8d2_entry_section(e) for e in s['where_numbered']].count(n) > 1] for s in S8}
        check('v8d2_one_entry_per_section', 'Table S12 (author decision 2): one entry per section in paper order; no '
              'section repeated in any cell', not any(rep_sec.values()), {k: v for k, v in rep_sec.items() if v})
    if V8D4:    # draft 4 / final: each of the three anchors found once, in its stated section, holding its rows
        for sec, anchor, its in V8D4_LOCS:
            got = [(s['id'], n['line'], n['section_number']) for s in S8 for n in s['v8_locations']
                   if n['anchor'] == NUM_ANCHOR[NUM_HEAD].get(anchor, anchor)]
            hits = [i for i, ln in enumerate(NUM_TEX['main.tex'], 1) if NUM_ANCHOR[NUM_HEAD].get(anchor, anchor) in ln]
            check(f'v8d4_anchor_in_section::{sec}:{anchor[:40]}', f'draft 4: the anchor occurs exactly once at {V8}, in '
                  f'Section {sec} ({NUM_HEADINGS.get(sec, ("?",))[0]}), and locates exactly its rows',
                  len(hits) == 1 and sorted(g[0] for g in got) == sorted(i[0] for i in its) and
                  all(g[1] == hits[0] and g[2] == sec for g in got), {'hits': hits, 'located': got})
    if V8D3 and not V8_FINAL:    # rulings R3 and R6 against draft 2 (results_v5, read only); draft 4: against draft 3
        two = {s['no']: s['where_numbered'] for s in S8
               if any(int(m.group(2)) - int(m.group(1)) < 2 for e in s['where_numbered']
                      for m in re.finditer(r'(\d+)--(?:[A-Z]\.)?(\d+)', e))}
        check('v8d3_ranges_three_or_more', 'ruling R3: a table range only for three or more consecutive numbers',
              not two, two)
        ref_prov = V8_REV_OUT[(V8, 3)] if V8D4 else V8_OUT_AT[V8]
        d2 = {r['id']: r for r in json.load(open(ref_prov + '/provenance.json', encoding='utf-8'))[
            's8_where_numbered_v8']['rows']}
        same_order = [s['id'] for s in S8] == list(d2) and all(d2[s['id']]['no'] == s['no'] for s in S8)
        added = {}
        for s in S8:
            old = {tuple(x[:4]) for x in d2[s['id']]['locations']}
            new = [[n['file'], n['line'], n['entry'], n['written']] for n in s['v8_locations']
                   if (n['file'], n['line'], n['entry'], n['written']) not in old]
            gone = [x for x in d2[s['id']]['locations'] if tuple(x[:4]) not in
                    {(n['file'], n['line'], n['entry'], n['written']) for n in s['v8_locations']}]
            if new or gone:
                added[s['id']] = {'no': s['no'], 'added': new, 'removed': gone,
                                  'draft2': d2[s['id']]['entries'], 'draft3': s['where_numbered']}
        if V8D4:    # draft 4 against draft 3 (results_v6): the three statements of the Planner's ruling only
            for v in added.values():
                v['draft3'], v['draft4'] = v.pop('draft2'), v.pop('draft3')
            check('v8d4_added_locations', 'draft 4: the rows keep the numbers and order of draft 3; the only locations '
                  'added are the three further class-only statements (4.6 discount rates: R5.sel, R8.sel; 5 every '
                  'terminal-credit convention: T1.ii-T1.v; 5 more than twice: F5.2); none removed',
                  same_order and {k: sorted({x[2] for x in v['added']}) for k, v in added.items()} == V8D4_WANT and
                  not any(v['removed'] for v in added.values()), {'same_order': same_order, 'changes': added})
            PROV['v8d4_location_changes'] = {'against': ref_prov + '/provenance.json', 'rows': added}
        else:
            want = {'F5.2': ['4.6'], 'F8': ['4.6', '5'], 'F14': ['4.6', '5'], 'R5.sel': ['5'], 'R8.sel': ['5']}
            check('v8d3_r6_added_locations', 'ruling R6: the rows keep the numbers and order of draft 2; the only '
                  'locations added are the class-only statements of 4.6 and 5 (1.5x row: 4.6; D20 / D21: 4.6 and 5; '
                  'discount rates 5 and 8 %: 5); none removed', same_order and {k: sorted({x[2] for x in v['added']})
                                                                               for k, v in added.items()} == want and
                  not any(v['removed'] for v in added.values()), {'same_order': same_order, 'changes': added})
            PROV['v8d3_location_changes'] = {'against': V8_OUT_AT[V8] + '/provenance.json', 'rows': added}
    if V8_FINAL and V8 in V8_FINAL_ALT:     # W-v8g: each anchor alternative once at the commit, in its section
        alt_rec = {}
        for old, (new, sec, ws) in V8_FINAL_ALT[V8].items():
            hits = [i for i, ln in enumerate(NUM_TEX['main.tex'], 1) if new in ln]
            old_hits = [i for i, ln in enumerate(NUM_TEX['main.tex'], 1) if old in ln]
            got = sorted((s['id'], n['line'], n['section_number'], n['written']) for s in S8 for n in s['v8_locations']
                         if n['anchor'] == new)
            ok = (len(hits) == 1 and NUM_OF.get(hits[0], (None, None))[0] == sec and not old_hits and
                  bool(got) and all(g[1] == hits[0] and g[2] == sec and g[3] in ws.values() for g in got))
            check(f'v8_final_anchor_alternative::{sec}:{new[:40]}', f'final at {V8}: the anchor alternative occurs '
                  f'exactly once, in Section {sec} ({NUM_HEADINGS.get(sec, ("?",))[0]}); the 31667b4 anchor does not '
                  f'occur; it locates its rows with the written word of the commit', ok,
                  {'hits': hits, 'section': [NUM_OF.get(h, (None, None))[0] for h in hits], 'old_hits': old_hits,
                   'located': got})
            alt_rec[old] = {'anchor': new, 'section': sec, 'written': ws, 'lines': hits, 'located': got}
        PROV['v8_final_anchor_alternatives'] = {'commit': V8, 'anchors': alt_rec}
    if V8_FINAL:    # final: the rows against draft 4 (results_v7), recorded (locations at the final commit may move)
        two = {s['no']: s['where_numbered'] for s in S8
               if any(int(m.group(2)) - int(m.group(1)) < 2 for e in s['where_numbered']
                      for m in re.finditer(r'(\d+)--(?:[A-Z]\.)?(\d+)', e))}
        check('v8d3_ranges_three_or_more', 'ruling R3: a table range only for three or more consecutive numbers',
              not two, two)
        ref_prov = V8_REV_OUT[(V8_FINAL_BASE, 4)]
        d4 = {r['id']: r for r in json.load(open(ref_prov + '/provenance.json', encoding='utf-8'))[
            's8_where_numbered_v8']['rows']}
        PROV['v8_final_against_draft4'] = {
            'against': ref_prov + '/provenance.json',
            'same_ids_numbers_order': [s['id'] for s in S8] == list(d4) and all(d4[s['id']]['no'] == s['no']
                                                                                for s in S8 if s['id'] in d4),
            'rows_only_in_final': sorted(set(s['id'] for s in S8) - set(d4)),
            'rows_only_in_draft4': sorted(set(d4) - set(s['id'] for s in S8)),
            'where_changed': {s['id']: [d4[s['id']]['entries'], s['where_numbered']] for s in S8
                              if s['id'] in d4 and d4[s['id']]['entries'] != s['where_numbered']}}
    PROV['s8_where_numbered_v8'] = {
        'rev': V8, 'status': V8_LOCATION_STATUS,
        'form': V8D3_FORM if V8D3 else V8D2_FORM if V8D2 else
                "'Abstract', 'Highlights', '<section>' for the text, '<section>, Table~<n>' inside a table "
                "environment, 'App.~<A.n>' in the text of the appendices, 'Table~<A.n>' inside an appendix table (its number names the "
                "appendix); one entry per location, no repeats, in paper order",
        'rows': [{'no': s['no'], 'v7_no': s.get('v7_no'), 'id': s['id'], 'entries': s['where_numbered'],
                  'locations': [[n['file'], n['line'], n['entry'], n['written'], n['options']]
                                for n in sorted(s['v8_locations'], key=num_order_key)]} for s in S8],
        'dropped_v7': {pid: by_v7 for pid, by_v7 in ((p, [s0 for s0 in J(V8_V7_PROV)['s8_where_numbered']['rows']
                                                          if s0['id'] == p][0]['no']) for p in V8_DROP)}}


V8D2_FORM = ("draft 2 (author decision 2, option b): one entry per section, in paper order; a section's text and its "
             "tables merge into one entry ('4.2, Table~5'; a table alone in its section also '4.2, Table~5'; text alone "
             "'4.2'); 'Abstract', 'Highlights', '5' and 'App.~<A.n>' as before; the tables of an appendix grouped with "
             "ranges for consecutive numbers ('Tables~C.1--C.4', 'Tables~C.1, C.3', 'Table~C.2'); its text alone "
             "'App.~C'; text and tables 'App.~C, Tables~C.1--C.3'")


V8D3_FORM = V8D2_FORM.replace("ranges for consecutive numbers ('Tables~C.1--C.4', 'Tables~C.1, C.3', 'Table~C.2')",
                              "ranges only for three or more consecutive numbers ('Tables~C.1--C.4'; 'Tables~C.1, "
                              "C.2, C.4, C.5', 'Tables~C.1, C.3', 'Table~C.2'; ruling R3 of draft 3)")
assert V8D3_FORM != V8D2_FORM


def v8d2_tables(tabs):
    """'Table~5' / 'Tables~C.1--C.4' / 'Tables~C.1, C.3': table numbers in order, consecutive numbers (same prefix)
    as ranges (draft 3, ruling R3: a range only for three or more consecutive numbers, 'Tables~C.1, C.2, C.4, C.5')."""
    def split(t):
        return (t.rsplit('.', 1)[0], int(t.rsplit('.', 1)[1])) if isinstance(t, str) else ('', int(t))
    runs = []
    for t in sorted(tabs, key=split):
        p, k = split(t)
        if runs and runs[-1][0] == p and runs[-1][2] == k - 1:
            runs[-1][2] = k
        else:
            runs.append([p, k, k])
    name = lambda p, k: f'{p}.{k}' if p else str(k)  # noqa: E731
    if V8D3:    # ruling R3: two consecutive numbers are listed, not ranged
        parts = [x for p, a, b in runs for x in ([f'{name(p, a)}--{name(p, b)}'] if b - a >= 2 else
                                                  [name(p, k) for k in range(a, b + 1)])]
    else:
        parts = [name(p, a) if a == b else f'{name(p, a)}--{name(p, b)}' for p, a, b in runs]
    return ('Tables~' if len(tabs) > 1 else 'Table~') + ', '.join(parts)


def v8d2_entries(ns):
    """draft 2: one entry per section (paper order of its first location), its text and tables merged."""
    secs = {}
    for n in ns:
        sec = n['section_number']
        g = secs.setdefault(sec, {'text': False, 'tables': []})
        if n['table_number'] is None:
            g['text'] = True
        elif n['table_number'] not in g['tables']:
            g['tables'].append(n['table_number'])
    out = []
    for sec, g in secs.items():
        if sec in ('Abstract', 'Highlights'):
            out.append(sec)
            continue
        app = sec[0].isalpha()
        head = f'App.~{sec}' if app else sec
        if not g['tables']:
            out.append(head)
        elif app and not g['text']:
            out.append(v8d2_tables(g['tables']))
        else:
            out.append(f'{head}, {v8d2_tables(g["tables"])}')
    return out


def v8d2_entry_section(e):
    """the section an entry names (for the no-repeat check)."""
    m = re.match(r'Tables?~([A-Z])\.', e)
    if m:
        return m.group(1)
    return e.split(',')[0].replace('App.~', '')


def v8_s8_csv_and_latex(out):
    rows, prov = [], []
    for s in S8:
        rows.append({'no': s['no'], 'v7_no': s.get('v7_no') or 'new', 'comparison': s['comparison'],
                     'model': s['model'], 'record_price_multiplier': s['price'], 'price_level': lv(s['price']),
                     'operands': s['operands'], 'difference': s['value'],
                     'difference_unit': {'gwh': 'GWh'}.get(s['unit_written'], '%' if s['unit_written'] == 'pct'
                                                          else 'EUR'),
                     'relative_pct': s.get('relative_pct'),
                     'written_in_paper': '; '.join(sorted({n['written'].replace('\\,', ',').replace('~', ' ')
                                                           for n in s['v8_locations']})),
                     'where_in_paper': '; '.join(s['where_numbered']),
                     'V_pair_eur': s['terms'].get('V_pair_eur'), 'nu_sum_eur': s['terms'].get('nu_sum_eur'),
                     'abs_dPi_eur': s['terms'].get('abs_dPi_eur'),
                     'G_sum_eur': s['terms'].get('G_sum_eur'), 'A_sum_eur': s['terms'].get('A_sum_eur'),
                     'other_terms': json.dumps({k: v for k, v in s['terms'].items() if k not in
                                                ('V_pair_eur', 'nu_sum_eur', 'abs_dPi_eur', 'G_sum_eur', 'A_sum_eur',
                                                 'frozen_rule_class')}, sort_keys=True) if s['terms'] else '',
                     'class': V8_CLASS_TXT.get(s['class'], s['class']), 'note': s['note'] or ''})
        p = {'no': {'formula': 'row number, in order of first appearance in the paper' + (
            '' if V8_FINAL else ' (provisional locations)')},
             'v7_no': {'formula': 'row number of the same comparison in supplement v7 (new: not in v7)',
                       'path': V8_V7_PROV, 'sha256': sha(V8_V7_PROV), 'key_path': '/s8_where_numbered/rows'},
             'comparison': {'formula': 'descriptive'}, 'model': {'formula': 'descriptive'},
             'record_price_multiplier': {'formula': 'record identifier of the evaluations'},
             'price_level': lv_prov(), 'operands': {'formula': 'rows of the evaluation record'},
             # the value's own provenance; rows of v7 that carry it at the top level (formula / rows / operands)
             'difference': (dict(s['prov'].get('value', {k: v for k, v in s['prov'].items()
                                                         if k in ('formula', 'rows', 'operands')}),
                                 v4_cell=s['v4_cell'], v5_cell=s.get('v5_cell'))
                            if s['v4_cell'] or s.get('v5_cell') or s['prov']
                            else {'formula': 'F(first) - F(second) from the evaluation record'}),
             'difference_unit': {'formula': 'descriptive'},
             'written_in_paper': {'manuscript': V8, 'status': V8_LOCATION_STATUS, 'locations': s['v8_locations']},
             'where_in_paper': {'manuscript': V8, 'status': V8_LOCATION_STATUS,
                                'lines': [(n['file'], n['line']) for n in s['v8_locations']]},
             'class': {'formula': 'classes of the paper; not significant = indistinguishable (|dF| < R) or unresolved '
                                  '(within 3 kEUR of R, or a criterion not met); resolved (same plan, two settings) = '
                                  '|difference| >= R + 3 kEUR, V <= R/4, limits met',
                       'v4_class_cell': s['v4_class_cell'], 'v5_class_cell': s.get('v5_class_cell')},
             'note': {'formula': 'descriptive'}}
        if s.get('relative_pct') is not None:
            p['relative_pct'] = {'formula': 'relative value as written in the paper', 'prov': s['prov']}
        for k in ('V_pair_eur', 'nu_sum_eur', 'abs_dPi_eur', 'G_sum_eur', 'A_sum_eur', 'other_terms'):
            p[k] = {'formula': 'V = nu(x) + nu(y) + |Pi(x) - Pi(y)| + G(x) + G(y) from the evaluation record rows; '
                               'other terms from the sources named', 'terms': s['terms'], 'prov': s['prov']}
        if s['v4_cell']:
            p['difference']['tables_v4'] = {'path': TABLES_V4, 'sha256': sha(TABLES_V4),
                                            'key_path': f"/cells/{s['v4_cell']}/value"}
        if s.get('v5_cell'):
            p['difference']['tables_v5'] = {'path': TABLES_V5, 'sha256': sha(TABLES_V5),
                                            'key_path': f"/cells/{s['v5_cell']}/value"}
        prov.append(p)
    cols = ['no', 'v7_no', 'comparison', 'model', 'record_price_multiplier', 'price_level', 'operands', 'difference',
            'difference_unit', 'relative_pct', 'written_in_paper', 'where_in_paper', 'V_pair_eur', 'nu_sum_eur',
            'abs_dPi_eur', 'G_sum_eur', 'A_sum_eur', 'other_terms', 'class', 'note']
    desc = {'no': 'comparison number (D1, D2, ...), in order of first appearance in the paper',
            'v7_no': 'number of the same comparison in the previous version of this table (new: added in this '
                     'version)',
            'comparison': 'what is compared (first minus second)', 'model': 'model of the evaluations',
            'record_price_multiplier': V8_DESC_PRICE, 'price_level': V8_DESC_LEVEL,
            'operands': 'rows of the evaluation record (E-numbers) or the table of Section S5',
            'difference': 'difference as computed from the records, full precision (unit in difference_unit); for a '
                          'plan against no storage it is dF = F(x) - F(no storage), the negative of the net saving '
                          'of the paper',
            'difference_unit': 'unit of the difference',
            'relative_pct': 'the difference as a percentage, where the paper states it so (reference named in the '
                            'comparison)',
            'written_in_paper': 'the value(s) or words as printed in the paper',
            'where_in_paper': 'sections and tables of the paper where the comparison is reported' + (
                '' if V8_FINAL else ' (provisional)'),
            'V_pair_eur': 'numerical variation V of the pair (EUR), expected-profile settled pairs',
            'nu_sum_eur': 'nu(x) + nu(y) (EUR)', 'abs_dPi_eur': '|Pi(x) - Pi(y)| (EUR)',
            'G_sum_eur': 'G(x) + G(y) (EUR)', 'A_sum_eur': 'A(x) + A(y) (EUR)',
            'other_terms': 'other resolution terms available for this comparison (JSON)',
            'class': 'class in the terms of the paper (improvement, worse, not significant (indistinguishable), not '
                     'significant (unresolved), resolved, not established (fixed operation), not classified)',
            'note': 'remarks'}
    write_csv(out, 'S8_pairwise_comparisons.csv', cols, rows, prov, desc)
    head = (r'No. & Comparison & $\Delta$ (k\euro{}) & $V$ or terms (\euro{}) & Class & Where in the paper \\')
    L = [*S12_LAYOUT[V8][0], r'\section{Pairwise comparisons}', r'\label{sec:supp-pairs}', '',
         'Differences between plans in this section are $\\Delta F$ of the first minus the second; against no '
         'storage, the net saving of the paper, $F(\\boldsymbol{0}) - F(\\boldsymbol{x})$, is the negative of '
         '$\\Delta F$.', '',
         'This section lists every difference reported in the paper, in order of first appearance, with its '
         'operands (rows of Table~\\ref{tab:supp-record-costs}, E-numbers, or the benchmark of '
         'Section~\\ref{sec:supp-benchmark}), its value from the records, the numerical variation '
         '$V(\\boldsymbol{x},\\boldsymbol{x}^{\\prime})$ of the pair or the terms available, and its class. Classes '
         'follow the paper: improvement ($\\Delta F \\le -R$), worse ($\\Delta F \\ge R$) and not significant, which '
         'covers indistinguishable differences ($|\\Delta F| < R$) and unresolved ones (within 3~k\\euro{} of $R$, or '
         'a comparison criterion not met); the table names which of the two applies. For a comparison of the same '
         'plan under two settings, resolved means $|\\Delta| \\ge R + 3$~k\\euro{} with the right sign, '
         '$V \\le R/4$ and the evaluation limits met. ``Not established (fixed operation)\'\' marks a positive '
         'fixed-operation value that re-optimization can only reduce. Under the scenario set the class uses '
         '$|\\Delta F| \\ge R$ and the stability term ($\\nu$ sum $\\le R/4$) only. Components, shares, '
         'utilization and comparisons with the centralized solution are listed for completeness and are not '
         'classified (---). For the coordination benchmark the terms are the range of the static arrangement across '
         'its three solver starts (starts), the reproducibility band of the coordinated cost (repr.) and, for '
         'coordinated operation under the nonnegative import condition, the settling ranges of the two coordinated '
         'evaluations and the resulting resolution threshold (' + ('three times the larger range' if V8D2 else
                                                                    'the larger range multiplied by three') +
         '). Price levels are '
         'multiples of the base flexibility prices (1$\\times$).', '',
         *S12_COLSPEC[V8],
         r'\caption{Pairwise comparisons reported in the paper. $\Delta F$ in k\euro{} of total discounted planning '
         r'cost (2\,\%), $F = I + Q - C^{\text{Salvage}}$, unless the comparison states another quantity '
         r'(\% or GWh). $V = \nu(\boldsymbol{x}) + \nu(\boldsymbol{x}^{\prime}) + |\Pi(\boldsymbol{x}) - '
         r'\Pi(\boldsymbol{x}^{\prime})| + G(\boldsymbol{x}) + G(\boldsymbol{x}^{\prime})$; acceptance requires $V \le R/4$ and '
         r'$A(\boldsymbol{x}) + A(\boldsymbol{x}^{\prime}) \le R/2$. $R = 10\,000$~\euro{}; differences within about ' +
         (r'3~k\euro{} of $R$ are reported as not significant. ' + (V8D2_CREDIT_SENTENCE + ' ' if V8D2 else '') +
          r'The locations in the paper are provisional.' if not V8_FINAL else    # final: no provisional sentence
          r'3~k\euro{} of $R$ are reported as not significant. ' + V8D2_CREDIT_SENTENCE) + '}'
         r'\label{tab:supp-pairs}\\',
         r'\toprule', head, r'\midrule', r'\endfirsthead',
         r'\multicolumn{6}{@{}l}{\emph{(continued)}}\\', r'\toprule', head, r'\midrule', r'\endhead',
         r'\bottomrule', r'\endfoot']
    for s in S8:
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
        ctext = latex_plain(s['comparison'])
        ctext = re.sub(r'"([^"]*)"', r"``\1''", ctext)
        comp = ctext + r' \emph{[' + latex_plain(s['operands']) + ']}'
        terms = s['terms_txt'].replace('nu sum', r'$\Sigma\nu$').replace('V = ', '$V$ = ')
        cls = {'n/a': '---'}.get(s['class'], V8_CLASS_TXT.get(s['class'], s['class']))
        L.append(' & '.join([s['no'], comp, val, terms, cls, '; '.join(s['where_numbered'])]) + r' \\')
    L += [r'\end{longtable}}', *S12_LAYOUT[V8][1], '']
    return '\n'.join(L) + '\n'


# ---- S9 ------------------------------------------------------------------------------------------------------------
V8_FIGS = {   # S9 figure file -> (record file, CSV of the data)
    **{f'fig_b1_unit_operation_{d}.pdf': (os.path.join(MSF[2], f'fig_b1_unit_operation_{d}.pdf'),
                                          'S9_unit_operation.csv') for d in ('Spring', 'Summer', 'Autumn', 'Winter')},
    **{f'fig_b2_displaced_flexibility_total_{d}.pdf': (os.path.join(MSF[3], f'fig_b2_displaced_flexibility_total_{d}.pdf'),
                                                       'S9_displaced_flexibility.csv')
       for d in ('Spring', 'Summer', 'Autumn', 'Winter')},
    'fig_soh_selected_unit_n5.pdf': (os.path.join(MSF[4], 'fig_soh_selected_unit_n5.pdf'), 'S9_soh_selected_unit.csv')}
V8_QUANT = []
SEASONS = ('Spring', 'Summer', 'Autumn', 'Winter')


def v8_copy_csv(out, name, path, colmap, desc, transform=None):
    """a record CSV re-emitted with the supplement's column names; every cell keeps its value (floats re-written by
    write_csv as the shortest repr, checked equal to the record) and points to its record cell."""
    src_rows = csv_read(path)
    rows, prov = [], []
    for i, r in enumerate(src_rows):
        row, p = {}, {}
        for new, old in colmap:
            v = r[old]
            if transform and new in transform:
                v = transform[new](v)
            else:
                try:
                    v = int(v) if re.fullmatch(r'-?\d+', v) else float(v)
                except ValueError:
                    pass
            row[new] = v
            p[new] = {'path': path, 'sha256': sha(path), 'key_path': f'row {i} (0-based, after the header) column {old}'}
        rows.append(row)
        prov.append(p)
    bad = [(i, n) for i, (r, s) in enumerate(zip(rows, src_rows)) for n, o in colmap
           if isinstance(r[n], float) and float(s[o]) != r[n]]
    check(f'v8_csv_values::{name}', f'{name}: every numeric cell equals its record cell', not bad, bad[:10])
    write_csv(out, name, [n for n, _o in colmap], rows, prov, desc)
    return rows


def v8_quant(qid, anchor, w, value, unit, prov, cmp='num', sign=None, f='main.tex'):
    """a quantity of the paper stated with the S9 material or the counts: located at V8 and checked as written."""
    n = num_locate(f, anchor, w)
    x = value if sign is None else sign * value
    ok = written_ok(x, w, unit, cmp)
    check(f'v8_quantity::{qid}:{n["line"]}:{w}', f'{w!r} as written at {V8} agrees with the record', ok,
          {'value': value, 'unit': unit})
    V8_QUANT.append({'id': qid, 'value': value, 'unit': unit, 'written': w, 'file': f, 'line': n['line'],
                     'entry': n['entry'], 'agrees': ok, 'prov': prov})


def build_s9(out):
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    PROV['figures'] = {}
    for f, (path, data) in sorted(V8_FIGS.items()):
        b = open(path, 'rb').read()
        with open(os.path.join(out, 'figures', f), 'xb') as fh:
            fh.write(b)
        PROV['figures'][f] = {'source': path, 'sha256': sha(path), 'data': f'csv/{data}'}
        check(f'v8_figure_copy::{f}', 'figure copied byte for byte from the record', sha256_file(
            os.path.join(out, 'figures', f)) == sha(path))
    pc = J(PARTC)
    tab = {t['row']: (i, t) for i, t in enumerate(pc['table'])}
    by_dir = {r['_dir']: r for r in S7_ROWS}
    erow = {k: by_dir[pc['rows'][k]['eval_dir']]['row'] for k in pc['rows']}
    by_id = {s['id']: s for s in S8}
    # ---- CSVs
    b1 = os.path.join(MSF[2], 'fig_b1_unit_operation.csv')
    yn_ = {'True': 'yes', 'False': 'no'}
    v8_copy_csv(out, 'S9_unit_operation.csv', b1,
                [('year', 'year'), ('season', 'day'), ('hour', 'hour'), ('stored_energy_MWh', 'soc_mwh'),
                 ('initial_condition', 'soc_is_initial_condition'),
                 ('net_power_MW', 'pnet_mw_period_ending_this_hour'), ('available_energy_MWh', 'e_available_mwh'),
                 ('lower_limit_10pct_MWh', 'lower_10pct_mwh'), ('upper_limit_90pct_MWh', 'upper_90pct_mwh')],
                {'year': 'representative year', 'season': 'representative day (season)',
                 'hour': 'hour of the day; 0 is the initial condition (start of hour 1)',
                 'stored_energy_MWh': 'stored energy of the selected unit at the end of the hour (MWh)',
                 'initial_condition': 'yes: the initial stored energy of the day',
                 'net_power_MW': 'net active power of the unit over the hour ending at this hour, positive when '
                                 'charging (MW)',
                 'available_energy_MWh': 'available energy of the unit in the planning period (end-of-period state '
                                         'of health), MWh',
                 'lower_limit_10pct_MWh': '10 % of the available energy (MWh)',
                 'upper_limit_90pct_MWh': '90 % of the available energy (MWh)'},
                transform={'initial_condition': lambda v: yn_[v]})
    b2 = os.path.join(MSF[3], 'fig_b2_displaced_flexibility_total.csv')
    v8_copy_csv(out, 'S9_displaced_flexibility.csv', b2,
                [('year', 'year'), ('season', 'day'), ('hour', 'hour_period'),
                 ('downward_flexibility_no_storage_MW', 'p_down_no_storage_total_mw'),
                 ('downward_flexibility_with_unit_MW', 'p_down_with_unit_total_mw'),
                 ('displaced_MW', 'displaced_total_mw'),
                 ('adn5_no_storage_MW', 'p_down_no_storage_adn5_mw'), ('adn5_with_unit_MW', 'p_down_with_unit_adn5_mw'),
                 ('adn7_no_storage_MW', 'p_down_no_storage_adn7_mw'), ('adn7_with_unit_MW', 'p_down_with_unit_adn7_mw'),
                 ('adn9_no_storage_MW', 'p_down_no_storage_adn9_mw'), ('adn9_with_unit_MW', 'p_down_with_unit_adn9_mw')],
                {'year': 'representative year', 'season': 'representative day (season)',
                 'hour': 'hour of the day (period ending at this hour)',
                 'downward_flexibility_no_storage_MW': 'downward active-power flexibility procured in the three ADNs '
                                                       '(nodes 5, 7, 9, summed) without storage (MW)',
                 'downward_flexibility_with_unit_MW': 'the same with the selected unit (MW)',
                 'displaced_MW': 'flexibility displaced by the unit: without storage less with the unit (MW)',
                 'adn5_no_storage_MW': 'ADN at node 5, without storage (MW)',
                 'adn5_with_unit_MW': 'ADN at node 5, with the unit (MW)',
                 'adn7_no_storage_MW': 'ADN at node 7, without storage (MW)',
                 'adn7_with_unit_MW': 'ADN at node 7, with the unit (MW)',
                 'adn9_no_storage_MW': 'ADN at node 9, without storage (MW)',
                 'adn9_with_unit_MW': 'ADN at node 9, with the unit (MW)'})
    b2d = os.path.join(MSF[3], 'fig_b2_daily_displaced.csv')
    daily = v8_copy_csv(out, 'S9_displaced_flexibility_daily.csv', b2d,
                        [('year', 'year'), ('season', 'day'), ('displaced_adn5_MWh', 'displaced_adn5_mwh'),
                         ('displaced_adn7_MWh', 'displaced_adn7_mwh'), ('displaced_adn9_MWh', 'displaced_adn9_mwh'),
                         ('displaced_total_MWh', 'displaced_total_mwh'),
                         ('largest_hourly_displaced_MW', 'peak_hourly_displaced_total_mw'),
                         ('shown_in_figure', 'drawn')],
                        {'year': 'representative year', 'season': 'representative day (season)',
                         'displaced_adn5_MWh': 'downward flexibility displaced in the ADN at node 5 over the day (MWh)',
                         'displaced_adn7_MWh': 'the same, ADN at node 7 (MWh)',
                         'displaced_adn9_MWh': 'the same, ADN at node 9 (MWh)',
                         'displaced_total_MWh': 'the same, three ADNs (MWh); in 2025, before the unit is installed, the '
                                                'difference between two separately coordinated solutions',
                         'largest_hourly_displaced_MW': 'largest hourly displaced flexibility, three ADNs (MW)',
                         'shown_in_figure': 'yes: the day is drawn in the displaced-flexibility figures'},
                        transform={'shown_in_figure': lambda v: yn_[v]})
    pdn, ptn, pnet = MSF3['dn_flexibility'], MSF3['tn_generation'], MSF3['dn_by_network']
    rows, prov = [], []
    for comp_name, path in (('avoided DN flexibility cost', pdn), ('avoided TN generation cost', ptn)):
        for i, r in enumerate(csv_read(path)):
            row = {'component': comp_name, 'planning_period': r['planning_period']}
            p = {'component': {'path': path, 'sha256': sha(path)},
                 'planning_period': {'path': path, 'sha256': sha(path), 'key_path': f'row {i} column planning_period'}}
            for c in [f'{d}_eur' for d in SEASONS] + ['total_eur']:
                row[c], p[c] = csv_cell(path, i, c)
            check(f'v8_b3_sum::{comp_name}:{r["planning_period"]}', 'the four seasons sum to the total (before '
                  'rounding)', feq(sum(row[f'{d}_eur'] for d in SEASONS), row['total_eur'], 1e-3))
            rows.append(row)
            prov.append(p)
    write_csv(out, 'S9_savings_by_period_and_season.csv',
              ['component', 'planning_period'] + [f'{d}_eur' for d in SEASONS] + ['total_eur'], rows, prov,
              {'component': 'avoided DN flexibility cost or avoided TN generation cost of the selected plan against '
                            'no storage (no storage less the plan)',
               'planning_period': 'planning period (total: the horizon)',
               **{f'{d}_eur': f'part arising on the {d.lower()} representative days, EUR of total discounted planning '
                              f'cost (2 %)' for d in SEASONS},
               'total_eur': 'the planning period (sum of the four seasons), EUR'})
    b3 = rows
    rows, prov = [], []
    for i, r in enumerate(csv_read(pnet)):
        row = {'planning_period': r['planning_period']}
        p = {'planning_period': {'path': pnet, 'sha256': sha(pnet), 'key_path': f'row {i} column planning_period'}}
        for c in ('DN5_eur', 'DN7_eur', 'DN9_eur', 'total_eur'):
            row[c], p[c] = csv_cell(pnet, i, c)
        check(f'v8_b3_net_sum::{r["planning_period"]}', 'the three networks sum to the total (before rounding)',
              feq(row['DN5_eur'] + row['DN7_eur'] + row['DN9_eur'], row['total_eur'], 1e-3))
        rows.append(row)
        prov.append(p)
    write_csv(out, 'S9_dn_savings_by_network.csv', ['planning_period', 'DN5_eur', 'DN7_eur', 'DN9_eur', 'total_eur'],
              rows, prov, {'planning_period': 'planning period (total: the horizon)',
                           'DN5_eur': 'avoided flexibility cost in the ADN at node 5 (hosting the unit), EUR',
                           'DN7_eur': 'avoided flexibility cost in the ADN at node 7, EUR',
                           'DN9_eur': 'avoided flexibility cost in the ADN at node 9, EUR',
                           'total_eur': 'the three ADNs, EUR'})
    bnet = rows
    # Part C table
    rows, prov = [], []
    settings = (('n5_no_ageing', 'No aging', 'in objective'), ('n5_cycling_only', 'Cycling aging only', 'in objective'),
                ('n5_cycling_only_notv', 'Cycling aging only', 'not in objective (re-optimized without it)'),
                ('baseline', 'Cycling and calendar aging', 'in objective'),
                ('notv', 'Cycling and calendar aging', 'not in objective (re-optimized without it)'))
    for arm, sname, cred in settings:
        i, t = tab[arm]
        sp = lambda k: src(PARTC, f'/table/{i}/{k}')[1]  # noqa
        row = {'setting': sname, 'terminal_credit': cred, 'evaluation': erow[arm], 'I_eur': t['I'],
               'Q_eur': t['gross_K'], 'C_salvage_eur': t['TV_K'], 'F_eur': t['F'] if t['tv_in_objective'] else
               t['F_noTV'], 'operating_saving_eur': t['operating_saving'],
               'dn_flexibility_saving_eur': t['dn_flexibility_saving'],
               'tn_generation_saving_eur': t['tn_generation_saving'],
               'other_saving_eur': t['other_components_saving'],
               'net_saving_with_credit_eur': t['net_saving_with_credit'],
               'net_saving_without_credit_eur': t['net_saving_no_credit'], 'V_pair_eur': t['V_pair'],
               'V_pair_without_credit_eur': t['V_pair_no_credit_form']}
        p = {'setting': sp('model_variant'), 'terminal_credit': sp('tv_in_objective'),
             'evaluation': {'formula': 'row of the evaluation record (S7) with the same evaluation directory',
                            'eval_dir': pc['rows'][arm]['eval_dir']},
             'I_eur': sp('I'), 'Q_eur': sp('gross_K'), 'C_salvage_eur': sp('TV_K'),
             'F_eur': sp('F' if t['tv_in_objective'] else 'F_noTV'), 'operating_saving_eur': sp('operating_saving'),
             'dn_flexibility_saving_eur': sp('dn_flexibility_saving'),
             'tn_generation_saving_eur': sp('tn_generation_saving'), 'other_saving_eur': sp('other_components_saving'),
             'net_saving_with_credit_eur': sp('net_saving_with_credit'),
             'net_saving_without_credit_eur': sp('net_saving_no_credit'), 'V_pair_eur': sp('V_pair'),
             'V_pair_without_credit_eur': sp('V_pair_no_credit_form')}
        for per, lab in (('2030', '2030_2034'), ('2035', '2035_2039')):
            pp = t['per_period'][per]
            for k, c in (('efc_per_day', f'full_cycles_per_day_{lab}'), ('soh_end', f'soh_end_{lab}'),
                         ('e_available_mwh', f'available_energy_{lab}_MWh')):
                row[c] = pp[k]
                p[c] = sp(f'per_period/{per}/{k}')
        if V8D3:
            check(f'v8d3_r5_v_forms::{arm}', 'ruling R5: V_pair_eur = the credit form of the record (/table/<i>/V_pair), '
                  'V_pair_without_credit_eur = the no-credit form (/table/<i>/V_pair_no_credit_form)',
                  row['V_pair_eur'] == t['V_pair'] and row['V_pair_without_credit_eur'] == t['V_pair_no_credit_form'],
                  [t['V_pair'], t['V_pair_no_credit_form']])
        check(f'v8_partc_identity::{arm}', 'F = I + Q - C_Salvage (credit in the objective) or I + Q; net saving = '
              'F(no storage) - F', feq(row['F_eur'], t['I'] + t['gross_K'] - (t['TV_K'] if t['tv_in_objective']
                                                                               else 0.0), 1e-3))
        rows.append(row)
        prov.append(p)
    pcols = ['setting', 'terminal_credit', 'evaluation', 'I_eur', 'Q_eur', 'C_salvage_eur', 'F_eur',
             'operating_saving_eur', 'dn_flexibility_saving_eur', 'tn_generation_saving_eur', 'other_saving_eur',
             'net_saving_with_credit_eur', 'net_saving_without_credit_eur', 'V_pair_eur', 'V_pair_without_credit_eur',
             'full_cycles_per_day_2030_2034', 'full_cycles_per_day_2035_2039', 'soh_end_2030_2034',
             'soh_end_2035_2039', 'available_energy_2030_2034_MWh', 'available_energy_2035_2039_MWh']
    write_csv(out, 'S9_aging_selected_plan.csv', pcols, rows, prov, {
        'setting': 'aging setting of the storage model', 'terminal_credit': 'whether the terminal credit enters the '
        'objective', 'evaluation': 'row of the evaluation record (E-number)',
        'I_eur': 'expected discounted investment cost, EUR', 'Q_eur': 'evaluated expected discounted operating cost, '
        'interface settlement excluded, EUR', 'C_salvage_eur': 'terminal credit of the evaluation, EUR (reported '
        'only where not in the objective)', 'F_eur': 'F = I + Q - C_Salvage (I + Q where the credit is not in the '
        'objective), EUR of total discounted planning cost at 2 %',
        'operating_saving_eur': 'operating savings: Q(no storage) - Q, EUR',
        'dn_flexibility_saving_eur': 'avoided DN flexibility cost, EUR',
        'tn_generation_saving_eur': 'avoided TN generation cost, EUR',
        'other_saving_eur': 'other operating terms (penalty terms of the network models), EUR',
        'net_saving_with_credit_eur': 'net saving F(no storage) - (I + Q - C_Salvage), EUR',
        'net_saving_without_credit_eur': 'net saving without terminal credit F(no storage) - (I + Q), EUR',
        **(V8D3_V_DESC if V8D3 else {
            'V_pair_eur': 'numerical variation V of the comparison with no storage, EUR',
            'V_pair_without_credit_eur': 'the same for the cost without the credit (I + Q), EUR'}),
        'full_cycles_per_day_2030_2034': 'equivalent full cycles per day, planning period 2030-2034',
        'full_cycles_per_day_2035_2039': 'equivalent full cycles per day, planning period 2035-2039',
        'soh_end_2030_2034': 'state of health at the end of the planning period 2030-2034',
        'soh_end_2035_2039': 'state of health at the end of the planning period 2035-2039',
        'available_energy_2030_2034_MWh': 'available energy in the planning period 2030-2034 (MWh)',
        'available_energy_2035_2039_MWh': 'available energy in the planning period 2035-2039 (MWh)'})
    partc = rows
    # Part C pairs
    rows, prov = [], []
    pair_words = {'A_vs_B': ('No aging', 'Cycling aging only'),
                  'B_vs_baseline': ('Cycling aging only', 'Cycling and calendar aging'),
                  'A_vs_baseline': ('No aging', 'Cycling and calendar aging'),
                  'A_vs_C': ('No aging', 'Cycling aging only, re-optimized without the credit'),
                  'C_vs_notv': ('Cycling aging only, re-optimized without the credit',
                                'Cycling and calendar aging, re-optimized without the credit'),
                  'B_vs_C': ('Cycling aging only', 'Cycling aging only, re-optimized without the credit')}
    op_a = tab['n5_no_ageing'][1]['operating_saving']
    rowsof = {r['_dir']: r for r in S7_ROWS}
    for key, (wa, wb) in pair_words.items():
        pr = pc['pairs'][key]
        ra, rb = rowsof[pc['rows'][pr['a']]['eval_dir']], rowsof[pc['rows'][pr['b']]['eval_dir']]
        nocred = key in ('A_vs_C', 'C_vs_notv')
        d = pr['d_net_saving_no_credit'] if nocred else pr['d_operating_saving']
        vp = pr['V_pair_no_credit_form'] if nocred and not V8D2 else pr['V_pair']
        cls = v8_step_class(d, vp, [ra, rb])
        if V8D2 and nocred:     # draft 2: the credit form of V (record convention); the class is the same either form
            cls1 = v8_step_class(d, pr['V_pair_no_credit_form'], [ra, rb])
            check(f'v8d2_s16_credit_form::{key}', 'Table S16 no-credit pair: V = the credit form of the record '
                  '(/pairs/<key>/V_pair, nu of F = I + Q - C_Salvage); class unchanged from the no-credit form of '
                  'draft 1', cls == cls1 and feq(vp, pr['V_pair'], 0.0) and vp != pr['V_pair_no_credit_form'],
                  {'V_pair': pr['V_pair'], 'V_pair_no_credit_form': pr['V_pair_no_credit_form'], 'class': cls,
                   'class_no_credit_form': cls1})
        row = {'pair': f'{wa} - {wb}', 'first': ra['row'], 'second': rb['row'],
               'quantity': 'net saving without terminal credit' if nocred else 'operating savings',
               'difference_eur': d, 'relative_to_no_aging_operating_savings_pct': None if nocred else 100 * d / op_a,
               'V_pair_eur': vp, 'class': {'resolved': 'resolved'}.get(cls, 'not significant (' + cls + ')')}
        k = 'd_net_saving_no_credit' if nocred else 'd_operating_saving'
        p = {'pair': src(PARTC, f'/pairs/{key}/title')[1], 'first': {'formula': 'S7 row of the first evaluation'},
             'second': {'formula': 'S7 row of the second evaluation'}, 'quantity': {'formula': 'descriptive'},
             'difference_eur': src(PARTC, f'/pairs/{key}/{k}')[1],
             'relative_to_no_aging_operating_savings_pct': None if nocred else {
                 'formula': '100 difference / operating savings without aging',
                 'operands': {'difference': src(PARTC, f'/pairs/{key}/{k}')[1],
                              'reference': src(PARTC, f'/table/{tab["n5_no_ageing"][0]}/operating_saving')[1]}},
             'V_pair_eur': src(PARTC, f'/pairs/{key}/'
                                      f'{"V_pair_no_credit_form" if nocred and not V8D2 else "V_pair"}')[1],
             'class': {'formula': 'resolved iff |difference| >= R + 3 kEUR, V <= R/4 and the limits met'}}
        rows.append(row)
        prov.append(p)
    write_csv(out, 'S9_aging_selected_plan_pairs.csv', ['pair', 'first', 'second', 'quantity', 'difference_eur',
                                                        'relative_to_no_aging_operating_savings_pct', 'V_pair_eur',
                                                        'class'], rows, prov, {
        'pair': 'the two aging settings compared (first minus second)', 'first': 'row of the evaluation record',
        'second': 'row of the evaluation record', 'quantity': 'quantity compared',
        'difference_eur': 'first less second, EUR', 'relative_to_no_aging_operating_savings_pct':
            'difference as % of the operating savings without aging (the reference of the paper)',
        'V_pair_eur': 'numerical variation V of the pair, EUR (nu of F = I + Q - C_Salvage for every evaluation, '
                      'including those re-optimized without the credit: the convention of the classifier of record)'
        if V8D2 else 'numerical variation V of the pair, EUR (no-credit pairs: nu over I + Q)',
        'class': 'resolved: |difference| >= R + 3 kEUR with V <= R/4 and the evaluation limits met; else not '
                 'significant'})
    pairs = rows
    soh = os.path.join(MSF[4], 'fig_soh_selected_unit_n5.csv')
    v8_copy_csv(out, 'S9_soh_selected_unit.csv', soh,
                [('setting', 'setting'), ('year', 'x_year'), ('point', 'point'), ('soh', 'soh')],
                {'setting': 'aging setting', 'year': 'year of the point', 'point': 'installation, or end of the '
                 'planning period', 'soh': 'state of health of the selected unit'})
    # ---- quantities of the paper stated with this material
    up = MSF3['unit']
    ur = csv_read(up)
    for i, r in enumerate(ur):
        per = r['period']
        e_, pe = csv_cell(up, i, 'e_available_mwh')
        f_, pf = csv_cell(up, i, 'efc_per_day')
        s_, ps = csv_cell(up, i, 'soh_end_of_block')
        tp = tab['baseline'][1]['per_period'][per[:4]]
        check(f'v8_unit_two_records::{per}', 'the operation record of the selected unit = the Part C record',
              feq(e_, tp['e_available_mwh'], 1e-9) and feq(f_, tp['efc_per_day'], 1e-9) and
              feq(s_, tp['soh_end'], 1e-9))
        w_e, w_f = {'2030': ('3.51', '1.07'), '2035': ('3.10', '0.99')}[per[:4]]
        v8_quant(f'e_available_{per}', 'Aging reduces the available energy capacity from 3.51', w_e, e_, 'x', pe)
        v8_quant(f'efc_{per}', 'Daily utilization falls from 1.07', w_f, f_, 'x', pf)
    v8_quant('soh_end_2035', 'SoH is 0.774, above the minimum of 0.70', '0.774', float(ur[-1]['soh_end_of_block']),
             'x', csv_cell(up, len(ur) - 1, 'soh_end_of_block')[1])
    efc_line = {'n5_no_ageing': '1.34 / 1.34', 'n5_cycling_only': '1.13 / 1.09', 'baseline': '1.07 / 0.99'}
    soh_line = {'n5_no_ageing': '1.000 / 1.000', 'n5_cycling_only': '0.944 / 0.893', 'baseline': '0.878 / 0.774'}
    for arm in ('n5_no_ageing', 'n5_cycling_only', 'baseline'):
        i, t = tab[arm]
        for per, k in (('2030', 0), ('2035', 1)):
            pp = t['per_period'][per]
            v8_quant(f'partc_efc_{arm}_{per}', 'Equivalent full cycles per day$^{\\text{b}}$}',
                     efc_line[arm].split(' / ')[k], pp['efc_per_day'], 'x',
                     src(PARTC, f'/table/{i}/per_period/{per}/efc_per_day')[1])
            v8_quant(f'partc_soh_{arm}_{per}', 'SoH at the end of the period$^{\\text{b}}$}',
                     soh_line[arm].split(' / ')[k], pp['soh_end'], 'x',
                     src(PARTC, f'/table/{i}/per_period/{per}/soh_end')[1])
    for arm, per, w in (('n5_no_ageing', '2030', '1.34'), ('baseline', '2030', '1.07'), ('baseline', '2035', '0.99'),
                        ('n5_cycling_only', '2030', '1.13'), ('n5_cycling_only', '2035', '1.09')):
        i, t = tab[arm]
        v8_quant(f'partc_efc_text_{arm}_{per}', 'from 1.34 equivalent full cycles per day without aging', w,
                 t['per_period'][per]['efc_per_day'], 'x', src(PARTC, f'/table/{i}/per_period/{per}/efc_per_day')[1])
    for per, w in (('2030', '0.878'), ('2035', '0.774')):
        i, t = tab['baseline']
        v8_quant(f'partc_soh_text_{per}', 'the SoH of the unit is 0.878', w, t['per_period'][per]['soh_end'], 'x',
                 src(PARTC, f'/table/{i}/per_period/{per}/soh_end')[1])
    # B2 caption numbers (record): daily totals in 2035 and the largest 2025 daily difference
    d35 = {r['season']: r['displaced_total_MWh'] for r in daily if r['year'] == 2035}
    noise = max(abs(r['displaced_total_MWh']) for r in daily if r['year'] == 2025)
    check('v8_b2_noise_scale', 'every 2035 daily total is more than ten times the largest 2025 daily difference',
          all(v > 10 * noise for v in d35.values()), [d35, noise])
    # ---- LaTeX
    b, h = lv_tex(2.0), lv_tex(1.0)
    e_av = {r['period']: float(r['e_available_mwh']) for r in ur}
    L = [r'\section{Selected plan: operation, savings and aging}', r'\label{sec:supp-selected-plan}', '',
         'This section gives the material behind the results of the paper on the operation of the selected plan, '
         'where its savings arise and its aging (Shared ESS Investment Plan and Effect of Battery Degradation), and '
         'the price level 0.75$\\times$ of the sensitivity analysis. Savings are reported as in the paper: the net '
         'saving of a plan is $F(\\boldsymbol{0}) - F(\\boldsymbol{x})$, the negative of $\\Delta F$ against no '
         'storage in Sections~\\ref{sec:supp-screening}--\\ref{sec:supp-pairs}. All results are expected-profile '
         f'evaluations at the base flexibility prices ({b}) after 300 coordination cycles; the selected plan is '
         '1~MVA/4~MWh at node~5, installed in 2030.', '',
         r'\subsection*{Operation of the selected unit}', '',
         'Figures~\\ref{fig:supp-unit-operation-spring}--\\ref{fig:supp-unit-operation-winter} show the stored energy '
         'and the net active power of the selected unit on the four representative days of 2030 and 2035 (the paper '
         'shows the summer and winter days). Each day starts and ends at 50\\,\\% of the available energy of its '
         'planning period.', '']
    for d in SEASONS:
        L += [r'\begin{figure}[htbp]', r'\centering',
              r'\includegraphics[width=0.8\textwidth]{fig_b1_unit_operation_' + d + '.pdf}',
              r'\caption{Stored energy (top) and net active power (bottom, positive when charging) of the selected '
              r'unit on the ' + d.lower() + r' representative day of 2030 and 2035. Dashed lines mark 10\,\% and '
              r'90\,\% of the available energy of each planning period (' + fmt(e_av['2030-2034'], 2) +
              r'~MWh in 2030--2034 and ' + fmt(e_av['2035-2039'], 2) + r'~MWh in 2035--2039).}',
              r'\label{fig:supp-unit-operation-' + d.lower() + '}', r'\end{figure}', '']
    L += [r'\subsection*{Displaced flexibility}', '',
          'Figures~\\ref{fig:supp-displaced-spring}--\\ref{fig:supp-displaced-winter} show the downward '
          'active-power flexibility procured in the three ADNs on the representative days of 2035 without storage '
          'and with the selected unit. Each figure compares two separately coordinated solutions, so the hourly '
          'differences are not individually resolved. The daily totals displaced by the unit are more than ten '
          'times the largest daily difference between the two solutions in 2025, before the unit is installed ('
          + fmt(noise, 2) + '~MWh); this is an empirical scale, not a resolution: only the plan-level comparison '
          f'carries the resolution $R$, and the daily totals are a decomposition of it.', '']
    for d in SEASONS:
        L += [r'\begin{figure}[htbp]', r'\centering',
              r'\includegraphics[width=0.8\textwidth]{fig_b2_displaced_flexibility_total_' + d + '.pdf}',
              r'\caption{Downward active-power flexibility procured hourly in the three ADNs (nodes~5, 7 and~9, '
              r'summed) on the ' + d.lower() + r' representative day of 2035, without storage and with the selected '
              r'unit (top), and the flexibility displaced by the unit (bottom). The figure compares two separately '
              r'coordinated solutions, so the hourly differences are not individually resolved. The unit displaces '
              + fmt(d35[d], 2) + r'~MWh of downward flexibility on this day.}',
              r'\label{fig:supp-displaced-' + d.lower() + '}', r'\end{figure}', '']
    note = r'Cells sum to the totals before rounding; individual cells are not separately resolved ($R = 10$~k\euro{}).'
    L += [r'\subsection*{Where the savings arise}', '',
          'Table~\\ref{tab:supp-savings-period-season} divides the avoided DN flexibility cost and the avoided TN '
          'generation cost of the selected plan against no storage by planning period and season, and '
          'Table~\\ref{tab:supp-savings-network} the avoided DN flexibility cost by network. Their totals are the '
          'components of the comparison of the selected plan with no storage in Table~\\ref{tab:supp-pairs}.', '',
          r'\begin{table}[htbp]', r'\centering',
          r'\caption{Avoided DN flexibility cost and avoided TN generation cost of the selected plan against no '
          r'storage, by planning period and season (k\euro{} of total discounted planning cost, 2\,\%). ' + note + '}',
          r'\label{tab:supp-savings-period-season}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
          r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
          r'Planning period & Spring & Summer & Autumn & Winter & Total \\', r'\midrule']
    for comp_name, title in (('avoided DN flexibility cost', 'Avoided DN flexibility cost'),
                             ('avoided TN generation cost', 'Avoided TN generation cost')):
        L.append(r'\multicolumn{6}{@{}l}{\emph{' + title + r'}}\\')
        for r in [x for x in b3 if x['component'] == comp_name]:
            per = r['planning_period'].replace('-', '--') if r['planning_period'] != 'total' else 'Horizon'
            L.append(' & '.join([per] + [fmt(r[f'{d}_eur'], 1, scale=1e3) for d in SEASONS] +
                                [fmt(r['total_eur'], 1, scale=1e3)]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
          r'\begin{table}[htbp]', r'\centering',
          r'\caption{Avoided DN flexibility cost of the selected plan against no storage by network and planning '
          r'period (k\euro{}). The unit is connected at node~5. ' + note + '}',
          r'\label{tab:supp-savings-network}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
          r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
          r'Planning period & ADN node~5 & ADN node~7 & ADN node~9 & Total \\', r'\midrule']
    for r in bnet:
        per = r['planning_period'].replace('-', '--') if r['planning_period'] != 'total' else 'Horizon'
        L.append(' & '.join([per] + [fmt(r[c], 1, scale=1e3) for c in ('DN5_eur', 'DN7_eur', 'DN9_eur', 'total_eur')])
                 + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    # Part C
    pr = {(r['setting'], r['terminal_credit'] == 'in objective'): r for r in partc}
    A, B, C = pr[('No aging', True)], pr[('Cycling aging only', True)], pr[('Cycling and calendar aging', True)]
    Bn, Cn = pr[('Cycling aging only', False)], pr[('Cycling and calendar aging', False)]
    k = lambda v: fmt(v, 1, scale=1e3)  # noqa
    L += [r'\subsection*{Selected plan under the three aging settings}', '',
          'Table~\\ref{tab:supp-aging-selected} gives the evaluations of the selected plan under the three aging '
          'settings of the paper and Table~\\ref{tab:supp-aging-selected-pairs} the differences between them, with '
          'the numerical variation $V$ of each pair; Figure~\\ref{fig:supp-soh-selected} shows the state of health of '
          'the unit. The net saving without terminal credit is that of the evaluations re-optimized without the '
          'credit for cycling aging only and for cycling and calendar aging; without aging the credit is constant, '
          'so the value follows from the same evaluation. A comparison of the same plan under two settings is '
          'resolved when $|\\Delta| \\ge R + 3$~k\\euro{}, $V \\le R/4$ and the evaluation limits are met.', '',
          r'\begin{table}[htbp]', r'\centering',
          r'\caption{Selected plan under the three aging settings: savings against no storage (k\euro{} of total '
          r'discounted planning cost, 2\,\%), utilization and state of health. E-numbers: rows of '
          r'Table~\ref{tab:supp-record-costs}. Per-period values: 2030--2034 / 2035--2039.}',
          r'\label{tab:supp-aging-selected}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
          r'\begin{tabular}{@{}lccc@{}}', r'\toprule',
          r' & No aging & Cycling aging only & Cycling and calendar aging \\', r'\midrule',
          r'Evaluation (credit in the objective) & ' + ' & '.join(x['evaluation'] for x in (A, B, C)) + r' \\',
          r'Evaluation without the credit & ' + ' & '.join(['---', Bn['evaluation'], Cn['evaluation']]) + r' \\',
          r'\midrule',
          r'Operating savings & ' + ' & '.join(k(x['operating_saving_eur']) for x in (A, B, C)) + r' \\',
          r'\quad Avoided DN flexibility cost & ' + ' & '.join(k(x['dn_flexibility_saving_eur']) for x in (A, B, C))
          + r' \\',
          r'\quad Avoided TN generation cost & ' + ' & '.join(k(x['tn_generation_saving_eur']) for x in (A, B, C))
          + r' \\',
          r'Net saving without terminal credit & ' + ' & '.join([k(A['net_saving_without_credit_eur']),
                                                                 k(Bn['net_saving_without_credit_eur']),
                                                                 k(Cn['net_saving_without_credit_eur'])]) + r' \\',
          r'Terminal credit & ' + ' & '.join(k(x['C_salvage_eur']) for x in (A, B, C)) + r' \\',
          r'Net saving with terminal credit & ' + ' & '.join(k(x['net_saving_with_credit_eur']) for x in (A, B, C))
          + r' \\',
          r'$V$ against no storage (\euro{}) & ' + ' & '.join(fmt(x['V_pair_eur'], 1) for x in (A, B, C)) + r' \\',
          r'\midrule',
          r'Equivalent full cycles per day & ' + ' & '.join(
              f"{x['full_cycles_per_day_2030_2034']:.2f} / {x['full_cycles_per_day_2035_2039']:.2f}"
              for x in (A, B, C)) + r' \\',
          r'SoH at the end of the period & ' + ' & '.join(
              f"{x['soh_end_2030_2034']:.3f} / {x['soh_end_2035_2039']:.3f}" for x in (A, B, C)) + r' \\',
          r'Available energy (MWh) & ' + ' & '.join(
              f"{x['available_energy_2030_2034_MWh']:.2f} / {x['available_energy_2035_2039_MWh']:.2f}"
              for x in (A, B, C)) + r' \\',
          r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
          r'\begin{table}[htbp]', r'\centering',
          r'\caption{Selected plan: differences between the aging settings (first minus second, k\euro{}), as a '
          r'share of the operating savings without aging where the paper states it so, with $V$ of each pair and '
          r'its class. Rows: Table~\ref{tab:supp-record-costs}.' + (' ' + V8D2_CREDIT_SENTENCE if V8D2 else '') + '}',
          r'\label{tab:supp-aging-selected-pairs}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
          r'\begin{tabular}{@{}>{\raggedright\arraybackslash}p{5.0cm}>{\raggedright\arraybackslash}p{2.1cm}rrr'
          r'>{\raggedright\arraybackslash}p{2.2cm}@{}}', r'\toprule',
          r'Pair (rows) & Quantity & $\Delta$ (k\euro{}) & (\%) & $V$ (\euro{}) & Class \\', r'\midrule']
    for r in pairs:
        L.append(' & '.join([esc(r['pair']).replace(' - ', ' $-$ ') + f" ({r['first']}, {r['second']})", r['quantity'],
                             fmt(r['difference_eur'], 1, scale=1e3),
                             fmt(r['relative_to_no_aging_operating_savings_pct'], 1),
                             fmt(r['V_pair_eur'], 1), r['class']]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    socs = {x['setting']: x for x in (A, B, C)}
    L += [r'\begin{figure}[htbp]', r'\centering', r'\includegraphics[width=0.8\textwidth]{fig_soh_selected_unit_n5.pdf}',
          r'\caption{SoH of the selected unit at installation and at the end of each planning period under the '
          r'three aging settings of the paper. The dash-dotted line marks the minimum SoH of 0.70. At the end of '
          r'the second planning period the SoH is ' + ', '.join(f"{socs[s]['soh_end_2035_2039']:.3f}" for s in (
              'Cycling and calendar aging', 'Cycling aging only', 'No aging')) +
          r' (cycling and calendar aging, cycling aging only, no aging), and the net saving without terminal credit '
          r'is ' + ', '.join(k(x) for x in (Cn['net_saving_without_credit_eur'], Bn['net_saving_without_credit_eur'],
                                             A['net_saving_without_credit_eur'])) + r'~k\euro{}.}',
          r'\label{fig:supp-soh-selected}', r'\end{figure}', '']
    # 0.75x
    rows75 = [by_id[p] for p in ('F3.2', 'F3.3', 'F3.4', 'F3.1')]
    L += [r'\subsection*{Price level 0.75' + r'$\times$}', '',
          'The paper reports the four fixed plans at 0.75$\\times$ the base flexibility prices (sensitivity summary '
          'and the price-level table of its appendix). Table~\\ref{tab:supp-075} gives their net savings with the '
          'rows of Table~\\ref{tab:supp-pairs} that hold the comparisons, operands and numerical terms.', '',
          r'\begin{table}[htbp]', r'\centering',
          r'\caption{Net saving of the four fixed plans at 0.75$\times$ the base flexibility prices (k\euro{}; '
          r'negative: a cost increase), with the row of Table~\ref{tab:supp-pairs}.}', r'\label{tab:supp-075}',
          r'\scriptsize', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}lrll@{}}', r'\toprule',
          r'Plan & Net saving & Class & Row \\', r'\midrule']
    for s in rows75:
        L.append(' & '.join([plan_text([r for r in S7_ROWS if r['row'] == s['operands'].split(' - ')[0]][0]['_label'],
                                       latex=True), fmt(-s['value'], 1, scale=1e3),
                             V8_CLASS_TXT[s['class']], s['no']]) + r' \\')
        check(f'v8_075::{s["id"]}', 'the 0.75x row is a comparison at record level 1.5 against no storage',
              s['price'] == 1.5 and lv(s['price']) == '0.75x')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    PROV['tables'].update({
        'tab:supp-savings-period-season': {'csv': 'S9_savings_by_period_and_season.csv', 'rows': 'every row'},
        'tab:supp-savings-network': {'csv': 'S9_dn_savings_by_network.csv', 'rows': 'every row'},
        'tab:supp-aging-selected': {'csv': 'S9_aging_selected_plan.csv', 'rows': 'every row'},
        'tab:supp-aging-selected-pairs': {'csv': 'S9_aging_selected_plan_pairs.csv', 'rows': 'every row'},
        'tab:supp-075': {'csv': 'S8_pairwise_comparisons.csv', 'rows': ', '.join(s['no'] for s in rows75)}})
    PROV['v8_quantities'] = V8_QUANT
    return '\n'.join(L) + '\n'


# ---- V8: terminology of the paper, agreement with results_v2, main ---------------------------------------------------
V8_TERMS = (('data-based', re.compile(r'data[- ]based', re.I)),
            ('price-taker / price taker', re.compile(r'price[- ]taker', re.I)),
            ('original submission', re.compile(r'original[- ]submission', re.I)),
            ('old price label as a level', re.compile(r'\btwice\b|\bthree times\b|(?<![\d.])[23](?:\.0)?'
                                                      r'(?:\$\\times\$|×|x\b)', re.I)))


# draft 2 (Planner ruling on the v8 draft report, agreed by the Expert): the scan is narrowed to price-level phrases --
# the three banned terms, a multiple applied to prices (twice / two times / three times / 2x / 3x followed within four
# words by "price(s)" within the same sentence: no '.' or ';' between) and the old level labels 2x / 3x themselves (never ordinary wording; the paper's levels are 0.5x,
# 0.75x, 1x and 1.5x). Ordinary "twice" / "three times" (e.g. "twice the largest difference") is not flagged.
V8D2_MULT = (r'(?:\b(?:twice|two\s+times|three\s+times)\b|(?<![\d.])[23](?:\.0)?\s*(?:times\b|\$\\times\$|×|x\b))'
             r'(?:[^\w.;]+\w+){0,4}?[^\w.;]+prices?\b')
V8D2_TERMS = (('data-based', re.compile(r'data[- ]based', re.I)),
              ('price-taker / price taker', re.compile(r'price[- ]taker', re.I)),
              ('original submission', re.compile(r'original[- ]submission', re.I)),
              ('multiple applied to prices', re.compile(V8D2_MULT, re.I)),
              ('old price label 2x / 3x', re.compile(r'(?<![\d.])[23](?:\.0)?(?:\$\\times\$|×|x\b)', re.I)))
# controls of the narrowed scan: every planted phrase is caught by the term named; no ordinary phrase is flagged
V8D2_SCAN_PLANTS = (('at twice the data-based prices', {'data-based', 'multiple applied to prices'}),
                    ('the price-taker cost', {'price-taker / price taker'}),
                    ('the formulation of the original submission', {'original submission'}),
                    ('at twice the base flexibility prices', {'multiple applied to prices'}),
                    ('three times these prices', {'multiple applied to prices'}),
                    ('at 2$\\times$ the base prices', {'multiple applied to prices', 'old price label 2x / 3x'}),
                    ('Expected-profile, 3x, price-level evaluations', {'multiple applied to prices',
                                                                       'old price label 2x / 3x'}))
V8D2_SCAN_ORDINARY = ('error allowance, twice the largest difference between a pair cost difference at the '
                      'stopping-rule depth and after 175 cycles', 'the resulting resolution threshold (three times the '
                      'larger range). Price levels are multiples of the base flexibility prices', 'determinate: the difference exceeds three times the larger settling range',
                      'half the base flexibility prices (0.5$\\times$)', 'at 0.75$\\times$ the base flexibility prices',
                      '1.5 times the base prices', 'the base prices (1$\\times$). The other price levels',
                      'initial penalties $\\times$1, $\\times$0.5, $\\times$2')


def v8_term_hits(text):
    return [(name, m.group(0)) for name, rx in (V8D2_TERMS if V8D2 else V8_TERMS) for m in rx.finditer(text)]


def v8d2_scan_controls():
    """draft 2: the narrowed scan catches every planted price-level phrase by the terms named and flags no ordinary
    phrase (task W-v8c item 4)."""
    caught = {p: sorted({n for n, _m in v8_term_hits(p)}) for p, _t in V8D2_SCAN_PLANTS}
    flagged = {p: v8_term_hits(p) for p in V8D2_SCAN_ORDINARY if v8_term_hits(p)}
    ok = all(set(caught[p]) == t for p, t in V8D2_SCAN_PLANTS) and not flagged
    check('v8d2_term_scan_controls', 'narrowed term scan: every planted price-level phrase caught by the terms named; '
          '"twice the largest difference", "three times the larger range" and the paper\'s own level wording not '
          'flagged', ok, {'caught': caught, 'flagged': flagged})
    return {'plants': caught, 'ordinary_flagged': flagged, 'terms': [[n, rx.pattern] for n, rx in V8D2_TERMS]}


def v8_cmp_v2(out):
    """every number of the v7 build is unchanged: the CSVs of this build against results_v2 (the CSVs of v6 and v7),
    cell by cell, through the renamed columns."""
    ref = os.path.join(DEFAULT_OUT, 'csv')

    def rd(p):
        with open(p, encoding='utf-8', newline='') as fh:
            return list(csv.DictReader(fh))
    pairs = [('S5_coordination_benchmark_starts.csv', 'S5_coordination_benchmark_starts.csv', None, {'arrangement'}),
             ('S5_coordination_benchmark_networks.csv', 'S5_coordination_benchmark_networks.csv', None, {'arrangement'}),
             ('S6_screening_half_base_prices.csv', 'S6_screening_data_based_prices.csv', None, set()),
             ('S6_screening_base_prices.csv', 'S6_screening_twice_data_based_prices.csv', None, set())]
    for mine, theirs, key, skip in pairs:
        a, b = rd(os.path.join(out, 'csv', mine)), rd(os.path.join(ref, theirs))
        bad = []
        for i, (ra, rb) in enumerate(zip(a, b)):
            for c, v in rb.items():
                if c in skip:
                    continue
                if ra.get(V8_RENAME.get(c, c)) != v:
                    bad.append((i, c, v, ra.get(V8_RENAME.get(c, c))))
        check(f'v8_unchanged::{mine}', f'{mine}: every cell of {theirs} (results_v2) unchanged (renamed columns '
              f'followed; names of the arrangements excepted)', len(a) == len(b) and not bad, bad[:10])
    a = {r['row']: r for r in rd(os.path.join(out, 'csv', 'S7_evaluation_record.csv'))}
    b = rd(os.path.join(ref, 'S7_evaluation_record.csv'))
    bad = []
    for rb in b:
        ra = a.get(rb['row'])
        if ra is None:
            bad.append((rb['row'], 'missing'))
            continue
        for c, v in rb.items():
            if c == 'in_paper_tables':
                continue
            if c == 'Pi_eur' and rb['model'] == 'Scenario set':
                if ra['priced_interface_mismatch_eur'] != v or ra['Pi_eur'] != '':
                    bad.append((rb['row'], c, v, ra['Pi_eur'], ra['priced_interface_mismatch_eur']))
                continue
            if ra.get(V8_RENAME.get(c, c)) != v:
                bad.append((rb['row'], c, v, ra.get(V8_RENAME.get(c, c))))
    check('v8_unchanged::S7_evaluation_record.csv', 'E1-E66: every cell of results_v2 unchanged (scenario-set Pi moved '
          'to the priced interface mismatch column; the paper-table names excepted)', not bad and len(b) == 66, bad[:10])
    a = {r['v7_no']: r for r in rd(os.path.join(out, 'csv', 'S8_pairwise_comparisons.csv'))}
    b = rd(os.path.join(ref, 'S8_pairwise_comparisons.csv'))
    bad, kept = [], 0
    for rb in b:
        ra = a.get(rb['no'])
        if ra is None:
            continue
        kept += 1
        for c in ('difference', 'difference_unit', 'relative_pct', 'V_pair_eur', 'nu_sum_eur', 'G_sum_eur',
                  'A_sum_eur'):
            if ra[c] != rb[c]:
                bad.append((rb['no'], c, rb[c], ra[c]))
        if rb['abs_dPi_eur'] != ra['abs_dPi_eur'] and not (ra['abs_dPi_eur'] == '' and rb['model'] == 'scenario set'):
            bad.append((rb['no'], 'abs_dPi_eur', rb['abs_dPi_eur'], ra['abs_dPi_eur']))
    check('v8_unchanged::S8_pairwise_comparisons.csv', 'every comparison kept from v7: difference, relative value and '
          'terms unchanged (scenario-set |dPi| moved to the priced interface mismatch)', not bad and
          kept == len(b) - len(V8_DROP), [kept, len(b), bad[:10]])


def v8_compile_test(out, scratch):
    os.makedirs(scratch, exist_ok=True)
    wrapper = '\n'.join([r'\documentclass{article}', r'\usepackage[a4paper,margin=1in]{geometry}',
                         r'\usepackage{booktabs}', r'\usepackage{longtable}', r'\usepackage{graphicx}',
                         r'\usepackage{amsmath}', r'\usepackage{amssymb}', r'\usepackage{array}',
                         r'\usepackage{caption}', r'\graphicspath{{' + os.path.abspath(os.path.join(out, 'figures'))
                         + '/}}', r'\renewcommand{\thesection}{S\arabic{section}}',
                         r'\renewcommand{\thetable}{S\arabic{table}}', r'\begin{document}', r'\setcounter{section}{4}']
                        + [r'\input{' + os.path.abspath(os.path.join(out, f)) + '}' for f in
                           ('s5.tex', 's6.tex', 's7.tex', 's8.tex', 's9.tex')] + [r'\end{document}', ''])
    wp = os.path.join(scratch, 'wrapper.tex')
    with open(wp, 'w') as fh:
        fh.write(wrapper)
    res = subprocess.run(['/opt/homebrew/bin/tectonic', '--only-cached', '--keep-logs', '--outdir', scratch, wp],
                         capture_output=True, text=True)
    log = open(os.path.join(scratch, 'wrapper.log'), encoding='utf-8', errors='replace').read() \
        if os.path.isfile(os.path.join(scratch, 'wrapper.log')) else ''
    errors = len(re.findall(r'^! ', log, re.M))
    undef = re.findall(r"(?:Reference|Citation) `([^']+)' on page \d+ undefined", log)
    overfull = [float(x) for x in re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide\)', log)]
    info = {'exit_code': res.returncode, 'latex_errors': errors, 'undefined_references': sorted(set(undef)),
            'overfull_hbox_pt': overfull, 'pages': re.findall(r'Output written on [^(]+\((\d+) pages?', log)}
    check('compile_test', 'tectonic compiles the five fragments: exit 0, zero LaTeX errors, no undefined reference',
          res.returncode == 0 and errors == 0 and not undef,
          info if res.returncode == 0 else dict(info, stderr_tail=res.stderr[-1500:]))
    return info


def main_v8(a):
    global NUM_HEAD
    out = a.out or (V8_REV_OUT[(V8, 4)] if V8D4 else V8_REV_OUT[(V8, 3)] if V8D3 else V8_OUT_AT[V8])
    if os.path.exists(out) and set(os.listdir(out)) - {'logs'}:
        print(f'REFUSED: {out} exists and holds more than the logs directory; nothing written', flush=True)
        return 2
    print(f'git HEAD {subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}; '
          f'v8 at {V8}', flush=True)
    PROV['schema'] = 'supplement_v8_results_provenance_v1'
    PROV['v8'] = {'manuscript_rev': V8, 'location_column_status': V8_LOCATION_STATUS}
    if V8D3:
        PROV['v8']['draft'] = 'final' if V8_FINAL else 4 if V8D4 else 3
    if V8_FINAL:
        PROV['v8']['final'] = {'commit_given': a.v8_final_at, 'commit_full': V8_FINAL_FULL,
                               'configuration_of': V8_FINAL_BASE,
                               'numbering': 'section titles and table labels of the 31667b4 map; heading lines recorded, '
                                            'not compared'}
    ms_load()                                   # MS_HEAD: the record of the build, as v6 / v7
    os.makedirs(os.path.join(out, 'csv'), exist_ok=True)
    v8_base()
    PROV['v8']['base_level_multiplier'] = dict(V8_BASE)
    s5 = build_s5(out)
    s6 = build_s6(out)
    rows = build_s7(out)
    compared = v4_agreement_s7()
    write_s7_csv(out, compared)
    s7 = v8_s7_latex(rows)
    print(f'S5-S7 built: {len(rows)} rows', flush=True)
    build_s8(out)
    v8_s8_v7_numbering()
    NUM_HEAD = V8                               # the paper at V8: numbering and every location
    num_load()
    if V8D2:    # the Expert: the numbering at a71ec3e / 31667b4 is identical to the 0094530 map
        e0, e1 = NUM_EXPECTED['0094530'], NUM_EXPECTED[V8]
        check(f'v8_numbering_identical_to_0094530@{V8}', 'section numbers and titles and table numbers, labels and '
              'sections at this commit = the 0094530 map (lines of the headings excepted)',
              {k: v[0] for k, v in e0['sections'].items()} == {k: v[0] for k, v in e1['sections'].items()} and
              e0['tables'] == e1['tables'] and {k: v[0] for k, v in NUM_HEADINGS.items() if k in e1['sections']} ==
              {k: v[0] for k, v in e1['sections'].items()})
    v8_s8_transform()
    s8 = v8_s8_csv_and_latex(out)
    print(f'S8 built: {len(S8)} comparisons', flush=True)
    s9 = build_s9(out)
    print('S9 built', flush=True)
    # quantities stated with the comparisons (v7, at MS_HEAD): located again at V8 where the paper still states them
    for cid, anchor, w, val_, unit in (
            ('sp_selected_nu', 'the range of $F$ over the last ten cycles of its scenario evaluation is 1.9', '1.9',
             find_row(model='Scenario set', label=SEL)['nu_eur'], 'keur'),
            ('sp_mismatch_max_low', 'The largest interface active-power mismatch settles at 110', '110',
             min(r['interface_mismatch_max_kW'] for r in S7_ROWS if r['model'] == 'Scenario set'), 'kw'),
            ('sp_mismatch_max_high', 'The largest interface active-power mismatch settles at 110', '124',
             max(r['interface_mismatch_max_kW'] for r in S7_ROWS if r['model'] == 'Scenario set'), 'kw'),
            ('sp_mismatch_rms_low', 'The largest interface active-power mismatch settles at 110', '2.6',
             min(r['interface_mismatch_rms_kW'] for r in S7_ROWS if r['model'] == 'Scenario set'), 'kw'),
            ('sp_mismatch_rms_high', 'The largest interface active-power mismatch settles at 110', '3.8',
             max(r['interface_mismatch_rms_kW'] for r in S7_ROWS if r['model'] == 'Scenario set'), 'kw')):
        v8_quant(cid, anchor, w, val_, unit, {'formula': 'S7 scenario-set rows'})
    acc = ACCOUNTING_V2
    for cid, anchor, w, key, unit in (
            ('campaign_evaluations', 'The main computational campaign comprised 110 plan evaluations', '110',
             '/blocks/a/totals/n_evaluations_run', 'x'),
            ('campaign_runs', 'The main computational campaign comprised 110 plan evaluations', '30',
             '/blocks/a/totals/n_launches', 'x'),
            ('campaign_hours', 'The main computational campaign comprised 110 plan evaluations', '106.6',
             '/blocks/a/totals/launch_wall_h_sum', 'x'),
            ('completion_hours', 'Four further evaluations to complete', '4.4', '/blocks/c/totals/launch_wall_h_sum',
             'x')):
        v, p = src(acc, key)
        v8_quant(cid, anchor, w, float(v), unit, p)
    v, p = src(acc, '/blocks/c/totals/n_evaluations_run')
    check('v8_completion_count', 'the completion block holds the four evaluations of S7 (Four further evaluations)',
          v == 4 == sum(1 for r in S7_ROWS if r['_key'][0] == 'complete'), v)
    for lvl, w in ((1.0, '665.2'), (1.5, '749.4'), (2.0, '812.0'), (3.0, '875.8')):
        r = find_row(price=lvl, label=X0) if lvl != 2.0 else find_row(price=2.0, label=X0, fam='pilot')
        v8_quant(f'x0_total_{lvl}', 'Without storage, total cost (M\\euro{})', w, r['F_eur'], 'meur',
                 {'formula': f'F of S7 row {r["row"]}'})
    for cid, anchor, w, val_, unit in (
            ('bench_q_coordinated', '& 653.9 & ---   & 0.7', '653.9', BENCH_VALUES['q_coord'][0], 'meur'),
            ('bench_q_independent', '& 744.8 & 90.9  & 808.3', '744.8',
             [r for r in BENCH_VALUES['rows'] if r['arrangement'] == 'Price-taker NRF' and
              r['lowest_of_starts'] == 'yes'][0]['Q_eur'], 'meur'),
            ('bench_q_passive', '& 895.0 & 241.2 & 983.0', '895.0',
             [r for r in BENCH_VALUES['rows'] if r['arrangement'] == 'Passive NRF' and
              r['lowest_of_starts'] == 'yes'][0]['Q_eur'], 'meur'),
            ('bench_curtailment_passive', '& 895.0 & 241.2 & 983.0', '983.0',
             [r for r in BENCH_VALUES['rows'] if r['arrangement'] == 'Passive NRF' and
              r['lowest_of_starts'] == 'yes'][0]['curtailed_res_GWh'], 'gwh')):
        v8_quant(cid, anchor, w, val_, unit, {'formula': 'S5 rows (lowest start of each static arrangement)'})
    for pid in ('C1', 'C2'):
        s = [x for x in S8 if x['id'] == pid][0]
        m_, e_ = f"{s['terms']['relative']:.0e}".split('e')
        relw = f'{int(m_)}\\times10^{{{int(e_)}}}'
        for anchor in ('coordinated operation costs exceed the corresponding centralized multi-period AC OPF costs',
                       'The coordinated costs exceed the corresponding centralized costs by 16.7'):
            n = num_locate('main.tex', anchor, relw)
            check(f'v8_quantity::{pid}_relative:{n["line"]}', f'relative difference written as {relw}',
                  n['entry'] is not None)
            V8_QUANT.append({'id': f'{pid}_relative', 'value': s['terms']['relative'], 'written': relw,
                             'line': n['line'], 'entry': n['entry'], 'agrees': n['entry'] is not None})
    PROV['v8_quantities'] = V8_QUANT
    texts = {}
    for name, txt in (('s5.tex', s5), ('s6.tex', s6), ('s7.tex', s7), ('s8.tex', s8), ('s9.tex', s9)):
        lead = ''.join(x + '\n' for x in S12_LAYOUT[V8][0]) if name == 's8.tex' else ''
        assert txt.startswith(lead)
        first, rest = txt[len(lead):].split('\n', 1)
        txt = lead + first + '\n' + EURO_PROVIDE + '\n' + rest
        texts[name] = txt
        with open(os.path.join(out, name), 'w', encoding='utf-8') as fh:
            fh.write(txt)
        check(f'fragment_starts_with_section::{name}', 'fragment starts with \\section{', txt[len(lead):]
              .startswith('\\section{'))
        check(f'no_hard_coded_table_number::{name}', 'no hard-coded "Table S<n>"',
              not re.search(r'(Table|Section|Sect\.|Figure)s?[~ ]?S\d', txt))
        qp = quote_paren_faults(txt)
        check(f'quotes_and_parentheses_balanced::{name}', 'every line balances its LaTeX quotes and parentheses',
              not qp, qp[:10])
    terminology_check(out)
    hits = {n: v8_term_hits(t) for n, t in texts.items() if v8_term_hits(t)}
    check('v8_terms_absent', 'no "data-based", "price-taker", "original submission" or old price label as a level in '
          'any v8 fragment', not hits, hits)
    if V8D2:
        PROV['v8_term_scan'] = v8d2_scan_controls()
    if V8D3:    # ruling R1: record_price_multiplier described only as a record-identifier lookup, in every CSV
        descs = {f: c.get('record_price_multiplier') for f, c in ((f, v['columns']) for f, v in PROV['csv'].items())
                 if 'record_price_multiplier' in c}
        bad = {f: d for f, d in descs.items() if d != V8D3_DESC_PRICE}
        mult = {f: [n for n, d in v['columns'].items() if re.search(r'multiplied by 2|divided by|x 2\b|\u00d7 ?2\b', d or '')]
                for f, v in PROV['csv'].items()}
        check('v8d3_r1_price_identifier', 'ruling R1: record_price_multiplier described as the record-identifier lookup '
              '(1.0 / 1.5 / 2.0 / 3.0 = 0.5x / 0.75x / 1x / 1.5x) in every CSV that has it; no column description says '
              'prices are multiplied by 2 or the level is a multiplier divided by 2',
              len(descs) == 4 and not bad and not any(mult.values()),
              {'files': sorted(descs), 'bad': bad, 'multiplier_wording': {k: v for k, v in mult.items() if v}})
    v8_cmp_v2(out)
    summary = {'s7_rows': len(rows), 's8_n': len(S8), 's8_new': sum(1 for s in S8 if s.get('v8_new')),
               's8_dropped_from_v7': sorted(V8_DROP), 's6_rows': {str(k): len(v) - 1 for k, v in
                                                                  S6_INFO['tables'].items()},
               'location_column_status': V8_LOCATION_STATUS, 'v8_quantities': len(V8_QUANT)}
    if a.compile_test:
        summary['compile_test'] = v8_compile_test(out, a.compile_test)
    GUARD.verify(0)
    check('zero_solves', 'SolveProfileGuard verified at 0 solves; pickle blocked and never called',
          GUARD.counts['permitted_solve'] == 0 and GUARD.counts['blocked_solve'] == 0 and
          PICKLE_COUNTS == {'load': 0, 'loads': 0}, {'guard': GUARD.counts, 'pickle': PICKLE_COUNTS})
    PROV['inputs']['files_sha256'] = dict(sorted(SHA.items()))
    PROV['tables'].update({
        'tab:supp-benchmark-starts': {'csv': 'S5_coordination_benchmark_starts.csv', 'rows': 'every row'},
        'tab:supp-benchmark-networks': {'csv': 'S5_coordination_benchmark_networks.csv', 'rows': 'every row'},
        'tab:supp-screening-half-base': {'csv': V8_S6_NAME[1.0], 'rows': 'every row'},
        'tab:supp-screening-base': {'csv': V8_S6_NAME[2.0], 'rows': 'every row'},
        'tab:supp-record-costs': {'csv': 'S7_evaluation_record.csv', 'cells': 'row, plan, aging/terminal_credit, '
                                  'F_eur, I_eur, Q_eur, C_salvage_eur (k EUR)'},
        'tab:supp-record-terms': {'csv': 'S7_evaluation_record.csv', 'cells': 'row, plan, k_star, nu_eur, Pi_eur, '
                                  'A_eur, G_eur, gates_passed'},
        'tab:supp-record-scenario': {'csv': 'S7_evaluation_record.csv', 'cells': 'interface_mismatch_max_kW, '
                                     'interface_mismatch_rms_kW, interface_mismatch_max_dn_node, '
                                     'priced_interface_mismatch_eur'},
        'tab:supp-pairs': {'csv': 'S8_pairwise_comparisons.csv', 'cells': 'no, comparison + operands, difference, '
                           'V_pair_eur or the terms, class, where_in_paper' + ('' if V8_FINAL else ' (provisional)')}})
    PROV['summary'] = summary
    PROV['formulas'] = {
        'F': 'F = I + Q - C_Salvage (I + Q where the credit is not in the objective)',
        'net_saving': 'net saving of the paper = F(no storage) - F(x) = -dF against no storage',
        'price_level': 'paper level = record multiplier / base-level multiplier (2)',
        'V_pair': 'V = nu(x) + nu(y) + |Pi(x) - Pi(y)| + G(x) + G(y) (search policy v_pair)',
        'class_ev': 'frozen settled rule: |dF| >= R, V <= R/4, A(x) + A(y) <= R/2, limits pass; reporting: '
                    'unresolved if ||dF| - R| <= 3000; improvement dF <= -R; worse dF >= R; else indistinguishable; '
                    'indistinguishable and unresolved reported as not significant',
        'class_step': 'same plan under two settings: resolved iff |difference| >= R + 3000, V <= R/4, limits met',
        'class_exit': 'worse if dF >= R + allowance; candidate if dF <= -R + allowance; else unresolved; allowance = '
                      'max(eps_F, delta_x + delta_0), delta = largest one-cycle change of F over the ten cycles ending '
                      'at the stopping-rule cycle',
        'value': 'Value = Q(no storage) - Q(x) + C_Salvage(x)'}
    with open(os.path.join(out, 'provenance.json'), 'w', encoding='utf-8') as fh:
        json.dump(PROV, fh, indent=1, sort_keys=True, default=str)
        fh.write('\n')
    n_ok = sum(1 for c in CHECKS if c['ok'])
    with open(os.path.join(out, 'checks.json'), 'w', encoding='utf-8') as fh:
        json.dump({'schema': 'supplement_v8_results_checks_v1', 'n_checks': len(CHECKS), 'n_ok': n_ok,
                   'all_ok': n_ok == len(CHECKS), 'summary': summary, 'checks': CHECKS}, fh, indent=1, sort_keys=True,
                  default=str)
        fh.write('\n')
    print(f'checks {n_ok}/{len(CHECKS)}', flush=True)
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return 0 if n_ok == len(CHECKS) else 3


# ======================================================================================================================
#  results_v8: supplement v9 DRAFT 2 (--v9-draft2, task W-v9b; author order of 2026-12-19, supplement v9 stage 2).
#  Sections S5-S8 with the text of the external proposal JES_S5-S8 (manuscript_review/supplement_v9_proposals/
#  JES_S5-S8_proposal.zip). Every table environment of the committed v8 results part (manuscript_review/supplement_v8/
#  parts/results) is kept verbatim, the re-worded captions apart (each old caption replaced exactly once); Table S12's
#  location column (header "Related result") and the column where_in_paper of S8_pairwise_comparisons.csv come from a
#  versioned map CSV (--locmap, default V9D2_LOCMAP, the proposal-derived map), so a separately audited map can be
#  substituted without code changes; the new S5_centralized_cost_check.csv is extracted from the records (OLD_CHECK,
#  CALIB; their sha256 checked against the v8 part's provenance) and checked against Table B.1 of main.tex at V9D2_REV;
#  every other CSV, every figure and s9.tex are copied byte for byte from the v8 part. The values in the new prose are
#  read from the v8 part's CSVs, the accounting record, the search records and the records above, never typed; the
#  prose itself is the proposal's (checked byte for byte against the proposal's fragments when the map is the
#  proposal's). Off by default: no other mode reaches main_v9_draft2. ZERO SOLVES (the guard of this script).
# ======================================================================================================================
V9D2_REV = '43f4a56'
V9D2_OUT = os.path.join('manuscript_review', 'supplement_v9_build', 'parts', 'results_v8')
V9D2_SRC = os.path.join('manuscript_review', 'supplement_v8', 'parts', 'results')
V9D2_LOCMAP = os.path.join('manuscript_review', 'supplement_v9_build', 's12_location_map_draft2_proposal.csv')
V9D2_LOCMAP_COLS = ['no', 'location_v8', 'location', 'source', 'source_sha256']
V9D2_PROPOSAL = os.path.join('manuscript_review', 'supplement_v9_proposals', 'JES_S5-S8_proposal.zip')
V9D2_PROPOSAL_SHA = 'e34a0fb2e0fa95461b0f6d4acbec75c87b5db2982b313ec018951f1b64077e7e'
V9D2_CENTRAL = 'S5_centralized_cost_check.csv'
V9D2_S8 = 'S8_pairwise_comparisons.csv'
V9D2_LOC_COL = 'where_in_paper'
V9D2_FRAGS = ('s5.tex', 's6.tex', 's7.tex', 's8.tex')
V9D2_TITLES = {'s5.tex': ('Coordination benchmark', 'Coordination and Centralized AC-OPF Benchmark'),
               's6.tex': ('Screening results', 'Investment Screening and Initialization'),
               's7.tex': ('Evaluation record', 'Investment Evaluation Results'),
               's8.tex': ('Pairwise comparisons', 'Investment Comparisons and Numerical Assessment')}
V9D2_CAPTIONS = {     # label -> the new caption (the old one is read from the v8 fragment and replaced once)
    'tab:supp-benchmark-starts': 'Operating cost and renewable curtailment by solver start. The asterisk marks the '
                                 'lowest unrounded cost among the three starts for each static arrangement. Percentage '
                                 'increases use coordinated operation as the reference.',
    'tab:supp-benchmark-networks': 'Operating costs by network and contributions to the increase over coordinated '
                                   'operation. Each static arrangement uses its lowest-cost start.',
    'tab:supp-screening-half-base': 'Screening at half the base flexibility prices ($0.5\\times$). Costs in euros at '
                                    'the stopping cycle.',
    'tab:supp-screening-base': 'Screening at the base flexibility prices ($1\\times$). Costs in euros at the stopping '
                               'cycle.',
    'tab:supp-record-costs': 'Investment evaluations at cycle 300. A dagger identifies an evaluation used in a table of '
                             'the article.',
    'tab:supp-record-terms': 'Stopping cycles and numerical checks for the evaluations in '
                             'Table~\\ref{tab:supp-record-costs}.',
    'tab:supp-record-scenario': 'TN--DN active-power mismatch at cycle 300 for the nine joint scenarios at base '
                                'prices. The DN column identifies the largest mismatch.',
    'tab:supp-pairs': 'Comparisons and numerical checks. Cost differences are in k\\euro{} and numerical checks in '
                      'euros unless otherwise indicated. The final column points to related results, which may be '
                      'rounded or aggregated.'}
V9D2_ENV_RX = re.compile(r'\\begin\{table\}\[htbp\]\n.*?\\end\{table\}|'
                         r'\{\\scriptsize\\setlength\{\\tabcolsep\}\{[0-9.]+pt\}\n\\begin\{longtable\}.*?'
                         r'\\end\{longtable\}\}', re.S)
V9D2_ENV_COUNTS = {'s5.tex': 2, 's6.tex': 2, 's7.tex': 3, 's8.tex': 1}
V9D2_S12_HEAD = ('No. & Comparison & $\\Delta$ (k\\euro{}) & $V$ or terms (\\euro{}) & Class & @COLUMN@ \\\\')
V9D2_LOC_DESC = ('related result in the paper, as in the last column of Table S12 ("Related result"): sections, tables '
                 'or appendices of the paper, or the supporting data of this supplement, where a related result is '
                 'reported, possibly rounded or aggregated; it points to related results and is not an exhaustive '
                 'index of every place where the paper uses the comparison')
V9D2_CENTRAL_COLS = ['year', 'season', 'scenario_count', 'flexibility_price_factor', 'centralized_EUR_day',
                     'coordinated_EUR_day', 'coordinated_minus_centralized_EUR_day', 'relative_difference',
                     'coordination_cycles', 'discounted_block_weight', 'discounted_difference_EUR']
V9D2_CENTRAL_DESC = {
    'year': 'representative year',
    'season': 'representative day (season)',
    'scenario_count': 'number of joint scenarios of the comparison: 1 = the single realization of the coordination '
                      'benchmark (as Tables S5 and S6), 9 = the nine joint scenarios (expected daily cost)',
    'flexibility_price_factor': 'flexibility-price level as a multiple of the base flexibility prices (0.5 = half the '
                                'base prices, 0.5x)',
    'centralized_EUR_day': 'daily operating cost of the centralized multi-period AC OPF (one model of the TN and the '
                           'three DNs), EUR per representative day before weighting and discounting; single '
                           'realization: generation and demand-flexibility cost, numerical penalties excluded; nine '
                           'scenarios: expected operating cost excluding interface settlements',
    'coordinated_EUR_day': 'daily operating cost of coordinated (TSO-DSO) operation, same convention as '
                           'centralized_EUR_day; nine scenarios: the coordinated cost of the block at coordination_cycles '
                           'divided by discounted_block_weight',
    'coordinated_minus_centralized_EUR_day': 'coordinated_EUR_day - centralized_EUR_day, before rounding (EUR per '
                                             'representative day); positive = coordinated operation costs more',
    'relative_difference': 'coordinated_minus_centralized_EUR_day / centralized_EUR_day (a fraction, not a '
                           'percentage)',
    'coordination_cycles': 'coordination cycle of the coordinated evaluation at which its cost was taken (nine-scenario '
                           'rows); empty for the single-realization rows, whose coordinated costs are those of the '
                           'settled coordinated evaluation of Table S5',
    'discounted_block_weight': 'weight w_{y,d} = Y_y D_d (1 + r)^-(y - y_0) of the representative day d in year y, as '
                               'in the objective of the paper: calendar years represented by y times days represented '
                               'by d times the discount factor of the representative year (r = 2 %, y_0 = 2025); '
                               'nine-scenario rows only',
    'discounted_difference_EUR': 'coordinated_minus_centralized_EUR_day x discounted_block_weight: the difference in '
                                 'EUR of total discounted cost (nine-scenario rows only; D69 and D70 of Table S12)'}
V9D2_SEASONS = ('Spring', 'Summer', 'Autumn', 'Winter')
V9D2_WORDS = {3: 'three', 4: 'four', 6: 'six'}
# ---- revision 2 of draft 2 (--v9-draft2-rev 2, task W-v9e). Every change against revision 1 (W-v9b) is declared here
# and checked where it is made; nothing else may change. (1) the location map: the audited map of W-v9c with the author
# rulings of 2026-12-19 (Table S12 cell = column location, LaTeX; S8 CSV where_in_paper = column location_csv, the same
# text with every Table~\ref{label} written "Table~S<n>" (the CSV tilde style), n from the .aux of the committed
# draft 1, numbering = v8's);
# (2) the author's authorized exception to v8 field preservation (2026-12-19), D71 only: other_terms.per_day_eur
# negated to coordinated - centralized (Table B.1 convention; difference = the largest absolute value, unchanged) and
# written_in_paper distinguishing the Table B.1 value from the bound of Section 4.5; (3) the Planner corrections C4-C8
# of the proposal wording; (4) the CSV column discounted_block_weight renamed operating_cost_weight (C7; values
# unchanged).
V9D2R2_LOCMAP = os.path.join('manuscript_review', 'supplement_v9_build', 's12_location_map_draft2_final.csv')
V9D2R2_LOCMAP_COLS = ['no', 'location_v8', 'location_audited', 'location', 'location_csv', 'basis', 'source',
                      'source_sha256']
V9D2R2_AUDITED = os.path.join('manuscript_review', 'supplement_v9_s12_location_audit_43f4a56',
                              's12_location_map_draft2_audited.csv')
V9D2R2_AUX = os.path.join('manuscript_review', 'supplement_v9_draft1_43f4a56', 'logs', 'supplement.aux')
V9D2R2_RULING = 'author ruling 2026-12-19 (TASKS.md, Supplement v9 stage 2)'
# S12 reference form = candidate B {\let\bfseries\relax\ref{label}} (Planner ruling on the W-v9e review, TASKS 93b00e14).
V9D2R2_REF = '{\\let\\bfseries\\relax\\ref{%s}}'
V9D2R2_REF_RX = r'Table~\{\\let\\bfseries\\relax\\ref\{([^}]+)\}\}'
V9D2R2_OVERRIDES = {     # no -> (Table S12 cell, S8 CSV where_in_paper); every other row = audited_tex in both
    **{f'D{i}': ('Table~' + V9D2R2_REF % 'tab:supp-savings-period-season' + '; Tables~6, C.2',
                 'Table~S13; Tables~6, C.2') for i in (23, 24, 25, 26)},
    **{f'D{i}': ('Supporting data (Table~' + V9D2R2_REF % 'tab:supp-record-costs' + ')', 'Supporting data (Table~S9)')
       for i in (53, 54, 55, 56, 57)},
    **{f'D{i}': ('4.5, App.~B.2, Table~B.1', '4.5, App.~B.2, Table~B.1') for i in (69, 70, 71)}}
V9D2R2_D71 = {'no': 'D71', 'key': 'per_day_eur',
              'per_day_eur': {'Spring': -0.12454068881925195, 'Summer': 0.01614972235984169,
                              'Autumn': 0.001042967283865437, 'Winter': 0.010822696815012023},
              'difference': '0.12454068881925195',
              'written_in_paper': ('0.12', '-0.125; never exceeded 0.13'),
              'cells': ('other_terms', 'written_in_paper')}
V9D2R2_WEIGHT_COL = ('discounted_block_weight', 'operating_cost_weight')
V9D2R2_CENTRAL_COLS = [V9D2R2_WEIGHT_COL[1] if c == V9D2R2_WEIGHT_COL[0] else c for c in V9D2_CENTRAL_COLS]
V9D2R2_CENTRAL_DESC = {(V9D2R2_WEIGHT_COL[1] if k == V9D2R2_WEIGHT_COL[0] else k):
                       v.replace(V9D2R2_WEIGHT_COL[0], V9D2R2_WEIGHT_COL[1]) for k, v in V9D2_CENTRAL_DESC.items()}
V9D2R2_CENTRAL_DESC[V9D2R2_WEIGHT_COL[1]] = 'operating-cost ' + V9D2_CENTRAL_DESC[V9D2R2_WEIGHT_COL[0]]
V9D2R2_LITERALS = {'C5': 'three', 'C6': '13.9', 'C7': ('455', '373.258')}   # the values the task states, checked
# (5) the strict same-plan boundary (author ruling 2026-12-19; task W-v9f; v9 reporting only): a comparison of the same
# plan under two settings is resolved iff |difference| > R + 3 kEUR (exactly 13 kEUR stays unresolved: the inclusive
# reporting margin of App. A.5), V <= R/4 and the limits met (v9_step_class). The v9 path classifies the twelve
# same-plan comparisons (S8 rows noted "same plan", Table S16 pairs) with v9_step_class and checks that no class
# changes; every v9-emitted text stating the rule says the strict form (the six S8 notes below, the provenance strings of
# V9D2R2_PROV_STRINGS, one sentence of s9.tex). (6) the order of the D-numbers: numbered as in supplement v8, not the
# order of first appearance in the revised article (Planner ruling, W-v9e review; 14 inversions at 43f4a56).
V9D2R2_STRICT = 'author ruling 2026-12-19 (strict same-plan boundary; TASKS.md, Supplement v9 stage 2)'
V9D2R2_RULE = 'resolved iff |difference| > R + 3 kEUR (i.e. outside the inclusive reporting margin), V <= R/4 and the ' \
              'limits met'
_V9D2R2_NOTE_SAV = ('same plan under two aging settings: resolved = |difference| >= R + 3 kEUR with V <= R/4 and the '
                    'limits met; percentage of the operating savings without aging',
                    f'same plan under two aging settings: {V9D2R2_RULE}; percentage of the operating savings without '
                    'aging')
_V9D2R2_NOTE_VAL = ('same plan under two aging settings: resolved = |difference| >= R with V <= R/4 and the limits met; '
                    'percentage relative to the value without aging',
                    f'same plan under two aging settings: {V9D2R2_RULE}; percentage relative to the value without '
                    'aging')
V9D2R2_NOTES = {**{k: _V9D2R2_NOTE_SAV for k in ('D2', 'D42', 'D43')},
                **{k: _V9D2R2_NOTE_VAL for k in ('D44', 'D96', 'D97')}}
V9D2R2_ORDER = 'numbered as in Supplement v8 (D1, D2, ...); the order follows v8, not the order of first appearance ' \
               'in the revised article'
V9D2R2_PROV_STRINGS = (    # (where, old string, new string, occurrences): exact whole-string replacements in provenance
    ('csv/S8_pairwise_comparisons.csv/rows/*/class/formula',
     'classes of the paper; not significant = indistinguishable (|dF| < R) or unresolved (within 3 kEUR of R, or a '
     'criterion not met); resolved (same plan, two settings) = |difference| >= R + 3 kEUR, V <= R/4, limits met',
     'classes of the paper; not significant = indistinguishable (|dF| < R) or unresolved (within 3 kEUR of R, '
     'inclusive, or a criterion not met); resolved (same plan, two settings) = |difference| > R + 3 kEUR (outside the '
     'inclusive reporting margin), V <= R/4, limits met', 100),
    ('csv/S8_pairwise_comparisons.csv/columns/no',
     'comparison number (D1, D2, ...), in order of first appearance in the paper',
     f'comparison number, {V9D2R2_ORDER}', 1),
    ('csv/S8_pairwise_comparisons.csv/rows/*/no/formula', 'row number, in order of first appearance in the paper',
     f'row number, {V9D2R2_ORDER}', 100),
    ('csv/S9_aging_selected_plan_pairs.csv/columns/class',
     'resolved: |difference| >= R + 3 kEUR with V <= R/4 and the evaluation limits met; else not significant',
     'resolved: |difference| > R + 3 kEUR (i.e. outside the inclusive reporting margin) with V <= R/4 and the '
     'evaluation limits met; else not significant', 1),
    ('csv/S9_aging_selected_plan_pairs.csv/rows/*/class/formula',
     'resolved iff |difference| >= R + 3 kEUR, V <= R/4 and the limits met', V9D2R2_RULE, 6),
    ('formulas/class_step', 'same plan under two settings: resolved iff |difference| >= R + 3000, V <= R/4, limits met',
     'same plan under two settings: resolved iff |difference| > R + 3000 (outside the inclusive reporting margin '
     '||difference| - R| <= 3000), V <= R/4, limits met', 1))
V9D2R2_S9_EDIT = ('A comparison of the same plan under two settings is resolved when $|\\Delta| \\ge R + 3$~k\\euro{}, ',
                  'A comparison of the same plan under two settings is resolved when $|\\Delta| > R + 3$~k\\euro{}, ')
# ---- revision 3 of draft 2 (--v9-draft2-rev 3, task W-v9g; author order of 2026-12-19 for revision 3, TASKS.md
# "Stage 2 revision 3"). Built as revision 2 plus exactly these declared changes, checked where they are made and
# against the committed revision-2 part (V9D2_OUT, results_v8, never overwritten): (1) the reader-facing description of
# the D-numbering is the author's sentence V9D2R3_ORDER (the relation to supplement v8 stays in internal documentation:
# the provenance's v9_draft2 block and the record's v9_info); (2) written_in_paper refreshed against main.tex at 43f4a56
# (the 40 rows of the W-v9e trace and the extensions D6, D42, D90, D96 listed in V9D2R3_EXTENSIONS) and the new last
# column paper_status (reported / derived / supplement_only) for all 100 rows, every item checked at the row's mapped
# location in main.tex at 43f4a56 (V9D2R3_NUMBERING: the line ranges of W-v9c's audit), every derived value recomputed
# from its printed items within the printed precision, every supplement-only value checked in the cited supplement
# table and absent from main.tex; (3) the D19 operand description (E23 - E14) / I(E23) -> (E14 - E23) / I(E23) (the
# stored value is 100 (F(E14) - F(E23)) / I(E23); in the CSV, in Table S12 and in the provenance). No number, class or
# other cell changes.
V9D2R3_OUT = os.path.join('manuscript_review', 'supplement_v9_build', 'parts', 'results_v9d2r3')
V9D2R3_ORDER_TASK = 'author order of 2026-12-19 for revision 3 (TASKS.md, Supplement v9 stage 2, "Stage 2 revision 3")'
V9D2R3_ORDER = ('Each comparison is assigned a unique identifier (D1–D100) that is used consistently throughout the '
                'supplementary material and accompanying data files.')
V9D2R3_STATUS_COL = 'paper_status'
V9D2R3_STATUSES = ('reported', 'derived', 'supplement_only')
V9D2R3_NUMBERING = (os.path.join('manuscript_review', 'supplement_v9_s12_location_audit_43f4a56',
                                 'ms_numbering_43f4a56.csv'),
                    '')     # sha256 checked against the committed file at run time (recorded in the provenance)
V9D2R3_COL_DESC = {
    'no': f'comparison number. {V9D2R3_ORDER}',
    'written_in_paper': 'the items printed in the revised article (43f4a56) for this comparison, separated by "; " '
                        '(numbers and words as printed, LaTeX markup removed), found at the locations of '
                        'where_in_paper: with paper_status reported, the value or statement as printed; with derived, '
                        'the printed quantities or statement from which the value follows; empty with supplement_only',
    V9D2R3_STATUS_COL: 'how the revised article (43f4a56) reports the value: reported = the article prints the value '
                       'at the precision shown, or prints the statement; derived = the article does not print the '
                       'value, but it follows from quantities or a statement the article prints (listed in '
                       'written_in_paper); supplement_only = the value is printed only in this supplementary material '
                       '(written_in_paper empty)'}
# no -> (paper_status, written_in_paper at revision 3, derivation). Rows not listed: reported, the revision-2 text.
# Derived rows: 'calc' recomputes the row's value from the printed items p (interval arithmetic over the printed
# precision); 'rel' likewise for relative_pct; 'scale' converts the stored value to the printed unit.
V9D2R3_SUPP = 'supplement_only'
V9D2R3_WIP = {
    'D1': ('reported', '182.4', None), 'D16': ('reported', '131.8', None),
    'D19': ('derived', '182.4; 944.7', '100 x 182.4 / 944.7: net saving / investment cost of the selected plan (Table 5)'),
    'D20': ('reported', '+2.7; 2.7; below the comparison threshold', None),
    'D21': ('reported', '12.8; unresolved', None),
    **{f'D{i}': (V9D2R3_SUPP, '', None) for i in (23, 24, 25, 26, 53, 54, 55, 56, 57)},
    'D27': ('derived', '62', '100 - 62: the ADNs at nodes 7 and 9 account for approximately 62 % of the savings in '
                             'flexibility procurement (4.2); the three ADNs are at nodes 5, 7 and 9'),
    'D43': ('reported', '98.9', None),
    'D45': ('reported', '-238.5; 238.5; increase total planning costs', None),
    'D46': ('reported', '-49.6; none of the four investment configurations examined recovers its investment cost', None),
    'D47': ('reported', '408.4; more than doubles', None),
    'D49': ('reported', '234.5; remains economically attractive under all conventions examined', None),
    'D50': ('reported', '390.1; remains economically attractive under all conventions examined', None),
    'D51': ('reported', '85.7', None), 'D52': ('reported', '22.7', None),
    'D58': ('derived', '408.4; 407.2; still offers no discernible economic advantage',
            '408.4 - 407.2: net savings at 1.5x of the selected plan and of the 1.25 MVA alternative (Table C.1)'),
    'D59': ('derived', '408.4; 83.3', '408.4 - 83.3: net savings at 1.5x of the selected plan and of the 0.25 MVA/1 MWh '
                                      'unit at node 7 in 2025 (Table C.1)'),
    'D60': ('derived', '408.4; 391.1', '408.4 - 391.1: net savings at 1.5x of the selected plan and of the 1 MVA/4 MWh '
                                       'unit at node 9 in 2030 (Table C.1)'),
    'D65': ('reported', '284.5', None), 'D66': ('reported', '338.1', None),
    **{k: ('reported', f'{v}; none of the four plans recovers its investment cost', None) for k, v in (
        ('D72', '-254.3'), ('D73', '-248.0'), ('D74', '-78.7'), ('D75', '-36.6'), ('D76', '-61.5'), ('D77', '-60.9'))},
    'D80': ('reported', '21.9', None),
    'D83': ('derived', '182.4; 21.9; yields a larger net saving than the reference unit',
            '182.4 - 21.9: net savings at 1x with expected profiles of the selected plan and of the reference unit '
            '(Tables C.1, C.2); the sign as stated in App. C'),
    'D84': ('derived', '163.0; 10.0; yields a larger net saving than the reference unit',
            '163.0 - 10.0: net savings under the scenario set of the selected plan and of the reference unit (Table '
            'C.2); the sign as stated in App. C'),
    'D85': ('reported', '-10.3; None of the reported differences is significant', None),
    'D86': ('reported', '-9.5; None of the reported differences is significant', None),
    'D97': ('derived', '429.7; 386.3; 339.8',
            '386.3 - 339.8, and 100 x (386.3 - 339.8) / 429.7 for relative_pct: operating savings of the reference unit '
            'with cycling aging only, with cycling and calendar aging and without aging (Table C.5); the unit receives '
            'no terminal credit (App. C), so its value equals its operating savings'),
    # extensions among the other 60 rows: an item the article does not print as a value or statement of this row
    'D42': ('reported', '93.1', None),
    'D90': ('reported', '60.0', None),
    'D96': ('derived', '429.7; 386.3',
            '429.7 - 386.3, and 100 x (429.7 - 386.3) / 429.7 for relative_pct: operating savings of the reference unit '
            'without aging and with cycling aging only (Table C.5); the unit receives no terminal credit (App. C), so '
            'its value equals its operating savings'),
    # status only (text unchanged): the difference is not printed, its two printed operands are
    'D6': ('derived', '0.7; 808.3', '808.3 - 0.7: renewable curtailment of independent DSO dispatch and of coordinated '
                                    'operation (Table 4)')}
V9D2R3_CALC = {     # no -> (calc over the printed items, scale of the stored difference, rel calc or None)
    'D6': (lambda p: p[1] - p[0], 1.0, None),
    'D19': (lambda p: 100 * p[0] / p[1], 1.0, None),
    'D27': (lambda p: 100 - p[0], 1.0, None),
    'D58': (lambda p: p[0] - p[1], 1e-3, None), 'D59': (lambda p: p[0] - p[1], 1e-3, None),
    'D60': (lambda p: p[0] - p[1], 1e-3, None), 'D83': (lambda p: p[0] - p[1], 1e-3, None),
    'D84': (lambda p: p[0] - p[1], 1e-3, None),
    'D96': (lambda p: p[0] - p[1], 1e-3, lambda p: 100 * (p[0] - p[1]) / p[0]),
    'D97': (lambda p: p[1] - p[2], 1e-3, lambda p: 100 * (p[1] - p[2]) / p[0])}
V9D2R3_40 = ('D1', 'D16', 'D19', 'D20', 'D21', 'D23', 'D24', 'D25', 'D26', 'D27', 'D43', 'D45', 'D46', 'D47', 'D49',
             'D50', 'D51', 'D52', 'D53', 'D54', 'D55', 'D56', 'D57', 'D58', 'D59', 'D60', 'D65', 'D66', 'D72', 'D73',
             'D74', 'D75', 'D76', 'D77', 'D80', 'D83', 'D84', 'D85', 'D86', 'D97')
V9D2R3_EXTENSIONS = {
    'D42': '"7" (a 7 % reduction) is not printed at 4.3 or in Table 6; the article prints the difference 93.1 (l. 1481)',
    'D90': '"positive" is not printed for this row; the one "positive" in App. C (l. 2533) concerns the 1.25 MVA '
           'alternative of Table C.3',
    'D96': '"10" (a 10 % step) is not printed in App. C; the one "10\\%" there (l. 2618) is the SoC band of Figure C.1; '
           'the value follows from Table C.5 (429.7 - 386.3)'}
V9D2R3_D19 = {'no': 'D19', 'csv': ('(E23 - E14) / I(E23)', '(E14 - E23) / I(E23)'),
              's12': ('\\emph{[(E23 $-$ E14) / I(E23)]}', '\\emph{[(E14 $-$ E23) / I(E23)]}')}
# ---- revision 4 of draft 2 (--v9-draft2-rev 4, task W-v9h; author rulings of 2026-12-19 on revision 3, TASKS.md
# "Stage 2 revision 4"). Built as revision 3 plus exactly these declared changes, checked where they are made and
# against the committed revision-3 part (V9D2R3_OUT, results_v9d2r3, never overwritten): (1) the column description of
# relative_pct (README and provenance, V9D2R4_REL_DESC); (2) the D58-D60 comparison text (implied by "the highest among
# the four fixed plans") -> (comparison of the plans in Table C.1), in the CSV, in Table S12 (Table~C.1: the article's
# table, plain text) and in the provenance; (3) the author's numbering sentence (V9D2R3_ORDER, en dash as D1--D100) in
# the S8 text that introduces Table S12, immediately after the sentence introducing the table; (4) the column v7_no
# removed from the S8 CSV, its description and per-row provenance moved to the internal provenance block
# v9_draft2.v7_no_internal with all 100 D -> v7 pairs (the provenance is not shipped in the archive). No number, class,
# D-identifier or other cell changes. The S9 text (Table S16 caption included) stays as in revision 3 (stage 3).
V9D2R4_OUT = os.path.join('manuscript_review', 'supplement_v9_build', 'parts', 'results_v9d2r4')
V9D2R4_ORDER_TASK = 'author rulings of 2026-12-19 on revision 3 (TASKS.md, Supplement v9 stage 2, "Stage 2 revision 4")'
V9D2R4_REL_DESC = ('the difference as a percentage of the reference named in the comparison; for the operating-cost '
                   'rows of the selected plan under two aging settings (D2, D42, D43) it is the reduction of the '
                   'operating savings caused by aging, as a percentage of the savings without aging')
V9D2R4_CMP_ROWS = ('D58', 'D59', 'D60')
V9D2R4_CMP = {'csv': ('(implied by "the highest among the four fixed plans")', '(comparison of the plans in Table C.1)'),
              's12': ("(implied by ``the highest among the four fixed plans'')",
                      '(comparison of the plans in Table~C.1)')}
V9D2R4_S8_SENTENCE = ('Each comparison is assigned a unique identifier (D1--D100) that is used consistently throughout '
                      'the supplementary material and accompanying data files.')
assert V9D2R4_S8_SENTENCE.replace('--', '–') == V9D2R3_ORDER
V9D2R4_S8_EDIT = ('or by the benchmark in Section~\\ref{sec:supp-benchmark}. For two plans,',
                  'or by the benchmark in Section~\\ref{sec:supp-benchmark}. ' + V9D2R4_S8_SENTENCE + ' For two plans,')
V9D2R4_V7_COL = 'v7_no'


def _v9d2r3_tokens(loc, num):
    """The locations of a where_in_paper cell: [(kind, key)], kind section / table (keys of the numbering) or
    supplement; ranges (Tables~5--7, C.1--C.4) expanded; a bare number after Table(s)~ is a table if it is one."""
    out, kind = [], None
    for part in re.split(r'[;,]\s*', loc):
        p = part.strip()
        if not p:
            continue
        if p.startswith('Supporting data') or re.search(r'Table~S\d', p):
            out.append(('supplement', p))
            kind = None
            continue
        m = re.match(r'(Tables?|App\.)~(.*)$', p)
        if m:
            kind = 'table' if m.group(1).startswith('Table') else 'app'
            p = m.group(2)
        rng = re.match(r'^([A-C]\.)?(\d+)--([A-C]\.)?(\d+)$', p)
        items = [p] if not rng else [f'{rng.group(1) or ""}{k}' for k in range(int(rng.group(2)), int(rng.group(4)) + 1)]
        for it in items:
            if kind == 'table' and f'Table~{it}' in num:
                out.append(('table', f'Table~{it}'))
            elif kind == 'app' and f'App.~{it}' in num:
                out.append(('section', f'App.~{it}'))
            elif it in num:
                out.append(('section', it))
                kind = None if kind == 'table' else kind
            else:
                out.append(('unknown', it))
    return out


_V9D2R3_NUMRX = re.compile(r'^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$|^[+-]?\d+(\.\d+)?$')


def _v9d2r3_reduce(s):
    """A main.tex line with the markup the CSV drops: thin space -> comma, $, ~, \\%, footnote marks."""
    s = s.replace('\\,', ',').replace('$', '').replace('~', ' ').replace('\\%', '%')
    return re.sub(r'\^\{\\text\{[a-z]\}\}', '', s)


def _v9d2r3_find(item, lines, tex_lines):
    """Lines (1-based) of tex_lines among `lines` printing item: a number as a whole token (an unsigned item does not
    match a signed print), words as a substring (the first letter's case free: sentence-initial capitals)."""
    if _V9D2R3_NUMRX.match(item):
        rx = re.compile(r'(?<![\d.,+\-])' + re.escape(item) + r'(?![\d]|\.\d|,\d)')
    else:
        rx = re.compile(re.escape(item) + '|' + re.escape(item[0].swapcase() + item[1:]))
    return [i for i in lines if rx.search(_v9d2r3_reduce(tex_lines[i - 1]))]


def _v9d2r3_interval(item):
    x = float(item.replace(',', ''))
    h = 0.5 * 10 ** -(len(item.split('.')[1]) if '.' in item else 0)
    return x - h, x + h


def _v9d2r3_calc_interval(fn, items):
    """The range of fn over the printed precision of the numeric items (fn is monotone in each argument here: the
    corners of the box bound it)."""
    import itertools
    iv = [_v9d2r3_interval(x) for x in items if _V9D2R3_NUMRX.match(x)]
    vals = [fn(c) for c in itertools.product(*iv)]
    return min(vals), max(vals)


def _v9d2r2_prov_strings(prov):
    """Apply V9D2R2_PROV_STRINGS to the provenance dict in place: each old string replaced where it is the whole value
    at the declared path ('*' = every list element); returns {where: [replaced, occurrences of old anywhere before]}."""
    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
        elif isinstance(o, str):
            yield o
    seen = {w: sum(s == old for s in walk(prov)) for w, old, _n, _k in V9D2R2_PROV_STRINGS}
    got = {}
    for where, old, new, _k in V9D2R2_PROV_STRINGS:
        keys = where.split('/')
        nodes = [prov]
        for k in keys[:-1]:
            nodes = [x for n in nodes for x in (n if k == '*' else [n[k]])]
        last, n_ = keys[-1], 0
        for nd in nodes:
            if nd.get(last) == old:
                nd[last] = new
                n_ += 1
        got[where] = [n_, seen[where]]
    return got


def _v9d2r2_edits(V, crow):
    """The Planner corrections C4-C8 (id, fragment, text of revision 1 = the proposal, text of revision 2); each old
    text must occur exactly once. Values from the sources (V, the centralized rows), checked against the task's."""
    name = V9D2_CENTRAL.replace('_', '\\_')
    w25, s35 = crow[4], crow[5]
    return [
        ('C4', 's5.tex', '\\texttt{' + name + '}', name),
        ('C5', 's5.tex', 'The two warm starts for independent dispatch have the same displayed cost.',
         f'The {V["ind_n_starts_word"]} starts for independent dispatch have the same displayed cost.'),
        ('C6', 's5.tex', f'This difference is {V["ind_pct"]}\\,\\% of the coordinated cost',
         f'This difference is {V["ind_pct_1"]}\\,\\% of the coordinated cost'),
        ('C7', 's5.tex', 'Multiplying the daily differences by the respective discounted block weights gives',
         'Multiplying the daily differences by the operating-cost weights $w_{y,d}=Y_yD_d(1+r)^{-(y-y_0)}$ of the '
         f'two days ({V["w_b_1"]} for {w25["season"].lower()} {w25["year"]} and {V["w_b_2"]} for '
         f'{s35["season"].lower()} {s35["year"]}) gives'),
        ('C8', 's8.tex', 'remain unresolved, as do comparisons that fail an applicable check.',
         'remain unresolved, as do larger differences that fail an applicable check.')]


def _v9d2r2_apply(texts, edits):
    out, n = dict(texts), {}
    for cid, f, old, new in edits:
        n[cid] = out[f].count(old)
        out[f] = out[f].replace(old, new)
    return out, n


def _v9d2_word(n, cap=False):
    if n not in V9D2_WORDS:
        raise RuntimeError(f'no word for {n}')
    w = V9D2_WORDS[n]
    return w[0].upper() + w[1:] if cap else w


def _v9d2_committed_clean(rel):
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', rel], capture_output=True, text=True).returncode == 0
    st = subprocess.run(['git', 'status', '--porcelain', '--', rel], capture_output=True, text=True).stdout.strip()
    return tracked and st == ''


def _v9d2_caption(env):
    """(start, end, text) of the one \\caption{...} of an environment (brace-matched)."""
    i = env.find('\\caption{')
    if i < 0 or env.find('\\caption{', i + 1) >= 0:
        raise RuntimeError('environment without exactly one \\caption')
    j, depth = i + len('\\caption{'), 1
    while depth:
        c = env[j]
        if c == '\\':
            j += 2
            continue
        depth += {'{': 1, '}': -1}.get(c, 0)
        j += 1
    return i, j, env[i + len('\\caption{'):j - 1]


def _v9d2_csv_rows(b):
    return list(csv.reader(io.StringIO(b.decode('utf-8'))))


def _v9d2_csv_bytes(rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerows(rows)
    return buf.getvalue().encode('utf-8')


def _v9d2_locmap(path):
    """The location map: rows D1..D100 in order; its source (path[:member]) verified against source_sha256."""
    import zipfile
    raw = open(path, 'rb').read()
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    hdr = _v9d2_csv_rows(raw)[0]
    srcs = {}
    for r in rows:
        k = (r['source'], r['source_sha256'])
        if k in srcs:
            continue
        p, _, member = r['source'].partition(':')
        if member:
            zb = open(p, 'rb').read()
            with zipfile.ZipFile(io.BytesIO(zb)) as z:
                got = hashlib.sha256(z.read(member)).hexdigest()
            srcs[k] = {'path': p, 'path_sha256': hashlib.sha256(zb).hexdigest(), 'member': member,
                       'member_sha256': got, 'ok': got == r['source_sha256']}
        else:
            got = sha256_file(p)
            srcs[k] = {'path': p, 'path_sha256': got, 'ok': got == r['source_sha256']}
    return {'path': path, 'sha256': hashlib.sha256(raw).hexdigest(), 'header': hdr, 'rows': rows,
            'sources': list(srcs.values())}


def _v9d2_central(s8v):
    """The six rows of S5_centralized_cost_check.csv from the records (coordinated - centralized), with provenance."""
    old, cal = J(OLD_CHECK), J(CALIB)
    rows, prov = [], []
    for day in V9D2_SEASONS:
        p = old['days'][day]
        c, pc = src(OLD_CHECK, f'/days/{day}/primary/costs/C_gen_plus_flex')
        q, pq = src(OLD_CHECK, f'/days/{day}/comparator/gen_plus_flex')
        arch, parch = src(OLD_CHECK, f'/days/{day}/primary/diff_eur')
        check(f'v9d2_central_sign::{day}', 'the archived difference is centralized (primary) minus coordinated '
              '(comparator): coordinated - centralized = -diff_eur (to 1e-8 EUR)', abs((q - c) + arch) < 1e-8,
              [q - c, arch])
        rows.append({'year': 2025, 'season': day, 'scenario_count': 1, 'flexibility_price_factor': 0.5,
                     'centralized_EUR_day': c, 'coordinated_EUR_day': q, 'coordinated_minus_centralized_EUR_day': q - c,
                     'relative_difference': (q - c) / c})
        prov.append({'year': {'formula': 'the single-realization check covers the four representative days of 2025',
                              'spec': src(OLD_CHECK, '/spec/path')[1]},
                     'season': pc, 'scenario_count': {'formula': 'single realization of the coordination benchmark'},
                     'flexibility_price_factor': {'formula': 'half the base flexibility prices (record multiplier '
                                                             '1.0 = 0.5x; S8 rows D69-D71 price_level)'},
                     'centralized_EUR_day': pc, 'coordinated_EUR_day': pq,
                     'coordinated_minus_centralized_EUR_day': {'formula': 'coordinated - centralized',
                                                               'operands': [pq, pc], 'archived_opposite_sign': parch},
                     'relative_difference': {'formula': '(coordinated - centralized) / centralized',
                                             'operands': [pq, pc]}})
    big = max(abs(r['coordinated_minus_centralized_EUR_day']) for r in rows)
    check('v9d2_central_D71', 'D71 = the largest absolute single-realization daily difference (S8 CSV, exact)',
          big == float(s8v['D71']['difference']), [big, s8v['D71']['difference']])
    for inst, year, day, did in (('A', 2025, 'Winter', 'D69'), ('B', 2035, 'Summer', 'D70')):
        b = cal['instances'][inst]['blocks'][f'{year}|{day}']
        w, pw = src(CALIB, f'/instances/{inst}/blocks/{year}|{day}/w_b')
        wc, pwc = src(CALIB, f'/instances/{inst}/blocks/{year}|{day}/w_b_C_central_eur')
        g, pg = src(CALIB, f'/instances/{inst}/blocks/{year}|{day}/decision/terminal/e_b')
        k, pk = src(CALIB, f'/instances/{inst}/blocks/{year}|{day}/decision/terminal/cycle')
        check(f'v9d2_central_{did}', f'{did} = e_b of the block (S8 CSV, exact); calibrated block',
              g == float(s8v[did]['difference']) and b['calibrated'] is True, [g, s8v[did]['difference']])
        c = wc / w
        rows.append({'year': year, 'season': day, 'scenario_count': 9, 'flexibility_price_factor': 0.5,
                     'centralized_EUR_day': c, 'coordinated_EUR_day': c + g / w,
                     'coordinated_minus_centralized_EUR_day': g / w, 'relative_difference': g / w / c,
                     'coordination_cycles': k, 'discounted_block_weight': w, 'discounted_difference_EUR': g})
        prov.append({'year': pw, 'season': pw, 'scenario_count': {'formula': 'nine joint scenarios (3 market x 3 '
                                                                             'operation), expected cost'},
                     'flexibility_price_factor': {'formula': 'half the base flexibility prices (record multiplier '
                                                             '1.0 = 0.5x; S8 rows D69-D71 price_level)'},
                     'centralized_EUR_day': {'formula': 'w_b_C_central_eur / w_b', 'operands': [pwc, pw]},
                     'coordinated_EUR_day': {'formula': '(w_b_C_central_eur + e_b) / w_b', 'operands': [pwc, pg, pw]},
                     'coordinated_minus_centralized_EUR_day': {'formula': 'e_b / w_b', 'operands': [pg, pw]},
                     'relative_difference': {'formula': 'e_b / w_b_C_central_eur', 'operands': [pg, pwc]},
                     'coordination_cycles': pk,
                     'discounted_block_weight': dict(pw, definition='shared_resources_planning._get_admm_block_weight '
                                                                    '(years[y] x days[d] / (1 + r)^(y - y0)) of the '
                                                                    'derived nine-scenario network (step 4 instances)'),
                     'discounted_difference_EUR': pg})
    return rows, prov


def _v9d2_table_b1(rows):
    """The 24 displayed entries of Table B.1 (tab:central_cost_check) of main.tex at V9D2_REV against the six rows."""
    tex = git_show(f'{V9D2_REV}:main.tex').decode('utf-8')
    i = tex.index('\\label{tab:central_cost_check}')
    body = tex[i:tex.index('\\end{table}', i)]
    got = re.findall(r'^\s*(Spring|Summer|Autumn|Winter) (\d{4}) & (.*?) \\\\\s*$', body, re.M)
    out = []
    for r, (day, year, cells) in zip(rows, got):
        cl = [x.strip() for x in cells.split('&')]
        m_, e_ = f"{r['relative_difference']:+.2e}".split('e')
        want = [f"{r['centralized_EUR_day']:,.3f}".replace(',', '\\,'),
                f"{r['coordinated_EUR_day']:,.3f}".replace(',', '\\,'),
                f"${r['coordinated_minus_centralized_EUR_day']:+.3f}$", f'${m_}\\times10^{{{int(e_)}}}$']
        out.append({'row': f'{day} {year}', 'scenario_count': r['scenario_count'], 'printed': cl, 'expected': want,
                    'entries_equal': sum(a == b for a, b in zip(cl, want)),
                    'day_year_equal': (day, int(year)) == (r['season'], r['year'])})
    n_eq = sum(x['entries_equal'] for x in out)
    check('v9d2_table_b1', f'Table B.1 of main.tex at {V9D2_REV}: six rows in the order of the CSV, all 24 displayed '
          'entries (centralized, coordinated, difference, relative difference) equal the rounded CSV values',
          len(got) == 6 == len(rows) and n_eq == 24 and all(x['day_year_equal'] for x in out), out)
    return {'rows': out, 'entries_equal': n_eq, 'main_tex_sha256': hashlib.sha256(tex.encode('utf-8')).hexdigest()}


def main_v9_draft2(a):
    import shutil
    import zipfile
    from copy import deepcopy
    out = a.out or {3: V9D2R3_OUT, 4: V9D2R4_OUT}.get(a.v9_draft2_rev, V9D2_OUT)
    if os.path.exists(out) and set(os.listdir(out)) - {'logs'}:
        print(f'REFUSED: {out} exists and holds more than the logs directory; nothing written', flush=True)
        return 2
    r = subprocess.run(['git', '-C', MS_DIR, 'rev-parse', '--verify', '--quiet', V9D2_REV + '^{commit}'],
                       capture_output=True, text=True)
    if r.returncode or not r.stdout.strip().startswith(V9D2_REV):
        print(f'REFUSED: {V9D2_REV} is not a commit of the clone {MS_DIR}; nothing written', flush=True)
        return 2
    rev = a.v9_draft2_rev
    locmap_path = a.locmap or (V9D2R2_LOCMAP if rev >= 2 else V9D2_LOCMAP)
    print(f'git HEAD {subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}; '
          f'v9 draft 2 at {V9D2_REV}; out {out}; locmap {locmap_path}' + (f'; revision {rev}' if rev != 1 else ''),
          flush=True)
    # ---- the v8 results part: committed, clean, its own checks all held ---------------------------------------------
    src_files = sorted(os.path.relpath(os.path.join(rr, f), V9D2_SRC) for rr, _d, fs in os.walk(V9D2_SRC) for f in fs)
    dirty = [f for f in src_files if not _v9d2_committed_clean(os.path.join(V9D2_SRC, f))]
    check('v9d2_source_committed_clean', f'every file of {V9D2_SRC} is committed and clean', not dirty, dirty)
    prov0 = J(os.path.join(V9D2_SRC, 'provenance.json'))
    chk0 = J(os.path.join(V9D2_SRC, 'checks.json'))
    check('v9d2_source_checks_all_ok', f'{V9D2_SRC}/checks.json all_ok', chk0.get('all_ok') is True,
          {k: chk0.get(k) for k in ('n_checks', 'n_ok', 'all_ok')})
    old = {n: open(os.path.join(V9D2_SRC, n), encoding='utf-8').read() for n in V9D2_FRAGS + ('s9.tex',)}
    for n in old:
        sha(os.path.join(V9D2_SRC, n))
    csv0 = {f: open(os.path.join(V9D2_SRC, 'csv', f), 'rb').read()
            for f in sorted(os.listdir(os.path.join(V9D2_SRC, 'csv')))}
    for f in csv0:
        sha(os.path.join(V9D2_SRC, 'csv', f))
    check('v9d2_source_csv_set', 'the v8 part holds the 14 results CSVs and not yet the new one',
          len(csv0) == 14 and V9D2_CENTRAL not in csv0, sorted(csv0))
    rd = {f: list(csv.DictReader(io.StringIO(b.decode('utf-8')))) for f, b in csv0.items()}
    s8v = {x['no']: x for x in rd[V9D2_S8]}

    # ---- the location map ---------------------------------------------------------------------------------------------
    lm = _v9d2_locmap(locmap_path)
    s8_rows_raw = _v9d2_csv_rows(csv0[V9D2_S8])
    s8_hdr = s8_rows_raw[0]
    loc_i = s8_hdr.index(V9D2_LOC_COL)
    check('v9d2_s8_csv_roundtrip', 'the v8 S8 CSV re-serialized unchanged = its bytes (csv module, \\n line ends)',
          _v9d2_csv_bytes(s8_rows_raw) == csv0[V9D2_S8])
    nos = [x[0] for x in s8_rows_raw[1:]]
    r2map = lm['header'] == V9D2R2_LOCMAP_COLS     # the map of revision 2: LaTeX cell and CSV text in two columns
    check('v9d2_locmap_rows', 'map header and rows: the columns ' + (', '.join(V9D2R2_LOCMAP_COLS) if r2map else
          'no, location_v8, location, source, source_sha256') + '; one row per S8 comparison, in the order of '
          'S8_pairwise_comparisons.csv; every location non-empty and trimmed',
          lm['header'] in (V9D2_LOCMAP_COLS, V9D2R2_LOCMAP_COLS) and [x['no'] for x in lm['rows']] == nos and
          all(x['location'] and x['location'] == x['location'].strip() for x in lm['rows']), lm['header'])
    check('v9d2_locmap_v8', 'every location_v8 of the map = where_in_paper of the v8 S8 CSV (the map is anchored to v8)',
          all(x['location_v8'] == y[loc_i] for x, y in zip(lm['rows'], s8_rows_raw[1:])),
          [x['no'] for x, y in zip(lm['rows'], s8_rows_raw[1:]) if x['location_v8'] != y[loc_i]])
    check('v9d2_locmap_source', 'the map\'s source(s) verified: sha256 of the source (zip member or file) = '
          'source_sha256', bool(lm['sources']) and all(s['ok'] for s in lm['sources']), lm['sources'])
    loc = {x['no']: x['location'] for x in lm['rows']}
    for k, v in loc.items():
        bad = [c for c in ('&', '\\\\', '%') if c in v.replace('\\&', '')]
        check(f'v9d2_locmap_cell::{k}', 'the location is one table cell (no unescaped &, no row end, no comment)',
              not bad, bad)
    loc_csv = {x['no']: x.get('location_csv', x['location']) for x in lm['rows']}
    if r2map:     # revision-2 map: derived from the audited map with the declared overrides; CSV text checked
        aud_raw = open(V9D2R2_AUDITED, 'rb').read()
        aud = {x['id']: x for x in csv.DictReader(io.StringIO(aud_raw.decode('utf-8')))}
        aux = {m.group(1): m.group(2) for m in re.finditer(r'^\\newlabel\{([^}]*)\}\{\{([^}]*)\}',
                                                             open(V9D2R2_AUX, encoding='utf-8').read(), re.M)}
        sha(V9D2R2_AUDITED)
        sha(V9D2R2_AUX)

        def _conv(t):     # CSV tilde style (Planner ruling, TASKS 93b00e14): Table~S<n>
            return re.sub(V9D2R2_REF_RX, lambda m: 'Table~' + aux[m.group(1)], t)
        bad_d = [x['no'] for x in lm['rows'] if not (
            x['source'] == V9D2R2_AUDITED and x['source_sha256'] == hashlib.sha256(aud_raw).hexdigest() and
            x['location_audited'] == aud[x['no']]['audited_tex'] and x['location_v8'] == aud[x['no']]['v8_tex'] and
            (x['location'], x['location_csv']) == V9D2R2_OVERRIDES.get(x['no'], (aud[x['no']]['audited_tex'],) * 2)
            and x['basis'] == (V9D2R2_RULING if x['no'] in V9D2R2_OVERRIDES else 'audited (W-v9c)') and
            x['location_csv'] == _conv(x['location']) and '\\ref' not in x['location_csv'] and
            not re.search(r'(Table|Section|Figure)s?[~ ]?S\d', x['location']))]
        check('v9d2r2_locmap_derivation', f'revision-2 map: source = the audited map {V9D2R2_AUDITED} (sha256 checked); '
              'location_audited = its audited_tex; location = audited_tex except the declared author rulings (D23-D26, '
              'D53-D57, D69-D71); location_csv = location with each Table~ reference written "Table~S<n>" (n from the .aux '
              f'of draft 1, {V9D2R2_AUX}) = the declared CSV form; no \\ref in the CSV text, no literal Table S<n> in '
              'the LaTeX cell', not bad_d and sorted(V9D2R2_OVERRIDES) == sorted(
                  x['no'] for x in lm['rows'] if x['basis'] == V9D2R2_RULING),
              {'bad': bad_d, 'aux': {k: aux.get(k) for k in ('tab:supp-savings-period-season', 'tab:supp-record-costs')},
               'overridden': {k: [aud[k]['audited_tex'], *v] for k, v in V9D2R2_OVERRIDES.items()}})

    # ---- CSVs: S8 location column from the map; the centralized check from the records; the rest byte for byte -------
    new_s8 = [s8_hdr] + [x[:loc_i] + [loc_csv[x[0]]] + x[loc_i + 1:] for x in s8_rows_raw[1:]]
    s8_bytes = _v9d2_csv_bytes(new_s8)
    diff_cells = [(i, j) for i, (x, y) in enumerate(zip(new_s8, s8_rows_raw)) for j, (u, v) in enumerate(zip(x, y))
                  if u != v]
    check('v9d2_s8_only_location_column', 'S8_pairwise_comparisons.csv: only cells of the location column differ from '
          'v8 (same header, rows, columns and every other cell)',
          len(new_s8) == len(s8_rows_raw) and all(len(x) == len(y) for x, y in zip(new_s8, s8_rows_raw)) and
          all(j == loc_i for _i, j in diff_cells), {'n_cells_changed': len(diff_cells)})
    for f in OLD_CHECK, CALIB:
        check(f'v9d2_record_sha::{f}', 'record sha256 = the one the v8 results part read (its provenance)',
              sha(f) == prov0['inputs']['files_sha256'].get(f), [sha(f), prov0['inputs']['files_sha256'].get(f)])
    crow, cprov = _v9d2_central(s8v)
    b1 = _v9d2_table_b1(crow)
    d71_rec = None
    if rev >= 2:
        # the author's authorized exception to v8 field preservation (2026-12-19): D71 other_terms.per_day_eur as
        # coordinated - centralized (Table B.1 convention) and written_in_paper; the only cells beside where_in_paper
        k71 = nos.index(V9D2R2_D71['no']) + 1
        ci = {c: s8_hdr.index(c) for c in V9D2R2_D71['cells']}
        ot_old = s8_rows_raw[k71][ci['other_terms']]
        ot = json.loads(ot_old)
        rt_ok = json.dumps(ot, sort_keys=True) == ot_old and list(ot) == [V9D2R2_D71['key']]
        neg = {d: -v for d, v in ot[V9D2R2_D71['key']].items()}
        single = {x['season']: x['coordinated_minus_centralized_EUR_day'] for x in crow if x['scenario_count'] == 1}
        ot_new = json.dumps({V9D2R2_D71['key']: neg}, sort_keys=True)
        wip_old, wip_new = V9D2R2_D71['written_in_paper']
        b1_sign = {x['row'].split()[0]: x['printed'][2] for x in b1['rows'] if x['scenario_count'] == 1}
        check('v9d2r2_d71_exception', 'D71 (author exception of 2026-12-19): other_terms.per_day_eur negated at full '
              'precision = coordinated - centralized of S5_centralized_cost_check.csv (exact) = the declared values; '
              'each printed Table B.1 difference has the sign and rounding of the new value; difference unchanged = the '
              'largest absolute value; written_in_paper 0.12 -> the declared text',
              rt_ok and neg == single == V9D2R2_D71['per_day_eur'] and
              all(b1_sign[d] == f'${v:+.3f}$' for d, v in neg.items()) and
              s8_rows_raw[k71][s8_hdr.index('difference')] == V9D2R2_D71['difference'] ==
              repr(max(abs(v) for v in neg.values())) and s8_rows_raw[k71][ci['written_in_paper']] == wip_old,
              {'other_terms': [ot_old, ot_new], 'written_in_paper': [wip_old, wip_new], 'table_b1': b1_sign})
        new_s8[k71][ci['other_terms']] = ot_new
        new_s8[k71][ci['written_in_paper']] = wip_new
        # the strict same-plan boundary (author ruling 2026-12-19): the six same-plan notes state the strict rule
        note_i = s8_hdr.index('note')
        notes_old = {k: s8_rows_raw[nos.index(k) + 1][note_i] for k in V9D2R2_NOTES}
        check('v9d2r2_same_plan_notes', 'the S8 rows noted "same plan" are exactly D2, D42, D43, D44, D96, D97 and each '
              'v8 note is the declared old text (D2, D42, D43: ">= R + 3 kEUR"; D44, D96, D97: ">= R"); each becomes the '
              'strict rule: ' + V9D2R2_RULE,
              sorted(x[0] for x in s8_rows_raw[1:] if 'same plan' in x[note_i]) == sorted(V9D2R2_NOTES) and
              all(notes_old[k] == v[0] for k, v in V9D2R2_NOTES.items()), notes_old)
        for k, (_o, nw) in V9D2R2_NOTES.items():
            new_s8[nos.index(k) + 1][note_i] = nw
        # v9 classification of the twelve same-plan comparisons with v9_step_class (strict), against the class carried
        # from v8 and against the historical v8_step_class: no class may change
        s7 = {x['row']: x for x in rd['S7_evaluation_record.csv']}
        same_rec = []
        for x in rd[V9D2_S8]:
            if x['no'] in V9D2R2_NOTES:
                ops = re.findall(r'E\d+', x['operands'])
                same_rec.append({'no': x['no'], 'difference': float(x['difference']), 'V': float(x['V_pair_eur']),
                                 'operands': sorted(set(ops)), 'recorded': x['class']})
        for x in rd['S9_aging_selected_plan_pairs.csv']:
            same_rec.append({'no': f"S16: {x['pair']}", 'difference': float(x['difference_eur']),
                             'V': float(x['V_pair_eur']), 'operands': [x['first'], x['second']], 'recorded': x['class']})
        for s_ in same_rec:
            rows_ = [s7[e] for e in s_['operands']]
            s_['limits_met'] = all(r_['gates_passed'] == f'{len(GATE_NAMES)}/{len(GATE_NAMES)}' for r_ in rows_)
            for k_, f_ in (('v9_step_class', v9_step_class), ('v8_step_class', v8_step_class)):
                c_ = f_(s_['difference'], s_['V'], rows_)
                s_[k_] = {'resolved': 'resolved'}.get(c_, 'not significant (' + c_ + ')')
        check('v9d2r2_same_plan_strict_no_class_change', 'the twelve same-plan comparisons (S8 D2, D42, D43, D44, D96, '
              'D97; the six Table S16 pairs) classified with v9_step_class (strict: resolved iff |d| > R + 3 kEUR, '
              'V <= R/4, limits met) = the class carried from v8 = v8_step_class; no |d| equals R + 3 kEUR or R - 3 kEUR',
              len(same_rec) == 12 and all(s_['v9_step_class'] == s_['recorded'] == s_['v8_step_class']
                                          for s_ in same_rec) and
              not any(abs(s_['difference']) in (R + BAND, R - BAND) for s_ in same_rec),
              {s_['no']: [s_['difference'], s_['recorded'], s_['v9_step_class'], s_['v8_step_class']]
               for s_ in same_rec})
        s8_bytes = _v9d2_csv_bytes(new_s8)
        diff2 = sorted((new_s8[i][0], s8_hdr[j]) for i, (x, y) in enumerate(zip(new_s8, s8_rows_raw))
                       for j, (u, v) in enumerate(zip(x, y)) if u != v and j != loc_i)
        declared = sorted([(V9D2R2_D71['no'], c) for c in V9D2R2_D71['cells']] + [(k, 'note') for k in V9D2R2_NOTES])
        check('v9d2r2_s8_declared_cells', 'S8_pairwise_comparisons.csv against v8: besides where_in_paper exactly the '
              'declared cells differ: D71 other_terms and written_in_paper (author exception), the notes of D2, D42, '
              'D43, D44, D96, D97 (strict same-plan boundary)', diff2 == declared, diff2)
        strict_rec = {'ruling': V9D2R2_STRICT, 'task': 'W-v9f', 'rule': V9D2R2_RULE,
                      'function': 'supp6_results.v9_step_class (v8_step_class unchanged: the historical >= rule)',
                      'comparisons': same_rec,
                      'min_abs_difference': min(abs(s_['difference']) for s_ in same_rec),
                      'notes': {k: {'v8': v[0], 'v9_draft2': v[1]} for k, v in V9D2R2_NOTES.items()}}
        d71_rec = {'no': V9D2R2_D71['no'], 'authorized_by': 'author, 2026-12-19 (TASKS.md, Supplement v9 stage 2)',
                   'other_terms': {'v8': ot_old, 'v9_draft2': ot_new,
                                   'formula': 'coordinated - centralized = -(v8 value), the convention of Table B.1'},
                   'written_in_paper': {'v8': wip_old, 'v9_draft2': wip_new,
                                        'printed': {'Table B.1': '$-0.125$ (Spring 2025)',
                                                    'Section 4.5': 'never exceeded 0.13~\\euro{}'}},
                   'difference_unchanged': V9D2R2_D71['difference']}
        for r_, p_ in zip(crow, cprov):     # C7: the column renamed, values unchanged
            if V9D2R2_WEIGHT_COL[0] in r_:
                r_[V9D2R2_WEIGHT_COL[1]] = r_.pop(V9D2R2_WEIGHT_COL[0])
            if V9D2R2_WEIGHT_COL[0] in p_:
                p_[V9D2R2_WEIGHT_COL[1]] = p_.pop(V9D2R2_WEIGHT_COL[0])
    r3 = None
    if rev >= 3:
        # (2) written_in_paper refreshed and paper_status added; (3) the D19 operands -- each checked here
        ms_tex = git_show(f'{V9D2_REV}:main.tex').decode('utf-8')
        ms_lines = ms_tex.split('\n')
        num_raw = open(V9D2R3_NUMBERING[0], 'rb').read()
        sha(V9D2R3_NUMBERING[0])
        num = {x['number']: (int(x['start_line']), int(x['end_line']))
               for x in csv.DictReader(io.StringIO(num_raw.decode('utf-8')))}
        wip_i, op_i = s8_hdr.index('written_in_paper'), s8_hdr.index('operands')
        loc_csv_of = {x[0]: x[loc_i] for x in new_s8[1:]}
        s7r = {x['row']: x for x in rd['S7_evaluation_record.csv']}
        s9_cells = re.findall(r'(?<=& )\$?-?[\d.]+\$?(?= &| \\\\)',
                              old['s9.tex'][old['s9.tex'].index('\\label{tab:supp-savings-period-season}'):
                                            old['s9.tex'].index('\\end{tabular}', old['s9.tex'].index(
                                                '\\label{tab:supp-savings-period-season}'))])
        i9 = old['s7.tex'].index('\\label{tab:supp-record-costs}')
        s9F = {}    # Table S9 (v8 environment, unchanged): row -> printed F (k EUR), the fourth cell
        for ln in old['s7.tex'][i9:old['s7.tex'].index('\\end{longtable}', i9)].split('\n'):
            m = re.match(r'(E\d+)(?:\$\^\{\\dagger\}\$)? & ', ln)
            if m:
                s9F[m.group(1)] = re.split(r'(?<!\\)&', ln)[3].strip().replace('\\,', '')
        rows3, bad3, ev3 = [], [], {}
        for x in new_s8[1:]:
            no = x[0]
            st, wip, der = V9D2R3_WIP.get(no, ('reported', x[wip_i], None))
            toks = _v9d2r3_tokens(loc_csv_of[no], num)
            lines = sorted({i for k, t in toks if k in ('section', 'table') for i in range(num[t][0], num[t][1] + 1)})
            items = wip.split('; ') if wip else []
            found = [{'item': it, 'lines': _v9d2r3_find(it, lines, ms_lines)} for it in items]
            d = float(x[s8_hdr.index('difference')])
            rel = x[s8_hdr.index('relative_pct')]
            e = {'status': st, 'written_in_paper': wip, 'rev2': x[wip_i], 'derivation': der, 'items': found,
                 'locations': [list(t) for t in toks], 'checks': {}}
            ok = st in V9D2R3_STATUSES and not any(k == 'unknown' for k, _t in toks)
            if st in ('reported', 'derived'):
                ok = ok and bool(items) and all(f_['lines'] for f_ in found)
            nums = [it for it in items if _V9D2R3_NUMRX.match(it)]
            if st == 'reported':     # every printed number = the value (k / M scale, either sign) at its precision
                cand = [d, d / 1e3, d / 1e6] + ([float(rel)] if rel else [])
                e['checks']['numbers_equal_value_at_printed_precision'] = {
                    it: any(abs(abs(c) - abs(float(it.replace(',', '')))) <= 0.5 * 10 ** -(
                        len(it.split('.')[1]) if '.' in it else 0) + 1e-12 for c in cand) for it in nums}
                ok = ok and all(e['checks']['numbers_equal_value_at_printed_precision'].values())
            elif st == 'derived':
                fn, scale, fr = V9D2R3_CALC[no]
                lo, hi = _v9d2r3_calc_interval(fn, nums)
                e['checks']['value_in_printed_precision'] = [d * scale, [lo, hi], lo <= d * scale <= hi]
                ok = ok and lo <= d * scale <= hi and bool(der)
                if fr:
                    lo, hi = _v9d2r3_calc_interval(fr, nums)
                    e['checks']['relative_in_printed_precision'] = [float(rel), [lo, hi], lo <= float(rel) <= hi]
                    ok = ok and lo <= float(rel) <= hi
            else:   # supplement only: empty cell; the value not in main.tex; the value in the cited supplement table
                k_ = f'{abs(d) / 1e3:.1f}'
                in_ms = [i + 1 for i, ln in enumerate(ms_lines) if re.search(
                    r'(?<![\d.])' + re.escape(k_) + r'(?![\d])', _v9d2r3_reduce(ln))]
                cited = [t for k, t in toks if k == 'supplement']
                if 'Table~S13' in loc_csv_of[no]:
                    in_supp = {'table': 'S13 (tab:supp-savings-period-season, s9.tex)', 'printed': k_,
                               'found': k_ in s9_cells}
                else:
                    a_, b_ = re.findall(r'E\d+', x[op_i])
                    lo, hi = _v9d2r3_calc_interval(lambda p: p[0] - p[1], [s9F[a_], s9F[b_]])
                    in_supp = {'table': 'S9 (tab:supp-record-costs, s7.tex)', 'F_printed': [s9F[a_], s9F[b_]],
                               'difference_interval_keur': [lo, hi], 'found': lo <= d / 1e3 <= hi}
                e['checks'].update(value_keur=k_, main_tex_lines=in_ms, cited=cited, supplement_table=in_supp)
                ok = ok and wip == '' and not in_ms and bool(cited) and in_supp['found']
            if no == V9D2R3_D19['no']:    # (3) the operands: the stored value is 100 (F(E14) - F(E23)) / I(E23)
                fv = {k: float(s7r[k]['F_eur']) for k in ('E14', 'E23')}
                iv = float(s7r['E23']['I_eur'])
                e['d19'] = {'F_E14': fv['E14'], 'F_E23': fv['E23'], 'I_E23': iv,
                            'F_E14_minus_F_E23': fv['E14'] - fv['E23'],
                            'corrected': 100 * (fv['E14'] - fv['E23']) / iv,
                            'as_written': 100 * (fv['E23'] - fv['E14']) / iv, 'stored': d}
                ok = ok and x[op_i] == V9D2R3_D19['csv'][0] and e['d19']['corrected'] == d and \
                    e['d19']['as_written'] == -d
            if not ok:
                bad3.append(no)
            ev3[no] = e
            rows3.append(x[:wip_i] + [wip] + x[wip_i + 1:] + [st])
        for y_ in rows3:   # the D19 operands
            if y_[0] == V9D2R3_D19['no']:
                y_[op_i] = V9D2R3_D19['csv'][1]
        cnt3 = {s_: sum(v['status'] == s_ for v in ev3.values()) for s_ in V9D2R3_STATUSES}
        check('v9d2r3_written_in_paper', 'written_in_paper and paper_status of D1-D100 at 43f4a56: every reported and '
              'derived item printed at a mapped location of the row (numbering of W-v9c, line ranges); every number of '
              'a reported row = the value at its printed precision; every derived value (and relative_pct) recomputed '
              'from its printed items within the printed precision; every supplement-only row empty, its value absent '
              'from main.tex and printed in the cited supplement table (S13; S9 as a difference of two printed F); D19 '
              'stored = 100 (F(E14) - F(E23)) / I(E23) exactly', not bad3, {'bad': bad3, 'counts': cnt3})
        changed_wip = sorted((x[0] for x in new_s8[1:] if ev3[x[0]]['written_in_paper'] != x[wip_i]),
                             key=lambda k: int(k[1:]))
        check('v9d2r3_refresh_scope', 'written_in_paper changes in exactly the 40 rows of the W-v9e trace (D23-D26 and '
              'D53-D57 supplement-only) plus the listed extensions D42, D90, D96; D6 changes status only',
              changed_wip == sorted(set(V9D2R3_40) | set(V9D2R3_EXTENSIONS), key=lambda k: int(k[1:])) and
              [k for k, v in ev3.items() if v['status'] == V9D2R3_SUPP] == [f'D{i}' for i in (23, 24, 25, 26, 53, 54,
                                                                                               55, 56, 57)],
              {'changed': changed_wip})
        new_s8 = [s8_hdr + [V9D2R3_STATUS_COL]] + rows3
        s8_bytes = _v9d2_csv_bytes(new_s8)
        # against the committed revision-2 part: the declared cells only
        r2b = open(os.path.join(V9D2_OUT, 'csv', V9D2_S8), 'rb').read()
        sha(os.path.join(V9D2_OUT, 'csv', V9D2_S8))
        r2 = _v9d2_csv_rows(r2b)
        diff3 = sorted((y[0], r2[0][j]) for x, y in zip(r2[1:], new_s8[1:]) for j in range(len(r2[0])) if x[j] != y[j])
        want3 = sorted([(k, 'written_in_paper') for k in changed_wip] + [(V9D2R3_D19['no'], 'operands')])
        check('v9d2r3_s8_declared_cells_vs_rev2', 'S8_pairwise_comparisons.csv against the committed revision 2 '
              f'({V9D2_OUT}): the header + paper_status (last column); the 100 rows in order; besides the new column '
              'exactly the refreshed written_in_paper cells and the D19 operands differ (no number, class or other cell)',
              new_s8[0] == r2[0] + [V9D2R3_STATUS_COL] and [x[0] for x in r2[1:]] == [y[0] for y in new_s8[1:]] and
              all(len(y) == len(r2[0]) + 1 for y in new_s8) and diff3 == want3,
              {'n_cells': len(diff3), 'cells': diff3})
        r3 = {'ev': ev3, 'counts': cnt3, 'changed_written_in_paper': changed_wip, 'diff_vs_rev2': diff3,
              'rev2_csv_sha256': hashlib.sha256(r2b).hexdigest(), 'main_tex_sha256':
              hashlib.sha256(ms_tex.encode('utf-8')).hexdigest(),
              'numbering': {'path': V9D2R3_NUMBERING[0], 'sha256': hashlib.sha256(num_raw).hexdigest()}}
    r4 = None
    if rev == 4:
        # (2) the D58-D60 comparison text; (4) the column v7_no removed -- checked here and against revision 3
        cmp_i, v7_i = new_s8[0].index('comparison'), new_s8[0].index(V9D2R4_V7_COL)
        old_c, new_c = V9D2R4_CMP['csv']
        cmp_old = {y_[0]: y_[cmp_i] for y_ in new_s8[1:] if old_c in y_[cmp_i]}
        check('v9d2r4_csv_d58_d60_comparison', f'S8 CSV comparison text: {old_c} occurs exactly in D58, D59, D60, once '
              f'each, at the end of the cell; each becomes {new_c} (the rest of the cell unchanged)',
              sorted(cmp_old) == sorted(V9D2R4_CMP_ROWS) and
              all(v.count(old_c) == 1 and v.endswith(' ' + old_c) for v in cmp_old.values()), cmp_old)
        for y_ in new_s8[1:]:
            if y_[0] in V9D2R4_CMP_ROWS:
                y_[cmp_i] = y_[cmp_i].replace(old_c, new_c)
        v7map = {y_[0]: y_[v7_i] for y_ in new_s8[1:]}
        new_s8 = [y_[:v7_i] + y_[v7_i + 1:] for y_ in new_s8]
        s8_bytes = _v9d2_csv_bytes(new_s8)
        # against the committed revision-3 part: v7_no dropped there, exactly the three comparison cells differ
        r3b = open(os.path.join(V9D2R3_OUT, 'csv', V9D2_S8), 'rb').read()
        sha(os.path.join(V9D2R3_OUT, 'csv', V9D2_S8))
        r3c = _v9d2_csv_rows(r3b)
        r3v7 = r3c[0].index(V9D2R4_V7_COL)
        r3_drop = [x[:r3v7] + x[r3v7 + 1:] for x in r3c]
        diff4 = sorted((y[0], r3_drop[0][j], x[j], y[j]) for x, y in zip(r3_drop[1:], new_s8[1:])
                       for j in range(len(r3_drop[0])) if x[j] != y[j])
        v7_r3 = {x[0]: x[r3v7] for x in r3c[1:]}
        v7_counts = {'D-number': sum(v.startswith('D') for v in v7map.values()),
                     'new': sum(v == 'new' for v in v7map.values())}
        check('v9d2r4_s8_vs_rev3', 'S8_pairwise_comparisons.csv against the committed revision 3 '
              f'({V9D2R3_OUT}): header = revision 3\'s without v7_no (every other column in the same order); the 100 '
              'rows in order with the same D-identifiers; every row one cell shorter; besides the removed column exactly '
              'the comparison cells of D58, D59, D60 differ, each by the declared text only; the removed v7_no values = '
              'revision 3\'s for all 100 rows (72 D-numbers, 28 new)',
              new_s8[0] == r3_drop[0] and r3c[0][r3v7] == V9D2R4_V7_COL and r3v7 == 1 and
              [x[0] for x in r3c[1:]] == [y[0] for y in new_s8[1:]] == [f'D{i}' for i in range(1, 101)] and
              all(len(y) == len(r3c[0]) - 1 for y in new_s8) and
              [(d[0], d[1]) for d in diff4] == [(k, 'comparison') for k in V9D2R4_CMP_ROWS] and
              all(d[3] == d[2].replace(old_c, new_c) and d[2].count(old_c) == 1 for d in diff4) and
              v7_r3 == v7map and v7_counts == {'D-number': 72, 'new': 28},
              {'cells': diff4, 'v7_counts': v7_counts})
        r4 = {'cmp_old': cmp_old, 'cmp_new': {k: dict((y[0], y[cmp_i]) for y in new_s8[1:])[k] for k in cmp_old},
              'v7map': v7map, 'v7_counts': v7_counts, 'diff_vs_rev3': diff4,
              'rev3_csv_sha256': hashlib.sha256(r3b).hexdigest()}
    os.makedirs(os.path.join(out, 'csv'), exist_ok=True)
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    for f, b in csv0.items():
        with open(os.path.join(out, 'csv', f), 'xb') as h:
            h.write(s8_bytes if f == V9D2_S8 else b)
    PROV.clear()
    PROV.update(deepcopy(prov0))
    PROV['csv'][V9D2_S8]['columns'][V9D2_LOC_COL] = V9D2_LOC_DESC
    for x, pr in zip(lm['rows'], PROV['csv'][V9D2_S8]['rows']):
        pr[V9D2_LOC_COL] = {'map': lm['path'], 'map_sha256': lm['sha256'], 'no': x['no'], 'source': x['source'],
                            'source_sha256': x['source_sha256']}
        if r2map:
            pr[V9D2_LOC_COL].update(column='location_csv', basis=x['basis'])
        if d71_rec and x['no'] == d71_rec['no']:
            for c in V9D2R2_D71['cells']:
                pr[c] = {'authorized_exception': d71_rec['authorized_by'], 'v8': pr.get(c), **d71_rec[c]}
            pr['other_terms']['operands'] = [p_['coordinated_minus_centralized_EUR_day'] for p_, r_ in
                                             zip(cprov, crow) if r_['scenario_count'] == 1]
        if rev >= 2 and x['no'] in V9D2R2_NOTES:
            pr['note'] = {'authorized_change': V9D2R2_STRICT, 'v8': pr.get('note'),
                          'v9_draft2': V9D2R2_NOTES[x['no']][1]}
    s9_text, prov_str = old['s9.tex'], None
    if rev >= 2:
        prov_str = _v9d2r2_prov_strings(PROV)
        check('v9d2r2_provenance_strings', 'provenance strings stating the same-plan rule (strict form) and the order of '
              'the D-numbers (as in v8): each declared old string replaced at its path exactly the declared number of '
              'times, and nowhere else present', all(prov_str[w] == [k, k] for w, _o, _n, k in V9D2R2_PROV_STRINGS),
              prov_str)
        n_s9 = s9_text.count(V9D2R2_S9_EDIT[0])
        s9_text = s9_text.replace(*V9D2R2_S9_EDIT)
        check('v9d2r2_s9_strict_sentence', 's9.tex = v8\'s with the one declared edit (the same-plan rule: \\ge -> >, '
              'strict boundary); no other statement of the rule with \\ge', n_s9 == 1 and
              'ge R + 3' not in s9_text and s9_text.replace(*V9D2R2_S9_EDIT[::-1]) == old['s9.tex'], n_s9)
    if rev >= 3:    # the provenance of the S8 CSV: the new column, the refreshed cells, the numbering text, D19
        cols = PROV['csv'][V9D2_S8]['columns']
        cols_rev2 = {c: cols.get(c) for c in V9D2R3_COL_DESC}
        cols.update(V9D2R3_COL_DESC)
        n_no = 0
        for x, pr in zip(new_s8[1:], PROV['csv'][V9D2_S8]['rows']):
            e = r3['ev'][x[0]]
            if (pr.get('no') or {}).get('formula') == f'row number, {V9D2R2_ORDER}':
                pr['no']['formula'] = f'row number. {V9D2R3_ORDER}'
                n_no += 1
            pr['written_in_paper'] = {
                'formula': 'items printed in main.tex at the manuscript commit, at the locations of where_in_paper '
                           '(see paper_status); checked by v9d2r3_written_in_paper',
                'manuscript': V9D2_REV, 'paper_status': e['status'], 'items': e['items'],
                'locations': e['locations'], 'derivation': e['derivation'], 'checks': e['checks'],
                'changed_from_rev2': e['written_in_paper'] != e['rev2'],
                'rev2': {'written_in_paper': e['rev2'], 'provenance': pr.get('written_in_paper')},
                **({'authorized_change': V9D2R3_ORDER_TASK + ': refreshed against 43f4a56'} if x[0] in V9D2R3_40 else {}),
                **({'extension': V9D2R3_EXTENSIONS[x[0]]} if x[0] in V9D2R3_EXTENSIONS else {})}
            pr[V9D2R3_STATUS_COL] = {'formula': 'how main.tex at the manuscript commit reports the value: reported / '
                                                'derived / supplement_only (the evidence: written_in_paper)',
                                     'value': e['status'], 'manuscript': V9D2_REV}
            if x[0] == V9D2R3_D19['no']:
                pr['operands'] = {'formula': (pr.get('operands') or {}).get('formula'),
                                  'authorized_change': V9D2R3_ORDER_TASK + ': the operand description of D19',
                                  'rev2': V9D2R3_D19['csv'][0], 'v9_draft2r3': V9D2R3_D19['csv'][1],
                                  'table_s12': {'rev2': V9D2R3_D19['s12'][0], 'v9_draft2r3': V9D2R3_D19['s12'][1]},
                                  'meaning': '100 (F(E14) - F(E23)) / I(E23) = the value stored (unchanged)',
                                  'check': e['d19']}
        check('v9d2r3_provenance_s8', 'provenance of the S8 CSV: column descriptions of no (the author\'s numbering '
              'sentence), written_in_paper and paper_status replaced (the revision-2 texts recorded); every row\'s '
              'no formula carries the sentence (100), its written_in_paper evidence and paper_status; D19 operands '
              'recorded', n_no == 100 and cols_rev2['no'] == f'comparison number, {V9D2R2_ORDER}' and
              cols_rev2[V9D2R3_STATUS_COL] is None and
              all(V9D2R3_STATUS_COL in pr for pr in PROV['csv'][V9D2_S8]['rows']), {'n_no': n_no,
                                                                                     'columns_rev2': cols_rev2})
        r3['columns_rev2'] = cols_rev2
    if rev == 4:    # the provenance of the S8 CSV: relative_pct description, D58-D60 comparison, v7_no to internal
        cols = PROV['csv'][V9D2_S8]['columns']
        rel_rev3 = cols['relative_pct']
        cols['relative_pct'] = V9D2R4_REL_DESC
        v7_desc = cols.pop(V9D2R4_V7_COL)
        v7_rows = [pr.pop(V9D2R4_V7_COL, None) for pr in PROV['csv'][V9D2_S8]['rows']]
        for x, pr in zip(new_s8[1:], PROV['csv'][V9D2_S8]['rows']):
            if x[0] in V9D2R4_CMP_ROWS:
                pr['comparison'] = {'formula': (pr.get('comparison') or {}).get('formula'),
                                    'authorized_change': V9D2R4_ORDER_TASK + ': the D58-D60 comparison text',
                                    'rev3': r4['cmp_old'][x[0]], 'v9_draft2r4': r4['cmp_new'][x[0]],
                                    'table_s12': {'rev3': V9D2R4_CMP['s12'][0], 'v9_draft2r4': V9D2R4_CMP['s12'][1]}}
        v7_src = [json.dumps(v, sort_keys=True) for v in v7_rows]
        check('v9d2r4_provenance_s8', 'provenance of the S8 CSV: the relative_pct column description = the ruling (the '
              'README text); v7_no absent from the column descriptions and from all 100 rows (its description and the '
              'one per-row source kept in v9_draft2.v7_no_internal); column descriptions = the 20 CSV columns; D58-D60 '
              'comparison provenance records the change',
              cols['relative_pct'] == V9D2R4_REL_DESC and rel_rev3 != V9D2R4_REL_DESC and
              V9D2R4_V7_COL not in cols and sorted(cols) == sorted(new_s8[0]) and
              all(V9D2R4_V7_COL not in pr for pr in PROV['csv'][V9D2_S8]['rows']) and len(set(v7_src)) == 1 and
              v7_rows[0] is not None and
              all('authorized_change' in PROV['csv'][V9D2_S8]['rows'][int(k[1:]) - 1]['comparison']
                  for k in V9D2R4_CMP_ROWS),
              {'relative_pct_rev3': rel_rev3, 'v7_no_description_rev3': v7_desc, 'v7_no_row_sources': len(set(v7_src))})
        r4.update(relative_pct_rev3=rel_rev3, v7_internal={
            'column': V9D2R4_V7_COL, 'ruling': V9D2R4_ORDER_TASK + ': the column v7_no removed from the reader-facing '
                                                                   'CSV and README; the historical mapping kept here',
            'column_description_rev3': v7_desc, 'row_provenance_rev3': v7_rows[0], 'rows': len(v7_rows),
            'mapping_D_to_v7': r4['v7map'], 'counts': r4['v7_counts']})
    if rev >= 2:
        write_csv(out, V9D2_CENTRAL, V9D2R2_CENTRAL_COLS, crow, cprov, V9D2R2_CENTRAL_DESC)
    else:
        write_csv(out, V9D2_CENTRAL, V9D2_CENTRAL_COLS, crow, cprov, V9D2_CENTRAL_DESC)
    for f in sorted(os.listdir(os.path.join(V9D2_SRC, 'figures'))):
        shutil.copyfile(os.path.join(V9D2_SRC, 'figures', f), os.path.join(out, 'figures', f))
    with open(os.path.join(out, 's9.tex'), 'x', encoding='utf-8') as h:
        h.write(s9_text)

    # ---- values of the prose, from the sources ------------------------------------------------------------------------
    V = {}
    st = rd['S5_coordination_benchmark_starts.csv']
    nn = [x for x in st if x['arrangement'] == 'Coordinated, nonnegative DN imports'][0]
    ind = [x for x in st if x['arrangement'] == 'Independent DSO dispatch']
    ind_low = [x for x in ind if x['lowest_of_starts'] == 'yes'][0]
    V['nonneg_keur'] = fmt(float(nn['increase_over_coordinated_eur']), 1, scale=1e3)
    V['ind_meur'] = fmt(float(ind_low['increase_over_coordinated_eur']), 1, scale=1e6)
    V['ind_pct'] = fmt(float(ind_low['increase_over_coordinated_pct']), 3)
    V['ind_saving_pct'] = fmt(float(s8v['D5']['difference']), 1)
    V['ind_curt'] = fmt(float(ind_low['curtailed_res_GWh']), 1)
    shown = {x['solver_start']: fmt(float(x['Q_eur']), 1, scale=1e3) for x in ind}
    warm = [k for k in shown if k.startswith(('warm', 'perturbed warm'))]
    check('v9d2_s5_values', 'S5 prose values: D10 = the nonnegative-imports increase; D4 = the independent-dispatch '
          'increase at its lowest start; the lowest start is the warm start from the coordinated solution; the two warm '
          'starts show the same cost (k EUR, one decimal)',
          float(s8v['D10']['difference']) == float(nn['increase_over_coordinated_eur']) and
          abs(float(s8v['D4']['difference']) - float(ind_low['increase_over_coordinated_eur'])) < 1e-6 and
          ind_low['solver_start'].startswith('warm start (coordinated') and len(warm) == 2 and
          len({shown[k] for k in warm}) == 1, {'shown_k_eur': shown, 'values': dict(V)})
    V['ind_all_three_same_display'] = len(set(shown.values())) == 1
    V['D71'] = f"{float(s8v['D71']['difference']):.3f}"
    V['D69'] = f"{float(s8v['D69']['difference']):.3f}"
    V['D70'] = f"{float(s8v['D70']['difference']):.3f}"
    V['cyc_w25'] = crow[4]['coordination_cycles']
    V['cyc_s35'] = crow[5]['coordination_cycles']
    if rev >= 2:    # C5-C7 values, from the sources
        V['ind_n_starts_word'] = _v9d2_word(len(ind))
        V['ind_pct_1'] = fmt(float(ind_low['increase_over_coordinated_pct']), 1)
        for k_, r_ in (('w_b_1', crow[4]), ('w_b_2', crow[5])):
            w_ = r_[V9D2R2_WEIGHT_COL[1]]
            V[k_] = fmt(w_, 0) if w_ == round(w_) else fmt(w_, 3)
        check('v9d2r2_s5_values', 'C5-C7 values from the sources: all three starts of independent dispatch show the same '
              'cost (k EUR, one decimal); the increase in % to one decimal; the operating-cost weights w_b of the two '
              'nine-scenario days (2025 winter, 2035 summer; = 5 x 91 / 1.02^(y - 2025)) as printed; = the values the '
              'task states', len(ind) == 3 and V['ind_all_three_same_display'] and
              (crow[4]['year'], crow[4]['season'], crow[5]['year'], crow[5]['season']) == (2025, 'Winter', 2035, 'Summer')
              and all(abs(r_[V9D2R2_WEIGHT_COL[1]] - 5 * 91 / 1.02 ** (r_['year'] - 2025)) < 1e-9
                      for r_ in crow[4:]) and
              [V['ind_n_starts_word'], V['ind_pct_1'], (V['w_b_1'], V['w_b_2'])] == [
                  V9D2R2_LITERALS['C5'], V9D2R2_LITERALS['C6'], V9D2R2_LITERALS['C7']],
              {k_: V[k_] for k_ in ('ind_n_starts_word', 'ind_pct_1', 'w_b_1', 'w_b_2')} |
              {'w': [crow[4][V9D2R2_WEIGHT_COL[1]], crow[5][V9D2R2_WEIGHT_COL[1]]], 'shown_k_eur': shown})
    # S6
    s6 = {lvl: rd[f] for lvl, f in (('half', 'S6_screening_half_base_prices.csv'), ('base', 'S6_screening_base_prices.csv'))}
    scr = {k: [x for x in v if x['stage'] == 'screen'] for k, v in s6.items()}
    lad = {k: [x for x in v if x['stage'] == 'ladder'] for k, v in s6.items()}
    cnt = {k: {c: sum(x['class'] == c for x in v if x['stage'] != 'reference') for c in ('worse', 'candidate',
                                                                                       'unresolved')}
           for k, v in s6.items()}
    best = {}
    for k, v in scr.items():
        bb = {}
        for x in v:
            kk = (int(x['node']), int(x['installation_year']))
            bb[kk] = min(bb.get(kk, math.inf), float(x['F_exit_eur']))
        best[k] = sorted(sorted(bb, key=bb.get)[:2])
    check('v9d2_s6_design', 'S6: per price level 18 screening rows (0.25 MVA with 0.5 and 1 MWh at nodes 5, 7, 9 in '
          '2025, 2030, 2035) and 4 ladder rows (0.5 and 1 MVA at nodes 5 and 9 in 2030; 1 and 2 MWh at 0.5x, 2 and 4 MWh '
          'at 1x) = 22 rows excluding the reference; the two lowest-cost node-year combinations of the screening rows '
          'are nodes 5 and 9 in 2030 at both levels',
          all(len(scr[k]) == 18 and len(lad[k]) == 4 and len(s6[k]) == 23 for k in s6) and
          all({x['power_MVA'] for x in scr[k]} == {'0.25'} and {x['energy_MWh'] for x in scr[k]} == {'0.5', '1.0'} and
              {x['node'] for x in scr[k]} == {'5', '7', '9'} and
              {x['installation_year'] for x in scr[k]} == {'2025', '2030', '2035'} for k in s6) and
          {(x['power_MVA'], x['energy_MWh'], x['node'], x['installation_year']) for x in lad['half']} ==
          {(p, e, n, '2030') for p, e in (('0.5', '1.0'), ('1.0', '2.0')) for n in ('5', '9')} and
          {(x['power_MVA'], x['energy_MWh'], x['node'], x['installation_year']) for x in lad['base']} ==
          {(p, e, n, '2030') for p, e in (('0.5', '2.0'), ('1.0', '4.0')) for n in ('5', '9')} and
          best['half'] == best['base'] == [(5, 2030), (9, 2030)], {'best_node_year': best})
    check('v9d2_s6_counts', 'S6 class counts: 0.5x 19 worse / 3 unresolved; 1x 16 candidates / 6 unresolved',
          cnt['half'] == {'worse': 19, 'candidate': 0, 'unresolved': 3} and
          cnt['base'] == {'worse': 0, 'candidate': 16, 'unresolved': 6}, cnt)
    lat, _info = SD.build_lattice(REPO)
    import p515_s56_neighbourhood as NB
    x0z = lat.x0() if callable(lat.x0) else lat.x0
    nbp = NB.s56_neighbourhood(lat, tuple(x0z), keep_points=True)
    nb_lab = sorted(lat.label(tuple(p['z'])) for p in nbp['points'] if p['class'] in NB.CLASS_ORDER)
    lab_of = {}
    for x in scr['half']:
        lab_of[(f"n{x['node']}_y{x['installation_year']}_p0.25_e{float(x['energy_MWh']):g}")] = x['class']
    nb_cls = {c: sum(lab_of.get(lb) == c for lb in nb_lab) for c in ('worse', 'unresolved')}
    fp = J(PH1)['report']['search_report']
    check('v9d2_s6_neighbours', 'the 18 neighbors of the plan without storage (lattice neighbourhood, recomputed) are '
          'the 18 screening rows at 0.5x: 15 worse, 3 unresolved, = the final poll of the 0.5x search record',
          len(nb_lab) == 18 and set(nb_lab) == set(lab_of) and nb_cls == {'worse': 15, 'unresolved': 3} and
          fp['final_poll']['N'] == 18 and fp['class_partition_final_poll']['worse'] == 15 and
          fp['class_partition_final_poll']['unresolved'] == 3, {'neighbours': nb_lab, 'classes': nb_cls,
                                                                'final_poll': fp['class_partition_final_poll']})
    pil = sorted(x['plan'] for x in s6['base'] if x['evaluated_at'] == 'stopping-rule view of the settled pilot '
                                                                     'evaluation')
    corr = [x for x in s6['base'] if x['plan'] == '0.25 MVA/0.5 MWh at node 9 in 2025']
    check('v9d2_s6_records', 'S6 at 1x: exactly the plan without storage and the reference investment are taken from '
          'the pilot evaluations; the corrected row (0.25 MVA/0.5 MWh at node 9 in 2025) is unresolved at its '
          'stopping-rule depth; the 0.5x rows are all at the stopping-rule depth',
          pil == ['0.25 MVA/1 MWh at node 7 in 2025', 'no storage'] and len(corr) == 1 and
          corr[0]['class'] == 'unresolved' and corr[0]['evaluated_at'] == 'stopping-rule depth' and
          all(x['evaluated_at'] == 'stopping-rule depth' for x in s6['half']), {'pilot_rows': pil, 'corrected': corr})
    # S7: the campaign count (accounting record) and the E-ranges (the v8 part's provenance of each row)
    acc = J(ACCOUNTING_V2)
    ta = acc['blocks']['a']['totals']
    fam = {v['root']: (b, k, v) for b in ('a', 'c') for k, v in acc['blocks'][b]['families'].items()}
    s7 = rd['S7_evaluation_record.csv']
    s7p = prov0['csv']['S7_evaluation_record.csv']['rows']
    roots = []
    for pr in s7p:
        d = pr['F_eur'].get('path') or pr['F_eur'].get('eval_dir') or ''
        m = [rt for rt in fam if d.startswith(rt + '/')]
        roots.append(m[0] if len(m) == 1 else None)
    rng = {'ep': [i for i, rt in enumerate(roots) if rt and fam[rt][0] == 'a' and s7[i]['model'] == 'Expected-profile'],
           'sp': [i for i, rt in enumerate(roots) if rt and fam[rt][0] == 'a' and s7[i]['model'] == 'Scenario set'],
           'c': [i for i, rt in enumerate(roots) if rt and fam[rt][0] == 'c'],
           'none': [i for i, rt in enumerate(roots) if rt is None]}
    per_fam = {}
    for i, rt in enumerate(roots):
        if rt:
            per_fam[fam[rt][1]] = per_fam.get(fam[rt][1], 0) + 1
    n_exit_half = fam[os.path.dirname(PH1)][2]['n_exit']
    n_exit_base = fam[os.path.dirname(PH2_V2)][2]['n_exit']
    check('v9d2_s7_campaign', 'accounting block a: 110 evaluations = 44 at the stopping-rule depth + 66 settled; the 44 = '
          'the 23 exits of the 0.5x search (its 22 S6 rows and the plan without storage) + the 21 exits of the 1x '
          'search (its S6 rows at the stopping-rule depth); block c: 4 evaluations',
          ta['n_evaluations_run'] == 110 and ta['n_exit'] == 44 and ta['n_settled'] == 66 and
          n_exit_half == 23 == len(s6['half']) and
          n_exit_base == 21 == sum(x['evaluated_at'] == 'stopping-rule depth' for x in s6['base']) and
          acc['blocks']['c']['totals']['n_evaluations_run'] == 4,
          {'a': {k: ta[k] for k in ('n_evaluations_run', 'n_exit', 'n_settled')}, 'exit_half': n_exit_half,
           'exit_base': n_exit_base})
    check('v9d2_s7_ranges', 'E1-E63 = the 63 settled expected-profile evaluations of block a (per family = its '
          'n_settled), E64-E66 = the three scenario-set evaluations of block a, E67-E70 = block c, E71-E73 outside the '
          'accounting blocks (the selected plan under the alternative aging settings); 73 rows, cycle 300',
          rng['ep'] == list(range(63)) and rng['sp'] == [63, 64, 65] and rng['c'] == [66, 67, 68, 69] and
          rng['none'] == [70, 71, 72] and len(s7) == 73 and all(x['cycles'] == '300' for x in s7) and
          all(per_fam[fam[rt][1]] == fam[rt][2]['n_settled'] for rt in fam if fam[rt][1] in per_fam) and
          sum(per_fam.get(fam[rt][1], 0) for rt in fam if fam[rt][0] == 'a') == ta['n_settled'] and
          all(s7[i]['plan'] == '1 MVA/4 MWh at node 5 in 2030' and s7[i]['model'] == 'Expected-profile'
              for i in rng['none']), {k: [s7[i]['row'] for i in v] for k, v in rng.items()} | {'per_family': per_fam})
    e14, e23 = s7[13], s7[22]
    check('v9d2_s7_identities', 'E14 = no storage, expected-profile, 1x, C&C with credit; E23 = 1 MVA/4 MWh at node 5 '
          'in 2030, expected-profile, 1x, C&C with credit; D1 = E23 - E14',
          e14['row'] == 'E14' and e14['plan'] == 'no storage' and e14['price_level'] == '1x' and
          e23['row'] == 'E23' and e23['plan'] == '1 MVA/4 MWh at node 5 in 2030' and e23['price_level'] == '1x' and
          all(x['model'] == 'Expected-profile' and x['aging'] == 'Cycling and calendar aging' and
              x['terminal_credit'] == 'in objective' for x in (e14, e23)) and s8v['D1']['operands'] == 'E23 - E14',
          [e14, e23])
    ep = [x for x in s7 if x['model'] == 'Expected-profile']
    sp = [x for x in s7 if x['model'] == 'Scenario set']
    check('v9d2_s7_checks', 'every expected-profile row 5/5 limits and settled; scenario-set rows: limits not applied, '
          'Pi, A and G empty', all(x['gates_passed'] == '5/5' and x['settled'] == 'yes' for x in ep) and
          all(x['gates_passed'] == 'not applied' and x['Pi_eur'] == x['A_eur'] == x['G_eur'] == '' for x in sp),
          {'ep': len(ep), 'sp': len(sp)})
    mm = [float(x['interface_mismatch_max_kW']) for x in sp]
    V['mm_low'], V['mm_high'] = fmt(min(mm), 1), fmt(max(mm), 1)
    # S8
    d10 = json.loads(s8v['D10']['other_terms'])
    d82 = s8v['D82']
    d82_d, d82_nu = float(d82['difference']), float(d82['nu_sum_eur'])
    check('v9d2_s8_examples', 'S8 prose: D82 meets |dF| >= R and nu sum <= R/4 and lies within the reporting margin '
          '(class unresolved); D91, D92 are fixed-operation reweightings (not established); D10 threshold = 3 x the '
          'larger settling range; D69-D71 are the centralized comparisons',
          abs(d82_d) >= R and d82_nu <= R / 4 and abs(abs(d82_d) - R) <= BAND and
          d82['class'] == 'not significant (unresolved)' and
          all(s8v[k]['class'] == 'not established (fixed operation)' and 'operation fixed at 2 %' in
              s8v[k]['comparison'] for k in ('D91', 'D92')) and
          d10['resolution_threshold_eur'] == 3 * max(d10['settling_range_coordinated_eur'],
                                                     d10['settling_range_nrf_eur']) and
          all('centralized' in s8v[k]['comparison'] for k in ('D69', 'D70', 'D71')),
          {'D82': [d82_d, d82_nu], 'D10': d10})
    V['n_screen'] = len(scr['half'])

    # ---- the fragments ------------------------------------------------------------------------------------------------
    envs = {}
    for n in V9D2_FRAGS:
        e = [m.group(0) for m in V9D2_ENV_RX.finditer(old[n])]
        check(f'v9d2_envs::{n}', f'{n} of v8 holds {V9D2_ENV_COUNTS[n]} table environments, each once',
              len(e) == V9D2_ENV_COUNTS[n] and all(old[n].count(x) == 1 for x in e), len(e))
        envs[n] = e
    new_env, cap_rec = {}, {}
    for n, es in envs.items():
        new_env[n] = []
        for x in es:
            lab = re.search(r'\\label\{(tab:[^}]+)\}', x).group(1)
            i, j, c_old = _v9d2_caption(x)
            y = x[:i] + '\\caption{' + V9D2_CAPTIONS[lab] + '}' + x[j:]
            cap_rec[lab] = {'v8': c_old, 'v9_draft2': V9D2_CAPTIONS[lab]}
            new_env[n].append(y)
    check('v9d2_captions', 'every caption of S5-S8 replaced once (8 labels)', sorted(cap_rec) == sorted(V9D2_CAPTIONS),
          sorted(cap_rec))
    # Table S12: header (twice) and the location cell of every row, from the map
    t12 = new_env['s8.tex'][0]
    h_old, h_new = (V9D2_S12_HEAD.replace('@COLUMN@', w) for w in ('Where in the paper', 'Related result'))
    ok_h = t12.count(h_old) == 2
    t12 = t12.replace(h_old, h_new)
    lines, seen, cell_bad = t12.split('\n'), [], []
    for k, ln in enumerate(lines):
        m = re.match(r'(D\d+) & ', ln)
        if not m:
            continue
        body, end = ln[:-len(' \\\\')], ln[-len(' \\\\'):]
        head, _, cell = body.rpartition(' & ')
        seen.append(m.group(1))
        if end != ' \\\\' or cell != s8v[m.group(1)][V9D2_LOC_COL]:
            cell_bad.append(m.group(1))
        lines[k] = head + ' & ' + loc[m.group(1)] + end
    t12 = '\n'.join(lines)
    check('v9d2_s12_cells', 'Table S12: the header "Where in the paper" twice -> "Related result"; one row per S8 '
          'comparison in order; every v8 location cell = the v8 CSV where_in_paper and is replaced by the map',
          ok_h and seen == nos and not cell_bad, {'bad': cell_bad, 'n_rows': len(seen)})
    if rev >= 3:    # (3) the D19 operand description in Table S12: once, on the D19 row
        d19_ln = [ln for ln in t12.split('\n') if ln.startswith(V9D2R3_D19['no'] + ' & ')]
        check('v9d2r3_s12_d19_operands', 'Table S12: the bracketed operands of D19 (E23 $-$ E14) / I(E23) -> (E14 $-$ '
              'E23) / I(E23), the old text exactly once in the table and on the D19 row',
              t12.count(V9D2R3_D19['s12'][0]) == 1 and len(d19_ln) == 1 and V9D2R3_D19['s12'][0] in d19_ln[0] and
              V9D2R3_D19['s12'][1] not in t12, d19_ln)
        t12 = t12.replace(*V9D2R3_D19['s12'])
    if rev == 4:    # (2) the D58-D60 comparison text in Table S12: once on each of the three rows, nowhere else
        o12, n12 = V9D2R4_CMP['s12']
        rows12 = {ln.split(' & ', 1)[0]: ln for ln in t12.split('\n') if re.match(r'D\d+ & ', ln)}
        check('v9d2r4_s12_d58_d60_comparison', f'Table S12: {o12} exactly three times, once on each of the rows D58, '
              f'D59, D60 (in the comparison cell, before the bracketed operands); each becomes {n12}',
              t12.count(o12) == 3 and all(rows12[k].count(o12) == 1 for k in V9D2R4_CMP_ROWS) and n12 not in t12 and
              all(o12 + ' \\emph{[' in rows12[k] for k in V9D2R4_CMP_ROWS),
              {k: rows12[k] for k in V9D2R4_CMP_ROWS})
        t12 = t12.replace(o12, n12)
    new_env['s8.tex'][0] = t12
    E = new_env
    def EP(title, label):
        return '\\section{' + title + '}\n' + EURO_PROVIDE + '\n\\label{' + label + '}\n\n'
    for n, (t_old, t_new) in V9D2_TITLES.items():
        check(f'v9d2_title::{n}', f'the v8 title of {n} is "{t_old}"', f'\\section{{{t_old}}}\n' in old[n], t_old)
    s5 = (EP(V9D2_TITLES['s5.tex'][1], 'sec:supp-benchmark') +
          'Table~\\ref{tab:supp-benchmark-starts} compares coordinated operation with passive DN operation and '
          'independent DSO dispatch for a single realization of market and operating conditions, without storage and at '
          'half the base flexibility prices. Both static arrangements require nonnegative DN active-power imports. '
          f'Imposing the same restriction on coordinated operation increases its cost by only {V["nonneg_keur"]}'
          '~k\\euro{}. Table~\\ref{tab:supp-benchmark-networks} separates the TN and DN contributions to the cost '
          'differences.\n\n'
          'Operating cost $Q$ excludes interface settlements and is discounted at 2\\,\\% over 15 years. Curtailed '
          'renewable energy is the positive part of available power less dispatched power, aggregated with day and year '
          'weights without discounting. The investment evaluations in '
          'Sections~\\ref{sec:supp-screening}--\\ref{sec:supp-pairs} use different profiles or scenario sets.\n\n'
          f'Independent dispatch costs {V["ind_meur"]}~million~\\euro{{}} more than coordinated operation. This '
          f'difference is {V["ind_pct"]}\\,\\% of the coordinated cost, or a saving of {V["ind_saving_pct"]}\\,\\% '
          'relative to independent dispatch. The two warm starts for independent dispatch have the same displayed '
          'cost. The unrounded minimum corresponds to the coordinated warm start, with '
          f'{V["ind_curt"]}~GWh of curtailment.\n\n' +
          E['s5.tex'][0] + '\n\n' + E['s5.tex'][1] + '\n\n'
          '\\paragraph{Centralized AC-OPF.}\n'
          'Table~B.1 of the article compares daily costs without storage at half the base flexibility prices. The file '
          '\\texttt{' + V9D2_CENTRAL.replace('_', '\\_') + f'}} gives the {_v9d2_word(len(crow))} comparisons before rounding. '
          'Differences equal coordinated minus centralized cost, with centralized cost as the denominator for relative '
          'differences.\n\n'
          f'For the {_v9d2_word(sum(x["scenario_count"] == 1 for x in crow))} days of 2025 evaluated under a single realization, costs include generation and '
          'demand flexibility and exclude numerical penalties. The largest absolute difference was '
          f'{V["D71"]}~\\euro{{}} per day (D71). For the nine joint scenarios, the comparison uses expected daily '
          'operating costs excluding interface settlements. The coordinated evaluations ran for '
          f'{V["cyc_w25"]} cycles in winter 2025 and {V["cyc_s35"]} in summer 2035. Multiplying the daily differences '
          f'by the respective discounted block weights gives {V["D69"]}~\\euro{{}} and {V["D70"]}~\\euro{{}} (D69 and '
          'D70).\n')
    s6t = (EP(V9D2_TITLES['s6.tex'][1], 'sec:supp-screening') +
           f'At each price level, the search first screened {V["n_screen"]} configurations combining a 0.25~MVA '
           f'converter and either 0.5 or 1~MWh with {_v9d2_word(3)} nodes (5, 7 and 9) and {_v9d2_word(3)} '
           'installation years (2025, 2030 and 2035). The two lowest-cost node--year combinations were nodes~5 and~9 '
           'in 2030. At each of these nodes, the search screened two additional units rated at 0.5 and 1~MVA, paired '
           'respectively with 1 and 2~MWh at half prices or 2 and 4~MWh at base prices (Appendix~B.1).\n\n'
           'Tables~\\ref{tab:supp-screening-half-base} and~\\ref{tab:supp-screening-base} give expected-profile costs '
           'in euros at the cycle when the residual stopping rule was met. Total discounted cost at 2\\,\\% is '
           '$F=I+Q-C^{\\text{Salvage}}$. A negative $\\Delta F=F(\\boldsymbol{x})-F(\\boldsymbol{0})$ favors '
           'investment. Screening guides initialization and identifies candidates for confirmation. Final comparisons '
           'use the evaluations in Section~\\ref{sec:supp-record}.\n\n'
           'For each evaluation, $\\delta$ is the largest absolute one-cycle change in $F$ over the ten cycles ending at '
           'the stopping cycle. The allowance $\\bar{\\varepsilon}$ is the larger of 17.49~k\\euro{} and the sum of '
           '$\\delta$ for the candidate and the no-storage reference. With $R=10$~k\\euro{}, the search classifies a '
           'plan as worse if $\\Delta F\\ge R+\\bar{\\varepsilon}$, as a candidate if '
           '$\\Delta F\\le -R+\\bar{\\varepsilon}$, and as unresolved otherwise. The CSV files also give the '
           'classification using the fixed allowance of 17.49~k\\euro{} alone.\n\n'
           f'At half prices, {cnt["half"]["worse"]} of the {len(s6["half"]) - 1} configurations were worse and '
           f'{_v9d2_word(cnt["half"]["unresolved"])} were unresolved. The {len(nb_lab)} neighbors of the no-storage '
           f'plan in Appendix~B.1 form a subset of these configurations, with {nb_cls["worse"]} worse and '
           f'{_v9d2_word(nb_cls["unresolved"])} unresolved. At base prices, {cnt["base"]["candidate"]} configurations '
           f'were candidates for confirmation and {_v9d2_word(cnt["base"]["unresolved"])} were unresolved.\n\n'
           '\\emph{Screening records.} At base prices, the no-storage and reference investment rows use the stopping '
           'cycles of the pilot evaluations. Accounting for recovered local solves showed that the 0.25~MVA/0.5~MWh '
           'unit at node~9 in 2025 met the stopping rule. Table~\\ref{tab:supp-screening-base} gives its corrected '
           'class (unresolved). This correction left all other rows and the search decisions unchanged.\n\n' +
           E['s6.tex'][0] + '\n\n' + E['s6.tex'][1] + '\n\n')
    s7t = (EP(V9D2_TITLES['s7.tex'][1], 'sec:supp-record') +
           f'The {ta["n_evaluations_run"]} evaluations in the main campaign comprised {ta["n_exit"]} screening '
           f'evaluations (Section~\\ref{{sec:supp-screening}}), {len(rng["ep"])} expected-profile evaluations '
           f'({s7[rng["ep"][0]]["row"]}--{s7[rng["ep"][-1]]["row"]}) and {_v9d2_word(len(rng["sp"]))} evaluations with '
           f'nine joint scenarios ({s7[rng["sp"][0]]["row"]}--{s7[rng["sp"][-1]]["row"]}). '
           f'{_v9d2_word(len(rng["c"]), cap=True)} further evaluations completed the price sensitivity analysis '
           f'({s7[rng["c"][0]]["row"]}--{s7[rng["c"][-1]]["row"]}) and {_v9d2_word(len(rng["none"]))} examined '
           f'alternative aging assumptions ({s7[rng["none"][0]]["row"]}--{s7[rng["none"][-1]]["row"]}). '
           f'Table~\\ref{{tab:supp-record-costs}} therefore lists {len(s7)} evaluations continued to cycle 300 with the '
           'stopping rule disabled. The same plan can appear under several settings.\n\n'
           'Each entry gives the node, installation year and converter rating and energy capacity in MVA and MWh, '
           f'respectively. A plus sign joins investment cohorts. {e23["row"]} denotes the selected 1~MVA/4~MWh unit '
           f'installed at node~5 in 2030, and {e14["row"]} denotes operation without storage at the same prices. Price '
           'factors are relative to the base flexibility prices.\n\n'
           'Total discounted cost at 2\\,\\% is $F=I+Q-C^{\\text{Salvage}}$, where $I$ is investment cost and $Q$ is '
           'expected operating cost excluding interface settlements. C\\&C includes cycling and calendar aging, Cyc '
           'includes cycling alone, and None omits both. For rows marked \\emph{no credit}, operation was re-optimized '
           'with $F=I+Q$. The terminal credit is then marked n.o.\\ (excluded from the objective).\n\n' +
           E['s7.tex'][0] + '\n\n'
           'Table~\\ref{tab:supp-record-terms} gives the cycle $k^\\ast$ at which the residual stopping rule would have '
           'been met and the range $\\nu$ of the cost over the last ten cycles. The diagnostics $\\Pi$, $A$ and $G$ '
           'denote the priced consensus residual, absolute priced consensus residual and priced physical slacks, '
           'respectively. For runs without terminal credit in the objective, the numerical checks still use the '
           'credit-inclusive cost to compute $\\nu$ and the pairwise variation $V$.\n\n'
           'All expected-profile evaluations met the five checks on interface mismatch ($\\le 12.5$~kW), shared ESS '
           'slacks ($\\le 10^{-5}$), closure slacks ($\\le\\tau^{\\text{Cl}}$), successful local solves and consistent '
           f'cohort efficiencies. For {s7[rng["sp"][0]]["row"]}--{s7[rng["sp"][-1]]["row"]}, only $\\nu$ enters the '
           'stability check. The five limits were not applied and $\\Pi$, $A$ and $G$ were not computed (n.c.).\n\n' +
           E['s7.tex'][1] + '\n\n'
           f'For {s7[rng["sp"][0]]["row"]}--{s7[rng["sp"][-1]]["row"]}, the maximum active-power mismatch across '
           f'blocks, scenarios and hours ranged from {V["mm_low"]} to {V["mm_high"]}~kW '
           '(Table~\\ref{tab:supp-record-scenario}). The priced mismatch uses the scenario energy price plus the '
           'TSO-side dual variable for the active-power deviation. It covers only interface active power and is '
           'reported separately from $\\Pi$. It plays no role in the comparison criteria.\n\n' +
           E['s7.tex'][2] + '\n\n')
    lead = S12_LAYOUT['31667b4']
    check('v9d2_s8_layout', 'v8 s8.tex keeps the draft-2 S12 layout lines (margin 1.24 cm) around the section',
          old['s8.tex'].startswith(lead[0][0] + '\n') and
          old['s8.tex'].endswith('\\end{longtable}}\n' + lead[1][0] + '\n\n'), lead)
    s8t = (lead[0][0] + '\n' + EP(V9D2_TITLES['s8.tex'][1], 'sec:supp-pairs') +
           'Table~\\ref{tab:supp-pairs} identifies the evaluations behind each comparison by their row numbers in '
           'Table~\\ref{tab:supp-record-costs} or by the benchmark in Section~\\ref{sec:supp-benchmark}. For two plans, '
           '$\\Delta F=F(\\boldsymbol{x})-F(\\boldsymbol{x}^{\\prime})$. A negative value favors the first plan. Thus '
           f'D1 compares {e23["row"]} with {e14["row"]}, and reversing its sign gives the net saving reported in the '
           'article. Price factors refer to the base flexibility prices.\n\n'
           'For expected-profile comparisons, the numerical variation is\n\\[\n'
           ' V=\\nu(\\boldsymbol{x})+\\nu(\\boldsymbol{x}^{\\prime})\n'
           ' +|\\Pi(\\boldsymbol{x})-\\Pi(\\boldsymbol{x}^{\\prime})|\n'
           ' +G(\\boldsymbol{x})+G(\\boldsymbol{x}^{\\prime}).\n\\]\n'
           'In addition to the five checks in Section~\\ref{sec:supp-record}, the comparison requires $V\\le R/4$ and '
           '$A(\\boldsymbol{x})+A(\\boldsymbol{x}^{\\prime})\\le R/2$, with $R=10$~k\\euro{}. For the nine joint '
           'scenarios, the only numerical stability check is $\\nu(\\boldsymbol{x})+\\nu(\\boldsymbol{x}^{\\prime})\\le '
           'R/4$.\n\n'
           '\\paragraph{Interpreting the classes.}\n'
           'The nominal thresholds for improvement and higher cost are $\\Delta F\\le -R$ and $\\Delta F\\ge R$, '
           'respectively. For reporting, the margin $\\bigl||\\Delta F|-R\\bigr|\\le 3$~k\\euro{} takes precedence. '
           'Differences with magnitudes from 7 to 13~k\\euro{}, inclusive, remain unresolved, as do comparisons that '
           'fail an applicable check. Smaller magnitudes passing the checks are numerically indistinguishable. Both '
           'outcomes are termed \\emph{not significant} in the article. This designation concerns numerical resolution '
           'and carries no statistical interpretation. For example, D82 meets the nominal magnitude and stability '
           'criteria but falls within the reporting margin.\n\n'
           'For comparisons of the same plan under different settings, \\emph{resolved} indicates that the direction '
           'of the change can be distinguished under the applicable numerical checks. For D91 and D92, the schedules '
           'obtained at a discount rate of 2\\,\\% were reweighted. The cost differences after re-optimizing both plans '
           'at each alternative rate have yet to be established.\n\n'
           '\\paragraph{Benchmark and component rows.}\n'
           'For the coordination benchmark, \\emph{starts} gives the range across the three static starts and '
           '\\emph{repr.} the reproducibility band of the coordinated cost. For the restriction on DN imports, the '
           'resolution threshold is three times the larger of the two settling ranges. A dash in the class column '
           'identifies descriptive quantities, including cost components, shares, utilization and differences from the '
           'centralized AC-OPF.\n\n' +
           E['s8.tex'][0] + '\n' + lead[1][0] + '\n\n')
    texts = {'s5.tex': s5, 's6.tex': s6t, 's7.tex': s7t, 's8.tex': s8t}
    c_rec = None
    if rev >= 2:    # the Planner corrections C4-C8 (declared in _v9d2r2_edits), each applied to exactly one place
        c_edits = _v9d2r2_edits(V, crow)
        texts, c_n = _v9d2r2_apply(texts, c_edits)
        check('v9d2r2_corrections_applied', 'C4-C8: each declared revision-1 (proposal) text occurs exactly once in its '
              'fragment and is replaced by the declared revision-2 text; no \\texttt left in S5-S8',
              all(v == 1 for v in c_n.values()) and sorted(c_n) == ['C4', 'C5', 'C6', 'C7', 'C8'] and
              not any('\\texttt' in t for t in texts.values()), c_n)
        c_rec = [{'id': cid, 'fragment': f, 'from': o, 'to': nw, 'occurrences': c_n[cid]} for cid, f, o, nw in c_edits]
    s8_sentence = None
    if rev == 4:    # (3) the author's numbering sentence, right after the sentence introducing Table S12
        t8_ = texts['s8.tex']
        n_anchor = t8_.count(V9D2R4_S8_EDIT[0])
        i_intro = t8_.find('Table~\\ref{tab:supp-pairs} identifies the evaluations behind each comparison')
        i_anchor = t8_.find(V9D2R4_S8_EDIT[0])
        texts['s8.tex'] = t8_.replace(*V9D2R4_S8_EDIT)
        para = texts['s8.tex'][i_intro:texts['s8.tex'].index('\n\n', i_intro)]
        check('v9d2r4_s8_numbering_sentence', 'S8 text: the author\'s numbering sentence (D1--D100) inserted once, '
              'immediately after the first sentence of the section, which introduces Table S12 ("Table~\\ref{tab:supp-'
              'pairs} identifies ... Section~\\ref{sec:supp-benchmark}."), in the same paragraph; the sentence absent '
              'before; no other change of the text',
              n_anchor == 1 and 0 <= i_intro < i_anchor and V9D2R4_S8_SENTENCE not in t8_ and
              texts['s8.tex'].count(V9D2R4_S8_SENTENCE) == 1 and V9D2R4_S8_SENTENCE in para and
              para.count('. ') >= 2 and para.split('. ')[1] + '.' == V9D2R4_S8_SENTENCE and
              texts['s8.tex'].replace(V9D2R4_S8_SENTENCE + ' ', '', 1) == t8_,
              {'paragraph': para})
        s8_sentence = {'latex': V9D2R4_S8_SENTENCE, 'reader_facing': V9D2R3_ORDER,
                       'placement': 'Section S8, first paragraph: immediately after its first sentence "Table S12 '
                                    'identifies the evaluations behind each comparison by their row numbers in Table '
                                    'S9 or by the benchmark in Section S5." and before "For two plans, ..."',
                       'paragraph': para}
    for n, t in texts.items():
        # environments = v8's, in order, captions (and Table S12's header and location cells) apart
        got = [m.group(0) for m in V9D2_ENV_RX.finditer(t)]
        check(f'v9d2_envs_kept::{n}', f'{n}: its environments = the edited v8 environments, in order, each once',
              got == E[n] and all(t.count(x) == 1 for x in got), len(got))
        back = []
        for x, x0 in zip(got, envs[n]):
            i, j, _c = _v9d2_caption(x)
            i0, j0, c0 = _v9d2_caption(x0)
            y = x[:i] + '\\caption{' + c0 + '}' + x[j:]
            if n == 's8.tex':
                y = y.replace(h_new, h_old)
                yl = y.split('\n')
                for k, ln in enumerate(yl):
                    m = re.match(r'(D\d+) & ', ln)
                    if m:
                        yl[k] = ln[:-len(' \\\\')].rpartition(' & ')[0] + ' & ' + s8v[m.group(1)][V9D2_LOC_COL] + ' \\\\'
                y = '\n'.join(yl)
                if rev >= 3:    # the declared D19 operand edit restored
                    y = y.replace(*V9D2R3_D19['s12'][::-1])
                if rev == 4:    # the declared D58-D60 comparison edit restored
                    y = y.replace(*V9D2R4_CMP['s12'][::-1])
            back.append(y == x0)
        check(f'v9d2_envs_verbatim::{n}', f'{n}: with the v8 caption (and, in Table S12, the v8 header and location '
              f'cells) restored, every environment is byte-identical to v8\'s', all(back) and len(back) == len(envs[n]),
              back)
        labs = re.findall(r'\\label\{([^}]+)\}', t)
        check(f'v9d2_labels::{n}', f'{n}: the labels of v8, in order', labs == re.findall(r'\\label\{([^}]+)\}', old[n]),
              labs)
        refs = set(re.findall(r'\\ref\{([^}]+)\}', t))
        check(f'v9d2_refs::{n}', f'{n}: every \\ref is a label of the supplement' + (
            ' (with the labels the revision-2 map cites in Table S12, each a label of the draft-1 .aux)'
            if r2map and n == 's8.tex' else ''), refs <= {
            'tab:supp-benchmark-starts', 'tab:supp-benchmark-networks', 'tab:supp-screening-half-base',
            'tab:supp-screening-base', 'tab:supp-record-costs', 'tab:supp-record-terms', 'tab:supp-record-scenario',
            'tab:supp-pairs', 'sec:supp-benchmark', 'sec:supp-screening', 'sec:supp-record', 'sec:supp-pairs'} | (
            {lb for v in loc.values() for lb in re.findall(r'\\ref\{([^}]+)\}', v) if lb in aux}
            if r2map and n == 's8.tex' else set()), sorted(refs))
        with open(os.path.join(out, n), 'x', encoding='utf-8') as h:
            h.write(t)
        check(f'fragment_starts_with_section::{n}', 'fragment starts with \\section{ (after the S12 layout line in s8)',
              t[len(lead[0][0]) + 1 if n == 's8.tex' else 0:].startswith('\\section{'))
        check(f'no_hard_coded_table_number::{n}', 'no hard-coded "Table S<n>"',
              not re.search(r'(Table|Section|Sect\.|Figure)s?[~ ]?S\d', t))
        qp = quote_paren_faults(t)
        check(f'quotes_and_parentheses_balanced::{n}', 'every line balances its LaTeX quotes and parentheses', not qp,
              qp[:10])
    hits = {n: v8_term_hits(t) for n, t in texts.items() if v8_term_hits(t)}
    check('v8_terms_absent', 'no "data-based", "price-taker", "original submission" or old price label as a level in '
          'S5-S8', not hits, hits)
    # the proposal: wording and the proposal's own CSV (information when another map is used)
    zb = open(V9D2_PROPOSAL, 'rb').read()
    with zipfile.ZipFile(io.BytesIO(zb)) as z:
        prop = {n: z.read(n).decode('utf-8') for n in V9D2_FRAGS}
        prop_csv = z.read(V9D2_CENTRAL)
    proposal_map = all(x['source'] == f'{V9D2_PROPOSAL}:S8_location_map.csv' for x in lm['rows'])
    eq = {n: texts[n] == prop[n] for n in V9D2_FRAGS}
    if proposal_map and rev == 1:
        check('v9d2_wording_equals_proposal', 'with the proposal\'s map, s5-s8.tex = the proposal\'s fragments byte for '
              f'byte (zip sha256 {V9D2_PROPOSAL_SHA[:8]})', hashlib.sha256(zb).hexdigest() == V9D2_PROPOSAL_SHA and
              all(eq.values()), eq)
    eq2 = None
    if rev >= 2:    # the proposal + C4-C8 + the Table S12 cells of the map in use
        want, _n = _v9d2r2_apply(prop, c_edits)
        pmap = {x['no']: x['location'] for x in _v9d2_locmap(V9D2_LOCMAP)['rows']}
        wl, p_bad = want['s8.tex'].split('\n'), []
        for k, ln in enumerate(wl):
            m = re.match(r'(D\d+) & ', ln)
            if m:
                head, _, cell = ln[:-len(' \\\\')].rpartition(' & ')
                p_bad += [] if cell == pmap[m.group(1)] else [m.group(1)]
                wl[k] = head + ' & ' + loc[m.group(1)] + ' \\\\'
        want['s8.tex'] = '\n'.join(wl)
        if rev >= 3:    # plus the declared D19 operand edit (once)
            want['s8.tex'] = want['s8.tex'].replace(*V9D2R3_D19['s12'])
        if rev == 4:    # plus the declared D58-D60 comparison edit (three rows) and the numbering sentence (once)
            want['s8.tex'] = want['s8.tex'].replace(*V9D2R4_CMP['s12']).replace(*V9D2R4_S8_EDIT)
        eq2 = {n: texts[n] == want[n] for n in V9D2_FRAGS}
        check('v9d2r2_wording_equals_proposal_plus_c4_c8', 's5-s8.tex = the proposal\'s fragments (zip sha256 '
              f'{V9D2_PROPOSAL_SHA[:8]}) with C4-C8 applied (each once) and the Table S12 location cells of the map in '
              'use (the proposal\'s cells = the proposal map)', hashlib.sha256(zb).hexdigest() == V9D2_PROPOSAL_SHA and
              all(eq2.values()) and all(v == 1 for v in _n.values()) and not p_bad, {'equal': eq2, 'bad': p_bad})
    cb = open(os.path.join(out, 'csv', V9D2_CENTRAL), 'rb').read()
    prop_cmp = prop_csv if rev == 1 else prop_csv.replace(V9D2R2_WEIGHT_COL[0].encode(), V9D2R2_WEIGHT_COL[1].encode(), 1)
    check('v9d2_central_equals_proposal_values', 'the six rows built from the records = the proposal\'s '
          'S5_centralized_cost_check.csv (its prepare.py output), byte for byte once its CRLF line ends (Python csv '
          'default) are read as the LF of every supplement CSV' + (' and its column discounted_block_weight is named '
                                                                  'operating_cost_weight (C7)' if rev >= 2 else '') +
          ' (information: the file is built, not copied)',
          cb == prop_cmp.replace(b'\r\n', b'\n') and b'\r' not in cb and prop_csv.count(b'\r\n') == 7 and
          prop_csv.count(V9D2R2_WEIGHT_COL[0].encode()) == 1,
          {'built_sha256': hashlib.sha256(cb).hexdigest(), 'proposal_sha256': hashlib.sha256(prop_csv).hexdigest(),
           'proposal_crlf_lines': prop_csv.count(b'\r\n')})

    # ---- provenance, checks ------------------------------------------------------------------------------------------
    GUARD.verify(0)
    check('zero_solves', 'SolveProfileGuard verified at 0 solves; pickle blocked and never called',
          GUARD.counts['permitted_solve'] == 0 and GUARD.counts['blocked_solve'] == 0 and
          PICKLE_COUNTS == {'load': 0, 'loads': 0}, {'guard': GUARD.counts, 'pickle': PICKLE_COUNTS})
    src_commit = subprocess.run(['git', 'log', '-1', '--format=%H', '--', V9D2_SRC], capture_output=True,
                                text=True).stdout.strip()
    PROV['schema'] = 'supplement_v9_draft2_results_provenance_v1'
    PROV['v9_draft2'] = {
        'manuscript_rev': V9D2_REV, 'manuscript_commit_full': r.stdout.strip(),
        'source_part': {'dir': V9D2_SRC, 'commit': src_commit,
                        'files_sha256': {f: sha256_file(os.path.join(V9D2_SRC, f)) for f in src_files}},
        'copied_byte_for_byte': sorted([f'csv/{f}' for f in csv0 if f != V9D2_S8] +
                                       [f'figures/{f}' for f in os.listdir(os.path.join(V9D2_SRC, 'figures'))] +
                                       (['s9.tex'] if rev == 1 else [])),
        'location_map': {k: lm[k] for k in ('path', 'sha256', 'header', 'sources')},
        'location_map_is_the_proposal_map': proposal_map,
        's8_csv': {'changed_column': V9D2_LOC_COL, 'cells_changed': len(diff_cells),
                   'v8_sha256': hashlib.sha256(csv0[V9D2_S8]).hexdigest(),
                   'sha256': hashlib.sha256(s8_bytes).hexdigest()},
        'proposal': {'zip': V9D2_PROPOSAL, 'zip_sha256': hashlib.sha256(zb).hexdigest(),
                     'fragments_equal': eq},
        'captions': cap_rec, 'titles': {n: list(v) for n, v in V9D2_TITLES.items()},
        'prose_values': V, 'table_b1': b1, 'inputs_sha256': dict(sorted(SHA.items())),
        'formulas': {'centralized_check': 'coordinated - centralized (the archived single-realization diff_eur is '
                                          'centralized - coordinated); relative = difference / centralized; nine '
                                          'scenarios: centralized = w_b_C_central_eur / w_b, difference = e_b / w_b, '
                                          'discounted difference = e_b'}}
    if rev >= 2:
        PROV['schema'] = 'supplement_v9_draft2_results_provenance_v2'
        PROV['v9_draft2'].update({
            'rev': 2, 'task': 'W-v9e', 'location_map_columns': {'Table S12': 'location', V9D2_LOC_COL: 'location_csv'},
            'd71_exception': d71_rec, 'planner_corrections': c_rec,
            'central_csv_column_renamed': {'from': V9D2R2_WEIGHT_COL[0], 'to': V9D2R2_WEIGHT_COL[1],
                                           'values': 'unchanged'}})
        PROV['v9_draft2']['s8_csv']['declared_cells_changed'] = [list(x) for x in declared]
        PROV['v9_draft2']['strict_same_plan_boundary'] = dict(
            strict_rec, provenance_strings={w: {'v8': o, 'v9_draft2': n_, 'replaced': prov_str[w][0]}
                                            for w, o, n_, _k in V9D2R2_PROV_STRINGS},
            s9_tex={'v8': V9D2R2_S9_EDIT[0], 'v9_draft2': V9D2R2_S9_EDIT[1]})
        PROV['v9_draft2']['order_of_numbers'] = {'ruling': 'Planner ruling, W-v9e review (TASKS 93b00e14)',
                                                 'text': V9D2R2_ORDER}
    if rev >= 3:
        PROV['schema'] = 'supplement_v9_draft2_results_provenance_v3'
        PROV['v9_draft2'].update({
            'rev': 3, 'task': 'W-v9g', 'author_order': V9D2R3_ORDER_TASK,
            'revision_2_part': {'dir': V9D2_OUT, 'commit': subprocess.run(
                ['git', 'log', '-1', '--format=%H', '--', V9D2_OUT], capture_output=True, text=True).stdout.strip(),
                'S8_csv_sha256': r3['rev2_csv_sha256']},
            'written_in_paper_refresh': {
                'manuscript_rev': V9D2_REV, 'main_tex_sha256': r3['main_tex_sha256'], 'numbering': r3['numbering'],
                'rows_of_the_w_v9e_trace': list(V9D2R3_40), 'extensions': V9D2R3_EXTENSIONS,
                'status_only': ['D6'], 'changed': r3['changed_written_in_paper'], 'status_counts': r3['counts'],
                'statuses': {k: v['status'] for k, v in r3['ev'].items()}},
            'd19_operands': {'csv': list(V9D2R3_D19['csv']), 'table_s12': list(V9D2R3_D19['s12']),
                             'check': r3['ev'][V9D2R3_D19['no']]['d19']},
            'columns_rev2': r3['columns_rev2'], 'columns_rev3': V9D2R3_COL_DESC,
            'cells_changed_vs_rev2': [list(x) for x in r3['diff_vs_rev2']]})
        PROV['v9_draft2']['order_of_numbers'] = {
            'ruling': V9D2R3_ORDER_TASK, 'text': V9D2R3_ORDER,
            'relation_to_v8': 'the D-numbers are those of supplement v8 (D1-D100 unchanged); internal record only',
            'rev2_text': V9D2R2_ORDER}
    if rev == 4:
        PROV['schema'] = 'supplement_v9_draft2_results_provenance_v4'
        PROV['v9_draft2'].update({
            'rev': 4, 'task': 'W-v9h', 'author_rulings_rev4': V9D2R4_ORDER_TASK,
            'revision_3_part': {'dir': V9D2R3_OUT, 'commit': subprocess.run(
                ['git', 'log', '-1', '--format=%H', '--', V9D2R3_OUT], capture_output=True, text=True).stdout.strip(),
                'S8_csv_sha256': r4['rev3_csv_sha256']},
            'relative_pct_description': {'rev3': r4['relative_pct_rev3'], 'v9_draft2r4': V9D2R4_REL_DESC},
            'd58_d60_comparison': {'rows': list(V9D2R4_CMP_ROWS), 'csv': list(V9D2R4_CMP['csv']),
                                   'table_s12': list(V9D2R4_CMP['s12']), 'rev3': r4['cmp_old'],
                                   'v9_draft2r4': r4['cmp_new']},
            'numbering_sentence_s8': s8_sentence,
            'v7_no_internal': r4['v7_internal'],
            'columns_removed_vs_rev3': [V9D2R4_V7_COL],
            'cells_changed_vs_rev3': [list(x) for x in r4['diff_vs_rev3']],
            's9_tex': 'unchanged from revision 3 (the Table S16 caption deferred to stage 3 by the author)'})
    PROV['tables']['tab:supp-pairs']['cells'] = ('no, comparison + operands, difference, V_pair_eur or the terms, '
                                                 'class, where_in_paper (the location map)')
    PROV['summary'] = dict(PROV.get('summary', {}), v9_draft2={'csv_added': [V9D2_CENTRAL], 'csv_changed': [V9D2_S8],
                                                                'location_map': lm['path']})
    with open(os.path.join(out, 'provenance.json'), 'x', encoding='utf-8') as fh:
        json.dump(PROV, fh, indent=1, sort_keys=True, default=str)
        fh.write('\n')
    n_ok = sum(1 for c in CHECKS if c['ok'])
    summary = {'location_map': lm['path'], 'location_map_sha256': lm['sha256'], 'proposal_map': proposal_map,
               'fragments_equal_proposal': eq, 'table_b1_entries_equal': b1['entries_equal'],
               's8_location_cells_changed': len(diff_cells)}
    if rev >= 2:
        summary.update(rev=rev, fragments_equal_proposal_plus_c4_c8=eq2, d71_cells_changed=list(V9D2R2_D71['cells']),
                       s8_declared_cells_changed=[list(x) for x in declared],
                       same_plan_strict={s_['no']: s_['v9_step_class'] for s_ in same_rec})
    if rev >= 3:
        summary.update(paper_status_counts=r3['counts'], written_in_paper_changed=r3['changed_written_in_paper'],
                       cells_changed_vs_rev2=[list(x) for x in r3['diff_vs_rev2']])
    if rev == 4:
        summary.update(cells_changed_vs_rev3=[list(x) for x in r4['diff_vs_rev3']],
                       columns_removed_vs_rev3=[V9D2R4_V7_COL], v7_no_counts=r4['v7_counts'],
                       numbering_sentence_s8=V9D2R4_S8_SENTENCE)
    with open(os.path.join(out, 'checks.json'), 'x', encoding='utf-8') as fh:
        json.dump({'schema': 'supplement_v9_draft2_results_checks_v1', 'n_checks': len(CHECKS), 'n_ok': n_ok,
                   'all_ok': n_ok == len(CHECKS), 'summary': summary, 'checks': CHECKS}, fh, indent=1, sort_keys=True,
                  default=str)
        fh.write('\n')
    print(f'checks {n_ok}/{len(CHECKS)}', flush=True)
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return 0 if n_ok == len(CHECKS) else 3


# ======================================================================================================================
#  results_v9d3: supplement v9 DRAFT 3 (--v9-draft3, task W-v9d; author order of 2026-12-19, supplement v9 stage 3,
#  TASKS.md "Supplement v9 -- stage 3"). Built on the committed results part of draft 2 revision 4 (results_v9d2r4,
#  never overwritten): s5-s8.tex, every CSV and every figure copied byte for byte; s9.tex = the external proposal's
#  s9.tex (manuscript_review/supplement_v9_proposals/JES_S9_proposal.zip, member s9.tex) with its five table
#  environments taken from the revision-4 part (table bodies from this writer; only the captions are the proposal's)
#  and the Planner corrections S3-C1 (the strict same-plan sentence of revision 4, after the "criteria of
#  Section S8" sentence) and S3-C2 (the SoH figure caption keeps the end-of-horizon SoH and the no-credit net savings,
#  author ruling 2026-12-12); S3-C3 restores nothing (every fact the shortened figure captions drop is stated in the S9
#  text or visible in the figure: V9D3_DROPPED); one layout edit S3-L1 (V9D3_L1_OLD: the grids on consecutive pages). Two hourly datasets are added: S9_adn7_interaction_2030_summer.csv,
#  copied byte for byte from data/SRP1/Results/P515S56/ms_figures_v5/ (sha256 5eba7918...), and
#  S9_tn_generation_2030_summer.csv, built here from the committed attribution budget of ms_figures_v5 (per-generator
#  changes and lower-limit flags) and the two archived evaluation workbooks (absolute conventional TN generation, read
#  with openpyxl; sha256 checked; no pickle, no model). Off by default; no other mode reaches main_v9_draft3. ZERO SOLVES.
# ======================================================================================================================
V9D3_OUT = os.path.join('manuscript_review', 'supplement_v9_build', 'parts', 'results_v9d3')
V9D3_SRC = V9D2R4_OUT
V9D3_TASK = 'W-v9d'
V9D3_ORDER = ('author order of 2026-12-19 with the stage-2 acceptance (TASKS.md, "Supplement v9 -- stage 3"): S9, the '
              'added 0.75x sentence of the opening and two hourly datasets from the committed proposal JES_S9; two '
              '2 x 2 seasonal grids (Figures S13-S16, S17-S20; 45 % of the text width, 2.5 % gap; aspect ratios, '
              'captions and numbering kept); the Table S16 caption from the proposal (deferred from stage 2); zero solves')
V9D3_PROPOSAL = os.path.join('manuscript_review', 'supplement_v9_proposals', 'JES_S9_proposal.zip')
V9D3_PROPOSAL_SHA = '6cc52da00d79838712bde68f9cdf5584b5aa7253dbb03038cdbcea3c3c84ec7c'
V9D3_PROPOSAL_MEMBERS = {   # the proposal members this writer reads (sha256 checked)
    's9.tex': '53d0bf378852d6688558ad5999b4f2769987cfd3e7efb31fd3576290747dd9d4',
    'S9_adn7_interaction_2030_summer.csv': '5eba7918b3150df379e25272228ef7ade6aca18759d7063a45731b0bceb2474f',
    'S9_tn_generation_2030_summer.csv': '881f5ee334d8f62c590b5dd0324463cada89463b3acf48ae7380c796e2c2d690'}
V9D3_FIG5 = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'ms_figures_v5')
V9D3_ADN7 = 'S9_adn7_interaction_2030_summer.csv'
V9D3_ADN7_SHA = '5eba7918b3150df379e25272228ef7ade6aca18759d7063a45731b0bceb2474f'
V9D3_TN = 'S9_tn_generation_2030_summer.csv'
V9D3_BUDGET = 'attribution_budget_2030_summer.csv'
V9D3_FIGDATA = 'ms_figures_v5_data.json'
V9D3_WB = (   # (tag, Table S9 row, evaluation directory, workbook sha256)
    ('no_storage', 'E14', os.path.join('data', 'SRP1', 'Results', 'P515S56', 'pilot_ev_v1', 'launches', 'launch_001',
                                       'evals', '142a02890a1d630f_x0_i1'),
     'ac4e3b53e7de8ee1f2d9742c16d1d4bce161cafaf9c74589c8a712ee78647fd0'),
    ('with_unit', 'E23', os.path.join('data', 'SRP1', 'Results', 'P515S56', 'phase2x_ev_v2', 'launches', 'launch_006',
                                      'evals', '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x'),
     '1897bdb731b26bdf33c2af0f3e2dc8edede8450f66f5006ffee5837bb19024c5'))
V9D3_WB_REL = os.path.join('results', 'SRP1_distributed_terminal.xlsx')
V9D3_F_CENTS = {'E14': '812,007,610.45', 'E23': '811,825,206.34'}   # ms_figures_v5 README, checks C1 / C2 / I1
V9D3_TN_COLS = ['year', 'season', 'period', 'd_conventional_TN_MW', 'at_lower_no_storage', 'at_lower_with_unit',
                'conventional_TN_no_storage_MW', 'conventional_TN_with_unit_MW']
V9D3_ADN7_DESC = {
    'year': 'representative year (2030)',
    'season': 'representative day (summer)',
    'period': 'operating period t = 1 to 24 of one hour; period t runs from hour t - 1 to hour t',
    'ess_net_power_n5_MW': 'net active power of the shared ESS at node 5 in the evaluation with the selected unit '
                           '(E23), positive when charging; hourly mean',
    'adn7_import_no_storage_MW': 'active power imported by the ADN at node 7 from the TN, measured on the DSO side of '
                                 'the interface, positive into the ADN; evaluation without storage (E14); hourly mean',
    'adn7_import_with_unit_MW': 'as adn7_import_no_storage_MW, evaluation with the selected unit (E23)',
    'd_adn7_import_MW': 'adn7_import_with_unit_MW - adn7_import_no_storage_MW',
    'adn7_up_no_storage_MW': 'upward flexibility activated in the ADN at node 7 (increase in demand), summed over its '
                             '32 flexible loads, as a positive magnitude; evaluation without storage (E14)',
    'adn7_up_with_unit_MW': 'as adn7_up_no_storage_MW, evaluation with the selected unit (E23)',
    'adn7_down_no_storage_MW': 'downward flexibility activated in the ADN at node 7 (decrease in demand), summed over '
                               'its 32 flexible loads, as a positive magnitude; evaluation without storage (E14)',
    'adn7_down_with_unit_MW': 'as adn7_down_no_storage_MW, evaluation with the selected unit (E23)',
    'd_up_MW': 'adn7_up_with_unit_MW - adn7_up_no_storage_MW',
    'd_down_MW': 'adn7_down_with_unit_MW - adn7_down_no_storage_MW; negative = less downward activation with the unit'}
V9D3_TN_DESC = {
    'year': 'representative year (2030)',
    'season': 'representative day (summer)',
    'period': 'operating period t = 1 to 24 of one hour; period t runs from hour t - 1 to hour t',
    'd_conventional_TN_MW': 'change in the total active-power output of the conventional TN generators 1, 2 and 3 '
                            '(renewable generators excluded): evaluation with the selected unit (E23) minus evaluation '
                            'without storage (E14), the sum of the three per-generator changes; small nonzero values '
                            'are kept as computed',
    'at_lower_no_storage': 'identifiers of the conventional TN generators at their lower output limit in the '
                           'evaluation without storage (E14), comma-separated; empty when none. A generator is at its '
                           'limit when its output is within 0.0001 MW of the lower bound of the model: 0 MW relaxed by '
                           'the bound tolerance of 1e-5 p.u. (100 MVA base), i.e. -0.001 MW',
    'at_lower_with_unit': 'as at_lower_no_storage, evaluation with the selected unit (E23)',
    'conventional_TN_no_storage_MW': 'total active-power output of the conventional TN generators 1, 2 and 3 in the '
                                     'evaluation without storage (E14); hourly mean. In periods with all three '
                                     'generators at their lower limit the total is about -0.003 MW: each lower bound '
                                     '(0 MW) is relaxed by -0.001 MW (see at_lower_no_storage)',
    'conventional_TN_with_unit_MW': 'as conventional_TN_no_storage_MW, evaluation with the selected unit (E23); '
                                    'conventional_TN_with_unit_MW - conventional_TN_no_storage_MW = '
                                    'd_conventional_TN_MW within 1e-8 MW in every period'}
# S3-C1 (Planner correction; author ruling 2026-12-19, strict same-plan boundary): the revision-4 sentence stating the
# rule, after the proposal's "using the criteria of Section S8" sentence (S8 states no numeric same-plan threshold)
V9D3_C1_ANCHOR = 'reports the pairwise differences using the criteria of Section~\\ref{sec:supp-pairs}.'
V9D3_C1_SENTENCE = ('A comparison of the same plan under two settings is resolved when $|\\Delta| > R + 3$~k\\euro{}, '
                    '$V \\le R/4$ and the evaluation limits are met.')
# S3-C2 (Planner correction; author ruling 2026-12-12, refined by the author's ruling of 2026-12-19 recorded in TASKS.md
# 68d34c8a): the SoH caption keeps the end-of-horizon SoH and the no-credit net savings, in the proposal's style, and
# distinguishes the evaluations behind them -- the SoH trajectories are those with the terminal credit included (E23,
# E72, E71; = S9_soh_selected_unit.csv), the net savings without terminal credit come from E54 and E73 (re-optimized
# without the credit) and, without aging, from E71 with the constant credit subtracted -- and refers to Table S15
V9D3_C2_ANCHOR = ('\\caption{SoH at installation and at the end of each subsequent planning period. The dash-dotted line '
                  'marks the minimum admissible SoH of 0.70.}')
V9D3_C2_CAPTION = (
    '\\caption{SoH at installation and at the end of each subsequent planning period, with the terminal credit included '
    '(E23, E72 and E71). The dash-dotted line marks the minimum admissible SoH of 0.70. At the end of the second '
    'planning period, the SoH is 0.774, 0.893 and 1.000 for cycling and calendar aging, cycling aging only and no '
    'aging, respectively. The net savings without terminal credit, 131.8, 229.5 and 323.3~k\\euro{}, come from '
    'different evaluations (E54 and E73, re-optimized without the credit, and E71 with the constant credit '
    'subtracted). Table~\\ref{tab:supp-aging-selected} compares the settings in detail.}')
# S3-L1 (Worker layout adjustment, reported as a deviation; author order: the grids on consecutive pages): at 10 pt
# neither grid fits on a page with its introducing text, so the proposal's \clearpage between the first grid and the
# subsection "Impact on Flexibility Procurement" would put a nearly empty text page between the two grid pages. Without
# it, the text of both subsections stays together before the grids and the grids take two consecutive float pages; the
# \clearpage after the second grid is kept.
V9D3_L1_OLD = '\\end{minipage}\\end{figure}\n\n\\clearpage\n\\begingroup\\setlength{\\intextsep}{6pt}\n'
V9D3_L1_NEW = '\\end{minipage}\\end{figure}\n\n\\begingroup\\setlength{\\intextsep}{6pt}\n'
V9D3_EDITS = (('S3-C1', V9D3_C1_ANCHOR, V9D3_C1_ANCHOR + ' ' + V9D3_C1_SENTENCE),
              ('S3-C2', V9D3_C2_ANCHOR, V9D3_C2_CAPTION),
              ('S3-L1', V9D3_L1_OLD, V9D3_L1_NEW))
# S3-C3: every fact of the revision-4 figure captions that the proposal's captions drop, and where it is stated now
# (S9 text = the proposal's paragraph introducing the figure group; figure = visible in the unchanged figure asset).
# A fact needed to read a figure and found in neither would be restored once in the introducing paragraph; none is.
V9D3_DROPPED = (
    ('S13-S16', 'panel layout: stored energy (top), net active power (bottom)', 'figure',
     'axis labels "Stored energy (MWh)" (upper panel) and "Net power (MW)" (lower panel)', None),
    ('S13-S16', 'sign convention: net power positive when charging', 'text',
     'Positive power denotes charging.', 'Positive power denotes charging.'),
    ('S13-S16', 'the unit shown is the selected unit', 'text',
     'section opening: the selected plan installs a 1 MVA/4 MWh shared ESS at node 5 in 2030',
     'The selected plan installs a 1~MVA/4~MWh shared ESS at node~5 in 2030.'),
    ('S13-S16', 'representative day of the season, 2030 and 2035', 'text, caption and figure',
     'caption "(2030 and 2035)", legend 2030 / 2035, text "Each representative day"', 'Each representative day'),
    ('S13-S16', 'dashed lines = 10 % and 90 % of the available energy of each planning period', 'text and figure',
     'text sentence; figure legend "10 % and 90 % of available energy"',
     'Dashed lines mark 10\\,\\% and 90\\,\\% of available capacity.'),
    ('S13-S16', 'available energy 3.51 MWh (2030-2034) and 3.10 MWh (2035-2039)', 'text',
     'text sentence', 'which falls from 3.51~MWh in 2030--2034 to 3.10~MWh in 2035--2039'),
    ('S17-S20', 'active-power flexibility', 'figure', 'axis label "Flexibility (MW)"', None),
    ('S17-S20', 'the three ADNs (nodes 5, 7 and 9), summed', 'text',
     'text: aggregate downward flexibility across the three ADNs', 'aggregate downward flexibility across the three ADNs'),
    ('S17-S20', 'procured hourly, without storage and with the selected unit (upper panel)', 'figure',
     'hourly step lines; legend "No storage" / "With the selected unit"', None),
    ('S17-S20', 'flexibility displaced by the unit (lower panel), sign', 'text and figure',
     'text sentences; axis label "Displaced (MW)"',
     'The lower panels show activation without storage minus activation with storage. Positive values indicate a '
     'reduction.'),
    ('S17-S20', 'two separately coordinated solutions: hourly differences not individually resolved', 'text',
     'reworded in the text', 'The numerical resolution criterion applies to the plan comparison as a whole. Individual '
     'hourly changes describe the two coordinated solutions.'),
    ('S17-S20', 'daily displaced energy (1.87, 2.51, 0.97, 5.45 MWh)', 'caption', 'kept in each caption as the daily '
     'reduction', None),
    ('S21', 'the SoH shown is that of the selected unit', 'text',
     'paragraph introducing the figure (selected plan, Table S15)', 'shows the corresponding changes in state of health'),
    ('S21', 'the three aging settings', 'figure', 'legend: cycling and calendar aging, cycling aging only, no aging',
     None),
    ('S21', 'end-of-horizon SoH 0.774 / 0.893 / 1.000 and no-credit net savings 131.8 / 229.5 / 323.3 kEUR', 'caption',
     'kept in the caption by S3-C2', None))
V9D3_OLD_42_TITLES = ('Shared ESS Investment Plan', 'Flexibility Prices and Selected Plan')
V9D3_42_TITLE = 'Shared ESS Investment and Operational Benefits'
V9D3_TABLE_RX = re.compile(r'\\begin\{table\}\[htbp\]\n.*?\\end\{table\}', re.S)


def _v9d3_ms_sections(tex):
    """(number, title, first line, last line) of the numbered sections and subsections of main.tex before the
    appendices (\\section / \\subsection without star; comment lines skipped)."""
    out, s, ss = [], 0, 0
    lines = tex.splitlines()
    for i, ln in enumerate(lines, 1):
        if ln.lstrip().startswith('%'):
            continue
        if ln.startswith('\\appendix'):
            break
        m = re.match(r'\\(sub)?section\{(.*)\}\s*$', ln)
        if m:
            title = re.sub(r'\\textcolor\{blue\}\{(.*)\}$', r'\1', m.group(2))
            if m.group(1):
                ss += 1
                out.append((f'{s}.{ss}', title, i))
            else:
                s, ss = s + 1, 0
                out.append((f'{s}', title, i))
    return [(n, t, a, (out[k + 1][2] - 1) if k + 1 < len(out) else len(lines)) for k, (n, t, a) in enumerate(out)]


def _v9d3_tn_rows(budget_rows, wb_abs):
    """The TN rows, as check_s9.py computes them (the sum of the per-generator changes in column order; the flags
    as recorded; the absolute totals as the sum over the workbook rows in sheet order)."""
    out = []
    for i, t in enumerate(budget_rows):
        dg = sum(float(v) for k, v in t.items() if k.endswith('_conventional_mw'))
        r = {'year': 2030, 'season': 'Summer', 'period': i + 1, 'd_conventional_TN_MW': dg,
             'at_lower_no_storage': t['x0_tn_conv_gens_at_lower'], 'at_lower_with_unit': t['plan_tn_conv_gens_at_lower']}
        for tag, vals in wb_abs.items():
            r[f'conventional_TN_{tag}_MW'] = vals[i]
        out.append(r)
    return out


def _v9d3_wb_conventional(path):
    """Sheet Generation of an evaluation workbook: Year 2030, Day Summer, Operator TSO, Quantity 'Pg, [MW]', Market
    Scenario Expected, Type Conventional; the 24 hourly values of each generator and their sum (sheet row order)."""
    import openpyxl
    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = w['Generation'].iter_rows(values_only=True)
        h = list(next(rows))
        start = h.index(0)
        if h[start:start + 24] != list(range(24)):
            raise RuntimeError(f'{path}: Generation hour columns are not 0..23')
        g = [row for row in rows if [row[h.index(k)] for k in ('Year', 'Day', 'Operator', 'Quantity', 'Market Scenario',
                                                               'Type')] ==
             [2030, 'Summer', 'TSO', 'Pg, [MW]', 'Expected', 'Conventional']]
        ids = sorted(int(v[h.index('Generator ID')]) for v in g)
        per = {int(v[h.index('Generator ID')]): [float(v[start + j]) for j in range(24)] for v in g}
        tot = [sum(float(v[start + j]) for v in g) for j in range(24)]
        return {'ids': ids, 'per_generator': per, 'total': tot, 'start_column': start, 'n_rows': len(g)}
    finally:
        w.close()


def main_v9_draft3(a):
    import shutil
    import zipfile
    from copy import deepcopy
    out = a.out or V9D3_OUT
    if os.path.exists(out):
        print(f'REFUSED: {out} exists; a results part is never overwritten; nothing written', flush=True)
        return 2
    r = subprocess.run(['git', '-C', MS_DIR, 'rev-parse', '--verify', '--quiet', V9D2_REV + '^{commit}'],
                       capture_output=True, text=True)
    if r.returncode or not r.stdout.strip().startswith(V9D2_REV):
        print(f'REFUSED: {V9D2_REV} is not a commit of the clone {MS_DIR}; nothing written', flush=True)
        return 2
    ms_full = r.stdout.strip()
    print(f'git HEAD {subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}; '
          f'v9 draft 3 at {V9D2_REV}; out {out}; source part {V9D3_SRC}', flush=True)
    # ---- the revision-4 part: committed, clean, its own checks all held ------------------------------------------------
    src_files = sorted(os.path.relpath(os.path.join(rr, f), V9D3_SRC) for rr, _d, fs in os.walk(V9D3_SRC) for f in fs)
    dirty = [f for f in src_files if not _v9d2_committed_clean(os.path.join(V9D3_SRC, f))]
    check('v9d3_source_committed_clean', f'every file of {V9D3_SRC} ({len(src_files)}) is committed and clean',
          not dirty and len(src_files) == 31, dirty)
    prov0 = J(os.path.join(V9D3_SRC, 'provenance.json'))
    chk0 = J(os.path.join(V9D3_SRC, 'checks.json'))
    check('v9d3_source_checks_all_ok', f'{V9D3_SRC}/checks.json all_ok, revision 4',
          chk0.get('all_ok') is True and (prov0.get('v9_draft2') or {}).get('rev') == 4,
          {k: chk0.get(k) for k in ('n_checks', 'n_ok', 'all_ok')})
    csv0 = {f: open(os.path.join(V9D3_SRC, 'csv', f), 'rb').read() for f in sorted(os.listdir(os.path.join(V9D3_SRC,
                                                                                                       'csv')))}
    check('v9d3_source_csv_set', 'the revision-4 part holds 15 results CSVs and neither new one',
          len(csv0) == 15 and V9D3_ADN7 not in csv0 and V9D3_TN not in csv0, sorted(csv0))
    rd = {f: list(csv.DictReader(io.StringIO(b.decode('utf-8')))) for f, b in csv0.items()}
    old = {n: open(os.path.join(V9D3_SRC, n), encoding='utf-8').read() for n in V9D2_FRAGS + ('s9.tex',)}
    # ---- the proposal: zip and members by sha256 ---------------------------------------------------------------------
    pz = open(V9D3_PROPOSAL, 'rb').read()
    with zipfile.ZipFile(io.BytesIO(pz)) as z:
        pmem = {n: z.read(n) for n in z.namelist()}
    check('v9d3_proposal_sha256', f'{V9D3_PROPOSAL}: sha256 = {V9D3_PROPOSAL_SHA[:12]}..., committed and clean; the '
          'members read here have their recorded sha256',
          hashlib.sha256(pz).hexdigest() == V9D3_PROPOSAL_SHA and _v9d2_committed_clean(V9D3_PROPOSAL) and
          all(hashlib.sha256(pmem.get(n, b'')).hexdigest() == h_ for n, h_ in V9D3_PROPOSAL_MEMBERS.items()),
          {n: hashlib.sha256(pmem.get(n, b'')).hexdigest() for n in V9D3_PROPOSAL_MEMBERS})
    prop = pmem['s9.tex'].decode('utf-8')
    # ---- s9.tex: the proposal's text, the table environments of revision 4 with the proposal's captions ---------------
    pt, rt = V9D3_TABLE_RX.findall(prop), V9D3_TABLE_RX.findall(old['s9.tex'])
    lab = lambda e: re.search(r'\\label\{([^}]+)\}', e).group(1)  # noqa: E731
    check('v9d3_tables_five', 'five table environments in the proposal and in revision 4, same labels, same order',
          len(pt) == len(rt) == 5 and [lab(e) for e in pt] == [lab(e) for e in rt], [[lab(e) for e in x] for x in (pt, rt)])
    built, caps = prop, {}
    for ep, er in zip(pt, rt):
        i0, i1, cap_p = _v9d2_caption(ep)
        j0, j1, cap_r = _v9d2_caption(er)
        env = er[:j0] + '\\caption{' + cap_p + '}' + er[j1:]     # the revision-4 environment, the proposal's caption
        caps[lab(er)] = {'rev4': cap_r, 'v9_draft3': cap_p}
        check(f'v9d3_table_body::{lab(er)}', f'{lab(er)}: the revision-4 environment with the proposal\'s caption = the '
              'proposal\'s environment (table body, label and layout unchanged)', env == ep and built.count(ep) == 1)
        built = built.replace(ep, env, 1)
    check('v9d3_table_bodies_rev4', 'every tabular body of S9 (Tables S13-S17) byte-identical to revision 4',
          [e[e.index('\\begin{tabular}'):] for e in V9D3_TABLE_RX.findall(built)] ==
          [e[e.index('\\begin{tabular}'):] for e in rt])
    s9_text = built
    for cid, a_, b_ in V9D3_EDITS:
        n_ = s9_text.count(a_)
        s9_text = s9_text.replace(a_, b_, 1)
        check(f'v9d3_edit::{cid}', f'{cid}: the declared edit applied exactly once', n_ == 1, n_)
    undo = s9_text
    for cid, a_, b_ in V9D3_EDITS[::-1]:
        undo = undo.replace(b_, a_, 1)
    check('v9d3_s9_equals_proposal_plus_edits', 's9.tex = the proposal\'s s9.tex with exactly the edits S3-C1, '
          'S3-C2 and the layout edit S3-L1 (undoing them gives the proposal byte for byte; S3-C3 restores nothing)',
          undo == prop)
    c1_rev4 = old['s9.tex'].count(V9D3_C1_SENTENCE)
    check('v9d3_c1_sentence_from_rev4', 'S3-C1: the sentence is revision 4\'s strict same-plan sentence (once there), '
          'and it occurs once in s9.tex; no non-strict form', c1_rev4 == 1 and s9_text.count(V9D3_C1_SENTENCE) == 1 and
          'ge R + 3' not in s9_text, c1_rev4)
    s8_thr = re.findall(r'same plan[^.]*(?:R \+ 3|13~k)', old['s8.tex'])
    check('v9d3_c1_s8_has_no_same_plan_threshold', 'S3-C1 precondition: s8.tex states no numeric same-plan threshold '
          '(only the general margin 7-13 kEUR and the same-plan meaning of "resolved")', not s8_thr, s8_thr)
    # ---- the figures: the nine assets of revision 4, each included once, width only ---------------------------------
    figs = sorted(os.listdir(os.path.join(V9D3_SRC, 'figures')))
    inc = re.findall(r'\\includegraphics\[([^\]]*)\]\{([^}]+)\}', s9_text)
    check('v9d3_figures', 'the nine figure files of revision 4 are each included once; the eight grid figures with '
          'width=\\linewidth only, the SoH figure with width=0.8\\textwidth (as in revision 4)',
          sorted(f for _o, f in inc) == figs and len(figs) == 9 and
          all(o == ('width=0.8\\textwidth' if f == 'fig_soh_selected_unit_n5.pdf' else 'width=\\linewidth')
              for o, f in inc), inc)
    grid = re.findall(r'\\begin\{minipage\}\[t\]\{([0-9.]+)\\textwidth\}', s9_text)
    gaps = re.findall(r'\\end\{minipage\}\\hspace\{([0-9.]+)\\textwidth\}%', s9_text)
    check('v9d3_grid_geometry', 'two 2 x 2 grids: eight minipages of 0.45\\textwidth, a 0.025\\textwidth gap after '
          'each left column (four), each figure environment centred',
          grid == ['0.45'] * 8 and gaps == ['0.025'] * 4 and s9_text.count(
              '\\begin{figure}[!htbp]\\captionsetup{font=small,skip=3pt}\\centering\\begin{minipage}') == 2,
          {'minipages': grid, 'gaps': gaps})
    lab9 = re.findall(r'\\label\{([^}]+)\}', s9_text)
    check('v9d3_labels', 'the labels of s9.tex = revision 4\'s, in the same order (each figure keeps its own caption '
          'and label)', lab9 == re.findall(r'\\label\{([^}]+)\}', old['s9.tex']), lab9)
    # ---- the article at 43f4a56: Section 4.2 and the figures it holds ------------------------------------------------
    ms = git_show(f'{V9D2_REV}:main.tex').decode('utf-8')
    secs = _v9d3_ms_sections(ms)
    s42 = [x for x in secs if x[0] == '4.2']
    msl = ms.splitlines()
    in42 = lambda key: bool(s42) and any(key in msl[i - 1] for i in range(s42[0][2], s42[0][3] + 1))  # noqa: E731
    check('v9d3_ms_section_4_2', f'main.tex at {V9D2_REV}: Section 4.2 is "{V9D3_42_TITLE}" and holds the figures '
          'fig:res_adn7_interaction and fig:res_unit_operation (summer and winter) and the times 07:00--08:00 and '
          '20:00--21:00', bool(s42) and s42[0][1] == V9D3_42_TITLE and in42('\\label{fig:res_adn7_interaction}') and
          in42('\\label{fig:res_unit_operation}') and in42('07:00 and 08:00') and in42('20:00--21:00'),
          [list(x) for x in secs])
    old_titles = [t for t in V9D3_OLD_42_TITLES if t in s9_text or any(t in old[n] for n in V9D2_FRAGS)]
    check('v9d3_old_42_title_absent', f'no former title of Section 4.2 {V9D3_OLD_42_TITLES} in s5-s9.tex', not old_titles,
          old_titles)
    # ---- the hourly datasets -----------------------------------------------------------------------------------------
    adn7_path = os.path.join(V9D3_FIG5, V9D3_ADN7)
    adn7 = open(adn7_path, 'rb').read()
    check('v9d3_adn7_bytes', f'{adn7_path}: committed and clean, sha256 {V9D3_ADN7_SHA[:8]}..., = the proposal\'s copy',
          hashlib.sha256(adn7).hexdigest() == V9D3_ADN7_SHA and _v9d2_committed_clean(adn7_path) and
          adn7 == pmem[V9D3_ADN7], hashlib.sha256(adn7).hexdigest())
    budget_path = os.path.join(V9D3_FIG5, V9D3_BUDGET)
    figdata_path = os.path.join(V9D3_FIG5, V9D3_FIGDATA)
    check('v9d3_fig5_sources_clean', 'the attribution budget and the figure data of ms_figures_v5 are committed and '
          'clean', _v9d2_committed_clean(budget_path) and _v9d2_committed_clean(figdata_path))
    A7 = list(csv.DictReader(io.StringIO(adn7.decode('utf-8'))))
    B = list(csv.DictReader(open(budget_path, encoding='utf-8', newline='')))
    plot = J(figdata_path)['plotted']
    uo = [x for x in rd['S9_unit_operation.csv'] if x['year'] == '2030' and x['season'] == 'Summer' and int(x['hour'])]
    feq8 = lambda x, y: abs(float(x) - float(y)) < 1e-8  # noqa: E731
    xc = []
    for i, (r_, t_, u_) in enumerate(zip(A7, B, uo)):
        ok = int(r_['period']) == int(t_['period']) == int(u_['hour']) == i + 1 and feq8(r_['ess_net_power_n5_MW'],
                                                                                        u_['net_power_MW'])
        for fld, pk, bk in (('ess_net_power_n5_MW', 'ess_mw', 'd_p_ess_mw'), ('d_adn7_import_MW', 'd_import_mw',
                                                                             'd_import_adn7_dso_mw'),
                            ('d_up_MW', 'd_up_mw', 'd_adn7_up_mw'), ('d_down_MW', 'd_down_mw', 'd_adn7_down_mw')):
            ok = ok and feq8(r_[fld], plot[pk][i]) and feq8(r_[fld], t_[bk])
        for s_, f_ in (('import', 'd_adn7_import_MW'), ('up', 'd_up_MW'), ('down', 'd_down_MW')):
            ok = ok and feq8(float(r_[f'adn7_{s_}_with_unit_MW']) - float(r_[f'adn7_{s_}_no_storage_MW']), r_[f_])
        if not ok:
            xc.append(i + 1)
    check('v9d3_adn7_cross_checks', 'the interaction CSV (24 periods): ESS power = S9_unit_operation.csv (2030 summer, '
          'hour = period), the four plotted series of ms_figures_v5 and the attribution budget (1e-8), with - without = '
          'each d_ column (1e-8)', len(A7) == len(B) == len(uo) == 24 and not xc, xc)
    # the workbooks: sha256, then the absolute conventional TN generation (openpyxl, read only; no pickle, no model)
    wb_abs, wb_rec = {}, {}
    for tag, row_, edir, wsha in V9D3_WB:
        p_ = os.path.join(edir, V9D3_WB_REL)
        ok_sha = os.path.isfile(p_) and sha256_file(p_) == wsha
        check(f'v9d3_workbook_sha::{tag}', f'{p_}: present, sha256 {wsha[:8]}...', ok_sha,
              sha256_file(p_) if os.path.isfile(p_) else 'missing')
        if not ok_sha:
            continue
        g = _v9d3_wb_conventional(p_)
        check(f'v9d3_workbook_rows::{tag}', f'{tag}: Generation rows 2030 Summer TSO Pg Expected Conventional = '
              'generators 1, 2, 3', g['ids'] == [1, 2, 3], g['ids'])
        wb_abs[tag] = g['total']
        wb_rec[tag] = {'path': p_, 'sha256': wsha, 'row': row_, 'sheet': 'Generation',
                       'selector': {'Year': 2030, 'Day': 'Summer', 'Operator': 'TSO', 'Quantity': 'Pg, [MW]',
                                    'Market Scenario': 'Expected', 'Type': 'Conventional'},
                       'hour_columns_start': g['start_column'], 'generator_ids': g['ids'],
                       'per_generator_MW': {str(k): v for k, v in g['per_generator'].items()}}
    # E14 / E23 = the evaluation directories of Table S9 (S7 CSV provenance), F to the cent
    s7 = {x['row']: (i, x) for i, x in enumerate(rd['S7_evaluation_record.csv'])}
    s7p = prov0['csv']['S7_evaluation_record.csv']['rows']
    e_ok = {}
    for tag, row_, edir, _w in V9D3_WB:
        i_, x_ = s7[row_]
        e_ok[row_] = {'eval_dir': s7p[i_]['F_eur']['path'].startswith(edir + os.sep),
                      'F_cents': f'{float(x_["F_eur"]):,.2f}' == V9D3_F_CENTS[row_],
                      'expected_profile_1x_300': (x_['model'], x_['price_level'], x_['cycles']) ==
                      ('Expected-profile', '1x', '300')}
    s9tab = re.findall(r'^(E14|E23)(?:\$\^\{\\dagger\}\$)? & [^\n]*', old['s7.tex'], re.M)
    check('v9d3_e14_e23', 'E14 and E23 of Table S9 are the two evaluations of the datasets: the evaluation directories of '
          'the workbooks (S7 provenance), F to the cent as in the ms_figures_v5 record, expected profile, 1x, 300 '
          'cycles; printed in Table S9', all(all(v.values()) for v in e_ok.values()) and len(s9tab) >= 2, e_ok)
    tn = _v9d3_tn_rows(B, wb_abs) if len(wb_abs) == 2 else []
    d_ok = [o['period'] for o in tn if abs(o['conventional_TN_with_unit_MW'] - o['conventional_TN_no_storage_MW'] -
                                          o['d_conventional_TN_MW']) >= 1e-8]
    check('v9d3_tn_absolute_vs_delta', 'TN: conventional_TN_with_unit - conventional_TN_no_storage = '
          'd_conventional_TN_MW within 1e-8 MW in all 24 periods (absolute levels read from the workbooks, never '
          'inferred from the changes)', len(tn) == 24 and not d_ok, d_ok)
    check('v9d3_tn_facts', 'TN: period 8 change -0.649 MW (3 decimals); period 21 generators 1,2,3 at the lower limit '
          'in both evaluations', len(tn) == 24 and round(tn[7]['d_conventional_TN_MW'], 3) == -0.649 and
          tn[20]['at_lower_no_storage'] == tn[20]['at_lower_with_unit'] == '1,2,3')
    low = [o['period'] for o in tn for tag in ('no_storage', 'with_unit')
           if '1,2,3' == o[f'at_lower_{tag}'] and abs(o[f'conventional_TN_{tag}_MW'] - (-0.003)) > 1e-4]
    check('v9d3_tn_flags_vs_absolute', 'TN: where all three generators are flagged at the lower limit, the absolute '
          'total is -0.003 MW (three relaxed bounds of -0.001 MW) within 1e-4 MW', bool(tn) and not low, low)
    os.makedirs(os.path.join(out, 'csv'))
    os.makedirs(os.path.join(out, 'figures'))
    for f, b in csv0.items():
        with open(os.path.join(out, 'csv', f), 'xb') as h:
            h.write(b)
    with open(os.path.join(out, 'csv', V9D3_ADN7), 'xb') as h:
        h.write(adn7)
    PROV.clear()
    PROV.update(deepcopy(prov0))
    PROV['csv'][V9D3_ADN7] = {
        'columns': {c: V9D3_ADN7_DESC[c] for c in A7[0]},
        'rows': [{c: {'path': adn7_path, 'sha256': V9D3_ADN7_SHA,
                      'key_path': f'row {i} (0-based, after the header) column {c}'} for c in A7[0]}
                 for i in range(len(A7))]}
    check('v9d3_adn7_described', 'every column of the interaction CSV is described', list(A7[0]) ==
          list(V9D3_ADN7_DESC), list(A7[0]))
    bsha = sha256_file(budget_path)
    prov_tn = []
    for i, o in enumerate(tn):
        p = {c: {'formula': f'constant of the dataset (row {i})'} for c in ('year', 'season', 'period')}
        p['d_conventional_TN_MW'] = {'formula': 'sum of the per-generator changes (with unit - no storage) of the '
                                                'conventional generators 1, 2, 3, in column order', 'path': budget_path,
                                     'sha256': bsha, 'key_path': f'row {i} columns d_tn_gen_{{1,2,3}}_bus{{1,2,3}}_'
                                                                 f'conventional_mw'}
        p['at_lower_no_storage'] = {'path': budget_path, 'sha256': bsha, 'key_path': f'row {i} column '
                                                                                     f'x0_tn_conv_gens_at_lower'}
        p['at_lower_with_unit'] = {'path': budget_path, 'sha256': bsha, 'key_path': f'row {i} column '
                                                                                    f'plan_tn_conv_gens_at_lower'}
        for tag, row_, edir, wsha in V9D3_WB:
            p[f'conventional_TN_{tag}_MW'] = {
                'path': os.path.join(edir, V9D3_WB_REL), 'sha256': wsha,
                'key_path': f'sheet Generation, Year 2030, Day Summer, Operator TSO, Quantity "Pg, [MW]", Market '
                            f'Scenario Expected, Type Conventional (generators 1, 2, 3), hour column {i}',
                'formula': 'sum over the three generator rows, in sheet order'}
        prov_tn.append(p)
    if tn:
        write_csv(out, V9D3_TN, V9D3_TN_COLS, tn, prov_tn, V9D3_TN_DESC)
    tn_bytes = open(os.path.join(out, 'csv', V9D3_TN), 'rb').read() if tn else b''
    # the proposal's copy (check_s9.py without --absolute; CRLF line ends of the csv module default) = the first six
    # columns of this file, cell for cell
    pr_rows = list(csv.reader(io.StringIO(pmem[V9D3_TN].decode('utf-8'))))
    my_rows = list(csv.reader(io.StringIO(tn_bytes.decode('utf-8'))))
    check('v9d3_tn_vs_proposal_copy', 'TN: the proposal\'s copy (six columns, CRLF) = the first six columns of this '
          'file cell for cell; this file adds conventional_TN_no_storage_MW and conventional_TN_with_unit_MW and uses '
          'LF line ends like every other CSV of the archive',
          bool(my_rows) and [x[:6] for x in my_rows] == pr_rows and b'\r' not in tn_bytes and
          my_rows[0] == V9D3_TN_COLS, {'proposal_header': pr_rows[0] if pr_rows else None})
    for f in figs:
        shutil.copyfile(os.path.join(V9D3_SRC, 'figures', f), os.path.join(out, 'figures', f))
    for n in V9D2_FRAGS:
        with open(os.path.join(out, n), 'x', encoding='utf-8') as h:
            h.write(old[n])
    with open(os.path.join(out, 's9.tex'), 'x', encoding='utf-8') as h:
        h.write(s9_text)
    same = [f for f in sorted(os.listdir(os.path.join(out, 'csv'))) if f in csv0 and
            open(os.path.join(out, 'csv', f), 'rb').read() == csv0[f]]
    same_t = [n for n in V9D2_FRAGS if open(os.path.join(out, n), 'rb').read() ==
              open(os.path.join(V9D3_SRC, n), 'rb').read()]
    same_f = [f for f in figs if sha256_file(os.path.join(out, 'figures', f)) == sha256_file(os.path.join(V9D3_SRC,
                                                                                                         'figures', f))]
    check('v9d3_copied_byte_for_byte', 'every revision-4 CSV (15), s5-s8.tex and the nine figures written byte for byte',
          len(same) == 15 and same_t == list(V9D2_FRAGS) and same_f == figs)

    # ---- the prose numbers of s9.tex, from their sources -------------------------------------------------------------
    ag = {x['evaluation']: x for x in rd['S9_aging_selected_plan.csv']}
    dn = rd['S9_dn_savings_by_network.csv'][-1]
    daily = {(x['year'], x['season']): float(x['displaced_total_MWh']) for x in rd['S9_displaced_flexibility_daily.csv']}
    s8 = {x['no']: x for x in rd[V9D2_S8]}
    k1 = lambda v: f'{v / 1000:,.1f}'.replace(',', '\\,')  # noqa: E731
    PV = {   # printed string -> (value from the source, source)
        '1\\,076.0': (k1(float(ag['E23']['operating_saving_eur'])), 'S9_aging_selected_plan.csv E23 operating_saving'),
        '845.4': (k1(float(ag['E23']['dn_flexibility_saving_eur'])), 'E23 dn_flexibility_saving'),
        '230.6': (k1(float(ag['E23']['tn_generation_saving_eur'])), 'E23 tn_generation_saving'),
        '61.8': (f'{100 * (float(dn["DN7_eur"]) + float(dn["DN9_eur"])) / float(dn["total_eur"]):.1f}',
                 'S9_dn_savings_by_network.csv total: (DN7 + DN9) / total'),
        '192.0': (k1(float(ag['E71']['operating_saving_eur']) - float(ag['E23']['operating_saving_eur'])),
                  'E71 - E23 operating savings'),
        '155.2': (k1(float(ag['E71']['C_salvage_eur']) - float(ag['E23']['C_salvage_eur'])),
                  'E71 - E23 terminal credit'),
        '65.6': (f'{100 * (1 - float(ag["E23"]["net_saving_with_credit_eur"]) / float(ag["E71"]["net_saving_with_credit_eur"])):.1f}',
                 '1 - net saving with credit E23 / E71'),
        '3.51': (f'{float(ag["E23"]["available_energy_2030_2034_MWh"]):.2f}', 'E23 available energy 2030-2034'),
        '3.10': (f'{float(ag["E23"]["available_energy_2035_2039_MWh"]):.2f}', 'E23 available energy 2035-2039'),
        '0.97': (f'{min(v for (y, _s), v in daily.items() if y == "2035"):.2f}', 'daily 2035 minimum (autumn)'),
        '5.45': (f'{max(v for (y, _s), v in daily.items() if y == "2035"):.2f}', 'daily 2035 maximum (winter)'),
        '0.06': (f'{max(abs(v) for (y, _s), v in daily.items() if y == "2025"):.2f}', 'daily 2025 largest |difference|'),
        '0.65': (f'{-tn[7]["d_conventional_TN_MW"]:.2f}' if tn else None, 'TN period 8 (07:00-08:00), sign: falls'),
        '1.01': (f'{float(A7[20]["d_adn7_import_MW"]):.2f}', 'ADN 7 period 21 import change (rises)'),
        '1.00': (f'{-float(A7[20]["d_down_MW"]):.2f}', 'ADN 7 period 21 downward change (falls)'),
        '$-49.6$': (f'${-float(s8["D46"]["difference"]) / 1000:.1f}$', 'D46 at 0.75x, net saving = -difference'),
        '$182.4$': (f'${-float(s8["D1"]["difference"]) / 1000:.1f}$', 'D1 at 1x, net saving = -difference'),
        '0.774': (f'{float(ag["E23"]["soh_end_2035_2039"]):.3f}', 'E23 SoH end 2035-2039'),
        '0.893': (f'{float(ag["E72"]["soh_end_2035_2039"]):.3f}', 'E72 SoH end 2035-2039'),
        '1.000': (f'{float(ag["E71"]["soh_end_2035_2039"]):.3f}', 'E71 SoH end 2035-2039'),
        '131.8': (k1(float(ag['E54']['net_saving_without_credit_eur'])), 'E54 net saving without credit'),
        '229.5': (k1(float(ag['E73']['net_saving_without_credit_eur'])), 'E73 net saving without credit'),
        '323.3': (k1(float(ag['E71']['net_saving_without_credit_eur'])), 'E71 net saving without credit'),
        '1.87': (f'{daily[("2035", "Spring")]:.2f}', 'daily 2035 spring'),
        '2.51': (f'{daily[("2035", "Summer")]:.2f}', 'daily 2035 summer')}
    pv_bad = {k: v for k, v in PV.items() if v[0] != k or k not in s9_text}
    check('v9d3_prose_values', f'the {len(PV)} prose and caption numbers of s9.tex equal their source values', not pv_bad,
          pv_bad)
    one = [round(-float(A7[k]['ess_net_power_n5_MW'])) for k in (7, 20)]
    check('v9d3_prose_facts', 'discharge of approximately 1 MW in periods 8 and 21 (07:00-08:00, 20:00-21:00); D46, '
          'D75, D76, D77 at 0.75x all "worse" with positive differences (all four fixed plans cost more than operation '
          'without storage; S7); D1 at 1x "improvement" (the sign change); the 0.75x experiment named as four fixed '
          'plans with the investment search not repeated',
          one == [1, 1] and all(s8[k]['class'] == 'worse' and float(s8[k]['difference']) > 0 and
                                s8[k]['price_level'] == '0.75x' for k in ('D46', 'D75', 'D76', 'D77')) and
          s8['D1']['class'] == 'improvement' and 'all four fixed plans cost more than operation without storage' in
          s9_text and 'The investment search was not repeated at $0.75\\times$.' in s9_text and
          'final comparison of four fixed plans' in s9_text, one)
    caps_fig = {m.group(2): m.group(1) for m in re.finditer(r'\\caption\{((?:[^{}]|\{[^{}]*\})*)\}\s*\\label\{(fig:[^}]+)\}',
                                                            s9_text)}
    soh_cap = caps_fig.get('fig:supp-soh-selected', '')
    check('v9d3_c2_caption', 'S3-C2: the SoH caption states 0.774, 0.893, 1.000 and 131.8, 229.5, 323.3 kEUR, once each, '
          'names the evaluations of each (E23, E72, E71 with the credit; E54, E73 re-optimized without it; E71 with the '
          'constant credit subtracted) and refers to Table S15',
          all(soh_cap.count(x) == 1 for x in ('0.774', '0.893', '1.000', '131.8', '229.5', '323.3')) and
          '(E23, E72 and E71)' in soh_cap and '(E54 and E73, re-optimized without the credit, and E71 with the constant '
          'credit subtracted)' in soh_cap and 'Table~\\ref{tab:supp-aging-selected} compares' in soh_cap, soh_cap)
    sohc = {(x['setting'], x['point']): float(x['soh']) for x in rd['S9_soh_selected_unit.csv']}
    sev = {'Cycling and calendar aging': ('E23', 'E54'), 'Cycling aging only': ('E72', 'E73'), 'No aging': ('E71', None)}
    soh_map = {st: {'plotted_end': sohc[(st, 'end of 2035-2039')], 'with_credit': float(ag[w]['soh_end_2035_2039']),
                    'without_credit': float(ag[n]['soh_end_2035_2039']) if n else None} for st, (w, n) in sev.items()}
    check('v9d3_c2_evaluations', 'S3-C2: the plotted SoH (S9_soh_selected_unit.csv, both period ends) = the evaluations '
          'with the credit (E23, E72, E71) exactly and differs from the re-optimized ones (E54, E73); the no-aging net '
          'saving without credit = E71 net saving with credit - its credit (1e-6 EUR)',
          all(sohc[(st, 'end of 2035-2039')] == float(ag[w]['soh_end_2035_2039']) and
              sohc[(st, 'end of 2030-2034')] == float(ag[w]['soh_end_2030_2034']) and
              (n is None or sohc[(st, 'end of 2035-2039')] != float(ag[n]['soh_end_2035_2039']))
              for st, (w, n) in sev.items()) and
          abs(float(ag['E71']['net_saving_with_credit_eur']) - float(ag['E71']['C_salvage_eur']) -
              float(ag['E71']['net_saving_without_credit_eur'])) < 1e-6, soh_map)
    drop_bad = [d[1] for d in V9D3_DROPPED if d[4] is not None and d[4] not in s9_text]
    check('v9d3_c3_dropped_facts', f'S3-C3: each of the {len(V9D3_DROPPED)} dropped caption facts located in the text '
          '(the quoted wording found in s9.tex), the figure or the caption', not drop_bad, drop_bad)

    # ---- provenance and checks ----------------------------------------------------------------------------------------
    PROV['schema'] = 'supplement_v9_draft3_results_provenance_v1'
    PROV['v9_draft3'] = {
        'task': V9D3_TASK, 'order': V9D3_ORDER, 'manuscript_rev': V9D2_REV, 'manuscript_commit_full': ms_full,
        'source_part': {'dir': V9D3_SRC, 'rev': 4, 'files_sha256': {f: sha256_file(os.path.join(V9D3_SRC, f))
                                                                    for f in src_files}},
        'proposal': {'path': V9D3_PROPOSAL, 'sha256': V9D3_PROPOSAL_SHA, 'members_read': V9D3_PROPOSAL_MEMBERS},
        's9_tex': {'base': 'the proposal\'s s9.tex; the five table environments of revision 4 with the proposal\'s '
                           'captions (table bodies unchanged)',
                   'edits': [{'id': c, 'old': a_, 'new': b_} for c, a_, b_ in V9D3_EDITS],
                   'planner_corrections': {
                       'S3-C1': 'the strict same-plan sentence of revision 4 kept in S9 (s8.tex states no numeric '
                                'same-plan threshold), after the "criteria of Section S8" sentence',
                       'S3-C2': 'the SoH caption keeps 0.774 / 0.893 / 1.000 and 131.8 / 229.5 / 323.3 kEUR (author '
                                'ruling 2026-12-12) and distinguishes the SoH trajectories with the terminal credit '
                                '(E23, E72, E71) from the net savings without it (E54, E73; E71 with the constant '
                                'credit subtracted), with a reference to Table S15 (author refinement 2026-12-19, '
                                'TASKS.md 68d34c8a)',
                       'S3-L1': 'Worker layout adjustment (deviation, reported): the proposal\'s \\clearpage between '
                                'the first grid and "Impact on Flexibility Procurement" removed, so that the two grids '
                                'take consecutive pages at 10 pt',
                       'S3-C3': 'nothing restored: every dropped caption fact is in the S9 text or visible in the '
                                'figure (dropped_caption_facts)'},
                   'dropped_caption_facts': [dict(zip(('figures', 'fact', 'now_in', 'where', 'quoted'), d))
                                             for d in V9D3_DROPPED],
                   'table_captions': caps, 'section_4_2': {'title': V9D3_42_TITLE, 'old_titles_absent':
                                                           list(V9D3_OLD_42_TITLES)}},
        'datasets': {
            V9D3_ADN7: {'source': adn7_path, 'sha256': V9D3_ADN7_SHA, 'copied_byte_for_byte': True},
            V9D3_TN: {'sha256': hashlib.sha256(tn_bytes).hexdigest(), 'budget': {'path': budget_path, 'sha256': bsha},
                      'workbooks': wb_rec, 'line_ends': 'LF (archive convention; check_s9.py writes CRLF)',
                      'columns': V9D3_TN_COLS}},
        'prose_values': {k: {'printed': k, 'source_value': v[0], 'source': v[1]} for k, v in PV.items()},
        'e14_e23': e_ok}
    PROV['summary'] = dict(PROV.get('summary', {}), v9_draft3={'csv_added': [V9D3_ADN7, V9D3_TN], 'csv_changed': [],
                                                               's9_edits': [c for c, _a, _b in V9D3_EDITS]})
    fails = GUARD.verify(0)
    check('v9d3_guards', 'guards: 0 solves, 0 solver launches, pickle 0 / 0', not fails and not any(PICKLE_COUNTS.values()),
          {'verify_0': fails, 'pickle': dict(PICKLE_COUNTS)})
    with open(os.path.join(out, 'provenance.json'), 'x', encoding='utf-8') as fh:
        json.dump(PROV, fh, indent=1, sort_keys=True, default=str)
        fh.write('\n')
    n_ok = sum(1 for c in CHECKS if c['ok'])
    summary = {'source_part': V9D3_SRC, 'csv_added': [V9D3_ADN7, V9D3_TN], 'tn_sha256': hashlib.sha256(tn_bytes).hexdigest(),
               's9_edits': [c for c, _a, _b in V9D3_EDITS], 'dropped_caption_facts': len(V9D3_DROPPED),
               'restored_by_s3_c3': 0, 'workbooks': {k: v['sha256'] for k, v in wb_rec.items()}}
    with open(os.path.join(out, 'checks.json'), 'x', encoding='utf-8') as fh:
        json.dump({'schema': 'supplement_v9_draft3_results_checks_v1', 'n_checks': len(CHECKS), 'n_ok': n_ok,
                   'all_ok': n_ok == len(CHECKS), 'summary': summary, 'checks': CHECKS}, fh, indent=1, sort_keys=True,
                  default=str)
        fh.write('\n')
    print(f'checks {n_ok}/{len(CHECKS)}', flush=True)
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return 0 if n_ok == len(CHECKS) else 3


# ======================================================================================================================
#  results_v9d3r2: supplement v9 DRAFT 3 REVISION 2 (--v9-draft3 --v9-draft3-rev 2, task W-v9j; author rulings of
#  2026-12-19 on draft 3, TASKS.md "Supplement v9 -- stage 3"). Built on the committed draft-3 part results_v9d3 (never
#  overwritten): every file byte for byte except s9.tex, which is draft 3's with exactly the S3-C4 sentence (author's
#  wording, LaTeX conventions of the draft kept: "Section~4.2", "1~MW", "--" for the en dashes) and the two S3-C5
#  replacements "available capacity" -> "available energy" (s9.tex line 9). Every number, class, dataset, figure,
#  table and label unchanged. Off by default (--v9-draft3 alone is revision 1). ZERO SOLVES.
# ======================================================================================================================
V9D3R2_OUT = os.path.join('manuscript_review', 'supplement_v9_build', 'parts', 'results_v9d3r2')
V9D3R2_SRC = V9D3_OUT
V9D3R2_TASK = 'W-v9j'
V9D3R2_SRC_COMMIT = '4c6946b7'   # the draft-3 (revision 1) draft and evidence commit; the part itself: c0831cbc
V9D3R2_RULINGS = {   # author rulings of 2026-12-19 on draft 3 (the author's message; verbatim)
    'S3-L1': 'Accept the removal of the page break. Preserve the consecutive 2\u00d72 seasonal grids at their current '
             'dimensions. The whitespace on the surrounding pages is acceptable.',
    'S3-C4': 'Adopt the following wording. \u201cOn the representative summer day of 2030 discussed in Section 4.2 of '
             'the article, the unit discharges at approximately 1 MW during both 07:00\u201308:00 and '
             '20:00\u201321:00.\u201d',
    'S3-C5': 'Replace both occurrences of \u201cavailable capacity\u201d with \u201cavailable energy\u201d, '
             'consistent with the figure legends.'}
V9D3R2_C4 = ('On the summer day of 2030, the unit discharges at approximately 1~MW during both 07:00--08:00 and '
             '20:00--21:00 (Section~4.2 of the article).',
             'On the representative summer day of 2030 discussed in Section~4.2 of the article, the unit discharges at '
             'approximately 1~MW during both 07:00--08:00 and 20:00--21:00.')
V9D3R2_C5 = (('50\\,\\% of the available capacity, which falls', '50\\,\\% of the available energy, which falls'),
             ('Dashed lines mark 10\\,\\% and 90\\,\\% of available capacity.',
              'Dashed lines mark 10\\,\\% and 90\\,\\% of available energy.'))
V9D3R2_EDITS = (('S3-C4', ) + V9D3R2_C4, ('S3-C5a', ) + V9D3R2_C5[0], ('S3-C5b', ) + V9D3R2_C5[1])
V9D3R2_NUM_RX = re.compile(r'(?<![\w.])-?\d+(?:\.\d+)?')


def main_v9_draft3r2(a):
    import shutil
    from collections import Counter
    from copy import deepcopy
    out = a.out or V9D3R2_OUT
    if os.path.exists(out):
        print(f'REFUSED: {out} exists; a results part is never overwritten; nothing written', flush=True)
        return 2
    print(f'git HEAD {subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}; '
          f'v9 draft 3 revision 2; out {out}; source part {V9D3R2_SRC}', flush=True)
    # ---- the draft-3 (revision 1) part: committed, clean, its own checks all held --------------------------------------
    src_files = sorted(os.path.relpath(os.path.join(rr, f), V9D3R2_SRC) for rr, _d, fs in os.walk(V9D3R2_SRC) for f in fs)
    dirty = [f for f in src_files if not _v9d2_committed_clean(os.path.join(V9D3R2_SRC, f))]
    check('v9d3r2_source_committed_clean', f'every file of {V9D3R2_SRC} ({len(src_files)}) is committed and clean',
          not dirty and len(src_files) == 33, {'dirty': dirty, 'n': len(src_files)})
    prov0 = J(os.path.join(V9D3R2_SRC, 'provenance.json'))
    chk0 = J(os.path.join(V9D3R2_SRC, 'checks.json'))
    check('v9d3r2_source_checks_all_ok', f'{V9D3R2_SRC}/checks.json all_ok; provenance v9_draft3 of task {V9D3_TASK}; '
          'no revision-2 entry', chk0.get('all_ok') is True and (prov0.get('v9_draft3') or {}).get('task') == V9D3_TASK
          and 'v9_draft3r2' not in prov0, {k: chk0.get(k) for k in ('n_checks', 'n_ok', 'all_ok')})
    s9_old = open(os.path.join(V9D3R2_SRC, 's9.tex'), encoding='utf-8').read()
    # ---- s9.tex: the three declared edits, each anchor exactly once ----------------------------------------------------
    s9_new = s9_old
    for cid, a_, b_ in V9D3R2_EDITS:
        n_ = s9_new.count(a_)
        s9_new = s9_new.replace(a_, b_, 1)
        check(f'v9d3r2_edit::{cid}', f'{cid}: the declared edit applied exactly once (anchor once in draft 3)', n_ == 1, n_)
    undo = s9_new
    for cid, a_, b_ in V9D3R2_EDITS[::-1]:
        undo = undo.replace(b_, a_, 1)
    check('v9d3r2_s9_equals_draft3_plus_edits', 's9.tex = draft 3\'s s9.tex with exactly S3-C4, S3-C5a and S3-C5b '
          '(undoing them gives draft 3 byte for byte)', undo == s9_old and s9_new != s9_old)
    lines_old, lines_new = s9_old.split('\n'), s9_new.split('\n')
    changed = [i + 1 for i, (x, y) in enumerate(zip(lines_old, lines_new)) if x != y]
    l9 = [i + 1 for i, x in enumerate(lines_old) if 'available capacity' in x]
    check('v9d3r2_lines_changed', 'only two source lines change: line 9 (both "available capacity") and the line of the '
          'S3-C4 sentence; same line count', len(lines_old) == len(lines_new) and l9 == [9] and len(changed) == 2 and
          9 in changed, {'changed_lines': changed, 'available_capacity_lines_draft3': l9})
    check('v9d3r2_c4_wording', 'S3-C4: the new sentence once; the draft-3 sentence and the parenthetical "(Section~4.2 of '
          'the article)" nowhere; "Section~4.2 of the article" twice in s9.tex (as in draft 3)',
          s9_new.count(V9D3R2_C4[1]) == 1 and V9D3R2_C4[0] not in s9_new and
          '(Section~4.2 of the article)' not in s9_new and s9_new.count('Section~4.2 of the article') == 2 ==
          s9_old.count('Section~4.2 of the article'))
    reader = V9D3R2_C4[1].replace('~', ' ').replace('--', '\u2013')
    check('v9d3r2_c4_verbatim', 'S3-C4: the LaTeX sentence, read with "~" as a space and "--" as an en dash, is the '
          'author\'s wording verbatim', '\u201c' + reader + '\u201d' in V9D3R2_RULINGS['S3-C4'], reader)
    # every "available capacity" of the TeX fragments (s5-s9) and the CSV column descriptions of the provenance
    frag_new = {n: open(os.path.join(V9D3R2_SRC, n), encoding='utf-8').read() for n in V9D2_FRAGS}
    frag_new['s9.tex'] = s9_new
    col_desc = {f: ' '.join(str(v) for v in (d.get('columns') or {}).values()) for f, d in (prov0.get('csv') or {}).items()}
    ac = {n: t.count('available capacity') for n, t in list(frag_new.items()) + list(col_desc.items())
          if 'available capacity' in t}
    check('v9d3r2_c5_wording', 'S3-C5: "available capacity" in no fragment s5-s9.tex and no CSV column description of '
          'the provenance; "available energy" twice in s9.tex (none in draft 3)', not ac and
          s9_new.count('available energy') == 2 and s9_old.count('available energy') == 0, ac)
    tok_old, tok_new = Counter(V9D3R2_NUM_RX.findall(s9_old)), Counter(V9D3R2_NUM_RX.findall(s9_new))
    check('v9d3r2_numbers_unchanged', 'every number token of s9.tex unchanged (same multiset as draft 3)',
          tok_old == tok_new, {'only_draft3': sorted((tok_old - tok_new).elements()),
                               'only_rev2': sorted((tok_new - tok_old).elements())})
    lab_rx = re.compile(r'\\(?:label|ref)\{([^}]+)\}')
    check('v9d3r2_labels_refs_unchanged', 'the \\label and \\ref sequence of s9.tex unchanged',
          lab_rx.findall(s9_old) == lab_rx.findall(s9_new))
    # S3-C3 dropped-facts table: the quoted wording follows S3-C5 (one row); every quote found in the new s9.tex
    dropped = [dict(x) for x in prov0['v9_draft3']['s9_tex']['dropped_caption_facts']]
    upd = []
    for d in dropped:
        q = d.get('quoted')
        if q and 'available capacity' in q:
            d['quoted'] = q.replace('available capacity', 'available energy')
            upd.append(d['fact'])
    drop_bad = [d['fact'] for d in dropped if d.get('quoted') is not None and d['quoted'] not in s9_new]
    check('v9d3r2_c3_dropped_facts', 'S3-C3: the quoted wording of every dropped caption fact is found in the new '
          's9.tex (one quote follows S3-C5)', not drop_bad and len(upd) == 1, {'bad': drop_bad, 'updated': upd})
    # the article at 43f4a56 (read only): Section 4.2 discusses the representative summer day of 2030
    ms = git_show(f'{V9D2_REV}:main.tex').decode('utf-8')
    s42 = [x for x in _v9d3_ms_sections(ms) if x[0] == '4.2']
    msl = ms.splitlines()
    rep = [i for i in range(s42[0][2], s42[0][3] + 1) if 'representative summer day of 2030' in msl[i - 1]] if s42 else []
    check('v9d3r2_ms_4_2_summer_day', f'main.tex at {V9D2_REV}: Section 4.2 "{V9D3_42_TITLE}" mentions "the '
          'representative summer day of 2030"', bool(s42) and s42[0][1] == V9D3_42_TITLE and bool(rep),
          {'section': list(s42[0]) if s42 else None, 'lines': rep})
    # ---- write: every other file byte for byte ------------------------------------------------------------------------
    os.makedirs(out)
    for f in src_files:
        if f in ('s9.tex', 'provenance.json', 'checks.json'):
            continue
        os.makedirs(os.path.dirname(os.path.join(out, f)) or out, exist_ok=True)
        shutil.copyfile(os.path.join(V9D3R2_SRC, f), os.path.join(out, f))
    with open(os.path.join(out, 's9.tex'), 'x', encoding='utf-8') as h:
        h.write(s9_new)
    same = [f for f in src_files if f not in ('s9.tex', 'provenance.json', 'checks.json') and
            sha256_file(os.path.join(out, f)) == sha256_file(os.path.join(V9D3R2_SRC, f))]
    check('v9d3r2_copied_byte_for_byte', 'every file of draft 3\'s part except s9.tex, provenance.json and checks.json '
          '(the 17 CSVs, the nine figures, s5-s8.tex) written byte for byte', len(same) == len(src_files) - 3 == 30)
    PROV.clear()
    PROV.update(deepcopy(prov0))
    PROV['schema'] = 'supplement_v9_draft3r2_results_provenance_v1'
    PROV['v9_draft3r2'] = {
        'task': V9D3R2_TASK, 'rev': 2, 'author_rulings': V9D3R2_RULINGS,
        'source_part': {'dir': V9D3R2_SRC, 'rev': 1, 'task': V9D3_TASK, 'commit': 'c0831cbc',
                        'draft_commit': V9D3R2_SRC_COMMIT,
                        'files_sha256': {f: sha256_file(os.path.join(V9D3R2_SRC, f)) for f in src_files}},
        's9_tex': {'base': 'draft 3\'s s9.tex (results_v9d3)', 'edits': [{'id': c, 'old': a_, 'new': b_}
                                                                          for c, a_, b_ in V9D3R2_EDITS],
                   'latex_conventions': 'the author\'s wording with the draft\'s conventions: Section~4.2, 1~MW, '
                                        '07:00--08:00 and 20:00--21:00 (en dashes)',
                   'lines_changed': changed, 'dropped_caption_facts': dropped,
                   'dropped_caption_facts_quote_updated': upd,
                   'sha256': {'draft3': hashlib.sha256(s9_old.encode('utf-8')).hexdigest(),
                              'rev2': hashlib.sha256(s9_new.encode('utf-8')).hexdigest()}},
        's3_l1': 'kept: the consecutive 2 x 2 grids at their current dimensions (layout of s9.tex unchanged)',
        'unchanged_from_draft3': 'every number, class, D-identifier, dataset, CSV, figure, table, label and s5-s8.tex'}
    PROV['summary'] = dict(PROV.get('summary', {}), v9_draft3r2={'s9_edits': [c for c, _a, _b in V9D3R2_EDITS],
                                                                 'csv_changed': [], 'csv_added': []})
    fails = GUARD.verify(0)
    check('v9d3r2_guards', 'guards: 0 solves, 0 solver launches, pickle 0 / 0', not fails and
          not any(PICKLE_COUNTS.values()), {'verify_0': fails, 'pickle': dict(PICKLE_COUNTS)})
    with open(os.path.join(out, 'provenance.json'), 'x', encoding='utf-8') as fh:
        json.dump(PROV, fh, indent=1, sort_keys=True, default=str)
        fh.write('\n')
    n_ok = sum(1 for c in CHECKS if c['ok'])
    summary = {'source_part': V9D3R2_SRC, 's9_edits': [c for c, _a, _b in V9D3R2_EDITS], 'lines_changed': changed,
               'files_copied': len(same), 's9_sha256': PROV['v9_draft3r2']['s9_tex']['sha256']}
    with open(os.path.join(out, 'checks.json'), 'x', encoding='utf-8') as fh:
        json.dump({'schema': 'supplement_v9_draft3r2_results_checks_v1', 'n_checks': len(CHECKS), 'n_ok': n_ok,
                   'all_ok': n_ok == len(CHECKS), 'summary': summary, 'checks': CHECKS}, fh, indent=1, sort_keys=True,
                  default=str)
        fh.write('\n')
    print(f'checks {n_ok}/{len(CHECKS)}', flush=True)
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return 0 if n_ok == len(CHECKS) else 3


# ======================================================================================================================
#  results_v9d3r3: supplement v9 DRAFT 3 REVISION 3 = stage 3.5 (--v9-draft3 --v9-draft3-rev 3, task W-v9k; author order
#  of 2026-12-19, TASKS.md "Supplement v9 -- stage 3.5"). Built on the committed revision-2 part results_v9d3r2 (never
#  overwritten): every file byte for byte (s5-s9.tex, the 17 CSVs, the nine figures) plus ONE new CSV,
#  csv/S8_comparison_inputs.csv: the 27 additional inputs with which the 17 comparisons D49-D52, D62, D63, D65, D66,
#  D68, D85-D87, D89-D93 can be recalculated from the data archive. The CSV is WRITTEN HERE from the source records
#  (v9d3r3_comparison_inputs), never copied from the proposal: each source JSON is hashed against provenance.txt of the
#  committed proposal JES_S8_reproducibility_proposal.zip BEFORE it is parsed, and every source label is asserted
#  against its row of S7_evaluation_record.csv (pilot runs: stopping cycle k_star, the evaluation directory of the S7
#  provenance and the per-cycle F at k_star / 175 / 300; scenario-set runs and repricing instances: F, I, credit, Q).
#  The proposal's CSV is read as data only, to compare (row for row, value for value; bytes). Every number, class,
#  identifier, .tex fragment and figure unchanged. Off by default (--v9-draft3 alone is revision 1). ZERO SOLVES.
# ======================================================================================================================
V9D3R3_OUT = os.path.join('manuscript_review', 'supplement_v9_build', 'parts', 'results_v9d3r3')
V9D3R3_SRC = V9D3R2_OUT
V9D3R3_TASK = 'W-v9k'
V9D3R3_SRC_COMMITS = {'part': '6f686b23', 'draft': '8bb86797'}   # the committed revision 2 (W-v9j)
V9D3R3_ORDER = ('author order of 2026-12-19 (TASKS.md, "Supplement v9 -- stage 3.5"): make the 17 S8 comparisons that '
                'cannot be reconstructed from the data archive alone reproducible from it, with the committed proposal '
                'JES_S8_reproducibility_proposal.zip (67ccd948); independently validate the 27 additional inputs against '
                'the source records and verify all 100 comparisons against the resulting archive; keep the printed '
                'supplement unchanged; preserve every number, class, identifier, manuscript reference and numbering; no '
                'new optimization runs')
V9D3R3_PROPOSAL = os.path.join('manuscript_review', 'supplement_v9_proposals', 'JES_S8_reproducibility_proposal.zip')
V9D3R3_PROPOSAL_SHA = '77f0f562b67fe327cca1902f25fe07b54af6f8485e3871a1315d5db581676320'
V9D3R3_PROPOSAL_COMMIT = '67ccd948'
V9D3R3_CSV = 'S8_comparison_inputs.csv'
V9D3R3_COLUMNS = ('evaluation', 'quantity', 'index', 'amount_EUR')
V9D3R3_SRC_ROOT = os.path.join('data', 'SRP1', 'Results', 'P515S56')
V9D3R3_PILOT = 'pilot_ev_v1_result_r2/pilot_result.json'
V9D3R3_SP = 'sp2x_v1/compare_n7_three_run/sp_compare.json'
V9D3R3_DR = 'discount_repricing_v1/discount_repricing.json'
V9D3R3_TV = 'tv_repricing_v1/tv_repricing.json'
V9D3R3_SP_RUNS = (('E64', 'x0'), ('E66', 'n5_y2030_p1_e4'))                    # scenario-set evaluations
V9D3R3_SP_QUANTITIES = ('flexibility_cost_internal', 'generation_cost')
V9D3R3_DR_RUNS = (('E14', 'x0'), ('E17', 'unit'), ('E23', 'n5'))                 # repricing instances
V9D3R3_YEARS = ('2025', '2030', '2035')
V9D3R3_PILOT_RUNS = (('E14', 'x0_i1'), ('E15', 'x0_i2'), ('E16', 'x0_i3'), ('E17', 'unit_i1'), ('E18', 'unit_i2'),
                     ('E19', 'unit_i3'), ('E20', 'staged_i1'))
V9D3R3_K_SET = 175
V9D3R3_TV_RUNS = (('E23', 'n5_y2030_p1_e4', 1.0), ('E24', 'n5_y2030_p1.25_e4', 1.25))  # credit table check
V9D3R3_COL_DESC = {
    'evaluation': 'row of the evaluation record (E-number), as in S7_evaluation_record.csv and Table S9',
    'quantity': 'quantity given in the row: flexibility_cost_internal, generation_cost, operating_cost_undiscounted or '
                'pilot_planning_cost (defined below the column table)',
    'index': 'horizon (the whole planning horizon), the first year of a five-year planning period (2025, 2030, 2035) or a '
             'coordination cycle (pilot_planning_cost)',
    'amount_EUR': 'amount of the quantity, EUR, full precision'}


def v9d3r3_comparison_inputs(s7_rows, s7_prov_rows, expected_sha):
    """The 27 rows of S8_comparison_inputs.csv from the source records (zero solves; JSON reads only).

    s7_rows: the rows of S7_evaluation_record.csv (committed part); s7_prov_rows: their provenance rows (same order);
    expected_sha: {relative path under V9D3R3_SRC_ROOT: sha256} from provenance.txt of the committed proposal. Each source
    is hashed BEFORE it is parsed; on any mismatch nothing is parsed and no row is returned. Returns a dict: rows (dicts
    with the four columns, amount as float), row_prov (one provenance dict per row), sources, mapping (evidence of every
    label -> E-row assertion) and failures (empty when every assertion holds)."""
    out = {'rows': None, 'row_prov': None, 'sources': {}, 'mapping': {}, 'failures': []}
    fails = out['failures']
    raw = {}
    for rel in sorted(expected_sha):
        path = os.path.join(V9D3R3_SRC_ROOT, rel)
        b = open(path, 'rb').read()
        h = hashlib.sha256(b).hexdigest()
        out['sources'][rel] = {'path': path, 'sha256': h, 'expected_sha256': expected_sha[rel],
                               'matches_provenance_txt': h == expected_sha[rel], 'bytes': len(b)}
        if h != expected_sha[rel]:
            fails.append(f'source {rel}: sha256 {h} != provenance.txt {expected_sha[rel]}')
        raw[rel] = b
    if set(expected_sha) != {V9D3R3_PILOT, V9D3R3_SP, V9D3R3_DR, V9D3R3_TV}:
        fails.append(f'provenance.txt names {sorted(expected_sha)}, not the four expected sources')
    if fails:
        return out      # nothing parsed
    pilot, spc, drp, tvr = (json.loads(raw[r].decode('utf-8')) for r in (V9D3R3_PILOT, V9D3R3_SP, V9D3R3_DR, V9D3R3_TV))
    s7 = {r['row']: r for r in s7_rows}
    s7p = {r['row']: p for r, p in zip(s7_rows, s7_prov_rows)}

    def f7(e, k):
        return float(s7[e][k]) if s7[e][k] != '' else 0.0

    def eval_dir(e):
        return os.path.dirname(s7p[e]['F_eur']['path'])
    rows, row_prov = [], []

    def add(e, q, idx, val, prov):
        rows.append({'evaluation': e, 'quantity': q, 'index': idx, 'amount_EUR': float(val)})
        row_prov.append({'evaluation': {'formula': prov['label_to_row']}, 'quantity': {'formula': 'constant'},
                         'index': {'formula': prov.get('index', 'constant')},
                         'amount_EUR': {k: v for k, v in prov.items() if k in ('path', 'sha256', 'key_path')}})
    # ---- scenario-set components (E64, E66): label -> row by F, I, credit and Q of S7 ----------------------------------
    lv = spc['levels']['SP']
    mp = []
    for e, lab in V9D3R3_SP_RUNS:
        x = lv[lab]
        ok = (x['F'] == f7(e, 'F_eur') and x['I'] == f7(e, 'I_eur') and x['TV'] == f7(e, 'C_salvage_eur') and
              x['gross'] == f7(e, 'Q_eur') and s7[e]['model'] == 'Scenario set')
        mp.append({'label': lab, 'row': e, 'F': x['F'], 'S7_F': f7(e, 'F_eur'), 'F_I_credit_Q_equal_exactly': ok})
        if not ok:
            fails.append(f'sp_compare {lab} -> {e}: F / I / credit / Q differ from S7 or not a scenario-set row')
        for q in V9D3R3_SP_QUANTITIES:
            add(e, q, 'horizon', x['components'][q],
                {'path': os.path.join(V9D3R3_SRC_ROOT, V9D3R3_SP), 'sha256': out['sources'][V9D3R3_SP]['sha256'],
                 'key_path': f'/levels/SP/{lab}/components/{q}',
                 'label_to_row': f'scenario-set label {lab} = {e}: F, I, credit and Q of /levels/SP/{lab} = S7 exactly'})
    out['mapping']['sp_compare'] = mp
    # ---- undiscounted operating cost by planning period (E14, E17, E23) ------------------------------------------------
    res = drp['result']
    mp = []
    for e, lab in V9D3R3_DR_RUNS:
        inst, gate = res['instance'][lab], res['reproduction_gate']['per_plan'][lab]
        g = res['undiscounted_inputs'][lab]['gross_undiscounted_per_year']
        q2 = sum(g[y] / 1.02 ** (int(y) - 2025) for y in V9D3R3_YEARS)
        ok = (inst['eval_dir'] == eval_dir(e) and gate['F_recorded_cost_breakdown'] == f7(e, 'F_eur') and
              gate['I_recorded'] == f7(e, 'I_eur') and gate['TV_recorded'] == f7(e, 'C_salvage_eur') and
              sorted(g) == list(V9D3R3_YEARS) and abs(q2 - f7(e, 'Q_eur')) <= 1e-5)
        mp.append({'label': lab, 'row': e, 'eval_dir': inst['eval_dir'], 'S7_eval_dir': eval_dir(e),
                   'F_recorded': gate['F_recorded_cost_breakdown'], 'S7_F': f7(e, 'F_eur'),
                   'sum_Q_discounted_2pct_minus_S7_Q': q2 - f7(e, 'Q_eur'), 'ok': ok})
        if not ok:
            fails.append(f'discount_repricing {lab} -> {e}: evaluation directory, F, I, credit or Q at 2 % differ')
        for y in V9D3R3_YEARS:
            add(e, 'operating_cost_undiscounted', y, g[y],
                {'path': os.path.join(V9D3R3_SRC_ROOT, V9D3R3_DR), 'sha256': out['sources'][V9D3R3_DR]['sha256'],
                 'key_path': f'/result/undiscounted_inputs/{lab}/gross_undiscounted_per_year/{y}',
                 'label_to_row': f'repricing instance {lab} = {e}: its evaluation directory = the S7 provenance\'s; F, '
                                 f'I and credit of /result/reproduction_gate/per_plan/{lab} = S7 exactly'})
    out['mapping']['discount_repricing'] = mp
    # ---- pilot planning costs at k_star and 175 (E14-E20) --------------------------------------------------------------
    mp = []
    if pilot.get('K_EV') != V9D3R3_K_SET:
        fails.append(f'pilot K_EV {pilot.get("K_EV")} != {V9D3R3_K_SET}')
    for e, lab in V9D3R3_PILOT_RUNS:
        r = pilot['runs'][lab]
        d = eval_dir(e)
        files_sha = s7p[e]['A_eur']['files_sha256']
        pc_path, cb_path = os.path.join(d, 'per_cycle_record.jsonl'), os.path.join(d, 's56_cost_breakdown.json')
        pc_b, cb_b = open(pc_path, 'rb').read(), open(cb_path, 'rb').read()
        sha_ok = (hashlib.sha256(pc_b).hexdigest() == files_sha['per_cycle_record.jsonl'] and
                  hashlib.sha256(cb_b).hexdigest() == files_sha['s56_cost_breakdown.json'])
        inv = json.loads(cb_b.decode('utf-8'))['investment_cost_eur'] if sha_ok else None
        fk = {}
        if sha_ok:
            for ln in pc_b.decode('utf-8').splitlines():
                if ln.strip():
                    c = json.loads(ln)
                    fk[c['cycle']] = inv + c['gross_operational_cost'] - c['terminal_salvage_value']
        ok = (sha_ok and r['c_star'] == int(s7[e]['k_star']) and os.path.basename(d).endswith('_' + lab) and
              os.sep + 'pilot_ev_v1' + os.sep in d and s7[e]['role'].startswith('error-allowance pilot') and
              (s7[e]['plan'] == 'no storage') == lab.startswith('x0_') and
              fk.get(r['c_star']) == r['F_exit'] and fk.get(V9D3R3_K_SET) == r['F_set'] and
              fk.get(300) == f7(e, 'F_eur'))
        mp.append({'label': lab, 'row': e, 'c_star': r['c_star'], 'S7_k_star': s7[e]['k_star'], 'eval_dir': d,
                   'per_cycle_and_cost_breakdown_sha256_equal_S7_provenance': sha_ok,
                   'per_cycle_F_at_c_star_minus_F_exit': None if not sha_ok else fk[r['c_star']] - r['F_exit'],
                   'per_cycle_F_at_175_minus_F_set': None if not sha_ok else fk[V9D3R3_K_SET] - r['F_set'],
                   'per_cycle_F_at_300_minus_S7_F': None if not sha_ok else fk[300] - f7(e, 'F_eur'), 'ok': ok})
        if not ok:
            fails.append(f'pilot {lab} -> {e}: k_star, evaluation directory, role / plan or per-cycle F differ')
        for k, key in ((r['c_star'], 'F_exit'), (V9D3R3_K_SET, 'F_set')):
            add(e, 'pilot_planning_cost', str(k), r[key],
                {'path': os.path.join(V9D3R3_SRC_ROOT, V9D3R3_PILOT), 'sha256': out['sources'][V9D3R3_PILOT]['sha256'],
                 'key_path': f'/runs/{lab}/{key}',
                 'index': f'/runs/{lab}/c_star' if key == 'F_exit' else f'K_EV ({V9D3R3_K_SET})',
                 'label_to_row': f'pilot run {lab} = {e}: c_star = S7 k_star; its evaluation directory (S7 provenance) '
                                 f'ends with {lab}; per-cycle F = I + gross - credit equals F_exit at c_star, F_set at '
                                 f'{V9D3R3_K_SET} and S7 F at 300 exactly'})
    pair_bad = []
    for pr in pilot['pairs']:
        a, b = (pilot['runs'][x] for x in pr['pair'].split(' - '))
        if abs((a['F_exit'] - b['F_exit']) - pr['dF_exit']) > 1e-6 or abs((a['F_set'] - b['F_set']) - pr['dF_set']) > 1e-6:
            pair_bad.append(pr['pair'])
    if pair_bad or len(pilot['pairs']) != 15:
        fails.append(f'pilot pairs: {len(pilot["pairs"])} pairs; F differences differ from dF in {pair_bad}')
    out['mapping']['pilot'] = mp
    out['mapping']['pilot_pairs'] = {'n': len(pilot['pairs']), 'pairs': [x['pair'] for x in pilot['pairs']],
                                     'dF_reproduced_within_1e-6': not pair_bad}
    # ---- the credit table (information for the README's credit formulas): E23 / E24 at 2x, settled ---------------------
    lr = 5 / 15
    conv = (f7('E24', 'I_eur') - f7('E23', 'I_eur')) / 0.25 * lr / 1.02 ** 10
    tv_err = {}
    for e, lab, power in V9D3R3_TV_RUNS:
        hits = [x for x in tvr['per_evaluation_table'] if x['label'] == lab and x['depth'] == 'settled' and
                x['multiplier'] == 2]
        if len(hits) != 1:
            fails.append(f'tv_repricing: {len(hits)} settled 2x rows for {lab}')
            continue
        x = hits[0]
        b71, c_e = f7('E71', 'C_salvage_eur'), f7(e, 'C_salvage_eur')
        want = {'i_product': c_e, 'ii_min': b71 / lr * min(lr, c_e / b71), 'iii_remaining_life': b71,
                'iv_product_plus_converter': c_e + power * conv, 'v_remaining_life_plus_converter': b71 + power * conv}
        tv_err[e] = {k: x['tv'][k] - v for k, v in want.items()}
        tv_err[e]['F_i_product_minus_S7_F'] = x['F']['i_product'] - f7(e, 'F_eur')
        if any(abs(v) > 1e-5 for v in tv_err[e].values()):
            fails.append(f'tv_repricing {lab} -> {e}: a credit convention differs from the formula by more than 1e-5')
    out['mapping']['credit_table'] = {'L': lr, 'K_1MVA': conv, 'errors': tv_err}
    if len(rows) != 27 or len({(r['evaluation'], r['quantity'], r['index']) for r in rows}) != 27:
        fails.append(f'{len(rows)} rows, not 27 unique keys')
    out['rows'], out['row_prov'] = rows, row_prov
    return out


def main_v9_draft3r3(a):
    import shutil
    import zipfile
    from copy import deepcopy
    out = a.out or V9D3R3_OUT
    if os.path.exists(out):
        print(f'REFUSED: {out} exists; a results part is never overwritten; nothing written', flush=True)
        return 2
    print(f'git HEAD {subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}; '
          f'v9 draft 3 revision 3 (stage 3.5); out {out}; source part {V9D3R3_SRC}', flush=True)
    # ---- the revision-2 part: committed, clean, its own checks all held --------------------------------------------------
    src_files = sorted(os.path.relpath(os.path.join(rr, f), V9D3R3_SRC) for rr, _d, fs in os.walk(V9D3R3_SRC) for f in fs)
    dirty = [f for f in src_files if not _v9d2_committed_clean(os.path.join(V9D3R3_SRC, f))]
    check('v9d3r3_source_committed_clean', f'every file of {V9D3R3_SRC} ({len(src_files)}) is committed and clean',
          not dirty and len(src_files) == 33, {'dirty': dirty, 'n': len(src_files)})
    prov0 = J(os.path.join(V9D3R3_SRC, 'provenance.json'))
    chk0 = J(os.path.join(V9D3R3_SRC, 'checks.json'))
    check('v9d3r3_source_checks_all_ok', f'{V9D3R3_SRC}/checks.json all_ok; provenance v9_draft3r2 of task '
          f'{V9D3R2_TASK}; no revision-3 entry; no {V9D3R3_CSV}', chk0.get('all_ok') is True and
          (prov0.get('v9_draft3r2') or {}).get('task') == V9D3R2_TASK and 'v9_draft3r3' not in prov0 and
          V9D3R3_CSV not in (prov0.get('csv') or {}) and f'csv/{V9D3R3_CSV}' not in src_files,
          {k: chk0.get(k) for k in ('n_checks', 'n_ok', 'all_ok')})
    # ---- the proposal (data only): zip sha256, provenance.txt, the proposal's CSV for the comparison ------------------
    zb = open(V9D3R3_PROPOSAL, 'rb').read()
    zsha = hashlib.sha256(zb).hexdigest()
    with zipfile.ZipFile(io.BytesIO(zb)) as z:
        pmem = {n: z.read(n) for n in z.namelist()}
    check('v9d3r3_proposal_sha256', f'{V9D3R3_PROPOSAL} sha256 = {V9D3R3_PROPOSAL_SHA} (committed {V9D3R3_PROPOSAL_COMMIT}); '
          'clean', zsha == V9D3R3_PROPOSAL_SHA and _v9d2_committed_clean(V9D3R3_PROPOSAL),
          {'sha256': zsha, 'members': sorted(pmem)})
    expected = {}
    for ln in pmem['provenance.txt'].decode('utf-8').splitlines():
        if ln.strip():
            h_, rel_ = ln.split(None, 1)
            expected[rel_.strip()] = h_
    # ---- the 27 inputs, from the source records ------------------------------------------------------------------------
    s7b = open(os.path.join(V9D3R3_SRC, 'csv', 'S7_evaluation_record.csv'), 'rb').read()
    s7_rows = list(csv.DictReader(io.StringIO(s7b.decode('utf-8'))))
    s7_prov = prov0['csv']['S7_evaluation_record.csv']['rows']
    ci = v9d3r3_comparison_inputs(s7_rows, s7_prov, expected)
    check('v9d3r3_sources_hashed_before_read', 'the four source JSONs named in provenance.txt match its sha256 (checked '
          'before parsing)', len(ci['sources']) == 4 and all(v['matches_provenance_txt'] for v in ci['sources'].values()),
          ci['sources'])
    check('v9d3r3_mapping_and_rows', 'every source label maps to its S7 row (pilot: k_star, evaluation directory, per-cycle '
          'F at k_star / 175 / 300; scenario set: F, I, credit, Q; repricing: evaluation directory, F, I, credit, Q at '
          '2 %); 15 pilot pairs reproduce dF; the credit table matches the five conventions within 1e-5 EUR; 27 unique '
          'rows', not ci['failures'] and ci['rows'] is not None, ci['failures'])
    if ci['rows'] is None:
        print('REFUSED: the source records failed their checks; nothing written', flush=True)
        return 3
    # ---- write: every file of revision 2 byte for byte, then the new CSV ----------------------------------------------
    os.makedirs(out)
    for f in src_files:
        if f in ('provenance.json', 'checks.json'):
            continue
        os.makedirs(os.path.dirname(os.path.join(out, f)) or out, exist_ok=True)
        shutil.copyfile(os.path.join(V9D3R3_SRC, f), os.path.join(out, f))
    same = [f for f in src_files if f not in ('provenance.json', 'checks.json') and
            sha256_file(os.path.join(out, f)) == sha256_file(os.path.join(V9D3R3_SRC, f))]
    check('v9d3r3_copied_byte_for_byte', 'every file of the revision-2 part except provenance.json and checks.json (the 17 '
          'CSVs, the nine figures, s5-s9.tex) written byte for byte', len(same) == len(src_files) - 2 == 31)
    PROV.clear()
    PROV.update(deepcopy(prov0))
    path = write_csv(out, V9D3R3_CSV, list(V9D3R3_COLUMNS), ci['rows'], ci['row_prov'], V9D3R3_COL_DESC)
    nb = open(path, 'rb').read()
    # ---- the written file against the proposal's CSV (data) -------------------------------------------------------------
    pb = pmem[V9D3R3_CSV]
    mine = list(csv.reader(io.StringIO(nb.decode('utf-8'))))
    theirs = list(csv.reader(io.StringIO(pb.decode('utf-8'))))
    rows_eq = len(mine) == len(theirs) and all(x[:3] == y[:3] for x, y in zip(mine[1:], theirs[1:])) and \
        mine[0] == theirs[0]
    vals_eq = rows_eq and all(float(x[3]) == float(y[3]) and x[3] == y[3] for x, y in zip(mine[1:], theirs[1:]))
    crlf = pb.replace(b'\r\n', b'\n') == nb
    cmp_ = {'proposal_sha256': hashlib.sha256(pb).hexdigest(), 'written_sha256': hashlib.sha256(nb).hexdigest(),
            'header_and_keys_equal_row_for_row': rows_eq, 'values_equal_float_and_text': vals_eq,
            'byte_identical': pb == nb, 'equal_after_crlf_to_lf': crlf,
            'line_endings': {'proposal': 'CRLF' if b'\r\n' in pb else 'LF', 'written': 'CRLF' if b'\r\n' in nb else 'LF'}}
    check('v9d3r3_equals_proposal_csv', f'{V9D3R3_CSV} = the proposal\'s, row for row and value for value (bytes: '
          f'identical {pb == nb}; after CRLF -> LF {crlf})', rows_eq and vals_eq and crlf, cmp_)
    check('v9d3r3_csv_conventions', f'{V9D3R3_CSV}: UTF-8, LF line endings, one header row, 27 data rows, amounts as the '
          'shortest repr of the stored double', b'\r' not in nb and nb.endswith(b'\n') and len(mine) == 28 and
          all(x[3] == repr(float(x[3])) for x in mine[1:]))
    # ---- provenance and checks ------------------------------------------------------------------------------------------
    PROV['schema'] = 'supplement_v9_draft3r3_results_provenance_v1'
    PROV['csv'][V9D3R3_CSV]['sha256'] = hashlib.sha256(nb).hexdigest()
    PROV['csv'][V9D3R3_CSV]['n_rows'] = len(mine) - 1
    PROV['v9_draft3r3'] = {
        'task': V9D3R3_TASK, 'rev': 3, 'stage': '3.5', 'order': V9D3R3_ORDER,
        'source_part': {'dir': V9D3R3_SRC, 'rev': 2, 'task': V9D3R2_TASK, 'commit': V9D3R3_SRC_COMMITS['part'],
                        'draft_commit': V9D3R3_SRC_COMMITS['draft'],
                        'files_sha256': {f: sha256_file(os.path.join(V9D3R3_SRC, f)) for f in src_files}},
        'proposal': {'path': V9D3R3_PROPOSAL, 'sha256': zsha, 'commit': V9D3R3_PROPOSAL_COMMIT,
                     'members_sha256': {n: hashlib.sha256(b).hexdigest() for n, b in sorted(pmem.items())},
                     'provenance_txt': expected,
                     'use': 'data only: provenance.txt (the source hashes) and S8_comparison_inputs.csv (comparison); no '
                            'proposal code imported or executed by this writer'},
        'comparison_inputs': {'file': f'csv/{V9D3R3_CSV}', 'writer': 'supp6_results.py v9d3r3_comparison_inputs',
                              'columns': list(V9D3R3_COLUMNS), 'n_rows': len(mine) - 1,
                              'sources': ci['sources'], 'mapping': ci['mapping'], 'against_proposal': cmp_},
        'unchanged_from_rev2': 'every number, class, D-identifier, .tex fragment (s5-s9.tex), figure and every other CSV'}
    PROV['summary'] = dict(PROV.get('summary', {}), v9_draft3r3={'csv_added': [V9D3R3_CSV], 'csv_changed': [],
                                                                 'tex_changed': []})
    fails = GUARD.verify(0)
    check('v9d3r3_guards', 'guards: 0 solves, 0 solver launches, pickle 0 / 0', not fails and
          not any(PICKLE_COUNTS.values()), {'verify_0': fails, 'pickle': dict(PICKLE_COUNTS)})
    with open(os.path.join(out, 'provenance.json'), 'x', encoding='utf-8') as fh:
        json.dump(PROV, fh, indent=1, sort_keys=True, default=str)
        fh.write('\n')
    n_ok = sum(1 for c in CHECKS if c['ok'])
    summary = {'source_part': V9D3R3_SRC, 'csv_added': V9D3R3_CSV, 'rows': len(mine) - 1, 'files_copied': len(same),
               'csv_sha256': hashlib.sha256(nb).hexdigest(), 'against_proposal': cmp_}
    with open(os.path.join(out, 'checks.json'), 'x', encoding='utf-8') as fh:
        json.dump({'schema': 'supplement_v9_draft3r3_results_checks_v1', 'n_checks': len(CHECKS), 'n_ok': n_ok,
                   'all_ok': n_ok == len(CHECKS), 'summary': summary, 'checks': CHECKS}, fh, indent=1, sort_keys=True,
                  default=str)
        fh.write('\n')
    print(f'checks {n_ok}/{len(CHECKS)}', flush=True)
    print(json.dumps(summary, indent=1, default=str), flush=True)
    return 0 if n_ok == len(CHECKS) else 3


# ======================================================================================================================
#  main
# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help=f'default {DEFAULT_OUT}; with --numbered-locations-at {V7_OUT}')
    ap.add_argument('--compile-test', default=None)
    ap.add_argument('--numbered-locations-at', choices=sorted(k for k in NUM_EXPECTED if k not in V8_DRAFT_AT),
                    default=None,
                    help='results_v3 (supplement v7): the S8 "Where in the paper" column as section and table numbers '
                         'of the paper at this Overleaf commit; every other output must equal results_v2 byte for byte')
    ap.add_argument('--v8-at', choices=sorted(V8_DRAFT_AT), default=None,
                    help='results_v4 (supplement v8 draft, 0094530) / results_v5 (draft 2, 31667b4): relabelled price '
                         'levels, the paper\'s wording, the added evaluations and comparisons, section S9 and Table '
                         'S12\'s location column (provisional) at this Overleaf commit; excludes --numbered-locations-at')
    ap.add_argument('--v8-rev', type=int, choices=[3, 4], default=None,
                    help='with --v8-at 31667b4: 3 = results_v6 (supplement v8 draft 3, rulings R1-R6 on the draft-2 '
                         'report); 4 = results_v7 (draft 4, three further class-only statements located); without it '
                         '--v8-at 31667b4 reproduces results_v5')
    ap.add_argument('--v8-final-at', default=None, metavar='COMMIT',
                    help='the FINAL results part (called by gen_supplement.py --v8-final-at): the draft-4 configuration '
                         'at this commit of the manuscript clone, location status "final -- Overleaf <commit>"; needs '
                         '--out (no default output); excludes --v8-at, --v8-rev, --numbered-locations-at')
    ap.add_argument('--v9-draft2', action='store_true',
                    help=f'results_v8 (supplement v9 draft 2, task W-v9b): Sections S5-S8 with the text of the proposal '
                         f'JES_S5-S8 at Overleaf {V9D2_REV}, Table S12 locations from --locmap, the new '
                         f'{V9D2_CENTRAL}; into --out or {V9D2_OUT}; excludes every other mode')
    ap.add_argument('--locmap', default=None,
                    help=f'with --v9-draft2: the location map CSV (default {V9D2R2_LOCMAP} with --v9-draft2-rev 2, '
                         f'{V9D2_LOCMAP} with --v9-draft2-rev 1); columns {",".join(V9D2_LOCMAP_COLS)} or '
                         f'{",".join(V9D2R2_LOCMAP_COLS)}')
    ap.add_argument('--v9-draft2-rev', type=int, choices=[1, 2, 3, 4], default=2,
                    help='with --v9-draft2: 2 (default) = results_v8 as committed (task W-v9e: the revision-2 map, the '
                         'D71 exception, the corrections C4-C8, the column operating_cost_weight); 1 = the W-v9b '
                         'configuration (proposal wording, discounted_block_weight), reproducible into --out; 3 = '
                         f'revision 3 (task W-v9g) into {V9D2R3_OUT} or --out: the numbering sentence, '
                         'written_in_paper refreshed at 43f4a56 with the column paper_status, the D19 operands; 4 = '
                         f'revision 4 (task W-v9h) into {V9D2R4_OUT} or --out: the relative_pct description, the '
                         'D58-D60 comparison text, the numbering sentence in S8, the column v7_no removed')
    ap.add_argument('--v9-draft3', action='store_true',
                    help=f'results_v9d3 (supplement v9 draft 3, task W-v9d): the revision-4 part {V9D3_SRC} with S9 '
                         f'from the proposal JES_S9 (Planner corrections S3-C1, S3-C2) and the two hourly datasets '
                         f'{V9D3_ADN7} and {V9D3_TN}; into --out or {V9D3_OUT} (refused if it exists); excludes every '
                         f'other mode')
    ap.add_argument('--v9-draft3-rev', type=int, choices=[1, 2, 3], default=1,
                    help=f'with --v9-draft3: 1 (default) = results_v9d3 as committed (task W-v9d); 2 = revision 2 '
                         f'(task W-v9j: the S3-C4 sentence and the two S3-C5 replacements in s9.tex) on the committed '
                         f'{V9D3_OUT} into {V9D3R2_OUT} or --out (refused if it exists); 3 = revision 3 (task W-v9k, '
                         f'stage 3.5: the new {V9D3R3_CSV} written from the source records) on the committed '
                         f'{V9D3R2_OUT} into {V9D3R3_OUT} or --out (refused if it exists)')
    a = ap.parse_args()
    global NUM_HEAD, V8, V8D2, V8D3, V8D4, V8_FINAL, V8_FINAL_FULL, V8_LOCATION_STATUS, V8_DESC_PRICE
    if '--v9-draft3-rev' in sys.argv and not a.v9_draft3:
        print('REFUSED: --v9-draft3-rev needs --v9-draft3; nothing written', flush=True)
        return 2
    if a.v9_draft3:
        if a.v9_draft2 or a.locmap or '--v9-draft2-rev' in sys.argv or a.v8_final_at or a.v8_at or \
                a.v8_rev is not None or a.numbered_locations_at or a.compile_test:
            print('REFUSED: --v9-draft3 excludes every other mode, --locmap and --compile-test; nothing written',
                  flush=True)
            return 2
        if a.v9_draft3_rev == 2:
            return main_v9_draft3r2(a)
        if a.v9_draft3_rev == 3:
            return main_v9_draft3r3(a)
        return main_v9_draft3(a)
    if (a.locmap or '--v9-draft2-rev' in sys.argv) and not a.v9_draft2:
        print('REFUSED: --locmap and --v9-draft2-rev need --v9-draft2; nothing written', flush=True)
        return 2
    if a.v9_draft2:
        if a.v8_final_at or a.v8_at or a.v8_rev is not None or a.numbered_locations_at or a.compile_test:
            print('REFUSED: --v9-draft2 excludes --v8-final-at, --v8-at, --v8-rev, --numbered-locations-at and '
                  '--compile-test; nothing written', flush=True)
            return 2
        V8D2 = True  # the narrowed v8 term scan (draft 2 and later, as for the v8 final build)
        return main_v9_draft2(a)
    if a.v8_final_at:
        if a.v8_at or a.v8_rev is not None or a.numbered_locations_at or not a.out:
            print('REFUSED: --v8-final-at needs --out and excludes --v8-at, --v8-rev, --numbered-locations-at; nothing '
                  'written', flush=True)
            return 2
        r = subprocess.run(['git', '-C', MS_DIR, 'rev-parse', '--verify', '--quiet', a.v8_final_at + '^{commit}'],
                           capture_output=True, text=True)
        if r.returncode != 0 or not re.fullmatch(r'[0-9a-f]{7,40}', a.v8_final_at) or \
                not r.stdout.strip().startswith(a.v8_final_at):
            print(f'REFUSED: {a.v8_final_at!r} is not a commit (hex, 7-40 characters) of the clone {MS_DIR}; nothing '
                  f'written', flush=True)
            return 2
        V8_FINAL_FULL = r.stdout.strip()
        V8 = V8_FINAL_FULL[:7]
        V8_FINAL = V8D4 = V8D3 = V8D2 = True
        V8_DESC_PRICE = V8D3_DESC_PRICE
        V8_LOCATION_STATUS = f'final \u2014 Overleaf {V8}'
        # the 31667b4 configuration carried to the final commit (numbering titles, anchors, S12 layout)
        NUM_EXPECTED[V8] = NUM_EXPECTED.get(V8) or NUM_EXPECTED[V8_FINAL_BASE]
        for d in (NUM_ANCHOR, NUM_WRITTEN, S12_LAYOUT, S12_COLSPEC):
            d.setdefault(V8, d[V8_FINAL_BASE])
        if NUM_EXPECTED[V8] is not NUM_EXPECTED[V8_FINAL_BASE] or any(
                d[V8] is not d[V8_FINAL_BASE] for d in (NUM_ANCHOR, NUM_WRITTEN, S12_LAYOUT, S12_COLSPEC)):
            print(f'REFUSED: {V8} carries its own configuration; the final mode applies the {V8_FINAL_BASE} '
                  f'configuration only; nothing written', flush=True)
            return 2
        if V8 in V8_FINAL_ALT:  # W-v8g: the anchor alternatives of this final commit over the 31667b4 anchors
            NUM_ANCHOR[V8] = dict(NUM_ANCHOR[V8_FINAL_BASE], **{old: new for old, (new, _s, _w) in
                                                                  V8_FINAL_ALT[V8].items()})
            NUM_WRITTEN[V8] = {**NUM_WRITTEN[V8_FINAL_BASE], **{(old, w0): w1 for old, (_n, _s, ws) in
                                                                  V8_FINAL_ALT[V8].items() for w0, w1 in ws.items()}}
        return main_v8(a)
    if a.v8_rev is not None and (a.v8_at, a.v8_rev) not in V8_REV_OUT:
        print(f'REFUSED: --v8-rev {a.v8_rev} needs --v8-at one of {sorted(k[0] for k in V8_REV_OUT)}; nothing written',
              flush=True)
        return 2
    if a.v8_at:
        if a.numbered_locations_at:
            print('REFUSED: --v8-at excludes --numbered-locations-at; nothing written', flush=True)
            return 2
        V8 = a.v8_at
        V8D4 = a.v8_rev == 4
        V8D3 = a.v8_rev in (3, 4)
        if V8D3:
            V8_DESC_PRICE = V8D3_DESC_PRICE
        V8D2 = V8_DRAFT_AT[V8] >= 2
        V8_LOCATION_STATUS = V8_STATUS_AT[V8]
        return main_v8(a)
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
