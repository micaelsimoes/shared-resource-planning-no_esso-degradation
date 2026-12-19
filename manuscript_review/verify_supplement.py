#!/usr/bin/env python3
"""Verify the supplement written by gen_supplement.py (Addendum 89 ruling 8; Planner task W188 (b)). ZERO SOLVES.

It reads the zip (never the generator's code) and checks:
  V0 identity: the record's zip sha256 = the file's; entries sorted, dated 1980-01-01 00:00:00, mode 0644, ZIP_STORED;
     SHA256SUMS.txt inside = every other entry; the record's member inventory = the zip.
  V1 Appendix E against the FROZEN TABLES: every cell of E20-E24 (and the E.22 / E.23 note numbers) is put back into
     its printed LaTeX form by an inverse of the generator's markup removal written HERE, and the W180a entry check
     (p515_s53_w180a_appendixE_check.table_check, imported, not edited; W183h's form: the over-budget mark b of E.20 /
     E.21 left out) is run on it against frozen_step6_tables_v1_590088fe.json: expected 1,623 entries, 0 MISMATCH,
     0 non-frozen disagreements, 0 mapping problems; cell_id / claim_id columns = the check's own mapping. The four
     E.20 note numbers are checked against the frozen claims' uncertified-form-beside fields.
  V2 Appendix E against the manuscript: every reconstructed cell equals, with the marks removed, the printed cell of
     Tables E.20-E.24 in main.tex at Overleaf a87e195 (git show in the clone, read-only; = main_edd7a63_round8.tex),
     and every mark column equals the marks printed there (the over-budget plan fragments of E.20 included). E.24
     prints no budget mark: its over_budget column is a declared difference, listed.
  V3 the over_budget columns against W182d's committed over-budget evaluations (w182d_claims.json A8_1_budget).
  V4 gen_appE.py run in-process into a temporary directory: equal to the committed appendixE_evaluation_record.tex
     and found exactly once, line-aligned, in main.tex at a87e195; verify_appE.py: 40 PASS, 0 FAIL (33 before 441722c9).
  V5 Appendices B-D against the CASE FILES, read here with an independent reader (openpyxl for the xlsx, json for the
     network files): every cell equal (numbers exactly, as floats), every source row present.
  V6 Appendices B-D against the printed tables of Appendices C-D in main.tex at a87e195, at the printed rounding.
  V7 the README: per file, its column table = the CSV header; tau. Version 1: README_PLACEHOLDER.md with its marked
     placeholders. Version >= 2 (Addendum 90 ruling 7 (iv)): README.md begins with the committed expert prose
     manuscript_review/supplement/supplement_README_prose_v1.md (v2; prose _v2.md for v3, Addendum 91 ruling 3;
     prose _v3.md from v4 on, v5 included, Addendum 91 amendment) byte for byte, its sha256 and path = the record's, no
     README_PLACEHOLDER.md entry and no placeholder mark anywhere.
  V8 (version >= 2; Addendum 90 ruling 7 (iii)) the RES-capacity CSVs reproduce the paper's Table 2
     (tab:res_capacity_summary, main.tex at a87e195 and the round-9b review copy): per network and technology, the sum
     of capacity_2025/2030/2035 equals the printed aggregate; and the sentence beside it (2025 also in 2028, 2030 in
     2031 and 2034, 2035 in 2037) holds generator by generator.
  V9 (version >= 2) every entry against the predecessor zip named in the record (its sha256 checked): the entries that
     differ must be exactly the declared ones (v2: README, the two RES CSVs, SHA256SUMS.txt; v3 and v4: README.md and
     SHA256SUMS.txt only; v5 likewise, V9_DECLARED_BY_VERSION); each RES CSV restricted to
     the predecessor's columns equals the predecessor's bytes; every other entry byte-identical (D_ieee33_tn_connection
     .csv named explicitly).
  V5 checks every capacity column of the RES CSVs (v2: all seven case years) against the case files, and that the
  capacity columns are exactly the expected years.
  V10 (version >= 4; Addendum 91 amendment) the names in the generated half of README.md (after the prose): none of
     the a87e195 names (Table(s) E.2x, Appendix E., Fig. E.19, Appendix B (, Appendix C, Appendix D, Appendices C),
     CSV file-name identifiers (E20_E21_groups.csv, appendices_B_D/, appendix_E/) masked first; and README.md equals
     the predecessor's README with its prose replaced by this version's, its version heading replaced, and the
     amendment's mapping (V10_NAME_MAP, written here from the amendment) applied to its generated half.
  V11 (version >= 4) the names against the round-9c manuscript (main.tex at Overleaf 3c379fa, git show in the clone,
     read-only): a static count of sections, subsections, figures and tables (no TeX on this machine; elsarticle's
     \appendix keeps the figure and table counters and numbers them <letter>.<n>) gives the number each label
     carries; Table B.10 / B.11, Fig. B.9 and Appendix B.2-B.4 must be the numbers of tab:appE_claims,
     tab:appE_neighbours, fig:investment_lattice and app:results_claims / _neighbours / _statistics; every A.n / B.n
     name in README.md must exist with its kind; S1-S6 must each be referenced in main.tex, and README.md names no
     other S-number. Version >= 5: also Table 2 = tab:res_capacity_summary (the new wording names it).
  Version 5 (W189a-v5, Amendment 2 to Addendum 91, ruling 1): V7 reads prose v3 (as v4); V9 declares README.md and
     SHA256SUMS.txt only; V10 rebuilds v5's README from v4's with the heading and the ruling-1 edits
     (V10_EDITS_BY_VERSION[5], written here from the ruling); V12 (new, version >= 5): no '(fig:', '(tab:', '(app:',
     bare label, 'Appendix E' or 'Appendix B-D' in the generated half (CSV identifiers masked), the V10 stale patterns
     0, and no punctuation artefact beyond the predecessor's. Controls C23-C25 (v >= 5) are V12's negative controls.
  --v8-draft (P5.15 S56 W-v8a): the supplement v8 draft at Overleaf 0094530 instead -- checks D0-D6 of main_v8_draft
     (identity, parts, Fig. S2 at the base level, v7 numbers unchanged, trace of every changed or added number, the v8
     term scan with its positive control, the new content); writes verify_supplement_v8_draft_result.json.
  --v8-draft2 (P5.15 S56 W-v8c): the supplement v8 draft 2 at Overleaf 31667b4 -- D0-D6 as for draft 1 (D5 with the
     term scan narrowed to price-level phrases, its positive control on v7's TeX and a negative control on ordinary
     phrases) and D7, the draft-2 items against draft 1: the author's S1 sentence and the base profiles at 1x; the
     Table S12 location form (one entry per section, the same section / table atoms as draft 1); the credit form of V in
     Table S16 with the caption sentence in S7, S8 and S16; the restored wording; the location status at 31667b4; and
     the full numeric diff draft 1 -> draft 2 (every CSV cell and every number of the TeX); writes
     verify_supplement_v8_draft2_result.json.
  --v9-draft1 (P5.15 S56 W-v9a): the supplement v9 draft 1 at Overleaf 43f4a56 against supplement v8 -- W0 identity
     and predecessor; W1 (E1) every CSV, figure and s5-s9.tex = v8, inputs_v7 data = inputs_v6; W2 (E2) archive members
     = v8's, only README.md / SHA256SUMS.txt differ, README = v8's with the declared edits, README facts; W3 (E3) the
     scenario audit of v8's four scenario CSVs (also written to e3_scenario_audit.json); W4 data facts; W5 wording =
     the committed proposal + C1-C3; W6 numbering (.aux) = v8; W7 compile diagnostics against v8; negative controls;
     writes verify_supplement_v9_draft1_result.json.
  --v9-draft2 (P5.15 S56 W-v9b): the supplement v9 draft 2 at Overleaf 43f4a56 against v8 and draft 1 -- X0 identity;
     X1 (F1) CSVs = v8 except the S8 location column (= the map) and the new S5_centralized_cost_check.csv, figures and
     s9.tex = v8, s1-s4.tex and supplement.tex = draft 1; X2 the S5-S8 table environments = v8 with captions, the S12
     header and location cells masked; X3 each new prose number from its source; X4 the centralized CSV and the 24
     entries of Table B.1 recomputed from the records; X5 wording = the proposal; X6 README = draft 1's with the
     declared edits; X7 numbering (.aux) = v8 and compile; negative controls; writes
     verify_supplement_v9_draft2_result.json.
     --v9-draft2-rev 3 (P5.15 S56 W-v9g): the revision-2 checks with the declared revision-3 cells masked, plus X10:
     G1 against the committed revision 2 (every changed cell listed; numbers and classes unchanged), tex and .aux
     against revision 2, D19 recomputed, written_in_paper of all 100 rows with paper_status (each item at file:line of
     main.tex at 43f4a56, written here independently of the writer), the four values not printed, the operand table,
     the numbering text and the version-mention inventory; writes verify_supplement_v9_draft2r3_result.json and the
     two evidence tables verify_supplement_v9_draft2r3_{written_in_paper_evidence,operand_table}.csv.
     --v9-draft2-rev 4 (P5.15 S56 W-v9h): the revision-3 checks on the revision-3 view of the draft (v7_no of the
     committed revision 3 back in the S8 CSV, the D58-D60 text and the S8 numbering sentence masked back), plus X11:
     every revision-4 delta against the committed revision 3 -- the S8 CSV (v7_no removed, the three D58-D60 cells,
     byte-level rebuild), tex / figures / .aux / pages, the README (declared edits only), the numbering sentence right
     after the sentence introducing Table S12, no reader-facing v7_no or version mention, the D -> v7 mapping in the
     record and the provenance only; four new negative controls; writes verify_supplement_v9_draft2r4_result.json and
     verify_supplement_v9_draft2r4_{written_in_paper_evidence,operand_table}.csv.
  --v9-draft3 (P5.15 S56 W-v9d): the supplement v9 draft 3 (stage 3) at Overleaf 43f4a56 against the committed draft 2
     revision 4 -- Y0 identity and the predecessor revision; Y1 (S1) archive entries (only README.md, SHA256SUMS.txt
     and the two added hourly CSVs differ), the five S9 table environments (captions masked) and the figure assets =
     revision 4; Y2 the interaction CSV (bytes = ms_figures_v5 = the proposal member; d_ columns; = the attribution
     budget; ESS power = S9_unit_operation.csv); Y3 the TN CSV recomputed from the two evaluation workbooks (openpyxl,
     an independent reader) and the budget, the lower-limit flags from the relaxed model bound; Y4 every S9 prose number
     from its archive source; Y5 .aux numbers and pages against revision 4; Y6 the two 2 x 2 grids (consecutive pages,
     geometry); Y7 the 0.75x wording against D46 / D75 / D76 / D77 and D1; Y8 s9.tex = the proposal + S3-C1 / S3-C2 /
     S3-L1, s1-s8.tex = revision 4, the opening = opening-paragraph.tex, Section 4.2 of main.tex at 43f4a56, no former
     4.2 title or version mention; Y9 README = revision 4 + the declared edits; Y10 compile; seven negative controls;
     writes verify_supplement_v9_draft3_result.json.
  --v9-draft3 --v9-draft3-rev 2 (P5.15 S56 W-v9j): draft 3 revision 2 -- Y0-Y10 as for draft 3 (Y0: the predecessor
     revision is the committed draft 3, draft 2 revision 4 named in v9.draft_2_rev4; Y8: s9.tex with the two revision-2
     edits undone is checked as draft 3's) plus Z1-Z5 against the committed draft 3: Z1 every archive entry (and the
     zip) byte-identical; Z2 every .tex but s9.tex and every figure byte-identical, s9.tex = draft 3's + S3-C4 + the two
     S3-C5 replacements; Z3 every .aux label at the same number and page, 34 pages; Z4 no "available capacity" in any
     .tex, the README or a CSV, the S3-C4 sentence = the author's wording; Z5 compile as draft 3; the seven controls
     plus three new ones; writes verify_supplement_v9_draft3r2_result.json.
  --v9-draft3 --v9-draft3-rev 3 (P5.15 S56 W-v9k, stage 3.5): draft 3 revision 3 -- Y0-Y10 as for revision 2 (Y0: the
     predecessor revision is the committed revision 2, draft 3 named in v9.draft_3_rev1; Y1: the archive against
     revision 4 adds S8_comparison_inputs.csv; Y9 on the README without the stage-3.5 additions) plus R1-R10 against the
     committed revision 2: R1 every archive entry but README.md / SHA256SUMS.txt byte-identical, the one CSV added; R2
     every .tex, figure, the PDF and the .aux byte-identical; R3 the README = revision 2's plus one Files row and one file
     block, whose formula statements are present and whose seven credit formulas evaluate to the archived differences;
     R4 the inputs file (27 unique keys = the required set); R5 the sources hashed against provenance.txt of the
     committed proposal before parsing, an independent extraction = the 27 archived values, the proposal's CSV = the
     archive's; R6 F(i, 2 %) = S7 F; R7 the 17 comparisons recalculated HERE from the archive alone (all 17 IDs required;
     a seven-row run refused when the inputs file is present); R8 the 83 existing operand checks re-run; R9 the 100-row
     table (verify_supplement_v9_draft3r3_reconstruction.csv); R10 compile and the case assumptions in main.tex at
     43f4a56 and the production code; the ten earlier controls plus seven new ones; writes
     verify_supplement_v9_draft3r3_result.json. The proposal's code is never imported or executed.
  Negative controls, in memory only: an altered cell of each kind must be caught where it was altered.
Guards: SolveProfileGuard(permitted=()) before any project import, pickle.load / loads blocked; both verified at 0.
Outputs (opened 'x', never overwritten): verify_supplement_v<N>_result.json (gate_result_io) and a summary on stdout.
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/verify_supplement.py \\
        > manuscript_review/supplement/verify_launch.log 2>&1
    version 2: add --supplement-dir manuscript_review/supplement_v2 and write supplement_v2/verify_launch.log
Exit: 0 = every check holds; 3 = a check failed (listed); 1 = precondition or guard fault.
"""
import argparse
import copy
import csv
import hashlib
import io
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402

GUARD = SolveProfileGuard(permitted=(), label='W188b supplement verifier (never solves)').install()
PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('verify_supplement: pickle.load called -- no model loads are permitted')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('verify_supplement: pickle.loads called -- no model loads are permitted')


pickle.load, pickle.loads = _blocked_load, _blocked_loads
import openpyxl  # noqa: E402
import gate_result_io as GRIO  # noqa: E402
import settling_criterion_v6 as SC6  # noqa: E402
import p515_s53_w180a_appendixE_check as A  # noqa: E402  (W180a entry check; arms its own guard; NOT edited)

os.chdir(REPO)
pickle.load, pickle.loads = _blocked_load, _blocked_loads

MR = 'manuscript_review'
CLONE = os.path.join('manuscript', '6a67305f25e8348fb71380c3')
MAIN_REV = 'a87e1950fbdbb3667f37e64a43c298ba675e6cff'
MAIN_SHA = 'cec2e2982dfa1509e6e066a208521fb1eea40d5c71f1cdf71a9bf00a12b3520b'
MAIN_REVIEW_COPY = os.path.join(MR, 'main_edd7a63_round8.tex')
W182D = os.path.join('data', 'SRP1', 'Results', 'P515S53', 'w182d_claims', 'w182d_claims.json')
EXPECTED = {'entries': 1623, 'MATCH': 1443, 'not_frozen_agrees': 180,
            'per_table': {'E.20': 639, 'E.21': 854, 'E.22': 18, 'E.23': 49, 'E.24': 63}}
E24_DECLARED_OVER_BUDGET = [39, 6]     # W183h finding 1: E.24 prints these over-budget plans without the mark
DATA = os.path.join('data', 'SRP1')
ADNS = (('case33_1', 5), ('case33_2', 7), ('case33_3', 9))
PRINTED_YEARS = (2025, 2028, 2031, 2034, 2037)
CAP_YEARS_BY_VERSION = {1: PRINTED_YEARS}          # version >= 2: every case year (Addendum 90 ruling 7 (iii))
CAP_YEARS_V2 = (2025, 2028, 2030, 2031, 2034, 2035, 2037)
TABLE2_LABEL = 'tab:res_capacity_summary'
TABLE2_YEARS = ('2025', '2030', '2035')
TABLE2_SENTENCE = ('the 2025 capacities also apply in 2028, the 2030 capacities apply in 2031 and 2034, and the 2035 '
                   'capacities apply in 2037')
ROUND9B_COPY = os.path.join(MR, 'main_a87e195_round9b.tex')
README_PROSE_REL = os.path.join(MR, 'supplement', 'supplement_README_prose_v1.md')
README_PROSE_V2_REL = os.path.join(MR, 'supplement', 'supplement_README_prose_v2.md')   # Addendum 91 ruling 3
README_PROSE_V3_REL = os.path.join(MR, 'supplement', 'supplement_README_prose_v3.md')   # Addendum 91 amendment
V9_DECLARED = {'changed': ['SHA256SUMS.txt', 'appendices_B_D/C_tn_res_generators.csv',
                           'appendices_B_D/D_adn_res_generators.csv'],
               'added': ['README.md'], 'removed': ['README_PLACEHOLDER.md']}
# V9's declared difference per version (against its predecessor) and the RES columns it adds. v3 (W189a-v3, Addendum
# 91 ruling 3): only the README prose changes, so README.md and SHA256SUMS.txt differ and the RES CSVs are identical.
# v4 (W189a-v4, Addendum 91 amendment): README prose v3 and the round-9c names in the generated descriptions; no CSV
# changes, so again README.md and SHA256SUMS.txt only.
# v5 (W189a-v5, Amendment 2 to Addendum 91, ruling 1): the description wording only, again README.md and SHA256SUMS.txt.
V9_DECLARED_BY_VERSION = {2: V9_DECLARED, 3: {'changed': ['README.md', 'SHA256SUMS.txt'], 'added': [], 'removed': []},
                          4: {'changed': ['README.md', 'SHA256SUMS.txt'], 'added': [], 'removed': []},
                          5: {'changed': ['README.md', 'SHA256SUMS.txt'], 'added': [], 'removed': []}}
V9_RES_COLUMNS_ADDED_BY_VERSION = {2: ['capacity_2030_MW', 'capacity_2035_MW'], 3: [], 4: [], 5: []}
# V10: the Addendum 91 amendment's mapping, written here from the amendment's table (not imported from the generator),
# applied in this order to the predecessor's generated README half; the two plural phrases first.
V10_NAME_MAP = (
    ('Tables E.20, E.22 and E.23', 'Tables B.10, B.11 and S5'), ('Tables E.20 and E.21', 'Tables B.10 and S4'),
    ('Table E.20', 'Table B.10'), ('Appendix E.2', 'Appendix B.2'), ('Table E.22', 'Table B.11'),
    ('Appendix E.4', 'Appendix B.3'), ('Table E.21', 'Table S4'), ('Appendix E.3', 'Table S4'),
    ('Table E.23', 'Table S5'), ('Appendix E.5', 'Table S5'), ('Table E.24', 'Table S6'), ('Appendix E.6', 'Table S6'),
    ('Fig. E.19', 'Fig. B.9'), ('Appendix E.7', 'Appendix B.4'), ('Appendix B (', 'Section S1 ('),
    ('Appendix C (', 'Section S2 ('), ('Appendix D (', 'Section S3 ('), ('Appendices C-D', 'Sections S2-S3'))
V10_STALE = (('Table E.2x', r'Tables? E\.2\d'), ('Appendix E.', r'Appendix E\.'), ('Fig. E.19', r'Fig\. E\.19'),
             ('Appendix B (', r'Appendix B \('), ('Appendix C', r'Appendix C'), ('Appendix D', r'Appendix D'),
             ('Appendices C', r'Appendices C'))
V10_MASK = r'[A-Za-z0-9_./<>*-]*\.csv|appendices_B_D/|appendix_E/'     # CSV file-name identifiers, excluded
V10_RESIDUE = (('Appendix E (bare)', r'Appendix E(?![.0-9])'), ('Appendix B-D', r'Appendix B-D'),
               ('E.2x value', r'(?<![A-Za-z.])E\.2\d'))    # recorded (not failed): names the mapping does not cover
# V10 from v5 on: the edits that rebuild version N's generated half from version N-1's. v4: the amendment's mapping.
# v5 (Amendment 2 to Addendum 91, ruling 1, written here from the ruling): (b) every parenthesised LaTeX label removed
# with the space before it, then (a) and (c) as literal replacements. Nearest wording, as the ruling allows: the
# generated text quotes "---" with double quotes (the ruling: '---') and writes "Sections S2-S3" with an ASCII hyphen
# (the ruling: S2–S3); the replacement strings are the ruling's, en dashes included. Three strings as re-ruled by the
# expert (2026-11-12): "case-data values" lower-case; the capacity-column entry consumes "single-scenario year; " so the
# phrase appears once; reported_start reads "mark b of Table S5: ...".
V10_V5_LABEL_RX = r' \((?:fig|tab|app):[^()]*\)'
V10_V5_WORDING = (
    ('(Appendix E) printed "---"', '(evaluation-record files, Tables B.10, B.11 and S4–S6) printed "---"'),
    ('Appendix E amounts', 'Evaluation-record amounts'),
    ('Appendix B-D values', 'case-data values (Sections S1–S3)'),
    ('single-scenario year; not printed in Sections S2-S3',
     "the single-scenario years of the manuscript's Table 2; the remaining columns are the multi-scenario years"),
    ('printed mark b of Table S5', 'mark b of Table S5'),
    ('Table S6 itself prints no mark', 'Table S6 carries the mark in its over_budget column'))
V10_EDITS_BY_VERSION = {4: tuple(('lit', o, n) for o, n in V10_NAME_MAP),
                        5: (('rx', V10_V5_LABEL_RX, ''),) + tuple(('lit', o, n) for o, n in V10_V5_WORDING)}
# V12 (version >= 5; Amendment 2 ruling 1): in the generated half, CSV identifiers masked (V10_MASK), none of these may
# remain; the V10 stale patterns stay 0; and the punctuation artefacts below (counted on the UNMASKED generated half)
# must not exceed the predecessor's counts (no double space or orphaned punctuation left by the label removal).
V12_ABSENT = (('(fig:', r'\(fig:'), ('(tab:', r'\(tab:'), ('(app:', r'\(app:'),
              ('label without parentheses', r'(?<![A-Za-z0-9_])(?:fig|tab|app):[A-Za-z]'),
              ('Appendix E', r'Appendix E'), ('Appendix B-D', r'Appendix B-D'))
V12_ARTEFACTS = (('double space', r'(?<=[^|\s])  +(?=[^|\s])'), ('space before punctuation', r' [,.;:)]'),
                 ('( followed by space', r'\( '), ('empty ()', r'\(\)'), ('doubled punctuation', r'[,;:]\s*[,;:]|\.\s*\.(?!\.)'),
                 ('line-leading punctuation', r'(?m)^[,;:.)]'), ('trailing space', r'(?m)[^|] +$'))
MAIN9C_REV = '3c379fa44f3755dbdc6fd540df566b55527d921c'      # Overleaf round 9c (= manuscript_review/main_46c9d77_round9c.tex)
MAIN9C_SHA = 'b13b390e31331abd8a45dd677dd453e336c58b9d63a6a7762bda4681bb8508fc'
V11_EXPECTED = {'Table B.10': 'tab:appE_claims', 'Table B.11': 'tab:appE_neighbours', 'Fig. B.9': 'fig:investment_lattice',
                'Appendix B.2': 'app:results_claims', 'Appendix B.3': 'app:results_neighbours',
                'Appendix B.4': 'app:results_statistics'}
V11_EXPECTED_V5 = {'Table 2': 'tab:res_capacity_summary'}   # v5's new wording names "the manuscript's Table 2"
VERIFY_APPE_PASS = 40   # verify_appE.py at 441722c9 (Addendum 91: + 7 reduced-mode checks); 33 at 80778c12
STATE = {'cap_years': PRINTED_YEARS}


def readme_prose_rel(version):
    """The prose the generator prepends: v1 for supplement versions <= 2, v2 for version 3 (Addendum 91 ruling 3), v3
    from version 4 on (Addendum 91 amendment)."""
    if version <= 2:
        return README_PROSE_REL
    return README_PROSE_V2_REL if version == 3 else README_PROSE_V3_REL


def cap_years(version):
    return CAP_YEARS_BY_VERSION.get(version, CAP_YEARS_V2)
TYPE_CODE = {'Wind': 'WIND', 'Solar PV': 'PV'}
BUS_LABEL = {'Ref.': 3, 'PQ': 1}
FAILS = []


def _log(msg):
    print(f'[verify_supplement] {msg}', flush=True)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _fail(msg):
    FAILS.append(msg)
    _log(f'FAIL {msg}')


def _ok(cond, msg):
    if cond:
        _log(f'PASS {msg}')
    else:
        _fail(msg)
    return cond


def read_csv(b):
    rows = list(csv.reader(io.StringIO(b.decode('utf-8'))))
    return rows[0], [dict(zip(rows[0], r)) for r in rows[1:]], [len(r) for r in rows[1:]]


# ======================================================================================================================
#  V0: the zip and its inventories
# ======================================================================================================================
def check_zip(sdir, zbytes_override=None):
    recs = sorted(f for f in os.listdir(sdir) if re.fullmatch(r'supplement_v\d+_record\.json', f))
    if len(recs) != 1:
        raise RuntimeError(f'{sdir}: {len(recs)} record files')
    with open(os.path.join(sdir, recs[0]), encoding='utf-8') as h:
        rec = json.load(h)
    zpath = os.path.join(sdir, rec['zip']['name'])
    with open(zpath, 'rb') as h:
        zb = h.read() if zbytes_override is None else zbytes_override
    out = {'record': recs[0], 'zip': rec['zip']['name'], 'zip_sha256': _sha(zb), 'record_zip_sha256': rec['zip']['sha256']}
    probs = []
    if _sha(zb) != rec['zip']['sha256']:
        probs.append('zip sha256 differs from the record')
    if rec['zip']['sha256'][:8] not in rec['zip']['name']:
        probs.append('zip name does not carry its hash prefix')
    try:
        z = zipfile.ZipFile(io.BytesIO(zb))
        infos = z.infolist()
    except zipfile.BadZipFile as e:
        return out, [f'bad zip: {e}'], {}
    names = [i.filename for i in infos]
    if names != sorted(names):
        probs.append('entries not sorted')
    for i in infos:
        if i.date_time != (1980, 1, 1, 0, 0, 0) or i.compress_type != zipfile.ZIP_STORED or (i.external_attr >> 16) != 0o100644:
            probs.append(f'entry {i.filename}: date {i.date_time}, compression {i.compress_type}, mode {oct(i.external_attr >> 16)}')
    members = {}
    for n in names:
        try:
            members[n] = z.read(n)
        except Exception as e:  # a corrupted entry is a finding, not a crash
            probs.append(f'entry {n} unreadable: {e!r}')
    sums = {}
    for ln in members.get('SHA256SUMS.txt', b'').decode('utf-8').splitlines():
        h, n = ln.split('  ', 1)
        sums[n] = h
    if set(sums) != set(members) - {'SHA256SUMS.txt'}:
        probs.append('SHA256SUMS.txt does not list exactly the other entries')
    for n, h in sums.items():
        if n in members and _sha(members[n]) != h:
            probs.append(f'SHA256SUMS.txt: {n} hash differs')
    inv = {m['name']: m['sha256'] for m in rec['members']}
    if set(inv) != set(members):
        probs.append('record member list differs from the zip')
    for n, h in inv.items():
        if n in members and _sha(members[n]) != h:
            probs.append(f'record: {n} hash differs')
    out.update({'n_entries': len(names), 'entries': names, 'record_version': rec['version'],
                'record_git_head': rec.get('git_head'), 'generator_sha256': rec['generator']['sha256'],
                'generator_committed_clean': rec['generator']['committed_clean']})
    return out, probs, members


# ======================================================================================================================
#  the inverse of the generator's markup removal (written here; the generator is not imported)
# ======================================================================================================================
def tex_text(s):
    if s == '':
        return '---'
    if s == 'x = 0':
        return '$\\boldsymbol{x}=\\boldsymbol{0}$'
    t = s.replace(' -> ', ' $\\to$ ').replace(' - ', ' $-$ ')
    t = re.sub(r'(?<=\d),(?=\d{3}\b)', r'\\,', t)
    t = t.replace(' %', '\\,\\%')
    t = re.sub(r'\b([Rr]et)\. ', r'\1.\\ ', t)
    t = re.sub(r'(^|, )(m=[0-9.]+)', r'\1$\2$', t)
    return t


def tex_num(s, thousands=False):
    if s == '':
        return '---'
    neg = s.startswith('-')
    t = s[1:] if neg else s
    if thousands:
        ip, dot, dp = t.partition('.')
        ip = '{:,}'.format(int(ip)).replace(',', '\\,')
        t = ip + dot + dp
    return ('$-$' if neg else '') + t


def mk(flag, m):
    return f'$^{{{m}}}$' if flag == 'yes' else ''


def recon_E(E):
    """{table: {row_key: [cells in printed LaTeX form, without the budget mark b]}} and the marks expected per row."""
    R = {'E.20': {}, 'E.21': {}, 'E.22': {}, 'E.23': {}, 'E.24': {}}
    M = {'E.20': {}, 'E.21': {}, 'E.23': {}}
    for r in E['E20']:
        desc = tex_text(r['comparison']) + mk(r['bitwise_twin_row'], 't') + mk(r['not_unit_neighbour'], 'n') \
            + mk(r['increment_row'], '\\Delta')
        ev = (f"{r['eval_ref']}{mk(r['eval_ref_uncertified'], 'u')}{mk(r['eval_ref_flagged'], 'f')} / "
              f"{r['eval_other']}{mk(r['eval_other_uncertified'], 'u')}{mk(r['eval_other_flagged'], 'f')}")
        R['E.20'][r['no']] = [r['no'], desc, ev, tex_num(r['delta_gross_kEUR']), tex_num(r['threshold_or_bar_kEUR']),
                              tex_num(r['multiple_gross']), tex_text(r['verdict_gross']), tex_num(r['delta_net_kEUR']),
                              tex_num(r['multiple_net']), tex_text(r['verdict_net'])]
        M['E.20'][r['no']] = {'desc': sorted((['b'] * len([x for x in r['over_budget_plans'].split('; ') if x])
                                              + (['t'] if r['bitwise_twin_row'] == 'yes' else [])
                                              + (['n'] if r['not_unit_neighbour'] == 'yes' else [])
                                              + (['Delta'] if r['increment_row'] == 'yes' else []))),
                              'over_budget': r['over_budget'], 'plans': r['over_budget_plans']}
    for r in E['E21']:
        st = tex_text(r['status']) + mk(r['flagged'], 'f') + mk(r['bitwise_twin'], 't') + mk(r['superseded'], 's')
        R['E.21'][r['no']] = [r['no'], tex_text(r['plan']), tex_num(r['year']), tex_text(r['condition']), st,
                              tex_num(r['k0']), tex_num(r['kstar_or_end']), tex_num(r['range_over_tau']),
                              tex_num(r['band_kEUR']), tex_num(r['gap_kEUR']), tex_num(r['slack_kEUR']),
                              tex_num(r['non_clean_cycles_after_k0']), tex_num(r['replay_bitwise_through']),
                              tex_text(r['rule'])]
        M['E.21'][r['no']] = {'plan': ['b'] if r['over_budget'] == 'yes' else [],
                              'status': sorted([m for m, c in (('f', 'flagged'), ('t', 'bitwise_twin'), ('s', 'superseded'))
                                                if r[c] == 'yes'])}
    for r in E['E22']:
        R['E.22'][r['eval']] = [tex_text(r['nodes']), tex_num(r['year']), r['eval'], tex_num(r['delta_kEUR']),
                                tex_num(r['threshold_kEUR']), tex_num(r['multiple'])]
    for r in E['E23']:
        start = tex_text(r['start']) + mk(r['reported_start'], 'b')
        key = f"{r['arrangement']}|{tex_text(r['start'])}"
        R['E.23'][key] = [r['arrangement'], start, tex_num(r['Q_kEUR'], thousands=True), tex_num(r['nrf_exceedances_n']),
                          tex_num(r['nrf_largest_excess_pu']), tex_num(r['consistency_pass_kEUR']),
                          tex_num(r['curtailment_TN_GWh']), tex_num(r['curtailment_DN_GWh'])]
        M['E.23'][key] = ['b'] if r['reported_start'] == 'yes' else []
    for r in E['E24']:
        R['E.24'][r['eval']] = [r['eval'], tex_text(r['plan']), tex_num(r['year']), tex_text(r['condition']),
                                tex_text(r['cause']), tex_num(r['gap_kEUR']), tex_num(r['share_n5_pct']),
                                tex_num(r['share_n7_pct']), tex_num(r['share_n9_pct']),
                                tex_num(r['pf_primal_residual_ratio']), tex_text(r['lapse_resets'])]
    return R, M


def synth_lines(E, R):
    """A minimal LaTeX document holding the reconstructed tables, in the layout the W180a parsers read."""
    N = {r['item']: r['value'] for r in E['notes']}
    L = []
    for tab, label, ncol, key in (('E.21', 'tab:appE_evaluations', 14, 'E21'), ('E.20', 'tab:appE_claims', 10, 'E20')):
        L.append(f'\\label{{{label}}}\\\\')
        grp = None
        for r in E[key]:
            if r['group'] != grp:
                grp = r['group']
                L.append(f'\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{({grp}) group}}}}\\\\[1pt]')
            L.append(' & '.join(R[tab][r['no']]) + ' \\\\')
        L.append(f'\\multicolumn{{{ncol}}}{{@{{}}p{{\\linewidth}}@{{}}}}{{\\textit{{Note:}} reconstructed}}\\\\')
        L.append('\\end{longtable}}')
    L += ['\\label{tab:appE_neighbours}', '\\midrule'] + [' & '.join(c) + ' \\\\' for c in R['E.22'].values()]
    L += ['\\bottomrule', '\\end{tabular}',
          (f"\\textit{{Note:}} The superseded first certificate of the 2025 node-5 neighbour (evaluation~16) gave "
           f"{N['eval16_superseded_delta_kEUR']}~k\\euro{{}} ({N['eval16_superseded_multiple']}$\\times$).")]
    L += ['\\label{tab:appE_benchmark}', '\\midrule'] + [' & '.join(c) + ' \\\\' for c in R['E.23'].values()]
    L += ['\\bottomrule', '\\end{tabular}',
          (f"\\textit{{Note:}} spread over the starts {N['spread_passive_kEUR']}~k\\euro{{}} (passive) and "
           f"{N['spread_price_taker_kEUR']}~k\\euro{{}} (price-taker); reproducibility band of the coordinated evaluation "
           f"{N['coordinated_reproducibility_band_kEUR']}~k\\euro{{}}. Without any interface rule, from the cold start, the "
           f"TN cannot accept the DN exchange in {N['sweep_passive_blocks_tn_cannot_accept']} of 12 blocks "
           f"({N['sweep_passive_hours']}~h; {N['sweep_passive_failing_blocks']}) under the passive arrangement and in "
           f"{N['sweep_price_taker_blocks_tn_cannot_accept']} of 12 ({N['sweep_price_taker_hours']}~h; "
           f"{N['sweep_price_taker_failing_blocks'].replace('; ', ', ')}) under the price-taker arrangement.")]
    L += ['\\label{tab:appE_gap}', '\\midrule'] + [' & '.join(c) + ' \\\\' for c in R['E.24'].values()]
    L += ['\\bottomrule', '\\end{tabular}']
    return L


def frozen_ctx():
    """W183h's frozen_ctx (p515_s53_w183h_round8.py), restated: the frozen JSON, every W180a input and the conditions."""
    J = {k: A._json(v) for k, v in A.INPUTS.items() if v.endswith('.json')}
    T = J['FROZEN_JSON']['tables']
    ALL = dict(T['cells'])
    ALL.update(T['cells_appended_w160'])
    for k, c in ALL.items():
        c.setdefault('cell', k)
    return J, T, ALL, A.cell_conditions(J, ALL)


def v1_frozen(E, FZ):
    J, T, ALL, COND = FZ
    R, _M = recon_E(E)
    res = A.table_check(synth_lines(E, R), ALL, COND, J, T)
    tot = {'entries': sum(s['entries'] for s in res['summary'].values()),
           'MATCH': sum(s['MATCH'] for s in res['summary'].values()),
           'MISMATCH': sum(s['MISMATCH'] for s in res['summary'].values()),
           'not_frozen_agrees': sum(s['NOT_FROZEN_AGREES'] for s in res['summary'].values()),
           'not_frozen_disagrees': sum(s['NOT_FROZEN_DISAGREES'] for s in res['summary'].values())}
    idmap_ok = {int(r['no']): r['cell_id'] for r in E['E21']} == res['idmap']
    claims_ok = [r['claim_id'] for r in E['E20']] == [x['claim'] for x in res['E20']]
    ids22 = all(r['cell_id'] == res['idmap'].get(int(r['eval'])) for r in E['E22'])
    ids24 = all(r['cell_id'] == res['idmap'].get(int(r['eval'])) for r in E['E24'])
    ids20 = all(r['eval_ref_cell'] == res['idmap'].get(int(r['eval_ref'])) and
                r['eval_other_cell'] == res['idmap'].get(int(r['eval_other'])) for r in E['E20'])
    keys21 = all(ALL[r['cell_id']]['eval_key'].startswith(r['eval_key']) and
                 ALL[r['cell_id']]['candidate_key'].startswith(r['candidate_key']) and r['eval_key'] and r['candidate_key']
                 for r in E['E21'])
    # the four E.20 note numbers (not part of the W180a count)
    notes = {r['item']: r['value'] for r in E['notes']}
    claim = {c['claim_id']: c for c in T['claims']}
    row = {r['no']: r for r in E['E20']}
    n20 = []
    for no, pre in (('3', 'row3'), ('26', 'row26')):
        uf = claim[row[no]['claim_id']]['uncertified_form_beside_A64_ruling4']
        a1, v1 = A.at_print(notes[f'{pre}_uncertified_form_bar_kEUR'], uf['bar'], 1000.0)
        a2, v2 = A.at_print(notes[f'{pre}_uncertified_form_multiple'], uf['multiple_Q'])
        n20.append({'row': no, 'claim': row[no]['claim_id'], 'printed': [notes[f'{pre}_uncertified_form_bar_kEUR'],
                    notes[f'{pre}_uncertified_form_multiple']], 'frozen': [v1, v2], 'verdict': uf['verdict'],
                    'status': 'MATCH' if a1 and a2 and uf['verdict'] == 'determinate' else 'MISMATCH'})
    return {'summary': res['summary'], 'totals': tot, 'bad': res['bad'], 'mapping_problems': res['mapping_problems'],
            'idmap_equals_cell_id_column': idmap_ok, 'claim_ids_equal_check_mapping': claims_ok,
            'e20_eval_cells_equal_mapping': ids20, 'e22_cell_ids_equal_mapping': ids22, 'e24_cell_ids_equal_mapping': ids24,
            'e21_instance_keys_are_frozen_key_prefixes': keys21, 'e20_note_numbers': n20}


def v1_holds(v):
    t = v['totals']
    return (t['entries'] == EXPECTED['entries'] and t['MATCH'] == EXPECTED['MATCH'] and t['MISMATCH'] == 0
            and t['not_frozen_agrees'] == EXPECTED['not_frozen_agrees'] and t['not_frozen_disagrees'] == 0
            and not v['mapping_problems'] and {k: s['entries'] for k, s in v['summary'].items()} == EXPECTED['per_table']
            and v['idmap_equals_cell_id_column'] and v['claim_ids_equal_check_mapping'] and v['e20_eval_cells_equal_mapping']
            and v['e22_cell_ids_equal_mapping'] and v['e24_cell_ids_equal_mapping']
            and v['e21_instance_keys_are_frozen_key_prefixes'] and all(x['status'] == 'MATCH' for x in v['e20_note_numbers']))


# ======================================================================================================================
#  V2 / V3: against the manuscript and W182d
# ======================================================================================================================
def v2_manuscript(E, main_lines):
    R, M = recon_E(E)
    raw = A.raw_tables(main_lines)
    n_cells, bad, mark_bad = 0, [], []
    for t in ('E.20', 'E.21', 'E.22', 'E.23', 'E.24'):
        mrows = raw[t]['rows']
        if list(R[t]) != list(mrows):
            bad.append({'table': t, 'row_keys_supplement': list(R[t]), 'row_keys_main': list(mrows)})
            continue
        for k, cells in R[t].items():
            mc = mrows[k]['cells']
            if len(mc) != len(cells):
                bad.append({'table': t, 'row': k, 'n_cells': [len(cells), len(mc)]})
                continue
            for j, (s, m) in enumerate(zip(cells, mc)):
                if t == 'E.23' and j == 0 and m == '':
                    continue      # the printed arrangement label is not repeated; the row key carries it
                n_cells += 1
                if A.strip_markers(s)[0] != A.strip_markers(m)[0]:
                    bad.append({'table': t, 'row': k, 'col': j, 'supplement': s, 'main': m})
            # marks
            if t == 'E.20':
                got = sorted(A.strip_markers(mc[1])[1])
                frags = re.findall(r'([0-9.]+/[0-9.]+)\$\^\{b\}\$', mc[1])
                exp_plans = [x.split(': ', 1)[1] for x in M[t][k]['plans'].split('; ') if x]
                if got != M[t][k]['desc'] or frags != exp_plans or (M[t][k]['over_budget'] == 'yes') != bool(frags):
                    mark_bad.append({'table': t, 'row': k, 'main_marks': got, 'supplement_marks': M[t][k]['desc'],
                                     'main_b_plans': frags, 'supplement_b_plans': exp_plans})
                ev_m = sorted(A.strip_markers(mc[2].split('/')[0])[1]), sorted(A.strip_markers(mc[2].split('/')[1])[1])
                ev_s = sorted(A.strip_markers(cells[2].split('/')[0])[1]), sorted(A.strip_markers(cells[2].split('/')[1])[1])
                if ev_m != ev_s:
                    mark_bad.append({'table': t, 'row': k, 'eval_marks_main': ev_m, 'eval_marks_supplement': ev_s})
            elif t == 'E.21':
                gp, gs = sorted(A.strip_markers(mc[1])[1]), sorted(A.strip_markers(mc[4])[1])
                if gp != M[t][k]['plan'] or gs != M[t][k]['status']:
                    mark_bad.append({'table': t, 'row': k, 'main': [gp, gs], 'supplement': [M[t][k]['plan'], M[t][k]['status']]})
            elif t == 'E.23':
                if sorted(A.strip_markers(mc[1])[1]) != M[t][k]:
                    mark_bad.append({'table': t, 'row': k, 'main': A.strip_markers(mc[1])[1], 'supplement': M[t][k]})
            elif any(A.strip_markers(c)[1] for c in mc):
                mark_bad.append({'table': t, 'row': k, 'main_has_marks': True})
    # E.23: the printed arrangement labels, filled down, equal the supplement's arrangement column
    arm, labels = '', []
    for k in raw['E.23']['rows']:
        c0 = raw['E.23']['rows'][k]['cells'][0]
        arm = c0 or arm
        labels.append(arm)
    arm_ok = labels == [r['arrangement'] for r in E['E23']]
    declared = [int(r['eval']) for r in E['E24'] if r['over_budget'] == 'yes']
    return {'cells_compared': n_cells, 'cell_differences': bad, 'mark_differences': mark_bad,
            'e23_arrangement_fill_down_equal': arm_ok,
            'e24_over_budget_declared_difference': {'evals_flagged_in_supplement': declared,
                                                    'expected_W183h': E24_DECLARED_OVER_BUDGET,
                                                    'printed_E24_has_no_budget_mark': True,
                                                    'as_expected': declared == E24_DECLARED_OVER_BUDGET}}


def v2_holds(v):
    return (not v['cell_differences'] and not v['mark_differences'] and v['e23_arrangement_fill_down_equal']
            and v['e24_over_budget_declared_difference']['as_expected'])


def v3_budget(E, w182d):
    ob = {e['eval'] for e in w182d['A8_1_budget']['over_budget_evaluations']}
    e21 = sorted(int(r['no']) for r in E['E21'] if r['over_budget'] == 'yes')
    e24 = sorted(int(r['eval']) for r in E['E24'] if r['over_budget'] == 'yes')
    e24_exp = sorted(int(r['eval']) for r in E['E24'] if int(r['eval']) in ob)
    e20 = []
    for r in E['E20']:
        n_ob = len({e for e in (int(r['eval_ref']), int(r['eval_other'])) if e in ob})
        n_pl = len([x for x in r['over_budget_plans'].split('; ') if x])
        if (r['over_budget'] == 'yes') != (n_ob > 0) or n_pl != n_ob:
            e20.append(r['no'])
    return {'w182d_over_budget_evals': sorted(ob), 'e21_flagged': e21, 'e21_equal': e21 == sorted(ob),
            'e24_flagged': e24, 'e24_equal': e24 == e24_exp, 'e20_rows_inconsistent': e20,
            'holds': e21 == sorted(ob) and e24 == e24_exp and not e20}


# ======================================================================================================================
#  V5: Appendices B-D against the case files (independent reader)
# ======================================================================================================================
def xlsx_rows(rel, sheet):
    wb = openpyxl.load_workbook(os.path.join(REPO, rel), read_only=True, data_only=True)
    rows = [r for r in wb[sheet].iter_rows(values_only=True)]
    wb.close()
    hdr = list(rows[0])
    while hdr and hdr[-1] is None:
        hdr.pop()
    body = [list(r[:len(hdr)]) for r in rows[1:] if any(v is not None for v in r)]
    return hdr, body, sum(1 for r in rows[1:] if not any(v is not None for v in r))


def jload(rel):
    with open(os.path.join(REPO, rel), encoding='utf-8') as h:
        return json.load(h)


class Cmp:
    def __init__(self):
        self.n, self.bad, self.rows = 0, [], 0

    def num(self, where, s, v):
        self.n += 1
        try:
            ok = (s == '' and v is None) or (v is not None and not isinstance(v, bool) and float(s) == float(v))
        except ValueError:
            ok = False
        if not ok:
            self.bad.append({'where': where, 'supplement': s, 'source': v})

    def txt(self, where, s, v):
        self.n += 1
        if s != v:
            self.bad.append({'where': where, 'supplement': s, 'source': v})


def v5_case_files(BD):
    C = Cmp()
    srcs = {}

    def profile(fname, rows, rel, sheet, n_keys, lead, filt=None):
        hdr, body, n_blank = xlsx_rows(rel, sheet)
        srcs[f'{rel}:{sheet}'] = {'rows': len(body), 'blank_rows_skipped': n_blank}
        if [int(h) for h in hdr[n_keys:]] != list(range(24)):
            C.bad.append({'where': f'{rel}:{sheet}', 'header': hdr})
            return
        if len(rows) != len(body):
            C.bad.append({'where': f'{fname} vs {rel}:{sheet}', 'rows': [len(rows), len(body)]})
            return
        for i, (r, b) in enumerate(zip(rows, body)):
            C.rows += 1
            for j, key in enumerate(lead):
                v = b[j]
                if isinstance(v, str):
                    C.txt(f'{fname} row {i + 1} {key}', r[key], v)
                else:
                    C.num(f'{fname} row {i + 1} {key}', r[key], v)
            for h in range(24):
                C.num(f'{fname} row {i + 1} h{h:02d}', r[f'h{h:02d}'], b[n_keys + h])

    mk = os.path.join(DATA, 'MarketData', 'SRP1_market_data.xlsx')
    B = BD['B_market_prices.csv']
    for price, sheet in (('energy', 'Energy'), ('flexibility', 'Flexibility')):
        rows = [r for r in B if r['price'] == price]
        profile('B_market_prices.csv', rows, mk, sheet, 2, ['season', 'scenario'])
    if {r['price'] for r in B} != {'energy', 'flexibility'}:
        C.bad.append({'where': 'B_market_prices.csv', 'prices': sorted({r['price'] for r in B})})
    profile('C_tn_res_profiles.csv', BD['C_tn_res_profiles.csv'], os.path.join(DATA, 'case9', 'case9_operational_data.xlsx'),
            'Pg', 3, ['gen_type', 'season', 'scenario'])

    def res_gens(fname, rows, net):
        years = STATE['cap_years']
        js = {y: jload(os.path.join(DATA, net, f'{net}_{y}.json')) for y in years}
        src_ids = [g['gen_id'] for g in js[2025]['generators'] if g['type'] in ('WIND', 'PV')]
        if [int(r['generator_id']) for r in rows] != src_ids:
            C.bad.append({'where': f'{fname} {net}', 'ids': [[r['generator_id'] for r in rows], src_ids]})
            return
        caps = [k for k in rows[0] if k.startswith('capacity_')]
        if caps != [f'capacity_{y}_MW' for y in years]:
            C.bad.append({'where': f'{fname} {net} capacity columns', 'got': caps, 'expected_years': list(years)})
            return
        for r in rows:
            C.rows += 1
            for y in years:
                g = next(g for g in js[y]['generators'] if g['gen_id'] == int(r['generator_id']))
                C.num(f'{fname} {net} gen {r["generator_id"]} {y}', r[f'capacity_{y}_MW'], g['Pmax'])
                C.num(f'{fname} {net} gen {r["generator_id"]} node {y}', r['node_id'], g['bus'])
                C.txt(f'{fname} {net} gen {r["generator_id"]} type {y}', TYPE_CODE.get(r['type']), g['type'])
    res_gens('C_tn_res_generators.csv', BD['C_tn_res_generators.csv'], 'case9')

    j = {n: jload(os.path.join(DATA, n, f'{n}_2025.json')) for n, _k in ADNS}
    a1 = j['case33_1']
    if [int(r['bus_id']) for r in BD['D_ieee33_buses.csv']] != [b['bus_i'] for b in a1['nodes']]:
        C.bad.append({'where': 'D_ieee33_buses.csv', 'ids': 'differ'})
    else:
        for r, b in zip(BD['D_ieee33_buses.csv'], a1['nodes']):
            C.rows += 1
            for col, key in (('bus_type_code', 'type'), ('g_pu', 'Gs'), ('b_pu', 'Bs'), ('v_base_kV', 'baseKV'),
                             ('v_max_pu', 'Vmax'), ('v_min_pu', 'Vmin')):
                C.num(f'D_ieee33_buses.csv bus {b["bus_i"]} {col}', r[col], b[key])
            C.num(f'D_ieee33_buses.csv bus {b["bus_i"]} bus_type', str(BUS_LABEL.get(r['bus_type'])), b['type'])
            for n, _k in ADNS[1:]:
                if j[n]['nodes'] != a1['nodes']:
                    C.bad.append({'where': f'{n} nodes differ from case33_1'})
    brs = {n: {x['branch_id']: (e, x) for e in ('transformers', 'lines') for x in j[n][e]} for n, _k in ADNS}
    if [int(r['branch_id']) for r in BD['D_ieee33_branches.csv']] != sorted(brs['case33_1']):
        C.bad.append({'where': 'D_ieee33_branches.csv', 'ids': 'differ'})
    else:
        for r in BD['D_ieee33_branches.csv']:
            C.rows += 1
            e, x = brs['case33_1'][int(r['branch_id'])]
            C.txt(f'branch {r["branch_id"]} element', r['element'], {'transformers': 'transformer', 'lines': 'line'}[e])
            for col, key in (('from_bus', 'fbus'), ('to_bus', 'tbus'), ('r_pu', 'r'), ('x_pu', 'x'), ('b_sh_pu', 'b')):
                for n, _k in ADNS:
                    C.num(f'branch {r["branch_id"]} {col} {n}', r[col], brs[n][int(r['branch_id'])][1][key])
            for n, k in ADNS:
                C.num(f'branch {r["branch_id"]} rating {n}', r[f'rating_adn_node{k}_MVA'], brs[n][int(r['branch_id'])][1]['rating'])
    for r, (n, k) in zip(BD['D_ieee33_tn_connection.csv'], ADNS):
        C.rows += 1
        g = [g for g in j[n]['generators'] if g['type'] == 'REF']
        C.txt(f'tn_connection {n}', (r['adn_node'], r['network']), (str(k), n))
        if len(g) != 1:
            C.bad.append({'where': f'{n}: {len(g)} REF generators'})
            continue
        for col, key in (('generator_id', 'gen_id'), ('node_id', 'bus'), ('p_max_MW', 'Pmax'), ('p_min_MW', 'Pmin'),
                         ('q_max_MVAr', 'Qmax'), ('q_min_MVAr', 'Qmin'), ('v_set_pu', 'Vg')):
            C.num(f'tn_connection {n} {col}', r[col], g[0][key])
    if len(BD['D_ieee33_tn_connection.csv']) != 3:
        C.bad.append({'where': 'D_ieee33_tn_connection.csv rows'})
    chars = {}
    for n, k in ADNS:
        hdr, body, _nb = xlsx_rows(os.path.join(DATA, n, f'{n}_operational_data.xlsx'), 'Characterization')
        if hdr[:4] != ['LoadID', 'Pc', 'Qc', 'FL Ratio']:
            C.bad.append({'where': f'{n} Characterization header {hdr}'})
        chars[k] = {int(b[0]): b for b in body}
    loads = {ld['load_id']: ld for ld in a1['loads']}
    if [int(r['load_id']) for r in BD['D_ieee33_loads.csv']] != [ld['load_id'] for ld in a1['loads']] \
            or sorted(loads) != sorted(chars[5]):
        C.bad.append({'where': 'D_ieee33_loads.csv ids'})
    else:
        for r in BD['D_ieee33_loads.csv']:
            C.rows += 1
            lid = int(r['load_id'])
            C.num(f'load {lid} bus', r['bus_id'], loads[lid]['bus'])
            for n, k in ADNS:
                C.num(f'load {lid} fl_ratio {n}', r['fl_ratio'], chars[k][lid][3])
                C.num(f'load {lid} pc {n}', r[f'pc_base_adn_node{k}_MW'], chars[k][lid][1])
                C.num(f'load {lid} qc {n}', r[f'qc_base_adn_node{k}_MVAr'], chars[k][lid][2])
    for n, k in ADNS:
        res_gens('D_adn_res_generators.csv', [r for r in BD['D_adn_res_generators.csv'] if r['adn_node'] == str(k)
                                              and r['network'] == n], n)
        xl = os.path.join(DATA, n, f'{n}_operational_data.xlsx')
        profile('D_adn_res_profiles.csv', [r for r in BD['D_adn_res_profiles.csv'] if r['adn_node'] == str(k) and r['network'] == n],
                xl, 'Pg', 3, ['gen_type', 'season', 'scenario'])
        for q in ('Pc', 'Qc'):
            profile('D_adn_load_profiles.csv', [r for r in BD['D_adn_load_profiles.csv'] if r['adn_node'] == str(k)
                                                and r['network'] == n and r['quantity'] == q],
                    xl, q, 3, ['load_id', 'season', 'scenario'])
        profile('D_adn_flexibility_profiles.csv', [r for r in BD['D_adn_flexibility_profiles.csv'] if r['adn_node'] == str(k)
                                                   and r['network'] == n], xl, 'Flex', 3, ['type', 'season', 'scenario'])
    covered = {'D_adn_res_generators.csv': len(BD['D_adn_res_generators.csv']),
               'D_adn_res_profiles.csv': len(BD['D_adn_res_profiles.csv']),
               'D_adn_load_profiles.csv': len(BD['D_adn_load_profiles.csv']),
               'D_adn_flexibility_profiles.csv': len(BD['D_adn_flexibility_profiles.csv'])}
    exp_cov = {'D_adn_res_generators.csv': 12, 'D_adn_res_profiles.csv': 72, 'D_adn_load_profiles.csv': 2304,
               'D_adn_flexibility_profiles.csv': 108}
    if covered != exp_cov:
        C.bad.append({'where': 'row coverage', 'got': covered, 'expected': exp_cov})
    return {'cells_compared': C.n, 'rows_compared': C.rows, 'differences': C.bad[:50], 'n_differences': len(C.bad),
            'xlsx_sources': srcs}


# ======================================================================================================================
#  V6: Appendices C-D against the printed tables at a87e195
# ======================================================================================================================
def printed_rows(lines, label):
    il = next(i for i, ln in enumerate(lines) if f'\\label{{{label}}}' in ln)
    i0 = max(i for i in range(il) if '\\begin{table}' in lines[i])
    out = []
    for i in range(i0, il):
        t = lines[i].strip()
        if t.endswith('\\\\') and re.match(r'^\d', t):
            out.append((i + 1, A.row_cells(t)))
    return out


def groups(cells, w):
    out, i = [], 0
    while i < len(cells):
        out.append(cells[i:i + w])
        i += w
        if i < len(cells) and cells[i] == '':
            i += 1
    return out


def v6_printed(BD, lines):
    C = Cmp()
    diffs_note = []

    def num(where, p, v):
        C.n += 1
        ok, vv = A.at_print(p.replace('\\%', ''), v)
        if not ok:
            C.bad.append({'where': where, 'printed': p, 'supplement_at_print': vv})

    def txt(where, p, v):
        C.n += 1
        if p != v:
            C.bad.append({'where': where, 'printed': p, 'supplement': v})

    def gens(label, rows):
        pr = printed_rows(lines, label)
        if len(pr) != len(rows):
            C.bad.append({'where': label, 'rows': [len(pr), len(rows)]})
            return
        for (ln, c), r in zip(pr, rows):
            txt(f'{label} l.{ln} id', c[0], r['generator_id'])
            txt(f'{label} l.{ln} node', c[1], r['node_id'])
            txt(f'{label} l.{ln} type', c[2], r['type'])
            for p, y in zip(c[3:], PRINTED_YEARS):
                num(f'{label} l.{ln} {y}', p, float(r[f'capacity_{y}_MW']))
    gens('tab:cs3_tn_res_generators', BD['C_tn_res_generators.csv'])
    for n, k in ADNS:
        gens(f'tab:cs3_adn_node_{k}_res_generators', [r for r in BD['D_adn_res_generators.csv'] if r['adn_node'] == str(k)])
    bus = {r['bus_id']: r for r in BD['D_ieee33_buses.csv']}
    seen = []
    for ln, c in printed_rows(lines, 'tab:cs1_ieee33_buses'):
        for g in groups(c, 7):
            r = bus[g[0]]
            seen.append(g[0])
            txt(f'bus {g[0]} type', g[1], r['bus_type'])
            for p, col in zip(g[2:], ('g_pu', 'b_pu', 'v_base_kV', 'v_max_pu', 'v_min_pu')):
                num(f'bus {g[0]} {col}', p, float(r[col]))
    if sorted(seen, key=int) != sorted(bus, key=int):
        C.bad.append({'where': 'buses printed set'})
    br = {r['branch_id']: r for r in BD['D_ieee33_branches.csv']}
    seen = []
    for ln, c in printed_rows(lines, 'tab:cs1_ieee33_branches'):
        for g in groups(c, 7):
            r = br[g[0]]
            seen.append(g[0])
            txt(f'branch {g[0]} from', g[1], r['from_bus'])
            txt(f'branch {g[0]} to', g[2], r['to_bus'])
            for p, col in zip(g[3:], ('r_pu', 'x_pu', 'b_sh_pu', 'rating_adn_node5_MVA')):
                num(f'branch {g[0]} {col}', p, float(r[col]))
    if sorted(seen, key=int) != sorted(br, key=int):
        C.bad.append({'where': 'branches printed set'})
    pr = printed_rows(lines, 'tab:cs1_ieee33_generators')
    tn = {r['adn_node']: r for r in BD['D_ieee33_tn_connection.csv']}
    per_adn = {}
    for k in ('5', '7', '9'):
        r = tn[k]
        ok = []
        for p, col in zip(pr[0][1][2:], ('p_max_MW', 'p_min_MW', 'q_max_MVAr', 'q_min_MVAr', 'v_set_pu')):
            ok.append(A.at_print(p, float(r[col]))[0])
        per_adn[k] = all(ok) and pr[0][1][0] == r['generator_id'] and pr[0][1][1] == r['node_id']
    for p, col in zip(pr[0][1], ('generator_id', 'node_id', 'p_max_MW', 'p_min_MW', 'q_max_MVAr', 'q_min_MVAr', 'v_set_pu')):
        if col in ('generator_id', 'node_id'):
            txt(f'tn_connection {col}', p, tn['5'][col])
        else:
            num(f'tn_connection {col} (ADN node 5)', p, float(tn['5'][col]))
    if not all(per_adn.values()):
        diffs_note.append({'table': 'tab:cs1_ieee33_generators', 'printed_row_equals_adn': per_adn,
                           'note': 'the caption calls the table common to all ADNs; the case files differ by ADN'})
    loads = {r['load_id']: r for r in BD['D_ieee33_loads.csv']}
    seen = []
    for ln, c in printed_rows(lines, 'tab:cs1_ieee33_loads'):
        for g in groups(c, 3):
            r = loads[g[0]]
            seen.append(g[0])
            txt(f'load {g[0]} bus', g[1], r['bus_id'])
            num(f'load {g[0]} FL ratio %', g[2], 100.0 * float(r['fl_ratio']))
    if sorted(seen, key=int) != sorted(loads, key=int):
        C.bad.append({'where': 'loads printed set'})
    return {'cells_compared': C.n, 'differences': C.bad, 'n_differences': len(C.bad), 'observations': diffs_note}


# ======================================================================================================================
#  V7: README placeholder
# ======================================================================================================================
def v7_readme(members, version=1, rec=None):
    name = 'README_PLACEHOLDER.md' if version == 1 else 'README.md'
    if name not in members:
        return {'entry': name, 'holds': False, 'problem': f'{name} absent'}
    rd = members[name].decode('utf-8')
    sections = re.split(r'^### `([^`]+)`$', rd, flags=re.M)
    cols = {sections[i]: re.findall(r'^\| `([^`]+)` \|', sections[i + 1], flags=re.M) for i in range(1, len(sections), 2)}
    csvs = {n: read_csv(b)[0] for n, b in members.items() if n.endswith('.csv')}
    probs = [n for n in csvs if cols.get(n) != csvs[n]] + [n for n in cols if n not in csvs]
    out = {'entry': name, 'files_with_column_table': len(cols), 'csv_files': len(csvs), 'header_mismatches': probs}
    if version == 1:
        marks = ['[EXPERT PROSE PLACEHOLDER', '[PLACEHOLDER: tau]', '[PLACEHOLDER: objective convention]',
                 '[PLACEHOLDER: certification rule parameters]',
                 'Q: gross operational cost, contracted interface settlement excluded.', repr(SC6.TAU)]
        missing = [m for m in marks if m not in rd]
        out.update({'placeholders_missing': missing, 'holds': not probs and not missing})
        return out
    prose_rel = readme_prose_rel(version)
    with open(os.path.join(REPO, prose_rel), 'rb') as h:
        prose = h.read()
    committed = subprocess.run(['git', 'show', f'HEAD:{prose_rel}'], capture_output=True, cwd=REPO).stdout
    rmeta = (rec or {}).get('readme', {})
    required = ['Q: gross operational cost, contracted interface settlement excluded.', repr(SC6.TAU),
                f'## Generated section (supplement version {version})']
    missing = [m for m in required if m not in rd]
    out.update({'prose_file': prose_rel, 'record_prose_file': rmeta.get('prose_prepended'), 'prose_sha256': _sha(prose), 'prose_equals_HEAD': prose == committed,
                'record_prose_sha256': rmeta.get('prose_sha256'),
                'record_prose_sha_equal': rmeta.get('prose_sha256') == _sha(prose),
                'prose_prefix_equal': members[name][:len(prose)] == prose,
                'placeholder_entry_absent': 'README_PLACEHOLDER.md' not in members,
                'placeholder_marks_found': len(re.findall(r'PLACEHOLDER', rd)),
                'generated_required_missing': missing})
    out['holds'] = (not probs and out['prose_equals_HEAD'] and out['record_prose_sha_equal'] and out['prose_prefix_equal']
                    and out['record_prose_file'] == prose_rel and out['placeholder_entry_absent'] and out['placeholder_marks_found'] == 0 and not missing)
    return out


# ======================================================================================================================
#  V8: the RES-capacity CSVs reproduce the paper's Table 2 (version >= 2)
# ======================================================================================================================
def v8_table2(BD, lines_by_source):
    out = {'sources': {}, 'differences': [], 'cells_compared': 0}
    C_rows, D_rows = BD['C_tn_res_generators.csv'], BD['D_adn_res_generators.csv']
    tech = {'Wind': 'Wind', 'Solar PV': 'Solar PV'}

    def total(net, tch, y):
        rows = C_rows if net == 'TN' else [r for r in D_rows if r['adn_node'] == net]
        return sum(float(r[f'capacity_{y}_MW']) for r in rows if r['type'] == tch), len([r for r in rows if r['type'] == tch])
    for src, lines in lines_by_source.items():
        i0, i1 = A.table_body(lines, TABLE2_LABEL, '\\end{tabular}')
        body = lines[i0:i1]
        hdr = [A.row_cells(ln) for ln in body if re.match(r'^\s*& & \d{4}', ln)]
        mid = next(i for i, ln in enumerate(body) if ln.strip() == '\\midrule')
        rows, net = [], None
        for ln in body[mid + 1:]:
            t = ln.strip()
            if not t.endswith('\\\\') or t in ('\\midrule', '\\bottomrule'):
                continue
            c = A.row_cells(t)
            if c[0]:
                m = re.fullmatch(r'ADN at TN node~(\d)', c[0])
                net = 'TN' if c[0] == 'TN' else (m.group(1) if m else None)
            rows.append((net, c[1], c[2:]))
        printed = []
        for net_, tch, vals in rows:
            for y, pv in zip(TABLE2_YEARS, vals):
                out['cells_compared'] += 1
                v, n = total(net_, tech.get(tch, tch), y)
                ok = net_ is not None and n > 0 and A.at_print(pv, v)[0]
                printed.append({'network': net_, 'technology': tch, 'year': y, 'printed': pv, 'supplement_sum': v,
                                'generators': n, 'ok': ok})
                if not ok:
                    out['differences'].append({'source': src, 'network': net_, 'technology': tch, 'year': y,
                                               'printed': pv, 'supplement_sum': v})
        out['sources'][src] = {'header_years': hdr[0][2:] if hdr else None, 'rows': len(rows), 'cells': printed,
                               'header_ok': bool(hdr) and hdr[0][2:] == list(TABLE2_YEARS), 'rows_ok': len(rows) == 8,
                               'sentence_printed': any(TABLE2_SENTENCE in ln for ln in lines)}
    viol = []
    for fname, rows in (('C_tn_res_generators.csv', C_rows), ('D_adn_res_generators.csv', D_rows)):
        for r in rows:
            for a, bs in (('2025', ('2028',)), ('2030', ('2031', '2034')), ('2035', ('2037',))):
                for b in bs:
                    if float(r[f'capacity_{a}_MW']) != float(r[f'capacity_{b}_MW']):
                        viol.append(f'{fname} {r.get("network", "case9")} gen {r["generator_id"]} {a} != {b}')
    out['multi_scenario_sentence_violations'] = viol
    out['holds'] = (not out['differences'] and not viol
                    and all(v['header_ok'] and v['rows_ok'] and v['sentence_printed'] for v in out['sources'].values()))
    return out


# ======================================================================================================================
#  V9: every entry against the predecessor zip (version >= 2)
# ======================================================================================================================
def csv_project(b, header):
    """The CSV bytes restricted to the given columns, written as the generator writes (QUOTE_MINIMAL, '\\n')."""
    rows = list(csv.reader(io.StringIO(b.decode('utf-8'))))
    idx = [rows[0].index(h) for h in header]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n', quoting=csv.QUOTE_MINIMAL)
    for r in rows:
        w.writerow([r[i] for i in idx])
    return buf.getvalue().encode('utf-8')


def load_predecessor(rec):
    pred = rec.get('predecessor') or {}
    zpath = os.path.join(REPO, os.path.dirname(pred['record']), pred['zip'])
    with open(zpath, 'rb') as h:
        zb = h.read()
    with open(os.path.join(REPO, pred['record']), encoding='utf-8') as h:
        prec = json.load(h)
    z = zipfile.ZipFile(io.BytesIO(zb))
    return pred, zpath, zb, prec, {n: z.read(n) for n in z.namelist()}


def v9_predecessor(members, PRED, version=2):
    pred, zpath, zb, prec, old = PRED
    declared = V9_DECLARED_BY_VERSION[version]
    res_added = V9_RES_COLUMNS_ADDED_BY_VERSION[version]
    names = sorted(set(members) | set(old))
    same = [n for n in names if n in members and n in old and members[n] == old[n]]
    changed = [n for n in names if n in members and n in old and members[n] != old[n]]
    added = [n for n in names if n in members and n not in old]
    removed = [n for n in names if n not in members and n in old]
    proj = {}
    for n in ('appendices_B_D/C_tn_res_generators.csv', 'appendices_B_D/D_adn_res_generators.csv'):
        if n in members and n in old:
            oh = read_csv(old[n])[0]
            nh = read_csv(members[n])[0]
            try:
                pb = csv_project(members[n], oh)
                eq = pb == old[n]
            except ValueError:
                eq = False
            proj[n] = {'predecessor_columns_retained_bytewise': eq, 'columns_added': [h for h in nh if h not in oh],
                       'columns_removed': [h for h in oh if h not in nh],
                       'column_order_kept': [h for h in nh if h in oh] == oh}
    tn = 'appendices_B_D/D_ieee33_tn_connection.csv'
    out = {'predecessor': pred, 'predecessor_zip_path': os.path.relpath(zpath, REPO), 'predecessor_zip_sha256': _sha(zb),
           'predecessor_sha_equals_record': _sha(zb) == pred['zip_sha256'] == prec['zip']['sha256'],
           'identical': same, 'changed': changed, 'added': added, 'removed': removed,
           'declared': declared, 'res_columns_added_expected': res_added, 'res_projection': proj,
           'entry_sha256': {n: {'predecessor': _sha(old[n]) if n in old else None,
                                'this': _sha(members[n]) if n in members else None} for n in names},
           'tn_connection_identical': tn in same,
           'tn_connection_sha256': _sha(members[tn]) if tn in members else None}
    out['holds'] = (out['predecessor_sha_equals_record'] and changed == declared['changed']
                    and added == declared['added'] and removed == declared['removed']
                    and out['tn_connection_identical']
                    and all(p['predecessor_columns_retained_bytewise'] and p['column_order_kept']
                            and p['columns_added'] == res_added
                            and not p['columns_removed'] for p in proj.values()) and len(proj) == 2)
    return out


# ======================================================================================================================
#  V10 / V11: the README's names (version >= 4, Addendum 91 amendment)
# ======================================================================================================================
def _prose(version):
    with open(os.path.join(REPO, readme_prose_rel(version)), 'rb') as h:
        return h.read()


def v10_names(members, PRED, version):
    rd = members['README.md']
    prose = _prose(version)
    gen = rd[len(prose):].decode('utf-8') if rd.startswith(prose) else rd.decode('utf-8')
    masked, n_masked = re.subn(V10_MASK, '', gen)
    stale = {k: len(re.findall(rx, masked)) for k, rx in V10_STALE}
    residue = {k: len(re.findall(rx, masked)) for k, rx in V10_RESIDUE}
    pred, _zp, _zb, _prec, old = PRED
    pv = pred['version']
    oprose = _prose(pv)
    ord_ = old['README.md']
    ogen = ord_[len(oprose):].decode('utf-8')
    h_old, h_new = f'## Generated section (supplement version {pv})', f'## Generated section (supplement version {version})'
    hits = []
    exp = ogen.replace(h_old, h_new) if ogen.count(h_old) == 1 else None
    if exp is not None:
        for kind, o, n in V10_EDITS_BY_VERSION[version]:
            if kind == 'rx':
                hits.append([o, n, len(re.findall(o, exp))])
                exp = re.sub(o, n, exp)
            else:
                hits.append([o, n, exp.count(o)])
                exp = exp.replace(o, n)
    expected = prose + exp.encode('utf-8') if exp is not None else None
    out = {'prose_file': readme_prose_rel(version), 'generated_half_bytes': len(gen.encode('utf-8')),
           'csv_identifiers_masked': n_masked, 'stale_names': stale, 'stale_total': sum(stale.values()),
           'residual_old_names_not_in_check': residue,
           'predecessor_prose_prefix_equal': ord_.startswith(oprose), 'predecessor_heading_once': exp is not None,
           'map_hits_on_predecessor': hits,
           'readme_equals_predecessor_mapped': expected == rd,
           'first_difference_offset': (None if expected == rd or expected is None else
                                       next((i for i, (a, b) in enumerate(zip(expected, rd)) if a != b),
                                            min(len(expected), len(rd))))}
    out['holds'] = (rd.startswith(prose) and out['stale_total'] == 0 and out['predecessor_prose_prefix_equal']
                    and out['readme_equals_predecessor_mapped'])
    return out


def _generated_half(rd, prose):
    return (rd[len(prose):] if rd.startswith(prose) else rd).decode('utf-8')


def v12_wording(members, PRED, version):
    """Version >= 5 (Amendment 2 to Addendum 91, ruling 1): no LaTeX label, no 'Appendix E' and no 'Appendix B-D' in the
    generated half (CSV identifiers masked), the V10 stale patterns at 0, and no punctuation artefact beyond the
    predecessor's (counted unmasked)."""
    prose = _prose(version)
    gen = _generated_half(members['README.md'], prose)
    masked, n_masked = re.subn(V10_MASK, '', gen)
    absent = {k: len(re.findall(rx, masked)) for k, rx in V12_ABSENT}
    stale = {k: len(re.findall(rx, masked)) for k, rx in V10_STALE}
    pred, _zp, _zb, _prec, old = PRED
    ogen = _generated_half(old['README.md'], _prose(pred['version']))
    art = {k: len(re.findall(rx, gen)) for k, rx in V12_ARTEFACTS}
    oart = {k: len(re.findall(rx, ogen)) for k, rx in V12_ARTEFACTS}
    out = {'csv_identifiers_masked': n_masked, 'absent_counts': absent, 'stale_names': stale,
           'artefacts': art, 'artefacts_predecessor': oart,
           'artefacts_new': {k: art[k] - oart[k] for k in art if art[k] > oart[k]},
           'predecessor_absent_counts': {k: len(re.findall(rx, re.sub(V10_MASK, '', ogen))) for k, rx in V12_ABSENT}}
    out['holds'] = (not any(absent.values()) and not any(stale.values()) and not out['artefacts_new'])
    return out


def tex_numbering(text):
    """label -> (kind, number) by a static walk of main.tex (comments stripped): sections / subsections numbered, figure /
    table counters never reset (elsarticle), \\addtocounter applied, numbers <letter>.<n> after \\appendix."""
    body = '\n'.join(re.sub(r'(?<!\\)%.*', '', ln) for ln in text.split('\n'))
    tok = re.compile(r'\\appendix(?![A-Za-z])|\\(section|subsection)(\*?)\{|\\begin\{(figure\*?|table\*?|longtable)\}'
                     r'|\\end\{(figure\*?|table\*?|longtable)\}|\\addtocounter\{(table|figure)\}\{(-?\d+)\}'
                     r'|\\label\{([^}]*)\}')
    st = {'app': False, 'sec': 0, 'sub': 0, 'figure': 0, 'table': 0, 'cur': None}
    labels = {}

    def sec_letter():
        return chr(64 + st['sec']) if st['app'] else str(st['sec'])
    for m in tok.finditer(body):
        t = m.group(0)
        if t.startswith('\\appendix'):
            st.update(app=True, sec=0, sub=0)
        elif m.group(1):
            if m.group(2) == '*':
                continue
            if m.group(1) == 'section':
                st.update(sec=st['sec'] + 1, sub=0)
            else:
                st['sub'] += 1
        elif m.group(3):
            kind = 'figure' if m.group(3).startswith('figure') else 'table'
            st[kind] += 1
            st['cur'] = kind
        elif m.group(4):
            st['cur'] = None
        elif m.group(5):
            st[m.group(5)] += int(m.group(6))
        elif m.group(7) is not None:
            lab = m.group(7)
            if st['cur'] and lab.startswith(('fig:', 'tab:')):
                n = st[st['cur']]
                labels[lab] = (st['cur'], f'{sec_letter()}.{n}' if st['app'] else str(n))
            elif not st['cur']:
                labels[lab] = ('section', f'{sec_letter()}.{st["sub"]}' if st['sub'] else sec_letter())
    return labels, body


def v11_main9c(members, main9c_b, version=4):
    labels, body = tex_numbering(main9c_b.decode('utf-8'))
    rd = members['README.md'].decode('utf-8')
    by_kind = {}
    for _lab, (kind, num) in labels.items():
        by_kind.setdefault(kind, set()).add(num)
    names = dict(V11_EXPECTED, **(V11_EXPECTED_V5 if version >= 5 else {}))
    expected = {name: {'label': lab, 'computed': labels.get(lab), 'holds': labels.get(lab) == (
        {'Table': 'table', 'Fig.': 'figure', 'Appendix': 'section'}[name.split()[0]], name.split()[1])}
        for name, lab in names.items()}
    kind_of = {'Table': 'table', 'Tables': 'table', 'Fig.': 'figure', 'Appendix': 'section', 'Section': 'section'}
    typed = sorted(set(re.findall(r'(Tables?|Fig\.|Appendix|Section) ([AB]\.\d+)(?![0-9])', rd)))
    typed_bad = [f'{k} {n}' for k, n in typed if n not in by_kind.get(kind_of[k], set())]
    allnum = sorted(set(re.findall(r'(?<![A-Za-z0-9_.])([AB]\.\d+)(?![0-9])', rd)))
    known = set().union(*by_kind.values())
    untyped_bad = [n for n in allnum if n not in known]
    s_main = {f'S{k}': len(re.findall(rf'(?<![A-Za-z0-9_\\$])S{k}(?![0-9])', body)) for k in range(1, 7)}
    s_readme = sorted(set(re.findall(r'(?<![A-Za-z0-9_])S(\d+)(?![0-9])', rd)), key=int)
    out = {'main_rev': MAIN9C_REV, 'main_sha256': _sha(main9c_b), 'main_sha_equal': _sha(main9c_b) == MAIN9C_SHA,
           'expected_names': expected, 'readme_typed_names': [' '.join(x) for x in typed], 'typed_not_in_main': typed_bad,
           'readme_numbers': allnum, 'numbers_not_in_main': untyped_bad, 's_references_in_main': s_main,
           's_numbers_in_readme': [f'S{k}' for k in s_readme],
           'labels_counted': len(labels)}
    out['holds'] = (out['main_sha_equal'] and all(e['holds'] for e in expected.values()) and not typed_bad
                    and not untyped_bad and all(v >= 1 for v in s_main.values())
                    and set(out['s_numbers_in_readme']) <= set(s_main))
    return out


# ======================================================================================================================
#  negative controls (in memory)
# ======================================================================================================================
def _bump(s, step):
    dp = len(s.split('.')[1]) if '.' in s else 0
    return f'{float(s) + step:.{dp}f}'


def controls(E, BD, FZ, main_lines, w182d, sdir, members=None, version=1, rec=None, T2LINES=None, PRED=None):
    out = []

    def bad_keys(v):
        return sorted({(b['table'], str(b['row']), b['key']) for b in v['bad']})

    def ctl(cid, desc, fn, expect):
        E2, BD2 = copy.deepcopy(E), copy.deepcopy(BD)
        fn(E2, BD2)
        got = expect[0](E2, BD2)
        caught = got == expect[1]
        out.append({'id': cid, 'edit': desc, 'got': got, 'expected': expect[1], 'caught_exactly': caught})
        _ok(caught, f'control {cid}: {desc} -> {got}')

    def at(rows, key, val):
        return next(r for r in rows if r[key] == val)

    def v1k(E2, _BD2):
        return bad_keys(v1_frozen(E2, FZ))
    ctl('C1', 'E.21 row 1 band_kEUR +0.1', lambda E2, B2: at(E2['E21'], 'no', '1').update(
        band_kEUR=_bump(at(E2['E21'], 'no', '1')['band_kEUR'], 0.1)), (v1k, [('E.21', '1', 'band_k')]))
    ctl('C2', 'E.20 row 3 delta_gross_kEUR +0.1', lambda E2, B2: at(E2['E20'], 'no', '3').update(
        delta_gross_kEUR=_bump(at(E2['E20'], 'no', '3')['delta_gross_kEUR'], 0.1)), (v1k, [('E.20', '3', 'd_gross_k')]))
    ctl('C3', 'E.23 Passive NRF / cold Q_kEUR +0.1', lambda E2, B2: next(
        r for r in E2['E23'] if r['arrangement'] == 'Passive NRF' and r['start'] == 'cold').update(
        Q_kEUR=_bump(next(r for r in E2['E23'] if r['arrangement'] == 'Passive NRF' and r['start'] == 'cold')['Q_kEUR'], 0.1)),
        (v1k, [('E.23', 'passive/cold', 'Q_k')]))
    ctl('C4', 'E.24 eval 42 pf_primal_residual_ratio +0.001', lambda E2, B2: at(E2['E24'], 'eval', '42').update(
        pf_primal_residual_ratio=_bump(at(E2['E24'], 'eval', '42')['pf_primal_residual_ratio'], 0.001)),
        (v1k, [('E.24', '42', 'pf_primal_last')]))
    ctl('C5', 'E.22 eval 19 multiple +0.01', lambda E2, B2: at(E2['E22'], 'eval', '19').update(
        multiple=_bump(at(E2['E22'], 'eval', '19')['multiple'], 0.01)), (v1k, [('E.22', '19', 'phase_b')]))
    ctl('C6', 'E.23 note spread_passive_kEUR +0.1', lambda E2, B2: at(E2['notes'], 'item', 'spread_passive_kEUR').update(
        value=_bump(at(E2['notes'], 'item', 'spread_passive_kEUR')['value'], 0.1)), (v1k, [('E.23', 'note', 'spread_passive')]))
    ctl('C7', 'E.21 row 37 status "growth test" -> "gap clause"', lambda E2, B2: at(E2['E21'], 'no', '37').update(
        status='gap clause'), (v1k, [('E.21', '37', 'status')]))

    def v20(E2, _BD2):
        v = v1_frozen(E2, FZ)
        return [x['row'] for x in v['e20_note_numbers'] if x['status'] != 'MATCH']
    ctl('C8', 'E.20 note row3 bar +0.1', lambda E2, B2: at(E2['notes'], 'item', 'row3_uncertified_form_bar_kEUR').update(
        value=_bump(at(E2['notes'], 'item', 'row3_uncertified_form_bar_kEUR')['value'], 0.1)), (v20, ['3']))

    def vb(E2, _BD2):
        v2 = v2_manuscript(E2, main_lines)
        v3 = v3_budget(E2, w182d)
        return [[(m['table'], m['row']) for m in v2['mark_differences']], v3['e21_flagged']]
    ctl('C9', 'E.21 row 4 over_budget no -> yes', lambda E2, B2: at(E2['E21'], 'no', '4').update(over_budget='yes'),
        (vb, [[('E.21', '4')], [4, 5, 6, 9, 10, 11, 38, 39]]))

    def v2c(E2, _BD2):
        return [(b['table'], b.get('row'), b.get('col')) for b in v2_manuscript(E2, main_lines)['cell_differences']]
    ctl('C10', 'E.21 row 10 k0 +1 (against main.tex)', lambda E2, B2: at(E2['E21'], 'no', '10').update(
        k0=str(int(at(E2['E21'], 'no', '10')['k0']) + 1)), (v2c, [('E.21', '10', 5)]))

    def v5w(_E2, BD2):
        return [d['where'] for d in v5_case_files(BD2)['differences']]
    ctl('C11', 'B-D branch 2 r_pu last digit changed', lambda E2, B2: at(B2['D_ieee33_branches.csv'], 'branch_id', '2').update(
        r_pu=at(B2['D_ieee33_branches.csv'], 'branch_id', '2')['r_pu'][:-1] + '9'),
        (v5w, ['branch 2 r_pu case33_1', 'branch 2 r_pu case33_2', 'branch 2 r_pu case33_3']))
    ctl('C12', 'B-D load profile first row h05 + 1e-9', lambda E2, B2: B2['D_adn_load_profiles.csv'][0].update(
        h05=repr(float(B2['D_adn_load_profiles.csv'][0]['h05']) + 1e-9)), (v5w, ['D_adn_load_profiles.csv row 1 h05']))
    ctl('C13', 'B-D market energy row 1 h00 + 0.01', lambda E2, B2: B2['B_market_prices.csv'][0].update(
        h00=repr(float(B2['B_market_prices.csv'][0]['h00']) + 0.01)), (v5w, ['B_market_prices.csv row 1 h00']))

    def v56(_E2, BD2):
        return [[d['where'] for d in v5_case_files(BD2)['differences']],
                [d['where'] for d in v6_printed(BD2, main_lines)['differences']]]
    ctl('C14', 'B-D bus 2 v_max_pu 1.1 -> 1.2', lambda E2, B2: at(B2['D_ieee33_buses.csv'], 'bus_id', '2').update(v_max_pu='1.2'),
        (v56, [['D_ieee33_buses.csv bus 2 v_max_pu'], ['bus 2 v_max_pu']]))
    # zip: one byte flipped in the middle of the archive
    recs = [f for f in os.listdir(sdir) if re.fullmatch(r'supplement_v\d+_record\.json', f)]
    with open(os.path.join(sdir, recs[0]), encoding='utf-8') as h:
        zname = json.load(h)['zip']['name']
    with open(os.path.join(sdir, zname), 'rb') as h:
        zb = bytearray(h.read())
    zb[len(zb) // 2] ^= 0xFF
    _i, probs, _m = check_zip(sdir, bytes(zb))
    caught = any('zip sha256 differs' in p for p in probs)
    out.append({'id': 'C15', 'edit': 'one byte of the zip flipped', 'got': probs[:5], 'caught_exactly': caught})
    _ok(caught, f'control C15: zip byte flip -> {probs[:3]}')
    if version < 2:
        return out
    # version >= 2 (Addendum 90 ruling 7): the new year columns, the README prose, the predecessor diff
    def v58(_E2, BD2):
        return [[d['where'] for d in v5_case_files(BD2)['differences']],
                [(d['source'], d['network'], d['technology'], d['year']) for d in v8_table2(BD2, T2LINES)['differences']]]
    ctl('C16', 'TN gen 4 capacity_2030_MW 30 -> 31', lambda E2, B2: at(B2['C_tn_res_generators.csv'], 'generator_id', '4').update(
        capacity_2030_MW='31'), (v58, [['C_tn_res_generators.csv case9 gen 4 2030'],
                                       [(src, 'TN', 'Wind', '2030') for src in T2LINES]]))
    ctl('C17', 'ADN node 9 gen 5 capacity_2035_MW 40.0 -> 40.5 (V5 only: Table 2 prints 120 for 120.5)',
        lambda E2, B2: next(r for r in B2['D_adn_res_generators.csv'] if r['adn_node'] == '9' and r['generator_id'] == '5').update(
            capacity_2035_MW='40.5'), (v58, [['D_adn_res_generators.csv case33_3 gen 5 2035'], []]))

    def v5cols(_E2, BD2):
        return [d['where'] for d in v5_case_files(BD2)['differences']]

    def drop35(_E2, B2):
        for r in B2['D_adn_res_generators.csv']:
            r.pop('capacity_2035_MW')
    ctl('C18', 'capacity_2035_MW column dropped from D_adn_res_generators.csv', drop35,
        (v5cols, [f'D_adn_res_generators.csv {n} capacity columns' for n, _k in ADNS]))

    def mem_ctl(cid, desc, edit, fn, expect):
        m2 = dict(members)
        edit(m2)
        got = fn(m2)
        caught = got == expect
        out.append({'id': cid, 'edit': desc, 'got': got, 'expected': expect, 'caught_exactly': caught})
        _ok(caught, f'control {cid}: {desc} -> {got}')

    def flip_prose(m2):
        b = bytearray(m2['README.md'])
        i = b.index('Peças'.encode('utf-8'))
        b[i] = ord('p')
        m2['README.md'] = bytes(b)
    mem_ctl('C19', 'README.md: one byte of the prose changed', flip_prose,
            lambda m2: [k for k in ('prose_prefix_equal',) if not v7_readme(m2, version, rec)[k]] + [v7_readme(m2, version, rec)['holds']],
            ['prose_prefix_equal', False])

    def tn250(m2):
        m2['appendices_B_D/D_ieee33_tn_connection.csv'] = m2['appendices_B_D/D_ieee33_tn_connection.csv'].replace(
            b'7,case33_2,1,1,100,-100,100,-100,', b'7,case33_2,1,1,250,-250,250,-250,')
    mem_ctl('C20', 'D_ieee33_tn_connection.csv: node 7 set to the submitted +-250', tn250,
            lambda m2: [v9_predecessor(m2, PRED, version)['changed'], v9_predecessor(m2, PRED, version)['tn_connection_identical']],
            [sorted(V9_DECLARED_BY_VERSION[version]['changed'] + ['appendices_B_D/D_ieee33_tn_connection.csv']), False])

    def oldcol(m2):
        n = 'appendices_B_D/C_tn_res_generators.csv'
        m2[n] = m2[n].replace(b'\n5,6,Wind,40,40,', b'\n5,6,Wind,40,41,')
    mem_ctl('C21', 'C_tn_res_generators.csv: a predecessor column (gen 5 capacity_2028_MW) changed', oldcol,
            lambda m2: {k: v['predecessor_columns_retained_bytewise'] for k, v in v9_predecessor(m2, PRED, version)['res_projection'].items()},
            {'appendices_B_D/C_tn_res_generators.csv': False, 'appendices_B_D/D_adn_res_generators.csv': True})
    if version < 4:
        return out

    def stale20(m2):
        b = m2['README.md']
        anchor = b'Table B.10 (tab:appE_claims)' if version == 4 else b'Table B.10: every pairwise'   # v5: label removed
        i = b.index(anchor, len(_prose(version)))
        m2['README.md'] = b[:i] + b'Table E.20' + b[i + len(b'Table B.10'):]
    mem_ctl('C22', 'README.md generated half: one Table B.10 set back to Table E.20', stale20,
            lambda m2: [v10_names(m2, PRED, version)['stale_names']['Table E.2x'],
                        v10_names(m2, PRED, version)['readme_equals_predecessor_mapped'], v10_names(m2, PRED, version)['holds']],
            [1, False, False])
    if version < 5:
        return out

    def relabel(m2):
        b = m2['README.md']
        i = b.index(b'Table B.10: every pairwise', len(_prose(version))) + len(b'Table B.10')
        m2['README.md'] = b[:i] + b' (tab:appE_claims)' + b[i:]
    mem_ctl('C23', 'README.md generated half: the label (tab:appE_claims) put back after Table B.10', relabel,
            lambda m2: [v12_wording(m2, PRED, version)['absent_counts']['(tab:'],
                        v12_wording(m2, PRED, version)['holds'], v10_names(m2, PRED, version)['readme_equals_predecessor_mapped']],
            [1, False, False])

    def old_amounts(m2):
        b = m2['README.md']
        i = b.index(b'Evaluation-record amounts', len(_prose(version)))
        m2['README.md'] = b[:i] + b'Appendix E amounts' + b[i + len(b'Evaluation-record amounts'):]
    mem_ctl('C24', 'README.md generated half: "Evaluation-record amounts" set back to "Appendix E amounts"', old_amounts,
            lambda m2: [v12_wording(m2, PRED, version)['absent_counts']['Appendix E'],
                        v12_wording(m2, PRED, version)['holds'], v10_names(m2, PRED, version)['readme_equals_predecessor_mapped']],
            [1, False, False])

    def double_space(m2):
        b = m2['README.md']
        i = b.index(b'Section S1: wholesale', len(_prose(version))) + len(b'Section S1:')
        m2['README.md'] = b[:i] + b' ' + b[i:]
    mem_ctl('C25', 'README.md generated half: a double space left after "Section S1:"', double_space,
            lambda m2: [v12_wording(m2, PRED, version)['artefacts_new'], v12_wording(m2, PRED, version)['holds']],
            [{'double space': 1}, False])
    return out


# ======================================================================================================================
#  The supplement v8 DRAFT (P5.15 S56 W-v8a; --v8-draft). Reads the draft directory, its zip and record, the parts'
#  provenance and the files that provenance names -- never the generator's or the writers' code. Checks:
#  D0 identity: the record's zip sha256 = the file's; entries sorted, 1980-01-01, 0644, stored; SHA256SUMS = every other
#     entry; record members = zip; every file the record lists has its sha256; the location-column status and draft flag.
#  D1 the CSVs of the zip = the parts' CSVs, byte for byte; the parts' files = the record's part inventory.
#  D2 Fig. S2 at the base level: S1_market_scenarios.csv flexibility rows = 2 x v7's (every hour, exact float), energy
#     rows unchanged, price_level 1x on flexibility rows; the multiplier read from the phase spec (settled and exit);
#     the spot value 48.90 -> 97.80 (expected profile, 2025 Spring h00).
#  D3 numbers of v7 unchanged: S6 (renamed files and columns), S7 rows E1-E66 (Pi of the scenario rows in the priced
#     interface mismatch column), S8 rows by v7_no -- every number equal to v7's.
#  D4 trace of every changed or added number (S6, S7 E67+, S8 new rows, S9): every non-empty numeric cell has a source;
#     every named file exists with its recorded sha256; a direct key (JSON pointer or CSV row/column) is re-read and
#     equals the cell (sign-flip formulas '-(...)'); differences F(x) - F(y) of S7 rows recomputed from the S7 CSV.
#  D5 the v8 wording: 0 hits of data-based / price-taker / original submission / old price labels as levels in
#     supplement.tex, the fragments and the README (identifiers masked, listed); positive control: each term in v7's TeX.
#  D6 the new content: the sign sentence opens S6, S7, S8 and S9; S8 defines "resolved" and names the not-significant
#     classes; Table S12's caption states the locations are provisional; S9 holds the B3 note, the no-credit net savings
#     131.8 / 229.5 / 323.3 and the 0.75x rows; B3 cells sum to the totals; the record map keeps S1-S8, Table S5 and
#     Figures S1-S2 at v7's labels.
# ======================================================================================================================
V8D_DIR = os.path.join(MR, 'supplement_v8_draft_0094530')
V8D_RECORD = 'supplement_v8_draft_0094530_record.json'
V8D_STATUS = 'provisional \u2014 Overleaf 0094530, map not yet confirmed'
V8D_V7_DIR = os.path.join(MR, 'supplement_v7')
V8D_SPEC = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'phase2x_ev_v3', 'phase_spec_600bbceb.json')
V8D_SPEC_KEYS = ('/harness/by_depth/settled/entry_options/flex_price_multiplier',
                 '/harness/by_depth/exit/entry_options/flex_price_multiplier')
V8D_RENAME = {'price_multiplier': 'record_price_multiplier', 'nu_exit_eur': 'largest_step_exit_eur'}
V8D_S6 = {'S6_screening_data_based_prices.csv': 'S6_screening_half_base_prices.csv',
          'S6_screening_twice_data_based_prices.csv': 'S6_screening_base_prices.csv'}
V8D_TERMS = (('data-based', r'data[- ]based'), ('price-taker', r'price[- ]taker'),
             ('original submission', r'original[- ]submission'),
             ('old price label as a level', r'\btwice\b|\bthree times\b|(?<![\d.])[23](?:\.0)?(?:\$\\times\$|\u00d7|x\b)'))
V8D_MASK = (r'\\(?:label|ref|input|includegraphics|graphicspath)(?:\[[^\]]*\])?\{[^{}]*\}|'
            r'\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+(?:\.csv)?\b')
V8D_SIGN = '$F(\\boldsymbol{0}) - F(\\boldsymbol{x})$'
V8D_B3_NOTE = 'Cells sum to the totals before rounding; individual cells are not separately resolved'
V8D_NO_CREDIT = ('131.8', '229.5', '323.3')
V8D_DRAFT = 1                     # --v8-draft2 sets 2 and the draft-2 constants below
V8D_RESULT = 'verify_supplement_v8_draft_result.json'
# ---- draft 2 (P5.15 S56 W-v8c)
V8D1_DIR = V8D_DIR                # draft 1: the reference of the D7 comparisons
V8D2_DIR = os.path.join(MR, 'supplement_v8_draft2_31667b4')
V8D2_RECORD = 'supplement_v8_draft2_31667b4_record.json'
V8D2_STATUS = 'provisional \u2014 Overleaf 31667b4, final commit not yet named'
V8D2_REV = '31667b4'
V8D2_TERMS = (('data-based', r'data[- ]based'), ('price-taker', r'price[- ]taker'),
              ('original submission', r'original[- ]submission'),
              ('multiple applied to prices', r'(?:\b(?:twice|two\s+times|three\s+times)\b|(?<![\d.])[23](?:\.0)?\s*'
                                             r'(?:times\b|\$\\times\$|\u00d7|x\b))(?:[^\w.;]+\w+){0,4}?[^\w.;]+prices?\b'),
              ('old price label 2x / 3x', r'(?<![\d.])[23](?:\.0)?(?:\$\\times\$|\u00d7|x\b)'))
V8D2_ORDINARY = ('error allowance, twice the largest difference between a pair cost difference at the stopping-rule '
                 'depth and after 175 cycles', 'the resulting resolution threshold (three times the larger range). '
                 'Price levels are multiples of the base flexibility prices',
                 'determinate: the difference exceeds three times the larger settling range',
                 'half the base flexibility prices (0.5$\\times$)', 'at 0.75$\\times$ the base flexibility prices',
                 '1.5 times the base prices', 'the base prices (1$\\times$). The other price levels',
                 'initial penalties $\\times$1, $\\times$0.5, $\\times$2')
V8D2_AUTHOR_S1 = ('Flexibility procurement prices are based on profiles from the ATTEST project repository, scaled to '
                  'the base level of the case study (1$\\times$).')
V8D2_CREDIT = ('For evaluations re-optimized without the terminal credit, $\\nu$ and $V$ are those of '
               '$F = I + Q - C^{\\text{Salvage}}$, the convention of the classifier of record.')
V8D2_PARTC = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'degr_ladder_n5_2x_eval_v1', 'degr_ladder_n5_eval.json')
V8D2_S16_KEYS = {3: '/pairs/A_vs_C/V_pair', 4: '/pairs/C_vs_notv/V_pair'}     # S9_aging_selected_plan_pairs rows
# ---- draft 3 (P5.15 S56 W-v8e; Planner rulings R1-R6 on the draft-2 report): D8 against draft 2
V8D3_DIR = os.path.join(MR, 'supplement_v8_draft3_31667b4')
V8D3_RECORD = 'supplement_v8_draft3_31667b4_record.json'
V8D3_LOOKUP = {'1.0': '0.5x', '1.5': '0.75x', '2.0': '1x', '3.0': '1.5x'}          # R1 (the Planner's ruling)
V8D3_PRICE_RX = r'multiplied by 2\b|divided by (?:the base-level multiplier )?2\b|(?:\u00d7|\$\\times\$|\bx) ?2\b|\btimes 2\b'
V8D3_S1_LEVEL = ('flexibility rows: the base price level of the paper (1x); the levels 0.5x, 0.75x and 1.5x scale these '
                 'values uniformly; energy rows: empty (wholesale prices are not scaled)')
V8D3_SUPERSEDED = {1: (os.path.join(MR, 'supplement_v8_draft_0094530'), 'c05ebdab'),
                   2: (os.path.join(MR, 'supplement_v8_draft2_31667b4'), '85e7637a')}
V8D3_D80 = 'App.~C, Tables~C.1, C.2, C.4, C.5'
# R6: the added locations -- (row, section) -> the anchor at 31667b4 and the heading title of its section
V8D3_R6 = {('D20', '4.6'): 'Its converter rating and location remain unresolved among the closest alternatives evaluated',
           ('D21', '4.6'): 'Its converter rating and location remain unresolved among the closest alternatives evaluated',
           ('D20', '5'): 'Its converter rating and location remained unresolved among the closest alternatives evaluated',
           ('D21', '5'): 'Its converter rating and location remained unresolved among the closest alternatives evaluated',
           ('D47', '4.6'): 'At 1.5 times the base prices, the net saving of the same fixed investment more than doubles',
           ('D51', '5'): 'at the tested discount rates up to 8\\% for which the plan met the budget',
           ('D52', '5'): 'at the tested discount rates up to 8\\% for which the plan met the budget'}
V8D3_SECTION_TITLE = {'4.6': 'Discussion', '5': 'Conclusions'}
V8D3_MS_CLONE = os.path.join('manuscript', '6a67305f25e8348fb71380c3')
# ---- draft 4 (P5.15 S56 W-v8f; Planner rulings on the draft-3 report): D9 against draft 3
V8D4_DIR = os.path.join(MR, 'supplement_v8_draft4_31667b4')
V8D4_RECORD = 'supplement_v8_draft4_31667b4_record.json'
V8D4_SUPERSEDED = {**V8D3_SUPERSEDED, 3: (V8D3_DIR, '230447e0')}
V8D4_LOCMAP_DRAFT1 = os.path.join(MR, 'supplement_v8_evidence', 's12_location_changes.csv')
# the added locations -- (row, section) -> the anchor at 31667b4; the words written there
V8D4_ADDED = {
    ('D51', '4.6'): 'savings also remain positive at the tested discount rates up to 8\\% for which the plan meets the budget',
    ('D52', '4.6'): 'savings also remain positive at the tested discount rates up to 8\\% for which the plan meets the budget',
    ('D49', '5'): 'retained positive savings under every terminal-credit convention examined',
    ('D50', '5'): 'retained positive savings under every terminal-credit convention examined',
    ('D65', '5'): 'retained positive savings under every terminal-credit convention examined',
    ('D66', '5'): 'retained positive savings under every terminal-credit convention examined',
    ('D47', '5'): 'the same fixed investment yielded more than twice its net saving at the base prices'}
V8D4_WORDS = {'D51': 'remain positive', 'D52': 'remain positive', 'D49': 'positive savings', 'D50': 'positive savings',
              'D65': 'positive savings', 'D66': 'positive savings', 'D47': 'more than twice'}
# ---- FINAL (P5.15 S56 W-v8g; the author named Overleaf b5e6550 the final commit): D0-D6 with the final status and D10
# against draft 4 -- the same rows in the same order; Where cells changed only as the results part records; no
# numeric cell or TeX number changed; text cells changed only in S8 where_in_paper / written_in_paper (written words
# only as the anchor alternatives of the final commit record them); the two "provisional" phrases removed and nothing
# else in the README / TeX; the v7 -> v8 location map = the draft-4 map (and the draft-1 map) on v8_no <-> v7_no;
# predecessor v7, drafts 1-4 named as superseded; the status "final -- Overleaf b5e6550" in the record, the results
# provenance and the S12 caption (no "provisional" wording).
V8F_DIR = os.path.join(MR, 'supplement_v8')
V8F_RECORD = 'supplement_v8_record.json'
V8F_REV = 'b5e6550'
V8F_FULL = 'b5e6550bbe50f391ae439ef958efc800ecaeb288'
V8F_STATUS = f'final — Overleaf {V8F_REV}'
V8F_SUPERSEDED = {**V8D4_SUPERSEDED, 4: (V8D4_DIR, 'b6d830a3')}
V8F_LOCMAP_DRAFT4 = os.path.join(MR, 'supplement_v8_draft4_evidence', 's12_location_map_v7_to_v8.csv')
V8F_CAPTION = 'The locations in the paper are provisional.'
V8F_README = ('| `where_in_paper` |  | sections and tables of the paper where the comparison is reported (provisional) |',
              '| `where_in_paper` |  | sections and tables of the paper where the comparison is reported |')


def v8d_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def v8d_pointer(obj, ptr):
    for part in ptr.split('/')[1:]:
        part = part.replace('~1', '/').replace('~0', '~')
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


V8D_FILES = {}


def v8d_file(path):
    if path not in V8D_FILES:
        full = os.path.join(REPO, path)
        V8D_FILES[path] = open(full, 'rb').read() if os.path.isfile(full) else None
    return V8D_FILES[path]


def v8d_read(path, key):
    """the value at a key of a source file: a JSON pointer, 'row N (0-based, after the header) column C' of a CSV, or
    'row cycle N /pointer' of a per-cycle JSONL record (the line whose cycle is N)."""
    b = v8d_file(path)
    m = re.fullmatch(r'row (\d+) \(0-based, after the header\) column (\S+)', key)
    if m:
        return read_csv(b)[1][int(m.group(1))][m.group(2)]
    m = re.fullmatch(r'row cycle (\d+) (/\S*)', key)
    if m:
        lines = [json.loads(ln) for ln in b.decode('utf-8').splitlines() if ln.strip()]
        hit = [x for x in lines if x.get('cycle') == int(m.group(1))]
        if len(hit) != 1:
            raise KeyError(f'{len(hit)} lines with cycle {m.group(1)}')
        return v8d_pointer(hit[0], m.group(2))
    if key.startswith('/'):
        return v8d_pointer(json.loads(b.decode('utf-8')), key)
    raise KeyError(key)


def v8d_walk(entry, found):
    """every (path, sha256, key) and (eval_dir, files) source inside a provenance entry, recursively."""
    if isinstance(entry, dict):
        if isinstance(entry.get('path'), str) and isinstance(entry.get('sha256'), str):
            found['files'].append((entry['path'], entry['sha256'], entry.get('key_path') or entry.get('key')))
        if isinstance(entry.get('eval_dir'), str) and isinstance(entry.get('files_sha256'), dict):
            for f, h in entry['files_sha256'].items():
                found['files'].append((os.path.join(entry['eval_dir'], f), h, None))
        for k, v in entry.items():
            if k not in ('path', 'sha256'):
                v8d_walk(v, found)
    elif isinstance(entry, list):
        for v in entry:
            v8d_walk(v, found)


def v8d_trace_cell(cell, entry, s7_F):
    """(status, detail) of one numeric cell: direct (re-read equal), rows (recomputed), derived (sources hashed),
    eval_dir (record files hashed), constant (a stated formula without source), or a fault."""
    if not isinstance(entry, dict) or not entry:
        return 'NO SOURCE', None
    found = {'files': []}
    v8d_walk(entry, found)
    bad = []
    for path, h, _k in found['files']:
        b = v8d_file(path)
        if b is None or _sha(b) != h:
            bad.append([path, h, None if b is None else _sha(b)])
    if bad:
        return 'HASH MISMATCH', bad
    x = v8d_float(cell)
    key = entry.get('key_path') or entry.get('key')
    if isinstance(entry.get('path'), str) and isinstance(key, str) and not entry.get('operands'):
        try:
            v = v8d_read(entry['path'], key)
        except (KeyError, IndexError, ValueError) as e:
            return 'KEY NOT FOUND', [entry['path'], key, str(e)]
        f = str(entry.get('formula', ''))
        v = v8d_float(v)
        if v is not None and f.startswith('-('):
            v = -v
        if v is not None and x is not None and abs(v - x) <= 1e-9 * max(1.0, abs(x)):
            return 'direct', None
        if v is not None and x is not None and f.startswith('100'):
            return 'derived', None          # a relative value of the re-read source (formula stated)
        return 'VALUE DIFFERS', [entry['path'], key, v, cell]
    rows = entry.get('rows')
    if isinstance(rows, list) and len(rows) == 2 and str(entry.get('formula', '')).startswith('F('):
        a, b = s7_F.get(rows[0]), s7_F.get(rows[1])
        if a is None or b is None:
            return 'ROWS NOT FOUND', rows
        if abs((a - b) - x) <= 1e-6 * max(1.0, abs(x)):
            return 'rows', None
        return 'ROWS DIFFER', [rows, a - b, x]
    if found['files']:
        return ('eval_dir' if entry.get('eval_dir') else 'derived'), None
    if isinstance(rows, list) and rows:
        return 'derived', None              # a stated formula over S7 rows (e.g. a relative value or a component)
    if entry.get('formula'):
        return 'constant', entry['formula']
    return 'NO SOURCE', entry


V8D2_ENTRY_RX = re.compile(r'(?:(?P<sec>\d+(?:\.\d+)?)|App\.~(?P<app>[A-Z](?:\.\d+)?))?(?:, )?'
                           r'(?:Tables?~(?P<tabs>[0-9A-Z.\-, ]+))?')


def v8d2_atoms(entry):
    """(section, table or None) atoms of one Table S12 location entry, draft-1 or draft-2 form: 'Abstract',
    'Highlights', '4.2', '4.2, Table~5', 'App.~C', 'App.~C, Tables~C.1--C.3', 'Table~C.1', 'Tables~C.1, C.3'."""
    if entry in ('Abstract', 'Highlights'):
        return [(entry, None)]
    mm = V8D2_ENTRY_RX.fullmatch(entry)
    if not mm or not (mm.group('sec') or mm.group('app') or mm.group('tabs')):
        raise ValueError(f'location entry not in either form: {entry!r}')
    sec = mm.group('sec') or mm.group('app')
    out = [(sec, None)] if sec else []
    for part in (mm.group('tabs') or '').split(', ') if mm.group('tabs') else []:
        a, _, b = part.partition('--')
        pre = a.rsplit('.', 1)[0] if '.' in a else ''
        lo, hi = int(a.rsplit('.', 1)[-1]), int((b or a).rsplit('.', 1)[-1])
        for k in range(lo, hi + 1):
            t = f'{pre}.{k}' if pre else str(k)
            out.append((sec if sec else pre, t))
    if sec and mm.group('tabs') and not mm.group('app'):
        out = [(sec, None)] + [(sec, t) for _s, t in out[1:]]
    return out


def v8d2_where_cells(tex):
    """{D-number: the Where cell} of Table S12 in s8.tex."""
    return {ln.split(' & ')[0]: ln.split(' & ')[-1].rstrip().rstrip('\\\\').rstrip()
            for ln in tex.splitlines() if re.match(r'^D\d+ & ', ln)}


def v8d2_caption(tex, label):
    """the caption text of the float / longtable whose label is given (the caption preceding the label)."""
    i = tex.index('\\label{' + label + '}')
    j = tex.rindex('\\caption{', 0, i)
    return tex[j:i]


def v8d2_sentences(t):
    return [x.strip() for x in re.split(r'(?<=[.;])\s+(?=[A-Z])', re.sub(r'\s+', ' ', t)) if x.strip()]


def v8d2_against_draft1(sdir, rec, members, zcsv, prov, m):
    """D7 (task W-v8c): the draft-2 items checked against draft 1 (supplement_v8_draft_0094530)."""
    d1 = os.path.join(REPO, V8D1_DIR)
    rec1 = json.load(open(os.path.join(d1, 'supplement_v8_draft_0094530_record.json'), encoding='utf-8'))
    with zipfile.ZipFile(os.path.join(d1, rec1['zip']['name'])) as z:
        mem1 = {n: z.read(n) for n in z.namelist()}
    tex1 = {f: open(os.path.join(d1, f), encoding='utf-8').read() for f in sorted(os.listdir(d1)) if f.endswith('.tex')}
    tex2 = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(os.listdir(sdir))
            if f.endswith('.tex')}
    out = {}
    # (1) S1 wording and the base profiles at 1x
    s1a, s1b = tex1['s1.tex'], tex2['s1.tex']
    p1 = [p for p in re.split(r'\n\s*\n', s1a) if not p.lstrip().startswith(('\\', '%'))]
    p2 = [p for p in re.split(r'\n\s*\n', s1b) if not p.lstrip().startswith(('\\', '%'))]
    sa, sb = [x for p in p1 for x in v8d2_sentences(p)], [x for p in p2 for x in v8d2_sentences(p)]
    removed, added = [x for x in sa if x not in sb], [x for x in sb if x not in sa]
    s1_ok = (V8D2_AUTHOR_S1 in s1b and 'correspond to the 0.5' not in s1b and 'multiplied by 2' not in s1b and
             'the data provide' not in s1b and '(0.5$\\times$, 0.75$\\times$ and 1.5$\\times$) scale the base prices'
             in s1b and 'wholesale energy prices are not scaled' in s1b and
             re.sub(r'\n\s*\n.*', '', s1a.split('\\begin{figure}', 1)[1], flags=re.S) ==
             re.sub(r'\n\s*\n.*', '', s1b.split('\\begin{figure}', 1)[1], flags=re.S))
    _, b2, _ = read_csv(zcsv['S1_market_base_profiles.csv'])
    _, b1, _ = read_csv(mem1['S1_market_base_profiles.csv'])
    hrs = [f'h{h:02d}' for h in range(24)]
    bad, nf, ne = [], 0, 0
    for x, y in zip(b1, b2):
        if [x[c] for c in ('price', 'season', 'base_profile')] != [y[c] for c in ('price', 'season', 'base_profile')]:
            bad.append(['key', x, y])
        elif x['price'] == 'flexibility':
            nf += 1
            bad += [['flex', x['season'], x['base_profile'], h] for h in hrs if float(y[h]) != m * float(x[h])]
        else:
            ne += 1
            bad += [['energy', x['season'], x['base_profile'], h] for h in hrs if y[h] != x[h]]
    rd = members['README.md'].decode('utf-8')
    sec = rd.split('### `S1_market_base_profiles.csv`', 1)[1].split('### ', 1)[0]
    readme_ok = ('flexibility rows at the base price level of the case study (1x)' in sec and '0.5x' not in sec and
                 'multiplied' not in sec)
    _ok(s1_ok and not bad and len(b1) == len(b2) == 24 and nf == 12 and ne == 12 and readme_ok,
        f'D7.1 s1.tex: the author\'s sentence verbatim, no 0.5x / x2 sentence, the figures unchanged ({len(removed)} '
        f'sentences out, {len(added)} in); S1_market_base_profiles.csv: {nf} flexibility rows = {m} x draft 1 (every '
        f'hour, exact), {ne} energy rows identical; README column description at 1x {readme_ok} {bad[:3]}')
    out['s1'] = {'sentences_removed_draft1': removed, 'sentences_added_draft2': added,
                 'base_profiles': {'flex_rows': nf, 'energy_rows': ne, 'cells_flex': nf * 24, 'faults': bad,
                                   'multiplier': m}, 'readme_section_ok': readme_ok}
    # (2) Table S12: the location form; the same section / table atoms as draft 1 row by row
    w1, w2 = v8d2_where_cells(tex1['s8.tex']), v8d2_where_cells(tex2['s8.tex'])
    rows, form_bad, atom_bad, rep_bad, changed = [], [], [], [], []
    for no in w2:
        e1, e2 = w1[no].split('; '), w2[no].split('; ')
        try:
            a1 = sorted({a for e in e1 for a in v8d2_atoms(e)}, key=str)
            a2 = sorted({a for e in e2 for a in v8d2_atoms(e)}, key=str)
        except ValueError as e:
            form_bad.append([no, str(e)])
            continue
        secs = [v8d2_atoms(e)[0][0] for e in e2]
        if len(secs) != len(set(secs)):
            rep_bad.append([no, w2[no]])
        order1 = list(dict.fromkeys(v8d2_atoms(e)[0][0] for e in e1))
        if secs != order1:
            rep_bad.append([no, 'order', secs, order1])
        for e in e2:     # the form: appendix tables alone 'Table(s)~C.n'; 'App.~X' only with its text
            if re.match(r'\d', e) and 'Table' in e and not re.fullmatch(r'\d+(\.\d+)?, Tables?~[0-9, \-]+', e):
                form_bad.append([no, e])
        if a1 != a2:
            atom_bad.append([no, w1[no], w2[no]])
        if w1[no] != w2[no]:
            changed.append([no, w1[no], w2[no]])
    _, s8r, _ = read_csv(zcsv['S8_pairwise_comparisons.csv'])
    csv_ok = all(r['where_in_paper'] == w2[r['no']] for r in s8r)
    _ok(set(w1) == set(w2) and not form_bad and not atom_bad and not rep_bad and csv_ok,
        f'D7.2 Table S12 location form: {len(w2)} rows, one entry per section in draft-1 paper order, no section '
        f'repeated; the same section / table atoms as draft 1 in every row; {len(changed)} rows changed form; CSV '
        f'where_in_paper = the TeX cell {csv_ok} {form_bad[:3]} {atom_bad[:3]} {rep_bad[:3]}')
    out['s12'] = {'rows': len(w2), 'changed_form': changed, 'form_faults': form_bad, 'atom_differences': atom_bad,
                  'repeat_or_order_faults': rep_bad, 'csv_equals_tex': csv_ok,
                  'location_status_caption': 'The locations in the paper are provisional.' in tex2['s8.tex']}
    # (3) Table S16: the credit form of V; classes unchanged; the convention sentence in S7, S8 and S16 captions
    pc = json.loads(v8d_file(V8D2_PARTC).decode('utf-8'))
    _, q2, _ = read_csv(zcsv['S9_aging_selected_plan_pairs.csv'])
    _, q1, _ = read_csv(mem1['S9_aging_selected_plan_pairs.csv'])
    s16 = {i: {'key': k, 'record': v8d_pointer(pc, k), 'draft2': q2[i]['V_pair_eur'], 'draft1': q1[i]['V_pair_eur'],
               'draft1_key': k + '_no_credit_form', 'draft1_record': v8d_pointer(pc, k + '_no_credit_form'),
               'pair': q2[i]['pair']} for i, k in V8D2_S16_KEYS.items()}
    v_ok = all(float(v['draft2']) == v['record'] and float(v['draft1']) == v['draft1_record'] for v in s16.values())
    cls_ok = [r['class'] for r in q1] == [r['class'] for r in q2]
    other_ok = all(q1[i] == q2[i] for i in range(len(q1)) if i not in V8D2_S16_KEYS) and len(q1) == len(q2)
    printed = {f'{float(v["record"]):.1f}'.replace('.', '.'): (f'{float(v["record"]):.1f}' in tex2['s9.tex'],
                                                             f'{float(v["draft1"]):.1f}' not in tex2['s9.tex'])
               for v in s16.values()}
    caps = {'s7.tex tab:supp-record-terms': V8D2_CREDIT in v8d2_caption(tex2['s7.tex'], 'tab:supp-record-terms'),
            's8.tex tab:supp-pairs': V8D2_CREDIT in v8d2_caption(tex2['s8.tex'], 'tab:supp-pairs'),
            's9.tex tab:supp-aging-selected-pairs': V8D2_CREDIT in v8d2_caption(tex2['s9.tex'],
                                                                                'tab:supp-aging-selected-pairs')}
    _ok(v_ok and cls_ok and other_ok and all(a and b for a, b in printed.values()) and all(caps.values()),
        f'D7.3 Table S16: V of the no-credit pairs = the record credit form {[(v["key"], v["record"]) for v in s16.values()]} '
        f'(draft 1: {[(v["draft1_key"], v["draft1"]) for v in s16.values()]}); classes unchanged {cls_ok}; other rows '
        f'unchanged {other_ok}; printed {printed}; convention sentence in the captions {caps}')
    out['s16'] = {'cells': s16, 'classes_unchanged': cls_ok, 'other_rows_unchanged': other_ok, 'printed': printed,
                  'captions': caps, 'record': {'path': V8D2_PARTC, 'sha256': _sha(v8d_file(V8D2_PARTC))}}
    # (4) natural wording restored
    s8c = zcsv['S8_pairwise_comparisons.csv'].decode('utf-8')
    rest = {'s8.tex: twice the largest difference': 'twice the largest difference' in tex2['s8.tex'],
            's8.tex: (three times the larger range)': '(three times the larger range)' in tex2['s8.tex'],
            'S8 CSV: twice the largest difference': 'twice the largest difference' in s8c,
            'S8 CSV: exceeds three times the larger settling range': 'exceeds three times the larger settling range'
                                                                      in s8c}
    gone = {t: sum(t in x for x in list(tex2.values()) + [s8c, rd]) for t in
            ('two times the largest difference', 'multiplied by three')}
    _ok(all(rest.values()) and not any(gone.values()), f'D7.4 wording restored {rest}; draft-1 rewordings left {gone}')
    out['wording'] = {'restored': rest, 'draft1_rewordings_left': gone}
    # (5) the location status and the commit of the locations
    pv = prov['results']
    st_ok = (rec.get('location_column_status') == V8D2_STATUS and pv['v8']['manuscript_rev'] == V8D2_REV and
             pv['v8']['location_column_status'] == V8D2_STATUS and pv['s8_where_numbered_v8']['rev'] == V8D2_REV and
             pv['s8_where_numbered_v8']['status'] == V8D2_STATUS and rec['manuscript']['overleaf_head_at_assembly']
             == V8D2_REV)
    _ok(st_ok, f'D7.5 locations at {V8D2_REV}, status {V8D2_STATUS!r} in the record, the results provenance and the '
               f'S12 caption')
    out['status'] = {'record': rec.get('location_column_status'), 'results_rev': pv['v8']['manuscript_rev']}
    # (6) full numeric diff draft 1 -> draft 2: every CSV cell; every number of the TeX outside the S12 Where cells
    csv_diff = []
    names = sorted(set(n for n in mem1 if n.endswith('.csv')) | set(zcsv))
    for n in names:
        if n not in mem1 or n not in zcsv:
            csv_diff.append([n, 'file only in one draft'])
            continue
        h1, r1, _ = read_csv(mem1[n])
        h2, r2, _ = read_csv(zcsv[n])
        if h1 != h2 or len(r1) != len(r2):
            csv_diff.append([n, 'shape', [len(h1), len(r1)], [len(h2), len(r2)]])
            continue
        for i, (x, y) in enumerate(zip(r1, r2)):
            for c in h1:
                if x[c] != y[c]:
                    kind = 'numeric' if v8d_float(x[c]) is not None or v8d_float(y[c]) is not None else 'text'
                    csv_diff.append([n, i, x.get('no') or x.get('row') or x.get('season', ''), c, kind, x[c], y[c]])
    num_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'numeric']
    want = {('S1_market_base_profiles.csv', c) for c in hrs} | {('S9_aging_selected_plan_pairs.csv', 'V_pair_eur')}
    num_ok = (all((d[0], d[3]) in want for d in num_cells) and
              sum(d[0] == 'S1_market_base_profiles.csv' for d in num_cells) == 12 * 24 and
              sum(d[0] == 'S9_aging_selected_plan_pairs.csv' for d in num_cells) == 2 and
              not [d for d in csv_diff if len(d) <= 4])
    text_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'text']
    tok = re.compile(r'(?<![A-Za-z])\d+(?:[.,]\d+)*')
    tex_diff = {}
    for f in sorted(set(tex1) | set(tex2)):
        def strip(t):
            L = []
            for ln in t.splitlines():
                if re.match(r'^D\d+ & ', ln):
                    ln = ' & '.join(ln.split(' & ')[:-1])          # the Where cell (D7.2)
                L.append(ln)
            return '\n'.join(L)
        a, b = tok.findall(strip(tex1.get(f, ''))), tok.findall(strip(tex2.get(f, '')))
        if a != b:
            import difflib
            sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
            tex_diff[f] = [[op, a[i1:i2], b[j1:j2]] for op, i1, i2, j1, j2 in sm.get_opcodes() if op != 'equal']
    map_ok = sorted((x['kind'], x['number'], x['label']) for x in rec1['map']) == \
        sorted((x['kind'], x['number'], x['label']) for x in rec['map'])
    _ok(num_ok and map_ok, f'D7.6 numeric diff draft 1 -> draft 2: {len(num_cells)} numeric CSV cells changed '
                           f'(S1 base-profile flexibility cells and the two S16 V cells only: {num_ok}), {len(text_cells)} '
                           f'text cells; TeX number changes in {sorted(tex_diff)}; sections / tables / figures: the '
                           f'same number for every label {map_ok}')
    out['numeric_diff'] = {'csv_numeric_cells_changed': num_cells, 'csv_text_cells_changed': text_cells,
                           'csv_other': [d for d in csv_diff if len(d) <= 4], 'tex_number_changes': tex_diff,
                           'map_identical': map_ok, 'pages': [rec1['pdf']['pages'], rec['pdf']['pages']]}
    return out


def v8d3_against_draft2(sdir, rec, members, zcsv, prov, res):
    """D8 (task W-v8e): the draft-3 items R1-R6 checked against draft 2 (supplement_v8_draft2_31667b4)."""
    d2 = os.path.join(REPO, V8D2_DIR)
    rec2 = json.load(open(os.path.join(d2, V8D2_RECORD), encoding='utf-8'))
    with zipfile.ZipFile(os.path.join(d2, rec2['zip']['name'])) as z:
        mem2 = {n: z.read(n) for n in z.namelist()}
    tex2 = {f: open(os.path.join(d2, f), encoding='utf-8').read() for f in sorted(os.listdir(d2)) if f.endswith('.tex')}
    tex3 = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(os.listdir(sdir))
            if f.endswith('.tex')}
    rd2, rd3 = mem2['README.md'].decode('utf-8'), members['README.md'].decode('utf-8')
    out = {}
    # (1) R1: the README and the column descriptions
    hits3 = [[i, ln] for i, ln in enumerate(rd3.splitlines(), 1) if re.search(V8D3_PRICE_RX, ln, re.I)]
    hits2 = [[i, ln[:120]] for i, ln in enumerate(rd2.splitlines(), 1) if re.search(V8D3_PRICE_RX, ln, re.I)]
    conv = rd3.split('## Conventions', 1)[1].split('## Columns of each file', 1)[0]
    lk = {}
    for ln in conv.splitlines():
        mm = re.fullmatch(r'\s*\| (\d\.\d) \| ([\d.]+x) \|', ln)
        if mm:
            lk[mm.group(1)] = mm.group(2)
    pairs = {}
    for n, b in sorted(zcsv.items()):
        _, rows, _ = read_csv(b)
        if rows and 'record_price_multiplier' in rows[0] and 'price_level' in rows[0]:
            pairs[n] = sorted({(r['record_price_multiplier'], r['price_level']) for r in rows
                               if r['record_price_multiplier'] != ''})
    seen = sorted({x for v in pairs.values() for x in v})
    lk_ok = lk == V8D3_LOOKUP and all(lk.get(a) == b for a, b in seen) and {a for a, _ in seen} == set(lk)

    def col_desc(rd, f, c):
        sec = rd.split(f'### `{f}`', 1)[1].split('\n### ', 1)[0]
        ln = [x for x in sec.splitlines() if x.startswith(f'| `{c}` |')]
        return ln[0].split(' | ', 2)[2].rstrip(' |') if len(ln) == 1 else None
    rpm = {f: col_desc(rd3, f, 'record_price_multiplier') for f in pairs}
    rpm_ok = len(rpm) == 4 and all(d and 'record identifier' in d and 'lookup' in d and 'multiplier applied' not in d
                                   and 'divided' not in d for d in rpm.values())
    s1l = col_desc(rd3, 'S1_market_scenarios.csv', 'price_level')
    import difflib
    rdiff = [ln for ln in difflib.unified_diff(rd2.splitlines(), rd3.splitlines(), lineterm='', n=0)
             if ln[:1] in '+-' and not ln.startswith(('+++', '---'))]
    allowed = ('- Price level:', '| `record_price_multiplier` |', '| `price_level` |', '| `V_pair_eur` |',
               '| `V_pair_without_credit_eur` |', '  | ', '  |---|')
    other = [ln for ln in rdiff if ln[1:] != '' and not ln[1:].startswith(allowed)]
    _ok(not hits3 and hits2 and lk_ok and rpm_ok and s1l == V8D3_S1_LEVEL and not other,
        f'D8.1 R1: README phrases "multiplied by 2" / "divided by 2" / "x 2" (applied to prices): {len(hits3)} hits '
        f'(positive control, draft 2: {len(hits2)}); lookup table {lk} = the ruling and agrees with every CSV row '
        f'{lk_ok}; record_price_multiplier described as the lookup in {sorted(rpm)} {rpm_ok}; S1 price_level '
        f'{s1l == V8D3_S1_LEVEL}; README lines changed outside the R1 / R5 items {other[:4]}')
    plants = {'the arrays multiplied by 2': True, 'this value divided by the base-level multiplier 2': True,
              'the base prices \u00d7 2': True, 'at 2$\\times$ the prices': False, 'x 2 the prices': True,
              'all initial penalties multiplied by 0.5 and by 2': False, 'Tables~C.1--C.2 (range)': None,
              'storage powers divided by 2 S_ref': True}
    ctl = {}
    for t, want_hit in plants.items():
        if want_hit is None:
            ctl[t] = any(int(mm.group(2)) - int(mm.group(1)) < 2
                         for mm in re.finditer(r'(\d+)--(?:[A-Z]\.)?(\d+)', t))
        else:
            ctl[t] = bool(re.search(V8D3_PRICE_RX, t, re.I)) == want_hit
    _ok(all(ctl.values()), f'D8.0 controls: planted multiplier phrases caught by the R1 pattern (and the 2$\\times$ '
                           f'label left to the term scan), a planted two-number range caught by the R3 test {ctl}')
    out['controls'] = ctl
    out['R1'] = {'hits_draft3': hits3, 'positive_control_draft2': hits2, 'lookup': lk, 'csv_pairs': pairs,
                 'record_price_multiplier_descriptions': rpm, 's1_price_level': s1l, 'readme_diff': rdiff,
                 'readme_diff_other': other, 'pattern': V8D3_PRICE_RX}
    # (2) R2: the old-label term kept in the scan, with its positive control
    t2 = [t for t, _ in V8D_TERMS]
    r2 = [t[0] for t in rec2['v8']['term_scan']['terms']]
    r3 = [t[0] for t in rec['v8']['term_scan']['terms']]
    pc = res['D5']['v7_per_term'].get('old price label 2x / 3x', 0)
    pat2 = [t[1] for t in rec2['v8']['term_scan']['terms']]
    pat3 = [t[1] for t in rec['v8']['term_scan']['terms']]
    _ok('old price label 2x / 3x' in t2 and 'old price label 2x / 3x' in r3 and r2 == r3 and pat2 == pat3 and
        pc > 0 and not res['D5']['hits'],
        f'D8.2 R2: the scan keeps "old price label 2x / 3x" (verifier and draft-3 record; the draft-3 record\'s terms '
        f'and patterns = draft 2\'s: {r2 == r3 and pat2 == pat3}); positive control on v7: {pc} hits; 0 hits in draft 3')
    out['R2'] = {'terms': t2, 'v7_hits_old_label': pc}
    # (3) R3 and (6) R6: Table S12 against draft 2
    w2, w3 = v8d2_where_cells(tex2['s8.tex']), v8d2_where_cells(tex3['s8.tex'])
    two = {no: w for no, w in w3.items() for mm in re.finditer(r'(\d+)--(?:[A-Z]\.)?(\d+)', w)
           if int(mm.group(2)) - int(mm.group(1)) < 2}
    atoms_added, atoms_removed, changed = {}, {}, []
    for no in w3:
        a2 = {a for e in w2[no].split('; ') for a in v8d2_atoms(e)}
        a3 = {a for e in w3[no].split('; ') for a in v8d2_atoms(e)}
        if a3 - a2:
            atoms_added[no] = sorted(a3 - a2, key=str)
        if a2 - a3:
            atoms_removed[no] = sorted(a2 - a3, key=str)
        if w2[no] != w3[no]:
            changed.append([no, w2[no], w3[no]])
    want = {}
    for (no, sec) in V8D3_R6:
        want.setdefault(no, set()).add((sec, None))
    r3_ok = not two and w3.get('D80') == V8D3_D80 and 'Tables~C.1--C.4' in w3.get('D1', '') and \
        atoms_removed == {} and set(w2) == set(w3)
    _ok(r3_ok, f'D8.3 R3: no range of two numbers ({two}); D80 {w3.get("D80")!r}; D1 keeps "Tables~C.1--C.4"; '
               f'no location removed {atoms_removed}; the same rows')
    out['R3'] = {'two_number_ranges': two, 'D80': [w2.get('D80'), w3.get('D80')], 'D1': [w2.get('D1'), w3.get('D1')],
                 'atoms_removed': atoms_removed, 'changed_cells': changed}
    ms = subprocess.run(['git', '-C', os.path.join(REPO, V8D3_MS_CLONE), 'show', '31667b4:main.tex'],
                        capture_output=True, check=True).stdout.decode('utf-8').split('\n')
    heads = [(i, re.sub(r'\\textcolor\{blue\}\{(.*)\}', r'\1', mm.group(2)))
             for i, ln in enumerate(ms, 1) for mm in [re.match(r'\s*\\(section|subsection)\{(.*)\}\s*$', ln)] if mm]
    loc = {}
    for (no, sec), anchor in V8D3_R6.items():
        hits = [i for i, ln in enumerate(ms, 1) if anchor in ln]
        title = [t for i, t in heads if hits and i < hits[0]][-1:] if hits else []
        loc[f'{no} {sec}'] = {'anchor': anchor, 'lines': hits, 'section_title': title[0] if title else None,
                              'ok': len(hits) == 1 and title == [V8D3_SECTION_TITLE[sec]]}
    got = {no: set(v) for no, v in atoms_added.items()}
    _ok(got == want and all(v['ok'] for v in loc.values()),
        f'D8.4 R6: locations added = {dict((k, sorted(v, key=str)) for k, v in got.items())} (expected '
        f'{dict((k, sorted(v, key=str)) for k, v in want.items())}); each anchor once at 31667b4 in its section '
        f'{ {k: (v["lines"], v["section_title"]) for k, v in loc.items()} }')
    out['R6'] = {'atoms_added': {k: [list(x) for x in v] for k, v in atoms_added.items()}, 'anchors': loc,
                 'manuscript': {'clone': V8D3_MS_CLONE, 'rev': '31667b4', 'main_tex_sha256': _sha('\n'.join(ms)
                                                                                                  .encode('utf-8'))}}
    # (4) R4: predecessor v7; drafts 1 and 2 named as superseded drafts
    sd = {d['draft']: d for d in rec.get('superseded_drafts', [])}
    sd_bad = []
    for k, (dd, pre) in V8D3_SUPERSEDED.items():
        d = sd.get(k)
        if d is None:
            sd_bad.append([k, 'missing'])
            continue
        r0 = json.load(open(os.path.join(REPO, dd, os.path.basename(d['record'])), encoding='utf-8'))
        z0 = _sha(open(os.path.join(REPO, dd, r0['zip']['name']), 'rb').read())
        p0 = _sha(open(os.path.join(REPO, dd, r0['pdf']['name']), 'rb').read())
        if not (d['dir'] == dd and d['zip_sha256'] == z0 == r0['zip']['sha256'] and z0.startswith(pre) and
                d['pdf_sha256'] == p0 == r0['pdf']['sha256'] and d['zip'] == r0['zip']['name']):
            sd_bad.append([k, d, z0, p0])
    pred_ok = rec['predecessor'].get('version') == 7 and rec['predecessor'] == rec2['predecessor']
    _ok(pred_ok and not sd_bad and sorted(sd) == [1, 2] and rec['v8'].get('superseded_drafts') ==
        rec.get('superseded_drafts'),
        f'D8.5 R4: predecessor v7 ({rec["predecessor"].get("zip")}), as draft 2; superseded drafts '
        f'{ {k: (d["dir"], d["zip_sha256"][:8], d["pdf_sha256"][:8]) for k, d in sd.items()} } = the files {sd_bad}')
    out['R4'] = {'predecessor': rec['predecessor'], 'superseded_drafts': rec.get('superseded_drafts'), 'faults': sd_bad}
    # (5) R5: the two V columns of S9_aging_selected_plan.csv, by form
    _, s9r, _ = read_csv(zcsv['S9_aging_selected_plan.csv'])
    pr = prov['results']['csv']['S9_aging_selected_plan.csv']['rows']
    r5_bad = []
    for i, r in enumerate(s9r):
        for c, suf in (('V_pair_eur', '/V_pair'), ('V_pair_without_credit_eur', '/V_pair_no_credit_form')):
            k = pr[i][c]['key_path']
            v = v8d_pointer(json.loads(v8d_file(pr[i][c]['path']).decode('utf-8')), k)
            if not (k.endswith(suf) and re.fullmatch(r'/table/\d+' + suf, k) and float(r[c]) == v):
                r5_bad.append([i, c, k, r[c], v])
    byrow = {r['evaluation']: r for r in s9r}
    vline = [ln for ln in tex3['s9.tex'].splitlines() if ln.startswith('$V$ against no storage')]
    printed = [x.strip().rstrip('\\').strip() for x in vline[0].split('&')[1:]] if len(vline) == 1 else None
    want_p = [f"{float(byrow[e]['V_pair_eur']):.1f}" for e in ('E71', 'E72', 'E23')]
    d_cr, d_nc = col_desc(rd3, 'S9_aging_selected_plan.csv', 'V_pair_eur'), \
        col_desc(rd3, 'S9_aging_selected_plan.csv', 'V_pair_without_credit_eur')
    forms_ok = bool(d_cr and d_nc and 'credit form' in d_cr and 'Table S15' in d_cr and 'no-credit form' in d_nc
                    and 'no-credit form' not in d_cr)
    _, s9r2, _ = read_csv(mem2['S9_aging_selected_plan.csv'])
    _, s8r, _ = read_csv(zcsv['S8_pairwise_comparisons.csv'])
    s8v = {}       # the S8 comparisons of these evaluations with no storage (E14): their V = the credit-form column
    for r in s8r:
        mm = re.fullmatch(r'(?:I \+ Q of )?(E\d+) - (?:F\()?E14\)?', r['operands'])
        if mm and mm.group(1) in byrow and r['V_pair_eur'] != '':      # classified comparisons (V given)
            s8v[r['no']] = [mm.group(1), r['V_pair_eur'], byrow[mm.group(1)]['V_pair_eur']]
    s8v_ok = len(s8v) >= 5 and all(a == b for _e, a, b in s8v.values())
    _ok(not r5_bad and printed == want_p and forms_ok and s9r == s9r2 and s8v_ok,
        f'D8.6 R5: S9_aging_selected_plan.csv V_pair_eur = /table/i/V_pair (credit form), V_pair_without_credit_eur = '
        f'/table/i/V_pair_no_credit_form (5 rows each, exact) {r5_bad[:3]}; Table S15 prints the credit form '
        f'{printed} = {want_p}; README describes both by form {forms_ok}; CSV unchanged from draft 2 {s9r == s9r2}; '
        f'the Table S12 rows of these comparisons use the credit form {s8v_ok} ({sorted(s8v)})')
    out['R5'] = {'s12_rows_with_these_evaluations': s8v, 'faults': r5_bad, 'table_s15_printed': printed, 'credit_form_of_rows_E71_E72_E23': want_p,
                 'descriptions': {'V_pair_eur': d_cr, 'V_pair_without_credit_eur': d_nc},
                 'csv_unchanged_from_draft2': s9r == s9r2, 'added_column': None,
                 'note': 'the credit-form column (V_pair_eur) is already present beside the no-credit-form column; no '
                         'column added'}
    # (7) numeric diff draft 2 -> draft 3: every CSV cell; every number of the TeX outside the S12 Where cells
    csv_diff = []
    for n in sorted(set(n for n in mem2 if n.endswith('.csv')) | set(zcsv)):
        if n not in mem2 or n not in zcsv:
            csv_diff.append([n, 'file only in one draft'])
            continue
        h2, a2, _ = read_csv(mem2[n])
        h3, a3, _ = read_csv(zcsv[n])
        if h2 != h3 or len(a2) != len(a3):
            csv_diff.append([n, 'shape', [len(h2), len(a2)], [len(h3), len(a3)]])
            continue
        for i, (x, y) in enumerate(zip(a2, a3)):
            for c in h2:
                if x[c] != y[c]:
                    # the paper's own words and locations ('4.2', '85.7; positive savings') are text, not record numbers
                    kind = 'text' if c in ('where_in_paper', 'written_in_paper') else 'numeric' if \
                        v8d_float(x[c]) is not None or v8d_float(y[c]) is not None else 'text'
                    csv_diff.append([n, i, x.get('no') or x.get('row') or '', c, kind, x[c], y[c]])
    num_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'numeric']
    text_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'text']
    # R6 adds the written words of the new locations: 'more than doubles' (D47), 'positive savings' (D51, D52); D20 /
    # D21 already list 'unresolved'
    added_words = {'D47': 'more than doubles', 'D51': 'positive savings', 'D52': 'positive savings'}
    text_ok = sorted((d[0], d[2], d[3]) for d in text_cells) == sorted(
        [('S8_pairwise_comparisons.csv', no, 'where_in_paper') for no in ('D20', 'D21', 'D47', 'D51', 'D52', 'D80')] +
        [('S8_pairwise_comparisons.csv', no, 'written_in_paper') for no in added_words]) and \
        all(d[6] == w3[d[2]] if d[3] == 'where_in_paper' else d[6] == d[5] + '; ' + added_words[d[2]]
            for d in text_cells)
    tok = re.compile(r'(?<![A-Za-z])\d+(?:[.,]\d+)*')
    tex_diff = {}
    for f in sorted(set(tex2) | set(tex3)):
        def strip(t):
            return '\n'.join(' & '.join(ln.split(' & ')[:-1]) if re.match(r'^D\d+ & ', ln) else ln
                             for ln in t.splitlines())
        a, b = tok.findall(strip(tex2.get(f, ''))), tok.findall(strip(tex3.get(f, '')))
        if a != b:
            sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
            tex_diff[f] = [[op, a[i1:i2], b[j1:j2]] for op, i1, i2, j1, j2 in sm.get_opcodes() if op != 'equal']
    same_tex = {f: tex2.get(f) == tex3.get(f) for f in sorted(set(tex2) | set(tex3))}
    map_ok = sorted((x['kind'], x['number'], x['label']) for x in rec2['map']) == \
        sorted((x['kind'], x['number'], x['label']) for x in rec['map'])
    _ok(not num_cells and not [d for d in csv_diff if len(d) <= 4] and text_ok and not tex_diff and map_ok and
        all(v for f, v in same_tex.items() if f != 's8.tex'),
        f'D8.7 numeric diff draft 2 -> draft 3: {len(num_cells)} numeric CSV cells changed; {len(text_cells)} text '
        f'cells (S8 where_in_paper of D20, D21, D47, D51, D52, D80 and written_in_paper of D47, D51, D52 (the words '
        f'of the added locations) only: {text_ok}); TeX number changes outside the '
        f'Where cells {tex_diff}; TeX identical except s8.tex {[f for f, v in same_tex.items() if not v]}; the same '
        f'number for every label {map_ok}; pages {rec2["pdf"]["pages"]} -> {rec["pdf"]["pages"]}')
    out['numeric_diff'] = {'csv_numeric_cells_changed': num_cells, 'csv_text_cells_changed': text_cells,
                           'csv_other': [d for d in csv_diff if len(d) <= 4], 'tex_number_changes': tex_diff,
                           'tex_identical': same_tex, 'map_identical': map_ok,
                           'pages': [rec2['pdf']['pages'], rec['pdf']['pages']]}
    # (8) the location status and commit, unchanged from draft 2
    pv = prov['results']
    st_ok = (rec.get('location_column_status') == rec2.get('location_column_status') == V8D2_STATUS and
             pv['v8']['manuscript_rev'] == V8D2_REV and pv['v8'].get('draft') == 3 and
             pv['s8_where_numbered_v8']['status'] == V8D2_STATUS and
             'The locations in the paper are provisional.' in tex3['s8.tex'])
    _ok(st_ok, f'D8.8 locations at {V8D2_REV}, status {V8D2_STATUS!r} (as draft 2) in the record, the results '
               f'provenance (draft 3) and the S12 caption')
    out['status'] = {'record': rec.get('location_column_status'), 'results_rev': pv['v8']['manuscript_rev']}
    return out


def v8d4_against_draft3(sdir, rec, members, zcsv, prov, res):
    """D9 (task W-v8f): draft 4 against draft 3 (supplement_v8_draft3_31667b4): the three further class-only statements
    located (and nothing else changed), the v7 -> v8 location map, drafts 1-3 named as superseded."""
    import difflib
    d3 = os.path.join(REPO, V8D3_DIR)
    rec3 = json.load(open(os.path.join(d3, V8D3_RECORD), encoding='utf-8'))
    with zipfile.ZipFile(os.path.join(d3, rec3['zip']['name'])) as z:
        mem3 = {n: z.read(n) for n in z.namelist()}
    tex3 = {f: open(os.path.join(d3, f), encoding='utf-8').read() for f in sorted(os.listdir(d3)) if f.endswith('.tex')}
    tex4 = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(os.listdir(sdir))
            if f.endswith('.tex')}
    out = {}
    # (1) Table S12 against draft 3: atoms added = the ruling; none removed; the same rows
    w3, w4 = v8d2_where_cells(tex3['s8.tex']), v8d2_where_cells(tex4['s8.tex'])
    added, removed, changed = {}, {}, []
    for no in w4:
        a3 = {a for e in w3.get(no, '').split('; ') if e for a in v8d2_atoms(e)}
        a4 = {a for e in w4[no].split('; ') for a in v8d2_atoms(e)}
        if a4 - a3:
            added[no] = a4 - a3
        if a3 - a4:
            removed[no] = sorted(a3 - a4, key=str)
        if w3.get(no) != w4[no]:
            changed.append([no, w3.get(no), w4[no]])
    want = {}
    for (no, sec) in V8D4_ADDED:
        want.setdefault(no, set()).add((sec, None))
    two = {no: w for no, w in w4.items() for mm in re.finditer(r'(\d+)--(?:[A-Z]\.)?(\d+)', w)
           if int(mm.group(2)) - int(mm.group(1)) < 2}
    ms = subprocess.run(['git', '-C', os.path.join(REPO, V8D3_MS_CLONE), 'show', '31667b4:main.tex'],
                        capture_output=True, check=True).stdout.decode('utf-8').split('\n')
    heads = [(i, re.sub(r'\\textcolor\{blue\}\{(.*)\}', r'\1', mm.group(2)))
             for i, ln in enumerate(ms, 1) for mm in [re.match(r'\s*\\(section|subsection)\{(.*)\}\s*$', ln)] if mm]
    loc = {}
    for (no, sec), anchor in V8D4_ADDED.items():
        hits = [i for i, ln in enumerate(ms, 1) if anchor in ln]
        title = [t for i, t in heads if hits and i < hits[0]][-1:] if hits else []
        loc[f'{no} {sec}'] = {'anchor': anchor, 'lines': hits, 'section_title': title[0] if title else None,
                              'ok': len(hits) == 1 and title == [V8D3_SECTION_TITLE[sec]]}
    _ok(added == want and not removed and set(w3) == set(w4) and not two and all(v['ok'] for v in loc.values()),
        f'D9.1 Table S12 locations added = {dict((k, sorted(v, key=str)) for k, v in added.items())} (expected '
        f'{dict((k, sorted(v, key=str)) for k, v in want.items())}); none removed {removed}; the same rows; no '
        f'two-number range {two}; each anchor once at 31667b4 in its section '
        f'{ {k: (v["lines"], v["section_title"]) for k, v in loc.items()} }')
    # D9.0 controls, in memory: a planted extra location, a planted removed location and a planted numeric CSV change
    def atoms_diff(wa, wb):
        ad, rm = {}, {}
        for no in wb:
            xa = {a for e in wa.get(no, '').split('; ') if e for a in v8d2_atoms(e)}
            xb = {a for e in wb[no].split('; ') for a in v8d2_atoms(e)}
            if xb - xa:
                ad[no] = xb - xa
            if xa - xb:
                rm[no] = xa - xb
        return ad, rm
    p_add = dict(w4, D2=w4['D2'] + '; 4.7')
    p_rm = dict(w4, D47=w4['D47'].replace('; 4.6', ''))
    c_add, c_rm = atoms_diff(w3, p_add), atoms_diff(w3, p_rm)
    _, s8p, _ = read_csv(zcsv['S8_pairwise_comparisons.csv'])
    planted = dict(s8p[0], difference=repr(float(s8p[0]['difference']) + 1.0))
    ctl = {'planted extra location D2 + 4.7 caught': c_add[0] != want,
           'planted removed location D47 - 4.6 caught': bool(c_rm[1]),
           'planted S8 difference + 1 classed numeric': v8d_float(planted['difference']) is not None and
           planted['difference'] != s8p[0]['difference']}
    _ok(all(ctl.values()), f'D9.0 controls (in memory): {ctl}')
    out['controls'] = ctl
    out['locations'] = {'atoms_added': {k: sorted([list(x) for x in v]) for k, v in added.items()},
                        'atoms_removed': removed, 'changed_cells': changed, 'anchors': loc,
                        'manuscript': {'clone': V8D3_MS_CLONE, 'rev': '31667b4',
                                       'main_tex_sha256': _sha('\n'.join(ms).encode('utf-8'))}}
    # (2) numeric diff draft 3 -> draft 4: every CSV cell; every number of the TeX outside the S12 Where cells
    csv_diff = []
    for n in sorted(set(n for n in mem3 if n.endswith('.csv')) | set(zcsv)):
        if n not in mem3 or n not in zcsv:
            csv_diff.append([n, 'file only in one draft'])
            continue
        h3, a3_, _ = read_csv(mem3[n])
        h4, a4_, _ = read_csv(zcsv[n])
        if h3 != h4 or len(a3_) != len(a4_):
            csv_diff.append([n, 'shape', [len(h3), len(a3_)], [len(h4), len(a4_)]])
            continue
        for i, (x, y) in enumerate(zip(a3_, a4_)):
            for c in h3:
                if x[c] != y[c]:
                    kind = 'text' if c in ('where_in_paper', 'written_in_paper') else 'numeric' if \
                        v8d_float(x[c]) is not None or v8d_float(y[c]) is not None else 'text'
                    csv_diff.append([n, i, x.get('no') or x.get('row') or '', c, kind, x[c], y[c]])
    num_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'numeric']
    text_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'text']
    text_ok = sorted((d[0], d[2], d[3]) for d in text_cells) == sorted(
        [('S8_pairwise_comparisons.csv', no, c) for no in V8D4_WORDS for c in ('where_in_paper', 'written_in_paper')]) \
        and all(d[6] == w4[d[2]] if d[3] == 'where_in_paper' else
                set(d[6].split('; ')) == set(d[5].split('; ')) | {V8D4_WORDS[d[2]]} for d in text_cells)
    tok = re.compile(r'(?<![A-Za-z])\d+(?:[.,]\d+)*')
    tex_diff = {}
    for f in sorted(set(tex3) | set(tex4)):
        def strip(t):
            return '\n'.join(' & '.join(ln.split(' & ')[:-1]) if re.match(r'^D\d+ & ', ln) else ln
                             for ln in t.splitlines())
        a, b = tok.findall(strip(tex3.get(f, ''))), tok.findall(strip(tex4.get(f, '')))
        if a != b:
            sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
            tex_diff[f] = [[op, a[i1:i2], b[j1:j2]] for op, i1, i2, j1, j2 in sm.get_opcodes() if op != 'equal']
    same_tex = {f: tex3.get(f) == tex4.get(f) for f in sorted(set(tex3) | set(tex4))}
    s8_lines = [[x, y] for x, y in zip(tex3['s8.tex'].splitlines(), tex4['s8.tex'].splitlines()) if x != y]
    s8_only_where = len(tex3['s8.tex'].splitlines()) == len(tex4['s8.tex'].splitlines()) and all(
        x.rsplit(' & ', 1)[0] == y.rsplit(' & ', 1)[0] for x, y in s8_lines)
    map_ok = sorted((x['kind'], x['number'], x['label']) for x in rec3['map']) == \
        sorted((x['kind'], x['number'], x['label']) for x in rec['map'])
    rd3, rd4 = mem3['README.md'].decode('utf-8'), members['README.md'].decode('utf-8')
    same_other = {n: mem3.get(n) == members.get(n) for n in sorted(set(mem3) | set(members))
                  if n not in ('S8_pairwise_comparisons.csv', 'SHA256SUMS.txt')}
    _ok(not num_cells and not [d for d in csv_diff if len(d) <= 4] and text_ok and not tex_diff and map_ok and
        s8_only_where and all(v for f, v in same_tex.items() if f != 's8.tex') and rd3 == rd4 and
        all(same_other.values()),
        f'D9.2 numeric diff draft 3 -> draft 4: {len(num_cells)} numeric CSV cells changed; {len(text_cells)} text '
        f'cells (S8 where_in_paper and written_in_paper of {sorted(V8D4_WORDS)} only: {text_ok}); TeX number changes '
        f'outside the Where cells {tex_diff}; s8.tex lines changed only in the Where cell ({len(s8_lines)} lines) '
        f'{s8_only_where}; TeX identical except s8.tex {[f for f, v in same_tex.items() if not v]}; README and every '
        f'other zip member identical {rd3 == rd4 and all(same_other.values())}; the same number for every label '
        f'{map_ok}; pages {rec3["pdf"]["pages"]} -> {rec["pdf"]["pages"]}')
    out['numeric_diff'] = {'csv_numeric_cells_changed': num_cells, 'csv_text_cells_changed': text_cells,
                           'csv_other': [d for d in csv_diff if len(d) <= 4], 'tex_number_changes': tex_diff,
                           'tex_identical': same_tex, 's8_changed_lines': s8_lines, 'map_identical': map_ok,
                           'zip_members_identical': same_other, 'pages': [rec3['pdf']['pages'], rec['pdf']['pages']]}
    # (3) the v7 -> v8 location map of the build: its file = the record; every S8 row; v8_no <-> v7_no = draft 1's
    lm = rec.get('v8', {}).get('location_map') or {}
    lm_b = v8d_file(lm.get('path', '')) if lm.get('path') else None
    lm_rows = list(csv.DictReader(io.StringIO(lm_b.decode('utf-8')))) if lm_b else []
    _, s8r, _ = read_csv(zcsv['S8_pairwise_comparisons.csv'])
    with open(os.path.join(REPO, V8D4_LOCMAP_DRAFT1), encoding='utf-8') as h:
        ref = {r['v8_no']: r['v7_no'] for r in csv.DictReader(h)}
    mine = {r['v8_no']: r['v7_no'] for r in lm_rows if r['status'] != 'dropped'}
    dropped = sorted((r['v7_no'], r['id']) for r in lm_rows if r['status'] == 'dropped')
    v7rec_rows = json.load(open(os.path.join(REPO, MR, 'supplement_v6_build', 'parts', 'results_v3', 'provenance.json'),
                                encoding='utf-8'))['s8_where_numbered']['rows']
    v7ids = {r['no']: r['id'] for r in v7rec_rows}
    cw = [r for r in lm_rows if r['status'] == 'carried' and v7ids.get(r['v7_no']) != r['id']]
    s8w = {r['no']: r['where_in_paper'] for r in s8r}
    wcol = [c for c in (lm_rows[0].keys() if lm_rows else []) if c.startswith('v8_where_')]
    w_bad = [r['v8_no'] for r in lm_rows if r['status'] != 'dropped' and wcol and r[wcol[0]] != s8w.get(r['v8_no'])]
    lm_ok = (lm_b is not None and _sha(lm_b) == lm.get('sha256') and mine == ref and
             [(r['v8_no'], r['v7_no']) for r in lm_rows if r['status'] != 'dropped'] ==
             [(r['no'], r['v7_no']) for r in s8r] and not cw and not w_bad and
             sorted(r['v7_no'] for r in lm_rows if r['status'] != 'new') == sorted(v7ids) and
             {'v8_no', 'v7_no', 'status'} <= set(lm_rows[0].keys()))
    _ok(lm_ok, f'D9.3 location map {lm.get("path")}: sha256 = record; {len(lm_rows)} rows '
               f'({ {k: sum(r["status"] == k for r in lm_rows) for k in ("carried", "new", "dropped")} }); v8_no <-> '
               f'v7_no = the draft-1 map {V8D4_LOCMAP_DRAFT1} ({mine == ref}); = S8 no / v7_no; carried ids = v7 ids '
               f'{not cw}; v8 locations = S8 where_in_paper {w_bad[:5]}; every v7 row once; dropped {dropped}')
    out['location_map'] = {'path': lm.get('path'), 'sha256': _sha(lm_b) if lm_b else None, 'rows': len(lm_rows),
                           'v8_v7_equal_to_draft1_map': mine == ref,
                           'differences': sorted([k, ref.get(k), mine.get(k)] for k in set(ref) | set(mine)
                                                 if ref.get(k) != mine.get(k)), 'dropped': dropped}
    # (4) predecessor v7; drafts 1-3 named as superseded drafts
    sd = {d['draft']: d for d in rec.get('superseded_drafts', [])}
    sd_bad = []
    for k, (dd, pre) in V8D4_SUPERSEDED.items():
        d = sd.get(k)
        if d is None:
            sd_bad.append([k, 'missing'])
            continue
        r0 = json.load(open(os.path.join(REPO, dd, os.path.basename(d['record'])), encoding='utf-8'))
        z0 = _sha(open(os.path.join(REPO, dd, r0['zip']['name']), 'rb').read())
        p0 = _sha(open(os.path.join(REPO, dd, r0['pdf']['name']), 'rb').read())
        if not (d['dir'] == dd and d['zip_sha256'] == z0 == r0['zip']['sha256'] and z0.startswith(pre) and
                d['pdf_sha256'] == p0 == r0['pdf']['sha256'] and d['zip'] == r0['zip']['name']):
            sd_bad.append([k, d, z0, p0])
    pred_ok = rec['predecessor'].get('version') == 7 and rec['predecessor'] == rec3['predecessor']
    _ok(pred_ok and not sd_bad and sorted(sd) == [1, 2, 3] and rec['v8'].get('superseded_drafts') ==
        rec.get('superseded_drafts'),
        f'D9.4 predecessor v7 ({rec["predecessor"].get("zip")}), as draft 3; superseded drafts '
        f'{ {k: (d["dir"], d["zip_sha256"][:8], d["pdf_sha256"][:8]) for k, d in sd.items()} } = the files {sd_bad}')
    out['superseded'] = {'predecessor': rec['predecessor'], 'superseded_drafts': rec.get('superseded_drafts'),
                         'faults': sd_bad}
    # (5) the location status and commit, unchanged from draft 3
    pv = prov['results']
    st_ok = (rec.get('location_column_status') == rec3.get('location_column_status') == V8D2_STATUS and
             pv['v8']['manuscript_rev'] == V8D2_REV and pv['v8'].get('draft') == 4 and
             pv['s8_where_numbered_v8']['status'] == V8D2_STATUS and rec.get('draft') is True and
             'The locations in the paper are provisional.' in tex4['s8.tex'])
    _ok(st_ok, f'D9.5 locations at {V8D2_REV}, status {V8D2_STATUS!r} (as draft 3) in the record, the results '
               f'provenance (draft 4) and the S12 caption')
    out['status'] = {'record': rec.get('location_column_status'), 'results_rev': pv['v8']['manuscript_rev'],
                     'results_draft': pv['v8'].get('draft')}
    return out


def v8_final_against_draft4(sdir, rec, members, zcsv, prov, res):
    """D10 (task W-v8g): the FINAL supplement v8 (Overleaf b5e6550) against draft 4 (supplement_v8_draft4_31667b4)."""
    import difflib
    d4 = os.path.join(REPO, V8D4_DIR)
    rec4 = json.load(open(os.path.join(d4, V8D4_RECORD), encoding='utf-8'))
    with zipfile.ZipFile(os.path.join(d4, rec4['zip']['name'])) as z:
        mem4 = {n: z.read(n) for n in z.namelist()}
    tex4 = {f: open(os.path.join(d4, f), encoding='utf-8').read() for f in sorted(os.listdir(d4)) if f.endswith('.tex')}
    texf = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(os.listdir(sdir))
            if f.endswith('.tex')}
    pv = prov['results']
    out = {}
    # (1) Table S12: the same rows in the same order; every changed Where cell = the change the results part recorded
    w4, wf = v8d2_where_cells(tex4['s8.tex']), v8d2_where_cells(texf['s8.tex'])
    changed = [[no, w4.get(no), wf[no]] for no in wf if w4.get(no) != wf[no]]
    fa = pv.get('v8_final_against_draft4') or {}
    _, s8f, _ = read_csv(zcsv['S8_pairwise_comparisons.csv'])
    id_of = {r['no']: r['id'] for r in pv['s8_where_numbered_v8']['rows']}     # the S8 CSV holds no id column
    rec_changed = fa.get('where_changed') or {}
    unexplained = [c for c in changed if id_of.get(c[0]) not in rec_changed]
    two = {no: w for no, w in wf.items() for mm in re.finditer(r'(\d+)--(?:[A-Z]\.)?(\d+)', w)
           if int(mm.group(2)) - int(mm.group(1)) < 2}
    _ok(list(w4) == list(wf) and fa.get('same_ids_numbers_order') is True and not fa.get('rows_only_in_final') and
        not fa.get('rows_only_in_draft4') and len(changed) == len(rec_changed) and not unexplained and not two,
        f'D10.1 Table S12 against draft 4: the same {len(wf)} rows in the same order ({list(w4) == list(wf)}; results '
        f'part: same ids, numbers, order {fa.get("same_ids_numbers_order")}); Where cells changed {changed} = the '
        f'results part\'s record {rec_changed} (unexplained {unexplained}); no two-number range {two}')
    out['locations'] = {'where_cells_changed': changed, 'results_part_where_changed': rec_changed}
    # (2) the anchor alternatives of the final commit: recorded by the results part, each check passed
    alts = (pv.get('v8_final_anchor_alternatives') or {}).get('anchors') or {}
    ck = json.load(open(os.path.join(REPO, rec['parts']['dirs']['results'], 'checks.json'), encoding='utf-8'))
    alt_checks = [c for c in ck['checks'] if c['id'].startswith('v8_final_anchor_alternative::')]
    ms = subprocess.run(['git', '-C', os.path.join(REPO, V8D3_MS_CLONE), 'show', f'{V8F_FULL}:main.tex'],
                        capture_output=True, check=True).stdout.decode('utf-8').split('\n')
    alt_lines = {old: [i for i, ln in enumerate(ms, 1) if a['anchor'] in ln] for old, a in alts.items()}
    _ok(len(alts) == 3 and len(alt_checks) == 3 and all(c['ok'] for c in alt_checks) and
        all(len(v) == 1 and v == alts[k]['lines'] for k, v in alt_lines.items()) and ck['all_ok'] is True,
        f'D10.2 anchor alternatives at {V8F_REV}: {[(a["anchor"][:50], a["section"], a["lines"]) for a in alts.values()]}'
        f'; results-part checks {[(c["id"][:60], c["ok"]) for c in alt_checks]}; each once in git show '
        f'{V8F_REV}:main.tex {alt_lines}; results part all checks ok {ck["all_ok"]} ({ck["n_ok"]}/{ck["n_checks"]})')
    out['anchor_alternatives'] = {'recorded': alts, 'checks': alt_checks, 'lines_git_show': alt_lines}
    # (3) numeric diff draft 4 -> final: every CSV cell; every number of the TeX outside the S12 Where cells
    words = {w0: w1 for a in alts.values() for w0, w1 in a['written'].items()}
    csv_diff = []
    for n in sorted(set(n for n in mem4 if n.endswith('.csv')) | set(zcsv)):
        if n not in mem4 or n not in zcsv:
            csv_diff.append([n, 'file only in one build'])
            continue
        h4, a4_, _ = read_csv(mem4[n])
        hf, af_, _ = read_csv(zcsv[n])
        if h4 != hf or len(a4_) != len(af_):
            csv_diff.append([n, 'shape', [len(h4), len(a4_)], [len(hf), len(af_)]])
            continue
        for i, (x, y) in enumerate(zip(a4_, af_)):
            for c in h4:
                if x[c] != y[c]:
                    kind = 'text' if c in ('where_in_paper', 'written_in_paper') else 'numeric' if \
                        v8d_float(x[c]) is not None or v8d_float(y[c]) is not None else 'text'
                    csv_diff.append([n, i, x.get('no') or x.get('row') or '', c, kind, x[c], y[c]])
    num_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'numeric']
    text_cells = [d for d in csv_diff if len(d) > 4 and d[4] == 'text']
    def explained(d):
        return d[0] == 'S8_pairwise_comparisons.csv' and (
            (d[3] == 'where_in_paper' and d[6] == wf.get(d[2]) and id_of.get(d[2]) in rec_changed) or
            (d[3] == 'written_in_paper' and d[6].split('; ') == [words.get(w, w) for w in d[5].split('; ')]))
    text_bad = [d for d in text_cells if not explained(d)]
    tok = re.compile(r'(?<![A-Za-z])\d+(?:[.,]\d+)*')

    def strip(t):
        return '\n'.join(' & '.join(ln.split(' & ')[:-1]) if re.match(r'^D\d+ & ', ln) else ln for ln in t.splitlines())
    tex_diff = {}
    for f in sorted(set(tex4) | set(texf)):
        a, b = tok.findall(strip(tex4.get(f, ''))), tok.findall(strip(texf.get(f, '')))
        if a != b:
            sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
            tex_diff[f] = [[op, a[i1:i2], b[j1:j2]] for op, i1, i2, j1, j2 in sm.get_opcodes() if op != 'equal']
    same_tex = {f: tex4.get(f) == texf.get(f) for f in sorted(set(tex4) | set(texf))}
    l4, lf = tex4['s8.tex'].splitlines(), texf['s8.tex'].splitlines()
    s8_lines = [[x, y] for x, y in zip(l4, lf) if x != y]
    s8_ok = len(l4) == len(lf) and all(
        (x.rsplit(' & ', 1)[0] == y.rsplit(' & ', 1)[0] and re.match(r'^D\d+ & ', x)) or
        (V8F_CAPTION in x and y == x.replace(' ' + V8F_CAPTION, '').replace(V8F_CAPTION + ' ', '').replace(
            V8F_CAPTION, '')) for x, y in s8_lines)
    caption_lines = [p for p in s8_lines if V8F_CAPTION in p[0]]
    rd4, rdf = mem4['README.md'].decode('utf-8'), members['README.md'].decode('utf-8')
    rd_diff = [ln for ln in difflib.unified_diff(rd4.splitlines(), rdf.splitlines(), lineterm='', n=0)
               if ln[:1] in '+-' and not ln.startswith(('+++', '---'))]
    rd_ok = rd_diff == ['-' + V8F_README[0], '+' + V8F_README[1]]
    same_other = {n: mem4.get(n) == members.get(n) for n in sorted(set(mem4) | set(members))
                  if n not in ('S8_pairwise_comparisons.csv', 'SHA256SUMS.txt', 'README.md')}
    s8_csv_same = mem4['S8_pairwise_comparisons.csv'] == members['S8_pairwise_comparisons.csv']
    map_ok = sorted((x['kind'], x['number'], x['label']) for x in rec4['map']) == \
        sorted((x['kind'], x['number'], x['label']) for x in rec['map'])
    _ok(not num_cells and not [d for d in csv_diff if len(d) <= 4] and not text_bad and not tex_diff and map_ok and
        s8_ok and len(caption_lines) == 1 and all(v for f, v in same_tex.items() if f != 's8.tex') and rd_ok and
        all(same_other.values()) and V8F_CAPTION not in texf['s8.tex'],
        f'D10.3 numeric diff draft 4 -> final: {len(num_cells)} numeric CSV cells changed; {len(text_cells)} text '
        f'cells changed {[d[2:4] + d[5:] for d in text_cells]} (outside S8 Where / written-as-recorded: {text_bad}); '
        f'TeX number changes outside the Where cells {tex_diff}; s8.tex lines changed only in the Where cell or by the '
        f'removed caption sentence {s8_ok} ({len(s8_lines)} lines, caption {len(caption_lines)}); TeX identical except '
        f's8.tex {[f for f, v in same_tex.items() if not v]}; README only the "(provisional)" line {rd_ok} {rd_diff}; '
        f'every other zip member identical {all(same_other.values())} (S8 CSV identical {s8_csv_same}); the same '
        f'number for every label {map_ok}; pages {rec4["pdf"]["pages"]} -> {rec["pdf"]["pages"]}')
    out['numeric_diff'] = {'csv_numeric_cells_changed': num_cells, 'csv_text_cells_changed': text_cells,
                           'csv_text_cells_not_explained': text_bad, 'csv_other': [d for d in csv_diff if len(d) <= 4],
                           'tex_number_changes': tex_diff, 'tex_identical': same_tex, 's8_changed_lines': s8_lines,
                           'readme_diff': rd_diff, 'map_identical': map_ok, 'zip_members_identical': same_other,
                           'pages': [rec4['pdf']['pages'], rec['pdf']['pages']]}
    # D10.0 controls, in memory: a planted numeric CSV change, a planted written word, a planted Where change
    planted_num = dict(s8f[0], difference=repr(float(s8f[0]['difference']) + 1.0))
    r20 = [r for r in s8f if r['written_in_paper'].endswith('undetermined')][:1]
    p_word = ['S8_pairwise_comparisons.csv', 0, r20[0]['no'] if r20 else 'D20', 'written_in_paper', 'text',
              r20[0]['written_in_paper'].replace('undetermined', 'unresolved') if r20 else 'unresolved',
              r20[0]['written_in_paper'].replace('undetermined', 'resolved') if r20 else 'resolved']
    p_where = ['S8_pairwise_comparisons.csv', 1, 'D2', 'where_in_paper', 'text', wf.get('D2'), (wf.get('D2') or '') +
               '; 4.7']
    ctl = {'planted S8 difference + 1 classed numeric': v8d_float(planted_num['difference']) is not None and
           planted_num['difference'] != s8f[0]['difference'],
           'planted written word (undetermined -> resolved) not explained': not explained(p_word),
           'planted Where change (D2 + 4.7) not explained': not explained(p_where),
           'the recorded written change explained': bool(r20) and explained(
               ['S8_pairwise_comparisons.csv', 0, r20[0]['no'], 'written_in_paper', 'text',
                r20[0]['written_in_paper'].replace('undetermined', 'unresolved'), r20[0]['written_in_paper']])}
    _ok(all(ctl.values()), f'D10.0 controls (in memory): {ctl}')
    out['controls'] = ctl
    # (4) the v7 -> v8 location map: its file = the record; v8_no <-> v7_no = the draft-4 map and the draft-1 map
    lm = rec.get('v8', {}).get('location_map') or {}
    lm_b = v8d_file(lm.get('path', '')) if lm.get('path') else None
    lm_rows = list(csv.DictReader(io.StringIO(lm_b.decode('utf-8')))) if lm_b else []
    refs = {}
    for name, path in (('draft4', V8F_LOCMAP_DRAFT4), ('draft1', V8D4_LOCMAP_DRAFT1)):
        with open(os.path.join(REPO, path), encoding='utf-8') as h:
            refs[name] = {r['v8_no']: r['v7_no'] for r in csv.DictReader(h) if r.get('status', '') != 'dropped'}
    mine = {r['v8_no']: r['v7_no'] for r in lm_rows if r['status'] != 'dropped'}
    with open(os.path.join(REPO, V8F_LOCMAP_DRAFT4), encoding='utf-8') as h:
        d4rows = list(csv.DictReader(h))
    dropped = sorted((r['v7_no'], r['id']) for r in lm_rows if r['status'] == 'dropped')
    dropped4 = sorted((r['v7_no'], r['id']) for r in d4rows if r['status'] == 'dropped')
    s8w = {r['no']: r['where_in_paper'] for r in s8f}
    wcol = [c for c in (lm_rows[0].keys() if lm_rows else []) if c.startswith('v8_where_')]
    w_bad = [r['v8_no'] for r in lm_rows if r['status'] != 'dropped' and wcol and r[wcol[0]] != s8w.get(r['v8_no'])]
    lm_ok = (lm_b is not None and _sha(lm_b) == lm.get('sha256') and mine == refs['draft4'] and
             mine == refs['draft1'] and dropped == dropped4 and len(lm_rows) == len(d4rows) and not w_bad and
             [(r['v8_no'], r['v7_no']) for r in lm_rows if r['status'] != 'dropped'] ==
             [(r['no'], r['v7_no']) for r in s8f] and wcol == [f'v8_where_{V8F_REV}'])
    _ok(lm_ok, f'D10.4 location map {lm.get("path")}: sha256 = record; {len(lm_rows)} rows '
               f'({ {k: sum(r["status"] == k for r in lm_rows) for k in ("carried", "new", "dropped")} }); v8_no <-> '
               f'v7_no = the draft-4 map {V8F_LOCMAP_DRAFT4} ({mine == refs["draft4"]}) and the draft-1 map '
               f'({mine == refs["draft1"]}); dropped = draft 4 {dropped == dropped4} {dropped}; = S8 no / v7_no; v8 '
               f'locations = S8 where_in_paper {w_bad[:5]}; column {wcol}')
    out['location_map'] = {'path': lm.get('path'), 'sha256': _sha(lm_b) if lm_b else None, 'rows': len(lm_rows),
                           'v8_v7_equal_to_draft4_map': mine == refs['draft4'],
                           'v8_v7_equal_to_draft1_map': mine == refs['draft1'],
                           'differences_draft4': sorted([k, refs['draft4'].get(k), mine.get(k)]
                                                        for k in set(refs['draft4']) | set(mine)
                                                        if refs['draft4'].get(k) != mine.get(k)),
                           'dropped': dropped}
    # (5) predecessor v7; drafts 1-4 named as superseded drafts
    sd = {d['draft']: d for d in rec.get('superseded_drafts', [])}
    sd_bad = []
    for k, (dd, pre) in V8F_SUPERSEDED.items():
        d = sd.get(k)
        if d is None:
            sd_bad.append([k, 'missing'])
            continue
        r0 = json.load(open(os.path.join(REPO, dd, os.path.basename(d['record'])), encoding='utf-8'))
        z0 = _sha(open(os.path.join(REPO, dd, r0['zip']['name']), 'rb').read())
        p0 = _sha(open(os.path.join(REPO, dd, r0['pdf']['name']), 'rb').read())
        if not (d['dir'] == dd and d['zip_sha256'] == z0 == r0['zip']['sha256'] and z0.startswith(pre) and
                d['pdf_sha256'] == p0 == r0['pdf']['sha256'] and d['zip'] == r0['zip']['name']):
            sd_bad.append([k, d, z0, p0])
    pred_ok = rec['predecessor'].get('version') == 7 and rec['predecessor'] == rec4['predecessor']
    _ok(pred_ok and not sd_bad and sorted(sd) == [1, 2, 3, 4] and rec['v8'].get('superseded_drafts') ==
        rec.get('superseded_drafts'),
        f'D10.5 predecessor v7 ({rec["predecessor"].get("zip")}), as draft 4; superseded drafts '
        f'{ {k: (d["dir"], d["zip_sha256"][:8], d["pdf_sha256"][:8]) for k, d in sd.items()} } = the files {sd_bad}')
    out['superseded'] = {'predecessor': rec['predecessor'], 'superseded_drafts': rec.get('superseded_drafts'),
                         'faults': sd_bad}
    # (6) the final status and commit
    fi = rec.get('final') or {}
    st_ok = (rec.get('location_column_status') == V8F_STATUS and rec.get('draft') is False and
             pv['v8']['manuscript_rev'] == V8F_REV and pv['v8'].get('draft') == 'final' and
             pv['s8_where_numbered_v8']['status'] == V8F_STATUS and pv['s8_where_numbered_v8']['rev'] == V8F_REV and
             (pv['v8'].get('final') or {}).get('commit_full') == V8F_FULL and fi.get('manuscript_commit_full') ==
             V8F_FULL and fi.get('manuscript_rev') == V8F_REV and V8F_CAPTION not in texf['s8.tex'] and
             'provisional' not in texf['s8.tex'] and 'provisional' not in rdf)
    _ok(st_ok, f'D10.6 locations at {V8F_REV} ({V8F_FULL}), status {V8F_STATUS!r} in the record, the results '
               f'provenance (draft "final") and the S12 caption; draft False; no "provisional" in s8.tex or the README')
    out['status'] = {'record': rec.get('location_column_status'), 'results_rev': pv['v8']['manuscript_rev'],
                     'results_draft': pv['v8'].get('draft'), 'final': fi}
    return out


def main_v8_draft(args):
    sdir = os.path.join(REPO, args.supplement_dir) if not os.path.isabs(args.supplement_dir) else args.supplement_dir
    odir = args.out_dir or sdir
    out_json = os.path.join(odir, V8D_RESULT)
    if os.path.exists(out_json):
        _log(f'refused: {out_json} exists (never overwritten)')
        return 1
    res = {'stage': 'P5.15 S56 W-v8a: supplement v8 draft verifier (zero solves)' if V8D_DRAFT == 1 else
                    'P5.15 S56 W-v8c: supplement v8 draft 2 verifier (zero solves)' if V8D_DRAFT == 2 else
                    'P5.15 S56 W-v8e: supplement v8 draft 3 verifier (zero solves)' if V8D_DRAFT == 3 else
                    'P5.15 S56 W-v8f: supplement v8 draft 4 verifier (zero solves)' if V8D_DRAFT == 4 else
                    'P5.15 S56 W-v8g: supplement v8 FINAL verifier (zero solves)',
           'supplement_dir': sdir if os.path.isabs(args.supplement_dir) else args.supplement_dir}
    # D0
    rec = json.load(open(os.path.join(sdir, V8D_RECORD), encoding='utf-8'))
    zb = open(os.path.join(sdir, rec['zip']['name']), 'rb').read()
    with zipfile.ZipFile(io.BytesIO(zb)) as z:
        infos = z.infolist()
        members = {i.filename: z.read(i.filename) for i in infos}
        meta_ok = [i.filename for i in infos] == sorted(members) and all(
            i.date_time == (1980, 1, 1, 0, 0, 0) and i.external_attr == 0o100644 << 16 and
            i.compress_type == zipfile.ZIP_STORED for i in infos)
    sums = dict(reversed(ln.split('  ', 1)) for ln in members['SHA256SUMS.txt'].decode().splitlines())
    files_bad = [f['name'] for f in rec['files'] if not os.path.isfile(os.path.join(sdir, f['name'])) or
                 _sha(open(os.path.join(sdir, f['name']), 'rb').read()) != f['sha256']]
    _ok(_sha(zb) == rec['zip']['sha256'] and meta_ok and
        sums == {n: _sha(b) for n, b in members.items() if n != 'SHA256SUMS.txt'} and
        {m['name']: m['sha256'] for m in rec['members']} == {n: _sha(b) for n, b in members.items()},
        f'D0 zip {rec["zip"]["name"]} sha256 = record; {len(members)} entries sorted, dated, 0644, stored; SHA256SUMS '
        f'and the record inventory = the entries')
    _ok(not files_bad, f'D0 every file of the record present with its sha256 ({len(rec["files"])} files) {files_bad}')
    _ok(rec.get('location_column_status') == V8D_STATUS and rec.get('draft') is (V8D_DRAFT != 'final'),
        f'D0 record: location_column_status = {rec.get("location_column_status")!r}; draft {rec.get("draft")}')
    res['D0'] = {'zip': rec['zip']['name'], 'zip_sha256': _sha(zb), 'entries': sorted(members),
                 'files_bad': files_bad, 'location_column_status': rec.get('location_column_status')}
    # D1
    pdirs = rec['parts']['dirs']
    part_csv = {}
    for p, d in pdirs.items():
        cd = os.path.join(REPO, d, 'csv')
        for f in sorted(os.listdir(cd)):
            part_csv[f] = open(os.path.join(cd, f), 'rb').read()
    zcsv = {n: b for n, b in members.items() if n.endswith('.csv')}
    inv_bad = [f for f, h in rec['parts']['files_sha256'].items()
               if v8d_file(f) is None or _sha(v8d_file(f)) != h]
    _ok(part_csv == zcsv and not inv_bad, f'D1 the {len(zcsv)} CSVs of the zip = the parts\' CSVs; the parts\' '
                                          f'{len(rec["parts"]["files_sha256"])} files = the record inventory {inv_bad}')
    prov = {p: json.load(open(os.path.join(REPO, d, 'provenance.json'), encoding='utf-8')) for p, d in pdirs.items()}
    # v7's data package
    v7rec = json.load(open(os.path.join(REPO, V8D_V7_DIR, 'supplement_v7_record.json'), encoding='utf-8'))
    with zipfile.ZipFile(os.path.join(REPO, V8D_V7_DIR, v7rec['zip']['name'])) as z:
        v7 = {n: z.read(n) for n in z.namelist() if n.endswith('.csv')}
    # D2
    spec = json.loads(v8d_file(V8D_SPEC).decode('utf-8'))
    mults = [v8d_pointer(spec, k) for k in V8D_SPEC_KEYS]
    m = float(mults[0])
    _, r8, _ = read_csv(zcsv['S1_market_scenarios.csv'])
    _, r7, _ = read_csv(v7['S1_market_scenarios.csv'])
    hrs = [f'h{h:02d}' for h in range(24)]
    key = lambda r: (r['year'], r['season'], r['price'], r['profile'])
    k7 = {key(r): r for r in r7}
    n_flex = n_en = 0
    bad = []
    for r in r8:
        o = k7.get(key(r))
        if o is None:
            bad.append(['missing in v7', key(r)])
            continue
        if r['price'] == 'flexibility':
            n_flex += 1
            if r['price_level'] != '1x' or any(float(r[h]) != m * float(o[h]) for h in hrs):
                bad.append(['flexibility', key(r)])
        else:
            n_en += 1
            if r['price_level'] != '' or any(r[h] != o[h] for h in hrs):
                bad.append(['energy', key(r)])
    spot = [r for r in r8 if key(r) == ('2025', 'Spring', 'flexibility', 'expected')]
    spot7 = k7.get(('2025', 'Spring', 'flexibility', 'expected'))
    spot_ok = bool(spot) and f'{float(spot7["h00"]):.2f}' == '48.90' and f'{float(spot[0]["h00"]):.2f}' == '97.80'
    _ok(mults[0] == mults[1] == 2.0 and not bad and len(r8) == len(r7) and n_flex and n_en and spot_ok,
        f'D2 S1_market_scenarios.csv: multiplier {mults} (phase spec, settled and exit); {n_flex} flexibility rows = '
        f'{m} x v7 (every hour, exact), {n_en} energy rows unchanged; spot 2025 Spring expected h00 '
        f'{spot7 and spot7["h00"]} -> {spot and spot[0]["h00"]} {bad[:3]}')
    res['D2'] = {'multiplier': mults, 'flex_rows': n_flex, 'energy_rows': n_en, 'faults': bad,
                 'spot': [spot7 and spot7['h00'], spot and spot[0]['h00']]}
    # D3
    d3 = {}
    for old, new in V8D_S6.items():
        h7, a, _ = read_csv(v7[old])
        h8, b, _ = read_csv(zcsv[new])
        diff = [[i, c, x[c], y[V8D_RENAME.get(c, c)]] for i, (x, y) in enumerate(zip(a, b)) for c in h7
                if x[c] != y[V8D_RENAME.get(c, c)]]
        d3[new] = {'rows': [len(a), len(b)], 'differences': diff,
                   'price_level': sorted({y['price_level'] for y in b})}
    h7, a7, _ = read_csv(v7['S7_evaluation_record.csv'])
    h8, a8, _ = read_csv(zcsv['S7_evaluation_record.csv'])
    s7 = {r['row']: r for r in a8}
    num_diff, txt_diff = [], []
    for x in a7:
        y = s7.get(x['row'])
        for c in h7:
            yc = V8D_RENAME.get(c, c)
            yv = y[yc] if c != 'Pi_eur' else (y['Pi_eur'] or y['priced_interface_mismatch_eur'])
            if x[c] == yv:
                continue
            (num_diff if v8d_float(x[c]) is not None or v8d_float(yv) is not None else txt_diff).append(
                [x['row'], c, x[c], yv])
    d3['S7_evaluation_record.csv'] = {'v7_rows': len(a7), 'v8_rows': len(a8),
                                      'added_rows': [r['row'] for r in a8 if r['row'] not in {x['row'] for x in a7}],
                                      'numeric_differences': num_diff, 'text_differences': txt_diff}
    h7, b7, _ = read_csv(v7['S8_pairwise_comparisons.csv'])
    h8, b8, _ = read_csv(zcsv['S8_pairwise_comparisons.csv'])
    by7 = {r['no']: r for r in b7}
    s8_diff = []
    for y in b8:
        if y['v7_no'] == 'new':
            continue
        x = by7[y['v7_no']]
        for c in ('difference', 'relative_pct', 'V_pair_eur', 'nu_sum_eur', 'G_sum_eur', 'A_sum_eur'):
            if x[c] != y[c]:
                s8_diff.append([y['no'], y['v7_no'], c, x[c], y[c]])
        if x['abs_dPi_eur'] != y['abs_dPi_eur'] and not (x['abs_dPi_eur'] and not y['abs_dPi_eur']):
            s8_diff.append([y['no'], y['v7_no'], 'abs_dPi_eur', x['abs_dPi_eur'], y['abs_dPi_eur']])
    dropped = sorted(set(by7) - {y['v7_no'] for y in b8})
    d3['S8_pairwise_comparisons.csv'] = {'v7_rows': len(b7), 'v8_rows': len(b8), 'numeric_differences': s8_diff,
                                         'v7_rows_dropped': dropped,
                                         'new_rows': [y['no'] for y in b8 if y['v7_no'] == 'new']}
    _ok(all(not d3[n]['differences'] and d3[n]['rows'][0] == d3[n]['rows'][1] for n in V8D_S6.values()) and
        not num_diff and not s8_diff and all(r in s7 for r in [x['row'] for x in a7]),
        f'D3 v7 numbers unchanged: S6 {[d3[n]["rows"] for n in V8D_S6.values()]} rows, 0 differing cells; S7 '
        f'{len(a7)} v7 rows, {len(num_diff)} numeric differences ({len(txt_diff)} text cells relabelled), added '
        f'{d3["S7_evaluation_record.csv"]["added_rows"]}; S8 {len(b8) - len(d3["S8_pairwise_comparisons.csv"]["new_rows"])} '
        f'v7 rows, {len(s8_diff)} differences, dropped {dropped}')
    res['D3'] = d3
    # D4
    s7_F = {r['row']: v8d_float(r['F_eur']) for r in a8}
    # S6: renamed files, numbers unchanged (D3) -- the price level is the added number; S7 / S8: the added rows and
    # the added columns of every row; S9: every row. The paper's own text (written_in_paper, where_in_paper) is not a
    # record number: it is checked against the record by the writer and located in the paper by line.
    scope = {f: set() for f in zcsv if f.startswith('S6_')}
    scope.update({f: None for f in zcsv if f.startswith('S9_')})
    scope['S7_evaluation_record.csv'] = set(d3['S7_evaluation_record.csv']['added_rows'])
    scope['S8_pairwise_comparisons.csv'] = set(d3['S8_pairwise_comparisons.csv']['new_rows'])
    d4, faults = {}, []
    for f in sorted(scope):
        _, rows, _ = read_csv(zcsv[f])
        pr = prov['results']['csv'][f]['rows']
        counts = {}
        for i, (r, p) in enumerate(zip(rows, pr)):
            rid = r.get('row') or r.get('no') or str(i)
            in_scope = scope[f] is None or rid in scope[f]
            for c, v in r.items():
                if v == '' or v8d_float(v) is None or c in ('written_in_paper', 'where_in_paper', 'no', 'v7_no',
                                                            'row'):
                    continue
                if not in_scope and c not in ('price_level', 'priced_interface_mismatch_eur'):
                    continue
                st, det = v8d_trace_cell(v, p.get(c), s7_F)
                counts[st] = counts.get(st, 0) + 1
                if st.isupper():
                    faults.append([f, rid, c, v, st, det])
        d4[f] = {'rows': len(rows), 'rows_in_scope': len(rows) if scope[f] is None else sorted(scope[f]),
                 'cells': counts}
    # the price level of every row = record_price_multiplier / the base multiplier of the phase spec, as 'Nx'
    lv_bad, lv_n = [], 0
    for f in sorted(zcsv):
        _, rows, _ = read_csv(zcsv[f])
        if rows and 'price_level' in rows[0] and 'record_price_multiplier' in rows[0]:
            for r in rows:
                if r['record_price_multiplier'] == '':
                    continue
                lv_n += 1
                want = f'{float(r["record_price_multiplier"]) / m:g}x'
                if r['price_level'] != want:
                    lv_bad.append([f, r.get('row') or r.get('no'), r['record_price_multiplier'], r['price_level']])
    _ok(not lv_bad and lv_n, f'D4 price_level = record_price_multiplier / {m} on {lv_n} rows {lv_bad[:5]}')
    _ok(not faults and len(prov['results']['csv']) == sum(1 for f in zcsv if f[1] in '56789'),
        f'D4 every changed or added number traced: '
        f'{ {f: d["cells"] for f, d in d4.items()} }; {len(V8D_FILES)} source files hashed; faults {faults[:5]}')
    res['D4'] = {'per_csv': d4, 'faults': faults, 'price_level_rows': lv_n, 'price_level_faults': lv_bad, 'source_files': {p: (_sha(b) if b else None)
                                                                   for p, b in sorted(V8D_FILES.items())}}
    # D5
    texs = sorted(f for f in os.listdir(sdir) if f.endswith('.tex'))
    texts = [(f, open(os.path.join(sdir, f), encoding='utf-8').read()) for f in texs] + \
        [('README.md', members['README.md'].decode('utf-8'))]

    def scan(texts_):
        hits, exempt = [], []
        for n, t in texts_:
            for i, ln in enumerate(t.splitlines(), 1):
                for mm in re.finditer(V8D_MASK, ln):
                    exempt += [[n, i, term, mm.group(0)] for term, rx in V8D_TERMS if re.search(rx, mm.group(0), re.I)]
                masked = re.sub(V8D_MASK, 'IDENT', ln)
                hits += [[n, i, term, mm.group(0)] for term, rx in V8D_TERMS for mm in re.finditer(rx, masked, re.I)]
        return hits, exempt
    hits, exempt = scan(texts)
    v7t = [(f, open(os.path.join(REPO, V8D_V7_DIR, f), encoding='utf-8').read())
           for f in sorted(os.listdir(os.path.join(REPO, V8D_V7_DIR))) if f.endswith('.tex')]
    h7_, _ = scan(v7t)
    per7 = {t: sum(h[2] == t for h in h7_) for t, _ in V8D_TERMS}
    _ok(not hits and all(per7.values()) and len(texs) == 10,
        f'D5 term scan over {texs} + README.md: {len(hits)} hits {hits[:5]}; exempt identifiers {exempt}; positive '
        f'control (v7 TeX) per term {per7}')
    # negative controls, in memory: an altered traced cell is not 'direct'; a planted sentence holds every term once
    _, s9r, _ = read_csv(zcsv['S9_aging_selected_plan.csv'])
    pc = prov['results']['csv']['S9_aging_selected_plan.csv']['rows'][0]['F_eur']
    c1 = v8d_trace_cell(repr(float(s9r[0]['F_eur']) + 1.0), pc, s7_F)[0]
    c2 = sorted({h[2] for h in scan([('plant', 'at twice the data-based prices, the price-taker cost of the original '
                                               'submission')])[0]})
    c3 = sorted({h[2] for h in scan([('plant', 'at 2$\\times$ the prices')])[0]})
    ctl = {'altered S9 cell (F + 1 EUR)': c1, 'planted terms': c2, 'planted 2x label': c3}
    if V8D_DRAFT == 1:
        _ok(c1 == 'VALUE DIFFERS' and c2 == sorted(t for t, _ in V8D_TERMS) and c3 == ['old price label as a level'],
            f'D4 / D5 negative controls caught: {ctl}')
    else:       # draft 2: the narrowed terms (the 2x label term is not in the first plant); ordinary phrases not flagged
        ordinary = scan([('ordinary', t) for t in V8D2_ORDINARY])[0]
        ctl['ordinary phrases flagged (must be none)'] = ordinary
        _ok(c1 == 'VALUE DIFFERS' and c2 == sorted(t for t, _ in V8D_TERMS if t != 'old price label 2x / 3x') and
            c3 == ['multiple applied to prices', 'old price label 2x / 3x'] and not ordinary,
            f'D4 / D5 negative controls caught; ordinary phrases not flagged: {ctl}')
    res['controls'] = ctl
    res['D5'] = {'texts': texs + ['README.md'], 'hits': hits, 'exempt_identifiers': exempt, 'v7_per_term': per7,
                 'terms': [list(t) for t in V8D_TERMS], 'mask': V8D_MASK}
    # D6
    frag = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in ('s6.tex', 's7.tex', 's8.tex', 's9.tex')}

    def opens_with_sign(t):
        paras = [p for p in re.split(r'\n\s*\n', t) if p.strip() and not p.lstrip().startswith(('\\section', '\\label',
                                                                                                 '\\providecommand',
                                                                                                 '\\newgeometry'))]
        return bool(paras) and 'negative' in paras[0] and 'net saving' in paras[0] and V8D_SIGN in paras[0]
    sign = {f: opens_with_sign(t) for f, t in frag.items()}
    s8t = frag['s8.tex']
    s8_ok = ('resolved means' in s8t and 'not significant' in s8t and '(indistinguishable)' in s8t and
             '(unresolved)' in s8t and ('The locations in the paper are provisional.' in s8t) is (V8D_DRAFT != 'final'))
    s9t = frag['s9.tex']
    s9_ok = V8D_B3_NOTE in s9t and all(v in s9t for v in V8D_NO_CREDIT) and '0.75$\\times$' in s9t
    _, b3, _ = read_csv(zcsv['S9_savings_by_period_and_season.csv'])
    b3_bad = [r for r in b3 if abs(sum(float(r[s]) for s in ('Spring_eur', 'Summer_eur', 'Autumn_eur', 'Winter_eur'))
                                   - float(r['total_eur'])) > 1e-6 * max(1.0, abs(float(r['total_eur'])))]
    _, net, _ = read_csv(zcsv['S9_dn_savings_by_network.csv'])
    net_bad = [r for r in net if abs(sum(float(r[s]) for s in ('DN5_eur', 'DN7_eur', 'DN9_eur'))
                                     - float(r['total_eur'])) > 1e-6 * max(1.0, abs(float(r['total_eur'])))]
    mp = {(x['kind'], x['number']): x['label'] for x in rec['map']}
    mp7 = {(x['kind'], x['number']): x['label'] for x in v7rec['map']}
    keep = [(k, f'S{n}') for k, n in [('section', i) for i in range(1, 9)] + [('table', 5), ('figure', 1),
                                                                              ('figure', 2)]]
    keep_bad = [[k, mp.get(k), mp7.get(k)] for k in keep if mp.get(k) != mp7.get(k) or not mp.get(k)]
    _ok(all(sign.values()) and s8_ok and s9_ok and not b3_bad and not net_bad and not keep_bad,
        f'D6 sign sentence opens {sign}; S8 resolved / not-significant classes / provisional caption {s8_ok}; S9 B3 '
        f'note, no-credit {V8D_NO_CREDIT}, 0.75x rows {s9_ok}; B3 rows summing {len(b3) - len(b3_bad)}/{len(b3)}, by '
        f'network {len(net) - len(net_bad)}/{len(net)}; numbers kept from v7 {not keep_bad} {keep_bad}')
    res['D6'] = {'sign_sentence': sign, 's8': s8_ok, 's9': s9_ok, 'b3_rows_not_summing': b3_bad,
                 'network_rows_not_summing': net_bad, 'kept_numbers_bad': keep_bad}
    if V8D_DRAFT == 2:
        res['D7'] = v8d2_against_draft1(sdir, rec, members, zcsv, prov, m)
    if V8D_DRAFT == 3:      # draft 3: D8 against draft 2 (draft 2 passed D7 against draft 1)
        res['D8'] = v8d3_against_draft2(sdir, rec, members, zcsv, prov, res)
    if V8D_DRAFT == 4:      # draft 4: D9 against draft 3 (draft 3 passed D8 against draft 2)
        res['D9'] = v8d4_against_draft3(sdir, rec, members, zcsv, prov, res)
    if V8D_DRAFT == 'final':    # final: D10 against draft 4 (draft 4 passed D9 against draft 3)
        res['D10'] = v8_final_against_draft4(sdir, rec, members, zcsv, prov, res)
    g_fail = GUARD.verify(0) + A.GUARD.verify(0)
    _ok(not g_fail and not any(PICKLE_COUNTS.values()) and not any(A.PICKLE_COUNTS.values()),
        f'guards: {GUARD.counts} / W180a {A.GUARD.counts}; pickle {PICKLE_COUNTS} / {A.PICKLE_COUNTS}')
    res.update({'guards': {'verifier': dict(GUARD.counts), 'w180a_module': dict(A.GUARD.counts), 'verify_0': g_fail,
                           'pickle': dict(PICKLE_COUNTS)},
                'verifier_sha256': A._sha(os.path.join(MR, 'verify_supplement.py')),
                'git_head': A._git('rev-parse', 'HEAD'), 'failures': list(FAILS), 'verdict_pass': not FAILS})
    os.makedirs(odir, exist_ok=True)
    with open(out_json, 'x', encoding='utf-8') as h:
        h.write(GRIO.dumps(res, indent=1, sort_keys=True) + '\n')
    _log(f'wrote {out_json}')
    _log(f'VERDICT: {"PASS" if not FAILS else "FAIL"} ({len(FAILS)} failures)')
    return 0 if not FAILS else 3


# ======================================================================================================================
#  main
# ======================================================================================================================
# ======================================================================================================================
#  --v9-draft1 (P5.15 S56 W-v9a): the supplement v9 DRAFT 1 (stage 1: opening and S1-S4) at Overleaf 43f4a56, against
#  supplement v8. Everything below is read from committed files; the targets are written HERE from the task.
# ======================================================================================================================
V9D1_DIR = os.path.join(MR, 'supplement_v9_draft1_43f4a56')
V9D1_RECORD = 'supplement_v9_draft1_43f4a56_record.json'
V9D1_RESULT = 'verify_supplement_v9_draft1_result.json'
V9D1_E3_NAME = 'e3_scenario_audit.json'
V9D1_REV = '43f4a56'
V9D1_V8_DIR = os.path.join(MR, 'supplement_v8')
V9D1_V8_ZIP_SHA = '9a1a760b57ec1b5de1cdaf22c1a9607edc923eb27289cea5f268989cd15cb47a'
V9D1_V8_PDF_SHA = 'e6598943d799259ac5e56d49fbec81cfbeafd26af471c81740d9faaa94b45ba3'
V9D1_INPUTS_V7 = os.path.join(MR, 'supplement_v9_build', 'parts', 'inputs_v7')
V9D1_INPUTS_V6 = os.path.join(MR, 'supplement_v6_build', 'parts', 'inputs_v6')
V9D1_RESULTS = os.path.join(MR, 'supplement_v8', 'parts', 'results')
V9D1_PROPOSAL = os.path.join(MR, 'supplement_v9_proposals', 'JES_S1-S4_proposal.zip')
V9D1_PROPOSAL_SHA = '9197173ba5137a6a7c28cbc823abd290a9d79a2446dd0d4c65097d29dc1062d9'
# the Planner's corrections C1-C3 (TASKS.md, "Supplement v9 - stage 1"), as (fragment, proposal text, corrected text)
V9D1_CORRECTIONS = (
    ('C1', 's1.tex', 'Prices for downward demand flexibility were derived from the ATTEST project profiles. ',
     'Prices for downward demand flexibility were derived from the ATTEST project profiles, scaled to the base level '
     'of the case study (1$\\times$). '),
    ('C2', 's4.tex', '\\caption{Numerical settings for storage planning with expected profiles and with nine joint '
                     'scenarios.}',
     '\\caption{Numerical settings of the evaluations with expected profiles and with nine joint scenarios.}'),
    ('C3', 's4.tex', 'described in Appendix~A of the main article. The two rightmost',
     'described in Appendix~A of the main article. Symbols follow the nomenclature of the main article. The two '
     'rightmost'))
V9D1_TITLES = {'S1': ('Market prices', 'Market Prices and Scenario Generation'),
               'S2': ('Transmission network', 'Transmission Network Data'),
               'S3': ('Distribution networks', 'Distribution Network Data and Demand Flexibility'),
               'S4': ('Numerical settings', 'Numerical and Coordination Settings')}
V9D1_README_DESC = {   # file -> (v8 description, v9 draft 1 description)
    'S3_adn_loads.csv': ('Loads of the ADNs: bus, flexible-load ratio (identical in the three ADNs) and the base '
                         'active and reactive load in each ADN.',
                         'Loads of the ADNs: load identifier, bus and flexible-load ratio, which are identical in the '
                         'three ADNs, and the base active and reactive loads, given separately for each ADN because '
                         'they are not identical in the three ADNs.'),
    'S3_ieee33_tn_connection.csv': ('Interface of each ADN with the TN: bus, power limits and voltage set point of the '
                                    'interface (reference) generator.',
                                    'Interface of each ADN with the TN: bus, power limits and voltage set point of the '
                                    'interface (reference) generator. These limits bound the interface generator; '
                                    'they are not the rating of the interface transformer, which is the thermal '
                                    'rating of branch 1 in `S3_ieee33_branches.csv`.')}
V9D1_SCEN = {'S1_market_scenarios.csv': 24, 'S2_tn_res_scenarios.csv': 72, 'S3_adn_demand_scenarios.csv': 4608,
             'S3_adn_res_scenarios.csv': 144}    # expected number of (expected + 3 scenarios) groups per file
V9D1_DEV_BAR = 4.27e-14


def v9_files(d):
    return {os.path.relpath(os.path.join(r, f), d): open(os.path.join(r, f), 'rb').read()
            for r, _d, fs in os.walk(d) for f in fs}


def v9_e3_audit(zcsv):
    """E3: every expected value of the four scenario CSVs against the arithmetic mean and the probability-weighted mean
    (sum_s p_s x_s, p_s as stored, summed left to right) of scenarios 1-3, per group and hour, in the stored units."""
    hours = [f'h{h:02d}' for h in range(24)]
    out = {'files': {}, 'formula': {
        'group_key': 'every column except profile, probability and h00..h23',
        'arithmetic_mean': '(x_1 + x_2 + x_3) / 3 (Python float, left to right)',
        'probability_weighted_mean': 'p_1 x_1 + p_2 x_2 + p_3 x_3 (p_s parsed from the probability column, left to '
                                     'right; = production np.sum(w[:, None] * A, axis=0) order)',
        'deviation': '|expected - mean| in the stored units of the file (p.u. on base_MVA, or EUR/MWh for prices)'}}
    tot_groups = tot_vals = 0
    for name, n_exp in V9D1_SCEN.items():
        hdr, rows, widths = read_csv(zcsv[name])
        key_cols = [c for c in hdr if c not in hours and c not in ('profile', 'probability')]
        groups = {}
        for r in rows:
            groups.setdefault(tuple(r[c] for c in key_cols), {})
            g = groups[tuple(r[c] for c in key_cols)]
            if r['profile'] in g:
                raise RuntimeError(f'{name}: duplicate profile {r["profile"]} in group')
            g[r['profile']] = r
        bad_groups = [k for k, g in groups.items() if sorted(g) != ['expected', 'scenario_1', 'scenario_2',
                                                                      'scenario_3']]
        probs = sorted({g[s]['probability'] for g in groups.values() for s in ('scenario_1', 'scenario_2', 'scenario_3')
                        if s in g})
        exp_probs = sorted({g['expected']['probability'] for g in groups.values() if 'expected' in g})
        psum = sorted({sum(float(g[s]['probability']) for s in ('scenario_1', 'scenario_2', 'scenario_3'))
                       for g in groups.values() if not set(('scenario_1', 'scenario_2', 'scenario_3')) - set(g)})
        mx_a = mx_w = -1.0
        at_a = at_w = None
        n_vals = n_eq_a = n_eq_w = 0
        for k, g in groups.items():
            if set(g) != {'expected', 'scenario_1', 'scenario_2', 'scenario_3'}:
                continue
            p = [float(g[s]['probability']) for s in ('scenario_1', 'scenario_2', 'scenario_3')]
            for h in hours:
                x = [float(g[s][h]) for s in ('scenario_1', 'scenario_2', 'scenario_3')]
                e = float(g['expected'][h])
                a = (x[0] + x[1] + x[2]) / 3
                w = p[0] * x[0] + p[1] * x[1] + p[2] * x[2]
                n_vals += 1
                n_eq_a += e == a
                n_eq_w += e == w
                if abs(e - a) > mx_a:
                    mx_a, at_a = abs(e - a), dict(zip(key_cols, k)) | {'hour': h, 'expected': e, 'scenarios': x,
                                                                         'mean': a}
                if abs(e - w) > mx_w:
                    mx_w, at_w = abs(e - w), dict(zip(key_cols, k)) | {'hour': h, 'expected': e, 'scenarios': x,
                                                                         'mean': w}
        out['files'][name] = {'rows': len(rows), 'groups': len(groups), 'groups_expected': n_exp,
                              'groups_not_expected_plus_3_scenarios': len(bad_groups), 'hourly_values': n_vals,
                              'scenario_probabilities_stored': probs, 'expected_row_probability_stored': exp_probs,
                              'scenario_probability_sums': psum, 'max_abs_dev_arithmetic': mx_a,
                              'max_abs_dev_weighted': mx_w, 'values_exactly_equal_arithmetic': n_eq_a,
                              'values_exactly_equal_weighted': n_eq_w, 'argmax_arithmetic': at_a,
                              'argmax_weighted': at_w, 'key_columns': key_cols,
                              'units': 'EUR/MWh' if name.startswith('S1_') else 'p.u. (MW = value x base_MVA)'}
        tot_groups += len(groups)
        tot_vals += n_vals
    f = out['files']
    out['totals'] = {'groups': tot_groups, 'hourly_values': tot_vals,
                     'max_abs_dev_arithmetic': max(v['max_abs_dev_arithmetic'] for v in f.values()),
                     'max_abs_dev_weighted': max(v['max_abs_dev_weighted'] for v in f.values()),
                     'scenario_probabilities_stored': sorted({p for v in f.values()
                                                              for p in v['scenario_probabilities_stored']})}
    return out


def v9_aux(b):
    return {m.group(1): (m.group(2), m.group(3)) for m in
            re.finditer(r'^\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{([^}]*)\}', b.decode('utf-8'), re.M)}


def main_v9_draft1(args):
    import difflib
    sdir = os.path.join(REPO, args.supplement_dir) if not os.path.isabs(args.supplement_dir) else args.supplement_dir
    odir = args.out_dir or sdir
    out_json, e3_json = os.path.join(odir, V9D1_RESULT), os.path.join(odir, V9D1_E3_NAME)
    for p in (out_json, e3_json):
        if os.path.exists(p):
            _log(f'refused: {p} exists (never overwritten)')
            return 1
    res = {'stage': 'P5.15 S56 W-v9a: supplement v9 draft 1 verifier (zero solves)',
           'supplement_dir': os.path.relpath(sdir, REPO) if sdir.startswith(REPO + os.sep) else sdir}
    # ---- W0 identity --------------------------------------------------------------------------------------------------
    rec = json.load(open(os.path.join(sdir, V9D1_RECORD), encoding='utf-8'))
    zb = open(os.path.join(sdir, rec['zip']['name']), 'rb').read()
    with zipfile.ZipFile(io.BytesIO(zb)) as z:
        infos = z.infolist()
        mem = {i.filename: z.read(i.filename) for i in infos}
        meta_ok = [i.filename for i in infos] == sorted(mem) and all(
            i.date_time == (1980, 1, 1, 0, 0, 0) and i.external_attr == 0o100644 << 16 and
            i.compress_type == zipfile.ZIP_STORED for i in infos)
    sums = dict(reversed(ln.split('  ', 1)) for ln in mem['SHA256SUMS.txt'].decode().splitlines())
    files_bad = [f['name'] for f in rec['files'] if not os.path.isfile(os.path.join(sdir, f['name'])) or
                 _sha(open(os.path.join(sdir, f['name']), 'rb').read()) != f['sha256']]
    _ok(_sha(zb) == rec['zip']['sha256'] and meta_ok and rec['zip']['name'] ==
        f'SRP1_supplement_v9_draft1_{_sha(zb)[:8]}.zip' and
        sums == {n: _sha(b) for n, b in mem.items() if n != 'SHA256SUMS.txt'} and
        {m['name']: m['sha256'] for m in rec['members']} == {n: _sha(b) for n, b in mem.items()},
        f'W0 zip {rec["zip"]["name"]} sha256 = record = name; {len(mem)} entries sorted, dated, 0644, stored; '
        f'SHA256SUMS and the record inventory = the entries')
    _ok(not files_bad, f'W0 every file of the record present with its sha256 ({len(rec["files"])} files) {files_bad}')
    v8rec = json.load(open(os.path.join(REPO, V9D1_V8_DIR, 'supplement_v8_record.json'), encoding='utf-8'))
    v8zb = open(os.path.join(REPO, V9D1_V8_DIR, v8rec['zip']['name']), 'rb').read()
    v8pdf = open(os.path.join(REPO, V9D1_V8_DIR, 'supplement.pdf'), 'rb').read()
    pred = rec.get('predecessor', {})
    v9i = rec.get('v9') or {}
    _ok(rec.get('draft') is True and rec.get('n_failed') == 0 and all(c['ok'] for c in rec['checks']) and
        v9i.get('draft') == 1 and v9i.get('stage') == 1 and v9i.get('manuscript_rev') == V9D1_REV and
        rec['manuscript']['overleaf_head_at_assembly'] == V9D1_REV and pred.get('version') == 8 and
        _sha(v8zb) == pred.get('zip_sha256') == V9D1_V8_ZIP_SHA and _sha(v8pdf) == pred.get('pdf_sha256') ==
        V9D1_V8_PDF_SHA and rec['guards']['solve_profile_guard'] == {'blocked_exec': 0, 'blocked_solve': 0,
                                                                       'permitted_exec': 0, 'permitted_solve': 0},
        f'W0 record: draft {rec.get("draft")}, {rec.get("n_checks")} checks, {rec.get("n_failed")} failed; v9 draft '
        f'{v9i.get("draft")} stage {v9i.get("stage")} at {v9i.get("manuscript_rev")}; predecessor v8 zip '
        f'{pred.get("zip_sha256", "")[:8]} PDF {pred.get("pdf_sha256", "")[:8]} = the committed v8 files; generator '
        f'guards 0 / 0')
    res['W0'] = {'zip': rec['zip']['name'], 'zip_sha256': _sha(zb), 'pdf_sha256': rec['pdf']['sha256'],
                 'pdf_pages': rec['pdf']['pages'], 'files_bad': files_bad, 'record_checks': rec.get('n_checks'),
                 'predecessor': pred}
    # ---- W1 (E1): every CSV and figure = v8; s5-s9.tex = v8; the parts ----------------------------------------------
    with zipfile.ZipFile(io.BytesIO(v8zb)) as z:
        v8mem = {n: z.read(n) for n in z.namelist()}
    csv9 = {n: _sha(b) for n, b in mem.items() if n.endswith('.csv')}
    csv8 = {n: _sha(b) for n, b in v8mem.items() if n.endswith('.csv')}
    fig9 = {f: _sha(b) for f, b in v9_files(os.path.join(sdir, 'figures')).items()}
    fig8 = {f: _sha(b) for f, b in v9_files(os.path.join(REPO, V9D1_V8_DIR, 'figures')).items()}
    fr = {f: [_sha(open(os.path.join(sdir, f), 'rb').read()), _sha(open(os.path.join(REPO, V9D1_V8_DIR, f), 'rb').read())]
          for f in ('s5.tex', 's6.tex', 's7.tex', 's8.tex', 's9.tex')}
    _ok(csv9 == csv8 and len(csv9) == 32, f'W1 (E1) the {len(csv9)} CSVs of the v9 draft archive = v8\'s (sha256) '
                                         f'{sorted(k for k in set(csv9) | set(csv8) if csv9.get(k) != csv8.get(k))}')
    _ok(fig9 == fig8 and len(fig9) == 21, f'W1 (E1) the {len(fig9)} figure files of the v9 draft = v8\'s (sha256) '
                                         f'{sorted(k for k in set(fig9) | set(fig8) if fig9.get(k) != fig8.get(k))}')
    _ok(all(a == b for a, b in fr.values()), f'W1 (E1) s5.tex-s9.tex byte-identical to v8 '
                                             f'{[f for f, (a, b) in fr.items() if a != b]}')
    p7 = v9_files(os.path.join(REPO, V9D1_INPUTS_V7))
    p6 = v9_files(os.path.join(REPO, V9D1_INPUTS_V6))
    data_keys = sorted(k for k in set(p7) | set(p6) if k.startswith(('csv/', 'figures/')))
    part_diff = [k for k in data_keys if p7.get(k) != p6.get(k)]
    part_csv = {os.path.basename(k): _sha(b) for k, b in p7.items() if k.startswith('csv/')}
    part_csv.update({os.path.basename(k): _sha(b) for k, b in v9_files(os.path.join(REPO, V9D1_RESULTS)).items()
                     if k.startswith('csv/')})
    _ok(not part_diff and len(data_keys) == 30 and rec['parts']['dirs'] == {'inputs': V9D1_INPUTS_V7,
                                                                           'results': V9D1_RESULTS} and
        part_csv == csv9,
        f'W1 (E1) parts: inputs_v7 csv/ and figures/ = inputs_v6 byte for byte ({len(data_keys)} files) {part_diff}; '
        f'results part = {V9D1_RESULTS} (v8 as committed); the archive CSVs = the parts\' CSVs')
    res['W1_E1'] = {'csv': {'n': len(csv9), 'equal_v8': csv9 == csv8}, 'figures': {'n': len(fig9), 'equal_v8': fig9 == fig8,
                    'sha256': fig9}, 's5_s9': fr, 'inputs_v7_vs_inputs_v6': {'compared': data_keys,
                                                                           'different': part_diff},
                    'parts': rec['parts']['dirs']}
    # ---- W2 (E2): members; only README.md and SHA256SUMS.txt differ; the README diff = the declared edits ----------
    diff_m = sorted(n for n in set(mem) | set(v8mem) if mem.get(n) != v8mem.get(n))
    s9 = mem['SHA256SUMS.txt'].decode().splitlines()
    s8 = v8mem['SHA256SUMS.txt'].decode().splitlines()
    sums_diff = [[a, b] for a, b in zip(s8, s9) if a != b]
    _ok(sorted(mem) == sorted(v8mem) and diff_m == ['README.md', 'SHA256SUMS.txt'] and len(s8) == len(s9) and
        len(sums_diff) == 1 and sums_diff[0][0].endswith('  README.md') and sums_diff[0][1].endswith('  README.md'),
        f'W2 (E2) member list = v8\'s ({len(mem)} entries); differing entries {diff_m}; SHA256SUMS differs only in the '
        f'README.md line')
    rd8, rd9 = v8mem['README.md'].decode('utf-8'), mem['README.md'].decode('utf-8')
    rebuilt = rd8
    edits = []
    for f, (a, b) in V9D1_README_DESC.items():
        edits.append([f, rebuilt.count(a)])
        rebuilt = rebuilt.replace(a, b)
    for s, (a, b) in V9D1_TITLES.items():
        for pat in (f'| {s} {a} |', f'Section {s} ({a})'):
            edits.append([pat, rebuilt.count(pat)])
            rebuilt = rebuilt.replace(pat, pat.replace(a, b))
    _ok(rebuilt == rd9 and all(c >= 1 for _, c in edits),
        f'W2 (E2) README.md = v8\'s README with exactly the declared edits (four section titles; the descriptions of '
        f'S3_adn_loads.csv and S3_ieee33_tn_connection.csv) {edits}')
    ident = [ln for ln in rd9.splitlines() if 'identical in the three ADNs' in ln]
    allowed = ('| `load_id` |  | load identifier (identical in the three ADNs) |',
               '| `fl_ratio` | fraction | flexible-load ratio: share of the ADN flexible-load profile and flexibility '
               'limits allocated to the load (identical in the three ADNs) |')
    desc_ln = [ln for ln in ident if ln not in allowed]
    base_claims = [ln for ln in rd9.splitlines() if re.search(r'(identical|same|common)', ln, re.I) and
                   re.search(r'base (active|reactive)? ?(load|demand)', ln, re.I) and
                   'not identical in the three ADNs' not in ln]
    tn_ln = [ln for ln in rd9.splitlines() if ln.startswith('Section S3') and 'Interface of each ADN' in ln]
    _ok(len(ident) == 3 and all(a in ident for a in allowed) and len(desc_ln) == 1 and
        'load identifier, bus and flexible-load ratio, which are identical in the three ADNs' in desc_ln[0] and
        'not identical in the three ADNs' in desc_ln[0] and not base_claims and len(tn_ln) == 1 and
        'not the rating of the interface transformer' in tn_ln[0] and 'branch 1 in `S3_ieee33_branches.csv`' in tn_ln[0],
        f'W2 README facts: "identical in the three ADNs" only for load identifier, bus and ratio ({len(ident)} lines); '
        f'no line implies identical base demands {base_claims}; the interface file distinguishes the generator limits '
        f'from the transformer rating (branch 1)')
    res['W2_E2'] = {'members_equal': sorted(mem) == sorted(v8mem), 'differing': diff_m, 'sha256sums_diff': sums_diff,
                    'readme_edits': edits, 'readme_diff': list(difflib.unified_diff(
                        rd8.splitlines(), rd9.splitlines(), 'v8/README.md', 'v9_draft1/README.md', lineterm='', n=0)),
                    'identical_lines': ident, 'tn_connection_line': tn_ln}
    # ---- W3 (E3): expected = mean of the three equiprobable scenarios ------------------------------------------------
    e3 = v9_e3_audit({n: b for n, b in v8mem.items() if n.endswith('.csv')})
    t = e3['totals']
    f3 = e3['files']
    _ok(all(f3[n]['groups'] == k and f3[n]['groups_not_expected_plus_3_scenarios'] == 0 for n, k in V9D1_SCEN.items())
        and t['groups'] == 4848 and t['hourly_values'] == 116352 and
        t['max_abs_dev_arithmetic'] <= V9D1_DEV_BAR and t['max_abs_dev_weighted'] <= V9D1_DEV_BAR and
        t['scenario_probabilities_stored'] == [repr(1 / 3)] and
        all(v['expected_row_probability_stored'] == [''] for v in f3.values()),
        f'W3 (E3) v8 archive scenario CSVs: groups {[f3[n]["groups"] for n in V9D1_SCEN]} (expected '
        f'{list(V9D1_SCEN.values())}), {t["hourly_values"]} hourly values; max |expected - arithmetic mean| '
        f'{t["max_abs_dev_arithmetic"]:.3e}, max |expected - weighted mean| {t["max_abs_dev_weighted"]:.3e} (bar '
        f'{V9D1_DEV_BAR}); scenario probabilities {t["scenario_probabilities_stored"]}')
    e3['source'] = {'zip': os.path.join(V9D1_V8_DIR, v8rec['zip']['name']), 'zip_sha256': _sha(v8zb),
                    'files_sha256': {n: _sha(v8mem[n]) for n in V9D1_SCEN}}
    res['W3_E3'] = {'totals': t, 'per_file': {n: {k: v for k, v in f3[n].items() if not k.startswith('argmax')}
                                              for n in f3}}
    # ---- W4 data facts ---------------------------------------------------------------------------------------------
    _, loads, _ = read_csv(mem['S3_adn_loads.csv'])
    nodes = (5, 7, 9)
    ratios = [float(r['fl_ratio']) for r in loads]
    p_diff = sum(len({r[f'pc_base_adn_node{k}_MW'] for k in nodes}) > 1 for r in loads)
    q_diff = sum(len({r[f'qc_base_adn_node{k}_MVAr'] for k in nodes}) > 1 for r in loads)
    q_neg = {k: sum(float(r[f'qc_base_adn_node{k}_MVAr']) < 0 for r in loads) for k in nodes}
    _, br, _ = read_csv(mem['S3_ieee33_branches.csv'])
    b1 = [r for r in br if r['branch_id'] == '1'][0]
    _, tc, _ = read_csv(mem['S3_ieee33_tn_connection.csv'])
    s4 = open(os.path.join(sdir, 's4.tex'), encoding='utf-8').read()
    spec = re.search(r'\\begin\{longtable\}\{(.*)\}\n', s4).group(1)
    ncol = len(re.findall(r'p\{', spec))
    heads = sorted(set(re.findall(r'^(Symbol & .*) \\\\$', s4, re.M)))
    _, s7, _ = read_csv(mem['S7_evaluation_record.csv'])
    facts = {'n_loads': len(loads), 'fl_ratio_sum': sum(ratios), 'fl_ratio_sum_minus_1': sum(ratios) - 1,
             'fl_ratio_fsum_minus_1': __import__('math').fsum(ratios) - 1,
             'load_ids_buses': [[r['load_id'], r['bus_id']] for r in loads],
             'pc_base_differs_between_adns': p_diff, 'qc_base_differs_between_adns': q_diff,
             'qc_base_negative_per_adn': q_neg,
             'branch_1': {k: b1[k] for k in ('element', 'from_bus', 'to_bus', 'rating_adn_node5_MVA',
                                             'rating_adn_node7_MVA', 'rating_adn_node9_MVA')},
             'tn_connection_p_max_MW': {r['adn_node']: r['p_max_MW'] for r in tc},
             'tn_connection': tc, 'table_s4_columns': ncol, 'table_s4_header': heads,
             's7_cycles': sorted({r['cycles'] for r in s7}), 's7_rows': len(s7)}
    _ok(len(loads) == 32 and abs(sum(ratios) - 1) < 1e-12 and p_diff == 32 and q_diff == 24 and
        b1['element'] == 'transformer' and [float(b1[f'rating_adn_node{k}_MVA']) for k in nodes] == [200, 100, 150] and
        [float(r['p_max_MW']) for r in tc] == [250, 100, 250] and [r['adn_node'] for r in tc] == ['5', '7', '9'] and
        ncol == 4 and heads == ['Symbol & Setting & Expected profiles & Scenario set'] and
        facts['s7_cycles'] == ['300'],
        f'W4 data facts: {len(loads)} loads, one ratio column (common), sum - 1 = {sum(ratios) - 1:.1e}; P base differs '
        f'between the ADNs at {p_diff}/32 loads, Q base at {q_diff}/32 (Q < 0: {q_neg}); branch 1 {b1["element"]} '
        f'{[b1[f"rating_adn_node{k}_MVA"] for k in nodes]} MVA; interface generator p_max '
        f'{[r["p_max_MW"] for r in tc]} MW; Table S4: {ncol} columns, header {heads}; S7 cycles {facts["s7_cycles"]} '
        f'({len(s7)} rows)')
    res['W4_facts'] = facts
    # ---- W5 wording: generated = proposal + C1-C3 -------------------------------------------------------------------
    pzb = open(os.path.join(REPO, V9D1_PROPOSAL), 'rb').read()
    with zipfile.ZipFile(io.BytesIO(pzb)) as z:
        prop = {n.split('/')[-1]: z.read(n).decode('utf-8') for n in z.namelist()
                if n.startswith('proposal/') and n.endswith('.tex')}
    target = dict(prop)
    ccount = []
    for cid, f, a, b in V9D1_CORRECTIONS:
        ccount.append([cid, f, target[f].count(a)])
        target[f] = target[f].replace(a, b)
    gen = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(target)}
    wdiff = {f: list(difflib.unified_diff(target[f].splitlines(), gen[f].splitlines(), f'target/{f}', f'v9_draft1/{f}',
                                          lineterm='')) for f in sorted(target)}
    cdiff = {f: list(difflib.unified_diff(prop[f].splitlines(), target[f].splitlines(), f'proposal/{f}',
                                          f'target/{f}', lineterm='', n=0)) for f in sorted(target)}
    _ok(_sha(pzb) == V9D1_PROPOSAL_SHA and sorted(target) == ['s1.tex', 's2.tex', 's3.tex', 's4.tex',
                                                              'supplement.tex'] and
        all(c == 1 for *_x, c in ccount) and all(gen[f] == target[f] for f in target),
        f'W5 wording: proposal zip sha256 {_sha(pzb)[:8]}; C1-C3 applied once each {ccount}; generated supplement.tex '
        f'and s1-s4.tex = proposal + C1-C3 exactly; residual differences '
        f'{ {f: len(d) for f, d in wdiff.items()} }')
    res['W5_wording'] = {'proposal_zip_sha256': _sha(pzb), 'corrections': [list(c) for c in V9D1_CORRECTIONS],
                         'correction_counts': ccount, 'residual_diff_generated_vs_target': wdiff,
                         'diff_proposal_vs_target': cdiff}
    # ---- negative controls, in memory only: a planted defect must be caught where it was planted ----------------------
    ctl = []
    m3 = dict(v8mem)
    hdr3, rows3, _ = read_csv(m3['S3_adn_res_scenarios.csv'])
    j = next(i for i, r in enumerate(rows3) if r['profile'] == 'expected')
    rows3[j]['h12'] = repr(float(rows3[j]['h12']) + 1e-12)
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator='\n')
    wr.writerow(hdr3)
    wr.writerows([[r[c] for c in hdr3] for r in rows3])
    m3['S3_adn_res_scenarios.csv'] = buf.getvalue().encode('utf-8')
    e3c = v9_e3_audit({n: b for n, b in m3.items() if n.endswith('.csv')})['files']['S3_adn_res_scenarios.csv']
    ctl.append({'control': 'E3: one expected value of S3_adn_res_scenarios.csv moved by 1e-12',
                'caught_exactly': e3c['max_abs_dev_arithmetic'] > V9D1_DEV_BAR and
                e3c['argmax_arithmetic']['hour'] == 'h12'})
    g2 = dict(gen)
    g2['s3.tex'] = g2['s3.tex'].replace('pooled across all four seasons', 'pooled across all seasons', 1)
    ctl.append({'control': 'W5: one phrase of s3.tex altered',
                'caught_exactly': [f for f in target if g2[f] != target[f]] == ['s3.tex']})
    plant = '| `pc_base_adn_node5_MW` | MW | base active load of the ADN at TN node 5 |'
    rd_bad = rd9.replace(plant, plant[:-2] + ' (identical in the three ADNs) |', 1)
    ctl.append({'control': 'W2: the README column line of a base load says "identical in the three ADNs"',
                'caught_exactly': rd_bad != rd9 and [ln for ln in rd_bad.splitlines()
                                                     if re.search(r'(identical|same|common)', ln, re.I) and
                                                     re.search(r'base (active|reactive)? ?(load|demand)', ln, re.I) and
                                                     'not identical in the three ADNs' not in ln] ==
                [plant[:-2] + ' (identical in the three ADNs) |']})
    _ok(all(c['caught_exactly'] for c in ctl), f'negative controls: {[(c["control"], c["caught_exactly"]) for c in ctl]}')
    res['controls'] = ctl
    # ---- W6 numbering: .aux of v9 vs v8 -------------------------------------------------------------------------------
    a9 = v9_aux(open(os.path.join(sdir, 'logs', 'supplement.aux'), 'rb').read())
    a8 = v9_aux(open(os.path.join(REPO, V9D1_V8_DIR, 'logs', 'supplement.aux'), 'rb').read())
    num_diff = sorted(k for k in set(a9) | set(a8) if (a9.get(k) or (None,))[0] != (a8.get(k) or (None,))[0])
    pages = {k: [a8[k][1], a9[k][1]] for k in sorted(a8) if k in a9 and a8[k][1] != a9[k][1]}
    map9 = [(m['kind'], m['number'], m['label']) for m in rec['map']]
    map8 = [(m['kind'], m['number'], m['label']) for m in v8rec['map']]
    cnt = {k: sum(m[0] == k for m in map9) for k in ('section', 'table', 'figure')}
    _ok(not num_diff and set(a9) == set(a8) and map9 == map8 and cnt == {'section': 9, 'table': 17, 'figure': 21},
        f'W6 numbering: {len(a9)} labels of the .aux, the same labels at the same numbers as v8 {num_diff}; record map = '
        f'v8\'s ({cnt}); labels whose page changed: {len(pages)}')
    res['W6_numbering'] = {'aux_labels': len(a9), 'number_differences': num_diff, 'page_changes_v8_to_v9': pages,
                           'counts': cnt}
    # ---- W7 compile diagnostics against v8 --------------------------------------------------------------------------
    c9, c8 = rec['compile'], v8rec['compile']
    new_over = sorted(set(c9['overfull_pt']) - set(c8['overfull_pt']))
    _ok(c9['exit_code'] == 0 and not c9['errors'] and not c9['undefined_references'] and not c9['multiply_defined']
        and not c9['warning_lines'] and not new_over and not c9['rerun_requested'] and
        c9['tectonic'] == c8['tectonic'] and c9['command'] == c8['command'] and
        c9['SOURCE_DATE_EPOCH'] == c8['SOURCE_DATE_EPOCH'] and '\\documentclass[a4paper]{article}' in gen['supplement.tex'],
        f'W7 compile: {c9["tectonic"]} exit {c9["exit_code"]}; errors {len(c9["errors"])}, undefined '
        f'{c9["undefined_references"]}, multiply defined {c9["multiply_defined"]}, warning lines '
        f'{len(c9["warning_lines"])}, overfull {c9["overfull_pt"]} (v8 {c8["overfull_pt"]}), underfull '
        f'{c9["underfull"]} (v8 {c8["underfull"]}); 10 pt article class (no size option) as v8; pages '
        f'{rec["pdf"]["pages"]} (v8 {v8rec["pdf"]["pages"]})')
    res['W7_compile'] = {'v9': c9, 'v8': c8, 'pages': [v8rec['pdf']['pages'], rec['pdf']['pages']]}
    # ---- guards -------------------------------------------------------------------------------------------------------
    g_fail = GUARD.verify(0) + A.GUARD.verify(0)
    _ok(not g_fail and not any(PICKLE_COUNTS.values()) and not any(A.PICKLE_COUNTS.values()),
        f'guards: {GUARD.counts} / W180a {A.GUARD.counts}; pickle {PICKLE_COUNTS} / {A.PICKLE_COUNTS}')
    res.update({'guards': {'verifier': dict(GUARD.counts), 'w180a_module': dict(A.GUARD.counts), 'verify_0': g_fail,
                           'pickle': dict(PICKLE_COUNTS)},
                'verifier_sha256': A._sha(os.path.join(MR, 'verify_supplement.py')),
                'git_head': A._git('rev-parse', 'HEAD'), 'failures': list(FAILS), 'verdict_pass': not FAILS})
    os.makedirs(odir, exist_ok=True)
    with open(e3_json, 'x', encoding='utf-8') as h:
        h.write(GRIO.dumps(e3, indent=1, sort_keys=True) + '\n')
    with open(out_json, 'x', encoding='utf-8') as h:
        h.write(GRIO.dumps(res, indent=1, sort_keys=True) + '\n')
    _log(f'wrote {out_json} and {e3_json}')
    _log(f'VERDICT: {"PASS" if not FAILS else "FAIL"} ({len(FAILS)} failures)')
    return 0 if not FAILS else 3


# ======================================================================================================================
#  --v9-draft2 (P5.15 S56 W-v9b): the supplement v9 DRAFT 2 (stage 2: Sections S5-S8 from the proposal JES_S5-S8) at
#  Overleaf 43f4a56, against supplement v8 and draft 1. Read from committed files, the records and the manuscript clone;
#  the targets are written HERE from the task.
# ======================================================================================================================
V9D2_DIR = os.path.join(MR, 'supplement_v9_draft2_43f4a56')
V9D2_RECORD = 'supplement_v9_draft2_43f4a56_record.json'
V9D2_RESULT = 'verify_supplement_v9_draft2_result.json'
V9D2_REV = '43f4a56'
V9D2_PROPOSAL = os.path.join(MR, 'supplement_v9_proposals', 'JES_S5-S8_proposal.zip')
V9D2_PROPOSAL_SHA = 'e34a0fb2e0fa95461b0f6d4acbec75c87b5db2982b313ec018951f1b64077e7e'
V9D2_LOCMAP = os.path.join(MR, 'supplement_v9_build', 's12_location_map_draft2_proposal.csv')
V9D2_CENTRAL = 'S5_centralized_cost_check.csv'
V9D2_S8 = 'S8_pairwise_comparisons.csv'
V9D2_OLD_CHECK = os.path.join('data', 'SRP1', 'Results', 'P515S55', 'central_check', 'run_v1',
                              'central_check_results.json')
V9D2_CALIB = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'step4_calib_v2', 'calib_evaluation_20261130T082247.json')
V9D2_TITLES = {'S5': ('Coordination benchmark', 'Coordination and Centralized AC-OPF Benchmark'),
               'S6': ('Screening results', 'Investment Screening and Initialization'),
               'S7': ('Evaluation record', 'Investment Evaluation Results'),
               'S8': ('Pairwise comparisons', 'Investment Comparisons and Numerical Assessment')}
V9D2_LOC_DESC = ('sections and tables of the paper where the comparison is reported',
                 'related result in the paper, as in the last column of Table S12 ("Related result"): sections, tables '
                 'or appendices of the paper, or the supporting data of this supplement, where a related result is '
                 'reported, possibly rounded or aggregated; it points to related results and is not an exhaustive '
                 'index of every place where the paper uses the comparison')
V9D2_S5_CONV = ('its costs are not comparable with those of Sections S6 to S9.',
                'its costs are not comparable with those of Sections S6 to S9. The centralized AC-OPF check '
                '(`S5_centralized_cost_check.csv`) is also at half the base flexibility prices and without shared '
                'storage: four days of that single realization and two days of the nine joint scenarios (column '
                'scenario_count); its costs are EUR per representative day, except discounted_difference_EUR.')
V9D2_CENTRAL_UNITS = {'year': '', 'season': '', 'scenario_count': '', 'flexibility_price_factor': '',
                      'centralized_EUR_day': 'EUR/day', 'coordinated_EUR_day': 'EUR/day',
                      'coordinated_minus_centralized_EUR_day': 'EUR/day', 'relative_difference': '',
                      'coordination_cycles': '', 'discounted_block_weight': '', 'discounted_difference_EUR': 'EUR'}
V9D2_ENV = re.compile(r'\\begin\{table\}\[htbp\]\n.*?\\end\{table\}|\\begin\{longtable\}.*?\\end\{longtable\}', re.S)
V9D2_FRAGS = ('s5.tex', 's6.tex', 's7.tex', 's8.tex')
# ---- revision 2 (--v9-draft2-rev 2, the default; task W-v9e): the declared changes against revision 1, written HERE
# from the task (not read from the writer): the audited map with the author rulings of 2026-12-19, the author's D71
# exception, the Planner corrections C4-C8, the column operating_cost_weight; plus the boundary checks of the task.
V9D2R2_LOCMAP = os.path.join(MR, 'supplement_v9_build', 's12_location_map_draft2_final.csv')
V9D2R2_AUDITED = os.path.join(MR, 'supplement_v9_s12_location_audit_43f4a56', 's12_location_map_draft2_audited.csv')
V9D2R2_AUDITED_SHA = 'e893f664e8664c7730eee9b1592956aa885e4ea30deb9d1760e2ad6f9930cc68'   # committed in 7e9d72c2
# S12 reference form = candidate B {\let\bfseries\relax\ref{label}} (Planner ruling on the W-v9e review, TASKS 93b00e14).
V9D2R2_REF = '{\\let\\bfseries\\relax\\ref{%s}}'
V9D2R2_TEX_OVERRIDES = {**{f'D{i}': 'Table~' + V9D2R2_REF % 'tab:supp-savings-period-season' + '; Tables~6, C.2'
                           for i in (23, 24, 25, 26)},
                        **{f'D{i}': 'Supporting data (Table~' + V9D2R2_REF % 'tab:supp-record-costs' + ')'
                           for i in range(53, 58)},
                        **{f'D{i}': '4.5, App.~B.2, Table~B.1' for i in (69, 70, 71)}}
V9D2R2_REF_NUMBERS = {'tab:supp-savings-period-season': 'S13', 'tab:supp-record-costs': 'S9'}
V9D2R2_D71_OTHER = {'per_day_eur': {'Spring': -0.12454068881925195, 'Summer': 0.01614972235984169,
                                    'Autumn': 0.001042967283865437, 'Winter': 0.010822696815012023}}
V9D2R2_D71_WRITTEN = ('0.12', '-0.125; never exceeded 0.13')
V9D2R2_D71_PRINTED = {'-0.125': ('tab:central_cost_check', 'Spring 2025 & 139\\,122.530 & 139\\,122.406 & $-0.125$'),
                      'never exceeded 0.13': ('Section 4.5', 'never exceeded 0.13~\\euro{}')}
V9D2R2_C = (
    ('C4', 's5.tex', '\\texttt{S5\\_centralized\\_cost\\_check.csv}', 'S5\\_centralized\\_cost\\_check.csv'),
    ('C5', 's5.tex', 'The two warm starts for independent dispatch have the same displayed cost.',
     'The three starts for independent dispatch have the same displayed cost.'),
    ('C6', 's5.tex', '13.901\\,\\%', '13.9\\,\\%'),
    ('C7', 's5.tex', 'Multiplying the daily differences by the respective discounted block weights gives 16.709~\\euro{} '
                     'and 114.740~\\euro{} (D69 and D70).',
     'Multiplying the daily differences by the operating-cost weights $w_{y,d}=Y_yD_d(1+r)^{-(y-y_0)}$ of the two days '
     '(455 for winter 2025 and 373.258 for summer 2035) gives 16.709~\\euro{} and 114.740~\\euro{} (D69 and D70).'),
    ('C8', 's8.tex', 'Differences with magnitudes from 7 to 13~k\\euro{}, inclusive, remain unresolved, as do comparisons '
                     'that fail an applicable check.',
     'Differences with magnitudes from 7 to 13~k\\euro{}, inclusive, remain unresolved, as do larger differences that '
     'fail an applicable check.'))
V9D2R2_WEIGHT = ('discounted_block_weight', 'operating_cost_weight')
V9D2R2_R, V9D2R2_BAND = 10000.0, 3000.0     # R and the reporting margin of App. A.5 (main.tex l. 2243 at 43f4a56)
# W-v9f (TASKS 93b00e14), written HERE from the task: the strict same-plan boundary of the author ruling of 2026-12-19
# (resolved iff |d| > R + 3 kEUR, V <= R/4, limits met; exactly 13 kEUR unresolved), in the six S8 notes, the S9
# sentence, the README and the provenance; the D-number order wording; the CSV tilde style of D23-D26 and D53-D57.
V9D2R2_RULE = ('resolved iff |difference| > R + 3 kEUR (i.e. outside the inclusive reporting margin), V <= R/4 and the '
               'limits met')
V9D2R2_NOTES = {
    **{k: ('same plan under two aging settings: resolved = |difference| >= R + 3 kEUR with V <= R/4 and the limits '
           'met; percentage of the operating savings without aging',
           f'same plan under two aging settings: {V9D2R2_RULE}; percentage of the operating savings without aging')
       for k in ('D2', 'D42', 'D43')},
    **{k: ('same plan under two aging settings: resolved = |difference| >= R with V <= R/4 and the limits met; '
           'percentage relative to the value without aging',
           f'same plan under two aging settings: {V9D2R2_RULE}; percentage relative to the value without aging')
       for k in ('D44', 'D96', 'D97')}}
V9D2R2_CSV_LOC = {**{f'D{i}': 'Table~S13; Tables~6, C.2' for i in (23, 24, 25, 26)},
                  **{f'D{i}': 'Supporting data (Table~S9)' for i in range(53, 58)}}
V9D2R2_S9_EDIT = ('A comparison of the same plan under two settings is resolved when $|\\Delta| \\ge R + 3$~k\\euro{}, ',
                  'A comparison of the same plan under two settings is resolved when $|\\Delta| > R + 3$~k\\euro{}, ')
V9D2R2_ORDER = ('numbered as in Supplement v8 (D1, D2, ...); the order follows v8, not the order of first appearance in '
                'the revised article')
V9D2R2_README = (     # (old line or text, new) in the README of draft 1 -> draft 2
    ('Every difference reported in the paper, in order of first appearance: operands, value from the records, '
     'resolution terms and class.',
     'Every difference reported in the paper: operands, value from the records, resolution terms and class; '
     f'{V9D2R2_ORDER}.'),
    ('| `no` |  | comparison number (D1, D2, ...), in order of first appearance in the paper |',
     f'| `no` |  | comparison number, {V9D2R2_ORDER} |'),
    ('| `class` |  | resolved: \\|difference\\| >= R + 3 kEUR with V <= R/4 and the evaluation limits met; else not '
     'significant |',
     '| `class` |  | resolved: \\|difference\\| > R + 3 kEUR (i.e. outside the inclusive reporting margin) with V <= R/4 '
     'and the evaluation limits met; else not significant |'))
V9D2R2_PROV_STRICT = {    # provenance of the results part: path -> the strict / v8-order text (every element of '*')
    'csv/S8_pairwise_comparisons.csv/columns/no': f'comparison number, {V9D2R2_ORDER}',
    'csv/S8_pairwise_comparisons.csv/rows/*/no/formula': f'row number, {V9D2R2_ORDER}',
    'csv/S9_aging_selected_plan_pairs.csv/columns/class':
        'resolved: |difference| > R + 3 kEUR (i.e. outside the inclusive reporting margin) with V <= R/4 and the '
        'evaluation limits met; else not significant',
    'csv/S9_aging_selected_plan_pairs.csv/rows/*/class/formula': V9D2R2_RULE,
    'formulas/class_step': 'same plan under two settings: resolved iff |difference| > R + 3000 (outside the inclusive '
                           'reporting margin ||difference| - R| <= 3000), V <= R/4, limits met'}
# ---- revision 3 (--v9-draft2-rev 3; task W-v9g, author order of 2026-12-19, TASKS "Stage 2 revision 3"), written HERE
# from the task: the numbering sentence; written_in_paper refreshed against main.tex at 43f4a56 with the new last S8
# column paper_status (reported / derived / supplement_only); the D19 operand description. Every number and class =
# revision 2 (G1). The per-row evidence (item, file:line) is computed here independently of the writer.
V9D2R3_DIR = os.path.join(MR, 'supplement_v9_draft2r3_43f4a56')
V9D2R3_RECORD = 'supplement_v9_draft2r3_43f4a56_record.json'
V9D2R3_RESULT = 'verify_supplement_v9_draft2r3_result.json'
V9D2R3_EVIDENCE = 'verify_supplement_v9_draft2r3_written_in_paper_evidence.csv'
V9D2R3_OPERANDS = 'verify_supplement_v9_draft2r3_operand_table.csv'
V9D2R2_DIR_RECORD = os.path.join(V9D2_DIR, V9D2_RECORD)
V9D2R3_SENTENCE = ('Each comparison is assigned a unique identifier (D1–D100) that is used consistently throughout '
                   'the supplementary material and accompanying data files.')
V9D2R3_REFRESH = ('D1', 'D16', 'D19', 'D20', 'D21', 'D23', 'D24', 'D25', 'D26', 'D27', 'D43', 'D45', 'D46', 'D47',
                  'D49', 'D50', 'D51', 'D52', 'D53', 'D54', 'D55', 'D56', 'D57', 'D58', 'D59', 'D60', 'D65', 'D66',
                  'D72', 'D73', 'D74', 'D75', 'D76', 'D77', 'D80', 'D83', 'D84', 'D85', 'D86', 'D97')
V9D2R3_EXTENSIONS = ('D42', 'D90', 'D96')     # rows outside the 40 whose rev-2 cell attributed an unprinted value
V9D2R3_SUPP_ONLY = ('D23', 'D24', 'D25', 'D26', 'D53', 'D54', 'D55', 'D56', 'D57')
V9D2R3_NOT_PRINTED = ('403.1', '439.6', '150.4', '82.9')     # the task: verify these are not printed in main.tex
V9D2R3_D19 = ('(E23 - E14) / I(E23)', '(E14 - E23) / I(E23)')
V9D2R3_D19_S12 = ('\\emph{[(E23 $-$ E14) / I(E23)]}', '\\emph{[(E14 $-$ E23) / I(E23)]}')
V9D2R3_STATUSES = ('reported', 'derived', 'supplement_only')
# derived rows: the stored value from the printed items, written HERE (k = the stored difference in kEUR; rel = the
# stored relative_pct); each item at its printed precision, evaluated over the corners of the precision box
V9D2R3_DERIVED = {
    'D6': ('difference', 1.0, lambda p: p[1] - p[0], 'GWh: 808.3 - 0.7 (Table 4)'),
    'D19': ('difference', 1.0, lambda p: 100 * p[0] / p[1], '%: 100 x 182.4 / 944.7 (net saving over I(E23))'),
    'D27': ('difference', 1.0, lambda p: 100 - p[0], '%: 100 - 62 (the complementary share)'),
    'D58': ('difference', 1e-3, lambda p: p[0] - p[1], 'kEUR: 408.4 - 407.2 (Table C.1)'),
    'D59': ('difference', 1e-3, lambda p: p[0] - p[1], 'kEUR: 408.4 - 83.3 (Table C.1)'),
    'D60': ('difference', 1e-3, lambda p: p[0] - p[1], 'kEUR: 408.4 - 391.1 (Table C.1)'),
    'D83': ('difference', 1e-3, lambda p: p[0] - p[1], 'kEUR: 182.4 - 21.9 (App. C)'),
    'D84': ('difference', 1e-3, lambda p: p[0] - p[1], 'kEUR: 163.0 - 10.0 (App. C)'),
    'D96': ('difference', 1e-3, lambda p: p[0] - p[1], 'kEUR: 429.7 - 386.3 (App. C)'),
    'D97': ('difference', 1e-3, lambda p: p[1] - p[2], 'kEUR: 386.3 - 339.8 (App. C)')}
V9D2R3_DERIVED_REL = {'D96': lambda p: 100 * (p[0] - p[1]) / p[0], 'D97': lambda p: 100 * (p[1] - p[2]) / p[0]}
V9D2R3_REL_CONVENTION = ('D2', 'D42', 'D43')    # relative_pct = reduction of the operating savings (positive)
V9D2R3_WIP_DESC = ('the items printed in the revised article (43f4a56) for this comparison, separated by "; " (numbers '
                   'and words as printed, LaTeX markup removed), found at the locations of where_in_paper: with '
                   'paper_status reported, the value or statement as printed; with derived, the printed quantities '
                   'or statement from which the value follows; empty with supplement_only')
V9D2R3_STATUS_DESC = ('how the revised article (43f4a56) reports the value: reported = the article prints the value at '
                      'the precision shown, or prints the statement; derived = the article does not print the value, '
                      'but it follows from quantities or a statement the article prints (listed in written_in_paper); '
                      'supplement_only = the value is printed only in this supplementary material (written_in_paper '
                      'empty)')
V9D2R3_S8_TEXT = (
    'Every difference reported in the paper: operands, value from the records, resolution terms and class. '
    + V9D2R3_SENTENCE + ' The column paper_status states how the revised article (43f4a56) reports each value: reported '
    '(the article prints the value at the precision shown, or prints the statement; written_in_paper lists the items '
    'as printed), derived (the article does not print the value, but it follows from quantities or a statement the '
    'article prints; written_in_paper lists those printed items) or supplement_only (the value is printed only in this '
    'supplementary material; written_in_paper is empty). Every item of written_in_paper was checked against the text of '
    'the revised article (43f4a56) at the locations of where_in_paper.')
V9D2R3_README = (     # (revision-2 text, revision-3 text), applied after V9D2R2_README; each exactly once
    ('`S8_pairwise_comparisons.csv` | 100 | 20 |', '`S8_pairwise_comparisons.csv` | 100 | 21 |'),
    ('Every difference reported in the paper: operands, value from the records, resolution terms and class; '
     f'{V9D2R2_ORDER}. 100 rows, 20 columns.', f'{V9D2R3_S8_TEXT} 100 rows, 21 columns.'),
    (f'| `no` |  | comparison number, {V9D2R2_ORDER} |', f'| `no` |  | comparison number. {V9D2R3_SENTENCE} |'),
    ('| `written_in_paper` |  | the value(s) or words as printed in the paper |',
     f'| `written_in_paper` |  | {V9D2R3_WIP_DESC} |'),
    ('| `note` |  | remarks |\n\n### `S9_aging_selected_plan.csv`',
     f'| `note` |  | remarks |\n| `paper_status` |  | {V9D2R3_STATUS_DESC} |\n\n### `S9_aging_selected_plan.csv`'))
V9D2R3_OLD_WORDING = ('numbered as in Supplement v8', 'the order follows v8', 'not the order of first appearance')
V9D2R3_NUMBERING = os.path.join(MR, 'supplement_v9_s12_location_audit_43f4a56', 'ms_numbering_43f4a56.csv')
# ---- revision 4 (--v9-draft2-rev 4; task W-v9h, author rulings of 2026-12-19 on revision 3, TASKS "Stage 2 revision
# 4"), written HERE from the task: the README S8 file description ("or in this supplement") and relative_pct
# description; the D58-D60 comparison text; the numbering sentence in the S8 text introducing Table S12; the column
# v7_no removed from the S8 CSV (the mapping kept in the record / provenance only). Every number, class and D-identifier
# = revision 3 (H1); the revision-3 checks run on the revision-3 view of the draft (the revision-4 deltas masked back),
# and X11 checks the deltas exactly against the committed revision 3.
V9D2R4_DIR = os.path.join(MR, 'supplement_v9_draft2r4_43f4a56')
V9D2R4_RECORD = 'supplement_v9_draft2r4_43f4a56_record.json'
V9D2R4_RESULT = 'verify_supplement_v9_draft2r4_result.json'
V9D2R4_EVIDENCE = 'verify_supplement_v9_draft2r4_written_in_paper_evidence.csv'
V9D2R4_OPERANDS = 'verify_supplement_v9_draft2r4_operand_table.csv'
V9D2R3_DIR_RECORD = os.path.join(V9D2R3_DIR, V9D2R3_RECORD)
V9D2R4_REL_OLD = 'the difference as a percentage, where the paper states it so (reference named in the comparison)'
V9D2R4_REL_DESC = ('the difference as a percentage of the reference named in the comparison; for the operating-cost rows '
                   'of the selected plan under two aging settings (D2, D42, D43) it is the reduction of the operating '
                   'savings caused by aging, as a percentage of the savings without aging')
V9D2R4_CMP_ROWS = ('D58', 'D59', 'D60')
V9D2R4_CMP_CSV = ('(implied by "the highest among the four fixed plans")', '(comparison of the plans in Table C.1)')
V9D2R4_CMP_S12 = ("(implied by ``the highest among the four fixed plans'')", '(comparison of the plans in Table~C.1)')
V9D2R4_SENTENCE_TEX = ('Each comparison is assigned a unique identifier (D1--D100) that is used consistently throughout '
                       'the supplementary material and accompanying data files.')
V9D2R4_INTRO = ('Table~\\ref{tab:supp-pairs} identifies the evaluations behind each comparison by their row numbers in '
                'Table~\\ref{tab:supp-record-costs} or by the benchmark in Section~\\ref{sec:supp-benchmark}.')
V9D2R4_V7_LINE = ('| `v7_no` |  | number of the same comparison in the previous version of this table (new: added in this '
                  'version) |\n')
V9D2R4_README = (     # (revision-3 text, revision-4 text), applied after V9D2R3_README; each exactly once
    ('`S8_pairwise_comparisons.csv` | 100 | 21 |', '`S8_pairwise_comparisons.csv` | 100 | 20 |'),
    ('Every difference reported in the paper: operands',
     'Every difference reported in the paper or in this supplement: operands'),
    ('at the locations of where_in_paper. 100 rows, 21 columns.', 'at the locations of where_in_paper. 100 rows, 20 '
                                                                  'columns.'),
    (V9D2R4_V7_LINE, ''),
    (f'| `relative_pct` | % | {V9D2R4_REL_OLD} |', f'| `relative_pct` | % | {V9D2R4_REL_DESC} |'))


def v9d2r4_rev3_view(h4, r4, w4, v7_3):
    """The revision-3 view of the revision-4 S8 CSV: v7_no (from the committed revision 3) back as the second column,
    the D58-D60 comparison text masked back. The revision-4 deltas themselves are checked exactly in X11."""
    h = h4[:1] + ['v7_no'] + h4[1:]
    rows = []
    for r in r4:
        x = dict(r)
        if r['no'] in V9D2R4_CMP_ROWS:
            x['comparison'] = r['comparison'].replace(V9D2R4_CMP_CSV[1], V9D2R4_CMP_CSV[0])
        x['v7_no'] = v7_3.get(r['no'], '')
        rows.append({c: x[c] for c in h})
    return h, rows, [w + 1 for w in w4]


def v9d2r4_s8_rev3_view(t):
    """s8.tex of revision 4 with the two declared revision-4 edits reverted (the D19 operand text kept)."""
    return t.replace(V9D2R4_INTRO + ' ' + V9D2R4_SENTENCE_TEX + ' ', V9D2R4_INTRO + ' ', 1).replace(
        V9D2R4_CMP_S12[1], V9D2R4_CMP_S12[0])


def v9d2r4_x11(sdir, rec, mem, t9, a9):
    """X11 (revision 4, task W-v9h): every revision-4 delta against the committed revision 3, exactly. H1/H2 the CSV
    (v7_no removed, D58-D60 comparison text, nothing else), H3 tex / figures / .aux / pages, H4 the README, the numbering
    sentence in the S8 text, no reader-facing v7_no or version mention, the historical mapping in the record and the
    provenance only. Returns {'res', 'controls'}."""
    import difflib
    res = {}
    v9i = rec.get('v9') or {}
    r3rec_b = open(os.path.join(REPO, V9D2R3_DIR_RECORD), 'rb').read()
    r3rec = json.loads(r3rec_b)
    r3zb = open(os.path.join(REPO, V9D2R3_DIR, r3rec['zip']['name']), 'rb').read()
    r3pdf = open(os.path.join(REPO, V9D2R3_DIR, r3rec['pdf']['name']), 'rb').read()
    pr = v9i.get('predecessor_revision') or {}
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', V9D2R3_DIR], capture_output=True, text=True,
                           cwd=REPO).stdout.strip()
    r3commit = subprocess.run(['git', 'log', '-1', '--format=%H', '--', V9D2R3_DIR], capture_output=True, text=True,
                              cwd=REPO).stdout.strip()
    _ok(_sha(r3zb) == r3rec['zip']['sha256'] == pr.get('zip_sha256') and
        _sha(r3pdf) == r3rec['pdf']['sha256'] == pr.get('pdf_sha256') and _sha(r3rec_b) == pr.get('record_sha256') and
        (r3rec.get('v9') or {}).get('rev') == 3 and not dirty and pr.get('rev') == 3 and pr.get('commit') == r3commit
        and r3commit.startswith('20102740'),
        f'X11 predecessor revision = the committed revision 3 ({V9D2R3_DIR}, clean {not dirty}, commit {r3commit[:8]}): '
        f'zip {r3rec["zip"]["sha256"][:8]}, PDF {r3rec["pdf"]["sha256"][:8]}, record {_sha(r3rec_b)[:8]} = '
        f'v9.predecessor_revision of this record')
    with zipfile.ZipFile(io.BytesIO(r3zb)) as z:
        r3mem = {n: z.read(n) for n in z.namelist()}
    zdiff = sorted(n for n in set(r3mem) | set(mem) if r3mem.get(n) != mem.get(n))
    h3, r3rows, _ = read_csv(r3mem[V9D2_S8])
    v7_3 = {r['no']: r['v7_no'] for r in r3rows}

    def csv_fail(b4):
        """H1/H2: the revision-4 S8 CSV bytes against revision 3: v7_no dropped, the three D58-D60 cells, nothing else
        (byte-level rebuild and cell list)."""
        bad = []
        h4, r4, w4 = read_csv(b4)
        if h4 != [c for c in h3 if c != 'v7_no']:
            bad.append(f'header {h4}')
        if [r['no'] for r in r4] != [r['no'] for r in r3rows]:
            bad.append('D-identifiers / row order')
        if set(w4) != {len(h3) - 1}:
            bad.append(f'row widths {sorted(set(w4))}')
        cells = sorted((a['no'], c, a[c], b.get(c)) for a, b in zip(r3rows, r4) for c in h3
                       if c != 'v7_no' and a[c] != b.get(c))
        if [(x[0], x[1]) for x in cells] != [(k, 'comparison') for k in V9D2R4_CMP_ROWS] or not all(
                x[2].count(V9D2R4_CMP_CSV[0]) == 1 and x[3] == x[2].replace(*V9D2R4_CMP_CSV) for x in cells):
            bad.append(f'cells {[(x[0], x[1]) for x in cells]}')
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator='\n')
        rows3 = list(csv.reader(io.StringIO(r3mem[V9D2_S8].decode('utf-8'))))
        k7 = rows3[0].index('v7_no')
        w.writerows([[(v.replace(*V9D2R4_CMP_CSV) if j == rows3[0].index('comparison') and row[0] in V9D2R4_CMP_ROWS
                       else v) for j, v in enumerate(row) if j != k7] for row in rows3])
        if buf.getvalue().encode('utf-8') != b4:
            bad.append('bytes != revision 3 with v7_no dropped and the three declared texts')
        return bad, cells
    cf, cells = csv_fail(mem[V9D2_S8])
    _ok(not cf and zdiff == ['README.md', V9D2_S8, 'SHA256SUMS.txt'] and len(cells) == 3,
        f'X11 (H1, H2) the archive against revision 3: differing entries {zdiff}; {V9D2_S8}: header = revision 3\'s '
        f'without v7_no, the same 100 D-identifiers in order, every other column\'s values unchanged; exactly the 3 '
        f'comparison cells of D58-D60 differ ("{V9D2R4_CMP_CSV[0]}" -> "{V9D2R4_CMP_CSV[1]}"); the bytes = revision 3\'s '
        f'rebuilt with the column dropped and the three texts replaced {cf}')
    res['X11_csv'] = {'archive_entries_differing': zdiff, 'cells_changed': [list(x) for x in cells],
                      'columns_removed': [c for c in h3 if c not in read_csv(mem[V9D2_S8])[0]]}
    # the historical mapping: in the record (v9_info) and the results-part provenance only, all 100 pairs
    rpart = (v9i.get('parts') or {}).get('results') or ''
    rprov = json.load(open(os.path.join(REPO, rpart, 'provenance.json'), encoding='utf-8'))
    m_rec = ((v9i.get('v7_no_internal') or {}).get('mapping_D_to_v7'))
    m_prov = ((rprov.get('v9_draft2') or {}).get('v7_no_internal') or {}).get('mapping_D_to_v7')
    pcols = rprov['csv'][V9D2_S8]['columns']
    counts = {'D-number': sum(v.startswith('D') for v in v7_3.values()), 'new': sum(v == 'new' for v in v7_3.values())}
    _ok(m_rec == m_prov == v7_3 and len(v7_3) == 100 and counts == {'D-number': 72, 'new': 28} and
        'v7_no' not in pcols and all('v7_no' not in r for r in rprov['csv'][V9D2_S8]['rows']) and
        'provenance.json' not in mem and pcols.get('relative_pct') == V9D2R4_REL_DESC,
        f'X11 the D -> v7 mapping of revision 3 ({counts}) kept internally: = v9_info.v7_no_internal of the record and '
        f'of the results-part provenance ({rpart}), all 100 pairs; v7_no absent from the provenance\'s column '
        f'descriptions and rows; the provenance is not in the archive; its relative_pct description = the ruling')
    res['X11_v7_mapping'] = {'counts': counts, 'mapping': v7_3}
    # tex, figures, .aux against revision 3

    def s8_fail(t8):
        bad = []
        if t8.count(V9D2R4_SENTENCE_TEX) != 1 or t8.count(V9D2R4_INTRO + ' ' + V9D2R4_SENTENCE_TEX + ' For two plans,') != 1:
            bad.append('numbering sentence not once, right after the sentence introducing Table S12')
        s8_3 = open(os.path.join(REPO, V9D2R3_DIR, 's8.tex'), encoding='utf-8').read()
        want = s8_3.replace(V9D2R4_INTRO + ' ', V9D2R4_INTRO + ' ' + V9D2R4_SENTENCE_TEX + ' ', 1)
        rows = {ln.split(' & ', 1)[0]: ln for ln in s8_3.split('\n') if re.match(r'D\d+ & ', ln)}
        if s8_3.count(V9D2R4_CMP_S12[0]) != 3 or not all(rows[k].count(V9D2R4_CMP_S12[0]) == 1
                                                        for k in V9D2R4_CMP_ROWS):
            bad.append('revision 3: the old D58-D60 text not exactly once on each row')
        if t8 != want.replace(*V9D2R4_CMP_S12):
            bad.append('s8.tex != revision 3 + the sentence + the three D58-D60 texts')
        if V9D2R4_CMP_S12[0] in t8 or 'highest among the four' in t8:
            bad.append('old D58-D60 phrase present')
        return bad
    s8f = s8_fail(t9['s8.tex'])
    tex_eq = {f: open(os.path.join(sdir, f), 'rb').read() == open(os.path.join(REPO, V9D2R3_DIR, f), 'rb').read()
              for f in ('s1.tex', 's2.tex', 's3.tex', 's4.tex', 's5.tex', 's6.tex', 's7.tex', 's9.tex',
                        'supplement.tex')}
    fig4 = {f: _sha(b) for f, b in v9_files(os.path.join(sdir, 'figures')).items()}
    fig3 = {f: _sha(b) for f, b in v9_files(os.path.join(REPO, V9D2R3_DIR, 'figures')).items()}
    a3 = v9_aux(open(os.path.join(REPO, V9D2R3_DIR, 'logs', 'supplement.aux'), 'rb').read())
    num_diff = sorted(k for k in set(a9) | set(a3) if (a9.get(k) or (None,))[0] != (a3.get(k) or (None,))[0])
    page_diff = {k: [a3[k][1], a9[k][1]] for k in sorted(a3) if k in a9 and a3[k][1] != a9[k][1]}
    _ok(not s8f and all(tex_eq.values()) and fig4 == fig3 and not num_diff and set(a9) == set(a3) and
        rec['pdf']['pages'] == r3rec['pdf']['pages'] == 38,
        f'X11 (H3) tex against revision 3: {tex_eq} (s9.tex, the Table S16 caption included, unchanged); s8.tex = '
        f'revision 3\'s + the numbering sentence right after the sentence introducing Table S12 + the three D58-D60 '
        f'texts, nothing else {s8f}; {len(fig4)} figures = revision 3\'s; .aux: the same labels at the same numbers '
        f'{num_diff}; labels whose page changed {page_diff}; pages {rec["pdf"]["pages"]} (revision 3 '
        f'{r3rec["pdf"]["pages"]})')
    res['X11_tex'] = {'equal_rev3': tex_eq, 's8_failures': s8f, 'aux_number_changes': num_diff,
                      'aux_page_changes': page_diff, 'pages': [r3rec['pdf']['pages'], rec['pdf']['pages']]}
    # the README against revision 3

    def readme_fail(rd4):
        bad, rebuilt, n = [], r3mem['README.md'].decode('utf-8'), {}
        for a, b in V9D2R4_README:
            n[a[:40]] = rebuilt.count(a)
            rebuilt = rebuilt.replace(a, b)
        if any(v != 1 for v in n.values()):
            bad.append(f'edit counts {n}')
        if rebuilt != rd4:
            bad.append('README != revision 3 + the declared edits')
        if 'reported in the paper:' in rd4 or 'v7_no' in rd4:
            bad.append('stale S8 description or v7_no')
        return bad
    rd4 = mem['README.md'].decode('utf-8')
    rf = readme_fail(rd4)
    rdiff = list(difflib.unified_diff(r3mem['README.md'].decode('utf-8').splitlines(), rd4.splitlines(),
                                      'v9_draft2r3/README.md', 'v9_draft2r4/README.md', lineterm='', n=0))
    _ok(not rf, f'X11 (H4) README = revision 3\'s with exactly the declared edits (S8 Files row 21 -> 20 columns; the S8 '
                f'description "reported in the paper or in this supplement" and "20 columns"; the v7_no row removed; the '
                f'relative_pct description) {rf}; the numbering sentence still twice (X10)')
    res['X11_readme'] = {'failures': rf, 'diff_vs_rev3': rdiff}
    # no reader-facing v7_no or earlier-version mention left (README, every CSV, every .tex)
    tex_all = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(os.listdir(sdir))
               if f.endswith('.tex')}

    def mentions(readme, csvs, texs):
        out = []
        for name, txt in [('README.md', readme)] + sorted(csvs.items()) + sorted(texs.items()):
            for i, ln in enumerate(txt.split('\n'), 1):
                out += [[name, i, m.group(0)] for m in V9D2R3_VERSION_RX.finditer(ln)]
        return out
    csvs = {n: b.decode('utf-8') for n, b in mem.items() if n.endswith('.csv')}
    vm = mentions(rd4, csvs, tex_all)
    _ok(not vm, f'X11 no reader-facing v7_no or earlier-version mention ({V9D2R3_VERSION_RX.pattern}) in the README, '
                f'the {len(csvs)} CSVs or the {len(tex_all)} .tex files of the PDF: {vm}')
    res['X11_version_mentions'] = vm

    def controls():
        ctl = []
        h_, r_, _ = read_csv(mem[V9D2_S8])
        rows_ = list(csv.reader(io.StringIO(mem[V9D2_S8].decode('utf-8'))))
        buf = io.StringIO()
        csv.writer(buf, lineterminator='\n').writerows([row[:1] + [('v7_no' if k == 0 else v7_3[row[0]])] + row[1:]
                                                       for k, row in enumerate(rows_)])
        bv = buf.getvalue()
        ctl.append({'control': 'X11: v7_no reinstated in the S8 CSV',
                    'caught_exactly': bool(csv_fail(bv.encode('utf-8'))[0]) and
                    bool(mentions(rd4, dict(csvs, **{V9D2_S8: bv}), tex_all))})
        bd = mem[V9D2_S8].decode('utf-8').replace(
            '1.25 MVA/4 MWh at node 5 in 2030 - selected plan, 1.5x ' + V9D2R4_CMP_CSV[1],
            '1.25 MVA/4 MWh at node 5 in 2030 - selected plan, 1.5x ' + V9D2R4_CMP_CSV[0].replace('"', '""'), 1)
        cf_, cells_ = csv_fail(bd.encode('utf-8'))
        ctl.append({'control': 'X11: the D58 old phrase reinstated in the S8 CSV',
                    'caught_exactly': bd != mem[V9D2_S8].decode('utf-8') and bool(cf_) and
                    [x[0] for x in cells_] == ['D59', 'D60']})
        t8c = t9['s8.tex'].replace(V9D2R4_CMP_S12[1], V9D2R4_CMP_S12[0], 1)
        ctl.append({'control': 'X11: the D58 old phrase reinstated in Table S12',
                    'caught_exactly': t8c != t9['s8.tex'] and bool(s8_fail(t8c))})
        t8n = t9['s8.tex'].replace(V9D2R4_SENTENCE_TEX + ' ', '', 1)
        ctl.append({'control': 'X11: the numbering sentence missing from the PDF source (s8.tex)',
                    'caught_exactly': t8n != t9['s8.tex'] and bool(s8_fail(t8n))})
        rdc = rd4.replace('Every difference reported in the paper or in this supplement:',
                          'Every difference reported in the paper:', 1)
        ctl.append({'control': 'X11: the README S8 description "reported in the paper" without "or in this supplement"',
                    'caught_exactly': rdc != rd4 and bool(readme_fail(rdc))})
        return ctl
    return {'res': res, 'controls': controls}


def v9_rule_strict(d, v, limits):
    """The v9 same-plan rule (author ruling 2026-12-19), written here independently of the writer: resolved iff
    |d| > R + 3 kEUR, V <= R/4 and the limits met; else unresolved if |d| >= R - 3 kEUR; else indistinguishable."""
    if abs(d) > V9D2R2_R + V9D2R2_BAND and v <= V9D2R2_R / 4 and limits:
        return 'resolved'
    return 'unresolved' if abs(d) >= V9D2R2_R - V9D2R2_BAND else 'indistinguishable'


def v8_rule_historical(d, v, limits):
    """The historical v8 same-plan rule (>=; v8_step_class of supp6_results, retained for v8), for comparison only."""
    if abs(d) >= V9D2R2_R + V9D2R2_BAND and v <= V9D2R2_R / 4 and limits:
        return 'resolved'
    return 'unresolved' if abs(d) >= V9D2R2_R - V9D2R2_BAND else 'indistinguishable'


def v9d2r2_rule_rows(r8rows, s9pairs, s7rows):
    """Every S8 row D1-D100 and every Table S16 pair under both rules: (d, V (inf if none), limits of the E operands).
    Returns the rows, the twelve same-plan comparisons and the rows where the rules differ."""
    s7 = {r['row']: r for r in s7rows}
    out = []
    for r in r8rows:
        es = sorted(set(re.findall(r'E\d+', r['operands'])))
        d, v = float(r['difference']), float(r['V_pair_eur']) if r['V_pair_eur'] else float('inf')
        lim = all(s7[e]['gates_passed'] == '5/5' for e in es)
        out.append({'no': r['no'], 'difference': d, 'V': v, 'limits': lim, 'same_plan': 'same plan' in r['note'],
                    'recorded': r['class'], 'v9': v9_rule_strict(d, v, lim), 'v8': v8_rule_historical(d, v, lim)})
    for p in s9pairs:
        d, v = float(p['difference_eur']), float(p['V_pair_eur'])
        lim = all(s7[e]['gates_passed'] == '5/5' for e in (p['first'], p['second']))
        out.append({'no': f"S16: {p['pair']}", 'difference': d, 'V': v, 'limits': lim, 'same_plan': True,
                    'recorded': p['class'], 'v9': v9_rule_strict(d, v, lim), 'v8': v8_rule_historical(d, v, lim)})
    txt = {'resolved': 'resolved'}
    same = [x for x in out if x['same_plan']]
    return {'rows': out, 'same_plan': same, 'rules_differ': [x['no'] for x in out if x['v9'] != x['v8']],
            'same_plan_class_mismatch': [x['no'] for x in same if
                                         txt.get(x['v9'], f'not significant ({x["v9"]})') != x['recorded']]}


def v9d2r2_apply(texts, edits):
    out, n = dict(texts), {}
    for cid, f, old, new in edits:
        n[cid] = out[f].count(old)
        out[f] = out[f].replace(old, new)
    return out, n


def v9d2r2_boundaries(r8rows, s9pairs, s7rows):
    """Task item 4: (a) no same-plan comparison (S8 rows noted "same plan", Table S16 pairs) with |d| within 0.5 kEUR of
    R + 3 kEUR = 13 kEUR (so the strict v9 rule and the historical >= of v8 agree on every class);
    (b) C8: no expected-profile pair with |dF| < 7 kEUR (R - 3 kEUR) fails an applicable check (V <= R/4,
    A(x) + A(x') <= R/2, the five limits of both evaluations)."""
    s7 = {r['row']: r for r in s7rows}
    same = [(r['no'], float(r['difference'])) for r in r8rows if 'same plan' in r['note']] + \
           [(f"S16: {p['pair']}", float(p['difference_eur'])) for p in s9pairs]
    near = [x for x in same if abs(abs(x[1]) - (V9D2R2_R + V9D2R2_BAND)) <= 500.0]
    small = []
    for r in r8rows:
        if r['model'] != 'expected-profile' or r['difference_unit'] != 'EUR' or r['class'] == 'not classified' or \
                not r['V_pair_eur'] or abs(float(r['difference'])) >= V9D2R2_R - V9D2R2_BAND:
            continue
        es = re.findall(r'E\d+', r['operands'])
        fails = [k for k, ok in (('V', float(r['V_pair_eur']) <= V9D2R2_R / 4),
                                 ('A', float(r['A_sum_eur'] or 0) <= V9D2R2_R / 2),
                                 ('limits', all(s7[e]['gates_passed'] == '5/5' for e in es))) if not ok]
        small.append({'no': r['no'], 'difference': float(r['difference']), 'V': float(r['V_pair_eur']),
                      'A_sum': r['A_sum_eur'], 'operands': es, 'class': r['class'], 'fails': fails})
    for p in s9pairs:
        if abs(float(p['difference_eur'])) < V9D2R2_R - V9D2R2_BAND:
            a_sum = sum(float(s7[e]['A_eur']) for e in (p['first'], p['second']))
            fails = [k for k, ok in (('V', float(p['V_pair_eur']) <= V9D2R2_R / 4), ('A', a_sum <= V9D2R2_R / 2),
                                     ('limits', all(s7[e]['gates_passed'] == '5/5' for e in (p['first'], p['second']))))
                     if not ok]
            small.append({'no': f"S16: {p['pair']}", 'difference': float(p['difference_eur']),
                          'V': float(p['V_pair_eur']), 'A_sum': a_sum, 'operands': [p['first'], p['second']],
                          'class': p['class'], 'fails': fails})
    return {'same_plan': same, 'same_plan_min_abs': min(abs(x[1]) for x in same), 'same_plan_near_13k': near,
            'small_expected_profile_pairs': small, 'small_failing': [x for x in small if x['fails']]}


def v9d2r3_reduce(ln):
    """A main.tex line as read: thin spaces as commas, math shifts dropped, ties as spaces, \\% as %, footnote marks
    and \\text{} wrappers removed, whitespace collapsed."""
    s = ln.replace('\\,', ',').replace('{,}', ',').replace('$', '').replace('~', ' ').replace('\\%', '%')
    s = re.sub(r'\^\{\\text\{[^}]*\}\}', '', s)
    s = re.sub(r'\\(?:text|emph|textit|textbf)\{([^}]*)\}', r'\1', s)
    return re.sub(r'\s+', ' ', s)


def v9d2r3_locations(loc, numbering):
    """where_in_paper -> ([(key, start, end)], [supplement parts], [unknown parts]); written here independently of the
    writer. Keys as in ms_numbering: section '4.2', 'App.~C', 'A.5'; table 'Table~5', 'Table~C.1'. A bare token after
    Table(s)~ is a table; a range 5--7 / C.1--C.4 is expanded."""
    rng, sup, unk, mode = [], [], [], 'sec'
    for t in [x.strip() for x in re.split(r'[;,]', loc) if x.strip()]:
        if t.startswith('Supporting data') or re.search(r'Table~S\d', t):
            sup.append(t)
            mode = 'sec'
            continue
        if t.startswith('Table~') or t.startswith('Tables~'):
            mode, t = 'tab', t.split('~', 1)[1]
        elif t.startswith('App.~'):
            mode, t = 'sec', t.split('~', 1)[1]
            t = f'App.~{t}' if re.fullmatch(r'[A-C]', t) else t
        elif mode == 'tab' and re.fullmatch(r'\d+\.\d+', t):     # a section number (tables: 5, C.1) ends the list
            mode = 'sec'
        m = re.fullmatch(r'([A-C]\.)?(\d+)--([A-C]\.)?(\d+)', t)
        keys = [f'{m.group(1) or ""}{k}' for k in range(int(m.group(2)), int(m.group(4)) + 1)] if m else [t]
        for k in keys:
            k = f'Table~{k}' if mode == 'tab' else k
            if k in numbering:
                rng.append((k,) + numbering[k])
            else:
                unk.append(k)
    return rng, sup, unk


def v9d2r3_item_rx(item):
    if re.fullmatch(r'[+-]?\d[\d,]*(\.\d+)?', item):     # a number: a whole token; unsigned does not match signed
        return re.compile(r'(?<![\w.,+\-])' + re.escape(item) + r'(?![\d]|[.,]\d)')
    return re.compile('[' + item[0].upper() + item[0].lower() + ']' + re.escape(item[1:]))


def v9d2r3_find(item, red, ranges):
    """Every main.tex line (1-based, comments excluded) holding the item, and those inside the location ranges."""
    rx = v9d2r3_item_rx(item)
    hits = [i for i, s in red.items() if rx.search(s)]
    inside = [i for i in hits if any(a <= i <= b for _k, a, b in ranges)]
    return hits, inside


def v9d2r3_half(x):
    """Half a unit of the last printed digit."""
    x = x.replace(',', '').lstrip('+-')
    return 0.5 * 10 ** (-len(x.split('.')[1])) if '.' in x else 0.5


def v9d2r3_box(fn, items):
    """[min, max] of fn over the corners of the printed-precision box of the items."""
    import itertools
    vals = [float(x.replace(',', '')) for x in items]
    hs = [v9d2r3_half(x) for x in items]
    out = [fn([v + s * h for v, s, h in zip(vals, sg, hs)]) for sg in itertools.product((-1, 1), repeat=len(vals))]
    return min(out), max(out)


def v9d2r3_wip_evidence(rows, ms_lines, numbering, s9tex, s7tex):
    """Task item 2, for all 100 rows, written HERE independently of the writer. Per row: the status; each item of
    written_in_paper found in main.tex at 43f4a56 inside the locations of where_in_paper (file:line); reported: every
    numeric item equals the stored value (|difference| in its unit, /1e3, /1e6, or |relative_pct|) within half a unit
    of its last printed digit; derived: the value recomputed from the printed items by V9D2R3_DERIVED over the
    precision box contains the stored value; supplement_only: empty cell, the value at one decimal (kEUR) not printed
    in main.tex, and printed in Table S13 (D23-D26) or following from the Table S9 F cells of its operands (D53-D57).
    Returns (evidence rows, per-row verdicts, failures)."""
    red = {i: v9d2r3_reduce(ln) for i, ln in enumerate(ms_lines, 1) if not ln.lstrip().startswith('%')}
    i13 = s9tex.index('\\label{tab:supp-savings-period-season}')
    s13 = v9d2r3_reduce(s9tex[s9tex.rindex('\\begin{table', 0, i13):s9tex.index('\\end{table', i13)])
    i9 = s7tex.index('\\label{tab:supp-record-costs}')
    s9F = {}
    for ln in s7tex[i9:s7tex.index('\\end{longtable}', i9)].split('\n'):
        c = [x.strip() for x in re.split(r'(?<!\\)&', ln)]
        m = re.match(r'(E\d+)', c[0]) if len(c) == 7 else None
        if m:
            s9F[m.group(1)] = c[3].replace('\\,', '')
    ev, verdict, fails = [], {}, []
    for r in rows:
        no, st, wip = r['no'], r.get('paper_status', ''), r['written_in_paper']
        items = [x.strip() for x in wip.split(';')] if wip.strip() else []
        ranges, sup, unk = v9d2r3_locations(r['where_in_paper'], numbering)
        d = float(r['difference'])
        rel = float(r['relative_pct']) if r['relative_pct'] else None
        bad = []
        if st not in V9D2R3_STATUSES:
            bad.append(f'status {st!r}')
        if unk:
            bad.append(f'unknown locations {unk}')
        for it in items:
            hits, inside = v9d2r3_find(it, red, ranges)
            ev.append({'row': no, 'status': st, 'item': it,
                       'file_line': ' '.join(f'main.tex:{i}' for i in inside) or
                       ('(outside the locations) ' + ' '.join(f'main.tex:{i}' for i in hits) if hits else 'NOT FOUND'),
                       'locations': '; '.join(f'{k} {a}-{b}' for k, a, b in ranges)})
            if not inside:
                bad.append(f'item {it!r} not printed at the locations' + (f' (found at {hits})' if hits else ''))
        nums = [x for x in items if re.fullmatch(r'[+-]?\d[\d,]*(\.\d+)?', x)]
        if st == 'reported':
            cands = [abs(d), abs(d) / 1e3, abs(d) / 1e6] + ([abs(rel)] if rel is not None else [])
            for x in nums:
                v = abs(float(x.replace(',', '')))
                if not any(abs(v - c) <= v9d2r3_half(x) + 1e-12 for c in cands):
                    bad.append(f'reported item {x} is not the stored value at its precision')
        elif st == 'derived':
            if no not in V9D2R3_DERIVED:
                bad.append('derived without a derivation declared in the verifier')
            else:
                _f, scale, fn, txt = V9D2R3_DERIVED[no]
                lo, hi = v9d2r3_box(fn, nums)
                ok = lo - 1e-12 <= d * scale <= hi + 1e-12
                okr = True
                if no in V9D2R3_DERIVED_REL:
                    lr, hr = v9d2r3_box(V9D2R3_DERIVED_REL[no], nums)
                    okr = rel is not None and lr <= rel <= hr
                if not (ok and okr):
                    bad.append(f'derivation {txt}: [{lo}, {hi}] does not contain {d * scale}')
                ev.append({'row': no, 'status': st, 'item': f'derivation: {txt}', 'file_line':
                           f'interval [{lo:.6g}, {hi:.6g}] contains {d * scale:.8g}: {ok}' +
                           (f'; relative_pct {rel} in [{lr:.6g}, {hr:.6g}]: {okr}' if no in V9D2R3_DERIVED_REL else ''),
                           'locations': ''})
        elif st == 'supplement_only':
            k = f'{abs(d) / 1e3:.1f}'
            in_ms = [i for i, s in red.items() if v9d2r3_item_rx(k).search(s) or v9d2r3_item_rx('-' + k).search(s)
                     or v9d2r3_item_rx('+' + k).search(s)]
            if items:
                bad.append('supplement_only with a non-empty written_in_paper')
            if in_ms:
                bad.append(f'{k} is printed in main.tex at {in_ms}')
            if no in ('D23', 'D24', 'D25', 'D26'):
                where = 'Table S13' if v9d2r3_item_rx(k).search(s13) else None
            else:
                a, b = re.findall(r'E\d+', r['operands'])
                lo, hi = v9d2r3_box(lambda p: p[0] - p[1], [s9F[a], s9F[b]])
                where = f'Table S9: F({a}) - F({b}) = {s9F[a]} - {s9F[b]} in [{lo:.2f}, {hi:.2f}]' \
                    if lo <= d / 1e3 <= hi else None
            if not where:
                bad.append(f'{k} not found in the supplement table')
            ev.append({'row': no, 'status': st, 'item': f'value {k} kEUR', 'file_line':
                       f'not in main.tex ({len(in_ms)} lines); {where or "NOT IN THE SUPPLEMENT TABLE"}',
                       'locations': '; '.join(sup)})
        if not items and st != 'supplement_only':
            bad.append('empty written_in_paper with status ' + st)
        verdict[no] = bad
        fails += [f'{no}: {b}' for b in bad]
    return ev, verdict, fails


def v9d2r3_operand_table(r8, s7rows, s5s, s5n, s5c, s9a, s9dn, s9ps):
    """Task item 3: every S8 row D1-D100, its operand expression read literally with the quantity it names (F unless
    the expression or the comparison names Q, value, credit or a cost component), evaluated from the archive's own
    CSVs where they hold the operands, against the stored difference and relative_pct. Written HERE, independently of
    the writer. One dict per row: expression, quantity, evaluated, stored, match (True / False / None = not
    machine-evaluable), reason."""
    s7 = {r['row']: r for r in s7rows}

    def f(e, k):
        return float(s7[e][k])

    def F(e):
        return f(e, 'F_eur')

    def Q(e):
        return f(e, 'Q_eur')

    def I(e):
        return f(e, 'I_eur')

    def C(e):
        return f(e, 'C_salvage_eur') if s7[e]['C_salvage_eur'] != '' else 0.0

    aging = {r['evaluation']: r for r in s9a}
    out = []
    for r in r8:
        no, ex, cmp_ = r['no'], r['operands'], r['comparison']
        d = float(r['difference'])
        rel = float(r['relative_pct']) if r['relative_pct'] else None
        ev, q, why, ev_rel = None, None, '', None
        m = re.fullmatch(r'E(\d+) - E(\d+)', ex)
        mc = re.fullmatch(r'E(\d+) - E(\d+) \((components|components by network|components by planning period)\)', ex)
        if m:
            a, b = f'E{m.group(1)}', f'E{m.group(2)}'
            if cmp_.startswith('Operating cost Q'):
                q, ev = 'Q (named by the comparison)', Q(a) - Q(b)
            elif cmp_.startswith('Terminal credit'):
                q, ev = 'terminal credit (named by the comparison)', C(a) - C(b)
            else:
                q, ev = 'F', F(a) - F(b)
        elif re.fullmatch(r'Q\(E\d+\) - Q\(E\d+\)', ex):
            a, b = re.findall(r'E\d+', ex)
            q, ev = 'Q', Q(a) - Q(b)
            if rel is not None:     # relative to the operating savings without aging: Q(E14) - Q(E71)
                ev_rel = 100 * ev / (Q('E14') - Q('E71'))
        elif re.fullmatch(r'value\(E\d+\) - value\(E\d+\) = F\(E\d+\) - F\(E\d+\)', ex):
            a, b, c_, d_ = re.findall(r'E\d+', ex)

            def val(e):
                return Q('E14') - Q(e) + C(e)
            v1, v2 = val(a) - val(b), F(c_) - F(d_)
            q, ev = 'value = Q(E14) - Q(x) + terminal credit(x); and F', v1
            why = f'both forms: value form {v1!r}, F form {v2!r}'
            if abs(v1 - v2) > 1e-6:
                ev, why = None, why + ' (forms disagree)'
            if rel is not None:     # relative to the value without aging, value(E22)
                ev_rel = 100 * v1 / val('E22')
        elif ex == 'I + Q of E71 - F(E14)':
            q, ev = '(I + Q) and F', I('E71') + Q('E71') - F('E14')
        elif re.fullmatch(r'Q\(E14\) - Q\(E\d+\) \+ terminal credit\(E\d+\)', ex):
            e = re.findall(r'E\d+', ex)[1]
            q, ev = 'Q and terminal credit', Q('E14') - Q(e) + C(e)
        elif re.fullmatch(r'\(E\d+ - E\d+\) / I\(E\d+\)', ex):
            a, b, c_ = re.findall(r'E\d+', ex)
            q, ev = 'F over I, in %', 100 * (F(a) - F(b)) / I(c_)
        elif mc:
            a, b, kind = f'E{mc.group(1)}', f'E{mc.group(2)}', mc.group(3)
            if kind == 'components by network':
                tot = [x for x in s9dn if x['planning_period'] == 'total'][0]
                if 'nodes 7 and 9' in cmp_:
                    q = 'share of the DN flexibility-cost difference by network, %'
                    ev = 100 * (float(tot['DN7_eur']) + float(tot['DN9_eur'])) / float(tot['total_eur'])
                elif 'node 5' in cmp_:
                    q = 'share of the DN flexibility-cost difference by network, %'
                    ev = 100 * float(tot['DN5_eur']) / float(tot['total_eur'])
                why = 'ratio of two same-signed parts of E23 - E14: sign-free'
            elif kind == 'components by planning period':
                comp = 'avoided DN flexibility cost' if cmp_.startswith('DN flexibility') else \
                    'avoided TN generation cost'
                per = re.search(r'(\d{4})-(\d{4})', cmp_).group(0)
                row = [x for x in s9ps if x['component'] == comp and x['planning_period'] == per][0]
                q, ev = f'{comp.replace("avoided ", "")}, {per} (component named by the comparison)', \
                    -float(row['total_eur'])
                why = 'E23 - E14 = -(avoided cost) of S9_savings_by_period_and_season.csv'
            else:
                if b == 'E14' and a in aging:
                    g = aging[a]
                    if cmp_.startswith('Operating cost Q'):
                        q, ev = 'Q (named by the comparison)', Q(a) - Q(b)
                    elif cmp_.startswith('Terminal credit'):
                        q, ev = 'terminal credit (named by the comparison)', C(a) - C(b)
                    elif cmp_.startswith('DN flexibility cost'):
                        q, ev = 'DN flexibility cost (named by the comparison)', -float(g['dn_flexibility_saving_eur'])
                    elif cmp_.startswith('TN generation cost'):
                        q, ev = 'TN generation cost (named by the comparison)', -float(g['tn_generation_saving_eur'])
                    elif cmp_.startswith('DN flexibility share'):
                        q = 'share of the DN flexibility-cost change in the operating-cost change, %'
                        ev = 100 * float(g['dn_flexibility_saving_eur']) / float(g['operating_saving_eur'])
                        why = 'ratio of two same-signed changes of E23 - E14: sign-free'
                elif cmp_.startswith('Terminal credit'):
                    q, ev = 'terminal credit (named by the comparison)', C(a) - C(b)
                else:
                    q = 'cost component (named by the comparison)'
                    why = 'the components of the scenario-set evaluations are not in the archive'
        elif ex == '(E66 - E64) vs (E23 - E14), within each model':
            de, ds = F('E23') - F('E14'), F('E66') - F('E64')
            q, ev = '% by which the scenario-set reduction is smaller', 100 * (de - ds) / de
        elif ex == 'coordination benchmark, cost per start':
            co = [x for x in s5s if x['arrangement'] == 'Coordinated'][0]
            arr = {'Independent': 'Independent DSO dispatch', 'Passive': 'Passive DN operation',
                   'Coordinated with nonnegative': 'Coordinated, nonnegative DN imports'}
            k = [v for kk, v in arr.items() if cmp_.startswith(kk)][0]
            q, ev = 'Q, lowest start', min(float(x['Q_eur']) for x in s5s if x['arrangement'] == k) - float(co['Q_eur'])
        elif ex == 'difference / cost of independent DSO dispatch':
            co = [x for x in s5s if x['arrangement'] == 'Coordinated'][0]
            qi = min(float(x['Q_eur']) for x in s5s if x['arrangement'] == 'Independent DSO dispatch')
            q, ev = '(Q_ind - Q_coord) / Q_ind, %', 100 * (qi - float(co['Q_eur'])) / qi
        elif ex == 'coordination benchmark, curtailment':
            co = [x for x in s5s if x['arrangement'] == 'Coordinated'][0]
            lo = [x for x in s5s if x['arrangement'] == 'Independent DSO dispatch' and x['lowest_of_starts'] == 'yes'][0]
            q, ev = 'curtailment, GWh', float(lo['curtailed_res_GWh']) - float(co['curtailed_res_GWh'])
        elif ex == 'coordination benchmark by network':
            n = [x for x in s5n if x['arrangement'] == 'Independent DSO dispatch'][0]
            col = 'TN' if cmp_.startswith('TN') else 'DN'
            q, ev = f'{col} operating-cost increase', float(n[f'{col}_increase_over_coordinated_eur'])
            ev_rel = float(n[f'{col}_share_of_increase_pct'])
        elif ex == 'centralized multi-period AC OPF':
            if 'largest absolute' in cmp_:
                q = 'max |coordinated - centralized|, single realization'
                ev = max(abs(float(x['coordinated_minus_centralized_EUR_day'])) for x in s5c
                         if x['scenario_count'] == '1')
                why = 'magnitude by definition'
            else:
                yr = '2025' if 'winter 2025' in cmp_ else '2035'
                x = [x for x in s5c if x['year'] == yr and x['scenario_count'] == '9'][0]
                q, ev = 'coordinated - centralized, discounted', float(x['discounted_difference_EUR'])
        elif ex == 'E64, E66, E65':
            pi = {e: f(e, 'priced_interface_mismatch_eur') for e in ('E64', 'E65', 'E66')}
            q = 'max |Pi(a) - Pi(b)| over the pairs (priced interface mismatch)'
            ev = max(abs(pi['E66'] - pi['E64']), abs(pi['E65'] - pi['E64']), abs(pi['E66'] - pi['E65']))
            why = 'magnitude by definition'
        elif ex.endswith('credit repriced') or ex.endswith('reweighted') or ex.startswith('E14, E15'):
            q = 'F with a repriced credit' if 'credit' in ex else 'F reweighted at another discount rate' if \
                'reweighted' in ex else 'pilot offsets'
            why = {'F with a repriced credit': 'the repriced credits are not in the archive (only the standard '
                                               'credit of S7)',
                   'F reweighted at another discount rate': 'the reweighted costs are not in the archive',
                   'pilot offsets': 'the pilot pair offsets are not in the archive; magnitude by definition'}[q]
        else:
            why = 'expression not recognized'
        rec = {'no': no, 'expression': ex, 'comparison': cmp_, 'quantity': q, 'stored': d, 'evaluated': ev,
               'stored_relative_pct': rel, 'evaluated_relative_pct': ev_rel, 'reason': why}
        if ev is None:
            rec['match'] = None
        else:
            rec['match'] = abs(ev - d) <= 1e-6 * max(1.0, abs(d))
            rec['sign_match'] = (ev > 0) == (d > 0)
        if rel is not None and ev_rel is not None:
            rec['relative_signed_match'] = abs(ev_rel - rel) <= 1e-6 * max(1.0, abs(rel))
            rec['relative_magnitude_match'] = abs(abs(ev_rel) - abs(rel)) <= 1e-6 * max(1.0, abs(rel))
        out.append(rec)
    return out


def v9d2_balanced(t, i):
    """Index just past the brace group opening at t[i] == '{'."""
    depth = 0
    for j in range(i, len(t)):
        if t[j] == '{' and t[j - 1] != '\\':
            depth += 1
        elif t[j] == '}' and t[j - 1] != '\\':
            depth -= 1
            if depth == 0:
                return j + 1
    raise RuntimeError('unbalanced braces')


def v9d2_tables(t):
    """Every table environment with its caption, the S12 header and the last cell of each S12 row masked; returns
    (masked environments, captions, {D-number: last cell})."""
    envs, caps, last = [], [], {}
    for e in V9D2_ENV.findall(t):
        out, k = '', 0
        while True:
            i = e.find('\\caption{', k)
            if i < 0:
                out += e[k:]
                break
            j = v9d2_balanced(e, i + len('\\caption'))
            caps.append(e[i + len('\\caption{'):j - 1])
            out += e[k:i] + '\\caption{CAPTION}'
            k = j
        lines = []
        for ln in out.split('\n'):
            if ln.startswith('No. & Comparison & '):
                ln = re.sub(r'& (Where in the paper|Related result) \\\\$', '& LOCATION-HEAD \\\\\\\\', ln)
            m = re.match(r'^(D\d+) & ', ln)
            if m and ln.endswith(' \\\\'):
                cells = re.split(r'(?<!\\)&', ln[:-3])
                last[m.group(1)] = cells[-1].strip()
                ln = '&'.join(cells[:-1]) + '& LOCATION \\\\'
            lines.append(ln)
        envs.append('\n'.join(lines))
    return envs, caps, last


def v9d2_prose_numbers(t):
    t = V9D2_ENV.sub(' ', t).replace('\\,', '')
    return re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?', t)


def v9d2_central_expected():
    """The six rows from the records, computed here independently of the writer: the single-realization days from the
    central check (coordinated = comparator gen_plus_flex, centralized = primary C_gen_plus_flex); the nine-scenario
    blocks from the calibration record (coordinated = Q_b of the terminal cycle of the series, centralized =
    w_b_C_central_eur; both divided by w_b)."""
    old = json.load(open(os.path.join(REPO, V9D2_OLD_CHECK), encoding='utf-8'))
    cal = json.load(open(os.path.join(REPO, V9D2_CALIB), encoding='utf-8'))
    rows = []
    for day in ('Spring', 'Summer', 'Autumn', 'Winter'):
        d = old['days'][day]
        cen, coo = d['primary']['costs']['C_gen_plus_flex'], d['comparator']['gen_plus_flex']
        rows.append({'year': 2025, 'season': day, 'scenario_count': 1, 'centralized': cen, 'coordinated': coo,
                     'diff': coo - cen, 'archived_diff': d['primary']['diff_eur']})
    for inst, year, day in (('A', 2025, 'Winter'), ('B', 2035, 'Summer')):
        b = cal['instances'][inst]['blocks'][f'{year}|{day}']
        term = b['decision']['terminal']
        last = b['series'][-1]
        w = b['w_b']
        rows.append({'year': year, 'season': day, 'scenario_count': 9, 'centralized': b['w_b_C_central_eur'] / w,
                     'coordinated': last['Q_b'] / w, 'diff': (last['Q_b'] - b['w_b_C_central_eur']) / w,
                     'e_b': term['e_b'], 'series_last_cycle': last['cycle'], 'series_last_e_b': last['e_b'],
                     'cycle': term['cycle'], 'w_b': w, 'calibrated': b['calibrated'],
                     'w_formula': 5 * 91 / 1.02 ** (year - 2025)})   # Y_y D_d = 5 years x 91 days, r = 2 %
    return rows, {V9D2_OLD_CHECK: _sha(open(os.path.join(REPO, V9D2_OLD_CHECK), 'rb').read()),
                  V9D2_CALIB: _sha(open(os.path.join(REPO, V9D2_CALIB), 'rb').read())}


V9D2_TOL = {'diff_abs_eur_day': 1e-8, 'coordinated_rel': 1e-12, 'relative_rel': 1e-6}


def v9d2_central_compare(rc, rows_c, wcol='discounted_block_weight'):
    """CSV rows against the recomputed rows. Exact (float equality) for the single-realization rows and every
    centralized cost; for the nine-scenario coordinated cost, difference and relative difference, which are computed
    here by another route (Q_b of the terminal cycle rather than C_central + e_b), within V9D2_TOL. wcol: the name of
    the weight column (revision 2: operating_cost_weight)."""
    bad = []
    for r, e in zip(rc, rows_c):
        got = {k: float(r[k]) for k in ('centralized_EUR_day', 'coordinated_EUR_day',
                                        'coordinated_minus_centralized_EUR_day', 'relative_difference')}
        want = {'centralized_EUR_day': e['centralized'], 'coordinated_EUR_day': e['coordinated'],
                'coordinated_minus_centralized_EUR_day': e['diff'], 'relative_difference': e['diff'] / e['centralized']}
        for k in got:
            if e['scenario_count'] == 1 or k == 'centralized_EUR_day':
                ok = got[k] == want[k]
            elif k == 'coordinated_EUR_day':
                ok = abs(got[k] - want[k]) <= V9D2_TOL['coordinated_rel'] * abs(want[k])
            elif k == 'coordinated_minus_centralized_EUR_day':
                ok = abs(got[k] - want[k]) <= V9D2_TOL['diff_abs_eur_day']
            else:
                ok = abs(got[k] - want[k]) <= V9D2_TOL['relative_rel'] * abs(want[k])
            if not ok:
                bad.append([r['season'], r['year'], k, got[k], want[k]])
        if (int(r['year']), r['season'], int(r['scenario_count'])) != (e['year'], e['season'], e['scenario_count']):
            bad.append([r['season'], r['year'], 'key'])
        if e['scenario_count'] == 1:
            if abs(e['diff'] + e['archived_diff']) > 1e-8 or r['coordination_cycles'] or \
                    r[wcol] or r['discounted_difference_EUR']:
                bad.append([r['season'], r['year'], 'single-realization sign or blanks'])
        else:
            if float(r['discounted_difference_EUR']) != e['e_b'] or int(r['coordination_cycles']) != e['cycle'] or \
                    float(r[wcol]) != e['w_b'] or e['series_last_cycle'] != e['cycle'] or \
                    e['series_last_e_b'] != e['e_b'] or e['calibrated'] is not True or \
                    abs(e['w_b'] - e['w_formula']) > 1e-9 or abs(e['diff'] * e['w_b'] - e['e_b']) > 1e-6:
                bad.append([r['season'], r['year'], 'nine-scenario terms'])
        if float(r['flexibility_price_factor']) != 0.5:
            bad.append([r['season'], r['year'], 'price factor'])
    return bad


V9D2R3_NUMERIC = ('record_price_multiplier', 'price_level', 'difference', 'difference_unit', 'relative_pct',
                  'V_pair_eur', 'nu_sum_eur', 'abs_dPi_eur', 'G_sum_eur', 'A_sum_eur', 'other_terms', 'class')
V9D2R3_VERSION_RX = re.compile(r'Supplement v\d|\bv[78]\b|version 8|version 7|v7_no|previous version|this version')


def v9d2r3_x10(sdir, rec, mem, r9, h9, t9, a9, ms, rev=3):
    """X10 (revision 3, task W-v9g): G1 against the committed revision 2, the written_in_paper evidence of all 100
    rows, the supplement-only rows and the four values not printed, the operand table, the numbering text and the
    version-mention inventory. Returns {'res', 'controls' (a callable), 'evidence', 'operand_rows'}.
    Revision 4 (W-v9h): called on the revision-3 view (r9, h9 and t9['s8.tex'] with the revision-4 deltas masked back);
    the predecessor revision of the record is revision 3 (checked in X11), so here the committed revision 2 is checked
    against its own record only."""
    res = {}
    v9i = rec.get('v9') or {}
    r2rec_b = open(os.path.join(REPO, V9D2R2_DIR_RECORD), 'rb').read()
    r2rec = json.loads(r2rec_b)
    r2zb = open(os.path.join(REPO, V9D2_DIR, r2rec['zip']['name']), 'rb').read()
    r2pdf = open(os.path.join(REPO, V9D2_DIR, r2rec['pdf']['name']), 'rb').read()
    pr = v9i.get('predecessor_revision') or {}
    if rev == 4:    # revision 2 = its own record (the record's predecessor revision is revision 3: X11)
        pr = {'zip_sha256': r2rec['zip']['sha256'], 'pdf_sha256': r2rec['pdf']['sha256'],
              'record_sha256': _sha(r2rec_b), 'rev': 2}
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', V9D2_DIR], capture_output=True, text=True,
                           cwd=REPO).stdout.strip()
    _ok(_sha(r2zb) == r2rec['zip']['sha256'] == pr.get('zip_sha256') and
        _sha(r2pdf) == r2rec['pdf']['sha256'] == pr.get('pdf_sha256') and _sha(r2rec_b) == pr.get('record_sha256') and
        (r2rec.get('v9') or {}).get('rev') == 2 and not dirty and pr.get('rev') == 2,
        f'X10 predecessor revision = the committed revision 2 ({V9D2_DIR}, clean {not dirty}): zip '
        f'{r2rec["zip"]["sha256"][:8]}, PDF {r2rec["pdf"]["sha256"][:8]}, record {_sha(r2rec_b)[:8]} = '
        + ('its record (revision 4: the predecessor revision is revision 3, X11)' if rev == 4 else
           'v9.predecessor_revision of this record'))
    with zipfile.ZipFile(io.BytesIO(r2zb)) as z:
        r2mem = {n: z.read(n) for n in z.namelist()}
    zdiff = sorted(n for n in set(r2mem) | set(mem) if r2mem.get(n) != mem.get(n))
    h2, r2rows, _ = read_csv(r2mem[V9D2_S8])
    declared = {(k, 'written_in_paper') for k in V9D2R3_REFRESH + V9D2R3_EXTENSIONS} | {('D19', 'operands')}

    def g1(rows):
        return sorted((a['no'], c, a[c], b[c]) for a, b in zip(r2rows, rows) for c in h2 if a[c] != b[c])
    changed = g1(r9)
    num_changed = [x for x in changed if x[1] in V9D2R3_NUMERIC]
    _ok(zdiff == ['README.md', 'S8_pairwise_comparisons.csv', 'SHA256SUMS.txt'] and h9 == h2 + ['paper_status'] and
        [r['no'] for r in r2rows] == [r['no'] for r in r9] and {(x[0], x[1]) for x in changed} == declared and
        not num_changed and len(changed) == 44,
        f'X10 (G1) the archive against revision 2: differing entries {zdiff}; S8 header = revision 2\'s + paper_status; '
        f'{len(changed)} cells changed, exactly the declared ones (written_in_paper of the 40 rows and of D42, D90, D96; '
        f'the D19 operands); numeric and class columns {list(V9D2R3_NUMERIC)} unchanged in all 100 rows '
        f'(changed: {num_changed})')
    res['X10_G1'] = {'archive_entries_differing': zdiff, 'cells_changed': [list(x) for x in changed],
                     'numeric_or_class_changed': num_changed}
    # the tex files and figures against revision 2: s8.tex differs by the D19 operand text only
    tex_eq = {}
    for f in ('s1.tex', 's2.tex', 's3.tex', 's4.tex', 's5.tex', 's6.tex', 's7.tex', 's9.tex', 'supplement.tex'):
        tex_eq[f] = open(os.path.join(sdir, f), 'rb').read() == open(os.path.join(REPO, V9D2_DIR, f), 'rb').read()
    s8_2 = open(os.path.join(REPO, V9D2_DIR, 's8.tex'), encoding='utf-8').read()
    s8_ok = s8_2.count(V9D2R3_D19_S12[0]) == 1 and s8_2.replace(*V9D2R3_D19_S12) == t9['s8.tex'] and \
        V9D2R3_D19_S12[0] not in t9['s8.tex']
    fig3 = {f: _sha(b) for f, b in v9_files(os.path.join(sdir, 'figures')).items()}
    fig2 = {f: _sha(b) for f, b in v9_files(os.path.join(REPO, V9D2_DIR, 'figures')).items()}
    a2 = v9_aux(open(os.path.join(REPO, V9D2_DIR, 'logs', 'supplement.aux'), 'rb').read())
    aux_diff = sorted(k for k in set(a9) | set(a2) if a9.get(k) != a2.get(k))
    _ok(all(tex_eq.values()) and s8_ok and fig3 == fig2 and not aux_diff and
        rec['pdf']['pages'] == r2rec['pdf']['pages'] == 38,
        f'X10 (G5) tex against revision 2: {tex_eq}; s8.tex = revision 2\'s with exactly the D19 operand text '
        f'"{V9D2R3_D19_S12[0]}" -> "{V9D2R3_D19_S12[1]}" {s8_ok}; {len(fig3)} figures = revision 2\'s; every .aux label '
        f'at the same number and page as revision 2 (differ {aux_diff}); pages {rec["pdf"]["pages"]} (revision 2 '
        f'{r2rec["pdf"]["pages"]})')
    res['X10_tex'] = {'equal_rev2': tex_eq, 's8_d19_only': s8_ok, 'aux_label_or_page_changes': aux_diff}
    # D19: the corrected operands reproduce the stored value (G2)
    _, s7r, _ = read_csv(mem['S7_evaluation_record.csv'])
    s7 = {r['row']: r for r in s7r}
    fe14, fe23, ie23 = (float(s7[e][k]) for e, k in (('E14', 'F_eur'), ('E23', 'F_eur'), ('E23', 'I_eur')))
    d19 = [r for r in r9 if r['no'] == 'D19'][0]
    v_new, v_old = 100 * (fe14 - fe23) / ie23, 100 * (fe23 - fe14) / ie23
    _ok(d19['operands'] == V9D2R3_D19[1] and v_new == float(d19['difference']) and v_old < 0,
        f'X10 (G2) D19: 100 (F(E14) - F(E23)) / I(E23) = 100 x ({fe14!r} - {fe23!r}) / {ie23!r} = {v_new!r} = the '
        f'stored {d19["difference"]} (the revision-2 form (E23 - E14) gives {v_old:.7f}); I(E23) = {ie23 / 1e3:.1f} kEUR')
    res['X10_D19'] = {'F_E14': fe14, 'F_E23': fe23, 'I_E23': ie23, 'corrected': v_new, 'as_written_rev2': v_old,
                      'stored': d19['difference']}
    # written_in_paper: per-row evidence (independent of the writer)
    with open(os.path.join(REPO, V9D2R3_NUMBERING), encoding='utf-8', newline='') as h:
        numbering = {x['number']: (int(x['start_line']), int(x['end_line'])) for x in csv.DictReader(h)
                     if x['kind'] in ('section', 'subsection', 'table', 'abstract')}
    ms_lines = ms.split('\n')
    s9tex = open(os.path.join(sdir, 's9.tex'), encoding='utf-8').read()
    s7tex = open(os.path.join(sdir, 's7.tex'), encoding='utf-8').read()

    def wip(rows):
        return v9d2r3_wip_evidence(rows, ms_lines, numbering, s9tex, s7tex)
    ev, verdict, wfails = wip(r9)
    counts = {s_: sum(r['paper_status'] == s_ for r in r9) for s_ in V9D2R3_STATUSES}
    supp = [r['no'] for r in r9 if r['paper_status'] == 'supplement_only']
    n_items = sum(1 for x in ev if not x['item'].startswith(('derivation:', 'value ')))
    _ok(not wfails and len(verdict) == 100 and supp == list(V9D2R3_SUPP_ONLY) and sum(counts.values()) == 100,
        f'X10 written_in_paper, all 100 rows: {n_items} printed items each found in main.tex at {V9D2_REV} inside the '
        f'locations of where_in_paper; reported values = the stored value at printed precision; derived rows '
        f'recomputed over the printed precision; supplement-only rows {supp}: empty, not printed in main.tex, in the '
        f'cited supplement table; status counts {counts}; failures {wfails}')
    # G4: the four values of the task, searched in main.tex (token search on the reduced lines and raw substring)
    red = {i: v9d2r3_reduce(ln) for i, ln in enumerate(ms_lines, 1)}
    g4 = {v: {'token_lines': [i for i, s_ in red.items() if re.search(r'(?<![\d.])' + re.escape(v) + r'(?![\d])', s_)],
              'raw_substring_count': ms.replace('\\,', '').count(v)} for v in V9D2R3_NOT_PRINTED}
    _ok(all(not x['token_lines'] and not x['raw_substring_count'] for x in g4.values()),
        f'X10 (G4) not printed in main.tex at {V9D2_REV}: {g4} (token search on every line, comments included, with '
        f'thin spaces, math shifts and ties reduced; and the raw substring count with \\, removed)')
    res['X10_written_in_paper'] = {'status_counts': counts, 'supplement_only': supp, 'failures': wfails,
                                   'items_found': n_items, 'not_printed_search': g4,
                                   'numbering': V9D2R3_NUMBERING,
                                   'numbering_sha256': _sha(open(os.path.join(REPO, V9D2R3_NUMBERING), 'rb').read())}
    # the operand table (task item 3)
    rd = {n: read_csv(mem[n])[1] for n in ('S5_coordination_benchmark_starts.csv',
                                           'S5_coordination_benchmark_networks.csv', V9D2_CENTRAL,
                                           'S9_aging_selected_plan.csv', 'S9_dn_savings_by_network.csv',
                                           'S9_savings_by_period_and_season.csv')}

    def optab(rows):
        return v9d2r3_operand_table(rows, s7r, rd['S5_coordination_benchmark_starts.csv'],
                                    rd['S5_coordination_benchmark_networks.csv'], rd[V9D2_CENTRAL],
                                    rd['S9_aging_selected_plan.csv'], rd['S9_dn_savings_by_network.csv'],
                                    rd['S9_savings_by_period_and_season.csv'])
    ot = optab(r9)
    mism = [x['no'] for x in ot if x['match'] is False]
    notev = [(x['no'], x['reason']) for x in ot if x['match'] is None]
    rel_signed_bad = [x['no'] for x in ot if x.get('relative_signed_match') is False]
    rel_mag_bad = [x['no'] for x in ot if x.get('relative_magnitude_match') is False]
    d19ot = [x for x in ot if x['no'] == 'D19'][0]
    _ok(not mism and d19ot['match'] is True and not rel_mag_bad and rel_signed_bad == list(V9D2R3_REL_CONVENTION) and
        all(r for _n, r in notev),
        f'X10 (G3) operand table, 100 rows: {sum(x["match"] is True for x in ot)} evaluated from the archive = the '
        f'stored difference (sign and value; mismatch {mism}); D19 "{d19ot["expression"]}" = {d19ot["evaluated"]!r}; '
        f'relative_pct: magnitude equal wherever evaluated, signed opposite only in {rel_signed_bad} (the '
        f'"reduction of the operating savings" convention, positive; information, not changed); not machine-evaluable '
        f'{len(notev)}: {notev}')
    res['X10_operand_table'] = {'rows': ot, 'mismatch': mism, 'not_evaluable': notev,
                                'relative_signed_opposite': rel_signed_bad}
    operand_rows = [{'no': x['no'], 'expression': x['expression'], 'quantity': x['quantity'] or '',
                     'evaluated': '' if x['evaluated'] is None else repr(x['evaluated']), 'stored': repr(x['stored']),
                     'match': {True: 'match', False: 'MISMATCH', None: 'not machine-evaluable'}[x['match']],
                     'relative_pct_evaluated': '' if x['evaluated_relative_pct'] is None else
                     repr(x['evaluated_relative_pct']),
                     'relative_pct_stored': '' if x['stored_relative_pct'] is None else repr(x['stored_relative_pct']),
                     'reason': x['reason']} for x in ot]
    # the numbering text (task item 1) and the version-mention inventory (information)
    tex_all = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(os.listdir(sdir))
               if f.endswith('.tex')}

    def numbering_bad(readme, texs):
        bad = []
        if readme.count(V9D2R3_SENTENCE) != 2:
            bad.append(f'README: the sentence {readme.count(V9D2R3_SENTENCE)} times (expected 2: S8 description, no)')
        if sorted(set(ch for ch in readme if ord(ch) > 127)) != ['–'] or readme.count('–') != 2:
            bad.append('README: non-ASCII other than the two en dashes of the sentence')
        for name, txt in [('README.md', readme)] + list(texs.items()) + \
                [(n, b.decode('utf-8')) for n, b in mem.items() if n.endswith('.csv')]:
            bad += [f'{name}: "{w}"' for w in V9D2R3_OLD_WORDING if w in txt]
        return bad
    readme = mem['README.md'].decode('utf-8')
    nb = numbering_bad(readme, tex_all)
    _ok(not nb, f'X10 numbering text: the author\'s sentence twice in the README (S8 file description, column no) with '
                f'the en dash; the README\'s only non-ASCII characters are those two en dashes; the revision-2 wording '
                f'{V9D2R3_OLD_WORDING} absent from the README, every CSV and every .tex of the PDF {nb}; '
                + ('the PDF states the numbering in the S8 text (revision 4: X11)' if rev == 4 else
                   'the PDF has no text describing the D-numbering (information)'))
    inv = []
    for name, txt in [('README.md', readme)] + [(n, b.decode('utf-8')) for n, b in sorted(mem.items())
                                                if n.endswith('.csv')] + sorted(tex_all.items()):
        for i, ln in enumerate(txt.split('\n'), 1):
            for m in V9D2R3_VERSION_RX.finditer(ln):
                inv.append({'file': name, 'line': i, 'match': m.group(0), 'context': ln[max(0, m.start() - 80):
                                                                                       m.end() + 80]})
    res['X10_numbering'] = {'failures': nb, 'version_mentions': inv}

    def controls():
        ctl = []
        rc = copy.deepcopy(r9)
        rc[18]['operands'] = V9D2R3_D19[0]
        s8c = t9['s8.tex'].replace(V9D2R3_D19_S12[1], V9D2R3_D19_S12[0])
        ctl.append({'control': 'X10: D19 operands reverted (CSV and Table S12)',
                    'caught_exactly': [x['no'] for x in optab(rc) if x['match'] is False] == ['D19'] and
                    {(x[0], x[1]) for x in g1(rc)} == declared - {('D19', 'operands')} and
                    s8_2.replace(*V9D2R3_D19_S12) != s8c})
        rc = copy.deepcopy(r9)
        rc[22].update(paper_status='reported', written_in_paper='403.1')
        ctl.append({'control': 'X10: a supplement-only value (D23, 403.1) given reported',
                    'caught_exactly': [k for k, v in wip(rc)[1].items() if v] == ['D23']})
        rc = copy.deepcopy(r9)
        rc[0]['written_in_paper'] = '182.4; positive net saving'
        ctl.append({'control': 'X10: a reported item not in main.tex (D1 "positive net saving", the revision-2 item)',
                    'caught_exactly': [k for k, v in wip(rc)[1].items() if v] == ['D1']})
        rc = copy.deepcopy(r9)
        rc[29]['difference'] = repr(float(rc[29]['difference']) + 1e-6)
        ctl.append({'control': 'X10: a numeric change in one row (D30 difference + 1e-6 EUR)',
                    'caught_exactly': [x[:2] for x in g1(rc) if (x[0], x[1]) not in declared] == [('D30', 'difference')]})
        rd_c = readme.replace(f'| `no` |  | comparison number. {V9D2R3_SENTENCE} |',
                              f'| `no` |  | comparison number, {V9D2R2_ORDER} |')
        ctl.append({'control': 'X10: the revision-2 (v8) numbering wording reinstated in the README column no',
                    'caught_exactly': rd_c != readme and bool(numbering_bad(rd_c, tex_all)) and
                    all(b.startswith('README') for b in numbering_bad(rd_c, tex_all))})
        return ctl
    return {'res': res, 'controls': controls, 'evidence': ev, 'operand_rows': operand_rows}


def main_v9_draft2(args):
    import difflib
    sdir = os.path.join(REPO, args.supplement_dir) if not os.path.isabs(args.supplement_dir) else args.supplement_dir
    odir = args.out_dir or sdir
    rev = args.v9_draft2_rev
    out_json = os.path.join(odir, {3: V9D2R3_RESULT, 4: V9D2R4_RESULT}.get(rev, V9D2_RESULT))
    if os.path.exists(out_json):
        _log(f'refused: {out_json} exists (never overwritten)')
        return 1
    r3_side = [os.path.join(odir, n) for n in ((V9D2R4_EVIDENCE, V9D2R4_OPERANDS) if rev == 4 else
                                               (V9D2R3_EVIDENCE, V9D2R3_OPERANDS))] if rev >= 3 else []
    if any(os.path.exists(x) for x in r3_side):
        _log(f'refused: {r3_side} exist (never overwritten)')
        return 1
    res = {'stage': 'P5.15 S56 W-v9b: supplement v9 draft 2 verifier (zero solves)' if rev == 1 else
           'P5.15 S56 W-v9e: supplement v9 draft 2 (revision 2) verifier (zero solves)' if rev == 2 else
           'P5.15 S56 W-v9g: supplement v9 draft 2 (revision 3) verifier (zero solves)' if rev == 3 else
           'P5.15 S56 W-v9h: supplement v9 draft 2 (revision 4) verifier (zero solves)',
           'supplement_dir': os.path.relpath(sdir, REPO) if sdir.startswith(REPO + os.sep) else sdir, 'rev': rev}
    # ---- X0 identity --------------------------------------------------------------------------------------------------
    rec = json.load(open(os.path.join(sdir, {3: V9D2R3_RECORD, 4: V9D2R4_RECORD}.get(rev, V9D2_RECORD)),
                         encoding='utf-8'))
    zb = open(os.path.join(sdir, rec['zip']['name']), 'rb').read()
    with zipfile.ZipFile(io.BytesIO(zb)) as z:
        infos = z.infolist()
        mem = {i.filename: z.read(i.filename) for i in infos}
        meta_ok = [i.filename for i in infos] == sorted(mem) and all(
            i.date_time == (1980, 1, 1, 0, 0, 0) and i.external_attr == 0o100644 << 16 and
            i.compress_type == zipfile.ZIP_STORED for i in infos)
    sums = dict(reversed(ln.split('  ', 1)) for ln in mem['SHA256SUMS.txt'].decode().splitlines())
    files_bad = [f['name'] for f in rec['files'] if not os.path.isfile(os.path.join(sdir, f['name'])) or
                 _sha(open(os.path.join(sdir, f['name']), 'rb').read()) != f['sha256']]
    _ok(_sha(zb) == rec['zip']['sha256'] and meta_ok and rec['zip']['name'] ==
        f'SRP1_supplement_v9_{ {3: "draft2r3", 4: "draft2r4"}.get(rev, "draft2") }_{_sha(zb)[:8]}.zip' and
        sums == {n: _sha(b) for n, b in mem.items() if n != 'SHA256SUMS.txt'} and
        {m['name']: m['sha256'] for m in rec['members']} == {n: _sha(b) for n, b in mem.items()},
        f'X0 zip {rec["zip"]["name"]} sha256 = record = name; {len(mem)} entries sorted, dated, 0644, stored; '
        f'SHA256SUMS and the record inventory = the entries')
    _ok(not files_bad, f'X0 every file of the record present with its sha256 ({len(rec["files"])} files) {files_bad}')
    v8rec = json.load(open(os.path.join(REPO, V9D1_V8_DIR, 'supplement_v8_record.json'), encoding='utf-8'))
    v8zb = open(os.path.join(REPO, V9D1_V8_DIR, v8rec['zip']['name']), 'rb').read()
    v8pdf = open(os.path.join(REPO, V9D1_V8_DIR, 'supplement.pdf'), 'rb').read()
    d1rec = json.load(open(os.path.join(REPO, V9D1_DIR, V9D1_RECORD), encoding='utf-8'))
    d1zb = open(os.path.join(REPO, V9D1_DIR, d1rec['zip']['name']), 'rb').read()
    pred = rec.get('predecessor', {})
    v9i = rec.get('v9') or {}
    _ok(rec.get('draft') is True and rec.get('n_failed') == 0 and all(c['ok'] for c in rec['checks']) and
        v9i.get('draft') == 2 and v9i.get('stage') == 2 and v9i.get('manuscript_rev') == V9D2_REV and
        rec['manuscript']['overleaf_head_at_assembly'] == V9D2_REV and pred.get('version') == 8 and
        _sha(v8zb) == pred.get('zip_sha256') == V9D1_V8_ZIP_SHA and _sha(v8pdf) == pred.get('pdf_sha256') ==
        V9D1_V8_PDF_SHA and (v9i.get('draft_1') or {}).get('zip_sha256') == d1rec['zip']['sha256'] == _sha(d1zb) and
        rec['guards']['solve_profile_guard'] == {'blocked_exec': 0, 'blocked_solve': 0, 'permitted_exec': 0,
                                                 'permitted_solve': 0},
        f'X0 record: draft {rec.get("draft")}, {rec.get("n_checks")} checks, {rec.get("n_failed")} failed; v9 draft '
        f'{v9i.get("draft")} stage {v9i.get("stage")} at {v9i.get("manuscript_rev")}; predecessor v8 zip '
        f'{pred.get("zip_sha256", "")[:8]} PDF {pred.get("pdf_sha256", "")[:8]} = the committed v8 files; draft 1 zip '
        f'{d1rec["zip"]["sha256"][:8]} = the committed draft 1; generator guards 0 / 0')
    _ok(v9i.get('rev', 1) == rev and (rev == 1 or v9i.get('task') == {2: 'W-v9e', 3: 'W-v9g', 4: 'W-v9h'}[rev]),
        f'X0 revision: the record is revision {v9i.get("rev", 1)}, the verifier checks revision {rev}')
    res['X0'] = {'zip': rec['zip']['name'], 'zip_sha256': _sha(zb), 'pdf_sha256': rec['pdf']['sha256'],
                 'pdf_pages': rec['pdf']['pages'], 'files_bad': files_bad, 'record_checks': rec.get('n_checks'),
                 'predecessor': pred, 'draft_1': v9i.get('draft_1'), 'parts': rec['parts']['dirs']}
    # ---- X1 (F1): CSVs, figures, s9, s1-s4 and supplement.tex ------------------------------------------------------
    with zipfile.ZipFile(io.BytesIO(v8zb)) as z:
        v8mem = {n: z.read(n) for n in z.namelist()}
    with zipfile.ZipFile(io.BytesIO(d1zb)) as z:
        d1mem = {n: z.read(n) for n in z.namelist()}
    csv9 = {n: _sha(b) for n, b in mem.items() if n.endswith('.csv')}
    csv8 = {n: _sha(b) for n, b in v8mem.items() if n.endswith('.csv')}
    differ = sorted(k for k in set(csv9) | set(csv8) if csv9.get(k) != csv8.get(k))
    _ok(differ == [V9D2_CENTRAL, V9D2_S8] and V9D2_CENTRAL not in csv8 and len(csv9) == 33,
        f'X1 (F1) the {len(csv9)} CSVs of the draft-2 archive = v8\'s except {differ} (expected: {V9D2_S8} changed, '
        f'{V9D2_CENTRAL} added)')
    h8, r8, _ = read_csv(v8mem[V9D2_S8])
    h9, r9, w9 = read_csv(mem[V9D2_S8])
    if rev == 4:    # the revision-3 view: v7_no of the committed revision 3 back, the D58-D60 text masked (X11 exact)
        r3rec_ = json.load(open(os.path.join(REPO, V9D2R3_DIR_RECORD), encoding='utf-8'))
        with zipfile.ZipFile(os.path.join(REPO, V9D2R3_DIR, r3rec_['zip']['name'])) as z:
            _h3, _r3, _w3 = read_csv(z.read(V9D2_S8))
        h9, r9, w9 = v9d2r4_rev3_view(h9, r9, w9, {r['no']: r['v7_no'] for r in _r3})
        res['X1_rev3_view'] = {'header_equal_rev3': h9 == _h3, 'rows_equal_rev3': r9 == _r3}
    cell_diff = [(a['no'], c) for a, b in zip(r8, r9) for c in h8 if a[c] != b[c]]
    # revision 3: the declared cells against revision 2 (task items 2 and 3; checked exactly in X10)
    r3_declared = ({(k, 'written_in_paper') for k in V9D2R3_REFRESH + V9D2R3_EXTENSIONS} | {('D19', 'operands')}
                   if rev >= 3 else set())
    with open(os.path.join(REPO, V9D2_LOCMAP if rev == 1 else V9D2R2_LOCMAP), encoding='utf-8', newline='') as h:
        lm = list(csv.DictReader(h))
    a9_ = v9_aux(open(os.path.join(sdir, 'logs', 'supplement.aux'), 'rb').read())
    pzb = open(os.path.join(REPO, V9D2_PROPOSAL), 'rb').read()
    with zipfile.ZipFile(io.BytesIO(pzb)) as z:
        pmem = {n: z.read(n) for n in z.namelist()}
    member_sha = _sha(pmem['S8_location_map.csv'])
    n_loc = sum(a['where_in_paper'] != b['where_in_paper'] for a, b in zip(r8, r9))
    if rev == 1:
        loc_ok = ([x['no'] for x in lm] == [r['no'] for r in r9] and
                  all(x['location_v8'] == a['where_in_paper'] and x['location'] == b['where_in_paper']
                      for x, a, b in zip(lm, r8, r9)) and
                  {x['source_sha256'] for x in lm} == {member_sha} and
                  {x['source'] for x in lm} == {f'{V9D2_PROPOSAL}:S8_location_map.csv'})
        _ok(h8 == h9 and len(r8) == len(r9) == 100 and set(w9) == {len(h9)} and
            {c for _, c in cell_diff} == {'where_in_paper'} and loc_ok and _sha(pzb) == V9D2_PROPOSAL_SHA,
            f'X1 (F1) {V9D2_S8}: same header and 100 rows; only where_in_paper differs ({n_loc} cells); every cell = '
            f'the map {V9D2_LOCMAP} (location_v8 = v8, location = draft 2; source = the proposal member, sha256 '
            f'{member_sha[:8]})')
    else:
        # the map, derived here independently: the audited map + the task's overrides; CSV = the LaTeX cell with every
        # Table~\ref{label} written "Table S<n>", n from THIS draft's .aux (= the declared S13, S9)
        aud_b = open(os.path.join(REPO, V9D2R2_AUDITED), 'rb').read()
        aud = {x['id']: x for x in csv.DictReader(io.StringIO(aud_b.decode('utf-8')))}

        def conv(t):     # the CSV tilde style (Planner ruling, TASKS 93b00e14)
            return re.sub(r'Table~\{\\let\\bfseries\\relax\\ref\{([^}]+)\}\}',
                          lambda m: 'Table~' + a9_[m.group(1)][0], t)
        want_tex = {k: V9D2R2_TEX_OVERRIDES.get(k, aud[k]['audited_tex']) for k in aud}
        map_bad = [x['no'] for x, a, b in zip(lm, r8, r9) if not (
            x['location_v8'] == a['where_in_paper'] == aud[x['no']]['v8_tex'] and
            x['location_audited'] == aud[x['no']]['audited_tex'] and x['location'] == want_tex[x['no']] and
            x['location_csv'] == conv(want_tex[x['no']]) == b['where_in_paper'] and '\\ref' not in b['where_in_paper']
            and b['where_in_paper'] == V9D2R2_CSV_LOC.get(x['no'], b['where_in_paper']) and
            x['source'] == os.path.relpath(os.path.join(REPO, V9D2R2_AUDITED), REPO) and
            x['source_sha256'] == V9D2R2_AUDITED_SHA)]
        ref_nums = {k: a9_.get(k, (None,))[0] for k in V9D2R2_REF_NUMBERS}
        _ok(_sha(aud_b) == V9D2R2_AUDITED_SHA and [x['no'] for x in lm] == [r['no'] for r in r9] and not map_bad and
            ref_nums == V9D2R2_REF_NUMBERS and
            sum(want_tex[k] != aud[k]['audited_tex'] for k in aud) == len(V9D2R2_TEX_OVERRIDES) == 12,
            f'X1 (F1) map {V9D2R2_LOCMAP}: location_v8 = v8 = the audited map\'s v8_tex; location = the audited map '
            f'(sha256 {V9D2R2_AUDITED_SHA[:8]}) except the 12 author rulings (D23-D26, D53-D57, D69-D71); location_csv '
            f'= the draft-2 CSV = location with Table~\\ref written by the .aux of this draft {ref_nums}, in the tilde '
            f'style of the Planner ruling (D23-D26 "Table~S13; Tables~6, C.2", D53-D57 "Supporting data (Table~S9)"); '
            f'bad {map_bad}')
        other = sorted((a['no'], c, a[c], b[c]) for a, b in zip(r8, r9) for c in h8 if a[c] != b[c] and
                       c != 'where_in_paper')
        d71_9 = [b for b in r9 if b['no'] == 'D71'][0]
        d71_8 = [a for a in r8 if a['no'] == 'D71'][0]
        o9, o8 = json.loads(d71_9['other_terms']), json.loads(d71_8['other_terms'])
        other = [x for x in other if (x[0], x[1]) not in r3_declared]
        notes_ok = all(dict((a['no'], (a['note'], b['note'])) for a, b in zip(r8, r9))[k] == v
                       for k, v in V9D2R2_NOTES.items())
        _ok(h8 + (['paper_status'] if rev >= 3 else []) == h9 and len(r8) == len(r9) == 100 and set(w9) == {len(h9)} and
            [(x[0], x[1]) for x in other] == sorted([('D71', 'other_terms'), ('D71', 'written_in_paper')] +
                                                    [(k, 'note') for k in V9D2R2_NOTES]) and notes_ok and
            o9 == V9D2R2_D71_OTHER and all(o9['per_day_eur'][d] == -v for d, v in o8['per_day_eur'].items()) and
            list(o8) == list(o9) == ['per_day_eur'] and
            (d71_8['written_in_paper'], d71_9['written_in_paper']) == V9D2R2_D71_WRITTEN and
            d71_9['difference'] == d71_8['difference'] == repr(max(abs(v) for v in o9['per_day_eur'].values())),
            f'X1 (F1) {V9D2_S8}: same header and 100 rows; where_in_paper differs in {n_loc} cells (the map); besides '
            f'it exactly the two declared D71 cells (author exception 2026-12-19) and the six same-plan notes in the '
            f'strict form (author ruling 2026-12-19; notes = the declared texts: {notes_ok})'
            + (f' (revision 3: the {len(r3_declared)} declared revision-3 cells and the column paper_status '
               f'checked in X10)' if rev >= 3 else '') + (' (revision 4: on the revision-3 view, v7_no and the D58-D60 '
                                                          'text masked back; the deltas checked in X11)'
                                                          if rev == 4 else '') + ': '
            + '; '.join(f'{n} {c}: {u!r} -> {v!r}' for n, c, u, v in other)
            + f'; difference unchanged {d71_9["difference"]} = max |per_day_eur|')
        res['X1_D71_exception'] = {'cells': [list(x) for x in other], 'other_terms_v8': o8, 'other_terms': o9}
    fig9 = {f: _sha(b) for f, b in v9_files(os.path.join(sdir, 'figures')).items()}
    fig8 = {f: _sha(b) for f, b in v9_files(os.path.join(REPO, V9D1_V8_DIR, 'figures')).items()}
    _ok(fig9 == fig8 and len(fig9) == 21, f'X1 (F1) the {len(fig9)} figure files = v8\'s (sha256)')
    same = {f: [_sha(open(os.path.join(sdir, f), 'rb').read()), _sha(open(os.path.join(REPO, src, f), 'rb').read())]
            for f, src in (('s9.tex', V9D1_V8_DIR), ('s1.tex', V9D1_DIR), ('s2.tex', V9D1_DIR), ('s3.tex', V9D1_DIR),
                           ('s4.tex', V9D1_DIR), ('supplement.tex', V9D1_DIR))}
    if rev == 1:
        _ok(all(a == b for a, b in same.values()), f'X1 (F1) s9.tex = v8; s1-s4.tex and supplement.tex = draft 1 '
                                                    f'{[f for f, (a, b) in same.items() if a != b]}')
    else:   # s9.tex: v8's with the one declared edit (the strict same-plan rule), nothing else
        s9_9 = open(os.path.join(sdir, 's9.tex'), encoding='utf-8').read()
        s9_8 = open(os.path.join(REPO, V9D1_V8_DIR, 's9.tex'), encoding='utf-8').read()
        s9_ok = s9_8.count(V9D2R2_S9_EDIT[0]) == 1 and s9_8.replace(*V9D2R2_S9_EDIT) == s9_9 and 'ge R + 3' not in s9_9
        same['s9.tex'].append('v8 with the declared edit' if s9_ok else 'MISMATCH')
        _ok(s9_ok and all(a == b for f, (a, b, *_x) in same.items() if f != 's9.tex'),
            f'X1 (F1) s9.tex = v8\'s with exactly the declared edit (strict same-plan rule: "\\ge R + 3" -> "> R + 3", '
            f'author ruling 2026-12-19) {s9_ok}; s1-s4.tex and supplement.tex = draft 1 '
            f'{[f for f, (a, b, *_x) in same.items() if a != b and f != "s9.tex"]}')
    res['X1_F1'] = {'csv_differ': differ, 's8_cells_changed': n_loc, 's8_columns_changed': sorted({c for _, c in
                                                                                                    cell_diff}),
                    'figures_equal_v8': fig9 == fig8, 'files_equal': same,
                    'location_map': {'path': V9D2_LOCMAP, 'sha256': _sha(open(os.path.join(REPO, V9D2_LOCMAP),
                                                                              'rb').read()),
                                     'source_member_sha256': member_sha}}
    # ---- X2 (F1): the tables of S5-S8 = v8 except captions, the S12 header and the S12 location cells ----------------
    t9 = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in V9D2_FRAGS}
    t8 = {f: open(os.path.join(REPO, V9D1_V8_DIR, f), encoding='utf-8').read() for f in V9D2_FRAGS}
    t9x = dict(t9)     # revision 3: the D19 operand text of Table S12 masked back (checked in X10)
    t9r3 = dict(t9)    # revision 4: the revision-3 view of s8.tex (the revision-4 edits reverted; checked in X11)
    if rev == 4:
        t9r3['s8.tex'] = v9d2r4_s8_rev3_view(t9['s8.tex'])
    if rev >= 3:
        t9x['s8.tex'] = t9r3['s8.tex'].replace(V9D2R3_D19_S12[1], V9D2R3_D19_S12[0])
    tab = {}
    for f in V9D2_FRAGS:
        e9, c9, l9 = v9d2_tables(t9x[f])
        e8, c8, l8 = v9d2_tables(t8[f])
        tab[f] = {'environments': [len(e8), len(e9)], 'bodies_equal': e8 == e9,
                  'captions_changed': sum(a != b for a, b in zip(c8, c9)), 'captions': [len(c8), len(c9)],
                  's12_cells_changed': sum(l8[k] != l9.get(k) for k in l8), 's12_rows': [len(l8), len(l9)],
                  's12_cells_v8_equal_csv': all(l8[r['no']] == r['where_in_paper'] for r in r8) if l8 else None,
                  's12_cells_equal_map': all(l9[x['no']] == x['location'] for x in lm) if l9 else None,
                  'headers': sorted(set(re.findall(r'& (Where in the paper|Related result) \\\\', t9x[f])))}
    _ok(all(v['bodies_equal'] and v['environments'][0] == v['environments'][1] > 0 for v in tab.values()) and
        [tab[f]['environments'][0] for f in V9D2_FRAGS] == [2, 2, 3, 1] and
        tab['s8.tex']['s12_rows'] == [100, 100] and tab['s8.tex']['s12_cells_v8_equal_csv'] and
        tab['s8.tex']['s12_cells_equal_map'] and tab['s8.tex']['headers'] == ['Related result'],
        f'X2 (F1) the 8 table environments of S5-S8 = v8\'s after masking captions, the S12 header and the S12 location '
        f'cells: { {f: [v["bodies_equal"], v["captions_changed"], v["s12_cells_changed"]] for f, v in tab.items()} }; '
        f'S12 cells of v8 = the v8 CSV, of draft 2 = the map; header "Related result"')
    res['X2_tables'] = tab
    # ---- X3: new numbers in the prose, each from its source --------------------------------------------------------
    rows_c, src_sha = v9d2_central_expected()
    _, s5s, _ = read_csv(mem['S5_coordination_benchmark_starts.csv'])
    coord = float(s5s[0]['Q_eur'])
    ind = min((r for r in s5s if r['arrangement'] == 'Independent DSO dispatch'), key=lambda r: float(r['Q_eur']))
    _, h6, _ = read_csv(mem['S6_screening_half_base_prices.csv'])
    _, b6, _ = read_csv(mem['S6_screening_base_prices.csv'])
    _, s7r, _ = read_csv(mem['S7_evaluation_record.csv'])
    _, s8r, _ = read_csv(mem[V9D2_S8])
    sv = {r['no']: r for r in s8r}
    single = [r for r in rows_c if r['scenario_count'] == 1]
    nine = [r for r in rows_c if r['scenario_count'] == 9]
    src = {
        's5.tex': {f'{max(abs(r["diff"]) for r in single):.3f}': 'max |coordinated - centralized|, single realization',
                   f'{nine[0]["e_b"]:.3f}': 'e_b of 2025 winter (calibration record)',
                   f'{nine[1]["e_b"]:.3f}': 'e_b of 2035 summer (calibration record)',
                   str(nine[0]['cycle']): 'terminal cycle, 2025 winter', str(nine[1]['cycle']): 'terminal cycle, 2035 '
                                                                                                 'summer',
                   '2025': 'year', '2035': 'year',
                   f'{(float(ind["Q_eur"]) - coord) / float(ind["Q_eur"]) * 100:.1f}': 'saving relative to independent '
                                                                                      'dispatch (S5 CSV)',
                   f'{(float(ind["Q_eur"]) - coord) / 1e6:.1f}': 'independent - coordinated, million EUR (S5 CSV)'},
        's6.tex': {str(sum(r['stage'] == 'screen' and r['class'] == 'worse' for r in h6)): 'screen rows worse, 0.5x',
                   str(sum(r['class'] == 'candidate' for r in b6)): 'candidates, 1x',
                   str(sum(r['class'] == 'worse' for r in h6)): 'worse, 0.5x'},
        's7.tex': {str(len(s7r)): 'rows of the evaluation record'},
        's8.tex': {'10': 'R = 10 kEUR', '13': 'R + 3 kEUR (the margin of A.5)'}}
    if rev >= 2:    # C6, C7: the increase in % to one decimal; the operating-cost weights (calibration record)
        src['s5.tex'][f'{(float(ind["Q_eur"]) - coord) / coord * 100:.1f}'] = 'independent - coordinated, % of ' \
                                                                                'coordinated (S5 CSV), C6'
        for e in nine:
            w = e['w_b']
            src['s5.tex'][f'{w:.0f}' if w == round(w) else f'{w:.3f}'] = f'w_b of {e["year"]} {e["season"]} ' \
                                                                        f'(calibration record), C7'
        src['s5.tex']['1'] = 'the 1 of (1 + r) in the weight formula w_{y,d} = Y_y D_d (1 + r)^-(y - y_0), C7'
    newnum = {f: sorted({x for x in v9d2_prose_numbers(t9[f]) if x not in set(v9d2_prose_numbers(t8[f])) |
                         set(re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?', t8[f].replace('\\,', '')))}) for f in V9D2_FRAGS}
    _ok(all(sorted(src[f]) == newnum[f] for f in V9D2_FRAGS) and len(s7r) == 73,
        f'X3 every number of the new prose that v8\'s fragment does not contain is computed here from its source: '
        f'{ {f: newnum[f] for f in V9D2_FRAGS} }')
    res['X3_new_prose_numbers'] = {'found': newnum, 'sources': src}
    # ---- X4: S5_centralized_cost_check.csv and Table B.1, recomputed from the records --------------------------------
    hc, rc, wc = read_csv(mem[V9D2_CENTRAL])
    bad = v9d2_central_compare(rc, rows_c, V9D2R2_WEIGHT[0] if rev == 1 else V9D2R2_WEIGHT[1])
    d69, d70, d71 = (float(sv[k]['difference']) for k in ('D69', 'D70', 'D71'))
    _ok(not bad and len(rc) == 6 and set(wc) == {len(hc)} and d69 == nine[0]['e_b'] and d70 == nine[1]['e_b'] and
        d71 == max(abs(r['diff']) for r in single) and
        [f'{d69:.3f}', f'{d70:.3f}', f'{d71:.3f}'] == ['16.709', '114.740', '0.125'],
        f'X4 {V9D2_CENTRAL}: six rows = the records recomputed here (coordinated - centralized; centralized the '
        f'denominator; single realization = -archived diff_eur; nine scenarios: Q_b of the terminal cycle, w_b = '
        f'5 x 91 / 1.02^(y - 2025), e_b = difference x w_b) {bad}; D69 {d69:.3f}, D70 {d70:.3f}, D71 {d71:.3f} (S8 CSV)')
    ms = subprocess.run(['git', '-C', os.path.join(REPO, V8D3_MS_CLONE), 'show', f'{V9D2_REV}:main.tex'],
                        capture_output=True).stdout.decode('utf-8')
    i = ms.index('\\label{tab:central_cost_check}')
    body = ms[ms.rindex('\\begin{table}', 0, i):ms.index('\\end{table}', i)]
    printed = re.findall(r'^\s*(Spring|Summer|Autumn|Winter) (\d{4}) & (.*?) \\\\\s*$', body, re.M)

    def fmt_k(x):
        return f'{x:,.3f}'.replace(',', '\\,')

    def fmt_rel(x):
        m_, e_ = f'{x:+.2e}'.split('e')
        return f'${m_}\\times10^{{{int(e_)}}}$'
    b1 = []
    for (day, year, cells), e in zip(printed, rows_c):
        cl = [x.strip() for x in cells.split('&')]
        want = [fmt_k(e['centralized']), fmt_k(e['coordinated']), f'${e["diff"]:+.3f}$',
                fmt_rel(e['diff'] / e['centralized'])]
        b1.append({'row': f'{day} {year}', 'printed': cl, 'recomputed': want,
                   'equal': sum(a == b for a, b in zip(cl, want)), 'key': (day, int(year)) == (e['season'], e['year'])})
    n_b1 = sum(x['equal'] for x in b1)
    _ok(len(printed) == 6 and n_b1 == 24 and all(x['key'] for x in b1),
        f'X4 Table B.1 of main.tex at {V9D2_REV}: {n_b1} of 24 printed entries = the recomputed rows, rounded as '
        f'printed {[x["row"] for x in b1 if x["equal"] != 4]}')
    if rev >= 2:    # the D71 written_in_paper items, each where it is printed in main.tex at 43f4a56
        i45 = ms.index('Computational Performance and Comparison with Centralized AC-OP')
        s45 = ms[i45:ms.index('\\subsection', i45)]
        hits71 = {'-0.125': V9D2R2_D71_PRINTED['-0.125'][1] in body,
                  'never exceeded 0.13': V9D2R2_D71_PRINTED['never exceeded 0.13'][1] in s45 and
                  ms.count(V9D2R2_D71_PRINTED['never exceeded 0.13'][1]) == 1}
        _ok(all(hits71.values()) and
            [x.strip() for x in V9D2R2_D71_WRITTEN[1].split(';')] == list(V9D2R2_D71_PRINTED),
            f'X4 D71 written_in_paper "{V9D2R2_D71_WRITTEN[1]}": each item printed at its place in main.tex at '
            f'{V9D2_REV} (Table B.1 Spring 2025 difference; Section 4.5 bound) {hits71}')
        res['X4_d71_written'] = hits71
    res['X4_central'] = {'records_sha256': src_sha, 'rows_recomputed': rows_c, 'mismatches': bad,
                         'table_b1': b1, 'main_tex_sha256': _sha(ms.encode('utf-8'))}
    # ---- X5 wording = the proposal; titles -------------------------------------------------------------------------
    prop = {n: pmem[n].decode('utf-8') for n in V9D2_FRAGS}
    titles = {s: re.search(r'\\section\{([^}]*)\}', t9[f]).group(1) for s, f in zip(V9D2_TITLES, V9D2_FRAGS)}
    if rev == 1:
        wdiff = {f: list(difflib.unified_diff(prop[f].splitlines(), t9[f].splitlines(), f'proposal/{f}',
                                              f'v9_draft2/{f}', lineterm='')) for f in V9D2_FRAGS}
        _ok(all(t9[f] == prop[f] for f in V9D2_FRAGS) and all(titles[s] == b for s, (_a, b) in V9D2_TITLES.items()),
            f'X5 wording: s5-s8.tex = the proposal\'s fragments byte for byte (zip sha256 {_sha(pzb)[:8]}); residual '
            f'{ {f: len(d) for f, d in wdiff.items()} }; titles {titles}')
    else:   # the proposal + C4-C8 (the task's texts, each exactly once) + the Table S12 cells of the map
        want, c_n = v9d2r2_apply(prop, V9D2R2_C)
        wl = want['s8.tex'].split('\n')
        locs = {x['no']: x['location'] for x in lm}
        for k, ln in enumerate(wl):
            m = re.match(r'(D\d+) & ', ln)
            if m and ln.endswith(' \\\\'):
                wl[k] = ln[:-3].rpartition(' & ')[0] + ' & ' + locs[m.group(1)] + ' \\\\'
        want['s8.tex'] = '\n'.join(wl)
        if rev >= 3:    # the D19 operand description (task item 3), exactly once
            c_n['D19'] = want['s8.tex'].count(V9D2R3_D19_S12[0])
            want['s8.tex'] = want['s8.tex'].replace(*V9D2R3_D19_S12)
        if rev == 4:    # the D58-D60 comparison text (once on each row) and the numbering sentence (once)
            wl = want['s8.tex'].split('\n')
            for k, ln in enumerate(wl):
                m = re.match(r'(D\d+) & ', ln)
                if m and m.group(1) in V9D2R4_CMP_ROWS:
                    c_n[m.group(1)] = ln.count(V9D2R4_CMP_S12[0])
                    wl[k] = ln.replace(*V9D2R4_CMP_S12)
            want['s8.tex'] = '\n'.join(wl)
            c_n['numbering_sentence'] = want['s8.tex'].count(V9D2R4_INTRO + ' For two plans,')
            want['s8.tex'] = want['s8.tex'].replace(V9D2R4_INTRO + ' For two plans,',
                                                    V9D2R4_INTRO + ' ' + V9D2R4_SENTENCE_TEX + ' For two plans,')
        wdiff = {f: list(difflib.unified_diff(want[f].splitlines(), t9[f].splitlines(), f'proposal+C4-C8+map/{f}',
                                              f'v9_draft2/{f}', lineterm='')) for f in V9D2_FRAGS}
        res['X5_diff_proposal_to_draft2'] = {f: list(difflib.unified_diff(
            prop[f].splitlines(), t9[f].splitlines(), f'proposal/{f}', f'v9_draft2/{f}', lineterm='', n=0))
            for f in V9D2_FRAGS}
        _ok(all(v == 1 for v in c_n.values()) and all(t9[f] == want[f] for f in V9D2_FRAGS) and
            all(titles[s] == b for s, (_a, b) in V9D2_TITLES.items()) and
            not any('\\texttt' in t9[f] for f in V9D2_FRAGS),
            f'X5 wording: s5-s8.tex = the proposal\'s fragments (zip sha256 {_sha(pzb)[:8]}) + C4-C8 '
            + ('+ the D19 operand text ' if rev >= 3 else '') +
            ('+ the D58-D60 comparison texts + the numbering sentence ' if rev == 4 else '') + f'(occurrences '
            f'{c_n}) + the Table S12 cells of the map; residual diff lines '
            f'{ {f: len(d) for f, d in wdiff.items()} }: {[ln for d in wdiff.values() for ln in d][:20]}; titles {titles}')
    pcsv = pmem[V9D2_CENTRAL]
    if rev >= 2:
        pcsv = pcsv.replace(V9D2R2_WEIGHT[0].encode(), V9D2R2_WEIGHT[1].encode())
    _ok(pcsv.replace(b'\r\n', b'\n') == mem[V9D2_CENTRAL] and pmem[V9D2_CENTRAL].count(V9D2R2_WEIGHT[0].encode()) == 1,
        f'X5 {V9D2_CENTRAL} = the proposal\'s prepare.py output with LF line ends' +
        (' and the column discounted_block_weight named operating_cost_weight (C7; values unchanged)' if rev >= 2 else '')
        + ' (information: built from the records, not copied)')
    res['X5_wording'] = {'proposal_zip_sha256': _sha(pzb), 'residual': wdiff, 'titles': titles}
    # ---- X6 README: draft 1's README with exactly the declared edits, plus the new file's row and section --------------
    rd1, rd2 = d1mem['README.md'].decode('utf-8'), mem['README.md'].decode('utf-8')
    rebuilt, edits = rd1, []
    for s, (a, b) in V9D2_TITLES.items():
        for pat in (f'| {s} {a} |', f'Section {s} ({a})'):
            edits.append([pat, rebuilt.count(pat)])
            rebuilt = rebuilt.replace(pat, pat.replace(a, b))
    once = (V9D2_S5_CONV, (f'| `where_in_paper` |  | {V9D2_LOC_DESC[0]} |',
                           f'| `where_in_paper` |  | {V9D2_LOC_DESC[1]} |')) + (V9D2R2_README if rev >= 2 else ()) + \
        (V9D2R3_README if rev >= 3 else ()) + (V9D2R4_README if rev == 4 else ())
    for a, b in once:
        edits.append([a[:60], rebuilt.count(a)])
        rebuilt = rebuilt.replace(a, b)
    lines = rd2.split('\n')
    row = [k for k, ln in enumerate(lines) if ln.startswith('| S5 ') and f'`{V9D2_CENTRAL}`' in ln]
    sec = [k for k, ln in enumerate(lines) if ln == f'### `{V9D2_CENTRAL}`']
    nxt = [k for k, ln in enumerate(lines) if ln.startswith('### ') and sec and k > sec[0]]
    block = lines[sec[0]:nxt[0]] if sec and nxt else []
    stripped = '\n'.join(ln for k, ln in enumerate(lines) if k not in row and not (sec and nxt and
                                                                                   sec[0] <= k < nxt[0]))
    unit_rows = {m.group(1): m.group(2) for ln in block for m in [re.match(r'^\| `([^`]+)` \| ([^|]*) \|', ln)] if m}
    _ok(rebuilt == stripped and all(c == 1 for _, c in edits[-len(once):]) and all(c >= 1 for _, c in edits) and
        len(row) == 1 and '| 6 | 11 | none (data only) |' in lines[row[0]] and
        unit_rows == {(V9D2R2_WEIGHT[1] if rev >= 2 and k == V9D2R2_WEIGHT[0] else k): v.strip()
                      for k, v in V9D2_CENTRAL_UNITS.items()} and list(unit_rows) == hc and
        any('Table B.1' in ln for ln in block),
        f'X6 README.md = draft 1\'s with exactly the declared edits (four section titles, the S5 convention, the '
        f'where_in_paper description' + (', the S8 file and no-column descriptions (numbered as in v8, not in order of '
                                         'first appearance), the S9 pairs class rule in the strict form'
                                         if rev >= 2 else '') +
        (' and the revision-3 edits (the S8 file description with the author\'s numbering sentence and the '
         'paper_status convention, 21 columns, the no and written_in_paper descriptions, the paper_status row)'
         if rev >= 3 else '') +
        (' and the revision-4 edits (the S8 description "or in this supplement", 20 columns, the v7_no row removed, the '
         'relative_pct description)' if rev == 4 else '') +
        f') {edits}, plus one Files row and one column section for {V9D2_CENTRAL} (6 rows, 11 columns, units '
        f'{unit_rows})')
    res['X6_readme'] = {'edits': edits, 'new_block': block, 'readme_diff_draft1_to_draft2': list(
        difflib.unified_diff(rd1.splitlines(), rd2.splitlines(), 'v9_draft1/README.md', 'v9_draft2/README.md',
                             lineterm='', n=0))}
    # ---- X7 numbering (.aux) = v8; compile ----------------------------------------------------------------------------
    a9 = v9_aux(open(os.path.join(sdir, 'logs', 'supplement.aux'), 'rb').read())
    a8 = v9_aux(open(os.path.join(REPO, V9D1_V8_DIR, 'logs', 'supplement.aux'), 'rb').read())
    num_diff = sorted(k for k in set(a9) | set(a8) if (a9.get(k) or (None,))[0] != (a8.get(k) or (None,))[0])
    pages = {k: [a8[k][1], a9[k][1]] for k in sorted(a8) if k in a9 and a8[k][1] != a9[k][1]}
    map9 = [(m['kind'], m['number'], m['label']) for m in rec['map']]
    map8 = [(m['kind'], m['number'], m['label']) for m in v8rec['map']]
    cnt = {k: sum(m[0] == k for m in map9) for k in ('section', 'table', 'figure')}
    _ok(not num_diff and set(a9) == set(a8) and map9 == map8 and cnt == {'section': 9, 'table': 17, 'figure': 21},
        f'X7 numbering: {len(a9)} labels of the .aux, the same labels at the same numbers as v8 {num_diff}; record map = '
        f'v8\'s ({cnt}); labels whose page changed: {len(pages)}')
    c9, c8 = rec['compile'], v8rec['compile']
    _ok(c9['exit_code'] == 0 and not c9['errors'] and not c9['undefined_references'] and not c9['multiply_defined']
        and not c9['warning_lines'] and not c9['overfull_pt'] and not c9['rerun_requested'] and
        c9['tectonic'] == c8['tectonic'] and c9['command'] == c8['command'] and
        c9['SOURCE_DATE_EPOCH'] == c8['SOURCE_DATE_EPOCH'],
        f'X7 compile: {c9["tectonic"]} exit {c9["exit_code"]}; errors {len(c9["errors"])}, undefined '
        f'{c9["undefined_references"]}, multiply defined {c9["multiply_defined"]}, warning lines '
        f'{len(c9["warning_lines"])}, overfull {c9["overfull_pt"]}, underfull {c9["underfull"]} (v8 {c8["underfull"]}); '
        f'pages {rec["pdf"]["pages"]} (v8 {v8rec["pdf"]["pages"]}); tectonic cache '
        f'{c9.get("TECTONIC_CACHE_DIR", "default")}')
    if rev >= 2:
        _ok('TECTONIC_CACHE_DIR' not in c9 and '--only-cached' in c9['command'],
            f'X7 canonical toolchain: no TECTONIC_CACHE_DIR recorded (the canonical cache), --only-cached; '
            f'{rec["pdf"]["pages"]} pages (v8 {v8rec["pdf"]["pages"]}, draft 1 {d1rec["pdf"]["pages"]})')
        _, s9p, _ = read_csv(mem['S9_aging_selected_plan_pairs.csv'])
        bd = v9d2r2_boundaries(r9, s9p, s7r)
        _ok(not bd['same_plan_near_13k'] and len(bd['same_plan']) == 12,
            f'X8 (task 4a) no same-plan comparison within 0.5 kEUR of 13 kEUR (the strict v9 rule and the historical '
            f'>= of v8 change no class): {len(bd["same_plan"])} same-plan differences (S8 rows noted '
            f'"same plan", Table S16 pairs), min |d| {bd["same_plan_min_abs"]:.2f} EUR; within the band '
            f'{bd["same_plan_near_13k"]}')
        _ok(not bd['small_failing'] and bd['small_expected_profile_pairs'] and
            all(x['class'] == 'not significant (indistinguishable)' for x in bd['small_expected_profile_pairs']),
            f'X8 (task 4b, C8) no expected-profile pair with |dF| < 7 kEUR fails a check (V <= R/4, A sum <= R/2, '
            f'limits 5/5): ' + '; '.join(f'{x["no"]} {x["difference"]:.1f} V {x["V"]:.1f} -> {x["class"]}'
                                         for x in bd['small_expected_profile_pairs']))
        res['X8_boundaries'] = bd
        # ---- X9 (W-v9f): the strict same-plan boundary (author ruling 2026-12-19) ---------------------------------------
        pts = [(13000.0, 100.0, True, 'unresolved'), (13000.01, 100.0, True, 'resolved'),
               (12999.99, 100.0, True, 'unresolved'), (7000.0, 100.0, True, 'unresolved'),
               (6999.99, 100.0, True, 'indistinguishable'), (14000.0, 2500.01, True, 'unresolved'),
               (14000.0, 2500.0, True, 'resolved'), (14000.0, 100.0, False, 'unresolved')]
        pts += [(-d, v, lim, c) for d, v, lim, c in pts]
        bnd = [{'d': d, 'V': v, 'limits': lim, 'expected': c, 'v9': v9_rule_strict(d, v, lim),
                'v8_historical': v8_rule_historical(d, v, lim)} for d, v, lim, c in pts]
        _ok(all(x['v9'] == x['expected'] for x in bnd) and
            [x['v8_historical'] for x in bnd if abs(x['d']) == 13000.0] == ['resolved', 'resolved'],
            'X9 boundary points of the v9 rule (resolved iff |d| > 13 kEUR, V <= R/4, limits met): '
            + '; '.join(f'{x["d"]:+.2f} V {x["V"]} lim {x["limits"]} -> {x["v9"]}' for x in bnd)
            + ' (historical v8 >= rule at |d| = 13 kEUR: resolved, the recorded v8 behaviour, not a failure)')
        rr = v9d2r2_rule_rows(r9, s9p, s7r)
        _ok(len(rr['rows']) == 106 and [x['no'] for x in rr['rows'][:100]] == [f'D{i}' for i in range(1, 101)] and
            not rr['rules_differ'] and len(rr['same_plan']) == 12 and not rr['same_plan_class_mismatch'] and
            not any(abs(x['difference']) in (V9D2R2_R + V9D2R2_BAND, V9D2R2_R - V9D2R2_BAND) for x in rr['rows']),
            f'X9 no class change: every S8 row D1-D100 and every Table S16 pair ({len(rr["rows"])}) gets the same class '
            f'under the strict v9 rule as under the historical v8 rule (differ: {rr["rules_differ"]}); the '
            f'{len(rr["same_plan"])} same-plan comparisons: strict class = the class in the draft (mismatch '
            f'{rr["same_plan_class_mismatch"]}); no |d| equals 13 or 7 kEUR')
        res['X9_strict_boundary'] = {'points': bnd, 'same_plan': rr['same_plan'], 'rules_differ': rr['rules_differ'],
                                     'rows_compared': len(rr['rows'])}
        # the provenance of the results part and the record state the strict rule and the v8 order (v8 texts kept only
        # as recorded old values: keys "v8", subtrees strict_same_plan_boundary / d71_exception)
        rpart = (v9i.get('parts') or {}).get('results') or ''
        rprov = json.load(open(os.path.join(REPO, rpart, 'provenance.json'), encoding='utf-8'))

        def _walk(o, pth=''):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k not in ('v8', 'strict_same_plan_boundary', 'd71_exception'):
                        yield from _walk(v, f'{pth}/{k}')
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    yield from _walk(v, f'{pth}/{i}')
            elif isinstance(o, str):
                yield pth, o
        stale = [(pth, s) for o in (rprov, rec) for pth, s in _walk(o) if re.search(
            r'\|difference\| >= R|in order of first appearance', s)]
        pv_bad = []
        prov_want = dict(V9D2R2_PROV_STRICT)
        if rev >= 3:    # the numbering text of revision 3 (the author's sentence)
            prov_want['csv/S8_pairwise_comparisons.csv/columns/no'] = f'comparison number. {V9D2R3_SENTENCE}'
            prov_want['csv/S8_pairwise_comparisons.csv/rows/*/no/formula'] = f'row number. {V9D2R3_SENTENCE}'
        if rev == 4:    # the relative_pct description of revision 4 (author ruling)
            prov_want['csv/S8_pairwise_comparisons.csv/columns/relative_pct'] = V9D2R4_REL_DESC
        for where, want_s in prov_want.items():
            nodes = [rprov]
            for k in where.split('/')[:-1]:
                nodes = [x for n in nodes for x in (n if k == '*' else [n[k]])]
            pv_bad += [where for n in nodes if n.get(where.split('/')[-1]) != want_s]
        r9_notes = {r['no']: r['note'] for r in r9}
        _ok(not stale and not pv_bad and all(r9_notes[k] == v[1] for k, v in V9D2R2_NOTES.items()),
            f'X9 metadata: the results part provenance ({rpart}) states the strict rule and the '
            + ('author\'s numbering sentence' if rev >= 3 else 'v8 order') + f' at the '
            f'{len(prov_want)} declared paths (bad {pv_bad}); no "|difference| >= R" or "in order of first '
            f'appearance" left in the provenance or the record outside the recorded v8 values ({len(stale)}: '
            f'{stale[:3]}); the six S8 notes strict')
        # the aux check: every \ref in Table S12 resolves, in this draft's .aux, to the intended number
        _e, _c, l12 = v9d2_tables(t9['s8.tex'])
        s12_refs = sorted({lb for v in l12.values() for lb in re.findall(r'\\ref\{([^}]+)\}', v)})
        s12_rows = sorted((k for k, v in l12.items() if '\\ref' in v), key=lambda k: int(k[1:]))
        _ok(s12_refs == sorted(V9D2R2_REF_NUMBERS) and all(a9_[lb][0] == n for lb, n in V9D2R2_REF_NUMBERS.items()) and
            s12_rows == sorted(V9D2R2_CSV_LOC, key=lambda k: int(k[1:])) and
            all(l12[k] == V9D2R2_TEX_OVERRIDES[k] for k in s12_rows),
            f'X9 aux: the \\ref of Table S12 ({len(s12_rows)} rows {s12_rows[0]}-{s12_rows[-1]}) resolve in this draft\'s '
            f'.aux to the intended numbers { {lb: a9_[lb][0] for lb in s12_refs} } (expected {V9D2R2_REF_NUMBERS}); '
            f'form {V9D2R2_REF % "label"}')
        res['X9_aux'] = {'labels': {lb: list(a9_[lb]) for lb in s12_refs}, 'rows': s12_rows}
    res['X7'] = {'aux_labels': len(a9), 'number_differences': num_diff, 'page_changes_v8_to_v9': pages,
                 'counts': cnt, 'compile': c9, 'pages': [v8rec['pdf']['pages'], rec['pdf']['pages']]}
    if rev >= 3:
        x10 = v9d2r3_x10(sdir, rec, mem, r9, h9, t9r3, a9, ms, rev=rev)
        res.update(x10['res'])
    if rev == 4:
        x11 = v9d2r4_x11(sdir, rec, mem, t9, a9)
        res.update(x11['res'])
    # ---- negative controls, in memory only --------------------------------------------------------------------------
    ctl = []
    r9b = copy.deepcopy(r9)
    r9b[19]['class'] = 'unresolved' if r9b[19]['class'] != 'unresolved' else 'worse'
    ctl.append({'control': 'X1: the class of D20 altered in the S8 CSV',
                'caught_exactly': sorted({(a['no'], c) for a, b in zip(r8, r9b) for c in h8 if a[c] != b[c]} -
                                         {(a['no'], 'where_in_paper') for a in r8} -
                                         ({('D71', 'other_terms'), ('D71', 'written_in_paper')} |
                                          {(k, 'note') for k in V9D2R2_NOTES} if rev >= 2 else set()) - r3_declared)
                == [('D20', 'class')]})
    bad8 = t9x['s8.tex'].replace('& $-$182.4 &', '& $-$182.5 &', 1)
    ctl.append({'control': 'X2: one Delta cell of Table S12 altered',
                'caught_exactly': bad8 != t9x['s8.tex'] and v9d2_tables(bad8)[0] != v9d2_tables(t8['s8.tex'])[0]})
    bad5 = t9['s5.tex'].replace('16.709~\\euro{}', '16.710~\\euro{}', 1)
    ctl.append({'control': 'X3: D69 in the S5 prose altered by 0.001',
                'caught_exactly': bad5 != t9['s5.tex'] and
                sorted({x for x in v9d2_prose_numbers(bad5) if x not in set(re.findall(
                    r'(?<![\w.])-?\d+(?:\.\d+)?', t8['s5.tex'].replace('\\,', '')))}) != sorted(src['s5.tex'])})
    import math
    for k_row, k_col in ((0, 'centralized_EUR_day'), (4, 'coordinated_EUR_day')):
        rcb = copy.deepcopy(rc)
        x = float(rcb[k_row][k_col])
        rcb[k_row][k_col] = repr(math.nextafter(x, math.inf) if k_row == 0 else x + 1e-6)
        got = v9d2_central_compare(rcb, rows_c, V9D2R2_WEIGHT[0] if rev == 1 else V9D2R2_WEIGHT[1])
        ctl.append({'control': f'X4: {k_col} of row {k_row + 1} moved ' + ('by one ulp' if k_row == 0 else
                                                                            'by 1e-6 EUR/day'),
                    'caught_exactly': [g[:3] for g in got] == [[rc[k_row]['season'], rc[k_row]['year'], k_col]]})
    bad6 = t9['s6.tex'].replace('Investment Screening', 'Investment screening', 1)
    ctl.append({'control': 'X5: one word of s6.tex altered',
                'caught_exactly': [f for f in V9D2_FRAGS if ({**t9, 's6.tex': bad6})[f] != (prop if rev == 1 else
                                                                                           want)[f]] == ['s6.tex']})
    if rev >= 2:
        r9c = copy.deepcopy(r9)
        r9c[70]['difference'] = repr(float(r9c[70]['difference']) + 1e-9)
        ctl.append({'control': 'X1: a third D71 cell (difference) altered beside the two declared ones',
                    'caught_exactly': sorted((a['no'], c) for a, b in zip(r8, r9c) for c in h8 if a[c] != b[c] and
                                             c != 'where_in_paper' and c != 'note' and
                                             (a['no'], c) not in r3_declared) ==
                    [('D71', 'difference'), ('D71', 'other_terms'), ('D71', 'written_in_paper')]})
        bad5c = t9['s5.tex'].replace('The three starts', 'The two warm starts', 1)
        ctl.append({'control': 'X5: correction C5 reverted in s5.tex',
                    'caught_exactly': [f for f in V9D2_FRAGS if ({**t9, 's5.tex': bad5c})[f] != want[f]] == ['s5.tex']})
        bd_c = v9d2r2_boundaries([dict(r, difference=repr(-12800.0)) if r['no'] == 'D96' else r for r in r9], s9p, s7r)
        ctl.append({'control': 'X8: a same-plan difference moved to 12.8 kEUR',
                    'caught_exactly': [x[0] for x in bd_c['same_plan_near_13k']] == ['D96']})
        bd_c = v9d2r2_boundaries([dict(r, V_pair_eur='2600.0') if r['no'] == 'D58' else r for r in r9], s9p, s7r)
        ctl.append({'control': 'X8: V of D58 (|dF| 1.19 kEUR) moved above R/4',
                    'caught_exactly': [x['no'] for x in bd_c['small_failing']] == ['D58']})
        syn = (v9_rule_strict(13000.0, 100.0, True), v8_rule_historical(13000.0, 100.0, True))
        ctl.append({'control': 'X9: a synthetic same-plan row with |d| = 13,000 EUR, V 100, limits met: the strict and '
                               'the historical rule differ (unresolved vs resolved)',
                    'caught_exactly': syn == ('unresolved', 'resolved')})
        rr_c = v9d2r2_rule_rows([dict(r, difference=repr(13000.0)) if r['no'] == 'D96' else r for r in r9], s9p, s7r)
        ctl.append({'control': 'X9: D96 moved to exactly 13,000 EUR: the rules differ on D96 only and its strict class '
                               '(unresolved) no longer matches the recorded class',
                    'caught_exactly': rr_c['rules_differ'] == ['D96'] and rr_c['same_plan_class_mismatch'] == ['D96']})
        n_c = {r['no']: r['note'] for r in r9}
        n_c['D44'] = V9D2R2_NOTES['D44'][0]
        ctl.append({'control': 'X9: the note of D44 reverted to the v8 text (">= R")',
                    'caught_exactly': [k for k, v in V9D2R2_NOTES.items() if n_c[k] != v[1]] == ['D44']})
        bad12 = t9['s8.tex'].replace('\\relax\\ref{tab:supp-record-costs}', '\\relax\\ref{tab:supp-record-terms}', 1)
        _e, _c, l12c = v9d2_tables(bad12)
        ctl.append({'control': 'X9: one Table S12 \\ref pointed at another label (Table S10)',
                    'caught_exactly': sorted({lb for v in l12c.values() for lb in re.findall(r'\\ref\{([^}]+)\}', v)})
                    != sorted(V9D2R2_REF_NUMBERS) and a9_['tab:supp-record-terms'][0] != 'S9'})
        s9c = open(os.path.join(sdir, 's9.tex'), encoding='utf-8').read().replace(*V9D2R2_S9_EDIT[::-1])
        s9_8c = open(os.path.join(REPO, V9D1_V8_DIR, 's9.tex'), encoding='utf-8').read()
        ctl.append({'control': 'X1: s9.tex with the v8 sentence (">=") instead of the strict one',
                    'caught_exactly': s9_8c.replace(*V9D2R2_S9_EDIT) != s9c})
    if rev >= 3:
        ctl += x10['controls']()
    if rev == 4:
        ctl += x11['controls']()
    _ok(all(c['caught_exactly'] for c in ctl), f'negative controls: {[(c["control"], c["caught_exactly"]) for c in ctl]}')
    res['controls'] = ctl
    if rev >= 3:    # the per-row evidence and the operand table, saved beside the result (never overwritten)
        for path, rows_ in zip(r3_side, (x10['evidence'], x10['operand_rows'])):
            with open(path, 'x', encoding='utf-8', newline='') as h:
                w_ = csv.DictWriter(h, fieldnames=list(rows_[0]), lineterminator='\n')
                w_.writeheader()
                w_.writerows(rows_)
            _log(f'wrote {path}')
    # ---- guards -------------------------------------------------------------------------------------------------------
    g_fail = GUARD.verify(0) + A.GUARD.verify(0)
    _ok(not g_fail and not any(PICKLE_COUNTS.values()) and not any(A.PICKLE_COUNTS.values()),
        f'guards: {GUARD.counts} / W180a {A.GUARD.counts}; pickle {PICKLE_COUNTS} / {A.PICKLE_COUNTS}')
    res.update({'guards': {'verifier': dict(GUARD.counts), 'w180a_module': dict(A.GUARD.counts), 'verify_0': g_fail,
                           'pickle': dict(PICKLE_COUNTS)},
                'verifier_sha256': A._sha(os.path.join(MR, 'verify_supplement.py')),
                'git_head': A._git('rev-parse', 'HEAD'), 'failures': list(FAILS), 'verdict_pass': not FAILS})
    os.makedirs(odir, exist_ok=True)
    with open(out_json, 'x', encoding='utf-8') as h:
        h.write(GRIO.dumps(res, indent=1, sort_keys=True) + '\n')
    _log(f'wrote {out_json}')
    _log(f'VERDICT: {"PASS" if not FAILS else "FAIL"} ({len(FAILS)} failures)')
    return 0 if not FAILS else 3


# ======================================================================================================================
#  --v9-draft3 (P5.15 S56 W-v9d): supplement v9 draft 3 (stage 3) against the committed draft 2 revision 4
# ======================================================================================================================
V9D3V_DIR = os.path.join(MR, 'supplement_v9_draft3_43f4a56')
V9D3V_RECORD = 'supplement_v9_draft3_43f4a56_record.json'
V9D3V_RESULT = 'verify_supplement_v9_draft3_result.json'
V9D3V_R4_PREFIX = {'commit': 'e6512a5c', 'zip': '13bf937b', 'pdf': '33459c21', 'record': '9ff2ff41'}
V9D3V_PROPOSAL = os.path.join(MR, 'supplement_v9_proposals', 'JES_S9_proposal.zip')
V9D3V_PROPOSAL_SHA = '6cc52da00d79838712bde68f9cdf5584b5aa7253dbb03038cdbcea3c3c84ec7c'
V9D3V_ADN7 = 'S9_adn7_interaction_2030_summer.csv'
V9D3V_TN = 'S9_tn_generation_2030_summer.csv'
V9D3V_ADN7_SHA = '5eba7918b3150df379e25272228ef7ade6aca18759d7063a45731b0bceb2474f'
V9D3V_FIG5 = os.path.join('data', 'SRP1', 'Results', 'P515S56', 'ms_figures_v5')
V9D3V_WB = {   # tag -> (Table S9 row, workbook, sha256); written here from the evaluation directories of ms_figures_v5
    'no_storage': ('E14', os.path.join('data', 'SRP1', 'Results', 'P515S56', 'pilot_ev_v1', 'launches', 'launch_001',
                                       'evals', '142a02890a1d630f_x0_i1', 'results', 'SRP1_distributed_terminal.xlsx'),
                   'ac4e3b53e7de8ee1f2d9742c16d1d4bce161cafaf9c74589c8a712ee78647fd0'),
    'with_unit': ('E23', os.path.join('data', 'SRP1', 'Results', 'P515S56', 'phase2x_ev_v2', 'launches', 'launch_006',
                                      'evals', '241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x', 'results',
                                      'SRP1_distributed_terminal.xlsx'),
                  '1897bdb731b26bdf33c2af0f3e2dc8edede8450f66f5006ffee5837bb19024c5')}
# the lower output bound of a TN generator in the model: Pmin - EQUALITY_TOLERANCE (p.u.), Pmin = 0, base 100 MVA
V9D3V_BOUND_SRC = (('model_construction_helpers.py', 'return (gen.pmin - EQUALITY_TOLERANCE, gen.pmax + EQUALITY_TOLERANCE)'),
                   ('definitions.py', 'EQUALITY_TOLERANCE = 1e-5'))
V9D3V_BOUND_MW, V9D3V_FLAG_TOL_MW = -1e-5 * 100.0, 1e-4
V9D3V_FRONT_SENTENCE = 'It also compares four fixed investment plans at $0.75\\times$ the base flexibility prices.'
# the three declared s9 edits on the proposal's s9.tex (written here from the order and the author's rulings)
V9D3V_C1 = ('reports the pairwise differences using the criteria of Section~\\ref{sec:supp-pairs}.',
            ' A comparison of the same plan under two settings is resolved when $|\\Delta| > R + 3$~k\\euro{}, '
            '$V \\le R/4$ and the evaluation limits are met.')
V9D3V_C2_OLD = ('\\caption{SoH at installation and at the end of each subsequent planning period. The dash-dotted line '
                'marks the minimum admissible SoH of 0.70.}')
V9D3V_C2_KEEP = ('0.774', '0.893', '1.000', '131.8', '229.5', '323.3', '(E23, E72 and E71)',
                 '(E54 and E73, re-optimized without the credit, and E71 with the constant credit subtracted)',
                 'Table~\\ref{tab:supp-aging-selected}')
V9D3V_L1 = ('\\end{minipage}\\end{figure}\n\n\\clearpage\n\\begingroup', '\\end{minipage}\\end{figure}\n\n\\begingroup')
V9D3V_S9_TITLE = ('Selected plan: operation, savings and aging', 'Operation and Economic Performance of the Selected Plan')
V9D3V_OLD_42 = ('Shared ESS Investment Plan', 'Flexibility Prices and Selected Plan')
V9D3V_42 = 'Shared ESS Investment and Operational Benefits'
V9D3V_GRIDS = (('fig:supp-unit-operation-spring', 'fig:supp-unit-operation-summer', 'fig:supp-unit-operation-autumn',
                'fig:supp-unit-operation-winter'),
               ('fig:supp-displaced-spring', 'fig:supp-displaced-summer', 'fig:supp-displaced-autumn',
                'fig:supp-displaced-winter'))
V9D3V_TABLE_RX = re.compile(r'\\begin\{table\}\[htbp\]\n.*?\\end\{table\}', re.S)
V9D3V_FIG_RX = re.compile(r'\\begin\{figure\}.*?\\end\{figure\}', re.S)
# README facts adapted from the proposal's S9_data_notes.md (each phrase must be in the new file's README block)
V9D3V_NOTES = {V9D3V_ADN7: ('24 one-hour periods', 'period t runs from hour t - 1 to hour t', 'E14 in Table S9',
                            'E23 in Table S9', 'expected profiles', 'base flexibility prices', '300 coordination cycles',
                            'cycling and calendar aging and the terminal credit', 'positive when charging',
                            'DSO side of the interface, positive into the ADN', 'as a positive magnitude',
                            '32 flexible loads', 'opposite order', 'hourly mean'),
               V9D3V_TN: ('24 one-hour periods', 'renewable generators excluded', 'within 0.0001 MW',
                          'lower bound of the model', '-0.001 MW', 'small nonzero values are kept as computed',
                          'E14 in Table S9', 'E23 in Table S9', 'about -0.003 MW', 'within 1e-8 MW')}


def v9d3_wb_tn(path):
    """Independent reader: sheet Generation, 2030 / Summer / TSO / 'Pg, [MW]' / Expected / Conventional; per generator
    the 24 hourly values (header row: the hour columns are the integers 0..23)."""
    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        it = w['Generation'].iter_rows(values_only=True)
        head = list(next(it))
        col = {k: head.index(k) for k in ('Year', 'Day', 'Operator', 'Quantity', 'Market Scenario', 'Type',
                                          'Generator ID')}
        hrs = [head.index(h) for h in range(24)]
        per = {}
        for row in it:
            if (row[col['Year']], row[col['Day']], row[col['Operator']], row[col['Quantity']],
                    row[col['Market Scenario']], row[col['Type']]) == (2030, 'Summer', 'TSO', 'Pg, [MW]', 'Expected',
                                                                       'Conventional'):
                g = int(row[col['Generator ID']])
                if g in per:
                    raise RuntimeError(f'{path}: generator {g} twice')
                per[g] = [float(row[j]) for j in hrs]
        return per
    finally:
        w.close()


def v9d3_ms_structure(ms):
    """main.tex: numbered sections / subsections before \\appendix (comment lines skipped), and the figure environments
    in source order with their labels (static float order)."""
    secs, s, ss, figs, cur = [], 0, 0, [], None
    lines = ms.split('\n')
    for i, ln in enumerate(lines, 1):
        if ln.lstrip().startswith('%'):
            continue
        if ln.startswith('\\appendix'):
            break
        m = re.match(r'\\(sub)?section\{(.*)\}\s*$', ln)
        if m:
            t = re.sub(r'^\\textcolor\{blue\}\{(.*)\}$', r'\1', m.group(2))
            if m.group(1):
                ss += 1
                secs.append([f'{s}.{ss}', t, i])
            else:
                s, ss = s + 1, 0
                secs.append([f'{s}', t, i])
        if re.search(r'\\begin\{figure\*?\}', ln):
            cur = {'line': i, 'labels': []}
        if cur is not None:
            cur['labels'] += re.findall(r'\\label\{([^}]+)\}', ln)
        if cur is not None and re.search(r'\\end\{figure\*?\}', ln):
            figs.append(cur)
            cur = None
    for k, x in enumerate(secs):
        x.append(secs[k + 1][2] - 1 if k + 1 < len(secs) else len(lines))
    return secs, figs


# --v9-draft3 --v9-draft3-rev 2 (P5.15 S56 W-v9j): written here from the author's rulings of 2026-12-19 on draft 3
V9D3R2V_DIR = os.path.join(MR, 'supplement_v9_draft3r2_43f4a56')
V9D3R2V_RECORD = 'supplement_v9_draft3r2_43f4a56_record.json'
V9D3R2V_RESULT = 'verify_supplement_v9_draft3r2_result.json'
V9D3R2V_D3_PREFIX = {'commit': '4c6946b7', 'zip': '072b4cae', 'pdf': '03bccbee', 'record': '7d809644'}
V9D3R2V_C4 = ('On the summer day of 2030, the unit discharges at approximately 1~MW during both 07:00--08:00 and '
              '20:00--21:00 (Section~4.2 of the article).',
              'On the representative summer day of 2030 discussed in Section~4.2 of the article, the unit discharges at '
              'approximately 1~MW during both 07:00--08:00 and 20:00--21:00.')
V9D3R2V_C4_AUTHOR = ('On the representative summer day of 2030 discussed in Section 4.2 of the article, the unit '
                     'discharges at approximately 1 MW during both 07:00\u201308:00 and 20:00\u201321:00.')
V9D3R2V_C5 = (('of the available capacity, which falls', 'of the available energy, which falls'),
              ('90\\,\\% of available capacity.', '90\\,\\% of available energy.'))


def v9d3_s9_fail(t9, prop9):
    """s9.tex = the proposal's s9.tex with exactly the three declared edits (S3-C1, S3-C2, S3-L1), each anchor once."""
    bad, w = [], prop9
    if w.count(V9D3V_C1[0]) != 1:
        bad.append('S3-C1 anchor not once in the proposal')
    w = w.replace(V9D3V_C1[0], V9D3V_C1[0] + V9D3V_C1[1], 1)
    if w.count(V9D3V_C2_OLD) != 1:
        bad.append('S3-C2 anchor not once in the proposal')
    cap = re.search(r'\\caption\{SoH at installation.*?\}\n', t9)
    if not cap or not all(k in cap.group(0) for k in V9D3V_C2_KEEP):
        bad.append(f'S3-C2: the SoH caption lacks {[k for k in V9D3V_C2_KEEP if not cap or k not in cap.group(0)]}')
    else:
        w = w.replace(V9D3V_C2_OLD, cap.group(0)[:-1], 1)
    if w.count(V9D3V_L1[0]) != 1:
        bad.append('S3-L1 anchor not once in the proposal')
    w = w.replace(V9D3V_L1[0], V9D3V_L1[1], 1)
    if w != t9:
        bad.append('s9.tex != the proposal + S3-C1 + S3-C2 + S3-L1')
    if t9.count(V9D3V_C1[1].strip()) != 1:
        bad.append('the same-plan sentence not exactly once')
    return bad


def v9d3r2_s9_fail(t9, t9d3, prop9):
    """Revision 2: s9.tex = draft 3's s9.tex (committed) with exactly S3-C4 and the two S3-C5 replacements; the S3-C4
    sentence once, neither the draft-3 sentence nor its parenthetical, no "available capacity", "available energy"
    twice; and the draft-3 view (the edits undone) passes the draft-3 check against the proposal."""
    bad = []
    if t9.count(V9D3R2V_C4[1]) != 1:
        bad.append('S3-C4: the new sentence not exactly once')
    if V9D3R2V_C4[0] in t9 or '(Section~4.2 of the article)' in t9:
        bad.append('S3-C4: the draft-3 sentence or its parenthetical "(Section~4.2 of the article)" present')
    if 'available capacity' in t9 or t9.count('available energy') != 2:
        bad.append(f'S3-C5: "available capacity" {t9.count("available capacity")}, "available energy" '
                   f'{t9.count("available energy")} (want 0 / 2)')
    view = t9
    for o, n in (V9D3R2V_C4,) + V9D3R2V_C5:
        if view.count(n) != 1:
            bad.append(f'revision-2 edit not once: {n[:40]}')
        view = view.replace(n, o, 1)
    if view != t9d3:
        bad.append('s9.tex != draft 3\'s s9.tex + S3-C4 + S3-C5 (two)')
    return bad + v9d3_s9_fail(view, prop9)


def v9d3_grid_fail(a9):
    """The two grids: each on one page, the second on the next page; numbers S13-S16 and S17-S20."""
    bad = []
    pg = [sorted({a9.get(lb, (None, None))[1] for lb in g}) for g in V9D3V_GRIDS]
    nums = [[a9.get(lb, (None,))[0] for lb in g] for g in V9D3V_GRIDS]
    if any(len(p) != 1 for p in pg) or not all(x[0] and x[0].isdigit() for x in pg):
        bad.append(f'a grid spans pages {pg}')
    elif int(pg[1][0]) != int(pg[0][0]) + 1:
        bad.append(f'grids not on consecutive pages {pg}')
    if nums != [['S13', 'S14', 'S15', 'S16'], ['S17', 'S18', 'S19', 'S20']]:
        bad.append(f'grid numbers {nums}')
    return bad, pg


def v9d3_tn_fail(tn_b, wb, budget):
    """The TN CSV recomputed: d = sum over generators 1-3 of (with - without) from the workbooks (1e-8 MW) and = the
    budget's per-generator sum (1e-12); absolute totals = the workbook sums (1e-9); flags from the workbook outputs
    (within 1e-4 MW of the relaxed bound) = the CSV's = the budget's."""
    bad = []
    h, rows, w = read_csv(tn_b)
    if h != ['year', 'season', 'period', 'd_conventional_TN_MW', 'at_lower_no_storage', 'at_lower_with_unit',
             'conventional_TN_no_storage_MW', 'conventional_TN_with_unit_MW'] or len(rows) != 24 or set(w) != {8}:
        return [f'header / shape {h} {len(rows)}'], {}
    mx = {'d_vs_workbooks': 0.0, 'd_vs_budget': 0.0, 'abs_vs_workbooks': 0.0, 'abs_diff_vs_d': 0.0}
    for t, r in enumerate(rows):
        if (r['year'], r['season'], r['period']) != ('2030', 'Summer', str(t + 1)):
            bad.append(f'row {t + 1} keys')
        tot = {k: sum(wb[k][g][t] for g in (1, 2, 3)) for k in wb}
        dw = sum(wb['with_unit'][g][t] - wb['no_storage'][g][t] for g in (1, 2, 3))
        db = sum(float(budget[t][f'd_tn_gen_{g}_bus{g}_conventional_mw']) for g in (1, 2, 3))
        d = float(r['d_conventional_TN_MW'])
        mx['d_vs_workbooks'] = max(mx['d_vs_workbooks'], abs(d - dw))
        mx['d_vs_budget'] = max(mx['d_vs_budget'], abs(d - db))
        for k in wb:
            mx['abs_vs_workbooks'] = max(mx['abs_vs_workbooks'], abs(float(r[f'conventional_TN_{k}_MW']) - tot[k]))
        mx['abs_diff_vs_d'] = max(mx['abs_diff_vs_d'], abs(float(r['conventional_TN_with_unit_MW']) -
                                                           float(r['conventional_TN_no_storage_MW']) - d))
        for k, col, bcol in (('no_storage', 'at_lower_no_storage', 'x0_tn_conv_gens_at_lower'),
                             ('with_unit', 'at_lower_with_unit', 'plan_tn_conv_gens_at_lower')):
            fl = ','.join(str(g) for g in (1, 2, 3) if abs(wb[k][g][t] - V9D3V_BOUND_MW) <= V9D3V_FLAG_TOL_MW)
            if r[col] != fl or budget[t][bcol] != fl:
                bad.append(f'period {t + 1} {col}: CSV {r[col]!r}, workbook {fl!r}, budget {budget[t][bcol]!r}')
    if mx['d_vs_workbooks'] > 1e-8 or mx['d_vs_budget'] > 1e-12 or mx['abs_vs_workbooks'] > 1e-9 or \
            mx['abs_diff_vs_d'] > 1e-8:
        bad.append(f'values {mx}')
    lo = min(v for k in wb for g in (1, 2, 3) for v in wb[k][g])
    if lo < V9D3V_BOUND_MW - 1e-6:
        bad.append(f'a generator output {lo} below the relaxed bound')
    return bad, mx


def v9d3_adn7_fail(b, ref_b, prop_b, budget, unit_rows):
    """The interaction CSV: bytes = ms_figures_v5 = the proposal member (sha256 5eba7918); d_ columns = with - without;
    = the budget's columns; the ESS power = S9_unit_operation.csv, 2030 summer, hours 1-24 (exact)."""
    bad = []
    if not (b == ref_b == prop_b and _sha(b) == V9D3V_ADN7_SHA):
        bad.append(f'bytes: archive {_sha(b)[:8]}, ms_figures_v5 {_sha(ref_b)[:8]}, proposal {_sha(prop_b)[:8]}')
    h, rows, w = read_csv(b)
    if len(rows) != 24 or set(w) != {13}:
        return bad + [f'shape {len(rows)} {sorted(set(w))}']
    u = {int(r['hour']): float(r['net_power_MW']) for r in unit_rows if r['year'] == '2030' and r['season'] == 'Summer'
         and r['hour'] != '0'}
    for t, r in enumerate(rows):
        f = {k: float(v) for k, v in r.items() if k not in ('year', 'season', 'period')}
        if abs(f['d_adn7_import_MW'] - (f['adn7_import_with_unit_MW'] - f['adn7_import_no_storage_MW'])) > 1e-9 or \
                abs(f['d_up_MW'] - (f['adn7_up_with_unit_MW'] - f['adn7_up_no_storage_MW'])) > 1e-9 or \
                abs(f['d_down_MW'] - (f['adn7_down_with_unit_MW'] - f['adn7_down_no_storage_MW'])) > 1e-9:
            bad.append(f'period {t + 1}: d_ != with - without')
        bt = budget[t]
        if (f['d_adn7_import_MW'], f['d_up_MW'], f['d_down_MW'], f['ess_net_power_n5_MW']) != (
                float(bt['d_import_adn7_dso_mw']), float(bt['d_adn7_up_mw']), float(bt['d_adn7_down_mw']),
                float(bt['d_p_ess_mw'])):
            bad.append(f'period {t + 1}: != the budget')
        if f['ess_net_power_n5_MW'] != u.get(t + 1):
            bad.append(f'period {t + 1}: ESS power != S9_unit_operation.csv')
    return bad


# ---- draft 3 revision 3 = stage 3.5 (P5.15 S56 W-v9k): the 17 comparisons recalculated from the archive ---------------
# Written HERE from the formulas (the README section and the author's proposal S8_calculation_guide.md), independently
# of the writer and of the proposal's code (never imported or executed): every input read from the unpacked archive
# (S7_evaluation_record.csv, S8_pairwise_comparisons.csv, S8_comparison_inputs.csv). The source check (sources hashed
# against provenance.txt of the committed proposal, then an independent extraction) reads the repository separately.
V9D3R3V_DIR = os.path.join(MR, 'supplement_v9_draft3r3_43f4a56')
V9D3R3V_RECORD = 'supplement_v9_draft3r3_43f4a56_record.json'
V9D3R3V_RESULT = 'verify_supplement_v9_draft3r3_result.json'
V9D3R3V_TABLE = 'verify_supplement_v9_draft3r3_reconstruction.csv'
V9D3R3V_R2_PREFIX = {'commit': '8bb86797', 'zip': '072b4cae', 'pdf': '2fb131cd', 'record': '4c44d073'}
V9D3R3V_PROPOSAL = os.path.join(MR, 'supplement_v9_proposals', 'JES_S8_reproducibility_proposal.zip')
V9D3R3V_PROPOSAL_SHA = '77f0f562b67fe327cca1902f25fe07b54af6f8485e3871a1315d5db581676320'
V9D3R3V_CSV = 'S8_comparison_inputs.csv'
V9D3R3V_HEADER = ['evaluation', 'quantity', 'index', 'amount_EUR']
V9D3R3V_IDS = ('D49', 'D50', 'D51', 'D52', 'D62', 'D63', 'D65', 'D66', 'D68', 'D85', 'D86', 'D87', 'D89', 'D90', 'D91',
               'D92', 'D93')     # the 17 comparisons, explicitly
V9D3R3V_SEVEN = ('D49', 'D50', 'D65', 'D66', 'D85', 'D86', 'D87')     # from S7 and the case assumptions only
V9D3R3V_GROUP = {**{d: 'terminal credit' for d in V9D3R3V_SEVEN},
                 **{d: 'reweighted cost' for d in ('D51', 'D52', 'D89', 'D90', 'D91', 'D92', 'D93')},
                 'D62': 'scenario-set components', 'D63': 'scenario-set components', 'D68': 'pilot allowance'}
V9D3R3V_TOL_EUR, V9D3R3V_TOL_PP = 1e-5, 1e-8
V9D3R3V_SRC_ROOT = os.path.join('data', 'SRP1', 'Results', 'P515S56')
V9D3R3V_PILOT_LABELS = (('E14', 'x0_i1'), ('E15', 'x0_i2'), ('E16', 'x0_i3'), ('E17', 'unit_i1'), ('E18', 'unit_i2'),
                        ('E19', 'unit_i3'), ('E20', 'staged_i1'))
V9D3R3V_README_TEXT = (   # the formula statements the README must carry (checked verbatim; the credit table is evaluated)
    'Set L = 5/15 and', '- B = C71, the credit of the selected plan without aging (E71)', '- H = C23 / B,',
    '- M = (B / L) * min(L, H),', '- K = (I24 - I23) / 0.25 * L / 1.02^10,', 'has the residual value 1.25 * K.',
    'E54 and E55 have no terminal credit in their objectives',
    '    F(i, r) = sum over y = 2025, 2030, 2035 of Q(i, y) / (1 + r)^(y - 2025)\n'
    '              + I(i) * (1.02 / (1 + r))^t\n              - C(i) * (1.02 / (1 + r))^15',
    '(t = 0 for E14 and E17, t = 5 for E23)', 'At r = 0.02 this is F_eur of S7_evaluation_record.csv.',
    'at r = 0, 0.05 and 0.08 it gives D93, D51 and D52 for i = E23, and D90, D91 and D92 for i = E17.',
    'D89 is 100 r at the zero of F(E17, r) - F(E14, r), found by bisection on the interval from 0.02 to 0.05.',
    'D62 is flexibility_cost_internal of E66 minus that of E64; D63 is generation_cost of E66 minus that of E64.',
    'let d(n) = P(n, k_star(n)) - P(n, 175)', 'the nine pairs (a, b) with a one of E17 to E19 and b one of E14 to E16, '
    'and the six pairs with a = E20 and b one of E14 to E19, the offset is |d(a) - d(b)|. D68 is twice the largest of '
    'these 15 offsets',
    'D65 keeps the operating schedule obtained under convention (i): the formula gives this fixed-dispatch value only, '
    'not the other end of the range of D65',
    'The conventions are those of Table C.3 of the paper: (i) remaining-life fraction times SoH headroom (the credit in '
    'the objective), (ii) the smaller of the two fractions, (iii) remaining-life fraction only, (iv) (i) plus the '
    'converter residual value, (v) (iii) plus the converter residual value.',
    'They recalculate the difference only, not its resolution terms or its class.')
V9D3R3V_README_ABSENT = ('Optional calculation check', 'reproduce', 'python', 'Python')
# the article at 43f4a56 (read only): the facts the README's case assumptions rest on (text, expected count)
V9D3R3V_MS_FACTS = (
    ('calendar lifetime of 15~years', 'calendar lifetime 15 years'),
    ('runs from the beginning of 2025 to the beginning of 2040 and comprises three five-year periods represented by '
     '2025, 2030 and 2035', 'horizon 2025-2040, periods 2025 / 2030 / 2035'),
    ('A discount rate of 2\\% per year is adopted', 'discount rate 2 %'),
    ('\\frac{\\omega_c}{(1+r)^{y^{\\text{Inv}}-y_0}}', 'investment discounted from the installation year (eq. '
                                                        'investment_cost_generic)'),
    ('c^{\\text{Inv,S}}_{y^{\\text{Inv}},c}\n            S^{\\text{Inv}}_{e,y^{\\text{Inv}}}',
     'converter cost linear in the rating (eq. investment_cost_generic)'),
    ('(1+r)^{y^\\text{End}-y_0}', 'terminal credit discounted from the end of the horizon (eq. salvage_credit)'),
    ('y^\\text{Inv}\n            +T^\\text{Cal}_{e,y^\\text{Inv}}\n            -y^\\text{End}',
     'remaining calendar life y_Inv + T_Cal - y_End (eq. salvage_remaining_life)'))
V9D3R3V_MS_CONVENTIONS = ('(i) Remaining-life fraction $\\times$ SoH headroom', '(ii) Smaller of the two fractions',
                          '(iii) Remaining-life fraction only', '(iv) (i) plus converter residual value',
                          '(v) (iii) plus converter residual value', 'No terminal credit')
V9D3R3V_CODE_FACTS = (   # production lines (counted once each) behind the same assumptions
    ('shared_energy_storage_data.py',
     'annualization = 1 / ((1 + shared_ess_data.discount_factor) ** (int(year) - int(years[0])))', 2),
    ('shared_energy_storage_data.py', 'terminal_years = sum(float(num_years) for num_years in shared_ess_data.years.values())', 1),
    ('shared_energy_storage_data.py', 'return 1.00 / ((1.00 + shared_ess_data.discount_factor) ** terminal_years)', 1),
    ('shared_energy_storage_data.py', 'age_at_terminal = sum(float(value) for value in represented_years[investment_year_idx:])', 1),
    ('shared_energy_storage_data.py', 'remaining_life = max(float(shared_energy_storage.t_cal) - age_at_terminal, 0.00)', 1),
    ('shared_resources_planning.py', 'return float(network_data.years[year]) * float(network_data.days[day]) * annualization', 1))


def v9d3r3_inputs(b, s7):
    """S8_comparison_inputs.csv: header, LF, 27 unique keys = exactly the required set (k_star from S7), amounts at
    full precision. Returns ({(evaluation, quantity, index): float} or None, failures)."""
    fails = []
    if b'\r' in b or not b.endswith(b'\n'):
        fails.append('line endings: not LF-only')
    rows = list(csv.reader(io.StringIO(b.decode('utf-8'))))
    if not rows or rows[0] != V9D3R3V_HEADER:
        return None, fails + [f'header {rows[0] if rows else None} != {V9D3R3V_HEADER}']
    body = rows[1:]
    keys = [tuple(r[:3]) for r in body]
    want = {('E64', q, 'horizon') for q in ('flexibility_cost_internal', 'generation_cost')} | \
        {('E66', q, 'horizon') for q in ('flexibility_cost_internal', 'generation_cost')} | \
        {(e, 'operating_cost_undiscounted', y) for e in ('E14', 'E17', 'E23') for y in ('2025', '2030', '2035')} | \
        {(e, 'pilot_planning_cost', k) for e, _l in V9D3R3V_PILOT_LABELS for k in (s7[e]['k_star'], '175')}
    if len(body) != 27:
        fails.append(f'{len(body)} rows, not 27')
    if any(len(r) != 4 for r in body):
        fails.append('a row without four fields')
    if len(set(keys)) != len(keys):
        fails.append(f'duplicate keys {sorted(k for k in set(keys) if keys.count(k) > 1)}')
    if set(keys) != want:
        fails.append(f'keys: missing {sorted(want - set(keys))}; unexpected {sorted(set(keys) - want)}')
    bad = [r for r in body if len(r) == 4 and (not re.fullmatch(r'-?\d+(?:\.\d+)?(?:e-?\d+)?', r[3]) or
                                               repr(float(r[3])) != r[3])]
    if bad:
        fails.append(f'amounts not at full precision (shortest repr): {bad[:3]}')
    if fails:
        return None, fails
    return {tuple(r[:3]): float(r[3]) for r in body}, []


def v9d3r3_expr(expr, sym):
    """Evaluate a README credit expression: terms 'SYMBOL' or 'NUMBER * SYMBOL' joined by ' + ' / ' - '; a trailing
    parenthesised remark is ignored. No eval."""
    e = re.sub(r'\s*\([^()]*\)\s*$', '', expr.strip())
    toks = re.split(r' ([+-]) ', e)
    total, sign = 0.0, 1.0
    for i, tk in enumerate(toks):
        if i % 2 == 1:
            sign = 1.0 if tk == '+' else -1.0
            continue
        m = re.fullmatch(r'(?:(\d+(?:\.\d+)?) \* )?([A-Z]\d*)', tk)
        if not m or m.group(2) not in sym:
            raise ValueError(f'term {tk!r} of {expr!r}')
        total += sign * (float(m.group(1)) if m.group(1) else 1.0) * sym[m.group(2)]
    return total


def v9d3r3_symbols(s7):
    """F, I, C of every S7 row and L, B, H, M, K of the credit formulas (the README's notation)."""
    def g(e, k):
        return float(s7[e][k]) if s7[e][k] != '' else 0.0
    sym = {}
    for e in s7:
        n = e[1:]
        sym['F' + n], sym['I' + n], sym['C' + n] = g(e, 'F_eur'), g(e, 'I_eur'), g(e, 'C_salvage_eur')
    L = 5 / 15
    B = sym['C71']
    H = sym['C23'] / B
    sym.update(L=L, B=B, H=H, M=(B / L) * min(L, H), K=(sym['I24'] - sym['I23']) / 0.25 * L / 1.02 ** 10)
    return sym


def v9d3r3_reconstruct(s7, s8, X, ids):
    """The 17 differences, independently, from the archive. s7 / s8: rows keyed by row / no; X: the inputs (None when
    the file is absent); ids: the comparisons to check. With the inputs file present, anything but all 17 IDs is refused;
    without it only the seven credit rows can be checked. Returns (rows, f2, failures)."""
    if X is not None and tuple(sorted(ids)) != tuple(sorted(V9D3R3V_IDS)):
        return [], [], [f'refused: {V9D3R3V_CSV} is present; all 17 comparisons {list(V9D3R3V_IDS)} must be checked, '
                        f'not {len(ids)} ({sorted(ids)})']
    if X is None and tuple(sorted(ids)) != tuple(sorted(V9D3R3V_SEVEN)):
        return [], [], [f'refused: without {V9D3R3V_CSV} only the seven credit rows can be checked']
    fails = []
    sym = v9d3r3_symbols(s7)
    pre = {'E23 / E54 / E71 plan': [s7[e]['plan'] for e in ('E23', 'E54', 'E71')],
           'E24 / E55 plan': [s7[e]['plan'] for e in ('E24', 'E55')]}
    if not (len(set(pre['E23 / E54 / E71 plan'])) == 1 == len(set(pre['E24 / E55 plan'])) and
            pre['E23 / E54 / E71 plan'][0] == '1 MVA/4 MWh at node 5 in 2030' and
            pre['E24 / E55 plan'][0] == '1.25 MVA/4 MWh at node 5 in 2030' and
            sym['I23'] == sym['I54'] == sym['I71'] and sym['I24'] == sym['I55'] and
            s7['E54']['C_salvage_eur'] == s7['E55']['C_salvage_eur'] == '' and s7['E71']['aging'].startswith('No aging')):
        fails.append(f'credit preconditions (plans, investment, no credit in E54 / E55, E71 without aging) {pre}')
    F, C = (lambda n: sym[f'F{n}']), (lambda n: sym[f'C{n}'])
    v = {'D49': F(23) - sym['K'] - F(14), 'D50': F(54) - sym['B'] - sym['K'] - F(14),
         'D65': F(23) + C(23) - sym['M'] - F(14), 'D66': F(54) - sym['B'] - F(14),
         'D85': F(24) - F(23) - 0.25 * sym['K'], 'D86': F(55) - F(54) - 0.25 * sym['K'], 'D87': F(55) - F(54)}
    f2 = []
    if X is not None:
        v['D62'] = X[('E66', 'flexibility_cost_internal', 'horizon')] - X[('E64', 'flexibility_cost_internal', 'horizon')]
        v['D63'] = X[('E66', 'generation_cost', 'horizon')] - X[('E64', 'generation_cost', 'horizon')]
        t_inst = {14: 0, 17: 0, 23: 5}

        def Fr(n, r):
            q = sum(X[(f'E{n}', 'operating_cost_undiscounted', str(y))] / (1.0 + r) ** (y - 2025)
                    for y in (2025, 2030, 2035))
            return q + sym[f'I{n}'] * (1.02 / (1.0 + r)) ** t_inst[n] - sym[f'C{n}'] * (1.02 / (1.0 + r)) ** 15
        for n in (14, 17, 23):
            f2.append({'row': f'E{n}', 'F_at_2pct': Fr(n, 0.02), 'S7_F': F(n), 'abs_error': abs(Fr(n, 0.02) - F(n))})
            if abs(Fr(n, 0.02) - F(n)) > V9D3R3V_TOL_EUR:
                fails.append(f'F(E{n}, 2 %) = {Fr(n, 0.02)!r} != S7 F {F(n)!r}')
        for n, ids_ in ((23, ('D93', 'D51', 'D52')), (17, ('D90', 'D91', 'D92'))):
            for r, d in zip((0.0, 0.05, 0.08), ids_):
                v[d] = Fr(n, r) - Fr(14, r)
        g = lambda r: Fr(17, r) - Fr(14, r)  # noqa: E731
        lo, hi = 0.02, 0.05
        if not (g(lo) < 0.0 < g(hi)):
            fails.append(f'D89: no sign change on [0.02, 0.05]: {g(lo)!r}, {g(hi)!r}')
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if g(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        v['D89'] = 100.0 * 0.5 * (lo + hi)
        d = {e: X[(e, 'pilot_planning_cost', s7[e]['k_star'])] - X[(e, 'pilot_planning_cost', '175')]
             for e, _l in V9D3R3V_PILOT_LABELS}
        pairs = [(f'E{a}', f'E{b}') for a in (17, 18, 19) for b in (14, 15, 16)] + [('E20', f'E{b}') for b in range(14, 20)]
        offs = {f'{a} - {b}': abs(d[a] - d[b]) for a, b in pairs}
        v['D68'] = 2.0 * max(offs.values())
        mx = json.loads(s8['D68']['other_terms'] or '{}').get('max_pair_offset_eur')
        if len(pairs) != 15 or mx is None or abs(max(offs.values()) - mx) > V9D3R3V_TOL_EUR:
            fails.append(f'D68: {len(pairs)} pairs; largest offset {max(offs.values())!r} vs other_terms {mx!r}')
    rows = []
    for no in ids:
        unit = s8[no]['difference_unit']
        tol = V9D3R3V_TOL_PP if no == 'D89' else V9D3R3V_TOL_EUR
        arch = float(s8[no]['difference'])
        err = abs(v[no] - arch)
        ok = err <= tol and unit == ('%' if no == 'D89' else 'EUR')
        rows.append({'no': no, 'group': V9D3R3V_GROUP[no], 'unit': unit, 'reconstructed': v[no], 'archived': arch,
                     'abs_error': err, 'tolerance': tol, 'ok': ok})
        if not ok:
            fails.append(f'{no}: reconstructed {v[no]!r} vs archived {arch!r} ({unit}), |error| {err!r} > {tol}')
    if [r['no'] for r in rows] != list(ids):
        fails.append('the reconstructed IDs differ from the requested IDs')
    return rows, f2, fails


def v9d3r3_readme_fail(readme, s7, s8):
    """The README section of S8_comparison_inputs.csv: the Files row, one file block, the verbatim formula statements,
    the credit table evaluated term by term against the archive, no calculation-check script."""
    bad = []
    row = re.findall(rf'^\| S8 [^|]+ \| `{re.escape(V9D3R3V_CSV)}` \| 27 \| 4 \| none \(data only\) \|$', readme, re.M)
    blk = re.findall(rf'^### `{re.escape(V9D3R3V_CSV)}`\n.*?(?=^### |\Z)', readme, re.M | re.S)
    if len(row) != 1 or len(blk) != 1:
        return [f'Files row x{len(row)}, file block x{len(blk)}']
    b = blk[0]
    cols = re.findall(r'^\| `([^`]+)` \|', b.split('\nQuantities of the column quantity')[0], re.M)
    if cols != V9D3R3V_HEADER:
        bad.append(f'column table {cols}')
    bad += [f'missing statement: {t[:70]!r}' for t in V9D3R3V_README_TEXT if b.count(t) != 1]
    bad += [f'present: {t!r}' for t in V9D3R3V_README_ABSENT if t in readme]
    sym = v9d3r3_symbols(s7)
    tab = re.findall(r'^\| (D\d+) \| \((i{1,3}|iv|v)\) \| ([^|]+) \|$', b, re.M)
    conv = {'D49': 'iv', 'D50': 'v', 'D65': 'ii', 'D66': 'iii', 'D85': 'iv', 'D86': 'v', 'D87': 'iii'}
    if sorted(x[0] for x in tab) != sorted(V9D3R3V_SEVEN) or any(conv[x[0]] != x[1] for x in tab):
        bad.append(f'credit table rows {[(x[0], x[1]) for x in tab]}')
    for no, _c, ex in tab:
        try:
            val = v9d3r3_expr(ex, sym)
        except ValueError as exc:
            bad.append(f'{no}: expression not evaluable: {exc}')
            continue
        if abs(val - float(s8[no]['difference'])) > V9D3R3V_TOL_EUR:
            bad.append(f'{no}: the README formula "{ex.strip()}" gives {val!r}, archived {s8[no]["difference"]}')
    if 'paper' in b.replace('Table C.3 of the paper', ''):
        bad.append('attributes something to the paper beyond the Table C.3 conventions')
    return bad


def v9d3r3_sources(raw, expected, s7):
    """Source check: each source hashed against provenance.txt BEFORE parsing; then an independent extraction of the 27
    values (pilot values also from the per-cycle records of each run's evaluation directory, located by its label).
    raw: {relative path: bytes}. Returns ({key: float} or None, evidence, failures)."""
    ev, fails = {'sha256': {}}, []
    for rel in sorted(expected):
        h = _sha(raw[rel]) if rel in raw else None
        ev['sha256'][rel] = {'sha256': h, 'provenance_txt': expected[rel], 'equal': h == expected[rel]}
        if h != expected[rel]:
            fails.append(f'{rel}: sha256 {h} != provenance.txt {expected[rel]}')
    if fails:
        return None, ev, fails
    jl = {rel: json.loads(raw[rel].decode('utf-8')) for rel in raw}
    sp = jl['sp2x_v1/compare_n7_three_run/sp_compare.json']['levels']['SP']
    dr = jl['discount_repricing_v1/discount_repricing.json']['result']['undiscounted_inputs']
    pl = jl['pilot_ev_v1_result_r2/pilot_result.json']
    X = {}
    for e, lab in (('E64', 'x0'), ('E66', 'n5_y2030_p1_e4')):
        if sp[lab]['F'] != float(s7[e]['F_eur']):
            fails.append(f'sp_compare {lab}: F != S7 F of {e}')
        for q in ('flexibility_cost_internal', 'generation_cost'):
            X[(e, q, 'horizon')] = sp[lab]['components'][q]
    for e, lab in (('E14', 'x0'), ('E17', 'unit'), ('E23', 'n5')):
        for y in ('2025', '2030', '2035'):
            X[(e, 'operating_cost_undiscounted', y)] = dr[lab]['gross_undiscounted_per_year'][y]
    ev['per_cycle'] = {}
    for e, lab in V9D3R3V_PILOT_LABELS:
        r = pl['runs'][lab]
        if str(r['c_star']) != s7[e]['k_star']:
            fails.append(f'pilot {lab}: c_star {r["c_star"]} != S7 k_star of {e} {s7[e]["k_star"]}')
        X[(e, 'pilot_planning_cost', str(r['c_star']))] = r['F_exit']
        X[(e, 'pilot_planning_cost', '175')] = r['F_set']
        base = os.path.join(REPO, V9D3R3V_SRC_ROOT, 'pilot_ev_v1', 'launches')
        dirs = sorted(os.path.join(base, la, 'evals', d) for la in sorted(os.listdir(base))
                      if os.path.isdir(os.path.join(base, la, 'evals'))
                      for d in os.listdir(os.path.join(base, la, 'evals')) if d.endswith('_' + lab))
        if len(dirs) != 1:
            fails.append(f'pilot {lab}: {len(dirs)} evaluation directories')
            continue
        pcb = open(os.path.join(dirs[0], 'per_cycle_record.jsonl'), 'rb').read()
        cbb = open(os.path.join(dirs[0], 's56_cost_breakdown.json'), 'rb').read()
        inv = json.loads(cbb.decode('utf-8'))['investment_cost_eur']
        fk = {c['cycle']: inv + c['gross_operational_cost'] - c['terminal_salvage_value']
              for c in (json.loads(x) for x in pcb.decode('utf-8').splitlines() if x.strip())}
        d_ = {'c_star': fk.get(r['c_star']) == r['F_exit'], '175': fk.get(175) == r['F_set'],
              '300_vs_S7_F': fk.get(300) == float(s7[e]['F_eur'])}
        ev['per_cycle'][lab] = {'row': e, 'dir': os.path.relpath(dirs[0], REPO), 'per_cycle_sha256': _sha(pcb),
                                'cost_breakdown_sha256': _sha(cbb), 'equal': d_}
        if not all(d_.values()):
            fails.append(f'pilot {lab}: per-cycle F differs {d_}')
    return X, ev, fails


def main_v9_draft3(args):
    import difflib
    rev = args.v9_draft3_rev
    sdir = os.path.join(REPO, args.supplement_dir) if not os.path.isabs(args.supplement_dir) else args.supplement_dir
    odir = args.out_dir or sdir
    out_json = os.path.join(odir, {1: V9D3V_RESULT, 2: V9D3R2V_RESULT, 3: V9D3R3V_RESULT}[rev])
    if os.path.exists(out_json):
        _log(f'refused: {out_json} exists (never overwritten)')
        return 1
    res = {'stage': 'P5.15 S56 W-v9d: supplement v9 draft 3 (stage 3) verifier (zero solves)',
           'supplement_dir': os.path.relpath(sdir, REPO) if sdir.startswith(REPO + os.sep) else sdir}
    if rev == 2:
        res['stage'] = ('P5.15 S56 W-v9j: supplement v9 draft 3 revision 2 (stage 3) verifier: Y0-Y10 and Z1-Z5 against '
                        'the committed draft 3 (zero solves)')
    if rev == 3:
        res['stage'] = ('P5.15 S56 W-v9k: supplement v9 draft 3 revision 3 (stage 3.5) verifier: Y0-Y10 and R1-R10 '
                        'against the committed revision 2; the 17 comparisons recalculated here from the archive, the 83 '
                        'operand checks re-run: 100 of 100 (zero solves)')
    # ---- Y0 identity and the predecessor revision ---------------------------------------------------------------------
    rec_b = open(os.path.join(sdir, {1: V9D3V_RECORD, 2: V9D3R2V_RECORD, 3: V9D3R3V_RECORD}[rev]), 'rb').read()
    rec = json.loads(rec_b)
    zb = open(os.path.join(sdir, rec['zip']['name']), 'rb').read()
    with zipfile.ZipFile(io.BytesIO(zb)) as z:
        infos = z.infolist()
        mem = {i.filename: z.read(i.filename) for i in infos}
        meta_ok = [i.filename for i in infos] == sorted(mem) and all(
            i.date_time == (1980, 1, 1, 0, 0, 0) and i.external_attr == 0o100644 << 16 and
            i.compress_type == zipfile.ZIP_STORED for i in infos)
    sums = dict(reversed(ln.split('  ', 1)) for ln in mem['SHA256SUMS.txt'].decode().splitlines())
    files_bad = [f['name'] for f in rec['files'] if not os.path.isfile(os.path.join(sdir, f['name'])) or
                 _sha(open(os.path.join(sdir, f['name']), 'rb').read()) != f['sha256']]
    _ok(_sha(zb) == rec['zip']['sha256'] and meta_ok and
        rec['zip']['name'] == f'SRP1_supplement_v9_draft3{ {1: "", 2: "r2", 3: "r3"}[rev]}_{_sha(zb)[:8]}.zip' and
        sums == {n: _sha(b) for n, b in mem.items() if n != 'SHA256SUMS.txt'} and
        {m['name']: m['sha256'] for m in rec['members']} == {n: _sha(b) for n, b in mem.items()} and not files_bad,
        f'Y0 zip {rec["zip"]["name"]} sha256 = record = name; {len(mem)} entries sorted, dated, 0644, stored; '
        f'SHA256SUMS and the record inventory = the entries; every file of the record present with its sha256 '
        f'({len(rec["files"])} files) {files_bad}')
    v9i = rec.get('v9') or {}
    pr = v9i.get('predecessor_revision') or {}
    if rev == 3:    # revision 2 (committed, the approved baseline) is the predecessor revision; draft 3 in v9.draft_3_rev1
        r2dir = os.path.join(REPO, V9D3R2V_DIR)
        r2rec_b = open(os.path.join(r2dir, V9D3R2V_RECORD), 'rb').read()
        r2rec = json.loads(r2rec_b)
        r2zb = open(os.path.join(r2dir, r2rec['zip']['name']), 'rb').read()
        r2pdf = open(os.path.join(r2dir, r2rec['pdf']['name']), 'rb').read()
        r2dirty = subprocess.run(['git', 'status', '--porcelain', '--', V9D3R2V_DIR], capture_output=True, text=True,
                                 cwd=REPO).stdout.strip()
        r2commit = subprocess.run(['git', 'log', '-1', '--format=%H', '--', V9D3R2V_DIR], capture_output=True,
                                  text=True, cwd=REPO).stdout.strip()
        _ok(_sha(r2zb) == r2rec['zip']['sha256'] == pr.get('zip_sha256') and
            _sha(r2pdf) == r2rec['pdf']['sha256'] == pr.get('pdf_sha256') and _sha(r2rec_b) == pr.get('record_sha256')
            and r2commit == pr.get('commit') and not r2dirty and (pr.get('draft'), pr.get('rev')) == (3, 2) and
            ((r2rec.get('v9') or {}).get('task'), (r2rec.get('v9') or {}).get('rev')) == ('W-v9j', 2) and
            r2commit.startswith(V9D3R3V_R2_PREFIX['commit']) and _sha(r2zb).startswith(V9D3R3V_R2_PREFIX['zip']) and
            _sha(r2pdf).startswith(V9D3R3V_R2_PREFIX['pdf']) and _sha(r2rec_b).startswith(V9D3R3V_R2_PREFIX['record']),
            f'Y0 (rev 3) predecessor revision = the committed revision 2 ({V9D3R2V_DIR}, clean {not r2dirty}, commit '
            f'{r2commit[:8]}): zip {_sha(r2zb)[:8]}, PDF {_sha(r2pdf)[:8]}, record {_sha(r2rec_b)[:8]} = '
            f'v9.predecessor_revision of this record')
        res['Y0_rev3_predecessor_revision'] = pr
        pr = v9i.get('draft_3_rev1') or {}
    if rev >= 2:    # draft 3 (committed) is the predecessor revision (rev 2) / v9.draft_3_rev1 (rev 3); draft 2 rev 4
        d3dir = os.path.join(REPO, V9D3V_DIR)
        d3rec_b = open(os.path.join(d3dir, V9D3V_RECORD), 'rb').read()
        d3rec = json.loads(d3rec_b)
        d3zb = open(os.path.join(d3dir, d3rec['zip']['name']), 'rb').read()
        d3pdf = open(os.path.join(d3dir, d3rec['pdf']['name']), 'rb').read()
        d3dirty = subprocess.run(['git', 'status', '--porcelain', '--', V9D3V_DIR], capture_output=True, text=True,
                                 cwd=REPO).stdout.strip()
        d3commit = subprocess.run(['git', 'log', '-1', '--format=%H', '--', V9D3V_DIR], capture_output=True, text=True,
                                  cwd=REPO).stdout.strip()
        _ok(_sha(d3zb) == d3rec['zip']['sha256'] == pr.get('zip_sha256') and
            _sha(d3pdf) == d3rec['pdf']['sha256'] == pr.get('pdf_sha256') and _sha(d3rec_b) == pr.get('record_sha256')
            and d3commit == pr.get('commit') and not d3dirty and (pr.get('draft'), pr.get('rev')) == (3, 1) and
            (d3rec.get('v9') or {}).get('task') == 'W-v9d' and d3commit.startswith(V9D3R2V_D3_PREFIX['commit']) and
            _sha(d3zb).startswith(V9D3R2V_D3_PREFIX['zip']) and _sha(d3pdf).startswith(V9D3R2V_D3_PREFIX['pdf']) and
            _sha(d3rec_b).startswith(V9D3R2V_D3_PREFIX['record']),
            f'Y0 (rev 2) predecessor revision = the committed draft 3 ({V9D3V_DIR}, clean {not d3dirty}, commit '
            f'{d3commit[:8]}): zip {_sha(d3zb)[:8]}, PDF {_sha(d3pdf)[:8]}, record {_sha(d3rec_b)[:8]} = '
            f'{"v9.predecessor_revision" if rev == 2 else "v9.draft_3_rev1"} of this record')
        res['Y0_rev2_predecessor_revision' if rev == 2 else 'Y0_rev3_draft_3_rev1'] = pr
        pr = v9i.get('draft_2_rev4') or {}
    r4dir = os.path.join(REPO, V9D2R4_DIR)
    r4rec_b = open(os.path.join(r4dir, V9D2R4_RECORD), 'rb').read()
    r4rec = json.loads(r4rec_b)
    r4zb = open(os.path.join(r4dir, r4rec['zip']['name']), 'rb').read()
    r4pdf = open(os.path.join(r4dir, r4rec['pdf']['name']), 'rb').read()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', V9D2R4_DIR], capture_output=True, text=True,
                           cwd=REPO).stdout.strip()
    r4commit = subprocess.run(['git', 'log', '-1', '--format=%H', '--', V9D2R4_DIR], capture_output=True, text=True,
                              cwd=REPO).stdout.strip()
    _ok(_sha(r4zb) == r4rec['zip']['sha256'] == pr.get('zip_sha256') and
        _sha(r4pdf) == r4rec['pdf']['sha256'] == pr.get('pdf_sha256') and _sha(r4rec_b) == pr.get('record_sha256') and
        r4commit == pr.get('commit') and not dirty and (r4rec.get('v9') or {}).get('rev') == 4 and
        r4commit.startswith(V9D3V_R4_PREFIX['commit']) and _sha(r4zb).startswith(V9D3V_R4_PREFIX['zip']) and
        _sha(r4pdf).startswith(V9D3V_R4_PREFIX['pdf']) and _sha(r4rec_b).startswith(V9D3V_R4_PREFIX['record']),
        f'Y0 predecessor revision = the committed draft 2 revision 4 ({V9D2R4_DIR}, clean {not dirty}, commit '
        f'{r4commit[:8]}): zip {_sha(r4zb)[:8]}, PDF {_sha(r4pdf)[:8]}, record {_sha(r4rec_b)[:8]} = '
        f'v9.predecessor_revision of this record')
    _ok(rec.get('draft') is True and rec.get('n_failed') == 0 and all(c['ok'] for c in rec['checks']) and
        v9i.get('draft') == 3 and v9i.get('stage') == 3 and
        (v9i.get('task'), v9i.get('rev', 1)) == {1: ('W-v9d', 1), 2: ('W-v9j', 2), 3: ('W-v9k', 3)}[rev] and
        v9i.get('manuscript_rev') == V9D1_REV and rec['manuscript']['overleaf_head_at_assembly'] == V9D1_REV and
        (rec.get('predecessor') or {}).get('zip_sha256') == V9D1_V8_ZIP_SHA and
        v9i.get('results_part_scratch') is False and
        rec['guards']['solve_profile_guard'] == {'blocked_exec': 0, 'blocked_solve': 0, 'permitted_exec': 0,
                                                 'permitted_solve': 0},
        f'Y0 record: draft, {rec.get("n_checks")} checks, {rec.get("n_failed")} failed; v9 draft {v9i.get("draft")} '
        f'rev {v9i.get("rev", 1)} stage {v9i.get("stage")} task {v9i.get("task")} at {v9i.get("manuscript_rev")}; v8 predecessor zip '
        f'{(rec.get("predecessor") or {}).get("zip_sha256", "")[:8]}; results part in the repository '
        f'({(v9i.get("parts") or {}).get("results")}); generator guards 0 / 0')
    res['Y0'] = {'zip': rec['zip']['name'], 'zip_sha256': _sha(zb), 'pdf_sha256': rec['pdf']['sha256'],
                 'pdf_pages': rec['pdf']['pages'], 'record_sha256': _sha(rec_b), 'predecessor_revision': pr}
    # ---- Y1 (S1) the archive against revision 4 ----------------------------------------------------------------------
    with zipfile.ZipFile(io.BytesIO(r4zb)) as z:
        r4mem = {n: z.read(n) for n in z.namelist()}
    zdiff = sorted(n for n in set(r4mem) | set(mem) if r4mem.get(n) != mem.get(n))
    added = sorted(set(mem) - set(r4mem))
    same = sorted(n for n in r4mem if n in mem and r4mem[n] == mem[n])
    added_want = sorted([V9D3V_ADN7, V9D3V_TN] + ([V9D3R3V_CSV] if rev == 3 else []))
    _ok(zdiff == sorted(['README.md', 'SHA256SUMS.txt'] + added_want) and added == added_want and
        not set(r4mem) - set(mem) and len(same) == len(r4mem) - 2,
        f'Y1 (S1) the archive against revision 4: differing entries {zdiff}; added {added}; removed '
        f'{sorted(set(r4mem) - set(mem))}; {len(same)} entries byte-identical (every CSV of revision 4 included)')
    t3 = {f: open(os.path.join(sdir, f), encoding='utf-8').read() for f in sorted(os.listdir(sdir)) if f.endswith('.tex')}
    t4 = {f: open(os.path.join(r4dir, f), encoding='utf-8').read() for f in sorted(os.listdir(r4dir)) if f.endswith('.tex')}
    tab3, tab4 = V9D3V_TABLE_RX.findall(t3['s9.tex']), V9D3V_TABLE_RX.findall(t4['s9.tex'])

    def body(t):
        return re.sub(r'\\caption\{.*?\}\n\\label', r'\\caption{}\n\\label', t, flags=re.S)
    _ok(len(tab3) == len(tab4) == 5 and [body(x) for x in tab3] == [body(x) for x in tab4] and
        [re.findall(r'\\label\{([^}]+)\}', x) for x in tab3] == [re.findall(r'\\label\{([^}]+)\}', x) for x in tab4],
        f'Y1 (S1) the five S9 table environments = revision 4\'s with the captions masked (labels in the same order); '
        f'captions changed: {[i + 13 for i, (a, b) in enumerate(zip(tab3, tab4)) if a != b]}')
    fig3 = {f: _sha(b) for f, b in v9_files(os.path.join(sdir, 'figures')).items()}
    fig4 = {f: _sha(b) for f, b in v9_files(os.path.join(r4dir, 'figures')).items()}
    _ok(fig3 == fig4 and len(fig3) == 21, f'Y1 (S1) the {len(fig3)} figure assets = revision 4\'s byte for byte')
    res['Y1'] = {'entries_differing': zdiff, 'added': added, 'identical': len(same),
                 'table_captions_changed': [{'rev4': re.search(r'\\caption\{(.*?)\}\n\\label', b, re.S).group(1),
                                             'draft3': re.search(r'\\caption\{(.*?)\}\n\\label', a, re.S).group(1)}
                                            for a, b in zip(tab3, tab4) if a != b]}
    # ---- Y2 / Y3 the two hourly datasets -----------------------------------------------------------------------------
    pzb = open(os.path.join(REPO, V9D3V_PROPOSAL), 'rb').read()
    with zipfile.ZipFile(io.BytesIO(pzb)) as z:
        pmem = {n: z.read(n) for n in z.namelist()}
    ref_b = open(os.path.join(REPO, V9D3V_FIG5, V9D3V_ADN7), 'rb').read()
    with open(os.path.join(REPO, V9D3V_FIG5, 'attribution_budget_2030_summer.csv'), 'rb') as h:
        budget = read_csv(h.read())[1]
    unit_rows = read_csv(mem['S9_unit_operation.csv'])[1]
    a7f = v9d3_adn7_fail(mem[V9D3V_ADN7], ref_b, pmem[V9D3V_ADN7], budget, unit_rows)
    _ok(_sha(pzb) == V9D3V_PROPOSAL_SHA and not a7f and len(budget) == 24,
        f'Y2 {V9D3V_ADN7}: bytes = {V9D3V_FIG5}/{V9D3V_ADN7} = the proposal member (sha256 {V9D3V_ADN7_SHA[:8]}; '
        f'proposal zip {_sha(pzb)[:8]}); d_ = with - without (1e-9 MW); d_ and the ESS power = the attribution budget '
        f'exactly; the ESS power = S9_unit_operation.csv (2030 summer, hours 1-24) exactly {a7f}')
    wb_sha = {k: _sha(open(os.path.join(REPO, p), 'rb').read()) for k, (_e, p, _s) in V9D3V_WB.items()}
    wb = {k: v9d3_wb_tn(os.path.join(REPO, p)) for k, (_e, p, _s) in V9D3V_WB.items()}
    bsrc = [open(os.path.join(REPO, f), encoding='utf-8').read().count(s) for f, s in V9D3V_BOUND_SRC]
    tnf, tnm = v9d3_tn_fail(mem[V9D3V_TN], wb, budget)
    _, tnr, _ = read_csv(mem[V9D3V_TN])
    _ok(all(wb_sha[k] == V9D3V_WB[k][2] for k in wb) and all(sorted(wb[k]) == [1, 2, 3] for k in wb) and
        bsrc == [1, 1] and not tnf,
        f'Y3 {V9D3V_TN} recomputed here from the two workbooks (sha256 {[wb_sha[k][:8] for k in wb]}, sheet '
        f'Generation, generators 1-3, openpyxl read-only) and the attribution budget: {tnm}; flags within '
        f'{V9D3V_FLAG_TOL_MW} MW of the relaxed bound {V9D3V_BOUND_MW} MW (model_construction_helpers.py / '
        f'definitions.py lines present {bsrc}) = the CSV = the budget {tnf}')
    p8, p21 = tnr[7], tnr[20]
    a7 = read_csv(mem[V9D3V_ADN7])[1]
    facts = {'tn_d_period8': float(p8['d_conventional_TN_MW']), 'flags_period21': [p21['at_lower_no_storage'],
                                                                                   p21['at_lower_with_unit']],
             'ess_period8': float(a7[7]['ess_net_power_n5_MW']), 'ess_period21': float(a7[20]['ess_net_power_n5_MW']),
             'd_import_period21': float(a7[20]['d_adn7_import_MW']), 'd_down_period21': float(a7[20]['d_down_MW']),
             'abs_total_at_bound': sorted({round(float(r[f'conventional_TN_{k}_MW']), 6) for r in tnr
                                           for k in ('no_storage', 'with_unit')
                                           if r[f'at_lower_{k}'] == '1,2,3'})}
    _ok(f'{facts["tn_d_period8"]:.2f}' == '-0.65' and facts['flags_period21'] == ['1,2,3', '1,2,3'] and
        round(facts['ess_period8']) == round(facts['ess_period21']) == -1 and
        f'{facts["d_import_period21"]:.2f}' == '1.01' and f'{facts["d_down_period21"]:.2f}' == '-1.00' and
        facts['abs_total_at_bound'] == [-0.003003],
        f'Y3 the S9 facts from the datasets: {facts}')
    pr_sha = _sha(pmem[V9D3V_TN])
    res['Y2_Y3'] = {'workbook_sha256': wb_sha, 'tn_max_deviation': tnm, 'facts': facts,
                    'proposal_tn_sha256': pr_sha,
                    'tn_equals_proposal_values': all(
                        a == b for a, b in zip(read_csv(pmem[V9D3V_TN].replace(b'\r\n', b'\n'))[1],
                                                [{k: v for k, v in r.items() if not k.startswith('conventional_TN_')}
                                                 for r in tnr]))}
    _ok(res['Y2_Y3']['tn_equals_proposal_values'],
        f'Y3 the proposal\'s TN CSV (sha256 {pr_sha[:8]}, relative form, CRLF) = the archive\'s first six columns')
    # ---- Y4 the S9 prose numbers from their sources ------------------------------------------------------------------
    ag = {r['evaluation']: r for r in read_csv(mem['S9_aging_selected_plan.csv'])[1]}
    dn = {r['planning_period']: r for r in read_csv(mem['S9_dn_savings_by_network.csv'])[1]}
    dd = read_csv(mem['S9_displaced_flexibility_daily.csv'])[1]
    s8 = {r['no']: r for r in read_csv(mem[V9D2_S8])[1]}
    soh = {(r['setting'], r['year']): float(r['soh']) for r in read_csv(mem['S9_soh_selected_unit.csv'])[1]}
    uo = [r for r in unit_rows if r['hour'] == '0']
    k = lambda x: float(x) / 1000.0  # noqa: E731
    want = {   # printed text -> value from the archive
        '1\\,076.0~k\\euro{}': f'{k(ag["E23"]["operating_saving_eur"]):.1f}',
        '845.4~k\\euro{}': f'{k(ag["E23"]["dn_flexibility_saving_eur"]):.1f}',
        '230.6~k\\euro{}': f'{k(ag["E23"]["tn_generation_saving_eur"]):.1f}',
        '61.8\\,\\%': f'{100 * (float(dn["total"]["DN7_eur"]) + float(dn["total"]["DN9_eur"])) / float(dn["total"]["total_eur"]):.1f}',
        '192.0~k\\euro{}': f'{k(ag["E71"]["operating_saving_eur"]) - k(ag["E23"]["operating_saving_eur"]):.1f}',
        '155.2~k\\euro{}': f'{k(ag["E71"]["C_salvage_eur"]) - k(ag["E23"]["C_salvage_eur"]):.1f}',
        '65.6\\,\\%': f'{100 * (float(ag["E71"]["net_saving_with_credit_eur"]) - float(ag["E23"]["net_saving_with_credit_eur"])) / float(ag["E71"]["net_saving_with_credit_eur"]):.1f}',
        '$-49.6$~k\\euro{}': f'{-k(s8["D46"]["difference"]):.1f}',
        '$182.4$~k\\euro{}': f'{k(ag["E23"]["net_saving_with_credit_eur"]):.1f}',
        '0.65~MW': f'{-facts["tn_d_period8"]:.2f}', '1.01~MW': f'{facts["d_import_period21"]:.2f}',
        '1.00~MW': f'{-facts["d_down_period21"]:.2f}',
        '0.06~MWh': f'{max(abs(float(r["displaced_total_MWh"])) for r in dd if r["year"] == "2025"):.2f}',
        '3.51~MWh': f'{float([r for r in uo if r["year"] == "2030"][0]["available_energy_MWh"]):.2f}',
        '3.10~MWh': f'{float([r for r in uo if r["year"] == "2035"][0]["available_energy_MWh"]):.2f}',
        '0.97~MWh': f'{min(float(r["displaced_total_MWh"]) for r in dd if r["year"] == "2035"):.2f}',
        '5.45~MWh': f'{max(float(r["displaced_total_MWh"]) for r in dd if r["year"] == "2035"):.2f}',
        '1.87~MWh': f'{float([r for r in dd if r["year"] == "2035" and r["season"] == "Spring"][0]["displaced_total_MWh"]):.2f}',
        '2.51~MWh': f'{float([r for r in dd if r["year"] == "2035" and r["season"] == "Summer"][0]["displaced_total_MWh"]):.2f}',
        '0.774': f'{soh[("Cycling and calendar aging", "2040")]:.3f}', '0.893': f'{soh[("Cycling aging only", "2040")]:.3f}',
        '1.000': f'{soh[("No aging", "2040")]:.3f}',
        '131.8': f'{k(ag["E54"]["net_saving_without_credit_eur"]):.1f}',
        '229.5': f'{k(ag["E73"]["net_saving_without_credit_eur"]):.1f}',
        '323.3': f'{k(ag["E71"]["net_saving_without_credit_eur"]):.1f}'}
    s9t = t3['s9.tex']
    prose = V9D3V_TABLE_RX.sub('', s9t)
    norm = lambda p: p.replace('\\,', '').replace('$', '')  # noqa: E731
    num_bad = [(p, v) for p, v in want.items() if p not in prose or not norm(p).startswith(v)]
    soh_ok = all(soh[(s, '2040')] == float(ag[e]['soh_end_2035_2039']) for s, e in (
        ('Cycling and calendar aging', 'E23'), ('Cycling aging only', 'E72'), ('No aging', 'E71'))) and \
        abs(float(ag['E71']['net_saving_without_credit_eur']) - (
            float(ag['E71']['net_saving_with_credit_eur']) - float(ag['E71']['C_salvage_eur']))) < 1e-6
    # every number token of the prose: in revision 4's s9.tex, declared above, or a layout / time / section token
    toks = lambda t: set(re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?', V9D3V_FIG_RX.sub(  # noqa: E731
        lambda m: re.sub(r'\\begin\{minipage\}.*?\\includegraphics\[[^]]*\]\{[^}]*\}', '', m.group(0), flags=re.S),
        V9D3V_TABLE_RX.sub('', t)).replace('\\,', '').replace('\\setlength{\\intextsep}{6pt}', '')))
    declared = {re.match(r'-?\d+(?:\.\d+)?', norm(p)).group(0) for p in want}
    other = {'4.2', '07', '00', '-08', '20', '-21', '-2029', '0.025', '0.45', '3', '2'}
    new_tok = sorted(toks(s9t) - toks(t4['s9.tex']) - declared - other)
    _ok(not num_bad and soh_ok and not new_tok,
        f'Y4 the S9 prose numbers = their archive sources at the printed rounding ({len(want)} values: '
        f'{ {p: v for p, v in want.items()} }) {num_bad}; the plotted SoH = E23 / E72 / E71; E71 without credit = with '
        f'credit minus the credit; number tokens of the prose outside revision 4\'s s9.tex, the declared values and the '
        f'layout / time / section tokens {sorted(other)}: {new_tok}')
    res['Y4'] = {'values': want, 'failures': num_bad, 'undeclared_new_tokens': new_tok}
    # ---- Y5 numbering and pages (.aux) against revision 4 -------------------------------------------------------------
    a9 = v9_aux(open(os.path.join(sdir, 'logs', 'supplement.aux'), 'rb').read())
    a4 = v9_aux(open(os.path.join(r4dir, 'logs', 'supplement.aux'), 'rb').read())
    num_diff = sorted(x for x in set(a9) | set(a4) if (a9.get(x) or (None,))[0] != (a4.get(x) or (None,))[0])
    page_diff = {x: [a4[x][1], a9[x][1]] for x in sorted(a4, key=lambda y: (int(a4[y][1]), y)) if x in a9 and
                 a4[x][1] != a9[x][1]}
    cnt = {kk: sum(m['kind'] == kk for m in rec['map']) for kk in ('section', 'table', 'figure')}
    _ok(not num_diff and set(a9) == set(a4) and
        [(m['kind'], m['number'], m['label']) for m in rec['map']] ==
        [(m['kind'], m['number'], m['label']) for m in r4rec['map']] and cnt == {'section': 9, 'table': 17, 'figure': 21},
        f'Y5 numbering: {len(a9)} labels of the .aux at the same numbers as revision 4 {num_diff}; record map = '
        f'revision 4\'s ({cnt}); labels whose page changed: {len(page_diff)}; pages {r4rec["pdf"]["pages"]} -> '
        f'{rec["pdf"]["pages"]}')
    res['Y5'] = {'aux_number_changes': num_diff, 'aux_page_changes': page_diff,
                 'pages': [r4rec['pdf']['pages'], rec['pdf']['pages']]}
    # ---- Y6 the two grids ------------------------------------------------------------------------------------------
    gf, gpages = v9d3_grid_fail(a9)
    grids = [x for x in V9D3V_FIG_RX.findall(s9t) if '\\begin{minipage}' in x]
    geo = [(x.count('\\begin{minipage}[t]{0.45\\textwidth}'), x.count('\\hspace{0.025\\textwidth}'),
            x.count('\\includegraphics[width=\\linewidth]'), x.count('\\caption{'), x.count('\\label{')) for x in grids]
    _ok(not gf and geo == [(4, 2, 4, 4, 4)] * 2 and 'height=' not in s9t and 'keepaspectratio' not in s9t,
        f'Y6 grids: Figures S13-S16 on page {gpages[0]}, S17-S20 on page {gpages[1]} {gf}; each grid 4 minipages of '
        f'0.45\\textwidth, 2 gaps of 0.025\\textwidth, width only, 4 captions and labels {geo}')
    res['Y6'] = {'grid_pages': gpages, 'geometry': geo}
    # ---- Y7 the 0.75x wording against D46 / D75 / D76 / D77 and D1 ----------------------------------------------------
    rows075 = {x: (s8[x]['class'], float(s8[x]['difference']), s8[x]['price_level']) for x in ('D46', 'D75', 'D76', 'D77')}
    _ok(all(c == 'worse' and d > 0 for c, d, _p in rows075.values()) and s8['D1']['class'] == 'improvement' and
        float(s8['D1']['difference']) < 0 and 'all four fixed plans cost more than operation without storage' in s9t and
        'change in sign' in s9t,
        f'Y7 "all four fixed plans cost more" and "a change in sign": D46 / D75 / D76 / D77 {rows075}; D1 '
        f'{s8["D1"]["class"]} {float(s8["D1"]["difference"]):.1f}')
    # ---- Y8 the text ---------------------------------------------------------------------------------------------------
    prop9 = pmem['s9.tex'].decode('utf-8')
    if rev >= 2:
        t9d3 = open(os.path.join(REPO, V9D3V_DIR, 's9.tex'), encoding='utf-8').read()
        s9fail = lambda t: v9d3r2_s9_fail(t, t9d3, prop9)  # noqa: E731
    else:
        s9fail = lambda t: v9d3_s9_fail(t, prop9)  # noqa: E731
    s9f = s9fail(s9t)
    tex_eq = {f: t3[f] == t4[f] for f in t4 if f not in ('s9.tex', 'supplement.tex')}
    op = pmem['opening-paragraph.tex'].decode('utf-8').strip()
    sup_ok = (t3['supplement.tex'].count(V9D3V_FRONT_SENTENCE) == 1 and op.endswith(V9D3V_FRONT_SENTENCE) and
              t3['supplement.tex'] == t4['supplement.tex'].replace(op[:-len(V9D3V_FRONT_SENTENCE) - 1] + '\n', op + '\n', 1)
              and t4['supplement.tex'] != t3['supplement.tex'])
    _ok(not s9f and all(tex_eq.values()) and set(t3) == set(t4) and sup_ok,
        f'Y8 text: s9.tex = the proposal\'s + S3-C1 (the same-plan sentence) + S3-C2 (the SoH caption) + S3-L1 (one '
        f'\\clearpage){" + the revision-2 edits S3-C4 and S3-C5 (draft 3 committed)" if rev >= 2 else ""} {s9f}; {tex_eq}; supplement.tex = revision 4\'s with the opening paragraph = '
        f'opening-paragraph.tex of the proposal (the added 0.75x sentence) {sup_ok}')
    ms = subprocess.run(['git', '-C', os.path.join(REPO, V8D3_MS_CLONE), 'show', f'{V9D1_REV}:main.tex'],
                        capture_output=True).stdout.decode('utf-8')
    secs, figs = v9d3_ms_structure(ms)
    s42 = [x for x in secs if x[0] == '4.2']
    in42 = {lb: bool(s42) and any(lb in f['labels'] and s42[0][2] <= f['line'] <= s42[0][3] for f in figs)
            for lb in ('fig:res_adn7_interaction', 'fig:res_unit_operation')}
    ordinal = [i + 1 for i, f in enumerate(figs) if 'fig:res_adn7_interaction' in f['labels']]
    readme = mem['README.md'].decode('utf-8')
    old_hits = {f: [t for t in V9D3V_OLD_42 if t in txt] for f, txt in
                list(t3.items()) + [('README.md', readme)] + [(n, b.decode('utf-8')) for n, b in mem.items()
                                                               if n.endswith('.csv')] if any(t in txt for t in V9D3V_OLD_42)}
    _ok(s42 and s42[0][1] == V9D3V_42 and all(in42.values()) and s9t.count('Section~4.2 of the article') == 2 and
        not old_hits,
        f'Y8 "Section 4.2 of the article" (twice in s9.tex): Section 4.2 of main.tex at {V9D1_REV} is "{s42[0][1] if s42 else None}" '
        f'(lines {s42[0][2:] if s42 else None}) and holds {in42}; former 4.2 titles {V9D3V_OLD_42} in no .tex, README or '
        f'CSV {old_hits}; fig:res_adn7_interaction is figure {ordinal} of the article by static float order (used '
        f'nowhere in the supplement)')
    vm = [[n, i, m.group(0)] for n, txt in [('README.md', readme)] + sorted(
        (n, b.decode('utf-8')) for n, b in mem.items() if n.endswith('.csv')) + sorted(t3.items())
          for i, ln in enumerate(txt.split('\n'), 1) for m in V9D2R3_VERSION_RX.finditer(ln)]
    _ok(not vm and 'v7_no' not in readme, f'Y8 no reader-facing version mention ({V9D2R3_VERSION_RX.pattern}) in the '
                                          f'README, the CSVs or the .tex files {vm}')
    res['Y8'] = {'s9_failures': s9f, 'tex_equal_rev4': tex_eq, 'section_4_2': s42, 'figures_in_4_2': in42,
                 'adn7_interaction_ordinal_static': ordinal, 'old_titles': old_hits, 'version_mentions': vm,
                 's9_diff_vs_proposal': list(difflib.unified_diff(pmem['s9.tex'].decode('utf-8').splitlines(),
                                                                  s9t.splitlines(), 'proposal/s9.tex', 'draft3/s9.tex',
                                                                  lineterm='', n=0))}
    # ---- Y9 the README against revision 4 ------------------------------------------------------------------------------
    def readme_fail(rd3):
        bad = []
        rd4 = r4mem['README.md'].decode('utf-8')
        n_t = rd4.count(V9D3V_S9_TITLE[0])
        want_rd = rd4.replace(V9D3V_S9_TITLE[0], V9D3V_S9_TITLE[1])
        rows_ = {f: re.search(rf'^\| S9 [^|]+ \| `{re.escape(f)}` \|.*\n', rd3, re.M) for f in (V9D3V_ADN7, V9D3V_TN)}
        blocks = {f: re.search(rf'^### `{re.escape(f)}`\n.*?(?=^### |\Z)', rd3, re.M | re.S) for f in (V9D3V_ADN7, V9D3V_TN)}
        if not all(rows_.values()) or not all(blocks.values()):
            return [f'rows / blocks missing {[f for f in rows_ if not rows_[f]]} {[f for f in blocks if not blocks[f]]}']
        stripped = rd3
        for f in (V9D3V_ADN7, V9D3V_TN):
            stripped = stripped.replace(rows_[f].group(0), '', 1).replace(blocks[f].group(0), '', 1)
        if n_t != 16 or stripped != want_rd:
            bad.append(f'README != revision 4 + the S9 title ({n_t} occurrences) + 2 Files rows + 2 file blocks')
        for f in (V9D3V_ADN7, V9D3V_TN):
            hdr = read_csv(mem[f])[0]
            cols = re.findall(r'^\| `([^`]+)` \|', blocks[f].group(0), re.M)
            miss = [p for p in V9D3V_NOTES[f] if p not in blocks[f].group(0)]
            if cols != hdr or miss or f'24 rows, {len(hdr)} columns.' not in blocks[f].group(0) or \
                    f'| `{f}` | 24 | {len(hdr)} | none (data only) |' not in rows_[f].group(0):
                bad.append(f'{f}: columns {cols == hdr}, missing notes {miss}')
            if 'in the article' in blocks[f].group(0) or 'paper' in blocks[f].group(0):
                bad.append(f'{f}: attributes something to the article')
        return bad
    if rev == 3:    # Y9 on the README without the stage-3.5 additions (the Files row and the file block; R3 checks them)
        readme_core = re.sub(rf'^\| S8 [^|]+ \| `{re.escape(V9D3R3V_CSV)}` \|.*\n', '', readme, count=1, flags=re.M)
        readme_core = re.sub(rf'\n### `{re.escape(V9D3R3V_CSV)}`\n.*?(?=\n### |\Z)', '', readme_core, count=1,
                             flags=re.S)
    else:
        readme_core = readme
    rf = readme_fail(readme_core)
    _ok(not rf, f'Y9 README = revision 4\'s with the S9 title "{V9D3V_S9_TITLE[1]}" (16 places) and, for each new CSV, '
                f'one Files row and one block whose column table = the CSV header and which states the data-note facts '
                f'{ {f: len(v) for f, v in V9D3V_NOTES.items()} } and attributes nothing to the article {rf}')
    res['Y9'] = {'failures': rf, 'diff_vs_rev4': list(difflib.unified_diff(
        r4mem['README.md'].decode('utf-8').splitlines(), readme.splitlines(), 'v9_draft2r4/README.md',
        'v9_draft3/README.md', lineterm='', n=0))}
    # ---- Y10 compile ------------------------------------------------------------------------------------------------
    c9, c4 = rec['compile'], r4rec['compile']
    _ok(c9['exit_code'] == 0 and not c9['errors'] and not c9['undefined_references'] and not c9['multiply_defined']
        and not c9['warning_lines'] and not c9['overfull_pt'] and not c9['rerun_requested'] and
        c9['tectonic'] == c4['tectonic'] and c9['command'] == c4['command'] and
        c9['SOURCE_DATE_EPOCH'] == c4['SOURCE_DATE_EPOCH'] and 'TECTONIC_CACHE_DIR' not in c9 and
        '--only-cached' in c9['command'],
        f'Y10 compile: {c9["tectonic"]} exit {c9["exit_code"]}; errors {len(c9["errors"])}, undefined '
        f'{c9["undefined_references"]}, multiply defined {c9["multiply_defined"]}, warning lines '
        f'{len(c9["warning_lines"])}, overfull {c9["overfull_pt"]}, underfull {c9["underfull"]} (revision 4 '
        f'{c4["underfull"]}); canonical cache, --only-cached; {rec["pdf"]["pages"]} pages')
    if rev == 2:    # ---- Z1-Z5: revision 2 against the committed draft 3 ---------------------------------------------
        with zipfile.ZipFile(io.BytesIO(d3zb)) as z:
            d3mem = {n: z.read(n) for n in z.namelist()}
        zd = sorted(n for n in set(d3mem) | set(mem) if d3mem.get(n) != mem.get(n))
        _ok(not zd and sorted(mem) == sorted(d3mem) and _sha(zb) == _sha(d3zb),
            f'Z1 (T1) the archive against draft 3: {len(mem)} entries, differing {zd}; every CSV, the README and '
            f'SHA256SUMS.txt byte-identical; zip sha256 {_sha(zb)[:8]} = draft 3\'s {_sha(d3zb)[:8]} (the name differs '
            f'only by its tag: {rec["zip"]["name"]} / {d3rec["zip"]["name"]})')
        td3 = {f: open(os.path.join(d3dir, f), encoding='utf-8').read() for f in sorted(os.listdir(d3dir))
               if f.endswith('.tex')}
        tex_d3 = {f: t3[f] == td3[f] for f in td3 if f != 's9.tex'}
        figd3 = {f: _sha(b) for f, b in v9_files(os.path.join(d3dir, 'figures')).items()}
        s9d = list(difflib.unified_diff(td3['s9.tex'].splitlines(), s9t.splitlines(), 'draft3/s9.tex',
                                        'draft3r2/s9.tex', lineterm='', n=0))
        _ok(set(t3) == set(td3) and all(tex_d3.values()) and fig3 == figd3 and not s9f and
            sum(1 for x in s9d if x.startswith('@@')) == 2,
            f'Z2 the .tex files against draft 3: every one but s9.tex byte-identical {tex_d3}; the {len(fig3)} figures '
            f'byte-identical; s9.tex = draft 3\'s + S3-C4 + S3-C5 (two hunks: lines 9 and 41) {s9f}')
        ad3 = v9_aux(open(os.path.join(d3dir, 'logs', 'supplement.aux'), 'rb').read())
        aux_b_eq = open(os.path.join(sdir, 'logs', 'supplement.aux'), 'rb').read() == \
            open(os.path.join(d3dir, 'logs', 'supplement.aux'), 'rb').read()
        ax = {x: [ad3.get(x), a9.get(x)] for x in sorted(set(a9) | set(ad3)) if a9.get(x) != ad3.get(x)}
        _ok(not ax and len(a9) == len(ad3) == 47 and rec['pdf']['pages'] == d3rec['pdf']['pages'] == 34 and
            [(m['kind'], m['number'], m['label']) for m in rec['map']] ==
            [(m['kind'], m['number'], m['label']) for m in d3rec['map']],
            f'Z3 (T3) the .aux against draft 3: {len(a9)} labels, every number and page equal {ax}; .aux byte-identical '
            f'{aux_b_eq}; record map equal; {rec["pdf"]["pages"]} pages (draft 3 {d3rec["pdf"]["pages"]})')
        ac = {n: txt.count('available capacity') for n, txt in list(t3.items()) + [('README.md', readme)] +
              [(n, b.decode('utf-8')) for n, b in mem.items() if n.endswith('.csv')] if 'available capacity' in txt}
        c4_reader = V9D3R2V_C4[1].replace('~', ' ').replace('--', '\u2013')
        _ok(not ac and c4_reader == V9D3R2V_C4_AUTHOR and s9t.count(V9D3R2V_C4[1]) == 1,
            f'Z4 wording: "available capacity" in no .tex, the README or any CSV {ac}; the S3-C4 sentence ("~" read as a '
            f'space, "--" as an en dash) = the author\'s wording {c4_reader == V9D3R2V_C4_AUTHOR}, once in s9.tex')
        cd3 = d3rec['compile']
        _ok(all(c9[k] == cd3[k] for k in ('tectonic', 'command', 'SOURCE_DATE_EPOCH', 'exit_code')) and
            'TECTONIC_CACHE_DIR' not in cd3 and not c9['warning_lines'] and not c9['overfull_pt'] and
            not c9['undefined_references'],
            f'Z5 compile as draft 3: {c9["tectonic"]}, {c9["command"]}, SOURCE_DATE_EPOCH {c9["SOURCE_DATE_EPOCH"]}; '
            f'warnings {len(c9["warning_lines"])}, overfull {c9["overfull_pt"]}, undefined {c9["undefined_references"]}')
        res['Z'] = {'zip_entries_differing_vs_draft3': zd, 'zip_sha256_equal_draft3': _sha(zb) == _sha(d3zb),
                    'tex_equal_draft3': tex_d3, 's9_diff_vs_draft3': s9d, 'aux_changes_vs_draft3': ax,
                    'aux_bytes_equal_draft3': aux_b_eq, 'available_capacity_hits': ac,
                    'c4_reader_form': c4_reader, 'pages': [d3rec['pdf']['pages'], rec['pdf']['pages']]}
    if rev == 3:    # ---- R1-R10: revision 3 (stage 3.5) against the committed revision 2; the 100 comparisons --------
        with zipfile.ZipFile(io.BytesIO(r2zb)) as z:
            r2mem = {n: z.read(n) for n in z.namelist()}
        zd = sorted(n for n in set(r2mem) | set(mem) if r2mem.get(n) != mem.get(n))
        _ok(zd == sorted(['README.md', 'SHA256SUMS.txt', V9D3R3V_CSV]) and sorted(set(mem) - set(r2mem)) == [V9D3R3V_CSV]
            and not set(r2mem) - set(mem) and all(mem[n] == r2mem[n] for n in r2mem if n.endswith('.csv')) and
            mem[V9D2_S8] == r2mem[V9D2_S8] and mem['S7_evaluation_record.csv'] == r2mem['S7_evaluation_record.csv'],
            f'R1 (U2, U5) the archive against revision 2: {len(mem)} entries ({len(r2mem)} + 1); differing {zd}; added '
            f'{sorted(set(mem) - set(r2mem))}; every CSV of revision 2 byte-identical, S7_evaluation_record.csv and '
            f'S8_pairwise_comparisons.csv included')
        tr2 = {f: open(os.path.join(r2dir, f), encoding='utf-8').read() for f in sorted(os.listdir(r2dir))
               if f.endswith('.tex')}
        figr2 = {f: _sha(b) for f, b in v9_files(os.path.join(r2dir, 'figures')).items()}
        pdf3 = open(os.path.join(sdir, rec['pdf']['name']), 'rb').read()
        aux3 = open(os.path.join(sdir, 'logs', 'supplement.aux'), 'rb').read()
        aux2 = open(os.path.join(r2dir, 'logs', 'supplement.aux'), 'rb').read()
        _ok(sorted(t3) == sorted(tr2) and all(t3[f] == tr2[f] for f in tr2) and fig3 == figr2 and pdf3 == r2pdf and
            _sha(pdf3) == rec['pdf']['sha256'] and aux3 == aux2 and rec['pdf']['pages'] == r2rec['pdf']['pages'] == 34 and
            [(m['kind'], m['number'], m['label'], m['page']) for m in rec['map']] ==
            [(m['kind'], m['number'], m['label'], m['page']) for m in r2rec['map']],
            f'R2 (U1) the printed supplement against revision 2: {len(t3)} .tex files byte-identical; {len(fig3)} figures '
            f'byte-identical; PDF byte-identical (sha256 {_sha(pdf3)[:8]} = {_sha(r2pdf)[:8]}); .aux byte-identical; record '
            f'map (number, label, page) equal; {rec["pdf"]["pages"]} pages')
        rd2 = r2mem['README.md'].decode('utf-8')
        s7r = {r['row']: r for r in read_csv(mem['S7_evaluation_record.csv'])[1]}
        s8r = {r['no']: r for r in read_csv(mem[V9D2_S8])[1]}
        rmf = v9d3r3_readme_fail(readme, s7r, s8r)
        _ok(readme_core == rd2 and not rmf,
            f'R3 README: = revision 2\'s plus exactly one Files row and one file block for {V9D3R3V_CSV} '
            f'({readme_core == rd2}); the block: column table = the header, {len(V9D3R3V_README_TEXT)} formula statements '
            f'verbatim, the seven credit formulas evaluated term by term = the archived differences, the D65 limitation, '
            f'no calculation-check script, nothing attributed to the paper beyond the Table C.3 conventions {rmf}')
        X, xf = v9d3r3_inputs(mem[V9D3R3V_CSV], s7r)
        _ok(X is not None and not xf, f'R4 {V9D3R3V_CSV}: header {V9D3R3V_HEADER}, LF, 27 rows, 27 unique keys = the '
                                      f'required set (pilot indices = S7 k_star), amounts at full precision {xf}')
        # ---- R5 (U3) the sources: hashed against provenance.txt, then an independent extraction ----------------------
        pzb = open(os.path.join(REPO, V9D3R3V_PROPOSAL), 'rb').read()
        with zipfile.ZipFile(io.BytesIO(pzb)) as z:
            prov_txt = z.read('provenance.txt').decode('utf-8')
            prop_csv = z.read(V9D3R3V_CSV)
        expected = {ln.split(None, 1)[1].strip(): ln.split(None, 1)[0] for ln in prov_txt.splitlines() if ln.strip()}
        raw = {rel: open(os.path.join(REPO, V9D3R3V_SRC_ROOT, rel), 'rb').read() for rel in expected}
        Xs, sev, sf = v9d3r3_sources(raw, expected, s7r)
        prop_lf = prop_csv.replace(b'\r\n', b'\n')
        prop_rows = read_csv(prop_lf)[1]
        prop_eq = X is not None and [(r['evaluation'], r['quantity'], r['index'], r['amount_EUR']) for r in prop_rows] == \
            [(r[0], r[1], r[2], r[3]) for r in list(csv.reader(io.StringIO(mem[V9D3R3V_CSV].decode('utf-8'))))[1:]]
        _ok(_sha(pzb) == V9D3R3V_PROPOSAL_SHA and len(expected) == 4 and not sf and X is not None and Xs is not None and
            set(Xs) == set(X) and all(Xs[k] == X[k] and repr(Xs[k]) == repr(X[k]) for k in X) and prop_eq,
            f'R5 (U3) sources: proposal zip {_sha(pzb)[:8]}; the four source JSONs = provenance.txt '
            f'{ {k: v["equal"] for k, v in sev["sha256"].items()} } (hashed before parsing); extraction here = the 27 '
            f'archived values exactly; the seven pilot runs\' F at k_star / 175 / 300 = their per-cycle records '
            f'{ {k: all(v["equal"].values()) for k, v in sev.get("per_cycle", {}).items()} }; the proposal\'s CSV = the '
            f'archive\'s row for row and value for value (byte-identical {prop_csv == mem[V9D3R3V_CSV]}; after CRLF -> '
            f'LF {prop_lf == mem[V9D3R3V_CSV]}) {sf}')
        res['R5_sources'] = {'evidence': sev, 'proposal_csv_sha256': _sha(prop_csv),
                             'proposal_csv_byte_identical': prop_csv == mem[V9D3R3V_CSV],
                             'proposal_csv_equal_after_crlf_to_lf': prop_lf == mem[V9D3R3V_CSV],
                             'proposal_csv_rows_values_equal': prop_eq}
        # ---- R6 / R7 (U4) the 17 comparisons; R8 the 83 existing operand checks; R9 the 100-row table ------------------
        rows17, f2, rf17 = v9d3r3_reconstruct(s7r, s8r, X, V9D3R3V_IDS) if X is not None else ([], [], ['no inputs'])
        _ok(len(f2) == 3 and all(x['abs_error'] <= V9D3R3V_TOL_EUR for x in f2),
            f'R6 F(i, 2 %) from {V9D3R3V_CSV} and S7 = S7 F for E14, E17, E23: '
            f'{[(x["row"], x["abs_error"]) for x in f2]} (tolerance {V9D3R3V_TOL_EUR} EUR)')
        mx = {g: max((r['abs_error'] for r in rows17 if r['group'] == g), default=None)
              for g in sorted(set(V9D3R3V_GROUP.values()))}
        _ok(not rf17 and [r['no'] for r in rows17] == list(V9D3R3V_IDS) and all(r['ok'] for r in rows17),
            f'R7 (U4) the 17 comparisons {list(V9D3R3V_IDS)} recalculated from the archive alone (S7, S8 and '
            f'{V9D3R3V_CSV}): {sum(r["ok"] for r in rows17)} of 17 within 1e-5 EUR (D89 1e-8 pp); maximum |error| by '
            f'group {mx}; D89 |error| {[r["abs_error"] for r in rows17 if r["no"] == "D89"]} pp {rf17}')
        rd_ = {n: read_csv(mem[n])[1] for n in ('S5_coordination_benchmark_starts.csv',
                                                'S5_coordination_benchmark_networks.csv', V9D2_CENTRAL,
                                                'S9_aging_selected_plan.csv', 'S9_dn_savings_by_network.csv',
                                                'S9_savings_by_period_and_season.csv')}
        ot = v9d2r3_operand_table(read_csv(mem[V9D2_S8])[1], read_csv(mem['S7_evaluation_record.csv'])[1],
                                  rd_['S5_coordination_benchmark_starts.csv'],
                                  rd_['S5_coordination_benchmark_networks.csv'], rd_[V9D2_CENTRAL],
                                  rd_['S9_aging_selected_plan.csv'], rd_['S9_dn_savings_by_network.csv'],
                                  rd_['S9_savings_by_period_and_season.csv'])
        ok83 = [x for x in ot if x['match'] is True]
        none17 = sorted(x['no'] for x in ot if x['match'] is None)
        _ok(len(ot) == 100 and len(ok83) == 83 and not [x for x in ot if x['match'] is False] and
            none17 == sorted(V9D3R3V_IDS),
            f'R8 the existing operand check re-run on the revision-3 archive: {len(ok83)} of {len(ot)} evaluated = the '
            f'stored difference (sign and value, 1e-6 relative); 0 mismatch; not evaluable by it exactly the 17 of R7 '
            f'({none17 == sorted(V9D3R3V_IDS)})')
        by17 = {r['no']: r for r in rows17}
        table = []
        for x in ot:
            if x['match'] is True:
                table.append({'row': x['no'], 'group': 'existing operand check (83)', 'unit': s8r[x['no']]['difference_unit'],
                              'reconstructed': x['evaluated'], 'archived': x['stored'],
                              'abs_error': abs(x['evaluated'] - x['stored']), 'tolerance': '1e-6 relative',
                              'ok': True})
            elif x['no'] in by17:
                r = by17[x['no']]
                table.append({'row': r['no'], 'group': r['group'], 'unit': r['unit'], 'reconstructed': r['reconstructed'],
                              'archived': r['archived'], 'abs_error': r['abs_error'], 'tolerance': repr(r['tolerance']),
                              'ok': r['ok']})
        mx83 = {u: max((t_['abs_error'] for t_ in table if t_['group'].startswith('existing') and t_['unit'] == u),
                       default=None) for u in sorted({t_['unit'] for t_ in table if t_['group'].startswith('existing')})}
        _ok(len(table) == 100 and [t_['row'] for t_ in table] == [x['no'] for x in ot] and all(t_['ok'] for t_ in table),
            f'R9 100 of 100 difference fields reconstruct from the archive: {sum(t_["ok"] for t_ in table)} rows ok '
            f'(83 existing, max |error| by unit {mx83}; 17 here, max by group {mx})')
        # ---- R10 compile as revision 2; the case assumptions in the article (43f4a56) and the production code ---------
        c2 = r2rec['compile']
        ms_l = ms.split('\n')
        facts = []
        for s_, what in V9D3R3V_MS_FACTS:
            n_ = ms.count(s_)
            facts.append({'fact': what, 'count': n_, 'line': ms[:ms.find(s_)].count('\n') + 1 if n_ else None})
        nm = list(csv.DictReader(open(os.path.join(REPO, V9D2R3_NUMBERING), encoding='utf-8')))
        c3 = [x for x in nm if x['number'] == 'Table~C.3']
        c3_rng = (int(c3[0]['start_line']), int(c3[0]['end_line'])) if c3 else (0, -1)
        conv_lines = {c_: [i + 1 for i in range(c3_rng[0] - 1, c3_rng[1]) if c_ in ms_l[i]] for c_ in V9D3R3V_MS_CONVENTIONS}
        code = [{'file': f_, 'line_text': s_, 'count': open(os.path.join(REPO, f_), encoding='utf-8').read().count(s_),
                 'want': n_, 'lines': [i + 1 for i, ln in enumerate(open(os.path.join(REPO, f_), encoding='utf-8'))
                                       if s_ in ln]} for f_, s_, n_ in V9D3R3V_CODE_FACTS]
        par = json.load(open(os.path.join(REPO, 'data', 'SRP1', 'SharedESS', 'SRP1_ESS_Params.json'), encoding='utf-8'))
        case = json.load(open(os.path.join(REPO, V9D3R3V_SRC_ROOT, 'instances_v1', 'SRP1__s56_srp1grid_3x3_ev.json'),
                              encoding='utf-8'))
        data_facts = {'calendar_life_years': par['ageing']['calendar_life_years'], 'Years': case.get('Years'),
                      'DiscountFactor': case.get('DiscountFactor')}
        _ok(all(c9[k] == c2[k] for k in ('tectonic', 'command', 'SOURCE_DATE_EPOCH', 'exit_code')) and
            not c9['warning_lines'] and not c9['overfull_pt'] and not c9['undefined_references'] and
            all(f_['count'] == 1 for f_ in facts) and c3 and c3[0]['label_or_title'] == 'tab:res_tv_conventions' and
            all(len(v) == 1 for v in conv_lines.values()) and all(x['count'] == x['want'] for x in code) and
            data_facts == {'calendar_life_years': 15, 'Years': {'2025': 5, '2030': 5, '2035': 5}, 'DiscountFactor': 0.02},
            f'R10 compile as revision 2 ({c9["tectonic"]}; warnings {len(c9["warning_lines"])}, overfull '
            f'{c9["overfull_pt"]}, undefined {c9["undefined_references"]}); the README\'s case assumptions in main.tex '
            f'at {V9D1_REV}: {[(f_["fact"], f_["line"]) for f_ in facts]}; Table C.3 = '
            f'{c3[0]["label_or_title"] if c3 else None} (lines {c3_rng}) names the conventions at lines '
            f'{ {k: v for k, v in conv_lines.items()} }; production lines {[(x["file"], x["lines"]) for x in code]}; '
            f'case data {data_facts}')
        res['R'] = {'archive_differing_vs_rev2': zd, 'readme_failures': rmf, 'inputs_failures': xf,
                    'readme_diff_vs_rev2': list(difflib.unified_diff(rd2.splitlines(), readme.splitlines(),
                                                                     'v9_draft3r2/README.md', 'v9_draft3r3/README.md',
                                                                     lineterm='', n=0)),
                    'F_2pct': f2, 'reconstruction_17': rows17, 'max_abs_error_by_group': mx,
                    'existing_83_max_abs_error_by_unit': mx83, 'n_rows_ok': sum(t_['ok'] for t_ in table),
                    'article_facts': facts, 'table_C3': {'range': list(c3_rng), 'conventions': conv_lines},
                    'code_facts': code, 'data_facts': data_facts, 'pdf_sha256': _sha(pdf3),
                    'pdf_equal_rev2': pdf3 == r2pdf, 'aux_equal_rev2': aux3 == aux2}
        r3_table = table
    # ---- negative controls, in memory only ---------------------------------------------------------------------------
    ctl = []
    t_c = s9t.replace(' ' + V9D3V_C1[1].strip(), '', 1)
    ctl.append({'control': 'Y8: the same-plan sentence (S3-C1) removed from s9.tex',
                'caught_exactly': t_c != s9t and bool(s9fail(t_c))})
    t_c = s9t.replace('0.893 and 1.000 for', '1.000 for', 1)
    ctl.append({'control': 'Y8: one SoH caption number (0.893) removed',
                'caught_exactly': t_c != s9t and any('S3-C2' in x for x in s9fail(t_c))})
    b_c = bytearray(mem[V9D3V_ADN7])
    b_c[-3] = ord('1') if b_c[-3] != ord('1') else ord('2')
    ctl.append({'control': 'Y2: the interaction CSV altered by one byte',
                'caught_exactly': bool(v9d3_adn7_fail(bytes(b_c), ref_b, pmem[V9D3V_ADN7], budget, unit_rows))})
    tn_c = mem[V9D3V_TN].decode('utf-8').replace(p8['d_conventional_TN_MW'], repr(float(p8['d_conventional_TN_MW']) + 1e-6), 1)
    ctl.append({'control': 'Y3: the TN change of period 8 altered by 1e-6 MW',
                'caught_exactly': tn_c != mem[V9D3V_TN].decode('utf-8') and bool(v9d3_tn_fail(tn_c.encode('utf-8'), wb, budget)[0])})
    a_c = dict(a9)
    lb = V9D3V_GRIDS[1][3]
    a_c[lb] = (a_c[lb][0], str(int(a_c[lb][1]) + 1))
    ctl.append({'control': 'Y6: Figure S20 moved to the next page (an .aux edit)', 'caught_exactly': bool(v9d3_grid_fail(a_c)[0])})
    sup_c = t3['supplement.tex'].replace('$0.75\\times$ the base flexibility prices', 'the base flexibility prices', 1)
    ctl.append({'control': 'Y8: "0.75" removed from the opening',
                'caught_exactly': sup_c != t3['supplement.tex'] and not (
                    sup_c.count(V9D3V_FRONT_SENTENCE) == 1 and sup_c == t4['supplement.tex'].replace(
                        op[:-len(V9D3V_FRONT_SENTENCE) - 1] + '\n', op + '\n', 1))})
    rd_c = readme.replace('as a positive magnitude', 'as a magnitude')
    ctl.append({'control': 'Y9: a data-note fact dropped from the README', 'caught_exactly': bool(readme_fail(rd_c))})
    if rev >= 2:    # three new controls (W-v9j)
        t_c = s9t.replace(V9D3R2V_C4[1], V9D3R2V_C4[0], 1)
        ctl.append({'control': 'Z: the old "(Section 4.2 of the article)" placement reinstated (the draft-3 sentence)',
                    'caught_exactly': t_c != s9t and any('S3-C4' in x for x in s9fail(t_c))})
        t_c = s9t.replace('of the available energy, which falls', 'of the available capacity, which falls', 1)
        ctl.append({'control': 'Z: one "available capacity" reinstated',
                    'caught_exactly': t_c != s9t and any('S3-C5' in x for x in s9fail(t_c))})
        t_c = s9t.replace('On the representative summer day of 2030', 'On the typical summer day of 2030', 1)
        ctl.append({'control': 'Z: the S3-C4 sentence altered by one word ("representative" -> "typical")',
                    'caught_exactly': t_c != s9t and any('S3-C4' in x for x in s9fail(t_c))})
    if rev == 3:    # seven new controls (W-v9k, stage 3.5)
        k_ = ('E64', 'flexibility_cost_internal', 'horizon')
        Xc = dict(X or {})
        Xc[k_] = Xc.get(k_, 0.0) + 1.0
        bad = v9d3r3_reconstruct(s7r, s8r, Xc, V9D3R3V_IDS)[2] if X is not None else []
        ctl.append({'control': 'R7: one input altered by 1 EUR (E64 flexibility_cost_internal)',
                    'caught_exactly': len(bad) == 1 and bad[0].startswith('D62:')})
        ln_ = mem[V9D3R3V_CSV].decode('utf-8').split('\n')
        variants = {
            'R4: one row removed (E14 operating_cost_undiscounted 2025)': '\n'.join(ln_[:5] + ln_[6:]),
            'R4: a duplicate row (E14 operating_cost_undiscounted 2025 twice)': '\n'.join(ln_[:6] + ln_[5:6] + ln_[6:]),
            'R4: E17 relabelled as E18 (operating_cost_undiscounted 2030)': '\n'.join(ln_).replace(
                'E17,operating_cost_undiscounted,2030,', 'E18,operating_cost_undiscounted,2030,', 1)}
        for name_, txt_ in variants.items():
            xc_, fc_ = v9d3r3_inputs(txt_.encode('utf-8'), s7r)
            want_ = {'removed': ['26 rows'], 'duplicate': ['28 rows', 'duplicate keys'],
                     'relabelled': ['keys: missing [(\'E17\', \'operating_cost_undiscounted\', \'2030\')]; unexpected '
                                    '[(\'E18\', \'operating_cost_undiscounted\', \'2030\')]']}
            w_ = [v for k, v in want_.items() if k in name_][0]
            ctl.append({'control': name_, 'caught_exactly': txt_ != '\n'.join(ln_) and xc_ is None and
                        all(any(x.startswith(s_) for x in fc_) for s_ in w_)})
        bad = v9d3r3_reconstruct(s7r, s8r, X, V9D3R3V_SEVEN)[2]
        ctl.append({'control': 'R7: the inputs file present but only the seven credit rows checked',
                    'caught_exactly': len(bad) == 1 and bad[0].startswith('refused:')})
        raw_c = dict(raw)
        rel_c = 'tv_repricing_v1/tv_repricing.json'
        raw_c[rel_c] = raw_c[rel_c][:-2] + (b' ' if raw_c[rel_c][-2:-1] != b' ' else b'\t') + raw_c[rel_c][-1:]
        xs_c, _ev, sf_c = v9d3r3_sources(raw_c, expected, s7r)
        ctl.append({'control': 'R5: one source JSON with a sha256 mismatch (tv_repricing.json, one byte changed)',
                    'caught_exactly': xs_c is None and len(sf_c) == 1 and sf_c[0].startswith(rel_c)})
        rd_c = readme.replace('| D49 | (iv) | F23 - K - F14 |', '| D49 | (iv) | F23 + K - F14 |', 1)
        rf_c = v9d3r3_readme_fail(rd_c, s7r, s8r)
        ctl.append({'control': 'R3: the README formula for D49 altered (F23 - K - F14 -> F23 + K - F14)',
                    'caught_exactly': rd_c != readme and len(rf_c) == 1 and rf_c[0].startswith('D49:')})
    _ok(all(c['caught_exactly'] for c in ctl), f'negative controls: {[(c["control"], c["caught_exactly"]) for c in ctl]}')
    res['controls'] = ctl
    # ---- guards -------------------------------------------------------------------------------------------------------
    g_fail = GUARD.verify(0) + A.GUARD.verify(0)
    _ok(not g_fail and not any(PICKLE_COUNTS.values()) and not any(A.PICKLE_COUNTS.values()),
        f'guards: {GUARD.counts} / W180a {A.GUARD.counts}; pickle {PICKLE_COUNTS} / {A.PICKLE_COUNTS}')
    res.update({'guards': {'verifier': dict(GUARD.counts), 'w180a_module': dict(A.GUARD.counts), 'verify_0': g_fail,
                           'pickle': dict(PICKLE_COUNTS)},
                'verifier_sha256': A._sha(os.path.join(MR, 'verify_supplement.py')),
                'git_head': A._git('rev-parse', 'HEAD'), 'failures': list(FAILS), 'verdict_pass': not FAILS})
    if rev == 3:    # the 100-row reconstruction table (evidence)
        os.makedirs(odir, exist_ok=True)
        buf = io.StringIO()
        w_ = csv.writer(buf, lineterminator='\n')
        w_.writerow(['row', 'group', 'unit', 'reconstructed', 'archived', 'abs_error', 'tolerance', 'ok'])
        for t_ in r3_table:
            w_.writerow([t_['row'], t_['group'], t_['unit'], repr(t_['reconstructed']), repr(t_['archived']),
                         repr(t_['abs_error']), t_['tolerance'], 'yes' if t_['ok'] else 'NO'])
        with open(os.path.join(odir, V9D3R3V_TABLE), 'x', encoding='utf-8', newline='') as h:
            h.write(buf.getvalue())
        res['R9_table'] = {'file': V9D3R3V_TABLE, 'sha256': _sha(buf.getvalue().encode('utf-8')), 'rows': len(r3_table)}
    os.makedirs(odir, exist_ok=True)
    with open(out_json, 'x', encoding='utf-8') as h:
        h.write(GRIO.dumps(res, indent=1, sort_keys=True) + '\n')
    _log(f'wrote {out_json}')
    _log(f'VERDICT: {"PASS" if not FAILS else "FAIL"} ({len(FAILS)} failures)')
    return 0 if not FAILS else 3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--supplement-dir', default=os.path.join(MR, 'supplement'))
    ap.add_argument('--out-dir', help='where the result JSON goes (default: the supplement directory)')
    ap.add_argument('--v8-draft', action='store_true',
                    help=f'verify the supplement v8 draft (checks D0-D6); --supplement-dir defaults to {V8D_DIR}')
    ap.add_argument('--v8-draft2', action='store_true',
                    help=f'verify the supplement v8 draft 2 (checks D0-D7); --supplement-dir defaults to {V8D2_DIR}')
    ap.add_argument('--v8-draft3', action='store_true',
                    help=f'verify the supplement v8 draft 3 (checks D0-D6 and D8 against draft 2); --supplement-dir '
                         f'defaults to {V8D3_DIR}')
    ap.add_argument('--v8-draft4', action='store_true',
                    help=f'verify the supplement v8 draft 4 (checks D0-D6 and D9 against draft 3); --supplement-dir '
                         f'defaults to {V8D4_DIR}')
    ap.add_argument('--v8-final', action='store_true',
                    help=f'verify the FINAL supplement v8 at Overleaf {V8F_REV} (checks D0-D6 with the final status and '
                         f'D10 against draft 4); --supplement-dir defaults to {V8F_DIR}')
    ap.add_argument('--v9-draft1', action='store_true',
                    help=f'verify the supplement v9 DRAFT 1 at Overleaf {V9D1_REV} against v8 (W0-W7: identity, E1 '
                         f'files = v8, E2 archive and README, E3 scenario audit, data facts, wording = proposal + C1-C3, '
                         f'numbering, compile); --supplement-dir defaults to {V9D1_DIR}')
    ap.add_argument('--v9-draft2', action='store_true',
                    help=f'verify the supplement v9 DRAFT 2 at Overleaf {V9D2_REV} against v8 and draft 1 (X0-X7: '
                         f'identity, F1 files and table cells, new prose numbers from their sources, the centralized '
                         f'check and Table B.1 recomputed from the records, wording = proposal, README, numbering, '
                         f'compile); --supplement-dir defaults to {V9D2_DIR}')
    ap.add_argument('--v9-draft2-rev', type=int, choices=[1, 2, 3, 4], default=2,
                    help='with --v9-draft2: 2 (default, tasks W-v9e/W-v9f: audited map + author rulings, D71 exception, '
                         'corrections C4-C8, boundary checks X8, the strict same-plan boundary, metadata and S12 aux '
                         'checks X9), 1 (the W-v9b configuration: proposal map and wording) or 3 (task W-v9g: the '
                         'revision-2 checks plus X10: G1 against the committed revision 2, written_in_paper evidence '
                         'with paper_status, the operand table, the numbering text; --supplement-dir defaults to '
                         f'{V9D2R3_DIR}) or 4 (task W-v9h: the revision-3 checks on the revision-3 view plus X11: every '
                         'revision-4 delta against the committed revision 3; --supplement-dir defaults to '
                         f'{V9D2R4_DIR})')
    ap.add_argument('--v9-draft3', action='store_true',
                    help=f'verify the supplement v9 DRAFT 3 (stage 3, task W-v9d) at Overleaf {V9D1_REV} against the '
                         f'committed draft 2 revision 4 (Y0-Y10 and seven negative controls); --supplement-dir defaults '
                         f'to {V9D3V_DIR}')
    ap.add_argument('--v9-draft3-rev', type=int, choices=[1, 2, 3], default=1,
                    help=f'with --v9-draft3: 1 (default, task W-v9d) = draft 3; 2 = revision 2 (task W-v9j: Y0-Y10 '
                         f'plus Z1-Z5 against the committed draft 3 and ten negative controls); --supplement-dir '
                         f'defaults to {V9D3R2V_DIR}; 3 = revision 3 (task W-v9k, stage 3.5: Y0-Y10 plus R1-R10 against '
                         f'the committed revision 2, the 17 comparisons recalculated from the archive and the 83 operand '
                         f'checks re-run, 100 of 100; the ten controls plus seven new ones); --supplement-dir defaults to '
                         f'{V9D3R3V_DIR}')
    args = ap.parse_args()
    if '--v9-draft3-rev' in sys.argv and not args.v9_draft3:
        _log('refused: --v9-draft3-rev needs --v9-draft3')
        return 1
    if args.v9_draft3:
        if args.v8_draft or args.v8_draft2 or args.v8_draft3 or args.v8_draft4 or args.v8_final or args.v9_draft1 or \
                args.v9_draft2 or '--v9-draft2-rev' in sys.argv:
            _log('refused: --v9-draft3 excludes every other mode')
            return 1
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = {1: V9D3V_DIR, 2: V9D3R2V_DIR, 3: V9D3R3V_DIR}[args.v9_draft3_rev]
        return main_v9_draft3(args)
    global V8D_DRAFT, V8D_RECORD, V8D_STATUS, V8D_TERMS, V8D_RESULT
    if '--v9-draft2-rev' in sys.argv and not args.v9_draft2:
        _log('refused: --v9-draft2-rev needs --v9-draft2')
        return 1
    if args.v9_draft2:
        if args.v8_draft or args.v8_draft2 or args.v8_draft3 or args.v8_draft4 or args.v8_final or args.v9_draft1:
            _log('refused: --v9-draft2 excludes the --v8-* modes and --v9-draft1')
            return 1
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = {3: V9D2R3_DIR, 4: V9D2R4_DIR}.get(args.v9_draft2_rev, V9D2_DIR)
        return main_v9_draft2(args)
    if args.v9_draft1:
        if args.v8_draft or args.v8_draft2 or args.v8_draft3 or args.v8_draft4 or args.v8_final:
            _log('refused: --v9-draft1 excludes the --v8-* modes')
            return 1
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = V9D1_DIR
        return main_v9_draft1(args)
    if args.v8_final:
        if args.v8_draft or args.v8_draft2 or args.v8_draft3 or args.v8_draft4:
            _log('refused: --v8-final excludes --v8-draft, --v8-draft2, --v8-draft3 and --v8-draft4')
            return 1
        V8D_DRAFT, V8D_RECORD, V8D_STATUS, V8D_TERMS = 'final', V8F_RECORD, V8F_STATUS, V8D2_TERMS
        V8D_RESULT = 'verify_supplement_v8_final_result.json'
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = V8F_DIR
        return main_v8_draft(args)
    if args.v8_draft4:
        if args.v8_draft or args.v8_draft2 or args.v8_draft3:
            _log('refused: --v8-draft4 excludes --v8-draft, --v8-draft2 and --v8-draft3')
            return 1
        V8D_DRAFT, V8D_RECORD, V8D_STATUS, V8D_TERMS = 4, V8D4_RECORD, V8D2_STATUS, V8D2_TERMS
        V8D_RESULT = 'verify_supplement_v8_draft4_result.json'
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = V8D4_DIR
        return main_v8_draft(args)
    if args.v8_draft3:
        if args.v8_draft or args.v8_draft2:
            _log('refused: --v8-draft3 excludes --v8-draft and --v8-draft2')
            return 1
        V8D_DRAFT, V8D_RECORD, V8D_STATUS, V8D_TERMS = 3, V8D3_RECORD, V8D2_STATUS, V8D2_TERMS
        V8D_RESULT = 'verify_supplement_v8_draft3_result.json'
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = V8D3_DIR
        return main_v8_draft(args)
    if args.v8_draft2:
        if args.v8_draft:
            _log('refused: --v8-draft2 excludes --v8-draft')
            return 1
        V8D_DRAFT, V8D_RECORD, V8D_STATUS, V8D_TERMS = 2, V8D2_RECORD, V8D2_STATUS, V8D2_TERMS
        V8D_RESULT = 'verify_supplement_v8_draft2_result.json'
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = V8D2_DIR
        return main_v8_draft(args)
    if args.v8_draft:
        if args.supplement_dir == os.path.join(MR, 'supplement'):
            args.supplement_dir = V8D_DIR
        return main_v8_draft(args)
    sdir = os.path.join(REPO, args.supplement_dir) if not os.path.isabs(args.supplement_dir) else args.supplement_dir
    odir = args.out_dir or sdir
    # V0
    zinfo, zprobs, members = check_zip(sdir)
    version = zinfo['record_version']
    STATE['cap_years'] = cap_years(version)
    with open(os.path.join(sdir, zinfo['record']), encoding='utf-8') as h:
        rec = json.load(h)
    out_json = os.path.join(odir, f'verify_supplement_v{version}_result.json')
    if os.path.exists(out_json):
        _log(f'refused: {out_json} exists (never overwritten)')
        return 1
    _ok(not zprobs, f'V0 zip {zinfo["zip"]} sha256 {zinfo["zip_sha256"]}: {len(members)} entries, inventories equal '
                    f'{zprobs[:3]}')
    E = {}
    for key, name in (('E20', 'E20_comparisons'), ('E21', 'E21_evaluations'), ('E22', 'E22_neighbours'),
                      ('E23', 'E23_benchmark'), ('E24', 'E24_gap_refused'), ('notes', 'E_table_notes')):
        hdr, rows, widths = read_csv(members[f'appendix_E/{name}.csv'])
        if any(w != len(hdr) for w in widths):
            raise RuntimeError(f'{name}: ragged rows')
        E[key] = rows
    BD = {n.split('/', 1)[1]: read_csv(b)[1] for n, b in members.items() if n.startswith('appendices_B_D/')}
    # inputs
    main_b = subprocess.run(['git', '-C', CLONE, 'show', f'{MAIN_REV}:main.tex'], capture_output=True).stdout
    with open(os.path.join(REPO, MAIN_REVIEW_COPY), 'rb') as h:
        review_b = h.read()
    _ok(_sha(main_b) == MAIN_SHA and review_b == main_b,
        f'main.tex at {MAIN_REV[:7]} (clone, git show) sha256 {_sha(main_b)[:8]} = {MAIN_REVIEW_COPY}')
    main_lines = main_b.decode('utf-8').split('\n')
    _ok(A._sha(A.FZ_REL) == A.FZ_SHA, f'frozen tables {A.FZ_REL} sha256 {A.FZ_SHA[:8]}')
    FZ = frozen_ctx()
    w182d = jload(W182D)
    # V1
    v1 = v1_frozen(E, FZ)
    t = v1['totals']
    _ok(v1_holds(v1), f'V1 Appendix E vs frozen tables: {t["entries"]} entries, {t["MATCH"]} MATCH, {t["MISMATCH"]} '
                      f'MISMATCH, {t["not_frozen_agrees"]} not-frozen agree, {t["not_frozen_disagrees"]} disagree, '
                      f'{len(v1["mapping_problems"])} mapping problems; per table '
                      f'{ {k: s["entries"] for k, s in v1["summary"].items()} }; E.20 note numbers '
                      f'{[x["status"] for x in v1["e20_note_numbers"]]}')
    # V2 / V3
    v2 = v2_manuscript(E, main_lines)
    _ok(v2_holds(v2), f'V2 Appendix E vs main.tex a87e195: {v2["cells_compared"]} cells, '
                      f'{len(v2["cell_differences"])} differ, {len(v2["mark_differences"])} mark differences; E.24 '
                      f'over-budget declared difference {v2["e24_over_budget_declared_difference"]["evals_flagged_in_supplement"]}')
    v3 = v3_budget(E, w182d)
    _ok(v3['holds'], f'V3 over_budget vs W182d {v3["w182d_over_budget_evals"]}: E.21 {v3["e21_flagged"]}, E.24 '
                     f'{v3["e24_flagged"]}, E.20 inconsistent rows {v3["e20_rows_inconsistent"]}')
    # V4
    tmpd = tempfile.mkdtemp(prefix='w188b_verify_')
    gen_b, gen_out = A.run_generator(os.path.join(tmpd, 'appE.tex'))
    os.remove(os.path.join(tmpd, 'appE.tex'))
    os.rmdir(tmpd)
    with open(os.path.join(REPO, A.APPX_REL), 'rb') as h:
        committed = h.read()
    occ = A.locate_bytes(main_b, gen_b)
    ver = A.run_verifier()
    v4 = {'gen_stdout': gen_out.strip(), 'generated_sha256': _sha(gen_b), 'equals_committed': gen_b == committed,
          'occurrences_in_main': len(occ), 'line_aligned': bool(occ) and occ[0]['starts_at_line_start'] and occ[0]['ends_at_line_end'],
          'main_lines': [occ[0]['start_line'], occ[0]['end_line']] if occ else None,
          'verify_appE': {'pass': ver['n_pass'], 'fail': ver['n_fail'], 'exception': ver['exception']}}
    _ok(v4['equals_committed'] and len(occ) == 1 and v4['line_aligned'] and ver['n_pass'] == VERIFY_APPE_PASS and ver['n_fail'] == 0
        and not ver['exception'], f'V4 gen_appE.py output = committed appendix, once in main.tex l. {v4["main_lines"]}; '
                                  f'verify_appE.py {ver["n_pass"]} PASS {ver["n_fail"]} FAIL')
    # V5 / V6
    v5 = v5_case_files(BD)
    _ok(v5['n_differences'] == 0, f'V5 Appendices B-D vs case files: {v5["cells_compared"]} cells in {v5["rows_compared"]} '
                                  f'rows, {v5["n_differences"]} differ {v5["differences"][:3]}')
    v6 = v6_printed(BD, main_lines)
    _ok(v6['n_differences'] == 0, f'V6 Appendices C-D vs printed tables at a87e195: {v6["cells_compared"]} cells, '
                                  f'{v6["n_differences"]} differ {v6["differences"][:3]}; observations {v6["observations"]}')
    # V7
    v7 = v7_readme(members, version, rec)
    if version == 1:
        _ok(v7['holds'], f'V7 README placeholder: {v7["files_with_column_table"]} column tables = {v7["csv_files"]} CSV '
                         f'headers; placeholders missing {v7["placeholders_missing"]}')
    else:
        _ok(v7['holds'], f'V7 README.md: {v7.get("files_with_column_table")} column tables = {v7.get("csv_files")} CSV '
                         f'headers, mismatches {v7.get("header_mismatches")}; prose {v7.get("prose_file")} sha256 '
                         f'{str(v7.get("prose_sha256"))[:8]} = HEAD {v7.get("prose_equals_HEAD")} = record '
                         f'{v7.get("record_prose_sha_equal")}, prepended byte for byte {v7.get("prose_prefix_equal")}; '
                         f'README_PLACEHOLDER.md absent {v7.get("placeholder_entry_absent")}; PLACEHOLDER marks '
                         f'{v7.get("placeholder_marks_found")}; generated items missing {v7.get("generated_required_missing")}')
    v8 = v9 = T2LINES = PRED = None
    if version >= 2:
        with open(os.path.join(REPO, ROUND9B_COPY), 'rb') as h:
            r9b = h.read()
        T2LINES = {f'main.tex@{MAIN_REV[:7]}': main_lines, ROUND9B_COPY: r9b.decode('utf-8').split('\n')}
        v8 = v8_table2(BD, T2LINES)
        _ok(v8['holds'], f'V8 Table 2 ({TABLE2_LABEL}) from the RES CSVs: {v8["cells_compared"]} printed aggregates over '
                         f'{list(v8["sources"])}, {len(v8["differences"])} differ {v8["differences"][:3]}; multi-scenario '
                         f'sentence violations {v8["multi_scenario_sentence_violations"][:3]}')
        PRED = load_predecessor(rec)
        v9 = v9_predecessor(members, PRED, version)
        _ok(v9['holds'], f'V9 vs predecessor {v9["predecessor"]["zip"]} (sha {v9["predecessor_zip_sha256"][:8]} = record '
                         f'{v9["predecessor_sha_equals_record"]}): {len(v9["identical"])} identical, changed {v9["changed"]}, '
                         f'added {v9["added"]}, removed {v9["removed"]}; RES CSVs keep the predecessor columns bytewise '
                         f'{ {k.split("/")[1]: p["predecessor_columns_retained_bytewise"] for k, p in v9["res_projection"].items()} }; '
                         f'D_ieee33_tn_connection.csv identical {v9["tn_connection_identical"]}')
    v10 = v11 = None
    if version >= 4:
        v10 = v10_names(members, PRED, version)
        _ok(v10['holds'], f'V10 README names: stale a87e195 names in the generated half {v10["stale_names"]} (total '
                          f'{v10["stale_total"]}; {v10["csv_identifiers_masked"]} CSV identifiers masked); README = '
                          f'predecessor README with prose {v10["prose_file"]}, heading and the amendment mapping '
                          f'{v10["readme_equals_predecessor_mapped"]}; residue not in the check '
                          f'{v10["residual_old_names_not_in_check"]}')
        main9c_b = subprocess.run(['git', '-C', CLONE, 'show', f'{MAIN9C_REV}:main.tex'], capture_output=True).stdout
        v11 = v11_main9c(members, main9c_b, version)
        _ok(v11['holds'], f'V11 names vs main.tex at {MAIN9C_REV[:7]} (sha {v11["main_sha256"][:8]} = pinned '
                          f'{v11["main_sha_equal"]}): '
                          f'{ {k: (e["computed"], e["holds"]) for k, e in v11["expected_names"].items()} }; README '
                          f'typed names not in main {v11["typed_not_in_main"]}, numbers not in main '
                          f'{v11["numbers_not_in_main"]}; S references in main {v11["s_references_in_main"]}, README '
                          f'S-numbers {v11["s_numbers_in_readme"]}')
    v12 = None
    if version >= 5:
        v12 = v12_wording(members, PRED, version)
        _ok(v12['holds'], f'V12 README wording (Amendment 2 ruling 1): in the generated half {v12["absent_counts"]} '
                          f'(predecessor {v12["predecessor_absent_counts"]}; {v12["csv_identifiers_masked"]} CSV '
                          f'identifiers masked); stale names {v12["stale_names"]}; punctuation artefacts {v12["artefacts"]} '
                          f'vs predecessor {v12["artefacts_predecessor"]}, new {v12["artefacts_new"]}')
    # controls
    ctl = controls(E, BD, FZ, main_lines, w182d, sdir, members, version, rec, T2LINES, PRED)
    # guards
    g_fail = GUARD.verify(0) + A.GUARD.verify(0)
    _ok(not g_fail and not any(PICKLE_COUNTS.values()) and not any(A.PICKLE_COUNTS.values()),
        f'guards: {GUARD.counts} / W180a {A.GUARD.counts}; pickle {PICKLE_COUNTS} / {A.PICKLE_COUNTS}')
    result = {'stage': 'W188 (b) supplement verifier', 'supplement_dir': os.path.relpath(sdir, REPO),
              'zip': zinfo, 'zip_problems': zprobs, 'V1_frozen': {k: v for k, v in v1.items()},
              'V2_manuscript': v2, 'V3_budget': v3, 'V4_generator': v4, 'V5_case_files': v5, 'V6_printed': v6,
              'V7_readme': v7, 'V8_table2': v8, 'V9_predecessor': v9, 'V10_names': v10, 'V11_main9c': v11, 'V12_wording': v12,
              'capacity_years_checked': list(STATE['cap_years']),
              'controls': ctl, 'controls_all_caught': all(c['caught_exactly'] for c in ctl), 'n_controls': len(ctl),
              'guards': {'verifier': dict(GUARD.counts), 'w180a_module': dict(A.GUARD.counts), 'verify_0': g_fail,
                         'pickle': dict(PICKLE_COUNTS), 'pickle_w180a': dict(A.PICKLE_COUNTS)},
              'verifier_sha256': A._sha(os.path.join(MR, 'verify_supplement.py')),
              'git_head': A._git('rev-parse', 'HEAD'), 'failures': list(FAILS), 'verdict_pass': not FAILS}
    os.makedirs(odir, exist_ok=True)
    with open(out_json, 'x', encoding='utf-8') as h:
        h.write(GRIO.dumps(result, indent=1, sort_keys=True) + '\n')
    _log(f'wrote {out_json}')
    _log(f'VERDICT: {"PASS" if not FAILS else "FAIL"} ({len(FAILS)} failures)')
    return 0 if not FAILS else 3


if __name__ == '__main__':
    sys.exit(main())
