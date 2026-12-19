#!/usr/bin/env python3
"""Generate the machine-readable supplement (Addendum 89 ruling 8; Planner task W188 (b)). ZERO SOLVES.

WHAT IT WRITES. One deterministic zip, its hash inventory and a generation record, into a NEW directory:
    manuscript_review/supplement/                       (version 1; created if absent)
    manuscript_review/supplement_v<N>/                  (--force-new-version: the next free version N >= 2; it records
                                                         its predecessor's zip sha256)
``--out-dir DIR --force-new-version`` writes the next version's bytes (same version number and predecessor) into a
scratch DIR outside the repository, for the determinism check of a new version.
The directory must be absent or hold nothing but this generator's launch log ``gen_launch.log``; anything else is
refused (an existing supplement is never overwritten). ``--out-dir DIR`` writes a scratch copy OUTSIDE the repository
(used for the determinism check); inside the repository only the canonical / versioned directories are accepted.

ZIP CONTENTS (entries sorted; every entry dated 1980-01-01 00:00:00, mode 0644, ZIP_STORED -- no compressor in the
byte path, so the bytes do not depend on the zlib build):
  appendix_E/E20_comparisons.csv ... E24_gap_refused.csv   the full Tables E.20-E.24 of Appendix E
  appendix_E/E_table_notes.csv                             the numbers printed in the notes of E.20, E.22 and E.23
  appendix_E/E20_E21_groups.csv                            the group titles of E.20 / E.21 (LaTeX source, verbatim)
  appendices_B_D/*.csv                                     the Appendix B-D profiles and network tables, from the case
                                                           files under data/SRP1/
  README.md                                                the expert's prose (manuscript_review/supplement/
                                                           supplement_README_prose_v1.md for v2, _v2.md for v3
                                                           (Addendum 91 ruling 3), _v3.md from v4 on (Addendum 91
                                                           amendment; readme_prose_rel), prepended byte for
                                                           byte; Addendum 90 ruling 7 (iv)), then the generated section: the
                                                           rule parameters from the code / constants and the column
                                                           definitions generated from COLUMN_SPECS below. (v1 carried
                                                           README_PLACEHOLDER.md instead.) From v4 on, the table /
                                                           appendix names in the generated descriptions are the round-9c
                                                           manuscript's (V4_NAME_MAP, applied when the README is written;
                                                           COLUMN_SPECS itself keeps the a87e195 names, so v2 and v3
                                                           regenerate byte for byte). From v5 on (Amendment 2 to
                                                           Addendum 91, ruling 1), the parenthesised LaTeX labels are
                                                           removed and the V5_WORDING phrases replaced, in the
                                                           descriptions and in the "Files and columns" paragraph (v2-v4
                                                           regenerate byte for byte). CSV file names never change.
  The RES-capacity CSVs carry every case year 2025, 2028, 2030, 2031, 2034, 2035, 2037 (v2, Addendum 90 ruling 7
  (iii): the single-scenario years 2030 and 2035 added to v1's printed years).
  SHA256SUMS.txt                                           sha256 of every other entry
Outside the zip: ``supplement_v<N>_record.json`` (inventory of every entry and of the zip, input hashes, provenance,
guard counts), written through the shared writer gate_result_io.

HOW THE NUMBERS ARE OBTAINED (nothing is typed).
  * Appendix E: manuscript_review/gen_appE.py is EXECUTED (imported as a module, as verify_appE.py does) into a
    temporary file; its own row builders (e1_row / e2_row) and its generated LaTeX give every table cell. Each cell is
    the printed cell with the LaTeX markup removed: '---' -> empty, '$-$' -> '-', thousands separator '\\,' removed in
    numeric columns, the marks ($^{b}$, $^{f}$, $^{t}$, $^{s}$, $^{u}$, $^{n}$, $^{\\Delta}$, E.23's $^{b}$) moved to
    explicit yes/no columns. gen_appE.py reads export_W160/*.csv, which W160 generated from the frozen tables
    frozen_step6_tables_v1_590088fe.json.
  * Appendices B-D: the case files, read with production's own readers where production has one
    (shared_resources_planning._read_market_base_profiles, network_data._read_network_base_profiles) and with json for
    the network JSON files. Values are written at full precision (repr of the stored float; integers as integers).

GUARDS. SolveProfileGuard(permitted=()) is installed BEFORE any project import; pickle.load / pickle.loads are blocked
for the whole run; the guard is verified at exactly 0 solves / 0 process launches at the end. The run refuses to start
beside another copy of itself. Run it attached with both streams captured:
    mkdir manuscript_review/supplement && \\
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/gen_supplement.py \\
        > manuscript_review/supplement/gen_launch.log 2>&1
  version 2 (W189a, Addendum 90 ruling 7):
    mkdir manuscript_review/supplement_v2 && \\
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/gen_supplement.py \\
        --force-new-version > manuscript_review/supplement_v2/gen_launch.log 2>&1
  version 3 (W189a-v3, Addendum 91 ruling 3: README prose v2): the same command with supplement_v3.
  version 4 (W189a-v4, Addendum 91 amendment: README prose v3, round-9c names): the same command with supplement_v4.
  version 5 (W189a-v5, Amendment 2 to Addendum 91, ruling 1: description wording; prose v3): the same command with
    supplement_v5.
  version 6 (P5.15 S56 Sup-C, the author's order of 2026-12-07; main_v6): the same command with supplement_v6. A
    different product: the supplementary material as one LaTeX document. The eight section fragments of the committed
    parts (manuscript_review/supplement_v6_build/parts/inputs_v2 s1-s4, results_v2 s5-s8; V6_PART_DIRS), copied unchanged with the 12
    figures, plus a generated supplement.tex (title read from main.tex at the Overleaf clone), compiled with Tectonic
    (--only-cached, SOURCE_DATE_EPOCH fixed) to supplement.pdf; the data package SRP1_supplement_v6_<sha8>.zip holds the
    24 part CSVs, a generated README.md (columns from the parts' provenance) and SHA256SUMS.txt, built as above. The PDF
    is not in the zip. The section / table / figure map is read from the .aux, checked against a static count and
    against the manuscript's numbered citations; a terminology scan (with a negative control) covers supplement.tex,
    the fragments, the README and every CSV header. Writes out_dir/: supplement.tex, s1-s8.tex, figures/,
    supplement.pdf, logs/ (aux, TeX log, Tectonic stdout / stderr), the zip and supplement_v6_record.json.
  version 7 (P5.15 S56 Sup-v7, the author's order of 2026-12-07): the same command with supplement_v7. The v6 assembly
    (main_v6) on results_v3 (V_ASSEMBLY[7]): Table S12's "Where in the paper" column in the paper's section and table
    numbers at Overleaf 6ecb61b, the S8 pages with narrower side margins; the title and the numbered supplement
    references read at 6ecb61b, whose expected map adds Section S4 and Sections S6-S8. Version 6 keeps its own
    configuration (V_ASSEMBLY[6]), so it regenerates byte for byte.
  version 8 DRAFT (P5.15 S56 W-v8a, Overleaf 0094530): --v8-draft writes manuscript_review/supplement_v8_draft_0094530/
    (or --out-dir, scratch): main_v6 on inputs_v3 + results_v4 (V_ASSEMBLY[8]): nine fragments (S9 new), figures from
    both parts, the CSV set of v7 with the declared changes, renames and additions, the v8 term scan with its positive
    control on v7's TeX, Sections S1-S8 / Table S5 / Figures S1-S2 at v7's numbers, the record
    supplement_v8_draft_0094530_record.json with location_column_status (provisional). Never a version directory.
  version 8 DRAFT 2 (P5.15 S56 W-v8c, Overleaf 31667b4): --v8-draft-at 31667b4 writes
    manuscript_review/supplement_v8_draft2_31667b4/ (or --out-dir): main_v6 on inputs_v4 + results_v5
    (V_ASSEMBLY['8-draft2']): the author's S1 wording and S1_market_base_profiles.csv at 1x, Table S12's location form
    of author decision 2, the credit form of V in Table S16, the natural wording restored and the term scan narrowed
    to price-level phrases (positive control on v7's TeX, negative control on ordinary phrases), the record
    supplement_v8_draft2_31667b4_record.json (location_column_status provisional). --v8-draft is --v8-draft-at 0094530.
  version 8 DRAFT 3 (P5.15 S56 W-v8e, Overleaf 31667b4): --v8-draft-at 31667b4 --v8-rev 3 writes
    manuscript_review/supplement_v8_draft3_31667b4/ (or --out-dir): main_v6 on inputs_v5 + results_v6
    (V_ASSEMBLY['8-draft3']): rulings R1-R6 on the draft-2 report -- record_price_multiplier as a record-identifier
    lookup with its table in the README, ranges only for three or more consecutive tables, drafts 1 and 2 named in
    the record as superseded drafts (predecessor stays v7), the V columns of the S9 aging CSV described by form, the
    class-only statements of 4.6 and 5 located; record supplement_v8_draft3_31667b4_record.json.
  version 8 DRAFT 4 (P5.15 S56 W-v8f, Overleaf 31667b4): --v8-draft-at 31667b4 --v8-rev 4 writes
    manuscript_review/supplement_v8_draft4_31667b4/ (or --out-dir): main_v6 on inputs_v6 + results_v7
    (V_ASSEMBLY['8-draft4']): three further class-only statements located in Table S12, drafts 1-3 named as superseded,
    and the v7 -> v8 location map s12_location_map_v7_to_v8.csv in manuscript_review/supplement_v8_draft4_evidence/
    (scratch: <out-dir>_evidence/), checked against the draft-1 map's v8_no <-> v7_no correspondence.
  version 8 FINAL: --v8-final-at <commit> (one command) builds the results part at <commit> (supp6_results.py
    --v8-final-at, temporary directory), assembles exactly as draft 4 on inputs_v6 and that part, and writes
    manuscript_review/supplement_v8/ (or --out-dir) with the part copied to parts/results/, record
    supplement_v8_record.json (location_column_status "final -- Overleaf <commit>", predecessor v7, drafts 1-4 named as
    superseded) and the location map in manuscript_review/supplement_v8_final_evidence/ (scratch: <out-dir>_evidence/).
  version 9 DRAFT 1 (P5.15 S56 W-v9a, Overleaf 43f4a56; stage 1 of supplement v9): --v9-draft1-at 43f4a56 writes
    manuscript_review/supplement_v9_draft1_43f4a56/ (refused if it exists; or --out-dir, scratch): main_v6 on inputs_v7
    (supplement_v9_build/parts/inputs_v7, supp6_inputs.py --v9-draft1: the new S1-S4 text, every CSV and figure
    byte-identical to inputs_v6) and the committed v8 results part (supplement_v8/parts/results), with the new opening
    text (V_ASSEMBLY['9-draft1']); predecessor v8 (record, zip, PDF); every CSV, figure and s5-s9.tex checked equal to
    v8; record supplement_v9_draft1_43f4a56_record.json (draft). Launch:
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/gen_supplement.py \\
        --v9-draft1-at 43f4a56 > <evidence>/logs/gen_v9_draft1.stdout.log 2> <evidence>/logs/gen_v9_draft1.stderr.log
  version 9 DRAFT 2 (P5.15 S56 W-v9b, Overleaf 43f4a56; stage 2 of supplement v9): --v9-draft2-at 43f4a56 writes
    manuscript_review/supplement_v9_draft2_43f4a56/ (refused if it exists; or --out-dir, scratch): main_v6 on inputs_v7
    and the results part results_v8 (supplement_v9_build/parts/results_v8, supp6_results.py --v9-draft2: S5-S8 from the
    proposal JES_S5-S8, the Table S12 column "Related result" from s12_location_map_draft2_proposal.csv, the new
    S5_centralized_cost_check.csv), V_ASSEMBLY['9-draft2']; predecessor v8; figures and s9.tex checked equal to v8,
    s1-s4.tex and supplement.tex equal to draft 1; record supplement_v9_draft2_43f4a56_record.json (draft).
    ``--out-dir DIR --results-part PART`` assembles in scratch on a scratch results part. Launch:
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/gen_supplement.py \\
        --v9-draft2-at 43f4a56 > <evidence>/logs/gen_v9_draft2.stdout.log 2> <evidence>/logs/gen_v9_draft2.stderr.log
    Revision 2 (P5.15 S56 W-v9e; --v9-draft2-rev 2, the default): the same command on results_v8 as committed
    (supp6_results.py --v9-draft2 --v9-draft2-rev 2: map s12_location_map_draft2_final.csv, the D71 exception, the
    corrections C4-C8), V_ASSEMBLY['9-draft2r2']; the canonical build refuses TECTONIC_CACHE_DIR (canonical cache).
    --v9-draft2-rev 1 (W-v9b, scratch only: --out-dir --results-part) reproduces the proposal-map draft. W-v9f (TASKS
    93b00e14): S12 form {\\let\\bfseries\\relax\\ref{label}}, CSV tilde style, the strict same-plan boundary (S9 sentence,
    notes, provenance) and the S8 order wording (V9D2R2_FILE_TEXT); output manuscript_review/supplement_v9_draft2_43f4a56/.
    Revision 3 (P5.15 S56 W-v9g; --v9-draft2-rev 3; author order of 2026-12-19): the same command with --v9-draft2-rev 3
    on results_v9d2r3 (supp6_results.py --v9-draft2 --v9-draft2-rev 3: the author's numbering sentence, written_in_paper
    refreshed at 43f4a56 with the column paper_status, the D19 operand text), V_ASSEMBLY['9-draft2r3']; output
    manuscript_review/supplement_v9_draft2r3_43f4a56/ (refused if it exists); the record names revision 2 as
    v9.predecessor_revision. The default revision stays 2.
    Revision 4 (P5.15 S56 W-v9h; --v9-draft2-rev 4; author rulings of 2026-12-19 on revision 3): the same command with
    --v9-draft2-rev 4 on results_v9d2r4 (supp6_results.py --v9-draft2 --v9-draft2-rev 4: the relative_pct description,
    the D58-D60 comparison text, the numbering sentence in the S8 text introducing Table S12, the column v7_no removed
    from the S8 CSV), V_ASSEMBLY['9-draft2r4'] (the S8 file description "reported in the paper or in this supplement");
    output manuscript_review/supplement_v9_draft2r4_43f4a56/ (refused if it exists); the record names revision 3 as
    v9.predecessor_revision and keeps the D -> v7 mapping in v9_info (internal). The default revision stays 2.
  version 9 DRAFT 3 (P5.15 S56 W-v9d, Overleaf 43f4a56; stage 3 of supplement v9): --v9-draft3-at 43f4a56 writes
    manuscript_review/supplement_v9_draft3_43f4a56/ (refused if it exists; or --out-dir, scratch): main_v6 on inputs_v7
    and the results part results_v9d3 (supp6_results.py --v9-draft3: S9 from the proposal JES_S9 with the Planner
    corrections S3-C1 and S3-C2, the two 2 x 2 seasonal grids, the two hourly datasets), V_ASSEMBLY['9-draft3']: the
    opening with the added 0.75x sentence (supplement.tex = revision 4's with that one edit), s1-s4.tex = draft 1,
    s5-s8.tex = revision 4, every revision-4 CSV byte-identical plus the two new ones; record
    supplement_v9_draft3_43f4a56_record.json (draft) naming draft 2 revision 4 as v9.predecessor_revision. Launch:
    /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/gen_supplement.py \\
        --v9-draft3-at 43f4a56 > <evidence>/logs/gen_v9_draft3.stdout.log 2> <evidence>/logs/gen_v9_draft3.stderr.log
    Revision 2 (P5.15 S56 W-v9j; author rulings of 2026-12-19 on draft 3): --v9-draft3-at 43f4a56 --v9-draft3-rev 2
    on the results part results_v9d3r2 (supp6_results.py --v9-draft3 --v9-draft3-rev 2: s9.tex with the S3-C4 sentence
    and the two S3-C5 replacements, every other file of results_v9d3 byte for byte), V_ASSEMBLY['9-draft3r2'], into
    manuscript_review/supplement_v9_draft3r2_43f4a56/ (refused if it exists; or --out-dir, scratch); record
    supplement_v9_draft3r2_43f4a56_record.json naming draft 3 (revision 1) as v9.predecessor_revision; s1-s8.tex and
    supplement.tex checked equal to draft 3's, every CSV equal to draft 3's (none added). The default revision stays 1.
    Revision 3 = stage 3.5 (P5.15 S56 W-v9k; author order of 2026-12-19): --v9-draft3-at 43f4a56 --v9-draft3-rev 3 on
    the results part results_v9d3r3 (supp6_results.py --v9-draft3 --v9-draft3-rev 3: results_v9d3r2 byte for byte plus
    S8_comparison_inputs.csv from the source records), V_ASSEMBLY['9-draft3r3'], into
    manuscript_review/supplement_v9_draft3r3_43f4a56/ (refused if it exists; or --out-dir, scratch): the data archive
    adds that CSV and its README section (Files row, file block, quantity table and the formulas of the 17 comparisons,
    file_notes); s1-s9.tex and supplement.tex checked equal to revision 2's, the PDF and the .aux byte-identical to
    revision 2's (printed_as_record); record supplement_v9_draft3r3_43f4a56_record.json naming revision 2 as
    v9.predecessor_revision.
  ``--out-dir DIR --regenerate-version N`` (scratch only) writes version N (2 <= N < the latest committed version)
    again, with the committed record of N - 1 as its predecessor, exactly as its canonical run did: the byte-for-byte
    reproduction check of an earlier version (Sup-C2; the zip is compared with the committed one by the caller).
Exit: 0 = written and every check holds; 1 = precondition or guard fault (nothing written).
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from p513_solve_profile_guard import SolveProfileGuard  # noqa: E402  (pyomo only)

GUARD = SolveProfileGuard(permitted=(), label='W188b supplement generator (never solves)').install()

PICKLE_COUNTS = {'load': 0, 'loads': 0}


def _blocked_load(*_a, **_k):
    PICKLE_COUNTS['load'] += 1
    raise RuntimeError('gen_supplement: pickle.load called -- no model loads are permitted')


def _blocked_loads(*_a, **_k):
    PICKLE_COUNTS['loads'] += 1
    raise RuntimeError('gen_supplement: pickle.loads called -- no model loads are permitted')


pickle.load, pickle.loads = _blocked_load, _blocked_loads

import numpy as np  # noqa: E402
import gate_result_io as GRIO  # noqa: E402
import settling_criterion_v6 as SC6  # noqa: E402
import shared_resources_planning as SRP  # noqa: E402  (production reader: _read_market_base_profiles)
import network_data as ND  # noqa: E402  (production reader: _read_network_base_profiles)

pickle.load, pickle.loads = _blocked_load, _blocked_loads   # re-bound after the imports

# ======================================================================================================================
#  constants
# ======================================================================================================================
SCRIPT_REL = os.path.join('manuscript_review', 'gen_supplement.py')
MR = 'manuscript_review'
GEN_REL = os.path.join(MR, 'gen_appE.py')
APPX_REL = os.path.join(MR, 'appendixE_evaluation_record.tex')
EXPORT_DIR = os.path.join(MR, 'export_W160')
EXPORT_FILES = ('MANIFEST.md', 'README.md', 'README_v2_note.md', 'T1.csv', 'T1.tex', 'T10.csv', 'T10.tex', 'T2.csv',
                'T2.tex', 'T5.csv', 'T5.tex', 'T6.csv', 'T6.tex', 'T9.csv', 'T9.tex', 'paragraphs_v2.md')
FZ_REL = os.path.join('data', 'SRP1', 'Results', 'P515S53', 'w160_step6_frozen', 'frozen_step6_tables_v1_590088fe.json')
SPEC_V6_REL = os.path.join('data', 'SRP1', 'Results', 'P515S53', 'w142_resettle_v6',
                           'frozen_s53_resettle_spec_v6_96c23404.json')
CANONICAL_DIR = os.path.join(MR, 'supplement')
LAUNCH_LOG = 'gen_launch.log'
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
ZIP_MODE = 0o100644 << 16
NAME_STEM = 'SRP1_supplement'

DATA = os.path.join('data', 'SRP1')
MARKET_XLSX = os.path.join(DATA, 'MarketData', 'SRP1_market_data.xlsx')
TN = 'case9'
ADNS = (('case33_1', 5), ('case33_2', 7), ('case33_3', 9))      # (network, TN connection node): data/SRP1/SRP1.json
CONFIG_FILES = (os.path.join(DATA, 'SRP1.json'), os.path.join(DATA, 'SRP1_5x3y_1x1.json'))
PRINTED_YEARS = (2025, 2028, 2031, 2034, 2037)   # the capacity columns printed in Appendices C-D (multi-scenario years)
ALL_CASE_YEARS = (2025, 2028, 2030, 2031, 2034, 2035, 2037)   # SRP1.json and SRP1_5x3y_1x1.json years together
SINGLE_SCENARIO_YEARS = (2025, 2030, 2035)       # tab:res_capacity_summary (the paper's Table 2), SRP1_5x3y_1x1.json
RES_YEARS = ALL_CASE_YEARS   # capacity columns of the RES-generator CSVs (Addendum 90 ruling 7 (iii): 2030, 2035 added)
README_PROSE_REL = os.path.join(MR, 'supplement', 'supplement_README_prose_v1.md')   # Addendum 90 ruling 7 (iv)
README_PROSE_V2_REL = os.path.join(MR, 'supplement', 'supplement_README_prose_v2.md')   # Addendum 91 ruling 3
README_PROSE_V3_REL = os.path.join(MR, 'supplement', 'supplement_README_prose_v3.md')   # Addendum 91 amendment


def readme_prose_rel(version):
    """The expert prose prepended to README.md: prose v1 for supplement versions <= 2 (v2's bytes unchanged), prose v2
    for version 3 (W189a-v3, Addendum 91 ruling 3; v3's bytes unchanged), prose v3 from version 4 on (W189a-v4,
    Addendum 91 amendment)."""
    if version <= 2:
        return README_PROSE_REL
    return README_PROSE_V2_REL if version == 3 else README_PROSE_V3_REL


# The Addendum 91 amendment's mapping (a87e195 names -> the round-9c manuscript's), applied from supplement version 4 on
# to the generated description strings only (COLUMN_SPECS table / source text and column definitions), in this order
# (the two plural phrases before the single names). Literal replacements; the CSV file names (E20_..., appendices_B_D/)
# are identifiers and are not touched. 'Tables E.20 and E.21' is the plural form of the rows E.20 -> B.10, E.21 -> S4.
V4_NAME_MAP = (
    ('Tables E.20, E.22 and E.23', 'Tables B.10, B.11 and S5'),
    ('Tables E.20 and E.21', 'Tables B.10 and S4'),
    ('Table E.20', 'Table B.10'), ('Appendix E.2', 'Appendix B.2'),
    ('Table E.22', 'Table B.11'), ('Appendix E.4', 'Appendix B.3'),
    ('Table E.21', 'Table S4'), ('Appendix E.3', 'Table S4'),
    ('Table E.23', 'Table S5'), ('Appendix E.5', 'Table S5'),
    ('Table E.24', 'Table S6'), ('Appendix E.6', 'Table S6'),
    ('Fig. E.19', 'Fig. B.9'),
    ('Appendix E.7', 'Appendix B.4'),
    ('Appendix B (', 'Section S1 ('),
    ('Appendix C (', 'Section S2 ('),
    ('Appendix D (', 'Section S3 ('),
    ('Appendices C-D', 'Sections S2-S3'),
)


# Amendment 2 to Addendum 91, ruling 1: the wording of the generated description strings from supplement version 5 on,
# applied after V4_NAME_MAP (so the old strings below are the v4 forms). (b) every parenthesised LaTeX label is removed
# with the space before it (V5_LABEL_RX); then (a) and (c), literal replacements in this order. Nearest wording
# (ruling 1, last sentence): the generated text quotes "---" with double quotes, where the ruling writes '---', so the
# (a) entry matches and keeps the double quotes; the generated text writes "Sections S2-S3" with an ASCII hyphen (v4),
# where the ruling writes "S2–S3", so the (c) entry matches the hyphen form. The replacement strings are the ruling's,
# en dashes (U+2013) included. (d): the `table` column definitions ("E.20 or E.21", "E.20, E.22 or E.23") are untouched.
# Three strings as re-ruled by the expert (2026-11-12, relayed by the author): "Case-data values" lower-case after the
# semicolon; the capacity-column entry also consumes the leading "single-scenario year; " so the phrase appears once;
# reported_start reads "mark b of Table S5: ..." (Table S5's mark b is the reported start, not the budget mark).
V5_LABEL_RX = re.compile(r' \((?:fig|tab|app):[^()]*\)')
V5_WORDING = (
    ('(Appendix E) printed "---"', '(evaluation-record files, Tables B.10, B.11 and S4–S6) printed "---"'),   # (a)
    ('Appendix E amounts', 'Evaluation-record amounts'),                                                         # (a)
    ('Appendix B-D values', 'case-data values (Sections S1–S3)'),                                            # (a)
    ('single-scenario year; not printed in Sections S2-S3',
     "the single-scenario years of the manuscript's Table 2; the remaining columns are the multi-scenario years"),  # (c)
    ('printed mark b of Table S5', 'mark b of Table S5'),                                                         # (c)
    ('Table S6 itself prints no mark', 'Table S6 carries the mark in its over_budget column'),                   # (c)
)


def description_names(version, hits, labels_removed=None):
    """The renaming applied to a generated description string: identity for versions <= 3, V4_NAME_MAP from 4 on, and
    from 5 on also the Amendment 2 wording (labels removed, then V5_WORDING). hits: occurrences replaced per map /
    wording entry; labels_removed: the labels removed (v >= 5); both recorded."""
    def rename(s):
        if version < 4:
            return s
        for old, new in V4_NAME_MAP:
            n = s.count(old)
            if n:
                s = s.replace(old, new)
                hits[old] = hits.get(old, 0) + n
        if version < 5:
            return s
        found = V5_LABEL_RX.findall(s)
        if found:
            s = V5_LABEL_RX.sub('', s)
            if labels_removed is not None:
                labels_removed.extend(x.strip() for x in found)
        for old, new in V5_WORDING:
            n = s.count(old)
            if n:
                s = s.replace(old, new)
                hits[old] = hits.get(old, 0) + n
        return s
    return rename
README_NAME = 'README.md'


def year_role(y):
    if y in SINGLE_SCENARIO_YEARS and y in PRINTED_YEARS:
        return 'single- and multi-scenario year'
    if y in SINGLE_SCENARIO_YEARS:
        return 'single-scenario year (tab:res_capacity_summary); not printed in Appendices C-D'
    return 'multi-scenario year'


HOURS = [f'h{h:02d}' for h in range(24)]
GEN_TYPE_LABEL = {'WIND': 'Wind', 'PV': 'Solar PV'}       # the labels printed in the RES-generator tables
BUS_TYPE_LABEL = {3: 'Ref.', 1: 'PQ'}                       # the labels printed in tab:cs1_ieee33_buses


def net_json(net, year):
    return os.path.join(DATA, net, f'{net}_{year}.json')


def net_xlsx(net):
    return os.path.join(DATA, net, f'{net}_operational_data.xlsx')


# ======================================================================================================================
#  column specifications -- the README's column definitions are generated from these, and the verifier checks every
#  CSV header against them. (name, unit, definition)
# ======================================================================================================================
YN = 'yes / no'
COLUMN_SPECS = {
    'appendix_E/E20_comparisons.csv': {
        'table': 'Table E.20 (tab:appE_claims): every pairwise comparison of the record',
        'source': 'gen_appE.py e1_row over gen_appE.E1, from export_W160/T1.csv and T10.csv',
        'columns': [
            ('no', '', 'row number of Table E.20'),
            ('group', '', 'row group (a)-(d) of Table E.20; titles in E20_E21_groups.csv'),
            ('comparison', '', 'the comparison as printed (plan node: MVA/MWh; "->" from the smaller to the larger plan)'),
            ('claim_id', '', 'claim identifier in the frozen tables (export_W160 T1.csv / T10.csv column "claim")'),
            ('claim_source', '', 'export table the row is read from: T1 (gross and net) or T10 (gross only)'),
            ('eval_ref', '', 'reference evaluation: row number of Table E.21 (E21_evaluations.csv "no")'),
            ('eval_ref_cell', '', 'cell identifier of the reference evaluation (E21_evaluations.csv "cell_id")'),
            ('eval_ref_uncertified', YN, 'printed mark u: the reference evaluation is uncertified'),
            ('eval_ref_flagged', YN, 'printed mark f: the reference evaluation is a flagged certificate (turning point at a non-clean cycle)'),
            ('eval_other', '', 'other evaluation: row number of Table E.21'),
            ('eval_other_cell', '', 'cell identifier of the other evaluation'),
            ('eval_other_uncertified', YN, 'printed mark u on the other evaluation'),
            ('eval_other_flagged', YN, 'printed mark f on the other evaluation'),
            ('delta_gross_kEUR', 'k EUR', 'Delta on Q, the gross operational cost, contracted interface settlement excluded (sign convention per group)'),
            ('threshold_or_bar_kEUR', 'k EUR', 'determinacy threshold max(3b, 2 tau) between certified evaluations, or the uncertified bar 3 max(|gap|, |slack|)'),
            ('multiple_gross', '', '|Delta gross| / threshold or bar'),
            ('verdict_gross', '', 'det. = determinate; w.r. = within resolution; w.b. = within the uncertified bar'),
            ('delta_net_kEUR', 'k EUR', 'Delta net of the terminal salvage credit; empty: not evaluated net'),
            ('multiple_net', '', '|Delta net| / the same threshold or bar; empty: not evaluated net'),
            ('verdict_net', '', 'verdict of the net difference (abbreviations as verdict_gross); empty: not evaluated net'),
            ('over_budget', YN, 'printed mark b: the comparison involves an investment above the 1 M EUR budget (a valuation probe outside the admissible set)'),
            ('over_budget_plans', '', 'the plan(s) carrying the mark b, "node: MVA/MWh", separated by "; "'),
            ('increment_row', YN, 'printed mark Delta: the increase of value - I from the smaller to the larger plan'),
            ('not_unit_neighbour', YN, 'printed mark n: not a unit neighbour of the returned plan'),
            ('bitwise_twin_row', YN, 'printed mark t: the row uses the bitwise twin of evaluation 2'),
        ]},
    'appendix_E/E21_evaluations.csv': {
        'table': 'Table E.21 (tab:appE_evaluations): every recourse evaluation the comparisons use',
        'source': 'gen_appE.py e2_row over gen_appE.G, from export_W160/T2.csv',
        'columns': [
            ('no', '', 'evaluation number (row of Table E.21)'),
            ('group', '', 'row group (a)-(f) of Table E.21; titles in E20_E21_groups.csv'),
            ('cell_id', '', 'cell identifier in the frozen tables (export_W160 T2.csv column "cell")'),
            ('eval_key', '', 'evaluation key prefix (instance identifier; full key in the frozen JSON)'),
            ('candidate_key', '', 'candidate (investment vector) key prefix'),
            ('plan', '', 'investment plan, node: converter rating MVA / energy capacity MWh; "x = 0": no storage'),
            ('year', '', 'installation year; empty for the plan without storage'),
            ('condition', '', 'flexibility-price multiplier m (base: m = 1) or ageing calibration'),
            ('status', '', 'cert. / cert., osc. / cert., mon. (certified on the oscillatory or monotone branch), the cause that left the evaluation uncertified (gap clause, lapse reset, growth test), or superseded'),
            ('flagged', YN, 'printed mark f: flagged certificate (a turning point at a non-clean cycle)'),
            ('bitwise_twin', YN, 'printed mark t: bitwise twin of evaluation 2'),
            ('superseded', YN, 'printed mark s: superseded by evaluation 15'),
            ('over_budget', YN, 'printed mark b: investment above the 1 M EUR budget (valuation probe outside the admissible set)'),
            ('k0', 'cycle', 'first residual pass; empty: not tabulated'),
            ('kstar_or_end', 'cycle', 'certification cycle k*, or the cycle at which an uncertified evaluation stopped'),
            ('range_over_tau', '', 'range of Q over the certifying window / tau (certified evaluations)'),
            ('band_kEUR', 'k EUR', 'band b that enters the determinacy threshold (certified evaluations)'),
            ('gap_kEUR', 'k EUR', 'magnitude of the priced interface-consensus gap (uncertified evaluations)'),
            ('slack_kEUR', 'k EUR', 'magnitude of the settling slack (uncertified evaluations)'),
            ('non_clean_cycles_after_k0', 'cycles', 'cycles after k0 with a local solve that was not clean'),
            ('replay_bitwise_through', 'cycle', 'last cycle a repeated evaluation replayed its earlier record bitwise'),
            ('rule', '', 'run: the certification rule was applied in the run; record: applied to the committed record of an earlier run; empty: superseded'),
        ]},
    'appendix_E/E22_neighbours.csv': {
        'table': 'Table E.22 (tab:appE_neighbours): neighbours of the plan without storage re-evaluated under the certification rule',
        'source': 'gen_appE.py generated table, from export_W160/T5.csv (single nodes) and T1.csv (pairs)',
        'columns': [
            ('nodes', '', 'node(s) carrying the smallest unit, 0.25 MVA / 0.5 MWh'),
            ('year', '', 'installation year'),
            ('eval', '', 'evaluation number (Table E.21)'),
            ('cell_id', '', 'cell identifier of the evaluation'),
            ('delta_kEUR', 'k EUR', 'Delta = F(x) - F(0), gross operational cost, contracted interface settlement excluded'),
            ('threshold_kEUR', 'k EUR', 'determinacy threshold'),
            ('multiple', '', '|Delta| / threshold (every difference is determinate)'),
        ]},
    'appendix_E/E23_benchmark.csv': {
        'table': 'Table E.23 (tab:appE_benchmark): static no-reverse-flow arrangements at the plan without storage, by solver start',
        'source': 'gen_appE.py generated table, from export_W160/T6.csv',
        'columns': [
            ('arrangement', '', 'Coordinated, Passive NRF or Price-taker NRF'),
            ('start', '', 'solver start: cold (default), perturbed, warm (from the certified coordinated evaluation); empty for the coordinated row'),
            ('reported_start', YN, 'printed mark b of Table E.23: the start reported in the main-text benchmark table (not the budget mark)'),
            ('Q_kEUR', 'k EUR', 'Q, gross operational cost, contracted interface settlement excluded, after the consistency pass'),
            ('nrf_exceedances_n', 'network-hours', 'network-hours (of 864) whose interface flow exceeds the no-reverse-flow limit'),
            ('nrf_largest_excess_pu', 'p.u.', 'largest exceedance'),
            ('consistency_pass_kEUR', 'k EUR', 'change of Q from the first phase to the consistency pass'),
            ('curtailment_TN_GWh', 'GWh', 'TN renewable curtailment, day-weighted over the horizon, first phase'),
            ('curtailment_DN_GWh', 'GWh', 'DN renewable curtailment, day-weighted over the horizon, first phase'),
        ]},
    'appendix_E/E24_gap_refused.csv': {
        'table': 'Table E.24 (tab:appE_gap): evaluations refused by the gap clause, and two others for comparison',
        'source': 'gen_appE.py generated table, from export_W160/T9.csv',
        'columns': [
            ('eval', '', 'evaluation number (Table E.21)'),
            ('cell_id', '', 'cell identifier of the evaluation'),
            ('plan', '', 'investment plan, as in Table E.21'),
            ('year', '', 'installation year'),
            ('condition', '', 'flexibility-price multiplier or "base"'),
            ('cause', '', 'cause that left the evaluation uncertified'),
            ('over_budget', YN, 'investment above the 1 M EUR budget: the over_budget flag of the same evaluation in E21_evaluations.csv (Table E.24 itself prints no mark)'),
            ('gap_kEUR', 'k EUR', 'priced interface-consensus gap t_sum at the cap (signed)'),
            ('share_n5_pct', '%', 'split of the gap at interface node 5; empty: not recorded'),
            ('share_n7_pct', '%', 'split of the gap at interface node 7; empty: not recorded'),
            ('share_n9_pct', '%', 'split of the gap at interface node 9; empty: not recorded'),
            ('pf_primal_residual_ratio', '', 'power-flow primal residual over its tolerance, last cycle; empty: not recorded'),
            ('lapse_resets', 'cycle', 'cycles of the lapse resets; empty: none'),
        ]},
    'appendix_E/E_table_notes.csv': {
        'table': 'Numbers printed in the notes of Tables E.20, E.22 and E.23',
        'source': 'gen_appE.py note variables (r3, r26, sup, coord, bests), from export_W160/T1.csv, T5.csv and T6.csv',
        'columns': [
            ('table', '', 'E.20, E.22 or E.23'),
            ('item', '', 'item identifier'),
            ('value', '', 'the number (or list) as printed in the note'),
            ('unit', '', 'unit of the value'),
            ('description', '', 'what the value is'),
        ]},
    'appendix_E/E20_E21_groups.csv': {
        'table': 'Group titles of Tables E.20 and E.21',
        'source': 'gen_appE.E1 and gen_appE.G (LaTeX source, verbatim)',
        'columns': [
            ('table', '', 'E.20 or E.21'),
            ('group', '', 'group letter'),
            ('title_latex', '', 'the group title as LaTeX source, verbatim from gen_appE.py'),
        ]},
    'appendices_B_D/B_market_prices.csv': {
        'table': 'Appendix B (fig:cs3_market_prices): wholesale energy and flexibility market price profiles, base year 2025',
        'source': f'{MARKET_XLSX}, sheets Energy and Flexibility (production reader shared_resources_planning._read_market_base_profiles)',
        'columns': [('price', '', 'energy (sheet Energy) or flexibility (sheet Flexibility)'),
                    ('season', '', 'representative day'),
                    ('scenario', '', 'base-profile scenario of the case file')]
                   + [(h, 'as stored', f'price at hour {int(h[1:])}, as stored in the case file') for h in HOURS]},
    'appendices_B_D/C_tn_res_generators.csv': {
        'table': 'Appendix C (tab:cs3_tn_res_generators): TN RES generator locations and installed capacities',
        'source': f'{DATA}/case9/case9_<year>.json, generators of type WIND / PV, field Pmax, years {list(RES_YEARS)}',
        'columns': [('generator_id', '', 'gen_id'), ('node_id', '', 'bus'), ('type', '', 'Wind or Solar PV (type WIND / PV)')]
                   + [(f'capacity_{y}_MW', 'MW', f'installed capacity in {y} (Pmax of case9_{y}.json); {year_role(y)}')
                      for y in RES_YEARS]},
    'appendices_B_D/C_tn_res_profiles.csv': {
        'table': 'Appendix C (fig:cs3_tn_res_scenarios_2025): TN RES generation base profiles',
        'source': f'{net_xlsx(TN)}, sheet Pg (production reader network_data._read_network_base_profiles)',
        'columns': [('gen_type', '', 'PV or Wind'), ('season', '', 'representative day'),
                    ('scenario', '', 'base-profile scenario of the case file')]
                   + [(h, 'p.u. of installed capacity', f'available generation at hour {int(h[1:])}, as stored') for h in HOURS]},
    'appendices_B_D/D_ieee33_buses.csv': {
        'table': 'Appendix D (tab:cs1_ieee33_buses): IEEE 33-bus test system, bus data (identical in the three ADNs and in every case year)',
        'source': f'{net_json("case33_1", 2025)}, nodes',
        'columns': [('bus_id', '', 'bus_i'), ('bus_type_code', '', 'type (3: reference, 1: PQ)'),
                    ('bus_type', '', 'Ref. or PQ, as printed'), ('g_pu', 'p.u.', 'Gs'), ('b_pu', 'p.u.', 'Bs'),
                    ('v_base_kV', 'kV', 'baseKV'), ('v_max_pu', 'p.u.', 'Vmax'), ('v_min_pu', 'p.u.', 'Vmin')]},
    'appendices_B_D/D_ieee33_branches.csv': {
        'table': 'Appendix D (tab:cs1_ieee33_branches): IEEE 33-bus test system, branch data (branch 1 is the interface transformer)',
        'source': f'{net_json("case33_1", 2025)} transformers + lines (r, x, b, rating); rating also from case33_2 and case33_3',
        'columns': [('branch_id', '', 'branch_id'), ('element', '', 'transformer or line'),
                    ('from_bus', '', 'fbus'), ('to_bus', '', 'tbus'), ('r_pu', 'p.u.', 'r'), ('x_pu', 'p.u.', 'x'),
                    ('b_sh_pu', 'p.u.', 'b'),
                    ('rating_adn_node5_MVA', 'MVA', 'rating in case33_1 (ADN at TN node 5; the printed column)'),
                    ('rating_adn_node7_MVA', 'MVA', 'rating in case33_2 (ADN at TN node 7)'),
                    ('rating_adn_node9_MVA', 'MVA', 'rating in case33_3 (ADN at TN node 9)')]},
    'appendices_B_D/D_ieee33_tn_connection.csv': {
        'table': 'Appendix D (tab:cs1_ieee33_generators): TN connection data (the reference generator of each ADN)',
        'source': 'data/SRP1/case33_<k>/case33_<k>_2025.json, generator of type REF',
        'columns': [('adn_node', '', 'TN node the ADN connects to'), ('network', '', 'case file'),
                    ('generator_id', '', 'gen_id'), ('node_id', '', 'bus'), ('p_max_MW', 'MW', 'Pmax'),
                    ('p_min_MW', 'MW', 'Pmin'), ('q_max_MVAr', 'MVAr', 'Qmax'), ('q_min_MVAr', 'MVAr', 'Qmin'),
                    ('v_set_pu', 'p.u.', 'Vg')]},
    'appendices_B_D/D_ieee33_loads.csv': {
        'table': 'Appendix D (tab:cs1_ieee33_loads): IEEE 33-bus test system, load data',
        'source': (f'{net_json("case33_1", 2025)} loads (bus); data/SRP1/case33_<k>/case33_<k>_operational_data.xlsx, sheet '
                   'Characterization (FL Ratio, identical in the three ADNs; Pc, Qc per ADN)'),
        'columns': [('load_id', '', 'load_id'), ('bus_id', '', 'bus'),
                    ('fl_ratio', 'fraction', 'FL Ratio (printed in %)')]
                   + [c for _n, k in ADNS for c in (
                       (f'pc_base_adn_node{k}_MW', 'MW', f'Pc of the ADN at TN node {k} (base active load; not printed)'),
                       (f'qc_base_adn_node{k}_MVAr', 'MVAr', f'Qc of the ADN at TN node {k} (base reactive load; not printed)'))]},
    'appendices_B_D/D_adn_res_generators.csv': {
        'table': 'Appendix D (tab:cs3_adn_node_5/7/9_res_generators): ADN RES generator locations and installed capacities',
        'source': f'data/SRP1/case33_<k>/case33_<k>_<year>.json, generators of type WIND / PV, field Pmax, years {list(RES_YEARS)}',
        'columns': [('adn_node', '', 'TN node the ADN connects to'), ('network', '', 'case file'),
                    ('generator_id', '', 'gen_id'), ('node_id', '', 'bus'), ('type', '', 'Wind or Solar PV')]
                   + [(f'capacity_{y}_MW', 'MW', f'installed capacity in {y}; {year_role(y)}') for y in RES_YEARS]},
    'appendices_B_D/D_adn_res_profiles.csv': {
        'table': 'Appendix D (fig:cs3_adn_node_5/7/9_res_scenarios_2025): ADN RES generation base profiles',
        'source': 'data/SRP1/case33_<k>/case33_<k>_operational_data.xlsx, sheet Pg',
        'columns': [('adn_node', '', 'TN node the ADN connects to'), ('network', '', 'case file'),
                    ('gen_type', '', 'PV or Wind'), ('season', '', 'representative day'),
                    ('scenario', '', 'base-profile scenario of the case file')]
                   + [(h, 'p.u. of installed capacity', f'available generation at hour {int(h[1:])}, as stored') for h in HOURS]},
    'appendices_B_D/D_adn_load_profiles.csv': {
        'table': 'Appendix D (fig:cs3_adn_node_5/7/9_load_scenarios_2025): ADN load base profiles',
        'source': 'data/SRP1/case33_<k>/case33_<k>_operational_data.xlsx, sheets Pc and Qc',
        'columns': [('adn_node', '', 'TN node the ADN connects to'), ('network', '', 'case file'),
                    ('quantity', '', 'Pc (active) or Qc (reactive), the sheet'), ('load_id', '', 'LoadID'),
                    ('season', '', 'representative day'), ('scenario', '', 'base-profile scenario of the case file')]
                   + [(h, 'p.u. of the base load', f'multiplier of the load base value at hour {int(h[1:])}, as stored') for h in HOURS]},
    'appendices_B_D/D_adn_flexibility_profiles.csv': {
        'table': 'Appendix D (fig:cs3_adn_node_5/7/9_flexibility): ADN flexible-load profiles',
        'source': 'data/SRP1/case33_<k>/case33_<k>_operational_data.xlsx, sheet Flex',
        'columns': [('adn_node', '', 'TN node the ADN connects to'), ('network', '', 'case file'),
                    ('type', '', 'Flexible Load / Maximum Flexible Load / Minimum Flexible Load, [MW]'),
                    ('season', '', 'representative day'), ('scenario', '', 'base-profile scenario of the case file')]
                   + [(h, 'MW', f'value at hour {int(h[1:])}, as stored') for h in HOURS]},
}


# ======================================================================================================================
#  helpers
# ======================================================================================================================
def _log(msg):
    print(f'[gen_supplement] {msg}', flush=True)


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha(rel):
    with open(os.path.join(REPO, rel), 'rb') as h:
        return _sha_bytes(h.read())


def _git(*args, cwd=REPO):
    return subprocess.run(['git', *args], capture_output=True, text=True, cwd=cwd).stdout.strip()


def _committed_clean(rel):
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', rel], capture_output=True, text=True,
                             cwd=REPO).returncode == 0
    return tracked and _git('status', '--porcelain', '--', rel) == ''


def other_copies(script_name):
    """Other python processes running this script (W180a form: the interpreter is argv[0], the script in argv[1:3])."""
    out = subprocess.run(['ps', '-Ao', 'pid=,args='], capture_output=True, text=True).stdout
    me = os.getpid()
    hits = []
    for ln in out.splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) < 2 or int(parts[0]) == me:
            continue
        argv = parts[1].split()
        if argv and 'python' in os.path.basename(argv[0]) and any(a.endswith(script_name) for a in argv[1:3]):
            hits.append(ln.strip())
    return hits


def fmt(v):
    """A case-file value at full precision: integers as integers, floats as repr (shortest round-trip)."""
    if isinstance(v, (bool, np.bool_)):
        raise TypeError(f'boolean value {v!r} in a case-file column')
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            raise ValueError(f'non-finite case-file value {v!r}')
        return repr(f)
    if isinstance(v, str):
        return v
    raise TypeError(f'unexpected case-file value {v!r} ({type(v).__name__})')


MARK_RX = re.compile(r'\$\^\{(\\Delta|[a-z])\}\$')


def marks_of(s):
    return [m.replace('\\Delta', 'Delta') for m in MARK_RX.findall(s)]


def unmark(s):
    return MARK_RX.sub('', s).strip()


TEX_LEFT = re.compile(r'[\\$^{}~&]')


def plain_text(s):
    """A printed text cell without its LaTeX markup (marks removed beforehand)."""
    t = s.strip()
    if t == '---':
        return ''
    t = t.replace('$\\boldsymbol{x}=\\boldsymbol{0}$', 'x = 0')
    t = t.replace('$\\to$', '->')
    t = t.replace('$-$', '-')
    t = t.replace('\\,\\%', ' %').replace('\\%', '%')
    t = re.sub(r'(?<=\d)\\,(?=\d{3})', ',', t)       # 8\,000 -> 8,000
    t = t.replace('\\ ', ' ')
    t = re.sub(r'\$(m=[0-9.]+)\$', r'\1', t)
    if TEX_LEFT.search(t):
        raise ValueError(f'LaTeX left in a text cell: {s!r} -> {t!r}')
    return t


def plain_num(s):
    """A printed numeric cell: '---' -> '', '$-$' -> '-', thousands '\\,' removed; must parse as a number."""
    t = s.strip()
    if t == '---':
        return ''
    t = t.replace('$-$', '-').replace('\\,', '')
    float(t)
    if TEX_LEFT.search(t):
        raise ValueError(f'LaTeX left in a numeric cell: {s!r}')
    return t


def yn(b):
    return 'yes' if b else 'no'


def row_cells(line):
    t = line.strip()
    if t.endswith('\\\\'):
        t = t[:-2]
    return [c.strip() for c in re.split(r'(?<!\\)&', t)]


def tabular_rows(lines, label):
    """Data rows of a tabular from its label: the lines after the first \\midrule up to \\end{tabular}, ending in \\\\."""
    i0 = next(i for i, ln in enumerate(lines) if f'\\label{{{label}}}' in ln)
    i1 = next(i for i in range(i0, len(lines)) if '\\end{tabular}' in lines[i])
    mid = next(i for i in range(i0, i1) if lines[i].strip() == '\\midrule')
    return [lines[i] for i in range(mid + 1, i1)
            if lines[i].strip() not in ('\\midrule', '\\bottomrule') and lines[i].strip().endswith('\\\\')], (i0, i1)


def csv_bytes(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n', quoting=csv.QUOTE_MINIMAL)
    w.writerow(header)
    for r in rows:
        if len(r) != len(header):
            raise RuntimeError(f'row width {len(r)} != header width {len(header)}: {r!r}')
        w.writerow(r)
    return buf.getvalue().encode('utf-8')


# ======================================================================================================================
#  Appendix E (gen_appE.py executed, never edited)
# ======================================================================================================================
def run_gen_appE():
    """Execute gen_appE.py as a module (as verify_appE.py does), writing its LaTeX into a temporary directory."""
    tmpdir = tempfile.mkdtemp(prefix='w188b_gen_appE_')
    target = os.path.join(tmpdir, 'appE.tex')
    argv0 = list(sys.argv)
    buf = io.StringIO()
    spec = importlib.util.spec_from_file_location('gen_appE_for_supplement', os.path.join(REPO, GEN_REL))
    g = importlib.util.module_from_spec(spec)
    sys.argv = [os.path.join(REPO, GEN_REL), target]
    try:
        with contextlib.redirect_stdout(buf):
            spec.loader.exec_module(g)
    finally:
        sys.argv = argv0
    with open(target, 'rb') as h:
        tex = h.read()
    os.remove(target)
    os.rmdir(tmpdir)
    return g, tex, buf.getvalue()


def build_appendix_E(g, tex):
    lines = tex.decode('utf-8').split('\n')
    line_set = set(lines)
    inv = {v: k for k, v in g.ID.items()}
    out = {}

    # ---- E.20 (rows from gen_appE.e1_row over gen_appE.E1)
    rows, no = [], 0
    for gi, (title, items) in enumerate(g.E1):
        grp = re.match(r'\(([a-d])\)', title).group(1)
        for desc, claim, src in items:
            no += 1
            ln = g.e1_row(no, desc, claim, src)
            if ln not in line_set:
                raise RuntimeError(f'E.20 row {no}: e1_row output not found in the generated LaTeX')
            c = row_cells(ln)
            if len(c) != 10 or int(c[0]) != no:
                raise RuntimeError(f'E.20 row {no}: {len(c)} cells')
            dmarks = marks_of(c[1])
            if set(dmarks) - {'b', 'Delta', 'n', 't'}:
                raise RuntimeError(f'E.20 row {no}: unexpected marks {dmarks}')
            node = re.match(r'\s*(\d+):', unmark(c[1]))
            frags = re.findall(r'([0-9.]+/[0-9.]+)\$\^\{b\}\$', c[1])
            ob_plans = '; '.join(f'{node.group(1)}: {f}' for f in frags) if frags else ''
            ev = [x.strip() for x in c[2].split('/')]
            (ea, ma), (eb, mb) = [(unmark(x), marks_of(x)) for x in ev]
            for m in ma + mb:
                if m not in ('u', 'f'):
                    raise RuntimeError(f'E.20 row {no}: unexpected eval mark {m}')
            rows.append([str(no), grp, plain_text(unmark(c[1])), claim, src,
                         ea, inv[int(ea)], yn('u' in ma), yn('f' in ma),
                         eb, inv[int(eb)], yn('u' in mb), yn('f' in mb),
                         plain_num(c[3]), plain_num(c[4]), plain_num(c[5]), plain_text(c[6]),
                         plain_num(c[7]), plain_num(c[8]), plain_text(c[9]),
                         yn('b' in dmarks), ob_plans, yn('Delta' in dmarks), yn('n' in dmarks), yn('t' in dmarks)])
    if no != 58:
        raise RuntimeError(f'E.20: {no} rows, expected 58')
    out['appendix_E/E20_comparisons.csv'] = rows

    # ---- E.21 (rows from gen_appE.e2_row over gen_appE.G)
    rows = []
    for title, items in g.G:
        grp = re.match(r'\(([a-f])\)', title).group(1)
        for cell, plan, year, cond in items:
            ln = g.e2_row(cell, plan, year, cond)
            if ln not in line_set:
                raise RuntimeError(f'E.21 {cell}: e2_row output not found in the generated LaTeX')
            c = row_cells(ln)
            if len(c) != 14 or inv[int(c[0])] != cell:
                raise RuntimeError(f'E.21 {cell}: bad row')
            pm, sm = marks_of(c[1]), marks_of(c[4])
            if set(pm) - {'b'} or set(sm) - {'f', 't', 's'} or set(marks_of(''.join(c[2:4] + c[5:]))):
                raise RuntimeError(f'E.21 {cell}: unexpected marks {pm} {sm}')
            t2 = g.T2[cell]
            rows.append([c[0], grp, cell, t2['eval key'], t2['candidate key'], plain_text(unmark(c[1])),
                         plain_num(c[2]), plain_text(c[3]), plain_text(unmark(c[4])),
                         yn('f' in sm), yn('t' in sm), yn('s' in sm), yn('b' in pm),
                         plain_num(c[5]), plain_num(c[6]), plain_num(c[7]), plain_num(c[8]), plain_num(c[9]),
                         plain_num(c[10]), plain_num(c[11]), plain_num(c[12]), plain_text(c[13])])
    if [int(r[0]) for r in rows] != list(range(1, 62)):
        raise RuntimeError('E.21: rows are not 1..61')
    out['appendix_E/E21_evaluations.csv'] = rows
    ob_by_eval = {int(r[0]): r[12] for r in rows}

    # ---- E.22 (generated table)
    trs, _ = tabular_rows(lines, 'tab:appE_neighbours')
    rows = []
    for ln in trs:
        c = row_cells(ln)
        if len(c) != 6 or marks_of(ln):
            raise RuntimeError(f'E.22: bad row {ln!r}')
        rows.append([plain_text(c[0]), plain_num(c[1]), c[2], inv[int(c[2])], plain_num(c[3]), plain_num(c[4]),
                     plain_num(c[5])])
    if len(rows) != 8:
        raise RuntimeError(f'E.22: {len(rows)} rows')
    out['appendix_E/E22_neighbours.csv'] = rows

    # ---- E.23 (generated table)
    trs, (_i0, i1_23) = tabular_rows(lines, 'tab:appE_benchmark')
    rows, arm = [], None
    for ln in trs:
        c = row_cells(ln)
        if len(c) != 8 or set(marks_of(''.join([c[0]] + c[2:]))):
            raise RuntimeError(f'E.23: bad row {ln!r}')
        arm = c[0] or arm
        sm = marks_of(c[1])
        if set(sm) - {'b'}:
            raise RuntimeError(f'E.23: unexpected marks {sm}')
        start = plain_text(unmark(c[1]))
        rows.append([plain_text(arm), start, yn('b' in sm) if start else ''] + [plain_num(x) for x in c[2:]])
    if len(rows) != 7:
        raise RuntimeError(f'E.23: {len(rows)} rows')
    out['appendix_E/E23_benchmark.csv'] = rows

    # ---- E.24 (generated table)
    trs, _ = tabular_rows(lines, 'tab:appE_gap')
    rows = []
    for ln in trs:
        c = row_cells(ln)
        if len(c) != 11 or marks_of(ln):
            raise RuntimeError(f'E.24: bad row {ln!r}')
        ev = int(c[0])
        rows.append([c[0], inv[ev], plain_text(c[1]), plain_num(c[2]), plain_text(c[3]), plain_text(c[4]),
                     ob_by_eval[ev], plain_num(c[5]), plain_num(c[6]), plain_num(c[7]), plain_num(c[8]),
                     plain_num(c[9]), plain_text(c[10])])
    if len(rows) != 9:
        raise RuntimeError(f'E.24: {len(rows)} rows')
    out['appendix_E/E24_gap_refused.csv'] = rows

    # ---- notes: the numbers gen_appE.py prints in the notes of E.20, E.22 and E.23 (its own variables)
    note20 = next(ln for ln in lines if 'In the uncertified form, row~3 has a bar of' in ln)
    note22 = next(ln for ln in lines if 'superseded first certificate of the 2025 node-5 neighbour' in ln)
    note23 = next(lines[i] for i in range(i1_23, i1_23 + 8) if '\\textit{Note:}' in lines[i])
    bp, bt, co, sup, r3, r26 = (g.bests['passive NRF'], g.bests['price-taker NRF'], g.coord, g.sup, g.r3, g.r26)
    notes = [
        ('E.20', 'row3_uncertified_form_bar_kEUR', r3['uncertified form beside: bar (k€)'], 'k EUR',
         'row 3 (evaluation 4 flagged) in the uncertified form: bar', note20),
        ('E.20', 'row3_uncertified_form_multiple', r3['uncertified form beside: ×'], '',
         'row 3 in the uncertified form: |Delta| / bar (determinate)', note20),
        ('E.20', 'row26_uncertified_form_bar_kEUR', r26['uncertified form beside: bar (k€)'], 'k EUR',
         'row 26 (evaluation 38 flagged) in the uncertified form: bar', note20),
        ('E.20', 'row26_uncertified_form_multiple', r26['uncertified form beside: ×'], '',
         'row 26 in the uncertified form: |Delta| / bar (determinate)', note20),
        ('E.22', 'eval16_superseded_delta_kEUR', sup['M gross (k€)'], 'k EUR',
         'the superseded first certificate of the 2025 node-5 neighbour (evaluation 16): Delta', note22),
        ('E.22', 'eval16_superseded_multiple', sup['×'], '', 'evaluation 16: |Delta| / threshold', note22),
        ('E.23', 'spread_passive_kEUR', bp['band (k€)'], 'k EUR', 'spread of Q over the three starts, passive NRF', note23),
        ('E.23', 'spread_price_taker_kEUR', bt['band (k€)'], 'k EUR', 'spread of Q over the three starts, price-taker NRF', note23),
        ('E.23', 'coordinated_reproducibility_band_kEUR', co['band (k€)'], 'k EUR',
         'reproducibility band of the coordinated evaluation', note23),
        ('E.23', 'sweep_passive_blocks_tn_cannot_accept', bp['sweep: blocks TN cannot accept (of 12)'], 'blocks of 12',
         'no interface rule, cold start, passive: blocks in which the TN cannot accept the DN exchange', note23),
        ('E.23', 'sweep_passive_hours', bp['sweep: hours'], 'h', 'the same, hours', note23),
        ('E.23', 'sweep_passive_failing_blocks', bp['sweep: failing blocks'], '', 'the same, blocks ("; "-separated)', note23),
        ('E.23', 'sweep_price_taker_blocks_tn_cannot_accept', bt['sweep: blocks TN cannot accept (of 12)'], 'blocks of 12',
         'no interface rule, cold start, price-taker: blocks in which the TN cannot accept the DN exchange', note23),
        ('E.23', 'sweep_price_taker_hours', bt['sweep: hours'], 'h', 'the same, hours', note23),
        ('E.23', 'sweep_price_taker_failing_blocks', bt['sweep: failing blocks'], '', 'the same, blocks ("; "-separated)', note23),
    ]
    rows = []
    for t, item, val, unit, desc, note in notes:
        shown = val.replace('; ', ', ') if item == 'sweep_price_taker_failing_blocks' else val
        if not val or shown not in note:
            raise RuntimeError(f'note value {t} {item} = {val!r} not printed in its note')
        rows.append([t, item, val, unit, desc])
    out['appendix_E/E_table_notes.csv'] = rows

    # ---- group titles (verbatim LaTeX source)
    rows = [['E.20', re.match(r'\(([a-d])\)', t).group(1), t] for t, _ in g.E1]
    rows += [['E.21', re.match(r'\(([a-f])\)', t).group(1), t] for t, _ in g.G]
    out['appendix_E/E20_E21_groups.csv'] = rows
    return out


# ======================================================================================================================
#  Appendices B-D (case files)
# ======================================================================================================================
def _hours_of(df, first_hour_col):
    cols = list(df.columns)[first_hour_col:]
    if [int(c) for c in cols] != list(range(24)):
        raise RuntimeError(f'hour columns are not 0..23: {cols}')
    return cols


def _json(rel):
    with open(os.path.join(REPO, rel), encoding='utf-8') as h:
        return json.load(h)


def build_appendices_B_D():
    out, sources, checks = {}, set(), {}

    # ---- B: market prices
    mk = SRP._read_market_base_profiles(os.path.join(REPO, MARKET_XLSX))
    sources.add(MARKET_XLSX)
    rows = []
    for price, key in (('energy', 'energy'), ('flexibility', 'flexibility')):
        df = mk[key]
        if list(df.columns)[:2] != ['Season', 'Scenario']:
            raise RuntimeError(f'market sheet {key}: columns {list(df.columns)[:2]}')
        hc = _hours_of(df, 2)
        for r in df.itertuples(index=False):
            rr = list(r)
            rows.append([price, fmt(rr[0]), fmt(rr[1])] + [fmt(v) for v in rr[2:2 + len(hc)]])
    out['appendices_B_D/B_market_prices.csv'] = rows

    # ---- network JSON: read every case year; the network tables must be identical across years
    nets = {n: {y: _json(net_json(n, y)) for y in ALL_CASE_YEARS} for n in [TN] + [a for a, _ in ADNS]}
    for n in nets:
        for y in ALL_CASE_YEARS:
            sources.add(net_json(n, y))
    for n in nets:
        base = nets[n][2025]
        for y in ALL_CASE_YEARS:
            d = nets[n][y]
            for k in ('nodes', 'loads', 'lines') + (('transformers',) if n != TN else ()):
                if d[k] != base[k]:
                    raise RuntimeError(f'{n} {y}: {k} differs from 2025')
    checks['network_tables_identical_across_case_years'] = {'years': list(ALL_CASE_YEARS), 'holds': True}

    # ---- C: TN RES generators and profiles
    def res_rows(n):
        ids = [g['gen_id'] for g in nets[n][2025]['generators'] if g['type'] in GEN_TYPE_LABEL]
        rr = []
        for gid in ids:
            per_year = []
            for y in RES_YEARS:
                gg = [g for g in nets[n][y]['generators'] if g['gen_id'] == gid]
                if len(gg) != 1:
                    raise RuntimeError(f'{n} {y}: generator {gid} found {len(gg)} times')
                per_year.append(gg[0])
            if len({(g['bus'], g['type']) for g in per_year}) != 1:
                raise RuntimeError(f'{n}: generator {gid} changes bus or type across years')
            g0 = per_year[0]
            rr.append([fmt(gid), fmt(g0['bus']), GEN_TYPE_LABEL[g0['type']]] + [fmt(g['Pmax']) for g in per_year])
        return rr
    out['appendices_B_D/C_tn_res_generators.csv'] = res_rows(TN)

    opd = {n: ND._read_network_base_profiles(os.path.join(REPO, net_xlsx(n))) for n in [TN] + [a for a, _ in ADNS]}
    for n in opd:
        sources.add(net_xlsx(n))

    def prof_rows(df, n_keys):
        hc = _hours_of(df, n_keys)
        return [[fmt(v) for v in list(r)[:n_keys]] + [fmt(v) for v in list(r)[n_keys:n_keys + len(hc)]]
                for r in df.itertuples(index=False)]
    out['appendices_B_D/C_tn_res_profiles.csv'] = prof_rows(opd[TN]['pg'], 3)

    # ---- D: the IEEE 33-bus tables (from case33_1; the other two ADNs checked equal, ratings / TN connection per ADN)
    a1 = nets['case33_1'][2025]
    for n, _k in ADNS[1:]:
        d = nets[n][2025]
        for k in ('nodes', 'loads', 'lines'):
            if d[k] != a1[k]:
                raise RuntimeError(f'{n}: {k} differs from case33_1')
        t0, t1 = d['transformers'], a1['transformers']
        if len(t0) != 1 or {k: v for k, v in t0[0].items() if k != 'rating'} != {k: v for k, v in t1[0].items() if k != 'rating'}:
            raise RuntimeError(f'{n}: transformer differs from case33_1 beyond its rating')
    out['appendices_B_D/D_ieee33_buses.csv'] = [
        [fmt(b['bus_i']), fmt(b['type']), BUS_TYPE_LABEL[b['type']], fmt(b['Gs']), fmt(b['Bs']), fmt(b['baseKV']),
         fmt(b['Vmax']), fmt(b['Vmin'])] for b in a1['nodes']]
    br = [('transformer', x) for x in a1['transformers']] + [('line', x) for x in a1['lines']]
    br.sort(key=lambda t: t[1]['branch_id'])
    if [x['branch_id'] for _e, x in br] != list(range(1, len(br) + 1)):
        raise RuntimeError('branch ids are not 1..N')
    rating = {}
    for n, k in ADNS:
        d = nets[n][2025]
        rating[k] = {x['branch_id']: x['rating'] for x in d['transformers'] + d['lines']}
    out['appendices_B_D/D_ieee33_branches.csv'] = [
        [fmt(x['branch_id']), e, fmt(x['fbus']), fmt(x['tbus']), fmt(x['r']), fmt(x['x']), fmt(x['b'])]
        + [fmt(rating[k][x['branch_id']]) for _n, k in ADNS] for e, x in br]
    rows = []
    for n, k in ADNS:
        ref = [g for g in nets[n][2025]['generators'] if g['type'] == 'REF']
        if len(ref) != 1:
            raise RuntimeError(f'{n}: {len(ref)} REF generators')
        g0 = ref[0]
        rows.append([str(k), n, fmt(g0['gen_id']), fmt(g0['bus']), fmt(g0['Pmax']), fmt(g0['Pmin']), fmt(g0['Qmax']),
                     fmt(g0['Qmin']), fmt(g0['Vg'])])
    out['appendices_B_D/D_ieee33_tn_connection.csv'] = rows
    chars = {}
    for n, k in ADNS:
        ch = opd[n]['characterization']
        if list(ch.columns)[:4] != ['LoadID', 'Pc', 'Qc', 'FL Ratio']:
            raise RuntimeError(f'{n}: Characterization columns {list(ch.columns)[:4]}')
        chars[k] = {int(r[0]): r for r in ch.itertuples(index=False)}   # r[0] LoadID, r[1] Pc, r[2] Qc, r[3] FL Ratio
    fl = {k: {lid: float(r[3]) for lid, r in chars[k].items()} for k in chars}
    if not (fl[5] == fl[7] == fl[9]):
        raise RuntimeError('FL Ratio differs between the ADNs')
    rows = []
    for ld in a1['loads']:
        lid = ld['load_id']
        r1 = chars[5][lid]
        row = [fmt(lid), fmt(ld['bus']), fmt(r1[3])]
        for _n, k in ADNS:
            row += [fmt(chars[k][lid][1]), fmt(chars[k][lid][2])]
        rows.append(row)
    if sorted(int(r[0]) for r in rows) != sorted(chars[5]):
        raise RuntimeError('loads in the JSON and in Characterization differ')
    out['appendices_B_D/D_ieee33_loads.csv'] = rows

    rows = []
    for n, k in ADNS:
        rows += [[str(k), n] + r for r in res_rows(n)]
    out['appendices_B_D/D_adn_res_generators.csv'] = rows
    rows = []
    for n, k in ADNS:
        rows += [[str(k), n] + r for r in prof_rows(opd[n]['pg'], 3)]
    out['appendices_B_D/D_adn_res_profiles.csv'] = rows
    rows = []
    for n, k in ADNS:
        for q, key in (('Pc', 'pc'), ('Qc', 'qc')):
            df = opd[n][key]
            if list(df.columns)[:3] != ['LoadID', 'Season', 'Scenario']:
                raise RuntimeError(f'{n} {key}: columns')
            rows += [[str(k), n, q] + r for r in prof_rows(df, 3)]
    out['appendices_B_D/D_adn_load_profiles.csv'] = rows
    rows = []
    for n, k in ADNS:
        df = opd[n]['flex']
        if list(df.columns)[:3] != ['Type', 'Season', 'Scenario']:
            raise RuntimeError(f'{n} flex: columns')
        rows += [[str(k), n] + r for r in prof_rows(df, 3)]
    out['appendices_B_D/D_adn_flexibility_profiles.csv'] = rows
    for f in CONFIG_FILES:
        sources.add(f)
    for f in CONFIG_FILES:
        cfg = _json(f)
        got = [(d['name'], d['connection_node_id']) for d in cfg['DistributionNetworks']]
        if got != [(n, k) for n, k in ADNS] or cfg['TransmissionNetwork']['name'] != TN \
                or cfg['MarketData'] != os.path.basename(MARKET_XLSX):
            raise RuntimeError(f'{f}: network / market file mapping differs from ADNS / TN / MARKET_XLSX')
    checks['adn_to_tn_node_mapping_from_configs'] = {'files': list(CONFIG_FILES), 'mapping': [list(x) for x in ADNS],
                                                     'holds': True}
    return out, sorted(sources), checks


# ======================================================================================================================
#  README placeholder (generated from COLUMN_SPECS and from the code's constants)
# ======================================================================================================================
def readme(g, version):
    """README.md: the expert's prose (readme_prose_rel(version), byte for byte, Addendum 90 ruling 7 (iv)) followed by the
    generated section (rule parameters from the code, column definitions from COLUMN_SPECS). Replaces v1's
    README_PLACEHOLDER.md; the prose is prepended unchanged, never edited here."""
    prose_rel = readme_prose_rel(version)
    with open(os.path.join(REPO, prose_rel), 'rb') as h:
        prose = h.read()
    hits, labels_removed = {}, []
    nm = description_names(version, hits, labels_removed)
    if not prose.endswith(b'\n') or b'PLACEHOLDER' in prose:
        raise RuntimeError(f'{prose_rel}: does not end in a newline, or carries a placeholder mark')
    spec6 = _json(SPEC_V6_REL)
    pmax = sorted({c['declaration']['settling_rule']['p_max'] for c in spec6['cells'].values()})
    if len(pmax) != 1:
        raise RuntimeError(f'P_MAX not unique in the v6 spec: {pmax}')
    consts = SC6.constants(pmax[0])
    fz = _json(FZ_REL)
    rules = sorted({r['rule'] for r in g.T1.values()} | {r['rule'] for r in g.T10.values()})
    L = []
    P = L.append
    P('')
    P(f'## Generated section (supplement version {version})')
    P('')
    P('Generated by `manuscript_review/gen_supplement.py`: the parameters below are read from the code and the frozen '
      'tables, and the column definitions from the generator\'s own column specifications, against which the verifier '
      'checks every CSV header. Nothing in this section is typed by hand except the column descriptions in the '
      'generator.')
    P('')
    P('## Acceptance-rule parameters (read from the code)')
    P('')
    P(f'- `settling_criterion_v6.TAU` = {SC6.TAU!r} EUR (formula: {consts["TAU"]["formula"]}); printed 4,539.07 EUR.')
    P(f'- frozen tables `constants.TAU` = {fz["constants"]["TAU"]!r} EUR; `constants.TWO_TAU` = '
      f'{fz["constants"]["TWO_TAU"]!r} EUR.')
    P('- Q: gross operational cost, contracted interface settlement excluded.')
    P(f'- frozen tables `objective_convention`: "{fz["objective_convention"]}"')
    P(f'- Stop rule: `settling_criterion_v6` (VERSION {SC6.VERSION}); P_MAX = {pmax[0]} cycles, read from '
      f'`{SPEC_V6_REL}` (every cell declares `settling_rule.p_max` = {pmax[0]}).')
    def _numeric(x):
        if isinstance(x, bool):
            return False
        if isinstance(x, (int, float)):
            return True
        return isinstance(x, dict) and bool(x) and all(_numeric(y) for y in x.values())
    other = []
    for k in sorted(consts):
        v = consts[k]
        val = v.get('value') if isinstance(v, dict) else v
        form = v.get('formula') if isinstance(v, dict) else ''
        if not _numeric(val):
            other.append(k)
            continue
        if not isinstance(form, str):
            form = f'sources: settling_criterion_v6.constants({pmax[0]})["{k}"]["formula"]'
        P(f'- `{k}` = `{json.dumps(val, sort_keys=True)}` -- {form}')
    P(f'- Non-numeric entries of `settling_criterion_v6.constants({pmax[0]})` (rule definitions, see the code): '
      f'{", ".join(other)}.')
    P(f'- Determinacy rules as recorded in the export (`rule` column of T1 / T10): {"; ".join(rules)}.')
    P('')
    P('## Files and columns')
    P('')
    preamble = ('Empty CSV cell: not applicable, not recorded, or (Appendix E) printed "---". Booleans: yes / no. '
                'Appendix E amounts are in k EUR as printed (rounded per export_W160/README.md); Appendix B-D values '
                'are at the full precision of the case files.')
    P(nm(preamble) if version >= 5 else preamble)      # Amendment 2 ruling 1 (a): reworded from v5 on only
    for f in sorted(COLUMN_SPECS):
        s = COLUMN_SPECS[f]
        P('')
        P(f'### `{f}`')
        P('')
        P(f'{nm(s["table"])}. Source: {nm(s["source"])}.')
        P('')
        P('| column | unit | definition |')
        P('|---|---|---|')
        for name, unit, dfn in s['columns']:
            P(f'| `{name}` | {unit} | {nm(dfn)} |')
    P('')
    P('## Profiles: the base profiles of the case files')
    P('')
    P('The profile files carry the base profiles stored in the case files, not scenario curves: production samples the '
      'synthetic scenarios from these base profiles (network_data.generate_*_profiles, shared_resources_planning._'
      'generate_market_price_scenarios), and the supplement does not carry the sampled curves.')
    P('')
    return prose + ('\n'.join(L) + '\n').encode('utf-8'), _sha_bytes(prose), hits, labels_removed


# ======================================================================================================================
#  zip
# ======================================================================================================================
def build_zip(members):
    """members: {name: bytes}. Deterministic: sorted names, fixed date, fixed mode, ZIP_STORED."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as z:
        for name in sorted(members):
            zi = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = ZIP_MODE
            zi.create_system = 3
            z.writestr(zi, members[name])
    return buf.getvalue()


# ======================================================================================================================
#  version 6 (P5.15 S56 Sup-C, the author's order of 2026-12-07): the supplementary material as ONE LaTeX document
#  (sections S1-S8, compiled to supplement.pdf) plus its data package (the 24 CSVs, README.md, SHA256SUMS.txt).
#  Versions <= 5 never reach this code: main() dispatches on the version number after resolve_out_dir, so v2-v5
#  regenerate byte for byte. The section fragments, figures and CSVs are the committed parts of Sup-A (inputs, S1-S4)
#  and Sup-B (results, S5-S8), copied unchanged; nothing here edits them. Table / figure / section numbers are read
#  from the compiled .aux and checked against a static count of the fragments.
# ======================================================================================================================
V6_PARTS = os.path.join(MR, 'supplement_v6_build', 'parts')
# Sup-C2 (Planner ruling (a), fix at the writer): the parts re-emitted by their fixed builders into NEW directories --
# inputs_v2 (euro sign in S1-S4, figure legend = the drawing), results_v2 (the S7 closing quote). The first builds,
# parts/inputs (d906a2f9) and parts/results (3dd2f21c), are kept unchanged and are no longer read.
V6_PART_DIRS = {'inputs': 'inputs_v2', 'results': 'results_v2'}
V6_PART_SUPERSEDED = {'inputs': 'inputs', 'results': 'results'}
V6_FRAGMENTS = (('inputs', 's1.tex'), ('inputs', 's2.tex'), ('inputs', 's3.tex'), ('inputs', 's4.tex'),
                ('results', 's5.tex'), ('results', 's6.tex'), ('results', 's7.tex'), ('results', 's8.tex'))
V6_EXPECTED_COUNTS = {'section': 8, 'table': 12, 'figure': 12, 'csv': 24}   # Sup-A: 4 tables, 12 figures; Sup-B: 8 tables
V6_TEX, V6_PDF, V6_LOG_DIR, V6_FIG_DIR = 'supplement.tex', 'supplement.pdf', 'logs', 'figures'
TECTONIC = '/opt/homebrew/bin/tectonic'
V6_SOURCE_DATE_EPOCH = '315532800'      # 1980-01-01 00:00:00 UTC, the date of every zip entry
V6_OVERFULL_LIMIT_PT = 10.0
MS_CLONE = os.path.join('manuscript', '6a67305f25e8348fb71380c3')     # the Overleaf clone, read only (git show)
MS_PARTS_REV = '15a7c1d'      # the manuscript revision the parts were built against
MS_CURRENT_REV = 'f836bf5'    # the Overleaf HEAD at assembly: title and supplement references read here
V6_MS_CITED = {('section', 'S1'): 'sec:supp-s1', ('section', 'S2'): 'sec:supp-s2', ('section', 'S3'): 'sec:supp-s3',
               ('table', 'S5'): 'tab:supp-benchmark-starts'}    # what the manuscript's numbered citations must resolve to
# The assembly of each LaTeX version: part directories, the manuscript revision whose title and numbered supplement
# references are read, the expected reference map, the superseded part directories (recorded, not read), the stage.
# Version 7 (Sup-v7, the author's order of 2026-12-07): results_v3 (Table S12 locations as the paper's section and
# table numbers at 6ecb61b, S8 page layout); 6ecb61b cites Section S4 (main.tex l. 2198) and Sections S6, S7, S8
# (l. 2211) besides v6's four. Version 6 is unchanged, so --regenerate-version 6 reproduces it.
V_ASSEMBLY = {
    6: {'parts': V6_PART_DIRS, 'ms_rev': MS_CURRENT_REV, 'cited': V6_MS_CITED, 'superseded': V6_PART_SUPERSEDED,
        'stage': 'P5.15 S56 Sup-C: supplement v6 assembly (LaTeX document S1-S8 + data package), the author\'s order '
                 'of 2026-12-07'},
    7: {'parts': {'inputs': 'inputs_v2', 'results': 'results_v3'}, 'ms_rev': '6ecb61b',
        'cited': {**V6_MS_CITED, ('section', 'S4'): 'sec:supp-s4', ('section', 'S6'): 'sec:supp-screening',
                  ('section', 'S7'): 'sec:supp-record', ('section', 'S8'): 'sec:supp-pairs'},
        'superseded': {'inputs': 'inputs', 'results': 'results_v2'}, 'csv_as_predecessor': True,
        'stage': 'P5.15 S56 Sup-v7: supplement v7 assembly (v6 on results_v3: Table S12 locations as the paper\'s '
                 'section and table numbers at Overleaf 6ecb61b, S8 page layout), the author\'s order of 2026-12-07'}}
V6_TABLE_CSV_EXTRA = {'tab:supp-numerical-settings': 'S4_numerical_settings.csv'}   # its plain-text form (Sup-A note)
V6_UNIT_SUFFIX = (('_eur', 'EUR'), ('_pct', '%'), ('_GWh', 'GWh'), ('_MWh', 'MWh'), ('_kW', 'kW'), ('_MVA', 'MVA'),
                  ('_MW', 'MW'), ('_h', 'h'))    # results-part columns carry no unit field: unit from the name suffix
V6_FILE_TEXT = {      # what each file is (one sentence each; the columns come from the parts' provenance)
    'S1_market_base_profiles.csv': 'Base profiles of the data: three hourly price profiles per price (wholesale '
                                   'energy, flexibility procurement) and season, 2025, from which the market scenarios '
                                   'are generated.',
    'S1_market_growth_rates.csv': 'Annual growth rates of the wholesale energy and flexibility prices, applied from '
                                  '2025.',
    'S1_market_scenarios.csv': 'The three market scenarios (with their probabilities) and the expected profiles of the '
                               'wholesale energy and data-based flexibility prices, for every representative year and '
                               'day.',
    'S2_tn_generators.csv': 'Generators of the TN: node, type and installed capacity in each representative year.',
    'S2_tn_res_base_profiles.csv': 'Base profiles of the data: three profiles of available generation per unit of '
                                   'installed capacity per technology and season.',
    'S2_tn_res_scenarios.csv': 'Available generation of every TN RES generator in the three operation scenarios and '
                               'the expected profile, for every representative year and day.',
    'S3_adn_res_generators.csv': 'RES generators of the three ADNs: bus, type and installed capacity in each '
                                 'representative year.',
    'S3_adn_loads.csv': 'Loads of the ADNs: bus, flexible-load ratio (identical in the three ADNs) and the base active '
                        'and reactive load in each ADN.',
    'S3_adn_growth_rates.csv': 'Annual growth rates of the static demand and of the flexible demand of each ADN, '
                               'applied from 2025.',
    'S3_adn_res_base_profiles.csv': 'Base profiles of the data: three profiles of available RES generation per unit of '
                                    'installed capacity per ADN, technology and season.',
    'S3_adn_load_base_profiles.csv': 'Base profiles of the data: three hourly active and reactive load multipliers '
                                     'per ADN, load and season.',
    'S3_adn_flexibility_base_profiles.csv': 'Base profiles of the data: three profiles of the ADN-level flexible-load '
                                            'profile and of the upward and downward flexibility limits per ADN and '
                                            'season.',
    'S3_adn_res_scenarios.csv': 'Available generation of every ADN RES generator in the three operation scenarios and '
                                'the expected profile, for every representative year and day.',
    'S3_adn_demand_scenarios.csv': 'Active and reactive demand and upward and downward flexibility limits of every ADN '
                                   'load in the three operation scenarios and the expected profile, for every '
                                   'representative year and day.',
    'S3_ieee33_buses.csv': 'Bus data of the IEEE 33-bus system on which the three ADNs are based.',
    'S3_ieee33_branches.csv': 'Branch data of the IEEE 33-bus system, with the thermal rating of each branch in each '
                              'ADN.',
    'S3_ieee33_tn_connection.csv': 'Interface of each ADN with the TN: bus, power limits and voltage set point of the '
                                   'interface (reference) generator.',
    'S4_numerical_settings.csv': 'The numerical settings of the evaluations in plain text, with the values of the '
                                 'expected-profile evaluations and of the evaluations under the scenario set.',
    'S5_coordination_benchmark_starts.csv': 'Coordination benchmark: operating cost per arrangement and solver start, '
                                            'increase over coordinated operation and curtailed renewable energy.',
    'S5_coordination_benchmark_networks.csv': 'Coordination benchmark by network: operating cost of the TN model and '
                                              'of the three DN models, and the TN and DN parts of each cost increase.',
    'S6_screening_data_based_prices.csv': 'Screening results at the data-based prices, at the stopping-rule depth: '
                                          'plan, investment cost, evaluated cost, difference from the plan without '
                                          'storage, range, error allowance and class.',
    'S6_screening_twice_data_based_prices.csv': 'Screening results at twice the data-based prices (same columns).',
    'S7_evaluation_record.csv': 'Evaluation record: every evaluation continued to 300 coordination cycles '
                                '(expected-profile model and full scenario set), with its costs, numerical acceptance '
                                'terms and evaluation limits.',
    'S8_pairwise_comparisons.csv': 'Every difference reported in the paper, in order of first appearance: operands, '
                                   'value from the records, resolution terms and class.',
}
V6_FRONT_MATTER = (
    'This document is the supplementary material of the paper. '
    'Sections~\\ref{sec:supp-s1}--\\ref{sec:supp-s3} give the data of the case study: the market prices, the '
    'transmission network and the active distribution networks, each with the three scenarios and the expected '
    'profiles used in the planning search. Section~\\ref{sec:supp-s4} lists the numerical settings of the evaluations. '
    'Section~\\ref{sec:supp-benchmark} gives the coordination benchmark per solver start, '
    'Section~\\ref{sec:supp-screening} the screening results at the data-based prices and at twice these prices, '
    'Section~\\ref{sec:supp-record} the record of every evaluation continued to 300 coordination cycles, and '
    'Section~\\ref{sec:supp-pairs} every difference reported in the paper with its operands, numerical resolution '
    'terms and class. Sections, tables and figures of this supplement are numbered with the prefix~S; all other '
    'references are to the paper.\n\n'
    'The machine-readable data behind every table and figure are provided as CSV files, at full precision, in the '
    'accompanying data archive: the base profiles, growth rates, and scenario and expected profiles of all '
    'representative years, the network data, the numerical settings, and the benchmark, screening, evaluation-record '
    'and comparison tables. The archive also contains a README that describes every file and column with its unit, '
    'and a SHA-256 inventory of every file.\n')
V6_README_CONVENTIONS = (
    '- CSV files: UTF-8, comma-separated, one header row; text fields that contain a comma are quoted. An empty cell '
    'means not applicable or not recorded.',
    '- Numbers are given at full precision (the shortest decimal form of the stored double-precision value); the '
    'tables of the supplementary material round them.',
    '- Costs follow the convention of the paper: F = I + Q - C_Salvage, in EUR of total discounted planning cost over '
    'the 15-year horizon at a discount rate of 2 %, unless a file or column states otherwise (the printed tables give '
    'k EUR). I is the expected discounted '
    'investment cost, Q the evaluated expected discounted operating cost with the interface settlement excluded, and '
    'C_Salvage the terminal credit. For the evaluations re-optimized without the terminal credit, F = I + Q.',
    '- Section S5 (coordination benchmark) was evaluated with the formulation of the original submission, for a single '
    'realization of the market and operation scenarios (draw 0), at the data-based prices and without shared storage. '
    'Its Q is the operating cost only (no investment, no terminal credit); its costs are not comparable with those of '
    'Sections S6 to S8.',
    '- Price multiplier: the flexibility price as a multiple of the data-based prices.',
    '- Profiles: scenario_1 to scenario_3 are the three scenarios of the scenario set, each with probability 1/3; '
    'expected is their probability-weighted mean, used by the expected-profile model. Base profiles are the profiles '
    'of the data from which the scenarios are generated; they are not model scenarios.',
    '- Season: the representative day of the season. Hourly columns h00 to h23 give the value at hours 0 to 23.',
    '- Quantities in p.u. are on the power base of the network model (column base_MVA where given).',
    '- Plans: converter rating (MVA) / energy capacity (MWh) at a node in an installation year; cohorts of one plan '
    'are joined by +.',
)
V6_QP_TOKEN = re.compile(r"\\.|``|''|[()]")
V6_QP_PLANTS = ("None = No aging; ``no credit = re-optimized (then $F$).", 'a (b', 'a) b', "``a (b'' c)", "x'' y")
V6_TOK = re.compile(r'\\(section|caption|label|includegraphics|begin|end)(\[[^\]]*\])?\{')
V6_AUX_RX = re.compile(r'^\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{([^}]*)\}', re.M)
V6_MS_REF_RX = re.compile(r'(Sections?|Tables?|Figures?|Fig\.)~(S\d+)')
V6_KIND_WORD = {'Section': 'section', 'Sections': 'section', 'Table': 'table', 'Tables': 'table', 'Figure': 'figure',
                'Figures': 'figure', 'Fig.': 'figure'}


def v6_brace(s, i):
    """The content of the brace group whose '{' is at s[i - 1]; returns (content, index after the closing brace)."""
    depth, j = 1, i
    while depth:
        c = s[j]
        if c == '\\':
            j += 2
            continue
        depth += {'{': 1, '}': -1}.get(c, 0)
        j += 1
    return s[i:j - 1], j


def v6_structure(fragment, tex):
    """Sections, tables and figures of one fragment, in source order: kind, title / caption, label, graphics file.
    Continuation captions (\\caption[]{...} of a longtable) are skipped; a label binds to the last item without one."""
    items, env, cur, graphic, stray = [], None, None, None, []
    for m in V6_TOK.finditer(tex):
        cmd, opt = m.group(1), m.group(2)
        arg, _ = v6_brace(tex, m.end())
        if cmd == 'section':
            cur = {'kind': 'section', 'text': arg, 'label': None, 'fragment': fragment}
            items.append(cur)
        elif cmd == 'begin' and arg in ('table', 'longtable', 'figure'):
            env, cur, graphic = ('figure' if arg == 'figure' else 'table'), None, None
        elif cmd == 'end' and arg in ('table', 'longtable', 'figure'):
            env, cur = None, None
        elif cmd == 'includegraphics':
            graphic = arg
        elif cmd == 'caption' and env and opt != '[]':
            cur = {'kind': env, 'text': arg, 'label': None, 'fragment': fragment,
                   **({'file': graphic} if env == 'figure' else {})}
            items.append(cur)
        elif cmd == 'label':
            if cur is not None and cur['label'] is None:
                cur['label'] = arg
                cur = None
            else:
                stray.append(arg)
    return items, stray


def v6_quote_paren_faults(tex):
    """Unbalanced LaTeX quotes (``...'') and parentheses, line by line, in nesting order: a closer must match the last
    opener of its line and every opener must be closed on its line; escaped characters are skipped. [(line, fault,
    context)], empty when every line balances. Also used by the S1-S4 builder (supp6_inputs.py)."""
    out = []
    for i, ln in enumerate(tex.split('\n'), 1):
        stack = []
        for m in V6_QP_TOKEN.finditer(ln):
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


def v6_short(text, n=110):
    t = re.sub(r'\s+', ' ', text).strip()
    first = t.split('. ')[0].rstrip('.') + '.'
    return first if len(first) <= n else first[:n - 3].rstrip() + '...'


def v6_unit(name):
    for suf, unit in V6_UNIT_SUFFIX:
        if name.endswith(suf):
            return unit
    return ''


def v6_md(s):
    return s.replace('|', '\\|')


def v6_column_rows(cols):
    """README column rows; a run h00..h23 with one unit and one description up to the hour number becomes one row."""
    rows, i = [], 0
    while i < len(cols):
        name, unit, desc = cols[i]
        if name == 'h00' and [c[0] for c in cols[i:i + 24]] == HOURS:
            block = cols[i:i + 24]
            pats = {re.sub(r'\bhour %d\b' % k, 'hour <h>', c[2]) for k, c in enumerate(block)}
            if len({c[1] for c in block}) == 1 and len(pats) == 1 and 'hour <h>' in next(iter(pats)):
                rows.append(('`h00` to `h23`', unit,
                             next(iter(pats)).replace('hour <h>', 'hours 0 to 23 (one column per hour)')))
                i += 24
                continue
        rows.append((f'`{name}`', unit, desc))
        i += 1
    return rows


def v6_def_names():
    """Function names defined in the project's Python files (repository root and manuscript_review/): the terminology
    scan's 'function names' pattern. Names with an underscore and at least 6 characters (identifier-like)."""
    names = set()
    for d in (REPO, os.path.join(REPO, MR)):
        for f in sorted(os.listdir(d)):
            if f.endswith('.py'):
                with open(os.path.join(d, f), encoding='utf-8', errors='replace') as h:
                    names.update(re.findall(r'^\s*def\s+([A-Za-z_]\w*)\s*\(', h.read(), re.M))
    return sorted(n for n in names if '_' in n.strip('_') and len(n) >= 6)


def v6_scan_patterns(def_names):
    words = (r'\bAddendum', r'\bruling', r'\bW1\d\d[a-z]?\b', r'\bW\d{2,3}[a-z]?\b', r'\bspecs?\b', r'phase\d+x',
             r'P5\.15', r'\bS56\b', r'\bExpert', r'\bPlanner')
    pats = [('plan code', re.compile(r'\bn\d+_y\d{4}|_p\d+_e\d+\b|\bx0_|_i[123]\b')),
            ('hex key / hash', re.compile(r'\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,}\b')),
            ('file path', re.compile(r'[\w.-]+/[\w./-]*\.(?:py|json|jsonl|csv|tex|pdf|xlsx|md|txt|pkl|log|nl|sol|zip)'
                                     r'\b|\b(?:data|manuscript_review|manuscript|Results|SRP1|figures|parts)/|/Users/')),
            ('file name', re.compile(r'\b[\w-]+\.(?:py|json|jsonl|csv|tex|pdf|xlsx|md|txt|pkl|log|nl|sol|zip)\b')),
            ('function name', re.compile(r'\b(?:' + '|'.join(re.escape(n) for n in def_names) + r')\b')),
            ('internal word', re.compile('|'.join(words), re.I)),
            ('internal name', re.compile(r'\bESSO\b|SRP1|\bcase(?:9|33)|\bEV\b|\bSP\b|\bAA\b|\bx0\b|\bDSO\d|\bTV\b|'
                                         r'NoTV|\bsp2x\b|\bev_1x\b'))]
    return pats


def v6_mask(kind, text, own_names):
    """Identifiers that are the content's own and are not internal names: in TeX the file arguments of \\input,
    \\includegraphics and \\graphicspath; in the README and CSV headers the archive's own entry names."""
    if kind == 'tex':
        text = re.sub(r'\\(?:input|includegraphics|graphicspath)(\[[^\]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}', r'\\FILEARG',
                      text)
    for n in sorted(own_names, key=len, reverse=True):
        if kind == 'tex':   # v9 draft 2: an archive entry named in the TeX, underscores escaped
            text = text.replace(n.replace('_', '\\_'), 'OWNFILE')
        text = text.replace(n, 'OWNFILE')
    return text


def v6_scan(texts, pats, own_names):
    hits = []
    for name, kind, text in texts:
        masked = v6_mask(kind, text, own_names)
        for ln_no, ln in enumerate(masked.splitlines(), 1):
            for pname, rx in pats:
                for m in rx.finditer(ln):
                    hits.append({'file': name, 'line': ln_no, 'pattern': pname, 'match': m.group(0)})
    return hits


V6_PLANTS = (('plan code', 'n5_y2030_p1_e4'), ('hex key / hash', '9a4396f604a8a3af'),
             ('file path', 'data/SRP1/Results/x.json'), ('file name', 'p515_s56_search_policy.py'),
             ('function name', 'readme_prose_rel'), ('internal word', 'Addendum'), ('internal word', 'ruling'),
             ('internal word', 'W188'), ('internal word', 'frozen spec'), ('internal word', 'phase2x'),
             ('internal word', 'P5.15'), ('internal word', 'S56'), ('internal word', 'Expert'),
             ('internal word', 'Planner'), ('internal name', 'ESSO'), ('internal name', 'case33_1'))


def v6_negative_control(texts, pats, own_names):
    """Each planted string, appended as a new line to each scanned text kind, must be caught by its own pattern."""
    out = []
    seen = {}
    for name, kind, text in texts:
        seen.setdefault(kind, (name, text))
    for kind, (name, text) in seen.items():
        for pname, plant in V6_PLANTS:
            planted = text + '\nplanted ' + plant + ' here'
            line = len(planted.splitlines())
            got = v6_scan([(name, kind, planted)], pats, own_names)
            caught = any(h['pattern'] == pname and h['line'] == line for h in got)
            out.append({'kind': kind, 'text': name, 'pattern': pname, 'plant': plant, 'caught': caught})
    return out


def v6_supplement_tex(title, fragments=V6_FRAGMENTS, front=V6_FRONT_MATTER):
    L = ['\\documentclass[a4paper]{article}',
         '\\usepackage[a4paper,margin=1in]{geometry}',
         '\\usepackage{booktabs}', '\\usepackage{longtable}', '\\usepackage{graphicx}', '\\usepackage{amsmath}',
         '\\usepackage{amssymb}', '\\usepackage{array}', '\\usepackage{caption}', '\\usepackage{eurosym}',
         '\\usepackage[hidelinks]{hyperref}',
         '\\graphicspath{{' + V6_FIG_DIR + '/}}',
         '\\renewcommand{\\thesection}{S\\arabic{section}}',
         '\\renewcommand{\\thetable}{S\\arabic{table}}',
         '\\renewcommand{\\thefigure}{S\\arabic{figure}}',
         '\\title{Supplementary material for:\\\\ ' + title + '}',
         '\\author{}', '\\date{}',
         '\\begin{document}', '\\maketitle', '', front, '\\tableofcontents', '']
    for k, (_, frag) in enumerate(fragments):
        L += ['\\clearpage', f'\\input{{{frag[:-4]}}}']
    L += ['', '\\end{document}']
    return ('\n'.join(L) + '\n').encode('utf-8')


def v6_ms_text(rev):
    r = subprocess.run(['git', 'show', f'{rev}:main.tex'], capture_output=True, cwd=os.path.join(REPO, MS_CLONE))
    if r.returncode:
        raise RuntimeError(f'git show {rev}:main.tex failed in the clone: {r.stderr!r}')
    return r.stdout


def v6_title(tex):
    t = [m.group(1) for m in re.finditer(r'^\\title\{(.*)\}\s*$', tex, re.M)]
    if len(t) != 1:
        raise RuntimeError(f'title not unique in main.tex: {t}')
    return t[0]


def v6_ms_references(tex, by_kind_num, cited=V6_MS_CITED):
    out = []
    for i, ln in enumerate(tex.splitlines(), 1):
        if ln.lstrip().startswith('%'):
            continue
        refs = V6_MS_REF_RX.findall(ln)
        if refs or 'supplementary material' in ln.lower():
            res = []
            for word, num in refs:
                kind = V6_KIND_WORD[word]
                it = by_kind_num.get((kind, num))
                res.append({'cited': f'{word}~{num}', 'kind': kind, 'number': num,
                            'resolves_to': it['label'] if it else None, 'title': v6_short(it['text']) if it else None,
                            'expected': cited.get((kind, num))})
            out.append({'line': i, 'text': ln.strip(), 'numbered_refs': res})
    return out


def v6_log_diagnostics(log, stderr):
    lines = log.splitlines()
    return {
        'errors': [ln for ln in lines if ln.startswith('! ')],
        'undefined_references': sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)' on page \d+ undefined", log))),
        'multiply_defined': sorted(set(re.findall(r"Label `([^']+)' multiply defined", log))),
        'overfull_pt': [float(x) for x in re.findall(r'Overfull \\[hv]box \(([0-9.]+)pt too (?:wide|high)\)', log)],
        'underfull': len(re.findall(r'Underfull \\[hv]box', log)),
        'warning_lines': [ln.strip() for ln in lines if re.search(r'Warning|Overfull|Underfull|Missing character', ln)],
        'rerun_requested': bool(re.search(r'Rerun to get|Label\(s\) may have changed', log)),
        'stderr_warning_lines': [ln for ln in stderr.splitlines() if ln.lower().startswith(('warning', 'error'))],
        'pages': [int(x) for x in re.findall(r'Output written on \S+ \((\d+) pages?', log)],
    }


# ======================================================================================================================
#  Version 8 DRAFT (P5.15 S56 W-v8a, supplement v8 at Overleaf 0094530): main_v6 on inputs_v3 (Fig. S2 and the
#  flexibility rows of S1_market_scenarios.csv at the base price level, 1x) and results_v4 (relabelled price levels, the
#  paper's wording, the added evaluations and comparisons, Table S12's location column at 0094530 -- provisional -- and
#  the new Section S9). Nine fragments; figures from both parts; the S9 figures' data CSVs from the results provenance.
#  Written only to manuscript_review/supplement_v8_draft_0094530/ (or a scratch directory), never as a version
#  directory: _version_records does not see it. Versions 6 and 7 keep their configuration and code path.
# ======================================================================================================================
V8_DRAFT_DIR = os.path.join(MR, 'supplement_v8_draft_0094530')
V8_LOCATION_STATUS = 'provisional \u2014 Overleaf 0094530, map not yet confirmed'
V8_FRAGMENTS = V6_FRAGMENTS + (('results', 's9.tex'),)
V8_EXPECTED_COUNTS = {'section': 9, 'table': 17, 'figure': 21, 'csv': 32}   # v7 + S9: 5 tables, 9 figures, 8 CSVs
V8_FILE_TEXT = {k: v for k, v in V6_FILE_TEXT.items() if not k.startswith('S6_')}
V8_FILE_TEXT.update({
    'S1_market_scenarios.csv': 'The three market scenarios (with their probabilities) and the expected profiles of the '
                               'wholesale energy prices and of the flexibility prices at the base level (1x), for every '
                               'representative year and day.',
    'S6_screening_half_base_prices.csv': 'Screening results at half the base flexibility prices (0.5x), at the '
                                         'stopping-rule depth: plan, investment cost, evaluated cost, difference from '
                                         'the plan without storage, range, largest one-cycle step, error allowance '
                                         'and class.',
    'S6_screening_base_prices.csv': 'Screening results at the base flexibility prices (1x) (same columns).',
    'S9_unit_operation.csv': 'Selected plan: stored energy and net active power of the unit, hour by hour, on the four '
                             'representative days of 2030 and 2035, with the 10 % and 90 % limits of the available '
                             'energy.',
    'S9_displaced_flexibility.csv': 'Selected plan: downward flexibility procured hour by hour in the three ADNs, '
                                    'without storage and with the unit, on the four representative days of 2025 and '
                                    '2035, per ADN and summed.',
    'S9_displaced_flexibility_daily.csv': 'Selected plan: downward flexibility displaced by the unit over each '
                                          'representative day of 2025 and 2035, per ADN and in total.',
    'S9_savings_by_period_and_season.csv': 'Selected plan against no storage: avoided DN flexibility cost and avoided '
                                           'TN generation cost by planning period and season.',
    'S9_dn_savings_by_network.csv': 'Selected plan against no storage: avoided DN flexibility cost by ADN and '
                                    'planning period.',
    'S9_aging_selected_plan.csv': 'Selected plan under the three aging settings and without terminal credit: costs, '
                                  'savings against no storage, utilization and state of health.',
    'S9_aging_selected_plan_pairs.csv': 'Selected plan: differences between the aging settings, with their numerical '
                                        'variation and class.',
    'S9_soh_selected_unit.csv': 'State of health of the selected unit at installation and at the end of each planning '
                                'period under the three aging settings.',
})
V8_FRONT_MATTER = (
    'This document is the supplementary material of the paper. '
    'Sections~\\ref{sec:supp-s1}--\\ref{sec:supp-s3} give the data of the case study: the market prices, the '
    'transmission network and the active distribution networks, each with the three scenarios and the expected '
    'profiles used in the planning search. Section~\\ref{sec:supp-s4} lists the numerical settings of the evaluations. '
    'Section~\\ref{sec:supp-benchmark} gives the coordination benchmark per solver start, '
    'Section~\\ref{sec:supp-screening} the screening results at half the base flexibility prices (0.5$\\times$) and at '
    'the base flexibility prices (1$\\times$), Section~\\ref{sec:supp-record} the record of every evaluation continued '
    'to 300 coordination cycles, Section~\\ref{sec:supp-pairs} every difference reported in the paper with its '
    'operands, numerical resolution terms and class, and Section~\\ref{sec:supp-selected-plan} the operation, the '
    'savings and the aging results of the selected plan. Price levels are multiples of the base flexibility prices '
    '(1$\\times$). Sections, tables and figures of this supplement are numbered with the prefix~S; all other '
    'references are to the paper.\n\n'
    'The machine-readable data behind every table and figure are provided as CSV files, at full precision, in the '
    'accompanying data archive: the base profiles, growth rates, and scenario and expected profiles of all '
    'representative years, the network data, the numerical settings, the benchmark, screening, evaluation-record '
    'and comparison tables, and the data of the selected-plan figures and tables. The archive also contains a README '
    'that describes every file and column with its unit, and a SHA-256 inventory of every file.\n')
V8_README_CONVENTIONS = (
    V6_README_CONVENTIONS[0], V6_README_CONVENTIONS[1], V6_README_CONVENTIONS[2],
    '- Differences of F are the first minus the second; against no storage, the net saving of the paper, '
    'F(0) - F(x), is the negative of the difference.',
    '- Section S5 (coordination benchmark) was evaluated, as in the paper, for a single realization of the market and '
    'operation scenarios (draw 0), at half the base flexibility prices (0.5x) and without shared storage. Its Q is the '
    'operating cost only (no investment, no terminal credit); its costs are not comparable with those of Sections S6 '
    'to S9.',
    '- Price level: the flexibility prices as a multiple of the base flexibility prices of the paper (1x). The column '
    'record_price_multiplier is the identifier recorded with each evaluation: the multiplier applied to the '
    'flexibility-price profiles of the case-study files; price_level is that multiplier divided by 2.',
    *V6_README_CONVENTIONS[5:],
)
# Section S1-S8, Table S5 and Figures S1-S2 keep the numbers of supplement v7 (the paper cites them by number)
V8_KEEP_NUMBERS = tuple(('section', f'S{k}') for k in range(1, 9)) + (('table', 'S5'), ('figure', 'S1'),
                                                                       ('figure', 'S2'))
V8_V7_RECORD = os.path.join(MR, 'supplement_v7', 'supplement_v7_record.json')
V8_V7_TEX = os.path.join(MR, 'supplement_v7')            # positive control of the v8 terminology scan (v7's TeX)
# the terms the v8 wording must not use (task W-v8a fact 3); the same expressions as supp6_results.V8_TERMS
V8_TERMS = (('data-based', re.compile(r'data[- ]based', re.I)),
            ('price-taker / price taker', re.compile(r'price[- ]taker', re.I)),
            ('original submission', re.compile(r'original[- ]submission', re.I)),
            ('old price label as a level', re.compile(r'\btwice\b|\bthree times\b|(?<![\d.])[23](?:\.0)?'
                                                      r'(?:\$\\times\$|\u00d7|x\b)', re.I)))
# identifiers masked before the v8 term scan (exempt; every masked identifier that holds a term is listed)
V8_IDENT_RX = re.compile(r'\\(?:label|ref|input|includegraphics|graphicspath)(?:\[[^\]]*\])?\{[^{}]*\}|'
                         r'\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+(?:\.csv)?\b')
# "Figures~S1 and~S2": the second number of a plural citation (V6_MS_REF_RX reads the first only)
V8_MS_REF_AND_RX = re.compile(r'(Sections|Tables|Figures)~S\d+(?:,~?S\d+)*,?\s+and~(S\d+)')
# the CSVs of v7 that v8 changes (declared), removes (renamed S6 files) and adds
V8_CSV_CHANGED = ('S1_market_scenarios.csv', 'S5_coordination_benchmark_networks.csv',
                  'S5_coordination_benchmark_starts.csv', 'S7_evaluation_record.csv', 'S8_pairwise_comparisons.csv')
V8_CSV_REMOVED = ('S6_screening_data_based_prices.csv', 'S6_screening_twice_data_based_prices.csv')
V8_CSV_ADDED = ('S6_screening_base_prices.csv', 'S6_screening_half_base_prices.csv', 'S9_aging_selected_plan.csv',
                'S9_aging_selected_plan_pairs.csv', 'S9_displaced_flexibility.csv',
                'S9_displaced_flexibility_daily.csv', 'S9_dn_savings_by_network.csv',
                'S9_savings_by_period_and_season.csv', 'S9_soh_selected_unit.csv', 'S9_unit_operation.csv')
V_ASSEMBLY[8] = {
    'parts': {'inputs': 'inputs_v3', 'results': 'results_v4'}, 'ms_rev': '0094530',
    # the citations of 0094530 (main.tex l. 1132, 1133, 1141, 1231, 2170, 2183): v7's map without Section S1, which
    # 0094530 no longer cites by number, with Figures S1 and S2 (l. 1141)
    'cited': {**{k: v for k, v in V_ASSEMBLY[7]['cited'].items() if k != ('section', 'S1')},
              ('figure', 'S1'): 'fig:supp-energy-prices', ('figure', 'S2'): 'fig:supp-flexibility-prices'},
    'superseded': {'inputs': 'inputs_v2', 'results': 'results_v3'},
    'stage': 'P5.15 S56 W-v8a: supplement v8 DRAFT at Overleaf 0094530 (v7 on inputs_v3 and results_v4: price levels '
             'of the paper, Fig. S2 at the base level, the added evaluations and comparisons, Section S9; Table S12 '
             'locations provisional)',
    'v8': True, 'fragments': V8_FRAGMENTS, 'counts': V8_EXPECTED_COUNTS, 'file_text': V8_FILE_TEXT,
    'front': V8_FRONT_MATTER, 'conventions': V8_README_CONVENTIONS, 'fig_parts': ('inputs', 'results'),
    'name_tag': 'v8_draft', 'record_name': 'supplement_v8_draft_0094530_record.json',
    'location_column_status': V8_LOCATION_STATUS}
# ---- version 8 DRAFT 2 (P5.15 S56 W-v8c, Overleaf 31667b4; author/Expert decisions on the v8 draft report 9953539c)
V8_DRAFT_DIRS = {'0094530': V8_DRAFT_DIR, '31667b4': os.path.join(MR, 'supplement_v8_draft2_31667b4')}
V8_DRAFT_ASSEMBLY = {'0094530': 8, '31667b4': '8-draft2'}
V8D3_DIR = os.path.join(MR, 'supplement_v8_draft3_31667b4')
V8_REV_DIRS = {('31667b4', 3): (V8D3_DIR, '8-draft3')}       # draft 3: --v8-draft-at 31667b4 --v8-rev 3
# the narrowed term scan (Planner ruling, agreed by the Expert): the three banned terms; a multiple applied to prices
# (twice / two times / three times / 2x / 3x followed within four words by "price(s)" in the same sentence); the old
# level labels 2x / 3x themselves. The same expressions as supp6_results.V8D2_TERMS and verify_supplement.V8D2_TERMS.
V8D2_TERMS = (('data-based', re.compile(r'data[- ]based', re.I)),
              ('price-taker / price taker', re.compile(r'price[- ]taker', re.I)),
              ('original submission', re.compile(r'original[- ]submission', re.I)),
              ('multiple applied to prices', re.compile(r'(?:\b(?:twice|two\s+times|three\s+times)\b|(?<![\d.])[23]'
                                                        r'(?:\.0)?\s*(?:times\b|\$\\times\$|\u00d7|x\b))'
                                                        r'(?:[^\w.;]+\w+){0,4}?[^\w.;]+prices?\b', re.I)),
              ('old price label 2x / 3x', re.compile(r'(?<![\d.])[23](?:\.0)?(?:\$\\times\$|\u00d7|x\b)', re.I)))
# negative control: ordinary phrases the narrowed scan must not flag (the restored wording and the paper's own levels)
V8D2_SCAN_ORDINARY = ('error allowance, twice the largest difference between a pair cost difference at the '
                      'stopping-rule depth and after 175 cycles', 'the resulting resolution threshold (three times the '
                      'larger range). Price levels are multiples of the base flexibility prices',
                      'determinate: the difference exceeds three times the larger settling range',
                      'half the base flexibility prices (0.5$\\times$)', 'at 0.75$\\times$ the base flexibility prices',
                      '1.5 times the base prices', 'the base prices (1$\\times$). The other price levels',
                      'initial penalties $\\times$1, $\\times$0.5, $\\times$2')
V8D2_FILE_TEXT = dict(V8_FILE_TEXT)
V8D2_FILE_TEXT['S1_market_base_profiles.csv'] = (
    'Base profiles: three hourly price profiles per price (wholesale energy; flexibility procurement at the base level, '
    '1x) and season, 2025, from which the market scenarios are generated.')
V_ASSEMBLY['8-draft2'] = dict(
    V_ASSEMBLY[8], parts={'inputs': 'inputs_v4', 'results': 'results_v5'}, ms_rev='31667b4',
    superseded={'inputs': 'inputs_v3', 'results': 'results_v4'},
    stage='P5.15 S56 W-v8c: supplement v8 DRAFT 2 at Overleaf 31667b4 (draft 1 on inputs_v4 and results_v5: the '
          'author\'s S1 wording and base profiles at 1x, Table S12 location form of author decision 2, credit form of V '
          'in Table S16, natural wording restored with the term scan narrowed to price-level phrases; Table S12 '
          'locations provisional)',
    file_text=V8D2_FILE_TEXT, name_tag='v8_draft2', record_name='supplement_v8_draft2_31667b4_record.json',
    location_column_status='provisional \u2014 Overleaf 31667b4, final commit not yet named',
    v8_terms=V8D2_TERMS, v8_scan_ordinary=V8D2_SCAN_ORDINARY,
    csv_changed=V8_CSV_CHANGED + ('S1_market_base_profiles.csv',))
# ---- version 8 DRAFT 3 (P5.15 S56 W-v8e, Overleaf 31667b4; Planner rulings R1-R6 on the draft-2 report 9304ecf1)
# R1: the README describes record_price_multiplier only as a record-identifier lookup, with the lookup as a table (no
# "multiplied by 2" / "divided by 2"); the column descriptions come from the parts (inputs_v5, results_v6). R4: the
# record keeps v7 as predecessor and names drafts 1 and 2 as superseded drafts (directories, zip and PDF sha256, read
# from their committed records and checked against the files). R3, R5, R6 are in results_v6.
V8D3_PRICE_LOOKUP = (('1.0', '0.5x'), ('1.5', '0.75x'), ('2.0', '1x'), ('3.0', '1.5x'))
V8D3_README_CONVENTIONS = tuple(
    x for c in V8_README_CONVENTIONS for x in (
        ('- Price level: the flexibility prices as a multiple of the base flexibility prices of the paper (1x), given '
         'in the column price_level. The column record_price_multiplier is the identifier of the price level recorded '
         'with each evaluation, kept so that every row can be matched to its evaluation record; it denotes the price '
         'levels as follows:', '', '  | record_price_multiplier (record identifier) | price_level |', '  |---|---|',
         *[f'  | {a} | {b} |' for a, b in V8D3_PRICE_LOOKUP], '')
        if c.startswith('- Price level:') else (c,)))
assert len(V8D3_README_CONVENTIONS) == len(V8_README_CONVENTIONS) + 8
V8D3_DRAFTS = (
    {'draft': 1, 'dir': V8_DRAFT_DIR, 'record': 'supplement_v8_draft_0094530_record.json', 'manuscript_rev': '0094530'},
    {'draft': 2, 'dir': os.path.join(MR, 'supplement_v8_draft2_31667b4'),
     'record': 'supplement_v8_draft2_31667b4_record.json', 'manuscript_rev': '31667b4'})
V_ASSEMBLY['8-draft3'] = dict(
    V_ASSEMBLY['8-draft2'], parts={'inputs': 'inputs_v5', 'results': 'results_v6'},
    superseded={'inputs': 'inputs_v4', 'results': 'results_v5'},
    stage='P5.15 S56 W-v8e: supplement v8 DRAFT 3 at Overleaf 31667b4 (draft 2 on inputs_v5 and results_v6: '
          'record_price_multiplier described as a record-identifier lookup with the lookup table in the README (R1); '
          'table ranges only for three or more consecutive numbers (R3); drafts 1 and 2 named as superseded drafts '
          '(R4); the V columns of S9_aging_selected_plan.csv described by form (R5); the class-only statements of 4.6 '
          'and 5 located in Table S12 (R6); Table S12 locations provisional)',
    conventions=V8D3_README_CONVENTIONS, name_tag='v8_draft3', record_name='supplement_v8_draft3_31667b4_record.json',
    price_lookup=V8D3_PRICE_LOOKUP, superseded_drafts=V8D3_DRAFTS)
# ---- version 8 DRAFT 4 (P5.15 S56 W-v8f, Overleaf 31667b4; Planner rulings on the draft-3 report): draft 3 on
# inputs_v6 and results_v7 (three further class-only statements of 4.6 and 5 located in Table S12); drafts 1-3 named as
# superseded drafts (predecessor stays v7); the v7 -> v8 location map of Table S12 (V8_LOCMAP_NAME) written into the
# build's evidence directory -- the --locmap input of the number audit p515_s56_number_audit_v8b.py.
# ---- version 8 FINAL (--v8-final-at <commit>; one command): the results part is built by supp6_results.py
# --v8-final-at <commit> (the draft-4 configuration at that commit; status "final -- Overleaf <commit>") into a
# temporary directory, the supplement is assembled on inputs_v6 and that part exactly as draft 4, and on success the
# part is copied to <out_dir>/parts/results/ (with the writer's logs). Output manuscript_review/supplement_v8/, record
# supplement_v8_record.json, zip SRP1_supplement_v8_<sha8>.zip, predecessor v7, drafts 1-4 named as superseded, the
# location map in manuscript_review/supplement_v8_final_evidence/.
V8D4_DIR = os.path.join(MR, 'supplement_v8_draft4_31667b4')
V8_REV_DIRS[('31667b4', 4)] = (V8D4_DIR, '8-draft4')         # draft 4: --v8-draft-at 31667b4 --v8-rev 4
V8_FINAL_DIR = os.path.join(MR, 'supplement_v8')
V8_LOCMAP_NAME = 's12_location_map_v7_to_v8.csv'
V8_V7_RESULTS_PROV = os.path.join(V6_PARTS, 'results_v3', 'provenance.json')   # Table S12 of v7 (Overleaf 6ecb61b)
V8D4_DRAFTS = V8D3_DRAFTS + (
    {'draft': 3, 'dir': V8D3_DIR, 'record': 'supplement_v8_draft3_31667b4_record.json', 'manuscript_rev': '31667b4'},)
V_ASSEMBLY['8-draft4'] = dict(
    V_ASSEMBLY['8-draft3'], parts={'inputs': 'inputs_v6', 'results': 'results_v7'},
    superseded={'inputs': 'inputs_v5', 'results': 'results_v6'},
    stage='P5.15 S56 W-v8f: supplement v8 DRAFT 4 at Overleaf 31667b4 (draft 3 on inputs_v6 and results_v7: three '
          'further class-only statements located in Table S12 -- 4.6 discount rates, 5 every terminal-credit '
          'convention, 5 more than twice the net saving; drafts 1-3 named as superseded drafts; the v7 -> v8 location '
          'map of Table S12 in the evidence directory; Table S12 locations provisional)',
    name_tag='v8_draft4', record_name='supplement_v8_draft4_31667b4_record.json', superseded_drafts=V8D4_DRAFTS,
    location_map=True, evidence_dir=os.path.join(MR, 'supplement_v8_draft4_evidence'),
    locmap_reference=os.path.join(MR, 'supplement_v8_evidence', 's12_location_changes.csv'),
    locmap_reference_required=True, r4_label='v8 draft 4: superseded drafts')
V8_FINAL_DRAFTS = V8D4_DRAFTS + (
    {'draft': 4, 'dir': V8D4_DIR, 'record': 'supplement_v8_draft4_31667b4_record.json', 'manuscript_rev': '31667b4'},)
V_ASSEMBLY['8-final'] = dict(
    V_ASSEMBLY['8-draft4'], superseded={'inputs': 'inputs_v5', 'results': 'results_v7'},
    stage='P5.15 S56: supplement v8 FINAL (draft 4 configuration on inputs_v6 and the results part built in this run '
          'at the final Overleaf commit; Table S12 locations final)',
    name_tag='v8', record_name='supplement_v8_record.json', superseded_drafts=V8_FINAL_DRAFTS, final=True,
    evidence_dir=os.path.join(MR, 'supplement_v8_final_evidence'), locmap_reference_required=False,
    r4_label='v8 final: superseded drafts')
# ---- version 9 DRAFT 1 (P5.15 S56 W-v9a, Overleaf 43f4a56; author order of 2026-12-19, supplement v9 stage 1): the
# new opening text and Sections S1-S4 (the external proposal JES_S1-S4 with the Planner's corrections C1-C3). main_v6
# on the inputs part inputs_v7 (supp6_inputs.py --v9-draft1: the new S1-S4 text; every CSV and figure byte-identical
# to inputs_v6) and on the results part of supplement v8 as committed (manuscript_review/supplement_v8/parts/results;
# S5-S9 unchanged). The README takes the new section titles from the fragments; two file descriptions change (the loads
# file: identical only for load identifier, bus and ratio; the interface file: generator limits, not the transformer
# rating). Predecessor: supplement v8 (record, zip and PDF). Written only to manuscript_review/supplement_v9_draft1_
# 43f4a56/ (or a scratch directory), never as a version directory; a draft (nothing final).
V9D1_REV = '43f4a56'
V9D1_DIR = os.path.join(MR, 'supplement_v9_draft1_43f4a56')
V9D1_INPUTS = os.path.join(MR, 'supplement_v9_build', 'parts', 'inputs_v7')
V9D1_RESULTS = os.path.join(MR, 'supplement_v8', 'parts', 'results')
V9D1_V8_RECORD = os.path.join(V8_FINAL_DIR, 'supplement_v8_record.json')
V9D1_FRONT_MATTER = (
    'Sections~\\ref{sec:supp-s1}--\\ref{sec:supp-s3} describe the market and network data used to evaluate shared '
    'battery storage in the 108-bus test system. Section~\\ref{sec:supp-s4} gives the numerical settings. '
    'Sections~\\ref{sec:supp-benchmark}--\\ref{sec:supp-pairs} document the coordination benchmark, investment '
    'screening, operational evaluations and comparisons between plans. Section~\\ref{sec:supp-selected-plan} examines '
    'how the selected battery operates, where the savings arise and how aging affects its economic value.\n\n'
    'The accompanying archive contains the input profiles and numerical results in CSV format, a data dictionary and '
    'a SHA-256 inventory. The prefix~S identifies sections, tables and figures in this supplement. References without '
    'this prefix refer to the main article.\n')
V9D1_FILE_TEXT = dict(V8D2_FILE_TEXT)
V9D1_FILE_TEXT.update({
    'S3_adn_loads.csv': 'Loads of the ADNs: load identifier, bus and flexible-load ratio, which are identical in the '
                        'three ADNs, and the base active and reactive loads, given separately for each ADN because '
                        'they are not identical in the three ADNs.',
    'S3_ieee33_tn_connection.csv': 'Interface of each ADN with the TN: bus, power limits and voltage set point of the '
                                   'interface (reference) generator. These limits bound the interface generator; they '
                                   'are not the rating of the interface transformer, which is the thermal rating of '
                                   'branch 1 in `S3_ieee33_branches.csv`.',
})
# the numbered supplement references of main.tex at 43f4a56 (l. 1161, 1193, 1346, 1821, 2100, 2161, 2301, 2311):
# Sections S2 and S3, Figures S1 and S2, Table S5, Section S3, Section S4 (three times), Sections S6--S8
V9D1_CITED = {('section', 'S2'): 'sec:supp-s2', ('section', 'S3'): 'sec:supp-s3', ('section', 'S4'): 'sec:supp-s4',
              ('section', 'S6'): 'sec:supp-screening', ('section', 'S7'): 'sec:supp-record',
              ('section', 'S8'): 'sec:supp-pairs', ('table', 'S5'): 'tab:supp-benchmark-starts',
              ('figure', 'S1'): 'fig:supp-energy-prices', ('figure', 'S2'): 'fig:supp-flexibility-prices'}
V9_MS_REF_RANGE_RX = re.compile(r'(Sections|Tables|Figures)~S(\d+)--S(\d+)')
V_ASSEMBLY['9-draft1'] = dict(
    V_ASSEMBLY['8-final'], ms_rev=V9D1_REV, part_dirs={'inputs': V9D1_INPUTS, 'results': V9D1_RESULTS},
    parts={'inputs': 'inputs_v7', 'results': 'supplement_v8/parts/results'}, superseded={'inputs': 'inputs_v6'},
    stage='P5.15 S56 W-v9a: supplement v9 DRAFT 1, stage 1, at Overleaf 43f4a56 (new opening and Sections S1-S4 on '
          'inputs_v7, text only; S5-S9, every CSV and every figure as in supplement v8)',
    cited=V9D1_CITED, range_refs=True, front=V9D1_FRONT_MATTER, file_text=V9D1_FILE_TEXT,
    name_tag='v9_draft1', record_name='supplement_v9_draft1_43f4a56_record.json',
    location_column_status='final — Overleaf b5e6550 (Sections S5-S9 of supplement v8, unchanged in this draft)',
    superseded_drafts=None, location_map=False, final=False, evidence_dir=None, locmap_reference=None,
    locmap_reference_required=False, csv_as_predecessor=True, csv_changed=(), csv_added=(), csv_removed=(),
    csv_label='v9: CSVs against the v8 data package: none changed, added or removed; every CSV byte-identical',
    csv_against_key='csv_against_v8', keep_numbers='all', keep_numbers_record=V9D1_V8_RECORD,
    keep_numbers_label='v9: every section, table and figure keeps its v8 number (same label at the same number)',
    keep_numbers_key='numbers_kept_from_v8', keep_numbers_record_key='v8_record',
    same_files_as_predecessor=r'figures/.*\.pdf|s[5-9]\.tex',
    front_facts=(('108-bus test system', '108-bus test system'),),
    info_key='checks_v8_family', v9_info=None)
# ---- version 9 DRAFT 2 (P5.15 S56 W-v9b, Overleaf 43f4a56; supplement v9 stage 2): draft 1 with Sections S5-S8 from
# the external proposal JES_S5-S8 (supplement_v9_proposals/JES_S5-S8_proposal.zip). main_v6 on inputs_v7 (unchanged)
# and the results part results_v8 (supp6_results.py --v9-draft2: the new S5-S8 text, Table S12's last column "Related
# result" from the versioned map s12_location_map_draft2_proposal.csv, the S8 CSV location column synchronized with it,
# and the new S5_centralized_cost_check.csv built from the records; S9, every figure and every other CSV as in v8).
# Predecessor: supplement v8 (record, zip, PDF); s1-s4.tex and supplement.tex checked equal to draft 1. Written only to
# manuscript_review/supplement_v9_draft2_43f4a56/ (or a scratch directory); a draft (nothing final).
V9D2_REV = V9D1_REV
V9D2_DIR = os.path.join(MR, 'supplement_v9_draft2_43f4a56')
V9D2_RESULTS = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v8')
V9D2_LOCMAP = os.path.join(MR, 'supplement_v9_build', 's12_location_map_draft2_proposal.csv')
V9D2_PROPOSAL = os.path.join(MR, 'supplement_v9_proposals', 'JES_S5-S8_proposal.zip')
V9D1_RECORD = os.path.join(V9D1_DIR, 'supplement_v9_draft1_43f4a56_record.json')
V9D2_FILE_TEXT = dict(V9D1_FILE_TEXT)
V9D2_FILE_TEXT['S5_centralized_cost_check.csv'] = (
    'Centralized AC-OPF check (Table B.1 of the paper): daily operating cost of the centralized multi-period AC OPF '
    'and of coordinated operation for six representative days without storage at half the base flexibility prices, '
    'before rounding, with the difference coordinated minus centralized, the relative difference and, for the '
    'nine-scenario days, the difference weighted and discounted.')
V9D2_CONVENTIONS = tuple(
    c + (' The centralized AC-OPF check (`S5_centralized_cost_check.csv`) is also at half the base flexibility prices '
         'and without shared storage: four days of that single realization and two days of the nine joint scenarios '
         '(column scenario_count); its costs are EUR per representative day, except discounted_difference_EUR.'
         if c.startswith('- Section S5 (coordination benchmark)') else '')
    for c in V8D3_README_CONVENTIONS)
assert sum(c != d for c, d in zip(V9D2_CONVENTIONS, V8D3_README_CONVENTIONS)) == 1
V9D2_UNITS = {('S5_centralized_cost_check.csv', c): u for c, u in (
    ('centralized_EUR_day', 'EUR/day'), ('coordinated_EUR_day', 'EUR/day'),
    ('coordinated_minus_centralized_EUR_day', 'EUR/day'), ('discounted_difference_EUR', 'EUR'))}
V_ASSEMBLY['9-draft2'] = dict(
    V_ASSEMBLY['9-draft1'], part_dirs={'inputs': V9D1_INPUTS, 'results': V9D2_RESULTS},
    parts={'inputs': 'inputs_v7', 'results': 'supplement_v9_build/parts/results_v8'},
    superseded={'inputs': 'inputs_v6'}, counts=dict(V8_EXPECTED_COUNTS, csv=V8_EXPECTED_COUNTS['csv'] + 1),
    stage='P5.15 S56 W-v9b: supplement v9 DRAFT 2, stage 2, at Overleaf 43f4a56 (draft 1 with Sections S5-S8 from the '
          'proposal JES_S5-S8 on results_v8: text, titles, captions and the Table S12 column "Related result"; the new '
          'S5_centralized_cost_check.csv; every number, class, figure and S9 as in supplement v8)',
    file_text=V9D2_FILE_TEXT, conventions=V9D2_CONVENTIONS, units=V9D2_UNITS,
    name_tag='v9_draft2', record_name='supplement_v9_draft2_43f4a56_record.json',
    location_column_status='provisional — Overleaf 43f4a56, Table S12 "Related result" from '
                           'supplement_v9_build/s12_location_map_draft2_proposal.csv (the proposal\'s map)',
    csv_as_predecessor=False, csv_changed=('S8_pairwise_comparisons.csv',),
    csv_added=('S5_centralized_cost_check.csv',), csv_removed=(),
    csv_label='v9 draft 2: CSVs against the v8 data package: S8_pairwise_comparisons.csv changed (location column), '
              'S5_centralized_cost_check.csv added, none removed; every other CSV byte-identical',
    same_files_as_predecessor=r'figures/.*\.pdf|s9\.tex',
    same_files_label='v9 draft 2: every figure file and s9.tex byte-identical to the predecessor\'s (v8)',
    same_files_as_record=((V9D1_RECORD, r's[1-4]\.tex|supplement\.tex',
                           'v9 draft 2: s1-s4.tex and supplement.tex byte-identical to draft 1\'s'),))
# revision 2 of draft 2 (P5.15 S56 W-v9e, --v9-draft2-rev 2, the default): the same assembly on results_v8 as committed
# (supp6_results.py --v9-draft2 --v9-draft2-rev 2: the map s12_location_map_draft2_final.csv = the audited map of W-v9c
# with the author rulings of 2026-12-19, the author's D71 exception, the Planner corrections C4-C8, the column
# operating_cost_weight). Revision 1 (W-v9b, the proposal's map and wording) stays reproducible into scratch only.
# W-v9f (TASKS 93b00e14): the S8 file description no longer says "in order of first appearance" (false at 43f4a56: 14
# inversions; Planner ruling), and s9.tex carries one declared edit (the same-plan rule in the strict form, author
# ruling 2026-12-19), so only the figure files are compared with v8 byte for byte here (s9.tex: checked by the results
# part, v9d2r2_s9_strict_sentence, and by the verifier).
V9D2R2_ORDER = ('numbered as in Supplement v8 (D1, D2, ...); the order follows v8, not the order of first appearance in '
                'the revised article')
V9D2R2_FILE_TEXT = dict(V9D2_FILE_TEXT)
V9D2R2_FILE_TEXT['S8_pairwise_comparisons.csv'] = (
    'Every difference reported in the paper: operands, value from the records, resolution terms and class; '
    + V9D2R2_ORDER + '.')
V_ASSEMBLY['9-draft2r2'] = dict(
    V_ASSEMBLY['9-draft2'],
    stage='P5.15 S56 W-v9e/W-v9f: supplement v9 DRAFT 2, stage 2, at Overleaf 43f4a56 (draft 1 with Sections S5-S8 '
          'from the proposal JES_S5-S8 with the Planner corrections C4-C8 on results_v8: text, titles, captions and the '
          'Table S12 column "Related result" from the audited map with the author rulings of 2026-12-19; the new '
          'S5_centralized_cost_check.csv; the author\'s D71 exception (other_terms, written_in_paper); the strict '
          'same-plan boundary of the author ruling of 2026-12-19 in the v9 notes, provenance and the one S9 sentence '
          'stating the rule (no class changes); every other number, class, figure and S9 as in supplement v8)',
    file_text=V9D2R2_FILE_TEXT,
    location_column_status='provisional — Overleaf 43f4a56, Table S12 "Related result" from '
                           'supplement_v9_build/s12_location_map_draft2_final.csv (the audited map of W-v9c with the '
                           'author rulings of 2026-12-19)',
    csv_label='v9 draft 2: CSVs against the v8 data package: S8_pairwise_comparisons.csv changed (location column, '
              'the two declared D71 cells and the six same-plan notes), S5_centralized_cost_check.csv added, none '
              'removed; every other CSV byte-identical',
    same_files_as_predecessor=r'figures/.*\.pdf',
    same_files_label='v9 draft 2: every figure file byte-identical to the predecessor\'s (v8); s9.tex = v8\'s with the '
                     'one declared edit (checked by the results part)')
# revision 3 of draft 2 (P5.15 S56 W-v9g, --v9-draft2-rev 3; author order of 2026-12-19 for revision 3, TASKS.md
# "Stage 2 revision 3"): the same assembly on the results part results_v9d2r3 (supp6_results.py --v9-draft2
# --v9-draft2-rev 3: the author's numbering sentence, written_in_paper refreshed at 43f4a56 with the new last S8 column
# paper_status, the D19 operand description), into manuscript_review/supplement_v9_draft2r3_43f4a56/ (refused if it
# exists). The S8 file description carries the author's sentence (no reader-facing mention of supplement v8 in the
# numbering text) and the paper_status convention; the record names revision 2 (zip, PDF, record sha256) as the
# predecessor revision (v9_info.predecessor_revision); the published predecessor stays supplement v8. s1-s4.tex and
# supplement.tex are checked equal to draft 1's, s5-s7.tex, s9.tex and every figure equal to revision 2's (s8.tex
# differs in the one declared D19 operand text, checked by the results part). The default revision stays 2.
V9D2R3_DIR = os.path.join(MR, 'supplement_v9_draft2r3_43f4a56')
V9D2R3_RESULTS = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d2r3')
V9D2R2_RECORD = os.path.join(V9D2_DIR, 'supplement_v9_draft2_43f4a56_record.json')
V9D2R3_ORDER = ('Each comparison is assigned a unique identifier (D1–D100) that is used consistently throughout the '
                'supplementary material and accompanying data files.')
V9D2R3_FILE_TEXT = dict(V9D2R2_FILE_TEXT)
V9D2R3_FILE_TEXT['S8_pairwise_comparisons.csv'] = (
    'Every difference reported in the paper: operands, value from the records, resolution terms and class. '
    + V9D2R3_ORDER + ' The column paper_status states how the revised article (43f4a56) reports each value: reported '
    '(the article prints the value at the precision shown, or prints the statement; written_in_paper lists the items '
    'as printed), derived (the article does not print the value, but it follows from quantities or a statement the '
    'article prints; written_in_paper lists those printed items) or supplement_only (the value is printed only in this '
    'supplementary material; written_in_paper is empty). Every item of written_in_paper was checked against the text of '
    'the revised article (43f4a56) at the locations of where_in_paper.')
V_ASSEMBLY['9-draft2r3'] = dict(
    V_ASSEMBLY['9-draft2r2'],
    part_dirs={'inputs': V9D1_INPUTS, 'results': V9D2R3_RESULTS},
    parts={'inputs': 'inputs_v7', 'results': 'supplement_v9_build/parts/results_v9d2r3'},
    stage='P5.15 S56 W-v9g: supplement v9 DRAFT 2 revision 3, stage 2, at Overleaf 43f4a56 (revision 2 with the '
          'author order of 2026-12-19 for revision 3: the numbering sentence, written_in_paper refreshed against the '
          'revised article with the new S8 column paper_status, the D19 operand description; every number, class, '
          'figure and every other text as in revision 2)',
    file_text=V9D2R3_FILE_TEXT, name_tag='v9_draft2r3', record_name='supplement_v9_draft2r3_43f4a56_record.json',
    csv_label='v9 draft 2 revision 3: CSVs against the v8 data package: S8_pairwise_comparisons.csv changed (location '
              'column, the two declared D71 cells, the six same-plan notes, the refreshed written_in_paper cells, the '
              'D19 operands and the new column paper_status), S5_centralized_cost_check.csv added, none removed; every '
              'other CSV byte-identical',
    same_files_as_record=V_ASSEMBLY['9-draft2r2']['same_files_as_record'] + (
        (V9D2R2_RECORD, r's[5-7]\.tex|s9\.tex',
         'v9 draft 2 revision 3: s5-s7.tex and s9.tex byte-identical to revision 2\'s (figures: = v8 = revision 2)'),))
# revision 4 of draft 2 (P5.15 S56 W-v9h, --v9-draft2-rev 4; author rulings of 2026-12-19 on revision 3, TASKS.md
# "Stage 2 revision 4"): the same assembly on the results part results_v9d2r4 (supp6_results.py --v9-draft2
# --v9-draft2-rev 4: the relative_pct description, the D58-D60 comparison text "(comparison of the plans in Table C.1)",
# the author's numbering sentence in the S8 text introducing Table S12, the column v7_no removed from the S8 CSV), into
# manuscript_review/supplement_v9_draft2r4_43f4a56/ (refused if it exists). The S8 file description says "reported in
# the paper or in this supplement" (the rest as in revision 3, the author's numbering sentence included); the record
# names revision 3 (zip, PDF, record sha256, commit) as the predecessor revision and keeps the historical D -> v7 mapping
# in v9_info (internal; not in the archive). s1-s4.tex and supplement.tex are checked equal to draft 1's, s5-s7.tex,
# s9.tex (the Table S16 caption unchanged: stage 3) and every figure equal to revisions 2 and 3 (s8.tex differs in the
# declared numbering sentence and D58-D60 texts, checked by the results part). The default revision stays 2.
V9D2R4_DIR = os.path.join(MR, 'supplement_v9_draft2r4_43f4a56')
V9D2R4_RESULTS = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d2r4')
V9D2R3_RECORD = os.path.join(V9D2R3_DIR, 'supplement_v9_draft2r3_43f4a56_record.json')
V9D2R4_FILE_TEXT = dict(V9D2R3_FILE_TEXT)
V9D2R4_FILE_TEXT['S8_pairwise_comparisons.csv'] = V9D2R3_FILE_TEXT['S8_pairwise_comparisons.csv'].replace(
    'Every difference reported in the paper: ', 'Every difference reported in the paper or in this supplement: ', 1)
assert V9D2R4_FILE_TEXT['S8_pairwise_comparisons.csv'] != V9D2R3_FILE_TEXT['S8_pairwise_comparisons.csv']
V_ASSEMBLY['9-draft2r4'] = dict(
    V_ASSEMBLY['9-draft2r3'],
    part_dirs={'inputs': V9D1_INPUTS, 'results': V9D2R4_RESULTS},
    parts={'inputs': 'inputs_v7', 'results': 'supplement_v9_build/parts/results_v9d2r4'},
    stage='P5.15 S56 W-v9h: supplement v9 DRAFT 2 revision 4, stage 2, at Overleaf 43f4a56 (revision 3 with the '
          'author rulings of 2026-12-19 on revision 3: the S8 file description and the relative_pct description of the '
          'README, the D58-D60 comparison text, the numbering sentence in the S8 text introducing Table S12, the column '
          'v7_no removed from the S8 CSV; every number, class, D-identifier, figure and every other text as in '
          'revision 3)',
    file_text=V9D2R4_FILE_TEXT, name_tag='v9_draft2r4', record_name='supplement_v9_draft2r4_43f4a56_record.json',
    csv_label='v9 draft 2 revision 4: CSVs against the v8 data package: S8_pairwise_comparisons.csv changed (location '
              'column, the two declared D71 cells, the six same-plan notes, the refreshed written_in_paper cells, the '
              'D19 operands, the D58-D60 comparison text, the new column paper_status, the column v7_no removed), '
              'S5_centralized_cost_check.csv added, none removed; every other CSV byte-identical',
    same_files_as_record=V_ASSEMBLY['9-draft2r3']['same_files_as_record'] + (
        (V9D2R3_RECORD, r's[5-7]\.tex|s9\.tex',
         'v9 draft 2 revision 4: s5-s7.tex and s9.tex byte-identical to revision 3\'s (figures: = v8 = revision 3)'),))

# ---- version 9 DRAFT 3 (P5.15 S56 W-v9d, Overleaf 43f4a56; author order of 2026-12-19, supplement v9 stage 3,
# TASKS.md "Supplement v9 -- stage 3"): draft 2 revision 4 with Section S9 from the external proposal JES_S9 and the
# Planner corrections S3-C1 and S3-C2 (results part results_v9d3, supp6_results.py --v9-draft3: s5-s8.tex, the fifteen
# revision-4 CSVs and the nine figures byte for byte; the two 2 x 2 seasonal grids, the five table bodies of revision 4
# with the proposal's captions), the two hourly datasets S9_adn7_interaction_2030_summer.csv and
# S9_tn_generation_2030_summer.csv, and the opening with exactly one added sentence (the 0.75x fixed plans). s1-s4.tex
# are checked equal to draft 1's, s5-s8.tex equal to revision 4's, supplement.tex = revision 4's with the one sentence,
# every CSV of revision 4 byte-identical with the two added; every figure = v8's. Predecessor: supplement v8 (record,
# zip, PDF; the published version); the record names draft 2 revision 4 (zip, PDF, record sha256, commit) as
# v9.predecessor_revision. Written only to manuscript_review/supplement_v9_draft3_43f4a56/ (refused if it exists) or a
# scratch directory; a draft (nothing final).
V9D3_REV = V9D1_REV
V9D3_DIR = os.path.join(MR, 'supplement_v9_draft3_43f4a56')
V9D3_RESULTS = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d3')
V9D2R4_RECORD = os.path.join(V9D2R4_DIR, 'supplement_v9_draft2r4_43f4a56_record.json')
V9D3_PROPOSAL = os.path.join(MR, 'supplement_v9_proposals', 'JES_S9_proposal.zip')
V9D3_ADN7 = 'S9_adn7_interaction_2030_summer.csv'
V9D3_TN = 'S9_tn_generation_2030_summer.csv'
V9D3_FRONT_OLD = 'how the selected battery operates, where the savings arise and how aging affects its economic value.\n'
V9D3_FRONT_SENTENCE = 'It also compares four fixed investment plans at $0.75\\times$ the base flexibility prices.'
V9D3_FRONT_NEW = V9D3_FRONT_OLD[:-1] + ' ' + V9D3_FRONT_SENTENCE + '\n'
assert V9D1_FRONT_MATTER.count(V9D3_FRONT_OLD) == 1
V9D3_FRONT_MATTER = V9D1_FRONT_MATTER.replace(V9D3_FRONT_OLD, V9D3_FRONT_NEW, 1)
V9D3_FILE_TEXT = dict(V9D2R4_FILE_TEXT)
V9D3_FILE_TEXT[V9D3_ADN7] = (
    'Selected plan against no storage on the representative summer day of 2030, in 24 one-hour periods: the net '
    'active power of the shared ESS at node 5 and, for the ADN at node 7, the active-power import from the TN and the '
    'upward and downward flexibility activated, without storage (E14 in Table S9) and with the selected unit (E23 in '
    'Table S9), with their differences (with the unit minus without storage). Both evaluations use expected profiles '
    'at the base flexibility prices after 300 coordination cycles; the selected unit includes cycling and calendar '
    'aging and the terminal credit. Figures S17 to S20 instead show the downward flexibility of the three ADNs '
    'together in 2035, with the difference taken in the opposite order (without storage minus with the unit).')
V9D3_FILE_TEXT[V9D3_TN] = (
    'Selected plan against no storage on the representative summer day of 2030, in 24 one-hour periods: the change in '
    'the total active-power output of the conventional TN generators 1, 2 and 3 (with the unit minus without storage; '
    'renewable generators excluded), the generators at their lower output limit in each evaluation, and the total '
    'conventional output in each evaluation, without storage (E14 in Table S9) and with the selected unit (E23 in '
    'Table S9). The totals are read from the evaluation records; their difference equals the change within 1e-8 MW.')
V_ASSEMBLY['9-draft3'] = dict(
    V_ASSEMBLY['9-draft2r4'],
    part_dirs={'inputs': V9D1_INPUTS, 'results': V9D3_RESULTS},
    parts={'inputs': 'inputs_v7', 'results': 'supplement_v9_build/parts/results_v9d3'},
    counts=dict(V8_EXPECTED_COUNTS, csv=V8_EXPECTED_COUNTS['csv'] + 3),
    stage='P5.15 S56 W-v9d: supplement v9 DRAFT 3, stage 3, at Overleaf 43f4a56 (draft 2 revision 4 with Section S9 '
          'from the proposal JES_S9 and the Planner corrections S3-C1 and S3-C2: text, subsection titles, captions, '
          'the two 2 x 2 seasonal grids; the opening with the added 0.75x sentence; the two hourly datasets '
          'S9_adn7_interaction_2030_summer.csv and S9_tn_generation_2030_summer.csv; every number, class, '
          'D-identifier, table body, figure asset and every other CSV as in revision 4)',
    front=V9D3_FRONT_MATTER, file_text=V9D3_FILE_TEXT,
    name_tag='v9_draft3', record_name='supplement_v9_draft3_43f4a56_record.json',
    csv_added=('S5_centralized_cost_check.csv', V9D3_ADN7, V9D3_TN),
    csv_label='v9 draft 3: CSVs against the v8 data package: S8_pairwise_comparisons.csv changed (as in draft 2 '
              'revision 4), S5_centralized_cost_check.csv, S9_adn7_interaction_2030_summer.csv and '
              'S9_tn_generation_2030_summer.csv added, none removed; every other CSV byte-identical',
    same_files_as_record=(
        (V9D1_RECORD, r's[1-4]\.tex', 'v9 draft 3: s1-s4.tex byte-identical to draft 1\'s'),
        (V9D2R4_RECORD, r's[5-8]\.tex', 'v9 draft 3: s5-s8.tex byte-identical to draft 2 revision 4\'s')),
    csv_against_record=(V9D2R4_RECORD, (V9D3_ADN7, V9D3_TN)),
    tex_against_record=(V9D2R4_DIR, V9D2R4_RECORD, V9D3_FRONT_OLD, V9D3_FRONT_NEW))
# revision 2 of draft 3 (P5.15 S56 W-v9j, --v9-draft3-rev 2; author rulings of 2026-12-19 on draft 3, TASKS.md
# "Supplement v9 -- stage 3"): the same assembly on the results part results_v9d3r2 (supp6_results.py --v9-draft3
# --v9-draft3-rev 2: the S3-C4 sentence and the two S3-C5 replacements in s9.tex; every other file of results_v9d3 byte
# for byte), into manuscript_review/supplement_v9_draft3r2_43f4a56/ (refused if it exists). s1-s8.tex and supplement.tex
# are checked equal to draft 3's (and, as in draft 3, s1-s4 to draft 1's, s5-s8 to revision 4's, supplement.tex to
# revision 4's with the one opening edit); every CSV equal to draft 3's, none added (s9.tex is checked against draft 3 by
# the results part and the verifier). The record names draft 3 (zip, PDF, record sha256, commit) as
# v9.predecessor_revision. The default revision stays 1.
V9D3R2_DIR = os.path.join(MR, 'supplement_v9_draft3r2_43f4a56')
V9D3R2_RESULTS = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d3r2')
V9D3_RECORD = os.path.join(V9D3_DIR, 'supplement_v9_draft3_43f4a56_record.json')
V_ASSEMBLY['9-draft3r2'] = dict(
    V_ASSEMBLY['9-draft3'],
    part_dirs={'inputs': V9D1_INPUTS, 'results': V9D3R2_RESULTS},
    parts={'inputs': 'inputs_v7', 'results': 'supplement_v9_build/parts/results_v9d3r2'},
    stage='P5.15 S56 W-v9j: supplement v9 DRAFT 3 revision 2, stage 3, at Overleaf 43f4a56 (draft 3 with the author '
          'rulings of 2026-12-19 on draft 3: the S3-C4 sentence on the representative summer day of 2030 and both '
          '"available capacity" -> "available energy" (S3-C5) in s9.tex; S3-L1 kept; every number, class, D-identifier, '
          'dataset, CSV, figure, table, label and every other text as in draft 3)',
    name_tag='v9_draft3r2', record_name='supplement_v9_draft3r2_43f4a56_record.json',
    csv_label='v9 draft 3 revision 2: CSVs against the v8 data package: S8_pairwise_comparisons.csv changed (as in '
              'draft 2 revision 4), S5_centralized_cost_check.csv, S9_adn7_interaction_2030_summer.csv and '
              'S9_tn_generation_2030_summer.csv added, none removed; every other CSV byte-identical',
    same_files_as_record=V_ASSEMBLY['9-draft3']['same_files_as_record'] + (
        (V9D3_RECORD, r's[1-8]\.tex|supplement\.tex',
         'v9 draft 3 revision 2: s1-s8.tex and supplement.tex byte-identical to draft 3\'s'),),
    csv_against_record=(V9D3_RECORD, ()))

# revision 3 of draft 3 = stage 3.5 (P5.15 S56 W-v9k, --v9-draft3-rev 3; author order of 2026-12-19, TASKS.md
# "Supplement v9 -- stage 3.5"): the same assembly on the results part results_v9d3r3 (supp6_results.py --v9-draft3
# --v9-draft3-rev 3: every file of results_v9d3r2 byte for byte plus csv/S8_comparison_inputs.csv, written from the
# source records), into manuscript_review/supplement_v9_draft3r3_43f4a56/ (refused if it exists). The data archive adds
# that CSV, its row in the Files table, its file block (description, column table) and, after the column table, the
# quantity table and the formulas of the 17 comparisons (README_NOTES below, adapted from the proposal's
# S8_calculation_guide.md without its "Optional calculation check"). The printed supplement is unchanged: s1-s9.tex and
# supplement.tex are checked equal to revision 2's, and the PDF and the .aux byte-identical to revision 2's (sha256 of
# its record). The record names revision 2 (zip, PDF, record sha256, commit) as v9.predecessor_revision. The default
# revision stays 1.
V9D3R3_DIR = os.path.join(MR, 'supplement_v9_draft3r3_43f4a56')
V9D3R3_RESULTS = os.path.join(MR, 'supplement_v9_build', 'parts', 'results_v9d3r3')
V9D3R2_RECORD = os.path.join(V9D3R2_DIR, 'supplement_v9_draft3r2_43f4a56_record.json')
V9D3R3_PROPOSAL = os.path.join(MR, 'supplement_v9_proposals', 'JES_S8_reproducibility_proposal.zip')
V9D3R3_CSV = 'S8_comparison_inputs.csv'
V9D3R3_FILE_TEXT = dict(V9D3_FILE_TEXT)
V9D3R3_FILE_TEXT[V9D3R3_CSV] = (
    'Inputs for recalculating the difference of the 17 comparisons D49 to D52, D62, D63, D65, D66, D68, D85 to D87 and '
    'D89 to D93 of Table S12 from previously evaluated operating schedules: two cost components of two scenario-set '
    'evaluations, the undiscounted operating cost of three expected-profile evaluations by planning period, and the '
    'planning cost of the seven error-allowance evaluations at two depths. Each row is identified by evaluation, '
    'quantity and index. The quantities and the formulas follow the column table.')
V9D3R3_README_NOTES = (
    '',
    'Quantities of the column quantity (amounts in EUR, full precision):',
    '',
    '| quantity | index | evaluations | definition |',
    '|---|---|---|---|',
    '| `flexibility_cost_internal` | horizon | E64, E66 | expected discounted cost of the flexibility activated in the '
    'ADNs over the planning horizon |',
    '| `generation_cost` | horizon | E64, E66 | expected discounted cost of conventional generation in the TN over the '
    'planning horizon |',
    '| `operating_cost_undiscounted` | 2025, 2030, 2035 | E14, E17, E23 | operating cost of the five-year planning period '
    'starting in the indicated year, weighted by the calendar years and days that the representative days stand for '
    'but not discounted; interface settlement excluded |',
    '| `pilot_planning_cost` | k_star of the evaluation, or 175 | E14 to E20 | total planning cost F at the cycle at '
    'which the residual-based stopping rule would have stopped the evaluation (column k_star of '
    'S7_evaluation_record.csv), or at cycle 175 |',
    '',
    '#### Recalculating the 17 comparisons',
    '',
    'The formulas below give the column difference of S8_pairwise_comparisons.csv for D49 to D52, D62, D63, D65, D66, '
    'D68, D85 to D87 and D89 to D93 from this file and S7_evaluation_record.csv. They use the evaluated operating '
    'schedules and do not rerun the investment selection or the operational optimization. They recalculate the '
    'difference only, not its resolution terms or its class.',
    '',
    'Notation: F, I and C are the columns F_eur, I_eur and C_salvage_eur of S7_evaluation_record.csv (total planning '
    'cost, investment cost and terminal credit in the objective; an empty credit counts as 0), with the E-number of the '
    'evaluation as subscript: F23 is F_eur of E23. Use the unrounded values. A negative difference against no storage '
    'is a positive net saving.',
    '',
    '**Terminal credit (D49, D50, D65, D66, D85, D86, D87).** These seven differences need only '
    'S7_evaluation_record.csv and the following assumptions. The 1 MVA and 1.25 MVA plans (E23 and E24 with the credit '
    'in the objective, E54 and E55 without it) have 4 MWh installed at node 5 in 2030; with a calendar lifetime of 15 '
    'years, 5 of the 15 years remain at the end of the horizon (2040). Set L = 5/15 and',
    '',
    '- B = C71, the credit of the selected plan without aging (E71): the full remaining-life credit of the energy '
    'capacity, its SoH headroom being complete;',
    '- H = C23 / B, the normalized SoH headroom of E23;',
    '- M = (B / L) * min(L, H), the credit of E23 under convention (ii);',
    '- K = (I24 - I23) / 0.25 * L / 1.02^10, the discounted residual value of the 1 MVA converter. The two plans differ '
    'only by 0.25 MVA of converter rating; I is discounted to 2025 from the installation year 2030, and the factor '
    '1.02^10 moves it to the end of the horizon, from which every credit is discounted (15 years at 2 %). The 1.25 MVA '
    'converter has the residual value 1.25 * K.',
    '',
    'E54 and E55 have no terminal credit in their objectives; a credit that is constant for a plan does not change '
    'which of its operating schedules is optimal.',
    '',
    '| comparison | convention | difference (EUR) |',
    '|---|---|---|',
    '| D49 | (iv) | F23 - K - F14 |',
    '| D50 | (v) | F54 - B - K - F14 |',
    '| D65 | (ii) | F23 + C23 - M - F14 |',
    '| D66 | (iii) | F54 - B - F14 |',
    '| D85 | (iv) | F24 - F23 - 0.25 * K |',
    '| D86 | (v) | F55 - F54 - 0.25 * K |',
    '| D87 | (iii) | F55 - F54 (B cancels) |',
    '',
    'The conventions are those of Table C.3 of the paper: (i) remaining-life fraction times SoH headroom (the credit in '
    'the objective), (ii) the smaller of the two fractions, (iii) remaining-life fraction only, (iv) (i) plus the '
    'converter residual value, (v) (iii) plus the converter residual value. D65 keeps the operating schedule obtained '
    'under convention (i): the formula gives this fixed-dispatch value only, not the other end of the range of D65 '
    '(bracket_eur in the column other_terms).',
    '',
    '**Fixed operation at other discount rates (D51, D52, D89 to D93).** For plan i (E14, E17 or E23), let Q(i, y) be '
    'operating_cost_undiscounted of the planning period starting in year y, and t the installation year minus 2025 '
    '(t = 0 for E14 and E17, t = 5 for E23). For a discount rate r (a decimal):',
    '',
    '    F(i, r) = sum over y = 2025, 2030, 2035 of Q(i, y) / (1 + r)^(y - 2025)',
    '              + I(i) * (1.02 / (1 + r))^t',
    '              - C(i) * (1.02 / (1 + r))^15',
    '',
    'At r = 0.02 this is F_eur of S7_evaluation_record.csv. The difference is F(i, r) - F(E14, r): at r = 0, 0.05 and '
    '0.08 it gives D93, D51 and D52 for i = E23, and D90, D91 and D92 for i = E17. D89 is 100 r at the zero of '
    'F(E17, r) - F(E14, r), found by bisection on the interval from 0.02 to 0.05. The operating schedules stay those '
    'evaluated at 2 %; D89 is a crossing for these fixed schedules and implies nothing about a plan re-optimized at '
    'another rate.',
    '',
    '**Scenario-set components (D62, D63).** D62 is flexibility_cost_internal of E66 minus that of E64; D63 is '
    'generation_cost of E66 minus that of E64. They are components: the total planning cost includes other terms.',
    '',
    '**Error allowance (D68).** For each of E14 to E20, let d(n) = P(n, k_star(n)) - P(n, 175), where P(n, k) is '
    'pilot_planning_cost of evaluation n at index k and k_star(n) the column k_star of S7_evaluation_record.csv. For '
    'the nine pairs (a, b) with a one of E17 to E19 and b one of E14 to E16, and the six pairs with a = E20 and b one of '
    'E14 to E19, the offset is |d(a) - d(b)|. D68 is twice the largest of these 15 offsets (other_terms gives the '
    'largest offset). The cycle-300 values of S7_evaluation_record.csv are not used here.')
V_ASSEMBLY['9-draft3r3'] = dict(
    V_ASSEMBLY['9-draft3r2'],
    part_dirs={'inputs': V9D1_INPUTS, 'results': V9D3R3_RESULTS},
    parts={'inputs': 'inputs_v7', 'results': 'supplement_v9_build/parts/results_v9d3r3'},
    counts=dict(V8_EXPECTED_COUNTS, csv=V8_EXPECTED_COUNTS['csv'] + 4),
    stage='P5.15 S56 W-v9k: supplement v9 DRAFT 3 revision 3 (stage 3.5), at Overleaf 43f4a56 (revision 2 with the '
          'author order of 2026-12-19 for stage 3.5: the data archive adds S8_comparison_inputs.csv, written from the '
          'source records, and its README section with the formulas of the 17 comparisons; the printed supplement, '
          'every number, class, D-identifier and every other CSV as in revision 2)',
    file_text=V9D3R3_FILE_TEXT,
    units={**V_ASSEMBLY['9-draft3r2'].get('units', {}), (V9D3R3_CSV, 'amount_EUR'): 'EUR'},
    name_tag='v9_draft3r3', record_name='supplement_v9_draft3r3_43f4a56_record.json',
    csv_added=V_ASSEMBLY['9-draft3r2']['csv_added'] + (V9D3R3_CSV,),
    csv_label='v9 draft 3 revision 3: CSVs against the v8 data package: S8_pairwise_comparisons.csv changed (as in '
              'draft 2 revision 4), S5_centralized_cost_check.csv, S9_adn7_interaction_2030_summer.csv, '
              'S9_tn_generation_2030_summer.csv and S8_comparison_inputs.csv added, none removed; every other CSV '
              'byte-identical',
    same_files_as_record=V_ASSEMBLY['9-draft3r2']['same_files_as_record'] + (
        (V9D3R2_RECORD, r's[1-9]\.tex|supplement\.tex',
         'v9 draft 3 revision 3: s1-s9.tex and supplement.tex byte-identical to revision 2\'s'),),
    csv_against_record=(V9D3R2_RECORD, (V9D3R3_CSV,)),
    file_notes={V9D3R3_CSV: V9D3R3_README_NOTES},
    data_identifiers=((V9D3R3_CSV, 'quantity'),),
    printed_as_record=V9D3R2_RECORD)


def main_v9_draft3(args):
    """The supplement v9 DRAFT 3 at Overleaf 43f4a56: main_v6 on inputs_v7 and the results part results_v9d3
    (supp6_results.py --v9-draft3); predecessor = supplement v8 (record, zip, PDF); draft 1 and draft 2 revision 4 named
    (their records, zips and PDFs committed and clean). --results-part DIR (scratch, with --out-dir only) assembles on a
    results part built outside the repository. The output directory must not exist. --v9-draft3-rev 2 (task W-v9j):
    revision 2 on results_v9d3r2 into supplement_v9_draft3r2_43f4a56/, draft 3 (revision 1) as the predecessor
    revision. --v9-draft3-rev 3 (task W-v9k, stage 3.5): revision 3 on results_v9d3r3 into
    supplement_v9_draft3r3_43f4a56/, revision 2 as the predecessor revision (draft 3 revision 1 named)."""
    if args.v8_draft or args.v8_draft_at or args.v8_rev is not None or args.v8_final_at or args.force_new_version or \
            args.regenerate_version is not None or args.v9_draft1_at or args.v9_draft2_at:
        raise SystemExit('refused: --v9-draft3-at excludes every --v8-* mode, --v9-draft1-at, --v9-draft2-at, '
                         '--force-new-version and --regenerate-version')
    rev = args.v9_draft3_rev
    rev_results, rev_dir = {1: (V9D3_RESULTS, V9D3_DIR), 2: (V9D3R2_RESULTS, V9D3R2_DIR),
                            3: (V9D3R3_RESULTS, V9D3R3_DIR)}[rev]
    results = rev_results
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
        if out_dir == REPO or out_dir.startswith(REPO + os.sep):
            raise SystemExit('refused: --out-dir must be outside the repository (scratch copies only)')
        canonical = False
        if args.results_part:
            results = os.path.abspath(args.results_part)
            if results == REPO or results.startswith(REPO + os.sep):
                raise SystemExit('refused: --results-part must be outside the repository (a scratch part); the '
                                 f'repository part is {rev_results}')
    else:
        if args.results_part:
            raise SystemExit('refused: --results-part needs --out-dir (scratch only)')
        out_dir, canonical = os.path.join(REPO, rev_dir), True
        if os.environ.get('TECTONIC_CACHE_DIR'):
            raise SystemExit('refused: the canonical draft 3 compiles with the canonical Tectonic cache; unset '
                             'TECTONIC_CACHE_DIR')
    if os.path.exists(out_dir):
        _log(f'refused: {out_dir} exists; an existing draft is never overwritten')
        return 1
    if not os.path.isfile(os.path.join(REPO, results, 'provenance.json')):
        _log(f'refused: no results part at {results} (supp6_results.py --v9-draft3 [--v9-draft3-rev 2|3] writes it)')
        return 1
    recs = dict(_version_records())
    if max(recs) != 8:
        _log(f'refused: the latest committed version is {max(recs)}, not 8')
        return 1
    v8rec = _json(os.path.relpath(recs[8], REPO))
    v8dir = os.path.dirname(os.path.relpath(recs[8], REPO))
    zp, pp = os.path.join(v8dir, v8rec['zip']['name']), os.path.join(v8dir, v8rec['pdf']['name'])
    if not (_sha(zp) == v8rec['zip']['sha256'] and _sha(pp) == v8rec['pdf']['sha256'] and
            all(_committed_clean(x) for x in (os.path.relpath(recs[8], REPO), zp, pp))):
        _log('refused: the v8 zip / PDF on disk differ from the v8 record, or are not committed and clean')
        return 1
    d1 = _json(V9D1_RECORD)
    d1z, d1p = os.path.join(V9D1_DIR, d1['zip']['name']), os.path.join(V9D1_DIR, d1['pdf']['name'])
    r4 = _json(V9D2R4_RECORD)
    r4z, r4p = os.path.join(V9D2R4_DIR, r4['zip']['name']), os.path.join(V9D2R4_DIR, r4['pdf']['name'])
    if not (_sha(d1z) == d1['zip']['sha256'] and _sha(d1p) == d1['pdf']['sha256'] and
            all(_committed_clean(x) for x in (V9D1_RECORD, d1z, d1p))):
        _log('refused: the draft-1 zip / PDF on disk differ from its record, or are not committed and clean')
        return 1
    if not (_sha(r4z) == r4['zip']['sha256'] and _sha(r4p) == r4['pdf']['sha256'] and
            all(_committed_clean(x) for x in (V9D2R4_RECORD, r4z, r4p, os.path.join(V9D2R4_DIR, V6_TEX))) and
            (r4.get('v9') or {}).get('rev') == 4):
        _log('refused: the draft-2 revision-4 zip / PDF / supplement.tex on disk differ from its record, or are not '
             'committed and clean')
        return 1
    predecessor = {'version': 8, 'record': os.path.relpath(recs[8], REPO), 'zip': v8rec['zip']['name'],
                   'zip_sha256': v8rec['zip']['sha256'], 'pdf': os.path.join(v8dir, v8rec['pdf']['name']),
                   'pdf_sha256': v8rec['pdf']['sha256'], 'record_sha256': _sha(os.path.relpath(recs[8], REPO))}
    pred_rev = {'draft': 2, 'rev': 4, 'dir': V9D2R4_DIR, 'record': V9D2R4_RECORD, 'record_sha256': _sha(V9D2R4_RECORD),
                'zip': r4['zip']['name'], 'zip_sha256': r4['zip']['sha256'], 'pdf': r4p,
                'pdf_sha256': r4['pdf']['sha256'], 'pdf_pages': r4['pdf']['pages'], 'results_part': V9D2R4_RESULTS,
                'commit': _git('log', '-1', '--format=%H', '--', V9D2R4_DIR)}
    r = subprocess.run(['git', 'rev-parse', '--verify', '--quiet', V9D3_REV + '^{commit}'], capture_output=True,
                       text=True, cwd=os.path.join(REPO, MS_CLONE))
    if r.returncode or not r.stdout.strip().startswith(V9D3_REV):
        _log(f'refused: {V9D3_REV} is not a commit of the clone {MS_CLONE}')
        return 1
    prov_all = _json(os.path.join(results, 'provenance.json'))
    rprov = prov_all.get('v9_draft3') or {}
    if rprov.get('task') != 'W-v9d':
        _log(f'refused: the results part {results} is not a draft-3 part (provenance v9_draft3 missing)')
        return 1
    r2prov = prov_all.get('v9_draft3r2') or {}
    r3prov = prov_all.get('v9_draft3r3') or {}
    if (rev >= 2) != bool(r2prov) or (rev >= 2 and (r2prov.get('task'), r2prov.get('rev')) != ('W-v9j', 2)) or \
            (rev == 3) != bool(r3prov) or (rev == 3 and (r3prov.get('task'), r3prov.get('rev')) != ('W-v9k', 3)):
        _log(f'refused: the results part {results} is not a revision-{rev} part of draft 3 (provenance v9_draft3r2 '
             f'{"present" if r2prov else "missing"}, v9_draft3r3 {"present" if r3prov else "missing"})')
        return 1
    if rev >= 2:    # the predecessor revision: draft 3 (revision 1) as committed (its record, zip and PDF)
        d3 = _json(V9D3_RECORD)
        d3z, d3p = os.path.join(V9D3_DIR, d3['zip']['name']), os.path.join(V9D3_DIR, d3['pdf']['name'])
        if not (_sha(d3z) == d3['zip']['sha256'] and _sha(d3p) == d3['pdf']['sha256'] and
                all(_committed_clean(x) for x in (V9D3_RECORD, d3z, d3p, os.path.join(V9D3_DIR, V6_TEX))) and
                (d3.get('v9') or {}).get('task') == 'W-v9d'):
            _log('refused: the draft-3 zip / PDF / supplement.tex on disk differ from its record, or are not committed '
                 'and clean')
            return 1
        pred_rev_r4 = pred_rev
        pred_rev = {'draft': 3, 'rev': 1, 'dir': V9D3_DIR, 'record': V9D3_RECORD, 'record_sha256': _sha(V9D3_RECORD),
                    'zip': d3['zip']['name'], 'zip_sha256': d3['zip']['sha256'], 'pdf': d3p,
                    'pdf_sha256': d3['pdf']['sha256'], 'pdf_pages': d3['pdf']['pages'], 'results_part': V9D3_RESULTS,
                    'commit': _git('log', '-1', '--format=%H', '--', V9D3_DIR)}
    if rev == 3:    # the predecessor revision: revision 2 as committed (its record, zip, PDF and supplement.tex)
        d3r2 = _json(V9D3R2_RECORD)
        r2z, r2p = os.path.join(V9D3R2_DIR, d3r2['zip']['name']), os.path.join(V9D3R2_DIR, d3r2['pdf']['name'])
        if not (_sha(r2z) == d3r2['zip']['sha256'] and _sha(r2p) == d3r2['pdf']['sha256'] and
                all(_committed_clean(x) for x in (V9D3R2_RECORD, r2z, r2p, os.path.join(V9D3R2_DIR, V6_TEX))) and
                ((d3r2.get('v9') or {}).get('task'), (d3r2.get('v9') or {}).get('rev')) == ('W-v9j', 2)):
            _log('refused: the revision-2 zip / PDF / supplement.tex on disk differ from its record, or are not '
                 'committed and clean')
            return 1
        pred_rev_d3 = pred_rev
        pred_rev = {'draft': 3, 'rev': 2, 'dir': V9D3R2_DIR, 'record': V9D3R2_RECORD,
                    'record_sha256': _sha(V9D3R2_RECORD), 'zip': d3r2['zip']['name'], 'zip_sha256': d3r2['zip']['sha256'],
                    'pdf': r2p, 'pdf_sha256': d3r2['pdf']['sha256'], 'pdf_pages': d3r2['pdf']['pages'],
                    'results_part': V9D3R2_RESULTS, 'commit': _git('log', '-1', '--format=%H', '--', V9D3R2_DIR)}
        if not _committed_clean(V9D3R3_PROPOSAL):
            _log(f'refused: {V9D3R3_PROPOSAL} is not committed and clean')
            return 1
    key = f'9-draft3@{V9D3_REV}' + ('' if rev == 1 else f'r{rev}')
    V_ASSEMBLY[key] = dict(V_ASSEMBLY[{1: '9-draft3', 2: '9-draft3r2', 3: '9-draft3r3'}[rev]],
                           part_dirs={'inputs': V9D1_INPUTS, 'results': results}, v9_info={
        'draft': 3, 'stage': 3, 'task': 'W-v9d', 'status': 'draft (nothing final)', 'manuscript_rev': V9D3_REV,
        'manuscript_commit_full': r.stdout.strip(), 'clone': MS_CLONE, 'predecessor': predecessor,
        'predecessor_revision': pred_rev,
        'parts': {'inputs': V9D1_INPUTS, 'results': results}, 'results_part_scratch': results != rev_results,
        'draft_1': {'dir': V9D1_DIR, 'record': V9D1_RECORD, 'record_sha256': _sha(V9D1_RECORD),
                    'zip': d1['zip']['name'], 'zip_sha256': d1['zip']['sha256'], 'pdf_sha256': d1['pdf']['sha256']},
        'stage_3_order': rprov.get('order'),
        'text_source': f'{V9D3_PROPOSAL} (sha256 {_sha(V9D3_PROPOSAL)}): s9.tex with the Planner corrections S3-C1 and '
                       'S3-C2; the added sentence of opening-paragraph.tex; the S1-S8 text as in draft 2 revision 4',
        'opening_sentence': V9D3_FRONT_SENTENCE,
        'planner_corrections': (rprov.get('s9_tex') or {}).get('planner_corrections'),
        's9_edits': (rprov.get('s9_tex') or {}).get('edits'),
        'dropped_caption_facts': (rprov.get('s9_tex') or {}).get('dropped_caption_facts'),
        'table_captions': (rprov.get('s9_tex') or {}).get('table_captions'),
        'datasets': rprov.get('datasets'), 'e14_e23': rprov.get('e14_e23'),
        'layout': 'two 2 x 2 seasonal grids (Figures S13-S16, S17-S20): minipages of 0.45\\textwidth, a centred '
                  '0.025\\textwidth gap, width only (aspect ratios kept), independent captions and labels; caption '
                  'package (loaded in the preamble since v6) \\captionsetup{font=small,skip=3pt} inside each grid',
        'unchanged_from_rev4': 'every number, class, D-identifier, table body (Tables S13-S17), figure asset, s1-s8.tex '
                               'and every CSV of revision 4'})
    if rev >= 2:
        V_ASSEMBLY[key]['v9_info'].update({
            'rev': 2, 'task': 'W-v9j', 'draft_3_task': 'W-v9d', 'draft_2_rev4': pred_rev_r4,
            'author_rulings_rev2': r2prov.get('author_rulings'),
            'author_rulings_rev2_items': [
                'S3-L1 accepted: the consecutive 2 x 2 grids kept at their current dimensions (layout unchanged)',
                'S3-C4: the S9 sentence on the representative summer day of 2030 in the author\'s wording',
                'S3-C5: both "available capacity" in s9.tex replaced with "available energy" (the figure legends)',
                'stage 3 provisionally accepted pending the author\'s visual and editorial review of revision 2; '
                'stage 3.5 held (not incorporated)'],
            'text_source': f'draft 3 ({V9D3_DIR}) with the author rulings S3-C4 and S3-C5 on s9.tex; draft 3: '
                           f'{V9D3_PROPOSAL} (sha256 {_sha(V9D3_PROPOSAL)}): s9.tex with the Planner corrections S3-C1 '
                           'and S3-C2; the added sentence of opening-paragraph.tex; the S1-S8 text as in draft 2 '
                           'revision 4',
            's9_edits_rev2': (r2prov.get('s9_tex') or {}).get('edits'),
            'dropped_caption_facts': (r2prov.get('s9_tex') or {}).get('dropped_caption_facts'),
            'dropped_caption_facts_quote_updated': (r2prov.get('s9_tex') or {}).get('dropped_caption_facts_quote_updated'),
            'unchanged_from_draft3': r2prov.get('unchanged_from_draft3')})
    if rev == 3:
        ci = r3prov.get('comparison_inputs') or {}
        V_ASSEMBLY[key]['v9_info'].update({
            'rev': 3, 'task': 'W-v9k', 'stage_label': '3.5', 'draft_3_rev2_task': 'W-v9j', 'draft_3_rev1': pred_rev_d3,
            'baseline': 'draft 3 revision 2, accepted by the author on 2026-12-19 after independent visual and '
                        'editorial review (the approved baseline; v9.predecessor_revision)',
            'stage_3_5_order': r3prov.get('order'),
            'stage_3_5_proposal': dict(r3prov.get('proposal') or {}, path=V9D3R3_PROPOSAL,
                                       sha256_on_disk=_sha(V9D3R3_PROPOSAL)),
            'stage_3_5_added': {'csv': V9D3R3_CSV, 'rows': ci.get('n_rows'), 'columns': ci.get('columns'),
                                'writer': ci.get('writer'), 'sources': ci.get('sources'),
                                'against_proposal': ci.get('against_proposal'),
                                'readme': 'the Files row, the file block (description and column table) and, after '
                                          'the column table, the quantity table and the formulas of the 17 '
                                          'comparisons, adapted from the proposal\'s S8_calculation_guide.md without '
                                          'its "Optional calculation check" (the proposal\'s reproduce.py stays an '
                                          'internal verification tool and is not shipped)',
                                'readme_notes': list(V9D3R3_README_NOTES)},
            'comparisons_made_reproducible': ['D49', 'D50', 'D51', 'D52', 'D62', 'D63', 'D65', 'D66', 'D68', 'D85',
                                              'D86', 'D87', 'D89', 'D90', 'D91', 'D92', 'D93'],
            'printed_supplement': 'unchanged: s1-s9.tex, supplement.tex, the PDF and the .aux byte-identical to '
                                  'revision 2',
            'unchanged_from_rev2': r3prov.get('unchanged_from_rev2')})
    if rev == 1:
        _log(f'v9 draft 3 at {V9D3_REV}: out_dir {out_dir} (canonical {canonical}); results part {results}; predecessor '
             f'v8 {predecessor["zip"]}; predecessor revision draft 2 rev 4 {pred_rev["zip"]} (commit '
             f'{pred_rev["commit"][:8]})')
    else:
        _log(f'v9 draft 3 rev {rev} at {V9D3_REV}: out_dir {out_dir} (canonical {canonical}); results part {results}; '
             f'predecessor v8 {predecessor["zip"]}; predecessor revision draft 3' + (' rev 2' if rev == 3 else '') +
             f' {pred_rev["zip"]} (commit {pred_rev["commit"][:8]})')
    return main_v6(out_dir, 9, predecessor, canonical, assembly=key)


def v9_ms_range_refs(tex, by_kind_num, cited):
    """Every number inside a range citation ('Sections~S6--S8'), resolved like v6_ms_references."""
    out = []
    for i, ln in enumerate(tex.splitlines(), 1):
        if ln.lstrip().startswith('%'):
            continue
        for m in V9_MS_REF_RANGE_RX.finditer(ln):
            kind = V6_KIND_WORD[m.group(1)]
            for k in range(int(m.group(2)), int(m.group(3)) + 1):
                it = by_kind_num.get((kind, f'S{k}'))
                out.append({'line': i, 'cited': m.group(0), 'kind': kind, 'number': f'S{k}',
                            'resolves_to': it['label'] if it else None, 'expected': cited.get((kind, f'S{k}'))})
    return out


def v8_term_scan(texts, terms=V8_TERMS):
    """[(file, line, term, match)] over the texts with identifiers masked, and the masked identifiers holding a term."""
    hits, exempt = [], []
    for name, text in texts:
        for ln_no, ln in enumerate(text.splitlines(), 1):
            for m in V8_IDENT_RX.finditer(ln):
                for term, rx in terms:
                    if rx.search(m.group(0)):
                        exempt.append({'file': name, 'line': ln_no, 'term': term, 'identifier': m.group(0)})
            masked = V8_IDENT_RX.sub('IDENT', ln)
            for term, rx in terms:
                for m in rx.finditer(masked):
                    hits.append({'file': name, 'line': ln_no, 'term': term, 'match': m.group(0)})
    return hits, exempt


def v8_ms_and_refs(tex, by_kind_num, cited):
    """The second numbers of plural citations ('Figures~S1 and~S2'), resolved like v6_ms_references."""
    out = []
    for i, ln in enumerate(tex.splitlines(), 1):
        if ln.lstrip().startswith('%'):
            continue
        for m in V8_MS_REF_AND_RX.finditer(ln):
            kind = V6_KIND_WORD[m.group(1)]
            it = by_kind_num.get((kind, m.group(2)))
            out.append({'line': i, 'cited': m.group(0), 'kind': kind, 'number': m.group(2),
                        'resolves_to': it['label'] if it else None, 'expected': cited.get((kind, m.group(2)))})
    return out


def v8_location_map(results_prov, v7_prov):
    """Table S12 v7 -> v8, row by row (draft 4 / final): the v8 rows in their order (carried: a v7 number; new), then
    the v7 rows not reported in v8 (dropped: no v8 number). Returns (csv bytes, rows, header)."""
    w8 = results_prov['s8_where_numbered_v8']
    v7 = {r['no']: r for r in v7_prov['s8_where_numbered']['rows']}
    rev = w8['rev']
    header = ['v8_no', 'v7_no', 'id', 'status', 'v7_where_6ecb61b', f'v8_where_{rev}', 'where_changed']
    rows = []
    for r in w8['rows']:
        o = v7.get(r['v7_no']) if r['v7_no'] else None
        if r['v7_no'] and (o is None or o['id'] != r['id']):
            raise RuntimeError(f'location map: v8 {r["no"]} ({r["id"]}) names v7 {r["v7_no"]}, which is {o and o["id"]}')
        ow, nw = '; '.join(o['entries']) if o else '', '; '.join(r['entries'])
        rows.append([r['no'], r['v7_no'] or 'new', r['id'], 'carried' if o else 'new', ow, nw,
                     ('yes' if ow != nw else 'no') if o else ''])
    for pid, no7 in sorted(w8['dropped_v7'].items(), key=lambda x: int(x[1][1:])):
        if v7[no7]['id'] != pid:
            raise RuntimeError(f'location map: dropped {pid} is v7 {no7} = {v7[no7]["id"]}')
        rows.append(['', no7, pid, 'dropped', '; '.join(v7[no7]['entries']), '', ''])
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator='\n')
    wr.writerow(header)
    wr.writerows(rows)
    return buf.getvalue().encode('utf-8'), rows, header


def main_v6(out_dir, version, predecessor, canonical, assembly=None, evidence_dir=None, built=None):
    """Version >= 6: assemble, compile, package. Everything is built in a temporary directory first; out_dir is written
    only when every check holds. v8 draft 4 / final: the location map goes to evidence_dir; final: built = the results
    part built in this run ({'results': {'tmp': abs dir, 'dest': rel dir under out_dir, 'logs': {name: bytes}, ...}})."""
    checks = []

    def check(name, ok, detail=None):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        if not ok:
            _log(f'CHECK FAILED: {name}: {detail}')

    key = version if assembly is None else assembly         # v8 draft 2: V_ASSEMBLY['8-draft2'] at version 8
    if key not in V_ASSEMBLY:
        _log(f'refused: no assembly configured for version {version} (V_ASSEMBLY)')
        return 1
    conf = V_ASSEMBLY[key]
    ms_rev = conf['ms_rev']
    V8 = bool(conf.get('v8'))       # the v8 draft (V_ASSEMBLY[8]); versions 6 and 7 take the defaults below
    fragments = conf.get('fragments', V6_FRAGMENTS)
    counts = conf.get('counts', V6_EXPECTED_COUNTS)
    file_text = conf.get('file_text', V6_FILE_TEXT)
    front = conf.get('front', V6_FRONT_MATTER)
    n_sec = counts['section']
    part_rel = dict(conf['part_dirs']) if conf.get('part_dirs') else \
        {p: os.path.join(V6_PARTS, conf['parts'][p]) for p in ('inputs', 'results')}     # v9 draft 1: own part dirs
    frag_rel = [os.path.join(part_rel[p], f) for p, f in fragments]
    fig_by_part = {p: sorted(os.listdir(os.path.join(REPO, part_rel[p], V6_FIG_DIR)))
                   for p in conf.get('fig_parts', ('inputs',))}
    fig_src = {f: os.path.join(part_rel[p], V6_FIG_DIR, f) for p, fs in fig_by_part.items() for f in fs}
    fig_names = sorted(fig_src)
    fig_rel = [fig_src[f] for f in fig_names]
    csv_rel = {f: os.path.join(part_rel[p], 'csv', f) for p in ('inputs', 'results')
               for f in sorted(os.listdir(os.path.join(REPO, part_rel[p], 'csv')))}
    meta_rel = [os.path.join(part_rel[p], f) for p in ('inputs', 'results') for f in ('provenance.json', 'checks.json')]
    inputs = frag_rel + fig_rel + [csv_rel[f] for f in sorted(csv_rel)] + meta_rel
    if canonical:
        built_tmp = [b_['tmp'] for b_ in (built or {}).values()]
        dirty = [f for f in inputs + [SCRIPT_REL] + [b_['writer'] for b_ in (built or {}).values()]
                 if not any(f.startswith(t + os.sep) for t in built_tmp) and not _committed_clean(f)]
        if dirty:
            _log(f'refused: the canonical run needs these committed and clean: {dirty}')
            return 1
    _log(f'v6: out_dir = {out_dir}; version {version}; predecessor {predecessor}')

    # ---- parts: their own checks, CSV inventory against provenance --------------------------------------------------
    prov = {p: _json(os.path.join(part_rel[p], 'provenance.json')) for p in ('inputs', 'results')}
    pchk = {p: _json(os.path.join(part_rel[p], 'checks.json')) for p in ('inputs', 'results')}
    for p in ('inputs', 'results'):
        check(f'{p} part: checks.json all_ok', pchk[p].get('all_ok') is True,
              {k: pchk[p].get(k) for k in ('n_checks', 'n_failed', 'n_ok')})
    check(f'{counts["csv"]} CSV files, prefixes S1-S{n_sec}, no name in both parts', len(csv_rel) == counts['csv'] and
          all(re.fullmatch(r'S[1-%d]_\w+\.csv' % n_sec, f) for f in csv_rel), sorted(csv_rel))
    if V8:
        check('v8: no figure file name in both parts', sum(len(v) for v in fig_by_part.values()) == len(fig_src),
              fig_by_part)
    check('every CSV has a file description', set(file_text) == set(csv_rel), sorted(set(file_text) ^ set(csv_rel)))
    csv_bytes_ = {f: open(os.path.join(REPO, r), 'rb').read() for f, r in csv_rel.items()}
    columns, nrows = {}, {}
    for f in sorted(csv_rel):
        rows = list(csv.reader(io.StringIO(csv_bytes_[f].decode('utf-8'))))
        header, nrows[f] = rows[0], len(rows) - 1
        if f[1] in '1234':
            pv = prov['inputs']['files'][f'csv/{f}']
            check(f'{f}: sha256 = inputs provenance', _sha_bytes(csv_bytes_[f]) == pv['sha256'])
            check(f'{f}: rows = inputs provenance', nrows[f] == pv['n_rows'], [nrows[f], pv['n_rows']])
            columns[f] = [(c['name'], c['unit'], c['description']) for c in pv['columns']]
        else:
            pv = prov['results']['csv'][f]['columns']
            check(f'{f}: header = results provenance column set', set(header) == set(pv), sorted(set(header) ^ set(pv)))
            units = conf.get('units', {})     # v9 draft 2: units of columns whose name suffix gives none
            columns[f] = [(h, units.get((f, h), v6_unit(h)), pv.get(h, '')) for h in header]
        check(f'{f}: header = column descriptions, in order', [c[0] for c in columns[f]] == header)
        check(f'{f}: every column described', all(c[2] for c in columns[f]))
        check(f'{f}: every row has the header width', all(len(r) == len(header) for r in rows[1:]))

    # ---- fragments: structure, labels, no preamble, no hard-coded S numbers ------------------------------------------
    frag_bytes = {f: open(os.path.join(REPO, r), 'rb').read() for (_, f), r in zip(fragments, frag_rel)}
    items, strays = [], []
    for _, f in fragments:
        t = frag_bytes[f].decode('utf-8')
        check(f'{f}: no \\documentclass / \\usepackage / \\begin{{document}}',
              not re.search(r'\\documentclass|\\usepackage|\\begin\{document\}', t))
        check(f'{f}: no hard-coded S number (Table / Section / Figure S<n>)',
              not re.search(r'(?:Tables?|Sections?|Figures?|Fig\.)[~ ]S\d', t))
        qp = v6_quote_paren_faults(t)
        check(f'{f}: every line balances its LaTeX quotes and parentheses', not qp, qp[:10])
        its, st = v6_structure(f, t)
        items += its
        strays += [(f, s) for s in st]
    check('every caption and section has its label; no stray label', all(i['label'] for i in items) and not strays,
          strays)
    labels = [i['label'] for i in items]
    check(f'labels unique across the {({8: "eight", 9: "nine"})[len(fragments)]} fragments',
          len(labels) == len(set(labels)))
    qp_missed = [t for t in V6_QP_PLANTS if not v6_quote_paren_faults(t)]
    check('quote / parenthesis balance check: every planted defect flagged (negative control)', not qp_missed, qp_missed)
    check('front matter balances its LaTeX quotes and parentheses', not v6_quote_paren_faults(front),
          v6_quote_paren_faults(front))
    counters = {'section': 0, 'table': 0, 'figure': 0}
    for it in items:
        counters[it['kind']] += 1
        it['static_number'] = f'S{counters[it["kind"]]}'
    check(f'{counts["section"]} sections, {counts["table"]} tables, {counts["figure"]} figures',
          counters == {k: counts[k] for k in counters}, counters)
    used_figs = sorted(i['file'] for i in items if i['kind'] == 'figure')
    check(f'the figures included are exactly the {counts["figure"]} figure files', used_figs == fig_names,
          [used_figs, fig_names])

    # ---- manuscript: title, references -------------------------------------------------------------------------------
    ms_now, ms_parts = v6_ms_text(ms_rev), v6_ms_text(MS_PARTS_REV)
    title = v6_title(ms_now.decode('utf-8'))
    check(f'title identical at {MS_PARTS_REV} and {ms_rev}', title == v6_title(ms_parts.decode('utf-8')))

    # ---- assemble in a temporary directory and compile ---------------------------------------------------------------
    tex_bytes = v6_supplement_tex(title, fragments, front)
    build = tempfile.mkdtemp(prefix='supp_v6_build_')
    try:
        os.makedirs(os.path.join(build, V6_FIG_DIR))
        with open(os.path.join(build, V6_TEX), 'xb') as h:
            h.write(tex_bytes)
        for f, b in frag_bytes.items():
            with open(os.path.join(build, f), 'xb') as h:
                h.write(b)
        fig_bytes = {f: open(os.path.join(REPO, r), 'rb').read() for f, r in zip(fig_names, fig_rel)}
        for f, b in fig_bytes.items():
            with open(os.path.join(build, V6_FIG_DIR, f), 'xb') as h:
                h.write(b)
        env = dict(os.environ, SOURCE_DATE_EPOCH=V6_SOURCE_DATE_EPOCH)
        cmd = [TECTONIC, '--only-cached', '--keep-logs', '--keep-intermediates', V6_TEX]
        _log(f'compiling: {" ".join(cmd)} (cwd = temporary build directory; SOURCE_DATE_EPOCH={V6_SOURCE_DATE_EPOCH})')
        res = subprocess.run(cmd, cwd=build, env=env, capture_output=True)
        tect_version = subprocess.run([TECTONIC, '--version'], capture_output=True, text=True).stdout.strip()
        stem = V6_TEX[:-4]
        outs = {}
        for ext in ('pdf', 'aux', 'log'):
            p = os.path.join(build, f'{stem}.{ext}')
            outs[ext] = open(p, 'rb').read() if os.path.exists(p) else None
    finally:
        shutil.rmtree(build)
    _log(f'tectonic exit {res.returncode}')
    check('tectonic exit 0', res.returncode == 0, res.returncode)
    if outs['pdf'] is None or outs['aux'] is None or outs['log'] is None:
        _log('refused: the compile produced no pdf / aux / log')
        return 1
    log_text = outs['log'].decode('utf-8', errors='replace')
    diag = v6_log_diagnostics(log_text, res.stderr.decode('utf-8', errors='replace'))
    check('zero LaTeX errors', not diag['errors'], diag['errors'])
    check('zero undefined references or citations', not diag['undefined_references'], diag['undefined_references'])
    check('zero multiply-defined labels', not diag['multiply_defined'], diag['multiply_defined'])
    check(f'no overfull box above {V6_OVERFULL_LIMIT_PT} pt', all(x <= V6_OVERFULL_LIMIT_PT for x in diag['overfull_pt']),
          diag['overfull_pt'])
    check('no rerun requested in the final pass', not diag['rerun_requested'])
    if conf.get('printed_as_record'):   # v9 draft 3 rev 3: the printed supplement = the predecessor revision's
        pr_files = {x['name']: x['sha256'] for x in _json(conf['printed_as_record'])['files']}
        check(f'the PDF and the .aux byte-identical to {conf["printed_as_record"]} (sha256 of its record)',
              _sha_bytes(outs['pdf']) == pr_files.get(V6_PDF) and
              _sha_bytes(outs['aux']) == pr_files.get(f'{V6_LOG_DIR}/supplement.aux'),
              {'pdf': [_sha_bytes(outs['pdf']), pr_files.get(V6_PDF)],
               'aux': [_sha_bytes(outs['aux']), pr_files.get(f'{V6_LOG_DIR}/supplement.aux')]})

    # ---- the map: .aux numbers against the static count ------------------------------------------------------------
    aux = {m.group(1): (m.group(2), m.group(3)) for m in V6_AUX_RX.finditer(outs['aux'].decode('utf-8'))}
    for it in items:
        it['number'], it['page'] = aux.get(it['label'], (None, None))
    check('every label in the .aux, number = the static count',
          all(it['number'] == it['static_number'] for it in items),
          [(it['label'], it['number'], it['static_number']) for it in items if it['number'] != it['static_number']])
    by_kind_num = {(it['kind'], it['number']): it for it in items}
    for (kind, num), lab in sorted(conf['cited'].items()):
        got = by_kind_num.get((kind, num), {}).get('label')
        check(f'the manuscript\'s {kind} {num} is {lab}', got == lab, got)
    ms_refs = v6_ms_references(ms_now.decode('utf-8'), by_kind_num, conf['cited'])
    check(f'every numbered supplement reference in main.tex at {ms_rev} resolves as expected',
          all(r['resolves_to'] == r['expected'] and r['expected'] for x in ms_refs for r in x['numbered_refs']),
          [r for x in ms_refs for r in x['numbered_refs']])
    v8_info = {}
    locmap = None
    if V8:
        and_refs = v8_ms_and_refs(ms_now.decode('utf-8'), by_kind_num, conf['cited'])
        check(f'v8: the second numbers of plural citations at {ms_rev} ("Figures~S1 and~S2") resolve as expected',
              bool(and_refs) and all(r['resolves_to'] == r['expected'] and r['expected'] for r in and_refs), and_refs)
        cited_seen = {(r['kind'], r['number']) for x in ms_refs for r in x['numbered_refs']} | \
            {(r['kind'], r['number']) for r in and_refs}
        if conf.get('range_refs'):      # v9 draft 1: "Sections~S6--S8" -- every number inside the range
            range_refs = v9_ms_range_refs(ms_now.decode('utf-8'), by_kind_num, conf['cited'])
            check(f'v9: every number inside a range citation at {ms_rev} ("Sections~S6--S8") resolves as expected',
                  bool(range_refs) and all(r['resolves_to'] == r['expected'] and r['expected'] for r in range_refs),
                  range_refs)
            cited_seen |= {(r['kind'], r['number']) for r in range_refs}
            v8_info['range_citation_numbers'] = range_refs
        check(f'v8: every expected citation occurs in main.tex at {ms_rev}', cited_seen == set(conf['cited']),
              [sorted(cited_seen), sorted(conf['cited'])])
        keep_rec = conf.get('keep_numbers_record', V8_V7_RECORD)
        v7_map = {(m['kind'], m['number']): m['label'] for m in _json(keep_rec)['map']}
        keep = conf.get('keep_numbers') or V8_KEEP_NUMBERS
        if keep == 'all':       # v9 draft 1: every section, table and figure of the predecessor
            keep = sorted(v7_map, key=lambda x: (x[0], int(x[1][1:])))
        kept = {f'{k} {n}': [v7_map.get((k, n)), by_kind_num.get((k, n), {}).get('label')] for k, n in keep}
        check(conf.get('keep_numbers_label',
                       'v8: Sections S1-S8, Table S5 and Figures S1-S2 keep their v7 numbers (same label at the same '
                       'number)'),
              all(a and a == b for a, b in kept.values()) and
              (keep is V8_KEEP_NUMBERS or len(kept) == len(by_kind_num)), kept)
        v8_info[conf.get('keep_numbers_key', 'numbers_kept_from_v7')] = {
            conf.get('keep_numbers_record_key', 'v7_record'): keep_rec,
            conf.get('keep_numbers_record_key', 'v7_record') + '_sha256': _sha(keep_rec), 'kept': kept}
        v8_info['plural_citation_second_numbers'] = and_refs
        if conf.get('front_facts'):     # v9 draft 1: facts of the front matter, as stated in main.tex at ms_rev
            ff = [{'front': a, 'main': b, 'in_front': a in front, 'in_main': b in ms_now.decode('utf-8')}
                  for a, b in conf['front_facts']]
            check(f'v9: the front matter\'s facts are stated in main.tex at {ms_rev}',
                  all(x['in_front'] and x['in_main'] for x in ff), ff)
            v8_info['front_facts'] = ff

    # ---- README, SHA256SUMS, zip -------------------------------------------------------------------------------------
    shown = {f: [] for f in csv_rel}
    tab_csv = {}
    for lab, t in prov['inputs']['tables'].items():
        found = set()

        def walk(x):
            if isinstance(x, dict):
                if 'csv' in x:
                    found.add(os.path.basename(x['csv']))
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(t)
        tab_csv[lab] = found
    for lab, f in V6_TABLE_CSV_EXTRA.items():
        tab_csv.setdefault(lab, set()).add(f)
    for lab, t in prov['results']['tables'].items():
        tab_csv.setdefault(lab, set()).add(t['csv'])
    fig_csv = {i['label']: {os.path.basename((prov['inputs']['files'].get(f'figures/{i["file"]}') or
                                              prov['results'].get('figures', {})[i['file']])['data'])}
               for i in items if i['kind'] == 'figure'}
    for it in items:
        for f in sorted(tab_csv.get(it['label'], set()) | fig_csv.get(it['label'], set())):
            shown[f].append(it)
    check('every table and figure is linked to a CSV',
          all(tab_csv.get(i['label']) or fig_csv.get(i['label']) for i in items if i['kind'] != 'section'),
          [i['label'] for i in items if i['kind'] != 'section' and not (tab_csv.get(i['label']) or
                                                                         fig_csv.get(i['label']))])
    check('every linked CSV exists', all(f in csv_rel for s in list(tab_csv.values()) + list(fig_csv.values()) for f in s))
    sec_title = {it['number']: it['text'] for it in items if it['kind'] == 'section'}

    def shown_in(f):
        its = sorted(shown[f], key=lambda i: (i['kind'], int(i['number'][1:])))
        parts = []
        for kind in ('table', 'figure'):
            nums = [i['number'] for i in its if i['kind'] == kind]
            if nums:
                parts.append(('Table ' if len(nums) == 1 else 'Tables ') + ', '.join(nums) if kind == 'table' else
                             ('Figure ' if len(nums) == 1 else 'Figures ') + ', '.join(nums))
        return '; '.join(parts) if parts else 'none (data only)'
    R = []
    P = R.append
    P(f'# Supplementary data: "{title}"')
    P('')
    P('This archive holds the machine-readable data of the supplementary material of the paper. Each CSV file belongs '
      f'to one section of the supplementary material (file-name prefix S1 to S{n_sec}) and gives the data of its '
      'tables and '
      'figures at full precision, together with the further data stated for each file. `SHA256SUMS.txt` lists the '
      'SHA-256 hash of every other file in the archive.')
    P('')
    P('## Files')
    P('')
    P('| section | file | rows | columns | shown in |')
    P('|---|---|---|---|---|')
    for f in sorted(csv_rel, key=lambda x: (int(x[1]), list(csv_rel).index(x))):
        P(f'| {f[:2]} {sec_title[f[:2]]} | `{f}` | {nrows[f]} | {len(columns[f])} | {shown_in(f)} |')
    P('')
    P('## Conventions')
    P('')
    for c in conf.get('conventions', V6_README_CONVENTIONS):
        P(c)
    P('')
    P('## Columns of each file')
    for f in sorted(csv_rel, key=lambda x: (int(x[1]), list(csv_rel).index(x))):
        P('')
        P(f'### `{f}`')
        P('')
        P(f'Section {f[:2]} ({sec_title[f[:2]]}); shown in: {shown_in(f)}. {file_text[f]} '
          f'{nrows[f]} rows, {len(columns[f])} columns.')
        P('')
        P('| column | unit | definition |')
        P('|---|---|---|')
        for name, unit, dfn in v6_column_rows(columns[f]):
            P(f'| {name} | {v6_md(unit)} | {v6_md(dfn)} |')
        for ln in conf.get('file_notes', {}).get(f, ()):     # v9 draft 3 rev 3: text after the column table
            P(ln)
    readme_bytes = ('\n'.join(R) + '\n').encode('utf-8')
    rd = readme_bytes.decode('utf-8')
    check('README names every CSV and every column',
          all(f'`{f}`' in rd for f in csv_rel) and
          all(f'`{c[0]}`' in rd or re.fullmatch(r'h\d\d', c[0]) for f in csv_rel for c in columns[f]))
    if conf.get('csv_as_predecessor'):      # Sup-v7 (author item 3): the data package's CSVs = the predecessor's
        prev_members = {m['name']: m['sha256'] for m in _json(predecessor['record'])['members']}
        check('every CSV byte-identical to the predecessor\'s data package (sha256 of its record)',
              sorted(f for f in prev_members if f.endswith('.csv')) == sorted(csv_rel) and
              all(prev_members.get(f) == _sha_bytes(csv_bytes_[f]) for f in csv_rel),
              [f for f in csv_rel if prev_members.get(f) != _sha_bytes(csv_bytes_[f])])
    members = dict(csv_bytes_)
    members[README_NAME] = readme_bytes
    members['SHA256SUMS.txt'] = ''.join(f'{_sha_bytes(members[n])}  {n}\n' for n in sorted(members)).encode('utf-8')
    zbytes = build_zip(members)
    zsha = _sha_bytes(zbytes)
    zname = f'{NAME_STEM}_{conf.get("name_tag", f"v{version}")}_{zsha[:8]}.zip'
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        infos = z.infolist()
        check('zip: entries sorted, 1980-01-01, mode 0644, stored, = members',
              [i.filename for i in infos] == sorted(members) and
              all(i.date_time == ZIP_DATE and i.external_attr == ZIP_MODE and i.compress_type == zipfile.ZIP_STORED
                  for i in infos) and all(z.read(n) == members[n] for n in members))
        sums = dict(reversed(ln.split('  ', 1)) for ln in z.read('SHA256SUMS.txt').decode().splitlines())
        check('zip: SHA256SUMS.txt = every other entry', sums == {n: _sha_bytes(members[n]) for n in members
                                                                  if n != 'SHA256SUMS.txt'})

    # ---- terminology scan, with its negative control ------------------------------------------------------------------
    own = set(csv_rel) | {README_NAME, 'SHA256SUMS.txt'}
    pats = v6_scan_patterns(v6_def_names())
    texts = ([(V6_TEX, 'tex', tex_bytes.decode('utf-8'))] +
             [(f, 'tex', frag_bytes[f].decode('utf-8')) for _, f in fragments] +
             [(README_NAME, 'readme', rd)] +
             [(f + ' (header)', 'csv header', csv_bytes_[f].decode('utf-8').split('\n', 1)[0]) for f in sorted(csv_rel)])
    data_ids = sorted({r[c_] for f_, c_ in conf.get('data_identifiers', ())
                       for r in csv.DictReader(io.StringIO(csv_bytes_[f_].decode('utf-8')))})
    if data_ids:    # v9 draft 3 rev 3: the archive's own data identifiers (values of a declared CSV column) are
        # masked like its own file names; the exemption must mask nothing but function-name matches of those values
        hits_plain = v6_scan(texts, pats, own)
        own_scan = own | set(data_ids)
        hits = v6_scan(texts, pats, own_scan)
        extra = [h for h in hits_plain if h not in hits]
        check(f'terminology scan: the declared data identifiers {data_ids} (values of '
              f'{list(conf["data_identifiers"])}) mask only function-name matches of themselves',
              all(h['pattern'] == 'function name' and h['match'] in data_ids for h in extra) and
              len(hits_plain) == len(hits) + len(extra), extra)
    else:
        own_scan = own
        hits = v6_scan(texts, pats, own)
    check('terminology scan: 0 hits', not hits, hits[:50])
    ctrl = v6_negative_control(texts, pats, own_scan)
    check('terminology negative control: every planted string caught', all(c['caught'] for c in ctrl),
          [c for c in ctrl if not c['caught']])
    if V8:      # task W-v8a fact 3: the v8 terms, over every TeX part and the README; positive control on v7's TeX
        terms = conf.get('v8_terms', V8_TERMS)      # draft 2: narrowed to price-level phrases
        v8_texts = [(n, t) for n, k, t in texts if k == 'tex'] + [(README_NAME, rd)]
        v8_hits, v8_exempt = v8_term_scan(v8_texts, terms)
        check('v8 term scan (data-based, price-taker, original submission, old price labels as levels): 0 hits in '
              'supplement.tex, the nine fragments and the README', not v8_hits, v8_hits[:50])
        v7_texts = [(f, open(os.path.join(REPO, V8_V7_TEX, f), encoding='utf-8').read())
                    for f in [V6_TEX] + [x for _, x in V6_FRAGMENTS]]
        v7_hits, _ = v8_term_scan(v7_texts, terms)
        v7_count = {t: sum(h['term'] == t for h in v7_hits) for t, _ in terms}
        check('v8 term scan positive control: every term found in supplement v7\'s TeX', all(v7_count.values()),
              v7_count)
        csv_hits, csv_exempt = v8_term_scan([(f, csv_bytes_[f].decode('utf-8')) for f in sorted(csv_rel)], terms)
        if conf.get('v8_scan_ordinary'):
            ordinary = v8_term_scan([('ordinary', t) for t in conf['v8_scan_ordinary']], terms)[0]
            check('v8 draft 2 term scan negative control: no ordinary phrase flagged ("twice the largest difference", '
                  '"three times the larger range", the paper\'s own price levels)', not ordinary, ordinary)
            v8_info['term_scan_negative_control'] = {'phrases': list(conf['v8_scan_ordinary']), 'flagged': ordinary}
        v8_info['term_scan'] = {
            'terms': [[t, rx.pattern] for t, rx in terms], 'identifier_mask': V8_IDENT_RX.pattern,
            'texts': [n for n, _ in v8_texts], 'hits': v8_hits, 'exempt_identifiers': v8_exempt,
            'positive_control_v7': {'dir': V8_V7_TEX, 'files': {f: _sha(os.path.join(V8_V7_TEX, f))
                                                                for f, _ in v7_texts},
                                    'hits_per_term': v7_count, 'hits': v7_hits},
            'csv_contents_information_only': {'hits': csv_hits, 'exempt_identifiers': csv_exempt}}
        prev = {m['name']: m['sha256'] for m in _json(predecessor['record'])['members'] if m['name'].endswith('.csv')}
        same = sorted(f for f in csv_rel if prev.get(f) == _sha_bytes(csv_bytes_[f]))
        changed = sorted(f for f in csv_rel if f in prev and prev[f] != _sha_bytes(csv_bytes_[f]))
        added, removed = sorted(set(csv_rel) - set(prev)), sorted(set(prev) - set(csv_rel))
        check(conf.get('csv_label', 'v8: CSVs against the v7 data package: changed, added and removed exactly as '
                                    'declared; every other CSV byte-identical'),
              changed == sorted(conf.get('csv_changed', V8_CSV_CHANGED)) and
              added == sorted(conf.get('csv_added', V8_CSV_ADDED)) and
              removed == sorted(conf.get('csv_removed', V8_CSV_REMOVED)),
              {'changed': changed, 'added': added, 'removed': removed})
        v8_info[conf.get('csv_against_key', 'csv_against_v7')] = {
            'predecessor_record': predecessor['record'], 'identical': same, 'changed': changed, 'added': added,
            'removed': removed}
        if conf.get('same_files_as_predecessor'):   # v9 draft 1 (E1): figures and S5-S9 fragments = the predecessor's
            pf = {f['name']: f['sha256'] for f in _json(predecessor['record'])['files']}
            mine = {**{f'{V6_FIG_DIR}/{f}': _sha(r) for f, r in zip(fig_names, fig_rel)},
                    **{f: _sha_bytes(b) for f, b in frag_bytes.items()}}
            want = sorted(n for n in pf if re.fullmatch(conf['same_files_as_predecessor'], n))
            diff_ = [n for n in want if mine.get(n) != pf[n]]
            check(conf.get('same_files_label', 'v9: every figure file and fragment s5-s9.tex byte-identical to the '
                                               'predecessor\'s') + f' ({len(want)} files, sha256 of its record)',
                  bool(want) and not diff_ and sorted(n for n in mine if n in want) == want and
                  sorted(n for n in mine if n.startswith(V6_FIG_DIR + '/')) ==
                  sorted(n for n in want if n.startswith(V6_FIG_DIR + '/')), diff_)
            v8_info['files_against_predecessor'] = {'pattern': conf['same_files_as_predecessor'], 'compared': want,
                                                    'different': diff_}
        for rec_, pat_, lab_ in conf.get('same_files_as_record', ()):   # v9 draft 2: s1-s4.tex as in draft 1
            pf = {f['name']: f['sha256'] for f in _json(rec_)['files']}
            mine = {V6_TEX: _sha_bytes(tex_bytes), **{f: _sha_bytes(b) for f, b in frag_bytes.items()}}
            want = sorted(n for n in pf if re.fullmatch(pat_, n))
            diff_ = [n for n in want if mine.get(n) != pf[n]]
            check(f'{lab_} ({len(want)} files, sha256 of {rec_})',
                  bool(want) and not diff_ and sorted(n for n in mine if re.fullmatch(pat_, n)) == want, diff_)
            v8_info.setdefault('files_against_records', []).append(
                {'record': rec_, 'record_sha256': _sha(rec_), 'pattern': pat_, 'compared': want, 'different': diff_})
        if conf.get('csv_against_record'):    # v9 draft 3: the CSVs against draft 2 revision 4 (sha256 of its record)
            rec_, added_ = conf['csv_against_record']
            pm = {m['name']: m['sha256'] for m in _json(rec_)['members'] if m['name'].endswith('.csv')}
            same_r = sorted(f for f in csv_rel if pm.get(f) == _sha_bytes(csv_bytes_[f]))
            add_r = sorted(set(csv_rel) - set(pm))
            check(f'v9 draft 3: every CSV of {rec_} byte-identical ({len(pm)}); added exactly {sorted(added_)}; none '
                  f'removed', same_r == sorted(pm) and add_r == sorted(added_),
                  {'identical': len(same_r), 'added': add_r, 'removed': sorted(set(pm) - set(csv_rel))})
            v8_info['csv_against_record'] = {'record': rec_, 'record_sha256': _sha(rec_), 'identical': same_r,
                                             'added': add_r, 'removed': sorted(set(pm) - set(csv_rel))}
        if conf.get('tex_against_record'):    # v9 draft 3: supplement.tex = revision 4's with the one declared edit
            dir_, rec_, old_, new_ = conf['tex_against_record']
            pf = {f['name']: f['sha256'] for f in _json(rec_)['files']}
            prev_tex = open(os.path.join(REPO, dir_, V6_TEX), 'rb').read()
            n_old = prev_tex.decode('utf-8').count(old_)
            check(f'v9 draft 3: {V6_TEX} = {dir_}/{V6_TEX} (sha256 of {rec_}) with exactly the one declared edit of the '
                  f'opening', _sha_bytes(prev_tex) == pf.get(V6_TEX) and n_old == 1 and
                  prev_tex.decode('utf-8').replace(old_, new_, 1).encode('utf-8') == tex_bytes,
                  {'occurrences': n_old, 'record_sha256': pf.get(V6_TEX)})
            v8_info['tex_against_record'] = {'record': rec_, 'file': V6_TEX, 'old': old_, 'new': new_,
                                             'predecessor_sha256': pf.get(V6_TEX), 'sha256': _sha_bytes(tex_bytes)}
        if conf.get('price_lookup'):        # draft 3, ruling R1
            lk = dict(conf['price_lookup'])
            pairs = {}
            for f in sorted(csv_rel):
                rr = list(csv.DictReader(io.StringIO(csv_bytes_[f].decode('utf-8'))))
                if rr and 'record_price_multiplier' in rr[0] and 'price_level' in rr[0]:
                    pairs[f] = sorted({(r['record_price_multiplier'], r['price_level']) for r in rr
                                       if r['record_price_multiplier'] != ''})
            seen = sorted({x for v in pairs.values() for x in v})
            check('v8 draft 3 (R1): the README lookup record_price_multiplier -> price_level agrees with every CSV row '
                  'that has both columns, and every recorded identifier is in it',
                  all(lk.get(a) == b for a, b in seen) and {a for a, _ in seen} == set(lk),
                  {'lookup': lk, 'pairs': pairs})
            tab = [f'  | {a} | {b} |' for a, b in conf['price_lookup']]
            mult = [ln for ln in rd.splitlines() if re.search(r'multiplied by 2|divided by( the base-level multiplier)? '
                                                              r'?2|(?:\u00d7|\bx) ?2\b|\btimes 2\b', ln)]
            check('v8 draft 3 (R1): the README holds the lookup table once and says nowhere that prices are multiplied by '
                  '2 or that the level is a multiplier divided by 2', all(rd.count(t) == 1 for t in tab) and not mult,
                  mult)
            v8_info['price_lookup'] = {'table': [list(x) for x in conf['price_lookup']], 'csv_pairs': pairs,
                                       'readme_multiplier_lines': mult}
        if conf.get('superseded_drafts'):   # draft 3, ruling R4: the earlier drafts, from their committed records
            sd = []
            for d in conf['superseded_drafts']:
                rp = os.path.join(d['dir'], d['record'])
                r0 = _json(rp)
                zp, pp = os.path.join(d['dir'], r0['zip']['name']), os.path.join(d['dir'], r0['pdf']['name'])
                ent = {'draft': d['draft'], 'dir': d['dir'], 'record': rp, 'record_sha256': _sha(rp),
                       'manuscript_rev': d['manuscript_rev'], 'location_column_status': r0.get('location_column_status'),
                       'zip': r0['zip']['name'], 'zip_sha256': r0['zip']['sha256'], 'pdf': r0['pdf']['name'],
                       'pdf_sha256': r0['pdf']['sha256'], 'pdf_pages': r0['pdf']['pages'],
                       'commit': _git('log', '-1', '--format=%H', '--', d['dir'])}
                check(f'{conf.get("r4_label", "v8 draft 3 (R4)")}: superseded draft {d["draft"]} -- its zip and PDF on '
                      f'disk = its record; record, zip and PDF committed and clean', _sha(zp) == ent['zip_sha256'] and _sha(pp) ==
                      ent['pdf_sha256'] and all(_committed_clean(x) for x in (rp, zp, pp)) and
                      r0['manuscript']['overleaf_head_at_assembly'] == d['manuscript_rev'], ent)
                sd.append(ent)
            v8_info['superseded_drafts'] = sd
        if conf.get('location_map'):     # draft 4 / final: Table S12 v7 -> v8, the audit's --locmap input
            lm_bytes, lm_rows, lm_header = v8_location_map(prov['results'], _json(V8_V7_RESULTS_PROV))
            cnt = {k: sum(r[3] == k for r in lm_rows) for k in ('carried', 'new', 'dropped')}
            s8_rows = list(csv.DictReader(io.StringIO(csv_bytes_['S8_pairwise_comparisons.csv'].decode('utf-8'))))
            v7_rows = _json(V8_V7_RESULTS_PROV)['s8_where_numbered']['rows']
            check('v8 location map: every S8 row once (v8_no, v7_no as in S8_pairwise_comparisons.csv), every v7 row '
                  'once (carried or dropped)',
                  [(r[0], r[1]) for r in lm_rows if r[3] != 'dropped'] == [(r['no'], r['v7_no']) for r in s8_rows] and
                  sorted(r[1] for r in lm_rows if r[3] != 'new') == sorted(r['no'] for r in v7_rows),
                  cnt)
            ref = {}
            if conf.get('locmap_reference'):
                with open(os.path.join(REPO, conf['locmap_reference']), encoding='utf-8') as h:
                    ref = {r['v8_no']: r['v7_no'] for r in csv.DictReader(h)}
            mine = {r[0]: r[1] for r in lm_rows if r[3] != 'dropped'}
            agree = {'reference': conf.get('locmap_reference'),
                     'reference_sha256': _sha(conf['locmap_reference']) if conf.get('locmap_reference') else None,
                     'v8_v7_pairs_equal': mine == ref if ref else None,
                     'differences': sorted([k, ref.get(k), mine.get(k)] for k in set(ref) | set(mine)
                                           if ref.get(k) != mine.get(k)) if ref else None}
            if conf.get('locmap_reference_required'):
                check('v8 location map: the v8_no <-> v7_no correspondence equals the draft-1 map '
                      f'({conf["locmap_reference"]})', agree['v8_v7_pairs_equal'] is True, agree['differences'])
            locmap = {'name': V8_LOCMAP_NAME, 'bytes': lm_bytes, 'header': lm_header, 'counts': cnt,
                      'agreement_with_reference': agree}

    # ---- guards, then write --------------------------------------------------------------------------------------------
    fails = GUARD.verify(0)
    check('guards: 0 solves, 0 solver launches; pickle 0 / 0', not fails and not any(PICKLE_COUNTS.values()),
          {'verify_0': fails, 'pickle': dict(PICKLE_COUNTS)})
    n_fail = sum(not c['ok'] for c in checks)
    if n_fail:
        _log(f'refused: {n_fail} check(s) failed; nothing written')
        return 1
    files = {V6_TEX: tex_bytes, **frag_bytes, **{f'{V6_FIG_DIR}/{f}': b for f, b in fig_bytes.items()},
             V6_PDF: outs['pdf'], f'{V6_LOG_DIR}/supplement.aux': outs['aux'], f'{V6_LOG_DIR}/supplement.log': outs['log'],
             f'{V6_LOG_DIR}/tectonic_stdout.log': res.stdout, f'{V6_LOG_DIR}/tectonic_stderr.log': res.stderr,
             zname: zbytes}
    os.makedirs(os.path.join(out_dir, V6_FIG_DIR), exist_ok=True)
    os.makedirs(os.path.join(out_dir, V6_LOG_DIR), exist_ok=True)
    for name in sorted(files):
        with open(os.path.join(out_dir, name), 'xb') as h:
            h.write(files[name])
    part_commits = {p: _git('log', '-1', '--format=%H', '--', part_rel[p]) for p in ('inputs', 'results')}
    superseded = {p: {'dir': os.path.join(V6_PARTS, conf['superseded'][p]),
                      'commit': _git('log', '-1', '--format=%H', '--', os.path.join(V6_PARTS, conf['superseded'][p])),
                      'read': False} for p in ('inputs', 'results') if conf['superseded'].get(p)}
    record = {
        'stage': conf['stage'],
        'version': version, 'predecessor': predecessor,
        'zip': {'name': zname, 'sha256': zsha, 'bytes': len(zbytes), 'compression': 'ZIP_STORED',
                'entry_date_time': list(ZIP_DATE), 'entry_mode': oct(ZIP_MODE >> 16), 'entries_sorted': True,
                'pdf_inside': False,
                'pdf_inside_reason': 'the zip is the machine-readable data package (CSVs, README, SHA256SUMS); the PDF '
                                     'is delivered beside it, so the zip hash does not depend on the TeX engine'},
        'members': [{'name': n, 'sha256': _sha_bytes(members[n]), 'bytes': len(members[n]),
                     'rows': nrows.get(n), 'columns': len(columns[n]) if n in columns else None}
                    for n in sorted(members)],
        'files': [{'name': n, 'sha256': _sha_bytes(files[n]), 'bytes': len(files[n])} for n in sorted(files)],
        'pdf': {'name': V6_PDF, 'sha256': _sha_bytes(outs['pdf']), 'bytes': len(outs['pdf']),
                'pages': diag['pages'][-1] if diag['pages'] else None},
        'compile': {'command': cmd, 'tectonic': tect_version, 'exit_code': res.returncode,
                    'SOURCE_DATE_EPOCH': V6_SOURCE_DATE_EPOCH, **diag,
                    **({'TECTONIC_CACHE_DIR': os.environ['TECTONIC_CACHE_DIR']}      # recorded only when set
                       if os.environ.get('TECTONIC_CACHE_DIR') else {})},
        'map': [{k: it.get(k) for k in ('kind', 'number', 'static_number', 'label', 'page', 'fragment', 'file')}
                | {'title_or_caption_short': v6_short(it['text']), 'csv': sorted(f for f in csv_rel
                                                                                  if it in shown[f])} for it in items],
        'manuscript': {'clone': MS_CLONE, 'parts_built_at': MS_PARTS_REV, 'overleaf_head_at_assembly': ms_rev,
                       'clone_head': _git('rev-parse', 'HEAD', cwd=os.path.join(REPO, MS_CLONE)),
                       'main_tex_sha256': {MS_PARTS_REV: _sha_bytes(ms_parts), ms_rev: _sha_bytes(ms_now)},
                       'title': title, 'references_at_overleaf_head': ms_refs},
        'parts': {'dirs': part_rel, 'commits': part_commits, 'superseded_first_builds': superseded,
                  'files_sha256': {f: _sha(f) for f in sorted(inputs)}},
        'terminology_scan': {'patterns': [[n, rx.pattern if n != 'function name' else
                                            f'{len(v6_def_names())} def names of the project .py files'] for n, rx in pats],
                             'texts': [t[0] for t in texts], 'hits': hits, 'negative_control': ctrl,
                             **({'data_identifier_exemption': {
                                 'columns': [list(x) for x in conf['data_identifiers']], 'identifiers': data_ids,
                                 'hits_masked': extra,
                                 'reason': 'values of the declared column are the archive\'s own data identifiers '
                                           '(defined in the README), masked like its own file names; a project '
                                           'function of the same name is a coincidence'}} if data_ids else {})},
        'checks': checks, 'n_checks': len(checks), 'n_failed': n_fail,
        'generator': {'path': SCRIPT_REL, 'sha256': _sha(SCRIPT_REL), 'committed_clean': _committed_clean(SCRIPT_REL)},
        'git_head': _git('rev-parse', 'HEAD'),
        'environment': {'python': sys.version.split()[0], 'executable': sys.executable, 'platform': platform.platform()},
        'out_dir': os.path.relpath(out_dir, REPO) if canonical else out_dir, 'canonical': canonical,
        'guards': {'solve_profile_guard': dict(GUARD.counts), 'verify_0': fails, 'pickle_calls': dict(PICKLE_COUNTS)},
    }
    if V8:
        record['location_column_status'] = conf['location_column_status']
        record['draft'] = not conf.get('final')
        record[conf.get('info_key', 'v8')] = v8_info
        if conf.get('v9_info'):     # v9 draft 1: draft number, stage, predecessor files, manuscript commit
            record['v9'] = conf['v9_info']
        if conf.get('superseded_drafts'):       # draft 3 (R4): predecessor stays v7; drafts 1 and 2 named
            record['superseded_drafts'] = v8_info['superseded_drafts']
    if locmap is not None:      # draft 4 / final: the location map, into the build's evidence directory
        os.makedirs(evidence_dir, exist_ok=True)
        lm_path = os.path.join(evidence_dir, locmap['name'])
        with open(lm_path, 'xb') as h:
            h.write(locmap['bytes'])
        record['v8']['location_map'] = {
            'path': os.path.relpath(lm_path, REPO) if canonical else lm_path, 'sha256': _sha_bytes(locmap['bytes']),
            'bytes': len(locmap['bytes']), 'header': locmap['header'], 'counts': locmap['counts'],
            'v7_source': {'path': V8_V7_RESULTS_PROV, 'sha256': _sha(V8_V7_RESULTS_PROV),
                          'key_path': '/s8_where_numbered/rows'},
            'v8_source': {'path': os.path.join(part_rel['results'], 'provenance.json'),
                          'key_path': '/s8_where_numbered_v8'},
            'agreement_with_reference': locmap['agreement_with_reference']}
    if built:       # final: the results part built in this run, copied into out_dir with its writer's logs
        for p, b_ in built.items():
            dest = os.path.join(out_dir, b_['dest'])
            shutil.copytree(b_['tmp'], dest)
            os.makedirs(os.path.join(dest, 'logs'), exist_ok=True)
            for n, lb in b_['logs'].items():
                with open(os.path.join(dest, 'logs', n), 'xb') as h:
                    h.write(lb)
            tmp_files = {f: h_ for f, h_ in record['parts']['files_sha256'].items()
                         if f.startswith(b_['tmp'] + os.sep)}
            for f, h_ in tmp_files.items():
                del record['parts']['files_sha256'][f]
                rel = os.path.relpath(os.path.join(dest, os.path.relpath(f, b_['tmp'])), REPO) if canonical else \
                    os.path.join(dest, os.path.relpath(f, b_['tmp']))
                record['parts']['files_sha256'][rel] = h_
            record['parts']['dirs'][p] = os.path.relpath(dest, REPO) if canonical else dest
            record['parts']['commits'][p] = None
            if p == 'results' and 'location_map' in record.get('v8', {}):
                record['v8']['location_map']['v8_source']['path'] = os.path.join(record['parts']['dirs'][p],
                                                                                 'provenance.json')
            record['parts']['built_in_this_run'] = dict(record['parts'].get('built_in_this_run', {}), **{p: {
                'command': b_['command'], 'exit_code': b_['exit_code'], 'writer': b_['writer'],
                'writer_sha256': _sha(b_['writer']), 'writer_committed_clean': _committed_clean(b_['writer']),
                'copied_to': record['parts']['dirs'][p],
                'files_sha256_after_copy': {os.path.relpath(os.path.join(r_, f_), dest): _sha_bytes(
                    open(os.path.join(r_, f_), 'rb').read()) for r_, _d, fs in os.walk(dest) for f_ in sorted(fs)}}})
        record['final'] = conf['final_info']
    with open(os.path.join(out_dir, conf.get('record_name', f'supplement_v{version}_record.json')), 'x',
              encoding='utf-8') as h:
        h.write(GRIO.dumps(record, indent=1, sort_keys=True) + '\n')
    _log(f'wrote {zname} ({len(zbytes)} bytes) sha256 {zsha}')
    _log(f'wrote {V6_PDF} ({len(outs["pdf"])} bytes, {record["pdf"]["pages"]} pages) sha256 {record["pdf"]["sha256"]}')
    _log(f'checks {len(checks)} / failed {n_fail}; overfull {diag["overfull_pt"]}; warnings {len(diag["warning_lines"])}')
    _log(f'guards: {GUARD.counts} pickle {PICKLE_COUNTS}')
    return 0


# ======================================================================================================================
#  main
# ======================================================================================================================
def _version_records():
    recs = []
    for d in sorted(os.listdir(os.path.join(REPO, MR))):
        full = os.path.join(REPO, MR, d)
        if d == 'supplement' or re.fullmatch(r'supplement_v\d+', d):
            for f in os.listdir(full) if os.path.isdir(full) else []:
                m = re.fullmatch(r'supplement_v(\d+)_record\.json', f)
                if m:
                    recs.append((int(m.group(1)), os.path.join(full, f)))
    return recs


def main_v8_final(args):
    """The FINAL supplement v8 at an Overleaf commit, one command: the results part at the commit (supp6_results.py
    --v8-final-at, into a temporary directory outside the repository), then the draft-4 assembly on inputs_v6 and that
    part; written only when the part's every check and every assembly check hold."""
    if args.v8_draft or args.v8_draft_at or args.v8_rev is not None or args.force_new_version or \
            args.regenerate_version is not None:
        raise SystemExit('refused: --v8-final-at excludes --v8-draft, --v8-draft-at, --v8-rev, --force-new-version and '
                         '--regenerate-version')
    r = subprocess.run(['git', 'rev-parse', '--verify', '--quiet', args.v8_final_at + '^{commit}'], capture_output=True,
                       text=True, cwd=os.path.join(REPO, MS_CLONE))
    if r.returncode or not re.fullmatch(r'[0-9a-f]{7,40}', args.v8_final_at) or \
            not r.stdout.strip().startswith(args.v8_final_at):
        raise SystemExit(f'refused: {args.v8_final_at!r} is not a commit (hex, 7-40 characters) of the clone {MS_CLONE}')
    full = r.stdout.strip()
    rev = full[:7]
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
        if out_dir == REPO or out_dir.startswith(REPO + os.sep):
            raise SystemExit('refused: --out-dir must be outside the repository (scratch copies only)')
        canonical = False
        evidence_dir = out_dir.rstrip(os.sep) + '_evidence'
    else:
        out_dir, canonical = os.path.join(REPO, V8_FINAL_DIR), True
        evidence_dir = os.path.join(REPO, V_ASSEMBLY['8-final']['evidence_dir'])
    if os.path.exists(out_dir) and set(os.listdir(out_dir)) - {LAUNCH_LOG}:
        _log(f'refused: {out_dir} is not empty; an existing supplement is never overwritten')
        return 1
    if os.path.exists(os.path.join(evidence_dir, V8_LOCMAP_NAME)):
        _log(f'refused: {os.path.join(evidence_dir, V8_LOCMAP_NAME)} exists; never overwritten')
        return 1
    writer = os.path.join(MR, 'supp6_results.py')
    if canonical and not (_committed_clean(writer) and _committed_clean(SCRIPT_REL)):
        _log(f'refused: the canonical final run needs {writer} and {SCRIPT_REL} committed and clean')
        return 1
    tmp = tempfile.mkdtemp(prefix=f'supp_v8_final_{rev}_')
    part, ct = os.path.join(tmp, 'results'), os.path.join(tmp, 'compile_test')
    cmd = [sys.executable, '-u', os.path.join(REPO, writer), '--v8-final-at', rev, '--out', part, '--compile-test', ct]
    _log(f'final at {rev} ({full}): building the results part: {" ".join(cmd)}')
    res = subprocess.run(cmd, cwd=REPO, capture_output=True)
    _log(f'results part: exit {res.returncode}; stdout tail {res.stdout.decode("utf-8", "replace")[-400:]!r}')
    if res.returncode != 0:
        _log(f'refused: the results part at {rev} failed (exit {res.returncode}); nothing written to {out_dir}; the '
             f'part and its checks are left in {tmp}; stderr tail {res.stderr.decode("utf-8", "replace")[-1500:]!r}')
        return 1
    recs = dict(_version_records())
    with open(recs[7], encoding='utf-8') as h:
        prev = json.load(h)
    predecessor = {'version': 7, 'record': os.path.relpath(recs[7], REPO), 'zip': prev['zip']['name'],
                   'zip_sha256': prev['zip']['sha256']}
    key = f'8-final@{rev}'
    V_ASSEMBLY[key] = dict(
        V_ASSEMBLY['8-final'], ms_rev=rev, parts={'inputs': V_ASSEMBLY['8-final']['parts']['inputs'], 'results': part},
        location_column_status=f'final \u2014 Overleaf {rev}',
        final_info={'manuscript_rev': rev, 'manuscript_commit_full': full, 'clone': MS_CLONE,
                    'results_part_command': [os.path.relpath(c, REPO) if c.startswith(REPO + os.sep) else
                                             (c if not c.startswith(tmp) else '<tmp>' + c[len(tmp):]) for c in cmd],
                    'results_part_compile_test': '<tmp>/compile_test (not kept)'})
    built = {'results': {'tmp': part, 'dest': os.path.join('parts', 'results'), 'writer': writer,
                         'exit_code': res.returncode, 'command': V_ASSEMBLY[key]['final_info']['results_part_command'],
                         'logs': {'supp6_results_stdout.log': res.stdout, 'supp6_results_stderr.log': res.stderr}}}
    rc = main_v6(out_dir, 8, predecessor, canonical, assembly=key, evidence_dir=evidence_dir, built=built)
    if rc == 0:
        shutil.rmtree(tmp)
    else:
        _log(f'the results part is left in {tmp}')
    return rc


def main_v9_draft1(args):
    """The supplement v9 DRAFT 1 at Overleaf 43f4a56: main_v6 on inputs_v7 and the committed v8 results part;
    predecessor = supplement v8 (record, zip, PDF). The output directory must not exist (an existing draft is never
    overwritten; the launch logs go to the evidence directory)."""
    if args.v8_draft or args.v8_draft_at or args.v8_rev is not None or args.v8_final_at or args.force_new_version or \
            args.regenerate_version is not None:
        raise SystemExit('refused: --v9-draft1-at excludes every --v8-* mode, --force-new-version and '
                         '--regenerate-version')
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
        if out_dir == REPO or out_dir.startswith(REPO + os.sep):
            raise SystemExit('refused: --out-dir must be outside the repository (scratch copies only)')
        canonical = False
    else:
        out_dir, canonical = os.path.join(REPO, V9D1_DIR), True
    if os.path.exists(out_dir):
        _log(f'refused: {out_dir} exists; an existing draft is never overwritten')
        return 1
    recs = dict(_version_records())
    if max(recs) != 8:
        _log(f'refused: the latest committed version is {max(recs)}, not 8')
        return 1
    v8rec = _json(os.path.relpath(recs[8], REPO))
    v8dir = os.path.dirname(os.path.relpath(recs[8], REPO))
    zp, pp = os.path.join(v8dir, v8rec['zip']['name']), os.path.join(v8dir, v8rec['pdf']['name'])
    if not (_sha(zp) == v8rec['zip']['sha256'] and _sha(pp) == v8rec['pdf']['sha256'] and
            all(_committed_clean(x) for x in (os.path.relpath(recs[8], REPO), zp, pp))):
        _log('refused: the v8 zip / PDF on disk differ from the v8 record, or are not committed and clean')
        return 1
    predecessor = {'version': 8, 'record': os.path.relpath(recs[8], REPO), 'zip': v8rec['zip']['name'],
                   'zip_sha256': v8rec['zip']['sha256'], 'pdf': os.path.join(v8dir, v8rec['pdf']['name']),
                   'pdf_sha256': v8rec['pdf']['sha256'], 'record_sha256': _sha(os.path.relpath(recs[8], REPO))}
    r = subprocess.run(['git', 'rev-parse', '--verify', '--quiet', V9D1_REV + '^{commit}'], capture_output=True,
                       text=True, cwd=os.path.join(REPO, MS_CLONE))
    if r.returncode or not r.stdout.strip().startswith(V9D1_REV):
        _log(f'refused: {V9D1_REV} is not a commit of the clone {MS_CLONE}')
        return 1
    key = f'9-draft1@{V9D1_REV}'
    V_ASSEMBLY[key] = dict(V_ASSEMBLY['9-draft1'], v9_info={
        'draft': 1, 'stage': 1, 'status': 'draft (nothing final)', 'manuscript_rev': V9D1_REV,
        'manuscript_commit_full': r.stdout.strip(), 'clone': MS_CLONE, 'predecessor': predecessor,
        'parts': {'inputs': V9D1_INPUTS, 'results': V9D1_RESULTS},
        'text_source': 'manuscript_review/supplement_v9_proposals/JES_S1-S4_proposal.zip with the Planner '
                       'corrections C1-C3 (TASKS.md, supplement v9 stage 1)'})
    _log(f'v9 draft 1 at {V9D1_REV}: out_dir {out_dir} (canonical {canonical}); predecessor v8 {predecessor["zip"]}')
    return main_v6(out_dir, 9, predecessor, canonical, assembly=key)


def main_v9_draft2(args):
    """The supplement v9 DRAFT 2 at Overleaf 43f4a56: main_v6 on inputs_v7 and the results part results_v8
    (supp6_results.py --v9-draft2); predecessor = supplement v8 (record, zip, PDF); draft 1 named (its record, zip and
    PDF committed and clean). --results-part DIR (scratch, with --out-dir only) assembles on an uncommitted results part
    built outside the repository. The output directory must not exist."""
    if args.v8_draft or args.v8_draft_at or args.v8_rev is not None or args.v8_final_at or args.force_new_version or \
            args.regenerate_version is not None or args.v9_draft1_at:
        raise SystemExit('refused: --v9-draft2-at excludes every --v8-* mode, --v9-draft1-at, --force-new-version and '
                         '--regenerate-version')
    rev = args.v9_draft2_rev
    rev_results = {3: V9D2R3_RESULTS, 4: V9D2R4_RESULTS}.get(rev, V9D2_RESULTS)
    results = rev_results
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
        if out_dir == REPO or out_dir.startswith(REPO + os.sep):
            raise SystemExit('refused: --out-dir must be outside the repository (scratch copies only)')
        canonical = False
        if args.results_part:
            results = os.path.abspath(args.results_part)
            if results == REPO or results.startswith(REPO + os.sep):
                raise SystemExit('refused: --results-part must be outside the repository (a scratch part); the '
                                 f'repository part is {rev_results}')
    else:
        if args.results_part:
            raise SystemExit('refused: --results-part needs --out-dir (scratch only)')
        out_dir, canonical = os.path.join(REPO, {3: V9D2R3_DIR, 4: V9D2R4_DIR}.get(rev, V9D2_DIR)), True
        if rev == 1:
            raise SystemExit('refused: --v9-draft2-rev 1 (the W-v9b configuration) is reproducible into --out-dir only')
        if os.environ.get('TECTONIC_CACHE_DIR'):
            raise SystemExit('refused: the canonical draft 2 compiles with the canonical Tectonic cache; unset '
                             'TECTONIC_CACHE_DIR')
    if os.path.exists(out_dir):
        _log(f'refused: {out_dir} exists; an existing draft is never overwritten')
        return 1
    if not os.path.isfile(os.path.join(REPO, results, 'provenance.json')):
        _log(f'refused: no results part at {results} (supp6_results.py --v9-draft2 writes it)')
        return 1
    recs = dict(_version_records())
    if max(recs) != 8:
        _log(f'refused: the latest committed version is {max(recs)}, not 8')
        return 1
    v8rec = _json(os.path.relpath(recs[8], REPO))
    v8dir = os.path.dirname(os.path.relpath(recs[8], REPO))
    zp, pp = os.path.join(v8dir, v8rec['zip']['name']), os.path.join(v8dir, v8rec['pdf']['name'])
    if not (_sha(zp) == v8rec['zip']['sha256'] and _sha(pp) == v8rec['pdf']['sha256'] and
            all(_committed_clean(x) for x in (os.path.relpath(recs[8], REPO), zp, pp))):
        _log('refused: the v8 zip / PDF on disk differ from the v8 record, or are not committed and clean')
        return 1
    d1 = _json(V9D1_RECORD)
    d1z, d1p = os.path.join(V9D1_DIR, d1['zip']['name']), os.path.join(V9D1_DIR, d1['pdf']['name'])
    if not (_sha(d1z) == d1['zip']['sha256'] and _sha(d1p) == d1['pdf']['sha256'] and
            all(_committed_clean(x) for x in (V9D1_RECORD, d1z, d1p))):
        _log('refused: the draft-1 zip / PDF on disk differ from its record, or are not committed and clean')
        return 1
    predecessor = {'version': 8, 'record': os.path.relpath(recs[8], REPO), 'zip': v8rec['zip']['name'],
                   'zip_sha256': v8rec['zip']['sha256'], 'pdf': os.path.join(v8dir, v8rec['pdf']['name']),
                   'pdf_sha256': v8rec['pdf']['sha256'], 'record_sha256': _sha(os.path.relpath(recs[8], REPO))}
    r = subprocess.run(['git', 'rev-parse', '--verify', '--quiet', V9D2_REV + '^{commit}'], capture_output=True,
                       text=True, cwd=os.path.join(REPO, MS_CLONE))
    if r.returncode or not r.stdout.strip().startswith(V9D2_REV):
        _log(f'refused: {V9D2_REV} is not a commit of the clone {MS_CLONE}')
        return 1
    rprov = _json(os.path.join(results, 'provenance.json')).get('v9_draft2') or {}
    if rprov.get('rev', 1) != rev:
        _log(f'refused: the results part {results} is revision {rprov.get("rev", 1)}, not --v9-draft2-rev {rev}')
        return 1
    pred_rev = None
    if rev == 3:    # the predecessor revision: draft 2 revision 2 as committed (its record, zip and PDF)
        r2 = _json(V9D2R2_RECORD)
        r2z, r2p = os.path.join(V9D2_DIR, r2['zip']['name']), os.path.join(V9D2_DIR, r2['pdf']['name'])
        if not (_sha(r2z) == r2['zip']['sha256'] and _sha(r2p) == r2['pdf']['sha256'] and
                all(_committed_clean(x) for x in (V9D2R2_RECORD, r2z, r2p)) and (r2.get('v9') or {}).get('rev') == 2):
            _log('refused: the revision-2 zip / PDF on disk differ from its record, or are not committed and clean')
            return 1
        pred_rev = {'draft': 2, 'rev': 2, 'dir': V9D2_DIR, 'record': V9D2R2_RECORD, 'record_sha256': _sha(V9D2R2_RECORD),
                    'zip': r2['zip']['name'], 'zip_sha256': r2['zip']['sha256'], 'pdf': r2p,
                    'pdf_sha256': r2['pdf']['sha256'], 'pdf_pages': r2['pdf']['pages'],
                    'results_part': V9D2_RESULTS, 'commit': _git('log', '-1', '--format=%H', '--', V9D2_DIR)}
    if rev == 4:    # the predecessor revision: draft 2 revision 3 as committed (its record, zip and PDF)
        r3 = _json(V9D2R3_RECORD)
        r3z, r3p = os.path.join(V9D2R3_DIR, r3['zip']['name']), os.path.join(V9D2R3_DIR, r3['pdf']['name'])
        if not (_sha(r3z) == r3['zip']['sha256'] and _sha(r3p) == r3['pdf']['sha256'] and
                all(_committed_clean(x) for x in (V9D2R3_RECORD, r3z, r3p)) and (r3.get('v9') or {}).get('rev') == 3):
            _log('refused: the revision-3 zip / PDF on disk differ from its record, or are not committed and clean')
            return 1
        pred_rev = {'draft': 2, 'rev': 3, 'dir': V9D2R3_DIR, 'record': V9D2R3_RECORD,
                    'record_sha256': _sha(V9D2R3_RECORD), 'zip': r3['zip']['name'], 'zip_sha256': r3['zip']['sha256'],
                    'pdf': r3p, 'pdf_sha256': r3['pdf']['sha256'], 'pdf_pages': r3['pdf']['pages'],
                    'results_part': V9D2R3_RESULTS, 'commit': _git('log', '-1', '--format=%H', '--', V9D2R3_DIR)}
    key = f'9-draft2@{V9D2_REV}' + ('' if rev == 1 else f'r{rev}')
    V_ASSEMBLY[key] = dict(V_ASSEMBLY[{1: '9-draft2', 2: '9-draft2r2', 3: '9-draft2r3', 4: '9-draft2r4'}[rev]],
                           part_dirs={'inputs': V9D1_INPUTS, 'results': results}, v9_info={
        'draft': 2, 'stage': 2, 'status': 'draft (nothing final)', 'manuscript_rev': V9D2_REV,
        'manuscript_commit_full': r.stdout.strip(), 'clone': MS_CLONE, 'predecessor': predecessor,
        'parts': {'inputs': V9D1_INPUTS, 'results': results},
        'results_part_scratch': results != rev_results,
        'draft_1': {'dir': V9D1_DIR, 'record': V9D1_RECORD, 'record_sha256': _sha(V9D1_RECORD),
                    'zip': d1['zip']['name'], 'zip_sha256': d1['zip']['sha256'], 'pdf_sha256': d1['pdf']['sha256']},
        'text_source': f'{V9D2_PROPOSAL} (sha256 {_sha(V9D2_PROPOSAL)}): s5-s8.tex',
        'location_map': rprov.get('location_map'), 'proposal': rprov.get('proposal'),
        'centralized_check': {'formulas': rprov.get('formulas'), 'table_b1_entries_equal':
                              (rprov.get('table_b1') or {}).get('entries_equal')}})
    if rev >= 2:
        V_ASSEMBLY[key]['v9_info'].update({
            'rev': 2, 'task': 'W-v9e',
            'text_source': f'{V9D2_PROPOSAL} (sha256 {_sha(V9D2_PROPOSAL)}): s5-s8.tex with the Planner corrections '
                           'C4-C8 (pending the author\'s approval)',
            'planner_corrections': rprov.get('planner_corrections'), 'd71_exception': rprov.get('d71_exception'),
            'location_map_columns': rprov.get('location_map_columns'),
            'central_csv_column_renamed': rprov.get('central_csv_column_renamed'),
            'strict_same_plan_boundary': rprov.get('strict_same_plan_boundary'),
            'order_of_numbers': rprov.get('order_of_numbers'),
            's12_reference_form': 'Table~{\\let\\bfseries\\relax\\ref{label}} (candidate B; Planner ruling on the W-v9e '
                                  'review, TASKS 93b00e14)'})
    if rev >= 3:
        V_ASSEMBLY[key]['v9_info'].update({
            'rev': 3, 'task': 'W-v9g', 'predecessor_revision': pred_rev,
            'author_order': rprov.get('author_order'),
            'text_source': f'{V9D2_PROPOSAL} (sha256 {_sha(V9D2_PROPOSAL)}): s5-s8.tex with the Planner corrections '
                           'C4-C8 (accepted by the author, 2026-12-19) and the D19 operand description of Table S12',
            'numbering_text': {'reader_facing': V9D2R3_ORDER,
                               'internal': 'the D-numbers D1-D100 are those of supplement v8 (unchanged); this relation '
                                           'is recorded here and in the results part provenance only',
                               'order_of_numbers': rprov.get('order_of_numbers')},
            'written_in_paper_refresh': rprov.get('written_in_paper_refresh'),
            'd19_operands': rprov.get('d19_operands'),
            'cells_changed_vs_rev2': rprov.get('cells_changed_vs_rev2'),
            'revision_2_part': rprov.get('revision_2_part')})
    if rev == 4:
        V_ASSEMBLY[key]['v9_info'].update({
            'rev': 4, 'task': 'W-v9h', 'author_rulings_rev4': rprov.get('author_rulings_rev4'),
            'author_rulings_rev4_items': [
                'README: the S8 file description "Every difference reported in the paper or in this supplement"',
                'README / provenance: the relative_pct column description (reduction of the operating savings for '
                'D2, D42, D43)',
                'D58-D60 comparison text "(comparison of the plans in Table C.1)" in the CSV, Table S12 and the '
                'provenance',
                'the author\'s numbering sentence in the S8 text introducing Table S12 (and in the README as in '
                'revision 3)',
                'the column v7_no removed from the reader-facing S8 CSV and its README row; the historical mapping '
                'kept internally (v7_no_internal)',
                'the Table S16 caption (s9.tex) unchanged: deferred to stage 3'],
            'text_source': f'{V9D2_PROPOSAL} (sha256 {_sha(V9D2_PROPOSAL)}): s5-s8.tex with the Planner corrections '
                           'C4-C8 (accepted by the author, 2026-12-19), the D19 operand description, the D58-D60 '
                           'comparison text and the numbering sentence of Table S12\'s introduction',
            'relative_pct_description': rprov.get('relative_pct_description'),
            'd58_d60_comparison': rprov.get('d58_d60_comparison'),
            'numbering_sentence_s8': rprov.get('numbering_sentence_s8'),
            'v7_no_internal': rprov.get('v7_no_internal'),
            'columns_removed_vs_rev3': rprov.get('columns_removed_vs_rev3'),
            'cells_changed_vs_rev3': rprov.get('cells_changed_vs_rev3'),
            'revision_3_part': rprov.get('revision_3_part')})
    _log(f'v9 draft 2 at {V9D2_REV}: out_dir {out_dir} (canonical {canonical}); results part {results}; predecessor v8 '
         f'{predecessor["zip"]}' + (f'; revision {rev}' if rev != 1 else ''))
    return main_v6(out_dir, 9, predecessor, canonical, assembly=key)


def resolve_out_dir(args):
    scratch = None
    if args.regenerate_version is not None:     # an earlier version again, into scratch only (never canonical)
        if not args.out_dir or args.force_new_version:
            raise SystemExit('refused: --regenerate-version needs --out-dir and excludes --force-new-version')
        scratch = os.path.abspath(args.out_dir)
        if scratch == REPO or scratch.startswith(REPO + os.sep):
            raise SystemExit('refused: --out-dir must be outside the repository (scratch copies only)')
        recs = dict(_version_records())
        n = args.regenerate_version
        if n < 2 or n not in recs or n - 1 not in recs:
            raise SystemExit(f'refused: --regenerate-version {n}: no committed record of version {n} and {n - 1}')
        with open(recs[n - 1], encoding='utf-8') as h:
            prev = json.load(h)
        return scratch, n, {'version': n - 1, 'record': os.path.relpath(recs[n - 1], REPO), 'zip': prev['zip']['name'],
                            'zip_sha256': prev['zip']['sha256']}, False
    if args.out_dir:
        scratch = os.path.abspath(args.out_dir)
        if scratch == REPO or scratch.startswith(REPO + os.sep):
            raise SystemExit('refused: --out-dir must be outside the repository (scratch copies only)')
        if not args.force_new_version:
            return scratch, 1, None, False
    canon = os.path.join(REPO, CANONICAL_DIR)
    if not args.force_new_version:
        return canon, 1, None, True
    recs = _version_records()
    if not recs:
        raise SystemExit('refused: --force-new-version but no earlier version record found')
    prev_v, prev_rec = max(recs)
    v = prev_v + 1
    with open(prev_rec, encoding='utf-8') as h:
        prev = json.load(h)
    pred = {'version': prev_v, 'record': os.path.relpath(prev_rec, REPO), 'zip': prev['zip']['name'],
            'zip_sha256': prev['zip']['sha256']}
    if scratch:     # --out-dir with --force-new-version: the next version's bytes, written to scratch (determinism)
        return scratch, v, pred, False
    return os.path.join(REPO, MR, f'supplement_v{v}'), v, pred, True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', help='scratch output directory OUTSIDE the repository (determinism checks); with '
                                      '--force-new-version it writes the next version\'s bytes there instead')
    ap.add_argument('--force-new-version', action='store_true',
                    help='write the next version into manuscript_review/supplement_v<N>/ (never overwrites)')
    ap.add_argument('--regenerate-version', type=int,
                    help='with --out-dir only: write the committed version N (>= 2) again into the scratch directory, '
                         'predecessor = the committed record of N - 1 (byte-for-byte reproduction check)')
    ap.add_argument('--v8-draft', action='store_true',
                    help=f'the supplement v8 DRAFT at Overleaf 0094530 (V_ASSEMBLY[8]) into {V8_DRAFT_DIR}/, or into '
                         f'--out-dir (scratch); predecessor = the committed v7 record; never a version directory')
    ap.add_argument('--v8-draft-at', choices=sorted(V8_DRAFT_DIRS),
                    help='the supplement v8 draft at this Overleaf commit (0094530: draft 1 = --v8-draft; 31667b4: '
                         'draft 2, V_ASSEMBLY[\'8-draft2\']) into its draft directory or --out-dir (scratch)')
    ap.add_argument('--v8-rev', type=int, choices=[3, 4], default=None,
                    help='with --v8-draft-at 31667b4: 3 = draft 3 (V_ASSEMBLY[\'8-draft3\'], rulings R1-R6) into '
                         f'{V8D3_DIR}; 4 = draft 4 (V_ASSEMBLY[\'8-draft4\']) into {V8D4_DIR}; or --out-dir '
                         '(scratch); without it --v8-draft-at 31667b4 is draft 2')
    ap.add_argument('--v8-final-at', metavar='COMMIT',
                    help=f'the FINAL supplement v8 at this Overleaf commit (V_ASSEMBLY[\'8-final\']) into '
                         f'{V8_FINAL_DIR}/ or --out-dir (scratch): builds the results part at the commit '
                         f'(supp6_results.py --v8-final-at), assembles on inputs_v6 and that part; one command')
    ap.add_argument('--v9-draft1-at', choices=[V9D1_REV],
                    help=f'the supplement v9 DRAFT 1 (stage 1: opening and S1-S4) at this Overleaf commit '
                         f'(V_ASSEMBLY[\'9-draft1\']) into {V9D1_DIR}/ (refused if it exists) or --out-dir (scratch); '
                         f'parts {V9D1_INPUTS} and {V9D1_RESULTS}; predecessor = the committed v8 record')
    ap.add_argument('--v9-draft2-at', choices=[V9D2_REV],
                    help=f'the supplement v9 DRAFT 2 (stage 2: S5-S8 from the proposal JES_S5-S8) at this Overleaf '
                         f'commit (V_ASSEMBLY[\'9-draft2\']) into {V9D2_DIR}/ (refused if it exists) or --out-dir '
                         f'(scratch); parts {V9D1_INPUTS} and {V9D2_RESULTS}; predecessor = the committed v8 record')
    ap.add_argument('--v9-draft2-rev', type=int, choices=[1, 2, 3, 4], default=2,
                    help='with --v9-draft2-at: 2 (default, task W-v9e) = the committed results_v8 (audited map with the '
                         'author rulings, D71 exception, corrections C4-C8); 1 = the W-v9b configuration (the '
                         'proposal\'s map and wording), with --out-dir and --results-part only (scratch); 3 = revision 3 '
                         f'(task W-v9g) on {V9D2R3_RESULTS} into {V9D2R3_DIR}/ (refused if it exists) or --out-dir; '
                         f'4 = revision 4 (task W-v9h) on {V9D2R4_RESULTS} into {V9D2R4_DIR}/ (refused if it exists) '
                         'or --out-dir')
    ap.add_argument('--v9-draft3-at', choices=[V9D3_REV],
                    help=f'the supplement v9 DRAFT 3 (stage 3: S9 from the proposal JES_S9, the 0.75x sentence of the '
                         f'opening, the two hourly datasets) at this Overleaf commit (V_ASSEMBLY[\'9-draft3\']) into '
                         f'{V9D3_DIR}/ (refused if it exists) or --out-dir (scratch); parts {V9D1_INPUTS} and '
                         f'{V9D3_RESULTS}; predecessor = the committed v8 record; predecessor revision = draft 2 '
                         f'revision 4')
    ap.add_argument('--v9-draft3-rev', type=int, choices=[1, 2, 3], default=1,
                    help=f'with --v9-draft3-at: 1 (default, task W-v9d) = draft 3 as committed; 3 = revision 3 (task '
                         f'W-v9k, stage 3.5: {V9D3R3_CSV} and its README section) on {V9D3R3_RESULTS} into '
                         f'{V9D3R3_DIR}/ (refused if it exists) or --out-dir; 2 = revision 2 (task '
                         f'W-v9j: the author rulings S3-C4 and S3-C5 on s9.tex) on {V9D3R2_RESULTS} into {V9D3R2_DIR}/ '
                         f'(refused if it exists) or --out-dir; predecessor revision = draft 3')
    ap.add_argument('--results-part', metavar='DIR',
                    help='with --v9-draft2-at or --v9-draft3-at, and --out-dir only: a results part outside the '
                         'repository (scratch output of supp6_results.py --v9-draft2 / --v9-draft3 --out DIR) in place '
                         'of ' + V9D2_RESULTS + ' / ' + V9D3_RESULTS)
    args = ap.parse_args()
    copies = other_copies('gen_supplement.py')
    if copies:
        _log(f'refused: another copy is running: {copies}')
        return 1
    if '--v9-draft3-rev' in sys.argv and not args.v9_draft3_at:
        raise SystemExit('refused: --v9-draft3-rev needs --v9-draft3-at')
    if args.v9_draft3_at:     # W-v9d: draft 3 (stage 3); --results-part with --out-dir only (checked there)
        if '--v9-draft2-rev' in sys.argv:
            raise SystemExit('refused: --v9-draft2-rev needs --v9-draft2-at')
        return main_v9_draft3(args)
    if (args.results_part or '--v9-draft2-rev' in sys.argv) and not args.v9_draft2_at:
        raise SystemExit('refused: --results-part and --v9-draft2-rev need --v9-draft2-at')
    if args.v9_draft2_at:
        return main_v9_draft2(args)
    if args.v9_draft1_at:
        return main_v9_draft1(args)
    if args.v8_final_at:
        return main_v8_final(args)
    if args.v8_draft and args.v8_draft_at and args.v8_draft_at != '0094530':
        raise SystemExit('refused: --v8-draft is --v8-draft-at 0094530')
    if args.v8_rev is not None and (args.v8_draft_at, args.v8_rev) not in V8_REV_DIRS:
        raise SystemExit(f'refused: --v8-rev {args.v8_rev} needs --v8-draft-at one of '
                         f'{sorted(k[0] for k in V8_REV_DIRS)}')
    if args.v8_draft or args.v8_draft_at:
        at = args.v8_draft_at or '0094530'
        if args.force_new_version or args.regenerate_version is not None:
            raise SystemExit('refused: --v8-draft excludes --force-new-version and --regenerate-version')
        if args.out_dir:
            out_dir = os.path.abspath(args.out_dir)
            if out_dir == REPO or out_dir.startswith(REPO + os.sep):
                raise SystemExit('refused: --out-dir must be outside the repository (scratch copies only)')
            canonical = False
        else:
            out_dir, canonical = os.path.join(REPO, V8_REV_DIRS[(at, args.v8_rev)][0] if args.v8_rev else
                                              V8_DRAFT_DIRS[at]), True
        recs = dict(_version_records())
        with open(recs[7], encoding='utf-8') as h:
            prev = json.load(h)
        predecessor = {'version': 7, 'record': os.path.relpath(recs[7], REPO), 'zip': prev['zip']['name'],
                       'zip_sha256': prev['zip']['sha256']}
        if os.path.exists(out_dir) and set(os.listdir(out_dir)) - {LAUNCH_LOG}:
            _log(f'refused: {out_dir} is not empty; an existing draft is never overwritten')
            return 1
        assembly = V8_REV_DIRS[(at, args.v8_rev)][1] if args.v8_rev else V8_DRAFT_ASSEMBLY[at]
        evidence_dir = None
        if V_ASSEMBLY[assembly].get('location_map'):    # draft 4: the location map into the build's evidence dir
            evidence_dir = os.path.join(REPO, V_ASSEMBLY[assembly]['evidence_dir']) if canonical else \
                out_dir.rstrip(os.sep) + '_evidence'
            if os.path.exists(os.path.join(evidence_dir, V8_LOCMAP_NAME)):
                _log(f'refused: {os.path.join(evidence_dir, V8_LOCMAP_NAME)} exists; never overwritten')
                return 1
        return main_v6(out_dir, 8, predecessor, canonical, assembly=assembly, evidence_dir=evidence_dir)
    out_dir, version, predecessor, canonical = resolve_out_dir(args)
    if os.path.exists(out_dir):
        extra = sorted(set(os.listdir(out_dir)) - {LAUNCH_LOG})
        if extra:
            _log(f'refused: {out_dir} is not empty ({extra[:5]}); an existing supplement is never overwritten '
                 '(use --force-new-version for a new version)')
            return 1
    if version >= 6:      # Sup-C: the LaTeX supplement and its data package; versions <= 5 take the path below unchanged
        return main_v6(out_dir, version, predecessor, canonical)
    inputs = [GEN_REL, APPX_REL, FZ_REL, SPEC_V6_REL, 'settling_criterion_v6.py', 'settling_criterion_v5.py',
              'shared_resources_planning.py', 'network_data.py', readme_prose_rel(version)] \
        + [os.path.join(EXPORT_DIR, f) for f in EXPORT_FILES]
    if canonical:
        dirty = [f for f in inputs + [SCRIPT_REL] if not _committed_clean(f)]
        if dirty:
            _log(f'refused: the canonical run needs these committed and clean: {dirty}')
            return 1
    _log(f'out_dir = {out_dir}; version {version}; predecessor {predecessor}')

    g, appe_tex, gen_stdout = run_gen_appE()
    _log(f'gen_appE.py stdout: {gen_stdout.strip()!r}')
    if not gen_stdout.startswith('ok 58 61'):
        raise RuntimeError(f'gen_appE.py stdout {gen_stdout!r}')
    E = build_appendix_E(g, appe_tex)
    BD, bd_sources, bd_checks = build_appendices_B_D()
    tables = {**E, **BD}
    if set(tables) != set(COLUMN_SPECS):
        raise RuntimeError(f'tables vs specs: {set(tables) ^ set(COLUMN_SPECS)}')
    members = {}
    for name in sorted(tables):
        header = [c[0] for c in COLUMN_SPECS[name]['columns']]
        members[name] = csv_bytes(header, tables[name])
        _log(f'{name}: {len(tables[name])} rows x {len(header)} columns')
    members[README_NAME], prose_sha, name_hits, labels_removed = readme(g, version)
    sums = ''.join(f'{_sha_bytes(members[n])}  {n}\n' for n in sorted(members))
    members['SHA256SUMS.txt'] = sums.encode('utf-8')
    zbytes = build_zip(members)
    zsha = _sha_bytes(zbytes)
    zname = f'{NAME_STEM}_v{version}_{zsha[:8]}.zip'
    record = {
        'stage': 'W188 (b) supplement generator (Addendum 89 ruling 8); W189a v2 (Addendum 90 ruling 7); '
                 'W189a-v3 prose v2 (Addendum 91 ruling 3); W189a-v4 prose v3 and round-9c names (Addendum 91 '
                 'amendment); W189a-v5 description wording (Amendment 2 to Addendum 91, ruling 1)',
        'readme': {'entry': README_NAME, 'prose_prepended': readme_prose_rel(version), 'prose_sha256': prose_sha,
                   'prose_committed_clean': _committed_clean(readme_prose_rel(version))},
        **({'description_names': {'map': [list(x) for x in V4_NAME_MAP],
                                  'hits': [[o, n, name_hits.get(o, 0)] for o, n in V4_NAME_MAP]}} if version >= 4 else {}),
        **({'description_wording': {'label_pattern': V5_LABEL_RX.pattern, 'labels_removed': labels_removed,
                                    'n_labels_removed': len(labels_removed),
                                    'hits': [[o, n, name_hits.get(o, 0)] for o, n in V5_WORDING]}} if version >= 5 else {}),
        'res_capacity_years': list(RES_YEARS),
        'version': version, 'predecessor': predecessor,
        'zip': {'name': zname, 'sha256': zsha, 'bytes': len(zbytes), 'compression': 'ZIP_STORED',
                'entry_date_time': list(ZIP_DATE), 'entry_mode': oct(ZIP_MODE >> 16), 'entries_sorted': True},
        'members': [{'name': n, 'sha256': _sha_bytes(members[n]), 'bytes': len(members[n]),
                     'rows': len(tables[n]) if n in tables else None,
                     'columns': len(COLUMN_SPECS[n]['columns']) if n in COLUMN_SPECS else None} for n in sorted(members)],
        'appendix_E': {'gen_appE_stdout': gen_stdout.strip(), 'generated_tex_sha256': _sha_bytes(appe_tex),
                       'generated_equals_committed_appendix': _sha_bytes(appe_tex) == _sha(APPX_REL)},
        'appendices_B_D': {'case_files_read': bd_sources, 'checks': bd_checks},
        'inputs_sha256': {f: _sha(f) for f in sorted(set(inputs + bd_sources))},
        'generator': {'path': SCRIPT_REL, 'sha256': _sha(SCRIPT_REL), 'committed_clean': _committed_clean(SCRIPT_REL)},
        'git_head': _git('rev-parse', 'HEAD'),
        'environment': {'python': sys.version.split()[0], 'executable': sys.executable, 'platform': platform.platform(),
                        'numpy': np.__version__, 'pandas': __import__('pandas').__version__,
                        'openpyxl': __import__('openpyxl').__version__},
        'out_dir': os.path.relpath(out_dir, REPO) if canonical else out_dir, 'canonical': canonical,
    }
    fails = GUARD.verify(0)
    record['guards'] = {'solve_profile_guard': dict(GUARD.counts), 'verify_0': fails, 'pickle_calls': dict(PICKLE_COUNTS)}
    if fails or any(PICKLE_COUNTS.values()):
        _log(f'guard fault: {fails} {PICKLE_COUNTS}')
        return 1
    if not record['appendix_E']['generated_equals_committed_appendix']:
        _log('NOTE: the gen_appE.py output differs from the committed appendixE_evaluation_record.tex (recorded)')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, zname), 'xb') as h:
        h.write(zbytes)
    with open(os.path.join(out_dir, f'supplement_v{version}_record.json'), 'x', encoding='utf-8') as h:
        h.write(GRIO.dumps(record, indent=1, sort_keys=True) + '\n')
    _log(f'wrote {zname} ({len(zbytes)} bytes) sha256 {zsha}')
    _log(f'guards: {GUARD.counts} pickle {PICKLE_COUNTS}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
