# Worker Report: P5.15 S56 W-v8c, supplement v8 DRAFT 2 at Overleaf 31667b4 (zero solves)

**Location column status:** provisional — Overleaf 31667b4, final commit not yet named. The record JSON
(`location_column_status`), the results provenance (`s8_where_numbered_v8/status`) and the Table S12 caption all
state it.

## Blocked on Planner

Nothing blocks draft 2. Every done-condition holds (see Found). The items below are places where I kept the
existing text or made a choice inside the task. The Planner, author or Expert should confirm each one.

1. **README multiplier wording (S1 decision 1, carried into the data package).** I left two README statements
   unchanged because they are technical and true to the records:
   - the README convention: "the multiplier applied to the flexibility-price profiles of the case-study files;
     price_level is that multiplier divided by 2";
   - the `S1_market_scenarios.csv` `price_level` description: "the base price level of the paper (1x), the arrays of
     the evaluation instances multiplied by 2".

   Neither one contradicts the author's S1 sentence, but both still say "×2".
   - **Options:** (a) keep them (the identifier `record_price_multiplier` needs that convention); (b) the Expert
     rewords them to the author's form.
   - **Recommendation:** (a).
2. **§4.3 at 31667b4 has a new class-only statement.** The text reads: "With cycling aging only, removing it
   increases cycling and lowers terminal SoH, while the operating-cost difference remains unresolved."
   - The B−C pair is not an S8 row.
   - S16 classes it "not significant (indistinguishable)" (|Δ| 738 € < R).
   - The paper's word "unresolved" and the supplement's class "indistinguishable" differ. I did not add a row or
     change a class.
   - **Expert ruling needed:** which word is right.
3. **Fifth term-scan pattern.** The narrowed scan (item 4) keeps one pattern that is not a price-level phrase:
   "old price label 2x / 3x" (the bare `2x`/`3x` label). It has 0 hits in draft 1 and draft 2. Its positive control
   is 66 hits on v7.
   - **Options:** (a) keep it (recommended: it guards the old label); (b) drop it.
4. **Range form for two consecutive tables.** D80 reads "App.~C, Tables~C.1--C.2, C.4--C.5". The rule "ranges for
   consecutive numbers" yields "C.1--C.2" for a pair.
   - The alternative is "Tables~C.1, C.2, C.4, C.5".
   - Either form is one line; the row is at most 3 lines either way. Please confirm.
5. **Draft-2 record predecessor.** Like draft 1, the record's `predecessor` is v7 (`SRP1_supplement_v7_5982b57c.zip`).
   The record names the superseded parts (inputs_v3, results_v4) but not the draft-1 zip `c05ebdab`. I left this
   as `V_ASSEMBLY[8]` defines it.

## Task received

W-v8c: build supplement v8 draft 2 into `manuscript_review/supplement_v8_draft2_31667b4/`, with new parts
`parts/inputs_v4` and `parts/results_v5` and evidence in `manuscript_review/supplement_v8_draft2_evidence/`.

The draft-2 changes over draft 1:
1. the author's S1 sentence, with the base-profile CSV flexibility rows at 1×;
2. the Table S12 location form of author decision 2 (option b), with the layout re-measured;
3. the credit form of V in Table S16, plus a caption sentence in S7, S8 and S16;
4. the natural wording restored, and the term scan narrowed to price-level phrases with controls;
5. provisional locations at Overleaf 31667b4, with the writer flag generalised so the commit is a parameter.

Draft 1 and v2–v7 must still reproduce. The work must use zero solves.

## Files inspected

- Writers: `manuscript_review/supp6_inputs.py`, `supp6_results.py`, `gen_supplement.py`, `verify_supplement.py`,
  `supp7_measure_s12.py`.
- Draft 1: `manuscript_review/supplement_v8_draft_0094530/` and its record.
- Prior evidence: `manuscript_review/supplement_v8_evidence/` and `supplement_v8_prereq/regen_cmp.txt`.
- Records: `data/SRP1/Results/P515S56/degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json`.
- Manuscript clone `manuscript/6a67305f25e8348fb71380c3`, read with `git show` at 6ecb61b, 0094530 and 31667b4
  (read-only; clone HEAD 90030c1 unchanged).
- `P5_15_S56_SUPPLEMENT_V8_DRAFT_WORKER_REPORT.md`.

## Files modified / created

Commit **3ec64e5e** (writers; flagged changes only):
- `manuscript_review/supp6_inputs.py`: `--v8-draft2`.
- `manuscript_review/supp6_results.py`: `--v8-at {0094530,31667b4}`.
- `manuscript_review/gen_supplement.py`: `--v8-draft-at {0094530,31667b4}` and `V_ASSEMBLY['8-draft2']`.
- `manuscript_review/verify_supplement.py`: `--v8-draft2`, checks D0–D7.

Commit **04717d34** (parts, 70 files):
- `manuscript_review/supplement_v6_build/parts/inputs_v4/`: 91/91 checks.
- `manuscript_review/supplement_v6_build/parts/results_v5/`: 1492/1492 checks.

Commit **(this report's commit)**:
- `manuscript_review/supplement_v8_draft2_31667b4/`: the draft, its record and `SHA256_INVENTORY.txt`.
- `manuscript_review/supplement_v8_draft2_evidence/`: all evidence, listed under Found.
- This report.

## Changed

- **Draft 2:** `manuscript_review/supplement_v8_draft2_31667b4/`.
  - `supplement.pdf`: sha256 `aaf569c592daa7f27c61ab6ba759113ac570d9b59bf636a9789b787487f90ab6`, 499 009 bytes,
    **39 pages** (draft 1: 39).
  - Zip `SRP1_supplement_v8_draft2_85e7637a.zip`: sha256
    `85e7637a5bed01c462e0a3bf18c90189db62ba222e589d0a247f39a5718154c7`, 12 491 437 bytes.
  - Record `supplement_v8_draft2_31667b4_record.json`, built at git_head 04717d34:
    - checks 217 / failed 0;
    - Tectonic exit 0, with 0 warning lines, 0 undefined references, 0 multiply-defined labels, 0 overfull boxes
      and no rerun requested;
    - guards: permitted_solve 0, permitted_exec 0, blocked_solve 0, blocked_exec 0; pickle load/loads 0/0;
    - `location_column_status: "provisional — Overleaf 31667b4, final commit not yet named"`.
  - Command: `python -u manuscript_review/gen_supplement.py --v8-draft-at 31667b4`, with stdout and stderr in
    `gen_launch.log`.
- **Writer flags:**
  - `supp6_results.py --v8-at` takes the commit as its parameter:
    - `V8_OUT_AT` gives the output part (0094530 → results_v4, 31667b4 → results_v5);
    - `V8_STATUS_AT` gives the status string;
    - `V8_DRAFT_AT` gives the draft number.
  - `gen_supplement.py --v8-draft-at <commit>`; `--v8-draft` still means 0094530.
  - Draft 1 reproduces byte for byte (Found F1).
- **Hash inventories:**
  - `supplement_v8_draft2_31667b4/SHA256_INVENTORY.txt`: 39 files.
  - `supplement_v8_draft2_evidence/SHA256_INVENTORY.txt`: 67 files.
  - Neither lists itself.

## Found

**F1. Draft 1 regenerates byte for byte.** Evidence: `supplement_v8_draft2_evidence/regen_cmp.txt` (script
`regen_cmp.py`, logs in `regen_logs/`).
- The generator's `--v8-draft` output into scratch matches the committed draft 1. These files are identical: the zip
  `c05ebdab`, `supplement.pdf`, every `.tex`, every figure, `supplement.aux` and `supplement.log`.
- The record differs only in 6 run-specific leaves: `/canonical`, `/out_dir`, `/git_head`, `/generator/sha256`,
  `/files/25/sha256` (the `tectonic_stdout.log` hash) and `/terminology_scan/patterns/4/1` (def-name count
  6742 → 6771).
- `tectonic_stdout.log` differs only in the Tectonic rerun note ("supplement.toc" vs "supplement.aux"). This is the
  same standard as `supplement_v8_prereq/regen_cmp.txt` and `supplement_v8_evidence/determinism/det_cmp.txt`.
- Parts (writer outputs; the canonical runs' captured stream logs are not writer outputs):
  - `inputs_v3` (`--v8-base-level`): every CSV, figure and tex is identical. `provenance.json` differs only in
    `/git_head` and `/script/sha256`.
  - `results_v4` (`--v8-at 0094530 --compile-test`): every file is identical, including `provenance.json` and
    `checks.json`.
- The verifier `--v8-draft` (new code) on the committed draft 1 returns PASS with 0 failures
  (`verify_v8_draft1/`).

**F2. v2–v7 still regenerate.** Evidence: `regen_cmp.txt`.
- All six regenerated zips are identical to the committed ones (v2 864a5779, v3 e6f5ce6a, v4 d175ea0e, v5 d2fa2172,
  v6/v7 5982b57c).
- For v6 and v7, every file other than the record matches. Two logs differ in form only: `tectonic_stdout.log` has
  the same lines in a different order.
- The v6 and v7 records differ in the same 7 run-specific leaves as in `supplement_v8_prereq/regen_cmp.txt`.
- Parts:
  - `inputs_v2`: as in the prereq comparison; `provenance.json` differs in 3 run fields only.
  - `results_v2` and `results_v3` (with `--compile-test`): every file identical.
- `verify_supplement.py` on v2–v5 (`verify_v2` … `verify_v5`): PASS with 0 failures. The controls caught are
  21 / 21 / 22 / 25, as in the prereq.

**F3. Draft 2 is deterministic.**
- A scratch rebuild (`--v8-draft-at 31667b4 --out-dir`) gives the same zip `85e7637a` and an identical PDF and every
  other file.
- The record differs only in `/canonical`, `/out_dir` and `/files/25/sha256` (the Tectonic note).
- The `inputs_v4` and `results_v5` regenerations are identical to the committed parts. The one exception is
  `inputs_v4/provenance.json` `/git_head`: the canonical part was built at 55396613 with the writer whose sha256
  `be0a444c…` equals the committed 3ec64e5e blob.

**F4. Verifier `--v8-draft2`: PASS on D0–D7 with 0 failures.** Evidence:
`verify_v8_draft2/verify_supplement_v8_draft2_result.json` and `verify_stdout.log`; `verify_stderr.log` is 0 bytes.

**F5. S1 (decision 1).** Checked by D7.1 against the draft-1 zip.

The s1.tex sentences changed as follows:

| | Draft 1 | Draft 2 |
|---|---|---|
| 1 | "Wholesale energy prices were obtained from the Portuguese TSO platform and flexibility procurement prices from the ATTEST project repository." | "Wholesale energy prices were obtained from the Portuguese TSO platform." + "Flexibility procurement prices are based on profiles from the ATTEST project repository, scaled to the base level of the case study (1$\times$)." (the author's sentence, verbatim) |
| 2 | "For each of the four seasonal representative days, the data provide three base profiles of 24 hourly prices for 2025." | "For each price and each of the four seasonal representative days, three base profiles of 24 hourly prices for 2025 are used." |
| 3 | "The flexibility prices shown are the base prices of the case study (1$\times$): the profiles generated from the data correspond to the 0.5$\times$ level, and the base prices are these profiles multiplied by 2." | "The flexibility prices shown are the base prices of the case study (1$\times$)." (the 0.5×/×2 clause is removed) |

The kept sentence is unchanged: "The other price levels (0.5$\times$, 0.75$\times$ and 1.5$\times$) scale the base
prices uniformly over all hours, days and years; wholesale energy prices are not scaled."

`S1_market_base_profiles.csv`:
- The 12 flexibility rows × 24 hours (288 cells) equal 2.0 × the draft-1 values, exactly. The multiplier is read
  from the record (`flex_price_multiplier`), and the values round-trip through repr.
- The 12 energy rows are identical.
- The price-column description adds "flexibility rows at the base price level of the case study (1x)".
- The README file text reads "(wholesale energy; flexibility procurement at the base level, 1x)".
- Figures S1/S2 are unchanged; they were already at 1× in draft 1.

**F6. Table S12 (decision 2, option b).** Evidence: `s12_location_changes.csv`, `s12_location_changes.py` and
`s12_location_changes_stdout.json`; verifier D7.2.
- Over 100 rows, the row set is identical. 38 rows changed form; 0 rows changed location (the located labels per
  row are the same at 0094530 and 31667b4).
- No section repeats in any cell (check `v8d2_one_entry_per_section`).
- The changed rows, draft 1 → draft 2:
  - D1: "Abstract; Highlights; 4.2, Table~5; 4.2; 4.3, Table~6; 4.3; 4.4, Table~7; 4.4; 5; Table~C.1; Table~C.2;
    Table~C.3; Table~C.4" → "Abstract; Highlights; 4.2, Table~5; 4.3, Table~6; 4.4, Table~7; 5; Tables~C.1--C.4"
  - D4, D6: "4.1; 4.1, Table~4" → "4.1, Table~4"
  - D12: "4.2, Table~5; 4.2; 4.3, Table~6; 4.3" → "4.2, Table~5; 4.3, Table~6"
  - D13: "…; 4.4; Table~C.2" → "4.2, Table~5; 4.3, Table~6; 4.4; Table~C.2"
  - D16: → "4.2, Table~5; 4.3, Table~6; 4.4, Table~7; 4.6; 5; Table~C.3"
  - D28, D29, D36, D38–D41: "4.3, Table~6; 4.3" → "4.3, Table~6"
  - D37: → "4.3, Table~6; 4.6; 5"
  - D45, D46: "4.4, Table~7; 4.4; App.~C; Table~C.1" → "4.4, Table~7; App.~C, Table~C.1"
  - D47: → "4.4, Table~7; Table~C.1"
  - D48: → "4.4, Table~7; 5; Table~C.2"
  - D49, D50: → "4.4, Table~7; Table~C.3"
  - D51, D52: → "4.4, Table~7; Table~C.4"
  - D72–D77: "App.~C; Table~C.1" → "App.~C, Table~C.1"
  - D80: "Table~C.1; App.~C; Table~C.2; Table~C.4; Table~C.5" → "App.~C, Tables~C.1--C.2, C.4--C.5"
  - D82: → "App.~C, Table~C.2"
  - D85, D86: → "App.~C, Table~C.3"
  - D90–D92: → "App.~C, Table~C.4"
  - D94, D95, D98: → "App.~C, Table~C.5"
- **Layout (the v7 rule, measured).** Evidence: `s12_width_margin_sweep.json`, its stdout/stderr logs,
  `supp8d2_s12_width_sweep.py`, `s12_measure_draft2.json` and `s12_rows_draft2.csv`.
  - The sweep ran on the canonical results_v5 s8.tex with the draft-2 preamble.
  - Smallest widths for ≤ 3 lines per row: Comparison **7.48 cm** (unchanged) and Where **3.23 cm**. At 3.22 cm,
    D1 takes 4 lines.
  - Class stays at 2.29 cm. At 2.28 cm without hyphenation it is overfull; at 2.29 cm it is not.
  - V stays at 1.91 cm.
  - The table is 526.553 pt wide. The largest margin that holds it is **1.24 cm** (text width 526.945 pt). At
    1.25 cm the table is 0.177 pt overfull, and every margin up to v7's 1.49 cm is overfull.
  - The final measurement of the built fragment (1.24 cm):
    - **maximum 3 lines per row**, with 0 rows over 3 (rows by maximum: 1 line ×4, 2 lines ×67, 3 lines ×29);
    - control read back exactly;
    - plain and strict builds have 0 overfull boxes; S8 is 4 pages.
    - The instrumented build's 39.4 pt overfull is the measurement control table. Draft 1's measurement shows the
      same artefact (35.7 pt).
  - **The target of ≤ 3 lines is met.** For comparison, draft 1 had a maximum of 5 lines at 1.31 cm. With the
    draft-1 widths at 1.31 cm, the draft-2 content gives a maximum of 4 lines (D1).
- No other table cites paper locations; S12 is the only "Where" column.

**F7. Table S16 credit form of V.** Verifier D7.3; supp6_results check `v8d2_s16_credit_form::*`.
- Source: `data/SRP1/Results/P515S56/degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json`.
  - `/pairs/A_vs_C/V_pair` = 852.3539844553084, printed **852.4** (E71, E73). Draft 1 used
    `/pairs/A_vs_C/V_pair_no_credit_form` = 918.9070613185972, printed 918.9.
  - `/pairs/C_vs_notv/V_pair` = 745.4021763412152, printed **745.4** (E73, E54). Draft 1 used
    `/pairs/C_vs_notv/V_pair_no_credit_form` = 882.7002294866238, printed 882.7.
- Both classes are unchanged (resolved); every other S16 row is unchanged.
- S8 row PC.nc.n5_no_ageing uses `V_pair_no_credit_form`, which equals `V_pair` there (505.39), so the two forms
  do not conflict.
- The caption sentence, verbatim in S7 (`tab:supp-record-terms`), S8 (`tab:supp-pairs`) and S16
  (`tab:supp-aging-selected-pairs`): "For evaluations re-optimized without the terminal credit, $\nu$ and $V$ are
  those of $F = I + Q - C^{\text{Salvage}}$, the convention of the classifier of record."
- The S9 CSV `V_pair_eur` cells follow the table. `S9_aging_selected_plan.csv` `V_pair_without_credit_eur` is
  unchanged (CSV only; see Unexpected findings).

**F8. Natural wording restored** (verifier D7.4):
- s8.tex and the S8 CSV D68: "two times the largest difference" → "twice the largest difference".
- s8.tex: "(the larger range multiplied by three)" → "(three times the larger range)".
- S8 CSV D10 note: "…exceeds the larger settling range multiplied by three" → "…exceeds three times the larger
  settling range".
- Remaining draft-1 rewordings: 0 / 0.

**F9. Term scan narrowed** (generator record and verifier D5).

The terms:
- "data-based"
- "price-taker"
- "original submission"
- "multiple applied to prices": a twice / two times / three times / 2× / 3× multiplier within four words of
  "price(s)", with no "." or ";" in between
- "old price label 2x / 3x"

Results:
- Hits on draft 2: 0, over s1–s9, supplement.tex and the README.
- Positive control on the v7 TeX: 15 / 13 / 2 / 8 / 66 hits, one count per term.
- Planted controls are caught.
- Negative control: the scan does not flag "twice the largest difference", "three times the larger range" or
  "three times the larger range). Price levels are …".

**F10. Locations at 31667b4 (provisional).**
- `NUM_EXPECTED['31667b4']`: the section heading lines were re-read from the tex; the table numbering is identical
  to 0094530 (check `v8_numbering_identical_to_0094530@31667b4`).
- `NUM_ANCHOR['31667b4']`: 14 anchors were rewritten where the 31667b4 text changed. In each case I followed the
  tex.
- D58 gains a location: "not significantly above" (§4.4, the F6P converter-alternative qualifier), with an nsig
  check. Its S12 entry is unchanged.
- No row moved section between 0094530 and 31667b4 (F6).
- The 8 dropped v7 rows (D10, D11, D12, D14, D23, D24, D50, D51) remain absent at 31667b4. Evidence:
  `dropped_v7_recheck.json` and `dropped_v7_recheck.py`.
  - V8_DROP anchor counts are 0 at 0094530 and at 31667b4. The value search ("13.9", "36.9", "25.8",
    "744\,770.3", "895\,049.9", "90\,896.6", "241\,176.2", "more than 200", "three times by more than", "44\%",
    "58\%", "cycle 44") finds 0 hits in `main.tex` and `highlights.tex` at both commits.
  - Positive control at v7 6ecb61b: every anchor occurs once (8/8), and every row has ≥ 1 value hit.
  - The results run also checked `v8_dropped::*` (passed within 1492/1492).

**F11. Only the named numbers changed** (verifier D7.6, full diff in the result JSON):
- CSV numeric cells changed: 290. Of these, 288 are the S1 base-profile flexibility cells (each 2.0 × draft 1) and
  2 are the S16 `V_pair_eur` cells (918.907 → 852.354, 882.700 → 745.402).
- CSV text cells changed: 41 = 38 S12 `where_in_paper` + the D10 note + the D58 `written_in_paper` (+ "not
  significantly above") + the D68 comparison ("twice").
- TeX numeric-token changes (the Where cells excluded):
  - s1: "2" and "0.5" removed, "1" added (the sentence change);
  - s8: geometry 1.31 → 1.24 (×2) and the Where width 3.10 → 3.23 (layout);
  - s9: 918.9 → 852.4 and 882.7 → 745.4.
- Section, table and figure numbers are the same for every label (map identical). Pages 39 → 39.
- Apart from the text changes listed in F5–F8 (S1 sentences, S12 cells, the caption sentence, restored wording),
  the S1–S9 text is unchanged.

**F12. Zero solves.**
- Every run (generator, writers, verifier) reports permitted/blocked solve 0 and exec 0, and pickle load/loads 0.
  The generator checks the declared count of 0 exactly.
- The S12 sweeps and the recheck scripts import nothing from production. They run only Tectonic and `git show`.

## Commands / experiments run

All runs used `/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python`, attached and sequential, with both
streams captured.
- `gen_supplement.py --v8-draft-at 31667b4`, redirected to `supplement_v8_draft2_31667b4/gen_launch.log`. The first
  attempt was refused because the parts were uncommitted; it ran after commit 04717d34.
- `verify_supplement.py --v8-draft2 --out-dir supplement_v8_draft2_evidence/verify_v8_draft2` (and `--v8-draft`
  into `verify_v8_draft1`).
- `verify_supplement.py --supplement-dir manuscript_review/supplement_v{2..5} --out-dir …/verify_v{2..5}`.
- `regen_logs/run_regens.sh`: the v2–v7 regenerations, draft 1, the draft-2 determinism rebuild, and parts
  inputs_v2/v3/v4 and results_v2/v3/v4/v5, all into scratch. Then `regen_cmp.py <scratch> > regen_cmp.txt`.
- `supp8d2_s12_width_sweep.py supp7_measure_s12.py parts/results_v5/s8.tex supplement_v8_draft2_31667b4/supplement.tex
  <scratch> s12_width_margin_sweep.json`.
  - My first launch failed with FileExistsError: I had pre-created the workdir. Its stderr log was overwritten by
    the rerun, which used a fresh workdir.
- `supp7_measure_s12.py parts/results_v5/s8.tex supplement_v8_draft2_31667b4/supplement.tex <scratch>` with
  MEAS_ROWS_CSV set, measuring the fragment as built (its own `\newgeometry` at 1.24 cm and its own column
  specification; no override). This produced `s12_measure_draft2.json` and `s12_rows_draft2.csv`.
- `s12_location_changes.py` and `dropped_v7_recheck.py`.

## Validation

- The code diff of 3ec64e5e was inspected. All changes are behind `V8D2` / `--v8-at 31667b4` / `--v8-draft-at` /
  `--v8-draft2`, and the default and draft-1 paths reproduce (F1, F2).
- Nothing in draft 1, the earlier supplement dirs, the records, ms_figures, production code, TASKS.md,
  REVISION_CONTEXT.md, PLANNER_BRIEF or the manuscript clone was modified. The clone HEAD is still 90030c1.
- Every stderr log is 0 bytes and every return code is 0.

## Unexpected findings

1. **§4.3 "unresolved" vs S16 "indistinguishable"** for the B−C pair (Blocked item 2).
2. **Class-only statements still unlocated, as in draft 1:** §4.6 "more than doubles", §5 "converter rating and
   location remain unresolved", "positive savings … discount rates". They have no numeric anchor; the location
   column does not list them.
3. **`S9_aging_selected_plan.csv` column `V_pair_without_credit_eur`** still holds the no-credit-form values. It is
   CSV only and not printed in Table S15. Item 3 named only the S16 V cells, so I did not change it.
4. **A loose anchor.** The anchor "it increases from 51.1" still matches at 31667b4, but only as a substring of
   "credit increases from 51.1". The location is correct (same row, same section), but the anchor is loose.
5. **Parts provenance commit.** The parts were built at 55396613 with the 3ec64e5e writer contents, before that
   commit. The inputs_v4 provenance records git_head 55396613. Its script sha256 equals the committed blob, and the
   regeneration at 04717d34 is identical apart from git_head.
6. **README multiplier convention** (Blocked item 1).

## Remaining issues

- The location column stays provisional until the final Overleaf commit is named.
- Blocked items 1–5 await rulings.

## Not confirmed

- **Paper-word choices.** I did not check the wording of the paper itself (e.g. "unresolved" in §4.3) against the
  records beyond the S8/S16 classes.
- **README content.** No README content beyond the S1 base-profile description was re-derived. The verifier checks
  the README term scan and the S1 column description only.
- **Rendered PDF.** The PDF's visual layout of Table S12 was checked by measurement (line counts per cell via
  `\prevgraf`), not by visual inspection.
- **Paper-side scope of the dropped-row search.** The re-check searched `main.tex` and `highlights.tex` at 31667b4.
  `main.tex` has no `\input` or `\include` of tex (only `\includegraphics`), per `git ls-tree -r 31667b4` and a grep.
  The other tex files in the clone were not searched: `clean.tex`, `marked.tex`, `main_latexdiff.tex`,
  `cover_letter.tex`, `response_to_reviewers_draft.tex` and `section2_expert_draft.tex`. They are not part of the
  paper's build.
