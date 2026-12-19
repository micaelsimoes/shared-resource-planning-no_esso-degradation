# Worker Report: W-v9f (Supplement v9 draft 2, stage 2: S5–S8)

(The Worker returned this report in its final message because its rules forbid writing report files. The Planner saved it here verbatim, 2026-12-19.)

## Blocked on Planner

1. **The report file was not written. Please save it.** My operating rules forbid writing report `.md` files, so I took the task's fallback: this message is the full report. Please save it as `manuscript_review/supplement_v9_draft2_evidence/WORKER_REPORT_W-v9f.md`, add its sha256 to that directory's `SHA256_INVENTORY.txt` (the header line already says the Planner adds it), and commit both by filename.
2. **The work went in as three commits, not one.** The canonical `gen_supplement.py --v9-draft2-at` refused the first launch with "the canonical run needs these committed and clean: results_v8/* … gen_supplement.py". I followed the W-v9a draft-1 precedent (writers, then part, then draft): `499f5984` writers, `5da4f451` results part, `324fc6ec` draft and evidence. Nothing was pushed. If you need a single commit, say so; I did not rewrite history.
3. **`499f5984` mixes W-v9e's and W-v9f's script changes.** W-v9e's uncommitted edits were not snapshotted before I edited the same files, so no W-v9f-only script diff exists. The W-v9f changes are listed under "Changed" below.
4. **The 40 stale `written_in_paper` values still need an author decision.** They are left exactly as in v8, as instructed. The list is under "Found".

## Changed

**Commits on `feature/derivative-free-planning`:**
- **`499f5984`**: writers. Files: `manuscript_review/supp6_results.py`, `gen_supplement.py`, `verify_supplement.py`, the new `manuscript_review/p515_v9_same_plan_boundary_test.py`, and `manuscript_review/supplement_v9_build/s12_location_map_draft2_final.csv`.
- **`5da4f451`**: results part `manuscript_review/supplement_v9_build/parts/results_v8/` (31 files). Built with `supp6_results.py --v9-draft2 --v9-draft2-rev 2` at 499f5984; 182/182 checks.
  - Before building, I confirmed no committed report cites this path (`git grep` finds it only in `gen_supplement.py`).
  - A first build made at 93b00e14 with the uncommitted tree was moved, not deleted, to `/private/tmp/claude-501/s/455958068561/scratchpad/w_v9f/pre_commit_part/`. It is byte-identical to the committed part.
- **`324fc6ec`**: draft `manuscript_review/supplement_v9_draft2_43f4a56/` (did not exist before; plus a `SHA256_INVENTORY.txt`) and evidence `manuscript_review/supplement_v9_draft2_evidence/` (106 files).

**Draft 2 outputs:**
- zip `SRP1_supplement_v9_draft2_9017fb56.zip`, sha256 9017fb5602b8dea41b024723bd2f221c160cfa62cfdd12b14a5e680649519d46 (12,498,485 B)
- PDF sha256 605402008bbec484123f066636bc1b3f737f9af095183c231662444f0ffecf18, **38 pages**
- record sha256 75ac44f069ebba4f468499dcffa509468efd9e49770dd2bdaa1ee701f51ed3d2
- 227/227 generator checks; 0 LaTeX warnings, 0 undefined references, 0 overfull boxes.
- Canonical Tectonic cache, `--only-cached`, no `TECTONIC_CACHE_DIR`, 10 pt.
- Guards 0/0/0/0; pickle 0. No solves, no pickles, no model builds.

**What W-v9f changed, on top of W-v9e's uncommitted base:**

1. **S12 reference form is candidate B**, `{\let\bfseries\relax\ref{label}}`.
   - The "PENDING PLANNER RULING" comments in `supp6_results.py` and `verify_supplement.py`, and in the map tool, are replaced by a one-line record of the ruling (W-v9e review, TASKS 93b00e14).
2. **CSV tilde style.**
   - D23–D26 now read `Table~S13; Tables~6, C.2`; D53–D57 read `Supporting data (Table~S9)`.
   - `_conv` in both writer and verifier now emits `Table~S<n>`.
   - The map was regenerated with the adapted tool (`evidence/tools/make_final_map.py`). Exactly 9 cells changed (sha cf23a20c → 0747faa5). The W-v9e version is kept as `evidence/map/s12_location_map_draft2_final_W-v9e_cf23a20c.csv`, with the diff alongside.
3. **D71** is as authorized: `other_terms` is coordinated − centralized, max-abs 0.12454068881925195; `written_in_paper` = "-0.125; never exceeded 0.13".
4. **C4–C8** are unchanged from W-v9e.
5. **README and metadata order wording**, v9 draft-2 outputs only (v8 strings untouched):
   - S8 file description now reads: "Every difference reported in the paper: operands, value from the records, resolution terms and class; numbered as in Supplement v8 (D1, D2, ...); the order follows v8, not the order of first appearance in the revised article."
   - The `no` column description and the 100 row `no` formulas in provenance use the same wording.
   - `s8.tex` (proposal text) never carried the phrase.
6. **Strict same-plan boundary** (author ruling 2026-12-19):
   - New `v9_step_class` (resolved iff |d| > R + 3000, V ≤ R/4 and limits met; else unresolved if |d| ≥ 7000; else indistinguishable).
   - `v8_step_class` logic is untouched; it gets a comment marking it as the historical v8 rule (≥), kept for v8 reproducibility.
   - The v9 path now classifies all 12 same-plan comparisons with `v9_step_class` (S8 D2, D42, D43, D44, D96, D97 and the six Table S16 pairs). It checks the result equals both the class carried from v8 and `v8_step_class`.
   - Notes of D2/D42/D43 now end "…: resolved iff |difference| > R + 3 kEUR (i.e. outside the inclusive reporting margin), V <= R/4 and the limits met; percentage of the operating savings without aging". D44/D96/D97 get the same rule followed by "; percentage relative to the value without aging".
   - Provenance strings changed to the strict form: the S8 row class formula (100 rows; I also added ", inclusive" to "within 3 kEUR of R"), the S9-pairs column and row class texts (1 + 6), and `formulas/class_step`. This also changes README line 519 (S9 pairs `class`).
   - `s9.tex` gets one edit, `$|\Delta| \ge R + 3$` → `$|\Delta| > R + 3$` (PDF p. 37). The proposal-based `s8.tex` states no threshold for this rule and is consistent with it.
   - Generator: `V_ASSEMBLY['9-draft2r2']` now compares only the figure files with v8 byte for byte (s9.tex is checked by the writer and the verifier). Its `v9_info` records the boundary ruling, the order wording and the S12 form.

## Found

**Verifier** (`verify_supplement.py --v9-draft2` on the committed draft): **28/28 PASS, VERDICT PASS** (`evidence/verify_v9_draft2/`).
- X0: identity checks pass.
- X1 (F1):
  - 33 CSVs equal v8's except S8 (changed) and S5_centralized (added).
  - The map is derived correctly, with the tilde CSV text.
  - S8 cells differ only as declared.
  - The 21 figures equal v8's.
  - s9.tex equals v8's with exactly the declared edit.
  - s1–s4 and supplement.tex equal draft 1's.
- X2: table bodies equal v8's after masking.
- X3: every new prose number traces to its source.
- X4: Table B.1 24/24; D71 `written_in_paper` items found in main.tex.
- X5: the proposal plus C4–C8 leaves 0 residual (C4–C8 residual 0).
- X6: README equals draft 1's plus the declared edits.
- X7: numbering equals v8's; compile clean; canonical toolchain.
- **X8a:** 12 same-plan differences, min |d| 738.05 €, none within 0.5 k€ of 13 k€.
- **X8b:** D20, D58, D87, D88 and the S16 pair, all below 7 k€, pass every check and are indistinguishable.
- **X9 boundary points** match the expected classes (verifier's own implementation).
- **X9 no class change:** all 100 S8 rows plus 6 S16 pairs get the same class under the strict and the historical rule (differ: []); the 12 same-plan classes equal the classes in the draft; no |d| equals 13 000 or 7 000.
- **X9 metadata:** provenance uses the strict and v8-order texts at the 5 declared paths. No "|difference| >= R" or "in order of first appearance" remains outside the recorded v8 values.
- **X9 aux:** the Table S12 `\ref`s (9 rows, D23–D57) resolve in this draft's .aux to S13 and S9.
- **15 negative controls, all caught.** They include:
  - a synthetic |d| = 13,000 row, where the strict rule gives unresolved and the v8 rule resolved;
  - D96 set to exactly 13,000;
  - the D44 note reverted;
  - an S12 `\ref` pointed at S10;
  - s9 reverted to ≥.

**Prediction F1–F6 status:**
- F1 holds: no numeric value, identifier or class changed versus v8, except the authorized cells below.
- F4 holds (convention changes no class).
- F5 holds (see reproducibility).
- F6 holds: numbering S1–S9 / Tables S1–S17 / Figures S1–S21 unchanged, 0 undefined or overfull, S12 rows ≤ 3 lines.

**Every changed field versus v8** (S8 CSV; full list in `evidence/diffs/S8_csv_cells_v8_vs_v9_draft2.tsv`):
- `where_in_paper`, 50 cells: D1 D2 D3 D5 D7 D8 D12 D13 D15 D16 D18 D20 D21 D22 D23 D24 D25 D26 D30 D33 D37 D42 D43 D44 D45 D46 D47 D48 D49 D50 D51 D52 D53 D54 D55 D56 D57 D58 D59 D60 D61 D62 D63 D64 D65 D66 D69 D70 D71 D93
- D71 `other_terms` (sign convention) and D71 `written_in_paper` (0.12 → "-0.125; never exceeded 0.13")
- `note` of D2, D42, D43, D44, D96, D97 (strict rule)
- No other cell differs. Other changes beyond the CSV: `S5_centralized_cost_check.csv` added, README edits (`diffs/README_*`), s5–s8 text, the one s9 sentence, and the provenance strings.
- Compared with W-v9e's candidate B: 15 cells (9 tilde, 6 notes), 3 README lines, the one s9 line.

**Boundary test** (`p515_v9_same_plan_boundary_test.py`, production functions; PASS; guard 0; `evidence/boundary_test/`). Each line is the same for +d and −d; band_class gives "worse" for positive d and "improvement" for negative d.

| point | V | limits | v9_step_class | band_class | D44 path | v8_step_class (historical) |
|---|---|---|---|---|---|---|
| 13 000 | 100 | met | unresolved | unresolved | unresolved | **resolved** (recorded v8 behaviour, not a failure) |
| 13 000.01 | 100 | met | resolved | worse / improvement | resolved | resolved |
| 12 999.99 | 100 | met | unresolved | unresolved | unresolved | unresolved |
| 7 000 | 100 | met | unresolved | unresolved | unresolved | unresolved |
| 6 999.99 | 100 | met | indistinguishable | indistinguishable | indistinguishable | indistinguishable |
| 14 000 | 2 500.01 | met | unresolved | worse / improvement | unresolved (frozen withholds) | unresolved |
| 14 000 | 100 | not met | unresolved | worse / improvement | unresolved | unresolved |
| 14 000 | 2 500 | met | resolved | worse / improvement | resolved | resolved |

The D44-path composition is evaluated with `band_class` itself. The test first asserts the three production source lines are present verbatim.

**No-class-change assertion.** The writer check `v9d2r2_same_plan_strict_no_class_change` holds: all 12 same-plan comparisons have the same class under v9 rule, recorded class and v8 rule (11 resolved; the S16 pair "Cycling aging only − re-optimized without the credit", 738.05 €, indistinguishable). Verifier X9 confirms this over D1–D100 and Table S16.

**Reproducibility** (scratch, committed writer bytes; `evidence/regen/regen_cmp.txt`):

| version | zip | PDF |
|---|---|---|
| v2 | 864a5779 identical | (none) |
| v3 | e6f5ce6a identical | (none) |
| v4 | d175ea0e identical | (none) |
| v5 | d2fa2172 identical | (none) |
| v6 | 5982b57c identical | 43476ced identical |
| v7 | 5982b57c identical | b981e947 identical |
| v8 final | 9a1a760b identical | e6598943 identical |
| v8 draft 1 | c05ebdab identical | 3bf285a8 identical |
| v8 draft 2 | 85e7637a identical | aaf569c5 identical |
| v8 draft 3 | 230447e0 identical | 30b032ad identical |
| v8 draft 4 | b6d830a3 identical | 06eac73f identical |
| v9 draft 1 | b9de1544 identical | 1a6a7e32 identical |
| rev 1 (W-v9b) | 6b4aa150 identical | identical (080ef840) |

- Rev 1 was built with W-v9e's scratch copy of W-v9b's cache, as in W-v9e.
- Records and logs differ only in run fields and in the order of Tectonic note lines (same pattern as W-v9e).
- `verify --v9-draft1`, `--v8-final` and rev-1 verify: all PASS.
- **Determinism:** three builds (scratch trial, canonical, post-commit scratch) give identical zip 9017fb56 and PDF 60540200; results parts are identical (`evidence/determinism/`).
- The canonical cache inventory (376 files) is unchanged before and after all builds (`evidence/cache/`).

**Previews** (110 dpi, PDFKit renderer; `evidence/previews/`, pages 18–28 and 37):
- 10 pt layout looks normal.
- "Table S13" and "Table S9" render in normal weight in the Related-result column.
- The strict sentence appears on p. 37.
- I saw no layout problem.
- Measured S12 heights (`supp7_measure_s12.py`, `evidence/s12_heights/`): maximum 3 lines (69 rows of 2, 27 of 3, 4 of 1), no row over 3. The plain and strict builds have 0 overfull boxes. The instrumented build shows 39.4 pt, the same as W-v9e's measurement.
- Pagination equals draft 1: 38 pages, no label changed page (`evidence/aux_v8_draft1_vs_v9_draft2.txt`).

**The 40 stale `written_in_paper` rows**, from W-v9e's trace, copied as `evidence/w_v9e_traces2_written_in_paper_and_order.txt`: D1, D16, D19, D20, D21, D23, D24, D25, D26, D27, D43, D45, D46, D47, D49, D50, D51, D52, D53, D54, D55, D56, D57, D58, D59, D60, D65, D66, D72, D73, D74, D75, D76, D77, D80, D83, D84, D85, D86, D97. W-v9e's criterion was "an item not found at the mapped location". D23–D26 and D53–D57 point into the supplement, so they are flagged by construction.

## Unexpected findings
- My first attempt to write the determinism summary hung a shell command (zsh `set --` left a `shasum` waiting on stdin). I killed only that process (PID 90342) and rewrote the file with Python. No artifact was affected.
- The manuscript clone has an untracked `.DS_Store` dated Oct 7. It predates this task; the clone HEAD is 43f4a56 and I did not modify it.

## Not confirmed
- **W-v9e's written report:** I did not find it in `/private/tmp/claude-501/s/455958068561/scratchpad/w_v9e/` (I searched for `*report*` and `*.md`). I relied on TASKS.md (93b00e14), W-v9e's evidence files and traces.
- **The bold "??" failure mode:** I did not reproduce the case where a first-pass `\ref` is undefined in the full build. The canonical build passed on its first launch, and the isolated S12 measurement build, which has unresolved refs, compiled with exit 0.
