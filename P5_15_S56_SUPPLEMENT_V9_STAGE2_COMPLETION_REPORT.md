# P5.15 S56 — Supplement v9, stage 2 completion: revision 4 (Planner report, 2026-12-19)

The author's order of 2026-12-19 accepted Stage 2 conditionally on revision 4: the three wording corrections, the D58–D60 text "(comparison of the plans in Table C.1)", the numbering sentence in the S8 introduction and the README, `v7_no` removed from the reader-facing CSV, and the S16 caption deferred to Stage 3. On success: commit, push and report, then proceed to Stage 3.

Predictions H1–H5 were recorded in `d5ff73b7` before the run. **All held, and no unexpected discrepancy arose, so the conditions are met.** The Planner's push failed: no GitHub credentials are available in this session (`could not read Username for 'https://github.com'`). The push is with the author.

**Final Stage 2 draft:** `manuscript_review/supplement_v9_draft2r4_43f4a56/`

| File | Pages | sha256 |
|---|---|---|
| `supplement.pdf` | 38, 10 pt | `33459c21de79161eed51da3f3548c05d354ed75807745cd6adb5873d554db79c` |
| `SRP1_supplement_v9_draft2r4_13bf937b.zip` | — | `13bf937b89875634e909da9a25665b3d1fa17ecdc48526a20145b824b1c3d12d` |
| `supplement_v9_draft2r4_43f4a56_record.json` | — | `9ff2ff4195d982626309386a076785046ebd48628c06e9684a713cd3909e9c5f` |

The Planner re-checked all three hashes. Evidence is in `manuscript_review/supplement_v9_draft2r4_evidence/`; `WORKER_REPORT_W-v9h.md` was saved verbatim and hashed.

## Decisions needed

None for Stage 2. Two internal-only leftovers are recorded for the final reproducibility review. Neither is shipped in the archive:
- In the results provenance, the per-row `relative_pct.formula` of D2, D7, D8, D42–D44, D96 and D97 still reads "relative value as written in the paper".
- The v8-era provenance block keeps `v7_no`. This is intentional history.

## Blocked on the author

- **Push.** The branch is 6 commits ahead of origin (`d5ff73b7` … this report's correction commit). Origin has nothing new, so a plain push suffices: `git push origin feature/derivative-free-planning`. Stage 3 work proceeds locally meanwhile.

## Changed

- `d5ff73b7`: author rulings and predictions H1–H5.
- `c7e78f24`: writers, with `--v9-draft2-rev 4` explicit and the default unchanged at 2.
- `37322e78`: results part `supplement_v9_build/parts/results_v9d2r4/`.
- `e6512a5c`: draft and evidence.
- The commit carrying this report also carries the saved Worker report, TASKS.md and REVISION_CONTEXT.md. Not pushed: the push needs the author's credentials.

**Against revision 3** (Planner check, archives unzipped):
- Only `README.md`, `S8_pairwise_comparisons.csv` and `SHA256SUMS.txt` differ.
- **CSV:** `v7_no` is removed, leaving 20 columns with none shifted. Exactly three cells changed: the D58, D59 and D60 `comparison` text, now "…, 1.5x (comparison of the plans in Table C.1)".
- **README:**
  - "Every difference reported in the paper or in this supplement".
  - The `relative_pct` description: the reduction convention for D2, D42 and D43.
  - The `v7_no` row is removed.
  - The numbering sentence is kept.
  - No reference to an earlier version remains in any archive member, `.tex` file or PDF page (46 sources searched).
- **PDF:**
  - Your numbering sentence now opens S8: "…by the benchmark in Section S5. Each comparison is assigned a unique identifier (D1–D100) that is used consistently throughout the supplementary material and accompanying data files. For two plans, …". The Planner checked this on preview p. 25.
  - D58–D60 now take two lines each (p. 27).
  - Three Table S12 rows move page (D17, D56, D94). The `.aux` is byte-identical to revision 3, so no label moved. The PDF is 38 pages with 0 warnings, 0 undefined references and 0 overfull boxes.
- The historical D→v7 mapping (72 carried, 28 new) is kept in the record's `v9_info` and in the internal provenance.

**Stage 2 as a whole:**
- **v9 against v8:**
  - S5–S8 text, with Planner corrections C4–C8;
  - Table S12 locations audited at 43f4a56;
  - the D71 sign and text corrections;
  - the strict same-plan boundary in v9;
  - the `written_in_paper` refresh, with the new `paper_status` column (reported 81, derived 10, supplement-only 9);
  - the D19 operands;
  - the numbering wording;
  - `v7_no` removed.
- **Unchanged:** every number, class and D-identifier.

## Found

| | Prediction | Outcome |
|---|---|---|
| H1 | Every number, class and D-identifier equals revision 3 (and revision 2) | **Held** |
| H2 | The CSV differs from revision 3 only by the removed `v7_no` and the D58–D60 `comparison` text | **Held.** 3 cells, 1 column (Planner diff) |
| H3 | The PDF text differs only by the numbering sentence and the D58–D60 text; 38 pages | **Held.** Rows reflow, labels unchanged |
| H4 | The README differs only in the S8 description, `relative_pct` and the `v7_no` row | **Held.** Plus the file table's column count, 21 → 20 |
| H5 | v2–v8, v8 drafts 1–4, v9 draft 1 and draft 2 revisions 1–3 reproduce byte for byte; revision 4 is deterministic | **Held.** Three identical builds |

**Checks:**
- Verifier revision 4: 42 checks PASS.
- Negative controls: 25, all caught. The 5 new ones are `v7_no` reinstated, the old D58 phrase in the CSV, the old D58 phrase in Table S12, the numbering sentence missing, and the README missing "or in this supplement".
- The boundary tests pass.
- Zero solves, zero pickle loads, zero model builds.
- The canonical cache is unchanged.

**Final reproducibility review item, recorded in TASKS.md.** These 17 comparisons cannot be reconstructed from the supplementary archive alone:
- D49, D50, D65, D66, D85, D86, D87 (repriced credits);
- D51, D52, D89–D93 (reweighted costs);
- D62, D63 (scenario-set components);
- D68 (pilot offsets).

No extraction was done now, as instructed.

## Not confirmed

- The S12 row heights (≤ 3 lines) were checked visually and from the page text, not by layout measurement as in revision 2.
- The version-mention search covered the archive, the `.tex` sources and the PDF text. Internal provenance and records keep v7 and v8 history by design.
