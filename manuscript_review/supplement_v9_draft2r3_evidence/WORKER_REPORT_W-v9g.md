# Worker Report: W-v9g (Supplement v9 draft 2, revision 3)

(The Worker returned this report in its final message. The Planner saved it here verbatim, 2026-12-19.)

Revision 3 is built, verified and committed in three commits. Every prediction G1–G6 holds. No numeric or class change was needed, so no stop was triggered. One point on G3 needs your call (item 1 below).

## Blocked on Planner

Nothing blocks the commit. Four items need your decision; the task did not authorise these changes, so I left them as they are:

1. **Sign convention of relative_pct in D2, D42 and D43.**
   - The magnitudes match the operands exactly. The signs are opposite: the stored values are +15.14, +7.34 and +7.80, while the literal signed ratios are −15.14, −7.34 and −7.80.
   - This is the "reduction of the operating savings" convention also used in Table S16. No numeric change is implied. The verifier records it as information.
   - Options: keep as is, or add a description that says "reduction". A description change would be a wording change outside this task.
2. **Stale reader-facing texts I left as they are.**
   - The README description of the S8 file still opens "Every difference reported in the paper". This conflicts with the 9 supplement_only rows.
   - The README `relative_pct` column ("where the paper states it so") and the Table S16 caption (s9.tex l. 151) both say the paper states these percentages. main.tex at 43f4a56 no longer prints 7.3 % or 7.8 %.
   - The comparison texts of D58–D60 (CSV and Table S12) quote "the highest among the four fixed plans". That phrase appears 0 times in main.tex at 43f4a56.
3. **The PDF never describes the D-numbering.** I found no sentence about it in any .tex file. So the author's sentence appears only in the README: the S8 file description and the `no` column. I did not add it to the PDF, because that would change the PDF beyond G5. Decide whether the PDF should carry it.
4. **Mentions of earlier versions (inventory only, unchanged).**
   - README l. 458: the `v7_no` column, described as "number of the same comparison in the previous version of this table (new: added in this version)".
   - The `v7_no` header and values in S8_pairwise_comparisons.csv: 72 D-numbers and 28 "new".
   - The README, every CSV and every PDF page contain no "Supplement v8", "version 8", "v8" or "v7" text otherwise. The file is `supplement_v9_draft2r3_evidence/version_mentions_inventory.tsv`.

## Changed

**Commits** (by filename, not pushed; HEAD was 7c7fed12):
- `4ec7db24`: the writers `manuscript_review/supp6_results.py`, `gen_supplement.py` and `verify_supplement.py`. Revision 3 is explicit; the default stays 2.
- `7f2c1036`: the results part `manuscript_review/supplement_v9_build/parts/results_v9d2r3/` (187/187 checks, 31 files) and its logs.
- `20102740`: the draft `manuscript_review/supplement_v9_draft2r3_43f4a56/` (39 files including SHA256_INVENTORY.txt) and the evidence directory `manuscript_review/supplement_v9_draft2r3_evidence/` (106 files including SHA256_INVENTORY.txt in the rev-2 layout).

**Hashes:**
- Zip `SRP1_supplement_v9_draft2r3_3c42c8a2.zip`: sha256 3c42c8a23a8cfb8a9bfecc9cf01e6c051c27543cbc5ab41dffe543cbf868754f.
- PDF: 88b1b25d644ead1282d675ec1e9eb14d9078eaa423713a0a414ca235acf14beb, 38 pages.
- Record `supplement_v9_draft2r3_43f4a56_record.json`: 6c8146cce534c567bbcd6ab42a3fa36b636fe2154ae3040a17d6a4a8da757b58.
- The generator ran 228/228 checks, with 0 warnings, 0 undefined references, 0 overfull boxes, and guards at 0/0/0/0.

**Predecessor:** `v9.predecessor_revision` names revision 2:
- zip 9017fb56…, PDF 60540200…, record 75ac44f0…;
- commit 324fc6ec, results part results_v8;
- the generator checks all of these on disk and requires them committed and clean.

The published predecessor stays v8. `v9_info` records `task` W-v9g, the author order, `numbering_text` (the reader-facing sentence; the relation to v8 is kept as internal only), the written_in_paper refresh, the D19 operands and the cells changed against revision 2.

**Modes:**
- `supp6_results.py --v9-draft2 --v9-draft2-rev 3`
- `gen_supplement.py --v9-draft2-at 43f4a56 --v9-draft2-rev 3` (refuses if the output exists; canonical build requires TECTONIC_CACHE_DIR to be unset)
- `verify_supplement.py --v9-draft2 --v9-draft2-rev 3` (defaults to the rev-3 directory; writes the result JSON plus two evidence CSVs, each opened in exclusive-create mode)

Nothing outside these files was modified. The Overleaf clone is still at 43f4a56 and clean. results_v8, the rev-2 draft and the rev-2 evidence are untouched.

## Found

**Pure-ASCII question (item 1).** The sentence appears only in the README, where it uses the en dash. Those two en dashes are the README's only non-ASCII characters. No CSV contains the sentence. The provenance JSON is not shipped in the archive.

**G1: every number and class equals revision 2. Holds.**
- 44 cells changed against revision 2:
  - written_in_paper in the 40 ordered rows;
  - written_in_paper in the three extension rows D42, D90 and D96;
  - the D19 operands.
- One column was added: `paper_status`.
- In all 100 rows, these columns are unchanged: record_price_multiplier, price_level, difference, difference_unit, relative_pct, V_pair_eur, nu_sum_eur, abs_dPi_eur, G_sum_eur, A_sum_eur, other_terms and class.
- Archive entries that differ from revision 2: README.md, S8_pairwise_comparisons.csv, SHA256SUMS.txt.
- The cell-by-cell list is in `diffs/S8_csv_cells_v9_draft2_rev2_vs_v9_draft2r3.tsv`.

**G2: D19 reproduces 19.3087 %. Holds.**
- F(E14) = 812,007,610.4495497; F(E23) = 811,825,206.3398672; I(E23) = 944,672.0860765042 (944.7 k€).
- 100 (F(E14) − F(E23)) / I(E23) = 19.308722293258146. This equals the stored value exactly.
- The rev-2 form (E23 − E14) gives −19.3087223.
- I corrected the text in the CSV, in Table S12 (`\emph{[(E14 $-$ E23) / I(E23)]}`) and in the provenance.

**G3: D19 is the only operand error. Holds**, with the relative_pct convention in Blocked on Planner item 1. The operand table covers all 100 rows (`verify_v9_draft2r3/verify_supplement_v9_draft2r3_operand_table.csv`):
- 83 rows can be evaluated from the archive's own CSVs. All 83 match the stored difference in sign and value; D19 now matches.
- 17 cannot be evaluated from the archive:
  - repriced credits: D49, D50, D65, D66, D85, D86, D87;
  - reweighted costs: D51, D52, D89–D93;
  - scenario-set components: D62, D63;
  - pilot offsets: D68.
- relative_pct, where it can be evaluated:
  - D44, D96, D97: match with sign;
  - D2, D42, D43: match in magnitude only (see item 1).
- There were no other description reversals to correct.

**G4: supplement-only rows. Holds.**
- D23–D26 and D53–D57 have status supplement_only and an empty written_in_paper cell.
- 403.1, 439.6, 150.4 and 82.9 are not printed in main.tex at 43f4a56. I searched every line, comments included, after reducing `\,`, `$` and `~`: 0 token hits. A raw substring count with `\,` removed also gives 0.
- D23–D26 are printed in Table S13.
- D53–D57 follow from the Table S9 F cells within the printed precision. For example, D53 = F(E7) − F(E1) = 665,286.7 − 665,242.5, in [44.10, 44.30].

**Status counts:** reported 81, derived 10, supplement_only 9.
- Derived rows, each recomputed by interval arithmetic over the printed precision:
  - D6 = 808.3 − 0.7;
  - D19 = 100 × 182.4 / 944.7, in [19.3014, 19.3140];
  - D27 = 100 − 62;
  - D58, D59, D60 = 408.4 − 407.2, − 83.3, − 391.1;
  - D83 = 182.4 − 21.9;
  - D84 = 163.0 − 10.0;
  - D96 = 429.7 − 386.3 (relative 10.10 %);
  - D97 = 386.3 − 339.8 (relative 10.82 %).
- The verifier found 125 printed items. Each sits inside its where_in_paper locations, with file:line recorded. Every numeric item of a reported row equals the stored value at its printed precision.
- The evidence table has 144 rows: `verify_v9_draft2r3/verify_supplement_v9_draft2r3_written_in_paper_evidence.csv`, with columns row, status, item, file_line and locations.

**The 40-row refresh** (revision 2 → revision 3; the remaining rows are in the TSV):

| Row | Revision 2 | Revision 3 |
|---|---|---|
| D1 | 182.4; positive net saving | 182.4 |
| D19 | 19 | 182.4; 944.7 (derived) |
| D23–D26 | 403.1 / 439.6 / 150.4 / 82.9 | empty (supplement_only) |
| D27 | 38 | 62 (derived) |
| D43 | 8 | 98.9 |
| D53–D57 | 38.6; 60.8 | empty (supplement_only) |
| D58 | again not significant; not significantly above; the highest among the four fixed plans | 408.4; 407.2; still offers no discernible economic advantage |
| D65 | 284.5; 388.7; positive net saving; positive savings | 284.5 |
| D72–D77 | value; raise total planning cost | value; none of the four plans recovers its investment cost |
| D83 / D84 | 160.6 / 153.0 | 182.4; 21.9 / 163.0; 10.0 (derived) + "yields a larger net saving than the reference unit" |
| D97 | 11 | 429.7; 386.3; 339.8 (derived) |

**Extensions** (rows outside the 40 that attributed an unprinted value; corrected):
- D42: "7" → "93.1".
- D90: "60.0; positive" → "60.0". The one "positive" in App. C refers to the Table C.3 alternative.
- D96: "10" → "429.7; 386.3", derived. The one "10\%" in App. C is the SoC band.

**Other rows:**
- Status only (D6, now derived): text unchanged.
- Stale but unchanged: see item 2.
- Not stale:
  - D91/D92 "negative" matches App. C l. 2420.
  - D82 "not significant" matches the footnote at l. 2491.

**G5: PDF. Holds.**
- The text diff against revision 2 is one line, on p. 26: `[(E23− E14) / I(E23)]` → `[(E14− E23) / I(E23)]`. File: `pdf_text/pdf_text_rev2_vs_rev3.diff`.
- 38 pages. supplement.aux is byte-identical to revision 2's, so no label changed number or page.
- 0 warnings, 0 undefined references, 0 overfull boxes.
- The canonical cache was built with `--only-cached`. Its inventory has 376 files and is unchanged before, after and at the end; it also equals rev 2's `canonical_cache_before.sha256`.
- Previews at 110 dpi with the unchanged W-v9f renderer: Table S12 pp. 25–28, plus rev-2 p. 26 for comparison, in `previews/`.

**G6: reproducibility. Holds.**
- These reproduce byte for byte (zip and PDF) in scratch output directories: v2–v8; v8 drafts 1–4; v9 draft 1; draft 2 rev 1 (with the scratch lmtt cache); rev 2, both its part (31/31 files) and its draft (zip 9017fb56, PDF 60540200).
- Only run fields in the records and the order of Tectonic note lines differ.
- Rev 3 is deterministic: three builds give identical zip, PDF, .tex files and .aux:
  - A: the pre-commit trial;
  - B: the canonical build;
  - C: a scratch rebuild after the commits.
  The part rebuild is 31/31 identical.
- Earlier verifier modes all PASS: v9-draft1, v8-final, rev 1 and rev 2. The rev-2 output is the same 29 PASS lines as committed.
- `p515_v9_same_plan_boundary_test.py` PASS; its output equals rev 2's apart from the header and output path.
- Files: `regen/regen_cmp.txt`, `determinism/determinism_v9_draft2r3.txt`.

**Verifier rev 3:** PASS, 37 checks, 0 failures, guards 0/0.
- All rev-2 checks run with the declared rev-3 cells masked. X8a/X8b, X9 and the S12 aux check all pass.
- The new X10 adds: predecessor revision, G1, tex/aux, G2, the written_in_paper evidence, G4, operand table, numbering text.
- All 20 negative controls are caught, including the 5 new ones:
  - D19 operands reverted (CSV and S12);
  - D23 given reported with "403.1";
  - D1 with "positive net saving";
  - D30 difference + 1e-6;
  - the v8 numbering wording reinstated in the README.

## Not confirmed

- I inspected only p. 26 visually. Pages 25, 27 and 28 were rendered but are confirmed only through text identity with revision 2.
- An earlier scratch note of mine counted "134 items". The verifier finds 125 printed items, plus 10 derivation rows and 9 supplement-only rows. I did not reconcile the 134; treat 125 as the figure.
- The 17 rows that cannot be evaluated from the archive are not operand-checked.
- Supplement-only checks for D53–D57 recompute the value from the Table S9 F cells. The Δ itself is printed only in Table S12.
- The extended "previous version / this version" pattern searches the README, the CSVs, the .tex files and the full PDF page text. I did not search beyond these.
