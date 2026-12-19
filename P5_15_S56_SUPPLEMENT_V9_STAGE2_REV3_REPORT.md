# P5.15 S56 — Supplement v9, stage 2, revision 3 (Planner report, 2026-12-19)

This report follows `P5_15_S56_SUPPLEMENT_V9_STAGE2_REPORT.md`. Order: author, 2026-12-19:
- C4–C8 accepted;
- the D-row identifiers kept, with reader-facing numbering wording;
- Decision 3 = option (b);
- D19 operand correction.

Predictions G1–G6 were recorded in `7c7fed12` before the run. Manuscript frozen at Overleaf `43f4a56`.

**Draft:** `manuscript_review/supplement_v9_draft2r3_43f4a56/`

| File | Pages / size | sha256 |
|---|---|---|
| `supplement.pdf` | 38 pages, 10 pt | `88b1b25d644ead1282d675ec1e9eb14d9078eaa423713a0a414ca235acf14beb` |
| `SRP1_supplement_v9_draft2r3_3c42c8a2.zip` | — | `3c42c8a23a8cfb8a9bfecc9cf01e6c051c27543cbc5ab41dffe543cbf868754f` |
| `supplement_v9_draft2r3_43f4a56_record.json` | — | `6c8146cce534c567bbcd6ab42a3fa36b636fe2154ae3040a17d6a4a8da757b58` |

The Planner re-checked all three hashes. Evidence: `manuscript_review/supplement_v9_draft2r3_evidence/`, with `WORKER_REPORT_W-v9g.md` saved verbatim and hashed.

## Decisions needed

Revision 3 does everything ordered. The Worker found four residual reader-facing items that the order did not cover, and left them unchanged. Items 1–3 can be applied together as revision 4: a bounded Worker task of about 1 h, zero solves, re-verified exactly as revision 3.

1. **Three stale wordings that attribute to the article something it no longer prints.** Recommendation: correct all three in revision 4.
   - **README, S8 file description:** "Every difference reported in the paper" contradicts the 9 `supplement_only` rows. Proposed: "Every difference reported in the paper or in this supplement".
   - **README, `relative_pct` column:** "the difference as a percentage, where the paper states it so". The article at 43f4a56 no longer prints 7.3 % (D42) or 7.8 % (D43).
     - Proposed: "the difference as a percentage of the reference named in the comparison; for the operating-cost rows of the selected plan under two aging settings (D2, D42, D43) it is the reduction of the operating savings caused by aging, as a percentage of the savings without aging".
     - This also documents a sign convention. For D2, D42 and D43 the operands give a negative difference (Q falls without aging), while `relative_pct` is stored positive (+15.14, +7.34, +7.80) as a *reduction*. The magnitudes are exact; no number changes.
   - **D58–D60 comparison text** (CSV and Table S12): "(implied by "the highest among the four fixed plans")". That phrase is not in 43f4a56. Proposed: "(implied by Table C.1)". The refreshed quotes for these rows come from Table C.1 and §4.4 l. 1550.
2. **Should the PDF state the numbering?** The PDF never describes the D-numbering, so your sentence is currently in the README only (S8 file description and the `no` column). Revision 3 adds no reference to v8 anywhere reader-facing.
   - (a) README only, as now.
   - (b) Also add your sentence to the S8 text that introduces Table S12. One sentence; the page count is to be checked.
   - Recommendation: **(b)**, since the identifiers are what a reader uses to move between Table S12 and the CSV.
3. **The `v7_no` column.** The CSV carries `v7_no`: 72 earlier D-numbers and 28 "new". The README describes it as "number of the same comparison in the previous version of this table". It is the only remaining reader-facing reference to an earlier version.
   - (a) Keep it, if the reviewers received the supplement version whose numbering it records; it lets them trace their earlier comments.
   - (b) Drop the column from the v9 CSV; the mapping stays in the internal record.
   - Recommendation: (a) if the reviewers saw that version, otherwise (b). Only you know which supplement version the reviewers received.
4. **The Table S16 caption (s9.tex l. 151)** says "as a share of the operating savings without aging where the paper states it so". The same staleness applies, but S9 is Stage 3. Recommendation: fix it in Stage 3, with no change now.
5. **Accept Stage 2** as revision 3, or as revision 4 if you choose to apply 1–3. Recommendation: rule on 1–3, and I return revision 4 for a final look before Stage 3 begins. If you prefer to close Stage 2 now, revision 3 is complete for everything ordered.

## Blocked on the author

Nothing only the author can do. The branch is 4 commits ahead of origin (`7c7fed12`, `4ec7db24`, `7f2c1036`, `20102740`) plus this report's commit. Origin has nothing new, so a plain push is safe:

```bash
git push origin feature/derivative-free-planning
```

## Changed

- `7c7fed12`: the author's decisions; Git state verified (HEAD = origin = merge `606c7e59`, every cited commit an ancestor); Planner design; predictions G1–G6.
- `4ec7db24` (W-v9g writers): revision 3 is an explicit mode. `--v9-draft2-rev 3` exists in `supp6_results.py`, `gen_supplement.py` and `verify_supplement.py`; the default stays 2, so committed commands reproduce literally.
- `7f2c1036`: new results part `supplement_v9_build/parts/results_v9d2r3/` (187/187 checks). The rev-2 part `results_v8/` and the rev-2 draft are untouched.
- `20102740`: draft and evidence.
- This commit: this report, the Worker report and its hash, TASKS.md and REVISION_CONTEXT.md.

**Content changes against revision 2.** The Planner checked these independently by unzipping both archives:
- **Archive:** only `README.md`, `S8_pairwise_comparisons.csv` and `SHA256SUMS.txt` differ.
- **S8 CSV:**
  - `written_in_paper` changed in 43 rows: the 40 ordered rows plus three extensions (below);
  - `operands` changed in D19;
  - new last column `paper_status`: 81 `reported`, 10 `derived`, 9 `supplement_only`;
  - no other cell differs.
- **PDF:** one line differs, p. 26, Table S12 D19: `[(E23 − E14) / I(E23)]` → `[(E14 − E23) / I(E23)]`. The `.aux` is byte-identical to revision 2, so no label moved.
- **README:**
  - your numbering sentence, verbatim, in the S8 file description and the `no` column;
  - the `paper_status` convention.
  - The record's `v9_info` keeps the internal relation to v8.

## Found

**Predictions:**

| | Prediction | Outcome |
|---|---|---|
| G1 | Every number and class of D1–D100 and of all tables equals revision 2 | **Held.** Unchanged in every row: difference, relative_pct, V, ν, \|ΔΠ\|, G, A, other_terms, class (Planner diff) |
| G2 | D19's corrected operands reproduce +19.3087 % from the records; I(E23) ≈ 944.7 k€ | **Held.** F(E14) − F(E23) = 182,404.11 €; I(E23) = 944,672.09 €; 100 × ratio = 19.308722293258146, equal to the stored value (recomputed by the Planner) |
| G3 | D19 is the only operand-sign error | **Held for operands.** 83 of 100 rows are evaluable from the archive's CSVs and all now match in sign and value. The other 17 rest on repriced credits, reweighted costs, scenario-set components or pilot offsets, which are not in the archive. Separately, `relative_pct` of D2, D42 and D43 is stored as a positive reduction (Decision 1) |
| G4 | D23–D26 and D53–D57 become `supplement_only`; the article prints none of 403.1 / 439.6 / 150.4 / 82.9 | **Held.** 0 hits in main.tex at 43f4a56 (Worker; confirmed by Planner grep for 403.1 and 439.6) |
| G5 | The PDF differs from revision 2 only in D19's operand text; 38 pages; numbering unchanged | **Held** |
| G6 | v2–v8, v8 drafts 1–4, v9 draft 1, draft 2 revisions 1 and 2 reproduce byte for byte | **Held.** Revision 3 is deterministic (three identical builds) |

**The `written_in_paper` convention (documented in the README):**
- `reported`: the items exactly as printed in 43f4a56, each found at the row's `where_in_paper` location.
- `derived`: the printed items the value follows from, recomputed within the printed precision:
  - D6, D19, D27;
  - D58–D60;
  - D83, D84;
  - D96, D97.
- `supplement_only`: empty. The value is printed only in the supplement:
  - D23–D26 in Table S13;
  - D53–D57 from Table S9.

The verifier locates all 125 printed items at file:line within their mapped locations.

The Planner checked these against main.tex at 43f4a56:

| Text | Line(s) |
|---|---|
| 944.7 | 1376, 1394, 1477, 2480 |
| 93.1 and 98.9 | 1481 |
| "still offers no discernible economic advantage" | 1550 |
| "none of the four plans recovers" | 2424 |
| "yields a larger net saving than the reference unit" | 2461 |
| 429.7 | 2591 |
| 339.8 | 2573, 2593 |
| "the highest among the four" | absent |

**Extensions beyond the 40 rows.** These rows attributed to the article a value it does not print, and were corrected under your rule:
- D42: "7" → "93.1".
- D90: "60.0; positive" → "60.0".
- D96: "10" → "429.7; 386.3", now derived.

**Verifier.** Revision 3: 37/37 PASS, with 20 negative controls all caught, including:
- reverting the D19 operands;
- marking a supplement-only value as reported;
- an item not printed in main.tex;
- a 1e-6 numeric change;
- reinstating the v8 numbering wording.

The strict same-plan boundary tests, X8a/X8b and the S12 aux check still pass.

**Build:**
- 228/228 generator checks; 0 warnings, 0 undefined references, 0 overfull boxes.
- Canonical cache, `--only-cached`, inventory unchanged.
- Zero solves, pickle loads and model builds.

## Not confirmed

- **17 rows' operands** are not machine-checked from the archive, because their inputs (repriced credits, reweighted costs, scenario-set components, pilot offsets) are not in it. Their values were verified against the records in earlier revisions.
- **Previews:** only p. 26 was inspected visually. Pages 25, 27 and 28 equal revision 2 by text identity.
- **Version-mention search:** it covered the README, the CSVs, the .tex sources and the PDF page text, for "v8", "Supplement v8", "version 8", "v7" and "previous version / this version". It found only `v7_no`.
