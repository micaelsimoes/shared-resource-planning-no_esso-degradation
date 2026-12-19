# P5.15 S56 — Supplement v9, stage 2: Sections S5–S8 (Planner report, 2026-12-19)

Order: author, 2026-12-19 (stage 1 accepted; proposal `JES_S5-S8_proposal.zip`, committed alone in `0ef01783`, sha256 e34a0fb2…).
Manuscript frozen at Overleaf **`43f4a56`**. Baseline: Supplement v8 (immutable) and v9 draft 1 (stage 1, accepted).

**Draft:** `manuscript_review/supplement_v9_draft2_43f4a56/`

| File | Pages / size | sha256 |
|---|---|---|
| `supplement.pdf` | 38 pages, 10 pt | `605402008bbec484123f066636bc1b3f737f9af095183c231662444f0ffecf18` |
| `SRP1_supplement_v9_draft2_9017fb56.zip` | 12,498,485 B | `9017fb5602b8dea41b024723bd2f221c160cfa62cfdd12b14a5e680649519d46` |
| `supplement_v9_draft2_43f4a56_record.json` | — | `75ac44f069ebba4f468499dcffa509468efd9e49770dd2bdaa1ee701f51ed3d2` |

The Planner re-checked both checksums. Evidence: `manuscript_review/supplement_v9_draft2_evidence/` (107 files, `SHA256_INVENTORY.txt`, Worker report `WORKER_REPORT_W-v9f.md`).

## Decisions needed

1. **Accept the Planner's corrections C4–C8 to the editorial proposal?** They are applied in the draft. Each is one sentence or one token, and the verifier shows the proposal plus C4–C8 leaves 0 residual (X5).
   - **C4 (S5):** drop `\texttt{…}` around the CSV file name. The pinned Tectonic cache has no monospace font (lmmono10); the alternative would change the toolchain.
   - **C5 (S5):** "The three starts for independent dispatch have the same displayed cost." The proposal said "two warm starts", but all three starts are equal.
   - **C6 (S5):** "13.9 %" instead of "13.901 %", the precision of the D-rows.
   - **C7 (S5):** the proposal calls the weights "discounted block weights". They are the operating-cost weights $w_{y,d}=Y_yD_d(1+r)^{-(y-y_0)}$ of the manuscript (l. 283, l. 1712; code `_get_admm_block_weight`): 455 = 5 × 91 for winter 2025, undiscounted; 373.258 = 455/1.02¹⁰ for summer 2035. The text gives the formula, and the CSV column is `operating_cost_weight`.
   - **C8 (S8):** "…remain unresolved, as do larger differences that fail an applicable check." The proposal's sentence on failing checks contradicted the classifier.
   - Recommendation: accept all five.
2. **Accept the new wording for the comparison numbering?** The README, the S8 file description and the provenance said the D-rows are "in order of first appearance in the paper". At 43f4a56 that is false in 14 places. They now say "numbered as in Supplement v8 (D1, D2, …); the order follows v8, not the order of first appearance in the revised article."
   - Alternative: renumber D1–D100 by first appearance. That changes every identifier and breaks continuity with v8, so I do not recommend it.
   - Recommendation: accept the wording.
3. **Refresh the 40 `written_in_paper` cells whose text no longer matches 43f4a56?** They were left as in v8, as instructed.
   - The rows: D1, D16, D19–D21, D23–D27, D43, D45–D47, D49–D60, D65, D66, D72–D77, D80, D83–D86, D97.
   - The trace ([evidence](manuscript_review/supplement_v9_draft2_evidence/w_v9e_traces2_written_in_paper_and_order.txt)) shows three kinds:
     - **Wording.** Most are phrases from the v8-era text that the revision rewrote ("positive net saving", "raise total planning cost", "the highest among the four fixed plans").
     - **Numbers not found at the mapped location.** At least D19 "19", D27 "38", D43 "8" and D65 "388.7".
     - **Supplement locations.** D23–D26 and D53–D57 point into the supplement, so a check against main.tex flags them by construction.
   - The values and classes are unaffected. Only the quoted text is stale.
   - Options:
     - **(a)** Leave the cells as they are and add one README sentence: `written_in_paper` records the text v8 was checked against (manuscript b5e6550). Cost: a few minutes, no field change.
     - **(b)** Refresh the cells to the 43f4a56 text as a further authorized exception to field preservation. The verifier would check that every item appears at its mapped location (excluding supplement locations). This is a bounded Worker task of about 1–2 h, zero solves, and produces draft 2 revision 3.
     - **(c)** Leave as is.
   - Recommendation: **(b)**. The CSV ships with the revised article, and a column named "written in paper" that quotes text the paper no longer contains is visible to a reviewer. If you prefer to close Stage 2 now, (a) is the minimum, and (b) can go into Stage 3.
4. **Accept draft 2 as Stage 2?** Recommendation: accept once you have ruled on 1–3. If you choose 3(b), I return revision 3 for approval before any push.

## Blocked on the author

- **Push, after approval, without rebasing.** The local branch is 8 commits ahead of origin and 1 behind: origin has `01188742`, the Stage 3 proposal ZIP, which adds one file only. This repository has `pull.rebase = true`, so a plain `git pull` would rebase the eight Stage 2 commits and change the hashes this report, TASKS.md and the drafts' records cite. Integrate with a merge instead:

```bash
git pull --no-rebase origin feature/derivative-free-planning
```

```bash
git push origin feature/derivative-free-planning
```

  Alternatively, authorize me to run the merge here. A merge is a git operation beyond committing, so I have not done it.

## Changed

All commits are local and none is pushed.

- `be2ec25f`: stage-2 order, Planner pre-review and predictions F1–F6, recorded before any run.
- `9542264f` (W-v9b): `--v9-draft2` modes in `supp6_results.py`, `gen_supplement.py` and `verify_supplement.py`, with the proposal map. Scratch draft only.
- `23a44b48`: W-v9b and W-v9c reviewed; your rulings on the S12 map and D71; Planner corrections C4–C8; Stage 3 pre-review.
- `7e9d72c2`: W-v9c audit of the 100 S12 locations at 43f4a56, in `manuscript_review/supplement_v9_s12_location_audit_43f4a56/`.
- `93b00e14`: W-v9e review (it stopped correctly on a compile issue, below) and your strict-boundary ruling.
- `499f5984` (W-v9e/W-v9f writers):
  - draft-2 revision 2;
  - new `v9_step_class`;
  - `p515_v9_same_plan_boundary_test.py`;
  - map `supplement_v9_build/s12_location_map_draft2_final.csv` (sha 0747faa5…).
- `5da4f451`: results part `supplement_v9_build/parts/results_v8/` (182/182 checks). No committed report cited this path before the rebuild.
- `324fc6ec`: the draft and the evidence.
- This commit: the Worker report saved verbatim, this report, TASKS.md and REVISION_CONTEXT.md.

**Content changes versus v8.** The Planner checked these independently by unzipping v8 (`9a1a760b`) and draft 2:
- **The archive differs only in** `README.md`, `S8_pairwise_comparisons.csv` and `SHA256SUMS.txt`, plus the new `S5_centralized_cost_check.csv`. Every other CSV and all 21 figures are byte-identical.
- **S8 CSV: 58 cells differ, all authorized:**
  - `where_in_paper`: 50 cells (D1 D2 D3 D5 D7 D8 D12 D13 D15 D16 D18 D20–D26 D30 D33 D37 D42–D66 D69–D71 D93), following your location rulings;
  - D71 `other_terms`: signs now coordinated − centralized, as in Table B.1, at full precision, with max |·| 0.12454068881925195 unchanged;
  - D71 `written_in_paper`: 0.12 → "-0.125; never exceeded 0.13";
  - `note` of D2, D42, D43, D44, D96 and D97: the strict rule.
- **Text:**
  - S5–S8 follow the proposal plus C4–C8.
  - S9 has one sentence changed (p. 37): "resolved when |Δ| ≥ R + 3 k€" → "|Δ| > R + 3 k€".
  - S1–S4 and `supplement.tex` are identical to draft 1.
- **Table S12:**
  - The last column, "Related result", follows the audited map with your rulings.
  - References into the supplement are live `\ref`s, written `{\let\bfseries\relax\ref{…}}`. Plain `Table~\ref{…}` failed the first compile pass, because an unresolved reference prints a bold "??" at 7 pt and that font is not in the pinned cache.
  - In the PDF they read "Table S13" and "(Table S9)" in normal weight (preview p. 26).
  - The CSV carries the same text in the tilde style used everywhere else: `Table~S13; Tables~6, C.2` and `Supporting data (Table~S9)`.
- **Strict same-plan boundary (your ruling), v9 reporting only:**
  - `v9_step_class` resolves iff |Δ| > R + 3 k€, V ≤ R/4 and the limits are met. Exactly 13,000 € stays unresolved, matching the inclusive margin of A.5 (l. 2243).
  - All 12 same-plan comparisons in v9 are classified with it: D2, D42, D43, D44, D96, D97 and the six Table S16 pairs.
  - `v8_step_class` is unchanged; the Planner diffed its body between 93b00e14 and HEAD. It is commented as the historical v8 rule (≥).
  - The rule text is now strict everywhere v9 states it: the README, the provenance formulas (`formulas/class_step`, the S8 and S16 class texts) and the record.
- **Authorized exceptions to v8 field preservation** (documented here, in the record's `v9_info` and in the verifier's declared-cell list):
  - the D71 `other_terms` sign convention;
  - the D71 `written_in_paper` text;
  - the notes of D2, D42, D43, D44, D96 and D97;
  - the 50 `where_in_paper` cells.
  v8 and all earlier releases are unchanged.

## Found

**Predictions recorded in `be2ec25f`, against the outcome:**

| | Prediction | Outcome |
|---|---|---|
| F1 | Every numeric field, identifier, operand and class of S5–S8 equals v8; only location text, section and caption text change, plus the new S5 CSV | **Held**, except the authorized cells listed above (verifier X1–X2; Planner cell diff) |
| F2 | `prepare.py` reproduces its six rows; Table B.1 24/24; D69 16.709, D70 114.740, D71 0.125 | **Held**: 16.709244713187218, 114.74030991643667, 0.12454068881925195 |
| F3 | 22 screening rows per price; 110 = 44 + 63 + 3; 73 = 66 + 7; 0.5×: 19 worse / 3 unresolved; 1×: 16 candidates / 6 unresolved; B.1 neighbours 15 / 3 | **Held**. 44 screening evaluations = 23 at 0.5× + 21 at 1×; two of the 46 table rows are stopping-rule views of settled pilot evaluations |
| F4 | 4 unresolved and 4 indistinguishable at full precision; no recorded \|ΔF\| equals 13 k€ or 7 k€, so the boundary convention changes no class | **Held**. Unresolved: D21 12,789.24, D82 −10,027.43, D85 −10,347.03, D86 −9,519.56. Indistinguishable: D20 2,668.08, D58 1,188.90, D87/D88 3,495.54 |
| F5 | Draft 1, v2–v8 and v8 drafts 1–4 reproduce byte for byte | **Held**, and W-v9b's revision 1 too (zip and PDF) |
| F6 | Numbering unchanged (S1–S9, Tables S1–S17, Figures S1–S21); 0 undefined or overfull; S12 rows ≤ 3 lines | **Held**. 38 pages; no label changed page against draft 1; S12 has 69 rows of 2 lines, 27 of 3 and 4 of 1 |

**Your six verification points:**
1. **Centralized AC-OPF comparison (S5):** sign, units and weights verified.
   - Sign: coordinated − centralized, as in Table B.1.
   - Units: € per day, from `central_check_results.json`.
   - The costs are generation plus flexibility, excluding the slack penalty (about −2.69 € per day in each season).
   - Weights as under C7.
2. **Counts:** verified as under F3.
3. **Classification wording versus the implementation.**
   - Reporting margin: unresolved iff ||ΔF| − R| ≤ 3 k€. It is inclusive and takes precedence (`band_class`).
   - Improvement iff ΔF ≤ −R; worse iff ΔF ≥ R; otherwise indistinguishable.
   - The frozen-rule downgrade applies only to improvement or worse.
   - Same-plan comparisons use the strict rule above.
   - All classes are preserved: no class changed among D1–D100 or the Table S16 pairs (verifier X9, writer check `v9d2r2_same_plan_strict_no_class_change`).
4. **Boundary tests** (`p515_v9_same_plan_boundary_test.py`, using the production functions, ± symmetric):

   | \|Δ\| (€) | V (€) | limits | v9 rule | historical v8 rule |
   |---|---|---|---|---|
   | 13,000 | 100 | met | unresolved | resolved (recorded v8 behaviour) |
   | 13,000.01 | 100 | met | resolved | resolved |
   | 12,999.99 | 100 | met | unresolved | unresolved |
   | 7,000 | 100 | met | unresolved | unresolved |
   | 6,999.99 | 100 | met | indistinguishable | indistinguishable |
   | 14,000 | 2,500.01 | met | unresolved | unresolved |
   | 14,000 | 100 | not met | unresolved | unresolved |

   `band_class` and the D44 path give the same classes. No recorded difference lies within 0.5 k€ of 13 k€. The smallest same-plan difference, 738.05 €, is a Table S16 pair classed indistinguishable.
5. **Table S12 locations:** all 100 were audited against 43f4a56 (W-v9c): 89 correct, 5 correct but incomplete, 6 wrong, all corrected per your rulings. The Planner spot-checked D10, D13, D18, D23–D26 and D61 at their lines.
6. **Preservation:** every number, figure, identifier and all numbering are preserved, apart from the authorized cells above.

**Verifier.** `verify_supplement.py --v9-draft2` on the committed draft: 28/28 PASS. It includes 15 negative controls, all caught, among them:
- a synthetic row at exactly 13,000;
- D96 set to 13,000;
- a reverted D44 note;
- an S12 `\ref` pointed at the wrong table;
- the S9 sentence reverted to ≥.

**Build:**
- 227/227 generator checks; 0 LaTeX warnings, 0 undefined references, 0 overfull boxes.
- Canonical Tectonic cache, `--only-cached`; its inventory of 376 files is unchanged.
- Three builds give identical zip and PDF.
- Zero solves, zero pickle loads, zero model builds (guards 0/0/0/0).

**Previews:** `manuscript_review/supplement_v9_draft2_evidence/previews/`, pages 18–28 (S5–S8, including Table S12) and 37 (the S9 sentence). The Planner inspected p. 26: 10 pt, rows of 3 lines or fewer, normal-weight supplement references, no overflow.

## Not confirmed

- **The quoted text of the 40 `written_in_paper` cells** is not checked against 43f4a56 row by row; only the trace's "not found at the mapped location" test was run. Values and classes are verified (F1, X1–X4); the quoted words are not. See Decision 3.
- **The bold "??" failure was not reproduced in the full build** after the form-B change. The canonical build passed on its first launch, and an isolated S12 build with unresolved references compiled.
- **W-v9e's written report is not preserved as a file.** It came back as a message. Its rulings and figures are recorded in TASKS.md (`93b00e14`), and its traces are copied into the draft-2 evidence. Its scratch build `/private/tmp/claude-501/s/455958068561/scratchpad/w_v9e/` is not in git.
- **`499f5984` combines W-v9e's and W-v9f's script changes.** No separate diff of each exists; the W-v9f part is itemized in the Worker report.

## Next

- Stage 3 (S9, 2×2 seasonal grids, the opening's 0.75× sentence, hourly ADN 7 and TN generation data) stays **held** until you accept Stage 2, as ordered.
- Two items already found in the Stage 3 pre-review will be raised then:
  - the proposed SoH caption drops 0.774 / 0.893 / 1.000 and the no-credit figures 131.8 / 229.5 / 323.3 k€, contrary to your ruling of 2026-12-12;
  - the absolute conventional-generation profiles are to be verified from the archived workbooks.
