# P5.15 S56 — Supplement v9, stage 1: opening and Sections S1–S4 (Planner report, 2026-12-19)

Order: author, 2026-12-19. Manuscript frozen at Overleaf **`43f4a56`** (body = `16f003f`). Baseline commit `b99eb799`; the proposal ZIP was committed alone in `3e328e42`. v8 is the immutable baseline. Zero solves. Nothing published or finalized.

**Draft:** `manuscript_review/supplement_v9_draft1_43f4a56/`

| File | Pages / size | sha256 |
|---|---|---|
| `supplement.pdf` | 38 pages, 10 pt | `1a6a7e32b68c5812aa80d7f08d632cb0694fcd828d4d0eef8b341cac5c6a68bf` |
| `SRP1_supplement_v9_draft1_b9de1544.zip` | 12,493,114 B | `b9de1544393e616f9f15779473d8ada6c95b5ea80675fff95dc766d150a55492` |

Both checksums were verified by the Planner.

## Decisions needed

1. **Accept the three Planner corrections to the proposal?** They are applied in the draft; each is one sentence and reverting any is a one-line change.
   - **C1 (S1).** Keep the author's 13 December ruling: "…derived from the ATTEST project profiles, *scaled to the base level of the case study (1×)*." Without the clause, a reader comparing with the ATTEST repository cannot tell the plotted prices are scaled.
   - **C2 (Table S4 caption).** "Numerical settings *of the evaluations* with expected profiles and with nine joint scenarios." The proposal said "for storage planning", but the nine-scenario runs re-evaluate fixed plans; no search used them (main text l. 1573, 1634–1635).
   - **C3 (S4).** Keep "Symbols follow the nomenclature of the main article." The table still has a Symbol column.
   - Recommendation: accept all three.
2. **Table S4 column header "Scenario set": keep it?** The caption now says "nine joint scenarios". The main text uses both forms; its Table C header reads "Expected profiles / Scenario set" (l. 2474).
   - Recommendation: keep the header and the README wording ("evaluations under the scenario set"), which match the main-text table.
3. **The new opening drops "Price levels are multiples of the base flexibility prices (1×)".** S1 now states the price levels in full.
   - Recommendation: accept the drop.
4. **Optional (later stages):**
   - The opening describes S9 without its 0.75× price-level subsection. Recommendation: settle this in the S9 stage.
   - S3 says the allocation shares "sum to one within each network", while Table S3 prints them in %. Correct as written; "sum to 100%" would match the table. No change recommended unless the author prefers it.

## Blocked on the author

Nothing only the author can do.

## Changed

- `ccaef213` — order, review, corrections C1–C3 and predictions E1–E5 recorded in TASKS.md before the run.
- `96dcc55d` — new version modes, conf-driven; existing modes unchanged and proven by E4:
  - `supp6_inputs.py --v9-draft1`;
  - `gen_supplement.py --v9-draft1-at 43f4a56`;
  - `verify_supplement.py --v9-draft1`: checks W0–W7, plus three negative controls, all caught.
  - The 15 removed lines are the v8-only checks, moved under a configuration switch. They are still present and run for v8: `gen_supplement.py:2007, 2167`.
- `048a7ab5` — parts `manuscript_review/supplement_v9_build/parts/inputs_v7/`:
  - s1–s4.tex are new;
  - its 18 CSVs and 12 figures are byte-identical to inputs_v6.
- `5f4265cf` — the draft directory and `manuscript_review/supplement_v9_draft1_evidence/` (124 files, staged by filename).
- This report's commit:
  - this report;
  - the Worker's report, saved verbatim as `manuscript_review/supplement_v9_draft1_evidence/WORKER_REPORT_W-v9a.md`, outside its inventory;
  - TASKS.md and REVISION_CONTEXT.md.
- Untouched: `manuscript_review/supplement_v8/` (PDF e6598943…, zip 9a1a760b… re-verified), earlier versions and drafts, the records, and the manuscript clone (read only).

## Found

**Assessment of the proposal.** Checked by the Planner against code, the v8 archive and `43f4a56` before implementation.

The four findings stated in the order all hold:

1. **The three ADNs do not share identical loads.**
   - Base active demand differs at 32 of 32 load locations; base reactive demand at 24 of 32.
   - Locations and allocation ratios are common to all three networks; the ratios sum to 1 − 2e-16.
   - Branch 1 is the transformer, rated 200, 100 and 150 MVA. The interface-generator limits are 250, 100 and 250 MW.
   - Not in the text, and needs no change: 16 loads in each of ADNs 7 and 9 have a negative base reactive demand.
2. **Sampling.** The code that generated the archived inputs fits jointly and draws separately:
   - **Fitting:**
     - active and reactive multipliers together, per load and season;
     - flexible demand and its two limits together, on all four seasons pooled (the season loop does not filter its data);
     - RES per technology and season;
     - prices with standard scaling, network data with min–max scaling.
   - **Drawing:**
     - every load, generator and quantity draws with its own derived seed (`network.py:1427–1476`);
     - energy and flexibility prices are drawn separately and paired by index (`shared_resources_planning.py:9901–9935`);
     - each network has its own seed (l. 9695, 9739).
   - **Provenance:** the Worker compared the sampling functions at all nine generating commits of the archived inputs with HEAD. All are identical (`sampling_provenance_diff.txt`).
3. **Table S4:** four columns. The comparison is between the two rightmost ones.
4. **Expected profiles:** equal to the means of the three equiprobable scenarios, independently recomputed by the Planner from the v8 archive:
   - 4,848 groups (24 market + 72 TN RES + 4,608 ADN demand and flexibility + 144 ADN RES), 116,352 hourly values;
   - largest |deviation| 4.263e-14, in the S1 flexibility price, 2030 Spring h07 (€/MWh); 2.8e-17 to 1.1e-16 in the other files;
   - probabilities 1/3.

The S4 statements check against the manuscript:
- 10-cycle classification during screening: l. 2151.
- 300 cycles for confirming evaluations: l. 2152, and all 73 S7 rows.
- Physical acceptance checks not applied to nine-scenario evaluations: App. A.5 is the correct reference (l. 2252).
- 9 = 3 × 3 joint scenarios: l. 528, 1151–1152.

The S3 flexibility sentences agree with main text l. 1159–1160.

**Predictions against outcomes:**

| Prediction | Outcome |
|---|---|
| E1 — every CSV and figure, and s5–s9.tex, identical to v8 | **Held.** 32 CSVs, 21 figures; s5–s9.tex checked byte for byte by the Planner. |
| E2 — archive differs only in README.md and SHA256SUMS.txt | **Held.** 34 members equal to v8's. |
| E3 — expected-profile check over 116,352 values | **Held.** Numbers in item 4 above. |
| E4 — v2–v8 and v8 drafts 1–4 reproduce | **Held.** Zips byte-identical; PDFs of v6–v8 and drafts identical; their verifiers pass. |
| E5 — numbering unchanged, clean compile | **Held.** Below. |

The README diff is three changes:
- the section titles for S1–S4;
- `S3_adn_loads.csv`: ids, buses and ratios are identical in the three ADNs; base loads are given per ADN "because they are not identical";
- `S3_ieee33_tn_connection.csv`: the interface-generator limits "are not the rating of the interface transformer (branch 1)".

E5 details:
- 47 labels keep their v8 numbers: S1–S9, Tables S1–S17, Figures S1–S21. Page numbers shift by one or so, which matters nowhere because the main text cites numbers.
- 0 undefined references, 0 warnings, 0 overfull boxes; 38 pages (v8: 39).
- Every supplement citation in `43f4a56` resolves.
- Two builds give identical PDF and zip sha256.

**Wording.** Generated s1–s4.tex and the opening equal proposal + C1–C3 exactly. The Planner diffed them against the extracted proposal: only the C1, C2 and C3 lines differ.

**Pages viewed by the Planner:** 1 (opening, contents), 5 (S3) and 15 (S4). All are correct.

## Not confirmed

- **Table S12 "Where in the paper" locators** (S8, still at v8, written for `b5e6550`). Every locator still exists at `43f4a56`, but whether each points at matching content was not checked. It belongs to the S5–S8 stage, together with the S9 introduction's old §4.2 title (reported 2026-12-13).
- **The inputs parts v2–v6 were not regenerated from production data**, deliberately; it would re-read the case data. Their committed hashes are unchanged, and every assembled version reproduces from them.
- **Pages viewed:** the Planner viewed pages 1, 5 and 15; the Worker viewed pages 1, 2, 4–6 and 15. The other pages rest on the clean compile.
