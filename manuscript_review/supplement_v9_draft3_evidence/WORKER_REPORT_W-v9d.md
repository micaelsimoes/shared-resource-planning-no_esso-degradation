# Worker Report — W-v9d (Supplement v9, stage 3)

(Returned by the Worker in its final message; saved verbatim by the Planner, 2026-12-19.)

## Blocked on Planner

Nothing blocks the work. Stage 3 is built, verified and committed in three commits. Nothing was pushed. I did not touch TASKS.md. Five points need a Planner decision or check:

1. **S3-C2 caption (applied from the later ruling).** My brief predates the author's refinement recorded in TASKS 68d34c8a, but the refinement was in the tree when I built, so I applied it instead of waiting for a follow-up. Please check the wording of the Figure S21 caption:
   > "SoH at installation and at the end of each subsequent planning period, with the terminal credit included (E23, E72 and E71). The dash-dotted line marks the minimum admissible SoH of 0.70. At the end of the second planning period, the SoH is 0.774, 0.893 and 1.000 for cycling and calendar aging, cycling aging only and no aging, respectively. The net savings without terminal credit, 131.8, 229.5 and 323.3 k€, come from different evaluations (E54 and E73, re-optimized without the credit, and E71 with the constant credit subtracted). Table S15 compares the settings in detail."
2. **Layout deviation S3-L1 (needs acceptance).** I removed one `\clearpage` from the proposal: the one between the first grid and "Impact on Flexibility Procurement". At 10 pt neither grid (about 530 pt high) fits on a page with its introducing text. With the `\clearpage`, the grids land on pages 30 and 32 with a nearly empty text page between them. Without it, the grids sit on consecutive pages 30 and 31. The alternative is to keep the proposal's `\clearpage` and accept non-consecutive grids.
3. **"(Section 4.2 of the article)" after "approximately 1 MW" (wording, reported only).** The S9 sentence reads "the unit discharges at approximately 1 MW during both 07:00–08:00 and 20:00–21:00 (Section 4.2 of the article)". The article (main.tex l. 1416) says only "similar discharge levels" and shows the level in its figure. Its "approximately 1 MW" refers to the ADN 7 imports. The value itself is correct: −0.9985 MW in period 8 and −0.9990 MW in period 21 in the dataset. Read strictly, the parenthetical credits the article with a number it prints only graphically. I left the proposal text unchanged.
4. **Capacity versus energy wording (reported only).** In the S9 text, "50 % of the available capacity" and "Dashed lines mark 10 % and 90 % of available capacity" disagree with the unchanged figure legend "10 % and 90 % of available energy". This is the proposal's wording and I did not change it.
5. **Stray untracked file from W-v9h, untouched.** The rev-4 boundary test wrote its JSON to `/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation/supplement_v9_draft2r4_evidence/boundary_test/boundary_test.json`, which is at the repository root, not under manuscript_review/. It is dated 14:30, two minutes before e6512a5c. It is untracked and is not in the committed rev-4 evidence (only its logs are). I did not move it or delete it.

## Task received
W-v9d: implement Stage 3 of Supplement v9 and commit it without pushing. Stage 3 covers:
- Section S9 from JES_S9_proposal.zip (6cc52da0), with corrections S3-C1, S3-C2 and S3-C3;
- the added 0.75× sentence in the opening;
- two hourly datasets;
- the two 2 × 2 grids;
- new modes `--v9-draft3` and `--v9-draft3-at 43f4a56`;
- verification, negative controls, determinism, reproductions, the boundary test and an unchanged cache;
- zero solves.

## Files inspected
CLAUDE.md, CLAUDE.local.md, TASKS.md (stage 3 section and 68d34c8a), the stage-2 completion report, WORKER_REPORT_W-v9h.md, the rev-4 draft/record/aux/zip and evidence tools, the proposal members, main.tex at 43f4a56 (read-only, via git show), model_construction_helpers.py:191, definitions.py:90, ms_figures_v5 (interaction CSV and attribution budget), and the two evaluation workbooks (openpyxl, read-only).

## Files modified / created
- `/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation/manuscript_review/supp6_results.py` — added `--v9-draft3` and `main_v9_draft3`.
- `/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation/manuscript_review/gen_supplement.py` — added `--v9-draft3-at`, `V_ASSEMBLY['9-draft3']`, and gated checks `csv_against_record` / `tex_against_record` that run only when the configuration carries them. The only deletions are the two old `--results-part` help lines, which were reworded.
- `/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation/manuscript_review/verify_supplement.py` — added `--v9-draft3` with checks Y0–Y10 and 7 negative controls.
- New results part: `/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation/manuscript_review/supplement_v9_build/parts/results_v9d3/`
- New draft: `/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation/manuscript_review/supplement_v9_draft3_43f4a56/`
- New evidence: `/Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation/manuscript_review/supplement_v9_draft3_evidence/` — contains SHA256_INVENTORY.txt (122 lines) and commands.txt, which records the exact commands in run order.

## Changes made (Changed)

**Commits** (by filename, nothing pushed; HEAD was 68d34c8a at start):
- `ab3d4667` — the three writers.
- `c0831cbc` — part results_v9d3 (44/44 checks) and its supp6 logs.
- `4c6946b7` — draft 3 and evidence (158 files).

**Artifacts:**

| Artifact | sha256 / value |
|---|---|
| Zip `SRP1_supplement_v9_draft3_072b4cae.zip` (12,512,629 bytes) | 072b4caeede838fdb467a2ffb63017cec40d550ac259fd69ab798ee2fdc807b8 |
| PDF (34 pages; rev 4 had 38) | 03bccbee2e7745c760667cf3181093e8c85322c4696033399d28949484fc9712 |
| Record `supplement_v9_draft3_43f4a56_record.json` | 7d8096443b15082e1177eb4cdefc79e9b6492a8f48a2de6c3b144ba2bab34979 |

- The record names its predecessor: draft 2 rev 4 at commit e6512a5c (zip 13bf937b, PDF 33459c21, record 9ff2ff41).
- `v9_info` carries the stage-3 order, the Planner corrections, the s9 edits, the dropped-facts table, the table captions, the datasets and the layout note.

**s9.tex** equals the proposal's s9.tex plus exactly three edits. The verifier checks each anchor occurs exactly once.
- **S3-C1:** after "…using the criteria of Section S8." the rev-4 sentence is added: "A comparison of the same plan under two settings is resolved when |Δ| > R + 3 k€, V ≤ R/4 and the evaluation limits are met." I checked that s8.tex states no numeric same-plan threshold.
- **S3-C2:** the refined caption quoted above.
- **S3-L1:** one `\clearpage` removed.
- The five table bodies and labels equal rev 4. The captions of Tables S13–S17 are the proposal's, including the Table S16 caption deferred from stage 2. The 21 figure assets equal rev 4 byte for byte.

**Opening:** supplement.tex equals rev 4's with the opening paragraph replaced by the proposal's opening-paragraph.tex. The only addition is "It also compares four fixed investment plans at $0.75\times$ the base flexibility prices."

**README:** equals rev 4's except for:
- the S9 title "Operation and Economic Performance of the Selected Plan" in 16 places (it was "Selected plan: operation, savings and aging");
- two Files rows;
- two file blocks.

The proposal's data notes were folded into the file descriptions and column definitions. They contain no reference to earlier versions and nothing is attributed to the article.

## Found

**Predictions:**

| Prediction | Outcome |
|---|---|
| S1: every number and class equals rev 4 | **Held.** Only README.md and SHA256SUMS.txt differ, and the two CSVs are added; the other 33 entries are byte-identical, including every CSV. The S9 table bodies equal rev 4 with captions masked. |
| S2: interaction CSV byte-identical (5eba7918); TN CSV has 24 periods, period 8 Δ = −0.649 MW, period 21 generators 1, 2, 3 at the lower limit in both | **Held.** The interaction CSV equals ms_figures_v5 and the proposal member. In the TN CSV, period 8 Δ = −0.6486 MW and period 21 has flags 1,2,3 / 1,2,3. |
| S3: workbooks ac4e3b53 / 1897bdb7; with − without = Δ within 1e-8 | **Held.** Workbook hashes match. Maximum \|(with − without) − Δ\| = 1.24e-14 MW. Δ recomputed from the workbooks equals the CSV exactly. |
| S4: check_s9.py assertions pass | **Held.** rc 0 both relative and `--absolute`; stderr empty. |
| S5: numbering unchanged | **Held.** 47 .aux labels at the same numbers; record map equals rev 4 (9 sections, 17 tables, 21 figures). 13 labels changed page; all are S9 floats (list below). |
| S6: S13–S16 on one page, S17–S20 on the next | **Held.** Pages 30 and 31. |
| S7: D46, D75, D76, D77 all worse | **Held.** All four "worse" with positive Δ: 49.6, 36.6, 61.5, 60.9 k€. D1 is "improvement" at −182.4 k€. |
| S8: all historical releases reproduce byte for byte | **Held** (detail below). |

**S8 reproduction detail:**
- **Zips:** v2–v7 (v6 and v7 share the same zip), v8, v8 drafts 1–4 and v9 draft 1 regenerated identically.
- **Draft 2 revs 2–4:** both the zips and the PDFs are identical.
- **PDFs:** the v6, v7, v8, v8 draft 1–4 and v9 draft 1 PDFs are identical. Draft 2 rev 1 (lmtt scratch cache) reproduces W-v9b's 6b4aa150 zip and its PDF.
- **Results parts:** the rev 2, 3 and 4 parts reproduce 31/31 files.
- **Expected non-byte differences, the same as in the rev-4 evidence:** the record JSON leaves for path, git head, canonical and generator sha (draft 4 has the same 8 leaves as before), and the Tectonic "Rerunning TeX because …" note.
- **Verifiers:** v9 draft 1, v8 final, and draft 2 revs 1, 2 and 3 all PASS. The rev 4 verifier, re-run on the committed rev 4, PASS: 25/25 stage-2 controls caught, and its two side tables are byte-identical to the committed ones.

**Every proposal claim checked:**
- "Section 4.2 of the article": 4.2 at 43f4a56 is "Shared ESS Investment and Operational Benefits" (lines 1358–1434) and holds fig:res_adn7_interaction and fig:res_unit_operation. The former titles "Shared ESS Investment Plan" and "Flexibility Prices and Selected Plan" are absent from every .tex, the README, the CSVs and the PDF text.
- Ordinal of fig:res_adn7_interaction: **Figure 3** by static float order of main.tex. Method: an offline compile of the article failed (elsarticle.cls, then docstrip.tex, not cached; logs in article_ordinal/). The ordinal is used nowhere in the supplement.
- "All four fixed plans cost more": D46/D75/D76/D77, as above.
- "The investment search was not repeated at 0.75×": consistent with S6, which screens only at 0.5× and 1×.
- −49.6 = −D46/1000 and 182.4 = E23 net saving with credit (= −D1).
- 65.6 % = (192.0 + 155.2) / 529.5 = 65.555 %. The Planner's "529.6" in TASKS is a typo: Table S15 prints 529.5 (529,548.18 €).
- 61.8 % = (217,805.5 + 304,778.4) / 845,364.9.
- Daily displaced energy: 1.8707 / 2.5108 / 0.9684 / 5.4524 MWh, printed as 1.87 / 2.51 / 0.97 / 5.45.
- Other values:
  - 0.65 MW from period-8 Δ;
  - 1.01 / 1.00 MW from period-21 d_import and d_down;
  - 0.06 MWh as the 2025 maximum (0.0584);
  - 3.51 / 3.10 MWh;
  - 1076.0, 845.4, 230.6, 192.0 and 155.2 k€;
  - the SoH values 0.774 / 0.893 / 1.000 equal E23 / E72 / E71 exactly;
  - 131.8 / 229.5 / 323.3 come from E54 / E73 / (E71 with − credit).
- 25 prose values were checked against archive sources. No undeclared number token remains in the S9 prose.
- S8 terminology: "resolved" and "criteria of Section S8", with the S3-C1 sentence added.

**S3-C3 (dropped facts), 15 rows, recorded in provenance and record (`dropped_caption_facts`).** Every fact the shortened captions drop is either stated in the S9 text or visible in the unchanged figure, so **nothing was restored**:

| Figures | Dropped fact | Where it is now |
|---|---|---|
| S13–S16 | panel layout | axis labels |
| S13–S16 | charging sign | text: "Positive power denotes charging" |
| S13–S16 | selected unit | section opening |
| S13–S16 | representative day 2030/2035 | caption, legend and text |
| S13–S16 | 10/90 % lines | text and legend |
| S13–S16 | 3.51/3.10 MWh | text |
| S17–S20 | flexibility in MW | axis label |
| S17–S20 | three ADNs summed | text |
| S17–S20 | hourly, with and without the unit | legend |
| S17–S20 | displaced sign | text and axis label |
| S17–S20 | hourly differences not resolved | text |
| S17–S20 | daily values | captions |
| S21 | selected unit | introducing paragraph |
| S21 | three settings | legend |
| S21 | SoH and no-credit values | caption (S3-C2) |

**Absolute generation (`check_s9.py --absolute`):**
- Its output (sha256 353b2899, CRLF) equals the archive's TN CSV (fc7d0207, LF) after CRLF→LF.
- The proposal's TN copy (881f5ee3) is the relative six-column form. It equals check_s9's relative output and the archive's first six columns.
- At the lower limit each generator sits at −0.001 MW, because the bound is Pmin − EQUALITY_TOLERANCE = 0 − 1e-5 p.u. × 100 MVA. All three together total −0.003003 MW. The README states this.

**Pagination:**
- p29: S9 heading and the text of the first two subsections; the page is about half empty.
- p30: grid S13–S16.
- p31: grid S17–S20.
- p32: "Distribution of Operating Savings" with Tables S13 and S14; the lower half is empty.
- p33: degradation text with Tables S15 and S16.
- p34: Figure S21, the 0.75× subsection and Table S17.

S9 previously spanned pages 29–38. Labels whose page changed (rev 4 → draft 3):

| Label | Rev 4 page | Draft 3 page |
|---|---|---|
| S13 | 29 | 30 |
| S15 | 31 | 30 |
| S16 | 32 | 30 |
| S17 | 33 | 31 |
| S18 | 34 | 31 |
| S19 | 35 | 31 |
| S20 | 36 | 31 |
| Table S13 | 34 | 32 |
| Table S14 | 35 | 32 |
| Table S15 | 37 | 33 |
| Table S16 | 37 | 33 |
| Table S17 | 37 | 34 |
| Figure S21 | 38 | 34 |

Figure S14 and the S9 section label did not move.

**Previews (110 dpi, scale 1.5278; pages 1 and 29–34 in evidence/previews/):**
- On both grid pages, axis labels, tick labels and legends are readable at print size.
- The four captions in each grid sit under their own panels.
- Tables S13–S17 and the SoH figure are clean.
- The opening sentence is visible on page 1.
- PDF text: pages 1–28 differ from rev 4 only by the opening sentence and the table-of-contents S9 title. No version mention and no former 4.2 title appears anywhere.

**Deviations:**
- S3-L1.
- The TN CSV uses LF, where check_s9 writes CRLF; every archive CSV uses LF.
- S3-C2 was applied from the 68d34c8a ruling.
- S3-C3 restored nothing.
- The ordinal was taken from static float order.
- The 529.6 typo.
- The "approximately 1 MW (Section 4.2)" parenthetical.

## Commands / experiments run
See evidence/commands.txt. All runs were attached, with both streams logged; every stderr was empty except the expected failed article compile.
- `supp6_results.py --v9-draft3`: 44/44.
- `gen_supplement.py --v9-draft3-at 43f4a56`: 238 checks, 0 failed, 0 warnings, 0 overfull, 0 undefined.
- `verify_supplement.py --v9-draft3`: PASS, 0 failures.
- Determinism: a scratch rebuild of part and draft is byte-identical (zip, PDF, aux, s9.tex, supplement.tex).
- Reproduction script: 25 jobs, all rc 0.
- Boundary test: PASS; its output body equals rev 4's.

## Validation
- **New negative controls (7), all caught:**
  - same-plan sentence removed;
  - 0.893 removed from the SoH caption;
  - interaction CSV altered by one byte;
  - TN Δ for period 8 altered by 1e-6 MW;
  - Figure S20 moved to the next page by an .aux edit;
  - "0.75" removed from the opening;
  - (additional) a data-note fact dropped from the README.
- The 25 stage-2 controls were caught again by the rev-4 verifier.
- Guards: 0 solves, 0 execs, 0 pickle loads in every run.
- Canonical Tectonic cache: 376 files; the before, after and final inventories are identical to each other and to rev 4's canonical_cache_final.
- The Overleaf clone is unchanged (43f4a56, only the pre-existing .DS_Store). main.tex was not modified.
- Stage 3.5 was not incorporated.

## Unexpected findings
- Running `verify_supplement.py --v9-draft2 --v9-draft2-rev 4` with a non-existent `--out-dir` fails with FileNotFoundError: it writes its side tables before creating the directory. This is pre-existing behaviour, not fixed. The failed attempt's logs are kept in rev4_reverify/.
- The stray rev-4 boundary_test.json at the repository root (Blocked item 5).

## Remaining issues
Blocked items 1–4 await the Planner's review. Pushing remains with the author, after approval.

## Not confirmed
- The figure ordinal from an actual article compile: elsarticle.cls and docstrip.tex are not in the Tectonic cache. Only the static float order was checked.
- I did not cross-check the interaction CSV's absolute ADN 7 import and flexibility columns against the workbooks. It was verified by bytes (ms_figures_v5, proposal), by d = with − without, against the attribution budget, and against S9_unit_operation.csv for the ESS power.
- The claim "the investment search was not repeated at 0.75×" was checked only against S6's screening tables (0.5× and 1×), not against every launch directory.
