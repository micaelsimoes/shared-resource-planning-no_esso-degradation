# Worker Report: P5.15 S56 W-v8a, supplement v8 DRAFT at Overleaf 0094530 (zero solves)

**Location column status:** provisional — Overleaf 0094530, map not yet confirmed. The record JSON states the same:
`location_column_status: "provisional — Overleaf 0094530, map not yet confirmed"`.

## Blocked on Planner

None of these items blocks the draft. Each one is a place where I followed the record (or the tex), and the Planner,
author or Expert should confirm it.

1. **S1 wording: what are the "input data"?**
   - The checklist says "the base-level (1x) prices are the case-study input data".
   - The records say otherwise. The base level applies multiplier 2.0 to the flexibility arrays of the case-study files
     (`phase_spec_600bbceb.json`, `/harness/by_depth/{settled,exit}/entry_options/flex_price_multiplier` = 2.0, and
     the base-level record `/flex_price_multiplier` = 2.0). The file arrays are therefore the 0.5x level.
   - **What I did:** I kept the record-faithful form. s1.tex reads: "the profiles generated from the data correspond to
     the 0.5× level, and the base prices are these profiles multiplied by 2". `S1_market_base_profiles.csv` stays at the
     file values; its column description says so.
   - **Options:**
     - (a) keep this form;
     - (b) the Expert rewords. If the wording follows the checklist, it must still not contradict the base-profile CSV.
   - **Recommendation:** (a), with the Expert confirming the wording.
2. **S5 no longer names its formulation.**
   - v7 said the benchmark was evaluated "with the formulation of the original submission". That phrase is banned.
   - The S5 text and the README now say: "As in the paper, … single realization … at 0.5× (half the base flexibility
     prices)".
   - The paper says the benchmark "uses the network and cost model of Section 2". **I did not verify that claim.** If the
     benchmark's formulation differs from Section 2 in any respect, the paper's sentence needs an Expert ruling. I did not
     reword it to state equivalence.
3. **Where the Part C material sits.**
   - The three Part C evaluations are rows **E71–E73** of S7. The completion evaluations are **E67–E70**.
   - Their comparisons are S8 rows. S9 presents both (Tables S15/S16, Fig. S21).
   - The paper's Appendix B cites only S6/S7/S8, which is why they are in S7/S8. Please confirm.
4. **Eight v7 rows are dropped from Table S12.**
   - Rows B7, B1c, B8, B4c, F7.1, F7.2, G6 and G7 (v7 D10, D11, D12, D14, D23, D24, D50, D51).
   - Their statements are absent at 0094530; each is checked absent by its v7 anchor.
   - **Options:** (a) drop them (done); (b) keep them, marked "not in the paper".
5. **Table S12 layout.** At most three lines per row is **infeasible**.
   - **Where column:** row D1 needs 5.25 cm for three lines. From 3.10 cm, D1 is the only row above three lines (5 lines).
     I kept the v7 width of 3.10 cm.
   - **Class column:** I set 2.29 cm, so that "(indistinguishable)" (65.04 pt at `\scriptsize`) is not hyphenated. At
     v7's 2.07 cm the word fits only when hyphenated: 6.14 pt overfull with `\hyphenpenalty=10000`. This is my reading of
     v7's rule "no word wider than the column".
   - **Side margin:** I applied the v7 rule (the largest margin that holds the table): **1.31 cm** (v7: 1.49 cm).
   - **Result:** maximum **5 lines (D1)**; 30 rows at 3 lines, 66 at 2, 3 at 1.
   - **Options:**
     - (a) accept;
     - (b) Where at 3.90 cm: D1 drops to 4 lines, at margins of about 0.9 cm;
     - (c) a more compact location format. Dropping "4.2, " before "Table~5" still needs 5.0 cm for D1 in three lines.
6. **Location entry format.** Inside an appendix table the entry is now "Table~C.1", not "App.~C, Table~C.1". The table
   number already names the appendix. Main-text tables keep "4.2, Table~5" as in v7.
7. **Class names and "resolved".**
   - The S12 classes read "not significant (indistinguishable)" or "not significant (unresolved)".
   - "resolved" is used only for same-plan comparisons: |Δ| ≥ R + 3 k€, V ≤ R/4, limits met. It is defined in the S8
     introduction.
8. **Map and tex disagree on 8 rows.** I followed the tex (evidence: `s12_location_changes.csv`).
   - **D44 (v7 D2), D61 (v7 D1):** Abstract and Highlights no longer carry the value.
   - **D48 (v7 D3):** the Abstract no longer carries it.
   - **D58–D60 (v7 D34–D36):** old Table 5 maps to C.1, but the values are now located only in the 4.4 / App. C text.
     Table C.1 shows net savings, not these differences.
   - **D83, D84 (v7 D53, D54):** old Table 8 maps to C.2, but the values are now in the App. C text only.
9. **Fig. B2 captions.** The revised caption covers four days. I split it per season: each caption states that day's
   displaced energy, and the noise-scale sentence moved into the S9 text. B1 and B2 are four separate figures each,
   because the generator allows one `\includegraphics` per figure.
10. **Rewording of non-price "twice" / "three times".** The term ban also catches these. I changed:
    - "twice the largest difference" to "two times the largest difference" (A2 rule text);
    - "three times the larger settling range" to "the larger range multiplied by three" (S8 text and the S8 CSV note).
11. **S9's sign sentence** is the second sentence of its first paragraph, after the scope sentence. In S6, S7 and S8 it
    opens the section.

## Changed

**Commits** (branch `feature/derivative-free-planning`; staged by filename; not pushed):

| commit | content |
|---|---|
| `36e33473` | writers and generator: `supp6_inputs.py --v8-base-level`, `supp6_results.py --v8-at 0094530`, `gen_supplement.py --v8-draft` (`V_ASSEMBLY[8]`), `verify_supplement.py --v8-draft` (D0–D6) |
| `20b50f1c` | `manuscript_review/supplement_v8_prereq/`: v2–v7 reproduction, verify v2–v5, parts reproduction |
| `7535268a` | `supplement_v6_build/parts/inputs_v3` (88/88 checks) and `parts/results_v4` (1485/1485 checks; compile test 0 errors, 0 overfull) |
| `84afb29e` | `manuscript_review/supplement_v8_draft_0094530/` and `manuscript_review/supplement_v8_evidence/` |
| (this commit) | this report |

**Draft** (`manuscript_review/supplement_v8_draft_0094530/`):
- `supplement.pdf`: **39 pages**, sha256 `3bf285a8e4739389d14976c3d342199c326d6a2113dd4a98636307c2429cb65c`.
- Data zip `SRP1_supplement_v8_draft_c05ebdab.zip`: sha256
  `c05ebdab9c57c91a9a2a8a5d02cb2703c7921a900f8f1ad01f98e485b6ec22c1`, 34 entries (32 CSV, README.md, SHA256SUMS.txt).
- Also: `supplement.tex`, s1–s9.tex, figures/ (12 + 9), logs/, `supplement_v8_draft_0094530_record.json` (216/216
  checks), `SHA256_INVENTORY.txt`, `gen_launch.log`.
- No file exceeds 50 MB (largest: the zip, 12.5 MB).

**Code changes.** Every new path is behind a flag, so the default and v6/v7 paths are unchanged (fact 1).
- `supp6_inputs.py`: the S1 flexibility rows and Fig. S2 at multiplier × instance arrays, using production
  `p515_s44_campaign_harness._scaled_cost_flex`; a `price_level` column.
- `supp6_results.py`:
  - relabelling and wording;
  - the sign sentence;
  - S6 renamed CSVs and columns;
  - S7 rows E67–E73, with the priced interface mismatch column (scenario Π n.c.);
  - S8 additions, drops and provisional numbered locations;
  - S9;
  - S12 layout for 0094530;
  - `--numbered-locations-at` no longer accepts 0094530.
- `gen_supplement.py`: `main_v6` is generalised through `V_ASSEMBLY` keys that default to the v6/v7 values.
- `verify_supplement.py`: a new `--v8-draft` mode. Versions 2–5 are untouched.

## Found

**Fact 1: v2–v7 regenerate byte for byte** (`supplement_v8_prereq/regen_cmp.txt`).
- The zips of v2–v7 are identical to the committed ones (`864a5779…`, `e6f5ce6a…`, `d175ea0e…`, `d2fa2172…`, and
  `5982b57c…` for both v6 and v7).
- For v6 and v7, every tex file, the PDF, aux, TeX log, figures and Tectonic stderr are identical.
- The records differ only in 7 run-specific fields: canonical, out_dir, git_head, generator sha, stdout hash,
  clone_head (now 90030c1) and def-name count (6742).
- The v6 Tectonic stdout differs in one line, the rerun note. Tectonic names "supplement.aux" here, where v6 recorded
  "supplement.out"; two further scratch runs gave "supplement.toc" and "supplement.aux". Neither the PDF nor the log
  changes.
- `verify_supplement.py` on v2–v5: PASS, 0 failures, controls 21/21/22/25 all caught.
- The parts reproduce with the committed writers. results_v2 and results_v3 match in all 12 files. inputs_v2 matches in
  35/36 files; its provenance.json differs only in git_head, script sha and the clone working-tree main.tex hash.

**Fact 2: compile and checks.**
- Draft compile: 0 errors, 0 warnings, 0 undefined references, 0 multiply-defined labels, 0 overfull boxes, 0 underfull
  boxes, no rerun requested.
- Generator: 216/216 checks.
- `verify_supplement.py --v8-draft`: **PASS**, 13/13 (`supplement_v8_evidence/verify_v8_draft/`):
  - D0 identity;
  - D1 parts = zip;
  - D2 Fig. S2 level;
  - D3 v7 numbers unchanged;
  - D4 trace and price levels;
  - D5 terms;
  - negative controls;
  - D6 new content;
  - guards.
- Determinism rebuild: every file is identical except the Tectonic stdout notes and three record fields
  (`supplement_v8_evidence/determinism/det_cmp.txt`).

**Fact 3: terminology.** 0 hits in supplement.tex, s1–s9.tex and README.md, from both the generator and the verifier.
No identifier was exempted; the exempt list is empty. The data zip's CSV contents also have 0 hits.
- Positive control on v7's TeX:

  | term | hits in v7 |
  |---|---|
  | data-based | **15** (s1 3, s5 2, s6 6, s7 1, s8 2, supplement.tex 1) |
  | price-taker | 13 |
  | original submission | 2 |
  | old level labels | 74 |

- Negative control: planted terms are caught.

**Fact 4: number trace.** Verifier D4 traced every changed or added number. Every source file is re-hashed (122 files);
each direct key is re-read and equals the cell, and each F(x) − F(y) is recomputed from S7.

| CSV | direct | eval_dir (hashed) | derived (sources hashed) | rows (recomputed) | identifier |
|---|---|---|---|---|---|
| S7 E67–E73 | 44 | 57 | 1 | — | — |
| S8 new rows | 16 | — | 51 | 8 | 28 (record_price_multiplier) |
| S9, 8 CSVs | 2,696 | — | 4 | — | — |

- `price_level` = record_price_multiplier / 2.0 on all 219 rows.
- v7 numbers are unchanged:
  - S6: 2 × 23 rows, 0 differing cells;
  - S7 E1–E66: 0 numeric differences; 6 text cells gain an "(selected plan)" / "(reference unit)" table name;
  - S8: 72 carried rows, 0 differences.
- Fixed during the task, at the writer: four new S8 rows lost their value provenance in the CSV provenance (F4.2r,
  F11.tv125, H1.dn5share, H1.dn79share), and the D37 sign formula was missing.

**Fact 5: zero solves.** Each run had its blocking guards armed, and each was verified at exactly 0, with pickle 0/0:
- inputs: own, gen_supplement and expected_profiles guards;
- results: check `zero_solves`;
- generator: 0 solves and 0 launches in every run;
- verifier: its own guard and the W180a guard.

**Fact 6: location status.** It is in the record (`/location_column_status`), the verifier checks it (D0), and the
Table S12 caption ends "The locations in the paper are provisional."

**Spot value.** The expected flexibility price at 2025 Spring h00 is 48.899… at the instance level and 97.798… at 1x
(**48.90 → 97.80**). The check passes in the inputs and in verifier D2; all 48 flexibility rows equal exactly 2.0 × v7.

**Relabelled items** (level = record multiplier / 2):
- the front matter;
- the s1 text and Fig. S2 caption ("…at the base level (1×), 2025");
- S5 (0.5×, "independent DSO dispatch", "passive DN operation");
- S6: tables `tab:supp-screening-half-base` (0.5×) and `-base` (1×); CSVs `S6_screening_half_base_prices.csv` and
  `S6_screening_base_prices.csv`; `largest_step_exit_eur`; ε̄ = the largest one-cycle step;
- Tables S9 and S12, at all 219 CSV rows with a price level;
- S7 text: 63 + 3 + 44 = 110 evaluations, consistent with §4.5;
- README.

**Table S12 locations at 0094530** (`s12_location_changes.csv`):
- 100 rows: 72 carried, 28 new, 8 dropped.
- 60 carried rows changed their location. The 8 map/tex disagreements are listed in Blocked item 8.
- E6 at 1x:
  - D20, 1.25 − 1 MVA at node 5: +2.67 k€, V 1,386 → **not significant (indistinguishable)**;
  - D21, n9 − selected: +12.79 k€, V 513 → **not significant (unresolved)**.
  The table no longer calls these numerically equivalent.

**S9 contents** (sources: PARTC `degr_ladder_n5_eval.json` `80412e35…`, `ms_figures_v2/v3/v4`, tables v4/v5):

- **Figures:**
  - B1 for four seasons (Figs S13–S16): available energy 3.51 / 3.10 MWh;
  - B2 total for four seasons (Figs S17–S20): every 2035 daily total is more than 10 × the 2025 maximum of 0.06 MWh;
  - SoH (Fig. S21): 0.774 / 0.893 / 1.000; its caption quotes the no-credit net savings 131.8 / 229.5 / 323.3 k€.
- **Table B3, by period and season (Table S13):**

  | component | 2030–34 | 2035–39 | total |
  |---|---|---|---|
  | DN | 403.1 | 439.6 | 845.4 |
  | TN | 150.4 | 82.9 | 230.6 |

- **Table B3, by network (Table S14):**

  | | DN5 | DN7 | DN9 |
  |---|---|---|---|
  | k€ | 322.8 | 217.8 | 304.8 |
  | share | 38 % | — | — (DN7 + DN9: 62 %) |

  The B3 note is present.
- **Part C (Table S15):**

  | | no aging (E71) | cycling only (E72) | cycling + calendar (E23) |
  |---|---|---|---|
  | operating saving, k€ | 1,268.0 | 1,174.9 | 1,076.0 |
  | DN / TN, k€ | 975.3 / 292.6 | 902.4 / 272.5 | 845.4 / 230.6 |
  | terminal credit, k€ | 206.3 | 132.6 | 51.1 |
  | net saving, k€ | 529.5 | 362.8 | 182.4 |
  | no-credit net saving, k€ | 323.3 | 229.5 (E73) | 131.8 (E54) |
  | EFC/day (2030–34) | 1.34 | 1.13 | 1.07 |
  | V against no storage, € | 505.4 | 455.8 | 469.4 |

- **Pairs (Table S16):**
  - A−B 93.1 k€ (7.3 %, V 934);
  - B−baseline 98.9 k€ (7.8 %, V 797);
  - A−baseline 192.0 k€ (15.1 %, V 948);
  - no-credit A−C 93.8 k€ and C−notv 97.6 k€: both resolved;
  - B − C (same setting, credit vs no credit) 0.74 k€: not significant.
- **0.75× rows (Table S17):** net savings −49.6 / −61.5 / −60.9 / −36.6 k€, at S12 rows D46 / D76 / D77 / D75.
- **CSVs:** 8 CSVs, every column described in the README.

**S12 line measurement** (`supplement_v8_evidence/s12_width_margin_sweep.json`, `s12_measure_draft.json`,
`s12_rows_draft.csv`):
- control read-back OK;
- minimum widths for at most three lines: Comparison 7.48, V 1.91, Class 1.90 (2.29 without hyphenation), Where
  **5.25 cm**;
- table 522.854 pt, text width 522.962 pt at 1.31 cm (1.32 cm overflows by 0.46 pt);
- S8 spans 4 pages;
- maximum **5 lines (D1)**.

## Not confirmed

- **Visual check of the PDF.** I could not render it: the Read tool needs `pdftoppm`, which is not installed. Layout
  correctness rests on the log only (0 overfull, 0 underfull boxes, 0 warnings).
- **The paper's §4.5 "2.4 h" for Part C.** I did not find it in `ms_accounting_v2`. Only the 110 / 30 / 106.6 h and the
  completion 4 evaluations / 4.4 h were checked.
- **The paper's claim that the benchmark uses the Section 2 model** (Blocked item 2). Not checked.
- **Figures B1, B2 and SoH.** They are copied record PDFs (hash-recorded), not redrawn. Their data CSVs are traced, but
  I did not check them pixel against data.
- **The map's equation and figure renumbering.** I did not use it; S12 has no equation or figure locations. Section and
  table numbering derived from the tex equals the map (check `num_sections@0094530` / `num_tables@0094530`).
- **The clone HEAD** is 90030c1, an ancestor of 0094530. Every read used `git show 0094530:…`. I did not check whether
  a later Overleaf commit exists.
