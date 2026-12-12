# P5.15 S56: material for the restructured Results section (zero solves)

Planner, 2026-12-12. Author's request of 2026-12-12 (Overleaf `c47475d`), Parts A–D.

- **Part A** (confirmations): answered from records.
- **Part B** (figures B1, B2, table B3): produced from the stored hourly records of the settled 1× evaluations. No re-evaluation was needed.
- **Part C**: not launched. It needs the author's go-ahead (Decision 1).
- **Part D**: no action.

No production code, record, table, supplement or manuscript file was changed. Both Workers ran under `SolveProfileGuard(permitted=())` with 0 solves, 0 pickle loads and 0 model builds.

**Conventions.**
- Price labels are the new ones: 0.5× = record 1.0, 0.75× = 1.5, 1× = 2.0, 1.5× = 3.0.
- Objective convention (i): F = I + gross − TV, in € of total discounted planning cost at 2 %. Settlement is excluded.
- Net saving = F(0) − F(x).

## Decisions needed

1. **Part C: run the two aging variants of the selected plan?**

   **Cost.**
   - Two expected-profile evaluations, run in parallel. The comparable records ran 2.33 h and 2.35 h wall time (the reference unit's two aging arms, run as a pair). The selected plan's own 1× evaluation took 2.01 h.
   - Before launch, Worker preparation of about half a day: a frozen spec as a variant of the degradation-ladder spec, recorded predictions, and a preflight.
   - The existing evaluator `p515_s56_degr_ladder_eval.py` takes the selected plan as further `--arm`s against the same x0 (`142a0289`), so no new evaluator is needed.

   **The comparison is not like for like through the terminal credit.** The credit (`shared_energy_storage_data.py:958–999`; xlsx "Terminal Salvage" sheet of `241b04a8`) is:

   TV = d_T · c_E · (remaining-life fraction) · E_rated · (SoH_T − 0.7)/(1 − 0.7)

   with recovery fraction 1 and recycling floor 0. So it is linear in the terminal SoH.
   - The selected plan is installed in 2030 and has 1/3 of its calendar life left in 2040. Its terminal SoH is 0.7743, so 24.8 % of the usable band is credited (TV 51,071.49 €).
   - **With no aging**, SoH_T = 1 and the credit becomes 206,259.63 €, an increase of 155,188.14 €. This is arithmetic on the formula: every other factor is a parameter.
   - **With cycling aging only**, the credit lies between the two.
   - The credit increase alone is of the same size as today's whole net saving (182.4 k€).
   - The reference unit had no such effect. It is installed in 2025 and has 0 remaining life in 2040, so its TV is 0 in all three aging cases (D1d table).

   Other differences:
   - Operation is re-optimised.
   - With no aging, the 10–90 % window applies to the full 4 MWh, not to 3.51 / 3.10 MWh.
   - The ESS-agent objective carries the credit, so operation responds to it.
   - x0 is unaffected.

   **Options.**
   - **(a)** Run both and report the operating saving (gross difference, split into DN flexibility and TN generation) separately from the credit, i.e. net saving with and without the credit. The aging effect on operation then reads cleanly, and the credit effect is visible as such.
   - **(b)** Do not run. State that the aging comparison is for the reference unit only, whose credit is zero.

   **Recommendation: (a)**, about 2.5 h of machine time, with the credit shown as its own row. If the timeline is tight, (b) loses nothing that is already claimed.
2. **B1 layout.** The figure exists both as four per-season files and as one full-width summer/winter file. **Recommendation:** use the summer/winter file in the paper and keep the four season files for the supplement.
3. **B2 shows only a part of the mechanism.** Of the 845.4 k€ of avoided DN flexibility cost, ADN 5 accounts for 322.8 k€, ADN 7 for 217.8 k€ and ADN 9 for 304.8 k€. The unit discharges 2.4–6.4 MWh per day, but ADN 5 procures only 0.4–1.9 MWh per day less in 2035.
   - Options:
     - **(a)** Keep B2 at ADN 5 and say in the caption that ADN 5 holds 38 % of the avoided flexibility cost.
     - **(b)** Redraw B2 as the sum over the three ADNs, with the same zero-solve script, about 1 h of Worker time.
   - **Recommendation: (b)**, keeping ADN 5 as a supplement panel. The unit sits at the TN node and displaces flexibility in all three networks.
4. **Wording of "base prices = 2 × ATTEST" (item A4).** The records verify 2 × the case's own price arrays, in every coefficient. Those arrays are not the raw ATTEST numbers: they are scenario draws generated from the workbook base profiles (which the paper attributes to ATTEST), grown at 1.02^(y−2025). Proposed sentence: "The base prices (1×) are twice the flexibility prices of the case data, which are scenario draws generated from the ATTEST base profiles [ref]." No sentence in main.tex `c47475d` states the factor 2 (searched case-insensitively for twice/doubl/2× /two times).

## Blocked on the author

- **Part C go-ahead (Decision 1).** Nothing will be launched without it.
- **Push**: everything from `843df78e` up to and including this commit.

## Changed

| commit | content |
|---|---|
| this commit | `p515_s56_results_facts.py` (sha256 3eb3f534…), `data/SRP1/Results/P515S56/ms_results_facts_v1/` (`facts.json` e6265369…: 244 facts, 142/142 checks), `p515_s56_ms_figures_v2.py` (sha256 6957efeb…), `data/SRP1/Results/P515S56/ms_figures_v2/` (10 PDFs, 4 CSVs, `ms_figures_v2_data.json` 90caf7a8…, `CAPTIONS.md`, manifests; 28/28 checks), this report, TASKS.md |

- `CAPTIONS.md` records the script by sha256 and the run HEAD `a389bdf4`. The script's commit is this commit. `CAPTIONS.md` was not edited afterwards, because its hash is in both manifests.
- Configuration: none changed. No new spec, and no runs.

## Found: Part A

Sources and key paths for every value are in `ms_results_facts_v1/facts.json`. The Planner independently re-read A1b, A8, B3 and the search terminations from the source JSON.

**A1 Rounded and derived figures: all confirmed.**
- **F(0), expected profile.**
  - 0.5×: 665,242,478.81 € (`phase1x_ev_v1` launch 7 `cad9c4b0`).
  - 1×: 812,007,610.45 € (`pilot_ev_v1` `142a0289`).
  - 1.5×: 875,787,430.06 € (`ladder_3x_v1` `d0d1e73d`).
  - Displayed: **665.2 / 812.0 / 875.8 M€**.
- **Benchmark** (`P515S53/w116_benchmark_nrf/report_v3/report_v3.json`):
  - coordinated: 653,873,702.19 € (**653.9 M€**);
  - independent DSO dispatch: 744,770,310.59 € (**744.8 M€**);
  - passive DN operation: 895,049,918.47 € (**895.0 M€**);
  - increases: 90,896,608.40 € (**90.9 M€**) and 241,176,216.28 € (**241.2 M€**), equal to the report's own decomposition;
  - as shares of coordinated: 13.9 % and 36.9 %.
- **Net saving over I:** 182,404.11 / 944,672.09 = 0.1931, i.e. **19 %**.
- **Conventions (ii)–(v):**
  - The range is **234.5 to 390.1 k€**. The lower end is (iv), exact: 234,464.53 € (`tv_repricing_v1`). The upper end is (v), re-optimised: 390,132.16 € (= T5 `reopt.v_remaining_life_plus_converter`).
  - The fixed-dispatch range of (ii) is **284.5 to 388.7 k€** (284,547.09 / 388,663.74 €, `tv_repricing_v2`), and it lies inside that range.
- **1.5× over 1×:** 408,424.98 / 182,404.11 = **2.24** ("more than doubles" holds).

**A2 Stochastic (scenario-set) components of the selected plan at 1× (`sp2x_v1`)**

| component | value | displayed |
|---|---|---|
| avoided DN flexibility cost | 782,567.75 € | 782.6 k€ |
| avoided TN generation cost | 280,633.87 € | 280.6 k€ |
| terminal credit | 44,428.71 € | 44.4 k€ |
| net saving | 162,979.62 € | 163.0 k€ |

- **Investment cost:** bitwise identical in the expected-profile record, the stochastic record and tables v5. Both are 944,672.09 €.
- **The rounded components give 162.9, not 163.0.** Unrounded, DN + TN + credit − I = 162,958.25 €. The residual of 21.37 € is the avoided slack-penalty term, matched to 3.5e-8 €. Load curtailment, the RES-curtailment penalty and ESS usage are 0 in both plans.
- **Suggested footnote:** "components do not add exactly because of rounding and a 21 € numerical penalty term".
- **Expected-profile model:** 845,364.86 + 230,627.25 + 51,071.49 − 944,672.09 = 182,391.51 €. The 12.60 € residual is the same slack-penalty term; the net saving is 182,404.11 €.

**A3 How the benchmark formulation differs from Section 2.** For the paper, without reference to the original submission: the benchmark uses the same network models, interface variables, flexibility-cost term (`model_construction_helpers.py:2132–2150`) and settlement-excluded operating cost. It differs in five ways:
1. **One scenario.** One realisation (SRP1 draw 0) is used, so the per-scenario deviation terms of Section 2 vanish.
2. **Prices.** It runs at the data-based (0.5×) prices.
3. **No storage.** There is no storage, no investment and no terminal credit.
4. **Coupling and depth.**
   - The coordinated row is the ADMM-coordinated solution at cycle 181, settled under its own rule.
   - The two static arrangements are not coordinated. The DSO models are solved without ADMM terms:
     - passive: no flexibility, interface settlement weight 0;
     - independent dispatch: price-taker, settlement weight 1.
   - Each static arm's cost is the minimum over three starts.
5. **Import condition.** The static arrangements carry a no-reverse-flow condition. The coordinated row does not: it has 4 reverse-flow interface-hours at node 7, in 2025. The same row with the condition (W184) costs 20.46 k€ more. That is what main.tex l. 1241 refers to, and it is consistent with the record.

Suggested sentence: "The benchmark uses the network and cost model of Section 2 for a single scenario realization at the data-based prices (0.5×) without storage, so that the scenario-deviation and investment terms vanish; the two non-coordinated arrangements solve the DN problems without coordination, under a no-reverse-flow condition at the interfaces."

**A4 Base prices.** Confirmed in the records:
- In all 70 records at 1×, every DSO flexibility price coefficient is bitwise 2 × the original. That covers active and reactive downward flexibility, nodes 5/7/9 × 2025/2030/2035 × 4 seasons, and every scenario in the stochastic records (497,664 coefficients). This holds both before the run and at termination.
- The mechanism is `p515_s44_campaign_harness.apply_flex_price_multiplier` (l. 5178, scaling at l. 5226). TN arrays are untouched.
- For wording, see Decision 4.
- ATTEST provenance is not recorded in the data: the workbook has no source field, and `data/SRP1/MarketData` has no README. It appears only in the manuscript, the bibliography and the supplement generator.

**A5 Staged pilot plan** (`pilot_ev_v1/pilot_spec_92547279.json`, entry 2): four installations, given as converter MVA / energy MWh added.

| node | year | added | cumulative |
|---|---|---|---|
| 5 | 2030 | 0.5 MVA / 1 MWh | 0.5 MVA / 1 MWh |
| 7 | 2025 | 0.25 MVA / 1 MWh | 0.25 MVA / 1 MWh |
| 7 | 2030 | 0.25 MVA / 0.5 MWh | 0.5 MVA / 1.5 MWh |
| 9 | 2035 | 0.25 MVA / 0.5 MWh | 0.25 MVA / 0.5 MWh |

- I = 862,548.70 €.
- F at 1×: 811,973,592.57 €, which is 148,386.23 € above the selected plan.
- Sentence: "a staged plan with 0.5 MVA/1 MWh at node 5 in 2030, 0.25 MVA/1 MWh at node 7 in 2025 extended by 0.25 MVA/0.5 MWh in 2030, and 0.25 MVA/0.5 MWh at node 9 in 2035".

**A6 Search record by price level** (`ms_accounting_v1`, phase reports)

| | 1× | 0.5× |
|---|---|---|
| evaluations (exit-depth / settled) | 59 (21 / 38, incl. 7 pilot) | 31 (23 / 8) |
| distinct plans | 52 | 24 |
| runs | 15 | 8 |
| computing time (launch wall) | 30.3 h | 9.3 h |
| polls | 3 complete polls: around n7_y2025_p0.25_e1 (22/22; it stopped at 6/22 in phase v2 for review and was completed in v3), around n5_y2030_p1_e4 as a candidate (10/10), and the search poll around n5 (10/10, all from cache) | 1 complete poll around x0 (18/18, all from cache) |
| accepted moves | 0 | 0 (no plan qualified as a starting candidate) |
| stopping reason | `complete_poll_no_accepted_candidate`; final plan n5_y2030_p1_e4 | `complete_poll_no_accepted_candidate`; x0; then a 5-evaluation confirmation (`confirmation_complete`) |

- **Appendix B.2 totals confirmed:** 110 evaluations, 30 runs, 106.645 h, plus 4 evaluations / 2 runs / 4.409 h.
- The two searches account for 90 evaluations / 23 runs / 39.7 h. The other 20 evaluations / 7 runs / 67.0 h are the price ladders, the no-credit runs, the degradation ladder and the stochastic arm; the stochastic arm alone is 57.0 h. So "106.6 h" is not search time. This is the scoping point already open under the B.2 decision.

**A7 0.75× (record 1.5):** F(0) = 749,409,557.75 € (**749,409.6 k€**). ΔF vs x0:

| plan | ΔF vs x0 | k€ |
|---|---|---|
| reference unit n7_y2025_p0.25_e1 | +36,642.29 € | +36.6 |
| n5_y2030_p1_e4 | +49,617.94 € | +49.6 |
| n5_y2030_p1.25_e4 | +61,496.31 € | +61.5 |
| n9_y2030_p1_e4 | +60,900.45 € | +60.9 |

- All four are bitwise equal to tables v5.
- **Supplement v7:** Table S9 (Section S7), rows E9–E13, and Table S12 (Section S8), rows D25, D28, D29 and D32. Both still use the old label "1.5×"; the relabelling is queued in v8.

**A8 Benchmark curtailment, passive DN operation:**
- **983.0 GWh** (983,036.82 MWh): TSO 781.8, DSO 201.3.
- Same method and start rule as the pair: the positive part of `mwh_day_weighted`, at each arm's lowest-cost start (passive: perturbed; price-taker: warm). The method reproduces 808.3 GWh (price-taker) and 0.7 GWh (coordinated).
- The other two passive starts give 983.1 GWh, as in supplement v7 S5.
- The curtailment rows are phase-A runs and the costs are phase C. This applies equally to all three values.

## Found: Part B (`data/SRP1/Results/P515S56/ms_figures_v2/`)

**Records used.**
- Selected plan: settled 1× evaluation `241b04a8` (F 811,825,206.34, I 944,672.09, TV 51,071.49; 300 cycles; 0 local failures).
- No storage: `142a0289` (F 812,007,610.45).
- Same instance, verified on case, lattice, scenario checksum and cohort formulation.

**B1, unit operation.**
- Files: `fig_b1_unit_operation_{Spring,Summer,Autumn,Winter}.pdf` and `fig_b1_unit_operation_summer_winter.pdf`.
- Layout: stored energy on top in the style of `fig_soc_seasonal_*`; net power below as hourly steps (positive = charging).
- Dashed lines at 10/90 % of the available energy: E_av = 3.513 MWh in 2030 and 3.097 MWh in 2035.
- Checks:
  - TSO, DSO-5 and ESS-agent copies agree within 6e-4 MWh. This is the ADMM consensus residual at K = 300; the tolerance was re-declared from the 1 MWh unit's 1e-4.
  - Worst limit excursion: 1.6e-5 MWh.
  - Daily closure at 50 % within 1e-5 MWh.
  - The sign convention was verified against the ESS-agent capture.

**B2, displaced flexibility, ADN 5, 2035.**
- Files: `fig_b2_displaced_flexibility_*.pdf`.
- Layout: procured downward active flexibility with and without the unit, and the difference below.
- Daily displaced energy: Spring 1.13, Summer 0.68, Autumn 0.41, Winter 1.91 MWh; hourly peaks about 1.04 MW.
- Reactive flexibility is not material: no downward reactive flexibility is procured.
- **Approximation in the hourly series.** The xlsx stores the net Pc_flex only, so downward flexibility = max(−Pc_flex, 0). Two checks bound the error:
  - |Pc_flex| matches the record's up + down total within 0.0015 MWh per day;
  - the priced hourly sum reproduces the record's flexibility cost within 0.21 € per day.
- See Decision 3.

**B3, where the savings arise** (k€ discounted; avoided = x0 − plan; block weight = years × days / 1.02^(y−2025))

| avoided DN flexibility | Spring | Summer | Autumn | Winter | total |
|---|---|---|---|---|---|
| 2025–2029 | 2.7 | −0.0 | 0.0 | 0.0 | 2.6 |
| 2030–2034 | 48.6 | 143.2 | 164.4 | 46.8 | 403.1 |
| 2035–2039 | 91.9 | 122.4 | 58.8 | 166.5 | 439.6 |
| total | 143.1 | 265.7 | 223.3 | 213.3 | **845.4** |

| avoided TN generation | Spring | Summer | Autumn | Winter | total |
|---|---|---|---|---|---|
| 2025–2029 | −2.7 | 0.0 | −0.0 | 0.0 | −2.7 |
| 2030–2034 | 123.5 | −8.1 | 10.4 | 24.5 | 150.4 |
| 2035–2039 | 51.2 | −3.2 | 71.1 | −36.2 | 82.9 |
| total | 172.1 | −11.3 | 81.5 | −11.7 | **230.6** |

**Totals, to the cent.**
- 845,364.86 € and 230,627.25 € equal tables v4 T4 (EV dflex and dgen). The Planner recomputed both independently from `component_levels_terminal.json`.
- By network, avoided DN flexibility is DN 5 322.8, DN 7 217.8 and DN 9 304.8 k€.

**Unit per period** (same fields and formula as the reference-unit table, T3):

| period | EFC/day | available-energy fraction (end) | SoH (end) |
|---|---|---|---|
| 2030–2034 | 1.0676 | 0.8782 | 0.8782 |
| 2035–2039 | 0.9888 | 0.7743 | 0.7743 |

**How to present B3 (Planner).** The cells decompose a resolved total. They are not individually resolved differences.
- **2025–29 row.** It is not zero, although neither plan has storage then: +2.7 k€ DN 7 flexibility against −2.7 k€ TN generation in 2025 Spring. This is re-dispatch between two separate ADMM runs and nets to −0.0 k€.
- **Negative TN cells.** Some TN cells are negative, e.g. 2035–39 Winter −36.2 k€: the unit's charging raises TN generation in those seasons.
- **Recommendation:**
  - print the period totals;
  - give the season split in Appendix C or the supplement, with the caption "cells sum to the totals; individual cells are not separately resolved (R = 10 k€)";
  - fold 2025–29 into a footnote: "re-dispatch differences between the two runs before the unit is installed, −0.0 k€ net".

**Captions** are proposed in `ms_figures_v2/CAPTIONS.md`.

## Found: number audit

**New values.**
- All Part A values are in `facts.json` with source, sha256, key path and formula; 142/142 checks.
- All Part B values are in `ms_figures_v2_data.json`; 28/28 checks.

**Values the request quoted.** Every one is confirmed at the displayed precision, with two qualifications:
- the stochastic components sum to 162.9, not 163.0 (A2);
- "2 × ATTEST" needs the wording of Decision 4.

**New values not in tables v4/v5:**
- passive curtailment 983.0 GWh;
- staged plan I 862,548.70;
- the per-level search figures;
- the B3 cells and per-period unit quantities;
- the B2 daily displaced energies;
- the Part C credit bound, 206,259.63 €, which is computed, not run.

**Typo in main.tex l. 1124:** "flexibility-price profiles are were obtained".

## Not confirmed

- **The ATTEST source itself.** It was not opened. "2×" is verified against the case workbook that the paper attributes to ATTEST.
- **That each stochastic-record price array equals its supplement S1 scenario row.** That route rests on the supplement generator, which was not re-run.
- **The exact downward flexibility per hour in B2.** It is reconstructed from the net quantity, with the ambiguity bounded at ≤ 0.0015 MWh per day (B2 above). `multiscenario_terminal.json` holds daily totals only.
- **Printed font sizes of B1/B2.** They were not measured with `fig_printed_fonts.py` against the Overleaf layout.
- **Part C credit under cycling aging only.** It is not computed, because the terminal SoH needs the run.
- **Part C run time.** The figure is projected from three comparable records, not measured for these variants.
