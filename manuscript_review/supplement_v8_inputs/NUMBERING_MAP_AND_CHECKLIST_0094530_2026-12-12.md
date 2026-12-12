# Numbering map and supplement checklist for the final build (Expert, 2026-12-12) — content verbatim (tab-separated tables reformatted as Markdown)

Received by the author 2026-12-12 and recorded by the Planner as the input of the supplement v8 build.
Author's covering instruction (verbatim): "Numbering map and supplement checklist attached. The map is provisional: it is
valid for Overleaf 0094530 and will be confirmed against the final manuscript commit. Please prepare the build (Figure S2
at the 1x level, the relabelling, the new material) but do not finalize the "Where in the paper" column until that
confirmation arrives."

---

For the Planner. Old numbering: Overleaf 6ecb61b (the numbering used by supplement v7 in its "Where in the paper" column). New numbering: Overleaf 0094530 (12 Dec, 15:42), obtained by compiling both versions and reading the label numbers. Provisional: the author is still polishing the text. The numbering changes only if a section, table, figure or equation is added or removed; a confirmation at the final commit will follow before the build.

## 1. Sections

| old (6ecb61b) | new (0094530) | note |
|---|---|---|
| 1, 2, 2.1, 2.1.1, 2.1.2, 2.2, 2.2.1, 2.2.2, 2.2.3 | unchanged | |
| 2.3 Solution and Evaluation Procedure; 2.3.1 Expected-Profile Selection and Stochastic Evaluation; 2.3.2 Numerical Acceptance | 2.3 Solution and Evaluation Procedure | the two subsubsections are merged into 2.3 |
| 3, 3.1, 3.2, 3.3 | unchanged | 3.3 now starts with the coordination benchmark |
| 4.1 Value of Coordination | 4.1 Coordinated Operation Without Storage | |
| 4.2 Flexibility Prices and Selected Plan | 4.2 Shared ESS Investment Plan (plan, costs, operation of the unit); 4.4 Sensitivity Analysis (price levels); Appendix C (Table C.1) | split |
| 4.3 Effect of Battery Degradation (reference unit) | 4.3 Effect of Battery Degradation (selected plan, Part C); Appendix C (reference unit) | |
| 4.4 Evaluation Under Operational Uncertainty | 4.4 Sensitivity Analysis (one paragraph); Appendix C (Table C.2) | |
| 4.5 Terminal Value and Discount Rate | 4.4 Sensitivity Analysis (two paragraphs); Appendix C (Tables C.3, C.4) | |
| (none) | 4.5 Computational Performance | new; takes the counts and times from Appendix B.2 |
| (none) | 4.6 Discussion | new |
| 4.6 Scope and Limitations | 4.7 Scope and Limitations | |
| 5 Conclusions | unchanged | |
| Appendix A (A.1 to A.7), Appendix B (B.1, B.2) | unchanged | B.2 now holds the time breakdown and the centralized comparison only |
| (none) | Appendix C Detailed Sensitivity Results | new |

## 2. Tables

| content | old | new | changes in content |
|---|---|---|---|
| Installed RES capacity | 1 | 1 | |
| Unit investment costs | 2 | 2 | |
| Aging calibrations | 3 | 3 | |
| Coordination benchmark | 4 | 4 | costs in M EUR; curtailment column added (0.7, 808.3, 983.0 GWh); solver-start column and percentage column removed |
| Price levels, four plans | 5 | C.1 | net saving (positive = saving); plan columns MVA, MWh, node, year; levels 0.5x, 0.75x, 1x, 1.5x; cost without storage in M EUR |
| Selected plan and converter alternative | 6 | 5 | rows: investment cost, operating savings, terminal credit, net saving, net saving without credit |
| Aging, reference unit | 7 | C.5 | rows ordered from no aging to cycling and calendar aging; "available energy ratio" |
| Scenario set against expected profiles | 8 | C.2 | net saving with its components for the selected plan; reference unit net saving |
| Terminal-credit conventions | 9 | C.3 | net saving of the selected plan; cost of the 1.25 MVA alternative relative to it |
| Discount rate | 10 | C.4 | net saving, selected plan and reference unit |
| Aging, selected plan (Part C) | (none) | 6 | new |
| Sensitivity summary, selected plan | (none) | 7 | new |

## 3. Figures and algorithms

| content | old | new |
|---|---|---|
| Framework | Figure 1 | Figure 1 |
| Test system | Figure 2 | Figure 2 |
| Stored energy, reference unit (four seasons) | Figure 3 | Figure C.1 |
| SoH, reference unit | Figure 4 | Figure C.2 |
| Operation of the selected unit, summer and winter (fig_b1_unit_operation_summer_winter.pdf) | (none) | Figure 3 |
| SoH, selected unit (fig_soh_selected_unit_n5.pdf) | (none) | Figure 4 |
| Algorithms 1 and 2 | 1, 2 | 1, 2 |

## 4. Equations

| old | new | note |
|---|---|---|
| (1) to (13) | (1) to (13) | unchanged |
| (14), (15), (16) unit rated and available converter capacity | (A.7), (A.8), (A.9) | moved to Appendix A.2.3 |
| (17) available energy of a unit | (14) | |
| (18), (19) aggregate available capacities | (A.10), (A.11) | moved to Appendix A.2.3 |
| (20) to (32) net powers, SoC recursion, limits, closure, power limits, complementarity, throughput, cycling exponent, SoH | (15) to (27) | shifted by five |
| (33) pair variation | (A.19) | moved to Appendix A.5 |
| (A.1) to (A.6) | (A.1) to (A.6) | unchanged |
| (A.7), (A.8) shared ESS agent net powers | (A.12), (A.13) | |
| (A.9) cycle-life calibration | (A.14) | |
| (A.10) to (A.13) consensus and dual updates | (A.15) to (A.18) | |
| (A.14) absolute residual | (A.20) | |

## 5. Checklist for the build

### Must hold for the paper and the supplement to agree

- **Flexibility prices.** The base-level (1x) prices are the case-study input data. Figure S2 currently plots the 0.5x level and its caption says "Data-based": redraw it at the 1x values (twice the plotted ones) and correct the caption. All levels are labelled 0.5x, 0.75x, 1x, 1.5x; the 15 occurrences of "data-based" in supplement v7 are replaced as the Planner listed (each "twice the data-based prices" becomes 1x, each plain "data-based prices" becomes 0.5x). Tables S9 and S12 carry the old labels.
- **"Where in the paper" column:** update with Sections 1 to 4 above.
- **Sign and name of the cost differences.** The paper now reports "net saving" = F(0) - F(x), positive for a saving. If the supplement keeps Delta F (negative for a saving), say so once at the start of each affected section.
- **Supplement items cited by the paper must exist as cited:** Sections S2, S3, S4, S6, S7, S8; Table S5; Figures S1 (wholesale prices) and S2 (flexibility prices). Table S5 is cited for the three solver starts of the benchmark, whose column left Table 4 of the paper.

### New material

- Figure B1, four per-season files (the summer/winter file is Figure 3 of the paper).
- Figure B2, total over the three ADNs, with the revised caption (CAPTIONS_REVISED_2026-12-12.md).
- Table B3 by period and season, and by network, with the note "Cells sum to the totals before rounding; individual cells are not separately resolved (R = 10 k EUR)."
- Part C records: the three evaluations of the selected plan and the SoH figure.
- The 0.75x price level, now quoted in the paper (Table 7 and Table C.1).

### Wording to match the manuscript

"base flexibility prices"; "planning period"; "300 coordination cycles"; "net saving"; "expected-profile" and "scenario-set" evaluations; "not significant"; "selected plan"; "reference unit" / "reference investment"; "independent DSO dispatch" (not "price-taker"); no reference to the "original submission".

### Housekeeping

- The two cosmetic glitches in Table S12 noted at the handover.
- Number audit of the rebuilt supplement and of the manuscript at its final commit, including the Part C values and the new rounded figures (M EUR values; 19 %; 15 %, 7 %, 8 %; 38 % and 62 %).
