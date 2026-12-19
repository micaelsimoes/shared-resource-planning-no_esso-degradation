# EST-D-26-06323: existing-record audit for the manuscript explanation pass (2026-12-09)

This answers the author's six questions from existing records only. There were zero solves, and no code, record or reported value was changed. The manuscript was read at Overleaf `5974321` and the repository at `bbec811e`.

**Price labels (author):**
- new 0.5× = old 1× (source / "data-based");
- new 1× = old 2×;
- new 1.5× = old 3×;
- new 0.75× = old 1.5×.

Record identifiers keep the old labels.

Each answer below separates **verified** record facts, **interpretation**, and **recommended** wording. Four Workers did the audits read-only, and the Planner re-checked each key fact against the files cited.

## Decisions needed (author; Expert where marked)

1. **Table 5 cells.** Use the wording in Q1 (no runs), or order the minimal evaluation set in Q1.
   - The set is 2 launches, about 4.5–5 h together, each under 4 h.
   - It needs a new frozen spec and recorded predictions.
   - **Planner: wording now.** Order runs only if the two comparisons are needed for a claim.
2. **(Expert) The scenario-set "Π" in A.5 and S7 is not the defined Π.**
   - Use the single description in Q2 everywhere.
   - S7's scenario Π cells need relabelling. That needs a supplement v8, text only, zero solves, about 1 h.
   - **Planner: adopt.**
3. **(Expert) Table 9, convention (ii), selected plan − no storage.** The existing records give a narrower range (Q5).
   - (a) Keep the printed range.
   - (b) Report the narrower range.
   - **Planner: (a)** unless the Expert confirms the derivation.
4. **Starting-plan wording, l. 1089 and l. 2258.** The rule as run needs both node and year to differ, and the texts misdescribe the selection (Q4). **Planner: adopt the Q4 wording.**
5. **Exit-depth allowance, l. 2191.**
   - The allowance as run uses the largest one-cycle step over the last ten cycles. ν is defined as the range.
   - **Planner:** state the step in the text, and show the allowance as max{ε^F, s(x) + s(x′)} with s defined.
   - Whether any classification would change under the range is not measured. Measuring it is a zero-solve computation on existing records and needs your order.
6. **Benchmark import condition (Q3).** Drop the "originates in the IEEE generator data" framing.
   - The optional "import-only connection agreement" clause is a statement about practice; it is your call.
7. **Supplement v7 still uses the old price labels** (2×, 3×, 1.5×, "data-based" in S6–S8). Relabelling to the new convention needs a supplement v8, text only. It can be combined with item 2.

## Q1. Table 5: the four missing cells

**Verified.**
- The four cells are null in tables v4: `data/SRP1/Results/P515S56/manuscript_tables_v4/tables.json` (commit 100529bc). The keys are `cells["T1.dF.1.0.n5_y2030_p1_e4"]`, `["T1.dF.1.0.n5_y2030_p1.25_e4"]`, `["T1.dF.1.0.n9_y2030_p1_e4"]` and `["T1.dF.2.0.n9_y2030_p1_e4"]`.
- Each has `value: null` and the reason "not ordered: no settled record of this plan at this level in any committed phase or fixed-plan root". The roots searched by exact evaluation key were phase1x_ev_v1, phase2x_ev_v3 + cache, ladder_1p5x_v1, ladder_3x_v1 and phase2x_ev_v2.

| cell | plan, level (old / new) | class | record |
|---|---|---|---|
| a | n5_y2030_p1_e4, 1× / 0.5× | **genuinely unevaluated** | none at any depth |
| b | n5_y2030_p1.25_e4, 1× / 0.5× | **genuinely unevaluated** | none at any depth |
| c | n9_y2030_p1_e4, 1× / 0.5× | **genuinely unevaluated** | listed only as a possible ladder point in `phase1x_ev_v1/phase_spec_feb487b7.json`, never requested |
| d | n9_y2030_p1_e4, 2× / 1× | **screened only** | `phase2x_ev_v2/launches/launch_005/evals/cd036b306cf0253f_n9_y2030_p1_e4__exit__ev_2x/` (commit 50d7dc67) |

**Cells a–c.**
- The 0.5× ladder chose the 2 h duration, so only 0.5/1 and 1/2 units at nodes 5 and 9 were screened (Table S7).
- None of the three plans occurs in `phase1x_ev_v1` or `phase1x_ev_confirm_v1`.

**Cell d.**
- Status: `status` "certified", `certification_cycle` 155, `cycles_run` 155, not continued to 300.
- Exit-depth breakdown (F = I + gross − TV(i)), from `s56_cost_breakdown.json`:
  - I = 944,672.09 €;
  - gross = 810,947,076.35 €;
  - TV = 51,449.56 €;
  - F_exit = 811,840,298.88 €.
- Screening comparison: ΔF_exit vs x0 = −168,909.83 € with allowance 17,494.05 €, class "confirm_candidate". Source: `phase2x_ev_v3/phase_results.json` `/report/marginal_value_table/rows[21]`.
- Supplement Table S8 shows the same row.
- It was passed over for confirmation with the reason "shares a node or a year with a pick" (`state.candidate_selection`; see Q4).
- The settled physical limits were not computed at this depth.

**Comparators already settled.**
- x0 at old 1×: `phase1x_ev_v1/launches/launch_007/evals/cad9c4b0c8e61a8a_x0__settled__ev_1x`, F = 665,242,478.81 €, 5/5 limits.
- x0 at old 2×: `pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1`, F = 812,007,610.45 €.

**Formulation.** All records belong to the same S56 harness configuration and instance. Legacy records were neither found nor used.

**Recommended legend:**

> —: no 300-cycle evaluation at that price level. At 0.5× these units were not evaluated (the units screened at 0.5× were 0.5 MVA/1 MWh and 1 MVA/2 MWh; Table S7). At 1× the 1 MVA/4 MWh unit at node 9 was screened at the stopping-rule depth only (Table S8) and is not compared here.

Alternatively, use two symbols: "—" for not evaluated and "‡" for screened at the stopping-rule depth only (Table S8). Do not quote −168.9 k€ in Table 5.

**Minimal evaluation set (NOT launched).** It needs the author's named order, a new frozen spec per level and recorded predictions. `p515_s56_fixed_plan.py` runs one price level per spec.
- **Launch A, old 1× / new 0.5×:** settled 300-cycle expected-profile runs of n5_y2030_p1_e4, n5_y2030_p1.25_e4 and n9_y2030_p1_e4.
  - x0 is already settled. Whether a cross-root x0 reference is accepted is untested; re-running x0 in the launch makes 4 evaluations.
  - About 2.5 h, by analogy with recorded 5-evaluation settled launches of 8,901–9,327 s.
- **Launch B, old 2× / new 1×:** a settled run of n9_y2030_p1_e4. About 2–2.5 h (a recorded single-evaluation launch took 7,250 s).
- **The two comparisons the author singles out:**
  - the node-5 selected unit at new 0.5× is one evaluation within Launch A;
  - the node-9 comparator at new 1× is Launch B.
  - The smallest useful set is those two evaluations, in two launches.
- Disk: about 2.4 GiB per evaluation; 24 GiB free.

## Q2. Scenario-set numerical terms

**Verified.**
- **Sections 2.3.2 (l. 1145) and the Table 8 note (l. 1633)** are true of the records.
  - The scenario-set evaluations did not compute Π, A or G, because the pricing capture that supplies their multipliers refuses per-scenario coupling (`p515_s44_campaign_harness.py:2787–2800`, `validate_s56_pricing_capture`). The SP specs do not set `s56_pricing_capture`.
  - Records: `data/SRP1/Results/P515S56/sp2x_v1/eval_<plan>/sp_eval.json` `/settled_view/settled_view_adaptation` ("PR/A/G and gates therefore not computed"), and `sp2x_v1/compare_n7_three_run/sp_compare.json` `/pairs/*/class_at_R/not_computable`.
- **A.5 (l. 2180, "priced residual differs … by at most 2.2 k€") and S7** (`supp6_results.py:1095`: `'Pi_eur': r300['priced_residual_pr']`) both use a different field.
  - The field is production's per-cycle `priced_residual_pr` at cycle 300, in `sp2x_v1/campaign_s56sp2x_v2_<plan>/evals/<key>_sp2x/per_cycle_record.jsonl`.
  - Values: x0 2,534.11 €; reference unit 2,729.78 €; n5_y2030_p1_e4 4,706.90 €.
  - The largest pairwise difference is n5 − x0 = 2,172.78 €. That is the "2.2 k€".
- **What that field covers.** It is Σ w_b ω_s (π_s,t + μ_s,t) ΔP over the TN–DN interface active power only (`shared_resources_planning.py:4789–4847`). The pieces are:
  - π is the scenario energy price;
  - μ is the TSO interface-deviation P multiplier;
  - ΔP is TSO `pc_adn` − DSO `pg_adn`.
- **What it leaves out:** interface Q and V, the expectation-channel multipliers, and all storage channels.
- **Its own labels.** The harness labels it "mixed-convention reporting field, read by no acceptance test" (`p515_s44_campaign_harness.py:1779`). Its price term enters with the opposite sign to the expected-profile Π.
- **Checks that were applied** to the three scenario evaluations (`sp_eval.json` `/settled_view/settled_checks`, all true):
  - reached 300;
  - the last 10 cycles at the tightened tolerance;
  - would have certified in each of the last 10;
  - guards exact and no local failure;
  - stop disabled.
- **Comparison inputs.** ν (`/settled_view/S_eur`) is 12.42, 87.68 and 1,893.41 €. The pair rule uses ν only (`sp_compare.json`).
- **Not applied:** the interface 12.5 kW limit, the shared-ESS and closure slack limits, Π, A and G (`supp6_results.py:1096`: `'gates_passed': 'not applied'`).
- **Slack magnitudes are recorded,** unpriced, in each `s56_cost_breakdown.json` (closure 0.0 MWh, ESS slack ≤ 6e-16). Only the interface mismatch would fail its limit.

**Interpretation.**
- The passages use one word for two quantities.
- The Planner's manuscript-pass answers (`81dc5d31`) introduced the "priced residual" wording for this field. That was the Planner's error.

**Recommended single description.**
- **2.3.2:** "…use only the resolution and stability term, because Π, A and G were not computed for these evaluations."
- **Table 8 note:** "…Π, A and G were not computed for these evaluations, and the expected-profile physical limits are not applied."
- **A.5:** "These limits are not applied to the evaluations under the full scenario set, for which Π, A and G were not computed. In these evaluations the largest interface active-power mismatch settles at 110–124 kW in the DN connected at node 5, and its RMS over all network models, scenarios and hours is 2.6–3.8 kW. Valued at the scenario energy price plus the interface deviation multiplier, this active-power mismatch amounts to 2.5–4.7 k€ at cycle 300 and differs between the compared plans by at most 2.2 k€; it is not Π."
- **S7:**
  - Tables S9–S10: the scenario Π cells become "n.c.", like A and G.
  - Table S11: the column is renamed "priced interface active-power mismatch (€), reported only". This needs a v8 (Decision 2).

## Q3. Benchmark import condition

**Verified.**
- **The relevant quantity is the DN interface import `pg_adn`.** It equals the DN upstream reference (REF) generator output minus the shared-ESS net power at that bus (`model_construction_helpers.py:1368–1379`).
- **The data allow both directions.** The DN REF generator rows allow reverse flow: Pmin −250 MW in `data/SRP1/case33_1/case33_1_2025.json:39` and case33_3, −100 MW in case33_2. These bounds are used unchanged (`network.py:1086`, `model_construction_helpers.py:181–191`).
- **The coordinated solution uses that freedom.** It has 4 of 864 interface-hours with reverse flow, all at node 7 in 2025, minimum −3.16 MW (`w116_zero_solve_checks/reverse_flow_count_q181.json`).
- **The condition is an added row.**
  - `uncoordinated_benchmark.NO_REVERSE_FLOW_ROW`: `pg_adn >= 0`, with authority Addendum 57 Decision 1(b).
  - It is not in the coordinated path, production or the TSO arm. Source: `frozen_s53_benchmark_spec_v5_bca69f97.json`, key `no_reverse_flow_addendum_57`, fields `row`, `authority`, `not_in`.
  - Bounds are freed only in the consistency re-evaluation clone (`uncoordinated_benchmark.py:1468–1473`), where the row is checked as a hard limit. That is an evaluation device, not the origin of the condition.
- **The documented motivation** (`PLANNER_BRIEF_2026-09-13.md:2462–2475`, Addendum 57) concerns the **TN** data.
  - `case9_2025.json:15–17`: CONV generators with Pmin 0.
  - The only TN loads are the three DN interfaces.
  - So "the TN is a pure transit network: if the DNs net-export in aggregate beyond ≈ 4 MW of losses, no TN operating point exists". The rule is "the connection-agreement rule that is today's practice".
  - Without any interface rule the TN cannot accept the DN exchange in 1/12 blocks (passive) and 8/12 (independent dispatch). Source: Addendum 58, `PLANNER_BRIEF:2525–2527`.
- **The coordinated option** is documented in `P5_15_W183C_NRF.md`: TSO `pc_adn >= 0` and DSO `pg_adn >= 0`, off by default. The coordinated run with the condition certified at cycle 206, at +20,463.88 € against the coordinated run without it (`P5_15_W184_REPORT.md:50–55`; Table S5).

**Interpretation.**
- "Originates in the IEEE generator data" is **not supported** for the condition itself, because the DN data are two-way.
- It is **partly supported** as the reason a static rule is needed, but only through the adopted TN data (CONV Pmin 0, no own load). Those values also differ from MATPOWER case9: Pmin 10 MW, and loads at buses 5/7/9.

**Recommended wording (results unchanged):**

> "Both static arrangements impose a no-reverse-flow condition at each TN–DN interface (nonnegative DN active-power import), with DN interface schedules fixed during TSO dispatch. A rule of this kind is required because the transmission network has no load other than the DN interfaces and its generators cannot operate below zero output, so it cannot absorb a net DN export beyond its losses."

- Optional clause: "corresponding to an import-only connection agreement".
- Keep the matched coordinated comparison (l. 1318, l. 1375) as it is.

## Q4. Evaluation contract, Figure 1, and the starting-plan rule

**Verified: the contract.**
- **Fixed during one evaluation** (frozen phase specs, `harness.by_depth.{exit,settled}`; `phase2x_ev_v3/phase_spec_600bbceb.json` and `phase1x_ev_v1/phase_spec_feb487b7.json` differ only in `flex_price_multiplier`):
  - the plan x (units by node, year, MVA, MWh);
  - the flexibility-price multiplier, which scales DSO downward P/Q flexibility cost only;
  - the expected profiles;
  - the ageing calibration;
  - the terminal credit in the objective;
  - the cycle limit 300, with the stopping rule disabled at the settled depth;
  - the coordination settings;
  - a cold start.
- **What the evaluation returns to the search** (`p515_s56_search_driver.py` `map_record`, l. 1002–1104):
  - status;
  - F;
  - at the exit depth, the step bar `bar`;
  - at the settled depth, `V = {S (ν), PR (Π), G, A}` and `gates_pass`.
  - The policy reads only these (`p515_s56_search_policy.py:91–94`, l. 247–340). It never reads I, gross, TV or the individual gates.
- **Where F = I + Q − credit is assembled.**
  - The coordination (Algorithm 2) returns gross Q and the terminal credit (`shared_resources_planning.py:1237`, `_get_operational_recourse_components`).
  - I is closed-form (`p516_lattice.GeneralLattice.investment_cost`), computed by the harness when the launch is frozen.
  - F(k) = I + gross(k) − TV(k) is formed in the oracle mapping (`p515_s56_search_driver.py:724–739` `f_series`). It is cross-checked against the harness's `total_planning_cost_eur` (harness l. 2654).
  - Manuscript eq. at l. 596–604 agrees.
  - The current figure's "Evaluated operating cost F(x)" and Algorithm 2's output label at l. 2210 do not agree.

**Recommended Figure 1.**
- **[Planning search, Algorithm 1]** sends down "plan x + evaluation depth".
- **Fixed inputs** enter the evaluator from the side.
- **[Coordinated operation, Algorithm 2]** returns "operating cost Q(x), terminal credit, residual and solve checks".
- **[Investment cost I(x)]** is a closed-form box fed by x.
- A **summation node** forms F = I + Q − C^Salvage.
- Up to the search: "**total planning cost F(x)**, evaluation status, comparison terms".

**Verified: starting-plan rule.**
- The rule as coded requires **both node and year to differ**: `p515_s56_search_policy.py:1031`, `if all(r['node'] != p['node'] and r['year'] != p['year'] for p in picked)`.
- The recorded rule string: "rows classed confirm_candidate against x0, by (F_exit, label); greedily the best, then the next whose node AND year both differ from every pick". The author's 2026-11-24 decision said "distinct in node and year".
- **At old 2× / new 1×** (`phase2x_ev_v3/phase_results.json` `state.candidate_selection`):
  - 16 plans qualified;
  - picked: n5_y2030_p1_e4 (rank 1) and n7_y2025_p0.25_e1 (rank 9, the reference unit);
  - ranks 2–8 were passed over because they share node 5 or year 2030.
- **The initial incumbent** is the lowest settled F in a pool of x0, the reference unit, a staged pilot plan and the confirmed candidates: n5_y2030_p1_e4.
- **At old 1× / new 0.5×:** 0 plans qualified, so no candidate was confirmed and the search started from x0.
- **"Nodes 5 and 9 in 2030"** in the screening description are the **ladder** node-years: the two lowest screened node-years at the best duration (`state.ladder.node_years`). They are not the starting candidates.

**Recommended wording.**
- **l. 1089:** "Among the screened plans classified as candidate improvements on no storage, the lowest-cost plan and the lowest-cost plan that differs from it in both node and installation year are confirmed and their neighborhoods evaluated. The initial incumbent is the confirmed plan of lowest cost among these, no storage, the reference investment and a staged pilot plan."
- **l. 2258:** "Among the screening-stage plans classified as candidates against no storage at the stopping-rule depth, the lowest-cost plan and the lowest-cost plan differing from it in both node and installation year are re-evaluated to 300 cycles and their neighborhoods evaluated completely. At the reference prices these were the 1 MVA/4 MWh unit at node 5 in 2030 and the reference investment; at half these prices no plan was classified as a candidate and the search started from no storage."

**Related finding (Decision 5).**
- The exit-depth allowance as run is `max(e_floor, bar_x + bar_inc)` (policy l. 243–244). `bar` is the **largest one-cycle step** over the 10 cycles ending at the read cycle (`p515_s56_search_driver.py:742–753`, `bar_at`). It is not the range ν defined at l. 2156.
- The text at l. 2191 writes ν.
- The supplement S6 column "ν" at the exit depth is likewise the step.
- STEP4_DFO_METHOD.md l. 59–60 and l. 297–298 still describe F without the terminal credit (stale; superseded by the S56 mapping).

## Q5. Table 9, convention (ii)

**Verified.**
- **1.25 MVA − 1 MVA under (ii): genuinely undetermined.**
  - `tables.json` `cells["T5.pair.reopt.ii_min"]` reads "not run: no re-optimisation under (ii) was ordered".
  - No production option or spec puts (ii) in the objective (git grep `ii_min`, `tv_convention`).
  - Only a fixed-dispatch indicative value exists: `T5.pair.fixed.ii_min` = +6,039.85 €, bounds [−101,448.57, +110,156.49], from `tv_repricing_v2/tv_repricing_v2.json`.
- **Selected plan − no storage under (ii): a fixed-dispatch range.**
  - Cell `T5.n5x0.fixed.ii_min` = −284,547.09 €, bounds [−388,663.74, −284,547.09], from `tv_repricing_v1/tv_repricing.json` `/per_evaluation_table[47]` with bounds from `tv_repricing_v2`.
  - The rule (`p515_s56_tv_repricing_v2.py:20–22`) is F_ii\* ∈ [F_iii^fixed − TV_i, F_ii^fixed].
    - Upper end: the recorded (i) dispatch is feasible under (ii).
    - Lower end: TV_ii ≤ TV_iii pointwise.
  - It is a range because the (ii) credit depends on the SoH path, so it is not a plan constant, and no (ii) re-optimisation was run.
- **"Re-optimized or exact" for the other entries.**
  - (i) is the settled runs.
  - (iv) equals (i) plus a converter residual that is a plan constant.
  - No-TV is from the settled no-TV runs (`phase2x_notv_v1`).
  - (iii) and (v) are the no-TV run plus a SoH-independent plan constant (formula stored in `tables.json`).
  - x0 is exact under every convention (no storage, TV = 0).

**Interpretation (Decision 3).** The re-optimised (iii) value −338,071.73 €, together with the ordering F_iii\* ≤ F_ii\*, would narrow the range to [−338.1, −284.5] k€. This is not in any artefact. The 1.25 − 1 MVA pair stays undetermined either way.

## Q6. Reference-price rationale

**Verified.**
- **No record gives a source for the 2× level.**
- **Addendum 33** (`PLANNER_BRIEF:1433–1436`): "No flexibility-price change is authorized without a data anchor … a price raised until storage pays reads as tuning".
- **Addendum 35** (:1505–1524):
  - storage pays when flexibility costs about the daily market spread, measured on the earlier instance;
  - "nothing is claimed about realism";
  - m = 2 is "never the baseline" and serves as the demonstration case.
- **The data anchor was never closed.** It is listed as open in `REVISION_CONTEXT.md:550`.
- **Expert ruling 2026-11-29** (TASKS.md:210): "2× is the reference case … 1× keeps the label 'data-based'. Do not call 2× the baseline unless a source for that price level is cited."
- **No record claims the scaled profiles are observed or forecast prices.**

**Conclusion.** Present it as a declared sensitivity / reference case, with the source-price case kept at new 0.5×. The only recorded reason is instrumental: storage enters the plan between new 0.75× and 1×.

**Recommended (l. 1309):**

> "The reference flexibility prices are twice the ATTEST source prices for downward active and reactive flexibility; this level is a declared sensitivity case, not an observed or forecast price, and results at the source prices (0.5×) are also reported."

The clause "chosen because storage enters the plan between 0.75× and 1×" is optional. Do not quote an interpolated break-even.

## Outstanding gaps (data freeze preserved)

- **Table 5:** cells a–c are unevaluated and d is screened only. Filling them needs the runs in Q1.
- **Exit allowance:** range versus step; the effect on classes is not measured (Decision 5).
- **Supplement v8 (text only):** the scenario Π label and the old price labels.
- **Not opened:**
  - the ATTEST source itself;
  - the definition of the shared-ESS slack magnitude in the scenario breakdown;
  - framework_v4.pdf (inspected visually only; no editable source in the clone).
