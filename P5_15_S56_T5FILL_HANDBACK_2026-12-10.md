# P5.15 S56: Table 5 completion runs, handback to the Expert and the Author (2026-12-10)

From the Planner. This closes the author's order of 2026-12-09: the four missing Table 5 comparisons, run as settled expected-profile evaluations with the S56 formulation and settings unchanged.
- Evidence: `P5_15_S56_T5FILL_RESULT_REPORT.md` (`f692e325`) and `P5_15_S56_T5FILL_READY_REPORT.md` (`cb2e819e`).
- Context: the record audit `P5_15_S56_EXISTING_RECORD_AUDIT_REPORT.md` (`843df78e`).

**Price labels.** These are the manuscript's. Record identifiers keep the old labels.
- new 0.5× = old 1× (source prices);
- new 1× = old 2× (reference);
- new 0.75× = old 1.5×;
- new 1.5× = old 3×.

**Objective (every table).** F = I + gross(K) − TV(K):
- € of total discounted planning cost (2 %);
- terminal-credit convention (i);
- settled at K = 300;
- R = 10,000 €. Differences within ≈ 3 k€ of R are reported as unresolved, i.e. a difference is resolved only when |ΔF| ≥ 13 k€ with V_pair ≤ R/4 and the limits met.

## Decisions needed

1. **(Expert) The selected set at 1× under the reporting rule.**
   - **The finding.** At 1×, the node-9 1 MVA/4 MWh unit is +12,789.24 € above the selected node-5 1 MVA/4 MWh plan, and +10,121.16 € above node-5 1.25 MVA/4 MWh.
     - The frozen classifier resolves both differences as "worse" against R, with V_pair 513 € and 1,121 €.
     - Under the reporting rule, both are **unresolved**: +12.79 k€ lies 211 € inside the 13 k€ edge.
   - **How firm the edge reading is.**
     - The 211 € is 0.41 × V_pair, so it is not determinate.
     - It is 3.97 × the sum of the terminal steps, so it is not stopping slack either.
     - The node-5 1 MVA plan remains the numerically lowest plan.
   - **(a) Apply the reporting rule as it stands.**
     - At the reference prices the lowest-cost plan is node 5, 1 MVA/4 MWh, installed 2030.
     - Node 5, 1.25 MVA/4 MWh, and node 9, 1 MVA/4 MWh (both 2030), cannot be distinguished from it.
     - So neither the converter size (1–1.25 MVA) nor the node (5 or 9) is resolved at 1×. The 2030 timing is common to the set and remains budget-limited.
   - **(b) Keep the two-plan set**, reading node 9 by the frozen classifier. This departs from the reporting rule (Expert ruling 3, 2026-11-29) for one comparison.
   - **Planner: (a).** It is the rule applied to every other comparison in the paper. For context:
     - at 1.5× node 9 is resolved worse (+17.3 k€);
     - at 0.5× node 9 and node 5 are also unresolved (+9.5 k€), but every storage plan there is far worse than no storage.
   - The location result is therefore price-dependent and is stated as such.
   - Cost: wording only. No run.

2. **(Author) Carry the new cells into Table 5: tables v5.**
   - The tables generator reads a fixed list of roots that excludes the two new roots.
   - Adding them is a generator change only: zero solves, and no existing value changes, because the comparators are the same records bitwise.
   - The v5 build would also apply decision 1 to the T2 / Table 6 set.
   - Cost ≈ 1–2 h of Worker time.
   - **Planner: order it after decision 1, then build supplement v8 on top.**

3. **(Author) Supplement v8: queued, not started.** It waits for the manuscript structure and reference mapping to settle, per your order of 2026-12-09. Its scope:
   - scenario Π against the interface-only reporting diagnostic;
   - screening step against cost range;
   - the new price labels;
   - the four new evaluations (S7) and their comparisons (S8);
   - decision 1, once ruled.

## Blocked on the author

- **Push:** `843df78e` … `2aee0d25`, plus this report's commit.
- **Nothing is running or queued.** No further runs without your named order.
- Free disk 18 GiB after the runs (28 GiB before; ≈ 9.7 GiB written by the four evaluations).

## Changed

| commit | content |
|---|---|
| `92ff0050` | order recorded; Planner predictions recorded before any freeze |
| `75013f20` | `t5fill_v1_predictions.json`, committed before the specs |
| `a65d7385` | freeze tool `p515_s56_t5fill_freeze.py`, tests, queue `s56_t5fill_queue.sh` |
| `cb2e819e` | frozen specs `t5fill_1x_v1/phase_spec_666e41b3.json` (old 1.0: n5 1/4, n5 1.25/4, n9 1/4) and `t5fill_2x_v1/phase_spec_fc717aea.json` (old 2.0: n9 1/4); preflights, tests 27/27 |
| author's run | 2026-12-09 18:54Z → 23:19Z, HEAD `a67abb57`. Launch A 2.35 h, launch B 2.06 h; both exit 0; stderr empty |
| `2db58ca8`, `c56d0816`, `f692e325` | zero-solve evaluator, `t5fill_v1_eval/t5fill_eval.json`, manifest, result report |
| `a67abb57`, `15c3cb9a`, `2aee0d25` | TASKS / REVISION_CONTEXT |

**Configuration.** Each frozen spec's settled-depth configuration equals that of the published phase runs: an empty diff, price key apart. The settings unchanged from the published runs are:
- the price scaling;
- the ageing calibration (cycling + calendar);
- the terminal-credit convention.

**What was and was not modified.** No production, driver, policy, fixed-plan module, tables-v4, supplement or manuscript file was modified.

**Tooling.** Two tool limits were handled inside the new freeze script, so that the hash of the frozen fixed-plan module is unchanged:
- the five-plan count, overridden for one call and then restored;
- the collision scan, scoped to the plans' own keys.

**No-storage comparators.** No no-storage evaluation was repeated:
- at 0.5×, the existing settled record (`phase1x_ev_v1`, `cad9c4b0…`) is served by exact evaluation key;
- at 1×, the record the published 1× comparisons use (`pilot_ev_v1` x0_i1, `142a0289…`) is declared and verified by key and hash.

## Found

**Numerical status.** All four evaluations:
- settled 6/6 and met 5/5 physical limits;
- had 0 local-solve failures, 0 unrecovered network failures and 0 shared-ESS events;
- did not hit the SoH floor in any year;
- had a terminal-step / threshold ratio ≤ 1.7e-3.
- The evaluator passes 107/107 checks.

| plan, level | F (€) | ν / Π / A / G (€) | min SoH |
|---|---|---|---|
| n5 1/4, 0.5× | 665,480,953.53 | 211 / 72 / 343 / 1.9 | 0.781 |
| n5 1.25/4, 0.5× | 665,496,765.08 | 513 / 29 / 470 / 1.9 | 0.778 |
| n9 1/4, 0.5× | 665,490,454.64 | 93 / 73 / 322 / 1.9 | 0.781 |
| n9 1/4, 1× | 811,837,995.58 | 121 / 72 / 133 / 2.3 | 0.774 |

| comparison | ΔF (€) | V_pair (€) | reported as |
|---|---|---|---|
| 0.5×: n5 1/4 − no storage | +238,474.72 | 297 | worse |
| 0.5×: n5 1.25/4 − no storage | +254,286.28 | 642 | worse |
| 0.5×: n9 1/4 − no storage | +247,975.83 | 178 | worse |
| 0.5×: n5 1.25/4 − n5 1/4 | +15,811.56 | 771 | worse |
| 0.5×: n9 1/4 − n5 1/4 | +9,501.12 | 309 | unresolved |
| 0.5×: n5 1/4 − reference unit | +159,736.93 | 322 | worse |
| 1×: n9 1/4 − no storage | −169,614.87 | 204 | improves |
| 1×: n9 1/4 − n5 1/4 | +12,789.24 | 513 | **unresolved** (frozen classifier: worse) |
| 1×: n9 1/4 − n5 1.25/4 | +10,121.16 | 1,121 | **unresolved** (frozen classifier: worse) |

**Predictions** (recorded before freeze, TASKS `92ff0050`):

| id | prediction | outcome |
|---|---|---|
| M | all settle at 300, limits 5/5, no unrecovered failure | **held** |
| A1 | all three plans worse than no storage at 0.5×, resolved | **held** |
| A2 | n5 1/4 − no storage ∈ [+80, +320] k€ | **held** (+238.5) |
| A3 | n5 1/4 above the reference unit's +78.7 k€ at 0.5× | **held** (+238.5) |
| A4 | n5 1.25/4 − n5 1/4 ∈ [+5, +40] k€ | **held** (+15.8) |
| A5 | n9 − n5 ∈ [0, +30] k€ at 0.5× | **held** (+9.5) |
| B1 | n9 improves on no storage at 1×, resolved | **held** |
| B2 | n9 − no storage ∈ [−185, −150] k€ | **held** (−169.6) |
| B3, interval | n9 − n5 1/4 ∈ [+5, +25] k€ at 1× | **held** (+12.79) |
| B3, ranking | selected plan stays the unique lowest (n9 − n5 ≥ 13 k€) | **contrary** → Decision 1 |
| T | A 2.3–3.1 h, B 2.0–2.7 h, ≤ 2.6 GiB per evaluation | **held** (2.35 h, 2.06 h, ≤ 2.51 GiB) |

**Planner correction to a basis value.** A5 and B3 cited "+16.3 k€ at 1.5×"; the record is +17.3 k€. No threshold used it.

**Effect on the published claims:**

| claim | status |
|---|---|
| no storage is best at the source prices (0.5×) | supported, by ≥ 238 k€ for the three 4 h plans |
| storage enters between 0.75× and 1× | consistent |
| at 1× the selected set {n5 1/4, n5 1.25/4} is lowest and indistinguishable | numerically lowest is unchanged; **under the reporting rule n9 1/4 joins the set** (Decision 1) |

**Table 5 dash cells.** With the new records, all four now have settled values:
- a: +238.5 k€;
- b: +254.3 k€;
- c: +248.0 k€;
- d: −169.6 k€.

The legend's "not evaluated" no longer applies to these cells. They enter the table through Decision 2.

**Not a contrary finding.** At 0.5× the two node-5 converter sizes are resolved apart (+15.8 k€), while at 1× they are not. No published claim covers 0.5×. This matters only if the converter-size statement is generalised.

## Still open from the record audit (`843df78e`)

These are wording items for the manuscript pass, independent of these runs:
- **Starting-plan wording** (l. 1089, l. 2258): the rule as run requires node AND year to differ.
- **Exit-depth allowance** (l. 2191): as run it uses the largest one-cycle step, not the range ν. You chose wording only, with no recomputation.
- **The "IEEE generator data" framing** of the import condition: not supported for the DN data. The condition is the added row of Addendum 57.
- **The reference-price sentence** (l. 1309): a declared sensitivity case.
- **Table 9:** keeps its printed interval (author, 2026-12-09).

## Not confirmed

- **New cells in the tables.** No tables v5 was built and no Table 5 / Table 6 text was regenerated (Decision 2).
- **Comparator roots.** The comparators were verified by record sha256, evaluation key and their tables-v4 cell, bitwise. Their roots were not replayed in full.
- **Large files.** Working directories under `P56A/evals` and root files over ≈ 1.3 MB are hash- or size-recorded in the manifest, not committed.
- **A superseded first evaluator output.** It was uncommitted and uncited, and was moved to the session scratchpad, which may be cleared.
