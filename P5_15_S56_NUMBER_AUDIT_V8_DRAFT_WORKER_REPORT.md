# Worker Report: P5.15 S56 W-v8b, independent number audit of the supplement v8 draft and of the manuscript at Overleaf 0094530

Zero solves. The guard was armed for the whole run: `SolveProfileGuard(permitted=())`, `verify(0) == []`, with all counts 0. `pickle.load`, `pickle.loads` and `pickle.Unpickler` were blocked, and none was called.

## Blocked on Planner

Nothing blocks the task. It is complete. The Planner should rule on the following:

1. **Three values are flagged `boundary`.** Each lies within 0.01 of a unit of the last written digit from a rounding midpoint. The text equals the ROUND_HALF_UP rounding in all three cases, but the rule says to flag such values, not pass them. Options:
   - (a) accept them as written;
   - (b) print one more digit at these places.

   | # | Location | Text | Record (scaled) | Distance from midpoint | Source |
   |---|---|---|---|---|---|
   | 1 | main.tex@0094530 l.1296, Table 4, "Passive DN operation" cost (M€) | 895.0 | 895.04992 (q_best = 895,049,918.47 €) | 0.0008 units (0.08 k€ below 895.05 M€) | `data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json` (bf6dbf72…), `/per_arm_nrf/passive/q_best` |
   | 2 | s7.tex l.104, E68, Q (k€) | 664,558.3 | 664,558.2504 (gross 664,558,250.40 €) | 0.0040 units (0.40 € above the midpoint) | `t5fill_1x_v1/launches/launch_001/evals/118d66145bb44ea2_n5_y2030_p1_25_e4__settled__ev_1x/s56_cost_breakdown.json` (06452b94…), `/gross_operational_cost_eur` |
   | 3 | s7.tex l.109, E71, Q (k€) | 810,739.6 | 810,739.6498 (gross 810,739,649.81 €) | 0.0019 units (0.19 € below the midpoint) | `degr_ladder_n5_2x_v1/launches/launch_001/evals/c52b52b11d972308_n5_no_ageing/s56_cost_breakdown.json` (07c4ec53…), `/gross_operational_cost_eur` |

2. **The ν column of S7 E73 uses the credit form, but F for E73 has no credit.** This is reported, not fixed. E73 prints ν = 260.6 €, which is the range of I + Q − C over cycles 291–300. E73's F is I + Q, and the range of I + Q is 327.2 €. The printed value equals the record (`degr_ladder_n5_eval.json` `/rows/n5_cycling_only_notv/V/S` = 260.608, with `S_noTV` = 327.161), so the audit verdict is `match`. Is this the intended convention for the no-credit rows? E54–E58 probably follow the same pattern; they are carried rows and I did not audit them.

3. **S8 D36 and S9 Table S18 use different V forms for no-credit quantities.**
   - S8 D36 (no-credit net saving of the cycling-only re-optimised plan against no storage) prints V = 429.9, the credit form. The no-credit form would be 496.5.
   - Table S18 rows 4–5 print the no-credit form (918.9 and 882.7). In the credit form they would be 852.4 and 745.4.
   - All four classes are the same under either form. Which form should D36 use?

## Task received

W-v8b (TASKS.md line 956) asks for an independent number audit, with every value recomputed from the primary records. The verifier `verify_supplement.py`, the writers `supp6_*.py` and `gen_supplement.py`, and the draft's record JSON were not used as a source of truth; none of them is opened by the script. The scope:

- **The draft supplement** `manuscript_review/supplement_v8_draft_0094530/`:
  - (a) every number in S9;
  - (b) the S7 rows E67–E73;
  - (c) the S8 rows that are new relative to v7 (Δ, V, class);
  - (d) the Figure S2 data (1× = 2 × v7, multiplier 2.0);
  - (e) 20 carried S7/S8 numbers, drawn with a fixed seed, compared with v7.
- **The manuscript** at Overleaf 0094530: every number in Tables 4–7 and C.1–C.5, and in the text of §§4.1–4.7, the Abstract, the Highlights and the Conclusions.

## Changed

- **Commit:** see the commit hash in the hand-off message. It stages these files by name:
  - `p515_s56_number_audit_v8.py` (new; sha256 `374e99b2c7d3f2aaf424c4c4222399c0b2ec602ef2dc69c8f17d6ef63bb537af`)
  - `data/SRP1/Results/P515S56/number_audit_v8_draft/audit.json` (sha256 `d9be75618935c00c9d9eac7ae1d11032ed426e77e4e19f453aaaa7c5cfc374b5`)
  - `data/SRP1/Results/P515S56/number_audit_v8_draft/audit.csv` (sha256 `ae4f4a14860d31da888fd3e7070c22f876c00d2e33ad03fc3fbb4f35ac625530`)
  - `data/SRP1/Results/P515S56/number_audit_v8_draft/run_stdout.log` (909839d7…)
  - `data/SRP1/Results/P515S56/number_audit_v8_draft/run_stderr.log` (0 bytes, e3b0c442…)
  - `data/SRP1/Results/P515S56/number_audit_v8_draft/SHA256_INVENTORY.txt`
  - this report.
- **Nothing else was modified.** That includes the draft, the writers, the tables, the figures, the records, the manuscript clone (read only with `git show 0094530:main.tex`), TASKS.md and REVISION_CONTEXT.md.
- **Run provenance:**
  - main.tex text sha256 `7e14141e9eaf260a134a2a1a7aad5b50834689ab2ce9b1d6dd9e47bf6c8afaf6`;
  - draft s9.tex `b9f08c86…`, s7.tex `52f7e7da…`, s8.tex `eda32750…`, s1.tex `ded0a0b6…`;
  - git HEAD at the run: 0d675b46;
  - `audit.json` lists the sha256 of all 285 files the run read, under `reads`.

## Found

### Counts per verdict per object

| Object | match | mismatch | boundary | no-source |
|---|---|---|---|---|
| Manuscript @0094530 (Abstract, Highlights, §4 incl. Tables 4–7, Conclusions, Tables C.1–C.5) | 285 | 0 | 1 | 0 |
| Supplement S9 (text, captions, Tables S15–S19 of the draft numbering) | 159 | 0 | 0 | 0 |
| Supplement S7 rows E67–E73 (cost and terms tables, plan, setting, multiplier) | 96 | 0 | 2 | 0 |
| Supplement S8 new rows (28 rows from `s12_location_changes.csv`: Δ, %, V, class) | 87 | 0 | 0 | 0 |
| Figure S2 data (d) | 7 | 0 | 0 | 0 |
| Carried sample vs v7 (e) | 20 | 0 | 0 | 0 |
| **Total** | **654** | **0** | **3** | **0** |

- **Mismatches:** none.
- **No-source items:** none.
- **Boundary items:** the three in "Blocked on Planner" item 1.

### Coverage

The script tokenises every numeric token in the audited regions:
- in main.tex: abstract, highlights, Section 4, Conclusions, and the C.1–C.5 floats;
- in s9.tex: the whole part.

Each token must be one of three things, or the run fails:
- (i) an audited item;
- (ii) a listed label/descriptor (151 tokens, each with its reason): price-level labels, discount-rate row labels, period and year labels, node labels, E/D row references;
- (iii) LaTeX structure (49 tokens: `tabcolsep`, `multicolumn`, `cmidrule`, `includegraphics` widths, `\boldsymbol{0}`, `\ref` labels). I listed all 49 and checked them by eye.

Unclaimed tokens: 0. Anchor errors: 0.

For the S7 and S8 rows, the audit reads the cells of each named row. Plan-descriptor tokens (1 MVA, 4 MWh, node 5, 2030, and the 1.25 MVA / node 9 / reference-unit labels) are audited as claims against the plan labels. The selected plan is confirmed by `phase2x_ev_v3/phase_results.json` (`chosen_label` n5_y2030_p1_e4), and "no storage at half the prices" by `phase1x_ev_v1/phase_results.json` (`chosen_label` x0).

### Positive control

The script copied s1/s7/s8/s9.tex and `git show 0094530:main.tex` into a temporary directory, then perturbed two values:
- Table S17, no-aging net saving without credit: 323.3 → 323.4;
- Table 5, selected-plan net saving without credit: 131.8 → 131.9.

It then ran the same audit on the copies in a subprocess.
- **Result:** exactly two new mismatches, `S9.T17…A` (text 323.4, record 323.3) and `MS.T5.nsnc.0` (text 131.9, record 131.8). The three boundary items were unchanged. `ok: true`.
- The temporary directory was removed afterwards. The subprocess also passed `verify(0)`.

### Recorded predictions against outcomes

The task named no numeric predictions. The values the task listed explicitly are below as text vs record. All are `match`:

| Item | Text | Record |
|---|---|---|
| Part C operating savings, no aging / cycling only / C&C (k€) | 1,268.0 / 1,174.9 / 1,076.0 | 1,267.96 / 1,174.86 / 1,076.00 |
| No-credit net saving (k€) | 323.3 / 229.5 / 131.8 | 323.29 / 229.45 / 131.81 |
| Net saving with credit (k€) | 529.5 / 362.8 / 182.4 | 529.55 / 362.80 / 182.40 |
| Cycling-only reduction | 7 % | 7.34 % |
| Further reduction from calendar aging | 8 % | 7.80 % |
| Total reduction | 15 % | 15.14 % |
| Net saving as share of investment | 19 % | 19.31 % |
| Avoided flexibility at node 5 / other ADNs | 38 % / 62 % | 38.18 % / 61.82 % |
| Reference-unit reduction | 21 % | 20.93 % |
| Coordination benchmark | 12.2 % | 12.20 % |

- 0.75× values (C.1, Table 7, §4.4, Table S19), in k€:
  - selected plan −49.6 (record −49.618);
  - 1.25 MVA −61.5 (−61.496);
  - node 9 −60.9 (−60.900);
  - reference unit −36.6 (−36.642);
  - F(0) 749.4 M€ (749.410).
- Part C time, 2.4 h:
  - eval JSON `/predictions_scored/T/launch_wall_h` = 2.4194;
  - queue-log bracket from launch 001 start to exit = 2.4206 h.
- §4.5 counts and times, recomputed from the launch records listed in `ms_accounting_v2.json` block a and from each launch's evaluation records:
  - 110 evaluations, 30 runs, 106.6 h (106.645);
  - 4 evaluations, 4.4 h (4.409);
  - 3 evaluations, 2.4 h;
  - 52 distinct plans in 30.3 h (30.331) at 1×;
  - 24 plans in 9.3 h (9.335) at 0.5×;
  - 300 cycles;
  - 2.0–2.7 h (min/max child time over the 63 settled expected-profile evaluations: 2.012 / 2.719);
  - up to five in parallel (maximum evaluations per launch: 5);
  - 18–20 h (scenario-set child time 17.99–19.73 h);
  - about 16 GB (mean child peak RSS 16.455 × 10⁹ B);
  - 12 cores and 32 GB (`hw.memsize` 34,359,738,368 B = 32 GiB);
  - 2×10⁻⁷ and 2×10⁻⁶ (2.096×10⁻⁷ and 2.009×10⁻⁶ from `step4_calib_v2`).
- M€ values:
  - 90.9, 653.9, 744.8, 241.2, 812.0 and the C.1 F(0) row: all match;
  - 1.27 and 0.94, 1 M€ budget, 1.04 at 0 %: all match;
  - 895.0 is flagged `boundary` (see above).

### Supplement checks (d) and (e)

- **(d) Figure S2 data.**
  - In `S1_market_scenarios.csv` of the draft zip `SRP1_supplement_v8_draft_c05ebdab.zip`, every flexibility row equals exactly 2 × the v7 zip value (`SRP1_supplement_v7_5982b57c.zip`): 384/384 hourly cells for 2025 and 768/768 for 2030/2035. Every energy row is identical to v7, and probabilities are equal. The new `price_level` column reads `1x` on the flexibility rows. The 2025 Spring expected h00 is 97.80.
  - Every 1× record used in this audit has `flex_price_multiplier` = 2.0, in both `evaluation_record.json` and the cost-breakdown read-back. That covers 13 evaluations, including Part C and the scenario set.
  - The s1.tex text says the base prices are the profiles × 2.
- **(e) Carried sample.**
  - Sampling: `random.Random(20261212).sample(population, 20)`.
  - Population: 809 cells. These are the numeric cells of carried S7 rows E1–E66 (all three tables), plus the Δ and V cells of carried S8 rows, mapped to their v7 number by `s12_location_changes.csv`.
  - Result: 20/20 equal to v7.
  - **A full diff of all 809 cells is also in `audit.json` → `carried_sample.full_diff`** (see Unexpected findings 3).

## Files inspected

- **Manuscript:** `git -C manuscript/6a67305f25e8348fb71380c3 show 0094530:main.tex`, read-only.
- **Draft:** `manuscript_review/supplement_v8_draft_0094530/{s1,s7,s8,s9}.tex` and the draft zip.
- **v7:** `manuscript_review/supplement_v7/{s7,s8}.tex` and the v7 zip.
- **Location map:** `manuscript_review/supplement_v8_evidence/s12_location_changes.csv`.
- **Primary records:** 35 evaluation directories. In each, the script read `s56_cost_breakdown.json`, `component_levels_terminal.json`, `per_cycle_record.jsonl` (last 10 lines) and `evaluation_record.json`. The directories are listed in the script's `EVD`.
- **Evaluation-level records:**
  - `degr_ladder_n5_eval.json` (80412e35…): PR, A, G, k*, gates, T;
  - `t5fill_eval.json` (1e2f8efc…).
- **Derived records**, read at their source keys:
  - `tv_repricing_v1/v2`;
  - `phase2x_notv_v1_eval/fixed_plan_eval.json`;
  - `discount_repricing_v1`;
  - `fixed_plan_tests_v2`;
  - P515S53 `report_v3.json`, `w130_benchmark_addendum.json`;
  - P515S55 `a89_w184_w185_claims.json`;
  - `step4_calib_v2`.
- **Accounting and launch records:**
  - `ms_accounting_v2.json` (ef57b18e…);
  - every launch record it lists, and their evaluation records;
  - `ms_accounting_v1.json` for hardware;
  - the Part C queue log.
- **Figures and configuration:**
  - `ms_figures_v3/fig_b2_daily_displaced.csv`;
  - `SRP1_ESS_Params.json`, `SRP1.json`, the four `*_2025.json` case files (108 buses), `definitions.py`;
  - `manuscript_tables_v5/tables.json`, for R and BAND only.

## Files modified

None. The new files are listed under Changed.

## Changes made

- **New harness `p515_s56_number_audit_v8.py`.** It follows the `p5*.py` convention, imports no production module, and arms the guard before any other project import.
- **Value sources.** Every audited value is recomputed from the primary records:
  - F = I + gross − TV, and F = I + gross where `s56_terminal_value_in_objective` is False;
  - net saving = F(0) − F(x);
  - no-credit net saving = F(0) − (I + gross) of the re-optimised no-credit evaluation;
  - avoided DN and TN costs = x0 − plan, summed over the weighted DSO `flexibility_cost_internal` and TSO `generation_cost` blocks;
  - ν = max − min of I + gross − TV over the last 10 cycles of `per_cycle_record.jsonl` (equal to the recorded S for all 12 evaluations, abs diff 0.0);
  - V = ν_a + ν_b + |PR_a − PR_b| + G_a + G_b;
  - classes follow the rules stated in `audit.json` `rules`;
  - C.5 horizon averages use weights (1.02)^−(y−2025), from SRP1.json.
- **Rounding.** `Decimal(repr(x)).quantize(10^-nd, ROUND_HALF_UP)`, with nd = the number of decimals written. A value is `boundary` if it lies within 0.01 of a unit of the last written digit from a midpoint.
- **Output.** One entry per value: location, line, text value, record value, rounded value, source path, sha256 and key, rounding rule, verdict.

## Commands / experiments run

- Trial runs into the scratchpad. These fixed anchors, a `\&` normalisation in the string comparison, and the C.5 recomputation (it now uses operating savings without the credit, and PV-weighted EFC/AE computed directly rather than read from `degr_ladder_2x_eval_v2`).
- Final run, attached, with both streams captured:
  `/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python p515_s56_number_audit_v8.py --out data/SRP1/Results/P515S56/number_audit_v8_draft > …/run_stdout.log 2> …/run_stderr.log`
  It returned rc = 0 with empty stderr. The run includes the positive control.

## Results

See Found.

## Validation

- **The code runs:** rc = 0, `verify(0) == []`, pickle counts 0.
- **The audit is complete:** coverage has 0 unclaimed tokens and 0 anchor errors.
- **The audit detects errors:** the positive control caught both perturbations and nothing else changed.
- **Cross-checks:**
  - recomputed ν equals the recorded S in all 12 evaluations;
  - cost-breakdown `total_planning_cost_eur` equals I + gross − TV to 0.0 in all 35 evaluations;
  - the TSO + DSO split sums to the benchmark difference within 9×10⁻⁸ €;
  - the Table 4 curtailment rows come from the lowest-cost start of each arm (best_start: price_taker `warm_from_certified`, passive `perturbed`), which matches the variants used.

## Unexpected findings

1. **S7 E73 ν form.** See Blocked item 2.
2. **V forms differ between S8 D36 and Table S18.** See Blocked item 3.
3. **Carried changes from v7 to v8**, found by the full diff and not in the 20-cell sample:
   - S7 E64, E65 and E66, terms table column 5 (Π), now reads `n.c.`; v7 had 2,534.1 / 2,729.8 / 4,706.9.
   - Seven S8 class cells are reworded, e.g. `indistinguishable` → `not significant (indistinguishable)` and `unresolved` → `not significant (unresolved)`. The rows are D20, D58, D82, D85, D86, D87 and D88.
   - These look like intended v8 changes. I did not verify them against a record.
4. **Memory units.** "32 GB" is 32 GiB (34.4 × 10⁹ B). "About 16 GB" is decimal GB (16.46 × 10⁹ B, which is 15.3 GiB). The two figures in §4.5 therefore use different units.
5. **The 1.5× net savings are close.** At 1.5×, the 1.25 MVA alternative is 1.19 k€ below the selected plan (407.2 vs 408.4). §4.4 says only "the highest among the four fixed plans", which is true numerically; the difference is below R.

## Remaining issues

The three boundary items and the two ν/V-form questions need Planner rulings.

## Not confirmed

- **Values read at their source key, not recomputed.** Recomputing them would mean re-implementing a repricing:
  - terminal-credit conventions (ii)–(v): `tv_repricing_v1/v2`, `phase2x_notv_v1_eval/fixed_plan_eval.json`. The (iii) and (v) re-optimised values use the arithmetic no-credit re-optimised saving + (fixed-dispatch credit − fixed no-credit), which is recomputed here;
  - discount-rate rows: `discount_repricing_v1`;
  - I(2025) = 1.27 M€: `fixed_plan_tests_v2`;
  - coordination benchmark values: P515S53/P515S55 reports;
  - calibration e_b: `step4_calib_v2`.
- **Not recomputed from model files:** PR, A, G, k* and the gates. They were read from `degr_ladder_n5_eval.json` and `t5fill_eval.json`.
- **Table S19 classes (0.75×)** were checked against the |Δ| ≥ R + 3 k€ rule only. I did not recompute V, A or the gates for the 0.75× pairs, because no evaluation-level terms record for `ladder_1p5x_v1` was in the planner's list; I did not search for one. The S8 rows D46 and D75–D77 are carried rows, checked only through the v7 full diff.
- **Not audited:** carried S7 rows E54–E58 (the possible same ν-form pattern), the Appendix C text outside the tables, and S1–S8 text outside the named rows. All are outside the stated scope.
