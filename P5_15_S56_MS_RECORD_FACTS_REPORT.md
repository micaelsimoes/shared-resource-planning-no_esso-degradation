# P5.15 S56 manuscript pass, Q-C: run records and accounting (items 3, 6, 7d, 7e, 9, 10)

Read-only and zero solves. Every count and hour below is computed from launch records and
evaluation records by `p515_s56_ms_accounting.py`, not taken from prose.

- **Output:** `data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json`, sha256 `57615279…`.
- **Checks:** 31/31 passed.
- **Guard:** `SolveProfileGuard(permitted=())`, `verify(0)` passed; `pickle.load` and `pickle.loads` were blocked and called 0 times.

Throughout, "child wall" means `evaluation_record.json` → `wall_time_s.child_process_s`. Concurrency is the
number of S56 children running at the same moment. It is derived from each child's `launch.json` `started_utc` plus its child wall, and
reported as both the maximum and the time-weighted mean over that child's lifetime.

## Blocked on Planner

None. Two wording points, for the Planner to rule on in the manuscript (not blocking):

1. **Item 6.** The 653,873.7 k€ benchmark is the **single-scenario SRP1 case (= draw 0 of the 3×3) at
   1× prices, run with the earlier W101 coordinated configuration.** It is not the S56 EV instance
   (the 3×3 scenario mean). The S56 1× x0 EV value is a different number: F_set = 665,242,478.81 €.
   Text that sets the benchmark beside the EV tables has to name its instance.
2. **Item 9.** The "step 3 centralized comparison" is on the **SP 3×3 instance at x0 (no storage),
   case-file prices (1×), α = 0, on 1–2 blocks.** It is not on the settled 2× evaluations. The
   storage comparator, step 5, was never run. The old 2025 four-day check also applies only to the
   single-scenario 1× x0 coordinated cell, not to the S56 numbers.

## Changed

- New zero-solve stdlib script `p515_s56_ms_accounting.py` (sha256 `6f2b2d19…`). It imports production only for
  `gate_result_io` and the guard. It writes with `'x'` mode and refuses to overwrite.
- New output files:
  - `data/SRP1/Results/P515S56/ms_accounting_v1/ms_accounting.json`;
  - logs `ms_accounting_v1_stdout.log` (`f892c5a9…`) and `ms_accounting_v1_stderr.log` (empty);
  - `ms_accounting_v1_manifest_sha256.json` and its two logs.
  - The failed first attempt's logs are kept as `ms_accounting_v1_attempt1_{stdout,stderr}.log`. That
    attempt's stderr holds a `gate_result_io.StringFlagError`: the summary had serialised `tv_in_objective` as the text `"True"`.
    The writer refused it, so no data was written. The fix keeps booleans typed and serialises before creating the directory.
  - A second, superseded successful run was moved, not deleted, to the session scratchpad outside the repository.
    It had counted 10 P56A IPOPT working directories as evaluation directories in item 10.
- The run's `git_head` is `6aed9aa4`. Other Workers committed between the run and this report. No
  tables, TASKS.md, REVISION_CONTEXT.md, harness or production file was edited.

## Found

### Item 3: measured wall-clock time per evaluation (confirmed, with values)

**EV settled to K = 300:** 63 evaluations; child wall **2.012–2.719 h**, median 2.482 h, mean 2.480 h.

Grouped by price level and by the maximum concurrency at which each evaluation ran (`item3.groups`):

| price | max concurrency | n | child wall (h) | median | families |
|---|---|---|---|---|---|
| 2× | 5 | 35 | 2.364–2.719 | 2.527 | pilot, phase v2, phase v3, no-TV |
| 2× | 4 | 4 | 2.458–2.565 | 2.511 | phase v2 |
| 2× | 2 | 4 | 2.135–2.353 | 2.311 | pilot (launch 2), degradation ladder |
| 2× | 1 (alone) | 2 | 2.012–2.132 | 2.072 | phase v2, phase v3 |
| 1× | 5 | 5 | 2.507–2.589 | 2.548 | 1× confirmations |
| 1× | 3 | 3 | 2.179–2.475 | 2.338 | 1× phase (settled pool) |
| 1.5× | 5 | 5 | 2.323–2.495 | 2.451 | price ladder |
| 3× | 5 | 5 | 2.289–2.470 | 2.418 | price ladder |

The time-weighted mean concurrency lies between 4.67 and 5.00 for every evaluation in a 5-way group.

**Exit evaluations** (production certification stop), for completeness:

- 2×: 21 evaluations, 0.950–1.389 h, cycles 119–185.
- 1×: 23 evaluations, 0.549–0.776 h, cycles 79–88.

**SP runs** (`item3.sp_runs`; each launcher's `batch_info.max_concurrent_observed` = 1, and no other S56 child overlapped any of them):

| run | started (UTC) | child_process_s | h | parent view (s) | peak child RSS |
|---|---|---|---|---|---|
| x0 | 2026-11-30 11:55 | 64,763.42 | 17.99 | 64,789.40 | 16.51 GB |
| n5_y2030_p1_e4 | 2026-12-01 10:15 | 69,167.46 | 19.21 | 69,191.48 | 16.41 GB |
| n7_y2025_p0.25_e1 | 2026-12-02 07:52 | 71,017.17 | 19.73 | 71,041.46 | 16.45 GB |

- All three ran at K = 300 with the stop disabled and status `certified`, alone on the machine.
- The SP smoke run (x0, cap 3) took 1,752 s; it is excluded from the manuscript totals.

**Discrepancy with the question's wording:** none. Note that the EV range mixes concurrency levels. The low end (2.01 h) is an
evaluation that ran alone, while almost all manuscript EV values ran 5-way.

### Item 6: coordination benchmark (confirmed: draw 0 at 1×; curtailment is not probability-weighted in effect, but see the note)

The record is `data/SRP1/Results/P515S53/w116_benchmark_nrf/report_v3/report_v3.json` (sha256 `bf6dbf72…`).

**Values:**

| quantity | value | source key |
|---|---|---|
| coordinated Q (k€, rounded) | 653,873.7 | `coordinated_q_eur` |
| coordinated Q (€) | 653,873,702.1876609 | `coordinated_q_eur` |
| price-taker NRF, best of 3 starts (€) | 744,770,310.59 | `price_taker_q_best` |
| passive NRF, best of 3 starts (€) | 895,049,918.47 | `passive_q_best` |
| benefit (€) | 90,896,608.40 (13.90 %) | — |
| coordinated band (€) | 71,926 | — |

- The coordinated Q is settled cell `d110bd1a5977df1e_x0` (W101 continuation), certified at cycle 181.
- Its record is `…/w101_srp1_continuation/campaign_s53_w101_srp1_cont_x0/evals/d110bd1a5977df1e_x0/evaluation_record.json` (sha256 `c08fa433…`).
- Objective convention: gross_operational_cost, settlement excluded.

**Draw 0 at 1×.**

- The coordinated cell's record has `flex_price_multiplier` null, `derived_instance` null and
  `case_file` `data/SRP1/SRP1_params.json` (sha256 in child `dbfdb2a0…`). These are case-file prices, i.e. 1×.
- The benchmark spec `frozen_s53_benchmark_spec_v5_bca69f97.json` does not mention a price multiplier.
- `data/SRP1/SRP1.json` declares 1 market scenario and 1 operation scenario for every network (lines 17, 24, 32, 40 and 49).
- The single SRP1 scenario equals row 0 of the S56 3×3 draws, compared as float64 bytes, for **7,728/7,728 arrays**
  (2,576 per year). Source: `instances_v1/build_instances.json` → `gates.a_prefix.checksum_point`.

**Curtailment weighting.** Source: `uncoordinated_benchmark.py` (sha256 `45d1c09d…`).

- The module refuses any run with more than one scenario (l. 264, `require_single_scenario`).
- The curtailment report (l. 1267 onwards) reports three measures:
  - € at 1 €/MWh, block-weighted (years × days × discount);
  - `mwh_day_weighted` (years × days, undiscounted; l. 1280);
  - the representative-day sum.
- The formula does multiply by `prob_market × prob_operation` (l. 1277). With one scenario of each kind, that factor is the single scenario's probability.
- **Not confirmed:** the factor's numeric value is not stored in the report, so this pass did not read it from a record.
- Coordinated curtailment is 589.43 € at 1 €/MWh, or 660.65 MWh day-weighted. Price-taker NRF phase A is 807,258–808,226 MWh day-weighted.

**Discrepancy with the question's wording:**

- "Single realization (draw 0) at 1×" is confirmed.
- The run is the earlier W101 configuration on the SRP1 single-scenario case, not an S56 EV or SP evaluation.
- "Not probability-weighted" is true only in effect. The code applies the scenario probability, and only one scenario exists.

### Item 7(d): size-ladder units (confirmed, 18 + 4 per price level)

Sources: `phase2x_ev_v3/phase_spec_600bbceb.json` (2×) and `phase1x_ev_v1/phase_spec_feb487b7.json` (1×), under `item7`.

**Screen (18).** The labels are identical in the 2× specs v1/v2/v3 (`de4e947e`, `18a224d1`, `600bbceb`) and the 1× spec (checked).
The screen covers nodes 5, 7 and 9 × years 2025, 2030 and 2035 × **0.25 MVA**, each with either **1.0 MWh (4 h)** or **0.5 MWh (2 h)**.
I(x) depends only on the year and the size:

| year | 0.25 MVA / 1.0 MWh | 0.25 MVA / 0.5 MWh |
|---|---|---|
| 2025 | 317,957.01 € | 191,018.17 € |
| 2030 | 236,168.02 € | 141,882.02 € |
| 2035 | 197,989.52 € | 118,945.62 € |

**Ladder (4).**

- **2×** (spec v2 ladder plans, carried unchanged into v3; best duration 4 h; node-years (5, 2030) and (9, 2030)):
  - `n5_y2030_p0.5_e2` (0.5 MVA / 2 MWh, I = 472,336.04 €);
  - `n5_y2030_p1_e4` (1 MVA / 4 MWh, I = 944,672.09 €);
  - `n9_y2030_p0.5_e2`;
  - `n9_y2030_p1_e4`.
- **1×** (best duration 2 h; node-years (9, 2030) and (5, 2030)):
  - `n9_y2030_p0.5_e1` (0.5 MVA / 1 MWh, I = 283,764.04 €);
  - `n9_y2030_p1_e2` (1 MVA / 2 MWh, I = 567,528.09 €);
  - `n5_y2030_p0.5_e1`;
  - `n5_y2030_p1_e2`.
- Excluded as inadmissible: the 2025 1 MVA / 4 MWh points (I = 1,271,828.03 € > B = 1,000,000 €).

**Discrepancy:** none. The ladder differs between the price levels because each ladder is built from that level's best screen duration.

### Item 7(e): N_max or machine-time ceilings (confirmed as "machine-time ceilings only")

**No evaluation count is declared.**

- Both phase specs carry `n_max_note`: "no evaluation count is declared for the phase: the author's 120 h
  [60 h at 1×] ceiling is its budget". The note is written by `p515_s56_search_driver.py` l. 2994–2996.
- Each sub-search is given `n_max_sub` = 37,042, which is the domain size and is labelled non-binding.
- The ceilings are `ceiling_h` 120.0 for 2× and 60.0 for 1×.
- **Used:**
  - 2×: 17.989 h (v2) + 7.423 h (v3) = **25.41 h of 120**; the pilot is outside the phase;
  - 1×: **6.74 h of 60**; the confirmations are outside the phase.

**Evaluations each search actually used.** Source: `phase_results.json` → `report.candidates[i].poll_report` and `report.search_report`.

| phase | evaluations_requested | candidate 1 (n5_y2030_p1_e4) poll | candidate 2 (unit) poll | search from best |
|---|---|---|---|---|
| 2× v2 | 41 | budget 9, N = 10, 0 moves | budget 10, N = 22, 0 moves; stopped `not_settled` for review | — |
| 2× v3 | 11 | budget 0, all from cache | budget 11, N = 22 | budget 0; final poll 10/10 from cache; 0 moves |
| 1× | 26 (screen + ladder + x0 + pool) | — | — | budget 0; final poll 18/18 from cache |

**Discrepancy:** the question offers two options. The record answers "ceilings only". N_max exists in code only as a
non-binding domain-size placeholder.

### Item 9: numerical record for Appendix C (confirmed / corrected as marked)

**Evaluations and machine hours per family.** Source: `summaries` and `item9_totals`. Launch hours are the sum of launch walls, and
match `phase_results.hours.cumulative_h` exactly for every phase-path family (checked). Child hours are the sum of child walls.

| family | launches | evaluations run | exit / settled | launch h | child h | concurrency | dates (UTC) |
|---|---|---|---|---|---|---|---|
| EV 2× pilot | 2 | 7 | 0 / 7 | 4.920 | 16.888 | 5, then 2 | 11-24 |
| EV 2× phase v1 | 0 | 0 | spec only | — | — | — | — |
| EV 2× phase v2 | 10 | 41 | 21 / 20 | 17.989 | 72.457 | 2–5 | 11-24 → 11-25 |
| EV 2× phase v3 | 3 | 11 | 0 / 11 | 7.423 | 27.985 | 5, 1 | 11-25 → 11-26 |
| EV 1× phase | 7 | 26 | 23 / 3 | 6.744 | 23.169 | 1–5 | 11-26 |
| EV 1× settled confirmations | 1 | 5 | 0 / 5 | 2.591 | 12.740 | 5 | 11-27 |
| price ladder 1.5× | 1 | 5 | 0 / 5 | 2.497 | 12.172 | 5 | 11-27 |
| price ladder 3× | 1 | 5 | 0 / 5 | 2.473 | 12.015 | 5 | 11-27 |
| no-TV 2× | 1 | 5 | 0 / 5 | 2.694 | 12.563 | 5 | 11-27 |
| degradation ladder 2× | 1 | 2 | 0 / 2 | 2.355 | 4.683 | 2 | 12-03 |
| SP 2× (three runs) | 3 | 3 | 0 / 3 | 56.961 | 56.930 | 1 | 11-30 → 12-03 (63.70 h calendar) |
| **manuscript total** | **30** | **110** | 44 / 66 | **106.645** | **251.601** | | |

Outside the manuscript total:

| family | launches | evaluations run | launch h | child h | notes |
|---|---|---|---|---|---|
| SP smoke | 1 | 1 | 0.496 | 0.487 | — |
| step 4 main | 2 | 8 | 1.655 | 5.419 | production stop; concurrency 4 |
| calibration v5 | 2 | 2 | 3.969 | 3.959 | V-1 to caps 140 / 320, alone |

No two launches of different families overlap (`cross_family_launch_overlaps` = []).

**Cached or served values, not run in the family that reports them:**

- In the 2× screen, x0 and the unit are served as the exit view of the pilot's settled records. In v3, all 21 rows come from cache.
- The 2× v3 poll has 11 cache hits; the v3 search's final poll is 10/10 from cache.
- The 1× search's final poll is 18/18 from cache.
- The 1× confirmations take their x0 reference from cache.
- The degradation ladder takes x0 and the baseline unit from the pilot records.

**Hardware.**

- Mac Studio Mac14,13, Apple M2 Max, 12 cores (8 performance + 4 efficiency), 32 GB. This was read now; the launch
  records give `hw_memsize_gib` 32.0 for all 27 phase and pilot launches at run time. The 8 launcher-path launches (SP, step 4, calibration) do not record it.
- macOS 27.0 (26A428), read now.
- All 121 evaluations had thread caps of 1 (OMP, MKL, OpenBLAS, vecLib, NumExpr) and `/usr/local/bin/ipopt`.
- 117 of them have P56A logs reading "Ipopt version 3.14.18, running with linear solver ma97". The other 4 (SP smoke and the three SP runs) have no P56A directory on disk locally.

**Step 3 centralized comparison** (corrected: it is not a comparison at a settled S56 evaluation point).

- Setting: x0 (no storage), SP 3×3 instance `SRP1__s56_srp1grid_3x3.json` (scenario checksum `73d0a230…`), α = 0, case-file (1×) prices, ω = 1/9.
- Objective convention: gross, settlement weight 0, € per representative day.
- Source runs:
  - `step3_central_v1/run_v1/central_ms_x0_results.json` (`724b7643…`; 22 single solves, 311 s, 2026-11-23);
  - `step4_diag_v1/run_v1/step4_diag_results.json` (`d4e023be…`; 585 s);
  - `step3_v3/run_v1/step3_v3_results.json` (`7498f38b…`).

C_central per day:

| block | w_b | C_central (€/day) | status |
|---|---|---|---|
| 2025\|Winter | 455 | 175,188.67875 | complete |
| 2035\|Summer | 373.258 | 153,017.21416 | complete |
| 2025\|Summer | 455 | 185,674.155753 | merged-only, incomplete (scenario 12 not optimal); reported, not deciding |

**ADMM agreement against the central value.**

- Source: calibration v5, `step4_calib_v2/calib_evaluation_20261130T082247.json` (`20d4b064…`).
- e_b = Q_b − w_b·C_central, in € of total discounted cost.

| block | K_old | e_b at K_old | cap | e_b at cap | per day | relative |
|---|---|---|---|---|---|---|
| A 2025\|Winter | 46 | −1,129.86 | 140 | +16.71 | 0.037 | 2.1e-7 |
| B 2035\|Summer | 107 | +110.13 | 320 | +114.74 | 0.307 | 2.0e-6; last ten values still rising |
| B 2025\|Summer (merged-only) | 107 | +340.96 | 320 | +20.26 | 0.045 | 2.4e-7 |

**Step 5** (the storage comparator) has not been run. Searched:

- the TASKS.md step 5 line, which is unchecked;
- `data/SRP1/Results/P515S56/` for any step-5 root;
- the repository root for any step-5 script;
- `git log` messages;
- the step-4 report, which lists step 5 as projected only.

**Old 2025 four-day centralized check** (corrected: it does not apply as-is).

- Run: `P515S55/central_check/run_v1/central_check_results.json` (`e512da81…`), spec `frozen_central_check_spec_v1_0e00f6a8.json`, 2026-11-16.
- It compared x0 on the single-scenario SRP1 case at 1× against the W101 certified models.
  The models are `certified_models.pkl`, `99ab1070…`; the comparator is `component_levels_terminal.json`, `033c1e7e…`. Only the 2025 days were compared.
- Differences per day:

| day | € per day | in bars |
|---|---|---|
| Spring | +0.125 | 0.14 |
| Summer | −0.016 | — |
| Autumn | −0.001 | — |
| Winter | −0.011 | — |

- It therefore backs the benchmark's coordinated x0 cell (item 6). It does not back the S56 EV or SP 2× storage values.

### Item 10: supplement list (confirmed; full list in `ms_accounting.json` → `item10`)

- **Tables:** `manuscript_tables_v4/tables.json` (sha256 `026cd620…`, committed at `69780ced`).
- **Direct inputs:** 44 files. Every one is on disk with its recorded sha256 (sha256 now = sha256 in tables v4) and git-tracked.
- **Evaluation directories:**
  - 18 are named by table cells;
  - 111 are referenced through the inputs;
  - every one holds an `evaluation_record.json`, all 111 git-tracked, each with its sha256 and its cost breakdown's sha256 listed.
- **IPOPT working directories:** 10 P56A directories are referenced (degradation ladder and SP, precheck and run). They are not
  evaluation records. 4 are on disk and 6 are absent locally (the SP ones), and none is committed. They are covered only by the hash records in their inputs.

Direct inputs (sha256 prefix shown; paths relative to `data/SRP1/Results/` unless they start with `data/`; all tracked):

| input | sha256 | bytes |
|---|---|---|
| `P515S56/sp2x_v1/compare_n7_three_run/sp_compare.json` | 7f4bdc8707d1f4b3 | 72,004 |
| `P515S56/tv_repricing_v2/tv_repricing_v2.json` | af1c9c2e3d6af8fc | 1,502,441 |
| `P515S56/ladder_1p5x_v1_eval/fixed_plan_eval.json` | 5542e635e126d5ee | 20,465 |
| `P515S56/ladder_3x_v1_eval/fixed_plan_eval.json` | fe07a295c39c3ebe | 13,870 |
| `P515S56/phase1x_ev_v1/launches/launch_007/evals/cad9c4b0c8e61a8a_x0__settled__ev_1x/s56_cost_breakdown.json` | a6e9ac1ee9e0fe6c | 15,912 |
| `P515S56/phase1x_ev_v1/launches/launch_007/evals/353293e6343e38d7_n7_y2025_p0_25_e1__settled__ev_1x/s56_cost_breakdown.json` | 1b1579d367f4d64a | 32,785 |
| `P515S56/ladder_1p5x_v1/launches/launch_001/evals/c2129c3a1c88c764_x0__settled__ev_1p5x/s56_cost_breakdown.json` | 580aeb92d3323953 | 15,903 |
| `P515S56/ladder_1p5x_v1/launches/launch_001/evals/e4a039e020416892_n7_y2025_p0_25_e1__settled__ev_1p5x/s56_cost_breakdown.json` | 1027f2e9befda339 | 32,775 |
| `P515S56/ladder_1p5x_v1/launches/launch_001/evals/97c566bdd82ce67d_n5_y2030_p1_e4__settled__ev_1p5x/s56_cost_breakdown.json` | 890a2a893496d7ad | 27,197 |
| `P515S56/ladder_1p5x_v1/launches/launch_001/evals/9da620c69a76cb21_n5_y2030_p1_25_e4__settled__ev_1p5x/s56_cost_breakdown.json` | 6112fdc80823a8e2 | 27,176 |
| `P515S56/ladder_1p5x_v1/launches/launch_001/evals/d5cbc10e508a5d63_n9_y2030_p1_e4__settled__ev_1p5x/s56_cost_breakdown.json` | b9c1c19b32d7ddc5 | 27,186 |
| `P515S56/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1/s56_cost_breakdown.json` | 8e8a92c5b0ca4289 | 15,913 |
| `P515S56/pilot_ev_v1/launches/launch_001/evals/fe40736832cfbdba_unit_i1/s56_cost_breakdown.json` | 6d0bd24eae95c741 | 32,748 |
| `P515S56/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x/s56_cost_breakdown.json` | 639364a80c8ffd50 | 27,198 |
| `P515S56/phase2x_ev_v2/launches/launch_007/evals/bda68ee7f6267b4d_n5_y2030_p1_25_e4__settled__ev_2x/s56_cost_breakdown.json` | 620b618189f35d90 | 27,206 |
| `P515S56/ladder_3x_v1/launches/launch_001/evals/d0d1e73d329ddbb7_x0__settled__ev_3x/s56_cost_breakdown.json` | 95bdec40a895a66a | 15,916 |
| `P515S56/ladder_3x_v1/launches/launch_001/evals/76531242d0d9a939_n7_y2025_p0_25_e1__settled__ev_3x/s56_cost_breakdown.json` | 75d6ad89e66fd334 | 32,736 |
| `P515S56/ladder_3x_v1/launches/launch_001/evals/ca7e4b1e5a7c30df_n5_y2030_p1_e4__settled__ev_3x/s56_cost_breakdown.json` | 363cc0fe1d139f2d | 27,203 |
| `P515S56/ladder_3x_v1/launches/launch_001/evals/f282d65ce7b9b3a1_n5_y2030_p1_25_e4__settled__ev_3x/s56_cost_breakdown.json` | 04b4fe0bd0ac0d4a | 27,223 |
| `P515S56/ladder_3x_v1/launches/launch_001/evals/d8ff1711a2ec0911_n9_y2030_p1_e4__settled__ev_3x/s56_cost_breakdown.json` | 2535e26641d3f036 | 27,171 |
| `P515S56/phase1x_ev_end_report_eval/report_eval.json` | 8dcee42963dff8d7 | 137,719 |
| `P515S56/phase2x_ev_end_report_eval/report_eval.json` | 4427e1421e0cf88c | 234,762 |
| `P515S56/phase2x_notv_v1_eval/fixed_plan_eval.json` | bcda1b3aa05f0729 | 46,310 |
| `P515S56/run1_eval_supplement/run1_eval_supplement.json` | 278a776723c3fd44 | 73,644 |
| `data/SRP1/SharedESS/SRP1_ESS_Params.json` | 39106f934bf3edbf | 1,697 |
| `P515S56/fixed_plan_tests_v2/fixed_plan_tests.json` | 3f9c4338579ac940 | 69,372 |
| `P515S56/degr_ladder_2x_eval_v2/degr_ladder_eval.json` | 3c1688c822a22647 | 49,355 |
| `P515S56/degr_ladder_2x_d1d_supplement_v1/degr_ladder_supplement.json` | 706f68303c97f829 | 40,986 |
| `P515S56/degr_ladder_2x_checks_v1/models.json` | 97c70225dd7ffde5 | 221,251 |
| `P515S56/degr_ladder_2x_v1_predictions.json` | c83a3a97feeec448 | 5,548 |
| `P515S56/sp2x_v1/eval_x0/sp_eval.json` | dd0d5bd9011845db | 419,514 |
| `P515S56/sp2x_v1/campaign_s56sp2x_v2_x0/evals/b2e0028cc638bb44_x0_sp2x/aa_per_cycle.jsonl` | 0963d787f30cdada | 99,492 |
| `P515S56/sp2x_v1/eval_n5_y2030_p1_e4/sp_eval.json` | 9e4345cbd9bb7ab1 | 411,543 |
| `P515S56/sp2x_v1/campaign_s56sp2x_v2_n5_y2030_p1_e4/evals/14a5eaa4967780c4_n5_y2030_p1_e4_sp2x/aa_per_cycle.jsonl` | 0963d787f30cdada | 99,492 |
| `P515S56/sp2x_v1/eval_n7_y2025_p0.25_e1/sp_eval.json` | 4797b75c50bb8538 | 412,748 |
| `P515S56/sp2x_v1/campaign_s56sp2x_v2_n7_y2025_p0_25_e1/evals/8b2ac9681cd3d207_n7_y2025_p0_25_e1_sp2x/aa_per_cycle.jsonl` | 0963d787f30cdada | 99,492 |
| `P515S56/sp2x_v1/campaign_s56sp2x_v2_x0/evals/b2e0028cc638bb44_x0_sp2x/component_levels_terminal.json` | e4a3f86f2d06058d | 102,641 |
| `P515S56/sp2x_v1/campaign_s56sp2x_v2_n5_y2030_p1_e4/evals/14a5eaa4967780c4_n5_y2030_p1_e4_sp2x/component_levels_terminal.json` | 9cf3bff7b050a868 | 103,828 |
| `P515S56/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1/component_levels_terminal.json` | a23d470792d40513 | 101,823 |
| `P515S56/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x/component_levels_terminal.json` | 9f6c147ce29137de | 103,002 |
| `P515S56/tv_repricing_v1/tv_repricing.json` | e9309dd2bde2d96b | 956,958 |
| `P515S56/phase2x_notv_v1_predictions.json` | e22dd6bbf2ad4904 | 14,589 |
| `P515S56/discount_repricing_v1/discount_repricing.json` | 2446d5e307960677 | 93,612 |
| `P515S56/manuscript_tables_v3/tables.json` | 691e8d7d0e3c1eb5 | 467,327 |

The three SP `aa_per_cycle.jsonl` files have the same sha256 because Anderson acceleration was off in every run: all 300
rows read `aa_enabled: false` with null fields. tables v4 checks this.

**Per table** (sources, evaluation directories reached, and the pairwise comparisons the table reports as difference cells, each with its formula and
operands in `item10.per_table.<T>.difference_cells`):

| table | sources | evaluation directories | difference cells | comparisons |
|---|---|---|---|---|
| T1 | 3 | 16 | 17 | ΔF = F(x) − F(x0) per price level (1×, 1.5×, 2×, 3×), EV |
| T2 | 6 | 2 | 4 | ΔF vs 2× x0 for n5_y2030_p1_e4 and p1.25_e4, with TV and without |
| T3 | 3 | 0 named directly (degradation-ladder inputs reference 4) | 2 | step cycling-only − baseline (46,510.59 €); no-ageing − cycling-only (43,422.96 €) |
| T4 | 11 | 5 | 18 | SP and EV pairs: n5 − x0, n7 − x0, n7 − n5, and further pairs |
| T5 | 5 | 0 | 0 | — |
| T6 | 2 | 0 | 20 | ΔF and Value at each discount rate (D2 fixed-operation levels) |

`_global` holds 2 further sources and no difference cells.

**Discrepancy:** the question asks for "every evaluation record backing a number". The 111 records include those reached
indirectly through intermediate inputs such as `manuscript_tables_v3/tables.json` and the degradation-ladder files, not only the 18
named by table cells. Both counts are given.

## Not confirmed

- **Item 6, curtailment probability factor:** its numeric value was not read from a record; the report does not store it.
  The claim that it is the single scenario's probability rests on `SRP1.json` and `uncoordinated_benchmark.py` l. 264 and l. 1277.
- **Hardware at run time:** only memory is recorded, for 27 of 35 launches. Model, chip, cores and macOS were read on
  2026-12-03, not at run time.
- **IPOPT version, 4 of 121 evaluations:** the SP smoke run and the three SP 2× runs have no P56A working directory on disk locally
  (`p515s44_s56sp2x*_run`). Their version rests on `nlp_solver_path_in_child` = `/usr/local/bin/ipopt` only.
- **SP concurrency:** computed against S56 children only. The launcher's `top_processes` snapshots show only the
  launcher python. Non-S56 load on the machine was not otherwise checked.
- **Step 5:** see the search scope above; no record exists in the places searched.
