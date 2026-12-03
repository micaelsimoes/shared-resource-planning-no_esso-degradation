# P5.15 S56 D2: discount-rate repricing at 2×, fixed operation, zero solves (Worker report, 2026-12-03)

Authority: `TASKS.md`, "S56 final order (author, 2026-12-03)", item D2: "Zero-solve: discount-rate repricing
(0, 2, 5, 8 %) of x0, the unit and the selected plan at 2x from their settled records." The method is the W153 / W19
precedent (Addendum 28: "re-weight the per-representative-year components … at fixed operation"), extended to the S56
objective. Prepared by the Worker. What the numbers mean for the manuscript is the Planner's call.

**Objective convention (every € figure and every table):**
- F = I(x) + gross_operational_cost − TV credit, in € of total discounted planning cost.
- gross excludes the interface settlement in full. TV uses convention (i), production's reporting expression.
- ΔF = F(x) − F(x0), at the same rate.
- value = gross(x0) − gross(x) + TV(x) = I(x) − ΔF. Therefore value − I = −ΔF.

**Instance (2× EV, K = 300, settled records; these are the cache records the 2× phase v3 used, spec `600bbceb`):**

| plan | eval key | record sha256 | eval dir |
|---|---|---|---|
| x0 | `142a02890a1d630f…` | `d135656e…` | `pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1` |
| n7_y2025_p0.25_e1 (unit) | `fe40736832cfbdba…` | `6627f0e1…` | `pilot_ev_v1/launches/launch_001/evals/fe40736832cfbdba_unit_i1` |
| n5_y2030_p1_e4 (selected) | `241b04a8d9d43881…` | `907ff744…` | `phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x` |

All three eval dirs are under `data/SRP1/Results/P515S56/`. Case `instances_v1/SRP1__s56_srp1grid_3x3_ev.json`
(`45e8e700`); flexibility price ×2; 300 cycles. The full keys, candidate keys, canonical plans and lattice z are in the
output under `result.instance`.

## Blocked on Planner

Nothing blocks. Every check passed (115/115), including the reproduction gate. Three points for the Planner to confirm
or overrule:

1. **ΔF against x0 is one-sided, not sign-free** (caveat, Found §5). The task says "ΔF has no sign guarantee".
   - That holds for n5 − unit.
   - Against x0, fixed-operation repricing is exact for x0, because x0's operation separates into independent
     (year, day) blocks. This is also what manuscript round 9c already states.
   - So the re-optimised ΔF(x − x0; r) ≤ the fixed-operation ΔF.
   - The derivation is in the output (`result.caveat_fixed_operation`). It rests on one premise I did not verify
     formally (Not confirmed, item 1).
2. **At 0 %, the selected plan exceeds the budget** (Found §4). I(n5_y2030_p1_e4; 0 %) = 1,042,994.32 € > B = 1,000,000 €.
   - Production's admissibility check uses the same discounted I.
   - A search at 0 % would therefore not admit this plan.
   - The 0 % row prices it anyway, at fixed operation, as asked.
3. **Which "old table".** The values 0.905 / 0.823 / 0.726 / 0.651 come from W19's Z3, not from the manuscript table.
   - The manuscript table, `tab:res_year_ladder` (b) ("Table 15" before the round-8 renumbering), prints W153's settled
     row as Value and Value − I.
   - Both use the same definition (Found §3). The new numbers are reported in that definition.

## Changed

| item | content |
|---|---|
| (this commit) | `p515_s56_discount_repricing.py` (new, read-only, zero-solve; sha256 `91a75be3…`) |
| | output `data/SRP1/Results/P515S56/discount_repricing_v1/`: `discount_repricing.json` (`2446d5e3…`, 115/115 checks, `all_pass` true); `stdout.log` (`b6c6158f…`); `stderr.log` (empty); `manifest_sha256.json` (27 entries: the script, the JSON, both launch logs, 23 inputs); `manifest_stdout.log`, `manifest_stderr.log` (empty) |
| | this report |

- No production code, harness, driver, spec, committed artefact, `TASKS.md` or `REVISION_CONTEXT.md` was changed.
- **Solve claim: zero solves, enforced.**
  - `SolveProfileGuard(permitted=())` was installed before any project import. The guard imported with
    `p515_s46_zero_solve_reports` was collected too.
  - Both verified at 0: `permitted_solve`, `permitted_exec`, `blocked_solve` and `blocked_exec` all 0.
  - `pickle.load` and `pickle.loads` were blocked for the whole run: 0 calls.
- **Inputs.** Every record was sha256-verified twice:
  - against its committed manifest (`pilot_ev_v1/manifest_sha256.json`, `phase2x_ev_v2/launches/launch_006_manifest_sha256.json`);
  - against the 2× spec v3 `cache_sources` pin (sha256 and eval key).
- **Launch** (attached, alone, both streams captured):
  - `mkdir data/SRP1/Results/P515S56/discount_repricing_v1 && python -u p515_s56_discount_repricing.py > …/stdout.log 2> …/stderr.log`
  - then `--manifest` with its own two logs.
  - Exit 0 both times. Wall 1.5 s. HEAD at run: `c2c18124`; tracked tree clean.
- **Dry run.** I made one earlier run into the session scratchpad (`--out-dir`, a dry-run-only switch in the script).
  Its stdout is identical to the official run apart from the wall-time figure. It is not committed or cited.

## Found

### 1. Reproduction gate at 2 %: holds

Tolerances were set in the script before the run: gross 0.01 €, I 1e-6 €, TV 1e-6 €, F 0.01 €, ΔF 0.02 €.

| plan | \|gross\| err € | \|I\| err € | \|TV\| err € | \|F\| err € (cost breakdown and v3 pool F_set) |
|---|---|---|---|---|
| x0 | 2.4e-7 | 0 | 0 | 2.4e-7 |
| unit | 3.6e-7 | 0 | 5.1e-36 | 3.6e-7 |
| n5_y2030_p1_e4 | 3.6e-7 | 0 | 0 | 3.6e-7 |

- **Gross** was reproduced four ways, all within 4.8e-7 €:
  - per block, from `unweighted` × production's `_get_admm_block_weight`;
  - the sum of the recorded `weighted` levels;
  - W19's `S46._per_year`, called;
  - its undiscounted sums re-weighted at 2 %.
- **Block weights.** All 48 blocks of every record are **bitwise equal** to production's
  `shared_resources_planning._get_admm_block_weight` at 2 %.
- **I.** The harness lattice reproduces the recorded I **bitwise**. The lattice instance sha256 equals the recorded
  `1c2d23f7…`. The master formula on production's workbook read agrees.
- **ΔF at 2 %.** n5 − x0 = −182,404.1097 € (recorded −182,404.10968, cited −182,404.11). Unit − x0 = −21,851.6088 €
  (cited −21,851.61). Error 6.0e-7 € in both cases. The n5 value also equals the v3 confirmation `dF_set`.
- **The unit's TV error of 5.1e-36 €** is the recorded TV (−5.06e-36) against my 0. My reconstruction reads only the
  terminal-block cohort cells, and the unit's 2025 cohort has rlf = 0.

### 2. The derived I(r) and TV(r): which factor carries r

**I(x; r) = Σ_n Σ_y (1 + r)^−(y − 2025) Σ_m ω_m (c^S_{m,y} P_{n,y} + c^E_{m,y} E_{n,y}).**
- Code: the master `investment_cost`, `shared_energy_storage_data.py` l. 391–406, and
  `p516_lattice.GeneralLattice.investment_cost` l. 253, which produced the recorded I.
- c comes undiscounted from `SRP1_ESS.xlsx`.
- r enters only through the installation-year factor:
  - n7_y2025: factor 1, so I = 317,957.01 € at every r;
  - n5_y2030: factor (1 + r)^−5 on I_undiscounted = 1,042,994.32 €.

**TV(x; r) = Σ_cohorts disc_T(r) · f · c̄^E(y_inv) · rlf(y_inv) · [floor · E + (1 − floor)(E_avail,T − soh_min · E)/(1 − soh_min)].**
- Code: `_build_terminal_salvage_value_expression`, l. 958–999.
- **r enters only through disc_T(r) = (1 + r)^−15**: `_get_terminal_discount_factor` l. 1074–1076, with
  H = Σ num_years = 15 (terminal date 2040).
- The other factors do not depend on r:
  - c̄^E(y_inv) = Σ_m ω_m c^E_{m,y_inv} is the **undiscounted** expected installation-year energy cost
    (`_get_expected_energy_investment_cost` l. 1089); 208,198.72 €/MWh for 2030.
  - rlf comes from `_get_remaining_calendar_life` l. 1079: 0 for 2025, 1/3 for 2030.
  - E_avail,T is the record's terminal value: SoH_T 0.77428, residual 0.99043 MWh. It is fixed at fixed operation.
- Convention (i) parameters: f = 1, floor = 0, soh_min = 0.70.
- disc_T at 0 / 2 / 5 / 8 % = 1 / 0.743015 / 0.481017 / 0.315242.
- The unit's TV is 0 at every r, because rlf = 0. Its terminal SoH is also at the 0.70 floor.

**gross(x; r) = Σ_b u_b · w_b(r).**
- u_b = the block's settlement-excluded gross components: generation + internal flexibility + load curtailment + RES
  curtailment + ESS usage + detector penalty.
- w_b(r) = num_years · num_days / (1 + r)^(y − 2025): one factor per representative year, applied to its 5 years
  (W19 Z3).

### 3. The old table: definition and source; does the new table match it?

- **Source of 0.905 / 0.823 / 0.726 / 0.651:**
  - W19 Z3, `data/SRP1/Results/P515S46/zero_solve_reports/zero_solve_reports.json` (script
    `p515_s46_zero_solve_reports.py`, commit `dd3afa6e`);
  - reported in `P5_15_ADDENDUM28_AGEING_REPORT.md` Z3, `REVISION_CONTEXT.md` l. 484 and `PLANNER_BRIEF` l. 1328.
  - Instance: SRP1 single-scenario, 1×, Phase A unit n7 0.25 MVA / 1 MWh installed in 2025, pre-TV objective.
- **W153's settled row** (`w153_discount_row.json`) uses the same formula: value-to-cost 0.872 / 0.797 / 0.708 / 0.640.
  This is the row the manuscript prints:
  - `manuscript_review/main_46c9d77_round9c.tex`, `tab:res_year_ladder` (b);
  - Value 277.1 / 253.5 / 225.2 / 203.4 k€, Value − I −40.8 / −64.4 / −92.7 / −114.6 k€, I = 318.0 k€ paid in 2025,
    plus a Threshold column;
  - it has no ratio column.
- **Definition (both):**
  - value(r) = Σ_y [Q_y(x0) − Q_y(x)]_undiscounted / (1 + r)^(y − 2025), with gross settlement-excluded;
  - value_to_cost = value / I;
  - I is paid in 2025 and constant in r. There is no TV term.
- **The new table matches that definition exactly for the unit**, which also installs in 2025: I is constant in r and
  TV = 0.
- **For n5_y2030_p1_e4, the asked definition differs in two places**, both forced by the plan:
  - I(r) is discounted from 2030;
  - value includes TV(r).
- `value_to_cost_gross_only` = [gross(x0) − gross(x)] / I(r) is given beside it.
- The old rows are a different instance (1×, single scenario, pre-S56 objective). **They are not numerically comparable**
  with these 2× EV rows.

### 4. The table (2× EV, fixed operation)

Objective convention as above. € of total discounted planning cost. "budget" = I(r) ≤ B = 1,000,000 €.

| r | plan | I € | gross € | TV € | F € | ΔF vs x0 € | value € | value / I | value / I, gross-only |
|---|---|---|---|---|---|---|---|---|---|
| 0 % | x0 | 0.00 | 887,298,112.85 | 0.00 | 887,298,112.85 | — | — | — | — |
| 0 % | n7_y2025_p0.25_e1 | 317,957.01 | 886,920,136.18 | 0.00 | 887,238,093.19 | **−60,019.66** | 377,976.67 | 1.1888 | 1.1888 |
| 0 % | n5_y2030_p1_e4 | 1,042,994.32 (**> B**) | 886,050,069.18 | 68,735.50 | 887,024,328.00 | **−273,784.85** | 1,316,779.17 | 1.2625 | 1.1966 |
| 2 % | x0 | 0.00 | 812,007,610.45 | 0.00 | 812,007,610.45 | — | — | — | — |
| 2 % | n7_y2025_p0.25_e1 | 317,957.01 | 811,667,801.83 | 0.00 | 811,985,758.84 | **−21,851.61** | 339,808.62 | 1.0687 | 1.0687 |
| 2 % | n5_y2030_p1_e4 | 944,672.09 | 810,931,605.74 | 51,071.49 | 811,825,206.34 | **−182,404.11** | 1,127,076.20 | 1.1931 | 1.1390 |
| 5 % | x0 | 0.00 | 721,840,525.00 | 0.00 | 721,840,525.00 | — | — | — | — |
| 5 % | n7_y2025_p0.25_e1 | 317,957.01 | 721,546,405.35 | 0.00 | 721,864,362.35 | **+23,837.35** | 294,119.66 | 0.9250 | 0.9250 |
| 5 % | n5_y2030_p1_e4 | 817,213.34 | 720,970,690.31 | 33,062.95 | 721,754,840.70 | **−85,684.30** | 902,897.64 | 1.1048 | 1.0644 |
| 8 % | x0 | 0.00 | 652,399,282.82 | 0.00 | 652,399,282.82 | — | — | — | — |
| 8 % | n7_y2025_p0.25_e1 | 317,957.01 | 652,140,330.42 | 0.00 | 652,458,287.43 | **+59,004.61** | 258,952.40 | 0.8144 | 0.8144 |
| 8 % | n5_y2030_p1_e4 | 709,844.41 | 651,688,358.73 | 21,668.30 | 652,376,534.83 | **−22,747.99** | 732,592.39 | 1.0320 | 1.0015 |

**n5 − unit ΔF:** −213,765.19 / −160,552.50 / −109,521.65 / −81,752.59 € at 0 / 2 / 5 / 8 %.

**Resolution.**
- Bars (max |gross step| over the last 10 cycles): x0 13.31 €, unit 12.86 €, n5 45.23 €.
- Pair bars, scaled conservatively by max_y (1.02/(1+r))^(y−2025):
  - unit − x0: 26.17 € at 2 %, at most 31.90 €;
  - n5 − x0: 58.54 € at 2 %, at most 71.36 €.
- Terminal step / threshold: x0 1.5e-4, unit 9.2e-5, n5 5.2e-4. All three runs had settled, not been stopped.
- **Every ΔF in the table has |ΔF| ≥ R + 3 k€ = 13 k€.** That is Expert ruling 3's reporting band, stated here for the
  reader. The smallest are n5 − x0 at 8 % (22,748 €) and unit − x0 at 2 % (21,852 €).
- No classifier is applied in the script.

**Break-even rates (fixed operation).** These are roots of the closed-form ΔF(r), scanned on [0, 50 %] in 0.05 pp steps
and refined by bisection.

| comparison | signs at 0 / 2 / 5 / 8 % | break-even (fixed operation) |
|---|---|---|
| unit − x0 | − / − / + / + | **r\* = 3.335 %** (inside the grid) |
| n5_y2030_p1_e4 − x0 | − / − / − / − | none in [0, 8 %]; the closed form crosses at 9.52 % (extrapolation beyond the asked grid) |
| n5_y2030_p1_e4 − unit | − / − / − / − | none in [0, 50 %] |

**Per-block decomposition** (all 48 blocks per r are in `result.decomposition`). ΔF = ΔI + Δgross − ΔTV, by
representative year. Checked: the parts sum to ΔF within 1e-4 € at every r.

| comparison, r | ΔI € | −ΔTV € | Δgross 2025 € | Δgross 2030 € | Δgross 2035 € | ΔF € |
|---|---|---|---|---|---|---|
| unit − x0, 0 % | 317,957.01 | 0 | −102,844.17 | −131,876.74 | −143,255.76 | −60,019.66 |
| unit − x0, 2 % | 317,957.01 | 0 | −102,844.17 | −119,444.82 | −117,519.62 | −21,851.61 |
| unit − x0, 5 % | 317,957.01 | 0 | −102,844.17 | −103,328.87 | −87,946.61 | +23,837.35 |
| unit − x0, 8 % | 317,957.01 | 0 | −102,844.17 | −89,753.09 | −66,355.14 | +59,004.61 |
| n5 − x0, 0 % | 1,042,994.32 | −68,735.50 | +8.78 | −611,082.79 | −636,969.66 | −273,784.85 |
| n5 − x0, 2 % | 944,672.09 | −51,071.49 | +8.78 | −553,476.51 | −522,536.98 | −182,404.11 |
| n5 − x0, 5 % | 817,213.34 | −33,062.95 | +8.78 | −478,799.36 | −391,044.12 | −85,684.30 |
| n5 − x0, 8 % | 709,844.41 | −21,668.30 | +8.78 | −415,892.68 | −295,040.20 | −22,747.99 |

- **Mechanism.** The 2025 block is undiscounted, so it does not move with r. The unit pays I in 2025 and earns over
  2025–2039. For n5, I and the savings both start in 2030, so they shrink together.
- **n5 − x0 in 2025: +8.78 €.** n5 holds no storage in 2025, so this is the two runs' ADMM noise in that year.
- **2 % split by network (Δgross):**
  - unit − x0: TSO −63.1 / −32.1 / −15.0 k€ in 2025 / 2030 / 2035; the DSOs carry the rest.
  - n5 − x0, 2030: TSO −150.4, DSO5 −151.6, DSO7 −115.1, DSO9 −136.4 k€.
  - n5 − x0, 2035: TSO −82.9, DSO5 −171.1, DSO7 −100.0, DSO9 −168.5 k€.

### 5. Caveat: fixed operation, and the direction of the bound

The caveat is stored verbatim in `result.caveat_fixed_operation`.

**What is held fixed.** Operation stays at each record's 2 % dispatch: interface flows, ESS throughput, the SoH path
and the terminal SoH. Only the weights move. Degradation and the TV term couple a storage plan's years, so
re-optimising at r could change its dispatch.

**Bound for each plan.**
- r enters production only through objective weights:
  - block annualisation (`_get_admm_block_weight`; `network_data.py` l. 101, 435, 2830);
  - the salvage terminal discount;
  - the investment annualisation, which is a constant for a fixed plan.
- The only other use of the rate is the investment budget row (`shared_energy_storage_data.py` l. 382,
  `shared_resources_planning.py` l. 2276). It constrains x, not operation.
- So the operational feasible set O(x) does not depend on r, and the 2 % dispatch o₂ is feasible at every r.
- Hence F\*(x; r) = min_{o ∈ O(x)} F(x, o; r) ≤ F(x, o₂; r) = F_fixed(x; r).
- **So the fixed-operation F(r) is an upper bound on each plan's own re-optimised F(r)** (for a global minimiser;
  equality at 2 %).

**Bound for a difference.**
- A difference of two upper bounds has no sign guarantee. This applies to n5 − unit.
- **Against x0 the bound is one-sided.** x0 holds no storage: no cohort, no ageing cell, I = TV = 0.
  - Its operational problem separates into the 12 (year, day) blocks.
  - Each block is rescaled by a positive constant, so its minimisers do not move, and F\*(x0; r) = F_fixed(x0; r).
  - Therefore **ΔF\*(x − x0; r) ≤ ΔF_fixed(x − x0; r)**.

**Consequences.**
- n5 − x0 is negative at all four rates. It stays negative under re-optimisation.
- Unit − x0:
  - negative at 0 and 2 %, so it stays negative there;
  - positive at 5 and 8 %, which is **indeterminate** under re-optimisation;
  - its fixed-operation break-even of 3.335 % is a **lower bound** on the re-optimised break-even.

**Limits of the argument.**
- o₂ is an ADMM terminal iterate, not an exact optimum. Its consensus residuals are small but non-zero.
- The AC operational problem is non-convex. A local re-solve at r need not reach the global minimum the bound refers
  to.

## Not confirmed

1. **x0's separability across (year, day) blocks is a premise, not a formal model inspection.** What I checked:
   - the x0 record: no storage at any node, no ageing cell, I = TV = 0;
   - that production's network objectives and models are indexed per `[year][day]` (`network_data.py` l. 97–104,
     428–438);
   - that ESSO is the only inter-year coupling in the formulation documents I read.

   I did not inspect every constraint family for a cross-block row. Manuscript round 9c states the same exactness
   ("exact for the plan without storage").
2. **The upper-bound statement assumes global minimisation** and treats the recorded 2 % operation as feasible. It is an
   ADMM terminal iterate. Its feasibility is to the run's residual tolerances only, and it is not exact.
3. **Re-optimised values at r ≠ 2 % were not computed.** By instruction, this task runs no solve.
4. **The I(r) > B finding at 0 % is a closed-form check.** No search was run at 0 %, so whether a different plan would
   be selected at 0 % is not known.
5. **The old rows cannot be compared numerically with the new ones.** They come from different instances and
   objectives: SRP1 single scenario, 1×, pre-S56. I searched `REVISION_CONTEXT.md`, `PLANNER_BRIEF_2026-09-13.md`,
   the P5.15 reports, `manuscript_review/main_*.tex` (the latest is `main_46c9d77_round9c.tex`), W19's and W153's
   outputs. I found no earlier discount repricing on the 2× EV instance in any of them.
