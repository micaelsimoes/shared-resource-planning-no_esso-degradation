# P5.15 S56 — overnight run 1 evaluated: 6a 1× confirmation, ladder 3×, ladder 1.5×, 2× no-TV (Worker report, 2026-11-29)

Authority: `TASKS.md` "Overnight run 1" and steps 6a, 6d, 6f; the Planner's task "evaluate overnight run 1 (zero
solves)". Read: `CLAUDE.md`, `TASKS.md` lines 117–128, `P5_15_S56_PHASE1X_CONFIRM_READY_REPORT.md`,
`P5_15_S56_LADDER_NOTV_READY_REPORT.md`, both evaluators, the four predictions files, the queue log
`data/SRP1/Results/P515S56/s56_overnight_queue_logs/queue_run1.log`.

**Solve claim.** Zero solves. Each evaluator and the supplement ran under an armed `SolveProfileGuard(permitted=())`,
installed before any repository import, and `verify(0)` held. Pickle load/loads were blocked and counted 0. Nothing was
written into a run root. Every output went to a new directory; none existed before. The evaluators needed no fix, and
every stderr is 0 bytes.

**Objective convention (every table).** F_set = I(x) + gross_operational_cost − TV credit at K = 300, in € of total
discounted planning cost (oracle mapping v2; gross is settlement-excluded). **The TV credit is included in F_set in
every table.** In the 2× no-TV run the credit is a reporting credit only, not part of the objective. That run's
objective is F_noTV = I + gross_K, given in its own column. dF = F_set(x) − F_set(reference): same root, same price
level, same TV flag. Class: the plan v4.1 §3 class `P.classify_settled`, then the dF-only band at R = 10,000 €
(improver dF ≤ −R; worse dF ≥ +R; otherwise indistinguishable).

## Blocked on Planner

1. **The P1 margin prediction failed on 2 of 5 plans (2× no-TV).** As evaluated, the no-TV run's gross exceeded the
   (i) run's gross + V_pair:
   - n5_y2030_p1.25_e4 by **+583.69 €** (V_pair 1,450.17 €);
   - n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 by **+1,104.21 €** (V_pair 1,632.39 €).

   Both excesses are below 1× their own bar. P1's frozen decision role is "recorded per plan, NON-STOPPING;
   local-solution caveat". Nothing in the current order is launched on it. It is flagged here because CLAUDE.md lists a
   failed margin prediction as a stop condition. **Your ruling is needed on whether it stops anything.**
2. **The leak detector is above its 25 € ceiling on all 5 no-TV plans** (priced loss 96.96–172.86 €; 0.00 € on the
   same plans in the (i) runs and on every TV-on plan of this run). The leak is not a gate: `gates_pass` is True on all
   5. TASKS line (i) of the harness step says that a settled leak above the ceiling goes "to the Expert with the
   row-tolerance option (formulation)". **Please route it.**
3. **The root evidence is hash-recorded, not committed.** Each manifest records every file of its run root: 4,997
   files, 1.84–1.94 GB. The S56 selection rule (`p515_s56_ev_harness_tests.committed_by_rule`) would commit 162 files
   per root (41.4–42.9 MB; 168 MB for the four). The 1× and 2× phase reports committed their roots by that rule; the
   task here named only the evaluations. **Option:** commit them by the rule (zero solves, about 5 min).
4. **The queue's disk estimate is about 4.4× low** (§5). It counts 550 MiB per evaluation. Each evaluation actually
   wrote **≈ 2.38 GiB**: a mean of 2.03 GiB of IPOPT logs under `data/SRP1/Results/P56A/evals/…_run/logs/`, which the
   estimate omits, plus 359 MiB in the root. Free disk is now 51.9 GiB. `s56_overnight_queue.sh` belongs to the parallel
   calibration Worker; I did not touch it.

## Changed

| commit | content |
|---|---|
| `bd714484` | `p515_s56_run1_eval_supplement.py`: zero-solve supplement with formulas in its docstring (k\*, terminal-step-to-threshold ratio, wall, ESSO events, no-TV vs x0, disk) |
| `acd70319` | the four evaluation dirs plus the supplement dir; their stdout/stderr; five sha256 manifests (`<name>_eval_manifest_sha256.json`, `run1_eval_supplement_manifest_sha256.json`) |
| this commit | this report |

No change to either evaluator, the driver, `p515_s56_fixed_plan.py`, production, the run roots, the predictions or
the specs. `TASKS.md` was not edited.

| evaluation | checks | exit | record sha256 | manifest sha256 |
|---|---|---|---|---|
| `phase1x_ev_confirm_v1_eval/confirm_eval.json` | 15/15 | 0 | `55538e0e…` | `c5c8a555…` |
| `ladder_3x_v1_eval/fixed_plan_eval.json` | 13/13 | 0 | `fe07a295…` | `c52f9ba9…` |
| `ladder_1p5x_v1_eval/fixed_plan_eval.json` | 13/13 | 0 | `5542e635…` | `6db3e1df…` |
| `phase2x_notv_v1_eval/fixed_plan_eval.json` | 13/13 | 0 | `bcda1b3a…` | `4a6c3fce…` |
| `run1_eval_supplement/run1_eval_supplement.json` | 90/90 | 0 | `278a7767…` | `6a4fe5d7…` |

Every check passed in every evaluation:
- the spec hash and no code drift, at the start and at the end;
- the chain replayed and the results state byte-equal;
- exactly one launch of exactly the declared plans;
- the report and the prediction inputs recomputed byte-equal;
- the independent re-read of every eval dir equal.

## Found

### 1. Predictions against outcomes

| root | id | prediction | outcome | verdict |
|---|---|---|---|---|
| 6a (1×) | P-a | none of the 5 is an improver (dF_set ≤ −10,000 €) | min dF_set **+38,567.08 €** (n5_y2030_p0.25_e0.5); all 5 worse | **HELD** |
| 6a | P-b | pair offsets positive on ≥ 3 of 5 | **5 of 5** positive (+8,881.90 … +20,547.16 €) | **HELD** |
| 6a | P-c (must hold) | all exit 0, 0 local-solve failures, reconciliation exact, settled at 300 | 5/5 on every item (harness identity) | **HELD** |
| 6a | P-d | max \|pair offset\| ≤ 26,403.68 € | **20,547.16 €** (n5_y2030_p0.25_e1); margin 5,856.51 € | **HELD** |
| 6a | projection | wall 2.48–2.72 h, RSS ≤ 3.29 GiB | 2.591 h, 2.78 GiB | HELD |
| 3× | M (must hold) | as P-c | 5/5 | **HELD** |
| 3× | L3-a | dF_set(n5_y2030_p1_e4) < −182,404.11 € | **−408,424.98 €**; margin 226,020.87 € (V_pair 597.41) | **HELD** |
| 3× | L3-b | dF_set(unit) < −21,851.61 € | **−83,300.63 €**; margin 61,449.02 € (V_pair 239.96) | **HELD** |
| 3× | L3-T (trigger) | fires iff n9 − n5_p1_e4 ≤ −R, or n5_p1_e4 − x0 > −R | n9 − n5_p1_e4 = **+17,304.08 €**; n5_p1_e4 − x0 = **−408,424.98 €** | **does not fire**: no full 3× phase proposed |
| 3× | L3-T side note | n5_p1.25 − n5_p1_e4 ≤ −R ("same family, budget-limited") | **+1,188.90 €** (unresolved; V_pair 1,214.60) | not recorded as such |
| 3× | projection | wall 2.48–2.72 h, RSS ≤ 3.29 GiB | **2.4726 h** (26.5 s under the lower end), 2.77 GiB | **NOT HELD** (projection, non-stopping) |
| 1.5× | M | as P-c | 5/5 | **HELD** |
| 1.5× | L15-a | unit dF_set within ±R of the interpolation +28,443.09 € | **+36,642.29 €**; held-out error **+8,199.20 €**; margin 1,800.80 € (unit V_pair 54.44) | **HELD** |
| 1.5× | L15-b | sign of dF_set(n5_y2030_p1_e4), with break-even prices | **positive, +49,617.94 €**; break-evens in §3 | reported |
| 1.5× | projection | as above | 2.497 h, 2.79 GiB | HELD |
| 2× no-TV | M | as P-c | 5/5 | **HELD** |
| 2× no-TV | **P1** | gross(u_free) ≤ gross(u_i) + V_pair (gross-S V_pair) | held on 3; **failed on n5_y2030_p1.25_e4 (+583.69 €) and the two-unit plan (+1,104.21 €)**; the same with the standard V_pair | **FAILED (margin)**: Blocked 1 |
| 2× no-TV | P2 | gross − TV_i (free) ≥ gross − TV_i (i) − V_pair | held on 5/5; margins +5,795.59 … +12,345.67 € | **HELD** |
| 2× no-TV | R-pairs (§3a.4(c) trigger) | any \|dF_noTV\* − dF_noTV^fixed\| vs n5_y2030_p1_e4 > R | max change **3,216.09 €** (two-unit plan) | **not triggered** |
| 2× no-TV | R-conv | (iii), (v) re-optimised = no-TV + plan constants | §4 table | reported |
| 2× no-TV | R-soh | realized SoH, floor, leak | floor inactive on all 5 in both runs; leak above ceiling (Blocked 2) | reported |
| 2× no-TV | projection | as above | 2.694 h, 2.81 GiB | HELD |

**Failed margin or sign predictions: P1 only**, on 2 of 5 plans. Each excess is below 1× its own bar. No sign
prediction failed. The 3× projection miss is a projection, not a margin or sign prediction.

### 2. Per plan, per root

Columns:
- **k\*** = the would-be certification cycle (stop disabled; the settled run's exit view).
- **step / thr** = |F(300) − F(299)| / `objective_tolerance` at cycle 300, the CLAUDE.md terminal-step-to-threshold
  ratio. The threshold is the harness's per-cycle objective tolerance: 66.5 k€ at 1×, 74.9 k€ at 1.5×, 81.1 k€ at
  2×, 87.5 k€ at 3×.
- **Boyd max** = the largest of the six Boyd channel ratios at cycle 300 (a channel passes at ≤ 1).
- **wall** = the child process wall.
- **ESSO ev.** = lines in `esso_recovery_events_*.jsonl`, equal to the record's count on every row.
- **net t1/t2/unrec** = recovered network blocks.

**6a, 1×, TV credit included; reference x0 = the cache record of `phase1x_ev_v1` launch 7**

| plan | F_set € | dF_set € | class | V_pair € | pair offset € | k\* | step € | step / thr | Boyd max | wall h | ESSO ev. | net t1/t2/unrec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x0 (cache) | 665,242,478.81 | 0 | ref | — | (offset 10,240.84) | 85 | 1.86 | 2.8e-5 | 0.019 | 2.179 | 0 | 0/0/0 |
| n9_y2030_p0.25_e0.5 | 665,286,650.90 | +44,172.10 | worse / worse | 105.19 | +16,816.84 | 83 | 8.35 | 1.3e-4 | 0.104 | 2.528 | 0 | 1/0/0 |
| n5_y2030_p0.25_e0.5 | 665,281,045.89 | +38,567.08 | worse / worse | 112.66 | +8,881.90 | 84 | 10.14 | 1.5e-4 | 0.107 | 2.589 | 0 | 1/0/0 |
| n7_y2030_p0.25_e0.5 | 665,290,353.72 | +47,874.91 | worse / worse | 24.25 | +15,747.06 | 84 | 0.40 | 6.0e-6 | 0.050 | 2.507 | 0 | 1/0/0 |
| n5_y2030_p0.25_e1 | 665,298,961.17 | +56,482.37 | worse / worse | 142.76 | +20,547.16 | 84 | 11.95 | 1.8e-4 | 0.156 | 2.548 | 0 | 1/0/0 |
| n9_y2030_p0.25_e1 | 665,303,252.05 | +60,773.24 | worse / worse | 62.98 | +17,629.67 | 84 | 4.75 | 7.1e-5 | 0.102 | 2.568 | 0 | 0/0/0 |

Further results on these five settled runs:
- Each run's exit view equals its 1× exit run bitwise, with prefix identity 83/83 or 84/84.
- Leak 0 € on all five.
- Their 1× exit classes were unresolved ×3 and worse ×2. **All 5 are now settled-worse.**

**Ladder 3×, TV credit included; reference x0 (this launch)**

| plan | F_set € | dF_set € | class | V_pair € | k\* | step € | step / thr | Boyd max | wall h | ESSO ev. | net t1/t2/unrec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x0 | 875,787,430.06 | 0 | ref | — | 116 | 10.96 | 1.3e-4 | 0.475 | 2.289 | 0 | 0/0/0 |
| n7_y2025_p0.25_e1 | 875,704,129.43 | −83,300.63 | improver / improver | 239.96 | 124 | 22.24 | 2.5e-4 | 0.488 | 2.470 | 0 | 0/0/0 |
| n5_y2030_p1_e4 | 875,379,005.08 | **−408,424.98** | improver / improver | 597.41 | 122 | 53.33 | 6.1e-4 | 0.488 | 2.396 | 0 | 11/0/0 |
| n5_y2030_p1.25_e4 | 875,380,193.98 | −407,236.08 | improver / improver | 818.81 | 100 | 46.13 | 5.3e-4 | 0.364 | 2.441 | 0 | 17/1/0 |
| n9_y2030_p1_e4 | 875,396,309.16 | −391,120.90 | improver / improver | 291.78 | 123 | 20.06 | 2.3e-4 | 0.486 | 2.418 | 0 | 11/0/0 |

**Ladder 1.5×, TV credit included; reference x0 (this launch)**

| plan | F_set € | dF_set € | class | V_pair € | k\* | step € | step / thr | Boyd max | wall h | ESSO ev. | net t1/t2/unrec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x0 | 749,409,557.75 | 0 | ref | — | 95 | 0.81 | 1.1e-5 | 0.015 | 2.323 | 0 | 0/0/0 |
| n7_y2025_p0.25_e1 | 749,446,200.04 | +36,642.29 | worse / worse | 54.44 | 93 | 3.21 | 4.3e-5 | 0.140 | 2.495 | 0 | 2/0/0 |
| n5_y2030_p1_e4 | 749,459,175.69 | +49,617.94 | worse / worse | 399.70 | 98 | 41.91 | 5.6e-4 | 0.173 | 2.473 | 0 | 20/0/0 |
| n5_y2030_p1.25_e4 | 749,471,054.05 | +61,496.31 | worse / worse | 597.55 | 96 | 58.99 | 7.9e-4 | 0.230 | 2.451 | 0 | 23/0/0 |
| n9_y2030_p1_e4 | 749,470,458.20 | +60,900.45 | worse / worse | 151.44 | 98 | 15.83 | 2.1e-4 | 0.107 | 2.429 | 0 | 12/0/0 |

**2× no-TV.** F_set includes the reporting TV credit, which is not in the objective. **F_noTV = I + gross_K** is
the objective of this run. Reference: n5_y2030_p1_e4 (this launch).

| plan | F_set € | dF_set € | class | V_pair € | F_noTV € | dF_noTV € | leak € | k\* | step € | step / thr | wall h | ESSO ev. | net t1/t2/unrec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n5_y2030_p1_e4 | 811,831,376.35 | 0 | ref | — | 811,875,798.34 | 0 | 116.65 | 154 | 28.36 | 3.5e-4 | 2.435 | 0 | 13/1/0 |
| n5_y2030_p1.25_e4 | 811,838,390.86 | +7,014.51 | unresolved / indist. | 1,492.70 | 811,879,293.88 | +3,495.54 | 172.86 | 130 | 50.69 | 6.3e-4 | 2.479 | 0 | 20/2/0 |
| n5_y2030_p1_e3.5 | 811,856,828.83 | +25,452.48 | worse / worse | 789.95 | 811,893,901.17 | +18,102.83 | 115.40 | 125 | 32.25 | 4.0e-4 | 2.501 | 0 | 20/1/0 |
| n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 | 811,848,977.56 | +17,601.21 | worse / worse | 1,323.61 | 811,889,652.61 | +13,854.27 | 111.65 | 134 | 27.51 | 3.4e-4 | 2.692 | 0 | 18/0/0 |
| n5_y2030_p0.75_e3 | 811,876,245.59 | +44,869.24 | worse / worse | 696.72 | 811,909,419.61 | +33,621.27 | 96.96 | 142 | 31.93 | 3.9e-4 | 2.456 | 0 | 9/0/0 |

All 20 runs, plus the 6a x0 cache record:
- **ESSO recovery events 0**; local-solve failures 0; exit 0; every gate passes.
- **Every run stopped far inside its threshold:** step / thr 6.0e-6 to 7.9e-4, against the ≈ 99 % that would mark a
  run being stopped rather than settled.
- Boyd max ≤ 0.488.

The network failures were all recovered: 4 at 1×, 40 at 3× (1 at tier 2), 57 at 1.5× and 84 at 2× no-TV (4 at
tier 2).

Launch walls: 2.591, 2.473, 2.497 and 2.694 h. Peak child RSS 2.74–2.83 GiB.

### 3. The questions asked

**6a: does any of the 5 closest 1× rows beat x0 by ≥ R once settled?**
- **No.** All 5 are determinate worse: dF_set +38.6 to +60.8 k€ against V_pair ≤ 142.76 €.
- **The 1× final plan x0 stands.**
- The settled-minus-exit pair offsets are all positive (+8.9 to +20.5 k€), so settling moved every row further from x0.

**Ladder: the best plan against x0 at each price level** (TV credit included; dF_set vs x0 settled at that level,
read from committed records by exact eval key; "—" = no settled record at that level):

| plan | 1× | 1.5× | 2× | 3× |
|---|---|---|---|---|
| n7_y2025_p0.25_e1 | +78,737.79 | +36,642.29 | −21,851.61 | −83,300.63 |
| n5_y2030_p1_e4 | — | +49,617.94 | **−182,404.11** | **−408,424.98** |
| n5_y2030_p1.25_e4 | — | +61,496.31 | −179,736.03 | −407,236.08 |
| n9_y2030_p1_e4 | — | +60,900.45 | — | −391,120.90 |
| **best** | x0 (6a: no plan of the 1× phase beats it settled) | **x0** (all 4 determinate worse) | **n5_y2030_p1_e4** | **n5_y2030_p1_e4** |

- **At 3×:**
  - n5_y2030_p1_e4 is lowest.
  - n5_y2030_p1.25_e4 is +1,188.90 € above it: unresolved, V_pair 1,214.60, inside R.
  - n9_y2030_p1_e4 is +17,304.08 € above it: n5 is a determinate improver over n9, V_pair 683.11.
- **The 3× ladder does not suggest a different plan family.** L3-T does not fire.
- **At 1.5×:** among the storage plans, the unit is least bad. n5_y2030_p1_e4 beats p1.25_e4 by 11,878.37 € and n9 by
  11,282.51 €, both improver.
- **Break-even prices** (L15-b; linear between the two levels whose dF bracket 0; held-out = measured − fit):

| plan | m\* | fit levels | held-out errors |
|---|---|---|---|
| n5_y2030_p1_e4 | 1.607 | 1.5, 2 | 3×: **+238,023.23 €** |
| n5_y2030_p1.25_e4 | 1.627 | 1.5, 2 | 3×: **+254,964.63 €** |
| n7_y2025_p0.25_e1 | 1.813 | 1.5, 2 | 1×: −16,398.41 €; 3×: +55,538.79 € |
| n9_y2030_p1_e4 | 1.702 | 1.5, 3 | none (no 1× or 2× settled record) |

dF is far from linear in the price multiplier. The held-out errors at 3× are 24–25× R. The m\* values are
interpolations inside [1.5, 2] only: they are not validated, and they cannot be extrapolated.

**No-TV: is n5_y2030_p1_e4 still the best of the five without TV?**
- **Yes on the point values.** It has the lowest F_noTV; every other plan is above it by +3,495.54 to +33,621.27 €.
- **It is not determinate against n5_y2030_p1.25_e4.** Under no-TV that plan is +3,495.54 € above it, inside R (in F_set,
  with the reporting credit: +7,014.51, unresolved, V_pair 1,492.70).
- The other three are worse by ≥ R on F_noTV.
- Re-optimisation changed the fixed-dispatch pair values by 685.91 to 3,216.09 €, all below R.

**Settled no-TV dF of n5_y2030_p1_e4 against x0:**
- **−131,812.11 €**: F_noTV = 811,875,798.34 minus F(x0_i1) = 812,007,610.45.
- x0_i1 is the 2× pilot settled x0 (`142a0289…`): I = 0, TV_K = 0.
- V_pair 430.07 € standard; 500.82 € on the gross-S convention.
- This is **inside the bracket [−182,404.11, −131,332.62] €** from the v2 repricing, at its upper end. The no-TV
  re-optimisation lowered I + gross by only **479.49 €** against the fixed-dispatch value, against a possible gain
  of up to TV_i = 51,071.49 €.
- **The 2× selected plan beats x0 without TV**: a determinate improver at −131.8 k€.

**R-conv: re-optimised (iii) and (v) dF against n5_y2030_p1_e4** (no-TV dF + the plan constants):

| plan | (iii) € | (v) € |
|---|---|---|
| n5_y2030_p1.25_e4 | +3,495.54 | **−9,519.56** |
| n5_y2030_p1_e3.5 | +43,885.28 | +43,885.28 |
| n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 | +13,854.27 | +839.16 |
| n5_y2030_p0.75_e3 | +85,186.18 | +98,201.28 |

- At fixed dispatch, the v2 repricing found that n5_y2030_p1.25_e4 under (v) is a determinate improver (−12,033 €).
- **Re-optimised, it is −9,519.56 €: inside R** (480.44 € short of it; V_pair 1,492.70).

**R-soh:**
- The SoH floor is inactive on all 5, in both runs.
- Without TV, cycling rises and the realized SoH falls on every plan. Realized min SoH_T (no-TV vs (i)):

| plan | min SoH_T no-TV | min SoH_T (i) |
|---|---|---|
| n5_y2030_p1_e4 | 0.7646 | 0.7743 |
| n5_y2030_p1.25_e4 | 0.7595 | 0.7718 |
| n5_y2030_p1_e3.5 | 0.7616 | 0.7728 |
| n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 | 0.7418 | 0.7572 |
| n5_y2030_p0.75_e3 | 0.7643 | 0.7740 |

- On every single-node plan, the 2030 cohort's EFC/day rises from 1.07–1.08 to 1.20–1.26. The per-cohort values are
  in `phase2x_notv_v1_eval/fixed_plan_eval.json` → `verdicts.R-soh`.
- The leak is Blocked 2.

### 4. Disk

Per evaluation (`du -sk`; supplement → `disk`):

| item | mean | range |
|---|---|---|
| eval dir inside the root | 359.4 MiB | 1.72–1.81 GiB per root (sum of its 5) |
| IPOPT working dir `P56A/evals/p515s44_<phase>_l001_<key>_run/logs/` (≈ 951 files; 48 `optim_log_*.log` of ≈ 50 MB each) | **2.03 GiB** | 1.64–2.47 GiB |
| `…_precheck` dirs | 0 | — |
| **total per evaluation** | **≈ 2.38 GiB** | — |

- The queue estimated 550 MiB per evaluation, so the actual figure is **4.4×** the estimate.
- Written by the run: 40.5 GiB under P56A plus 7.0 GiB in the four roots = **47.6 GiB**.
- Free disk fell by only **25.9 GiB** (79,623 MiB at the queue start → 53,139 MiB now).
- Nothing was deleted.

## Not confirmed

- **x0's no-TV value.** No 2× x0 no-TV run exists. The no-TV dF against x0 reads x0 from its (i) record (x0_i1). That
  is exact only if x0's dispatch does not depend on the TV flag. x0 holds no storage (I = 0, TV_K = 0 recorded), but its
  run with the flag off was not made, so the independence is a reading, not a measurement. The repricing bracket uses
  the same reading.
- **The 21.7 GiB gap** between what the run wrote (47.6 GiB) and the fall in free disk (25.9 GiB). I did not
  investigate it. Possible causes: another process freed space during the run (the shared session scratchpad, other
  checkouts) or APFS purgeable space. I looked only at `df`, `du` and `tmutil listlocalsnapshots` (3 OS-update
  snapshots).
- **1× settled values for the three 1 MVA plans and a 2× settled value for n9_y2030_p1_e4** do not exist in the
  committed roots (`settled_by_level` searched `phase1x_ev_v1`, `phase2x_ev_v3` with its cache index, `phase2x_ev_v2`,
  `ladder_1p5x_v1`, `ladder_3x_v1`, by exact eval key). The 1× ladder column is therefore x0 and the unit only.
- **P1's failure mechanism.** Possible causes: local ADMM solutions, or the gross-S stopping-slack convention. It was
  not examined beyond the per-plan numbers.
- **The terminal-step-to-threshold ratio** uses the harness's per-cycle `objective_tolerance` (≈ 1e-4 × |recourse|) as
  the threshold. That threshold is 6.7–8.8× R, so the ratio shows the runs had settled at the harness's stopping
  criterion, not that the terminal step is small relative to R. The terminal steps themselves (0.40–58.99 €) are all
  below 0.6 % of R.
