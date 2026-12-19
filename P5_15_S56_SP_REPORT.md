# P5.15 S56 — stochastic (SP) evaluations at 2×: results (2026-12-03)

For the author and the Expert, from the Planner. This covers the three SP evaluations ordered on 2026-11-30 (author
decision 2): x0 → n5_y2030_p1_e4 → n7_y2025_p0.25_e1, at 2× only, each run to K = 300 (Expert ruling: no stopping
criterion).

Every run was launched by the author from pinned clone `6b73641b` under frozen spec `754cf849`. Predictions were
recorded and committed before each launch. Evaluations ran zero solves under armed guards.

**Objective convention (every € figure and table):** F = I(x) + gross(K) − TV(K), in € of total discounted planning
cost. gross is settlement-excluded in full; TV is convention (i); K = 300. Classes are at R = 10,000 €. Per the
Expert's ruling of 2026-11-29, comparisons within ≈ 3 k€ of R are unresolved in the text.

## Decisions needed

1. **(Author) Dependence stress test.**
   - Plan v4.1 §1: comonotone re-pairing of the 3 market × 3 operation scenarios; instance built at `0f4d39ea`; two
     fixed-plan SP evaluations after plan selection (Planner reading: x0 and the selected plan).
   - **Cost, measured basis:** SP x0 took 18.0 h and n5 19.2 h. So ≈ 37–39 h of machine time, serial, plus a new
     frozen spec for the re-paired instance (zero solves) and a ≈ 0.5 h smoke.
   - Options:
     - (a) Run it. It answers whether the SP advantage of the selected plan survives price–operation dependence.
     - (b) Do not run it. State the independence assumption as a limitation.
   - **Planner: (a).** The SP result (−163.0 k€) is 16× R, so the test can only confirm or bound it; it costs
     ≈ 1.6 days. If the manuscript timeline is tight, (b) is defensible.

2. **(Author) Wait-and-see bracket at 2×.**
   - Plan v4.1: x0 and the selected plan × 9 single-scenario evaluations = 18 evaluations, ≈ 10–11 h at 5-way.
   - **Not ready to run:**
     - no launch path exists yet for single-scenario instances (a build is needed, and its design needs review first);
     - it needs ≈ 43 GiB of disk (18 × 2.38 GiB), with ≈ 30 GiB free.
   - **Disk:** the space is held by the solver logs, 508 GiB across 469 evaluation folders in `P56A/evals/`.
     Compressing them would free ≈ 400 GiB, losslessly; the earlier proposal in this session stands.
   - Options:
     - (a) Authorize the log compression and the bracket build.
     - (b) Skip the bracket.
   - **Planner: (a).** At x0 the bracket gives an identity check, wait-and-see(x0) = SP(x0) up to path tolerance,
     because x0's first stage is trivial. That would test the SP results' path dependence, the one open question in
     Found 3. For a storage plan it gives the valid bound wait-and-see ≤ SP.

3. **(Expert) Reporting forms — confirm.** All within existing rulings; no formulation change.
   - (i) **SP and EV levels are never differenced.** P4 is recorded as failed with an incomplete basis (Found 4). The
     replacement manuscript sentence is in Found 4.
   - (ii) **n5 is reported at production's certification (k* 188), with its cycle-284 lapse disclosed.** S = 1,893 €
     over cycles 291–300 is stated as its band.
   - (iii) **Classes are "on the computable terms" on the SP path.** PR, G, A and the settled gates need a pricing
     output that SP entries do not write.
   - (iv) **n7 − x0 = −10,027 € is reported as unresolved at R**, under your ≈ 3 k€ band. Its sign is negative on
     every cycle 220–300.

## Blocked on the author

- **Decisions 1 and 2.** Nothing is running and nothing is queued.
- **Push:** the commits since the last push, listed under Changed.

## Changed

| commit | content |
|---|---|
| `2609b96a` … `a7a94907` | SP launcher `p515_s56_sp_launch.py`; specs v2: real `754cf849`, smoke `69045da1`; v1 never launched |
| `20263f49` | smoke, x0 cap 3: ok |
| `f0a01f40`, `0c72a094` | SP evaluator `p515_s56_sp_eval.py` (tests 40/40); x0 result |
| `d1f2367f` | P4 ruling; run-2 predictions |
| `97e2b3c7`, `006b746a` | n5 result |
| `e05e3efe` | run-3 predictions |
| `070a4726`, `2562396f` | n7 result and the three-run table |

There are no production, harness or formulation changes. Files over 50 MB stay in the clone and are hash-recorded
only.

## Found

### 1. Results

**SP three-run table:**

| plan | F € | I € | gross € | TV € | k* | S (291–300) € | lapses | wall h | RSS GiB |
|---|---|---|---|---|---|---|---|---|---|
| x0 | 808,187,368.23 | 0 | 808,187,368.23 | 0 | 209 | 12.42 | 0 | 18.00 | 15.88 |
| n5_y2030_p1_e4 (selected at 2×) | 808,024,388.61 | 944,672.09 | 807,124,145.24 | 44,428.71 | 188 | 1,893.41 | 1 (cycle 284) | 19.22 | 15.60 |
| n7_y2025_p0.25_e1 (reference unit) | 808,177,340.80 | 317,957.01 | 807,859,383.79 | ≈ 0 | 220 | 87.68 | 0 | 19.73 | 15.59 |

**Within-model differences, SP beside EV:**

| pair | ΔF SP € | class SP | ΔF EV € | SP − EV € |
|---|---|---|---|---|
| n5 − x0 | **−162,979.62** | improver (computable terms) | −182,404.11 | +19,424.49 |
| n7 − x0 | **−10,027.43** | **unresolved** (27 € beyond R; inside the ≈ 3 k€ band) | −21,851.61 | +11,824.17 |
| n7 − n5 | **+152,952.19** | worse | +160,552.50 | −7,600.31 |

- **The selected 2× plan beats x0 under uncertainty by 163.0 k€**, 11 % less than in the EV model.
- **The ranking is the same in both models:** n5 < n7 < x0 in F.
- **The reference unit's advantage over x0 is not resolved at R under SP.** Over cycles 220–300 the per-cycle ΔF runs
  from −8.3 to −10.0 k€: negative throughout, but |ΔF| < R on 77 of 81 cycles. Its EV advantage is −21.9 k€.
- **Resolution:**
  - Summed terminal bars: 430 € (n5 − x0) and 83 € (n7 − x0).
  - n5's lapse widens its tail range to 10.6 k€, but ΔF(n5 − x0) has sat near −162 k€ since ≈ cycle 100.
  - There is no SP replicate, and e_EV (AA on) does not transfer to SP (AA forced off under coupling). So the SP − EV
    column has no determined resolution.

### 2. Where the SP difference comes from (n5 − x0, SP / EV, €)

| ΔI | Δ generation | Δ flexibility | Δ detector | ΔTV | ΔF |
|---|---|---|---|---|---|
| +944,672 / +944,672 | −280,634 / −230,627 | −782,568 / −845,365 | −21 / −13 | +44,429 / +51,071 | −162,980 / −182,404 |

Under uncertainty, storage saves less flexibility activation (+62.8 k€ against EV), mostly at DSO9 (+42.4 k€) and
DSO7 (+20.4 k€). It saves more energy cost (−50.0 k€). The same pattern holds for the unit.

### 3. Run health

- All three runs: exit 0, certified, solve identity held, 0 unrecovered failures, 0 ESSO recovery events.
- **Recovered network failures:** x0 0; n5 48 (39 at DSO5, the storage node); n7 5 (DSO7).
- **n5 lapse:** at cycle 284, a TSO 2035 Autumn solve hit maxIterations and was recovered at tier 1. It reset the
  certification streak, so the run would not have certified on cycles 291–294.
- **n7:** 61 tail-depth "Solved To Acceptable Level" exits at DSO7. Its last steps alternate in sign (±37–78 €).
- **Walls:** 18.0 / 19.2 / 19.7 h, below the 24–30 h first projected for x0.

### 4. SP against EV levels (P4) — the replacement statement

- **What failed.** The recorded prediction gross_SP(x0) ≥ EV x0 failed: SP is 3.82 M€ (0.47 %) lower.
- **Why** (Advisor, read-only, Planner-verified):
  - Energy and flexibility prices vary by market scenario, and operation is re-optimised per scenario. The cost is
    therefore concave in prices and convex in injections (for the convex relaxation), so SP − EV has no fixed sign.
  - The EV profile is the exact probability-weighted mean of the SP scenarios (same scenario checksum).
  - No convention mismatch: the components, block weights, multiplier and settlement convention all agree.
  - The x0 gap splits into generation +4.53 M€ and flexibility −8.35 M€, with a price–exchange covariance of
    −6.54 M€.
- **Proposed manuscript sentence:**

  > The scenarios carry uncertain prices (objective coefficients) as well as uncertain demand and generation
  > (right-hand sides), and operation is re-optimised in each scenario. The operating cost is concave in the former and,
  > for the convex relaxation, convex in the latter, so the expected-profile cost is neither an upper nor a lower bound
  > on the stochastic cost. Without storage at the 2× price level the stochastic cost is 0.47 % (3.82 M€) below the
  > expected-profile cost. Stochastic and expected-profile cost levels are therefore not compared; plans are compared
  > within each model.

### 5. Predictions against outcomes

| run | held | failed |
|---|---|---|
| x0 (P1–P8) | P3 k* 209 (150–260); P6 TV = I = leak = 0; P7 0 unrecovered | **P4 sign** (SP ≥ EV; basis incomplete; ruled, stop discharged); P5 gross range (low confidence); P1 wall, P2 RSS, P8 disk — resource projections, low |
| n5 (N1–N8) | all eight, including **N5 ΔF_SP(n5 − x0) < 0** | — |
| n7 (M1–M7) | M1, **M3 (n7 worse than n5 by > R; margin 142,952 €)**, M5 (k* 220), M6 (19.73 h, 15.59 GiB, 3.48 GiB), M7 | **M2 TV part** (predicted TV > 0; measured ≈ 0) |

**On M2 (Planner reading):**
- The prediction's basis was wrong. The EV record it cited already has TV ≈ 0.
- The unit's cohort ends 2035 at SoH 0.69999999 in both models, which is soh_min 0.70. Convention (i) is the
  remaining-life fraction × SoH headroom, which gives zero at the floor. This link is observed; the production salvage
  formula was not re-read.
- ΔTV(n7 − x0) is 0 in both models, so no result changes.

## Not confirmed

- **Where each SP value would settle.** n5 and n7 were still descending slowly at cycle 300 (n5 −42 to −62 €/cycle;
  n7 −10 €/cycle). No fit was made.
- **The resolution of SP − EV differences.** There is no SP replicate.
- **The causes of** n5's DSO5 failure run, the cycle-284 lapse and n7's tail "Acceptable" exits. Not diagnosed.
- **The full §3 class on the SP path** (PR, G, A, gates).
- **The SoH-floor → TV = 0 link for the unit.** Observed, not read from the code.
- Evidence: `P5_15_S56_SP_X0_RESULT_REPORT.md`, `P5_15_S56_SP_N5_RESULT_REPORT.md`,
  `P5_15_S56_SP_N7_RESULT_REPORT.md`, `sp2x_v1/compare_n7_three_run/sp_compare.json`.
