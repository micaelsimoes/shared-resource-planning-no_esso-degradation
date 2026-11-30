# P5.15 S56 — calibration (a) result and SP machine-hours pricing (2026-11-30)

For the Expert (Decision 1) and the author (Decision 2), from the Planner.

Sources:
- `P5_15_S56_CALIB_V5_RESULT_REPORT.md` (Worker; evaluation `calib_evaluation_20261130T082247.json`, supplement
  `calib_v5_supplement_r2.json`; commits `64e67962`, `ff54c172`);
- `P5_15_S56_REPORT_ii.md` (the t_SP extrapolation and the SP work list).

**Measured vs projected.** Every SP figure below is PROJECTED, because no SP instance has run past cycle 2. The
calibration figures are measured.

**Objective convention:** € of total discounted cost; Q_b settlement excluded in full; e_b = Q_b − w_b·C_central
(per-block error against the central reference).

## Decisions needed

1. **(Expert) The SP stopping criterion: the frozen proposal does not hold on A.**
   - Your frozen decision rule fired its "propose" branch: both blocks enter their allowance and stay. The level it
     proposes is L* = max(L_A, L_B) = 5.4766e-4 MW, B's level.
   - Added to production's certification, **L* stops A at cycle 52 with e_b = −579.34 €, 2.53× A's allowance of
     228.64 €**. So the proposal is not a sufficient condition on the two instances it was calibrated on.

   Options (A / B stop cycles; e_b at stop as a multiple of the allowance; stays inside to the cap?):

   | option | A | B | cost |
   |---|---|---|---|
   | (a) **L_min = 2.8243e-4 MW** (A's level) + production certification, **provisional, validated on held-out SP runs** (Decision 2) | 66; 0.993×; yes | 141; 0.093×; yes | SP pilot runs to K = 300 (below) |
   | (b) the frozen L* | 52; **2.53× (outside)** | 107; 0.587×; yes | — (not sufficient) |
   | (c) L* held for 10 consecutive cycles | 61; **1.28× (outside)** | 126; 0.068×; yes | — (not sufficient) |
   | (d) no ΔP criterion: every SP run to K = 300 | — | — | ≈ 1.1–1.9× the hours of (a) |

   The caveats on (a):
   - It holds A by construction and only just: A reached its level at k_in = 66 itself, so its margin is 0.7 %.
   - The two instances' levels differ by a factor of 1.94, so a fixed MW level is not yet shown to transfer.
   - On B, production's own field (`scenario_mismatch_p_rms_mw`) aggregates over blocks, so it is not the per-block
     quantity calibrated here. The criterion must be computed per block, as the max over blocks of the ΔP ω-RMS.

   **Planner: (a)** — with the first two SP runs carried to K = 300, so that L_min's stop cycle and e_b are read off
   them as a held-out check before the criterion is used to stop any SP run. If the check fails, fall back to (d).

   Four recorded margin predictions failed. All are classed "recorded, not a stop" in spec v5, and no run follows
   from them:
   - C4: on 2035|Summer, price_b(320) = +79.72 € against the 50 € bound;
   - C8: o2(140) = 56.45 € against [80, 130];
   - C10: L_2025|Winter = 2.824e-4 MW against the band's top of 2.5e-4;
   - C5: walls fast; B's peak RSS 4.14 GiB.

   No sign prediction failed. e_b has not settled on either block: on 2035|Summer it was still rising at 320.

2. **(Author) SP machine hours.** You asked me to price your option beside the full set.
   - **Basis:** per SP evaluation, t_SP = cycles × 307.6–452.0 s. That is the memory probe's cycle-2 and cycle-1 walls;
     it is an extrapolation.
   - K = 300 → **25.6–37.7 h per evaluation**.
   - Under criterion (a), the 2× EV exit cycles scaled by the calibration ratio (1.32–1.43) give **13.4–33.3 h per
     evaluation**.
   - Serial: one SP at a time (15 GiB). Every SP evaluation exceeds 4 h, so each launch is named by you before it runs.

   | option | evaluations | (a) with held-out check | (d) all to K = 300 |
   |---|---|---|---|
   | **Expert's: 2× only** — x0 + reference unit (the SP pilot, to K = 300) then the selected set {n5_y2030_p1_e4, n5_y2030_p1.25_e4}; 1× unit valued in the EV model | 4 | **78–142 h** | 103–151 h |
   | Expert's with the selected set as one plan (n5_y2030_p1_e4 only) | 3 | 65–109 h | 77–113 h |
   | Full set: {x0, n5_y2030_p1_e4, reference unit} × {1×, 2×} (+ n5_y2030_p1.25_e4 at 2×) | 6 (7) | 105–209 h (118–242 h) | 154–226 h (179–264 h) |

   **Not in either option, to be decided separately:**
   - wait-and-see bracket at 2× only (18 single-scenario evaluations): ≈ 10–11 h at K = 300;
   - dependence stress test (2 SP evaluations): 27–67 h under (a), 51–75 h at K = 300.

   **Planner: the Expert's 2×-only option, 4 evaluations (78–142 h)**, in this order:
   1. x0 at 2× to K = 300;
   2. the reference unit at 2× to K = 300 — these two validate the criterion;
   3. n5_y2030_p1_e4;
   4. n5_y2030_p1.25_e4.

   Steps 1 and 2 are the SP pilot of plan v4.1 §7 step 8. The pilot also measures t_SP, so the range for steps 3–4
   is re-priced after step 1.

## Blocked on the author

- **Push.** Commit `ff54c172` contains two files over GitHub's 50 MB warning size: B's
  `interface_duals_per_cycle.jsonl`, 61.7 MB, and `s56_cycle_capture.jsonl`, 61.3 MB. Both are under the 100 MB
  limit, so a push warns but is not refused. This follows the step 4 main commit precedent (`5f1db156`).
- **Decision 2**, after the Expert rules on Decision 1. Nothing is queued on the machine.

## Changed

| commit | content |
|---|---|
| `bc79c916` | TASKS: calibration ran (queue run 2: A 0.71 h, B 3.26 h, both records ok) |
| `64e67962` | `p515_s56_calib_v5_supplement.py` r1 (stopping-rule readings S0–S6) and output |
| `ff54c172` | supplement r2 (adds S7), the evaluation, the run evidence by the step 4 main rule (80 files committed, 2,849 hash-recorded), queue logs, manifest v2 `76befff1`, the Worker's report |

There are no changes to the spec, launcher, evaluator or production code.

## Found (measured)

| prediction | outcome |
|---|---|
| C1 prefix bitwise (must hold) | held |
| C2 A enters, k_in ≤ 100, \|e_b(140)\| ≤ 150 € | held (66; 16.71 €) |
| C3 B's verdict (recorded) | enters and stays, k_in 106 |
| C4 \|price_b(cap)\| ≤ 50 € | 2025\|Winter held (−40.87); **2035\|Summer failed (+79.72)** |
| C5 walls / RSS | **failed** (A 17.70 s, B 36.06 s mean/cycle, below range; B RSS 4.14 GiB) |
| C7 o1(140) | held (57.58) |
| C8 o2(140) ∈ [80, 130] | **failed** (56.45) |
| C9 at-limit counts (recorded) | equal to step 4 (A tso 24/648, B tso 24/1296, dso 0) |
| C10 L_A ∈ [3e-5, 2.5e-4] MW | **failed** (2.824e-4) |
| M1 | held (0 failed cycles) |
| B projection stop (4.5 h) | did not fire (3.255 h) |
| terminal step / threshold | A 4.39e-5, B 2.50e-6 |

**Decision-rule verdict:**
- 2025|Winter enters at 66 and stays to 140, at L_A = 2.8243e-4 MW.
- 2035|Summer enters at 106 and stays to 320, at L_B = 5.4766e-4 MW.
- R_eff, for information since it is not the frozen consequence: A 1.005 €, B 66.95 € (both at zero crossings of e_b).

## Not confirmed

- **Transfer to SP.** The calibration instances are x0 with 1 and 2 blocks. Every SP cycle count and hour figure is a
  projection, and so is the scaling of EV exit cycles by the calibration ratios.
- **Settled e_b limits** are not fitted: no extrapolation was validated on held-out cycles.
- The vm_stat snapshots are committed but not analysed.
