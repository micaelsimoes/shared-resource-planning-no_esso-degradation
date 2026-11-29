# P5.15 S56 — handback to the Expert: price-level sensitivity, terminal-value sensitivity, 1× confirmation (2026-11-29)

For the Expert, from the Planner. It covers what has run since report (ii) (`P5_15_S56_REPORT_ii.md`, 2026-11-26):
- the author's order on that report: the 1× settled confirmation, TV repricing, the calibration (a) build;
- the author's later decisions: the price-level ladder at 1.5× and 3×, the 2× run with TV out of the objective, and
  2× as the new baseline.

Every run here was launched from committed code under a frozen spec, with its predictions recorded before the run.
The evaluations ran zero solves under armed guards.

**Objective convention (every € figure and table, unless a table says otherwise):** F = I(x) + gross_operational_cost
− TV credit, in € of total discounted planning cost (oracle mapping v2; gross is settlement-excluded; K = 300 settled).
dF = F(x) − F(reference) at the same price level and TV flag.
Classes at R = 10,000 €: improver dF ≤ −R; worse dF ≥ +R; otherwise indistinguishable.

## Decisions needed (Expert)

1. **Manuscript framing: 2× as the baseline, 1× and 3× as the sensitivity (author's decision, 2026-11-26).**
   This changes the plan v4.1 / Expert record framing ("1× baseline; 2× the price condition"). The results below
   support it as a framing: the plan changes between 1.5× and 2×, and 3× keeps the 2× plan.
   - (a) Adopt the author's framing. Cost: manuscript text only; no runs.
   - (b) Keep 1× as the baseline, with 2× as the price condition. Cost: none.
   - **Planner: (a)** — it is the author's call on presentation; the evidence does not favour either.

2. **No-TV leak above its ceiling (formulation option).** In the 2× run without TV in the objective, the leak
   detector reads 96.96–172.86 € on all 5 plans, against a 25 € ceiling. It reads 0 € on the same plans with TV in
   the objective, and on all 15 TV-on settled runs of this round. It is not a gate (gates pass on all 5). Without the TV term,
   the ESSO has no incentive against cycling: EFC/day of the 2030 cohort rises from 1.07–1.08 to 1.20–1.26, and
   realized min SoH falls by 0.010–0.015.
   - (a) Disclose, and keep the formulation. The leak only appears in the no-TV sensitivity run; it is ≤ 1.7 % of R
     and changes no class. Cost: one sentence.
   - (b) The row-tolerance option (formulation change). Cost: re-certification of every result that uses the changed
     rows.
   - **Planner: (a).**

3. **Failed recorded prediction P1 (2× no-TV) — confirm the reading.** P1 stated that each plan's gross cost without TV
   is at most its gross with TV plus the pair resolution V_pair. On an exact optimiser it would hold with
   V_pair = 0, because the with-TV dispatch is feasible in the no-TV problem. It failed on 2 of 5 plans:
   - n5_y2030_p1.25_e4: Δgross +2,033.86 € against V_pair 1,450.17 € (+583.69 € beyond);
   - n5_y2030_p1_e3.5 + n9_y2030_p0.25_e0.5: +1,104.21 € beyond its V_pair 1,632.39 €.

   Planner reading: the settled ADMM recourse is a local, path-dependent point, not the exact minimum. The gap here is
   about 2–3 k€, well inside the calibrated exit error e_EV = 17,494 €.
   - The P1 prediction's frozen role was "recorded per plan, non-stopping"; no queued run depends on it.
   - It decides nothing reported at R, except the convention-(v) comparison in item 4, which it leaves indeterminate.
   - The no-TV verdict against x0 (margin 131.8 k€) is unaffected.

   Options:
   - (a) Accept the reading and disclose it as a resolution limit of the recourse. Cost: none.
   - (b) Zero-solve decomposition of Δgross by agent and block, including the leak in item 2, to name the mechanism.
     Cost: ≈ 1 h of Worker time; no solves.
   - **Planner: (a)**; (b) if you want the mechanism stated in the manuscript.

4. **TV convention: disclosure, plus information on the converter-exclusion ruling.**
   The convention of record stays (i): remaining-life fraction × SoH headroom. Item 5 of Found sets out what is robust
   and what is not.
   - **(iv) = (i) + converter residual is exact.** The converter residual is a plan constant, so the (i) runs are
     the re-optimised (iv) runs. Under (iv), n5_y2030_p1.25_e4 beats the 2× selected plan by −10,347 €. That is 347 €
     beyond R, with V_pair 1,386 €; I(p1.25) = 992,268 € ≤ B. You ruled to exclude the converter, so this is
     information, not a request: had the converter been included, the 2× selected plan would change, but only by a
     knife-edge margin.
   - **Under (v), the flip no longer clears R.** (v) = life-only + converter, the §3a.2 convention. At fixed dispatch
     it was −12,033 €; re-optimised, it is −9,519.56 €, 480 € short of R.
   - (a) A manuscript disclosure of convention dependence, as in Found 5. Cost: one paragraph.
   - (b) Change the convention. Cost: a formulation change, re-certification. Not proposed.
   - **Planner: (a).**

5. **SP machine hours — not yet.**
   - The decision waits for calibration (a). It is ready and is the next run (≈ 4.1–4.8 h).
   - Your frozen decision rule: propose an interface ΔP ω-RMS stopping criterion if the run stays within the
     allowance; otherwise report R_eff.
   - For sizing: each settled evaluation wrote ≈ 2.38 GiB (mostly IPOPT logs), 4.4× the earlier disk estimate.
     t_SP was extrapolated at 25.6–37.7 h per evaluation to K = 300 (report (ii)).

## Blocked on the author

- **Calibration (a) A then B** under the frozen spec v5 `3f7246f9`. It runs in Terminal with the Claude app closed,
  ≈ 4.1–4.8 h; B's upper end is near the 4 h line, and its projection stop fires above 4.5 h. The command was sent to
  the author separately.

## Changed

| commit | content |
|---|---|
| `6a249e3d`, `3639bb96` | 6a: 1× settled confirmation build, spec `c01db7c8` |
| `223c92c2`, `4b1b7100`, `4a167d2b`, `52e62f84` | 6f: fixed-plan settled launches; specs ladder 3× `a856b252`, ladder 1.5× `c0ba857d`, 2× no-TV `a025204c`; overnight queue |
| `a898e759`, `8fee5f96` | 6c / 6c′: TV repricing v1 and v2 (zero solves) |
| `5702e39e`, `00751859` | 6b: calibration spec v4 `cd6e4c52` (never launched) |
| `a0ad7a8b`, `878674ee`, `7bdc4e6f` | 6g: calibration spec v5 **`3f7246f9`**. Identifiers renamed and the launcher's root check made per-instance; v4 could never launch B after A, and collided with test artefacts. Caps 140/320, decision rule and predictions byte-equal to v4. |
| `bd714484`, `acd70319`, `8206b790` | run 1 evaluation (`P5_15_S56_RUN1_EVAL_REPORT.md`) |
| `ee9978ba` | run-1 roots committed by the S56 selection rule (648 files, 168 MB) |

There are no production or formulation changes.

## Found

### 1. Predictions against outcomes (overnight run 1, 2026-11-27, 4 launches, 20 settled evaluations)

| run | prediction | outcome | verdict |
|---|---|---|---|
| 1× confirmation | P-a none of the 5 closest rows improves on x0 | min dF +38,567.08 € | held |
| | P-b settled − exit offsets positive on ≥ 3/5 | 5/5 (+8,881.90 … +20,547.16 €) | held |
| | P-c must-hold (exit 0, no local-solve failure, settled at 300) | 5/5 | held |
| | P-d max offset ≤ 26,403.68 € | 20,547.16 € | held |
| ladder 3× | L3-a dF(n5_y2030_p1_e4) < −182,404.11 € | −408,424.98 € | held |
| | L3-b dF(n7_y2025_p0.25_e1) < −21,851.61 € | −83,300.63 € | held |
| | L3-T trigger for a full 3× phase | n9 is +17,304.08 € above n5_p1_e4 → **not fired** | no 3× phase |
| | wall 2.48–2.72 h | 2.4726 h | missed by 26 s (timing only) |
| ladder 1.5× | L15-a unit dF within ±R of +28,443.09 € (interpolated) | +36,642.29 € | held |
| 2× no-TV | P1 gross_noTV ≤ gross_i + V_pair | **failed on 2/5** | Decision 3 |
| | P2 gross − TV_i (no-TV) ≥ gross − TV_i (i) − V_pair | 5/5 | held |
| | §3a.4(c) trigger: re-optimisation moves a pair by > R | max 3,216.09 € | not fired |

All 20 runs:
- 0 ESSO recovery events, 0 local-solve failures, every gate passes;
- terminal step / threshold 6.0e-6 to 7.9e-4 (settled, not stopped);
- certification cycle k* 83–85 at 1×, 93–98 at 1.5×, 100–124 at 3×, 125–154 at 2× no-TV;
- launch walls 2.47–2.69 h.

### 2. The 1× result stands

None of the 5 rows nearest the boundary beats x0 once settled. All are worse by +38.6 to +60.8 k€, with V_pair
≤ 143 €. **The 1× plan is x0 (no storage).**

The exit-to-settled offsets at 1× reach 20,547 €, and 2 of 5 exceed the 2×-calibrated e_EV = 17,494 €. They stay
inside the row error e = 26,404 €. Every offset is positive: settling moved each row further from x0. No class
changed. The point remains a limitation of carrying e_EV from 2× to 1×.

### 3. Price-level sensitivity (TV in the objective, convention (i); dF vs x0 settled at each level, €)

| plan | 1× | 1.5× | 2× | 3× |
|---|---|---|---|---|
| n7_y2025_p0.25_e1 (unit) | +78,737.79 | +36,642.29 | −21,851.61 | −83,300.63 |
| n5_y2030_p1_e4 (2× selected) | — | +49,617.94 | **−182,404.11** | **−408,424.98** |
| n5_y2030_p1.25_e4 | — | +61,496.31 | −179,736.03 | −407,236.08 |
| n9_y2030_p1_e4 | — | +60,900.45 | — | −391,120.90 |
| **best plan** | x0 | **x0** | **n5_y2030_p1_e4** | **n5_y2030_p1_e4** |

- **3×** keeps the 2× plan family. n5_y2030_p1_e4 is lowest; p1.25_e4 is +1,188.90 € above it (inside R, so not
  determinate), and n9 is +17.3 k€ above it.
  - The 2× plan is reported as budget-limited at B = 1,000,000 € (author, 2026-11-26): every 2025 1 MVA / 4 MWh plan
    has I = 1,271,828.03 € > B.
- **1.5×** is still x0. Every storage plan is worse by ≥ 36.6 k€.
- **Break-even.** A linear interpolation between 1.5× and 2× puts it at 1.61× (n5_y2030_p1_e4) to 1.81× (unit).
  - dF is strongly non-linear in the price: the same lines miss the measured 3× values by +238 k€ and +255 k€ (24–25 × R).
  - **State the break-even as "between 1.5× and 2×" only**; do not quote the interpolated value.
- Missing cells ("—") have no settled record at that level. None was ordered.

### 4. TV out of the objective (2×, settled re-optimisation; delivers plan §3a.2 and §3a.4(b))

Objective of this run: F_noTV = I + gross_K (no TV credit).

| plan | dF_noTV vs n5_y2030_p1_e4 € | class |
|---|---|---|
| n5_y2030_p1_e4 | 0 | ref |
| n5_y2030_p1.25_e4 | +3,495.54 | indistinguishable |
| n5_y2030_p1_e3.5 + n9_y2030_p0.25_e0.5 | +13,854.27 | worse |
| n5_y2030_p1_e3.5 | +18,102.83 | worse |
| n5_y2030_p0.75_e3 | +33,621.27 | worse |

- **The 2× selected plan still beats x0 without TV, by −131,812.11 €.** That is inside the zero-solve bracket
  [−182.4, −131.3] k€ from the repricing.
  - Re-optimising without TV lowered I + gross by only 479.49 €, against a possible gain of up to 51,071.49 €.
  - x0's no-TV value is read from its TV-on record; x0 holds no storage (I = 0, TV = 0).
- Re-optimisation moved the fixed-dispatch pair values by 686–3,216 € only, so the zero-solve repricing was a good
  guide.

### 5. TV-convention sensitivity — what is robust and what is not (repricing v2, `8fee5f96`, plus item 4)

The TV term enters only the ESSO objective, so the feasible set does not depend on the convention.

**Robust under every convention (i)–(v) and no-TV:**
- the 2× selected plan beats x0;
- no plan beats x0 at 1× without TV;
- no late cohort is carried by salvage under (i)–(iv). Credit over V is 0.075–0.45 at 2× settled; under (v),
  0.46–0.62;
- the candidate-2 departure is closed.

**Convention-dependent:**
- **(iv)**: the exact p1.25 flip (Decision 4).
- **(v)**: no flip once re-optimised (−9,519.56 €, inside R).
- **1×**: the number of rows that become confirm-candidates against x0 under (ii)/(iii)/(iv)/(v) is 3/7/1/13 at fixed
  dispatch. Those classes were not re-run settled.

### 6. Calibration (a) — ready, not run

- Spec v5 `3f7246f9`: caps 140 (A) / 320 (B), C9 recorded only, your frozen decision rule.
- Tests 109/109. The dry run reproduces step 4 bitwise.
- The queue pre-checks pass for A and for B.
- B runs straight after A, gated by A's launcher record being ok (exit 0 at the cap, prefix gate held, no stop, no
  SIGTERM, no guard failure).

## Not confirmed

- **x0 without TV at 2× was not run.** It is read from x0's TV-on record (exact only if x0's dispatch is independent
  of the flag; x0 holds no storage).
- **The mechanism of the P1 failure and of the no-TV leak is not examined.** Decision 3(b) would do it.
- **1× settled values for the three 1 MVA plans, and a 2× settled value for n9_y2030_p1_e4**, do not exist; none was
  ordered.
- **1× convention-dependent confirm-candidates** were classified at fixed dispatch only.
- **About 21.7 GiB of disk** is unaccounted for: run 1 wrote 47.6 GiB, but free space fell only 25.9 GiB. Not
  investigated.
- **Calibration v5's live path** has not run: a real child process, the live prefix gate, B after a real A record.
- Evidence: `P5_15_S56_RUN1_EVAL_REPORT.md` (per-plan tables, k*, steps, walls), `P5_15_S56_TV_REPRICING_V2_REPORT.md`,
  `P5_15_S56_CALIB_V5_READY_REPORT.md`, `P5_15_S56_LADDER_NOTV_READY_REPORT.md`,
  `P5_15_S56_PHASE1X_CONFIRM_READY_REPORT.md`.
