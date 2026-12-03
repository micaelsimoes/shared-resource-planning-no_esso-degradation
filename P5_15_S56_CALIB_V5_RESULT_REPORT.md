# P5.15 S56 calibration (a) under spec v5: result (TASKS "Calibration (a) evaluation", 2026-11-30)

Worker report. **Zero solves**: the evaluator and the supplement each ran under an armed
`SolveProfileGuard(permitted=())`, verified at 0 (permitted 0, blocked 0). The supplement also blocked pickle loads (0).
Nothing was written into the campaign roots: a file list with sizes and mtimes of `step4_calib_v2/` taken before and
after the evaluation differs only by the 3 new evaluation files. Nothing was deleted or moved. The spec, launcher,
driver and production are untouched.

**Objective convention (every EUR value in this report):** EUR of total discounted cost.
- Q_b = settlement excluded in full (V-1 primary; pin excluded, salvage separate).
- e_b = Q_b − w_b·C_central.
- price_b = −Σ_agents(b) w·settlement_total.
- o1 = e_b − price_b; o2 = e_b − price_b + dual_b.

These are the spec's `objective_convention` and `decision_rule.operational`.

## Blocked on Planner

1. **The frozen proposal, applied to the run it was calibrated on, stops A outside A's allowance.** The decision rule
   gives "both enter and stay", so the frozen consequence is the proposal: interface ΔP ω-RMS ≤ L\* = max(L_A, L_B) =
   **5.4766e-4 MW**. That is B's level; A's own level is 2.8243e-4 MW.
   - Added to production's certification (S1), the proposal stops **A at cycle 52** with e_b = **−579.34 EUR**, which is
     2.53× A's 228.64 EUR allowance.
   - It stops **B at cycle 107** (= K_old) with e_b = 110.13 EUR, which is 0.587× B's allowance.
   - Taking the smaller level instead (S7, L_min = 2.8243e-4 MW) stops A at 66 and B at 141, both inside their
     allowances and staying inside to the cap.
   - Choosing between the frozen proposal, L_min and a per-block level is not mine to make (Expert / Planner). The table
     in "SP pricing inputs" gives every reading I computed.
2. **Margin predictions that failed.** The spec classes all of them "recorded, not a stop", and no campaign follows from
   them. Flagged per CLAUDE.md.
   - **C4**: on 2035|Summer, price_b(320) = +79.72 EUR, above the 50 EUR bound.
   - **C8**: o2(140) = 56.45 EUR, outside [80, 130].
   - **C10**: L_2025|Winter = 2.824e-4 MW, above the band's top of 2.5e-4 MW.
   - **C5** (resources): mean walls were below their ranges (A 17.70 s against 18–26 s; B 36.06 s against 38–52 s). B's
     peak child RSS was **4.135 GiB**, above the 4 GiB line.
   - **No sign prediction failed.**
3. **Two committed files exceed GitHub's 50 MB warning size.** Under the step 4 main precedent, B's
   `interface_duals_per_cycle.jsonl` (61.7 MB) and `s56_cycle_capture.jsonl` (61.3 MB) are committed. Both are under the
   100 MB hard limit, so a push will warn but should not be refused. B's V-multiplier sidecar (113 MB) is hash-recorded
   only, as the precedent does with sidecars.
4. **Information.** The queue logs are now committed. If a v5 `--check` were ever re-run, its `tracked_artefacts` scan
   would match them (the 6g rule). The calibration is complete, so nothing depends on that.

## Changed

| commit | content |
|---|---|
| `64e67962` | `p515_s56_calib_v5_supplement.py` r1 (zero-solve; formulas in its docstring), plus its output `calib_v5_supplement.json` (55fb84fd) and logs |
| this commit | supplement **r2**, which adds rule S7 (S0–S6 are bitwise equal to r1); output `calib_v5_supplement_r2.json` (94840cca) and logs. **The evaluation** `calib_evaluation_20261130T082247.json` with its stdout/stderr logs; launcher records, launch logs and pid files of A and B; this run's vmstat; `s56_overnight_queue_logs/` (8 files); the campaign-root evidence; the manifests; this report |

- **The evaluator is unchanged.** It ran on the real roots on the first attempt: exit 0, `errors {}`, stderr 0 bytes.
- **Its output path was new.** It writes `calib_evaluation_<UTC stamp>.json` with open mode `'x'`, so it cannot overwrite
  anything. No `calib_evaluation_*` file existed anywhere under `P515S56/`. v3 and v4 never produced an evaluation.
- **Manifest:** `step4_calib_v2/step4_calib_v5_calib_manifest_v2_sha256.json` (sha256 76befff1…, 2,929 files).
  - 80 files are committed (167,254,415 B). Everything else is hash-recorded only (696,107,385 B).
  - Its predecessor `…_manifest_sha256.json` (85859fdd) is also committed. It omitted the P56A working dirs.
  - v2 re-verified every v1 entry on disk (0 differences) and adds the P56A dirs, as the precedent did.
  - Cross-check: every file in each child's own `child_manifest_sha256.json` matches (A 470/470, B 1011/1011, 0
    mismatches).
- **Commit rule:** the step 4 main precedent (`5f1db156`, `step4_main_v2_manifest_sha256.json`), unchanged.
  - Committed: campaign-level json, `init_identity/`, and the 20 per-eval files of its `eval_commit_set`.
  - Hash-recorded only: everything else under the roots, including the `s56_interface_v_multipliers.jsonl` sidecar (A
    24.7 MB, B 113 MB), `network_ipopt_solve_records_append.jsonl`, `results/`, `planning_read/` and pkl.
  - Hash-recorded only: the P56A/evals working dirs of the runs (IPOPT logs).

## Run facts (measured; launcher records, queue log `queue_run2.log`)

| | A (2025\|Winter) | B (2025\|Summer + 2035\|Summer) |
|---|---|---|
| wall (launcher) | 22:54:47 → 23:37:38 UTC, **2,570 s = 0.714 h** | 23:37:42 → 02:52:59, **11,717 s = 3.255 h** |
| cycles / cap | 140 / 140 | 320 / 320 |
| exit, error, stop, SIGTERM | 0, None, none, none | 0, None, none, none |
| solves = (1 + n_dso)·n_years·n_days + n_esso per cycle × (cycles + 1) | 987 = 7 × 141, identity holds, blocked 0 | 3,531 = 11 × 321, identity holds, blocked 0 |
| local-solve failures / non-optimal blocks / ESSO recovery events | 0 / 0 / 0 (empty file) | 0 / 0 / 0 |
| tail-depth cycles | 38–140 (103) | 99–320 (222) |
| certification fields (structural; stop disabled) | every cycle from 37 converged (104 consecutive at cap) | from 98 (223) |
| production certification cycle (first ccc ≥ 10) | 46 = K_old | 107 = K_old |
| V-multiplier sidecar | 140/140 cycles captured, ok | 320/320, ok |
| disk (root + P56A run dir) | 73.9 + 86.1 MiB | 319.4 + 346.8 MiB |

The queue estimated 72 / 292 MiB of disk. That counted roots only; the measured total is **2.2× / 2.3× higher**.

## Found — recorded predictions against outcomes

The evaluator writes every outcome below (`predictions`), except C5's projection row and the RSS/wall rows, which come
from the launcher records and the supplement. The spec class is from `vi_predictions.classification`.

| id | prediction (frozen) | outcome | verdict |
|---|---|---|---|
| C1 | prefix bitwise on A and B (must hold, stop) | live monitor 0 mismatches; post-run all 4 files equal (A 46 cycles, 188 solve records; B 107, 864) | **held** |
| C2 | A enters and stays, k_in ≤ 100, \|e_b(140)\| ≤ 150 EUR | k_in **66**, cap − k_in 74, \|e_b(140)\| **16.71** | **held** |
| C3 | B 2035\|Summer verdict recorded, no direction | **enters and stays**, k_in **106**, cap − k_in 214 | recorded |
| C4 | \|price_b(cap)\| ≤ 50 EUR on both blocks | 2025\|Winter −40.87 (held); 2035\|Summer **+79.72** (failed) | **FAILED** (margin) |
| C5 | child RSS ≤ 4 GiB; mean s/cycle A 18–26, B 38–52 | A 2.591 GiB, **17.70 s**; B **4.135 GiB**, **36.06 s** | **FAILED** (both walls below range; B RSS above) |
| C6 | retired in v4 | nonzero fraction recorded beside: A tso 0.293, dso 0.312; B tso 0.201, dso 0.206 | — |
| C7 | o1_2025\|Winter(140) ∈ [40, 110] EUR | **57.58** | **held** |
| C8 | o2_2025\|Winter(140) ∈ [80, 130] EUR | **56.45** | **FAILED** (margin; 23.5 EUR below) |
| C9 | recorded only: at-limit count within 1e-8·max(1, v_max) at the cap | A tso **24/648**, dso 0/648; B tso **24/1296**, dso 0/1296 (= step 4's old-exit counts 24/0, 24/0); capture count equal; terminal cycle tail-depth; smallest DSO margin 1.98e-7 / 2.07e-7 pu | recorded |
| C10 | if A enters and stays, L_2025\|Winter ∈ [3e-5, 2.5e-4] MW | **2.8243e-4** (13 % above the top) | **FAILED** (margin) |
| M1 | F1 identities every cycle, adopted tolerance (recorded) | 0 failed cycles of 140 / 320; worst ratio (i) 0.151 / 0.125, (ii) 0.0056 / 0.0089; gauge ≤ 1.7e-11; pin 0.0 | **held** |
| projection (B) | stop if > 4.5 h at cycle 20 | 3.326 h projected (37.19 s/cycle over cycles 2–20); did not fire; actual 3.255 h (projection +2.2 %) | held |
| wall projections (v5 ready report) | A 0.73–0.81 h, B 3.33–3.94 h | A **0.714 h**, B **3.255 h**: both just below their ranges | missed low (timing only) |
| also recorded | terminal step / threshold | A **4.39e-5**, B **2.50e-6**; Boyd terminal max: A v 0.0667, B v 0.0438 | — |

C9 beside fields (terminal cycle):

| instance | min m at the limit | max m elsewhere | median of m × margin |
|---|---|---|---|
| A tso | 3.97 | 2.64 | 8.2e-8 |
| B tso | 3.88 | 3.81 | 1.0e-7 |

## Found — the Expert's frozen decision rule

Objective convention as stated at the top; allowance_b = (R/4)·w_b/Σ₁₂w, with R = 10,000 EUR and Σ₁₂w = 4,975.094.

| block | allowance | k_in (the smallest tail-depth k0 with \|e_b(k)\| ≤ allowance for every k ∈ [k0, cap]) | cap − k_in | enters and stays | L_b = max_{k ≥ k_in} ΔP ω-RMS (at cycle) | beside: max ΔQ / ΔV ω-RMS; max \|ΔP\| | largest \|e_b\| after k_in |
|---|---|---|---|---|---|---|---|
| 2025\|Winter (A) | 228.64 | **66** (tail-only reading 66) | 74 | **yes** | **2.8243e-4 MW** (66) | 4.22e-5 MVAr / 1.84e-3 kV; 1.60e-3 MW | 227.10 at 66 (0.993×) |
| 2035\|Summer (B) | 187.56 | **106** (tail-only 106) | 214 | **yes** | **5.4766e-4 MW** (106) | 7.06e-4 MVAr / 2.18e-2 kV; 4.63e-3 MW | 176.43 at 114 (0.941×) |

**Verdict: both calibration blocks enter and stay.** The frozen consequence is that the report proposes an added stopping
criterion, **interface ΔP ω-RMS ≤ 5.4766e-4 MW** (the larger of the two measured levels). It is a proposal only, with no
production change.
- **Where it would have stopped** (first cycle at which production's certificate holds and the calibrated block's ΔP
  ω-RMS is ≤ L\*):
  - **A at cycle 52.** e_b = −579.34 EUR, **outside** the allowance (2.53×).
  - **B at cycle 107.** e_b = 110.13 EUR, inside (0.587×), and it stays inside to the cap.
- **Both entries are marginal.** In each block, L_b is the ΔP at k_in itself, and e_b at k_in sits close to the
  allowance: A at 0.993× of it, B at 0.774×.
- **R_eff is not the frozen consequence here.** The evaluator computes it anyway; beside only:
  R_eff_b = 4 × min_{k ∈ [K_old, cap]} \|e_b(k)\| × Σ₁₂w / w_b.
  - A: 4 × 0.02298 × 4,975.09 / 455 = **1.005 EUR** (min at cycle 104).
  - B: 4 × 1.2557 × 4,975.09 / 373.26 = **66.95 EUR** (min at cycle 153).
  - These are minima over zero crossings of e_b, not settled values.

Terminal values and bars (`p515_s56_step4_main_evaluate.settling_bar`, last W = 20, h = 3):

| block | e_b(cap) | price_b | o1 | o2 | dual_b | e_b bar | o1 limit (S_b) | o2 limit (S_b) |
|---|---|---|---|---|---|---|---|---|
| 2025\|Winter (140) | **16.71** | −40.87 | 57.58 | 56.45 | −1.13 | range 1.92 (no validated extrapolation: steps of both signs) | 48.88 (8.71), validated | 48.35 (8.10), validated |
| 2035\|Summer (320) | **114.74** | **+79.72** | 35.02 | 34.93 | −0.096 | range 3.62 (not validated) | 26.11 (9.00), validated | 33.33 (1.61), validated |
| 2025\|Summer (320, merged-only) | 20.26 | −15.01 | 35.27 | — | −0.20 | range 0.46 | — | — |

- **Observation: e_b on 2035|Summer has not settled at the cap.**
  - Over cycles 310 → 320, e_b rose +0.34 EUR/cycle and price_b rose +0.46 EUR/cycle. o1 was still decaying.
  - e_b crossed zero near cycles 130–150 (min \|e_b\| 1.26 at 153) and has drifted up since. It is still 72.8 EUR inside
    the allowance at 320.
- **On 2025|Winter**, over 130 → 140 e_b rose +0.19 EUR/cycle and price_b +0.39 EUR/cycle.
- These are slopes over the last 10 cycles, not limits. No extrapolation was validated for e_b.

## SP pricing inputs

Objective convention as stated at the top. **MEASURED** = from these runs. **PROJECTED** = t_SP(n) = n × [307.6, 452.0] s,
the memory-probe cycle-2 / cycle-1 walls of the 3 × 3 SP instance (report (ii)). It is linear in cycles, and SP cycles are
unmeasured.

Measured per-cycle walls (`cycle_wall_s`):

| | mean | median | min | max | production-depth mean (n) | tail-depth mean (n) | Σ cycle walls | launcher wall |
|---|---|---|---|---|---|---|---|---|
| A | **17.70 s** | 17.64 | 15.34 | **26.18** | 17.17 (37) | 17.89 (103) | 2,478 s | 2,570 s |
| B | **36.06 s** | 35.46 | 33.38 | **63.85** | 36.63 (98) | 35.81 (222) | 11,540 s | 11,717 s |

### Stopping rules

Each rule's stop is the first cycle at which it holds. ccc(k) is production's `consecutive_converged_cycles`.
- S0: production's certification (ccc ≥ 10), the old rule.
- S1: S0 plus ΔP_calib ≤ L\*.
- S1a: S0 plus max over the instance's blocks of ΔP ≤ L\*.
- S2: S1a, held over 10 consecutive cycles.
- S3: S0 plus the block's own level.
- S4: L\* alone, with no certificate.
- S5: S0 plus production's own instance-level `scenario_mismatch_p_rms_mw` ≤ L\*.
- S6: certification length raised to the smallest N whose stop is ≥ k_in (handback 3's option).
- S7: S0 plus max_b ΔP ≤ L_min = 2.8243e-4 MW.
- oracle: k_in itself. It needs the whole run, so it is not a stopping rule.

Each "e_b" cell gives e_b(s) and \|e_b\|/allowance. "in/stays" says whether \|e_b(s)\| is within the allowance at s, and
whether it stays within to the cap.

| rule | A stop s | A e_b (× allow.) | A in/stays | B stop s | B 2035\|S e_b (× allow.) | B in/stays | B 2025\|S e_b | s/K_old A, B | s/300 A, B | step/threshold at s A, B | measured wall to s A, B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 46 | −1,129.86 (4.94) | no/no | 107 | 110.13 (0.587) | yes/yes | 340.96 | 1.00, 1.00 | 0.153, 0.357 | 8.8e-3, 4.5e-3 | 793 s, 3,910 s |
| **S1 = frozen proposal** | **52** | −579.34 (2.53) | **no/no** | **107** | 110.13 (0.587) | yes/yes | 340.96 | 1.13, 1.00 | 0.173, 0.357 | 1.2e-2, 4.5e-3 | 900 s, 3,910 s |
| S1a | 52 | as S1 | no/no | 107 | as S1 | yes/yes | 340.96 | 1.13, 1.00 | 0.173, 0.357 | 1.2e-2, 4.5e-3 | 900, 3,910 |
| S2 | 61 | −292.20 (1.28) | no/no | 126 | −12.79 (0.068) | yes/yes | 188.16 | 1.33, 1.18 | 0.203, 0.420 | 2.6e-3, 2.0e-3 | 1,058, 4,594 |
| S3 (own level) | 66 | −227.10 (0.993) | yes/yes | 107 | 110.13 (0.587) | yes/yes | 340.96 | 1.43, 1.00 | 0.220, 0.357 | 1.7e-3, 4.5e-3 | 1,146, 3,910 |
| S4 (no cert) | 52 | −579.34 (2.53) | no/no | 101 | 549.41 (2.93) | no/no | 612.26 | 1.13, 0.94 | 0.173, 0.337 | 1.2e-2, 1.8e-3 | 900, 3,698 |
| S5 (production field) | 52 | as S1 | no/no | 107 | as S1 | yes/yes | 340.96 | 1.13, 1.00 | 0.173, 0.357 | 1.2e-2, 4.5e-3 | 900, 3,910 |
| S6 (N_min A 30, B 10) | 66 | −227.10 (0.993) | yes/yes | 107 | 110.13 (0.587) | yes/yes | 340.96 | 1.43, 1.00 | 0.220, 0.357 | 1.7e-3, 4.5e-3 | 1,146, 3,910 |
| **S7 (L_min)** | **66** | −227.10 (0.993) | yes/yes | **141** | 17.46 (0.093) | yes/yes | 82.00 | 1.43, 1.32 | 0.220, 0.470 | 1.7e-3, 6.4e-6 | 1,146, 5,137 |
| oracle k_in | 66 | −227.10 (0.993) | yes/yes | 106 | 145.19 (0.774) | yes/yes | 369.17 | 1.43, 0.99 | 0.220, 0.353 | 1.7e-3, 7.6e-3 | 1,146, 3,876 |
| cap | 140 | 16.71 (0.073) | yes | 320 | 114.74 (0.612) | yes | 20.26 | 3.04, 2.99 | 0.467, 1.067 | 4.4e-5, 2.5e-6 | 2,478, 11,540 |

**PROJECTED** consequences for SP. Two unmeasured transfers are used:
- (i) the SP stops at the calibration instance's own cycle;
- (ii) the measured EV exit-read cycles (1× 79–88, 2× 119–185; report (ii)) are scaled by s/K_old.

| rule | A s/K_old | B s/K_old | (ii) 2× EV exit cycles × A ratio | (ii) × B ratio | t_SP at K = 300 | t_SP at 2× scaled cycles (A ratio … B ratio) |
|---|---|---|---|---|---|---|
| S0 (as now) | 1.00 | 1.00 | 119–185 | 119–185 | **25.6–37.7 h** | 10.2–23.2 h |
| S1 frozen proposal | 1.13 | 1.00 | 134.5–209.1 | 119–185 | 25.6–37.7 h | 11.5–26.3 … 10.2–23.2 h |
| S7 L_min | 1.43 | 1.32 | 170.7–265.4 | 156.8–243.8 | 25.6–37.7 h | 14.6–33.3 … 13.4–30.6 h |
| S2 persistence | 1.33 | 1.18 | 157.8–245.3 | 140.1–217.9 | 25.6–37.7 h | 13.5–30.8 … 12.0–27.4 h |

- **Ratios to K = 300.** On the instances themselves, the rules that stay inside the allowance on both blocks (S3, S6,
  S7, oracle) stop at **0.22 (A) and 0.35–0.47 (B) of K = 300**.
- **K_old.** K_old is the old certification cycle (A 46, B 107). Under S7, the A-and-B ratio range of 1.32–1.43 applied
  to the 2× EV exit range 119–185 gives about **157–265 cycles**. That is a projection, and it does not exceed 300.
- **Per-cycle wall** (measured): A 17.70 s mean (max 26.18); B 36.06 s mean (max 63.85, at a production-depth cycle).

## Not confirmed

- **Transfer to SP.** Nothing here measures SP cycles. The calibration instances are 1 and 2 blocks at x0. The
  projections use report (ii)'s two-cycle memory-probe walls and the EV exit cycles. Both transfers are labelled
  PROJECTED.
- **The settled values of e_b at either cap.** e_b's settling bar is a range (steps of both signs) on both calibrated
  blocks. 2035|Summer's e_b and price_b were still rising at 320. I did not fit them, because no fit is validated on
  held-out points.
- **S5's equality with the spec quantity.**
  - On A, production's `scenario_mismatch_p_rms_mw` equals the evaluator's per-block ΔP ω-RMS to a relative 3.7e-12 on
    all 140 cycles.
  - On B, production aggregates over the two blocks, so S5 is a different quantity there. It stopped at the same cycle
    on these data.
- **Disk per SP evaluation.** These runs give 1.14 MiB/cycle (A) and 2.08 MiB/cycle (B), roots plus P56A logs. I did not
  extrapolate them to SP.
- **vmstat.** The 7 snapshots are committed (A before/after; B before, 3 hourly, after) but not analysed here.
- **Scope of "no prior evaluation output".** I searched `find data/SRP1/Results/P515S56 -name 'calib_evaluation_*'`
  before running: none. That covers the whole P515S56 tree on disk, not other branches or worktrees.
- **Untracked v4-build stub files.** The scratch stubs under `step4_calib_v2/harness_checks_v4/stub/` (pdf and jsonl) were
  untracked before this task. They are not part of this evidence, and I left them as they were.

## Commands (verbatim)

```
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && D=data/SRP1/Results/P515S56/step4_calib_v2; NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_step4_calib_evaluate.py --spec $D/frozen_step4_calib_spec_v5_3f7246f9.json > $D/calib_evaluation_v5_stdout.log 2> $D/calib_evaluation_v5_stderr.log
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_calib_v5_supplement.py --evaluation $D/calib_evaluation_20261130T082247.json --out $D/calib_v5_supplement.json > $D/calib_v5_supplement_stdout.log 2> $D/calib_v5_supplement_stderr.log      # r1 (64e67962)
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_calib_v5_supplement.py --evaluation $D/calib_evaluation_20261130T082247.json --out $D/calib_v5_supplement_r2.json > $D/calib_v5_supplement_r2_stdout.log 2> $D/calib_v5_supplement_r2_stderr.log   # r2
```

Results:
- Evaluator: exit 0, stderr 0 bytes.
- Supplement r1 and r2: exit 0, 13/13 checks each. The checks are:
  - the first cert_10 cycle equals K_old on A and B;
  - step(cap) equals the record's `rule_ten`;
  - L\* equals the maximum of the two levels;
  - the spec and launcher-record sha256 match the evaluation's.

Evidence: `data/SRP1/Results/P515S56/step4_calib_v2/` and `data/SRP1/Results/P515S56/s56_overnight_queue_logs/`,
inventoried in `step4_calib_v5_calib_manifest_v2_sha256.json`.
