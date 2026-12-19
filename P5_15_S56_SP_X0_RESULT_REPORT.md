# P5.15 S56 order 7b-3: SP x0 evaluation, scoring and re-pricing of runs 2–3 (zero solves)

Worker report, 2026-12-01. No solve was run. The author ran the SP x0 entry (spec `754cf849`, ceiling 30 h) from the
pinned clone. This order copied its evidence into the main checkout, built and tested the SP evaluator, evaluated
x0 against P1–P8, re-priced runs 2–3 and ran the read-only n5 preflight.

## Blocked on Planner

1. **P4 failed. It is a sign prediction, which is a stop condition under CLAUDE.md.**
   - P4 said gross_SP(x0) ≥ 812,007,610.45 €. The measured gross_SP(x0) is **808,187,368.23 €**. That is
     **−3,820,242.22 €** (−0.47 %) below the EV x0 settled F_set.
   - The difference is not stopping slack. The sum of the two terminal bars is 18.65 € (SP 5.34 €, EV 13.31 €), so
     |difference| is 2.05 × 10⁵ times the bars. Both runs are settled (SP step/threshold 2.2 × 10⁻⁵).
   - The prediction carried its own caveat (AC power flow is nonconvex, so Jensen is not guaranteed). The comparability
     statement also says SP and EV levels are not comparable, because AA is forced off under the coupling in SP and is
     on in EV. The comparison the study defines is the within-SP ΔF(plan − x0), which needs run 2.
   - The addendum names no fallback for P4. **Ruling requested:** may n5_y2030_p1_e4 (run 2) launch, or does P4 go to
     the Expert first?
2. **P1, P2 (RSS part) and P8 failed as margin predictions. Read literally, that is also a stop condition.** All three
   failed in the favourable direction, meaning cheaper than predicted:
   - P1, wall: 18.00 h against 24–30 h;
   - P2, peak tree RSS: 15.88 GiB against 17–20.5 GiB;
   - P8, disk: 2.93 GiB against 4–7 GiB.

   **Ruling requested:** treat these as recorded misses, or as stops.
3. **There is little disk margin for run 3 (n7).** This is an author action, not a decision.
   - Free disk is 26.24 GiB by the launcher's measure (`shutil.disk_usage`, at 10:02Z). My evaluation read
     25.22 GiB at 10:01Z, so it moves by about 1 GiB within minutes.
   - n5 is projected to write 3.07–3.61 GiB. That would leave 21.6–23.2 GiB before n7, against the launcher's
     **21 GiB refusal**.
   - Deleting the superseded clone `/Users/micaelsimoes/Projects/s56_sp_clone_e6170060` (9.6 GiB; TASKS 7b-1) removes
     the risk. I am not permitted to delete it.
4. **The read-only n5 preflight from the clone reads `launchable`** (Found 8). It checks only the launcher's own
   sequence rule (x0 record_ok). It does not know about the prediction failures above.

## Changed

| commit | content |
|---|---|
| `f0a01f40` | `p515_s56_sp_eval.py` (evaluator), `p515_s56_sp_eval_tests.py` (tests **40/40 PASS**), test record `data/SRP1/Results/P515S56/sp_eval_tests_v1/` and its logs, manifest `sp_eval_tests_v1_manifest_sha256.json` |
| this commit | the x0 run evidence (copied from the clone), the evaluation `sp2x_v1/eval_x0/` and its logs, the n5 preflight record and logs, this report, and manifest `data/SRP1/Results/P515S56/sp2x_x0_run_v2_manifest_sha256.json` |

**Evidence copied from the clone** `/Users/micaelsimoes/Projects/s56_sp_clone_6b73641b` into the main
`data/SRP1/Results/P515S56/sp2x_v1/`, at the same relative paths:
- `campaign_s56sp2x_v2_x0/`;
- `s56sp2x_v2_x0_{launcher.json, live_per_cycle.jsonl, samples.jsonl, launcher_pid.txt}`;
- `run_x0_launch_{stdout,stderr}.log`.

How the copy was made and checked:
- 1,000 files, 103,220,705 bytes.
- Every target was checked to be absent before copying, so no file was overwritten.
- `diff -rq` shows the copy byte-identical. The only differences are the files that stay in the clone, plus one empty
  directory tree (`planning_read/Results/Logs`, which holds no files).

**Kept in the clone, hash-recorded only,** in `sp2x_v1/eval_x0/clone_only_inventory.json` (956 files,
3,049,582,586 bytes):
- the five eval-dir files over 50 MB:
  - `s56_cycle_capture.jsonl`, 345,767,004 B, `dc142cb8…`;
  - `interface_duals_per_cycle.jsonl`, 346,174,846 B, `ba061d8b…`;
  - `pf_entry_stride_s39_D.jsonl`, 184,974,280 B, `65392c9d…`;
  - `results/SRP1_distributed_terminal.xlsx`, 111,489,308 B, `6a99bfca…`;
  - `results/FrozenSMOPF/matched_success_DSO_node7_case33_2_2025_Autumn_cycle7.pkl`, 67,222,764 B, `cbb79985…`;
- the 951 IPOPT logs under `data/SRP1/Results/P56A/evals/p515s44_s56sp2x_v2_x0_b2e0028cc638bb44_run/logs`
  (1,993,954,384 B).

I checked `s56_cycle_capture.jsonl` independently with `shasum -a 256`, and it matches.

**Under the manifest rule** (`p515_s56_sp_launch.py --manifest`), the following are hash-recorded and not committed:
`.pkl`, `.xlsx`, `/results/`, `/planning_read/`, `/esso_capture/`, and anything over 50 MB.

**No launcher, spec, harness or production edit.** Instance:
- spec `frozen_sp2x_spec_v2_754cf849.json`; campaign `s56sp2x_v2_x0` (campaign spec `3e0feb00`);
- eval key `b2e0028cc638bb44…`, candidate key `dcb43218986e026f…`;
- plan x0 (I = 0); clone HEAD `6b73641b`.

**The evaluator** writes only a new `--out`, and refuses if it exists. It reads the files the order names
(`per_cycle_record.jsonl`, `s56_cycle_capture.jsonl` and the launcher record), plus:
- the live per-cycle record;
- the 5 s samples;
- `network_ipopt_solve_records.jsonl`;
- the tail state;
- the cost breakdown.

Each file is read from the main copy when present, otherwise from the clone. It writes every input's root, bytes and
sha256.

Safety measures:
- `SolveProfileGuard(permitted=())` is installed before any repository import and verified with verify(0) in both
  modules.
- pickle is blocked (0 calls).
- The formulas are in the module docstring.

Reused by import:
- from `p515_s56_search_driver`: `f_series`, `would_be_certification_cycle`, `bar_at`, `triangle_bound`,
  `guards_exact`, `solve_profile_reconciliation`, `map_record` (the exit view, called with read_cycle = k\*),
  `identity_tolerance` and `write_once_json`;
- from the launcher: `record_ok`.

**One adaptation, stated:** the EV *settled* view (`map_record` at depth settled) refuses SP dirs with
`missing ['pricing']`, because the SP harness path writes no `s56_pricing_terminal.json`.
- S is an inline expression inside `map_record`, with no function to call. It is therefore evaluated on the
  `f_series` output with `map_record`'s own formula: max − min of F over the last W = 10 cycles.
- Test T2 shows this expression equals `map_record`'s V\[S\] **bitwise** on three committed EV settled records.
- PR, A, G and the settled gates are not computed for SP.

**Tests (40/40 PASS, zero solves):**
- T1, end-to-end on the committed smoke. It reproduces the 7b-2 report:
  - gross(3) 890,819,080.84 €, with total = I + gross − TV exactly;
  - IPOPT iterations 3,677 / 2,881 / 2,231;
  - walls 392.0 / 271.9 / 218.5 s; terminal phase 581.0 s;
  - peak 15.51 GiB, in the terminal phase;
  - its clone-only IPOPT inventory equals the committed `run_x0_ipopt_logs_sha256.json` file by file (60 files).
- T2: S equals `map_record`, bitwise.
- T3–T8: synthetic tests of k\*, the last-window rule, tail depth, IPOPT sums and mismatch detection, walls, RSS
  phases and plateau, and prediction scoring. They include the closed boundaries, the sign flag and the
  certification-status fallback.
- T9: refusals.
- T10: guards.

**The evaluation** wrote `data/SRP1/Results/P515S56/sp2x_v1/eval_x0/sp_eval.json` (sha256 `dd0d5bd9…`):
- exit 0;
- checks 20/20 ok;
- stderr 0 B.

## Found

Objective convention for every table below: EUR of total discounted cost. Gross is production
`gross_operational_cost`, settlement-excluded in full on the coupled arm, and F = I + gross(K) − TV(K). For x0, I = 0
and TV = 0, so F = gross = net.

### 1. Run identity and record

The run exited 0 with `record_ok` True:
- status certified, 300 cycles;
- solves 15,351 declared = 15,351 observed, with the reconciliation via the harness identity;
- prefix gate held on 4/4 files;
- 0 fires, 0 signals, guards 0, stderr 0 B.

Failures: 0 network failures of any class, 0 ESSO recovery events, 0 local-solve failures. 0 of 14,448 network IPOPT
solves ended non-Optimal, and 0 needed a non-primary attempt.

### 2. Certification, tail and settling

| quantity | value |
|---|---|
| first converged cycle (cycle_convergence True) | 200 (the first `boyd_all_pass`) |
| **k\*** (first consecutive_converged_cycles ≥ 10, production's rule as recorded) | **209** |
| streak resets after convergence | none (consecutive 101 at K = 300) |
| would certify on each of 291–300 | **yes**: consecutive 92–101, cycle_convergence True on all ten; live would_certify True on all ten |
| production-recorded certification | certified, certification_cycle 300 (stop disabled at 10⁹, restored to 10 at the end) |
| tail engaged | from cycle **201** (the first active cycle in the tail state), contiguous to 300: 100 cycles |
| tail depth in force | compl_inf_tol 1e-6 on all 48 network solves of every cycle 201–300 (cycle 200: 1e-4 to 5e-4); capture at K: 1e-6 for TSO, DSO5, DSO7, DSO9 |
| IPOPT floor status, last 10 cycles | above 460, at 20 |
| settled checks (map_record definitions; SP stop key) | all six True, so **settled** |

### 3. Terminal values

All values in EUR (objective convention above).

| quantity | value |
|---|---|
| F(300) = I + gross − TV | **808,187,368.23** (I 0.0, gross 808,187,368.2342727, TV 0.0) |
| identity: cost-breakdown total − (I + gross − TV) | **0.0** exactly |
| gross(300) = row settlement-excluded-in-full = record terminal gross = launcher terminal gross | all equal |
| gross(k) = Σ of the 12 capture blocks (`q_blocks` per_year_day), every cycle 1–300 | max \|diff\| 7.2e-7, within `identity_tolerance` |
| **S over the last W = 10** (291–300) | **12.42** |
| bar_F(300) (max step over 291–300) | 5.34; triangle bound 5.34 |
| **terminal step** \|F(300) − F(299)\| | **1.745** |
| threshold (objective_tolerance) | 80,818.74 |
| **terminal-step-to-threshold ratio** | **2.16e-5** (max over 291–300: 6.6e-5); equals the row's ratio and `rule_ten` |
| exit view at k\* = 209 | F(209) 808,186,664.01; bar 7,167.19; F(209) − F(300) = −704.23 |
| leak detector | 0 MWh, priced 0 € (within the 25 € ceiling) |

**Boyd ratios at cycle 300** (pass ≤ 1):

| channel | primal | dual | ρ after |
|---|---|---|---|
| V | 0.0130 | 0.0571 | 0.02599 |
| PF | **0.3328** (max) | 0.0410 | 0.1320 |
| ESS | 1.0e-21 | 7.0e-22 | 0.5767 |

`boyd_all_pass` True; ρ frozen. The ESS channel is numerically zero because x0 builds no storage.

### 4. Gross trajectory

The full per-cycle trajectory is in `eval_x0/sp_eval.json` → `trajectory`. Each cycle carries gross, the capture
sum, F, the step, the ratio, S, the consecutive count, Boyd max, ρ, tail state, wall, RSS and IPOPT counts. Values in
EUR (objective convention above).

| cycle | gross | \|step\| | step / threshold | consecutive |
|---|---|---|---|---|
| 1 | 2,589,342,647.44 | — | — | 0 |
| 2 | 1,221,384,733.31 | 1,367,957,914 | 5,283 | 0 |
| 3 | 890,819,080.84 | 330,565,652 | 2,706 | 0 |
| 10 | 815,151,970.49 | 2,432,790 | 29.8 | 0 |
| 12 | 811,850,353.16 | 1,479,497 | 18.2 | 0 |
| 20 | 809,009,723.36 | 9,410 | 0.116 | 0 |
| 50 | 808,361,995.92 | 10,096 | 0.125 | 0 |
| 100 | 808,219,745.23 | 490 | 0.0061 | 0 |
| 200 | 808,194,620.77 | 315 | 0.0039 | 1 |
| 209 (k\*) | 808,186,664.01 | 158 | 0.0020 | 10 |
| 250 | 808,187,394.44 | 1.02 | 1.3e-5 | 51 |
| 300 | 808,187,368.23 | 1.75 | 2.2e-5 | 101 |

- Gross first falls below the EV x0 F_set (812,007,610.45) at **cycle 12**, and stays below it through 300. The
  maximum over cycles 12–300 is 811,850,353.16.
- The step/threshold ratio first falls below 1 at cycle 19.
- Over the tail (201–300) gross ranges by 4,480 €, with its minimum 808,186,625.09 at cycle 210.

### 5. Walls

Source: production `cycle_wall_s`, plus the launcher's phase walls.

| quantity | s |
|---|---|
| **child wall (parent view; P1's quantity)** | **64,789.4 (18.00 h)** |
| build / initialisation round / cycle 1 | 134.8 / 159.8 / 391.1 |
| mean cycles 2–300 (median) | **212.0** (212.0); range 203.7–261.3 |
| mean over the tail (201–300, 100 cycles) / pre-tail 2–200 | 214.3 / 210.9 (+1.6 %) |
| mean cycles 1–50 / 251–300 | 220.3 / 213.6 |
| Σ cycle walls | 63,783.7 |
| **terminal phase** (last INFO line → child end) | **598.3** (smoke: 581.0) |
| other (child − build − init − Σ cycles − terminal) | 112.9 |

### 6. Memory

GiB = 2³⁰ bytes.

| quantity | value |
|---|---|
| **peak tree RSS** (5 s samples; P2's quantity) | **15.88**, at cycle 29 (2026-11-30 13:47:58Z) |
| peak reached (≥ 98 % of the in-cycle max) | cycle **8** |
| max in-cycle tree RSS per 25-cycle window | 15.76 (1–25), 15.88 (26–50), then 15.02–15.47 (51–300) |
| growth after cycle 50 (max 51–300 − max 1–50) | −0.42 |
| median child RSS per window | 14.39 (1–25), 14.92 (26–50), 14.34–14.80 (51–300) |
| terminal-phase tree peak | 15.57 (smoke: 15.51) |
| phase peaks: build / initialisation | 2.01 / 8.36 |
| harness child ru_maxrss | 15.37 (16,507,125,760 B) |
| swap used max / swap-out delta | 0.25 MB / 0 |
| min free + inactive | 12.74 |

**The plateau.** The child RSS rises 12.3 → about 14.3 GiB over cycles 1–10. It then moves within a 14.3–14.9 GiB
band for the rest of the run. The tree peak is set by cycle 29 and never exceeded, including in the terminal phase.

### 7. IPOPT iterations and disk

**IPOPT iterations,** network solves only (48 per cycle):

| | sum per cycle |
|---|---|
| initialisation round | 2,021 |
| cycle 1 / 2 / 3 | 3,677 / 2,881 / 2,231 (= smoke, bitwise prefix) |
| mean, cycles 2–50 | 2,066 |
| mean, cycles 51–200 | 1,842 |
| mean, cycles 201–300 (tail) | 1,976 (+7 % on entering the tail) |
| cycle 300 | 1,944 |
| total, cycles 1–300 | 578,933 |

The per-cycle `(n, sum)` from the solve records equals the live record on every cycle.

**Disk** (apparent bytes, measured in the clone):

| item | size |
|---|---|
| eval dir | 1.072 GiB, 996 files |
| IPOPT log dir | 1.857 GiB, 951 files |
| **P8 quantity (eval dir + logs)** | **2.93 GiB** |
| everything written (campaign root + run working dir + main-dir run files) | 2.94 GiB |
| main-checkout copy (this order) | 0.10 GB |
| free before launch | 28.44 GiB |
| free now | 26.24 GiB (launcher, 10:02Z) / 25.22 GiB (evaluator, 10:01Z) |

### 8. n5 preflight from the clone (zero solves)

Command, run from the clone with `NLP_SOLVER_PATH` and `LP_SOLVER_PATH` set:
`p515_s56_sp_launch.py --preflight --spec data/SRP1/Results/P515S56/sp2x_v1/frozen_sp2x_spec_v2_754cf849.json --entry n5_y2030_p1_e4`.
Both streams went to `sp2x_v1/preflight_v2_postx0_n5_y2030_p1_e4_{stdout,stderr}.log`.

Output:
`PREFLIGHT real n5_y2030_p1_e4: PASS status launchable; refusals []; disk free 26.2 GiB; guards zero True`.

- The sequence check reads the x0 launcher record as `ok` True.
- Code drift is [].
- The record `preflight/20261201T100218_n5_y2030_p1_e4/preflight.json` was copied to main. As in 7b-2, its
  `scratch_freeze/` stays in the clone.
- The real launch still needs `--wall-ceiling-h`.

### 9. Predictions P1–P8

Source: `sp2x_v2_predictions.json`, scored by the evaluator (`predictions_scored`). Euro values use the objective
convention above.

| id | kind | prediction | measured | outcome |
|---|---|---|---|---|
| P1 | margin | child wall 24–30 h | **18.00 h** | **FAILED** (below by 6.0 h), margin flag |
| P2 | margin | peak tree RSS 17–20.5 GiB, plateau by about cycle 50 | **15.88 GiB**; peak reached at cycle 8 (max at 29) | **FAILED** (RSS below by 1.12 GiB; plateau part held), margin flag |
| P3 | certification-status | k\* 150–260, about 25 % no certification by 300 | **k\* = 209**; certifies; would certify on 291–300 | **HELD** |
| P4 | sign | gross_SP(x0) ≥ 812,007,610.45 € | **808,187,368.23 €** (−3,820,242.22 €) | **FAILED**, sign flag |
| P5 | range, low confidence | gross 0.95–1.15 bn € | 808.19 M€ | **FAILED** (low) |
| P6 | identity | TV = 0, I = 0, leak 0 € | 0 / 0 / 0 | **HELD** |
| P7 | margin | 0 unrecovered | 0 (0 failures of any class, 0 ESSO events) | **HELD** |
| P8 | margin | disk 4–7 GiB | **2.93 GiB** | **FAILED** (below), margin flag |

**The Planner's post-smoke projection, beside the predictions** (TASKS 7b-2, recorded before the run):

| item | projected | measured | outcome |
|---|---|---|---|
| wall | 18.5–20.7 h (≤ 22.6 h with tail) | 18.00 h | missed low by 0.5 h; within the ≤ 22.6 h bound |
| disk | 3.1–3.7 GiB | 2.93 GiB | missed low |
| P5 | expected to fail low | failed low | held |

**P4 detail.** Objective convention: gross settlement-excluded in full, in EUR.
- gross_SP(x0) is 808,187,368.23 € (K = 300, settled, S 12.42 €).
- The EV x0 settled F_set is 812,007,610.45 €. It is recomputed here through `map_record`: pilot `x0_i1`, settled,
  S 13.45 €, bar 13.31 €. EV I = TV = 0, so F_set equals the EV gross.
- The difference SP − EV is −3,820,242.22 €, against a sum of bars of 18.65 €.
- On the rule-ten refinement, this licenses only "not stopping slack".
- Comparability caveat (`sp2x_v2_predictions.json`): AA is forced off under the coupling in SP and on in EV, so the
  levels are not comparable as a result. The defined comparison is the within-SP ΔF(n5 − x0), read beside
  ΔF_EV = −182,404.11 €.

### 10. Re-pricing of runs 2–3

All figures in this section are **PROJECTED** from the measured x0 phases (`eval_x0/sp_eval.json` → `repricing`).

The formula is wall(r) = build + terminal + other + r × (init + Σ cycle walls), with fixed = 845.9 s and scalable =
63,943.4 s. Here r is the plan/x0 ratio of the mean `cycle_wall_s` over cycles 2–300.

**EV evidence on plan/x0 wall ratios,** same launch and therefore the same contention:

| launch | n5_y2030_p1_e4 / x0 | n7_y2025_p0.25_e1 / x0 | staged 4-cohort / x0 |
|---|---|---|---|
| 2× pilot launch_001 (5 concurrent) | — (not in the launch) | 1.0700 | 1.1130 |
| 3× ladder launch_001 | 1.0477 | 1.0812 | — |
| 1.5× ladder launch_001 | 1.0492 | 1.0733 | — |
| 1× phase launch_007 | — | 1.0737 | — |
| SP memory probe (staged 4-cohort) / SP smoke x0, cycles 1 and 2 | 1.153 / 1.131 (larger plan; early cycles) | | |

- The 2× n5 EV records are not same-launch with an x0, so they are shown beside the table and **not used**. They give
  0.851 for phase2x_ev_v2 launch_006, which ran alone, and 1.030 for phase2x_notv launch_001.
- The bracket is r_low = the plan's minimum same-launch EV ratio, and r_high = max(those ratios, the SP probe 1.153).

| run | r | projected wall | projected disk (r × 2.93 GiB; + ESSO capture bound at r_high) | projected peak tree RSS |
|---|---|---|---|---|
| n5_y2030_p1_e4 | 1.048–1.153 | **18.8–20.7 h** | 3.07–3.61 GiB | 15.88–15.92 GiB |
| n7_y2025_p0.25_e1 | 1.070–1.153 | **19.2–20.7 h** | 3.13–3.61 GiB | 15.88–15.92 GiB |

- Runs 2 and 3 in sequence come to about 38.1–41.4 h of machine time.
- Each run is inside the 30 h ceiling. The launcher's projection stop would fire only if the mean wall exceeded about
  355 s per cycle.
- The ESSO capture bound is 832,333 B per round. It is taken from the memory probe's staged plan, which had cohorts at
  three nodes; x0 writes 0. It adds about 0.23 GiB.
- The projected RSS uses the probe/smoke child-RSS ratios at cycles 1–2, which were 0.997 and 1.003.

**RSS against the Advisor's 19 GiB threshold:**
- the measured x0 plateau peak is 15.88 GiB, which is **≤ 19 GiB**, so the 7a condition for running the wait-and-see
  bracket at k ≤ 2 during runs 2–3 is met on x0;
- the plan runs are projected at 15.9 GiB;
- the bracket's own memory is not measured here.

**Disk against the launcher's 21 GiB refusal:**
- before n5: 26.24 GiB free, which is launchable;
- after n5: 21.6–22.1 GiB at the evaluator's 25.22 GiB reading, or 22.6–23.2 GiB at the launcher's 26.24 GiB reading;
- before n7, the margin over the refusal is therefore only about 0.6–2.2 GiB, minus the main-checkout copy of the n5
  evidence (about 0.1 GB). See Blocked 3.

## Not confirmed

- **Why gross_SP(x0) is below EV x0.** The cause is not investigated: this order has zero solves and no diagnosis
  scope. Three candidates are not ruled out:
  - AC nonconvexity;
  - the AA-off versus AA-on path reaching a different point;
  - a convention difference between the SP coupled gross ("settlement-excluded in full") and the EV gross. The EV
    gross is production gross at one scenario, which per the driver's `SETTLEMENT_DERIVATION` excludes the whole
    settlement.
  I checked only that SP gross equals the sum of its 12 capture blocks on every cycle, and that the EV F_set
  reproduces through `map_record`.
- **The re-pricing ratios are EV ratios under 5-way contention, or early-cycle SP ratios for a larger plan.** No SP
  run with storage has gone beyond cycle 2. The ESSO work per cycle under nine scenarios with storage is unmeasured.
- **Free disk fluctuates by about 1 GiB within minutes** on this APFS volume: 25.22 GiB at 10:01Z, 26.24 GiB at
  10:02Z. I did not investigate the cause (purgeable space or snapshots are possible).
- **The plateau definitions are mine,** not the prediction's: peak reached ≥ 98 % of the in-cycle max, and 25-cycle
  windows. The prediction's "plateau by about cycle 50" was scored against the first one.
- **What `other_s` is.** The 112.9 s between rounds is not attributed to a cause.
- **The bracket's memory** under concurrency with an SP run is not measured. 7c is unbuilt.
- **The IPOPT dylibs are not hashed.** This is unchanged from 7b-1.
- **Scope of the "kept in the clone" listing:** the x0 eval dir and its IPOPT log dir only. The clone's
  `preflight/*/scratch_freeze/` files are not copied and not inventoried, as in 7b-2.
