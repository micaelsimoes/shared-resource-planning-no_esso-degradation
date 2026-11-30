# P5.15 S56 order 7b-2: SP 2x smoke, x0 at cap 3 (one run, 204 solves)

Worker report, 2026-11-30. The smoke ran once, from the pinned clone, with the exact command of the order. It
exited 0 and its launcher record is ok. The real x0 preflight now reads `launchable`.

## Blocked on Planner

1. **The projected real-x0 wall is below the recorded range P1 (24–30 h).** It projects to **18.5–20.7 h**. The
   formula is 300 × s/cycle + build + init round + terminal. The low end uses the cycle-3 wall (218.5 s). The high
   end uses the mean of cycles 2–3 (245.2 s), which is the launcher's own projection rate.
   - P1 is a margin prediction scored on the real run, so nothing has failed yet.
   - Three cycles do not establish a steady s/cycle. The wall fell 392 → 272 → 219 s while IPOPT iterations fell
     3,677 → 2,881 → 2,231.
   - A shorter run carries no risk. It matters only if the author sizes the real `--wall-ceiling-h` from P1. The
     projection stop acts from cycle 20 onward, on measured walls.
   - No ruling is needed unless the Planner wants P1 restated before launch.
2. **The projected disk use is below P8 (4–7 GiB).** It projects to **3.0–3.6 GiB**, or 3.1–3.7 GiB with the
   bias noted under Not confirmed. 29 GiB is free. No action is needed.
3. **How the run was attached.** The run was the foreground command of my Bash tool. After 180 s the tool
   environment moved it to a background task by itself. I did not detach it: there was no `screen`, `nohup` or `&`.
   The process stayed a child of the tool session, and both streams went to the named files. Only one copy ran, and
   nothing else heavy was running. Spotlight's `mds_stores` was at about 200 % CPU at launch. The Planner may want to
   tell the author that the real x0 runs from a Terminal window anyway (TASKS 7b-4).

## Changed

- **No code or spec edit.** The run executed the frozen smoke spec `69045da1` from the clone
  `/Users/micaelsimoes/Projects/s56_sp_clone_6b73641b` (HEAD `6b73641b`).
- **Copied from the clone into the main checkout**, at the same relative paths and verified byte-identical with
  `diff -rq`:
  - `data/SRP1/Results/P515S56/sp2x_smoke_v1/`:
    - `campaign_s56sp2xsmoke_v2_x0/` (campaign spec `d465af75`, eval dir `9ef7f0648f5ba856_x0_sp2x`);
    - `s56sp2xsmoke_v2_x0_launcher.json` (the launcher record, `aec44ab5…`);
    - `s56sp2xsmoke_v2_x0_live_per_cycle.jsonl`;
    - `s56sp2xsmoke_v2_x0_samples.jsonl`;
    - `s56sp2xsmoke_v2_x0_launcher_pid.txt`;
    - `run_x0_launch_stdout.log` and `run_x0_launch_stderr.log` (0 bytes).
  - `data/SRP1/Results/P515S56/sp2x_v1/`:
    - `preflight/20261130T113501_x0/preflight.json` (`5c133382…`);
    - `preflight_v2_postsmoke_x0_{stdout,stderr}.log`. These are new names; no existing file was overwritten.
- **New evidence, zero solves, in `sp2x_smoke_v1/`:**
  - `smoke_x0_summary_compute.py` (`def72ef9…`): the formula for every derived number below;
  - its output `smoke_x0_summary.json` (`9ed58333…`);
  - `run_x0_ipopt_logs_sha256.json` (`a38fe86a…`): a hash inventory of the 60 IPOPT logs, 37,208,065 bytes. The logs
    stay in the clone under `data/SRP1/Results/P56A/evals/p515s44_s56sp2xsmoke_v2_x0_9ef7f0648f5ba856_run/logs` and
    are hash-recorded only.
- **Manifest** `data/SRP1/Results/P515S56/sp2x_smoke_x0_run_v2_manifest_sha256.json`, written by the launcher's
  `--manifest` mode. Files are committed by its rule:
  - over 50 MB, never committed;
  - `.xlsx`, `.pkl`, `/results/`, `/planning_read/` and `/esso_capture/`, hash-recorded only.

  The terminal xlsx (113,269,322 bytes) and `esso_models_s39_D.pkl` are hash-recorded only.

## Found

**Instance.**
- Smoke spec `frozen_sp2x_smoke_spec_v2_69045da1.json`; campaign `s56sp2xsmoke_v2_x0`.
- Eval key `9ef7f0648f5ba856…`; candidate key `dcb43218986e026f…`.
- Plan x0 (I = 0). SRP1 grid 3 × 3, V-1 coupling, flex × 2, certification stop disabled, cap 3.

**Exit and identity.**
- Shell exit 0 and child exit 0, status `not_certified` (expected at cap 3), 3 cycles.
- **`record_ok` True** under the launcher's own definition:
  - error None and refusals [];
  - `exit_0`, `reached_cap` and `solve_identity_holds` all True;
  - monitor fires [], 0 signals, guards at 0 on six launcher modules;
  - lock released.
- **Solves: 204 declared = 204 observed** (permitted_solve = permitted_exec = 204, blocked 0, retries credited 0).
  Every network-failure class was 0, with 0 ESSO recovery events and 0 local-solve failures.
- Run window 11:03:51Z → 11:33:36Z. Child wall (parent view) 1,773.5 s; launcher wall 1,784.8 s.

**Walls (s).**

| quantity | smoke | probe (srp1grid, cap 2, 4-cohort plan) |
|---|---|---|
| build (child created → first IPOPT) | 135.1 | 131.7 |
| initialisation round (first IPOPT → round 0 drained) | 161.1 | — |
| cycle 1 (production `cycle_wall_s`) | **392.0** | 452.0 |
| cycle 2 | **271.9** | 307.6 |
| cycle 3 | **218.5** | — |
| terminal phase (last cycle INFO → child end) | **581.0** | — |

- Intervals between the cycle INFO lines: 270.6 s and 220.5 s, which agree with production's walls.
- The terminal phase is dominated by the xlsx export. `response_terminal.json` was written at 11:24:34, and the xlsx
  and `evaluation_record.json` at 11:32–11:33:09.

**Memory** (GiB = 2^30 bytes).

| | after cycle 1 | after cycle 2 | after cycle 3 |
|---|---|---|---|
| child RSS (production `rss_bytes`) | 12.43 | **12.77** (probe 12.81) | 13.12 |
| tree RSS at the INFO line | 12.98 | 13.08 | 13.39 |
| in-phase peak tree RSS (5 s samples) | 14.19 | 14.78 | 14.72 |

- **Peak tree RSS: 15.51 GiB**, at 11:31:22, in the terminal phase during the xlsx write. The probe's peak was
  15.03 GiB.
- Peak single process: 15.24 GiB (harness child). Child `ru_maxrss` 15.24 GiB; production state 14.45 GiB.
- Peak tree footprint 12.91 GiB.
- Per-phase peaks: build 1.77 GiB, initialisation round 8.30 GiB.
- Swap used stayed at 0.25 MB, with swap-out delta 0. Compressor ≤ 1.70 GiB. Minimum free + inactive was 13.44 GiB on
  a 32 GiB machine. At most one IPOPT ran at a time. No stop or flag fired.

**IPOPT iterations** (48 network solves per cycle; the 3 ESSO solves are not in these records).

| cycle | sum | median | max | non-optimal |
|---|---|---|---|---|
| 1 | 3,677 | 64 | 270 | 0 |
| 2 | 2,881 | 57 | 136 | 0 |
| 3 | 2,231 | 51 | 70 | 0 |

Per-solve lists are in `smoke_x0_summary.json` → `per_cycle[].ipopt_iterations`.

**Boyd ratios (primal / dual)** and terminal step-to-threshold.

| cycle | V | PF | ESS | objective change / tolerance |
|---|---|---|---|---|
| 1 | 920.0 / 80.76 | 9,743 / 21,979 | 5.3e-21 / 3.7e-23 | — |
| 2 | 295.9 / 31.46 | 376.1 / 7,482 | 1.3e-21 / 2.8e-23 | 5,283 |
| 3 | 95.30 / 9.591 | 275.3 / 1,258.9 | 3.7e-22 / 6.4e-24 | **2,706** |

- `boyd_all_pass` was False, with 0 stable cycles and `would_certify` False on every cycle. The tail was not engaged.
- The ESS channel is numerically zero because x0 builds no storage.
- A ratio of 2,706 at the cap means the run was stopped by the cap, far from settled. This is expected for a smoke.

**Terminal phase completed.**
- `M.read_record` (with `M.CAP` = 3) passed **12/12 checks**:
  - exit 0, cycles = cap, solve count exact, no local-solve failure;
  - cohort mode, κ/TV, slack 1e4 and flex × 2 read back;
  - staged plan, per-scenario coupling on every cycle (AA forced off), hook order;
  - cost breakdown written.
- Cost breakdown (`s56_cost_breakdown.json`). Objective convention: EUR of total discounted cost; gross is production
  `gross_operational_cost`, settlement-excluded in full; net = gross − TV; total = I + net.
  - I = 0.0
  - gross(3) = **890,819,080.84**
  - TV(3) = 0.0
  - net = 890,819,080.84
  - total = 890,819,080.84
- **total − (I + gross − TV) = 0.0 €.**
- gross equals the cycle-3 `gross_operational_cost_settlement_excluded_in_full` and the record's terminal gross. The
  contracted-excluded variant, 890,008,642.25, is not the convention used.
- Leak detector: 0 MWh, priced at 0 €, within the 25 € ceiling. All cost-breakdown checks were True.

**Required quantities.** All eight are captured:
- per_cycle_trajectory, live_per_cycle_record, k_star, would_certify_291_300, S_over_last_W,
  terminal_step_to_threshold, tail_depth and total_planning_cost_eur.

How each was checked:
- The pre-launch assertion held 8/8 with 0 missing.
- After the run, the fields are present:
  - `per_cycle_record.jsonl` has 3 lines carrying recourse, gross, terminal_salvage_value,
    consecutive_converged_cycles, cycle_convergence, local_solves_ok and objective_change_abs / tolerance / ratio;
  - `s56_cycle_capture.jsonl` has a header and 3 cycles;
  - the live record has 3 lines;
  - `convergence_depth_tail_state.json` and `evaluation_record.json` → `rule_ten` are present;
  - the cost breakdown is written.

**Prefix reference and real-x0 preflight (zero solves, from the clone).**
- `--preflight --spec …/frozen_sp2x_spec_v2_754cf849.json --entry x0` gave **PASS, status `launchable`**, refusals
  [], guards zero, disk free 29.3 GiB.
- The `sequence` check reads `smoke_record_ok` True. The reference files are hashed:
  - `per_cycle_record.jsonl` `3961b83e…`
  - `s56_cycle_capture.jsonl` `3283adab…`
  - `interface_duals_per_cycle.jsonl` `f6041ea3…`
  - `network_ipopt_solve_records_append.jsonl` `b9920a07…`
- It notes that the real launch still needs `--wall-ceiling-h`.

**Disk use, per cycle.**
- IPOPT logs: 19.88 MB through cycle 1 (initialisation round included), +9.75 MB in cycle 2, +7.58 MB in cycle 3. That
  is about 3.39 KB per IPOPT iteration in both cycles. The terminal phase wrote nothing to the logs.
- Eval dir: about 2.8 MB per cycle in the per-cycle files (`interface_duals_per_cycle` and `s56_cycle_capture` at
  about 1.1 MB each, `pf_entry_stride` 0.61 MB).
- Written once: about 134.5 MB, mostly the terminal xlsx.

**Projections for the real x0** (from `smoke_x0_summary.json` → `projections_real_x0`).

| | rate | projected wall | projected disk |
|---|---|---|---|
| low | cycle 3: 218.5 s/cycle, logs 7.58 MB/cycle | **18.45 h** (300 × 218.5 + 877.2 s) | **3.04 GiB** |
| high | mean of cycles 2–3: 245.2 s/cycle, logs 9.75 MB/cycle | **20.68 h** | **3.64 GiB** |

The fixed part, 877.2 s, is build 135.1 + initialisation round 161.1 + terminal 581.0.

**Predictions** (`sp2x_v2_predictions.json`, real x0). What a 3-cycle smoke can say about each:

| id | prediction | the smoke |
|---|---|---|
| P1 | child wall 24–30 h | projection 18.5–20.7 h, **below the range**; scored on the real run |
| P2 | peak tree RSS 17–20.5 GiB, plateau by about cycle 50 | 15.51 GiB at cap 3 (terminal phase); child RSS grows about 0.35 GiB per cycle over cycles 1–3; no plateau can be seen; not scorable |
| P3 | k* 150–260 | cannot speak: 0 stable cycles at cap 3 |
| P4 | gross_SP(x0) ≥ 812,007,610.45 € | cannot speak: gross(3) = 890.8 M€ and still falling 330.6 M€ per cycle |
| P5 | gross 0.95–1.15 bn € (low confidence) | cannot speak; gross(3) is already below the range's lower end and still falling |
| P6 | TV = 0, I = 0, leak 0 € | **holds on the smoke** |
| P7 | 0 unrecovered | **holds on the smoke** (3 cycles, 0 failures of any class) |
| P8 | disk 4–7 GiB | projection 3.0–3.6 GiB, **below the range** |

## Not confirmed

- **A steady s/cycle.** The walls are still falling at cycle 3. The projection uses only cycles 2–3, and the real
  run's rate after about cycle 20 is unknown. The child's CPU-over-wall ratio was 0.46–0.51; I did not investigate
  where the other half of the wall goes. Spotlight was active at launch.
- **The terminal phase at K = 300.** Here it took 581 s, dominated by the xlsx export of the terminal state. I
  expect its size not to depend on K, but that is not verified. The terminal-phase RSS rise was +2.1 GiB over the
  cycle-3 INFO-line tree RSS and +0.73 GiB over the in-cycle peak. Whether the same rise sits on top of the real
  run's plateau is not measured.
- **Bias in the disk projection.** The formula divides `interface_duals_per_cycle.jsonl` by 4 lines, because
  initialisation writes a line too. That initialisation line is only 12.8 KB against about 1.145 MB per cycle line,
  so the per-cycle eval growth is understated by about 0.28 MB. Over 300 cycles that is about 0.08 GiB, which puts the
  corrected range at about 3.1–3.7 GiB. I did not re-run the script, since its outputs are write-once.
- **The prefix-gate premise** (cycles 1–3 bitwise equal at cap 3 and cap 300) is still untested. It is tested live
  by the real run.
- **The IPOPT dylibs are not hashed.** This is unchanged from 7b-1.
- **Comparison with the probe is on walls and RSS only.** The probe evaluated a different plan (4-cohort staged), so
  its gross is not comparable.
