# P5.15 S56 6f — fixed-plan settled launches (ladder 3×, ladder 1.5×, 2× no-TV) built, frozen, preflight and resume checks passed; overnight queue built (Worker report, 2026-11-27)

Authority: `TASKS.md` "Order (author, 2026-11-26, on report (ii))" steps 6d and 6f, "Author decisions (2026-11-26,
later)" (1) and (2), "Machine queue (Planner)"; the Planner's 6f task (objective, predictions, queue, not-permitted list).
Read: `CLAUDE.md`, `CLAUDE.local.md`, `P5_15_S56_PHASE1X_CONFIRM_READY_REPORT.md` and the driver's confirmation section
(`6a249e3d`, `3639bb96`), `P5_15_S56_TV_REPRICING_V2_REPORT.md` §§ 5–7, `P5_15_S56_CALIB_V4_READY_REPORT.md`, the
harness S56 key block (`s56_terminal_value_in_objective`, `validate_s56_ev_plan`, `s56_ev_plan_in_key`,
`apply_s56_ev_plan_settings`; read only).

**Solve claim.** Nothing was solved and nothing was launched. Every test, freeze, preflight-only run, resume check,
probe and dry form ran under an armed `SolveProfileGuard(permitted=())`, verified at 0 (pickle blocked, 0 calls where
the scripts block it). The three new roots hold only their spec and freeze logs. No existing root was written:
`phase1x_ev_confirm_v1/`, `phase1x_ev_v1/`, `phase2x_ev_v2/`, `phase2x_ev_v3/`, `pilot_ev_v1/` and `step4_calib_v2/`
were only read (the `step4_calib_v2` listing is identical before and after the calibration dry forms).

**Objective convention** (for the runs' output; no system value is computed here): F = I(x) + gross_operational_cost −
TV credit, € of total discounted planning cost (oracle mapping v2; gross settlement-excluded). dF_set = F_set(x) −
F_set(reference), both at K_EV = 300, same price level and TV flag. No-TV run: the TV credit in F is the reporting credit
production still evaluates with the flag off (not in the objective); F_noTV = I(x) + gross is recorded per plan in the
results' `prediction_inputs.terminal_components`.

## Blocked on Planner

**1. The calibration steps of the queue cannot launch as things stand; the queue stops safely before them.** Two
causes, both found at zero solves with the calibration launcher's own `--check`:

- **(a) Caused by this task — my committed test evidence collides with the calibration v4 collision scan.** The v4 spec
  refuses any *tracked* file under `data/` (outside its own main dir) containing one of its identifiers
  (`s56s4calib_v4_calib_A/B`, `step4_calib_v2`, `frozen_step4_calib_spec_v4_`), and any file *name* under
  `P515S56/` containing one. My queue test (F10, tests v1) used a stub calibration spec named
  `frozen_step4_calib_spec_v4_test.json`; the committed `fixed_plan_tests_v1/fixed_plan_tests.json` and
  `fixed_plan_tests_v1/manifest_sha256.json` (commit `781ed2a2`) carry that string, and five untracked stub files of the
  same name sit under `fixed_plan_tests_v1/f10/`. **`--check` now exits 2 on A and B** (it passed 9/9 in the 6b
  report). A launch in this state would write a REFUSAL record `v4_calib_A_launcher.json` (exit 3) — write-once, so A
  could never run under v4.
  - Fixed going forward: the test now uses a neutral stub name and asserts that no test output carries an identifier;
    tests v2 (`fixed_plan_tests_v2/`) are clean of them.
  - Not fixable by me: the two v1 files are committed, and removing them is a deletion of committed artefacts (not
    permitted). **Option (recommended): authorize `git rm` of the two v1 files plus moving the untracked
    `fixed_plan_tests_v1/f10/` tree out of `P515S56/`** (≈ 1 min, zero solves; tests v2 replaces v1 as evidence); then
    `--check` should pass on A again (to be re-run). Alternative: a calibration spec v5 whose scan excludes the test
    directory (the expert / Planner's spec; not mine).
- **(b) Pre-existing in 6b — B can never launch under spec v4 once A has run.** `p515_s56_step4_calib.collision_scan`
  checks `root_absent` for **both** campaign roots on every prelaunch, so after A's run B is refused with "collision
  scan check root_absent:A failed: … exists", and the refusal record `v4_calib_B_launcher.json` would be written.
  Shown at zero solves: `collision_scan` on an in-memory copy of the v4 spec whose root A points to an existing scratch
  directory returns `root_absent:A False` and that refusal (probe script in the session scratchpad; guard 0). 6b's
  tests did not exercise B after A. **Needs a launcher fix (scan only the instance's own root, or exclude the sibling
  root under the own main dir) and a spec v5** — the Planner's call; I changed nothing there.
- **What the queue does about it (my change, inside its scope):** before each calibration launch it runs the launcher's
  own read-only `--check --spec S` and stops with **exit 65** if it fails, so the launcher is never run into a refusal
  and nothing is written in `step4_calib_v2/`. As things stand the overnight queue therefore runs steps 1–4 and stops at
  step 5 (exit 65). If (a) is resolved, A runs and the queue stops at step 6 on (b), again without writing.

**2. Build form: a separate module, not an edit of the driver (decision; needs confirmation).** The task asked to
extend the 6a mode; TASKS 6f says "same mode, same file". Every `--phase-run` refuses on code drift against the
spec's frozen `code_sha256`, and the frozen 6a spec `c01db7c8` (queue step 1, not yet launched) froze the driver of
`6a249e3d`. Editing `p515_s56_search_driver.py` would make the 6a launch refuse (exit 2). So:
- `p515_s56_fixed_plan.py` imports the driver and, **for specs carrying `phase.fixed_plan` only**, routes five driver
  functions (`code_hashes` + this module's sha256; `verify_predecessors_at_launch` + the fixed-plan launch checks;
  `_phase_initial`; `_phase_stepper`; `_write_phase_results`). Every other spec gets the driver's own functions (F1).
- The launch path is the driver's own `phase_run` (lock, drift refusal, hash chain, interruption/resume, ceiling,
  preflight-only, write-once results) and `HarnessOracle`.
- The driver file is byte-identical to its blob at `6a249e3d` and `3639bb96` (F4); the 6a resume check still passes
  16/16 on the frozen 6a root (F4).
- Option: edit the driver as TASKS says and re-freeze 6a into `phase1x_ev_confirm_v2/` (≈ 15 min, zero solves; the 6a
  ready report priced this). I did not, because the queue names `phase1x_ev_confirm_v1` launch 001.

**3. `evaluated_as` readings in the predictions files** (statements verbatim; readings mine):
- **L3-T** (the 3× trigger): "beats by ≥ R" read on dF values: fires iff F_set(n9_y2030_p1_e4) − F_set(n5_y2030_p1_e4)
  ≤ −R, or F_set(n5_y2030_p1_e4) − F_set(x0) > −R. The plan v4.1 §3 class (V_pair, A_sum, gates) is reported beside.
  Option: read it with `P.classify_settled` instead (determinate improver only).
- **P1**: V_pair = S_g(no-TV) + S_g((i)) + |ΔPR| + G + G, S_g = max − min of I + gross over the last 10 cycles (the
  stopping slack of the quantity compared); the standard `P.v_pair` beside. **P2**: the standard `P.v_pair` (S on the
  (i)-convention F of both runs); the S_g variant beside. The v2 repricing's no-TV V_pair used gross-series S as well.
- **R-pairs** (§3a.4(c) trigger): |dF_noTV*(x, n5_y2030_p1_e4) − dF_noTV^fixed(x, n5_y2030_p1_e4)| > R for some x,
  with dF_noTV^fixed from the (i) records' I + gross_K (equal to the v2 repricing's `no_tv` dF to < 1e-6 € on the 4
  plans, checked when the file was generated).
- **R-conv**: dF_c* = dF_noTV* + (dF_c^fixed − dF_noTV^fixed), c = (iii), (v), the constants taken from
  `tv_repricing_v2.json` (sha recorded in the file).
- **L15-b**: break-even m* = the zero of the linear interpolation between the two price levels whose dF_set values
  bracket 0; the held-out error at every level not used by that fit is reported. Levels come from the committed roots by
  exact eval key: 1× (`phase1x_ev_v1`), 2× (`phase2x_ev_v3` incl. its cached pilot records, `phase2x_ev_v2`), 3×
  (`ladder_3x_v1`), 1.5× (this launch). n5_y2030_p1_e4 has no 1× settled record and n9_y2030_p1_e4 no 2× settled
  record, so those plans have fewer points.
- **M** (must hold, each launch): exit_code 0 and `guards.child_exit_0`; `local_solve_failures` 0; the
  reconciliation holds (harness identity or the extended ESSO reconciliation); status settled with K = cycles_run =
  cap = 300. The driver itself exits 5 on any non-settled plan; the other items are verdicts of
  `p515_s56_fixed_plan_eval.py` (exit 5 when M fails).

**4. Queue resume rule (decision).** "A step whose launch logs already exist is skipped" and "it resumes at the first
step not done — use each launcher's own resume rules" were combined as: a phase step with **results** is done
(skipped if `confirmation_complete`, else the queue stops with 5); a phase root with **logs but no results** is resumed
with its next invocation number (the driver moves the interrupted launch aside; its 4 h ceiling applies). A
calibration step with a **record** is done (skipped if the record meets the launcher's own success condition, else
stop); logs without a record stop the queue (exit 3; the roots are write-once). Option: never resume automatically
(stop on any log without results).

**5. The queue runs B right after A** (the Planner's queue order), whereas the 6b report asked for the Planner to read
A's record first. Moot while Blocked 1(b) stands.

## Changed

| commit | content |
|---|---|
| `223c92c2` | `p515_s56_fixed_plan.py`, `p515_s56_fixed_plan_eval.py`, `p515_s56_fixed_plan_resume_check.py`, `p515_s56_fixed_plan_tests.py`, `s56_overnight_queue.sh`, the three predictions files |
| `781ed2a2` | tests v1 evidence (60/60) — **collides with the calibration v4 scan, Blocked 1(a)** |
| `4b1b7100` | the queue's calibration pre-check (exit 65) and its tests; neutral stub naming |
| `4a167d2b` | tests v2 evidence (62/62; no calibration v4 identifier in any output) |
| this commit | the three frozen roots (spec + freeze logs), preflights, resume checks, evidence manifest `fixed_plan_ready_evidence_manifest_sha256.json` (`4ca6fd7e…`; 39 committed files + 9 scratchpad files hash-recorded), this report |

No harness, production, driver, policy or existing-root change. `TASKS.md` not edited.

**`p515_s56_fixed_plan.py`** (sha256 `a75a23fb…`, frozen in all three specs).
- `fixed_harness_config(level, tv)`: at (1.0 or 2.0, TV True) it IS the driver's `phase_harness_config` (F4: equal to
  the harness of `feb487b7`, `c01db7c8`, `600bbceb`, `18a224d1`); otherwise the 2× configuration with
  `flex_price_multiplier` and `s56_terminal_value_in_objective` set at both depths and nothing else changed.
- `fixed_spec`: levels {1.0, 1.5, 2.0, 3.0}; TV flag; reference = a plan of the block, or x0 served from at most one
  cache root (the 6a form; F4 shows the 6a declaration reproduces `c01db7c8`'s keys and cache index); exit records and
  the exit-view check only where the cache root holds one; real: exactly 5 plans, e_EV 17,494 €, K_EV 300, ceiling 4 h,
  predictions with the must-hold `M`; the raw-text disk scan of `data/SRP1/Results` for the plans' settled keys; the
  capture checklist (the 1× phase items + per plan F_set / dF / pairs / V_pair, I / gross / TV at K, F_noTV, S over
  I + gross, SoH per cohort and the SoH-floor sidecar at K, the within-cohort simultaneity diagnostic, the TV flag
  read back in the child).
- No-TV: no cache root allowed; `tv_comparison_index` locates exactly one (i) settled record per plan in the
  comparison roots (else refused — the task's STOP), checks that the comparison configuration differs from this one
  only in the TV flag, and proves the isolation (below). Re-verified at every launch.
- `fixed_step` (pure) and `fixed_terminal_report` (per plan F_set, dF_set, class, band, V_pair, gates, checks, leak;
  every pair with dF and V_pair; exit fields only where an exit record exists); `fixed_prediction_inputs` (M inputs
  per evaluation, `terminal_components` per plan from the files, walls, RSS).
- CLI `--fixed-freeze` and `--phase-run` (passed to the driver's main with the routing); other driver modes refused.

**`s56_overnight_queue.sh`**: steps, skip / resume / stop rules, refusals before step 1 (another queue running;
tracked files not clean; free disk below the need), the calibration pre-check, `--check` read-only form, one UTC line
per step, `caffeinate -i` around the whole queue, both streams of every launch in its own root. Its name and contents
do not contain the harness hazard string (F9).

**The three frozen specs** (frozen from `781ed2a2`, code clean; stderr of every freeze empty):

| root | spec sha256 | level, TV | reference | plans (I(x), €) |
|---|---|---|---|---|
| `ladder_3x_v1` | `a856b2529ecb6b3d875f9dd8e77153c8fcbd6186aa58818229b4603db98a596e` | 3.0, True | x0 (plan) | x0 0; n7_y2025_p0.25_e1 317,957.01; n5_y2030_p1_e4 944,672.09; n5_y2030_p1.25_e4 992,268.11; n9_y2030_p1_e4 944,672.09 |
| `ladder_1p5x_v1` | `c0ba857de0637875d2d626fe22e5dc65828334eb279280f98158358fcb4541ae` | 1.5, True | x0 (plan) | the same five |
| `phase2x_notv_v1` | `a025204c0ac5c329dc5281159f602c5ad0c0b344217b9e738f888155376c13ca` | 2.0, **False** | n5_y2030_p1_e4 (plan) | n5_y2030_p1_e4 944,672.09; n5_y2030_p1.25_e4 992,268.11; n5_y2030_p1_e3.5 850,386.09; n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 992,268.11; n5_y2030_p0.75_e3 708,504.06 |

All: B = 1,000,000 € (every plan within it); R 10,000 €, e_EV 17,494.05 €, K_EV 300, block 5, concurrency 5 × 3.29
GiB; ceiling 4.0 h with the frozen settled projection κψt₃₀₀ = 3.09 h; collision scan 74,084 keys vs 399 tracked
artefacts, 0 collisions; disk scan 0 hits over 27,435 evaluation records; no cache source; predictions embedded
(`ladder_3x_v1_predictions.json` `c6ca8aaf…`, `ladder_1p5x_v1_predictions.json` `0ec21734…`,
`phase2x_notv_v1_predictions.json` `e22dd6bb…`).

## Found

### 1. Harness acceptance (zero solves, F2)
- The harness accepts **1.5 and 3.0** on S56 EV entries, and **2.0 with the TV flag False**: the parent validators
  accept; `freeze_campaign_spec` froze x0 and the reference unit at both depths (scratch dir outside the repository,
  removed); keys recompute; the entries carry the multiplier (with the harness's flex label, as at 2×).
- The eval keys of the whole domain (37,042 plans × 2 depths) at 1×, 2× (i), 1.5×, 3× and 2× no-TV are 74,084
  distinct each and **pairwise disjoint** (10 pairs, 0 shared).

### 2. No-TV cache isolation (zero solves, in the spec and re-verified at launch)
- **The (i) records exist for all five plans** (the task's STOP condition does not apply), all in `phase2x_ev_v2`,
  status settled: n5_y2030_p1_e4 launch 6 (`241b04a8…`, F_set 811,825,206.34 €); n5_y2030_p1.25_e4 launch 7
  (`bda68ee7…`, 811,827,874.42); n5_y2030_p1_e3.5 launch 7 (`54477e41…`, 811,849,253.25);
  n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 launch 8 (`17144f60…`, 811,838,178.60); n5_y2030_p0.75_e3 launch 7
  (`f355ea4c…`, 811,871,051.83). The two-unit plan's lattice label in the 2× records is
  `n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5`.
- **Isolation, on every plan and both depths:** the no-TV key differs from the (i) key (settled: `fc268353…` vs
  `241b04a8…`, `03696562…` vs `bda68ee7…`, `01ff78a7…` vs `54477e41…`, `57cc770e…` vs `17144f60…`, `3881adc7…` vs
  `f355ea4c…`) and equals the key of the entry without the TV option (the harness keys the flag only when True; the
  ESS parameters file `SRP1_ESS_Params.json` declares no `in_objective`, production's default is False, so "absent"
  and "False" are the same computation). No record of `phase2x_ev_v2`/`v3` carries a no-TV key; the disk scan finds
  none on disk; the spec declares no cache source, so nothing can be served.
- At launch the comparison index is re-located and must equal the frozen one: a tampered comparison record and a
  dropped comparison root are both refused (zero-solve probe; not a committed test).

### 3. Budget and the ladder limitation (verified with the lattice's own `investment_cost`)
- Every 2025 1 MVA / 4 MWh single-node plan exceeds B: n5/n7/n9_y2025_p1_e4 **I = 1,271,828.03 € > 1,000,000 €**.
- The 2035 1 MVA / 4 MWh plans are **within** B (I = 791,958.06 €) but are not in the ladder (at 2× n5_y2035_p1_e4 was
  worse than n5_y2030_p1_e4 by +169,397 €, repricing v2 §5). So the limitation is "no 2025 1 MVA plan (budget); no
  2035 1 MVA plan (not selected)".

### 4. Derived values in the predictions files (read from committed records before any run)
- 2×: dF_set(n5_y2030_p1_e4 vs x0) = **−182,404.10968244076 €** (v2 launch 6 vs pilot x0_i1, = the v3 pool);
  dF_set(unit vs x0) = **−21,851.60880291462 €** (pilot unit_i1 vs x0_i1; record shas in the file).
- 1×: dF_set(unit vs x0) = **+78,737.78733992577 €** (`phase1x_ev_v1` pool, launch 7 records).
- L15-a interpolation at 1.5×: **+28,443.089268505573 €** (the mean of the two).
- No-TV fixed-dispatch dF vs n5_y2030_p1_e4 (I + gross_K of the (i) records): p1.25_e4 +982.19; p1_e3.5 +16,779.64;
  two-unit +10,638.17; p0.75_e3 +32,935.36 € — equal to the v2 repricing's `no_tv` rows (< 1e-6 €).

### 5. Tests (zero solves; stderr empty)
- **Tests v1 `fixed_plan_tests_v1`: 60/60** (825 s; from `223c92c2`, code files clean; `2a6ed0d0…`). Committed in
  `781ed2a2` — see Blocked 1(a).
- **Tests v2 `fixed_plan_tests_v2`: 62/62** (881 s; from `4b1b7100`, code files clean; `3f9c4338…`, manifest
  `33c2f813…`): v1's 60 plus F10 Q6 (the calibration pre-check failing stops the queue with exit 65 after steps 1–4;
  no launcher record, no launch log in the calibration dir) and the assertion that no queue output and no test-tree
  name carries a calibration v4 identifier (a `git grep` of the committed v2 files for the four identifiers finds
  none). **v2 is the evidence to read; v1 is superseded (Blocked 1(a)).**
- By group (v2): F1 routing / step / report 7/7; F2 acceptance and key disjointness 4/4; F3 the three real specs in
  process 6/6 (refusals: a no-TV spec with a cache root; comparison roots on a TV-True spec; 4 plans; level 2.5; a
  reference neither a plan nor cached; a plan over B; **a no-TV plan without an (i) record**; predictions without M);
  **F4 identity 9/9** (driver unedited; `feb487b7`, `600bbceb`, `18a224d1`, `c01db7c8` rebuilt with the routing
  installed: **0 differing paths** each, volatile fields and collision_scan excluded; the 6a resume check 16/16); F5
  stub end to end 6/6 (CLI freeze, the author's single-launch command exact text, state = in process, re-issue
  refused, evaluation exit 0); F6 stub no-TV 4/4; F7 kill and resume at all 8 transitions 8/8; F8 review exit 5 and
  ceiling exit 6 2/2; F9 commands 2/2; **F10 the queue on stub roots 12/12** (step 1 through the driver on a stub
  confirmation root, steps 2–4 through the module, stub calibration launcher: `--check` form, all six steps exit 0,
  re-run skips all six with no new log, stop on failure at step 2 (exit 5) and again on re-run, a SIGKILL during step
  1 then resume with invocation 002 and the stale queue lock taken over, calibration A not ok stops before B, refusals
  before step 1 for disk / dirty checkout / a live queue lock, the calibration pre-check failing stops at step 5 with
  65, no v4 identifier in any output).
- The existing driver suites (phase tests, gate) were not re-run: the driver, policy and harness files are unchanged.

### 6. Freeze, preflight, resume check (zero solves)
- Preflight-only, each root: **PASS**; next action launch 1 = `fixed_plan_settled` settled × 5; cache records none;
  ceiling 0 + 3.09 ≤ 4.0 h; harness preconditions `[]`; memory 21.4 GiB available ≥ 16.45 GiB (read with this session
  open); no launch dir created. Records: `ladder_3x_v1_preflight` `c8b077c2…`, `ladder_1p5x_v1_preflight` `b6cecbd9…`,
  `phase2x_notv_v1_preflight` `a8e3b448…`.
- Resume / dry check: **ladder_3x 17/17** (`05d2b309…`), **ladder_1p5x 17/17** (`95724485…`), **no-TV 18/18**
  (`e0eb3988…`): spec, levels and harness = `fixed_harness_config` now; plans in order within B; predictions sha;
  checklist, collision and disk scans; no-TV isolation; no code drift (driver files + module); root holds only spec +
  freeze logs; launch checks hold (module committed clean); first action = one settled block of exactly the five in
  order; ceiling; memory; disk 77.9 GiB free ≥ 5 × 547 MiB.
- Queue `--check` (real configuration, from `4a167d2b`, exit 0, zero solves; output hash-recorded, quoted because it
  carries calibration identifiers): disk free 79,681 MiB vs need 11,364 MiB; step 1 would run the driver on
  `phase_spec_c01db7c8.json`; steps 2–4 would run the module on `a856b252`, `c0ba857d`, `a025204c`; **steps 5 and 6:
  the launcher's `--check` exits 2 now — the queue would stop at step 5 with exit 65** (refusals: `tracked_artefacts`
  = the two v1 test files; `file_names` = the five v1 stub files).

### 7. Dry forms of the read-only evaluation commands
- Calibration launcher `--check --spec frozen_step4_calib_spec_v4_cd6e4c52.json`: **exit 2**, A and B each refused on
  `collision scan check tracked_artefacts` and `file_names` (Blocked 1(a)); every other item held (required quantities
  9/9, roots absent, main dir not a predecessor); guard 0.
- Calibration evaluator `--dry-run-step4 --spec … --out <scratch>`: exit 0, stderr empty (output in the session
  scratchpad, not committed).
- The fixed-plan evaluation script ran on stub roots only (F5, F6, F8); on a real root it refuses until results exist.
  The 6a evaluation has no dry form; the 6a resume check ran (F4).

### 8. Projections (hours, disk)

| step | projection | basis |
|---|---|---|
| 1 6a confirmation (1×) | 2.48–2.72 h | Planner (report (ii)); frozen block projection 3.09 h; ceiling 4 h |
| 2 ladder 3× | 2.48–2.72 h | Planner; frozen 3.09 h; ceiling 4 h |
| 3 ladder 1.5× | 2.48–2.72 h | as above |
| 4 2× no-TV | 2.48–2.72 h | as above |
| 5 calibration A | 0.73–0.80 h | 6b report (140 × 18.9–20.8 s) |
| 6 calibration B | 3.3–3.9 h | 6b report (320 × 37.5–44.3 s); projection stop 4.5 h |
| **total** | **14.0–15.6 h** (17.1 h if every phase block takes its frozen 3.09 h; 21.3 h worst case at the ceilings) | |

As things stand (Blocked 1) the queue stops after step 4: **9.9–10.9 h**.

**Disk need: 11,364 MiB ≈ 11.1 GiB** = 4 phase blocks × 5 × 550 MiB (the largest settled eval dir measured: 549.5 MiB
at 1×, 490.8 MiB at 2×) + A 72 MiB (140 cycles × 521 KiB, step 4 main A V-1) + B 292 MiB (320 × 933 KiB, main B V-1).
Free now: 79,719 MiB.

### 9. The commands (author, Terminal, Claude app closed)

The queue (one command; it refuses unless the checkout is clean for tracked files):
```bash
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && bash s56_overnight_queue.sh
```
Read-only status first (zero solves): `bash s56_overnight_queue.sh --check`.

The single launches, if run without the queue (each refuses if its `launch_001` logs exist):
```bash
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && caffeinate -i zsh -c 'R=data/SRP1/Results/P515S56/ladder_3x_v1; n=001; if [ -e "$R/launch_${n}_stdout.log" ]; then echo "launch_${n} logs exist: not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_fixed_plan.py --phase-run --root "$R" --take-over-stale-lock > "$R/launch_${n}_stdout.log" 2> "$R/launch_${n}_stderr.log"; rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launch $n exit $rc"; fi'
```
(the same with `R=…/ladder_1p5x_v1` and `R=…/phase2x_notv_v1`).

The evaluation of each root after its run (zero solves; exit 0 ok, 5 M failed, 3 a check failed, 2 refused):
```bash
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_fixed_plan_eval.py --root data/SRP1/Results/P515S56/ladder_3x_v1 --out data/SRP1/Results/P515S56/ladder_3x_v1_eval > data/SRP1/Results/P515S56/ladder_3x_v1_eval_stdout.log 2> data/SRP1/Results/P515S56/ladder_3x_v1_eval_stderr.log; echo "eval exit $?"
```
(1.5× after the 3× evaluation; the 1.5× evaluation reads the 3× root for L15-b.)

The zero-solve commands I ran (verbatim; `python` = the canonical interpreter, `R` = `data/SRP1/Results/P515S56`):
```bash
python -u p515_s56_fixed_plan_tests.py --out $R/fixed_plan_tests_v1 > $R/fixed_plan_tests_v1_stdout.log 2> $R/fixed_plan_tests_v1_stderr.log
python -u p515_s56_fixed_plan_tests.py --out $R/fixed_plan_tests_v2 > $R/fixed_plan_tests_v2_stdout.log 2> $R/fixed_plan_tests_v2_stderr.log
mkdir $R/ladder_3x_v1 && NLP_SOLVER_PATH=/usr/local/bin/ipopt python -u p515_s56_fixed_plan.py --fixed-freeze --root $R/ladder_3x_v1 --phase-id s56ladder_3x_v1 --oracle harness --flex 3.0 --tv-in-objective true --reference x0 --label x0 --label n7_y2025_p0.25_e1 --label n5_y2030_p1_e4 --label n5_y2030_p1.25_e4 --label n9_y2030_p1_e4 --predictions $R/ladder_3x_v1_predictions.json > $R/ladder_3x_v1/freeze_stdout.log 2> $R/ladder_3x_v1/freeze_stderr.log
mkdir $R/ladder_1p5x_v1 && (the same with --root $R/ladder_1p5x_v1 --phase-id s56ladder_1p5x_v1 --flex 1.5 --predictions $R/ladder_1p5x_v1_predictions.json)
mkdir $R/phase2x_notv_v1 && NLP_SOLVER_PATH=/usr/local/bin/ipopt python -u p515_s56_fixed_plan.py --fixed-freeze --root $R/phase2x_notv_v1 --phase-id s56phase2x_notv_v1 --oracle harness --flex 2.0 --tv-in-objective false --reference n5_y2030_p1_e4 --label n5_y2030_p1_e4 --label n5_y2030_p1.25_e4 --label n5_y2030_p1_e3.5 --label n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 --label n5_y2030_p0.75_e3 --comparison-root $R/phase2x_ev_v2 --comparison-root $R/phase2x_ev_v3 --predictions $R/phase2x_notv_v1_predictions.json > $R/phase2x_notv_v1/freeze_stdout.log 2> $R/phase2x_notv_v1/freeze_stderr.log
NLP_SOLVER_PATH=/usr/local/bin/ipopt python -u p515_s56_fixed_plan.py --phase-run --root $R/<root> --preflight-only --out $R/<root>_preflight > $R/<root>_preflight_stdout.log 2> $R/<root>_preflight_stderr.log
python -u p515_s56_fixed_plan_resume_check.py --root $R/<root> --out $R/resume_check_s56_<root> --predictions $R/<root>_predictions.json > $R/resume_check_s56_<root>_stdout.log 2> $R/resume_check_s56_<root>_stderr.log
bash s56_overnight_queue.sh --check
NLP_SOLVER_PATH=/usr/local/bin/ipopt python -u p515_s56_step4_calib.py --check --spec <the v4 spec>
python -u p515_s56_step4_calib_evaluate.py --dry-run-step4 --out <scratchpad> --spec <the v4 spec>
```

## Not confirmed

- **No real evaluation of any of the three specs exists.** Walls, RSS and convergence at 1.5× and 3× are unmeasured;
  the frozen block projection (3.09 h) is the 2× pilot's. A 3× run may settle differently (the 1× phase certified
  earlier than 2×; no trend is claimed).
- **The child reads back 1.5 / 3.0 / TV False only at run time.** Zero-solve evidence: the parent validators, the
  harness freeze and the keys (F2); the child's `apply_s56_ev_plan_settings` and `apply_flex_price_multiplier`
  read-backs were not exercised.
- **The fixed-plan evaluation script has run on stub roots only**; its file-based parts (`terminal_components`,
  `settled_by_level`, the independent re-read) were not exercised on real eval dirs through the script. The (i) records'
  `terminal_components` were computed on real dirs only inside the predictions generation (session scratchpad script,
  not committed; its values are in the predictions files with their formulas).
- **Calibration**: the launcher `--check` failures above are the only calibration evidence here; the B-after-A defect
  was shown on an in-memory spec copy, not by a launch.
- **Disk-scan scope**: every `evaluation_record.json` under `data/SRP1/Results` (27,435 files at the freeze). Not
  scanned: worktrees, archives, other `data/` cases, the session scratchpad.
- **Memory** was read with this session open (21.4 GiB available); the author runs with the app closed.
