# P5.15 S56 — 1× settled confirmation built, frozen, preflight and resume check passed (Worker report, 2026-11-26)

Authority: `TASKS.md` "Order (author, 2026-11-26, on report (ii))" step 6a; `P5_15_S56_REPORT_ii.md` Decision 1 (a)
(author: "Agree on all") and Found §2–3; the Planner's 6a task (design constraints, predictions P-a..P-d and the
projection, the zero-solve tests). Read: `CLAUDE.md`, `CLAUDE.local.md`, `TASKS.md` 5a–5f and 6a,
`P5_15_S56_PHASE1X_READY_REPORT.md`, the driver's phase section (`phase_spec`, `phase_run`, `phase_replay`,
`continuation_source`, `build_cache_index`, `load_cache`, `map_record`), the policy's `phase_step`, `classify_settled`,
`exit_view_check`, and `p515_s56_phase_tests.py`.

**Solve claim.** Nothing was solved and nothing was launched. Every test, the freeze, the preflight-only run and the
resume check ran under an armed `SolveProfileGuard(permitted=())`, verified at 0. Pickle load/loads were blocked and
counted 0 times. The new root holds only its spec and its freeze logs. `phase1x_ev_v1/` and the 2× roots were only
read.

**Objective convention** (for the run's output; no system value is computed here): F = I(x) +
gross_operational_cost − TV credit, in € of total discounted planning cost (oracle mapping v2; gross is
settlement-excluded).
- dF_set = F_set(x) − F_set(x0), both at K_EV = 300. x0 is the 1× settled record of `phase1x_ev_v1`, served from the cache.
- dF_exit = F_exit(x) − F_exit(x0), both the `phase1x_ev_v1` exit runs.
- offset = F_set − F_exit, for the same plan.
- pair offset = dF_set − dF_exit = offset(x) − offset(x0).

Test values are SYNTHETIC: crafted, landscape or stub children.

## Blocked on Planner

Nothing blocks the launch. The spec is frozen, the preflight passes and the resume check holds 16/16. The command is
in §6. Below are the decisions I made myself. Each one needs a confirmation or a ruling. Changing any of them before
the launch costs a re-freeze into a new root `phase1x_ev_confirm_v2/` (zero solves, about 15 min).

1. **Build form: a mode of the driver, not a new script.**
   - A phase spec that carries `phase.confirmation_only` runs through the existing `--phase-run`. It uses the same:
     - lock, code-drift refusal and hash-chained launch records and manifests;
     - interruption handling and resume, ceiling and `--preflight-only`;
     - harness oracle (keys recomputed, per-child stdout/stderr) and mapping v2 (`4030508f`, `28ce9f08`).
   - Only two things differ:
     - the decision function (`confirm_step` replaces `P.phase_step`; `_phase_stepper` chooses between them);
     - the report (`confirm_terminal_report`).
   - Why: a new script would have had to copy `phase_run` and `phase_replay`, about 220 lines of the tested launch
     path. The mode reuses all of it. The policy module, the harness and production are untouched.
   - The author's command keeps the 1× form exactly.
2. **Ceiling: 4.0 h.** This is the CLAUDE.md threshold above which a run is the author's.
   - The frozen projection of the block is the phase's own settled projection, κψt₃₀₀ = 3.09 h, so a fresh launch
     passes (3.09 ≤ 4).
   - After a kill, a resume launches only while the interrupted hours plus 3.09 h stay within 4 h, that is, after at
     most about 0.9 h of interrupted work. Otherwise it exits 6 with an hours summary and launches nothing, and the
     author decides.
   - Option: a higher ceiling, which needs a re-freeze.
3. **The read-only check is the evaluation script, not `s56_phase_check.py`.**
   - `s56_phase_check.py` checks exit-depth criteria (certified, read_cycle < 300, wall 0.7–1.6 h). It would mark every
     settled run FAIL.
   - `p515_s56_phase1x_confirm_eval.py` writes only `--out` and is the check (§6).
4. **Readings in the predictions file** (`evaluated_as`; the statements are verbatim):
   - P-a: a row without a numeric dF_set is listed, not counted as holding. The plan v4.1 §3 class
     (`P.classify_settled`) is reported beside the dF-only band.
   - P-c covers, on each of the 5:
     - `exit_code.txt` 0 and `guards.child_exit_0`;
     - `local_solve_failures` 0;
     - `solve_profile_reconciliation.holds` (the harness identity or the extended ESSO reconciliation);
     - status `settled` with K = cycles_run = cap = 300.
   - P-d's threshold is the unit row's exact e, 26,403.679130911827 €, from the 1× marginal-value table (`phase_results.json` sha
     `ee346a21…`). The evaluation checks it bitwise against that table.
   - The projection ("2.48–2.72 h, peak RSS ≤ 3.29 GiB") is recorded as `projection` beside P-a..P-d. It is not given
     a P-identifier and does not stop the run.
5. **The driver exits 5 when any of the 5 is not `settled`** (`confirmation_not_all_settled`). This is the automatic
   form of P-c's "stop for the Planner". P-c's other items are evaluated after the run (exit 5 from the evaluation).
6. **`--cache-root` on a non-confirmation `--phase-freeze` is still silently ignored**, as before this build. I did not
   change it (outside scope). Option: refuse it there.
7. **Disk: 12.58 GiB free** at the resume check (`df`: 13 GiB, 99 % used).
   - The block needs about 2.7 GiB: 5 × the largest 1× settled eval dir, 0.53 GiB.
   - About 84 GB of the shared session scratchpad (`/private/tmp/claude-501/…/scratchpad`) is held by other agents'
     exports (`ex1`–`ex3`, `tvrep_export_*`, 9.3 GB each; `memprobe` 18 GB). They are not mine, and I did not touch
     them. Calibration (a), which runs next on this machine, may need the space.

## Changed

| commit | content |
|---|---|
| `6a249e3d` | code, tests, predictions file, test and gate evidence (before the freeze) |
| this commit | the frozen root, preflight, resume check, evidence manifest, this report |

**`p515_s56_search_driver.py`** (sha `17e84c56…`; new section "THE CONFIRMATION-ONLY PHASE"; dispatch at 5 call sites).
- `confirm_spec`:
  - the harness configuration is `phase_harness_config(data_root, 1.0)`. It must **equal the cache root's frozen
    harness field**, and R, e_EV and K_EV must equal the cache root's;
  - exactly one cache root. It must be terminated (results + manifest), with complete contiguous launches, the hash
    chain and every manifest hash verified, and its records indexed **from its launch records only**
    (`confirm_cache_source`). An interrupted launch's records are never indexed;
  - the freeze **refuses** unless x0 has its settled and exit records in the cache, every plan has its exit record, and
    **no plan has a settled record**;
  - a raw-text scan of every `evaluation_record.json` under `data/SRP1/Results` must find none of the 5 settled keys;
  - the cache-root key audit: tracked artefacts inside the root carry only indexed keys and no plan settled key;
  - capture checklist: the 17 items of the 1× phase plus 6 confirmation items;
  - real path: exactly 5 plans, price level 1.0, ceiling 4 h.
- `verify_confirm_cache_at_launch`: at every `--phase-run`, the cache root is re-indexed and must equal the frozen index.
- `confirm_step` (pure):
  - the first call refuses (exit 2, nothing written) without x0's settled record, or with any plan's settled record;
  - otherwise one action: **one settled block of exactly the 5, in the declared order**;
  - then termination: `confirmation_complete` (exit 0) or `confirmation_not_all_settled` (exit 5).
- `confirm_terminal_report` / `confirm_prediction_inputs`. Per plan:
  - F_set and dF_set; the class by `P.classify_settled(x, x0)`, with V_pair, A_sum and gates; the dF band;
  - the 1× exit class, recomputed;
  - `P.exit_view_check` against the 1× exit record, bitwise;
  - offset and pair offset;
  - leak, guards, reconciliation and settled checks;
  - the P-c inputs per evaluation: exit code, local-solve failures, cycles_run, cap and RSS.
- CLI: `--confirm-only` and `--confirm-label` (repeatable); `--cache-root` is reused. Refused with predecessor,
  continuation, ceiling or exit-view flags; `--confirm-label` without `--confirm-only` is refused.
- A spec without `phase.confirmation_only` runs exactly as before (C7, T17).

**New files:**
- `p515_s56_phase1x_confirm_eval.py` (`0037ad2e…`): the zero-solve evaluation and read-only check. It:
  - replays the chain and recomputes the report and prediction inputs, which must be byte-equal to the results;
  - independently re-reads `map_record(files, 'exit')` on each settled eval dir against the settled exit view and the
    1× exit run;
  - reports the prefix identity and the terminal step |F(300) − F(299)|;
  - gives verdicts on P-a..P-d and the projection.
- `p515_s56_phase1x_confirm_resume_check.py` (`140a26ea…`).
- `p515_s56_phase1x_confirm_tests.py` (`97b8b27b…`).
- `phase1x_ev_confirm_v1_predictions.json` (`e4c638d7…`).

**Spec:** `data/SRP1/Results/P515S56/phase1x_ev_confirm_v1/phase_spec_c01db7c8.json`.

| field | value |
|---|---|
| sha256 | `c01db7c8fa4c5b9279b4a1982b59d9a117c1461c7f56c47bcb26b1e55c01da15` |
| phase id; git_head | `s56phase1x_ev_confirm_v1`; `6a249e3d` |
| arm; price level | ev_1x; flex 1.0 at both depths |
| harness | = feb487b7's field for field (stop-disabled + pricing capture at settled, K 300, rho0 × 1, 5 slots × 3.29 GiB) |
| policy | R 10,000 €; e_EV 17,494.05 €; K_EV 300 |
| cache root | `phase1x_ev_v1` (`feb487b7`): 7 launches, results `ee346a21…`, termination phase_complete; 26 records indexed, 0 ignored |
| reference x0 | settled `cad9c4b0…` (launch 7); exit `9a4396f6…` (launch 1) |
| ceiling | 4.0 h, carried 0; projection settled 3.09 h |

**The 5 plans** (declared order = launch order):

| plan | settled key | 1× exit dir |
|---|---|---|
| n9_y2030_p0.25_e0.5 | `2a5222e4…` | `7002dfaf…` |
| n5_y2030_p0.25_e0.5 | `af72b0a2…` | `1e8758df…` |
| n7_y2030_p0.25_e0.5 | `4a76221e…` | `de22f4e1…` |
| n5_y2030_p0.25_e1 | `4b39aafe…` | `11ba8ea0…` |
| n9_y2030_p0.25_e1 | `4ad430e8…` | `f6692916…` |

## Found

### 1. Tests (zero solves; stderr empty on all three)

**Confirmation tests `phase1x_confirm_tests_v1`: 49/49** (586 s; `confirm_tests.json` `95cd00c3…`).
- **C1 pure units, 5/5.**
  - The step: refuses without x0 settled; refuses with a plan settled; one block of exactly the plans; exits 0 / 5;
    refuses an undelivered block.
  - The report on crafted values: pair offset = offset(x) − offset(x0); dF_set = −R gives improver, +R gives worse,
    +R/2 gives unresolved / indistinguishable; V_pair = `P.v_pair`.
  - The exit-view check: one ulp in F gives [F]; read_cycle + 1 gives [read_cycle].
- **C2 stub end to end, 8/8.**
  - A stub 1× predecessor runs to exit 0. Five screen plans are chosen with an exit record and no settled record.
  - The CLI freeze passes. The dry check before the run: the first action is one settled block of exactly the 5, and
    x0's settled and exit records are `cache_record`.
  - **The author's single-launch command, exact text:** prints `launch 001 exit 0`; one launch; x0 not launched; stderr
    empty; state equal to the in-process confirmation. Re-issued, it prints "not re-run". A bare `--phase-run` exits 0
    with no new launch.
  - The evaluation script exits 0 with 5 rows and every prediction evaluated. It refuses an existing `--out`.
- **C3 kill and resume of the one launch, 8/8.**
  - Transitions: after_lock, after_launch_dir, during_evaluate, after_evaluate, after_launch_record, after_manifest,
    after_state_view, after_results.
  - Each run gives codes [−9, 0]. State and results are byte-equal to C2's.
  - Killed evaluations are uncounted (5 at during/after_evaluate and after_launch_record). The stale lock is taken over.
- **C4, 2/2.**
  - A plan not settled: the driver exits 5 (`confirmation_not_all_settled`, the plan named); the evaluation exits 5
    (P-c not held, every check ok).
  - An exit-view mismatch is recorded as [F] and the run completes with exit 0.
- **C5 refusals, 9/9.** Exit 2 and nothing written for:
  - a plan with a settled record in the cache;
  - a cache without x0 settled (a predecessor stopped at its x0 exit);
  - a cache root that is not terminated;
  - another harness configuration;
  - a planted settled key found by the disk scan;
  - the CLI flag misuses;
  - 8 in-process misuses;
  - at launch, a cache root that gained a launch after the freeze.

  Also: a 1 h ceiling against the 3.09 h projection gives exit 6 with a ceiling-stop record and nothing launched.
- **C6 the real spec in process, 7/7.**
  - Harness equal to feb487b7's; R, e_EV, K_EV equal.
  - x0's settled key is the launch-7 record's.
  - The 5 plans have their exit dirs from launches 2–5 and no settled record.
  - The index is 26 records, 0 ignored; the audit finds 26 of 26 tracked keys indexed.
  - The disk scan finds 0 hits over 22,404 records.
  - The collision scan finds **0 collisions over 371 files with `phase1x_ev_v1` declared, and 14 without it**.
  - The checklist holds; the real path refuses 4 plans and price level 2.0.
- **C7 identity against `0b725f3f` (the commit before this build), 7/7.**
  - Built by both drivers and equal in every field except frozen_utc, code_sha256 and git_head: the real 1× spec
    (feb487b7's declaration), the real 2× spec as v2 and as v3, a stub 2× spec and a synthetic 1× spec.
  - **The working-tree 1× build equals the committed `phase_spec_feb487b7.json`** except those three fields and
    collision_scan (0 differing paths).
  - As information: the v3 rebuild equals the committed `600bbceb` with 0 differing paths.
- **C8, 1/1.** No real command line contains the harness hazard string.

**Existing phase tests `phase1x_confirm_phase_tests_v1`: 91/92** (1,327 s; `86a8edd8…`).
- The one failure is the known T12 real-artefact check. Its cause is the same 7 tracked `phase2x_ev_v3` launch
  artefacts (Planner ruling 4 on the 1× build, accepted).
- **T17, the 2× option-off identity against `8fe07ca5`: 7/7.** T18 10/10, T19 6/6. T1–T11 and T13–T16 all hold.

**Driver gate `search_driver_v6`: 167/167** (1,260 s; `c35b35ea…`), the same count as v5.

### 2. Freeze (zero solves; from `6a249e3d`, code clean)

```bash
mkdir data/SRP1/Results/P515S56/phase1x_ev_confirm_v1 && NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_search_driver.py --phase-freeze --confirm-only --root data/SRP1/Results/P515S56/phase1x_ev_confirm_v1 --phase-id s56phase1x_ev_confirm_v1 --oracle harness --predictions data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_predictions.json --phase-flex 1.0 --cache-root data/SRP1/Results/P515S56/phase1x_ev_v1 --confirm-label n9_y2030_p0.25_e0.5 --confirm-label n5_y2030_p0.25_e0.5 --confirm-label n7_y2030_p0.25_e0.5 --confirm-label n5_y2030_p0.25_e1 --confirm-label n9_y2030_p0.25_e1 > data/SRP1/Results/P515S56/phase1x_ev_confirm_v1/freeze_stdout.log 2> data/SRP1/Results/P515S56/phase1x_ev_confirm_v1/freeze_stderr.log
```

- Exit 0; stderr empty.
- **Collision scan:** 74,084 keys against 376 tracked artefacts, 0 collisions. 22 cache-root files and 0 own-root files
  are excluded.
- **Cache-root audit: ok.** 26 keys found in the root's tracked files; all 26 are indexed; no plan settled key.
- **Disk scan: 0 hits over 27,166 evaluation records** under `data/SRP1/Results`.
- **None of the 5 settled keys exists anywhere in that scope.**

### 3. Preflight-only (zero solves; `NLP_SOLVER_PATH=/usr/local/bin/ipopt`): PASS

- Run: `--phase-run --root …/phase1x_ev_confirm_v1 --preflight-only --out …/phase1x_ev_confirm_v1_preflight`.
  Exit 0; stderr empty; record `phase_preflight.json` `76854c20…`.
- **Next action: launch 1, settled_confirmation, settled, × 5.**
- The cache as loaded holds 26 records, all `cache_record`:
  - x0 settled and exit;
  - the 5 plans' exit records;
  - no plan settled record.
- Ceiling: 0 + 3.09 ≤ 4.0 h.
- Harness preconditions `[]`; refusals `[]`.
- **Memory: 21.68 GiB available ≥ 5 × 3.29 = 16.45 GiB**, read with this session open.
- The lock was acquired as `s56phase1x_ev_confirm_v1_l001` and released. No launch dir was created.

### 4. Resume / dry check `resume_check_s56_1x_confirm_v1`: 16/16

Record `cb45ff08…`; stderr empty.
- **A, the spec:**
  - hash-named; a confirmation spec; harness oracle;
  - harness equal to feb487b7's; R, e_EV, K_EV equal;
  - the 5 plans in order; ceiling 4 h;
  - P-a..P-d and the projection embedded, with the source sha;
  - checklist, collision scan, audit and disk scan as above;
  - **no code drift**.
- **B, the root:** only the spec and the freeze logs.
- **C, the resume point:**
  - the cache root re-verified, equal to the frozen index;
  - the cache serves x0 settled and exit and the 5 exit records, and no plan settled record;
  - the replay of the empty chain gives the initial state;
  - **first action = one settled block of exactly n9_y2030_p0.25_e0.5, n5_y2030_p0.25_e0.5, n7_y2030_p0.25_e0.5,
    n5_y2030_p0.25_e1, n9_y2030_p0.25_e1 (x0 not in it)**;
  - the ceiling passes;
  - memory 21.64 GiB ≥ 16.45 GiB;
  - disk 12.58 GiB free ≥ 2.67 GiB needed;
  - nothing was written under the root.

### 5. Recorded predictions (embedded; file `e4c638d7…`)

| id | statement (verbatim) | stops? |
|---|---|---|
| P-a | none of the 5 is an improver (dF_set ≤ −10,000 € vs x0 settled) | no |
| P-b | the pair offsets (settled − exit, vs x0) are positive on at least 3 of 5 (1× settled F above exit as on the unit) | no |
| P-c | all 5 exit 0, 0 local-solve failures, extended solve reconciliation exact, settled at 300 | **must hold: stop for the Planner** (driver exit 5 on any non-settled) |
| P-d | max \|pair offset\| over the 5 ≤ 26.4 k€ (the unit row's e) | no; on failure report (ii)'s 1× classes are re-read at zero solves |
| projection | Projected wall 2.48–2.72 h (report (ii)), peak RSS ≤ 3.29 GiB per child. | no |

### 6. The commands (author, Terminal, Claude app closed)

None of these lines contains the harness hazard string (C8).

**Launch (one invocation).** It refuses to run if `launch_001` logs exist.
- Expected output: `<UTC> launch 001 exit 0`.
- Other exit codes: 5 = a plan not settled (stop for the Planner); 6 = ceiling; 2 = refused, nothing written.

```bash
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && caffeinate -i zsh -c 'R=data/SRP1/Results/P515S56/phase1x_ev_confirm_v1; n=001; if [ -e "$R/launch_${n}_stdout.log" ]; then echo "launch_${n} logs exist: not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_search_driver.py --phase-run --root "$R" --take-over-stale-lock > "$R/launch_${n}_stdout.log" 2> "$R/launch_${n}_stderr.log"; rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launch $n exit $rc"; fi'
```

**Only after an interruption** (a reboot or a kill), the resume uses invocation 002. It moves the interrupted launch
aside and re-issues the block. The 4 h ceiling applies (Blocked 2).

```bash
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && caffeinate -i zsh -c 'R=data/SRP1/Results/P515S56/phase1x_ev_confirm_v1; n=002; if [ -e "$R/launch_${n}_stdout.log" ]; then echo "launch_${n} logs exist: not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_search_driver.py --phase-run --root "$R" --take-over-stale-lock > "$R/launch_${n}_stdout.log" 2> "$R/launch_${n}_stderr.log"; rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launch $n exit $rc"; fi'
```

**The read-only check and evaluation** (after the launch; zero solves; writes only the new `_eval` dir and its logs).
Exit codes: 0 all checks ok and P-c held; 5 P-c failed; 3 a check failed; 2 refused.

```bash
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_phase1x_confirm_eval.py --root data/SRP1/Results/P515S56/phase1x_ev_confirm_v1 --out data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_eval > data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_eval_stdout.log 2> data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_eval_stderr.log; echo "eval exit $?"
```

**The zero-solve commands I ran** (verbatim; all exit 0 except the phase tests, exit 3 on T12):

```bash
python -u p515_s56_phase1x_confirm_tests.py --out data/SRP1/Results/P515S56/phase1x_confirm_tests_v1 > data/SRP1/Results/P515S56/phase1x_confirm_tests_v1_stdout.log 2> data/SRP1/Results/P515S56/phase1x_confirm_tests_v1_stderr.log
python -u p515_s56_phase_tests.py --out data/SRP1/Results/P515S56/phase1x_confirm_phase_tests_v1 > data/SRP1/Results/P515S56/phase1x_confirm_phase_tests_v1_stdout.log 2> data/SRP1/Results/P515S56/phase1x_confirm_phase_tests_v1_stderr.log
python -u p515_s56_search_gate.py --out data/SRP1/Results/P515S56/search_driver_v6 > data/SRP1/Results/P515S56/search_driver_v6_launch_stdout.log 2> data/SRP1/Results/P515S56/search_driver_v6_launch_stderr.log
NLP_SOLVER_PATH=/usr/local/bin/ipopt python -u p515_s56_search_driver.py --phase-run --root data/SRP1/Results/P515S56/phase1x_ev_confirm_v1 --preflight-only --out data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_preflight > data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_preflight_stdout.log 2> data/SRP1/Results/P515S56/phase1x_ev_confirm_v1_preflight_stderr.log
python -u p515_s56_phase1x_confirm_resume_check.py --root data/SRP1/Results/P515S56/phase1x_ev_confirm_v1 --out data/SRP1/Results/P515S56/resume_check_s56_1x_confirm_v1 > data/SRP1/Results/P515S56/resume_check_s56_1x_confirm_v1_stdout.log 2> data/SRP1/Results/P515S56/resume_check_s56_1x_confirm_v1_stderr.log
```

`python` = `/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python`.

### 7. Consequences outside the task (not changed)

- **Re-running the committed 1× and 2× report evaluations now fails their code-drift checks.** This is because the
  driver changed: `p515_s56_phase1x_report_eval.py` part A, and likewise `p515_s56_phase2x_report_eval.py` since the 1×
  build. Their committed outputs are unaffected.
- **The new spec carries the 26 `phase1x_ev_v1` eval keys** (its cache index). A future 1× freeze must therefore
  declare or exclude `phase1x_ev_confirm_v1` as well as `phase1x_ev_v1`.
- **Without `phase1x_ev_v1` declared, the scan now finds 14 colliding files** (the 7 launch records and 7 campaign
  specs tracked since `b5746f1f`). Report (ii) §8 counted 7.

## Not confirmed

- **No real evaluation of this spec exists.** The settled runs, their walls and their RSS are unmeasured.
  - The child's harness path is the one the 1× phase ran: the same harness configuration, field for field.
  - The 5-way concurrency at settled depth was measured only at 2×.
- **The disk scan's scope** is every `evaluation_record.json` under `data/SRP1/Results`, 27,166 files.
  - Not scanned: worktrees (`.claude/worktrees/`), archives (`.zip`), the shared scratchpad, other `data/` cases.
  - The collision scan's scope is the 376 tracked artefacts (`git ls-files data/SRP1/Results`: campaign / search /
    phase specs and launch records).
- **Memory was read with this session and other agents active:** 21.6–21.7 GiB available. The author runs with the
  app closed.
- **Disk headroom depends on other agents' scratch files** (Blocked 7). They may grow before the launch.
- **The evaluation script's independent re-read** (`map_record` on the real settled eval dirs) and its terminal-step /
  prefix-identity fields are skipped on stub roots, so no committed test exercises them.
  - One zero-solve probe (scratch script, guard verified 0, not committed) ran `independent()` on the real 1× x0 and
    unit settled / exit dirs.
  - Both exit views re-read equal, bitwise. The prefix identity was 85/85 and 83/83, and the terminal steps 1.86 € and
    2.98 € (report (ii) §3: 1.86 / 2.98).
  - The function has therefore run on real files, but not through the evaluation script on a confirmation root.
