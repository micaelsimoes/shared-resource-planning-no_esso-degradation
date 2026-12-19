# P5.15 S56 calibration (a): spec v5 build, TASKS order 6g (2026-11-29)

Worker report. **Zero solves.** Every guard was verified at 0: launcher, derivation, tests v5, the v4 suite, the
evaluator dry runs and both `--check` runs. Nothing was launched. The real v5 campaign roots and launcher records were
never created; W12 checks this before and after. Nothing was deleted or moved. The tests-v1 files are untouched; v5
avoids them by renaming.

## Blocked on Planner

None for the build. Four readings for the Planner:

1. **Do not commit `s56_overnight_queue_logs/` before the calibration runs.** Commit nothing else under `data/` outside
   `step4_calib_v2/` that names `step4_calib_v2` or a v5 identifier.
   - v5's identifiers are `s56s4calib_v5_calib_A`, `s56s4calib_v5_calib_B`, `step4_calib_v2` and
     `frozen_step4_calib_spec_v5_`. `step4_calib_v2` is kept from v4 because it is the main dir.
   - Two log files already contain `step4_calib_v2`: run 1's pre-check log
     `s56_overnight_queue_logs/calib_A_precheck_20261127T194103Z_21003_stdout.log`, and every future pre-check log.
     Both are untracked today.
   - If they are committed, v5's `tracked_artefacts` check fails. The queue then stops safely at the pre-check (exit
     65, nothing written), but the calibration cannot run until a v6 is built.
   - This is the same mechanism as 6f's (a). Another Worker is committing run-1 evidence in this checkout now.
2. **The queue runs B right after A.** It does not wait for the Planner to read A's record. B is gated only by
   `record_ok` on A's record. This was raised in the 6f report (Blocked 5) and is now live.
3. **I strengthened the B-after-A rule; please confirm.** v4's `run()` checked `all_exit_0`, prefix held, no stop and
   no SIGTERM. v5 uses `record_ok`, which is exactly the queue's `calib_record_ok` and adds three conditions: no error,
   `reached_cap`, and no guard failure. The task asked for the same success condition as `calib_record_ok`. W5 checks
   that the two agree on 9 synthetic records.
4. **My `--check` semantics need confirming** (they are defined below). Before A has run, B reports
   `launchable_after_A`. This is not a refusal, and it is what lets the step-5 pre-check pass. B's `--run` is still
   refused until A's record is ok.

## Changed

| commit | content |
|---|---|
| `a0ad7a8b` | launcher root-check fix (`p515_s56_step4_calib.py`); new `p515_s56_step4_calib_spec_v5_derive.py` and `p515_s56_step4_calib_v5_tests.py` |
| `878674ee` | **spec v5 `frozen_step4_calib_spec_v5_3f7246f9.json`** (sha256 `3f7246f96cf2b97d3fe7ac481a08f728cee86f6aea043bb4d9a3ebaa064449cf`); queue pointed at v5; `build_v5/` evidence (freeze logs, diff, tests v5, v4 suite on v5) |
| this commit | this report; `build_v5/check_v5_*`, `build_v5/queue_check_*`; manifest `step4_calib_v2/step4_calib_v5_build_manifest_sha256.json` (83 files + code hashes) |

### Launcher diff (`p515_s56_step4_calib.py`; the only production-path file touched; v4 tests and v4 derive unchanged)

- **`collision_scan(spec, inst=None)`.** With an instance, the root check covers only that instance's root
  (`root_absent_scope: [inst]`). With no instance (tests only) every root is checked, as in v4.
- **`prelaunch`** now calls `collision_scan(spec, inst)`.
- **`record_ok(rec)`** (new) is the queue's `calib_record_ok`, verbatim in logic.
- **`launcher_record_path`** (new) gives `<root_tag>_calib_<inst>_launcher.json`, the same name as before.
- **`b_after_a(spec, mode)`** (new) replaces `run()`'s inline B block. In `run` mode B is refused unless A's record
  exists and is `record_ok`. In `check` mode the rule is the same, except that with no A record and no A root B is
  `launchable_after_A`, which is not a refusal.
- **`check_report(spec)`** (new) is what `--check` prints, per instance:
  - if the instance's record exists: `recorded_ok`, or `recorded_not_ok`, which is a refusal. The pre-launch
    assertions are not re-run, because the instance's own root exists by design;
  - otherwise the pre-launch assertions. B also gets `b_after_a` in `check` mode.
- **Exit code** of `--check`: 0 iff no instance has a refusal and the guard is at 0.
- **Docstring** has a "SPEC v5" section.

What `--check` (no instance) reports for B:

| state | A | B | exit |
|---|---|---|---|
| before A has run (no A record, A root absent) | `launchable` | `launchable_after_A` | 0 |
| A completed ok (record `record_ok`) | `recorded_ok` | `launchable` | 0 |
| A root present, no A record (killed, or running) | `refused` (root_absent:A) | `refused` | 2 |
| A record not ok | `recorded_not_ok` | `refused` | 2 |

W9 exercises all four states end to end, as `--check` subprocesses on synthetic drafts.

### v4 → v5 diff

`build_v5/spec_diff_v4_to_v5_3f7246f9.json` lists 120 paths: 108 under the new `why_v5` (derivation record) and these
12:

| category | path | v4 → v5 |
|---|---|---|
| predecessor | `version` | 4 → 5 |
| predecessor | `predecessor.path` / `.sha256` / `.relation` | v3 0b3a0989 → v4 `frozen_step4_calib_spec_v4_cd6e4c52.json` (cd6e4c52…), relation text |
| roots | `roots.root_tag` | v4 → v5 |
| roots | `roots.campaign_roots.calib.A` / `.B` | `…/step4_calib_v2/campaign_s56s4calib_v4_calib_{A,B}` → `…_v5_calib_{A,B}` |
| roots | `i_arms_instances_cap.runs.{0,1}.campaign_root` | same as above |
| identifiers | `collision_scan.identifiers.{0,1,3}` | `s56s4calib_v4_calib_A/B`, `frozen_step4_calib_spec_v4_` → v5 (`step4_calib_v2` kept) |

- **Pins: 5 code pins re-read, 0 changed.** The pins are harness, `coupling_gates_literals_source`,
  `cites.evaluator_step4`, `cites.postdiag_script` and `cites.smoke_launcher`. Every non-code pin (32) was checked on
  disk and holds.
- **Byte-equal to v4** (W1, 27 key checks): caps 140/320, instances, `decision_rule` (C9 `recorded_only`), every
  prediction, `stops` (B projection 4.5 h at cycle 20, sigterm), `prefix_gate`, `captures` (required quantities),
  `collision_scan` scope and predecessor dirs, `main_dir`, and the v4-worded prose.
- **Campaign ids and record names follow the tag:** `s56s4calib_v5_calib_{A,B}` and `v5_calib_{A,B}_launcher.json`.

### Queue (`s56_overnight_queue.sh`)

- `CALIB_SPEC` default is now `…/frozen_step4_calib_spec_v5_3f7246f9.json`.
- New `CALIB_TAG` (default `v5`, env `S56Q_CALIB_TAG`). The 7 literal `v4_calib_` record and log names became
  `${CALIB_TAG}_calib_`.
- Header comments were updated.
- The steps 1–4 logic is untouched.

## Found

| prediction / requirement | outcome |
|---|---|
| v5 `--check` passes A and B on the real tree | **held**: exit 0; A `launchable`, B `launchable_after_A`; 9/9 required quantities each; `tracked_artefacts`, `file_names`, `main_dir_not_a_predecessor` true (`build_v5/check_v5_stdout.log`) |
| tests v5 | **109/109** (`build_v5/tests_v5/v5_tests.json`). W3 A refused with A's root present. W4 B passes with A's root present and A's record ok. W5 B refused with A's record absent (A root present) or not ok (8 variants), in run and check modes; `record_ok` = queue `calib_record_ok` on all 9 records. W6 B refused with B's root present. W7 own main dir excluded from the name scan, sibling flagged. W8 below. W9 4 states end to end. W13 no synthetic file carries a v5-tagged identifier |
| v4 behaviour (a) reproduced, v4 fails / v5 passes | **held**. Real tree, read only: v4 fails `tracked_artefacts`, naming exactly `fixed_plan_tests_v1/fixed_plan_tests.json` and `manifest_sha256.json`, and `file_names`, naming the 5 f10 stubs; v5 passes. On a copy (a scratch git repo holding copies of the 2 committed files and 1 stub of the same name): v4 fails both checks, v5 passes |
| v4 test suite on v5 | **121/126**. The 5 failures are v4-specific by construction: `T1.version_4`, `T1.predecessor_is_v3_0b3a0989`, `T1.roots_new` (tag v4), `T11.v4_names` (v4 derive script), and `T1.no_undeclared_change_vs_v3`, whose 20 undeclared paths are all `why_v5.*`. Every check that applies passes: T2 collision, T3 `--check`, T4–T6 SIGTERM (exit 143, record written, lock released, child reaped), T7 dry run 21/21, T9 eval keys, T10, T12, T13, T14, T15 |
| `--dry-run-step4` still reproduces step 4 bitwise | **held**. On v5, T7 is 21/21 bitwise against the step 4 records. W11: the v5 dry run equals the committed v4 frozen-test dry run on `instances`, `predictions` and `decision_rule_verdict`. The only excluded key is `spec_version` (5 vs 4), declared before the run |
| queue `--check` | exit 0; steps 1–4 `done (skip)`; **step 5 pre-check exit 0**; step 6 also "would run … pre-check now: exit 0", because B is `launchable_after_A` (`build_v5/queue_check_stdout.log`) |

### Queue --check output (verbatim, line ends trimmed)

```
disk: free 53178 MiB; estimated need of the steps not done 364 MiB (phase step 5 x 550 MiB, calibration A 72 MiB, B 292 MiB)
check step 1 phase1x_ev_confirm_v1: done (skip)
check step 2 ladder_3x_v1: done (skip)
check step 3 ladder_1p5x_v1: done (skip)
check step 4 phase2x_notv_v1: done (skip)
check step 5 calibration A: would run p515_s56_step4_calib.py --run --spec data/SRP1/Results/P515S56/step4_calib_v2/frozen_step4_calib_spec_v5_3f7246f9.json --instance A after its pre-check (the launcher's --check, now: exit 0)
check step 6 calibration B: would run p515_s56_step4_calib.py --run --spec data/SRP1/Results/P515S56/step4_calib_v2/frozen_step4_calib_spec_v5_3f7246f9.json --instance B after its pre-check (the launcher's --check, now: exit 0)
check complete: nothing run
```

### Projections (restated from the v4 report; nothing measured here)

Per-cycle walls are step 4 main V-1's, measured under contention. Disk is the queue's per-cycle eval-dir estimate
(step 4 main roots).

| | cap | wall | disk |
|---|---|---|---|
| A | 140 | 140 × 18.9–20.8 s = **0.73–0.81 h** | ≈ 72 MiB (140 × 521 KiB) |
| B | 320 | 320 × 37.5–44.3 s = **3.33–3.94 h** (projection stop 4.5 h at cycle 20) | ≈ 292 MiB (320 × 933 KiB) |
| total | | **≈ 4.1–4.8 h** (+ two ~10 s pre-checks) | ≈ 364 MiB vs **52 GiB free** (53,178 MiB) |

B's upper end is close to CLAUDE.md's 4 h line. The order (TASKS 6g, "≈ 4.0–4.7 h") already names the run.

## Author command (Terminal, Claude app closed; the queue skips steps 1–4)

```
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && bash s56_overnight_queue.sh 2>&1 | tee data/SRP1/Results/P515S56/s56_overnight_queue_logs/queue_run2.log
```

Read-only status first (zero solves): `bash s56_overnight_queue.sh --check`. The queue refuses unless tracked files
are clean. Each launch's stdout and stderr go to `step4_calib_v2/v5_calib_{A,B}_launch_{stdout,stderr}.log`. Records
are written to `step4_calib_v2/v5_calib_{A,B}_launcher.json`.

## Not confirmed

- **The live run.** Nothing in this task exercises the real harness child under v5: the prefix gate, the SIGTERM path
  with a real child, B after a real A record. The SIGTERM tests use the sleeper child (v4 suite T4–T6 on v5).
- **That the run-1 evaluation will not commit the queue logs** (Blocked 1). I looked at `git ls-files
  data/SRP1/Results/P515S56/s56_overnight_queue_logs`: nothing tracked at the time of the `--check` runs.
- **The collision scan's scope** is unchanged from v4. It covers tracked files under `data/` and names under
  `P515S56/`. It does not cover untracked file contents, other branches or `.claude/worktrees/`.
- **The W8 copy repo** lives in the session scratchpad and is not preserved. Its content (2 copied committed files, 1
  empty stub) and the scan outcomes are in `v5_tests.json`.
- **The 6f queue tests (F10 of `p515_s56_fixed_plan_tests.py`)** create stub records named `v4_calib_*`. If re-run on
  this queue they need `S56Q_CALIB_TAG=v4`. I did not re-run them; they are committed evidence of the previous queue.
