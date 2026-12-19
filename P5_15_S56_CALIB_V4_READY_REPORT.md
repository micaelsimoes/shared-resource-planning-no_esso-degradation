# P5.15 S56 calibration (a): spec v4 build, TASKS order 6b (2026-11-26)

Worker report. Zero solves in this task: every guard verified at 0 (launcher, evaluator, derivation, tests, stub
checks). Nothing was launched. Nothing was written into `step4_calib_v1/` (test T14 checks names, sizes and mtimes).

## Blocked on Planner

1. **Choose the C9 comparison. The spec is built and tested but not frozen.** The task allowed a stop "if the
   definition needs a judgement beyond" the step 4 derivation. It does, for two reasons:
   - **The quantity is defined.** C9 is the count and fraction of interface V entries at the limit,
     v_max − √vmag_sqr ≤ 1e-8·max(1,|v_max|) (the D-3 form of `ff466289`), per instance and side, at the cap. The
     step 4 records give, at the old exit: **A tso 24/648, dso 0/648; B tso 24/1296, dso 0/1296.** The count is
     the same on every tail-depth cycle (9/9 on each instance) and 0 on every production-depth cycle.
   - **The comparison still needs a choice. The step 4 data constrain it two ways.**
     - The DSO side is 0 by construction at this tolerance. Its smallest tail-depth margin is 1.98e-7 pu (A) and
       2.08e-7 pu (B), against a tolerance of 1.1e-8, so **C9 cannot discriminate on the DSO side.**
     - The TSO count is fragile around the tolerance. At the old exit, these are the counts at 0.5×, 1×, 2× and 5×
       the tolerance:

       | instance | 0.5× | 1× | 2× | 5× |
       |---|---|---|---|---|
       | A | 8 | 24 | 26 | 110 |
       | B | 0 | 24 | 90 | 170 |

     - Multiplier × margin is roughly constant across entries (a barrier). So neither the margin nor the multiplier
       marks a sharp active set (Found, C9).

   | option | comparison | built? | cost | note |
   |---|---|---|---|---|
   | **(a)** `a_equal_step4_count` | held iff the count at the cap equals step 4's old-exit count on every (instance, side): A 24/0, B 24/0 | yes; draft `2575d34e` | 0 | parameter-free, derived. Fragile on B (above). DSO half vacuous |
   | (b) band on the TSO fraction, DSO recorded only | held iff the TSO fraction is within [lo, hi] | no (≈ 15 lines in the derive script) | 0 | needs a band; any band is a judgement |
   | (c) v3's C9 verbatim (1.1e-6 pu, [0.10, 0.40]) | — | no | 0 | contradicts the 1e-8 tolerance in the task; v3's band would hold at step 4 (A 0.287/0.188, B 0.195/0.143) |
   | **(d)** `d_recorded_only` | no prediction: count and fraction recorded at the cap, step 4 beside | yes; draft `119bd711` | 0 | honest about the non-discrimination; C9 then tests nothing |

   **Recommendation: (d).** C9 at this tolerance cannot discriminate on the DSO side. On B it flips with a factor
   of 2 in the tolerance. A held/failed reading of (a) would therefore say little about the multiplier capture. The
   capture is already verified bitwise against stub values (v3 `nl_identity_check`, re-run on the current harness
   below). If the Planner wants a prediction, (a) is the only one that needs no further judgement.

   **After the ruling, about 5 minutes and zero solves:**
   - run the freeze command (Commands, step 1) with the chosen option;
   - run the tests on the frozen spec (step 2);
   - commit the spec and the test evidence;
   - then the read-only check (step 3) and the author's A and B (steps 4–5).

2. **B's wall against the 4 h rule.** Projected from step 4 main V-1's measured per-cycle walls:
   - A: 140 × 18.9–20.8 s = **44–48 min**;
   - B: 320 × 37.5–44.3 s = **3.3–3.9 h**.

   The task's "≈ 2.6 h" is handback 3's figure for about 210 cycles, not the 320-cycle cap. v3 kept C5's B range of
   38–52 s/cycle, and its top implies 4.6 h. v3's B projection stop fires only above **4.5 h**, which is beyond
   CLAUDE.md's 4 h stop line. I kept v3's choice, as the task requires. Lowering it to 4.0 h is a one-key spec
   change, if the Planner wants it.

## Changed

Uncommitted at the time of writing: one commit with this report, by filename (hash in the final message).

| file | change |
|---|---|
| `p515_s56_step4_calib.py` (launcher) | **spec-driven names**: `load_spec` takes the main dir, root tag and derive script from the spec. A v3 spec still resolves to `step4_calib_v1/` (T11). **`SigtermHandler`**: SIGTERM is turned into the harness interrupt path (`Terminated`, a BaseException). The lock is released only if this process holds it (`_release_own_lock`), the monitor is stopped, the record is written and the exit code is 143. A second SIGTERM is recorded only. A SIGTERM before arming prevents the launch. A monitor stop disarms the handler. **`execute_campaign` / `finish_record`**: one code path for the real run and the test. **`collision_scan`**: excludes the run's own main dir as an entry and as a subtree, and every refusal names its check. **Required-quantity map** in `prelaunch`. **`--sigterm-test`**: test only, with a sleeper child, a scratch lock and a scratch dir. `--check --allow-draft` |
| `p515_s56_step4_calib_evaluate.py` | spec-driven C6/C9. Under v4, C6 is retired (recorded beside) and C9 follows `decision_rule.c9` (`c9_definition`, `c9_side` from the sidecar, `c9_from_capture` from the capture, kinds `equal_count` / `band` / `recorded_only`). The capture count, v3's fraction, the multipliers and m×margin are recorded beside. Under v3 the semantics are unchanged (T8). `--dry-run-step4 --spec S [--allow-draft]` |
| `p515_s56_step4_calib_spec_v4_derive.py` (new) | `--derive-c9` (zero-solve derivation), `--draft`, `--freeze --c9-option`. Freezing refuses without an option. v4 = v3 verbatim plus the declared paths, checked by key-path diff. The predecessor is `0b3a0989`. Every v3 → v4 difference is listed in `why_v4.differences_v3_to_v4` |
| `p515_s56_step4_calib_v4_tests.py` (new) | T1–T15 (zero-solve) |

**Spec v4 content** (draft `2575d34e` (a) / `119bd711` (d); they differ only in C9):
- predecessor v3 `0b3a0989`;
- roots `step4_calib_v2/campaign_s56s4calib_v4_calib_{A,B}`, root tag v4;
- caps 140/320, prefix 46/107 and its excluded keys, the decision rule (verbatim), M1 at the adopted tolerance (v3
  text, Expert ruling 2), and o2 = Q − price + dual, diagnostic only (v3 text, ruling 3): all unchanged;
- `stops.sigterm`;
- `collision_scan`;
- `captures.required_quantities`: e_b, o1, o2, ΔP ω-RMS, the V multipliers, the C9 inputs, the per-cycle records,
  terminal step/threshold, the tail-depth rule;
- `harness.sha256` = current `05a9838c`. The predecessor was `c5c47707`; 4 harness commits since then, EV keys only,
  default absent;
- `nl_identity_check.v4_recheck_current_harness`.

## Found

**C9 derivation (zero-solve, `c9_derivation_20261126T223120.json`).** Entries are counted from step 4 main V-1's
per-cycle capture using the imported `c9_from_capture`.

| | A tso | A dso | B tso | B dso |
|---|---|---|---|---|
| at K_old, tolerance 1e-8 | 24 / 648 | 0 / 648 | 24 / 1296 | 0 / 1296 |
| every tail-depth cycle (A 38–46, B 99–107) | 24 | 0 | 24 | 0 |
| every production-depth cycle | 0 | 0 | 0 | 0 |
| smallest tail-depth margin, pu | 3.0e-9 | 1.98e-7 | 8.4e-9 | 2.08e-7 |

Checks on the derivation:
- v3's C9 basis is reproduced exactly in the D-3 form, margin ≤ 1e-6 pu: A 186/116, B 253/179.
- v3's evaluator form (1.1e-6 pu) gives A 186/**122** and B 253/**185**. v3's basis and v3's definition differed on
  the DSO side. This is recorded and not re-scoped.
- **Sidecar vs capture** on the stopped v3 A (cycles 1–38, hash-recorded, read only): the entry-by-entry
  classification has 0 mismatches at both tolerances.
  - Between √vmag_sqr and the capture's V/v_base, |Δv| ≤ 9.5e-9 pu on the TSO side and 2.8e-8 pu on the DSO side.
    That is the same order as the tolerance, so the sidecar decides and the capture is recorded beside.
- **Multipliers** (stopped A, sidecar):
  - At production depth (cycles 1–37), entries below the limit carry m up to 21 (cycle 1) and 7.4 (cycles 20–37) on
    the TSO side. m×margin has a median of 1e-5 to 8e-5.
  - At the first tail-depth cycle (38), the 24 at-limit TSO entries carry m ≥ 3.94, against ≤ 2.65 for the rest.
    m×margin has a median of 8.2e-8 (TSO) and 3.9e-7 (DSO).

Recorded predictions as built:

| id | text | class |
|---|---|---|
| C1 | prefix bitwise on both instances | **must-hold (stop)**, via `stops.prefix` |
| harness fault / B projection > 4.5 h at cycle 20 / external SIGTERM | — | **stops** |
| C2, C3, C4, C5, C7, C8, C10 | v3 verbatim | recorded |
| M1 | v3 verbatim (already the adopted tolerance) | recorded |
| C6 | **retired** (statistics recorded beside) | — |
| C9 | (a): count at the cap = A 24/0, B 24/0 (basis above); (d): no prediction | recorded, not a stop; on_failure "recorded, reported with the beside fields" |

**Tests: draft (a) 128/128, draft (d) 127/127.** (d) has no T15 equal-count checks; it has the recorded-only check.
Evidence: `build_v4/tests_draft_*/v4_build_tests.json`.
- **T4: SIGTERM during the run.** Exit 143. The record was written with `Terminated` and one signal. The lock was
  released and is absent. The monitor summary is in the record. The sleeper child got SIGTERM and was reaped
  (exit_code.txt −15, parent barrier record). Guard 0.
- **T5: two SIGTERMs.** Both were recorded; the second was not armed. The record was still written.
- **T6: SIGTERM before arming.** No child was launched, no lock was taken, the record was written, exit 143.
- **T7: dry run on the step 4 records under v4.**
  - Bitwise: the post-diagnostics D1 rows (e_b, price, dual parts, o1, o2, Q_b), e_b_K, e_b_last_10, and the
    terminal ΔP/ΔQ/ΔV ω-RMS, all on A and B, plus R_eff on A (49,416.59 €).
  - B's R_eff matches the step 4 P3 value: 5,871.64 €.
  - S_b: A differs by 7.5e-9 €. It is computed on e_b, where step 4 used Q_b, so this is translation rounding. B is
    equal.
  - The C9 capture counts equal the derivation. M1 (adopted tolerance) held, with worst ratio (i) 0.104 on A and
    0.114 on B.
- **T8.** Under v3 the dry-run series are identical and v3's C6/C9 semantics are kept.
- **T9.** The V-1 eval key under the current harness equals step 4 main's on A (`a918ba21…`) and B (`917aa06e…`).
- **T10.** The v3 stub checks re-run on the current harness (`harness_checks_v4/`, compare holds) equal v3's runs:
  NL 12/12, the capture and dual sidecar lines, and the diagnostics hex.
- **T2.** The collision scan passes. The negative controls name `tracked_artefacts` + `file_names`, `root_absent:A`
  and `main_dir_not_a_predecessor`.
- **T3.** `--check` exits 0, with all 9 required quantities held. A missing path is refused by name.
- **T13.** A lock held by another pid is never released.
- **T15.** The v4 C9 path runs on the real stopped-A sidecar: 24/0 at cycle 38.

During the build the collision scan matched the run's own main dir as a directory name, the W105 failure mode. I
fixed it before any committed run, and T2 covers it now.

## Not confirmed

- **The SIGTERM path with a real harness child.** It was tested with a sleeper child only, because of the zero-solve
  constraint. The production child's death on SIGTERM and its reaping are the harness's existing interrupt path, the
  same one the v3 monitor stop uses. That path was not exercised here.
- **SIGHUP** (closing the Terminal window) and **SIGKILL** are not handled. Both would leave no record and a stale
  lock, as in v3. The task named SIGTERM only.
- **A bitwise prefix under the current harness.** The zero-solve evidence supports it (NL identity, eval keys,
  capture lines), but only the live prefix gate settles it.
- **The B wall.** These are projections from contended step 4 walls; nothing was measured idle.
- **The collision scan's scope.** It searches tracked files under `data/` (git grep), names on disk under `P515S56/`,
  and the roots. It does not search the contents of untracked files, other branches or `.claude/worktrees/`.

## Commands (verbatim)

`EV=data/SRP1/Results/P515S56/step4_calib_v2/c9_derivation/c9_derivation_20261126T223120.json`

1. **Freeze, after the Planner's choice** (`<O>` = `a_equal_step4_count` or `d_recorded_only`):
   ```
   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_step4_calib_spec_v4_derive.py --freeze --c9-option <O> --c9-evidence data/SRP1/Results/P515S56/step4_calib_v2/c9_derivation/c9_derivation_20261126T223120.json > data/SRP1/Results/P515S56/step4_calib_v2/build_v4/freeze_stdout.log 2> data/SRP1/Results/P515S56/step4_calib_v2/build_v4/freeze_stderr.log
   ```
2. **Tests on the frozen spec** (zero-solve; `<sha8>` from step 1):
   ```
   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_step4_calib_v4_tests.py --spec data/SRP1/Results/P515S56/step4_calib_v2/frozen_step4_calib_spec_v4_<sha8>.json --c9-evidence data/SRP1/Results/P515S56/step4_calib_v2/c9_derivation/c9_derivation_20261126T223120.json --out-dir data/SRP1/Results/P515S56/step4_calib_v2/build_v4/tests_frozen > data/SRP1/Results/P515S56/step4_calib_v2/build_v4/tests_frozen_stdout.log 2> data/SRP1/Results/P515S56/step4_calib_v2/build_v4/tests_frozen_stderr.log
   ```
3. **Read-only check** (zero-solve; it writes nothing):
   ```
   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_step4_calib.py --check --spec data/SRP1/Results/P515S56/step4_calib_v2/frozen_step4_calib_spec_v4_<sha8>.json
   ```
4. **Author, instance A** (after 6a has finished; the checkout must be committed clean; ≈ 44–48 min):
   ```
   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && caffeinate -i zsh -c 'D=data/SRP1/Results/P515S56/step4_calib_v2; S=$D/frozen_step4_calib_spec_v4_<sha8>.json; if [ -e "$D/v4_calib_A_launch_stdout.log" ]; then echo "A logs exist: not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_step4_calib.py --run --spec "$S" --instance A > "$D/v4_calib_A_launch_stdout.log" 2> "$D/v4_calib_A_launch_stderr.log"; rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) A exit $rc"; fi'
   ```
5. **Author, instance B**, only after the Planner has read A's record `step4_calib_v2/v4_calib_A_launcher.json`. B is
   refused unless A exited 0 at its cap with the prefix held, no stop and no SIGTERM. ≈ 3.3–3.9 h; the projection stop
   is at 4.5 h:
   ```
   cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && caffeinate -i zsh -c 'D=data/SRP1/Results/P515S56/step4_calib_v2; S=$D/frozen_step4_calib_spec_v4_<sha8>.json; if [ -e "$D/v4_calib_B_launch_stdout.log" ]; then echo "B logs exist: not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_step4_calib.py --run --spec "$S" --instance B > "$D/v4_calib_B_launch_stdout.log" 2> "$D/v4_calib_B_launch_stderr.log"; rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) B exit $rc"; fi'
   ```

**Exit codes:** 0 ok; 2 run not ok (fault, stop or prefix); 3 refused before launch (zero solves; the record names
the check); 143 SIGTERM (record written); 1 launcher record already exists.

**Evidence:** `data/SRP1/Results/P515S56/step4_calib_v2/`, inventoried in `step4_calib_v2_build_manifest_sha256.json`.
The stub NL scratch dirs are hash-recorded only. The stopped-A sidecar and capture are hash-recorded in the
derivation record.
