# P5.15 S56 order 7b-1: SP 2x fixed-plan launch build (zero solves)

Worker report, 2026-11-30. Build only: no solve was run. The smoke run is the next task.

## Blocked on Planner

1. **The specs are v2, not v1.** The v1 specs (real `bcc4162a`, smoke `f2cc8aa4`, commit `e6170060`) were never
   launched. Their preflight in the pinned clone refused on one check only, `s56_investment_equals_spec`. The cause
   was a defect in the launcher's own preflight check, described in Found 2. Fixing it changed a pinned file, so the
   fix produced v2. v1 stays in place, recorded as the predecessor in each v2 spec. The main directories keep the
   names the order gave them (`sp2x_v1/`, `sp2x_smoke_v1/`). The v2 campaign ids and roots carry `v2`. **Ruling
   requested:** accept v2 as the frozen pair.
2. **Choices I made inside the design. Each needs confirmation or correction.**
   - The smoke's wall ceiling is fixed **in the smoke spec at 1.5 h**, so the smoke command takes no ceiling
     argument. The Planner authorised the smoke at about 0.5 h. The real specs require `--wall-ceiling-h` and refuse
     to launch without it.
   - The projection stop is evaluated **at every cycle k ≥ 20**, not only at 20 and 50. It is
     elapsed(k) + (mean s/cycle over cycles 2..k) × (cap − k). The terminal phase is not included, because it has
     never been measured for this key set. Separately, elapsed > ceiling stops the run at any time.
   - Swap: a stop at **swap used ≥ 16 GiB** (read from `sysctl vm.swapusage`). Swap-out ≥ 1 GiB since launch is a
     recorded **flag** only, never a stop.
   - **Launch order is enforced.** The real x0 launch needs an ok smoke x0 record, which is also its prefix
     reference. n5_y2030_p1_e4 needs an ok x0 record, and n7_y2025_p0.25_e1 needs an ok n5 record. "ok" means:
     exit 0 at the cap, solve identity held, prefix held where declared, no stop fired, no signal, guards at 0. An
     uncertified x0 still counts as ok. A stopped x0 blocks n5 until the Planner rules.
   - **Disk check before launch:** the launch refuses with less than 21 GiB free (3 × the 7 GiB upper disk
     prediction).
   - The tree sampler reads every **5 s** (the probe read every 1 s), so a 26 h run's samples file stays near 13 MB.
3. **Author action, not a decision:** the superseded v1 clone `/Users/micaelsimoes/Projects/s56_sp_clone_e6170060`
   (9.6 GiB) can be deleted. It is not needed by any run, and I was not permitted to delete it. Free disk is 29.8 GiB
   with both clones present.

## Changed

| commit | content |
|---|---|
| `2609b96a` | `p515_s56_sp_launch.py` (new launcher) and `p515_s56_sp_launch_tests.py` (zero-solve tests) |
| `e6170060` | v1 specs, smoke `f2cc8aa4` and real `bcc4162a`, plus `sp2x_v1_predictions.json`; tests v1 73/73; manifest `sp2x_build_v1_manifest_sha256.json` |
| `2ab16912` | launcher fix (`investment_view`, VERSION 2); v1 preflight records copied from the v1 clone; manifest `sp2x_v1_preflight_manifest_sha256.json` |
| `6b73641b` | **v2 specs**: smoke `69045da1`, real `754cf849`, plus `sp2x_v2_predictions.json`; tests v2 **75/75**; manifest `sp2x_build_v2_manifest_sha256.json` |
| this commit | this report; v2 preflight records copied from the clone; the clone signal test; manifest `sp2x_ready_v2_manifest_sha256.json` |

- **Real spec:** `data/SRP1/Results/P515S56/sp2x_v1/frozen_sp2x_spec_v2_754cf849.json`
  (sha256 `754cf8491dda5ef297087e95bb3608b4978141eff1c53abd6c1d29f9e557f64e`).
  - Entries: x0, n5_y2030_p1_e4 and n7_y2025_p0.25_e1. Cap 300, concurrency 1, base solves 51 × 301 = 15,351 per
    run.
  - Code pins: 647 root-level `*.py` at code commit `2ab16912`.
  - Predictions file `sp2x_v2_predictions.json` (sha256 `98b89f92…`), pinned in the spec.
- **Smoke spec:** `data/SRP1/Results/P515S56/sp2x_smoke_v1/frozen_sp2x_smoke_spec_v2_69045da1.json`
  (sha256 `69045da138c965c21c1cb2163ee5a456ffeae25e3f8aa1efdb54522ba220f4ac`).
  - The exact real x0 entry at cap 3, with base solves 51 × 4 = 204.
  - The cap is part of the eval key, so the smoke and the real x0 have different keys: smoke `9ef7f064…`, real
    `b2e0028c…`. They share candidate key `dcb43218…`.
- **Pinned clone:** `/Users/micaelsimoes/Projects/s56_sp_clone_6b73641b` at commit
  `6b73641ba37a1e8bb903b741391fad0e116dcd27`.
  - It was made with the probe's method: `git clone --shared --no-checkout`, then a detached checkout.
  - Clean, 1,042 root files byte-identical to `git show`, inputs equal.
  - `EXPORT_PROVENANCE.json` is at the clone root, with a copy at `sp2x_v1/clone_6b73641b_EXPORT_PROVENANCE.json`.
- **Instance:** case sha256 `71d34849…` and scenario checksum `73d0a230…`. Both equal the memory probe's srp1grid
  declaration and are checked at freeze, in the tests and at preflight.
- **Configuration**, built by `p515_s56_memory_probe.build_entry(T, H, 'srp1grid')`:
  - case-file AA declaration (production forces AA off under the coupling; recorded per cycle as
    `interface_coupling_aa_forced_off`);
  - ESS ageing baseline;
  - convergence-depth tail (compl_inf_tol 1e-6);
  - required_consecutive_cycles 10.
- **Entry options (common):** V-1 coupling `COUPLING_V1_NOQ`, cohort mode `independent_units_all_node_years`, TV in
  the objective, ESSO slack 1e4, flex × 2.0, and `s56_certification_stop_disabled` True. There is no V-multiplier
  capture, no `rho0_scale` and no premium (α = 0).
- **Pins:** thread caps of 1; IPOPT `/usr/local/bin/ipopt` with sha256 `b316abbe…`, version
  `Ipopt 3.14.18 (aarch64-apple-darwin24.5.0), ASL(20241111)`; the canonical interpreter (Python 3.11.11).
- **No edits** to the harness, production code, driver, fixed-plan script or calibration launcher.

## Found

1. **Plan injection** works for all three plans. I(x) equals the EV records bitwise:

   | plan | I(x) | EV record |
   |---|---|---|
   | x0 | 0.0 | `pilot_ev_v1/…/142a02890a1d630f_x0_i1` |
   | n5_y2030_p1_e4 | 944,672.0860765042 | `phase2x_ev_v2/…/launch_006/…241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x` |
   | n7_y2025_p0.25_e1 | 317,957.0085035586 | `pilot_ev_v1/…/fe40736832cfbdba_unit_i1` |

   Each staged key equals the general lattice key, and no C5 reasons are raised.
2. **`s56_investment.lattice_instance_sha256` depends on the checkout path.** The harness hashes
   `p516_lattice.describe()` (`_s56_lattice_facts`), whose `sources` hold absolute paths. Measured values: main
   checkout `e8321457…`, v2 clone `67552260…`, the probe's scratchpad clone `d08c7e88…`. The eval key, candidate
   key and I(x) are identical across checkouts. The v2 preflight compares `s56_investment` without this field and
   records both values.
3. **Tests v2: 75/75 PASS**, zero solves (every guard at 0). Record:
   `data/SRP1/Results/P515S56/sp2x_build_tests_v2/sp_launch_tests.json`.
   - T1–T3: spec freeze and recompute, options, plan injection.
   - T4: refuses without a ceiling; the CLI exits 3 and writes nothing.
   - T5: refuses on code drift.
   - T6: refuses on an existing root.
   - T7: refuses when a `p515_s4` process is alive. This is a positive control (a sleeper whose command line
     carries the string), with a negative control after it is killed. It also refuses when another `--run` copy of
     the launcher is alive.
   - T8: SIGTERM gives exit 143 and SIGHUP exit 129. The record is written, the lock released and the sleeper child
     reaped.
   - T9: the live per-cycle appender on a synthetic 60-cycle stream. It produced one line per cycle; the flags
     (would-certify, convergence, tail), the IPOPT iteration counts and the Boyd ratios; the reports at cycles 20
     and 50; the projection stop at cycle 20; and the live prefix gate, which held on an identical reference and
     fired on a changed cycle-2 line.
   - T10: the sampler stops at 28 GiB RSS and 16 GiB swap; swap-out is a flag only.
   - T11: the required-quantity assertion holds on the code. With `consecutive_converged_cycles` removed it refuses
     naming k_star and would_certify_291_300. With `cycle_wall_s` removed it refuses naming per_cycle_trajectory
     and live_per_cycle_record.
   - T12: no frozen identifier of either spec appears in any test output.
4. **Preflight-only from the clone, v2: 4/4 PASS** with 0 refusals each. The records are in `sp2x_*_v1/preflight/`.

   | spec / entry | status |
   |---|---|
   | smoke x0 | `launchable` |
   | real x0 | `launchable_after (smoke x0 record ok)` |
   | real n5_y2030_p1_e4 | `launchable_after (x0 launcher record ok)` |
   | real n7_y2025_p0.25_e1 | `launchable_after (n5_y2030_p1_e4 launcher record ok)` |

   Every other pre-launch assertion held:
   - provenance (HEAD = export commit, tracked tree clean, not the main checkout);
   - code drift: 0 of 647 pins differ;
   - environment, interpreter, IPOPT hash and version, input hashes;
   - reconstruction of the options and configuration from the probe build equals the spec;
   - collision scan: root absent, no tracked artefact or file name carries an identifier;
   - harness preconditions (no lock, no `p515_s4` process, production files clean);
   - all eight required quantities;
   - eval key and candidate key equal the spec, as recomputed by a zero-solve harness freeze;
   - the EV-plan capture path;
   - guards at 0.
5. **Signal test run from inside the clone: 2/2 PASS** (SIGTERM 143, SIGHUP 129). Record:
   `sp2x_clone_signal_test_v2/clone_signal_test.json`.
6. **Disk:** 29.8 GiB free after both clones (`df`: 30 GiB available, 97 % used). Each clone checks out 9.6 GiB.
7. **The live parser works on a real production log.** On the probe's committed `child_stdout.log` it recovers
   cycles 1–2 with all three channels' Boyd ratios and `Stable cycles = 0/10`.
8. **Predictions recorded** in `sp2x_v2_predictions.json`, x0 entry, alone, each with its basis:
   - P1 child wall 24–30 h, central 26.5 h.
   - P2 peak tree RSS 17–20.5 GiB, plateau by about cycle 50.
   - P3 k* 150–260, with about a 25 % chance of no certification by cycle 300. This is a certification-status
     prediction; its fallback is the uncertified reporting form.
   - P4 gross_SP(x0) ≥ 812,007,610.45 € (sign prediction; Jensen; AC nonconvexity caveat).
   - P5 gross between 0.95 and 1.15 bn €, low confidence.
   - P6 TV = 0, I = 0, leak 0 €.
   - P7 0 unrecovered failures.
   - P8 disk 4–7 GiB.
   - Comparability statement: SP levels are not comparable with EV levels. The defined comparison is within-SP
     ΔF(plan − x0), read beside ΔF_EV = −182,404.11 €. The EV thresholds are reported, not tested.

Objective convention for every value above: EUR of total discounted cost; gross is settlement-excluded in full;
total = I + gross(K) − TV(K).

## Commands

Both run from the clone, attached, with both streams captured and `NLP_SOLVER_PATH` set.

**Smoke (exact):**

```
cd /Users/micaelsimoes/Projects/s56_sp_clone_6b73641b && NLP_SOLVER_PATH=/usr/local/bin/ipopt LP_SOLVER_PATH=/Users/micaelsimoes/coin-or/dist/bin/clp /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_sp_launch.py --run --spec data/SRP1/Results/P515S56/sp2x_smoke_v1/frozen_sp2x_smoke_spec_v2_69045da1.json --entry x0 > data/SRP1/Results/P515S56/sp2x_smoke_v1/run_x0_launch_stdout.log 2> data/SRP1/Results/P515S56/sp2x_smoke_v1/run_x0_launch_stderr.log
```

**Real x0** (`<CEILING_H>` is the author-named wall ceiling in hours; the launch refuses without it):

```
cd /Users/micaelsimoes/Projects/s56_sp_clone_6b73641b && NLP_SOLVER_PATH=/usr/local/bin/ipopt LP_SOLVER_PATH=/Users/micaelsimoes/coin-or/dist/bin/clp /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_sp_launch.py --run --spec data/SRP1/Results/P515S56/sp2x_v1/frozen_sp2x_spec_v2_754cf849.json --entry x0 --wall-ceiling-h <CEILING_H> > data/SRP1/Results/P515S56/sp2x_v1/run_x0_launch_stdout.log 2> data/SRP1/Results/P515S56/sp2x_v1/run_x0_launch_stderr.log
```

The run writes these files into the clone, in the spec's main directory:

| file | content |
|---|---|
| `<campaign_id>_launcher.json` | the launcher record (write-once) |
| `<campaign_id>_live_per_cycle.jsonl` | the live per-cycle record |
| `<campaign_id>_samples.jsonl` | the tree samples |
| `<campaign_id>_launcher_pid.txt` | the launcher's pid |

The campaign ids are `s56sp2xsmoke_v2_x0` and `s56sp2x_v2_x0`. The eval dir is under `campaign_<campaign_id>/`, and
the IPOPT logs are under `data/SRP1/Results/P56A/evals/p515s44_<campaign_id>_<key16>_run/logs`. Copying the evidence
back to the main checkout is a later task. Files over 50 MB are never committed; they are hash-recorded in the
manifest.

## Not confirmed

- **The run path against a real child is unexercised until the smoke.** This covers:
  - live tailing of real growing files;
  - the prefix gate on the real smoke files;
  - the build, initialisation-round and terminal-phase walls;
  - `M.read_record` at cap 3 and 300;
  - the 204-solve identity.

  What has been exercised:
  - the code path with a sleeper child, in the main checkout and in the clone;
  - the parser, on the probe's committed log;
  - the appender, on a synthetic stream.
- **The prefix-gate premise is not verified for this key set.** The premise is that cycles 1–3 are bitwise equal
  between a cap-3 and a cap-300 run. It rests on two things: production reads the cap only as the loop bound
  (`shared_resources_planning.py:3140`, `3809`), and the calibration precedent held a prefix across different caps.
- **IPOPT pinning covers the 37 KB executable only.** The dynamic libraries it links (`libipopt.3.dylib`,
  `libcoinmumps`, `libcoinhsl`, `libgfortran` and others; listed with `otool -L`) are not hashed.
- **The `harness_preconditions` name in the tests' main-checkout refusal list is not explained by the record.** The
  baseline list (`['harness_preconditions', 'provenance']`) is expected to contain provenance, since the tests ran
  outside the clone. My inference is that `harness_preconditions` appears because the spec and predictions files
  were untracked when the tests ran (`git status` lists them as `??`). The test record keeps refusal names only.
  The clone preflight, on committed files, shows no harness-precondition refusal.
- **Signal delivery from a real terminal is not tested.** If the author's terminal closes, SIGHUP goes to the whole
  process group, so the harness child receives it as well. The tests signalled the launcher alone.
- **Scope of the identifier search.** It covered the test output trees, the test logs and the manifests, for the
  campaign ids and root names of both v2 specs. It did not cover untracked files elsewhere, other branches or
  `.claude/worktrees/`.
