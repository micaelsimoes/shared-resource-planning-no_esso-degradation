# P5.15 S56 T5-a — Table 5 completion launches built and frozen; preflights and tests passed; queue ready for the author (Worker report, 2026-12-09)

Authority: `TASKS.md` "Table 5 completion runs (author order, 2026-12-09)", step T5-a; the Planner's T5-a task.
Precedent: TASKS 6f / "Overnight run 1", `P5_15_S56_LADDER_NOTV_READY_REPORT.md`.

**Solve claim.** Nothing was solved and nothing was launched. Every freeze, test, preflight-only run, resume check and
queue `--check` ran under an armed `SolveProfileGuard(permitted=())`, verified at 0, with pickle load/loads blocked.
Existing roots, tables v4 and supplements were only read.

**Objective convention** (every value below): F = I(x) + gross_operational_cost − TV credit (convention (i), TV in the
objective), € of total discounted planning cost, oracle mapping v2. dF = F_set(x) − F_set(x0) at K = 300, at the same
price level. Price labels: old record level 1.0 = new 0.5×; old 2.0 = new 1×.

## Blocked on Planner

Nothing stops the author's launch except your acceptance of items 1–3.

1. **Two tool-level readings. I did not edit `p515_s56_fixed_plan.py`. Please confirm.**
   - **The plan count.** `fixed_spec` refuses a real launch unless it has exactly 5 plans (`p515_s56_fixed_plan.py:413–414`). The order has 3 plans (A) and 1 (B).
     - The new freeze tool `p515_s56_t5fill_freeze.py` sets the count for one `fixed_spec` call, then restores 5 and asserts it.
     - Nothing at launch re-checks the count: not `verify_fixed_at_launch`, not `fixed_step`, not the resume check, not the evaluator.
   - **The collision-scan scope.** The module's freeze scans every eval key in the domain (37,042 plans × 2 depths) at the spec's configuration (`p515_s56_search_driver.py:2028–2054`). That scan refuses by construction at any price level that already has committed roots:
     - 1.0: 3 files of `phase1x_ev_confirm_v1`;
     - 2.0: 31 files of `pilot_ev_v1` and `phase2x_ev_v1/v2/v3`.
   - A fixed-plan launch requests only one settled block of its own plans (`p515_s56_fixed_plan.py:579–601`). So the refusing scan now covers the plans' settled keys against every tracked artefact outside the own root, with the cache root **not** excluded. Result: 0 collisions over 434 files.
   - The domain-wide scan is still recorded in the spec, as information (`t5fill.isolation.domain_scan_information`). It collides only in same-level roots.
   - **Why not edit the module instead:** that would change its sha256, which is frozen in the three committed fixed-plan specs (`a856b252`, `c0ba857d`, `a025204c`). Their evaluator and resume check would then fail on code drift. T1 shows the module is byte-equal to its blob at `223c92c2` and none of the three specs drifts.
   - Alternative: edit the module and accept the drift on the three committed roots.
2. **Comparator path (step 2 of the order). x0 is not re-run in either launch. Please confirm.**
   - **A: supported natively.** Reference x0 is served from the cache root `phase1x_ev_v1` by exact eval key. This is the module's 6a form (`p515_s56_fixed_plan.py:415–417, 496–505`; `D.confirm_cache_source`, `p515_s56_search_driver.py:3706–3771`).
     - The served record is `cad9c4b0…_x0__settled__ev_1x` (launch 7), F 665,242,478.81, 5/5 limits, k* 85.
     - The x0 exit record `9a4396f6…` is served too, so the x0 exit-view check runs.
   - **B: a declared record, read at T5-c.** The pilot record cannot serve as the reference:
     - `pilot_ev_v1` is a pilot root (`pilot_spec_92547279.json`), not a phase root, so it cannot be a cache root (`confirm_cache_source` needs a terminated phase root).
     - No phase root holds x0's 2× settled key in its own launch records. A grep of `P515S56/*/launches/launch_*.json` finds it only in `pilot_ev_v1`.
     - **Including x0 in B is refused by the module's own disk scan** (`p515_s56_fixed_plan.py:513–515`), because the pilot record carries that key (test T2). So the "x0 in the launch" path does not exist either.
   - B's spec therefore references n9 itself (the only plan) and declares the comparator in `t5fill.comparator`. The freeze checks that:
     - the record's eval key equals the spec's x0 settled key (`142a0289…`);
     - its sha256 is `d135656e…`, matching the predictions file;
     - it is settled at 300 with F 812,007,610.45 and 5/5 limits;
     - it is the record the published 2× comparisons used, with the same key and harness (`phase_spec_600bbceb` cache index).
   - The published comparisons use the same cross-root reading: tables v4 T1.dF.2.0 = `phase2x_ev_v2` launch 6 against this record, read through `settled_by_level`, `p515_s56_fixed_plan_eval.py:83–122`.
   - Test T1 shows the summary the 2× phase served equals `map_record` of the directory now, byte for byte.
3. **The `evaluated_as` readings in `t5fill_v1_predictions.json` are mine.** The statements are verbatim. Points to confirm:
   - **"Resolved" in A1 and B1** is the manuscript reporting class (`report_class`, R 10,000 €, band 3,000 €, Expert ruling 3). So it means |dF| > 13,000 € with the right sign. `P.classify_settled` is reported beside it.
   - **B3 and its contrary condition overlap.** B3 holds on d ∈ [5, 25] k€. Its contrary, "within ≈ 3 k€ of R or better", is d ≤ 13 k€, so a d in [5, 13] k€ would be both "held" and "contrary". Both are reported.
   - **M's "0 unrecovered local failures"** is read as `local_solve_failures` 0 and the extended reconciliation holding. Recovered ESSO events are counted, not treated as failures.
   - **T's "written per evaluation"** is measured as the eval dir plus its two `P56A/evals` working dirs.
4. **Resume check: 16/17 on each root. The one failure is memory.** The script checks 5 slots × 3.29 = 16.45 GiB; 15.74 GiB was available with this session open.
   - That item uses the spec's harness concurrency (5), not the block size.
   - The launch's own preflight, at its real concurrency, **passed**: A 3 × 3.29 = 9.87 GiB, B 3.29 GiB, available 15.74 GiB.
   - Options: accept this; or the author re-runs the resume check with the app closed, writing to a new `--out`.
5. **T5-c needs an evaluator; this is not blocking now.** `p515_s56_fixed_plan_eval.py` check E requires every prediction id to be one it knows (M, L3-*, L15-*, P1, P2, R-*, projection). On these roots it would exit 3. It also has no cross-root comparator for B.
   - Its checks A–D still apply: drift, launch checks, chain replay, report recompute, independent re-read.
   - T5-c therefore needs a T5 evaluator, or an extension of the existing one, at zero solves. That is for T5-c to authorize.

## Changed

| commit | content |
|---|---|
| `75013f20` | `data/SRP1/Results/P515S56/t5fill_v1_predictions.json` (`8b4f381d…`), committed **before** any freeze |
| `a65d7385` | `p515_s56_t5fill_freeze.py`, `p515_s56_t5fill_tests.py`, `s56_t5fill_queue.sh` (new); `p515_s56_fixed_plan.py` and the driver unchanged |
| this commit | the two frozen roots (spec + freeze logs), preflights, resume checks, tests v1 evidence, queue `--check` log, evidence manifest `t5fill_ready_evidence_manifest_sha256.json` (`3fc58838…`), this report |

**The two frozen specs.** Both were frozen from `a65d7385` with the code clean, and both freeze stderr logs are empty.
- Both record `git_head` `a65d7385…`, the predictions sha `8b4f381d…`, and the freeze tool sha `bceef71c…`.
- Both carry `code_sha256` of the driver files plus the module (`a75a23fb…`).

| root | spec sha256 | level (old / new) | reference | plans: settled eval key, staged plan sha, I(x) € |
|---|---|---|---|---|
| `t5fill_1x_v1` | `666e41b3390aa21b26a3d03659a206d658dcd4281534a47d91e0c623e6857bc7` | 1.0 / 0.5× | x0 from cache `phase1x_ev_v1` | n5_y2030_p1_e4 `72ec9a56…`, `01eb1611`, 944,672.09; n5_y2030_p1.25_e4 `118d6614…`, `b0e7d3f4`, 992,268.11; n9_y2030_p1_e4 `f452fb0a…`, `a00eeccd`, 944,672.09 |
| `t5fill_2x_v1` | `fc717aeaa383e0e454f3e92ed80215d9f0ae3b59c7ef1ea70bb39788473ce2f4` | 2.0 / 1× | n9 (plan); x0 = declared comparator `142a0289…` | n9_y2030_p1_e4 `b9298162…`, `a00eeccd`, 944,672.09 |

Settings common to both specs:
- **Objective and ageing:** TV (i) in the objective; baseline ageing (C2 calibration, φ_cal 0.985, soh_min 0.70).
- **Settled run:** stop disabled with pricing capture; K 300; R 10,000 €; e_EV 17,494.05 €.
- **Ceiling:** 4 h against the frozen settled projection of 3.09 h.
- **Instance:** `SRP1__s56_srp1grid_3x3`, EV profiles checksum `0040b146…`.

## Found

### 1. Configuration equality (asserted in code, `t5fill.config_equality`)
- Each spec's harness equals its reference phase spec's harness, unmasked:
  - A against `phase_spec_feb487b7` (phase1x_ev_v1);
  - B against `phase_spec_600bbceb` (phase2x_ev_v3).
- Each spec's `by_depth.settled` equals the other level's reference spec with `flex_price_multiplier` masked.
- **All four diffs are empty.**

### 2. Cache isolation (asserted in code, `t5fill.isolation`; every check true)
- Both roots were new.
- The plans' settled keys:
  - appear on no `evaluation_record.json` under `data/SRP1/Results` (27,763 scanned);
  - appear in no tracked artefact (434 files);
  - name no `P56A/evals` working dir (1,872 entries), and neither does the phase id.
- No comparator key is among the plans' keys.
- A's cache serves no plan, at either depth. B declares no cache source.
- The cache root is re-verified equal to the frozen index at every launch (the module's `verify_fixed_at_launch`).
- Information only:
  - n9's **exit**-depth key at 2× is carried by `phase2x_ev_v2` launch 5 and `phase_spec_600bbceb`. This is the screened record (−168.9 k€); a fixed-plan launch never requests the exit depth.
  - Domain-wide collisions: A `phase1x_ev_confirm_v1` 3 files; B `phase2x_ev_v2` 21, `phase2x_ev_v3` 7, `pilot_ev_v1` 2, `phase2x_ev_v1` 1.

### 3. Capture paths (rule eleven, asserted before any run, `t5fill.capture_paths`)
- The module checklist is frozen and recomputes equal.
- Every quantity the evaluation must report was extracted, using the launch's own code (`map_record`, `terminal_components`), from real settled directories of this configuration. The quantities: F, I, gross, TV, ν (V.S), Π (V.PR), A, G, the five limits (gates), k* (`exit_view.read_cycle`), EFC/day per cohort, min SoH.
  - **x0 comparators:** 1.0 gives ν 14.96, Π 140.88, A 249.44, G 0, k* 85; 2.0 gives ν 13.45, Π 5.46, A 33.34, G 0, k* 120. Both are 5/5.
  - **A storage plan** (`ladder_1p5x_v1` n5_y2030_p1_e4): EFC/day 1.054 / 0.990, min SoH 0.7748.
- Where each quantity lands in `phase_results.json` is recorded in the spec.

### 4. Tests, preflight, resume (zero solves; stderr empty everywhere)
- **Tests v1 `t5fill_tests_v1`: 27/27** (168 s; from `a65d7385`, code clean; `6db04955…`, manifest `a90444c0…`):
  - T1 comparators and specs, 15/15: keys equal three ways; served summary = `map_record` now; config, capture and isolation hold; the module is unchanged.
  - T2 refusals, 1 check covering 8 cases: the module alone refuses 3 plans; x0 added to B is refused (disk hit `142a0289…`); plan count 0 or 6; a root holding a file; another level's comparator; one settled field changed; a false checklist item.
  - T3 the queue on stub roots, 8/8: `--check` before and after; full run exit 0 with the queue log; re-run skips; a not-settled plan stops the queue with exit 5; disk short gives exit 66; refusals with exit 64 for a dirty checkout, a live T5 queue lock, a live overnight lock, a live harness campaign lock, and a live matching process; a kill during step 1 followed by resume with invocation 002.
  - T4 no harness hazard string, 1/1. Guards 2/2.
- **Preflight-only: PASS × 2**, and no launch dir was created.
  - Next action: one `fixed_plan_settled` block — A × 3 in the declared order, B × 1.
  - Harness preconditions `[]`; ceiling 0 + 3.09 ≤ 4.0 h.
  - Memory: A 9.87 GiB needed, B 3.29 GiB needed, 15.74 GiB available.
  - Records: A `61bd82e6…` (with 26 cache records); B `b0180c00…`.
- **Resume check: 16/17 × 2** (A `f5133a8a…`, B `9d89af24…`). Only the memory item fails (Blocked 4). The items that passed:
  - spec, levels and harness;
  - plans and predictions sha;
  - checklist, collision and disk scans;
  - no drift;
  - the root holds only the spec and its logs;
  - launch checks;
  - first action;
  - ceiling;
  - disk.
- **Queue `--check`** (real configuration, exit 0): step 1 would run `phase_spec_666e41b3.json` (3 evaluations, needs 11 GiB); step 2 `phase_spec_fc717aea.json` (1 evaluation, needs 5 GiB). 24 GiB free.

### 5. Predictions (recorded, not yet evaluated)
- M, A1–A5, B1–B3 and T are in `t5fill_v1_predictions.json` with thresholds, and are embedded in both specs.
- Nothing has been measured yet.
- Derived values are read from committed records with their sha256: comparators, I(x), the 0.75× and 1.5× cells of tables v4, the 2× exit rows, and n5 at 2× settled 811,825,206.34 (`907ff744…`).

### 6. The queue `s56_t5fill_queue.sh` and the command for the author
- **Order and capture.** It runs A then B, attached, under `caffeinate -i`, with `NLP_SOLVER_PATH=/usr/local/bin/ipopt`. Each launch's stdout and stderr go into its root. Every queue line is also appended to `s56_overnight_queue_logs/t5fill_queue_<UTC>_<pid>.log`.
- **It refuses (exit 64) when:**
  - another T5 queue is running;
  - the overnight queue's lock has a live pid;
  - the harness campaign lock has a live pid;
  - a live `p51x_*.py`, `s56_overnight_queue.sh` or `w187_terminal_chain.sh` process exists;
  - the tracked files are not clean.
- **Before each step** it repeats the campaign checks and needs free disk ≥ 3 GiB × evaluations + 2 GiB (A 11 GiB, B 5 GiB). If disk is short it stops with exit 66.
- **On failure and after a kill:** it stops on any non-zero step exit. After an interruption it resumes by the launcher's own rule.
- No evaluation step runs: the precedent queue did not run one, so the evaluation is T5-c.

```bash
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && bash s56_t5fill_queue.sh
```
- Read-only status first (zero solves): `bash s56_t5fill_queue.sh --check`.
- Run it from Terminal with the Claude app closed.
- Expected durations (Planner's T): **A ≈ 2.3–3.1 h, B ≈ 2.0–2.7 h, total ≈ 4.3–5.8 h.**
- Disk: ≤ 2.6 GiB per evaluation predicted, so about 10.4 GiB for the 4 evaluations; 24 GiB free now.

## Not confirmed

- **No real run of either spec exists.** Walls, RSS and disk at these levels for 3 and 1 concurrent evaluations are unmeasured. The frozen projection (3.09 h) is the 2× pilot's, at 5 concurrent.
- **Recognised campaigns.** The queue recognises other campaigns only by its pattern, the two lock files and the overnight lock. A campaign started from another checkout or worktree under a different name would not be seen. I tested with stub markers, not against a real campaign.
- **Memory with the app closed** was not measured. The 15.74 GiB figure was read with this session open.
- **Scope of the disk-scan and collision-scan claims:**
  - Disk scan: every `evaluation_record.json` under `data/SRP1/Results`, tracked or not. Not scanned: worktrees, archives, other `data/` cases.
  - Collision scan: `git ls-files data/SRP1/Results` campaign, search and phase specs and launch records.
- **The B comparison at T5-c** depends on reading the pilot record by exact key. Its F and summary equality were proven at the freeze, and the record's sha256 is pinned. No tool yet computes B's dF and class (Blocked 5).
- **Basis discrepancy, recorded, not acted on.** A5 and B3 cite "1.5× +16.3" k€. The committed cell T1.n.3.0.n9_minus_p1 is +17,304.08 €. No threshold uses it.
