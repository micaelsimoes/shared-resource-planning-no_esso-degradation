# P5.15 S56 Part C (C2): selected-plan ageing entries, ready to launch

Zero IPOPT solves in this stage. Nothing has been launched; the author launches from Terminal.

## Blocked on Planner

1. **P5, literal form: rule before the author launches.** The prediction file says P5's `on_failure`
   is "stop before launch". On the built (not solved) ESSO model for (A) `n5_no_ageing`:
   - `identify_variables(salvage_credit_obj)` with Pyomo's default `include_fixed=True` returns
     **two** variables, `es_soh_per_unit_cumul[1,2]` (cohort 2030, terminal) and
     `es_soh_per_unit_cumul[2,2]` (cohort 2035, terminal).
   - `[2,2]` belongs to the inactive 2035 cohort. It is **fixed** on the model at 1.0, its cohort E
     parameter is 0, and its coefficient in the credit, measured by difference, is exactly 0.0.
   - With `include_fixed=False` the result is exactly `{es_soh_per_unit_cumul[1,2]}`.
   - The other P5 clauses hold:
     - the credit's nonzero linear terms are only SoH[2030, T];
     - all 12 throughput coefficients are (0, 0);
     - the live cohort's D rows are D == 0 and phi == 1 in both blocks;
     - credit at SoH = 1 is −206,259.62538540165 against −206,259.62538540162 expected (relative
       deviation 2.2e-16);
     - kappa at build is 0.0.

   Two different checks were run:
   - **attempt 1** applied the literal reading and failed (63/64). It is kept as
     `degr_ladder_n5_2x_checks_v1/attempt1_models.json` and committed in f41e2443.
   - **The committed `models.json` (65/65)** checks the `include_fixed=False` set, plus the
     fixed / inactive / zero-coefficient property of every other variable. The literal list is
     recorded verbatim in its `P5` block.

   **Question:** does P5 hold on this reading, i.e. does "depends only on SoH[2030, T]" mean
   functional dependence? Options:
   - (a) Yes. The queue can be launched as frozen.
   - (b) No. P5 fails, and by its `on_failure` the launch of (A) without a no-credit run stops.
     Changing the design is outside this task.

   Recommendation: (a). The extra variable is fixed and carries a zero coefficient, so the credit
   cannot move with it.
2. **Disk margin is tight. This is for the author before launch.**
   - Free on the data volume: 13–14 GiB at the queue check and freeze; `df` showed 18 GiB free at
     manifest time.
   - The frozen need is 7.01 GiB (2.335 GiB per evaluation × 3, measured on the baseline record's
     eval dir and its P56A work dirs).
   - The queue refuses below 11 GiB (3 × 3 + 2 GiB).
   - The volume is 98–99 % used.

## Changed

- **f41e2443, build (zero solves):**
  - new modules:
    - `p515_s56_degr_ladder_n5.py` (launch wrapper over the driver's `--pilot-run` path)
    - `p515_s56_degr_ladder_n5_checks.py` (models / keys / code-diff checks)
    - `p515_s56_degr_ladder_n5_eval.py` (evaluator)
    - `p515_s56_degr_ladder_n5_tests.py`
    - `s56_partc_queue.sh` (single-step queue)
  - check outputs in `data/SRP1/Results/P515S56/degr_ladder_n5_2x_checks_v1/`:
    - `models.json` 65/65
    - `keys.json` 9/9
    - `code_diff.json` 12/12
    - attempt 1 kept
  - tests `degr_ladder_n5_2x_tests_v1/degr_ladder_n5_tests.json` 49/49 (stub children).
- No frozen ladder file, production file, existing harness, TASKS.md, REVISION_CONTEXT.md or
  existing record was edited.
- **Frozen spec:** `data/SRP1/Results/P515S56/degr_ladder_n5_2x_v1/pilot_spec_e4bf7a60.json`, sha256
  `e4bf7a60762088a458e6da90309e52a0b498fcc551d76f61b096f23c4f271eb2`. It was frozen from committed
  code at f41e2443.
- **Configuration:**
  - plan `n5_y2030_p1_e4` (z = [0,0,4,8,0,…]), EV instance `s56_srp1grid_3x3_ev`;
  - `flex_price_multiplier` 2.0 (record level; paper 1x);
  - K = 300, settled stop disabled, pricing capture on;
  - one block of three at concurrency 3;
  - `phase_harness_config(2.0)`, which gives the same keys as the baseline 241b04a8 and the
    no-credit record fc26835384.
- **The three entries:**

  | tag | label | model_variant | TV in objective | eval key |
  |---|---|---|---|---|
  | A | n5_no_ageing | ageing_enabled False, calendar 0.985, eol 0.8, 'end' | True | c52b52b11d972308 |
  | B | n5_cycling_only | ageing_enabled True, calendar 1.0, eol 0.8, 'end' | True | 83636293ff524c31 |
  | C | n5_cycling_only_notv | as B | False (explicit) | f52fb9e92cf7a4d8 |

- **Predictions slot:** `data/SRP1/Results/P515S56/degr_ladder_n5_2x_v1_predictions.json` (bb565a37).
  - The spec pins it to sha256 `5576d107db4268ae1005685052dd8c966bde4ee88183694e1df23b9759792686`.
  - `--run` refuses unless the file is committed, clean, valid and matches that sha. It then writes
    `<root>/predictions_at_launch.json` write-once before the driver runs.
- **Ready manifest:** `data/SRP1/Results/P515S56/degr_ladder_n5_2x_ready_manifest_sha256.json`, sha256
  `294a9c8abefcfad79f2f6d716a8262e1d40b3ed04154e7da0172b6a72eff5315`. It inventories 35 files; this
  report is not one of them.

### Launch (author, Terminal)

```
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && bash s56_partc_queue.sh
```

- Read-only check first: `bash s56_partc_queue.sh --check`. At 11:03:53Z it printed "would run
  p515_s56_degr_ladder_n5.py launch 001 (spec pilot_spec_e4bf7a60.json); 3 evaluation(s) at
  concurrency 3; disk need 11 GiB, free 13 GiB" and returned rc 0.
- The queue runs attached under `caffeinate -i`, with stdout and stderr in
  `<root>/launch_<n>_{stdout,stderr}.log`. It holds a lock directory, refuses on a dirty checkout
  or when the overnight / T5 / campaign lock is present, and resumes at the next invocation number.
  It prints each child's exit code.
- The evaluation dirs will be
  `data/SRP1/Results/P515S56/degr_ladder_n5_2x_v1/launches/launch_001/evals/<key16>_<label>`.

### Evaluation after the launch (C4)

```
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_degr_ladder_n5_eval.py \
  --root data/SRP1/Results/P515S56/degr_ladder_n5_2x_v1 --out <new dir>
```

## Found

- **Preflight** (`--run --preflight-only`, `degr_ladder_n5_2x_v1_preflight/pilot_preflight.json`):
  - pass True, solves 0;
  - launched False, launch dir created False;
  - record sha256 `54faa3e2…`;
  - the lock was acquired and released;
  - the predictions slot is committed, clean, valid and its sha matches;
  - no harness refusals;
  - stderr 0 B.
- **Ceiling:**
  - the projected wall is 3.094 h against a 4 h ceiling. The projection is the frozen
    settled-block rule, kappa·psi·t_300 for a block of 5; a block of 3 is no worse.
  - Prediction T (wall ≤ 3.1 h) sits close to this projection.
- **Memory:** 3 × 3.29 GiB = 9.87 GiB is required; 16.15 GiB was available at the check.
- **Keys and collisions:**
  - A, B, C, the baseline and the no-credit record have five distinct keys.
  - The A/B/C options differ from the baseline's options only by `model_variant` (A, B) or by the
    TV flag. The no-credit record's candidate differs from the baseline's only in the TV flag,
    label, eval_dir and working_dir_ids.
  - Collision scan: 442 committed spec / launch files, this root excluded, 0 collisions.
  - Raw key scan: 27,767 `evaluation_record.json` under `data/SRP1/Results`, 0 hits.
- **Code diff** (`code_diff.json` 12/12):
  - The child-reachable closure from `p515_s44_campaign_harness` is 83 modules. It is built from
    the AST imports plus string-literal module names, which cover the dynamically imported
    diagnostics.
  - The closure has **no** change from d5f77b02, 06fa2cad, bf1b54be or cbdeb20c to HEAD, nor in
    the working tree.
  - The inputs `data/SRP1/SRP1.json`, `data/SRP1/SharedESS` and `instances_v1` are unchanged.
  - The harness sha `05a9838c…` is the same in all four reference launch specs and now.
- **Parent-side diffs (not child-reachable, information only):**
  - `p515_s56_search_driver.py` changed since d5f77b02 and 06fa2cad (map_record /
    solve-profile reconciliation mapping v2, phase functions). It is unchanged since cbdeb20c,
    so the pilot path is identical to the reference-unit ladder's.
  - `p515_s56_search_policy.py` changed since 06fa2cad.
  - `p515_s56_manuscript_tables.py` changed since cbdeb20c.
- **P5 structural check** (`models.json`):
  - 65/65 on the reading in Blocked item 1;
  - six built models, zero solves (guards verified 0).
- **Evaluator dry run** (`degr_ladder_n5_2x_eval_dryrun_v1/degr_ladder_n5_eval.json`):
  - 33/33, stderr 0 B, pickle load/loads 0, guards verified 0.
  - A and B use the baseline record as stand-ins and C uses the no-credit record. Every
    prediction verdict in it is flagged "DRY RUN on stand-in records … not a result".
  - Reproduced to the cent (objective convention: EUR of total discounted planning cost at K = 300,
    2 %; F = I + gross − TV; no-credit form I + gross; gross is settlement-excluded):

    | quantity | baseline 241b04a8 | no-credit fc26835384 |
    |---|---|---|
    | net saving with credit | **182,404.11** | 176,234.10 |
    | net saving without credit | 131,332.62 | **131,812.11** |
    | operating saving | 1,076,004.71 | 1,076,484.20 |
    | DN flexibility / TN generation / other | 845,364.86 / 230,627.25 / 12.60 | 849,797.81 / 226,673.79 / 12.60 |
    | TV at K | 51,071.49 | 44,421.99 (reporting) |
    | I | 944,672.09 | 944,672.09 |
    | V_pair vs x0, class | 469.36, improver | 430.07, improver |

    - x0 gross is 812,007,610.45.
    - Baseline SoH by period: 0.8782 / 0.7743. EFC/day: 1.0676 / 0.9888.
  - Every prediction id (M, S1–S3, P1–P5, T) is scored. P5 is scored from the committed
    `models.json` (sha `86dc1c21…`).
- **Unexpected:** the no-credit key is cited in the task and the predictions file as "fc268358…".
  The real key is `fc26835384f0c04b…`; the evaluator and spec use the real key.

## Not confirmed

- **No run has happened.** Nothing about the three entries' outcomes is known. Every prediction
  verdict in the dry run is a code-path exercise on stand-ins.
- **Behaviour at concurrency 3** is projected, not measured. The baseline ran at concurrency 5:
  7,249 s wall, 2.68 GiB peak RSS, 2.34 GiB written.
- **The P5 reading** awaits the Planner's ruling (Blocked item 1).
- **Disk headroom** at launch time depends on the volume's state then. The queue re-checks it.
- **Scope of the collision and key scans:**
  - searched: committed specs and launch files under `data/SRP1/Results`, and all
    `evaluation_record.json` under `data/SRP1/Results`, tracked or not;
  - not searched: other directories, worktrees or archives.
