# P5.15 S56 D1a — degradation ladder at 2×: ready to launch (build only, zero solves)

Worker, 2026-12-03. Order: TASKS.md "S56 final order (author, 2026-12-03)", D1a. Nothing was launched. Every
check ran at zero IPOPT solves under armed guards. The only "solves" were stub children and stubbed NL solves in
tests.

## Blocked on Planner

1. **Predictions file (D1b).** `--run` refuses until
   `data/SRP1/Results/P515S56/degr_ladder_2x_v1_predictions.json` meets three conditions:
   - it exists;
   - it is committed clean;
   - it validates under `p515_s56_fixed_plan.validate_fixed_predictions`, which requires key `M` (must-hold).

   The schema is frozen in the spec (`degradation_ladder.predictions_slot`):

   ```
   {"predictions": {"M":    {"statement": str (must hold), "evaluated_as": str (the formula, on the D1d evaluation output), "on_failure": str},
                    "<id>": {"statement": str, "evaluated_as": str, "on_failure": str}}}
   ```

   At `--run`, the file's sha256 is written once to `<root>/predictions_at_launch.json` before the driver starts.
   The preflight reports the slot as pending (`exists: False`); that is expected.
2. **Nothing else is blocked.** After D1b is committed, the author launches from Terminal with the command
   below. No further Worker step is needed before the launch.

## Changed

- **Commit df727f28** (build): the wrapper `p515_s56_degr_ladder.py`, the checks `p515_s56_degr_ladder_checks.py`,
  the evaluator `p515_s56_degr_ladder_eval.py` and the tests `p515_s56_degr_ladder_tests.py`, plus:
  - checks output `data/SRP1/Results/P515S56/degr_ladder_2x_checks_v1/`: `models.json` 65/65 and `keys.json` 7/7,
    with stdout and stderr logs. The failed attempts are kept: `attempt1_*`, `attempt2_*`, `attempt3_*`,
    `attempt1_keys*`.
  - tests output `data/SRP1/Results/P515S56/degr_ladder_2x_tests_v1/degr_ladder_tests.json` (33/33) and its logs.
- **This commit:**
  - the frozen spec `data/SRP1/Results/P515S56/degr_ladder_2x_v1/pilot_spec_5303388a.json`
    (sha256 `5303388aeb57f90ee3dfcad27c511c443cd11470b8d513042889177e23f39915`), with freeze logs
    `degr_ladder_2x_v1_freeze_{stdout,stderr}.log`;
  - the preflight `degr_ladder_2x_v1_preflight/pilot_preflight.json` (pass, no launch dir created, solves 0) and its
    logs;
  - the evaluator dry run `degr_ladder_2x_eval_dryrun_v1/degr_ladder_eval.json` (15/15) and its logs, run from
    committed code at df727f28;
  - the sha256 inventory `degr_ladder_2x_ready_manifest_sha256.json` (34 files);
  - this report.
- **No production code changed.** `shared_energy_storage_data.py`, `shared_resources_planning.py`,
  `p515_s44_campaign_harness.py` and `p515_s56_search_driver.py` are untouched. `p515_s56_fixed_plan.py` is unedited;
  the wrapper imports it.
- **Launch vehicle.** I used the driver's pilot path (`--pilot-run`) through the wrapper. I did not use the
  fixed-plan or phase path, because that path keys records by (z, depth) and so cannot hold two entries of the same
  plan. The pilot path already provides what this launch needs:
  - labelled entries with per-entry options (here `model_variant`);
  - one block of 2 at concurrency 2;
  - the O_EXCL lock;
  - `real_launch_preflight`;
  - interruption handling and resume;
  - hash-chained launch records and manifests;
  - `--preflight-only`.

  The wrapper adds a spec field `degradation_ladder`. Before handing over to `D.main(['--pilot-run', ...])`, it runs
  these checks:
  - code drift;
  - modules committed clean;
  - the predictions slot;
  - ceiling (exit 6 if exceeded);
  - disk (exit 6 if short).

### Configuration (frozen)

| item | value |
|---|---|
| plan | `n7_y2025_p0.25_e1` (candidate key `0998d021…`) |
| flex price | 2.0× |
| objective | TV in the objective (convention (i)) |
| cohort formulation | `independent_units_all_node_years` |
| ESSO slack | 1e4 |
| instance | derived EV instance `s56_srp1grid_3x3_ev` (case sha256 `45e8e700…`) |
| K | 300 (settled stop disabled, cap 300) |
| concurrency | 2 (one block, `[unit_no_ageing, unit_cycling_only]`) |
| `unit_no_ageing` | eval key `2885372a6cee37ef…`; variant `{ageing_enabled: False, calendar_retention_per_year: 0.985, eol_retention_r: 0.8, available_energy_soh_point: 'end'}` (case-file values except ageing off) |
| `unit_cycling_only` | eval key `3e0720b9bf8e1e2e…`; variant `{ageing_enabled: True, calendar_retention_per_year: 1.0, eol_retention_r: 0.8, available_energy_soh_point: 'end'}` |
| references (not re-run) | baseline `fe40736832cfbdba_unit_i1` (record sha256 `6627f0e1…`); x0 `142a02890a1d630f_x0_i1` (record sha256 `d135656e…`); both under `data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/`, both settled at K = cycles_run = 300 |

### Exact Terminal command (author)

Run this after D1b is committed:

```
cd /Users/micaelsimoes/Projects/share-resource-planning-no_esso-degradation && caffeinate -i zsh -c 'R=data/SRP1/Results/P515S56/degr_ladder_2x_v1; n=001; if [ -e "$R/launch_${n}_stdout.log" ]; then echo "launch_${n} logs exist: not re-run"; else NLP_SOLVER_PATH=/usr/local/bin/ipopt /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_degr_ladder.py --run --root "$R" --take-over-stale-lock > "$R/launch_${n}_stdout.log" 2> "$R/launch_${n}_stderr.log"; rc=$?; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launch $n exit $rc"; fi'
```

The command:
- runs attached;
- captures both streams;
- uses the canonical interpreter and IPOPT;
- refuses to overwrite existing launch logs.

If the launch is interrupted, rerunning the same command with `n=002` resumes it. The driver moves the incomplete
launch aside, as tested in L5.

### Projected wall, ceiling and disk

- **Wall.** The frozen projection is κψt₃₀₀ = 1.18 × 1.0867 × 2.4126 h = **3.09 h**, below the 4 h ceiling.
  - The projection is for a block of 5. A block of 2 should have no more contention.
  - The 7 pilot children took 2.14–2.62 h to K = 300 at 5-way. The `unit_i1` child, which is the same plan, took
    2.53 h.
  - The author's estimate of ~2.5 h is consistent with these figures.
  - The ceiling rule is in the spec: exit 6 and nothing launched if the projection exceeds 4 h.
- **Disk.**
  - Per evaluation: 2.56 GiB (eval dir 0.38 GiB plus P56A work dir 2.18 GiB, measured on the `unit_i1` pilot
    evaluation).
  - Need: **5.12 GiB** for 2 evaluations.
  - Free at preflight: **30.1 GiB**.

### Record paths (after the run)

- **Evaluation records.** By the pilot path's naming, `<key16>_<label>` under
  `data/SRP1/Results/P515S56/degr_ladder_2x_v1/launches/launch_001/evals/`:
  - `2885372a6cee37ef_unit_no_ageing/`
  - `3e0720b9bf8e1e2e_unit_cycling_only/`
- **Launch record and manifest:** in `launches/`.
- **D1d evaluation command**, to a new directory:

```
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_degr_ladder_eval.py \
  --x0-dir data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1 \
  --arm baseline=data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/fe40736832cfbdba_unit_i1 \
  --arm no_ageing=<root>/launches/launch_001/evals/2885372a6cee37ef_unit_no_ageing \
  --arm cycling_only=<root>/launches/launch_001/evals/3e0720b9bf8e1e2e_unit_cycling_only \
  --out data/SRP1/Results/P515S56/degr_ladder_2x_eval_v1
```

## Found

### Check 1: the variants act on the corrected multi-cohort model

Result: `models.json`, 65/65, zero solves. The models were built through the child's own hook
(`H._config_hook_factory`) in scratch, at the frozen 2× configuration.

- **The production switch reads the arm.** `_esso_ageing_model_settings` reads the arm in every arm, and the cohort
  formulation does not bypass it. The corrected formulation `independent_units_all_node_years` and the cohort-units
  registry are in force on every ESSO model.
- **The model has one live cohort**, at node 7 / 2025 with E = 1 MWh. Its D, SoH and floor rows are active in every
  block.
- **no_ageing:**
  - every cohort / block-year D row is exactly `D == 0`;
  - φ = 1 exactly;
  - the floor bound is unchanged;
  - the ESSO NL differs from the baseline at node 7 and only there.
- **cycling_only:**
  - φ = 1 exactly;
  - the D row is unchanged: same form, k = 35,851.361, the same n and coefficients, bitwise equal to the
    baseline's;
  - the floor bound is unchanged;
  - the NL differs only at node 7.
- **control** (variant at the case-file values, ageing True): every ESSO NL file and every triple read-back is
  identical to the baseline's.
- **baseline:** k = N·D/(−ln R) of the declaration (relative 1e-12), and φ = 0.985.
- **Terminal captures.** I rehearsed the post-run captures on the corrected models after the S56 settings:
  - `model_variant_readback_models` on clones, all matching;
  - `ageing_trajectory_terminal`.

### Check 2: eval keys

Result: `keys.json`, 7/7.

- The two ladder keys differ from each other and from the baseline's.
- Every composed key equals the key that a scratch `freeze_campaign_spec` gives.
- The settled baseline and x0 records carry this configuration's keys.
- No committed spec or launch record carries a ladder key. The scan covered 431 files, with the new root excluded.
- No `evaluation_record.json` under `data/SRP1/Results` carries a ladder key (27,750 records scanned).
- The freeze re-ran the same scan: 0 collisions, 0 disk hits.

### Check 3: x0 is unchanged by the variants

- x0 has no storage, so every cohort at every node is inactive and every D, SoH and floor row is deactivated.
- For no_ageing, cycling_only and control:
  - every ESSO NL is identical to the baseline's;
  - over two stubbed ADMM cycles (NL stubs, no IPOPT), all 102 TSO / DSO / ESSO NL files and the per-cycle
    diagnostics are identical.
- **Conclusion:** x0's settled record serves as the reference, and no x0 run is needed.

### Check 4: capture path and evaluator

- **The spec's `capture_path_checklist` is all true.** It is asserted at freeze and checked again at launch.
- **The evaluator reports these quantities:**
  - value_i = net(x0) − net(x), equal to gross(x0) − gross(x) + TV(x) because TV(x0) = 0;
  - value_noTV = gross(x0) − gross(x);
  - margin = value_i − I, cross-checked against −ΔF_set;
  - V_pair;
  - the settled class versus x0;
  - the within-3 k€-of-R flag (Expert ruling 3);
  - the ageing columns.
- **It refuses a record when any of these fails:**
  - the identity check (eval key, candidate key, variant);
  - exit 0;
  - settled at K = cycles_run = 300;
  - gates pass;
  - F_set = I + gross − TV.

**Old-table definitions, with sources.** The manuscript ageing table is W160 export T8
(`p515_s53_w160_step6_freeze_export.py`, columns from `p515_s53_w157_step6_tables.ageing`). AE and EFC are defined in
`p515_s53_w135_resettle_ext_campaign.py` (DEFINITIONS, per_cell) and `p515_s46_ageing_mechanism.py`.

| column | definition |
|---|---|
| AE | pv(SoH_used), with SoH_used = E_available / E_rated for the live cohort (node 7, 2025) |
| EFC/day | pv(efc_per_day), with efc_per_day = avg / (2 E_rated) |
| pv weights | w_y = 1/1.02^(y−2025), y ∈ {2025, 2030, 2035}; checked bitwise equal to the instance DiscountFactor 0.02 |
| floor binds | the first block year with \|SoH_end − soh_min\| ≤ 1e-6 |
| min SoH | min over blocks of the end-of-block SoH (requested here; the old table had the floor-binds column) |

- **Primary source:** `s56_cost_breakdown.json` per_cohort_throughput (`p515_s56_cohort_diagnostics.cohort_degradation`).
- **Cross-checks:** the SoH-floor sidecar, and the old source `ageing_trajectory_terminal`, which agrees per block
  to ≤ 1e-9.

**Dry run** on the baseline settled 2× record (`degr_ladder_2x_eval_dryrun_v1/degr_ladder_eval.json`, 15/15, zero
solves). Objective convention: € of total discounted cost at K. Gross is settlement-excluded. TV is in the objective
(convention (i)).

| arm | gross(x) | TV(x) | value_i | value_noTV | I | margin | V_pair | class vs x0 | EFC/day (pv) | AE (pv) | min SoH | floor binds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 811,667,801.83 | ≈ 0 (−5e-36) | 339,808.62 | 339,808.62 | 317,957.01 | **+21,851.61** | 48.57 | improver | 0.8528 | 0.7975 | 0.70000 | 2035 |

- **x0 reference:** gross 812,007,610.45, I = 0, TV = 0.
- **Margin.** It reproduces the committed 2× phase value
  `phase2x_ev_v3/phase_results.json` → `report.candidates[n7_y2025_p0.25_e1].confirmation.dF_set` = −21,851.60880291462
  with float equality.
- **Why value_i equals value_noTV here.** TV(unit) ≈ 0, because the 2025 cohort's life ends at the horizon.
- **Per block (2025 / 2030 / 2035):**
  - efc/day: 0.9089 / 0.7830 / 0.8613;
  - SoH_end: 0.8853 / 0.7888 / 0.7000.

### Check 5: tests, preflight, resume, ceiling, disk

- **Tests: 33/33 PASS, with stub children** (`degr_ladder_tests.json`):

  | test | what it covers |
  |---|---|
  | L1 | real spec contents |
  | L2 | refusals |
  | L3 | freeze scans |
  | L4 | stub end-to-end at concurrency 2: both children overlap; the launch harness spec carries each entry's variant and label; manifest; no second launch on re-run |
  | L5 | kill of the process group while both children ran, then resume (killed launch moved aside, both records exit 0) |
  | L6 | drift → exit 2; ceiling → exit 6; spec without the field → exit 2 |
  | L7 | the command text |

- **Preflight: PASS** (`pilot_preflight.json`):
  - spec `5303388aeb57`;
  - no code drift;
  - harness refusals [];
  - memory pass;
  - lock acquired and released;
  - no launch dir created;
  - solves 0;
  - next block `[unit_no_ageing, unit_cycling_only]`;
  - predictions reported pending.
- **Ceiling and disk:** as above.

## Not confirmed

- **Real-run behaviour.** The stubs show that the driver runs the two variant entries concurrently and resumes them.
  They do not show the ADMM trajectories under the variants, or that the arms settle at K = 300.
- **2-way contention.** I did not measure it. The 3.09 h wall is the 5-way block projection.
- **Pre-run probe order.** The variant's pre-run probe read-back (`apply_model_variant`) runs before the S56
  settings are applied, so the probes see the case-file cohort formulation. The terminal captures on the corrected
  models were rehearsed only on built (unsolved) models.
- **TV row under the variants.** I did not examine it separately. The only coverage is the child hook's "TV
  read-back ok", which passed in every arm.
- **Work-dir and eval-dir names.** The names under `launches/launch_001/evals/` and P56A are inferred from the pilot
  path's convention; they will exist only after the run.
- **Dirty file at preflight.** The preflight passed while `p515_s56_manuscript_tables.py` (another Worker's) was
  modified. That file is not in the driver's clean list or in the wrapper's.
