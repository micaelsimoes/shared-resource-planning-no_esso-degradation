# P5.15 S56 D1d — degradation ladder at 2×: result (zero solves)

Worker, 2026-12-03. Order: TASKS.md D1d. The run itself was the author's launch 001 (D1c). Everything in this report was
read from its preserved artefacts under armed guards (`SolveProfileGuard(permitted=())`, verified at 0; `pickle.load` /
`loads` blocked, 0 calls).

**Objective convention, for every table below.** Values are € of total discounted cost at K = 300.

- gross = `gross_operational_cost`, settlement excluded.
- TV = the terminal value credit at K. It is in the objective (convention (i)).
- F = I + gross − TV.
- value_i = net(x0) − net(x), with net = gross − TV.
- value_noTV = gross(x0) − gross(x).
- margin = value_i − I = −(F_set(x) − F_set(x0)).

## Blocked on Planner

**None.** M held, and S1 and S2 held, so the D3 part 3 build may proceed under the order.

Two items for the Planner's reading. Neither stops the work:

1. **The evaluator was changed once (commit `c636748f`) before the result run.**
   - The first run (`degr_ladder_2x_eval_v1/`, 29/30) failed one check, and only for `no_ageing`.
   - That check compared the solved D with the cycling-law D reconstructed from the cohort's own throughput. The
     `no_ageing` arm's D row is `D == 0` by design (D1a check 1), so the arm could not pass it.
   - The fix scopes the clause per arm: for an ageing-off variant, D solved == 0 exactly in every block.
   - No value changed: the `table` and `rows` of v1 and v2 are JSON-identical.
   - v1 is kept and committed as a failed attempt. v2 (30/30) is the result.
2. **Q4 failed (recorded, non-stopping).** Cycling only ends 2035 at SoH 0.8290, below the predicted [0.84, 0.91].
   - The floor does not bind, as predicted.
   - No ageing has SoH = 1 in every block, as predicted. The on-failure escalation (no-ageing SoH ≠ 1) therefore does
     not apply.

## Changed

- **`c636748f`**: `p515_s56_degr_ladder_eval.py`. The per-arm scope of the ageing-columns D clause (item 1 above). No
  other edit.
- **`51a23c50`**: `p515_s56_degr_ladder_supplement.py` (new, zero solves). It produces the columns the evaluator does
  not compute:
  - k\* and the terminal-step-to-threshold ratio;
  - bar_K and S;
  - the exit view at k\*;
  - the failure records joined to their IPOPT solve records;
  - ESSO events;
  - resources;
  - re-hashes of the launch manifest and both child manifests;
  - the predictions scored against their `evaluated_as`.

  It reuses the driver's `read_eval_files`, `f_series`, `would_be_certification_cycle`, `bar_at`, `guards_exact`,
  `solve_profile_reconciliation`, `map_record` and `P.v_pair`.
- **Evidence commit (this commit).** Under the S56 selection rule (manifest
  `degr_ladder_2x_d1d_evidence_manifest_sha256.json`), it holds the run root, evaluator v1 (failed attempt) and v2,
  the supplement, their stdout/stderr logs, and this report. The manifest covers 3,916 files:

  | class | files | bytes |
  |---|---|---|
  | committed | 91 | 186,361,537 |
  | hash-recorded only | 3,825 | 5,405,104,163 |

  The hash-recorded-only files are `esso_capture/`, `planning_read/`, `results/`, the pkl files, the two
  `pf_entry_stride_s39_D.jsonl` (184.8 MB each), and the four P56A working dirs with their IPOPT logs.
  - The selection is the `ee9978ba` excluded parts and suffixes, plus the author's 50 MB limit as in `2562396f`. The
    P56A dirs are hash-recorded only, as in `ff54c172`.
  - The generator source is embedded in the manifest.
- **Configuration.** Spec `pilot_spec_5303388a.json` (sha256 `5303388a…`), unchanged. The predictions file's sha256,
  `c83a3a97…58dd`, equals `predictions_at_launch.json` (checked).

### Commands (attached, both streams captured)

```
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_degr_ladder_eval.py \
  --x0-dir data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1 \
  --arm baseline=data/SRP1/Results/P515S56/pilot_ev_v1/launches/launch_001/evals/fe40736832cfbdba_unit_i1 \
  --arm no_ageing=data/SRP1/Results/P515S56/degr_ladder_2x_v1/launches/launch_001/evals/2885372a6cee37ef_unit_no_ageing \
  --arm cycling_only=data/SRP1/Results/P515S56/degr_ladder_2x_v1/launches/launch_001/evals/3e0720b9bf8e1e2e_unit_cycling_only \
  --out data/SRP1/Results/P515S56/degr_ladder_2x_eval_v2 > ..._eval_v2_stdout.log 2> ..._eval_v2_stderr.log    # exit 0, 30/30
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_degr_ladder_supplement.py \
  --eval data/SRP1/Results/P515S56/degr_ladder_2x_eval_v2/degr_ladder_eval.json \
  --root data/SRP1/Results/P515S56/degr_ladder_2x_v1 \
  --predictions data/SRP1/Results/P515S56/degr_ladder_2x_v1_predictions.json \
  --p56a <the 4 P56A dirs p515s44_s56degr_ladder_2x_v1_l001_{2885372a6cee37ef,3e0720b9bf8e1e2e}_{run,precheck}> \
  --out data/SRP1/Results/P515S56/degr_ladder_2x_d1d_supplement_v1 > ..._stdout.log 2> ..._stderr.log           # exit 0, 25/25
```

Both stderr logs are 0 B.

| output | sha256 |
|---|---|
| `degr_ladder_2x_eval_v2/degr_ladder_eval.json` | `3c1688c8…0bb1` |
| `degr_ladder_2x_eval_v1/degr_ladder_eval.json` (failed attempt) | `709e373f…29a3` |
| `degr_ladder_2x_d1d_supplement_v1/degr_ladder_supplement.json` | `706f6830…76e2` |

## Found

### Instances (identity checked by the evaluator: eval key = the D1a composition, candidate key, variant)

| row | plan | eval key | record sha256 | ageing settings |
|---|---|---|---|---|
| x0 (reference) | x0 | `142a02890a1d630f` | `d135656e…` | no storage |
| baseline | n7_y2025_p0.25_e1 | `fe40736832cfbdba` | `6627f0e1…` | case file: C2 k = 35,851.36, φ_cal 0.985, soh_min 0.70 |
| cycling_only | n7_y2025_p0.25_e1 | `3e0720b9bf8e1e2e` | `d745049a…` | variant: ageing on, φ_cal 1.0 |
| no_ageing | n7_y2025_p0.25_e1 | `2885372a6cee37ef` | `34c9c2be…` | variant: ageing off (D ≡ 0, φ = 1) |

- The x0 and baseline records are the settled 2× pilot records (`pilot_ev_v1`, launch 1), reused.
- x0 is unchanged by the variants (D1a check 3).

### Values (convention above)

x0: gross 812,007,610.45, I 0, TV 0.

| arm | gross | TV | value_i | value_noTV | I | **margin** | V_pair | class vs x0 (R 10 k€, 3 k€ band) |
|---|---|---|---|---|---|---|---|---|
| baseline | 811,667,801.83 | −5.06e-36 | 339,808.62 | 339,808.62 | 317,957.01 | **+21,851.61** | 48.57 | improver (outside the band) |
| cycling_only | 811,621,291.24 | −2.47e-35 | 386,319.21 | 386,319.21 | 317,957.01 | **+68,362.20** | 71.80 | improver (outside the band) |
| no_ageing | 811,577,868.28 | +7.29e-39 | 429,742.17 | 429,742.17 | 317,957.01 | **+111,785.16** | 101.18 | improver (outside the band) |

- **Classification.** `P.classify_settled` gives "improver" in every row, and `within_3k_of_R` is False.
- **Margin cross-check.** margin = −ΔF_set in every row (relative 1e-9).
- **Baseline reproduction.** The baseline margin reproduces the D1a dry run and the 2× phase dF_set (−21,851.61).

### Ageing columns (old-table definitions, W157/W135; pv weights 1/1.02^(y−2025), checked bitwise against the instance)

| arm | EFC/day (pv) | AE (pv) | min SoH | floor binds | EFC/day per block 2025 / 2030 / 2035 | SoH_end per block 2025 / 2030 / 2035 |
|---|---|---|---|---|---|---|
| baseline | 0.8528 | 0.7975 | 0.70000 | 2035 | 0.9089 / 0.7830 / 0.8613 | 0.8853 / 0.7888 / 0.7000 |
| cycling_only | 1.2297 | 0.8863 | 0.82905 | never | 1.2542 / 1.2376 / 1.1910 | 0.9381 / 0.8809 / 0.8290 |
| no_ageing | 1.3497 | 1.0000 | 1.00000 | never | 1.3396 / 1.3458 / 1.3663 | 1.0000 / 1.0000 / 1.0000 |

How the ageing columns were checked:

- **Primary source.** `s56_cost_breakdown.json` per_cohort_throughput.
- **Old-source cross-check.** The old source (`ageing_trajectory_terminal`) agrees per block within 1e-9 in all three
  arms.
- **Sidecar cross-check.** min SoH equals the SoH-floor sidecar's minimum at K.
- **D rows.** D solved is 0 exactly in every no_ageing block. In the other two arms it equals the cycling-law D from
  the cohort's own throughput within 1e-9.

### Convergence and resolution (per run)

| run | k\* | terminal step | threshold | **step / threshold** | bar_K (last 10) | S (last 10) | exit view F(k\*) − F(300) |
|---|---|---|---|---|---|---|---|
| x0 | 120 | 12.33 | 81,200.76 | **1.52e-4** | 13.31 | 13.45 | +1,598.26 |
| baseline | 126 | 7.47 | 81,166.78 | **9.20e-5** | 12.86 | 17.32 | +2,517.08 |
| cycling_only | 123 | 6.68 | 81,162.13 | **8.23e-5** | 11.97 | 19.86 | +1,877.90 |
| no_ageing | 124 | 9.19 | 81,157.79 | **1.13e-4** | 15.65 | 29.05 | −498.58 |

- **Definitions.**
  - k\* is the would-be certification cycle (the stop is disabled), taken from 10 consecutive converged cycles.
  - The terminal step is row 300's `objective_change_abs`, and the threshold is row 300's `objective_tolerance`. The
    ratio equals `record.rule_ten` exactly.
- **Settled at 300.** Every run settled at K = cycles_run = 300 with gates passing.
- **Ratio to threshold.** Every terminal step is at ≤ 1.5e-4 of its threshold.

### Ladder differences (each pair's margins against the same x0)

| difference | Δmargin = F_set(B) − F_set(A) | V_pair(A, B) | \|Δ\| / V_pair | terminal-step sum | \|Δ\| / step sum | bar_K sum |
|---|---|---|---|---|---|---|
| cycling_only − baseline | **+46,510.59** | 65.05 | 715 | 14.15 | 3,287 | 24.83 |
| no_ageing − cycling_only | **+43,422.96** | 105.14 | 413 | 15.87 | 2,736 | 27.62 |
| no_ageing − baseline | **+89,933.55** | 94.43 | 952 | 16.66 | 5,400 | 28.51 |

- **Source of the differences.** Every difference here is a gross difference, because I and TV ≈ 0 are common.
- **Ordering.** gross(no_ageing) ≤ gross(cycling_only) ≤ gross(baseline), the relaxation order.
- **What the bars bound.** By the 2026-09-13 refinement, the bars bound stopping slack only. "Determinate at ≥ 400×
  the bar" licenses "not explained by stopping slack". It does not by itself license "a real difference in the limit".
  The terminal ratios above (≤ 1.5e-4) show that all four runs had settled.

### Failures and events

| run | network failures (recovered / unrecovered) | ESSO recovery events | local-solve failures | solve identity | IPOPT exits, all rounds |
|---|---|---|---|---|---|
| no_ageing | 0 / 0 | 0 | 0 | holds (15,351 = 15,351) | Optimal 14,383; Acceptable 65 |
| cycling_only | **3 / 0** (all tier 1) | 0 | 0 | holds (15,354 = 15,351 + 3 retries) | Optimal 14,386; Acceptable 62; MaxIter 3 |

**Cycling only: all three network failures were recovered.** The `network_failures_s39_D.jsonl` record's
`recovery_termination` field is null, but its `termination` is "recovered" and its `class` is `recovered_tier1`. The
recovery attempt in `network_ipopt_solve_records.jsonl`, and the EXIT line of its IPOPT log, show the outcome:

| cycle | agent / block | primary (warm) | recovery (cold) | recovery log EXIT |
|---|---|---|---|---|
| 20 | DSO7 case33_2 2035 Winter | 500 it, MaxIter | 56 it | Optimal Solution Found. |
| 25 | TSO case9 2035 Winter | 500 it, MaxIter | 32 it | **Solved To Acceptable Level.** |
| 42 | DSO7 case33_2 2030 Autumn | 500 it, MaxIter | 62 it | Optimal Solution Found. |

The TSO recovery ended at the acceptable level. Production classes it as recovered, and so does the harness's
`unrecovered` count. It is stated here rather than relabelled.

### Resources

| quantity | value |
|---|---|
| launch wall (launch record `wall_s`) | 8,476.49 s = **2.355 h** (11:38:18 → 13:59:37 UTC) |
| child wall | no_ageing 8,396.39 s; cycling_only 8,476.47 s |
| child peak RSS (`wait4` ru_maxrss) | no_ageing **2.79 GiB**; cycling_only **2.85 GiB** |
| disk written | root 0.765 GiB (du) + P56A run dirs 2.200 + 2.246 GiB (prechecks 0) = **5.21 GiB** (apparent 5.21 GiB) |

- The launch record stores each child's `exit_code` as the text `'0'`. The supplement converts it with `int()` before
  comparing.
- Launch stdout ends "pilot block 1/1 done", and launch stderr is 0 B.
- The launcher's own exit code 0 is the author's Terminal echo (TASKS D1c). No artefact records it.

### Predictions (file sha256 `c83a3a97…`, recorded before launch)

| id | statement (abridged) | evaluated_as | outcome | measured |
|---|---|---|---|---|
| **M** | both arms complete: exit 0, settled at 300, gates, solve identity, 0 unrecovered, 0 ESSO events | launcher exit; per arm cycles_run, gates, identity, unrecovered, ESSO events | **HELD** | Both records exit 0; launch stderr 0 B; launcher exit 0 per the author. Both arms: cycles_run 300; gates_pass True; every `guards_exact` flag True; identity holds; unrecovered 0; ESSO events 0. cycling_only had 3 recovered. |
| **S1** | margin(cycling_only) − margin(baseline) > −3,000 | difference of the two margins | **HELD** | +46,510.59 |
| **S2** | margin(no_ageing) − margin(cycling_only) > −3,000 | as S1 | **HELD** | +43,422.96 |
| Q1 | margin(cycling_only) ∈ [+30, +80] k€ (~+48) | evaluator margin | HELD | +68,362.20 |
| Q2 | margin(no_ageing) ∈ [+50, +115] k€ (~+77) | evaluator margin | HELD | +111,785.16 (3.2 k€ below the upper end) |
| Q3 | both > R + 3 k€ = 13,000 | margin > 13,000 | HELD | 68,362.20; 111,785.16 |
| Q4 | no ageing SoH = 1 every block; cycling only 2035 SoH ∈ [0.84, 0.91], floor not binding | min SoH; floor binds | **FAILED** (recorded) | no_ageing 1/1/1 ✓; cycling_only 2035 SoH **0.8290** ✗; floor never ✓ |
| Q5 | EFC/day(pv) ≥ 0.8228 both arms; AE no ageing = 1.0, cycling only ∈ [0.88, 0.96] | old-table definitions | HELD | EFC 1.3497 / 1.2297; AE 1.0000 / 0.8863 |
| Q6 | \|TV\| < 1 € both arms, so value_i = value_noTV | TV_K | HELD | 7.29e-39 / −2.47e-35; value_i = value_noTV exactly in both |
| Q7 | wall 2.3–3.1 h; RSS ≤ 3.5 GiB per child; disk 4.4–5.5 GiB | launch wall; ru_maxrss; du | HELD | 2.355 h; 2.79 / 2.85 GiB; 5.21 GiB |

The basis's point estimates sit below the measured gains:

- Q1 point estimate +48 k€, measured +68.4 k€.
- Q2 point estimate +77 k€, measured +111.8 k€.
- The ladder steps, cycling only − baseline +46.5 k€ and no ageing − cycling only +43.4 k€, are about twice the old
  1× pre-S56 steps quoted in the basis (+21.1 and +23.6 k€).

The old 1× table is a different instance (older model, 1× price). Its steps are quoted for the prediction's basis only;
this report does not compare the two.

## Not confirmed

- **Launcher exit code.** No artefact records the launcher's own exit code. The author's echo is the only source.
  Every artefact proxy is consistent with it: both child records exit 0, stderr is 0 B, and the stdout's last line is
  "block 1/1 done".
- **Why TV ≈ 0 in every arm.** The observed values are 1e-35 to 1e-39 €. I did not verify the mechanism in this task.
  The D1b basis attributes it to the remaining-life fraction being 0 at the horizon.
- **Mechanism of the larger-than-predicted ladder steps.** Not examined. Not verified.
- **Recovery-field capture.** The `recovery_termination` field is null in all three failure records. The recovery
  outcome was established from the solve records and the IPOPT logs, not from that field. Why the field is unpopulated
  was not examined.
- **x0 and baseline reuse.** Their walls and RSS (8,519 s and 9,100 s, 2.79 and 2.80 GiB) come from the 5-way pilot
  launch, not from this launch.
