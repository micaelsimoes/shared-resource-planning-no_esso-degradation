# P5.15 S56 run 3: SP n7_y2025_p0.25_e1 evaluation, the two within-SP results, and the three-run SP table (zero solves)

Worker report, 2026-12-03. No solve was run. The author ran the SP entry n7_y2025_p0.25_e1 (the reference unit; spec
`754cf849`, ceiling 30 h) from the pinned clone; it ended 2026-12-03T03:37:00Z, exit 0. This order copied its evidence
into the main checkout, ran the committed SP evaluator on it unchanged, scored the predictions M1–M7, computed
ΔF_SP(n7 − x0) and ΔF_SP(n7 − n5_y2030_p1_e4) with their resolution and decomposition, and built the three-run SP
table and the SP vs EV ΔF table.

**Objective convention for every table in this report:** EUR of total discounted cost. gross = production
`gross_operational_cost`, settlement-excluded in full on the coupled arm; F = I + gross(K) − TV(K), K = 300; net =
gross − TV. Every Δ is B − A as written (plan minus reference).

## Blocked on Planner

1. **M2 FAILED on its second part (a "must hold" prediction; no fallback named).**
   - I(x) = 317,957.0085035586 € holds bitwise (float equality).
   - **TV(K) > 0 fails: TV(300) = −1.03e-35 €**, a numerical zero.
   - The EV record the prediction cites as its basis has the same: EV unit_i1 TV = −5.06e-36 €.
   - Observation, not a diagnosis: the n7 cohort's cumulative SoH in the 2035 block is 0.699999990 in SP
     (0.699999990 in EV). That is the 0.70 soh_min of the current case file (TASKS, Advisor design review). Its EFC/day
     is 0.895 / 0.787 / 0.871 in 2025 / 2030 / 2035. n5 (installed 2030) ends at SoH 0.765 and has TV 44,428.71 €.
   - I did not open the production salvage formula, so "TV = 0 because SoH is at the floor" is not verified.
   - No queued run and no result depends on TV(n7) > 0. ΔTV(n7 − x0) = 0 in both models.
   - **Ruling requested:** record M2 as FAILED (basis error: the cited EV record already had TV ≈ 0), with no defect?
2. **ΔF_SP(n7 − x0) = −10,027.43 € is only 27.43 € beyond R.**
   - The rule as ruled for n5 ("class on the computable terms": |ΔF| ≥ R and S sum ≤ R/4) gives **improver**:
     - |ΔF| = 10,027.43 ≥ 10,000;
     - S(n7) + S(x0) = 100.11 ≤ 2,500.
   - **Expert ruling 3** (reporting rule): comparisons within ≈ 3 k€ of R are unresolved. |ΔF| − R = 27.43 is inside
     that band, so in the text it is **unresolved**.
   - **The class depends on the cycle that is read.** Over k = 220–300 (from max k\*), per-cycle ΔF(k) runs from
     −10,044.21 to −8,261.30.
     - |ΔF(k)| < R on **77 of 81** cycles.
     - Only cycles 295, 296, 298 and 300 reach −R.
     - At the exit views, ΔF = −8,283.38.
   - **The sign is negative on every cycle 220–300.**
   - **Ruling requested:** the reporting form for this pair. M4 did not predict a sign, so nothing fails.
3. **No margin or sign prediction failed.** M3 (n7 worse than n5 by more than R) held, with a margin of 142,952.19 €.
   M5 held: k\* = 220, with no lapse.
4. **Correction to the run summary in the order.** "Solve identity base 15,351/15,351" is the base count.
   - Observed solves were **15,356** = 15,351 + 5 credited retries, and the harness identity holds.
   - There were 5 recovered network failures, all at DSO7, all tier 1, at cycles 14–21. There were 0 unrecovered.
   - As on n5, the launcher's non-gating probe checks `no_local_solve_failure` and `solve_count_exact` read False.
     `record_ok` is True.
5. **Information, no ruling needed unless the Planner wants one.**
   - In the tail (compl_inf_tol 1e-6), **61 primary DSO7 solves ended "Solved To Acceptable Level"**:
     - 34 in 2035 Autumn and 27 in 2035 Spring;
     - over cycles 212–300, including 297, 299 (×2) and 300.
   - Production treats these as successes. n5 and x0 had none in their tails at primary.
   - n7's last four steps alternate in sign: +36.8, −78.0, +73.4, −61.4 €.
   - The evaluator's restated settled checks all hold; S = 87.68 €.

## Changed

| commit | content |
|---|---|
| `070a4726` | `p515_s56_sp_n7_compare.py`: a zero-solve comparison of the three SP runs. It scores M1–M7 and computes the two ΔF with resolution, class and decomposition, the convergence events, the three-run table and the SP vs EV table. Formulas are in its docstring. Guarded by `SolveProfileGuard(permitted=())`; pickle blocked; write-once `--out`. Its helpers are carried over from `p515_s56_sp_n5_compare.py` (97e2b3c7) with the same formulas. |
| this commit | the n7 run evidence (copied from the clone); the evaluation `sp2x_v1/eval_n7_y2025_p0.25_e1/`; the comparison `sp2x_v1/compare_n7_three_run/`; their logs; this report; manifest `data/SRP1/Results/P515S56/sp2x_n7_run_v2_manifest_sha256.json` |

**Evidence copied** from the clone `/Users/micaelsimoes/Projects/s56_sp_clone_6b73641b` (HEAD `6b73641b`) into the main
`data/SRP1/Results/P515S56/sp2x_v1/`, at the same relative paths:
- `campaign_s56sp2x_v2_n7_y2025_p0_25_e1/`;
- `s56sp2x_v2_n7_y2025_p0_25_e1_{launcher.json, live_per_cycle.jsonl, samples.jsonl, launcher_pid.txt}`;
- `run_n7_y2025_p0.25_e1_launch_{stdout,stderr}.log`.

The campaign id uses the underscore form `p0_25`. The run logs use the dotted form, as the clone wrote them.

How the copy was made and checked:
- 1,000 files, 208,000,729 B.
- Before copying, all 1,000 targets and the campaign root were checked to be absent: 0 existed.
- The copy used `cp -n -p` per file, followed by `cmp` on every file (0 differ) and `diff -rq`.
- `diff -rq` shows only the five files over 50 MB and the empty `planning_read/Results/Logs` tree, the same pattern as
  x0 and n5.

**Kept in the clone, hash-recorded** in `sp2x_v1/eval_n7_y2025_p0.25_e1/clone_only_inventory.json` (961 files,
3,535,297,196 B; written by the evaluator):
- the five eval-dir files over 50 MB:
  - `s56_cycle_capture.jsonl`, 345,668,414 B, `3d322530…` (checked independently with `shasum -a 256`);
  - `interface_duals_per_cycle.jsonl`, 345,997,375 B, `057966d7…`;
  - `pf_entry_stride_s39_D.jsonl`, 184,955,679 B, `b0f67bb1…`;
  - `results/SRP1_distributed_terminal.xlsx`, 111,488,445 B, `e218d5d9…`;
  - `results/FrozenSMOPF/matched_success_DSO_node7_case33_2_2025_Autumn_cycle7.pkl`, 67,181,559 B, `fe53c064…`;
- the 956 IPOPT logs under
  `data/SRP1/Results/P56A/evals/p515s44_s56sp2x_v2_n7_y2025_p0_25_e1_8b2ac9681cd3d207_run/logs` (2,480,005,724 B).

The manifest rule is unchanged from 7b-3: `.pkl`, `.xlsx`, `/results/`, `/planning_read/`, `/esso_capture/` and
anything over 50 MB are hash-recorded and not committed. No new preflight was run for this order. The n7 preflight
record was committed with run 2.

**The evaluator ran unchanged** (`p515_s56_sp_eval.py`, `f0a01f40`; no evaluator fix was needed). Command, from the
main checkout:

`p515_s56_sp_eval.py --main-dir data/SRP1/Results/P515S56/sp2x_v1 --campaign-id s56sp2x_v2_n7_y2025_p0_25_e1 --fallback-dir <clone>/data/SRP1/Results/P515S56/sp2x_v1 --disk-root <clone> --out data/SRP1/Results/P515S56/sp2x_v1/eval_n7_y2025_p0.25_e1`

- `--campaign-id` must be the underscore form, because it names the launcher files.
- `--out` takes any new path. I used the dotted form, as the order wrote it.
- Both streams went to `eval_n7_y2025_p0.25_e1_{stdout,stderr}.log`.
- Result: exit 0, **checks 19/19**, stderr 0 B, `sp_eval.json` sha256 `4797b75c…`.
- `--predictions` and `--repricing` were not passed, for the reasons given in the n5 report: the P1–P8 schema, and
  x0-only phases.

**The comparison** was run as:

`p515_s56_sp_n7_compare.py --out data/SRP1/Results/P515S56/sp2x_v1/compare_n7_three_run`

Result: exit 0, **checks 20/20**, stderr 0 B, `sp_compare.json` sha256 `7f4bdc87…`, git_head `070a4726`. A dry run into
the scratchpad beforehand, against the uncommitted script, gave an identical payload apart from the timestamps and
git_head. The script sha256 was equal.

**Instance** (n7):
- frozen spec `frozen_sp2x_spec_v2_754cf849.json`; campaign `s56sp2x_v2_n7_y2025_p0_25_e1` (campaign spec `aea07163`);
- eval key `8b2ac9681cd3d207…`, candidate key `0998d02182570fc0…`;
- plan: node 7, cohort 2025, 0.25 MVA / 1.0 MWh, nothing else (checked); I = 317,957.0085035586 €;
- launcher git_head `6b73641b`.

The x0 instance is as in 7b-3 (eval key `b2e0028cc638bb44…`) and n5 as in run 2 (`14a5eaa4967780c4…`).

**No launcher, spec, harness, production or evaluator edit was made.**

## Found

### 1. Predictions M1–M7

Source: `sp2x_v2_predictions_n7_v1.json` (sha256 `2443b8b2…`, recorded by the Planner before the launch). Scored in
`compare_n7_three_run/sp_compare.json` → `predictions_scored`.

| id | role | prediction | measured | outcome |
|---|---|---|---|---|
| M1 | must hold | gross = generation + flexibility + detector exactly; F = I + gross − TV exactly | gross − components = 3.6e-7 € (tolerance 5.7e-6); \|total − (I + gross − TV)\| = **0.0** | **HELD** |
| M2 | must hold | I = 317,957.0085035586 bitwise; TV(K) > 0 | I equal (float equality); **TV = −1.03e-35 €** (EV unit_i1: −5.06e-36) | **FAILED** (TV part; Blocked 1) |
| **M3** | sign/margin on a reported ranking | ΔF_SP(n7 − n5) > +R = 10,000 € | **+152,952.19 €** (margin 142,952.19; EV +160,552.50) | **HELD** |
| M4 | reported | sign of ΔF_SP(n7 − x0) not predicted | **−10,027.43 €**; \|ΔF\| − R = 27.43, inside the Expert band (Blocked 2) | REPORTED |
| M5 | certification-status (fallback: uncertified form) | certifies by 300 | k\* = **220**; production certified, consecutive 90 at 300; would certify on each of 291–300; no streak reset | **HELD** |
| M6 | resource projection | wall 19.2–20.7 h; RSS ≤ 16.5 GiB; disk 3.1–3.6 GiB | **19.73 h**; **15.59 GiB**; **3.48 GiB** | **HELD** (all 3 parts) |
| M7 | unrecovered = must hold | 0 unrecovered; recovered failures and ESSO events reported | 0 unrecovered; 5 recovered (all tier 1, all DSO7); 0 ESSO recovery events; 0 local-solve failures | **HELD** |

**No margin or sign prediction failed.** One must-hold prediction (M2) failed on its TV part.

### 2. Run identity and record

The run exited 0 with `record_ok` True:
- launched 2026-12-02T07:52:49Z and ended 2026-12-03T03:37:00Z, against a ceiling of 30 h;
- status certified, 300 cycles;
- **solves: base 15,351, observed 15,356 = base + 5 credited retries.** The harness identity holds; the recovered-only
  identity holds too.
- 0 fires, 0 signals, guards 0, stderr 0 B;
- the prefix gate is not applicable to this entry (`prefix_gate_post_run` None, as on n5; the spec gates x0 only);
- per-scenario coupling active on every cycle, with AA forced off; all readbacks True (flex ×2, κ/TV, staged plan,
  cohort mode, slack penalty).

**Network failures: 5, all recovered at tier 1, all with primary termination maxIterations, all at DSO7. Every one
falls before the first converged cycle (211).**

| agent | year / day | cycle |
|---|---|---|
| DSO7 | 2035 Summer | 14 |
| DSO7 | 2030 Autumn | 15 |
| DSO7 | 2025 Spring | 17 |
| DSO7 | 2025 Winter | 17 |
| DSO7 | 2025 Autumn | 21 |

IPOPT exits over the 14,453 network solve records:

| attempt | Optimal | Solved To Acceptable Level | Maximum Number of Iterations Exceeded |
|---|---|---|---|
| primary | 14,369 | **74** | 5 |
| recovery | 5 | — | — |

**Where the 74 primary "acceptable" exits are:**

| location | compl_inf_tol in force | count | rounds |
|---|---|---|---|
| initialisation round (TSO 3, DSO7 7) | 5e-4 / 1e-4 | 10 | 0 |
| DSO7 2025 Spring, 2035 Autumn (pre-tail) | 1e-4 | 2 | 1, 2 |
| DSO7 2035 Spring (pre-tail) | 1e-4 | 1 | 80 |
| **DSO7 2035 Autumn (tail)** | **1e-6** | **34** | 217 … 300 |
| **DSO7 2035 Spring (tail)** | **1e-6** | **27** | 212 … 299 |

The full round lists are in `sp_compare.json` → `convergence` → `ipopt_non_optimal_located`. For comparison:
- n5's acceptable exits were 7 primary (all in initialisation) and 8 at recovery;
- x0 had no non-Optimal exit of any kind.

There were 0 ESSO recovery events and 0 local-solve failures.

### 3. Certification, tail and settling (n7)

| quantity | n7 | n5 (run 2) | x0 (7b-3) |
|---|---|---|---|
| first converged cycle | 211 | 179 | 200 |
| **k\*** | **220** | 188 | 209 |
| tail engaged | from **212**, contiguous to 300 (89 cycles) | from 180; off 285–286 | from 201, contiguous |
| lapses after convergence (cycle_convergence False) | **none** | 284, 285 | none |
| consecutive at 300 | 90 | 15 | 101 |
| would certify on each of 291–300 | **yes** | no | yes |
| settled checks (map_record definitions) | all six True, so **settled** | settled | settled |
| tail depth at K | 1e-6 on all four networks; every record at 1e-6 from 212 | 1e-6 | 1e-6 |
| IPOPT floor status, last 10 cycles | above 244, at 236 | above 320, at 160 | above 460, at 20 |

**Trajectory of n7 around certification** (EUR):

| cycle | F | \|step\| | consecutive | Boyd max |
|---|---|---|---|---|
| 200 | 808,187,161.03 | 20.43 | 0 | 1.230 |
| 211 | 808,185,564.47 | 129.44 | 1 | 0.936 |
| 212 (tail engages) | 808,180,001.44 | **5,563.02** | 2 | 0.902 |
| 220 = k\* | 808,178,380.63 | 35.65 | 10 | 0.880 |
| 250 | 808,177,827.15 | 35.81 | 40 | 0.334 |
| 296 | 808,177,370.05 | 8.13 | 86 | 0.333 |
| 297 | 808,177,406.82 | 36.77 (up) | 87 | 0.333 |
| 298 | 808,177,328.78 | 78.04 (down) | 88 | 0.333 |
| 299 | 808,177,402.20 | 73.42 (up) | 89 | 0.333 |
| 300 | 808,177,340.80 | 61.40 (down) | 90 | 0.333 |

### 4. Terminal values (n7)

| quantity | value (EUR) |
|---|---|
| **F(300) = I + gross − TV** | **808,177,340.80** (I 317,957.01, gross 807,859,383.79, TV −1.03e-35) |
| net = gross − TV | 807,859,383.79 |
| identity \|total − (I + gross − TV)\| | 0.0 exactly; gross = row, record, launcher and capture sum |
| capture sum = gross, every cycle 1–300 | within `identity_tolerance` (2.4e-7 at K) |
| **S over 291–300** | **87.68** |
| bar_K (max step over 291–300) | 78.04 (triangle bound 78.04) |
| **terminal step** \|F(300) − F(299)\| | **61.40** |
| threshold | 80,785.94 |
| **terminal-step-to-threshold ratio** | **7.60e-4** (n5 5.65e-4; x0 2.16e-5) |
| exit view at k\* = 220 | F 808,178,380.63, bar 5,563.02 (the tail-engagement step at 212); F(k\*) − F(300) = +1,039.83 |
| Boyd at 300 | V 0.0062 / 0.0598; **PF 0.3330** (max) / 0.0804; ESS 0.0101 / 0.2011; all pass; ρ frozen (ρ_ESS 0.256) |
| leak detector | 0 MWh, 0 € |
| settlement deviation TSO / settlement total (not in gross) | 6,526,373.30 / −3,287.06 |

### 5. THE RESULTS: ΔF_SP and their resolution

| quantity | value (EUR; convention above) |
|---|---|
| F_SP(x0) (7b-3) | 808,187,368.23 |
| F_SP(n5_y2030_p1_e4) (run 2) | 808,024,388.61 |
| F_SP(n7_y2025_p0.25_e1) | 808,177,340.80 |
| **ΔF_SP(n7 − x0)** | **−10,027.43** |
| ΔF_EV(n7 − x0) (settled, 2×; beside) | −21,851.61 |
| **ΔF_SP(n7 − n5)** | **+152,952.19** |
| ΔF_EV(n7 − n5) (beside) | +160,552.50 |

Closure: (n7 − x0) − (n5 − x0) = (n7 − n5) holds to identity tolerance. ΔF_SP(n5 − x0) reproduces run 2's −162,979.62
exactly.

**Resolution:**

| measure | x0 | n5 | n7 | n7 − x0: sum, \|ΔF\|/sum | n7 − n5: sum, \|ΔF\|/sum |
|---|---|---|---|---|---|
| terminal step | 1.75 | 45.56 | 61.40 | 63.15, 159 | 106.96, 1,430 |
| bar_K (stopping slack) | 5.34 | 424.86 | 78.04 | 83.38, 120 | 502.89, 304 |
| S over the last 10 | 12.42 | 1,893.41 | 87.68 | 100.11, 100 | 1,981.10, 77.2 |
| exit-view bar at k\* | 7,167.19 | 6,912.62 | 5,563.02 | 12,730.22, 0.79 | 12,475.64, 12.3 |

**Path divergence** (rule-ten refinement: the bars bound stopping slack only).

Per-cycle ΔF(k) over k = 220–300 (from max k\*):

| pair | min (cycle) | max (cycle) | range | cycles with \|ΔF(k)\| ≥ R | last-10 range | ΔF(100) / ΔF(150) / ΔF(200) | ΔF at exit views |
|---|---|---|---|---|---|---|---|
| **n7 − x0** | −10,044.21 (298) | −8,261.30 (229) | **1,782.91** | **4 of 81** (295, 296, 298, 300) | 86.26 | −14,491.20 / −14,382.06 / −7,459.74 | −8,283.38 |
| **n7 − n5** | +144,030.66 (284) | +154,572.76 (287) | **10,542.10** | 81 of 81 | 1,833.59 | +147,479.65 / +147,623.26 / +156,119.86 | +147,443.72 |

The n7 − n5 range comes from n5's cycle-284 lapse (run 2).

Least-squares slope of F, in €/cycle:

| window | x0 | n5 | n7 |
|---|---|---|---|
| 200–300 | −8.2 | −54.1 | −68.7 |
| 251–300 | −0.1 | −41.9 | **−10.3** |
| k\*–300 | +1.7 (209–) | −54.9 (188–) | −20.5 (220–) |
| 289–300 | −0.4 | −219.8 | −6.4 |

- F(300) − F(200) is −7,252.54 for x0, −6,652.56 for n5 and −9,820.23 for n7.
- n7 was still descending at about 10 €/cycle over 251–300, while x0 was flat. ΔF_SP(n7 − x0) has therefore been
  drifting more negative over the tail.
- I did not extrapolate: no fit was validated on held-out cycles.
- Between cycles 200 and 220, ΔF(n7 − x0) swings between −7,459.74 (cycle 200), −495.74 (201), −6,769.43 (212) and
  −9,244.14 (220). The swings come from each run's tail-engagement step: x0 at cycle 201 (7,167 €) and n7 at 212
  (5,563 €). The per-cycle window starts at max k\* = 220, after both.

**Error bar.** There is no SP replicate. e_EV = 17,494 € (EV, AA on) does not transfer to SP (AA off), and it is not
applied. The two ΔF_SP − ΔF_EV differences in §7 are given no resolution.

**Class at R** (R = 10,000 €; plan §3 rule on the terms computable on SP, as ruled for n5; Expert ruling 3 beside):

| test | n7 − x0 | n7 − n5 |
|---|---|---|
| \|ΔF\| ≥ R | 10,027.43: yes, by **27.43** | 152,952.19: yes |
| S_A + S_B ≤ R/4 = 2,500 | 100.11 (margin 2,399.89) | 1,981.10 (margin 518.90) |
| PR, G, A, gates | not computable on the SP path | not computable |
| **class on the computable terms** | **improver** | **worse** (n7 worse than n5) |
| Expert ruling 3: within ≈ 3 k€ of R is unresolved | **inside the band** (27.43 ≤ 3,000), so **unresolved in the text** | outside the band (142,952.19) |
| per-cycle \|ΔF(k)\| ≥ R over 220–300 | 4 of 81 cycles | 81 of 81 |

**Reading (observations):**
- **n7 − n5.** The sign and the class are far beyond every bar, S and per-cycle range: 142.95 k€ beyond R, against a
  largest measure of 10.5 k€. That licenses only "not explained by stopping slack or by the observed path divergence".
- **n7 − x0.** The sign is negative on every cycle 220–300. Whether |ΔF| reaches R is decided by the cycle read: the
  per-cycle range (1.78 k€) is 65 × the margin to R.

### 6. Decomposition

Objective convention as above. Components come from `component_levels_terminal.json` → `totals_weighted`. The
recombination ΔI + Δgross − ΔTV = ΔF is checked on every pair in SP and in EV.

**n7 − x0:**

| term | SP Δ | EV Δ (beside) | SP Δ − EV Δ |
|---|---|---|---|
| ΔI | +317,957.01 | +317,957.01 | 0.00 |
| Δ generation_cost (TSO) | −135,140.76 | −110,262.37 | −24,878.38 |
| Δ flexibility_cost_internal (DSO) | −192,822.88 | −229,526.34 | +36,703.47 |
| Δ detector_penalty_total | −20.81 | −19.90 | −0.91 |
| **Δgross** | **−327,984.44** | −339,808.62 | +11,824.17 |
| ΔTV (credit; enters F with −) | −1.03e-35 (≈ 0) | −5.06e-36 (≈ 0) | ≈ 0 |
| **ΔF** | **−10,027.43** | **−21,851.61** | **+11,824.17** |
| Δ `interface_settlement_deviation_tso` (not in gross) | −9,201.89 (6,535,575.20 → 6,526,373.30) | 0.00 | — |
| Δ `interface_settlement_total` (not in gross) | −318.94 | +14.39 | — |

**n7 − n5:**

| term | SP Δ | EV Δ (beside) | SP Δ − EV Δ |
|---|---|---|---|
| ΔI | −626,715.08 | −626,715.08 | 0.00 |
| Δ generation_cost (TSO) | +145,493.12 | +120,364.87 | +25,128.24 |
| Δ flexibility_cost_internal (DSO) | +589,744.87 | +615,838.52 | −26,093.64 |
| Δ detector_penalty_total | +0.56 | −7.30 | +7.86 |
| **Δgross** | **+735,238.55** | +736,196.09 | −957.53 |
| ΔTV (credit; enters F with −) | −44,428.71 | −51,071.49 | +6,642.78 |
| **ΔF** | **+152,952.19** | **+160,552.50** | **−7,600.31** |
| Δ `interface_settlement_deviation_tso` (not in gross) | +32,133.51 | 0.00 | — |
| Δ `interface_settlement_total` (not in gross) | +2,257.82 | −67.22 | — |

**Δ flexibility, active down, per DSO** (SP / EV):

| DSO | n7 − x0 | n7 − n5 |
|---|---|---|
| 5 | −57,994.68 / −66,044.49 | +264,707.74 / +256,736.45 |
| 7 | −63,658.78 / −76,280.40 | +133,787.85 / +141,525.13 |
| 9 | −71,169.20 / −87,201.46 | +191,245.44 / +217,576.93 |

**Δgross by year and network, n7 − x0** (Σ over blocks of weighted generation + flexibility_internal + detector):

| year | TSO | DSO5 | DSO7 | DSO9 | year total SP | year total EV (beside) |
|---|---|---|---|---|---|---|
| 2025 | −70,164.70 | −9,560.84 | −7,420.47 | −13,830.39 | −100,976.40 | −102,844.17 |
| 2030 | −38,320.61 | −23,564.12 | −25,308.84 | −25,391.23 | −112,584.79 | −119,444.82 |
| 2035 | −26,665.85 | −24,869.72 | −30,940.10 | −31,947.59 | −114,423.25 | −117,519.62 |

**Δgross by year, n7 − n5:** SP 2025 −100,935.17, 2030 +423,811.98, 2035 +412,361.75. EV beside: −102,852.96,
+434,031.69, +405,017.36. The per-network split is in `sp_compare.json`.

**Reading (observations, not causes):**
- **n7 − x0.** Under SP the unit saves 11.8 k€ less gross than under EV. Within that, SP saves 24.9 k€ more generation
  cost and 36.7 k€ less flexibility cost.
  - The flexibility shortfall is spread over all three DSOs: +8.0 k€ at DSO5, +12.6 k€ at DSO7, +16.0 k€ at DSO9.
  - By year, the gross shortfall (SP Δ − EV Δ) is +1.9 k€ in 2025, +6.9 k€ in 2030 and +3.1 k€ in 2035.
  - TV is zero in both models, so the whole SP–EV shift sits in gross.
- **n7 − n5.** The SP shift (−7.6 k€) is −6.6 k€ from TV plus −1.0 k€ from gross.
  - The TV part arises because n5's salvage credit is 6.6 k€ smaller in SP, which narrows n7 − n5.
  - Inside gross, +25.1 k€ of generation offsets −26.1 k€ of flexibility.
- The price–exchange covariance term (−`interface_settlement_deviation_tso`) rises by 9.2 k€ with n7 and by 41.3 k€
  with n5, relative to x0. It is not part of gross.

### 7. Three-run SP table and SP vs EV ΔF table

Machine-readable: `compare_n7_three_run/sp_compare.json` → `three_run_table`, `sp_vs_ev_dF_table`. Objective convention
as above.

| quantity | x0 | n5_y2030_p1_e4 | n7_y2025_p0.25_e1 |
|---|---|---|---|
| **F = I + gross − TV** | **808,187,368.23** | **808,024,388.61** | **808,177,340.80** |
| I | 0.00 | 944,672.09 | 317,957.01 |
| gross | 808,187,368.23 | 807,124,145.24 | 807,859,383.79 |
| TV | 0.00 | 44,428.71 | −1.03e-35 (≈ 0) |
| net = gross − TV | 808,187,368.23 | 807,079,716.52 | 807,859,383.79 |
| k\* | 209 | 188 | 220 |
| would certify on each of 291–300 | yes | **no** (lapse at 284) | yes |
| terminal step (ratio to threshold) | 1.75 (2.16e-5) | 45.56 (5.65e-4) | 61.40 (7.60e-4) |
| bar_K | 5.34 | 424.86 | 78.04 |
| S over 291–300 | 12.42 | 1,893.41 | 87.68 |
| exit view F(k\*), bar | 808,186,664.01, 7,167.19 | 808,030,936.91, 6,912.62 | 808,178,380.63, 5,563.02 |
| lapses after convergence | none | 284, 285 | none |
| recovered / unrecovered network failures | 0 / 0 | 48 / 0 | 5 / 0 |
| ESSO recovery events | 0 | 0 | 0 |
| child wall | 18.00 h | 19.22 h | **19.73 h** |
| mean cycle wall 2–300 | 212.0 s | 226.8 s | 232.7 s |
| peak tree RSS | 15.88 GiB | 15.60 GiB | **15.59 GiB** |
| disk (eval dir + IPOPT logs) | 2.93 GiB | 3.32 GiB | **3.48 GiB** |
| IPOPT iterations, cycles 1–300 | 578,933 | 691,092 | 724,605 |

**SP vs EV ΔF** (settled, 2×; the SP and EV levels are never differenced; only the within-model differences are set side by side):

| pair | ΔF_SP | ΔF_EV | ΔF_SP − ΔF_EV |
|---|---|---|---|
| n5_y2030_p1_e4 − x0 | −162,979.62 | −182,404.11 | +19,424.49 |
| n7_y2025_p0.25_e1 − x0 | −10,027.43 | −21,851.61 | +11,824.17 |
| n7_y2025_p0.25_e1 − n5_y2030_p1_e4 | +152,952.19 | +160,552.50 | −7,600.31 |

The ranking x0 > n7 > n5 by F (n5 lowest) is the same in SP and EV. The ΔF_SP − ΔF_EV column has no determined
resolution: there is no SP replicate, and e_EV does not transfer.

### 8. Walls, memory, IPOPT, disk (n7)

| quantity | n7 |
|---|---|
| child wall | 71,041.5 s (19.73 h) |
| build / init / cycle 1 | 130.4 / 176.8 / 454.6 s |
| mean cycle wall 2–300 (median) | 232.7 s (229.9) |
| mean 1–50 / 251–300 | 250.3 / 235.0 s |
| mean tail-active / pre-tail | 233.7 / 232.3 s |
| terminal phase / other | 591.4 / 101.0 s |
| peak tree RSS | 15.59 GiB (cycle 185; ≥ 98 % first at 128); growth after 50 +0.56 GiB |
| max in-cycle tree RSS per 25-cycle window | 15.03 (1–25) … 15.59 (176–200), 14.99 (201–225) … 15.40 (276–300) |
| terminal-phase / build / init tree peak | 15.19 / 1.63 / 8.22 GiB |
| swap used max; min free + inactive | 0.24 MB; 12.04 GiB |
| IPOPT per cycle: init / c1–3 / mean 2–50 / 51–211 / 212–300 / c300 | 2,040 / 4,770, 3,379, 2,985 / 2,694 / 2,307 / 2,432 / 2,565 |
| eval dir / IPOPT log dir | 1.168 GiB (996 files) / 2.310 GiB (956 files) |
| free disk before launch / now (evaluator, 07:36Z) | 32.71 / 30.12 GiB |

## Not confirmed

- **Why TV(n7) = 0.**
  - I looked at `s56_cost_breakdown.json` → `per_cohort_throughput` and `salvage_objective_kappa`, in SP and in EV.
  - I did not read the production salvage formula, so the link to SoH reaching 0.70 is an observation only.
- **What causes the 61 tail "Solved To Acceptable Level" exits at DSO7 2035 Spring/Autumn**, and whether they drive the
  alternating last four steps of n7. Only the solve records and the per-cycle trajectory were read. This order has zero
  solves and no diagnosis scope.
- **Where F_n7 settles.**
  - n7 was still descending at about 10 €/cycle over 251–300. ΔF_SP(n7 − x0) moved from −7,460 at cycle 200 to
    −10,027 at 300, having been −14,491 at cycle 100.
  - No fit was made. The per-cycle range over 220–300 (1.78 k€) is the only measure of path divergence available for
    this pair, and there is no SP replicate.
- **The resolution of ΔF_SP − ΔF_EV** (+11.8 k€ for n7 − x0, −7.6 k€ for n7 − n5). e_EV does not transfer, and no
  SP-calibrated error exists.
- **The complete plan §3 class** for either pair. PR, G, A and the gates are not computed on the SP path, as for n5.
- **The comparison script has no separate test suite.** Its 20 internal checks are:
  - the three evaluator outputs all-ok;
  - the same cap and spec;
  - the n7 staged plan;
  - breakdown F equals the evaluator F;
  - the recombination identity on all six (pair, model) cases;
  - the EV ΔF reproducing −182,404.11 and −21,851.61 to the cent;
  - SP n5 − x0 equal to run 2;
  - pair closure;
  - the guard and pickle checks.
- **Scope of the "kept in the clone" listing:** the n7 eval dir and its IPOPT log dir. The clone's
  `preflight/*/scratch_freeze/` is not copied and not inventoried.
