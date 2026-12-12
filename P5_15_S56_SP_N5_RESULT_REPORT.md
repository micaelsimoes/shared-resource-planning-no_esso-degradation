# P5.15 S56 run 2: SP n5_y2030_p1_e4 evaluation, the within-SP result, and re-pricing of run 3 (zero solves)

Worker report, 2026-12-02. No solve was run. The author ran the SP entry n5_y2030_p1_e4 (spec `754cf849`, ceiling
30 h) from the pinned clone; it ended 2026-12-02T05:28:32Z, exit 0. This order copied its evidence into the main
checkout, ran the committed SP evaluator on it unchanged, scored the predictions N1–N8, computed the within-SP result
ΔF_SP = F_SP(n5) − F_SP(x0) with its resolution and decomposition, re-priced run 3 (n7_y2025_p0.25_e1) and ran the
read-only n7 preflight.

**Objective convention for every table in this report:** EUR of total discounted cost. gross = production
`gross_operational_cost`, settlement-excluded in full on the coupled arm; F = I + gross(K) − TV(K), K = 300; net =
gross − TV.

## Blocked on Planner

No prediction failed, so no stop condition is met. Four readings need the Planner:

1. **n5 had a convergence lapse at cycle 284; its last 10 cycles do not all satisfy the certification count.**
   - At cycle 284 the TSO 2035 Autumn solve hit maxIterations (500). It was recovered at tier 1, ending
     "Solved To Acceptable Level". cycle_convergence was False at 284 and 285 (Boyd max 1.745, then 2.442).
   - The streak reset at 284, and the tail tolerance disengaged for cycles 285–286 (compl_inf_tol 5e-4). It
     re-engaged at 287.
   - As a result, consecutive_converged_cycles is 6–9 on cycles 291–294. "Would certify on each of 291–300" is
     therefore **False** (x0: True).
   - Production still recorded certified, with consecutive 15 at cycle 300. k\* = 188.
   - The evaluator's restated settled checks all hold, so the status reads **settled**. That check requires
     cycle_convergence on each of the last 10 cycles, not the count.
   - S over 291–300 is 1,893.41 € (x0: 12.42 €). This is the post-lapse recovery: the steps fall 425 → 46 €.
   - **Reading requested:** report F_n5(300) as the settled value, or under the uncertified reporting form. ΔF does
     not change sign or class under either form (Found 4–5).
2. **The class at R can only be partly computed on the SP path.**
   - On the computable terms, the plan §3 rule gives **improver**:
     - |ΔF| = 162,979.62 ≥ R = 10,000;
     - S(n5) + S(x0) = 1,905.84 ≤ R/4 = 2,500. The margin is only 594 €, and almost all of S comes from the lapse.
   - PR, G, A and the gates are not computable. `map_record`'s settled view refuses SP dirs because there is no
     `s56_pricing_terminal.json`, as in 7b-3.
   - Production's per-cycle `priced_residual_pr` (n5 4,706.90; x0 2,534.11) is not the §3 PR. The harness labels it a
     "mixed-convention reporting field, read by no acceptance test", and it is the P-deviation price only. If it were
     substituted, |ΔPR| = 2,172.78 would push V_pair to 4,078.6 > R/4. I did not substitute it.
   - **Ruling requested:** is "improver on the computable terms" the form the result is reported in?
3. **Run 3 (n7) is launchable; the author names the launch and its ceiling.**
   - The preflight reads `launchable`, with refusals [] and guards zero.
   - Free disk is 32.05 GiB: 11.05 GiB above the 21 GiB refusal.
   - Projected wall is 19.24–20.72 h (central 19.61–19.84 h), well inside a 30 h ceiling like x0's and n5's.
4. **Correction to the run summary in the order.** "Solve identity 15,351 = 15,351" is the **base** solve count.
   - Observed solves were **15,401** = 15,351 base + 50 credited retries, and the harness identity holds.
   - n5 had **48 recovered network failures** (46 tier 1, 2 tier 2; all primary maxIterations; 0 unrecovered). x0 had
     0.
   - Because of them, two of the launcher's probe-record checks, which are recorded beside and not gating, read False:
     `no_local_solve_failure` and `solve_count_exact`. `record_ok` is True.

## Changed

| commit | content |
|---|---|
| `97e2b3c7` | `p515_s56_sp_n5_compare.py`. A zero-solve comparison of the two SP runs: scores N1–N8, computes ΔF_SP with its decomposition and resolution, and re-prices n7. The formulas are in its docstring. Guarded by `SolveProfileGuard(permitted=())`; pickle blocked; write-once `--out`. |
| this commit | the n5 run evidence (copied from the clone); the evaluation `sp2x_v1/eval_n5_y2030_p1_e4/`; the comparison `sp2x_v1/compare_n5_vs_x0/`; the n7 preflight record; all their logs; this report; manifest `data/SRP1/Results/P515S56/sp2x_n5_run_v2_manifest_sha256.json` |

**Evidence copied** from the clone `/Users/micaelsimoes/Projects/s56_sp_clone_6b73641b` into the main
`data/SRP1/Results/P515S56/sp2x_v1/`, at the same relative paths:
- `campaign_s56sp2x_v2_n5_y2030_p1_e4/`;
- `s56sp2x_v2_n5_y2030_p1_e4_{launcher.json, live_per_cycle.jsonl, samples.jsonl, launcher_pid.txt}`;
- `run_n5_y2030_p1_e4_launch_{stdout,stderr}.log`.

How the copy was made and checked:
- 1,000 files, 172,403,387 B.
- Before copying, all 1,000 targets were checked to be absent: 0 existed.
- The copy used `cp -n -p`, followed by `cmp` on every file and `diff -rq`.
- `diff -rq` shows only the five files over 50 MB and the empty `planning_read/Results/Logs` tree, the same pattern as
  x0.

**Kept in the clone, hash-recorded** in `sp2x_v1/eval_n5_y2030_p1_e4/clone_only_inventory.json` (968 files,
3,399,400,230 B):
- the five eval-dir files over 50 MB:
  - `s56_cycle_capture.jsonl`, 345,558,407 B, `bbb541d5…` (checked independently with `shasum -a 256`);
  - `interface_duals_per_cycle.jsonl`, 346,067,484 B, `7f828b8b…`;
  - `pf_entry_stride_s39_D.jsonl`, 184,975,477 B, `4a4dea66…`;
  - `results/SRP1_distributed_terminal.xlsx`, 111,478,032 B, `a1f17f0a…`;
  - `results/FrozenSMOPF/matched_success_DSO_node7_case33_2_2025_Autumn_cycle7.pkl`, 67,222,836 B, `88567499…`;
- the 963 IPOPT logs under `data/SRP1/Results/P56A/evals/p515s44_s56sp2x_v2_n5_y2030_p1_e4_14a5eaa4967780c4_run/logs`
  (2,344,097,994 B).

The manifest rule is unchanged from 7b-3: `.pkl`, `.xlsx`, `/results/`, `/planning_read/`, `/esso_capture/` and
anything over 50 MB are hash-recorded and not committed. The clone's `preflight/*/scratch_freeze/` stays in the clone,
as in 7b-2 and 7b-3.

**The evaluator ran unchanged** (`p515_s56_sp_eval.py`, `f0a01f40`). Command, from the main checkout:

`p515_s56_sp_eval.py --main-dir data/SRP1/Results/P515S56/sp2x_v1 --campaign-id s56sp2x_v2_n5_y2030_p1_e4 --fallback-dir <clone>/data/SRP1/Results/P515S56/sp2x_v1 --disk-root <clone> --out data/SRP1/Results/P515S56/sp2x_v1/eval_n5_y2030_p1_e4`

Both streams went to `eval_n5_y2030_p1_e4_{stdout,stderr}.log`. The result was exit 0, **checks 19/19**, stderr 0 B,
and `sp_eval.json` sha256 `9e4345cb…`.

Two flags from the x0 command were deliberately **not passed**:
- `--predictions`, because the evaluator's `score_predictions` reads the P1–P8 schema, and the N1–N8 file has a
  different schema;
- `--repricing`, because it treats the evaluated run's phases as x0's.

No evaluator change was needed for a plan with storage. N1–N8 and the re-pricing are computed in the comparison script
instead.

**The comparison** was run as:

`p515_s56_sp_n5_compare.py --n7-preflight data/SRP1/Results/P515S56/sp2x_v1/preflight/20261202T073815_n7_y2025_p0_25_e1/preflight.json --out data/SRP1/Results/P515S56/sp2x_v1/compare_n5_vs_x0`

Result: exit 0, **checks 10/10**, stderr 0 B, `sp_compare.json` sha256 `0e637ab9…`, git_head `97e2b3c7`. A dry run
into the scratchpad beforehand gave an identical payload, apart from the timestamps and git_head.

**Instance** (n5):
- frozen spec `frozen_sp2x_spec_v2_754cf849.json`; campaign `s56sp2x_v2_n5_y2030_p1_e4` (campaign spec `ab4d0134`);
- eval key `14a5eaa4967780c4…`, candidate key `fc88e7e8fefd624b…`;
- plan: node 5, cohort 2030, 1.0 MVA / 4.0 MWh, nothing else; I = 944,672.0860765042 €;
- clone HEAD `6b73641b`.

The x0 instance is as in 7b-3 (eval key `b2e0028cc638bb44…`).

**No launcher, spec, harness or production edit was made.**

## Found

### 1. Predictions N1–N8

Source: `sp2x_v2_predictions_n5_v1.json` (sha256 `53d5dfae…`, recorded by the Planner before the launch). Scored in
`compare_n5_vs_x0/sp_compare.json` → `predictions_scored`. Euro values use the convention above.

| id | role | prediction | measured | outcome |
|---|---|---|---|---|
| N1 | identity (harness) | gross = generation + flexibility_internal + detector exactly (as on x0); F = I + gross − TV exactly | n5: gross − components = **0.0**; x0: −1.19e-7 € (tolerance 5.7e-6). \|total − (I + gross − TV)\| = 0.0 on both | **HELD** |
| N2 | must hold | I = 944,672.0860765042 bitwise; TV(K) > 0 | I equal (float equality); TV = 44,428.71 | **HELD** |
| N3 | mechanism, non-stopping | `interface_settlement_deviation_tso` > 0 | 6,494,239.79 (x0 6,535,575.20) | **HELD** |
| N4 | non-stopping, low confidence | SP settlement total within ±10,000 € | −5,544.88 (x0 −2,968.12) | **HELD** |
| **N5** | **the result, non-stopping** | ΔF_SP(n5 − x0) < 0 | **−162,979.62 €** | **HELD** |
| N6 | certification-status (fallback: uncertified form) | certifies by 300 (k\* ≤ 300) | k\* = **188**; production certified (consecutive 15 at 300); last-10 count fails on 291–294 (Blocked 1) | **HELD** |
| N7 | resource projection | wall 18.8–20.7 h; RSS ≤ 16.5 GiB; disk 3.1–3.6 GiB | **19.22 h**; **15.60 GiB**; **3.32 GiB** | **HELD** (all 3 parts) |
| N8 | must hold (unrecovered); leak recorded | 0 unrecovered; ESSO events reported; leak ≤ 25 € | 0 unrecovered (48 recovered: 46 tier 1, 2 tier 2); 0 ESSO recovery events; leak 0 € | **HELD** |

No margin or sign prediction failed.

### 2. Run identity and record

The run exited 0 with `record_ok` True:
- status certified, 300 cycles;
- **solves: base 15,351 declared = 15,351 observed; total observed 15,401 = base + 50 credited retries.** The identity
  holds via the harness identity; the recovered-only identity holds too.
- prefix gate held; 0 fires, 0 signals, guards 0, stderr 0 B.

**Network failures: 48, all recovered, all with primary termination maxIterations.**

| agent | year / day | events | class | cycles |
|---|---|---|---|---|
| DSO5 | 2035 Autumn | 28 | 27 tier 1, 1 tier 2 (c65) | 36, 44, 50, 63, 65, 68, 69, **130–134, 136–149**, 153, 202 |
| DSO5 | 2030 Spring / Summer / Autumn | 5 / 2 / 1 | tier 1 | 25, 155, 182, 205, 265 / 201, 269 / 102 |
| DSO5 | 2035 Spring / Winter | 1 / 2 | tier 1 | 15 / 15, 30 |
| TSO | 2035 Autumn | 3 | tier 1 | 61, 78, **284** |
| TSO | 2035 Spring | 2 | 1 tier 1, 1 tier 2 (c21) | 14, 21 |
| TSO | 2035 Winter / 2030 Winter | 3 / 1 | tier 1 | 16, 52, 61 / 46 |

DSO5 has 39 of the 48 events, and node 5 is the storage node.

IPOPT exits over the 14,498 network solve records:

| attempt | Optimal | Solved To Acceptable Level | Maximum Number of Iterations Exceeded |
|---|---|---|---|
| primary | 14,393 | 7 | 48 |
| recovery | 38 | 8 | 2 |
| tier 2 | 2 | — | — |

- The 7 primary "acceptable" exits are all in the initialisation round, at compl_inf_tol 5e-4 (TSO) and 1e-4 (DSO5).
- x0 had 0 non-Optimal exits of any kind.
- There were 0 ESSO recovery events and 0 local-solve failures.

### 3. Certification, tail and settling (n5)

| quantity | n5 | x0 (7b-3) |
|---|---|---|
| first converged cycle | 179 | 200 |
| **k\*** | **188** | 209 |
| tail engaged | from **180**; disengaged at **285–286**, re-engaged at 287 (119 active cycles) | 201–300 contiguous |
| streak resets after convergence | **284** | none |
| consecutive at 300 | 15 | 101 |
| would certify on each of 291–300 | **no** (consecutive 6–9 on 291–294); live flags False on 291–294, True on 295–300 | yes |
| settled checks (map_record definitions) | all six True, so **settled** | settled |
| tail depth at K | 1e-6 on all four networks; every record at 1e-6 from cycle 287 | 1e-6 |
| IPOPT floor status, last 10 cycles | above 320, at 160 | above 460, at 20 |

**The lapse, cycles 283–290.** Values in EUR.

| cycle | F | \|step\| | consecutive | cycle_convergence | Boyd max | compl_inf_tol |
|---|---|---|---|---|---|---|
| 283 | 808,025,646.13 | 62.03 | 105 | True | 0.500 | 1e-6 |
| 284 | 808,033,506.42 | 7,860.29 | 0 | False | 1.745 | 1e-6 (TSO 2035 Autumn maxIterations → recovered) |
| 285 | 808,026,526.42 | 6,979.99 | 0 | False | 2.442 | 5e-4 |
| 286 | 808,030,739.62 | 4,213.19 | 1 | True | 0.855 | 5e-4 |
| 287 | 808,022,928.01 | 7,811.61 | 2 | True | 0.575 | 1e-6 |
| 290 | 808,026,637.05 | 248.20 | 5 | True | 0.502 | 1e-6 |

### 4. Terminal values (n5)

| quantity | value (EUR) |
|---|---|
| **F(300) = I + gross − TV** | **808,024,388.61** (I 944,672.09, gross 807,124,145.24, TV 44,428.71) |
| net = gross − TV | 807,079,716.52 |
| identity \|total − (I + gross − TV)\| | 0.0 exactly; gross = row, record, launcher and capture sum (diff 0.0) |
| capture sum = gross, every cycle 1–300 | within `identity_tolerance` |
| **S over 291–300** | **1,893.41** |
| bar_K (max step over 291–300) | 424.86 (triangle bound 435.25) |
| **terminal step** \|F(300) − F(299)\| | **45.56** |
| threshold | 80,707.98 |
| **terminal-step-to-threshold ratio** | **5.65e-4** (x0: 2.16e-5) |
| exit view at k\* = 188 | F 808,030,936.91, bar 6,912.62; F(k\*) − F(300) = +6,548.30 |
| Boyd at 300 | V 0.0085 / 0.0650; **PF 0.5005** (max) / 0.0388; ESS 0.1345 / 0.1661; all pass; ρ frozen (ρ_ESS 0.0225) |
| leak detector | 0 MWh, 0 € |
| settlement deviation TSO / settlement total | 6,494,239.79 / −5,544.88 |

### 5. THE RESULT: ΔF_SP and its resolution

| quantity | value (EUR; convention above) |
|---|---|
| F_SP(x0) (7b-3) | 808,187,368.23 |
| F_SP(n5) | 808,024,388.61 |
| **ΔF_SP = F_SP(n5) − F_SP(x0)** | **−162,979.62** |
| ΔF_EV (settled, 2×; beside, not differenced against SP levels) | −182,404.11 |
| ΔF_SP − ΔF_EV | +19,424.49. Sign not predicted; resolution **not determined** (see below) |

**Resolution:**

| measure | x0 | n5 | sum | \|ΔF\| / sum |
|---|---|---|---|---|
| terminal step | 1.75 | 45.56 | 47.31 | 3,445 |
| bar_K (stopping slack, rule ten) | 5.34 | 424.86 | 430.20 | 379 |
| S over the last 10 | 12.42 | 1,893.41 | 1,905.84 | 85.5 |
| exit-view bar at k\* | 7,167.19 | 6,912.62 | 14,079.81 | 11.6 |

**Path divergence** (rule-ten refinement: the bars bound stopping slack only).

Least-squares slope of F, in €/cycle:

| window | x0 | n5 |
|---|---|---|
| 200–283 (n5: before the lapse) | −11.8 | **−61.7** |
| 251–300 | −0.1 | −41.9 |
| 289–300 (n5: after the lapse) | — | −219.8 |

- F(300) − F(200) is −7,252.54 for x0 and −6,652.56 for n5.
- Per-cycle ΔF(k) = F_n5(k) − F_x0(k) over k = 209–300 (from max k\*):
  - min −164,447.12 (cycle 287), max −153,868.28 (cycle 284), **range 10,578.84**;
  - over 209–283 (before the lapse) the range is 5,168.23;
  - over the last 10 cycles the range is 1,887.24.
- ΔF(100) = −161,970.85 and ΔF(150) = −162,005.32. The difference has held near −162 k€ since about cycle 100.
- **Exit views:** F_n5(188) − F_x0(209) = −155,727.10. Each exit-view bar is about 7 k€.
- **2025 blocks.** No storage exists in 2025 in either plan. The Δ of the 2025 blocks' gross is −41.22 € in SP, and
  +8.78 € in EV (beside).

**Error bar.**
- There is no SP replicate.
- **e_EV = 17,494 € was measured on EV pair offsets with AA on.** SP runs AA off under the coupling, so e_EV does not
  transfer. It is not applied here, and there is no SP-calibrated equivalent.
- ΔF_SP − ΔF_EV (+19.4 k€) is therefore not given a resolution. It is about 1.8 × the per-cycle ΔF_SP range (10.6 k€)
  and about 1.1 × e_EV.

**Class at R** (R = 10,000 €; plan §3 rule on the terms computable on SP):

| test | value | holds |
|---|---|---|
| \|ΔF\| ≥ R | 162,979.62 | yes |
| S(n5) + S(x0) ≤ R/4 = 2,500 | 1,905.84 (margin 594.16) | yes |
| PR, G, A, gates | not computable on the SP path | — |
| Expert ruling 3: within ≈ 3 k€ of R is unresolved | \|ΔF\| − R = 152,979.62 | outside the band |
| **class on the computable terms** | **improver** | (Blocked 2) |

Read against the bars and drifts above, the sign and the class of ΔF_SP are not explained by stopping slack. They are
also not within reach of the observed path divergence: the largest measure is the per-cycle range of 10.6 k€, against
a margin of 153 k€ to R. This licenses only that conclusion, not a calibrated error.

### 6. Decomposition of ΔF_SP

Objective convention: EUR of total discounted cost; gross settlement-excluded in full; F = I + gross − TV. Components
come from `component_levels_terminal.json` → `totals_weighted`. The recombination is checked: ΔI + Δgross − ΔTV = ΔF,
with diff 0.0 on both SP and EV.

| term | SP Δ (n5 − x0) | EV Δ (n5 − x0), beside | SP Δ − EV Δ |
|---|---|---|---|
| ΔI | +944,672.09 | +944,672.09 | 0.00 |
| Δ generation_cost (TSO) | −280,633.87 | −230,627.25 | −50,006.63 |
| Δ flexibility_cost_internal (DSO) | −782,567.75 | −845,364.86 | +62,797.11 |
| Δ detector_penalty_total | −21.37 | −12.60 | −8.77 |
| **Δgross** | **−1,063,223.00** | −1,076,004.71 | +12,781.71 |
| ΔTV (credit; enters F with −) | +44,428.71 | +51,071.49 | −6,642.78 |
| **ΔF** | **−162,979.62** | **−182,404.11** | **+19,424.49** |
| Δ `interface_settlement_deviation_tso` (not in gross) | **−41,335.41** (6,535,575.20 → 6,494,239.79) | 0.00 (0 in both EV records) | — |
| Δ `interface_settlement_total` (not in gross) | −2,576.76 | +81.61 | — |

**Δ flexibility, active down, per DSO** (SP / EV):

| DSO | SP | EV |
|---|---|---|
| 5 | −322,702.42 | −322,780.94 |
| 7 | −197,446.63 | −217,805.53 |
| 9 | −262,414.64 | −304,778.39 |

The SP reactive-down line accounts for the remaining −4.06 €.

**Δgross by year and network** (Σ over blocks of weighted generation + flexibility_internal + detector):

| year | TSO | DSO5 | DSO7 | DSO9 | year total SP | year total EV (beside) |
|---|---|---|---|---|---|---|
| 2025 | +145.26 | −58.29 | −102.43 | −25.77 | **−41.22** | +8.78 |
| 2030 | −156,997.37 | −155,015.74 | −95,087.91 | −129,295.75 | −536,396.77 | −553,476.51 |
| 2035 | −123,788.33 | −167,647.25 | −102,256.29 | −133,093.12 | −526,785.00 | −522,536.98 |

**Reading (observations, not causes):**
- Under SP the plan saves 12.8 k€ less gross and earns 6.6 k€ less salvage than under EV.
- Within the gross, SP saves 50.0 k€ more generation cost and 62.8 k€ less flexibility cost.
- The flexibility shortfall is at DSO7 and DSO9 (+20.4 k€, +42.4 k€). DSO5 is equal to within 79 €.
- The price–exchange covariance term (the Advisor's x0 quantity, −`interface_settlement_deviation_tso`) rises by
  +41,335 € with the storage. It does not enter gross.
- TV differs because the SoH at the horizon end depends on the cycling. I did not decompose that further.

### 7. Walls, memory, IPOPT, disk (n5)

| quantity | n5 | x0 |
|---|---|---|
| **child wall** | **69,191.5 s (19.22 h)** | 64,789.4 s (18.00 h) |
| build / init / cycle 1 | 135.3 / 166.4 / 382.9 s | 134.8 / 159.8 / 391.1 s |
| mean cycle wall 2–300 (median); range | **226.8 s** (219.9); 208.7–301.4 | 212.0 s (212.0) |
| mean 1–50 / 251–300 | 240.0 / 223.1 s | 220.3 / 213.6 s |
| mean tail-active / pre-tail | 223.0 / 229.5 s | 214.3 / 210.9 s |
| terminal phase / other | 592.3 / 97.4 s | 598.3 / 112.9 s |
| **peak tree RSS** | **15.60 GiB** (cycle 278; ≥ 98 % first at 265) | 15.88 GiB (cycle 29) |
| max in-cycle tree RSS per 25-cycle window | 14.99 (1–25) … 15.22 (176–200) … 15.60 (276–300) | 15.76–15.88, then 15.02–15.47 |
| growth after cycle 50 | **+0.61 GiB** (slow rise through the run) | −0.42 GiB |
| terminal-phase / build / init tree peak | 15.17 / 2.02 / 8.25 GiB | 15.57 / 2.01 / 8.36 GiB |
| swap used max; min free + inactive | 0.24 MB; 12.60 GiB | 0.25 MB; 12.74 GiB |
| IPOPT iterations, total 1–300 | **691,092** (+19.4 %) | 578,933 |
| IPOPT per cycle: init / c1–3 / mean 2–50 / 51–179 / 180–300 / c300 | 1,971 / 3,833, 3,331, 2,882 / 2,606 / 2,234 / 2,243 / 2,197 | 2,021 / 3,677, 2,881, 2,231 / 2,066 / — / 1,976 (tail) / 1,944 |
| eval dir / IPOPT log dir | 1.135 GiB (996 files) / 2.183 GiB (963 files) | 1.072 / 1.857 GiB |
| **P8/N7 disk (eval + logs)** | **3.318 GiB** | 2.929 GiB |
| free before launch / after | 36.17 / 32.04 GiB (evaluator, 07:35Z) | 28.44 / 26.24 GiB |

The IPOPT (n, sum) per cycle from the solve records equals the live record on every cycle; this is an evaluator check.

### 8. n7 preflight from the clone (zero solves)

Command, run from the clone with `NLP_SOLVER_PATH=/usr/local/bin/ipopt` and
`LP_SOLVER_PATH=/Users/micaelsimoes/coin-or/dist/bin/clp`:
`p515_s56_sp_launch.py --preflight --spec data/SRP1/Results/P515S56/sp2x_v1/frozen_sp2x_spec_v2_754cf849.json --entry n7_y2025_p0.25_e1`.
Both streams went to `sp2x_v1/preflight_v2_postn5_n7_y2025_p0.25_e1_{stdout,stderr}.log`. Exit 0; stderr 0 B.

Output:
`PREFLIGHT real n7_y2025_p0.25_e1: PASS status launchable; refusals []; disk free 32.0 GiB; guards zero True`.

The checks:
- The sequence check reads the n5 launcher record as `ok` True.
- Code drift [].
- Reconstruction: derived, cfg, options and required all equal.
- Eval key, candidate key and s56_investment all equal the spec. `lattice_instance_sha256` is checkout-dependent, as
  recorded in 7b-1.
- Root absent; launcher record absent; collision scan clean; no other copies; harness preconditions [].
- Required quantities held; IPOPT sha256 and version as pinned; disk free 32.05 GiB.

The real launch still needs `--wall-ceiling-h`. The record `preflight/20261202T073815_n7_y2025_p0_25_e1/preflight.json`
was copied to main; its `scratch_freeze/` stays in the clone.

### 9. Re-pricing of run 3 (n7_y2025_p0.25_e1)

All figures in this section are **PROJECTED** (`sp_compare.json` → `repricing_n7`). The formula is the 7b-3 one:
wall(r) = x0 fixed (845.9 s) + r × x0 scalable (63,943.4 s).

**Held-out check of that method on n5.**
- 7b-3 projected n5 at 18.84–20.72 h. The measured **19.22 h** is inside that range.
- At the measured r, the formula gives 19.237 h against the measured 19.220 h (+0.09 %).

**Measured SP ratio.** r_SP(n5/x0) = 226.81 / 212.02 = **1.0698** by mean cycle wall (1.0692 by scalable time).
The EV same-launch n5/x0 ratios were 1.0492 and 1.0477, so the SP/EV factor is **1.0196–1.0211**.

| quantity | projected |
|---|---|
| EV same-launch n7/x0 ratios | 1.0733, 1.0737, 1.0700, 1.0812 |
| central r = EV n7 ratio × SP/EV factor | 1.0910–1.1040 |
| bracket r = [min EV n7 ratio, SP probe 1.1533] | 1.0700–1.1533 |
| **n7 wall** | **19.24–20.72 h** (central 19.61–19.84 h) |
| n7 disk (low: x0 × r_low; high: n5 × r_high / r_SP(n5)) | 3.13–3.58 GiB |
| n7 peak tree RSS (max(x0, n5) × probe ratio 1.0026) | 15.92 GiB |
| free disk at the n7 preflight | 32.05 GiB; **11.05 GiB above the 21 GiB refusal** |
| free disk after n7 | 28.5–28.9 GiB |
| x0 + n5 + n7 machine time (measured + projected) | 37.2 h + 19.2–20.7 h |

The RSS stays below the Advisor's 19 GiB threshold for running the bracket at k ≤ 2 alongside an SP run. The bracket's
own memory is not measured (7c is unbuilt).

## Not confirmed

- **What causes the cycle-284 lapse,** and the late slow descent of F_n5 (−42 to −62 €/cycle, against x0's −0.1 to
  −12). Neither was diagnosed: this order has zero solves and no diagnosis scope. I looked at the failure records, the
  IPOPT exits and the per-cycle trajectory only.
- **Whether n5 is settled in the strict sense.** F was still descending at 300: the steps fall 425 → 46 € over
  291–300, after the lapse. I cannot say where its limit lies. The ΔF range over 209–300 (10.6 k€) is the only measure
  of path divergence available, and there is no SP replicate.
- **The resolution of ΔF_SP − ΔF_EV (+19.4 k€).** e_EV does not transfer (AA on in EV, off in SP), and no SP-calibrated
  error exists.
- **The complete plan §3 class.** PR, G, A and the gates are not computed on the SP path. Production's
  `priced_residual_pr` is not that PR; I checked the harness label at `p515_s44_campaign_harness.py` lines 933 and 1779.
- **Why DSO5 2035 Autumn hit maxIterations on 20 near-consecutive cycles** (130–149, except 135). Not investigated.
- **The n7 re-pricing.** n7 places storage at node 7 from 2025, so storage is active in all three years. n5 had it from
  2030 only. The re-pricing uses EV n7/x0 ratios and the n5 SP/EV factor, so the failure and retry rate of n7 under SP
  is unknown.
- **TV(n5).** It differs between SP (44,428.71) and EV (51,071.49). It was not decomposed into SoH and cycling.
- **Free disk on this volume** moved from about 33 GiB (the order) to 32.04 GiB (evaluator, 07:35Z) and 32.05 GiB
  (preflight, 07:38Z). The main-checkout copy is 0.17 GB.
- **Scope of the "kept in the clone" listing:** the n5 eval dir and its IPOPT log dir. The clone's
  `preflight/*/scratch_freeze/` is not copied and not inventoried.
- **The comparison script has no separate test suite.** Its 10 internal checks are:
  - both evaluator outputs all-ok;
  - the same cap and spec;
  - breakdown F equals the evaluator F;
  - the recombination identity on SP and on EV;
  - EV ΔF reproducing −182,404.11 to the cent;
  - the guard and pickle checks.
