# P5.15 S56 T5-c — Table 5 completion runs evaluated (zero solves): all four settle, 5/5 limits; every prediction held except the B3 ranking reading (Worker report, 2026-12-10)

Authority: `TASKS.md` "Table 5 completion runs (author order, 2026-12-09)", step T5-c; the Planner's T5-c task.
Model: `p515_s56_fixed_plan_eval.py` checks A–D; manifest precedent: the run-1 eval manifests (`acd70319`, `ee9978ba`).

**Solve claim.** Nothing was solved and no launch was re-run. The evaluator ran under an armed
`SolveProfileGuard(permitted=())` installed before any repository import, verified at 0 (the imported tables module's
guard also verified at 0). `pickle.load`/`loads` were blocked (0 calls). Child processes were limited to `git`, `du` and
`df` (36 spawns, all of those three). The evaluator wrote only its new output directory and, in `--manifest` mode, one
manifest beside it.

**Objective convention (every value and table below).** F = I(x) + gross_operational_cost − TV credit
(convention (i), TV in the objective). Values are € of total discounted planning cost at a 2 % discount rate, oracle
mapping v2, settled at K = 300. dF(x − y) = F(x) − F(y), at the same price level.
Price labels: old record level 1.0 = new 0.5×; old 2.0 = new 1×. Record identifiers keep the old levels.

## Blocked on Planner

Nothing blocks the Planner. One finding is for manuscript review (the order's stop):

1. **B3, ranking reading: contrary.** At 1×, F(n9_y2030_p1_e4) − F(n5_y2030_p1_e4) = **+12,789.24 €**.
   - The reporting class is **unresolved**: the difference lies inside the 3 k€ band of R, 210.77 € below its upper
     edge of 13,000 €.
   - n9 − n5_y2030_p1.25_e4 = +10,121.16 €, also **unresolved** (inside the band).
   - So, under the reporting rule, n9 at 1× **joins the indistinguishable set** {n5 p1_e4, n5 p1.25_e4}.
   - The frozen classifier `classify_settled` calls both pairs **worse** (determinate): V_pair 512.69 and 1,120.69 €,
     both ≤ R/4.
   - The B3 interval reading held: 12,789.24 ∈ [5,000, 25,000].
   - I have not resolved it. Section 4 gives the operands and the resolution.
2. **No author-level parameter, formulation or configuration question arose.**
   - No margin or sign prediction failed (A2, B2 and B3-interval are margins; A1 and B1 are signs).
   - B3-ranking is a ranking prediction. The predictions file routes its contrary to manuscript review, not to a stop.

## Changed

| commit | content |
|---|---|
| `2db58ca8` | `p515_s56_t5fill_eval.py` (new): the zero-solve evaluator and its `--manifest` mode |
| `c56d0816` | the evaluator again: it now also records, per comparison, the class-boundary margins and the exit-view context. Committed **before** the evaluation run, so the margins below are computed and preserved by code. No check or verdict changed (107/107 before and after) |
| this commit | `t5fill_v1_eval/t5fill_eval.json` (`1e2f8efc…`) with its stdout/stderr logs; the manifest `t5fill_v1_eval_manifest_sha256.json` (`f3cbe9dc…`) with its stdout/stderr logs; the queue log; 138 small artefacts of the two roots, selected by the S56 rule; this report |

- **The two evaluator commits.**
  - The run of `2db58ca8` wrote to the same directory name at 09:55:56Z (record `9a365871…`), before any commit or
    citation. I **moved** that output (not deleted it) to
    `/private/tmp/claude-501/s/455958068561/scratchpad/first_run_moved_aside/`, so that the committed run would be the
    one from `c56d0816`.
  - The committed run is `git_head` `c56d0816`, script sha256 `b96e465b…`, 2026-12-10T09:57:18Z, wall 6.8 s. It passed
    **107/107 checks** and exited 0. Its stderr is empty.
- **Manifest** (precedent `p515_s56_run1_eval_manifest_v1`).
  - It covers the evaluation files, the queue log and the predictions file.
  - It hash-records **every file of both roots**: 3,003 files and 1,123,244,754 bytes for `t5fill_1x_v1`; 1,009 files
    and 374,422,182 bytes for `t5fill_2x_v1`. For each file it records sha256, bytes, whether it is tracked, and
    whether the S56 rule selects it.
  - The S56 rule is `p515_s56_ev_harness_tests.committed_by_rule`: ≤ 1.3 MB; no `results/`, `planning_read/` or
    `esso_capture/`; no `.pkl`.
  - By that rule, 102 + 42 files (25.0 MB + 8.4 MB) are committed. Six of them (the specs and freeze logs) were
    already tracked.
  - Every other file is recorded by sha256 only. Those files include the multi-MB stride and dual logs, `child_stdout`,
    the workbooks and the pickles. Every committed-by-rule file is listed in the manifest.
  - The P56A working dirs are gitignored. They are recorded by `du` in the journal and not hashed.
- **Not edited:** TASKS.md, REVISION_CONTEXT.md, tables v4, the supplement, the manuscript, any root, and any
  production, driver or module file. Code drift against both specs' `code_sha256` was checked at the start and the
  end: none.

## Found

### 0. Checks (evaluator, per root; the checks of `p515_s56_fixed_plan_eval.py` A–D, using the same functions)

| part | checks |
|---|---|
| A | spec name carries its hash (`666e41b3…`, `fc717aea…`); embedded predictions = the file `8b4f381d` (plus `source_file_sha256`); no code drift at start or end |
| B | `verify_fixed_at_launch`: A's cache root `phase1x_ev_v1` re-indexed equal to the frozen index; module committed clean |
| C | results manifest holds; `phase_replay` + one `fixed_step` is terminated and byte-equal to the results state; exactly one launch with exactly the declared plans in order; termination `confirmation_complete`; launch stderr empty |
| D | `fixed_terminal_report` and `fixed_prediction_inputs` recomputed byte-equal; independent `map_record` re-read of every eval dir = the replayed summary |
| I | per plan: eval key = spec key = oracle key = launch record key; dir named by key16; candidate key; staged-plan sha256 (record) = spec `t5fill.instances` = `staged_plan_of(z)`; record sha256 = launch record; price level and TV flag; I = the spec's I; F − (I + gross − TV) = 0.0 |
| K | terminal step = \|F(300) − F(299)\|; ratio = the row's own ratio; trajectory captured for cycles 1..300 (per-cycle record, response, AA and dual files); ESSO event lines = summary count; five limits recomputed from their values = the summary gates |
| CMP | five comparators re-verified **before** reading (next table); each F bitwise = the tables v4 cell that reads it; consistency with the results rows and pairs (bitwise) |

### 1. Identity of the four new evaluations and the five comparators

| eval | level (old/new) | eval key | staged-plan sha256 | evaluation_record sha256 | I(x) € |
|---|---|---|---|---|---|
| A n5_y2030_p1_e4 | 1.0 / 0.5× | `72ec9a5624e9fc8a…` | `01eb1611…` | `6991e3d8…` | 944,672.09 |
| A n5_y2030_p1.25_e4 | 1.0 / 0.5× | `118d66145bb44ea2…` | `b0e7d3f4…` | `45eddace…` | 992,268.11 |
| A n9_y2030_p1_e4 | 1.0 / 0.5× | `f452fb0ac0d51f6a…` | `a00eeccd…` | `433d337d…` | 944,672.09 |
| B n9_y2030_p1_e4 | 2.0 / 1× | `b92981620947f762…` | `a00eeccd…` | `e7188d34…` | 944,672.09 |

| comparator | record (root, launch) | eval key | record sha256 | declared in (re-verified: sha256, key recomputed) | F_set € |
|---|---|---|---|---|---|
| x0 @1.0 | `phase1x_ev_v1` l7 | `cad9c4b0…` | `478fae83…` | spec 666e41b3 `t5fill.comparator` + cache index | 665,242,478.81 |
| unit n7_y2025_p0.25_e1 @1.0 | `phase1x_ev_v1` l7 | `353293e6…` | `58a1442b…` | spec 666e41b3 cache index | 665,321,216.59 |
| x0 @2.0 | `pilot_ev_v1` x0_i1 | `142a0289…` | `d135656e…` | spec fc717aea `t5fill.comparator` | 812,007,610.45 |
| n5_y2030_p1_e4 @2.0 | `phase2x_ev_v2` l6 | `241b04a8…` | `907ff744…` | `phase_spec_600bbceb` cache index + predictions file | 811,825,206.34 |
| n5_y2030_p1.25_e4 @2.0 | `phase2x_ev_v2` l7 | `bda68ee7…` | `d97b846d…` | `phase_spec_600bbceb` cache index | 811,827,874.42 |

- Each comparator's eval key was recomputed by the oracle of the order's own spec. For the two 2.0 n5 records it was
  also recomputed by the oracle of `600bbceb`. Every recomputed key is equal to the declared one.
- Each comparator's eval dir is tracked, and its tracked files are unchanged.
- Each comparator satisfies M's items: settled at 300, 5/5 limits, 0 local failures, reconciliation holds.

### 2. Results at 0.5× (old 1.0) — `t5fill_1x_v1`, launch 001, 3 concurrent; reference x0 = cache record `cad9c4b0…`

**Settled checks.** All six are true for all three plans: reached K, last 10 cycles at tail depth, would have certified
each of the last 10, guards exact with no local failure, stop disabled declared, K ≥ W. Status `settled`, K = cycles_run
= cap = 300. Child exit 0.

| quantity | n5_y2030_p1_e4 | n5_y2030_p1.25_e4 | n9_y2030_p1_e4 | x0 (comparator) |
|---|---|---|---|---|
| F (K = 300) € | 665,480,953.53 | 665,496,765.08 | 665,490,454.64 | 665,242,478.81 |
| I € | 944,672.09 | 992,268.11 | 944,672.09 | 0.00 |
| gross (K) € | 664,591,868.26 | 664,558,250.40 | 664,601,371.60 | 665,242,478.81 |
| TV (K) € | 55,586.82 | 53,753.42 | 55,589.04 | 0.00 |
| ν (10-cycle range of F) € | 211.15 | 512.59 | 93.00 | 14.96 |
| Π (V.PR) € | 71.50 | 28.54 | 72.93 | 140.88 |
| A € | 343.40 | 470.44 | 321.75 | 249.44 |
| G € | 1.90 | 1.90 | 1.89 | 0.00 |
| k\* (would-be certification cycle) | 81 | 82 | 82 | 85 |
| F(k\*) − F(300) € | −12,676.37 | −9,362.96 | −15,964.21 | −10,240.84 |
| terminal step / threshold € | 40.31 / 66,453.63 | 114.04 / 66,450.46 | 9.23 / 66,454.58 | 1.86 / 66,524.25 |
| **step / threshold** | **6.07e-4** | **1.72e-3** | **1.39e-4** | **2.79e-5** |
| Boyd max at K | 0.172 (ess dual) | 0.170 (ess dual) | 0.110 (ess dual) | — |
| local-solve failures | 0 | 0 | 0 | 0 |
| network failures recovered, tier 1 / tier 2 / unrecovered | 14 / 1 / 0 (15 blocks) | 9 / 2 / 0 (11) | 10 / 0 / 0 (10) | 0 / 0 / 0 |
| ESSO recovery events | 0 | 0 | 0 | 0 |
| EFC/day, cohorts 2030\|2030 / 2030\|2035 | 1.0405 / 0.8500 | 1.0536 / 0.9041 | 1.0426 / 0.8479 | — |
| SoH at K (min) | 0.8794 / 0.7808 (**0.7808**) | 0.8788 / 0.7782 (**0.7782**) | 0.8793 / 0.7809 (**0.7809**) | — |
| SoH floor binds (soh_min 0.70) | no year | no year | no year | — |
| wall per evaluation (child) h | 2.346 | 2.325 | 2.305 | — |
| peak RSS (child) GiB | 2.823 | 2.793 | 2.852 | — |
| disk written: eval dir + P56A run + precheck | 367,592 + 2,157,128 + 0 KiB = **2.408 GiB** | 368,472 + 2,157,348 + 0 = **2.409 GiB** | 367,476 + 2,135,116 + 0 = **2.387 GiB** | — |

**The five limits** (value against threshold; all pass for all three):

| limit | n5 p1_e4 | n5 p1.25_e4 | n9 p1_e4 |
|---|---|---|---|
| status ok and guards exact | certified, 6/6 guards | same | same |
| interface dP ≤ 0.0125 MW | 2.28e-4 | 1.13e-3 | 2.33e-4 |
| ESSO slack ≤ 1e-5 | 5.40e-16 | 5.26e-16 | 5.39e-16 |
| network closure ≤ 1e-5 pu | 2.58e-13 | 2.58e-13 | 2.57e-13 |
| d1 efficiency equality | pass (0.97, 0.96) | pass | pass |

Other measured values:
- **Leak (priced loss):** 0.0 for all three.
- **Solves:** 15,367, 15,364 and 15,361; identity reconciliation via `harness_identity` holds.
- **Launch wall:** 2.348 h.

### 3. Results at 1× (old 2.0) — `t5fill_2x_v1`, launch 001, 1 evaluation; x0 = declared comparator `142a0289…`

**Settled checks.** All six are true, status `settled`, K = cycles_run = cap = 300, child exit 0. Spec reference = the
plan itself.

| quantity | n9_y2030_p1_e4 | x0 (comparator) | n5_y2030_p1_e4 (comparator) | n5_y2030_p1.25_e4 (comparator) |
|---|---|---|---|---|
| F (K = 300) € | 811,837,995.58 | 812,007,610.45 | 811,825,206.34 | 811,827,874.42 |
| I € | 944,672.09 | 0.00 | 944,672.09 | 992,268.11 |
| gross (K) € | 810,944,404.79 | 812,007,610.45 | 810,931,605.74 | 810,884,991.91 |
| TV (K) € | 51,081.30 | 0.00 | 51,071.49 | 49,385.61 |
| ν / Π / A / G € | 121.29 / 72.28 / 132.72 / 2.33 | 13.45 / 5.46 / 33.34 / 0 | 380.42 / 78.60 / 164.32 / 2.34 | 556.56 / −365.86 / 1,131.41 / 2.38 |
| k\* | 155 | 120 | 185 | 127 |
| F(k\*) − F(300) € | +2,303.30 | +1,598.26 | +5,152.38 | +10,979.96 |
| terminal step / threshold € | 10.82 / 81,089.33 | 12.33 / 81,200.76 | 42.31 / 81,088.06 | 62.25 / 81,083.57 |
| **step / threshold** | **1.33e-4** | **1.52e-4** | **5.22e-4** | **7.68e-4** |
| local-solve failures; network t1 / t2 / unrec | 0; 34 / 1 / 0 (35 blocks) | 0; 0 / 0 / 0 | 0; 13 / 0 / 0 | 0; 18 / 1 / 0 |
| EFC/day 2030\|2030 / 2030\|2035; min SoH; floor | 1.0684 / 0.9877; **0.7743**; binds in no year | — | — | — |
| wall (child) h; RSS GiB; disk | 2.059; 2.722; 383,988 + 2,247,812 + 0 KiB = **2.510 GiB** | — | — | — |

Further values for n9 at 1×:
- **Limits** (all pass): dP 4.05e-4 MW; ESSO slack 5.17e-16; closure 2.59e-13 pu; d1 (0.97, 0.96); status certified with
  6/6 guards.
- **Leak:** 0.0.
- **Solves:** 15,387, reconciled.
- **Boyd max:** 0.108 (ESS primal).
- **Launch wall:** 2.061 h.

**The terminal-step ratio and the threshold.** Every cell stops at ≤ 1.72e-3 of its threshold, so every cell had
settled; none is being stopped. As in the run-1 report, the threshold is the harness's per-cycle `objective_tolerance`,
which is 6.6–8.1 × R.

### 4. Comparisons

Every row: dF = F(x) − F(y), € total discounted (2 %), both settled at K = 300 under convention (i).
- **V_pair** = S_x + S_y + |PR_x − PR_y| + G_x + G_y.
- **frozen** = `P.classify_settled(x, y, R)`.
- **reporting** = `p515_s56_manuscript_tables.report_class(dF, R = 10,000, band 3,000)`.
- **rep. margin** = |dF| − 13,000: the reporting class is resolved iff it is > 0.
- **steps** = the sum of the two terminal steps.

Operand identities are in tables 1–3, and the full records are in `t5fill_eval.json` → `comparisons`.

**New 0.5× (old 1.0)**

| comparison | dF € | V_pair € (S_x + S_y + \|ΔPR\| + G_x + G_y) | A_sum € | frozen | reporting | rep. margin € (/V_pair) | steps € |
|---|---|---|---|---|---|---|---|
| n5 p1_e4 − x0 | **+238,474.72** | 297.39 (211.15 + 14.96 + 69.38 + 1.90 + 0) | 592.84 | worse | **worse** | +225,474.72 (758) | 42.16 |
| n5 p1.25_e4 − x0 | **+254,286.28** | 641.80 (512.59 + 14.96 + 112.34 + 1.90 + 0) | 719.88 | worse | **worse** | +241,286.28 (376) | 115.90 |
| n9 p1_e4 − x0 | **+247,975.83** | 177.81 (93.00 + 14.96 + 67.96 + 1.89 + 0) | 571.19 | worse | **worse** | +234,975.83 (1,321) | 11.09 |
| n5 p1.25_e4 − n5 p1_e4 | **+15,811.56** | 770.50 (512.59 + 211.15 + 42.96 + 1.90 + 1.90) | 813.84 | worse | **worse** | +2,811.56 (3.65) | 154.35 |
| n9 p1_e4 − n5 p1_e4 | **+9,501.12** | 309.37 (93.00 + 211.15 + 1.43 + 1.89 + 1.90) | 665.15 | unresolved (\|dF\| < R) | **unresolved** (within 3 k€ of R) | −3,498.88 | 49.54 |
| n5 p1_e4 − unit (A3) | **+159,736.93** | 322.33 | 588.46 | worse | **worse** | +146,736.93 (455) | 43.29 |
| unit − x0 (A3 threshold; = v4 cell T1.dF.1.0.unit, re-read) | +78,737.79 | 54.86 | 494.50 | worse | worse | +65,737.79 | 4.84 |

**New 1× (old 2.0)**

| comparison | dF € | V_pair € (terms) | A_sum € | frozen | reporting | rep. margin € (/V_pair) | steps € |
|---|---|---|---|---|---|---|---|
| n9 − x0 | **−169,614.87** | 203.89 (121.29 + 13.45 + 66.82 + 2.33 + 0) | 166.06 | improver | **improver** | +156,614.87 (768) | 23.15 |
| n9 − n5 p1_e4 | **+12,789.24** | 512.69 (121.29 + 380.42 + 6.32 + 2.33 + 2.34) | 297.03 | **worse** | **unresolved** (within 3 k€ of R) | **−210.77 (−0.41)** | 53.13 |
| n9 − n5 p1.25_e4 | **+10,121.16** | 1,120.69 (121.29 + 556.56 + 438.14 + 2.33 + 2.38) | 1,264.12 | **worse** | **unresolved** (within 3 k€ of R) | −2,878.84 (−2.57) | 73.07 |
| n5 p1.25_e4 − n5 p1_e4 (published pair, re-read for context) | +2,668.08 | 1,386.16 | 1,295.72 | unresolved | unresolved (\|dF\| < R) | −10,331.92 | 104.56 |
| n5 p1_e4 − x0 (published, re-read for context) | −182,404.11 | 469.36 | 197.66 | improver | improver | +169,404.11 | 54.65 |

**Consistency checks, all bitwise:**
- The 0.5× rows against x0 equal the results rows' `dF_set` and `class_settled`.
- The 0.5× pairs equal the negated results `pairs`, with the same V_pair.
- The re-read context rows equal tables v4 `T1.dF.1.0.n7_y2025_p0.25_e1`, `T1.n.2.0.p125_minus_p1` and
  `T1.dF.2.0.n5_y2030_p1_e4`. These were not recomputed for publication: only equality was checked.

**Resolution of the 1× n9 pairs:**
- **The band-edge distance and stopping slack.** For n9 − n5 p1_e4, the distance to the band edge is 210.77 €. That is
  3.97 × the step sum, so it is not explained by stopping slack. It is 0.41 × V_pair, so it is **not resolved at the
  frozen determinacy term**.
- **The exit view.** At each run's own would-be certification cycle (k\* 155 vs 185), the same pair reads +9,940.16 €.
  The settled value exceeds it by 2,849.08 €. This is path context, not a result: the step bar bounds stopping slack,
  not path divergence.
- **n9 − n5 p1.25_e4.** It sits 2,878.84 € inside the band edge, 2.57 × V_pair. The frozen classifier calls it worse
  with |dF| − R = 121.16 €, which is 0.11 × V_pair. The frozen rule requires V_pair ≤ R/4, not a margin above V_pair.

### 5. Predictions against outcomes (readings as confirmed by the Planner, T5-a ruling 3)

| id | type | statement (short) | outcome | threshold | verdict |
|---|---|---|---|---|---|
| M | must hold | every evaluation settles at 300, 5/5 limits, 0 unrecovered local failures | 4/4 settled (all items true); 5/5 limits each; local_solve_failures 0; reconciliation holds. Recovered network blocks 15 / 11 / 10 / 35, of which tier 2: 1 / 2 / 0 / 1. 0 ESSO events. Comparators: all items true | items all true | **HELD** |
| A1 | sign | at 0.5× each plan worse than x0, resolved | +238,474.72 / +254,286.28 / +247,975.83, all reporting `worse` (frozen `worse`) | dF > 13,000 € | **HELD** |
| A2 | margin | dF(n5 p1_e4 − x0) at 0.5× ∈ [+80, +320] k€ | +238,474.72 € | [80,000, 320,000] | **HELD** |
| A3 | — | dF(n5 p1_e4) at 0.5× > the unit's +78.7 k€ | +238,474.72 > +78,737.79 (threshold re-derived from the records, bitwise equal); n5 − unit = +159,736.93 | > 78,737.79 | **HELD** |
| A4 | — | F(n5 p1.25) − F(n5 p1) at 0.5× ∈ [+5, +40] k€ | +15,811.56 (V_pair 770.50; frozen and reporting `worse`) | [5,000, 40,000] | **HELD** |
| A5 | — | F(n9) − F(n5 p1) at 0.5× ∈ [0, +30] k€ | +9,501.12 (V_pair 309.37; unresolved both ways) | [0, 30,000] | **HELD** |
| B1 | sign | at 1× n9 improves on x0, resolved | −169,614.87, reporting `improver` (frozen `improver`) | dF < −13,000 € | **HELD** |
| B2 | margin | dF(n9 − x0) at 1× ∈ [−185, −150] k€ | −169,614.87 € | [−185,000, −150,000] | **HELD** |
| B3 (interval) | margin | F(n9) − F(n5 p1, 811,825,206.34) at 1× ∈ [+5, +25] k€ | +12,789.24 € (n5 operand re-read bitwise equal to the predictions file) | [5,000, 25,000] | **HELD** |
| B3 (ranking) | ranking | the selected plan stays the unique lowest (resolved) | +12,789.24: reporting **unresolved** (within 3 k€ of R); frozen `worse`; numerically still lowest | report_class = worse (> 13,000) | **CONTRARY** → manuscript review |
| T | resources | A 2.3–3.1 h; B 2.0–2.7 h; ≤ 2.6 GiB written per evaluation; free disk 25 GiB | A 2.348 h; B 2.061 h; written 2.408 / 2.409 / 2.387 / 2.510 GiB; queue read free disk 28 GiB before step 1 and 21 GiB before step 2; `df` now 23.7 GiB available | as stated | **HELD** |

**Basis notes.**
- A5 and B3 cite "1.5× +16.3"; the committed cell is +17,304.08. This was recorded at T5-a; no threshold uses it.
- B3's own basis "exit +9.94" is reproduced exactly: the exit-view difference above is 9,940.16.

### 6. Fit with tables v4 T1 (no recomputation; no existing value changed)

- **The four null cells.** `T1.dF.1.0.{n5_y2030_p1_e4, n5_y2030_p1.25_e4, n9_y2030_p1_e4}` and `T1.dF.2.0.n9_y2030_p1_e4`
  are null in v4. Each new value is computed against the **existing** x0 cell (`T1.F.1.0.x0` = `cad9c4b0…`,
  `T1.F.2.0.x0` = `142a0289…`), bitwise the same record. In every new cell the reporting class equals the frozen class:
  worse, worse, worse, improver.
- **Per-level argmin with the new cells added.**
  - 0.5×: x0 < unit < n5 p1 < n9 < n5 p1.25, so `T1.best.1.0` = x0 is unchanged.
  - 1×: n5 p1 < n5 p1.25 < n9 < unit < x0, so `T1.best.2.0` = n5_y2030_p1_e4 is unchanged.
  - The T1 headline check (best at 0.5× and 0.75× = x0; best at 1× = storage) still holds.
- **What would be new beyond the four cells (text, or one new cell; not done):**
  - an n9 − n5 p1 cell at 1× (+12,789.24, unresolved);
  - the T1 footnotes that list the "—" cells and the cells without a frozen classifier;
  - the 1× "one indistinguishable set" sentences of T1 and T2 (section 7).
- **Ingestion.** `p515_s56_manuscript_tables.py` reads T1 through the ladder evaluator's `settled_by_level` over a fixed
  root list that does not include the `t5fill_*` roots. Taking these cells into the tables therefore needs a generator
  change (a v5), which is outside this task.

### 7. Effect on the published claims (stated, not resolved)

| claim | evidence from these runs | status |
|---|---|---|
| "no storage is best at the source prices (0.5×)" | unit, n5 p1_e4, n5 p1.25_e4 and n9 are each reporting-`worse` than x0 at 0.5× (+78.7 / +238.5 / +254.3 / +248.0 k€) | **supported** (over the four plans with 0.5× settled records) |
| "storage enters between 0.75× and 1×" | all evaluated storage plans are worse at 0.5×; n9 is an improver at 1× (−169.6 k€), beside the published n5 p1_e4 (−182.4 k€) | **consistent**; 0.75× not re-evaluated here |
| "the selected plan {n5 p1_e4, n5 p1.25_e4} is the lowest at 1×, one indistinguishable set" | n5 p1_e4 is still the numerically lowest. n9 is **unresolved** against both members under the reporting rule (+12,789.24 and +10,121.16, both inside the 3 k€ band of R). The frozen classifier calls both pairs worse | **n9 joins the indistinguishable set under the reporting rule.** Contrary to B3's ranking reading → manuscript review |

## Contrary findings and changed rankings (for manuscript review)

1. **At 1×, n9_y2030_p1_e4 is not resolved from the selected set under the reporting rule.**
   - **The pairs.** n9 − n5 p1_e4 = +12,789.24 € and n9 − n5 p1.25_e4 = +10,121.16 €. Both are `unresolved` because they
     lie within 3 k€ of R.
   - **Distance to the band edge.** The n5 p1_e4 pair sits 210.77 € inside the edge. That is less than its V_pair
     (512.69 €) and more than its stopping-slack bar (53.13 €).
   - **The frozen classifier disagrees.** `classify_settled` classes both pairs `worse` (determinate).
   - **The settled order is unchanged:** n5 p1_e4 < n5 p1.25_e4 < n9.
   - The question is whether the manuscript's indistinguishable set at 1× should name n9. That depends on which rule the
     manuscript applies (reporting class or frozen classifier) and on how a band-edge distance below V_pair is read.
     That ruling is not mine.
2. **At 0.5× the two converter sizes are resolved apart.**
   - n5 p1.25_e4 − n5 p1_e4 = +15,811.56 € is `worse` under both rules. It lies 2,811.56 € beyond the band edge,
     3.65 × V_pair.
   - At 1× the published pair is +2,668.08 € and `unresolved`.
   - This is not contrary to any published claim, since no 0.5× pair was published. It is recorded in case the
     manuscript generalises "the converter size 1–1.25 MVA is not resolved" beyond 1×.
3. No ranking at 0.5× changes a published cell. The 0.5× order is x0 < unit < n5 p1 < n9 < n5 p1.25.

## Not confirmed

- **The tables-generator path for the new cells is not exercised.** Section 6 is the evaluator's own check against
  `tables.json` (sha256 `026cd620…`). No v5 tables were built, and no T1/T2 text was regenerated.
- **`du` is not bitwise-stable across reads.** The same P56A run dir (`…72ec9a5624e9fc8a_run`) read 2,160,780 KiB in a
  manual `du -sk` earlier in this session and 2,157,128 KiB in the committed run. `find -newermt "2026-12-09 23:30"`
  shows no file in it changed after the run, and no `p51x`/`ipopt` process was live. The T disk figures are therefore
  stated at the reading of the committed run (09:57Z). All four sit 0.09–0.21 GiB under the 2.6 GiB cap.
- **The P56A working dirs** (≈ 2.06–2.14 GiB each, gitignored) are recorded by size only, not hashed. The planning-read,
  results and ESSO-capture subdirectories of the eval dirs, the pickles and the files over 1.3 MB are recorded by sha256
  in the manifest only (S56 rule).
- **Scope of the comparator verification.**
  - Each comparator was checked against the frozen artefact that declares it, and against the tables v4 cell that reads
    it.
  - Not re-done: the full `phase_replay` of `phase1x_ev_v1`, `phase2x_ev_v2` or `pilot_ev_v1`. That was done for
    `phase1x_ev_v1` only, indirectly, through A's `verify_fixed_at_launch` re-index (equal to the frozen index).
- **The 0.75× bracket was not re-evaluated.** The "storage enters between 0.75× and 1×" status rests on these runs plus
  the committed 0.75× cells.
- **The first run moved aside.** Its output (from evaluator `2db58ca8`, record `9a365871…`) is in the scratchpad only. It
  is not part of the committed evidence, and the scratchpad may be cleared.
