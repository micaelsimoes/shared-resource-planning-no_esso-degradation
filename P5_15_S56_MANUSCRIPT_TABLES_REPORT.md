# P5.15 S56 D3 (part 1): manuscript tables generator; T1, T2, T4, T5 emitted (Worker report, 2026-12-03)

Authority: `TASKS.md` "S56 final order (author, 2026-12-03)", step D3; the Planner's task "D3 (part 1) — manuscript
tables generator, zero solves". Read: `CLAUDE.md`, `CLAUDE.local.md`, `TASKS.md`, `REVISION_CONTEXT.md` (current state),
`P5_15_S56_EXPERT_HANDBACK_2026-11-29.md`, `P5_15_S56_RUN1_EVAL_REPORT.md`, `P5_15_S56_REPORT_ii.md`,
`P5_15_S56_TV_REPRICING_REPORT.md`, `P5_15_S56_TV_REPRICING_V2_REPORT.md`, `P5_15_S56_SP_REPORT.md`,
`P5_15_S56_SP_N7_RESULT_REPORT.md` (and the n5 / x0 SP reports for the values checked), and every evaluation JSON
listed under Changed.

**Objective convention (every table, stated on each):** F = I(x) + gross(K) − TV(K), € of total discounted planning cost
(discount rate 2 %, read from the case file via `tv_repricing_v2.json`); gross = operational cost with the interface
settlement excluded in full (on the EV path the settlement is entirely contracted, deviation 0 — checked on every EV
record read, so the EV breakdowns' "contracted-excluded" gross is the same quantity); TV convention (i); settled K = 300;
R = 10,000 €; differences within ≈ 3 k€ of R reported "unresolved" (Expert ruling 3, 2026-11-29).

**Solve claim.** Zero solves. `SolveProfileGuard(permitted=())` installed before any other import, `verify(0)` = [] and
counts 0/0/0/0 (recorded in `tables.json` → `guard`); pickle load/loads blocked and called 0 times; no production or
harness module in `sys.modules` at the end (checked). The script imports only the guard, `gate_result_io` and the
standard library.

## Blocked on Planner

1. **T6 is buildable now; the builder is a stub.** D2 was committed and accepted while this task ran (`864a1b37`,
   `36bf821c`): `discount_repricing_v1/discount_repricing.json` is tracked. The generator's `table_T6` refuses with
   "T6 inputs now exist …; the T6 builder is to be written against the repricing's schema (D3 part 2). Nothing
   written." (exit 2, verified). Order needed: D3 part 2 for T6 now, or together with T3 after D1d. T3 refuses because
   no `degr_ladder_2x_v1*_eval/` exists (verified).
2. **Values in the tables that no committed report states at the printed precision** (each is a sourced cell or a
   recorded formula; none is typed). Please confirm they may enter the manuscript:
   - T2: gross of n5_y2030_p1.25_e4 at 2× 810,884,991.91 € and its TV 49,385.61 € (its `s56_cost_breakdown.json`);
     the no-TV gross values 810,931,126.25 / 810,887,025.78 € (no-TV evaluator `verdicts.P1.per_plan`); and
     **ΔF_noTV(n5_y2030_p1.25_e4 − x0) = −128,316.57 €** (= F_noTV − F(x0_i1); a new derived number, class improver).
   - T5: the cent values behind the reports' rounded figures, e.g. (ii) −284,547.09, (iii) −337,592.25,
     (iv) −234,464.53, (v) −389,652.67 € (ΔF(n5 − x0), fixed dispatch; reports give 0.1 € and 1 €); pair (ii) +6,039.85,
     (iii)/no-TV +982.19, (v) −12,032.91 € (reports give 1 €).
3. **Presentation choices made inside the order — confirm or overrule:**
   - **T4 omits the SP report's "ΔF_SP − ΔF_EV" column** (+19,424.49 / +11,824.17 / −7,600.31 €). It differences two
     within-model differences, not two levels, but it has no determined resolution and the order says "no SP − EV
     level difference anywhere"; I left it out entirely.
   - **T5 re-optimised ΔF(n5_y2030_p1_e4 − x0) under (ii), (iii), (v) is "—" (not computed).** (iii) and (v) could be
     formed at zero solves as the no-TV re-optimised ΔF plus the plan constant, but no committed artefact states them
     (the R-conv identity was evaluated only for pairs against n5_y2030_p1_e4), so I did not create them.
   - **T1 "best plan" at 1.5× and 3×** is the lowest F among the five settled ladder records (no search was ordered at
     those levels); at 1× and 2× it is the phase search's final incumbent, and the generator checks that it equals the
     argmin there too. At 3× the best (n5_y2030_p1_e4) is unresolved against n5_y2030_p1.25_e4 (+1,188.90 €); footnote 3.
   - **Two mechanism statements were left out of the footnotes as unverified**: "TV(n7) = 0 because its cohort ends at
     SoH 0.70" (the SP n7 report states it is an observation; the salvage formula was not re-read) and "the n5 cycle-284
     lapse was a recovered TSO solve" (not read from an artefact here). The footnotes state only the sourced facts:
     TV(n7) = −1.03e−35 € SP / −5.06e−36 € EV; n5's streak reset at cycle 284.

## Changed

| item | content |
|---|---|
| `p515_s56_manuscript_tables.py` (new; sha256 `7ebbab7b…`) | the generator: write-once `--out`, `--tables` subset, `--manifest` mode; T1, T2, T4, T5 builders; T3 / T6 stubs that refuse; reproduction gate; formulas in its docstring and in `tables.json` → `formulas` |
| `data/SRP1/Results/P515S56/manuscript_tables_v1/tables.json` (`d3233219…`) | 240 cells (each: value, model, and either {path, sha256, key_path} or {formula, operands}); 37 input files with sha256, git status; 100 checks; 107 reproduction checks |
| `data/SRP1/Results/P515S56/manuscript_tables_v1/tables.md` (`df6e4e6b…`) | manuscript-ready Markdown: per table a caption, the convention line, the table, notes |
| `data/SRP1/Results/P515S56/manuscript_tables_v1_{stdout,stderr}.log` | generation logs (stderr 0 B) |
| `data/SRP1/Results/P515S56/manuscript_tables_v1_manifest_sha256.json` (`1be55046…`) + `_manifest_{stdout,stderr}.log` | sha256 of the 2 outputs, the 2 logs and the script; the evidence base (37 inputs) re-hashed: all unchanged since generation |
| this report | |

No production, harness, driver, spec, evaluator or run-root file was touched; nothing was overwritten; `TASKS.md`,
`REVISION_CONTEXT.md` and other reports were not edited.

Commands (attached, both streams captured; canonical interpreter):

```
python -u p515_s56_manuscript_tables.py --tables T1,T2,T4,T5 --out data/SRP1/Results/P515S56/manuscript_tables_v1 \
    > data/SRP1/Results/P515S56/manuscript_tables_v1_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v1_stderr.log
python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v1 \
    > …_manifest_stdout.log 2> …_manifest_stderr.log
```

Both exit 0. Two dry runs went to the session scratchpad first (the second identical to the committed output apart from
the timestamp, HEAD and one minus sign fixed afterwards). Refusals tested into the scratchpad: default (all six) → exit 2
"T3 … no evaluator output … (D1d not done)", nothing written; `--tables T3` → exit 2; `--tables T1,T6` → exit 2 before
any work; existing `--out` → exit 2; `--tables T7` → exit 2; `--tables T2` alone → exit 0 (T1 records built, not
emitted).

**Sources (all git-tracked, working-tree blob = HEAD blob; no hash-recorded-only input was needed):**

| table | artefacts |
|---|---|
| T1 | `ladder_1p5x_v1_eval/fixed_plan_eval.json` → `extra.settled_by_level` (F_set of every plan at every level, with eval dir); each record's `s56_cost_breakdown.json` (17, cross-check); `ladder_{1p5x,3x}_v1_eval` tables (frozen classes, V_pair); `tv_repricing_v2.json` (2× frozen classes); `phase1x_ev_end_report_eval/report_eval.json`, `phase2x_ev_end_report_eval/report_eval.json` (search finals) |
| T2 | the two 2× eval dirs' `s56_cost_breakdown.json`; `phase2x_notv_v1_eval/fixed_plan_eval.json` (I, gross_noTV, V_pair, R-pairs, R-conv); `run1_eval_supplement.json` (no-TV vs x0); `tv_repricing_v2.json` (flip summary, V_pair); `data/SRP1/SharedESS/SRP1_ESS_Params.json` → `budget`; `fixed_plan_tests_v2/fixed_plan_tests.json` (lattice I of the 2025 1 MVA / 4 MWh plans) |
| T4 | `sp2x_v1/eval_{x0,n5_y2030_p1_e4,n7_y2025_p0.25_e1}/sp_eval.json` (F, I, gross, TV, k*, S, streak resets); the SP and EV eval dirs' `component_levels_terminal.json` (4) and `s56_cost_breakdown.json`; the three SP `aa_per_cycle.jsonl`; `sp2x_v1/compare_n7_three_run/sp_compare.json` (R, K, band, S_pair, cross-checks) |
| T5 | `tv_repricing_v1/tv_repricing.json` (per-evaluation ΔF vs x0 by convention); `tv_repricing_v2.json` (labels, bounds, pair ΔF, 1× re-run ends, robust counts, convention definitions); `phase2x_notv_v1_eval` (R-conv re-optimised (iii), (v)); `run1_eval_supplement.json` |

## Found

### 1. The four tables (in `tables.md`)

- **T1 price ladder.** F(x0) 665,242,478.81 / 749,409,557.75 / 812,007,610.45 / 875,787,430.06 € at 1× / 1.5× / 2× /
  3×. Best plan: x0, x0, n5_y2030_p1_e4, n5_y2030_p1_e4. Headline check holds: x0 is best at 1.5×, a storage plan at
  2× → "storage enters between 1.5× and 2×"; no break-even is computed. Cells without a settled record are "—" with
  the reason "not ordered". Every reporting class equals the frozen settled classifier's class wherever a committed
  evaluation holds one (all cells except n5_y2030_p1.25_e4 at 2×); V_pair 48.57–818.81 €.
- **T2 selected plan.** n5_y2030_p1_e4: I 944,672.09, gross 810,931,605.74, TV 51,071.49, F 811,825,206.34,
  ΔF vs x0 −182,404.11 (improver). n5_y2030_p1.25_e4: I 992,268.11, F 811,827,874.42, ΔF −179,736.03. Pair +2,668.08
  (V_pair 1,386.16; unresolved). No-TV: ΔF(n5 − x0) −131,812.11, pair +3,495.54 (unresolved). Converter-inclusive pair
  values −10,347.03 ((iv), exact) and −9,519.56 ((v), re-optimised) are both inside the 3 k€ band — checked, and read
  from artefacts into the footnote. Budget: B = 1,000,000 € (case file); headrooms 55,327.91 / 7,731.89 €; the 2025
  equivalent I = 1,271,828.03 € > B at nodes 5, 7 and 9 alike.
- **T4 SP vs EV.** (a) SP F 808,187,368.23 / 808,024,388.61 / 808,177,340.80 €; k* 209 / 188 / 220. (b) ΔF SP beside
  EV: n5 − x0 −162,979.62 / −182,404.11; n7 − x0 −10,027.43 (unresolved, within 3 k€ of R) / −21,851.61; n7 − n5
  +152,952.19 / +160,552.50. (c) n5 − x0 decomposition SP / EV: ΔI +944,672.09 both; Δgeneration −280,633.87 /
  −230,627.25; Δflexibility −782,567.75 / −845,364.86; Δdetector −21.37 / −12.60; ΔTV +44,428.71 / +51,071.49. The other
  three gross components are 0 in all four runs and the recombination closes (checked to 1e-4 €). AA off: aa_enabled
  false on 300/300 cycles of each SP run.
- **T5 TV conventions.** Five rows × six columns, each cell marked E / O / I (fixed dispatch, with the R-a bracket) or
  R (re-optimised). ΔF(n5 − x0) is an improver at both ends of every bracket under every convention (checked). Under
  (iv) and (v) the pair ΔF is "unresolved†" (within 3 k€ of R). 1× verdict: x0 under (i) (exact) and no-TV
  (indicative); not established under (ii) / (iii) / (iv) / (v), with 3 / 7 / 1 / 13 robust confirm-candidates.

### 2. Checks: 100/100

The checks are listed in `tables.json` → `checks`. Among them:
- every T1 F_set equals its record's breakdown total (17/17);
- the EV settlement deviation is 0 on every EV record;
- every ΔF equals the evaluator's own;
- search finals = argmin;
- T2 identities; no-TV pair = R-pairs;
- every SP F = I + gross − TV and = the three-run comparison;
- the six gross components sum to gross (4 runs);
- the decomposition closes;
- the (iv) flip = v2 summary;
- no "baseline" in the text;
- no formula mixes SP and EV;
- inputs tracked and clean;
- guard / pickle / imports.

### 3. Reproduction gate: 107/107 PASS

Each row: the value is found verbatim in the named report (hyphen-minus accepted for −) **and** the generator's value
formatted at that precision is the same text. "dp" = decimals compared. No last-digit explanation was needed.

| cell | report (`P5_15_S56_…`) | reported | generator | dp | result |
|---|---|---|---|---|---|
| T1 ΔF unit − x0 1× / 1.5× / 2× / 3× | EXPERT_HANDBACK_2026-11-29 | +78,737.79 / +36,642.29 / −21,851.61 / −83,300.63 | same | 2 | pass ×4 |
| T1 ΔF n5_y2030_p1_e4 − x0 1.5× / 2× / 3× | EXPERT_HANDBACK_2026-11-29 | +49,617.94 / −182,404.11 / −408,424.98 | same | 2 | pass ×3 |
| T1 ΔF n5_y2030_p1.25_e4 − x0 1.5× / 2× / 3× | EXPERT_HANDBACK_2026-11-29 | +61,496.31 / −179,736.03 / −407,236.08 | same | 2 | pass ×3 |
| T1 ΔF n9_y2030_p1_e4 − x0 1.5× / 3× | EXPERT_HANDBACK_2026-11-29 | +60,900.45 / −391,120.90 | same | 2 | pass ×2 |
| T1 F(x0) 1× / 2× | REPORT_ii | 665,242,478.81 / 812,007,610.45 | same | 2 | pass ×2 |
| T1 F(x0) 1.5× / 3× | RUN1_EVAL_REPORT | 749,409,557.75 / 875,787,430.06 | same | 2 | pass ×2 |
| T1 3×: p1.25 − p1; n9 − p1 | EXPERT_HANDBACK_2026-11-29 | +1,188.90; +17,304.08 | same | 2 | pass ×2 |
| T1 1.5×: p1.25 − p1; n9 − p1 | RUN1_EVAL_REPORT | 11,878.37; 11,282.51 | same | 2 | pass ×2 |
| T1 2×: p1.25 − p1 | REPORT_ii | +2,668.08 | same | 2 | pass |
| T2 I(n5_y2030_p1_e4); F(n5_y2030_p1_e4) | REPORT_ii | 944,672.09; 811,825,206.34 | same | 2 | pass ×2 |
| T2 I(n5_y2030_p1.25_e4); V_pair (i) pair; B; headroom p1.25 | TV_REPRICING_V2_REPORT | 992,268.11; 1,386.16; 1,000,000 (0 dp); 7,731.89 | same | 2/0 | pass ×4 |
| T2 F(n5_y2030_p1.25_e4) | LADDER_NOTV_READY_REPORT | 811,827,874.42 | same | 2 | pass |
| T2 TV(n5_y2030_p1_e4); F_noTV n5 / p1.25; ΔF_noTV n5 − x0; no-TV pair; its V_pair | RUN1_EVAL_REPORT | 51,071.49; 811,875,798.34 / 811,879,293.88; −131,812.11; +3,495.54; 1,492.70 | same | 2 | pass ×6 |
| T2 pair (i); V_pair n5 vs x0 | PHASE2X_REPORT | +2,668.08; 469.36 | same | 2 | pass ×2 |
| T2 I(2025 1 MVA / 4 MWh) | EXPERT_HANDBACK_2026-11-29 | 1,271,828.03 | same | 2 | pass |
| T4 SP F x0 / n5 / n7 | SP_REPORT | 808,187,368.23 / 808,024,388.61 / 808,177,340.80 | same | 2 | pass ×3 |
| T4 SP I n5 / n7; gross x0 / n5 / n7; TV n5 | SP_REPORT | 944,672.09 / 317,957.01; 808,187,368.23 / 807,124,145.24 / 807,859,383.79; 44,428.71 | same | 2 | pass ×6 |
| T4 SP S n5 / x0 / n7 | SP_REPORT | 1,893.41 / 12.42 / 87.68 | same | 2 | pass ×3 |
| T4 ΔF SP, EV: n5 − x0; n7 − x0; n7 − n5 | SP_REPORT | −162,979.62, −182,404.11; −10,027.43, −21,851.61; +152,952.19, +160,552.50 | same | 2 | pass ×6 |
| T4 decomposition SP / EV: Δgen, Δflex, Δdet, ΔTV | SP_N5_RESULT_REPORT | −280,633.87 / −230,627.25; −782,567.75 / −845,364.86; −21.37 / −12.60; +44,428.71 / +51,071.49 | same | 2 | pass ×8 |
| T4 decomposition (rounded): ΔI SP; Δgen, Δflex, Δdet, ΔTV SP / EV | SP_REPORT | +944,672; −280,634 / −230,627; −782,568 / −845,365; −21 / −13; +44,429 / +51,071 | same | 0 | pass ×9 |
| T4 S_A + S_B (n7 − x0) | SP_N7_RESULT_REPORT | 100.11 | same | 2 | pass |
| T5 ΔF(n5 − x0) fixed, (i)…(v), no-TV | TV_REPRICING_REPORT | −182,404.1 / −284,547.1 / −337,592.2 / −234,464.5 / −389,652.7 / −131,332.6 | same | 1 | pass ×6 |
| T5 same, as x0 − n5 | TV_REPRICING_V2_REPORT | +182,404 / +284,547 / +337,592 / +234,465 / +389,653 / +131,333 | negated, same | 0 | pass ×6 |
| T5 pair fixed, (i)…(v), no-TV | TV_REPRICING_V2_REPORT | +2,668 / +6,040 / +982 / -10,347 / -12,033 / +982 | same | 0 | pass ×6 |
| T5 (iv) flip | TV_REPRICING_V2_REPORT | −10,347.03 | same | 2 | pass |
| T5 pair re-optimised (v); (iii) | RUN1_EVAL_REPORT | −9,519.56; +3,495.54 | same | 2 | pass ×2 |
| T5 ΔF(n5 − x0) re-optimised no-TV | EXPERT_HANDBACK_2026-11-29 | −131,812.11 | same | 2 | pass |
| T5 brackets: pair (ii), (iii), (v), no-TV | TV_REPRICING_V2_REPORT | [-101,449, +110,156], [-48,403, +52,054], [-61,419, +39,039], [-48,403, +52,054] | same | 0 | pass ×4 |
| T5 brackets: x0 − n5 (ii), (iii), (v), no-TV | TV_REPRICING_V2_REPORT | [+284,547, +388,664], [+337,592, +388,664], [+389,653, +440,724], [+131,333, +182,404] | same (negated, reversed) | 0 | pass ×4 |
| T5 1× robust confirm-candidates (ii)/(iii)/(iv)/(v) | EXPERT_HANDBACK_2026-11-29 | 3/7/1/13 | 3, 7, 1, 13 | — | pass ×4 |

Not in the automated gate, checked by hand: headroom of n5_y2030_p1_e4, 55,327.91 €, equals the figure in
`P5_15_S56_PHASE2X_REPORT.md`.

### 4. Values without a committed source

None in the emitted tables. Cells shown "—" are absences with a stated reason, not missing sources:
- T1: 1× rows of the three 1 MVA plans, and 2× n9_y2030_p1_e4 — "not ordered";
- T5: re-optimised ΔF(n5 − x0) under (ii), (iii), (v), and the pair under (ii) — "not computed" / "not run" (Blocked 3).

### 5. Discrepancies between reports

None found among the values checked. Every value above appears identically in each report that states it. In
particular, ΔF(n5_y2030_p1.25_e4 − n5_y2030_p1_e4) at 2× (i) is +2,668.08 in report (ii), PHASE2X and v2 (+2,668), and
−10,347.03 under (iv) in v2 and the handback. Two differences of convention, not of number, that a reader could take for
discrepancies:
- the no-TV pair's V_pair is 1,492.70 € in the no-TV evaluator table (standard V_pair) and 1,450.17 € in the handback's
  P1 item (the gross-S V_pair);
- the EV breakdowns label gross "contracted settlement … excluded", the SP ones "excluded in full"; they coincide on EV
  because the deviation part is 0 (checked).

## Not confirmed

- **T3 and T6 are not built.** Their builders are stubs (Blocked 1). The T3 refusal was tested only with its input
  absent; the T6 refusal with its input present.
- **T5's (iii)/(v) re-optimised values against x0** — not formed (Blocked 3).
- **The mechanisms named in the source reports** (n7 TV = 0 at the SoH floor; the cause of n5's cycle-284 lapse) — not
  re-verified; left out of the footnotes.
- **The generator has no separate test suite.** Its evidence is the 100 internal checks, the 107-entry reproduction gate,
  the refusal runs listed under Changed, and the T2-only subset run (64/64, 16/16) in the scratchpad.
- **Descriptive caption text is not sourced cell by cell**: "3 market × 3 operation scenarios" (the instance name
  `SRP1__s56_srp1grid_3x3`), "1 MVA / 4 MWh at node 5, installed 2030" (the lattice label), and the convention
  descriptions quoted from `tv_repricing_v2.json` → `conventions`.
