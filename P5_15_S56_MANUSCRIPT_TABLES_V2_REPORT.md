# P5.15 S56 D3 (part 2): T6 discount-rate table built; two T5 corrections; zero solves (Worker report, 2026-12-03)

Authority: `TASKS.md` D3 line (commit `f59db25f`: "Part 2 (Worker, active): T6 from D2; T5 fixes"); the Planner's task
"D3 part 2 — T6 discount-rate table and two T5 corrections, zero solves". Planner rulings on part 1 and on D2
(`36bf821c`) applied, not re-opened. Read: `CLAUDE.md`, `CLAUDE.local.md`, `TASKS.md`,
`P5_15_S56_MANUSCRIPT_TABLES_REPORT.md`, `P5_15_S56_DISCOUNT_REPRICING_REPORT.md`, the generator,
`discount_repricing_v1/discount_repricing.json`, `phase2x_notv_v1_eval/fixed_plan_eval.json`,
`phase2x_notv_v1_predictions.json`, `p515_s56_fixed_plan_eval.py` (R-conv code, l. 363–372),
`manuscript_review/main_46c9d77_round9c.tex` (`tab:res_year_ladder`).

**Objective convention:**
- T1–T5: unchanged from v1. F = I(x) + gross(K) − TV(K), € of total discounted planning cost at 2 %. gross excludes the
  interface settlement in full. TV convention (i). K = 300.
- T6: F(r) = I(x; r) + gross(r) − TV(r) at rate r ∈ {0, 2, 5, 8 %}, 2× EV, with operation fixed at the settled 2 %
  evaluations. ΔF = F(x) − F(x0) at the same rate. Value = gross(x0) − gross(x) + TV(x) = I − ΔF.

**Solve claim: zero solves, enforced.**
- `SolveProfileGuard(permitted=())` was installed before any other import. `verify(0)` = [] and counts 0/0/0/0, in
  both the generation run and the manifest run.
- `pickle.load` and `pickle.loads` were blocked: 0 calls.
- No production or harness module was imported (checked on `sys.modules`).

## Blocked on Planner

Nothing blocks. Every check passed (185/185) and the reproduction gate passed (154/154). Three points to confirm or
overrule:

1. **I applied the definition-text fix to "no TV" as well as to (v).** The order named (v). The no-TV source text,
   "no terminal value: F = I(x) + gross_operational_cost (section 3a.4(a), fixed dispatch)", has the same defect: the
   table also carries a re-optimised no-TV row. I removed ", fixed dispatch" from it under the same rule.
   - To revert: remove the `no_tv` entry from `DEF_CUTS` and re-run into a new directory.
   - I did not remove the internal plan references "(plan v4.1 section 3a.2 convention)" and "(section 3a.4(a))".
     They name the convention's origin, not its status, but they mean nothing to a manuscript reader. Your call.
2. **New derived numbers that no committed report states.** Both are formed by the recorded formula (Found §2).
   - Re-optimised ΔF(n5_y2030_p1_e4 − x0) = **−338,071.73 €** under (iii) and **−390,132.16 €** under (v).
   - Each lies inside the one-sided fixed-dispatch bracket that T5 already prints for it:
     [−388,664, −337,592] for (iii) and [−440,724, −389,653] for (v).
3. **T6 presentation choices made inside the order:**
   - **Class "worse §" for the unit at 5 % and 8 %.** The class is computed at face value on the fixed-operation ΔF.
     Under ruling 1 it is one-sided, so it is marked §, and note 1 says the sign is not established after
     re-optimisation.
   - **The value/I gross-only ratio, the n5 − unit ΔF row, the bars, the decomposition and the network split are not
     rendered.** They are kept as aux cells in `tables.json` (sourced and reproduced). The order did not ask for them.
   - **I dropped one sentence from note 3: "n5 − unit is negative at every rate".** D2's caveat says a difference of
     two upper bounds has no sign guarantee. The sentence would have needed that caveat, and it was not in the ordered
     footnote list.
   - **Note 1 ends with D2's stated limits:** the bound assumes a global re-optimisation, and the 2 % operation is
     the settled ADMM iterate.

## Changed

| item | content |
|---|---|
| `p515_s56_manuscript_tables.py` (sha256 `9b9d9fde…`; v1 was `7ebbab7b…`) | T6 builder replaces the stub. T5: definition display rule (`DEF_CUTS`) and the re-optimised (iii)/(v) n5 − x0 cells via `reopt_by_plan_constant`. `--predecessor` option (records the path and sha256, diffs every cell). Schema `p515_s56_manuscript_tables_v2`. T3 stays a refusing stub. Docstring formulas and launch commands updated. |
| `data/SRP1/Results/P515S56/manuscript_tables_v2/tables.json` (`78baf0af…`) | 493 cells; 40 inputs with sha256; 185 checks; 154 reproduction checks; `predecessor` = v1 `tables.json`, sha256 `d32332196d05223b9f22b960d085fa1f891600b1a4383bc83177d0c66eadaf77`, with the cell-by-cell diff |
| `data/SRP1/Results/P515S56/manuscript_tables_v2/tables.md` (`9a676f78…`) | T1, T2, T4, T5, T6, manuscript-ready |
| `data/SRP1/Results/P515S56/manuscript_tables_v2_{stdout,stderr}.log` | generation logs (stderr 0 B) |
| `data/SRP1/Results/P515S56/manuscript_tables_v2_manifest_sha256.json` (`d64ebc80…`) + `_manifest_{stdout,stderr}.log` | sha256 of the 2 outputs, the 2 logs and the script. The 40 inputs were re-hashed: all unchanged and the script equal (`evidence_base_unchanged_and_script_equal` true). stderr 0 B. |
| this report | |

- v1 (`manuscript_tables_v1/` and its logs and manifest) was not touched. `git status` shows it clean.
- No production, harness, driver, D2-script, spec or evaluator file was touched. `TASKS.md` and `REVISION_CONTEXT.md`
  were not edited.
- The other Worker's files were not touched. HEAD at generation was `df727f28`, their D1a commit.

Commands (canonical interpreter, attached, both streams captured):

```
python -u p515_s56_manuscript_tables.py --tables T1,T2,T4,T5,T6 --out data/SRP1/Results/P515S56/manuscript_tables_v2 \
    --predecessor data/SRP1/Results/P515S56/manuscript_tables_v1/tables.json \
    > data/SRP1/Results/P515S56/manuscript_tables_v2_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v2_stderr.log
python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v2 \
    > …/manuscript_tables_v2_manifest_stdout.log 2> …/manuscript_tables_v2_manifest_stderr.log
```

Both exited 0.

**Dry runs and refusal tests** (session scratchpad, not committed). Two full dry runs:
- the first differs from the committed `tables.md` in the wording of T5 note 3 and T6 notes 1 and 3, edited after it;
- the second differs only in the header line (script sha256, because the T3 refusal message changed afterwards, and
  the timestamp).

Refusal tests:

| invocation | result |
|---|---|
| default (all six) | exit 2: "T3 … no evaluator output … (D1d not done)"; nothing written |
| `--tables T3` | exit 2 |
| existing `--out` | exit 2 |
| missing `--predecessor` | exit 2 |
| `t6_precheck()` with the D2 path pointed at an absent file | `Refused` |
| `--tables T6` alone | exit 0 (70/70 checks, 47/47 reproduction) |

## Found

### 1. T6 as emitted (`tables.md`)

*Table 6. Total planning cost of x0, the reference unit n7_y2025_p0.25_e1 and the selected plan n5_y2030_p1_e4 at four
discount rates, with ΔF against x0, the value of storage (Value), its margin over investment (Value − I) and value/I;
expected-profile model at 2×, operation fixed at the settled 2 % evaluations.*

| r | plan | I, € | gross, € | TV, € | F, € | ΔF vs x0, € | class | Value, € | Value − I, € | value/I |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 % | x0 | 0.00 | 887,298,112.85 | 0.00 | 887,298,112.85 | — | — | — | — | — |
| 0 % | n7_y2025_p0.25_e1 | 317,957.01 | 886,920,136.18 | 0.00 | 887,238,093.19 | −60,019.66 | improver | 377,976.67 | +60,019.66 | 1.1888 |
| 0 % | n5_y2030_p1_e4 | 1,042,994.32 ‡ | 886,050,069.18 | 68,735.50 | 887,024,328.00 | −273,784.85 | improver | 1,316,779.17 | +273,784.85 | 1.2625 |
| 2 % | x0 | 0.00 | 812,007,610.45 | 0.00 | 812,007,610.45 | — | — | — | — | — |
| 2 % | n7_y2025_p0.25_e1 | 317,957.01 | 811,667,801.83 | 0.00 | 811,985,758.84 | −21,851.61 | improver | 339,808.62 | +21,851.61 | 1.0687 |
| 2 % | n5_y2030_p1_e4 | 944,672.09 | 810,931,605.74 | 51,071.49 | 811,825,206.34 | −182,404.11 | improver | 1,127,076.20 | +182,404.11 | 1.1931 |
| 5 % | x0 | 0.00 | 721,840,525.00 | 0.00 | 721,840,525.00 | — | — | — | — | — |
| 5 % | n7_y2025_p0.25_e1 | 317,957.01 | 721,546,405.35 | 0.00 | 721,864,362.35 | +23,837.35 | worse § | 294,119.66 | −23,837.35 | 0.9250 |
| 5 % | n5_y2030_p1_e4 | 817,213.34 | 720,970,690.31 | 33,062.95 | 721,754,840.70 | −85,684.30 | improver | 902,897.64 | +85,684.30 | 1.1048 |
| 8 % | x0 | 0.00 | 652,399,282.82 | 0.00 | 652,399,282.82 | — | — | — | — | — |
| 8 % | n7_y2025_p0.25_e1 | 317,957.01 | 652,140,330.42 | 0.00 | 652,458,287.43 | +59,004.61 | worse § | 258,952.40 | −59,004.61 | 0.8144 |
| 8 % | n5_y2030_p1_e4 | 709,844.41 | 651,688,358.73 | 21,668.30 | 652,376,534.83 | −22,747.99 | improver | 732,592.39 | +22,747.99 | 1.0320 |

Notes as emitted. `tables.json` → `tables[T6].footnote_sources` holds each note's D2 key paths.

1. Fixed operation: each rate re-weights the settled 2 % evaluation of each plan — dispatch, interface flows, storage
   throughput, state-of-health path and terminal state of health are held at the 2 % record; only the discount weights
   of the operating cost, the investment cost and the terminal credit change. The rate enters the operating problem
   only through objective weights (the budget row constrains the plan, not its operation), so the 2 % operation is
   feasible at every rate and F(r) at fixed operation is an upper bound on each plan's re-optimised F(r). x0 holds no
   storage: its operation separates by year and representative day, so its reweighting is exact. ΔF(x − x0) at fixed
   operation therefore bounds the re-optimised ΔF from above: n5_y2030_p1_e4 − x0 is negative at every rate and
   remains negative after re-optimisation; n7_y2025_p0.25_e1 − x0 is negative at 0 and 2 % and remains negative there;
   its positive values at 5 and 8 % (§) are one-sided and do not establish the sign after re-optimisation; its
   fixed-operation break-even rate, 3.335 %, is a lower bound on the re-optimised one. The separability premise for x0
   (no constraint row couples years or days) was inspected, not exhaustively verified. The bound refers to a global
   re-optimisation; the 2 % operation is the settled ADMM iterate, not an exact optimum.
   *(sources: `result/caveat_fixed_operation`, `result/break_even/unit_minus_x0`,
   `result/break_even/n5_minus_x0/signs_at_rates`; the D2 report's Not confirmed item 1 and Planner ruling 1)*
2. ‡ I(n5_y2030_p1_e4; 0 %) = 1,042,994.32 € > B = 1,000,000 € (case file): the plan is not admissible to a search at
   0 %; it is priced here at fixed operation as ordered. Every other entry has I(r) ≤ B.
   *(sources: `result/table[0]/plans/n5/I`, `…/I_within_budget`, `result/budget_note`; `SRP1_ESS_Params.json` → `budget`)*
3. n5_y2030_p1_e4 − x0 keeps its sign on the grid; its closed-form fixed-operation ΔF(r) crosses zero at 9.52 %,
   outside the grid (fixed operation).
   *(sources: `result/break_even/n5_minus_x0`, `result/break_even_note`)*
4. Value = gross(x0) − gross(x) + TV(x) = I − ΔF, so Value − I = −ΔF; value/I = Value / I(r). I(r) is discounted from
   the installation year (constant in r for the 2025 unit; (1 + r)^−5 for the 2030 plan); TV(r) depends on r only
   through the terminal discount (1 + r)^−15.
   *(sources: `result/formula/{value, I, TV}`)*
5. The discount-rate rows of the earlier manuscript table (tab:res_year_ladder, panel (b)) are a different instance —
   single scenario, data-based prices (1×), the objective before the present formulation — and are not compared with
   these rows. The definition of Value is the same; for n5_y2030_p1_e4, installed in 2030, I(r) is discounted from 2030
   and Value includes TV(r).
   *(sources: `result/old_tables/{new_vs_old_definition, manuscript, definition_common}`)*
6. Classes at R = 10,000 € with the 3 k€ band, on the fixed-operation ΔF vs x0 (§: one-sided, note 1). Every |ΔF|
   exceeds R + 3 k€; the conservative resolution bars of the differences are at most 71.36 € (n5_y2030_p1_e4 − x0) and
   31.90 € (n7_y2025_p0.25_e1 − x0).
   *(sources: `result/bars`, `result/table[i]/comparisons`)*

**Instance.** T6 records the eval key, record sha256, eval dir and case sha256 of each plan in `tables[T6].instance`.
A check confirms that each D2 record is the same 2× settled record T1 reads (same eval dir), and that the 2 % F equals
T1's F_set within 1e-6 € for all three plans.

### 2. T5 corrections

**(a) Definition text.**
- The recorded source text stays in each cell's `value`. The displayed text drops the recorded qualifiers.
- Checks: each qualifier occurs exactly once in the source, and no displayed definition contains "fixed dispatch" or
  "INFORMATION ONLY".
- The row labels already said "fixed dispatch" or "re-optimised". They are unchanged.

**(b) Re-optimised ΔF(n5_y2030_p1_e4 − x0) under (iii) and (v).**
- The formula: ΔF_c\* = ΔF_noTV\* + [ΔF_c^fixed − ΔF_noTV^fixed]. It is the same formula that fills the pair cells
  (`FORMULAS['reopt_plan_constant']`).
- It is the R-conv identity as `p515_s56_fixed_plan_eval.py` l. 363–372 applies it, with the constant defined in
  `phase2x_notv_v1_predictions.json` → `derived_from_existing_data.formulas.plan_constants_iii_v_vs_n5_y2030_p1_e4`.
- Every operand is a cell already in T5:

| cell | operands | value € |
|---|---|---|
| `T5.n5x0.const.iii_remaining_life` | fixed (iii) −337,592.24501907825 − fixed no-TV −131,332.61963367462 | −206,259.62538540363 |
| `T5.n5x0.reopt.iii_remaining_life` | reopt no-TV −131,812.1092646122 + const | **−338,071.73465001583** |
| `T5.n5x0.const.v_remaining_life_plus_converter` | fixed (v) −389,652.66621780396 − fixed no-TV | −258,320.04658412933 |
| `T5.n5x0.reopt.v_remaining_life_plus_converter` | reopt no-TV + const | **−390,132.15584874153** |

- **Cross-check:** each constant equals −TV_c(n5_y2030_p1_e4) as `tv_repricing_v1` records it for the same record
  (`per_evaluation_table[47].tv`: 206,259.62538540165 and 258,320.04658412546). The difference is below 1e-6 €, so
  x0's constant is 0, as stated.
- **The formula reproduces the already-filled pair cells** (checks in `tables.json`):

| convention | no-TV re-opt pair | + (fixed c − fixed no-TV) | = formula | sourced cell (R-conv) | diff | constant recorded before the no-TV run |
|---|---|---|---|---|---|---|
| (iii) | +3,495.5441794395447 | 982.1923550367355 − 982.1923550367355 = 0.0 | +3,495.5441794395447 | +3,495.5441794395447 | 0.0 | 0.0 |
| (v) | +3,495.5441794395447 | −12,032.912944674492 − 982.1923550367355 = −13,015.105299711227 | −9,519.561120271683 | −9,519.561120271683 | 0.0 | −13,015.105299711227 |

- **(ii) stays "—".** Its reason text now reads: "not formed: the (ii) credit min(remaining-life fraction, SoH
  headroom) depends on the SoH path, so it is not a plan constant; no re-optimisation under (ii) was run".

### 3. T5 diff against v1, cell by cell (from `tables.json` → `predecessor`)

- **Cells removed:** none.
- **Cells changed:** five, all T5.

| cell | v1 | v2 |
|---|---|---|
| `T5.def.v_remaining_life_plus_converter` | no `display`; note 1 showed the source text "INFORMATION ONLY: remaining life plus converter residual (plan v4.1 section 3a.2 convention) at fixed dispatch" | `display` "remaining life plus converter residual (plan v4.1 section 3a.2 convention)"; `removed` ["INFORMATION ONLY: ", " at fixed dispatch"]; source unchanged |
| `T5.def.no_tv` | no `display`; source text "… (section 3a.4(a), fixed dispatch)" | `display` "no terminal value: F = I(x) + gross_operational_cost (section 3a.4(a))"; `removed` [", fixed dispatch"] (Blocked 1) |
| `T5.n5x0.reopt.ii_min` | "—", reason "not computed: no committed artefact states …" | "—", reason "not formed: the (ii) credit … depends on the SoH path …" |
| `T5.n5x0.reopt.iii_remaining_life` | text "—" (not computed) | formula, −338,071.73 R · improver |
| `T5.n5x0.reopt.v_remaining_life_plus_converter` | text "—" (not computed) | formula, −390,132.16 R · improver |

- **Cells added in T5:** 12.
  - `T5.n5x0.const.{iii,v}` and `T5.n5x0.reopt.{iii,v}.class` (improver, improver);
  - `T5.TVc.{iii,v}.n5_y2030_p1_e4` (cross-check sources);
  - `T5.pair.const.{iii,v}`, `T5.pair.reopt_formula.{iii,v}` and `T5.pair.const_recorded.{iii,v}` (the
    reproduction of the pair cells).
- **Cells added outside T5:** the other 241 added cells are T6.
- **T5 footnotes:** two changed, notes 1 and 3. The other T5 footnotes, the caption, the convention line and the row
  structure are unchanged.
  - **Note 1:** the (v) and no-TV definitions are shown as in the table above.
  - **Note 3**, v1: "Re-optimised: the settled run with TV out of the objective; (iii) and (v) add plan constants to it
    (their credit does not depend on the state of health). x0's value without TV is read from its (i) record."
  - **Note 3**, v2: "Re-optimised: the settled run with TV out of the objective. (iii) and (v) add a plan constant to
    it, because their credit does not depend on the state of health: ΔF_c(re-optimised) = ΔF_noTV(re-optimised) +
    [ΔF_c(fixed dispatch) − ΔF_noTV(fixed dispatch)], where the added term equals −(TV_c(x) − TV_c(y)); x0 holds no
    storage, so its credit is 0. The same formula reproduces the pair cells (checked). (ii) is not formed: its credit
    depends on the state-of-health path. x0's value without TV is read from its (i) record."
- **Rendered T5 row "ΔF(n5_y2030_p1_e4 − x0), re-optimised":**
  - v1: `−182,404.11 E · improver | — | — | −234,464.53 E · improver | — | −131,812.11 R · improver`
  - v2: `−182,404.11 E · improver | — | −338,071.73 R · improver | −234,464.53 E · improver | −390,132.16 R · improver | −131,812.11 R · improver`
- **T1, T2, T4 and the common constants are unchanged.** Checked in the generator: no added, removed or changed cell
  outside T5/T6. T1/T2 rows, captions, conventions and footnotes are identical, and so are the T4 captions and
  footnotes.

### 4. Reproduction gate: 154/154 PASS

The gate has two parts:
- the 107 v1 entries, unchanged and still passing;
- 47 new T6 entries against `P5_15_S56_DISCOUNT_REPRICING_REPORT.md`.

How the new entries check:
- **Table lines** are rebuilt from the generator's cells in the report's own format. Each must appear verbatim in the
  report.
- **Single values** use v1's rule: the value is found verbatim in the report, and the generator's value formatted at
  that precision gives the same text.

| what | report text (abbreviated) | entries | result |
|---|---|---|---|
| §4 table, 12 lines: I, gross, TV, F, ΔF, value, value/I, value/I gross-only | e.g. `\| 0 % \| n5_y2030_p1_e4 \| 1,042,994.32 (**> B**) \| 886,050,069.18 \| 68,735.50 \| 887,024,328.00 \| **−273,784.85** \| 1,316,779.17 \| 1.2625 \| 1.1966 \|` | 12 | pass ×12 |
| Value − I = −ΔF (8 plan-rates; the report prints ΔF) | −60,019.66 … −22,747.99, negated | 8 | pass ×8 |
| n5 − unit ΔF | −213,765.19 / −160,552.50 / −109,521.65 / −81,752.59 € | 1 | pass |
| bars | x0 13.31 €, unit 12.86 €, n5 45.23 € | 1 | pass |
| pair bars | unit − x0: 26.17 € at 2 %, at most 31.90 €; n5 − x0: 58.54 € at 2 %, at most 71.36 € | 2 | pass ×2 |
| terminal step / threshold | x0 1.5e-4, unit 9.2e-5, n5 5.2e-4 | 1 | pass |
| break-even rates | r\* = 3.335 %; crosses at 9.52 % | 2 | pass ×2 |
| budget | I(n5_y2030_p1_e4; 0 %) = 1,042,994.32 € > B = 1,000,000 € | 1 | pass |
| §2 TV / I inputs | 1,042,994.32 (I undiscounted); 317,957.01; disc_T 1 / 0.743015 / 0.481017 / 0.315242; 208,198.72; SoH_T 0.77428, residual 0.99043 MWh | 5 | pass ×5 |
| §4 decomposition table, 8 lines | e.g. `\| n5 − x0, 0 % \| 1,042,994.32 \| −68,735.50 \| +8.78 \| −611,082.79 \| −636,969.66 \| −273,784.85 \|` | 8 | pass ×8 |
| 2 % network split | unit − x0: TSO −63.1 / −32.1 / −15.0 k€; n5 − x0 2030: TSO −150.4, DSO5 −151.6, DSO7 −115.1, DSO9 −136.4 k€; 2035: TSO −82.9, DSO5 −171.1, DSO7 −100.0, DSO9 −168.5 k€ | 3 | pass ×3 |
| smallest \|ΔF\| | n5 − x0 at 8 % (22,748 €) and unit − x0 at 2 % (21,852 €) | 1 | pass |
| §1 ΔF at 2 % | −182,404.11; −21,851.61 | 2 | pass ×2 |

The full list, with each entry's report sha256, is in `tables.json` → `reproduction`. No discrepancy between D2's JSON,
D2's report and the generator was found.

### 5. Checks: 185/185

These are the 100 v1 checks plus 85 new ones. The new checks cover:
- **D2 output integrity:** `all_pass`, 115/115, guards 0, pickle 0, rates, production rate = r.
- **Instance identity:** the T1 records (eval dirs), with F at 2 % equal to T1.
- **Per plan and rate:** F = I + gross − TV. ΔF, Value, Value − I and value/I equal D2's recorded values; Value − I = −ΔF.
- **Budget:** I_within_budget = (I ≤ B); exactly one plan-rate above B.
- **Classes and band:** every |ΔF| ≥ R + band.
- **Aux cells:** n5 − unit equals D2; the decomposition closes to ΔF within 1e-4 €.
- **Break-even and signs:** roots and signs agree with D2.
- **T5 corrections:** the checks of Found §2.
- **Predecessor:** v1 is tracked and clean; the diff is confined to T5/T6; T1/T2/T4 text is unchanged.

## Not confirmed

- **D2 report values not reproduced:**
  - §1: the gate error magnitudes (2.4e-7 … 5.1e-36 €) and the 4-dp figure −182,404.1097. These are D2's own gate,
    not table quantities. The 2-dp ΔF values are reproduced.
  - §2: model parameters (f = 1, floor = 0, soh_min 0.70, rlf 0 / 1/3, H = 15). They come from production's code and
    the case file, not from T6 cells.
  - §3: the old-table values (0.905 / 0.823 / …, 277.1 / 253.5 / …). They are not compared, by ruling; T6 note 5
    states only that they are a different instance.
- **The separability premise for x0 was not re-inspected.** T6 note 1 says it was "inspected, not exhaustively
  verified", sourced to D2's Not confirmed item 1 and Planner ruling 1. I did no further model inspection.
- **The (iii)/(v) re-optimised n5 − x0 values rest on two things:**
  - the R-conv identity, which holds because the (iii)/(v) credit does not depend on the SoH. The Advisor verified it;
    `phase2x_notv_v1_predictions.json` states it;
  - x0's no-TV value being its (i) record, as for the existing no-TV cell. No x0 no-TV run exists.

  I did not re-derive the identity. I checked numerically that the constant equals −TV_c(n5) as recorded in
  `tv_repricing_v1`, and that the formula reproduces both R-conv pair cells exactly.
- **T3 is not built.** No `degr_ladder_2x_v1*_eval/` exists (D1d). The stub refuses (tested).
- **The generator still has no separate test suite.** Its evidence is the internal checks, the reproduction gate, the
  refusal runs and the dry runs listed under Changed.
