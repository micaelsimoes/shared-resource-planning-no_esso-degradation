# P5.15 S56 D3 v4 emit — manuscript tables v4: two display rulings applied, every value identical to v3 (zero solves)

Worker, 2026-12-03. Order: TASKS.md "D3 v4 emit" (commit `fefd1673`). Output: `data/SRP1/Results/P515S56/manuscript_tables_v4/`.
The predecessor is v3 (`manuscript_tables_v3/tables.json`, sha256 `691e8d7d…16130`, commit `74f9cdc5`). v1–v3 were not
touched.

**Objective convention, for every table** (unchanged from v3): F = I(x) + gross(K) − TV(K), € of total discounted
planning cost at the 2 % discount rate; gross is the operating cost with the interface settlement excluded in full; TV
is the terminal-value credit under convention (i); settled at K = 300. T3: Value = gross(x0) − gross(x) + TV(x),
Value − I = −ΔF(x − x0). T6: F(r) at rate r with operation fixed at the settled 2 % evaluations.

## Blocked on Planner

None. Two wording choices inside the named notes are mine and are listed under Found, "Wording choices", in case you
want them phrased differently (a one-line edit and a v5 emit).

## Changed

- **`69780ced`**: `p515_s56_manuscript_tables.py`, schema `p515_s56_manuscript_tables_v4` (script sha256 `e2d00748…`).
  - **T6, Expert ruling.** A positive fixed-operation ΔF vs x0 (only n7_y2025_p0.25_e1 at 5 % and 8 %) now displays
    `not established (fixed operation)` instead of `worse §`. The cell **value** stays `worse` (the face-value
    `report_class` output, as in v3); the cell carries a new non-displayed field `display_rule` stating why. The §
    marker is retired, since no cell carries it any more.
  - **T6 note 1.** The break-even is stated "at least 3.3 %". The figure is `floor(10 r*)/10` of the sourced root
    r* = 3.335206… % (`T6.be.unit_minus_x0.pct`, unchanged in `tables.json`); the formula is recorded as
    `FORMULAS['T6_break_even_display']` and in note 1's `footnote_sources`, and a check asserts floor ≤ r* and that it
    reads 3.3.
  - **T6 note 6.** The class sentence no longer refers to the § marker and states the "not established" display.
  - **T3, author's labels.** `T3_ROW` = "Cycling and calendar aging" / "Cycling aging only" / "No aging". Column header
    `ageing` → `aging`; caption and notes 1, 3, 4, 6 relabelled with the "aging" spelling; "case file" / "case-file"
    removed from T3's displayed text.
  - **Provenance.** T3 and T6 each carry a new `display_rulings` entry in `tables.json` (source: TASKS.md `fefd1673`).
    T3's `instance` dict is keyed by the row label, so its keys follow the new labels (contents unchanged).
  - **Predecessor checks restated for v4** (`predecessor_record`): no cell added or removed; every cell value
    identical; the only changed cells are the two T6 class cells, display alone, `worse §` → the ruling text; every table
    keeps aux cells, note count, cleanup provenance and rows (T3 labels mapped v3 → v4), columns identical except
    `V4_COLUMN_EDITS` (T3 column 0); every text field equals v3's under the declared `V4_TEXT_EDITS`, each edit's old
    text occurring exactly once; v3's text already carries no `TEXT_CLEANUP` entry.
  - **New checks in the run** (literal strings, not module constants): T6 unit class at 5 and 8 % reads exactly
    `not established (fixed operation)` in the cell and in the rendered row; at 0 and 2 % `improver`; n5_y2030_p1_e4
    `improver` at every rate; T6 displayed text has no `§`, no `worse`, no `3.335`, and contains `at least 3.3 %`; T3
    rendered rows carry the three labels exactly, and T3's displayed text has no `ageing`, `case file` or `case-file`.
- **This commit.** `manuscript_tables_v4/tables.json` (sha256 `026cd620…c9111`), `tables.md` (`a7e34f7c…f1b8bd`); manifest
  `manuscript_tables_v4_manifest_sha256.json` (`c1344707…95067`: 5 output files, 44 inputs, all unchanged, script sha256
  equal); four logs (stdout `db0990ae…`, manifest stdout `b05aa1c5…`; both stderr logs 0 B); this report.
- **Run.** Attached, from committed code at `69780ced`. Exit 0 for both calls. Checks **232/232** (v3: 225; v4 removes
  the v3-specific predecessor checks and adds the v4 ones), reproduction **175/175** (same entries as v3), all ok True;
  zero solves: guard counts all 0, verify(0) = [], pickle 0, no production module imported.

```
python -u p515_s56_manuscript_tables.py --out data/SRP1/Results/P515S56/manuscript_tables_v4 \
    --predecessor data/SRP1/Results/P515S56/manuscript_tables_v3/tables.json \
    > data/SRP1/Results/P515S56/manuscript_tables_v4_stdout.log 2> data/SRP1/Results/P515S56/manuscript_tables_v4_stderr.log
python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v4 \
    > data/SRP1/Results/P515S56/manuscript_tables_v4_manifest_stdout.log \
    2> data/SRP1/Results/P515S56/manuscript_tables_v4_manifest_stderr.log
```

## Found

### Required checks, against the order

| order's check | outcome |
|---|---|
| every cell VALUE in v4 equals v3 | **held**: 593 cells in each, same ids, 0 value differences (generator check, and re-verified independently of the generator by loading both `tables.json`) |
| only display labels/text of the named cells and notes differ | **held**: cell diff below; text diff confined to T3 caption, column header, row labels, notes 1/3/4/6 and T6 notes 1/6 |
| no displayed text contains "baseline" | **held** (check on the rendered tables) |
| T6 unit 5/8 % class cells read exactly "not established (fixed operation)" | **held** (cell display and rendered row) |
| reproduction gate passes as in v3 | **held**: 175/175, the same 175 entries |

### Cell diff against v3

| | count | which |
|---|---|---|
| cells added | 0 | — |
| cells removed | 0 | — |
| cells whose value changed | 0 | — |
| cells changed | 2 | `T6.class.5.n7_y2025_p0.25_e1`, `T6.class.8.n7_y2025_p0.25_e1`: `display` `worse §` → `not established (fixed operation)`; new non-displayed field `display_rule`; `value` `worse`, `one_sided` True, formula and operands unchanged |

Table-level, non-cell fields that differ from v3: T3 `caption`, `columns`, `rows` (labels only; cell ids identical),
`footnotes` 1/3/4/6, `instance` (keys = new labels), `display_rulings` (new); T6 `footnotes` 1/6, `footnote_sources`
(note 1 gains the break-even formula entry), `display_rulings` (new). T1, T2, T4 and T5 are identical to v3 in every
field.

### Text diff against v3 (every change; `tables.md`)

| table | field | v3 | v4 |
|---|---|---|---|
| T3 | caption | "… under three ageing settings …" | "… under three aging settings …" |
| T3 | column 1 header | `ageing` | `aging` |
| T3 | row 1 label | cycling and calendar ageing (case file) | Cycling and calendar aging |
| T3 | row 2 label | cycling ageing only | Cycling aging only |
| T3 | row 3 label | no ageing | No aging |
| T3 | note 1 | "Ageing settings. Cycling and calendar ageing (case file): cycling-ageing calibration C2 … Cycling ageing only: … No ageing: no capacity fade …" | "Aging settings. Cycling and calendar aging: cycling-aging calibration C2 … Cycling aging only: … No aging: no capacity fade …" |
| T3 | note 3 | "(cycling ageing only against the case-file ageing; …) … (no ageing against cycling ageing only; …)" | "(cycling aging only against cycling and calendar aging; …) … (no aging against cycling aging only; …)" |
| T3 | note 4 | "three ageing settings" | "three aging settings" |
| T3 | note 6 | "The earlier ageing table" | "The earlier aging table" |
| T6 | class, 5 % and 8 %, n7_y2025_p0.25_e1 | worse § | not established (fixed operation) |
| T6 | note 1 | "its positive values at 5 and 8 % (§) are one-sided … ; its fixed-operation break-even rate, 3.335 %, is a lower bound on the re-optimised one." | "its positive values at 5 and 8 % are one-sided … ; its break-even rate is at least 3.3 % (the fixed-operation break-even is a lower bound on the re-optimised one)." |
| T6 | note 6 | "… on the fixed-operation ΔF vs x0 (§: one-sided, note 1). …" | "… on the fixed-operation ΔF vs x0; where that ΔF is positive it is one-sided (note 1), and the class is "not established (fixed operation)". …" |

All other text in all six tables is byte-identical to v3 (checked field by field under `V4_TEXT_EDITS`).

### Wording choices (mine, inside the named notes)

1. **The § marker is retired.** The ruling's exact cell text leaves no cell carrying §, so I removed "(§)" from T6
   note 1 and rewrote note 6's parenthesis instead of leaving a dangling reference.
2. **T3 note 1 drops "(case file)"** with the label. It no longer says that the first row is the case-file setting;
   it gives that row's parameters (C2, k, φ_cal 0.985, minimum SoH 0.70). Mid-sentence references in note 3 use lower
   case ("cycling and calendar aging").

### T3 as emitted (`tables.md`)

*Table 3. Value of the reference storage unit n7_y2025_p0.25_e1 (0.25 MVA / 1 MWh at node 7, installed 2025) against x0 under three aging settings, expected-profile model at 2× (reference case), settled at K = 300.*

Objective convention: F = I(x) + gross(K) − TV(K), € of total discounted planning cost (discount rate 2 %); gross = operational cost with the interface settlement excluded in full; TV = terminal-value credit, convention (i) (remaining-life fraction × SoH headroom); settled at K = 300 ADMM cycles; R = 10,000 €; differences within ≈ 3 k€ of R are reported "unresolved". Value = gross(x0) − gross(x) + TV(x); Value − I = −ΔF(x − x0).

| aging | Value, € | Value − I, € | class vs x0 | EFC/day (PV-weighted) | AE (PV-weighted) | min SoH | floor binds |
|---|---|---|---|---|---|---|---|
| Cycling and calendar aging | 339,808.62 | +21,851.61 | improver | 0.8528 | 0.7975 | 0.7000 | 2035 |
| Cycling aging only | 386,319.21 | +68,362.20 | improver | 1.2297 | 0.8863 | 0.8290 | never |
| No aging | 429,742.17 | +111,785.16 | improver | 1.3497 | 1.0000 | 1.0000 | never |

Notes:

1. Aging settings. Cycling and calendar aging: cycling-aging calibration C2, k = 35,851 (k = N·D/(−ln R) with N = 10,000 cycles at depth of discharge 0.8 to retention 0.8), calendar retention φ_cal = 0.985 per year, minimum SoH 0.70. Cycling aging only: the same calibration and minimum SoH, φ_cal = 1 (no calendar fade). No aging: no capacity fade (degradation fixed at zero, φ_cal = 1, SoH = 1). The rows differ from each other only in these settings: same plan, instance, flexibility price (2×), terminal-value convention and K.
2. TV(K) of n7_y2025_p0.25_e1 is numerically zero in every row (−5.06e-36, −2.47e-35 and 7.29e-39 €, in row order), so Value is the same with and without the terminal credit.
3. Value = gross(x0) − gross(x) + TV(x) against the settled x0 evaluation at the same price level; Value − I = −ΔF(x − x0), the margin over the investment cost I = 317,957.01 €. Classes at R = 10,000 € with the 3 k€ band; the resolution bars of the differences against x0 are at most 101.18 €. Steps of the ladder: +46,510.59 € (cycling aging only against cycling and calendar aging; bar 65.05 €) and +43,422.96 € (no aging against cycling aging only; bar 105.14 €). Every evaluation settled at K = 300 with its terminal step at most 1.52e-4 of its stopping threshold.
4. x0 holds no storage: its built model is identical under the three aging settings (checked on the storage operators' models and over two ADMM cycles), so one settled x0 evaluation is the reference of every row.
5. EFC/day: equivalent full cycles per day, average daily throughput / (2 × rated energy); AE: available energy / rated energy; both PV-weighted over the 2025, 2030 and 2035 blocks with weights 1/1.02^(y − 2025). min SoH: the lowest end-of-block state of health; floor binds: the first block year whose end-of-block SoH is at the minimum SoH (0.70), "never" if none.
6. The earlier aging table (data-based prices, 1×, the model before the present formulation) is a different instance and is not compared with these rows.

### T6 as emitted (`tables.md`)

*Table 6. Total planning cost of x0, the reference unit n7_y2025_p0.25_e1 and the selected plan n5_y2030_p1_e4 at four discount rates, with ΔF against x0, the value of storage (Value), its margin over investment (Value − I) and value/I; expected-profile model at 2×, operation fixed at the settled 2 % evaluations.*

Objective convention: F(r) = I(x; r) + gross(r) − TV(r), € of total discounted planning cost at rate r; gross = operational cost with the interface settlement excluded in full; TV = terminal-value credit, convention (i); 2× reference case, expected-profile (EV) model; operation fixed at the settled 2 % evaluations (K = 300); the production rate is 2 %, the other rates are a sensitivity; ΔF = F(x) − F(x0) at the same rate.

| r | plan | I, € | gross, € | TV, € | F, € | ΔF vs x0, € | class | Value, € | Value − I, € | value/I |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 % | x0 | 0.00 | 887,298,112.85 | 0.00 | 887,298,112.85 | — | — | — | — | — |
| 0 % | n7_y2025_p0.25_e1 | 317,957.01 | 886,920,136.18 | 0.00 | 887,238,093.19 | −60,019.66 | improver | 377,976.67 | +60,019.66 | 1.1888 |
| 0 % | n5_y2030_p1_e4 | 1,042,994.32 ‡ | 886,050,069.18 | 68,735.50 | 887,024,328.00 | −273,784.85 | improver | 1,316,779.17 | +273,784.85 | 1.2625 |
| 2 % | x0 | 0.00 | 812,007,610.45 | 0.00 | 812,007,610.45 | — | — | — | — | — |
| 2 % | n7_y2025_p0.25_e1 | 317,957.01 | 811,667,801.83 | 0.00 | 811,985,758.84 | −21,851.61 | improver | 339,808.62 | +21,851.61 | 1.0687 |
| 2 % | n5_y2030_p1_e4 | 944,672.09 | 810,931,605.74 | 51,071.49 | 811,825,206.34 | −182,404.11 | improver | 1,127,076.20 | +182,404.11 | 1.1931 |
| 5 % | x0 | 0.00 | 721,840,525.00 | 0.00 | 721,840,525.00 | — | — | — | — | — |
| 5 % | n7_y2025_p0.25_e1 | 317,957.01 | 721,546,405.35 | 0.00 | 721,864,362.35 | +23,837.35 | not established (fixed operation) | 294,119.66 | −23,837.35 | 0.9250 |
| 5 % | n5_y2030_p1_e4 | 817,213.34 | 720,970,690.31 | 33,062.95 | 721,754,840.70 | −85,684.30 | improver | 902,897.64 | +85,684.30 | 1.1048 |
| 8 % | x0 | 0.00 | 652,399,282.82 | 0.00 | 652,399,282.82 | — | — | — | — | — |
| 8 % | n7_y2025_p0.25_e1 | 317,957.01 | 652,140,330.42 | 0.00 | 652,458,287.43 | +59,004.61 | not established (fixed operation) | 258,952.40 | −59,004.61 | 0.8144 |
| 8 % | n5_y2030_p1_e4 | 709,844.41 | 651,688,358.73 | 21,668.30 | 652,376,534.83 | −22,747.99 | improver | 732,592.39 | +22,747.99 | 1.0320 |

Notes:

1. Fixed operation: each rate re-weights the settled 2 % evaluation of each plan — dispatch, interface flows, storage throughput, state-of-health path and terminal state of health are held at the 2 % record; only the discount weights of the operating cost, the investment cost and the terminal credit change. The rate enters the operating problem only through objective weights (the budget row constrains the plan, not its operation), so the 2 % operation is feasible at every rate and F(r) at fixed operation is an upper bound on each plan's re-optimised F(r). x0 holds no storage: its operation separates by year and representative day, so its reweighting is exact. ΔF(x − x0) at fixed operation therefore bounds the re-optimised ΔF from above: n5_y2030_p1_e4 − x0 is negative at every rate and remains negative after re-optimisation; n7_y2025_p0.25_e1 − x0 is negative at 0 and 2 % and remains negative there; its positive values at 5 and 8 % are one-sided and do not establish the sign after re-optimisation; its break-even rate is at least 3.3 % (the fixed-operation break-even is a lower bound on the re-optimised one). The separability premise for x0 (no constraint row couples years or days) was inspected, not exhaustively verified. The bound refers to a global re-optimisation; the 2 % operation is the settled ADMM iterate, not an exact optimum.
2. ‡ I(n5_y2030_p1_e4; 0 %) = 1,042,994.32 € > B = 1,000,000 € (case file): the plan is not admissible to a search at 0 %; it is priced here at fixed operation as ordered. Every other entry has I(r) ≤ B.
3. n5_y2030_p1_e4 − x0 keeps its sign on the grid; its closed-form fixed-operation ΔF(r) crosses zero at 9.52 %, outside the grid (fixed operation).
4. Value = gross(x0) − gross(x) + TV(x) = I − ΔF, so Value − I = −ΔF; value/I = Value / I(r). I(r) is discounted from the installation year (constant in r for the 2025 unit; (1 + r)^−5 for the 2030 plan); TV(r) depends on r only through the terminal discount (1 + r)^−15.
5. The discount-rate rows of the earlier manuscript table (tab:res_year_ladder, panel (b)) are a different instance — single scenario, data-based prices (1×), the objective before the present formulation — and are not compared with these rows. The definition of Value is the same; for n5_y2030_p1_e4, installed in 2030, I(r) is discounted from 2030 and Value includes TV(r).
6. Classes at R = 10,000 € with the 3 k€ band, on the fixed-operation ΔF vs x0; where that ΔF is positive it is one-sided (note 1), and the class is "not established (fixed operation)". Every |ΔF| exceeds R + 3 k€; the conservative resolution bars of the differences are at most 71.36 € (n5_y2030_p1_e4 − x0) and 31.90 € (n7_y2025_p0.25_e1 − x0).

### Check sensitivity (scratchpad only, not committed)

Before the committed run I confirmed the new checks fail when they should. I ran the generator in-process with one
mutation at a time, writing to the session scratchpad:

- removing the T3 note 6 entry from `V4_TEXT_EDITS` → FAIL "every text field equals … under V4_TEXT_EDITS";
- display `worse` for the one-sided cells → three FAILs (T6 note 6 text; literal class check; T6 "no worse" check);
- a T3 label `No ageing` or `No aging (x)` → FAIL on the literal T3 label check.

The first version of the T6 class check compared against the module constant, so the display mutation passed it. I
then made the class and label checks compare literal strings before committing `69780ced`.

## Not confirmed

- **The manuscript's own wording.** I did not check it against the new T3 labels or the T6 "at least 3.3 %" text. I
  did not look in the Overleaf source.
- **The face-value class value.** The two one-sided T6 cells keep `value: "worse"` in `tables.json`; only the display
  follows the ruling. The order required unchanged values. If a downstream reader takes the cell value rather than the
  display, it reads "worse". The `display_rule` field and T6 `display_rulings` record why the two differ.
- **"Aging" spelling outside T3.** T6 and the other tables keep their British spellings (for example
  "re-optimisation"). The order limited the spelling change to T3's displayed text; nothing else was checked.
