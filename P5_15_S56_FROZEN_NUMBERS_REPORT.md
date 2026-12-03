# P5.15 S56 — numbers frozen: degradation ladder, discount repricing, manuscript tables (2026-12-03)

For the author and the Expert, from the Planner. This closes the author's order of 2026-12-03:
- the degradation ladder (D1);
- the zero-solve discount repricing (D2);
- the six manuscript tables (D3).

**The tables:** `data/SRP1/Results/P515S56/manuscript_tables_v3/tables.md` (sha256 `dba82295…`).
- Every cell is read from a committed evaluation artefact, with path, sha256 and key path recorded in `tables.json`, or is computed by a formula stored there.
- Checks 225/225. Reproduction 175/175 against the reports.

**Objective convention (every table):** F = I(x) + gross(K) − TV(K), € of total discounted planning cost (2 %).
- gross is settlement-excluded in full.
- TV is convention (i).
- Settled at K = 300.
- R = 10,000 €, and differences within ≈ 3 k€ of R are reported unresolved.

## Decisions needed

1. **(Expert) T6 reporting form: discount rates at fixed operation, read one-sided.**
   - Each plan's 2 % settled operation is re-weighted at 0/5/8 %. Since only objective weights change, the fixed-operation F(r) is an upper bound on each plan's re-optimised F(r).
   - x0 holds no storage, so it separates by year and day, and its re-weighting is exact. Hence ΔF(x − x0) at fixed operation bounds the re-optimised ΔF from above.
   - Consequences:
     - The selected plan beats x0 at every rate, and keeps doing so after re-optimisation.
     - The unit's losses at 5/8 % are one-sided.
     - The unit's 3.335 % break-even is a lower bound.
   - The separability premise for x0 was inspected, not exhaustively verified.
   - This is the method of the earlier discount row (Addendum 28), extended to a 2030 investment and to TV.
   - **Planner: confirm.**
2. **(Author) Residual technical wording in the displayed table text — editorial.**
   - Internal plan pointers and ruling attributions are removed from the display and kept in `tables.json`.
   - Still displayed:
     - code identifiers: `gross_operational_cost` (T5), `aa_enabled`, `e_EV` (T4);
     - the cross-reference `tab:res_year_ladder` (T6);
     - "recorded in tables.json" (T1);
     - method-stage names ("phase search", "candidate confirmation").
   - Options:
     - (a) rephrase in the manuscript pass — numbers untouched;
     - (b) a v4 emit now (zero solves, ≈ 15 min).
   - **Planner: (a).**
3. **(Author) T3 row labels.**
   - The rows are "cycling and calendar ageing (case file)", "cycling ageing only" and "no ageing".
   - The word "baseline" is avoided, per the Expert's 2× wording rule.
   - **Planner: keep.**

## Blocked on the author

- **Push**: all commits since the last push, listed under Changed.
- **Nothing is running or queued.** No further runs without your named order.
- Free disk: 24 GiB.

## Changed

| commit | content |
|---|---|
| `d536c7d7` | author decisions of 2026-12-03 recorded; final order D1–D3 |
| `864a1b37` | D2: `p515_s56_discount_repricing.py`, `discount_repricing_v1/` |
| `df727f28`, `3b8d68db` | D1a: ladder wrapper `p515_s56_degr_ladder.py` (driver pilot path, `model_variant` per entry), checks, evaluator, tests; spec **`5303388a`** |
| `cbdeb20c` | D1b: predictions, recorded before launch |
| `c636748f` | evaluator check scoped per arm. The no-ageing arm's D row is D ≡ 0 by design; the first run failed only this check; no value changed |
| `51a23c50`, `4bdb46f5` | D1d: supplement, evidence (91 files committed, 3,825 hash-recorded), `P5_15_S56_DEGR_LADDER_RESULT_REPORT.md` |
| `f5921d5d`, `3e3f4a11`, `87b462ee`, `74f9cdc5` | D3: `p515_s56_manuscript_tables.py`; tables v1 (T1, T2, T4, T5), v2 (+T6, T5 fixes), v3 (+T3, display-text cleanup) |

There are no production, harness, driver or formulation changes.

## Found

### 1. Degradation ladder at 2× (T3; reference unit n7_y2025_p0.25_e1, EV, settled)

| ageing | Value € | Value − I € | class vs x0 | EFC/day | AE | min SoH | floor binds |
|---|---|---|---|---|---|---|---|
| cycling + calendar (case file) | 339,808.62 | +21,851.61 | improver | 0.8528 | 0.7975 | 0.7000 | 2035 |
| cycling only | 386,319.21 | +68,362.20 | improver | 1.2297 | 0.8863 | 0.8290 | never |
| no ageing | 429,742.17 | +111,785.16 | improver | 1.3497 | 1.0000 | 1.0000 | never |

- **Steps:**
  - calendar fade costs 46.5 k€ (bar 65 €);
  - cycling ageing costs a further 43.4 k€ (bar 105 €).
- **Ageing roughly halves the unit's margin twice over.** The unit pays under every ageing setting at 2×.
- **Without the floor binding, the unit cycles about 45–58 % more:** EFC/day 1.23–1.35 against 0.85.
- **Run health:**
  - The run took 2.36 h. Both arms certified (k* 123 / 124), terminal step ≤ 1.13e-4 of threshold.
  - Cycling only had 3 network maxIterations, all recovered at tier 1 (two Optimal, one TSO "Acceptable").
  - 0 ESSO events, solve identity held.
- **TV is numerically zero in every row,** so Value is the same with or without the credit.

**Predictions (recorded before launch):**

| id | prediction | outcome |
|---|---|---|
| M | both arms settle at K = 300, no unrecovered failure | **held** |
| S1 | cycling only ≥ case file − 3 k€ | **held** (+46.5 k€) |
| S2 | no ageing ≥ cycling only − 3 k€ | **held** (+43.4 k€) |
| Q1 | cycling-only margin in [30, 80] k€ | held (68.4) |
| Q2 | no-ageing margin in [50, 115] k€ | held (111.8) |
| Q3 | both improvers | held |
| Q4 | cycling-only min SoH in [0.84, 0.91], floor not binding | **failed** (0.8290; floor not binding held) |
| Q5 | EFC/day ≥ 0.8228; AE | held |
| Q6 | TV = 0 | held |
| Q7 | 2.3–3.1 h, ≤ 3.5 GiB, 4.4–5.5 GiB | held (2.355 h, 2.85 GiB, 5.21 GiB) |

- **On Q4** (recorded, non-stopping): the basis assumed the baseline's cycling rate (≈ 0.85 EFC/day). Without calendar fade the unit cycles at 1.23, so it ends 2035 lower. No result depends on Q4.
- **On the magnitudes:** both margins came in near the top of their ranges. The steps are about twice the old 1× steps, which belong to a different instance and are not compared.

### 2. Discount rate at 2× (T6; fixed operation; ΔF vs x0, €)

| r | reference unit | selected plan n5_y2030_p1_e4 |
|---|---|---|
| 0 % | −60,019.66 | −273,784.85 ‡ |
| 2 % | −21,851.61 | −182,404.11 |
| 5 % | +23,837.35 § | −85,684.30 |
| 8 % | +59,004.61 § | −22,747.99 |

- § one-sided (Decision 1).
- ‡ I(0 %) = 1,042,994.32 € > B: not admissible to a 0 % search.
- The unit's break-even is 3.335 % at fixed operation, a lower bound.
- The selected plan's closed-form root is at 9.52 %, off the grid.
- The gate at 2 % reproduces every settled F to ≤ 3.6e-7 €.

### 3. The other four tables (unchanged numbers, now in final form)

| table | content |
|---|---|
| T1 price ladder | 1× x0 ("data-based"), 1.5× x0, 2× and 3× n5_y2030_p1_e4. Storage enters between 1.5× and 2×; no interpolated break-even. |
| T2 selected plan | {n5_y2030_p1_e4, n5_y2030_p1.25_e4} is one indistinguishable set (+2,668.08 €). The no-TV row gives −131,812.11 € against x0. The 2025 equivalent costs 1,271,828.03 € > B, so the timing is budget-limited. |
| T4 SP vs EV | within-model ΔF only (−162,979.62 / −182,404.11; unit −10,027.43 unresolved / −21,851.61), plus the decomposition. No SP − EV level difference appears. |
| T5 TV conventions | (i)–(v) and no-TV. The re-optimised ΔF(n5 − x0) under (iii) and (v) are now filled: −338,071.73 / −390,132.16 €, each inside its printed bracket. |

## Not confirmed

- **x0's separability by year and day.** Inspected, not checked row by row; this is T6's premise.
- **The mechanism of TV ≈ 0 for the unit.** Observed in every model and row; not read from the code.
- **Why the ladder steps are this large.** Not diagnosed.
- **The launcher's exit code.** Recorded only in your Terminal echo, not in an artefact.
- **Limitations to state in the manuscript** (author, 2026-12-03):
  - independence of the price and operation scenario families;
  - the scenario-common storage schedule (no wait-and-see bracket).
- Evidence:
  - `P5_15_S56_DEGR_LADDER_RESULT_REPORT.md`;
  - `P5_15_S56_DISCOUNT_REPRICING_REPORT.md`;
  - `P5_15_S56_MANUSCRIPT_TABLES_REPORT.md`, `_V2_REPORT.md`, `_V3_REPORT.md`;
  - `P5_15_S56_SP_REPORT.md`.
