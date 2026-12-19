# P5.15 S56 D3 part 3 — manuscript tables v3: T3 built, manuscript-facing text cleaned (zero solves)

Worker, 2026-12-03. Order: TASKS.md D1d → D3 part 3. Output: `data/SRP1/Results/P515S56/manuscript_tables_v3/`. The
predecessor is v2 (`manuscript_tables_v2/tables.json`, sha256 `78baf0af…85bb4`).

**Objective convention, for every table.**

- F = I(x) + gross(K) − TV(K), in € of total discounted planning cost at the 2 % discount rate.
- gross is the operating cost, with the interface settlement excluded in full.
- TV is the terminal-value credit under convention (i).
- Every table is settled at K = 300.
- For T3: Value = gross(x0) − gross(x) + TV(x), and Value − I = −ΔF(x − x0).

## Blocked on Planner

1. **T3 row label (your decision).** The order named the first row "baseline". I used "cycling and calendar ageing
   (case file)" instead. The generator has a standing check, "no table text uses the word 'baseline'", from the 2×
   "reference case, never baseline" wording rule recorded in the generator header. A "baseline" row would fail that
   check. The other rows are "cycling ageing only" and "no ageing".
   - Option (a): keep my label.
   - Option (b): name another label, at the cost of a one-line edit and a v4 emit.
   - Recommendation: (a).
2. **Displayed text I left unchanged (your call).** The order named internal plan references and ruling attributions,
   and I removed all of those. The items below are not plan, step or addendum identifiers, so I left them as they were:
   - T1 note 6: "recorded in tables.json" (a file reference).
   - T6 note 5: "tab:res_year_ladder" (a LaTeX label of the earlier manuscript table).
   - T5 note 1: `gross_operational_cost` (a code identifier).
   - T4 note 4: `aa_enabled false` and `e_EV`.
   - Method-stage names: "phase search" (T1 note 5); "candidate confirmation" (T2 note 4; T5 row 5); "departs at
     ladder" (T5 row 5).
   - T3 note 1: "calibration C2". This is the label you gave, and the D1b predictions basis uses it.

   Each can be rephrased in a v4 if you want that.

Nothing else is blocked. Numbers are frozen as emitted. Per the order, the next step is to stop and report to the
author.

## Changed

- **`87b462ee`**: `p515_s56_manuscript_tables.py`, schema `p515_s56_manuscript_tables_v3`.
  - **T3 builder.** It replaces the refusing stub. Its inputs:
    - `degr_ladder_2x_eval_v2/degr_ladder_eval.json` (sha256 `3c1688c8…`);
    - `degr_ladder_2x_d1d_supplement_v1/degr_ladder_supplement.json` (`706f6830…`);
    - D1a `degr_ladder_2x_checks_v1/models.json`, for the per-row φ, D-row form, k and floor, and for x0's identity
      under the variants;
    - the D1b predictions file, which is the source of the label C2.

    All of these are committed (`4bdb46f5`, `3b8d68db`, `df727f28`).
  - **`TEXT_CLEANUP`.** It removes six substrings from the displayed titles, captions, conventions and notes, and
    records each removed attribution in that table's `provenance` in `tables.json`.
  - **`DEF_CUTS`.** Extended for the T5 (v) and no-TV definitions. Their cells keep the recorded source text as their
    value.
  - **New check.** No displayed text matches `INTERNAL_REF_PATTERNS`: Expert, ruling, Planner, Addendum, `plan vN`,
    `section N`, TASKS, `step X`, `D1`–`D3`, `Wnnn`.
  - **Predecessor diff.** Restated for v3 (detailed below). The v1 → v2 checks remain recorded in v2's `tables.json`.
- **This commit.** It holds:
  - `manuscript_tables_v3/tables.json` (`691e8d7d…`) and `tables.md` (`dba82295…`);
  - the manifest `manuscript_tables_v3_manifest_sha256.json` (`636de972…`): 5 output files, 44 inputs, all unchanged,
    script sha256 equal;
  - the four stdout/stderr logs (both stderr logs are 0 B);
  - this report.
- **Run.** Attached, from committed code at `87b462ee`. Exit 0.
  - checks **225/225**;
  - reproduction **175/175** (v2's 154 plus 21 for T3);
  - all ok True;
  - zero solves: guard verify(0) = [], pickle 0, no production module imported.

```
python -u p515_s56_manuscript_tables.py --out data/SRP1/Results/P515S56/manuscript_tables_v3 \
    --predecessor data/SRP1/Results/P515S56/manuscript_tables_v2/tables.json > ..._v3_stdout.log 2> ..._v3_stderr.log
python -u p515_s56_manuscript_tables.py --manifest data/SRP1/Results/P515S56/manuscript_tables_v3 > ... 2> ...
```

## Found

### T3 as emitted (`tables.md`)

**Table 3.** Value of the reference storage unit n7_y2025_p0.25_e1 (0.25 MVA / 1 MWh at node 7, installed 2025)
against x0 under three ageing settings. Expected-profile model at 2× (reference case), settled at K = 300.

| ageing | Value, € | Value − I, € | class vs x0 | EFC/day (PV-weighted) | AE (PV-weighted) | min SoH | floor binds |
|---|---|---|---|---|---|---|---|
| cycling and calendar ageing (case file) | 339,808.62 | +21,851.61 | improver | 0.8528 | 0.7975 | 0.7000 | 2035 |
| cycling ageing only | 386,319.21 | +68,362.20 | improver | 1.2297 | 0.8863 | 0.8290 | never |
| no ageing | 429,742.17 | +111,785.16 | improver | 1.3497 | 1.0000 | 1.0000 | never |

Notes, as emitted (abridged here; full text in `tables.md`):

1. Ageing settings for each row:
   - case file: calibration C2, k = 35,851 (N·D/(−ln R), with N = 10,000, D = 0.8, R = 0.8), φ_cal 0.985, minimum SoH
     0.70;
   - cycling only: the same calibration and minimum SoH, with φ_cal = 1;
   - no ageing: no capacity fade (D = 0, φ_cal = 1, SoH = 1).

   The rows differ only in these settings.
2. TV(K) is numerically zero in every row: −5.06e-36, −2.47e-35 and 7.29e-39 €. Value is therefore the same with and
   without the credit. No mechanism is asserted.
3. Value and Value − I are defined in this note. It gives the classes at R with the 3 k€ band, the bars against x0
   (≤ 101.18 €), the ladder steps (+46,510.59 €, bar 65.05 €; +43,422.96 €, bar 105.14 €), and the terminal step
   (≤ 1.52e-4 of threshold).
4. x0 holds no storage, and its model is identical under the three settings. One settled x0 serves every row.
5. Definitions of EFC/day, AE (PV-weighted, 1/1.02^(y−2025)), min SoH and floor binds.
6. The earlier ageing table (1×, the model before the present formulation) is a different instance and is not
   compared.

**Provenance** (in `tables.json`):

- Every money and ageing cell is a source cell `{path, sha256, key_path}` into `degr_ladder_eval.json`, for example
  `/table[2]/value_i` and `/table[2]/EFC_per_day_pv`.
- Value − I is a formula cell, checked equal to the evaluator's margin and to −ΔF_set within 1e-6 €.
- The class is `report_class(ΔF_set)`, checked equal to the frozen settled classifier's class.
- k is a formula cell, checked equal to the D1a k within a relative 1e-12.
- The ladder steps are formula cells, checked against the supplement within 1e-6 €.
- Instance identity is checked: the case-file row and x0 are the very records T1 reads at 2× (same eval dirs, same
  F_set), and the case-file ΔF_set equals the 2× ladder value with float equality.
- `instance` lists the four eval keys and record sha256.

### Cell diff against v2

| | count | which |
|---|---|---|
| cells added | 100 | all `T3.*` |
| cells removed | 0 | — |
| cells changed | 2 | `T5.def.no_tv`, `T5.def.v_remaining_life_plus_converter`: **display only** (value and source unchanged) |

The two display changes:

- `T5.def.no_tv`: "… gross_operational_cost (section 3a.4(a))" → "… gross_operational_cost".
- `T5.def.v_remaining_life_plus_converter`: "remaining life plus converter residual (plan v4.1 section 3a.2 convention)"
  → "remaining life plus converter residual".

**T1, T2, T4, T5, T6.** Every value and source cell is identical to v2, including the T5 `.def` cells' values. Columns,
rows, aux cells and the number of notes are identical (checked). The text fields that changed are listed below. Each
equals v2's text with the `TEXT_CLEANUP` substrings removed, and the generator checks that no other text changed.

| table | field | removed text (now in `provenance`) |
|---|---|---|
| T1, T2, T4, T5 | convention line | "(Expert ruling 3, 2026-11-29)" |
| T1 | note 1 | "(Expert ruling 1, 2026-11-29)" |
| T2 | note 1 | "(Expert ruling 4, 2026-11-29)" |
| T4 | note 1 | "(Expert-confirmed reporting form (i))" |
| T5 | note 1 | "(plan v4.1 section 3a.2 convention)", "(section 3a.4(a))" (through `DEF_CUTS`) |
| T6 | — | nothing removed (its text already carried no plan reference or attribution) |

T3 was written clean. Its convention line passes through the same cleanup, which is recorded in its provenance.

### Reproduction list

The 154 v2 entries for T1, T2, T4, T5 and T6 are unchanged, and all PASS. The 21 new T3 entries are checked against
`P5_15_S56_DEGR_LADDER_RESULT_REPORT.md`. Each is found verbatim and equals the generator's value at the report's
precision, and all PASS:

| cell | report text |
|---|---|
| Value: case file / cycling only / no ageing | 339,808.62 / 386,319.21 / 429,742.17 |
| Value − I | +21,851.61 / +68,362.20 / +111,785.16 |
| I | 317,957.01 |
| V_pair vs x0 | 48.57 / 71.80 / 101.18 |
| ageing-columns table lines (three) | EFC/day, AE, min SoH (5 dp), floor binds, per-block EFC/day and SoH_end, line by line |
| ladder steps and bars | +46,510.59 (65.05); +43,422.96 (105.14) |
| TV | −5.06e-36; "7.29e-39 / −2.47e-35" |
| terminal step / threshold, max | **1.52e-4** |
| k | 35,851.36 |

## Not confirmed

- **The manuscript's own wording.** I did not check it for consistency with the T3 labels, for example whether the
  manuscript names the calibration "C2". The label is taken from the D1b basis and from your order.
- **No mechanism in the notes.** The notes assert no mechanism for TV ≈ 0 or for the size of the ladder steps. Neither
  was verified, as stated in the D1d report.
- **Scope of the text check.** The internal-reference check is a pattern list. Displayed text outside those patterns
  (Blocked item 2) was reviewed by eye, not by rule.
