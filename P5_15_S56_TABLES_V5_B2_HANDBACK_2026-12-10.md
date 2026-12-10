# P5.15 S56: tables v5 and the Appendix B.2 accounting, handback to the Expert and the Author (2026-12-10)

From the Planner. This closes the Expert's decision on handback `87919bf1`:
- tables v5 from existing frozen records, with the reporting rule applied without exception;
- the record-based Appendix B.2 accounting.

No solves were run. No pre-existing value changed. The manuscript and the supplement were not edited.

Evidence:
- `P5_15_S56_MANUSCRIPT_TABLES_V5_REPORT.md`
- `P5_15_S56_B2_ACCOUNTING_REPORT.md`
- `P5_15_S56_T5FILL_RESULT_REPORT.md`

**Price labels.** The manuscript labels 0.5× / 0.75× / 1× / 1.5× correspond to record levels 1.0 / 1.5 / 2.0 / 3.0. Record identifiers keep the old labels.

**Objective (every table).**
- F = I + gross(K) − TV(K), € of total discounted planning cost (2 %), terminal-credit convention (i), settled at K = 300.
- R = 10,000 €.
- **Reporting class:** a difference within ≈ 3 k€ of R is unresolved.
- **Frozen-classifier class:** shown separately.

## Decisions needed (author)

1. **Appendix B.2, l. 2275.** The records support both forms, because the definitions are identical across blocks.
   - **(i) Updated:** "The study comprised 114 evaluations in 32 runs, using 111.1 h of computing time on a Mac Studio with an Apple M2 Max processor (12 cores, 32 GB)."
   - **(ii) Scoped:** "The study comprised 110 evaluations in 30 runs, using 106.6 h of computing time on a Mac Studio with an Apple M2 Max processor (12 cores, 32 GB); the later completion of Table 5 added four evaluations to 300 cycles in two runs (4.4 h)."
   - **Planner: (ii).** It keeps the original campaign's record intact and reports the completion separately, as the Expert asked.
   - Supplement S7 l. 5 ("110 evaluations of the study") follows the choice in v8.
2. **Display conventions in tables v5:**
   - plans are written "1 MVA/4 MWh, node 5, 2030";
   - no storage is written 𝟎 inside expressions and "no storage" as a whole cell;
   - T1…T6 are captioned Tables 5…10, as at `9698d54`.

   **Planner: accept.** Use "no storage" throughout if 𝟎 does not render in your tooling.
3. **Notation left as the tables define it** (TV, gross, F_noTV, TV_c, K, k\*): converting it to C^Salvage / ΔQ is your choice.
4. **Manuscript text.** These are proposals only and have not been applied (see Found).
   - Table 5 cells and footnote.
   - l. 1475–1477 and l. 1766.
   - An optional node-9 row in Table 6.

## Blocked on the author

- **Push:** `843df78e` … `a1c81680`, plus this report's commit.
- **Nothing is running or queued.** No further runs without your named order.
- **Supplement v8 stays queued** until the manuscript structure and reference mapping settle. Its scope:
  1. the scenario Π against the interface-only diagnostic;
  2. the screening step against the cost range;
  3. the new price labels;
  4. the Table 5 completion evaluations and comparisons (S7/S8);
  5. S7's evaluation count made consistent with Decision 1;
  6. the Expert's 1× distinction.

## Changed

| commit | content |
|---|---|
| `34b439f9` | Expert ruling 1(a) recorded |
| `755feb4f` | tables generator `--v5` mode; the v4 path is unchanged |
| `965c2915` | `data/SRP1/Results/P515S56/manuscript_tables_v5/` (`tables.json` `157e683f…`, `tables.md` `99bc607e…`, v4 reproduction comparisons) and the manifest `53de5dce…` |
| `e83aabf8` | `p515_s56_ms_accounting_v2.py` and `ms_accounting_v2/` (68/68 checks; v1 reproduces) |
| `a1c81680` | tables v5 report, TASKS |

**What was not touched:** tables v4, the supplements v1–v7, the manuscript, and every production, driver and evaluator file.

## Found

### Tables v5

**Checks.**
- Checks: 269/269.
- Reproduction against the reports: 214/214.
- v4 regenerates identically except for its run-metadata lines (head, time, script hash).

**Preservation.**
- All 546 non-null v4 values are bitwise identical in v5. The Planner re-checked the 433 float cells independently.
- Cell diff v4 → v5: 4 filled, 45 added, 19 display-only, 0 removed.

**Separate classifications.** Frozen-classifier and reporting classes are separate fields or columns throughout. No text calls the three 1× plans "equivalent" or "one set" (asserted).

**Table 5, ΔF against no storage (k€):**

| plan | 0.5× | 0.75× | 1× | 1.5× |
|---|---|---|---|---|
| 0.25 MVA/1 MWh, node 7, 2025 | +78.7 | +36.6 | −21.9 | −83.3 |
| 1 MVA/4 MWh, node 5, 2030 | **+238.5** | +49.6 | −182.4 | −408.4 |
| 1.25 MVA/4 MWh, node 5, 2030 | **+254.3** | +61.5 | −179.7 | −407.2 |
| 1 MVA/4 MWh, node 9, 2030 | **+248.0** | +60.9 | **−169.6** | −391.1 |
| lowest | no storage | no storage | 1 MVA/4 MWh, node 5, 2030 | same |

- New cells are in bold. No dash remains.
- **At 0.5×, the two node-5 converter sizes:** resolved, +15.8 k€.
- **At 0.5×, node 9 against node 5:** unresolved, +9.5 k€.

**The 1× alternatives (Table 6), per the Expert's ruling:**

| comparison | ΔF (€) | V(x, x′) (€) | reporting class | frozen classifier |
|---|---|---|---|---|
| 1.25 MVA/4 MWh, node 5 − selected plan | +2,668.08 | 1,386.16 | unresolved (\|ΔF\| < R) | unresolved |
| 1 MVA/4 MWh, node 9 − selected plan | +12,789.24 | 512.69 | unresolved (within 3 k€ of R) | worse |
| 1 MVA/4 MWh, node 9 − 1.25 MVA/4 MWh, node 5 | +10,121.16 | 1,120.69 | unresolved (within 3 k€ of R) | worse |

- **Selected plan:** 1 MVA/4 MWh at node 5, 2030. It is search-selected and numerically lowest.
- **Converter alternative:** within R, indistinguishable at the stated resolution.
- **Node-9 alternative:** not resolved; its excess over R is below the reporting band.

**Proposed manuscript text (not applied).**
- **Table 5.**
  - In the 0.5× column, enter +238.5 / +254.3 / +248.0 for the three 4 MWh plans.
  - In the 1× node-9 cell, enter −169.6.
  - Delete the dash footnote.
- **l. 1475–1477.**
  > "This converter alternative is therefore indistinguishable from the selected plan at the stated resolution. The same 1 MVA, 4 MWh unit at node 9 costs 12.8 k€ more than the selected plan and 10.1 k€ more than its converter alternative; these differences exceed R by less than the variation between repeated evaluations, so the choice of node remains unresolved. The selected plan has the lowest evaluated cost."
  - This reuses the manuscript's own rule sentence at l. 1149, verified at `9698d54`.
- **l. 1766.**
  > "The investment budget determined its installation year; its 1.25 MVA converter alternative was indistinguishable at the stated resolution, and the same unit at node 9 was 12.8 k€ more costly, a difference too close to R to be resolved."
- **Optional Table 6 row for node 9:** I 944.7, ΔQ −1,063.2, C^Salvage 51.1, ΔF −169.6 k€.
  - ΔQ is arithmetic on two committed cells, not a generator cell.
  - There is no node-9 run without the credit, so the no-credit column is "—".
- **l. 1436 (1.5×):** unchanged. Node 9 is resolved worse there (+17.3 k€).

### Appendix B.2 accounting

**What "110 evaluations in 30 runs, 106.6 h" counts** (source `ms_accounting_v1`, `ee5cf065`):
- **Run:** one launch.
- **Computing time:** the sum of launch wall times, not of per-evaluation time (251.6 h).
- **Included:** the scenario-set runs (3 runs, 57.0 h) and the degradation ladder of 2026-12-03, which ran before the count was made.
- **Not included:** the zero-solve discount repricing, the pre-S56 static benchmark, and the centralised comparisons. Those are read from their reports only.

**Record-based blocks** (`ms_accounting_v2`):

| block | runs | evaluations (stopping-rule / 300-cycle) | computing time (launch h) | evaluation h |
|---|---|---|---|---|
| (a) original study, as published | 30 | 110 (44 / 66) | 106.6 | 251.6 |
| (b) later solve work not in (a) | 0 | 0 | 0 | 0 |
| (c) Table 5 completion | 2 | 4 (0 / 4) | 4.4 | 9.0 |
| total | 32 | 114 (44 / 70) | 111.1 | 260.6 |

- **(a)** reproduces the committed v1 exactly.
- **(c)** comes from the launch records (8,451.6 s and 7,420.3 s), bracketed by the queue log.
- **The no-storage comparators of (c) were reused, not re-run.**
- **l. 2276 ("2.0–2.7 h", "up to five") stays true** with (c) included.

## Not confirmed

- **Block (b) = 0 is scoped.** The search covered evaluation and launch records under `data/`, working-directory names, and git additions since `ee5cf065`. Work that wrote nothing under `data/`, and other branches, were not searched.
- **Table numbering.** Tables 5–10 assume no table is added before Table 5 after `9698d54`.
- **Rendering.** `tables.md` was not rendered in a viewer, and 𝟎 was not checked. Cells containing "|ΔF|" break markdown columns in v4 and v5 alike (cosmetic).
- **Comparator roots were not replayed.** They were verified by record hash, evaluation key and their v4 cells, bitwise.
