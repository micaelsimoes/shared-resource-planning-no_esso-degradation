# P5.15 S56 — Manuscript number audit (zero solves, read-only on the manuscript)

Worker report, 2026-12-03. The order came from the author and was relayed by the Planner. It asked for every number in the
abstract, highlights, Results (Section 4), Conclusions and Numerical Record, and every number in the methods and appendices
that states a setting or a measured value. Each was checked against tables v4 and the committed records. The order also
asked for the base of the relative differences at main.tex:2258.

## Blocked on Planner

None blocks the audit. The rows below need a ruling by the author or the Planner. Each lists the options; none is applied,
because the manuscript is read-only.

1. **HSL version (main.tex:2209, "HSL~2.2.3"): not in records.** "2.2.3" is the `COINHSL_VERSION` of the ThirdParty-HSL
   build wrapper. It is read from `/usr/local/include/coin-or/hsl/CoinHslConfig.h`, which is outside the repository, and it
   appears only in report prose. The committed record of the HSL installation is
   `data/SRP1/Results/P515S53/w159_closing_reads/w159_closing_reads.json`. That record names the HSL source as
   **coinhsl-2023.11.17** (the CoinHSL.v2023.11.17 binary archive; `libcoinhsl.2.dylib` current version 5.5.0).
   Options:
   - (a) write "CoinHSL 2023.11.17", which the committed record supports;
   - (b) keep "2.2.3" and commit a zero-solve provenance record of the header;
   - (c) drop the version.
2. **"at one point" (main.tex:2159): not in records.** No committed artefact records the block, scenario or hour of the
   110–124 kW maximum. Only the maximum and the ω-RMS of the TN–DN P mismatch are recorded, overall and per DN. This was
   Decision 1, option (b), of `P5_15_S56_MANUSCRIPT_PASS_ANSWERS.md`, and it was not done. Options:
   - (a) drop "at one point";
   - (b) locate the maximum with a zero-solve read of the preserved SP artefacts. This would be a new task, and it is not
     certain the artefacts hold the per-point data.
3. **The `[X]` placeholders** are at main.tex:153 (abstract), main.tex:174 (highlights) and highlights.tex:14. The nearest
   recorded quantity is 20.93 % (T3: (429,742.17 − 339,808.62) / 429,742.17). It is already quoted as "21 %" in the
   Results (l. 1541) and the Conclusions (l. 1772). The abstract says "of storage" where the T3 number is for the
   reference unit; highlights.tex:14 already says "reference unit".

## Changed

Nothing is committed in the Overleaf clone `manuscript/6a67305f25e8348fb71380c3/`. It is still at HEAD
`c4003d29168977cf5c0c369cb0fd9f59ceec12e2`, and its only untracked file is `.DS_Store`. The audited files are unchanged
(main.tex sha256 `8ef11e70f533f1cc30c55c3b20943138d1698cdc101c9c514abd02c50b278164`, highlights.tex sha256
`931bf2e316f75b65a2ef45777c86934c73e6eaf980049285ee5e3af50fea29ed`). The other .tex files were hashed but not audited;
their hashes are in `manuscript_hashes.json`.

New files, committed by filename:

- `p515_s56_ms_number_audit.py` (sha256 `d6ed5e8a…afc7`). A zero-solve, stdlib-only script:
  - it extracts the tokens, joins them to the mapping, resolves the records, assigns verdicts and writes a NEW directory;
  - `SolveProfileGuard(permitted=())` is installed before any other import and verified at 0, and `pickle.load` and
    `pickle.loads` are blocked;
  - it refuses to run if the output directory exists, if the clone HEAD is not c4003d2, or if an audited file differs from
    the HEAD blob;
  - JSON is written through `gate_result_io`.
- `p515_s56_ms_number_audit_mapping.json` (sha256 `79b79dcb…faf5`), the hand-built mapping. It has one entry per token id
  (`file:line:col`). Each entry either excludes the token with a category or maps it to a record id, with the written
  unit, the scale, the comparison and a note.
- `p515_s56_ms_number_audit_records.json` (sha256 `9006f322…3349`), the hand-built record definitions: 376 records. Each
  record names one of:
  - a tables-v4 cell (the cell's own source or formula is carried into the output);
  - a JSON pointer;
  - a JSONL row;
  - an xlsx cell;
  - a code line;
  - a case-file aggregate;
  - a formula over other records (the formula text is kept);
  - `none`, together with where it was searched.
- `data/SRP1/Results/P515S56/ms_number_audit_v1/`, containing `audit_table.csv` (all 735 tokens), `audit_table.md` (the
  541 audited rows, then the excluded tokens), `mapping_resolved.json`, `manuscript_hashes.json` and `audit_summary.json`.
- The stdout/stderr logs `…/ms_number_audit_v1_stdout.log` and `_stderr.log` (stderr is empty), and
  `…/ms_number_audit_v1_manifest_sha256.json` (sha256 `cab8da15…bee6`) with its own logs. The manifest records that all
  49 inputs are unchanged and that the script is equal to the one that ran.

Every input the audit read is either git-tracked and equal to its HEAD blob, or appears in a committed manifest. The
summary check `inputs_committed_or_manifested` is True.

**Objective convention** (stated on every table):
- EUR figures are total discounted cost at 2 % over the 15-year horizon.
- Tables v4 use F = I + gross_operational_cost(K) − TV(K), with K = 300, R = 10,000 € and a 3 k€ band. ΔF is relative
  to x0 unless stated otherwise.
- The benchmark rows (l. 1382–1421 and 1760) are Q of the SRP1 single-scenario instance at 1× (pre-S56 W101,
  `report_v3.json`).
- The B.2 central differences are e_b = Q_b − w_b C_central, in € of discounted cost of one block. For the benchmark
  realization they are € per day.

**Sections and policy.** The scope is fixed by line ranges taken from the LaTeX structure at c4003d2 (the `SECTIONS`
constant in the script):

| Section | Lines | Policy |
|---|---|---|
| Abstract | 140–157 | all |
| Highlights (main.tex) | 169–175 | all |
| highlights.tex | 1–17 | all |
| Nomenclature | 198–356 | settings |
| 1 Introduction | 357–424 | settings |
| 2 Framework | 425–1183 | settings |
| 3 Case Study | 1184–1365 | settings |
| 4 Results | 1366–1749 | all |
| 5 Conclusions | 1750–1786 | all |
| Appendix A | 1787–2217 | settings |
| Appendix B.1 | 2218–2247 | all |
| Appendix B.2 | 2248–2262 | all |

**The author's "Appendix C (Numerical Record)" is subsection B.2** (`\label{app:results_record}`, l. 2248–2262). The
LaTeX has appendices A and B only.

**Rounding rule.**
- "match": the record is exactly the written value (relative difference ≤ 1e-9).
- "rounding": half-up on the absolute value, at the decimals as written, gives the written value with the same sign. For a
  number written as n × 10^e, the precision is the units of 10^e.
- "mismatch": neither of the above.
- The order names k€, % and h for rounding. The test is applied to every unit, and rounding rows in other units are
  counted separately below, so a stricter reading can be applied without re-running.

**Exclusion rule.** 194 of the 735 tokens are excluded, each with a named category:

| Category | Count | What it covers |
|---|---|---|
| E1_markup | 39 | layout parameters, `\addtocounter`, `2\tabcolsep` |
| E2_xref | 49 | citation years, figure files and widths, supplementary labels |
| E3_math_index | 24 | exponents and indices |
| E3_math | 44 | formula constants: (1+r), 2S^ref, k+1, 365 in a definition, x = 0 |
| E4_identifier_or_index | 11 | digits joined to identifiers |
| E5_noquant | 27 | number words that state structure or a definition, not a setting or measured value |

Examples of E5_noquant: "one network model per year and day", "two channels", "three local copies", "the two plans
reported as one set", "one test system", "one euro". Each excluded token is listed in `audit_table.md` with its category
and a note.

## Found

### Mismatches and not-in-records rows (all of them)

| Location | As written | Record value | Source | Verdict | Suggested text |
|---|---|---|---|---|---|
| main.tex:2159 (App. A) | "root-mean-square value … is 2.6–**3.9**~kW" | 3.847 kW (n5_y2030_p1_e4); the other two are 2.558 (x0) and 2.560 (n7) | `sp2x_v1/campaign_s56sp2x_v2_n5_y2030_p1_e4/evals/14a5eaa4967780c4_n5_y2030_p1_e4_sp2x/per_cycle_record.jsonl`, cycle 300, `/scenario_mismatch_p_rms_mw` (0.0038470 MW) | mismatch | "2.6–**3.8**~kW" |
| main.tex:2259 (App. B.2) | "agree within **0.13**~€ per day" | max \|diff\| = 0.1245 € (Spring); Summer −0.0161, Autumn −0.0010, Winter −0.0108 | `data/SRP1/Results/P515S55/central_check/run_v1/central_check_results.json` `/days/<day>/primary/diff_eur` | mismatch (true as an upper bound; the record rounds to 0.12) | "within **0.12**~€ per day" |
| main.tex:153 (Abstract) | "reduces the operating value of storage by **[X]**\%" | none (placeholder); nearest recorded value 20.93 % | T3: (`T3.value.no_ageing` − `T3.value.baseline`) / `T3.value.no_ageing` | not in records | "…of the reference unit by **21**\%" (as l. 1541 and 1772) |
| main.tex:174 (Highlights) | "removes **[X]**\% of the reference unit's operating value" | as above | as above | not in records | "removes **21**\%…" |
| highlights.tex:14 | "removes **[X]**\% of the reference unit's operating value" | as above | as above | not in records | "removes **21**\%…" |
| main.tex:2159 (App. A) | "settles at 110–124~kW at **one** point of the DN connected at node~5" | no committed location of the maximum | searched: the three SP `per_cycle_record.jsonl`; git grep `argmax\|max_location` in `sp2x_v1` (only `argmax_rms_block` of the scenario-deviation dispersion, not the TN–DN mismatch); pass-answers Decision 1 (b) | not in records | drop "at one point", or record the location (Blocked item 2) |
| main.tex:2209 (App. A) | "HSL~**2.2.3**" | no committed record of 2.2.3 as an HSL version; the committed record is coinhsl-2023.11.17 | searched: git grep `coinhsl` and `2.2.3` over tracked files. The `2.2.3` hits in JSON are manuscript section numbers and a pandas version. `w159_closing_reads.json` holds coinhsl-2023.11.17 | not in records | "CoinHSL 2023.11.17", or commit a header provenance record (Blocked item 1) |

The values next to the 3.9 are correct as written:
- 110 and 124 kW (`scenario_mismatch_p_max_mw` 0.110138 / 0.124372 / 0.110145 MW);
- 2.6 kW;
- 2.2 k€ (largest pairwise difference of `priced_residual_pr` at cycle 300: 2,172.78 €);
- node 5 (`scenario_mismatch_by_dn` argmax).

### Counts

Over all audited tokens: **541 audited — 360 match, 174 rounding, 2 mismatch, 5 not in records**. 194 tokens are excluded.

| Section | match | rounding | mismatch | not in records | audited |
|---|---|---|---|---|---|
| Abstract | 9 | 2 | 0 | 1 | 12 |
| Highlights (main.tex) | 5 | 1 | 0 | 1 | 7 |
| Highlights (highlights.tex) | 5 | 1 | 0 | 1 | 7 |
| Nomenclature | 1 | 0 | 0 | 0 | 1 |
| 1 Introduction | 1 | 0 | 0 | 0 | 1 |
| 2 Framework (methods) | 6 | 4 | 0 | 0 | 10 |
| 3 Case Study | 124 | 22 | 0 | 0 | 146 |
| 4 Results | 137 | 126 | 0 | 0 | 263 |
| 5 Conclusions | 11 | 3 | 0 | 0 | 14 |
| Appendix A (coordination) | 24 | 5 | 1 | 2 | 32 |
| Appendix B.1 (search settings) | 24 | 0 | 0 | 0 | 24 |
| Appendix B.2 (Numerical Record) | 13 | 10 | 1 | 0 | 24 |

Of the 174 rounding rows, 124 are in the order's units: k€ 95, % 20, h 9. The other **50** are in other units:

| Unit | Rows | Examples |
|---|---|---|
| k€/MVA | 10 | cost table and weighted value (Table 2, l. 1273–1289) |
| k€/MWh | 10 | cost table and weighted value (Table 2, l. 1273–1289) |
| EFC/day | 6 | 0.85, 1.23, 1.35 |
| fraction | 5 | 0.80, 0.89, 0.70, 0.83 |
| M€ | 4 | 90.9, 1.27, 0.94, 1.04 |
| MWh | 3 | 0.09, 0.80, 0.63 |
| kW | 3 | 110, 124, 2.6 |
| cycles | 2 | k_e 35,851 |
| GWh | 2 | 808.3, 0.7 |
| EUR | 2 | 16.7, 114.7 |
| rel | 2 | 2×10⁻⁷, 2×10⁻⁶ |
| GB | 1 | about 16 |

Each of these rounds correctly at its written precision.

### Rows that match only under a stated reading

All of these are recorded in the `note` column. They are not mismatches, and the Planner may want them stated.

- **l. 1447, "misses … at three times by more than 200 k€".** This is a bound. It holds for the selected plan (238.0 k€)
  and the 1.25 MVA plan (255.0 k€). It does not hold for the reference unit, which is also a reduction at 3×: its line
  misses by 55.5 k€. The 9-node plan has no 2× value.
- **l. 1383, 77.2 % and 22.8 %.** This is the split **by agent**: TSO 70,166,588.06 € and DSOs 20,730,020.34 €
  (W130 `/task1/totals/benefit_price_taker`). The text says "TN generation costs / DN flexibility costs".
- **l. 1384, 808.3 → 0.7 GWh.** These use the non-negative part of curtailment, which is the manuscript's definition. The
  net values are 808.2 and 0.66 GWh.
- **l. 1541, "a further 11 %".** The base is the no-aging value (10.82 %). Relative to the cycling-only value the step is
  12.0 %.
- **l. 1698, "at least 3.3 %".** The record (3.3352 %) is the fixed-operation root, which is a lower bound on the
  re-optimised break-even.
- **l. 2209, Pyomo 6.9.5.** The source is `data/SRP1/Results/P510/provenance.json` (2026-09-09, canonical environment). It
  is not recorded per S56 run.
- **l. 2209, IPOPT 3.14.18.** The source is the banner line sampled by `ms_accounting` (from a `step3_central_v1` log).
- **l. 2252, M2 Max, 12 cores, 32 GB.** These were read by `ms_accounting` on 2026-12-03, not at run time.
  32 GB = hw.memsize / 2³⁰ = 32 GiB.
- **l. 2253, "about 16 GB".** This is the mean SP peak child RSS, 16.46 GB (1e9 bytes). The three runs are 16.41 / 16.45 /
  16.51 GB, which is 15.28–15.37 GiB.
- **l. 1113 and 2253, EV walls of 2.0–2.7 h.** These are the 63 settled K = 300 EV evaluations. Exit-depth EV evaluations
  took 0.55–1.39 h.

The full table is in `data/SRP1/Results/P515S56/ms_number_audit_v1/audit_table.md`. It lists each audited row with its
location, value as written, record value in the written unit, rounded value, verdict, record id, source (path and key
path, or formula) and note. The same data with token columns and contexts is in `audit_table.csv`. Record provenance,
including the sha256 of each source and the source or formula of each tables-v4 cell, is in `mapping_resolved.json`.

### Base of the relative differences (main.tex:2258)

**The base is the centralized (AC OPF) cost of the same block, block-weighted and discounted: e_b / (w_b · C_central).**
This is identical to the per-day difference divided by the per-day central cost. The numerators come from
`data/SRP1/Results/P515S56/step4_calib_v2/calib_evaluation_20261130T082247.json`
(sha256 `20d4b064…7a23`), field `/instances/{A,B}/blocks/<block>/decision/terminal/e_b`:
- instance A, block 2025|Winter: e_b = 16.709 €, ADMM at cap 140;
- instance B, block 2035|Summer: e_b = 114.740 €, ADMM at cap 320.

| Candidate base | A: base (€) | A: ratio | B: base (€) | B: ratio | Rounds to 2e-7 / 2e-6 |
|---|---|---|---|---|---|
| w_b · C_central of the same block (`/instances/A/blocks/2025\|Winter/w_b_C_central_eur`, `/instances/B/blocks/2035\|Summer/w_b_C_central_eur`) | 79,710,848.83 | **2.096e-7** | 57,114,972.23 | **2.009e-6** | **yes** |
| per day: (e_b/w_b) / (w_b_C_central/w_b) (w_b = 455 and 373.26) | 175,188.68 | 2.096e-7 | 153,017.21 | 2.009e-6 | yes (identical) |
| instance total, sum of w_b C_central over the instance's blocks (B includes the merged-only 2025\|Summer, 84,481,740.87) | 79,710,848.83 | 2.096e-7 | 141,596,713.10 | 8.10e-7 | no |
| full-horizon F(x0), EV 1× (tables v4 `T1.F.1.0.x0`) | 665,242,478.81 | 2.51e-8 | 665,242,478.81 | 1.72e-7 | no |

As a cross-check, `ms_accounting_v1/ms_accounting.json` `/item9_central/calibration_v5/blocks/{A|2025|Winter, B|2035|Summer}/e_b_cap_rel`
gives 2.0962e-7 and 2.0089e-6, the same values. Both quantities are € of discounted total cost in the settlement-excluded
convention. The 16.7 and 114.7 € match the record by rounding.

### Unexpected findings (not acted on)

1. **main.tex:2244** says: "At twice the data-based prices, none of the screened plans was classified as worse at the
   stopping-rule depth, so all evaluations at this price level were continued directly to 300 cycles." The accounting
   (`ms_accounting.json` `/families/ev2x_phase_v2/summary/by_depth/exit/n`) records **21 exit-depth 2× evaluations**
   (child wall 0.95–1.39 h) beside 20 settled evaluations in phase v2, and 11 settled evaluations in the v3 continuation
   (`/families/ev2x_phase_v3/summary/by_depth/settled/n`). The number in the sentence (300) matches.
   Whether its wording fits the 21 exit-depth evaluations is a reading for the Planner. This audit does not judge the
   sentence's logic.
2. **One audit note was corrected before commit.** The first generation of the output directory carried a mapping note for
   l. 1447 with two wrong values: "254.9" for the 1.25 MVA plan (the record is 255.0) and "55.6" for the reference unit
   (the record is 55.5). Those output files were mine, uncommitted, uncited and minutes old. I removed them, corrected the
   note, and regenerated `ms_number_audit_v1` with the same script, records and verdicts. No verdict changed. In the same
   pass I removed from three record descriptions some context I had not re-verified: the IPOPT banner counts, the launch
   counts for memory, and a characterisation of `priced_residual_pr`.

## Not confirmed

- **"one point" (l. 2159).** Where I looked is given in the table above. The preserved SP artefacts were not searched for
  per-hour mismatch data; that would be a new task.
- **The HSL source version as built.** `w159_closing_reads.json` records coinhsl-2023.11.17 and a `libcoinhsl` hash. I did
  not re-read the system library or header, other than an informational read of `CoinHslConfig.h` stored under
  `system_file` in the records output.
- **Per-run IPOPT and Pyomo versions** for all 110 S56 evaluations were not re-read. The audit uses one sampled IPOPT
  banner and the P5.10 Pyomo provenance.
- **Hardware at run time.** The values are as read on 2026-12-03.
- **Semantic claims** were not tested beyond the number itself: "remains preferred", "is unresolved", "every unsuccessful
  poll is completed". Examples: "80 exceeds the largest neighbourhood" is checked only as 80 (cap) and 75 (largest
  neighbourhood) separately; "three physical limits" counts the three gated keys in the frozen mapping.
- **Numbers outside the scoped sections** were not audited: the remaining .tex files (hashed only), figure contents,
  supplementary material, bibliography.
