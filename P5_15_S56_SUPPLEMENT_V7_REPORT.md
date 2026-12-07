# P5.15 S56 — Supplement v7 (author's order of 2026-12-07): Table S12 locations in the paper's numbered form

Zero solves. The writer (`supp6_results.py`) and the generator (`gen_supplement.py`) ran under
`SolveProfileGuard(permitted=())`, verified at 0 solves and 0 process launches. `pickle.load` and `pickle.loads` were
blocked (0 / 0). The verifier ran on v2–v5 as in the v6 prerequisite. The measurement, sweep and scan scripts import
nothing from the project. They run Tectonic `--only-cached` or `git diff`, and nothing else.

Read only: the Overleaf clone (`git show` / `git diff` only; no checkout, no pull), `supplement_v1`–`v6`, tables v4,
the committed parts. TASKS.md and REVISION_CONTEXT.md were not touched.

## Blocked on Planner

Nothing blocks. One question and one reminder:

1. **l. 1438 at 6ecb61b also keeps the clause "the same plan remains the lowest-cost option".** At 3×, this clause
   states D34–D36 in words. It was already in l. 1437 at 15a7c1d, and the 15a7c1d record did not count it as a
   location of D34–D36; they are located only at the Table 5 "Lowest-cost plan" row. Ruling 3 adds the l. 1438 location
   to D34 only, for the new phrase "indistinguishable from its 1.25~MVA variant". I did that and nothing more.
   - Options:
     (a) keep it as built. D35 and D36 read "4.2, Table 5".
     (b) also add "4.2" to D35 and D36. This means two more `NUM_ADDED` entries with `cmp='none'`, a results_v4 part
     and a v8 build. The cost is about 30 min, zero solves.
   - Recommendation: (a). The clause is unchanged text, and adding it now would widen the record's scope beyond what
     6ecb61b changed.
2. **CSV forms (reminder, already flagged by the Planner to the author).** `S8_pairwise_comparisons.csv` keeps
   `where_in_paper` (subsection names) and `written_in_paper` at 15a7c1d. Examples are D34–D36 `node 5, 1 MVA`, and
   the l. 1438 location is absent. The CSVs are byte-identical to v6 (author item 3).

## Changed

**Commits.**
- `754695fe`: the writer, generator version 7 and `parts/results_v3/`.
- This report's commit adds `supplement_v7/`, `supplement_v7_prereq/`, `supplement_v7_evidence/`, the three
  `supp7_*.py` scripts and this report.

**Writer `manuscript_review/supp6_results.py`** (sha256 `20f1db4b…`). This is the first Worker's +288/−7 change
(`5fb3c761…`) with the following additions:
- **`NUM_ADDED['6ecb61b']`** is the l. 1438 location for D34 (id `F6.n5_y2030_p1.25_e4`). It is located once at
  6ecb61b, and the code checks that its anchor is absent at 15a7c1d.
  - It is declared `cmp='none'`, because no value is written.
  - Instead of a value, the code checks that the written class word "indistinguishable" equals D34's class.
  - The location appears in the S12 column only, in paper order. The D-numbering stays 15a7c1d's.
- **`S12_LAYOUT['6ecb61b']`** writes `\newgeometry{left=1.49cm,right=1.49cm,top=1in,bottom=1in}` before
  `\section{Pairwise comparisons}` and `\restoregeometry` after the table. The default path writes neither.
  - **Choice: the writer.** The layout goes where the S8 fragment is made, and v2–v6 stay byte-reproducible, because
    the generator's `supplement.tex` is unchanged.
  - The fragment-start check now reads past the layout line.
- **`S12_COLSPEC['6ecb61b']`**: `p{7.48cm}` / `r` / `p{1.91cm}` / `p{2.07cm}` / `p{3.10cm}`.
  - `\scriptsize` and `\tabcolsep` 2 pt are as in v6.
- **`compile_test`** now runs Tectonic `--only-cached`, so it makes no network fetch, and it loads `geometry` only
  when the layout is in force.
- **Checks:** 1049/1049 in v7 mode.
- **Default path** re-emits `parts/results_v2/` **12/12 byte for byte** with `--compile-test`. The stdout log differs
  only in its `git HEAD` line.

**Generator `manuscript_review/gen_supplement.py`** (sha256 `f49821ff…`):
- **`V_ASSEMBLY`**. Version 6 keeps its configuration: `results_v2`, references at `f836bf5`, v6's four expected
  references, and v6's stage string. Version 7 uses `inputs_v2` + `results_v3`, reads the title and references at
  `6ecb61b`, and its expected map adds S4 (`sec:supp-s4`, l. 2198) and S6/S7/S8 (`sec:supp-screening`,
  `sec:supp-record`, `sec:supp-pairs`, l. 2211).
- A v7-only check: every CSV is byte-identical to the predecessor's (v6 record sha256).
- **Checks:** 174/174.

**Commands** (`python` = `/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python`; all attached, both streams):
```
mkdir -p manuscript_review/supplement_v6_build/parts/results_v3/logs && python -u manuscript_review/supp6_results.py \
  --numbered-locations-at 6ecb61b --compile-test <scratch>/ct_r3_prod \
  > .../results_v3/logs/supp6_results_stdout.log 2> .../results_v3/logs/supp6_results_stderr.log   # exit 0, 1049/1049
for N in 2 3 4 5 6: python -u manuscript_review/gen_supplement.py --out-dir <scratch>/regen/vN --regenerate-version N \
  > manuscript_review/supplement_v7_prereq/regen_vN/gen_launch.log 2>&1                          # exit 0 x5
for N in 2 3 4 5: python -u manuscript_review/verify_supplement.py --supplement-dir manuscript_review/supplement_vN \
  --out-dir manuscript_review/supplement_v7_prereq/verify_vN > .../verify_vN/verify_launch.log 2>&1   # exit 0 x4
mkdir manuscript_review/supplement_v7 && python -u manuscript_review/gen_supplement.py --force-new-version \
  > manuscript_review/supplement_v7/gen_launch.log 2>&1                                        # exit 0, 174/174
python -u manuscript_review/gen_supplement.py --out-dir <scratch>/det7 --regenerate-version 7      # determinism
MEAS_ROWS_CSV=... python manuscript_review/supp7_measure_s12.py <s8.tex> <supplement.tex> <scratch> > <json>  # v7, v6
python manuscript_review/supp7_s12_width_sweep.py manuscript_review/supplement_v7/s8.tex \
  manuscript_review/supplement_v7/supplement.tex <scratch> manuscript_review/supplement_v7_evidence/s12_width_margin_sweep.json
python manuscript_review/supp7_changed_line_scan.py manuscript_review/supplement_v7_evidence/changed_line_scan_15a7c1d_6ecb61b.json
```
- The build command is the ordered one, unadapted.
- The determinism rebuild uses `--regenerate-version 7` and not `--force-new-version`. Once `supplement_v7/` exists,
  `--force-new-version` would mean v8.
- The sweep was moved to the background by the session harness after 180 s, not by me. It ran to completion
  (exit 0, 253 Tectonic measurements). Its stdout and stderr were captured.

**New scripts:**
- `manuscript_review/supp7_measure_s12.py` (`a7573fe1…`). This is the first Worker's scratch tool (`9c627561…`) with
  these additions:
  - `MEAS_GEOMETRY` (margin override);
  - the text width read after the table;
  - a strict build with `\hfuzz=0pt` in every p cell (LaTeX sets 0.5 pt there, which hides small overflows);
  - `MEAS_ROWS_CSV`.
- `manuscript_review/supp7_s12_width_sweep.py` (`65082d27…`) produces the width and margin evidence.
- `manuscript_review/supp7_changed_line_scan.py` (`54a837a6…`) performs the ruling 3 scan. It checks the declared
  verdicts against the located rows. A negative control was run on a perturbed copy (2/2 caught), which was not kept.

## Found

### Artefacts

| | path | size | sha256 |
|---|---|---|---|
| PDF | `manuscript_review/supplement_v7/supplement.pdf` | 366,025 B, **28 pages** (v6: 32) | `b981e947a886ded4dcf4a391be1560db44c3cb9b77cfbf0f1f75e4c22b2285db` |
| zip | `manuscript_review/supplement_v7/SRP1_supplement_v7_5982b57c.zip` | 12,424,331 B, 26 entries | `5982b57c916700a338040e3abdce2c5e99fe6caa08f132505d05c23f5e7fb534` |
| s8.tex | `manuscript_review/supplement_v7/s8.tex` | 16,306 B (v6 19,128) | `55455a50d2d6cef6f64f7b8cb8f06b57007ebcd4f6d9cf45315b316e14a0cb4d` |

- **The zip is byte-identical to v6's** (`5982b57c…`). Only the file name carries v7. Its entries are identical: the
  same 26 names in the same order, every entry byte-identical, and the same date, mode and compression.
  - The README is unchanged because the title is identical at 6ecb61b and f836bf5, and the "shown in" table numbers
    are unchanged.
  - The PDF is not in the zip.
- **S8 pages: v6 7 (pp. 26–32) → v7 3 (pp. 26–28).**
- The build had no overfull, no underfull box, no warning, no undefined reference, and no rerun.

### S12 layout (Planner ruling 1)

**Margins and widths.**
- Side margins on the S8 pages are **1.49 cm** (left = right); top and bottom are 1 in, unchanged.
  - `\textwidth` is 512.72 pt on the S8 pages and 452.97 pt elsewhere.
  - `\textheight`, `\topmargin`, `\headheight`, `\headsep` and `\footskip` measured equal before and after
    `\newgeometry`, and `\restoregeometry` restores 452.97 pt.
- Column widths:

| column | width | how it was set |
|---|---|---|
| Comparison | 7.48 cm | 7.47 cm gives a 4-line row |
| V or terms | 1.91 cm | 1.90 cm gives 4 lines |
| Class | 2.07 cm | ≤ 3 lines from 1.84 cm on; below 2.07 cm the word "indistinguishable" (58.79 pt) overflows its cell (2.05–2.06 cm by less than LaTeX's in-cell `\hfuzz` of 0.5 pt, so unreported; I held to no overflow at all) |
| Where in the paper | 3.10 cm | 3.09 cm gives 4 lines |

- **Spare width:** the table is 512.61 pt and the text width 512.72 pt, so 0.11 pt is spare. That is below the 0.01 cm
  grid step, so Comparison keeps its minimum width.
- **Largest margin.** At 1.49 cm the table fits with no overfull box, even with `\hfuzz=0pt`. At 1.50 cm the text
  width is 512.15 pt, and TeX reports overfull boxes of 0.46 pt. The 1.25 cm floor holds with 0.24 cm to spare.
- **The sweep evidence:**
  - coarse: 1.00–9.00 cm in 0.05 cm steps; no width above any column's minimum returns to more than 3 lines;
  - fine: 0.01 cm steps per column, with the other columns at the v7 widths;
  - margin: 1.45–1.55 cm.
  - The derived minima equal the widths used (`v7_widths_equal_minimum: true`).

**Per-row line maximum** (instrumented longtable; the control table was read back exactly):

| | max lines | rows > 3 lines | S8 pages | text width | table width | overfull (incl. `\hfuzz=0pt`) |
|---|---|---|---|---|---|---|
| v6 | **19** (D26) | 80 / 80 | 7 | 452.97 pt | 344.46 pt | none |
| v7 | **3** | **0 / 80** | 3 | 512.72 pt | 512.61 pt | none |

- The header rows measure 1 line in every column.
- The per-row tables are in `supplement_v7_evidence/s12_rows_v7_final.csv` and `s12_rows_v6.csv`.

### The location column (row → entries at 6ecb61b; one entry per location, no repeats, in paper order)

Column 3 is v6's measured row maximum, column 4 v7's. The added location is in bold. "5" is Section 5, Conclusions.

| row | Where in the paper (v7) | v6 lines | v7 lines |
|---|---|---|---|
| D1 | Abstract; Highlights; 4.4; 5 | 7 | 3 |
| D2 | Abstract; Highlights; 4.3; 5 | 7 | 3 |
| D3 | Abstract; 4.4; 4.4, Table 8 | 10 | 2 |
| D4 | 4.1; 4.1, Table 4 | 5 | 2 |
| D5 | 4.1; 5 | 5 | 2 |
| D6 | 4.1 | 5 | 2 |
| D7 | 4.1 | 5 | 2 |
| D8 | 4.1 | 6 | 3 |
| D9 | 4.1 | 5 | 3 |
| D10 | 4.1, Table 4 | 5 | 2 |
| D11 | 4.1, Table 4 | 5 | 2 |
| D12 | 4.1, Table 4 | 5 | 2 |
| D13 | 4.1, Table 4 | 4 | 2 |
| D14 | 4.1, Table 4 | 5 | 2 |
| D15 | 4.2 | 4 | 2 |
| D16 | 4.2 | 4 | 2 |
| D17 | 4.2 | 4 | 2 |
| D18 | 4.2 | 4 | 2 |
| D19 | 4.2 | 4 | 2 |
| D20 | 4.2; 4.2, Table 5 | 7 | 1 |
| D21 | 4.2; 4.2, Table 5; 4.2, Table 6; 4.4, Table 8; 4.5, Table 9; 4.5, Table 10 | 16 | 3 |
| D22 | 4.2; 4.2, Table 5 | 7 | 2 |
| D23 | 4.2 | 6 | 3 |
| D24 | 4.2 | 6 | 3 |
| D25 | 4.2, Table 5 | 4 | 2 |
| D26 | 4.2, Table 5; 4.3; 4.3, Table 7; 4.4, Table 8; 4.5, Table 10 | 19 | 3 |
| D27 | 4.2, Table 5 | 4 | 2 |
| D28 | 4.2, Table 5 | 4 | 2 |
| D29 | 4.2, Table 5 | 4 | 2 |
| D30 | 4.2, Table 5; 4.2, Table 6 | 4 | 2 |
| D31 | 4.2, Table 5 | 4 | 2 |
| D32 | 4.2, Table 5 | 4 | 2 |
| D33 | 4.2, Table 5 | 4 | 2 |
| D34 | **4.2** (added, l. 1438); 4.2, Table 5 | 5 | 2 |
| D35 | 4.2, Table 5 | 5 | 2 |
| D36 | 4.2, Table 5 | 5 | 2 |
| D37 | 4.2 | 5 | 2 |
| D38 | 4.2; 4.5, Table 9 | 7 | 2 |
| D39 | 4.2; 4.2, Table 6; 4.5; 4.5, Table 9 | 14 | 2 |
| D40 | 4.2, Table 6 | 4 | 2 |
| D41 | 4.2, Table 6 | 4 | 2 |
| D42 | 4.2, Table 6 | 5 | 2 |
| D43 | 4.3; 4.3, Table 7 | 7 | 3 |
| D44 | 4.3; 4.3, Table 7 | 8 | 3 |
| D45 | 4.3 | 6 | 2 |
| D46 | 4.3 | 7 | 3 |
| D47 | 4.3; 4.3, Table 7 | 6 | 2 |
| D48 | 4.3, Table 7 | 7 | 3 |
| D49 | 4.3, Table 7 | 4 | 2 |
| D50 | 4.3 | 5 | 2 |
| D51 | 4.3 | 4 | 2 |
| D52 | 4.4; 4.4, Table 8 | 9 | 2 |
| D53 | 4.4, Table 8 | 5 | 1 |
| D54 | 4.4, Table 8 | 5 | 2 |
| D55 | 4.4 | 4 | 2 |
| D56 | 4.4 | 4 | 2 |
| D57 | 4.4 | 4 | 2 |
| D58 | 4.4 | 4 | 2 |
| D59 | 4.4 | 4 | 2 |
| D60 | 4.4 | 4 | 2 |
| D61 | 4.5; 4.5, Table 9 | 7 | 2 |
| D62 | 4.5; 4.5, Table 9 | 7 | 2 |
| D63 | 4.5; 4.5, Table 9 | 7 | 2 |
| D64 | 4.5, Table 9 | 4 | 2 |
| D65 | 4.5, Table 9 | 4 | 2 |
| D66 | 4.5, Table 9 | 4 | 2 |
| D67 | 4.5, Table 9 | 4 | 2 |
| D68 | 4.5, Table 9 | 5 | 2 |
| D69 | 4.5 | 6 | 3 |
| D70 | 4.5, Table 10 | 5 | 2 |
| D71 | 4.5, Table 10 | 5 | 2 |
| D72 | 4.5, Table 10 | 5 | 2 |
| D73 | 4.5, Table 10 | 5 | 2 |
| D74 | 4.5, Table 10 | 5 | 2 |
| D75 | 4.5, Table 10 | 5 | 2 |
| D76 | App. A.5 | 6 | 3 |
| D77 | App. A.5 | 8 | 3 |
| D78 | App. B.2 | 7 | 3 |
| D79 | App. B.2 | 7 | 3 |
| D80 | App. B.2 | 7 | 3 |

- **Locations added by ruling 3:** one, D34 "4.2" (main.tex l. 1438 at 6ecb61b).
- Its anchor occurs 0 times at 15a7c1d and once at 6ecb61b.
- The class written equals D34's class: `indistinguishable`.

### Changed-line scan 15a7c1d → 6ecb61b (ruling 3)

`supplement_v7_evidence/changed_line_scan_15a7c1d_6ecb61b.json`:
- 21 hunks: 5 restate S8 differences and 16 state none;
- 23/23 checks;
- the declared D-numbers equal the rows results_v3 located on each hunk's new lines.

| hunk (at 6ecb61b) | verdict | S8 rows on the new lines | reason |
|---|---|---|---|
| highlights l. 10 | no S8 difference | — | wording: 'Shared storage planning' -> 'Storage planning'; no value, no comparison |
| main l. 148–149 | no S8 difference | — | abstract, method and scope: plans selected under expected costs over the investment-cost trajectories; utility-scale lithium-ion storage; no value, no comparison |
| main l. 170 | no S8 difference | — | highlights environment of main.tex: 'Shared storage planning' -> 'Storage planning'; no value, no comparison |
| main l. 949 | no S8 difference | — | new sentence (Section 2): degradation cannot be attributed to either operator; no value, no comparison |
| main l. 1163–1164 | no S8 difference | — | classification rule at the search depth: the error allowance becomes max{eps_F, nu(x) + nu(x')} (the allowance S6 already uses); a rule, no difference reported |
| main l. 1315 | no S8 difference | — | Table 3 calibration label 'Cycling only' -> 'Cycling aging only' (the name Section 4.3, Table 7 and S8's comparison text use); no value compared |
| main l. 1319 | no S8 difference | — | Table 3 calibration label 'Cycling aging only' -> 'No aging' (the name Section 4.3, Table 7 and S8's comparison text use); no value compared |
| main l. 1375–1376 | restates S8 difference | D4, D5, D6, D7 | l. 1375 unchanged but for trailing blanks (90.9 M EUR, 12.2 %); l. 1376 'TN generation' -> 'TSO', 'DN flexibility' -> 'DSO' (77.2 %, 22.8 %, values unchanged; search key NUM_ANCHOR); already located at 15a7c1d |
| main l. 1438 | restates S8 difference | D21, D22, D34 | 182.4 (D21) and 408.4 (D22) already located at 15a7c1d; added 'indistinguishable from its 1.25~MVA variant' restates D34 (class, no value) -> added location '4.2' (Planner ruling 3). The unchanged clause 'the same plan remains the lowest-cost option' was not a location of D34-D36 at 15a7c1d and is not added (reported to the Planner) |
| main l. 1449 | no S8 difference | — | Table 5 column alignment (rrrr -> cccc); formatting |
| main l. 1451 | no S8 difference | — | Table 5 header cell 'Plan (MVA/MWh, node, year)'; formatting |
| main l. 1456–1459 | restates S8 difference | D20, D21, D22, D25, D26, D27, D28, D29, D30, D31, D32, D33 | Table 5 plan labels shortened ('0.25~MVA/1~MWh' -> '0.25/1'); values unchanged; search keys NUM_ANCHOR; already located at 15a7c1d |
| main l. 1461 | restates S8 difference | D34, D35, D36 | Table 5 'Lowest-cost plan' row: 'node~5, 1~MVA' -> '1/4, node~5' (written form, comparison none; NUM_WRITTEN); already located at 15a7c1d |
| main l. 1493 | no S8 difference | — | Table 6 \tabcolsep 5pt -> 4pt; formatting |
| main l. 1661 | no S8 difference | — | Table 9 \tabcolsep 4pt -> 3pt; formatting |
| main l. 1666–1667 | restates S8 difference | D21, D38, D39, D61, D62, D63, D64, D65, D66, D67, D68 | Table 9 row labels ('1~MVA plan' -> '1~MVA'); values unchanged; search keys NUM_ANCHOR; already located at 15a7c1d |
| main l. 1723 | no S8 difference | — | new sentence (Section 4.6, scope): what the scenarios represent and what is not modelled; no value, no comparison |
| main l. 2104 | no S8 difference | — | Appendix A: when the tighter interior-point tolerance applies; a rule, no difference |
| main l. 2198 | no S8 difference | — | Appendix: numerical settings cited as Section S4 of the supplementary material (the generator's expected reference map, version 7) |
| main l. 2211 | no S8 difference | — | Appendix: screening results, evaluations and comparisons cited as Sections S6, S7, S8 (the generator's expected reference map, version 7) |
| main l. 2251–2259 | no S8 difference | — | end matter added (CRediT statement, competing interests, data availability); no value, no comparison |

- **New differences not in S8:** none.
- Every changed line that states a value either restates an existing S8 row or states a rule or setting.

### Diff against v6

`supplement_v7_evidence/diff_v6_v7.txt` (every file) and `s8_diff_v6_v7.txt` (line by line).

**Byte-identical:**
- the zip (and every entry);
- `supplement.tex`;
- `s1.tex`–`s7.tex`;
- the 12 figures;
- `logs/tectonic_stderr.log` (empty).

**Different:**
- `s8.tex`. It has 105 lines against 103:
  - `\newgeometry` was added as line 1;
  - the longtable column specification changed;
  - `\restoregeometry` was added after the table;
  - in all 80 rows, only the last cell ("Where in the paper") changed (80/80); every other cell is identical.
- `supplement.pdf`, `logs/supplement.aux` and `logs/supplement.log`, which follow from the S8 change.
- `logs/tectonic_stdout.log`: the page count and sizes changed.
- `gen_launch.log` (out_dir, hashes) and the record (`supplement_v7_record.json`; stage, version 7, predecessor v6,
  references at 6ecb61b).
- `SHA256_INVENTORY.txt`.

### Section / table / figure map (from the .aux)

The numbers are the same as in v6, and so are the pages. No page shifts: S8 is the last section. Only its end moves,
from p. 32 to p. 28. The table of contents is unchanged.

| item | label | page v6 | page v7 |
|---|---|---|---|
| section S1 | `sec:supp-s1` | 2 | 2 |
| figure S1 | `fig:supp-energy-prices` | 2 | 2 |
| figure S2 | `fig:supp-flexibility-prices` | 3 | 3 |
| section S2 | `sec:supp-s2` | 4 | 4 |
| table S1 | `tab:supp-tn-generators` | 4 | 4 |
| figure S3 | `fig:supp-tn-res` | 5 | 5 |
| section S3 | `sec:supp-s3` | 6 | 6 |
| table S2 | `tab:supp-adn-res-generators` | 6 | 6 |
| table S3 | `tab:supp-adn-loads` | 6 | 6 |
| figure S4 | `fig:supp-adn5-res` | 7 | 7 |
| figure S5 | `fig:supp-adn5-demand` | 8 | 8 |
| figure S6 | `fig:supp-adn5-flexibility` | 9 | 9 |
| figure S7 | `fig:supp-adn7-res` | 10 | 10 |
| figure S8 | `fig:supp-adn7-demand` | 11 | 11 |
| figure S9 | `fig:supp-adn7-flexibility` | 12 | 12 |
| figure S10 | `fig:supp-adn9-res` | 13 | 13 |
| figure S11 | `fig:supp-adn9-demand` | 14 | 14 |
| figure S12 | `fig:supp-adn9-flexibility` | 15 | 15 |
| section S4 | `sec:supp-s4` | 16 | 16 |
| table S4 | `tab:supp-numerical-settings` | 16 | 16 |
| section S5 | `sec:supp-benchmark` | 19 | 19 |
| table S5 | `tab:supp-benchmark-starts` | 19 | 19 |
| table S6 | `tab:supp-benchmark-networks` | 19 | 19 |
| section S6 | `sec:supp-screening` | 20 | 20 |
| table S7 | `tab:supp-screening-1x` | 20 | 20 |
| table S8 | `tab:supp-screening-2x` | 21 | 21 |
| section S7 | `sec:supp-record` | 22 | 22 |
| table S9 | `tab:supp-record-costs` | 22 | 22 |
| table S10 | `tab:supp-record-terms` | 23 | 23 |
| table S11 | `tab:supp-record-scenario` | 25 | 25 |
| section S8 | `sec:supp-pairs` | 26 | 26 |
| table S12 | `tab:supp-pairs` | 26 | 26 |

- The manuscript's numbered supplement references at 6ecb61b all resolve as expected:
  - l. 1235 S2, l. 1236 S3, l. 1243 S1, l. 1333 Table S5;
  - **l. 2198 S4, l. 2211 S6, S7, S8** (new in the v7 map).

### Reproduction (`supplement_v7_prereq/`, generator as committed at `754695fe`)

| version | regenerated = committed | verify_supplement.py |
|---|---|---|
| v2 | zip `864a5779…` identical | PASS, 0 failures, 21/21 controls |
| v3 | zip `e6f5ce6a…` identical | PASS, 0 failures, 21/21 |
| v4 | zip `d175ea0e…` identical | PASS, 0 failures, 22/22 |
| v5 | zip `d2fa2172…` identical | PASS, 0 failures, 25/25 |
| v6 | zip `5982b57c…`, PDF `43476ced…`, all tex, aux, TeX log, figures, Tectonic stderr identical | — |

- **v6 Tectonic stdout:** the same lines in a different order (the `note: Writing` lines, as known from v6).
- **The v6 record** differs in 7 fields:
  - canonical, out_dir, git_head, generator sha256;
  - the stdout hash;
  - `manuscript.clone_head`: the clone's HEAD is 50065f7, whereas the v6 build recorded f836bf5. It moved before this
    task, according to the clone's reflog;
  - the terminology-scan def-name count, 6593 → 6598: five new writer functions.

**Determinism** (`supplement_v7_evidence/determinism_v7.txt`):
- The `--regenerate-version 7` rebuild is byte-identical in every file. The exceptions are the Tectonic stdout line
  order and the record's canonical / out_dir / stdout-hash fields.
- An earlier trial build into scratch, made before the commit, gave the same PDF (`b981e947…`) and zip.

**Generator checks** (record):
- 174/174;
- terminology scan 0 hits, with negative control 48/48;
- every fragment and the front matter balance their quotes and parentheses (negative control flagged);
- title identical at 15a7c1d and 6ecb61b;
- guards 0 / 0.

**Pages viewed:** the title page and pp. 26–28 (S8), rendered from a PDF byte-identical to the committed one. The
table fits the page, the rows wrap at most to 3 lines, and the location column reads in the numbered form.

## Not confirmed

- **The view of the PDF.** The Read tool cannot render PDFs (no `pdftoppm`). I rendered the pages with a scratch Swift
  PDFKit script. The rendered PDF was the pre-commit trial build, whose sha256 equals the committed PDF's
  (`b981e947…`).
- **Pre-existing text, not changed (out of scope).**
  - D34–D36's comparison text `(implied by "lowest-cost plan")` uses straight double quotes, which print as two
    closing quotes (”…”).
  - Classes `resolved` (D2, D45, D46) are not among the classes the S8 intro defines.
  - The bare entry "5" (Conclusions) follows the author's mapping form.
- **Single-section entries.** The numbering rule (unstarred `\section` / `\subsection`, letters after `\appendix`)
  equals the author's mapping for the sections and tables listed (checked in code). I did not check sections absent
  from the mapping, because no S8 location lies in them.
- **The l. 1438 clause** for D35/D36: not added; see Blocked on Planner 1.
