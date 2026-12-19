# P5.15 S56 — Supplement v6, results part (Sup-B: sections S5–S8)

Zero solves. Manuscript read-only (read as `git show 15a7c1d:main.tex` and `15a7c1d:highlights.tex`). Tables v4 unchanged.
No production code, committed artefact, `gen_supplement.py`, TASKS.md or REVISION_CONTEXT.md touched.

## Blocked on Planner

Nothing blocks the assembly. Four points need a decision or an action at assembly (Sup-C):

1. **"Table S5" in the paper.** At 15a7c1d, Experimental Design and Evaluation (l.1332) cites the benchmark as
   "Table~S5 of the supplementary material". The benchmark tables here carry `\label{tab:supp-benchmark-starts}` and
   `tab:supp-benchmark-networks`, with no number hard-coded. Their numbers depend on how many tables Sup-A's S1–S4
   contain. The citation in the paper is correct only if Sup-A has exactly four tables.
   - Options: (a) the assembler checks the number and the author edits the citation if needed;
     (b) the paper cites the section ("Section S5") rather than the table.
   - Recommendation: (b). Section numbering is fixed by order (S5 is this part's first section); table numbering is
     not.
2. **`\euro`.** None of the allowed packages defines it. Each fragment carries
   `\providecommand{\euro}{\texteuro}` right after its `\section` line. A preamble definition, such as `eurosym`,
   takes precedence. The compile test passed with that definition alone.
3. **"22 + 4" read as 18 screen + 4 ladder = 22 rows per price level.** That gives 44 rows over the two levels, each
   level also showing the no-storage reference row. If "22 + 4" meant something else, say what; S6 would need
   rebuilding.
4. **Manuscript moved.** The Overleaf clone is now at `f836bf5` (4 Overleaf commits after 15a7c1d, 14:05 UTC).
   - I used 15a7c1d throughout, as ordered.
   - The main.tex diff 15a7c1d→f836bf5 changes no number listed in S8. Every S8 anchor is still found once, with the
     same written value, at f836bf5. Line numbers shift by 0 (5 locations), +1 (107) or +2 (8).
   - f836bf5 also fixes the aging-table labels that finding F5 below reports at 15a7c1d.

## Changed

Commit: see the git log entry "P5.15 S56 Sup-B" (one commit, files staged by name).

- `manuscript_review/supp6_results.py` (sha256 `2880670863a9b457…`) — the builder.
  - `SolveProfileGuard(permitted=())` is installed before any project import; `pickle.load`/`loads` are blocked.
  - Evaluation directories are read through the search driver's own `read_eval_files` / `map_record`, the frozen
    mapping that produced every committed settled summary.
  - Deterministic: refuses an existing output (exit 2); exit 0 when every check holds, 3 when one fails.
  - Option `--out` gives a scratch copy; `--compile-test DIR` runs Tectonic in a throwaway wrapper.
- `manuscript_review/supplement_v6_build/parts/results/`:

| file | sha256 (16) |
|---|---|
| s5.tex | 97f5ae04e54d2678 |
| s6.tex | 4ecd076fd24f1860 |
| s7.tex | 825511efaf8b366a |
| s8.tex | c526f439e0a9c097 |
| csv/S5_coordination_benchmark_starts.csv | a30b647f362d8bd1 |
| csv/S5_coordination_benchmark_networks.csv | 3a25e5546ee01df5 |
| csv/S6_screening_data_based_prices.csv | 6531acb269020fb2 |
| csv/S6_screening_twice_data_based_prices.csv | 7ebbd126b3235837 |
| csv/S7_evaluation_record.csv | c14fcf3a0a93ffee |
| csv/S8_pairwise_comparisons.csv | 771b59346e6bdc2b |
| provenance.json (1.96 MB) | 28a3d1508bc86bbd |
| checks.json | 35117ac0f53c94c6 |
| logs/supp6_results_stdout.log | fa0bc9d05dc7d09e |
| logs/supp6_results_stderr.log (0 bytes) | e3b0c44298fc1c14 |

`provenance.json` covers every CSV column (description) and every non-empty cell. Each cell maps either to source
path + sha256 + key path, or to a formula with operands. It also records the sha256 of every input file (inputs
section), the formulas (F, V, the class rules, value), and the table-to-CSV map.

Launch (attached, both streams):

```
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/supp6_results.py \
  --compile-test <scratch>/ct_prod > …/logs/supp6_results_stdout.log 2> …/logs/supp6_results_stderr.log
```

Result: exit 0, **761/761 checks**, guard counts all 0, pickle 0/0.

## Found

All costs follow one objective convention. F = I + Q − C^Salvage, in € of total discounted planning cost at 2 %;
R = 10 k€; differences within 3 k€ of R are unresolved. Every caption states it. In the benchmark, Q is the operating
cost (no investment, no credit).

### Sections and tables

| section | label | content | rows × cols |
|---|---|---|---|
| S5 Coordination benchmark | `tab:supp-benchmark-starts` | Q per arrangement and solver start (coordinated, coordinated NRF, price-taker ×3 starts, passive ×3), Q less the lowest start, increase over coordinated (k€, %), curtailment (GWh). Caption: "original-submission formulation, single realization (draw 0), data-based prices" | 8 × 7 |
| | `tab:supp-benchmark-networks` | TN / DN split of Q at the lowest start, and TN/DN share of the increase | 3 × 6 |
| S6 Screening results | `tab:supp-screening-1x` | data-based prices: no-storage reference + 18 screen + 4 ladder; I, F_exit, ΔF, ν, class, exit cycle | 23 × 9 (+2 group rows) |
| | `tab:supp-screening-2x` | twice the data-based prices, same layout | 23 × 9 (+2 group rows) |
| S7 Evaluation record | `tab:supp-record-costs` (longtable) | 66 evaluations: plan, setting (aging, credit, pilot penalty factor), F, I, Q, C^Salvage; † marks evaluations entering a table of the paper | 66 × 7 (+12 group rows) |
| | `tab:supp-record-terms` (longtable) | k*, ν, Π, A, G, limits met (5/5) | 66 × 8 |
| | `tab:supp-record-scenario` | scenario set: largest and RMS interface mismatch at cycle 300, DN node, Π | 3 × 6 |
| S8 Pairwise comparisons | `tab:supp-pairs` (longtable) | 80 differences, in order of first appearance: comparison [operands as E-numbers], Δ, V or terms, class, section(s) | 80 × 6 |

The CSVs have the same rows at full precision: S5 8×9 and 3×8, S6 23×17 each, S7 66×32, S8 80×18.

The four fragments compiled together run to 17 pages in the default article geometry.

### S6 row accounting

Each level has 22 rows: 18 screen rows (0.25 MVA with 0.5 and 1 MWh × nodes 5, 7, 9 × years 2025, 2030, 2035) and
4 ladder rows (0.5 and 1 MVA at nodes 5 and 9 in 2030; 1 and 2 MWh at 1×, 2 and 4 MWh at 2×). Both compositions are
checked against the paper's description.

- **1×:** 23 exit evaluations (18 + 4 + the reference). Classes: 19 worse, 3 unresolved, 0 candidate.
- **2×:** 21 exit evaluations (17 screen + 4 ladder). The reference and the reference investment are the
  stopping-rule views of their settled pilot evaluations. Classes: 16 candidate, 6 unresolved, 0 worse. This matches
  the paper's "none of the screened plans was classified as worse".
- **All 44 rows:** F_exit, the range ν and the status equal the stopping-rule view the frozen mapping gives for each
  evaluation directory. 43 exit cycles also equal the end-report read cycle; the 44th row, the 2× reference
  investment, has no end-report entry and is checked against the mapping only.
- **Correction carried over at 2×:** the table at 2× is the one from the continuation. It differs from the table as
  run in exactly one row, 0.25 MVA/0.5 MWh at node 9 in 2025: not certified as run, unresolved after the
  recovered-solve accounting was corrected. A check asserts this; S6 states it in plain words.
- **Totals:** 44 exit evaluations (S6) + 63 settled expected-profile + 3 scenario-set (S7) = **110**, the paper's
  count. The 111th directory the accounting references is the memory probe; it is excluded and checked as the only
  exclusion.

### S7 evaluation count by family (66)

| model, price | group | n |
|---|---|---|
| expected-profile 1× | start pool of the search (no storage, reference investment, staged plan) | 3 |
| expected-profile 1× | five neighbors closest to an improvement, re-evaluated | 5 |
| expected-profile 1.5× | price-level evaluations | 5 |
| expected-profile 2× | error-allowance pilot (no storage ×3, reference ×3, staged plan) | 7 |
| expected-profile 2× | reference investment, Cycling aging only / No aging | 2 |
| expected-profile 2× | search: starting candidate re-evaluated 1, neighbors of the selected plan 9, neighbors of the reference investment 21 | 31 |
| expected-profile 2× | re-optimized without the terminal credit | 5 |
| expected-profile 3× | price-level evaluations | 5 |
| scenario set 2× | no storage, reference investment, selected plan | 3 |

- All 63 expected-profile rows are settled and meet the 5/5 limits after 300 cycles.
- 23 rows (20 expected-profile + 3 scenario-set) carry † because they enter a paper table. The accounting's
  "18 named by cells" are the 16 expected-profile + 2 scenario-set directories that tables v4 names by `eval_dir`.
  The other 5 (the two no-credit selected plans, the two alternative aging settings, and the scenario-set reference
  investment) enter through the tables' source JSONs.
- Scenario-set rows: Π is the cycle-300 value, reported only. A and G are "n.c." (not computable) and the limits are
  "not applied". The interface mismatch at cycle 300 is:

| plan | largest (kW) | RMS (kW) | DN node |
|---|---|---|---|
| no storage | 110.14 | 2.558 | 5 |
| reference investment | 110.15 | 2.560 | 5 |
| selected plan | 124.37 | 3.847 | 5 |

  These agree with Appendix A as written: 110–124 kW, RMS 2.6–3.8 kW, node 5.
- The selected plan's ν under the scenario set is 1,893.4 €, matching the "1.9 k€" in the table note.

### S8 differences: 80, by section of first appearance

| section | n |
|---|---|
| Abstract | 3 |
| Value of Coordination | 11 |
| Flexibility Prices and Selected Plan | 28 |
| Effect of Battery Degradation | 9 |
| Evaluation Under Operational Uncertainty | 9 |
| Terminal Value and Discount Rate | 15 |
| Numerical Acceptance and Comparison Criteria | 2 |
| Numerical Record | 3 |

- **Classes:** improvement 20, worse 14, indistinguishable 4, unresolved 3, resolved 3, not established (fixed
  operation) 2, not classified 34.
  - "Resolved" is used for the three aging steps (the same plan under two aging settings), where improvement/worse
    does not apply.
  - "Not classified" covers benchmark differences, components, shares, utilization, the extrapolation misses, the
    error-allowance figure and the centralized comparisons.
- **Rule for expected-profile pairs:** the frozen settled classifier from the search policy (|ΔF| ≥ R, V ≤ R/4,
  A + A′ ≤ R/2, limits), plus the 3 k€ band.
- **Scenario-set rule:** |ΔF| ≥ R and Σν ≤ R/4, plus the band.
- **Terminal-credit and discount-rate rows:** the tables v4 class.
- **Every manuscript location** (main.tex and highlights.tex, 15a7c1d) is found by a unique anchor. Its written value
  agrees with the record value at the printed precision (121 written-value checks, 128 anchor checks).
- **The re-scan of 15a7c1d** adds what the c4003d2 audit list lacked:
  - the two "range across solver starts" cells (0.0 and 25.8 k€);
  - the three aging values (339.8 / 386.3 / 429.7 k€);
  - the break-even rate "at least 3.3 %";
  - the relative centralized differences (2×10⁻⁷, 2×10⁻⁶, checked);
  - the five 1× neighbors, each tied to the "38.6 to 60.8" range.
- **Numbers not listed, as not differences:** levels (F(0) row, I, C^Salvage, 318.0, 1.27/0.94/1.04 M€), utilization
  levels (EFC, AE, SoH, operating range), counts and settings.

### Agreement with tables v4

- **S7 vs tables v4:** 84 cells compared (T1.F, T2 I/gross/TV/F and noTV, T3 I/TV/gross/k*, T4 EV and SP
  F/I/gross/TV/k*/S, T6 at 2 %). There are 0 mismatches (tolerance 1e-6 €; T6 relative 1e-6).
- **S8 vs tables v4:** 49 difference values (1e-6 €, T6 1e-3 €) and 37 classes. Classes are compared in manuscript
  terms: improver → improvement; "unresolved (|ΔF|<R)" → indistinguishable; display "not established (fixed
  operation)". There are 0 disagreements.
- **V recomputed from the records equals the committed values:**
  - 1.25−1 MVA: 1,386.16;
  - no-credit pair: 1,492.70;
  - aging steps: 65.05 and 105.14;
  - reference investment at 2×: 48.57 (= T3.aux.Vpair.baseline);
  - the five 1× confirmations: dF and V_pair equal confirm_eval, all worse.
- **Scenario-set pairs:** ΔF and Σν equal sp_compare (1,905.84 / 100.11 / 1,981.10).
- **No change to tables v4:** its sha256 is recorded in the provenance inputs and was only read.

### Compile test

- **Setup:** Tectonic 0.17.0, a wrapper in the scratchpad (not committed) with the article class and the eight allowed
  packages only, `\thesection` = S\arabic, `\thetable` = S\arabic, `\setcounter{section}{4}`.
- **Result:** exit 0, 0 LaTeX errors, 0 undefined references, 0 overfull boxes, 0 warnings, 17 pages.

### Terminology check

- **Patterns:** a scanner runs over every .tex and .csv output for plan codes, hex keys, paths, function names,
  Addendum, ruling, W1xx, spec, phase codes, P5.15/S56, Expert/Planner, x0, EV/SP, TV and NoTV/_i1–3.
- **Result:** 0 hits.
- **Negative control:** 11 planted strings, all caught.
- **Separate check:** no fragment contains a hard-coded "Table S<n>" or "Section S<n>".
- **Terms used:** data-based prices; reference investment; selected plan; expected-profile model; scenario set;
  terminal credit; Cycling and calendar aging / Cycling aging only / No aging. Plans are written as node–year–MVA/MWh
  or in words.

### Determinism

A rebuild into the scratchpad (`--out`, same compile test) is **byte-identical** on all 12 output files, and its stdout
is identical apart from the output path.

### Findings

- **F1 — exit-depth allowance differs from the text.**
  - The paper (l.1163) classifies at the stopping-rule depth with ε^F. The search implemented
    e = max(ε^F, ν(x) + ν(0)).
  - At 1× the reference's range is 13.2 k€, so e > ε^F on 21 of 22 rows.
  - Two rows change class: 0.25 MVA/0.5 MWh at nodes 5 and 7 in 2030 are unresolved as run, but worse with ε^F
    alone.
  - Both were among the five re-evaluated to 300 cycles and are worse there, so no reported result changes.
  - At 2× the two rules agree on every row.
  - S6 shows the class as run; the CSVs give both. This is a wording question for the author or the expert.
- **F2 — "lowest-cost plan" at 3×.** The price-level table names the 1 MVA node 5 plan the lowest-cost plan at 3×.
  The 1.25 MVA plan is +1.19 k€ (V 1,214.6), indistinguishable; the 1 MVA node 9 plan is +17.3 k€, worse. The 2× entry
  has the same structure (+2.67 k€, indistinguishable), which the text states as "one set"; the 3× entry does not
  say so.
- **F3 — no-credit runs.** For the five runs without the credit, ν and V follow the comparison rule as recorded, on the
  series I + Q − C (credit reported, not credited). S7's CSV adds `nu_without_credit_eur`, the range of I + Q.
- **F4 — "agree within 0.12 € per day".** The largest of the four days is 0.1245 €/day (Spring). It rounds to 0.12;
  read strictly, "within 0.12" is 0.005 € short.
- **F5 — aging-table labels at 15a7c1d.** `tab:ageing_calibrations` labels row 2 "Cycling only" and row 3, the
  k = ∞ row, "Cycling aging only". This is already corrected at f836bf5 (rows now "Cycling aging only" / "No aging").
  S7 uses the corrected terms.

## Not confirmed

- **No visual check of the PDF.** No PDF renderer is installed (pdftoppm, PyMuPDF and pypdf are all absent). Layout was
  judged from the log only: 0 overfull boxes and 17 pages. The assembler's geometry may differ from the default
  article text width used here.
- **The benchmark's "repr." term** (coordinated reproducibility band, 71,926 €) is quoted as recorded in the benchmark
  report (`coordinated.reproducibility_band_eur`). I did not re-derive its definition.
- **Sections and tables** are named by heading and line at 15a7c1d. The Planner's "Appendix C" is the paper's
  appendix "Planning-Search Settings and Evaluation Record". The classification of comparisons is Appendix A,
  "Numerical Acceptance and Comparison Criteria".
- **Scope of the "every difference" search:** the re-scan for differences covered main.tex lines 140–170 (abstract,
  highlights), 1325–1340, 1358–1772 (results, conclusions), 2111–2150 and 2212–2250, plus highlights.tex. Numbers
  elsewhere (model, data and settings sections) were not searched for differences.
- **Sup-A's tables** are not yet present (`parts/inputs/` does not exist). The combined numbering and any cross-part
  label collision are untested.
