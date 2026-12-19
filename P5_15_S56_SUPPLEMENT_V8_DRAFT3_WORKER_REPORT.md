# Worker Report: P5.15 S56 W-v8e, supplement v8 DRAFT 3 at Overleaf 31667b4 (zero solves)

**Location column status:** provisional — Overleaf 31667b4, final commit not yet named (unchanged from draft 2).

## Blocked on Planner

Nothing blocks draft 3. Every done-condition holds (see Found). I made four choices inside the task that the
Planner should confirm.

1. **R5: no column was added, because the credit-form column already exists.**
   - `S9_aging_selected_plan.csv` already has `V_pair_eur`, which is the credit form. It is read from
     `degr_ladder_n5_eval.json` `/table/<i>/V_pair`, and it sits beside `V_pair_without_credit_eur`
     (`/table/<i>/V_pair_no_credit_form`).
   - `V_pair_eur` is the V printed in Table S15 (505.4 / 455.8 / 469.4). It is also bitwise the V of the Table S12 rows
     for these evaluations against no storage: D1, D16, D36, D37, D40, D41.
   - The draft-2 report's finding 3 named only the no-credit column. A new column would repeat `V_pair_eur` value for
     value, so I only rewrote the two README descriptions by form (Found F5).
   - **Options:** (a) keep this (recommended); (b) add a duplicate column under a form-explicit name, a one-line
     writer change.
2. **R6, "more than doubles" (§4.6 l. 1567).** No Table S12 row holds the 1.5× − 1× difference itself.
   - I located the statement on **D47** (`F5.2`, 1.5× − no storage, net saving 408.4 k€). The written-value check
     compares it with D1 (`F4.2`, 182.4 k€): 408,424.98 > 2 × 182,404.11 = 364,808.22.
   - **Options:** (a) D47 only (done); (b) also D1.
3. **R6, discount-rate sentence (§5 l. 1634).** It reads "at the tested discount rates up to 8% for which the plan met
   the budget".
   - I added §5 to **D51 (5%)** and **D52 (8%)**. D1 (2%) already lists §5.
   - I left out **D93 (0%)**: at 0% the plan is inadmissible (Table C.4 note a: 1.04 M€ exceeds the budget).
   - Adding §5 to D93 would also move its first location ahead of the appendix, and that would renumber
     D67–D93.
4. **R6: statements of the same class left unlocated, because the Planner's mapping did not name them.**
   - (a) §4.6 l. 1578: "With operation held fixed, savings also remain positive at the tested discount rates up to 8%
     …". This would add 4.6 to D51 and D52.
   - (b) §5 l. 1634, first half: "retained positive savings under every terminal-credit convention examined". This
     would add 5 to the convention rows D49, D50, D65 and D66 (D1 and D16 already list 5).
   - (c) §5 l. 1626: "the same fixed investment yielded more than twice its net saving at the base prices". This
     would add 5 to D47.
   - None of these was measured for S12 row height. Say which, if any, should be added.

## Changed

| commit | content |
|---|---|
| `2423a580` | writers, all new paths flagged (listed below) |
| `28516033` | parts `inputs_v5` (94/94 checks) and `results_v6` (1513/1513), 70 files |
| `54c371ce` | `verify_supplement.py` corrections found on a scratch build (below) |
| (this commit) | `supplement_v8_draft3_31667b4/`, `supplement_v8_draft3_evidence/`, this report |

The writers in `2423a580`:
- `supp6_inputs.py --v8-draft3` (inputs_v5);
- `supp6_results.py --v8-at 31667b4 --v8-rev 3` (results_v6);
- `gen_supplement.py --v8-draft-at 31667b4 --v8-rev 3` (`V_ASSEMBLY['8-draft3']`);
- `verify_supplement.py --v8-draft3` (D0–D6 plus D8 against draft 2).

The verifier corrections in `54c371ce`:
- `where_in_paper` and `written_in_paper` are treated as text in the numeric diff;
- the README diff admits the lookup-table rule line;
- R2 compares the term names and patterns between records;
- the D8.0 controls were added;
- the D8.6 S12 cross-check was added.

**Draft 3:** `manuscript_review/supplement_v8_draft3_31667b4/`
- `supplement.pdf`: sha256 `30b032ad7e74c3d48f00ffab8d00cf9a5531774f3d1a55ae2c2ef60ae58a81b0`, 499 015 bytes,
  **39 pages** (draft 2: 39).
- Zip `SRP1_supplement_v8_draft3_230447e0.zip`: sha256
  `230447e040a73c6d8d231e9ce58c355369ae77415ac123fa55356830aa30ee66`, 12 491 908 bytes.
- Record `supplement_v8_draft3_31667b4_record.json`, built at git_head 54c371ce:
  - checks 221 / failed 0;
  - Tectonic 0.17.0, exit 0, with 0 warning lines, 0 undefined references, 0 multiply-defined labels, 0 overfull
    boxes and no rerun requested;
  - guards: solves 0 and exec 0 (permitted and blocked); pickle 0/0.
- Launch log: `gen_launch.log` (stdout and stderr).
- `SHA256_INVENTORY.txt`: 39 files.

**Evidence:** `manuscript_review/supplement_v8_draft3_evidence/`, with `SHA256_INVENTORY.txt` covering 69 files.

## Found

**F0. Verifier `--v8-draft3`: PASS, 0 failures.** Evidence:
`supplement_v8_draft3_evidence/verify_v8_draft3/verify_supplement_v8_draft3_result.json` and `verify_stdout.log`;
`verify_stderr.log` is 0 bytes.
- D0–D6 pass as for draft 2. D5 runs the term scan with the draft-2 terms.
- D8.0 controls: planted "multiplied by 2", "divided by the base-level multiplier 2", "× 2" and "x 2" are caught. A
  planted two-number range "C.1--C.2" is caught. The "2$\times$" label is left to the term scan.
- The D8.1–D8.8 results are given under F1–F8.

**F1. Drafts 1 and 2 regenerate byte for byte; v2–v7 zips are identical.** This is the standard of
`supplement_v8_draft2_evidence/regen_cmp.txt`. Evidence: `regen_cmp.txt` (script `regen_cmp.py`), with logs and
`run_regens.sh` in `regen_logs/`. Every job returned rc 0 with empty stderr.
- **Draft 1:** zip `c05ebdab` and `supplement.pdf` are identical, as are every `.tex`, every figure,
  `supplement.aux` and `supplement.log`.
  - The record differs only in 6 run leaves: `/canonical`, `/files/25/sha256`, `/generator/sha256`, `/git_head`,
    `/out_dir` and `/terminology_scan/patterns/4/1`.
  - `tectonic_stdout.log` differs only in the Tectonic rerun note.
- **Draft 2:** zip `85e7637a`, `supplement.pdf` and all `.tex` are identical. 36 of 38 files are identical. The
  record differs in the same 6 run leaves, and `tectonic_stdout.log` differs only in the rerun note.
- **v2–v7:** all six zips are identical (864a5779, e6f5ce6a, d175ea0e, d2fa2172, 5982b57c ×2).
  - For v6 and v7, 26 of 28 files are identical. The record differs in 7 run leaves, as in the prereq.
    `tectonic_stdout.log` differs in order or in the rerun note only.
- **Parts.** `results_v2`–`results_v5` are identical in every file.
  - `inputs_v2`–`inputs_v4`: only `provenance.json` run fields differ (`/git_head`, `/script/sha256`; for v2 also
    the clone `main.tex` hash, as in the prereq).
  - `inputs_v5`: only `/git_head` differs.
  - `results_v6` canonical vs regenerated: identical apart from the compile test. See Not confirmed.
- **Draft-3 determinism.** A scratch rebuild gives the same zip, PDF, `.tex`, aux and log. The record differs only in
  `/canonical`, `/out_dir` and `/files/25/sha256`. An earlier scratch build at 28516033 also gave zip `230447e0` and
  PDF `30b032ad`.
- **Verifier on the earlier builds** (`verify_v8_draft1`, `verify_v8_draft2`, `verify_v2`…`verify_v5`): PASS with 0
  failures. The v5 stdout equals the draft-2 evidence apart from the output path.

**F2. R1: README and CSV descriptions.** Checked by D8.1 and by the generator checks
`v8 draft 3 (R1)` ×2 and `v8d3_r1_price_identifier`.
- The README has **0 lines** matching the pattern "multiplied by 2 / divided by [the base-level multiplier] 2 /
  ×|x 2 / times 2". The positive control (the draft-2 README) has 6 hits: l. 49, 86, 339, 364, 391 and 434.
- The term scan has 0 hits.
- The lookup table appears once in the README. It agrees with every CSV row that has both columns: S6 base 2.0→1x,
  S6 half 1.0→0.5x, and S7/S8 all four levels. Every recorded identifier is in the table.
- No value changed.
- The README lines before → after:
  - **l. 49, Conventions.**
    - Before: "Price level: the flexibility prices as a multiple of the base flexibility prices of the paper (1x).
      The column record_price_multiplier is the identifier recorded with each evaluation: the multiplier applied to
      the flexibility-price profiles of the case-study files; price_level is that multiplier divided by 2."
    - After: "Price level: the flexibility prices as a multiple of the base flexibility prices of the paper (1x),
      given in the column price_level. The column record_price_multiplier is the identifier of the price level
      recorded with each evaluation, kept so that every row can be matched to its evaluation record; it denotes the
      price levels as follows:", followed by the table
      `| record_price_multiplier (record identifier) | price_level |` with rows 1.0 | 0.5x, 1.5 | 0.75x, 2.0 | 1x and
      3.0 | 1.5x.
  - **l. 86, `S1_market_scenarios.csv` `price_level`.**
    - Before: "flexibility rows: the base price level of the paper (1x), the arrays of the evaluation instances
      multiplied by 2 (as in the base-level evaluations); the levels 0.5x, 0.75x and 1.5x scale these values
      uniformly; energy rows: empty (wholesale prices are not scaled)".
    - After: "flexibility rows: the base price level of the paper (1x); the levels 0.5x, 0.75x and 1.5x scale these
      values uniformly; energy rows: empty (wholesale prices are not scaled)". The energy-rows wording is unchanged.
  - **l. 339 / 364 / 391 / 434, `record_price_multiplier`** (S6 base, S6 half, S7, S8).
    - Before: "record identifier of the flexibility-price level: the multiplier applied to the flexibility-price
      arrays of the case-study files (the paper's level, price_level, is this value divided by the base-level
      multiplier 2)".
    - After: "record identifier of the flexibility-price level, kept to match each row to its evaluation record; the
      level it denotes is the column price_level (lookup: 1.0 = 0.5x, 1.5 = 0.75x, 2.0 = 1x, 3.0 = 1.5x; see
      Conventions)".
- No other README line changed apart from the R5 lines in F5. D8.1 checks this against the draft-2 README.

**F3. R2: the old-label term is kept.**
- The terms and patterns are identical between the draft-2 and draft-3 records, and "old price label 2x / 3x" is
  among them.
- Positive control on v7's TeX: 15 / 13 / 2 / 8 / 66 hits, one count per term.
- Draft 3 has 0 hits. The ordinary-phrase negative control flags nothing.

**F4. R3: ranges only for three or more consecutive tables.**
- D80 before → after: "App.~C, Tables~C.1--C.2, C.4--C.5" → "App.~C, Tables~C.1, C.2, C.4, C.5".
- D1 keeps "Tables~C.1--C.4".
- No two-number range remains in any cell. This is checked by `v8d3_ranges_three_or_more` and D8.3.
- No location was removed from any row.

**F5. R5: the two V columns of `S9_aging_selected_plan.csv`.**
- The CSV is byte-identical to draft 2. Only the README descriptions changed.
  - `V_pair_eur`: "numerical variation V of the comparison with no storage, EUR" → "…, credit form: nu of
    F = I + Q - C_Salvage for every evaluation, including those re-optimized without the credit (the convention of the
    classifier of record; the V printed in Table S15 and used for every class), EUR".
  - `V_pair_without_credit_eur`: "the same for the cost without the credit (I + Q), EUR" → "numerical variation V of
    the same comparison, no-credit form: nu of I + Q for every evaluation (not printed; not used for any class), EUR".
- Checks:
  - Each of the 5 rows of each column equals its record key exactly: `v8d3_r5_v_forms::*` and D8.6.
  - Table S15 prints 505.4 / 455.8 / 469.4, which is the credit column.
  - The Table S12 rows D1, D16, D36, D37, D40 and D41 carry the same V bitwise.

**F6. R6: locations added at 31667b4.** Each anchor occurs exactly once, and its line falls under the named section
heading (D8.4 reads `git show 31667b4:main.tex` from the read-only clone).

| Row | Draft 2 | Draft 3 | Anchor, line |
|---|---|---|---|
| D20 (F8) | 4.2; Table~C.3 | 4.2; 4.6; 5; Table~C.3 | "Its converter rating and location remain unresolved among the closest alternatives evaluated" (§4.6 Discussion, l. 1572); "…remained unresolved…" (§5 Conclusions, l. 1628) |
| D21 (F14) | 4.2 | 4.2; 4.6; 5 | the same two anchors |
| D47 (F5.2) | 4.4, Table~7; Table~C.1 | 4.4, Table~7; 4.6; Table~C.1 | "At 1.5 times the base prices, the net saving of the same fixed investment more than doubles" (§4.6, l. 1567) |
| D51 (R5.sel) | 4.4, Table~7; Table~C.4 | 4.4, Table~7; 5; Table~C.4 | "at the tested discount rates up to 8\% for which the plan met the budget" (§5, l. 1634) |
| D52 (R8.sel) | 4.4, Table~7; Table~C.4 | 4.4, Table~7; 5; Table~C.4 | the same anchor |

- The written-value checks:
  - D20 and D21 use "unresolved" with the not-significant check; their classes are indistinguishable and unresolved.
  - D47 uses "more than doubles" with the ratio check against D1.
  - D51 and D52 use "positive savings" with the sign check (−85.7 and −22.7 k€, improvements).
- `written_in_paper` gains "; more than doubles" (D47) and "; positive savings" (D51, D52).
- Row numbers and order are unchanged; the check `v8d3_r6_added_locations` compares them with the results_v5
  provenance.

**F7. Table S12 layout: at most 3 lines per row; margin 1.24 cm.** Evidence: `s12_width_margin_sweep.json` (script
`supp8d3_s12_width_sweep.py`, the draft-2 sweep re-based on the draft-2 widths), `s12_measure_draft3.json` and
`s12_rows_draft3.csv`.
- **Sweep.** The sweep ran on the draft-3 `s8.tex` (sha256 `e2c3db9f…`, equal to the committed results_v6 `s8.tex`).
  - The smallest widths that hold every row in ≤ 3 lines are Comparison **7.48 cm** and Where **3.23 cm**. At
    3.22 cm, D1 takes 4 lines.
  - Class 2.29 cm without hyphenation is not overfull; 2.28 cm is.
  - Largest margin: **1.24 cm**. The table is 526.553 pt and the text width 526.945 pt. At 1.25 cm the table is
    0.177 pt overfull.
  - So the S12 layout is the draft-2 layout, unchanged.
- **The built fragment, measured with its own geometry:**
  - **maximum 3 lines per row**, with 0 rows over 3 (1 line ×4, 2 ×67, 3 ×29, as in draft 2);
  - control read back exactly;
  - plain and strict builds have 0 overfull boxes; S8 is 4 pages.
- **Changed rows:**
  - No row's maximum changed.
  - The Where column grew from 1 to 2 lines in D47 only; D80 stays at 2 lines.
  - D20, D21, D51 and D52 stay at 1 line in Where.

**F8. Full numeric diff draft 2 → draft 3: no printed numeric change** (D8.7).
- CSV numeric cells changed: **0**.
- CSV text cells changed: 9.
  - `where_in_paper` of D20, D21, D47, D51, D52 and D80;
  - `written_in_paper` of D47, D51 and D52 (the words of the added locations).
- TeX: every fragment except `s8.tex` is byte-identical, `supplement.tex` included. `s8.tex` has no numeric-token
  change outside the Where cells.
- Every label has the same section, table and figure number. Pages: 39 → 39.
- Locations and status are the same as draft 2. Provenance records `draft: 3`.

**F9. R4.**
- The record's `predecessor` is still v7 (`SRP1_supplement_v7_5982b57c.zip`), the same as draft 2.
- `superseded_drafts` (also under `v8`):

| draft | dir | record sha256 | zip | zip sha256 | PDF sha256 | pages | commit |
|---|---|---|---|---|---|---|---|
| 1 | `manuscript_review/supplement_v8_draft_0094530` | 8d54e405… | `SRP1_supplement_v8_draft_c05ebdab.zip` | `c05ebdab9c57c91a9a2a8a5d02cb2703c7921a900f8f1ad01f98e485b6ec22c1` | `3bf285a8e4739389d14976c3d342199c326d6a2113dd4a98636307c2429cb65c` | 39 | 84afb29e |
| 2 | `manuscript_review/supplement_v8_draft2_31667b4` | c4714936… | `SRP1_supplement_v8_draft2_85e7637a.zip` | `85e7637a5bed01c462e0a3bf18c90189db62ba222e589d0a247f39a5718154c7` | `aaf569c592daa7f27c61ab6ba759113ac570d9b59bf636a9789b787487f90ab6` | 39 | 8adcf972 |

- Each entry was checked against the files on disk and against each draft's committed, clean record. The generator
  check `v8 draft 3 (R4)` ×2 and D8.5 cover this.

**F10. Zero solves.**
- Every run reports solve and exec counts of 0, permitted and blocked, and pickle 0/0. That covers the generator
  (canonical, scratch and the regenerations), both writers, and the verifier with its W180a module.
- The generator checks the declared count of 0 exactly.
- The sweep, measurement and comparison scripts import nothing from the project; they run only Tectonic and
  `git show`.

## Commands run

All runs were attached and sequential, with both streams captured, using
`/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python`.

1. Trial runs into scratch: `supp6_results.py --v8-at 31667b4 --v8-rev 3 --out <scratch> --compile-test <scratch>`
   (1514/1514) and `supp6_inputs.py --v8-draft3 --out-dir <scratch>` (94/94).
2. `supp8d3_s12_width_sweep.py supp7_measure_s12.py <trial s8.tex> supplement_v8_draft2_31667b4/supplement.tex <scratch>
   <json>`.
3. Canonical parts: `supp6_inputs.py --v8-draft3` (logs in `inputs_v5/build_*.log`) and
   `supp6_results.py --v8-at 31667b4 --v8-rev 3` (logs in `results_v6/logs/`).
4. A scratch draft 3 with `gen_supplement.py --v8-draft-at 31667b4 --v8-rev 3 --out-dir <scratch>`, then the verifier
   on it, five times. Runs 1, 2 and 4 reported FAIL, each time because of a defect in the verifier, not in the
   build: the paper's words counted as numbers, the README rule line, the term-name comparison, a control expectation
   and an S12-row filter. Runs 3 and 5 reported PASS. The corrections are in `54c371ce`.
5. Canonical `gen_supplement.py --v8-draft-at 31667b4 --v8-rev 3`, followed by `verify_supplement.py --v8-draft3`.
6. `supp7_measure_s12.py` on results_v6 `s8.tex` with the draft-3 preamble (`MEAS_ROWS_CSV` set).
7. `regen_logs/run_regens.sh`, then `regen_cmp.py <scratch> > regen_cmp.txt`.
8. The verifier on draft 1, draft 2 and v2–v5.

## Unexpected findings

1. **The paper's wording for D20.** §4.6 and §5 say the converter rating "remain[s] unresolved". The D20 pair is
   classed indistinguishable (+2.67 k€ < R), and the Expert's ruling of 2026-12-10 distinguishes the two classes. The
   §4.2 sentence (l. 1371) already uses "unresolved" for both. The not-significant check accepts either class, so this
   is a paper-wording point for the author, like the §4.3 item.
2. **A provenance formula string.** `results_v6/provenance.json` `formulas/price_level` still reads "paper level =
   record multiplier / base-level multiplier (2)". It is a provenance formula, not in the zip or the README, and was
   left as is.
3. **The compile test is missing from the canonical results_v6.** I built the canonical results_v6 without
   `--compile-test`; results_v5 had it. The compile test passed on identical fragments in the trial and in the
   regeneration (exit 0, 0 errors, 0 undefined, 0 overfull, 20 pages). Those are the only differences between the
   canonical and regenerated results_v6: 2 checks and the summary leaves.

## Not confirmed

- **Rendered PDF.** The layout of the PDF was checked by measurement (`\prevgraf` line counts, overfull boxes), not by
  viewing pages.
- **Wider R6 scope.** The statements in Blocked item 4 were not located and not measured.
- **Other class-only statements.** Beyond the three statements the draft-2 report listed, I did not search
  `main.tex` at 31667b4 for further class-only statements.
- **Other manuscript files.** As in draft 2, only `main.tex` was read. `highlights.tex` was read through the writer's
  existing anchors.
