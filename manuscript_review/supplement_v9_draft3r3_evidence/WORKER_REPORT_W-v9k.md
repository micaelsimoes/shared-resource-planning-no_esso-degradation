# Worker Report: W-v9k (Stage 3.5, supplement v9 draft 3 revision 3)

(Returned by the Worker in its final message; saved verbatim by the Planner, 2026-12-19.)

## Blocked on Planner

Nothing is blocked. All three commits are made, none pushed. Three implementation choices need your ruling, plus one prediction detail:

1. **I added an exemption to a generator check.** The terminology scan flagged `generation_cost` three times in the new README section (lines 461, 470, 509). It is one of the four values of the new CSV's `quantity` column, but the production code also has a function of that name (`model_construction_helpers.generation_cost`, model_construction_helpers.py:2103).
   - I added a `data_identifiers` option to gen_supplement.py. It is declared only for rev 3: the column `(S8_comparison_inputs.csv, quantity)`.
   - Its values are masked the way the archive's own file names already are. A check confirms the mask hides only function-name matches of those four values.
   - The record lists it under `terminology_scan.data_identifier_exemption`, with all three masked hits.
   - Earlier modes are unaffected: every one reproduces byte for byte.
   - Options: (a) accept the exemption; (b) rename the quantity in the CSV. Option (b) departs from the proposal's identifiers and from the values extract_inputs.py produces.
2. **I read "the generator" as supp6_results.py.** The CSV is written by the results-part writer (new function `v9d3r3_comparison_inputs`), and gen_supplement.py packs it.
3. **The README formulas sit inside the CSV's file block, after the column table**, under a heading "Recalculating the 17 comparisons". There is no separate top-level section.
4. **One sub-figure of U4 is not met.** The proposal quotes a maximum error of 3.6e-7 €. Under the canonical Python 3.11 the maximum is 4.77e-7 € (D52). The 1e-5 € tolerance, which is what the prediction requires, holds with a large margin. The reason is explained under Found.

## Changed

**Commits on feature/derivative-free-planning (not pushed):**
- **cc2ab490: writers.** New mode `--v9-draft3-rev 3` in supp6_results.py, gen_supplement.py and verify_supplement.py. The default revision stays 1. 1,112 lines added, 32 removed, across the three files.
- **bd1de5b9: results part** `manuscript_review/supplement_v9_build/parts/results_v9d3r3/`, 34 files. It is rev 2's part byte for byte plus `csv/S8_comparison_inputs.csv` (sha256 1368c1f2dadce271937a67afcb2a9caca0172e5ecc2fc914000697322e11d529), plus the supp6 logs.
- **72f4fa40: draft and evidence.**
  - Draft directory `manuscript_review/supplement_v9_draft3r3_43f4a56/`:
    - zip `SRP1_supplement_v9_draft3r3_47fcea26.zip`, sha256 47fcea26fbf3db8a4a52c3d158819e1436614ee485d0a3db07a5a435b0988b28, 12,520,976 bytes;
    - PDF 2fb131cd…, 34 pages, the same as rev 2;
    - record a850601245bddc07c9f4759916a8627bf6d22172f2a06343e324b7cf2b358688.
  - Evidence directory `manuscript_review/supplement_v9_draft3r3_evidence/`: 157 files, including SHA256_INVENTORY.txt (156 entries) and commands.txt.

**What the archive gains:**
- `S8_comparison_inputs.csv`: columns evaluation, quantity, index, amount_EUR; LF line endings; values written with full-precision repr. 27 rows:
  - 4 scenario components (E64 and E66: `flexibility_cost_internal` and `generation_cost`, horizon);
  - 9 values of `operating_cost_undiscounted` (E14, E17, E23 × 2025, 2030, 2035);
  - 14 values of `pilot_planning_cost` (E14 to E20, each at k_star and at 175).
- README: one new row in the Files table, and one file block containing:
  - the column table;
  - a quantity table;
  - notation;
  - the terminal-credit assumptions (L, B, H, M, K) and the D49/D50/D65/D66/D85/D86/D87 formula table;
  - F(i, r) and the D89 bisection;
  - D62/D63 and D68;
  - the D65 fixed-dispatch limitation.

  The guide's "Optional calculation check" is left out, and the section contains no version references. The full text is in `diffs/readme_v9_draft3r2_vs_v9_draft3r3.diff`.
- SHA256SUMS.txt is regenerated.
- Everything else is byte-identical to rev 2, including S7_evaluation_record.csv and S8_pairwise_comparisons.csv.

**Record fields:**
- `v9.predecessor_revision`: rev 2, commit 8bb86797, zip 072b4cae, PDF 2fb131cd, record 4c44d073.
- `v9.rev` = 3, `task` = W-v9k, `stage_label` = 3.5.
- Also added: `stage_3_5_order`, `stage_3_5_proposal`, `stage_3_5_added`, `comparisons_made_reproducible`, `printed_supplement`, `unchanged_from_rev2`.
- The part's provenance has `v9_draft3r3` with the sources, the mapping and the comparison against the proposal.

## Found: predictions U1–U6

- **U1 (PDF and every .tex byte-identical to rev 2): holds.**
  - s1–s9.tex, supplement.tex, 21 figures, the PDF (2fb131cd) and the .aux are all byte-identical.
  - All 47 labels have the same number and page; 34 pages.
  - 0 warnings, 0 overfull boxes, 0 undefined references.
  - Checked in the generator's `printed_as_record` check, verifier R2, and `diffs/`.
- **U2 (archive = rev 2 + the CSV; only README.md and SHA256SUMS.txt otherwise changed): holds.**
  - 38 entries (37 + 1).
  - Differing entries: README.md, SHA256SUMS.txt and the added CSV only.
  - The 4/9/14 composition is confirmed.
- **U3 (sources match provenance.txt; validate_sources.py passes; independent extraction equals the 27 values exactly): holds.**
  - The four source JSON hashes equal provenance.txt and are checked before parsing:
    - pilot_result.json c49ac8a0…
    - sp_compare.json 7f4bdc87…
    - discount_repricing.json 2446d5e3…
    - tv_repricing.json e9309dd2…
  - Both my writer and the verifier's separate extraction reproduce the 27 values exactly.
  - The row mapping to S7 is asserted:
    - pilot runs: c_star = k_star, and the per-cycle files' sha256 equal S7 provenance. Per-cycle F differs from S7 by 0.0 at k_star, at 175 and at 300.
    - sp_compare: F, I, TV and gross equal S7 exactly.
    - discount_repricing: the eval_dir equals the S7 F path; ΣQ at 2 % differs from S7 Q by E14 4.77e-7, E17 −3.58e-7, E23 0.
  - validate_sources.py: rc 0, empty stderr.
- **U4 (all 100 reconstruct; 16 monetary within 1e-5 €; D89 within 1e-8 pp; F(2 %) = S7 F): holds.** The 100-row table is `verify_v9_draft3r3/verify_supplement_v9_draft3r3_reconstruction.csv`, 100/100 ok. Maximum absolute errors:

| group | rows | max abs error |
|---|---|---|
| existing operand checks, EUR | 76 | 0.0 |
| existing operand checks, % | 6 | 3.74e-11 |
| existing operand checks, GWh | 1 | 0.0 |
| terminal credit | 7 | 3.02e-8 € |
| reweighted cost, EUR | 6 | 4.77e-7 € (D52) |
| D89 | 1 | 5.37e-12 pp |
| scenario-set components | 2 | 0.0 |
| pilot allowance | 1 | 0.0 |

  - F(i, 2 %) minus S7 F: E14 4.77e-7, E17 3.58e-7, E23 0 (tolerance 1e-5 €).
  - The old operand check (R8) matches 83 and cannot evaluate exactly the 17.
  - My independent reconstruction equals reproduce.py's output under Python 3.11 bit for bit for all 17.
  - The proposal's "≤ 3.6e-7 €" holds only under Python 3.12 or later (see the cross-check section).
- **U5 (no number, class, identifier or numbering changes): holds.** The S7 and S8 CSVs are byte-identical, and the record map is equal.
- **U6 (all earlier releases reproduce byte for byte): holds.**
  - 36 jobs, all rc 0, all stderr empty.
  - Zip and PDF identical for v2–v8, v8 drafts 1–4 and v9 draft 1.
  - Draft 2 rev 1 reproduced against the W-v9b scratch build (lmtt cache copy): 36 of 38 files identical.
  - Draft 2 revs 2–4, draft 3 rev 1 and draft 3 rev 2: parts identical, zip and PDF identical.
  - The only differences are the same two non-printed files as in W-v9j: the Tectonic stdout rerun-note order, and record fields such as git_head and out_dir.
  - All 12 earlier verifiers PASS: v9 draft 1, v8 final, v8 drafts 1–4, draft 2 revs 1–4, draft 3 revs 1–2.
  - Rev 3 is deterministic: two scratch rebuilds (committed part and scratch part) give identical part, zip, PDF, .aux, 10 .tex and 21 figures.
  - Boundary test PASS. Its JSON differs from rev 2's only in `supp6_results_sha256`, as expected.

**The 17 reconstructed values (verifier, Python 3.11):**
- D49 −234464.53088116646
- D50 −390132.15584874153
- D51 −85684.3033913374
- D52 −22747.98555791378
- D62 −782567.7520175278
- D63 −280633.8728507757
- D65 −284547.08978009224
- D66 −338071.73465001583
- D68 17494.04935669899
- D85 −10347.028318255703
- D86 −9519.561120241444
- D87 3495.5441794395447
- D89 3.3352060269607464 %
- D90 −60019.66355895996
- D91 23837.35107076168
- D92 59004.60909676552
- D93 −273784.8539825678

All agree with the archived values within the tolerances above.

**Proposal scripts (cross-checks)** were run with `python -I`, assertions on, each from a new empty scratch directory. Logs are in `proposal_scripts/` and the comparison in `proposal_scripts/crosscheck_summary.txt`.
- **extract_inputs.py** (repository root): rc 0.
  - Its output is byte-identical to the proposal's CSV (8f7b2adc, CRLF).
  - It matches the archive CSV row for row and value for value.
  - It is not byte-identical to the archive, because of CRLF versus LF; after converting CRLF to LF the bytes are identical.
- **validate_sources.py** (root and the unpacked rev-3 archive): rc 0, three "Verified…" lines.
- **reproduce.py** (rev-3 archive, with and without the CSV argument): rc 0, 17 rows; maximum absolute_error 4.77e-7.
  - It is **not byte-identical to the proposal's results.csv**. The archived column is the same; the reconstructed column differs for D51 (1.19e-7), D52 (1.19e-7) and D89 (6.1e-12 pp).
  - Running it on the Stage 2 rev 3 archive 3c42c8a2, which the proposal names as results.csv's source, gives the same output as on rev 3, so the archive is not the cause.
  - Running it under the non-canonical Python 3.14 (`/opt/homebrew/opt/python@3.14`, explanatory only) gives output byte-identical to results.csv.
  - Cause: from Python 3.12, `sum()` of floats uses compensated summation (line 46 of reproduce.py).
- **reproduce.py on the rev-2 archive** (the seven-row run): byte-identical to archive_only.csv.

**Negative controls: 17 of 17 caught.**
- The 10 existing controls (Y2, Y3, Y6, Y8×3, Y9, Z×3) are kept.
- The 7 new controls:
  - an input +1 € (E64 flex);
  - a row removed;
  - a duplicate row;
  - E17 relabelled as E18;
  - inputs present but only the seven credit rows checked;
  - a source sha mismatch (tv_repricing, one byte);
  - the README D49 formula altered (−K to +K).

**Assumption checks** (verifier R10, file:line):
- main.tex at 43f4a56:
  - calendar lifetime 15 years, l.1201;
  - horizon and periods, l.1149;
  - 2 % discount rate, l.1211;
  - investment discounted from the installation year, l.481, and linear in converter rating, l.483;
  - credit discounted from the end of the horizon, l.548;
  - remaining life T_Rem = y_Inv + T_Cal − y_End, l.605;
  - Table C.3 = tab:res_tv_conventions, ll.2502–2537, conventions (i)–(v) and "No terminal credit" at ll.2514/2516/2518/2520/2522/2524.
- Production code: shared_energy_storage_data.py:382, 400, 1075, 1076, 1083, 1084; shared_resources_planning.py:3961.
- Case data: calendar_life_years 15; Years 2025/2030/2035 × 5; DiscountFactor 0.02.
- K = 52060.421198723954. The credit table from tv_repricing equals the formulas to 1.75e-10.

**Zero solves:**
- Guards: 0 solves and 0 pickle loads in supp6, gen, the verifier and the boundary test.
- Model-build probe: supp6 0, gen 0, verifier 0; positive control 2.
- Canonical Tectonic cache: 376 files; before, after and final inventories are identical, and equal rev 2's final inventory.

## Not confirmed

- **Whether results.csv was actually produced under Python 3.12 or later.** I showed that a 3.14 run reproduces it byte for byte and that the 3.11 run does not, on both the Stage 2 rev 3 archive and the rev-3 archive. The proposal's text (JES_S8_reproducibility.md, line 26) names the archive but not the interpreter.
- **Rendered page images or a text diff of the PDF**: not produced. The PDF is byte-identical to rev 2, whose renders are already committed in the rev-2 evidence.
- **Two untracked files at the repository root**, `scan_hits.json` (dated Oct 25) and `supplement_v9_draft2r4_evidence/` (Dec 19 14:30). Both predate this task. I left them untouched and did not stage them.
