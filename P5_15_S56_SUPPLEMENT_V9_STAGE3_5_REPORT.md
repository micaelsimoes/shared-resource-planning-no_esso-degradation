# P5.15 S56 — Supplement v9, stage 3.5: reproducibility of the 17 comparisons (Planner report, 2026-12-19)

**Order** (author, 2026-12-19):
- Draft 3 rev 2 is the approved baseline.
- Implement the S8 reproducibility proposal `JES_S8_reproducibility_proposal.zip`: commit `67ccd948`, sha256 77f0f562…, verified by the Planner.
- Independently validate the 27 inputs against the source records, and verify all 100 comparisons against the resulting archive.
- Keep the printed supplement unchanged. No solves.

Predictions U1–U6 were recorded in `0e39b652` before the run.

**Candidate:** `manuscript_review/supplement_v9_draft3r3_43f4a56/` (draft 3 revision 3).

| File | sha256 |
|---|---|
| `SRP1_supplement_v9_draft3r3_47fcea26.zip` (12,520,976 B) | `47fcea26fbf3db8a4a52c3d158819e1436614ee485d0a3db07a5a435b0988b28` |
| `supplement.pdf` (34 pages) | `2fb131cd1c7bfe0b5e5d32c0a04ea081758ad5fe723d3509484a4c6dbd1c1e3c`, **byte-identical to the approved revision 2** (Planner `cmp`) |
| `supplement_v9_draft3r3_43f4a56_record.json` | `a850601245bddc07c9f4759916a8627bf6d22172f2a06343e324b7cf2b358688` |

Evidence: `manuscript_review/supplement_v9_draft3r3_evidence/`, with `WORKER_REPORT_W-v9k.md` saved verbatim and hashed.

## Decisions needed

1. **Accept revision 3 as Stage 3.5?** Recommendation: accept. If you do, push it, or authorize me to push. The previous push from this session failed for lack of credentials.

Planner rulings already taken (implementation choices, no author action needed):
- The README's terminology scan flags `generation_cost`, a value of the new `quantity` column that matches a production function name. It is exempted for that column only, and the exemption is recorded. The proposal's identifiers are kept rather than renamed, so the CSV stays identical to the proposal's `extract_inputs.py` output.
- The CSV is written by the results-part writer and packed by the generator.
- The formulas sit in the CSV's README file block, under "Recalculating the 17 comparisons".

## Blocked on the author

- **Push after acceptance.** The branch is 4 commits ahead of origin (`cc2ab490`, `bd1de5b9`, `72f4fa40`, plus this report's commit):

```bash
git push origin feature/derivative-free-planning
```

- Two untracked files at the repository root, `scan_hits.json` (dated 25 Oct) and `supplement_v9_draft2r4_evidence/` (stray revision-4 test output), predate this stage. They are harmless; deleting them is your call.

## Changed

- `0e39b652`: design and predictions.
- `cc2ab490`: writers, `--v9-draft3-rev 3` (default stays 1).
- `bd1de5b9`: results part `results_v9d3r3/`. It is revision 2's part plus the new CSV.
- `72f4fa40`: draft and evidence.

**Files and fields added.** The archive is revision 2's plus one file; only `README.md` and `SHA256SUMS.txt` otherwise change (Planner unzip check):

- **`S8_comparison_inputs.csv`**, 27 rows, columns `evaluation`, `quantity`, `index`, `amount_EUR`. LF line endings, full precision. The quantities:

  | `quantity` | `index` | evaluations | rows |
  |---|---|---|---|
  | `flexibility_cost_internal`, `generation_cost` | `horizon` | E64, E66 | 4 |
  | `operating_cost_undiscounted` | 2025, 2030, 2035 | E14, E17, E23 | 9 |
  | `pilot_planning_cost` | k_star and 175 | E14–E20 | 14 |

  The results-part writer generates the file from the four source records. Each record's hash is checked against the proposal's `provenance.txt`, and its mapping to the S7 rows is asserted. After CRLF→LF it is byte-identical to the proposal's CSV (Planner check).

- **README:**
  - a row in the Files table;
  - a file block for the new CSV: the column table and quantity definitions;
  - **"Recalculating the 17 comparisons"**, which gives:
    - the notation;
    - the terminal-credit assumptions (L = 5/15, B, H, M, K) and the formula for each of D49, D50, D65, D66 and D85–D87, by convention (i)–(v) of Table C.3;
    - the fixed-schedule F(i, r) and the D89 crossing;
    - D62 and D63 as components;
    - the D68 allowance;
    - the stated limit that D65 reproduces the fixed-dispatch value only.

  It follows the README conventions: nothing is attributed to the article that it does not print, and there are no version references. The proposal's "Optional calculation check" is omitted because `reproduce.py` stays internal, as the proposal recommends.

- **Unchanged:** the printed supplement (every `.tex`, the PDF, all 21 figures, the `.aux`), every number, class, D-identifier, manuscript reference and all numbering. S7 and S8 CSVs are byte-identical.

## Found

| | Prediction | Outcome |
|---|---|---|
| U1 | PDF and every `.tex` byte-identical to rev 2 | **Held** |
| U2 | Archive = rev 2 + the CSV (4/9/14 rows); otherwise only README and SHA256SUMS change | **Held** |
| U3 | Source hashes match `provenance.txt`; `validate_sources.py` passes; an independent extraction equals the 27 values exactly | **Held** |
| U4 | All 100 reconstruct from the archive alone; the 16 monetary values within 1e-5 €, D89 within 1e-8 pp; F(i, 2 %) = S7 F | **Held.** Max error 4.77e-7 € (D52) and 5.4e-12 pp (D89). The parenthetical "≤ 3.6e-7 €" quoted from the proposal holds only under Python ≥ 3.12 (see below) |
| U5 | No number, class, identifier or numbering change | **Held** |
| U6 | All earlier releases reproduce, incl. draft 3 revs 1–2 | **Held.** 36 jobs; 12 earlier verifiers PASS; rev 3 deterministic |

**Validation of the 27 inputs against the source records:**
- `pilot_result.json`: run labels x0_i1…staged_i1 map to E14–E20, with c_star = S7 k_star and per-cycle F equal to S7 at k_star, 175 and 300.
- `sp_compare.json`: x0 and n5 map to E64 and E66; F, I, credit and gross equal S7 exactly.
- `discount_repricing.json`: x0, unit and n5 map to E14, E17 and E23; its evaluation directory is the S7 source. ΣQ at 2 % equals S7 Q within 4.8e-7 €.
- Both the writer and the verifier extract the 27 values independently and agree exactly.

**Independent reconstruction of all 100 comparisons**, from the archive alone. Full table: `verify_v9_draft3r3/verify_supplement_v9_draft3r3_reconstruction.csv`, 100/100 within tolerance.

| Group | Rows | Max \|error\| |
|---|---|---|
| Existing operand checks (EUR / % / GWh) | 83 | 0.0 € / 3.7e-11 pp / 0.0 |
| Terminal credit: D49, D50, D65, D66, D85–D87 | 7 | 3.0e-8 € |
| Fixed operation at other rates: D51, D52, D90–D93 | 6 | 4.8e-7 € |
| D89 (discount rate at which the fixed-operation difference is zero) | 1 | 5.4e-12 pp |
| Scenario-set components: D62, D63 | 2 | 0.0 € |
| Pilot allowance: D68 | 1 | 0.0 € |

- The verifier's implementation is its own; it does not import the proposal's code.
- The Planner recomputed a further sample independently from the unpacked archive: D49, D51, D62, D68, D86, D89, D92 and F(i, 2 %). Each matched to the same errors.
- **Proposal scripts** (`python -I`, empty scratch directories):
  - `extract_inputs.py` reproduces the proposal CSV byte for byte;
  - `validate_sources.py` passes;
  - `reproduce.py` reproduces all 17 on the rev-3 archive.
  - Its reconstructed column differs from the proposal's `results.csv` by ≤ 1.2e-7 € (D51, D52) and 6e-12 pp (D89). The cause is that Python 3.12+ `sum()` uses compensated summation. Under Python 3.14 the output is byte-identical to `results.csv`; under the canonical 3.11 it is not, on either archive. This is a floating-point detail, far inside every tolerance.

**Case assumptions checked** against main.tex at 43f4a56 and the code:
- 15-year calendar life (l. 1201);
- 2 % rate (l. 1211);
- investment discounted from the installation year and linear in converter rating (l. 481, 483);
- credit discounted from the horizon end (l. 548);
- remaining life T_Rem = y_Inv + T_Cal − y_End (l. 605), giving L = 5/15;
- conventions (i)–(v) of Table C.3 (l. 2502–2537).

The per-evaluation credit table equals the formulas to 1.75e-10 €.

**Negative controls: 17/17 caught.** The 7 new ones:
- an input +1 €;
- a row removed;
- a duplicate row;
- E17 relabelled E18;
- inputs present but only seven rows checked;
- a source hash mismatch;
- the README D49 formula altered.

**Run conditions:**
- Zero solves, zero pickle loads, zero model builds.
- Canonical cache unchanged.
- 0 LaTeX warnings, undefined references or overfull boxes.

## Remaining limitations

- **What is and is not certified.** The 100 checks certify the **difference** column only. They do not certify:
  - the D65 bracket: only its fixed-dispatch endpoint is reconstructed;
  - the discount-rate resolution bars (D51, D52, D90–D93);
  - the V, ν and A terms;
  - the classifications;
  - the optimization trajectories or their convergence.
- **The terminal-credit rows rest on stated case assumptions** (L, the converter factor, E54/E55 without credit), which the README states. They are not on a separate archived value.
- **D68 uses the pilot records:** they show how the screening allowance was obtained, but do not establish convergence of a nonconvex problem.
- **Fixed-operation rows (D51, D52, D89–D93) hold the schedule fixed.** They do not infer what a re-optimized plan would do at another rate.
- **Interpreter dependence:** results reproduce to ~1e-7 € depending on the Python version's float summation. The README gives formulas, not a pinned interpreter.

## Not confirmed

- **The interpreter that produced the proposal's `results.csv`.** Shown only by reproduction: 3.14 matches byte for byte, 3.11 does not.
- **The PDF was not re-rendered.** It is byte-identical to the approved revision 2, whose previews are committed.
