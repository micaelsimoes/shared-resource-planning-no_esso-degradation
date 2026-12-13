# P5.15 S56 — Supplement v8, final build and final number audit at Overleaf b5e6550 (2026-12-13)

Zero solves. Final supplement v8 is built at Overleaf `b5e6550bbe50f391ae439ef958efc800ecaeb288`, the commit the author
named and the Expert compiled. It applies the Expert's numbering map (0094530, confirmed for b5e6550) and every draft
ruling. The final audit met every recorded expectation.

## Decisions needed

None for the supplement.

## Blocked on the author

1. **Manuscript typo at b5e6550, l. 1469.** "Appendix~" was lost before `\ref{app:sensitivity_details}` (31667b4 had
   it), so the sentence prints "C reports the same aging comparison for the reference unit…".
   - Restore "Appendix~" before packaging.
   - It affects neither the supplement nor the audit: no anchor uses that `\ref`, and the line's numbers are audited
     by phrase.
   - Fixing it creates a new Overleaf commit. If that commit changes only this word, the supplement and this audit
     remain valid. Anything more needs one re-run of the two final commands (below).

## Changed

| Commit | Content |
|---|---|
| `9b469f1d` | Writer anchors for the b5e6550 wording; failed anchors now exit cleanly with `CHECK FAILED` (no traceback); `verify_supplement.py --v8-final` (D0–D6 + D10 vs draft 4); audit anchors for b5e6550 (memory unit check; new verdict "no class word (undetermined)") |
| `c091a200` | `manuscript_review/supplement_v8/`, `manuscript_review/supplement_v8_final_evidence/`, audit dirs `number_audit_v8_final_b5e6550/`, `number_audit_v8_repro3_b55d2c51/`, `number_audit_v8g_controls/`, Worker report |
| `feb5383e` | Worker report wording |

**Final files** (checksums verified by the Planner):

| File | Size | sha256 |
|---|---|---|
| `manuscript_review/supplement_v8/supplement.pdf` (39 pages) | 498,975 B | `e6598943d799259ac5e56d49fbec81cfbeafd26af471c81740d9faaa94b45ba3` |
| `manuscript_review/supplement_v8/SRP1_supplement_v8_9a1a760b.zip` | 12,492,046 B | `9a1a760b57ec1b5de1cdaf22c1a9607edc923eb27289cea5f268989cd15cb47a` |

**Record:** `supplement_v8_record.json`.

- 224/224 checks.
- Status "final — Overleaf b5e6550", not a draft.
- Predecessor v7; drafts 1–4 are named as superseded.

## Found

### Verification summary

- **Pre-build assertions passed.** Clone HEAD = b5e6550 (author's pull, reflog 2026-12-13 11:54:59). The working tree
  `main.tex` equals the commit, and the writers were committed and clean.
- **Compile:** 0 warnings, 0 undefined or multiply-defined references, 0 overfull boxes. The verifier's final mode
  passes, with its planted-change controls caught.
- **Numbering the paper cites is unchanged.** Sections S2, S3, S4, S6, S7, S8, Table S5 and Figs S1 (wholesale prices)
  and S2 (flexibility prices, 1×) keep their numbers. S9 is new.
- **Draft 4 → final:** 0 numeric cells changed and no class changed. The text changes are:
  - the S12 caption sentence "The locations in the paper are provisional." is removed, and so is "(provisional)" in
    the README;
  - two cells of the S8 CSV column `written_in_paper` (not printed) now carry the paper's word "undetermined": D20
    and D21.
  - **Accepted:** the column records what the paper writes. The classes are kept as the author asked: D20 "not
    significant (indistinguishable)", D21 "not significant (unresolved)".
- **Table S12:**
  - Every row is at most 3 lines: 4 rows at 1 line, 67 at 2, 29 at 3.
  - Side margin 1.24 cm.
  - Locations are final at b5e6550. The location map `supplement_v8_final_evidence/s12_location_map_v7_to_v8.csv`
    has 72 carried, 28 new and 8 dropped rows, and equals the draft-4 map on v7 ↔ v8 row numbers.
- **The 8 dropped v7 rows** (D10, D11, D12, D14, D23, D24, D50, D51) **are still absent** from `main.tex` and
  `highlights.tex` at b5e6550. The only value hit is "200" in "cycle 200" (l. 2034), which is unrelated.
- **Term scan:** 0 hits for "data-based", "price-taker", "original submission", multiples applied to prices, and old
  level labels. The v7 positive control finds 15 / 13 / 2 / 8 / 66.
- **Reproduction:** the v2–v7 and draft 1–4 zips regenerate identically.
- **Zero solves:** every run had the blocking solve guard armed, with all counts 0.
- **Planner checks:**
  - Pages 1 and 27 of the final PDF rendered and read.
  - Inputs text S1–S4 contains none of the passages changed at b5e6550. That diff touches only the nomenclature,
    l. 1371, 1465, 1469, 1550, 1556, 1572 and 1628, so the reused parts `inputs_v6` are current.
  - `highlights.tex` equals the highlights block in `main.tex` that the audit reads.

### Final audit summary (`data/SRP1/Results/P515S56/number_audit_v8_final_b5e6550/`)

**Scope:**

- The manuscript at b5e6550: Abstract, Highlights, §4.1–4.7, Tables 4–7, Conclusions, Tables C.1–C.5 and the Appendix
  C prose (170 tokens).
- Supplement S9, S7 E67–E73, the new S8 rows and the S8 row set.
- S1/S2 price data: 1× = 2.0 × the case files, checked cell by cell.
- A carried sample against v7 (seed 20261212).

**Method:** values are recomputed from the primary records, independently of the build.

| Verdict | Count |
|---|---|
| match | 672 |
| boundary (correctly rounded, within 0.01 of a midpoint) | 3 |
| no class word (undetermined) | 3 |
| mismatch / class-word mismatch / no source / anchor missing / unclaimed | 0 / 0 / 0 / 0 / 0 |

**Recorded expectations (Planner, before the run) against the outcome:**

- 0 mismatch: **held**.
- 0 class-word mismatch: **held**.
- 0 no-source, 0 anchor-missing, 0 unclaimed: **held**.
- Exactly the 3 carried boundary items: **held**. They are Table 4 passive cost 895.0 M€ (record 895.0499), S7 E68 Q
  664,558.3 k€ and S7 E71 Q 810,739.6 k€. The Expert accepted them as written.
- Positive controls all caught: **held**.

**The verdict "no class word (undetermined)"** is the three rewritten sentences: l. 1371, 1572 and 1628. They no
longer use a class word, and each attached comparison is not significant: rating +2.67 k€ is indistinguishable,
location +12.79 k€ is unresolved. The four class-word mismatches of the dry runs are therefore resolved:

- l. 1465 "not significant" for 0.74 k€ (indistinguishable): match;
- l. 1370 "not significant" for +12.8 k€ (unresolved): match;
- l. 1371, 1572, 1628: no class word.

**Memory:**

- "about 15~GiB" matches its record: 15.32 GiB child peak RSS, mean of the three scenario-set evaluations.
- "32~GiB" matches both the accounting record and 27 of 30 launch records.
- A unit control is caught: planting "15~GB" fails all three memory items.

**Audit reproducibility:** the extended script, run in the reproduction mode, reproduces the first audit (b55d2c51)
bitwise into `number_audit_v8_repro3_b55d2c51/`.

## Not confirmed

- **Page view.** The Planner viewed pages 1 and 27 only. The rest rests on the compile log (0 warnings / overfull) and
  the line measurement. Drafts 2–3 pages 2, 3, 26 and 38 were viewed earlier.
- **Outside the audit scope:** Appendices A and B, §§1–3, and the S1–S8 text outside the named rows. The §4.5 counts,
  which App. B.2 repeats, were audited in §4.5.
- **Figures.** Figures B1, B2 and SoH are hash-recorded record PDFs. Their drawings were not re-checked against their
  data.
- **Reproduction-mode memory unit.** The b55d2c51 reproduction mode still evaluates memory in decimal GB, by design,
  to reproduce that audit bitwise.

## Re-run at a later commit (only if needed)

The final mode writes to `manuscript_review/supplement_v8/`, which is now a cited artifact and must not be rebuilt in
place.

- **If a later commit changes only the l. 1469 word:** the anchors, numbers and locations are unaffected.
  - Re-run only the audit with `--manuscript-commit <new>` into a new directory (command in
    `P5_15_S56_SUPPLEMENT_V8_FINAL_WORKER_REPORT.md`).
  - Record that the supplement stands.
- **If a later commit changes anything else:** the build's output path must first be redirected to a new directory
  (a short Worker task), then the build and the audit re-run.
