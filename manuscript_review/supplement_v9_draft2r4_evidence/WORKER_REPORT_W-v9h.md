# Worker Report — W-v9h (Supplement v9 draft 2, revision 4)

(Returned by the Worker in its final message; saved verbatim by the Planner, 2026-12-19.)

## Blocked on Planner

Nothing is blocking. Revision 4 is built, verified and committed in 3 commits. **It is not pushed.** The branch is 4 commits ahead of origin: the Planner's d5ff73b7 plus my three.

Two optional items need a ruling only if the Planner wants them changed. Both are internal and neither is shipped in the archive.
1. **Stale per-row formula.** In the internal `provenance.json`, the per-row `relative_pct.formula` still reads "relative value as written in the paper" for D2, D7, D8, D42, D43, D44, D96 and D97. For D42 and D43 that is out of date given the new column description. The ruling named the column description only, so I left the per-row text unchanged.
2. **Old v7_no history.** The internal provenance block `s8_where_numbered_v8` (v8-era history) still has `v7_no` in its 100 rows, plus `dropped_v7`. I left it unchanged. The current D→v7 mapping is kept separately in `v9_draft2.v7_no_internal`.

## Changed

**Commits on feature/derivative-free-planning, staged by filename, not pushed:**
- `c7e78f24`: the writers.
  - `manuscript_review/supp6_results.py`, `gen_supplement.py` and `verify_supplement.py` now accept `--v9-draft2-rev 4`. The default stays 2, and choices are [1,2,3,4].
- `37322e78`: the results part.
  - `manuscript_review/supplement_v9_build/parts/results_v9d2r4/` (31 files).
  - The supp6 logs in `manuscript_review/supplement_v9_draft2r4_evidence/logs/`.
- `e6512a5c`: the draft and evidence.
  - Draft: `manuscript_review/supplement_v9_draft2r4_43f4a56/` (38 files plus SHA256_INVENTORY.txt).
  - Evidence: `manuscript_review/supplement_v9_draft2r4_evidence/` (117 files, including SHA256_INVENTORY.txt, 2.6 MB).

**Artifacts:**

| Artifact | sha256 |
|---|---|
| Zip `SRP1_supplement_v9_draft2r4_13bf937b.zip` | 13bf937b89875634e909da9a25665b3d1fa17ecdc48526a20145b824b1c3d12d |
| PDF (38 pages) | 33459c21de79161eed51da3f3548c05d354ed75807745cd6adb5873d554db79c |
| Record JSON | 9ff2ff4195d982626309386a076785046ebd48628c06e9684a713cd3909e9c5f |

- The record names revision 3 as the predecessor: its zip 3c42c8a2…, PDF 88b1b25d…, record hash, and commit 20102740. The predecessor check against the clean committed rev 3 passed.
- `v9_info` records the rev-4 rulings, the `relative_pct` description, the D58–D60 comparison text, the S8 numbering sentence and the v7_no handling. The v7_no handling covers the D→v7 mapping kept internally (72 carried D-numbers, 28 new), `columns_removed_vs_rev3`, and `cells_changed_vs_rev3`.
- Untouched:
  - `main.tex`; the Overleaf clone is still at 43f4a56, with only its pre-existing untracked `.DS_Store`.
  - v8 and all historical releases, and the rev 2 and rev 3 directories and evidence.
  - The canonical Tectonic cache: 376 files, inventory identical before, after and at the end.
  - The S9 text, including the Table S16 caption.
  - TASKS.md.

## Found

### Predictions H1–H5 against outcomes
- **H1 (no number, class or D-identifier changes): held.** The verifier's rev-3 view (X1–X10) equals rev 3: 44 cells changed versus rev 2, as in rev 3; 125 printed items found; status counts 81/10/9; D19 = 19.308722293258146; G4 not printed; 83 rows evaluable and 17 not machine-evaluable; `relative_pct` has the opposite sign only in D2, D42 and D43.
- **H2 (CSV changes only D58–D60 `comparison`, plus v7_no removed): held.** Exactly 3 cells changed, and rebuilding the CSV from rev 3 reproduces it byte for byte. The header now has 20 columns, with no other column shifted:
  - D58: `1.25 MVA/4 MWh at node 5 in 2030 - selected plan, 1.5x (implied by ""the highest among the four fixed plans"")` becomes `… 1.5x (comparison of the plans in Table C.1)`.
  - D59 (0.25 MVA/1 MWh at node 7 in 2025) and D60 (1 MVA/4 MWh at node 9 in 2030) get the same replacement.
- **H3 (PDF: only the sentence and D58–D60 change; 38 pages; no label changes): held.**
  - The word-level diff (`pdf_text/pdf_text_words_rev3_vs_rev4.txt`) shows only the numbering-sentence words and the D58–D60 phrase. Some tokens split differently (for example "[E60"+"−" versus "[E60−") because those rows rewrapped.
  - The line diff (`pdf_text/pdf_text_rev3_vs_rev4.diff`, 72 lines) also shows Table S12 rows moving between pages:
    - D17 moves from page 25 to 26;
    - D56 moves from 26 to 27;
    - D94 moves from 28 to 27.
  - D58–D60 stay on page 27 and are now 2 lines each, down from 3.
  - **Label page changes: none.** The `.aux` is byte-identical to rev 3 (a8c44546…).
  - 0 warnings, 0 undefined references, 0 overfull boxes. Built with Tectonic `--only-cached`.
  - The sentence uses `D1--D100`. It sits in the first paragraph of S8, immediately after "…or by the benchmark in Section~\ref{sec:supp-benchmark}." and before "For two plans, …".
  - In Table S12, "Table~C.1" is plain text, not a supplement `\ref`.
- **H4 (README changes only the ruled edits): held.** The diff against rev 3:
  - Files-table row: `| 100 | 21 |` becomes `| 100 | 20 |`.
  - S8 description: "or in this supplement" added, and "100 rows, 20 columns."; the author's numbering sentence is kept.
  - The `v7_no` row is removed.
  - The `relative_pct` row is replaced with the ruling text. The provenance column description matches it.
- **H5 (regeneration reproduces everything): held.** 25 jobs, all rc=0, in about 2 min 14 s.

**Reproducibility table** (zip and PDF hash prefixes; every entry matched its committed artifact):

| Release | Zip | PDF |
|---|---|---|
| v2 | 864a5779 | — |
| v3 | e6f5ce6a | — |
| v4 | d175ea0e | — |
| v5 | d2fa2172 | — |
| v6 | 5982b57c | 43476ced |
| v7 | 5982b57c | b981e947 |
| v8 | 9a1a760b | e6598943 |
| v8 draft 1 | c05ebdab | 3bf285a8 |
| v8 draft 2 | 85e7637a | aaf569c5 |
| v8 draft 3 | 230447e0 | 30b032ad |
| v8 draft 4 | b6d830a3 | 06eac73f |
| v9 draft 1 | b9de1544 | 1a6a7e32 |
| rev 1 | 6b4aa150 (lmtt scratch cache) | — |
| rev 2 | 9017fb56 | 60540200 |
| rev 3 | 3c42c8a2 | 88b1b25d |
| rev 4, rebuild C vs canonical | 13bf937b | 33459c21 |

- The rev 2, rev 3 and rev 4-C results parts each match 31/31 files. Only the record run fields and the order of Tectonic note lines differ.
- The earlier verifier modes (v9-draft1, v8-final, rev 1, rev 2, rev 3) all PASS. Their stdout is identical to the committed logs apart from paths, and the rev-3 evidence tables are identical.
- Determinism runs A, B and C give an identical zip, PDF, every `.tex` and `.aux`.
- The boundary test passes. Its stdout equals rev 3's apart from paths and the writer sha.

### Builds and checks
- supp6: 192/192 checks.
- gen: 229/229 checks, empty stderr.
- Verifier `--v9-draft2-rev 4`: PASS, 42 check lines, 0 failures, empty stderr.
- The new rev-4 delta check (X11) passed:
  - the archive differs from rev 3 only in README.md, S8_pairwise_comparisons.csv and SHA256SUMS.txt;
  - the D→v7 mapping is identical in the record and in provenance, and provenance is not in the zip;
  - all `.tex` files except s8 are equal;
  - 0 version mentions.
- Solve guards 0/0, pickle loads 0, model builds 0.

### Negative controls
All 25 were caught: the 20 carried over plus 5 new ones.
- `v7_no` reinstated in the CSV;
- the old D58 phrase back in the CSV;
- the old D58 phrase back in Table S12;
- the numbering sentence missing from s8.tex;
- the README saying "reported in the paper" without "or in this supplement".

### Other reader-facing v7 references
I searched 46 sources: the 35 archive members, the 10 `.tex` files and the PDF text. There are 0 v7 or other version mentions (`version_mentions_inventory.tsv`). The remaining v7 keys are all in the internal results provenance, which is not shipped:
- `s8_where_numbered_v8`: 101 keys;
- `v9_draft2`: 2;
- `summary`: 1.

### Preview observations
110 dpi images of pages 25–28 are in `previews/`. I inspected them visually.
- p25: the sentence is in the right place, and Table S12 starts and runs through D16.
- p26: D17–D55.
- p27: D56–D94. D58–D60 take 2 lines each, with "Table C.1" in plain text.
- p28: D95–D100.
- Table S12 rows are at most 3 lines on every page.
- The rev-3 page 27 is kept in `previews/rev3_page27/` for comparison, showing the old 3-line rows.

## Not confirmed
- The trial-A supp6 writer sha was not hash-recorded. The gen sha ef00eb3c is recorded in both records, supp6 was not edited after the trial, and the part is byte-identical (31/31).
- The row height of 3 lines or fewer was checked only visually and through the page text, not by a machine measurement of the layout.
- The version-mention search covered the archive members, the `.tex` files and the PDF text only. It did not cover the internal provenance or the record, where v7 is kept on purpose.
- The 17 rows that cannot be checked by machine were not reconstructed. They are on the final reproducibility-review list, and no extraction was requested.
- The boundary test ran from the `manuscript_review` working directory, which is a different directory from the one used for rev 3. Its stdout still matches rev 3 apart from paths and the writer sha.
