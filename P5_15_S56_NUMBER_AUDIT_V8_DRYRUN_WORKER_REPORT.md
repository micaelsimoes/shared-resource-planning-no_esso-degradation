# Worker Report: P5.15 S56 W-v8d, the extended number audit (PROVISIONAL DRY RUN, NOT THE FINAL AUDIT)

**Label.** This is a **provisional dry run, not the final audit**. It audits the manuscript at Overleaf 31667b4 against supplement v8 **draft 2** (`manuscript_review/supplement_v8_draft2_31667b4/`). Neither the text nor the supplement is final. The run solved nothing (zero solves).

## Blocked on Planner

1. **Four class-word mismatches.** Three are one statement, repeated.
   - **(a) CW.4.3.credit.** §4.3, l. 1465 reads "the operating-cost difference remains unresolved". The record is **indistinguishable**: d = −738.05 €, V = 858.8, gates ok. This is the known case and the audit flags it as required.
   - **(b) CW.4.2.rl, CW.4.6.rl and CW.5.rl.** §4.2 l. 1371, §4.6 l. 1572 and §5 l. 1628 all say "converter rating and location … unresolved".
     - The **rating** comparison (1.25 MVA − selected, 1×) is +2,668 €, V 1,386, gates ok. That is **indistinguishable**: |Δ| < R and more than 3 k€ from R.
     - The **location** comparison (node 9 − selected, 1×) is +12,789 €, V 513. That is **unresolved**: within 3 k€ of R.
     - So "unresolved" is correct for the location only. Under the paper's rule both comparisons are "not significant".
   - Decision needed: does the author reword these, or does the Planner rule that the joint "unresolved" is acceptable? The audit records them as mismatches, as the task requires.
2. **One numeric mismatch, MS.4.5.gb.** §4.5 l. 1556 reads "uses about 15~GB of memory".
   - The record is the mean child peak RSS of the three scenario-set evaluations: 16.455 × 10⁹ B. That is **16 GB** in decimal units and **15.3 GiB** in binary units.
   - At 0094530 the text read 16, and the b55d2c51 audit matched it.
   - Decision needed: does the author mean GiB (then write "GiB" or keep 15 with a note), or revert to 16? Either way, the audit's unit convention for this item must be fixed before the final run. Today it is decimal GB (1e9 B), stated in the item note.
3. **Three boundary items, carried from b55d2c51 and unchanged.** Each is correctly rounded but lies within 0.01 of a unit of the rounding midpoint:
   - MS.T4.pa.q 895.0;
   - S7.E68.Q 664,558.3;
   - S7.E71.Q 810,739.6.
   - No action is needed unless the Planner wants a note on them.
4. **Which locmap the final run uses.** `manuscript_review/supplement_v8_draft2_evidence/s12_location_changes.csv` maps draft 1 → draft 2 and has no `v7_no` column, so it cannot serve as the v7 → v8 map. Its use crashed an earlier trial with `KeyError 'v7_no'`.
   - The dry run used `manuscript_review/supplement_v8_evidence/s12_location_changes.csv`.
   - The new check `S8.rowset` confirms that draft 2's Table S8 D-row set equals that map's `v8_no` set.
   - For the final supplement, the Planner should name the v7 → v8 map of the final build. If no such map exists, the draft-1 map can be used and the row-set check will refuse a mismatch.
5. **Outside the scope (noted, not audited).** The 2.4 h / "Three evaluations" text of §4.5 is duplicated in Appendix B, and Appendix B is not in the audit scope. Draft 3 (`manuscript_review/supplement_v8_draft3_31667b4/`, built by the parallel Worker) now exists. It was **not** audited, because the task names draft 2.

## Task received

W-v8d: extend the independent number audit and run it provisionally, with zero solves.

1. Parameterise `p515_s56_number_audit_v8.py` by manuscript commit and supplement directory, and reproduce b55d2c51 exactly into a new directory.
2. Extend the manuscript scope to §4.1–4.7, the Abstract, the Highlights, the Conclusions and Appendix C (text and tables). Guarantee coverage, so that no numeric token is unclaimed. Use phrase anchors that report a missing anchor rather than skipping it.
3. Add a class-word check under the paper's rules (R = 10,000 €). The §4.3 l. ~1465 sentence must be flagged.
4. Run a provisional dry run on 31667b4 / draft 2, adding the 1× base-profile = 2.0 × case-file check and the S16 credit-form V 852.4 / 745.4.
5. Add positive controls: a planted numeric change in the manuscript and in the supplement, a planted class-word change, and a deleted anchor.

## Files inspected

- CLAUDE.md, CLAUDE.local.md.
- `P5_15_S56_NUMBER_AUDIT_V8_DRAFT_WORKER_REPORT.md`, `P5_15_S56_SUPPLEMENT_V8_DRAFT2_WORKER_REPORT.md`.
- `p515_s56_number_audit_v8.py` (b55d2c51, sha256 374e99b2…, unchanged).
- `manuscript_review/supplement_v8_draft_0094530/` and `manuscript_review/supplement_v8_draft2_31667b4/` (read only).
- Both `s12_location_changes.csv` maps.
- `manuscript_review/supp6_inputs.py`, read only to locate the market xlsx.
- `git show 0094530:main.tex` and `git show 31667b4:main.tex` in the read-only clone. There was no checkout there.
- The records:
  - `t5fill_eval.json`;
  - `degr_ladder_n5_eval.json`;
  - `degr_ladder_2x_eval_v1/degr_ladder_eval.json`;
  - `discount_repricing.json`;
  - the `s56_cost_breakdown.json` and `evaluation_record.json` files of the cited evals;
  - `data/SRP1/MarketData/SRP1_market_data.xlsx`;
  - `definitions.py` (SoC 0.10 / 0.90).

## Files modified

New files only. Nothing existing was edited.

- `p515_s56_number_audit_v8b.py`. This is a **new** script; the v8 script is left untouched so that b55d2c51 stays citable.
- `data/SRP1/Results/P515S56/number_audit_v8_repro_b55d2c51/` (new): `audit.json`, `audit.csv`, `run_stdout.log`, `run_stderr.log`, `SHA256_INVENTORY.txt`.
- `data/SRP1/Results/P515S56/number_audit_v8_dryrun_31667b4/` (new): the same five files. Each carries the provisional label: the CSV's first line, the inventory header, audit.json `/run_kind` and `/run_label`, and stdout/stderr.
- This report.

I did not touch `number_audit_v8_draft/`, `manuscript_review/`, the manuscript clone, TASKS.md, REVISION_CONTEXT.md or any record.

## Changes made (v8 → v8b)

**CLI.** The script takes these options:
- `--manuscript-commit`, `--manuscript-tex`;
- `--supplement-dir`, `--supplement-zip` (auto-resolved to the single `SRP1_supplement_v8*.zip` in the dir);
- `--locmap`;
- `--b55d2c51`: the legacy scope, the no-credit V form for the T18 pairs, the old S1 check and the old control;
- `--run-kind {reproduction, provisional-dry-run, final}`;
- `--reproduce-check <audit.json>`;
- `--no-positive-control`.

All paths go through one `CFG` dict.

**Phrase anchors.**
- `find_alt` accepts a tuple of alternative phrases. For changed sentences the 31667b4 phrase comes first and the 0094530 phrase second.
- `At(phrase, k)` selects the k-th number after the anchor.
- The anchor actually used is stored on each item.
- Every block is wrapped by `anchor_block`. A missing anchor becomes an item with verdict **`anchor-missing`** plus an `anchor_errors` entry, never a skip or a crash.
- The tokens that fall unclaimed are then reported by the coverage pass.
- The two direct `token_after` calls became the safe form, with identical items.

**Extended scope (Appendix C text).**
- 33 new items MS.AC.* cover the C.1–C.5 statements: the C.1 all-negative claim, the C.2 deltas and order, the C.3 conventions, the C.4 break-even, the C.5 plan / ageing / V / I / net savings / SoC / min SoH / EFC, and the SoC / SoH figure captions.
- Descriptors with a reason cover the labels.
- The Abstract, Highlights, §4, Conclusions and Tables C.1–C.5 were already in the b55d2c51 scope. They are kept, with the anchors extended for 31667b4.

**Class words.**
- 13 checks (CW.*) are compared with the record class, using these rules:
  - indistinguishable if |ΔF| < R;
  - unresolved if within ≈3 k€ of R, or if a criterion is not met;
  - "not significant" covers both;
  - improvement / worse otherwise.
- Negation is read in the clause ("neither", "not", "no", "nor").
- The coverage pass lists every class word in the regions. Each is either checked or listed with a reason. 3 are listed:
  - the §4 rule statement;
  - the Appendix C "undetermined" for (ii);
  - the Table C.3 legend "not determined".
- A built-in self-test runs on the 31667b4 sentence: as written, it must give a class-word mismatch; with the suggested wording "is not significant", it must give a match.

**Supplement extensions.**
- `S1base.energy` and `S1base.flexibility` check that the 1× CSV equals multiplier × the case-file xlsx values, exactly, cell by cell. The multiplier is 1.0 for energy and 2.0 for flexibility, as recorded.
- The S1 text check requires the author's 1× phrases and rejects "multiplied by 2" / "divided by 2".
- `S8.rowset` checks that the D-row set equals the locmap's `v8_no` set.
- The T18 rows 4–5 V use the credit form (`V_A_C`, `V_C_notv`) outside `--b55d2c51`.

**Records.** New records cover:
- the reference-unit SoC bounds and SoH;
- the n7 1× terms from `degr_ladder_2x_eval_v1`;
- the V / A / gates / SP ν of n7 at x0;
- the 1.25 MVA n5 1.5× pair.

The `sp_pair_n7_n5` source paths now point at the sp_n5 record. No b55d2c51 item uses them; the reproduction is unaffected.

**Controls.** `positive_controls()` runs five controls. Each is a subprocess re-run of the audit (`--inner`) on scratch copies made with `tempfile.mkdtemp`, removed afterwards. The expected verdict change is declared in advance (`PC_SPECS`) and checked exactly. Under `--b55d2c51` the old control is kept.

**Labelling and exit code.** The label is printed to stderr and written into the CSV and JSON. The exit code is non-zero on any of:
- unclaimed tokens;
- anchor errors;
- failed controls;
- failed reproduction;
- (extended scope) descriptor misses, unclaimed class words or a failed self-test.

**Guard.** `SolveProfileGuard(permitted=())` is installed before any project import, with `verify(0)` at exit; pickle is blocked. Both are unchanged from v8.

## Commands / experiments run

Interpreter: `/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python` (written `PY` below). Each run was attached, with stdout and stderr captured to the logs in its out dir.

**Reproduction** (rc 0, stderr 0 bytes):
```
PY p515_s56_number_audit_v8b.py --b55d2c51 --manuscript-commit 0094530 --supplement-dir manuscript_review/supplement_v8_draft_0094530 --locmap manuscript_review/supplement_v8_evidence/s12_location_changes.csv --reproduce-check data/SRP1/Results/P515S56/number_audit_v8_draft/audit.json --out data/SRP1/Results/P515S56/number_audit_v8_repro_b55d2c51 > .../run_stdout.log 2> .../run_stderr.log
```

**Provisional dry run** (rc 0, stderr = the label line only):
```
PY p515_s56_number_audit_v8b.py --run-kind provisional-dry-run --manuscript-commit 31667b4 --supplement-dir manuscript_review/supplement_v8_draft2_31667b4 --locmap manuscript_review/supplement_v8_evidence/s12_location_changes.csv --out data/SRP1/Results/P515S56/number_audit_v8_dryrun_31667b4 > .../run_stdout.log 2> .../run_stderr.log
```

Earlier development trials went to scratch dirs outside the repository and are not cited. They exposed:
- the anchor crash;
- the locmap KeyError;
- two anchor-drift cases where an old phrase matched changed text;
- the coverage tuple-vs-string difference.

All are fixed; see "Unexpected findings".

## Results

### Reproduction of b55d2c51

`reproduction_check.ok = true` against `number_audit_v8_draft/audit.json` (sha256 d9be7561…).
- Compared: `counts`, `items` (630 items, every field), `coverage`, `figure_s2_check`, `carried_sample`, `records_summary`, `texts`, `rules`, and `reads` (sha256 of every file read).
- **Differences: none.**
- Positive control: the same inner counts, caught items and perturbations.
- Counts are identical to b55d2c51:

| Object | Match | Boundary |
|---|---|---|
| manuscript | 285 | 1 |
| S9 | 159 | 0 |
| S7 | 96 | 2 |
| S8 | 87 | 0 |
| Fig. S2 | 7 | 0 |
| carried | 20 | 0 |
| **Total** | **654** | **3** |

### Provisional dry run: manuscript 31667b4 / supplement draft 2

Counts per object and verdict:

| object | match | boundary | mismatch | class-word mismatch |
|---|---|---|---|---|
| manuscript@31667b4 (numbers) | 317 | 1 | 1 | – |
| manuscript@31667b4 (class words) | 9 | – | – | 4 |
| supplement S9 | 159 | – | – | – |
| supplement S7 (E67–E73) | 96 | 2 | – | – |
| supplement S8 (new rows + rowset) | 88 | – | – | – |
| supplement Fig. S2 data + S1 checks | 9 | – | – | – |
| carried S7/S8 vs v7 (seed 20261212, sample 20 of 809) | 20 | – | – | – |
| **total** | **698** | **3** | **1** | **4** |

No-source: 0. Anchor-missing: 0.

**Coverage.**
- Numeric tokens by region:
  - Abstract 4, Highlights 6, §4 245, Conclusions 15;
  - Tables C.1–C.5: 49 / 16 / 15 / 15 / 16;
  - **Appendix C text 170 (new)**;
  - S9: 268.
- 173 descriptors, 0 descriptor-anchor misses, **0 unclaimed**, 0 anchor errors.
- Class words: 16 found, 13 checked, 3 listed with a reason, 0 unclaimed.
- Guard `verify(0) = []`; pickle counts 0.

**Every non-match item:**

| id | location | text | record (source) | verdict |
|---|---|---|---|---|
| MS.4.5.gb | §4.5 l. 1556, "uses about 15~GB of memory" | 15 | 16.455041024 × 10⁹ B, mean of `/peak_rss/child_python_process_ru_maxrss` in the three `sp2x_v1/campaign_s56sp2x_v2_{x0,n5_y2030_p1_e4,n7_y2025_p0_25_e1}` `evaluation_record.json`. It rounds to 16 (decimal GB); 15.3 GiB | **mismatch** |
| CW.4.3.credit | §4.3 l. 1465, "…while the operating-cost difference remains unresolved." | unresolved | d = −738.05 € (E72 − E73: `degr_ladder_n5_2x_v1` 83636293 n5_cycling_only vs f52fb9e9 n5_cycling_only_notv, with the x0 pilot 142a0289), V 858.8 (`degr_ladder_n5_eval.json` rows), gates ok → indistinguishable | **class-word mismatch** (known case, caught) |
| CW.4.2.rl | §4.2 l. 1371, "…leave both the converter rating and the location unresolved…" | unresolved | rating: 1.25 MVA (bda68ee7) − selected (241b04a8), 1×, +2,668.1 €, V 1,386.2, gates ok → indistinguishable. Location: n9 (b9298162) − selected, 1×, +12,789.2 €, V 512.7 → unresolved | **class-word mismatch** (rating) |
| CW.4.6.rl | §4.6 l. 1572, "Its converter rating and location remain unresolved…" | unresolved | as CW.4.2.rl | **class-word mismatch** (rating) |
| CW.5.rl | §5 l. 1628, "Its converter rating and location remained unresolved…" | unresolved | as CW.4.2.rl | **class-word mismatch** (rating) |
| MS.T4.pa.q | Table 4 l. 1299, passive DN cost (M€) | 895.0 | 895,049,918.47 € (`P515S53/w116_benchmark_nrf/report_v3/report_v3.json` `/per_arm_nrf/passive/q_best`). The midpoint distance is 0.0008 units | boundary (carried) |
| S7.E68.Q | s7.tex l. 104, Q (k€) | 664\,558.3 | 664,558,250.40 € (`t5fill_1x_v1/…/118d6614…_n5_y2030_p1_25_e4__settled__ev_1x/s56_cost_breakdown.json`). Distance 0.0040 | boundary (carried) |
| S7.E71.Q | s7.tex l. 109, Q (k€) | 810\,739.6 | 810,739,649.81 € (`degr_ladder_n5_2x_v1/…/c52b52b1…_n5_no_ageing/s56_cost_breakdown.json`). Distance 0.0019 | boundary (carried) |

**Class-word matches (9):**

| id | location | text | record and class |
|---|---|---|---|
| CW.4.2.n9 | l. 1370 | "not significant" | n9, +12.8 k€ → unresolved |
| CW.4.2.noimp | l. 1372 | "no improvement" | complete poll with no accepted candidate at 1× and 0.5× |
| CW.4.4.15 | l. 1523 | "not significantly above" | 1.25 MVA, 1.5×, 1,188.9 € → indistinguishable |
| CW.C.15 | l. 2254 | "not significant" | 1.5× → indistinguishable |
| CW.C.sp_ru | l. 2291 | "not significant" | SP −10,027.4 €, ν sum 100.1 → unresolved |
| CW.C.ev_ru | l. 2291 | "significant saving" | EV −21,851.6 €, V 48.6 → improvement |
| CW.C2.fa | l. 2320 | "Not significant" | → unresolved |
| CW.C.conv | l. 2328 | "neither difference is significant" | (iv) −10,347.0 → unresolved; (v) −9,519.6 → indistinguishable |
| CW.C3.fb | l. 2364 | "Not significant" | as CW.C.conv |

**Draft-2 specific checks.**
- S16/T18 rows 4–5, V in the credit form: 852.4 (A vs C, record 852.35) and 745.4 (C vs no-TV). Both **match**.
- `S1base.energy`: 288/288 exactly equal to the case-file values. `S1base.flexibility`: 288/288 exactly equal to 2.0 × the case-file values. Max |dev| 0, 12 case-file rows, 0 missing.
- `S2data.s1_text`: match. The required 1× phrases are present, with no "multiplied by 2" / "divided by 2".
- `S8.rowset`: match.

**Positive controls** (dry run; all `ok`):

| control | planted change | expected → observed |
|---|---|---|
| numeric_manuscript | main.tex l. 1342, MS.T5.nsnc.0, 131.8 → 131.9 | match → mismatch |
| numeric_supplement | s9.tex l. 137, "S9.T17.Net saving without termi.A", 323.3 → 323.4 | match → mismatch |
| class_word | l. 1370, CW.4.2.n9, "not significant" → "significant" | match → class-word mismatch |
| deleted_anchor | removed the phrase "The corresponding TN generation savings are " | MS.4.2.tn2030 and tn2035 → anchor-missing; the new unclaimed tokens 150.4 and 82.9 were reported exactly as declared |
| moved_anchor | MS.4.2.soh sentence moved from l. 1380 to l. 1398 | found at the new line; no verdict change (as declared) |

**Hashes.**
- audit.json sha256: dry run `d6bf905e5729f940549b70b5681b72f9b4fa2e18c43c0f7f335bef685cb53d87`; reproduction `54d97137e54617c53f3817ddc64200051d567c7016f0763e192e8dac4376c83e`.
- Script sha256: `24dd3b855d54df01d738b200907381e0c88f3cb0992d1f86618fb5a86cc296c4`.
- main.tex@31667b4 sha256: `1075d844…`.
- Every file read is hashed in audit.json `/reads`: 288 files in the dry run, 285 in the reproduction.

## Validation

- **Diff and untouched artifacts.** `git diff --no-index p515_s56_number_audit_v8.py p515_s56_number_audit_v8b.py` shows 1,187 insertions and 341 deletions. These are the changes listed above; no solver or production module is imported. The v8 script (sha256 374e99b2…) and `number_audit_v8_draft/audit.json` (d9be7561…) are unchanged.
- **Reproduction.** Bitwise on every audit field (see above).
- **Anchor drift caught during development.** Two kinds of drift were caught and fixed by adding the specific 31667b4 phrase first:
  - The §4.3 EFC sentence was rewritten, and the old anchor matched different numbers (1.13 / 1.09). The audit reported a mismatch, not a silent pass.
  - "it increases from" matched inside "credit increases from".
- **What these results establish, kept distinct:**
  - The code executes.
  - The reproduction passes.
  - The requested diagnostics work: the controls catch all five planted cases.
  - The dry run's findings are about the 31667b4 text and draft 2 only, not the final text.

## Unexpected findings

- The draft-2 evidence `s12_location_changes.csv` is a draft-1 → draft-2 location map without `v7_no`, so it cannot be used as the audit's locmap (Blocked item 4).
- `sp_pair_n7_n5` in v8 pointed at the sp_x0 record paths. It is corrected in v8b's records; it was unused by any b55d2c51 item, so no committed verdict is affected.
- The "about 15 GB" change from 16 at 0094530 looks like a GiB reading of the same record (15.3 GiB). That is a hypothesis; I did not check it with the author.

## Remaining issues

- The final run needs the final manuscript commit and the final supplement dir. If the final text rewrites sentences again, the anchor alternatives may need one more phrase each. Such a rewrite surfaces as `anchor-missing` or unclaimed tokens and a non-zero exit, never silently.
- The unit convention of MS.4.5.gb must be settled (Blocked item 2).
- v8b creates `--out` with `exist_ok=True` and does not refuse an existing `audit.json`, the same as v8. A re-run must name a new directory, as all commands here do. Otherwise it would overwrite a cited artifact.

## Not confirmed

- The extended mode was not run at 0094530. Only the `--b55d2c51` legacy mode was run there, so whether the 0094530 Appendix C text matches the records is untested.
- Supplement draft 3 (`manuscript_review/supplement_v8_draft3_31667b4/`) was not audited, because the task names draft 2.
- Appendix B (where the §4.5 timing text is duplicated) and the parts of the paper outside §4, the Abstract, the Highlights, the Conclusions and Appendix C were not audited.
- I did not check the GiB hypothesis for "15 GB" with the author or against any other record.
- The class rules for items without V or gates (the 1.5× pairs, conventions (iv)/(v), SP) use |d| alone, as recorded in each item's note. No V-based class exists in the records for them; I looked in `t5fill_eval.json`, `degr_ladder_n5_eval.json` and `discount_repricing.json`.

## Exact single command for the final run

Fill in `<FINAL>` (the Overleaf commit) and `<FINAL_SUPP_DIR>` (the final supplement dir). Also fill in `<LOCMAP>`, the v7 → v8 location map of the final build; it is the draft-1 map `manuscript_review/supplement_v8_evidence/s12_location_changes.csv` unless the Planner names another.

```
mkdir -p data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL> && /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python p515_s56_number_audit_v8b.py --run-kind final --manuscript-commit <FINAL> --supplement-dir <FINAL_SUPP_DIR> --locmap <LOCMAP> --out data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL> > data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL>/run_stdout.log 2> data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL>/run_stderr.log
```

The command must be run from the repository root, attached.
