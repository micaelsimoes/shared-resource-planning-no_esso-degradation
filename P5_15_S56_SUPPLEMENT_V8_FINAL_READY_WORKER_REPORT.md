# Worker Report: P5.15 S56 W-v8f, supplement v8 final build and final audit made ready (zero solves)

## Blocked on Planner

1. **The final commit b5e6550 was named during this task, and it breaks the writer at three anchors. This is a W-v8g item, not a stop for W-v8f.**
   - Clone HEAD moved 90030c1 → b5e6550 at 11:54:59 on 2026-12-13, mid-task. 78c6ebea (TASKS) names b5e6550 as the final commit.
   - b5e6550 rewords:
     - l. 1371 to "...converter rating and location undetermined";
     - l. 1572 and l. 1628 to "The preferred converter rating and location remain(ed) undetermined".
   - The results writer still anchors on "leave both the converter rating and the location unresolved" (F8) and on "Its converter rating and location remain(ed) unresolved" (R6/F14).
   - A zero-solve scratch probe, `supp6_results.py --v8-final-at b5e6550 --out <scratch>`, exits with rc 1. Logs: `manuscript_review/supplement_v8_draft4_evidence/final_mode_test/probe_results_final_b5e6550_{stdout,stderr}.log`.
     - It reports 6 `CHECK FAILED ms_anchor@b5e6550` lines: 2 for "leave both the converter rating and the", 4 for "Its converter rating and location remain".
     - It then raises a TypeError in the S8 sort, because the located entries are None. Later checks were not reached.
   - The final build command below therefore fails loudly, writing nothing to `supplement_v8/`, until W-v8g gives those anchors their b5e6550 wording.
   - The audit's class-word anchors for the same lines also need the "undetermined" wording. "GiB" (l. 1550, l. 1556) changes the MS.4.5.gb anchor or written-value text as well.
2. **The final drops two "provisional" phrases, so it differs from draft 4. Ruling needed: keep (recommended) or retain.**
   - Changes: the S12 caption sentence "The locations in the paper are provisional." is removed, and "(provisional)" is removed from the README `where_in_paper` description.
   - So the final is not byte-equal to draft 4 in s8.tex, README.md, SHA256SUMS, the PDF and the zip. No numeric or location cell changes.
   - Recommendation: keep this. The sentence is false once the commit is final.
3. **b5e6550 l. 1469 may have a typo (author's text, not mine).** It drops "Appendix~" before `\ref{app:sensitivity_details}`, so it would render "C reports …". For the author to check. This is informational only and does not block the build.

## Changed

Commits, all by explicit filename and all zero solves:

| commit | content |
|---|---|
| 89795c25 | writers: `supp6_results.py` (rev 4, `--v8-final-at`), `supp6_inputs.py` (`--v8-draft4`), `gen_supplement.py` (assemblies 8-draft4 / 8-final, location map, `--v8-final-at`), `verify_supplement.py` (`--v8-draft4`, D9) |
| 1a02ae98 | parts `supplement_v6_build/parts/inputs_v6` (97/97) and `results_v7` (1531/1531, compile test) |
| 7e74509f | verifier corrections: `V8D4_SUPERSEDED` as a dict literal (int keys); D9.0 in-memory controls |
| a6327b14 | draft 4 build `manuscript_review/supplement_v8_draft4_31667b4/` (40 files, SHA256_INVENTORY 39 entries) |
| 52aadc73 | `p515_s56_number_audit_v8b.py`: MS.4.5.gb in GiB (extended scope only); `--locmap` accepts the v7→v8 map (dropped rows skipped) |
| (this commit) | `manuscript_review/supplement_v8_draft4_evidence/` (84-entry inventory); audit dirs `number_audit_v8_repro2_b55d2c51/` and `number_audit_v8_dryrun2_31667b4/`; this report |

**Draft 4**
- Zip: `SRP1_supplement_v8_draft4_b6d830a3.zip`, sha256 `b6d830a31c3497039fe72358e38dc60346c356b0392899973c557c980cabe3be`, 12,492,056 B.
- PDF: sha256 `06eac73fca67c8844e7d4c7048322d52366d7e30c29e72f3f84e974024bd496e`, 39 pages.
- Checks 224/224; 0 warnings, 0 undefined references, 0 overfull boxes.
- Status: "provisional — Overleaf 31667b4, final commit not yet named". Predecessor: v7. Drafts 1–3 are named as superseded.

I did not touch TASKS.md. The Planner's 78c6ebea came in between my commits.

## Found

**(a) Location cells at 31667b4 (before → after).** Anchors: §4.6 l. 1578, §5 l. 1634, §5 l. 1632. The `v8d4_anchor_in_section` check confirms each occurs exactly once, in the stated section.

| row | draft 3 | draft 4 |
|---|---|---|
| D47 | 4.4, Table~7; 4.6; Table~C.1 | 4.4, Table~7; 4.6; **5**; Table~C.1 |
| D49 | 4.4, Table~7; Table~C.3 | 4.4, Table~7; **5**; Table~C.3 |
| D50 | 4.4, Table~7; Table~C.3 | 4.4, Table~7; **5**; Table~C.3 |
| D51 | 4.4, Table~7; 5; Table~C.4 | 4.4, Table~7; **4.6**; 5; Table~C.4 |
| D52 | 4.4, Table~7; 5; Table~C.4 | 4.4, Table~7; **4.6**; 5; Table~C.4 |
| D65 | 4.4; Table~C.3 | 4.4; **5**; Table~C.3 |
| D66 | 4.4; Table~C.3 | 4.4; **5**; Table~C.3 |

**Draft 3 → 4 numeric diff: 0 numeric cells.** Verifier `--v8-draft4` passes with 0 failures. Evidence: `manuscript_review/supplement_v8_draft4_evidence/verify_v8_draft4/`.
- D9.2: 14 text cells changed, all in the Where and written fields of the 7 rows above.
- TeX identical except s8.tex: 7 lines, Where cell only. README identical. 39 → 39 pages.
- D9.0 planted controls (extra location, removed location, numeric change) are all caught.

**S12 fit (draft-3 widths and margin rule, unchanged).** Evidence: `s12_measure_draft4.json`, `s12_rows_draft4.csv`.
- Maximum row height is 3 lines; no row exceeds 3.
- Distribution: 1 line ×4, 2 ×67, 3 ×29 (the same as draft 3).
- Margin 1.24 cm: text width 526.94 pt vs table 526.55 pt. Where column 3.23 cm.
- D51 and D52 Where cells grew from 1 to 2 lines (row max 2). D47 stays at 2 lines.
- Plain and strict builds have 0 overfull boxes.

**(b) Location map** `supplement_v8_draft4_evidence/s12_location_map_v7_to_v8.csv`, sha `29adf5a5…`.
- 108 rows: carried 72, new 28, dropped 8.
- The dropped rows are D10 (B7), D11 (B1c), D12 (B8), D14 (B4c), D23 (F7.1), D24 (F7.2), D50 (G6), D51 (G7).
- Its v8_no ↔ v7_no pairs equal `supplement_v8_evidence/s12_location_changes.csv` (sha `081d8c0e…`), with no differences. This is a gen check, recorded under `record.v8.location_map.agreement_with_reference`, and verifier D9.3 confirms it.

**Earlier builds reproduce.** Evidence: `regen_cmp.txt`, `regen_logs/`; all 21 jobs exit with rc 0.
- The v2–v7 zips are identical: 864a5779, e6f5ce6a, d175ea0e, d2fa2172, 5982b57c ×2.
- The draft 1/2/3 zips and PDFs are identical: c05ebdab, 85e7637a, 230447e0.
- Each build differs from its committed copy only in record run leaves (git_head, times, clone_head; the clone was pulled) and in the Tectonic stdout. This is the same standard as `supplement_v8_draft3_evidence/regen_cmp.txt`.
- Parts:
  - results_v2–v5 and v7 are fully identical.
  - results_v6 differs only in the compile-test fields, because the canonical copy had none.
  - inputs_v2–v6 differ only in provenance (git_head, the working-tree main.tex sha, script sha).
- Draft-4 determinism rebuild: zip identical; the record differs in run and path leaves only.
- The verifier passes for v2–v5 and drafts 1–3.

**(c) Final mode, tested into scratch only.** Command: `gen_supplement.py --v8-final-at 31667b4 --out-dir <scratch>/supplement_v8`.
- rc 0; zip `bb029359…`; PDF `e6598943…`; 39 pages; 224/224 checks.
- `final_mode_test/final_vs_draft4.txt` reports PASS. The only differences from draft 4 are the two "provisional" phrases (Blocked item 2), the files derived from them (PDF, aux, log, SHA256SUMS), the part status fields, and the record. The record shows status "final — Overleaf 31667b4", draft False, superseded drafts [1, 2, 3, 4], predecessor v7.
- All CSVs and the location map are identical to draft 4.
- `manuscript_review/supplement_v8/` does not exist (checked).

**(d) Audit reproduction** into `data/SRP1/Results/P515S56/number_audit_v8_repro2_b55d2c51/` (audit.json `c5274f7f…`).
- rc 0; stderr 0 B; `reproduction_check.ok` True.
- 630 items, no differences; counts 627 match / 3 boundary, equal to the reference `number_audit_v8_draft/audit.json` (`d9be7561…`). The positive control is the same.
- MS.4.5.gb in legacy scope is still decimal ("16" match).

**(e) Provisional dry run** into `data/SRP1/Results/P515S56/number_audit_v8_dryrun2_31667b4/` (audit.json `6375f5d8…`).
- Labelled "PROVISIONAL DRY RUN -- NOT THE FINAL AUDIT" in stderr, the JSON `run_label`, and the inventory.
- Script at 52aadc73 (sha `caa65c93…`).
- Counts (all): **670 match, 3 boundary, 4 class-word mismatch, 0 mismatch.**
  - The first dry run (draft 2 supplement) had 669 / 3 / 4 / 1. The item sets are identical; the only verdict change is MS.4.5.gb, mismatch → match.
  - MS.4.5.gb: text "15", record 15.32 GiB, distance 0.175 units. Note states "unit: GiB (2^30 B), the unit of the paper's "32 GB" …".
- Every non-match:
  - CW.4.2.rl, l. 1371 "unresolved": class-word mismatch, record indistinguishable (1.25 MVA) / unresolved (node 9).
  - CW.4.3.credit, l. 1465 "unresolved": class-word mismatch, record indistinguishable (E72−E73).
  - CW.4.6.rl, l. 1572: as CW.4.2.rl.
  - CW.5.rl, l. 1628: as CW.4.2.rl.
  - MS.T4.pa.q, l. 1299 "895.0": boundary.
  - S7.E68.Q "664\,558.3": boundary.
  - S7.E71.Q "810\,739.6": boundary.
- S8.rowset matches (100 rows D1..D100) with the new map. S8 new rows: 88 match.
- Coverage unclaimed 0, anchor errors 0, class-words unclaimed 0, self-test ok.
- Positive controls all caught: numeric_manuscript, numeric_supplement, class_word, deleted_anchor, moved_anchor.
- Guard verify(0) [], all counts 0; pickle 0.
- I did not change the class-word checker.

**Zero solves.** Every writer, gen, verifier and audit run armed `SolveProfileGuard(permitted=())` with verify(0). The recorded counts are all 0.

## Not confirmed

- **The final at b5e6550 has not been built or audited.** It was outside this task, and it fails at the anchors (Blocked item 1).
  - The probe stopped at the first crash, so anchors beyond the S8 transform were not checked at b5e6550. That includes the R3 range, the title comparison, and any NUM anchors on lines reworded by db1adec or bb7125f.
  - I did not diff b5e6550 against every writer and audit anchor, only the lines listed above.
- **The inputs writer reads the clone's working-tree main.tex, not `git show <commit>`.** inputs_v6 was built while the working tree was 90030c1 (= 31667b4 + later commits), and its outputs are identical to inputs_v5. The final inputs part will read whatever the clone's working tree holds when it runs. I did not change this, because it is outside scope.
- **The final-mode test used a scratch out-dir.** The canonical branch, which requires the writers to be committed and clean and writes the evidence to `manuscript_review/supplement_v8_final_evidence/`, was exercised only by its refusal logic, not end to end.

## Final commands (repository root, attached, `<FINAL>` = the final Overleaf commit)

The build must run first, and only after W-v8g's anchor update is committed. Its location map is the audit's `--locmap`.

```
mkdir manuscript_review/supplement_v8 && /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/gen_supplement.py --v8-final-at <FINAL> > manuscript_review/supplement_v8/gen_launch.log 2>&1
```

```
mkdir data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL> && /Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python p515_s56_number_audit_v8b.py --run-kind final --manuscript-commit <FINAL> --supplement-dir manuscript_review/supplement_v8 --locmap manuscript_review/supplement_v8_final_evidence/s12_location_map_v7_to_v8.csv --out data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL> > data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL>/run_stdout.log 2> data/SRP1/Results/P515S56/number_audit_v8_final_<FINAL>/run_stderr.log
```

- The build refuses an out-dir holding anything other than `gen_launch.log`. It also refuses an existing location map.
- The status string uses the first 7 characters of `<FINAL>`.
