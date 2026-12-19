# Worker Report — W-v9j (Supplement v9 draft 3, revision 2)

(Returned by the Worker in its final message; saved verbatim by the Planner, 2026-12-19.)

## Blocked on Planner

None. Revision 2 is built, verified and committed in three commits. Nothing was pushed: your task said not to push, although TASKS.md records the push as authorized. Two small points for you to read:

1. **The rev-1 verifier log changed by one token.** The `--v9-draft3` (rev 1) Y0 log line now reads "v9 draft 3 **rev 1** stage 3 …" where the committed log reads "v9 draft 3 stage 3 …". The commands, part, zip, PDF and .aux all reproduce byte for byte. Apart from that token and the output path, the rev-1 verifier stdout is identical to the committed `supplement_v9_draft3_evidence/verify_v9_draft3/verify.stdout.log`. Its result JSON differs only in `/git_head` and `/verifier_sha256`.
2. **"1~MW" in the S3-C4 sentence.** The author's text has "1 MW". I kept the draft's LaTeX convention `1~MW`, the same as for `Section~4.2` and `--`. It renders as a normal space, and the PDF text matches the author's wording exactly (checked; see T2).

## Changed

**Commits** (staged by filename; HEAD was d7be1086 at start):
- `ca2e10b0` — the writers. Each gets `--v9-draft3-rev {1,2}`, default 1:
  - `supp6_results.py`: `main_v9_draft3r2`;
  - `gen_supplement.py`: `V_ASSEMBLY['9-draft3r2']` and the revision handling in `main_v9_draft3`;
  - `verify_supplement.py`: the Y-checks parametrised by revision, new checks Z1–Z5, and 3 new controls.
- `6f686b23` — results part `supplement_v9_build/parts/results_v9d3r2/` (33 files; 16/16 checks) and its supp6 logs.
- `8bb86797` — draft `supplement_v9_draft3r2_43f4a56/` (38 files) and evidence `supplement_v9_draft3r2_evidence/` (150 files, with `SHA256_INVENTORY.txt` and `commands.txt`).

**Artifacts:**

| Artifact | sha256 |
|---|---|
| Zip `SRP1_supplement_v9_draft3r2_072b4cae.zip` (12,512,629 bytes) | 072b4caeede838fdb467a2ffb63017cec40d550ac259fd69ab798ee2fdc807b8 (= draft 3's zip, byte for byte) |
| PDF (34 pages, 501,084 bytes) | 2fb131cd1c7bfe0b5e5d32c0a04ea081758ad5fe723d3509484a4c6dbd1c1e3c |
| Record `supplement_v9_draft3r2_43f4a56_record.json` | 4c44d073a01c19f894774f449ad8d7180f568bc12876a580fdc6f2a642125cc8 |
| s9.tex | 659ae4de… (draft 3: 0e8fb505…) |

**The record:**
- `v9.predecessor_revision` is draft 3 rev 1: commit 4c6946b7, zip 072b4cae, PDF 03bccbee, record 7d809644.
- `v9.draft_2_rev4` keeps rev 4 (e6512a5c, 13bf937b).
- `v9` also holds `rev: 2`, `task: W-v9j`, the three rulings verbatim (`author_rulings_rev2`), `s9_edits_rev2`, and the dropped-facts table with its one quote updated to "available energy".

**Edits to s9.tex (only lines 9 and 41 change):**
- **S3-C4, line 41:** "On the representative summer day of 2030 discussed in Section~4.2 of the article, the unit discharges at approximately 1~MW during both 07:00--08:00 and 20:00--21:00." It replaces the draft-3 sentence that ended "(Section~4.2 of the article)."
- **S3-C5, line 9:** "50\,\% of the available energy, which falls…" and "Dashed lines mark 10\,\% and 90\,\% of available energy."
- **Other "available capacity" occurrences:** none in s1–s9.tex, supplement.tex, the README, any CSV, or the provenance CSV column descriptions. The only other "capacity" wording is "installed/energy capacity" (s2, s3, s7, README), which is unrelated and untouched.
- **Article check:** main.tex at 43f4a56, Section 4.2, does contain "the representative summer day of 2030" (supp6 check `v9d3r2_ms_4_2_summer_day`).

## Found

**T1 — every archive member byte-identical to draft 3. HELD.**
- All 37 entries are identical (every CSV, README.md, SHA256SUMS.txt). The zip bytes are also identical (072b4cae); only the file name tag differs (`v9_draft3r2`).
- Other draft-directory files that differ from draft 3, all expected:
  - s9.tex;
  - supplement.pdf;
  - the record;
  - logs/supplement.log (xdv size 648,932 → 649,176 bytes);
  - logs/tectonic_stdout.log (Tectonic's "Rerunning TeX because …" note order and the PDF size).
- s1–s8.tex, supplement.tex and all 21 figures are identical. See `diffs/archive_members_…`, `draft_files_…` and `tex_…`.

**T2 — the PDF text differs only in the two S9 sentences. HELD.**
- Only page 29 differs. Word-level diff (`pdf_text/pdf_text_words_draft3_vs_draft3r2.txt`):

  ```
  replace: [-capacity,-] {+energy,+}        ...at 50 % of the available |
  replace: [-capacity.-] {+energy.+}        ...% and 90 % of available |
  insert:  {+representative+}               ...On the | summer day of 2030,
  replace: [-2030,-] {+2030 discussed in Section 4.2 of the article,+}
  replace: [-20:00–21:00 (Section 4.2 of the article).-] {+20:00–21:00.+}
  replace: [-conventional-] {+conven- tional+}   (re-flow of the same paragraph: the next sentence's word is now hyphenated at a line end)
  ```

- "available capacity" appears 0 times in the rev-2 text (2 in draft 3). "available energy" appears 6 times: 2 on p29 (text) and 4 on p30 (figure legends, as in draft 3).
- The author's sentence appears once (with "~" read as a space and "--" as an en dash). "(Section 4.2 of the article)" appears 0 times.
- A re-render of the draft-3 PDF text equals the committed draft-3 page text, so the renderer is stable.

**T3 — .aux, pages, warnings, cache. HELD.**
- All 47 labels keep the same number and page. The .aux is byte-identical to draft 3's (4d15d202).
- 34 pages. The record map is unchanged (9 sections, 17 tables, 21 figures).
- Compile: exit 0; 0 warning lines, 0 undefined, 0 multiply defined, 0 overfull, underfull 0, no rerun requested. Tectonic 0.17.0, `--only-cached`, SOURCE_DATE_EPOCH 315532800, the same command as draft 3, no TECTONIC_CACHE_DIR.
- Canonical cache: 376 files. The before, after and final inventories are identical to each other and to draft 3's `canonical_cache_final`.

**T4 — reproducibility. HELD.** 33 jobs, all rc 0, empty stderr (`regen/regen_cmp.txt`):

| Release | zip | PDF |
|---|---|---|
| v2 / v3 / v4 / v5 | 864a5779 / e6f5ce6a / d175ea0e / d2fa2172 identical | — |
| v6 / v7 | 5982b57c identical | 43476ced / b981e947 identical |
| v8 | 9a1a760b identical | e6598943 identical |
| v8 drafts 1–4 | c05ebdab / 85e7637a / 230447e0 / b6d830a3 identical | 3bf285a8 / aaf569c5 / 30b032ad / 06eac73f identical |
| v9 draft 1 | b9de1544 identical | 1a6a7e32 identical |
| draft 2 rev 1 (scratch lmtt cache) vs W-v9b | 6b4aa150 identical | identical |
| draft 2 rev 2 / 3 / 4 | 9017fb56 / 3c42c8a2 / 13bf937b identical | 60540200 / 88b1b25d / 33459c21 identical |
| draft 3 rev 1 | 072b4cae identical | 03bccbee identical |

- **Results parts:** rev 2, 3 and 4 match 31/31 files; draft 3 matches 33/33.
- **Non-byte differences:** only the known ones, the same set as in W-v9d's comparison — record run leaves (path, git head, canonical, generator sha, part paths) and the Tectonic note order.
- **Rev 2 determinism:**
  - Build A uses the committed part. Build B uses a scratch part rebuilt by supp6. Both are identical to canonical in zip, PDF, .aux, every .tex and every figure. The scratch part equals the committed part (33/33).
  - A third build, C, made under the model-build probe, is also identical (zip, PDF, .aux, s9.tex, part).
- **Verifiers, all PASS:** v9 draft 1, v8 final, v8 drafts 1–4, draft 2 revs 1–4, and draft 3 rev 1. The rev-4 verifier caught 25/25 controls, rev 3 caught 20/20, and draft 3 caught 7/7.
- **Boundary test:** PASS. Its stdout equals draft 3's; the JSON differs only in `/supp6_results_sha256`.

**Carried-over checks:**
- Rev-2 verifier: PASS on all of Y0–Y10 and Z1–Z5, 0 failures, empty stderr.
- gen: 239/239 checks. Draft 3 had 238; the added check is "s1–s8.tex and supplement.tex = draft 3's".
- `check_s9.py` from the re-extracted proposal (zip 6cc52da0 checked), run with `-I` from empty scratch directories and without `-O`: relative and `--absolute` both rc 0, stderr empty. Its stdout reads "Verified 24 periods, 4 plotted series, …".
  - All four outputs are byte-identical to the draft-3 evidence outputs.
  - The absolute TN output, after CRLF→LF, equals the archive TN CSV.
  - The relative TN output equals the proposal copy.
- S1–S8: held via Y1–Y9 (numbers, classes, datasets, numbering, grids on pp. 30/31, D46/D75/D76/D77 "worse").

**Negative controls: 10/10 caught.**
- The 7 existing ones:
  - S3-C1 removed;
  - 0.893 removed;
  - ADN7 CSV altered by one byte;
  - TN period 8 altered by +1e-6;
  - S20 moved one page via the .aux;
  - "0.75" removed from the opening;
  - a README note dropped.
- The 3 new ones:
  - the draft-3 "(Section 4.2 of the article)" sentence reinstated;
  - one "available capacity" reinstated;
  - "representative" changed to "typical" in the S3-C4 sentence.

**Zero solves:**
- SolveProfileGuard reports 0 solves and 0 execs in supp6, gen, the verifier and the boundary test. Pickle load and loads are 0.
- **Model builds: 0** for all three writers, measured by `tools/model_build_probe.py`, which counts Pyomo `Model.__init__` calls. Its positive control (one ConcreteModel plus one AbstractModel) reports 2.

**Previews** (`previews/page_29–34.png`, 110 dpi, scale 1.5278):
- **p29:** both changed sentences read correctly. "available energy" appears twice in the "Operation of the Shared ESS" paragraph. The S3-C4 sentence opens "Impact on Flexibility Procurement", and the paragraph re-flows with "conven-/tional" hyphenated. The page is about half empty, as before.
- **p30:** grid S13–S16; legends read "10 % and 90 % of available energy".
- **p31:** grid S17–S20.
- **pp. 30–34:** the PNGs are byte-identical to the draft-3 previews.

## Not confirmed

- The model-build probe counts Pyomo `Model` constructions only. A model built by any other library would not be counted. gen_supplement imports `shared_resources_planning` and `network_data`, but only for their data readers, as in every earlier build.
- I did not inspect the PDF visually beyond pages 29–34.
- `supplement_v9_draft2r4_evidence/boundary_test/boundary_test.json`, the stray file from W-v9h at the repository root, is still untracked and untouched.
