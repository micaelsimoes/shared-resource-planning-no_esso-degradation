# Worker Report: P5.15 S56 W-v8g, FINAL supplement v8 build and FINAL number audit at Overleaf b5e6550 (zero solves)

## Blocked on Planner

Nothing blocks. Every recorded expectation held, and no printed number or class changed. Three items differ from what the task anticipated. Each needs the Planner to accept it, or to rule otherwise.

1. **Two text cells changed, both in S8 `written_in_paper`. No Where cell changed.**
   - The task expected changes only in "location cells whose anchors moved" plus the two provisional phrases.
   - At b5e6550 no location moved: every Where cell equals draft 4, and the anchors stay on the same lines in the same sections.
   - The CSV column that records the word the paper writes did change:
     - D20 (F8): `+2.7; 2.7; unresolved` → `+2.7; 2.7; undetermined`
     - D21 (F14): `12.8; not significant; unresolved` → `12.8; not significant; undetermined`
   - These cells follow the author's b5e6550 wording at l. 1371, 1572 and 1628. They are not printed in the PDF; Table S12 has no written column.
   - The class cells are unchanged: D20 "not significant (indistinguishable)", D21 "not significant (unresolved)".
   - Recommendation: accept. The column's job is to record what the paper writes.
2. **The verifier had no final mode, so I added `--v8-final`.** The task asked for "verifier final mode PASS". I added the mode to `verify_supplement.py`: checks D0–D6 with the final status, plus a new D10 against draft 4. I did not change any earlier mode, and drafts 1–4 and v2–v5 still verify PASS.
3. **The final audit has a sixth verdict, `no class word (undetermined)`, on 3 items.**
   - The items are CW.4.2.rl (l. 1371), CW.4.6.rl (l. 1572) and CW.5.rl (l. 1628). Each carries its sentence.
   - The rule: if every attached comparison is not significant, the verdict is `no class word (undetermined)`; otherwise it is `class-word mismatch`.
   - This is how the coverage pass shows the old mismatches as resolved rather than vanished.
   - The verdict counts therefore carry a category the expectation list did not name.

## Changed

All commits were made by explicit filename. Nothing was solved.

| commit | content |
|---|---|
| `9b469f1d` | `manuscript_review/supp6_results.py`, `manuscript_review/verify_supplement.py`, `p515_s56_number_audit_v8b.py` (details under Found, steps 2 and 3) |
| (this commit) | `manuscript_review/supplement_v8/` (71 files + inventory), `manuscript_review/supplement_v8_final_evidence/` (85 files + inventory), the audit dirs `number_audit_v8_final_b5e6550/`, `number_audit_v8_repro3_b55d2c51/`, `number_audit_v8g_controls/`, and this report |

Final build at Overleaf b5e6550bbe50f391ae439ef958efc800ecaeb288:

| item | value |
|---|---|
| PDF | `manuscript_review/supplement_v8/supplement.pdf`, 39 pages, 498,975 B, sha256 `e6598943d799259ac5e56d49fbec81cfbeafd26af471c81740d9faaa94b45ba3` |
| Data zip | `manuscript_review/supplement_v8/SRP1_supplement_v8_9a1a760b.zip`, 12,492,046 B, sha256 `9a1a760b57ec1b5de1cdaf22c1a9607edc923eb27289cea5f268989cd15cb47a` |
| Record | `manuscript_review/supplement_v8/supplement_v8_record.json` (sha256 `26a515f6…`), 224/224 checks, 0 failed |
| Status | "final — Overleaf b5e6550"; draft False; predecessor v7 (`5982b57c`); superseded drafts 1–4 (`c05ebdab`, `85e7637a`, `230447e0`, `b6d830a3`) |
| Results part | `supplement_v8/parts/results/`, 1533/1533 checks |
| Location map | `manuscript_review/supplement_v8_final_evidence/s12_location_map_v7_to_v8.csv`, sha256 `718cd849…`, 108 rows: carried 72, new 28, dropped 8 |

I did not touch TASKS.md, REVISION_CONTEXT.md, PLANNER_BRIEF, the manuscript clone, records, or any earlier output directory. Nothing was pushed or deleted.

## Found

### Step 1: pre-build assertions all PASS

Evidence: `supplement_v8_final_evidence/prebuild_assertions.log`.
- Clone HEAD is `b5e6550bbe50…`.
- `git -C <clone> diff --quiet b5e6550 -- main.tex highlights.tex` passes. The only untracked file in the clone is `.DS_Store`.
- `supp6_results.py`, `gen_supplement.py`, `supp6_inputs.py`, `verify_supplement.py` and the audit script are committed and clean.
- None of the output directories existed beforehand.

### Step 2: writer anchors for b5e6550

**What changed in `supp6_results.py`:**
- `V8_FINAL_ALT['b5e6550']` holds the three b5e6550 phrases. Each one applies only in final mode at b5e6550, layered over the 31667b4 configuration (NUM_ANCHOR / NUM_WRITTEN); other commits keep the existing refusal.

| line | section | new anchor | written word |
|---|---|---|---|
| l. 1371 | §4.2 | "leave the preferred converter rating and location undetermined" | "undetermined" |
| l. 1572 | §4.6 | "The preferred converter rating and location remain undetermined among the closest alternatives evaluated" | "undetermined" |
| l. 1628 | §5 | "…remained undetermined…" | "undetermined" |

- The new check `v8_final_anchor_alternative::*` requires each anchor to occur exactly once, in its stated section. It also requires the old 31667b4 anchor to be absent, and the anchor to locate F8/F14 with the commit's word.
- The probe reported no other anchors once the crash was fixed.
- **TypeError path:** a missing anchor is no longer appended as a location. It fails a new `v8_every_anchor_located` check, and the S8 sort tolerates an empty location list. Successful runs are unaffected.
  - Control: final mode at 906d468 (scratch) exits with rc 3 and two clean `CHECK FAILED` lines (`ms_anchor` and `v8_every_anchor_located`). The stderr log is 0 B and there is no traceback. Evidence: `control_failed_anchor_906d468/`.

**Probe re-run at b5e6550 (scratch): rc 0, 0 CHECK FAILED, 1533/1533.**
- The three alternatives sit at l. 1371 / 1572 / 1628 in §4.2 / 4.6 / 5, and the old anchors have 0 hits.
- `v8_final_against_draft4`: same ids, numbers and order; `where_changed` is {}.
- Evidence: `probe_b5e6550/attempt2_*`.
- `attempt1_*` is my own first attempt. It crashed with `TypeError: keywords must be strings` (tuple keys passed through `**`); I fixed that before any build.

**l. 1469 ("Appendix~" lost):**
- No writer anchor uses it.
- The audit uses `\label{app:sensitivity_details}` (still present), not the `\ref`.
- The tokens on l. 1469 are claimed by MS.4.3.ru (anchor "for the reference unit of "), which matches at l. 1469.

### Step 3: audit anchors for b5e6550

These changes apply to the extended and final scope only.

- **`--b55d2c51` still reproduces bitwise**, re-run into the new dir `number_audit_v8_repro3_b55d2c51/`:
  - rc 0, `reproduction_ok` true, 630 items, 0 differences.
  - Against repro2, audit.json differs only in run leaves (command out dir, times, git_head, script sha), and audit.csv is byte-identical.
- **MS.4.5.gb** (l. 1556): text "15", record 15.32495 GiB (mean child peak RSS / 2^30), rounds to 15: match.
  - The unit written after the token is read and checked (`unit_written` = GiB).
  - The rule (`unit_check`) is one unit, GiB or GB, shared by the three memory items.
  - I implemented "anchored on 'about 15~GiB'" as this unit check after the token. The anchor phrase itself stays "uses about ".
- **"32~GiB" (l. 1550):**
  - MS.4.5.mem was already audited, against the accounting-time sysctl `hw.memsize` (32 GiB): match, unit GiB.
  - Searching the launch records found a run-time record at `/real_launch_preflight/memory/hw_memsize_gib` = 32.0. It is present in 27 of the 30 main-campaign launch records; the 3 scenario-set launchers record only vm_stat pages.
  - I added **MS.4.5.mem_l** against those 27 records (all equal 32.0): match.
- **Unit-check control** (provisional dry run, b5e6550 text with "15~GB" planted): MS.4.5.mem, mem_l and gb all became `mismatch` as expected. Evidence: `number_audit_v8g_controls/unit_check_planted_15GB/`.
- **Class words:**
  - l. 1465 CW.4.3.credit "not significant" vs record indistinguishable (E72−E73): **match**.
  - l. 1370 CW.4.2.n9 "not significant" vs record unresolved (+12,789 €): **match**.
  - l. 1371 / 1572 / 1628 (CW.4.2.rl / CW.4.6.rl / CW.5.rl): anchor alternatives added. The verdict is "no class word (undetermined)", with the record classes [indistinguishable, unresolved] and the sentence attached.
  - Coverage: all five lines have status `checked`.

### Step 4: final build

- **Command** (canonical, attached, stdout and stderr captured):

  ```
  mkdir manuscript_review/supplement_v8 && <PY> -u manuscript_review/gen_supplement.py --v8-final-at b5e6550bbe50f391ae439ef958efc800ecaeb288 > manuscript_review/supplement_v8/gen_launch.log 2>&1
  ```

  rc 0. The command ran exactly as written, with no adaptation. The build is byte-identical to a scratch rehearsal run just before it (same zip and PDF hashes; `rehearsal_scratch_final_b5e6550/`).
- **Verifier `--v8-final`:** PASS, 0 failures, stderr 0 B. Evidence: `verify_v8_final/`.
  - D10.1: the same 100 rows in the same order; 0 Where cells changed, which equals the results part's record.
  - D10.2: the 3 anchor alternatives, each once in `git show b5e6550:main.tex`.
  - D10.4: the location map's v8_no ↔ v7_no equals both the draft-4 map and the draft-1 map, and the dropped rows equal draft 4's.
  - D10.5: predecessor v7; drafts 1–4 named as superseded with their files' hashes.
  - D10.6: the final status in the record, the provenance and the caption; no "provisional" in s8.tex or the README.
  - D10.0 controls: a planted numeric cell, a planted written word and a planted Where change are all caught.
- **Compile:** tectonic exit 0; 0 warnings, 0 undefined references, 0 overfull boxes, 0 multiply-defined labels, no rerun requested; 39 pages.
- **S12:** every row is at most 3 lines. Evidence: `s12_measure_final.json`, `s12_rows_final.csv`.
  - Maximum 3 lines; distribution 1 line ×4, 2 ×67, 3 ×29.
  - Margin 1.24 cm: text width 526.94 pt vs table 526.55 pt (0.39 pt spare).
  - The method control and the plain and strict builds show 0 overfull boxes.
  - The rows CSV is byte-identical to draft 4's.
- **Term scan (verifier D5):** 0 hits over the 10 TeX files plus the README.
  - Positive control on v7's TeX, hits per term: data-based 15, price-taker 13, original submission 2, multiple applied to prices 8, old 2x/3x label 66.
  - The planted terms are caught, and the ordinary phrases are not flagged.
- **Numeric diff draft 4 → final: 0 numeric cells.** The changed text cells are listed under Blocked item 1.
  - TeX numbers outside the Where cells: none changed.
  - s8.tex: 1 line changed, the caption losing "The locations in the paper are provisional."
  - README: 1 line changed, "(provisional)" dropped from the `where_in_paper` description.
  - Other zip members: identical. At file level, the PDF, aux/log, s8.tex, README, the S8 CSV and SHA256SUMS differ (`final_vs_draft4_files.txt`).
  - Pages 39 → 39.
- **Earlier builds still reproduce.** Evidence: `regen/regen_cmp.txt`; all 24 jobs exit with rc 0.
  - The v2–v7 zips are identical (`864a5779`, `e6f5ce6a`, `d175ea0e`, `d2fa2172`, `5982b57c` ×2).
  - The draft 1–4 zips are identical (`c05ebdab`, `85e7637a`, `230447e0`, `b6d830a3`).
  - results_v2–v7 are identical, except results_v6's compile-test fields, as in W-v8f.
  - Record and Tectonic-stdout run leaves differ only, the same standard as before.
  - The verifier passes for v2–v5 and drafts 1–4 (`regen/verify_*`).
- **Location map:** it agrees with the draft-4 map on v7_no ↔ v8_no. The only difference is the header column, `v8_where_31667b4` → `v8_where_b5e6550`.
- **Zero solves:** every writer, verifier and audit run armed the blocking `SolveProfileGuard(permitted=())` with `verify(0)`. All counts are 0 and pickle loads are 0.

### Step 5: the 8 dropped v7 rows are still dropped

Rows checked: v7 D10 (B7), D11 (B1c), D12 (B8), D14 (B4c), D23 (F7.1), D24 (F7.2), D50 (G6), D51 (G7).

- The writer anchors, the v7 lines (6ecb61b) and the identifying phrases are absent from `git show b5e6550:main.tex` and from `highlights.tex`.
- The value tokens are absent, except "200", which occurs only at l. 2034: "…of all channels at cycle 200." This is penalty adaptation in an appendix and unrelated to F7.
- The results part's `v8_dropped::*` checks also pass.
- Evidence: `dropped_rows_recheck_b5e6550.txt` and `dropped_rows_recheck.py`.

### Step 6: final audit

Output: `data/SRP1/Results/P515S56/number_audit_v8_final_b5e6550/` (audit.json `94ea18ff…`). rc 0, stderr 0 B, script sha `e8d5ea46` (= 9b469f1d).

| object | match | boundary | other |
|---|---|---|---|
| manuscript@b5e6550 | 319 | 1 | — |
| manuscript class words | 10 | — | 3 no class word (undetermined) |
| supplement S9 | 159 | — | — |
| supplement S7 (E67–E73) | 96 | 2 | — |
| supplement S8 (new rows) | 88 (incl. S8.rowset: 100 rows D1..D100 = map) | — | — |
| Fig. S2 data | 9 | — | — |
| carried S7/S8 vs v7 | 20 | — | — |
| **all items** | **672** | **3** | **3** |

**Every non-match:**
- MS.T4.pa.q, l. 1299, "895.0": record 895.04992, boundary distance 0.0008. Boundary.
- S7.E68.Q, "664\,558.3": record 664558.25040, distance 0.004. Boundary.
- S7.E71.Q, "810\,739.6": record 810739.64981, distance 0.002. Boundary.
- CW.4.2.rl, l. 1371, "undetermined", record [indistinguishable, unresolved]: "The comparisons therefore leave the preferred converter rating and location undetermined among the alternatives evaluated." No class word (undetermined).
- CW.4.6.rl, l. 1572: "The preferred converter rating and location remain undetermined among the closest alternatives evaluated." No class word (undetermined).
- CW.5.rl, l. 1628: "The preferred converter rating and location remained undetermined among the closest alternatives evaluated." No class word (undetermined).

**Expectations recorded before the run, against the outcome:**

| expectation | outcome |
|---|---|
| 0 mismatch | 0 ✔ |
| 0 class-word mismatch | 0 ✔ |
| 0 no-source | 0 ✔ |
| 0 anchor-missing | 0 ✔ (anchor_errors 0, descriptor misses 0) |
| 0 unclaimed | 0 ✔ (class words unclaimed 0) |
| exactly the 3 carried boundary items | MS.T4.pa.q, S7.E68.Q, S7.E71.Q ✔ |
| all positive controls caught | numeric_manuscript, numeric_supplement, class_word, deleted_anchor, moved_anchor ✔; class-word self-test ok ✔ |

Beyond the list, 3 items carry the new verdict "no class word (undetermined)" (Blocked item 3).

Coverage: 0 unclaimed numeric tokens; the appC region (Appendix C prose) has 170 numeric tokens; 16 class words in scope, 13 checked and 3 listed.

## Not confirmed

- **highlights.tex** (the separate file) is not read by the audit. The audit reads the `highlights` environment of main.tex (l. 162). The writer locates its anchors in `git show b5e6550:highlights.tex`, and the dropped-rows recheck scanned it. highlights.tex is unchanged between 31667b4 and b5e6550 (`git diff --stat`).
- **The inputs part is not rebuilt.** The final assembles on the committed `inputs_v6` (built at W-v8f), as the final mode is designed to. I did not rebuild inputs at b5e6550, and I did not re-check that no inputs-part text depends on the b5e6550 edits. Those edits are l. 327/328 (nomenclature wording), l. 1469 and l. 1550/1556; inputs_v6 holds S1–S4 data and text, which the verifier D2/D5 checks passed.
- **The repro3 run, the unit-check control and the b5e6550 precheck ran before the audit script was committed.** Their recorded git_head is a0372062; their script content sha `e8d5ea46` equals the file committed in 9b469f1d. Only the final audit ran after that commit (git_head 9b469f1d, same sha).
- **The committed report is `c091a200`;** this wording fix is a follow-up commit.
- **The anchor check reads the paper's wording, not its meaning.** "undetermined" is checked only as consistent with "not significant" for both attached comparisons. Whether the author's sentence is the intended claim is the author's and Expert's call.
