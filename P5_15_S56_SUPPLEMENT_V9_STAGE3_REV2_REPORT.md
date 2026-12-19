# P5.15 S56 — Supplement v9, stage 3, revision 2: candidate for independent review (Planner report, 2026-12-19)

This report follows `P5_15_S56_SUPPLEMENT_V9_STAGE3_REPORT.md`.

**Order** (author, 2026-12-19):
- S3-L1 accepted.
- S3-C4 wording given verbatim.
- S3-C5: "available capacity" → "available energy".
- Commit and push the candidate. Stage 3 is provisionally accepted, pending the author's visual and editorial review.
- Stage 3.5 is held.

Predictions T1–T4 were recorded in `d7be1086` before the run.

**Candidate:** `manuscript_review/supplement_v9_draft3r2_43f4a56/`

| File | Pages / size | sha256 |
|---|---|---|
| `supplement.pdf` | 34 pages, 10 pt | `2fb131cd1c7bfe0b5e5d32c0a04ea081758ad5fe723d3509484a4c6dbd1c1e3c` |
| `SRP1_supplement_v9_draft3r2_072b4cae.zip` | 12,512,629 B | `072b4caeede838fdb467a2ffb63017cec40d550ac259fd69ab798ee2fdc807b8`, byte-identical to draft 3's zip |
| `supplement_v9_draft3r2_43f4a56_record.json` | — | `4c44d073a01c19f894774f449ad8d7180f568bc12876a580fdc6f2a642125cc8` |

The Planner re-checked the hashes. Evidence: `manuscript_review/supplement_v9_draft3r2_evidence/`, with `WORKER_REPORT_W-v9j.md` saved verbatim and hashed.

## Decisions needed

None. The candidate goes to your visual and editorial review. Stage 3.5 stays held until that review is complete.

## Blocked on the author

- **Push**, if the Planner's push from this session fails for lack of credentials, as it did on 2026-12-19:

```bash
git push origin feature/derivative-free-planning
```

- The stray untracked `supplement_v9_draft2r4_evidence/boundary_test/boundary_test.json` at the repository root is still there. It is harmless; deleting it is your call.

## Changed

- `d7be1086`: rulings and predictions.
- `ca2e10b0`: writers, `--v9-draft3-rev 2` (the default stays 1).
- `6f686b23`: results part `results_v9d3r2/`.
- `8bb86797`: draft and evidence.
- The commit carrying this report also carries TASKS.md and REVISION_CONTEXT.md.

**s9.tex** changes on two lines only. The Planner checked the diff and preview p. 29.
- **l. 41 (S3-C4):** "On the representative summer day of 2030 discussed in Section 4.2 of the article, the unit discharges at approximately 1 MW during both 07:00–08:00 and 20:00–21:00."
  - This is your sentence, verbatim. The source uses the existing LaTeX ties (`Section~4.2`, `1~MW`), which render as normal spaces.
  - Section 4.2 of the article does contain "the representative summer day of 2030" (checked by the writer).
- **l. 9 (S3-C5):** both "available capacity" → "available energy". No other "available capacity" remains in any source, README or CSV.

## Found

| | Prediction | Outcome |
|---|---|---|
| T1 | Every archive member is byte-identical to draft 3 | **Held.** The whole zip is byte-identical (072b4cae) |
| T2 | The PDF text differs only in the two S9 sentences | **Held.** Only p. 29 changes; the paragraph re-flows with one new hyphenation ("conven-tional") |
| T3 | All 47 labels keep their numbers and pages; 34 pages | **Held.** `.aux` is byte-identical to draft 3 (Planner `cmp`); 0 warnings, 0 undefined references, 0 overfull boxes; canonical cache unchanged |
| T4 | All earlier releases reproduce, now including draft 3 revision 1 | **Held.** 33 jobs; revision 2 deterministic across three builds |

- **Verifier:** draft 3 revision 2 passes, and all earlier verifier modes pass.
- **Negative controls:** 10 of 10 caught. The 3 new ones are the old "(Section 4.2 of the article)" placement, a reinstated "available capacity", and one word of the new sentence altered.
- **Hourly datasets:** `check_s9.py` (relative and `--absolute`) passes again, and its outputs are identical to draft 3's.
- **Zero solves:** 0 solves and 0 pickle loads. 0 Pyomo model builds, by a probe whose positive control counted 2.

## Not confirmed

- **Rev-1 verifier log.** Re-running the draft-3 revision-1 verifier prints "v9 draft 3 rev 1 stage 3" where the committed log reads "v9 draft 3 stage 3". This is a label token introduced by the revision flag. All artifacts reproduce byte for byte.
- **Previews.** Pages 29–34 were inspected; the rest of the PDF is text-identical to draft 3.
