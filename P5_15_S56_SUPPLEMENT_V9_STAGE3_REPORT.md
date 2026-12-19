# P5.15 S56 — Supplement v9, stage 3: Section S9, opening and hourly data (Planner report, 2026-12-19)

**Order** (author, 2026-12-19):
- Stage 2 accepted (revision 4).
- Proceed from the committed proposal `JES_S9_proposal.zip` (sha256 6cc52da0…).
- Planner corrections S3-C1 to S3-C3 approved, with the author's refinement of the Figure S21 caption.
- Stage 3.5 announced and excluded from this build.

Predictions S1–S8 were recorded in `b1f5e2a3` before the run. Manuscript frozen at Overleaf `43f4a56`.

**Draft:** `manuscript_review/supplement_v9_draft3_43f4a56/`

| File | Pages / size | sha256 |
|---|---|---|
| `supplement.pdf` | 34 pages, 10 pt (revision 4: 38) | `03bccbee2e7745c760667cf3181093e8c85322c4696033399d28949484fc9712` |
| `SRP1_supplement_v9_draft3_072b4cae.zip` | 12,512,629 B | `072b4caeede838fdb467a2ffb63017cec40d550ac259fd69ab798ee2fdc807b8` |
| `supplement_v9_draft3_43f4a56_record.json` | — | `7d8096443b15082e1177eb4cdefc79e9b6492a8f48a2de6c3b144ba2bab34979` |

The Planner re-checked all three hashes. Evidence: `manuscript_review/supplement_v9_draft3_evidence/`, with the Worker report `WORKER_REPORT_W-v9d.md` saved verbatim and hashed. Previews of pages 1 and 29–34 are in `previews/`; the Planner inspected pp. 29, 30 and 34.

## Decisions needed

1. **Accept layout deviation S3-L1: remove one `\clearpage` from the proposal.**
   - The deleted break is the one after the first grid. At 10 pt neither 2 × 2 grid (about 530 pt high) fits on a page together with its introducing text.
   - With the proposal's break, the grids fall on pp. 30 and 32 with an almost empty text page between them. Without it, they are on consecutive pages: S13–S16 on p. 30 and S17–S20 on p. 31.
   - The cost is that p. 29 (S9 opening text) and p. 32 (Tables S13–S14) are each about half empty. That is normal float placement around full-page grids.
   - Recommendation: accept.
2. **Two wording corrections to the proposal's S9 text, not yet applied.** Both follow rules you have already set.
   - **S3-C4, attribution.** The current text reads "On the summer day of 2030, the unit discharges at approximately 1 MW during both 07:00–08:00 and 20:00–21:00 (Section 4.2 of the article)."
     - The article (l. 1416) says only "similar discharge levels" and shows the level graphically. Its "approximately 1 MW" refers to ADN 7 imports. The value is correct: −0.9985 MW and −0.9990 MW in the dataset.
     - Proposed: "On the summer day of 2030 shown in Section 4.2 of the article, the unit discharges at approximately 1 MW during both 07:00–08:00 and 20:00–21:00."
     - The citation then points to the day and the figure, not to the number.
   - **S3-C5, terminology.** "starts and ends at 50 % of the available capacity" and "Dashed lines mark 10 % and 90 % of available capacity" contradict the figure legend, "10 % and 90 % of available energy". "Capacity" could also be read as the 1 MVA rating.
     - Proposed: replace "available capacity" with "available energy" in both places (s9.tex l. 9). 3.51 and 3.10 MWh are energies: 0.9 × 3.51 = 3.16 is the upper dashed line in Figure S13.
   - Recommendation: apply both as draft 3 revision 2, about 30–60 min of Worker time with zero solves. Bundle them with any comments you have on this draft, so that you review one final revision.
3. **Accept Stage 3 as draft 3, subject to 1–2.**

## Blocked on the author

- **Push after approval.** The branch is 3 commits ahead of origin (`ab3d4667`, `c0831cbc`, `4c6946b7`), plus this report's commit. Push only after you accept:

```bash
git push origin feature/derivative-free-planning
```

- **Housekeeping, your call.** A stray untracked file from the revision-4 run, `supplement_v9_draft2r4_evidence/boundary_test/boundary_test.json`, sits at the repository root instead of under `manuscript_review/`. It is not cited, and the committed revision-4 evidence holds the boundary-test logs. Deleting it needs your permission; leaving it untracked is harmless.

## Changed

- `b1f5e2a3`: order, design, Planner corrections and predictions S1–S8.
- `68d34c8a`: your acceptance of Stage 2 and the Stage 3 rulings.
- `ab3d4667`: writers.
  - New modes `--v9-draft3` and `--v9-draft3-at 43f4a56`, plus verifier `--v9-draft3`.
  - All earlier modes and defaults are unchanged.
- `c0831cbc`: new results part `supplement_v9_build/parts/results_v9d3/`.
- `4c6946b7`: draft and evidence.

**Against revision 4** (Planner check, archives unzipped):
- **Archive:**
  - Added: `S9_adn7_interaction_2030_summer.csv` (byte-identical to `ms_figures_v5`, 5eba7918) and `S9_tn_generation_2030_summer.csv`.
  - Changed: only `README.md` and `SHA256SUMS.txt`.
  - All other 33 members and all 21 figure assets are byte-identical.
- **Opening:** only the sentence "It also compares four fixed investment plans at 0.75× the base flexibility prices." is added.
- **S9:** the proposal text, subsection titles and captions, including the Table S16 caption deferred from Stage 2, plus:
  - **S3-C1:** after "…using the criteria of Section S8", the explicit rule "A comparison of the same plan under two settings is resolved when |Δ| > R + 3 k€, V ≤ R/4 and the evaluation limits are met." S8 states no numeric same-plan threshold, which was checked.
  - **S3-C2:** the Figure S21 caption, as you refined it. The Planner checked it on p. 34:
    - SoH trajectories "with the terminal credit included (E23, E72 and E71)";
    - SoH values 0.774, 0.893 and 1.000;
    - "The net savings without terminal credit, 131.8, 229.5 and 323.3 k€, come from different evaluations (E54 and E73, re-optimized without the credit, and E71 with the constant credit subtracted). Table S15 compares the settings in detail."
    - The value order matches the evaluation order.
  - **S3-C3:** the Worker listed 15 facts dropped from the old captions. Each is still in the S9 text or visible in the unchanged figure, so nothing needed restoring. For example, "Positive power denotes charging" and the 3.51 / 3.10 MWh values are in the introducing paragraph, and the 10 % / 90 % lines are in the legend. The list is in the record (`dropped_caption_facts`).
  - **S3-L1:** as in Decision 1.
- **Tables and numbering:** the five table bodies and every label number equal revision 4. 13 S9 floats changed page, all as intended by the grids.
- **README:**
  - The new S9 title, "Operation and Economic Performance of the Selected Plan".
  - The two hourly datasets, described from the proposal's data notes, with no version references and nothing attributed to the article.
  - The absolute conventional-generation columns.
  - The lower-bound note: each generator at its limit shows −0.001 MW, because the modelled bound is Pmin − 1e-5 p.u.

## Found

| | Prediction | Outcome |
|---|---|---|
| S1 | Every number and class in S9 tables and in all existing CSVs equals revision 4 | **Held.** Planner archive diff |
| S2 | Interaction CSV byte-identical; TN CSV has 24 periods; period 8 Δ = −0.649 MW; period 21 generators 1–3 at the lower limit in both evaluations | **Held.** −0.6486 MW; flags 1,2,3 / 1,2,3 (Planner read) |
| S3 | Workbook hashes ac4e3b53 / 1897bdb7; with − without = Δ within 1e-8 | **Held.** Max deviation 1.24e-14 MW (Planner recomputed from the archived CSV); absolute profiles for both evaluations now included |
| S4 | `check_s9.py` assertions pass | **Held.** Relative run and `--absolute` run both pass |
| S5 | Numbering unchanged (S1–S9, Tables S1–S17, Figures S1–S21) | **Held.** All 47 `.aux` labels at the same numbers |
| S6 | Figures S13–S16 on one page, S17–S20 on the next | **Held.** pp. 30 and 31, with S3-L1 |
| S7 | At 0.75× all four fixed plans are classed worse | **Held.** D46 −49.6, D75 −36.6, D76 −61.5, D77 −60.9 k€ net saving, all worse; Table S17, p. 34 |
| S8 | All earlier releases reproduce byte for byte | **Held.** v2–v8, v8 drafts 1–4, v9 draft 1 and draft 2 revisions 1–4 reproduce. All verifier modes pass, and the 25 Stage 2 negative controls are caught again |

**Proposal claims verified against the records:**
- 65.6 %;
- 61.8 % (ADNs 7 and 9 together);
- daily displaced 1.87 / 2.51 / 0.97 / 5.45 MWh;
- 2025 maximum 0.06 MWh;
- morning −0.65 MW TN generation;
- evening ADN 7 +1.01 / −1.00 MW;
- −49.6 at 0.75× and 182.4 at 1×.

25 prose values in all trace to archive sources. One correction to my own pre-review: 65.6 % uses Table S15's 529.5 k€, not "529.6" as in TASKS. (192.0 + 155.2) / 529.5 = 65.56 %, and the printed result is unchanged.

**Section and figure references:**
- "Section 4.2 of the article" is correct at 43f4a56 ("Shared ESS Investment and Operational Benefits", l. 1358–1434).
- No former §4.2 title remains anywhere.
- The article's ADN 7 figure is Figure 3 by float order. It could not be confirmed by compiling, because the article class is not in the offline cache. The supplement uses no ordinal, so nothing depends on this.

**Other checks:**
- Fixed-plan versus search: "The investment search was not repeated at 0.75×" is stated (p. 34), and S6 screens only at 0.5× and 1×.
- Verifier `--v9-draft3`: PASS.
  - Seven new negative controls are all caught: same-plan sentence removed, an SoH value removed, the interaction CSV altered by one byte, a TN Δ altered, a grid figure moved by an `.aux` edit, "0.75" removed from the opening, and a data-note fact dropped.
  - 0 warnings, 0 undefined references, 0 overfull boxes.
  - Canonical cache unchanged.
- Zero solves and zero pickle loads. The workbooks were read only.
- Previews: axis labels and legends are readable at print size on both grid pages, and each caption sits under its own panel. Stage 3.5 is not included.

## Not confirmed

- **The article figure ordinal:** taken from float order only (above).
- **Absolute ADN 7 columns:** these interaction-CSV columns were checked by bytes, by with − without = Δ, against the attribution budget, and against the S9 ESS power. They were not re-read from the workbooks.
- **"Search not repeated at 0.75×":** checked against S6's screening tables, not against every launch directory.
- **Pre-existing verifier fault, not fixed:** `verify_supplement.py --v9-draft2 --v9-draft2-rev 4` fails if `--out-dir` does not exist yet, because it writes its side tables before creating the directory. Its committed outputs are unaffected.
