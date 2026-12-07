# P5.15 S56 — Planner handoff (2026-12-07): supplement v6 delivered; nothing running

For the next Planner session, from the Planner. Read this first, then `TASKS.md` (S56 section, "Supplement rebuild"),
then the top of `REVISION_CONTEXT.md`.

**State in one line.** S56 is closed. Numbers are frozen and the manuscript tables are v4 (`a7e34f7c`). Supplement v6, ordered by the author on 2026-12-07, is built and accepted, and the author was told. The author pushed everything through `d75de115` (this file's commit follows it). Nothing is running or queued.

**Standing order (author):** "No further runs without my named order." The supplement order also required:
- zero solves;
- no change to tables v4;
- do not edit the manuscript.

The Overleaf clone `manuscript/6a67305f25e8348fb71380c3/` is read-only.

## Decisions needed

These are with the author. They are open text items from the supplement build, all editorial, and none needs a run. The Planner's recommendation is given for each.

1. **Supplement references in the manuscript** (Overleaf `f836bf5`).
   - These already resolve correctly; no change is needed:
     - l. 1235 → S2;
     - l. 1236 → S3;
     - l. 1243 → S1;
     - l. 1333 → "Table S5", which is the benchmark per solver start.
   - Optional numbering:
     - l. 2198 → "Section S4 (Table S4)";
     - l. 2211 → "Sections S7–S8 (Tables S9–S12)".
   - **Recommend: add both.**
2. **l. 2258, "a hash inventory of every file".** `SHA256SUMS.txt` covers the files inside the zip, and the PDF ships beside the zip, not in it.
   - (a) Reword to "every data file".
   - (b) Put the PDF inside the zip. This needs a v7 build, with zero solves.
   - **Recommend (a).**
3. **Text fixes found while building S4–S8.** No number changes.
   - **l. 1163.** The exit-depth error was run as max(ε^F, ν(x) + ν(incumbent)) (`p515_s56_search_policy.py:243`), not ε^F alone. No classification changes: the two 1× rows this kept unresolved were confirmed worse at 300 cycles, and at 2× both rules agree on every row.
   - **l. 2104.** The tightened complementarity tolerance applies in each cycle that follows a passing residual test (`shared_resources_planning.py:8288`), not "once the residual test is first satisfied".
   - **At 3×.** The lowest plan is indistinguishable from the 1.25 MVA plan (+1.19 k€), and the text does not say so.
4. **Items carried from the number audit** (`P5_15_S56_MS_NUMBER_AUDIT_REPORT.md`, audited at `c4003d2`; not re-checked at `f836bf5`).
   - Two mismatches:
     - l. 2159: RMS 3.9 → 3.8 kW;
     - l. 2259: 0.13 → 0.12 € per day.
   - Three `[X]` placeholders: l. 153, l. 174 and highlights.tex:14. Each should become 21 % of the reference unit's value.
   - "At one point" (l. 2159) is unsupported.
   - "HSL 2.2.3" (l. 2209) should be CoinHSL 2023.11.17.
   - Readings to state:
     - l. 1447: "more than 200 k€" is a bound;
     - l. 1383: the 77.2 / 22.8 % split is by agent;
     - l. 1541: the base of "a further 11 %" is the no-ageing value.
   - l. 2244: "all subsequent evaluations" is the accurate form.

## Blocked on the author

- These are manuscript text edits only the author makes (items 1–4 above).
- Nothing else: the push is done and no run is pending.

## Changed (supplement rebuild, all zero solves)

| commit | content |
|---|---|
| `d906a2f9` | S1–S4 parts: `manuscript_review/supp6_inputs.py` → `supplement_v6_build/parts/inputs/`; report `P5_15_S56_SUPP_INPUTS_REPORT.md` |
| `3dd2f21c` | S5–S8 parts: `manuscript_review/supp6_results.py` → `parts/results/`; report `P5_15_S56_SUPP_RESULTS_REPORT.md` |
| `83aa407d` | `manuscript_review/gen_supplement.py` version-6 mode (`main_v6`); the v2–v5 paths are unchanged |
| `c80c5741` | Planner ruling (a) on the S7 unclosed-quote stop: fix at the writer, re-emit to new directories |
| `de57c766` | Fixes in both writers: the S7 closing quote, € in S1–S4 (text and axes), the figure legend. Also a quote/bracket balance check in all three scripts, the scratch-only option `--regenerate-version`, the v2 parts, and the v2–v5 reproduction evidence (`manuscript_review/supplement_v6_prereq/`) |
| `68bb0991` | The final build `manuscript_review/supplement_v6/` and `P5_15_S56_SUPPLEMENT_V6_REPORT.md` |
| `d75de115` | `TASKS.md` and `REVISION_CONTEXT.md`: Sup-C accepted, author informed, STOP |

There are no production, harness, driver or formulation changes. Tables v4 and supplements v1–v5 are byte-unchanged. Supplement v5 `d2fa2172` remains the previously submitted file.

## Found

**Deliverables:**
- `manuscript_review/supplement_v6/supplement.pdf`: 32 pp, sha256 `43476cedf68c851fae822e630fe776f99801bd7508136c2b7a266c793659d6ea`.
- `manuscript_review/supplement_v6/SRP1_supplement_v6_5982b57c.zip`: 26 entries (24 CSVs, README.md, SHA256SUMS.txt), sha256 `5982b57c916700a338040e3abdce2c5e99fe6caa08f132505d05c23f5e7fb534`.

**Map** (read from `logs/supplement.aux` by the Planner):

| Section | Page | Tables and figures |
|---|---|---|
| S1 Market prices | 2 | Figs S1–S2 |
| S2 Transmission network | 4 | Table S1, Fig S3 |
| S3 Distribution networks | 6 | Tables S2–S3, Figs S4–S12 |
| S4 Numerical settings | 16 | Table S4 |
| S5 Coordination benchmark | 19 | Table S5 (per solver start, `tab:supp-benchmark-starts`), Table S6 |
| S6 Screening at 1× and 2× | 20 | Tables S7–S8 |
| S7 Evaluation record | 22 | Tables S9–S11 |
| S8 Pairwise comparisons | 26 | Table S12 |

**Checks:**
- Build checks: 169/169.
- Compile: Tectonic 0.17.0, 0 errors / warnings / undefined labels / over- or underfull boxes.
- Terminology scan: 0 hits; negative control 48/48.
- Determinism: a rebuild is byte-identical, except Tectonic's stdout note order.
- Agreement with tables v4: 0 mismatches (Sup-B: 84 cells, 49 differences, 37 classes).

**Planner verification:**
- Old parts and v1–v5 are unchanged since `c80c5741`.
- Part diffs are limited to s7 l. 7 and three € lines in s4; the figures differ only in the legend, plus the S1 axis label.
- All CSVs are byte-identical.
- Hashes match.

There were no recorded predictions in this order, which was a build rather than an experiment.

## Not confirmed

- **PDF pages not viewed.** The Planner could not render pages (no poppler on this machine). The Worker viewed pp. 1, 2, 8, 16, 17, 19, 22 and 26 in Quick Look. The rest were checked only through the compile log and the `.aux` map. The € glyph in the figures was seen only in Quick Look.
- **No compile in the journal class or with pdfLaTeX / LuaLaTeX / XeLaTeX.** None is installed.
- **Overleaf commits after `f836bf5` not checked.** Audit items (4) were not re-checked at `f836bf5`, so some may already be fixed.
- **Table S12 row height.** The narrow "Where in the paper" column wraps rows to up to 9 lines. This is the original Sup-B layout; it is left as is unless the author asks.
- **Bookkeeping fix in this commit.** In `TASKS.md`, the Sup-C line had lost a `''` in its text, and the audit step was still unticked although it was done (`bbb77b1f`). Both are fixed in this commit.

## How to resume

- **If the author orders text-only follow-ups** (e.g. a v7 with the PDF inside the zip): reuse `gen_supplement.py`. Write a new version directory and never rebuild into `supplement_v6/` (CLAUDE.md, no re-run onto a cited artefact).
- **If the author orders anything that solves:** the frozen specs and the S56 closure in `PLANNER_BRIEF_2026-09-13.md` (latest addenda) govern. Do not infer an order from this file.
