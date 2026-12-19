# P5.15 S56 — Supplement v6, final build (Sup-C2: part fixes at the writers, then assembly)

Zero solves: every builder, the generator and the verifier ran under `SolveProfileGuard(permitted=())`, verified at
0 solves and 0 process launches, with `pickle.load` / `pickle.loads` blocked (0 / 0).
Read-only: the Overleaf clone (`git show` only), the committed parts `parts/inputs/` and `parts/results/`,
supplement v1–v5, tables v4, and production code. TASKS.md and REVISION_CONTEXT.md were not touched.

## Blocked on Planner

Nothing blocks. Three points are for the author (text only, optional):

1. **l. 2198 and l. 2211 at f836bf5 name "the supplementary material" with no section.** The targets are Section S4
   (numerical settings) and Sections S7–S8 (record and comparisons). The 44 exit evaluations are in Section S6.
   - Options: (a) leave as is; (b) add "(Section~S4)" at l. 2198 and "Sections~S6–S8" at l. 2211.
   - Cost: two words each in the text; no number changes.
   - Recommendation: (b). Every other supplement reference in the paper is numbered.
2. **l. 2258 says "a hash inventory of every file".** `SHA256SUMS.txt` in the zip covers every file in the zip.
   `supplement.pdf` is delivered beside the zip, as Sup-C decided, so that inventory does not cover it.
   - Options: (a) keep the wording, since the PDF is the paper's supplement and not a data file; (b) "...of every data
     file".
   - Recommendation: (a), unless the journal reads "every file" literally.
3. **Tectonic's stdout log is not byte-stable.** Its two `note: Writing ...` lines (`.aux`, `.toc`) come out in a
   different order between runs. The PDF, the zip, the `.aux` and the TeX log are byte-identical. This affects only
   the record's hash entry for `logs/tectonic_stdout.log`. No action is proposed.

## Changed

**Commits.**
- `de57c766`: builder fixes, the new part directories, the generator change and the v2–v5 reproduction evidence.
- This report's commit: `manuscript_review/supplement_v6/` and this report.

**`manuscript_review/supp6_results.py`, the S7 quote.**
- The fault was at the writer. The Python literal `'... ``no credit'' = ...'` ended at the first `'`. Python then
  joined the next literal onto it by implicit concatenation, so the closing `''` vanished.
- The fix is `\'\'`.
- New check `quotes_and_parentheses_balanced::<fragment>`. Every line of every fragment must balance its LaTeX quotes
  (` `` `/`''`) and parentheses in nesting order. Escaped characters are skipped.
- New check `quotes_and_parentheses_negative_control`. Five planted defects, including the exact S7 string, must all
  be flagged.
- Default output is now `parts/results_v2/`.
- Result: 766/766 checks (761 + 4 + 1).

**`manuscript_review/supp6_inputs.py`, euro sign and legend.**
- In S4's LaTeX, `kEUR` becomes `k\euro{}` and `EUR/MWh` becomes `\euro{}/MWh`. S4 carries the results fragments'
  line `\providecommand{\euro}{\texteuro}` after its `\section` line.
- The S1 figure axes use `[€/MWh]`. This is a literal € in DejaVu Sans; the Quick Look render shows it correctly.
- Legend: each quantity now appears as a colour patch, not a line. The profile line styles are drawn in grey: thin
  dotted / dashed / dash-dotted for scenarios 1–3, thick solid for the expected profile. The legend now matches the
  drawing, where the expected profile is the thick solid line in the quantity's colour.
- New checks: balance per fragment, its negative control (shared with the generator), no "EUR" in any fragment, and
  `\euro` defined where used.
- Default output is now `parts/inputs_v2/`.
- Result: 82/82 checks (75 + 7).
- **CSV units:** CSV headers, CSV text cells (e.g. `S4_numerical_settings.csv`), the provenance units and the README
  keep the ASCII "EUR". The CSVs had to stay byte-identical, and the README states the units ("in EUR ... the printed
  tables give k EUR").

**`manuscript_review/gen_supplement.py`.** Changes apply to the v6 path and to argument handling only.
- `V6_PART_DIRS` = `inputs_v2` / `results_v2`.
- The record holds `parts.dirs` and `parts.commits` (both `de57c766...`). It also holds
  `parts.superseded_first_builds`: inputs `d906a2f9...`, results `3dd2f21c...`, `read: false`.
- The same balance check runs on the eight fragments and on the front matter, with its negative control.
- New option `--out-dir DIR --regenerate-version N`, scratch only. It rewrites committed version N with the committed
  record of N−1 as predecessor. It replaces the uncommitted scratch driver the previous Worker used for the v2–v5
  reproduction.
- Result: 169 checks (159 + 8 + 2).

**`manuscript_review/supplement_v6_prereq/`.** Committed this time:
- `regen_v{2..5}/gen_launch.log` and `regen_cmp.txt`;
- `verify_v{2..5}/verify_supplement_v{N}_result.json` and `verify_launch.log`;
- `SHA256_INVENTORY.txt`.

**Launches**, all attached, with both streams captured:
```
mkdir -p manuscript_review/supplement_v6_build/parts/inputs_v2 && python -u manuscript_review/supp6_inputs.py \
  > .../inputs_v2/build_stdout.log 2> .../inputs_v2/build_stderr.log                        # exit 0, 82/82
mkdir -p .../parts/results_v2/logs && python -u manuscript_review/supp6_results.py --compile-test <scratch>/c2_ct_prod \
  > .../results_v2/logs/supp6_results_stdout.log 2> .../results_v2/logs/supp6_results_stderr.log   # exit 0, 766/766
for N in 2 3 4 5: python -u manuscript_review/gen_supplement.py --out-dir <scratch>/c2_regen/vN --regenerate-version N \
  > manuscript_review/supplement_v6_prereq/regen_vN/gen_launch.log 2>&1                    # exit 0 x4
for N in 2 3 4 5: python -u manuscript_review/verify_supplement.py --supplement-dir manuscript_review/supplement_vN \
  --out-dir manuscript_review/supplement_v6_prereq/verify_vN > .../verify_vN/verify_launch.log 2>&1   # exit 0 x4
mkdir manuscript_review/supplement_v6 && python -u manuscript_review/gen_supplement.py --force-new-version \
  > manuscript_review/supplement_v6/gen_launch.log 2>&1                                     # exit 0, 169/169
```
In each command, `python` is `/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python`. The canonical v6 run
required every part file and the generator to be committed and clean; they were, at `de57c766`.

## Found

### The PDF and the zip

| artefact | path | size | sha256 |
|---|---|---|---|
| PDF | `manuscript_review/supplement_v6/supplement.pdf` | 371,000 B, **32 pages** | `43476cedf68c851fae822e630fe776f99801bd7508136c2b7a266c793659d6ea` |
| zip | `manuscript_review/supplement_v6/SRP1_supplement_v6_5982b57c.zip` | 12,424,331 B, **26 entries** | `5982b57c916700a338040e3abdce2c5e99fe6caa08f132505d05c23f5e7fb534` |

- **Zip entries:** 24 CSVs (S1–S8 prefixes), `README.md` and `SHA256SUMS.txt`. They are sorted, dated 1980-01-01,
  mode 0644 and ZIP_STORED. The PDF is not in the zip.
- **Same zip as the Sup-C test build** (`5982b57c`). The CSVs are byte-identical, and the README is generated from
  provenance columns that did not change.
- **The PDF differs from the test build** (`d07d7864` before). The differences are S4's two € rows, the S7 quote and
  the 12 re-rendered figures.
- **Record:** `supplement_v6_record.json`. Its predecessor is v5 (`d2fa2172...`).
- **Inventory:** `manuscript_review/supplement_v6/SHA256_INVENTORY.txt`, 29 files.

### Section / table / figure map

Numbers come from the compiled `.aux`. They equal the static count (a generator check).

| label | number | page | caption / title (start) |
|---|---|---|---|
| `sec:supp-s1` | Section S1 | 2 | Market prices |
| `fig:supp-energy-prices` | Figure S1 | 2 | Wholesale energy prices of the market scenarios, 2025 |
| `fig:supp-flexibility-prices` | Figure S2 | 3 | Data-based flexibility procurement prices of the market scenarios, 2025 |
| `sec:supp-s2` | Section S2 | 4 | Transmission network |
| `tab:supp-tn-generators` | Table S1 | 4 | Generators of the TN and installed capacity in each representative year |
| `fig:supp-tn-res` | Figure S3 | 5 | Available TN wind and solar PV generation, 2025 |
| `sec:supp-s3` | Section S3 | 6 | Distribution networks |
| `tab:supp-adn-res-generators` | Table S2 | 6 | RES generators of the ADNs and installed capacity |
| `tab:supp-adn-loads` | Table S3 | 6 | Flexible loads of the ADNs: bus and flexible-load ratio |
| `fig:supp-adn5-res` | Figure S4 | 7 | ADN at TN node 5: available wind and solar PV generation |
| `fig:supp-adn5-demand` | Figure S5 | 8 | ADN at TN node 5: total active and reactive demand |
| `fig:supp-adn5-flexibility` | Figure S6 | 9 | ADN at TN node 5: total upward and downward flexibility limits |
| `fig:supp-adn7-res` | Figure S7 | 10 | ADN at TN node 7: available wind and solar PV generation |
| `fig:supp-adn7-demand` | Figure S8 | 11 | ADN at TN node 7: total active and reactive demand |
| `fig:supp-adn7-flexibility` | Figure S9 | 12 | ADN at TN node 7: flexibility limits |
| `fig:supp-adn9-res` | Figure S10 | 13 | ADN at TN node 9: available wind and solar PV generation |
| `fig:supp-adn9-demand` | Figure S11 | 14 | ADN at TN node 9: total active and reactive demand |
| `fig:supp-adn9-flexibility` | Figure S12 | 15 | ADN at TN node 9: flexibility limits |
| `sec:supp-s4` | Section S4 | 16 | Numerical settings |
| `tab:supp-numerical-settings` | Table S4 | 16 (to 18) | Numerical settings of the evaluations |
| `sec:supp-benchmark` | Section S5 | 19 | Coordination benchmark |
| `tab:supp-benchmark-starts` | **Table S5** | 19 | Coordination benchmark: operating cost per solver start |
| `tab:supp-benchmark-networks` | Table S6 | 19 | Coordination benchmark by network |
| `sec:supp-screening` | Section S6 | 20 | Screening results |
| `tab:supp-screening-1x` | Table S7 | 20 | Screening results at data-based prices |
| `tab:supp-screening-2x` | Table S8 | 21 | Screening results at twice the data-based prices |
| `sec:supp-record` | Section S7 | 22 | Evaluation record |
| `tab:supp-record-costs` | Table S9 | 22 | Evaluation record: costs at cycle 300 |
| `tab:supp-record-terms` | Table S10 | 23 | Evaluation record: numerical acceptance terms at cycle 300 |
| `tab:supp-record-scenario` | Table S11 | 25 | Evaluations under the full scenario set: interface terms |
| `sec:supp-pairs` | Section S8 | 26 | Pairwise comparisons |
| `tab:supp-pairs` | Table S12 | 26 | Pairwise comparisons reported in the paper |

### Manuscript references at Overleaf f836bf5

Source: `main.tex`, read with `git show f836bf5:main.tex`; the clone HEAD is `f836bf5af1cb...`. Every line that
mentions "supplement" or an S-number is listed. Nothing else was found with
`grep -i "supplement|online|S[0-9]|data archive|data files"`.

| line | current text (excerpt) | correct target | change needed |
|---|---|---|---|
| 1235 | "...the 2025 TN renewable-generation profiles are provided in Section~S2 of the supplementary material." | Section S2 (`sec:supp-s2`), p. 4 | none (resolves as expected) |
| 1236 | "The corresponding ADN data, including generation, demand and flexibility profiles and flexible-load ratios, are provided in Section~S3." | Section S3 (`sec:supp-s3`), p. 6 | none |
| 1243 | "Seasonal price profiles are provided in Section~S1 of the supplementary material." | Section S1 (`sec:supp-s1`), p. 2 | none |
| 1333 | "...the lowest cost from three solver starts is reported (Table~S5 of the supplementary material)." | Table S5 (`tab:supp-benchmark-starts`), p. 19 | none |
| 2198 | "Solver tolerances, normalization factors, coordination parameters and storage-model numerical settings are provided in the supplementary material." | Section S4 / Table S4, p. 16 | optional: add "(Section~S4)" |
| 2211 | "The supplementary material lists all evaluations and the pairwise comparisons." | Sections S6 (exit), S7 (300-cycle record) and S8 (comparisons) | optional: "Sections~S6–S8 of the supplementary material list..." |
| 2258 | "...are provided as supplementary material, together with machine-readable data files and a hash inventory of every file." | the PDF plus the data zip (24 CSVs, README.md, SHA256SUMS.txt) | none; see Blocked on Planner, point 2 |

The generator checks that every numbered reference resolves to its expected label: S1, S2 and S3 resolve to their
sections, and Table S5 to the benchmark per solver start. The check passed.

### Part diffs (committed first builds against the re-emitted parts)

**`parts/inputs/` (d906a2f9) against `parts/inputs_v2/` (de57c766).** Each directory holds 38 files with the same
names.
- **Byte-identical:**
  - all 18 CSVs;
  - `s1.tex`, `s2.tex`, `s3.tex`;
  - `build_stderr.log` (0 B).
- **`s4.tex`: three lines differ.**
  - +l. 2 `\providecommand{\euro}{\texteuro}% euro sign; ...`
  - l. 55: `10~kEUR; 17.49~kEUR & 10~kEUR; not used` becomes `10~k\euro{}; 17.49~k\euro{} & 10~k\euro{}; not used`.
  - l. 61: `1{,}000~EUR/MWh` becomes `1{,}000~\euro{}/MWh`.
- **The 12 figure PDFs differ:** the legend in all 12, and the S1 axes (`[€/MWh]`). The plotted data are the
  unchanged CSVs.
- **`provenance.json` differs in these places only:**
  - the script sha256 (`5455953f` to `f49287bd`);
  - `git_head`;
  - the 12 figure sha256s;
  - three S4 table cell texts;
  - four `ev_tex` / `sp_tex` setting strings (the same € substitutions).
  - The plain-text setting values and every CSV and column record are unchanged.
- **`checks.json`:** 75 to 82 checks, all ok. Seven checks were added, and none was removed or altered.
- **`build_stdout.log`:** the `out_dir` line and the seven new PASS lines.

**`parts/results/` (3dd2f21c) against `parts/results_v2/` (de57c766).** Each directory holds 14 files with the same
names.
- **Byte-identical:**
  - all 6 CSVs;
  - `provenance.json`;
  - `s5.tex`, `s6.tex`, `s8.tex`;
  - `logs/supp6_results_stderr.log` (0 B).
- **`s7.tex`: one line differs.** At l. 7, ` ``no credit = ` becomes ` ``no credit'' = `.
- **`checks.json`:** 761 to 766 checks, all ok. Five were added: `quotes_and_parentheses_balanced::s5..s8` and
  `quotes_and_parentheses_negative_control`. Compile test: exit 0, 0 errors, 0 undefined references, 17 pages.
- **`logs/supp6_results_stdout.log`:** the `git HEAD` line and `checks 766/766`.

On the committed first builds, the new balance check finds exactly one fault in the eight fragments:
`results/s7.tex` l. 7, unclosed ` `` `.

### v2–v5 reproduction and verification (committed in `manuscript_review/supplement_v6_prereq/`)

| version | regenerated zip sha256 = committed | verify_supplement.py | controls |
|---|---|---|---|
| v2 | `864a5779...` identical | PASS, 0 failures | 21/21 caught |
| v3 | `e6f5ce6a...` identical | PASS, 0 failures | 21/21 |
| v4 | `d175ea0e...` identical | PASS, 0 failures | 22/22 |
| v5 | `d2fa2172...` identical | PASS, 0 failures | 25/25 |

- The comparison was made by `cmp` of each scratch zip against `manuscript_review/supplement_vN/*.zip`, and is
  recorded in `regen_cmp.txt`.
- That file also records the generator sha256 used: the one committed at `de57c766`.
- The verifier read the committed `supplement_vN/` directories. Its results were written to `verify_vN/`.

### Compile

- Tectonic 0.17.0 ran with `--only-cached` and `SOURCE_DATE_EPOCH=315532800` and exited 0.
- Errors 0, undefined references 0, multiply-defined labels 0.
- Overfull boxes: none. Underfull boxes: 0. Warning lines: none. Tectonic stderr: empty. No rerun was requested.
- Generator checks: 169, failed 0.

### Determinism

- The canonical build was compared with a scratch rebuild (`--out-dir <scratch>/c2_v6_det --regenerate-version 6`:
  version 6, predecessor v5, as the canonical run).
- **Byte-identical:**
  - the zip;
  - `supplement.pdf`;
  - `supplement.tex`;
  - s1–s8;
  - the 12 figures;
  - `supplement.aux`, `supplement.log` and `tectonic_stderr.log`.
- **Not identical:** `tectonic_stdout.log`, where two note lines swap order.
- Apart from `out_dir` and `canonical`, the two records differ only in that log's hash.
- The pre-commit scratch build (`c2_v6_test1`) produced the same PDF and zip sha256.
- Both parts were rebuilt into scratch, and the rebuilds were byte-identical to the committed parts:
  - inputs: 36/36 files, logs excluded; stdout identical apart from the `out_dir` line;
  - results: 12/12 files; stdout identical.

### Terminology scan

- **Scope:** `supplement.tex`, the eight fragments, README.md and the 24 CSV headers.
- **Patterns:** plan codes, hex keys, file paths, file names, function names (the def names of the project .py
  files), internal words and internal names.
- **Result: 0 hits.**
- **Negative control:** 48/48 caught (16 plants × 3 text kinds).

### Visual check

Quick Look renders were made from single-page extracts of `supplement.pdf`. All were viewed.
- **p. 1:** title, front matter and contents S1–S8 with pages 2/4/6/16/19/20/22/26. Clean.
- **p. 2 (S1, Figure S1):**
  - the axis reads "[€/MWh]";
  - the legend reads "Energy" as a blue patch, Scenarios 1–3 as grey thin styles, and "Expected profile" as a grey
    thick solid line;
  - it matches the drawing (the thick solid blue line is the expected profile).
- **p. 8 (S3, Figure S5):** two quantity patches (green and purple) and the grey style legend. Clean.
- **p. 16 (first page of S4):** Table S4, with "(continued on the next page)".
- **p. 17:** "10 k€; 17.49 k€ | 10 k€; not used" and "1,000 €/MWh". The € glyph is the same `eurosym` glyph as in
  S5–S8.
- **p. 19 (S5):** Tables S5 and S6 in k€.
- **p. 22 (S7):** the setting note now reads “no credit” = re-optimized ..., with both quotes.
- **p. 26 (S8):** Table S12. Its "Where in the paper" column is narrow, so rows wrap to up to 9 lines; for example,
  D3 lists the section "Evaluation Under Operational Uncertainty" twice, as text and as "(table)". The table is
  readable, and its layout is unchanged from Sup-B.

## Not confirmed

- **Compile in the journal class.** The supplement compiles as a standalone `article` with Tectonic only. It was not
  compiled in the journal class or with pdfLaTeX / TeX Live. `pdflatex`, `lualatex` and `xelatex` are not on PATH on
  this machine, and no `manuscript_review/*.py` names `pdflatex` or `latexmk`.
- **Pages other than 1, 2, 8, 16, 17, 19, 22 and 26.** Only these were viewed. The rest were checked only through the
  compile log (no overfull or underfull boxes) and the `.aux` map.
- **The € in the figure axes, outside Quick Look.** It was checked only in macOS Quick Look renders of the figure
  PDFs and of PDF pages 2 and 17. Matplotlib embeds it as a Type 3 glyph of DejaVu Sans. It was not checked in
  another PDF viewer or in print.
- **Builder hashes in the inputs provenance.** The inputs builder's provenance does not record the sha256 of
  `gen_supplement.py`, which it imports for the balance-check helper. The builder's own sha256 is recorded. Commit
  `de57c766` pins both files.
- **Overleaf after f836bf5.** The reference list is as of f836bf5 (clone HEAD at assembly). Later Overleaf commits
  were not checked.
