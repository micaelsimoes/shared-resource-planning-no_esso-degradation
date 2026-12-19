# P5.15 S56: Appendix B.2 accounting (v2): original campaign, later solve work, Table 5 completion

Zero solves; records read only. Authority: TASKS.md "Expert decision on handback `87919bf1`" (2026-12-10),
line "Appendix B.2 accounting". The manuscript (Overleaf 9698d54, `main.tex` sha256 `17319871…`) states at
l. 2275: "The study comprised 110 evaluations in 30 runs, using 106.6 h of computing time …". The Expert
ruled that this sentence is either updated or scoped to the original campaign, with the completion work
reported separately.

- **Output:** `data/SRP1/Results/P515S56/ms_accounting_v2/ms_accounting_v2.json`, sha256 `ef57b18e…`.
- **v1 reproduction:** `ms_accounting_v2/v1_reproduction_comparison.json` (`3cecfb37…`).
- **Manifest:** `ms_accounting_v2_manifest_sha256.json` (`ae7815c3…`), which also hashes both scripts and the logs.
- **Checks:** 68/68 passed. stderr is empty for both the run and the manifest step.
- **Guard:** v1's `SolveProfileGuard(permitted=())`, `verify(0)` passed. `pickle.load`/`loads` were blocked and
  called 0 times. No production or harness module was imported.

## Blocked on Planner

None for this task. One decision belongs to the author, and the text the author needs is in "Wording" below:

1. **B.2 l. 2275: choose (i) updated totals or (ii) scoped wording.** Both forms are record-backed. The run,
   evaluation and computing-time definitions are the same in every block, so (i) is legitimate.
   - The pattern (ii) given in the task says "the planning study". That is narrower than block (a), which also
     contains the scenario-set runs, the price and degradation ladders and the no-TV runs. I therefore give (ii)
     with "The study" and list the task's form as a variant.
   - If the author picks (ii), the supplement's S7 count sentence also has to change; see Found §4.

## Changed

- New script `p515_s56_ms_accounting_v2.py` (sha256 `66c6756b…`).
  - It imports v1 (`p515_s56_ms_accounting.py`, `6f2b2d19…`, unchanged since its manifest) and calls v1's own
    functions: `family_phase_or_pilot`, `family_launcher`, `add_concurrency`, `summarize_family` and `item9_totals`.
  - It writes with `'x'` mode and refuses if the output directory exists.
- New files:
  - `ms_accounting_v2/ms_accounting_v2.json`;
  - `ms_accounting_v2/v1_reproduction_comparison.json`;
  - logs `ms_accounting_v2_{stdout,stderr}.log` and `ms_accounting_v2_manifest_{stdout,stderr}.log`;
  - the manifest.
- The run's `git_head` is `34b439f9`.
- Nothing else was changed:
  - no v1 artefact, no reported value, no manuscript file, TASKS.md, REVISION_CONTEXT.md, harness or production file;
  - `git status` shows v1's script and artefacts clean.
- Commands (attached, both streams captured):
  ```
  python -u p515_s56_ms_accounting.py --out <scratch>/acct/ms_accounting_v1_repro \
      > <scratch>/acct/ms_accounting_v1_repro_stdout.log 2> <scratch>/acct/ms_accounting_v1_repro_stderr.log
  python -u p515_s56_ms_accounting_v2.py --out data/SRP1/Results/P515S56/ms_accounting_v2 \
      --v1-repro <scratch>/acct/ms_accounting_v1_repro \
      > data/SRP1/Results/P515S56/ms_accounting_v2_stdout.log 2> data/SRP1/Results/P515S56/ms_accounting_v2_stderr.log
  python -u p515_s56_ms_accounting_v2.py --manifest data/SRP1/Results/P515S56/ms_accounting_v2 \
      > …_manifest_stdout.log 2> …_manifest_stderr.log
  ```
  `<scratch>` = `/private/tmp/claude-501/s/455958068561/scratchpad`. Two trial runs of v2 went to scratch before the
  committed run. The first failed one check: it flagged 18 test launchers. Each of them declares
  `mode: "… TEST ONLY; … zero solves; sleeper child"`, so the scan now lists them separately instead of as
  candidates. No other logic changed between the trial and the committed run.

## Found

### 1. What "110 evaluations in 30 runs, 106.6 h" counts (from v1's code and output)

- **Families in the total:** `MS_FAMILIES = EV_FAMILIES + ['sp_2x']`, set at `p515_s56_ms_accounting.py` l. 786–788.
  The families themselves are defined at l. 95–125 and summed at l. 827–834 (`item9_totals`).
- **Run:** one launch record.
  - phase path and pilot path: `<root>/launches/launch_NNN.json` (l. 262);
  - launcher path: `*_launcher.json` (l. 351).
- **Evaluation:** one evaluation record listed by those launch records.
- **Computing time = launch wall, not child-h:**
  `launch_wall_h_sum = Σ launch-record wall_s / 3600` (l. 428).
  - `child_h_sum` is a separate quantity (l. 429).
  - The manuscript number audit maps "106.6 h" to `item9_totals/launch_wall_h_sum`
    (`ms_number_audit_v1/audit_table.csv` l. 706).
- **Exit / settled:** v1 depth rule. 'exit' = depth `exit`; settled = depth `settled` or `settled_K`.
  This equals the `cycles_run == 300` split (checked).

Inside or outside the total:

| item | in the 110 / 30 / 106.6? | record and date |
|---|---|---|
| degradation ladder `degr_ladder_2x_v1` | **inside**: family `degr_ladder_2x` ∈ EV_FAMILIES (l. 107–108, 786) | 1 launch, 2 evaluations, 2.355 launch-h. Launch record `3ce46828…`, 2026-12-03 11:38:18 → 13:59:35 UTC, before the v1 run (15:35:50) and before ee5cf065 (committed 15:41:26) |
| scenario-set (SP) runs `sp2x_v1` | **inside** (`sp_2x`, l. 788): 3 runs, 3 evaluations, 56.961 launch-h | 2026-11-30 → 12-03 |
| SP smoke `sp2x_smoke_v1` | outside (computed by v1, not in MS_FAMILIES) | 1 / 1 / 0.496 h |
| step 4 main, calibration v5 | outside (computed, not in MS_FAMILIES) | 2 / 8 / 1.655 h; 2 / 2 / 3.969 h |
| discount repricing `discount_repricing_v1` | outside; **zero solves** (guard counts 0, wall 1.53 s) | `2446d5e3…`, 2026-12-03 09:57 UTC |
| static benchmark (P515S53 W116–W122) | outside; pre-S56. v1 reads only its report (item 6) | `report_v3.json`, utc 2026-09-28 |
| centralized comparisons (step 3, step 4 diag) | outside; v1 reads their results only (item 9) | 2026-11-23 |
| anything committed after ee5cf065 | outside. The only solve work since then is block (c); see §2(b) | — |

### 2. Accounting v2: three blocks, all record-sourced

Definitions (same as v1 in every block):

- runs = launch records;
- evaluations = records they list;
- launch-h = Σ launch-record `wall_s` / 3600;
- child-h = Σ `evaluation_record.wall_time_s.child_process_s` / 3600.

| block | launches (runs) | evaluations | exit / settled | launch-h (computing time) | child-h |
|---|---|---|---|---|---|
| (a) original campaign (= v1, unchanged) | **30** | **110** | 44 / 66 | **106.645** | 251.601 |
| (b) solve work after the v1 snapshot, before the T5 queue, not in (a) | **0** | **0** | 0 / 0 | **0** | 0 |
| (c) Table 5 completion runs | **2** | **4** | 0 / 4 | **4.409** | 9.035 |
| **(a)+(b)+(c)** | **32** | **114** | 44 / 70 | **111.054** | 260.636 |

**(a).**
- **Checks against v1:** all 14 v1 family summaries are equal to the committed v1 summaries (canonical JSON),
  and so are all launch-record and evaluation-record sha256 values.
- **Totals:** equal to v1 `item9_totals` bitwise (launch-h `106.6454832133982`, child-h `251.60143654141163`).
- **Concurrency:** adding the (c) children leaves every (a) concurrency value unchanged.

Per family (launches, evaluations, exit/settled, launch-h, child-h):

| family | values |
|---|---|
| pilot | 2, 7, 0/7, 4.920, 16.888 |
| 2× v2 | 10, 41, 21/20, 17.989, 72.457 |
| 2× v3 | 3, 11, 0/11, 7.423, 27.985 |
| 1× phase | 7, 26, 23/3, 6.744, 23.169 |
| 1× confirmations | 1, 5, 0/5, 2.591, 12.740 |
| ladder 1.5× | 1, 5, 0/5, 2.497, 12.172 |
| ladder 3× | 1, 5, 0/5, 2.473, 12.015 |
| no-TV | 1, 5, 0/5, 2.694, 12.563 |
| degradation ladder | 1, 2, 0/2, 2.355, 4.683 |
| SP 2× | 3, 3, 0/3, 56.961, 56.930 |

**(b) is empty.**
- **Why the degradation ladder is not here:** it ran 2026-12-03 11:38–13:59 UTC, before the v1 run, and it is
  already one of v1's ten families (§1).
- **Windows:**
  - W2 = first (a) child start (2026-11-24 09:32:56) → v1 snapshot (2026-12-03 15:35:50);
  - W1 = v1 snapshot → T5 queue start (2026-12-09 18:54:16).
- **The searches** (scope recorded in `blocks.b.searches`):
  - **Evaluation records:** every `evaluation_record.json` under `data/` on disk, 27,767 files.
    - Classes: (a) 110, (c) 4, v1-outside 11, stub 4,371, no child process 22,935, child process before W2 334,
      child process but no `launch.json` 2.
    - The 2 records with a child process but no `launch.json` are `P515S44/harness_checks_r3/c8_fake_refs/*`,
      first committed 2026-09-19 (`8f2b2736`).
    - Records with a child process starting in W2 or W1 outside the known families: **0**.
    - W1 records without a child process: 11, all in `t5fill_tests_v1`. They are stub fixtures; that test run is
      guard-verified as zero solves.
  - **Launch records:** 8,113 `launches/launch_NNN.json` and 55 `*_launcher.json`.
    - 6,716 launch records in W2/W1 are outside the known families. All are under test roots, and **none lists a
      real child process**.
    - Launchers in the window outside the known families: 0, apart from 18 that declare themselves `TEST ONLY`
      sleeper-child tests (the SIGTERM/SIGHUP tests, 4.5–31 s each).
  - **P56A working directories:** 425 with "s56" in the name; 121 of them are not referenced by any evaluation
    record. None has a file newer than the v1 snapshot. The 8 that contain files all have their newest file
    on 2026-11-23, before W2 (`s56cpl_gf_smoke_r2`, `s56s4calib_v3`, `s56s4main_v1_main_b`, `s56diag_{A,B}_run`).
    The other 113 contain no files, including `p515s56calib_*_20261126T22*`.
  - **Git:** records added to `data/` by `ee5cf065..HEAD`: 6, all in commit `f692e325`, all in the (c) roots.
  - **Filesystem mtime after the v1 snapshot** (a cross-check, not a record): 253 record or IPOPT-log files. All
    are under `t5fill_1x_v1`, `t5fill_2x_v1`, `t5fill_tests_v1` or the four `P56A/…s56t5fill…_run` directories.

**(c) Table 5 completion.**

| launch | root | launch record (sha256) | started → finished (UTC) | wall_s | queue-log bracket | evaluations (child h, concurrency max) |
|---|---|---|---|---|---|---|
| A | `t5fill_1x_v1` | `launches/launch_001.json` (`7f330cfc…`) | 12-09 18:54:20.81 → 21:15:12.42 | 8,451.61 (2.348 h) | 18:54:16Z → 21:15:13Z, 8,457 s, exit 0 | n5 p1_e4 2.346 (3); n5 p1.25_e4 2.325 (3); n9 p1_e4 2.305 (3), all at old 1.0 = half the reference prices |
| B | `t5fill_2x_v1` | `launches/launch_001.json` (`f7b5e43a…`) | 12-09 21:15:13.56 → 23:18:53.90 | 7,420.34 (2.061 h) | 21:15:13Z → 23:18:54Z, 7,421 s, exit 0 | n9 p1_e4 2.059 (1), old 2.0 = reference prices |

- **Records and sources:**
  - Evaluation records: A `6991e3d8…`, `45eddace…`, `433d337d…`; B `e7188d34…`. All have `cycles_run` 300 and
    depth `settled`.
  - Queue log: `s56_overnight_queue_logs/t5fill_queue_20261209T185416Z_57731.log` (`3d833e15…`). It reads
    "queue complete: 2/2 steps done", and its queue span is 4.411 h.
- **Cross-checks** (all held):
  - each launch record's window lies inside its queue-log bracket;
  - launch-h equals `phase_results.json` `hours.cumulative_h` for each root (`0b26e5be…`, `95ca485c…`);
  - launch-h equals `t5fill_eval.json` `resources.per_launch.{A,B}` (`1e2f8efc…`);
  - the launch record and every evaluation record equal the launch-time manifests
    `launch_001_manifest_sha256.json` (A `b1e65a08…`, B `c154bc86…`).
- **x0 comparators are not in (c).** They were served from the existing records (phase1x_ev_v1 launch 7;
  pilot x0_i1) and were not run again. The launch records list 3 and 1 evaluations.

### 3. v1 reproduces (prediction: yes; outcome: yes)

- **What was run:** v1 was regenerated into scratch from the unchanged script (sha256 equal to the v1 manifest).
- **Result:**
  - The regenerated `ms_accounting.json` (`c7d0fafa…`) differs from the committed v1 (`57615279…`, equal to the v1
    manifest) in exactly 3 paths: `git_head`, `started_utc` and `finished_utc`.
  - All other values are identical, including the hardware read and the 31/31 checks.
  - stdout is byte-identical to the committed `ms_accounting_v1_stdout.log` (`f892c5a9…`); stderr is empty.
- **Where the record is:** the comparison, with every difference listed, is committed as
  `v1_reproduction_comparison.json`. The scratch copy itself is not committed; v1 is deterministic and can be
  regenerated by the same command.

### 4. Wording for B.2 (manuscript terminology; the hardware sentence is unchanged)

**(i) Updated totals** (definitions are consistent across the blocks):

> The study comprised 114 evaluations in 32 runs, using 111.1~h of computing time on a Mac Studio with an Apple M2~Max processor (12 cores, 32~GB).

**(ii) Scoped:**

> The study comprised 110 evaluations in 30 runs, using 106.6~h of computing time on a Mac Studio with an Apple M2~Max processor (12 cores, 32~GB); the later completion of Table~\ref{tab:res_value_ladder} added four evaluations to 300 cycles in two runs (4.4~h).

- **The task's variant:** it begins "The planning study comprised …". Block (a) contains more than the planning
  search (the SP runs, the ladders, no-TV and the degradation ladder), so "The study" is the accurate scope.
- **No (b) clause:** block (b) is empty, so (ii) needs none.
- Table 5 is `tab:res_value_ladder`, the fifth `table` float in `main.tex` at 9698d54.

**Other passages at 9698d54 and in the supplement.** Searched: every `.tex` file and the README in the Overleaf tree
at 9698d54, for "110", "30 runs", "106.6", "evaluations", "computing time" and "runs"; and the repository's
tracked files, excluding `manuscript/`.

- `main.tex` l. 2275 is the only main-text quotation of the counts. Overleaf's `clean.tex` l. 2240 and
  `marked.tex` l. 4030 carry the same sentence, as copies.
- `main.tex` l. 2276 ("Up to five expected-profile evaluations ran in parallel, each requiring 2.0--2.7~h to 300
  cycles") stays true with (c) included: (c) child walls are 2.059–2.346 h, at concurrency 3 and 1.
- `main.tex` l. 2175 contains "110--124~kW". It is unrelated.
- **Supplement v7 `manuscript_review/supplement_v7/s7.tex` l. 5** says "63 expected-profile evaluations and the three
  evaluations under the full scenario set … Together with the 44 stopping-rule (exit) evaluations … make up the 110
  evaluations of the study."
  - Supplement v8 item (4) adds the T5 evaluations to S7, so this sentence will need either 67 + 3 + 44 = 114
    or a scoping clause matching the choice made for B.2.
  - Supplement v6 `s7.tex` and the v6 build parts carry the same sentence; they are superseded builds.

## Not confirmed

- **(b) = 0 is scoped, not absolute.** It rests on the searches listed in §2:
  - evaluation records, launch records and launchers on disk under `data/`;
  - P56A working-directory names;
  - git additions `ee5cf065..HEAD` under `data/`;
  - filesystem mtimes under `data/`.

  What these searches do not cover:
  - **Outside `data/`:** solve work that wrote nothing under `data/`, or wrote outside it, is not covered.
    No branch other than the current one was searched.
  - **mtimes:** these are filesystem times, used only as a cross-check.
- **Solve work inside W2 that v1 does not count** has not been quantified. Examples:
  - SP smoke, step 4 main and calibration v5: v1 lists these as outside its total.
  - Short checks without evaluation records.

  This is a property of v1's scope, which the manuscript sentence inherits. It is not new work. The
  calibration prechecks of 11-27 and 11-29 in `s56_overnight_queue_logs/` are guard-verified zero-solve checks.
- **The four `P56A/…s56t5fill…_run` directories are not committed.** Their size is recorded in `t5fill_eval.json`
  `resources`. No (c) number depends on them.

## Files committed

- `p515_s56_ms_accounting_v2.py`
- `data/SRP1/Results/P515S56/ms_accounting_v2/ms_accounting_v2.json`
- `data/SRP1/Results/P515S56/ms_accounting_v2/v1_reproduction_comparison.json`
- `data/SRP1/Results/P515S56/ms_accounting_v2_manifest_sha256.json`
- logs: `ms_accounting_v2_stdout.log`, `ms_accounting_v2_stderr.log`, `ms_accounting_v2_manifest_stdout.log`,
  `ms_accounting_v2_manifest_stderr.log`
- `P5_15_S56_B2_ACCOUNTING_REPORT.md`
