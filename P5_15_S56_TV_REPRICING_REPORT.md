# P5.15 S56 step 6c: terminal-value repricing of every evaluated plan (Worker report, 2026-11-26)

Authority: `TASKS.md` step 6c ("TV repricing, zero-solve"); the author's order of 2026-11-26 on report (ii); plan
v4.1 §3a items 1, 3 and 4(a). Prepared by the Worker. Recommendations, if any, are the Planner's.

**Objective convention (every € figure and every table):** F = I(x) + gross_operational_cost − TV credit, in € of total
discounted planning cost (oracle mapping v2; gross is settlement-excluded). Only the TV credit changes between
conventions. I(x), gross and the realized dispatch and SoH path are those of the recorded evaluation: fixed dispatch,
no re-optimisation.
- dF_exit = F_exit(x) − F_exit(x0); dF_set = F_set(x) − F_set(reference), at the same price level and depth. The
  reference is named in each table.
- **The classification rules and e are the phases' own.** Settled: |dF| ≥ R = 10,000 € plus V_pair, A and the gates.
  Exit: worse if dF ≥ R + e, confirm-candidate if dF ≤ −R + e. The bars, e, S, PR, G and A are the recorded ones.

**Solve claim.** Zero solves. `SolveProfileGuard(permitted=())` was installed before any repository import and verified
at 0. `pickle.load`/`loads` were blocked and called 0 times. The four phase roots were listed (path, size, mtime) before
and after the run and are unchanged. The run imported its code from a clean `git archive` export of HEAD `0b725f3f`
plus this script; another Worker was editing the checkout's `p515_s56_search_driver.py` at the time. Every imported
module equals its HEAD blob, checked at the start and at the end.

## Blocked on Planner

1. **Late-cohort check (§3a.3): stopped before choosing a definition.**
   - **The records do not define "last-block operating margin" without a judgement.**
     - I searched `S56_PLAN_v4.md`, `S56_PLAN_v4_1.md`, `PLANNER_BRIEF_2026-09-13.md`, every `P5_15_S56_*.md` and
       `manuscript_review/INDEPENDENT_ASSESSMENT_S56_2026-11-23.md`.
     - The only text is the Expert's: "compare each late cohort's credit with the value its last-block operating margin
       would give over its remaining life. If the credit exceeds that value, the plan is carried by salvage and not by
       operation."
   - **Done:** the credit side. Every late cohort's credit under each convention is in the output (66 cohort-readings;
     §Found 6).
   - **Candidate definitions.** Each uses only the records named.
     - **M1, the plan difference on the last block.** Per block, `component_levels_terminal.json` holds the weighted
       cost components of every evaluation (TSO and DSO blocks, 85/85 evaluations). The margin is the sum over the
       four 2035 days of [weighted gross(x0) − weighted gross(x)], at the same price level and depth. Judgements
       needed:
       - attribution in multi-cohort plans: single-cohort plans only, or pairs that differ by one cohort (for example
         unit + cohort against the unit, in the 2× candidate-2 poll);
       - annualising the block weight, which mixes years × days × discount;
       - discounting beyond 2040 (5 y for a 2030 cohort, 10 y for a 2035 cohort) and fade beyond T (none, or scaling
         by h);
       - ADMM resolution: a block-level difference has no per-block bar of its own. The per-block allowance is
         187.56–228.64 € (plan v4.1 §3).
     - **M2, market-price arbitrage of the cohort's own dispatch.** This is Σ w_b π̄_t (p_dch − p_ch) over the 2035
       block. Per-cohort hourly dispatch at the terminal exists only in the ESSO pickles (blocked here) and in
       `esso_capture/` (hash-only, uncommitted). `ess_entry_stride_baseline.jsonl` is per node, not per cohort.
       Judgements needed: which price (the TSO expected π̄ or the nodal price), losses and Q.
     - **M3, the shadow-price margin.** This is Σ λ_ESS × p, from the ESS consensus multipliers in
       `s56_pricing_terminal.json`. That file exists for settled runs only (41 of 85), and its values are per node,
       not per cohort.
   - **Needed:** the Planner's choice of definition, or a ruling that the check is posed differently.
2. **§3a.2's convention is a fifth one. It is not any of (i)–(iv).**
   - §3a.2 names "remaining life only **plus** the converter residual", that is (iii) + converter. Here it is labelled
     (v) and priced at fixed dispatch for information only.
   - **Observation (analytical, not tested by a solve).** Both terms of (v) are independent of SoH:
     - the remaining-life credit is base × rlf × E, with E the Param `es_e_investment_fixed`;
     - the converter residual is disc_T E_m[c^S] rlf P.
   - So with (v) in the ESSO objective, κ × credit is a constant. The re-optimised dispatch under (v) would then be the
     dispatch of the no-TV re-optimisation (§3a.4(b)), and F would differ by a plan constant only.
   - If the Planner or the Expert accepts this, §3a.2 and §3a.4(b) need the same runs: one settled launch, not two
     (Found 8).
   - If not, putting (v) in the objective changes `_build_salvage_credit_objective_expression`. That is a production
     and formulation change and goes to the Expert.
3. **Several conventions change a ranking or class decision in both phases.** Found 2–4 give the evidence. Whether
   any of it is acted on is the Planner's call; no run was launched.
   - **At 2×,** under (ii), (iii), (iv) and (v), the second candidate pick changes from the unit to
     n9_y2035_p0.25_e1. The re-run phase then needs a settled evaluation that was never run.
   - **At 2×,** under (iv) and (v), the final plan's own terminal poll gains a determinate improver,
     **n5_y2030_p1.25_e4** (dF_set −10,347 € and −12,033 €). So the final plan n5_y2030_p1_e4 is not stable under those
     conventions at fixed dispatch.
   - **At 1×,** under (ii) to (v), 1 to 13 screen or ladder rows become confirm-candidates against x0. A settled
     confirmation would be needed that was never run. "x0 final at 1×" is therefore not established under those
     conventions.
   - **No-TV** leaves both final plans unchanged.

## Changed

| item | content |
|---|---|
| (this commit) | `p515_s56_tv_repricing.py` (new, read-only, zero-solve, sha256 `e485e8d8a56b…`); its output `data/SRP1/Results/P515S56/tv_repricing_v1/`: `tv_repricing.json` (`e9309dd2bde2…`, **44/44 checks**), `inputs_sha256.json` (`bd665bd05cd0…`: the hash inventory of the 667 input records read; all 667 are tracked and equal to their HEAD blob), `stdout.log` (`a9ee18ff24d4…`), `stderr.log` (empty); this report |

- No production code, harness, driver, spec, phase root or `TASKS.md` entry was changed.
- Configuration read:
  - 2×: spec v3 `600bbceb`; its records are the pilot cache + the v2 cache + the v3 launches (58 records).
  - 1×: spec `feb487b7` (26 records).
  - Common: R = 10,000 €, e_EV = 17,494.05 €.
  - TV inputs: `SRP1_ESS_Params.json` `39106f93`, `SRP1_ESS.xlsx` `e17bd588`, EV case `45e8e700`, step 0 record
    `fdb12d38`.
- Launch (attached, both streams captured):
  - first, `git archive HEAD | tar -x -C $EX`;
  - then `python -u $EX/p515_s56_tv_repricing.py --data-root <checkout> --out data/SRP1/Results/P515S56/tv_repricing_v1`.
  - Wall: 24 s (22:20:58–22:21:22 UTC).

## Found

### 1. Reproduction gate: PASS (the stop condition was not met)

The tolerance is the adopted identity tolerance, max(64 u Σ|per-cohort credit terms|, 1e-6 €).

| gate | what is compared | n | max \|recomputed − recorded\| € | tolerance € | result |
|---|---|---|---|---|---|
| G1 | production's formula on each run's terminal cells (`ageing_trajectory_terminal`: e_rated, e_available) against `s56_cost_breakdown.terminal_value_credit_eur` and against each node's `salvage_value`; breakdown = last per-cycle row, bitwise | 85 evaluations | 5.3e-35 | 1e-6 | pass 85/85 |
| G2 | the route used for repricing: `soh_floor_sidecar_baseline.jsonl` SoH at the read cycle against the per-cycle `terminal_salvage_value` | 126 read points | 8.0e-11 | 1e-6 | pass 126/126 |

- **The TV coefficients equal step 0 bitwise.** They are computed with production's readers
  (`_read_shared_energy_storage_data_from_file`, `SharedEnergyStorageParameters.read_parameters_from_file`) and
  production's helpers.
  - disc_T = 0.7430147, f = 1, floor 0.
  - **2025:** rlf 0. Every convention, and the converter, gives 0.
  - **2030:** rlf 1/3; base 154,694.72 €/MWh; product unit 51,564.91 €/MWh per unit h; converter 52,060.42 €/MVA
    (13,015.11 € per 0.25 MVA).
  - **2035:** rlf 2/3; base 143,184.98 €/MWh; unit 95,456.65 €/MWh; converter 96,373.94 €/MVA (24,093.49 € per 0.25 MVA).
- **Convention (i) reproduces F bitwise** on every record. The phase state machine re-run under (i) and the recorded-path
  re-classification reproduce every recorded decision and every recorded dF, bitwise (checks C).

### 2. Ranking and class changes, per convention (the summary table)

- "Re-run" is `P.phase_step` from the initial state on the re-priced records.
  - It either ends `phase_complete` or departs, meaning it requests an evaluation that does not exist.
  - The baseline re-run on the recorded summaries reproduces `phase_results.json`'s decisions element by element
    (both phases).
- "Recorded path" re-classifies every comparison the recorded run made.
- The pricings are:
  - (i) product (recorded);
  - (ii) min(rlf, h);
  - (iii) remaining life;
  - (iv) product + converter;
  - (v) remaining life + converter (§3a.2's convention, **information only**);
  - no-TV (§3a.4(a)).

| phase | pricing | re-run | changes on the recorded path |
|---|---|---|---|
| 2× | (i) | phase_complete, final n5_y2030_p1_e4 | none |
| 2× | (ii) | **departs at candidate confirmation**: needs n9_y2035_p0.25_e1 settled | n?_y2035_p0.25_e0.5 rows (3): unresolved → confirm-candidate; **candidate 2: n7_y2025_p0.25_e1 → n9_y2035_p0.25_e1**; candidate-2 poll: 5 unresolved → improver, 3 worse → unresolved; final poll: no class change (n5_y2030_p1.25_e4 +6,040, unresolved) |
| 2× | (iii) | departs, same point | as (ii); final poll unchanged (p1.25_e4 +982) |
| 2× | (iv) | departs, same point | as (ii) for the table and candidate 2; **final poll: n5_y2030_p1.25_e4 unresolved → improver (−10,347)**; 2 redistributions worse → unresolved; candidate-2 poll: 8 entries → improver |
| 2× | (v) info | departs, same point | as (iv); **n5_y2030_p1.25_e4 → improver (−12,033)**; 3 redistributions worse → unresolved |
| 2× | no-TV | phase_complete, **final n5_y2030_p1_e4 unchanged** | 6 rows of 2035 cohorts → worse (3 confirm-candidate, 3 unresolved); candidate-2 poll: 2 improvers → unresolved, 3 unresolved → worse; pool order: x0 above pilot_staged |
| 1× | (i) | phase_complete, final x0 | none |
| 1× | (ii) | **departs at the ladder**: best duration 2 h → 4 h; needs n5/n9_y2030_p0.5_e2 and n5/n9_y2030_p1_e4 at exit | 7 row classes change; **3 confirm-candidates** (n5_y2030_p0.25_e1, n9_y2030_p0.25_e1, n9_y2030_p0.25_e0.5) needing a settled confirmation never run; candidate pick [] → [n5_y2030_p0.25_e1] |
| 1× | (iii) | departs at the ladder (as (ii)) | 12 row classes change; **7 confirm-candidates**; efficiency branch exit_then_confirm → **settled_direct** |
| 1× | (iv) | **departs at candidate confirmation**: needs n9_y2030_p0.25_e0.5 settled | 9 row classes change (8 worse → unresolved); **1 confirm-candidate** (n9_y2030_p0.25_e0.5, dF_exit +14,340 against −R + e = +15,243) |
| 1× | (v) info | departs at the ladder | 14 row classes change; **13 confirm-candidates**; branch → settled_direct; picks [n5_y2030_p0.25_e1, n9_y2035_p0.25_e1] |
| 1× | no-TV | phase_complete, **final x0 unchanged** | the 2 unresolved rows n5/n7_y2030_p0.25_e0.5 → worse (1 unresolved remains: n9_y2030_p0.25_e0.5, +33,685) |

- **Not changed under any pricing:**
  - at 2×, candidate 1 = n5_y2030_p1_e4; its confirmation is accepted (offset 2,912–3,875 € ≤ e 17,494 €); the start
    pool's choice is n5_y2030_p1_e4;
  - at 1×, the pool's choice is x0 (order x0 < unit < staged).
- **The 1× ladder rule reads screen F_exit.** Under (ii), (iii) and (v) it picks the 4 h duration, whose four 1×
  ladder plans were never evaluated at 1×.

### 3. 2×: the selected plan against x0, its neighbours and the indistinguishable plans (settled, K = 300)

- **References:** x0 settled = pilot x0_i1 (`142a0289`), F_set 812,007,610.45 € under every pricing, because x0 has no
  TV. The final plan's settled record is `241b04a8` (n5_y2030_p1_e4, I(x) 944,672.09 €).
- The first two rows of numbers are F_set and dF_set against x0. The rows after them are the search's terminal poll
  of n5_y2030_p1_e4, dF_set = F_set(x) − F_set(n5_y2030_p1_e4), with the class in brackets: i = improver,
  u = unresolved, w = worse.

| | (i) | (ii) | (iii) | (iv) | (v) info | no-TV |
|---|---|---|---|---|---|---|
| F_set n5_y2030_p1_e4 € | 811,825,206.34 | 811,723,063.36 | 811,670,018.20 | 811,773,145.92 | 811,617,957.78 | 811,876,277.83 |
| dF_set vs x0 € | −182,404.1 | −284,547.1 | −337,592.2 | −234,464.5 | −389,652.7 | −131,332.6 |
| n5_y2030_p1.25_e4 (zP+1) | +2,668 (u) | +6,040 (u) | +982 (u) | **−10,347 (i)** | **−12,033 (i)** | +982 (u) |
| n5_y2030_p1_e3.5 (zE−1) | +24,047 (w) | +38,581 (w) | +42,562 (w) | +24,047 (w) | +42,562 (w) | +16,780 (w) |
| n5_y2030_p0.75_e3 | +45,845 (w) | +71,666 (w) | +84,500 (w) | +58,861 (w) | +97,515 (w) | +32,935 (w) |
| n5_y2035_p1_e4 (shift) | +169,397 (w) | +157,168 (w) | +171,504 (w) | +125,084 (w) | +127,190 (w) | +347,071 (w) |
| p1_e3.5 + n9_y2030_p0.25_e0.5 | +12,972 (w) | +17,640 (w) | +10,638 (w) | **−43 (u)** | **−2,377 (u)** | +10,638 (w) |
| p1_e3.5 + n7_y2030_p0.25_e0.5 | +17,990 (w) | +22,714 (w) | +15,627 (w) | **+4,975 (u)** | **+2,612 (u)** | +15,627 (w) |
| p1_e3.5 + n9_y2035_p0.25_e0.5 | +34,960 (w) | +35,823 (w) | +33,127 (w) | +10,867 (w) | **+9,034 (u)** | +55,073 (w) |
| p1_e3.5 + n7_y2035_p0.25_e0.5 | +37,015 (w) | +37,956 (w) | +35,109 (w) | +12,922 (w) | +11,016 (w) | +57,055 (w) |
| p1_e3.5 + n5_y2035_p0.25_e0.5 | +51,578 (w) | +50,465 (w) | +51,289 (w) | +27,485 (w) | +27,196 (w) | +73,235 (w) |
| x0 (remove) | +182,404 (w) | +284,547 (w) | +337,592 (w) | +234,464 (w) | +389,653 (w) | +131,333 (w) |
| exit-only n9_y2030_p1_e4 (exit vs exit) | +9,940 (u) | +9,827 (u) | +9,997 (u) | +9,940 (u) | +9,997 (u) | +9,997 (u) |

- **What moves n5_y2030_p1.25_e4 under (iv) and (v)** is the converter credit on its extra 0.25 MVA in 2030:
  13,015 €. Its V_pair against the final plan is 1,386 €, so the move is determinate once |dF| ≥ R.
- I(x) of n5_y2030_p1.25_e4 is 992,268 € against B = 1,000,000 €.
- **Within R of the final plan:**
  - (i), (ii), (iii) and no-TV: {n5_y2030_p1.25_e4, settled; n9_y2030_p1_e4, exit only};
  - (iv): {p1_e3.5 + n7_y2030_p0.25_e0.5, p1_e3.5 + n9_y2030_p0.25_e0.5, n9_y2030_p1_e4};
  - (v): the same set plus p1_e3.5 + n9_y2035_p0.25_e0.5.

### 4. 1×: x0 against the screen, the ladder and the pool

dF_exit = F_exit(x) − F_exit(x0 exit run `9a4396f6`, 665,232,237.97 € under every pricing). e is per row, as recorded.
The class letters are c = confirm-candidate, u = unresolved, w = worse.

| plan | e € | (i) | (ii) | (iii) | (iv) | (v) info | no-TV |
|---|---|---|---|---|---|---|---|
| n5_y2030_p0.25_e1 | 25,412 | +35,935 w | +8,446 **c** | −1,885 **c** | +22,920 u | −14,900 **c** | +49,680 w |
| n5_y2030_p0.25_e0.5 | 23,483 | +29,685 u | +17,032 u | +10,229 **c** | +16,670 u | −2,786 **c** | +36,012 w |
| n5_y2035_p0.25_e1 | 24,923 | +56,615 w | +26,839 u | +20,709 u | +32,521 u | −3,384 **c** | +116,166 w |
| n5_y2035_p0.25_e0.5 | 19,571 | +50,611 w | +36,234 w | +31,636 w | +26,517 u | +7,543 **c** | +79,364 w |
| n7_y2030_p0.25_e1 | 23,124 | +48,803 w | +21,322 u | +10,978 **c** | +35,788 w | −2,037 **c** | +62,543 w |
| n7_y2030_p0.25_e0.5 | 23,370 | +32,128 u | +19,458 u | +12,680 **c** | +19,113 u | −335 **c** | +38,463 w |
| n7_y2035_p0.25_e1 | 18,689 | +68,845 w | +39,072 w | +32,936 w | +44,752 w | +8,842 u | +128,393 w |
| n7_y2035_p0.25_e0.5 | 21,428 | +46,921 w | +32,545 w | +27,945 u | +22,828 u | +3,852 **c** | +75,674 w |
| n9_y2030_p0.25_e1 | 26,068 | +43,144 w | +15,692 **c** | +5,304 **c** | +30,128 u | −7,711 **c** | +56,869 w |
| n9_y2030_p0.25_e0.5 | 25,243 | +27,355 u | +14,695 **c** | +7,903 **c** | +14,340 **c** | −5,112 **c** | +33,685 u |
| n9_y2035_p0.25_e1 | 17,494 | +63,224 w | +33,465 w | +27,287 u | +39,131 w | +3,193 **c** | +122,743 w |
| n9_y2035_p0.25_e0.5 | 26,987 | +55,696 w | +41,319 w | +36,720 u | +31,602 u | +12,627 **c** | +84,449 w |
| n9_y2030_p0.5_e1 (ladder) | 33,682 | +66,021 w | +39,741 u | +27,596 u | +39,990 u | +1,565 **c** | +79,161 w |
| n5_y2030_p0.5_e1 (ladder) | 40,730 | +63,434 w | +37,181 u | +24,996 **c** | +37,404 u | −1,034 **c** | +76,561 w |
| n9_y2030_p1_e2 (ladder) | 21,415 | +193,186 w | +140,473 w | +116,413 w | +141,125 w | +64,352 w | +219,542 w |
| n5_y2030_p1_e2 (ladder) | 21,143 | +205,126 w | +152,681 w | +128,219 w | +153,066 w | +76,158 w | +231,349 w |

- The 6 rows of 2025 cohorts are not shown. Their credit is 0 under every pricing, so they are unchanged: +51,779 to
  +58,320 €, worse.
- **Pool, settled F_set** (x0 `cad9c4b0` 665,242,478.81 €, unit `353293e6` 665,321,216.59 €; both unchanged under every
  pricing, because neither has credit):
  - pilot_staged is 665,499,465.61 € under (i), 665,447,625.80 € under (ii), 665,421,874.12 € under (iii),
    665,436,326.81 € under (iv), 665,358,735.32 € under (v) and 665,546,949.80 € under no-TV;
  - the order x0 < unit < staged holds under every pricing.
- **Within R of x0:**
  - none under (i), (iv) and no-TV;
  - (ii): n5_y2030_p0.25_e1, exit only, +8,446;
  - (iii): n5_y2030_p0.25_e1 −1,885, n9_y2030_p0.25_e1 +5,304, n9_y2030_p0.25_e0.5 +7,903;
  - (v): 12 rows.
- **The nearest settled plan is the unit at +78,738 € under every pricing.**

### 5. No-TV level (a) (§3a.4(a), fixed dispatch)

F_noTV = I(x) + gross at the read cycle.

- **2×:**
  - the final plan is unchanged: dF_set −131,332.6 € against x0;
  - the 2035-cohort screen rows become worse (+37 to +56 k€ at exit);
  - candidate 1 is still accepted;
  - the final poll is unchanged in class: n5_y2030_p1.25_e4 +982 €, unresolved; the other 9 are worse.
- **1×:** x0 stays final. 21 of 22 rows are worse. The one unresolved row is n9_y2030_p0.25_e0.5 at +33,685 €.
- **The per-evaluation no-TV values** are in `tv_repricing.json` → `per_evaluation_table[*].F.no_tv` and `dF_vs_x0.no_tv`.
  There are 85 evaluations, each at its own depth and read cycle, with its eval key and candidate key.

### 6. Late cohorts: credit side (§3a.3; the margin side is not computed, see Blocked 1)

There are 66 cohort-readings: 2030 and 2035 cohorts, each at its evaluation's own read point. Credits are per MWh of
installed E (converter per MVA).

| price level, year, depth | n | SoH_T | h | (i) €/MWh | (ii) = min | (iii) €/MWh | converter €/MVA |
|---|---|---|---|---|---|---|---|
| 2×, 2030, settled / exit | 20 / 10 | 0.757–0.775 | 0.189–0.249 | 9,763–12,862 | h binds (= (i)/rlf = 3 × (i)) | 51,565 | 52,060 |
| 2×, 2035, settled / exit | 11 / 6 | 0.872–0.880 | 0.573–0.599 | 54,692–57,186 | h binds (= 1.5 × (i)) | 95,457 | 96,374 |
| 1×, 2030, settled / exit | 2 / 10 | 0.771–0.780 | 0.236–0.267 | 12,173–13,745 | h binds | 51,565 | 52,060 |
| 1×, 2035, settled / exit | 1 / 6 | 0.881–0.887 | 0.602–0.624 | 57,505–59,551 | h binds | 95,457 | 96,374 |

- **In (ii) the SoH headroom binds** on all 66 readings: h < rlf throughout.
- The per-cohort rows are in `tv_repricing.json` → `late_cohort_check.late_cohort_credits`. Each carries its node, year,
  P, E, rlf, SoH_T, h, the converter residual and the credit under every pricing, with the plan label and eval key.

### 7. Recorded predictions

This task recorded no prediction. The only stop condition was the reproduction gate, and it held.

### 8. Not-authorized follow-ups, with PROJECTED hours

**Measured launch walls** (`phase_results.json` hours, 2× v2 + v3 and 1×):

| launch type | range (h) | n |
|---|---|---|
| settled, 2× | 2.01–2.72 | 8 |
| settled, 1× | 2.48 | 1 |
| exit, 2× | 0.97–1.39 | 5 |
| exit, 1× | 0.55–0.78 | 6 |

One launch is a block of up to 5 evaluations.

| follow-up | plans | PROJECTED machine time | build needed |
|---|---|---|---|
| §3a.2 re-optimisation under (v), remaining life + converter (a fifth convention, not (i)–(iv)) | the 2× selected n5_y2030_p1_e4. x0 has no cohort, so its F is unchanged under any convention and its record is reused. Optional additions: n5_y2030_p1.25_e4, the (iv)/(v) improver; n9_y2030_p1_e4. At 1× the selected plan is x0: 0 h | **1 settled launch: 2.0–2.7 h** | if the equivalence (Blocked 2) holds: a confirmation spec with `s56_terminal_value_in_objective` false (an existing harness key), then (v) priced post hoc by this script's formula. Otherwise a production/formulation change (Expert) |
| §3a.4(b) no-TV re-optimisation | the same plans | **0 h extra if the equivalence holds** (the same runs); otherwise 1 more settled launch: 2.0–2.7 h | the same spec |
| both, without the equivalence | | **4.0–5.4 h** | |
| resolving the departures (not asked; scale only) | 2×: n9_y2035_p0.25_e1 settled, then its complete poll; 1×: settled confirmations of the new confirm-candidates (1 under (iv), up to 13 under (v)), and the 4 h ladder at exit | first launch 2.0–2.7 h (settled) / 0.55–1.39 h (exit); the polls that follow are not projected (\|N\| not computed) | per convention, a spec |

## Not confirmed

- **What happens after a departure.**
  - The re-run stops at the first evaluation that does not exist. The candidate-2 poll, the start pool and the search
    under (ii)–(v) at 2×, and the ladder, confirmations and search under (ii)–(v) at 1×, are therefore not decided.
  - The recorded-path re-classification shows only how the recorded comparisons would be classed.
- **The bars, and hence e, are kept as recorded,** as instructed. A bar is the largest |F(k) − F(k−1)| over the window,
  so it would also move by the per-cycle change in each convention's credit. That change is not computed. S (the
  settled range over the last W cycles) is likewise kept.
- **The equivalence of §3a.2 and §3a.4(b) dispatch** (Blocked 2) follows from reading
  `_build_salvage_credit_objective_expression`: under (iii) the credit has no SoH variable. It was not tested by a solve.
- **The late-cohort margin** is not computed (Blocked 1). The candidate definitions were checked only for the existence
  of the named files and fields:
  - `component_levels_terminal.json` in 85/85 evaluations;
  - `s56_pricing_terminal.json` in 41/85;
  - `ess_entry_stride_baseline.jsonl` per node.
- **The pilot replicates** x0_i2/i3 and unit_i2/i3 enter no phase decision. They are repriced in the per-evaluation table
  only, with dF taken against x0_i1.
- **The 2× phase was replayed with the HEAD driver** (`566ab7c9`, the 1× build). The 2× spec froze `3371b9c2`. Every
  other frozen code file is unchanged. The replay reproduced `phase_results.json` and every record exactly, which is the
  evidence that the driver change does not affect these records.
