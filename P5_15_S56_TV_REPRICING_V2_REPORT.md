# P5.15 S56 step 6c, v2: terminal-value repricing with the Advisor's classification (Worker report, 2026-11-26)

Authority: `TASKS.md` step 6c, continued; the Planner's rulings R-a to R-e on `P5_15_S56_TV_REPRICING_REPORT.md` (v1,
`a898e759`), from the Advisor review. Prepared by the Worker. Recommendations, if any, are the Planner's.

**Objective convention (every € figure and every table):** F = I(x) + gross_operational_cost − TV credit, € of total
discounted planning cost (oracle mapping v2; gross is settlement-excluded). "Fixed" values are v1's fixed-dispatch
repricing: I(x), gross and the SoH path of the recorded (i) evaluation, only the credit changed. F_c* is the optimum of
I + gross − TV_c over the same feasible set; the recorded (i) run is taken as F_i* (local-solution caveat on every
bound). dF_exit = F_exit(x) − F_exit(reference), dF_set = F_set(x) − F_set(reference), same price level and depth; the
reference is named in every table. Plan labels are the lattice labels (`n<node>_y<year>_p<MVA>_e<MWh>`, `__` joins
cohorts).

**Labels (ruling R-a).** E = exact (both sides points: (i), (iv), or no late cohort on either side); O = one-sided (one
side carries a late cohort: re-optimised dF in [dF − TV_i(x), dF] against x0); I = indicative (both sides late: plan
against plan, [dF − TV_i(x), dF + TV_i(x′)]; not interpretable near a threshold). The class is evaluated at both ends
with the phase's own rule; "robust" = the same class at both ends. Class letters: c confirm-candidate, u unresolved,
w worse, i improver.

**Solve claim.** Zero solves. v1's `SolveProfileGuard(permitted=())` is installed by importing v1 before any other
repository import; verified at 0 (counts 0/0/0/0). `pickle.load`/`loads` blocked, 0 calls. The four phase roots and
`tv_repricing_v1/` were listed (path, size, mtime) before and after: unchanged. Code ran from a clean `git archive` of
HEAD `00751859` plus this script; every imported module equals its HEAD blob (start and end). Another Worker's edits to
the checkout's `p515_s56_search_driver.py` were not touched.

## Blocked on Planner

Nothing blocks: every check passed (60/60), the R-d gate passed on 46/46 pairs, no stop condition was met. Decisions
I made inside the rulings, for the Planner to confirm or overrule (each is recorded in the output):

1. **(ii) lower bound: my derivation, not in the ruling.** R-a gives only the upper bound for (ii) against x0, and its
   plan-against-plan interval [dF − TV_i(x), dF + TV_i(x′)] is not proven for (ii) (its wear price differs from (i)).
   I used F_ii*(x) ≥ F_iii*(x) ≥ F_iii^fixed(x) − TV_i(x) (TV_ii ≤ TV_iii pointwise, then the (iii) bound), so the
   (ii) side interval is [F_iii^fixed − TV_i, F_ii^fixed]. Against x0 the (ii) upper end is the ruled one; the lower
   end equals the (iii) lower end. This interval contains the ruled one.
2. **"Against x0" generalised to "against any plan without a late cohort"** (e.g. the unit n7_y2025_p0.25_e1 as the
   2× candidate-2 poll incumbent): the same argument holds because its credit is 0.
3. **R-d operational choices:**
   - null residual: per null year Y, |Σ_{b∈Y} Δ_b| × W_T / W_Y (W = the year's summed block weights), maximum over null
     years; the Σ|Δ_b| variant is reported beside it (`noise_abs_sum_variant`);
   - end-of-year variant: year j beyond the horizon discounted at (1+r)^−(H+j), H = 15;
   - fade truncation: production's multiplicative SoH law (rho = (SoH_T/SoH_start)^(1/n_T)); the linear rate is
     reported beside it;
   - plan-level aggregate: against x minus every late cohort where evaluated (the unit for the staged plans), valued at
     the smallest and the largest L of its late cohorts;
   - "carried" = credit > V (all M > 0 here, so it equals ratio > 1).
4. **One input file outside the named set was read**: `p515_s46_zero_solve_reports.py` (and `p515_s47_…`) for the
   oracle's gross component set, by `ast` (no import); the reconstruction is checked per run (below).

## Changed

| item | content |
|---|---|
| (this commit) | `p515_s56_tv_repricing_v2.py` (new, read-only, zero-solve; sha256 `044323073a5c…`; imports v1 `e485e8d8a56b…` unedited); output `data/SRP1/Results/P515S56/tv_repricing_v2/`: `tv_repricing_v2.json` (`af1c9c2e3d6a…`, **60/60 checks**), `inputs_sha256.json` (`1be061817e08…`, 712 inputs, all tracked), `stdout.log` (`85b693ee64dd…`), `stderr.log` (empty); this report |

- No production code, harness, driver, spec, phase root, v1 file or `TASKS.md` entry was changed.
- Configuration read: 2× spec v3 `600bbceb` (58 records), 1× spec `feb487b7` (26 records); R = 10,000 €; e_EV =
  17,494.05 € (the (i)-calibrated pilot constant, unchanged by ruling R-b); B = 1,000,000 €.
- Launch (attached, both streams captured): `git archive HEAD | tar -x -C $EX; cp p515_s56_tv_repricing_v2.py $EX/;
  mkdir …/tv_repricing_v2; python -u $EX/p515_s56_tv_repricing_v2.py --data-root <checkout> --out
  data/SRP1/Results/P515S56/tv_repricing_v2 > …/stdout.log 2> …/stderr.log`. Wall 16 s (22:52:02–22:52:18 UTC).
- An earlier complete run of this script (before the decision-ranking and aggregate-truncation additions) was written
  to the same directory, cited nowhere and never committed; I moved its four files to the session scratchpad before
  the final run. Its phases, summaries, bars and every attributable late-cohort pair are identical to the final output.

## Found

### Summary: robust under every convention / convention-dependent

**Robust under every convention** (holds at both ends of every R-a interval, (ii)–(v) and no-TV):
- **2×: the selected plan n5_y2030_p1_e4 beats x0** (settled, improver at both ends): dF_set from −131,333 €
  (no-TV, hi end) to −440,724 € ((v), lo end).
- **2×: n9_y2035_p0.25_e1 cannot displace n5_y2030_p1_e4 as the best start** (R-c): at exit depth it is worse at the
  favourable end under every convention (lo end ≥ +124,917 € against R + e = 27,494 €).
- **2× start pool:** n5_y2030_p1_e4 is below x0, the unit and the staged plan under every convention.
- **1× start pool:** x0 < unit < staged under every convention (staged robust although one-sided).
- **Bars and S recomputed per convention change no class anywhere** (R-b): largest bar change 44.66 € ((ii)), 22.33 €
  ((iii), (v), no-TV); largest S change 82.03 €.
- **Late cohorts under the production convention (i): none is carried by salvage.** credit/V = 0.08–0.23 (2× settled)
  and 0.15–0.42 (1× exit, indicative); every one determinate. None is carried under (ii), (iii) or (iv) either.

**Convention-dependent:**
- **2× local optimality of the final plan.** Under (iv), exact: n5_y2030_p1.25_e4 is a determinate improver
  (−10,347 €). Under (ii), (iii), (v) and no-TV the final poll is plan against plan (both late): 9 of 10 entries are
  indicative and only 1–2 of 10 are robust. Whether the final plan is stable under those conventions is **not
  decidable at zero solves**; the fixed-dispatch "no change" of v1 under (ii), (iii) and no-TV is a face value only.
- **2× candidate 2.** Under (ii)–(v) n9_y2035_p0.25_e1 robustly displaces the unit as pick 2 (one-sided; exact under
  (iv)); its settled confirmation was never run. It does not reach the start (above).
- **1× "x0 final".** Robust confirm-candidates against x0: (ii) 3, (iii) 7, (iv) 1 (exact), (v) 13. Under no-TV the
  final x0 holds at face; 19 of 21 worse rows are robust, and the 2 others span u..w. No 1× row has dF ≤ −R at face
  value except one under (v).
- **Late cohorts under (v)** (§3a.2's convention, information only): one 1× cohort is carried (n5_y2030_p1_e2,
  ratio 1.10, exit, indicative); 8 more 1× 2030 cohorts are carried only against the truncated V.

### 1. Checks and gates (60/60)

| check | result |
|---|---|
| v1 reproduced: G1 85/85, G2 126/126; per-evaluation F and dF (85 × 6 pricings), re-run ends and recorded-path changes **equal the committed v1 output exactly** | pass |
| v1's G2 (sidecar (i) credit = recorded per-cycle credit) at **every** cycle of every run, not only the read cycles | pass |
| the SoH sidecar holds every cycle 1..cycles_run of all 85 runs, so (ii) bars are available everywhere | pass |
| (i) bars and S recomputed from the series = the mapped summaries bitwise (85 evaluations; every phase record) | pass |
| (i) re-run = recorded; (iv) with recorded bars = v1's (iv); every recorded comparison under (i) reproduces its class, label exact | pass, both phases |
| rates, constants and citations found exactly once (table in §2) | pass |
| **R-d gate:** Σ over all 48 blocks of Δ_b = gross(x⁻) − gross(x) of the per-cycle records at the read cycle; per run Σ_b gross_b = `recourse_components.gross_operational_cost` = the row; block weights = production's `_get_admm_block_weight` bitwise; terminal cycle = read cycle | **pass 46/46 pairs**; largest |difference| 7.47e-7 € against tolerances ≥ 1.89e-5 € (ratio ≤ 0.033); largest per-run reconstruction difference 6.0e-7 € |
| R-e: the no-TV lower bound equals dF_i (≤ 1e-6 €) on every bracket | pass |
| (iv) flip: I(n5_y2030_p1.25_e4) = 992,268.11 € ≤ B; (iv) dF −10,347 exact; (i) V_pair 1,386 | pass |
| guard 0 solves; 0 pickle loads; roots and v1 output unchanged; code provenance unchanged | pass |

### 2. Rates and constants (R-d), read from the case file and production

| quantity | value | source (file:line) |
|---|---|---|
| r | 0.02 | `instances_v1/SRP1__s56_srp1grid_3x3_ev.json:15` ("DiscountFactor"); read at `shared_resources_planning.py:9664`, passed to the ESS data at `:9791` |
| years per block | 5 / 5 / 5 (2025, 2030, 2035); H = 15 | the case file "Years" |
| block weight | years[y] × days[d] / (1+r)^(y − 2025) | `shared_resources_planning.py:3958` (`_get_admm_block_weight`) |
| disc_2035 | 0.820348 | that weight / (years × days) |
| disc_T (the credit's) | 0.743015 = (1.02)^−15 | `shared_energy_storage_data.py:1074` (`_get_terminal_discount_factor`) |
| t_cal | 15 y | `SRP1_ESS_Params.json:17` ("calendar_life_years"); read at `shared_energy_storage_parameters.py:177` |
| soh_min | 0.70 | `SRP1_ESS_Params.json:20` ("minimum_soh"); read at `shared_energy_storage_parameters.py:180` |
| remaining life L | 2030: 5 y; 2035: 10 y | `shared_energy_storage_data.py:1079` (`_get_remaining_calendar_life`) |
| SoH law | SoH_y = SoH_{y−1} · exp(−D) · phi_cal^n | `shared_energy_storage_data.py:768`; phi_cal 0.985 |
| credit in the ESSO objective | feasibility_penalty + κ · salvage_credit_obj | `shared_energy_storage_data.py:940` |
| B | 1,000,000 € | `SRP1_ESS_Params.json:2` |

### 3. R-b: bars and S per convention

- (i) and (iv) use the recorded bars and S. (iv) recomputed literally (F_i − a plan constant) differs by 0.00 €.
- (ii) from the per-cycle SoH sidecar; (iii), (v), no-TV from the gross series (their credit is a plan constant).
- Largest change against the recorded bar: (ii) 44.66 € (2.1 %); (iii), (v), no-TV 22.33 € (1.1 %). Largest S
  change: 82.03 € ((iii), (v), no-TV), 58.62 € ((ii)).
- e = max(e_EV, bar sum) therefore moves by at most ~45 €; e_EV stays the (i)-calibrated 17,494.05 €.
- **Re-classification with the recomputed bars changes no class and no decision relative to v1**, in either phase,
  under any convention. The state-machine re-runs end exactly as in v1. Labels: (iv) exact; (ii), (iii), (v), no-TV
  indicative (fixed dispatch).

| phase | pricing | re-run end (v2 bars; same as v1) | label |
|---|---|---|---|
| 2× | (i) | phase_complete, final n5_y2030_p1_e4 | exact |
| 2× | (ii), (iii), (v) | departs at candidate confirmation: needs n9_y2035_p0.25_e1 settled | indicative |
| 2× | (iv) | departs at candidate confirmation: needs n9_y2035_p0.25_e1 settled | exact |
| 2× | no-TV | phase_complete, final n5_y2030_p1_e4 | indicative |
| 1× | (i) | phase_complete, final x0 | exact |
| 1× | (ii), (iii), (v) | departs at the ladder (4 h): needs n5/n9_y2030_p0.5_e2, n5/n9_y2030_p1_e4 at exit | indicative |
| 1× | (iv) | departs at candidate confirmation: needs n9_y2030_p0.25_e0.5 settled | exact |
| 1× | no-TV | phase_complete, final x0 | indicative |

### 4. R-a: every v1 class change, restated with its label

One row per distinct comparison; the 1× terminal poll at x0 repeats the table's comparisons, and the 2× candidate-1
poll repeats the final poll's (both listed under "where"). dF: 2× table rows and all 1× rows dF_exit; 2× polls
dF_set. "NOT ROBUST" = the class differs at the two ends of the bounds. Bars: recomputed (R-b).

**2×** (table rows: dF_exit against the exit view of pilot x0_i1 `142a0289`; polls: dF_set against the named incumbent, settled)

| plan | against | where (recorded path) | change by pricing: recorded → now, dF € [bounds €], label, class lo/hi |
|---|---|---|---|
| n5_y2035_p0.25_e0.5 | x0 | table | (ii) u→c -3,651 [-37,682, -3,651] one-sided, c/c; (iii) u→c -10,286 [-37,682, -10,286] one-sided, c/c; (iv) u→c -14,047 exact, c/c; (v) u→c -34,379 [-61,775, -34,379] one-sided, c/c; no-TV u→w +37,442 [+10,047, +37,442] one-sided, u/w NOT ROBUST |
| n7_y2035_p0.25_e0.5 | x0 | table | (ii) u→c +981 [-33,027, +981] one-sided, c/c; (iii) u→c -5,586 [-33,027, -5,586] one-sided, c/c; (iv) u→c -9,392 exact, c/c; (v) u→c -29,679 [-57,120, -29,679] one-sided, c/c; no-TV u→w +42,142 [+14,701, +42,142] one-sided, u/w NOT ROBUST |
| n9_y2035_p0.25_e0.5 | x0 | table | (ii) u→c -2,756 [-36,755, -2,756] one-sided, c/c; (iii) u→c -9,294 [-36,755, -9,294] one-sided, c/c; (iv) u→c -13,120 exact, c/c; (v) u→c -33,388 [-60,848, -33,388] one-sided, c/c; no-TV u→w +38,434 [+10,974, +38,434] one-sided, u/w NOT ROBUST |
| n5_y2035_p0.25_e0.5__n7_y2025_p0.25_e1 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) w→u -2,235 [-36,247, -2,235] one-sided, i/u NOT ROBUST; (iii) w→u -8,814 [-36,247, -8,814] one-sided, i/u NOT ROBUST; (iv) w→i -12,612 exact, i/i; (v) w→i -32,908 [-60,341, -32,908] one-sided, i/i |
| n5_y2035_p0.25_e1__n7_y2025_p0.25_e1 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) u→i -31,716 [-98,613, -31,716] one-sided, i/i; (iii) u→i -41,492 [-98,613, -41,492] one-sided, i/i; (iv) u→i -27,250 exact, i/i; (v) u→i -65,586 [-122,706, -65,586] one-sided, i/i; no-TV u→w +53,965 [-3,156, +53,965] one-sided, u/w NOT ROBUST |
| n7_y2025_p0.25_e1__n7_y2030_p0.25_e0.5 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) u→i -15,965 [-30,971, -15,965] one-sided, i/i; (iii) u→i -25,583 [-30,971, -25,583] one-sided, i/i; (iv) u→i -18,204 exact, i/i; (v) u→i -38,598 [-43,986, -38,598] one-sided, i/i |
| n7_y2025_p0.25_e1__n7_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) w→u +256 [-33,792, +256] one-sided, i/u NOT ROBUST; (iii) w→u -6,433 [-33,792, -6,433] one-sided, i/u NOT ROBUST; (iv) w→i -10,158 exact, i/i; (v) w→i -30,526 [-57,886, -30,526] one-sided, i/i |
| n7_y2025_p0.25_e1__n7_y2035_p0.25_e1 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) u→i -28,737 [-95,710, -28,737] one-sided, i/i; (iii) u→i -38,742 [-95,710, -38,742] one-sided, i/i; (iv) u→i -24,346 exact, i/i; (v) u→i -62,836 [-119,803, -62,836] one-sided, i/i; no-TV u→w +56,714 [-253, +56,714] one-sided, u/w NOT ROBUST |
| n7_y2025_p0.25_e1__n9_y2030_p0.25_e0.5 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) u→i -17,757 [-32,875, -17,757] one-sided, i/i; (iii) u→i -27,542 [-32,875, -27,542] one-sided, i/i; (iv) u→i -20,107 exact, i/i; (v) u→i -40,557 [-45,890, -40,557] one-sided, i/i |
| n7_y2025_p0.25_e1__n9_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) w→u -647 [-34,654, -647] one-sided, i/u NOT ROBUST; (iii) w→u -7,211 [-34,654, -7,211] one-sided, i/u NOT ROBUST; (iv) w→i -11,019 exact, i/i; (v) w→i -31,305 [-58,748, -31,305] one-sided, i/i |
| n7_y2025_p0.25_e1__n9_y2035_p0.25_e1 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | (ii) u→i -30,191 [-97,084, -30,191] one-sided, i/i; (iii) u→i -39,957 [-97,084, -39,957] one-sided, i/i; (iv) u→i -25,721 exact, i/i; (v) u→i -64,051 [-121,177, -64,051] one-sided, i/i; no-TV u→w +55,499 [-1,627, +55,499] one-sided, u/w NOT ROBUST |
| n5_y2030_p1.25_e4 | n5_y2030_p1_e4 | cand-poll[n5_y2030_p1_e4], final poll | (iv) u→i -10,347 exact, i/i; (v) u→i -12,033 [-61,419, +39,039] indicative, i/w NOT ROBUST |
| n5_y2030_p1_e3.5__n7_y2030_p0.25_e0.5 | n5_y2030_p1_e4 | cand-poll[n5_y2030_p1_e4], final poll | (iv) w→u +4,975 exact, u/u; (v) w→u +2,612 [-46,097, +53,684] indicative, i/w NOT ROBUST |
| n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 | n5_y2030_p1_e4 | cand-poll[n5_y2030_p1_e4], final poll | (iv) w→u -43 exact, u/u; (v) w→u -2,377 [-51,114, +48,695] indicative, i/w NOT ROBUST |
| n5_y2030_p1_e3.5__n9_y2035_p0.25_e0.5 | n5_y2030_p1_e4 | cand-poll[n5_y2030_p1_e4], final poll | (v) w→u +9,034 [-62,151, +60,105] indicative, i/w NOT ROBUST |
| n5_y2035_p0.25_e1 | x0 | table | no-TV c→w +52,962 [-4,160, +52,962] one-sided, c/w NOT ROBUST |
| n7_y2035_p0.25_e1 | x0 | table | no-TV c→w +55,943 [-1,185, +55,943] one-sided, c/w NOT ROBUST |
| n9_y2035_p0.25_e1 | x0 | table | no-TV c→w +54,586 [-2,541, +54,586] one-sided, c/w NOT ROBUST |
| n7_y2030_p0.25_e1 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | no-TV i→u -6,032 [-18,366, -6,032] one-sided, i/u NOT ROBUST |
| n5_y2030_p0.25_e0.5__n7_y2025_p0.25_e1 | n7_y2025_p0.25_e1 | cand-poll[n7_y2025_p0.25_e1] | no-TV i→u -4,989 [-10,313, -4,989] one-sided, i/u NOT ROBUST |

**1×** (dF_exit against the x0 exit run `9a4396f6`)

| plan | against | where (recorded path) | change by pricing: recorded → now, dF € [bounds €], label, class lo/hi |
|---|---|---|---|
| n5_y2030_p0.25_e1 | x0 | table, terminal poll | (ii) w→c +8,446 [-15,630, +8,446] one-sided, c/c; (iii) w→c -1,885 [-15,630, -1,885] one-sided, c/c; (iv) w→u +22,920 exact, u/u; (v) w→c -14,900 [-28,645, -14,900] one-sided, c/c |
| n5_y2035_p0.25_e1 | x0 | table, terminal poll | (ii) w→u +26,839 [-38,842, +26,839] one-sided, c/u NOT ROBUST; (iii) w→u +20,709 [-38,842, +20,709] one-sided, c/u NOT ROBUST; (iv) w→u +32,521 exact, u/u; (v) w→c -3,384 [-62,936, -3,384] one-sided, c/c |
| n7_y2030_p0.25_e1 | x0 | table, terminal poll | (ii) w→u +21,322 [-2,762, +21,322] one-sided, c/u NOT ROBUST; (iii) w→c +10,978 [-2,762, +10,978] one-sided, c/c; (v) w→c -2,037 [-15,777, -2,037] one-sided, c/c |
| n9_y2030_p0.25_e1 | x0 | table, terminal poll | (ii) w→c +15,692 [-8,421, +15,692] one-sided, c/c; (iii) w→c +5,304 [-8,421, +5,304] one-sided, c/c; (iv) w→u +30,128 exact, u/u; (v) w→c -7,711 [-21,436, -7,711] one-sided, c/c |
| n9_y2030_p0.25_e0.5 | x0 | table, terminal poll | (ii) u→c +14,695 [+1,573, +14,695] one-sided, c/c; (iii) u→c +7,903 [+1,573, +7,903] one-sided, c/c; (iv) u→c +14,340 exact, c/c; (v) u→c -5,112 [-11,442, -5,112] one-sided, c/c |
| n9_y2030_p0.5_e1 | x0 | table | (ii) w→u +39,741 [+14,456, +39,741] one-sided, c/u NOT ROBUST; (iii) w→u +27,596 [+14,456, +27,596] one-sided, c/u NOT ROBUST; (iv) w→u +39,990 exact, u/u; (v) w→c +1,565 [-11,574, +1,565] one-sided, c/c |
| n5_y2030_p0.5_e1 | x0 | table | (ii) w→u +37,181 [+11,869, +37,181] one-sided, c/u NOT ROBUST; (iii) w→c +24,996 [+11,869, +24,996] one-sided, c/c; (iv) w→u +37,404 exact, u/u; (v) w→c -1,034 [-14,161, -1,034] one-sided, c/c |
| n5_y2030_p0.25_e0.5 | x0 | table, terminal poll | (iii) u→c +10,229 [+3,903, +10,229] one-sided, c/c; (v) u→c -2,786 [-9,112, -2,786] one-sided, c/c; no-TV u→w +36,012 [+29,685, +36,012] one-sided, u/w NOT ROBUST |
| n7_y2030_p0.25_e0.5 | x0 | table, terminal poll | (iii) u→c +12,680 [+6,345, +12,680] one-sided, c/c; (v) u→c -335 [-6,670, -335] one-sided, c/c; no-TV u→w +38,463 [+32,128, +38,463] one-sided, u/w NOT ROBUST |
| n7_y2035_p0.25_e0.5 | x0 | table, terminal poll | (iii) w→u +27,945 [-807, +27,945] one-sided, c/u NOT ROBUST; (iv) w→u +22,828 exact, u/u; (v) w→c +3,852 [-24,901, +3,852] one-sided, c/c |
| n9_y2035_p0.25_e1 | x0 | table, terminal poll | (iii) w→u +27,287 [-32,232, +27,287] one-sided, c/u NOT ROBUST; (v) w→c +3,193 [-56,326, +3,193] one-sided, c/c |
| n9_y2035_p0.25_e0.5 | x0 | table, terminal poll | (iii) w→u +36,720 [+7,968, +36,720] one-sided, c/u NOT ROBUST; (iv) w→u +31,602 exact, u/u; (v) w→c +12,627 [-16,126, +12,627] one-sided, c/c |
| n5_y2035_p0.25_e0.5 | x0 | table, terminal poll | (iv) w→u +26,517 exact, u/u; (v) w→c +7,543 [-21,211, +7,543] one-sided, c/c |
| n7_y2035_p0.25_e1 | x0 | table, terminal poll | (v) w→u +8,842 [-50,705, +8,842] one-sided, c/u NOT ROBUST |

**Decision-level changes** (`decision_rankings` in the output):
- **2× candidate pick 2** (unit → n9_y2035_p0.25_e1 under (ii)–(v)): F_exit(n9_y2035_p0.25_e1) − F_exit(unit) =
  −10,171 € (ii), −19,938 € (iii), −5,701 € (iv, exact), −44,032 € (v); one-sided, the upper end is the face value,
  so the displacement is **robust**. Under no-TV the unit stays ahead ([+18,392, +75,518], robust).
- **2× efficiency branch:** settled-direct at both ends under every convention.
- **2× pool order under no-TV** (v1: x0 above pilot_staged): x0 − staged = −9,480 € in [−9,480, +34,018], one-sided,
  **not robust**. Every other 2× pool pair is robust; the chosen start n5_y2030_p1_e4 is robust under every convention.
- **1× ladder** (best duration 2 h → 4 h under (ii), (iii), (v)): best screen plan n5_y2030_p0.25_e1 against the
  recorded n9_y2030_p0.25_e0.5 is plan against plan (indicative): (ii) −6,249 € in [−30,325, +6,873], **not
  robust**; (iii) and (v) −9,788 € in [−23,532, −3,458], robust within its interval.
- **1× efficiency branch:** face values: (ii) exit-then-confirm, (iii) and (v) settled-direct. With the lo-end classes,
  14/22 rows are not worse under (ii), (iii) and (v), which gives settled-direct; with the hi-end classes (ii) gives
  exit-then-confirm. So the (ii) branch is **not robust**; (iii) and (v) are settled-direct at both ends. (iv) and
  no-TV give exit-then-confirm at both ends.
- **1× candidate picks:** face: (ii) [n5_y2030_p0.25_e1], (iii) [n5_y2030_p0.25_e1], (iv) [n9_y2030_p0.25_e0.5],
  (v) [n5_y2030_p0.25_e1, n9_y2035_p0.25_e1]. Each picked row is a robust confirm-candidate (table above).

### 5. 2×: the final plan's terminal poll (settled, dF_set against n5_y2030_p1_e4, K = 300)

Cell: dF_set € fixed, class, [bounds] when not exact, label (E/O/I), and the classes at the two ends when not robust.

| plan | (i) | (ii) | (iii) | (iv) | (v) | no-TV |
|---|---|---|---|---|---|---|
| n5_y2030_p0.75_e3 | +45,845 w E | +71,666 w [-6,706, +175,782] I **u..w** | +84,500 w [+46,339, +135,572] I | +58,861 w E | +97,515 w [+59,354, +148,587] I | +32,935 w [-5,226, +84,007] I **u..w** |
| n5_y2030_p1.25_e4 | +2,668 u E | +6,040 u [-101,449, +110,156] I **i..w** | +982 u [-48,403, +52,054] I **i..w** | -10,347 i E | -12,033 i [-61,419, +39,039] I **i..w** | +982 u [-48,403, +52,054] I **i..w** |
| n5_y2030_p1_e3.5 | +24,047 w E | +38,581 w [-54,287, +142,698] I **i..w** | +42,562 w [-1,242, +93,634] I **u..w** | +24,047 w E | +42,562 w [-1,242, +93,634] I **u..w** | +16,780 w [-27,025, +67,851] I **i..w** |
| n5_y2035_p1_e4 | +169,397 w E | +157,168 w [-110,286, +261,285] I **i..w** | +171,504 w [-57,241, +222,575] I **i..w** | +125,084 w E | +127,190 w [-101,555, +178,262] I **i..w** | +347,071 w [+118,326, +398,142] I |
| n5_y2030_p1_e3.5__n5_y2035_p0.25_e0.5 | +51,578 w E | +50,465 w [-74,484, +154,581] I **i..w** | +51,289 w [-21,439, +102,361] I **i..w** | +27,485 w E | +27,196 w [-45,533, +78,267] I **i..w** | +73,235 w [+507, +124,307] I **u..w** |
| n5_y2030_p1_e3.5__n7_y2030_p0.25_e0.5 | +17,990 w E | +22,714 w [-86,127, +126,831] I **i..w** | +15,627 w [-33,082, +66,699] I **i..w** | +4,975 u E | +2,612 u [-46,097, +53,684] I **i..w** | +15,627 w [-33,082, +66,699] I **i..w** |
| n5_y2030_p1_e3.5__n7_y2035_p0.25_e0.5 | +37,015 w E | +37,956 w [-89,047, +142,072] I **i..w** | +35,109 w [-36,002, +86,181] I **i..w** | +12,922 w E | +11,016 w [-60,095, +62,087] I **i..w** | +57,055 w [-14,056, +108,126] I **i..w** |
| n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 | +12,972 w E | +17,640 w [-91,144, +121,757] I **i..w** | +10,638 w [-38,099, +61,710] I **i..w** | -43 u E | -2,377 u [-51,114, +48,695] I **i..w** | +10,638 w [-38,099, +61,710] I **i..w** |
| n5_y2030_p1_e3.5__n9_y2035_p0.25_e0.5 | +34,960 w E | +35,823 w [-91,103, +139,940] I **i..w** | +33,127 w [-38,057, +84,199] I **i..w** | +10,867 w E | +9,034 u [-62,151, +60,105] I **i..w** | +55,073 w [-16,111, +106,145] I **i..w** |
| x0 | +182,404 w E | +284,547 w [+284,547, +388,664] O | +337,592 w [+337,592, +388,664] O | +234,465 w E | +389,653 w [+389,653, +440,724] O | +131,333 w [+131,333, +182,404] O |

- Robust entries: (i) 10/10, (iv) 10/10, (ii) 1/10, (iii) 2/10, (v) 2/10, no-TV 2/10.
- **The candidate-2 poll** (22 entries against the unit, which has no late cohort, so labels O): robust (i) 22,
  (iv) 22, (v) 22, (ii) 19, (iii) 19, no-TV 17.

### 6. The 2× (iv) flip (exact)

| | value |
|---|---|
| plans | n5_y2030_p1.25_e4 (`bda68ee7`) against n5_y2030_p1_e4 (`241b04a8`), settled, K = 300, 2× |
| dF_set under (iv) | **−10,347.03 €**, exact (F_iv = F_i − the converter residual, a plan constant; its extra 0.25 MVA in 2030 carries 13,015.11 €) |
| margin beyond R | **347.03 €** |
| V_pair of the pair ((i) = (iv), since S, PR and G are unchanged) | **1,386.16 €** (A sum 1,295.72 €; gates pass) |
| determinacy rule | |dF| ≥ R and V_pair ≤ R/4 = 2,500: **holds** (class improver at both ends) |
| margin beyond R against V_pair | 347 € < 1,386 €: the excess over R is a quarter of the pair's own resolution allowance |
| I(n5_y2030_p1.25_e4) against B | **992,268.11 €** ≤ 1,000,000 € (headroom 7,731.89 €) |

Under (v), the same pair is indicative: −12,033 € in [−61,419, +39,039], improver..worse, not robust.

### 7. R-c: can n9_y2035_p0.25_e1 displace n5_y2030_p1_e4 as the 2× best start?

Exit depth, 2×, dF_exit = F_exit(n9_y2035_p0.25_e1) − F_exit(n5_y2030_p1_e4) (exit run `a3ca7f4c`, read cycle 185);
e = 17,494 € (e_EV) under every convention; worse iff dF_exit ≥ R + e = 27,494 €.

| pricing | dF_exit € | bounds € | label | class at lo / hi | n9_y2035 vs x0 (exit) | verdict |
|---|---|---|---|---|---|---|
| (i) | +176,309 | point | exact | w / w | −2,541 (c) | cannot displace |
| (ii) | +250,532 | [+183,638, +354,006] | indicative | w / w | −31,104 (c), [−97,997, −31,104] | cannot displace |
| (iii) | +292,846 | [+235,720, +344,239] | indicative | w / w | −40,871 (c) | cannot displace |
| (iv) | +204,276 | point | exact | w / w | −26,634 (c) | cannot displace |
| (v) | +320,813 | [+263,687, +372,206] | indicative | w / w | −64,964 (c) | cannot displace |
| no-TV | +182,043 | [+124,917, +233,436] | indicative | w / w | +54,586 (w), [−2,541, +54,586] | cannot displace |

**The departure is closed for the start:** even where n9_y2035_p0.25_e1 becomes candidate 2 and would be confirmed,
its F stays at least +124,917 € above the selected plan's at the favourable end of the bounds. What its settled run
would change is the candidate-2 poll only. (At exit depth, read against e; the exit-to-settled offsets measured at 2×
are 919–3,875 €.)

### 8. 1×: the table against x0 (exit, dF_exit against x0 exit run `9a4396f6`, read cycle 85)

Cell: dF_exit € fixed, class, [bounds] when not exact, label, the end classes when not robust. e per row is in the
output (recomputed bars; within 45 € of v1's). The 6 rows of 2025 cohorts are exact and worse under every pricing
(+51,779 to +58,320 €) and are omitted.

| plan | (i) | (ii) | (iii) | (iv) | (v) | no-TV |
|---|---|---|---|---|---|---|
| n5_y2030_p0.25_e1 | +35,935 w E | +8,446 c [-15,630, +8,446] O | -1,885 c [-15,630, -1,885] O | +22,920 u E | -14,900 c [-28,645, -14,900] O | +49,680 w [+35,935, +49,680] O |
| n5_y2030_p0.25_e0.5 | +29,685 u E | +17,032 u [+3,903, +17,032] O **c..u** | +10,229 c [+3,903, +10,229] O | +16,670 u E | -2,786 c [-9,112, -2,786] O | +36,012 w [+29,685, +36,012] O **u..w** |
| n5_y2035_p0.25_e1 | +56,615 w E | +26,839 u [-38,842, +26,839] O **c..u** | +20,709 u [-38,842, +20,709] O **c..u** | +32,521 u E | -3,384 c [-62,936, -3,384] O | +116,166 w [+56,615, +116,166] O |
| n5_y2035_p0.25_e0.5 | +50,611 w E | +36,234 w [+2,883, +36,234] O **c..w** | +31,636 w [+2,883, +31,636] O **c..w** | +26,517 u E | +7,543 c [-21,211, +7,543] O | +79,364 w [+50,611, +79,364] O |
| n7_y2030_p0.25_e1 | +48,803 w E | +21,322 u [-2,762, +21,322] O **c..u** | +10,978 c [-2,762, +10,978] O | +35,788 w E | -2,037 c [-15,777, -2,037] O | +62,543 w [+48,803, +62,543] O |
| n7_y2030_p0.25_e0.5 | +32,128 u E | +19,458 u [+6,345, +19,458] O **c..u** | +12,680 c [+6,345, +12,680] O | +19,113 u E | -335 c [-6,670, -335] O | +38,463 w [+32,128, +38,463] O **u..w** |
| n7_y2035_p0.25_e1 | +68,845 w E | +39,072 w [-26,611, +39,072] O **c..w** | +32,936 w [-26,611, +32,936] O **c..w** | +44,752 w E | +8,842 u [-50,705, +8,842] O **c..u** | +128,393 w [+68,845, +128,393] O |
| n7_y2035_p0.25_e0.5 | +46,921 w E | +32,545 w [-807, +32,545] O **c..w** | +27,945 u [-807, +27,945] O **c..u** | +22,828 u E | +3,852 c [-24,901, +3,852] O | +75,674 w [+46,921, +75,674] O |
| n9_y2030_p0.25_e1 | +43,144 w E | +15,692 c [-8,421, +15,692] O | +5,304 c [-8,421, +5,304] O | +30,128 u E | -7,711 c [-21,436, -7,711] O | +56,869 w [+43,144, +56,869] O |
| n9_y2030_p0.25_e0.5 | +27,355 u E | +14,695 c [+1,573, +14,695] O | +7,903 c [+1,573, +7,903] O | +14,340 c E | -5,112 c [-11,442, -5,112] O | +33,685 u [+27,355, +33,685] O |
| n9_y2035_p0.25_e1 | +63,224 w E | +33,465 w [-32,232, +33,465] O **c..w** | +27,287 u [-32,232, +27,287] O **c..u** | +39,131 w E | +3,193 c [-56,326, +3,193] O | +122,743 w [+63,224, +122,743] O |
| n9_y2035_p0.25_e0.5 | +55,696 w E | +41,319 w [+7,968, +41,319] O **c..w** | +36,720 u [+7,968, +36,720] O **c..u** | +31,602 u E | +12,627 c [-16,126, +12,627] O | +84,449 w [+55,696, +84,449] O |
| n9_y2030_p0.5_e1 | +66,021 w E | +39,741 u [+14,456, +39,741] O **c..u** | +27,596 u [+14,456, +27,596] O **c..u** | +39,990 u E | +1,565 c [-11,574, +1,565] O | +79,161 w [+66,021, +79,161] O |
| n9_y2030_p1_e2 | +193,186 w E | +140,473 w [+90,056, +140,473] O | +116,413 w [+90,056, +116,413] O | +141,125 w E | +64,352 w [+37,996, +64,352] O | +219,542 w [+193,186, +219,542] O |
| n5_y2030_p0.5_e1 | +63,434 w E | +37,181 u [+11,869, +37,181] O **c..u** | +24,996 c [+11,869, +24,996] O | +37,404 u E | -1,034 c [-14,161, -1,034] O | +76,561 w [+63,434, +76,561] O |
| n5_y2030_p1_e2 | +205,126 w E | +152,681 w [+101,996, +152,681] O | +128,219 w [+101,996, +128,219] O | +153,066 w E | +76,158 w [+49,936, +76,158] O | +231,349 w [+205,126, +231,349] O |

**Per class, at face value** (n; robust; rows with dF ≤ −R at face value), and the rows whose class at the lo end is
confirm-candidate:

| pricing | confirm-candidate (n; robust; dF<=-R face) | unresolved (n; robust; dF<=-R face) | worse (n; robust; dF<=-R face) | rows with c at the lo end |
|---|---|---|---|---|
| (i) | 0 | 3; 3; 0 | 19; 19; 0 | 0 |
| (ii) | 3; 3; 0 | 6; 0; 0 | 13; 8; 0 | 14 |
| (iii) | 7; 7; 0 | 5; 0; 0 | 10; 8; 0 | 14 |
| (iv) | 1; 1; 0 | 10; 10; 0 | 11; 11; 0 | 1 |
| (v) | 13; 13; 1 | 1; 0; 0 | 8; 8; 0 | 14 |
| no-TV | 0 | 1; 1; 0 | 21; 19; 0 | 0 |

### 9. R-e: the no-TV bracket against x0, [dF_i, dF_noTV^fixed]

- **2× selected n5_y2030_p1_e4** (settled against x0_i1 `142a0289`): **[−182,404.11, −131,332.62] €**, improver at
  both ends.
- **1× rows** (exit against x0 `9a4396f6`; e from the no-TV bars): every bracket's lower end is the (i) dF and its upper
  end the no-TV dF in the §8 table. 19 rows are worse at both ends. n9_y2030_p0.25_e0.5 is unresolved at both ends
  ([+27,355, +33,685]). Two rows span u..w: n5_y2030_p0.25_e0.5 [+29,685, +36,012] and n7_y2030_p0.25_e0.5
  [+32,128, +38,463]. **No row reaches confirm-candidate at either end.**

### 10. R-d: late-cohort check (definition M1)

- **Pairs:** 46, all through the gate. 39 attributable: 16 at 1× exit (indicative) and 23 at 2× settled. 7 plan-level
  aggregates (not attributable). 27 cohort-readings have no partner:
  - every 2× exit-only late plan (no 2× x0 exit-depth run exists, only the exit view of a settled run);
  - the n5_y2030_p1_e3.5 cohort inside the redistribution plans;
  - the staged plans' individual cohorts.
- **Statistic:** credit_c / V_c. V cal is the calendar life as one block at disc_T; V eoy discounts year by year at
  end of year; V trunc stops where the cohort's own last-block fade reaches soh_min.
- Markers: † > 1 only against the truncated V (flag); ? indeterminate (|V − credit| < 3 n_V).
- **Objective convention:** M = Σ over the 16 blocks of 2035 of weighted gross(x⁻) − weighted gross(x), € of total
  discounted cost. a = M / (5 × 0.820348) €/y undiscounted. Credits are each convention's credit of the cohort in x at
  its read cycle.

| level, depth | plan | x− | cohort | M € | a €/y | V cal € | V eoy € | V trunc € (L_tr y) | 3 n_V € | (i) | (ii) | (iii) | (iv) | (v) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1x exit (ind.) | n5_y2030_p0.25_e1 | x0 | n5 2030 P0.25 E1.0 | +84,782 | +20,670 | +76,790 | +72,389 | +69,444 (4.5) | +754 | 0.18 | 0.54 | 0.67 | 0.35 | 0.84 | not carried |
| 1x exit (ind.) | n5_y2030_p0.25_e0.5 | x0 | n5 2030 P0.25 E0.5 | +43,698 | +10,653 | +39,578 | +37,310 | +31,088 (3.9) | +324 | 0.16 | 0.48 | 0.65 | 0.49 | 0.98† | not carried |
| 1x exit (ind.) | n5_y2035_p0.25_e1 | x0 | n5 2035 P0.25 E1.0 | +83,949 | +20,467 | +152,070 | +136,598 | +150,467 (9.9) | +14,369 | 0.39 | 0.59 | 0.63 | 0.55 | 0.79 | not carried |
| 1x exit (ind.) | n7_y2030_p0.25_e1 | x0 | n7 2030 P0.25 E1.0 | +75,313 | +18,361 | +68,213 | +64,304 | +61,672 (4.5) | +1,252 | 0.20 | 0.60 | 0.76 | 0.39 | 0.95† | not carried |
| 1x exit (ind.) | n5_y2035_p0.25_e0.5 | x0 | n5 2035 P0.25 E0.5 | +45,965 | +11,206 | +83,263 | +74,792 | +75,287 (9.0) | +33,305 | 0.35 | 0.52 | 0.57 | 0.63? | 0.86? | not carried |
| 1x exit (ind.) | n7_y2030_p0.25_e0.5 | x0 | n7 2030 P0.25 E0.5 | +45,831 | +11,174 | +41,511 | +39,132 | +32,667 (3.9) | +818 | 0.15 | 0.46 | 0.62 | 0.47 | 0.93† | not carried |
| 1x exit (ind.) | n7_y2035_p0.25_e1 | x0 | n7 2035 P0.25 E1.0 | +78,446 | +19,125 | +142,102 | +127,644 | +140,578 (9.9) | +40,475 | 0.42 | 0.63 | 0.67 | 0.59 | 0.84? | not carried |
| 1x exit (ind.) | n7_y2035_p0.25_e0.5 | x0 | n7 2035 P0.25 E0.5 | +51,133 | +12,466 | +92,626 | +83,202 | +83,748 (9.0) | +40,476 | 0.31 | 0.47 | 0.52 | 0.57? | 0.78? | not carried |
| 1x exit (ind.) | n9_y2030_p0.25_e1 | x0 | n9 2030 P0.25 E1.0 | +75,667 | +18,448 | +68,534 | +64,607 | +61,866 (4.5) | +202 | 0.20 | 0.60 | 0.75 | 0.39 | 0.94† | not carried |
| 1x exit (ind.) | n9_y2030_p0.25_e0.5 | x0 | n9 2030 P0.25 E0.5 | +43,579 | +10,625 | +39,471 | +37,209 | +31,092 (3.9) | +507 | 0.16 | 0.48 | 0.65 | 0.49 | 0.98† | not carried |
| 1x exit (ind.) | n9_y2035_p0.25_e0.5 | x0 | n9 2035 P0.25 E0.5 | +45,289 | +11,041 | +82,039 | +73,692 | +74,176 (9.0) | +51,780 | 0.35 | 0.53? | 0.58? | 0.64? | 0.88? | not carried |
| 1x exit (ind.) | n9_y2035_p0.25_e1 | x0 | n9 2035 P0.25 E1.0 | +85,464 | +20,836 | +154,815 | +139,064 | +152,963 (9.9) | +48,118 | 0.38 | 0.58 | 0.62 | 0.54 | 0.77? | not carried |
| 1x exit (ind.) | n5_y2030_p0.5_e1 | x0 | n5 2030 P0.5 E1.0 | +94,489 | +23,036 | +85,582 | +80,677 | +71,581 (4.2) | +1,863 | 0.15 | 0.46 | 0.60 | 0.46 | 0.91† | not carried |
| 1x exit (ind.) | n5_y2030_p1_e2 | x0 | n5 2030 P1.0 E2.0 | +155,114 | +37,817 | +140,492 | +132,440 | +117,151 (4.2) | +14,084 | 0.19 | 0.56 | 0.73 | 0.56 | 1.10 | (v) carried |
| 1x exit (ind.) | n9_y2030_p1_e2 | x0 | n9 2030 P1.0 E2.0 | +171,662 | +41,851 | +155,479 | +146,569 | +130,990 (4.2) | +6,190 | 0.17 | 0.51 | 0.66 | 0.50 | 1.00†? | not carried |
| 1x exit (ind.) | n9_y2030_p0.5_e1 | x0 | n9 2030 P0.5 E1.0 | +92,664 | +22,591 | +83,928 | +79,119 | +70,322 (4.2) | +93 | 0.16 | 0.47 | 0.61 | 0.47 | 0.92† | not carried |
| 2x settled | n5_y2030_p1_e4 | x0 | n5 2030 P1.0 E4.0 | +522,537 | +127,394 | +473,278 | +446,155 | +379,123 (4.0) | +20 | 0.11 | 0.32 | 0.44 | 0.22 | 0.55 | not carried |
| 2x settled | n5_y2035_p1_e4 | x0 | n5 2035 P1.0 E4.0 | +576,221 | +140,482 | +1,043,802 | +937,604 | +930,723 (8.9) | +8 | 0.22 | 0.33 | 0.37 | 0.31 | 0.46 | not carried |
| 2x settled | n5_y2030_p1_e3.5 | x0 | n5 2030 P1.0 E3.5 | +470,375 | +114,677 | +426,033 | +401,618 | +330,786 (3.9) | +4 | 0.10 | 0.31 | 0.42 | 0.23 | 0.55 | not carried |
| 2x settled | n5_y2030_p1_e3.5__n5_y2035_p0.25_e0.5 | n5_y2030_p1_e3.5 | n5 2035 P0.25 E0.5 | +68,805 | +16,774 | +124,637 | +111,956 | +106,798 (8.6) | +31,083 | 0.23 | 0.34 | 0.38 | 0.42 | 0.58 | not carried |
| 2x settled | n5_y2030_p1.25_e4 | x0 | n5 2030 P1.25 E4.0 | +547,921 | +133,583 | +496,269 | +467,829 | +376,640 (3.8) | +4 | 0.10 | 0.30 | 0.42 | 0.23 | 0.55 | not carried |
| 2x settled | n5_y2030_p0.75_e3 | x0 | n5 2030 P0.75 E3.0 | +391,826 | +95,527 | +354,889 | +334,551 | +282,968 (4.0) | +11 | 0.11 | 0.32 | 0.44 | 0.22 | 0.55 | not carried |
| 2x settled | n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 | n5_y2030_p1_e3.5 | n9 2030 P0.25 E0.5 | +72,176 | +17,597 | +65,372 | +61,626 | +36,533 (2.8) | +0 | 0.08 | 0.23 | 0.39 | 0.27 | 0.59† | not carried |
| 2x settled | n5_y2030_p1_e3.5__n7_y2030_p0.25_e0.5 | n5_y2030_p1_e3.5 | n7 2030 P0.25 E0.5 | +69,842 | +17,028 | +63,258 | +59,633 | +34,974 (2.8) | +1 | 0.08 | 0.23 | 0.41 | 0.28 | 0.61† | not carried |
| 2x settled | n5_y2030_p1_e3.5__n9_y2035_p0.25_e0.5 | n5_y2030_p1_e3.5 | n9 2035 P0.25 E0.5 | +80,571 | +19,643 | +145,952 | +131,103 | +117,350 (8.0) | +395 | 0.19 | 0.28 | 0.33 | 0.35 | 0.49 | not carried |
| 2x settled | n5_y2030_p1_e3.5__n7_y2035_p0.25_e0.5 | n5_y2030_p1_e3.5 | n7 2035 P0.25 E0.5 | +78,358 | +19,103 | +141,942 | +127,500 | +113,670 (8.0) | +1,527 | 0.19 | 0.29 | 0.34 | 0.36 | 0.51 | not carried |
| 2x settled | n7_y2030_p0.25_e1 | x0 | n7 2030 P0.25 E1.0 | +128,193 | +31,253 | +116,108 | +109,454 | +89,069 (3.8) | +3 | 0.11 | 0.32 | 0.44 | 0.22 | 0.56 | not carried |
| 2x settled | n5_y2030_p0.25_e0.5__n7_y2025_p0.25_e1 | n7_y2025_p0.25_e1 | n5 2030 P0.25 E0.5 | +71,676 | +17,475 | +64,919 | +61,199 | +40,597 (3.1) | +26 | 0.08 | 0.25 | 0.40 | 0.28 | 0.60 | not carried |
| 2x settled | n5_y2035_p0.25_e0.5__n7_y2025_p0.25_e1 | n7_y2025_p0.25_e1 | n5 2035 P0.25 E0.5 | +79,994 | +19,503 | +144,907 | +130,164 | +116,905 (8.1) | +128 | 0.19 | 0.28 | 0.33 | 0.36 | 0.50 | not carried |
| 2x settled | n5_y2030_p0.25_e1__n7_y2025_p0.25_e1 | n7_y2025_p0.25_e1 | n5 2030 P0.25 E1.0 | +130,634 | +31,848 | +118,319 | +111,538 | +93,367 (3.9) | +52 | 0.11 | 0.32 | 0.44 | 0.22 | 0.55 | not carried |
| 2x settled | n5_y2035_p0.25_e1__n7_y2025_p0.25_e1 | n7_y2025_p0.25_e1 | n5 2035 P0.25 E1.0 | +143,989 | +35,104 | +260,831 | +234,293 | +231,911 (8.9) | +122 | 0.22 | 0.33 | 0.37 | 0.31 | 0.46 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n7_y2035_p0.25_e1 | n7_y2025_p0.25_e1 | n7 2035 P0.25 E1.0 | +140,703 | +34,303 | +254,878 | +228,946 | +225,113 (8.8) | +1,738 | 0.22 | 0.34 | 0.37 | 0.32 | 0.47 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n7_y2030_p0.25_e1 | n7_y2025_p0.25_e1 | n7 2030 P0.25 E1.0 | +128,070 | +31,223 | +115,997 | +109,350 | +90,774 (3.9) | +1,015 | 0.11 | 0.33 | 0.44 | 0.22 | 0.56 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n7_y2030_p0.25_e0.5 | n7_y2025_p0.25_e1 | n7 2030 P0.25 E0.5 | +69,387 | +16,917 | +62,846 | +59,245 | +39,459 (3.1) | +1,189 | 0.09 | 0.26 | 0.41 | 0.29 | 0.62 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n7_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | n7 2035 P0.25 E0.5 | +77,468 | +18,887 | +140,330 | +126,053 | +112,508 (8.0) | +732 | 0.19 | 0.29 | 0.34 | 0.37 | 0.51 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n9_y2030_p0.25_e1 | n7_y2025_p0.25_e1 | n9 2030 P0.25 E1.0 | +129,048 | +31,462 | +116,882 | +110,184 | +92,326 (3.9) | +52 | 0.11 | 0.32 | 0.44 | 0.22 | 0.55 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n9_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | n9 2035 P0.25 E0.5 | +78,391 | +19,112 | +142,002 | +127,555 | +114,663 (8.1) | +128 | 0.19 | 0.29 | 0.34 | 0.36 | 0.51 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n9_y2030_p0.25_e0.5 | n7_y2025_p0.25_e1 | n9 2030 P0.25 E0.5 | +70,078 | +17,085 | +63,471 | +59,834 | +39,760 (3.1) | +28 | 0.08 | 0.25 | 0.41 | 0.29 | 0.61 | not carried |
| 2x settled | n7_y2025_p0.25_e1__n9_y2035_p0.25_e1 | n7_y2025_p0.25_e1 | n9 2035 P0.25 E1.0 | +142,452 | +34,730 | +258,047 | +231,793 | +229,496 (8.9) | +127 | 0.22 | 0.33 | 0.37 | 0.31 | 0.46 | not carried |

**Plan-level aggregates (not attributable;** credit = the sum of the plan's late cohorts; V at the smallest and the
largest L of its late cohorts; ratios against V cal; † as above; all determinate):

| level, depth | plan | x− | L y | M € | V cal € | V trunc € | 3 n_V € | (i) | (iii) | (v) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1x settled | n5_y2030_p0.5_e1__n7_y2025_p0.25_e1__n7_y2030_p0.25_e0.5__n9_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | 10.0 | +180,196 | +326,419 | +295,124 | +843 | 0.15 | 0.38 | 0.58 |
| 1x settled | n5_y2030_p0.5_e1__n7_y2025_p0.25_e1__n7_y2030_p0.25_e0.5__n9_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | 5.0 | +180,196 | +163,209 | +119,982 | +421 | 0.29 | 0.77† | 1.15 |
| 2x settled | n5_y2030_p1_e3.5__n5_y2035_p0.25_e0.5 | x0 | 10.0 | +539,179 | +976,703 | +836,908 | +6 | 0.07 | 0.23 | 0.31 |
| 2x settled | n5_y2030_p1_e3.5__n5_y2035_p0.25_e0.5 | x0 | 5.0 | +539,179 | +488,351 | +388,074 | +3 | 0.15 | 0.47 | 0.62 |
| 2x settled | n5_y2030_p1_e3.5__n9_y2030_p0.25_e0.5 | x0 | 5.0 | +542,551 | +491,405 | +274,619 | +5 | 0.10 | 0.42 | 0.55 |
| 2x settled | n5_y2030_p1_e3.5__n7_y2030_p0.25_e0.5 | x0 | 5.0 | +540,217 | +489,291 | +270,516 | +5 | 0.10 | 0.42 | 0.55† |
| 2x settled | n5_y2030_p1_e3.5__n9_y2035_p0.25_e0.5 | x0 | 10.0 | +550,946 | +998,018 | +802,435 | +6 | 0.07 | 0.23 | 0.30 |
| 2x settled | n5_y2030_p1_e3.5__n9_y2035_p0.25_e0.5 | x0 | 5.0 | +550,946 | +499,009 | +387,298 | +3 | 0.14 | 0.46 | 0.61 |
| 2x settled | n5_y2030_p1_e3.5__n7_y2035_p0.25_e0.5 | x0 | 10.0 | +548,732 | +994,008 | +796,024 | +3 | 0.07 | 0.23 | 0.31 |
| 2x settled | n5_y2030_p1_e3.5__n7_y2035_p0.25_e0.5 | x0 | 5.0 | +548,732 | +497,004 | +385,433 | +1 | 0.14 | 0.46 | 0.61 |
| 2x settled | n5_y2030_p0.5_e1__n7_y2025_p0.25_e1__n7_y2030_p0.25_e0.5__n9_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | 10.0 | +291,027 | +527,184 | +424,244 | +2,268 | 0.08 | 0.24 | 0.36 |
| 2x settled | n5_y2030_p0.5_e1__n7_y2025_p0.25_e1__n7_y2030_p0.25_e0.5__n9_y2035_p0.25_e0.5 | n7_y2025_p0.25_e1 | 5.0 | +291,027 | +263,592 | +160,882 | +1,134 | 0.17 | 0.47 | 0.71† |

**Readings:**
- **(i), the production convention: no cohort, no aggregate is carried by salvage.**
  - Ratios: 2× settled 0.075–0.226; 1× exit 0.153–0.419.
  - All determinate. The tightest is n9_y2035_p0.25_e0.5 at 1×: V − credit = 53,286 € against 3 n_V = 51,780 €.
- **(ii), (iii), (iv): none carried.**
  - Largest ratio 0.76 (1×, (iii), n7_y2030_p0.25_e1).
  - Indeterminate at 1× only: 1 under (ii), 1 under (iii), 3 under (iv); all are 2035 cohorts.
- **(v): one cohort carried**, n5_y2030_p1_e2 at 1× (ratio 1.10 against V cal, 1.17 eoy).
  - It is determinate on the signed null residual (|V − credit| = 14,698 € against 3 n_V = 14,084 €) but
    indeterminate on the Σ|Δ_b| variant.
  - 8 further 1× 2030 cohorts are > 1 only against the truncated V (flag).
  - 5 1× cohorts exceed 1 against the end-of-year V.
  - At 2× settled, none is carried; 2 are flagged against the truncated V (the n9/n7 2030 cohorts inside
    p1_e3.5 plans).
  - The 1× staged aggregate is 1.15 at L = 5 (V cal) and 0.58 at L = 10. It mixes 2030 and 2035 cohorts and is not
    attributable.
- **Resolution:**
  - 2× settled pairs: the scaled null residual is 0.1–5,720 €. It is ≤ 7 € on every pair against x0, and 5,720 €
    for the 2035 cohort against n5_y2030_p1_e3.5.
  - 1× exit pairs: 34–9,528 €.
  - On the 1× 2035 pairs, the 2030 null-year difference has the same sign throughout (−2,919 to −10,520 €). Every 1×
    pair shares the one x0 exit run, so this is that run's own offset, read as cross-run noise per the ruling.
- **Bias (ruling):** the margin is the (i) dispatch's, where wear is priced. It understates a free-wear margin, so
  "not carried" is conservative.

## Not confirmed

- **Every bound assumes the recorded (i) run is the (i) optimum** (ADMM stopping, local solutions). The bounds also
  use fixed-dispatch bars and e: a re-optimised run would have its own bars.
- **The (ii) lower bound** (Blocked 1) is my derivation; the ruling states only the upper bound against x0.
- **Paths after a departure are not followed** (v1's limitation stands). The decision-level restatement covers only
  the recorded run's comparisons, the changed picks, the ladder's best plan, the pool pairs and the branch.
- **2× exit-only late plans have no M1 pair** (searched: every 2× x0 evaluation is settled, in `pilot_ev_v1`; the
  phase uses the exit view of x0_i1, whose blocks are not captured at the exit read cycle). The same holds for the
  cohorts listed as unpaired (27; `late_cohort_check.unpaired`).
- **The scaling of the null residual and the end-of-year and truncation conventions** are my operational choices
  (Blocked 3); a different scaling changes only the ? markers.
- **Whether the (iv) flip should move the 2× result** (347 € beyond R against V_pair 1,386 €) is not a Worker
  question: the rule holds, and the numbers are above.
