# P5.15 S56 Sup-A: supplementary material v6, sections S1–S4 (input data and numerical settings) — Worker report, 2026-12-07

Zero solves. Every guard was armed before the first project import and verified at exactly 0 solves and 0 process
launches: the builder's own guard and the guards installed by `gen_supplement` and `p515_s56_expected_profiles`.
`pickle.load` and `pickle.loads` were blocked for the whole run and never called. The manuscript was read only.
`gen_supplement.py`, the v4 tables, production code and committed artefacts were not changed.

## Blocked on Planner

Nothing blocks the assembly. Three content decisions are for you; each fragment is correct as written.

1. **Flexible-load scenarios are not season-specific.** `network_data.generate_flexibility_profiles`
   (`network_data.py:370`) filters the `Flex` sheet by `Type` only, so every season's copula is fitted to the twelve
   base profiles of all four seasons pooled. The base profiles do differ between seasons (checked). Summed over 32
   loads, the ADN-level flexibility limits are almost identical across seasons and across the three scenarios (see the
   S3 flexibility figures). S3 states this in one sentence: "The copula of the flexible-load profile and limits is
   fitted to the base profiles of all four seasons together." Options:
   - (a) keep the sentence (recommended: it is what the instance contains);
   - (b) remove it and leave the fact to the CSV files.
   This is a production behaviour. It is reported, not fixed.
2. **S3 discloses that reactive-power flexibility is not offered.** Its limits are production's constant
   `EQUALITY_TOLERANCE` = 1e-5 p.u. (`network.py`, operational data update). This is the A5 array that the EV harness
   report linked to the −973 € reactive-flexibility line. Keep it (recommended: it is a data fact), or drop it.
3. **The wording of the tightened complementarity tolerance differs.**
   - Manuscript l.2104 (f836bf5): "Once the residual test is first satisfied … tighter interior-point complementarity
     tolerance."
   - Code (`_convergence_depth_tail_next_state`, `shared_resources_planning.py:8288`): the tolerance is switched on for
     each cycle that follows a cycle satisfying the test, and off otherwise.
   - S4 states the code's form: "in cycles following a cycle that satisfies the residual test".
   - The manuscript text is the author's to change; nothing in S4 contradicts it numerically.

The assembler needs three things (none is a decision):
- `\graphicspath{{parts/inputs/figures/}}` or equivalent, because the figures are included by bare file name;
- optionally, `\euro` in place of "EUR" (eurosym is not in the allowed package list);
- the CSV file names, if the README is to cite them. The fragments say only "provided as CSV files", so that no file
  name or path appears in the LaTeX.

## Changed

Commit: this report's commit (hash below in the hand-off). Files:
- `manuscript_review/supp6_inputs.py` (sha256 `5455953f…`). New builder. Deterministic.
- `manuscript_review/supplement_v6_build/parts/inputs/`:
  - `s1.tex`–`s4.tex`;
  - `figures/` (12 PDFs);
  - `csv/` (18 CSVs, 12.7 MB in total; the largest is `S3_adn_demand_scenarios.csv` at 10.7 MB);
  - `provenance.json`, `checks.json`;
  - `build_stdout.log`, `build_stderr.log` (0 bytes).

Launch (attached, both streams captured):
```
mkdir -p manuscript_review/supplement_v6_build/parts/inputs && \
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u manuscript_review/supp6_inputs.py \
  > manuscript_review/supplement_v6_build/parts/inputs/build_stdout.log \
  2> manuscript_review/supplement_v6_build/parts/inputs/build_stderr.log
```
Exit 0, 75/75 checks passed. The script refuses to start if another copy is running, and refuses a non-empty output
directory.

**Determinism.** Two scratch runs (`--out-dir` outside the repository) were byte-identical. After the last edits, the
canonical output was byte-identical to a further scratch run. The comparison covered all files except the logs,
including every PDF, `provenance.json` and `checks.json`.

**Instances used.** Every input is pinned, and the builder checks each pin.

| role | case file (sha256) | scenario checksum | read route |
|---|---|---|---|
| scenario set (3×3) | `instances_v1/SRP1__s56_srp1grid_3x3.json` (`71d34849…`) | `73d0a230…`, equal to `instance_record.json` and to the sp2x v2 spec's `/instance/derived_instance` | production read (`read_planning_from_derived_case`); capture hook at `_compute_scenario_metadata` |
| expected profiles | `…_3x3_ev.json` (`45e8e700…`) + profiles `…_ev_profiles.json` (`f48e9be5…`) | `0040b146…`, equal to the phase spec `600bbceb` pins at both depths and to `ev_instance_record.json` | production read with injection; `assert_ev_arrays` passes both at the checksum point and post_read with the pinned checksum |

The 5,352 injected expected arrays (of 7,728) are bitwise equal to `compute_means` of the scenario arrays, and
bitwise equal to the committed profiles file, which has the same key set. The 2,376 A5 arrays are kept as production
builds them.

## Found

### Sections, tables, figures

Tables are numbered S1–S4. Exactly four, so Sup-B's first table is S5, as the manuscript's "Table S5" requires
(checked). Numbers below are from the Tectonic compile.

| section | label | table / figure | caption (start) | printed rows × cols |
|---|---|---|---|---|
| S1 Market prices | `fig:supp-energy-prices` | Fig. S1 | Wholesale energy prices of the market scenarios, 2025 … | 2×2 seasons |
| | `fig:supp-flexibility-prices` | Fig. S2 | Data-based flexibility procurement prices … 2025 … | 2×2 |
| S2 Transmission network | `tab:supp-tn-generators` | Table S1 | Generators of the TN and installed capacity in each representative year. | 9 × 6 |
| | `fig:supp-tn-res` | Fig. S3 | Available TN wind and solar PV generation, 2025 … | 2×2 |
| S3 Distribution networks | `tab:supp-adn-res-generators` | Table S2 | RES generators of the ADNs and installed capacity … | 12 × 7 |
| | `tab:supp-adn-loads` | Table S3 | Flexible loads of the ADNs (identical in the three ADNs): bus and flexible-load ratio. | 11 × 11 (three blocks of load / bus / FL ratio [%]) |
| | `fig:supp-adn{5,7,9}-{res,demand,flexibility}` | Figs. S4–S12 | ADN at TN node k: available RES; total active and reactive demand; total upward and downward flexibility limits, 2025 … | 2×2 each |
| S4 Numerical settings | `tab:supp-numerical-settings` (longtable) | Table S4 | Numerical settings of the evaluations. Where the expected-profile evaluations and the evaluations under the scenario set differ, both values are given. | 34 data rows × 4 columns (symbol, setting, expected profiles, scenario set), 6 group rows |

In `provenance.json`, the S4 table's `n_cols` reads 3 because it counts the first row, which has a merged
value cell. The printed table has 4 columns.

**Every figure was regenerated; no earlier PDF was reused.** The earlier PDFs plot the ensemble mean ± std of an
older scenario configuration (100 scenarios, not the 3 used), with the y-label "€/MW", one file per season.
- Each new figure is one 2×2 PDF (subfigures are not in the allowed packages).
- Scenarios 1–3 are thin lines (dotted, dashed, dash-dotted) and the expected profile is a thick solid line.
- Each figure's provenance names its CSV and row filter.
- The figures follow the existing script style: HH:00 ticks every 4 h, x-limits 0–23, grid, tab10 colours.

**Rows reused unchanged.** Rows from the v5 supplement are checked equal to the v5 zip entries:
- base profiles (market, TN RES, ADN RES, ADN loads, ADN flexibility);
- loads;
- buses;
- branches;
- interface data.
They were obtained by calling `gen_supplement.build_appendices_B_D()`, all 11 entries. Two changes:
- the column `scenario` is renamed `base_profile`, so it is not confused with the model scenarios;
- the column `network` (a case-file name) is dropped.

The IEEE 33-bus bus and branch tables are CSV only. Printing them would push Sup-B's first table past S5.

**CSV files** (full precision, repr of the stored float; provenance per column):

| file | rows | content |
|---|---|---|
| S1_market_base_profiles | 24 | the data's three base profiles per price and season, 2025 |
| S1_market_growth_rates | 2 | 0.025 energy, 0.02 flexibility |
| S1_market_scenarios | 96 | 3 years × 4 days × 2 prices × (3 scenarios + expected), with probabilities |
| S2_tn_generators | 9 | conventional + RES generators, capacity 2025 / 2030 / 2035 |
| S2_tn_res_base_profiles | 24 | |
| S2_tn_res_scenarios | 288 | per generator, p.u. as stored + base_MVA |
| S3_adn_res_generators | 12 | |
| S3_adn_loads | 32 | FL ratio, Pc / Qc base per ADN |
| S3_adn_growth_rates | 6 | 0.0125 static, 0.03 flexible, each ADN |
| S3_adn_res / load / flexibility_base_profiles | 72 / 2,304 / 108 | |
| S3_ieee33_buses / branches / tn_connection | 33 / 82 / 3 | |
| S3_adn_res_scenarios | 576 | |
| S3_adn_demand_scenarios | 18,432 | pd, qd, flex up, flex down per load (p.u. as stored; downward negative) |
| S4_numerical_settings | 34 | plain-text form of Table S4 (sources in provenance) |

### S4: symbol → value → source

"same" means the expected-profile and scenario-set values are equal. File keys are JSON paths. `runtime` means the
value was read from the planning objects of both production reads.

| # | symbol | setting | value | source |
|---|---|---|---|---|
| 1 | | Solver | IPOPT 3.14.18 through Pyomo 6.9.5 (same) | sp2x spec `754cf849` `/ipopt/version`; runtime `pyomo.version` 6.9.5 |
| 2 | | Linear solver | MA97 network, MA57 agents, CoinHSL 2023.11.17 (same) | `case9/case33_*_params.json /solver/options/linear_solver`; `SRP1_ESS_Params.json` same key; `w159_closing_reads.json /c/c4/binary_archive` |
| 3 | | Network tol | 1e-5 (same) | case params `/solver/options/tol` (all four) |
| 4 | | Network acceptable | 1e-4 after 5 iterations (same) | `/solver/options/acceptable_tol`, `acceptable_iter` |
| 5 | | Network complementarity tolerance | TN 5e-4; DNs 1e-4, the solver default (same) | `case9_params.json /solver/options/compl_inf_tol`; no key in case33_*; `network.py:632` `IPOPT_DEFAULT_COMPL_INF_TOL` |
| 6 | | Tightened tolerance | 1e-6, all network models, in cycles following a cycle that satisfies the test (same) | phase spec `/harness/by_depth/{exit,settled}/configuration/convergence_depth_tail/{compl_inf_tol,enabled}`; sp2x `/tail/compl_inf_tol`, `/configuration/convergence_depth_tail`; `shared_resources_planning.py:8288` |
| 7 | | Iteration limit | 500 (same) | `network.py:559`, `shared_energy_storage_data.py:1263`; no params file overrides it |
| 8 | | Bound push / fraction | TN 1e-6; DNs 1e-5 (same) | case params `/solver/options/{bound_push,bound_frac,slack_bound_push,slack_bound_frac}` |
| 9 | | Agent tolerances | 1e-10; acceptable 1e-9 after 5 iterations (same) | `shared_energy_storage_data.py:1246` (`ESSO_TOL_OVERRIDES`), `:111`; ESS params `/solver/options/acceptable_iter` |
| 10 | | Retry | cold start on iteration-limit / infeasible / solver-error. TN: acceptable 1e-4 after 1 iteration. DNs: primary settings. Agents: acceptable 1e-9 after 1 iteration. Second cold retry with the adaptive barrier update (same) | `case9_params.json /solver/recovery_options`; case33 none or `{}`; ESS `/solver/recovery_options`; `network.py:976`, tier-2 line; `shared_energy_storage_data.py` recovery lines (file:line in provenance) |
| 11 | σ | Common objective scale | 93,635,360 (same) | `SRP1_params.json /admm/objective_scale` |
| 12 | w_{y,d} | Median block weight | 412.10751847261173 (same) | runtime `_compute_median_admm_block_weight` on both reads (equal) |
| 13 | κ^E | σ / median w | 227,210.9966521344 (same) | runtime; reproduces the tracked sp2x x0 `child_stdout.log` line `[ADMM ESSO AL SCALE] … al_scale_esso=2.272110e+05` exactly; `SRP1_params.json /admm/esso_al_scale` |
| 14 | S^ref | Reference converter rating | 2.5 MVA (same) | `SRP1_params.json /admm/shared_ess_reference_rating_mva` |
| 15 | R^I_i | Interface rating | node 5: 200 MVA (2 p.u.); node 7: 100 (1); node 9: 150 (1.5) (same) | runtime `get_interface_branch_rating()` on all 36 DN blocks; case33_k_{y}.json `/transformers/0/rating` |
| 16 | ρ^V, ρ^PF, ρ^E | Initial penalties | 0.0077, 0.198, 0.01. The expected-profile pilot for ε^F also used ×0.5 and ×2 | `SRP1_params.json /admm/rho/{v,pf,ess}/*`; pilot spec `92547279` `/init_variants/values` |
| 17 | | Balancing ratio | 5 (3 for decreasing ρ^PF) (same) | `/admm/penalty_update/*` |
| 18 | | Factor; bounds | 1.5; [1e-4, 1e4] (same) | same |
| 19 | | End of adaptation | per channel after 10 unchanged cycles; all at cycle 200 (same) | same |
| 20 | | Storage channel | held until its dual residual is below tolerance for 5 consecutive cycles (same) | `/admm/penalty_update/balancing_exempt_until/ess` |
| 21 | ε_abs, ε_rel | Residual tolerances | 1e-5, 1e-4 (same) | `/admm/tol/boyd/*` |
| 22 | | Stopping rule | expected profiles: 10 consecutive cycles (neighbour classification). Scenario set: not used | phase `/harness/required_consecutive_cycles`; sp2x `/entries/*/options/s56_certification_stop_disabled` |
| 23 | | Cycle limit | 300. Expected profiles: acceptance and reported evaluations with the stop disabled. Scenario set: all with the stop disabled | phase `/harness/by_depth/*/cap`, `/settled/entry_options/s56_settled_stop_disabled`; sp2x `/cap` |
| 24 | | Anderson type-II | expected profiles: memory 5, regularization 1e-10, history kept on rejection. Scenario set: not used | phase `/…/case_file_anderson_acceleration/*`; sp2x `/aa/statement` ("FORCES AA OFF") |
| 25 | R, ε^F | Resolution; error allowance | 10 kEUR; 17.49 kEUR. Scenario set: 10 kEUR; ε^F not used | phase `/policy/R`, `/policy/e_ev`; `sp_compare.json /class_at_R/R` |
| 26 | τ^Cl | Acceptance limits | 12.5 kW; 1e-5 MW / MVAr; τ^Cl = 1e-5 p.u. of the 100 MVA block base. Scenario set: not applied | phase `/mapping/{interface_p_ceiling_mw,esso_slack_tol,tau_cl_pu}`; `sp_compare.json /class_at_R/not_computable` |
| 27 | ε^C | Complementarity tolerance | 1e-4 (same) | `definitions.py:92` (= `SMALL_TOLERANCE`, :91); `model_construction_helpers.py:963`; `shared_energy_storage_data.py:2055` |
| 28 | ε^Cl | Closure-slack bound | 0.05 (plus 1e-5 p.u.) (same) | `model_construction_helpers.py:410, 1231`; `definitions.py:90` |
| 29 | c^Cl | Closure-slack price | 1,000 EUR/MWh (same) | `definitions.py:58`; `model_construction_helpers.py:2443` (× baseMVA); case params `/slacks/shared_ess/day_balance` true |
| 30 | c^σ | Agent slack penalty | 10,000 per MW / MVAr and interval (same) | phase `/harness/by_depth/{exit,settled}/entry_options/s56_esso_slack_penalty`; sp2x `/entries/*/options/s56_esso_slack_penalty`; `shared_energy_storage_data.py` (`getattr(…, PENALTY_ESSO_SLACK)`) |
| 31 | ε^E | Throughput weight | 1e-5 (same) | `definitions.py:74`; `shared_energy_storage_data.py:905` |
| 32 | ω_s | Scenarios | expected profiles: 1. Scenario set: 3 × 3, ω_s = 1/9 | `build_instances.json /gates/c_blocks_probabilities/pair_probability_value`; the two case files |
| 33 | | Interface channels | expected profiles: voltage; P / Q exchange. Scenario set: voltage per scenario; P / Q commitment; P / Q deviation per scenario; scenario terms ω_s-weighted | sp2x `/options_common/interface_coupling`; `shared_resources_planning.py:4440` |
| 34 | | Interface penalties | scenario set: the same ρ^V / ρ^PF for all terms; one adaptation per channel on r² = r̄² + Σ ω_s r_s² | sp2x `/options_common/interface_coupling`; `shared_resources_planning.py:4742, 8011` |

**Cross-checks that hold:**
- The RES capacities sum exactly to the manuscript's `tab:res_capacity_summary`: 8 network–technology rows × 3 years.
- Market growth is 2.50 % / 2.00 % and ADN growth 1.25 % / 3.00 %, as in Section 3.
- The TN table equals the generators production built: bus, type and capacity in every year.
- Both reads carry identical ADMM, network-solver and agent-solver parameters.

### Compile test

The wrapper is a throwaway in the scratchpad, not committed: `article`, the 8 allowed packages and the three
`\renewcommand`s.
- Tectonic 0.17.0: exit 0; 0 `!` errors; 0 undefined references.
- Labels resolve to Tables S1–S4 and Figures S1–S12; the TeX text contains no hard-coded "S1" or "Table S".
- The only TeX warning is an overfull box of 2.24 pt in an S1 paragraph, caused by the explicit hyphen in
  "probability-weighted". It depends on the class.
- The S3 load table first overflowed by 72 pt. It was fixed (two-line header, `\small`, `\tabcolsep` 4 pt).
- Longtable columns are ragged-right via `array`.
- S1–S3 end with `\clearpage`, so their floats print before the next section.

### Terminology check

Built into the builder (`scan_text`); 0 hits. It scans:
- the four `.tex` files;
- every CSV header;
- every non-numeric CSV cell;
- every column description in `provenance.json`.

It looks for:
- plan codes (`n\d+_y\d{4}`);
- hex keys or hashes of 8 or more characters;
- file paths and file extensions;
- function and private names;
- the words Addendum, ruling, W\d\d, spec, phase2x, P5.15, S56, Expert, Planner;
- ESSO, SRP1, case9 / case33, EV, SP, AA, x0, DSO\d;
- internal option names.

### Manuscript references

Each manuscript reference is provided as follows (manuscript at the clone's current HEAD, see Not confirmed):

| manuscript (f836bf5) | promises | provided |
|---|---|---|
| l.1234–1235 (S2, S3) | generator locations, individual capacities, 2025 TN RES profiles; ADN generation, demand and flexibility profiles and FL ratios | Tables S1–S3, Figs. S3–S12, CSVs |
| l.1242 (S1) | seasonal price profiles | Figs. S1–S2, CSVs |
| l.1255 → A.6 | numerical settings for storage operation | S4, "Storage-model numerical settings" group |
| l.2196–2197 (A.6) | solver tolerances, normalization factors, coordination parameters, storage-model numerical settings | Table S4 |
| l.1332 | Table S5 (Sup-B) | the numbering is preserved by exactly four tables here |

Nothing promised is missing.

### Other findings (no action needed unless you decide otherwise)

- **The brief's EV checksum "d0d3a600" is not the one the runs used.** It belongs to the five-block EV twin
  (`P5_15_S56_EV_HARNESS_REPORT.md`; input audit A). The phase used `0040b146…`, which is the value pinned in phase
  spec `600bbceb` and used here.
- **The manuscript clone moved from 15a7c1d to f836bf5 during this task.** I did not pull. The builder read
  `main.tex` at f836bf5 (sha256 `37281534…`, recorded in provenance) only to cross-check `tab:res_capacity_summary`,
  which is identical in both versions.
  - f836bf5 also renames the aging rows to "Cycling and calendar aging / Cycling aging only / No aging". I had noted
    a mismatch at 15a7c1d; it is resolved.
  - f836bf5 adds a Data-availability statement promising "machine-readable data files and a hash inventory of every
    file". The CSVs and the per-file sha256 in `provenance.json` serve that statement; the assembled inventory is the
    assembler's.
- **The KDE "bandwidth" 0.10 is scipy's bandwidth factor** (`CustomGaussianKDE.set_bandwidth(bw_method=…)`). The
  fragments say "bandwidth factor 0.10".
- **The TSO proximal term is zero** (`proximal_regularization.tso` tied_to_rho, tau 0.0). It is not in S4 because
  the manuscript has no such term; this was checked, not disclosed.
- **"EUR" is used instead of "€" throughout**, because eurosym is not allowed.
- **The TN workbook carries its own growth factors** (Load 0.010, Flexible Load 0.025). They do not matter: the TN's
  only loads are the ADN interfaces, which production zeroes after the read. The supplement does not mention them.

## Not confirmed

- **The unit of c^σ and ε^E** ("per MW or MVAr and interval"; "per MW of charging or discharging and interval")
  rests on the agent docstring at `shared_energy_storage_data.py:1978` ("MW / MVAr / MWh") and on the manuscript's
  10⁻⁵ MW / MVAr slack limit. I did not trace the agent's variable scaling end to end.
- **Pyomo 6.9.5 is the canonical environment's version today.** No run record pins it directly (as in
  `P5_15_S56_MS_CONFIG_FACTS_REPORT.md`).
- **The IPOPT default compl_inf_tol of 1e-4 is production's constant** `network.IPOPT_DEFAULT_COMPL_INF_TOL`. I did
  not run the IPOPT binary. Earlier stages checked it with `--print-options` (W163).
- **The fragments were compiled in `article` only, not in the journal class or the final assembly.** Float placement
  and widths there were not checked.
- **I did not read the scenario-set runs' per-cycle logs** to confirm that acceleration stayed off. That rests on the
  sp2x spec statement and the production rule it cites.
