# P5.15 S56 — manuscript pass, task Q-B: configuration and code facts (items 2, 4, 5, 7a–c, 7f, 8)

Read-only. No solves were run, no code was changed, and no artefact was overwritten. Answers come from code, frozen
specs and committed records; a prose report is cited only beside the record it summarises.

## Blocked on Planner

None for this task. Three findings below need a Planner reading before the manuscript text is fixed:

1. **Item 2 / 8: the physical gates were not applied to every reported evaluation.** They apply only at the settled
   depth, so they were applied to every 300-cycle EV evaluation. They were not applied to the 44 exit-depth EV
   evaluations, which carry the screen and ladder classifications, or to the three SP evaluations. The manuscript
   wording "applied to every reported evaluation, EV and SP" is therefore **corrected**, not confirmed.
2. **Unexpected finding U1 (SP, not gated).** In all three SP runs, the per-scenario TSO–DSO active-power mismatch,
   recorded by production every cycle, is **110–124 kW at cycle 300** and never fell to 12.5 kW in any cycle. That is
   about 9–10× the 12.5 kW limit the manuscript states "per interface and scenario". It was flat from cycle 1: the run
   minima are 110.11, 110.15 and 120.92 kW. I did not diagnose it.
3. **Item 7b.** The manuscript's freezing rule ("frozen at the first residual-test pass") is not the coded rule; the
   coded rule and measured cycles are below.

## Changed

- `P5_15_S56_MS_CONFIG_FACTS_REPORT.md` (this file) is the only file committed.
- Code basis: line numbers are cited at HEAD `ac194b17`. Its production files (`shared_resources_planning.py`,
  `admm_parameters.py`, `network_data.py`, `network.py`, `shared_energy_storage_data.py`,
  `model_construction_helpers.py`, `definitions.py`, `p515_s44_campaign_harness.py`, `p515_s56_search_driver.py`) are
  byte-identical (sha256) to the code pins of SP spec `frozen_sp2x_spec_v2_754cf849.json` (code commit `2ab16912`).
- Scratch only (not committed): a read-only scan of all 110 evaluation records under the families below.

**Scope of "reported evaluations".** 110 `evaluation_record.json` files were scanned:

| family | records |
|---|---|
| `pilot_ev_v1` | 7 (K = 300) |
| `phase2x_ev_v2` | 21 exit + 20 settled |
| `phase2x_ev_v3` | 11 settled |
| `phase1x_ev_v1` | 23 exit + 3 settled |
| `phase1x_ev_confirm_v1` | 5 settled |
| `ladder_1p5x_v1` | 5 settled |
| `ladder_3x_v1` | 5 settled |
| `phase2x_notv_v1` | 5 settled |
| `degr_ladder_2x_v1` | 2 (K = 300) |
| `sp2x_v1` | 3 (K = 300) |

`phase2x_ev_v1` holds no evaluation records. All paths are under `data/SRP1/Results/P515S56/`.

**What the scan computed, per record:**
- `aa_per_cycle.jsonl`: the count of `aa_enabled` values, and the number of cycles with `aa_accepted` true.
- `per_cycle_record.jsonl`:
  - the count of `interface_coupling_aa_forced_off`;
  - the first cycle with `rho_freeze_active` true;
  - per channel, the first cycle whose `rho_<c>_action` contains "frozen";
  - the last cycle with an `increased` or `decreased` action;
  - the first cycle with `cycle_convergence` true.
- `s56_cost_breakdown.json` `exit_certificate_e6.network.closure_slack_max_mwh`, and whether `s56_pricing_terminal.json`
  exists.
- The launch record's `records[].summary.gates`, `closure_max_abs_net_mwh`, `esso_slack_max_abs_net` and
  `interface_max_abs.dP_mw`.

## Found

### Item 2 — network closure-slack gate (τ_cl = 1e-5 p.u. of the block base): **corrected**

**The gate as coded.**
- Threshold: `MAPPING_PARAMETERS['tau_cl_pu'] = 1e-5` (`p515_s56_search_driver.py:660-666`). It is anchored to
  `definitions.EQUALITY_TOLERANCE = 1e-5` (`definitions.py:90`; anchor check `p515_s56_search_driver.py:1136`).
- Frozen in every phase spec as `mapping.tau_cl_pu = 1e-05`, e.g. `phase2x_ev_v3/phase_spec_600bbceb.json` and pilot spec
  `pilot_ev_v1/pilot_spec_92547279.json`.
- Quantity: max over active closure rows that have a slack pair of |slack_up − slack_down|, in p.u. of energy on the
  block `base_mva` (`p515_s56_search_driver.py:935-951`).
- The base is 100 MVA in every block (pricing capture `closure[].base_mva`), so 1e-5 p.u. = 1e-3 MWh.
- Gate: `gates['network_closure_slack_le_tau_cl']` (`p515_s56_search_driver.py:1077`).

**Where it applies.** Only in the **settled** branch of `map_record`. The exit branch (`:1031-1046`) returns no gates.
The inputs come from `s56_pricing_terminal.json`, which is written only when the pricing capture key is set: settled
runs, the pilot and the degradation ladder.

| run family | gate evaluated? | record field | result |
|---|---|---|---|
| pilot_ev_v1 (7) | yes | `pilot_ev_v1_report_eval/report_eval.json` `runs.*.gates.network_closure_slack_le_tau_cl` | 7/7 true; max 3.04e-11 MWh |
| phase2x_ev_v2 settled (20) | yes | `phase2x_ev_v2/launches/launch_*.json` `records[].summary.gates` | 20/20 true; max 3.07e-11 MWh |
| phase2x_ev_v3 settled (11) | yes | same, `phase2x_ev_v3` | 11/11 true; max 7.31e-10 MWh |
| phase1x_ev_v1 settled (3) / confirm (5) | yes | same | 8/8 true; max 2.82e-11 MWh |
| ladder 1.5× (5) / 3× (5) / no-TV (5) | yes | same | 15/15 true; max 3.05e-11 MWh |
| degr_ladder_2x (2 runs + cached rows) | yes | `degr_ladder_2x_eval_v2/degr_ladder_eval.json` `rows[].summary.gates`, `x0.summary.gates` | all true; max 2.94e-11 MWh |
| **phase2x_ev_v2 exit (21), phase1x_ev_v1 exit (23)** | **no** (exit view has no gates; no pricing file) | recorded, not gated: `s56_cost_breakdown.json` `exit_certificate_e6.network.closure_slack_max_mwh` | 0.0 on all 44 |
| **SP (3)** | **no** | `sp2x_v1/eval_*/sp_eval.json` and `compare_*/sp_compare.json`: `not_computable: ["PR","G","A","gates (settled view refuses SP dirs: no s56_pricing_terminal.json)"]`; evaluator docstring `p515_s56_sp_eval.py:21-23` | recorded, not gated: E6 `closure_slack_max_mwh` 0.0 on all three |

**Caveat on the E6 field.** E6 is `model_construction_helpers.shared_ess_network_closure_slack_max`
(`:1157-1179`), floored at 0 by `p515_s44_campaign_harness.py:2586-2600`.
- It is the max of the **signed** slack values, not |up − down|.
- The solved slacks sit at about −1e-8 (the IPOPT bound relaxation): e.g. `slack_up_pu` and `slack_down_pu` are both in
  [−9.9992e-9, −9.9989e-9] in `phase2x_ev_v3 …186b76137b972b49…/s56_pricing_terminal.json`. So E6 reads 0.0 where the
  gate's quantity is about 3e-11 MWh.
- E6 shows that no slack is positive. It is not the gated quantity.
- On SP it covers every scenario: 54 entries per TSO block and 18 per DSO block, i.e. units × 9 (s_m, s_o) × {up, down}.

**Discrepancy with the question.** "Applied to every reported evaluation, EV and SP" holds only for the settled-depth
(300-cycle) EV evaluations. It does not hold for the 44 exit-depth EV evaluations: the screen and ladder rows read at
exit, which feed the marginal-value tables. It does not hold for the three SP evaluations either.

### Item 4 — per-scenario deviation and voltage channels: same penalties and adaptation? **confirmed** (with stated qualifications)

Production `_wire_per_scenario_interface_coupling` (`shared_resources_planning.py:4440-4583`) builds the SP options
(`COUPLING_V1_NOQ` = per-scenario coupling, `per_scenario_voltage_mode 'per_scenario'`, `row18_charge_reactive False`;
`p515_s56_coupling_gates.py:141`; SP spec `options_common.interface_coupling`; in-child
`interface_coupling_applied_in_child.in_force` in each SP record).

**Penalties.**
- The deviation P and Q terms use the block's own `rho_pf` Param, and the V term its `rho_v` Param (`:4525`, `:4562`).
  These are the same mutable Params as the expectation channel's terms (`:5889-5896`, `:6168-6176`).
- Normalisation is the same: P and Q are divided by the interface rating, V is not normalised.
- The TSO proximal term on the deviations uses the same `prox_gamma_v` / `prox_gamma_pf` (`:4528-4532`).
- The deviation terms are ω_s-weighted.
- The dual step `mu_s += rho (d^T_s − d^D_s)/R` reads the same `rho_v` / `rho_pf` (`:4700-4719`).

**Adaptation.**
- The deviation channel's ω-weighted Boyd sums are added into the PF and V group sums
  (`_interface_deviation_boyd_sumsq`, `:4742-4790`, pooled at `:8011-8021`).
- `_update_admm_penalties` applies one factor per group (v, pf, ess) to `rho_v` / `rho_pf` on every TSO and DSO block
  (`:9117-9160`), with one freeze state per group.
- So expectation and deviation share the same rho, the same adaptation decision and the same freeze.
- The production docstring states this design (`:4336-4341`).

**Run evidence.** The SP per-cycle records carry one `rho_v_after` / `rho_pf_after` per cycle beside the
`boyd_{pf,v}_{r,s}_deviation_part` fields (e.g. `sp2x_v1/campaign_s56sp2x_v2_n5_y2030_p1_e4/evals/14a5…/per_cycle_record.jsonl`).
The child log prints `Per-scenario interface coupling WIRED: 9 scenarios, channels ['p', 'q', 'v'], voltage mode
'per_scenario', row 18 Q charge False; TSO proximal on deviations True.`

**Qualifications.**
- The EV runs have no deviation channel: one scenario, so the coupling is inert (`:4406-4413`).
- Anderson acceleration is forced off on SP (item 7a), so the SP adaptation runs without AA.
- With `gamma_policy 'tied_to_rho'` and `tau 0.0` (`data/SRP1/SRP1_params.json`), the TSO proximal γ is reset to 0 at
  every penalty update. This affects both channels equally.

### Item 5 — scenario probabilities: **confirmed** (1/3, 1/3, 1/9), plus one distinction the manuscript should make

**Operation scenarios: 1/3 each.**
- `network_data.py:192`: `prob_operation_scenarios = [1/num_oper_scenarios] * num_oper_scenarios`, on every TSO and DSO
  block.
- The Excel-reading alternative `network.py:1245-1262` has no caller. Searched: every `*.py` in the repository root,
  excluding `.claude/worktrees/`.

**Market (price) scenarios: 1/3 each.**
- `shared_resources_planning.py:9915` sets `prob_market_scenarios[year] = [1/num_market_scenarios] * n`.
- It is pushed to every TSO and DSO block at `:9718-9720` and `:9761-9763`.

**Joint scenario: 1/9.**
- ω = p_m · p_o for every (s_m, s_o) of the 3 × 3 product (`:4404`, `:4465-4479`). The DSO weights are asserted equal to
  the TSO's.
- TN and DN operation scenarios share the index s_o.

**SP instance.**
- Case `instances_v1/SRP1__s56_srp1grid_3x3.json` (sha 71d34849…): `NumMarketScenarios 3`, `num_operation_scenarios 3` for
  case9 and case33_1/2/3.
- The build gate `instances_v1/build_instances.json` `gates.c_blocks_probabilities` reads:
  - market [1/3, 1/3, 1/3] in 2025, 2030 and 2035;
  - 432 pairs checked (48 blocks × 9), every one 0.1111…;
  - `pairs_not_one_ninth = []`; sum = 1.0000000000000002.
- The SP spec `frozen_sp2x_spec_v2_754cf849.json` pins this case hash.

**Distinction: the investment-cost scenarios are not 1/3.**
- `data/SRP1/SharedESS/SRP1_ESS.xlsx` (sha e17bd588…), sheet `Scenarios`: `('numScenarios', 3, 0.35, 0.55, 0.1)`.
- It is read into `shared_ess_data.prob_market_scenarios` (`shared_energy_storage_data.py:2163`). This overwrites the
  1/3 vector pushed at `shared_resources_planning.py:9792`, inside the ESS data only.
- These weights enter:
  - the expected investment cost I(x) (`shared_resources_planning.py:2278-2282`; phase spec
    `instance.lattice.prob_market = [0.35, 0.55, 0.1]`);
  - the salvage credit's expected unit energy cost (`shared_energy_storage_data.py:987`, `:1089-1093`).
- They never enter operation (`_expected_market_price` docstring, `shared_resources_planning.py:1061-1063`).

**EV twin.** One market and one operation scenario, probability 1. The profiles are the probability-weighted means
(phase spec `harness.by_depth.*.configuration.derived_instance.changes_vs_source`).

### Item 7a — Anderson acceleration in the EV runs: **confirmed on** (EV); **off** in SP

- Declaration in every EV phase, pilot and degradation spec: `case_file_anderson_acceleration = {enabled: true,
  memory: 5, regularization: 1e-10, reject_policy: keep_memory}`, `overrides {}`. This matches
  `data/SRP1/SRP1_params.json` `admm.anderson_acceleration`.
- **EV, all 107 records** (pilot, 2× v2/v3, 1× and confirmations, ladders, no-TV, degradation):
  - `anderson_acceleration_effective_in_child.enabled = true` and `configuration_checks_in_child.anderson_acceleration_*`
    true;
  - `aa_per_cycle.jsonl` has `aa_enabled = true` on **every** cycle run (79–300 lines per record);
  - AA steps accepted on 28–74 cycles per run.
- **SP, 3 records:**
  - `aa_enabled = false` and `interface_coupling_aa_forced_off = true` on all 300 cycles of each run;
  - production forces AA off under the coupling (`shared_resources_planning.py:3093-3104`); SP spec `aa.statement`.
- This agrees with the T4 note 4 wording in `manuscript_tables_v4/tables.md:106`.

### Item 7b — penalties frozen at the first residual-test pass in the 300-cycle runs? **corrected**

**Coded rule** (`data/SRP1/SRP1_params.json` `admm.penalty_update`, applied by `_update_admm_penalties`,
`shared_resources_planning.py:8900-9112`):
- residual balancing every cycle: ×1.5 or ÷1.5; balance ratios 5 and 3 (PF decrease); clamp [1e-4, 1e4];
- **per-channel freeze after 10 consecutive unchanged cycles**, once that channel has changed at least once
  (`freeze_after_unchanged_cycles: 10`);
- a global **backstop at cycle 200** (`freeze_backstop_cycle: 200`);
- the **ESS channel exempt** (rho fixed) until its Boyd dual ratio is < 1 for 5 consecutive cycles
  (`balancing_exempt_until`).

Every record's `configuration_checks_in_child` holds `freeze_after_unchanged_cycles_is_10`, `freeze_backstop_cycle_is_200`,
`balancing_exempt_until_matches_D` and `balancing_exempt_channels_empty`, all true.

There is **no rule tied to the residual test**. The first residual-test pass is the first cycle with
`cycle_convergence = boyd_all_pass and local_solves_ok` (`:3469`).

**Measured** (per-cycle records; all-frozen = `rho_freeze_active`):

| family | all-frozen from cycle | last rho change | first residual-test pass |
|---|---|---|---|
| pilot (K 300) | 26–187 | 16–177 | 100–134 |
| 2× v2 exit / settled | 21–35 / 25–55 | 11–25 / 15–45 | 110–176 |
| 2× v3 settled | 27–29 | 17–19 | 114–121 |
| 1× exit / settled / confirm | 21–35 / 26–27 / 21–28 | 11–25 / 16–17 / 11–18 | 70–79 / 73–76 / 74–75 |
| ladder 1.5× / 3× / no-TV | 27–57 / 26–44 / 31–36 | 17–47 / 16–34 / 21–26 | 84–89 / 91–115 / 116–145 |
| degradation ladder | 25–26 | 15–16 | 114–115 |
| SP | 26–40 | 16–30 | 179–211 |

- V and PF froze at cycles 13–24.
- The backstop label never appears in any record.
- In **109 of 110** runs every penalty was frozen before the first pass.
- **Exception:** the pilot run `pilot_ev_v1/launches/launch_001/evals/830a6306e0c27969_x0_i2`. It first passed at
  cycle 134. Its ESS rho then changed at cycles 140–177, and it froze from cycle 188.

### Item 7c — cycle limit of the stopping-rule (exit) evaluations: **corrected — 300, not 500**

- `PHASE_EXIT_CAP = 300` (`p515_s56_search_driver.py:2566`).
- `harness.by_depth.exit.cap = 300` in all eight launched phase specs: 2× v1–v3, 1×, 1× confirm, ladders 1.5× and 3×,
  no-TV.
- Production default `admm.num_max_iters = 300` (`SRP1_params.json`). The harness overrides it to the spec cap, and
  `num_max_iters_is_spec_cap` is true in every record.
- Settled, pilot and SP runs also use K = 300 (stop disabled).
- No exit run reached the cap. They certified at cycles 119–185 (2×) and 79–88 (1×); `certification_cycle` field.
- A cap of 500 appears only in synthetic test configurations (`phase1x_confirm_tests_v1/c3/*_test_config.json` and
  `c4/*_test_config.json`, stub oracle; `p515_s56_phase1x_confirm_tests.py:3`). It appears in no launched spec.
  Searched: every JSON under `data/SRP1/Results/P515S56`.

### Item 7f — IPOPT / Pyomo / HSL versions: **confirmed (IPOPT, linear solvers); Pyomo and HSL from the environment only**

**IPOPT, from the run logs.**
- Every IPOPT banner in the logs of all reported runs reads **"This is Ipopt version 3.14.18"**:
  - EV: `data/SRP1/Results/P56A/evals/p515s44_s56{pilot_ev_v1,phase2x_ev_v2,phase2x_ev_v3,phase1x_ev_v1,phase1x_ev_confirm_v1,ladder_1p5x_v1,ladder_3x_v1,phase2x_notv_v1,degr_ladder_2x_v1}_l*_run/logs`, 105 run dirs;
  - SP: `/Users/micaelsimoes/Projects/s56_sp_clone_6b73641b/data/SRP1/Results/P56A/evals/p515s44_s56sp2x_v2_*_run/logs`.
- Linear solvers: **ma97** for the network (TSO/DSO) solves, e.g. 421,219 banners in 2× v2 and about 14,450 per SP run.
  **ma57** for the ESSO solves, e.g. 26,316 in 2× v2 and 903 per SP run.
- No other version or solver appears.
- The configured solvers match: `data/SRP1/case9/case9_params.json:40` and `case33_{1,2,3}_params.json:40`
  `linear_solver ma97`; `SharedESS/SRP1_ESS_Params.json:37` `ma57`.
- Every record has `nlp_solver_path_in_child = /usr/local/bin/ipopt`.

**IPOPT, from the binary.** `/usr/local/bin/ipopt --version`: `Ipopt 3.14.18 (aarch64-apple-darwin24.5.0), ASL(20241111)`.
The SP spec `ipopt` key records the same string, with binary sha256 b316abbe….

**HSL.** `/usr/local/lib/libcoinhsl.2.dylib` is linked by `libipopt.3.dylib`. It contains `hsl_ma97` and `ma57`.
`COINHSL_VERSION "2.2.3"` (`/usr/local/include/coin-or/hsl/CoinHslConfig.h`; `/usr/local/lib/pkgconfig/coinhsl.pc`
`Version: 2.2.3`, ThirdParty-HSL); dylib current version 5.5.0. No HSL source-archive date is recorded (see Not confirmed).

**Pyomo 6.9.5, Python 3.11.11 (conda-forge).**
- Read from the canonical interpreter `/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python` (`pyomo.__version__`,
  `pip list`). Its `pyomo-6.9.5.dist-info` is dated 2026-09-09, before every S56 run.
- Not recorded per run (see Not confirmed). The Python version is in the SP spec `interpreter.version`.

**Discrepancy.** `/usr/local/lib/pkgconfig/ipopt.pc` says `Version: 3.14.20` (file dated 2026-05-26). The binary,
`libipopt.3.dylib` ("This is Ipopt version 3.14.18…") and every run log say 3.14.18. The `.pc` file is not what ran.

### Item 8 — ε^F (e_EV) rule and value; the three physical limits as gated: **value confirmed; rule corrected (wording); limits corrected for SP**

**The rule.** Frozen in pilot spec `pilot_ev_v1/pilot_spec_92547279.json` (sha 92547279…) `rules.e_EV`, and implemented
at `p515_s56_search_driver.py:1377-1379, 1786-1796` (the max at `:1794`):
- **e_EV = max(2 × max pair offset at K_EV, dF_exit spread over the 3 × 3 unit−x0 combinations, max bar sum).**
- Pair offset = |dF_exit − dF_set|, with dF_set read at **K_EV = 175**, not at 300.

**The value.** `pilot_ev_v1_result_r2/pilot_result.json` (sha c49ac8a0…; commit `1198d570`):
- `e_EV = 17,494.04935669899` €;
- terms: 2 × max offset = **17,494.05** (binding), dF_exit spread = 14,215.22, max bar sum = 13,811.32;
- `max_pair_offset = 8,747.02` € on the pair unit_i2 − x0_i3 (dF_exit −12,395.46; dF_set −21,142.48).

**The 15 pairs** are 9 unit−x0, 3 staged−x0 and 3 staged−unit.

| pair | dF_exit | dF_set (K 175) | offset |
|---|---|---|---|
| unit_i1 − x0_i1 | −20,932.80 | −20,927.69 | 5.10 |
| unit_i2 − x0_i1 | −15,703.90 | −20,481.00 | 4,777.10 |
| unit_i3 − x0_i1 | −26,610.67 | −20,831.35 | 5,779.32 |
| unit_i1 − x0_i2 | −19,385.12 | −22,176.26 | 2,791.15 |
| unit_i2 − x0_i2 | −14,156.22 | −21,729.57 | 7,573.35 |
| unit_i3 − x0_i2 | −25,062.99 | −22,079.92 | 2,983.07 |
| unit_i1 − x0_i3 | −17,624.35 | −21,589.18 | 3,964.82 |
| **unit_i2 − x0_i3** | −12,395.46 | −21,142.48 | **8,747.02** |
| unit_i3 − x0_i3 | −23,302.23 | −21,492.84 | 1,809.39 |
| staged_i1 − x0_i1 | −32,413.94 | −31,559.99 | 853.95 |
| staged_i1 − x0_i2 | −30,866.26 | −32,808.56 | 1,942.30 |
| staged_i1 − x0_i3 | −29,105.50 | −32,221.47 | 3,115.97 |
| staged_i1 − unit_i1 | −11,481.14 | −10,632.29 | 848.85 |
| staged_i1 − unit_i2 | −16,710.04 | −11,078.99 | 5,631.05 |
| staged_i1 − unit_i3 | −5,803.27 | −10,728.63 | 4,925.37 |

**Use.**
- Policy key `e_ev = 17494.04935669899` in phase specs 2× v2/v3, 1×, 1× confirm, ladders and no-TV.
- Classification: e = max(e_EV, bar_x + bar_x0) (`p515_s56_search_policy.py:825-827`).
- At 1×, e_EV is carried over from the 2× pilot (Planner decision D1, `p515_s56_search_driver.py:3041`).
- SP: reported, not tested (SP spec `comparability`).

**Discrepancy with the draft wording.** "Twice the largest exit-vs-settled pair offset over the 15 pilot pairs" gives the
correct value, because that term binds. The frozen rule is a max of three terms, and the "settled" side is K_EV = 175.

**The three physical limits as coded** (`MAPPING_PARAMETERS`, `p515_s56_search_driver.py:660-666`; gates at `:1073-1079`;
frozen in each spec's `mapping`):

| limit (manuscript) | coded quantity and threshold | EV | SP |
|---|---|---|---|
| 12.5 kW per interface and scenario | `interface_p_ceiling_mw = 0.0125`: max over interfaces, blocks and hours of \|P_tso − P_dso\| on the captured interface consensus copies (P only; Q and V reported) (`:887-892`) | settled depth only; one scenario | **not gated**. Production records the per-scenario mismatch dP_s = P^T_s − P^D_s (`shared_resources_planning.py:4800-4840`, `scenario_mismatch_p_max_mw`): **110.1–124.4 kW at cycle 300** in all three runs (U1) |
| ESSO slack 1e-5 MW / MVAr | `esso_slack_tol = 1e-5` on max \|s_up − s_down\| per element, P (MW) and Q (MVAr) (`:923-934`) | settled depth only | **not gated**. The ESSO slacks have no scenario index ((y, d, p), 288 per node; `p515_s56_cohort_diagnostics.esso_slacks`); E6 `max_net_abs` ≤ 5.8e-16 in all three runs |
| closure 1e-5 p.u. | `tau_cl_pu = 1e-5` on max \|slack_up − slack_down\| p.u. of energy on base 100 MVA (= 1e-3 MWh) | settled depth only | **not gated**. E6 (signed max, per scenario) 0.0 (item 2) |

**Observed on the gated EV evaluations** (maxima over all settled summaries):
- dP 8.6 kW (`phase2x_notv_v1`; 8.4 kW in 2× v2);
- ESSO |s_up − s_down| 1.29e-15;
- closure 7.31e-10 MWh;
- every closure, ESSO-slack and interface gate true.

**Which limits are per scenario on the SP path.** None is gated on SP. Only the closure slack (E6, per (unit, s_m, s_o))
and the interface mismatch (per (s_m, s_o)) are recorded per scenario. The ESSO slack is scenario-independent by
construction.

## Unexpected findings

- **U1 — SP per-scenario P mismatch about 9–10× the stated 12.5 kW limit, flat from cycle 1.**
  - Field `scenario_mismatch_p_max_mw` (production, `shared_resources_planning.py:4815-4823`: |pc_adn·S_T − pg_adn·S_D|
    per (s_m, s_o, t)).
  - At cycle 300: x0 110.14 kW, n5_y2030_p1_e4 124.37 kW, n7_y2025_p0.25_e1 110.15 kW. The ω-RMS is 2.6–3.8 kW. The
    largest values are at DN 5 every time.
  - Minimum over all 300 cycles: 110.11 / 120.92 / 110.15 kW. Cycles ≤ 12.5 kW: 0 in each run.
  - Q max 0.4–0.8 kVAr; V max 3–6e-5 p.u.
  - Source: the three tracked `sp2x_v1/campaign_s56sp2x_v2_*/evals/*/per_cycle_record.jsonl`.
  - Not mentioned in `P5_15_S56_SP*.md` (searched for "mismatch", "12.5", "0.0125").
  - Not diagnosed. Because the value is flat from cycle 1, it may be structural rather than ADMM slack. That is a
    hypothesis only.
- **U2 — the E6 closure field is not the gate's quantity.** It reports the signed max (item 2 caveat). Reading "0.0" as
  "zero slack" is exact only in the sense that no slack is positive.
- **U3 — `ipopt.pc` says 3.14.20; the 3.14.18 binary is what ran** (item 7f).
- Already handled, listed for completeness: three `phase2x_ev_v2` settled summaries have
  `solve_profile_identity_holds = false` under mapping v1 (launches 007, 009, 010: 643d2614…, 862c0cdc…, a3337e25…).
  Their closure, ESSO and interface gates were true. They were re-mapped in `phase2x_ev_v3_remap`
  (`P5_15_S56_PHASE2X_V3_CONTINUATION_REPORT.md:124`).

## Not confirmed

- **HSL source-archive version or date.** Only the build wrapper `COINHSL_VERSION 2.2.3` is on disk. Searched: strings
  of `/usr/local/lib/libcoinhsl.2.dylib`, the headers in `/usr/local/include/coin-or/hsl/`, `coinhsl.pc`. The IPOPT
  banners name the solver (ma97 / ma57), not the HSL release.
- **Pyomo version per run.** Not recorded in any run record. Searched: every JSON under `data/SRP1/Results/P515S56` for
  `pyomo_version` / "6.9.5". The 6.9.5 figure comes from the canonical environment today and its dist-info date.
- **IPOPT logs are untracked** (size). The banner counts above were read from disk under the paths given, and are not
  hash-recorded by this task.
- **Cause of U1:** not investigated (outside this read-only task).
