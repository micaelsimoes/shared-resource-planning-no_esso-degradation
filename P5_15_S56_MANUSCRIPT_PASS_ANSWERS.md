# P5.15 S56 — answers to the manuscript-pass questions (2026-12-03)

For the author and the Expert, from the Planner.

**Scope.**
- Zero solves throughout. Nothing was run.
- Tables v4 are unchanged.
- Each item is marked **confirmed / corrected / not available**, with its source file.
- Worker reports behind this one:
  - `P5_15_S56_MS_FIGURES_REPORT.md` (`492912b3`)
  - `P5_15_S56_MS_CONFIG_FACTS_REPORT.md` (`aa9b04c4`)
  - `P5_15_S56_MS_RECORD_FACTS_REPORT.md` (`ee5cf065`)
- Item 8's SP interface figures were checked by the Planner against the run records. The Worker's "flat from cycle 1" reading was wrong; see Decision 1.

**Objective convention:** € of total discounted planning cost (2 %), as in tables v4.

## Decisions needed

1. **(Expert) SP runs end above the 12.5 kW interface limit at one point — disclosure.**
   - **The finding.** The per-scenario TSO–DSO exchange mismatch is max |P^T_s − P^D_s|, recorded every cycle (`shared_resources_planning.py:4789`; reported, never a bound). It falls from ≈ 200 MW at cycle 1 to ≈ 0.65 MW at cycle 150. It then **stays at one DN5 point**:
     - x0: 110.1 kW, from cycle 203;
     - reference unit: 110.1 kW, by cycle 250;
     - selected plan n5_y2030_p1_e4: 121–124 kW, from cycle 181.
   - **Context at cycle 300:**
     - its ω-RMS over all blocks, scenarios and hours is 2.6 / 2.6 / 3.9 kW;
     - the priced residual is 2,534 / 2,730 / 4,707 €;
     - between plans the residual differs by +2.2 k€ (n5 − x0) and +0.2 k€ (n7 − x0), against the 163.0 k€ SP result.
   - **No SP result changes.** But the manuscript's "12.5 kW per interface and scenario" holds for the **EV** settled runs only.
   - The plateau is identical for x0 and the unit, which suggests a structural point at DN5. **The cause is not diagnosed.**
   - Options:
     - (a) Disclose as stated: limit gated on EV settled runs; SP terminal max and RMS mismatch and the priced residual given, with the within-SP differences.
     - (b) (a) plus a zero-solve location: read the SP persisted models to name the block, scenario, hour and the binding row. This needs no run, but loads ≈ 15 GiB of pickles; ≈ 1–2 h of Worker time.
     - (c) Re-run SP — not recommended; this is outside the order and 18–20 h per run.
   - **Planner: (a).** Add (b) if you want the mechanism stated in the text.
2. **(Expert) Scope of the physical-limit gates (items 2, 8) — wording.**
   - Closure (1e-5 p.u.), ESSO slack (1e-5 MW/MVAr) and interface (12.5 kW) are gated on every **settled (K = 300) EV evaluation**.
   - They are **not** gated on:
     - the 44 exit-depth EV rows (screen and ladder, behind the marginal-value tables);
     - the 3 SP runs.
   - **Planner:** state the scope in the text and give the SP values of Decision 1. No re-evaluation is needed: every number in tables v4 rests on settled EV records or on the SP records.
3. **(Author) No centralized check of the corrected model with storage (item 9).**
   - The S56 centralized comparison covers x0 only (3×3 instance, 1×, 1–2 blocks).
   - The step 5 comparator with storage was never run.
   - The old 2025 four-day check backs only the single-scenario 1× x0 cell.
   - Options:
     - (a) state it as a limitation;
     - (b) order step 5 — a build plus a run, hours not yet priced.
   - **Planner: (a).** If (b), it needs your named order and a pricing first.

## Blocked on the author

- **Push:** everything through this commit.
- Nothing is running or queued.

## Answers

| # | question | verdict | answer | source |
|---|---|---|---|---|
| 1a | stored energy of n7_y2025_p0.25_e1, 4 days of 2025 and 2035, 10/90 % limits | **confirmed — produced** | 4 seasonal panels. TSO-side schedule at K = 300; the DSO copy and the ESSO capture agree within 1.1e-5 MWh. **Limits are 10/90 % of AVAILABLE energy** = rated × end-of-block SoH: 2025 limits 0.0885 / 0.7968 MWh; 2035 0.070 / 0.630 MWh (floor). Each day starts and ends at 50 %. | `ms_figures_v1/fig_soc_seasonal_*.pdf`; `definitions.py:38–40`, `model_construction_helpers.py:902/910` |
| 1b | SoH under the three T3 aging settings with the 0.70 floor | **confirmed — produced** | End-of-block SoH 0.8853 / 0.7888 / 0.7000 (cycling and calendar), 0.9381 / 0.8809 / 0.8290 (cycling only), 1 / 1 / 1 (no aging). Segments only join end-of-block values; the floor binds only for cycling and calendar aging. | `ms_figures_v1/fig_soh_reference_unit_t3.pdf`; `degr_ladder_2x_eval_v2/degr_ladder_eval.json` |
| 2 | closure-slack gate τ_cl = 1e-5 p.u. on every reported evaluation, EV and SP? | **corrected** | Gated on every settled EV evaluation (1e-5 p.u. on 100 MVA = 1e-3 MWh; worst 7.3e-10 MWh). **Not gated** on exit-depth EV rows or SP runs, which record only a signed-max closure field. That field is 0.0 on SP and covers every scenario. | `p515_s56_search_driver.py:660–666, 935–951, 1077`; `sp_eval.json` (gates `not_computable`) |
| 3 | wall-clock per evaluation | **confirmed** | EV settled to K = 300: **2.01–2.72 h** (63 evaluations; 5-way 2.29–2.72 h, alone 2.01–2.13 h). EV exit-depth: 2× 0.95–1.39 h, 1× 0.55–0.78 h. **SP, each alone:** x0 **17.99 h**, n5_y2030_p1_e4 **19.21 h**, n7_y2025_p0.25_e1 **19.73 h**. | `ms_accounting_v1/ms_accounting.json`; `sp2x_v1` launcher records |
| 4 | per-scenario deviation and voltage channels: same ρ_PF, ρ_V and adaptation as the expectation channel? | **confirmed** | Same `rho_pf` / `rho_v`, normalisation, dual step and proximal γ. Residuals are pooled into the PF and V groups, so one adaptation factor and one freeze state apply. The deviation channel exists on SP only. | `shared_resources_planning.py:4440–4583, 4700–4719, 8015, 9117–9160` |
| 5 | operation scenarios equiprobable (1/3; 1/9 joint)? | **confirmed** | Operation 1/3, market 1/3, joint 1/9: 432 block-scenario pairs, all 0.1111. The ESS workbook's 0.35 / 0.55 / 0.10 are **investment-cost** scenario weights (I and salvage only). | `network_data.py:192`; `shared_resources_planning.py:9915`; `instances_v1/build_instances.json` |
| 6 | benchmark 653,873.7 k€: draw 0, 1×, curtailment not probability-weighted? | **confirmed, with an instance note** | Coordinated Q = 653,873,702.19 € (W101 cell, certified c181); price-taker 744,770,310.59 €; passive 895,049,918.47 €; benefit 90,896,608.40 € (13.90 %). Instance: SRP1 single scenario = draw 0 of the 3×3 (7,728/7,728 arrays equal), 1× prices, **pre-S56 configuration — not the S56 EV instance** (whose 1× x0 F is 665,242,478.81 €). Curtailment: the code multiplies by the scenario probability but refuses > 1 scenario, so the weighting is trivially 1. | `P515S53/w116_benchmark_nrf/report_v3/report_v3.json`; `uncoordinated_benchmark.py:264, 1277` |
| 7a | AA in the EV runs on? | **confirmed** | On in all 107 EV records (accepted on 28–74 cycles per run). Forced off on all 300 cycles of the 3 SP runs. | per-run `aa_per_cycle.jsonl`; `interface_coupling_aa_forced_off` |
| 7b | penalties frozen at the first residual-test pass? | **corrected** | Coded rule: a channel freezes after 10 consecutive unchanged cycles (once it has changed); backstop at cycle 200; the ESS channel is held until its Boyd ratio < 1 for 5 cycles. Penalties froze **before** the first residual pass in 109/110 runs (frozen from c21–187; first pass c70–211). The backstop never fired. | `SRP1_params.json`; child read-backs |
| 7c | cycle limit of stopping-rule evaluations (manuscript: 500) | **corrected: 300** | `PHASE_EXIT_CAP = 300`, and every launched phase spec uses 300. Exit runs certified at c119–185 (2×) and c79–88 (1×). The value 500 appears only in synthetic test configs. | `p515_s56_search_driver.py:2566` |
| 7d | size-ladder units | **confirmed** | **Screen (18):** nodes 5 / 7 / 9 × years 2025 / 2030 / 2035 × 0.25 MVA with 1 MWh (4 h) or 0.5 MWh (2 h). **2× ladder (4):** n5 and n9, 2030, 0.5 MVA / 2 MWh and 1 MVA / 4 MWh. **1× ladder (4):** n9 and n5, 2030, 0.5 MVA / 1 MWh and 1 MVA / 2 MWh. | phase specs `600bbceb`, `feb487b7` |
| 7e | N_max or ceilings only? | **confirmed: ceilings only** | No evaluation count is declared (driver l. 2994–2996). Ceilings: 2× 120 h (25.41 h used), 1× 60 h (6.74 h used). The final polls were served from cache (0 new evaluations). | `p515_s56_search_driver.py`; `phase_results.json` |
| 7f | IPOPT / Pyomo / HSL versions | **confirmed** | **IPOPT 3.14.18** (ma97 network, ma57 ESSO), ASL 20241111; **HSL 2.2.3**; **Pyomo 6.9.5**; Python 3.11.11. Pyomo is from the environment, not recorded per run. | IPOPT log banners; `/usr/local/bin/ipopt --version` |
| 8 | ε^F rule and value; the three physical limits | **value confirmed; rule corrected** | **e_EV = max(2 × largest exit-vs-settled pair offset, dF_exit spread over 3×3, largest bar sum) = max(17,494.05, 14,215.22, 13,811.32) = 17,494.05 €.** Binding offset 8,747.02 € (unit_i2 − x0_i3); the settled side is read at **K_EV = 175**, not 300. **Limits as coded:** interface 12.5 kW on max \|P_TSO − P_DSO\| (P only); ESSO slack \|s_up − s_down\| ≤ 1e-5 MW / MVAr per element; closure as in item 2. All three are gated on settled EV runs only (Decision 2). The SP interface figures are in Decision 1. | pilot spec `92547279`; `pilot_ev_v1_result_r2/pilot_result.json` |
| 9 | Appendix C numerical record | **confirmed / limitation** | **Totals:** 30 launches, 110 evaluations, 106.6 launch-h, 251.6 child-h; per-family table in `P5_15_S56_MS_RECORD_FACTS_REPORT.md`. **Concurrency:** EV up to 5 per launch; SP alone. **Hardware:** Mac Studio M2 Max, 12 cores (8P + 4E), 32 GB. **Centralized:** step 3 = x0 on the 3×3 instance at 1×, two blocks — central costs 175,188.68 € (2025\|Winter) and 153,017.21 € (2035\|Summer); ADMM differs by +16.71 € (2.1e-7) and +114.74 € (2.0e-6, still rising at the cap). **No centralized check with storage** (step 5 not run; Decision 3). The old 2025 four-day check (−0.016 to +0.125 € per day) covers only the single-scenario 1× x0 cell. | `ms_accounting_v1/ms_accounting.json`; `step3_central_v1`; `step4_calib_v2` evaluation |
| 10 | supplement contents | **confirmed** | Tables v4 have 44 direct inputs (all tracked, sha-equal); 18 evaluation records are named by cells, 111 are reached in total. Every difference cell is listed with formula and operands, with paths and sha256. The IPOPT working dirs (10) are not committed and are hash-recorded where present. | `P5_15_S56_MS_RECORD_FACTS_REPORT.md` §10; `manuscript_tables_v4/tables.json` |

## Changed

| commit | content |
|---|---|
| `ac194b17`, `492912b3` | `p515_s56_ms_figures.py`; `ms_figures_v1/` (5 PDFs, data JSON, manifests) |
| `aa9b04c4` | `P5_15_S56_MS_CONFIG_FACTS_REPORT.md` |
| `ee5cf065` | `p515_s56_ms_accounting.py`; `ms_accounting_v1/`; `P5_15_S56_MS_RECORD_FACTS_REPORT.md` |
| this commit | this report; TASKS.md, REVISION_CONTEXT.md |

There are no production, harness, table or formulation changes.

## Found

- Four manuscript statements need **correcting**:
  - 7c: 300, not 500;
  - 7b: the freezing rule;
  - 8: the ε^F rule, which is a maximum of three terms with the settled side read at 175;
  - 2 / 8: the gate scope.
- One manuscript statement needs **qualifying**: 12.5 kW holds on EV only (Decision 1).
- Two items need **instance wording**:
  - 6: the benchmark is the pre-S56 single-scenario instance;
  - 9: the centralized checks cover x0 only.
- **New figures:** item 1, produced from the records with no data missing.

## Not confirmed

- **The cause of the SP plateau at DN5** (Decision 1). Not diagnosed; it would need the persisted SP models.
- **SP peak RSS, two sources that disagree:**
  - the Q-C accounting gives 16.51 / 16.41 / 16.45 GB;
  - the SP report gives 15.88 / 15.60 / 15.59 GiB.
  - They are different monitors and are not reconciled. Quote "≈ 16 GB" if needed.
- **Hardware model and cores** were read on 2026-12-03, not at run time. Run time recorded memory 32 GiB on 27 of 35 launches.
- **Pyomo version per run** is not recorded.
- **IPOPT version of the SP runs.** Their solver dirs are in the clone, so it rests on the recorded solver path.
- **The ESSO's own hourly stored energy (1a)** is held only in a pickle. The plotted network-side schedule agrees with a rebuild from the ESSO capture within 1.1e-5 MWh.

## Corrections (2026-12-03, after the manuscript number audit `bbb77b1f`)

Three statements in this report were wrong or unsupported. The manuscript (Overleaf `c4003d2`) carries all three.

- **Decision 1, "at one DN5 point": not established.**
  - The records give the maximum per DN, not its block, scenario or hour.
  - Correct form: "in the DN connected at node 5".
- **Decision 1, RMS "2.6–3.9 kW": wrong.**
  - The cycle-300 values are 2.558 / 3.847 / 2.560 kW.
  - Correct form: **2.6–3.8 kW**.
- **Item 7f, "HSL 2.2.3": wrong quantity.**
  - 2.2.3 is the ThirdParty-HSL build wrapper's `COINHSL_VERSION`, read from a header outside the repository.
  - The committed installation record names the HSL source as **CoinHSL 2023.11.17**
    (`data/SRP1/Results/P515S53/w159_closing_reads/w159_closing_reads.json`).
