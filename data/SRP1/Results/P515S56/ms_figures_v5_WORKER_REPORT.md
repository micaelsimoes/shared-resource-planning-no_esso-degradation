# Worker report — W-fig5, ms_figures_v5 (zero solves)

The Worker returned this report as its final message; it could not write `.md` files itself. The Planner saved it here on 2026-12-13, outside the `ms_figures_v5/` directory, so that directory still matches its manifests exactly.

## Blocked on Planner
1. `WORKER_REPORT.md` is not in the output directory: the environment refused report `.md` files from a subagent, and the Worker did not work around this. This text is the report.
2. Which alternative becomes the main figure. A, B and C all pass every check, and none was copied to `fig_b4_storage_adn7_summer_2030.pdf`.
   - A (absolute): about 1 MW of change on axes spanning 60 MW (b) and 52 MW (c).
   - B (incremental): changes only; (b) and (c) mirror (a).
   - C: A plus Δ strips; the densest.
3. P4 reading: 38.2 % / 61.8 % was read as DN 5 against DN 7 + DN 9, matching the manuscript at ff4bfeb.

## Changed
- **Commit `1115515c`**, 20 files staged by name:
  - script `p515_s56_ms_figures_v5.py` (sha256 `d327828d…`);
  - 17 outputs in `data/SRP1/Results/P515S56/ms_figures_v5/`;
  - logs `ms_figures_v5_stdout.log` (`9673270b…`) and `ms_figures_v5_stderr.log` (0 B).
- **Run:** attached, both streams captured. Exit 0; 22/22 checks; 3/3 PDFs.
- **Guards:** 0 solves, 0 exec, 0 pickle loads, 0 model builds, in v5 and in the imported v2.
- **`--post-run`:** exit 0; 16 outputs, both logs and the script hashed and re-verified.
  - The post-run console line had been appended to the stdout log after the manifest hashed it.
  - That line was removed; the log is again byte-identical to the hashed state (`9673270b…`), checked before committing.
- **Output hashes:**

  | File | sha256 |
  |---|---|
  | altA | `02220c1a` |
  | altB | `e6d59001` |
  | altC | `b409c575` |
  | CSV | `5eba7918` |
  | data JSON | `3a963a8f` |
  | `manifest_inputs` | `c37cb876` |
  | `manifest` | `4d8e19ef` |
  | `manifest_post_run` | `338745bf` |

- Each PDF was drawn twice with identical output and has colour and grayscale previews. README, attribution budget CSV and `CAPTIONS.md` were also written.
- Nothing existing was edited: no records, scripts, supplement v8, manuscript or clone. No harness was re-run.

## Found
**P1 held.** C1–C4 and I1–I2 pass against v8 `S7_evaluation_record.csv`.
- E14: F = 812,007,610.45. E23: F = 811,825,206.34.
- Both expected-profile, recorded multiplier 2.0 = 1×, 300 cycles; E23 has both agings and the terminal credit.
- Same case, instance and formulation; distinct keys.

**P2 held.** Period 21 = index 20 = 20:00–21:00:

| Quantity (MW) | E14 | E23 |
|---|---|---|
| ESS net power | 0 | −0.9990141 |
| ADN 7 import, DSO side | 13.0893472 | 14.0960946 |
| ADN 7 import, TSO side | 13.0893471 | 14.0960942 |
| ADN 7 downward | 27.8936899 | 26.8949943 |

**P3 held.**
- ADN 7 daily up = down: E14 76.5677932 / 76.5677932 MWh; E23 75.1856791 / 75.1856791 MWh; |up − down| ≈ 2.1e-10.
- Displaced energy 1.38211414418555 MWh, equal to the full-precision value in `S9_displaced_flexibility_daily.csv`.
- Against the printed 1.38211 the gap is 4.1e-6: display rounding.

**P4 held.** The total is 845,364.86 € to the cent, equal to `S9_dn_savings_by_network.csv` within 1e-6 €.

| Network | Saving (€) | Share |
|---|---|---|
| DN 5 | 322,780.94 | 38.18 % |
| DN 7 | 217,805.53 | 25.76 % |
| DN 9 | 304,778.39 | 36.05 % |
| DN 7 + DN 9 | 522,583.92 | 61.82 % |

**Sign conventions** (file:line at HEAD 63461484):
- **Time:** `network.py:258` periods = range(num_instants); index p = [p, p+1] h = period p+1. SoC is end-of-interval (`model_construction_helpers.py:970`). S9 hour h = index h−1.
- **ESS:** `model_construction_helpers.py:1007` pnet = pch − pdch (+ charging); the node balance adds it as a load.
- **Flexibility:**
  - `network.py:321-322` up and down are NonNegativeReals;
  - `model_construction_helpers.py:1481` Pd += up − down, so up = consumption increase and down = load reduction;
  - `network.py:1623` Pc_flex = (up − down) × baseMVA.
- **Neutrality:** `network.py:480` activates `flex_energy_balance_p`; the q and s versions at 481–482 are commented out. The rule at `model_construction_helpers.py:564` is Σup = Σdown + slack_up − slack_down. Slacks are bounded at 0.01 p.u. (`network.py:325-329`) with penalty 1e3 (`definitions.py:52`, used at `model_construction_helpers.py:2399`). No slack exceeds 1e-6.
- **Priced direction:** `model_construction_helpers.py:2132` `flexibility_cost` charges `c_flex × baseMVA × (flex_p_down + flex_q_down)` only, and excludes the TSO interface loads.
- **Interface:**
  - TSO side `pc_adn` (`model_construction_helpers.py:1315`, `network.py:440`);
  - DSO side `pg_adn` = reference generator − shared ESS at the reference bus (`model_construction_helpers.py:1369`, `network.py:444`);
  - both + from TN into ADN. Writers: `network.py:1900`, `shared_resources_planning.py:11480`.
  - The figure plots the DSO side. Worst TSO − DSO residual: 0.0536 kW over all ADNs and runs; 0.0044 kW for ADN 7.

**Attribution budget**, Δ = E23 − E14 (MW; full values in `attribution_budget_2030_summer.csv`):
- "0" means |Δ| < 5e-4 MW.
- Both closure residuals ≤ 5.2e-7 MW (TN ≤ 9.1e-11).
- ΔRES and curtailment are 0 everywhere.
- "Gens at Pmin" is identical in E14 and E23.

| t | ΔP_ESS | ΔImp5 | ΔImp7 | ΔImp9 | ΔTN gen | ΔTN loss | ΔUp7 | ΔDown7 | ΔLoss7 | TN gens at Pmin | ESS flags |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | −0.350 | +0.134 | +0.094 | +0.112 | −0.014 | −0.004 | 0 | −0.091 | +0.003 | – | – |
| 2 | 0 | 0 | 0 | +0.030 | +0.027 | −0.003 | 0 | 0 | 0 | – | – |
| 3 | 0 | 0 | 0 | +0.030 | +0.026 | −0.004 | 0 | 0 | 0 | – | – |
| 4 | 0 | +0.007 | 0 | +0.095 | +0.099 | −0.003 | 0 | 0 | 0 | – | – |
| 5 | 0 | +0.041 | 0 | +0.031 | +0.069 | −0.003 | 0 | 0 | 0 | – | – |
| 6–7 | 0 | 0 | 0 | 0 | −0.004 / −0.002 | same | 0 | 0 | 0 | – | – |
| 8 | −0.999 | +0.209 | +0.067 | +0.079 | −0.649 | −0.005 | 0 | −0.064 | +0.002 | – | S at rating, SoC min |
| 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | – | SoC min |
| 10 | +0.001 | +0.031 | −0.027 | −0.005 | 0 | 0 | −0.026 | 0 | −0.001 | 1,2,3 | – |
| 11 | +0.337 | −0.094 | −0.147 | −0.096 | 0 | +0.001 | −0.144 | 0 | −0.004 | 1,2,3 | – |
| 12 | +0.366 | −0.110 | −0.151 | −0.106 | 0 | +0.001 | −0.147 | 0 | −0.004 | 1,2,3 | – |
| 13 | +0.390 | −0.117 | −0.155 | −0.119 | 0 | +0.001 | −0.151 | 0 | −0.004 | 1,2,3 | – |
| 14 | +0.440 | −0.127 | −0.186 | −0.128 | 0 | +0.001 | −0.181 | 0 | −0.005 | 1,2,3 | – |
| 15 | +0.539 | −0.180 | −0.225 | −0.136 | 0 | +0.002 | −0.220 | 0 | −0.005 | 1,2,3 | – |
| 16 | +0.517 | −0.128 | −0.272 | −0.119 | 0 | +0.002 | −0.267 | 0 | −0.006 | 1,2,3 | – |
| 17 | +0.308 | −0.028 | −0.250 | −0.031 | 0 | +0.001 | −0.246 | 0 | −0.004 | 1,2,3 | SoC max |
| 18 | 0 | 0 | 0 | 0 | −0.001 | 0 | 0 | 0 | 0 | 3 | SoC max |
| 19–20 | 0 | 0 | 0 | 0 | −0.001 | −0.001 | 0 | 0 | 0 | – | SoC max |
| 21 | −0.999 | 0 | +1.007 | 0 | 0 | −0.008 | 0 | −0.999 | +0.008 | 1,2,3 | S at rating |
| 22 | −0.350 | +0.135 | +0.052 | +0.165 | 0 | −0.002 | 0 | −0.051 | +0.001 | 1,2,3 | – |
| 23 | 0 | +0.120 | +0.090 | +0.113 | +0.323 | −0.001 | 0 | −0.088 | +0.003 | – | – |
| 24 | 0 | +0.104 | +0.092 | +0.100 | +0.295 | −0.001 | 0 | −0.089 | +0.003 | – | – |

**Observations:**
- **Period 21:** gens 1–3 are at Pmin in both runs, so the 0.999 MW discharge is taken entirely by ADN 7 (ΔImp7 +1.007; ΔImp5 = ΔImp9 = 0). Inside ADN 7 this matches −0.999 MW downward plus 0.008 MW more losses.
- **Period 8:** the same discharge with free generators. 0.649 MW is absorbed by TN generation (gen 1 −0.496, gen 3 −0.205, gen 2 +0.052); the rest goes to ADN 5 / 7 / 9 imports.
- **Midday:** charging is supplied by lower imports; in ADN 7 this matches the upward reduction.
- **Neutrality:** ΔDown7 summed over periods 1, 8, 21–24 = −1.382 MWh, 72 % of it in period 21.
- **Periods 2–5:** differences up to 0.1 MW with the unit idle; not attributed.
- **Daily ESS net energy:** Σ ΔP_ESS = +0.199 MWh.

**Daily flexibility, 2030 Summer (MWh):**

| ADN | up = down, E14 | up = down, E23 | Δ | Displaced = S9 (exact) |
|---|---|---|---|---|
| 5 | 127.930522 | 127.200055 | −0.730467 | 0.7304668824944116 |
| 7 | 76.567793 | 75.185679 | −1.382114 | 1.3821141441855502 |
| 9 | 152.900190 | 152.161897 | −0.738293 | 0.7382928986071988 |

**Limits on the day** (same in both runs unless stated):
- Voltages: 116 node-hours at the 0.9 / 1.1 bound in each run (TSO 22, DN 5 32, DN 7 24, DN 9 38); ADN 7 has one node at the bound every hour; the sets are identical across runs.
- Max branch loading 0.498; max interface loading 0.493.
- ESS |S| at rating in periods 8 and 21; SoC at min at the end of periods 8–9 and at max at the end of 17–20.
- No slack above 1e-6.

**Discrepancies** (within tolerance; none blocks):
1. Daily flexibility: the xlsx and `response_terminal` differ by up to about 7.7e-4 MWh (X3 gate 0.01 MWh). The xlsx equals the multiscenario file and the v3 CSV exactly.
2. The printed P3 value is a 5-decimal display.
3. The TSO Consumption-sheet `ADN_n` rows are not the interface exchange: their `Pc_net` differs from the TSO-side interface P by up to 28.8 MW (ADN 7), 39.4 (ADN 5) and 45.8 (ADN 9).
   - They hold `pc` only, while the TN node balance adds `interface_delta_p` (`model_construction_helpers.py:1468-1477`).
   - The TN balance computed with the interface P closes to 3.0e-3 MW (its Δ to 9.2e-11).
   - Check X5b reports this; its wording was corrected during the scratch trials.
4. `response_terminal.network_hour_rows` is captured only for curtailment hours (`p515_s44_campaign_harness.py` ~l. 7244) and has no ADN 7 rows; not used.

**Script edits since the trials:** README and a check label only. The PDFs are byte-identical to the reviewed trial 4.

## Not confirmed
- The cause of the 7.7e-4 MWh gap between the xlsx and `response_terminal`: only the two records were compared, not the writer.
- The source of the idle-period differences: the records hold no duals.
- Bindings are inferred from primal values at bounds. Searched: the xlsx, multiscenario, response, pricing and settlement-detail files of both evaluations.
- No LaTeX build; only the PNG previews were reviewed.
- The ff4bfeb storage paragraph was not audited line by line.
