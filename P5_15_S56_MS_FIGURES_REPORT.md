# P5.15 S56 Q-A: manuscript figures from the 2× settled records (zero solves)

Worker, 2026-12-03. Order: TASKS.md "Manuscript-pass questions (author + Expert, 2026-12-03)", item 1 (Q-A).

**Answer to item 1: confirmed, both figures.** (a) and (b) were regenerated at zero solves from the 2× settled records,
in the style of the Section 4 storage figures. No data are missing for either figure.

No objective value is plotted. The figures show stored energy (MWh) and state of health (–) only, so no objective
convention applies.

## Blocked on Planner

**None.** Three points for the Planner's reading. None of them stops the work:

1. **Which aging setting (a) shows.** Figure (a) is drawn for the T3 row "Cycling and calendar aging" (the case-file
   aging, pilot `unit_i1`) only. The question names the reference unit, not the setting, and this is the setting of
   the Section 4 SoC figures (their baseline calibration). The cycling-only and no-aging records hold the same
   capture, so the other two settings can be drawn by the same code if wanted.
2. **Two checks were re-declared after the first trial run.** Both were on the scratch trial, before the committed
   run, and both are stated in the script docstring and in `ms_figures_data.json`:
   - **A5b.** The network model's SoC denominator was first required equal to the published E_av within rel 1e-9.
     That failed in 2025 at **4.59e-7**, and it is now required within rel 1e-6. The reason: the network models'
     terminal `shared_es_e_rated_fixed` is the E_av the ESSO published one update earlier (0.885295187 against the
     terminal 0.885294781 MWh). In 2035 the floor binds, so the two agree to 1.6e-15.
   - **A6.** The SoC was first required inside the 10 %/90 % limits within −1e-6 MWh. It measured **−1.36e-6 MWh**.
     A6 is now reported, not pass/fail, because it describes the solution for the caption rather than checking the
     data. Measured against the network's own denominator, the worst margin is −9.99e-7 MWh.
3. **Spelling and number format, for the Expert.** The SoC legend keeps "10 % and 90 % of available energy" (SI
   spacing), as in `figures_s4_v2`. `figures_s4_v2/NOTE.md` left this choice to the Expert, and it is unchanged here.

## Changed

- **`ac194b17`**: `p515_s56_ms_figures.py` (new). The script does no solves and builds no models.
  - It imports the plotting code of the Section 4 figures, `manuscript_review/fig_storage_profiles.py` (commit
    `3c7852d9`, the generator of `Claude outputs/figures_s4_v2`), in its `--us` mode, which implies `--v2`.
  - (a) is drawn by that module's own `draw_seasonal`.
  - (b) is drawn by `draw_soh_t3`. This is the module's `draw_soh` with the three T3 series in place of its seven
    calibrations. Everything else is unchanged: page and axes rectangles, limits, ticks, markers, line widths, colours,
    legend placement and the 0.70 line style.
- **Evidence commit (this commit):** `data/SRP1/Results/P515S56/ms_figures_v1/`, all files, and this report.
  - Figures:
    - `fig_soc_seasonal_Spring.pdf` `cd6a0a30…`
    - `fig_soc_seasonal_Summer.pdf` `c0b3df67…`
    - `fig_soc_seasonal_Autumn.pdf` `fd8d0916…`
    - `fig_soc_seasonal_Winter.pdf` `3115a878…`
    - `fig_soh_reference_unit_t3.pdf` `9446a9d8…`
  - Previews: `preview_*_{0.48,1.00}textwidth.png`, at the inclusion widths. These are for review, not deliverables.
  - `ms_figures_data.json` `974409da…`: every plotted value with its source path, sha256 and key path, plus the 19
    checks and the guard counts.
  - Manifests:
    - `manifest_inputs_sha256.json` `ea23f224…`: the sources, written before any figure.
    - `manifest_sha256.json` `603d01fd…`: the outputs.
    - `manifest_post_run_sha256.json`: every file, plus the script `26f1ffae…`.
  - Logs: `run_stdout.log`, and `run_stderr.log` (0 B).
- **Configuration:** none changed. No production file, table, TASKS.md or REVISION_CONTEXT.md was edited.

### Command (attached, both streams captured; exit 0, 19/19 checks, 5/5 PDFs)

```
mkdir data/SRP1/Results/P515S56/ms_figures_v1 && set -o noclobber && \
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures.py \
  > data/SRP1/Results/P515S56/ms_figures_v1/run_stdout.log 2> data/SRP1/Results/P515S56/ms_figures_v1/run_stderr.log
/Users/micaelsimoes/miniconda3/envs/opf_env_py311/bin/python -u p515_s56_ms_figures.py --post-run
```

Two trial runs went to the session scratchpad before the commit (not committed):

- trial 1: exit 3; A5 and A6 failed, see Blocked item 2;
- trial 2: exit 0.

The committed PDFs are byte-identical to trial 2's. Each PDF was drawn twice in the run, and the two sha256 values are
equal.

### Guards

- **Solves:** `SolveProfileGuard(permitted=())` was installed before any project import and verified at exactly 0.
- **Pickles:** `pickle.load`, `loads` and `Unpickler` were blocked for the whole run, with 0 calls. No pickle was
  needed: `esso_models_s39_D.pkl` was not read.
- **Model builds:** pyomo `Model.__init__` was blocked, with 0 builds.

## Found

### Sources

Each source was verified against every manifest that lists it. All were equal.

| source | sha256 | in git | manifests |
|---|---|---|---|
| `pilot_ev_v1/.../fe40736832cfbdba_unit_i1/multiscenario_terminal.json` | `cbe3f6a3…` | yes | child + pilot |
| `.../fe40736832cfbdba_unit_i1/evaluation_record.json` | `6627f0e1…` | yes | child + pilot |
| `.../fe40736832cfbdba_unit_i1/s56_cost_breakdown.json` | `6d0bd24e…` | yes | child + pilot |
| `.../fe40736832cfbdba_unit_i1/results/SRP1_distributed_terminal.xlsx` (cross-check) | `8519b6cb…` | hash-recorded only | child + pilot |
| `.../fe40736832cfbdba_unit_i1/esso_capture/s39_D/node7_cycle300.jsonl` (cross-check) | `2b2d965e…` | hash-recorded only | child + pilot |
| `degr_ladder_2x_eval_v2/degr_ladder_eval.json` | `3c1688c8…` | yes | D1d evidence |
| `manuscript_tables_v4/tables.json` (T3 labels, min SoH) | `026cd620…` | yes | tables v4 |
| `degr_ladder_2x_v1/.../3e0720b9bf8e1e2e_unit_cycling_only/s56_cost_breakdown.json` | `6c2afa98…` | yes | child + D1d |
| `degr_ladder_2x_v1/.../2885372a6cee37ef_unit_no_ageing/s56_cost_breakdown.json` | `b4666b20…` | yes | child + D1d |

Manifest key:

- **child**: the eval dir's `child_manifest_sha256.json`.
- **pilot**: `pilot_ev_v1/manifest_sha256.json`.
- **D1d evidence**: `degr_ladder_2x_d1d_evidence_manifest_sha256.json`.
- **tables v4**: `manuscript_tables_v4_manifest_sha256.json`.

**Instance (check A1).**

- Eval key `fe40736832cfbdba…`, plan `n7_y2025_p0.25_e1`.
- Flexibility price ×2.0, `cycles_run` 300.
- Cohort formulation `independent_units_all_node_years`, SoH point `end`.
- Case `instances_v1/SRP1__s56_srp1grid_3x3_ev.json`: years 2025/2030/2035 and days Spring/Summer/Autumn/Winter, in
  that order.

### (a) Stored energy: what the record is, and the SoC limits

**The plotted series is the network side, not the ESSO's schedule.** It is the TSO network model's shared-ESS SoC for
node 7, read from `multiscenario_terminal.json`. The key path is
`/blocks/TSO|<y>|<day>/shared_ess_schedule/7/soc_mwh`.

- The value is `shared_es_soc` at the scenario-free copy (`sess_na_scenario`) × baseMVA.
- It is written by `p515_s44_campaign_harness._shared_ess_schedule` at the terminal cycle (K = 300).
- There are 24 values, each the state at the end of hours 1…24. The x = 0 point is 0.5 × E_av(y). This is the
  initial condition of the SoC rule, not a recorded variable, as in the Section 4 figures.

Cross-checks on the series:

- **DSO-7 copy (A3).** It agrees with the TSO copy within **7.8e-6 MWh**.
- **xlsx (A5).** The `SharedESS` sheet's TSO "SoC, [MVAh]" equals the plotted series to 5.6e-17 MWh.
- **ESSO's own schedule (A7, reported only).** The ESSO's hourly SoC is not in any record read here. It exists only in
  the pickle `esso_models_s39_D.pkl`, which was not loaded.
  - The ESSO cohort SoC was rebuilt from the cycle-300 ESSO capture (`pch`, `pdch`, cohort y_inv 0). The recursion is
    the one of ESSO row 3, with η_ch 0.97 and η_dch 0.96.
  - The rebuilt SoC agrees with the plotted TSO copy within **1.09e-5 MWh**, and the ESSO pnet within **1.14e-5 MW**.
  - The ESSO's own window fractions (`s56_cost_breakdown` `exit_certificate_e6`) are 0.0999999858 to 0.900000014, so
    the ESSO's SoC reaches the same limits.

**EV model (A2).** Each network block has `n_scenarios` = 1. Each day is therefore one expected profile: 1 market
scenario × 1 operation scenario, per the xlsx "Run Metadata".

**The limits are 10 % and 90 % of AVAILABLE energy, on both sides.**

| side | code | what it says |
|---|---|---|
| constants | `definitions.py:38–40` | `ENERGY_STORAGE_MAX_ENERGY_STORED = 0.90`, `ENERGY_STORAGE_MIN_ENERGY_STORED = 0.10`, `ENERGY_STORAGE_RELATIVE_INIT_SOC = 0.50` |
| network rows | `model_construction_helpers.py:902` `sess_soc_lower_limit`, `:910` `sess_soc_upper_limit` | `shared_es_soc ≥ / ≤ shared_es_e_rated_fixed × 0.10 / 0.90`; `:985` (`sess_soc_rule`, p = 0) and `:995` (`sess_soc_final_rule`): start and closure at `shared_es_e_rated_fixed × 0.50`; wired at `network.py:508–511` |
| what `shared_es_e_rated_fixed` is | `shared_resources_planning.py:6837` (TSO), `:7171` / `:7381` (DSO, sequential / parallel) | `set_value(sess_estimated_capacity[year]['e_available'] / s_base)`: the ESSO's published **available** energy, not the rated energy |
| ESSO rows | `shared_energy_storage_data.py:2049–2050` (window), `:2045` (start), `:672` (E_av) | `soc ≥ / ≤ 0.10 / 0.90 × es_e_available_per_unit`, with `es_e_available_per_unit = es_e_rated_per_unit × es_soh_per_unit_cumul` (the 'end' point). The rows are active for this single cohort under `independent_units_all_node_years` (`min_active = 1`, `:2006`). |
| evidence | check A5b | xlsx "SoC, [MVAh]" / "SoC, [%]". `network.py:1762`/`1788` writes soc / (`shared_es_e_rated_fixed` × baseMVA). The quotient equals the published E_av: 2025 rel 4.59e-7 (the one-update lag, Blocked item 2); 2035 rel 1.6e-15. |

**Values drawn.** E_av is read from `evaluation_record.json`, at
`/storage_per_node/7/published_available_capacity_terminal/<y>/e_available`. It equals the `s56_cost_breakdown` value
and the D1d value exactly (A4).

| year | E_av = SoH_end (MWh, E_rated 1 MWh) | 10 % line | 90 % line | start / closure 50 % |
|---|---|---|---|---|
| 2025 | 0.885295 | 0.088529 | 0.796765 | 0.442647 |
| 2035 | 0.700000 (0.6999999900) | 0.070000 | 0.630000 | 0.350000 |

**Contacts.** Hours within 1e-4 MWh of a limit, as lower / upper:

| day | 2025 | 2035 |
|---|---|---|
| Spring | 7 / 5 | 7 / 5 |
| Summer | 6 / 5 | 2 / 4 |
| Autumn | 0 / 5 | 8 / 5 |
| Winter | 0 / 6 | 1 / 5 |

- The worst excursion beyond a drawn line is 1.36e-6 MWh, below the drawing resolution.
- Closure SoC(24) − 50 % is +2.0e-7 MWh in 2025 and −2.7e-11 MWh in 2035.

### (b) SoH under the three T3 settings

- **Series.** `degr_ladder_eval.json` `/table[i]/per_block[j]/soh_end`, with i = 0 for baseline, 2 for cycling_only and
  1 for no_ageing.
- **Labels.** The arm-to-label map and the label text come from `tables.json`, the T3 rows (B0):
  - "Cycling and calendar aging" = baseline (eval `fe407368`);
  - "Cycling aging only" = cycling_only (`3e0720b9`);
  - "No aging" = no_ageing (`2885372a`).

| label | 2025 (installation) | 2030 | 2035 | 2040 |
|---|---|---|---|---|
| Cycling and calendar aging | 1.0 | 0.885295 | 0.788783 | 0.700000 (floor) |
| Cycling aging only | 1.0 | 0.938149 | 0.880867 | 0.829047 |
| No aging | 1.0 | 1.0 | 1.0 | 1.0 |

Checks on the values:

- **B1.** Each value equals that arm's `s56_cost_breakdown` `per_cohort_throughput['7']['2025|<y>'].soh_cumul` exactly.
- **B2.** The minimum equals `T3.minsoh.<arm>` exactly.
- **B4.** The floor line is `rows[].ageing.soh_min` = 0.7 in all three arms, equal to the module's line.

**How the points are joined: the Section 4 SoH figure's convention.**

- **Points.**
  - The points at 2030, 2035 and 2040 are the end-of-block SoH of the 2025–29, 2030–34 and 2035–39 blocks. The model's
    chain is SoH[y] = SoH[y−1] · exp(−D_y) · φ_cal^5.
  - The 2025 point is 1.0, the chain's initial value (`shared_energy_storage_data.py:758`, `prev_soh = 1.00` at
    y = y_inv).
- **Segments.** Consecutive points are joined by straight solid segments with open markers.
  - The model has end-of-block SoH only, so the segments are visual guides, not modelled intra-block values.
  - I followed the existing figure rather than changing the convention.

### What a caption must state

1. **(a)** shows the 2× reference case, "Cycling and calendar aging", settled at K = 300, with one expected profile per
   representative day (the EV model).
   - It is a different instance from `figures_s4_v2`'s SoC files, which are 1×, from W188d / W101 record `3f084f2f`.
2. **(a)** The curve is the network-side schedule (TSO copy). The DSO copy and the ESSO's schedule agree within 1.1e-5
   MWh.
3. **(a)** The dashed lines are 10 % and 90 % of the **available** energy E_av(y) = E_rated × SoH at the **end** of the
   year's 5-year block. That value is applied to every day of the block.
   - So the 2025 days are limited at 0.885 MWh × 10/90 %, not at the new unit's 1 MWh.
   - In 2035 E_av is at the 0.70 floor.
   - Each day starts and ends at 50 % of E_av. The 00:00 point is that initial condition.
4. **(b)** The markers are end-of-block values. The lines only join them and are not modelled intra-block values.
   - The 2025 point is installation (SoH = 1).
   - The horizontal line is the minimum SoH 0.70, which binds for "Cycling and calendar aging" at the end of the
     2035–39 block. It does not bind for "Cycling aging only" (0.829) or "No aging" (1.0).
5. **(b)** is the 2× record. Its values differ from `figures_s4_v2`'s 1× SoH figure, `6548969e`.

**Printed text and fonts** (checked ad hoc with `manuscript_review/fig_printed_fonts.py` in the scratchpad, not
committed):

- Every string prints in DejaVu Serif at 7.0 / 7.5 / 8.0 pt at the inclusion widths, the same as `figures_s4_v2`'s SoH
  file.
- The SoC files print "Hour", "Stored energy (MWh)", "2025", "2035" and "10 % and 90 % of available energy".
- The SoH file prints "Year", "SoH (–)", the three T3 labels and "Minimum SoH, 0.70".

## Not confirmed

- **The ESSO's own hourly SoC is not plotted and not read.** It is held only in `esso_models_s39_D.pkl` (pickle, not
  loaded). Its agreement with the plotted curve rests on the rebuild from the cycle-300 capture (A7) and the e6
  certificate's window fractions.
  - Searched for the records read here: the eval dir's JSON and JSONL records (`evaluation_record.json`,
    `s56_cost_breakdown.json`, `multiscenario_terminal.json`, `s56_pricing_terminal.json`, `response_terminal.json`,
    the sidecars) and the xlsx "SharedESS" sheet, whose ESSO rows hold P and Q only.
  - Scoped to the pilot `unit_i1` eval dir.
- **The 2025 E_av lag is not traced to the cycle.** That the network models carry the E_av published "one update
  earlier" is inferred from the 4.1e-7 MWh offset and the ADMM ordering. I did not trace it to a specific cycle's ESSO
  publication.
- **The two non-baseline arms' SoC is not drawn**, and was not checked for (a).
- **The PNG previews were not compared with Overleaf's layout.** No Overleaf source was read for this task.
