# P5.15 S56 — Cross-network figure: shared ESS at node 5 and ADN 7, summer 2030 (Planner report, 2026-12-13)

Order: author, 2026-12-13. Add a §4.2 figure plus supplement data showing how storage at one TN–DN interface changes flexibility activation at another. Sources are existing records only; nothing new was run.
- Manuscript: Overleaf **`ff4bfeb`**, read with `git show origin/main:main.tex`. The clone is read-only and was not modified.
- Supplement v8: untouched.
- Solves: zero.

## Decisions needed

1. **Main figure: which alternative?** All three pass every check. Previews are at the printed width of 1.00 `\textwidth`, in colour and grayscale.
   - **A (absolute profiles).** About 1 MW of change on axes spanning 60 MW and 50 MW. The only visible difference is period 21, so the midday effect is lost.
   - **B (changes, with the unit minus without storage; recommended).**
     - (a) ESS net power. (b) Change in ADN 7 import. (c) Change in upward and downward activation.
     - All three panels share one ±1.2 MW scale, so (b) visibly mirrors (a) at period 21 and at midday.
     - Panel (b) also shows that ADN 7 barely responds to the 1 MW discharge in period 8. That is the honest qualification, and it can be read straight off the figure.
     - Works in grayscale (solid vs dashed).
   - **C (absolute plus difference strips).** Five axes; legible but dense.
   - The base levels needed to read B (13.1 → 14.1 MW import, 27.9 → 26.9 MW downward in period 21; 76.6 MWh shifted per day) belong in the text and the CSV.
   - **Recommendation: B, unchanged.** File `fig_b4_altB_storage_adn7_summer_2030.pdf` (sha256 `e6d59001…`), to be uploaded as `fig_b4_storage_adn7_summer_2030.pdf`. Copying a byte-identical file costs nothing.
2. **§4.2 wording, l. 1379 and l. 1383–1386.** Most of the paragraph is supported, but it overstates in three places (details in Found, item 8):
   - "during the evening discharge" holds for period 21 only;
   - "less upward flexibility is required": upward activation is unpriced recovery, not a requirement;
   - "flexibility requirements" (l. 1379): flexibility is procured economically, not required.

   **Recommended replacement for l. 1383–1386** (the figure reference is included):
   > The interaction between storage and demand flexibility is illustrated in Figure~\ref{fig:res_adn7_interaction} for the representative summer day of 2030, on which the ADN connected at node~7 shows its largest reduction in flexibility activation of that year.
   > In period~21, the unit discharges at its rated power while the TN generators remain at their minimum output.
   > The ADN connected at node~7 then imports approximately 1~MW more than without storage and activates correspondingly less downward flexibility, while the exchanges at the other interfaces are unchanged.
   > During the midday charging period, the import of this ADN decreases, together with its upward flexibility activation.
   > Since flexible loads are energy-neutral over the day, the energy they shift in this network decreases by 1.38~MWh, or 1.8\% of the 76.6~MWh shifted without storage.

   **Optional extra sentence.** "The morning discharge in period~8 is absorbed mainly by lower TN generation." It explains a feature the reader will see in panel (a); add it if the author wants no unexplained feature.

   **Recommended replacement for l. 1379:**
   > This distribution reflects the coordinated adjustment of the power exchanges at all TN--DN interfaces, through which storage installed at one node also reduces the flexibility procured in the other distribution networks.

   Lines 1377–1378 are supported as written.

   **Cost:** one paragraph and a citation, about +1 line.
3. **Define the flexible-load model in one sentence (main text).**
   - The new text relies on three facts that neither the main text nor Section S3 states: upward activation increases demand and downward reduces it; each flexible load has zero net energy over the day; only downward activation is remunerated.
   - Recommended, after l. 1129: "Each FL can reduce (downward) or increase (upward) its demand within hourly limits, with zero net energy over the day; only downward activation is remunerated."
   - Alternative: the same sentence in S3 in the next supplement revision.
   - Recommendation: the main text, because §4.2 depends on it.
4. **The supplement: refresh it after this edit, as v9?**
   - v8 was finalized against `b5e6550`. The §4.2 rewrite at `ff4bfeb` already makes parts of v8 out of date (Found, item 10):
     - six Table S12 rows (D19, D21, D23–D26) cite §4.2 for numbers that `ff4bfeb` no longer prints anywhere, or no longer in §4.2;
     - the S9 introduction names the old §4.2 title.
   - Options:
     - (a) **v9**, built once the manuscript is final. It adds the new CSV (or CSVs) to S9 "Displaced flexibility" with two sentences of text, refreshes the S12 "Where in the paper" column, and re-runs the number audit at the final commit. Cost: one Worker cycle on the existing toolchain, zero solves. v8 stays preserved.
     - (b) Keep v8 and ship the CSV on its own. This leaves the S12 locations wrong at `ff4bfeb`.
   - **Recommendation: (a).** No new supplementary table: the figure plus the CSV carry everything.
   - **Optional:** a second CSV with the per-period power balance (changes in ADN 5 and ADN 9 imports, TN generation and losses). It is the evidence for "the exchanges at the other interfaces are unchanged" and for the period-8 qualification. Recommendation: include it.
5. **"Reactive flexibility" at l. 1237 and l. 1787 (this wording was already there before this order).**
   - Reactive-power flexibility is not offered in the case study (S3: limits at 10⁻⁵ p.u.), and Addendum 35 records that the manuscript must not claim it.
   - l. 1237 ("scale the prices of downward active and reactive flexibility") and l. 1787 ("including downward reactive flexibility") describe the cost function correctly but suggest reactive flexibility is used.
   - Recommendation: append "(reactive-power flexibility is not offered in the case study; Section~S3)" at l. 1787, and drop "and reactive" at l. 1237. The Expert rules.

## Blocked on the author

Nothing only the author can do. The manuscript edits are the author's to make. A v9 supplement build needs the final manuscript commit to be named.

## Changed

- `63461484` — order, identities and predictions P1–P4 recorded in TASKS.md before the run.
- `1115515c` — W-fig5:
  - script `p515_s56_ms_figures_v5.py`;
  - outputs in `data/SRP1/Results/P515S56/ms_figures_v5/`;
  - logs (stderr 0 B).
  - 22/22 checks; exit 0; guards: 0 solves, 0 pickle loads, 0 model builds.
- This report's commit:
  - this report;
  - the Worker's report, kept verbatim as `data/SRP1/Results/P515S56/ms_figures_v5_WORKER_REPORT.md`. It sits beside the output directory, which stays exactly as its manifests hash it; the Worker could not write `.md` files;
  - a copy of this report in `data/SRP1/Results/P515S56/reports/` with `SHA256SUMS_2026-12-13b.txt`;
  - TASKS.md and REVISION_CONTEXT.md.
- No record, existing script, v8 file or manuscript file was changed.

**Outputs** (sha256, checked by the Planner):

| File | sha256 |
|---|---|
| `fig_b4_altA_storage_adn7_summer_2030.pdf` | `02220c1abd7fed30f56f55572f377f5e91e40f87c95cb8cdf0fa7769c412b8ed` |
| `fig_b4_altB_storage_adn7_summer_2030.pdf` (recommended) | `e6d590016266ded7b9fc3f63d55f454eaae490ac6b3372f4a9b7796da6d6dd4e` |
| `fig_b4_altC_storage_adn7_summer_2030.pdf` | `b409c575547388ac2e59d39c86d95447d0a6e30e998385e362095fb58cf5d7a2` |
| `S9_adn7_interaction_2030_summer.csv` (proposed supplement data; with `_README.md`) | `5eba7918b3150df379e25272228ef7ade6aca18759d7063a45731b0bceb2474f` |
| `attribution_budget_2030_summer.csv` (per-period power balance) | `1547ad9a7cced7db04e2c5089257a68adc5ba0b88ce386ad18720c538d18c405` |

- Previews: `preview_fig_b4_alt{A,B,C}_…_1.00textwidth{,_grayscale}.png`.
- Every plotted value has its source path, sha256 and key path in `ms_figures_v5_data.json`.
- Input hashes are in `manifest_inputs_sha256.json`; output hashes in `manifest_sha256.json` and `manifest_post_run_sha256.json`.
- Source records:
  - x0 `…/pilot_ev_v1/launches/launch_001/evals/142a02890a1d630f_x0_i1/results/SRP1_distributed_terminal.xlsx` (`ac4e3b53…`);
  - plan `…/phase2x_ev_v2/launches/launch_006/evals/241b04a8d9d43881_n5_y2030_p1_e4__settled__ev_2x/results/SRP1_distributed_terminal.xlsx` (`1897bdb7…`);
  - each cross-checked against the multiscenario, pricing, settlement-detail and component-level records of the same evaluation.

**Proposed LaTeX**, placed immediately after the paragraph at l. 1383–1387:
```latex
\begin{figure}[htbp!]
    \centering
    \includegraphics[width=1.00\textwidth]{fig_b4_storage_adn7_summer_2030.pdf}
    \caption{\textcolor{blue}{Changes in operation with the selected unit relative to coordinated operation without storage on the representative summer day of 2030: (a) net active power of the unit at node~5 (positive when charging); (b) change in the active power imported by the ADN connected at node~7; (c) change in the upward and downward flexibility activated in this ADN, negative when less flexibility is activated. The shaded interval marks period~21.}}
    \label{fig:res_adn7_interaction}
\end{figure}
```
**Numbering.** The new figure becomes Figure 3. The current Figures 3–6 become 4–7: unit operation `fig:res_unit_operation`, SoH `fig:res_soh_selected`, and the appendix figures `fig:res_soc` and `fig:res_soh`, if elsarticle numbers appendix figures in the main sequence (check in the build). Every main.tex reference uses `\ref`, so nothing breaks. `response_to_reviewers_draft.tex` hard-codes "Figure~3" and "Figure~4" (l. 195, 222–236). It already predates the results restructuring and must be renumbered when it is revised.

## Found

**Identity (P1, held).**
- E14 = `142a0289…` (no storage).
- E23 = `241b04a8…` (n5_y2030_p1_e4).
- Both: expected-profile, record price 2.0 = 1×, 300 cycles, certified and settled.
- E23 has both agings and the terminal credit.
- F matches v8 `S7_evaluation_record.csv` to the cent: 812,007,610.45 and 811,825,206.34.
- Same instance (case, lattice, scenario checksum and case-file sha all equal).

**1. The preliminary values (P2, P3 held).**

| Period 21 (20:00–21:00) | Without ESS | With ESS | Predicted |
|---|---|---|---|
| ESS net power at node 5 (MW, + charging) | 0 | −0.99901 | −0.999 |
| ADN 7 import, DSO side (MW) | 13.08935 | 14.09609 | 13.089 → 14.096 |
| ADN 7 downward activation (MW) | 27.89369 | 26.89499 | 27.894 → 26.895 |

- ADN 7, daily totals:
  - upward = downward = 76.56779 MWh without the ESS and 75.18568 MWh with it, so |up − down| ≈ 2e-10;
  - the difference is 1.382114 MWh, equal to v8 `S9_displaced_flexibility_daily.csv` at full precision. The recorded "1.38211" was a 5-decimal display value; the 4.1e-6 gap is display rounding only.
- P4 held: DN 5 / DN 7 / DN 9 = 322,780.94 / 217,805.53 / 304,778.39 €, which is 38.18 % / 25.76 % / 36.05 % of 845,364.86 € (DN 7 + DN 9 = 61.82 %). This equals v8 `S9_dn_savings_by_network.csv`.

**2. Sign conventions** (code, verified by the Worker and independently by the Advisor).
- **ESS:** pnet = pch − pdch (`model_construction_helpers.py:1007`), positive when charging, as in Fig. `fig:res_unit_operation`.
- **Flexibility:**
  - `flex_p_up` and `flex_p_down` are both ≥ 0 (`network.py:321–322`);
  - the node demand is Pd + up − down (`model_construction_helpers.py:1481`), so **upward = demand increase and downward = demand reduction**.
- **Interface import, positive from TN into the DN:**
  - DSO side: `pg_adn` = reference generator − shared ESS (`model_construction_helpers.py:1369`). The ESS power is therefore *not* part of ADN 5's exchange.
  - TSO side: `pc_adn` (l. 1315).
  - Residual on this day: at most 0.0044 kW (ADN 7) and 0.054 kW (all ADNs).
- **Pricing:** only downward activation is priced (`flexibility_cost`, l. 2132). Upward activation has no cost term.

**3. Index mapping.**
- `periods = range(24)` (`network.py:258`): zero-based index p is the interval [p, p+1] h, which is manuscript period p+1.
- SoC is end-of-interval.
- So period 21 = index 20 = 20:00–21:00.
- v8 S9 "hour h" = index h−1.
- The figure draws hourly steps over 00:00–24:00, with no interpolation.

**4. Consistency with the formulation.**
- Daily neutrality is `flex_energy_balance_p` (`model_construction_helpers.py:564`, active at `network.py:480`). It binds active power, per load, per day. Its slack is bounded and penalised, and the largest slack is below 1e-6.
- So the equal daily reductions of upward and downward energy follow from the constraint. They are not a second effect.

**5. Upward during charging versus downward during discharge.**
- Over periods 10–17 the ESS charges 2.897 MWh.
- In the same periods ADN 7's import falls by 1.415 MWh, 49 % of the charging; ADN 5 and ADN 9 make up most of the rest.
- ADN 7's upward activation falls by 1.382 MWh. That is the whole daily upward reduction, all of it in the charging window.
- The downward reduction (1.382 MWh) falls in periods 1, 8 and 21–24, **72 % of it in period 21**.

**6. Agreement with S9.** Daily displaced energy per ADN equals v8 S9 to 1e-9: ADN 5 0.7305, ADN 7 1.3821, ADN 9 0.7383 MWh. On this day ADN 7 takes 48 % of the 2.85 MWh total.

**7. Other quantities: the per-period power balance** (with minus without; the TN balance closes to 9e-11 MW).
- **Period 21:**
  - TN generators 1–3 are at Pmin in both runs; RES curtailment is zero in both runs and on every period of the day;
  - ADN 5 and ADN 9 imports change by less than 5e-4 MW;
  - ADN 7 import +1.007 MW = −0.999 MW downward + 0.008 MW extra ADN-7 losses;
  - TN losses −0.008 MW.
  - The discharge therefore appears entirely as ADN 7 import. This is the regime in which the "1 MW for 1 MW" reading holds.
- **Period 8 (morning discharge, 0.999 MW):** TN generation falls by 0.649 MW, and ADN 5 / 7 / 9 imports rise by 0.21 / 0.07 / 0.08 MW. ADN 7 is not the main recipient.
- **Period 22 (0.35 MW):** ADN 7 takes +0.05 MW, ADN 5 +0.14 and ADN 9 +0.17.
- **Idle hours:**
  - periods 2–5 and 23–24 differ by up to 0.1 MW (imports) and 0.32 MW (TN generation) with the unit idle;
  - these are redispatch differences between two separately coordinated solutions, not ESS power.
- **Reactive power and limits:**
  - downward reactive flexibility is zero (bounds pinned);
  - no branch or interface limit binds (largest loading 0.50 of rating);
  - the same 116 node-hours sit at the voltage bound in both runs.
  - None of these changes the interpretation.

**8. §4.2 at `ff4bfeb`, sentence by sentence.**
- **l. 1377–1378:** supported. 38 % / 62 %; DN 9 304.8 k€ vs DN 5 322.8 k€ makes "comparable" fair.
- **l. 1379:** "flexibility requirements" is unsupported, since procurement is economic → Decision 2.
- **l. 1383:** supported, but the day is the largest ADN-7 effect of 2030, not a typical day. ADN 7 displaced energy on the 2030 representative days: spring 0.03, summer 1.38, autumn 0.47, winter 0.35 MWh. ADN 7 is the smallest of the three networks over the horizon (25.8 %). The proposed wording says so, and the day is presented as an illustration.
- **l. 1384:**
  - "approximately 1 MW … equivalent reduction in downward flexibility" holds in **period 21**;
  - "During the evening discharge" is too broad: in period 22 ADN 7 takes 0.05 of 0.35 MW;
  - "increases its power imports" reads as a change over time, when it is a comparison with the no-storage solution.
- **l. 1385:**
  - the timing is supported: the whole upward reduction is in the charging window;
  - "required" is the wrong verb;
  - "Conversely" presents what the daily neutrality forces as an independent effect.
- **l. 1386:** "reduces the energy shifted by flexible loads in this network by 1.38 MWh" is supported. It lacks the base (76.6 MWh, so 1.8 %).
- **Elsewhere in the same subsection:**
  - l. 1391 "discharging during the evening and early morning": the unit also discharges at rated power in the morning, in period 8. Suggest "in the morning and evening".
  - All other new numbers in the subsection check against the records: 46.6 / 47.6 / 2.7 k€; 3.51 → 3.10 MWh; 2.81 → 2.48 MWh (0.8 × available energy); 1.07 → 0.99 equivalent full cycles; both SoC limits reached in summer and winter 2030.

**9. Observation versus attribution.** What the evidence supports:
- the two solutions differ only by the unit;
- in period 21, with TN supply at its lower limits in both solutions, the discharge is matched by ADN 7's import and its lower downward activation;
- over the day, ADN 7 activates 1.38 MWh less of each.

What it does not support:
- a physical transfer from node 5 to ADN 7, or any allocation of storage services;
- an hour-by-hour attribution outside period 21;
- an explanation of the horizon-wide 62 % from this day.

The proposed wording keeps to the first list.

**10. Discrepancies with the finalized v8 supplement at `ff4bfeb`** (v8 is correct for `b5e6550`):
- **Numbers no longer in the paper, or no longer in §4.2:**
  - S12 D19 (19.3 %) and D23–D26 (403.1, 439.6, 150.4 and 82.9 k€): no longer printed anywhere in `ff4bfeb`;
  - S12 D21 (+12.8 k€): the value is no longer printed; its "undetermined" class word now appears only in §4.6 and §5 (l. 1585, 1641).
- **S9 introduction:** cites the old §4.2 title "Shared ESS Investment Plan".
- **New §4.2 numbers not yet in S12:** 46.6 / 47.6 k€, 2.81 / 2.48 MWh, 1.38 MWh and the period-21 values.
- All of these are settled by Decision 4(a).

## Not confirmed

- **Bindings.** "At bound" is inferred from primal values only; the records hold no duals. Searched: the xlsx, multiscenario, pricing, settlement-detail and response records of both evaluations.
- **The idle-hour differences** (periods 2–5 and 23–24) are not attributed.
- **A 7.7e-4 MWh gap** between the xlsx and `response_terminal` daily flexibility, well inside the 0.01 MWh gate. Only the two records were compared, not the writer.
- **The figure inside a LaTeX build** was not checked; only the PNG previews at 1.00 `\textwidth` were.
- **Variability of the per-network split** between repeat evaluations of the same plan. The only gauge is the 2025–2029 placebo (both runs without storage): ≤ 2.7 k€ in total and ≤ 0.06 MWh/day per ADN.
- **A possible "host premium" (Advisor).** With the unit at node 9, ADN 9's share appears to rise. Not verified: the node-9 record matching the paper's 169.6 k€ was not identified, and two node-9 records disagree. It is not used here and would not change the proposed wording.
