# P5.15 S56: interim note for the Expert, before the Part C launch (2026-12-12)

This note is for information. Nothing in it blocks the launch: every item is a reporting or wording question, and none
changes what runs. Results follow after the run.

**Sources:**
- `P5_15_S56_RESULTS_MATERIAL_REPORT.md` (`27b86687`);
- `P5_15_S56_PARTC_READY_REPORT.md` (`b7bf0248`);
- the predictions in `degr_ladder_n5_2x_v1_predictions.json` (`bb565a37`), committed before the freeze.

## Decisions the Expert may want to take now or with the results

1. **Which aging series the paper leads with for the selected plan.** For the selected plan, the aging comparison with
   the terminal credit is not like for like.
   - The credit (Eq. 4) is linear in the end-of-horizon state of health. The plan is installed in 2030 and has 1/3 of
     its calendar life left in 2040.
   - Under "No aging" the credit is therefore fixed by formula at **206.3 k€**, against 51.1 k€ of record. That is a
     +155.2 k€ shift before any change in operation, and comparable to the whole net saving of record (182.4 k€).
   - The reference unit had no such effect: its credit is 0 in every aging case, because no calendar life is left in
     2040.

   The author has already ordered the operating saving and the credit as separate rows, plus a no-credit series.

   Options when the results come:
   - (a) lead with the operating saving and the no-credit net saving, which is like for like with the reference-unit
     comparison and with the no-credit record (131.8 k€);
   - (b) lead with the net saving including the credit, with the credit row beside it.

   **Planner recommendation: (a).**
2. **The reference unit and the selected plan show different aging mechanisms.**
   - The reference unit's baseline reaches the 0.70 state-of-health limit in 2035. Part of its "no aging" gain is
     released operation once that limit stops binding.
   - The selected plan's baseline does not reach the limit (state of health 0.774 at the end). Its aging effect is
     larger available energy only.

   Text that generalises from the reference unit's aging effect to the selected plan should wait for the results.

## Method points, for the Expert's agreement on wording

3. **No-credit value for "No aging" without a separate run.**
   - With aging off, the code pins the unit's state of health at 1 in every planning period. The credit is then a
     constant, and its contribution to the throughput-dependent terms is exactly zero.
   - The minimisers are therefore the same with and without the credit, so the no-credit net saving follows as
     F(0) − (I + operating cost) from the same run.
   - The run with and without the credit is not literally the same computation: in floating point the iterations can
     differ at the level of the numerical resolution.
   - Suggested wording: "the credit is constant when aging is disabled, so the no-credit value follows from the same
     evaluation".

   A pre-launch structural check on the built model confirmed this.
   - One nuance: read literally, the model lists a second state-of-health variable in the credit expression. It belongs
     to an empty 2035 slot, is fixed at 1.0 and has coefficient 0.
   - The Planner ruled that the recorded prediction holds as functional dependence. The literal attempt is kept on
     record.
4. **Benchmark description for Section 4.** This is the proposed sentence. It describes the benchmark against
   Section 2 without referring to the original submission: "The benchmark uses the network and cost model of Section 2
   for a single scenario realization at the data-based prices (0.5×) without storage, so that the scenario-deviation and
   investment terms vanish; the two non-coordinated arrangements solve the DN problems without coordination, under a
   no-reverse-flow condition at the interfaces." The coordinated row itself allows reverse flow (4 interface-hours).
   With the condition added it costs 20.5 k€ more, which is consistent with l. 1241.
5. **Where-the-savings-arise table (B3).** The author has placed the period totals in the text and the season cells in
   the supplement, with a note that cells are not resolved individually.
   - The season cells include negative values, for example 2035–39 Winter TN generation −36.2 k€.
   - The 2025–29 row is ±2.7 k€ of offsetting re-dispatch between two runs, before the unit is installed.

   Suggested note: "cells sum to the totals; individual cells are not separately resolved (R = 10 k€)".
6. **Stochastic components (Table "scenario-set" row).** 782.6 + 280.6 + 44.4 − 944.7 = 162.9, against a net saving of
   163.0. The gap is rounding plus a 21 € numerical penalty term. A footnote is suggested.

## Recorded predictions for Part C (before any freeze)

| quantity | no aging | cycling aging only | of record |
|---|---|---|---|
| net saving with credit | 412–612 k€ | 245–465 k€ | 182.4 |
| no-credit net saving | ≥ cycling-only no-credit value, within the numerical resolution | 155–305 k€ | 131.8 |
| terminal credit | 206.3 k€ (must hold) | 90–160 k€ | 51.1 |

**Sign predictions:**
- removing aging does not lower the operating saving;
- the cycling-only no-credit value is at least 131.8 k€, within the numerical resolution.
