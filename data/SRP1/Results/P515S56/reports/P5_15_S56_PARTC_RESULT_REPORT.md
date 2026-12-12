# P5.15 S56 Part C: the selected plan under three aging settings (result)

Planner, 2026-12-12. Order: the author's decisions on `27b86687` (Part C), with the Expert's reply to `4b05aef5`
(option (a): lead with the operating saving and the no-credit net saving; show the terminal credit as a separate row).

**Objective convention for every table.**
- Units: € of total discounted planning cost at 2 %, after 300 coordination cycles, at the base flexibility prices (1×;
  record label 2.0).
- F = I + gross − TV, with gross = `gross_operational_cost` (settlement excluded) and TV the terminal credit of Eq. (4).
- Operating saving = gross(0) − gross(x).
- Net saving = F(0) − F(x).
- No-credit net saving = F(0) − (I + gross(x)).
- The no-storage reference is `142a0289`: F(0) = gross(0) = 812,007,610.45.

## Decisions needed

1. **Caption of the state-of-health figure.**
   - The Worker's proposal quotes the net saving with the credit (182.4 / 362.8 / 529.5 k€). Under the Expert's option (a)
     it should quote the no-credit net saving instead.
   - Proposed caption: "State of health of the selected unit (1 MVA / 4 MWh at node 5, installed in 2030) at installation
     and at the end of each planning period under three aging settings, from expected-profile evaluations at the base
     flexibility prices (1×) after 300 coordination cycles; the dash-dotted line marks the minimum state of health
     (0.70). The state of health at the end of the second planning period is 0.774, 0.893 and 1.000; the net saving
     without the terminal credit is 131.8, 229.5 and 323.3 k€."
   - **Recommendation:** this caption.
2. **Which no-credit value to quote for "Cycling and calendar aging".**
   - **131.8 k€:** the no-credit evaluation of record. The credit is removed from the operating problem and the dispatch
     is re-optimised. This matches how the cycling-only value (229.5 k€) was obtained.
   - **131.3 k€:** the credit removed from the evaluation with the credit, with the dispatch fixed.
   - The two differ by 0.48 k€, below their numerical comparison term.
   - **Recommendation:** 131.8 k€, so all three values come from re-optimised evaluations. For no aging the two forms
     coincide, because the credit is a constant there.

## Blocked on the author

- **Push:** everything after `4b05aef5`, through this commit.

## Changed

| commit | content |
|---|---|
| `eefe7dcf` | `ms_figures_v3/`: Figure B2 for the three ADNs, B3 supplement tables, `CAPTIONS_REVISED_2026-12-12.md` |
| `2e004928` | `p515_s56_degr_ladder_n5_supplement.py`: convergence, failure and resource columns. The precedent script is unedited. |
| `38e2ce89` | evidence: `degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json` (80412e35…, 40/40), `degr_ladder_n5_2x_supplement_v1/` (28/28), the run root's committable files, the queue log, `degr_ladder_n5_2x_evidence_manifest_sha256.json` (c6c76e62…; 5,888 files, of which 5,762 are hash-recorded only) |
| `389fd888`, `c6f44668` | `p515_s56_ms_figures_v4.py`; `ms_figures_v4/fig_soh_selected_unit_n5.pdf` (c8722590…, 9/9) |
| this commit | this report; `data/SRP1/Results/P515S56/reports/` (byte-identical copies of the three Expert-facing reports, plus a sha256 list); TASKS.md |

**The run.**
- Spec `degr_ladder_n5_2x_v1/pilot_spec_e4bf7a60.json`, launched by the author at head `4b05aef5`, 2026-12-12
  11:16:44Z → 13:41:58Z.
- Exit 0 for the launch and all three evaluations; stderr 0 B.
- No configuration was changed beyond the three frozen entries:
  - **A:** no aging, with the credit in the operating problem;
  - **B:** cycling aging only, with the credit;
  - **C:** cycling aging only, without the credit.
- Evaluation and figure: zero solves under armed guards. The run root was read only; the re-hash shows 0 mismatches.

## Found

### The aging series, in the Expert's order (k€)

| | Cycling and calendar aging (of record) | Cycling aging only | No aging |
|---|---|---|---|
| **operating saving** | 1,076.0 | 1,174.9 | 1,268.0 |
| – avoided DN flexibility | 845.4 | 902.4 | 975.3 |
| – avoided TN generation | 230.6 | 272.5 | 292.6 |
| **no-credit net saving** (re-optimised without credit) | **131.8** (`fc26835384f0c04b`) | **229.5** (C) | **323.3** (A, by identity) |
| terminal credit (separate row) | 51.1 | 132.6 | 206.3 |
| net saving with credit | 182.4 | 362.8 | 529.5 |
| investment cost | 944.7 | 944.7 | 944.7 |
| EFC/day, 2030–34 / 2035–39 | 1.068 / 0.989 | 1.134 / 1.092 | 1.339 / 1.340 |
| available-energy fraction = SoH at end of period, 2030–34 / 2035–39 | 0.878 / 0.774 | 0.944 / 0.893 | 1 / 1 |
| comparison vs no storage: V_pair / class | 469 € / improver | 456 € / improver | 505 € / improver |

Notes on the table:
- **Operating-saving rows** are taken from the evaluations with the credit (baseline, B and A).
- **Residual.** Operating saving minus its two components leaves a 12.60 € numerical slack term, the same in every row.
- **"Improver".** All rows are improvers both under the settled rule and in the reporting class.

**Like-for-like increments (no-credit, re-optimised).** Each increment is at least 100 times its numerical comparison
term.
- Removing calendar aging: **+97.6 k€** (C − the no-credit record; V_pair 745 €).
- Then removing cycling aging: **+93.8 k€** (A no-credit − C; V_pair 852 €).
- In total, aging lowers the no-credit net saving by **191.5 k€**.

**The terminal credit.**
- It rises from 51.1 through 132.6 to 206.3 k€.
- Under no aging it equals the bound computed beforehand from Eq. (4), 206,259.63 €, to a relative 2.2e-16, and it is
  constant over all 300 cycles.

**Selected-plan figures for the paper** (Expert ruling 2):
- The selected plan never reaches the 0.70 limit: its lowest state of health is 0.774.
- Its aging effect is a smaller available energy and the throughput it may use.
- The reference unit's state-of-health-limit effect is not present here.

### Dispatch with and without the credit (the Expert's item 3, and an observation)

**No aging.**
- With aging off, D = 0 and SoH = 1 exactly in both planning periods.
- The structural check before launch (P5) showed that the credit is a constant on the feasible set.
- The no-credit value therefore follows from run A by identity. This uses the wording the Expert accepted.

**Cycling aging only, with the credit (B) and without it (C).**
- Their operating costs differ by **0.74 k€**, which is 0.79 times their comparison term: **indeterminate**.
- The pair of record (cycling and calendar aging) differs by 0.48 k€.
- Without the credit, the unit cycles more and ends at a lower SoH:
  - EFC/day 1.26 / 1.21 against 1.13 / 1.09;
  - SoH 0.882 against 0.893.

**Interpretation, not established beyond this.**
- The credit in the operating problem puts a price on throughput, which preserves state of health for the terminal
  value. The equivalent full cycles show that this changes operation, but operating cost is flat to within the
  resolution.
- The DN/TN split of B and C differs by ±10 k€ in opposite directions. It is a decomposition of an indeterminate
  difference and is not interpreted.

### Predictions (recorded in `bb565a37` before the freeze; scored by the evaluator)

| id | prediction | outcome |
|---|---|---|
| M | 300 cycles; settled checks; 5/5 limits; 0 unrecovered failures; TV flag read back; A: D = 0, SoH = 1 | **held** (failures recovered: A 17/17, B 36/36, C 15/15; baseline 13/13) |
| S1 | TV(A) = 206,259.63 within 1e-6, and constant | **held** (2.2e-16; range 0) |
| S2 | operating saving does not fall as aging is removed | **held** (−93.1 k€ and −98.9 k€ in gross, against V_pair of 0.9 / 0.8 k€) |
| S3 | C no-credit ≥ 131.8 − V; A no-credit ≥ C − V | **held** (229.5; 323.3) |
| P1 | operating saving: B ∈ [1,100, 1,250] k€; A ∈ [1,150, 1,350] k€ | **held** (1,174.9; 1,268.0) |
| P2 | B terminal SoH ∈ [0.84, 0.92]; TV(B) ∈ [90, 160] k€ | **held** (0.893; 132.6) |
| P3 | net saving with credit: A ∈ [411.6, 611.6] k€, B ∈ [245.3, 465.3] k€; both resolved over 182.4 | **held** (529.5; 362.8) |
| P4 | C no-credit net saving ∈ [155, 305] k€ | **held** (229.5) |
| P5 | structural check of the A credit before launch | **held**, on the Planner's ruling (functional dependence; the literal attempt is kept) |
| T | wall ≤ 3.1 h; RSS ≤ 3.3 GiB; ≤ 2.6 GiB written per evaluation | **held** (2.42 h; ≤ 2.73 GiB; ≤ 2.37 GiB) |

**Convergence.**
- Every run settled.
- The terminal step is at most 5.4e-4 of its threshold. This is the terminal-step-to-threshold ratio:
  - A: 4.9e-4;
  - B: 5.4e-4;
  - C: 3.6e-4;
  - baseline: 5.2e-4.
- The would-be certification cycle is 165 to 168.

**Planner check.** I recomputed I, gross, TV, F, every saving, EFC/day and SoH for A, B and C directly from each
`s56_cost_breakdown.json`. All agree with the evaluator to the cent.

### Computing time of the scenario-set evaluations (Expert item 6)

Source: `ms_accounting_v1/ms_accounting.json`, family `sp_2x`. Three evaluations, each launched on its own (one at a
time).

| plan | evaluation process | launch wall time |
|---|---|---|
| no storage | 17.99 h | 18.00 h |
| selected plan | 19.21 h | 19.22 h |
| reference unit | 19.73 h | 19.74 h |
| **total** | **56.93 h** | **56.96 h** |

- Appendix B.2's "57 h" is correct at the nearest hour.
- The calendar span from first start to last finish is 63.70 h, because of gaps between the launches.
- A 0.50 h smoke test is excluded, as it is from the 110 evaluations.

### Part C computing time (for Appendix B.2)

- 1 run, 3 evaluations at the same time, 2.42 h wall.
- Per evaluation: 2.37 / 2.40 / 2.42 h.

## Not confirmed

- **Mechanism of B's concentrated local failures.** 27 of B's 36 are in DSO case33_1 2035 Winter, cycles 25–116. All
  were recovered, and none was left unrecovered.
- **Why the DN/TN split of B and C differs.** Not examined (see above).
- **A latent defect in a precedent helper.** The helper `ipopt_exit_line` reads the last EXIT line of an appended log.
  In this launch it agreed with the per-attempt reading for all 95 failures. The new supplement records both readings.
- **Font sizes of the state-of-health figure.** Not measured against the Overleaf layout.
