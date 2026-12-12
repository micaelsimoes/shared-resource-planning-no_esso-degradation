# Caption proposal: SoH of the selected unit under three aging settings (author item 1c, 2026-12-12)

Figure `fig_soh_selected_unit_n5.pdf` (sha256 `c8722590b5b24a893a33f48e33ef4997cce101d23bbf60cae09b1af92cfc8de3`), 1.00 \textwidth, drawn by `p515_s56_ms_figures_v4.py` (sha256 `23cce3bba4d5fa8ddb10bda3457949b0944d7ff509812c84c2b4535b441bb69f`) at git HEAD `389fd88894263efcd7c7208341776c92128d693c`.

## Caption (proposal; the Planner / author decide the text)

State of health (SoH) of the selected unit (1 MVA / 4 MWh at node 5, installed in 2030) at installation and at the end of each planning period (2030–2034 and 2035–2039) under three aging settings: cycling and calendar aging, cycling aging only, and no aging; the dash-dotted line marks the minimum SoH, 0.70. Expected-profile evaluations at the base flexibility prices (1×) after 300 coordination cycles; the SoH at the end of the second planning period is 0.774, 0.893 and 1.000, and the net saving F(0) − F(x), with the terminal value of the remaining capacity credited, is 182.4, 362.8 and 529.5 k€.

## Values behind the caption (not caption text)

| setting | record | SoH 2030 | SoH 2035 (end 2030–34) | SoH 2040 (end 2035–39) | net saving with credit (k€) | net saving without credit (k€) |
|---|---|---|---|---|---|---|
| Cycling and calendar aging | 241b04a8 | 1.0000 | 0.8782 | 0.7743 | 182.40 | 131.33 |
| Cycling aging only | 83636293 | 1.0000 | 0.9439 | 0.8929 | 362.80 | 230.19 |
| No aging | c52b52b1 | 1.0000 | 1.0000 | 1.0000 | 529.55 | 323.29 |

Objective convention: EUR of total discounted planning cost at 300 coordination cycles, 2 %, record level 2.0 (paper 1×); net saving with credit = F(0) − F(x), F = I + gross − TV; without credit = F(0) − (I + gross). Source: `degr_ladder_n5_2x_eval_v1/degr_ladder_n5_eval.json`.

Worker remark (not caption text): the 2030 point is the installation value 1.0 (initial value of the SoH chain), as the 2025 point of the reference-unit figure; segments join end-of-period values and are not modelled intra-period values.
