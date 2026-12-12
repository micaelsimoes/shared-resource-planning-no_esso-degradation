# Revised captions for the supplement (B2 and B3), Planner, 2026-12-12

This file supersedes the B2 caption and the B3 note in `CAPTIONS.md` (sha256 `0f0808a5…`). That file is left
unchanged because both manifests of this directory hash it. Every other caption in `CAPTIONS.md` stands. The figures
and CSVs are unchanged.

Authority: the author's decisions of 2026-12-12.
- **Item 3:** the B2 caption states two things: that the figure compares two separately coordinated solutions, and that
  the hourly differences are not individually resolved.
- **Item 4:** the B3 note reads "before rounding"; units are k€; the net-saving reconciliation stays in the B3 caption.

## B2: displaced flexibility, three ADNs (supplement)

Downward active-power flexibility procured hourly in the three active distribution networks (nodes 5, 7 and 9, summed)
on the representative days of 2035, without storage and with the selected unit (top), and the flexibility displaced by
the unit (bottom). Expected-profile evaluations at the base flexibility prices (1×) after 300 coordination cycles. The
figure compares two separately coordinated solutions, so the hourly differences are not individually resolved. The unit
displaces 1.87, 2.51, 0.97 and 5.45 MWh of downward flexibility on the spring, summer, autumn and winter days. These
daily totals are more than ten times the largest daily difference between the two solutions in 2025, before the unit is
installed (0.06 MWh).

### Basis for the last sentence, which is an empirical noise scale and not a formal resolution

- **Source.** `fig_b2_per_adn_hourly.csv` (sha256 `e995b518…`), from this directory.
- **Formula.** The daily difference is Σ_{ADN ∈ {5,7,9}} Σ_h [p_down(x0) − p_down(plan)] per (year, day). Neither plan
  has storage in 2025, so the 2025 differences measure how far two separately coordinated solutions differ for reasons
  other than the unit.
- **2025 values:**
  - daily: Spring 0.058, Summer 0.000, Autumn 0.000, Winter 0.000 MWh;
  - largest hourly difference: 0.037 MW.
- **2035 values:**
  - daily: 0.97 to 5.45 MWh, which is 17 to 94 times the 2025 maximum;
  - hourly: differences reach −0.19 MW, larger than the 2025 hourly scale. They come from path differences in a run with
    the unit, so the hourly values are not interpreted individually.

Only the plan-level comparison (F(0) − F(x) against its numerical comparison terms) carries a formal resolution
(R = 10 k€). The daily and period totals are decompositions of that comparison. The noise scale above supports reading
the daily totals as aggregates, but it is not a resolution bar.

## B3: note on the supplement tables (replaces the note under each table and in the caption)

Cells sum to the totals before rounding; individual cells are not separately resolved (R = 10 k€).
