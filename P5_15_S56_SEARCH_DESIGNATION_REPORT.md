# P5.15 S56: designation of the frozen planning search (2026-12-11)

**Read-only review.** Nothing was solved, no code was changed and no result moved. The manuscript was read at Overleaf `0c72ad0`. The Advisor gave an independent review, and the Planner re-checked the key implementation facts.

**Verdict.** The S56 search is **not** an instance or fixed-granularity specialization of granular MADS (Audet, Le Digabel & Tribes 2019). It also inherits none of that method's convergence results. It shares the poll structure, the opportunistic ordering and stop-on-failed-poll, but the defining elements are absent or replaced.

The accurate designation is: **a derivative-free first-improvement local search over the discrete admissible set, with a fixed, user-defined neighborhood and acceptance at the comparison resolution R.**

## Decisions needed (author)

1. **Abstract, l. 143:**
   > "This paper presents a framework based on a derivative-free local search over discrete storage plans for the siting, sizing and staged installation of shared ESSs at transmission–distribution interfaces."
2. **Section 2.3, l. 992:**
   > "Algorithm~\ref{alg:shared_ess_planning_mads} is a derivative-free local search over the discrete admissible set: it evaluates a fixed, user-defined neighborhood of the incumbent~\cite{audet_dennis_2001} in a prescribed order and moves to the first confirmed improvement."

   Optional second sentence, if the MADS references stay:
   > "This poll-and-move structure is shared with direct-search methods~\cite{audet_hare_2017}; unlike mesh adaptive direct search for granular variables~\cite{audet_dennis_2006,audet_granular_2019}, the step sizes remain at the capacity increments and no convergence property of those methods is claimed."
3. **Citations.**
   - Add Audet & Dennis 2001 for user-defined discrete neighbors and optimality relative to them.
   - Add Audet & Hare 2017 for the poll and opportunistic terminology.
   - Keep the 2019 granular-MADS paper only in a contrast clause. The 2006 paper may stay there or be dropped.
4. **Wording fixes in the neighborhood description** (D6 below).
5. **Optional:** rename the LaTeX label `alg:shared_ess_planning_mads`. Readers never see it.

The existing limits on optimality claims (l. 1054, l. 1352: "no improvement beyond the comparison criterion … among the evaluated neighboring plans") match the code and stay unchanged. No global, stationarity or MADS convergence claim is made or implied.

## (A) Verified implementation facts

1. **No mesh, frame, poll-size or step-size parameter, and no update rule.**
   - Grep over `p515_s56_search_policy.py`, `p515_s56_search_driver.py`, `p515_s56_neighbourhood.py` and `p516_lattice.py` finds no mesh/frame/poll-size/MADS term (Planner re-check: 0 hits).
   - The frozen specs (`phase2x_ev_v3/phase_spec_600bbceb.json`, `phase1x_ev_v1/phase_spec_feb487b7.json`) carry R, e, k_ev, block 5, cap 80 and ceiling only.
   - Between polls only the incumbent and the last move change (`p515_s56_search_policy.py:552-553, 616-617`).
2. **Domain.** z ∈ Z^18 (3 nodes × 3 years × (P, E)) with granules 0.25 MVA / 0.5 MWh, giving 37,042 admissible plans (`p516_lattice.py:53-54, 276-312`).
3. **Neighborhood**, enumerated in full (`p515_s56_neighbourhood.py:161-227`):
   - ±1 granule on P or E of an active cohort;
   - activation of an inactive cohort at 0.25 MVA with 0.5 or 1 MWh;
   - deactivation of a smallest cohort;
   - a one-block year shift at the same size, merged into the target;
   - removal of any active cohort;
   - diagonal resizes (+1,+1), (−1,−1), (+1,+2), (−1,−2) (`:98`);
   - a budget-redistribution pair (one decrease with one increase), only when the increase alone exceeds the budget.

   |N(x)| ranges from 3 to 75 (median 39).
4. **Order.** A strict total order: alignment with the last accepted move, then class rank (`CLASS_RANK = (resize, shift, redistribute, activate, remove)`, `:112`), then changed cohorts, then label (`:180-227`).
5. **Polling.** Blocks of 5 are evaluated in parallel and classified serially. The first accepted neighbor becomes the incumbent and a new poll starts (`:507-509, 549-559, 611-623`).
6. **Acceptance** needs a settled decrease **≥ R** together with V_pair ≤ R/4, A-sum ≤ R/2 and all gates (`:312-325`; settled-direct `:340-378`). The Planner re-checked this.
   - A settled decrease in (0, R) is "unresolved" and is not accepted.
   - At half prices, neighbors are first screened at the stopping-rule depth. Only candidates go on to 300 cycles.
7. **Termination.** `complete_poll_no_accepted_candidate` (`:498-499, 582-583`). Cap 80 > 75, so a failed poll is always complete.
8. **Finite termination is elementary.** Each acceptance lowers the settled F by ≥ R on a finite set.
9. **Provenance of the MADS framing.**
   - `STEP4_DFO_METHOD.md` §3/§5.2 defines OrthoMADS with poll size Δ0 = 4, doubled on success and halved on failure. That describes the earlier s47–s53 searches and the older draft (`main_latexdiff.tex:644-685`).
   - The S56 neighborhood comes from Addendum 88 R3 (`PLANNER_BRIEF_2026-09-13.md:4442-4478`).
   - The S56 design documents contain no "MADS", "mesh" or "granular". `S56_PLAN_v4_1.md:142-162` describes opportunistic polling with the first confirmed improver accepted.

## (B) Verified facts about the cited papers

- **Audet, Le Digabel & Tribes 2019**, SIAM J. Optim. 29(2):1164–1189, doi 10.1137/18M1175872. The .bib entry is correct.
  - The method keeps a poll size Δ ∈ {1, 2, 5}×10^b and a mesh size δ ≤ Δ, floored at the granularity.
  - Δ increases on success and decreases on failure.
  - The poll is a positive spanning set inside the frame.
  - It stops when δ reaches the granularity after a failed poll.
  - Sources: the abstract, the authors' slides and their CatMADS restatement. The paper body was not read; see E.
- **Audet & Dennis 2006**, SIAM J. Optim. 17(1):188–217, doi 10.1137/040603371. Mesh and frame with a τ-update, simple decrease (from the NOMAD 4 restatement).
- **Audet & Dennis 2001**, "Pattern search algorithms for mixed variable programming", SIAM J. Optim. 11(3):573–594, doi 10.1137/S1052623499352024.
  - Local optimality is defined relative to a user-defined finite neighbor set (Def. 2.1).
  - Success is simple decrease.
  - Thm 4.4: f(x̂) ≤ f(y) for all y ∈ N(x̂).
- **Audet & Hare 2017**, *Derivative-Free and Blackbox Optimization*, Springer, doi 10.1007/978-3-319-68913-5.
- **Kolda, Lewis & Torczon 2003**, SIAM Review 45(3):385–482, doi 10.1137/S003614450242889.
- **Optional local-search references:** Hoos & Stützle, *Stochastic Local Search*, Morgan Kaufmann 2004/2005, ISBN 1-55860-872-9; Aarts & Lenstra (eds.), *Local Search in Combinatorial Optimization*, Wiley 1997 (ISBN not confirmed).

## (C) Interpretation

| MADS element | S56 | Maps? |
|---|---|---|
| mesh and frame sizes with an adaptive update (the defining element) | absent; fixed granules | no |
| poll = positive spanning set in the frame | contains all admissible ±unit coordinate steps. Removal, year shifts, redistribution pairs and (±1,±2) diagonals lie outside a unit frame and would be search-step points | partly |
| opportunistic poll ordered by the last success direction | yes | yes |
| simple decrease on one exactly evaluated f | decrease ≥ R plus V/A/gate conditions, on iteratively computed F | no |
| every poll point evaluated at the accepted fidelity | screened neighbors never reach 300 cycles | no |
| stop at minimal mesh after a failed poll | stop after the first complete failed poll | structure yes, criterion no |

- **Under the most charitable reading** (Δ fixed at the granularity, no increase on success), the search would be a degenerate fixed-step pattern search. Even that would require simple decrease on an exact f, and it would certify only that the last poll failed, which is observed directly.
- **The nearest formal framework** is Audet & Dennis 2001 with no continuous variables. It supports the neighborhood concept and the optimality notion, not the algorithm as run.
- **Rejected designations:**
  - "pattern/compass search": those methods are defined by step-length control;
  - "MADS-inspired": true historically, but uninformative;
  - "direct search" as the headline term: defensible only in the broad sense.

## (D6) Manuscript-against-code wording items

1. **l. 1004 and l. 2243 cover the same five move types**; l. 1005–1006 add resize and budget-paired moves. Use the same five names in both places.
2. **l. 1005 omits the (±1,±2) diagonals**, i.e. 0.25 MVA with 1 MWh at constant 4 h. Suggested: "jointly in the same direction (one converter increment with one or two energy increments)".
3. **l. 1004, "a smallest-size unit".** Two sizes are installed: 0.25 MVA with 0.5 or with 1 MWh.
4. **l. 1004, "shifting its installation year".** The shift goes to the adjacent investment year only, at the same size, merging with a unit already there.
5. **Algorithm 1 (l. 1027) names three classes.** The code also has "uncertified" and "not settled", which are never accepted and never counted as worse. Neither occurs as a class value in `phase2x_ev_v3` or `phase1x_ev_v1` `phase_results.json` (Planner grep; scope: those two files).
6. **"Poll" is used undefined** (l. 1031, 1036, 1046, 1053, 2247). Define it once: "the ordered evaluation of the incumbent's neighborhood".
7. **Repository, not manuscript.** `STEP4_DFO_METHOD.md` still defines the method as OrthoMADS with adaptive poll sizes. It is stale for S56, and is the likely source of the MADS framing.

## (E) Not verified

- **The 2019 and 2006 paper bodies were not read.** Their copies were unreachable and one publisher fetch was refused. Their theorem and algorithm numbers are therefore not given. The verdict does not depend on them: the disqualifying facts are in the code. One read of the 2019 algorithm box by the author would close this.
- **Audet & Dennis 2001** was read through a text proxy. Its Def. 2.1 and Thm 4.2/4.4 numbers were not checked against the SIAM version.
- **Section numbers** in Audet & Hare 2017 and Kolda et al. 2003 were not checked. Neither was the Aarts & Lenstra ISBN.
