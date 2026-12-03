# C44 — Complete the grids the figures show

**Why.** Four figures stop short of the main grid for no reason a reader can see: the loggain twin ends at
α = 0.5 (Figure 2a), the window panel has no normal-shock line (Figure 4c), and the owner-return and
burstiness panels end at α = 0.3 (Figures 5 and 7), because the traced runs exist only there. Each gap is a
design accident, not a result. Every extension so far (C43, the α = 0.9 cell) has continued the visible trend;
this brief fills the remaining gaps so that no panel invites the reading that data were left out.
Three parts, 137 runs in all; parts are independent and can run in parallel.

## Part A — loggain twin at α ∈ {0.6, 0.7, 0.8, 0.9} (60 runs)

The main power-law scenarios of each family and rep at those four α (i.e. the `alpha-gap` and `alpha-0.9`
scenarios of pilot D) run under the loggain rule, with the same seeds, exactly as the pilot C twins of the main
block were generated: `decision_rule = 'loggain'`, `twin_id` pointing at the pilot D moment scenario, everything
else inherited. 3 families × 4 α × 5 reps = 60 runs. Append to `pilot_c/tidy.csv` with `block` = the source
block name (`alpha-gap`, `alpha-0.9`); existing rows byte-identical.

## Part B — lookback block for normal shocks (50 runs)

`generate_lookback_block` with `normal` added to its family list, so that the normal cells match the existing
Laplace and t₃ cells one for one: l ∈ {20, 50, 100, 200, 500} × α ∈ {0.1, 0.3} × 5 reps, power-law cost,
moment rule, seeds from `cell_seed` as for the other two families. 50 runs, scenario ids continuing from 2145.
Append to `pilot_d/tidy.csv` and `pilot_d/scenarios.json`; the 2,145 existing scenarios byte-identical
(identity check as in C43, report the count).

## Part C — traced runs at α ∈ {0.5, 0.7, 0.9} (27 traced runs)

`analysis/run_traces.py` with `ALPHAS = [0.5, 0.7, 0.9]` on the main (α = 0.5), `alpha-gap` (0.7) and
`alpha-0.9` (0.9) power-law scenarios, reps 0–2, so that the selection mirrors the existing 27 traces at
{0.05, 0.1, 0.3}. Then the full trace pipeline on the new traces, unchanged: `status_panel.py` and
`run_decomposition.py` (Figure 5, Table 4, tables A-owner-by-K and A-hazard), `burstiness.py` (Figure 7,
Table A15), `growth_distributions.py` (Table A16, A16b, the density figure), `rank_mobility.py` (A17, A17b),
`event_study.py` (A14). Append to the respective summary files (`status_panel_summary.csv`,
`status_panel_decomposition.csv`, `burstiness_summary.csv`, the growth and mobility files); existing rows
byte-identical.

Two things to report rather than fix. (i) At α = 0.9 members hold about 98% of capital, so standalones are
few and the within market × decile comparison of the status panel may have empty or thin cells; report the
number of standalone firm-periods per cell beside the gap, and leave a cell empty rather than pool across
deciles. (ii) The traced runs at high α are slower (about 8 minutes each at α = 0.9 before tracing); plan the
walltime accordingly.

## What this must not do

No change to the model code, the floor, the cost, the seeds of existing cells, the trace format or the summary
schemas. If any existing scenario or summary row changes, stop and report.

## Results note

`pilot_d/c44_report.md`: for each part, the new cells' medians beside the adjacent existing cells (Part A:
K loggain beside K moment at 0.5–0.9; Part B: K by l for normal beside Laplace; Part C: gap mean/median, hazard
ratio, dispersion index by α for 0.3 → 0.9), and the identity counts. No reading of the results.

## After the results are on the repo (my side)

`paper_figures.py`: Figure 2(a)'s dashed twin runs to 0.9; Figure 4(c) gets the normal line; Figures 5 and 7
run to 0.9 (six α values). `paper_tables.py` / `appendix_tables.py`: Table 3's loggain column at 0.7 and 0.9,
Table 4 and its appendix companions, A14–A17 gain the three α rows. Text: the owner-return and burstiness
sentences in 4.3 and 4.6 are re-read against the new cells, whichever way they come out; the caption notes
added in 62bf5b5 come out again.
