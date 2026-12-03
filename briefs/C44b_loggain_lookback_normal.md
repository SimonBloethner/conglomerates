# C44b — loggain twin of the normal lookback cells (50 runs)

**Why.** C44 Part B gave Figure 4(c) its normal-shock line under the moment rule, but the dashed loggain line
for that panel comes from pilot C's lookback block, which (like pilot D's before C44) covers Laplace and t₃ only.
The panel now shows a solid normal line without its dashed twin. Same reason as C44: no reader should wonder.

**Run.** The 50 normal lookback scenarios of pilot D (ids 2145–2194, cells 64–68: l ∈ {20, 50, 100, 200, 500} ×
α ∈ {0.1, 0.3} × 5 reps, power law) under the loggain rule with the same seeds, generated as the C44 Part A twins
were (`generate_loggain_twins`: same cell, seed and parameters, `decision_rule = 'loggain'`, `twin_id` = the pilot
D moment scenario). Pilot C ids continuing from 2205. Append to `pilot_c/tidy.csv`, block `lookback`; existing
rows byte-identical; identity count on `pilot_c/scenarios.json` as in C44.

**Results note.** `pilot_d/c44b_report.md`: K by l for normal under both rules beside the Laplace and t₃ cells;
nothing else.

**After (my side).** `paper_figures.py` draws the dashed line for all three families and the comment on the
missing twin goes; Table 3b (appendix) gains the normal rows under both rules.
