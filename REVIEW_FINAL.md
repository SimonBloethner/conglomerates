# Final pre-submission review

Manuscript: `latex/jee-submission/`, branch `referee-fixes`, HEAD `db76852` (one commit after `6c03daa`; it only adds the hand-off brief).
Reviewed 2026-12-04 from a fresh clone. Nothing in the repository was edited; this file is the only addition and is not committed.

## Verdict

**Ready after the blocking items.** The numbers are in good shape: every table and every figure PDF regenerates from the committed data, the run counts all check out, and nothing needs a new run. What remains is prose and table notes that were not carried through the C43/C44/C44b grid extension, plus a handful of sentences that contradict the paper's own tables. Nine items are blocking because a referee reading the text against the tables will see them at once (B1–B6), or because they are visible defects in the PDF (B7–B9). All nine are text, caption or table-note edits. The should-fix list is longer but mostly one-line corrections of stale ranges.

A further section, **Framing changes before submission** (F1–F7), was added afterwards at the author's request. It is not part of the error review: it lists five small changes to how the paper presents its results, and two optional ones. F1 needs a decision from the author.

## What was checked and how

- **Build.** `pdflatex; bibtex; pdflatex; pdflatex` in a scratch copy: 0 errors, 71 pages, no undefined references or citations, no duplicate labels. A fourth pass is needed before "Label(s) may have changed" clears. BibTeX gives 6 warnings (S27).
- **Tables.** `analysis/paper_tables.py --table3c-accept` and `analysis/appendix_tables.py` rerun into a scratch folder: all 14 main-text and all 29 appendix `.tex` files are byte-identical to the committed ones.
- **Figures.** `analysis/paper_figures.py` rerun: all six PDFs rasterise identically to the committed PDFs, and the six caption `.tex` files are identical. The committed PNGs are not (S19).
- **Numbers.** Recomputed from `pilot_d/tidy.csv`, `pilot_c/tidy.csv`, `pilot_d/scenarios.json`, `pilot_c/scenarios.json`, `pilot_d/status_panel_*.csv`, `burstiness_summary.csv`, `rank_mobility.csv`, `acceptance_by_K*.csv`, `accept_composition.csv`, `alpha_scatter.csv`, `diagnostics/burn_in_c40.md` and `diagnostics/identity_*.csv`.
- **Not run.** No simulations. The test suite could not be collected here (37 collection errors from missing dependencies), so "281 tests" is unverified; a static count of `def test_` in `tests/` gives 321.

**Numbering.** The brief uses file names (Table 4, Table 3b, Table A15, Fig. 2(c)). In the PDF these are different numbers, and I use the PDF numbers below with the file in brackets:

| File | PDF | File | PDF |
|---|---|---|---|
| table1_parameters | Table 1 | table3b_window | Table B3 |
| table3c_decomposition | Table 2 | table4b_hazard | Table B12 |
| table4_owner_return | Table 3 | a15_burstiness | Table B14 |
| table2_design | Table A5 | table5_endogenous_alpha | Table B23 |
| table3_scope | Table B1 | table6b_cost_level | Table C4 |
| fig1_scope / fig6_consent / fig2_search | Fig. 2 / 3 / 4 | fig3_owner_return / fig4_hill_alpha / fig5_burstiness | Fig. 5 / 6 / 7 |

## Confirmed correct (no action)

- **Run counts.** Pilot D has 2,195 scenarios and 2,195 summary rows: 2,045 moment, 60 loggain (homogeneous), 45 cv, 45 accept. Pilot C has 2,255: 1,955 loggain, plus 255 moment and 45 replay rows that the paper does not count. So 2,045 / 2,015 / 90 hold, and Table A5 sums to 2,195 with thirteen one-factor blocks.
- **Traced runs.** 54 in `status_panel_summary.csv`, `burstiness_summary.csv` and `event_study_summary.csv` (three per family at six α); 63 family–α–rep cells in `rank_mobility.csv` (54 plus nine at α = 0). Table B8's "27 traced runs" matches `approximation_error.csv` (α ≤ 0.3 only) and nothing around it contradicts that.
- **Identity checks.** 1,995/1,995 (`identity_c38.csv`), 2,055/2,055 (`identity_c42.csv`), 2,145/2,145 (`identity_c44_design_c.csv`, `_d.csv`), 2,205/2,205 (`identity_c44b_design_c.csv`).
- **Hazard ratios** "seven to eighteen at α ≤ 0.3 and fifty to a hundred and forty at α = 0.9": Table 3 gives 7.4–18.2 and 50.8–144.3.
- **Ruin share** in Sections 4 and 5: ordinary share 0.50 (normal) and 0.22 (t₃) at α = 0.3; 0.74 and 0.55 at α = 0.9. "Half … four fifths at moderate rates, a quarter to a half at the highest" is right. See S8 for the Section 6 phrasing.
- **Costs.** Φ(40) = 0.0017 for all four forms from the Table 1 parameters; factor of eight at K = 5 (10.7 / 1.3); cost is 1.3–3.4% of the pooling gain at α = 0.3.
- **Calibration.** c* = 0.12717, 0.069, 0.158 follow from Table A3 by interpolation; α = 0 Hill medians are 1.07 / 1.06 / 1.00; α = 0 standalone floor-hit rates are 0.087 / 0.116 / 0.129, i.e. once every 8–11 periods and 12% for Laplace.
- **Scope.** "A fifth more members per tenth of α" (Laplace 3.7 → 17.2 over 0.1–0.9 is 21% per step); K/K* 0.34 / 0.46 / 0.10; search raises scope by 35–64% and triples mergers; cost level about 0.6 members per doubling; K_accept 12.4–28.2; endogenous K 14–18, pooled 95–98%, Hill 1.8–2.1; 7,630 conglomerates; ρ values in B.9.
- **Section 2.** The transfer is ξ throughout, text and figure labels agree (δ_jt, δ_jt + ξ, δ_it − ξ, δ_it), no leftover x, no weights.
- **K\*** is defined in 3.2 after Δ(K, α), before any use.
- **Abstract** is 157 words (limit 150–250); five keywords (limit 4–6); six JEL codes.
- **Citations.** Every `\cite` key is in `references.bib`; no `\url` lacks a protocol.

---

## Blocking

### B1. Conclusion says the chosen rate is "never one"; Table B23 and Section 4.3 say it is one in 12–22% of conglomerate-periods
`section6.tex:8`
> Conglomerates that set their own sharing rate choose about 0.9 and never one, because members of unequal volatility must agree.

Table B23 (`table5_endogenous_alpha.tex`) has "share at 1" of 0.22 / 0.14 / 0.12, and `section4.tex:47` says the rate "is never zero and is one in a sizeable minority of conglomerate-periods". `pilot_d/tidy.csv` confirms `alpha_adopted_share0` = 0 and `alpha_adopted_share1` medians of 0.12–0.24 across families and cost forms. "Never zero" has become "never one".

### B2. Section 4.1 says the gap to K* stays proportionally the same as cost rises; Table C4 shows it closing
`section4.tex:16`
> even at twenty times the calibrated level, scope and $K^*$ fall together, maintaining the same proportional gap (Appendix~\ref{app:cost}).

Table C4 (`table6b_cost_level.tex`): K/K* goes 0.34 → 0.49 → 0.55 → 0.70 (Laplace) and 0.10 → 0.37 → 0.47 → 0.57 (t₃) from ×1 to ×20. `appendix.tex:168` says "the ratio $K/K^*$ rises, but the reference is never reached", and `section5.tex:22` says "scope and the equal-members reference converge". Three phrasings of one fact; the Section 4.1 one is wrong.

### B3. Section 5's explanation of the exponential schedule contradicts Table 1 and Table C3
`section5.tex:22`
> The exponential schedule produces the largest conglomerates only when conglomerates set their own rate, because the schedules are equal at forty members and the most convex of them is the cheapest below that.

Two errors.
- With the Table 1 parameters the exponential form is the most expensive at every K below 40, not the cheapest: 10.7 × 10⁻⁴ at K = 5 against 1.3–2.2, and 13.0 at K = 20 against 5.1–8.6. What is lowest is its marginal cost, because b₁ = 0.013 makes it nearly flat above a large intercept.
- "Only when conglomerates set their own rate" is false. Table C3 (`a10_cost_forms.tex`) has the exponential form giving the largest K at fixed α = 0.3 in all three families (6.6 / 6.1 / 5.2).

Two related slips in `collaboration-jee.tex:249`:
> power law, linear, quadratic and exponential, with parameters set so that […] (at $K = 5$ they charge $1.3$, $1.4$, $2.2$ and $10.7 \times 10^{-4}$ per period

The four costs are listed in ascending order, not in the order of the forms just named. In the named order they are 1.4 (power law), 2.2 (linear), 1.3 (quadratic), 10.7 (exponential).
> The four forms span initially concave, linear, convex and strongly convex schedules.

None is concave: the power law has b₁ = 1.2. The "strongly convex" exponential is the flattest of the four over K ≤ 40. Its intercept of 10⁻³ is also a fixed cost in all but name, next to "We abstract from fixed costs" in the same paragraph.

### B4. Median-to-mean ratio "a third to three fifths … at α ≤ 0.3" holds only at α = 0.3
`section4.tex:43`
> the median gap is a third to three fifths of the mean at $\alpha \leq 0.3$ and approaches it only at high sharing rates, where the ordinary part dominates

From Table 3 (`table4_owner_return.tex`), median / mean:

| α | normal | Laplace | t₃ |
|---|---|---|---|
| 0.05 | 0.29 | 0.10 | 0.04 |
| 0.1 | 0.38 | 0.42 | 0.21 |
| 0.3 | 0.63 | 0.48 | 0.34 |
| 0.9 | 0.92 | 0.76 | 0.52 |

The stated range is the α = 0.3 row. Over α ≤ 0.3 it is 0.04–0.63. "Approaches it at high sharing rates" also fails for t₃, where the median is still half the mean at α = 0.9. Section 5 (`section5.tex:14`, "at those rates") is consistent with α = 0.3 once this is fixed.

### B5. Burstiness is not "within a tenth of the binomial reference" under Laplace
`section4.tex:57`
> to within a tenth of the binomial reference at $\alpha = 0.9$ under normal and Laplace shocks

Table B14 (`a15_burstiness.tex`) at α = 0.9: normal 1.04 against 0.99, Laplace 1.12 against 0.98. Normal is within 0.05; Laplace is 0.14 above, which is neither a tenth in absolute terms nor in relative terms (14%).

### B6. Ranks are not "nearly independent at lag 500 at every sharing rate"
`section5.tex:20`
> ranks are nearly independent at a lag of five hundred periods at every sharing rate

`appendix.tex:137`
> Mobility is high in every cell and ranks are nearly independent at lag 500.

Lag-500 Spearman from `pilot_d/rank_mobility.csv` (sample "all", means over replications):

| α | normal | Laplace | t₃ |
|---|---|---|---|
| 0 | 0.05 | 0.02 | 0.01 |
| 0.3 | 0.09 | 0.04 | 0.02 |
| 0.7 | 0.29 | 0.15 | 0.08 |
| 0.9 | 0.53 | 0.36 | 0.22 |

True to α = 0.5, not at 0.7–0.9. "Mobility is high in every cell" also sits badly with Table B19 at α = 0.9 (lag-100 Spearman 0.64–0.85, 11–30% of firms lifted). These sentences predate the α = 0.7/0.9 traces.

### B7. Defects in generated tables (fix in `analysis/paper_tables.py` / `appendix_tables.py`)
- **Table 1**, `tables/table1_parameters.tex:13` and `:24`: "Hill exponent 1.06 at $\alpha = 0$ (A2)" and "relaxation check (A3)". Floor calibration is Section A.3 / Table A3; burn-in is Section A.4 / Table A4. Both pointers are one off whether read as sections or as tables.
- **Table 2**, `tables/table3c_decomposition.tex:23`: "$K^*$: equal-members reference (Section 3.4)". K* is defined in Section 3.2 and Appendix A.2.
- **Table B1**, `tables/table3_scope.tex:32`: "loggain twin from pilot C, run to $\alpha = 0.5$". The table itself prints loggain K at α = 0.7 and 0.9. The note is stale after C44, and "pilot C" is internal vocabulary.
- **Table C10**, `tables/appendix/a9_nu.tex:8`: the header `share\\{}< $\tfrac12$` has a text-mode `<`, which prints as "¡" in the PDF (page 65). Needs `$<$`.
- **Table C10**, same line: the column "Hazard ratio" holds 0.06–0.25, i.e. member / standalone. Tables 3 and B12 define the hazard ratio as standalone / member (7–144). Same name, inverse quantity.
- **Table A1**, `tables/appendix/a1_kstar.tex:3`: caption "Planner's optimum $K^*$ by family, cost form and $\alpha$". Everywhere else K* is "the equal-members reference … a reference, not a prediction". "Planner's optimum" undoes that framing.

### B8. Cross-references that resolve, but to the wrong section
| Location | Text | Points to | Should be |
|---|---|---|---|
| `collaboration-jee.tex:291` | "as shown in Section~\ref{sec:conglomerates} it cancels from every share" | 3.2 | 3.1 (`sec:growth`); Table 1 already says "(3.1)" |
| `appendix.tex:46` | "Section~\ref{sec:decision} explains why it is a reference and not a prediction" | 3.3 | 3.2 |
| `section4.tex:16` | "by the marginal calculus of Section~\ref{sec:Background}" | 2 | 3.2 (the marginal gain of the K-th member) |
| `section4.tex:18` | "a third of the equal-weight gain of Section~\ref{sec:Background} at $K = 5$" | 2 | 3.2 (Δ(K, α)) |
| `section4.tex:47` | "the gain of Section~\ref{sec:Background} increases in $\alpha$ throughout" | 2 | 3.2; α does not appear in Section 2 |

Two weaker cases:
- `section4.tex:18`, "fails for the other reason Section~\ref{sec:decision} allows". The transfer argument it then states is in 3.2.
- `section4.tex:53`, "Pooling thins the upper tail by the mechanism of Section~\ref{sec:growth}". Section 3.1 describes no tail-thinning mechanism, and the next sentence supplies one itself.

### B9. Tables C10 and C11 are set inside the reference list
In the built PDF the reference list starts on page 64 (five entries), pages 65 and 66 are the sideways Tables C10 and C11, and the references resume on page 67. Other floats also land far from their text: Table B23 sits under the Appendix C heading on page 57, and Tables C6–C8 sit beside D.2 on page 63. A `\clearpage` (or `\FloatBarrier`) before `\bibliography` and at each appendix section fixes it. Table C10 has ten columns of short numbers and does not need to be sideways.

---

## Should fix

### Stale or imprecise numbers

**S1. Event-study gap range is the normal family only.** `appendix.tex:108`
> The post-entry gap is positive in every family $\times$ $\alpha$ cell (0.01--0.26 percentage points per period, rising with $\alpha$)

Table B13 (`a14_event_study.tex`): normal 0.01–0.26, Laplace 0.04–0.43, t₃ 0.06–0.50. The range is 0.01–0.50.

**S2. Accept-rule differences.** `appendix.tex:145`
> The pooled share rises by 0.02--0.11, the Hill exponent by 0.00--0.04, the within-market Herfindahl index falls by 0.004--0.012

From `pilot_d/tidy.csv` medians (accept minus main): pooled +0.024 to +0.104, Hill −0.002 to +0.038, HHI −0.0021 to −0.0086. So 0.02–0.10 and 0.002–0.009. Table B21 as printed gives the same (largest HHI difference 0.009).

**S3. "3.5–7.7" should be 3.5–7.8.** `section5.tex:10` ("The model gives 3.5--7.7 members at imposed sharing rates of a tenth to a half") and `appendix.tex:145` ("12.4--28.2 against 3.5--7.7"). Laplace at α = 0.5 is 7.76, printed as 7.8 in Tables 2, B1 and B21, and `appendix.tex:152` says "to 7.8 at $0.5$".

**S4. Loggain gap is "one to two members" only at mid-range α.** `section4.tex:18` ("forms conglomerates one to two members smaller") and `section4.tex:28` ("scope falls by one to two members"). Table B1 moment minus loggain: 0.4–0.5 at α = 0.05, 0.6–0.7 at 0.1, 1.2–1.4 at 0.3, 1.4–1.8 at 0.5, 1.5–2.5 at 0.7, 3.1–4.2 at 0.9. In relative terms it is steadier, 14–28%. The second sentence refers to Table 2 (α = 0.1–0.5), where the range is 0.6–1.8.

**S5. Size-decile pattern.** `section4.tex:38`
> flat across size deciles except for a dip in the largest

`pilot_d/status_panel_summary.csv`, `diff_dec*_mean`: under normal shocks the top decile is a jump from α = 0.3 up (0.75 against about 0.47 at α = 0.3; 3.20 against about 1.0 at α = 0.9); under Laplace it is a jump from α = 0.5. The dip is there for Laplace at α ≤ 0.3 and t₃ at α = 0.3–0.7. In the baseline cell the smallest decile dips as well (0.64 against about 0.9).

**S6. Hill slope.** `section4.tex:53`
> about 0.45 per unit of $\alpha$ up to $0.5$ and 1.5 per unit beyond, in every family

Slopes from the main-block medians, α = 0 to 0.5: 0.54 (normal), 0.56 (Laplace), 0.44 (t₃). From 0.5 to 0.9: 1.59, 1.49, 1.40. "0.45" is t₃ only; "about 0.5" covers all three. In the same sentence, "to about 2 at $\alpha = 0.9$" is 1.98 / 1.94 / 1.78.

**S7. Top-decile owners' share.** `section4.tex:53`
> rises moderately under heavier tails up to $\alpha = 0.5$ and falls again beyond it as conglomerates' members grow more equal in size

Table B18: under t₃ it does not fall (0.79, 0.79, 0.81 at α = 0.5, 0.7, 0.9). Section 5 (`section5.tex:20`) and `appendix.tex:135` both say correctly that it falls under normal and Laplace only.

**S8. Conclusion's ruin share excludes low α.** `section6.tex:8`
> a quarter to four fifths of the gain, more the heavier the tails and the lower the sharing rate, is ruin that did not happen

A quarter to four fifths is the range for α ≥ 0.3 (0.26–0.78). At α ≤ 0.1 the ruin share is 0.78–1.50 (Table 3 ordinary share 0.22 to −0.50), and `section4.tex:43` says "the whole gain is ruin protection" there. "The lower the sharing rate" invites the reader to extend a range that stops at 0.3. Separately, the ordinary share is negative at α = 0.05 in all three families (−0.20, −0.50, −0.24), which Section 4 calls "nil". The absolute amounts are small (−0.01 to −0.06 pp), but a referee will see minus signs in Table 3.

**S9. Table B3 note.** `tables/table3b_window.tex:18`: "(23--26 under normal, 35--38 under Laplace, 41--47 under $t_3$ at $\alpha = 0.3$)". Recomputed over both rules: normal 22.7–26.1, Laplace 34.1–38.4, t₃ 40.6–47.0. The Laplace floor is 34, and Table C1 prints 34 for l = 200. Also undocumented: the l = 50 column comes from the lookback block's own runs, which use different seeds from the main block (2942–2946 against 1142–1146 for t₃, α = 0.3). That is why t₃ at α = 0.3 reads 4.9 here and 4.8 in Tables 2, B1 and C2. A referee comparing the tables will ask.

**S10. Appendix ranges that describe α ≤ 0.3 while the text says "54 traced runs".** `appendix.tex:120` and `:137`.
- "MAD/SD is 0.71--0.72": members under Laplace are 0.714–0.737 over the six α in Table B15.
- "the Laplace fit beats the normal by 0.05--0.06 nats": members are 0.032–0.063.
- "decile 10 over decile 1, 1.03--1.10": true for α ≤ 0.3. At α = 0.9 the ratio is below one in every family (0.96 / 0.90 / 0.79 from `growth_distributions.csv`), so "members show a mild rising one" reverses.
- "members' ranks move 9--20\% less than standalones'": Table B20 gives 8–20% at α ≤ 0.3 and up to 37% at α = 0.9.
- "within 0.005 of what linear pooling […] predicts", and the note to Tables B16/B17 "the scale itself is what linear pooling of gross returns predicts": true for normal and Laplace at α ≤ 0.3. Under t₃ the sd ratio is up to 0.06 off the reference (0.03–0.06 at α ≤ 0.3), and at α = 0.9 all families are 0.01–0.05 off.
- Table B20 note, `a17b_rank_mobility_status.tex:30`: "members hold 84--99\% of the top decile". The table prints 1.00 for normal at α = 0.7.

**S11. Smaller mismatches in Section 4.1.** `section4.tex:12–22`
- "a tenth under $t_3$, where the reference sits at the cap of $M = 50$ markets". At α = 0.3 the t₃ reference is 47 (Tables 2, A1); it reaches 50 at α = 0.5.
- "half of the proposals to units of four or more bring a standalone just recapitalized at the floor". Table B6 has 58–72% at K = 5–8, 45–52% at K = 10, 21–38% at K = 12.
- "the binding member's estimated gain […] crosses zero two members earlier". Binding median crosses at K = 5 / 6 / 5 (Table B5); incumbent margin on floor recruits at K = 7 / 9–10 / 9–10 (Table B6). Two members under normal, three to five otherwise.
- "about one proposal in ten for a twelfth member". 0.13 for Laplace and t₃, 0.04 for normal.
- "a twenty-five-fold longer window still leaves scope under half of the theoretical reference". True for the baseline (6.6 / 16) and t₃; under normal it is 6.3 / 12 = 0.53.
- "At any positive sharing rate conglomerates form at once and come to hold most of the economy's capital". At α = 0.01 the pooled share is 0.42 under normal shocks (visible in Fig. 2(b)).
- "and that refusal, not the environment, is where most of the distance lies". Under t₃ Table B22 attributes 63–71% of the distance to the environment at α = 0.3–0.5 and 26–33% to consent. The sentence holds for normal and Laplace.

**S12. Burn-in.** `appendix.tex:59`
> every interval lies inside the tolerance. The seventeen means are all within 0.54\%

- Table A4 has the Laplace α = 0 Hill exponent at −0.52% ± 1.54, an interval of [−2.06, +1.02], outside the 2% tolerance. The source report `diagnostics/burn_in_c40.md` gives wider intervals still ([−2.73, +1.66], [−2.63, +1.55], [−2.08, +2.06], [−1.97, +2.33]). The decision rule fixed before the runs was on the means, which do pass; the sentence about intervals claims more than the data give.
- 0.54% is the report's figure. The table's largest entry is 0.52%, because the table averages per-run differences. Text and table should use one.
- "pre-registered" will prompt the question "where?"; the rule was fixed in an internal report.

**S13. Pool wipeouts.** `appendix.tex:204`: "Three pool wipeouts […] occurred in 1,995 runs". There are three in `pilot_d/tidy.csv`, all under the moment rule, among what are now 2,045 moment runs (2,195 in all).

**S14. ν = 2.5 Hill value is not from an α = 0 run.** `appendix.tex:53`: "at $c^*$ the normal and Laplace economies give 1.07 and 1.06, $t_3$ 1.00 and $\nu = 2.5$ 0.96". The ν block has only α ∈ {0.1, 0.3, 0.5} (Table A5). 0.96 is the α = 0.1 cell of Table C10; the other three figures are α = 0. Not verifiable from the repository as an α = 0 number.

**S15. Table B23's correlation column pools all four cost forms.** `tables/table5_endogenous_alpha.tex:15`. The caption and note say "power-law cost", but ρ and the counts "2,468 / 2,319 / 2,843 units" are over all four cost forms in `alpha_scatter.csv`. Under the power law alone there are 681 / 614 / 740 units and ρ = 0.03 / −0.03 / 0.02. The conclusion does not change, but the note should say what is pooled.

### Mathematical wording

**S16. Section 2 states g = μ − σ²/2 for normally distributed log returns.** `collaboration-jee.tex:155`
> Extending this example to a multiplicative process consisting of normally distributed log returns of mean $\mu$ and standard deviation $\sigma$, the time-average growth rate without sharing converges to

If log returns are N(μ, σ²), the time-average growth rate is μ. The formula belongs to a process whose arithmetic (ensemble) drift is μ. Section 3.1 uses the correct convention: the log shock has mean g and the ensemble rate is μ_m = g + σ_m²/2. So Sections 2 and 3.1 disagree on what μ is.

The same slip recurs verbally:
- `collaboration-jee.tex:172`: "compound growth is the mean log return less half its variance"
- `collaboration-jee.tex:228`: "as its mean log return less half its variance"

Compound growth is the mean log return. The second-order identity is mean (arithmetic) return less half its variance, which is what Booth and Fama state. The formulas for Δ are unaffected.

**S17. Factor of two in the entrant sentence.** `collaboration-jee.tex:243`
> lowers each incumbent's pooled variance by an amount that vanishes with $\omega$, $\alpha \sigma^2 \omega / (K - 1)$ to first order

With K − 1 equal incumbents of weight (1 − ω)/(K − 1), an incumbent's pooled variance is σ²[(1 − α + αw)² + α²((K − 2)w² + ω²)], whose derivative in ω at zero is −2ασ²/(K − 1). The variance falls by 2ασ²ω/(K − 1); the stated expression is the gain in growth (half of it). Numerical check with K − 1 = 4, α = 0.3, ω = 0.01: variance falls by 0.00149σ², against 0.00150 and 0.00075 from the two expressions. Table B6's incumbent margins match the stated expression read as a gain.

### Consistency of the argument

**S18. Why the chosen rate stops short of one.** `section4.tex:47`
> that conglomerates stop short of one is the mark of unanimity among unequal members, since a member whose volatility is below the conglomerate's has less to gain from a higher rate and can veto it. Neither the dispersion of members' volatilities nor their level drives the choice.

The second sentence is the only evidence offered on the first, and it points the other way: the correlation of a conglomerate's rate with the dispersion of its members' volatilities is −0.14 to 0.00 (`appendix.tex:152`). There is no homogeneous-market endogenous run to separate unequal volatility from the alternatives (unequal size, the window's noise, the 0.05 grid). Section 6 then states the cause flatly: "because members of unequal volatility must agree". A referee will ask for the evidence or for softer wording.

**S19. "The volatile side refuses" against "immaterial".** The abstract ("the volatile side refuses mergers between existing conglomerates"), contribution three (`collaboration-jee.tex:95`, "more volatile firms tend to refuse pooling") and Section 6 lead with the volatility veto. Section 4.1 (`section4.tex:28`) says "the conflict between members of unequal volatility is immaterial at these ranges", and Table 2's note puts it at 0.0–0.4 members. Both can be true (the veto governs who binds in conglomerate–conglomerate proposals, not scope), but the paper never says so in one place. The supporting Table B7 is also one-sided: when the entrant is calmer the volatile incumbent binds in 67–87% of proposals, but when the entrant is the more volatile side the calm incumbent still binds in 33–53%. `appendix.tex:84` "acceptance is about half that of the opposite case" is about half for normal and Laplace at K ≥ 6, 0.57–0.78 under t₃, and equal at K = 4.

**S20. "Volatility of the environment" is tail weight.** `section5.tex:10` ("scope falls with the volatility of the environment through attrition") and `section6.tex:10` ("scope falls with environment volatility"). The three families share the same interquartile range by construction, and no block varies the volatility range. What the design varies, and what the result is about, is tail weight. As worded the "one prediction" is not one the design tests.

**S21. "Every member".** Abstract ("Pooling raises every member's long-run growth") and `section5.tex:6` ("raises the time-average growth rate of every member"). The evidence is a positive mean gap in every family × α cell, replication, size decile and K-group. Nothing is shown by member volatility, and the paper's own transfer term says growth moves from volatile members to calm ones. "Members' growth in every cell" is what Table 3 supports.

**S22. Rule names.**
- `collaboration-jee.tex:279`: "Two control rules are run beside it", namely the bounded variant and the exact replay.
- `collaboration-jee.tex:296`: "2,015 under loggain and 90 under the two rule controls", where the two controls are cv and accept (Table A5).

So "the two control rules" means {loggain, cv} in 3.3 and {cv, accept} in 3.4. Further:
- "loggain rule" is first used at `collaboration-jee.tex:296` without being tied to the "bounded variant" of 3.3, and "bounded" is never explained.
- "cv" is never expanded.
- The accept rule is not introduced in Section 3 at all; it first appears as "consent switched off" in 4.1.
- "the $\nu$ block" is used in 3.4 before ν is defined.
- `section4.tex:28` "puts the base case between four other economies that share its seeds", and Table 2's caption "Scope under five rules": K* is a Monte Carlo reference, not an economy or a rule.

**S23. "Baseline", "reference cell", "base case", "unit".**
- "Baseline" is the α = 0 economy in `collaboration-jee.tex:226` and `section4.tex:10` ("in the baseline it hits the floor in 12\% of firm-periods"), and Laplace at α = 0.3 from `section4.tex:6` on.
- "Reference cell" (`section4.tex:43`, `:53`) and "base case" (`section4.tex:28`, Table 2) are used for the latter too.
- "Unit" is the tables' word for a conglomerate and appears undefined in the prose: `section4.tex:18` and `:53`, `section5.tex:10`, `appendix.tex:135`, `collaboration-jee.tex:249`.

**S24. Internal vocabulary a referee has not seen.**
- "of the earlier draft" (`appendix.tex:137`).
- "pilot C" (Table B1 note); "Pilot window" and "pilot mean" (Table A4 headers and note, and "later-minus-pilot", "pilot-window" at `appendix.tex:59`).
- "the production block", "the loggain reference block" (`appendix.tex:204`, `:208`).
- The title drawn inside Fig. B1: "Growth-rate densities, pilot D traces, all firm-periods".
- Table B13's headers "ITT DiD", "hit-free k = 10", "matched events (B)" have no note.

### Figures

**S25. Fig. 3(a) caption promises p = 1; the panel does not draw it.** `figures/fig6_consent.tex` and `CAPTIONS` in `analysis/paper_figures.py`: "under the moment and loggain rules ($p = 0.05$ and $p = 1$)". `fig6()` filters `a.p == 0.05` only. `section4.tex:18` cites the figure for "at the baseline search rate and at $p = 1$ alike". The claim itself is roughly right from `acceptance_by_K.csv` (K = 12, Laplace / normal / t₃: 0.13 / 0.04 / 0.13 at p = 0.05 against 0.10 / 0.04 / 0.11 at p = 1), though acceptance at K = 8 is about 30% lower at p = 1 (0.31 → 0.21 for Laplace).

**S26. Committed PNGs are stale.** `latex/jee-submission/figures/paper/*.png` date from commit `2aaaafa` and differ from the PDFs: `fig2_search.png` panel (c) has no normal line at all, `fig3_owner_return.png` stops at α = 0.3, and `fig1_scope.png` has loggain curves only to α = 0.5. The manuscript includes the PDFs, which are correct: all six α, all three families, dashed loggain for normal in Fig. 4(c), diamonds at 2.05 / 2.07 / 1.83 in Fig. 6. Delete or regenerate the PNGs before anyone uploads them. The folders `figures/metric_plots`, `plots`, `poly_ests`, `ridge_plots` and `share_plots` are unused leftovers in the submission directory.

**S27. Smaller figure points.**
- Fig. 7 (`fig5_burstiness`): the legend sits on the dotted binomial lines at lower left.
- Fig. 2(a) (`fig1_scope`): the legend's line samples sit beside the K* ticks at α = 0.1–0.3 and read like extra ticks.
- Fig. B1 carries a title inside the artwork and uses a different typeface and palette from Figs. 2–7.
- Springer asks for appendix figures to continue the main numbering (Fig. 8, not Fig. B1) and for files named Fig1, Fig2, …; the file names here are also offset from the printed numbers.

### Declarations, references, repository

**S28. "Every table and figure regenerates" is not true of Fig. B1.** `collaboration-jee.tex:317` and `appendix.tex:208`. Fig. B1 is drawn by `analysis/growth_distributions.py` from the firm-level traces, which the same statement says are not in the repository. Either name the script and the exception or commit the histogram data.

**S29. Placeholders (reported, not counted as errors).** "DOI to be inserted" (`collaboration-jee.tex:317`). The tag `jee-submission` does not exist yet (only `v1.0`). `diagnostics/appendix_tables.md`, named in the brief as ground truth, is behind the script: regenerating it adds the α = 0.5–0.9 rows of Tables B13 and B14 and changes two notes. The `.tex` tables are current.

**S30. Funding.** `collaboration-jee.tex:315` has "Funding: Not applicable." directly under an acknowledgement of a DFG-funded cluster (project 523317330). An editorial check may query the pair; "No funding was received for this study; computing time was provided by …" avoids it. No ORCID on the title page (requested "if available").

**S31. Title.** `collaboration-jee.tex:54` sets "Conglomerate Mergers: Effects on Growth and Competition". The brief and the header comments of `section4.tex`, `section5.tex` and `section6.tex` call the paper "Conglomerate Mergers under Multiplicative Growth". Confirm which is intended.

**S32. Reference list.**
- No entry has a DOI (`references.bib` has no `doi` field); the guidelines ask for DOIs as full links where available.
- Journal names are capitalised inconsistently ("The Journal of Finance", "The journal of finance", "The journal of Finance", "Journal of econometrics", "American economic review").
- Proper nouns in titles are lower-cased ("us firm sizes", "complex fdi", "bertrand competition yield cournot outcomes", "gibrat's law", "benford and zipf", "schumpeterian").
- Coase is cited for coordination costs as "Coase, R.H. 1988. 3. the nature of the firm: Influence"; the "3." is a lecture number, and a referee will expect Coase (1937).
- No volume: Goldberg (1974), Kreps and Scheinkman (1983), Simon (1955), Santarelli et al. (2006, a book chapter entered as an article).
- Scherer (1990) is a book entered as an article with an SSRN series as its journal.
- Messmore (1995) has a single page, "104".
- 26 entries in `references.bib` are never cited, among them `pytorch_minimal_ppo` and `schulman2017proximal` from another project. Harmless to the PDF, but the brief asks.

**S33. Montgomery (1994).** "10.7--10.9 industries" (`section5.tex:10`) is not verifiable from the repository. A web search confirmed that the article tabulates the 500 largest US public companies for 1985, 1989 and 1992, but not the means; check against her Table 1.

**S34. "noisier by an order of magnitude".** `collaboration-jee.tex:279`. I could not trace this to a table or report in the repository. Tables B8 and B9 give bias and sign-flip rates, not a noise ratio.

### Text

**S35. Remaining `\paragraph`.** `appendix.tex:107`: `\paragraph*{Growth after entry.}\label{app:eventstudy}`. The brief says there should be none.

**S36. Broken or orphaned sentences.**
- `collaboration-jee.tex:298`: "where a conglomerate counts as one conglomerate". Appendix B.7 has "a conglomerate counted as one owner".
- `collaboration-jee.tex:195`: "The range is a slice of that span, not the whole of it, which runs over seven orders of magnitude." No span has been mentioned; the antecedent was cut.
- `collaboration-jee.tex:194`: "where $F$ belong to one of three families".
- `collaboration-jee.tex:208`: "grows as $s_{it+1} = s_{it} e^{\tilde{r}}$". The subscript on r̃ is missing, and the time index is `s_{it+1}` here and `s_{i,t+1}` in 3.2.
- `collaboration-jee.tex:273`: the footnote starts lower-case ("for symmetric shocks"), is preceded by a space, has "$1-2$\%" (a minus sign, not a range) and "$\pm 5$ \%of it".
- `collaboration-jee.tex:283`: "$\alpha_C = 0.1,$ a merged" has the comma inside the math.
- `collaboration-jee.tex:235`: "pays for its calmer partners' protection as well as its own and since $\alpha$ is one rate" needs a comma before "and since".
- `section4.tex:38`: "In fact, part of the $t_3$ gain is the diversification of the within-market factor $G$ that no firm can escape by staying put." Unsupported by any table, and unclear.
- `section4.tex:26`: "The contract of whether to join a conglomerate offers no instrument".

**S37. Unlinked appendix pointers.** "(appendix)" at `collaboration-jee.tex:273` and `:287` should be `\ref`s to B.3 and A.4. Appendix B.5 (clustering of floor hits, `app:burstiness`) is never referenced from the main text; Section 4.4 cites only Fig. 7. C.4 (homogeneous) and C.5 (tail weight) are reached only through "Appendix C gives every block in full".

**S38. ε against ϵ, and one symbol for four things.** The displays in 3.2 and 3.3 use `\epsilon` (ϵ_i, ϵ_iτ); the sentences that explain them use `\varepsilon` (`collaboration-jee.tex:235`, `:279`). The same letter is the standardised shock ε_it in 3.1, a generic fluctuation in Section 2, the fluctuation of a relative return in 3.2, and the demeaned relative return plus g in 3.3.

**S39. Repetition.**
- The discount literature sentence appears twice almost verbatim: `collaboration-jee.tex:91` and `section5.tex:14` ("Early findings that diversified firms trade at a discount […] challenged on endogeneity […] and measurement […] show the discount reversing").
- Lewellen's coinsurance against compounding: `collaboration-jee.tex:89` and `section5.tex:18`.
- "One force among several": `collaboration-jee.tex:95` and `section5.tex:26`, same list.
- Cooperative diversification is defined twice: "We label this mechanism" (`collaboration-jee.tex:87`) and "We define cooperative diversification as" (`:179`).
- The volatility-drag explanation with the same two citations: `collaboration-jee.tex:83` and `:162`.
- Gibrat, Stanley and Bottazzi as evidence of multiplicative growth: `collaboration-jee.tex:83`, `:109–111`, and again at `:97`. The first paragraph of Section 2 restates the introduction ("As outlined in the introduction").
- Coase's limit to size: `collaboration-jee.tex:93`, `:177`, `:249`.
- The analyst analogy and the Booth–Fama / Erb–Harvey attribution: `collaboration-jee.tex:172` and `:279`.
- Sentences that appear twice: "which the equal-members calculation does not see" (`collaboration-jee.tex:239`, `appendix.tex:46`); "a large own loss is floored by the partners' share while a large own gain passes through" (`section4.tex:53`, `appendix.tex:120`); "the distance between a configuration of equal members and the [configuration / one] the economy offers" (`section4.tex:26` and `:32`); "a control with no knowledge, not a behavioural alternative" (`section4.tex:28`, `appendix.tex:145`, and two table notes).
- In 4.1, "Pairs are accepted whenever proposed" (`section4.tex:12`) and "they accept every pair" (`:18`); "not less willing to pool but less able to stay pooled" (`:28`) and "the firm that would gain most from pooling is the one least able to stay pooled" (`:32`).

**S40. Order of paragraphs in 4.1.** "Whether that refusal is a shortfall" (`section4.tex:26`) follows the window paragraph, two paragraphs after the refusal it refers to. It ends "Allowing for more search does not remove that friction", before search has been reported. The search paragraph (`:32`) then comes after the sentence that begins "In summary:".

---

## Framing changes before submission

Added after the review at the author's request. These are not errors. They are changes to how the paper presents itself, limited to what an editor reads first. No new runs, no new analyses, no restructuring. F1–F5 are to be implemented; F6–F7 only if the author says so.

**For the implementing agent.**
- The wording below is a draft for the author's final pass, not settled text. Mark every passage you change with a comment line `% FRAMING F<n>` directly above it so the author can find the changes.
- Do not introduce `\paragraph{}` commands. Do not touch numbers, tables or figures except where F6 says so.
- Several items overlap with findings above. Where they do, implement them together and once: F3 with S19, F4c with S22, F5 with B1 and S18.
- After the edits, rebuild and confirm 0 errors and no undefined references.

### F1. Title — AUTHOR DECISION NEEDED
`collaboration-jee.tex:54`
> \title[Conglomerate Mergers]{Conglomerate Mergers: Effects on Growth and Competition}

The paper states that product-market concentration is excluded by construction (`section4.tex:53`, `section5.tex:28`), so "Competition" promises something the paper says it does not address. Candidates:
- "Conglomerate Mergers under Multiplicative Growth" (the title in the file headers and the brief; resolves S31 as well)
- "Conglomerate Mergers: Effects on Growth and the Size Distribution"
- "Conglomerate Mergers: Effects on Growth and Industry Structure"

Do not pick one. Leave the title as it is, add `% FRAMING F1: title decision pending` above line 54, and report the three options back. Once chosen, update the header comments of `section4.tex`, `section5.tex`, `section6.tex` to match.

### F2. Reorder the contributions paragraph so the new results lead
`collaboration-jee.tex:95`, from "The paper makes four contributions." to "…depends on the capital weights of the members."

As it stands, contributions one and two restate Peters and Adamou (2022) and the portfolio/cooperative distinction already made at `:87`; the two results that are new to this paper come third and fourth. Reorder to three contributions with the known result as setup. Draft:

> We take as given that pooling is positive-sum under multiplicative dynamics \citep{peters2022ergodicity}, which makes variance reduction a self-sufficient rationale for conglomerate formation and places the risk-reduction arguments of \citet{amihud1981risk}, \citet{lewellen1971pure}, and \citet{mueller1969theory} in the framework appropriate for multiplicative growth. The paper makes three contributions, all from an agent-based model in which firms must agree to pool on a finite record and can be selected out. First, what keeps conglomerates small is consent, not cost or the environment: conglomerates expand by recruiting small firms, and the small firms who would gain most from admission have nothing to offer the incumbents and, under a contract with one sharing rate and no side payments, no way to pay them; whether that is a shortfall depends on the capital weights of the members. Second, a large part of a member's gain is avoided ruin, so that an evaluation of typical periods undervalues the arrangement, which gives a reason why cross-sectional comparisons find a diversification discount and why it reverses in a crisis. Third, we characterize what pooling does to the size distribution: it thins the upper tail within markets, lowers within-market concentration, and makes ownership more persistent.

Constraints:
- Keep every citation now in the paragraph somewhere in it (`stein1997internal`, `gertner1994internal` can go with the setup sentence or be dropped only if they remain cited elsewhere; both are cited in `section6.tex:6`).
- Keep the sentences after the contributions unchanged ("The within-market result contributes…" through "…hold these competing forces fixed.").
- The claim "more volatile firms tend to refuse pooling" and "members of unequal volatility stop short of full pooling" are deliberately not in the draft; see F3 and F5.
- Check that Section 6 and the abstract still agree with the new order; no change to the abstract is required.

### F3. State the contract condition where the consent result is first claimed
The draft in F2 does this with "under a contract with one sharing rate and no side payments". If F2 is implemented as drafted, nothing more is needed in the introduction. In addition, at `section4.tex:26` the sentence
> The contract of whether to join a conglomerate offers no instrument --- one rate for the whole conglomerate, no side payments --- by which the recruit could pay for admission, so the firms, who know the weights, refuse.

should say plainly that this is a property of the contract assumed in Section 3.2, not of pooling. Draft: "The contract of Section~\ref{sec:conglomerates} offers no instrument --- one rate for the whole conglomerate, no side payments --- by which the recruit could pay for admission, so the incumbents, who know the weights, refuse; the result is conditional on that contract." This also fixes the awkward opening noted in S36.

Reconcile with S19 in the same pass: wherever the volatility veto is headlined (abstract, `section6.tex:8`), make sure the text also carries that it governs who refuses in conglomerate–conglomerate proposals and accounts for at most 0.4 members of scope.

### F4. Three scope conditions, one or two sentences each

**F4a. Common drift.** `collaboration-jee.tex:197`, after "…and we set $g = 0.055$." Add:
> The common drift is deliberate: every firm has the same long-run growth, so the floor selects on realized shocks alone, pooling cannot subsidize a worse business, and any gain from pooling is a gain from reduced fluctuations.

**F4b. Same point where selection is discussed.** `section5.tex:8`, after "A firm that reaches it has been selected out…". Add one clause or sentence acknowledging that with a common drift this is selection on realized history, not on capability, and that differences in capability are outside the model. Draft: "With a common drift what is selected is realized history, not capability; firms that differ in capability are outside the model."

**F4c. The exact-replay control.** `collaboration-jee.tex:279`. The defence of the moment rule is at the end of a paragraph of about 450 words. Break the paragraph before "Two control rules are run beside it" so the controls form their own paragraph, and open it by naming what they answer. Draft opening:
> The moment rule gives firms the knowledge that fluctuations lower compound growth. Two rules that do not are run beside it and reported in the appendix: …

Then keep the existing text, and in the same edit name the rules as S22 asks: tie "bounded variant" to "the loggain rule", say what "cv" stands for, and introduce the accept rule here in one sentence so that 3.4's "the two rule controls" and Table A5 refer to things Section 3 has defined. The closing sentence "Nothing below depends on the second-order approximation; the moment rule is the base case because it is the estimate practitioners make." stays.

### F5. The chosen sharing rate: say what the evidence supports
Implement together with B1 and S18.

`section4.tex:47`
> that conglomerates stop short of one is the mark of unanimity among unequal members, since a member whose volatility is below the conglomerate's has less to gain from a higher rate and can veto it. Neither the dispersion of members' volatilities nor their level drives the choice.

Draft: "that the average stays short of one is what unanimity among unequal members would produce, since a member with less to gain from a higher rate can veto it; the runs do not isolate which inequality binds, and the rate is uncorrelated with both the dispersion and the level of members' volatilities."

`section6.tex:8`
> Conglomerates that set their own sharing rate choose about 0.9 and never one, because members of unequal volatility must agree.

Draft: "Conglomerates that set their own sharing rate choose about 0.9 on average, never zero and full pooling in a minority of periods, as unanimity among unequal members allows."

Also drop "members of unequal volatility stop short of full pooling" from the contributions list (already done in the F2 draft).

### F6. Optional, only on the author's instruction: scope table in the main text
Section 4.1 argues from the scope table throughout but the table is in Appendix B.1 (`\input{tables/table3_scope.tex}` at `appendix.tex:75`). Moving the `\input` to `section4.tex` after line 12 makes it Table 2 and renumbers the decomposition and owner tables to 3 and 4 and the appendix B tables down by one. If done:
- Reword `appendix.tex:73`, which introduces the table as an appendix table.
- Fix the hard-coded pointers in generated notes at the same time (B7); no other hard-coded table numbers were found in the prose.
- Rebuild and check float placement around Figures 2–4.

### F7. Optional, only on the author's instruction: lighter ergodicity vocabulary
Where "time-average growth rate" is first introduced (`collaboration-jee.tex:83`, `:103`), the text already glosses it as the geometric mean. No rewrite is proposed. The one substantive fix in this area is S16 (the log-return wording), which should be made regardless.

---

## Optional

**O1. Spelling.** Mostly American (-ize, "modeling") with British forms mixed in: "unfavourable", "judgement", "recentred", "recentring", "artefact", "behaviour", "behavioural", "towards" (once, against "toward" once). "per cent" four times against "\%" 27 times, including "13--15\%" and "12\%" in running text. "U.S." twice and "US" four times.

**O2. Number formatting.**
- `collaboration-jee.tex:287`: "$T = 11,000$", "$8,000$", "$16,000$" in math mode print as "11, 000". The appendix uses `11{,}000`.
- `collaboration-jee.tex:109`: "$\beta \approx 0.15-0.20$" is a minus sign.
- Negative numbers in generated tables use a hyphen ("-0.20", "-9.6 (-194\%)").
- Tables B5–B7 and C11 print "2.7e-03".
- Table headers set K, N, c, M and D upright where the text has them in italics.

**O3. Dashes.** Seven unspaced "---" (abstract, 1, 4.1, 4.4) against twenty spaced " --- ".

**O4. Phrasing.** "Conglomerative mergers" (`collaboration-jee.tex:79`, twice) against "conglomerate mergers" elsewhere. "\citet{lewellen1971pure}'s" and "\citet{stein1997internal}'s" print as "Lewellen (1971)'s". "ranging from industrial organization […], international trade […], to finance" lacks parallel structure. "equation~\ref" (`collaboration-jee.tex:170`) against "Equation~\ref" elsewhere.

**O5. Table B14 lists Laplace before normal;** every other table has normal first.

**O6. Section 4 result not used later.** The clustering of floor hits (`section4.tex:57`) is not taken up in Section 5, Section 6 or the abstract, although 3.1 announces it.

**O7. Softer wordings a referee may question.**
- `section4.tex:63`: "the floor level sets the tail and little else". At c = 0.35 scope falls 19%, the pooled share goes from 0.91 to 0.74 and floor exits from 36 to 60 (Table C1).
- `section4.tex:63`: "economy size matters only through the number of firms per market". M moves scope by 0.5–0.6 members, as Section 5 says.
- `section4.tex:38`: "It is close to linear in $\alpha$". The Laplace gap is 0.85, 1.31, 1.70, 1.93 at α = 0.3–0.9.
- `section5.tex:10`: "that it overshoots at full pooling", where the chosen rate is 0.9.

**O8. Source hygiene.** The header comment of `collaboration-jee.tex` (lines 6–8) says all `\input` commands should be replaced by file contents for submission; the master still has them, with files in subdirectories. Unused in the preamble: the five colour definitions, `listings`, `mathrsfs`, `multirow`, `manyfoot`. Springer's title block prints "Corresponding author(s). E-mail(s): …;" with a trailing semicolon, and the affiliation reads "Wien, 1010, Vienna, Austria".

**O9. Pilot C holds 300 runs the paper does not mention** (255 moment, 45 replay). The stated counts are right; the Data availability phrase "the per-run summaries of every block" covers more than the paper describes.
