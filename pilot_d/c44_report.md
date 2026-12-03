# C44: complete the grids the figures show

Medians over 5 reps (Parts A, B) and means over the 3 traced reps (Part C, as Tables 4, A14–A17). Pilot D, power law, main IQR range, T = 11,000, retained window 8,000–11,000. New cells are marked *.

## Part A: loggain twin at α = 0.6–0.9

K (mean members per conglomerate). Moment: pilot D blocks `main` (α = 0.5), `alpha-gap` (0.6–0.8), `alpha-0.9`. Loggain: pilot C block `main` (α = 0.5) and the C44 twins (pilot C ids 2145–2204, blocks `alpha-gap`, `alpha-0.9`; same seeds). Pooled capital share and Hill exponent beside.

| family | α | K moment | K loggain | loggain / moment | pooled share moment | pooled share loggain | Hill moment | Hill loggain |
|---|---|---|---|---|---|---|---|---|
| normal | 0.5 | 7.70 | 6.34 | 0.823 | 0.956 | 0.912 | 1.342 | 1.316 |
| normal | 0.6* | 9.30 | 7.79 | 0.837 | 0.963 | 0.952 | 1.438 | 1.413 |
| normal | 0.7* | 10.92 | 9.38 | 0.859 | 0.969 | 0.961 | 1.553 | 1.537 |
| normal | 0.8* | 13.12 | 11.34 | 0.865 | 0.976 | 0.968 | 1.691 | 1.713 |
| normal | 0.9* | 15.99 | 12.86 | 0.804 | 0.980 | 0.967 | 1.978 | 1.893 |
| Laplace | 0.5 | 7.76 | 5.95 | 0.766 | 0.934 | 0.906 | 1.344 | 1.329 |
| Laplace | 0.6* | 9.34 | 7.37 | 0.789 | 0.945 | 0.933 | 1.417 | 1.410 |
| Laplace | 0.7* | 11.54 | 9.01 | 0.781 | 0.953 | 0.943 | 1.540 | 1.520 |
| Laplace | 0.8* | 14.07 | 10.98 | 0.781 | 0.959 | 0.951 | 1.707 | 1.718 |
| Laplace | 0.9* | 17.20 | 13.01 | 0.757 | 0.966 | 0.954 | 1.942 | 1.916 |
| t₃ | 0.5 | 6.78 | 5.06 | 0.747 | 0.920 | 0.884 | 1.221 | 1.182 |
| t₃ | 0.6* | 8.03 | 6.17 | 0.769 | 0.930 | 0.909 | 1.308 | 1.280 |
| t₃ | 0.7* | 9.60 | 7.30 | 0.760 | 0.936 | 0.920 | 1.428 | 1.386 |
| t₃ | 0.8* | 11.57 | 8.67 | 0.749 | 0.945 | 0.929 | 1.563 | 1.506 |
| t₃ | 0.9* | 13.94 | 10.05 | 0.721 | 0.950 | 0.934 | 1.783 | 1.720 |

## Part B: lookback block for normal shocks

K by window length l, block `lookback` (normal: C44, pilot D ids 2145–2194*; Laplace and t₃: inherited). Last row of each α: the main block (l = 50, its own cell and seeds), for reference.

**α = 0.1**

| l | normal* | Laplace | t₃ |
|---|---|---|---|
| 20 | 3.57 | 3.43 | 3.21 |
| 50 | 3.72 | 3.70 | 3.47 |
| 100 | 3.84 | 3.92 | 3.66 |
| 200 | 3.93 | 4.11 | 3.79 |
| 500 | 4.21 | 4.59 | 4.07 |
| main, l = 50 | 3.68 | 3.71 | 3.47 |

**α = 0.3**

| l | normal* | Laplace | t₃ |
|---|---|---|---|
| 20 | 5.16 | 4.82 | 4.26 |
| 50 | 5.48 | 5.38 | 4.86 |
| 100 | 5.73 | 5.77 | 5.19 |
| 200 | 5.97 | 6.12 | 5.23 |
| 500 | 6.28 | 6.64 | 5.39 |
| main, l = 50 | 5.48 | 5.40 | 4.84 |

Hill exponent by l (same cells):

| α | l | normal* | Laplace | t₃ |
|---|---|---|---|---|
| 0.1 | 20 | 1.097 | 1.082 | 1.018 |
| 0.1 | 50 | 1.122 | 1.097 | 1.032 |
| 0.1 | 100 | 1.111 | 1.107 | 1.040 |
| 0.1 | 200 | 1.116 | 1.102 | 1.013 |
| 0.1 | 500 | 1.107 | 1.106 | 1.026 |
| 0.3 | 20 | 1.205 | 1.193 | 1.090 |
| 0.3 | 50 | 1.230 | 1.199 | 1.111 |
| 0.3 | 100 | 1.193 | 1.198 | 1.137 |
| 0.3 | 200 | 1.204 | 1.208 | 1.097 |
| 0.3 | 500 | 1.203 | 1.203 | 1.107 |

## Part C: traced runs at α = 0.5, 0.7, 0.9

Owner-return gap (member − standalone within market × size decile, pp per period; Table 4), ordinary-period share, hazard ratio (standalone / member floor rate), index of dispersion of floor hits (median over markets; Figure 7 / Table A15) and its binomial reference. Means over reps 0–2. Standalone firm-periods per (market × decile) cell: median over the 500 cells; "cells used" = cells holding both statuses (cells without a standalone are left empty, not pooled across deciles); "member weight in used cells" = share of member firm-periods that the gap uses. Cell counts for α = 0.3 from the C37 traces, same code.

| family | α | gap mean | gap median | ordinary share | hazard ratio | floor m / s | D median | D binomial | standalone share of firm-periods | standalone fp per cell (median) | cells used / 500 | member weight in used cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | 0.3 | 0.509 | 0.320 | 0.50 | 18.2 | 0.0107 / 0.1948 | 2.363 | 0.940 | 0.2649 | 2490 | 499.7 | 0.9991 |
| normal | 0.5* | 0.844 | 0.664 | 0.62 | 29.8 | 0.0062 / 0.1858 | 1.781 | 0.960 | 0.1900 | 1390 | 499.3 | 0.9984 |
| normal | 0.7* | 1.116 | 0.972 | 0.69 | 57.3 | 0.0029 / 0.1683 | 1.340 | 0.977 | 0.1231 | 683 | 495.7 | 0.9901 |
| normal | 0.9* | 1.303 | 1.189 | 0.74 | 144.3 | 0.0010 / 0.1405 | 1.036 | 0.989 | 0.0693 | 264 | 483.0 | 0.9635 |
| Laplace | 0.3 | 0.845 | 0.413 | 0.38 | 13.9 | 0.0160 / 0.2226 | 2.833 | 0.916 | 0.3265 | 3558 | 488.0 | 1.0000 |
| Laplace | 0.5* | 1.308 | 0.756 | 0.51 | 22.1 | 0.0098 / 0.2165 | 2.135 | 0.939 | 0.2461 | 2180 | 499.7 | 0.9991 |
| Laplace | 0.7* | 1.695 | 1.123 | 0.61 | 41.3 | 0.0049 / 0.2027 | 1.525 | 0.962 | 0.1676 | 1129 | 500.0 | 1.0000 |
| Laplace | 0.9* | 1.929 | 1.466 | 0.69 | 95.7 | 0.0018 / 0.1762 | 1.117 | 0.980 | 0.1013 | 487 | 499.3 | 0.9985 |
| t₃ | 0.3 | 1.193 | 0.403 | 0.22 | 11.7 | 0.0199 / 0.2318 | 3.795 | 0.901 | 0.3738 | 4488 | 478.7 | 1.0000 |
| t₃ | 0.5* | 1.743 | 0.697 | 0.34 | 17.5 | 0.0131 / 0.2298 | 2.980 | 0.922 | 0.2977 | 2964 | 494.7 | 1.0000 |
| t₃ | 0.7* | 2.127 | 0.965 | 0.44 | 28.3 | 0.0078 / 0.2212 | 2.033 | 0.943 | 0.2288 | 1857 | 500.0 | 1.0000 |
| t₃ | 0.9* | 2.497 | 1.287 | 0.55 | 50.8 | 0.0041 / 0.2073 | 1.425 | 0.962 | 0.1675 | 984 | 500.0 | 1.0000 |

Standalone firm-periods per cell by size decile (median over markets; mean over reps), and cells without a standalone (of 50 markets):

| family | α | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | cells without standalone, D1 … D10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Laplace | 0.3 | 14392 | 9741 | 7298 | 5544 | 4138 | 3055 | 2147 | 1423 | 825 | 340 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| Laplace | 0.5 | 13175 | 7459 | 5018 | 3552 | 2564 | 1781 | 1215 | 811 | 476 | 192 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.3 |
| Laplace | 0.7 | 10827 | 4622 | 2828 | 1860 | 1273 | 913 | 613 | 404 | 266 | 132 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| Laplace | 0.9 | 6821 | 1943 | 1074 | 690 | 465 | 306 | 222 | 156 | 115 | 100 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.7 |
| normal | 0.3 | 13263 | 8482 | 6038 | 4288 | 2971 | 2017 | 1323 | 747 | 362 | 124 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.3 |
| normal | 0.5 | 11551 | 6091 | 3872 | 2558 | 1717 | 1092 | 689 | 422 | 208 | 53 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.7 |
| normal | 0.7 | 8852 | 3489 | 2046 | 1270 | 833 | 548 | 352 | 215 | 112 | 33 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 4.3 |
| normal | 0.9 | 4893 | 1182 | 622 | 381 | 224 | 146 | 103 | 66 | 40 | 18 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.7 2.0 14.3 |
| t₃ | 0.3 | 14892 | 10683 | 8449 | 6615 | 5087 | 3902 | 2871 | 1965 | 1210 | 596 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| t₃ | 0.5 | 14094 | 9105 | 6560 | 4786 | 3552 | 2570 | 1824 | 1234 | 748 | 372 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| t₃ | 0.7 | 12850 | 7129 | 4625 | 3124 | 2152 | 1531 | 1052 | 705 | 452 | 266 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| t₃ | 0.9 | 11059 | 4920 | 2900 | 1824 | 1198 | 834 | 545 | 366 | 267 | 228 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |

## Identity counts

- pilot D scenarios.json, existing scenarios byte-identical: 2,145/2,145 (`diagnostics/identity_c44_design_d.csv`)
- pilot C scenarios.json, existing scenarios byte-identical: 2,145/2,145 (`diagnostics/identity_c44_design_c.csv`)
- pilot D Laplace/t₃ lookback pickles re-summarised, tidy rows byte-identical: 100/100 (`diagnostics/identity_c44_lookback.csv`)

Appended files, existing text kept byte for byte (prefix check against the copies taken before C44):

- `pilot_c/tidy.csv`: 2145 existing rows identical, 60 appended
- `pilot_d/tidy.csv`: 2145 existing rows identical, 50 appended
- `pilot_d/event_study_summary.csv`: 27 existing rows identical, 27 appended
- `pilot_d/event_study_matching_by_rep.csv`: 162 existing rows identical, 162 appended
- `pilot_d/event_study_matching.csv`: 54 existing rows identical, 54 appended
- `pilot_d/status_panel_summary.csv`: 27 existing rows identical, 27 appended
- `pilot_d/status_panel_decomposition.csv`: 27 existing rows identical, 27 appended
- `pilot_d/burstiness_summary.csv`: 27 existing rows identical, 27 appended
- `pilot_d/growth_distributions.csv`: 900 existing rows identical, 900 appended
- `pilot_d/growth_distributions_exclusions.csv`: 27 existing rows identical, 27 appended
- `pilot_d/rank_mobility.csv`: 5026 existing rows identical, 3780 appended
- `pilot_d/rank_range_sd.csv`: 936 existing rows identical, 702 appended
