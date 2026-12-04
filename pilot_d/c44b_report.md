# C44b: loggain twin of the normal lookback cells

Mean members per conglomerate K by window length l, lookback block (power law), median over 5 reps. Moment rule from `pilot_d/tidy.csv`, loggain rule from `pilot_c/tidy.csv`. Normal loggain cells are the 50 C44b runs (pilot C ids 2205–2254, twins of pilot D 2145–2194, same cells 64–68 and seeds); the Laplace and t₃ cells are the existing ones.

## α = 0.1

| l | normal moment | normal loggain | Laplace moment | Laplace loggain | t₃ moment | t₃ loggain |
|---|---|---|---|---|---|---|
| 20 | 3.573 | 2.691 | 3.430 | 2.660 | 3.212 | 2.562 |
| 50 | 3.719 | 3.065 | 3.696 | 3.005 | 3.473 | 2.873 |
| 100 | 3.837 | 3.246 | 3.919 | 3.194 | 3.665 | 3.085 |
| 200 | 3.928 | 3.385 | 4.112 | 3.453 | 3.790 | 3.268 |
| 500 | 4.212 | 3.631 | 4.588 | 3.921 | 4.065 | 3.748 |

## α = 0.3

| l | normal moment | normal loggain | Laplace moment | Laplace loggain | t₃ moment | t₃ loggain |
|---|---|---|---|---|---|---|
| 20 | 5.156 | 3.506 | 4.822 | 3.286 | 4.258 | 3.005 |
| 50 | 5.483 | 4.287 | 5.383 | 4.038 | 4.855 | 3.682 |
| 100 | 5.735 | 4.675 | 5.769 | 4.419 | 5.186 | 4.067 |
| 200 | 5.971 | 4.848 | 6.123 | 4.821 | 5.234 | 4.282 |
| 500 | 6.285 | 5.125 | 6.640 | 5.361 | 5.394 | 4.920 |

## Identity counts

- pilot C scenarios.json, existing scenarios byte-identical: 2,205/2,205 (`diagnostics/identity_c44b_design_c.csv`)
- `pilot_c/tidy.csv`: 2,205 existing rows identical (prefix check against the copy taken before C44b), 50 appended

## Walltime

Run walltime per scenario: 00:01:55 to 00:11:20 (50 array tasks, limit 6 h).
