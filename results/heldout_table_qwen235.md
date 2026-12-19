# Results: heldout, budget B=20, 40 puzzles (20 easy, 20 hard)

Budget audit: OK - every run used exactly its budget

Solved @5% = share of puzzles solved (all rules + path error < 5%; averaged over seeds), with a 95% CI (bootstrap over puzzles, 10,000 resamples). Solved @10% = same with a looser 10% error line (robustness check). Seed spread = sd of the @5% rate across seeds. Repeated designs = share of attempts identical to an earlier one on the same puzzle. Median best error = median over puzzles of the best error among rule-following designs (1.0 = no rule-following design). – = no data.

| condition | solved @5% [95% CI] | solved @10% | seed spread (sd) | easy | hard | designs breaking a rule | unreadable answers | repeated designs | median best error | mean attempts to 1st solve | tokens / puzzle | $ / puzzle | $ / solved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| best_of_n | 0.00 [0.00, 0.00] | 0.01 | 0.00 (3 seeds) | 0.00 | 0.00 | 18% | 0% | 43% | 44.1% | – | 17,371 | 0.0021 | – |
| loop_binary | 0.00 [0.00, 0.00] | 0.00 | 0.00 (3 seeds) | 0.00 | 0.00 | 38% | 1% | 8% | 58.3% | – | 25,619 | 0.0037 | – |
| loop_measured | 0.06 [0.03, 0.10] | 0.16 | 0.03 (3 seeds) | 0.07 | 0.05 | 34% | 2% | 1% | 15.9% | 15.1 | 56,709 | 0.0077 | 0.1312 |
| loop_nogeo | 0.02 [0.00, 0.05] | 0.07 | 0.01 (3 seeds) | 0.00 | 0.03 | 26% | 1% | 3% | 34.5% | 13.5 | 39,482 | 0.0053 | 0.3189 |
| loop_score | 0.01 [0.00, 0.03] | 0.02 | 0.01 (3 seeds) | 0.02 | 0.00 | 49% | 0% | 3% | 49.9% | 20.0 | 26,396 | 0.0034 | 0.4133 |

## Paired comparisons (same puzzles, per-puzzle feasible rate)

Difference = first minus second. If the 95% CI excludes 0, the difference is unlikely to be luck. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference +0.058 [95% CI +0.025, +0.100] over 40 puzzles, p = 0.00815
- loop_measured vs best_of_n: difference +0.058 [95% CI +0.025, +0.100] over 40 puzzles, p = 0.00815
- loop_binary vs best_of_n: difference +0.000 [95% CI +0.000, +0.000] over 40 puzzles, p = 1

## Paired comparisons (same puzzles, per-puzzle best error)

Best error = lowest path error among rule-following designs (1.0 if none), averaged over seeds. Difference = first minus second, so NEGATIVE = the first got closer. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference -0.397 [95% CI -0.476, -0.319]; loop_measured closer on 40/40 puzzles, loop_binary closer on 0; p = 1.82e-12
- loop_measured vs best_of_n: difference -0.296 [95% CI -0.364, -0.229]; loop_measured closer on 39/40 puzzles, best_of_n closer on 1; p = 9.09e-12
- loop_binary vs best_of_n: difference +0.101 [95% CI +0.057, +0.154]; loop_binary closer on 5/40 puzzles, best_of_n closer on 32; p = 9.52e-06
