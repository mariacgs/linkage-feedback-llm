# Results: dev, budget B=20, 5 puzzles (5 easy, 0 hard)

Budget audit: OK - every run used exactly its budget

Solved @5% = share of puzzles solved (all rules + path error < 5%; averaged over seeds), with a 95% CI (bootstrap over puzzles, 10,000 resamples). Solved @10% = same with a looser 10% error line (robustness check). Seed spread = sd of the @5% rate across seeds. – = no data.

| condition | solved @5% [95% CI] | solved @10% | seed spread (sd) | easy | hard | designs breaking a rule | unreadable answers | median best error | mean attempts to 1st solve | tokens / puzzle | $ / puzzle | $ / solved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| one_shot | 0.00 [0.00, 0.00] | 0.00 | 0.00 (1 seed) | 0.00 | – | 0% | 100% | – | – | 6,653 | 0.0015 | – |
| random_sweep | 0.00 [0.00, 0.00] | 0.00 | 0.00 (1 seed) | 0.00 | – | 75% | 0% | 30.6% | – | 0 | 0.0000 | – |
| pso | 0.00 [0.00, 0.00] | 0.00 | 0.00 (1 seed) | 0.00 | – | 65% | 0% | 25.7% | – | 0 | 0.0000 | – |
| best_of_n | 0.00 [0.00, 0.00] | 0.00 | 0.00 (1 seed) | 0.00 | – | 0% | 100% | – | – | 133,060 | 0.0292 | – |
| loop_binary | 0.00 [0.00, 0.00] | 0.00 | 0.00 (1 seed) | 0.00 | – | 0% | 100% | – | – | 135,327 | 0.0294 | – |
| loop_measured | 0.00 [0.00, 0.00] | 0.00 | 0.00 (1 seed) | 0.00 | – | 0% | 100% | – | – | 135,922 | 0.0294 | – |

## Paired comparisons (same puzzles, per-puzzle feasible rate)

Difference = first minus second. If the 95% CI excludes 0, the difference is unlikely to be luck. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference +0.000 [95% CI +0.000, +0.000] over 5 puzzles, p = 1
- loop_measured vs best_of_n: difference +0.000 [95% CI +0.000, +0.000] over 5 puzzles, p = 1
- loop_binary vs best_of_n: difference +0.000 [95% CI +0.000, +0.000] over 5 puzzles, p = 1
- best_of_n vs random_sweep: difference +0.000 [95% CI +0.000, +0.000] over 5 puzzles, p = 1
