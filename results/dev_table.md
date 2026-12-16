# Results: dev, budget B=20, 20 puzzles (10 easy, 10 hard)

Budget audit: OK - every run used exactly its budget

Solved @5% = share of puzzles solved (all rules + path error < 5%; averaged over seeds), with a 95% CI (bootstrap over puzzles, 10,000 resamples). Solved @10% = same with a looser 10% error line (robustness check). Seed spread = sd of the @5% rate across seeds. Repeated designs = share of attempts identical to an earlier one on the same puzzle. Median best error = median over puzzles of the best error among rule-following designs (1.0 = no rule-following design). – = no data.

| condition | solved @5% [95% CI] | solved @10% | seed spread (sd) | easy | hard | designs breaking a rule | unreadable answers | repeated designs | median best error | mean attempts to 1st solve | tokens / puzzle | $ / puzzle | $ / solved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| one_shot | 0.00 [0.00, 0.00] | 0.05 | 0.00 (1 seed) | 0.00 | 0.00 | 10% | 5% | 0% | 51.8% | – | 1,742 | 0.0003 | – |
| random_sweep | 0.00 [0.00, 0.00] | 0.03 | 0.00 (3 seeds) | 0.00 | 0.00 | 75% | 0% | 0% | 28.0% | – | 0 | 0.0000 | – |
| pso | 0.02 [0.00, 0.05] | 0.08 | 0.02 (3 seeds) | 0.00 | 0.03 | 53% | 0% | 0% | 31.8% | 19.0 | 0 | 0.0000 | 0.0000 |
| best_of_n | 0.10 [0.00, 0.25] | 0.30 | 0.00 (1 seed) | 0.20 | 0.00 | 11% | 4% | 0% | 13.4% | 11.0 | 36,554 | 0.0063 | 0.0626 |
| loop_binary | 0.05 [0.00, 0.15] | 0.25 | 0.00 (1 seed) | 0.10 | 0.00 | 12% | 3% | 6% | 16.8% | 7.0 | 33,407 | 0.0046 | 0.0923 |
| loop_measured | 0.25 [0.10, 0.45] | 0.60 | 0.00 (1 seed) | 0.40 | 0.10 | 16% | 0% | 10% | 6.7% | 9.0 | 52,046 | 0.0051 | 0.0205 |

## Paired comparisons (same puzzles, per-puzzle feasible rate)

Difference = first minus second. If the 95% CI excludes 0, the difference is unlikely to be luck. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference +0.200 [95% CI +0.050, +0.400] over 20 puzzles, p = 0.0455
- loop_measured vs best_of_n: difference +0.150 [95% CI +0.000, +0.300] over 20 puzzles, p = 0.0833
- loop_binary vs best_of_n: difference -0.050 [95% CI -0.200, +0.100] over 20 puzzles, p = 0.564
- best_of_n vs random_sweep: difference +0.100 [95% CI +0.000, +0.250] over 20 puzzles, p = 0.157

## Paired comparisons (same puzzles, per-puzzle best error)

Best error = lowest path error among rule-following designs (1.0 if none), averaged over seeds. Difference = first minus second, so NEGATIVE = the first got closer. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference -0.087 [95% CI -0.120, -0.056]; loop_measured closer on 19/20 puzzles, loop_binary closer on 1; p = 1.91e-05
- loop_measured vs best_of_n: difference -0.048 [95% CI -0.062, -0.034]; loop_measured closer on 19/20 puzzles, best_of_n closer on 1; p = 3.81e-06
- loop_binary vs best_of_n: difference +0.038 [95% CI +0.004, +0.078]; loop_binary closer on 5/20 puzzles, best_of_n closer on 14; p = 0.0702
- best_of_n vs random_sweep: difference -0.196 [95% CI -0.257, -0.138]; best_of_n closer on 19/20 puzzles, random_sweep closer on 1; p = 5.72e-06
