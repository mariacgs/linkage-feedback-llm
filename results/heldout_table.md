# Results: heldout, budget B=20, 40 puzzles (20 easy, 20 hard)

Budget audit: OK - every run used exactly its budget

Solved @5% = share of puzzles solved (all rules + path error < 5%; averaged over seeds), with a 95% CI (bootstrap over puzzles, 10,000 resamples). Solved @10% = same with a looser 10% error line (robustness check). Seed spread = sd of the @5% rate across seeds. Repeated designs = share of attempts identical to an earlier one on the same puzzle. Median best error = median over puzzles of the best error among rule-following designs (1.0 = no rule-following design). – = no data.

| condition | solved @5% [95% CI] | solved @10% | seed spread (sd) | easy | hard | designs breaking a rule | unreadable answers | repeated designs | median best error | mean attempts to 1st solve | tokens / puzzle | $ / puzzle | $ / solved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| one_shot | 0.00 [0.00, 0.00] | 0.00 | 0.00 (3 seeds) | 0.00 | 0.00 | 9% | 6% | 0% | 54.6% | – | 1,818 | 0.0003 | – |
| random_sweep | 0.00 [0.00, 0.00] | 0.03 | 0.00 (3 seeds) | 0.00 | 0.00 | 75% | 0% | 0% | 30.9% | – | 0 | 0.0000 | – |
| pso | 0.00 [0.00, 0.00] | 0.05 | 0.00 (3 seeds) | 0.00 | 0.00 | 53% | 0% | 0% | 35.1% | – | 0 | 0.0000 | – |
| best_of_n | 0.08 [0.03, 0.15] | 0.24 | 0.03 (3 seeds) | 0.17 | 0.00 | 11% | 8% | 0% | 14.3% | 9.9 | 38,299 | 0.0067 | 0.0798 |
| loop_binary | 0.03 [0.00, 0.06] | 0.12 | 0.02 (3 seeds) | 0.05 | 0.00 | 15% | 4% | 5% | 17.6% | 7.3 | 34,934 | 0.0050 | 0.1987 |
| loop_measured | 0.25 [0.15, 0.37] | 0.64 | 0.05 (3 seeds) | 0.40 | 0.10 | 20% | 1% | 8% | 8.6% | 10.4 | 52,769 | 0.0052 | 0.0210 |
| loop_nogeo | 0.08 [0.03, 0.13] | 0.28 | 0.01 (3 seeds) | 0.13 | 0.03 | 14% | 2% | 5% | 16.2% | 10.8 | 43,718 | 0.0053 | 0.0636 |
| loop_score | 0.12 [0.05, 0.18] | 0.29 | 0.06 (3 seeds) | 0.20 | 0.03 | 16% | 5% | 4% | 14.4% | 15.1 | 40,316 | 0.0060 | 0.0517 |

## Paired comparisons (same puzzles, per-puzzle feasible rate)

Difference = first minus second. If the 95% CI excludes 0, the difference is unlikely to be luck. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference +0.225 [95% CI +0.117, +0.342] over 40 puzzles, p = 0.000901
- loop_measured vs best_of_n: difference +0.167 [95% CI +0.075, +0.267] over 40 puzzles, p = 0.00419
- loop_binary vs best_of_n: difference -0.058 [95% CI -0.125, +0.000] over 40 puzzles, p = 0.0684
- best_of_n vs random_sweep: difference +0.083 [95% CI +0.025, +0.150] over 40 puzzles, p = 0.0231

## Paired comparisons (same puzzles, per-puzzle best error)

Best error = lowest path error among rule-following designs (1.0 if none), averaged over seeds. Difference = first minus second, so NEGATIVE = the first got closer. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference -0.094 [95% CI -0.110, -0.079]; loop_measured closer on 40/40 puzzles, loop_binary closer on 0; p = 1.82e-12
- loop_measured vs best_of_n: difference -0.052 [95% CI -0.067, -0.038]; loop_measured closer on 35/40 puzzles, best_of_n closer on 5; p = 1.81e-08
- loop_binary vs best_of_n: difference +0.041 [95% CI +0.024, +0.059]; loop_binary closer on 9/40 puzzles, best_of_n closer on 31; p = 0.000108
- best_of_n vs random_sweep: difference -0.217 [95% CI -0.266, -0.168]; best_of_n closer on 39/40 puzzles, random_sweep closer on 1; p = 1.27e-11
