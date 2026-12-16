# Results: heldout, budget B=20, 40 puzzles (20 easy, 20 hard)

Budget audit: OK - every run used exactly its budget

Solved @5% = share of puzzles solved (all rules + path error < 5%; averaged over seeds), with a 95% CI (bootstrap over puzzles, 10,000 resamples). Solved @10% = same with a looser 10% error line (robustness check). Seed spread = sd of the @5% rate across seeds. Repeated designs = share of attempts identical to an earlier one on the same puzzle. Median best error = median over puzzles of the best error among rule-following designs (1.0 = no rule-following design). – = no data.

| condition | solved @5% [95% CI] | solved @10% | seed spread (sd) | easy | hard | designs breaking a rule | unreadable answers | repeated designs | median best error | mean attempts to 1st solve | tokens / puzzle | $ / puzzle | $ / solved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| best_of_n | 0.00 [0.00, 0.00] | 0.09 | 0.00 (3 seeds) | 0.00 | 0.00 | 38% | 0% | 0% | 18.1% | – | 27,444 | 0.0048 | – |
| loop_binary | 0.00 [0.00, 0.00] | 0.05 | 0.00 (3 seeds) | 0.00 | 0.00 | 42% | 0% | 1% | 20.2% | – | 31,498 | 0.0043 | – |
| loop_measured | 0.13 [0.07, 0.19] | 0.38 | 0.03 (3 seeds) | 0.18 | 0.08 | 39% | 0% | 0% | 14.2% | 10.7 | 61,087 | 0.0060 | 0.0452 |
| loop_nogeo | 0.01 [0.00, 0.03] | 0.07 | 0.01 (3 seeds) | 0.02 | 0.00 | 35% | 0% | 0% | 20.2% | 15.0 | 46,811 | 0.0057 | 0.6789 |
| loop_score | 0.00 [0.00, 0.00] | 0.06 | 0.00 (3 seeds) | 0.00 | 0.00 | 55% | 0% | 0% | 22.4% | – | 33,513 | 0.0046 | – |

## Paired comparisons (same puzzles, per-puzzle feasible rate)

Difference = first minus second. If the 95% CI excludes 0, the difference is unlikely to be luck. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference +0.133 [95% CI +0.075, +0.192] over 40 puzzles, p = 0.000375
- loop_measured vs best_of_n: difference +0.133 [95% CI +0.075, +0.192] over 40 puzzles, p = 0.000375
- loop_binary vs best_of_n: difference +0.000 [95% CI +0.000, +0.000] over 40 puzzles, p = 1

## Paired comparisons (same puzzles, per-puzzle best error)

Best error = lowest path error among rule-following designs (1.0 if none), averaged over seeds. Difference = first minus second, so NEGATIVE = the first got closer. p = Wilcoxon signed-rank test.

- loop_measured vs loop_binary: difference -0.073 [95% CI -0.106, -0.042]; loop_measured closer on 33/40 puzzles, loop_binary closer on 7; p = 1.55e-05
- loop_measured vs best_of_n: difference -0.058 [95% CI -0.094, -0.025]; loop_measured closer on 31/40 puzzles, best_of_n closer on 9; p = 0.000538
- loop_binary vs best_of_n: difference +0.016 [95% CI -0.011, +0.041]; loop_binary closer on 19/40 puzzles, best_of_n closer on 21; p = 0.174
