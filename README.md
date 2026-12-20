# Measured vs. Pass/Fail Checker Feedback for LLM Linkage Design at a Matched Budget

NLP final project, CUHK-Shenzhen, Fall 2026 · Track A, brief A3 ("AI designs a machine and iterates against a simulator").
Author: Maria Beatriz Campos Gaiger Silveira.

## Question

At a matched budget of 20 checker calls, does an LLM revise a four-bar linkage design more successfully when it sees **measured errors** than when it only sees **"failed"**, and which part of the measurement does the work?

## Headline result

Share of the 40 held-out briefs solved (all rules pass and mean path error < 5% of the target size), mean of 3 seeds, 95% bootstrap CI over briefs:

| condition (20 checker calls per brief) | DeepSeek-V4.1-flash | Qwen4-35B-A3B | Qwen3-235B-A22B |
|---|---|---|---|
| **measured feedback** | **25.0% [15.0, 36.7]** | **13.3% [7.5, 19.2]** | **5.8% [2.5, 10.0]** |
| measured, no geometry lines (ablation) | 8.3% [3.3, 13.3] | 0.8% [0.0, 2.5] | 1.7% [0.0, 5.0] |
| score only (ablation) | 11.7% [5.0, 18.3] | 0% | 0.8% [0.0, 2.5] |
| pass/fail feedback | 2.5% [0.0, 5.8] | 0% | 0% |
| best-of-20 (independent samples) | 8.3% [2.5, 15.0] | 0% | 0% |
| one-shot · random sweep · PSO | 0% · 0% · 0% | not run | not run |

Measured vs. pass/fail (DeepSeek): +22.5 points, paired Wilcoxon p < 0.001; measured reaches a lower best error on 40/40 briefs. Removing the three geometry lines (curve and target extent, centroid offset, size ratios) drops measured to about the best-of-20 level with all three models. The two ablations were added after the main results.

The same brief and the same first design, revised for 20 checker calls with each kind of feedback (DeepSeek, held-out brief heldout-017, seed 2; red dots are the targets, blue is the pen curve):

| measured feedback: solved at attempt 7 | pass/fail feedback: never below 18% error again |
|---|---|
| ![measured feedback replay](figures/replay_heldout-017_s2_measured.gif) | ![pass/fail feedback replay](figures/replay_heldout-017_s2_binary.gif) |

## Repository layout

```
src/            checker, brief generator, prompts, conditions, LLM client, runner, analysis, replay
  checker.py    exact four-bar kinematics and the design rules (verified against pylinkage 1.3.0)
  briefs.py     generates the dev and held-out briefs
  prompts.py    every prompt and feedback text, verbatim
  conditions.py one_shot, best_of_n, random_sweep, pso, loop (binary / measured / score / nogeo)
  llm.py        OpenAI-compatible client with a response cache
  run.py        runs conditions over briefs and seeds, writes traces/
  analyze.py    results tables, paired tests, budget audit
  viz.py        brief plots and animated replays of a run
scripts/        ablation table, PSO comparison, tolerance curve, case-study and poster figures
tests/          checker and condition tests
data/           briefs_dev.json (20 briefs), briefs_heldout.json (40 briefs, frozen)
results/        result tables (Markdown / text)
figures/        figures and replay GIFs
poster/         poster source (HTML) and PDF
traces/, cache/ full run logs and LLM response cache (release archive, see below)
```

## Environment

- Python 3.14.10; packages pinned in `requirements.txt` (numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, openai 3.57.0, pylinkage 1.3.0, pillow 13.0.0, pytest 9.2.0).
- LLM access through OpenRouter (any OpenAI-compatible endpoint works). Copy `.env.example` to `.env` and set the key; it already holds the exact model and request settings used (DeepSeek active, the Qwen models commented out).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests          # 37 tests
```

## Models and settings

| model (OpenRouter ID) | host, precision | runs | dates |
|---|---|---|---|
| `deepseek/deepseek-v4.1-flash-1017` | DeepInfra, fp8 | all conditions | 2026-11-23 to 2026-12-15 |
| `qwen/qwen4-35b-a3b` | DeepInfra, bf16 | best_of_n, loop_binary, loop_measured | 2026-12-12 |
| `qwen/qwen4-35b-a3b` | Featherless, bf16 | loop_score, loop_nogeo | 2026-12-15 |
| `qwen/qwen3-235b-a22b-2507` (Instruct) | DeepInfra, fp8 | best_of_n, loop_binary, loop_measured, loop_score, loop_nogeo | 2026-12-18 |

Same for every LLM condition: temperature 0.7, thinking off, max 5,000 answer tokens, 20 checker calls per brief, each loop sees its last 5 designs with their feedback, 3 seeds. Only the feedback text differs between loops (`src/prompts.py`). The exact request settings for each row are in `.env.example`. On Dec 15 DeepInfra no longer served Qwen4 in bf16, so the two Qwen4 ablations ran on Featherless with the same weights and precision. Qwen3-235B-A22B-Instruct-2507 has no thinking mode, so no reasoning parameter is sent for it.

## Evaluation inputs

`data/briefs_dev.json` (20 briefs, used to write the prompts) and `data/briefs_heldout.json` (40 briefs, 20 easy and 20 hard, frozen before any test run). Each brief is made from a random valid linkage: 6–10 points of its pen curve become the targets, and the linkage is hidden. `python -m src.briefs --force` regenerates the same briefs (seeds 20261122 and 20261201). SHA-256 of the frozen files:

```
196c2945314e5055cc650aacfd2dec4e6869be1379e76dc96867d542ed62876d  data/briefs_dev.json
8939e14dece59eacfd47302e10c6962eea33b9544da2101000d96e64fd837ed4  data/briefs_heldout.json
```

## Reproducing the results

`traces/` (every prompt, answer and checker report of every run) and `cache/` (every LLM response) are too large for git. Download `traces_and_cache.tar.xz` from the repository's Releases page and unpack it in the repository root (`tar -xJf traces_and_cache.tar.xz`). The tables are then rebuilt from the saved traces without any API call:

```bash
.venv/bin/python -m src.analyze --split heldout              # main table, DeepSeek -> results/heldout_table.md
.venv/bin/python -m src.analyze --split heldout --tag qwen   # main table, Qwen4    -> results/heldout_table_qwen.md
.venv/bin/python -m src.analyze --split heldout --tag qwen235  # main table, Qwen3-235B -> results/heldout_table_qwen235.md
.venv/bin/python scripts/ablation_table.py                   # ablation table, DeepSeek -> results/ablation_heldout.txt
.venv/bin/python scripts/ablation_table.py --tag qwen        # ablation table, Qwen4    -> results/ablation_heldout_qwen.txt
.venv/bin/python scripts/ablation_table.py --tag qwen235     # ablation table, Qwen3-235B -> results/ablation_heldout_qwen235.txt
.venv/bin/python scripts/pso_tries_to_match.py               # PSO with up to 2,000 calls
.venv/bin/python scripts/poster_figures.py                   # poster figures
```

To rerun the experiments, set the `.env` lines above and run, for example:

```bash
.venv/bin/python -m src.run --cond all --split heldout --seeds 0,1,2 --yes-heldout                         # DeepSeek, all conditions
.venv/bin/python -m src.run --cond best_of_n,loop_binary,loop_measured --split heldout --seeds 0,1,2 --tag qwen --yes-heldout
.venv/bin/python -m src.run --cond loop_score,loop_nogeo --split heldout --seeds 0,1,2 --tag qwen --yes-heldout
.venv/bin/python -m src.run --cond best_of_n,loop_binary,loop_measured,loop_score,loop_nogeo --split heldout --seeds 0,1,2 --tag qwen235 --yes-heldout
.venv/bin/python -m src.run --cond pso --split heldout --seeds 0,1,2 --budget 2000 --tag ceiling --yes-heldout
```

With the cache in place every LLM answer is read from `cache/llm_cache.jsonl`, so a rerun makes no API calls and reproduces the traces exactly. Without the cache the runs call the API again and, at temperature 0.7, give new samples.

## Replay

```bash
.venv/bin/python -m src.viz replay --trace traces/heldout_loop_measured_s2_B20.jsonl --brief heldout-017 --out figures/replay_heldout-017_s2_measured.gif
.venv/bin/python -m src.viz replay --trace traces/heldout_loop_binary_s2_B20.jsonl   --brief heldout-017 --out figures/replay_heldout-017_s2_binary.gif
```

Each command writes an animated GIF of one run, attempt by attempt (the design, its pen curve and the target points). The two runs above are the poster's case study.
