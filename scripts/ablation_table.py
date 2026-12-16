"""Ablation table: five LLM loop conditions on the test briefs.

Analysis only: reads saved traces, makes no LLM calls.
  python scripts/ablation_table.py               # DeepSeek (untagged traces) -> results/ablation_heldout.txt
  python scripts/ablation_table.py --tag qwen    # Qwen traces                -> results/ablation_heldout_qwen.txt
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analyze import (best_valid_error, bootstrap_ci, budget_audit, load_rows,  # noqa: E402
                         paired_error_test, paired_test, rule_break_rate, solved_at)

LADDER = [("best_of_n", "best-of-20"), ("loop_binary", "pass/fail"), ("loop_score", "score-only"),
          ("loop_nogeo", "no-geometry"), ("loop_measured", "measured")]
NAME = dict(LADDER)
PAIRS = [("loop_score", "loop_binary"), ("loop_score", "best_of_n"),
         ("loop_nogeo", "loop_binary"), ("loop_nogeo", "best_of_n"),
         ("loop_nogeo", "loop_score"), ("loop_measured", "loop_nogeo"),
         ("loop_measured", "loop_score")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--budget", type=int, default=20)
    a = ap.parse_args()

    rows = [r for r in load_rows("heldout", a.budget, a.tag) if r["condition"] in NAME]
    sums = [r for r in rows if r["event"] == "summary"]
    probs = budget_audit(rows, a.budget)
    print(f"budget audit: {'OK' if not probs else probs[:5]}")
    tier = {s["brief_id"]: s.get("tier") for s in sums}

    print(f"{'condition':12s} runs  solved@5% [CI]        @10%  @15%  @20%  median best err"
          f"  easy  hard  breaks  unreadable  tokens/run")
    for cond, name in LADDER:
        cs = [s for s in sums if s["condition"] == cond]
        if not cs:
            print(f"{name:12s} (no traces)")
            continue
        per = defaultdict(list)
        for s in cs:
            per[s["brief_id"]].append(float(s["feasible"]))
        rate = {b: np.mean(v) for b, v in per.items()}
        lo, hi = bootstrap_ci(list(rate.values()))
        at = [np.mean(list(solved_at(rows, cond, t).values())) + 1e-9 for t in (0.10, 0.15, 0.20)]  # +1e-9: x.5 always rounds up
        med = np.median(list(best_valid_error(rows, cond).values()))
        easy = np.mean([v for b, v in rate.items() if tier[b] == "easy"] or [np.nan])
        hard = np.mean([v for b, v in rate.items() if tier[b] == "hard"] or [np.nan])
        brk, inv = rule_break_rate(rows, cond)
        tok = np.mean([s.get("prompt_tokens", 0) + s.get("completion_tokens", 0) for s in cs])
        print(f"{name:12s} {len(cs):4d}  {100*np.mean(list(rate.values())):5.1f}% [{100*lo:4.1f},{100*hi:4.1f}]"
              f"  {100*at[0]:3.0f}%  {100*at[1]:3.0f}%  {100*at[2]:3.0f}%  {100*med:12.1f}%"
              f"  {100*easy:3.0f}%  {100*hard:3.0f}%  {100*brk:5.0f}%  {100*inv:9.1f}%"
              f"  {tok/1000:8.0f}k")
    print()
    for x, y in PAIRS:
        t, e = paired_test(sums, x, y), paired_error_test(rows, x, y)
        if t is None or e is None:
            continue
        print(f"{NAME[x]:12s} vs {NAME[y]:12s} solve diff {100*t['mean_diff']:+5.1f} pts "
              f"[{100*t['ci'][0]:+.1f},{100*t['ci'][1]:+.1f}] p={t['p']:.3g} | "
              f"closer {e['a_closer']}/{e['n']} (other closer {e['b_closer']}) p={e['p']:.2g}")


if __name__ == "__main__":
    main()
