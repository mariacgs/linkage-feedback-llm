"""Robustness figure: solved rate as a function of the tolerance line. Reads saved traces only.

  python scripts/tolerance_curve.py [--tag qwen]

Writes figures/heldout_tolerance_curve[_<tag>].png/.pdf. The study's success line stays 5%;
this only shows whether the comparison depends on where that line is drawn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRACES, FIGS = ROOT / "traces", ROOT / "figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
# Same colours as the case figures; validated (CVD ΔE >= 12.6). Orange/aqua are < 3:1 on
# white, so every line carries a direct label.
STYLE = {
    "loop_measured": ("measured loop", "#257de0"),
    "best_of_n": ("best-of-N", "#00b894"),
    "loop_binary": ("binary loop", "#f47230"),
    "random_sweep": ("random sweep", TEXT2),
    "pso": ("PSO", TEXT2),
    "one_shot": ("one-shot", TEXT2),
}


def best_errors(cond: str, tag: str) -> np.ndarray | None:
    out = []
    for seed in (0, 1, 2):
        p = TRACES / f"heldout_{cond}_s{seed}_B20{'_' + tag if tag else ''}.jsonl"
        if not p.exists():
            return None
        for line in open(p):
            r = json.loads(line)
            if r["event"] == "summary":
                e = r["best_error_norm"]
                out.append(1.0 if e is None else e)  # no rule-following design = 100% off
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    tols = np.linspace(0, 0.20, 201)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    for x, lab in [(5, "main line (5%,\nfixed in advance)"), (10, "robustness\ncheck (10%)")]:
        ax.axvline(x, color=TEXT2, lw=1, ls="--" if x == 5 else ":", zorder=1)
        ax.text(x + 0.25, 101, lab, fontsize=8.5, color=TEXT2, va="top")
    ends = []
    for cond, (name, col) in STYLE.items():
        b = best_errors(cond, a.tag)
        if b is None:
            continue
        rate = np.array([(b < t).mean() * 100 for t in tols])
        main = col != TEXT2
        ax.plot(tols * 100, rate, color=col, lw=2.2 if main else 1.2, zorder=3 if main else 2,
                label=name)
        ends.append([rate[-1], name, col if main else TEXT2])
    # direct labels at the right end, nudged apart so they don't overlap
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 4.5)
    for y, name, col in ends:
        ax.text(20.3, y, name, color=TEXT, fontsize=9, va="center")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 102)
    ax.set_xlabel("tolerance line: path error must be below this (% of target size)")
    ax.set_ylabel("puzzles solved (%)")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    model = "Qwen4-35B-A3B" if a.tag == "qwen" else "DeepSeek-flash" if not a.tag else a.tag
    fig.suptitle(f"Solved rate at every tolerance line, 40 test puzzles × 3 seeds ({model})",
                 fontsize=11.5, color=TEXT, x=0.01, ha="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=6,
               frameon=False, fontsize=8.5, handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 0.93, 0.89))
    out = FIGS / f"heldout_tolerance_curve{'_' + a.tag if a.tag else ''}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", facecolor="white")
    print("wrote", f"{out}.png")


if __name__ == "__main__":
    main()
