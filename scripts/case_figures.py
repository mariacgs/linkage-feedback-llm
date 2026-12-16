"""Case-study figures for the poster and report. Reads saved traces only; no API calls.

  python scripts/case_figures.py

Writes:
  figures/case_A_heldout-017_s2.png/.pdf   poster + report: one puzzle, one seed, both loops
  figures/case_B_heldout-029.png/.pdf      report: hard puzzle, all 3 seeds, both loops
  figures/case_A_stills.png/.pdf           poster: the machines at attempts 1, 3, 4 and 7
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.briefs import load  # noqa: E402  (frozen code, only imported)
from src.checker import Design, simulate  # noqa: E402
from src.viz import draw_linkage  # noqa: E402
TRACES, FIGS = ROOT / "traces", ROOT / "figures"

# Colour-blind-safe palette (CVD ΔE 27.8 between the two loop colours).
COL = {"loop_measured": "#257de0", "loop_binary": "#f47230"}
NAME = {"loop_measured": "measured feedback", "loop_binary": "binary feedback (pass/fail)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
TOL = 5.0  # solved line, % of target size

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
})


def attempts(cond: str, seed: int, brief: str):
    """[(attempt, error % or None if a rule was broken / answer unreadable, kind)]"""
    out = []
    for line in open(TRACES / f"heldout_{cond}_s{seed}_B20.jsonl"):
        r = json.loads(line)
        if r["event"] == "eval" and r["brief_id"] == brief:
            rep = r.get("report") or {}
            if not rep:
                out.append((r["attempt"], None, "unreadable"))
            elif not rep["rules_ok"]:
                out.append((r["attempt"], None, "rule"))
            else:
                out.append((r["attempt"], 100 * rep["error_norm"], "ok"))
    return out


def draw(ax, brief: str, seed: int, ymax: float, band: float, labels: bool):
    ax.axhspan(0, TOL, color="#e9f3e9", zorder=0)
    ax.axhline(TOL, color="#006c10", lw=1, ls="--", zorder=1, label="solved (error < 5%)")
    for k, cond in enumerate(["loop_binary", "loop_measured"]):
        pts = attempts(cond, seed, brief)
        ok = [(a, e) for a, e, kind in pts if kind == "ok"]
        # NaN at failed attempts breaks the line, so no segment bridges a failure
        ax.plot([a for a, _, _ in pts], [e if e is not None else float("nan") for _, e, _ in pts],
                color=COL[cond], lw=2, marker="o", ms=5,
                mec="white", mew=1.2, zorder=3, label=NAME[cond])
        # failed attempts sit in a strip above the plot, one row per loop
        y = band + (k * 0.06 + 0.03) * ymax
        for a, _, kind in pts:
            if kind != "ok":
                ax.text(a, y, "×" if kind == "rule" else "?", color=COL[cond], ha="center",
                        va="center", fontsize=12, fontweight="bold", zorder=3)
        if labels and ok:
            a, e = ok[-1]
            ax.text(a + 0.4, e, f"{'measured' if cond == 'loop_measured' else 'binary'}", color=TEXT,
                    va="center", fontsize=10)
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0, band + 0.15 * ymax)
    ax.set_yticks([t for t in ax.get_yticks() if t <= band])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.axhline(band, color=GRID, lw=0.8)


def fig_case_a():
    brief, seed = "heldout-017", 2
    fig, ax = plt.subplots(figsize=(8, 5.0), dpi=300)
    draw(ax, brief, seed, ymax=60, band=60, labels=True)
    ax.set_xlabel("attempt (checker evaluation)")
    ax.set_ylabel("path error, % of target size")
    ax.annotate("both loops reach ~8% on attempt 3", xy=(3, 8.6), xytext=(3.6, 15.5),
                fontsize=10, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.annotate('told "FAILED" (same word as at 100%)\n→ starts over, back to 32%', xy=(4.1, 32.5),
                xytext=(5.0, 50), fontsize=9.5, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.annotate('told "7.7%, curve too narrow"\n→ small fix, keeps improving', xy=(4.6, 6.2), xytext=(9.3, 8.5),
                fontsize=9.5, color=TEXT, va="bottom",
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.text(0.6, 60 + 0.105 * 60, "× broke a rule   ? unreadable answer", fontsize=8.5, color=TEXT2,
            va="center")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=3,
               frameon=False, fontsize=9.5)
    fig.suptitle("Same puzzle, same first design, only the feedback differs  (heldout-017, seed 2)",
                 fontsize=11.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"case_A_{brief}_s{seed}.{ext}", facecolor="white")
    print("wrote", FIGS / f"case_A_{brief}_s{seed}.png")


def fig_case_b():
    brief = "heldout-029"
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.0), dpi=300, sharey=True)
    for seed, ax in enumerate(axs):
        draw(ax, brief, seed, ymax=100, band=100, labels=False)
        ax.set_title(f"seed {seed}", fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlabel("attempt")
    axs[0].set_ylabel("path error, % of target size\n(capped at 100%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=3,
               frameon=False, fontsize=9.5)
    fig.suptitle("Hard puzzle heldout-029: measured feedback solves it in all 3 seeds; binary's best is 12%",
                 fontsize=11.5, color=TEXT, x=0.01, ha="left")
    fig.text(0.99, 0.01, "× broke a rule   ? unreadable answer", fontsize=8.5, color=TEXT2, ha="right")
    fig.tight_layout(rect=(0, 0.02, 1, 0.88))
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"case_B_{brief}.{ext}", facecolor="white")
    print("wrote", FIGS / f"case_B_{brief}.png")


def fig_case_a_stills(brief="heldout-017", seed=2, shown=(1, 3, 4, 7)):
    targets = next(b for b in load("heldout") if b["id"] == brief)["targets"]
    rows = {}
    for cond in ["loop_measured", "loop_binary"]:
        evs = [json.loads(l) for l in open(TRACES / f"heldout_{cond}_s{seed}_B20.jsonl")]
        rows[cond] = {r["attempt"]: r for r in evs if r["event"] == "eval" and r["brief_id"] == brief}
    # one shared zoom so every panel is on the same scale
    pts = [np.asarray(targets)]
    for cond in rows:
        for a in shown:
            d = Design.from_dict(rows[cond][a]["design"])
            sim = simulate(d)
            pts += [sim["P"][sim["ok"]], np.array([[0, 0], [d.d, 0]]), sim["A"][sim["ok"]], sim["B"][sim["ok"]]]
    allp = np.vstack(pts)
    lo, hi = allp.min(0) - 8, allp.max(0) + 8

    fig, axs = plt.subplots(2, len(shown), figsize=(3.0 * len(shown), 6.4), dpi=300)
    for i, cond in enumerate(["loop_measured", "loop_binary"]):
        for j, a in enumerate(shown):
            ax, r = axs[i, j], rows[cond][a]
            draw_linkage(ax, Design.from_dict(r["design"]), targets, show_box=False)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(COL[cond] if r["report"]["feasible"] else GRID)
                sp.set_linewidth(2.5 if r["report"]["feasible"] else 1)
            err = 100 * r["report"]["error_norm"]
            ax.set_title(f"attempt {a}:  {err:.1f}% off" + ("  ✓ solved" if r["report"]["feasible"] else ""),
                         fontsize=10.5, color=TEXT, loc="left")
        axs[i, 0].set_ylabel(NAME[cond], fontsize=11, color=COL[cond], fontweight="bold")
    fig.suptitle("The machines behind the curve: red dots = targets, blue = path the pen draws "
                 f"({brief}, seed {seed})", fontsize=11.5, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.015, 'After attempt 3 (both ~8% off): measured is told "7.7% off, curve too narrow" and '
             'makes a small fix; binary is told only "FAILED" and starts over.', fontsize=9.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.035, 1, 0.95), h_pad=4.5)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"case_A_stills.{ext}", facecolor="white")
    print("wrote", FIGS / "case_A_stills.png")


if __name__ == "__main__":
    fig_case_a()
    fig_case_b()
    fig_case_a_stills()
