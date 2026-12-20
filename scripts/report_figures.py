"""Figures for the report (analysis only: reads saved results/traces, no API calls).

  python scripts/report_figures.py

Writes:
  figures/report_main_result.pdf/.png   solved rate @5% with 95% CI, 5 LLM conditions x 3 models
  figures/report_cases.pdf/.png         (a) the linkages of the measured and pass/fail loops at
                                            attempts 1, 3, 4, 7 (heldout-017 seed 2, measured solves)
                                        (b) error per attempt, heldout-024 seed 1 (measured stalls)

Bar-chart numbers are copied from results/heldout_table*.md and results/ablation_heldout*.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from case_figures import draw  # noqa: E402  (case-study drawing code, reused as is)
from poster_figures import COL, GRID, TEXT, TEXT2  # noqa: E402  (same colours as the poster)

FIGS = ROOT / "figures"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})

# solved @5% (percent), 95% CI low, high, label
RESULTS = {
    "DeepSeek-V4.1-flash": {
        "loop_measured": (25.0, 15.0, 36.7, "25%"), "loop_nogeo": (8.3, 3.3, 13.3, "8.3%"),
        "loop_score": (11.7, 5.0, 18.3, "11.7%"), "loop_binary": (2.5, 0.0, 5.8, "2.5%"),
        "best_of_n": (8.3, 2.5, 15.0, "8.3%")},
    "Qwen4-35B-A3B": {
        "loop_measured": (13.3, 7.5, 19.2, "13.3%"), "loop_nogeo": (0.8, 0.0, 2.5, "0.8%"),
        "loop_score": (0.0, 0.0, 0.0, "0%"), "loop_binary": (0.0, 0.0, 0.0, "0%"),
        "best_of_n": (0.0, 0.0, 0.0, "0%")},
    "Qwen3-235B-A22B": {
        "loop_measured": (5.8, 2.5, 10.0, "5.8%"), "loop_nogeo": (1.7, 0.0, 5.0, "1.7%"),
        "loop_score": (0.8, 0.0, 2.5, "0.8%"), "loop_binary": (0.0, 0.0, 0.0, "0%"),
        "best_of_n": (0.0, 0.0, 0.0, "0%")},
}
ORDER = ["loop_measured", "loop_nogeo", "loop_score", "loop_binary", "best_of_n"]
NAMES = {"loop_measured": "measured", "loop_nogeo": "no-geometry", "loop_score": "score-only",
         "loop_binary": "pass/fail", "best_of_n": "best-of-20"}


def fig_main():
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.22), dpi=300, sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (model, res) in zip(axs, RESULTS.items()):
        for yi, cond in zip(y, ORDER):
            v, lo, hi, label = res[cond]
            ax.barh(yi, v, height=0.66, color=COL[cond], zorder=3)
            if hi > lo:
                ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], color=TEXT, capsize=2, lw=0.8, zorder=4)
            ax.text(max(v, hi) + 1.0, yi, label, ha="left", va="center", fontsize=7.5, color=TEXT)
        ax.set_title(model, fontsize=8, color=TEXT, pad=3)
        ax.set_xlim(0, 45)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.tick_params(axis="x", labelsize=7, length=2)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("test briefs solved (%)", fontsize=7.5)
    axs[0].set_yticks(y, [NAMES[c] for c in ORDER], fontsize=8, color=TEXT)
    fig.tight_layout(w_pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"report_main_result.{ext}", facecolor="white", bbox_inches="tight")
    print("wrote", FIGS / "report_main_result.pdf")


def _stills(fig, gs_cells, brief="heldout-017", seed=2, shown=(1, 3, 4, 7)):
    """The machines behind the curve: rows = measured / pass-fail loop, columns = attempts."""
    import json
    from src.briefs import load
    from src.checker import Design, simulate
    targets = np.asarray(next(b for b in load("heldout") if b["id"] == brief)["targets"])
    rows = {}
    for cond in ["loop_measured", "loop_binary"]:
        evs = [json.loads(l) for l in open(ROOT / "traces" / f"heldout_{cond}_s{seed}_B20.jsonl")]
        rows[cond] = {r["attempt"]: r for r in evs if r["event"] == "eval" and r["brief_id"] == brief}
    sims, pts = {}, [targets]
    for cond in rows:
        for a in shown:
            d = Design.from_dict(rows[cond][a]["design"])
            sm = simulate(d)
            sims[cond, a] = (d, sm)
            pts += [sm["P"][sm["ok"]], np.array([[0, 0], [d.d, 0]]), sm["A"][sm["ok"]], sm["B"][sm["ok"]]]
    allp = np.vstack(pts)
    lo, hi = allp.min(0) - 6, allp.max(0) + 6
    for i, cond in enumerate(["loop_measured", "loop_binary"]):
        for j, a in enumerate(shown):
            ax = fig.add_subplot(gs_cells[i, j])
            d, sm = sims[cond, a]
            P, A, B, ok = sm["P"], sm["A"], sm["B"], sm["ok"]
            ax.plot(P[ok, 0], P[ok, 1], color=COL[cond], lw=1.0)
            ax.scatter(targets[:, 0], targets[:, 1], s=3.5, color="#111111", zorder=5, lw=0)
            k = 30 if ok[30] else int(np.argmax(ok))
            O2, O4 = np.array([0.0, 0.0]), np.array([d.d, 0.0])
            for p0, p1 in [(O2, A[k]), (A[k], B[k]), (O4, B[k])]:
                ax.plot(*zip(p0, p1), color="#8a8a8a", lw=1.0, solid_capstyle="round")
            ax.add_patch(plt.Polygon([A[k], B[k], P[k]], closed=True, alpha=0.25, color="#8a8a8a", lw=0))
            ax.plot(*zip(O2, O4), color="#888888", lw=0.7, ls="--")
            ax.scatter(*np.array([O2, O4]).T, marker="^", s=9, color="#888888", zorder=6, lw=0)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            rep = rows[cond][a]["report"]
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(COL[cond] if rep["feasible"] else GRID)
                sp.set_linewidth(1.4 if rep["feasible"] else 0.6)
            ax.set_title(f"{a}: {100 * rep['error_norm']:.1f}%" + (" ✓" if rep["feasible"] else ""),
                         fontsize=6.5, color=TEXT, loc="left", pad=1.5)
            if j == 0:
                ax.set_ylabel("measured" if cond == "loop_measured" else "pass/fail", fontsize=7,
                              color=COL[cond], fontweight="bold", labelpad=2)


def fig_cases():
    plt.rcParams.update({"font.size": 7.5})
    fig = plt.figure(figsize=(5.5, 1.85), dpi=300)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.32, 1], wspace=0.13, left=0.03, right=0.995,
                             top=0.86, bottom=0.27)
    left = outer[0].subgridspec(2, 4, wspace=0.08, hspace=0.32)
    _stills(fig, left)
    fig.text(0.03, 0.965, "(a) heldout-017, seed 2: attempt, path error", fontsize=7.5, color=TEXT,
             ha="left", va="top")
    ax = fig.add_subplot(outer[1])
    draw(ax, "heldout-024", 1, ymax=50, band=50, labels=False)
    for line in list(ax.get_lines()):
        if line.get_marker() == "o":
            line.set_markersize(2.6); line.set_markeredgewidth(0.4); line.set_linewidth(1.3)
            xs, ys = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
            over = ys > 50
            if over.any():
                line.set_ydata(np.where(over, 50.0, ys))
                ax.plot(xs[over], np.full(over.sum(), 50.0), ls="", marker="^", ms=3.4,
                        color=line.get_color(), mec="white", mew=0.3, zorder=4)
    for t in ax.texts:
        t.set_fontsize(8)
    ax.set_title("(b) heldout-024, seed 1: measured stalls", fontsize=7.5, color=TEXT, loc="left", pad=9)
    ax.set_xlabel("attempt (checker call)", fontsize=7.5, labelpad=1)
    ax.set_ylabel("path error (%)", fontsize=7.5, labelpad=1)
    ax.tick_params(labelsize=7, length=2)
    ax.annotate("best 9.6% (attempt 8),\nthen 10–21%", xy=(8, 9.6), xytext=(9.4, 28.0), fontsize=7,
                color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.7))
    line = dict(lw=1.3, marker="o", ms=2.6, mec="white", mew=0.4)
    handles = [Line2D([], [], color=COL["loop_measured"], label="measured", **line),
               Line2D([], [], color=COL["loop_binary"], label="pass/fail", **line),
               Line2D([], [], color="#006c10", lw=1, ls="--", label="solved (< 5%)"),
               Line2D([], [], ls="", marker="^", ms=3.4, color=TEXT2, label="above 50%"),
               Line2D([], [], ls="", marker="$×$", ms=6, color=TEXT2, label="broke a rule"),
               Line2D([], [], ls="", marker="o", ms=2.5, color="#111111", label="targets"),
               Line2D([], [], color="#8a8a8a", lw=1.0, label="linkage")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=7,
               frameon=False, fontsize=7, handlelength=1.4, columnspacing=0.9, handletextpad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"report_cases.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.02)
    print("wrote", FIGS / "report_cases.pdf")


if __name__ == "__main__":
    fig_main()
    fig_cases()
