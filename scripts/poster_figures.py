"""Figures made only for the poster (analysis only: reads saved results/traces, no API calls).

  python scripts/poster_figures.py

Writes:
  figures/poster_main_result.png/.pdf   solved rate @5% with 95% CI, 3 AI methods x 2 models
  figures/poster_task.png/.pdf          the task on one real design: measured loop's solved linkage (heldout-017 s2, attempt 7)
  figures/poster_case_A.png/.pdf        compact version of case_A_heldout-017_s2 for the poster

Numbers in the bar chart are copied from results/heldout_table.md and
results/heldout_table_qwen.md; ablations from results/ablation_heldout*.txt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.briefs import load  # noqa: E402  (frozen code, only imported)
from src.checker import BOX_X, BOX_Y, Design, simulate  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from case_figures import attempts, draw  # noqa: E402  (case-study code, reused as is)

FIGS, TRACES = ROOT / "figures", ROOT / "traces"

# Colour-blind-safe palette.
# Same blue/orange as the case-study figures, so colours mean the same thing everywhere.
COL = {"loop_measured": "#257de0", "loop_binary": "#f47230", "best_of_n": "#00b894",
       # ablations: lighter steps of the measured blue (they are cut-down measured feedback);
       # identity is carried by the direct x labels, not by colour alone
       "loop_nogeo": "#7fb0ec", "loop_score": "#c2d9f6"}
NAME = {"loop_measured": "measured\nfeedback", "best_of_n": "best-of-20\n(no feedback)",
        "loop_binary": "pass/fail\nfeedback", "loop_nogeo": "measured,\nno geometry",
        "loop_score": "score\nonly"}
# shorter x labels for the 5-bar main chart (the caption defines each)
SHORT = {"loop_measured": "measured", "loop_nogeo": "no\ngeometry", "loop_score": "score\nonly",
         "loop_binary": "pass/\nfail", "best_of_n": "best-\nof-20"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
C_TARGET, C_LINK, C_GROUND = "#e4572e", "#333333", "#888888"

plt.rcParams.update({
    "font.size": 15, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
})

# solved @5%, [95% CI] from the frozen result tables (percent)
RESULTS = {
    "DeepSeek-V4.1-flash": {"loop_measured": (25.0, 15, 37, "25%"), "best_of_n": (8.3, 3, 15, "8.3%"),
                            "loop_binary": (2.5, 0, 6, "2.5%"),  # 2.5% = 3 of 120 runs; tables print 0.03
                            # ablations (post hoc; results/ablation_heldout.txt)
                            "loop_nogeo": (8.3, 3.3, 13.3, "8.3%"), "loop_score": (11.7, 5.0, 18.3, "11.7%")},
    "Qwen4-35B-A3B": {"loop_measured": (13.3, 7, 19, "13.3%"), "best_of_n": (0.0, 0, 0, "0%"),
                      "loop_binary": (0.0, 0, 0, "0%"),
                      # ablations (post hoc, Featherless host; results/ablation_heldout_qwen.txt)
                      "loop_nogeo": (0.8, 0.0, 2.5, "0.8%"), "loop_score": (0.0, 0, 0, "0%")},
}
ORDER = ["loop_measured", "best_of_n", "loop_binary"]
# DeepSeek panel: the feedback ladder (most information first), then best-of-20 for reference
ORDER_DS = ["loop_measured", "loop_nogeo", "loop_score", "loop_binary", "best_of_n"]


def fig_main():
    """Horizontal bars, one panel per model (Dec 15 redesign: the poster column is ~7.4 in wide, so
    the figure is drawn near that size and its lettering prints close to the body text). Condition
    names are written once, on the shared y axis; the ablations are the lighter blues (caption)."""
    names = {"loop_measured": "measured", "loop_nogeo": "no geometry", "loop_score": "score only",
             "loop_binary": "pass/fail", "best_of_n": "best-of-20"}
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3), dpi=300, sharey=True)
    y = np.arange(len(ORDER_DS))[::-1]                     # measured on top
    for ax, (model, res) in zip(axs, RESULTS.items()):
        for yi, cond in zip(y, ORDER_DS):
            v, lo, hi, label = res[cond]
            ax.barh(yi, v, height=0.66, color=COL[cond], zorder=3)
            if hi > lo:
                ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], color=TEXT, capsize=4, lw=1.3, zorder=4)
            ax.text(max(v, hi) + 1.2, yi, label, ha="left", va="center", fontsize=15,
                    fontweight="bold", color=TEXT)
        ax.set_title(model, fontsize=15, color=TEXT, pad=6)
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.tick_params(axis="x", labelsize=12.5)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("test briefs solved (%)", fontsize=13, color=TEXT)
    axs[0].set_yticks(y, [names[c] for c in ORDER_DS], fontsize=15, color=TEXT)
    fig.tight_layout(w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"poster_main_result.{ext}", facecolor="white", bbox_inches="tight")
    print("wrote", FIGS / "poster_main_result.png")


# bar colours for the task figure (colour-blind-safe together with the pen blue;
# bars are also named on the figure). Text uses a darker step where the bar colour is light.
BAR = {"crank": ("#008a17", "#008a17"), "coupler": ("#e24d8b", "#c2255c"),
       "rocker": ("#d28e05", "#9a6700"), "ground": ("#555555", "#555555")}
C_DOT = "#191919"
C_ERR, C_ERR_TEXT = "#ec4647", "#c92a2a"   # error gap: reference-palette red, darker step for text


def fig_task(brief="heldout-017", seed=2, attempt=7, pose=90):
    """The task on one real design: the measured loop's solved linkage for this brief
    (the last frame of the replay GIF). Short labels only; the poster bullets explain them.
    pose = crank angle in degrees (90: crank straight up, the least cluttered view)."""
    from matplotlib.patches import Arc
    targets = np.asarray(next(b for b in load("heldout") if b["id"] == brief)["targets"])
    rec = next(r for r in map(json.loads, open(TRACES / f"heldout_loop_measured_s{seed}_B20.jsonl"))
               if r["event"] == "eval" and r["brief_id"] == brief and r["attempt"] == attempt)
    d = Design.from_dict(rec["design"])
    sim, rep = simulate(d), rec["report"]
    P, A, B = sim["P"], sim["A"], sim["B"]
    O2, O4 = np.array([0.0, 0.0]), np.array([d.d, 0.0])
    a_, b_, p_ = A[pose], B[pose], P[pose]
    e = (b_ - a_) / np.linalg.norm(b_ - a_)
    n = np.array([-e[1], e[0]])
    q = a_ + d.u * e                                          # foot of v on the coupler line

    fig, ax = plt.subplots(figsize=(8.4, 4.0), dpi=300)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-88, 112); ax.set_ylim(-52, 60)
    lab = dict(fontsize=16, fontweight="bold", zorder=9)
    small = dict(fontsize=14, color=TEXT, zorder=9)

    # pen path, targets, the largest gap (so it is visible)
    ax.plot(P[:, 0], P[:, 1], color=COL["loop_measured"], lw=2.5, zorder=3)
    ax.scatter(targets[:, 0], targets[:, 1], s=55, color=C_DOT, edgecolor="white", lw=1, zorder=5)
    k = int(np.argmax(rep["per_target_error_mm"]))
    t = targets[k]
    near = P[np.argmin(np.linalg.norm(P - t, axis=1))]
    ax.plot(*zip(t, near), color=C_ERR, lw=3, zorder=6)
    ax.text(*(t + np.array([4, 0])), "error", ha="left", va="center", fontsize=15, fontweight="bold",
            color=C_ERR_TEXT, zorder=9)
    ax.text(-84, -47, "pen path", color=COL["loop_measured"], ha="left", va="center", **{**lab, "fontsize": 15})
    bot = targets[np.argmin(targets[:, 1])]
    ax.annotate("target points", bot, xytext=(-12, -47), va="center",
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=1), **small)

    # bars, each in its own colour, named in that colour
    ax.plot(*zip(O2, O4), color=BAR["ground"][0], lw=3, ls="--", zorder=2)
    for name, (p, r) in [("crank", (O2, a_)), ("coupler", (a_, b_)), ("rocker", (O4, b_))]:
        ax.plot(*zip(p, r), color=BAR[name][0], lw=6, solid_capstyle="round", zorder=4)
    ax.add_patch(plt.Polygon([a_, b_, p_], closed=True, alpha=0.13, color=BAR["coupler"][0], zorder=2))
    ax.plot(*zip(a_, p_), color=BAR["coupler"][0], lw=1, alpha=0.5, zorder=2)
    ax.plot(*zip(b_, p_), color=BAR["coupler"][0], lw=1, alpha=0.5, zorder=2)
    ax.scatter(*np.array([a_, b_]).T, s=60, color="white", edgecolor=C_LINK, lw=1.8, zorder=7)
    ax.scatter(*p_, s=120, color=COL["loop_measured"], edgecolor="k", zorder=8)
    ax.scatter(*np.array([O2, O4]).T, marker="^", s=230, color=C_GROUND, zorder=6)

    ang = np.degrees(np.arctan2(e[1], e[0]))
    ax.text(*(a_ + 0.40 * (b_ - a_) + 6 * n), "coupler b", rotation=ang, rotation_mode="anchor",
            ha="center", va="center", color=BAR["coupler"][1], **lab)
    ax.text(4, 10, "crank a", ha="left", va="center", color=BAR["crank"][1], **lab)
    ax.text(*((O2 + O4) / 2 + np.array([0, -4])), "ground d", ha="center", va="top", color=BAR["ground"][1], **lab)
    ax.text(*((O4 + b_) / 2 + np.array([5, 0])), "rocker c", ha="left", va="center", color=BAR["rocker"][1], **lab)

    # pen offset u along the coupler line, v perpendicular to it
    ax.plot(*zip(a_, q), color=TEXT2, lw=1.4, ls=":", zorder=3)
    ax.plot(*zip(q, p_), color=TEXT2, lw=1.4, ls=":", zorder=3)
    ax.text(*((a_ + q) / 2 + 4.5 * n), "u", ha="center", va="center", fontsize=17, style="italic", color=TEXT)
    ax.text(*((q + p_) / 2 - 4.5 * e), "v", ha="center", va="center", fontsize=17, style="italic", color=TEXT)
    ax.text(*(p_ + np.array([-3, 5])), "pen P", ha="right", va="bottom", **small)

    # transmission angle mu at B, between B->A and B->O4
    t1 = np.degrees(np.arctan2(*(a_ - b_)[::-1])) % 360
    t2 = np.degrees(np.arctan2(*(O4 - b_)[::-1])) % 360
    lo_, hi_ = sorted([t1, t2])
    ax.add_patch(Arc(b_, 24, 24, theta1=lo_, theta2=hi_, color=C_DOT, lw=2, zorder=8))
    mid = np.radians((lo_ + hi_) / 2)
    ax.text(*(b_ + 18.5 * np.array([np.cos(mid), np.sin(mid)])), "μ", fontsize=18, color=C_DOT,
            ha="center", va="center", zorder=9)

    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"poster_task.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.05)
    print("wrote", FIGS / "poster_task.png")


def fig_case_a(brief="heldout-017", seed=2):
    """Same data and drawing as figures/case_A_*.png, shorter and with poster-size text."""
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=300)
    draw(ax, brief, seed, ymax=50, band=50, labels=False)
    ax.set_xlim(0.5, 20.5)
    ax.set_xlabel("attempt (checker call)", fontsize=14)
    ax.set_ylabel("path error\n(% of target size)", fontsize=13)
    kw = dict(fontsize=15, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=1.1))
    ax.annotate("both ≈ 8% at attempt 3", xy=(3, 8.6), xytext=(3.4, 12.8), **kw)
    # legend above the plot: the two loops, the solved line, and the failed-attempt markers
    line = dict(lw=2, marker="o", ms=5, mec="white", mew=1.2)
    handles = [Line2D([], [], color=COL["loop_measured"], label="measured feedback", **line),
               Line2D([], [], color=COL["loop_binary"], label="pass/fail feedback", **line),
               Line2D([], [], color="#006c10", lw=1.5, ls="--", label="solved (< 5%)"),
               Line2D([], [], ls="", marker="$×$", ms=10, color=TEXT2, label="broke a rule"),
               Line2D([], [], ls="", marker="$?$", ms=10, color=TEXT2, label="unreadable answer")]
    h = handles  # column-major fill: row 1 = the two loops + solved line, row 2 = the markers
    ax.legend(handles=[h[0], h[3], h[1], h[4], h[2]], loc="lower left", bbox_to_anchor=(-0.01, 1.0),
              ncol=3, frameon=False, fontsize=12.5, handlelength=1.6, handletextpad=0.5,
              columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"poster_case_A.{ext}", facecolor="white", bbox_inches="tight")
    print("wrote", FIGS / "poster_case_A.png")


if __name__ == "__main__":
    fig_main()
    fig_task()
    fig_case_a()
