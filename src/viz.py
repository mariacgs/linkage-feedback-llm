"""Drawings: a linkage + its pen path + the target dots, and replay animations.

Usage:
  python -m src.viz briefs   --split dev           # grid of all briefs (ground truth)
  python -m src.viz anatomy                        # labelled diagram for the cheat sheet
  python -m src.viz replay   --trace traces/X.jsonl --brief dev-003 [--out replay.gif]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .checker import BOX_X, BOX_Y, Design, check, simulate

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

C_PATH, C_TARGET, C_LINK, C_GROUND = "#2a6fdb", "#e4572e", "#333333", "#888888"


def draw_linkage(ax, design: Design, targets=None, step: int = 30, title: str | None = None,
                 show_box: bool = True, labels: bool = False):
    sim = simulate(design)
    P, A, B, ok = sim["P"], sim["A"], sim["B"], sim["ok"]
    if show_box:
        ax.add_patch(plt.Rectangle((BOX_X[0], BOX_Y[0]), BOX_X[1] - BOX_X[0], BOX_Y[1] - BOX_Y[0],
                                   fill=False, ls=":", color=C_GROUND, lw=0.8))
    ax.plot(P[:, 0], P[:, 1], color=C_PATH, lw=1.6, label="pen path")
    if targets is not None:
        T = np.asarray(targets)
        ax.scatter(T[:, 0], T[:, 1], s=28, color=C_TARGET, zorder=5, label="targets")
    O2, O4 = np.array([0.0, 0.0]), np.array([design.d, 0.0])
    i = step if ok[step] else int(np.argmax(ok)) if ok.any() else None
    if i is not None:
        a_, b_, p_ = A[i], B[i], P[i]
        ax.plot(*zip(O2, a_), color=C_LINK, lw=3)                       # crank
        ax.plot(*zip(a_, b_), color=C_LINK, lw=3)                       # coupler
        ax.plot(*zip(O4, b_), color=C_LINK, lw=3)                       # rocker
        ax.add_patch(plt.Polygon([a_, b_, p_], closed=True, alpha=0.25, color=C_LINK))
        ax.scatter(*np.array([a_, b_]).T, s=22, color="white", edgecolor=C_LINK, zorder=6)
        ax.scatter(*p_, s=36, color=C_PATH, edgecolor="k", zorder=7)
        if labels:
            ax.annotate("crank (a)", (a_ / 2), textcoords="offset points", xytext=(-40, 8))
            ax.annotate("coupler (b)", (a_ + b_) / 2, textcoords="offset points", xytext=(-10, 10))
            ax.annotate("rocker (c)", (O4 + b_) / 2, textcoords="offset points", xytext=(8, 0))
            ax.annotate("pen point P (u, v)", p_, textcoords="offset points", xytext=(8, 8))
            ax.annotate("A", a_, textcoords="offset points", xytext=(-12, -12))
            ax.annotate("B", b_, textcoords="offset points", xytext=(6, -12))
    ax.plot(*zip(O2, O4), color=C_GROUND, lw=2, ls="--")
    ax.scatter(*np.array([O2, O4]).T, marker="^", s=70, color=C_GROUND, zorder=6)
    if labels:
        ax.annotate("O2 (0,0)", O2, textcoords="offset points", xytext=(-20, -18))
        ax.annotate("O4 (d,0)", O4, textcoords="offset points", xytext=(-10, -18))
        ax.annotate("ground (d)", (O2 + O4) / 2, textcoords="offset points", xytext=(-20, -30))
    ax.set_aspect("equal")
    ax.set_xlim(BOX_X[0] - 10, BOX_X[1] + 10)
    ax.set_ylim(BOX_Y[0] - 10, BOX_Y[1] + 10)
    ax.tick_params(labelsize=6)
    if title:
        ax.set_title(title, fontsize=8)


def fig_briefs(split: str):
    from .briefs import load
    briefs = load(split)
    n = len(briefs)
    cols = 5
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.6))
    for ax, b in zip(axes.flat, briefs):
        draw_linkage(ax, Design.from_dict(b["ground_truth"]), b["targets"],
                     title=f"{b['id']} {b['tier']} (sharp {b['sharpness']:.1f})", show_box=False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / f"briefs_{split}.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)


def fig_anatomy():
    d = Design(d=80, a=25, b=75, c=60, u=40, v=30, branch=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    draw_linkage(ax, d, step=60, labels=True, show_box=False,
                 title="Four-bar linkage: turn the crank, the pen point P draws the blue curve")
    ax.set_xlim(-50, 150)
    ax.set_ylim(-60, 140)
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / "anatomy.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


def replay(trace_path: Path, brief_id: str, out: Path | None = None):
    """Animate every design the agent tried on one brief (one frame per checker call)."""
    from .briefs import load
    rows = [json.loads(l) for l in trace_path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("brief_id") == brief_id and r.get("event") == "eval"]
    if not rows:
        raise SystemExit(f"no eval rows for {brief_id} in {trace_path}")
    split = brief_id.split("-")[0]
    brief = next(b for b in load(split) if b["id"] == brief_id)
    fig, ax = plt.subplots(figsize=(5, 5))

    def frame(i):
        ax.clear()
        r = rows[i]
        rep = r["report"]
        if r.get("design") is None:
            ax.text(0.5, 0.5, f"try {i+1}: invalid answer", transform=ax.transAxes, ha="center")
            return
        draw_linkage(ax, Design.from_dict(r["design"]), brief["targets"], show_box=True)
        broken = [k for k, v in rep.get("rules", {}).items() if not v]
        ax.set_title(f"{r.get('condition','')} - try {i+1}/{len(rows)}  "
                     f"err {100*rep.get('error_norm', 1):.1f}%  "
                     f"{'FEASIBLE' if rep.get('feasible') else 'broken: ' + ','.join(broken) if broken else 'too far'}",
                     fontsize=8)

    anim = FuncAnimation(fig, frame, frames=len(rows), interval=700)
    out = out or FIG_DIR / f"replay_{brief_id}.gif"
    FIG_DIR.mkdir(exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=1.5))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["briefs", "anatomy", "replay"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--trace")
    ap.add_argument("--brief")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.what == "briefs":
        fig_briefs(a.split)
    elif a.what == "anatomy":
        fig_anatomy()
    else:
        replay(Path(a.trace), a.brief, Path(a.out) if a.out else None)


if __name__ == "__main__":
    main()
