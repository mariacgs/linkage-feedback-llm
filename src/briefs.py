"""Brief generator: makes design puzzles that are guaranteed to be solvable.

Recipe (same idea as the LINKS dataset, Nobari et al. 2022):
  1. sample a random four-bar that passes every rule,
  2. record the curve its pen point draws,
  3. keep 6-10 points spread along that curve as targets,
  4. hide the parameters (kept only as `ground_truth`, never shown to the agent).

Difficulty tier by curve *sharpness* = peak curvature x path length / (2*pi)
(a circle scores 1): "easy" < 3 (rounded ovals), "hard" 5-10 (pointed or teardrop curves).
Until Nov 24 "hard" was > 10 (near-cusp curves); no method solved one under the v2 prompts,
so, by a rule fixed in advance, it became 5-10 (old splits: data/archive_hard_gt10/). Measured on random valid designs: median ~4.5, quartiles ~2.6 / ~16.
(Convexity is recorded too, but almost all valid curves are convex, so it can't split tiers.)

Usage:  python -m src.briefs            # writes data/briefs_dev.json, data/briefs_heldout.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .checker import (BOX_X, BOX_Y, MIN_BAR, MU_MIN, MU_MAX, FEASIBLE_ERR, BOX_SIZE,
                      Design, check, simulate)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Sampling ranges for the hidden ground-truth designs.
RANGES = {"d": (40, 150), "a": (10, 60), "b": (30, 150), "c": (30, 150),
          "u": (-80, 120), "v": (-80, 80)}
EASY_MAX_SHARPNESS = 3.0    # < this -> easy
HARD_MIN_SHARPNESS = 5.0    # hard = HARD_MIN..HARD_MAX (was > 10 before Nov 24)
HARD_MAX_SHARPNESS = 10.0   # sharper curves (and the 3-5 band) are skipped
MIN_PATH_EXTENT = 40.0      # mm; skip tiny, trivial curves


def convexity(path: np.ndarray) -> float:
    closed = np.vstack([path, path[:1]])
    length = np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()
    hull = ConvexHull(path)
    return float(hull.area / length)  # in 2-D, ConvexHull.area is the perimeter


def sharpness(path: np.ndarray) -> float:
    """Peak curvature x path length / (2*pi); equals 1 for a circle."""
    Q = np.vstack([path[-1:], path, path[:1]])
    d1 = (Q[2:] - Q[:-2]) / 2
    d2 = Q[2:] - 2 * Q[1:-1] + Q[:-2]
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(
        np.linalg.norm(d1, axis=1) ** 3, 1e-12)
    length = np.linalg.norm(np.diff(np.vstack([path, path[:1]]), axis=0), axis=1).sum()
    return float(k.max() * length / (2 * np.pi))


def targets_along(path: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k points evenly spaced by arc length, random starting offset."""
    closed = np.vstack([path, path[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    offset = rng.uniform(0, total / k)
    q = (offset + np.arange(k) * total / k) % total
    x = np.interp(q, s, closed[:, 0])
    y = np.interp(q, s, closed[:, 1])
    return np.round(np.stack([x, y], axis=1), 1)


def sample_brief(rng: np.random.Generator, want_tier: str) -> dict | None:
    params = {k: float(np.round(rng.uniform(*r), 1)) for k, r in RANGES.items()}
    params["branch"] = int(rng.choice([-1, 1]))
    des = Design.from_dict(params)
    rep = check(des)
    if not rep["rules_ok"]:
        return None
    path = simulate(des)["P"]
    extent = np.ptp(path, axis=0)
    if extent.min() < 10 or np.hypot(*extent) < MIN_PATH_EXTENT:
        return None
    sharp = sharpness(path)
    tier = ("easy" if sharp < EASY_MAX_SHARPNESS
            else "hard" if HARD_MIN_SHARPNESS <= sharp <= HARD_MAX_SHARPNESS else None)
    if tier != want_tier:
        return None
    k = int(rng.integers(6, 11))
    T = targets_along(path, k, rng)
    gt = check(des, T)
    assert gt["feasible"] and gt["error_norm"] < 2e-3, "ground truth must solve its own brief"
    return {
        "tier": tier,
        "sharpness": round(sharp, 3),
        "convexity": round(convexity(path), 4),
        "n_targets": k,
        "targets": T.tolist(),
        "ground_truth": des.to_dict(),
        "ground_truth_error_norm": gt["error_norm"],
    }


def make_split(name: str, n_easy: int, n_hard: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    briefs = []
    for tier, n in (("easy", n_easy), ("hard", n_hard)):
        tries = 0
        while sum(b["tier"] == tier for b in briefs) < n:
            tries += 1
            if tries > 2_000_000:
                raise RuntimeError(f"could not generate enough {tier} briefs")
            b = sample_brief(rng, tier)
            if b is not None:
                briefs.append(b)
    for i, b in enumerate(briefs):
        b["id"] = f"{name}-{i:03d}"
        b["split"] = name
    return briefs


def brief_constants() -> dict:
    return {"box_x": list(BOX_X), "box_y": list(BOX_Y), "min_bar": MIN_BAR,
            "mu_min": MU_MIN, "mu_max": MU_MAX, "feasible_error_norm": FEASIBLE_ERR,
            "box_size": BOX_SIZE}


def load(split: str) -> list[dict]:
    return json.loads((DATA_DIR / f"briefs_{split}.json").read_text())["briefs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-seed", type=int, default=2026_11_22)
    ap.add_argument("--heldout-seed", type=int, default=2026_12_01)
    ap.add_argument("--force", action="store_true", help="overwrite existing frozen splits")
    args = ap.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    for name, ne, nh, seed in (("dev", 10, 10, args.dev_seed),
                                ("heldout", 20, 20, args.heldout_seed)):
        out = DATA_DIR / f"briefs_{name}.json"
        if out.exists() and not args.force:
            print(f"{out} exists (frozen) - skipping; use --force to regenerate")
            continue
        briefs = make_split(name, ne, nh, seed)
        out.write_text(json.dumps({"split": name, "seed": seed, "constants": brief_constants(),
                                   "briefs": briefs}, indent=1))
        print(f"wrote {out}: {len(briefs)} briefs")


if __name__ == "__main__":
    main()
