"""Four-bar linkage checker.

Frame and parameters (all lengths in mm):
    O2 = (0, 0)   ground pivot of the crank
    O4 = (d, 0)   ground pivot of the rocker
    a  crank length      (O2 -> A)
    b  coupler length    (A  -> B)
    c  rocker length     (O4 -> B)
    u, v  pen point P in the coupler frame: P = A + u*e + v*n,
          e = unit vector A->B, n = e rotated +90 degrees
    branch  +1 or -1: which of the two circle intersections B takes
            (the two "assembly modes", often called open / crossed)

The crank angle theta sweeps 0..360 deg in N_STEPS steps. At each step B is the
intersection of the circle (centre A, radius b) and the circle (centre O4, radius c).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
import math

import numpy as np

N_STEPS = 360

# Workspace / rule constants (shared with the brief generator and prompts).
BOX_X = (-150.0, 150.0)
BOX_Y = (-150.0, 150.0)
BOX_SIZE = 300.0            # side of the square workspace (mm)
MIN_BAR = 10.0              # every bar must be at least this long
MU_MIN, MU_MAX = 40.0, 140.0  # transmission-angle limits (degrees)
FEASIBLE_ERR = 0.05         # normalised mean path error threshold: 5% of the target-cloud size
GRASHOF_MARGIN = 1.0        # mm; stay clearly away from the change-point case

PARAM_NAMES = ("d", "a", "b", "c", "u", "v", "branch")


@dataclass
class Design:
    d: float
    a: float
    b: float
    c: float
    u: float
    v: float
    branch: int = 1

    @classmethod
    def from_dict(cls, x: dict) -> "Design":
        missing = [k for k in PARAM_NAMES if k not in x and k != "branch"]
        if missing:
            raise ValueError(f"missing parameters: {missing}")
        br = int(x.get("branch", 1))
        if br not in (1, -1):
            raise ValueError("branch must be +1 or -1")
        vals = {k: float(x[k]) for k in PARAM_NAMES if k != "branch"}
        for k, val in vals.items():
            if not math.isfinite(val):
                raise ValueError(f"parameter {k} is not a finite number")
        return cls(branch=br, **vals)

    def to_dict(self) -> dict:
        return asdict(self)


def simulate(design: Design, n_steps: int = N_STEPS) -> dict:
    """Return joint trajectories. Entries are NaN where the linkage cannot assemble."""
    d, a, b, c, u, v, br = (design.d, design.a, design.b, design.c,
                            design.u, design.v, design.branch)
    theta = np.linspace(0.0, 2 * np.pi, n_steps, endpoint=False)
    A = np.stack([a * np.cos(theta), a * np.sin(theta)], axis=1)
    O4 = np.array([d, 0.0])

    diff = O4 - A                              # A -> O4
    r = np.linalg.norm(diff, axis=1)
    ok = (r <= b + c) & (r >= abs(b - c)) & (r > 1e-9)
    r_safe = np.where(r > 1e-9, r, 1.0)
    e = diff / r_safe[:, None]
    n = np.stack([-e[:, 1], e[:, 0]], axis=1)
    l = (b * b - c * c + r_safe * r_safe) / (2 * r_safe)
    h = np.sqrt(np.clip(b * b - l * l, 0.0, None))
    B = A + l[:, None] * e + br * h[:, None] * n

    eab = (B - A) / max(b, 1e-9)
    nab = np.stack([-eab[:, 1], eab[:, 0]], axis=1)
    P = A + u * eab + v * nab

    # transmission angle: angle at B between coupler (B->A) and rocker (B->O4)
    cos_mu = (b * b + c * c - r_safe * r_safe) / (2 * b * c) if b > 0 and c > 0 else np.ones_like(r)
    mu = np.degrees(np.arccos(np.clip(cos_mu, -1.0, 1.0)))

    for arr in (B, P):
        arr[~ok] = np.nan
    mu = np.where(ok, mu, np.nan)
    return {"theta_deg": np.degrees(theta), "A": A, "B": B, "P": P, "mu": mu, "ok": ok}


def grashof(design: Design) -> dict:
    """Grashof classification. The crank turns fully iff s+l < p+q and the
    crank (or the ground, giving a double crank) is the shortest bar."""
    bars = {"ground": design.d, "crank": design.a, "coupler": design.b, "rocker": design.c}
    vals = sorted(bars.values())
    s, p, q, l = vals
    is_grashof = s + l < p + q - GRASHOF_MARGIN
    shortest = min(bars, key=bars.get)
    full_rotation = is_grashof and shortest in ("crank", "ground")
    if not is_grashof:
        kind = "non-Grashof (triple rocker: crank cannot turn fully)"
    elif shortest == "crank":
        kind = "crank-rocker"
    elif shortest == "ground":
        kind = "double-crank"
    else:
        kind = "double-rocker (crank cannot turn fully)"
    return {"is_grashof": bool(is_grashof), "shortest": shortest,
            "s_plus_l": s + l, "p_plus_q": p + q,
            "full_rotation": bool(full_rotation), "kind": kind}


def _point_to_polyline(points: np.ndarray, poly: np.ndarray, closed: bool) -> np.ndarray:
    """Min distance from each point to a polyline (vectorised point-to-segment)."""
    if len(poly) == 0:
        return np.full(len(points), np.inf)
    if len(poly) == 1:
        return np.linalg.norm(points - poly[0], axis=1)
    P0 = poly
    P1 = np.roll(poly, -1, axis=0)
    if not closed:
        P0, P1 = P0[:-1], P1[:-1]
    seg = P1 - P0                                   # (S,2)
    seg_len2 = np.maximum((seg ** 2).sum(1), 1e-12)
    w = points[:, None, :] - P0[None, :, :]         # (T,S,2)
    t = np.clip((w * seg[None]).sum(-1) / seg_len2[None], 0.0, 1.0)
    proj = P0[None] + t[..., None] * seg[None]
    dist = np.linalg.norm(points[:, None, :] - proj, axis=-1)
    return dist.min(axis=1)


def check(design: Design | dict, targets: np.ndarray | list | None = None) -> dict:
    """Run the full check. Returns a JSON-serialisable report."""
    if isinstance(design, dict):
        design = Design.from_dict(design)
    sim = simulate(design)
    ok = sim["ok"]
    g = grashof(design)

    bars = {"ground": design.d, "crank": design.a, "coupler": design.b, "rocker": design.c}
    short_bars = {k: v for k, v in bars.items() if v < MIN_BAR}

    # lock angles: contiguous ranges of theta where the linkage cannot assemble
    lock_ranges = []
    if not ok.all():
        bad = ~ok
        th = sim["theta_deg"]
        start = None
        for i in range(len(bad)):
            if bad[i] and start is None:
                start = th[i]
            if not bad[i] and start is not None:
                lock_ranges.append([float(start), float(th[i - 1])])
                start = None
        if start is not None:
            lock_ranges.append([float(start), float(th[-1])])

    assembles_all = bool(ok.all())
    mu = sim["mu"][ok]
    mu_min = float(mu.min()) if mu.size else float("nan")
    mu_max = float(mu.max()) if mu.size else float("nan")
    mu_ok = bool(mu.size and mu_min >= MU_MIN and mu_max <= MU_MAX)

    # bounding box of all moving and fixed joints over the valid steps
    pts = [np.array([[0.0, 0.0], [design.d, 0.0]]), sim["A"][ok], sim["B"][ok], sim["P"][ok]]
    allpts = np.concatenate([p for p in pts if len(p)], axis=0)
    xmin, ymin = allpts.min(0)
    xmax, ymax = allpts.max(0)
    in_box = bool(xmin >= BOX_X[0] and xmax <= BOX_X[1] and ymin >= BOX_Y[0] and ymax <= BOX_Y[1])

    full_rotation = bool(g["full_rotation"] and assembles_all)
    rules = {
        "full_rotation": full_rotation,
        "transmission_angle": mu_ok,
        "in_box": in_box,
        "min_bar_length": not short_bars,
    }
    report = {
        "design": design.to_dict(),
        "rules": rules,
        "rules_ok": all(rules.values()),
        "grashof": g,
        "assembles_fraction": float(ok.mean()),
        "lock_ranges_deg": lock_ranges,
        "mu_min_deg": mu_min,
        "mu_max_deg": mu_max,
        "bbox": [float(xmin), float(ymin), float(xmax), float(ymax)],
        "short_bars": short_bars,
    }

    if targets is not None:
        T = np.asarray(targets, dtype=float)
        path = sim["P"][ok]
        closed = assembles_all
        # normalise by the size of the target cloud (diagonal of its bounding box), so a
        # small curve is as demanding as a big one
        scale = float(max(np.hypot(*np.ptp(T, axis=0)), 1e-6))
        if len(path):
            per = _point_to_polyline(T, path, closed=closed)
            mean_err = float(per.mean())
            err_norm = mean_err / scale
        else:
            per = np.full(len(T), np.nan)
            mean_err = float("inf")
            err_norm = 1.0
        report.update({
            "per_target_error_mm": [float(x) for x in per],
            "mean_error_mm": mean_err,
            "target_scale_mm": scale,
            "error_norm": float(min(err_norm, 1.0)),
            "feasible": bool(report["rules_ok"] and err_norm < FEASIBLE_ERR),
        })
    else:
        report["feasible"] = report["rules_ok"]
    return report


def path_of(design: Design | dict) -> np.ndarray:
    """Coupler-point path (NaN rows where unassembled)."""
    if isinstance(design, dict):
        design = Design.from_dict(design)
    return simulate(design)["P"]
