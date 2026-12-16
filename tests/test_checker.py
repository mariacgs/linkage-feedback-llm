"""Tests for the four-bar checker.

1. Hand-checkable textbook cases (Grashof classes, locking, transmission angle).
2. Independent cross-check against pylinkage on 200 random linkages.
"""

import math

import numpy as np
import pytest

from src.checker import Design, check, grashof, simulate, _point_to_polyline


# ---------- 1. textbook cases ----------

def test_crank_rocker_classification_and_full_rotation():
    # s=20 (crank), l=80, p+q=70+50=120 > 100 -> Grashof, crank shortest -> crank-rocker
    d = Design(d=80, a=20, b=70, c=50, u=30, v=10, branch=1)
    g = grashof(d)
    assert g["is_grashof"] and g["kind"] == "crank-rocker" and g["full_rotation"]
    sim = simulate(d)
    assert sim["ok"].all()


def test_double_rocker_cannot_turn_fully():
    # coupler shortest -> double rocker: crank cannot fully rotate
    d = Design(d=80, a=60, b=20, c=70, u=10, v=0, branch=1)
    g = grashof(d)
    assert g["is_grashof"] and not g["full_rotation"]
    r = check(d)
    assert not r["rules"]["full_rotation"]
    assert r["assembles_fraction"] < 1.0
    assert r["lock_ranges_deg"], "a double rocker must have angles where it locks"


def test_non_grashof_locks():
    # s+l = 20+100 = 120 > p+q = 40+50 = 90 -> non-Grashof
    d = Design(d=100, a=40, b=50, c=20, u=10, v=0, branch=1)
    assert not grashof(d)["is_grashof"]
    r = check(d)
    assert not r["rules"]["full_rotation"]


def test_link_lengths_preserved_everywhere():
    d = Design(d=80, a=20, b=70, c=50, u=30, v=10, branch=-1)
    sim = simulate(d)
    A, B = sim["A"], sim["B"]
    assert np.allclose(np.linalg.norm(A, axis=1), 20)
    assert np.allclose(np.linalg.norm(B - A, axis=1), 70)
    assert np.allclose(np.linalg.norm(B - np.array([80, 0]), axis=1), 50)


def test_transmission_angle_matches_geometry():
    d = Design(d=80, a=20, b=70, c=50, u=0, v=0, branch=1)
    sim = simulate(d)
    BA = sim["A"] - sim["B"]
    BO = np.array([80.0, 0.0]) - sim["B"]
    cosmu = (BA * BO).sum(1) / (np.linalg.norm(BA, axis=1) * np.linalg.norm(BO, axis=1))
    mu = np.degrees(np.arccos(np.clip(cosmu, -1, 1)))
    assert np.allclose(mu, sim["mu"], atol=1e-6)
    # extreme transmission angles of a crank-rocker occur when crank is collinear with ground
    r_min, r_max = 80 - 20, 80 + 20
    mu_min = math.degrees(math.acos((70**2 + 50**2 - r_min**2) / (2 * 70 * 50)))
    mu_max = math.degrees(math.acos((70**2 + 50**2 - r_max**2) / (2 * 70 * 50)))
    assert sim["mu"].min() == pytest.approx(mu_min, abs=1e-6)
    assert sim["mu"].max() == pytest.approx(mu_max, abs=1e-6)


def test_branches_are_mirror_images_about_line_A_O4():
    d1 = Design(d=80, a=20, b=70, c=50, u=0, v=0, branch=1)
    d2 = Design(d=80, a=20, b=70, c=50, u=0, v=0, branch=-1)
    B1, B2 = simulate(d1)["B"], simulate(d2)["B"]
    assert not np.allclose(B1, B2)
    # both satisfy the constraints; they are the two circle intersections
    for B in (B1, B2):
        assert np.allclose(np.linalg.norm(B - np.array([80, 0]), axis=1), 50)


def test_targets_on_own_path_give_zero_error_and_feasible():
    d = Design(d=80, a=20, b=70, c=50, u=30, v=10, branch=1)
    path = simulate(d)["P"]
    targets = path[::45]
    r = check(d, targets)
    assert r["mean_error_mm"] < 1e-9
    assert r["rules_ok"] == r["feasible"]


def test_out_of_box_and_short_bar_flags():
    big = Design(d=80, a=20, b=70, c=50, u=300, v=0, branch=1)
    assert not check(big)["rules"]["in_box"]
    short = Design(d=80, a=5, b=70, c=50, u=10, v=0, branch=1)
    r = check(short)
    assert not r["rules"]["min_bar_length"] and "crank" in r["short_bars"]


def test_point_to_polyline():
    poly = np.array([[0, 0], [10, 0], [10, 10]], dtype=float)
    pts = np.array([[5, 3], [12, 5], [-1, 0]], dtype=float)
    dist = _point_to_polyline(pts, poly, closed=False)
    assert np.allclose(dist, [3, 2, 1])


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        Design.from_dict({"d": 1, "a": 1, "b": 1, "c": 1, "u": 0})  # missing v
    with pytest.raises(ValueError):
        Design.from_dict({"d": 1, "a": 1, "b": 1, "c": 1, "u": 0, "v": 0, "branch": 2})
    with pytest.raises(ValueError):
        Design.from_dict({"d": float("nan"), "a": 1, "b": 1, "c": 1, "u": 0, "v": 0})


# ---------- 2. independent cross-check vs pylinkage ----------

pylinkage = pytest.importorskip("pylinkage")


def _pylinkage_path(des: Design, n: int):
    from pylinkage.components import Ground
    from pylinkage.actuators import Crank
    from pylinkage.dyads import RRRDyad, FixedDyad
    from pylinkage.simulation import Linkage

    ours = simulate(des)
    # pylinkage's first step is already advanced by one increment -> start at -1 deg
    O1 = Ground(0.0, 0.0, name="O2")
    O4 = Ground(des.d, 0.0, name="O4")
    crank = Crank(anchor=O1, radius=des.a, angular_velocity=math.radians(1.0),
                  initial_angle=-math.radians(1.0), name="crank")
    # seed the dyad with our B at theta=0 so it picks the same assembly branch
    B = RRRDyad(anchor1=crank.output, anchor2=O4, distance1=des.b, distance2=des.c,
                x=float(ours["B"][0, 0]), y=float(ours["B"][0, 1]), name="B")
    P = FixedDyad(anchor1=crank.output, anchor2=B, distance=math.hypot(des.u, des.v),
                  angle=math.atan2(des.v, des.u), name="P")
    link = Linkage([O1, O4, crank, B, P], name="fourbar")
    out = []
    for pos in link.step(iterations=n):
        out.append(pos[-1])
    return np.array(out, dtype=float), ours["P"][:n]


def _random_full_rotation_designs(k: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    designs = []
    while len(designs) < k:
        d = Design(d=rng.uniform(40, 150), a=rng.uniform(10, 60), b=rng.uniform(30, 150),
                   c=rng.uniform(30, 150), u=rng.uniform(-80, 120), v=rng.uniform(-80, 80),
                   branch=int(rng.choice([-1, 1])))
        g = grashof(d)
        if g["full_rotation"] and simulate(d)["ok"].all() and np.nanmin(simulate(d)["mu"]) > 5 \
                and np.nanmax(simulate(d)["mu"]) < 175:
            designs.append(d)
    return designs


def test_matches_pylinkage_on_200_random_linkages():
    designs = _random_full_rotation_designs(200, seed=123)
    worst = 0.0
    for des in designs:
        theirs, ours = _pylinkage_path(des, 360)
        err = np.abs(theirs - ours).max()
        worst = max(worst, err)
    assert worst < 1e-6, f"max disagreement with pylinkage: {worst}"
