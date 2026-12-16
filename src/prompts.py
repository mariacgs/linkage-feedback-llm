"""All prompt text in one place (goes into the report appendix verbatim).

Fairness rules:
  * every LLM condition uses the SAME system prompt and the SAME brief text;
  * the parameter ranges told to the LLM are exactly the ranges the random sweep samples
    from, so the AI and the non-AI baseline start with the same information;
  * the loop variants differ ONLY in the feedback text (binary vs measured; the ablations
    score-only and measured-without-geometry were added after the main results).
"""

from __future__ import annotations

import json
import math

from .briefs import RANGES
from .checker import BOX_X, BOX_Y, MIN_BAR, MU_MIN, MU_MAX, FEASIBLE_ERR

SYSTEM = f"""You are a mechanical design assistant. You design planar four-bar linkages.

Frame and parameters (lengths in mm):
- Ground pivot O2 is fixed at (0, 0); ground pivot O4 is at (d, 0).
- Crank of length a turns fully around O2: A = (a cos t, a sin t) for t in [0, 360) degrees.
- Coupler of length b connects A to B; rocker of length c connects O4 to B.
- branch = +1 or -1 selects which of the two circle intersections B takes (assembly mode):
  B lies to the left (+1) or right (-1) of the direction A -> O4.
- The pen point P is fixed on the coupler: P = A + u*e + v*n, where e is the unit vector
  from A to B and n is e rotated +90 degrees.
- As the crank turns, P traces a closed curve.

Typical parameter ranges: {", ".join(f"{k} in [{lo}, {hi}]" for k, (lo, hi) in RANGES.items())}, branch in {{-1, +1}}.

A design is FEASIBLE only if all rules hold:
1. Full rotation: the crank must turn a full 360 degrees without the linkage locking
   (Grashof: shortest + longest < sum of the other two, and the crank or ground is the shortest bar).
2. Transmission angle (angle at B between coupler and rocker) stays within [{MU_MIN:.0f}, {MU_MAX:.0f}] degrees.
   How to check it yourself: for a fully rotating crank the angle is smallest when the crank
   points at O4 and largest when it points away, so
     cos(mu_min) = (b^2 + c^2 - (d - a)^2) / (2*b*c)
     cos(mu_max) = (b^2 + c^2 - (d + a)^2) / (2*b*c)
   Both must lie in [{MU_MIN:.0f}, {MU_MAX:.0f}] degrees, i.e. both cosines in
   [{math.cos(math.radians(MU_MAX)):.3f}, {math.cos(math.radians(MU_MIN)):.3f}].
3. All joints and the pen path stay inside the box x in [{BOX_X[0]:.0f}, {BOX_X[1]:.0f}], y in [{BOX_Y[0]:.0f}, {BOX_Y[1]:.0f}].
4. Every bar (d, a, b, c) is at least {MIN_BAR:.0f} mm long.
5. The pen curve passes close to every target point: mean distance from the targets to the
   curve must be below {100*FEASIBLE_ERR:.0f}% of the target cloud's bounding-box diagonal.

Think briefly, then answer with ONE JSON object in a ```json block, exactly in this form:
```json
{{"design": {{"d": 0, "a": 0, "b": 0, "c": 0, "u": 0, "v": 0, "branch": 1}}}}
```"""


def brief_text(brief: dict) -> str:
    pts = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in brief["targets"])
    return (f"Design brief {brief['id']}: the pen point must trace a closed curve passing near "
            f"these {len(brief['targets'])} target points (in order around the curve):\n{pts}")


def first_message(brief: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": brief_text(brief) + "\n\nPropose a design."}]


def _fmt_design(d: dict | None) -> str:
    if d is None:
        return "(no valid JSON design)"
    return json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()})


def feedback_binary(rep: dict | None) -> str:
    if rep is None:
        return "Result: INVALID (could not parse a design)."
    return "Result: PASSED (feasible)." if rep["feasible"] else "Result: FAILED."


def feedback_measured(rep: dict | None) -> str:
    if rep is None:
        return "Result: INVALID - no parseable JSON design; answer with the exact JSON format."
    lines = ["Result: " + ("PASSED (feasible)." if rep["feasible"] else "FAILED.")]
    r = rep["rules"]
    g = rep["grashof"]
    if rep["assembles_fraction"] == 0:
        lines.append(f"- the linkage cannot be assembled at ANY crank angle, so it draws no curve "
                     f"(B cannot reach both A and O4: coupler b and rocker c are too short or too long "
                     f"for the distance between A and O4). Grashof: {g['kind']}; "
                     f"shortest+longest={g['s_plus_l']:.1f} vs sum of others={g['p_plus_q']:.1f}.")
        if not r["min_bar_length"]:
            lines.append(f"- min bar length: FAIL (too short: {rep['short_bars']})")
        return "\n".join(lines)
    if r["full_rotation"]:
        lines.append(f"- full rotation: OK ({g['kind']})")
    else:
        locks = ", ".join(f"{a:.0f}-{b:.0f}" for a, b in rep["lock_ranges_deg"][:4]) or "none found"
        lines.append(f"- full rotation: FAIL ({g['kind']}; shortest+longest={g['s_plus_l']:.1f} vs "
                     f"sum of others={g['p_plus_q']:.1f}; shortest bar is the {g['shortest']}; "
                     f"assembles at {100*rep['assembles_fraction']:.0f}% of crank angles; "
                     f"locked crank-angle ranges (deg): {locks})")
    mu_lo, mu_hi = rep["mu_min_deg"], rep["mu_max_deg"]
    lines.append(f"- transmission angle: {'OK' if r['transmission_angle'] else 'FAIL'} "
                 f"(range {mu_lo:.1f} to {mu_hi:.1f} deg; allowed {MU_MIN:.0f} to {MU_MAX:.0f})")
    if not r["transmission_angle"] and r["full_rotation"]:
        des = rep["design"]
        # facts only (where the extremes happen), no advice on what to change
        lines.append(f"  smallest angle ({mu_lo:.1f}) is with the crank pointing at O4 (distance "
                     f"A-O4 = |d - a| = {abs(des['d'] - des['a']):.1f}); largest ({mu_hi:.1f}) with "
                     f"it pointing away (d + a = {des['d'] + des['a']:.1f})")
    x0, y0, x1, y1 = rep["bbox"]
    lines.append(f"- inside box: {'OK' if r['in_box'] else 'FAIL'} "
                 f"(everything spans x {x0:.1f}..{x1:.1f}, y {y0:.1f}..{y1:.1f})")
    if not r["min_bar_length"]:
        lines.append(f"- min bar length: FAIL (too short: {rep['short_bars']})")
    if "per_target_error_mm" in rep:
        per = ", ".join(f"{e:.1f}" for e in rep["per_target_error_mm"])
        lines.append(f"- path error: mean {rep['mean_error_mm']:.1f} mm = "
                     f"{100*rep['error_norm']:.1f}% of target size (need < {100*FEASIBLE_ERR:.0f}%); "
                     f"distance from each target to the curve (mm, same order as targets): [{per}]")
        if rep.get("path_bbox"):
            px0, py0, px1, py1 = rep["path_bbox"]
            lines.append(f"- pen curve spans x {px0:.1f}..{px1:.1f}, y {py0:.1f}..{py1:.1f}; "
                         f"centroid ({rep['path_centroid'][0]:.1f}, {rep['path_centroid'][1]:.1f})")
            if rep.get("target_bbox"):
                tx0, ty0, tx1, ty1 = rep["target_bbox"]
                tcx, tcy = rep["target_centroid"]
                pcx, pcy = rep["path_centroid"]
                tw, th, pw, ph = tx1 - tx0, ty1 - ty0, px1 - px0, py1 - py0
                lines.append(f"- targets span x {tx0:.1f}..{tx1:.1f}, y {ty0:.1f}..{ty1:.1f}; "
                             f"centroid ({tcx:.1f}, {tcy:.1f})")
                gap = (f"- target centroid minus curve centroid: ({tcx - pcx:+.1f}, {tcy - pcy:+.1f}) mm; "
                       f"size (width x height): curve {pw:.1f} x {ph:.1f} mm, targets {tw:.1f} x {th:.1f} mm")
                if pw > 1e-6 and ph > 1e-6:
                    gap += f" (targets/curve: {tw / pw:.2f} in width, {th / ph:.2f} in height)"
                lines.append(gap)
    return "\n".join(lines)


def feedback_score(rep: dict | None) -> str:
    """Ablation 'score only': pass/fail plus exactly one number, the path error. No rule names,
    no rule values, no geometry. Unreadable answers get the same text as binary."""
    if rep is None:
        return feedback_binary(rep)
    head = "Result: PASSED (feasible)." if rep["feasible"] else "Result: FAILED."
    return f"{head} Path error {100*rep['error_norm']:.1f}% of target size (need < {100*FEASIBLE_ERR:.0f}%)."


_GEOMETRY_LINES = ("- pen curve spans", "- targets span", "- target centroid minus curve centroid")


def feedback_nogeo(rep: dict | None) -> str:
    """Ablation 'measured, no geometry': the measured text without the lines that say where the
    curve is relative to the targets (position, size, ratios), and with the box span shown
    only when the box rule fails. Built from feedback_measured so everything else is identical."""
    lines = []
    for line in feedback_measured(rep).split("\n"):
        if line.startswith(_GEOMETRY_LINES):
            continue
        if line.startswith("- inside box: OK"):
            line = "- inside box: OK"
        lines.append(line)
    return "\n".join(lines)


FEEDBACK = {"binary": feedback_binary, "measured": feedback_measured,
            "score": feedback_score, "nogeo": feedback_nogeo}


def loop_message(brief: dict, history: list[tuple[dict | None, dict | None]],
                 feedback: str, budget_left: int, first_index: int = 1) -> list[dict]:
    """OPRO-style stateless prompt: brief + the last k attempts with their feedback.
    `first_index` is the real attempt number of history[0], so attempts keep their true
    numbers (e.g. 10-14) when only the most recent ones are shown."""
    fb = FEEDBACK[feedback]
    header = "Your previous attempts (oldest first):"
    if first_index > 1:
        header = (f"Your most recent attempts (oldest first; attempts 1-{first_index - 1} "
                  f"are not shown):")
    parts = [brief_text(brief), "", header]
    for i, (design, rep) in enumerate(history, first_index):
        parts.append(f"Attempt {i}: {_fmt_design(design)}\n{fb(rep)}")
    parts.append("")
    parts.append(f"You have {budget_left} attempt(s) left. Propose an improved design.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]
