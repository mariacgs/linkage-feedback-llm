"""Tests for parsing, budget matching and prompt fairness."""

import os

import pytest

from src import prompts
from src.briefs import load
from src.conditions import CONDITIONS, parse_design, run_one, score, evaluate


def test_parse_design_variants():
    good = '```json\n{"design": {"d": 80, "a": 20, "b": 70, "c": 50, "u": 30, "v": 10, "branch": -1}}\n```'
    assert parse_design(good) == {"d": 80.0, "a": 20.0, "b": 70.0, "c": 50.0,
                                  "u": 30.0, "v": 10.0, "branch": -1}
    bare = 'Sure: {"d": 80, "a": 20, "b": 70, "c": 50, "u": 30, "v": 10}'
    assert parse_design(bare)["branch"] == 1
    assert parse_design("no json here") is None
    assert parse_design('{"design": {"d": 80}}') is None
    assert parse_design('{"design": {"d": 80, "a": 20, "b": 70, "c": 50, "u": 30, "v": 10, "branch": 3}}') is None


def test_score_orders_feasible_first():
    brief = load("dev")[0]
    gt = evaluate(brief["ground_truth"], brief)
    assert score(gt) < 1.0
    bad = evaluate({"d": 100, "a": 40, "b": 50, "c": 20, "u": 0, "v": 0, "branch": 1}, brief)
    assert score(bad) > 1.0
    assert score(None) == 3.0


@pytest.fixture
def fake_llm(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    import src.llm as llm_mod
    monkeypatch.setattr(llm_mod, "CACHE", tmp_path / "cache.jsonl")
    return llm_mod.LLM()


@pytest.mark.parametrize("cond", list(CONDITIONS))
def test_every_condition_uses_exact_budget(cond, fake_llm):
    brief = load("dev")[0]
    rec = run_one(cond, brief, fake_llm, seed=0, budget=7)
    s = rec.summary()
    assert s["attempts"] == (1 if cond == "one_shot" else 7)


def test_first_attempt_shared_between_oneshot_bestofn_and_loops(fake_llm):
    brief = load("dev")[0]
    firsts = {}
    for cond in ("one_shot", "best_of_n", "loop_binary", "loop_measured"):
        rec = run_one(cond, brief, fake_llm, seed=0, budget=3)
        firsts[cond] = next(r["design"] for r in rec.rows if r["event"] == "eval")
    assert len({str(v) for v in firsts.values()}) == 1


def test_loop_variants_differ_only_in_feedback():
    brief = load("dev")[0]
    rep = evaluate({"d": 100, "a": 40, "b": 50, "c": 20, "u": 0, "v": 0, "branch": 1}, brief)
    hist = [({"d": 100, "a": 40, "b": 50, "c": 20, "u": 0, "v": 0, "branch": 1}, rep)]
    mb = prompts.loop_message(brief, hist, "binary", 5)
    mm = prompts.loop_message(brief, hist, "measured", 5)
    assert mb[0] == mm[0]  # same system prompt
    assert prompts.feedback_binary(rep) in mb[1]["content"]
    assert prompts.feedback_measured(rep) in mm[1]["content"]
    assert mb[1]["content"].replace(prompts.feedback_binary(rep), "") == \
        mm[1]["content"].replace(prompts.feedback_measured(rep), "")


def test_loop_prompt_keeps_true_attempt_numbers(fake_llm):
    brief = load("dev")[0]
    rec = run_one("loop_measured", brief, fake_llm, seed=0, budget=12)
    last_prompt = [r["prompt"] for r in rec.rows if r["event"] == "llm_call"][-1]
    # round 12 sees attempts 7-11 (k=5), numbered as such
    assert "attempts 1-6 are not shown" in last_prompt
    assert "Attempt 7:" in last_prompt and "Attempt 11:" in last_prompt
    assert "Attempt 1:" not in last_prompt and "Attempt 12:" not in last_prompt


def test_measured_feedback_never_shows_nan_or_inf():
    brief = load("dev")[0]
    never = {"d": 46.9, "a": 10.7, "b": 41.9, "c": 113.7, "u": 32.0, "v": 16.6, "branch": -1}
    rep = evaluate(never, brief)
    assert rep["assembles_fraction"] == 0
    text = prompts.feedback_measured(rep)
    assert "cannot be assembled at ANY crank angle" in text
    assert "nan" not in text and "inf" not in text


def test_bootstrap_ci_brackets_mean():
    import numpy as np
    from src.analyze import bootstrap_ci
    x = np.array([0, 1] * 20, dtype=float)
    lo, hi = bootstrap_ci(x)
    assert lo < 0.5 < hi and 0.3 < lo and hi < 0.7


def test_prompt_never_leaks_ground_truth():
    for b in load("dev") + load("heldout"):
        text = prompts.brief_text(b) + prompts.SYSTEM
        assert "ground_truth" not in text
        gt = b["ground_truth"]
        assert f"\"d\": {gt['d']}" not in text


def test_shared_briefs_and_solved_at_threshold():
    from src.analyze import shared_briefs, solved_at
    sums = [{"condition": "a", "brief_id": "p1"}, {"condition": "a", "brief_id": "p2"},
            {"condition": "b", "brief_id": "p1"}]
    assert shared_briefs(sums) == {"p1"}
    ok_rules = {"full_rotation": True, "transmission_angle": True, "in_box": True, "min_bar_length": True}
    rows = [
        {"event": "eval", "condition": "a", "brief_id": "p1", "seed": 0, "design": {"d": 1},
         "report": {"rules": ok_rules, "error_norm": 0.07}},
        {"event": "eval", "condition": "a", "brief_id": "p2", "seed": 0, "design": {"d": 1},
         "report": {"rules": {**ok_rules, "in_box": False}, "error_norm": 0.01}},
    ]
    assert solved_at(rows, "a", 0.05) == {"p1": 0.0, "p2": 0.0}
    assert solved_at(rows, "a", 0.10) == {"p1": 1.0, "p2": 0.0}   # rule-breaking never counts


def test_system_prompt_formula_matches_checker():
    """The transmission-angle formula we give the AI must agree with the checker."""
    import math
    from src.checker import check
    des = {"d": 70.0, "a": 25.0, "b": 80.0, "c": 85.0, "u": 55.0, "v": 25.0, "branch": 1}
    rep = check(des)
    b, c, d, a = des["b"], des["c"], des["d"], des["a"]
    mu_min = math.degrees(math.acos((b * b + c * c - (d - a) ** 2) / (2 * b * c)))
    mu_max = math.degrees(math.acos((b * b + c * c - (d + a) ** 2) / (2 * b * c)))
    assert abs(mu_min - rep["mu_min_deg"]) < 0.5 and abs(mu_max - rep["mu_max_deg"]) < 0.5
    assert "cos(mu_min) = (b^2 + c^2 - (d - a)^2) / (2*b*c)" in prompts.SYSTEM


def test_measured_feedback_gives_direction_and_angle_tips():
    brief = load("dev")[15]
    des = {"d": 70.0, "a": 25.0, "b": 80.0, "c": 85.0, "u": 55.0, "v": 25.0, "branch": 1}
    rep = evaluate(des, brief)
    assert not rep["rules"]["transmission_angle"]
    text = prompts.feedback_measured(rep)
    assert "smallest angle (31.5) is with the crank pointing at O4" in text
    assert "target centroid minus curve centroid" in text and "targets span" in text
    for advice in ("shorten", "lengthen", "make ", "shift the curve", "should", "try "):
        assert advice not in text            # facts only, no design advice
    assert "nan" not in text and "inf" not in text
    assert prompts.feedback_binary(rep) == "Result: FAILED."   # binary stays bare


def test_repeated_design_is_logged_but_not_told():
    from src.llm import LLMResult
    same = '```json\n{"design": {"d": 80, "a": 20, "b": 70, "c": 60, "u": 30, "v": 10, "branch": 1}}\n```'

    class StubbornLLM:                      # always proposes the same design
        def chat(self, messages, sample="0"):
            return LLMResult(same, 10, 10, 0.0, 0.0, False, "stub", sample)

    brief = load("dev")[0]
    rec = run_one("loop_measured", brief, StubbornLLM(), seed=0, budget=4)
    evals = [r for r in rec.rows if r["event"] == "eval"]
    assert len(evals) == 4                                   # repeats still use attempts
    assert "repeat_of" not in evals[0]["report"]
    assert [e["report"]["repeat_of"] for e in evals[1:]] == [1, 1, 1]
    rec_b = run_one("loop_binary", brief, StubbornLLM(), seed=0, budget=3)
    for r_ in (rec, rec_b):                                  # logged, but neither loop is told
        last = [r["prompt"] for r in r_.rows if r["event"] == "llm_call"][-1]
        assert "identical" not in last


def test_best_valid_error_and_paired_error_test():
    from src.analyze import best_valid_error, paired_error_test
    ok = {"full_rotation": True, "transmission_angle": True, "in_box": True, "min_bar_length": True}
    bad = {**ok, "transmission_angle": False}
    def ev(cond, b, err, rules):
        return {"event": "eval", "condition": cond, "brief_id": b, "seed": 0, "design": {"d": 1},
                "report": {"rules": rules, "error_norm": err}}
    rows = [ev("a", "p1", 0.2, ok), ev("a", "p1", 0.01, bad), ev("a", "p2", 0.3, ok),
            ev("b", "p1", 0.4, ok), ev("b", "p2", 0.02, bad)]
    e = best_valid_error(rows, "a")
    assert e == {"p1": 0.2, "p2": 0.3}                       # rule-breakers ignored
    assert best_valid_error(rows, "b")["p2"] == 1.0          # no legal design -> 1.0
    t = paired_error_test(rows, "a", "b")
    assert t["a_closer"] == 2 and t["b_closer"] == 0 and t["mean_diff"] < 0


def test_repeat_rate_counts_resubmissions_per_puzzle():
    from src.analyze import repeat_rate
    d1, d2 = {"d": 80.0, "a": 20.0}, {"d": 81.0, "a": 20.0}
    rows = [{"event": "eval", "condition": "x", "brief_id": b, "seed": 0, "design": d}
            for b, d in [("p1", d1), ("p1", d1), ("p1", d2), ("p2", d1), ("p2", None)]]
    assert repeat_rate(rows, "x") == 1 / 5     # only the 2nd p1 attempt is a repeat


# ---------- ablations: score-only and measured-without-geometry (added after the main results) ----------

def test_d33_all_loop_variants_differ_only_in_feedback():
    brief = load("dev")[0]
    des = {"d": 100, "a": 40, "b": 50, "c": 20, "u": 0, "v": 0, "branch": 1}
    rep = evaluate(des, brief)
    hist = [(des, rep)]
    base = prompts.loop_message(brief, hist, "binary", 5)
    stripped = base[1]["content"].replace(prompts.feedback_binary(rep), "")
    for fb in ("measured", "score", "nogeo"):
        m = prompts.loop_message(brief, hist, fb, 5)
        assert m[0] == base[0]  # same system prompt
        text = prompts.FEEDBACK[fb](rep)
        assert text in m[1]["content"]
        assert m[1]["content"].replace(text, "") == stripped


def test_d33_score_feedback_is_pass_fail_plus_one_number():
    brief = load("dev")[15]
    rep = evaluate({"d": 70.0, "a": 25.0, "b": 80.0, "c": 85.0, "u": 55.0, "v": 25.0, "branch": 1}, brief)
    text = prompts.feedback_score(rep)
    assert text == f"Result: FAILED. Path error {100 * rep['error_norm']:.1f}% of target size (need < 5%)."
    assert "\n" not in text and "angle" not in text and "box" not in text   # no rules, no geometry
    gt = evaluate(brief["ground_truth"], brief)
    assert prompts.feedback_score(gt).startswith("Result: PASSED (feasible). Path error ")
    assert prompts.feedback_score(None) == prompts.feedback_binary(None)


def test_d33_nogeo_is_measured_without_geometry():
    brief = load("dev")[15]
    rep = evaluate({"d": 70.0, "a": 25.0, "b": 80.0, "c": 85.0, "u": 55.0, "v": 25.0, "branch": 1}, brief)
    full, nogeo = prompts.feedback_measured(rep), prompts.feedback_nogeo(rep)
    for gone in ("pen curve spans", "targets span", "centroid", "targets/curve"):
        assert gone in full and gone not in nogeo
    assert "smallest angle (31.5) is with the crank pointing at O4" in nogeo   # rule detail kept
    assert "distance from each target to the curve" in nogeo                  # per-target kept
    assert rep["rules"]["in_box"] and "- inside box: OK" in nogeo.split("\n")  # span hidden on OK
    # every remaining line is a line of the measured text, except the shortened box line
    assert all(l in full.split("\n") or l == "- inside box: OK" for l in nogeo.split("\n"))
    assert prompts.feedback_nogeo(None) == prompts.feedback_measured(None)


def test_d33_nogeo_shows_box_span_when_box_fails():
    brief = load("dev")[0]
    rep = evaluate({"d": 140, "a": 30, "b": 140, "c": 140, "u": 120, "v": 80, "branch": 1}, brief)
    if rep["rules"]["in_box"]:
        pytest.skip("design happens to fit in the box")
    line = next(l for l in prompts.feedback_nogeo(rep).split("\n") if l.startswith("- inside box"))
    assert line.startswith("- inside box: FAIL (everything spans x ")
