"""The five compared conditions. Each gets the same budget of B attempts per brief;
one attempt = one proposed design = at most one checker evaluation (an unparseable LLM
answer still uses up its attempt).

  one_shot        1 LLM call                         (reference, budget 1)
  best_of_n       B independent LLM calls, keep best
  random_sweep    B uniform random designs, no LLM
  pso             particle-swarm optimiser, exactly B evaluations, no LLM
  loop            B rounds, LLM sees its last k attempts + feedback ("binary" | "measured")
"""

from __future__ import annotations

import json
import re
import time

import numpy as np

from .briefs import RANGES
from .checker import Design, check, path_of
from . import prompts

PARAMS = ("d", "a", "b", "c", "u", "v")


# ---------- scoring ----------

def score(rep: dict | None) -> float:
    """Lower is better. Rule-satisfying designs score their normalised error (0..1);
    rule-breaking designs score 1 + 0.25 per broken rule; invalid answers score 3."""
    if rep is None:
        return 3.0
    broken = sum(not v for v in rep["rules"].values())
    return rep["error_norm"] if broken == 0 else 1.0 + 0.25 * broken + rep["error_norm"] * 0.01


def evaluate(design: dict | None, brief: dict) -> dict | None:
    if design is None:
        return None
    try:
        rep = check(design, brief["targets"])
    except (ValueError, TypeError):
        return None
    T = np.asarray(brief["targets"], dtype=float)
    rep["target_bbox"] = [float(T[:, 0].min()), float(T[:, 1].min()),
                          float(T[:, 0].max()), float(T[:, 1].max())]
    rep["target_centroid"] = [float(T[:, 0].mean()), float(T[:, 1].mean())]
    P = path_of(design)
    P = P[~np.isnan(P).any(1)]
    if len(P):
        rep["path_bbox"] = [float(P[:, 0].min()), float(P[:, 1].min()),
                            float(P[:, 0].max()), float(P[:, 1].max())]
        rep["path_centroid"] = [float(P[:, 0].mean()), float(P[:, 1].mean())]
    return rep


# ---------- parsing LLM answers ----------

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def parse_design(text: str) -> dict | None:
    cands = _JSON_BLOCK.findall(text) or re.findall(r"\{[^{}]*\{[^{}]*\}[^{}]*\}|\{[^{}]*\}", text, re.S)
    for c in reversed(cands):
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        d = obj.get("design", obj) if isinstance(obj, dict) else None
        if isinstance(d, dict) and all(k in d for k in PARAMS):
            try:
                Design.from_dict(d)
                out = {k: float(d[k]) for k in PARAMS}
                out["branch"] = int(d.get("branch", 1))
                return out
            except (ValueError, TypeError):
                continue
    return None


# ---------- logging helper ----------

class Recorder:
    """Collects the trace of one (brief, condition, seed) run."""

    def __init__(self, brief: dict, condition: str, seed: int, budget: int):
        self.brief, self.condition, self.seed, self.budget = brief, condition, seed, budget
        self.rows: list[dict] = []
        self.attempts = 0
        self.t0 = time.time()

    def llm(self, messages, res):
        self.rows.append({"event": "llm_call", "brief_id": self.brief["id"],
                          "condition": self.condition, "seed": self.seed,
                          "prompt": messages[-1]["content"], "response": res.text,
                          "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                          "cost_usd": res.cost_usd, "latency_s": res.latency_s, "cached": res.cached,
                          "model": res.model, "cache_key": res.key})

    def eval(self, design: dict | None, rep: dict | None):
        self.attempts += 1
        assert self.attempts <= self.budget, "budget exceeded"
        self.rows.append({"event": "eval", "brief_id": self.brief["id"],
                          "condition": self.condition, "seed": self.seed,
                          "attempt": self.attempts, "design": design, "report": rep or {},
                          "score": score(rep), "feasible": bool(rep and rep["feasible"])})

    def summary(self) -> dict:
        evals = [r for r in self.rows if r["event"] == "eval"]
        calls = [r for r in self.rows if r["event"] == "llm_call"]
        best = min(evals, key=lambda r: r["score"]) if evals else None
        first = next((r["attempt"] for r in evals if r["feasible"]), None)
        return {"event": "summary", "brief_id": self.brief["id"], "tier": self.brief["tier"],
                "condition": self.condition, "seed": self.seed, "budget": self.budget,
                "attempts": len(evals), "invalid": sum(r["design"] is None for r in evals),
                "feasible": first is not None, "first_feasible_attempt": first,
                "best_score": best["score"] if best else None,
                "best_error_norm": (best["report"].get("error_norm") if best else None),
                "best_design": best["design"] if best else None,
                "llm_calls": len(calls),
                "prompt_tokens": sum(r["prompt_tokens"] for r in calls),
                "completion_tokens": sum(r["completion_tokens"] for r in calls),
                "cost_usd": sum(r["cost_usd"] for r in calls),
                "wall_s": time.time() - self.t0}


# ---------- conditions ----------

def one_shot(brief, llm, seed, budget, rec: Recorder):
    msgs = prompts.first_message(brief)
    res = llm.chat(msgs, sample=f"oneshot-s{seed}")
    rec.llm(msgs, res)
    d = parse_design(res.text)
    rec.eval(d, evaluate(d, brief))


def best_of_n(brief, llm, seed, budget, rec: Recorder):
    msgs = prompts.first_message(brief)
    for i in range(budget):
        # sample 0 of best-of-N shares the cache key with one-shot -> same first answer
        res = llm.chat(msgs, sample=f"oneshot-s{seed}" if i == 0 else f"bon-s{seed}-{i}")
        rec.llm(msgs, res)
        d = parse_design(res.text)
        rec.eval(d, evaluate(d, brief))


def _random_design(rng) -> dict:
    d = {k: float(np.round(rng.uniform(*RANGES[k]), 1)) for k in PARAMS}
    d["branch"] = int(rng.choice([-1, 1]))
    return d


def random_sweep(brief, llm, seed, budget, rec: Recorder):
    rng = np.random.default_rng(10_000 + seed)
    for _ in range(budget):
        d = _random_design(rng)
        rec.eval(d, evaluate(d, brief))


def pso(brief, llm, seed, budget, rec: Recorder, swarm: int | None = None):
    """Standard global-best PSO (constriction coefficients, Clerc & Kennedy 2002) over the
    6 continuous parameters + a continuous branch variable (sign -> +-1).
    Stops after exactly `budget` evaluations."""
    rng = np.random.default_rng(20_000 + seed)
    lo = np.array([RANGES[k][0] for k in PARAMS] + [-1.0])
    hi = np.array([RANGES[k][1] for k in PARAMS] + [1.0])
    n = swarm or max(4, min(20, budget // 4))
    x = rng.uniform(lo, hi, size=(n, len(lo)))
    v = rng.uniform(-(hi - lo), hi - lo, size=x.shape) * 0.1
    pbest, pbest_f = x.copy(), np.full(n, np.inf)
    g, gf = x[0].copy(), np.inf
    w, c1, c2 = 0.7298, 1.49618, 1.49618

    def to_design(z):
        d = {k: float(np.round(z[i], 2)) for i, k in enumerate(PARAMS)}
        d["branch"] = 1 if z[-1] >= 0 else -1
        return d

    used = 0
    while used < budget:
        for i in range(n):
            if used >= budget:
                break
            d = to_design(x[i])
            rep = evaluate(d, brief)
            rec.eval(d, rep)
            used += 1
            f = score(rep)
            if f < pbest_f[i]:
                pbest_f[i], pbest[i] = f, x[i].copy()
            if f < gf:
                gf, g = f, x[i].copy()
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (g - x)
        x = np.clip(x + v, lo, hi)


def _design_key(d: dict) -> tuple:
    return tuple(round(float(d[k]), 2) for k in PARAMS) + (int(d["branch"]),)


def loop(brief, llm, seed, budget, rec: Recorder, feedback: str = "measured", k: int = 5):
    history: list[tuple[dict | None, dict | None]] = []
    seen: dict[tuple, int] = {}      # design -> attempt number where it was first tried
    for i in range(budget):
        if i == 0:
            msgs = prompts.first_message(brief)
            sample = f"oneshot-s{seed}"     # first attempt == the one-shot answer
        else:
            window = history[-k:]
            msgs = prompts.loop_message(brief, window, feedback, budget - i,
                                        first_index=len(history) - len(window) + 1)
            sample = f"loop-{feedback}-s{seed}-{i}"
        res = llm.chat(msgs, sample=sample)
        rec.llm(msgs, res)
        d = parse_design(res.text)
        rep = evaluate(d, brief)
        if rep is not None:
            # a resubmitted design still uses up its attempt (budget stays fair). We only
            # record it for analysis; neither loop is told
            key = _design_key(d)
            if key in seen:
                rep["repeat_of"] = seen[key]
            else:
                seen[key] = i + 1
        rec.eval(d, rep)
        history.append((d, rep))


CONDITIONS = {
    "one_shot": (one_shot, {}),
    "best_of_n": (best_of_n, {}),
    "random_sweep": (random_sweep, {}),
    "pso": (pso, {}),
    "loop_binary": (loop, {"feedback": "binary"}),
    "loop_measured": (loop, {"feedback": "measured"}),
    # ablations (added after the main results, specified before any run)
    "loop_score": (loop, {"feedback": "score"}),
    "loop_nogeo": (loop, {"feedback": "nogeo"}),
}
USES_LLM = {"one_shot", "best_of_n", "loop_binary", "loop_measured", "loop_score", "loop_nogeo"}


def run_one(cond: str, brief: dict, llm, seed: int, budget: int) -> Recorder:
    fn, kw = CONDITIONS[cond]
    b = 1 if cond == "one_shot" else budget
    rec = Recorder(brief, cond, seed, b)
    fn(brief, llm, seed, b, rec, **kw)
    return rec
