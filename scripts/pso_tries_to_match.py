"""How many tries PSO needs to match each AI method at B = 20. Reads saved traces only.

  python scripts/pso_tries_to_match.py
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "traces"
tier = {b["id"]: b["tier"] for b in json.load(open(ROOT / "data/briefs_heldout.json"))["briefs"]}


def first_solve(path):
    """brief -> attempt number of the first feasible design (None if never)."""
    out, seen = {}, set()
    for line in open(path):
        r = json.loads(line)
        if r["event"] == "eval":
            b = r["brief_id"]; seen.add(b)
            if b not in out and (r.get("report") or {}).get("feasible"):
                out[b] = r["attempt"]
    return {b: out.get(b) for b in seen}


pso = [first_solve(T / f"heldout_pso_s{s}_B2000_ceiling.jsonl") for s in (0, 1, 2)]
briefs = sorted(pso[0])


def rate(k, which=None):
    vals = [fs[b] is not None and fs[b] <= k for fs in pso for b in briefs if which in (None, tier[b])]
    return sum(vals) / len(vals)


ks = [20, 50, 100, 150, 200, 300, 500, 1000, 2000]
print("PSO solved rate after k tries (40 test puzzles x 3 seeds):")
print("k      " + "".join(f"{k:>7}" for k in ks))
for name, w in [("all", None), ("easy", "easy"), ("hard", "hard")]:
    print(f"{name:7s}" + "".join(f"{rate(k, w):>7.0%}" for k in ks))

ai = {}
for tag, model in [("", "DeepSeek"), ("_qwen", "Qwen")]:
    for c in ["loop_measured", "best_of_n", "loop_binary"]:
        fs = [first_solve(T / f"heldout_{c}_s{s}_B20{tag}.jsonl") for s in (0, 1, 2)]
        ai[(model, c)] = sum(f[b] is not None for f in fs for b in f) / sum(len(f) for f in fs)
print("\nTries PSO needs to match each AI method's solved rate at 20 tries:")
for (model, c), r in ai.items():
    k = next((k for k in range(1, 2001) if rate(k) >= r), None)
    print(f"  {model:8s} {c:14s} {r:5.1%} at 20 tries  ->  PSO needs {k if r > 0 else '-'} tries")
