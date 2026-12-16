"""Run conditions x briefs x seeds and write traces.

Examples:
  python -m src.run --cond random_sweep,pso --split dev --seeds 0,1,2
  python -m src.run --cond one_shot --split dev --n 5 --seed 0          # smoke test
  python -m src.run --cond all --split heldout --seeds 0,1,2            # the final run
  python -m src.run --cond pso --split heldout --budget 2000 --tag ceiling

Output: traces/<split>_<cond>_s<seed>_B<budget>[_<tag>].jsonl  (llm_call / eval / summary rows)
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .briefs import load
from .conditions import CONDITIONS, USES_LLM, run_one

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "traces"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="all", help="comma list or 'all'")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--seeds", default=None, help="comma list, e.g. 0,1,2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=None, help="only the first n briefs")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4, help="parallel briefs (LLM conditions)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--yes-heldout", action="store_true",
                    help="required to touch the frozen held-out split (guard against peeking)")
    a = ap.parse_args()

    if a.split == "heldout" and not a.yes_heldout:
        raise SystemExit("Refusing to run on the held-out split without --yes-heldout "
                         "(it must stay untouched until prompts are frozen).")

    conds = list(CONDITIONS) if a.cond == "all" else a.cond.split(",")
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else [a.seed]
    briefs = load(a.split)[: a.n] if a.n else load(a.split)

    llm = None
    if any(c in USES_LLM for c in conds):
        from .llm import LLM
        llm = LLM(model=a.model, temperature=a.temperature)
        print(f"LLM: provider={llm.provider} model={llm.model} T={llm.temperature}")

    TRACES.mkdir(exist_ok=True)
    for cond in conds:
        for seed in seeds:
            tag = f"_{a.tag}" if a.tag else ""
            out = TRACES / f"{a.split}_{cond}_s{seed}_B{a.budget}{tag}.jsonl"
            workers = a.workers if cond in USES_LLM else 1
            with ThreadPoolExecutor(workers) as ex:
                recs = list(ex.map(lambda b: run_one(cond, b, llm, seed, a.budget), briefs))
            with out.open("w") as f:
                for rec in recs:
                    for row in rec.rows:
                        f.write(json.dumps(row) + "\n")
                    f.write(json.dumps(rec.summary()) + "\n")
            sums = [r.summary() for r in recs]
            feas = sum(s["feasible"] for s in sums)
            cost = sum(s["cost_usd"] for s in sums)
            toks = sum(s["prompt_tokens"] + s["completion_tokens"] for s in sums)
            print(f"{cond:14s} seed {seed}: feasible {feas}/{len(sums)}  "
                  f"tokens {toks:,}  cost ${cost:.3f}  -> {out.name}")


if __name__ == "__main__":
    main()
