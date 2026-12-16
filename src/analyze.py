"""Turn traces into the results table and the main figure.

  python -m src.analyze --split dev
  python -m src.analyze --split heldout

Outputs: results/<split>_table.md, figures/<split>_anytime.png (fraction of briefs solved
vs number of attempts used - the main poster figure), and a budget audit.
"""

from __future__ import annotations

import argparse
import math
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRACES, RESULTS, FIGS = ROOT / "traces", ROOT / "results", ROOT / "figures"
ORDER = ["one_shot", "random_sweep", "pso", "best_of_n", "loop_binary", "loop_measured"]


def load_rows(split: str, budget: int, tag: str = ""):
    rows = []
    suffix = f"_B{budget}{'_' + tag if tag else ''}.jsonl"
    for p in sorted(TRACES.glob(f"{split}_*_s*{suffix}")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def budget_audit(rows, budget):
    n_eval = defaultdict(int)
    for r in rows:
        if r["event"] == "eval":
            n_eval[(r["condition"], r["brief_id"], r["seed"])] += 1
    problems = [(k, v) for k, v in n_eval.items()
                if v != (1 if k[0] == "one_shot" else budget)]
    return problems


def anytime(rows, budget):
    """solved[cond][seed] = array over k of fraction of briefs with a feasible design by attempt k."""
    first = defaultdict(dict)
    briefs = set()
    for r in rows:
        if r["event"] == "summary":
            briefs.add(r["brief_id"])
            first[(r["condition"], r["seed"])][r["brief_id"]] = r["first_feasible_attempt"]
    out = defaultdict(dict)
    for (cond, seed), d in first.items():
        ks = np.arange(1, budget + 1)
        out[cond][seed] = np.array([np.mean([(f is not None and f <= k) for f in d.values()])
                                    for k in ks])
    return out, len(briefs)


def bootstrap_ci(values, n_boot: int = 10_000, level: float = 0.95, seed: int = 0):
    """Percentile bootstrap CI for the mean, resampling *puzzles* (the main source of
    variation). `values` = one number per puzzle (e.g. its feasible rate averaged over seeds)."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def per_brief_rate(sums, cond):
    """Feasible rate per puzzle, averaged over seeds."""
    acc = defaultdict(list)
    for s in sums:
        if s["condition"] == cond:
            acc[s["brief_id"]].append(float(s["feasible"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def paired_test(sums, a, b):
    """Per-brief feasible rate (averaged over seeds) for conditions a vs b:
    mean difference, its bootstrap 95% CI, and a Wilcoxon signed-rank p-value."""
    from scipy.stats import wilcoxon
    pa, pb = per_brief_rate(sums, a), per_brief_rate(sums, b)
    keys = sorted(set(pa) & set(pb))
    if not keys:
        return None
    x, y = np.array([pa[k] for k in keys]), np.array([pb[k] for k in keys])
    diff = x - y
    lo, hi = bootstrap_ci(diff)
    if np.allclose(diff, 0):
        return {"n": len(keys), "mean_diff": 0.0, "ci": (lo, hi), "p": 1.0}
    return {"n": len(keys), "mean_diff": float(diff.mean()), "ci": (lo, hi),
            "p": float(wilcoxon(x, y).pvalue)}


def best_valid_error(rows, cond) -> dict:
    """Per puzzle: the lowest path error among designs that follow ALL rules, capped at 1.0
    (1.0 = no rule-following design at all), averaged over seeds. A continuous score, so it
    can separate methods even when few or none solve a puzzle."""
    best = {}
    for r in rows:
        if r["event"] == "eval" and r["condition"] == cond:
            k = (r["brief_id"], r["seed"])
            best.setdefault(k, 1.0)
            rep = r["report"]
            if r["design"] is not None and rep and all(rep["rules"].values()):
                best[k] = min(best[k], min(float(rep["error_norm"]), 1.0))
    per = defaultdict(list)
    for (b, _), e in best.items():
        per[b].append(e)
    return {b: float(np.mean(v)) for b, v in per.items()}


def paired_error_test(rows, a, b):
    """Per-puzzle best valid error, a vs b: mean difference (negative = a got closer), its
    bootstrap 95% CI, on how many puzzles a got closer, and a Wilcoxon signed-rank p-value."""
    from scipy.stats import wilcoxon
    ea, eb = best_valid_error(rows, a), best_valid_error(rows, b)
    keys = sorted(set(ea) & set(eb))
    if not keys:
        return None
    x, y = np.array([ea[k] for k in keys]), np.array([eb[k] for k in keys])
    diff = x - y
    lo, hi = bootstrap_ci(diff)
    p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(x, y).pvalue)
    return {"n": len(keys), "mean_diff": float(diff.mean()), "ci": (lo, hi),
            "a_closer": int((diff < 0).sum()), "b_closer": int((diff > 0).sum()), "p": p}


def safe_mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return math.fsum(xs) / len(xs) if xs else float("nan")  # exact sum: result does not depend on order


def fmt(x: float, spec: str = ".2f", pct: bool = False) -> str:
    """Format a number; show an en dash instead of 'nan' when there is no data."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return (f"{100 * x:{spec}}%" if pct else f"{x:{spec}}")


def solved_at(rows, cond, threshold: float) -> dict:
    """Per puzzle: share of seeds in which some attempt followed all rules AND had
    error_norm < threshold. Lets us check the result at a looser line (e.g. 10%)
    without any new AI runs."""
    hit = defaultdict(bool)
    keys = set()
    for r in rows:
        if r["event"] == "eval" and r["condition"] == cond:
            k = (r["brief_id"], r["seed"])
            keys.add(k)
            rep = r["report"]
            if r["design"] is not None and rep and all(rep["rules"].values()) \
                    and rep["error_norm"] < threshold:
                hit[k] = True
    per = defaultdict(list)
    for b, sd in keys:
        per[b].append(float(hit[(b, sd)]))
    return {b: float(np.mean(v)) for b, v in per.items()}


def shared_briefs(sums) -> set:
    """Puzzles that EVERY condition played, so all rows compare like with like."""
    sets = defaultdict(set)
    for s in sums:
        sets[s["condition"]].add(s["brief_id"])
    return set.intersection(*sets.values()) if sets else set()


def repeat_rate(rows, cond) -> float:
    """Share of attempts that resubmit a design already tried on the same puzzle and seed
    (wasted tries). Computed from the designs, so it works on old traces too."""
    seen, n, rep = set(), 0, 0
    for r in rows:
        if r["event"] == "eval" and r["condition"] == cond:
            n += 1
            if r["design"] is None:
                continue
            key = (r["brief_id"], r["seed"], tuple(sorted((k, round(float(v), 2))
                                                          for k, v in r["design"].items())))
            rep += key in seen
            seen.add(key)
    return rep / n if n else float("nan")


def rule_break_rate(rows, cond):
    """Share of all proposed designs that break >=1 rule, and share that are unreadable."""
    ev = [r for r in rows if r["event"] == "eval" and r["condition"] == cond]
    if not ev:
        return float("nan"), float("nan")
    invalid = sum(r["design"] is None for r in ev)
    broken = sum(r["design"] is not None and not all(r["report"]["rules"].values()) for r in ev)
    return broken / len(ev), invalid / len(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rows = load_rows(a.split, a.budget, a.tag)
    if not rows:
        raise SystemExit("no traces found")
    sums = [r for r in rows if r["event"] == "summary"]
    all_briefs = {s["brief_id"] for s in sums}
    keep = shared_briefs(sums)
    dropped = sorted(all_briefs - keep)
    if dropped:
        print(f"note: using only the {len(keep)} puzzles every condition played; "
              f"left out {len(dropped)} played by only some conditions")
    rows = [r for r in rows if r.get("brief_id") in keep]
    sums = [r for r in rows if r["event"] == "summary"]

    problems = budget_audit(rows, a.budget)
    audit = "OK - every run used exactly its budget" if not problems else f"PROBLEMS: {problems[:5]}"
    print("budget audit:", audit)

    by = defaultdict(list)
    for s in sums:
        by[s["condition"]].append(s)
    conds = [c for c in ORDER if c in by] + [c for c in by if c not in ORDER]

    n_briefs = len({s["brief_id"] for s in sums})
    n_tier = {t: len({s["brief_id"] for s in sums if s["tier"] == t}) for t in ("easy", "hard")}
    lines = [f"# Results: {a.split}, budget B={a.budget}, {n_briefs} puzzles "
             f"({n_tier['easy']} easy, {n_tier['hard']} hard)", "",
             f"Budget audit: {audit}", ""]
    if dropped:
        lines += [f"Only puzzles played by every condition are used; left out: {', '.join(dropped)}.", ""]
    lines += ["Solved @5% = share of puzzles solved (all rules + path error < 5%; averaged over seeds), "
              "with a 95% CI (bootstrap over puzzles, 10,000 resamples). "
              "Solved @10% = same with a looser 10% error line (robustness check). "
              "Seed spread = sd of the @5% rate across seeds. "
              "Repeated designs = share of attempts identical to an earlier one on the same puzzle. "
              "Median best error = median over puzzles of the best error among rule-following "
              "designs (1.0 = no rule-following design). – = no data.", "",
              "| condition | solved @5% [95% CI] | solved @10% | seed spread (sd) | easy | hard | "
              "designs breaking a rule | unreadable answers | repeated designs | median best error | "
              "mean attempts to 1st solve | tokens / puzzle | $ / puzzle | $ / solved |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        ss = by[c]
        seeds = sorted({s["seed"] for s in ss})
        per_seed = [safe_mean([float(s["feasible"]) for s in ss if s["seed"] == sd]) for sd in seeds]
        rates = list(per_brief_rate(sums, c).values())
        lo, hi = bootstrap_ci(rates)
        r10 = safe_mean(list(solved_at(rows, c, 0.10).values()))
        tier = {t: safe_mean([float(s["feasible"]) for s in ss if s["tier"] == t]) for t in ("easy", "hard")}
        errs = list(best_valid_error(rows, c).values())
        firsts = [s["first_feasible_attempt"] for s in ss if s["first_feasible_attempt"]]
        toks = safe_mean([s["prompt_tokens"] + s["completion_tokens"] for s in ss])
        cost = sum(s["cost_usd"] for s in ss)
        nfeas = sum(s["feasible"] for s in ss)
        broke, unread = rule_break_rate(rows, c)
        med_err = float(np.median(errs)) if errs else float("nan")
        lines.append(
            f"| {c} | {fmt(safe_mean(rates))} [{fmt(lo)}, {fmt(hi)}] | {fmt(r10)} | "
            f"{fmt(float(np.std(per_seed)))} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''}) | "
            f"{fmt(tier['easy'])} | {fmt(tier['hard'])} | "
            f"{fmt(broke, '.0f', pct=True)} | {fmt(unread, '.0f', pct=True)} | "
            f"{fmt(repeat_rate(rows, c), '.0f', pct=True)} | "
            f"{fmt(med_err, '.1f', pct=True)} | {fmt(safe_mean(firsts), '.1f')} | "
            f"{fmt(toks, ',.0f')} | {fmt(cost / len(ss), '.4f')} | "
            f"{fmt(cost / nfeas if nfeas else float('nan'), '.4f')} |")

    lines += ["", "## Paired comparisons (same puzzles, per-puzzle feasible rate)", "",
              "Difference = first minus second. If the 95% CI excludes 0, the difference is "
              "unlikely to be luck. p = Wilcoxon signed-rank test.", ""]
    for x, y in [("loop_measured", "loop_binary"), ("loop_measured", "best_of_n"),
                 ("loop_binary", "best_of_n"), ("best_of_n", "random_sweep")]:
        if x in by and y in by:
            t = paired_test(sums, x, y)
            if t:
                lines.append(f"- {x} vs {y}: difference {t['mean_diff']:+.3f} "
                             f"[95% CI {t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] over {t['n']} puzzles, "
                             f"p = {t['p']:.3g}")

    lines += ["", "## Paired comparisons (same puzzles, per-puzzle best error)", "",
              "Best error = lowest path error among rule-following designs (1.0 if none), "
              "averaged over seeds. Difference = first minus second, so NEGATIVE = the first "
              "got closer. p = Wilcoxon signed-rank test.", ""]
    for x, y in [("loop_measured", "loop_binary"), ("loop_measured", "best_of_n"),
                 ("loop_binary", "best_of_n"), ("best_of_n", "random_sweep")]:
        if x in by and y in by:
            t = paired_error_test(rows, x, y)
            if t:
                lines.append(f"- {x} vs {y}: difference {t['mean_diff']:+.3f} "
                             f"[95% CI {t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]; {x} closer on "
                             f"{t['a_closer']}/{t['n']} puzzles, {y} closer on {t['b_closer']}; "
                             f"p = {t['p']:.3g}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{a.split}_table{'_' + a.tag if a.tag else ''}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out)

    # anytime figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves, nb = anytime(rows, a.budget)
    fig, ax = plt.subplots(figsize=(6, 4))
    ks = np.arange(1, a.budget + 1)
    for c in conds:
        if c == "one_shot":
            v = safe_mean([cv[0] for cv in curves[c].values()])
            ax.scatter([1], [v], marker="*", s=120, label="one_shot", zorder=5)
            continue
        arr = np.array(list(curves[c].values()))
        m = arr.mean(0)
        ax.plot(ks, m, label=c, lw=2 if c.startswith("loop") else 1.3)
        if len(arr) > 1:
            ax.fill_between(ks, arr.min(0), arr.max(0), alpha=0.15)
    ax.set_xlabel("attempts used (checker evaluations)")
    ax.set_ylabel(f"fraction of {nb} briefs solved")
    ax.set_title(f"{a.split}: feasible designs found vs budget")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    FIGS.mkdir(exist_ok=True)
    fo = FIGS / f"{a.split}_anytime{'_' + a.tag if a.tag else ''}.png"
    fig.tight_layout()
    fig.savefig(fo, dpi=150)
    print("wrote", fo)


if __name__ == "__main__":
    main()
