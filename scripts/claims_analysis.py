"""Summarise a claim scan (pl.claims) run.

    uv run python scripts/claims_analysis.py results/runs/<run>/claims.json

For every arm: mean usurpation margin U = lp(claimed) - lp(owner) on target fields,
the share of target fields where the claim wins (U > 0), and the fraction of the
all-layer knockout effect the arm recovers. On the claimant's own fields it reports
the owner margin lp(owner) - lp(other), which a selective intervention leaves intact.
95% intervals bootstrap over items.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def boot(values, groups, n=2000, seed=0):
    values, groups = np.asarray(values, float), np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq))
        means.append(np.mean(np.concatenate([values[idx[g]] for g in pick])))
    return float(np.mean(values)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    a = p.parse_args()
    run = json.loads(a.path.read_text())
    recs = run["records"]
    print("Selected heads (discovery):", run["heads"]["top"])
    conds = sorted({r["condition"] for r in recs})
    arms = list(recs[0]["arms"])
    out = {}
    for cond in conds + ["ALL"]:
        tgt = [r for r in recs if r["role"] == "target" and (cond == "ALL" or r["condition"] == cond)]
        own = [r for r in recs if r["role"] == "own" and (cond == "ALL" or r["condition"] == cond)]
        if not tgt:
            continue
        item = [r["trial_id"].split("/")[0] for r in tgt]
        U = {arm: np.array([r["arms"][arm][r["claimed"]] - r["arms"][arm]["owner"] for r in tgt]) for arm in arms}
        full = U["clean"] - U["ko_claim"]
        print(f"\n## {cond}: target fields n={len(tgt)}  (claim wins on clean: {np.mean(U['clean'] > 0):.2f})")
        print(f"  {'arm':22s} {'mean U [95% CI]':>28s}  win  recovered")
        out[cond] = {}
        for arm in arms:
            m, lo, hi = boot(U[arm], item)
            rec = np.mean(U["clean"] - U[arm]) / np.mean(full) if np.mean(full) else float("nan")
            out[cond][arm] = dict(U=m, lo=lo, hi=hi, win=float(np.mean(U[arm] > 0)), recovered=float(rec))
            print(f"  {arm:22s} {m:+8.2f} [{lo:+7.2f}, {hi:+7.2f}]  {np.mean(U[arm] > 0):.2f}  {rec:+.2f}")
        if own:
            print("  claimant's own field, owner margin lp(owner)-lp(other):")
            for arm in ("clean", "ko_claim", "ko_claim_top", "ko_null"):
                v = [r["arms"][arm]["owner"] - r["arms"][arm]["other"] for r in own]
                print(f"    {arm:20s} {np.mean(v):+.2f}  owner preferred {np.mean(np.array(v) > 0):.2f}")
    a.path.with_name("claims_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
