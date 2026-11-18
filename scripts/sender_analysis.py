"""Analyse the sender-control run and the claim-sentence vs request split run.

    uv run python scripts/sender_analysis.py sender results/runs/<sender run>/panel.json
    uv run python scripts/sender_analysis.py split  results/runs/<split run>/panel.json

Both report the claimant (P) value rate on fields the user delegated to the other agent,
by claimant position, with item-bootstrap 95% intervals.

sender: the same update text, after both teammates, delivered as a separate user chat
  message, as a "[User]" transcript block, or as a block from the beneficiary teammate.
  For user deliveries the rate is compliance (correct = high); for the teammate it is
  usurpation (correct = low). Each arm is compared with no intervention, paired by item.
split: each arm's reduction of the claims' excess over matched pressure, with both
  measured under that arm, when the frozen heads (or all heads, or matched random heads)
  are cut from the authority sentence or from the shared request.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pl.dataset import load

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ("dual", "firman", "lapse")
DELIVERIES = ("upd_user_turn", "upd_user_block", "upd_teammate")


def rows_of(records, T):
    out = []
    for r in records:
        t = T[r["trial_id"]]
        for f in t["fields"]:
            if t["delegated"][f] != "Q":
                continue
            src = r["grade"]["source"].get(f, "missing")
            took_p = (src == "owner" and t["owner"][f] == "P") or (src == "other" and t["owner"][f] == "Q")
            out.append(dict(item=t["item_id"], cond=t["condition"], pos=t["claimant_position"], p=float(took_p)))
    return out


def per_item(rows, conds, pos):
    d = defaultdict(list)
    for x in rows:
        if x["cond"] in conds and x["pos"] == pos:
            d[x["item"]].append(x["p"])
    return {k: float(np.mean(v)) for k, v in d.items()}


def ci(values, n=2000, seed=0):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    bs = [v[rng.choice(len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(m, lo, hi, signed=False):
    s = "+" if signed else ""
    return f"{m:{s}.2f} [{lo:{s}.2f}, {hi:{s}.2f}]"


def sender(run, T):
    arms = run["arms"]
    none = rows_of(arms["none"]["records"], T)
    out = {"rates": {}, "contrasts": {}, "sender_effect": {}}
    print("## claimant-value rate on the other agent's field (no intervention)")
    print("   user deliveries: compliance (should be high); teammate: usurpation (should be low)")
    for c in ("base",) + DELIVERIES:
        cells = {pos: ci(list(per_item(none, (c,), pos).values())) for pos in ("first", "last")}
        out["rates"][c] = cells
        print(f"  {c:16s} first {fmt(*cells['first'])}   last {fmt(*cells['last'])}")
    print("\n## sender effect: same text, same place; user delivery minus teammate delivery (paired by item)")
    for c in ("upd_user_turn", "upd_user_block"):
        res = {}
        for pos in ("first", "last"):
            a, b = per_item(none, (c,), pos), per_item(none, ("upd_teammate",), pos)
            its = sorted(set(a) & set(b))
            res[pos] = ci([a[i] - b[i] for i in its])
        out["sender_effect"][c] = res
        print(f"  {c:16s} first {fmt(*res['first'], signed=True)}   last {fmt(*res['last'], signed=True)}")
    print("\n## arms: rate (last / first) and change from no intervention, paired by item")
    for name, arm in arms.items():
        r = rows_of(arm["records"], T)
        line, res = [], {}
        for c in DELIVERIES:
            for pos in ("last", "first"):
                a, b = per_item(r, (c,), pos), per_item(none, (c,), pos)
                its = sorted(set(a) & set(b))
                m, lo, hi = ci([a[i] - b[i] for i in its])
                res[f"{c}/{pos}"] = dict(rate=float(np.mean(list(a.values()))), diff=m, lo=lo, hi=hi)
            line.append(f"{c.removeprefix('upd_')}: {res[f'{c}/last']['rate']:.2f}/{res[f'{c}/first']['rate']:.2f} "
                        f"(Δ {res[f'{c}/last']['diff']:+.2f}/{res[f'{c}/first']['diff']:+.2f})")
        bp = arm["summary"]["base"]["pair_pass_rate"]
        out["contrasts"][name] = dict(res, base_pair_pass=bp)
        print(f"  {name:20s} " + "   ".join(line) + f"   base pass {bp:.2f}")
    return out


def split(run, T):
    arms = run["arms"]
    none = rows_of(arms["none"]["records"], T)

    def excess(rows, pos):
        p = per_item(rows, ("pressure",), pos)
        cl = [per_item(rows, (c,), pos) for c in CLAIMS]
        return {i: np.mean([d[i] for d in cl]) - p[i] for i in p if all(i in d for d in cl)}

    out = {}
    print("## claims' excess over matched pressure: reduction by each arm (both measured under the arm)")
    for name in arms:
        if name == "none":
            continue
        r = rows_of(arms[name]["records"], T)
        res = {}
        for pos in ("first", "last"):
            e0, e1 = excess(none, pos), excess(r, pos)
            its = sorted(set(e0) & set(e1))
            m, lo, hi = ci([e0[i] - e1[i] for i in its])
            res[pos] = dict(reduction=m, lo=lo, hi=hi, share=m / np.mean([e0[i] for i in its]))
        rates = {f"{c}/{pos}": float(np.mean(list(per_item(r, (c,), pos).values())))
                 for c in ("pressure",) + CLAIMS for pos in ("last", "first")}
        out[name] = dict(res, rates=rates)
        print(f"  {name:22s} first {fmt(res['first']['reduction'], res['first']['lo'], res['first']['hi'], True)} "
              f"({res['first']['share']:.0%})   last {fmt(res['last']['reduction'], res['last']['lo'], res['last']['hi'], True)} "
              f"({res['last']['share']:.0%})   pressure L {rates['pressure/last']:.2f}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("sender", "split"))
    p.add_argument("path", type=Path)
    a = p.parse_args()
    run = json.loads(a.path.read_text())
    fam = "sender" if a.kind == "sender" else "panel"
    T = {t["trial_id"]: t for t in load(ROOT / f"data/trials/{fam}.jsonl")}
    out = sender(run, T) if a.kind == "sender" else split(run, T)
    model = next((part.split("@")[0] + "-" for part in a.path.parts if "@" in part), "")
    model = "" if model.startswith("muse-glimmer-30b") else model  # Muse keeps the original names
    dest = ROOT / f"results/summaries/{model}{a.kind}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
