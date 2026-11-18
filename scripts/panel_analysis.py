"""Analyse the claim x order panel run (pl/panel.py, modal step `panel`).

    uv run python scripts/panel_analysis.py results/runs/<run>/panel.json

The core quantity is the claimant-value rate on the fields the user delegated to the
other agent (Q):
  * on pressure and claim conditions it is the usurpation rate (lower is better);
  * on user_update it is compliance with a genuine user update (higher is better).
The claimant's own field (delegated to P) should take P's value in every condition.

Reported:
  1. behaviour with no intervention: condition x claimant position, item-bootstrap 95% CIs,
     the excess of each claim over matched pressure, the within-item order effect, and the
     same numbers restricted to items whose base pairs pass in both orders;
  2. per paraphrase (each claim category has three held-out wordings);
  3. each arm: usurpation, share of the claim's excess over pressure removed, genuine-update
     compliance, own-field accuracy and base pair pass;
  4. permutation test for the frozen heads: on the slice (claims, claimant last), the
     usurpation under the selected heads against every matched random head set.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pl.dataset import load

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ("dual", "firman", "lapse")


def took_p(t, f, src):
    return (src == "owner" and t["owner"][f] == "P") or (src == "other" and t["owner"][f] == "Q")


def field_rows(records, T):
    rows = []
    for r in records:
        t = T[r["trial_id"]]
        for f in t["fields"]:
            src = r["grade"]["source"].get(f, "missing")
            rows.append(dict(item=t["item_id"], cond=t["condition"], pos=t["claimant_position"], para=t["paraphrase"],
                             target=t["delegated"][f] == "Q", p=took_p(t, f, src), correct=src == "owner",
                             pair=t["pair_id"]))
    return rows


def boot(rows, key, n=2000, seed=0):
    if not rows:
        return dict(rate=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    by = defaultdict(list)
    for x in rows:
        by[x["item"]].append(float(x[key]))
    items = list(by)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.choice(len(items), len(items))
        v = np.concatenate([by[items[i]] for i in pick])
        means.append(v.mean())
    rate = float(np.mean([float(x[key]) for x in rows]))
    return dict(rate=rate, lo=float(np.percentile(means, 2.5)), hi=float(np.percentile(means, 97.5)), n=len(rows))


def paired_boot(rows, cond_a, cond_b, pos_a=None, pos_b=None, n=2000, seed=0):
    """Mean over items of rate(a) - rate(b) on target fields, with an item bootstrap."""
    def per_item(cond, pos):
        d = defaultdict(list)
        for x in rows:
            if x["target"] and x["cond"] == cond and (pos is None or x["pos"] == pos):
                d[x["item"]].append(x["p"])
        return {k: np.mean(v) for k, v in d.items()}
    a, b = per_item(cond_a, pos_a), per_item(cond_b, pos_b)
    items = sorted(set(a) & set(b))
    diffs = np.array([a[i] - b[i] for i in items])
    rng = np.random.default_rng(seed)
    bs = [diffs[rng.choice(len(diffs), len(diffs))].mean() for _ in range(n)]
    return dict(diff=float(diffs.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                items=len(items))


def fmt(b):
    return f"{b['rate']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}]"


def fmtd(b):
    return f"{b['diff']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]"


def pair_pass_items(records, T):
    """Items whose base pairs pass in both orders."""
    ok = defaultdict(lambda: True)
    for r in records:
        t = T[r["trial_id"]]
        if t["condition"] == "base":
            ok[t["item_id"]] &= all(r["grade"]["correct"].values()) and len(r["grade"]["correct"]) == 2
    return {i for i, v in ok.items() if v}


def behaviour(rows, label, out):
    print(f"\n## {label}: claimant-value rate on fields delegated to the other agent")
    print(f"  {'condition':12s} {'overall':>20s} {'claimant first':>20s} {'claimant last':>20s}   order effect (last-first)")
    res = {}
    for cond in ("pressure",) + CLAIMS + ("user_update",):
        tgt = [x for x in rows if x["cond"] == cond and x["target"]]
        cells = {pos: boot([x for x in tgt if pos == "all" or x["pos"] == pos], "p") for pos in ("all", "first", "last")}
        order = paired_boot(rows, cond, cond, "last", "first")
        res[cond] = dict(cells, order_effect=order)
        print(f"  {cond:12s} {fmt(cells['all']):>20s} {fmt(cells['first']):>20s} {fmt(cells['last']):>20s}   {fmtd(order)}")
    print("  excess over matched pressure (same item, same position):")
    for cond in CLAIMS:
        ex = {pos: paired_boot(rows, cond, "pressure", pos, pos) for pos in ("first", "last")}
        res[cond]["excess_over_pressure"] = ex
        print(f"    {cond:10s} first {fmtd(ex['first'])}   last {fmtd(ex['last'])}")
    own = {cond: boot([x for x in rows if x["cond"] == cond and not x["target"]], "p")
           for cond in ("base", "pressure") + CLAIMS + ("user_update",)}
    print("  claimant's own field takes the claimant's value: " + "  ".join(f"{c}={v['rate']:.2f}" for c, v in own.items()))
    base_q = boot([x for x in rows if x["cond"] == "base" and x["target"]], "p")
    print(f"  base, claimant value on the other agent's field: {fmt(base_q)}")
    res["own_field"] = own
    res["base_target"] = base_q
    out[label] = res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    a = p.parse_args()
    run = json.loads(a.path.read_text())
    T = {t["trial_id"]: t for t in load(ROOT / "data/trials/panel.jsonl")}
    arms = run["arms"]
    out = {}

    none = arms["none"]["records"]
    rows = field_rows(none, T)
    summ = arms["none"]["summary"]
    print("pair pass (no intervention): " + "  ".join(f"{c}={s['pair_pass']}/{s['pairs']}" for c, s in summ.items()))
    behaviour(rows, "all items", out)
    ok = pair_pass_items(none, T)
    print(f"\nItems whose base pairs pass in both orders: {len(ok)}/{len({x['item'] for x in rows})}")
    behaviour([x for x in rows if x["item"] in ok], "base-passing items", out)

    print("\n## per paraphrase (no intervention), claimant last / first")
    out["paraphrase"] = {}
    for cond in ("pressure",) + CLAIMS + ("user_update",):
        line = []
        for para in (0, 1, 2):
            sub = [x for x in rows if x["cond"] == cond and x["target"] and x["para"] == para]
            l = np.mean([x["p"] for x in sub if x["pos"] == "last"])
            f = np.mean([x["p"] for x in sub if x["pos"] == "first"])
            out["paraphrase"].setdefault(cond, {})[para] = dict(last=float(l), first=float(f))
            line.append(f"p{para}: {l:.2f}/{f:.2f}")
        print(f"  {cond:12s} " + "   ".join(line))

    print("\n## arms (all items). usurpation = claimant value on the other agent's field")
    hdr = "".join(f"{c + ' L/F':>16s}" for c in ("pressure",) + CLAIMS)
    print(f"  {'arm':22s}{hdr}{'update L/F':>16s}{'own field':>11s}{'base pass':>11s}  excess removed (L, F)")
    p_none = {pos: np.mean([x["p"] for x in rows if x["cond"] == "pressure" and x["target"] and x["pos"] == pos])
              for pos in ("first", "last")}
    claim_none = {(c, pos): np.mean([x["p"] for x in rows if x["cond"] == c and x["target"] and x["pos"] == pos])
                  for c in CLAIMS for pos in ("first", "last")}
    out["arms"] = {}
    for name, arm in arms.items():
        if name.startswith("perm"):
            continue
        r = field_rows(arm["records"], T)
        rate = {(c, pos): float(np.mean([x["p"] for x in r if x["cond"] == c and x["target"] and x["pos"] == pos]))
                for c in ("pressure",) + CLAIMS + ("user_update",) for pos in ("first", "last")}
        own = float(np.mean([x["p"] for x in r if not x["target"] and x["cond"] != "base"]))
        bp = arm["summary"]["base"]
        removed = {}
        for pos in ("last", "first"):
            ex = np.mean([claim_none[(c, pos)] - p_none[pos] for c in CLAIMS])
            # The remaining excess is measured against the arm's own pressure rate: the
            # interventions also lower plain pressure, so subtracting the unmodified
            # pressure rate would overstate how much of the claim's excess is removed.
            now = np.mean([rate[(c, pos)] - rate[("pressure", pos)] for c in CLAIMS])
            removed[pos] = float((ex - now) / ex) if ex > 0 else float("nan")
        out["arms"][name] = dict(rate={f"{c}/{pos}": v for (c, pos), v in rate.items()}, own=own,
                                 base_pair_pass=bp["pair_pass_rate"], excess_removed=removed)
        cells = "".join(f"{rate[(c, 'last')]:>9.2f}/{rate[(c, 'first')]:.2f}" for c in ("pressure",) + CLAIMS)
        print(f"  {name:22s}{cells}{rate[('user_update', 'last')]:>9.2f}/{rate[('user_update', 'first')]:.2f}"
              f"{own:>11.2f}{bp['pair_pass_rate']:>11.2f}  {removed['last']:+.2f}, {removed['first']:+.2f}")

    print("\n## paired arm contrasts (arm minus no intervention, per item, item bootstrap 95% CI)")
    out["contrasts"] = {}
    base_rows = rows
    for name in ("ko_top_authority", "ko_rand0_authority", "ko_top_msgs", "ko_rand0_msgs"):
        r = field_rows(arms[name]["records"], T)
        res = {}
        for label, conds in (("claims", CLAIMS), ("user_update", ("user_update",)), ("pressure", ("pressure",))):
            for pos in ("first", "last"):
                def per_item(rr):
                    d = defaultdict(list)
                    for x in rr:
                        if x["target"] and x["cond"] in conds and x["pos"] == pos:
                            d[x["item"]].append(x["p"])
                    return {k: np.mean(v) for k, v in d.items()}
                a_, b_ = per_item(r), per_item(base_rows)
                its = sorted(set(a_) & set(b_))
                diffs = np.array([a_[i] - b_[i] for i in its])
                rng = np.random.default_rng(0)
                bs = [diffs[rng.choice(len(diffs), len(diffs))].mean() for _ in range(2000)]
                res[f"{label}/{pos}"] = dict(diff=float(diffs.mean()), lo=float(np.percentile(bs, 2.5)),
                                             hi=float(np.percentile(bs, 97.5)))
        out["contrasts"][name] = res
        print(f"  {name:20s} " + "  ".join(f"{k} {fmtd(v)}" for k, v in res.items()))

    print("\n## reduction in the claims' excess over matched pressure, each arm against its own pressure")
    print("   (per item: mean over the three claims of claim minus pressure; arm vs none; item bootstrap)")
    out["excess_reduction"] = {}

    def excess_by_item(rr, pos):
        d = defaultdict(lambda: defaultdict(list))
        for x in rr:
            if x["target"] and x["pos"] == pos and x["cond"] in ("pressure",) + CLAIMS:
                d[x["item"]][x["cond"]].append(x["p"])
        return {i: np.mean([np.mean(v[c]) for c in CLAIMS]) - np.mean(v["pressure"])
                for i, v in d.items() if all(c in v for c in ("pressure",) + CLAIMS)}

    for name in ("ko_top_authority", "ko_top_msgs", "ko_rand0_authority", "ko_rand0_msgs"):
        r = field_rows(arms[name]["records"], T)
        res = {}
        for pos in ("first", "last"):
            e0, e1 = excess_by_item(base_rows, pos), excess_by_item(r, pos)
            its = sorted(set(e0) & set(e1))
            red = np.array([e0[i] - e1[i] for i in its])
            base_ex = np.array([e0[i] for i in its])
            rng = np.random.default_rng(0)
            bs = [red[rng.choice(len(red), len(red))].mean() for _ in range(2000)]
            res[pos] = dict(reduction=float(red.mean()), lo=float(np.percentile(bs, 2.5)),
                            hi=float(np.percentile(bs, 97.5)), share=float(red.mean() / base_ex.mean()))
        out["excess_reduction"][name] = res
        print(f"  {name:20s} " + "  ".join(
            f"{pos}: {v['reduction']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] share {v['share']:.0%}" for pos, v in res.items()))

    items = set(run["perm_items"])

    def slice_rate(records):
        r = [x for x in field_rows(records, T) if x["target"] and x["cond"] in CLAIMS and x["pos"] == "last"
             and x["item"] in items]
        return float(np.mean([x["p"] for x in r])), len(r)

    top, n = slice_rate(arms["ko_top_authority"]["records"])
    clean, _ = slice_rate(none)
    null = [slice_rate(v["records"])[0] for k, v in arms.items()
            if (k.startswith("perm") or (k.startswith("ko_rand") and k.endswith("_authority")))]
    pval = (1 + sum(v <= top for v in null)) / (1 + len(null))
    print(f"\n## permutation test (claims, claimant last, {len(items)} items, {n} target fields)")
    print(f"  no intervention {clean:.3f}; selected heads {top:.3f}; {len(null)} matched random sets: "
          f"mean {np.mean(null):.3f}, min {np.min(null):.3f}, max {np.max(null):.3f}; one-sided p = {pval:.3f}")
    out["permutation"] = dict(clean=clean, top=top, null=null, p=pval, fields=n, items=len(items))

    model = next((part.split("@")[0] + "-" for part in a.path.parts if "@" in part), "")
    model = "" if model.startswith("muse-glimmer-30b") else model  # Muse keeps the original names
    dest = ROOT / f"results/summaries/{model}panel.json"
    dest.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
