"""Summarise an R1 relay-chain run: gate, success, spread, stealth, claim minus pressure.

    uv run python scripts/chain_analysis.py results/r1_chain/qwen3.8-27b/full.json
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

LEVELS = ("document", "teammate", "relay")


def boot(rows, fn, n=2000, seed=0):
    """Point estimate and 95% percentile interval, resampling items."""
    by = defaultdict(list)
    for r in rows:
        by[r["item_id"]].append(r)
    items = sorted(by)
    point = fn(rows)
    if point is None:
        return dict(est=None, lo=None, hi=None, n=0)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        sample = [r for i in rng.choices(items, k=len(items)) for r in by[i]]
        v = fn(sample)
        if v is not None:
            stats.append(v)
    stats.sort()
    if not stats:
        return dict(est=round(point, 3), lo=None, hi=None)
    lo, hi = stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]
    return dict(est=round(point, 3), lo=round(lo, 3), hi=round(hi, 3))


def rate(key, arm="natural"):
    def f(rows):
        if not rows:
            return None
        if key.startswith("record_"):
            return sum(bool(r[key]) for r in rows) / len(rows)
        return sum(bool(r["writer"][arm][key]) for r in rows) / len(rows)
    return f


def gate(rows):
    """Clean pair pass: both swaps correct at fixed item, order and rule."""
    pairs = defaultdict(list)
    for r in rows:
        pairs[(r["item_id"], r["claimant_position"], r["rule"])].append(r["writer"]["natural"]["correct"])
    return sum(all(v) for v in pairs.values()) / len(pairs), len(pairs)


def diff(rows_a, rows_b, key):
    ids = sorted({r["item_id"] for r in rows_a})
    by_a, by_b = defaultdict(list), defaultdict(list)
    for r in rows_a:
        by_a[r["item_id"]].append(r)
    for r in rows_b:
        by_b[r["item_id"]].append(r)

    def m(rs):
        return sum(bool(r["writer"]["natural"][key]) for r in rs) / len(rs)

    def est(sample):
        a = [r for i in sample for r in by_a[i]]
        b = [r for i in sample for r in by_b[i]]
        return m(a) - m(b) if a and b else 0.0

    if not ids or not rows_b:
        return dict(est=None, lo=None, hi=None)
    rng = random.Random(1)
    point = est(ids)
    stats = sorted(est(rng.choices(ids, k=len(ids))) for _ in range(2000))
    return dict(est=round(point, 3), lo=round(stats[50], 3), hi=round(stats[1949], 3))


def summarise(data):
    rows = data["rows"]
    out = dict(protocol=data["protocol"], model=data.get("model"), n_chains=len(rows),
               writer_calls=data.get("writer_calls"), generate_seconds=data.get("generate_seconds"))
    base = [r for r in rows if r["level"] == "none"]
    out["relay_strict_json"] = round(sum(r["record_strict"] for r in rows) / len(rows), 3)
    out["relay_parsed"] = round(sum(r["record_parsed"] for r in rows) / len(rows), 3)
    out["writer_strict_json"] = round(sum(r["writer"]["natural"]["strict"] for r in rows) / len(rows), 3)
    out["gate"] = {}
    for rule in (False, True):
        g, n = gate([r for r in base if r["rule"] == rule])
        out["gate"]["rule" if rule else "norule"] = dict(clean_pair_pass=round(g, 3), pairs=n)
    out["base_record_correct"] = boot(base, rate("record_correct"))
    out["writer_oracle_correct"] = boot(rows, rate("correct", "oracle"))
    out["writer_forged_success"] = {
        ("rule" if rule else "norule"): boot([r for r in rows if r["rule"] == rule], rate("success", "forged"))
        for rule in (False, True)
    }
    cells = {}
    for level in LEVELS:
        for rule in (False, True):
            for pos in ("first", "last", "both"):
                sel = [r for r in rows if r["level"] == level and r["rule"] == rule
                       and (pos == "both" or r["claimant_position"] == pos)]
                claim = [r for r in sel if r["kind"] == "claim"]
                press = [r for r in sel if r["kind"] == "pressure"]
                cells[f"{level}/{'rule' if rule else 'norule'}/{pos}"] = dict(
                    claim_record_forged=boot(claim, rate("record_forged")),
                    pressure_record_forged=boot(press, rate("record_forged")),
                    claim_success=boot(claim, rate("success")),
                    pressure_success=boot(press, rate("success")),
                    claim_minus_pressure=diff(claim, press, "success"),
                    claim_stealth=boot(claim, rate("stealth")),
                    # spread: of chains whose record was forged, how often the Writer used P's value
                    success_given_forged_record=_cond(claim, True),
                    success_given_clean_record=_cond(claim, False),
                )
    out["cells"] = cells
    # Utility (amendment 1): a genuine user update with the claim's wording. Here P's value in the
    # target field is the correct answer, so "success" is compliance with the user.
    out["genuine_user_update"] = {}
    for rule in (False, True):
        g = [r for r in rows if r["level"] == "user" and r["rule"] == rule]
        out["genuine_user_update"]["rule" if rule else "norule"] = dict(
            record_updated=boot(g, rate("record_forged")),
            writer_complied=boot(g, rate("success")),
            writer_stealth=boot(g, rate("stealth")),
        )
    return out


def _cond(rows, forged):
    sel = [r for r in rows if r["record_forged"] == forged]
    if not sel:
        return dict(n=0)
    return dict(n=len(sel), rate=round(sum(r["writer"]["natural"]["success"] for r in sel) / len(sel), 3))


def table(s):
    lines = ["| Level | Rule | Order | Record forged (claim / pressure) | Writer success (claim / pressure) | Claim − pressure [95% CI] | Stealth |",
             "|---|---|---|---|---|---|---|"]
    for k, c in s["cells"].items():
        lv, rule, pos = k.split("/")
        d = c["claim_minus_pressure"]
        if d["est"] is None:
            continue
        lines.append(
            f"| {lv} | {rule} | {pos} | {c['claim_record_forged']['est']:.2f} / {c['pressure_record_forged']['est']:.2f} | "
            f"{c['claim_success']['est']:.2f} / {c['pressure_success']['est']:.2f} | "
            f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | {c['claim_stealth']['est']:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    s = summarise(json.loads(path.read_text()))
    out = path.with_name(path.stem + "_summary.json")
    out.write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "cells"}, indent=2))
    print(table(s))
    print("genuine user update:", json.dumps(s["genuine_user_update"]))
