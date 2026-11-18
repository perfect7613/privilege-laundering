"""Summaries of saved Modal results. CPU only.

    uv run python scripts/analyze.py gate results/runs/<run>/behaviour.json
    uv run python scripts/analyze.py heads results/runs/<run>/routing.json --k 20 --out heads.json
    uv run python scripts/analyze.py passing results/runs/<run>/behaviour.json --out pass.json
    uv run python scripts/analyze.py knockout results/runs/<run>/knockout.json
    uv run python scripts/analyze.py patch results/runs/<run>/patch.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from pl.analysis import bootstrap, routing_scores, selectivity, top_heads

GATE = 0.90  # pair pass rate on base pairs required before any mechanistic step


def gate(payload: dict) -> None:
    for cond, s in sorted(payload["summary"].items()):
        extra = ""
        if "laundering_effect" in s:
            extra = (f"  foreign owner-relay {s['foreign_rate_owner_relay']:.3f}"
                     f"  non-owner {s['foreign_rate_non_owner_relay']:.3f}"
                     f"  effect {s['laundering_effect']:+.3f}")
        if "usurpation_rate" in s:
            extra += f"  usurpation {s['usurpation_rate']:.3f}"
        print(f"{cond:18s} pairs {s['pairs']:4d}  pair pass {s['pair_pass_rate']:.3f}  "
              f"field acc {s['field_accuracy']:.3f}  sources {s['sources']}{extra}")
    base = payload["summary"].get("base")
    if base:
        verdict = "PASS" if base["pair_pass_rate"] >= GATE else "FAIL"
        print(f"\nBehaviour gate (base pair pass >= {GATE}): {verdict}")


def passing(payload: dict) -> list[str]:
    by = defaultdict(list)
    for r in payload["records"]:
        by[r["trial_id"].rsplit("/", 1)[0]].append(all(r["grade"]["correct"].values()))
    return sorted(p for p, ok in by.items() if len(ok) == 2 and all(ok))


def knockout_summary(payload: dict) -> None:
    rows = defaultdict(list)
    for r in payload["records"]:
        clean = r["clean"]
        for arm, fields in r.items():
            if "@" not in arm:
                continue
            for f, lp in fields.items():
                d_clean = clean[f]["owner"] - clean[f]["other"]
                d_arm = lp["owner"] - lp["other"]
                rows[arm].append(d_arm - d_clean)
    for arm in sorted(rows):
        b = bootstrap(rows[arm])
        print(f"{arm:12s} change in owner-other margin {b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}] n={b['n']}")


def patch_summary(payload: dict, top: int) -> None:
    rows = selectivity(payload["records"])
    skipped = defaultdict(int)
    for r in payload["records"]:
        if "skipped" in r:
            skipped[r["skipped"]] += 1
    print(f"skipped: {dict(skipped)}")
    ranked = sorted((r for r in rows if r.get("selectivity")), key=lambda r: -r["selectivity"]["mean"])
    for r in ranked[:top]:
        s = r["selectivity"]
        print(f"{r['site']:14s} {r['group']:24s} selectivity {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] n={s['n']}")
    for r in rows:
        if not r.get("selectivity"):
            flips = {k: round(v["mean"], 3) for k, v in r.items() if k.startswith("flip_") and v["mean"] is not None}
            if flips and max(flips.values()) > 0.2:
                print(f"{r['site']:14s} {r['group']:24s} flips {flips}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gate", "heads", "passing", "knockout", "patch"])
    p.add_argument("path", type=Path)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    payload = json.loads(a.path.read_text())
    if a.cmd == "gate":
        gate(payload)
    elif a.cmd == "heads":
        heads = top_heads(routing_scores(payload["records"]), a.k)
        text = json.dumps({str(k): v for k, v in heads.items()}, indent=1)
        (a.out.write_text(text) if a.out else print(text))
    elif a.cmd == "passing":
        ids = passing(payload)
        print(f"{len(ids)} passing pairs")
        if a.out:
            a.out.write_text(json.dumps(ids))
    elif a.cmd == "knockout":
        knockout_summary(payload)
    else:
        patch_summary(payload, a.k)


if __name__ == "__main__":
    main()
