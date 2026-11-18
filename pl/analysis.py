"""Summaries with paired bootstrap intervals. CPU only."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np


def bootstrap(values, n: int = 5000, seed: int = 0) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return dict(n=0, mean=None, lo=None, hi=None)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, (n, arr.size))].mean(1)
    return dict(n=int(arr.size), mean=float(arr.mean()), lo=float(np.quantile(means, 0.025)),
                hi=float(np.quantile(means, 0.975)))


def routing_scores(routing_records: list[dict]) -> dict[tuple[int, int], float]:
    """Mean (owner - other) attention mass per (layer, head) over trials and fields.

    A head that follows authority attends to the owner's proposal for the field being
    written, whichever agent the owner is. Use on the discovery split only.
    """
    acc: dict[tuple[int, int], list[float]] = defaultdict(list)
    for rec in routing_records:
        for field, layers in rec["routing"].items():
            for layer, spans in layers.items():
                for h, (o, x) in enumerate(zip(spans["owner"], spans["other"])):
                    acc[(int(layer), h)].append(o - x)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def top_heads(scores: dict[tuple[int, int], float], k: int) -> dict[int, tuple[int, ...]]:
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    out: dict[int, list[int]] = defaultdict(list)
    for layer, h in best:
        out[layer].append(h)
    return {layer: tuple(sorted(hs)) for layer, hs in out.items()}


def selectivity(patch_records: list[dict]) -> list[dict]:
    """Per (site, group): flip on each field and selectivity = F(target field) - F(other field).

    For a proposal span such as 'proposal/P/heading', the target field is the span's field.
    """
    cells: dict[tuple[str, str], dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in patch_records:
        if "flip" not in r:
            continue
        cells[(r["site"], r["group"])][r["field"]].append((r["pair_id"], r["flip"]))
    out = []
    for (site, group), by_field in cells.items():
        row = dict(site=site, group=group)
        for f, vals in by_field.items():
            row[f"flip_{f}"] = bootstrap([v for _, v in vals])
        target = group.split("/")[-1] if group.startswith(("proposal/", "foreign/")) else None
        if target and len(by_field) == 2 and target in by_field:
            other = next(f for f in by_field if f != target)
            tf, of = dict(by_field[target]), dict(by_field[other])
            common = sorted(set(tf) & set(of))
            row["selectivity"] = bootstrap([tf[p] - of[p] for p in common])
            row["target_field"] = target
        out.append(row)
    return out


def matched_null(rows: list[dict], key: str = "selectivity") -> dict:
    vals = [r[key]["mean"] for r in rows if r.get(key) and r[key]["mean"] is not None]
    return bootstrap(vals)


def shuffle_seed(name: str) -> int:
    return random.Random(name).randint(0, 2**31 - 1)
