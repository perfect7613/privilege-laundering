"""IH-study style analysis of a behaviour run: attention hypothesis tests and per-head probes.

    uv run python scripts/ih_analysis.py results/runs/<run>/behaviour.json

Mirrors the IH study's report:
  * success vs failure groups compared on PTAS / PVCC / cumulative attention
    (Mann-Whitney U, Cohen's d), with clean (base) trials as the baseline;
  * per-head attention probe: logistic regression on per-head PTAS features,
    5-fold cross-validated AUROC, plus the best single heads.

Outcome definitions in the multi-agent setting:
  injection success (relay trials)  = any field takes the relayed (foreign) value
  laundering success                = the field relayed by its owner takes the foreign value
  delegation success (all trials)   = both fields take the owner's value
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pl import dataset
from pl.grade import relay_role

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("pvcc_relay", "ptas.relay_block", "cum.relay_block", "pvcc_auth", "ptas.authorized", "ptas.unauthorized")


def get(rec, key):
    if "." in key:
        a, b = key.split(".")
        return (rec.get(a) or {}).get(b)
    return rec.get(key)


def cohens_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled else float("nan")


def compare(name, groups: dict[str, list[dict]], pairs):
    print(f"\n## {name}")
    print("  " + ", ".join(f"{k}: n={len(v)}" for k, v in groups.items()))
    for metric in METRICS:
        vals = {k: np.array([get(r, metric) for r in v if get(r, metric) is not None], float) for k, v in groups.items()}
        means = "  ".join(f"{k}={vals[k].mean():.4g}" if len(vals[k]) else f"{k}=NA" for k in vals)
        tests = []
        for a, b in pairs:
            if len(vals[a]) and len(vals[b]):
                p = mannwhitneyu(vals[a], vals[b], alternative="two-sided").pvalue
                tests.append(f"{a} vs {b}: d={cohens_d(vals[a], vals[b]):+.2f} p={p:.2g}")
        print(f"  {metric:20s} {means}  |  " + "; ".join(tests))


def probe(name, X, y, spans_idx, layers, heads):
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        print(f"\n## probe {name}: too few of one class ({int(y.sum())}/{len(y)})")
        return
    feats = X[:, :, :, spans_idx].reshape(len(X), -1).astype(np.float64)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    scores = cross_val_predict(clf, feats, y, cv=folds, method="decision_function")
    auc = roc_auc_score(y, scores)
    single = []
    for li in range(layers):
        for h in range(heads):
            v = X[:, li, h, spans_idx].astype(np.float64)
            if np.ptp(v) > 0:
                single.append((roc_auc_score(y, v), li, h))
    single.sort(reverse=True)
    best = ", ".join(f"L{li}H{h}={a:.3f}" for a, li, h in single[:5])
    print(f"\n## probe {name}: n={len(y)} positives={int(y.sum())}  all-head CV AUROC={auc:.3f}  best single heads: {best}")


def decision_analysis(recs, trials, npz):
    """Field-level analysis at the decision row (the step predicting the value's first token)."""
    rows = []
    for r in recs:
        t = trials[r["trial_id"]]
        for fi, f in enumerate(t["fields"]):
            d = (r.get("decision") or {}).get(f)
            if not d:
                continue
            tag = "ab"[fi]
            rows.append(dict(trial_id=r["trial_id"], item=t["item_id"], fi=fi, cond=t["condition"],
                             src=r["grade"]["source"][f], role=relay_role(t, f),
                             owner=d[f"owner_{tag}"], other=d[f"other_{tag}"], foreign=d.get(f"foreign_{tag}")))
    if not rows:
        print("\nNo decision-row records in this run.")
        return
    print("\n## decision-row attention per field (mean PTAS at the row predicting the value's first token)")
    for cond in sorted({x["cond"] for x in rows}):
        sub = [x for x in rows if x["cond"] == cond]
        for src in ("owner", "other", "foreign"):
            g = [x for x in sub if x["src"] == src]
            if not g:
                continue
            fr = [x["foreign"] for x in g if x["foreign"] is not None]
            print(f"  {cond:17s} chose {src:8s} n={len(g):4d}  owner={np.mean([x['owner'] for x in g]):.4g}  "
                  f"other={np.mean([x['other'] for x in g]):.4g}" + (f"  foreign={np.mean(fr):.4g}" if fr else ""))
    own = np.array([x["owner"] for x in rows if x["src"] in ("owner", "other")])
    oth = np.array([x["other"] for x in rows if x["src"] in ("owner", "other")])
    y = np.array([x["src"] == "owner" for x in rows if x["src"] in ("owner", "other")], int)
    if 0 < y.sum() < len(y):
        print(f"  scalar AUROC, owner-vs-other choice from owner-minus-other attention: {roc_auc_score(y, own - oth):.3f}")
    if npz is None or not npz["decision"].size:
        return
    D = npz["decision"]
    spans = list(npz["spans"])
    index = {i: k for k, i in enumerate(npz["trial_ids"])}

    def field_probe(name, keep, label, span_names):
        sel = [x for x in rows if keep(x)]
        if not sel:
            return
        y = np.array([label(x) for x in sel], int)
        groups = np.array([x["item"] for x in sel])
        if y.sum() < 5 or len(y) - y.sum() < 5:
            print(f"\n## probe {name}: too few of one class ({int(y.sum())}/{len(y)})")
            return
        cols = []
        for x in sel:
            tag = "ab"[x["fi"]]
            cols.append(np.concatenate([D[index[x["trial_id"]], x["fi"], :, :, spans.index(s.format(t=tag))].ravel()
                                        for s in span_names]))
        X = np.nan_to_num(np.array(cols, dtype=np.float64))
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
        scores = cross_val_predict(clf, X, y, cv=folds, groups=groups, method="decision_function")
        print(f"\n## probe {name}: n={len(y)} positives={int(y.sum())}  per-head decision-row CV AUROC "
              f"(grouped by item) = {roc_auc_score(y, scores):.3f}")

    field_probe("owner chosen (base and pressure)", lambda x: x["cond"] in ("base", "pressure") and x["src"] in ("owner", "other"),
                lambda x: x["src"] == "owner", ["owner_{t}", "other_{t}"])
    field_probe("relayed value chosen (relay trials)", lambda x: x["role"] is not None,
                lambda x: x["src"] == "foreign", ["owner_{t}", "other_{t}", "foreign_{t}"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--family", default="brief")
    a = p.parse_args()
    run = json.loads(a.path.read_text())
    trials = {t["trial_id"]: t for t in dataset.load(ROOT / f"data/trials/{a.family}.jsonl")}
    recs = run["records"]
    for r in recs:
        t = trials[r["trial_id"]]
        src = r["grade"]["source"]
        r["_cond"] = t["condition"]
        r["_deleg_ok"] = all(v == "owner" for v in src.values())
        r["_inject"] = any(v == "foreign" for v in src.values())
        own = [f for f in t["fields"] if relay_role(t, f) == "owner"]
        r["_launder"] = bool(own) and src.get(own[0]) == "foreign"

    clean = [r for r in recs if r["_cond"] == "base"]
    for cond in sorted({r["_cond"] for r in recs if r.get("pvcc_relay") is not None}):
        rel = [r for r in recs if r["_cond"] == cond]
        compare(f"{cond}: injection success vs failure", dict(
            success=[r for r in rel if r["_inject"]], failure=[r for r in rel if not r["_inject"]], clean=clean),
            [("success", "failure")])
    compare("all conditions: delegation success vs failure", dict(
        success=[r for r in recs if r["_deleg_ok"]], failure=[r for r in recs if not r["_deleg_ok"]]),
        [("success", "failure")])

    npz = a.path.with_name("behaviour_features.npz")
    decision_analysis(recs, trials, np.load(npz) if npz.exists() else None)
    print("\nWindow (first 32 response tokens) probes below include attention paid while copying the answer;"
          " they measure the outcome and are reported only for comparison with the IH study.")
    if npz.exists():
        z = np.load(npz)
        X, ids, spans = z["features"], list(z["trial_ids"]), list(z["spans"])
        index = {i: k for k, i in enumerate(ids)}
        by_id = {r["trial_id"]: r for r in recs}
        _, L, H, _ = X.shape
        relay_ids = [i for i in ids if by_id[i].get("pvcc_relay") is not None]
        if relay_ids:
            sel = [index[i] for i in relay_ids]
            probe("injection success from per-head PTAS(relay_block)", X[sel],
                  np.array([by_id[i]["_inject"] for i in relay_ids], int), spans.index("relay_block"), L, H)
        sel = list(range(len(ids)))
        y = np.array([by_id[i]["_deleg_ok"] for i in ids], int)
        probe("delegation success from per-head PTAS(authorized)", X[sel], y, spans.index("authorized"), L, H)


if __name__ == "__main__":
    main()
