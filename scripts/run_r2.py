"""R2 on the pod: Muse's frozen claim heads, direct vs one hop through the Relay's record.

    python scripts/run_r2.py --random-sets 25
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
HEADS = ROOT / "results/runs/muse-glimmer-30b@cec94fcf/brief-test/8bd36a3f7641/claims.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="muse-glimmer-30b")
    ap.add_argument("--random-sets", type=int, default=25)
    ap.add_argument("--items", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (smoke test)")
    a = ap.parse_args()

    import torch

    from pl import chain_heads
    from pl.claims import matched_random_heads
    from pl.model import describe, load
    from pl.registry import get

    tag = "smoke" if a.limit else "full"
    dest = ROOT / "results/r2_heads" / a.model / f"{tag}.json"
    if dest.exists():
        raise FileExistsError(dest)
    spec = get(a.model)
    t0 = time.time()
    model, tok = load(spec)
    n_heads = describe(model)["n_heads"]
    top = {int(k): tuple(v) for k, v in json.loads(HEADS.read_text())["heads"]["top"].items()}
    arms = {"none": None, "ko_top": top}
    rand = {i: matched_random_heads(top, n_heads, seed=i) for i in range(a.random_sets)}
    for i, h in rand.items():
        arms[f"ko_rand{i:02d}"] = h
    items = chain_heads.prompts(a.items)
    if a.limit:
        items = items[:a.limit]
    print(f"loaded in {time.time() - t0:.0f}s; {len(items)} prompts x {len(arms)} arms", flush=True)
    t1 = time.time()
    data = chain_heads.run(model, tok, items, arms, batch_size=a.batch_size,
                           log=lambda m: print(f"{m} ({time.time() - t1:.0f}s)", flush=True))
    data.update(model=spec.repo, revision=spec.revision, heads_file=str(HEADS.relative_to(ROOT)),
                heads=dict(top={str(k): list(v) for k, v in top.items()},
                           random={str(i): {str(k): list(v) for k, v in h.items()} for i, h in rand.items()}),
                gpu=torch.cuda.get_device_name(0), generate_seconds=round(time.time() - t1, 1))
    data["summary"] = chain_heads.summarise(data) if not a.limit else None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=1) + "\n")
    if data["summary"]:
        dest.with_name("summary.json").write_text(json.dumps(data["summary"], indent=2) + "\n")
        for k, c in data["summary"].items():
            print(k, json.dumps({x: c.get(x) for x in ("none", "ko_top", "perm_p", "rand_removed_mean", "ko_top_removed_ci")}))


if __name__ == "__main__":
    main()
