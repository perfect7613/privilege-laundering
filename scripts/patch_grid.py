"""Layer x position-group grid of normalised flips from a swap-patching run.

    uv run python scripts/patch_grid.py results/runs/<run>/patch.json

Flip F = (D_A - D_patched) / (D_A - D_B): patching B's residual stream into A at a
position group and layer moves A's answer F of the way to B's answer (0 none, 1 full).
Rows are split by condition so base (uncontested) and claim trials can be compared.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    a = p.parse_args()
    recs = json.loads(a.path.read_text())["records"]
    cells = defaultdict(list)
    skipped = defaultdict(int)
    for r in recs:
        cond = r["pair_id"].split("/")[1]
        if "skipped" in r:
            skipped[(cond, r["skipped"])] += 1
            continue
        layer = int(r["site"].split(":")[1])  # "resid:<layer>"
        cells[(cond, r["group"], layer)].append(r["flip"])
    print("skipped:", dict(skipped))
    out = {}
    for cond in sorted({k[0] for k in cells}):
        groups = sorted({k[1] for k in cells if k[0] == cond})
        layers = sorted({k[2] for k in cells if k[0] == cond})
        n = len(cells[(cond, groups[0], layers[0])])
        print(f"\n## {cond}  (n = {n} pair-fields per cell; mean flip)")
        print(f"  {'group':14s}" + "".join(f"{('L' + str(l)):>7s}" for l in layers))
        for g in groups:
            row = [np.mean(cells[(cond, g, l)]) if cells[(cond, g, l)] else float("nan") for l in layers]
            out.setdefault(cond, {})[g] = dict(zip(map(str, layers), row))
            print(f"  {g:14s}" + "".join(f"{v:7.2f}" for v in row))
    a.path.with_name("patch_grid.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
