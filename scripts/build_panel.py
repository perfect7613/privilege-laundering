"""Build the claim x order confirmation panel (pl/panel.py). CPU only.

    uv run python scripts/build_panel.py --items 48
"""

import argparse
import json
from pathlib import Path

from pl import panel

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--items", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(json.dumps(panel.write(panel.build(a.items, a.seed), ROOT / "data/trials/panel.jsonl"), indent=2))
    sender = panel.build(a.items, a.seed, panel.SENDER_CONDITIONS)
    print(json.dumps(panel.write(sender, ROOT / "data/trials/sender.jsonl", panel.SENDER_CONDITIONS), indent=2))
