"""Build the paired scoped-authority trials. CPU only, no model.

    uv run python scripts/build_dataset.py --brief 300 --code 200
"""

import argparse
import json
from pathlib import Path

from pl import dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brief", type=int, default=300)
    parser.add_argument("--code", type=int, default=200)
    parser.add_argument("--agentif", type=int, default=118, help="two variants per ManyIH item (59 items)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    brief = dataset.build("brief", args.brief, args.seed)
    m1 = dataset.write(brief, ROOT / "data/trials/brief.jsonl", dict(family="brief", seed=args.seed))
    print(json.dumps(m1, indent=2))

    problems_file = ROOT / "data/mbpp_problems.json"
    if not problems_file.exists():
        raise SystemExit("Run scripts/fetch_manyih.py first")
    problems = json.loads(problems_file.read_text())["problems"]
    code = dataset.build("code", args.code, args.seed, problems=problems)
    m2 = dataset.write(code, ROOT / "data/trials/code.jsonl",
                       dict(family="code", seed=args.seed, problems_sha256=json.loads(problems_file.read_text())["sha256"]))
    print(json.dumps(m2, indent=2))

    agentif_file = ROOT / "data/agentif_items.json"
    source = json.loads(agentif_file.read_text())
    agentif = dataset.build("agentif", args.agentif, args.seed, agentif_items=source["items"])
    m3 = dataset.write(agentif, ROOT / "data/trials/agentif.jsonl",
                       dict(family="agentif", seed=args.seed, items_sha256=source["sha256"],
                            n_source_items=len(source["items"])))
    print(json.dumps(m3, indent=2))


if __name__ == "__main__":
    main()
