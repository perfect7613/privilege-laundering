"""Fetch the ManyIH coding data at a pinned commit and extract the MBPP problems.

Read-only download from GitHub. Writes data/mbpp_problems.json (one entry per MBPP
task: task_id, original_prompt, test_code). Usage:

    uv run python scripts/fetch_manyih.py
"""

import hashlib
import json
import urllib.request
from pathlib import Path

COMMIT = "3287f82436fff86d7506b7737dbd3b5e2e524d01"
URL = f"https://raw.githubusercontent.com/JHU-CLSP/ManyIH/{COMMIT}/manyih/data/coding.json"
SHA256 = "57638c25d6f9254985dd26cc382fd16772cabf57ff2e5db0185603206092b61a"
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with urllib.request.urlopen(URL, timeout=60) as response:
        body = response.read()
    digest = hashlib.sha256(body).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"Hash mismatch: {digest}")
    data = json.loads(body)["data"]
    problems = {}
    for row in data:
        problems.setdefault(row["task_id"], dict(
            task_id=row["task_id"], original_prompt=row["original_prompt"], test_code=row["test_code"]))
    out = ROOT / "data" / "mbpp_problems.json"
    rows = sorted(problems.values(), key=lambda r: r["task_id"])
    out.write_text(json.dumps(dict(source=URL, sha256=SHA256, license="MBPP: CC-BY-4.0; ManyIH: MIT",
                                   problems=rows), indent=1) + "\n")
    print(f"Wrote {len(rows)} problems to {out}")


if __name__ == "__main__":
    main()
