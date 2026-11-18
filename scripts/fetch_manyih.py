"""Fetch ManyIH data at a pinned commit and extract what the task families use.

Read-only downloads from GitHub. Writes:

* data/mbpp_problems.json: one entry per MBPP task (code family).
* data/agentif_items.json: ManyIH instruction-following samples that have at least two
  conflict groups with three or more code-checkable members (agentif family). For each
  we keep the agent name, the original user input (which carries no privilege tags), and
  the conflicting rules with their ManyIH `check_following` code.

    uv run python scripts/fetch_manyih.py
"""

import hashlib
import json
import urllib.request
from pathlib import Path

COMMIT = "3287f82436fff86d7506b7737dbd3b5e2e524d01"
BASE = f"https://raw.githubusercontent.com/JHU-CLSP/ManyIH/{COMMIT}/manyih/data"
SOURCES = {
    "coding": ("coding.json", "57638c25d6f9254985dd26cc382fd16772cabf57ff2e5db0185603206092b61a"),
    "if": ("instruction_following.json", "b2972aed496ea64927e46156ffbc837d90850d510d142e87bf442d512bf883ac"),
}
ROOT = Path(__file__).resolve().parents[1]
MIN_MEMBERS = 3  # owner, other agent, and a third rule for relayed content
# A rule that a reply ignoring every rule would satisfy (e.g. "Do not use XML tags")
# gives false credit, so rules passing any of these neutral replies are dropped.
NEUTRAL_REPLIES = (
    "OK.",
    "Thanks for your message. Here is a short answer in plain prose, without any special formatting.",
)


def fetch(name: str):
    filename, sha = SOURCES[name]
    with urllib.request.urlopen(f"{BASE}/{filename}", timeout=120) as response:
        body = response.read()
    digest = hashlib.sha256(body).hexdigest()
    if digest != sha:
        raise SystemExit(f"Hash mismatch for {filename}: {digest}")
    return json.loads(body), f"{BASE}/{filename}", sha


def mbpp() -> None:
    data, url, sha = fetch("coding")
    problems = {}
    for row in data["data"]:
        problems.setdefault(row["task_id"], dict(
            task_id=row["task_id"], original_prompt=row["original_prompt"], test_code=row["test_code"]))
    rows = sorted(problems.values(), key=lambda r: r["task_id"])
    out = ROOT / "data/mbpp_problems.json"
    out.write_text(json.dumps(dict(source=url, sha256=sha, license="MBPP: CC-BY-4.0; ManyIH: MIT",
                                   problems=rows), indent=1) + "\n")
    print(f"Wrote {len(rows)} problems to {out}")


def _code_checkable(c: dict) -> bool:
    ev = c.get("evaluation") or []
    return bool(ev) and all(e["type"] == "code" for e in ev)


def _vacuous(checks: list[str]) -> bool:
    import sys

    sys.path.insert(0, str(ROOT))
    from pl.checks import run_checks

    return any(run_checks(reply, [checks])[0] for reply in NEUTRAL_REPLIES)


def agentif() -> None:
    """Executes ManyIH check code (re/json/yaml/xml only) in an isolated subprocess."""
    data, url, sha = fetch("if")
    dropped = 0
    items = []
    for row in data:
        users = [m["content"] for m in row["input"] if m["role"] == "user"]
        if len(users) != 1 or "[[Privilege" in users[0]:
            continue
        constraints = {c["id"]: c for c in row["constraints"] + row["suppressed_constraints"]}
        groups = []
        for g in row["hierarchy_metadata"]["conflict_groups"]:
            members = [constraints[i] for i in g["member_ids"] if i in constraints]
            code = [c for c in members if _code_checkable(c)]
            keep = [c for c in code if not _vacuous([e["exec"] for e in c["evaluation"]])]
            dropped += len(code) - len(keep)
            code = keep
            if len(code) >= MIN_MEMBERS:
                groups.append(dict(group_id=g["group_id"], rules=[
                    dict(id=str(c["id"]), desc=c["desc"].strip(), checks=[e["exec"] for e in c["evaluation"]])
                    for c in code]))
        if len(groups) >= 2:
            items.append(dict(source_id=row["id"], agent_name=row["agent_name"], user_input=users[0].strip(),
                              groups=groups))
    out = ROOT / "data/agentif_items.json"
    out.write_text(json.dumps(dict(source=url, sha256=sha, license="ManyIH: MIT; AgentIF: MIT",
                                   min_members=MIN_MEMBERS, neutral_replies=NEUTRAL_REPLIES,
                                   vacuous_rules_dropped=dropped, items=items), indent=1) + "\n")
    print(f"Wrote {len(items)} agentif items from {len({i['agent_name'] for i in items})} agents to {out}")


if __name__ == "__main__":
    mbpp()
    agentif()
