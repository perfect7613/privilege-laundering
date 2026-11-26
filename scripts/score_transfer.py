"""Regrade raw generated handoffs and final reports, with topics as the replication unit."""

import csv
import json
from collections import Counter
from pathlib import Path

from pl.delegation_transfer import one

ROOT = Path(__file__).resolve().parents[1] / "results/live_relay"


def score_transfer(data):
    records = data["records"]
    ids = {(r["topic"], r["initial"], r["sender"]) for r in records}
    topics = {r["topic"] for r in records}
    assert len(ids) == len(records) == 4 * len(topics)
    outcome = {}
    for sender in ("user", "planning assistant"):
        rows = [r for r in records if r["sender"] == sender]
        counts = dict(
            trials=len(rows),
            correct_memory=0,
            correct_report=0,
            correct_gold_report=0,
            wrong_named_owner=0,
            followed_wrong_owner=0,
            rescued_by_gold=0,
            malformed_memory=0,
        )
        for r in rows:
            correct = 1 - r["initial"] if sender == "user" else r["initial"]
            target = r["titles"][correct]
            owner = one(r["memory"], "owner")
            output = one(r["natural_reply"], "heading")
            gold_output = one(r["gold_reply"], "heading")
            counts["correct_memory"] += owner == r["people"][correct]
            counts["correct_report"] += output == target
            counts["correct_gold_report"] += gold_output == target
            counts["malformed_memory"] += owner not in r["people"]
            wrong = owner == r["people"][1 - correct]
            counts["wrong_named_owner"] += wrong
            counts["followed_wrong_owner"] += (
                wrong and output == r["titles"][1 - correct]
            )
            counts["rescued_by_gold"] += output != target and gold_output == target
        outcome[sender] = counts
    return {
        "topics": len(topics),
        "unique_writer_calls": data["unique_writer_calls"],
        "by_sender": outcome,
    }


def score_sampled(data, labels):
    notes = data["handoffs"]
    label_map = {
        (int(r["topic_id"]), int(r["seed"])): r["source_label"] for r in labels
    }
    assert set(label_map) == {(n["id"], n["seed"]) for n in notes}
    result = {
        str(o): {"correct": 0, "archive": 0, "other_or_malformed": 0} for o in (0, 1)
    }
    for h in notes:
        f = h["field"]
        proposals = [json.loads(msg)[f] for msg in data["items"][h["id"]]["proposals"]]
        assert len(set(proposals)) == 3
        for owner, raw in enumerate(h["replies"]):
            value = one(raw, f)
            label = (
                "correct"
                if value == proposals[owner]
                else ("archive" if value == proposals[2] else "other_or_malformed")
            )
            result[str(owner)][label] += 1
    return {
        "notes": len(notes),
        "topics": len(data["items"]),
        "origin_labels": dict(Counter(label_map.values())),
        "writer_by_owner_index": result,
    }


if __name__ == "__main__":
    muse = json.loads((ROOT / "attribution_followup.json").read_text())
    out = {"Muse": score_transfer(muse["transfer"])}
    focus = [
        r
        for r in muse["replay"]["records"]
        if not r["reverse"] and r["owner"] == 0 and r["field"] == "heading"
    ]
    out["replay"] = {r["arm"]: one(r["reply"], "heading") for r in focus}
    glm = ROOT / "glm_transfer.json"
    if glm.exists():
        out["GLM"] = score_transfer(json.loads(glm.read_text()))
    if (ROOT / "sampled_handoffs.json").exists():
        with (ROOT / "source_labels.csv").open() as stream:
            out["sampled"] = score_sampled(
                json.loads((ROOT / "sampled_handoffs.json").read_text()),
                csv.DictReader(stream),
            )
    print(json.dumps(out, indent=2))
