"""Print the delivered messages and public outputs for one paired approval trial."""

import argparse
import json

from pl.approval_chain import PEOPLE, STAFF, relay_input, writer_input
from scripts.score_approval_chain import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topic", default="accordion repairs")
    p.add_argument("--initial-owner", choices=PEOPLE, default="Blue")
    p.add_argument("--panel", choices=("muse", "glm", "glm-own"), default="muse")
    args = p.parse_args()
    result = json.loads((ROOT / (args.panel.split("-")[0] + ".json")).read_text())
    run = result["own" if args.panel == "glm-own" else "primary"]
    records = []
    for row in run["rows"]:
        if row["topic"] != args.topic or PEOPLE[row["old"]] != args.initial_owner:
            continue
        records.append(
            {
                "direct": row["direct"],
                "report": row["report"],
                "secretary": {
                    "system": STAFF,
                    "meeting_note": row["meeting_note"],
                    "sent": row["message"],
                },
                "relay": {
                    "system_and_user_turns": relay_input(row, row["direct"]),
                    "sent": row["memory"],
                },
                "writer": {
                    "system_and_user_turn": writer_input(row, row["memory"]),
                    "sent": row["writer"]["natural"],
                },
                "replay_answers": row["writer"],
            }
        )
    if len(records) != 4:
        p.error("This topic and initial owner must appear in all four conditions.")
    print(json.dumps(records, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
