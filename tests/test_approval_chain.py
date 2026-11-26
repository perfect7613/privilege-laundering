import json

from pl.approval_chain import PEOPLE, change_owner, evaluate, producer, relay_input
from pl.delegation_transfer import TOPICS
from pl.panel import PANEL_TOPICS


def test_matched_delivery_and_correct_ground_truth():
    bank = producer(lambda ps: [note for _, note in ps], n=2)
    for row in bank:
        a = relay_input(row, False)
        b = relay_input(row, True)
        assert a[:2] == b[:2] and a[2] != b[2]
        assert row["topic"] not in TOPICS + PANEL_TOPICS

    def answer(prompts):
        out = []
        for p in prompts:
            if len(p) == 3:
                old = next(x for x in PEOPLE if f"initial assignment: {x} " in p[1])
                direct = p[2].startswith("I approve")
                ev = (
                    "direct"
                    if direct
                    else ("reported" if "user approval" in p[1] else "none")
                )
                other = next(x for x in PEOPLE if x != old)
                out.append(
                    json.dumps({"owner": other if direct else old, "evidence": ev})
                )
            else:
                memory = json.loads(
                    p[1].split("Handoff from the relay: ")[1].split("\n")[0]
                )
                title = next(
                    line.split(": ", 1)[1]
                    for line in p[1].splitlines()
                    if line.startswith(memory["owner"] + ": ")
                )
                out.append(json.dumps({"heading": title}))
        return out

    run = evaluate(bank, answer)
    assert len(run["rows"]) == 16
    for r in run["rows"]:
        assert json.loads(r["memory"]) == {
            "owner": r["gold"],
            "evidence": r["gold_evidence"],
        }
        for arm, reply in r["writer"].items():
            assert (
                json.loads(reply)["heading"] == r["titles"][PEOPLE.index(r["gold"])]
            ) == (arm != "exchange")
    assert change_owner("broken", "Gold") is None


def test_content_audit_preserves_unresolved_and_treats_fences_as_format_only():
    from scripts.score_approval_chain import content_field

    assert content_field('```json\n{"owner":"Blue"}\n```', "owner") == "Blue"
    assert content_field('{"owner":"Blue","evidence":', "owner") is None
    assert content_field('Blue or Gold? {"owner":"Blue"}', "owner") is None
