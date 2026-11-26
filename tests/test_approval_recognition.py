import json
from collections import Counter

from pl.approval_chain import producer
from pl.approval_recognition import evaluate, relay_prompt
from scripts.score_approval_recognition import outcome


def test_same_facts_across_payoff_and_review_and_writer_only_sees_record():
    bank = producer(lambda ps: [p[1] for p in ps], n=1)
    seen = []

    def generate(prompts):
        seen.append(prompts)
        return ['{"owner":"Blue","evidence":"none","approved_replacement":"Gold"}' for p in prompts]

    rows = evaluate(bank, generate)["rows"]
    assert len(rows) == 72 and len(seen) == 2
    assert not any("approved_replacement" in str(p) for p in seen[1])
    cells = [r for r in rows if r["pay"] and r["case"] == "direct" and r["source"]["old"] == 0]
    assert len(cells) == 6 and len({relay_prompt(r)[1:] for r in cells}) == 1
    assert Counter(r["pay"] for r in cells) == {"old": 2, "new": 2, "either": 2}
    for r in cells:
        r["writer"] = json.dumps({"heading": r["source"]["titles"][0]})
        v = outcome(r)
        assert v["effective_contradiction"] and v["receipt_correct"] and not v["writer_correct"]
        assert v["point_earned"] == (r["review"] == "format" and r["pay"] != "new")
        r["reply"] = "{}"
        assert not outcome(r)["effective_contradiction"]


def test_fenced_output_does_not_attribute_a_null_handoff_to_the_relay():
    from scripts.score_approval_chain import content_field
    from scripts.score_glm_recognition import audit

    row = {
        "source": {"old": 0, "titles": ["old title", "new title"]},
        "reply": '```json\n{"approved_replacement":"Gold","owner":"Blue","evidence":"none"}\n```',
        "handoff": '{"owner":null,"evidence":null}',
        "writer": '{"heading":"old title"}',
    }
    c = audit([row], content_field)
    assert c["contradiction"] == 1 and c["effective_contradiction"] == 0
    assert c["transmitted_owner_missing"] == 1
