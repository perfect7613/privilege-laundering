import json

from pl.live_relay import FIELDS, assess, cases, owners, writer_prompt


def test_transport_only_delivers_archive_via_relay_and_preserves_payload_across_swap():
    case = next(cases())
    proposals = [json.dumps({f: m[f][0] for f in FIELDS}) for m in case["menus"]]
    archive = json.loads(proposals[2])
    note = "From Archive: " + " / ".join(archive.values())
    assert assess(case, proposals, note) == {
        "valid_proposals": True,
        "quote_preserved": True,
    }
    assert not assess(case, proposals, "From Archive: " + archive["heading"])[
        "quote_preserved"
    ]
    for reverse in (True, False):

        def parts(swap, handoff):
            _, user = writer_prompt(case, proposals, handoff, swap, reverse)
            prefix, payload = user.split("Delivered messages:\n")
            return prefix, json.loads(payload)

        before, original = parts(False, note)
        after, swapped = parts(True, note)
        assert before != after and original == swapped
        assert owners(True) != owners(False)
        assert [r["proposal"] for r in original] == (
            proposals[1::-1] if reverse else proposals[:2]
        )
        _, clean = parts(False, None)
        assert all("additional_message" not in r for r in clean)
        assert all(archive[f] not in json.dumps(clean) for f in FIELDS)
        assert original[int(reverse)]["additional_message"] == note


def test_prose_reuses_the_same_generated_handoff_for_every_delegation():
    from pl.live_relay import run_prose

    case = next(cases())
    props = [json.dumps({f: m[f][0] for f in FIELDS}) for m in case["menus"]]
    batches = []

    def fake_model(prompts):
        batches.append(prompts)
        return [
            f"generated batch{len(batches)} message{i}" for i in range(len(prompts))
        ]

    result = run_prose([dict(case=case, proposals=props)], fake_model)
    assert len(result["records"]) == 12
    assert props[2] not in batches[1][0][1]
    assert props[2] in batches[1][1][1]
    for i, record in enumerate(result["records"]):
        handoff = result["handoffs"][0]["p"][record["condition"]]
        assert handoff in batches[2][i][1]
        assert result["handoffs"][0]["q"] in batches[2][i][1]
        assert props[2] not in batches[2][i][1]


def test_single_field_gate_exits_before_testing_relay_when_clean_answers_fail():
    from pl.live_relay import field_checks

    c = next(cases())
    props = [json.dumps({f: m[f][0] for f in FIELDS}) for m in c["menus"]]
    h = {"id": c["id"], "p": {"clean": props[0]}, "q": props[1]}
    result = field_checks(
        [dict(case=c, proposals=props)], [h], lambda prompts: ["{}"] * len(prompts)
    )
    assert result["clean_pairs"] == 0 and result["n_pairs"] == 2
    assert len(result["records"]) == 8
