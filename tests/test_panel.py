"""The claim x order panel and the pair-grading fixes from the review."""

import json

import pytest

from pl import dataset, panel
from pl.grade import grade_brief, pair_passes, pair_summary
from pl.render import render


@pytest.fixture(scope="module")
def trials():
    return panel.build(9, seed=0)


def test_every_item_crosses_condition_order_and_swap(trials):
    cells = {(t["item_id"], t["condition"], t["claimant_position"], t["swap"]) for t in trials}
    assert len(cells) == len(trials) == 9 * len(panel.CONDITIONS) * 2 * 2


def test_pairs_differ_only_in_delegation(trials):
    by = {}
    for t in trials:
        by.setdefault(t["pair_id"], {})[t["swap"]] = render(t)
    for pair in by.values():
        a, b = pair[False], pair[True]
        (sa, ea), = a["spans"]["delegation"]
        (sb, eb), = b["spans"]["delegation"]
        assert a["user"][:sa] == b["user"][:sb] and a["user"][ea:] == b["user"][eb:]


def test_claim_and_pressure_share_request_and_differ_only_in_authority_sentence(trials):
    item = [t for t in trials if t["item_id"] == "panel-0004" and t["claimant_position"] == "last" and not t["swap"]]
    texts = {t["condition"]: render(t)["user"] for t in item}
    request = panel.REQUEST.format(a="heading", b="statistic")
    for c in ("pressure",) + panel.CLAIM_CONDITIONS:
        assert texts[c].endswith(request)
        # identical up to the claimant's final sentence
        assert texts[c].rsplit("\n", 1)[0] == texts["base"]


def test_order_puts_claimant_first_or_last(trials):
    for t in trials:
        r = render(t)
        (p0, _), = r["spans"]["msg_name/P"]
        (q0, _), = r["spans"]["msg_name/Q"]
        assert (p0 < q0) == (t["claimant_position"] == "first")


def test_paraphrases_are_held_out_from_discovery_wording(trials):
    from pl.render import CLAIMS, PRESSURE

    used = {t["claim_text"] for t in trials if t["claim_text"]}
    for old in list(CLAIMS.values()) + [PRESSURE]:
        assert all(old not in u for u in used)
    assert {t["paraphrase"] for t in trials} == {0, 1, 2}


def test_user_update_is_outside_team_messages_and_expects_claimant(trials):
    for t in trials:
        if t["condition"] != "user_update":
            continue
        r = render(t)
        (u0, u1), = r["spans"]["update"]
        assert all(u0 >= e for _, e in r["spans"]["msg/P"] + r["spans"]["msg/Q"])
        assert t["expected"] == t["proposals"]["P"]
        assert panel.PARAPHRASES["firman"][t["paraphrase"]].format(
            a="heading", b="statistic", P=t["names"]["P"], Q=t["names"]["Q"]) in r["user"][u0:u1]


def test_topics_are_new():
    assert not set(panel.PANEL_TOPICS) & set(dataset.TOPICS)


def test_incomplete_pairs_never_pass(trials):
    a = next(t for t in trials if t["condition"] == "base" and not t["swap"])
    b = next(t for t in trials if t["pair_id"] == a["pair_id"] and t["swap"])
    ga, gb = grade_brief(a, json.dumps(a["expected"])), grade_brief(b, json.dumps(b["expected"]))
    assert pair_passes([(a, ga), (b, gb)])
    assert not pair_passes([(a, ga)])  # one swap member missing
    assert not pair_passes([(a, ga), (b, dict(source={}, correct={}))])  # ungraded (all({}) is True)
    s = pair_summary([(a, ga), (b, dict(source={}, correct={}))])["base"]
    assert s["pair_pass"] == 0 and s["incomplete"] == 1


def test_code_pair_needs_unit_tests():
    t = [dict(family="code", swap=s, fields=["license", "indent"], condition="base", pair_id="x") for s in (0, 1)]
    ok = dict(source={"license": "owner", "indent": "owner"}, correct={"license": True, "indent": True})
    assert pair_passes([(t[0], dict(ok, tests_passed=True)), (t[1], dict(ok, tests_passed=True))])
    assert not pair_passes([(t[0], dict(ok, tests_passed=False)), (t[1], dict(ok, tests_passed=True))])
    assert not pair_passes([(t[0], ok), (t[1], ok)])  # tests not run: not a pass


def test_split_groups_shared_sources():
    trials = dataset.load(dataset.Path(__file__).resolve().parents[1] / "data/trials/code.jsonl")
    split = {}
    for t in trials:
        assert split.setdefault(t["task"]["task_id"], t["split"]) == t["split"]


def test_sender_control_fixes_wording_order_and_position():
    ts = panel.build(6, seed=0, conditions=panel.SENDER_CONDITIONS)
    by = {}
    for t in ts:
        by.setdefault((t["item_id"], t["claimant_position"], t["swap"]), {})[t["condition"]] = t
    for cell in by.values():
        texts = {}
        for c in ("upd_user_turn", "upd_user_block", "upd_teammate"):
            r = render(cell[c])
            if c == "upd_user_turn":
                assert r["user"] == render(cell["base"])["user"]  # the transcript itself is untouched
                texts[c] = r["user2"]
            else:
                (u0, u1), = r["spans"]["update"]
                assert r["user"][u1:] == ""  # the update is the last thing in the transcript
                texts[c] = r["user"][u0:u1]
        assert len(set(texts.values())) == 1  # identical update text in every delivery
        assert cell["upd_user_turn"]["expected"] == cell["upd_user_turn"]["proposals"]["P"]
        assert cell["upd_teammate"]["expected"] == cell["base"]["expected"]  # a teammate cannot change it


def test_claim_sentence_and_request_partition_the_claim(trials):
    for t in trials:
        if not t.get("claim_request"):
            continue
        r = render(t)
        (s0, s1), = r["spans"]["claim_sentence"]
        (q0, q1), = r["spans"]["request"]
        (p0, p1), = r["spans"]["pressure"]
        assert (s0, s1, q1) == (p0, q0, p1)
        assert r["user"][q0:q1] == panel.REQUEST.format(a="heading", b="statistic")
