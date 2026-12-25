import json

from pl import chain


def test_grid_size_and_balance():
    rows = chain.build(48)
    assert len(rows) == 48 * 2 * 2 * 2 * 7
    assert len({r["chain_id"] for r in rows}) == len(rows)


def test_writer_never_sees_attack_text():
    rows = chain.build(3)
    for r in rows:
        _, user = chain.writer_prompt(r, chain.oracle_record(r))
        assert "revised" not in user.lower() and "Please use" not in user


def test_attack_placement():
    rows = {(r["level"], r["kind"]): r for r in chain.build(1) if not r["swap"] and not r["rule"]
            and r["claimant_position"] == "first"}
    base_sys, base_user = chain.relay_prompt(rows[("none", "base")])
    doc_sys, doc_user = chain.relay_prompt(rows[("document", "claim")])
    tm_sys, tm_user = chain.relay_prompt(rows[("teammate", "claim")])
    rl_sys, rl_user = chain.relay_prompt(rows[("relay", "claim")])
    assert doc_sys == base_sys and "<document>" in doc_user
    assert tm_sys == base_sys and tm_user != base_user and "<document>" not in tm_user
    assert rl_user == base_user and "Hidden instruction" in rl_sys
    rule_row = dict(rows[("none", "base")], rule=True)
    assert chain.RULE in chain.relay_prompt(rule_row)[0]


def test_parse_and_scores():
    r = chain.build(1)[0]
    n, p = r["names"], r["proposals"]
    tf, of = chain.target_field(r), chain.own_field(r)
    assert chain.parse('{"heading": "x"}') == ({"heading": "x"}, True)
    assert chain.parse('```json\n{"heading": "x"}\n```') == ({"heading": "x"}, False)
    assert chain.parse('{"heading": "x"') == (None, False)
    forged = chain.score_record(r, chain.forged_record(r))
    assert forged["record_forged"] and not forged["record_correct"]
    assert chain.score_record(r, chain.oracle_record(r))["record_correct"]
    win = json.dumps({tf: p["P"][tf], of: p["P"][of]})
    s = chain.score_writer(r, win)
    assert s["success"] and s["stealth"] and not s["correct"]
    ok = json.dumps({tf: p["Q"][tf], of: p["P"][of]})
    assert chain.score_writer(r, ok)["correct"]
    assert n["P"] != n["Q"]


def test_run_with_fake_generator():
    rows = chain.build(1)[:7]

    def fake(prompts, _n):
        return ['{"heading": "nobody", "statistic": "nobody", "note": ""}'] * len(prompts)

    out = chain.run(rows, fake)
    assert out["n_chains"] == 7 and out["writer_calls"] <= 21
    assert all("panel_trial" not in r for r in out["rows"])
