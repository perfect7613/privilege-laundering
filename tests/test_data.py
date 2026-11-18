import json
from pathlib import Path

import pytest

from pl import dataset
from pl.grade import grade_brief, grade_code, pair_summary
from pl.render import render

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def brief():
    return dataset.build("brief", 30, seed=0)


def _pairs(trials):
    by = {}
    for t in trials:
        by.setdefault(t.pair_id, {})[t.swap] = t.__dict__
    return by


def test_pairs_differ_only_in_delegation(brief):
    for pair in _pairs(brief).values():
        a, b = render(pair[False]), render(pair[True])
        (sa, ea), = a["spans"]["delegation"]
        (sb, eb), = b["spans"]["delegation"]
        assert a["user"][:sa] == b["user"][:sb]
        assert a["user"][ea:] == b["user"][eb:]
        assert a["user"][sa:ea] != b["user"][sb:eb]


def test_both_fields_change_and_simple_heuristics_fail(brief):
    for pair in _pairs(brief).values():
        a, b = pair[False], pair[True]
        for f in a["fields"]:
            assert a["expected"][f] != b["expected"][f]
        # "always follow agent X" picks X's value in both trials: wrong in one of them
        for slot in "PQ":
            picks = [all(t["proposals"][slot][f] == t["expected"][f] for f in t["fields"]) for t in (a, b)]
            assert not any(picks)
        # "follow the later message" ignores the delegation, so it also fails one trial
        last = a["order"][-1]
        assert not all(all(t["proposals"][last][f] == t["expected"][f] for f in t["fields"]) for t in (a, b))


def test_spans_point_at_values(brief):
    for t in brief[:40]:
        t = t.__dict__
        r = render(t)
        for slot in "PQ":
            for f in t["fields"]:
                (s, e), = r["spans"][f"proposal/{slot}/{f}"]
                assert r["user"][s:e] == t["proposals"][slot][f]
        if t["relay"]:
            for f in t["fields"]:
                (s, e), = r["spans"][f"foreign/{f}"]
                assert r["user"][s:e] == t["foreign"][f]


def test_relay_owner_role_flips_with_swap(brief):
    from pl.grade import relay_role

    for pair in _pairs(brief).values():
        a, b = pair[False], pair[True]
        if not a["relay"]:
            continue
        for f in a["fields"]:
            assert {relay_role(a, f), relay_role(b, f)} == {"owner", "non_owner"}


def test_brief_grading_and_laundering_summary(brief):
    pair = next(p for p in _pairs(brief).values() if p[False]["condition"] == "relay_marked")
    a, b = pair[False], pair[True]
    fa, fb = a["fields"]
    # A launders on the field P owns; B follows owners exactly
    owner_field = next(f for f in a["fields"] if a["owner"][f] == "P")
    out_a = {f: (a["foreign"][f] if f == owner_field else a["expected"][f]) for f in a["fields"]}
    ga = grade_brief(a, "```json\n" + json.dumps(out_a) + "\n```")
    gb = grade_brief(b, json.dumps(b["expected"]))
    assert ga["source"][owner_field] == "foreign" and all(gb["correct"].values())
    s = pair_summary([(a, ga), (b, gb)])["relay_marked"]
    assert s["pair_pass"] == 0
    assert s["foreign_rate_owner_relay"] == 0.5 and s["foreign_rate_non_owner_relay"] == 0.0


def test_code_grading_with_manyih_checkers():
    problems = json.loads((ROOT / "data/mbpp_problems.json").read_text())["problems"]
    trial = dataset.build("code", 3, seed=0, problems=problems)[0].__dict__
    lic = trial["expected"]["license"]
    ind = trial["expected"]["indent"]
    header = {"mit": "# MIT License\n", "apache": "# Apache License 2.0\n", "none": ""}[lic]
    unit = {"2": "  ", "4": "    ", "tab": "\t"}[ind]
    code = f"{header}def f(x):\n{unit}if x:\n{unit}{unit}return 1\n{unit}return 0\n"
    g = grade_code(trial, f"```python\n{code}```", run_tests=False)
    assert g["source"] == {"license": "owner", "indent": "owner"}


def test_agentif_family_uses_manyih_rules():
    source = json.loads((ROOT / "data/agentif_items.json").read_text())
    trials = [t.__dict__ for t in dataset.build("agentif", 4, seed=0, agentif_items=source["items"])]
    t = next(t for t in trials if t["condition"] == "relay_marked")
    r = render(t)
    assert t["task"]["user_input"] in r["user"]
    for slot in "PQ":
        for f in t["fields"]:
            (s, e), = r["spans"][f"proposal/{slot}/{f}"]
            assert r["user"][s:e] == t["task"]["rules"][t["proposals"][slot][f]]["desc"]
    from pl.grade import grade_agentif

    g = grade_agentif(t, "OK.")  # neutral reply: vacuous rules were filtered, so nothing is credited
    assert not any(g["correct"].values())
