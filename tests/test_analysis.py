from pl.analysis import routing_scores, selectivity, top_heads


def test_routing_and_top_heads():
    recs = [dict(routing={"heading": {"3": {"owner": [0.5, 0.1], "other": [0.1, 0.1]}},
                          "statistic": {"3": {"owner": [0.4, 0.0], "other": [0.0, 0.2]}}})]
    scores = routing_scores(recs)
    assert scores[(3, 0)] > scores[(3, 1)]
    assert top_heads(scores, 1) == {3: (0,)}


def test_selectivity_pairs_fields():
    recs = []
    for pid in ("a", "b", "c"):
        recs.append(dict(pair_id=pid, field="heading", site="resid:5", group="proposal/P/heading", flip=0.9))
        recs.append(dict(pair_id=pid, field="statistic", site="resid:5", group="proposal/P/heading", flip=0.1))
    row = selectivity(recs)[0]
    assert row["target_field"] == "heading"
    assert abs(row["selectivity"]["mean"] - 0.8) < 1e-9
