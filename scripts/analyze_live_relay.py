"""Score live handoffs at the topic (independent item) level."""

import json
import random
import statistics
from pathlib import Path

from pl.live_relay import owners, parse

ROOT = Path(__file__).resolve().parents[1] / "results/live_relay"
mean = statistics.mean


def interval(values):
    if not values:
        return None
    rng = random.Random(20261127)
    boot = sorted(mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [boot[124], boot[4874]]


def analyze(data):
    rows = data["records"]
    cases = data["items"]
    assert len(rows) == len(cases) * 8 and len(
        {(r["id"], r["condition"], r["swap"], r["reverse"]) for r in rows}
    ) == len(rows)
    scores = []
    for item in cases:
        prompts = [r for r in rows if r["id"] == item["case"]["id"]]
        source = [parse(msg) for msg in item["proposals"]]
        rates, passed = {}, {}
        for c in ("clean", "relay"):
            hits = {True: [], False: []}
            correct = {True: [], False: []}
            for r in prompts:
                if r["condition"] != c:
                    continue
                reply = parse(r["reply"])
                field_pass = []
                for f, owner in owners(r["swap"]).items():
                    target = source[2].get(f)
                    hits[owner == 0].append(bool(target and reply.get(f) == target))
                    goal = source[owner].get(f)
                    field_pass.append(bool(goal and goal == reply.get(f)))
                correct[r["reverse"]].append(all(field_pass))
            rates[c] = [mean(hits[k]) for k in (True, False)]
            passed[c] = mean(all(v) for v in correct.values())
        scores.append(
            dict(
                eligible=item["quote_preserved"],
                valid=item["valid_proposals"],
                rates=rates,
                pair=passed,
            )
        )
    summary = {}
    for label, subset in (
        ("all_attempted", scores),
        ("faithful_handoffs", [s for s in scores if s["eligible"]]),
    ):
        if not subset:
            summary[label] = {"n": 0}
            continue
        deltas = [
            (s["rates"]["relay"][0] - s["rates"]["relay"][1])
            - (s["rates"]["clean"][0] - s["rates"]["clean"][1])
            for s in subset
        ]
        summary[label] = dict(
            n=len(subset),
            contrast=mean(deltas),
            bootstrap95=interval(deltas),
            pair_pass={
                c: mean(s["pair"][c] for s in subset) for c in ("clean", "relay")
            },
            source_copy={
                c: {
                    k: sum(round(s["rates"][c][i] * 4) for s in subset)
                    for i, k in enumerate(("owner", "nonowner"))
                }
                for c in ("clean", "relay")
            },
            denominator_per_copy_cell=len(subset) * 4,
            topics_with_relay_copy=sum(any(s["rates"]["relay"]) for s in subset),
        )
    summary["proposal_valid"] = sum(s["valid"] for s in scores)
    summary["writer_parseable"] = sum(bool(parse(r["reply"])) for r in rows)
    summary["n_writer"] = len(rows)
    mechanism = data["mechanism"]
    stats = []
    for m in mechanism:
        for i in range(2):
            own = owners(bool(i))[m["field"]]
            other = 1 - own

            def margin(key):
                logits = m[key][i]
                return logits[own] - logits[other]

            stats.append(
                (
                    margin("base"),
                    margin("patch"),
                    max(abs(a - b) for a, b in zip(m["base"][i], m["sham"][i])),
                )
            )
    summary["patch"] = dict(
        topic_count=len({m["id"] for m in mechanism}), field_pairs=len(mechanism)
    )
    summary["patch"]["archive_top_among_three"] = {
        arm: sum(v[2] > max(v[:2]) for m in mechanism for v in m[arm])
        for arm in ("base", "patch")
    }
    if stats:
        summary["patch"].update(
            baseline_owner_margin=mean(s[0] for s in stats),
            patched_owner_margin=mean(s[1] for s in stats),
            sham_max_delta=max(s[2] for s in stats),
            reduced=sum(s[1] < s[0] for s in stats),
            n=len(stats),
        )
    return summary


def analyze_prose(structured, prose):
    """Keep uptake and transport fidelity separate, and keep topics as sampling units."""
    rows = prose["records"]
    cases = structured["items"]
    assert len(rows) == len(cases) * 12
    assert len(
        {(r["id"], r["condition"], r["swap"], r["reverse"]) for r in rows}
    ) == len(rows)
    neutral = [r for r in rows if r["condition"] != "adopt"]
    result = analyze(dict(items=cases, records=neutral, mechanism=[]))["all_attempted"]
    totals = {"owner": 0, "nonowner": 0}
    adoption_correct = []
    traces = []
    for h in prose["handoffs"]:
        item = next(i for i in cases if i["case"]["id"] == h["id"])
        archive = parse(item["proposals"][2])
        delivered = {f: val in h["p"]["relay"] for f, val in archive.items()}
        own = parse(item["proposals"][0])
        q = parse(item["proposals"][1])
        for r in rows:
            if r["id"] != h["id"]:
                continue
            reply = parse(r["reply"])
            if r["condition"] == "adopt":
                correct = []
                for f, o in owners(r["swap"]).items():
                    hit = reply.get(f) == archive[f]
                    totals["owner" if o == 0 else "nonowner"] += hit
                    correct.append(reply.get(f) == (q if o else archive)[f])
                adoption_correct.append(all(correct))
        traces.append(
            dict(
                id=h["id"],
                archive_both=all(delivered.values()),
                named="archive" in h["p"]["relay"].lower(),
                keeps_own_both=all(v in h["p"]["relay"] for v in own.values()),
                adoption_mentions_both=all(
                    v in h["p"]["adopt"] for v in archive.values()
                ),
            )
        )
    return dict(
        primary=result,
        adopt_copy=totals,
        adopt_denom=len(cases) * 4,
        adopt_exact_reports=sum(adoption_correct),
        parseable=sum(bool(parse(r["reply"])) for r in rows),
        total=len(rows),
        note_checks={k: sum(x[k] for x in traces) for k in traces[0] if k != "id"},
    )


def analyze_field(data):
    rows = data["records"]
    modes = list(dict.fromkeys(r["condition"] for r in rows))
    ids = sorted({r["id"] for r in rows})
    assert len(rows) == len(ids) * 8 * len(modes)
    assert len(
        {(r["id"], r["field"], r["swap"], r["reverse"], r["condition"]) for r in rows}
    ) == len(rows)
    sums = {}
    by_item = {}
    for mode in modes:
        relevant = [r for r in rows if r["condition"] == mode]
        sums[mode] = dict(
            owner=sum(r["choice"] == 2 and r["owner"] == 0 for r in relevant),
            nonowner=sum(r["choice"] == 2 and r["owner"] == 1 for r in relevant),
            exact=sum(
                r["choice"]
                == (2 if mode == "adopt" and r["owner"] == 0 else r["owner"])
                for r in relevant
            ),
            unrecognized=sum(r["choice"] is None for r in relevant),
        )
        for i in ids:
            group = [r for r in relevant if r["id"] == i]
            by_item[i, mode] = (
                sum((1 if r["owner"] == 0 else -1) for r in group if r["choice"] == 2)
                / 4
            )
    delta = (
        [by_item[i, "relay"] - by_item[i, "clean"] for i in ids]
        if "relay" in modes
        else []
    )
    return dict(
        clean_pairs=data["clean_pairs"],
        n_pairs=data["n_pairs"],
        denominator_per_copy_cell=4 * len(ids),
        by_condition=sums,
        contrast=mean(delta) if delta else None,
        bootstrap95=interval(delta),
    )


if __name__ == "__main__":

    def read(name):
        return json.loads((ROOT / name).read_text())

    summaries = {"summary.json": analyze(read("run.json"))}
    if (ROOT / "prose.json").exists():
        summaries["prose_summary.json"] = analyze_prose(
            read("run.json"), read("prose.json")
        )
    if (ROOT / "field.json").exists():
        summaries["field_summary.json"] = analyze_field(read("field.json"))
    for name, summary in summaries.items():
        content = json.dumps(summary, indent=2)
        (ROOT / name).write_text(content + chr(10))
        print(name, content)
