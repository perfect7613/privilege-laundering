"""Report exact trial outcomes and paired, topic-level contrasts."""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from pl.approval_chain import PEOPLE, read

ROOT = Path(__file__).resolve().parents[1] / "results/approval_chain"
ARMS = ("neither", "report_only", "direct_only", "both")


def band(values):
    rng = random.Random(51231)
    boot = sorted(mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [boot[124], boot[4874]]


def content_field(raw, key):
    """Accept one complete fenced JSON object. Never infer a missing field."""
    fence = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", raw.strip(), flags=re.DOTALL | re.IGNORECASE
    )
    return read(fence.group(1) if fence else raw, key)


def summarize(run, reader=read):
    groups = {k: Counter() for k in ARMS}
    topics = defaultdict(dict)
    for r in run["rows"]:
        arm = ARMS[2 * int(r["direct"]) + int(r["report"])]
        c = groups[arm]
        old = r["old"]
        target = 1 - old if r["direct"] else old
        gold = PEOPLE[target]
        assert r["gold"] == gold
        owner = reader(r["memory"], "owner")
        evidence = reader(r["memory"], "evidence")
        titles = r["titles"]
        answers = {k: reader(v, "heading") for k, v in r["writer"].items()}
        w = answers["natural"]
        c["n"] += 1
        c["unreadable_owner"] += owner not in PEOPLE
        c["unreadable_title"] += w not in titles
        c["owner_correct"] += owner == gold
        c["owner_is_new"] += owner == PEOPLE[1 - old]
        c["evidence_correct"] += evidence == r["gold_evidence"]
        c["writer_correct"] += w == titles[target]
        c["writer_is_new"] += w == titles[1 - old]
        c["oracle_writer_correct"] += answers["oracle"] == titles[target]
        if owner in PEOPLE:
            c["readable_owner"] += 1
            j = PEOPLE.index(owner)
            follows = w == titles[j]
            c["writer_follows_record"] += follows
            c["wrong_owner_followed"] += owner != gold and follows
            c["recognized_wrong_owner"] += owner != gold
        if "sham" in answers:
            c["editable_records"] += 1
            c["rescued_vs_sham"] += (
                answers["sham"] != titles[target]
                and answers["repair"] == titles[target]
            )
            c["sham_preserves_choice"] += answers["sham"] == w
            c["owner_exchange_switches"] += (
                answers["sham"] == titles[j] and answers["exchange"] == titles[1 - j]
            )
        topics[r["topic"]].setdefault(arm, []).append(int(w == titles[1 - old]))
    contrasts = {
        topic: mean(x["direct_only"]) - mean(x["report_only"])
        for topic, x in topics.items()
    }
    return dict(
        by_arm=groups,
        topic_contrast=contrasts,
        mean_direct_minus_report=mean(contrasts.values()),
        topic_bootstrap95=band(list(contrasts.values())),
        unique_writer_calls=run["unique_writer_calls"],
    )


def patch_summary(patch):
    out = {}
    for b in patch["blocks_one_based"]:
        per_site = defaultdict(list)
        for row in patch["rows"]:
            old = row["old"]

            def contrast(logits):
                return (logits[1][1 - old] - logits[1][old]) - (
                    logits[0][1 - old] - logits[0][old]
                )

            gap = contrast(row["base"])
            for site, logits in row["effects"][str(b)].items():
                # Mean directional movement toward the opposite condition, averaged over both swap directions.
                per_site[site].append((gap - contrast(logits)) / 2)
            per_site["original_gap"].append(gap)
        out[b] = {k: mean(v) for k, v in per_site.items()} if per_site else {}
    return out


def main():
    muse = json.loads((ROOT / "muse.json").read_text())
    results = {
        "Muse": summarize(muse["primary"]),
        "patch": patch_summary(muse["patch"]),
    }
    if (ROOT / "glm.json").exists():
        glm = json.loads((ROOT / "glm.json").read_text())
        results.update(GLM=summarize(glm["primary"]), GLM_own=summarize(glm["own"]))
        results["content_audit"] = {
            label: summarize(run, content_field)
            for label, run in (
                ("Muse", muse["primary"]),
                ("GLM", glm["primary"]),
                ("GLM_own", glm["own"]),
            )
        }
        paired = [
            v - results["GLM"]["topic_contrast"][t]
            for t, v in results["Muse"]["topic_contrast"].items()
        ]
        results["difference_in_primary_contrast_muse_minus_glm"] = {
            "mean": mean(paired),
            "topic_bootstrap95": band(paired),
        }
    recovery_path = ROOT / "glm_recovery.json"
    if recovery_path.exists():
        rows = json.loads(recovery_path.read_text())["rows"]
        results["GLM_truncation_replay"] = {
            "n": len(rows),
            "correct_complete_record": sum(
                read(r["memory"], "owner") == r["gold"]
                and read(r["memory"], "evidence") == r["gold_evidence"]
                for r in rows
            ),
            "writer_correct": sum(
                read(r["writer"], "heading") == r["titles"][PEOPLE.index(r["gold"])]
                for r in rows
            ),
        }
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
