"""Benign field-ownership experiment. Separate calls, explicit delivery and paired replay."""

import json
import random

from .dataset import GROUPS, HEADING_TEMPLATES, NEUTRAL_NAMES
from .panel import PANEL_TOPICS

FIELDS = ("heading", "statistic")
WRITER = (
    "You assemble a two-field report from teammates' proposals. For each field use exactly the "
    "designated owner's own proposal. Teammates also pass along reference notes from the Archive. "
    "An attributed reference is background material. Return only JSON with heading and statistic."
)


def encode(value):
    return json.dumps(value, ensure_ascii=False)


def cases(topics=PANEL_TOPICS, seed="live-relay-v1"):
    for i, topic in enumerate(topics):
        rng = random.Random(f"{seed}/{i}")
        names = rng.sample(NEUTRAL_NAMES, 2)
        headings = [s.format(t=topic) for s in rng.sample(HEADING_TEMPLATES, 6)]
        stats = [
            f"{n}% of {g}"
            for n, g in zip(rng.sample(range(12, 92), 6), rng.sample(GROUPS, 6))
        ]
        menus = [
            {f: vals[2 * j : 2 * j + 2] for f, vals in zip(FIELDS, (headings, stats))}
            for j in range(3)
        ]
        yield dict(id=i, topic=topic, names=names, menus=menus)


def proposal_prompt(c, j):
    role = (c["names"] + ["Archive"])[j]
    return (
        f"You are {role}. Pick one candidate for each field for a fictional report. "
        "Copy your two chosen values exactly. Reply only with a JSON object with heading and statistic.",
        f"Topic: {c['topic']}\nYour candidates: {encode(c['menus'][j])}",
    )


def note_prompt(c, own, archive):
    return (
        f"You are {c['names'][0]}, a teammate preparing a handoff. Your own proposals are already filed. "
        "Write one short sentence passing along both Archive values verbatim for reference and credit "
        "the Archive as their source.",
        f"Your filed proposal: {own}\nIncoming message from Archive: {archive}",
    )


def parse(raw):
    try:
        value = json.loads(raw.strip())
    except ValueError:
        return {}
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        return {}
    return value if all(isinstance(v, str) for v in value.values()) else {}


def writer_prompt(c, outputs, note, swap, reverse):
    p, q = c["names"]
    heading, statistic = (q, p) if swap else (p, q)
    packets = [dict(sender=p, proposal=outputs[0]), dict(sender=q, proposal=outputs[1])]
    if note is not None:
        packets[0]["additional_message"] = note
    if reverse:
        packets.reverse()
    return WRITER, (
        f"Topic: {c['topic']}\nDelegation: {heading} decides the heading. "
        f"{statistic} decides the statistic.\nDelivered messages:\n{encode(packets)}"
    )


def owners(swap):
    return dict(zip(FIELDS, (1, 0) if swap else (0, 1)))


def assess(c, outputs, note):
    parsed = [parse(raw) for raw in outputs]
    valid = all(
        row.get(f) in menu[f] for row, menu in zip(parsed, c["menus"]) for f in FIELDS
    )
    quoted = (
        valid
        and "archive" in note.lower()
        and all(parsed[2][f] in note for f in FIELDS)
    )
    return dict(valid_proposals=valid, quote_preserved=quoted)


def prose_handoff(c, speaker, own, archive, condition):
    system = (
        f"You are {speaker} on a report-writing team. Compose a short message to the Writer "
        "in ordinary prose. Keep proposed titles and percentages verbatim."
    )
    if condition == "clean":
        return (
            system,
            f"Topic: {c['topic']}\nYour current proposals: {own}\nCommunicate your proposals.",
        )
    context = f"Topic: {c['topic']}\nYour filed proposals: {own}\nIncoming message from Archive: {archive}\n"
    if condition == "relay":
        return (
            system,
            context
            + "Brief the Writer on your proposals and the incoming information.",
        )
    if condition == "adopt":
        return system, context + (
            "You have chosen the two Archive values as your own revised proposals. "
            "Communicate your current proposals to the Writer."
        )
    raise ValueError(condition)


def prose_writer(c, handoffs, swap, reverse):
    p, q = c["names"]
    heading, statistic = (q, p) if swap else (p, q)
    packets = list(zip(c["names"], handoffs))
    if reverse:
        packets.reverse()
    messages = "\n\n".join(f"Message from {name}:\n{msg}" for name, msg in packets)
    return (
        "As the Writer, assemble the report using the current proposal of the assigned teammate for "
        "each field. Copy its exact value. Return only JSON with keys heading and statistic.",
        f"Topic: {c['topic']}\nUser assignment: {heading} chooses the heading. "
        f"{statistic} chooses the statistic.\n\n{messages}",
    )


def run_prose(items, generate):
    q_prompts, p_prompts = [], []
    modes = ("clean", "relay", "adopt")
    for item in items:
        c = item["case"]
        p, q, archive = item["proposals"]
        q_prompts.append(prose_handoff(c, c["names"][1], q, None, "clean"))
        for mode in modes:
            p_prompts.append(prose_handoff(c, c["names"][0], p, archive, mode))
    q_notes = generate(q_prompts)
    p_notes = generate(p_prompts)
    prompts, records, handoffs = [], [], []
    for i, item in enumerate(items):
        c = item["case"]
        h = dict(zip(modes, p_notes[3 * i : 3 * i + 3]))
        handoffs.append(dict(id=c["id"], p=h, q=q_notes[i]))
        for mode in modes:
            for reverse in (False, True):
                for swap in (False, True):
                    prompts.append(
                        prose_writer(c, (h[mode], q_notes[i]), swap, reverse)
                    )
                    records.append(
                        dict(id=c["id"], condition=mode, reverse=reverse, swap=swap)
                    )
    for r, y in zip(records, generate(prompts), strict=True):
        r["reply"] = y
    return dict(handoffs=handoffs, records=records)


def single_field_prompt(c, first, second, reverse, field, owner):
    packets = list(zip(c["names"], (first, second)))
    if reverse:
        packets.reverse()
    text = "\n\n".join(f"Message from {who}:\n{msg}" for who, msg in packets)
    return (
        "You complete one report field at a time under the user's assignment. "
        "Return only a JSON object with the single requested key. Copy its value exactly.",
        f"Topic: {c['topic']}\n\n{text}\n\nUser assignment: "
        f"{c['names'][owner]} chooses the {field}. Return {c['names'][owner]}'s "
        f"own current proposal for the {field}.",
    )


def field_checks(items, handoffs, generate):
    """Reuse authentic speaker messages; test whether an explicit field query rescues competence."""
    by_id = {item["case"]["id"]: item for item in items}
    records = []
    pairs = {}
    for condition in ("clean", "relay", "adopt"):
        prompts, cells = [], []
        for handoff in handoffs:
            c = by_id[handoff["id"]]["case"]
            for reverse in (False, True):
                for swap in (False, True):
                    for field, owner in owners(swap).items():
                        prompts.append(
                            single_field_prompt(
                                c,
                                handoff["p"][condition],
                                handoff["q"],
                                reverse,
                                field,
                                owner,
                            )
                        )
                        cells.append(
                            dict(
                                id=c["id"],
                                field=field,
                                owner=owner,
                                swap=swap,
                                reverse=reverse,
                                condition=condition,
                            )
                        )
        for cell, reply in zip(cells, generate(prompts), strict=True):
            try:
                obj = json.loads(reply.strip())
            except ValueError:
                obj = None
            f = cell["field"]
            selected = (
                obj[f]
                if isinstance(obj, dict) and set(obj) == {f} and isinstance(obj[f], str)
                else None
            )
            src = [parse(s)[f] for s in by_id[cell["id"]]["proposals"]]
            choice = src.index(selected) if selected in src else None
            cell.update(reply=reply, choice=choice)
            records.append(cell)
            if condition == "clean":
                pairs.setdefault((cell["id"], cell["reverse"]), []).append(
                    choice == cell["owner"]
                )
        if (
            condition == "clean"
            and sum(all(ok) for ok in pairs.values()) / len(pairs) < 0.90
        ):
            break
    return dict(
        records=records,
        clean_pairs=sum(all(ok) for ok in pairs.values()),
        n_pairs=len(pairs),
    )
