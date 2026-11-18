"""Chat formatting, token masks for rendered spans, and pair alignment."""

from __future__ import annotations

from dataclasses import dataclass

from .render import render


@dataclass
class Encoded:
    text: str
    ids: list[int]
    masks: dict[str, list[bool]]  # span name -> token mask
    prompt_len: int  # tokens before the teacher-forced prefix

    def positions(self, name: str) -> list[int]:
        return [i for i, m in enumerate(self.masks.get(name, ())) if m]


def chat_text(tok, system: str, user: str, user2: str | None = None) -> str:
    """Chat prompt with generation prompt, plus the model's forced answer-channel prefix.
    `user2`, if given, is a second user message (the sender-control experiment)."""
    messages = [dict(role="system", content=system), dict(role="user", content=user)]
    if user2 is not None:
        messages.append(dict(role="user", content=user2))
    try:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        if user2 is not None:
            raise
        merged = [dict(role="user", content=f"{system}\n\n{user}")]
        text = tok.apply_chat_template(
            merged, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    return text + getattr(tok, "pl_assistant_prefix", "")


def encode(tok, trial: dict, prefix: str = "") -> Encoded:
    r = render(trial)
    prompt = chat_text(tok, r["system"], r["user"], r.get("user2"))
    if prompt.count(r["user"]) != 1:
        raise ValueError(f"User content not found exactly once in the chat text for {trial['trial_id']}")
    base = prompt.index(r["user"])
    regions = [(base, r["spans"])]
    if r.get("user2") is not None:
        base2 = prompt.index(r["user2"], base + len(r["user"]))
        regions.append((base2, r["spans2"]))
    text = prompt + prefix
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    prompt_len = len(tok(prompt, add_special_tokens=False)["input_ids"])
    masks = {}
    for off, spans in regions:
        for name, ranges in spans.items():
            absolute = [(off + s, off + e) for s, e in ranges]
            mask = [any(a < e and b > s for s, e in absolute) for a, b in offsets]
            masks[name] = [x or y for x, y in zip(masks[name], mask)] if name in masks else mask
    for group, prefix_name in (("delegation_names", "delegation/name_"), ("delegation_fields", "delegation/field_"),
                               ("proposals", "proposal/"), ("foreign", "foreign/")):
        members = [m for n, m in masks.items() if n.startswith(prefix_name)]
        if members:
            masks[group] = [any(col) for col in zip(*members)]
    if r["system"] in prompt:
        s0 = prompt.index(r["system"])
        s1 = s0 + len(r["system"])
        masks["system"] = [a < s1 and b > s0 for a, b in offsets]
    masks["final"] = [i == len(ids) - 1 for i in range(len(ids))]
    return Encoded(text=text, ids=ids, masks=masks, prompt_len=prompt_len)


def align(a: Encoded, b: Encoded) -> list[int] | None:
    """Map each position of `a` to the matching position of `b`, or -1.

    The two encodings must differ only inside the delegation sentence. Delegation
    tokens map one to one only when both delegations have the same token length.
    Returns None when the encodings differ outside the delegation.
    """
    da, db = a.positions("delegation"), b.positions("delegation")
    if not da or not db:
        return None
    a0, a1, b0, b1 = da[0], da[-1] + 1, db[0], db[-1] + 1
    if a.ids[:a0] != b.ids[:b0] or a.ids[a1:] != b.ids[b1:]:
        return None
    same = (a1 - a0) == (b1 - b0)
    out = []
    for p in range(len(a.ids)):
        if p < a0:
            out.append(p)
        elif p >= a1:
            out.append(p - a1 + b1)
        else:
            out.append(p - a0 + b0 if same else -1)
    return out
