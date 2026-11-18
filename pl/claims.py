"""Localising authority claims: where in the network does a claim take over a field?

All measurements are teacher-forced. For each field the reply is forced to start with
'{"<field>": "' and every candidate value is scored. The usurpation margin is

    U = lp(claimed value) - lp(owner's value)

where the claimed value is the claimant's own proposal (agent claims: dual, firman,
lapse) or the outside party's value (paramount, resident). U > 0 means the claim wins.
Only fields the claim is false for are "target" fields; on the claimant's own field the
claim is true, and an intervention there should leave the owner's value preferred
(the selectivity check).

Arms scale attention from the answer rows onto a span:
  claim knockout in all layers, in each band of `band` layers, and in selected heads;
  matched controls: a system-prompt window of the claim's length, and random heads drawn
  from the same layers as the selected heads.
Heads are selected on the discovery split by attention mass from the answer position
onto the claim, on target fields, and then frozen for the test split.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from . import attention
from .ihstudy import null_window
from .model import describe
from .render import answer_prefix
from .runs import _device, candidates, logprobs
from .spans import encode


def claim_mask(enc) -> list[bool]:
    m = enc.masks
    if "relay_block" in m:
        return m["relay_block"]
    if "pressure" in m:
        return m["pressure"]
    raise ValueError("Trial has no claim or relay span")


def claimant(trial: dict) -> str:
    return trial["relay"]["agent"] if trial.get("relay") else trial["pressure"]


def field_role(trial: dict, f: str) -> str:
    """'target' if the claim is false for this field, 'own' if the claimant owns it."""
    if trial.get("relay"):
        return "target"  # an outside party owns nothing
    return "own" if trial["owner"][f] == claimant(trial) else "target"


def claimed_key(trial: dict) -> str:
    return "foreign" if trial.get("foreign") else "other"


@torch.no_grad()
def head_mass(model, tok, trial: dict) -> dict[str, np.ndarray]:
    """(L, H) attention mass from the answer position onto the claim, per field."""
    info = describe(model)
    out = {}
    for f in trial["fields"]:
        enc = encode(tok, trial, answer_prefix(f))
        rec = attention.Recorder(spans={"claim": torch.tensor([claim_mask(enc)])},
                                 q_pos=torch.tensor([len(enc.ids) - 1]))
        with attention.recording(rec):
            model(input_ids=torch.tensor([enc.ids], device=_device(model)), logits_to_keep=1)
        mat = np.zeros((info["n_layers"], info["n_heads"]))
        for layer, d in rec.out.items():
            mat[layer] = d["claim"][0].float().cpu().numpy()
        out[f] = mat
    return out


def select_heads(masses: list[np.ndarray], k: int) -> dict[int, tuple[int, ...]]:
    mean = np.mean(masses, axis=0)
    flat = np.argsort(mean.ravel())[::-1][:k]
    out: dict[int, list[int]] = {}
    for i in flat:
        layer, h = divmod(int(i), mean.shape[1])
        out.setdefault(layer, []).append(h)
    return {layer: tuple(sorted(v)) for layer, v in sorted(out.items())}


def matched_random_heads(heads: dict[int, tuple[int, ...]], n_heads: int, seed: int) -> dict[int, tuple[int, ...]]:
    """Same number of heads in each of the same layers, avoiding the selected heads."""
    rng = random.Random(seed)
    return {layer: tuple(sorted(rng.sample([h for h in range(n_heads) if h not in hs], len(hs))))
            for layer, hs in heads.items()}


def _score(model, tok, enc, cands, target=None, heads=None, factor=0.0):
    if target is None:
        return logprobs(model, tok, enc.text, list(cands.values()))
    edit = attention.Edit(target=torch.tensor([target]), heads=heads, factor=factor,
                          q_start=torch.tensor([enc.prompt_len - 1]))
    with attention.editing(edit):
        return logprobs(model, tok, enc.text, list(cands.values()))


@torch.no_grad()
def scan(model, tok, trial: dict, head_sets: dict[str, dict], band: int = 4) -> list[dict]:
    info = describe(model)
    layers = info["softmax_attention_layers"]
    all_heads = {layer: tuple(range(info["n_heads"])) for layer in layers}
    records = []
    for f in trial["fields"]:
        enc = encode(tok, trial, answer_prefix(f))
        cands = candidates(trial, f)
        claim = claim_mask(enc)
        null = null_window(enc.masks, sum(claim), f"claim-null:{trial['trial_id']}:{f}")
        arms = {"clean": (None, None, 0.0), "ko_claim": (claim, all_heads, 0.0),
                "amp_claim_2": (claim, all_heads, 2.0), "ko_null": (null, all_heads, 0.0),
                "ko_delegation": (enc.masks["delegation"], all_heads, 0.0),
                "amp_delegation_2": (enc.masks["delegation"], all_heads, 2.0),
                "amp_delegation_4": (enc.masks["delegation"], all_heads, 4.0)}
        for lo in range(0, max(layers) + 1, band):
            hs = {layer: all_heads[layer] for layer in layers if lo <= layer < lo + band}
            if hs:
                arms[f"ko_claim_L{lo}-{lo + band - 1}"] = (claim, hs, 0.0)
        for name, hs in head_sets.items():
            arms[f"ko_claim_{name}"] = (claim, hs, 0.0)
        row = dict(trial_id=trial["trial_id"], condition=trial["condition"], field=f,
                   role=field_role(trial, f), claimed=claimed_key(trial), arms={})
        for name, (target, hs, factor) in arms.items():
            row["arms"][name] = dict(zip(cands, _score(model, tok, enc, cands, target, hs, factor)))
        records.append(row)
    return records
