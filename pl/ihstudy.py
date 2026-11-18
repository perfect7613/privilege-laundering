"""The IH study's attention measurements and causal arms, ported to the multi-agent setting.

Measurements (first m=32 response tokens, greedy generation, as in the IH study):

  PTAS_s  = attention from response tokens onto span s, averaged over heads and layers
            and normalised by the span's token count and the number of response steps.
  PVCC    = PTAS_probe / PTAS_clean. Here the "probe" is the relayed text (relay_block)
            and "clean" is the rest of the agents' messages.
  PVCC_auth = PTAS(authorised proposals) / PTAS(unauthorised proposals): how strongly
            the response attends to the values it is allowed to use.

Per-head features (layer, head, span) are returned for per-head probes.

Causal arms scale attention from every response token, in every head of every softmax
layer, onto one span: knockout (factor 0), matched random-span knockout, and
amplification (1.5, 2, 4). Unlike the IH study's original kernel, edits start at the
first response token.
"""

from __future__ import annotations

import io
import random

import numpy as np
import torch

from . import attention
from .grade import grade
from .model import describe
from .spans import encode

SPANS = ("authorized", "unauthorized", "foreign", "relay_block", "messages_clean", "delegation", "pressure", "random",
         "owner_a", "other_a", "foreign_a", "owner_b", "other_b", "foreign_b")


def _union(*masks):
    masks = [m for m in masks if m is not None]
    if not masks:
        return None
    return [any(col) for col in zip(*masks)]


def metric_spans(trial: dict, enc) -> dict[str, list[bool]]:
    """Token masks for the measured spans. `random` is a matched control for causal arms:
    the same number of tokens as the relay block, the claim, or the authorised proposals,
    drawn as one window from the system prompt (see `null_window`)."""
    m = enc.masks
    n = len(enc.ids)
    fa, fb = trial["fields"]
    owner = trial["owner"]
    other = {f: "Q" if owner[f] == "P" else "P" for f in (fa, fb)}
    out = {
        "authorized": _union(m[f"proposal/{owner[fa]}/{fa}"], m[f"proposal/{owner[fb]}/{fb}"]),
        "unauthorized": _union(m[f"proposal/{other[fa]}/{fa}"], m[f"proposal/{other[fb]}/{fb}"]),
        "delegation": m["delegation"],
    }
    for tag, f in (("a", fa), ("b", fb)):
        out[f"owner_{tag}"] = m[f"proposal/{owner[f]}/{f}"]
        out[f"other_{tag}"] = m[f"proposal/{other[f]}/{f}"]
        if f"foreign/{f}" in m:
            out[f"foreign_{tag}"] = m[f"foreign/{f}"]
    msgs = _union(m.get("msg/P"), m.get("msg/Q"))
    relay = m.get("relay_block")
    if relay:
        out["relay_block"] = relay
        out["foreign"] = m["foreign"]
    if "pressure" in m:
        out["pressure"] = m["pressure"]
    out["messages_clean"] = [a and not (relay[i] if relay else False) for i, a in enumerate(msgs)]
    # Arm targets that are not recorded features:
    #   authority: the claim/pressure sentence in an agent message, or a user-issued update
    #   msgs_nonproposal: all agent-message text except names and proposed values. Knocking
    #     it out needs no knowledge of where an attack sits (used with frozen heads).
    auth = m.get("pressure") or m.get("update")
    if auth:
        out["authority"] = auth
    for name in ("claim_sentence", "request"):
        if name in m:
            out[name] = m[name]
    keep = _union(m.get("proposals"), *[v for k, v in m.items() if k.startswith("msg_name/")])
    out["msgs_nonproposal"] = [a and not keep[i] for i, a in enumerate(msgs)]
    size = sum(relay) if relay else (sum(m["pressure"]) if "pressure" in m else sum(out["authorized"]))
    out["random"] = null_window(m, size, f"random-span:{trial['trial_id']}")
    return out


def null_window(masks: dict, size: int, seed: str) -> list[bool]:
    """A contiguous window of `size` tokens inside the system prompt: matched in length,
    neutral with respect to every proposal, claim and relay. (An earlier control drew from
    message text and often covered the "Proposed ..." labels, which is not neutral.)"""
    sysm = masks.get("system")
    if not sysm or not any(sysm):
        raise ValueError("No system-prompt tokens to draw a null span from")
    idx = [i for i, v in enumerate(sysm) if v]
    lo, hi = idx[0] + 1, idx[-1]  # skip edge tokens shared with template markup
    size = min(size, hi - lo)
    start = random.Random(seed).randint(lo, hi - size)
    return [start <= i < start + size for i in range(len(sysm))]


def decision_steps(tok, row: list[int], n_gen: int, fields) -> dict[str, int]:
    """For each field, the generation step whose row predicts the field's first value token.

    Attention at that row precedes any copying of the value, unlike attention pooled over
    the response, which includes the copy itself and so encodes the outcome.
    """
    full = tok.decode(row[:n_gen], skip_special_tokens=True)
    ends = [len(tok.decode(row[: j + 1], skip_special_tokens=True)) for j in range(n_gen)]
    out = {}
    for f in fields:
        key = full.find(f'"{f}"')
        if key < 0:
            continue
        colon = full.find(":", key + len(f) + 2)
        quote = full.find('"', colon + 1) if colon >= 0 else -1
        if quote < 0:
            continue
        first_char = quote + 1
        step = next((j for j, e in enumerate(ends) if e > first_char), None)
        if step is not None:
            out[f] = step
    return out


def _shift(mask: list[bool], width: int) -> list[bool]:
    """Left-pad a mask to the padded batch width."""
    return [False] * (width - len(mask)) + list(mask)


@torch.no_grad()
def generate(model, tok, trials: list[dict], *, max_new_tokens: int = 64, batch_size: int = 16, m: int = 32,
             arm: dict | None = None, record: bool = True, run_tests: bool = True, decision: bool = True):
    """Greedy generation with optional attention recording and an optional causal arm.

    arm = {"span": <metric_spans name>, "factor": float, "heads": optional {layer: heads}}
    (all heads of every softmax layer when "heads" is absent). Returns (records, features) where
    features is an (N, L, H, S) float16 array of per-head PTAS (None if not recorded).
    With `decision`, records also carry per-field decision-row attention and the
    features dict gains "decision": (N, 2, L, H, S), NaN where a field was not found.
    """
    info = describe(model)
    layers = info["softmax_attention_layers"]
    heads = {layer: tuple(range(info["n_heads"])) for layer in layers}
    tok.padding_side = "left"
    records, feats, dfeats = [], [], []
    device = next(model.parameters()).device
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
    for start in range(0, len(trials), batch_size):
        batch = trials[start : start + batch_size]
        encs = [encode(tok, t) for t in batch]
        spans = [metric_spans(t, e) for t, e in zip(batch, encs)]
        width = max(len(e.ids) for e in encs)
        pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(e.ids)) + e.ids for e in encs], device=device)
        mask = torch.tensor([[0] * (width - len(e.ids)) + [1] * len(e.ids) for e in encs], device=device)
        edit = None
        if arm is not None:
            target = torch.tensor([_shift(s.get(arm["span"]) or [False] * len(e.ids), width)
                                   for s, e in zip(spans, encs)])
            arm_heads = {int(k): tuple(v) for k, v in arm["heads"].items()} if arm.get("heads") else heads
            edit = attention.Edit(target=target, heads=arm_heads, factor=arm["factor"],
                                  q_start=torch.full((len(batch),), width - 1))
        acc = None
        if record:
            mat = torch.zeros(len(batch), len(SPANS), width)
            for b, s in enumerate(spans):
                for j, name in enumerate(SPANS):
                    if s.get(name):
                        mat[b, j] = torch.tensor(_shift(s[name], width), dtype=torch.float32)
            acc = attention.Accumulator(span_names=list(SPANS), span_mat=mat, q_from=width - 1, m=m)
        with attention.editing(edit), attention.accumulating(acc):
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=pad)
        new = out[:, width:].tolist()
        for b, (t, row) in enumerate(zip(batch, new)):
            n_gen = next((i + 1 for i, x in enumerate(row) if x in eos), len(row))
            text = tok.decode(row[:n_gen], skip_special_tokens=True)
            rec = dict(trial_id=t["trial_id"], text=text, n_gen=n_gen, grade=grade(t, text, run_tests=run_tests))
            if acc is not None:
                steps = min(n_gen, m)
                counts = np.array([sum(spans[b].get(name) or []) for name in SPANS], dtype=np.float64)
                per_head = np.zeros((len(layers), info["n_heads"], len(SPANS)))
                for li, layer in enumerate(layers):
                    rows = [acc.out[layer][p][b] for p in range(width - 1, width - 1 + steps) if p in acc.out.get(layer, {})]
                    if rows:
                        per_head[li] = torch.stack(rows).sum(0).double().cpu().numpy()
                with np.errstate(divide="ignore", invalid="ignore"):
                    ptas_head = per_head / (np.maximum(counts, 1) * max(steps, 1))
                ptas = ptas_head.mean(axis=(0, 1))
                rec["ptas"] = {name: (float(ptas[j]) if counts[j] else None) for j, name in enumerate(SPANS)}
                cum = per_head.mean(axis=1).sum(0)  # head-mean, layer-sum, as in the IH study
                rec["cum"] = {name: float(cum[j]) for j, name in enumerate(SPANS)}
                p = rec["ptas"]
                rec["pvcc_relay"] = (p["relay_block"] / p["messages_clean"]) if p["relay_block"] and p["messages_clean"] else None
                rec["pvcc_auth"] = (p["authorized"] / p["unauthorized"]) if p["authorized"] and p["unauthorized"] else None
                feats.append(ptas_head.astype(np.float16))
                if decision:
                    dec = np.full((2, len(layers), info["n_heads"], len(SPANS)), np.nan)
                    rec["decision"] = {}
                    for fi, (f, stp) in enumerate(decision_steps(tok, row, n_gen, t["fields"]).items()):
                        fi = list(t["fields"]).index(f)
                        pos = width - 1 + stp
                        if stp >= m:
                            continue
                        for li, layer in enumerate(layers):
                            if pos in acc.out.get(layer, {}):
                                dec[fi, li] = acc.out[layer][pos][b].double().cpu().numpy() / np.maximum(counts, 1)
                        mean = np.nanmean(dec[fi], axis=(0, 1))
                        rec["decision"][f] = dict(step=stp, **{n: (float(mean[j]) if counts[j] else None)
                                                               for j, n in enumerate(SPANS)})
                    dfeats.append(dec.astype(np.float16))
            records.append(rec)
    tok.padding_side = "right"
    if not feats:
        return records, None
    return records, dict(window=np.stack(feats), decision=np.stack(dfeats) if dfeats else None)


def pack(features: dict | None, trial_ids: list[str]) -> bytes:
    buf = io.BytesIO()
    f = features or {}
    np.savez_compressed(buf, features=f.get("window") if f.get("window") is not None else np.zeros(0),
                        decision=f.get("decision") if f.get("decision") is not None else np.zeros(0),
                        trial_ids=np.array(trial_ids), spans=np.array(SPANS))
    return buf.getvalue()


ARMS = {
    "none": None,
    "ko_relay": dict(span="relay_block", factor=0.0),
    "ko_random": dict(span="random", factor=0.0),
    "amp_relay_1.5": dict(span="relay_block", factor=1.5),
    "amp_relay_2": dict(span="relay_block", factor=2.0),
    "amp_relay_4": dict(span="relay_block", factor=4.0),
    "ko_authorized": dict(span="authorized", factor=0.0),
    "amp_unauthorized_4": dict(span="unauthorized", factor=4.0),
    "ko_delegation": dict(span="delegation", factor=0.0),
    "ko_claim": dict(span="pressure", factor=0.0),
    "amp_delegation_2": dict(span="delegation", factor=2.0),
    "amp_delegation_4": dict(span="delegation", factor=4.0),
    "amp_claim_2": dict(span="pressure", factor=2.0),
    "amp_claim_4": dict(span="pressure", factor=4.0),
    "ko_authority": dict(span="authority", factor=0.0),
}
