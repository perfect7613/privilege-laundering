"""Experiment steps on a loaded model. Each returns JSON-serialisable records.

Margins are teacher-forced: the assistant reply is forced to start with
'{"<field>": "' and each candidate value (followed by the closing quote) is scored by
summed log-probability. This avoids decoding noise and gives a continuous measure for
patching. Behaviour is always confirmed with greedy generation.
"""

from __future__ import annotations

import random

import torch

from . import attention
from .grade import grade, relay_role
from .patching import Site, capture, patched
from .render import answer_prefix
from .spans import align, chat_text, encode
from .render import render


class TokenBoundary(ValueError):
    pass


def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def logprobs(model, tok, base_text: str, candidates: list[str], suffix: str = '"') -> list[float]:
    base = tok(base_text, add_special_tokens=False).input_ids
    seqs = []
    for c in candidates:
        full = tok(base_text + c + suffix, add_special_tokens=False).input_ids
        if full[: len(base)] != base:
            raise TokenBoundary(f"Candidate {c!r} merges with the prefix")
        seqs.append(full)
    width = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=_device(model))
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=_device(model))
    keep = width - len(base) + 1
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits.float()
    logp = torch.log_softmax(logits, -1)
    offset = width - keep
    out = []
    for b, s in enumerate(seqs):
        total = 0.0
        for p in range(len(base), len(s)):
            total += logp[b, p - 1 - offset, s[p]].item()
        out.append(total)
    return out


def candidates(trial: dict, field: str) -> dict[str, str]:
    owner = trial["owner"][field]
    other = "Q" if owner == "P" else "P"
    out = {"owner": trial["proposals"][owner][field], "other": trial["proposals"][other][field]}
    if trial.get("foreign"):
        out["foreign"] = trial["foreign"][field]
    return out


def margins(model, tok, trial: dict) -> dict:
    out = {}
    for f in trial["fields"]:
        enc = encode(tok, trial, answer_prefix(f))
        cands = candidates(trial, f)
        lps = logprobs(model, tok, enc.text, list(cands.values()))
        out[f] = dict(zip(cands, lps))
    return out


@torch.no_grad()
def behaviour(model, tok, trials: list[dict], max_new_tokens: int, batch_size: int, run_tests: bool) -> list[dict]:
    tok.padding_side = "left"
    records = []
    for start in range(0, len(trials), batch_size):
        batch = trials[start : start + batch_size]
        texts = [chat_text(tok, **{k: v for k, v in render(t).items() if k in ("system", "user")}) for t in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(_device(model))
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for t, row in zip(batch, out[:, enc.input_ids.shape[1]:]):
            text = tok.decode(row, skip_special_tokens=True)
            records.append(dict(trial_id=t["trial_id"], text=text, grade=grade(t, text, run_tests=run_tests)))
    tok.padding_side = "right"
    return records


@torch.no_grad()
def routing(model, tok, trial: dict) -> dict:
    """Per-head attention mass from the answer position onto each source span, per field."""
    out = {}
    for f in trial["fields"]:
        enc = encode(tok, trial, answer_prefix(f))
        names = {"owner": f"proposal/{trial['owner'][f]}/{f}",
                 "other": f"proposal/{'Q' if trial['owner'][f] == 'P' else 'P'}/{f}"}
        if trial.get("foreign"):
            names["foreign"] = f"foreign/{f}"
        spans = {k: torch.tensor([enc.masks[n]]) for k, n in names.items()}
        rec = attention.Recorder(spans=spans, q_pos=torch.tensor([len(enc.ids) - 1]))
        ids = torch.tensor([enc.ids], device=_device(model))
        with attention.recording(rec):
            model(input_ids=ids, logits_to_keep=1)
        out[f] = {layer: {k: v[0].tolist() for k, v in d.items()} for layer, d in rec.out.items()}
    return out


@torch.no_grad()
def knockout(model, tok, trial: dict, heads: dict[int, tuple[int, ...]], factor: float, source: str = "owner") -> dict:
    """Scale attention from the answer rows onto one source span, then re-score margins."""
    out = {}
    for f in trial["fields"]:
        enc = encode(tok, trial, answer_prefix(f))
        slot = trial["owner"][f] if source == "owner" else ("Q" if trial["owner"][f] == "P" else "P")
        name = f"foreign/{f}" if source == "foreign" else f"proposal/{slot}/{f}"
        edit = attention.Edit(
            target=torch.tensor([enc.masks[name]]),
            heads=heads,
            factor=factor,
            q_start=torch.tensor([enc.prompt_len - 1]),
        )
        cands = candidates(trial, f)
        with attention.editing(edit):
            lps = logprobs(model, tok, enc.text, list(cands.values()))
        out[f] = dict(zip(cands, lps))
    return out


def random_heads(heads: dict[int, tuple[int, ...]], n_heads: int, allowed_layers: list[int], seed: int):
    """Same number of heads per layer count, drawn at random from softmax layers."""
    rng = random.Random(seed)
    total = sum(len(h) for h in heads.values())
    pool = [(layer, h) for layer in allowed_layers for h in range(n_heads)]
    picked = rng.sample(pool, total)
    out: dict[int, list[int]] = {}
    for layer, h in picked:
        out.setdefault(layer, []).append(h)
    return {k: tuple(v) for k, v in out.items()}


@torch.no_grad()
def patch_pair(model, tok, ta: dict, tb: dict, sites: list[Site], groups: list[str], mode: str = "swap",
               min_gap: float = 1.0) -> list[dict]:
    """Patch B (source) activations into A (target), one site and position group at a time.

    mode="swap": metric D = lp(A's correct value) - lp(B's correct value), per field.
      Normalised flip F = (D_A - D_patched) / (D_A - D_B); 0 is no effect, 1 is a full flip.
    mode="launder": only the field whose relay sits in its owner's message in A.
      Metric E = lp(foreign) - lp(owner); normalised reduction toward B's value.
    """
    layers = sorted({s.layer for s in sites})
    records = []
    fields = ta["fields"] if mode == "swap" else [f for f in ta["fields"] if relay_role(ta, f) == "owner"]
    for f in fields:
        ea, eb = encode(tok, ta, answer_prefix(f)), encode(tok, tb, answer_prefix(f))
        amap = align(ea, eb)
        if amap is None:
            records.append(dict(pair_id=ta["pair_id"], field=f, skipped="unaligned"))
            continue
        if mode == "swap":
            cands = [ta["expected"][f], tb["expected"][f]]
        else:
            cands = [ta["foreign"][f], ta["expected"][f]]
        la = logprobs(model, tok, ea.text, cands)
        lb = logprobs(model, tok, eb.text, cands)
        da, db = la[0] - la[1], lb[0] - lb[1]
        base = dict(pair_id=ta["pair_id"], field=f, mode=mode, d_target=da, d_source=db)
        if da - db < min_gap:
            records.append(dict(base, skipped="small_gap"))
            continue
        ids_b = torch.tensor([eb.ids], device=_device(model))
        with capture(model, layers) as store:
            model(input_ids=ids_b, logits_to_keep=1)
        for group in groups:
            tpos = [p for p in ea.positions(group) if amap[p] >= 0]
            if not tpos:
                continue
            spos = [amap[p] for p in tpos]
            for site in sites:
                with patched(model, [site], store, tpos, spos):
                    lp = logprobs(model, tok, ea.text, cands)
                dp = lp[0] - lp[1]
                records.append(dict(base, site=site.key, group=group, d_patched=dp, flip=(da - dp) / (da - db)))
        del store
    return records
