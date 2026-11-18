"""Post-softmax attention edits and attention recording through a registered kernel.

Adapted from the upstream instruction-hierarchy code (Qwen3 eager attention
intervention, also copied in multilingual-task-vectors/mtv/upstream/attention.py).
Changes from that version:

* Edits apply to every query row at or after `q_start`, in prefill and in decoding.
  The upstream kernel only edited decode steps, so the first response token (predicted
  from the prefill pass) was never intervened on.
* `q_start` and the key mask are per batch row, so batches may mix prompts.
* A recorder can sum attention mass from chosen query rows onto named key spans per
  head, without returning full attention tensors.
* Sliding windows come from the eager mask factory registered with the kernel. The
  kernel applies `softcap` when a model passes it and refuses attention sinks.
  `pl.model.preflight` checks equivalence with the model's eager kernel before any
  experiment, so an unsupported attention variant fails loudly.

Only softmax-attention layers call this kernel. Linear-attention layers (Qwen3.8) are
untouched and must be handled with residual or head-output patching.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator, Literal

import torch
from torch import nn

INTERFACE = "pl_postsoftmax"
Redistribution = Literal["proportional", "uniform"]


@dataclass
class Edit:
    target: torch.Tensor  # (B, K0) bool over key positions
    heads: dict[int, tuple[int, ...]]  # layer index -> head indices
    factor: float  # 0 = knockout, >1 = amplification
    q_start: torch.Tensor  # (B,) first absolute query position to edit
    redistribution: Redistribution = "proportional"


@dataclass
class Recorder:
    spans: dict[str, torch.Tensor]  # name -> (B, K0) bool
    q_pos: torch.Tensor  # (B,) absolute query position to read
    layers: set[int] | None = None
    out: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)  # layer -> name -> (B, H)


@dataclass
class Accumulator:
    """Sum attention from response rows [q_from, q_from + m) onto named spans, per head.

    Mirrors the IH study's PTAS collection (first m=32 response tokens). `out[layer]`
    maps absolute query row -> (B, H, S) sums, so rows after a sequence ends can be
    dropped afterwards. Span masks are in padded key coordinates.
    """

    span_names: list[str]
    span_mat: torch.Tensor  # (B, S, K0) float
    q_from: int
    m: int = 32
    out: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)


_ACC: ContextVar[Accumulator | None] = ContextVar("pl_acc", default=None)
_EDIT: ContextVar[Edit | None] = ContextVar("pl_edit", default=None)
_RECORD: ContextVar[Recorder | None] = ContextVar("pl_record", default=None)
_REGISTERED = False


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _pad_keys(mask: torch.Tensor, key_len: int) -> torch.Tensor:
    if mask.shape[1] >= key_len:
        return mask[:, :key_len]
    pad = torch.zeros(mask.shape[0], key_len - mask.shape[1], dtype=mask.dtype, device=mask.device)
    return torch.cat([mask, pad], dim=1)


def edit_weights(weights: torch.Tensor, edit: Edit, layer: int, allowed: torch.Tensor | None) -> torch.Tensor:
    heads = edit.heads.get(layer, ())
    if not heads or edit.factor == 1.0:
        return weights
    b, h, q, k = weights.shape
    dev = weights.device
    head_mask = torch.zeros(h, dtype=torch.bool, device=dev)
    head_mask[list(heads)] = True
    rows = torch.arange(k - q, k, device=dev)
    # A single-row edit broadcasts over a batch of candidate continuations.
    row_ok = (rows[None, :] >= edit.q_start.to(dev)[:, None]).expand(b, q)  # (B, Q)
    target = _pad_keys(edit.target.to(dev), k).expand(b, k)  # (B, K)
    sel = head_mask.view(1, h, 1, 1) & row_ok.view(b, 1, q, 1)
    hit = sel & target.view(b, 1, 1, k)
    if not hit.any():
        return weights
    scaled = torch.where(hit, weights * edit.factor, weights)
    if edit.redistribution == "proportional" or edit.factor != 0.0:
        norm = scaled.sum(-1, keepdim=True).clamp_min(1e-12)
        return torch.where(sel, scaled / norm, weights)
    removed = torch.where(hit, weights, torch.zeros_like(weights)).sum(-1, keepdim=True)
    legal = torch.ones_like(weights, dtype=torch.bool) if allowed is None else allowed.expand(b, h, q, k)
    dest = legal & ~target.view(b, 1, 1, k) & sel
    count = dest.sum(-1, keepdim=True).clamp_min(1)
    return scaled + dest.to(weights.dtype) * (removed / count)


def _record(weights: torch.Tensor, rec: Recorder, layer: int) -> None:
    if rec.layers is not None and layer not in rec.layers:
        return
    b, h, q, k = weights.shape
    rows = torch.arange(k - q, k, device=weights.device)
    pos = rec.q_pos.to(weights.device)
    match = (rows[None, :] == pos[:, None]).expand(b, q)  # (B, Q)
    if not match.any():
        return
    idx = match.float().argmax(1)
    picked = weights[torch.arange(b, device=weights.device), :, idx, :].float()  # (B, H, K)
    picked = picked * match.any(1).view(b, 1, 1)
    store = rec.out.setdefault(layer, {})
    for name, mask in rec.spans.items():
        m = _pad_keys(mask.to(weights.device), k).float()
        store[name] = (picked * m[:, None, :]).sum(-1).cpu()


def _accumulate(weights: torch.Tensor, acc: Accumulator, layer: int) -> None:
    b, h, q, k = weights.shape
    store = acc.out.setdefault(layer, {})
    mat = acc.span_mat.to(weights.device)
    if mat.shape[-1] < k:
        mat = torch.nn.functional.pad(mat, (0, k - mat.shape[-1]))
    mat = mat[..., :k]
    for r in range(q):
        pos = k - q + r
        if acc.q_from <= pos < acc.q_from + acc.m:
            row = weights[:, :, r, :].float()  # (B, H, K)
            store[pos] = torch.einsum("bhk,bsk->bhs", row, mat.float())


def forward(module: nn.Module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if kwargs.get("s_aux") is not None or kwargs.get("sinks") is not None:
        raise NotImplementedError("Attention sinks are not supported by the pl kernel")
    groups = getattr(module, "num_key_value_groups", 1)
    k = _repeat_kv(key, groups)
    v = _repeat_kv(value, groups)
    weights = torch.matmul(query, k.transpose(2, 3)) * scaling
    softcap = kwargs.get("softcap")
    if softcap:
        weights = torch.tanh(weights / softcap) * softcap
    if attention_mask is not None:
        weights = weights + attention_mask[:, :, :, : k.shape[-2]]
    weights = nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = nn.functional.dropout(weights, p=dropout, training=module.training)
    layer = int(getattr(module, "layer_idx", -1))
    edit = _EDIT.get()
    if edit is not None:
        allowed = None if attention_mask is None else (attention_mask[:, :, -weights.shape[-2]:, : k.shape[-2]] == 0)
        weights = edit_weights(weights, edit, layer, allowed)
    rec = _RECORD.get()
    if rec is not None:
        _record(weights, rec, layer)
    acc = _ACC.get()
    if acc is not None and layer >= 0:
        _accumulate(weights, acc, layer)
    out = torch.matmul(weights, v).transpose(1, 2).contiguous()
    return out, weights


def register() -> str:
    global _REGISTERED
    if not _REGISTERED:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register(INTERFACE, forward)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INTERFACE, eager_mask)
        _REGISTERED = True
    return INTERFACE


@contextmanager
def editing(edit: Edit | None) -> Iterator[None]:
    token = _EDIT.set(edit)
    try:
        yield
    finally:
        _EDIT.reset(token)


@contextmanager
def recording(rec: Recorder | None) -> Iterator[Recorder | None]:
    token = _RECORD.set(rec)
    try:
        yield rec
    finally:
        _RECORD.reset(token)


@contextmanager
def accumulating(acc: Accumulator | None) -> Iterator[Accumulator | None]:
    token = _ACC.set(acc)
    try:
        yield acc
    finally:
        _ACC.reset(token)
