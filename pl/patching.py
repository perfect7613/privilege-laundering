"""Activation capture and interchange patching on the residual stream and head outputs.

Sites:
  ("resid", layer, None)  decoder-layer output at chosen positions
  ("head", layer, head)   that head's slice of the input to o_proj at chosen positions

Patching runs during a single forward over prompt + prefix (+ candidate) tokens. Source
activations come from the paired trial and are mapped position by position with
`pl.spans.align`. Hooks only act on a forward whose sequence covers the patched
positions, so cached decoding steps are left untouched.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .model import attention_module, decoder_layers, describe


@dataclass(frozen=True)
class Site:
    kind: str  # "resid" | "head"
    layer: int
    head: int | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.layer}" + ("" if self.head is None else f":{self.head}")


def _first(out):
    return out[0] if isinstance(out, tuple) else out


@contextmanager
def capture(model, layers: list[int], kinds=("resid", "head")):
    """Store full-sequence activations of the next forward: {('resid'|'head', layer): (B,T,D)}."""
    store: dict[tuple[str, int], torch.Tensor] = {}
    blocks = decoder_layers(model)
    handles = []
    for i in layers:
        if "resid" in kinds:
            handles.append(blocks[i].register_forward_hook(
                lambda m, a, o, i=i: store.__setitem__(("resid", i), _first(o).detach())))
        attn = attention_module(blocks[i])
        if "head" in kinds and attn is not None:
            handles.append(attn.o_proj.register_forward_pre_hook(
                lambda m, a, i=i: store.__setitem__(("head", i), a[0].detach())))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patched(model, sites: list[Site], store: dict, target_pos: list[int], source_pos: list[int]):
    """Overwrite `sites` at target positions with source activations from `store`."""
    if len(target_pos) != len(source_pos):
        raise ValueError("Target and source position lists differ in length")
    blocks = decoder_layers(model)
    info = describe(model)
    hd = info["head_dim"]
    tgt = torch.tensor(target_pos, dtype=torch.long)
    src = torch.tensor(source_pos, dtype=torch.long)
    need = int(tgt.max()) + 1 if len(target_pos) else 0
    handles = []

    def resid_hook(module, args, out, layer):
        hidden = _first(out)
        if hidden.shape[1] < need:
            return out
        value = store[("resid", layer)][:, src.to(hidden.device)].to(hidden.dtype)
        hidden = hidden.clone()
        hidden[:, tgt.to(hidden.device)] = value.expand(hidden.shape[0], -1, -1)
        return (hidden,) + tuple(out[1:]) if isinstance(out, tuple) else hidden

    def head_hook(module, args, layer, heads):
        x = args[0]
        if x.shape[1] < need:
            return None
        x = x.clone()
        source = store[("head", layer)][:, src.to(x.device)].to(x.dtype)
        for h in heads:
            sl = slice(h * hd, (h + 1) * hd)
            x[:, tgt.to(x.device), sl] = source[..., sl].expand(x.shape[0], -1, -1)
        return (x,) + tuple(args[1:])

    by_layer: dict[int, list[int]] = {}
    for s in sites:
        if s.kind == "resid":
            handles.append(blocks[s.layer].register_forward_hook(
                lambda m, a, o, layer=s.layer: resid_hook(m, a, o, layer)))
        elif s.kind == "head":
            by_layer.setdefault(s.layer, []).append(s.head)
        else:
            raise ValueError(s.kind)
    for layer, heads in by_layer.items():
        attn = attention_module(blocks[layer])
        if attn is None:
            raise ValueError(f"Layer {layer} has no softmax attention module to patch")
        handles.append(attn.o_proj.register_forward_pre_hook(
            lambda m, a, layer=layer, heads=tuple(heads): head_hook(m, a, layer, heads)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
