"""Model loading, architecture discovery and the kernel-equivalence preflight."""

from __future__ import annotations

import torch
from torch import nn

from . import attention
from .registry import ModelSpec


def load(spec: ModelSpec, cache_dir: str | None = None, device_map: str | None = "auto", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = attention.register()
    tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, cache_dir=cache_dir)
    kwargs = dict(revision=spec.revision, cache_dir=cache_dir, dtype=dtype, attn_implementation=name)
    if device_map:
        kwargs["device_map"] = device_map
    try:
        model = AutoModelForCausalLM.from_pretrained(spec.repo, **kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(spec.repo, **kwargs)
    if spec.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec.adapter, revision=spec.adapter_revision)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.pl_assistant_prefix = spec.assistant_prefix
    return model, tok


def text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def decoder_layers(model) -> nn.ModuleList:
    n = text_config(model).num_hidden_layers
    found = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList) and name.endswith("layers") and len(mod) == n
    ]
    if not found:
        raise RuntimeError("Could not find the text decoder layers")
    found.sort(key=lambda x: ("language_model" not in x[0], "vision" in x[0], len(x[0])))
    return found[0][1]


def attention_module(layer: nn.Module) -> nn.Module | None:
    """The softmax self-attention module of a decoder layer, or None (e.g. linear attention)."""
    for name in ("self_attn", "attention", "attn"):
        mod = getattr(layer, name, None)
        if mod is not None and hasattr(mod, "o_proj") and hasattr(mod, "layer_idx"):
            return mod
    return None


def describe(model) -> dict:
    layers = decoder_layers(model)
    cfg = text_config(model)
    attn = [i for i, layer in enumerate(layers) if attention_module(layer) is not None]
    return dict(
        model_type=getattr(cfg, "model_type", None),
        n_layers=len(layers),
        n_heads=cfg.num_attention_heads,
        n_kv_heads=getattr(cfg, "num_key_value_heads", None),
        head_dim=getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads,
        softmax_attention_layers=attn,
        layer_types=getattr(cfg, "layer_types", None),
    )


def _set_attn(model, name: str) -> None:
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(name)
        return
    for module in model.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = name


@torch.no_grad()
def preflight(model, tok, texts: list[str], atol: float = 0.05) -> dict:
    """Compare logits under the pl kernel and the stock eager kernel. Refuse on mismatch."""
    worst = 0.0
    for text in texts:
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        _set_attn(model, attention.INTERFACE)
        ours = model(input_ids=ids).logits.float()
        _set_attn(model, "eager")
        ref = model(input_ids=ids).logits.float()
        _set_attn(model, attention.INTERFACE)
        worst = max(worst, (ours - ref).abs().max().item())
    return dict(max_abs_logit_diff=worst, passed=worst <= atol, atol=atol)
