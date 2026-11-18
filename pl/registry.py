"""Pinned models. Revisions were read from the Hugging Face API on 2026-11-18.

`attention_layers` notes which layers use softmax attention, the only layers the
attention interventions can edit. Hybrid models (Qwen3.8) also have linear-attention
layers that can move information between positions; residual and head-output
patching still cover them, attention knockout does not.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str
    gpu: str
    note: str
    adapter: str | None = None
    adapter_revision: str | None = None


MODELS = {
    m.key: m
    for m in [
        ModelSpec(
            "qwen3-8b",
            "Qwen/Qwen3-8B",
            "b968826d9c46dd6066d109eabc6255188de91218",
            "L40S",
            "Pipeline check; prior attention results and candidate heads come from this model.",
        ),
        ModelSpec(
            "llama31-8b",
            "meta-llama/Llama-3.1-8B-Instruct",
            "0e9e39f249a16976918f6564b8830bc894c89659",
            "L40S",
            "Gated (manual). Prior replication model; needs an HF token secret.",
        ),
        ModelSpec(
            "qwen3.8-27b",
            "Qwen/Qwen3.8-27B",
            "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
            "H100",
            "Hybrid: 16 full-attention and 48 linear-attention layers.",
        ),
        ModelSpec(
            "muse-glimmer-30b",
            "meta-models/Muse-Glimmer-30B",
            "cec94fcfd6512f2cfe708138c32533b346ea4f69",
            "H100",
            "13 full and 39 sliding-window (2048) softmax layers; prompts fit in the window.",
        ),
        ModelSpec(
            "gemma4-31b",
            "google/gemma-4-31B-it",
            "842da3794eaa0b77d5f08bae87a17459d91ff475",
            "H100",
            "10 full and 50 sliding-window (1024) softmax layers; prompts fit in the window.",
        ),
    ]
}


def get(key: str) -> ModelSpec:
    if key not in MODELS:
        raise KeyError(f"Unknown model {key!r}; choose from {sorted(MODELS)}")
    return MODELS[key]
