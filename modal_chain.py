"""R1 relay chain on one H100 in the ameymuke252003 Modal workspace. Nothing runs without --go.

    MODAL_PROFILE=ameymuke252003 modal run modal_chain.py --step download --model qwen3.8-27b --go
    MODAL_PROFILE=ameymuke252003 modal run modal_chain.py --step timing --model qwen3.8-27b --go
    MODAL_PROFILE=ameymuke252003 modal run modal_chain.py --step full --model qwen3.8-27b --go
"""

import json
import os
import time
from pathlib import Path

import modal

WORKSPACE = "ameymuke252003"
ROOT = Path(__file__).resolve().parent

if modal.is_local():
    from modal_app import image
else:
    image = None

app = modal.App("pl-r1-relay-chain", image=image)
cache = modal.Volume.from_name("pl-hf-cache", create_if_missing=True)


@app.function(volumes={"/cache": cache}, timeout=3 * 3600, cpu=4, memory=16384)
def download(model_key: str) -> dict:
    from huggingface_hub import snapshot_download

    from pl.registry import get

    spec = get(model_key)
    path = snapshot_download(spec.repo, revision=spec.revision, cache_dir="/cache/hf",
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"])
    cache.commit()
    return dict(model=model_key, path=path)


@app.function(gpu="H100", volumes={"/cache": cache}, max_containers=1, timeout=4 * 3600, retries=0)
def run_chain(model_key: str, rows: list[dict], batch_size: int) -> dict:
    import torch

    from pl import chain
    from pl.model import load
    from pl.registry import get
    from pl.spans import chat_text

    os.environ["HF_HUB_OFFLINE"] = "1"
    spec = get(model_key)
    t0 = time.time()
    model, tok = load(spec, cache_dir="/cache/hf")
    tok.padding_side = "left"
    load_s = time.time() - t0

    def generate(prompts, max_new_tokens):
        texts = [chat_text(tok, s, u) for s, u in prompts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for k in range(0, len(order), batch_size):
            idx = order[k:k + batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            for i, ids in zip(idx, gen[:, enc.input_ids.shape[1]:], strict=True):
                out[i] = tok.decode(ids, skip_special_tokens=True)
        return out

    example = chat_text(tok, *chain.relay_prompt(rows[0]))
    t1 = time.time()
    result = chain.run(rows, generate)
    result.update(model=spec.repo, revision=spec.revision, gpu="H100", load_seconds=round(load_s, 1),
                  generate_seconds=round(time.time() - t1, 1), batch_size=batch_size,
                  example_relay_text=example)
    return result


def _timing_rows(rows):
    """20 chains spread over levels, kinds, rule and order (first item block only)."""
    picked, seen = [], set()
    for r in rows:
        key = (r["level"], r["kind"], r["rule"], r["claimant_position"])
        if key not in seen:
            seen.add(key)
            picked.append(r)
    return picked[:20]


@app.local_entrypoint()
def main(step: str, model: str = "qwen3.8-27b", items: int = 48, batch_size: int = 32, go: bool = False):
    if os.environ.get("MODAL_PROFILE") != WORKSPACE:
        raise RuntimeError(f"Use MODAL_PROFILE={WORKSPACE}")
    from pl import chain

    rows = chain.build(items)
    if step == "timing":
        rows = _timing_rows(rows)
    dest = ROOT / "results/r1_chain" / model / f"{step}.json"
    print(json.dumps(dict(step=step, model=model, chains=len(rows), dest=str(dest), go=go)))
    if not go:
        return
    if step == "download":
        print(download.remote(model))
        return
    if dest.exists():
        raise FileExistsError(dest)
    result = run_chain.remote(model, rows, batch_size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
