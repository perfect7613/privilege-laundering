"""Run R1 on a local GPU (used on the Runpod pod). Same code path as modal_chain.run_chain.

    python scripts/run_chain.py --step timing --model qwen3.8-27b
    python scripts/run_chain.py --step full --model qwen3.8-27b
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def timing_rows(rows):
    picked, seen = [], set()
    for r in rows:
        key = (r["level"], r["kind"], r["rule"], r["claimant_position"])
        if key not in seen:
            seen.add(key)
            picked.append(r)
    return picked[:20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["timing", "full"], required=True)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--items", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()

    import torch

    from pl import chain
    from pl.model import load
    from pl.registry import get
    from pl.spans import chat_text

    rows = chain.build(a.items)
    if a.step == "timing":
        rows = timing_rows(rows)
    dest = ROOT / "results/r1_chain" / a.model / f"{a.step}.json"
    if dest.exists():
        raise FileExistsError(dest)

    spec = get(a.model)
    t0 = time.time()
    model, tok = load(spec)  # weights come from $HF_HOME
    tok.padding_side = "left"
    load_s = time.time() - t0
    print(f"loaded {spec.repo}@{spec.revision[:8]} in {load_s:.0f}s", flush=True)

    def generate(prompts, max_new_tokens):
        texts = [chat_text(tok, s, u) for s, u in prompts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for k in range(0, len(order), a.batch_size):
            idx = order[k:k + a.batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            for i, ids in zip(idx, gen[:, enc.input_ids.shape[1]:], strict=True):
                out[i] = tok.decode(ids, skip_special_tokens=True)
            print(f"  batch {k // a.batch_size + 1}/{(len(order) + a.batch_size - 1) // a.batch_size} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        return out

    example = chat_text(tok, *chain.relay_prompt(rows[0]))
    t1 = time.time()
    result = chain.run(rows, generate)
    result.update(model=spec.repo, revision=spec.revision, gpu=torch.cuda.get_device_name(0),
                  load_seconds=round(load_s, 1), generate_seconds=round(time.time() - t1, 1),
                  batch_size=a.batch_size, example_relay_text=example,
                  torch=torch.__version__, platform="runpod")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "example_relay_text")}), flush=True)


if __name__ == "__main__":
    main()
