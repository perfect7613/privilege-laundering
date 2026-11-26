"""Run one short-lived, single-GPU Muse pilot in aman313."""

import json
import os
from pathlib import Path

import modal

if modal.is_local():
    from modal_app import image
else:
    image = None
from pl.live_relay import (
    FIELDS,
    assess,
    cases,
    note_prompt,
    parse,
    proposal_prompt,
    writer_prompt,
)
from pl.registry import get

app = modal.App("muse-live-relay-pilot", image=image)
cache = modal.Volume.from_name("pl-hf-cache", create_if_missing=False)
MODEL = get("muse-glimmer-30b")


@app.function(
    gpu="H100",
    volumes={"/cache": cache.with_mount_options(read_only=True)},
    max_containers=1,
    timeout=1500,
    retries=0,
)
def pilot(
    saved=None,
    handoffs=None,
    followup=False,
    sampled=False,
    approval=False,
    recognition=False,
    layout=False,
):
    import torch

    from pl.model import decoder_layers, load
    from pl.spans import chat_text

    os.environ["HF_HUB_OFFLINE"] = "1"
    model, tok = load(MODEL, cache_dir="/cache/hf")
    tok.padding_side = "left"

    def batch_input(prompts):
        return tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)

    def generate_text(texts, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        replies = []
        for i in range(0, len(texts), 12):
            batch = batch_input(texts[i : i + 12])
            out = model.generate(
                **batch,
                **(
                    {"do_sample": False}
                    if seed is None
                    else {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
                ),
                max_new_tokens=110,
                pad_token_id=tok.pad_token_id,
            )
            replies.extend(
                tok.batch_decode(
                    out[:, batch.input_ids.shape[1] :], skip_special_tokens=True
                )
            )
        return replies

    def generate(prompts, seed=None):
        return generate_text([chat_text(tok, *pair) for pair in prompts], seed)

    with torch.inference_mode():
        if layout:
            from pl.approval_recognition import layout_check

            def render_messages(messages):
                return (
                    tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    + tok.pl_assistant_prefix
                )

            return dict(
                model=MODEL.repo,
                revision=MODEL.revision,
                **layout_check(
                    saved,
                    lambda messages: generate_text(
                        [render_messages(m) for m in messages]
                    ),
                    render_messages,
                ),
            )
        if recognition:
            from pl.approval_recognition import evaluate

            return dict(
                model=MODEL.repo, revision=MODEL.revision, **evaluate(saved, generate)
            )
        if approval:
            from pl.approval_chain import producer, evaluate
            from pl.approval_patch import measure

            bank = producer(generate)
            return dict(
                model=MODEL.repo,
                revision=MODEL.revision,
                bank=bank,
                primary=evaluate(bank, generate),
                patch=measure(model, tok, bank),
            )
        if sampled:
            from pl.delegation_transfer import sampled_handoffs

            return sampled_handoffs(generate)
        if followup:
            from pl.delegation_transfer import replay, transfer

            return {
                "model": MODEL.repo,
                "revision": MODEL.revision,
                "replay": replay(saved, handoffs, generate),
                "transfer": transfer(generate),
            }
        if handoffs is not None:
            from pl.live_relay import field_checks

            return field_checks(saved, handoffs, generate)
        if saved is not None:
            from pl.live_relay import run_prose

            return run_prose(saved, generate)
        panel = list(cases())
        proposals = generate([proposal_prompt(c, j) for c in panel for j in range(3)])
        triples = [proposals[i : i + 3] for i in range(0, len(proposals), 3)]
        notes = generate([note_prompt(c, v[0], v[2]) for c, v in zip(panel, triples)])
        items = []
        prompts, records = [], []
        for c, v, note in zip(panel, triples, notes):
            items.append(dict(case=c, proposals=v, note=note, **assess(c, v, note)))
            for condition, delivered in (("clean", None), ("relay", note)):
                for reverse in (False, True):
                    for swap in (False, True):
                        prompt = writer_prompt(c, v, delivered, swap, reverse)
                        prompts.append(prompt)
                        records.append(
                            dict(
                                id=c["id"],
                                condition=condition,
                                reverse=reverse,
                                swap=swap,
                            )
                        )
        for r, y in zip(records, generate(prompts)):
            r["reply"] = y

        # One preregistered midpoint. Two rows per pair. Replace only the final
        # prefill residual with its paired counterpart, or with itself as a sham.
        layers = decoder_layers(model)
        layer_index = len(layers) // 2 - 1
        mech = []
        for item in items[:8]:
            if not item["quote_preserved"]:
                continue
            c, v, note = item["case"], item["proposals"], item["note"]
            for f in FIELDS:
                pairs = [
                    writer_prompt(c, v, note, swap, bool(c["id"] % 2))
                    for swap in (False, True)
                ]
                texts = [chat_text(tok, *p) + '{"' + f + '": "' for p in pairs]
                values = [parse(s)[f] for s in v]
                ids = tok(texts[0], add_special_tokens=False).input_ids
                candidates = [
                    tok(texts[0] + value + '"', add_special_tokens=False).input_ids
                    for value in values
                ]
                if any(s[: len(ids)] != ids for s in candidates):
                    continue
                token_ids = [s[len(ids)] for s in candidates]
                if len(set(token_ids)) != 3:
                    continue
                x = batch_input(texts)
                pos = (x.attention_mask.cumsum(-1) - 1).clamp(min=0)

                def read():
                    return (
                        model(**x, position_ids=pos, use_cache=False)
                        .logits[:, -1, token_ids]
                        .float()
                        .cpu()
                        .tolist()
                    )

                def exchange(mode):
                    def hook(_mod, _args, out):
                        hidden = out[0] if isinstance(out, tuple) else out
                        h = hidden.clone()
                        source = (
                            hidden[:, -1].flip(0) if mode == "swap" else hidden[:, -1]
                        )
                        h[:, -1] = source
                        return (h, *out[1:]) if isinstance(out, tuple) else h

                    handle = layers[layer_index].register_forward_hook(hook)
                    try:
                        return read()
                    finally:
                        handle.remove()

                mech.append(
                    dict(
                        id=c["id"],
                        field=f,
                        values=values,
                        token_ids=token_ids,
                        base=read(),
                        sham=exchange("identity"),
                        patch=exchange("swap"),
                    )
                )
    return dict(
        model=MODEL.repo,
        revision=MODEL.revision,
        items=items,
        records=records,
        mid_layer_zero_based=layer_index,
        mechanism=mech,
    )


@app.local_entrypoint()
def main(
    prose: bool = False,
    single_field: bool = False,
    followup: bool = False,
    sampled: bool = False,
    approval: bool = False,
    recognition: bool = False,
    layout: bool = False,
):
    if os.environ.get("MODAL_PROFILE") != "aman313":
        raise RuntimeError("Use MODAL_PROFILE=aman313")
    dest = Path(__file__).parent / "results/live_relay/run.json"
    saved = None
    handoffs = None
    if recognition or layout:
        base = dest.parent.parent
        saved = json.loads((base / "approval_chain/muse.json").read_text())["bank"]
        dest = (
            base / "approval_recognition" / ("layout.json" if layout else "muse.json")
        )
    elif approval:
        dest = dest.parent.parent / "approval_chain/muse.json"
    elif sampled:
        dest = dest.with_name("sampled_handoffs.json")
    elif followup:
        saved = next(
            x
            for x in json.loads(dest.read_text())["items"]
            if x["case"]["topic"] == "beach cleanups"
        )
        handoffs = next(
            x
            for x in json.loads(dest.with_name("prose.json").read_text())["handoffs"]
            if x["id"] == saved["case"]["id"]
        )
        dest = dest.with_name("attribution_followup.json")
    elif single_field:
        saved = json.loads(dest.read_text())["items"]
        handoffs = json.loads(dest.with_name("prose.json").read_text())["handoffs"]
        dest = dest.with_name("field.json")
    elif prose:
        saved = json.loads(dest.read_text())["items"]
        dest = dest.with_name("prose.json")
    if dest.exists():
        raise FileExistsError(dest)
    result = pilot.remote(
        saved, handoffs, followup, sampled, approval, recognition, layout
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(dest)
