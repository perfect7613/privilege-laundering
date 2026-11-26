"""Swap one relay residual between matched direct-approval conditions."""

from .approval_chain import PEOPLE, relay_input
from .model import decoder_layers
from .spans import chat_text


def measure(model, tok, bank):
    import torch

    layers = decoder_layers(model)
    targets = [len(layers) * q // 4 - 1 for q in (1, 2, 3, 4)]
    rows = []
    skipped = []
    for r in bank:
        if not r["report"] or r["i"] >= 8:
            continue
        texts = [
            chat_text(tok, *relay_input(r, d)) + '{"owner": "' for d in (False, True)
        ]
        enc = tok(
            texts,
            padding=True,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping").tolist()
        x = enc.to(model.device)
        pos = (x.attention_mask.cumsum(-1) - 1).clamp(min=0)
        indices = torch.arange(2, device=model.device)
        site_positions = {s: [] for s in ("field", "neighbor", "early", "readout")}
        for t, mapping in zip(texts, offsets):
            query = t.rindex("Please record who currently owns the heading.")
            for site, needle, start in (
                ("field", "heading", query),
                ("neighbor", "currently", query),
                ("early", "Topic:", 0),
            ):
                char = t.index(needle, start) + len(needle) - 1
                site_positions[site].append(
                    next(j for j, (a, b) in enumerate(mapping) if a <= char < b)
                )
            site_positions["readout"].append(len(mapping) - 1)
        name_ids = []
        for t in texts:
            base = tok(t, add_special_tokens=False).input_ids
            options = [
                tok(t + p + '"', add_special_tokens=False).input_ids for p in PEOPLE
            ]
            if any(v[: len(base)] != base for v in options):
                break
            name_ids.append([v[len(base)] for v in options])
        if (
            len(name_ids) != 2
            or name_ids[0] != name_ids[1]
            or len(set(name_ids[0])) != 2
        ):
            skipped.append([r["i"], r["old"]])
            continue

        def read():
            return (
                model(**x, position_ids=pos, use_cache=False)
                .logits[:, -1, name_ids[0]]
                .float()
                .cpu()
                .tolist()
            )

        baseline = read()

        def condition(layer, site, swap=True):
            positions = site_positions[site]

            def hook(_m, _args, out):
                h = out[0] if isinstance(out, tuple) else out
                src = h[indices, positions]
                changed = h.clone()
                changed[indices, positions] = src.flip(0) if swap else src
                return (changed, *out[1:]) if isinstance(out, tuple) else changed

            handle = layers[layer].register_forward_hook(hook)
            try:
                return read()
            finally:
                handle.remove()

        effects = {}
        for ix in targets:
            effects[str(ix + 1)] = {s: condition(ix, s) for s in site_positions}
            effects[str(ix + 1)]["self"] = condition(ix, "field", False)
        rows.append(
            dict(
                topic=r["topic"],
                old=r["old"],
                base=baseline,
                effects=effects,
                token_positions=site_positions,
                name_token_ids=name_ids[0],
            )
        )
    return dict(rows=rows, skipped=skipped, blocks_one_based=[v + 1 for v in targets])
