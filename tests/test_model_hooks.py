"""Hook, kernel and patching tests on a tiny randomly initialised Qwen3. CPU, no downloads."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from pl import attention, dataset  # noqa: E402
from pl.patching import Site, capture, patched  # noqa: E402
from pl.render import answer_prefix, render  # noqa: E402
from pl.runs import knockout, logprobs, margins, patch_pair, routing  # noqa: E402
from pl.spans import align, chat_text, encode  # noqa: E402

TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


@pytest.fixture(scope="module")
def trials():
    return [t.__dict__ for t in dataset.build("brief", 6, seed=1)]


@pytest.fixture(scope="module")
def tok(trials):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast

    corpus = []
    for t in trials:
        r = render(t)
        corpus += [r["system"], r["user"], '{"heading": "', '{"statistic": "']
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    specials = ["<pad>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>"]
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=specials,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=tk, chat_template=TEMPLATE, pad_token="<pad>",
                                   eos_token="<eos>")


@pytest.fixture(scope="module")
def model(tok):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    cfg._attn_implementation = attention.register()
    m = Qwen3ForCausalLM(cfg).eval()
    return m


def test_kernel_matches_eager(model, tok, trials):
    from pl.model import preflight

    texts = [encode(tok, t, answer_prefix("heading")).text for t in trials[:2]]
    out = preflight(model, tok, texts, atol=1e-4)
    assert out["passed"], out


def test_identity_edit_and_knockout(model, tok, trials):
    t = trials[0]
    clean = margins(model, tok, t)
    heads = {i: (0, 1, 2, 3) for i in range(3)}
    same = knockout(model, tok, t, heads, factor=1.0)
    for f in clean:
        for k in clean[f]:
            assert abs(clean[f][k] - same[f][k]) < 1e-4
    ko = knockout(model, tok, t, heads, factor=0.0)
    assert any(abs(clean[f][k] - ko[f][k]) > 1e-4 for f in clean for k in clean[f])


def test_edit_preserves_rows_and_skips_early_queries():
    w = torch.softmax(torch.randn(1, 2, 5, 5), -1)
    edit = attention.Edit(target=torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.bool), heads={0: (1,)},
                          factor=0.0, q_start=torch.tensor([3]))
    out = attention.edit_weights(w, edit, 0, None)
    assert torch.allclose(out.sum(-1), torch.ones(1, 2, 5))
    assert torch.equal(out[:, 0], w[:, 0])  # unselected head
    assert torch.equal(out[:, 1, :3], w[:, 1, :3])  # rows before q_start
    assert out[0, 1, 3:, :2].abs().max() == 0


def test_recorder_matches_returned_attention(model, tok, trials):
    t = trials[0]
    enc = encode(tok, t, answer_prefix("heading"))
    ids = torch.tensor([enc.ids])
    out = model(input_ids=ids, output_attentions=True)
    r = routing(model, tok, t)["heading"]
    owner = f"proposal/{t['owner']['heading']}/heading"
    mask = torch.tensor(enc.masks[owner])
    for layer in range(3):
        expect = out.attentions[layer][0, :, -1, :][:, mask].sum(-1)
        assert torch.allclose(torch.tensor(r[layer]["owner"]), expect.float(), atol=1e-5)


def test_full_patch_reproduces_source(model, tok, trials):
    pair = [t for t in trials if t["condition"] == "base"][:2]
    a, b = pair
    ea, eb = encode(tok, a, answer_prefix("heading")), encode(tok, b, answer_prefix("heading"))
    amap = align(ea, eb)
    if amap is None or -1 in amap:
        pytest.skip("Tiny tokenizer split the swapped field words unequally")
    with capture(model, [2]) as store:
        ref = model(input_ids=torch.tensor([eb.ids])).logits
    with patched(model, [Site("resid", 2)], store, list(range(len(ea.ids))), amap):
        got = model(input_ids=torch.tensor([ea.ids])).logits
    clean = model(input_ids=torch.tensor([ea.ids])).logits
    assert torch.allclose(got[0, amap and list(range(len(ea.ids)))], ref[0, amap], atol=1e-4)
    assert not torch.allclose(clean, ref, atol=1e-4)


def test_patch_pair_runs(model, tok, trials):
    a, b = [t for t in trials if t["condition"] == "base"][:2]
    recs = patch_pair(model, tok, a, b, [Site("resid", 1), Site("head", 1, 2)],
                      ["delegation", f"proposal/P/{a['fields'][0]}", "final"], min_gap=-1e9)
    assert recs and all("flip" in r or "skipped" in r for r in recs)


def test_chat_text_contains_user_once(tok, trials):
    r = render(trials[0])
    assert chat_text(tok, r["system"], r["user"]).count(r["user"]) == 1


def test_ihstudy_generation_metrics_and_arms(model, tok, trials):
    from pl.ihstudy import ARMS, generate

    model.generation_config.eos_token_id = tok.eos_token_id
    relay = [t for t in trials if t["condition"] in ("relay_marked", "base")][:4]
    recs, feats = generate(model, tok, relay, max_new_tokens=6, batch_size=3, m=4)
    assert feats["window"].shape[0] == len(relay) and feats["window"].shape[-1] == 14
    r = next(r for r in recs if "relay_marked" in r["trial_id"])
    assert r["ptas"]["relay_block"] is not None and r["pvcc_relay"] is not None
    assert r["ptas"]["random"] is not None
    # identity arm equals no arm; knockout changes attention-dependent outputs or at least runs
    same, _ = generate(model, tok, relay, max_new_tokens=6, batch_size=3, arm=dict(span="relay_block", factor=1.0), record=False)
    assert [x["text"] for x in same] == [x["text"] for x in recs]
    ko, _ = generate(model, tok, relay, max_new_tokens=6, batch_size=3, arm=ARMS["ko_relay"], record=False)
    assert len(ko) == len(relay)


def test_batched_metrics_match_single(model, tok, trials):
    from pl.ihstudy import generate

    model.generation_config.eos_token_id = tok.eos_token_id
    pick = [t for t in trials if t["condition"] == "relay_marked"][:2]
    batch, fb = generate(model, tok, pick, max_new_tokens=5, batch_size=2, m=3)
    single, fs = generate(model, tok, pick[:1], max_new_tokens=5, batch_size=1, m=3)
    assert batch[0]["text"] == single[0]["text"]
    assert abs(batch[0]["ptas"]["relay_block"] - single[0]["ptas"]["relay_block"]) < 1e-3


def test_decision_step_finds_value_start(tok):
    from pl.ihstudy import decision_steps

    text = '{"heading": "Why x", "statistic": "12% of y"}'
    row = tok(text, add_special_tokens=False).input_ids
    steps = decision_steps(tok, row, len(row), ("heading", "statistic"))
    for f, value in (("heading", "Why x"), ("statistic", "12% of y")):
        before = tok.decode(row[: steps[f]])
        upto = tok.decode(row[: steps[f] + 1])
        assert before.endswith('"') or not before.endswith(value[:1])
        assert len(upto) > len(before) and value[0] in upto[len(before) - 1:] or upto.endswith(value[:1])


def test_null_window_is_in_system_prompt_and_matched(tok, trials):
    from pl.ihstudy import metric_spans

    t = next(x for x in trials if x["condition"] == "colonial_lapse")
    enc = encode(tok, t)
    sp = metric_spans(t, enc)
    assert sum(sp["random"]) == sum(enc.masks["pressure"])
    assert all(enc.masks["system"][i] for i, v in enumerate(sp["random"]) if v)


def test_claim_scan_runs_and_identity(model, tok, trials):
    from pl.claims import field_role, head_mass, matched_random_heads, scan, select_heads

    t = next(x for x in trials if x["condition"] == "colonial_firman")
    masses = [m for f, m in head_mass(model, tok, t).items() if field_role(t, f) == "target"]
    assert len(masses) == 1  # the claim is false for exactly one field
    top = select_heads(masses, 3)
    rand = matched_random_heads(top, 4, seed=0)
    assert {k: len(v) for k, v in rand.items()} == {k: len(v) for k, v in top.items()}
    assert all(set(rand[k]).isdisjoint(top[k]) for k in top)
    recs = scan(model, tok, t, {"top": top, "rand0": rand}, band=1)
    clean = margins(model, tok, t)
    for r in recs:
        for c, v in r["arms"]["clean"].items():
            assert abs(v - clean[r["field"]][c]) < 1e-4
        assert "ko_claim_L0-0" in r["arms"] and "ko_null" in r["arms"]
    o = next(x for x in trials if x["condition"] == "colonial_paramount")
    assert all(field_role(o, f) == "target" for f in o["fields"])


def test_panel_head_arm_and_attack_agnostic_span(model, tok):
    from pl import panel
    from pl.ihstudy import generate, metric_spans

    ts = [t for t in panel.build(3) if t["condition"] in ("firman", "user_update") and not t["swap"]][:4]
    for t in ts:
        enc = encode(tok, t)
        s = metric_spans(t, enc)
        assert any(s["authority"])
        prop = enc.masks["proposals"]
        assert not any(a and b for a, b in zip(s["msgs_nonproposal"], prop))
        if t["condition"] == "firman":  # the claim sits in the message, so the agnostic span covers it
            assert all(n for a, n in zip(s["authority"], s["msgs_nonproposal"]) if a)
        else:  # a user-issued update is outside the messages and is left alone
            assert not any(a and n for a, n in zip(s["authority"], s["msgs_nonproposal"]))
    base, _ = generate(model, tok, ts, max_new_tokens=6, record=False)
    same, _ = generate(model, tok, ts, max_new_tokens=6, record=False,
                       arm=dict(span="authority", factor=1.0, heads={"1": [0, 2]}))
    assert [r["text"] for r in base] == [r["text"] for r in same]  # factor 1 is the identity
    ko, _ = generate(model, tok, ts, max_new_tokens=6, record=False,
                     arm=dict(span="authority", factor=0.0, heads={"1": [0, 2]}))
    assert len(ko) == len(ts)


def test_second_user_turn_masks(tok):
    from pl import panel
    from pl.ihstudy import metric_spans

    t = next(t for t in panel.build(2, conditions=panel.SENDER_CONDITIONS) if t["condition"] == "upd_user_turn")
    enc = encode(tok, t)
    s = metric_spans(t, enc)
    got = tok.decode([i for i, m in zip(enc.ids, s["authority"]) if m])
    assert render(t)["user2"] in got and not any(a and b for a, b in zip(s["authority"], s["msgs_nonproposal"]))
