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
