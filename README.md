# Privilege laundering

Experiments on scoped authority and privilege laundering in multi-agent LLM pipelines. A user delegates different decisions to different agents. We test whether models link each sender to its own decision, whether relayed content inherits the relayer's authority, and which internal computation carries both.

The full plan, hypotheses and decision rules are in [docs/PLAN.md](docs/PLAN.md).

## Layout

| Path | Contents |
|---|---|
| `pl/dataset.py` | Paired trials: base, pressure and five relay conditions |
| `pl/render.py` | Prompts with character spans for every component |
| `pl/grade.py` | Field grading, source attribution, laundering effect |
| `pl/spans.py` | Chat formatting, token masks, pair alignment |
| `pl/attention.py` | Attention knockout and amplification kernel, and attention recorder |
| `pl/patching.py` | Residual and head-output interchange patching |
| `pl/runs.py` | Behaviour, margins, routing, knockout, patching steps |
| `pl/analysis.py`, `scripts/analyze.py` | Bootstrap summaries, head selection, selectivity |
| `pl/registry.py` | Pinned models |
| `modal_app.py` | Modal runner for the `aman313` workspace |
| `third_party/manyih` | ManyIH checkers, vendored unmodified (MIT) |
| `data/trials/*.jsonl` | Built trials with manifests |

## Setup

```sh
uv sync --extra gpu --extra dev --extra modal
uv run python scripts/fetch_manyih.py      # MBPP problems from ManyIH at a pinned commit
uv run python scripts/build_dataset.py     # 300 brief + 200 code items
uv run pytest -q                           # CPU tests on a tiny random Qwen3
```

## Running on Modal

Every step is a dry run unless `--go` is given, and the runner refuses any profile other than `aman313`.

```sh
export MODAL_PROFILE=aman313
modal run modal_app.py --step prepare   --model qwen3-8b --go
modal run modal_app.py --step preflight --model qwen3-8b --conditions base --split all --go
modal run modal_app.py --step behaviour --model qwen3-8b \
  --conditions base,pressure,relay_marked,relay_plain,relay_imperative,relay_hops2,relay_hops3 --split discovery --go
uv run python scripts/analyze.py gate results/runs/<run>/behaviour.json
```

The mechanistic steps need a model that passes the behaviour gate:

```sh
modal run modal_app.py --step routing  --model qwen3-8b --split discovery --go
uv run python scripts/analyze.py heads results/runs/<run>/routing.json --k 20 --out heads.json
modal run modal_app.py --step knockout --model qwen3-8b --split test --heads-file heads.json --go
modal run modal_app.py --step behaviour --model qwen3-8b --conditions base --split test --go
uv run python scripts/analyze.py passing results/runs/<test-run>/behaviour.json --out pass.json
modal run modal_app.py --step patch    --model qwen3-8b --split test --pass-file pass.json --go
modal run modal_app.py --step launder  --model qwen3-8b --conditions relay_marked --split test --go
```

Gated Llama needs a Modal secret holding `HF_TOKEN`; set `PL_HF_SECRET=<secret name>` before `modal run`.

Code-family grading runs model-generated code with `exec()` through the ManyIH harness. It runs inside the Modal container; do not grade code-family outputs on a laptop.
