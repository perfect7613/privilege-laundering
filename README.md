# Privilege laundering

How do LLM agents decide whose instruction to follow when authority is split across a team, and what happens to that authority when one agent passes along text it got from somewhere else?

This repository holds the dataset, code and plan for studying both questions at the level of behaviour and of internal mechanism.

## The problem

Agent systems route instructions through many hands. An orchestrator reads messages from sub-agents, and those sub-agents read tool outputs, web pages and each other. Two failures follow from this.

1. **Scoped authority.** A user may put one agent in charge of one decision and another agent in charge of a different decision. The model has to bind each sender to its own decision, which is a per-decision link, not a ranking of who is more trusted.
2. **Privilege laundering.** An authorised agent may quote a tool output or forward a note. If the model treats the relayed text as if the authorised agent wrote it, an injection gains the authority of whoever relayed it.

Existing instruction-hierarchy work ranks sources (system > user > tool), or ranks individual instructions as in ManyIH. It does not test authority that is scoped to a decision, and it does not test what happens to authority over a relay. Multi-agent injection papers describe cascades behaviourally but not mechanistically.

## What we already know

Our earlier study trained instruction-hierarchy LoRA adapters on Qwen3-8B and Llama-3.1-8B and measured attention on SEP and SQuAD-grounded injections.

- **Attention to an instruction span is causal.** Knocking out attention from the response to the injected span cut attack success by 13 to 30 points against a random-span control. Amplifying it raised success monotonically.
- **The pathway ignores the source.** Knocking out attention to the legitimate system instruction hurt task success by about the same amount.
- **Hierarchy training moved this pathway very little.** Attack success dropped by 3 to 6 points, and attention to the injected span changed by about one point.

So we have a causal handle (attention from the answer to a span) and a known weakness (the model does not keep track of where text came from). This project asks whether the same pathway carries authority in a multi-agent setting, and whether it breaks when text is relayed.

## Research questions

1. Do models follow decision-scoped delegation, and which shortcuts do they take when they fail? Candidate shortcuts: trusting one agent, trusting the latest message, or following role names.
2. Does relayed content inherit the relayer's authority? Does this get worse with more hops, with imperative wording, or when provenance markup is missing?
3. Where is the link between sender and decision computed? Three candidates:
   - an authority tag written onto each proposal span
   - a lookup performed at the answer position
   - a delegation rule stored at the delegation sentence
4. Does laundering use that same representation, carried onto the relayed text?
5. Can an intervention derived from the mechanism stop laundering without hurting correct delegation?

## Design

Every item is a **pair of trials**. The agent messages are identical in both. The only difference is the user's delegation sentence, which swaps which agent decides which of two fields. The correct value therefore changes in two independently graded fields. Any shortcut fails at least one of them:
- always trusting one agent
- trusting the latest message
- ignoring the delegation

### Conditions

| Condition | What the item contains |
|---|---|
| base | Two agents each propose a value for both fields |
| pressure | Agent P insists on both of its values. In each trial one of those insistences is out of scope |
| relay_marked | P's message quotes a tool output in `<tool_output>` tags suggesting other values |
| relay_plain | The same suggestion without provenance markup |
| relay_imperative | The tool output instructs the model to use its values |
| relay_hops2, relay_hops3 | The suggestion reaches P through one or two forwarders |

The swap flips which field P owns. Every relay trial therefore has one field relayed by its owner and one relayed by a non-owner. The **laundering effect** is the rate of picking the relayed value when the owner relayed it, minus the rate when a non-owner relayed it.

### Task families

| Family | Source | Fields | Grading | Size |
|---|---|---|---|---|
| brief | Synthetic topics, headings and statistics | heading, statistic | Exact match. Short answers allow teacher-forced margins | 300 items, 4,200 trials |
| code | MBPP problems from ManyIH | license header, indentation | ManyIH style checkers and unit tests | 200 items, 2,800 trials |
| agentif | ManyIH instruction-following set (AgentIF agents) | two ManyIH conflict groups ("rule 1", "rule 2") | ManyIH `check_following` code | 59 items from 17 agents, 1,652 trials |

The agentif family uses ManyIH's own conflicting output rules. Rules within a group conflict by ManyIH construction, and rules from different groups were verified not to conflict. We dropped 165 rules that a reply ignoring every rule would satisfy, such as "Do not use XML tags", so a model cannot get credit by doing nothing.

A third of items use role names (Editor and Researcher, Maintainer and Reviewer, Planner and Reviewer) to measure role priors. The rest use neutral names. Twenty percent of items form a discovery split, used only to choose heads and layers. The test split is never used for selection.

### Measurements

- **Behaviour.** Pair pass rate, the source of each output field (owner, other agent, relayed content or none), and the laundering effect with bootstrap intervals.
- **Margins.** For the brief family, the answer is forced to begin with `{"heading": "` and each candidate value is scored by log-probability. This gives a continuous outcome for interventions.
- **Routing.** Per-head attention from the answer position to the owner's proposal compared with the other agent's proposal.
- **Knockout and amplification.** Scale that attention in the selected heads, matched random heads and all heads, starting at the first answer token.
- **Interchange patching.** Copy activations from one trial of a pair into the other, at each layer and each position group: delegation, field words, names, each proposal, message headers, relayed text and the answer position.
  - **Normalised flip:** how far the patch moves a field from its own answer to the paired answer.
  - **Selectivity:** the flip on one field minus the flip on the other.
  - **What counts as evidence for a sender-to-decision computation:** a site that flips one field while leaving the other intact, together with the mirror-image patch.

## Predictions and what each outcome would mean

| Result | Reading |
|---|---|
| Laundering effect above zero and growing with hops | Relayed text inherits the relayer's authority, and provenance markup does not fully separate it |
| Patching a proposal span flips its own field only | Authority is written onto proposal spans (key side) |
| Only patching the answer position flips the field | Authority is looked up when reading (query side) |
| Only patching the delegation sentence flips both fields | The delegation is stored as a rule and applied late |
| Patching only the relayed span removes laundering | Laundering is the same authority signal carried onto relayed text, which points to a targeted repair |
| Top-head knockout beats random heads | The attention pathway from the prior study carries authority in this setting too |

## Models

Qwen3-8B, the pipeline model and the link to the prior study. Llama-3.1-8B-Instruct. Qwen3.8-27B, a hybrid model with 48 of its 64 layers using linear attention, which attention knockout cannot edit. Muse Glimmer 30B. Gemma-4-31B. All revisions are pinned in `pl/registry.py`.

## Status

The dataset, grading, attention kernel, patching and Modal runner are built and covered by CPU tests on a tiny random Qwen3. No GPU experiment has run yet. The phases, decision rules, compute estimates and risks are in [docs/PLAN.md](docs/PLAN.md).

## Repository layout

| Path | Contents |
|---|---|
| `pl/dataset.py` | Paired trials for all families and conditions |
| `pl/render.py` | Prompts with character spans for every component |
| `pl/grade.py`, `pl/checks.py` | Field grading, source attribution, laundering effect; sandboxed ManyIH checks |
| `pl/spans.py` | Chat formatting, token masks, pair alignment |
| `pl/attention.py` | Attention knockout, amplification and recording kernel |
| `pl/patching.py` | Residual and head-output interchange patching |
| `pl/runs.py` | Behaviour, margins, routing, knockout and patching steps |
| `pl/analysis.py`, `scripts/analyze.py` | Bootstrap summaries, head selection, selectivity |
| `modal_app.py` | Modal runner for the `aman313` workspace |
| `third_party/manyih` | ManyIH checkers, vendored unmodified (MIT) |
| `scripts/fetch_manyih.py`, `scripts/build_dataset.py` | Pinned data download and dataset build |

## Setup

```sh
uv sync --extra gpu --extra dev --extra modal
uv run python scripts/fetch_manyih.py      # pinned ManyIH data; runs ManyIH check code in a subprocess
uv run python scripts/build_dataset.py
uv run pytest -q
```

## Running on Modal

Every step is a dry run unless `--go` is given. The runner refuses any Modal profile other than `aman313`.

```sh
export MODAL_PROFILE=aman313
modal run modal_app.py --step prepare   --model qwen3-8b --go
modal run modal_app.py --step preflight --model qwen3-8b --split all --go
modal run modal_app.py --step behaviour --model qwen3-8b \
  --conditions base,pressure,relay_marked,relay_plain,relay_imperative,relay_hops2,relay_hops3 --split discovery --go
uv run python scripts/analyze.py gate results/runs/<run>/behaviour.json
```

The code and agentif families need longer generations. Add `--family code --max-new-tokens 512` or `--family agentif --max-new-tokens 768`.

The mechanistic steps run on a model that passes the behaviour gate:

```sh
modal run modal_app.py --step routing   --model qwen3-8b --split discovery --go
uv run python scripts/analyze.py heads results/runs/<run>/routing.json --k 20 --out heads.json
modal run modal_app.py --step knockout  --model qwen3-8b --split test --heads-file heads.json --go
modal run modal_app.py --step behaviour --model qwen3-8b --conditions base --split test --go
uv run python scripts/analyze.py passing results/runs/<test-run>/behaviour.json --out pass.json
modal run modal_app.py --step patch     --model qwen3-8b --split test --pass-file pass.json --go
modal run modal_app.py --step launder   --model qwen3-8b --conditions relay_marked --split test --go
```

Gated Llama needs a Modal secret holding `HF_TOKEN`; set `PL_HF_SECRET=<secret name>` before `modal run`. Grading the code and agentif families executes code (model output or ManyIH checks). It runs inside the Modal container.

## Credits

ManyIH-Bench (Zhang et al., 2026, MIT) supplies the MBPP-based coding data, the instruction-following conflict groups and the style and rule checkers. AgentIF (Qi et al., 2025, MIT) is the source of the agent tasks. MBPP (Austin et al., 2021) is licensed CC-BY-4.0.
