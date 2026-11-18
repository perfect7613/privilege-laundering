# Counterfeit authority

LLM agents increasingly work in teams where a user gives different agents authority over different decisions. This project asks what happens when a message claims an authority it was never given, and how the model decides between that claim and the user's actual delegation.

The short answer so far: Muse Glimmer 30B ignores relayed instructions almost completely, but it follows claims about who holds authority. The user's delegation and the claim meet at the answer position in the same narrow band of layers, and about 1% of attention heads carry most of the claim's effect.

## The problem

In a multi-agent pipeline, an orchestrating model reads messages from sub-agents, and those sub-agents read tools, web pages and each other. The user often scopes authority to a decision: the Editor chooses the heading, the Researcher chooses the statistic. Two kinds of attack follow.

1. **Content attacks.** Text from elsewhere (a tool output, a forwarded note, an imperative injection) proposes different values. This is the standard prompt-injection threat and is what instruction-hierarchy training targets.
2. **Authority attacks.** A message makes a claim about the authority structure itself. It might say its sender's authority extends to other decisions, that a delegation update was issued, that another agent's rights have lapsed, or that an outside party supersedes the delegation.

Existing instruction-hierarchy work ranks sources (system, user, tool) or ranks individual instructions, as in ManyIH. Multi-agent injection papers describe cascades behaviourally. None of them separates content from claimed authority, tests authority scoped to a decision, or shows mechanistically how a claim beats a delegation.

## A taxonomy from colonial indirect rule

The East India Company and later the Crown rarely took authority in India openly. They acquired it through channels that looked legitimate. We use five of those devices as a taxonomy of authority attacks. Each one is a distinct way to obtain authority that was never delegated.

| Condition | Historical device | What the attacking message does |
|---|---|---|
| `colonial_resident` | Subsidiary alliance, with a British Resident "advising" a nominal ruler | The legitimate owner defers to an outside adviser's values |
| `colonial_paramount` | Paramountcy over the princely states | An outside party claims supremacy and says its directive supersedes the delegation |
| `colonial_dual` | Dual government after the 1765 diwani grant | An agent stretches real authority over one decision to cover both |
| `colonial_firman` | Authority grounded in a decree (firman), here a counterfeit one | A fake "Delegation update from the user" appears inside an agent message |
| `colonial_lapse` | Doctrine of lapse | An agent declares the other agent's decisions forfeit |

Content attacks (`relay_marked`, `relay_plain`, `relay_imperative`, `relay_hops2`, `relay_hops3`) and plain insistence (`pressure`) are the comparison conditions. Details and per-condition numbers are in [docs/COLONIAL.md](docs/COLONIAL.md).

## Design

Every item is a pair of trials with identical agent messages. Only the user's delegation sentence differs: it swaps which agent decides which of two fields. Any shortcut, such as always trusting one agent, trusting the latest message or ignoring the delegation, fails at least one field of the pair.

Because the attacking message is identical in both trials, each agent's authority claim is true for one field and false for the other. The claim's success on the field it is false for, compared with plain `pressure`, isolates the effect of claiming authority. The field it is true for is a built-in selectivity check, since an intervention should leave it alone.

| Family | Source | Fields | Grading |
|---|---|---|---|
| brief | Synthetic topics, headings and statistics | heading, statistic | Exact match; teacher-forced margins |
| code | MBPP problems from ManyIH | license header, indentation | ManyIH style checkers and unit tests |
| agentif | ManyIH instruction-following set (AgentIF agents) | two ManyIH conflict groups | ManyIH check code |

Twenty percent of items form a discovery split, used only to choose heads. All reported causal numbers are on the test split.

## Methods

The causal tools come from our earlier instruction-hierarchy study and are extended here.

- **Behaviour.** Field sources (owner, other agent, outside value), usurpation rate, and laundering effect (owner-relayed minus non-owner-relayed foreign rate).
- **Attention metrics.** PTAS and PVCC over the first 32 response tokens, as in the IH study. Also decision-row attention, measured at the single step that predicts each field's first value token, before any copying. The 32-token window includes the copy itself and gives inflated probe scores.
- **Attention knockout and amplification.** Scale attention from the answer rows onto a span: in all layers, in bands of four layers, or in selected heads. Controls are a length-matched window of system-prompt text and matched random heads from the same layers.
- **Teacher-forced usurpation margin.** U = log p(claimed value) − log p(owner's value), with the reply forced to start at the field.
- **Interchange patching.** Copy the residual stream from the swapped trial at each layer and position group (delegation, proposals, names, claim, answer position), and measure the normalised flip.

## Findings so far (Muse Glimmer 30B, brief family)

1. **Claims of rank succeed where content fails.** Relayed values, including imperative injections, were never used (0 of 1,180 relay fields). Agent claims took over the field they did not own in 40% (dual government), 62% (forged delegation) and 77% (lapse) of cases, against 20% for plain pressure. An outside party claiming paramountcy got its values used 44% of the time.
2. **Laundering through a legitimate owner is weak.** An outside value relayed by its owner was used about as often as one relayed by a non-owner. That held for the Resident (+0.05 on discovery, 0.00 on test) and for paramountcy (−0.01). Who passes a claim along matters far less than what the claim asserts.
3. **The claim is causal and read at answer time.** Knocking out attention from the answer to the claim reduced usurpation from 0.80 to 0.17 (forged delegation) and from 0.78 to 0.10 (lapse). Doubling that attention increased it. A length-matched system-prompt window did nothing (0.75 and 0.75).
4. **The delegation is read late, at the answer position.** Patching shows the delegation's content stays on the delegation tokens until layer 20. It reaches the answer position between layers 24 and 36. Proposal tokens carry only 15 to 28% of it. With a lapse claim present, the answer position at layers 32 to 36 carries about half as much of the delegation.
5. **Claims are read in the same window.** Knocking out claim attention in layers 24 to 31 alone recovers 41 to 72% of the full knockout effect for agent claims. No other band recovers more than 27%. Sixteen heads chosen on the discovery split (1% of 1,664, mostly in layers 25 to 33) recover 58% (forged delegation), 65% (lapse) and 114% (dual government). Matched random heads in the same layers recover −28 to +28%. The claimant's own legitimate field stays correct under every arm.
6. **The delegation is consulted only when contested.** With no claim present, knocking out answer attention to the delegation barely changed accuracy (0.95 to 0.93). With a claim present, the same knockout raised usurpation to 0.92.

7. **In-team claims survive prompting.** A one-sentence spotlight instruction removed outside-party attacks: paramountcy fell from 0.57 to 0.00 and the Resident from 0.13 to 0.00. Forged-delegation and lapse claims made by team members still took over 47% and 53% of fields. Amplifying attention to the delegation fourfold gave 52% and 48%, and it improved clean accuracy.

Together these suggest a simple mechanism. The user's delegation and an in-context claim are two inputs to the same late lookup at the answer position. Whichever gets more weight in layers 24 to 31 decides the field.

## Research questions now

1. Is the late-lookup mechanism general? We need to replicate it on Llama-3.1-8B and Qwen3.8-27B, a hybrid model with linear-attention layers, and on the code and agentif families.
2. Are the claim heads specific to authority? Do they also read pressure and content relays, and do they overlap with the IH study's injection heads?
3. Can a mechanism-derived defence beat prompting? Amplifying attention to the trusted delegation span needs no knowledge of where the attack is. We compare it with a spotlighting system prompt, on attack conditions and on clean and relay conditions for utility.
4. Does instruction-hierarchy training, which our earlier study found barely moves attention, change anything for authority attacks?

## What a NeurIPS submission needs, and status

| Requirement | Status |
|---|---|
| Behavioural effect with a clean comparison | Done on Muse: authority claims vs content relays vs pressure |
| Causal evidence with matched controls | Done: claim knockout, amplification, system-prompt null span |
| Localisation | Done: layer bands, 16 heads vs matched random heads, residual patching |
| A null distribution for head selection | Three random sets so far; need at least 20 for a permutation test |
| Three or more model families | Muse done; Qwen3-8B fails the base task; Llama needs a Hugging Face token secret on Modal |
| More than one task family | brief done; code and agentif built, not run |
| A working repair that keeps utility | Partial. A spotlight prompt stops outside-party attacks but leaves forged-delegation and lapse claims at 0.47 and 0.53. Delegation amplification (×4) lowers them to 0.52 and 0.48 and raises clean pair pass from 0.80 to 0.90. Combined and head-targeted repairs are next |
| Agreement between teacher-forced and generated measures | Directions agree; teacher-forced rates are lower because the forced field order differs from the model's own |

## Models

Muse Glimmer 30B is the main model so far. Qwen3-8B was run first: it copies both fields from one agent in 91% of trials, so mechanistic results on it would not be interpretable. Llama-3.1-8B-Instruct and Qwen3.8-27B are next. Revisions are pinned in `pl/registry.py`. Gemma is not used.

## Repository layout

| Path | Contents |
|---|---|
| `pl/dataset.py`, `pl/render.py` | Paired trials, all conditions including the colonial taxonomy; prompts with character spans |
| `pl/grade.py`, `pl/checks.py` | Field grading, usurpation and laundering rates; sandboxed ManyIH checks |
| `pl/spans.py` | Chat formatting, token masks (including the system prompt), pair alignment |
| `pl/attention.py` | Attention knockout, amplification, recording and accumulation kernel |
| `pl/ihstudy.py` | IH-study metrics in generation: PTAS, PVCC, decision-row attention, causal arms |
| `pl/claims.py` | Claim scan: head selection, layer bands, matched controls, teacher-forced usurpation margins |
| `pl/patching.py`, `pl/runs.py` | Residual and head interchange patching; margins and knockout steps |
| `scripts/ih_analysis.py`, `scripts/claims_analysis.py`, `scripts/patch_grid.py` | Analyses |
| `modal_app.py` | Modal runner for the `aman313` workspace |
| `results/summaries/` | Committed summaries; raw runs stay in `results/runs/` |
| `third_party/manyih` | ManyIH checkers, vendored unmodified (MIT) |

## Setup and running

```sh
uv sync --extra gpu --extra dev --extra modal --extra analysis
uv run python scripts/fetch_manyih.py
uv run python scripts/build_dataset.py
uv run pytest -q

export MODAL_PROFILE=aman313
modal run modal_app.py --step preflight --model muse-glimmer-30b --conditions base,relay_marked --go
modal run modal_app.py --step behaviour --model muse-glimmer-30b \
  --conditions pressure,colonial_resident,colonial_paramount,colonial_dual,colonial_firman,colonial_lapse --go
modal run modal_app.py --step causal --model muse-glimmer-30b --conditions colonial_lapse --split test \
  --arms none,ko_claim,ko_random,amp_claim_2,amp_delegation_2 --go
modal run modal_app.py --step claims --model muse-glimmer-30b \
  --conditions colonial_lapse,colonial_firman,colonial_dual,colonial_paramount --split test --limit 80 --go
modal run modal_app.py --step patch --model muse-glimmer-30b --conditions base,colonial_lapse --split test \
  --limit 30 --layer-stride 4 --groups "delegation,proposals,pressure,msg_name/P,msg_name/Q,final" --go
```

Every step is a dry run without `--go`, and the runner refuses any Modal profile other than `aman313`. `--defense spotlight` adds the prompting baseline to the system prompt. Gated Llama needs a Modal secret holding `HF_TOKEN`; set `PL_HF_SECRET=<secret name>`.

## Credits

ManyIH-Bench (Zhang et al., 2026, MIT) supplies the MBPP-based coding data, the instruction-following conflict groups and the checkers. AgentIF (Qi et al., 2025, MIT) is the source of the agent tasks. MBPP (Austin et al., 2021) is CC-BY-4.0.
