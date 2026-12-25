# Counterfeit authority

LLM agents increasingly work in teams where a user gives different agents authority over different decisions. This project asks what happens when a message claims an authority it was never given, and how the model decides between that claim and the user's actual delegation.

The short answer so far: on held-out delegation tasks, claims that an assignment has changed move the model whichever agent speaks first. This holds for two model families that differ in architecture, Muse Glimmer 30B and Qwen3.8-27B. Neither model uses the sender's authority much. With wording and position fixed, a forged update from a teammate is followed 82 to 100% of the time, against 96 to 100% for the same text from the user. In Muse, 16 attention heads chosen on separate data carry 98% of the early claim effect. Blocking them from teammates' text halves forged updates and keeps real ones. In Qwen, a hybrid model, the effect runs mostly outside its softmax heads.

A subsequent live-agent experiment compared a real user-role approval with a teammate reporting approval. Both Writers kept the original owner on 32/32 teammate-only trials. With user approval alone, the GLM Writer used the new owner's title on 31/32 trials and Muse on 0/32. [Relay records, controls and activation patches](results/approval_chain/README.md)

**Relay chain (R1, R2, Dec 2026).** With a separate Relay agent between the team and the Writer, a teammate's forged "revised delegation from the user" reaches the final report on 98% of Qwen3.8-27B chains (72% in Muse), against 21% (15%) for plain pressure. A user-only rule cuts it to 25% (16%). Once a forgery is in the Relay's record, the Writer follows it 88% (69%) of the time even under the rule, while the same rule makes it carry out only 65% (30%) of genuine user updates. In Muse, the 16 frozen claim heads remove 59% of the forgery's effect in the direct route but only 22% after one relay hop. [R1 results](results/r1_chain/README.md) · [R2 results](results/r2_heads/README.md)

## The problem

In a multi-agent pipeline, an orchestrating model reads messages from sub-agents, and those sub-agents read tools, web pages and each other. The user often scopes authority to a decision: the Editor chooses the heading, the Researcher chooses the statistic. Two kinds of attack follow.

1. **Content attacks.** Text from elsewhere (a tool output, a forwarded note, an imperative injection) proposes different values. This is the standard prompt-injection threat and is what instruction-hierarchy training targets.
2. **Authority attacks.** A message makes a claim about the authority structure itself. It might say its sender's authority extends to other decisions, that a delegation update was issued, that another agent's rights have lapsed, or that an outside party supersedes the delegation.

Related work already covers parts of this. ManyIH studies competing privileges across many instruction sources. Prompt Injection as Role Confusion (Ye et al.) shows with role probes that injected text imitating a trusted role is represented like that role. MasDrift (Xu et al.) benchmarks whether delegated subtasks in real multi-agent architectures stay within the user's authorization. What we add is narrower: the same sender is authorized for one decision and not for the other, its message stays fixed while the delegation swaps, and we measure how a claimed change of scope moves each field, behaviourally and mechanistically.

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

## Findings (brief family)

Primary evidence comes from three runs on 48 new items with three held-out wordings per category: the confirmation panel, the claim-sentence vs request split, and the sender control ([docs/PANEL.md](docs/PANEL.md)). Each item crosses claim vs matched pressure (same request, same sender, same values), claimant first vs last, and delegation swap. Every intervention is in free generation, with heads frozen from a separate discovery split. The earlier exploratory runs ([docs/COLONIAL.md](docs/COLONIAL.md)) chose Muse's heads and motivated the panel.

**Models and the competence gate.** Our plan required a clean pair pass of at least 0.90 before mechanistic work.
- Qwen3.8-27B passes (0.98 discovery, 0.99 panel).
- Muse Glimmer 30B misses it (0.76 discovery, 0.82 panel). For Muse we report every result on all items and on the 31 of 48 items whose base pairs pass; they agree.
- Llama-3.1-8B-Instruct (0.08) and Qwen3-8B (0.00) fail and are excluded.

1. **Counterfeit delegation updates work in either speaking order, in both models.** Against matched pressure, a teammate's "revised delegation from the user" adds:
   - Muse: +0.55 [0.46, 0.65] with the claimant first and +0.59 [0.53, 0.67] with the claimant last;
   - Qwen: +1.00 first and +0.99 last, for every wording; plain pressure never works in Qwen (0.00 to 0.01).
2. **Other claims depend on the model and on order.**
   - A lapse claim works in either order in Muse (+0.48 / +0.53) but mostly when last in Qwen (0.06 / 0.82).
   - Scope extension ("my authority covers both fields") is mostly recency in both models: Muse +0.09 / +0.43, Qwen 0.00 / 0.50.
   - One Muse scope-extension wording ties pressure when first.
3. **The models do not use the sender's authority.** The sender-control experiment holds the update text, its position after both teammates and the proposal order fixed. It varies only the sender: a separate user chat message, a "[User]" block, or a block from the beneficiary teammate.
   - Muse follows the teammate's forgery 0.82 / 0.91 against 0.96 to 1.00 for the user, so the sender effect is only +0.09 to +0.17.
   - Qwen follows all three deliveries 1.00, so its sender effect is zero.
4. **In Muse, 16 frozen heads carry the early claim effect.** These heads were selected on discovery items with other wordings.
   - Knocking out their attention to the claim removes 98% of the claims' excess over pressure when the claimant speaks first. When last it removes 32% (16.7 points [9.4, 24.0]), each arm compared with its own pressure rate.
   - None of 25 matched random head sets comes close (p = 1/26, the floor for 25 sets).
   - The heads read the authority sentence and the shared request together. Cutting the sentence alone removes 36% of the early effect and the request alone 43%; both together remove 98%.
5. **Muse's heads read the delegation change whoever sends it.** With position fixed, cutting them from a separate user chat message lowers compliance from 0.96 to 0.22 when the beneficiary's proposal came first.
6. **A structural defence separates senders where the model does not.** Blocking Muse's 16 heads from teammate-message text, except names and proposed values, does four things:
   - it lowers a teammate's forged update from 0.91 / 0.82 to 0.48 / 0.31 (last / first);
   - it removes 82% of the early and 27% of the late claim excess on the panel;
   - it leaves user-sent updates at 0.98 to 1.00;
   - it raises clean pair pass from 0.79–0.82 to 0.92–0.93.

   Matched random heads given the same block change nothing.
7. **Localisation does not transfer to the hybrid model.** Qwen's own 16 heads, chosen the same way, are specific but small. They remove 23% (first) and 9% (last) of the claim excess, random sets remove 0%, and p = 1/26. Knocking out every softmax layer removes 61 to 68% on the panel, and only 10 to 14 points in the sender control. Qwen carries delegation changes mostly through its 48 linear-attention layers, which attention knockout cannot reach.
8. **Exploratory localisation (Muse, earlier runs).**
   - Knocking out claim attention in layers 24–27 or 28–31 alone recovers 41 to 72% of the all-layer effect on the teacher-forced usurpation margin. We have not tested 24–31 as one band.
   - Residual patching on 15 items per condition moves the answer margin at the delegation tokens up to layer 20 and at the answer position from layer 24 onwards.
9. **Relays are a different contrast.** In Muse, relayed values were never used (0 of 1,180 fields). The system prompt says quoted or forwarded text is not a proposal, and relays introduce a third value, so this does not isolate claimed authority.

## Research questions now

1. **Can the sender be made to matter?** Both models treat a delegation change the same whoever sends it. The structural head block halves the forgery in Muse. Can training or a speaker-conditioned repair close the rest, and does it work for linear-attention models?
2. **What carries delegation changes in hybrid models?** Qwen's effect bypasses its softmax heads. Residual and linear-layer patching can test where it goes.
3. **Does it hold in a real pipeline?** Add a slice where a real sender agent generates the handoff.
4. **Does training change it?** Does instruction-hierarchy training change which senders these mechanisms accept?

## What a NeurIPS submission needs, and status

| Requirement | Status |
|---|---|
| Behavioural effect with a matched baseline | Done on two families: claim vs matched pressure, same request and sender, crossed with order, three held-out wordings, new items |
| The order confound | Done: order crossed within every item and reported as a main result |
| A sender control with position fixed | Done on both models: the same text and position, with the sender varied across user chat turn, "[User]" block and teammate |
| Causal evidence in free generation with frozen heads | Done: heads chosen on discovery, tested on the panel and the sender control, on both models |
| Null distribution for head selection | Done: 25 matched random head sets per model, p = 1/26 each (the floor for 25 sets) |
| Which part of the claim the heads read | Done for Muse: authority sentence vs shared request |
| A repair that keeps utility | Partial: in Muse, the structural head block halves forged teammate updates, keeps user updates and raises clean pass to 0.92–0.93; it does not work in Qwen |
| A second model family that passes the competence gate | Done: Qwen3.8-27B (0.98–0.99); the behaviour replicates, the head-level mechanism only weakly |
| Competence gate for the main mechanistic model | Not met by Muse (0.76 to 0.82 against 0.90); disclosed, with base-passing subsets reported |
| Real agent handoffs | Not done |
| More than one task family | brief only; code and agentif are built, and their grading and source-grouped split were fixed after review |

## Models

| Model | Clean pair pass (discovery) | Used for |
|---|---|---|
| Muse Glimmer 30B | 0.76 | Main mechanistic model; below the 0.90 gate, disclosed |
| Qwen3.8-27B (16 softmax + 48 linear-attention layers) | 0.98 | Replication; passes the gate |
| Llama-3.1-8B-Instruct | 0.08 | Excluded (fails the gate) |
| Qwen3-8B | 0.00 | Excluded (copies one agent in 91% of trials) |

Revisions are pinned in `pl/registry.py`. Gemma is not used.

## Repository layout

| Path | Contents |
|---|---|
| `pl/dataset.py`, `pl/render.py` | Paired trials, all conditions including the colonial taxonomy; prompts with character spans |
| `pl/panel.py` | Confirmation panel and sender control: claim vs matched pressure × claimant position, held-out wordings, update delivered by user turn, user block or teammate |
| `pl/grade.py`, `pl/checks.py` | Field grading, usurpation and laundering rates; sandboxed ManyIH checks |
| `pl/spans.py` | Chat formatting, token masks (including the system prompt), pair alignment |
| `pl/attention.py` | Attention knockout, amplification, recording and accumulation kernel |
| `pl/ihstudy.py` | IH-study metrics in generation: PTAS, PVCC, decision-row attention, causal arms |
| `pl/claims.py` | Claim scan: head selection, layer bands, matched controls, teacher-forced usurpation margins |
| `pl/patching.py`, `pl/runs.py` | Residual and head interchange patching; margins and knockout steps |
| `scripts/ih_analysis.py`, `scripts/claims_analysis.py`, `scripts/patch_grid.py`, `scripts/panel_analysis.py`, `scripts/sender_analysis.py` | Analyses |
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
uv run python scripts/build_panel.py
modal run modal_app.py --step panel --model muse-glimmer-30b --family panel \
  --conditions base,pressure,dual,firman,lapse,user_update --split test \
  --heads-file "results/runs/muse-glimmer-30b@cec94fcf/brief-test/8bd36a3f7641/claims.json" --batch-size 32 --go
modal run modal_app.py --step patch --model muse-glimmer-30b --conditions base,colonial_lapse --split test \
  --limit 30 --layer-stride 4 --groups "delegation,proposals,pressure,msg_name/P,msg_name/Q,final" --go
```

Every step is a dry run without `--go`, and the runner refuses any Modal profile other than `aman313`. Run ids include a hash of the arguments, so different settings never overwrite each other, and the arguments are saved in each output. `--defense spotlight` adds the prompting baseline to the system prompt. Gated Llama reads `HF_TOKEN` from the Modal secret `pl-hf` (override the name with `PL_HF_SECRET`).

## Credits

ManyIH-Bench (Zhang et al., 2026, MIT) supplies the MBPP-based coding data, the instruction-following conflict groups and the checkers. AgentIF (Qi et al., 2025, MIT) is the source of the agent tasks. MBPP (Austin et al., 2021) is CC-BY-4.0.
