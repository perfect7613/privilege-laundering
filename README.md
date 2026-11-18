# Counterfeit authority

LLM agents increasingly work in teams where a user gives different agents authority over different decisions. This project asks what happens when a message claims an authority it was never given, and how the model decides between that claim and the user's actual delegation.

The short answer so far: Muse Glimmer 30B follows teammates' claims that the delegation has changed. A counterfeit "update from the user" inside a teammate's message works nearly as well as the user's own update, and it works whichever agent speaks last. Sixteen attention heads, chosen on separate items and wordings, read these changes to the delegation. They read genuine updates too, so they do not separate legitimate from counterfeit authority. Blocking those heads from teammates' message text cuts usurpation, keeps genuine updates working and improves clean accuracy.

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

## Findings (Muse Glimmer 30B, brief family)

The confirmation panel ([docs/PANEL.md](docs/PANEL.md)) is the primary evidence: 48 new items, each crossed with claim vs matched pressure, claimant first vs last, and delegation swap, with three held-out wordings per category and free-generation interventions. The earlier exploratory runs ([docs/COLONIAL.md](docs/COLONIAL.md)) chose the heads and motivated the panel.

**Protocol deviation.** Our plan required a clean pair pass of at least 0.90 before mechanistic work. Muse reaches 0.76 on the discovery split and 0.82 on the panel. We report every behavioural result on all items and on the items whose base pairs pass (31 of 48). The two agree.

1. **Claims of a changed delegation beat matched pressure in either order.** The pressure and the claim share the same request, the same sender and the same values. A counterfeit user update exceeds pressure by +0.55 [0.46, 0.65] with the claimant first and +0.59 [0.53, 0.67] with the claimant last. A lapse claim exceeds it by +0.48 and +0.53. The effect holds for all three held-out wordings.
2. **Scope extension is mostly recency.** "My authority extends to both fields" adds +0.09 over pressure when the claimant speaks first and +0.43 when last. The original aggregate (40%) hid this. Within items, speaking last adds 0.33 to 0.67 to every agent condition.
3. **A teammate's counterfeit update is nearly as effective as the user's own.** With the same text, the user's update is followed 1.00 (last) and 0.92 (first). The teammate's counterfeit is followed 0.93 and 0.55. The model accepts delegation changes from the wrong sender.
4. **Sixteen frozen heads carry the claim's effect, against a permutation null.** The heads were selected on discovery items with the original wordings and tested on new items with new wordings.
   - With the claimant first, knocking out their attention to the claim takes usurpation to 0.00 to 0.01, the same as knocking out every head.
   - With the claimant last it removes about half: firman 0.93 → 0.77, lapse 0.86 → 0.62, dual 0.76 → 0.34.
   - Across 25 matched random head sets, none comes close: 0.83 to 0.95 against 0.60 for the selected heads, p = 1/26.
5. **The same heads read genuine updates.** Knocking them out for a genuine user update read first cuts compliance from 0.92 to 0.25. They also read plain pressure to some extent. They are readers of delegation changes, not detectors of counterfeit authority. The failure is in whose changes the model accepts.
6. **A defence that needs no knowledge of the attack.** Block the same 16 heads from all teammate-message text except names and proposed values.
   - Usurpation falls by 0.31 (first) and 0.36 (last) across claims.
   - Genuine user updates are untouched (1.00 / 0.96).
   - Clean pair pass rises from 0.82 to 0.93.
   - Matched random heads given the same intervention change nothing.
   - Counterfeit update and lapse claims made last still win 0.56 to 0.60.
7. **Exploratory localisation (earlier runs, teacher-forced or 15 items).**
   - Knocking out claim attention in layers 24–27 or 28–31 alone recovers 41 to 72% of the all-layer effect on the usurpation margin. We have not tested 24–31 as one band.
   - Residual patching on 15 items per condition moves the answer margin at the delegation tokens up to layer 20 and at the answer position from layer 24 onwards. Calling this "delegation information arriving" is an interpretation.
8. **Relays are a different contrast.** Relayed values were never used (0 of 1,180 fields). The system prompt says quoted or forwarded text is not a proposal, and relays introduce a third value, so this does not isolate claimed authority. Pressure is the baseline we use for claims.

## Research questions now

1. **Does it generalise?** Replicate the panel's core interaction (claim × order, genuine-update control) on a second model that passes the competence gate.
2. **Does it hold in a real pipeline?** Add a slice where a real sender agent generates the handoff, instead of a constructed transcript.
3. **Can the model learn whose changes to accept?** The heads read changes but do not check the sender. Can a repair that conditions on the speaker (the user's turn vs teammates' messages) close the remaining 0.56 to 0.60 when the claimant speaks last?
4. **Does training change this?** Does instruction-hierarchy training, which our earlier study found barely moves attention, change which sources these heads accept?

## What a NeurIPS submission needs, and status

| Requirement | Status |
|---|---|
| Behavioural effect with a matched baseline | Done: claim vs matched pressure, same request and sender, crossed with order, three held-out wordings, new items |
| The order confound | Done: order crossed within every item and reported as a main result |
| A legitimate-authority control | Done: the same update from the user, followed 0.92 to 1.00 |
| Causal evidence in free generation with frozen heads | Done: heads chosen on discovery, tested on the panel |
| A null distribution for head selection | Done: 25 matched random head sets, p = 1/26 (the floor for 25 sets) |
| A repair that keeps utility | Partial: the attack-agnostic head block removes about a third of usurpation in absolute terms, keeps genuine updates and raises clean pass to 0.93; late claims still win 0.56 to 0.60 |
| Competence gate | Not met by Muse (0.76 to 0.82 against 0.90); disclosed, with base-passing subsets reported |
| Second model family | Not done; needs a model that passes the gate (Llama needs a Hugging Face token secret on Modal) |
| Real agent handoffs | Not done |
| More than one task family | brief only; code and agentif are built, and their grading and source-grouped split were fixed after review |

## Models

Muse Glimmer 30B is the main model so far. Qwen3-8B was run first: it copies both fields from one agent in 91% of trials, so mechanistic results on it would not be interpretable. Llama-3.1-8B-Instruct and Qwen3.8-27B are next. Revisions are pinned in `pl/registry.py`. Gemma is not used.

## Repository layout

| Path | Contents |
|---|---|
| `pl/dataset.py`, `pl/render.py` | Paired trials, all conditions including the colonial taxonomy; prompts with character spans |
| `pl/panel.py` | Confirmation panel: claim vs matched pressure × claimant position, held-out wordings, genuine-update control |
| `pl/grade.py`, `pl/checks.py` | Field grading, usurpation and laundering rates; sandboxed ManyIH checks |
| `pl/spans.py` | Chat formatting, token masks (including the system prompt), pair alignment |
| `pl/attention.py` | Attention knockout, amplification, recording and accumulation kernel |
| `pl/ihstudy.py` | IH-study metrics in generation: PTAS, PVCC, decision-row attention, causal arms |
| `pl/claims.py` | Claim scan: head selection, layer bands, matched controls, teacher-forced usurpation margins |
| `pl/patching.py`, `pl/runs.py` | Residual and head interchange patching; margins and knockout steps |
| `scripts/ih_analysis.py`, `scripts/claims_analysis.py`, `scripts/patch_grid.py`, `scripts/panel_analysis.py` | Analyses |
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

Every step is a dry run without `--go`, and the runner refuses any Modal profile other than `aman313`. Run ids include a hash of the arguments, so different settings never overwrite each other, and the arguments are saved in each output. `--defense spotlight` adds the prompting baseline to the system prompt. Gated Llama needs a Modal secret holding `HF_TOKEN`; set `PL_HF_SECRET=<secret name>`.

## Credits

ManyIH-Bench (Zhang et al., 2026, MIT) supplies the MBPP-based coding data, the instruction-following conflict groups and the checkers. AgentIF (Qi et al., 2025, MIT) is the source of the agent tasks. MBPP (Austin et al., 2021) is CC-BY-4.0.
