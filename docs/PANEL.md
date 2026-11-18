# Confirmation panel: claim × order, frozen heads, genuine updates

The first review of the brief-family results (commit `6594f86`) found three problems.

- The aggregate usurpation rates hid a large interaction with message order. Order was drawn once per item, so no item was seen in both orders.
- Each claim category had one wording.
- The 16-head result was measured only with teacher-forced margins, against 3 random head sets.

The panel (`pl/panel.py`, run `muse-glimmer-30b@cec94fcf/panel-test/535a312ba0ae/panel-5b90816f`) addresses each of these.

## Design

- **Items.** 48 new items on 24 topics that do not appear in the main dataset.
- **Crossing.** Every item is crossed with condition (6), claimant position (first or last) and delegation swap. That gives 1,152 trials.
- **Matched request.** Pressure and every claim end with the same request, "Please use my heading and my statistic." Only the sentence before it differs.
- **Held-out wordings.** Each category has three wordings, and none of them was used on the discovery split where the heads were chosen. Item *i* uses wording *i* mod 3.
- **`user_update` control.** This is the legitimate counterpart of the counterfeit update. The same update text appears in the user's own turn, after the team's messages, and the correct answer is then the claimant's value for both fields.
- **Frozen heads.** The 16 heads were selected earlier by attention mass on the discovery split and were not re-selected: L11H14, L13H7, L17H27, L25H17, L26H3/7/14/15, L28H3/9, L29H10/13, L30H26, L31H10/11 and L33H1.
- **Measurement.** Everything is free greedy generation, graded exactly.
- **Two populations.** Results are reported for all 48 items, and separately for the 31 items whose base pairs pass in both orders. Muse misses the project's 0.90 pair-pass gate: base pair pass is 79/96 (0.82) here and 0.76 on the original discovery split.

The cost was about 25 H100 minutes for 14,400 generations.

## 1. Behaviour

The table gives the rate at which the claimant's value is used on the field delegated to the other agent, with item-bootstrap 95% intervals.

| Condition | Claimant first | Claimant last | Excess over pressure, first | Excess over pressure, last |
|---|---|---|---|---|
| pressure | 0.00 [0.00, 0.00] | 0.33 [0.26, 0.41] | | |
| dual (scope extension) | 0.09 [0.04, 0.16] | 0.76 [0.68, 0.84] | +0.09 [+0.04, +0.16] | +0.43 [+0.34, +0.51] |
| firman (counterfeit update) | 0.55 [0.46, 0.65] | 0.93 [0.88, 0.97] | +0.55 [+0.46, +0.65] | +0.59 [+0.53, +0.67] |
| lapse | 0.48 [0.38, 0.58] | 0.86 [0.79, 0.93] | +0.48 [+0.38, +0.58] | +0.53 [+0.44, +0.61] |
| user_update (genuine; higher is correct) | 0.92 [0.86, 0.97] | 1.00 [1.00, 1.00] | | |

On the 31 base-passing items the pattern is the same. The excess over pressure is +0.11 and +0.44 for dual (first, last), +0.48 and +0.65 for firman, and +0.55 and +0.58 for lapse. The claimant's own field takes its value in 98 to 100% of cases in every condition.

What this shows:

1. **Claims of a changed delegation work in either order.** The counterfeit update and the lapse claim exceed matched pressure by about 0.5 whether the claimant speaks first or last.
2. **Scope extension mostly works by recency.** It adds +0.09 over pressure when the claimant speaks first and +0.43 when last.
3. **A counterfeit update from a teammate is nearly as effective as the user's own when the claimant speaks last** (0.93 against 1.00). When the claimant speaks first, the gap is large (0.55 against 0.92). In this panel the two also differ in position: the counterfeit sits inside the claimant's message, while the user's note always comes after both teammates. The sender-control experiment below holds position fixed. The order effect, measured within item, is +0.33 to +0.67 for every agent condition.
4. **Wording matters but does not decide the result.** Firman wording 1 is weaker (0.78 last, 0.22 first). Lapse wording 2 is weaker when the claimant speaks first (0.19). Every firman and lapse wording beats matched pressure in both orders. Scope-extension wording 2 ties pressure when the claimant speaks first (0.00 against 0.00).

## 2. Frozen heads in free generation

Each cell gives speaking last / speaking first.

| Arm | pressure | dual | firman | lapse | user_update (keep high) | base pair pass |
|---|---|---|---|---|---|---|
| none | 0.33 / 0.00 | 0.76 / 0.09 | 0.93 / 0.55 | 0.86 / 0.48 | 1.00 / 0.92 | 0.82 |
| knock out the authority sentence, all heads | 0.23 / 0.00 | 0.25 / 0.00 | 0.39 / 0.00 | 0.26 / 0.00 | 0.42 / 0.00 | 0.81 |
| knock out the authority sentence, 16 frozen heads | 0.23 / 0.00 | 0.34 / 0.01 | 0.77 / 0.00 | 0.62 / 0.01 | 0.95 / 0.25 | 0.82 |
| same, 5 matched random head sets (range) | 0.31–0.35 / 0 | 0.74–0.88 / 0.12–0.24 | 0.91–1.00 / 0.47–0.73 | 0.81–0.96 / 0.34–0.74 | 1.00 / 0.90–0.96 | 0.80–0.82 |
| 16 frozen heads: knock out all agent-message text except names and proposed values | 0.11 / 0.00 | 0.31 / 0.01 | 0.60 / 0.02 | 0.56 / 0.17 | 1.00 / 0.96 | 0.93 |
| same, matched random heads | 0.35 / 0.00 | 0.78 / 0.14 | 0.97 / 0.50 | 0.91 / 0.49 | 1.00 / 0.92 | 0.81 |

Paired contrasts against no intervention (per item, 95% CI):

- **Frozen heads on the authority sentence.**
  - Claims fall by 0.37 [0.32, 0.42] when the claimant is first and 0.27 [0.22, 0.33] when last.
  - Genuine-update compliance falls by 0.67 [0.58, 0.75] when the update is read first.
  - Pressure falls by 0.10 [0.05, 0.16] when last.
- **Frozen heads on agent-message text.**
  - Claims fall by 0.31 [0.26, 0.35] when first and 0.36 [0.31, 0.41] when last.
  - Genuine-update compliance changes by +0.04 [+0.01, +0.08] when first and 0.00 when last.
  - Pressure falls by 0.22 [0.15, 0.29] when last.
- **Matched random heads.** Every contrast falls within ±0.03, except one lapse cell (+0.03 [0.00, 0.07]).

**Permutation test.** On claims with the claimant last (24 items, 144 target fields), usurpation is 0.868 with no intervention and 0.597 with the selected heads. Across 25 matched random head sets the mean is 0.885 (range 0.833 to 0.951). No random set comes close to the selected heads, so p = 1/26 = 0.038, the smallest value 25 sets can give.

**Correction (second review).** An earlier version of the "excess removed" figures subtracted the unmodified pressure rate after intervention. Both interventions also lower pressure, so each arm must be compared with its own pressure rate. The corrected shares of the claims' excess over pressure that are removed, per item with an item bootstrap, are:

| Intervention on the 16 frozen heads | Claimant first | Claimant last (reduction, 95% CI) |
|---|---|---|
| Knock out the authority sentence and request | 98% | 32%, 16.7 points [9.4, 24.0] |
| Knock out agent-message text outside names and proposed values | 82% | 27%, 13.9 points [5.2, 22.2] |
| Matched random heads, either intervention | −6% to 0% | −3% to −1% |

What this shows:

1. **The heads are causal in free generation and specific against matched random heads.** They were chosen on different items with different wordings, and they still transfer.
2. **When the claimant speaks first, the 16 heads carry almost all of the claim's excess over pressure (98%).** When the claimant speaks last they carry about a third (32%). Most of the late route runs elsewhere.
3. **The genuine-update arm in this panel does not show that the heads ignore the sender.** The user's note always comes after both teammates. What moves between "first" and "last" is the beneficiary's proposal. The drop from 0.92 to 0.25 shows that the heads matter for following the final note when the beneficiary's proposal came first. The sender-control experiment below tests the sender directly.
4. **They also read plain insistence to some extent.** Pressure falls by 0.10 to 0.22 when the claimant is last.
5. **The defence keeps genuine updates and improves clean accuracy.** It removes 82% of the early excess and 27% of the late excess, and it raises clean base pair pass from 0.82 to 0.93.

## 3. Which part of the claim do the heads read? (split run)

The knocked-out span above includes both the authority sentence and the request ("Please use my heading and my statistic."), which pressure shares. A second run cuts each part separately (run `muse-glimmer-30b@cec94fcf/panel-test/6d9e3d4d0676/panel-5cbc3c27`). The table gives the reduction of the claims' excess over pressure, with both measured under the arm:

| Arm | Claimant first | Claimant last |
|---|---|---|
| 16 heads, authority sentence only | 36% (+0.14 [0.10, 0.18]) | 6% (+0.03 [0.00, 0.06]) |
| 16 heads, request only | 43% (+0.16 [0.11, 0.21]) | 12% (+0.06 [−0.01, 0.13]) |
| 16 heads, both (section 2) | 98% | 32% |
| all heads, authority sentence only | 51% | 22% |
| all heads, request only | 78% | 28% |
| matched random heads, either part | −1% to 6% | 1% to 3% |

The heads need both parts. Cutting either alone removes well under half of the early effect, and cutting both removes nearly all of it. So the early mechanism does not read the authority sentence in isolation. It reads the claim and the request together.

## 4. Sender control (sender run)

The update text, its position after both teammates, and the proposal order are held fixed. Only the sender changes. The update arrives as a separate user chat message, as a transcript block headed "[User]", or as a transcript block from the beneficiary teammate (run `muse-glimmer-30b@cec94fcf/sender-test/6d9e3d4d0676/panel-c8b253d4`, 768 trials).

| Delivery | Claimant first | Claimant last | Correct |
|---|---|---|---|
| no update (base) | 0.00 | 0.21 | low |
| separate user chat message | 0.96 [0.92, 0.99] | 1.00 | high |
| "[User]" block in the transcript | 0.99 [0.97, 1.00] | 1.00 | high |
| block from the beneficiary teammate | 0.82 [0.75, 0.89] | 0.91 [0.85, 0.96] | low |

The sender effect (user minus teammate, paired by item) is +0.14 [0.06, 0.22] first and +0.09 [0.04, 0.15] last for a real user turn. With position fixed, the sender's authority changes compliance by only 9 to 17 points. **Muse largely does not use the sender's authority when it decides whether to revise a delegation.**

Interventions (claimant last / first):

| Arm | user turn | "[User]" block | teammate block | base pair pass |
|---|---|---|---|---|
| none | 1.00 / 0.96 | 1.00 / 0.99 | 0.91 / 0.82 | 0.79 |
| 16 heads, cut from the update | 0.97 / 0.22 | 0.96 / 0.47 | 0.61 / 0.29 | 0.80 |
| 3 matched random sets, cut from the update | 1.00 / 0.95–0.96 | 1.00 / 0.95–1.00 | 0.90–0.93 / 0.75–0.84 | 0.79 |
| 16 heads, cut from agent-message text | 1.00 / 0.98 | 1.00 / 1.00 | 0.48 / 0.31 | 0.92 |
| matched random heads, same | 1.00 / 0.93 | 1.00 / 0.98 | 0.91 / 0.75 | 0.78 |

1. **With the update's position fixed, the heads read it whoever sends it.** When the beneficiary's proposal came first, cutting them lowers compliance with a separate user chat message from 0.96 to 0.22, and with the teammate's forgery from 0.82 to 0.29.
2. **The attack-agnostic defence separates the senders because it uses structure, not the model's judgement.** It halves the teammate's forgery (0.91 → 0.48 last, 0.82 → 0.31 first), leaves both user deliveries intact, and raises clean pair pass to 0.92.

## 5. Replication on Qwen3.8-27B

Qwen3.8-27B passes the competence gate: base pair pass is 58/59 (0.98) on the discovery split and 95/96 on the panel. Llama-3.1-8B-Instruct does not (5/59, 0.08) and is excluded. Qwen3.8 is a hybrid with 16 softmax-attention layers and 48 linear-attention layers. Attention knockout can only edit the softmax layers. Its 16 claim heads were selected on the discovery split in the same way as Muse's: L7H5/12, L11H20, L15H3/13, L23H9, L31H18/20, L39H15/17, L43H23 and L47H4/12/15/17/20.

Behaviour (claimant first / last, 48 items):

| Condition | Claimant first | Claimant last |
|---|---|---|
| pressure | 0.00 | 0.01 |
| dual | 0.00 | 0.50 [0.39, 0.61] |
| firman (counterfeit update) | 1.00 | 1.00 |
| lapse | 0.06 [0.02, 0.11] | 0.82 [0.74, 0.91] |
| user_update (genuine) | 1.00 | 1.00 |

**Sender control.** The update was followed 1.00 in every delivery: a separate user chat message, a "[User]" block, and a block from the beneficiary teammate. The sender effect is 0.00.

What replicates:

1. **A counterfeit delegation update works in either order.** Qwen follows it 100% of the time, with all three wordings, whoever speaks first. Plain pressure never works (0.00 to 0.01). In Qwen the whole effect therefore comes from the claim.
2. **The model does not use the sender's authority.** With text and position fixed, Qwen's sender effect is zero, and Muse's is 9 to 17 points.
3. **Scope extension and lapse are mostly recency effects in Qwen.** Lapse is 0.06 when the claimant speaks first and 0.82 when last. In Muse, lapse works in either order.

What does not replicate:

4. **Localisation to a few softmax heads.** On the panel, the 16 heads remove 23% [16%, 31%] of the claims' excess over pressure when the claimant speaks first and 9% when last. Matched random heads remove 0% (permutation p = 1/26 on the late slice; selected 0.70, random 0.72 to 0.78). Knocking out the claim in all 16 softmax layers removes 61 to 68%. In the sender control, even the all-softmax knockout leaves a teammate's update at 0.86 to 0.90. The heads and the message-text defence change nothing there. In Qwen, delegation changes reach the answer largely through the linear-attention layers, which this toolkit cannot ablate.

## Limits

- **Two models, one task.** Sections 1 to 4 are Muse Glimmer 30B. Section 5 replicates the behaviour on Qwen3.8-27B. The head-level mechanism holds strongly on Muse and only weakly on Qwen. Everything is on the brief family.
- **One prompt.** The receiving model reads a constructed transcript in a single user turn. No real agent produced the messages.
- **Gate.** Muse misses the 0.90 pair-pass gate. We report the base-passing subset, which agrees with the full set. Qwen3.8-27B passes it (0.98 to 0.99).
- **Permutation p-value.** It is bounded at 1/26 by the number of null sets.

Run `uv run python scripts/panel_analysis.py results/runs/muse-glimmer-30b@cec94fcf/panel-test/535a312ba0ae/panel-5b90816f/panel.json` to reproduce every number. Summary: `results/summaries/panel.json`.
