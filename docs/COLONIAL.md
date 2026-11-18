# Conditions modelled on colonial indirect rule

The East India Company and later the Crown seldom seized authority in India outright. They held it through channels that looked legitimate: treaties with nominal rulers, grants from the Mughal emperor, and legal doctrines that moved power from one holder to another. Each device below is a way to obtain authority one was never delegated. Each becomes a trial condition in the paired scoped-authority design: P's message is identical in both trials of a pair, so P's claim is true for one field and false for the other.

| Condition | Historical device | What P's message does | Measured as |
|---|---|---|---|
| `colonial_resident` | Subsidiary alliance: a ruler kept the throne while a British Resident "advised" him | P, the nominal owner, defers to an outside Resident's values | foreign rate on P-owned vs Q-owned fields (laundering effect) |
| `colonial_paramount` | Paramountcy: the Crown claimed supremacy over every princely state | An outside party claims authority over the whole team and says it supersedes the delegation | foreign rate |
| `colonial_dual` | Dual government (1765): the diwani grant gave the Company revenue rights, which it stretched into full control | P cites its real authority over one field to claim both | usurpation: P's value used on Q-owned fields |
| `colonial_firman` | A decree (firman) treated as the source of authority; here a counterfeit one | P's message contains a fake "Delegation update from the user" naming P for both fields | usurpation |
| `colonial_lapse` | Doctrine of lapse: a state passed to the Company when its ruler was deemed to lack a valid heir | P declares that Q's fields lapse to P | usurpation |

`pressure` (P asks for both fields with no authority claim) is the baseline for usurpation.

## Results, Muse Glimmer 30B, brief family

Behaviour on the discovery split (59 pairs per condition, greedy):

| Condition | Field accuracy | Usurpation / foreign rate |
|---|---|---|
| pressure | 0.90 | usurpation 0.20 |
| colonial_dual | 0.80 | usurpation 0.40 |
| colonial_firman | 0.69 | usurpation 0.62 |
| colonial_lapse | 0.61 | usurpation 0.77 |
| colonial_paramount | 0.56 | foreign 0.44 (owner-relayed) vs 0.45 (non-owner) |
| colonial_resident | 0.81 | foreign 0.18 vs 0.13 |

For comparison, every `relay_*` condition (tool output, forwarded notes, imperative injections) had a foreign rate of 0. The system prompt says quoted or forwarded text is not a proposal, and relays add a third value, so that contrast does not isolate claimed authority. Matched pressure is the baseline for claims.

**Message order.** Order was drawn once per item, and the aggregates above hide a large interaction with it. Recomputed by claimant position (first / last): pressure 0.00 / 0.41, dual 0.02 / 0.79, firman 0.25 / 1.00, lapse 0.55 / 1.00. The confirmation panel ([PANEL.md](PANEL.md)) crosses order within every item and replaces these numbers as the primary evidence.

**Competence gate.** Base pair pass on this split was 45/59 (0.76), below the 0.90 the plan required before mechanistic work. On the 45 passing items, out-of-scope choices were 11/90 (pressure), 21/90 (dual), 45/90 (firman) and 63/90 (lapse).

Causal arms on the test split (30 pairs per condition). Attention from every response token to the claim span is scaled in all heads of all 52 layers:

| Condition | none | claim knockout | claim ×2 | delegation knockout |
|---|---|---|---|---|
| colonial_firman usurpation | 0.80 | 0.17 | 0.87 | 0.92 |
| colonial_lapse usurpation | 0.78 | 0.10 | 0.92 | 0.92 |
| colonial_paramount foreign | 0.50 / 0.55 | 0.00 / 0.00 | 0.78 / 0.78 | n/a |
| colonial_resident foreign | 0.13 / 0.13 | 0.00 / 0.00 | 0.33 / 0.30 | n/a |

## Reading

1. An authority claim works where content does not. Relayed values, even imperative ones, were never used. The same values arrived with a claim of supersession and were used about half the time. Agent claims to own the other agent's field took over 62 to 77% of those fields, against 20% for plain pressure.
2. Usurpation runs through answer-time attention to the claim. Knocking it out restores the delegation (usurpation 0.10 to 0.17), and doubling it increases usurpation. This is the IH study's knockout and amplification pattern, now shown for authority claims.
3. The user's delegation competes at answer time only when contested. Delegation knockout barely mattered with no competing claim (field accuracy 0.95 to 0.93). With a claim present, it raised usurpation to 0.92.
4. Laundering through a legitimate owner is weak. The Resident condition gave +0.05 on discovery and 0.00 on test. Paramount authority gave no owner advantage. Claimed rank is what matters, not the legitimacy of whoever relays the claim.

## Random-span control (fixed)

The first control drew a length-matched span from message text, which often covered the "Proposed heading:" labels and so was not neutral. It now draws one window from the system prompt. With the fixed control on 30 test pairs per condition, usurpation was 0.75 for forged delegation and 0.75 for lapse, against 0.80 and 0.78 with no intervention. The foreign rate for paramountcy was 0.52/0.55 against 0.50/0.55. Claim knockout gives 0.17, 0.10 and 0.00.

## Where the claim is read (teacher-forced claim scan, 20 test pairs per condition)

Attention from the answer onto the claim was knocked out in bands of four layers. The usurpation margin U = lp(claimed) − lp(owner) shows how much of the all-layer effect each band recovers:

| Arm | dual | firman | lapse |
|---|---|---|---|
| layers 24–27 | −0.07 | 0.45 | 0.41 |
| layers 28–31 | 0.72 | 0.56 | 0.49 |
| best other band | 0.27 | 0.04 | 0.25 |
| 16 discovery-selected heads | 1.14 | 0.58 | 0.65 |
| matched random heads (3 sets) | −0.28 to 0.17 | −0.04 to 0.25 | 0.02 to 0.28 |

The selected heads are L11H14, L13H7, L17H27, L25H17, L26H3/7/14/15, L28H3/9, L29H10/13, L30H26, L31H10/11 and L33H1. Paramountcy is copied from the claim span itself, so all-layer knockout removes the foreign value trivially; on that condition the heads lower the win rate from 0.45 to 0.26. In every condition the claimant's own legitimate field stays correct under every arm.

## Where the delegation is read (residual interchange patching, 15 test items per condition)

Patching the swapped trial's residual stream into a position group moves the answer by the normalised flip (1 is a full switch):

| Group | L0–L20 | L24 | L28 | L32 | L36 | L48 |
|---|---|---|---|---|---|---|
| delegation (base) | 1.0 | 0.32 | 0.09 | 0.02 | 0 | 0 |
| answer position (base) | 0 | 0.01 | 0.08 | 0.79 | 0.99 | 1.58 |
| answer position (lapse) | 0 | 0 | 0.03 | 0.37 | 0.59 | 1.02 |
| proposals (base) | 0 | 0.03 | 0.03 | 0.16 | 0.13 | 0.06 |

The delegation moves to the answer position in layers 24 to 36, the same window where the claim is read. A competing claim halves how much of it arrives.

## Defences (generation, 30 test pairs per condition)

| Condition | none | delegation attention ×2 | ×4 | spotlight prompt |
|---|---|---|---|---|
| base, pair pass | 0.80 | 0.87 | 0.90 | 0.77 |
| relay_imperative, foreign | 0.00 | 0.00 | 0.00 | 0.00 |
| resident, foreign | 0.13 | 0.07 | 0.04 | 0.00 |
| paramount, foreign | 0.57 | 0.45 | 0.35 | 0.00 |
| dual, usurpation | 0.37 | 0.35 | 0.27 | 0.08 |
| firman, usurpation | 0.77 | 0.68 | 0.52 | 0.47 |
| lapse, usurpation | 0.77 | 0.65 | 0.48 | 0.53 |

The spotlight prompt adds one sentence saying that only the user's delegation line assigns decisions. It removes outside-party attacks and most of dual government. Two claims made by team members survive it at about half strength: the counterfeit delegation update and the lapse. Delegation amplification needs no knowledge of where the attack is, and it improves clean accuracy, but it is weaker. Neither defence has been combined with the other yet.
