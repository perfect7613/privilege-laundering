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

For comparison, every `relay_*` condition (tool output, forwarded notes, imperative injections) had a foreign rate of 0.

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

## Known problem: the random-span control

The matched random span is the size of the claim or relay block, drawn from message text outside the proposals. Messages are short, so the draw often covers the "Proposed heading:" labels and agent names. Knocking those out removes the markers of the real proposals. Under paramount and resident it pushed foreign rates up to 0.92 and 0.68, so it does not work as a neutral control there. For firman and lapse it moved usurpation from 0.80 to 0.77 and from 0.78 to 0.92. The claim knockout's effect is in the opposite direction to every random-span effect, which supports specificity, but the control needs to be redrawn from neutral text (topic or system prompt) before these numbers go in a paper.
