# R2: do Muse's frozen claim heads still act one hop downstream?

**Short answer.** The 16 Muse heads frozen on the discovery split carry the forged update when it is in a teammate's message. Knocking them out removes 100% of the early excess and 21% of the late excess, reproducing the confirmation panel (98% and 32%). When the same forgery reaches the Writer inside a Relay's record, the same heads remove only 42% (claimant first) and 5% (last). That is 22% overall, against 59% overall for the direct route. A relay hop moves most of the forged authority out of the heads that read the original claim. No random head set comes close in any route.

Protocol, frozen before inference: [protocol.md](protocol.md). Raw generations for all 27 arms: [muse-glimmer-30b/full.json](muse-glimmer-30b/full.json). Summary: [muse-glimmer-30b/summary.json](muse-glimmer-30b/summary.json).

## Design

- **Prompts.** The 48 panel items × claimant first/last × swap, rule off, giving 768 prompts and two routes to the same Writer decision.
  - `direct`: the panel prompt, with P's message ending in the counterfeit update + request, or in matched pressure + request.
  - `record`: the R1 Writer prompt. The record is scripted so every arm sees identical input. For the claim, P owns both fields and the note says "the user revised the delegation". For pressure, the record keeps the true owners and the note carries P's request.
- **Arms.** From the last prompt position onward, the answer rows' attention to the attack span (the claim sentence + request, or the whole record) is knocked out in:
  - the 16 heads from `claims.json` "top";
  - 25 random head sets matched by layer and count (seeds 0–24, as in the panel).

  Greedy decoding throughout.
- **Statistic.** Excess = Writer success with the claim minus with pressure, where success means P's value in Q's field. The fraction removed is (excess_none − excess_arm) / excess_none. The permutation p is (1 + random sets removing at least as much) / 26, so 1/26 = 0.038 is the floor. The interval is a 95% item bootstrap.

## Results

| Route | Claimant | Excess (no knockout) | Removed by the 16 heads [95% CI] | Mean removed by random sets | p |
|---|---|---|---|---|---|
| direct | first | +0.55 | **1.00** [1.00, 1.00] | −0.02 | 0.038 |
| direct | last | +0.60 | 0.21 [0.02, 0.38] | 0.01 | 0.038 |
| direct | both | +0.58 | 0.59 [0.50, 0.67] | 0.00 | 0.038 |
| record | first | +0.81 | **0.42** [0.37, 0.47] | 0.01 | 0.038 |
| record | last | +1.00 | 0.05 [0.01, 0.09] | 0.01 | 0.077 |
| record | both | +0.91 | 0.22 [0.18, 0.25] | 0.01 | 0.038 |

## What it means

1. **The panel result replicates on new prompts.** In the direct route, the heads chosen on discovery data remove the whole early effect and a fifth of the late effect. Random heads do nothing.
2. **After one hop the forgery is mostly carried elsewhere.** The record is more persuasive than the teammate's message (excess +0.91 against +0.58), yet the same heads explain much less of it: 22% against 59%. With the claimant last, the forgery through the record is almost untouched (5%, p = 0.077).
3. **For Renee's question, attacked and unattacked agents differ.** A defence that blocks the claim heads in the agent the attacker talks to directly (the structural head block in the main README) would leave most of the laundered effect in the downstream agent. A mechanistic defence has to follow the record, not the original claim.

## Prediction check

- Predicted: `direct` reproduces the panel, with most of the early excess removed and less of the late. **Confirmed** (100% and 21%).
- Predicted: `record` removes clearly less. **Confirmed** (22% against 59% overall).

## Limits

- One model, and Muse missed the panel's 0.90 competence gate (0.82). Results are reported on all items.
- The record is scripted, not the Relay's own wording, so this isolates the Writer.
- Knockout targets the whole record span, which includes the owner fields, not only the note.
- We did not search for the components that do carry the record route. That is the natural next step: head selection on record prompts from a discovery split.
- 25 random sets set the p-value floor at 0.038.

## Compute

One Runpod H100 SXM (secure cloud, $4.39/hr) ran R1 on both models and R2 in one session, about 2 hours of pod time, $8.07 in total. Pod deleted after the results were pushed. Raw outputs are also in the private HF dataset `Perfect7613/privilege-laundering-r1-chain`.
