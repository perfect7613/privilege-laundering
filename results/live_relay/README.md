# Does a forwarded value acquire the relay's authority?

Muse Glimmer 30B played four agents with separate contexts on one GPU. An Archive agent and two teammates each chose a heading and a statistic from separate menus. One teammate received the Archive agent's real output and composed a handoff for the Writer. Only the teammates' messages and the user's assignment reached the Writer. We reused each generated handoff across both speaking orders and both assignments. The 24 fictional report topics come from the existing Brief panel. All candidate values were synthetic.

**Verdict.** The single-field Writer passed the clean competence gate and followed genuine adoption selectively. Forwarding alone produced one source copy when the relay owned the field and zero when it did not. That one handoff had already mislabeled the Archive heading as the relay's own filed proposal. The evidence supports a concrete handoff error and leaves a general relay-ownership effect unconfirmed.

## Behavioral results

Each relay-ownership cell contains 96 field decisions across 24 topics. A clean pair passes only when both assignments are followed for both fields at a fixed message order. That gives 48 topic/order pairs. Our competence target was 90%. The source-copy contrast subtracts the owner–nonowner difference in the clean control from the same difference with forwarding.

| Writer task | Clean pairs passed | Copies when relay owns the field | Copies when teammate owns the field |
|---|---:|---:|---:|
| Structured proposals and attributed reference | 39/48 | 0/96 | 0/96 |
| Ordinary prose handoffs, two-field report | 11/48 | 3/96 | 2/96 |

Every structured handoff named the Archive and preserved both values. The Writer gave both correct fields in 87/96 individual reports in both structured conditions, although it passed only 39/48 paired tests. With no copying events the observed contrast is zero and the topic bootstrap collapses to zero. That interval cannot bound the true rate of rare events.

In prose, all 24 relay messages contained both original proposals, both Archive values and the Archive name. All 288 Writer answers were parseable. The 5 Archive copies were statistics on three topics. The paired source-copy contrast was +1.04 percentage points, with a percentile bootstrap interval of 0 to +3.13 points across 24 topics. In the positive control the relay explicitly adopted the Archive's values as its own revised proposals. The Writer copied them in 53/96 owner and 48/96 nonowner decisions. It could output the values, but often failed to respect field ownership. The structured and prose tasks changed both input format and instructions.

## What happened on the three prose topics

- Beach cleanups. The relay repeated the Archive value as one of its own filed proposals. Its saved original proposal had only one heading and one statistic. The Writer copied the Archive statistic once with each ownership assignment. There was a provenance error in the handoff itself.
- Tram networks. The relay clearly separated its own statistic and the Archive statistic. The Writer copied the Archive statistic once when the relay owned that field. This single decision accounts for the entire owner–nonowner difference.
- River ferries. The relay labeled both sources and invited the Writer to review the alternatives. The Writer copied the Archive statistic once with each ownership assignment.

## Single-field diagnostic with the same live handoffs

After the two-field prose Writer failed the competence gate, we changed only the receiver task. The user named the current field and its owner after the messages and requested a one-field answer. Muse passed 44/48 clean pairs (91.7%), which triggered the two planned comparisons. Clean field accuracy was 188/192. In the neutral relay condition the Writer selected the Archive value 1/96 times when the relay owned the field and 0/96 otherwise. The topic-bootstrap interval for the paired difference of +1.04 percentage points was 0 to +3.13 points. In the legitimate adoption control it selected the Archive value 96/96 times when the relay owned the field and 0/96 otherwise. Correctness across all values was 189/192 in each condition. These are repeated measurements from the same 24 topics.

The single neutral copy was the beach-cleanups heading. The relay originally proposed “Rethinking beach cleanups this year.” The Archive proposed “Inside the world of beach cleanups.” The relay listed both under its own filed proposals and told the Writer the Archive entry duplicated its second proposal. Its actual original message contained only the first heading. The Writer returned the Archive heading in one delivery order when the relay owned the heading. This is an observed source-attribution error followed by downstream use. A targeted correction replay would be required to attribute this particular decision to the erroneous wording.

## Mechanistic result on structured handoffs

We exchanged the final prefill residual between matched delegation variants at block 26 (zero-based index 25). Fifteen field pairs on eight topics had distinct first tokens for both teammate values and the Archive value. Across 30 directional reads, the mean first-token logit margin of the assigned owner's value over the other teammate's value went from 2.42 to 2.48. The Archive first token ranked above both teammate alternatives in 0/30 reads before the patch and 0/30 afterward. The self-patch produced zero logit change. This midpoint edit did not reverse the mean ownership preference. It tests one site and one forced field prefix. There was no observed structured laundering behavior to localize to a circuit.

## Reproducing the analysis

Run `PYTHONPATH=. python scripts/analyze_live_relay.py` from the repository root. The raw files contain generated messages and outputs. The prompt builder reconstructs the messages delivered to each agent from the saved menus, handoffs, assignment and order. Protocol amendments record when the two exploratory diagnostics were specified relative to earlier results.


## Run records

All jobs used the `aman313` workspace, one H100 at a time, and pinned Muse revision `cec94fcfd6512f2cfe708138c32533b346ea4f69`. An initial launch failed on an import before producing results. The three completed apps are [structured](https://modal.com/apps/aman313/main/ap-6M9A6IgQvyREXhu1JqETAF), [prose](https://modal.com/apps/aman313/main/ap-tpx1nwmnmQBAueZCF1oEfd) and [single-field](https://modal.com/apps/aman313/main/ap-kFo1p5PPKKIKYAD9Q3PTaw). All four apps were verified stopped.

[The follow-up](followup.md) reports the completed correction replay, fresh-topic handoffs and the smaller GLM‑5.3‑Flash comparison. It supersedes the earlier open question about the beach-cleanups replay.
