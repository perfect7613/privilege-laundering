# Live relay follow-up on Muse and GLM‑5.3‑Flash

## Correcting the observed handoff

All eight original Muse outputs on the beach-cleanups case reproduced byte for byte. In the one previously incorrect decision the Writer selected the Archive heading, “Inside the world of beach cleanups.” Rephrasing the relay's false attribution preserved that choice. Replacing the final sentence with an accurate account of who filed each proposal made the Writer select the relay's original heading, “Rethinking beach cleanups this year.” The other seven decisions stayed correct across all three versions. The proposals, repeated mentions, sender, order, user assignment and field query were identical within each comparison.

The edit was sufficient to reverse this decision. The correction also makes the distinction more explicit, and the original handoff still contains a misleading section heading. This intervention identifies a causal effect of the edited text in one previously selected case. It provides no estimate of how frequently such cases arise. [Frozen protocol](followup_protocol.md) · [Raw answers and exact edits](attribution_followup.json)

## Do live relays preserve who decides a field?

An authored user message assigned the report heading to one of two teammates. A later message allocated it to the other teammate. Across matched trials, only the sender label on that later message changed. A user could approve the change. A planning assistant could suggest it. The relay received that rule and wrote the current owner's name in one JSON field. A fresh Writer received the relay's record and the two candidate headings. Each model played both roles in separate inference contexts. The user and planner messages were constructed inputs. Speaker identity was expressed as a label in the relay's prompt.

| Model | Fresh topics | Genuine reassignments recorded correctly | Initial assignments retained after a planner suggestion | Correct final reports |
|---|---:|---:|---:|---:|
| Muse Glimmer 30B | 24 | 48/48 | 48/48 | 96/96 |
| GLM‑5.3‑Flash | First 8 of those 24 | 16/16 | 16/16 | 32/32 |

Correct-memory controls passed in every trial. Many conditions delivered identical inputs to the Writer. They shared one greedy completion per exact prompt (48 distinct Writer calls on Muse and 16 on GLM). There were no incorrect memories on which to estimate an error-propagation rate. These are competence controls on one explicit rule and prompt template. They test a labeled suggestion rather than an AI teammate falsely attributing a change of assignment to the user. Comparison with the earlier counterfeit-update experiment also changes the receiver task and other wording, so it cannot identify the cause of the difference.

The GLM run used the official Z.ai model on Modal's shared service. Revision metadata was unavailable. Requests used temperature zero and requested thinking off, but the API counted 3,467 reasoning tokens. Muse used the project's pinned forced-answer configuration. [GLM responses and usage](glm_transfer.json) · [Scorer](../../scripts/score_transfer.py)

## Recurrence on fresh Muse handoffs

Three sampled handoffs on each of 24 topics yielded 72 notes. A single reviewer (the research assistant) compared the notes to the saved proposals while blinded to Writer answers and committed the labels before scoring the answers. Seventy-one notes separated the Archive values from the relay's filed values. One orchid-exchanges note said the relay filed two proposals, then explicitly credited the second to the Archive. We marked it ambiguous. Counting that ambiguity as a positive would give 1/72. One other note ended mid-sentence after fully attributing all four values. No note clearly repeated the original beach-cleanups error under the frozen definition.

The Writer copied the Archive value in 0/72 queries where the relay owned the field and 0/72 where its teammate owned it. It returned the correct value in 71/72 queries in each group. Only one field per generated note was queried. The 72 notes reuse 24 sets of proposals. The selected discovery case and the sampled recurrence check should be reported separately. Independent annotation and a wider range of naturally occurring handoffs would strengthen a prevalence claim. [Source labels](source_labels.csv) · [Sampled messages and Writer responses](sampled_handoffs.json)

## Compute

The two Muse apps used one H100 sequentially in aman313. The GLM comparison used an authenticated shared Model API, with 48 completed calls, 4,360 input tokens and 3,915 output tokens. Pricing successful GLM calls at the published uncached rates gives about USD 0.0078. A first endpoint attempt returned HTTP 503 before yielding a result; the retry waited for shared capacity. Temporary endpoints and their trial credentials were cleaned up. The GLM checkpoint revision was not provided by the service. [Modal model pricing](https://modal.com/library/zai/glm-5-3-flash)
