# Simulated conversations: does the dialogue layer make recommendations more accurate?

Run: 2026-12-13, 100 conversations, `python eval_simulated.py --n 100 --seed 585`
(Claude Haiku 5.5; about US$0.22 and 30 minutes).

## Setup

- **Description search was text-only.** This run used text-mode semantic search, before photo
  + text (hybrid) became the default on the photo-search branch. A re-run on a machine with
  `data/images` and the photo vectors would use hybrid, so its numbers may differ.
- **No peeking.** The engine, search tools and assistant all use the data as of 2020-09-16, so
  they cannot see any purchase from the hold-out week (2020-09-16 to 09-22).
- **Sample.** 100 random customers who bought something in the hold-out week and had bought
  before 09-16. For each, one item they actually bought that week, picked at random, is the target.
- **Simulated customer.** A second LLM (also Claude Haiku 5.5) plays the customer. It knows only
  the target's product type and colour, never its name or ID. Turn 1 states the type only; later
  turns give the colour and say "don't mind" to anything else. Three turns per conversation.
- **Groups.** All three are compared on the same customer and the same target.

| Group | What it is |
|---|---|
| B3 | Engine + conversation (the full assistant) |
| B2 | Engine only, no conversation, no criteria: `recommend(customer, None)` |
| B2+ | Engine only, no conversation, given the correct type and colour as criteria: the result if the criteria were filled in perfectly |

A hit means the target is among the 12 items shown.

## Results

| Group | Hit rate | 95% CI (Wilson) |
|---|---|---|
| B3, target in any list shown during the conversation | 56% | 46%–65% |
| B3, target in the final list | 46% | 37%–56% |
| B2 | 7% | 3%–14% |
| B2+ | 59% | 49%–68% |

Paired comparisons (customers where only one of the two groups hit; two-sided sign test):

| Comparison | Only first hits | Only second hits | p |
|---|---|---|---|
| B3 any list vs B2 | 49 | 0 | < 0.001 |
| B3 final list vs B2 | 39 | 0 | < 0.001 |
| B3 any list vs B2+ | 0 | 3 | 0.25 |

- The conversation raises the hit rate from 7% to 56%, about 8 times.
- Extracting the criteria from what the customer says works about as well as filling them in
  perfectly (56% vs 59%, no significant difference).
- Every conversation showed a list, the first one at turn 1 (median).
- The final list scores lower than "any list" because in 10 conversations the customer asked to
  "see a few more" at turn 3 and the assistant replaced a list that already contained the target
  with similar items. A real customer who sees the item would click it, so "any list" is the main
  measure.

Cost: US$0.0022 per conversation. Input 1.54M tokens (plus 1.75M cache reads), output 0.10M.

## Limitations

- **This compares recommendation methods with each other, not recommendations with no
  recommendations.** The hit rate is an offline measure: it asks whether the system puts an item
  the customer was going to buy anyway into the list. It cannot tell whether the customer would
  have bought it without seeing the recommendation, so it does not measure added sales or revenue.
  That needs the online A/B test in the proposal (§3.4).
- The simulated customer knows the target's type and colour exactly. Real customers may describe
  what they want less precisely, so 56% is the result when the customer states the item clearly.
- One seed, 100 conversations; the same model plays the customer and the assistant.
- The price table is the 2020-09-23 version. This only affects price criteria, and the simulated
  customers never set a price.

Settings chosen by hand and not tuned or validated: seed 585, 3 turns, type and colour only,
one random target per customer, members only, "any list" as the main measure.
