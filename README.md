# What changes your reaction time? (Team 8 · Topic 2)

Final project · Introduction to Python and Machine Learning · Kozminski University
Website: https://reaction-time-team8.streamlit.app

## Question and hypothesis (written before collecting the data)
**Question:** what changes a person's reaction time - the hand (dominant / other), a distraction, or practice?

**Hypothesis:**
1. Hand Dominance: Participants will complete the task faster using their dominant hand than their non-dominant hand.

2. Distraction: Participants will take longer to complete the task when distracted by someone talking to them compared to when working in silence.

3. Practice Effect: Participants will complete the task faster with each successive attempt due to practice, with the greatest improvement occurring during the first few attempts.

## Experiment protocol
- Test: [Human Benchmark - Reaction Time Test](https://humanbenchmark.com/tests/reactiontime). It shows the time in ms after every attempt; we write down each one. All three of us used the same computer (Alex's) and the same browser.
- Each person: 2 hands × 2 conditions × 15 attempts = **60 measurements**, in **4 blocks of 15**.
- Distraction = somebody talks to you (asks questions, in the room or on a call) during the whole block. Silence = nobody talks.
- **The block order is different for each person**, so that practice does not always help the same hand or condition:

| Person | Block 1 | Block 2 | Block 3 | Block 4 |
|---|---|---|---|---|
| Alex | dominant, silence | dominant, distraction | other, silence | other, distraction |
| Lukasz | other, distraction | other, silence | dominant, distraction | dominant, silence |
| Dzmitru | other, silence | other, distraction | dominant, silence | dominant, distraction |

- **What went differently for Lukasz:** his first try, on his own computer, had missing and duplicated screenshots, so we did not use it and he did all 4 blocks again on Alex's computer. The order he really did them in was: block 4, 1, 2, 3, and he did no separate practice clicks before block 4.
- **Dzmitru, block 1:** he did 20 attempts by mistake. We kept the first 15, by order, not by value.
- An early click ("Too soon!") is written as `x` and counts as one of the 15 attempts.
- After every 5 valid attempts the site shows only their average, not the 5th time. We calculate it: 5th time = 5 × average - the sum of the other 4 (exact to about 2-3 ms, because the average is rounded).
- Plan: 5 practice clicks before the first block, with the same hand (not recorded in the data).
- Every attempt is written down, also the bad ones (they are removed later by a rule, not by hand).

## Data
`data/reaction_times.csv` - one row per measurement: `person, hand, condition, block, attempt (1-15), time_ms`.
Collected by us on 20.12.2026: 180 attempts (3 people × 60), 5 of them early clicks, so 175 valid times.

## Cleaning (`load_data()` in tools.py)
- Text → lower case without spaces; `time_ms` → a number (empty cells and typos are removed).
- Removed: times **< 100 ms** (clicked before the signal - nobody reacts that fast) and **> 1000 ms** (missed the signal).

## Files
| File | What it is |
|---|---|
| `app.py` | the website (Streamlit) |
| `tools.py` | `load_data()`, the paired t-test, the Central Limit Theorem demo |
| `keras_part.ipynb` | part I: the Keras network, run on our computer / Colab → `results/` |
| `data/` | our measurements |
| `results/` | the Keras learning curve, scores and model |

## Who did what
| Member (first name) | What |
|---|---|
| Alex | GitHub repository and website (with Claude), measured own 60 reaction times |
| Lukasz | prompts for the AI, measured own 60 reaction times |
| Dzmitru | prompts for the AI, measured own 60 reaction times |

## AI log
| Tool | What we asked | What was wrong / what we changed |
|---|---|---|
| Claude | Build the website, tools.py and the Keras notebook from our plan | It told us to ignore the "average" screen of the test, but every 5th time is hidden behind it. We changed the protocol and calculate the 5th time. |
| Claude | Read our times from the test page and write them in the CSV | The 5th time of each round is calculated, not read from the screen |
