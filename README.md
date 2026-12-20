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
- Test: [Human Benchmark - Reaction Time Test](https://humanbenchmark.com/tests/reactiontime). It shows the time in ms after every attempt; we write down each one. Alex and Lukasz used the same computer (Alex's) and the same browser. Dzmitry did his 60 attempts on his own laptop (in Chrome).
- Each person: 2 hands × 2 conditions × 15 attempts = **60 measurements**, in **4 blocks of 15**.
- Distraction = somebody talks to you (asks questions, in the room or on a call) during the whole block. Silence = nobody talks.
- **The block order is different for each person**, so that practice does not always help the same hand or condition:

| Person | Block 1 | Block 2 | Block 3 | Block 4 |
|---|---|---|---|---|
| Alex | dominant, silence | dominant, distraction | other, silence | other, distraction |
| Lukasz | other, distraction | other, silence | dominant, distraction | dominant, silence |
| Dzmitry | other, silence | other, distraction | dominant, silence | dominant, distraction |

- **What went differently for Lukasz:** his first try, on his own computer, had missing and duplicated screenshots, so we did not use it and he did all 4 blocks again on Alex's computer. The order he really did them in was: block 4, 1, 2, 3, and he did no separate practice clicks before block 4.
- **What went differently for Dzmitry:** he is left-handed, so his dominant hand is the left one. He measured on his own laptop, not Alex's. He took screenshots of the "average" screens, and in the distraction blocks a few attempts have no screenshot: 683, 585, 684 (block 2) and 611, 335 (block 4), plus the averages 230 (block 1) and 367 (block 4). These numbers are from the notes he wrote during the test. In block 2 the average of the first round is missing, so the 5th time of that round is unknown and the cell is empty. In blocks 2 and 4 he did a few more attempts than 15; we kept the first 15, by order, not by value. His first screenshot (252 ms) was taken before block 1 started and is not in the data.
- **A test we removed:** at 19:05 a test was recorded on Alex's computer under Dzmitry's name, but it was done by somebody else (not a team member). It is not in our data.
- An early click ("Too soon!") is written as `x` and counts as one of the 15 attempts.
- After every 5 valid attempts the site shows only their average, not the 5th time. We calculate it: 5th time = 5 × average - the sum of the other 4 (exact to about 2-3 ms, because the average is rounded).
- Plan: 5 practice clicks before the first block, with the same hand (not recorded in the data).
- Every attempt is written down, also the bad ones (they are removed later by a rule, not by hand).

## Data
`data/reaction_times.csv` - one row per measurement: `person, hand, condition, block, attempt (1-15), time_ms`.
Collected by us on 20.12.2026: 180 attempts (3 people × 60), 3 of them early clicks and 1 unknown time, so 176 valid times.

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

## Results

We collected 176 valid reaction times, with an average of 318 ms. Using the non-dominant hand added about 7.9 ms (p = 0.573), so we could not show an effect of the hand. The distraction added about 66.2 ms (p < 0.001), so the distraction **does** make us slower in our data. But the effect is very different between people: about +162 ms for Dzmitry, +38 ms for Alex and about 0 ms for Lukasz, so most of it comes from one person. For prediction, the average error was 76.6 ms for the baseline, 73.9 ms for linear regression and 71.0 ms for Keras, so the models improved only a little on the baseline. We also found no practice effect: in the linear regression each next attempt adds about +0.2 ms.

## Limitations

- The sample is small (176 valid times, only 3 people), so small differences are hard to detect.
- The hand effect is not proven (p = 0.573). The distraction effect is significant, but it comes mostly from one person, and our t-test treats every pair as independent, although the pairs come from only 3 people.
- Dzmitry measured on a different computer, and some of his times come from his notes, not from screenshots.
- The models beat the baseline by less than 6 ms on average, so they add little predictive value.

## Future work

- Collect data from more people and more attempts, so that small differences are easier to detect.
- Try other kinds of distraction (noise, a phone) instead of only someone talking.
- Test the practice effect more closely, since our Results only report hand and distraction.

## Conclusion

Our question was what changes a person's reaction time. In our data, a distraction made us slower (+66.2 ms, p < 0.001), while the hand made no clear difference (+7.9 ms, p = 0.573) and we did not get faster with practice. The distraction effect was very different between people (from about 0 to +162 ms), so with only 3 people we cannot say how big it is for people in general. A larger sample would be needed.

## Who did what
| Member (first name) | What |
|---|---|
| Alex | GitHub repository and website (with Claude), measured own 60 reaction times |
| Lukasz | prompts for the AI, measured own 60 reaction times |
| Dzmitry | prompts for the AI, measured own 60 reaction times, checked his data against the screenshots |

## AI log
| Tool | What we asked | What was wrong / what we changed |
|---|---|---|
| Claude | Build the website, tools.py and the Keras notebook from our plan | It told us to ignore the "average" screen of the test, but every 5th time is hidden behind it. We changed the protocol and calculate the 5th time. |
| Claude | Read Alex's and Lukasz's times from the test page and write them in the CSV | The 5th time of each round is calculated, not read from the screen |
