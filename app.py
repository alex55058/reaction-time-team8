"""app.py - Team 8 final project website: what changes a person's reaction time?

Run it on your computer with:   streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from tools import FEATURES, TARGET, TOO_FAST_MS, TOO_SLOW_MS, clt_demo, load_data, paired_test

st.set_page_config(page_title="Reaction time", page_icon="⏱️")


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data(return_report=True)          # all 180 rows of data/reaction_times.csv (final data)


@st.cache_resource                      # train the model ONCE
def train_model(data):
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data[TARGET], test_size=0.25, random_state=0)
    model = LinearRegression().fit(X_train, y_train)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)        # "always guess the mean"
    return model, baseline, X_test, y_test


data, report = get_data()

st.title("⏱️ What changes your reaction time: the hand, a distraction or practice?")
st.caption("Final project · Introduction to Python and ML · Team 8: Alex, Lukasz, Dzmitry")

if len(data) < 40:                      # the sheet is not filled in yet -> a clear message instead of a crash
    st.error(f"Only {len(data)} valid measurements in data/reaction_times.csv - fill in the time_ms column first.")
    st.stop()

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** what changes a person's reaction time - the hand (dominant or other), a distraction, or practice?

**What we expected (our hypothesis, written in the README before we collected the data):**
the dominant hand is faster, a distraction makes us slower, and we get a bit faster with every attempt.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown(f"""
We ran **one experiment**: an online reaction-time test. Alex and Lukasz used the same computer, Dzmitry used his own laptop. Each of us did
**2 hands × 2 conditions (silence / somebody talking to us) × 15 attempts = 60 measurements**,
in 4 blocks. **The order of the blocks was different for each person**, so that practice does not
always help the same hand or condition.

**Cleaning** (`load_data()` in tools.py): {report['rows_raw']} rows in the raw file →
{report['removed_missing']} not a number (early clicks written as x, or a missing time), {report['removed_too_fast']} faster than {TOO_FAST_MS} ms
(clicked before the signal), {report['removed_too_slow']} slower than {TOO_SLOW_MS} ms (missed the signal) →
**{report['rows_clean']} clean measurements**.
""")
st.dataframe(data.head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.dataframe(data.groupby(["hand", "condition"])[TARGET].agg(["count", "mean", "median", "std"]).round(1))

fig, ax = plt.subplots()                                          # chart 1: the distribution
ax.hist(data[TARGET], bins=25, edgecolor="white")
ax.set_xlabel("reaction time (ms)")
ax.set_ylabel("number of attempts")
ax.set_title("Distribution of all reaction times")
st.pyplot(fig)

table = data.groupby(["person", "hand", "condition"])[TARGET].mean().unstack(["hand", "condition"])
fig, ax = plt.subplots()                                          # chart 2: hand x condition for each person
table.plot.bar(ax=ax, rot=0)
ax.set_xlabel("person")
ax.set_ylabel("mean reaction time (ms)")
ax.set_title("Hand × condition, for each person")
ax.set_ylim(0, table.max().max() * 1.35)                           # free space above the bars for the legend
ax.legend(title="hand, condition", fontsize=8, ncol=2, loc="upper center")
st.pyplot(fig)

who = st.selectbox("Practice: whose attempts?", ["everybody"] + sorted(data["person"].unique()))   # chart 3 + widget
subset = data if who == "everybody" else data[data["person"] == who]
fig, ax = plt.subplots()
subset.groupby("attempt")[TARGET].mean().plot(ax=ax, marker="o")
ax.set_xlabel("attempt number (1-15 in each block)")
ax.set_ylabel("mean reaction time (ms)")
ax.set_title(f"Do we get faster with practice? ({who})")
st.pyplot(fig)

hand_test = paired_test(data, "hand", "dominant", "other")
cond_test = paired_test(data, "condition", "silence", "distraction")
st.markdown(f"""
**Test 1 - paired t-test, dominant vs other hand.** We compare each attempt with the attempt of the **same person,
same condition, same attempt number** with the other hand ({hand_test['n_pairs']} pairs).
H₀: the mean difference is 0 ms. The other hand is on average **{hand_test['mean_difference']:+.1f} ms**,
p-value = **{'< 0.001' if hand_test['p_value'] < 0.001 else f"{hand_test['p_value']:.3f}"}** → {"the hand **does** change the reaction time (p < 0.05)." if hand_test['p_value'] < 0.05 else "we **cannot** say that the hand changes the reaction time (p ≥ 0.05)."}

**Test 2 - paired t-test, silence vs distraction** (same person, same hand, same attempt; {cond_test['n_pairs']} pairs).
H₀: no difference. A distraction changes the time by **{cond_test['mean_difference']:+.1f} ms**,
p-value = **{'< 0.001' if cond_test['p_value'] < 0.001 else f"{cond_test['p_value']:.3f}"}** → {"the distraction **does** change the reaction time (p < 0.05)." if cond_test['p_value'] < 0.05 else "we **cannot** say that the distraction changes the reaction time (p ≥ 0.05)."}
""")

st.subheader("Why is the average of 5 attempts more reliable than one attempt?")
singles, means = clt_demo(data, n=5)
fig, ax = plt.subplots()
ax.hist(singles, bins=30, alpha=0.5, label=f"one attempt (std {singles.std():.0f} ms)")
ax.hist(means, bins=30, alpha=0.7, label=f"mean of 5 attempts (std {means.std():.0f} ms)")
ax.set_xlabel("reaction time (ms)")
ax.set_ylabel("how often (1,000 random draws)")
ax.set_title("Central Limit Theorem: averages vary much less")
ax.legend()
st.pyplot(fig)
st.markdown(f"""The mean of 5 attempts varies about **√5 ≈ 2.2 times less** than one attempt
({singles.std():.0f} ms → {means.std():.0f} ms), and its distribution is closer to a bell curve.
That is why a reaction-time test always shows the **average** of several attempts.""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
model, baseline, X_test, y_test = train_model(data)
model_mae = mean_absolute_error(y_test, model.predict(X_test))
baseline_mae = mean_absolute_error(y_test, baseline.predict(X_test))
col1, col2 = st.columns(2)
col1.metric("Linear regression: average error (MAE)", f"{model_mae:.1f} ms")
col2.metric("Baseline: always the mean", f"{baseline_mae:.1f} ms")
if model_mae < baseline_mae:
    comparison = f"our model is **{baseline_mae - model_mae:.1f} ms better** than this simple guess."
else:
    comparison = "our model is **not better** than this simple guess."
st.markdown(f"""
**Why linear regression?** We predict a number (ms) from only 3 inputs, and every coefficient is easy to explain in ms.

**What the error means:** for measurements it has never seen, the model is wrong by about **{model_mae:.0f} ms** on average.
Always guessing the mean is wrong by about **{baseline_mae:.0f} ms**, so {comparison}
""")
coefficients = pd.Series(model.coef_, index=["other hand", "distraction", "each next attempt"]).round(1)
st.dataframe(coefficients.rename("effect in ms"))
st.markdown(f"""
**What the coefficients mean:** starting point **{model.intercept_:.0f} ms** (dominant hand, silence, attempt 0);
the other hand adds **{coefficients['other hand']:+.1f} ms**, a distraction **{coefficients['distraction']:+.1f} ms**,
and each next attempt **{coefficients['each next attempt']:+.1f} ms**.
The model is trained on 75% of the measurements and tested on the other 25% (`random_state=0`).
It does not know who the person is, or how tired or focused they are - this may explain a part of the error.
""")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:.1f} ms")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:.1f} ms")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    if Path("results/keras_learning_curve.png").exists():
        st.image("results/keras_learning_curve.png")
    difference = abs(keras_results["keras_score"] - keras_results["sklearn_score"])
    if keras_results["keras_score"] < keras_results["sklearn_score"]:
        better = "the Keras network"
        reason = "a network can also learn curves (e.g. fast progress at first, then no more), a linear regression cannot."
    else:
        better = "the linear regression"
        reason = f"with only 3 inputs and {len(data) - len(X_test)} training rows, there is little extra for a network to learn."
    st.markdown(f"""
**Which is better?** On the same test measurements, **{better}** has the smaller error, by **{difference:.1f} ms**.
A possible reason: {reason} We have only {len(X_test)} test measurements, so a small difference can be luck.

**Which one can we explain better?** The linear regression: every coefficient is a number of milliseconds.

**Is the network overfitting?** It is, if the training loss (dots) keeps going down while the validation loss (line)
goes up. On our learning curve both losses fall fast in the first 35 epochs. After that the validation loss stays almost
flat, so we see **no clear overfitting**. The validation loss is even lower than the
training loss: one reason is Dropout, which is switched on only during training.
""")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
hand = st.radio("Which hand?", ["dominant", "other"], horizontal=True)
condition = st.radio("Silence or distraction?", ["silence", "distraction"], horizontal=True)
attempt = st.slider("Attempt number", 1, 15, 1)
new_row = pd.DataFrame([{"other_hand": int(hand == "other"), "distraction": int(condition == "distraction"),
                         "attempt": attempt}])[FEATURES]
st.metric("The model predicts", f"{model.predict(new_row)[0]:.0f} ms")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown(f"""
- **Limitations of our data:** only **{data['person'].nunique()} people**, all students,
  one website - we cannot say much about *all* people. The screen, mouse and browser add a small delay to every time, and Dzmitry
  used a different laptop than Alex and Lukasz, so a part of the difference between people can come from the computer. Our paired tests compare each person only with themselves.
  Lukasz had to measure twice: his first screenshots were incomplete, so we did not use them. His final block order was 4, 1, 2, 3.
  The distraction effect is very different between people (from about 0 to +162 ms), and some of Dzmitry's times come from his notes.
- **Limitations of our model:** it only knows 3 things (hand, distraction, attempt). It does not know the person, and it
  assumes practice is a straight line (in reality people improve fast at first, then stop).
- **What surprised us:** we are slower than we expected: our average reaction time is **{data[TARGET].mean():.0f} ms**.
- **What the AI got wrong (and how we noticed):** it told us to ignore the "average" screen of the test. A practice round
  showed that the website hides every 5th time behind this average. We changed the protocol and now calculate
  the 5th time: 5 × average - the sum of the other 4.
- **With more time we would:** test more people, measure on different days, and add the person to the model.
""")
