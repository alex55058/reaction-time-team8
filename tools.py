"""tools.py - our data and helper functions (Team 8, Topic 2: reaction time).

app.py and keras_part.ipynb both use load_data(), so the website and the Keras network
work on exactly the same clean data.
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA_FILE = "data/reaction_times.csv"
TOO_FAST_MS = 100     # faster than 100 ms = clicked before the signal (humans need ~150 ms to react)
TOO_SLOW_MS = 1000    # slower than 1 s = not a reaction any more (looked away, missed the signal)
FEATURES = ["other_hand", "distraction", "attempt"]
TARGET = "time_ms"


def load_data(path=DATA_FILE, return_report=False):
    """Load the raw CSV and clean it, counting everything that gets removed.

    Steps (each one is counted in the report):
        1. Read the CSV and keep only our 6 columns.
        2. Clean the text columns: strip spaces and lowercase them
           ("Dominant " -> "dominant"). Unknown hand or condition values
           raise an error.
        3. Convert `time_ms` to a number. Empty cells and typos ("2O5")
           become NaN and are removed.
        4. Remove impossible times: below 100 ms (too early) or above
           1000 ms (not a real reaction).
        5. Add 0/1 columns for the model: `other_hand` and `distraction`.

    Args:
        path: path to the CSV file with the raw measurements.

    Raises:
        ValueError: if `hand` or `condition` contains an unexpected value.

    Returns:
        The cleaned data and the `report` dict with the row counts
        (rows_raw, removed_missing, removed_too_fast, removed_too_slow, rows_clean).
    """
    Args:
        path (str): the raw CSV file
        return_report (bool): if True, also return a dict with how many rows each step removed

    Returns:
        pd.DataFrame (and the report dict if return_report=True)

    Raises:
        ValueError: if a hand or condition value is not one we know
    """
    raw = pd.read_csv(path)                                          # 1. read
    report = {"rows_raw": len(raw)}
    data = raw[["person", "hand", "condition", "block", "attempt", "time_ms"]].copy()

    for column in ["person", "hand", "condition"]:                   # 2. clean the text
        data[column] = data[column].astype(str).str.strip().str.lower()
    unknown_hand = set(data["hand"]) - {"dominant", "other"}
    unknown_condition = set(data["condition"]) - {"silence", "distraction"}
    if unknown_hand or unknown_condition:
        raise ValueError(f"unknown values: hand {unknown_hand}, condition {unknown_condition}")

    data["time_ms"] = pd.to_numeric(data["time_ms"], errors="coerce")   # 3. text -> number
    missing = data["time_ms"].isna()
    report["removed_missing"] = int(missing.sum())
    data = data[~missing]

    impossible = (data["time_ms"] < TOO_FAST_MS) | (data["time_ms"] > TOO_SLOW_MS)   # 4. impossible times
    report["removed_too_fast"] = int((data["time_ms"] < TOO_FAST_MS).sum())
    report["removed_too_slow"] = int((data["time_ms"] > TOO_SLOW_MS).sum())
    data = data[~impossible]

    data["other_hand"] = (data["hand"] == "other").astype(int)          # 5. 0/1 columns for the model
    data["distraction"] = (data["condition"] == "distraction").astype(int)
    data["person"] = data["person"].str.capitalize()
    data = data.astype({"block": int, "attempt": int}).reset_index(drop=True)
    report["rows_clean"] = len(data)

    return (data, report) if return_report else data


def paired_test(data, column, a, b):
    """Paired t-test: the SAME person, the same other setting and the same attempt number, a vs b.

    Example: paired_test(data, "hand", "dominant", "other") compares each dominant-hand attempt
    with the other-hand attempt of the same person, same condition, same attempt number.

    Returns:
        dict {"n_pairs", "mean_a", "mean_b", "mean_difference", "t", "p_value"}
    """
        if column not in ("hand", "condition"):
        raise ValueError("column must be 'hand' or 'condition'")
        
    keys = ["person", "condition" if column == "hand" else "hand", "attempt"]
    wide = data.pivot_table(index=keys, columns=column, values=TARGET).dropna()   # one row = one pair
    result = stats.ttest_rel(wide[b], wide[a])
    return {"n_pairs": len(wide), "mean_a": wide[a].mean(), "mean_b": wide[b].mean(),
            "mean_difference": (wide[b] - wide[a]).mean(), "t": result.statistic, "p_value": result.pvalue}


def clt_demo(data, n=5, repeats=1000, seed=0):
    """Central Limit Theorem: single attempts vs the mean of n random attempts, repeated many times.

    Args:
        data: DataFrame containing the reaction-time column `TARGET`.
        n: number of attempts averaged in each sample (default 5).
        repeats: how many samples to draw (default 1000).
        seed: random seed, so the demo gives the same result every run.

    Returns:
        (singles, means): two NumPy arrays of length `repeats`
    """
    rng = np.random.default_rng(seed)
    times = data[TARGET].to_numpy()
    # Baseline: `repeats` single attempts drawn at random (with replacement)
    singles = rng.choice(times, size=repeats)
    # Draw `repeats` samples of n attempts each and average every sample
    means = rng.choice(times, size=(repeats, n)).mean(axis=1)
    return singles, means
