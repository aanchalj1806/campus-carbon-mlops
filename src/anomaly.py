"""
anomaly.py - Flag days with abnormal electricity use (Isolation Forest).

Idea: electricity mostly depends on how many people are on campus and how hot
it is. We first estimate the "expected" electricity from occupancy and
temperature, then let an Isolation Forest look for days whose combination of
occupancy, temperature and *unexplained* electricity is unusual.
Typical causes on a real campus: equipment left on, faulty meters, leaks.

Run:  python src/anomaly.py
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.train import DATA_PATH, SEED  # noqa: E402

CONTAMINATION = 0.02  # expect roughly 2% of days to be anomalous


def detect_anomalies(df, contamination=CONTAMINATION):
    """
    Return a copy of df with three new columns:
        expected_kwh  - electricity predicted from occupancy and temperature
        excess_kwh    - actual minus expected electricity
        is_anomaly    - True for days the Isolation Forest flags
    """
    data = df.copy()
    drivers = data[["occupancy", "temperature_c"]]

    # Step 1: expected electricity for that occupancy and temperature
    baseline = LinearRegression().fit(drivers, data["electricity_kwh"])
    data["expected_kwh"] = baseline.predict(drivers).round(1)
    data["excess_kwh"] = (data["electricity_kwh"] - data["expected_kwh"]).round(1)

    # Step 2: Isolation Forest isolates unusual (occupancy, temperature, excess) combinations
    forest = IsolationForest(contamination=contamination, random_state=SEED)
    features = data[["occupancy", "temperature_c", "excess_kwh"]]
    data["is_anomaly"] = forest.fit_predict(features) == -1
    return data


if __name__ == "__main__":
    result = detect_anomalies(pd.read_csv(DATA_PATH))
    flagged = result[result["is_anomaly"]]
    print(f"Flagged {len(flagged)} of {len(result)} days as anomalous:\n")
    cols = ["date", "electricity_kwh", "expected_kwh", "excess_kwh", "occupancy", "temperature_c"]
    print(flagged[cols].to_string(index=False))
