"""
drift.py - Data drift detection with Evidently.

Compares a new batch of data with data/reference_data.csv (the data the
champion model was trained on). Each column is tested statistically
(K-S test for numbers, Z-test for 0/1 flags). If a column's p-value is
below 0.05, that column has drifted.

Drift rule: drift_detected = True if share of drifted columns >= 0.3

Run:  python src/drift.py              (checks a simulated new-hostel batch)
Output: reports/drift_report.html
"""

import sys
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.train import REFERENCE_PATH  # noqa: E402

DRIFT_SHARE_THRESHOLD = 0.3                     # drift if >= 30% of columns drifted
REPORT_PATH = ROOT_DIR / "reports" / "drift_report.html"


def check_drift(new_batch, reference=None, report_path=REPORT_PATH):
    """
    Compare `new_batch` with the reference data.

    Returns a dict:
        drift_detected  - True if share of drifted columns >= DRIFT_SHARE_THRESHOLD
        drift_share     - share of columns that drifted (0..1)
        drifted_count   - number of drifted columns
        total_columns   - number of columns tested
        columns         - {column: {"drifted": bool, "p_value": float, "test": str}}
        report_path     - where the HTML report was saved
    """
    if reference is None:
        reference = pd.read_csv(REFERENCE_PATH)
    cols = [c for c in reference.columns if c != "date"]   # dates always "drift", so skip them

    report = Report([DataDriftPreset(drift_share=DRIFT_SHARE_THRESHOLD)])
    snapshot = report.run(current_data=new_batch[cols], reference_data=reference[cols])

    # Read the per-column test results out of the Evidently snapshot
    columns = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if config.get("type", "").endswith("ValueDrift"):
            p_value = float(metric["value"])
            columns[config["column"]] = {
                "drifted": p_value < config["threshold"],
                "p_value": p_value,
                "test": config["method"].replace(" p_value", ""),
            }

    drifted_count = sum(c["drifted"] for c in columns.values())
    drift_share = drifted_count / len(columns)

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(report_path))

    return {
        "drift_detected": drift_share >= DRIFT_SHARE_THRESHOLD,
        "drift_share": drift_share,
        "drifted_count": drifted_count,
        "total_columns": len(columns),
        "columns": columns,
        "report_path": str(report_path),
    }


def print_drift_result(result):
    """Print the drift check as a readable table."""
    print(f"{'Column':<18}{'Test':<8}{'p-value':>12}  Drifted?")
    print("-" * 50)
    for col, info in result["columns"].items():
        flag = "YES" if info["drifted"] else "no"
        print(f"{col:<18}{info['test']:<8}{info['p_value']:>12.2e}  {flag}")
    print("-" * 50)
    print(f"Drifted columns: {result['drifted_count']}/{result['total_columns']} "
          f"= {result['drift_share']:.0%} (threshold {DRIFT_SHARE_THRESHOLD:.0%})")
    print(f"Drift detected: {result['drift_detected']}")


if __name__ == "__main__":
    from src.generate_data import generate_new_hostel_batch, generate_normal_batch

    print("== Normal batch (same conditions as training) ==")
    print_drift_result(check_drift(generate_normal_batch()))
    print("\n== New hostel batch (+30% occupancy and electricity) ==")
    result = check_drift(generate_new_hostel_batch())
    print_drift_result(result)
    print(f"\nHTML report saved to {Path(result['report_path']).relative_to(ROOT_DIR)}")
