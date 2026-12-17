"""
retrain.py - Automatic retraining when data drift is detected.

Flow:
  1. Get a new batch of data (normal, simulated new hostel, or a CSV file)
  2. Check it for drift against data/reference_data.csv
  3. If drift is detected:
       - split the new batch by date: older half -> training, newer half -> test
       - retrain all models on old data + new training half (new MLflow runs)
       - score the current champion and the new models on the SAME test set
         (the newest post-drift days)
       - promote the best new model to "champion" ONLY if its RMSE is lower
       - append the batch to campus_data.csv; if promoted, update reference_data.csv
  4. If no drift: keep the model unchanged

Run:
  python src/retrain.py                    # normal batch  -> expect "No drift detected"
  python src/retrain.py --simulate-hostel  # +30% hostel   -> expect drift + retraining
  python src/retrain.py --batch my.csv     # your own batch (same columns as campus_data.csv)
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.drift import check_drift, print_drift_result  # noqa: E402
from src.generate_data import generate_new_hostel_batch, generate_normal_batch  # noqa: E402
from src.train import (  # noqa: E402
    DATA_PATH, REFERENCE_PATH, build_features, evaluate, load_champion,
    print_table, register_champion, setup_mlflow, train_and_log,
)

API_URL = os.getenv("API_URL", "http://localhost:8000")


def banner(text):
    """Print a section header so the live demo is easy to follow."""
    print(f"\n{'=' * 60}\n {text}\n{'=' * 60}")


def notify_api():
    """Ask the running API (if any) to load the new champion. Returns True on success."""
    try:
        r = requests.post(f"{API_URL}/reload-model", timeout=30)
        return r.status_code == 200
    except requests.RequestException:
        return False


def run_retraining(simulate_hostel=False, batch_path=None, verbose=True):
    """
    Run the full drift -> retrain -> promote pipeline.
    Returns a summary dict (used by the dashboard's Monitoring tab).
    """
    log = print if verbose else (lambda *a, **k: None)

    # 1. Get the new batch
    banner("STEP 1: Load new data batch") if verbose else None
    if batch_path:
        batch, source = pd.read_csv(batch_path), f"file {batch_path}"
    elif simulate_hostel:
        batch, source = generate_new_hostel_batch(), "simulated new hostel (+30%)"
    else:
        batch, source = generate_normal_batch(), "simulated normal batch"
    batch = batch.sort_values("date").reset_index(drop=True)
    log(f"Source: {source} | {len(batch)} days ({batch['date'].iloc[0]} to {batch['date'].iloc[-1]})")

    # 2. Drift check
    banner("STEP 2: Check for data drift (Evidently)") if verbose else None
    drift = check_drift(batch)
    if verbose:
        print_drift_result(drift)

    summary = {"source": source, "drift": drift, "retrained": False, "promoted": False}
    _, old_version, old_type = load_champion()
    summary["old_version"], summary["old_model_type"] = old_version, old_type

    if not drift["drift_detected"]:
        banner("RESULT") if verbose else None
        log("No drift detected, model unchanged")
        log(f"Active model: version {old_version} ({old_type})")
        summary["active_version"] = old_version
        return summary

    # 3. Retrain on old data + older half of the new batch, test on the newer half
    banner("STEP 3: Drift detected -> retraining all models") if verbose else None
    setup_mlflow()
    old_data = pd.read_csv(DATA_PATH)
    half = len(batch) // 2
    new_train, new_test = batch.iloc[:half], batch.iloc[half:]
    train_df = pd.concat([old_data, new_train], ignore_index=True)
    log(f"Training rows: {len(old_data)} old + {len(new_train)} new = {len(train_df)}")
    log(f"Test rows: {len(new_test)} newest post-drift days (same test set for every model)")

    results = train_and_log(train_df, new_test, stage="retrain")
    champion, _, _ = load_champion()
    X_test, y_test = build_features(new_test)
    champ_metrics = evaluate(champion, X_test, y_test)
    if verbose:
        print_table(results + [{"name": f"Champion v{old_version}", **champ_metrics}],
                    "New models vs current champion on the post-drift test set:")

    best = results[0]
    summary.update({
        "retrained": True,
        "old_rmse": champ_metrics["rmse"],
        "new_rmse": best["rmse"],
        "new_model_type": best["name"],
        "candidates": [{k: r[k] for k in ("name", "rmse", "mae", "r2")} for r in results],
    })

    # 4. Promote only if the new model is better
    banner("STEP 4: Promotion decision") if verbose else None
    if best["rmse"] < champ_metrics["rmse"]:
        new_version = register_champion(best["model_uri"])
        train_df.to_csv(REFERENCE_PATH, index=False)          # new baseline for future drift checks
        summary.update({"promoted": True, "active_version": new_version})
        log(f"PROMOTED: {best['name']} (RMSE {best['rmse']:.4f}) beats champion v{old_version} "
            f"(RMSE {champ_metrics['rmse']:.4f})")
        log(f"'champion' now points to version {new_version}; reference_data.csv updated")
        api_ok = notify_api()
        summary["api_reloaded"] = api_ok
        log("API reloaded the new champion" if api_ok else
            "API not reachable: call POST /reload-model after starting it")
    else:
        summary["active_version"] = old_version
        log(f"KEPT: champion v{old_version} (RMSE {champ_metrics['rmse']:.4f}) is still better than "
            f"{best['name']} (RMSE {best['rmse']:.4f})")

    # The batch is real observed data, so keep it for future training either way
    pd.concat([old_data, batch], ignore_index=True).to_csv(DATA_PATH, index=False)
    log(f"Appended {len(batch)} days to campus_data.csv")

    banner("SUMMARY") if verbose else None
    log(f"Drift: {drift['drifted_count']}/{drift['total_columns']} columns ({drift['drift_share']:.0%})"
        f" | Retrained: yes | Promoted: {'yes' if summary['promoted'] else 'no'}"
        f" | Active model: version {summary['active_version']}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Drift check and automatic retraining")
    parser.add_argument("--simulate-hostel", action="store_true",
                        help="use a batch where a new hostel adds ~30%% occupancy and electricity")
    parser.add_argument("--batch", help="path to a CSV batch with the same columns as campus_data.csv")
    args = parser.parse_args()
    run_retraining(simulate_hostel=args.simulate_hostel, batch_path=args.batch)


if __name__ == "__main__":
    main()
