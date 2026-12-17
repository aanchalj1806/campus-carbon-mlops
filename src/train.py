"""
train.py - Train and compare three regression models with MLflow.

Steps:
  1. Load data/campus_data.csv and build features
  2. Time-based split: first 80% train, last 20% test (no shuffling)
  3. Train LinearRegression, RandomForest and XGBoost
  4. Log params, RMSE, MAE, R2 and the model to MLflow (experiment "campus-carbon")
  5. Register the best model (lowest RMSE) as "campus-carbon-model" with alias "champion"
  6. Save the training rows to data/reference_data.csv (baseline for drift checks)

Run:  python src/train.py
View: mlflow ui --backend-store-uri sqlite:///mlflow.db   (then open http://localhost:5000)
"""

import logging
import os
import sys
import warnings
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")                  # keep the demo output readable
logging.getLogger("mlflow").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Settings shared by train.py, retrain.py, the API and the dashboard
# ---------------------------------------------------------------------------
SEED = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_PATH = DATA_DIR / "campus_data.csv"
REFERENCE_PATH = DATA_DIR / "reference_data.csv"

# MLflow stores everything locally. MLFLOW_DIR lets Docker put it on a shared volume.
MLFLOW_DIR = Path(os.getenv("MLFLOW_DIR", str(ROOT_DIR)))
TRACKING_URI = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
ARTIFACT_DIR = MLFLOW_DIR / "mlruns"
EXPERIMENT_NAME = "campus-carbon"
MODEL_NAME = "campus-carbon-model"
CHAMPION_ALIAS = "champion"

TARGET = "co2_kg"
FEATURES = [
    "electricity_kwh", "diesel_litres", "num_ac_units", "bus_trips", "occupancy",
    "is_holiday", "is_exam_week", "temperature_c", "day_of_week", "month",
]


def setup_mlflow():
    """Point MLflow at the local SQLite database and select (or create) the experiment."""
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_DIR.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def build_features(df):
    """Add calendar features and return (X, y). y is None if co2_kg is missing (e.g. API input)."""
    dates = pd.to_datetime(df["date"])
    data = df.copy()
    data["day_of_week"] = dates.dt.dayofweek
    data["month"] = dates.dt.month
    X = data[FEATURES].astype(float)          # co2_kg is never used as a feature
    y = data[TARGET] if TARGET in data else None
    return X, y


def time_split(df, train_frac=0.8):
    """Split by time: oldest 80% for training, newest 20% for testing."""
    df = df.sort_values("date").reset_index(drop=True)
    cut = int(len(df) * train_frac)
    return df.iloc[:cut], df.iloc[cut:]


def get_models():
    """The three candidate models, with fixed seeds."""
    return {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED),
    }


def evaluate(model, X, y):
    """Return RMSE, MAE and R2 for a fitted model."""
    pred = model.predict(X)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


def train_and_log(train_df, test_df, stage="initial"):
    """
    Train every candidate model, log each to MLflow as its own run, and
    return a list of result dicts sorted by RMSE (best first).
    """
    X_train, y_train = build_features(train_df)
    X_test, y_test = build_features(test_df)
    results = []
    for name, model in get_models().items():
        with mlflow.start_run(run_name=f"{name}-{stage}"):
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            mlflow.set_tag("stage", stage)
            mlflow.log_param("model_type", name)
            mlflow.log_params({k: v for k, v in model.get_params().items()
                               if isinstance(v, (int, float, str, bool)) or v is None})
            mlflow.log_param("train_rows", len(train_df))
            mlflow.log_param("test_rows", len(test_df))
            mlflow.log_metrics(metrics)
            # cloudpickle: we trust our own models (MLflow 3 defaults to skops, which rejects tree models)
            info = mlflow.sklearn.log_model(
                model, name="model", input_example=X_train.head(3),
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                pip_requirements=["scikit-learn", "xgboost", "pandas"],  # skip slow auto-detection
            )
            results.append({"name": name, "model": model, "model_uri": info.model_uri, **metrics})
    return sorted(results, key=lambda r: r["rmse"])


def register_champion(model_uri):
    """Register a logged model and point the 'champion' alias at the new version."""
    version = mlflow.register_model(model_uri, MODEL_NAME).version
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)
    return version


def load_champion():
    """
    Load the model behind the 'champion' alias.
    Returns (model, version, model_type). Raises an MLflow error if none is registered.
    """
    setup_mlflow()
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    model_type = mlflow.get_run(mv.run_id).data.params.get("model_type", "unknown") if mv.run_id else "unknown"
    return model, int(mv.version), model_type


def print_table(results, title):
    """Print a model comparison table."""
    print(f"\n{title}")
    print(f"{'Model':<18}{'RMSE':>10}{'MAE':>10}{'R2':>9}")
    print("-" * 47)
    for r in results:
        print(f"{r['name']:<18}{r['rmse']:>10.4f}{r['mae']:>10.4f}{r['r2']:>9.4f}")


def main():
    """Train, compare, register the best model, and save the drift reference data."""
    if not DATA_PATH.exists():
        sys.exit("data/campus_data.csv not found. Run: python src/generate_data.py")

    setup_mlflow()
    df = pd.read_csv(DATA_PATH)
    train_df, test_df = time_split(df)
    print(f"Train: {len(train_df)} days ({train_df['date'].iloc[0]} to {train_df['date'].iloc[-1]})")
    print(f"Test:  {len(test_df)} days ({test_df['date'].iloc[0]} to {test_df['date'].iloc[-1]})")

    results = train_and_log(train_df, test_df, stage="initial")
    print_table(results, "Model comparison on the test set (lower RMSE is better):")

    best = results[0]
    version = register_champion(best["model_uri"])
    print(f"\nBest model: {best['name']} (RMSE {best['rmse']:.4f})")
    print(f"Registered as '{MODEL_NAME}' version {version} with alias '{CHAMPION_ALIAS}'")

    train_df.to_csv(REFERENCE_PATH, index=False)
    print(f"Saved drift reference data to {REFERENCE_PATH.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
