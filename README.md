# 🌱 campus-carbon-mlops

An end-to-end MLOps system that **predicts the daily CO2 emissions of an Indian engineering college** (~3000 students, Indore), **monitors data drift**, and **retrains the model automatically** when drift is detected. Everything runs on a laptop with free, open-source tools.

## Problem statement

Indian campuses use a lot of grid electricity, diesel generators (during power cuts) and buses, but few track the CO2 this produces. Even fewer can tell when the campus has changed enough that their forecasts no longer hold, for example when a new hostel opens. This project:

1. Forecasts daily CO2 (kg) from operational data
2. Serves the forecast through a REST API
3. Detects when incoming data no longer looks like the training data (drift)
4. Retrains and promotes a new model only if it is more accurate
5. Shows trends, what-if savings and anomalies on a dashboard

## Architecture

```mermaid
flowchart LR
    A[generate_data.py<br/>synthetic campus data] --> B[train.py<br/>LR / RF / XGBoost]
    B -->|log runs + metrics| C[(MLflow<br/>tracking + registry)]
    C -->|champion alias| D[FastAPI<br/>/predict /health]
    D --> E[Streamlit dashboard]
    F[New data batch] --> G[drift.py<br/>Evidently]
    G -->|drift >= 30% of columns| H[retrain.py]
    H -->|new runs| C
    H -->|promote if RMSE better| C
    H -->|POST /reload-model| D
    E -->|Simulate new hostel| H
```

## Tech stack

| Purpose | Tool |
| --- | --- |
| Data and features | pandas, numpy |
| Models | scikit-learn (LinearRegression, RandomForest, IsolationForest), XGBoost |
| Experiment tracking and model registry | MLflow (local SQLite) |
| Drift detection | Evidently |
| Model serving | FastAPI + uvicorn |
| Dashboard | Streamlit + Plotly |
| Testing, CI/CD, containers | pytest, GitHub Actions, Docker Compose |

## Project structure

```
src/generate_data.py   synthetic daily data + new-hostel drift batch
src/train.py           trains 3 models, logs to MLflow, registers the champion
src/drift.py           Evidently drift check -> reports/drift_report.html
src/retrain.py         drift check -> retrain -> promote only if better
src/anomaly.py         Isolation Forest for abnormal electricity days
app/api.py             FastAPI service (/health, /predict, /reload-model)
app/dashboard.py       Streamlit dashboard (4 tabs)
tests/test_basic.py    3 pytest tests
```

## Setup (local, Python 3.11)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

python src/generate_data.py    # creates data/campus_data.csv
python src/train.py            # trains models, registers the champion
```

Run the services, each in its own terminal (with the venv activated):

```bash
uvicorn app.api:app --port 8000                          # API  -> http://localhost:8000/docs
streamlit run app/dashboard.py                           # UI   -> http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db        # MLflow -> http://localhost:5000
```

Tests: `pytest -v`

### With Docker

```bash
docker compose up --build
```
The API container generates the data and trains the first model on its first start (about 1 minute). Then open the same three URLs.

### Vercel static demo

The GitHub repository also includes a lightweight static dashboard that can be deployed on Vercel. It shows trends from the included simulated data, estimates emissions from the project's emission factors, calculates what-if savings, and demonstrates normal-vs-drifted batches. Vercel builds its data file from `data/campus_data.csv`.

To deploy, import this GitHub repository into Vercel. The included `vercel.json` configures the static build. The Vercel drift demo is browser-side only; it does not run Evidently or retrain/promote models. The full Streamlit dashboard, FastAPI service, MLflow registry, drift checks, and automatic retraining remain available through the local Docker setup above.

For a local preview:

```bash
node scripts/build-vercel-data.js
python -m http.server 8000 --directory public
```

Open `http://localhost:8000`.

## How to demo (about 5 minutes)

1. **Trends tab**: monthly CO2 by source, the yearly total, and electricity anomalies shown as red dots
2. **MLflow UI**: three runs in experiment `campus-carbon`, model `campus-carbon-model` with alias `champion`
3. **Predict tab**: enter a hot exam day and get the prediction from the API (shows the model version)
4. **Reduce Emissions tab**: move the sliders to see tonnes saved per year and the equivalent number of trees
5. **Monitoring tab**: press **Check a normal batch** and you'll see no drift. Press **Simulate new hostel added** and Evidently flags electricity, occupancy and CO2, the models retrain, the RMSEs are compared and the champion is promoted only if better. The sidebar shows the new model version the API is serving.

Terminal version of step 5:
```bash
python src/retrain.py                    # "No drift detected, model unchanged"
python src/retrain.py --simulate-hostel  # drift -> retrain -> promotion decision
```

To reset the demo: delete `mlflow.db` and `mlruns/`, stop the API, then rerun `generate_data.py` and `train.py`.

## About the data

The data is **simulated**, but the CO2 calculation uses real emission factors:

| Source | Factor | Basis |
| --- | --- | --- |
| Grid electricity | 0.71 kg CO2 / kWh | India's grid emission factor (CEA CO2 baseline database) |
| Diesel | 2.68 kg CO2 / litre | Standard diesel combustion factor |
| Campus bus trip | 12 kg CO2 / trip | Diesel bus, ~15 km round trip |

The generator models Indore's seasons (hot April–June, cool December–January), weekends, holidays, summer and winter breaks, exam weeks, more power cuts in summer, and Gaussian noise. The factors are constants at the top of `src/generate_data.py`.

**Note:** `co2_kg` is an exact formula of electricity, diesel and bus trips, so LinearRegression learns it almost perfectly (RMSE ≈ 0.03 kg). With real metered data, emissions would include unmeasured sources and noise, and the tree models would compete properly.

## Future scope

- Connect to real smart-meter, DG-set and transport logs instead of simulated data
- Add solar generation and battery storage as features and as reduction scenarios
- Scheduled drift checks (cron) and email or Slack alerts
- Forecast the next 7 days using weather forecasts
- Per-building breakdown and carbon budgets per department
- Track progress towards the campus's net-zero target
