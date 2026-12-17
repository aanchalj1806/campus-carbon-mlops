# One image runs all three services (mlflow, api, dashboard); docker-compose picks the command.
FROM python:3.11-slim

# libgomp1 is needed by xgboost on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# MLflow database and model files live here (a shared volume in docker-compose)
ENV MLFLOW_DIR=/app/mlflow_store \
    PYTHONUNBUFFERED=1

EXPOSE 5000 8000 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
