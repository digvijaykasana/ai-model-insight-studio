
from __future__ import annotations
import mlflow
from src.config.settings import SETTINGS

def setup_mlflow() -> None:
    mlflow.set_tracking_uri(SETTINGS.mlflow_tracking_uri)

def log_metrics(run_name: str, metrics: dict) -> None:
    setup_mlflow()
    with mlflow.start_run(run_name=run_name):
        for k, v in metrics.items():
            try:
                mlflow.log_metric(k, float(v))
            except Exception:
                pass
