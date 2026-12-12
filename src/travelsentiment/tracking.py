"""MLflow experiment tracking. Optional: if mlflow isn't installed, runs still work and log nothing.

mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path


@contextmanager
def run(name: str, params: dict):
    try:
        import mlflow
    except ImportError:
        yield None
        return
    mlflow.set_tracking_uri(f"sqlite:///{Path.cwd() / 'mlflow.db'}")
    mlflow.set_experiment("travel-review-sentiment")
    with mlflow.start_run(run_name=name) as active:
        mlflow.log_params(params)
        yield mlflow
    _ = active


def log_metrics(tracker, metrics: dict, step: int | None = None) -> None:
    if tracker is None:
        return
    tracker.log_metrics({k: v for k, v in metrics.items() if isinstance(v, int | float)}, step=step)
