from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import mlflow


@dataclass
class ExperimentStore:
    tracking_dir: Path
    experiment_name: str = "automl_researcher"

    def __post_init__(self) -> None:
        mlflow.set_tracking_uri(self.tracking_dir.as_uri())
        mlflow.set_experiment(self.experiment_name)

    def start_run(self, run_name: str):
        return mlflow.start_run(run_name=run_name)

    @staticmethod
    def log_params(params: dict[str, Any]) -> None:
        clean: dict[str, Any] = {}
        for key, value in params.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            else:
                clean[key] = json.dumps(value, default=str)
        mlflow.log_params(clean)

    @staticmethod
    def log_metrics(metrics: dict[str, float]) -> None:
        mlflow.log_metrics(metrics)

    @staticmethod
    def log_tags(tags: dict[str, str]) -> None:
        mlflow.set_tags(tags)
