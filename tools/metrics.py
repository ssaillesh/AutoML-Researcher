from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def compute_metrics(
    task_type: str,
    y_true,
    y_pred,
    y_proba=None,
) -> dict[str, float]:
    if y_pred is None:
        raise ValueError("y_pred cannot be None for metrics computation")
    
    if task_type == "classification":
        metrics: dict[str, float] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, average="weighted")),
        }
        if y_proba is not None:
            try:
                y_proba_arr = np.asarray(y_proba)
                if y_proba_arr.ndim == 1:
                    metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
                elif y_proba_arr.ndim == 2 and y_proba_arr.shape[1] == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba_arr[:, 1]))
                else:
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true, y_proba_arr, multi_class="ovr")
                    )
            except Exception:
                metrics["roc_auc"] = 0.0
        else:
            metrics["roc_auc"] = 0.0
        return metrics

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def primary_metric_name(task_type: str) -> str:
    return "f1" if task_type == "classification" else "rmse"


def metric_higher_is_better(task_type: str) -> bool:
    return task_type == "classification"


def metric_value_for_ranking(task_type: str, metrics: dict[str, Any]) -> float:
    primary = primary_metric_name(task_type)
    value = float(metrics[primary])
    if task_type == "regression":
        return -value
    return value
