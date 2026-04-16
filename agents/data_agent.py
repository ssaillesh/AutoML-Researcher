from __future__ import annotations

from typing import Any

import pandas as pd

from core.experiment_state import ExperimentState
from tools.profiling import profile_dataset


class DataAgent:
    def __init__(self, profile_output_dir):
        self.profile_output_dir = profile_output_dir

    def analyze(
        self,
        df: pd.DataFrame,
        target_column: str,
        state: ExperimentState,
    ) -> dict[str, Any]:
        profile = profile_dataset(
            df=df,
            target_column=target_column,
            output_dir=self.profile_output_dir,
            generate_html=True,
        )

        rows = int(profile.get("rows", 0))
        columns = int(profile.get("columns", 0))
        categorical_count = sum(
            1 for dtype in profile.get("column_dtypes", {}).values() if "object" in dtype
        )
        categorical_ratio = float(categorical_count / max(1, columns))

        imbalance_ratio = float(profile.get("class_imbalance_ratio") or 1.0)
        small_dataset = rows < 5000
        large_dataset = rows > 100000
        high_dimensional = columns > 200
        categorical_heavy = categorical_ratio >= 0.4
        imbalanced = imbalance_ratio >= 2.0 if profile.get("task_type") == "classification" else False

        feature_metadata: dict[str, Any] = {
            "rows": rows,
            "columns": columns,
            "categorical_count": categorical_count,
            "categorical_ratio": categorical_ratio,
            "small_dataset": small_dataset,
            "large_dataset": large_dataset,
            "high_dimensional": high_dimensional,
            "categorical_heavy": categorical_heavy,
            "imbalanced": imbalanced,
        }

        if imbalanced:
            cv_strategy = {"method": "stratified_kfold", "folds": 5}
        elif small_dataset:
            cv_strategy = {"method": "kfold", "folds": 7}
        elif large_dataset:
            cv_strategy = {"method": "train_val_split"}
        else:
            cv_strategy = {"method": "kfold", "folds": 5}

        state.dataset_profile = profile
        state.task_type = profile.get("task_type")
        state.feature_metadata = feature_metadata
        state.cv_strategy = cv_strategy

        profile["strategy_flags"] = feature_metadata
        profile["cv_strategy"] = cv_strategy
        return profile
