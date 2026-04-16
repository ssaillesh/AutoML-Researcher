from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def infer_task_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        unique_values = series.nunique(dropna=True)
        if unique_values <= 20:
            return "classification"
        return "regression"
    return "classification"


def profile_dataset(
    df: pd.DataFrame,
    target_column: str,
    output_dir: Path,
    generate_html: bool = True,
) -> dict[str, Any]:
    missing = df.isna().sum().to_dict()
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    target = df[target_column]
    task_type = infer_task_type(target)

    profile: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target_column": target_column,
        "task_type": task_type,
        "missing_values": missing,
        "column_dtypes": dtypes,
        "target_distribution": target.value_counts(dropna=False).head(20).to_dict(),
        "class_imbalance_ratio": None,
    }

    if task_type == "classification":
        counts = target.value_counts(dropna=False)
        if len(counts) > 0:
            profile["class_imbalance_ratio"] = float(counts.max() / max(1, counts.min()))

    if generate_html:
        try:
            from ydata_profiling import ProfileReport

            output_dir.mkdir(parents=True, exist_ok=True)
            report_path = output_dir / "data_profile.html"
            report = ProfileReport(df, minimal=True, title="AutoML Dataset Profile")
            report.to_file(str(report_path))
            profile["profile_report"] = str(report_path)
        except Exception as exc:  # pragma: no cover - optional dependency and runtime
            profile["profile_report_error"] = str(exc)

    return profile
