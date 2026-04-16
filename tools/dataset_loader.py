from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def _resolve_dataset_path(dataset_path: str | None, datasets_dir: Path) -> Path:
    if dataset_path:
        path = Path(dataset_path)
        if path.is_dir():
            csvs = sorted(path.glob("*.csv"))
            if not csvs:
                raise FileNotFoundError(f"No CSV files found in directory: {path}")
            return csvs[0]
        return path

    csvs = sorted(datasets_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            "No dataset provided and no CSV files found under datasets/"
        )
    return csvs[0]


def load_dataset(
    dataset_path: str | None,
    datasets_dir: Path,
    target_column: Optional[str] = None,
) -> tuple[pd.DataFrame, str, Path]:
    path = _resolve_dataset_path(dataset_path, datasets_dir)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported dataset format: {path.suffix}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if target_column and target_column in df.columns:
        return df, target_column, path

    for candidate in ("target", "label", "y", "class"):
        if candidate in df.columns:
            return df, candidate, path

    return df, df.columns[-1], path
