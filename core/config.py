from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    project_root: Path
    experiments_dir: Path
    datasets_dir: Path
    random_seed: int = 42
    max_iterations: int = 5
    no_improvement_patience: int = 2
    optuna_trials: int = 15
    test_size: float = 0.2
    validation_size: float = 0.2
    n_jobs: int = -1
    max_parallel_models: int = 2
    time_limit_seconds: int = 3600
    min_improvement_delta: float = 0.001
    convergence_patience: int = 3
    ensemble_top_n: int = 3


def load_settings(project_root: Path | None = None) -> Settings:
    root = project_root or Path(__file__).resolve().parents[1]
    experiments_dir = root / "experiments"
    datasets_dir = root / "datasets"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        project_root=root,
        experiments_dir=experiments_dir,
        datasets_dir=datasets_dir,
        random_seed=int(os.getenv("AUTOML_RANDOM_SEED", "42")),
        max_iterations=int(os.getenv("AUTOML_MAX_ITERATIONS", "5")),
        no_improvement_patience=int(os.getenv("AUTOML_PATIENCE", "2")),
        optuna_trials=int(os.getenv("AUTOML_OPTUNA_TRIALS", "15")),
        test_size=float(os.getenv("AUTOML_TEST_SIZE", "0.2")),
        validation_size=float(os.getenv("AUTOML_VALIDATION_SIZE", "0.2")),
        n_jobs=int(os.getenv("AUTOML_N_JOBS", "-1")),
        max_parallel_models=int(os.getenv("AUTOML_MAX_PARALLEL_MODELS", "2")),
        time_limit_seconds=int(os.getenv("AUTOML_TIME_LIMIT_SECONDS", "3600")),
        min_improvement_delta=float(os.getenv("AUTOML_MIN_IMPROVEMENT_DELTA", "0.001")),
        convergence_patience=int(os.getenv("AUTOML_CONVERGENCE_PATIENCE", "3")),
        ensemble_top_n=int(os.getenv("AUTOML_ENSEMBLE_TOP_N", "3")),
    )
