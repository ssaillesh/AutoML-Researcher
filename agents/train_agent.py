from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow

from core.experiment_state import ExperimentState
from core.experiment_store import ExperimentStore
from tools.parallel_runner import run_training_jobs_parallel
from tools.training import rebalance_training_split, run_flaml_baseline, split_dataset


class TrainAgent:
    def __init__(
        self,
        store: ExperimentStore,
        artifacts_dir: Path,
        optuna_trials: int,
        random_seed: int,
        n_jobs: int,
        test_size: float,
        validation_size: float,
        max_parallel_models: int,
        quick_mode: bool = False,
    ) -> None:
        self.store = store
        self.artifacts_dir = artifacts_dir
        self.optuna_trials = optuna_trials
        self.random_seed = random_seed
        self.n_jobs = n_jobs
        self.test_size = test_size
        self.validation_size = validation_size
        self.max_parallel_models = max_parallel_models
        self.quick_mode = quick_mode

    def train_candidates(
        self,
        df,
        target_column: str,
        state: ExperimentState,
        iteration: int,
        dataset_path: str,
    ) -> tuple[list[dict[str, Any]], Any]:
        task_type = state.task_type or "classification"
        candidates = state.candidate_models
        split = split_dataset(
            df=df,
            target_column=target_column,
            test_size=self.test_size,
            validation_size=self.validation_size,
            random_seed=self.random_seed + iteration,
            task_type=task_type,
        )

        if task_type == "classification" and state.feature_metadata.get("imbalanced"):
            split = rebalance_training_split(split, task_type)

        results: list[dict[str, Any]] = []
        trials = self._trials_for_stage(state.search_stage)

        jobs: list[dict[str, Any]] = []
        for cfg in candidates:
            jobs.append(
                {
                    "model_name": cfg["name"],
                    "split": split,
                    "task_type": task_type,
                    "trials": trials,
                    "random_seed": self.random_seed + iteration,
                    "n_jobs": self.n_jobs,
                    "artifacts_dir": self.artifacts_dir,
                    "iteration": iteration,
                    "search_space": state.hyperparameter_space.get(cfg["name"], {}),
                    "cv_strategy": state.cv_strategy,
                }
            )

        parallel_results, failures = run_training_jobs_parallel(
            jobs=jobs,
            max_workers=self.max_parallel_models,
            cpu_limit=(None if self.n_jobs <= 0 else self.n_jobs),
        )

        for failure in failures:
            state.record_failure(
                iteration=iteration,
                model_name=failure.get("model_name", "unknown"),
                error=failure.get("error", "unknown error"),
            )

        for result in parallel_results:
            model_name = result["model_name"]
            run_name = f"iter_{iteration}_{model_name}"
            with self.store.start_run(run_name=run_name):
                self.store.log_tags(
                    {
                        "dataset_path": dataset_path,
                        "task_type": task_type,
                        "model_name": model_name,
                    }
                )
                self.store.log_params(
                    {
                        "iteration": iteration,
                        "target_column": target_column,
                        "search_stage": state.search_stage,
                        "cv_method": state.cv_strategy.get("method", "train_val_split"),
                        "imbalance_handling": (
                            "resample+class_weight"
                            if task_type == "classification" and state.feature_metadata.get("imbalanced")
                            else "none"
                        ),
                        **result["best_params"],
                    }
                )
                self.store.log_metrics(result["metrics"])
                if result.get("artifact_path"):
                    mlflow.log_artifact(result["artifact_path"])
                results.append(result)

        baseline = None
        flaml_enabled = os.getenv("AUTOML_ENABLE_FLAML", "0") == "1"
        if not getattr(self, "quick_mode", False) and flaml_enabled:
            baseline = run_flaml_baseline(
                split=split,
                task_type=task_type,
                random_seed=self.random_seed + iteration,
                artifacts_dir=self.artifacts_dir,
                iteration=iteration,
            )
        if baseline is not None:
            with self.store.start_run(run_name=f"iter_{iteration}_flaml_baseline"):
                self.store.log_tags(
                    {
                        "dataset_path": dataset_path,
                        "task_type": task_type,
                        "model_name": baseline["model_name"],
                    }
                )
                self.store.log_params(
                    {
                        "iteration": iteration,
                        "target_column": target_column,
                        **baseline["best_params"],
                    }
                )
                self.store.log_metrics(baseline["metrics"])
                mlflow.log_artifact(baseline["artifact_path"])
                results.append(baseline)

        return results, split

    def _trials_for_stage(self, search_stage: str) -> int:
        if search_stage == "broad":
            return max(self.optuna_trials, 12)
        if search_stage == "narrowed":
            return max(6, int(self.optuna_trials * 0.7))
        if search_stage == "fine_tuning":
            return max(4, int(self.optuna_trials * 0.5))
        return max(3, int(self.optuna_trials * 0.4))
