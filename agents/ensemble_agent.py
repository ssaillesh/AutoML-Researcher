from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression

from core.llm_client import ask_llm
from tools.metrics import compute_metrics, metric_value_for_ranking


class EnsembleAgent:
    def build_ensembles(
        self,
        task_type: str,
        leaderboard: list[dict[str, Any]],
        split,
        top_n: int = 3,
    ) -> list[dict[str, Any]]:
        top_models = [m for m in leaderboard if m.get("artifact_path")][:top_n]
        if len(top_models) < 2:
            return []

        estimators = self._load_estimators(top_models)
        if len(estimators) < 2:
            return []

        x_train_full = pd.concat([split.x_train, split.x_valid], axis=0)
        y_train_full = pd.concat([split.y_train, split.y_valid], axis=0)

        results: list[dict[str, Any]] = []

        voting = self._build_voting(task_type, estimators)
        if voting is not None:
            try:
                voting.fit(x_train_full, y_train_full)
                y_pred = voting.predict(split.x_test)
                y_proba = None
                if task_type == "classification":
                    predict_proba = getattr(voting, "predict_proba", None)
                    if callable(predict_proba):
                        y_proba = predict_proba(split.x_test)
                metrics = compute_metrics(task_type, split.y_test, y_pred, y_proba)
                results.append(
                    {
                        "model_name": "ensemble_voting",
                        "best_params": {"members": [name for name, _ in estimators]},
                        "metrics": metrics,
                        "ranking_score": metric_value_for_ranking(task_type, metrics),
                        "artifact_path": "",
                        "ensemble": True,
                    }
                )
            except Exception:
                pass

        stacking = self._build_stacking(task_type, estimators)
        if stacking is not None:
            try:
                stacking.fit(x_train_full, y_train_full)
                y_pred = stacking.predict(split.x_test)
                y_proba = None
                if task_type == "classification":
                    predict_proba = getattr(stacking, "predict_proba", None)
                    if callable(predict_proba):
                        y_proba = predict_proba(split.x_test)
                metrics = compute_metrics(task_type, split.y_test, y_pred, y_proba)
                results.append(
                    {
                        "model_name": "ensemble_stacking",
                        "best_params": {"members": [name for name, _ in estimators]},
                        "metrics": metrics,
                        "ranking_score": metric_value_for_ranking(task_type, metrics),
                        "artifact_path": "",
                        "ensemble": True,
                    }
                )
            except Exception:
                pass

        if results:
            prompt = (
                "You are the Ensemble Agent. Summarize whether ensemble models improved "
                "over single models and why.\n"
                f"Top single models: {[m['model_name'] for m in top_models]}\n"
                f"Ensemble results: {results}"
            )
            reasoning = ask_llm(prompt)
            for result in results:
                result["reasoning"] = reasoning

        return results

    def _load_estimators(self, models: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        estimators: list[tuple[str, Any]] = []
        for model in models:
            model_name = model.get("model_name", "model")
            artifact = model.get("artifact_path", "")
            if not artifact:
                continue
            path = Path(artifact)
            if not path.exists() or path.suffix == ".pt":
                continue
            try:
                estimator = joblib.load(path)
                if estimator is not None:
                    safe_name = model_name.replace("-", "_")
                    estimators.append((safe_name, estimator))
            except Exception:
                continue
        return estimators

    def _build_voting(self, task_type: str, estimators: list[tuple[str, Any]]):
        if task_type == "classification":
            supports_proba = all(hasattr(est, "predict_proba") for _, est in estimators)
            voting = "soft" if supports_proba else "hard"
            return VotingClassifier(estimators=estimators, voting=voting)
        return VotingRegressor(estimators=estimators)

    def _build_stacking(self, task_type: str, estimators: list[tuple[str, Any]]):
        if task_type == "classification":
            return StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=2000),
                passthrough=False,
            )
        return StackingRegressor(estimators=estimators, passthrough=False)
