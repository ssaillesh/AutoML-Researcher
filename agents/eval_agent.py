from __future__ import annotations

from typing import Any

from core.experiment_state import ExperimentState
from tools.metrics import primary_metric_name


class EvalAgent:
    def evaluate(
        self,
        state: ExperimentState,
        model_results: list[dict[str, Any]],
        ensemble_results: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        task_type = state.task_type or "classification"
        all_results = model_results + (ensemble_results or [])
        leaderboard = sorted(
            all_results,
            key=lambda x: x["ranking_score"],
            reverse=True,
        )
        best = leaderboard[0] if leaderboard else None
        if best and best.get("ensemble"):
            state.best_ensemble = best

        return {
            "primary_metric": primary_metric_name(task_type),
            "leaderboard": leaderboard,
            "best": best,
        }
