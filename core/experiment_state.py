from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentState:
    dataset_profile: dict[str, Any] = field(default_factory=dict)
    task_type: str | None = None
    feature_metadata: dict[str, Any] = field(default_factory=dict)
    candidate_models: list[dict[str, Any]] = field(default_factory=list)
    hyperparameter_space: dict[str, dict[str, Any]] = field(default_factory=dict)
    experiment_history: list[dict[str, Any]] = field(default_factory=list)
    leaderboard: list[dict[str, Any]] = field(default_factory=list)
    best_model: dict[str, Any] | None = None
    best_ensemble: dict[str, Any] | None = None
    iteration: int = 0
    convergence_score: float = 0.0
    convergence_reason: str = ""
    optimizer_reasoning: list[str] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    search_stage: str = "broad"
    cv_strategy: dict[str, Any] = field(default_factory=dict)
    run_start_time: float = field(default_factory=time.time)

    def add_iteration_result(
        self,
        iteration: int,
        results: list[dict[str, Any]],
        best_result: dict[str, Any] | None,
        strategy: dict[str, Any],
    ) -> None:
        self.iteration = iteration
        self.leaderboard = sorted(
            self.leaderboard + results,
            key=lambda x: x["ranking_score"],
            reverse=True,
        )
        if self.leaderboard:
            self.best_model = self.leaderboard[0]

        self.experiment_history.append(
            {
                "iteration": iteration,
                "search_stage": self.search_stage,
                "cv_strategy": self.cv_strategy,
                "candidate_models": [c.get("name") for c in self.candidate_models],
                "results": results,
                "best": best_result,
                "strategy": strategy,
            }
        )

        llm_explanation = strategy.get("llm_explanation")
        if llm_explanation:
            self.optimizer_reasoning.append(str(llm_explanation))

    def record_failure(
        self,
        iteration: int,
        model_name: str,
        error: str,
    ) -> None:
        self.failures.append(
            {
                "iteration": iteration,
                "model_name": model_name,
                "error": error,
            }
        )

    def update_search_stage(self) -> str:
        if self.iteration <= 1:
            self.search_stage = "broad"
        elif self.iteration == 2:
            self.search_stage = "narrowed"
        elif self.iteration == 3:
            self.search_stage = "fine_tuning"
        else:
            self.search_stage = "ensemble"
        return self.search_stage
