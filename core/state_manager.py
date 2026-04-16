from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class IterationRecord:
    iteration: int
    best_model: str
    best_metric_name: str
    best_metric_value: float
    improvement: float
    strategy_decision: dict[str, Any]


@dataclass
class StateManager:
    metric_higher_is_better: bool = True
    best_metric_value: float = field(default_factory=lambda: float("-inf"))
    history: list[IterationRecord] = field(default_factory=list)
    no_improvement_count: int = 0

    def update(
        self,
        iteration: int,
        best_model: str,
        best_metric_name: str,
        best_metric_value: float,
        strategy_decision: dict[str, Any],
    ) -> None:
        improvement = best_metric_value - self.best_metric_value
        if self.best_metric_value == float("-inf"):
            improvement = best_metric_value

        if best_metric_value > self.best_metric_value:
            self.best_metric_value = best_metric_value
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1

        self.history.append(
            IterationRecord(
                iteration=iteration,
                best_model=best_model,
                best_metric_name=best_metric_name,
                best_metric_value=best_metric_value,
                improvement=improvement,
                strategy_decision=strategy_decision,
            )
        )

    def should_stop(self, max_iterations: int, patience: int) -> bool:
        if len(self.history) >= max_iterations:
            return True
        return self.no_improvement_count >= patience
