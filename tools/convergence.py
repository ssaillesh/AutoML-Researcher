from __future__ import annotations

import time
from typing import Any


def compute_convergence_score(history: list[dict[str, Any]]) -> float:
    if len(history) < 2:
        return 0.0

    improvements: list[float] = []
    for idx in range(1, len(history)):
        prev_best = history[idx - 1].get("best") or {}
        curr_best = history[idx].get("best") or {}
        prev_score = float(prev_best.get("ranking_score", 0.0))
        curr_score = float(curr_best.get("ranking_score", 0.0))
        improvements.append(curr_score - prev_score)

    if not improvements:
        return 0.0

    mean_abs_improvement = sum(abs(v) for v in improvements) / len(improvements)
    score = max(0.0, min(1.0, 1.0 - min(1.0, mean_abs_improvement / 0.01)))
    return score


def check_convergence(
    history: list[dict[str, Any]],
    iteration: int,
    max_iterations: int,
    run_start_time: float,
    time_limit_s: int,
    min_delta: float = 0.001,
    patience: int = 3,
) -> tuple[bool, str, float]:
    if iteration >= max_iterations:
        return True, "max_iterations_reached", compute_convergence_score(history)

    elapsed = time.time() - run_start_time
    if time_limit_s > 0 and elapsed >= time_limit_s:
        return True, "time_limit_exceeded", compute_convergence_score(history)

    if len(history) > patience:
        recent = history[-(patience + 1) :]
        deltas: list[float] = []
        for idx in range(1, len(recent)):
            prev_best = recent[idx - 1].get("best") or {}
            curr_best = recent[idx].get("best") or {}
            prev_score = float(prev_best.get("ranking_score", 0.0))
            curr_score = float(curr_best.get("ranking_score", 0.0))
            deltas.append(abs(curr_score - prev_score))

        if deltas and max(deltas) < min_delta:
            return True, "stalled_improvement", compute_convergence_score(history)

    return False, "continue", compute_convergence_score(history)
