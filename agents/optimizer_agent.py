from __future__ import annotations

from typing import Any

from core.experiment_state import ExperimentState
from core.llm_client import ask_llm


class OptimizerAgent:
    def decide(
        self,
        state: ExperimentState,
        evaluation: dict[str, Any],
    ) -> dict[str, Any]:
        task_type = state.task_type or "classification"
        best = evaluation["best"]
        no_improvement_count = self._no_improvement_count(state)

        if state.convergence_reason and state.convergence_reason != "continue":
            stop = True
        else:
            stop = False

        focus_models = self._choose_focus_models(state, evaluation)
        reason = self._strategy_reason(state, focus_models)

        strategy: dict[str, Any] = {
            "action": "stop" if stop else "continue",
            "stop": stop,
            "focus_models": focus_models,
            "reason": reason,
            "search_stage": state.search_stage,
            "avoid_configs": self._failed_configs(state),
            "no_improvement_count": no_improvement_count,
        }

        prompt = (
            "You are the Optimizer Agent in a Multi-Agent AutoML system. "
            "Your role is to analyze the current leaderboard and make informed decisions about the optimization strategy.\n\n"
            f"**Task Type:** {task_type}\n"
            f"**Current Leaderboard:**\n{self._format_leaderboard(evaluation['leaderboard'])}\n"
            f"**Best Model:** {best['model_name'] if best else 'None'} with score {best.get('ranking_score', 'N/A') if best else 'N/A'}\n\n"
            f"**Convergence Status:**\n"
            f"- Iterations without improvement: {no_improvement_count}\n"
            f"- Convergence score: {state.convergence_score}\n"
            f"- Convergence reason: {state.convergence_reason or 'continue'}\n"
            f"- Should stop: {stop}\n\n"
            f"**Next Strategy:**\n"
            f"- Action: {strategy['action']}\n"
            f"- Focus models: {strategy['focus_models']}\n"
            f"- Reason: {strategy['reason']}\n\n"
            f"**Historical context:**\n"
            f"- Past experiments: {len(state.experiment_history)}\n"
            f"- Recent failures: {state.failures[-3:]}\n"
            f"- Feature metadata: {state.feature_metadata}\n\n"
            f"Please provide a detailed explanation of:\n"
            f"1. Why this strategy makes sense given the current leaderboard\n"
            f"2. What patterns you observe in model performance\n"
            f"3. Any risks or considerations for the next iteration (if continuing)\n"
            f"4. Confidence in this decision"
        )
        strategy["llm_explanation"] = ask_llm(prompt)
        return strategy
    
    def _format_leaderboard(self, leaderboard: list[dict[str, Any]]) -> str:
        """Format leaderboard for readable display in prompt."""
        if not leaderboard:
            return "No models trained yet."
        lines = []
        for i, model in enumerate(leaderboard[:5], 1):  # Top 5
            score = model.get("ranking_score", "N/A")
            name = model.get("model_name", "Unknown")
            lines.append(f"{i}. {name}: {score}")
        return "\n".join(lines)

    def _no_improvement_count(self, state: ExperimentState) -> int:
        if len(state.experiment_history) < 2:
            return 0
        counter = 0
        best_score = float(state.best_model.get("ranking_score", 0.0)) if state.best_model else 0.0
        for item in reversed(state.experiment_history):
            best = item.get("best") or {}
            score = float(best.get("ranking_score", 0.0))
            if best_score - score < 1e-9:
                counter += 1
            else:
                break
        return max(0, counter - 1)

    def _choose_focus_models(
        self,
        state: ExperimentState,
        evaluation: dict[str, Any],
    ) -> list[str]:
        leaderboard = evaluation.get("leaderboard") or []
        top_names = [item.get("model_name") for item in leaderboard[:2] if item.get("model_name")]
        metadata = state.feature_metadata

        if metadata.get("small_dataset"):
            preferred = ["logistic_regression", "random_forest"]
            return [m for m in preferred if m in top_names or not top_names] or top_names

        if metadata.get("large_dataset"):
            preferred = ["lightgbm", "xgboost", "random_forest"]
            chosen = [m for m in preferred if m in top_names]
            if chosen:
                return chosen

        if metadata.get("imbalanced") and "xgboost" in top_names:
            return ["xgboost", "lightgbm"]

        if top_names:
            return top_names
        fallback: list[str] = []
        for item in state.candidate_models[:2]:
            name = item.get("name")
            if isinstance(name, str):
                fallback.append(name)
        return fallback

    def _strategy_reason(self, state: ExperimentState, focus_models: list[str]) -> str:
        metadata = state.feature_metadata
        if metadata.get("small_dataset"):
            return "Small dataset detected, prioritizing stable low-variance models and shallow trees."
        if metadata.get("large_dataset"):
            return "Large dataset detected, prioritizing scalable boosting/tree families."
        if metadata.get("high_dimensional"):
            return "High dimensional data detected, reducing model families to robust feature-tolerant options."
        if state.search_stage == "fine_tuning":
            return f"Entering fine tuning stage around top models: {focus_models}."
        return "Continue exploration around top performers while avoiding recently failed configurations."

    def _failed_configs(self, state: ExperimentState) -> list[str]:
        return [
            f"{item.get('model_name')}@iter{item.get('iteration')}"
            for item in state.failures[-5:]
        ]
