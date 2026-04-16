from __future__ import annotations

from typing import Any

from core.experiment_state import ExperimentState
from core.knowledge_base import KnowledgeBase
from core.llm_client import ask_llm


class ModelAgent:
    def __init__(self, knowledge_base: KnowledgeBase) -> None:
        self.knowledge_base = knowledge_base

    def select_candidates(
        self,
        state: ExperimentState,
        strategy: dict[str, Any] | None = None,
        quick_mode: bool = False,
    ) -> list[dict[str, Any]]:
        profile = state.dataset_profile
        task_type = state.task_type or profile.get("task_type", "classification")
        feature_metadata = state.feature_metadata

        base_models = self.knowledge_base.suggest_models(profile)
        candidates: list[dict[str, Any]] = []
        if quick_mode:
            if task_type == "classification":
                candidates.append({"name": "logistic_regression"})
            candidates.append({"name": "random_forest"})
        else:
            defaults = ["random_forest", "xgboost", "lightgbm", "svm", "knn", "pytorch_nn"]
            if task_type == "classification":
                defaults.insert(0, "logistic_regression")
            for model_name in (base_models + defaults):
                if not any(cfg.get("name") == model_name for cfg in candidates):
                    candidates.append({"name": model_name})

        if feature_metadata.get("small_dataset"):
            candidates = [
                cfg for cfg in candidates if cfg["name"] in {"logistic_regression", "random_forest", "xgboost", "svm", "knn"}
            ]
        if feature_metadata.get("high_dimensional"):
            preferred = {"logistic_regression", "lightgbm", "xgboost"}
            filtered = [cfg for cfg in candidates if cfg["name"] in preferred]
            if filtered:
                candidates = filtered
        if feature_metadata.get("large_dataset"):
            candidates = [cfg for cfg in candidates if cfg["name"] != "pytorch_nn"]

        if state.search_stage == "narrowed" and state.leaderboard:
            top_models = {m["model_name"] for m in state.leaderboard[:2]}
            narrowed = [cfg for cfg in candidates if cfg["name"] in top_models]
            if narrowed:
                candidates = narrowed
        elif state.search_stage == "fine_tuning" and state.best_model:
            best_name = state.best_model.get("model_name")
            if best_name:
                fine_tuned = [cfg for cfg in candidates if cfg["name"] == best_name]
                if fine_tuned:
                    candidates = fine_tuned

        if strategy and strategy.get("focus_models"):
            focus = set(strategy["focus_models"])
            filtered = [cfg for cfg in candidates if cfg["name"] in focus]
            if filtered:
                candidates = filtered

        failed_models = {
            failure.get("model_name")
            for failure in state.failures
            if failure.get("iteration") == state.iteration
        }
        candidates = [cfg for cfg in candidates if cfg["name"] not in failed_models]

        state.candidate_models = candidates
        hyper_bias = self.knowledge_base.suggest_hyperparameter_bias(profile)
        state.hyperparameter_space = self._build_search_space(candidates, state.search_stage, hyper_bias)

        prompt = (
            "You are the Model Agent in an AutoML system. "
            "Suggest model family prioritization for this profile and strategy.\n"
            f"Profile: {profile}\n"
            f"Strategy: {strategy}\n"
            f"Search stage: {state.search_stage}\n"
            f"Current candidates: {candidates}\n"
            f"Failed models to avoid: {list(failed_models)}"
        )
        reasoning = ask_llm(prompt)

        for cfg in candidates:
            cfg["reasoning"] = reasoning
        return candidates

    def _build_search_space(
        self,
        candidates: list[dict[str, Any]],
        search_stage: str,
        hyper_bias: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        stage_trials = {
            "broad": {"scale": "wide"},
            "narrowed": {"scale": "medium"},
            "fine_tuning": {"scale": "tight"},
            "ensemble": {"scale": "tight"},
        }
        base = stage_trials.get(search_stage, {"scale": "wide"})
        search_space: dict[str, dict[str, Any]] = {}
        for cfg in candidates:
            name = cfg["name"]
            search_space[name] = {**base, **hyper_bias.get(name, {})}
        return search_space
