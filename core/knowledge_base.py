from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class KnowledgeBase:
    def __init__(self, project_root: Path) -> None:
        self.knowledge_dir = project_root / "knowledge"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.knowledge_dir / "model_performance.json"
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"runs": []}
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return {"runs": []}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2))

    def suggest_models(self, profile: dict[str, Any]) -> list[str]:
        rows = int(profile.get("rows", 0))
        cols = int(profile.get("columns", 0))
        task_type = profile.get("task_type")

        preferred: list[str] = []
        if rows < 5000:
            preferred.extend(["logistic_regression", "svm", "knn", "random_forest"])
        if rows > 100000:
            preferred.extend(["lightgbm", "xgboost"])
        if cols > 200:
            preferred.extend(["logistic_regression", "svm", "lightgbm"])
        if task_type == "classification":
            preferred.append("random_forest")
        else:
            preferred.extend(["random_forest", "lightgbm"])

        historical = self._historical_top_models(task_type)
        preferred.extend(historical)

        ordered: list[str] = []
        seen: set[str] = set()
        for model in preferred:
            if model not in seen:
                ordered.append(model)
                seen.add(model)
        return ordered

    def suggest_hyperparameter_bias(
        self,
        profile: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        rows = int(profile.get("rows", 0))
        bias: dict[str, dict[str, Any]] = {}

        if rows < 5000:
            bias["random_forest"] = {"max_depth_max": 12}
            bias["xgboost"] = {"max_depth_max": 8}
            bias["lightgbm"] = {"max_depth_max": 8}

        if rows > 100000:
            bias["random_forest"] = {"n_estimators_min": 150}
            bias.setdefault("lightgbm", {}).update({"learning_rate_min": 0.02})

        return bias

    def record_run(
        self,
        dataset_characteristics: dict[str, Any],
        task_type: str,
        best_model: dict[str, Any] | None,
        best_ensemble: dict[str, Any] | None,
        leaderboard: list[dict[str, Any]],
        convergence_reason: str,
    ) -> None:
        self.data.setdefault("runs", []).append(
            {
                "dataset_characteristics": dataset_characteristics,
                "task_type": task_type,
                "best_model": best_model,
                "best_ensemble": best_ensemble,
                "leaderboard_top5": leaderboard[:5],
                "convergence_reason": convergence_reason,
            }
        )
        self._save()

    def _historical_top_models(self, task_type: str | None) -> list[str]:
        if not task_type:
            return []
        runs = self.data.get("runs", [])
        model_counts: dict[str, int] = {}
        for run in runs:
            if run.get("task_type") != task_type:
                continue
            best_model = run.get("best_model") or {}
            name = best_model.get("model_name")
            if name:
                model_counts[name] = model_counts.get(name, 0) + 1

        return [
            name
            for name, _ in sorted(
                model_counts.items(), key=lambda x: x[1], reverse=True
            )
        ]
