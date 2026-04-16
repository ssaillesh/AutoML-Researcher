from __future__ import annotations

import time
from pathlib import Path
import importlib
import os
from typing import Any

from agents.data_agent import DataAgent
from agents.ensemble_agent import EnsembleAgent
from agents.eval_agent import EvalAgent
from agents.model_agent import ModelAgent
from agents.optimizer_agent import OptimizerAgent
from agents.train_agent import TrainAgent
from core.config import Settings
from core.experiment_state import ExperimentState
from core.experiment_store import ExperimentStore
from core.knowledge_base import KnowledgeBase
from tools.convergence import check_convergence
from tools.dataset_loader import load_dataset


class AutoMLOrchestrator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = ExperimentStore(tracking_dir=settings.experiments_dir / "mlruns")
        self.knowledge_base = KnowledgeBase(settings.project_root)

        self.data_agent = DataAgent(profile_output_dir=settings.experiments_dir)
        self.model_agent = ModelAgent(knowledge_base=self.knowledge_base)
        self.train_agent = TrainAgent(
            store=self.store,
            artifacts_dir=settings.experiments_dir / "artifacts",
            optuna_trials=settings.optuna_trials,
            random_seed=settings.random_seed,
            n_jobs=settings.n_jobs,
            test_size=settings.test_size,
            validation_size=settings.validation_size,
            max_parallel_models=settings.max_parallel_models,
            quick_mode=False,
        )
        self.eval_agent = EvalAgent()
        self.optimizer_agent = OptimizerAgent()
        self.ensemble_agent = EnsembleAgent()

    @staticmethod
    def _crewai_iteration_brief(context: dict[str, Any]) -> str:
        """Optional CrewAI coordination pass for iteration strategy notes."""
        if os.getenv("AUTOML_ENABLE_CREWAI", "0") != "1":
            return "CrewAI disabled; using direct orchestrator coordination."

        try:
            crewai = importlib.import_module("crewai")
            Agent = getattr(crewai, "Agent")
            Crew = getattr(crewai, "Crew")
            Process = getattr(crewai, "Process")
            Task = getattr(crewai, "Task")

            coordinator = Agent(
                role="AutoML Coordinator",
                goal="Produce concise iteration strategy guidance",
                backstory="Coordinates data, model, training, and evaluation agents.",
                verbose=False,
                allow_delegation=False,
            )
            task = Task(
                description=(
                    "Review this AutoML iteration context and provide a concise strategy "
                    f"for the next step: {context}"
                ),
                expected_output="A short strategy paragraph.",
                agent=coordinator,
            )
            crew = Crew(
                agents=[coordinator],
                tasks=[task],
                process=Process.sequential,
                verbose=False,
            )
            result = crew.kickoff()
            return str(result)
        except Exception as exc:
            return f"CrewAI unavailable during run: {exc}"

    def run(
        self,
        dataset_path: str | None = None,
        target_column: str | None = None,
        quick_mode: bool = False,
    ) -> dict[str, Any]:
        df, target_column, resolved_path = load_dataset(
            dataset_path=dataset_path,
            datasets_dir=self.settings.datasets_dir,
            target_column=target_column,
        )

        state = ExperimentState(run_start_time=time.time())
        self.train_agent.quick_mode = quick_mode
        data_report = self.data_agent.analyze(df=df, target_column=target_column, state=state)
        task_type = state.task_type or data_report["task_type"]

        iteration_summaries: list[dict[str, Any]] = []

        strategy: dict[str, Any] | None = None
        for iteration in range(1, self.settings.max_iterations + 1):
            state.iteration = iteration
            state.update_search_stage()
            candidates = self.model_agent.select_candidates(state=state, strategy=strategy, quick_mode=quick_mode)

            trained, split = self.train_agent.train_candidates(
                df=df,
                target_column=target_column,
                state=state,
                iteration=iteration,
                dataset_path=str(resolved_path),
            )

            ensemble_results: list[dict[str, Any]] = []
            if trained and (state.search_stage == "ensemble" or iteration >= 2):
                ensemble_results = self.ensemble_agent.build_ensembles(
                    task_type=task_type,
                    leaderboard=trained,
                    split=split,
                    top_n=self.settings.ensemble_top_n,
                )

            evaluation = self.eval_agent.evaluate(
                state=state,
                model_results=trained,
                ensemble_results=ensemble_results,
            )
            best = evaluation["best"]

            strategy = self.optimizer_agent.decide(state=state, evaluation=evaluation)
            strategy["crewai_brief"] = self._crewai_iteration_brief(
                {
                    "iteration": iteration,
                    "task_type": task_type,
                    "best": best,
                    "convergence_score": state.convergence_score,
                    "search_stage": state.search_stage,
                }
            )

            state.add_iteration_result(
                iteration=iteration,
                results=evaluation["leaderboard"],
                best_result=best,
                strategy=strategy,
            )

            should_stop, reason, score = check_convergence(
                history=state.experiment_history,
                iteration=iteration,
                max_iterations=self.settings.max_iterations,
                run_start_time=state.run_start_time,
                time_limit_s=self.settings.time_limit_seconds,
                min_delta=self.settings.min_improvement_delta,
                patience=self.settings.convergence_patience,
            )
            state.convergence_score = score
            state.convergence_reason = reason

            iteration_summaries.append(
                {
                    "iteration": iteration,
                    "search_stage": state.search_stage,
                    "cv_strategy": state.cv_strategy,
                    "primary_metric": evaluation["primary_metric"],
                    "best_model": best["model_name"] if best else None,
                    "best_metrics": best["metrics"] if best else {},
                    "best_ensemble": state.best_ensemble,
                    "optimizer_decision": strategy,
                    "convergence_score": score,
                    "failures": [f for f in state.failures if f.get("iteration") == iteration],
                }
            )

            if strategy.get("stop") or should_stop:
                break

        leaderboard = state.leaderboard
        best_overall = state.best_model

        final_explanation = self._generate_final_summary(
            state, iteration_summaries, leaderboard, best_overall, task_type
        )

        self.knowledge_base.record_run(
            dataset_characteristics=state.feature_metadata,
            task_type=task_type,
            best_model=best_overall,
            best_ensemble=state.best_ensemble,
            leaderboard=leaderboard,
            convergence_reason=state.convergence_reason,
        )

        return {
            "dataset_path": str(resolved_path),
            "target_column": target_column,
            "task_type": task_type,
            "dataset_analysis": data_report,
            "profile": data_report,
            "experiment_history": state.experiment_history,
            "iteration_history": iteration_summaries,
            "leaderboard": leaderboard,
            "best_model": best_overall,
            "best_ensemble": state.best_ensemble,
            "convergence_reason": state.convergence_reason,
            "optimizer_final_explanation": final_explanation,
        }
    
    def _generate_final_summary(
        self,
        state: ExperimentState,
        iteration_summaries: list[dict],
        leaderboard: list[dict[str, Any]],
        best_overall: dict[str, Any] | None,
        task_type: str,
    ) -> str:
        """Generate comprehensive final summary of the AutoML run."""
        if not state.experiment_history:
            return "AutoML run completed with no iterations."
        
        final_decision = state.optimizer_reasoning[-1] if state.optimizer_reasoning else ""
        
        # Build structured summary with clear sections
        sections = {}
        
        # Section 1: Experiment Overview
        sections["overview"] = {
            "title": "EXPERIMENT OVERVIEW",
            "items": [
                ("Total Iterations", len(iteration_summaries)),
                ("Task Type", task_type),
                ("Models Evaluated", len(leaderboard)),
            ]
        }
        
        # Section 2: Best Model
        best_name = best_overall['model_name'] if best_overall else 'None'
        best_score = best_overall.get('ranking_score', 'N/A') if best_overall else 'N/A'
        sections["best_model"] = {
            "title": "BEST MODEL",
            "items": [
                ("Model", best_name),
                ("Score", best_score),
            ]
        }
        if state.best_ensemble and state.best_ensemble.get('model_name') != 'None':
            sections["best_model"]["items"].append(
                ("Best Ensemble", state.best_ensemble.get('model_name', 'N/A'))
            )
        
        # Section 3: Top Performers
        if len(leaderboard) > 0:
            top_performers = []
            for i, model in enumerate(leaderboard[:5], 1):
                score = model.get("ranking_score", "N/A")
                name = model.get("model_name", "Unknown")
                top_performers.append(f"  {i}. {name}: {score}")
            sections["top_performers"] = {
                "title": "TOP PERFORMERS",
                "items": [("Leaderboard", "\n" + "\n".join(top_performers))]
            }
        
        # Section 4: Convergence Status
        sections["convergence"] = {
            "title": "CONVERGENCE STATUS",
            "items": [
                ("Reason", state.convergence_reason or "continue"),
                ("Score", f"{state.convergence_score:.4f}"),
            ]
        }
        
        # Section 5: Optimizer Assessment
        sections["assessment"] = {
            "title": "OPTIMIZER'S ASSESSMENT",
            "items": [("Recommendation", final_decision if final_decision else "Convergence reached.")]
        }
        
        # Format all sections
        summary_parts = []
        for section_key in ["overview", "best_model", "top_performers", "convergence", "assessment"]:
            if section_key not in sections:
                continue
            section = sections[section_key]
            summary_parts.append(f"\n{'─' * 60}")
            summary_parts.append(f"  {section['title']}")
            summary_parts.append(f"{'─' * 60}")
            for key, value in section["items"]:
                summary_parts.append(f"{key:.<20} {value}")
        
        summary_parts.append(f"\n{'═' * 60}")
        return "\n".join(summary_parts)
