from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd

from core.config import load_settings
from orchestrator import AutoMLOrchestrator
from webapp import create_app


def _load_env_file():
    """Load environment variables from .env file if it exists."""
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Multi-Agent AutoML Researcher")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to CSV/Parquet dataset, or directory containing CSV files.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column name. Defaults to heuristic detection.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Override max optimization iterations.",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the browser-based web application instead of the CLI runner.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web host.")
    parser.add_argument("--port", type=int, default=5000, help="Web port.")
    return parser.parse_args()


def _print_summary(result: dict) -> None:
    print("\n=== AutoML Researcher Result ===")
    print(f"Dataset: {result['dataset_path']}")
    print(f"Target: {result['target_column']}")
    print(f"Task type: {result['task_type']}")

    best = result.get("best_model") or {}
    print("\nBest model:")
    print(json.dumps(best, indent=2, default=str))

    best_ensemble = result.get("best_ensemble") or {}
    if best_ensemble:
        print("\nBest ensemble:")
        print(json.dumps(best_ensemble, indent=2, default=str))

    leaderboard = result.get("leaderboard", [])
    if leaderboard:
        rows = []
        for row in leaderboard:
            rows.append(
                {
                    "model": row["model_name"],
                    **row["metrics"],
                    "artifact": row["artifact_path"],
                }
            )
        print("\nLeaderboard:")
        print(pd.DataFrame(rows).to_string(index=False))

    print("\nOptimization decisions:")
    for step in result.get("iteration_history", []):
        print(
            f"- Iteration {step['iteration']}: best={step['best_model']}, "
            f"decision={step['optimizer_decision'].get('action')}"
        )

    # Display final optimizer explanation with improved formatting
    print("\n" + "═" * 70)
    print("FINAL OPTIMIZER EXPLANATION")
    print("═" * 70)
    explanation = result.get("optimizer_final_explanation", "")
    if explanation:
        print(explanation)
    else:
        print("(No explanation available)")
    print("═" * 70)


def main() -> None:
    _load_env_file()
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    settings = load_settings(project_root)

    if args.max_iterations is not None:
        settings = replace(settings, max_iterations=int(args.max_iterations))

    if args.web:
        app = create_app(settings)
        app.run(host=args.host, port=args.port, debug=False)
        return

    orchestrator = AutoMLOrchestrator(settings)
    result = orchestrator.run(dataset_path=args.dataset, target_column=args.target)
    _print_summary(result)


if __name__ == "__main__":
    main()
