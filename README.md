# AutoML Researcher

AutoML Researcher is a local-first, multi-agent AutoML system for tabular data.
It helps you go from raw CSV/Parquet input to ranked model candidates with metrics,
artifacts, convergence tracking, and optimizer reasoning.

## What It Is

This project is an iterative machine learning orchestrator with a web UI and CLI.
It combines classical ML training, hyperparameter optimization, and agent-based decision
making in a repeatable loop.

The system is designed for experimentation and rapid model benchmarking, while still
keeping visibility into each optimization step.

## What It Does

Given a dataset and target column, it can:

- Profile dataset characteristics and infer task type.
- Propose candidate model families based on dataset traits and past knowledge.
- Train and tune models with Optuna (and optional FLAML baseline).
- Evaluate runs, build a leaderboard, and optionally test ensembles.
- Apply convergence logic to stop when improvements stall or limits are reached.
- Persist artifacts, metrics, run history, and optimizer explanations.

## Core Functionality

- Supports classification and regression workflows.
- Handles common tabular formats: CSV and Parquet.
- Uses MLflow for local experiment tracking.
- Uses a Nemotron reasoning client when configured; falls back deterministically when unavailable.
- Runs via CLI or browser UI with background job execution.

## How To Use

### 1. Requirements

- Python 3.10+
- macOS, Linux, or Windows
- Optional: NVIDIA API key for Nemotron reasoning

### 2. Install

From the automl_researcher folder:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment

Set variables directly:

```bash
export NVIDIA_API_KEY="your_nvidia_key"
export FLASK_SECRET_KEY="your_random_session_secret"
```

Windows PowerShell:

```powershell
$env:NVIDIA_API_KEY="your_nvidia_key"
$env:FLASK_SECRET_KEY="your_random_session_secret"
```

Or copy .env.example to .env and fill values for local development.
Do not publish .env to GitHub.

### 4. Run (CLI)

Basic run:

```bash
python main.py
```

Run with explicit dataset and target:

```bash
python main.py --dataset datasets/your_data.csv --target target
```

Set custom max iterations:

```bash
python main.py --dataset datasets/your_data.csv --target target --max-iterations 8
```

### 5. Run (Web App)

```bash
python main.py --web
```

Open: http://127.0.0.1:5000

In the UI, you can upload a dataset or select one from datasets/, set target/iterations,
and track job progress and results.

## System Design

### High-Level Architecture

The system uses an orchestrator-centered, agent-based architecture:

1. Data Agent: profiles input data and extracts feature metadata.
2. Model Agent: chooses candidate models and search-space strategy.
3. Train Agent: dispatches parallel training/tuning jobs.
4. Eval Agent: computes metrics and updates leaderboard state.
5. Ensemble Agent: evaluates voting/stacked ensembles from top candidates.
6. Optimizer Agent: decides next-step strategy or stop decision.

All agents operate on shared experiment state and iteration history.

### Design Components

- Orchestration: main loop in orchestrator.py.
- Shared state: core/experiment_state.py.
- Knowledge memory: core/knowledge_base.py.
- Convergence policy: tools/convergence.py.
- Parallel execution: tools/parallel_runner.py.
- Training/evaluation utilities: tools/training.py and tools/metrics.py.
- Job runtime manager for web requests: core/job_manager.py.

### Functional Loop

Each iteration typically performs:

1. Profile data and detect task context.
2. Generate model candidates and hyperparameter strategy.
3. Train/tune candidates (parallel where possible).
4. Evaluate and rank results.
5. Attempt ensemble improvements.
6. Update optimizer reasoning and convergence score.
7. Continue or stop.

## Project Structure

```text
automl_researcher/
|- main.py
|- orchestrator.py
|- webapp.py
|- requirements.txt
|- agents/
|  |- data_agent.py
|  |- model_agent.py
|  |- train_agent.py
|  |- eval_agent.py
|  |- optimizer_agent.py
|  `- ensemble_agent.py
|- core/
|  |- config.py
|  |- experiment_state.py
|  |- knowledge_base.py
|  |- llm_client.py
|  |- job_manager.py
|  `- experiment_store.py
|- tools/
|  |- dataset_loader.py
|  |- profiling.py
|  |- training.py
|  |- metrics.py
|  |- parallel_runner.py
|  `- convergence.py
|- templates/
|- static/
|- datasets/
|- experiments/
`- knowledge/
```

## Models and Metrics

Common model families include:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- SVM
- KNN
- Optional FLAML baseline

Classification metrics:

- Accuracy
- F1 (weighted)
- ROC-AUC

Regression metrics:

- RMSE
- R2

Primary ranking metric:

- Classification: F1
- Regression: RMSE (lower is better)

## Outputs

CLI and web outputs include:

- Best model summary
- Leaderboard
- Iteration decisions
- Final optimizer explanation
- Convergence reason

Generated files (local):

- experiments/artifacts/: serialized model artifacts
- experiments/mlruns/: MLflow tracking data
- experiments/data_profile.html: optional profile report

## Environment Controls

Useful runtime variables include:

- AUTOML_RANDOM_SEED
- AUTOML_MAX_ITERATIONS
- AUTOML_PATIENCE
- AUTOML_OPTUNA_TRIALS
- AUTOML_TEST_SIZE
- AUTOML_VALIDATION_SIZE
- AUTOML_N_JOBS
- AUTOML_ENABLE_CREWAI
- AUTOML_ENABLE_FLAML

Example:

```bash
export AUTOML_OPTUNA_TRIALS=30
export AUTOML_MAX_ITERATIONS=10
python main.py --dataset datasets/your_data.csv --target target
```

## Troubleshooting

- Missing imports in editor:
  install dependencies from requirements.txt in your active environment.
- Nemotron unavailable:
  verify NVIDIA_API_KEY and openai package availability.
- No dataset found:
  add files to datasets/ or provide --dataset.
- Optional model package missing:
  install the corresponding dependency (for example FLAML or LightGBM).

## Notes

- This project executes data processing and training locally.
- Nemotron is used for reasoning decisions, not model training compute.
