from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from .metrics import compute_metrics, metric_value_for_ranking


@dataclass
class SplitData:
    x_train: pd.DataFrame
    x_valid: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series


def split_dataset(
    df: pd.DataFrame,
    target_column: str,
    test_size: float,
    validation_size: float,
    random_seed: int,
    task_type: str,
) -> SplitData:
    x = df.drop(columns=[target_column])
    y = df[target_column]

    stratify = y if task_type == "classification" else None
    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=stratify,
    )

    val_ratio = validation_size / (1.0 - test_size)
    stratify_train = y_train_full if task_type == "classification" else None
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_ratio,
        random_state=random_seed,
        stratify=stratify_train,
    )

    return SplitData(
        x_train=x_train,
        x_valid=x_valid,
        x_test=x_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
    )


def _make_preprocessor(x_train: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = x_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in x_train.columns if c not in numeric_cols]

    num_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[("num", num_pipe, numeric_cols), ("cat", cat_pipe, categorical_cols)]
    )


def _build_estimator(
    model_name: str,
    task_type: str,
    params: dict[str, Any],
    random_seed: int,
    n_jobs: int,
    class_weight: str | None = None,
):
    if model_name == "logistic_regression":
        if task_type != "classification":
            raise ValueError("LogisticRegression is classification-only")
        return LogisticRegression(
            C=float(params.get("C", 1.0)),
            solver="lbfgs",
            max_iter=int(params.get("max_iter", 2000)),
            random_state=random_seed,
            class_weight=class_weight if task_type == "classification" else None,
        )

    if model_name == "random_forest":
        common = {
            "n_estimators": int(params.get("n_estimators", 300)),
            "max_depth": params.get("max_depth", None),
            "min_samples_split": int(params.get("min_samples_split", 2)),
            "random_state": random_seed,
            "n_jobs": n_jobs,
            "class_weight": class_weight if task_type == "classification" else None,
        }
        if task_type == "classification":
            return RandomForestClassifier(**common)
        return RandomForestRegressor(**common)

    if model_name == "xgboost":
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as exc:
            raise RuntimeError("xgboost is not installed") from exc

        common = {
            "n_estimators": int(params.get("n_estimators", 400)),
            "max_depth": int(params.get("max_depth", 6)),
            "learning_rate": float(params.get("learning_rate", 0.05)),
            "subsample": float(params.get("subsample", 0.9)),
            "colsample_bytree": float(params.get("colsample_bytree", 0.9)),
            "random_state": random_seed,
            "n_jobs": n_jobs,
        }
        if task_type == "classification":
            scale_pos_weight = float(params.get("scale_pos_weight", 1.0))
            return XGBClassifier(eval_metric="logloss", scale_pos_weight=scale_pos_weight, **common)
        return XGBRegressor(eval_metric="rmse", **common)

    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ImportError as exc:
            raise RuntimeError("lightgbm is not installed") from exc

        common = {
            "n_estimators": int(params.get("n_estimators", 400)),
            "max_depth": int(params.get("max_depth", -1)),
            "learning_rate": float(params.get("learning_rate", 0.05)),
            "subsample": float(params.get("subsample", 0.9)),
            "colsample_bytree": float(params.get("colsample_bytree", 0.9)),
            "random_state": random_seed,
            "n_jobs": n_jobs,
        }
        if task_type == "classification":
            return LGBMClassifier(class_weight=class_weight, **common)
        return LGBMRegressor(**common)

    if model_name == "svm":
        kernel = params.get("kernel", "rbf")
        gamma = params.get("gamma", "scale")
        if task_type == "classification":
            return SVC(
                C=float(params.get("C", 1.0)),
                kernel=kernel,
                gamma=gamma,
                probability=True,
                class_weight=class_weight,
                random_state=random_seed,
            )
        return SVR(
            C=float(params.get("C", 1.0)),
            kernel=kernel,
            gamma=gamma,
            epsilon=float(params.get("epsilon", 0.1)),
        )

    if model_name == "knn":
        weights = params.get("weights", "uniform")
        if task_type == "classification":
            return KNeighborsClassifier(
                n_neighbors=int(params.get("n_neighbors", 5)),
                weights=weights,
                p=int(params.get("p", 2)),
            )
        return KNeighborsRegressor(
            n_neighbors=int(params.get("n_neighbors", 5)),
            weights=weights,
            p=int(params.get("p", 2)),
        )

    raise ValueError(f"Unknown sklearn estimator: {model_name}")


def _suggest_params(
    trial: optuna.Trial,
    model_name: str,
    search_space: dict[str, Any] | None = None,
) -> dict[str, Any]:
    space = search_space or {}
    scale = space.get("scale", "wide")

    if model_name == "logistic_regression":
        c_low, c_high = (1e-4, 100.0)
        if scale == "medium":
            c_low, c_high = (1e-3, 20.0)
        elif scale == "tight":
            c_low, c_high = (1e-2, 5.0)

        return {
            "C": trial.suggest_float("C", c_low, c_high, log=True),
            "max_iter": trial.suggest_int("max_iter", 300, 5000),
        }

    if model_name == "random_forest":
        depth_max = int(space.get("max_depth_max", 24))
        n_estimators_min = int(space.get("n_estimators_min", 100))
        n_estimators_max = 1200 if scale == "wide" else 700 if scale == "medium" else 400
        return {
            "n_estimators": trial.suggest_int("n_estimators", n_estimators_min, n_estimators_max),
            "max_depth": trial.suggest_int("max_depth", 3, depth_max),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        }

    if model_name in {"xgboost", "lightgbm"}:
        depth_max = int(space.get("max_depth_max", 12))
        lr_min = float(space.get("learning_rate_min", 0.01))
        n_estimators_max = 1400 if scale == "wide" else 800 if scale == "medium" else 450
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, n_estimators_max),
            "max_depth": trial.suggest_int("max_depth", 3, depth_max),
            "learning_rate": trial.suggest_float("learning_rate", lr_min, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        if model_name == "xgboost":
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, 8.0)
        return params

    if model_name == "svm":
        if scale == "tight":
            c_low, c_high = (0.05, 5.0)
        elif scale == "medium":
            c_low, c_high = (0.01, 20.0)
        else:
            c_low, c_high = (1e-3, 100.0)
        return {
            "C": trial.suggest_float("C", c_low, c_high, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear", "poly"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }

    if model_name == "knn":
        max_neighbors = 35 if scale == "wide" else 21 if scale == "medium" else 15
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, max_neighbors),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_categorical("p", [1, 2]),
        }
    raise ValueError(f"Unsupported model for Optuna suggestion: {model_name}")


def train_sklearn_family(
    model_name: str,
    split: SplitData,
    task_type: str,
    trials: int,
    random_seed: int,
    n_jobs: int,
    artifact_path: Path,
    search_space: dict[str, Any] | None = None,
    cv_strategy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    preprocessor = _make_preprocessor(split.x_train)
    direction = "maximize" if task_type == "classification" else "minimize"
    class_weight = None
    if task_type == "classification":
        class_weight = _detect_class_weight_mode(split.y_train)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name, search_space)
        estimator = _build_estimator(
            model_name,
            task_type,
            params,
            random_seed,
            n_jobs,
            class_weight=class_weight,
        )
        model = Pipeline(
            steps=[("preprocessor", preprocessor), ("estimator", estimator)]
        )
        method = (cv_strategy or {}).get("method", "train_val_split")

        if method in {"kfold", "stratified_kfold"}:
            folds = int((cv_strategy or {}).get("folds", 5))
            if method == "stratified_kfold" and task_type == "classification":
                cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_seed)
            else:
                cv = KFold(n_splits=folds, shuffle=True, random_state=random_seed)

            x_train_full = pd.concat([split.x_train, split.x_valid], axis=0)
            y_train_full = pd.concat([split.y_train, split.y_valid], axis=0)
            if task_type == "classification":
                scores = cross_val_score(
                    model,
                    x_train_full,
                    y_train_full,
                    scoring="f1_weighted",
                    cv=cv,
                    n_jobs=1,
                )
                return float(np.mean(scores))

            scores = cross_val_score(
                model,
                x_train_full,
                y_train_full,
                scoring="neg_root_mean_squared_error",
                cv=cv,
                n_jobs=1,
            )
            return float(-np.mean(scores))

        model.fit(split.x_train, split.y_train)
        pred = model.predict(split.x_valid)

        if task_type == "classification":
            proba = model.predict_proba(split.x_valid) if hasattr(model, "predict_proba") else None
            metrics = compute_metrics(task_type, split.y_valid, pred, proba)
            return metrics["f1"]

        rmse = np.sqrt(mean_squared_error(split.y_valid, pred))
        return rmse

    study = optuna.create_study(direction=direction)
    study.optimize(objective, n_trials=trials)

    best_params = study.best_params
    estimator = _build_estimator(
        model_name,
        task_type,
        best_params,
        random_seed,
        n_jobs,
        class_weight=class_weight,
    )
    model = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator)])

    x_train_full = pd.concat([split.x_train, split.x_valid], axis=0)
    y_train_full = pd.concat([split.y_train, split.y_valid], axis=0)
    model.fit(x_train_full, y_train_full)

    y_pred = model.predict(split.x_test)
    y_proba = model.predict_proba(split.x_test) if hasattr(model, "predict_proba") else None
    metrics = compute_metrics(task_type, split.y_test, y_pred, y_proba)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_path)

    return {
        "model_name": model_name,
        "best_params": best_params,
        "metrics": metrics,
        "ranking_score": metric_value_for_ranking(task_type, metrics),
        "artifact_path": str(artifact_path),
    }


def _to_numeric_tensors(
    x_train: pd.DataFrame,
    x_valid: pd.DataFrame,
    x_test: pd.DataFrame,
):
    full = pd.concat([x_train, x_valid, x_test], axis=0)
    full = pd.get_dummies(full, dummy_na=True)

    train_rows = len(x_train)
    valid_rows = len(x_valid)

    x_train_p = full.iloc[:train_rows].copy()
    x_valid_p = full.iloc[train_rows : train_rows + valid_rows].copy()
    x_test_p = full.iloc[train_rows + valid_rows :].copy()

    scaler = StandardScaler()
    x_train_arr = scaler.fit_transform(x_train_p)
    x_valid_arr = scaler.transform(x_valid_p)
    x_test_arr = scaler.transform(x_test_p)

    return x_train_arr, x_valid_arr, x_test_arr


def train_pytorch_model(
    split: SplitData,
    task_type: str,
    trials: int,
    random_seed: int,
    artifact_path: Path,
) -> dict[str, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed") from exc

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    x_train_arr, x_valid_arr, x_test_arr = _to_numeric_tensors(
        split.x_train, split.x_valid, split.x_test
    )

    label_encoder = None
    if task_type == "classification":
        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(split.y_train)
        y_valid = label_encoder.transform(split.y_valid)
        y_test = label_encoder.transform(split.y_test)
        output_dim = len(label_encoder.classes_)
    else:
        y_train = split.y_train.to_numpy(dtype=np.float32)
        y_valid = split.y_valid.to_numpy(dtype=np.float32)
        y_test = split.y_test.to_numpy(dtype=np.float32)
        output_dim = 1

    x_train_t = torch.tensor(x_train_arr, dtype=torch.float32)
    x_valid_t = torch.tensor(x_valid_arr, dtype=torch.float32)
    x_test_t = torch.tensor(x_test_arr, dtype=torch.float32)

    if task_type == "classification":
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        y_valid_t = torch.tensor(y_valid, dtype=torch.long)
        y_test_t = torch.tensor(y_test, dtype=torch.long)
    else:
        y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        y_valid_t = torch.tensor(y_valid, dtype=torch.float32).view(-1, 1)
        y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    input_dim = x_train_t.shape[1]

    def make_model(hidden_dim: int, dropout: float):
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    direction = "maximize" if task_type == "classification" else "minimize"

    def objective(trial: optuna.Trial) -> float:
        hidden_dim = trial.suggest_int("hidden_dim", 32, 256, step=32)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        epochs = trial.suggest_int("epochs", 20, 80)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

        model = make_model(hidden_dim, dropout)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        if task_type == "classification":
            criterion = nn.CrossEntropyLoss()
        else:
            criterion = nn.MSELoss()

        loader = DataLoader(
            TensorDataset(x_train_t, y_train_t), batch_size=batch_size, shuffle=True
        )

        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            valid_out = model(x_valid_t)
            if task_type == "classification":
                valid_pred = torch.argmax(valid_out, dim=1).cpu().numpy()
                metrics = compute_metrics(
                    "classification",
                    y_valid,
                    valid_pred,
                    torch.softmax(valid_out, dim=1).cpu().numpy(),
                )
                return metrics["f1"]

            valid_pred = valid_out.cpu().numpy().ravel()
            return float(np.sqrt(mean_squared_error(y_valid, valid_pred)))

    study = optuna.create_study(direction=direction)
    study.optimize(objective, n_trials=trials)

    best = study.best_params
    best_model = make_model(int(best["hidden_dim"]), float(best["dropout"]))
    optimizer = torch.optim.Adam(best_model.parameters(), lr=float(best["lr"]))
    criterion = nn.CrossEntropyLoss() if task_type == "classification" else nn.MSELoss()

    x_train_full = torch.cat([x_train_t, x_valid_t], dim=0)
    y_train_full = torch.cat([y_train_t, y_valid_t], dim=0)

    loader = DataLoader(
        TensorDataset(x_train_full, y_train_full),
        batch_size=int(best["batch_size"]),
        shuffle=True,
    )

    best_model.train()
    for _ in range(int(best["epochs"])):
        for xb, yb in loader:
            optimizer.zero_grad()
            out = best_model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

    best_model.eval()
    with torch.no_grad():
        test_out = best_model(x_test_t)
        if task_type == "classification":
            pred = torch.argmax(test_out, dim=1).cpu().numpy()
            proba = torch.softmax(test_out, dim=1).cpu().numpy()
            metrics = compute_metrics("classification", y_test, pred, proba)
        else:
            pred = test_out.cpu().numpy().ravel()
            metrics = compute_metrics("regression", y_test, pred)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "best_params": best,
            "task_type": task_type,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "label_classes": (
                label_encoder.classes_.tolist() if label_encoder is not None else None
            ),
        },
        artifact_path,
    )

    return {
        "model_name": "pytorch_nn",
        "best_params": best,
        "metrics": metrics,
        "ranking_score": metric_value_for_ranking(task_type, metrics),
        "artifact_path": str(artifact_path),
    }


def run_model_training(
    model_name: str,
    split: SplitData,
    task_type: str,
    trials: int,
    random_seed: int,
    n_jobs: int,
    artifacts_dir: Path,
    iteration: int,
    search_space: dict[str, Any] | None = None,
    cv_strategy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    artifact_suffix = "pt" if model_name == "pytorch_nn" else "joblib"
    artifact_path = artifacts_dir / f"iter_{iteration}_{model_name}.{artifact_suffix}"

    if model_name == "pytorch_nn":
        return train_pytorch_model(
            split=split,
            task_type=task_type,
            trials=trials,
            random_seed=random_seed,
            artifact_path=artifact_path,
        )

    return train_sklearn_family(
        model_name=model_name,
        split=split,
        task_type=task_type,
        trials=trials,
        random_seed=random_seed,
        n_jobs=n_jobs,
        artifact_path=artifact_path,
        search_space=search_space,
        cv_strategy=cv_strategy,
    )


def rebalance_training_split(split: SplitData, task_type: str) -> SplitData:
    if task_type != "classification":
        return split

    y = split.y_train
    counts = y.value_counts(dropna=False)
    if len(counts) < 2:
        return split

    ratio = float(counts.max() / max(1, counts.min()))
    if ratio < 1.5:
        return split

    train_df = split.x_train.copy()
    train_df["__target__"] = split.y_train.values

    majority_count = int(counts.max())
    balanced_parts = []
    for cls in counts.index:
        cls_df = train_df[train_df["__target__"] == cls]
        sampled = cls_df.sample(n=majority_count, replace=True, random_state=42)
        balanced_parts.append(sampled)

    balanced = pd.concat(balanced_parts, axis=0).sample(frac=1.0, random_state=42)
    split.x_train = balanced.drop(columns=["__target__"])
    split.y_train = balanced["__target__"]
    return split


def _detect_class_weight_mode(y_train: pd.Series) -> str | None:
    counts = y_train.value_counts(dropna=False)
    if len(counts) < 2:
        return None
    ratio = float(counts.max() / max(1, counts.min()))
    if ratio >= 1.5:
        return "balanced"
    return None


def run_flaml_baseline(
    split: SplitData,
    task_type: str,
    random_seed: int,
    artifacts_dir: Path,
    iteration: int,
    time_budget_s: int = 60,
) -> dict[str, Any] | None:
    try:
        from flaml import AutoML
    except ImportError:
        return None

    automl = AutoML()
    settings = {
        "time_budget": time_budget_s,
        "metric": "f1" if task_type == "classification" else "rmse",
        "task": "classification" if task_type == "classification" else "regression",
        "seed": random_seed,
        "verbose": 0,
        "log_file_name": "/dev/null",
    }

    x_train_full = pd.concat([split.x_train, split.x_valid], axis=0)
    y_train_full = pd.concat([split.y_train, split.y_valid], axis=0)

    if task_type == "classification" and pd.Series(y_train_full).nunique(dropna=True) > 2:
        return None

    automl.fit(X_train=x_train_full, y_train=y_train_full, **settings)

    try:
        y_pred = automl.predict(split.x_test)
    except Exception:
        return None

    if y_pred is None:
        return None

    y_proba = None
    if task_type == "classification":
        try:
            y_proba = automl.predict_proba(split.x_test)
        except Exception:
            y_proba = None

    metrics = compute_metrics(task_type, split.y_test, y_pred, y_proba)

    artifact_path = artifacts_dir / f"iter_{iteration}_flaml.joblib"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(automl, artifact_path)

    return {
        "model_name": "flaml_baseline",
        "best_params": {
            "estimator": automl.best_estimator,
            "config": automl.best_config,
        },
        "metrics": metrics,
        "ranking_score": metric_value_for_ranking(task_type, metrics),
        "artifact_path": str(artifact_path),
    }
