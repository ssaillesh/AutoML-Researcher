from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any
import multiprocessing

from tools.training import run_model_training


def _run_training_job(job: dict[str, Any]) -> dict[str, Any]:
    try:
        result = run_model_training(
            model_name=job["model_name"],
            split=job["split"],
            task_type=job["task_type"],
            trials=job["trials"],
            random_seed=job["random_seed"],
            n_jobs=job["n_jobs"],
            artifacts_dir=job["artifacts_dir"],
            iteration=job["iteration"],
            search_space=job.get("search_space"),
            cv_strategy=job.get("cv_strategy"),
        )
        return {"ok": True, "model_name": job["model_name"], "result": result}
    except Exception as exc:
        return {
            "ok": False,
            "model_name": job["model_name"],
            "error": str(exc),
        }


def run_training_jobs_parallel(
    jobs: list[dict[str, Any]],
    max_workers: int,
    cpu_limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not jobs:
        return [], []

    available = multiprocessing.cpu_count()
    hard_limit = cpu_limit if cpu_limit is not None and cpu_limit > 0 else available
    workers = max(1, min(max_workers, hard_limit, len(jobs)))

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_training_job, job) for job in jobs]
        for future in as_completed(futures):
            payload = future.result()
            if payload.get("ok"):
                results.append(payload["result"])
            else:
                failures.append(payload)

    return results, failures
