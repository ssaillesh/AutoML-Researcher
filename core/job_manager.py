from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Callable
from uuid import uuid4


@dataclass
class JobRecord:
    job_id: str
    status: str = "pending"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    finished_at: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None


class JobManager:
    def __init__(self) -> None:
        self._lock = Lock()
        self._jobs: dict[str, JobRecord] = {}

    def submit(self, runner: Callable[[dict[str, Any]], dict[str, Any]], payload: dict[str, Any]) -> str:
        job_id = str(uuid4())
        record = JobRecord(job_id=job_id, payload=payload)
        with self._lock:
            self._jobs[job_id] = record

        thread = Thread(target=self._run_job, args=(job_id, runner, payload), daemon=True)
        thread.start()
        return job_id

    def _run_job(
        self,
        job_id: str,
        runner: Callable[[dict[str, Any]], dict[str, Any]],
        payload: dict[str, Any],
    ) -> None:
        self.update(job_id, status="running", started_at=datetime.now(timezone.utc).isoformat())
        try:
            result = runner(payload)
            self.update(
                job_id,
                status="success",
                finished_at=datetime.now(timezone.utc).isoformat(),
                result=result,
            )
        except Exception as exc:  # pragma: no cover - runtime safety
            self.update(
                job_id,
                status="error",
                finished_at=datetime.now(timezone.utc).isoformat(),
                error=str(exc),
            )

    def update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            record = self._jobs[job_id]
            for key, value in changes.items():
                setattr(record, key, value)

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)
