from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import secrets
from typing import Any

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from core.config import Settings, load_settings
from core.job_manager import JobManager
from orchestrator import AutoMLOrchestrator


ALLOWED_EXTENSIONS = {"csv", "parquet", "pq"}


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _dataset_options(settings: Settings) -> list[dict[str, str]]:
    options: list[dict[str, str]] = []
    for path in sorted(settings.datasets_dir.glob("*")):
        if path.is_file() and path.suffix.lower().lstrip(".") in ALLOWED_EXTENSIONS:
            options.append({"name": path.name, "value": str(path)})
    return options


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or load_settings(Path(__file__).resolve().parent)
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    job_manager = JobManager()
    uploads_dir = settings.experiments_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    def run_job(payload: dict[str, Any]) -> dict[str, Any]:
        max_iters = int(payload["max_iterations"])
        quick_mode = payload.get("quick_mode", False)
        if quick_mode:
            job_settings = replace(
                settings,
                max_iterations=min(1, max_iters),
                optuna_trials=3,
                no_improvement_patience=1,
            )
        else:
            job_settings = replace(settings, max_iterations=max_iters)
        orchestrator = AutoMLOrchestrator(job_settings)
        return orchestrator.run(
            dataset_path=payload["dataset_path"],
            target_column=payload.get("target_column") or None,
            quick_mode=quick_mode,
        )

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            datasets=_dataset_options(settings),
            default_iterations=settings.max_iterations,
            default_target="target",
        )

    @app.post("/jobs")
    def create_job():
        dataset_path = request.form.get("dataset_path", "").strip()
        target_column = request.form.get("target_column", "").strip()
        max_iterations = int(request.form.get("max_iterations", settings.max_iterations))
        quick_mode = request.form.get("quick_mode") == "1"

        upload = request.files.get("dataset_file")
        if upload and upload.filename:
            if not _allowed_file(upload.filename):
                flash("Upload a CSV or Parquet dataset.", "error")
                return redirect(url_for("index"))
            filename = secure_filename(upload.filename)
            saved_path = uploads_dir / f"{Path(filename).stem}_{uuid4_hex()}{Path(filename).suffix}"
            upload.save(saved_path)
            dataset_path = str(saved_path)
        elif not dataset_path:
            flash("Choose a dataset or upload one.", "error")
            return redirect(url_for("index"))

        job_id = job_manager.submit(
            run_job,
            {
                "dataset_path": dataset_path,
                "target_column": target_column,
                "max_iterations": max_iterations,
                "quick_mode": quick_mode,
            },
        )
        return redirect(url_for("job_detail", job_id=job_id))

    @app.get("/jobs/<job_id>")
    def job_detail(job_id: str):
        job = job_manager.get(job_id)
        if job is None:
            flash(
                "That job link is no longer available (likely from a previous server run). Start a new run.",
                "error",
            )
            return redirect(url_for("index"))
        return render_template("job.html", job=job)

    @app.get("/api/jobs/<job_id>")
    def job_api(job_id: str):
        job = job_manager.get(job_id)
        if job is None:
            abort(404)
        return jsonify(job.__dict__)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


def uuid4_hex() -> str:
    from uuid import uuid4

    return uuid4().hex
