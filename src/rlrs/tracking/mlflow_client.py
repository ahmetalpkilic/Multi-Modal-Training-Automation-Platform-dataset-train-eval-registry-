"""MLflow tracking helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _tracking_uri() -> str:
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    return str(Path("./mlruns").resolve())


def _tracking_enabled() -> bool:
    value = os.getenv("RLRS_TRACKING_ENABLED", "true").lower()
    return value not in {"0", "false", "no"}


def _import_mlflow():
    import importlib

    return importlib.import_module("mlflow")


def configure_tracking_uri() -> str:
    if not _tracking_enabled():
        return _tracking_uri()
    mlflow = _import_mlflow()
    tracking_uri = _tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


class _NoOpRunInfo:
    run_id = None


class _NoOpRun:
    info = _NoOpRunInfo()


@contextmanager
def start_run(run_name: str, tags: dict | None = None) -> Iterator[Any]:
    if not _tracking_enabled():
        yield _NoOpRun()
        return
    mlflow = _import_mlflow()
    configure_tracking_uri()
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        yield run


def log_params(params: dict) -> None:
    if not _tracking_enabled():
        return
    mlflow = _import_mlflow()
    mlflow.log_params(params)


def log_metrics(metrics: dict, step: int | None = None) -> None:
    if not _tracking_enabled():
        return
    mlflow = _import_mlflow()
    mlflow.log_metrics(metrics, step=step)


def log_artifact(path: str | Path) -> None:
    if not _tracking_enabled():
        return
    mlflow = _import_mlflow()
    mlflow.log_artifact(str(path))
