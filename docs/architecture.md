# Architecture

## Components

- CLI: Typer-based entrypoints for dataset management, training, evaluation, and tracking.
- Config + repro: Pydantic models for train/eval configs and a global seed helper for repeatable runs.
- DB registry: SQLAlchemy models + Alembic migrations for datasets, versions, splits, and items.
- Ingestion: Folder-based ingestion with image validation, per-item checksums, and manifest hashing.
- Training: PyTorch resnet18 baseline using ImageFolder datasets or CIFAR10 fallback.
- Tracking: Optional MLflow integration with lazy imports and no-op behavior when disabled.
- Evaluation/reporting: Computes metrics and produces an HTML report with plots.

## Data Model

- Dataset
  - has many DatasetVersion
- DatasetVersion
  - belongs to Dataset
  - has many Split
- Split
  - belongs to DatasetVersion
  - has many Item
- Item
  - belongs to Split

## Tradeoffs

- SQLAlchemy + Alembic: portable and migration-friendly, with a small setup cost.
- Typer CLI: fast iteration and clear UX, keeps orchestration out of notebooks.
- MLflow optional: enables tracking without forcing heavy dependencies for offline use.
- Checksums: stronger reproducibility guarantees at the cost of ingestion time.

## Extension Points

- Object detection: add COCO-style ingestion, detection trainers, and mAP reporting.
- Video: add clip manifests, temporal models, and sequence-level metrics.
- Distributed systems: add launchers (e.g., torchrun) and centralized logging.
