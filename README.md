# RLRS

RLRS is a lightweight ML systems MVP for researchers and annotators to register datasets, ingest image corpora, and run reproducible training/evaluation with clear reports.
It focuses on a practical CLI workflow with a registry-backed data model and optional experiment tracking.

## Features

- Dataset Registry: versioned datasets with splits and items stored in a relational DB
- Ingestion with checksums: verify inputs and compute manifest + per-item SHA256
- Reproducible training: seeded runs with a simple resnet18 baseline
- Experiment tracking: optional MLflow integration
- HTML evaluation reports: confusion matrix + PR curves
- Tests/CI: unit, integration, and GitHub Actions pipeline

## Quickstart (CPU-only, <5 minutes)

```bash
make install
make test
```

Generate a tiny dataset:

```bash
python scripts/make_tiny_image_dataset.py --out data/tiny
```

Register the dataset:

```bash
rlrs dataset add --name tiny --path data/tiny --version v1
```

Copy the printed `dataset_version_id` into the config templates:

```bash
cp configs/example_tiny.template.yaml configs/example_tiny.yaml
cp configs/example_tiny_eval.template.yaml configs/example_tiny_eval.yaml
# edit both files and paste dataset_version_id
```

Train and evaluate:

```bash
rlrs train --config configs/example_tiny.yaml
rlrs eval --config configs/example_tiny_eval.yaml
```

Open the report:

```bash
python -m webbrowser outputs/tiny_run/report.html
```

## Docker Compose (optional)

If `docker-compose.yml` is present, you can run Postgres + MLflow locally:

```bash
docker compose up -d
export RLRS_DB_URL=postgresql+psycopg2://rlrs:rlrs@localhost:5432/rlrs
export MLFLOW_TRACKING_URI=http://localhost:5000
```

## Detection Demo (COCO JSON)

Register a dataset with COCO annotations:

```bash
rlrs dataset add --name coco-demo --path /path/to/images --version v1 --coco-annotations /path/to/annotations.json
```

Create a detection config:

```bash
cp configs/example_detection.template.yaml configs/example_detection.yaml
# edit configs/example_detection.yaml and paste dataset_version_id
```

Train:

```bash
rlrs train --config configs/example_detection.yaml
```

## Video Demo (Synthetic)

Generate a tiny video dataset and train a simple frame-averaged model:

```bash
python scripts/make_tiny_video_dataset.py --out data/tiny_videos
rlrs dataset add --name tiny-video --path data/tiny_videos --version v1
cp configs/example_video.template.yaml configs/example_video.yaml
# edit configs/example_video.yaml and paste dataset_version_id
rlrs train --config configs/example_video.yaml
```

## Development

```bash
make lint
make test
```

Code style: `ruff format` and `ruff check`.

To add a new dataset type or trainer:
- Extend `src/rlrs/config.py` with new config sections.
- Add a loader in `src/rlrs/ml/` and register it in the CLI.
- Add tests under `tests/` for the new workflow.

## Roadmap (Phase 2)

- Object detection pipelines
- Video classification ingestion and evaluation
- Distributed training launcher
