"""CLI for Reality Labs Research Systems."""

from __future__ import annotations

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table
from sqlalchemy.exc import SQLAlchemyError

from rlrs.config import EvalConfig, TrainConfig, load_config
from rlrs.datasets.ingest import ingest_dataset
from rlrs.db.repository import (
    get_dataset,
    get_dataset_by_name,
    list_dataset_versions,
    list_datasets,
)
from rlrs.db.session import get_session
from rlrs.ml.eval_classification import eval_classification
from rlrs.ml.train_classification import train_classification
from rlrs.ml.train_detection import train_detection
from rlrs.ml.train_video import train_video
from rlrs.tracking.mlflow_client import configure_tracking_uri, log_metrics, start_run

app = typer.Typer(help="RLRS command line interface.")


dataset_app = typer.Typer(help="Manage datasets.")
app.add_typer(dataset_app, name="dataset")

tracking_app = typer.Typer(help="Experiment tracking commands.")
app.add_typer(tracking_app, name="tracking")


def _not_implemented(message: str) -> None:
    typer.echo(message)
    raise typer.Exit(code=1)


@dataset_app.command("add", help="Add a dataset to the registry.")
def dataset_add(
    name: str = typer.Option(..., "--name", "-n", help="Dataset name."),
    description: str = typer.Option(..., "--description", "-d", help="Dataset description."),
    path: str = typer.Option(..., "--path", "-p", help="Path to dataset folder."),
    version: str | None = typer.Option(None, "--version", "-v", help="Dataset version label."),
    coco_annotations: str | None = typer.Option(
        None, "--coco-annotations", help="Path to COCO JSON annotations."
    ),
) -> None:
    try:
        with get_session() as session:
            dataset_version, skipped = ingest_dataset(
                session=session,
                name=name,
                description=description,
                folder=path,
                version=version,
                coco_annotations_uri=coco_annotations,
            )
    except (OSError, ValueError, SQLAlchemyError) as exc:
        typer.echo(f"Failed to ingest dataset: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("Dataset ingested.")
    typer.echo(f"Dataset version id: {dataset_version.id}")
    typer.echo(f"Items ingested: {dataset_version.num_items}")
    typer.echo(f"Items skipped: {skipped}")


@dataset_app.command("list", help="List datasets in the registry.")
def dataset_list() -> None:
    console = Console()
    table = Table(title="Datasets")
    table.add_column("ID", style="bold")
    table.add_column("Name")
    table.add_column("Description")
    table.add_column("Created At")

    try:
        with get_session() as session:
            datasets = list_datasets(session)
    except SQLAlchemyError as exc:
        typer.echo(f"Database error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for dataset in datasets:
        table.add_row(dataset.id, dataset.name, dataset.description, str(dataset.created_at))

    console.print(table)


@dataset_app.command("show", help="Show dataset details.")
def dataset_show(identifier: str = typer.Argument(..., help="Dataset id or name.")) -> None:
    console = Console()
    try:
        with get_session() as session:
            dataset = get_dataset(session, identifier) or get_dataset_by_name(session, identifier)
            if dataset is None:
                typer.echo(f"Dataset not found: {identifier}", err=True)
                raise typer.Exit(code=1)
            versions = list_dataset_versions(session, dataset.id)
    except SQLAlchemyError as exc:
        typer.echo(f"Database error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    dataset_table = Table(title="Dataset")
    dataset_table.add_column("ID", style="bold")
    dataset_table.add_column("Name")
    dataset_table.add_column("Description")
    dataset_table.add_column("Created At")
    dataset_table.add_row(dataset.id, dataset.name, dataset.description, str(dataset.created_at))
    console.print(dataset_table)

    versions_table = Table(title="Versions")
    versions_table.add_column("ID", style="bold")
    versions_table.add_column("Version")
    versions_table.add_column("Source URI")
    versions_table.add_column("Checksum")
    versions_table.add_column("Num Items", justify="right")
    versions_table.add_column("Created At")
    for version in versions:
        versions_table.add_row(
            version.id,
            version.version,
            version.source_uri,
            version.checksum,
            str(version.num_items),
            str(version.created_at),
        )
    console.print(versions_table)


@app.command(help="Train a model.")
def train(
    config: str | None = typer.Option(
        None, "--config", "-c", help="Path to a YAML training config."
    ),
) -> None:
    if config is None:
        typer.echo("Missing required --config for training.", err=True)
        raise typer.Exit(code=1)
    try:
        train_config = load_config(config, TrainConfig)
    except (OSError, ValueError, ValidationError) as exc:
        typer.echo(f"Invalid training config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        if train_config.task == "classification":
            summary = train_classification(train_config)
        elif train_config.task == "detection":
            summary = train_detection(train_config)
        elif train_config.task == "video":
            summary = train_video(train_config)
        else:
            typer.echo(f"Unsupported task: {train_config.task}", err=True)
            raise typer.Exit(code=1)
    except Exception as exc:
        typer.echo(f"Training failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Training complete. Best val acc: {summary['best_val_acc']:.4f}")


@app.command(help="Evaluate a model.")
def eval(
    config: str | None = typer.Option(
        None, "--config", "-c", help="Path to a YAML evaluation config."
    ),
) -> None:
    if config is None:
        typer.echo("Missing required --config for evaluation.", err=True)
        raise typer.Exit(code=1)
    try:
        eval_config = load_config(config, EvalConfig)
    except (OSError, ValueError, ValidationError) as exc:
        typer.echo(f"Invalid evaluation config: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if eval_config.task != "classification":
        typer.echo(f"Unsupported task: {eval_config.task}", err=True)
        raise typer.Exit(code=1)

    try:
        summary = eval_classification(eval_config)
    except Exception as exc:
        typer.echo(f"Evaluation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("Evaluation complete.")
    typer.echo(f"Report: {summary['report_path']}")


@app.command(help="Run inference.")
def infer() -> None:
    _not_implemented("Not implemented")


@app.command(help="Export artifacts.")
def export() -> None:
    _not_implemented("Not implemented")


@tracking_app.command("ping", help="Verify MLflow tracking connection.")
def tracking_ping() -> None:
    try:
        tracking_uri = configure_tracking_uri()
        typer.echo(f"MLflow tracking URI: {tracking_uri}")
        with start_run(run_name="rlrs-tracking-ping", tags={"source": "rlrs"}):
            log_metrics({"ping": 1.0})
        typer.echo("Tracking ping succeeded.")
    except Exception as exc:
        typer.echo(f"Tracking ping failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
