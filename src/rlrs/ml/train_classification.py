"""MVP image classification trainer."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from rlrs.config import TrainConfig
from rlrs.db.repository import get_dataset_version
from rlrs.db.session import get_session
from rlrs.repro import set_global_seed
from rlrs.tracking.mlflow_client import log_artifact, log_metrics, log_params, start_run


def _flatten_dict(payload: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in payload.items():
        name = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, dict):
            flat.update(_flatten_dict(value, name))
        else:
            flat[name] = value
    return flat


def _build_datasets(config: TrainConfig):
    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
    )

    if config.dataset.type == "cifar10":
        root = Path(config.output_dir) / "data"
        train_set = datasets.CIFAR10(root=str(root), train=True, download=True, transform=transform)
        val_set = datasets.CIFAR10(root=str(root), train=False, download=True, transform=transform)
        return train_set, val_set

    if not config.dataset.dataset_version_id:
        raise ValueError("dataset.dataset_version_id is required for registry datasets.")

    with get_session() as session:
        dataset_version = get_dataset_version(session, config.dataset.dataset_version_id)
        if dataset_version is None:
            raise ValueError(f"Dataset version not found: {config.dataset.dataset_version_id}")
        source_uri = Path(dataset_version.source_uri)

    train_dir = source_uri / "train"
    val_dir = source_uri / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError("Expected train/ and val/ folders in dataset root.")

    train_set = datasets.ImageFolder(root=str(train_dir), transform=transform)
    val_set = datasets.ImageFolder(root=str(val_dir), transform=transform)
    return train_set, val_set


def _build_model(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct / max(1, targets.size(0))


def train_classification(config: TrainConfig) -> dict[str, Any]:
    if config.model.name != "resnet18":
        raise ValueError(f"Unsupported model name: {config.model.name}")

    previous_tracking = os.getenv("RLRS_TRACKING_ENABLED")
    os.environ["RLRS_TRACKING_ENABLED"] = "true" if config.tracking.enabled else "false"
    try:
        return _train_classification_impl(config)
    finally:
        if previous_tracking is None:
            os.environ.pop("RLRS_TRACKING_ENABLED", None)
        else:
            os.environ["RLRS_TRACKING_ENABLED"] = previous_tracking


def _train_classification_impl(config: TrainConfig) -> dict[str, Any]:
    set_global_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best.ckpt"
    summary_path = output_dir / "run_summary.json"

    train_set, val_set = _build_datasets(config)
    train_loader = DataLoader(
        train_set,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
    )

    model = _build_model(num_classes=len(train_set.classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    history: list[dict[str, float]] = []

    run_id: str | None = None
    if config.tracking.enabled:
        run_context = start_run(run_name="rlrs-train", tags={"task": "train"})
    else:
        run_context = None

    if run_context:
        context_manager = run_context
    else:
        context_manager = nullcontext()

    with context_manager as run:
        if config.tracking.enabled:
            run_id = run.info.run_id
            flat_config = _flatten_dict(config.model_dump())
            log_params({k: str(v) for k, v in flat_config.items()})

        for epoch in range(1, config.train.epochs + 1):
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            for inputs, targets in train_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)
                train_correct += (outputs.argmax(dim=1) == targets).sum().item()
                train_total += targets.size(0)

            train_loss /= max(1, train_total)
            train_acc = train_correct / max(1, train_total)

            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item() * inputs.size(0)
                    val_correct += (outputs.argmax(dim=1) == targets).sum().item()
                    val_total += targets.size(0)

            val_loss /= max(1, val_total)
            val_acc = val_correct / max(1, val_total)

            metrics = {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            history.append(metrics)
            if config.tracking.enabled:
                log_metrics(metrics, step=epoch)

            print(
                f"Epoch {epoch}/{config.train.epochs} - "
                f"train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} "
                f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}"
            )

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "val_acc": val_acc,
                    },
                    checkpoint_path,
                )

        if config.tracking.enabled and checkpoint_path.exists():
            log_artifact(checkpoint_path)

    summary = {
        "run_id": run_id,
        "dataset_version_id": config.dataset.dataset_version_id,
        "best_val_acc": best_val_acc,
        "checkpoint_path": str(checkpoint_path),
        "metrics": history,
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    return summary
