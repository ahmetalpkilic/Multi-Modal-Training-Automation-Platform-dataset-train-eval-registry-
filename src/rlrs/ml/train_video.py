"""MVP video classification trainer."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.io import read_video
from torchvision.transforms import Compose, Normalize, Resize

from rlrs.config import TrainConfig
from rlrs.db.repository import get_dataset_version
from rlrs.db.session import get_session
from rlrs.repro import set_global_seed
from rlrs.tracking.mlflow_client import log_artifact, log_metrics, log_params, start_run


class VideoFolderDataset(Dataset):
    def __init__(self, root: Path, split: str, num_frames: int, frame_stride: int):
        self.root = root
        self.split = split
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.classes = sorted([p.name for p in (root / split).iterdir() if p.is_dir()])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples: list[tuple[Path, int]] = []
        for class_name in self.classes:
            for path in sorted((root / split / class_name).rglob("*")):
                if path.is_file():
                    self.samples.append((path, self.class_to_idx[class_name]))

        self.transform = Compose(
            [
                Resize((224, 224)),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_frames(self, video: torch.Tensor) -> torch.Tensor:
        # video: T x H x W x C
        total = video.shape[0]
        stride = max(1, self.frame_stride)
        indices = list(range(0, total, stride))
        if len(indices) >= self.num_frames:
            indices = indices[: self.num_frames]
        else:
            # pad by repeating last frame
            indices = indices + [indices[-1]] * (self.num_frames - len(indices))
        frames = video[indices]
        # T x H x W x C -> T x C x H x W
        frames = frames.permute(0, 3, 1, 2).float() / 255.0
        return self.transform(frames)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        video, _, _ = read_video(str(path), pts_unit="sec")
        frames = self._sample_frames(video)
        return frames, torch.tensor(label, dtype=torch.int64)


def _build_datasets(config: TrainConfig):
    if not config.dataset.dataset_version_id:
        raise ValueError("dataset.dataset_version_id is required for video training.")

    with get_session() as session:
        dataset_version = get_dataset_version(session, config.dataset.dataset_version_id)
        if dataset_version is None:
            raise ValueError(f"Dataset version not found: {config.dataset.dataset_version_id}")
        root = Path(dataset_version.source_uri)

    train_set = VideoFolderDataset(
        root=root,
        split="train",
        num_frames=config.dataset.num_frames,
        frame_stride=config.dataset.frame_stride,
    )
    val_set = VideoFolderDataset(
        root=root,
        split="val",
        num_frames=config.dataset.num_frames,
        frame_stride=config.dataset.frame_stride,
    )
    return train_set, val_set


def _build_model(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_video(config: TrainConfig) -> dict[str, Any]:
    if config.model.name != "resnet18":
        raise ValueError(f"Unsupported video model name: {config.model.name}")

    previous_tracking = os.getenv("RLRS_TRACKING_ENABLED")
    os.environ["RLRS_TRACKING_ENABLED"] = "true" if config.tracking.enabled else "false"
    try:
        return _train_video_impl(config)
    finally:
        if previous_tracking is None:
            os.environ.pop("RLRS_TRACKING_ENABLED", None)
        else:
            os.environ["RLRS_TRACKING_ENABLED"] = previous_tracking


def _train_video_impl(config: TrainConfig) -> dict[str, Any]:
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
    run_context = (
        start_run(run_name="rlrs-video-train", tags={"task": "video"})
        if config.tracking.enabled
        else None
    )
    if run_context:
        context_manager = run_context
    else:
        from contextlib import nullcontext

        context_manager = nullcontext()

    with context_manager as run:
        if config.tracking.enabled:
            run_id = run.info.run_id
            log_params({"model": config.model.name, "batch_size": config.train.batch_size})

        for epoch in range(1, config.train.epochs + 1):
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            total_frames = 0
            start_time = time.time()

            for frames, targets in train_loader:
                # frames: B x T x C x H x W
                batch_size, num_frames = frames.shape[0], frames.shape[1]
                total_frames += batch_size * num_frames

                frames = frames.to(device)
                targets = targets.to(device)

                # Flatten frames into batch for 2D CNN
                flat_frames = frames.view(-1, *frames.shape[2:])
                logits = model(flat_frames)
                logits = logits.view(batch_size, num_frames, -1).mean(dim=1)

                loss = criterion(logits, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * batch_size
                train_correct += (logits.argmax(dim=1) == targets).sum().item()
                train_total += batch_size

            elapsed = max(1e-6, time.time() - start_time)
            frames_per_sec = total_frames / elapsed

            train_loss /= max(1, train_total)
            train_acc = train_correct / max(1, train_total)

            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for frames, targets in val_loader:
                    batch_size, num_frames = frames.shape[0], frames.shape[1]
                    frames = frames.to(device)
                    targets = targets.to(device)
                    flat_frames = frames.view(-1, *frames.shape[2:])
                    logits = model(flat_frames)
                    logits = logits.view(batch_size, num_frames, -1).mean(dim=1)
                    loss = criterion(logits, targets)
                    val_loss += loss.item() * batch_size
                    val_correct += (logits.argmax(dim=1) == targets).sum().item()
                    val_total += batch_size

            val_loss /= max(1, val_total)
            val_acc = val_correct / max(1, val_total)

            metrics = {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "frames_per_sec": frames_per_sec,
            }
            history.append(metrics)
            if config.tracking.enabled:
                log_metrics(metrics, step=epoch)

            print(
                f"Epoch {epoch}/{config.train.epochs} - "
                f"train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} "
                f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f} "
                f"fps: {frames_per_sec:.2f}"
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
