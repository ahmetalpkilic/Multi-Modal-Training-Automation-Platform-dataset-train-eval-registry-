"""MVP object detection trainer using COCO-style annotations."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from rlrs.config import TrainConfig
from rlrs.db.repository import get_dataset_version
from rlrs.db.session import get_session
from rlrs.ml.trainer import Trainer
from rlrs.repro import set_global_seed
from rlrs.tracking.mlflow_client import log_artifact, log_metrics, log_params, start_run


class CocoDetectionDataset(Dataset):
    def __init__(self, images_root: Path, annotations_path: Path):
        self.images_root = images_root
        self.annotations_path = annotations_path
        self._load_annotations()

    def _load_annotations(self) -> None:
        data = json.loads(self.annotations_path.read_text())
        images = data.get("images", [])
        annotations = data.get("annotations", [])
        categories = data.get("categories", [])

        self.categories = {cat["id"]: cat["name"] for cat in categories}
        self.category_ids = sorted(self.categories.keys())
        self.category_id_map = {cat_id: idx + 1 for idx, cat_id in enumerate(self.category_ids)}

        self.images = {img["id"]: img for img in images}
        self.image_ids = list(self.images.keys())

        self.image_to_annotations: dict[int, list[dict[str, Any]]] = {
            img_id: [] for img_id in self.image_ids
        }
        for ann in annotations:
            image_id = ann["image_id"]
            if image_id in self.image_to_annotations:
                self.image_to_annotations[image_id].append(ann)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = self.image_ids[index]
        image_info = self.images[image_id]
        image_path = self.images_root / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")

        anns = self.image_to_annotations.get(image_id, [])
        boxes = []
        labels = []
        areas = []
        iscrowd = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            cat_id = ann["category_id"]
            labels.append(self.category_id_map.get(cat_id, 0))
            areas.append(float(ann.get("area", w * h)))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([image_id]),
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
        }

        image_tensor = torch.tensor(list(image.getdata()), dtype=torch.uint8)
        image_tensor = (
            image_tensor.view(image.height, image.width, 3).permute(2, 0, 1).float() / 255.0
        )
        return image_tensor, target


class DetectionTrainer(Trainer):
    def __init__(self, config: TrainConfig):
        if config.model.name != "fasterrcnn_resnet50_fpn":
            raise ValueError(f"Unsupported detection model: {config.model.name}")
        self.config = config

    def _load_dataset(self) -> CocoDetectionDataset:
        if not self.config.dataset.dataset_version_id:
            raise ValueError("dataset.dataset_version_id is required for detection.")

        with get_session() as session:
            dataset_version = get_dataset_version(session, self.config.dataset.dataset_version_id)
            if dataset_version is None:
                raise ValueError(
                    f"Dataset version not found: {self.config.dataset.dataset_version_id}"
                )
            if not dataset_version.coco_annotations_uri:
                raise ValueError("COCO annotations URI not set for dataset version.")
            images_root = Path(dataset_version.source_uri)
            annotations_path = Path(dataset_version.coco_annotations_uri)

        return CocoDetectionDataset(images_root=images_root, annotations_path=annotations_path)

    def train(self) -> dict[str, Any]:
        previous_tracking = os.getenv("RLRS_TRACKING_ENABLED")
        os.environ["RLRS_TRACKING_ENABLED"] = "true" if self.config.tracking.enabled else "false"
        try:
            return self._train_impl()
        finally:
            if previous_tracking is None:
                os.environ.pop("RLRS_TRACKING_ENABLED", None)
            else:
                os.environ["RLRS_TRACKING_ENABLED"] = previous_tracking

    def _train_impl(self) -> dict[str, Any]:
        set_global_seed(self.config.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / "best.ckpt"
        summary_path = output_dir / "run_summary.json"

        dataset = self._load_dataset()
        num_classes = len(dataset.category_ids) + 1

        model = models.detection.fasterrcnn_resnet50_fpn(weights=None, num_classes=num_classes)
        model.to(device)

        def collate(batch):
            images, targets = zip(*batch, strict=False)
            return list(images), list(targets)

        loader = DataLoader(
            dataset,
            batch_size=self.config.train.batch_size,
            shuffle=True,
            num_workers=self.config.train.num_workers,
            collate_fn=collate,
        )

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=self.config.train.lr, momentum=0.9)

        best_loss = float("inf")
        history: list[dict[str, float]] = []

        run_id: str | None = None
        run_context = (
            start_run(run_name="rlrs-detection-train", tags={"task": "detection"})
            if self.config.tracking.enabled
            else None
        )
        if run_context:
            context_manager = run_context
        else:
            from contextlib import nullcontext

            context_manager = nullcontext()

        with context_manager as run:
            if self.config.tracking.enabled:
                run_id = run.info.run_id
                log_params(
                    {"model": self.config.model.name, "batch_size": self.config.train.batch_size}
                )

            for epoch in range(1, self.config.train.epochs + 1):
                model.train()
                total_loss = 0.0
                total_samples = 0
                for images, targets in loader:
                    images = [img.to(device) for img in images]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += float(loss.item()) * len(images)
                    total_samples += len(images)

                avg_loss = total_loss / max(1, total_samples)
                history.append({"train_loss": avg_loss})
                if self.config.tracking.enabled:
                    log_metrics({"train_loss": avg_loss}, step=epoch)

                print(f"Epoch {epoch}/{self.config.train.epochs} - train_loss: {avg_loss:.4f}")

                if avg_loss <= best_loss:
                    best_loss = avg_loss
                    torch.save({"epoch": epoch, "model_state": model.state_dict()}, checkpoint_path)

            if self.config.tracking.enabled and checkpoint_path.exists():
                log_artifact(checkpoint_path)

        summary = {
            "run_id": run_id,
            "dataset_version_id": self.config.dataset.dataset_version_id,
            "best_train_loss": best_loss,
            "checkpoint_path": str(checkpoint_path),
            "metrics": history,
        }
        summary_path.write_text(json.dumps(summary, indent=2))
        return summary

    def eval(self) -> dict[str, Any]:
        return {"status": "not_implemented"}

    def infer(self, inputs: Any) -> Any:
        return {"status": "not_implemented"}


def train_detection(config: TrainConfig) -> dict[str, Any]:
    trainer = DetectionTrainer(config)
    return trainer.train()
