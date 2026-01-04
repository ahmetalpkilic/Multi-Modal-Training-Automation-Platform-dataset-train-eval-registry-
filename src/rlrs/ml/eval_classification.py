"""Classification evaluation and HTML reporting."""

from __future__ import annotations

import base64
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from rlrs.config import EvalConfig
from rlrs.db.repository import get_dataset_version
from rlrs.db.session import get_session
from rlrs.tracking.mlflow_client import log_artifact, start_run


def _build_datasets(config: EvalConfig):
    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
    )

    if config.dataset.type == "cifar10":
        root = Path(config.output_dir) / "data"
        test_set = datasets.CIFAR10(root=str(root), train=False, download=True, transform=transform)
        return test_set

    if not config.dataset.dataset_version_id:
        raise ValueError("dataset.dataset_version_id is required for registry datasets.")

    with get_session() as session:
        dataset_version = get_dataset_version(session, config.dataset.dataset_version_id)
        if dataset_version is None:
            raise ValueError(f"Dataset version not found: {config.dataset.dataset_version_id}")
        source_uri = Path(dataset_version.source_uri)

    test_dir = source_uri / "test"
    val_dir = source_uri / "val"
    if test_dir.is_dir():
        return datasets.ImageFolder(root=str(test_dir), transform=transform)
    if val_dir.is_dir():
        return datasets.ImageFolder(root=str(val_dir), transform=transform)

    raise FileNotFoundError("Expected test/ or val/ folder in dataset root.")


def _build_model(num_classes: int) -> torch.nn.Module:
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="png", bbox_inches="tight")
    plt.close(fig)


def eval_classification(config: EvalConfig) -> dict[str, Any]:
    if config.model.name != "resnet18":
        raise ValueError(f"Unsupported model name: {config.model.name}")

    previous_tracking = os.getenv("RLRS_TRACKING_ENABLED")
    os.environ["RLRS_TRACKING_ENABLED"] = "true" if config.tracking.enabled else "false"

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        dataset = _build_datasets(config)
        loader = DataLoader(
            dataset,
            batch_size=config.eval.batch_size,
            shuffle=False,
            num_workers=config.eval.num_workers,
        )

        model = _build_model(num_classes=len(dataset.classes)).to(device)
        checkpoint = torch.load(config.checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        all_probs: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = model(inputs)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
                all_targets.append(targets.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)
        y_pred = y_prob.argmax(axis=1)

        num_classes = y_prob.shape[1]
        class_names = list(dataset.classes)[:num_classes]

        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(num_classes)), zero_division=0
        )

        pr_curve_data: dict[str, Any] = {}
        pr_fig = plt.figure(figsize=(6, 4))
        if num_classes == 1:
            y_true_bin = (y_true == 0).astype(int)
            p, r, _ = precision_recall_curve(y_true_bin, y_prob[:, 0])
            pr_curve_data[class_names[0] if class_names else "class0"] = {
                "precision": p.tolist(),
                "recall": r.tolist(),
            }
            plt.plot(r, p, label=class_names[0] if class_names else "class0")
            plt.legend(loc="best")
        elif num_classes == 2:
            y_true_bin = (y_true == 1).astype(int)
            positive_name = class_names[1] if len(class_names) > 1 else "positive"
            prob = y_prob[:, 1] if y_prob.shape[1] > 1 else y_prob[:, 0]
            p, r, _ = precision_recall_curve(y_true_bin, prob)
            pr_curve_data[positive_name] = {"precision": p.tolist(), "recall": r.tolist()}
            plt.plot(r, p, label=positive_name)
            plt.legend(loc="best")
        elif num_classes <= 5:
            y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
            for idx, class_name in enumerate(class_names):
                p, r, _ = precision_recall_curve(y_true_bin[:, idx], y_prob[:, idx])
                pr_curve_data[class_name] = {"precision": p.tolist(), "recall": r.tolist()}
                plt.plot(r, p, label=class_name)
            plt.legend(loc="best")
        else:
            y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
            p, r, _ = precision_recall_curve(y_true_bin.ravel(), y_prob.ravel())
            pr_curve_data["micro"] = {"precision": p.tolist(), "recall": r.tolist()}
            plt.plot(r, p, label="micro")
            plt.legend(loc="best")

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")

        cm_fig = plt.figure(figsize=(6, 5))
        plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.colorbar()
        tick_marks = np.arange(num_classes)
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)
        plt.ylabel("True label")
        plt.xlabel("Predicted label")

        cm_path = output_dir / "confusion_matrix.png"
        pr_path = output_dir / "pr_curve.png"
        _save_figure(cm_fig, cm_path)
        _save_figure(pr_fig, pr_path)

        report_html = output_dir / "report.html"
        cm_b64 = base64.b64encode(cm_path.read_bytes()).decode("ascii")
        pr_b64 = base64.b64encode(pr_path.read_bytes()).decode("ascii")
        metrics_table = "".join(
            f"<tr><td>{name}</td><td>{precision[i]:.4f}</td><td>{recall[i]:.4f}</td><td>{f1[i]:.4f}</td><td>{support[i]}</td></tr>"
            for i, name in enumerate(class_names)
        )

        html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <title>RLRS Classification Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    h2 {{ margin-top: 24px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; }}
    th {{ background-color: #f4f4f4; }}
    img {{ max-width: 100%; height: auto; }}
  </style>
</head>
<body>
  <h1>Classification Evaluation Report</h1>

  <h2>Confusion Matrix</h2>
  <img src=\"data:image/png;base64,{cm_b64}\" alt=\"Confusion Matrix\" />

  <h2>Per-Class Metrics</h2>
  <table>
    <thead>
      <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
    </thead>
    <tbody>
      {metrics_table}
    </tbody>
  </table>

  <h2>Precision-Recall Curve</h2>
  <img src=\"data:image/png;base64,{pr_b64}\" alt=\"PR Curve\" />
</body>
</html>
"""
        report_html.write_text(html)

        summary = {
            "dataset_version_id": config.dataset.dataset_version_id,
            "confusion_matrix": cm.tolist(),
            "per_class": {
                name: {
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                }
                for i, name in enumerate(class_names)
            },
            "pr_curve": pr_curve_data,
            "report_path": str(report_html),
        }

        summary_path = output_dir / "eval_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))

        run_context = (
            start_run(run_name="rlrs-eval", tags={"task": "eval"})
            if config.tracking.enabled
            else nullcontext()
        )
        with run_context:
            if config.tracking.enabled:
                log_artifact(report_html)
                log_artifact(cm_path)
                log_artifact(pr_path)
                log_artifact(summary_path)

        return summary
    finally:
        if previous_tracking is None:
            os.environ.pop("RLRS_TRACKING_ENABLED", None)
        else:
            os.environ["RLRS_TRACKING_ENABLED"] = previous_tracking
