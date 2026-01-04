import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from rlrs.config import EvalConfig, TrainConfig
from rlrs.datasets.ingest import ingest_dataset
from rlrs.db.models import Base
from rlrs.db.session import get_engine, get_session


def _make_image(path: Path, color: tuple[int, int, int]) -> None:
    image = Image.new("RGB", (16, 16), color=color)
    image.save(path)


def _create_dataset(root: Path) -> None:
    for split in ("train", "val", "test"):
        for class_name in ("class0", "class1"):
            (root / split / class_name).mkdir(parents=True, exist_ok=True)

    for i in range(2):
        _make_image(root / "train" / "class0" / f"c0_{i}.png", (255, 0, 0))
        _make_image(root / "train" / "class1" / f"c1_{i}.png", (0, 255, 0))
        _make_image(root / "val" / "class0" / f"c0_{i}.png", (255, 0, 0))
        _make_image(root / "val" / "class1" / f"c1_{i}.png", (0, 255, 0))
        _make_image(root / "test" / "class0" / f"c0_{i}.png", (255, 0, 0))
        _make_image(root / "test" / "class1" / f"c1_{i}.png", (0, 255, 0))


def test_eval_classification_report(tmp_path, monkeypatch):
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
        pytest.skip("torch/torchvision not installed")

    from rlrs.ml.eval_classification import eval_classification
    from rlrs.ml.train_classification import train_classification

    db_path = tmp_path / "rlrs.db"
    monkeypatch.setenv("RLRS_DB_URL", f"sqlite:///{db_path}")

    engine = get_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)

    dataset_root = tmp_path / "dataset"
    _create_dataset(dataset_root)

    with get_session() as session:
        version, skipped = ingest_dataset(
            session=session,
            name="demo",
            description="demo dataset",
            folder=dataset_root,
            version="v1",
        )

    assert skipped == 0

    train_output = tmp_path / "train_out"
    train_config = TrainConfig(
        task="classification",
        seed=123,
        dataset={"type": "registry", "dataset_version_id": version.id},
        train={"epochs": 1, "batch_size": 2, "lr": 1e-3, "num_workers": 0},
        model={"name": "resnet18"},
        tracking={"enabled": False},
        output_dir=str(train_output),
    )

    train_summary = train_classification(train_config)

    eval_output = tmp_path / "eval_out"
    eval_config = EvalConfig(
        task="classification",
        dataset={"type": "registry", "dataset_version_id": version.id},
        eval={"batch_size": 2, "num_workers": 0},
        model={"name": "resnet18"},
        tracking={"enabled": False},
        checkpoint_path=train_summary["checkpoint_path"],
        output_dir=str(eval_output),
    )

    summary = eval_classification(eval_config)

    report_path = Path(summary["report_path"])
    assert report_path.exists()
    content = report_path.read_text()
    assert "Confusion Matrix" in content
    assert "Per-Class Metrics" in content
    assert "Precision-Recall Curve" in content
