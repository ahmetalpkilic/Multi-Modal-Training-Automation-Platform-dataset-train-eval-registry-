import builtins
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from rlrs.config import TrainConfig
from rlrs.datasets.ingest import ingest_dataset
from rlrs.db.models import Base
from rlrs.db.session import get_engine, get_session


def _make_image(path: Path, color: tuple[int, int, int]) -> None:
    image = Image.new("RGB", (16, 16), color=color)
    image.save(path)


def _create_dataset(root: Path) -> None:
    for split in ("train", "val"):
        for class_name in ("class0", "class1"):
            (root / split / class_name).mkdir(parents=True, exist_ok=True)

    for i in range(2):
        _make_image(root / "train" / "class0" / f"c0_{i}.png", (255, 0, 0))
        _make_image(root / "train" / "class1" / f"c1_{i}.png", (0, 255, 0))
        _make_image(root / "val" / "class0" / f"c0_{i}.png", (255, 0, 0))
        _make_image(root / "val" / "class1" / f"c1_{i}.png", (0, 255, 0))


def test_training_without_mlflow_import(tmp_path, monkeypatch):
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
        pytest.skip("torch/torchvision not installed")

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

    config = TrainConfig(
        task="classification",
        seed=123,
        dataset={"type": "registry", "dataset_version_id": version.id},
        train={"epochs": 1, "batch_size": 2, "lr": 1e-3, "num_workers": 0},
        model={"name": "resnet18"},
        tracking={"enabled": False},
        output_dir=str(tmp_path / "outputs"),
    )

    real_import = builtins.__import__

    def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("mlflow"):
            raise ImportError("mlflow disabled")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    summary = train_classification(config)

    assert Path(summary["checkpoint_path"]).exists()
    assert (Path(config.output_dir) / "run_summary.json").exists()
