import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from rlrs.db.models import Base, DatasetVersion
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


def _run(cmd: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, text=True, capture_output=True, env=env)


def test_cli_end_to_end(tmp_path, monkeypatch):
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
        pytest.skip("torch/torchvision not installed")

    db_path = tmp_path / "rlrs.db"
    engine = get_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)

    dataset_root = tmp_path / "dataset"
    _create_dataset(dataset_root)

    env = os.environ.copy()
    env["RLRS_DB_URL"] = f"sqlite:///{db_path}"

    result = _run(
        [
            "rlrs",
            "dataset",
            "add",
            "--name",
            "tiny",
            "--description",
            "tiny dataset",
            "--path",
            str(dataset_root),
            "--version",
            "v1",
        ],
        env=env,
    )

    dataset_version_id = None
    for line in result.stdout.splitlines():
        if line.startswith("Dataset version id:"):
            dataset_version_id = line.split(":", 1)[1].strip()
            break

    assert dataset_version_id

    train_output = tmp_path / "train_out"
    train_config = tmp_path / "train.yaml"
    train_config.write_text(
        "task: classification\n"
        "seed: 123\n"
        "dataset:\n"
        "  type: registry\n"
        f"  dataset_version_id: {dataset_version_id}\n"
        "train:\n"
        "  epochs: 1\n"
        "  batch_size: 2\n"
        "  lr: 0.001\n"
        "  num_workers: 0\n"
        "model:\n"
        "  name: resnet18\n"
        "tracking:\n"
        "  enabled: false\n"
        f"output_dir: {train_output}\n"
    )

    _run(["rlrs", "train", "--config", str(train_config)], env=env)

    summary = json.loads((train_output / "run_summary.json").read_text())
    checkpoint_path = Path(summary["checkpoint_path"])
    assert checkpoint_path.exists()

    eval_output = tmp_path / "eval_out"
    eval_config = tmp_path / "eval.yaml"
    eval_config.write_text(
        "task: classification\n"
        "dataset:\n"
        "  type: registry\n"
        f"  dataset_version_id: {dataset_version_id}\n"
        "eval:\n"
        "  batch_size: 2\n"
        "  num_workers: 0\n"
        "model:\n"
        "  name: resnet18\n"
        "tracking:\n"
        "  enabled: false\n"
        f"checkpoint_path: {checkpoint_path}\n"
        f"output_dir: {eval_output}\n"
    )

    _run(["rlrs", "eval", "--config", str(eval_config)], env=env)

    report_path = eval_output / "report.html"
    assert report_path.exists()

    with get_session(f"sqlite:///{db_path}") as session:
        stored = session.get(DatasetVersion, dataset_version_id)
        assert stored is not None
