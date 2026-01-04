"""Configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class DatasetConfig(BaseModel):
    type: str = "registry"
    dataset_version_id: str | None = None
    num_frames: int = 8
    frame_stride: int = 1


class TrainHyperparams(BaseModel):
    epochs: int = 1
    batch_size: int = 32
    lr: float = 1e-3
    num_workers: int = 0


class ModelConfig(BaseModel):
    name: str = "resnet18"


class TrackingConfig(BaseModel):
    enabled: bool = True


class EvalParams(BaseModel):
    batch_size: int = 32
    num_workers: int = 0


class TrainConfig(BaseModel):
    task: str = "classification"
    seed: int = 42
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    train: TrainHyperparams = Field(default_factory=TrainHyperparams)
    model: ModelConfig = Field(default_factory=ModelConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    output_dir: str = "outputs"


class EvalConfig(BaseModel):
    task: str = "classification"
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    eval: EvalParams = Field(default_factory=EvalParams)
    model: ModelConfig = Field(default_factory=ModelConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    checkpoint_path: str
    output_dir: str = "outputs"


def load_config(path: str | Path, model: type[T]) -> T:
    """Load YAML config from disk and validate with the provided model."""
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a YAML mapping at the top level.")
    return model.model_validate(data)
