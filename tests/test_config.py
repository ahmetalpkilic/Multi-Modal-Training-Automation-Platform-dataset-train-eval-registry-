from rlrs.config import TrainConfig, load_config


def test_yaml_config_parsing(tmp_path):
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "task: classification\ndataset:\n  type: registry\n  dataset_version_id: v1\n"
    )

    config = load_config(config_path, TrainConfig)

    assert config.dataset.dataset_version_id == "v1"
