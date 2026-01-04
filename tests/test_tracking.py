from pathlib import Path

from rlrs.tracking.mlflow_client import log_metrics, start_run


def test_mlflow_tracking_smoke(tmp_path, monkeypatch):
    tracking_dir = Path(tmp_path) / "mlruns"
    tracking_uri = f"file:{tracking_dir}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("RLRS_TRACKING_ENABLED", "true")

    with start_run(run_name="test-run", tags={"env": "test"}):
        log_metrics({"accuracy": 0.9}, step=1)

    assert tracking_dir.exists()
