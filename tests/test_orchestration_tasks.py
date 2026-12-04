"""Orchestration task logic (what Airflow calls) - runs without Airflow installed."""
import copy
import pytest
from scripts.make_synthetic_data import generate


@pytest.fixture()
def env(tmp_path, monkeypatch, cfg):
    raw = tmp_path / "raw.csv"
    generate(n_per_class=60, seed=5).to_csv(raw, index=False)
    c = copy.deepcopy(cfg)
    c["data"]["raw_path"] = str(raw)
    c["data"]["processed_dir"] = str(tmp_path / "processed")
    monkeypatch.setattr("src.pipeline.tasks.pipeline_config", lambda: c)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.delenv("CROP_S3_BUCKET", raising=False)
    monkeypatch.chdir(tmp_path)
    return c


def test_fetch_uses_local_file_when_no_bucket(env):
    from src.pipeline import tasks
    assert tasks.fetch_data() == env["data"]["raw_path"]


def test_fetch_missing_file_fails(env, tmp_path):
    from src.pipeline import tasks
    env["data"]["raw_path"] = str(tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError):
        tasks.fetch_data()


def test_validation_failure_stops_pipeline(env, tmp_path):
    import pandas as pd
    from src.pipeline import tasks
    df = pd.read_csv(env["data"]["raw_path"]); df.loc[0, "ph"] = 99
    df.to_csv(env["data"]["raw_path"], index=False)
    with pytest.raises(ValueError, match="validation failed"):
        tasks.validate_data()


def test_validation_success(env):
    from src.pipeline import tasks
    assert tasks.validate_data()["n_failures"] == 0


def test_drift_check_branching_inputs(env):
    from src.features import preprocessing
    from src.pipeline import tasks
    preprocessing.run(env)
    assert not tasks.check_drift()["drift_detected"]
    assert tasks.check_drift(simulate="drought")["drift_detected"]


def test_manual_approval_gate_does_not_promote(env):
    from src.pipeline import tasks
    out = tasks.promote_candidate(auto=False)
    assert out["promoted"] is False and "manual approval" in out["reasons"][0]


def test_evaluate_feedback_skips_when_missing(env):
    from src.pipeline import tasks
    out = tasks.evaluate_feedback("missing_feedback.parquet")
    assert out["evaluated"] is False and out["performance_degraded"] is False
