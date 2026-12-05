"""The Airflow -> Kubeflow hand-off must pass the shared MLflow URI to the pipeline pods."""
import sys
import types

from src.pipeline import tasks


def test_arguments_from_env(monkeypatch):
    monkeypatch.setenv("KFP_MLFLOW_URI", "http://mlflow.kubeflow.svc.cluster.local:5000")
    monkeypatch.setenv("KFP_MODELS", "random_forest")
    monkeypatch.delenv("KFP_RAW_S3_URI", raising=False)
    assert tasks.kfp_arguments() == {
        "mlflow_tracking_uri": "http://mlflow.kubeflow.svc.cluster.local:5000",
        "models": "random_forest"}


def test_defaults_are_safe(monkeypatch):
    for k in ("KFP_MLFLOW_URI", "KFP_MODELS", "KFP_RAW_S3_URI"):
        monkeypatch.delenv(k, raising=False)
    assert tasks.kfp_arguments() == {"mlflow_tracking_uri": ""}


def test_run_ml_pipeline_submits_arguments(monkeypatch):
    seen = {}

    class FakeClient:
        def __init__(self, host): seen["host"] = host
        def create_run_from_pipeline_package(self, path, arguments, run_name):
            seen["arguments"] = arguments
            return types.SimpleNamespace(run_id="r1")
        def wait_for_run_completion(self, run_id, timeout):
            seen["timeout"] = timeout
            return types.SimpleNamespace(state="SUCCEEDED")

    monkeypatch.setitem(sys.modules, "kfp", types.SimpleNamespace(Client=FakeClient))
    monkeypatch.setenv("KFP_HOST", "http://localhost:8888")
    monkeypatch.setenv("KFP_MLFLOW_URI", "http://m:5000")
    out = tasks.run_ml_pipeline(mode="kubeflow")
    assert out["state"] == "SUCCEEDED"
    assert seen["arguments"]["mlflow_tracking_uri"] == "http://m:5000"
    assert seen["timeout"] == 7200
