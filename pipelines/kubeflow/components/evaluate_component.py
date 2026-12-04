"""KFP Step C: evaluate on the untouched test split against threshold criteria; log to MLflow.
Output `gate_passed` drives conditional execution of the registration step."""
from typing import NamedTuple
from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output
from pipelines.kubeflow.components._base import BASE_IMAGE


@dsl.component(base_image=BASE_IMAGE)
def evaluate(model: Input[Model], dataset: Input[Dataset], metrics: Output[Metrics],
             mlflow_tracking_uri: str) -> NamedTuple("Out", gate_passed=str, model_uri=str):
    import copy, os
    import joblib
    from src.features.loader import load_training_frame
    from src.models.train import evaluate_selected
    from src.utils.config import pipeline_config

    if mlflow_tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri
    cfg = copy.deepcopy(pipeline_config())
    cfg["data"]["processed_dir"] = dataset.path
    blob = joblib.load(model.path)
    best = {**blob["best"], "model": blob["model"]}
    df = load_training_frame("parquet", dataset.path)
    s = evaluate_selected(best, blob["results"], df, cfg)
    for k, v in s["test_metrics"].items():
        if isinstance(v, float):
            metrics.log_metric(k, v)
    from collections import namedtuple
    Out = namedtuple("Out", ["gate_passed", "model_uri"])
    return Out("true" if s["gate_passed"] else "false", s["model_uri"])
