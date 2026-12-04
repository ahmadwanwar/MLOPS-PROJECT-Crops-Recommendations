"""KFP Step D: register the model that passed the gate; alias 'staging' (candidate).
Promotion to 'production' is a separate, compared decision made by Airflow (registry.promote)."""
from kfp import dsl
from pipelines.kubeflow.components._base import BASE_IMAGE


@dsl.component(base_image=BASE_IMAGE)
def register(model_uri: str, mlflow_tracking_uri: str) -> str:
    import os
    from src.models.train import register_selected
    if mlflow_tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri
    return str(register_selected(model_uri))
