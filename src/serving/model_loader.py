"""Load the approved crop recommendation model."""

import os
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.utils.config import pipeline_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def load_production_model():

    # Mode 1: Packaged model for Docker deployment
    bundle_path = os.getenv("MODEL_BUNDLE_PATH")

    if bundle_path:

        bundle = Path(bundle_path)

        metadata = json.loads(
            (bundle / "metadata.json").read_text(
                encoding="utf-8"
            )
        )

        model = mlflow.sklearn.load_model(
            str(bundle / "model")
        )

        log.info(
            "Loaded packaged model %s version %s",
            metadata["model_name"],
            metadata["model_version"],
        )

        return model, metadata

    # Mode 2: Local MLflow registry
    cfg = pipeline_config()["mlflow"]

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        cfg["tracking_uri"],
    )

    mlflow.set_tracking_uri(tracking_uri)

    model_name = cfg["registered_model_name"]

    client = MlflowClient()

    version = client.get_model_version_by_alias(
        model_name,
        "production",
    )

    model_uri = (
        f"models:/{model_name}/{version.version}"
    )

    model = mlflow.sklearn.load_model(model_uri)

    metadata = {
        "model_name": model_name,
        "model_version": str(version.version),
        "alias": "production",
        "run_id": version.run_id,
        "model_type": version.tags.get("model_type"),
    }

    log.info(
        "Loaded production model %s version %s",
        model_name,
        version.version,
    )

    return model, metadata