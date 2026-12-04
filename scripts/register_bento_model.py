
"""Import the approved MLflow model into BentoML."""

import json
from pathlib import Path

import bentoml
import bentoml.sklearn
import mlflow.sklearn


ROOT = Path(__file__).resolve().parents[1]

BUNDLE = ROOT / "deployment" / "model_bundle"

metadata = json.loads(
    (BUNDLE / "metadata.json").read_text(
        encoding="utf-8"
    )
)

model = mlflow.sklearn.load_model(
    str(BUNDLE / "model")
)

print("MLFLOW MODEL LOADED")

saved_model = bentoml.sklearn.save_model(
    "crop_recommender",
    model,
    signatures={
        "predict": {
            "batchable": False
        },
        "predict_proba": {
            "batchable": False
        },
    },
    labels={
        "framework": "scikit-learn",
        "model_type": "random_forest",
        "source": "mlflow",
    },
    metadata={
        "mlflow_model_name": "crop-recommender",
        "mlflow_model_version": str(
            metadata["model_version"]
        ),
        "mlflow_run_id": str(
            metadata["run_id"]
        ),
        "number_of_features": 10,
        "number_of_classes": len(model.classes_),
    },
)

print("\nBENTOML MODEL REGISTRATION PASSED")
print("Model tag:", saved_model.tag)
print("Model path:", saved_model.path)
print("Number of classes:", len(model.classes_))
