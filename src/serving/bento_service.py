
"""BentoML inference service for crop recommendation."""

import os
from typing import Any

import bentoml
import bentoml.sklearn
import numpy as np
import pandas as pd

from bentoml.models import BentoModel
from bentoml.exceptions import InvalidArgument

from src.features.preprocessing import (
    BASE_FEATURES,
    MODEL_FEATURES,
    engineer_features,
)

from src.serving.validation import (
    InputValidationError,
    validate_prediction_input,
)

from src.utils.logging_setup import get_logger


log = get_logger(__name__)

MODEL_TAG = os.getenv(
    "BENTO_MODEL_TAG",
    "crop_recommender:vnfuhhhqbkpwwadi",
)


@bentoml.service(
    name="crop_recommendation_service",
    workers=1,
    resources={"cpu": "1"},
    traffic={"timeout": 60},
)
class CropRecommendationService:

    model_ref = BentoModel(MODEL_TAG)

    def __init__(self):

        self.model = bentoml.sklearn.load_model(
            self.model_ref
        )

        self.metadata = dict(
            self.model_ref.info.metadata
        )

        self.model_version = str(
            self.metadata["mlflow_model_version"]
        )

        log.info(
            "BentoML model loaded; version=%s",
            self.model_version,
        )

    @bentoml.api
    def predict(
        self,
        features: dict[str, Any],
    ) -> dict:

        try:

            cleaned = validate_prediction_input(
                features
            )

        except InputValidationError as error:

            raise InvalidArgument(
                str(error)
            ) from error

        frame = pd.DataFrame([cleaned])

        frame = engineer_features(frame)

        frame = frame[MODEL_FEATURES].astype(
            "float64"
        )

        probabilities = self.model.predict_proba(
            frame
        )[0]

        top_indices = np.argsort(
            probabilities
        )[::-1][:3]

        recommendations = [
            {
                "crop": str(
                    self.model.classes_[index]
                ),
                "probability": round(
                    float(probabilities[index]),
                    6,
                ),
            }
            for index in top_indices
        ]

        confidence = float(
            probabilities[top_indices[0]]
        )

        log.info(
            "BentoML prediction successful; version=%s",
            self.model_version,
        )

        return {
            "status": "success",
            "serving_framework": "bentoml",
            "feature_source": "manual",
            "model_version": self.model_version,
            "recommended_crop": recommendations[0]["crop"],
            "recommendations": recommendations,
            "low_confidence": confidence < 0.60,
            "advisory": (
                "Recommendations are advisory and "
                "should be verified with local "
                "agricultural expertise."
            ),
        }

    @bentoml.api
    def model_info(self) -> dict:

        return {
            "status": "success",
            "serving_framework": "bentoml",
            "bento_model_tag": str(
                self.model_ref.tag
            ),
            "model_name": self.metadata.get(
                "mlflow_model_name"
            ),
            "model_version": self.model_version,
            "mlflow_run_id": self.metadata.get(
                "mlflow_run_id"
            ),
            "model_type": self.model_ref.info.labels.get(
                "model_type"
            ),
            "number_of_classes": len(
                self.model.classes_
            ),
            "raw_features": list(BASE_FEATURES),
            "model_features": list(MODEL_FEATURES),
            "supported_input_modes": ["manual"],
        }
