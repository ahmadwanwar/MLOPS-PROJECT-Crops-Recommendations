
"""Flask REST API for crop recommendation."""

import os

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from src.features.preprocessing import (
    BASE_FEATURES,
    MODEL_FEATURES,
    engineer_features,
)

from src.serving.model_loader import load_production_model

from src.serving.validation import (
    InputValidationError,
    validate_prediction_input,
    validate_feedback_input,
)

from src.serving.feast_loader import (
    load_online_features,
    FieldNotFoundError,
    IncompleteFeaturesError,
    FeatureStoreUnavailableError,
)

from src.serving.feedback import save_feedback
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def create_app(model=None, metadata=None):

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    if model is None:
        model, metadata = load_production_model()

    metadata = metadata or {}

    @app.errorhandler(InputValidationError)
    def handle_validation_error(error):
        return jsonify({
            "status": "error",
            "message": str(error),
        }), 400

    @app.errorhandler(FieldNotFoundError)
    def handle_unknown_field(error):
        return jsonify({
            "status": "error",
            "message": str(error),
        }), 404

    @app.errorhandler(IncompleteFeaturesError)
    def handle_incomplete_features(error):
        return jsonify({
            "status": "error",
            "message": str(error),
        }), 422

    @app.errorhandler(FeatureStoreUnavailableError)
    def handle_feature_store_error(error):
        return jsonify({
            "status": "error",
            "message": str(error),
        }), 503

    @app.errorhandler(413)
    def handle_large_request(error):
        return jsonify({
            "status": "error",
            "message": "Request body is too large.",
        }), 413

    @app.get("/health")
    def health():
        return jsonify({
            "status": "healthy",
            "model_loaded": True,
            "model_version": metadata.get("model_version"),
        }), 200

    @app.get("/model-info")
    def model_info():
        return jsonify({
            **metadata,
            "number_of_classes": len(model.classes_),
            "model_features": MODEL_FEATURES,
            "supported_input_modes": [
                "manual",
                "feast",
            ],
        }), 200

    @app.post("/predict")
    def predict():

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            raise InputValidationError(
                "Request body must be a JSON object."
            )

        field_id = None

        # Mode 1: Feast online feature retrieval
        if "field_id" in payload:

            if any(
                feature in payload
                for feature in MODEL_FEATURES
            ):
                raise InputValidationError(
                    "Provide field_id or manual features, not both."
                )

            field_id = payload["field_id"]

            if (
                not isinstance(field_id, str)
                or not field_id.strip()
                or len(field_id) > 128
            ):
                raise InputValidationError(
                    "field_id must be a valid non-empty string."
                )

            field_id = field_id.strip()

            features = load_online_features(field_id)

            # Stored raw features must obey the same
            # validation rules as manual input.
            try:
                validate_prediction_input(features)
            except InputValidationError as error:
                raise IncompleteFeaturesError(
                    "Stored field features failed validation."
                ) from error

            frame = pd.DataFrame([features])
            feature_source = "feast"

        # Mode 2: Manual input
        else:

            cleaned = validate_prediction_input(payload)

            frame = pd.DataFrame([cleaned])
            frame = engineer_features(frame)

            feature_source = "manual"

        try:

            frame = frame[MODEL_FEATURES].astype("float64")

            probabilities = model.predict_proba(frame)[0]

            top_indices = np.argsort(
                probabilities
            )[::-1][:3]

            recommendations = [
                {
                    "crop": str(model.classes_[index]),
                    "probability": round(
                        float(probabilities[index]), 6
                    ),
                }
                for index in top_indices
            ]

            confidence = float(
                probabilities[top_indices[0]]
            )

            response = {
                "status": "success",
                "model_version": metadata.get("model_version"),
                "feature_source": feature_source,
                "recommended_crop": recommendations[0]["crop"],
                "recommendations": recommendations,
                "low_confidence": confidence < 0.60,
                "advisory": (
                    "Recommendations are advisory and "
                    "should be verified with local "
                    "agricultural expertise."
                ),
            }

            if field_id is not None:
                response["field_id"] = field_id

            log.info(
                "Prediction successful; model_version=%s; source=%s",
                metadata.get("model_version"),
                feature_source,
            )

            return jsonify(response), 200

        except Exception as error:

            log.error(
                "Prediction failed: %s",
                type(error).__name__,
            )

            return jsonify({
                "status": "error",
                "message": "Prediction failed.",
            }), 500

    @app.post("/feedback")
    def feedback():

        payload = request.get_json(silent=True)
        record = validate_feedback_input(payload)

        try:

            feedback_id = save_feedback(record)

            log.info("Feedback record stored successfully")

            return jsonify({
                "status": "success",
                "message": "Feedback recorded.",
                "feedback_id": feedback_id,
            }), 201

        except Exception as error:

            log.error(
                "Feedback storage failed: %s",
                type(error).__name__,
            )

            return jsonify({
                "status": "error",
                "message": "Feedback storage failed.",
            }), 500

    return app


if __name__ == "__main__":

    application = create_app()

    application.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=False,
    )
