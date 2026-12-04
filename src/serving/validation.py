
"""Validate incoming API requests using shared configuration."""

import math

from src.utils.config import pipeline_config
from src.data.validation import KNOWN_CROPS

DATA_CONFIG = pipeline_config()["data"]


class InputValidationError(ValueError):
    """Raised when an API request contains invalid input."""


def validate_prediction_input(payload):
    """Validate and normalize the seven raw input features."""

    if not isinstance(payload, dict):
        raise InputValidationError(
            "Request body must be a JSON object."
        )

    features = DATA_CONFIG["features"]
    ranges = DATA_CONFIG["ranges"]

    cleaned = {}

    for feature in features:

        if feature not in payload:
            raise InputValidationError(
                f"Missing required feature: {feature}"
            )

        value = payload[feature]

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise InputValidationError(
                f"{feature} must be numeric."
            )

        minimum, maximum = ranges[feature]

        if not minimum <= value <= maximum:
            raise InputValidationError(
                f"{feature} must be between "
                f"{minimum} and {maximum}."
            )

        if not math.isfinite(value):
            raise InputValidationError(
                f"{feature} must be finite."
            )

        cleaned[feature] = float(value)

    return cleaned


def validate_feedback_input(payload):
    """Validate feedback features and the supplied crop label."""

    cleaned = validate_prediction_input(payload)

    label = payload.get("label")

    if not isinstance(label, str):
        raise InputValidationError(
            "A crop label is required."
        )

    label = label.strip().lower()

    if label not in KNOWN_CROPS:
        raise InputValidationError(
            "Unknown crop label."
        )

    cleaned["label"] = label

    return cleaned
