
"""Retrieve online features for crop recommendation."""

import math
import os
from pathlib import Path

from src.features.preprocessing import MODEL_FEATURES
from src.utils.config import ROOT
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


class FieldNotFoundError(Exception):
    """No features found for the requested field."""


class IncompleteFeaturesError(Exception):
    """Stored features are missing or invalid."""


class FeatureStoreUnavailableError(Exception):
    """Feast feature store could not be accessed."""


def load_online_features(field_id):
    """Retrieve and validate all ten model features."""

    repo_path = Path(
        os.getenv(
            "FEAST_REPO_PATH",
            str(ROOT / "feature_store" / "feature_repo"),
        )
    )

    try:
        from feast import FeatureStore

        store = FeatureStore(
            repo_path=str(repo_path)
        )

        result = store.get_online_features(
            features=[
                f"crop_features:{feature}"
                for feature in MODEL_FEATURES
            ],
            entity_rows=[{"field_id": field_id}],
        ).to_dict()

    except Exception as error:

        log.error(
            "Feature store retrieval failed: %s",
            type(error).__name__,
        )

        raise FeatureStoreUnavailableError(
            "Feature store is unavailable."
        ) from error

    values = {}

    for feature in MODEL_FEATURES:
        entries = result.get(feature)
        values[feature] = entries[0] if entries else None

    if all(value is None for value in values.values()):

        raise FieldNotFoundError(
            "No features found for the requested field."
        )

    cleaned = {}

    for feature, value in values.items():

        if value is None:
            raise IncompleteFeaturesError(
                "Stored field features are incomplete."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise IncompleteFeaturesError(
                "Stored field features are invalid."
            )

        if not math.isfinite(numeric_value):
            raise IncompleteFeaturesError(
                "Stored field features are invalid."
            )

        cleaned[feature] = numeric_value

    log.info("Online feature retrieval successful")

    return cleaned
