
"""Automated tests for Feast-based crop recommendation."""

import importlib

import numpy as np
import pytest

from src.serving.app import create_app
from src.serving.feast_loader import (
    FieldNotFoundError,
    IncompleteFeaturesError,
    FeatureStoreUnavailableError,
)
from src.features.preprocessing import MODEL_FEATURES

serving_app = importlib.import_module("src.serving.app")


VALID_FEATURES = {
    "N": 25.0,
    "P": 22.0,
    "K": 12.0,
    "temperature": 19.3615,
    "humidity": 89.0523,
    "ph": 7.346,
    "rainfall": 94.9286,
    "npk_total": 59.0,
    "n_to_k_ratio": 1.9230769230769231,
    "temp_humidity_index": 17.2418610645,
}


class MockCropModel:

    classes_ = np.array([
        "orange",
        "pomegranate",
        "mothbeans",
    ])

    def predict_proba(self, frame):

        assert list(frame.columns) == list(MODEL_FEATURES)
        assert frame.shape == (1, 10)

        return np.array([[0.94, 0.04, 0.02]])


@pytest.fixture
def client():

    app = create_app(
        model=MockCropModel(),
        metadata={
            "model_name": "crop-recommender",
            "model_version": "1",
            "alias": "production",
        },
    )

    app.config["TESTING"] = True

    return app.test_client()


def test_valid_feast_prediction(client, monkeypatch):

    monkeypatch.setattr(
        serving_app,
        "load_online_features",
        lambda field_id: VALID_FEATURES.copy(),
    )

    response = client.post(
        "/predict",
        json={"field_id": "field_0001"},
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "success"
    assert data["feature_source"] == "feast"
    assert data["field_id"] == "field_0001"
    assert data["recommended_crop"] == "orange"
    assert data["model_version"] == "1"
    assert len(data["recommendations"]) == 3
    assert data["low_confidence"] is False


def test_unknown_field(client, monkeypatch):

    def unknown_field(field_id):
        raise FieldNotFoundError("Field not found.")

    monkeypatch.setattr(
        serving_app,
        "load_online_features",
        unknown_field,
    )

    response = client.post(
        "/predict",
        json={"field_id": "unknown_field"},
    )

    assert response.status_code == 404


def test_incomplete_features(client, monkeypatch):

    def incomplete(field_id):
        raise IncompleteFeaturesError(
            "Stored features are incomplete."
        )

    monkeypatch.setattr(
        serving_app,
        "load_online_features",
        incomplete,
    )

    response = client.post(
        "/predict",
        json={"field_id": "field_0001"},
    )

    assert response.status_code == 422


def test_feature_store_unavailable(client, monkeypatch):

    def unavailable(field_id):
        raise FeatureStoreUnavailableError(
            "Feature store is unavailable."
        )

    monkeypatch.setattr(
        serving_app,
        "load_online_features",
        unavailable,
    )

    response = client.post(
        "/predict",
        json={"field_id": "field_0001"},
    )

    assert response.status_code == 503


@pytest.mark.parametrize(
    "field_id",
    ["", "   ", 123, None, True, [], {}, "x" * 129],
)
def test_invalid_field_id(client, field_id):

    response = client.post(
        "/predict",
        json={"field_id": field_id},
    )

    assert response.status_code == 400


@pytest.mark.parametrize("feature", MODEL_FEATURES)
def test_mixed_input_modes(client, feature):

    response = client.post(
        "/predict",
        json={
            "field_id": "field_0001",
            feature: 25,
        },
    )

    assert response.status_code == 400


def test_invalid_stored_raw_features(client, monkeypatch):

    invalid = VALID_FEATURES.copy()
    invalid["humidity"] = 150.0

    monkeypatch.setattr(
        serving_app,
        "load_online_features",
        lambda field_id: invalid,
    )

    response = client.post(
        "/predict",
        json={"field_id": "field_0001"},
    )

    assert response.status_code == 422


def test_manual_prediction_without_feast(client, monkeypatch):

    def unavailable(field_id):
        raise FeatureStoreUnavailableError(
            "Feature store is unavailable."
        )

    monkeypatch.setattr(
        serving_app,
        "load_online_features",
        unavailable,
    )

    response = client.post(
        "/predict",
        json={
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 25,
            "humidity": 80,
            "ph": 6.5,
            "rainfall": 200,
        },
    )

    assert response.status_code == 200
    assert response.get_json()["feature_source"] == "manual"


def test_supported_input_modes(client):

    response = client.get("/model-info")

    assert response.status_code == 200

    modes = response.get_json()["supported_input_modes"]

    assert "manual" in modes
    assert "feast" in modes


def test_field_id_whitespace(client, monkeypatch):

    def retrieve(field_id):

        assert field_id == "field_0001"

        return VALID_FEATURES.copy()

    monkeypatch.setattr(
        serving_app,
        "load_online_features",
        retrieve,
    )

    response = client.post(
        "/predict",
        json={"field_id": " field_0001 "},
    )

    assert response.status_code == 200

    assert response.get_json()["field_id"] == "field_0001"
