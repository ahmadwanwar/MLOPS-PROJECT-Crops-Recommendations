"""Automated tests for the crop recommendation REST API."""

import numpy as np
import pandas as pd
import pytest

from src.features.preprocessing import MODEL_FEATURES
from src.serving.app import create_app
from src.serving.feedback import export_feedback


class MockCropModel:
    """Lightweight model for isolated API testing."""

    classes_ = np.array(["jute", "rice", "watermelon"])

    def predict_proba(self, frame):

        assert list(frame.columns) == MODEL_FEATURES

        return np.array([
            [0.85, 0.10, 0.05]
        ])


@pytest.fixture
def client(tmp_path, monkeypatch):

    monkeypatch.setenv(
        "FEEDBACK_DB_PATH",
        str(tmp_path / "feedback.db"),
    )

    model = MockCropModel()

    metadata = {
        "model_name": "crop-recommender",
        "model_version": "test-1",
        "alias": "production",
    }

    app = create_app(
        model=model,
        metadata=metadata,
    )

    app.config["TESTING"] = True

    return app.test_client()


@pytest.fixture
def valid_payload():

    return {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 25,
        "humidity": 80,
        "ph": 6.5,
        "rainfall": 200,
    }


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json["status"] == "healthy"
    assert response.json["model_loaded"] is True


def test_model_info(client):

    response = client.get("/model-info")

    assert response.status_code == 200
    assert response.json["model_version"] == "test-1"
    assert response.json["model_features"] == MODEL_FEATURES


def test_valid_prediction(client, valid_payload):

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 200
    assert response.json["status"] == "success"
    assert response.json["recommended_crop"] == "jute"


def test_top_three_predictions(client, valid_payload):

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    recommendations = response.json["recommendations"]

    assert len(recommendations) == 3

    probabilities = [
        item["probability"]
        for item in recommendations
    ]

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )

    assert all(
        0 <= probability <= 1
        for probability in probabilities
    )

    assert sum(probabilities) <= 1.000001


def test_prediction_model_version(client, valid_payload):

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.json["model_version"] == "test-1"


@pytest.mark.parametrize(
    "feature,value",
    [
        ("N", -1),
        ("P", 150),
        ("K", 210),
        ("temperature", 60),
        ("humidity", 150),
        ("ph", 15),
        ("rainfall", -10),
    ],
)
def test_out_of_range(client, valid_payload, feature, value):

    valid_payload[feature] = value

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 400
    assert response.json["status"] == "error"


@pytest.mark.parametrize(
    "feature",
    [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    ],
)
def test_missing_feature(client, valid_payload, feature):

    del valid_payload[feature]

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "value",
    ["abc", None, True, [], {}],
)
def test_invalid_feature_type(client, valid_payload, value):

    valid_payload["N"] = value

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 400


def test_malformed_json(client):

    response = client.post(
        "/predict",
        data="{invalid json",
        content_type="application/json",
    )

    assert response.status_code == 400


def test_empty_request(client):

    response = client.post(
        "/predict",
        json={},
    )

    assert response.status_code == 400


def test_invalid_json_structure(client):

    response = client.post(
        "/predict",
        json=[1, 2, 3],
    )

    assert response.status_code == 400


def test_large_request(client):

    response = client.post(
        "/predict",
        json={"payload": "x" * 20000},
    )

    assert response.status_code == 413


def test_valid_feedback(client, valid_payload):

    valid_payload["label"] = "jute"

    response = client.post(
        "/feedback",
        json=valid_payload,
    )

    assert response.status_code == 201
    assert response.json["status"] == "success"
    assert response.json["feedback_id"] == 1


def test_feedback_missing_label(client, valid_payload):

    response = client.post(
        "/feedback",
        json=valid_payload,
    )

    assert response.status_code == 400


def test_feedback_unknown_crop(client, valid_payload):

    valid_payload["label"] = "unknown_crop"

    response = client.post(
        "/feedback",
        json=valid_payload,
    )

    assert response.status_code == 400


def test_feedback_export(client, valid_payload, tmp_path):

    valid_payload["label"] = "jute"

    response = client.post(
        "/feedback",
        json=valid_payload,
    )

    assert response.status_code == 201

    output_path = tmp_path / "feedback.csv"

    count = export_feedback(output_path)

    assert count == 1
    assert output_path.exists()

    frame = pd.read_csv(output_path)

    assert len(frame) == 1
    assert frame.iloc[0]["label"] == "jute"


def test_low_confidence_warning(valid_payload):

    class LowConfidenceModel(MockCropModel):

        def predict_proba(self, frame):

            return np.array([
                [0.40, 0.35, 0.25]
            ])

    app = create_app(
        model=LowConfidenceModel(),
        metadata={"model_version": "test-2"},
    )

    response = app.test_client().post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 200
    assert response.json["low_confidence"] is True
