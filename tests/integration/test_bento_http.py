
"""Live HTTP integration tests for Flask and BentoML."""

import os

import pytest
import requests


FLASK_URL = os.getenv(
    "FLASK_TEST_URL",
    "http://127.0.0.1:5003",
)

BENTO_URL = os.getenv(
    "BENTO_TEST_URL",
    "http://127.0.0.1:3000",
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_SERVING_INTEGRATION") != "1",
    reason="Live serving integration tests are not enabled.",
)


VALID_INPUT = {
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 25,
    "humidity": 80,
    "ph": 6.5,
    "rainfall": 200,
}


def predict_bento(features):

    return requests.post(
        f"{BENTO_URL}/predict",
        json={"features": features},
        timeout=30,
    )


def predict_flask(features):

    return requests.post(
        f"{FLASK_URL}/predict",
        json=features,
        timeout=30,
    )


def test_bento_health():

    response = requests.get(
        f"{BENTO_URL}/healthz",
        timeout=15,
    )

    assert response.status_code == 200


def test_bento_readiness():

    response = requests.get(
        f"{BENTO_URL}/readyz",
        timeout=15,
    )

    assert response.status_code == 200


def test_bento_model_information():

    response = requests.post(
        f"{BENTO_URL}/model_info",
        json={},
        timeout=30,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "crop-recommender"
    assert data["number_of_classes"] == 22
    assert len(data["raw_features"]) == 7
    assert len(data["model_features"]) == 10
    assert data["model_version"] == "1"


def test_bento_valid_prediction():

    response = predict_bento(VALID_INPUT)

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["recommended_crop"] == "jute"
    assert data["serving_framework"] == "bentoml"
    assert data["feature_source"] == "manual"
    assert len(data["recommendations"]) == 3


def test_probability_order():

    response = predict_bento(VALID_INPUT)

    assert response.status_code == 200

    probabilities = [
        item["probability"]
        for item in response.json()["recommendations"]
    ]

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )

    assert all(
        0 <= probability <= 1
        for probability in probabilities
    )


@pytest.mark.parametrize(
    "feature",
    list(VALID_INPUT),
)
def test_missing_feature(feature):

    data = VALID_INPUT.copy()
    del data[feature]

    response = predict_bento(data)

    assert response.status_code == 400


@pytest.mark.parametrize(
    "feature,value",
    [
        ("N", -1),
        ("P", 200),
        ("K", 300),
        ("temperature", 100),
        ("humidity", 150),
        ("ph", 20),
        ("rainfall", 500),
    ],
)
def test_out_of_range_feature(feature, value):

    data = VALID_INPUT.copy()
    data[feature] = value

    response = predict_bento(data)

    assert response.status_code == 400


@pytest.mark.parametrize(
    "value",
    ["invalid", None, True, [], {}],
)
def test_invalid_numeric_type(value):

    data = VALID_INPUT.copy()
    data["N"] = value

    response = predict_bento(data)

    assert response.status_code == 400


CONSISTENCY_SAMPLES = [
    VALID_INPUT,
    {
        "N": 25,
        "P": 22,
        "K": 12,
        "temperature": 19.3615,
        "humidity": 89.0523,
        "ph": 7.346,
        "rainfall": 94.9286,
    },
    {
        "N": 100,
        "P": 50,
        "K": 40,
        "temperature": 27,
        "humidity": 75,
        "ph": 6.2,
        "rainfall": 180,
    },
    {
        "N": 20,
        "P": 30,
        "K": 25,
        "temperature": 30,
        "humidity": 55,
        "ph": 7,
        "rainfall": 70,
    },
    {
        "N": 60,
        "P": 65,
        "K": 45,
        "temperature": 22,
        "humidity": 65,
        "ph": 6.8,
        "rainfall": 120,
    },
]


@pytest.mark.parametrize(
    "features",
    CONSISTENCY_SAMPLES,
)
def test_flask_bento_consistency(features):

    flask_response = predict_flask(features)
    bento_response = predict_bento(features)

    assert flask_response.status_code == 200
    assert bento_response.status_code == 200

    flask_data = flask_response.json()
    bento_data = bento_response.json()

    assert (
        flask_data["recommended_crop"]
        == bento_data["recommended_crop"]
    )

    assert (
        flask_data["model_version"]
        == bento_data["model_version"]
    )

    assert (
        flask_data["low_confidence"]
        == bento_data["low_confidence"]
    )

    flask_top = flask_data["recommendations"]
    bento_top = bento_data["recommendations"]

    assert len(flask_top) == len(bento_top) == 3

    for flask_item, bento_item in zip(
        flask_top,
        bento_top,
    ):

        assert (
            flask_item["crop"]
            == bento_item["crop"]
        )

        assert flask_item["probability"] == pytest.approx(
            bento_item["probability"],
            abs=1e-6,
            rel=0,
        )
