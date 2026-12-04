
"""Verify the complete Docker Compose serving stack."""

import time

import pandas as pd
import requests


FLASK = "http://127.0.0.1:8000"
MLFLOW = "http://127.0.0.1:5002"
BENTO = "http://127.0.0.1:3001"

FEATURES = {
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 25,
    "humidity": 80,
    "ph": 6.5,
    "rainfall": 200,
}

results = []


def check(name, function):

    try:
        detail = function()

        results.append({
            "test": name,
            "result": "PASS",
            "detail": str(detail),
        })

        print(f"PASS | {name} | {detail}")

    except Exception as error:

        results.append({
            "test": name,
            "result": "FAIL",
            "detail": str(error),
        })

        print(f"FAIL | {name} | {error}")


def wait_for_service(url):

    for _ in range(36):

        try:
            response = requests.get(url, timeout=5)

            if response.status_code == 200:
                return "HTTP 200"

        except requests.RequestException:
            pass

        time.sleep(5)

    raise RuntimeError(f"Service unavailable: {url}")


def get_json(url):

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    return response.json()


def post_json(url, payload):

    response = requests.post(
        url,
        json=payload,
        timeout=30,
    )

    response.raise_for_status()

    return response.json()


def test_flask_model_info():

    data = get_json(f"{FLASK}/model-info")

    assert data["model_version"] == "1"
    assert data["number_of_classes"] == 22
    assert "feast" in data["supported_input_modes"]

    return "Version 1, 22 classes, Feast supported"


def test_manual():

    data = post_json(f"{FLASK}/predict", FEATURES)

    assert data["recommended_crop"] == "jute"
    assert data["feature_source"] == "manual"

    return data["recommendations"][0]


def test_feast():

    data = post_json(
        f"{FLASK}/predict",
        {"field_id": "field_0001"},
    )

    assert data["recommended_crop"] == "orange"
    assert data["feature_source"] == "feast"

    return data["recommendations"][0]


def test_unknown_field():

    response = requests.post(
        f"{FLASK}/predict",
        json={"field_id": "nonexistent_field_9999"},
        timeout=30,
    )

    assert response.status_code == 404, response.text

    return "HTTP 404"


def test_bento():

    data = post_json(
        f"{BENTO}/predict",
        {"features": FEATURES},
    )

    assert data["recommended_crop"] == "jute"
    assert data["serving_framework"] == "bentoml"

    return data["recommendations"][0]


def test_consistency():

    flask = post_json(
        f"{FLASK}/predict",
        FEATURES,
    )

    bento = post_json(
        f"{BENTO}/predict",
        {"features": FEATURES},
    )

    assert flask["recommendations"] == bento["recommendations"]
    assert flask["model_version"] == bento["model_version"]
    assert flask["low_confidence"] == bento["low_confidence"]

    return "Identical top-three predictions"


def test_mlflow_registry():

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(MLFLOW)
    mlflow.set_registry_uri(MLFLOW)

    client = MlflowClient()

    model = client.get_model_version_by_alias(
        "crop-recommender",
        "production",
    )

    assert str(model.version) == "1"

    return f"Production model version {model.version}"


def test_invalid_input():

    invalid = FEATURES.copy()
    invalid["humidity"] = 150

    flask = requests.post(
        f"{FLASK}/predict",
        json=invalid,
        timeout=30,
    )

    bento = requests.post(
        f"{BENTO}/predict",
        json={"features": invalid},
        timeout=30,
    )

    assert flask.status_code == 400
    assert bento.status_code == 400

    return "Both APIs reject invalid input"


check("Flask health", lambda: wait_for_service(f"{FLASK}/health"))

check("MLflow health", lambda: wait_for_service(f"{MLFLOW}/health"))

check("BentoML readiness", lambda: wait_for_service(f"{BENTO}/readyz"))

check("Flask model information", test_flask_model_info)

check("Flask manual inference", test_manual)

check("Flask Feast inference", test_feast)

check("Feast unknown field handling", test_unknown_field)

check("BentoML inference", test_bento)

check("Flask-BentoML consistency", test_consistency)

check("MLflow production registry", test_mlflow_registry)

check("Input validation", test_invalid_input)


df = pd.DataFrame(results)

passed = int((df["result"] == "PASS").sum())

print("\n" + "=" * 60)
print(df.to_string(index=False))
print("=" * 60)
print(f"TOTAL: {passed}/{len(df)} PASSED")

df.to_csv(
    r"E:\MLOps\Project_Evidence\06_Docker\full_stack_verification.csv",
    index=False,
)

if passed != len(df):
    raise SystemExit(1)

print("COMPLETE SERVING STACK VERIFIED")
