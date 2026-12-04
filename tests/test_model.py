"""Model tests: output shape, valid labels, metric threshold, regression, gates."""
import numpy as np
import pytest
from src.data.validation import KNOWN_CROPS
from src.features.preprocessing import MODEL_FEATURES, engineer_features, make_splits
from src.models.evaluate import (check_quality_gates, compare_with_production, compute_metrics,
                                 top_k_accuracy)
from src.models.tune import build_pipeline

GATES = {"min_macro_f1": 0.95, "min_per_class_f1": 0.85, "max_regression_drop": 0.02}


@pytest.fixture(scope="module")
def trained(raw_df):
    df = engineer_features(raw_df)
    s = make_splits(raw_df)
    m = build_pipeline("logistic_regression", base={"max_iter": 1000}).fit(
        df[s == "train"][MODEL_FEATURES], df[s == "train"]["label"])
    te = df[s == "test"]
    return m, te


def test_output_shape_and_valid_labels(trained):
    m, te = trained
    pred = m.predict(te[MODEL_FEATURES])
    assert pred.shape == (len(te),) and set(pred) <= set(KNOWN_CROPS)
    proba = m.predict_proba(te[MODEL_FEATURES])
    assert proba.shape == (len(te), 22) and np.allclose(proba.sum(axis=1), 1)


def test_minimum_performance_threshold(trained):
    m, te = trained
    met = compute_metrics(te["label"], m.predict(te[MODEL_FEATURES]))
    assert check_quality_gates(met, GATES).passed, met["macro_f1"]


def test_top3_at_least_top1(trained):
    m, te = trained
    t3 = top_k_accuracy(m.predict_proba(te[MODEL_FEATURES]), m.classes_, te["label"].values)
    assert t3 >= compute_metrics(te["label"], m.predict(te[MODEL_FEATURES]))["accuracy"]


def test_quality_gate_blocks_bad_model():
    bad = {"macro_f1": 0.80, "min_class_f1": 0.5, "worst_class": "jute"}
    g = check_quality_gates(bad, GATES)
    assert not g.passed and len(g.reasons) == 2


def test_regression_gate():
    prod = {"macro_f1": 0.99}
    assert not compare_with_production({"macro_f1": 0.95}, prod, GATES).passed
    assert compare_with_production({"macro_f1": 0.985}, prod, GATES).passed
    assert compare_with_production({"macro_f1": 0.5}, None, GATES).passed  # first deployment


def test_min_improvement_rule():
    prod = {"macro_f1": 0.97}
    strict_gates = {**GATES, "min_improvement": 0.01}
    assert not compare_with_production({"macro_f1": 0.97}, prod, strict_gates).passed
    assert compare_with_production({"macro_f1": 0.985}, prod, strict_gates).passed
