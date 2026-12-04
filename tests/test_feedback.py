"""Tests for feedback-based model performance evaluation and feedback merging."""
import copy
import pytest
from scripts.make_synthetic_data import generate


@pytest.fixture()
def env(tmp_path, monkeypatch, cfg):
    raw = tmp_path / "raw.csv"
    generate(n_per_class=60, seed=7).to_csv(raw, index=False)
    c = copy.deepcopy(cfg)
    c["data"]["raw_path"] = str(raw)
    c["data"]["processed_dir"] = str(tmp_path / "processed")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)
    return c


def test_evaluate_feedback_and_detect_degradation(env):
    from src.features import preprocessing
    from src.models import registry, train
    from src.monitoring.feedback import evaluate_feedback, merge_feedback_with_raw

    preprocessing.run(env)
    s = train.run(models=["logistic_regression"], cfg=env)
    assert s["gate_passed"]
    assert registry.promote(processed_dir=env["data"]["processed_dir"])["promoted"]

    # Healthy feedback matching production distribution -> gate passes
    fb_ok = env_fb_path = "feedback_ok.parquet"
    generate(n_per_class=20, seed=99).to_parquet(fb_ok, index=False)
    res_ok = evaluate_feedback(fb_ok, cfg=env, out_path="reports/fb_ok.json")
    assert res_ok["gate_passed"] and not res_ok["performance_degraded"]
    assert res_ok["model_version"] == "1"

    # Degraded feedback (labels shifted/corrupted) -> performance_degraded=True
    bad_df = generate(n_per_class=20, seed=101)
    bad_df["label"] = "rice"
    fb_bad = "feedback_bad.csv"
    bad_df.to_csv(fb_bad, index=False)
    res_bad = evaluate_feedback(fb_bad, cfg=env, out_path="reports/fb_bad.json")
    assert not res_bad["gate_passed"] and res_bad["performance_degraded"]

    # Merge validated healthy feedback into raw CSV (deduplicated)
    merge_res = merge_feedback_with_raw(env["data"]["raw_path"], fb_ok, cfg=env)
    assert merge_res["merged_rows"] > merge_res["raw_rows"]


def test_evaluate_feedback_rejects_invalid_schema(env):
    from src.monitoring.feedback import evaluate_feedback

    bad_df = generate(n_per_class=5, seed=5)
    bad_df.loc[0, "ph"] = 99.0
    bad_fb = "invalid_fb.csv"
    bad_df.to_csv(bad_fb, index=False)
    with pytest.raises(ValueError, match="Feedback validation failed"):
        evaluate_feedback(bad_fb, cfg=env, log_to_mlflow=False)


def test_evaluate_feedback_skips_when_insufficient_samples(env):
    from src.monitoring.feedback import evaluate_feedback

    tiny_df = generate(n_per_class=1, seed=11).head(10)
    tiny_fb = "tiny_fb.csv"
    tiny_df.to_csv(tiny_fb, index=False)
    res = evaluate_feedback(tiny_fb, cfg=env, out_path="reports/tiny_fb.json", log_to_mlflow=False)
    assert res["evaluated"] is False
    assert res["insufficient_data"] is True
    assert res["performance_degraded"] is False
    assert res["n_samples"] == 10
    assert res["min_samples_required"] == 50
