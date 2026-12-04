"""Integration: raw CSV -> validate -> preprocess -> train -> register -> promote -> rollback."""
import copy
import pytest
from scripts.make_synthetic_data import generate


@pytest.fixture()
def env(tmp_path, monkeypatch, cfg):
    raw = tmp_path / "raw.csv"
    generate(n_per_class=60, seed=3).to_csv(raw, index=False)
    c = copy.deepcopy(cfg)
    c["data"]["raw_path"] = str(raw)
    c["data"]["processed_dir"] = str(tmp_path / "processed")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)
    return c


def test_full_pipeline_register_promote_rollback(env, monkeypatch):
    from src.features import preprocessing
    from src.models import registry, train
    preprocessing.run(env)
    s1 = train.run(models=["logistic_regression"], cfg=env)
    assert s1["gate_passed"] and s1["registered_version"] == 1
    assert registry.promote(processed_dir=env["data"]["processed_dir"])["promoted"] and registry.status()["production"] == "1"

    s2 = train.run(models=["knn"], cfg=env)           # second candidate
    d = registry.promote(processed_dir=env["data"]["processed_dir"])
    assert d["candidate"] == "2" and d["production_before"] == "1"
    if d["promoted"]:
        assert registry.rollback()["production"] == "1"
        assert registry.status()["production"] == "1"


def test_failing_gate_blocks_registration(env, monkeypatch):
    from src.features import preprocessing
    from src.models import train
    env["quality_gates"]["min_macro_f1"] = 1.01      # impossible -> must fail
    preprocessing.run(env)
    s = train.run(models=["logistic_regression"], cfg=env)
    assert not s["gate_passed"] and s["registered_version"] is None
