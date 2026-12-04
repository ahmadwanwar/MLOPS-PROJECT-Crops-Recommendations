"""Unit tests for preprocessing / feature engineering."""
import pandas as pd
from src.features.preprocessing import (ENTITY_COL, MODEL_FEATURES, TS_COL, add_entity_and_timestamp,
                                        build_preprocessor, engineer_features, make_splits)


def test_engineered_values():
    df = pd.DataFrame({"N": [10], "P": [20], "K": [29], "temperature": [30.0], "humidity": [50.0],
                       "ph": [6.5], "rainfall": [100.0]})
    out = engineer_features(df).iloc[0]
    assert out.npk_total == 59 and out.n_to_k_ratio == 10 / 30 and out.temp_humidity_index == 15.0


def test_entity_key_and_timestamp_unique(raw_df):
    out = add_entity_and_timestamp(raw_df, n_fields=50)
    assert not out.duplicated([ENTITY_COL, TS_COL]).any()
    assert out[TS_COL].is_monotonic_increasing and out[TS_COL].dt.tz is not None


def test_splits_are_stratified_and_disjoint(raw_df):
    s = make_splits(raw_df)
    assert set(s) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        assert raw_df[s == split]["label"].nunique() == 22
    assert abs((s == "test").mean() - 0.15) < 0.02


def test_preprocessor_scales(raw_df):
    X = engineer_features(raw_df)[MODEL_FEATURES]
    Z = build_preprocessor().fit_transform(X)
    assert Z.shape == (len(X), len(MODEL_FEATURES))
    assert abs(Z.mean()) < 1e-6
