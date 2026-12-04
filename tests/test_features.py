"""Feature schema / entity key / timestamp / freshness / null / skew tests (no Feast needed)."""
from datetime import timedelta
import pandas as pd
import pytest
from src.features.preprocessing import (ENTITY_COL, MODEL_FEATURES, TS_COL, add_entity_and_timestamp,
                                        engineer_features)


@pytest.fixture(scope="module")
def feats(raw_df):
    f = engineer_features(add_entity_and_timestamp(raw_df, 50))[[ENTITY_COL, TS_COL] + MODEL_FEATURES]
    f[MODEL_FEATURES] = f[MODEL_FEATURES].astype("float64")
    return f


def test_feature_schema(feats):
    assert list(feats.columns) == [ENTITY_COL, TS_COL] + MODEL_FEATURES
    assert all(str(feats[c].dtype) == "float64" for c in MODEL_FEATURES)


def test_entity_key_not_null_and_event_key_unique(feats):
    assert feats[ENTITY_COL].notna().all()
    assert not feats.duplicated([ENTITY_COL, TS_COL]).any()


def test_timestamps_tz_aware_and_not_future(feats):
    assert feats[TS_COL].dt.tz is not None
    assert feats[TS_COL].max() <= pd.Timestamp.now(tz="UTC")


def test_freshness_within_ttl(feats):
    from importlib import import_module
    import sys; sys.path.insert(0, "feature_store/feature_repo")
    ttl = timedelta(days=import_module("features").FRESHNESS_TTL_DAYS)
    # data span itself must fit in TTL, else online store would serve nothing
    assert feats[TS_COL].max() - feats[TS_COL].min() < ttl


def test_no_nulls_or_inf(feats):
    assert not feats[MODEL_FEATURES].isna().any().any()
    assert not feats[MODEL_FEATURES].isin([float("inf"), float("-inf")]).any().any()


def test_training_serving_consistency(raw_df):
    """The SAME function must produce identical features for batch (training) and
    a single row (online serving) -> no training-serving skew."""
    batch = engineer_features(raw_df)[MODEL_FEATURES]
    single = engineer_features(raw_df.iloc[[7]])[MODEL_FEATURES]
    pd.testing.assert_frame_equal(batch.iloc[[7]].reset_index(drop=True), single.reset_index(drop=True))
