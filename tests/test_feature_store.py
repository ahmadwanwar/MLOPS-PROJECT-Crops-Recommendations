"""Feast offline/online retrieval tests on an isolated temp copy of the repo."""
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import pytest

pytest.importorskip("feast")
from feast import FeatureStore  # noqa: E402
from src.features.preprocessing import (ENTITY_COL, MODEL_FEATURES, TS_COL, add_entity_and_timestamp,
                                        engineer_features)  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def store(tmp_path_factory, raw_df):
    tmp = tmp_path_factory.mktemp("feast")
    repo = tmp / "feature_store" / "feature_repo"
    shutil.copytree(ROOT / "feature_store" / "feature_repo", repo,
                    ignore=shutil.ignore_patterns("__pycache__", "data"))
    (tmp / "data" / "processed").mkdir(parents=True)
    f = engineer_features(add_entity_and_timestamp(raw_df, 30))[[ENTITY_COL, TS_COL] + MODEL_FEATURES]
    f[MODEL_FEATURES] = f[MODEL_FEATURES].astype("float64")
    f.to_parquet(tmp / "data" / "processed" / "features.parquet", index=False)
    feast_bin = Path(sys.executable).parent / "feast"
    subprocess.run([str(feast_bin), "apply"], cwd=repo, check=True, capture_output=True)
    s = FeatureStore(repo_path=str(repo))
    s.materialize(start_date=f[TS_COL].min().to_pydatetime(), end_date=datetime.now(timezone.utc))
    s._frame = f
    return s


def test_online_retrieval_matches_source(store):
    f = store._frame
    fid = "field_0003"
    latest = f[f[ENTITY_COL] == fid].sort_values(TS_COL).iloc[-1]
    out = store.get_online_features([f"crop_features:{c}" for c in MODEL_FEATURES],
                                    [{"field_id": fid}]).to_dict()
    for c in MODEL_FEATURES:
        assert out[c][0] == pytest.approx(latest[c])


def test_online_unknown_entity_returns_nulls(store):
    out = store.get_online_features(["crop_features:N"], [{"field_id": "nope"}]).to_dict()
    assert out["N"][0] is None  # serving layer must handle -> HTTP 404/422, not a silent default


def test_offline_point_in_time_retrieval(store):
    f = store._frame.iloc[:20]
    ent = f[[ENTITY_COL, TS_COL]]
    hist = store.get_historical_features(ent, [f"crop_features:{c}" for c in MODEL_FEATURES]).to_df()
    assert len(hist) == len(ent) and not hist[MODEL_FEATURES].isna().any().any()


def test_offline_equals_online_for_latest(store):
    """Skew check: online value for a field == its latest offline value."""
    f = store._frame
    fid = "field_0010"
    row = f[f[ENTITY_COL] == fid].sort_values(TS_COL).iloc[-1]
    hist = store.get_historical_features(pd.DataFrame({ENTITY_COL: [fid], TS_COL: [row[TS_COL]]}),
                                         ["crop_features:rainfall"]).to_df()
    on = store.get_online_features(["crop_features:rainfall"], [{"field_id": fid}]).to_dict()
    assert hist["rainfall"].iloc[0] == pytest.approx(on["rainfall"][0])
