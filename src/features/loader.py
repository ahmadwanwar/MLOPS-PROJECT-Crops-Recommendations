"""Load the training frame either from the Feast offline store (preferred) or
directly from processed parquet (fallback for CI / environments without Feast)."""
from pathlib import Path
import pandas as pd
from src.features.preprocessing import ENTITY_COL, TS_COL, MODEL_FEATURES
from src.utils.config import pipeline_config, ROOT


def _from_parquet(processed_dir: str) -> pd.DataFrame:
    feats = pd.read_parquet(Path(processed_dir) / "features.parquet")
    labels = pd.read_parquet(Path(processed_dir) / "labels.parquet")
    return labels.merge(feats, on=[ENTITY_COL, TS_COL], how="left", validate="1:1")


def _from_feast(processed_dir: str) -> pd.DataFrame:
    from feast import FeatureStore
    labels = pd.read_parquet(Path(processed_dir) / "labels.parquet")
    store = FeatureStore(repo_path=str(ROOT / "feature_store" / "feature_repo"))
    entity_df = labels[[ENTITY_COL, TS_COL]].copy()
    entity_df[TS_COL] = pd.to_datetime(entity_df[TS_COL], utc=True)
    refs = [f"crop_features:{f}" for f in MODEL_FEATURES]
    hist = store.get_historical_features(entity_df=entity_df, features=refs).to_df()
    hist[TS_COL] = pd.to_datetime(hist[TS_COL], utc=True)
    labels = labels.assign(**{TS_COL: pd.to_datetime(labels[TS_COL], utc=True)})
    return labels.merge(hist, on=[ENTITY_COL, TS_COL], how="left", validate="1:1")


def load_training_frame(source: str = "parquet", processed_dir: str | None = None) -> pd.DataFrame:
    processed_dir = processed_dir or pipeline_config()["data"]["processed_dir"]
    df = _from_feast(processed_dir) if source == "feast" else _from_parquet(processed_dir)
    if df[MODEL_FEATURES].isna().any().any():
        raise ValueError("Missing/stale features after retrieval - check materialization/TTL")
    return df
