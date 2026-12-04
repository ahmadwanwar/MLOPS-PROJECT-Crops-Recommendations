"""Preprocessing & feature engineering.

The raw Kaggle data has no entity key or timestamp, so we add a synthetic
`field_id` and `event_timestamp` (needed by Feast) and make stratified
train/val/test splits. Feature columns live in `features.parquet` (the Feast
batch source); labels + split assignment live in `labels.parquet`.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.config import pipeline_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

ENTITY_COL = "field_id"
TS_COL = "event_timestamp"


def add_entity_and_timestamp(df: pd.DataFrame, n_fields: int = 220,
                             end: str = "2026-12-01", freq: str = "h") -> pd.DataFrame:
    """Deterministically assign a synthetic field_id and a unique, increasing
    hourly timestamp per row, so (field_id, event_timestamp) is a unique key."""
    out = df.reset_index(drop=True).copy()
    out[ENTITY_COL] = [f"field_{i % n_fields:04d}" for i in range(len(out))]
    ts = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=len(out), freq=freq)
    out[TS_COL] = ts
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features. Keep this function the SINGLE source of truth - the API
    and Feast pipeline must call it too (prevents training-serving skew)."""
    out = df.copy()
    out["npk_total"] = out["N"] + out["P"] + out["K"]
    out["n_to_k_ratio"] = out["N"] / (out["K"] + 1.0)
    out["temp_humidity_index"] = out["temperature"] * out["humidity"] / 100.0
    return out


BASE_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
DERIVED_FEATURES = ["npk_total", "n_to_k_ratio", "temp_humidity_index"]
MODEL_FEATURES = BASE_FEATURES + DERIVED_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([("scale", StandardScaler(), MODEL_FEATURES)], remainder="drop")


def make_splits(df: pd.DataFrame, target: str = "label", test_size: float = 0.15,
                val_size: float = 0.15, seed: int = 42) -> pd.Series:
    """Return a Series ('train'/'val'/'test') aligned to df.index (stratified)."""
    idx = np.arange(len(df))
    trainval, test = train_test_split(idx, test_size=test_size, stratify=df[target],
                                      random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(trainval, test_size=rel_val,
                                  stratify=df[target].iloc[trainval], random_state=seed)
    split = pd.Series("train", index=df.index, name="split")
    split.iloc[val] = "val"
    split.iloc[test] = "test"
    return split


def run(cfg: dict | None = None) -> dict:
    """Raw CSV -> data/processed/{features,labels}.parquet"""
    from src.data.ingestion import load_local
    from src.data.validation import validate

    cfg = cfg or pipeline_config()
    d = cfg["data"]
    df = validate(load_local(d["raw_path"]), cfg)          # fail fast on bad data
    df = add_entity_and_timestamp(df, d["n_synthetic_fields"])
    df["split"] = make_splits(df, d["target"], d["test_size"], d["val_size"], d["random_state"])

    out = Path(d["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    feats = engineer_features(df)[[ENTITY_COL, TS_COL] + MODEL_FEATURES]
    feats[MODEL_FEATURES] = feats[MODEL_FEATURES].astype("float64")  # matches Feast schema
    feats.to_parquet(out / "features.parquet", index=False)
    df[[ENTITY_COL, TS_COL, d["target"], "split"]].to_parquet(out / "labels.parquet", index=False)
    stats = {"rows": len(df), **df["split"].value_counts().to_dict()}
    log.info("Preprocessed: %s", stats)
    return stats


if __name__ == "__main__":
    run()
