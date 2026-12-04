"""Apply feature definitions, materialize offline -> online, smoke-query online store.

    python feature_store/materialize.py
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).parent / "feature_repo"
sys.path.insert(0, str(REPO))

from feast import FeatureStore  # noqa: E402
from entities import field  # noqa: E402
from feature_views import crop_features  # noqa: E402


def get_store() -> FeatureStore:
    return FeatureStore(repo_path=str(REPO))


def apply_and_materialize(end: datetime | None = None) -> FeatureStore:
    store = get_store()
    store.apply([field, crop_features])
    store.materialize_incremental(end_date=end or datetime.now(timezone.utc))
    return store


def online_lookup(store: FeatureStore, field_ids: list[str], features: list[str]) -> dict:
    refs = [f"crop_features:{f}" for f in features]
    return store.get_online_features(features=refs,
                                     entity_rows=[{"field_id": i} for i in field_ids]).to_dict()


if __name__ == "__main__":
    from src.features.preprocessing import MODEL_FEATURES
    store = apply_and_materialize()
    print(online_lookup(store, ["field_0000", "field_0001"], MODEL_FEATURES))
