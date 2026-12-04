from datetime import timedelta
from feast import FeatureView, FileSource
from entities import field
from features import FEATURE_FIELDS, FRESHNESS_TTL_DAYS

crop_source = FileSource(
    name="crop_features_source",
    path="../../data/processed/features.parquet",   # relative to the repo dir; tracked by DVC
    timestamp_field="event_timestamp",
)

crop_features = FeatureView(
    name="crop_features",
    entities=[field],
    ttl=timedelta(days=FRESHNESS_TTL_DAYS),
    schema=FEATURE_FIELDS,
    source=crop_source,
    online=True,
    tags={"owner": "ahmad", "team": "ml", "domain": "agriculture"},
)
