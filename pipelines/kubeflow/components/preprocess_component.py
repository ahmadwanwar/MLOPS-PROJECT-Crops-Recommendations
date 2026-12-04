"""KFP Step A: fetch -> validate -> feature engineering -> stratified train/val/test split."""
from kfp import dsl
from kfp.dsl import Dataset, Output
from pipelines.kubeflow.components._base import BASE_IMAGE


@dsl.component(base_image=BASE_IMAGE)
def preprocess(raw_s3_uri: str, dataset: Output[Dataset]):
    import copy, os
    from src.data.ingestion import fetch_from_s3
    from src.features import preprocessing
    from src.utils.config import pipeline_config

    cfg = copy.deepcopy(pipeline_config())
    if raw_s3_uri:                                   # s3://bucket/key
        bucket, key = raw_s3_uri.replace("s3://", "").split("/", 1)
        fetch_from_s3(bucket, key, cfg["data"]["raw_path"])
    elif not os.path.exists(cfg["data"]["raw_path"]):
        from scripts.make_synthetic_data import generate
        os.makedirs(os.path.dirname(cfg["data"]["raw_path"]), exist_ok=True)
        generate(n_per_class=120, seed=42).to_csv(cfg["data"]["raw_path"], index=False)
    os.makedirs(dataset.path, exist_ok=True)
    cfg["data"]["processed_dir"] = dataset.path      # downstream components read this artifact
    stats = preprocessing.run(cfg)                   # validates first; raises on bad data
    dataset.metadata.update({k: int(v) for k, v in stats.items()})
