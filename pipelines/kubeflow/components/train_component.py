"""KFP Step B: hyper-parameter tuning + training of all candidates (one MLflow run each)."""
from kfp import dsl
from kfp.dsl import Dataset, Input, Model, Output
from pipelines.kubeflow.components._base import BASE_IMAGE


@dsl.component(base_image=BASE_IMAGE)
def train(dataset: Input[Dataset], model_out: Output[Model], mlflow_tracking_uri: str,
          models: str = "random_forest,logistic_regression,gradient_boosting,knn"):
    import copy, os
    import joblib
    from src.features.loader import load_training_frame
    from src.models.train import train_candidates
    from src.utils.config import pipeline_config

    if mlflow_tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri
    cfg = copy.deepcopy(pipeline_config())
    cfg["data"]["processed_dir"] = dataset.path
    df = load_training_frame("parquet", dataset.path)
    results, best = train_candidates(df, cfg, models.split(","))
    summaries = [{k: v for k, v in r.items() if k != "model"} for r in results]
    joblib.dump({"best": {k: v for k, v in best.items() if k != "model"},
                 "results": summaries, "model": best["model"]}, model_out.path)
    model_out.metadata.update({"algorithm": best["name"], "mlflow_run_id": best["run_id"],
                               "val_macro_f1": best["val"]["macro_f1"]})
