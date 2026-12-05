"""Plain-Python task callables shared by Airflow DAGs (and unit-testable without Airflow)."""
import json
import os
from pathlib import Path

import pandas as pd

from src.utils.config import ROOT, pipeline_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def fetch_data() -> str:
    """Pull raw data from S3 when CROP_S3_BUCKET is set, else use the local DVC-tracked file."""
    cfg = pipeline_config()["data"]
    bucket = os.getenv("CROP_S3_BUCKET")
    if bucket:
        from src.data.ingestion import fetch_from_s3
        return fetch_from_s3(bucket, os.getenv("CROP_S3_KEY", "raw/crop_recommendation.csv"),
                             cfg["raw_path"])
    if not Path(cfg["raw_path"]).exists():
        raise FileNotFoundError(f"{cfg['raw_path']} missing: run `dvc pull` or set CROP_S3_BUCKET")
    return cfg["raw_path"]


def validate_data() -> dict:
    """Fails the Airflow task (-> downstream tasks skipped) if data-quality checks fail."""
    from src.data.ingestion import load_local
    from src.data.validation import save_report, validation_report
    rep = validation_report(load_local(pipeline_config()["data"]["raw_path"]))
    save_report(rep)
    log.info("validation passed=%s n_failures=%s", rep["passed"], rep["n_failures"])
    if not rep["passed"]:
        raise ValueError(f"Data validation failed: {rep['n_failures']} failures, "
                         f"first: {rep['failures'][:3]}")
    return {"rows": rep["rows"], "n_failures": 0}


def check_drift(current_path: str | None = None, simulate: str | None = None) -> dict:
    """Compare recent inputs with the training reference.
    current_path: parquet/CSV of recent prediction inputs (logged by the API).
    simulate: demo scenario name (e.g. 'drought') when no production traffic exists."""
    from src.monitoring.drift import detect_drift, simulate_drift
    proc_dir = Path(pipeline_config()["data"]["processed_dir"])
    feats = pd.read_parquet(proc_dir / "features.parquet")
    labels_path = proc_dir / "labels.parquet"
    if labels_path.exists():
        split = pd.read_parquet(labels_path)["split"]
        ref = feats[split == "train"]
        holdout = feats[split != "train"]
    else:
        cut = int(len(feats) * 0.7)
        ref = feats.iloc[:cut]
        holdout = feats.iloc[cut:]
    if current_path:
        if current_path.startswith("s3://"):
            from src.data.ingestion import load_from_uri
            cur = load_from_uri(current_path)
        elif current_path.endswith(".parquet"):
            cur = pd.read_parquet(current_path)
        else:
            cur = pd.read_csv(current_path)
    elif simulate:
        cur = simulate_drift(holdout, simulate)
    else:
        cur = holdout
    res = detect_drift(ref, cur)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift_result.json").write_text(json.dumps(res, indent=2))
    log.info("drift_detected=%s share=%.2f features=%s", res["drift_detected"],
             res["drift_share"], res["drifted_features"])
    return {k: v for k, v in res.items() if k != "per_feature"}


def evaluate_feedback(feedback_path: str | None = None, alias: str = "production") -> dict:
    """Evaluate the currently deployed model against ground-truth feedback labels.
    Returns performance_degraded=False when no feedback file is available yet."""
    cfg = pipeline_config()
    path = feedback_path or os.getenv("FEEDBACK_S3_URI") or os.getenv("FEEDBACK_DATA_PATH")
    if not path:
        default_fb = cfg.get("monitoring", {}).get("feedback_path")
        if default_fb and Path(default_fb).exists():
            path = default_fb
    if not path or (not path.startswith("s3://") and not Path(path).exists()):
        log.info("No feedback dataset present (%s); skipping feedback evaluation", path)
        return {"evaluated": False, "performance_degraded": False, "reason": "no feedback file"}

    from src.monitoring.feedback import evaluate_feedback as _eval_fb
    res = _eval_fb(path, alias=alias, cfg=cfg)
    return {"evaluated": res.get("evaluated", True), **res}


def kfp_arguments() -> dict:
    """Pipeline parameters for a Kubeflow run, taken from the environment.

    KFP_MLFLOW_URI must be the IN-CLUSTER MLflow URL (the pods log there). Without it the pods
    would write to a pod-local SQLite and the candidate would never reach the shared registry.
    The Airflow side reads the same registry through MLFLOW_TRACKING_URI (host/port-forward URL).
    """
    args = {"mlflow_tracking_uri": os.getenv("KFP_MLFLOW_URI", "")}
    if os.getenv("KFP_MODELS"):
        args["models"] = os.environ["KFP_MODELS"]
    if os.getenv("KFP_RAW_S3_URI"):
        args["raw_s3_uri"] = os.environ["KFP_RAW_S3_URI"]
    return args


def run_ml_pipeline(mode: str | None = None, feedback_path: str | None = None) -> dict:
    """mode='kubeflow': submit compiled pipeline to KFP and wait.
    mode='local': run the same stages in-process (dev / CI / no cluster)."""
    if feedback_path and (feedback_path.startswith("s3://") or Path(feedback_path).exists()):
        from src.monitoring.feedback import merge_feedback_with_raw
        cfg = pipeline_config()
        merge_feedback_with_raw(cfg["data"]["raw_path"], feedback_path, cfg=cfg)

    mode = mode or os.getenv("PIPELINE_MODE", "local")
    if mode == "kubeflow":
        import kfp
        client = kfp.Client(host=os.environ["KFP_HOST"])
        run = client.create_run_from_pipeline_package(
            str(ROOT / "pipelines/kubeflow/compiled_pipeline.yaml"),
            arguments=kfp_arguments(), run_name="crop-pipeline-airflow")
        result = client.wait_for_run_completion(
            run.run_id, timeout=int(os.getenv("KFP_TIMEOUT_S", "7200")))
        state = result.state
        if state != "SUCCEEDED":
            raise RuntimeError(f"Kubeflow run {run.run_id} ended in {state}")
        return {"mode": mode, "kfp_run_id": run.run_id, "state": state}
    from src.features import preprocessing
    from src.models import train
    preprocessing.run()
    s = train.run()
    return {"mode": mode, "gate_passed": s["gate_passed"], "registered_version": s["registered_version"],
            "macro_f1": s["test_metrics"]["macro_f1"]}


def promote_candidate(auto: bool = True) -> dict:
    """Controlled promotion: compare candidate with production, promote only if eligible.
    auto=False leaves the candidate in 'staging' for manual approval (human gate)."""
    from src.models import registry
    if not auto:
        return {"promoted": False, "reasons": ["manual approval required"], **registry.status()}
    return registry.promote()
