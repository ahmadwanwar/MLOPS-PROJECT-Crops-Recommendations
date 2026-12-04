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
    feats = pd.read_parquet(Path(pipeline_config()["data"]["processed_dir"]) / "features.parquet")
    ref = feats.iloc[: int(len(feats) * 0.7)]
    if current_path:
        cur = pd.read_parquet(current_path) if current_path.endswith(".parquet") else pd.read_csv(current_path)
    elif simulate:
        cur = simulate_drift(feats.iloc[int(len(feats) * 0.7):], simulate)
    else:
        cur = feats.iloc[int(len(feats) * 0.7):]
    res = detect_drift(ref, cur)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift_result.json").write_text(json.dumps(res, indent=2))
    log.info("drift_detected=%s share=%.2f features=%s", res["drift_detected"],
             res["drift_share"], res["drifted_features"])
    return {k: v for k, v in res.items() if k != "per_feature"}


def run_ml_pipeline(mode: str | None = None) -> dict:
    """mode='kubeflow': submit compiled pipeline to KFP and wait.
    mode='local': run the same stages in-process (dev / CI / no cluster)."""
    mode = mode or os.getenv("PIPELINE_MODE", "local")
    if mode == "kubeflow":
        import kfp
        client = kfp.Client(host=os.environ["KFP_HOST"])
        run = client.create_run_from_pipeline_package(
            str(ROOT / "pipelines/kubeflow/compiled_pipeline.yaml"),
            arguments={}, run_name="crop-pipeline-airflow")
        result = client.wait_for_run_completion(run.run_id, timeout=3600)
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
