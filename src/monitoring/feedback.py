"""Evaluate deployed model performance on labelled feedback & merge feedback for retraining.

Contract #5 (from README.md / Hassans's POST /feedback):
  Feedback CSV/Parquet contains the 7 raw features (N, P, K, temperature, humidity, ph, rainfall)
  plus ground-truth `label` (actual crop planted). Optional columns such as `model_version`,
  `predicted_label`, `field_id`, or `timestamp` are preserved in summaries if present.
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from src.data.ingestion import load_from_uri
from src.data.validation import validate, validation_report
from src.features.preprocessing import BASE_FEATURES, MODEL_FEATURES, engineer_features
from src.models.evaluate import check_quality_gates, compute_metrics, top_k_accuracy
from src.models.registry import alias_version
from src.utils.config import pipeline_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def load_feedback(path_or_uri: str) -> pd.DataFrame:
    """Load feedback dataset (CSV or Parquet) from a local path or S3 URI."""
    return load_from_uri(path_or_uri)


def evaluate_feedback(
    feedback_path: str,
    alias: str = "production",
    cfg: dict | None = None,
    out_path: str = "reports/feedback_eval.json",
    log_to_mlflow: bool = True,
    min_samples: int | None = None,
) -> dict:
    """Measure live model performance against ground-truth feedback labels.

    Validates feedback rows against the shared Pandera contract, checks the
    minimum feedback sample threshold, scores `models:/<name>@<alias>`, checks
    quality gates, logs summary metrics to MLflow, and writes `out_path`.
    """
    cfg = cfg or pipeline_config()
    target = cfg["data"]["target"]
    gates = cfg["quality_gates"]
    ml_cfg = cfg["mlflow"]
    min_req = (
        int(min_samples)
        if min_samples is not None
        else int(cfg.get("monitoring", {}).get("min_feedback_samples", 50))
    )

    raw_fb = load_feedback(feedback_path)
    val_rep = validation_report(raw_fb, cfg)
    if not val_rep["passed"]:
        raise ValueError(
            f"Feedback validation failed: {val_rep['n_failures']} failures, "
            f"first: {val_rep['failures'][:3]}"
        )
    fb = validate(raw_fb, cfg)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", ml_cfg["tracking_uri"]))
    model_name = ml_cfg["registered_model_name"]

    if len(fb) < min_req:
        reason = f"not enough feedback data: {len(fb)} < {min_req} samples"
        result = {
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "feedback_source": feedback_path,
            "evaluated": False,
            "insufficient_data": True,
            "n_samples": int(len(fb)),
            "min_samples_required": min_req,
            "n_classes_observed": int(fb[target].nunique()),
            "model_name": model_name,
            "model_alias": alias,
            "model_version": alias_version(alias),
            "gate_passed": True,
            "performance_degraded": False,
            "reasons": [reason],
        }
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(result, indent=2))
        log.info("Skipping feedback gate check (%s)", reason)
        return result

    version = alias_version(alias)
    if version is None:
        raise RuntimeError(f"No model registered under alias '{alias}' for '{model_name}'")

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    feat_df = engineer_features(fb)
    X_fb = feat_df[MODEL_FEATURES]
    y_true = fb[target]
    y_pred = model.predict(X_fb)

    metrics = compute_metrics(y_true, y_pred)
    if hasattr(model, "predict_proba"):
        metrics["top3_accuracy"] = top_k_accuracy(
            model.predict_proba(X_fb), model.classes_, y_true.values, k=3
        )

    gate = check_quality_gates(metrics, gates)
    result = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "feedback_source": feedback_path,
        "evaluated": True,
        "insufficient_data": False,
        "n_samples": int(len(fb)),
        "min_samples_required": min_req,
        "n_classes_observed": int(y_true.nunique()),
        "model_name": model_name,
        "model_alias": alias,
        "model_version": version,
        "metrics": {k: v for k, v in metrics.items() if k != "per_class_f1"},
        "per_class_f1": metrics["per_class_f1"],
        "gate_passed": gate.passed,
        "performance_degraded": not gate.passed,
        "reasons": gate.reasons,
    }

    if log_to_mlflow:
        mlflow.set_experiment(ml_cfg["experiment_name"])
        with mlflow.start_run(run_name=f"feedback-eval-v{version}"):
            mlflow.set_tags({
                "eval_type": "feedback",
                "model_alias": alias,
                "model_version": str(version),
                "performance_degraded": str(result["performance_degraded"]).lower(),
            })
            mlflow.log_metrics({
                "feedback_n_samples": float(result["n_samples"]),
                "feedback_accuracy": metrics["accuracy"],
                "feedback_macro_f1": metrics["macro_f1"],
                "feedback_weighted_f1": metrics["weighted_f1"],
                "feedback_min_class_f1": metrics["min_class_f1"],
                **({"feedback_top3_accuracy": metrics["top3_accuracy"]} if "top3_accuracy" in metrics else {}),
            })

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2))

    log.info(
        "Feedback eval (%s v%s, n=%d): macro_f1=%.4f degraded=%s",
        alias,
        version,
        len(fb),
        metrics["macro_f1"],
        result["performance_degraded"],
    )
    return result


def merge_feedback_with_raw(
    raw_path: str,
    feedback_path: str,
    out_path: str | None = None,
    cfg: dict | None = None,
) -> dict:
    """Validate labelled feedback rows and merge them into the raw training CSV."""
    cfg = cfg or pipeline_config()
    target = cfg["data"]["target"]
    cols = BASE_FEATURES + [target]

    raw_df = validate(load_from_uri(raw_path), cfg)[cols]
    fb_df = validate(load_feedback(feedback_path), cfg)[cols]

    combined = pd.concat([raw_df, fb_df], ignore_index=True).drop_duplicates().reset_index(drop=True)
    dest = Path(out_path or raw_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(dest, index=False)

    summary = {
        "raw_rows": int(len(raw_df)),
        "feedback_rows": int(len(fb_df)),
        "merged_rows": int(len(combined)),
        "net_new_rows": int(len(combined) - len(raw_df)),
        "out_path": str(dest),
    }
    log.info("Merged feedback into %s: %s", dest, summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate deployed model on feedback ground-truth labels.")
    ap.add_argument("--feedback", required=True, help="Path or s3:// URI to feedback CSV/Parquet")
    ap.add_argument("--alias", default="production", help="Model registry alias to evaluate")
    ap.add_argument("--out", default="reports/feedback_eval.json")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--merge-into-raw", action="store_true", help="Also merge validated feedback into raw dataset")
    args = ap.parse_args()

    res = evaluate_feedback(
        args.feedback,
        alias=args.alias,
        out_path=args.out,
        log_to_mlflow=not args.no_mlflow,
    )
    if args.merge_into_raw:
        cfg = pipeline_config()
        res["merge_summary"] = merge_feedback_with_raw(cfg["data"]["raw_path"], args.feedback, cfg=cfg)
    print(json.dumps(res, indent=2, default=str))
