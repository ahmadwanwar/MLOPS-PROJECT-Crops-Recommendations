"""Model governance: candidate-vs-production comparison, controlled promotion, rollback.

Aliases (MLflow 3.x replaces the deprecated stages):
  staging    - candidate that passed quality gates, awaiting promotion
  production - model currently served (Hassan's API loads models:/crop-recommender@production)
  previous   - last production version, kept as the rollback target
"""
import json
import os
import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.features.loader import load_training_frame
from src.features.preprocessing import MODEL_FEATURES
from src.models.evaluate import check_quality_gates, compare_with_production, compute_metrics
from src.utils.config import pipeline_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def _client():
    cfg = pipeline_config()["mlflow"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"]))
    return MlflowClient(), cfg["registered_model_name"]


def alias_version(alias: str) -> str | None:
    c, name = _client()
    try:
        return str(c.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def evaluate_version(version: str, eval_df) -> dict:
    """Score a registered version on a given labelled frame (same data for both models)."""
    _, name = _client()
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    target = pipeline_config()["data"]["target"]
    m = compute_metrics(eval_df[target], model.predict(eval_df[MODEL_FEATURES]))
    return {k: v for k, v in m.items() if k != "per_class_f1"} | {"per_class_f1": m["per_class_f1"]}


def promote(candidate_version: str | None = None, eval_df=None, force: bool = False,
            processed_dir: str | None = None) -> dict:
    """Promote candidate -> production ONLY if it passes gates and does not regress.
    Never blindly promotes. `force` exists for audited manual overrides."""
    c, name = _client()
    gates = pipeline_config()["quality_gates"]
    candidate_version = candidate_version or alias_version("staging")
    if candidate_version is None:
        return {"promoted": False, "reasons": ["no candidate (staging alias empty)"]}
    prod_version = alias_version("production")
    if eval_df is None:
        eval_df = load_training_frame(processed_dir=processed_dir)
        eval_df = eval_df[eval_df.split == "test"]

    cand_m = evaluate_version(candidate_version, eval_df)
    prod_m = evaluate_version(prod_version, eval_df) if prod_version else None
    gate = check_quality_gates(cand_m, gates)
    cmp_ = compare_with_production(cand_m, prod_m, gates)
    ok = (gate.passed and cmp_.passed) or force
    decision = {"candidate": candidate_version, "production_before": prod_version,
                "candidate_macro_f1": cand_m["macro_f1"],
                "production_macro_f1": prod_m["macro_f1"] if prod_m else None,
                "promoted": ok, "reasons": gate.reasons + cmp_.reasons, "forced": force}
    if ok:
        if prod_version and prod_version != candidate_version:
            c.set_registered_model_alias(name, "previous", prod_version)
        c.set_registered_model_alias(name, "production", candidate_version)
        c.set_model_version_tag(name, candidate_version, "promotion", "approved")
        log.info("PROMOTED v%s to production (previous=%s)", candidate_version, prod_version)
    else:
        c.set_model_version_tag(name, candidate_version, "promotion", "rejected")
        log.warning("REJECTED v%s: %s", candidate_version, decision["reasons"])
    return decision


def rollback() -> dict:
    c, name = _client()
    prev, cur = alias_version("previous"), alias_version("production")
    if prev is None:
        return {"rolled_back": False, "reason": "no previous version recorded"}
    c.set_registered_model_alias(name, "production", prev)
    c.set_registered_model_alias(name, "previous", cur)   # allows 'rollback the rollback'
    c.set_model_version_tag(name, cur, "promotion", "rolled_back")
    log.warning("ROLLED BACK production: v%s -> v%s", cur, prev)
    return {"rolled_back": True, "production": prev, "demoted": cur}


def status() -> dict:
    return {a: alias_version(a) for a in ("staging", "production", "previous")}


def export_production_to_s3(s3_uri: str, alias: str = "production") -> dict:
    """Download the approved MLflow model artifact and mirror it to a fixed S3 prefix."""
    import tempfile
    from pathlib import Path
    from src.data.ingestion import parse_s3_uri, upload_to_s3

    _, name = _client()
    ver = alias_version(alias)
    if ver is None:
        raise RuntimeError(f"No model registered under alias '{alias}' for '{name}'")
    bucket, prefix = parse_s3_uri(s3_uri.rstrip("/") + "/_")
    prefix = prefix[:-2].rstrip("/")

    uploaded = []
    with tempfile.TemporaryDirectory() as tmp:
        local_dir = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@{alias}", dst_path=tmp))
        for p in sorted(local_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(local_dir).as_posix()
                key = f"{prefix}/{rel}" if prefix else rel
                uploaded.append(upload_to_s3(str(p), bucket, key))
    return {"exported": True, "alias": alias, "version": ver, "files": len(uploaded), "s3_uri": s3_uri}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "promote", "rollback", "export-s3"])
    ap.add_argument("--version")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--s3-uri", default="", help="Destination s3://bucket/prefix for export-s3")
    a = ap.parse_args()
    if a.cmd == "export-s3":
        if not a.s3_uri:
            raise SystemExit("--s3-uri is required for export-s3")
        out = export_production_to_s3(a.s3_uri)
    else:
        out = {"status": status, "rollback": rollback}.get(a.cmd, lambda: promote(a.version, force=a.force))()
    print(json.dumps(out, indent=2, default=str))
