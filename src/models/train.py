"""Train + tune candidate models, log everything to MLflow, apply quality gates,
and register the winner (alias 'staging') only if it passes the gates."""
import argparse
import json
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.features.loader import load_training_frame
from src.features.preprocessing import MODEL_FEATURES
from src.models.evaluate import (check_quality_gates, compute_metrics, conf_matrix,
                                 top_k_accuracy)
from src.models.tune import tune
from src.utils.config import model_params, pipeline_config
from src.utils.logging_setup import get_logger
from src.utils.versioning import feast_repo_version, file_md5, git_commit

log = get_logger(__name__)

# Models are produced by our own pipeline (trusted source). cloudpickle avoids the
# skops untrusted-type allowlist; only load models from OUR registry.
SERIALIZATION = "cloudpickle"


def _confusion_plot(y_true, y_pred, labels, path):
    cm = conf_matrix(y_true, y_pred, labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (test)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def _setup_mlflow(cfg):
    ml = cfg["mlflow"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", ml["tracking_uri"]))
    mlflow.set_experiment(ml["experiment_name"])


def _versions(cfg, source):
    return {"git_commit": git_commit(),
            "dvc_data_md5": file_md5(cfg["data"]["raw_path"]),
            "feast_repo_version": feast_repo_version(),
            "feature_source": source}


def split_frame(df, target):
    parts = [df[df.split == s] for s in ("train", "val", "test")]
    return [(p[MODEL_FEATURES], p[target]) for p in parts]


def train_candidates(df, cfg=None, models=None, source="parquet"):
    """KFP Step B: tune + train every candidate; one MLflow run each.
    Returns (results, best) where best has the highest VALIDATION macro-F1."""
    cfg = cfg or pipeline_config()
    mp = model_params()
    target = cfg["data"]["target"]
    _setup_mlflow(cfg)
    (X_tr, y_tr), (X_va, y_va), _ = split_frame(df, target)
    versions = _versions(cfg, source)
    results = []
    for name in (models or list(mp)):
        with mlflow.start_run(run_name=name) as run_:
            t0 = time.time()
            model, best_params, cv_score = tune(name, mp[name], X_tr, y_tr)
            duration = time.time() - t0
            val_m = compute_metrics(y_va, model.predict(X_va))
            mlflow.set_tags({"model_type": name, **versions})
            mlflow.log_params({**best_params, "algorithm": name, **versions,
                               "n_features": len(MODEL_FEATURES), "n_train": len(X_tr)})
            mlflow.log_metrics({"cv_macro_f1": cv_score, "val_macro_f1": val_m["macro_f1"],
                                "val_accuracy": val_m["accuracy"],
                                "val_min_class_f1": val_m["min_class_f1"],
                                "train_duration_s": duration})
            sig = infer_signature(X_va.head(5), model.predict(X_va.head(5)))
            mlflow.sklearn.log_model(model, name="model", signature=sig,
                                     serialization_format=SERIALIZATION)
            results.append({"name": name, "run_id": run_.info.run_id, "model": model,
                            "val": val_m, "params": best_params, "duration": duration})
            log.info("%-20s val macro-F1=%.4f  (%.1fs)", name, val_m["macro_f1"], duration)
    return results, max(results, key=lambda r: r["val"]["macro_f1"])


def evaluate_selected(best, results, df, cfg=None, source="parquet"):
    """KFP Step C: unbiased TEST evaluation of the selected model, quality gate,
    MLflow logging of metrics/plots. Does NOT register anything."""
    cfg = cfg or pipeline_config()
    target, gates = cfg["data"]["target"], cfg["quality_gates"]
    _setup_mlflow(cfg)
    _, _, (X_te, y_te) = split_frame(df, target)
    pred = best["model"].predict(X_te)
    test_m = compute_metrics(y_te, pred)
    test_m["top3_accuracy"] = top_k_accuracy(best["model"].predict_proba(X_te),
                                             best["model"].classes_, y_te.values, 3)
    gate = check_quality_gates(test_m, gates)
    with mlflow.start_run(run_name=f"selected-{best['name']}") as sel:
        mlflow.set_tags({"model_type": best["name"], "selected": "true",
                         "quality_gate": "passed" if gate.passed else "failed",
                         "source_run_id": best["run_id"], **_versions(cfg, source)})
        mlflow.log_params({**best["params"], "algorithm": best["name"], **_versions(cfg, source)})
        mlflow.log_metrics({k: v for k, v in test_m.items() if isinstance(v, float)}
                           | {"train_duration_s": best["duration"]})
        with tempfile.TemporaryDirectory() as d:
            _confusion_plot(y_te, pred, list(best["model"].classes_), f"{d}/confusion_matrix.png")
            with open(f"{d}/per_class_f1.json", "w") as f:
                json.dump(test_m["per_class_f1"], f, indent=2)
            with open(f"{d}/model_comparison.json", "w") as f:
                json.dump([{"model": r["name"], "val_macro_f1": r["val"]["macro_f1"],
                            "params": r["params"]} for r in results], f, indent=2, default=str)
            mlflow.log_artifacts(d, artifact_path="reports")
        sig = infer_signature(X_te.head(5), best["model"].predict(X_te.head(5)))
        info = mlflow.sklearn.log_model(best["model"], name="model", signature=sig,
                                        serialization_format=SERIALIZATION)
    if not gate.passed:
        log.error("QUALITY GATE FAILED: %s", gate.reasons)
    return {"selected": best["name"], "run_id": sel.info.run_id, "model_uri": info.model_uri,
            "test_metrics": {k: v for k, v in test_m.items() if k != "per_class_f1"},
            "gate_passed": gate.passed, "gate_reasons": gate.reasons}


def register_selected(model_uri, cfg=None):
    """KFP Step D: register in the Model Registry; alias 'staging' = candidate awaiting promotion."""
    cfg = cfg or pipeline_config()
    _setup_mlflow(cfg)
    name = cfg["mlflow"]["registered_model_name"]
    mv = mlflow.register_model(model_uri, name)
    MlflowClient().set_registered_model_alias(name, "staging", mv.version)
    log.info("Registered %s v%s -> alias 'staging'", name, mv.version)
    return mv.version


def run(source: str = "parquet", models: list[str] | None = None, register: bool = True,
        cfg: dict | None = None) -> dict:
    cfg = cfg or pipeline_config()
    df = load_training_frame(source, cfg["data"]["processed_dir"])
    results, best = train_candidates(df, cfg, models, source)
    summary = evaluate_selected(best, results, df, cfg, source)
    summary["registered_version"] = None
    if register and summary["gate_passed"]:
        summary["registered_version"] = register_selected(summary["model_uri"], cfg)
    os.makedirs("reports", exist_ok=True)
    with open("reports/train_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["parquet", "feast"], default="parquet")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    s = run(a.source, a.models, not a.no_register)
    print(json.dumps(s, indent=2, default=str))
    raise SystemExit(0 if s["gate_passed"] else 1)   # non-zero exit blocks CI/pipeline
