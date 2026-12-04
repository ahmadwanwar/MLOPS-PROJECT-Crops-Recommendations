# Crop Recommendation – MLOps Project (Ahmad's half: Data, ML & Orchestration)

Multiclass crop recommendation (22 crops) from `N, P, K, temperature, humidity, ph, rainfall`.
This README covers the **data / ML / pipeline-orchestration** half. Hassan owns serving, Docker, K8s, AWS, CI/CD, Prometheus/Grafana.

> **Dataset note:** `scripts/make_synthetic_data.py` generates a *synthetic stand-in* with the same schema as the Kaggle
> "Crop Recommendation Dataset". **Replace `data/raw/crop_recommendation.csv` with the real CSV** (then `dvc add` it) for final
> results, and record its licence in REPORT.md.

## Quick start
```bash
pip install -r requirements.txt                      # + requirements-orchestration.txt for KFP
python scripts/make_synthetic_data.py                # or drop in the real Kaggle CSV
dvc repro                                            # validate -> preprocess -> feast materialize -> train (gated)
mlflow ui --backend-store-uri sqlite:///mlflow.db    # compare runs, see model registry
pytest -q                                            # 44 tests
```

## What is implemented
| Area | Where |
|---|---|
| Ingestion (local / S3) + Pandera validation | `src/data/` |
| Feature engineering, synthetic `field_id`/`event_timestamp`, stratified splits | `src/features/preprocessing.py` |
| Feast repo (entity, feature view, file offline + SQLite online store), materialize | `feature_store/` |
| Tuning + 4 candidate models, MLflow logging, quality gates | `src/models/{tune,train,evaluate}.py` |
| Registry aliases, candidate-vs-production comparison, promotion, rollback | `src/models/registry.py` |
| Drift detection (K-S + Evidently report), drift simulation | `src/monitoring/drift.py` |
| Airflow DAGs (ingest/validate/trigger KFP; drift-triggered retraining) | `pipelines/airflow/dags/` |
| Kubeflow components + compiled pipeline | `pipelines/kubeflow/` |
| DVC pipeline + remote | `dvc.yaml`, `.dvc/config` |
| Tests: data, preprocessing, model, drift, features, Feast, pipeline, orchestration, DAGs | `tests/` |

Every MLflow run records: algorithm, hyper-parameters, **Git commit**, **DVC data md5**, **Feast repo version**, feature source,
val/test metrics, training time, confusion matrix, per-class F1, model comparison.

## Quality gates (`configs/pipeline_config.yaml`)
macro-F1 ≥ 0.95 and every class F1 ≥ 0.85 on the untouched test split. `train.py` exits non-zero on failure, so
`dvc repro`, Airflow and CI all stop; a failing model is **never registered**. Promotion additionally requires no
more than 0.02 macro-F1 regression versus production, measured on identical data.

## Handoff contracts for Hassan
1. **Model:** `models:/crop-recommender@production` (alias; MLflow ≥3 aliases replace stages). Candidate = `@staging`, rollback target = `@previous`.
   Models are saved with **cloudpickle** – load only from our own registry.
2. **Input schema / ranges:** `configs/pipeline_config.yaml → data.features / data.ranges`. The API must enforce the same limits (HTTP 400).
   The model expects the 7 raw features **plus** the 3 derived ones from `src.features.preprocessing.engineer_features` – call that function in the API; do not re-implement it.
3. **Online features (optional path):** `feature_store/materialize.py::online_lookup(store, [field_id], features)`. Unknown `field_id` returns `None` values → API should return 404/422.
4. **Retraining trigger:** alert webhook → `POST /api/v1/dags/crop_retraining/dagRuns` with `{"conf": {"force": true}}`.
5. **Feedback data (needed from Hassan):** a parquet/CSV with the 7 feature columns + `label` (actual crop). Used for drift (`current_data_path`) and for performance monitoring.

## Reproducibility demo (done in this repo's history)
`git checkout v1-baseline && dvc checkout` restores code **and** the 2,200-row dataset (v2 has 2,640 rows, tag `data-v2`).
Fresh machine: delete `.dvc/cache` and the data, then `dvc pull`. Tags: `data-v1`, `data-v2`, `v1-baseline`, `v2-experiment`.
The DVC remote here is a local folder (`/tmp/dvc_remote`) standing in for DagsHub/S3 — re-point with `dvc remote modify storage url <...>`.

## Merge conflicts in `.dvc` files
A `.dvc` file is a small text file holding the data md5. If two branches both changed the dataset, Git reports a conflict
in it. **Do not hand-merge hashes.** Pick the version you want (`git checkout --theirs|--ours data/raw/x.csv.dvc`) *or*
regenerate: `git checkout main -- x.csv.dvc && dvc checkout && <apply the other change> && dvc add x.csv`, then `dvc repro`
to refresh `dvc.lock` (also conflict-prone: always re-run `dvc repro` rather than merging it by hand).

## Retraining demo
`python scripts/demo_retraining.py` – drift → retrain → compare → promote → rollback → bad candidate blocked
(captured output: `reports/retraining_demo.txt`).

## Known limitations (be honest in the report)
* Data is synthetic here; real Kaggle data is near-separable (~99%), so accuracy alone is not the contribution.
* The retraining demo re-trains on the same dataset (drift is simulated), so the candidate ≈ production. Real retraining needs new labelled feedback data.
* The local KFP runner executes preprocess/train/evaluate but not the `dsl.If` register branch; that is verified at compile level and needs a cluster (Minikube/kind) for a full run.
* `Dockerfile.ml` is written but not built in this environment (no Docker daemon).
