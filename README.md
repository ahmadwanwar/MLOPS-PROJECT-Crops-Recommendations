# Crop Recommendation – MLOps Project (Ahmad's half: Data, ML & Orchestration)

Multiclass crop recommendation (22 crops) from `N, P, K, temperature, humidity, ph, rainfall`.
This README covers the **data / ML / pipeline-orchestration** half. Hassan owns serving, Docker, K8s, AWS, CI/CD, Prometheus/Grafana.

> **Dataset note:** `data/raw/crop_recommendation.csv` uses the Kaggle "Crop Recommendation Dataset" by Atharva Ingle
> (2,200 rows, 22 crops, **Apache 2.0 License**). Use `python scripts/fetch_real_data.py` to fetch/verify it, or
> `python scripts/make_synthetic_data.py` for offline synthetic CI testing. See `REPORT.md` for full licensing,
> ethics, and risk assessment details.

## Quick start
```bash
pip install -r requirements.txt                      # + requirements-orchestration.txt for KFP
python scripts/fetch_real_data.py                    # or make_synthetic_data.py for offline testing
dvc repro                                            # validate -> preprocess -> feast materialize -> train (gated)
mlflow ui --backend-store-uri sqlite:///mlflow.db    # compare runs, see model registry
pytest -q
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
| Feedback ground-truth evaluation + incremental feedback merge | `src/monitoring/feedback.py` |
| Airflow DAGs (ingest/validate/trigger KFP; drift + feedback retraining) | `pipelines/airflow/dags/` |
| Alert webhook bridge (Grafana/Alertmanager -> Airflow `crop_retraining`) | `src/pipeline/webhook_bridge.py` |
| Kubeflow components + compiled pipeline | `pipelines/kubeflow/` |
| DVC pipeline + remote setup helper (`dagshub` / `s3`) | `dvc.yaml`, `.dvc/config`, `scripts/setup_remotes.py` |
| Architecture, diagrams, dataset license, ethics & risk report | `REPORT.md` |
| Environment variable template (names only, zero secrets) | `.env.example` |
| Tests: data, preprocessing, model, drift, feedback, webhook, features, Feast, pipeline, orchestration, DAGs | `tests/` |

Every MLflow run records: algorithm, hyper-parameters, **Git commit**, **DVC data md5**, **Feast repo version**, feature source,
val/test metrics, training time, confusion matrix, per-class F1, model comparison.

## Quality gates (`configs/pipeline_config.yaml`)
macro-F1 ≥ 0.95 and every class F1 ≥ 0.85 on the untouched test split. `train.py` exits non-zero on failure, so
`dvc repro`, Airflow and CI all stop; a failing model is **never registered**. Promotion additionally requires no
more than 0.02 macro-F1 regression versus production, measured on identical data (and optional `min_improvement` if > 0).

## Handoff contracts for Hassan
1. **Model:** `models:/crop-recommender@production` (alias; MLflow ≥3 aliases replace stages). Candidate = `@staging`, rollback target = `@previous`.
   Models are saved with **cloudpickle** – load only from our own registry.
2. **Input schema / ranges:** `configs/pipeline_config.yaml → data.features / data.ranges`. The API must enforce the same limits (HTTP 400).
   The model expects the 7 raw features **plus** the 3 derived ones from `src.features.preprocessing.engineer_features` – call that function in the API; do not re-implement it.
3. **Online features (optional path):** `feature_store/materialize.py::online_lookup(store, [field_id], features)`. Unknown `field_id` returns `None` values → API should return 404/422.
4. **Retraining trigger:** alert webhook → `src/pipeline/webhook_bridge.py` (`POST /webhook`) or directly `POST /api/v1/dags/crop_retraining/dagRuns` with `{"conf": {"force": true}}`.
5. **Feedback data (needed from Hassan):** a parquet/CSV with the 7 feature columns + `label` (actual crop), saved locally or to `s3://...`. Used for drift (`current_data_path`), performance evaluation (`python -m src.monitoring.feedback --feedback <path>`), and incremental retraining (`merge_feedback_with_raw`).

## Reproducibility & remotes (DVC / DagsHub / S3)
`git checkout v1-baseline && dvc checkout` restores code **and** the 2,200-row dataset (v2 has 2,640 rows, tag `data-v2`).
Fresh machine: delete `.dvc/cache` and the data, then `dvc pull`. Tags: `data-v1`, `data-v2`, `v1-baseline`, `v2-experiment`.
Default DVC remote is local (`/tmp/dvc_remote`); configure DagsHub or S3 remotes cleanly using `python scripts/setup_remotes.py` and `.env.example` (never commit secrets).

## Merge conflicts in `.dvc` files
A `.dvc` file is a small text file holding the data md5. If two branches both changed the dataset, Git reports a conflict
in it. **Do not hand-merge hashes.** Pick the version you want (`git checkout --theirs|--ours data/raw/x.csv.dvc`) *or*
regenerate: `git checkout main -- x.csv.dvc && dvc checkout && <apply the other change> && dvc add x.csv`, then `dvc repro`
to refresh `dvc.lock` (also conflict-prone: always re-run `dvc repro` rather than merging it by hand).

## Retraining demo
`python scripts/demo_retraining.py` – drift → retrain → compare → promote → rollback → bad candidate blocked
(captured output: `reports/retraining_demo.txt`).

## Known limitations (be honest in the report)
* The Kaggle Crop Recommendation dataset (Apache 2.0) is near-separable (~99.4% test macro-F1), so accuracy alone is not the contribution—the MLOps automation and governance around it are.
* The retraining demo re-trains on the base dataset with simulated drought drift; in production, `src/monitoring/feedback.py::merge_feedback_with_raw()` merges newly labelled feedback rows before retraining.
* The local KFP runner executes preprocess/train/evaluate in-process; the `dsl.If` conditional registration branch is verified at compile level (`compiled_pipeline.yaml`) and needs a KFP cluster (Minikube/kind) for full execution.
* `Dockerfile.ml` is written and ready for KFP pods, and Airflow DAGs pass `DagBag` and task-callable tests; live Airflow scheduler and Docker Compose execution are integrated with Hassan's serving half.
