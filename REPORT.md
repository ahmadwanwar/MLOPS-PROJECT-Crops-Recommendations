# Technical Report: End-to-End MLOps Crop Recommendation System

## 1. Problem Definition & System Scope

Agricultural soil and climate conditions determine which crops thrive on a given plot. This system recommends the top-3 most suitable crops (out of 22 classes) with calibrated probabilities from seven measurable agronomic and weather inputs:

- Soil macronutrients: `N` (Nitrogen), `P` (Phosphorus), `K` (Potassium)
- Soil chemistry: `ph`
- Weather conditions: `temperature` (°C), `humidity` (%), `rainfall` (mm)

The project demonstrates production MLOps engineering—reproducibility, automated validation, feature-store consistency, experiment tracking, quality gates, model governance, drift and feedback monitoring, and automated retraining—while clearly separating **Data/ML/Orchestration (Ahmad)** from **Serving/CI-CD/Cloud/Observability (Hassan)** around the MLflow Model Registry contract (`models:/crop-recommender@production`).

---

## 2. Architecture & Lifecycle Diagrams

### 2.1 End-to-End System Architecture

```mermaid
flowchart LR
    RAW["Raw Data (CSV / S3)"] --> VAL["Pandera Validation (src/data/validation.py)"]
    VAL --> FEAT["Feature Engineering (engineer_features)"]
    FEAT --> OFFLINE["Feast Offline Store (Parquet, DVC)"]
    FEAT --> ONLINE["Feast Online Store (SQLite)"]
    OFFLINE --> TRAIN["Tune & Train 4 Models (src/models/train.py)"]
    TRAIN --> MLFLOW["MLflow Tracking & Registry"]
    MLFLOW --> GATE{"Quality Gates (F1 >= 0.95, min class >= 0.85)"}
    GATE -- "Pass" --> STAGING["Alias: @staging"]
    GATE -- "Fail" --> BLOCK["Blocked (Non-Zero Exit)"]
    STAGING --> CMP{"Compare vs @production"}
    CMP -- "Approved" --> PROD["Alias: @production (Prev -> @previous)"]
    PROD --> API["Flask / BentoML API (Hassan)"]
    API --> OBS["Prometheus / Grafana / CloudWatch (Hassan)"]
    API --> FB["Feedback Labels (CSV / Parquet / S3)"]
    OBS -- "Alert Webhook" --> BRIDGE["Webhook Bridge (src/pipeline/webhook_bridge.py)"]
    FB --> FBEVAL["Feedback Perf Eval (src/monitoring/feedback.py)"]
    OFFLINE --> DRIFT["K-S & Evidently Drift Check (src/monitoring/drift.py)"]
    BRIDGE --> AF["Airflow crop_retraining DAG"]
    FBEVAL --> AF
    DRIFT --> AF
    AF --> VAL
```

### 2.2 Dual Orchestration Workflow (Airflow + Kubeflow)

```mermaid
flowchart TD
    S["Weekly Schedule or Alert Webhook"] --> AF1["Airflow DAG: crop_ml_orchestrator"]
    AF1 --> T1["fetch_data (Local DVC or S3)"]
    T1 --> T2["validate_data (Pandera Gate)"]
    T2 -- "Fail" --> STOP["Halt Pipeline"]
    T2 -- "Pass" --> KFP["Kubeflow Pipeline: crop_pipeline"]
    KFP --> K1["preprocess Component (Dataset Artifact)"]
    K1 --> K2["train Component (Model Artifact)"]
    K2 --> K3["evaluate Component (gate_passed + model_uri)"]
    K3 -- "gate_passed == true" --> K4["register Component (@staging)"]
    K4 --> T4["Airflow promote_candidate (Manual/Auto Gate)"]

    S2["Weekly / Alertmanager / Grafana Webhook"] --> AF2["Airflow DAG: crop_retraining"]
    AF2 --> D1["check_drift (K-S Test)"]
    AF2 --> D2["evaluate_feedback (Ground-Truth Labels)"]
    D1 --> DEC{"drift OR degraded OR force?"}
    D2 --> DEC
    DEC -- "No" --> SKIP["skip_retraining"]
    DEC -- "Yes" --> RV["validate_data -> retrain -> promote"]
```

---

## 3. Dataset, Licensing & Reproducibility

### 3.1 Dataset Source, Synthetic Stand-In & License
- **Reference Dataset:** Crop Recommendation Dataset by Atharva Ingle (Kaggle: `atharvaingle/crop-recommendation-dataset`, 2,200 rows × 8 columns across 22 crop classes).
- **Active Project Dataset:** Deterministic synthetic stand-in generated via `scripts/make_synthetic_data.py --n-per-class 120 --seed 42` (`2,640` rows × 8 columns: `N, P, K, temperature, humidity, ph, rainfall, label`, 120 samples per class) matching the Kaggle schema and per-crop profiles so training and serving teams stay synchronized without external network dependency. `scripts/fetch_real_data.py` is provided if swapping in the Kaggle CSV later.
- **License:** The reference Kaggle dataset is licensed under the **Apache License 2.0**, permitting academic, research, modification, and commercial use with attribution and license notice preservation. No personally identifiable information (PII) or sensitive human attributes exist in either the reference or synthetic dataset.

### 3.2 Versioning & Reproducibility (Git + DVC)
- **DVC Pipeline (`dvc.yaml`):** Four tracked stages (`validate` → `preprocess` → `materialize_features` → `train`), locked via `dvc.lock`.
- **Reproducibility Proof:**
  - Dataset `v1` (2,200 rows) and `v2` (2,640 rows) are committed on tagged Git history (`v1-baseline`, `data-v1`, `v2-experiment`, `data-v2`).
  - Running `git checkout v1-baseline && dvc checkout` restores both the exact code and the exact historical dataset.
  - Clearing `.dvc/cache` and raw data followed by `dvc pull` restores tracked artifacts from the configured DVC remote (`.dvc/local_remote` for cross-platform local dev, switching to `s3://<bucket>/dvc-store` or MinIO via `scripts/setup_remotes.py`).
- **DagsHub Substitution (Section 3.2 Compliance):** Due to DagsHub account-creation blocks, the project uses **AWS S3 (`s3://<bucket>/dvc-store` + `mlflow-artifacts/`)** as the shared DVC remote and artifact backend (with MinIO as local S3 stand-in and local SQLite MLflow tracking; optional `registry.py export-s3` mirrors `@production` to a fixed S3 prefix). This directly satisfies Section 3.2 (*"DagsHub storage or an AWS storage bucket"*), and the substitution is documented here for instructor confirmation.
- **Merge Conflict Resolution:** `.dvc` and `dvc.lock` files are never hand-merged; conflicts are resolved by picking `--ours`/`--theirs` on the `.dvc` pointer or regenerating via `dvc add` + `dvc repro`.

---

## 4. Feature Engineering & Feast Feature Store

- **Single Source of Truth (`src/features/preprocessing.py`):**
  - Base features (7): `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`.
  - Derived features (3) computed solely in `engineer_features()`:
    - `npk_total = N + P + K`
    - `n_to_k_ratio = N / (K + 1.0)`
    - `temp_humidity_index = temperature * humidity / 100.0`
  - Stratified 70% / 15% / 15% train / validation / test splits (`random_state=42`).
- **Feast Feature Repository (`feature_store/feature_repo/`):**
  - Entity: `field_id` (synthetic deterministic IDs `field_0000`..`field_0219` with unique hourly UTC `event_timestamp` so `(field_id, event_timestamp)` is unique).
  - Feature View: `crop_features` with `Float64` typed fields, metadata descriptions (source, transform, owner), and `FRESHNESS_TTL_DAYS = 365`.
  - Storage Choice: Development uses a DVC-tracked Parquet offline store (`data/processed/features.parquet`) and a local SQLite online store (`feature_store/data/online_store.db`). In AWS production, the offline store maps directly to Amazon S3 Parquet tables and the online store to Amazon DynamoDB or Redis for low-latency multi-replica lookups.
  - **Skew Verification:** `tests/test_feature_store.py` verifies offline point-in-time historical retrieval matches materialized online lookups and `tests/test_features.py` verifies batch vs. single-row `engineer_features()` parity.

---

## 5. Experiment Tracking, Tuning & Model Governance

### 5.1 Candidate Comparison & Selection
Four model families are tuned with `GridSearchCV` (5-fold stratified CV on macro-F1) inside `StandardScaler` + estimator scikit-learn pipelines (`src/models/tune.py`) and logged to MLflow (`src/models/train.py`):
1. `random_forest`
2. `logistic_regression`
3. `gradient_boosting`
4. `knn`

Every MLflow run records algorithm, best hyperparameters, **Git commit SHA**, **DVC raw dataset MD5**, **Feast repo content hash**, feature source (`feast` or `parquet`), CV/validation metrics, and training duration. The top validation candidate is evaluated once on the untouched test split, logging test macro/weighted F1, `min_class_f1`, `top3_accuracy`, confusion matrix PNG, `per_class_f1.json`, and `model_comparison.json`.

- **Python & Serialization Alignment:** `.python-version` pins **Python 3.12** to align `Dockerfile.ml` (`python:3.12-slim`), Airflow `constraints-3.12.txt`, and `Dockerfile.api` so `cloudpickle` artifacts remain binary-compatible across training and serving.

### 5.2 Quality Gates & Registry Governance (`src/models/registry.py`)
- **Mandatory Training Gate (`configs/pipeline_config.yaml`):**
  - `min_macro_f1 >= 0.95`
  - `min_per_class_f1 >= 0.85`
  - Failing models are **never registered**, and `train.py` exits non-zero to halt `dvc repro`, Airflow, and CI.
- **MLflow 3.x Registry Aliases:**
  - `@staging`: candidate awaiting promotion
  - `@production`: currently served model
  - `@previous`: rollback target
- **Promotion & Rollback:** `registry.promote()` evaluates candidate and current `@production` on identical test data, checking mandatory gates, `max_regression_drop <= 0.02`, and optional `min_improvement`. `registry.rollback()` swaps `@production` back to `@previous`.

---

## 6. Orchestration, Drift Detection & Feedback Evaluation

- **Airflow vs. Kubeflow Responsibilities:**
  - **Airflow** manages scheduling, S3/local ingestion, Pandera validation, webhook-triggered retraining, and candidate promotion gating (`pipelines/airflow/dags/ml_orchestrator_dag.py`, `retraining_dag.py`).
  - **Kubeflow Pipelines** executes the containerized ML DAG (`preprocess -> train -> evaluate -> [dsl.If gate_passed] register`) with typed `Dataset` and `Model` artifacts (`pipelines/kubeflow/pipeline_definition.py`, compiled to `compiled_pipeline.yaml`).
- **Drift Detection (`src/monitoring/drift.py`):**
  - Two-sample Kolmogorov–Smirnov (K-S) test per base feature (`p < 0.01`) flags dataset drift when `>= 30%` of features shift, supplemented by Evidently `DataDriftPreset` HTML reports.
  - Controlled simulations (`drought`, `acidic_soil`, `none`) verify detection sensitivity without false positives on resampled controls.
- **Feedback Performance Evaluation (`src/monitoring/feedback.py`):**
  - Consumes labelled farmer feedback (`N, P, K, temperature, humidity, ph, rainfall, label` in CSV/Parquet locally or on S3).
  - Enforces Pandera schema validation plus a minimum-sample guard (`monitoring.min_feedback_samples: 50` in `configs/pipeline_config.yaml`) so tiny feedback batches return `insufficient_data = True` instead of triggering noisy retrains on one error.
  - Above the sample threshold, scores `@production`, logs live performance metrics to MLflow, writes `reports/feedback_eval.json`, and sets `performance_degraded = True` if live metrics breach quality gates.
  - `merge_feedback_with_raw()` deduplicates and appends validated ground-truth rows for genuine incremental retraining.
- **Alert Webhook Bridge (`src/pipeline/webhook_bridge.py`):**
  - Receives Grafana Unified Alerting or Prometheus Alertmanager webhooks (`POST /webhook`), **fails closed** (returns HTTP `503` if `AIRFLOW_WEBHOOK_SECRET` is unset, HTTP `401` on invalid secret), binds to `127.0.0.1` by default, ignores `"resolved"` notifications, and triggers `POST /api/v1/dags/crop_retraining/dagRuns` with `{"conf": {"force": true, ...}}`.

---

## 7. Security, Privacy, Ethics & Risk Assessment

### 7.1 Security & Privacy Controls
- **Zero Hardcoded Secrets:** `.gitignore` blocks `.env`, `*.pem`, and local tracking databases; `.env.example` lists variable names only. S3 access in `src/data/ingestion.py` relies solely on IAM roles / standard AWS environment credential chains (`boto3`).
- **Webhook Authentication:** `src/pipeline/webhook_bridge.py` fails closed when `AIRFLOW_WEBHOOK_SECRET` is missing (HTTP `503`, refusing to start `serve()` without a secret), binds to `127.0.0.1` by default, and uses constant-time (`hmac.compare_digest`) token verification before triggering DAG runs.
- **Strict Input Validation:** Pandera enforces physical/agronomic numeric bounds and a 22-crop allowlist (`KNOWN_CROPS`), rejecting NaNs, wrong types, and out-of-range payloads before preprocessing or training.
- **Serialization Supply-Chain Guard:** Models are serialized with `cloudpickle`; loading is restricted strictly to our own MLflow Model Registry (`models:/crop-recommender@...`) rather than untrusted external model files.
- **Safe Logging & Data Retention:** Operational logs record aggregate counts, metric summaries, and version IDs without dumping raw feature payloads or PII. Processed datasets and MLflow artifacts are versioned and retained per experiment auditability.

### 7.2 Model Limitations, Bias, Fairness & Explainability
- **Synthetic Training Data Caveat:** The active model is trained on deterministic synthetic data (`scripts/make_synthetic_data.py`, `2,640` rows) matching the Kaggle feature profiles. High test F1 (`0.9949`) validates pipeline mechanics, quality gates, and governance—it does **not** establish real-world agronomic generalization without field-collected data.
- **Regional & Climatic Bias:** The reference Kaggle dataset (100 samples/crop) and synthetic stand-in omit soil-type taxonomy, altitude, irrigation access, pest pressure, and geographic origin. Models trained on them may underperform in microclimates or soil profiles absent from the reference distribution.
- **Equal-Class Assumption & Economic Harm:** The dataset is uniformly balanced (100 rows/crop), which does not reflect real-world regional crop prevalence or economic viability. A wrong recommendation could cause farmers to invest in unsuitable seeds or excessive fertilizer, harming yield and income. Therefore, predictions must be presented as **advisory top-3 recommendations with probabilities** (and a low-confidence warning when top probability is low), never as deterministic commands.
- **Explainability:** Returning top-3 class probabilities alongside global feature-importance rankings (Random Forest / Gradient Boosting) and standardized linear coefficients (Logistic Regression) enables agronomists to inspect why `rainfall`, `humidity`, `K`, or `N` drove a recommendation.
- **Environmental Ethics:** Over-recommending nitrogen-intensive crops or misinterpreting `N/P/K` thresholds risks fertilizer runoff and soil degradation; periodic drift checks (`acidic_soil`, `drought`) help detect environmental shifts early.

### 7.3 Risk Assessment Matrix

| # | Project-Specific Risk | Impact | Likelihood | Mitigation Strategy |
|---|---|---|---|---|
| 1 | **Training-serving feature skew** between offline Feast/parquet training and live API inference | High — silent accuracy degradation in production | Medium | Derived features are defined once in `src/features/preprocessing.py::engineer_features()` and verified by `tests/test_features.py` & `tests/test_feature_store.py`. |
| 2 | **Regressed or corrupted model promoted** after automated retraining on noisy feedback | High — harmful crop recommendations served to farmers | Medium | Mandatory Pandera validation before merge (`merge_feedback_with_raw`), hard `min_macro_f1`/`min_per_class_f1` registration gate, `compare_with_production` regression check, `auto_promote=False` manual gate, and instant `@previous` rollback. |
| 3 | **Unauthenticated webhook abuse** triggering expensive retraining loops (DoS / AWS cost spike) | Medium — wasted compute & cloud charges | Medium | Fail-closed `AIRFLOW_WEBHOOK_SECRET` enforcement, `127.0.0.1` default bind host, `"resolved"` alert filtering, Airflow `execution_timeout` & concurrency limits, plus AWS budget alerts. |
| 4 | **Geographic / seasonal covariate shift** (e.g., drought) invalidating static training distributions | High — stale predictions under climate anomalies | High | Automated K-S drift check (`drift_share >= 0.30`) + Evidently HTML reports + feedback performance evaluation wired to `crop_retraining`. |
| 5 | **Credential leakage or untrusted deserialization** (`cloudpickle` RCE / leaked S3/DagsHub tokens) | Critical — security compromise | Low | IAM role-based S3 access, `.env` gitignored, `.dockerignore` excludes secrets, and `model_loader` loads solely from the team's authenticated MLflow Registry. |

---

## 8. Serving, CI/CD, AWS, Kubernetes & Observability *(Hassan's Sections — Pending)*

> *To be completed by Hassan upon implementing `src/serving/`, `docker/Dockerfile.api`, `docker-compose.yml`, `.github/workflows/`, `k8s/`, ECS/ECR/CloudWatch deployment, and Prometheus/Grafana dashboards.*

- **Flask REST API & BentoML Service:** Pending
- **Docker Compose & Multi-Machine Verification:** Pending
- **GitHub Actions CI/CD & Security Scanning (Trivy / Bandit / `pip-audit`):** Pending
- **AWS Cloud Deployment (ECR, ECS Fargate, S3, CloudWatch, Budget Controls):** Pending
- **Kubernetes Scaling Demo (3 Replicas, Probes, Pod Kill Recovery):** Pending
- **Prometheus Metrics, Grafana Dashboard & Live Alert Evidence:** Pending

---

## 9. Known Limitations & Next Steps

1. **Kubeflow Cluster Execution:** `pipelines/kubeflow/pipeline_definition.py` compiles cleanly to `compiled_pipeline.yaml`; local runner executes preprocess/train/evaluate in-process while the `dsl.If` conditional registration branch requires a live KFP cluster (Minikube/kind) for end-to-end cluster verification.
2. **Live Airflow Scheduler Execution:** Both DAGs (`crop_ml_orchestrator`, `crop_retraining`) pass `DagBag` import/structure tests and task-callable unit tests; live Airflow scheduler UI demonstration happens alongside Docker Compose integration.
3. **Promotion Tie-Breaking:** `configs/pipeline_config.yaml` defaults `min_improvement: 0.0` for pipeline reproducibility; teams may raise `min_improvement` (e.g., `0.005`) to prevent promoting equal-F1 candidates.

---

## 10. Verified Experimental Results & Contribution Statement

All pipeline runs below were executed locally on the DVC-tracked synthetic Crop Recommendation dataset (`2,640` rows, `22` classes, `0` validation failures, `0` duplicates):

- **Candidate Validation Macro-F1 (5-fold CV tuned, `dvc repro --source feast`):**
  - `random_forest`: `0.9975` *(selected)*
  - `logistic_regression`: `0.9949`
  - `gradient_boosting`: `0.9949`
  - `knn`: `0.9898`
- **Selected Model (`random_forest`) on Untouched Test Split (`396` rows):**
  - Accuracy: `0.9949` (`99.49%`)
  - Macro-F1: `0.9949` (gate ≥ `0.95`)
  - Weighted-F1: `0.9949`
  - Min-class F1: `0.9714` (`blackgram`, gate ≥ `0.85`)
  - Top-3 Accuracy: `1.0000` (`100.0%`)
- **Drift & Lifecycle Verification (`reports/retraining_demo.txt`, `reports/drift_result.json`):**
  - Holdout control (`none`): `0.00%` drifted features (`drift_detected = false`)
  - Simulated drought (`drought`): `42.86%` drifted features (`temperature`, `humidity`, `rainfall`; `drift_detected = true`)
  - Promotion & Rollback: Candidate `v7` promoted cleanly with `0.9949` macro-F1, rolled back to `v6`, and dummy majority-class candidate `v8` (`0.0040` macro-F1) blocked at registration/promotion.
- **Automated Test Suite (`pytest -v`):** `49 passed, 1 skipped` (Airflow `DagBag` module `test_dags.py` skips when `airflow` is not installed in the base ML venv; all unit, data, feature-store, model, feedback, webhook-bridge, orchestration-task, and end-to-end integration tests pass).

### Individual Contributions
- **Ahmad (Data, ML Engineering, Feature Store, Orchestration & Governance):**
  - Modular ingestion (`src/data/ingestion.py` local + S3), Pandera validation (`src/data/validation.py`), and synthetic data generator (`scripts/make_synthetic_data.py`).
  - Single-source feature engineering (`src/features/preprocessing.py`), Feast feature repository & materialization (`feature_store/`), and parity/skew checks.
  - Multi-model hyperparameter tuning (`src/models/tune.py`), MLflow experiment tracking with Git/DVC/Feast provenance (`src/models/train.py`), quality gates (`src/models/evaluate.py`), and alias-based promotion/rollback (`src/models/registry.py`).
  - Input drift detection (`src/monitoring/drift.py`), feedback ground-truth performance evaluation & merging (`src/monitoring/feedback.py`), Airflow DAGs (`pipelines/airflow/dags/`), alert webhook bridge (`src/pipeline/webhook_bridge.py`), Kubeflow components (`pipelines/kubeflow/`), DVC pipeline (`dvc.yaml`), `Dockerfile.ml`, unit/integration tests (`tests/`), and technical/ethics documentation (`REPORT.md`).
- **Hassan (Deployment, Serving, CI/CD, Cloud & Observability):**
  - *Pending:* Flask REST API (`src/serving/app.py`), BentoML service (`src/serving/bentoml_service.py`), `Dockerfile.api`, `docker-compose.yml`, GitHub Actions CI/CD (`ci.yml`, `deploy.yml`), AWS deployment (ECR/ECS/S3/CloudWatch), Kubernetes manifests (`k8s/`), Prometheus/Grafana dashboards, and serving/deployment sections of `REPORT.md`.
