"""Repeatable demo of the controlled retraining lifecycle (evidence for the defense).

drift detected -> revalidate + retrain -> compare candidate vs production -> promote
-> rollback -> a deliberately BAD candidate is blocked by the quality gates.
"""
import json
import os

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocessing import MODEL_FEATURES, build_preprocessor
from src.features.loader import load_training_frame
from src.models import registry
from src.pipeline import tasks
from src.utils.config import pipeline_config


def step(title):
    print(f"\n{'=' * 8} {title}")


def show(d):
    print(json.dumps(d, indent=2, default=str))


cfg = pipeline_config()
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
name = cfg["mlflow"]["registered_model_name"]

step("1. Registry status (candidate from last DVC run is in 'staging')")
show(registry.status())

step("2. First deployment: promote staging candidate -> production")
d = registry.promote()
show({k: d[k] for k in ("candidate", "production_before", "candidate_macro_f1", "promoted", "reasons")})

step("3. Monitoring detects input drift (simulated 'drought season')")
show(tasks.check_drift(simulate="drought"))

step("4. Retraining: revalidate data -> run ML pipeline -> candidate registered")
tasks.validate_data()
res = tasks.run_ml_pipeline(mode="local")
show(res)

step("5. Candidate vs CURRENT production on identical test data -> promotion decision")
d = registry.promote()
show({k: d[k] for k in ("candidate", "production_before", "candidate_macro_f1",
                        "production_macro_f1", "promoted", "reasons")})
print("registry:", registry.status())

step("6. Rollback to previous production version")
show(registry.rollback())
print("registry:", registry.status())

step("7. Deliberately BAD candidate (majority-class dummy model) must be blocked")
df = load_training_frame()
tr = df[df.split == "train"]
bad = Pipeline([("prep", build_preprocessor()), ("clf", DummyClassifier(strategy="prior"))])
bad.fit(tr[MODEL_FEATURES], tr["label"])
with mlflow.start_run(run_name="bad-candidate"):
    info = mlflow.sklearn.log_model(bad, name="model", serialization_format="cloudpickle")
mv = mlflow.register_model(info.model_uri, name)
MlflowClient().set_registered_model_alias(name, "staging", mv.version)
before = registry.status()["production"]
d = registry.promote()
show({k: d[k] for k in ("candidate", "candidate_macro_f1", "promoted", "reasons")})
assert not d["promoted"] and registry.status()["production"] == before
print(f"production unchanged at v{before}  -> bad model never deployed")
