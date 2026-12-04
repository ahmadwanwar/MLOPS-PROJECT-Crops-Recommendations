"""DAG 2 - Controlled retraining.

Triggers: (a) @weekly schedule, (b) external: Grafana/Alertmanager webhook calling
  POST /api/v1/dags/crop_retraining/dagRuns  {"conf": {"reason": "drift_alert"}}

check_drift --(drift or forced/scheduled)--> validate --> retrain --> evaluate/promote
            \\--(no drift on a non-forced run)--> skip
Candidate is compared with the CURRENT production model on identical data; it is promoted
only if it passes the quality gates and does not regress. Rollback: `registry rollback`.
"""
from datetime import timedelta

import pendulum
from airflow.decorators import dag, task
from airflow.models.param import Param
from airflow.operators.empty import EmptyOperator

from src.pipeline import tasks as T

DEFAULT_ARGS = {"owner": "ahmad", "retries": 1, "retry_delay": timedelta(minutes=2)}


@dag(dag_id="crop_retraining", schedule="@weekly",
     start_date=pendulum.datetime(2026, 1, 1, tz="UTC"), catchup=False,
     default_args=DEFAULT_ARGS, tags=["mlops", "crop", "retraining", "drift"],
     params={"force": Param(False, type="boolean", description="Retrain even without drift"),
             "simulate_drift": Param("", type="string", description="demo: drought | acidic_soil"),
             "current_data_path": Param("", type="string"),
             "auto_promote": Param(True, type="boolean")})
def crop_retraining():
    @task
    def check_drift(params=None):
        res = T.check_drift(params["current_data_path"] or None, params["simulate_drift"] or None)
        res["should_retrain"] = bool(res["drift_detected"] or params["force"])
        return res

    @task.branch
    def decide(res: dict):
        return "validate_data" if res["should_retrain"] else "skip_retraining"

    skip = EmptyOperator(task_id="skip_retraining")

    @task
    def validate_data():
        return T.validate_data()

    @task
    def retrain(_v: dict):
        return T.run_ml_pipeline()

    @task
    def promote(result: dict, params=None):
        if not result.get("gate_passed", True):
            return {"promoted": False, "reasons": ["candidate failed quality gate"]}
        return T.promote_candidate(auto=params["auto_promote"])

    d = decide(check_drift())
    v = validate_data()
    d >> [v, skip]
    promote(retrain(v))


crop_retraining()
