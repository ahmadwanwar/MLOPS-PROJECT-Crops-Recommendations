"""DAG 2 - Controlled retraining.

Triggers: (a) @weekly schedule, (b) external: Grafana/Alertmanager webhook calling
  POST /api/v1/dags/crop_retraining/dagRuns  {"conf": {"force": true, "reason": "drift_alert"}}
  (or via src.pipeline.webhook_bridge).

[check_drift, evaluate_feedback] -> decide --(drift or degraded or forced)--> validate -> retrain -> promote
                                         \\--(healthy on a non-forced run)--> skip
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
             "feedback_path": Param("", type="string"),
             "reason": Param("scheduled", type="string"),
             "auto_promote": Param(False, type="boolean",
                                   description="False = stop at 'staging' unless explicitly approved")})
def crop_retraining():
    @task
    def check_drift(params=None):
        return T.check_drift(params["current_data_path"] or None, params["simulate_drift"] or None)

    @task
    def evaluate_feedback(params=None):
        return T.evaluate_feedback(params["feedback_path"] or None)

    @task.branch
    def decide(drift_res: dict, fb_res: dict, params=None):
        should_retrain = bool(
            drift_res.get("drift_detected")
            or fb_res.get("performance_degraded")
            or params["force"]
        )
        return "validate_data" if should_retrain else "skip_retraining"

    skip = EmptyOperator(task_id="skip_retraining")

    @task
    def validate_data():
        return T.validate_data()

    @task
    def retrain(_v: dict, params=None):
        return T.run_ml_pipeline(feedback_path=params["feedback_path"] or None)

    @task
    def promote(result: dict, params=None):
        if not result.get("gate_passed", True):
            return {"promoted": False, "reasons": ["candidate failed quality gate"]}
        return T.promote_candidate(auto=params["auto_promote"])

    d = decide(check_drift(), evaluate_feedback())
    v = validate_data()
    d >> [v, skip]
    promote(retrain(v))


crop_retraining()
