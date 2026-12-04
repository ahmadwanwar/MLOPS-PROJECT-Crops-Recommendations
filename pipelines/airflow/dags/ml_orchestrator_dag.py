"""DAG 1 - Scheduled ingestion + validation, then trigger the Kubeflow ML pipeline.

Airflow  = scheduling, ingestion, validation, hand-off, promotion decision
Kubeflow = ML workflow graph (split -> train/tune -> evaluate -> register)

fetch_data >> validate_data >> run_ml_pipeline (KFP) >> promote_candidate
A validation failure stops the DAG: nothing downstream runs, nothing is deployed.
"""
from datetime import timedelta

import pendulum
from airflow.decorators import dag, task
from airflow.models.param import Param

from src.pipeline import tasks as T

DEFAULT_ARGS = {"owner": "ahmad", "retries": 2, "retry_delay": timedelta(minutes=5),
                "retry_exponential_backoff": True, "execution_timeout": timedelta(hours=2)}


@dag(dag_id="crop_ml_orchestrator", schedule="@weekly",
     start_date=pendulum.datetime(2026, 1, 1, tz="UTC"), catchup=False,
     default_args=DEFAULT_ARGS, tags=["mlops", "crop", "ingestion", "kubeflow"],
     params={"pipeline_mode": Param("local", enum=["local", "kubeflow"]),
             "auto_promote": Param(False, type="boolean",
                                   description="False = stop at 'staging' (manual approval gate)")})
def crop_ml_orchestrator():
    @task
    def fetch_data():
        return T.fetch_data()

    @task
    def validate_data(_path: str):
        return T.validate_data()

    @task
    def run_ml_pipeline(_v: dict, params=None):
        return T.run_ml_pipeline(params["pipeline_mode"])

    @task
    def promote_candidate(result: dict, params=None):
        if not result.get("gate_passed", True):
            return {"promoted": False, "reasons": ["quality gate failed upstream"]}
        return T.promote_candidate(auto=params["auto_promote"])

    promote_candidate(run_ml_pipeline(validate_data(fetch_data())))


crop_ml_orchestrator()
