"""DAG integrity: imports cleanly, expected tasks/dependencies, retries configured."""
import os
from pathlib import Path
import pytest

pytest.importorskip("airflow")
os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")
from airflow.models import DagBag  # noqa: E402

DAGS = Path(__file__).resolve().parents[1] / "pipelines" / "airflow" / "dags"


@pytest.fixture(scope="module")
def bag():
    return DagBag(str(DAGS), include_examples=False)


def test_no_import_errors(bag):
    assert bag.import_errors == {}


def test_orchestrator_dependencies(bag):
    d = bag.dags["crop_ml_orchestrator"]
    assert d.get_task("validate_data").upstream_task_ids == {"fetch_data"}
    assert d.get_task("run_ml_pipeline").upstream_task_ids == {"validate_data"}
    assert d.get_task("promote_candidate").upstream_task_ids == {"run_ml_pipeline"}


def test_retraining_branches_on_drift(bag):
    d = bag.dags["crop_retraining"]
    assert d.get_task("decide").upstream_task_ids == {"check_drift", "evaluate_feedback"}
    assert d.get_task("decide").downstream_task_ids == {"validate_data", "skip_retraining"}


@pytest.mark.parametrize("dag_id", ["crop_ml_orchestrator", "crop_retraining"])
def test_retries_and_tags(bag, dag_id):
    d = bag.dags[dag_id]
    assert d.default_args["retries"] >= 1 and "mlops" in d.tags
