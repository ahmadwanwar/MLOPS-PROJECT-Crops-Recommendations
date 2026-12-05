"""Submit the compiled crop pipeline to Kubeflow Pipelines and follow it to completion.

Needs a port-forward to the KFP API first:
    kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888

Example:
    python scripts/submit_kfp.py --mlflow-uri http://mlflow-tracking.kubeflow.svc.cluster.local:5000
"""
import argparse
import sys
import time
from pathlib import Path

TERMINAL = {"SUCCEEDED", "FAILED", "SKIPPED", "CANCELED", "CANCELING"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--host", default="http://localhost:8888", help="KFP API (port-forwarded)")
    ap.add_argument("--mlflow-uri", required=True,
                    help="IN-CLUSTER MLflow URL that the pipeline pods will log to")
    ap.add_argument("--models", default="random_forest,logistic_regression",
                    help="comma list; use all four only on a well-resourced cluster")
    ap.add_argument("--package", default=str(Path(__file__).resolve().parents[1] /
                                             "pipelines/kubeflow/compiled_pipeline.yaml"))
    ap.add_argument("--run-name", default="crop-pipeline-manual")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds")
    ap.add_argument("--poll", type=int, default=20, help="seconds between status checks")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)

    import kfp
    client = kfp.Client(host=a.host)
    run = client.create_run_from_pipeline_package(
        a.package, arguments={"mlflow_tracking_uri": a.mlflow_uri, "models": a.models},
        run_name=a.run_name)
    print(f"submitted run_id={run.run_id}", flush=True)
    if a.no_wait:
        return 0

    start, last, errors = time.time(), None, 0
    while time.time() - start < a.timeout:
        try:                                    # the API can drop briefly under cluster load
            state = str(client.get_run(run.run_id).state)
            errors = 0
        except Exception as exc:                # noqa: BLE001
            errors += 1
            print(f"  (poll error {errors}: {type(exc).__name__}; retrying)", flush=True)
            if errors > 30:
                print("too many consecutive poll errors - check `kubectl -n kubeflow get pods`")
                return 2
            time.sleep(a.poll)
            continue
        if state != last:
            print(f"[{int(time.time() - start):>5}s] state={state}", flush=True)
            last = state
        if state in TERMINAL:
            return 0 if state == "SUCCEEDED" else 1
        time.sleep(a.poll)
    print("timed out waiting; the run may still be going - check the KFP UI")
    return 3


if __name__ == "__main__":
    sys.exit(main())
