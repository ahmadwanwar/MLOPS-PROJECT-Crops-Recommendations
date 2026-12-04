"""Alert webhook bridge: Grafana / Alertmanager / Evidently -> Airflow crop_retraining DAG.

Contract #4:
  Triggers POST {AIRFLOW_BASE_URL}/api/v1/dags/{dag_id}/dagRuns with
  {"conf": {"force": true, ...}} using env-configured credentials (never hardcoded).
"""
import argparse
import base64
import hmac
import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.utils.logging_setup import get_logger

log = get_logger(__name__)

DEFAULT_DAG_ID = "crop_retraining"


def parse_alert_payload(payload: dict) -> dict:
    """Normalize Grafana Unified Alerting, Prometheus Alertmanager, or direct JSON payloads.

    Returns {"should_trigger": bool, "reason": str, "conf": dict}.
    Resolved-only notifications do not trigger retraining.
    """
    if not isinstance(payload, dict):
        raise ValueError("Webhook payload must be a JSON object")

    status = str(payload.get("status", "")).lower()
    alerts = payload.get("alerts")

    if isinstance(alerts, list):
        firing = [a for a in alerts if str(a.get("status", status or "firing")).lower() != "resolved"]
        if status == "resolved" or (alerts and not firing):
            return {"should_trigger": False, "reason": "alert resolved", "conf": {}}
        first = firing[0] if firing else {}
        labels = {**payload.get("commonLabels", {}), **first.get("labels", {})}
        alert_name = labels.get("alertname") or payload.get("title") or "monitoring_alert"
        reason = f"alert:{alert_name}"
        conf = {
            "force": True,
            "reason": reason,
            "alert_name": str(alert_name),
            "severity": str(labels.get("severity", "warning")),
            "auto_promote": bool(payload.get("auto_promote", False)),
        }
        for opt in ("simulate_drift", "current_data_path", "feedback_path"):
            if payload.get(opt):
                conf[opt] = payload[opt]
        return {"should_trigger": True, "reason": reason, "conf": conf}

    reason = str(payload.get("reason") or payload.get("alert_name") or "webhook_trigger")
    conf = {
        "force": bool(payload.get("force", True)),
        "reason": reason,
        "auto_promote": bool(payload.get("auto_promote", False)),
    }
    for opt in ("simulate_drift", "current_data_path", "feedback_path"):
        if payload.get(opt):
            conf[opt] = payload[opt]
    return {"should_trigger": True, "reason": reason, "conf": conf}


def trigger_airflow_dag(
    conf: dict,
    dag_id: str | None = None,
    base_url: str | None = None,
    username: str | None = None,
    password: str | None = None,
    timeout: int = 15,
) -> dict:
    """Trigger an Airflow DAG run via Airflow's stable REST API v1."""
    base = (base_url or os.getenv("AIRFLOW_BASE_URL", "http://localhost:8080")).rstrip("/")
    dag = dag_id or os.getenv("AIRFLOW_RETRAIN_DAG_ID", DEFAULT_DAG_ID)
    user = username or os.getenv("AIRFLOW_USERNAME", "")
    pwd = password or os.getenv("AIRFLOW_PASSWORD", "")

    url = f"{base}/api/v1/dags/{dag}/dagRuns"
    body = json.dumps({"conf": conf}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if user or pwd:
        token = base64.b64encode(f"{user}:{pwd}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {token}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            log.info("Triggered Airflow DAG '%s' (status=%s)", dag, resp.status)
            return {"triggered": True, "status_code": resp.status, "dag_id": dag, "response": parsed}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Airflow API returned HTTP {exc.code}: {err_body}") from exc


def verify_webhook_secret(provided: str | None, expected: str | None) -> bool:
    """Fail-closed constant-time verification against AIRFLOW_WEBHOOK_SECRET."""
    if not expected or not provided:
        return False
    token = provided.removeprefix("Bearer ").strip()
    return hmac.compare_digest(token, expected)


def handle_webhook(payload: dict, auth_header: str | None = None, secret: str | None = None) -> tuple[int, dict]:
    """Pure-Python request handler returning (http_status, json_body)."""
    expected = secret if secret is not None else os.getenv("AIRFLOW_WEBHOOK_SECRET", "")
    if not expected:
        return 503, {"error": "AIRFLOW_WEBHOOK_SECRET is not configured"}
    if not verify_webhook_secret(auth_header, expected):
        return 401, {"error": "unauthorized"}

    parsed = parse_alert_payload(payload)
    if not parsed["should_trigger"]:
        return 200, {"triggered": False, "reason": parsed["reason"]}

    res = trigger_airflow_dag(parsed["conf"])
    return 202, {"triggered": True, "reason": parsed["reason"], "airflow": res}


class WebhookHandler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ok", "dag_id": os.getenv("AIRFLOW_RETRAIN_DAG_ID", DEFAULT_DAG_ID)})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/webhook", "/webhook/retrain"):
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            auth = self.headers.get("X-Webhook-Secret") or self.headers.get("Authorization")
            code, body = handle_webhook(payload, auth_header=auth)
            self._send(code, body)
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:
            log.exception("Webhook trigger failed")
            self._send(502, {"error": str(exc)})

    def log_message(self, fmt: str, *args) -> None:
        log.info("webhook %s", fmt % args)


def serve(host: str = "127.0.0.1", port: int = 8090) -> None:
    if not os.getenv("AIRFLOW_WEBHOOK_SECRET"):
        raise RuntimeError(
            "AIRFLOW_WEBHOOK_SECRET must be set before starting the webhook bridge"
        )
    srv = ThreadingHTTPServer((host, port), WebhookHandler)
    log.info("Listening for alert webhooks on http://%s:%d/webhook", host, port)
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Grafana/Alertmanager -> Airflow retraining webhook bridge.")
    ap.add_argument("--serve", action="store_true", help="Run HTTP webhook listener")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--trigger-now", action="store_true", help="Directly trigger crop_retraining DAG run")
    ap.add_argument("--reason", default="manual_alert_trigger")
    ap.add_argument("--simulate-drift", default="")
    args = ap.parse_args()

    if args.serve:
        serve(args.host, args.port)
    elif args.trigger_now:
        out = trigger_airflow_dag({"force": True, "reason": args.reason,
                                   **({"simulate_drift": args.simulate_drift} if args.simulate_drift else {})})
        print(json.dumps(out, indent=2))
    else:
        ap.print_help()
