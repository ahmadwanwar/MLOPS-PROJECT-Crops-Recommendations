"""Tests for the Grafana/Alertmanager -> Airflow retraining webhook bridge."""
import inspect
import json
from unittest.mock import MagicMock, patch
import pytest

from src.pipeline.webhook_bridge import handle_webhook, parse_alert_payload, serve, verify_webhook_secret


def test_parse_alertmanager_firing_payload():
    payload = {
        "status": "firing",
        "commonLabels": {"alertname": "HighInputDrift", "severity": "critical"},
        "alerts": [{"status": "firing", "labels": {"alertname": "HighInputDrift"}}],
    }
    parsed = parse_alert_payload(payload)
    assert parsed["should_trigger"] is True
    assert parsed["conf"]["force"] is True
    assert parsed["conf"]["alert_name"] == "HighInputDrift"


def test_resolved_alert_does_not_trigger():
    payload = {
        "status": "resolved",
        "alerts": [{"status": "resolved", "labels": {"alertname": "HighInputDrift"}}],
    }
    parsed = parse_alert_payload(payload)
    assert parsed["should_trigger"] is False


def test_webhook_secret_verification():
    assert verify_webhook_secret("Bearer my-secret", "my-secret") is True
    assert verify_webhook_secret("my-secret", "my-secret") is True
    assert verify_webhook_secret("wrong", "my-secret") is False
    assert verify_webhook_secret(None, "my-secret") is False
    assert verify_webhook_secret("anything", "") is False
    assert verify_webhook_secret(None, None) is False


def test_webhook_fails_closed_without_secret(monkeypatch):
    monkeypatch.delenv("AIRFLOW_WEBHOOK_SECRET", raising=False)
    code, body = handle_webhook({"reason": "drift_alert"})
    assert code == 503 and "not configured" in body["error"]
    with pytest.raises(RuntimeError, match="AIRFLOW_WEBHOOK_SECRET"):
        serve()
    assert inspect.signature(serve).parameters["host"].default == "127.0.0.1"


def test_handle_webhook_unauthorized_and_authorized():
    code, body = handle_webhook({"reason": "drift_alert"}, auth_header="bad", secret="topsecret")
    assert code == 401 and body["error"] == "unauthorized"

    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = json.dumps({"dag_run_id": "manual__123"}).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as m_open:
        code, body = handle_webhook(
            {"status": "firing", "alerts": [{"status": "firing", "labels": {"alertname": "CropDrift"}}]},
            auth_header="Bearer topsecret",
            secret="topsecret",
        )
    assert code == 202 and body["triggered"] is True
    req = m_open.call_args[0][0]
    assert req.full_url.endswith("/api/v1/dags/crop_retraining/dagRuns")
    sent = json.loads(req.data.decode("utf-8"))
    assert sent["conf"]["force"] is True
    assert sent["conf"]["reason"] == "alert:CropDrift"
