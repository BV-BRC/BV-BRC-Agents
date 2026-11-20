"""Tests for the Copilot monitor: checks against a local HTTP server, and the alert rules."""

from __future__ import annotations

import json
import socket
import sys
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import monitor  # noqa: E402
import notify  # noqa: E402
from checks import get_path, run_check  # noqa: E402

ROUTES = {
    "/ready": (200, {"status": "ready", "checks": {"mongodb": {"status": "healthy"}}}),
    "/notready": (503, {"status": "not_ready"}),
    "/gowe": (200, {"status": "ok", "data": {"status": "healthy", "scheduler": "stopped"}}),
    "/models": (200, {"data": [{"id": "Qwen3.8-27B"}, {"id": "other"}]}),
    "/auth": (401, {"error": "sign in"}),
    "/text": (200, "plain text"),
    "/v1/chat/completions": (200, {"choices": [{"index": 0, "message": {"content": "O"}}]}),
}


class Handler(BaseHTTPRequestHandler):
    def _send(self):
        code, body = ROUTES.get(self.path, (404, {"error": "nope"}))
        raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        self._send()

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send()

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def base_url():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- get_path ---------------------------------------------------------------

def test_get_path_dotted_and_projection():
    data = {"data": {"status": "healthy"}, "items": [{"id": 1}, {"id": 2}, {}]}
    assert get_path(data, "data.status") == "healthy"
    assert get_path(data, "items[].id") == [1, 2]
    assert get_path([{"g": "a"}], "[].g") == ["a"]
    assert get_path(data, "data.missing") is not None  # the _MISSING sentinel


# --- http checks ------------------------------------------------------------

def test_http_ok_with_json(base_url):
    r = run_check("x", {"type": "http", "url": base_url + "/ready", "expect_json": {"status": "ready"}})
    assert r["status"] == "ok", r


def test_gateway_ready_wrong_key_would_be_degraded(base_url):
    # The June plan's expectation (ready: true) — the endpoint has no such key.
    r = run_check("x", {"type": "http", "url": base_url + "/ready", "expect_json": {"ready": True}})
    assert r["status"] == "degraded" and "ready missing" in r["detail"]


def test_http_wrong_status_is_down(base_url):
    r = run_check("x", {"type": "http", "url": base_url + "/notready"})
    assert r["status"] == "down" and "HTTP 503" in r["detail"]


def test_http_nested_mismatch_is_degraded(base_url):
    r = run_check("x", {"type": "http", "url": base_url + "/gowe",
                        "expect_json": {"status": "ok", "data.status": "healthy", "data.scheduler": "running"}})
    assert r["status"] == "degraded" and "data.scheduler='stopped'" in r["detail"]


def test_http_expected_401(base_url):
    r = run_check("x", {"type": "http", "url": base_url + "/auth", "expect_status": 401})
    assert r["status"] == "ok"


def test_http_contains(base_url):
    ok = run_check("x", {"type": "http", "url": base_url + "/models",
                         "expect_contains": {"data[].id": "Qwen3.8-27B"}})
    bad = run_check("x", {"type": "http", "url": base_url + "/models",
                          "expect_contains": {"data[].id": "Missing-Model"}})
    assert ok["status"] == "ok" and bad["status"] == "degraded"


def test_http_expect_keys(base_url):
    r = run_check("x", {"type": "http", "url": base_url + "/auth", "expect_status": 401,
                        "expect_keys": ["result"]})
    assert r["status"] == "degraded" and "result missing" in r["detail"]


def test_http_not_json_is_degraded(base_url):
    r = run_check("x", {"type": "http", "url": base_url + "/text", "expect_json": {"status": "ok"}})
    assert r["status"] == "degraded"


def test_http_unreachable_is_down():
    r = run_check("x", {"type": "http", "url": f"http://127.0.0.1:{_free_port()}/health", "timeout_s": 2})
    assert r["status"] == "down" and "unreachable" in r["detail"]


def test_llm_generate(base_url):
    r = run_check("x", {"type": "llm_generate", "base_url": base_url + "/v1", "model": "m"})
    assert r["status"] == "ok", r


def test_redis_down_when_nothing_listens():
    r = run_check("x", {"type": "redis", "host": "127.0.0.1", "port": _free_port(), "timeout_s": 2})
    assert r["status"] == "down"


def test_unknown_type_is_down():
    assert run_check("x", {"type": "nope"})["status"] == "down"


def test_disk_thresholds(tmp_path):
    assert run_check("x", {"type": "disk", "path": str(tmp_path), "degraded_pct": 0, "down_pct": 101})["status"] == "degraded"
    assert run_check("x", {"type": "disk", "path": str(tmp_path), "degraded_pct": 101, "down_pct": 101})["status"] == "ok"


# --- alert rules ------------------------------------------------------------

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
POLICY = {"alert_after_failures": 2, "tier3_alert_minutes": 60, "reminder_hours": 6, "daily_summary_at": ""}


def _res(status, name="orch", tier=1):
    return {"name": name, "tier": tier, "status": status, "latency_ms": 5, "detail": "d"}


def _run(state, status, minutes, **kw):
    now = T0 + timedelta(minutes=minutes)
    results = [_res(status, **kw)]
    events = notify.update_state(state, results, POLICY, now)
    emails = notify.plan_emails(state, events, results, POLICY, "test", now)
    notify.mark_sent(state, emails, now)
    return emails


def test_one_failure_does_not_alert_two_do():
    state = {}
    assert _run(state, "ok", 0) == []
    assert _run(state, "down", 5) == []
    emails = _run(state, "down", 10)
    assert len(emails) == 1 and "DOWN: orch" in emails[0]["subject"]
    assert _run(state, "down", 15) == []  # no repeat every run


def test_recovery_reports_duration():
    state = {}
    for m in (0, 5):
        _run(state, "down", m)
    emails = _run(state, "ok", 30)
    assert len(emails) == 1 and "recovered: orch (30 min)" in emails[0]["subject"]
    assert _run(state, "ok", 35) == []


def test_blip_never_alerts_or_recovers():
    state = {}
    _run(state, "down", 0)
    assert _run(state, "ok", 5) == []


def test_reminder_after_six_hours():
    state = {}
    _run(state, "down", 0)
    _run(state, "down", 5)  # alert
    assert _run(state, "down", 5 + 5 * 60) == []
    emails = _run(state, "down", 5 + 6 * 60)
    assert len(emails) == 1 and emails[0]["kind"] == "reminder"


def test_degraded_to_down_is_reported():
    state = {}
    _run(state, "degraded", 0)
    _run(state, "degraded", 5)
    emails = _run(state, "down", 10)
    assert len(emails) == 1 and emails[0]["kind"] == "alert"


def test_tier3_waits_an_hour():
    state = {}
    for m in range(0, 60, 5):
        assert _run(state, "down", m, tier=3) == []
    assert len(_run(state, "down", 60, tier=3)) == 1


def test_daily_summary_once_a_day():
    policy = {**POLICY, "daily_summary_at": "00:00"}
    state = {}
    results = [_res("ok")]
    first = notify.plan_emails(state, notify.update_state(state, results, policy, T0), results, policy, "t", T0)
    notify.mark_sent(state, first, T0)
    later = T0 + timedelta(minutes=5)
    second = notify.plan_emails(state, notify.update_state(state, results, policy, later), results, policy, "t", later)
    assert [e["kind"] for e in first] == ["daily"] and second == []


def test_uptime():
    history = [{"timestamp": (T0 - timedelta(minutes=m)).isoformat(),
                "checks": {"a": {"status": "ok" if m % 2 else "down"}}} for m in range(4)]
    assert notify.uptime(history, T0)["a"] == 50.0


def test_removed_checks_are_forgotten():
    state = {}
    notify.update_state(state, [_res("ok", name="a"), _res("ok", name="b")], POLICY, T0)
    notify.update_state(state, [_res("ok", name="a")], POLICY, T0)
    assert set(state["checks"]) == {"a"}


# --- config and a whole dry run --------------------------------------------

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_alpha_config_loads():
    cfg = monitor.load_config(str(CONFIGS / "alpha.yaml"))
    assert cfg["environment"] == "alpha"
    assert "mcp_server" not in cfg["checks"]  # disabled until its address is known
    assert all("type" in c for c in cfg["checks"].values())


def test_each_config_has_its_own_environment_and_folders():
    # Separate environment names and state/log folders = separate emails and alert state.
    cfgs = [monitor.load_config(str(p)) for p in sorted(CONFIGS.glob("*.yaml"))]
    assert len(cfgs) >= 2
    for key in (lambda c: c["environment"], lambda c: c["paths"]["state"], lambda c: c["paths"]["log_dir"]):
        values = [key(c) for c in cfgs]
        assert len(set(values)) == len(values)


def test_dry_run_changes_nothing(base_url, tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps({
        "environment": "t",
        "paths": {"state": str(tmp_path / "s.json"), "log_dir": str(tmp_path)},
        "email": {"enabled": True, "to": ["x@example.org"], "smtp_host": "127.0.0.1", "smtp_port": _free_port()},
        "checks": {"ready": {"type": "http", "url": base_url + "/ready"},
                   "bad": {"type": "http", "url": base_url + "/notready", "tier": 2}},
    }))
    assert monitor.main(["--config", str(cfg), "--dry-run"]) == 2
    assert not (tmp_path / "s.json").exists()
    assert not list(tmp_path.glob("*.jsonl"))
    assert "1/2 checks ok" in capsys.readouterr().out


def test_real_run_writes_state_and_log_even_if_email_fails(base_url, tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps({
        "environment": "t",
        "policy": {"alert_after_failures": 1},
        "paths": {"state": str(tmp_path / "s.json"), "log_dir": str(tmp_path)},
        "email": {"enabled": True, "to": ["x@example.org"], "smtp_host": "127.0.0.1", "smtp_port": _free_port()},
        "checks": {"bad": {"type": "http", "url": base_url + "/notready", "tier": 1}},
    }))
    assert monitor.main(["--config", str(cfg)]) == 1
    state = json.loads((tmp_path / "s.json").read_text())
    assert state["checks"]["bad"]["status"] == "down"
    assert state["last_email"] is None  # the send failed, so it will be tried again
    (log,) = tmp_path.glob("check_results-*.jsonl")
    assert json.loads(log.read_text())["checks"]["bad"]["status"] == "down"
