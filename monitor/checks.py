"""Health checks for the Copilot monitor.

Every check takes its config dict and returns
``{"status": "ok" | "degraded" | "down", "latency_ms": int | None, "detail": str}``.
``run_check`` adds the name and tier and turns any exception into ``down``.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

USER_AGENT = "copilot-monitor/1.0"
_MISSING = object()


def _result(status: str, detail: str, latency_ms: float | None = None) -> dict:
    return {
        "status": status,
        "latency_ms": None if latency_ms is None else int(round(latency_ms)),
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# JSON path helpers
# ---------------------------------------------------------------------------

def get_path(data: Any, path: str) -> Any:
    """Read a dotted path. ``a.b`` walks dicts; ``a[]`` maps over a list.

    ``data[].id`` on ``{"data": [{"id": 1}, {"id": 2}]}`` gives ``[1, 2]``.
    Returns ``_MISSING`` when a key is absent.
    """
    parts = path.split(".")
    current: Any = data
    for i, part in enumerate(parts):
        project = part.endswith("[]")
        key = part[:-2] if project else part
        if key:
            if not isinstance(current, dict) or key not in current:
                return _MISSING
            current = current[key]
        if project:
            if not isinstance(current, list):
                return _MISSING
            rest = ".".join(parts[i + 1:])
            if not rest:
                return current
            values = [get_path(item, rest) for item in current]
            return [v for v in values if v is not _MISSING]
    return current


def check_expectations(body: Any, expect_json: dict | None, expect_contains: dict | None,
                       expect_keys: list | None = None) -> list[str]:
    """Return a list of human-readable mismatches (empty = all good)."""
    problems: list[str] = []
    for path in expect_keys or []:
        if get_path(body, path) is _MISSING:
            problems.append(f"{path} missing")
    for path, want in (expect_json or {}).items():
        got = get_path(body, path)
        if got is _MISSING:
            problems.append(f"{path} missing")
        elif got != want:
            problems.append(f"{path}={got!r} (want {want!r})")
    for path, want in (expect_contains or {}).items():
        got = get_path(body, path)
        if not isinstance(got, list) or want not in got:
            problems.append(f"{path} has no {want!r}")
    return problems


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _http(url: str, method: str = "GET", body: Any = None, headers: dict | None = None,
          timeout: float = 10) -> tuple[int, bytes, float]:
    data = None
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    hdrs.update(headers or {})
    if body is not None:
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read(1_000_000)
            code = resp.status
    except urllib.error.HTTPError as err:  # non-2xx still has a code and body
        payload = err.read(1_000_000) if err.fp else b""
        code = err.code
    return code, payload, (time.monotonic() - start) * 1000


def _slow(cfg: dict, latency_ms: float) -> bool:
    slow_ms = cfg.get("slow_ms")
    return bool(slow_ms) and latency_ms > slow_ms


def http_check(cfg: dict) -> dict:
    code, payload, ms = _http(
        cfg["url"], cfg.get("method", "GET"), cfg.get("body"), cfg.get("headers"),
        cfg.get("timeout_s", 10),
    )
    want = cfg.get("expect_status", 200)
    wanted = want if isinstance(want, list) else [want]
    if code not in wanted:
        snippet = payload[:120].decode("utf-8", "replace").replace("\n", " ")
        return _result("down", f"HTTP {code} (want {want}) {snippet}".strip(), ms)

    problems: list[str] = []
    if cfg.get("expect_json") or cfg.get("expect_contains") or cfg.get("expect_keys"):
        try:
            body = json.loads(payload)
        except ValueError:
            return _result("degraded", f"HTTP {code}, body is not JSON", ms)
        problems = check_expectations(body, cfg.get("expect_json"), cfg.get("expect_contains"),
                                      cfg.get("expect_keys"))
    if problems:
        return _result("degraded", f"HTTP {code}; " + "; ".join(problems), ms)
    if _slow(cfg, ms):
        return _result("degraded", f"HTTP {code}, slow: {ms:.0f} ms > {cfg['slow_ms']} ms", ms)
    return _result("ok", f"HTTP {code}", ms)


def llm_generate_check(cfg: dict) -> dict:
    """One-token completion: proves the model server can generate, not just list models."""
    body = {
        "model": cfg["model"],
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 1,
        "temperature": 0,
    }
    if cfg.get("disable_thinking", True):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    code, payload, ms = _http(url, "POST", body, headers, cfg.get("timeout_s", 30))
    if code != 200:
        snippet = payload[:160].decode("utf-8", "replace").replace("\n", " ")
        return _result("down", f"HTTP {code} {snippet}".strip(), ms)
    try:
        choices = json.loads(payload).get("choices") or []
    except ValueError:
        return _result("down", "HTTP 200, body is not JSON", ms)
    if not choices:
        return _result("down", "HTTP 200, no choices", ms)
    if _slow(cfg, ms):
        return _result("degraded", f"generated, slow: {ms:.0f} ms > {cfg['slow_ms']} ms", ms)
    return _result("ok", f"generated in {ms:.0f} ms", ms)


# ---------------------------------------------------------------------------
# MongoDB
# ---------------------------------------------------------------------------

def _mongo_uri(cfg: dict) -> str:
    if cfg.get("uri_file"):
        with open(os.path.expanduser(cfg["uri_file"])) as fh:
            return fh.read().strip()
    return cfg["uri"]


def _mongo_client(cfg: dict):
    import pymongo  # imported here so the other checks run without it

    timeout_ms = int(cfg.get("timeout_s", 5) * 1000)
    return pymongo.MongoClient(
        _mongo_uri(cfg),
        serverSelectionTimeoutMS=timeout_ms,
        connectTimeoutMS=timeout_ms,
        socketTimeoutMS=timeout_ms,
        directConnection=cfg.get("direct_connection", True),
    )


def mongo_check(cfg: dict) -> dict:
    start = time.monotonic()
    client = _mongo_client(cfg)
    try:
        client.admin.command("ping")
    finally:
        client.close()
    ms = (time.monotonic() - start) * 1000
    if _slow(cfg, ms):
        return _result("degraded", f"ping slow: {ms:.0f} ms", ms)
    return _result("ok", "ping ok", ms)


def workflow_monitor_check(cfg: dict) -> dict:
    """Active job watches the gateway poller should have touched recently.

    The poller runs every 60 s over watches with ``status: active`` created in
    the last ``max_watch_age_hours``. A watch it has not checked for
    ``stale_minutes`` means the poller (Bull worker) is dead or GoWe is not
    answering it; either way the user never gets the "job finished" message.
    """
    now = datetime.now(timezone.utc)
    stale = now - timedelta(minutes=cfg.get("stale_minutes", 10))
    cutoff = now - timedelta(hours=cfg.get("max_watch_age_hours", 72))
    start = time.monotonic()
    client = _mongo_client(cfg)
    try:
        db = client[cfg["database"]] if cfg.get("database") else client.get_default_database("copilot")
        coll = db[cfg.get("collection", "workflow_watches")]
        active = {"status": "active", "created_at": {"$gte": cutoff}}
        n_active = coll.count_documents(active)
        n_stale = coll.count_documents({
            **active,
            "$or": [
                {"last_checked": {"$lt": stale}},
                {"last_checked": None, "created_at": {"$lt": stale}},
            ],
        })
    finally:
        client.close()
    ms = (time.monotonic() - start) * 1000
    if n_stale:
        return _result(
            "down",
            f"{n_stale} of {n_active} active job watches not polled for "
            f"{cfg.get('stale_minutes', 10)}+ min (poller dead or GoWe not answering)",
            ms,
        )
    return _result("ok", f"{n_active} active watches, all polled recently", ms)


# ---------------------------------------------------------------------------
# Redis (plain RESP over a socket; no client library needed)
# ---------------------------------------------------------------------------

def _resp_command(*args: str) -> bytes:
    out = [f"*{len(args)}\r\n".encode()]
    for arg in args:
        raw = arg.encode()
        out.append(f"${len(raw)}\r\n".encode() + raw + b"\r\n")
    return b"".join(out)


def _read_line(sock: socket.socket) -> bytes:
    buf = b""
    while not buf.endswith(b"\r\n"):
        chunk = sock.recv(1)
        if not chunk:
            raise ConnectionError("connection closed")
        buf += chunk
    return buf[:-2]


def redis_check(cfg: dict) -> dict:
    timeout = cfg.get("timeout_s", 5)
    start = time.monotonic()
    with socket.create_connection((cfg.get("host", "127.0.0.1"), cfg.get("port", 6379)), timeout=timeout) as sock:
        sock.settimeout(timeout)
        password = cfg.get("password")
        if cfg.get("password_file"):
            with open(os.path.expanduser(cfg["password_file"])) as fh:
                password = fh.read().strip()
        if password:
            sock.sendall(_resp_command("AUTH", password))
            reply = _read_line(sock)
            if not reply.startswith(b"+OK"):
                return _result("down", f"AUTH failed: {reply[:80].decode('utf-8', 'replace')}")
        sock.sendall(_resp_command("PING"))
        reply = _read_line(sock)
    ms = (time.monotonic() - start) * 1000
    if reply != b"+PONG":
        return _result("down", f"PING answered {reply[:80].decode('utf-8', 'replace')}", ms)
    return _result("ok", "PONG", ms)


# ---------------------------------------------------------------------------
# Local disk
# ---------------------------------------------------------------------------

def disk_check(cfg: dict) -> dict:
    usage = shutil.disk_usage(os.path.expanduser(cfg["path"]))
    pct = usage.used / usage.total * 100
    free_gb = usage.free / 1024 ** 3
    detail = f"{pct:.0f}% used, {free_gb:.0f} GB free on {cfg['path']}"
    if pct >= cfg.get("down_pct", 95):
        return _result("down", detail)
    if pct >= cfg.get("degraded_pct", 85):
        return _result("degraded", detail)
    return _result("ok", detail)


# ---------------------------------------------------------------------------

CHECK_TYPES = {
    "http": http_check,
    "llm_generate": llm_generate_check,
    "mongo": mongo_check,
    "workflow_monitor": workflow_monitor_check,
    "redis": redis_check,
    "disk": disk_check,
}


def run_check(name: str, cfg: dict) -> dict:
    func = CHECK_TYPES.get(cfg.get("type", ""))
    base = {"name": name, "tier": cfg.get("tier", 2), "group": cfg.get("group", "")}
    if func is None:
        return {**base, **_result("down", f"unknown check type {cfg.get('type')!r}")}
    try:
        return {**base, **func(cfg)}
    except socket.timeout:
        return {**base, **_result("down", f"timed out after {cfg.get('timeout_s', 10)} s")}
    except urllib.error.URLError as err:
        return {**base, **_result("down", f"unreachable: {err.reason}")}
    except Exception as err:  # noqa: BLE001 - a broken check is a down check
        return {**base, **_result("down", f"{type(err).__name__}: {err}"[:300])}
