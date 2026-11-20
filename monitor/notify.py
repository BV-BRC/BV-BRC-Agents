"""State tracking, alert rules and email for the Copilot monitor.

Rules (see MonitoringSystem/PLAN.md, "Notification policy"):

* A tier 1 or 2 check that is not ``ok`` for ``alert_after_failures`` runs in a
  row is alerted once. Tier 3 waits ``tier3_alert_minutes``.
* An alerted check that is ``ok`` again is reported as recovered, with how long
  it was down.
* While anything alerted is still bad, a reminder goes out every
  ``reminder_hours``.
* Once a day after ``daily_summary_at`` (local time), a summary of every check
  and its uptime over the last 24 hours.
"""

from __future__ import annotations

import json
import smtplib
import socket
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

BAD = ("degraded", "down")


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse(ts: str | None) -> datetime | None:
    return datetime.fromisoformat(ts) if ts else None


def _duration(delta: timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours} h {minutes} min"
    return f"{hours // 24} days {hours % 24} h"


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {"checks": {}, "last_email": None, "last_daily": None}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(path)


def update_state(state: dict, results: list[dict], policy: dict, now: datetime) -> dict:
    """Fold this run's results into ``state`` and return what to tell people.

    Returns ``{"new": [...], "changed": [...], "recovered": [...], "ongoing": [...]}``;
    each entry is the result dict plus ``bad_since`` / ``down_for`` where useful.
    """
    alert_after = policy.get("alert_after_failures", 2)
    tier3_minutes = policy.get("tier3_alert_minutes", 60)
    events: dict[str, list] = {"new": [], "changed": [], "recovered": [], "ongoing": []}
    checks = state.setdefault("checks", {})

    for res in results:
        name, status = res["name"], res["status"]
        prev = checks.get(name, {})
        streak = prev.get("streak", 0) + 1 if prev.get("status") == status else 1
        entry = {
            "status": status,
            "streak": streak,
            "since": prev.get("since") if streak > 1 else _iso(now),
            "bad_since": prev.get("bad_since"),
            "alerted": prev.get("alerted", False),
            "alerted_status": prev.get("alerted_status"),
            "detail": res.get("detail", ""),
        }
        if status in BAD:
            if not entry["bad_since"]:
                entry["bad_since"] = _iso(now)
            bad_since = _parse(entry["bad_since"])
            bad_runs = prev.get("bad_runs", 0) + 1
            entry["bad_runs"] = bad_runs
            info = {**res, "bad_since": entry["bad_since"], "down_for": _duration(now - bad_since)}
            if not entry["alerted"]:
                if res.get("tier", 2) >= 3:
                    due = now - bad_since >= timedelta(minutes=tier3_minutes)
                else:
                    due = bad_runs >= alert_after
                if due:
                    entry["alerted"] = True
                    entry["alerted_status"] = status
                    events["new"].append(info)
            else:
                if status != entry["alerted_status"]:
                    entry["alerted_status"] = status
                    events["changed"].append(info)
                events["ongoing"].append(info)
        else:
            if entry["alerted"]:
                bad_since = _parse(entry["bad_since"]) or now
                events["recovered"].append({**res, "down_for": _duration(now - bad_since)})
            entry.update(bad_since=None, bad_runs=0, alerted=False, alerted_status=None)
        checks[name] = entry

    # Forget checks that were removed from the config.
    current = {r["name"] for r in results}
    for name in list(checks):
        if name not in current:
            del checks[name]
    return events


def plan_emails(state: dict, events: dict, results: list[dict], policy: dict,
                environment: str, now: datetime, history: list[dict] | None = None) -> list[dict]:
    """Decide which emails to send this run. Returns ``[{"subject", "body", "kind"}]``."""
    emails: list[dict] = []
    tag = f"[Copilot {environment}]"
    last_email = _parse(state.get("last_email"))

    if events["new"] or events["changed"] or events["recovered"]:
        parts = []
        if events["new"] or events["changed"]:
            names = ", ".join(e["name"] for e in events["new"] + events["changed"])
            parts.append(f"DOWN: {names}")
        if events["recovered"]:
            names = ", ".join(f"{e['name']} ({e['down_for']})" for e in events["recovered"])
            parts.append(f"recovered: {names}")
        emails.append({"kind": "alert", "subject": f"{tag} " + " | ".join(parts),
                       "body": format_alert(events, results, environment, now)})
    elif events["ongoing"]:
        reminder_hours = policy.get("reminder_hours", 6)
        if last_email is None or now - last_email >= timedelta(hours=reminder_hours):
            names = ", ".join(e["name"] for e in events["ongoing"])
            emails.append({"kind": "reminder", "subject": f"{tag} still down: {names}",
                           "body": format_alert(events, results, environment, now)})

    daily_at = policy.get("daily_summary_at")
    if daily_at:
        local = now.astimezone()
        hh, mm = (int(x) for x in daily_at.split(":"))
        today = local.date().isoformat()
        if (local.hour, local.minute) >= (hh, mm) and state.get("last_daily") != today:
            ok = sum(1 for r in results if r["status"] == "ok")
            emails.append({"kind": "daily",
                           "subject": f"{tag} daily: {ok}/{len(results)} ok",
                           "body": format_daily(results, history or [], environment, now)})
    return emails


def mark_sent(state: dict, emails: list[dict], now: datetime) -> None:
    for email in emails:
        if email["kind"] in ("alert", "reminder"):
            state["last_email"] = _iso(now)
        if email["kind"] == "daily":
            state["last_daily"] = now.astimezone().date().isoformat()


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _line(r: dict) -> str:
    latency = f"{r['latency_ms']} ms" if r.get("latency_ms") is not None else ""
    return f"  [T{r.get('tier', '?')}] {r['name']:<24} {r['status'].upper():<9} {latency:>8}  {r.get('detail', '')}"


def format_report(results: list[dict], environment: str, now: datetime) -> str:
    order = {"down": 0, "degraded": 1, "ok": 2}
    rows = sorted(results, key=lambda r: (order.get(r["status"], 3), r.get("tier", 9), r["name"]))
    ok = sum(1 for r in results if r["status"] == "ok")
    head = (f"Copilot health check — {environment} — "
            f"{now.astimezone().strftime('%Y-%m-%d %H:%M %Z')} (from {socket.gethostname()})\n"
            f"{ok}/{len(results)} checks ok\n")
    return head + "\n" + "\n".join(_line(r) for r in rows) + "\n"


def format_alert(events: dict, results: list[dict], environment: str, now: datetime) -> str:
    lines = []
    for e in events["new"] + events["changed"]:
        lines.append(f"DOWN      {e['name']}: {e['status']} for {e['down_for']} — {e.get('detail', '')}")
    for e in events["recovered"]:
        lines.append(f"RECOVERED {e['name']}: back to ok after {e['down_for']}")
    others = [e for e in events["ongoing"] if e not in events["changed"]]
    for e in others:
        lines.append(f"STILL     {e['name']}: {e['status']} for {e['down_for']} — {e.get('detail', '')}")
    return "\n".join(lines) + "\n\nAll checks:\n" + format_report(results, environment, now)


def uptime(history: list[dict], now: datetime, hours: int = 24) -> dict[str, float]:
    """Percent of runs in the last ``hours`` where each check was ok."""
    since = now - timedelta(hours=hours)
    counts: dict[str, list[int]] = {}
    for run in history:
        ts = _parse(run.get("timestamp"))
        if ts is None or ts < since:
            continue
        for name, res in run.get("checks", {}).items():
            c = counts.setdefault(name, [0, 0])
            c[1] += 1
            if res.get("status") == "ok":
                c[0] += 1
    return {name: 100.0 * ok / total for name, (ok, total) in counts.items() if total}


def format_daily(results: list[dict], history: list[dict], environment: str, now: datetime) -> str:
    up = uptime(history, now)
    lines = [f"Uptime over the last 24 h ({len([h for h in history if _parse(h.get('timestamp')) and _parse(h['timestamp']) >= now - timedelta(hours=24)])} runs):"]
    for r in sorted(results, key=lambda r: (r.get("tier", 9), r["name"])):
        pct = up.get(r["name"])
        lines.append(f"  [T{r.get('tier', '?')}] {r['name']:<24} {'—' if pct is None else f'{pct:5.1f}%'}")
    return "\n".join(lines) + "\n\nNow:\n" + format_report(results, environment, now)


# ---------------------------------------------------------------------------
# Sending
# ---------------------------------------------------------------------------

def send_email(subject: str, body: str, cfg: dict) -> None:
    """Send through an SMTP relay (default: the local MTA on port 25). Raises on failure."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg.get("from") or f"copilot-monitor@{socket.getfqdn()}"
    msg["To"] = ", ".join(cfg["to"])
    msg.set_content(body)
    with smtplib.SMTP(cfg.get("smtp_host", "localhost"), cfg.get("smtp_port", 25), timeout=30) as smtp:
        if cfg.get("smtp_use_tls"):
            smtp.starttls()
        if cfg.get("smtp_username"):
            smtp.login(cfg["smtp_username"], cfg.get("smtp_password", ""))
        smtp.send_message(msg)


def read_history(log_dir: Path, now: datetime, hours: int = 24) -> list[dict]:
    """Runs from this month's and last month's JSONL files within ``hours``."""
    since = now - timedelta(hours=hours)
    months = {now.strftime("%Y-%m"), (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")}
    runs: list[dict[str, Any]] = []
    for month in sorted(months):
        path = log_dir / f"check_results-{month}.jsonl"
        if not path.exists():
            continue
        with path.open() as fh:
            for line in fh:
                try:
                    run = json.loads(line)
                except ValueError:
                    continue
                ts = _parse(run.get("timestamp"))
                if ts and ts >= since:
                    runs.append(run)
    return runs
