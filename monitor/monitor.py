#!/usr/bin/env python3
"""Copilot health monitor. Run from cron every few minutes.

    python monitor.py --config configs/ash.yaml             # normal run (cron)
    python monitor.py --config configs/ash.yaml --dry-run   # print only: no email, no state, no log
    python monitor.py --config configs/ash.yaml --once gowe_dev
    python monitor.py --config configs/ash.yaml --test-email

Exit codes: 0 all ok, 1 a tier 1 check is not ok, 2 only tier 2/3 problems.
Plan: Agents/MonitoringSystem/PLAN.md.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import notify  # noqa: E402
from checks import run_check  # noqa: E402


def load_config(path: str) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    defaults = cfg.get("defaults", {})
    checks = {}
    for name, check in (cfg.get("checks") or {}).items():
        merged = {**defaults, **(check or {})}
        if merged.get("enabled", True):
            checks[name] = merged
    cfg["checks"] = checks
    return cfg


def run_all(checks: dict, workers: int = 8) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {name: pool.submit(run_check, name, c) for name, c in checks.items()}
        return [futures[name].result() for name in checks]


def exit_code(results: list[dict]) -> int:
    bad = [r for r in results if r["status"] != "ok"]
    if any(r.get("tier", 2) <= 1 for r in bad):
        return 1
    return 2 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the report and planned emails; change nothing")
    ap.add_argument("--once", metavar="NAME", help="run one check and print it")
    ap.add_argument("--test-email", action="store_true", help="send one test email and exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    environment = cfg.get("environment", "unknown")
    email_cfg = cfg.get("email", {})
    paths = cfg.get("paths", {})
    state_path = Path(paths.get("state", "state.json")).expanduser()
    log_dir = Path(paths.get("log_dir", ".")).expanduser()
    now = datetime.now(timezone.utc)

    if args.test_email:
        notify.send_email(f"[Copilot {environment}] monitor test email",
                          "The Copilot monitor can send email from this host.\n", email_cfg)
        print("sent to", ", ".join(email_cfg.get("to", [])))
        return 0

    if args.once:
        if args.once not in cfg["checks"]:
            print(f"no check named {args.once!r}; have: {', '.join(cfg['checks'])}", file=sys.stderr)
            return 2
        res = run_check(args.once, cfg["checks"][args.once])
        print(json.dumps(res, indent=2))
        return exit_code([res])

    # One run at a time: a hung check must not stack up cron runs.
    lock_path = state_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = open(lock_path, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"{now.isoformat()} another run is still going; skipping", file=sys.stderr)
        return 0

    results = run_all(cfg["checks"])
    policy = cfg.get("policy", {})
    state = notify.load_state(state_path)
    events = notify.update_state(state, results, policy, now)
    history = notify.read_history(log_dir, now)
    emails = notify.plan_emails(state, events, results, policy, environment, now, history)

    report = notify.format_report(results, environment, now)
    if args.dry_run:
        print(report)
        for e in emails:
            print(f"--- would send ({e['kind']}): {e['subject']}\n{e['body']}")
        return exit_code(results)

    sent = []
    if email_cfg.get("enabled", True):
        for e in emails:
            try:
                notify.send_email(e["subject"], e["body"], email_cfg)
                sent.append(e)
            except Exception as err:  # noqa: BLE001 - log and keep the run's record
                print(f"{now.isoformat()} email failed ({e['subject']}): {err}", file=sys.stderr)
    notify.mark_sent(state, sent, now)
    notify.save_state(state_path, state)

    log_dir.mkdir(parents=True, exist_ok=True)
    line = {
        "timestamp": now.isoformat(timespec="seconds"),
        "environment": environment,
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "total": len(results),
        "checks": {r["name"]: {k: r[k] for k in ("status", "tier", "latency_ms", "detail")} for r in results},
        "emails": [e["subject"] for e in sent],
    }
    with (log_dir / f"check_results-{now.strftime('%Y-%m')}.jsonl").open("a") as fh:
        fh.write(json.dumps(line) + "\n")

    bad = [r for r in results if r["status"] != "ok"]
    summary = f"{line['ok']}/{line['total']} ok"
    if bad:
        summary += " — " + ", ".join(f"{r['name']}={r['status']}" for r in bad)
    if sent:
        summary += " — emailed: " + "; ".join(e["subject"] for e in sent)
    print(f"{now.astimezone().strftime('%Y-%m-%d %H:%M:%S')} {summary}")
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
