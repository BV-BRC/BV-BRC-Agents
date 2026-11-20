# Copilot health monitor

Checks every part of a Copilot stack every few minutes and emails when something goes down or comes
back. Plan and reasoning: `Agents/MonitoringSystem/PLAN.md`.

| File | What |
|---|---|
| `monitor.py` | entry point (cron) |
| `checks.py` | check types: `http`, `llm_generate`, `mongo`, `workflow_monitor`, `redis`, `disk` |
| `notify.py` | state, alert rules, email |
| `configs/alpha.yaml` | the alpha setup on elm, checked from ash |
| `configs/production.example.yaml` | template for production: copy to `production.yaml`, fill in, add a cron line |
| `tests/` | `make check-monitor` |

Needs Python 3.11 with `pyyaml` and `pymongo` (miniforge's `python3` on ash has both). Redis is
spoken over a plain socket.

## Running it

```bash
PY=/home/ac.cucinell/miniforge3/bin/python3
cd ~/bvbrc-dev/Copilot/Agents/bvbrc-agents/monitor
$PY monitor.py --config configs/alpha.yaml --dry-run     # print, send nothing, change nothing
$PY monitor.py --config configs/alpha.yaml --once gowe
$PY monitor.py --config configs/alpha.yaml --test-email
```

Cron on ash (`crontab -l`):

```
*/5 * * * * /home/ac.cucinell/miniforge3/bin/python3 /home/ac.cucinell/bvbrc-dev/Copilot/Agents/bvbrc-agents/monitor/monitor.py --config /home/ac.cucinell/bvbrc-dev/Copilot/Agents/bvbrc-agents/monitor/configs/alpha.yaml >> /home/ac.cucinell/bvbrc-dev/Copilot/Agents/logs/monitor/alpha/cron.log 2>&1
```

Each setup has its own config, cron line, state and log folder, so each sends its own emails
(`[Copilot alpha] …`, later `[Copilot production] …`). Secrets are files in
`~/.config/copilot-monitor/<setup>/` (folders 700, files 600), never in a config.

Output, in `Agents/logs/monitor/<setup>/`: `cron.log` (one line per run), `check_results-YYYY-MM.jsonl` (every
result), `state.json` (what has been alerted). Delete `state.json` to forget all alerts.

To pause: comment out the cron line. To silence one check: `enabled: false` in the config.

## When to expect email

- A tier 1 or 2 check not ok on **2 runs in a row** (10 min) → one "DOWN" email.
- It comes back → "recovered", with how long it was down.
- Still down → a reminder every 6 h.
- Tier 3 (dev stack, BV-BRC services, disk) → only after an hour down.
- 08:00 daily summary with each check's uptime over the last 24 h.

A failed email is written to `cron.log`; the next run sends a reminder instead.

## What an alert means, and the first thing to look at

| Check | First look |
|---|---|
| `gateway_live`, `gateway_ready` | elm: `pm2 status` (as `svcbvbrc`), gateway logs; `_ready` alone failing = MongoDB (or Redis, once the gateway checks it) |
| `orchestrator` | elm: `curl -s http://127.0.0.1:9100/health`; `/disks/p3/copilot-alpha/logs/orchestrator-9100.log` |
| `gowe` | `curl -s http://elm.cels.anl.gov:7000/api/v1/health`; pm2 app `gowe-server` |
| `workflow_monitor` | active job watches not polled for 10 min: the gateway's Bull poller died (restart the gateway) or GoWe stopped answering it |
| `llm_models`, `llm_generate` | `curl http://mango.cels.anl.gov:8008/v1/models`; `llm_generate` alone failing = the model server is hung |
| `ragstack_*` | helpdesk / literature searches fail; not ours to restart |
| `solr_api`, `workspace` | BV-BRC itself; data / workspace tools fail |

## Production

Copy `configs/production.example.yaml` to `configs/production.yaml`, fill in the placeholders, run it
with `--dry-run`, then add a second cron line pointing at it (log to `logs/monitor/production/`).
