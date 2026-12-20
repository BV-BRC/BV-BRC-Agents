# BV-BRC Agents

The orchestrator and agents behind the BV-BRC Copilot chat. A chat turn arrives
from the gateway, a router picks one of six agents, the agent works through the
request with BV-BRC tools, and the answer streams back.

```
BV-BRC website  →  gateway (BV-BRC-Copilot-API)  →  orchestrator + agents (this repo)
                                                        │
                                                        ├─ tools: bvbrc-mcp package (Solr data, workspace, groups, jobs)
                                                        ├─ GoWe: workflow submission
                                                        └─ model server (OpenAI-compatible)
```

Related repositories:

| Repository | Role |
|---|---|
| [BV-BRC-Copilot-API](https://github.com/BV-BRC/BV-BRC-Copilot-API) | Gateway: authentication, sessions, SSE to the browser, job monitoring |
| [BV-BRC-MCP](https://github.com/BV-BRC/BV-BRC-MCP) | The `bvbrc-mcp` package: the tools the agents call, and the MCP server for outside clients |
| [BV-BRC-Web](https://github.com/BV-BRC/BV-BRC-Web) | The website, including the chat interface |
| [GoWe](https://github.com/wilke/GoWe) | The workflow engine jobs are submitted to |

## The agents

All six run inside the orchestrator process and share one toolbox. Each has its
own system prompt; the router chooses by the kind of request.

| Agent | Handles |
|---|---|
| `data` | Questions answered from BV-BRC data collections (genomes, features, AMR, ...) |
| `workspace` | Browsing and reading the user's workspace files; job status |
| `service` | Running analysis services: picks the workflow, fills its inputs, submits |
| `analysis` | Reading and explaining the results of finished jobs |
| `helpdesk` | How-to questions, documentation, literature |
| `planning` | Requests that need several steps across agents |

Jobs and group changes are never made silently. In Plan mode (the default) the
agent prepares the action and the user is asked Yes / No; Execute mode lets a
single job or a new group go straight through. The check is in code
(`shared/tools/__init__.py`), not left to the model.

## Requirements

- Python 3.11
- The `bvbrc-mcp` package (installed by `setup.sh`)
- An OpenAI-compatible model server; its host must be listed under
  `llm_allowed_hosts` in `orchestrator/config/agents.yaml`
- A GoWe server
- A secret shared with the gateway

No BV-BRC operator token is needed: every call runs with the signed-in user's
token, sent by the gateway.

## Set up and run

```bash
git clone https://github.com/BV-BRC/BV-BRC-Agents.git bvbrc-agents
cd bvbrc-agents
./setup.sh
```

The scripts and documents expect the folder to be named `bvbrc-agents`.
`setup.sh` creates `orchestrator/orchestrator_env` and installs the orchestrator
and `bvbrc-mcp`. By default it installs a `bvbrc-mcp` checkout next to this
repository in editable mode; for a deployment, pin a release:

```bash
BVBRC_MCP_SOURCE="bvbrc-mcp[pdf] @ git+https://github.com/BV-BRC/BV-BRC-MCP@v0.1.0" ./setup.sh
```

Create the shared secret and start the orchestrator:

```bash
(umask 077; openssl rand -hex 32 > ~/.copilot_internal_key)

cd orchestrator
GOWE_URL=http://<gowe host>:<port> ./scripts/start_orchestrator.sh --port 9100
curl -s http://127.0.0.1:9100/health
```

The orchestrator refuses to start without the secret or a GoWe address.
`STARTUP.md` has more on starting and stopping, including the optional model
admission proxy. `deploy/bvbrc-alpha/README.md` is a full production install
(orchestrator, gateway and MCP server under pm2).

## Configuration

| Setting | Where | Meaning |
|---|---|---|
| Shared secret | `COPILOT_INTERNAL_KEY`, or the file in `COPILOT_INTERNAL_KEY_FILE`, or `~/.copilot_internal_key` | Every request except `GET /health` must carry it in `X-Copilot-Internal-Key`. The gateway reads the same key. |
| GoWe server | `GOWE_URL`, or `orchestrator.gowe_url` in `agents.yaml` | Where jobs are submitted. The gateway's job monitor must point at the same server. |
| Routing model | `orchestrator.routing_model`, `routing_base_url` in `agents.yaml` | The model that picks the agent. Independent of the model the user chose. |
| Allowed model hosts | `orchestrator.llm_allowed_hosts` in `agents.yaml` | A request naming a model server outside this list is refused. |
| Agents | `agents` in `agents.yaml` | Per-agent time limit (300 s) and options. |
| Model defaults | `config/llm.yaml` | Used only when a request carries no model of its own. |
| Admission proxy | `LLM_ADMISSION_URL` | Optional: send all model calls through `llm_admission/` to limit how many run at once. |
| Log folder | `ORCHESTRATOR_LOG_DIR` | Default `logs/orchestrator-<port>.log`. |

The chat model is chosen per request: the gateway sends its address, key and
token limit with each turn.

## HTTP interface

| Method | Path | Purpose |
|---|---|---|
| POST | `/orchestrate/stream` | Run one turn; events stream back as SSE. Used by the gateway. |
| POST | `/orchestrate` | The same, as one JSON answer. |
| GET | `/health` | Orchestrator and agent status. No secret needed. |
| GET | `/agents` | The registered agents. |

The orchestrator is meant to be reached by the gateway only. Do not expose its
port publicly.

## Layout

| Path | Contents |
|---|---|
| `orchestrator/` | The server: routing, running agents and plan steps, events, attached documents, final answer. Tests in `orchestrator/tests/`. |
| `agents/` | The six agents: prompts and agent-specific logic. |
| `shared/` | What every agent uses: the tool dispatcher and its checks, the agent loop, prompt skills, progress steps, context budget, usage counts. |
| `config/` | Model defaults. |
| `llm_admission/` | Optional proxy that limits concurrent model calls. |
| `monitor/` | Health monitor for a deployment (see `monitor/README.md`). |
| `deploy/bvbrc-alpha/` | Production install guide and pm2 entry. |
| `scripts/` | Stress test and other development scripts. |

## Tests

```bash
cd orchestrator
source orchestrator_env/bin/activate
pytest                                   # orchestrator and shared code
cd .. && pytest agents/service_agent/tests monitor/tests
```

The tests use a mocked model and need no network.
