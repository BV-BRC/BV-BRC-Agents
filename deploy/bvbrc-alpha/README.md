# Copilot alpha on elm: orchestrator, gateway, MCP server

Host `elm`, account `svcbvbrc` (the same account that runs GoWe under pm2; GoWe's
own setup is in `GoWe/deploy/bvbrc-alpha/`). Run everything as `svcbvbrc` unless
a step says otherwise. Written 2026-10-29 from the first install.

## What runs where

| Process | pm2 app | Listens on | Reached by |
|---|---|---|---|
| GoWe | `gowe-server` (+ `gowe-backup`) | `0.0.0.0:7000` | the three below via `127.0.0.1:7000`; ash and holly (dev, public test) via `elm.cels.anl.gov:7000` |
| Orchestrator | `copilot-orchestrator` | `127.0.0.1:9100` | the gateway only |
| Gateway | `copilot-gateway` | `0.0.0.0:7132` | nginx for `www.bv-brc.org/copilot-api/` |
| MCP server | `bvbrc-mcp` | `127.0.0.1:12010` | nginx for `www.bv-brc.org/mcp` |

```
/disks/p3/copilot-alpha/                  H
  bvbrc-agents/                           orchestrator code
    orchestrator/orchestrator_env/        orchestrator Python environment
  BV-BRC-Copilot-API/                     gateway code, config.json, mongodb_config.json
  logs/                                   orchestrator and gateway logs
/disks/p3/mcp-alpha/                      M
  bvbrc-mcp/                              the tool package at its release tag
  venv/                                   MCP server Python environment
  config.json, jwt.key, data/, logs/      MCP server settings, signing key, OAuth clients, logs
/disks/p3/GoWeServer/copilot_internal_key shared secret between gateway and orchestrator
conda env copilot_env                     provides Python 3.11 for both environments
```

Not used by this setup: `copilot-alpha/BV-BRC-Copilot-API.old`, `.broken` and the
`venv -> ../copilot/venv` link (an earlier install).

Versions:

| Repo | Version |
|---|---|
| `bvbrc-agents` | `0595a61` (branch `alpha-hardening`) |
| `BV-BRC-Copilot-API` | `c1404267` (branch `alpha-hardening`) |
| `bvbrc-mcp` | tag `v0.1.0` (`00af6b8`) |

No operator BV-BRC token is needed anywhere: every call runs with the signed-in
user's token.

Shorthands used below (set them in every new shell):

```bash
H=/disks/p3/copilot-alpha
M=/disks/p3/mcp-alpha
K=/disks/p3/GoWeServer/copilot_internal_key
```

## 1. Before you start

- **Python 3.11.** Both packages need Python 3.11 or newer; elm's own `python3`
  is 3.10. The conda environment `copilot_env` provides 3.11. The two Python
  environments below are built from it, so **keep `copilot_env`**: if it is
  removed or rebuilt, re-create both environments (section 3) and reinstall.
  Never install packages into `copilot_env` itself, and never into the old
  `/disks/p3/copilot/venv`.
- **Redis** runs on elm and needs a password. Pick a database number nothing
  else uses:
  ```bash
  redis-cli -a '<password>' ping            # PONG
  redis-cli -a '<password>' info keyspace   # db numbers already in use
  ```
- **MongoDB:** the production database the gateway will use, and a user and
  password for it.
- **Node** 18 or newer (`node --version`), and **pm2** (`pm2 --version`).
- **Nothing else on the ports:**
  ```bash
  pm2 status
  ss -tlnp | grep -E ':(7000|9100|7132|12010) '    # only 7000 (GoWe)
  ```
- **Network:**
  ```bash
  curl -s http://127.0.0.1:7000/api/v1/health | head -c 60; echo                    # "status":"ok" … "healthy"
  curl -s -o /dev/null -w '%{http_code}\n' http://mango.cels.anl.gov:8008/v1/models  # 200
  curl -s -o /dev/null -w '%{http_code}\n' https://user.patricbrc.org/public_key      # 200
  ```

## 2. Get the code

```bash
mkdir -p $H/logs $M && cd $H
git clone -b alpha-hardening https://github.com/BV-BRC/BV-BRC-Agents.git bvbrc-agents
git -C bvbrc-agents checkout --detach 0595a61
git clone -b alpha-hardening https://github.com/cucinellclark/BV-BRC-Copilot-API.git
git -C BV-BRC-Copilot-API checkout --detach c1404267
cd $M && git clone -b v0.1.0 https://github.com/BV-BRC/BV-BRC-MCP.git bvbrc-mcp

for r in $H/bvbrc-agents $H/BV-BRC-Copilot-API $M/bvbrc-mcp; do echo "$r $(git -C $r log --oneline -1)"; done
```

`--detach` pins each checkout to that exact commit ("detached HEAD" is expected).

## 3. Python environments

```bash
conda activate copilot_env
PY=$(which python); $PY --version                       # Python 3.11.x
$PY -m venv $H/bvbrc-agents/orchestrator/orchestrator_env
$PY -m venv $M/venv

# orchestrator: its package + bvbrc-mcp with PDF support (setup.sh reuses the environment above)
cd $H/bvbrc-agents && BVBRC_MCP_SOURCE="$M/bvbrc-mcp[pdf]" ./setup.sh
#   ends with: "bvbrc-mcp 0.1.0 - 29 tools"

# MCP server: bvbrc-mcp with the server extras
$M/venv/bin/pip install -q --upgrade pip
$M/venv/bin/pip install -q "$M/bvbrc-mcp[server]"
$M/venv/bin/python -c "import bvbrc_mcp; print(bvbrc_mcp.__version__, len(bvbrc_mcp.TOOLS))"   # 0.1.0 29
```

## 4. Orchestrator

```bash
[ -f $K ] || (umask 077; openssl rand -hex 32 > $K)
ls -l $K                                                # -rw------- svcbvbrc

cd $H/bvbrc-agents
COPILOT_HOME=$H COPILOT_INTERNAL_KEY_FILE=$K pm2 start deploy/bvbrc-alpha/ecosystem.config.js
sleep 15
curl -s http://127.0.0.1:9100/health | head -c 150; echo     # "status":"ok", 6 agents healthy
grep "GoWe server:" $H/logs/orchestrator-9100.log | tail -1     # http://127.0.0.1:7000
```

- It uses the checked-in `orchestrator/config/agents.yaml`. Its `gowe_url` is
  dev's; the pm2 entry overrides it with `GOWE_URL=http://127.0.0.1:7000`.
  Routing uses `Qwen3.8-27B` on `mango:8008`; `llm_allowed_hosts` lists the model
  servers a chat may use.
- pm2 keeps the variables given on the start command (`COPILOT_INTERNAL_KEY_FILE`).
  After a `pm2 delete copilot-orchestrator`, start it again with the same line.
- It refuses to start without the key file or a GoWe URL:
  `pm2 logs copilot-orchestrator --lines 40 --nostream`.

## 5. Gateway

```bash
cd $H/BV-BRC-Copilot-API
npm ci --omit=dev
cp config.example.json config.json
cp mongodb_config.example.json mongodb_config.json
```

Edit `config.json`:

- `http_port`: `7132`.
- `deployment`: `"alpha"` (already set): which `modelList` rows this gateway
  lists and starts on (see "The model list").
- `redis`: `host` `127.0.0.1`, `port` `6379`, `password`, and an unused `db`.
- `orchestrator`: `url` `http://127.0.0.1:9100` (already set), and add
  `"internal_key_file": "/disks/p3/GoWeServer/copilot_internal_key"`.
- `workflow_monitor.gowe_url`: `http://127.0.0.1:7000` (already set).
- Optional `api_url`: the address it listens on (default every interface). If
  nginx runs on elm, set `"api_url": "127.0.0.1"`; otherwise keep the default and
  allow port 7132 only from the nginx host.

Edit `mongodb_config.json`: `mongoDBUrl` (with user and password) and `database`.

```bash
chmod 600 config.json mongodb_config.json
COPILOT_HOME=$H pm2 start copilot.ecosystem.config.js
sleep 10
curl -s http://127.0.0.1:7132/copilot-api/health/ready | head -c 150; echo   # "status":"ready", mongodb healthy
pm2 logs copilot-gateway --lines 40 --nostream
#   "Orchestrator is healthy (6/6 agents)"
#   "Workflow monitor service initialized" … goweUrl http://127.0.0.1:7000
```

It refuses to start without `orchestrator.url` or `workflow_monitor.gowe_url`.

### The model list

The model dropdown and every chat turn read `modelList` in that database. The
older production Copilot reads the same collection and only knows `active` and
`is_default`, so alpha's rows are marked with two extra fields that only this
gateway reads (`services/modelSelection.js`):

- `deployments: ["alpha"]`: the row is listed on a gateway whose `config.json`
  says `"deployment": "alpha"`, whatever `active` says. A row with
  `deployments` that does not name alpha is hidden here.
- `default_for: ["alpha"]`: alpha starts on this row.

A row without `deployments` is listed when `active: true`, as before. So alpha's
row can be `active: false` (hidden from production) and still be alpha's
default, and the production rows keep `active` / `is_default` untouched.

The row for the model dev uses (`endpoint` ends at `/v1`: the client adds
`/chat/completions` itself), alpha only:

```js
db.modelList.updateOne({model: "Qwen3.8-27B"},
  {$set: {active: false, is_default: false, deployments: ["alpha"], default_for: ["alpha"]}})
// or, on a database without it:
db.modelList.insertOne({
  model: "Qwen3.8-27B",
  endpoint: "http://mango.cels.anl.gov:8008/v1",
  apiKey: "EMPTY",
  queryType: "request",
  model_type: "chat",
  active: false,
  priority: 0,
  max_tokens: 40000,
  supports_image: true,
  is_default: false,
  deployments: ["alpha"],
  default_for: ["alpha"]
})
```

Hide the production rows from alpha without changing them for production (their
`endpoint` ends in `/v1/chat/completions` and `max_tokens` is 1000000, so they
do not work with this stack):

```js
db.modelList.updateMany({model: /Llama-4-Scout/}, {$set: {deployments: ["production"]}})
```

Check what alpha lists: the gateway log shows a `[models] … not listed` warning
when a turn names a hidden row (it then uses alpha's default), and

```bash
TOKEN=...   # a BV-BRC token
curl -s -X POST -H "Authorization: $TOKEN" http://127.0.0.1:7132/copilot-api/db/get-model-list
```

Changes to `modelList` need no restart; users get them on their next page load.

A model on a new host also needs that host in `llm_allowed_hosts`
(`orchestrator/config/agents.yaml`) and an orchestrator restart.

## 6. MCP server

```bash
mkdir -p $M/logs $M/data
cp $M/bvbrc-mcp/config.example.json $M/config.json
(umask 077; openssl rand -hex 32 > $M/jwt.key)
cd $M/bvbrc-mcp && BVBRC_MCP_HOME=$M pm2 start deploy/ecosystem.config.js
sleep 5
curl -s -i http://127.0.0.1:12010/ | head -1      # HTTP/1.1 401 Unauthorized = running, asks for sign-in
```

- `config.json` defaults are right for elm: `gowe_url` `http://localhost:7000`,
  `public_url` `https://www.bv-brc.org/mcp`, `port` `12010`, `mcp_path` `/`, the
  ChatGPT and Claude callback URLs.
- `jwt.key` keeps clients signed in across restarts; `data/oauth_clients.json`
  holds registered clients. Keep both.
- If nginx runs on another host, set `"host": "0.0.0.0"` and allow port 12010
  only from that host.

## 7. Survive a reboot

The boot unit `pm2-svcbvbrc.service` already exists from GoWe's setup. Save the
app list:

```bash
pm2 save
pm2 status     # gowe-server, gowe-backup, copilot-orchestrator, copilot-gateway, bvbrc-mcp
```

Run `pm2 save` again whenever an app is added, deleted or re-created.

## 8. nginx on www.bv-brc.org

Gateway (it serves everything under `/copilot-api/` itself, so no path rewrite):

```nginx
location /copilot-api/ {
    proxy_pass http://elm.cels.anl.gov:7132;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_buffering off;          # chat answers stream; the gateway also sends X-Accel-Buffering: no
    proxy_read_timeout 660s;      # a chat turn may take up to 600 s
    client_max_body_size 50m;     # attachments; the gateway accepts 50 MB bodies
}
```

MCP server: `/mcp/` plus OAuth discovery addresses at the top level of the site
(`/.well-known/...`); the exact blocks are in `bvbrc-mcp/DEPLOYMENT.md`, with
`proxy_pass http://elm.cels.anl.gov:12010/`.

## 9. Website

In the production website's `p3-web.conf`:

```json
"copilotApiURL": "https://www.bv-brc.org/copilot-api/chatbrc",
"copilotDbURL": "https://www.bv-brc.org/copilot-api/db",
```

## 10. Check it

In a browser, signed in, one new chat each:

- a greeting; a data question; "list my home folder"; a helpdesk question
- a Plan-mode job: answer No, then Yes. The job must appear in elm's GoWe and the
  "job finished" message must arrive
- Stop in the middle of an answer; reload the page (sessions and cards are still there)

`grep LLM_USAGE $H/logs/orchestrator-9100.log` shows one line per turn.

## Updating

```bash
cd $H/bvbrc-agents && git fetch && git checkout --detach <commit or tag>
pm2 restart copilot-orchestrator

cd $H/BV-BRC-Copilot-API && git fetch && git checkout --detach <commit or tag>
npm ci --omit=dev               # only if package-lock.json changed
pm2 restart copilot-gateway

# a new bvbrc-mcp release: both environments
cd $M/bvbrc-mcp && git fetch --tags && git checkout <tag>
$H/bvbrc-agents/orchestrator/orchestrator_env/bin/pip install -q "$M/bvbrc-mcp[pdf]"
$M/venv/bin/pip install -q "$M/bvbrc-mcp[server]"
pm2 restart copilot-orchestrator bvbrc-mcp
```

`pm2 restart` keeps the arguments and variables of the first start. After
changing an `ecosystem.config.js`: `pm2 delete <app>`, start it again with the
command from its section (the orchestrator's needs `COPILOT_INTERNAL_KEY_FILE=$K`),
then `pm2 save`.

Rollback: check out the previous commit or tag, reinstall if it was `bvbrc-mcp`,
restart.

## Logs

| What | Where |
|---|---|
| Orchestrator (application log, rotates itself) | `$H/logs/orchestrator-9100.log` |
| Orchestrator (start-up errors) | `$H/logs/copilot-orchestrator.{out,err}.log` |
| Gateway | `$H/logs/copilot-gateway.{out,err}.log` |
| MCP server | `$M/logs/bvbrc-mcp.{out,err}.log` |
| GoWe | `/disks/p3/GoWeServer/logs/` |

pm2 logs are rotated by `pm2-logrotate` (installed with GoWe).

## When something is wrong

| Symptom | Look at |
|---|---|
| Orchestrator `errored` in `pm2 status` | `pm2 logs copilot-orchestrator --lines 40 --nostream`: missing key file, no GoWe URL, port 9100 taken |
| Gateway health shows MongoDB unhealthy | `mongodb_config.json` URL, user, password; `nc -zv <host> <port>` from elm |
| Gateway log says the orchestrator rejects it (401) | the gateway and orchestrator read different key files: `internal_key_file` in `config.json` vs `COPILOT_INTERNAL_KEY_FILE` |
| Every chat turn fails with a model error | the `modelList` row: `endpoint` must end at `/v1`, host in `llm_allowed_hosts` |
| Jobs submit but never report finished | `workflow_monitor.gowe_url` must be the GoWe the orchestrator submits to (`127.0.0.1:7000`) |
| MCP clients signed out after a restart | `jwt.key` missing or changed |
