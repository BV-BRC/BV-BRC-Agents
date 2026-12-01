"""FastAPI HTTP server exposing the orchestrator to the Copilot API gateway.

Phase 3 of the orchestrator implementation. This module provides:
  - POST /orchestrate       — Run orchestration, return final OrchestratorResponse
  - POST /orchestrate/stream — Run orchestration, stream Event objects as SSE
  - GET  /health            — Health check with agent status
  - GET  /agents            — Agent catalog for inspection

The existing Node.js Copilot API calls this Python service instead of
calling agents directly.

Usage:
    python -m orchestrator.server
    python -m orchestrator.server --port 9000 --config config/agents.yaml
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from orchestrator.config import OrchestratorConfig
from orchestrator.events.events import Event, EventType
from orchestrator.events.stream import collect_events
from orchestrator.internal_auth import (
    INTERNAL_KEY_HEADER,
    UNAUTHENTICATED_PATHS,
    internal_key_matches,
    llm_host_allowed,
    load_internal_key,
)
from orchestrator.llm.client import LLMClient
from orchestrator.llm.config import LLMConfig
from orchestrator.router.models import build_routing_extra_body
from orchestrator.models import OrchestratorRequest, OrchestratorResponse
from orchestrator.orchestrate import orchestrate, orchestrate_to_response
from orchestrator.registry.agent_registry import AgentRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Application state (set during lifespan)
# ---------------------------------------------------------------------------


class AppState:
    """Holds shared application state initialized at startup."""

    registry: AgentRegistry | None = None
    routing_llm: LLMClient | None = None  # Separate (faster) client for routing
    config: OrchestratorConfig | None = None
    ready: bool = False
    startup_time: float = 0.0
    internal_key: str | None = None  # Shared secret the gateway must send

    # Cache of LLMClient instances keyed by (base_url, api_key, model,
    # max_tokens). Avoids creating a new AsyncOpenAI client (and TLS
    # handshake) for every request. Every request must supply a complete
    # llm_override — see _resolve_llm; the orchestrator holds no default
    # user-facing LLM client.
    llm_cache: dict[tuple[str, str, str, int], LLMClient] | None = None
    LLM_CACHE_MAX: int = 16


_state = AppState()


# ---------------------------------------------------------------------------
# Auth token resolution
# ---------------------------------------------------------------------------


def _resolve_auth_token(
    body_token: str | None,
    authorization: str | None,
) -> str:
    """Return the caller's BV-BRC token, or raise 401.

    Priority: request body > Authorization header. There is deliberately no
    server-side default: a request without a token used to run every tool
    as whoever owned auth_token.txt / BV_BRC_AUTH_TOKEN on this host.
    """
    if body_token:
        return body_token

    if authorization:
        if authorization.startswith("Bearer "):
            authorization = authorization[7:]
        if authorization.strip():
            return authorization

    raise HTTPException(
        status_code=401,
        detail="A BV-BRC auth token is required (auth_token or Authorization header).",
    )


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


def _build_lifespan(
    config_path: str | None = None,
):
    """Build a lifespan context manager with the given config path."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """FastAPI lifespan: initialize registry and LLM on startup, clean up on shutdown."""
        startup_start = time.monotonic()

        # --- Load configuration ---
        if config_path:
            config = OrchestratorConfig.from_yaml(config_path)
        else:
            config = OrchestratorConfig.from_defaults()
        _state.config = config

        # --- Gateway shared secret (required) ---
        _state.internal_key = load_internal_key()
        if not _state.internal_key:
            raise RuntimeError(
                "No gateway shared secret found. Set COPILOT_INTERNAL_KEY or "
                "create ~/.copilot_internal_key (chmod 600) with the same "
                "value the gateway uses. See orchestrator/internal_auth.py."
            )
        # --- GoWe server (required) ---
        if not config.gowe_url.strip():
            raise RuntimeError(
                "No GoWe server configured. Set orchestrator.gowe_url in "
                "agents.yaml or the GOWE_URL environment variable."
            )
        from shared.agent_dispatch import set_gowe_url
        set_gowe_url(config.gowe_url)
        logger.info("GoWe server: %s", config.gowe_url)
        # modpipe API for the pipeline builder (optional; prototype).
        from shared.agent_dispatch import set_modpipe_url
        set_modpipe_url(config.modpipe_url)
        if config.modpipe_url.strip():
            logger.info("modpipe API: %s", config.modpipe_url)

        if not config.llm_allowed_hosts:
            logger.warning(
                "orchestrator.llm_allowed_hosts is empty — every request's "
                "llm_override will be rejected."
            )

        # --- Initialize per-request LLM client cache ---
        # The orchestrator does not maintain a default user-facing LLM
        # client. Every request must supply a complete `llm_override`
        # (base_url + api_key + model), enforced by _resolve_llm below.
        # This cache holds per-endpoint clients across requests so that
        # AsyncOpenAI / TLS handshakes are not repeated.
        _state.llm_cache = {}

        # --- Initialize routing LLM client ---
        # Routing is an internal JSON classification task and always uses
        # this dedicated model, independent of the user's model selection.
        # All three routing_* fields are required in agents.yaml.
        #
        # LLM_ADMISSION_URL override: when the admission proxy is running
        # on holly, route all LLM traffic through it instead of directly
        # to the upstream vLLM. Unset the env var to bypass the proxy.
        routing_base_url = config.routing_base_url
        admission_url = os.environ.get("LLM_ADMISSION_URL", "").strip()
        if admission_url:
            logger.info(
                "LLM admission proxy enabled: routing LLM base_url "
                f"rewritten from {routing_base_url} to {admission_url}"
            )
            routing_base_url = admission_url

        routing_extra_body = build_routing_extra_body(
            disable_thinking=config.routing_disable_thinking,
            structured_output=config.routing_structured_output,
        )
        routing_config = LLMConfig(
            base_url=routing_base_url,
            api_key=config.routing_api_key,
            model=config.routing_model,
            temperature=0.0,
            max_tokens=config.routing_max_tokens,
            timeout_seconds=config.llm_timeout_seconds,
            extra_body=routing_extra_body or None,
        )
        _state.routing_llm = LLMClient(routing_config)
        logger.info(
            f"Routing LLM client initialized: {routing_config.model} "
            f"@ {routing_config.base_url} "
            f"max_tokens={routing_config.max_tokens} "
            f"thinking={'off' if config.routing_disable_thinking else 'on'} "
            f"structured_output={config.routing_structured_output}"
        )

        # --- Initialize registry and discover agents ---
        _state.registry = AgentRegistry(config)

        logger.info("Starting agent discovery...")
        discovery_results: list[str] = []
        async for event in _state.registry.discover_all():
            if event.type == EventType.DISCOVERY_AGENT:
                agent = event.data.get("agent", "?")
                tools = event.data.get("tool_count", 0)
                discovery_results.append(f"{agent}({tools} tools)")
                logger.info(f"Discovered agent: {agent} with {tools} tools")
            elif event.type == EventType.ORCHESTRATOR_ERROR:
                logger.error(f"Discovery error: {event.data.get('error', '?')}")
            elif event.type == EventType.DISCOVERY_DONE:
                healthy = event.data.get("healthy", 0)
                total = event.data.get("total", 0)
                logger.info(f"Discovery complete: {healthy}/{total} agents healthy")

        # Start periodic health checks
        await _state.registry.start_health_checks()

        elapsed = round((time.monotonic() - startup_start) * 1000, 1)
        _state.startup_time = time.time()
        _state.ready = True
        logger.info(
            f"Orchestrator ready in {elapsed}ms. "
            f"Agents: {', '.join(discovery_results) or 'none'}"
        )

        yield  # --- Server is running ---

        # --- Shutdown ---
        logger.info("Shutting down orchestrator...")
        _state.ready = False

        if _state.registry:
            await _state.registry.shutdown()
        # Close all cached LLM clients
        if _state.llm_cache:
            for cached_client in _state.llm_cache.values():
                await cached_client.close()
            _state.llm_cache.clear()
        if _state.routing_llm:
            await _state.routing_llm.close()

        logger.info("Orchestrator shut down.")

    return lifespan


# ---------------------------------------------------------------------------
# FastAPI application factory
# ---------------------------------------------------------------------------


def create_app(config_path: str | None = None) -> FastAPI:
    """Create the FastAPI application.

    Args:
        config_path: Path to agents.yaml. If None, uses default location.

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="BV-BRC Copilot Orchestrator",
        description=(
            "Multi-agent orchestrator for the BV-BRC Copilot. "
            "Routes user requests to specialized agents (Data, Service), "
            "executes them via MCP, and synthesizes unified responses."
        ),
        version="0.1.0",
        lifespan=_build_lifespan(config_path),
    )

    @app.middleware("http")
    async def require_internal_key(request: Request, call_next):
        """Reject callers that do not present the gateway shared secret."""
        if request.url.path in UNAUTHENTICATED_PATHS:
            return await call_next(request)
        if not internal_key_matches(
            _state.internal_key, request.headers.get(INTERNAL_KEY_HEADER)
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid internal key."},
            )
        return await call_next(request)

    # --- Register routes ---

    def _resolve_llm(request: OrchestratorRequest) -> LLMClient:
        """Return an LLM client for this request.

        Every request MUST supply a complete ``llm_override`` with
        ``base_url``, ``api_key``, and ``model``. There is no default
        chatbot on the orchestrator — details arrive per request from the
        gateway (sourced from MongoDB's ``modelList``). Requests without a
        complete override are rejected with HTTP 400.

        Clients are cached across requests, keyed by
        ``(base_url, api_key, model, max_tokens)``, so HTTP connections and
        TLS handshakes are reused.
        """
        override = request.llm_override
        if (
            not override
            or not override.base_url
            or not override.api_key
            or not override.model
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Request must include a complete llm_override with "
                    "base_url, api_key, and model. The orchestrator does not "
                    "maintain a default model."
                ),
            )

        cfg = _state.config
        if not llm_host_allowed(override.base_url, cfg.llm_allowed_hosts):
            logger.warning(
                f"Rejected llm_override.base_url {override.base_url!r}: host "
                f"not in orchestrator.llm_allowed_hosts"
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    "llm_override.base_url is not on an allowed host. Add the "
                    "host to orchestrator.llm_allowed_hosts in agents.yaml."
                ),
            )

        max_tokens = override.max_tokens or cfg.llm_max_tokens

        # LLM_ADMISSION_URL override: when the admission proxy is running
        # on holly, rewrite base_url to route through the proxy instead of
        # directly to the upstream vLLM. The model/api_key/max_tokens still
        # come from the per-request override. Unset the env var to bypass.
        base_url = override.base_url
        admission_url = os.environ.get("LLM_ADMISSION_URL", "").strip()
        if admission_url:
            base_url = admission_url

        cache_key = (base_url, override.api_key, override.model, max_tokens)

        cache = _state.llm_cache
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                return cached

        override_config = LLMConfig(
            base_url=base_url,
            api_key=override.api_key,
            model=override.model,
            temperature=cfg.llm_temperature,
            max_tokens=max_tokens,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
        logger.info(
            f"Creating cached LLM client: model={override_config.model!r} "
            f"base_url={override_config.base_url!r}"
        )
        client = LLMClient(override_config)

        if cache is not None:
            # Evict oldest entry if cache is full
            if len(cache) >= _state.LLM_CACHE_MAX:
                oldest_key = next(iter(cache))
                cache.pop(oldest_key, None)
            cache[cache_key] = client

        return client

    @app.post("/orchestrate", response_model=OrchestratorResponse)
    async def post_orchestrate(
        request: OrchestratorRequest,
        authorization: str | None = Header(default=None),
    ) -> OrchestratorResponse:
        """Run the orchestration loop and return the final response.

        Accepts an OrchestratorRequest JSON body. Auth token can be provided
        in the request body (auth_token field) or via Authorization header.
        """
        _require_ready()

        # Resolve auth token
        token = _resolve_auth_token(request.auth_token, authorization)
        request.auth_token = token

        llm = _resolve_llm(request)
        # Always use the dedicated routing LLM if available.  Routing is
        # an internal classification task — it must not be affected by the
        # user's model selection (which may be a model that struggles
        # with structured JSON output).
        try:
            response = await orchestrate_to_response(
                request,
                _state.registry,
                llm,
                routing_llm=_state.routing_llm,
            )
            return response
        except Exception as e:
            logger.error(f"Orchestration failed: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Orchestration error: {e}",
            )
        finally:
            pass  # Cached clients are reused; closed at shutdown

    @app.post("/orchestrate/stream")
    async def post_orchestrate_stream(
        request: OrchestratorRequest,
        authorization: str | None = Header(default=None),
    ) -> EventSourceResponse:
        """Run the orchestration loop and stream events as SSE.

        Each SSE event has:
          - event: <EventType value>  (e.g., "routing_decision", "agent_result")
          - data: <JSON payload>

        The final event is "orchestrator_done" with the complete response.
        """
        _require_ready()

        # Resolve auth token
        token = _resolve_auth_token(request.auth_token, authorization)
        request.auth_token = token

        llm = _resolve_llm(request)

        async def event_generator() -> AsyncGenerator[dict[str, str], None]:
            try:
                async for event in orchestrate(
                    request,
                    _state.registry,
                    llm,
                    routing_llm=_state.routing_llm,
                ):
                    yield {
                        "event": event.type.value,
                        "data": json.dumps(
                            {
                                "id": event.id,
                                "type": event.type.value,
                                "data": event.data,
                                "agent_name": event.agent_name,
                                "step_index": event.step_index,
                                "timestamp": event.timestamp,
                            },
                            default=str,
                        ),
                    }
            except Exception as e:
                logger.error(f"SSE stream error: {e}", exc_info=True)
                yield {
                    "event": "orchestrator_error",
                    "data": json.dumps({"error": str(e)}),
                }
            finally:
                pass  # Cached clients are reused; closed at shutdown

        return EventSourceResponse(
            event_generator(),
            ping=15,  # Keep-alive every 15s to prevent proxy/LB idle timeouts
            send_timeout=30,  # Fail fast if a single send stalls
        )

    @app.get("/health")
    async def get_health() -> JSONResponse:
        """Health check endpoint.

        Returns server status, agent health, and readiness information.
        """
        agents_status: dict[str, Any] = {}

        if _state.registry:
            for key, agent in _state.registry.agents.items():
                agents_status[key] = {
                    "name": agent.name,
                    "endpoint": agent.endpoint,
                    "healthy": agent.is_healthy,
                    "connected": agent.is_connected,
                    "tool_count": len(agent.tools),
                    "latency_ms": round(agent._last_latency_ms, 1),
                }

        healthy_count = sum(1 for a in agents_status.values() if a.get("healthy"))
        total_count = len(agents_status)

        status_code = 200 if _state.ready and healthy_count > 0 else 503

        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ok" if status_code == 200 else "degraded",
                "ready": _state.ready,
                "uptime_seconds": round(time.time() - _state.startup_time, 1)
                if _state.startup_time
                else 0,
                "agents": {
                    "total": total_count,
                    "healthy": healthy_count,
                    "details": agents_status,
                },
                "llm": {
                    # Per-request models arrive via llm_override — the
                    # orchestrator does not maintain a default chatbot.
                    "mode": "per_request_override",
                    "cached_clients": len(_state.llm_cache or {}),
                },
                "routing_llm": {
                    "model": _state.routing_llm.config.model if _state.routing_llm else None,
                    "base_url": _state.routing_llm.config.base_url if _state.routing_llm else None,
                    "active": _state.routing_llm is not None,
                },
            },
        )

    @app.get("/agents")
    async def get_agents() -> JSONResponse:
        """Return the agent catalog.

        Includes agent descriptions, capabilities, tools, and health status.
        """
        _require_ready()

        catalog = _state.registry.catalog_structured()
        return JSONResponse(content={"agents": catalog})

    return app


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_ready() -> None:
    """Raise 503 if the orchestrator is not ready."""
    if not _state.ready or not _state.registry or not _state.routing_llm:
        raise HTTPException(
            status_code=503,
            detail="Orchestrator is not ready. Agent discovery may still be in progress.",
        )


# ---------------------------------------------------------------------------
# Default app instance (for uvicorn orchestrator.server:app)
# ---------------------------------------------------------------------------


app = create_app()
