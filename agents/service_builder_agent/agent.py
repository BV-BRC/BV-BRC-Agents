"""Pipeline builder agent (ModularService / modpipe prototype).

Reached through the router for requests to build a pipeline or a reusable
service out of individual tools. It reads the live module catalog, writes a
pipeline, checks it with the modpipe API and answers with the checked
pipeline attached (Copilot phase A: no drafts, no jobs). Its tools are a
closed set (``shared.tools.AGENT_TOOL_SUBSETS["service_builder"]``).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
_SHARED_DIR = str(Path(__file__).resolve().parent.parent.parent / "shared")
_CONFIG_DIR = str(Path(__file__).resolve().parent.parent.parent / "config")
for _p in (_REPO_ROOT, _SHARED_DIR, _CONFIG_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bvbrc_mcp.tools import modpipe  # noqa: E402

from shared.agent_loop import run_agent_loop  # noqa: E402
from shared.tools import AGENT_TOOL_SUBSETS  # noqa: E402
from shared.tools.schemas import PASS_TO_AGENT, TOOL_SCHEMA_MAP  # noqa: E402

from service_builder_agent.llm_client import (  # noqa: E402
    chat_completion,
    chat_completion_stream,
    create_client,
)
from service_builder_agent.models import AgentConfig, AgentResult, AgentState  # noqa: E402
from service_builder_agent.prompts.system import build_system_prompt  # noqa: E402

logger = logging.getLogger(__name__)

ProgressCallback = Any


def builder_tool_schemas() -> list[dict]:
    """The modpipe tools, the shared tools in the builder's closed set, and its handoff."""
    allowed = AGENT_TOOL_SUBSETS["service_builder"]
    shared = [TOOL_SCHEMA_MAP[n] for n in sorted(allowed) if n in TOOL_SCHEMA_MAP]
    return [*modpipe.MODPIPE_TOOL_SCHEMAS, *shared, PASS_TO_AGENT]


def _template_lines(templates: dict) -> str:
    return "\n".join(
        f"- {t['template']}: {t.get('label') or ''} ({t.get('steps')})"
        for t in templates.get("templates") or []
    )


async def build_prompt(config: AgentConfig) -> str:
    """The system prompt with the live catalog digest (or the reason it is missing)."""
    try:
        catalog = await modpipe.get_catalog(config)
    except modpipe.ModpipeError as exc:
        logger.warning("modpipe catalog unavailable: %s", exc)
        return build_system_prompt(None, None, None, catalog_error=str(exc))
    templates = await modpipe.modpipe_list_templates(config=config)
    return build_system_prompt(
        modpipe.module_index(catalog),
        modpipe.type_vocabulary(catalog),
        _template_lines(templates) if "error" not in templates else None,
    )


async def run_agent(
    query: str,
    config: AgentConfig | None = None,
    context: dict[str, Any] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> AgentResult:
    """Build and check a pipeline for *query*."""
    cfg = config or AgentConfig()
    state = AgentState(query=query, context=context or {})
    client = create_client(cfg)

    await run_agent_loop(
        state=state,
        config=cfg,
        client=client,
        system_prompt=await build_prompt(cfg),
        tool_schemas=builder_tool_schemas(),
        chat_completion_fn=chat_completion,
        chat_completion_stream_fn=chat_completion_stream,
        progress_callback=progress_callback,
        start_message="Reading your request...",
        done_message="Pipeline ready.",
    )

    return state.to_result()
