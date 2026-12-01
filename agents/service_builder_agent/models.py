"""Models for the pipeline builder agent (ModularService / modpipe prototype)."""

from __future__ import annotations

import json
import time
from typing import Any

from shared.models import (
    ToolCall,  # noqa: F401 -- re-export
    ToolExecution,  # noqa: F401
    BaseAgentConfig,
    BaseAgentState,
    BaseAgentResult,
)


class AgentConfig(BaseAgentConfig):
    """Configuration for the pipeline builder. ``modpipe_url`` is on the base."""


def _parse_pipeline(value: Any) -> dict | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def last_checked_pipeline(state: BaseAgentState) -> tuple[dict, dict] | None:
    """``(pipeline, check result)`` of the last check that ran, or None."""
    for ex in reversed(state.tool_executions):
        if ex.tool_call.name != "modpipe_validate_pipeline" or not isinstance(ex.result, dict):
            continue
        if ex.result.get("errorType"):          # the check itself did not run
            continue
        pipeline = _parse_pipeline(ex.tool_call.arguments.get("pipeline"))
        if pipeline is not None:
            return pipeline, ex.result
    return None


def pipeline_card(pipeline: dict, check: dict) -> dict[str, Any]:
    """What a pipeline card shows (website plan phase 5); also stored on the result."""
    return {
        "name": pipeline.get("name"),
        "description": pipeline.get("description"),
        "chain": check.get("chain"),
        "inputs": {k: (v or {}).get("type") for k, v in (pipeline.get("inputs") or {}).items()},
        "outputs": sorted(pipeline.get("outputs") or {}),
        "options": list((pipeline.get("ui") or {}).get("expose") or []),
        "check": {
            "ok": bool(check.get("ok")),
            "errors": list(check.get("errors") or []),
            "warnings": list(check.get("warnings") or []),
        },
        "converters_inserted": list(check.get("converters_inserted") or []),
        "resources": check.get("resources"),
        "pipeline": pipeline,
    }


def pipeline_block(card: dict[str, Any]) -> str:
    """The checked pipeline as it is attached below the answer."""
    check = card["check"]
    if check["ok"]:
        head = "**Pipeline** (passes the check)"
    else:
        n = len(check["errors"])
        head = f"**Pipeline draft** (does not pass the check yet: {n} problem{'s' if n != 1 else ''})"
    body = json.dumps(card["pipeline"], indent=2)
    return f"{head}\n\n```json\n{body}\n```"


class AgentState(BaseAgentState):
    """State of one builder run."""

    def to_result(self) -> "AgentResult":
        elapsed = time.time() - self.start_time
        card = None
        checked = last_checked_pipeline(self)
        if checked:
            card = pipeline_card(*checked)
        answer = self.final_answer or ""
        # The pipeline is attached by code, not retyped by the model, so the
        # JSON the user copies is exactly the one the check saw. Not on a
        # turn that ends with a question.
        if card and self.status == "completed":
            answer = f"{answer.rstrip()}\n\n{pipeline_block(card)}" if answer.strip() else pipeline_block(card)
        return AgentResult(
            answer=answer,
            status=self.status,
            question=self.question,
            sources=["modpipe_catalog"] if self.tool_executions else [],
            tool_trace=self.tool_executions,
            iterations_used=self.iteration,
            blocked_actions=list(self.blocked_actions),
            elapsed_seconds=round(elapsed, 2),
            pipeline_card=card,
        )


class AgentResult(BaseAgentResult):
    """Returned by run_agent()."""

    pipeline_card: dict[str, Any] | None = None
