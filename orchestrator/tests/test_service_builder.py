"""The pipeline builder agent (ModularService / modpipe prototype, service-builder branch).

Its tools are a closed set, the six other agents never see the modpipe tools,
the modpipe address comes from startup config only, and the checked pipeline
is attached to the answer by code.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import shared.agent_dispatch as dispatch_mod  # noqa: E402  -- sets up agent package paths
from bvbrc_mcp.tools import modpipe  # noqa: E402
from shared import progress as prog  # noqa: E402
from shared.agent_loop import run_agent_loop  # noqa: E402
from shared.tools import AGENT_TOOL_SUBSETS, execute_tool  # noqa: E402
from shared.tools.registry import TOOL_DISPATCH  # noqa: E402
from shared.tools.schemas import ALL_TOOL_SCHEMAS  # noqa: E402

from service_builder_agent import agent as builder  # noqa: E402
from service_builder_agent.models import AgentConfig, AgentState  # noqa: E402
from service_builder_agent.prompts.system import build_system_prompt  # noqa: E402

PIPELINE = {
    "schema": "modpipe/pipeline/v1", "name": "trim_assemble", "description": "Trim and assemble",
    "inputs": {"reads": {"type": "reads.short.paired"}},
    "steps": {"trim": {"module": "fastp", "in": {"reads": "$inputs.reads"}},
              "assemble": {"module": "spades", "in": {"reads": "trim.trimmed_reads"}}},
    "outputs": {"contigs": "assemble.contigs"},
    "ui": {"expose": ["assemble.params.mode"]},
}
CHECK_OK = {"ok": True, "errors": [], "warnings": [], "chain": "trim:fastp -> assemble:spades",
            "steps": {}, "resources": {"cpu": 16}}


def _cfg(**kw):
    return AgentConfig(llm_base_url="http://llm", llm_api_key="k", llm_model="m",
                       agent_key="service_builder", **kw)


def _reply(content="", calls=()):
    tcs = [SimpleNamespace(id=f"c{i}", type="function",
                           function=SimpleNamespace(name=n, arguments=json.dumps(a)))
           for i, (n, a) in enumerate(calls)]
    msg = SimpleNamespace(content=content, tool_calls=tcs or None, reasoning=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tcs else "stop")])


# ---------------------------------------------------------------------------
# Tool sets
# ---------------------------------------------------------------------------


def test_other_agents_never_get_the_modpipe_schemas():
    assert not {s["function"]["name"] for s in ALL_TOOL_SCHEMAS} & modpipe.MODPIPE_TOOL_NAMES
    assert modpipe.MODPIPE_TOOL_NAMES <= set(TOOL_DISPATCH)


def test_builder_schemas_are_its_closed_set():
    names = {s["function"]["name"] for s in builder.builder_tool_schemas()}
    assert names == AGENT_TOOL_SUBSETS["service_builder"]
    assert {"submit_gowe_job", "search_data", "create_group", "create_plan"}.isdisjoint(names)


async def test_another_agent_calling_a_modpipe_tool_is_refused():
    tool = AsyncMock(return_value={"ok": True})
    with patch.dict("shared.tools.registry.TOOL_DISPATCH", {"modpipe_search_modules": tool}):
        r = await execute_tool("modpipe_search_modules", {"text": "x"}, TOOL_DISPATCH,
                               config=SimpleNamespace(agent_key="data"))
    assert r.get("wrong_agent") and tool.await_count == 0


@pytest.mark.parametrize("name", ["search_data", "submit_gowe_job", "create_group", "create_plan"])
async def test_the_builder_cannot_call_tools_outside_its_set_nor_hand_off(name):
    r = await execute_tool(name, {}, TOOL_DISPATCH, config=_cfg())
    assert r.get("wrong_agent") and not r.get("handoff_to") and "not one of your tools" in r["error"]


async def test_the_builder_runs_its_own_tools():
    tool = AsyncMock(return_value={"count": 1, "modules": []})
    with patch.dict("shared.tools.registry.TOOL_DISPATCH", {"modpipe_search_modules": tool}):
        r = await execute_tool("modpipe_search_modules", {"text": "trim"}, TOOL_DISPATCH, config=_cfg())
    assert r == {"count": 1, "modules": []} and tool.await_count == 1


def test_every_modpipe_tool_has_a_progress_label():
    for name in modpipe.MODPIPE_TOOL_NAMES:
        label, _ = prog.describe_tool_call(name, {})
        assert label and not label.startswith("Running ") and name not in label, name
    assert prog.describe_result("modpipe_validate_pipeline", {}, CHECK_OK) == ("done", "passes the check")
    assert prog.describe_result("modpipe_validate_pipeline", {}, {"ok": False, "errors": ["a", "b"]}) == \
        ("done", "2 problems to fix")
    assert prog.agent_label("service_builder") == "Building a pipeline"


# ---------------------------------------------------------------------------
# Configuration: the modpipe address is a server setting
# ---------------------------------------------------------------------------


def test_modpipe_url_comes_from_startup_config_not_the_request(monkeypatch):
    monkeypatch.delenv("MODPIPE_URL", raising=False)
    try:
        dispatch_mod.set_modpipe_url(None)
        kw = dispatch_mod._build_config_kwargs("tok", {"modpipe_url": "http://evil.example"})
        assert "modpipe_url" not in kw
        dispatch_mod.set_modpipe_url("http://modpipe.test:12003")
        kw = dispatch_mod._build_config_kwargs("tok", {"modpipe_url": "http://evil.example"})
        assert kw["modpipe_url"] == "http://modpipe.test:12003"
    finally:
        dispatch_mod.set_modpipe_url(None)


def test_orchestrator_config_reads_modpipe_url_and_the_agent(monkeypatch, tmp_path):
    from orchestrator.config import OrchestratorConfig

    monkeypatch.setenv("MODPIPE_URL", "http://modpipe.env:1")
    cfg = OrchestratorConfig.from_defaults()
    assert cfg.modpipe_url == "http://modpipe.env:1"
    assert cfg.agents["service_builder"].chat_tool_params["agent_type"] == "service_builder"


def test_the_dispatcher_knows_the_agent():
    assert "service_builder" in dispatch_mod._AGENT_RUNNERS


def test_the_router_never_picks_it():
    """Reached only through the Builder button (a pinned target_agent)."""
    from orchestrator.config import OrchestratorConfig
    from orchestrator.registry.agent_registry import AgentRegistry
    from orchestrator.router.prompts import ROUTING_SYSTEM_PROMPT
    from orchestrator.router.router import _parse_routing_response

    assert "service_builder" not in ROUTING_SYSTEM_PROMPT
    cfg = OrchestratorConfig.from_defaults()
    assert cfg.agents["service_builder"].routable is False
    assert all(a.routable for k, a in cfg.agents.items() if k != "service_builder")

    registry = AgentRegistry(cfg)
    for key, agent_cfg in cfg.agents.items():
        handle = registry._make_handle(key, agent_cfg)
        handle._healthy = True
        registry._agents[key] = handle
    assert "service_builder" in registry.agents and "service_builder" not in registry.routable_keys
    assert "Pipeline Builder" not in registry.catalog()

    # A router answer naming it anyway lands on a routable agent.
    raw = json.dumps({"decision": "agent", "reasoning": "r", "agent_key": "service_builder"})
    decision = _parse_routing_response(raw, "build a tool chain", registry)
    assert decision.plan.steps[0].agent_key == "service"


async def test_a_pinned_request_still_reaches_it():
    from orchestrator.config import OrchestratorConfig
    from orchestrator.models import OrchestratorRequest
    from orchestrator.registry.agent_registry import AgentRegistry
    from orchestrator.router.router import route

    cfg = OrchestratorConfig.from_defaults()
    registry = AgentRegistry(cfg)
    for key, agent_cfg in cfg.agents.items():
        registry._agents[key] = registry._make_handle(key, agent_cfg)
    request = OrchestratorRequest(query="build a tool chain", target_agent="service_builder")
    decision = await route(request, registry, llm=MagicMock())
    assert decision.plan.steps[0].agent_key == "service_builder"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def test_prompt_carries_the_catalog_and_uses_placeholders():
    p = build_system_prompt("- fastp [read_qc] in(reads:reads.short) out(...)", "- reads (abstract): x", "- t1: T")
    assert "- fastp [read_qc]" in p and "- reads (abstract)" in p and "- t1: T" in p
    assert '"<module id>"' in p and "never" in p.lower()


def test_prompt_without_a_catalog_says_so():
    p = build_system_prompt(None, None, None, catalog_error="The modpipe server did not answer")
    assert "could not be loaded" in p and "Do not build a pipeline from memory" in p


async def test_build_prompt_survives_an_unreachable_server():
    with patch.object(modpipe, "get_catalog", AsyncMock(side_effect=modpipe.ModpipeError("down", "UNAVAILABLE"))):
        p = await builder.build_prompt(_cfg(modpipe_url="http://x"))
    assert "could not be loaded (down)" in p


# ---------------------------------------------------------------------------
# The answer: the checked pipeline is attached by code
# ---------------------------------------------------------------------------


async def _run(replies, check=CHECK_OK):
    state = AgentState(query="build a pipeline that trims and assembles paired reads", context={})
    validate = AsyncMock(return_value=check)
    chat = AsyncMock(side_effect=list(replies))
    with patch.dict("shared.tools.registry.TOOL_DISPATCH", {"modpipe_validate_pipeline": validate}):
        await run_agent_loop(state=state, config=_cfg(), client=MagicMock(), system_prompt="sys",
                             tool_schemas=builder.builder_tool_schemas(), chat_completion_fn=chat)
    return state, validate


async def test_the_checked_pipeline_goes_on_the_card_not_in_the_answer():
    state, validate = await _run([
        _reply("Checking the pipeline.", [("modpipe_validate_pipeline", {"pipeline": PIPELINE})]),
        _reply("\n\nIt trims the reads with fastp, then assembles them with SPAdes."),
    ])
    result = state.to_result()
    assert validate.await_count == 1
    assert result.answer == "It trims the reads with fastp, then assembles them with SPAdes."
    assert "```json" not in result.answer
    card = result.pipeline_card
    assert card["pipeline"] == PIPELINE                       # exactly what the check saw
    assert card["chain"] == "trim:fastp -> assemble:spades" and card["check"]["ok"]
    assert card["inputs"] == {"reads": "reads.short.paired"} and card["options"] == ["assemble.params.mode"]


async def test_a_failing_last_check_still_gives_a_card_with_its_problems():
    bad = {**CHECK_OK, "ok": False, "errors": ["steps.assemble.in.reads: type mismatch"]}
    state, _ = await _run([
        _reply("", [("modpipe_validate_pipeline", {"pipeline": PIPELINE})]),
        _reply("One connection is still wrong."),
    ], check=bad)
    card = state.to_result().pipeline_card
    assert card["check"] == {"ok": False, "errors": ["steps.assemble.in.reads: type mismatch"], "warnings": []}


async def test_no_card_for_a_question_or_without_a_check():
    from shared.models import ToolCall, ToolExecution

    state = AgentState(query="q")
    state.tool_executions.append(ToolExecution(
        tool_call=ToolCall(id="c", name="modpipe_validate_pipeline", arguments={"pipeline": PIPELINE}),
        result=CHECK_OK))
    state.final_answer, state.status = "Which reads do you have?", "needs_input"
    assert state.to_result().pipeline_card is None
    state = AgentState(query="q")
    state.final_answer, state.status = "The catalog has no module for that.", "completed"
    result = state.to_result()
    assert result.answer == "The catalog has no module for that." and result.pipeline_card is None


async def test_a_check_that_could_not_run_is_not_attached():
    state, _ = await _run([
        _reply("", [("modpipe_validate_pipeline", {"pipeline": PIPELINE})]),
        _reply("The builder is unavailable right now."),
    ], check={"ok": False, "error": "down", "errorType": "UNAVAILABLE"})
    assert state.to_result().pipeline_card is None


async def test_dispatch_agent_returns_the_card():
    async def fake_run_agent(query, config, context, progress_callback):
        st = AgentState(query=query)
        st.final_answer, st.status = "Done.", "completed"
        from shared.models import ToolCall, ToolExecution
        st.tool_executions.append(ToolExecution(
            tool_call=ToolCall(id="c", name="modpipe_validate_pipeline", arguments={"pipeline": PIPELINE}),
            result=CHECK_OK))
        return st.to_result()

    with patch("service_builder_agent.agent.run_agent", fake_run_agent), \
            patch.object(dispatch_mod, "resolve_context_window", AsyncMock(return_value=None)):
        out = await dispatch_mod.dispatch_agent(
            "service_builder", "build it",
            {"llm_override": {"base_url": "http://llm", "api_key": "k", "model": "m"}}, "un=u|sig=s")
    assert out["status"] == "completed" and out["pipeline_card"]["check"]["ok"]
    assert out["answer"] == "Done."


# ---------------------------------------------------------------------------
# Handoff: an off-topic message goes to the agent that handles it (F1)
# ---------------------------------------------------------------------------


async def test_pass_to_agent_is_a_handoff_for_the_builder_only():
    r = await execute_tool("pass_to_agent", {"agent": "data", "reason": "wants E. coli genomes"},
                           TOOL_DISPATCH, config=_cfg())
    assert r["handoff_to"] == "data" and r["arguments"] == {"agent": "data", "reason": "wants E. coli genomes"}
    r = await execute_tool("pass_to_agent", {"agent": "data", "reason": "x"}, TOOL_DISPATCH,
                           config=SimpleNamespace(agent_key="helpdesk"))
    assert r.get("wrong_agent") and not r.get("handoff_to")


async def test_pass_to_agent_checks_its_target_and_the_one_hop_rule():
    r = await execute_tool("pass_to_agent", {"agent": "service_builder", "reason": "x"}, TOOL_DISPATCH, config=_cfg())
    assert r["errorType"] == "INVALID_PARAMETERS"
    r = await execute_tool("pass_to_agent", {"agent": "data", "reason": "x"}, TOOL_DISPATCH,
                           config=_cfg(handoff_from="service"))
    assert r["errorType"] == "HANDOFF_LIMIT"


async def test_the_builder_schema_list_offers_the_handoff_with_its_targets():
    schema = next(s for s in builder.builder_tool_schemas() if s["function"]["name"] == "pass_to_agent")
    targets = schema["function"]["parameters"]["properties"]["agent"]["enum"]
    assert "service_builder" not in targets and {"data", "service", "helpdesk"} <= set(targets)
    assert prog.describe_tool_call("pass_to_agent", {"agent": "data"})[0] == "Passing this to: Searching BV-BRC data"


async def test_a_loop_that_passes_the_message_on_stops_and_dispatch_reports_the_handoff():
    async def fake_run_agent(query, config, context, progress_callback):
        state = AgentState(query=query, context={})
        chat = AsyncMock(side_effect=[
            _reply("", [("pass_to_agent", {"agent": "data", "reason": "wants AMR genomes"})]),
            _reply("should never be asked"),
        ])
        await run_agent_loop(state=state, config=config, client=MagicMock(), system_prompt="sys",
                             tool_schemas=builder.builder_tool_schemas(), chat_completion_fn=chat)
        assert chat.await_count == 1
        return state.to_result()

    with patch("service_builder_agent.agent.run_agent", fake_run_agent), \
            patch.object(dispatch_mod, "resolve_context_window", AsyncMock(return_value=None)):
        out = await dispatch_mod.dispatch_agent(
            "service_builder", "find genomes resistant to tetracycline",
            {"llm_override": {"base_url": "http://llm", "api_key": "k", "model": "m"}}, "un=u|sig=s")
    assert out["status"] == "handoff"
    assert out["handoff"]["from"] == "service_builder" and out["handoff"]["to"] == "data"
    assert out["handoff"]["tool"] == "pass_to_agent"


def test_the_receiving_agent_is_told_why_without_the_wrong_wording():
    from shared.agent_utils import format_handoff

    text = format_handoff({"handoff": {"from": "service_builder", "tool": "pass_to_agent",
                                       "arguments": {"agent": "data", "reason": "wants AMR genomes"}}})
    assert "not about building a tool chain" in text and "wants AMR genomes" in text
    assert "only you can run" not in text and "prepared this call" not in text
    assert "as if it had come to you first" in text


# ---------------------------------------------------------------------------
# The card reaches the chat: orchestrate() emits PIPELINE_READY
# ---------------------------------------------------------------------------


async def test_orchestrate_emits_pipeline_ready_with_the_card():
    from mcp.types import Tool as McpTool

    from orchestrator.config import AgentConfig as OrchAgentConfig, OrchestratorConfig
    from orchestrator.events.events import EventType
    from orchestrator.events.stream import collect_events
    from orchestrator.llm.client import LLMClient
    from orchestrator.models import OrchestratorRequest
    from orchestrator.orchestrate import orchestrate
    from orchestrator.registry.agent_handle import AgentHandle
    from orchestrator.registry.agent_registry import AgentRegistry

    config = OrchestratorConfig(
        agents={"service_builder": OrchAgentConfig(
            name="Pipeline Builder Agent", description="Builds tool chains.",
            endpoint="http://localhost:8053", routable=False)},
        health_check_interval=0, routing_model="m", routing_base_url="http://x", routing_api_key="k",
    )
    registry = AgentRegistry(config)
    handle = AgentHandle("service_builder", config.agents["service_builder"])
    handle._healthy = True
    handle._tools = [McpTool(name="agent_chat", description="Chat", inputSchema={})]
    registry._agents["service_builder"] = handle

    from service_builder_agent.models import pipeline_card
    card = pipeline_card(PIPELINE, CHECK_OK)
    handle.call_tool = AsyncMock(return_value={
        "answer": "It trims and assembles.", "status": "completed", "sources": [],
        "iterations_used": 3, "elapsed_seconds": 1.0, "tool_trace": [], "pipeline_card": card,
    })
    llm = MagicMock(spec=LLMClient)
    llm.complete = AsyncMock(return_value="unused")

    request = OrchestratorRequest(query="build it", target_agent="service_builder")
    events = await collect_events(orchestrate(request, registry, llm))

    ready = [e for e in events if e.type == EventType.PIPELINE_READY]
    assert len(ready) == 1
    assert ready[0].data["pipeline_card"]["pipeline"] == PIPELINE
    assert ready[0].data["agent"] == "service_builder"
    assert any(e.type == EventType.ORCHESTRATOR_DONE for e in events)


# ---------------------------------------------------------------------------
# Phase C: running a saved service (always asked; the Yes is replayed)
# ---------------------------------------------------------------------------

RUN_ARGS = {"path": "/u@patricbrc.org/home/services/asm", "version": 2,
            "inputs": {"reads": {"srr_ids": ["SRR1"]}}, "run_name": "trial"}


def test_the_run_tool_is_gated_always_asks_and_belongs_to_the_builder_and_the_replay():
    from shared.tools import ALWAYS_ASK_TOOLS, EXECUTE_ONLY_TOOLS, TOOL_AGENT_ALLOWLIST

    assert "modpipe_run_service" in EXECUTE_ONLY_TOOLS and "modpipe_run_service" in ALWAYS_ASK_TOOLS
    assert TOOL_AGENT_ALLOWLIST["modpipe_run_service"] == frozenset({"service_builder", "service"})
    names = {s["function"]["name"] for s in builder.builder_tool_schemas()}
    assert {"modpipe_list_services", "modpipe_describe_service", "modpipe_run_service", "list_samples"} <= names


@pytest.mark.parametrize("mode", ["plan", "execute"])
async def test_a_run_is_asked_with_the_previewed_summary_in_either_mode(mode):
    tool = AsyncMock(return_value={"submitted": True})
    plan = AsyncMock(return_value=(None, "Run service 'Assembly compare' (version 2) on reads: srr ids: SRR1 -> /x/trial"))
    with patch.dict("shared.tools.registry.TOOL_DISPATCH", {"modpipe_run_service": tool}), \
            patch("bvbrc_mcp.tools.modpipe.plan_run", plan):
        r = await execute_tool("modpipe_run_service", dict(RUN_ARGS), TOOL_DISPATCH, config=_cfg(execution_mode=mode))
    assert r["blocked_by_mode"] and r["summary"].startswith("Run service 'Assembly compare' (version 2)")
    assert tool.await_count == 0
    assert plan.await_args.args[0] == RUN_ARGS


async def test_a_run_that_fails_the_preview_is_an_error_not_a_question():
    err = {"error": "This run would not pass the service's check ...", "errors": ["inputs.reads: x"]}
    with patch("bvbrc_mcp.tools.modpipe.plan_run", AsyncMock(return_value=(err, None))):
        r = await execute_tool("modpipe_run_service", dict(RUN_ARGS), TOOL_DISPATCH, config=_cfg())
    assert r is err and not r.get("blocked_by_mode")


async def test_other_agents_cannot_run_a_service():
    r = await execute_tool("modpipe_run_service", dict(RUN_ARGS), TOOL_DISPATCH,
                           config=SimpleNamespace(agent_key="data", execution_mode="execute"))
    assert r.get("wrong_agent")


async def test_the_yes_replay_runs_it_and_records_the_job():
    from service_agent import agent as service_agent
    from service_agent.models import AgentConfig as ServiceConfig
    from service_agent.phases import replay as replay_mod

    action = {"tool": "modpipe_run_service", "arguments": dict(RUN_ARGS),
              "summary": "Run service 'Assembly compare' (version 2) on reads: srr ids: SRR1"}
    ran = AsyncMock(return_value={"submitted": True, "submission_id": "sub_9", "workflow_id": "wf_9",
                                  "output_path": "/u@patricbrc.org/home/chats/s1/trial", "runs_page": "/app/ServiceRuns"})
    cfg = ServiceConfig(llm_base_url="http://llm", llm_api_key="k", llm_model="m",
                        bvbrc_auth_token="un=u@patricbrc.org|tok", execution_mode="execute")
    with patch.object(replay_mod, "execute_tool", ran), \
            patch.object(service_agent, "classify_intent", AsyncMock(side_effect=AssertionError("no classifier"))):
        result = await service_agent.run_agent(
            "Start the service run exactly as you prepared it above.", config=cfg,
            context={"execution_mode": "execute", "replay_actions": [action]})
    assert ran.await_args.kwargs["tool_name"] == "modpipe_run_service"
    assert ran.await_args.kwargs["arguments"] == RUN_ARGS
    assert result.status == "completed" and result.submission_ids == ["sub_9"]
    assert "Started **Run service 'Assembly compare'" in result.operation_message
    assert "[Runs page](</app/ServiceRuns>)" in result.operation_message


def test_progress_labels_for_the_service_tools():
    assert prog.describe_tool_call("modpipe_list_services", {})[0] == "Listing your saved services"
    assert prog.describe_tool_call("modpipe_run_service", {"path": "/u/home/services/asm"})[0] == "Preparing a run of asm"
    assert prog.describe_result("modpipe_run_service", {}, {"blocked_by_mode": True, "error": "PLAN mode ..."}) == \
        ("done", "waiting for your answer")
