"""Core orchestration loop.

The main orchestrate() async generator wires together:
  route -> execute -> synthesize

It yields Event objects throughout, making the entire pipeline
streamable to the gateway.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

from orchestrator.documents import prepare_attached_documents
from orchestrator.events.events import Event, EventType, error_event
from orchestrator.executor.executor import execute_plan
from orchestrator.llm.client import LLMClient
from orchestrator.models import OrchestratorRequest, OrchestratorResponse
from orchestrator.registry.agent_registry import AgentRegistry
from orchestrator.router.models import Plan, Step
from orchestrator.router.router import route
from orchestrator.synthesizer.synthesizer import synthesize
from shared.answer_filter import filter_answer
from shared.step_outputs import extract_values, merge_step_outputs
from shared import usage

logger = logging.getLogger(__name__)


def _routing_step(status: str, label: str, **extra: Any) -> dict[str, Any]:
    """The router's progress step (same shape as shared.progress steps)."""
    return {
        "agent": None,
        "message": label,
        "progress": 0,
        "total": None,
        "step_id": "routing",
        "phase": "routing",
        "status": status,
        "label": label,
        "ts_ms": 0,
        **extra,
    }


def _routing_done_label(decision: Any) -> str:
    from shared.progress import agent_label

    if getattr(decision, "decision", None) == "direct":
        return "Answering directly"
    plan = getattr(decision, "plan", None)
    steps = getattr(plan, "steps", None) or []
    key = getattr(steps[0], "agent_key", None) if steps else None
    label = agent_label(key)
    return f"Handing to: {label}" if label else "Handing to an agent"


async def orchestrate(
    request: OrchestratorRequest,
    registry: AgentRegistry,
    llm: LLMClient,
    routing_llm: LLMClient | None = None,
) -> AsyncGenerator[Event, None]:
    """Run one turn (``_orchestrate``) and count its LLM calls.

    Opens the turn's usage tally (``shared.usage``) before anything runs, so
    the router, every agent and the synthesizer record into it, and adds the
    summary to ORCHESTRATOR_DONE as ``usage`` (the gateway stores it on the
    assistant message).  One ``LLM_USAGE`` log line per turn, also when the
    turn ends without ORCHESTRATOR_DONE (an error or a Stop).
    """
    calls = usage.start_turn()
    done = False
    try:
        async for event in _orchestrate(request, registry, llm, routing_llm=routing_llm):
            if event.type == EventType.ORCHESTRATOR_DONE and not done:
                done = True
                summary = usage.summarize(calls)
                event.data = {**(event.data or {}), "usage": summary}
                logger.info("%s session=%s", usage.log_line(summary), request.session_id)
            yield event
    finally:
        if not done:
            logger.info("%s session=%s ended=without_done",
                        usage.log_line(usage.summarize(calls)), request.session_id)


async def _orchestrate(
    request: OrchestratorRequest,
    registry: AgentRegistry,
    llm: LLMClient,
    routing_llm: LLMClient | None = None,
) -> AsyncGenerator[Event, None]:
    """Main orchestration loop.

    1. Route: LLM decides which agent to invoke (or to respond directly)
    2. Execute: Run the agent via MCP through the registry
    3. Synthesize: Generate final response from agent results

    Yields Event objects at every stage for streaming.

    Args:
        request: The inbound request from the gateway.
        registry: Agent registry with discovered agents.
        llm: LLM client for synthesis (and routing if routing_llm is None).
        routing_llm: Optional faster LLM client dedicated to routing.
            Falls back to ``llm`` when not provided.

    Yields:
        Event objects throughout the orchestration pipeline.
        The final event is ORCHESTRATOR_DONE with the complete response.
    """
    start_time = time.monotonic()

    yield Event(
        type=EventType.ORCHESTRATOR_START,
        data={"query": request.query, "session_id": request.session_id},
    )

    try:
        # ------------------------------------------------------------------
        # 0. PREPROCESS — extract/persist attached documents before routing
        # ------------------------------------------------------------------
        if request.pdfs or request.attached_files or (
            request.selected_items
            and any(
                (item.get("path", "") if isinstance(item, dict) else "")
                .lower()
                .endswith(".pdf")
                for item in request.selected_items
            )
        ):
            await prepare_attached_documents(request)

        # ------------------------------------------------------------------
        # 1. ROUTE
        # ------------------------------------------------------------------
        yield Event(
            type=EventType.ROUTING_START,
            data={"query": request.query},
        )
        # The routing step for the chat UI (shared.progress): the router
        # call is 5–20 s on a thinking model and used to show nothing.
        routing_started = time.monotonic()
        yield Event(
            type=EventType.AGENT_PROGRESS,
            data=_routing_step("running", "Deciding how to handle your request"),
        )

        decision = await route(request, registry, routing_llm or llm)

        # Build routing decision event data
        routing_event_data: dict[str, Any] = {
            "decision": decision.decision,
            "confidence": decision.confidence,
            "reasoning": (decision.plan.reasoning if decision.plan else None),
        }
        if decision.routing_override:
            routing_event_data["routing_override"] = decision.routing_override
        if decision.plan and decision.plan.steps:
            routing_event_data["agent_key"] = decision.plan.steps[0].agent_key

        yield Event(
            type=EventType.ROUTING_DECISION,
            data=routing_event_data,
        )
        yield Event(
            type=EventType.AGENT_PROGRESS,
            data=_routing_step(
                "done",
                _routing_done_label(decision),
                took_ms=int((time.monotonic() - routing_started) * 1000),
            ),
        )

        # ------------------------------------------------------------------
        # 2. Handle DIRECT response (no agent needed)
        # ------------------------------------------------------------------
        if decision.decision == "direct":
            # No tools ran, so only links to pages url_utils builds survive.
            response_text, _ = filter_answer(decision.direct_response or "", [])
            logger.info(
                f"Direct response: {len(response_text)} chars, "
                f"preview={response_text[:80]!r}"
            )
            yield Event(
                type=EventType.ORCHESTRATOR_DONE,
                data={
                    "response_text": response_text,
                    "decision": "direct",
                    "elapsed_ms": _elapsed_ms(start_time),
                },
            )
            return

        # ------------------------------------------------------------------
        # 3. EXECUTE plan
        # ------------------------------------------------------------------
        if not decision.plan or not decision.plan.steps:
            yield error_event(
                message=f"Router returned a '{decision.decision}' decision but no plan.",
            )
            yield Event(
                type=EventType.ORCHESTRATOR_DONE,
                data={
                    "response_text": (
                        "I encountered an internal error while routing "
                        "your request. Please try again."
                    ),
                    "decision": "error",
                    "elapsed_ms": _elapsed_ms(start_time),
                },
            )
            return

        # Collect agent results from execution events
        agent_results: list[dict[str, Any]] = []
        agents_used: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        # URLs every agent's tools returned this turn (shared.answer_filter).
        turn_known_links: list[str] = []

        async for event in execute_plan(decision.plan, registry, request):
            yield event

            # Capture results from agent_result events
            if event.type == EventType.AGENT_RESULT:
                result_for_ui = event.data.get("result_for_ui", {})
                agent_results.append(result_for_ui)
                turn_known_links.extend(event.data.get("known_links") or [])
                agent_name = event.data.get("agent", event.agent_name or "unknown")
                if agent_name not in agents_used:
                    agents_used.append(agent_name)

            elif event.type == EventType.AGENT_TOOL_CALL:
                tool_calls.append(event.data)

            elif event.type == EventType.ORCHESTRATOR_ERROR:
                # Agent execution failed — still try to synthesize
                agent_results.append(
                    {
                        "agent": event.agent_name or "unknown",
                        "answer": event.data.get("error", "Unknown error"),
                        "status": "error",
                    }
                )

        # ------------------------------------------------------------------
        # 3a. NEEDS_INPUT — emit a dedicated event so the gateway can
        #     forward the agent's clarification question to the frontend.
        # ------------------------------------------------------------------
        for ar in agent_results:
            if ar.get("status") == "needs_input" and not ar.get("clarification_questions"):
                # Skip NEEDS_INPUT for planning-agent clarification results —
                # those are handled by the dedicated ASK_QUESTIONS path in 3b
                # which carries the structured questions list.
                question = ar.get("question") or ar.get("answer", "")
                if question:
                    yield Event(
                        type=EventType.NEEDS_INPUT,
                        agent_name=ar.get("agent"),
                        data={
                            "agent": ar.get("agent"),
                            "question": question,
                            "message": question,
                            "options": ar.get("options"),
                        },
                    )

        # ------------------------------------------------------------------
        # 3a'. EXECUTION_BLOCKED — a gated tool (submit_gowe_job /
        #      create_group) was refused because the session is in plan
        #      mode.  Emit once per turn with every prepared action so the
        #      gateway can attach an "execution_blocked" card.
        # ------------------------------------------------------------------
        blocked_actions: list[dict[str, Any]] = []
        blocked_agent: str | None = None
        for ar in agent_results:
            for action in ar.get("blocked_actions") or []:
                blocked_actions.append(action)
                blocked_agent = blocked_agent or ar.get("agent")
        plan_ctx = _plan_context(request.plan_context)
        if blocked_actions:
            yield Event(
                type=EventType.EXECUTION_BLOCKED,
                agent_name=blocked_agent,
                data={
                    "agent": blocked_agent,
                    "execution_mode": "plan",
                    "blocked_actions": blocked_actions,
                    "original_query": request.query,
                    # A revision ("Other") of a plan step's question: the new
                    # question still belongs to that step.
                    **({"plan_context": plan_ctx} if plan_ctx else {}),
                },
            )
            if plan_ctx:
                yield Event(
                    type=EventType.PLAN_STEP_BLOCKED,
                    agent_name=blocked_agent,
                    data={**plan_ctx, "agent": blocked_agent,
                          "summaries": [a.get("summary") for a in blocked_actions]},
                )

        # ------------------------------------------------------------------
        # 3a-pipeline. PIPELINE_READY: the pipeline builder checked a
        #     pipeline (modpipe prototype).  The gateway stores a "pipeline"
        #     card whose Open in builder button loads it in the builder page.
        # ------------------------------------------------------------------
        for ar in agent_results:
            card = ar.get("pipeline_card")
            if isinstance(card, dict) and isinstance(card.get("pipeline"), dict):
                yield Event(
                    type=EventType.PIPELINE_READY,
                    agent_name=ar.get("agent"),
                    data={"agent": ar.get("agent"), "pipeline_card": card},
                )
                break

        # ------------------------------------------------------------------
        # 3a''. A plan step's question answered Yes (D4 Phase 3): the replay
        #       ran the step's prepared actions, so the step is complete
        #       (or failed).  Jobs put the plan in its waiting state; a
        #       group-only step lets it auto-advance.
        # ------------------------------------------------------------------
        if plan_ctx and request.replay_actions and agent_results:
            replay_result = agent_results[0]
            outputs = replay_result.get("step_outputs") or {}
            sub_ids = list(replay_result.get("submission_ids") or [])
            answer = replay_result.get("answer", "")
            if replay_result.get("status") == "completed":
                yield Event(
                    type=EventType.PLAN_STEP_COMPLETED,
                    agent_name="service",
                    data={**plan_ctx, "result_summary": answer[:500],
                          "agent_result": replay_result, "step_outputs": outputs},
                )
                if sub_ids:
                    yield Event(
                        type=EventType.PLAN_WORKFLOW_SUBMITTED,
                        agent_name="service",
                        data={**plan_ctx,
                              "workflow_id": replay_result.get("workflow_id", ""),
                              "submission_id": sub_ids[-1],
                              "submission_ids": sub_ids,
                              "result_summary": answer[:500],
                              "step_outputs": outputs},
                    )
            else:
                yield Event(
                    type=EventType.PLAN_STEP_FAILED,
                    agent_name="service",
                    data={**plan_ctx, "error": answer or "The prepared actions did not run."},
                )

        # ------------------------------------------------------------------
        # 3b. PLANNING AGENT — special status handling
        #
        # The planning agent returns custom statuses that need dedicated
        # handling:
        #   - clarification_questions -> ASK_QUESTIONS event, stop
        #   - needs_approval + plan   -> PLAN_CREATED event, stop
        #   - step_ready              -> execute the step via normal
        #                                executor, emit step events,
        #                                then fall through to synthesis
        # ------------------------------------------------------------------
        _planning_handled = False
        for ar in agent_results:
            # --- CLARIFICATION QUESTIONS ---
            # Any agent's questions (planning's, and since 2026-10-20 the
            # others' via dispatch): the card says who asked, and its
            # answers go back to that agent.
            if ar.get("clarification_questions"):
                asking_agent = ar.get("agent") or "planning"
                yield Event(
                    type=EventType.ASK_QUESTIONS,
                    agent_name=asking_agent,
                    data={
                        "agent": asking_agent,
                        "questions": ar["clarification_questions"],
                    },
                )
                yield Event(
                    type=EventType.ORCHESTRATOR_DONE,
                    data={
                        "response_text": ar.get("answer", ""),
                        "decision": decision.decision,
                        "agents_used": agents_used,
                        "elapsed_ms": _elapsed_ms(start_time),
                    },
                )
                return  # Skip synthesis — nothing to synthesize

            # --- PLAN CREATED ---
            if ar.get("plan") and ar.get("status") == "needs_approval":
                yield Event(
                    type=EventType.PLAN_CREATED,
                    agent_name="planning",
                    data={
                        "agent": "planning",
                        "plan": ar["plan"],
                    },
                )
                yield Event(
                    type=EventType.ORCHESTRATOR_DONE,
                    data={
                        "response_text": ar.get("answer", ""),
                        "decision": decision.decision,
                        "agents_used": agents_used,
                        "result_for_ui": {"plan": ar["plan"]},
                        "elapsed_ms": _elapsed_ms(start_time),
                    },
                )
                return  # Skip synthesis — plan card is the response

            # --- STEP READY ---
            if ar.get("step_execution") and ar.get("status") == "step_ready":
                step_exec = ar["step_execution"]

                yield Event(
                    type=EventType.PLAN_STEP_STARTED,
                    agent_name=step_exec.get("agent"),
                    data={
                        "plan_id": step_exec.get("plan_id"),
                        "step_id": step_exec.get("step_id"),
                        "step_index": step_exec.get("step_index"),
                        "agent": step_exec["agent"],
                    },
                )

                # Build single-step plan for the normal executor
                single_step_plan = Plan(
                    reasoning=f"Plan step: {step_exec['task'][:100]}",
                    steps=[
                        Step(
                            agent_key=step_exec["agent"],
                            task=step_exec["task"],
                            # Several jobs per step is a service thing; on
                            # any other agent the flag only confused it.
                            batch_mode=step_exec["agent"] == "service",
                            plan_step={
                                "plan_id": step_exec.get("plan_id"),
                                "step_id": step_exec.get("step_id"),
                                "prior_groups": step_exec.get("prior_groups") or [],
                            },
                        )
                    ],
                )

                # Strip workflow_context before delegating to the
                # target agent.  workflow_context carries the full plan
                # (all steps, original query, plan description) which is
                # meant for the planning agent only.  Forwarding it to
                # the delegated agent leaks the full plan into its
                # system prompt, causing it to "helpfully" execute work
                # from future steps instead of just its own step.
                step_request = request.model_copy(
                    update={"workflow_context": None}
                )

                step_agent_results: list[dict[str, Any]] = []
                async for event in execute_plan(single_step_plan, registry, step_request):
                    yield event  # Forward all agent events
                    if event.type == EventType.AGENT_RESULT:
                        step_agent_results.append(event.data.get("result_for_ui", {}))
                    elif event.type == EventType.ORCHESTRATOR_ERROR:
                        # The delegated agent failed or hit its time limit.
                        # Before, this was dropped: the step came back empty,
                        # defaulted to "completed", and synthesis wrote "I
                        # don't have the current plan" (live, Oct 14).
                        err = dict(event.data or {})
                        step_agent_results.append({
                            **err,
                            "agent": err.get("agent") or step_exec.get("agent"),
                            "status": "error",
                            "answer": err.get("answer") or err.get("error") or "The step failed.",
                        })

                # Emit plan step result event
                step_result = step_agent_results[0] if step_agent_results else {
                    "agent": step_exec.get("agent"), "status": "error",
                    "answer": "The step did not return a result.",
                }
                step_status = step_result.get("status", "completed")

                # D4 (§4.2 C, minimal): jobs or groups the delegated agent
                # prepared under the plan gate get the same confirmation
                # question as a direct turn.  plan_context says which step
                # they belong to.  The 3a' scan above only sees the planning
                # agent's own result, never the delegated step's.
                step_ctx = {
                    "plan_id": step_exec.get("plan_id"),
                    "step_id": step_exec.get("step_id"),
                    "step_index": step_exec.get("step_index"),
                }
                step_outputs = merge_step_outputs(
                    step_result.get("step_outputs"),
                    {"values": extract_values(step_result.get("answer", ""), step_exec.get("expects"))},
                )
                step_blocked = list(step_result.get("blocked_actions") or [])
                if step_blocked and not (
                    step_result.get("submission_ids") or step_result.get("submission_id")
                ):
                    # D4 Phase 3: the step prepared jobs or groups under the
                    # plan gate.  The plan pauses on the question; Yes
                    # replays them and completes the step (3a'' above), No
                    # leaves it paused (Skip moves on), Other revises.
                    yield Event(
                        type=EventType.EXECUTION_BLOCKED,
                        agent_name=step_exec.get("agent"),
                        data={
                            "agent": step_exec.get("agent"),
                            "execution_mode": "plan",
                            "blocked_actions": step_blocked,
                            "original_query": request.query,
                            "plan_context": step_ctx,
                        },
                    )
                    yield Event(
                        type=EventType.PLAN_STEP_BLOCKED,
                        agent_name=step_exec.get("agent"),
                        data={
                            **step_ctx,
                            "agent": step_exec.get("agent"),
                            "summaries": [a.get("summary") for a in step_blocked],
                            "result_summary": step_result.get("answer", "")[:500],
                            "step_outputs": step_outputs,
                        },
                    )
                    yield Event(
                        type=EventType.ORCHESTRATOR_DONE,
                        data={
                            # Never empty: the gateway stores the question
                            # card on this message.
                            "response_text": step_result.get("answer")
                            or "This step is ready. Answer the question below to continue the plan.",
                            "decision": decision.decision,
                            "agents_used": agents_used,
                            "result_for_ui": step_result,
                            "elapsed_ms": _elapsed_ms(start_time),
                        },
                    )
                    return

                # --- WORKFLOW SUBMITTED ---
                # If the step submitted a long-running workflow to GoWe,
                # mark the step as completed (submission succeeded) but
                # pause the plan so the frontend can wait for the workflow
                # to finish before advancing to the next step.
                if step_result.get("submission_id") or step_result.get(
                    "submission_ids"
                ) or step_result.get("auto_submitted"):
                    # Step completed (the submission itself succeeded)
                    yield Event(
                        type=EventType.PLAN_STEP_COMPLETED,
                        agent_name=step_exec.get("agent"),
                        data={
                            **step_ctx,
                            "result_summary": step_result.get("answer", "")[:500],
                            "agent_result": step_result,
                            "step_outputs": step_outputs,
                        },
                    )
                    # Notify that a workflow was submitted and the plan
                    # should pause until the workflow reaches a terminal
                    # state (COMPLETED / FAILED / CANCELLED).
                    yield Event(
                        type=EventType.PLAN_WORKFLOW_SUBMITTED,
                        agent_name=step_exec.get("agent"),
                        data={
                            "plan_id": step_exec.get("plan_id"),
                            "step_id": step_exec.get("step_id"),
                            "step_index": step_exec.get("step_index"),
                            "workflow_id": step_result.get("workflow_id", ""),
                            "submission_id": step_result.get("submission_id", ""),
                            "submission_ids": step_result.get("submission_ids", []),
                            "result_summary": step_result.get("answer", "")[:500],
                            "step_outputs": step_outputs,
                        },
                    )
                    # Return early — skip synthesis and auto-advance.
                    # The gateway will register a workflow watch and the
                    # frontend will show a "waiting" state on the PlanCard.
                    yield Event(
                        type=EventType.ORCHESTRATOR_DONE,
                        data={
                            "response_text": step_result.get("answer", ""),
                            "decision": decision.decision,
                            "agents_used": agents_used,
                            "elapsed_ms": _elapsed_ms(start_time),
                        },
                    )
                    return

                if step_status in ("completed", "max_iterations"):
                    step_completed_data: dict[str, Any] = {
                        "plan_id": step_exec.get("plan_id"),
                        "step_id": step_exec.get("step_id"),
                        "step_index": step_exec.get("step_index"),
                        "result_summary": step_result.get("answer", "")[:500],
                        "agent_result": step_result,
                        "step_outputs": step_outputs,
                    }
                    if step_result.get("structured_data"):
                        step_completed_data["structured_data"] = step_result[
                            "structured_data"
                        ]
                    yield Event(
                        type=EventType.PLAN_STEP_COMPLETED,
                        agent_name=step_exec.get("agent"),
                        data=step_completed_data,
                    )

                elif step_status == "needs_input":
                    # The delegated agent called ask_clarification — it
                    # needs user input before it can finish this step.
                    # Emit a dedicated event so the frontend pauses the
                    # plan and shows the question.  The answer text
                    # (which describes the question) will flow through
                    # synthesis to become a visible chat message.
                    question_text = (
                        step_result.get("question")
                        or step_result.get("answer", "")
                    )
                    yield Event(
                        type=EventType.PLAN_STEP_NEEDS_INPUT,
                        agent_name=step_exec.get("agent"),
                        data={
                            "plan_id": step_exec.get("plan_id"),
                            "step_id": step_exec.get("step_id"),
                            "step_index": step_exec.get("step_index"),
                            "question": question_text,
                            "agent": step_exec.get("agent"),
                            # The step agent's ask_clarification questions:
                            # the gateway shows them as the questions card.
                            **({"questions": step_result["clarification_questions"]}
                               if step_result.get("clarification_questions") else {}),
                        },
                    )

                else:
                    yield Event(
                        type=EventType.PLAN_STEP_FAILED,
                        agent_name=step_exec.get("agent"),
                        data={
                            "plan_id": step_exec.get("plan_id"),
                            "step_id": step_exec.get("step_id"),
                            "step_index": step_exec.get("step_index"),
                            "error": step_result.get("answer", "Step failed"),
                        },
                    )

                # Replace agent_results so the synthesizer works on the
                # step result. The step result becomes the chat message.
                agent_results = [step_result]
                _planning_handled = True
                break  # Only handle one step_ready per request

            # --- DIRECT STEP COMPLETED ---
            # When a 'direct' step is executed, the planning agent
            # returns status="completed" with step_execution data.
            # No synthesis needed — the step result is emitted directly.
            if (
                ar.get("step_execution")
                and ar.get("status") == "completed"
                and ar["step_execution"].get("agent") == "direct"
            ):
                step_exec = ar["step_execution"]
                direct_answer, _ = filter_answer(
                    step_exec.get("direct_answer", ar.get("answer", "")),
                    turn_known_links,
                )

                yield Event(
                    type=EventType.PLAN_STEP_COMPLETED,
                    agent_name="planning",
                    data={
                        "plan_id": step_exec.get("plan_id"),
                        "step_id": step_exec.get("step_id"),
                        "step_index": step_exec.get("step_index"),
                        "result_summary": direct_answer[:500],
                        "agent_result": {
                            "agent": "planning",
                            "answer": direct_answer,
                            "status": "completed",
                        },
                    },
                )
                # Return early — skip synthesis. The PlanCard shows
                # the step result directly; no chat message needed.
                yield Event(
                    type=EventType.ORCHESTRATOR_DONE,
                    data={
                        "response_text": direct_answer,
                        "decision": decision.decision,
                        "agents_used": agents_used,
                        "elapsed_ms": _elapsed_ms(start_time),
                    },
                )
                return

        # ------------------------------------------------------------------
        # 4. SYNTHESIZE response
        # ------------------------------------------------------------------
        response_text = ""
        result_for_ui: dict[str, Any] = {}

        async for event in synthesize(request, agent_results, llm):
            yield event

            if event.type == EventType.SYNTHESIS_DONE:
                response_text = event.data.get("response_text", "")

        # Agent answers were filtered in dispatch_agent; a synthesized answer
        # can add links of its own, so filter it against every agent's tools.
        response_text, _ = filter_answer(response_text, turn_known_links)

        # Merge result_for_ui from all agent results
        if len(agent_results) == 1:
            result_for_ui = agent_results[0]
        elif agent_results:
            result_for_ui = {"agent_results": agent_results}

        # ------------------------------------------------------------------
        # 5. DONE
        # ------------------------------------------------------------------
        logger.info(
            f"Orchestration complete: decision={decision.decision}, "
            f"response_text={len(response_text)} chars, "
            f"preview={response_text[:80]!r}, "
            f"agents_used={agents_used}"
        )
        yield Event(
            type=EventType.ORCHESTRATOR_DONE,
            data={
                "response_text": response_text,
                "decision": decision.decision,
                "agents_used": agents_used,
                "tool_calls": tool_calls,
                "result_for_ui": result_for_ui,
                "elapsed_ms": _elapsed_ms(start_time),
            },
        )

    except Exception as e:
        logger.error(f"Orchestration failed: {e}", exc_info=True)
        yield error_event(
            message=f"Orchestration error: {e}",
            details={"elapsed_ms": _elapsed_ms(start_time)},
        )
        yield Event(
            type=EventType.ORCHESTRATOR_DONE,
            data={
                "response_text": (
                    "I encountered an error while processing your request. "
                    "Please try again."
                ),
                "decision": "error",
                "elapsed_ms": _elapsed_ms(start_time),
            },
        )


async def orchestrate_to_response(
    request: OrchestratorRequest,
    registry: AgentRegistry,
    llm: LLMClient,
    routing_llm: LLMClient | None = None,
) -> OrchestratorResponse:
    """Convenience wrapper: run orchestrate() and collect into an OrchestratorResponse.

    Useful for non-streaming callers that just want the final result.
    """
    response_text = ""
    agents_used: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    result_for_ui: dict[str, Any] = {}
    execution_trace: list[dict[str, Any]] = []
    status = "completed"
    turn_usage: dict[str, Any] | None = None

    async for event in orchestrate(request, registry, llm, routing_llm=routing_llm):
        execution_trace.append(
            {
                "type": event.type.value,
                "data": event.data,
                "agent_name": event.agent_name,
                "timestamp": event.timestamp,
            }
        )

        if event.type == EventType.ORCHESTRATOR_DONE:
            response_text = event.data.get("response_text", "")
            agents_used = event.data.get("agents_used", [])
            tool_calls = event.data.get("tool_calls", [])
            result_for_ui = event.data.get("result_for_ui", {})
            turn_usage = event.data.get("usage")
            if event.data.get("decision") == "error":
                status = "error"

        elif event.type == EventType.ORCHESTRATOR_ERROR:
            status = "error"

    return OrchestratorResponse(
        response_text=response_text,
        agent_used=agents_used[0] if agents_used else None,
        agents_used=agents_used,
        tool_calls=tool_calls,
        result_for_ui=result_for_ui,
        execution_trace=execution_trace,
        status=status,
        usage=turn_usage,
    )


def _plan_context(value: Any) -> dict[str, Any] | None:
    """``{plan_id, step_id, step_index}`` from a request's plan_context, or None."""
    if not isinstance(value, dict) or not value.get("plan_id"):
        return None
    return {
        "plan_id": value.get("plan_id"),
        "step_id": value.get("step_id"),
        "step_index": value.get("step_index"),
    }


def _elapsed_ms(start: float) -> float:
    """Calculate elapsed time in milliseconds."""
    return round((time.monotonic() - start) * 1000, 1)
