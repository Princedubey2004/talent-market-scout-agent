"""Core LangGraph workflow definition for Talent Market Scout Agent.

Wires together the intake, human-in-the-loop clarification, search planning,
job fetching (with bounded retries), market analysis, and reporting nodes
using a `MemorySaver` checkpointer.
"""

from typing import Literal, Optional
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.nodes import (
    analysis_node,
    clarification_node,
    fetching_node,
    intake_node,
    planning_node,
    reporting_node,
)
from app.state import TalentMarketScoutState

MAX_FETCH_RETRIES = 2
DEFAULT_TARGET_POSTINGS = 20


def build_thread_config(thread_id: Optional[str] = None) -> dict[str, dict[str, str]]:
    """Build a stable LangGraph checkpoint config for a conversation thread.

    Important:
        The caller must generate a `thread_id` once at the start of a workflow
        run and pass **the exact same `thread_id`** to `build_thread_config()`
        for all subsequent `Command(resume=...)` calls. Do not generate a new
        thread ID when resuming an interrupted run, or LangGraph will not find
        the saved checkpoint state.

    Args:
        thread_id: Existing thread identifier to reuse across turns, or `None`
            to generate a new UUID4-based thread identifier for an initial run.

    Returns:
        LangGraph runnable config dictionary containing `configurable.thread_id`.
    """
    resolved_id = (thread_id or "").strip() or f"scout-{uuid4()}"
    return {"configurable": {"thread_id": resolved_id}}


def route_after_intake(
    state: TalentMarketScoutState,
) -> Literal["planning_node", "clarification_node"]:
    """Route clear requests to planning and unclear requests to clarification.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Next node name: `"planning_node"` or `"clarification_node"`.
    """
    if state.get("is_request_clear"):
        return "planning_node"
    return "clarification_node"


def route_after_fetching(
    state: TalentMarketScoutState,
) -> Literal["analysis_node", "fetching_node"]:
    """Route to analysis when postings suffice or max retries are reached.

    Args:
        state: Current `TalentMarketScoutState` dictionary.

    Returns:
        Next node name: `"analysis_node"` or `"fetching_node"`.
    """
    unique_postings = state.get("unique_postings") or []
    target_postings = state.get("target_postings") or DEFAULT_TARGET_POSTINGS
    retry_count = state.get("retry_count", 0)
    search_complete = bool(state.get("search_complete"))

    if search_complete or len(unique_postings) >= target_postings:
        return "analysis_node"
    if retry_count >= MAX_FETCH_RETRIES:
        return "analysis_node"
    return "fetching_node"


def build_graph(
    checkpointer: Optional[MemorySaver] = None,
) -> CompiledStateGraph:
    """Construct and compile the Talent Market Scout `StateGraph`.

    Args:
        checkpointer: Optional `MemorySaver` instance for state persistence and
            human-in-the-loop `interrupt()` / `Command(resume=...)` support.

    Returns:
        Compiled LangGraph `CompiledStateGraph`.
    """
    workflow = StateGraph(TalentMarketScoutState)

    workflow.add_node("intake_node", intake_node)
    workflow.add_node("clarification_node", clarification_node)
    workflow.add_node("planning_node", planning_node)
    workflow.add_node("fetching_node", fetching_node)
    workflow.add_node("analysis_node", analysis_node)
    workflow.add_node("reporting_node", reporting_node)

    workflow.add_edge(START, "intake_node")
    workflow.add_conditional_edges(
        "intake_node",
        route_after_intake,
        {
            "planning_node": "planning_node",
            "clarification_node": "clarification_node",
        },
    )
    workflow.add_edge("clarification_node", "planning_node")
    workflow.add_edge("planning_node", "fetching_node")
    workflow.add_conditional_edges(
        "fetching_node",
        route_after_fetching,
        {
            "analysis_node": "analysis_node",
            "fetching_node": "fetching_node",
        },
    )
    workflow.add_edge("analysis_node", "reporting_node")
    workflow.add_edge("reporting_node", END)

    resolved_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=resolved_checkpointer)


checkpointer = MemorySaver()
talent_market_scout_graph = build_graph(checkpointer=checkpointer)

__all__ = [
    "Command",
    "DEFAULT_TARGET_POSTINGS",
    "MAX_FETCH_RETRIES",
    "build_graph",
    "build_thread_config",
    "checkpointer",
    "route_after_fetching",
    "route_after_intake",
    "talent_market_scout_graph",
]
