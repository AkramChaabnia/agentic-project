"""LangGraph graph construction - wires all nodes and edges together."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agentic_poc.graph.nodes.delivery import delivery_agent
from agentic_poc.graph.nodes.evaluator import evaluator, should_retry
from agentic_poc.graph.nodes.knowledge import knowledge_agent
from agentic_poc.graph.nodes.memory_recall import memory_recall
from agentic_poc.graph.nodes.memory_update import memory_update
from agentic_poc.graph.nodes.orchestrator import orchestrate
from agentic_poc.graph.nodes.planning import planning_agent
from agentic_poc.graph.nodes.synthesize import synthesize
from agentic_poc.graph.state import AgentState

logger = logging.getLogger(__name__)


def _dispatch_route(state: AgentState) -> list[str]:
    """Route to the appropriate agent node(s) based on the execution plan.

    Returns a list of node names for LangGraph's conditional branching.
    For multi_domain intent, returns multiple agents for parallel fan-out.
    """
    plan = state.get("plan")
    if not plan:
        return ["synthesize"]

    agents_needed = {t.agent for t in plan.tasks}

    # Map agent names to node names
    node_map = {
        "knowledge": "knowledge_agent",
        "delivery": "delivery_agent",
        "planning": "planning_agent",
    }

    nodes = [node_map[a] for a in agents_needed if a in node_map]
    return nodes if nodes else ["synthesize"]


def build_graph(checkpointer: Any | None = None) -> StateGraph:
    """Build and compile the LangGraph agent workflow.

    The graph follows the flow::

        memory_recall → orchestrate → agent(s) → evaluator → synthesize → memory_update

    Args:
        checkpointer: LangGraph checkpointer for state persistence.
            Defaults to an in-memory ``MemorySaver``.

    Returns:
        Compiled ``StateGraph`` ready for ``.invoke()`` or ``.stream()``.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = StateGraph(AgentState)

    # ── Add nodes ─────────────────────────────────────────────────────────
    graph.add_node("memory_recall", memory_recall)
    graph.add_node("orchestrate", orchestrate)
    graph.add_node("knowledge_agent", knowledge_agent)
    graph.add_node("delivery_agent", delivery_agent)
    graph.add_node("planning_agent", planning_agent)
    graph.add_node("evaluator", evaluator)
    graph.add_node("synthesize", synthesize)
    graph.add_node("memory_update", memory_update)

    # ── Set entry point ───────────────────────────────────────────────────
    graph.set_entry_point("memory_recall")

    # ── Add edges ─────────────────────────────────────────────────────────

    # memory_recall → orchestrate
    graph.add_edge("memory_recall", "orchestrate")

    # orchestrate → dispatch to agent(s) via conditional edge
    graph.add_conditional_edges(
        "orchestrate",
        _dispatch_route,
        {
            "knowledge_agent": "knowledge_agent",
            "delivery_agent": "delivery_agent",
            "planning_agent": "planning_agent",
            "synthesize": "synthesize",
        },
    )

    # Each agent → evaluator
    graph.add_edge("knowledge_agent", "evaluator")
    graph.add_edge("delivery_agent", "evaluator")
    graph.add_edge("planning_agent", "evaluator")

    # evaluator → synthesize or retry via orchestrate
    graph.add_conditional_edges(
        "evaluator",
        should_retry,
        {
            "synthesize": "synthesize",
            "retry": "orchestrate",
        },
    )

    # synthesize → memory_update → END
    graph.add_edge("synthesize", "memory_update")
    graph.add_edge("memory_update", END)

    # ── Compile ───────────────────────────────────────────────────────────
    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("LangGraph compiled with %d nodes", len(graph.nodes))
    return compiled
