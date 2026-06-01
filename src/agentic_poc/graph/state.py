"""LangGraph state definition - the single source of truth for the workflow."""

from __future__ import annotations

from typing import Annotated, Any

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from agentic_poc.models import ExecutionPlan


class AgentState(TypedDict):
    """Root LangGraph state - checkpointed after every node execution.

    Uses ``TypedDict`` (not Pydantic ``BaseModel``) as required by LangGraph.
    The ``messages`` field uses the ``add_messages`` reducer for LangChain
    message accumulation.
    """

    # Chat messages (with LangGraph's built-in reducer)
    messages: Annotated[list, add_messages]

    # Request context
    user_query: str
    session_id: str

    # Memory context (injected at start)
    memory_context: list[dict]

    # Execution plan from orchestrator
    plan: ExecutionPlan | None
    current_agent: str | None

    # Results from specialized agents
    agent_results: dict[str, Any]

    # Evaluation
    evaluation_passed: bool
    evaluation_retry_count: int

    # Output
    final_response: str | None
    requires_user_approval: bool
    pending_actions: list[dict]

    # Metrics
    total_tool_calls: int
