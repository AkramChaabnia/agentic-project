"""Memory recall node - retrieves relevant context from Mem0 at request start."""

from __future__ import annotations

import logging

from agentic_poc.graph.state import AgentState

logger = logging.getLogger(__name__)


def memory_recall(state: AgentState) -> dict:
    """Retrieve relevant memories for the current query.

    Searches Mem0 for context related to the user query.  Failures are
    non-blocking - the graph continues without memory context.

    Args:
        state: Current LangGraph agent state.

    Returns:
        State update dict with ``memory_context`` list.
    """
    query = state["user_query"]
    session_id = state.get("session_id", "default")

    memories: list[dict] = []
    try:
        from agentic_poc.memory.mem0_config import search_memory

        results = search_memory(query=query, user_id=session_id, limit=5)
        memories = results if isinstance(results, list) else []
        logger.info("Retrieved %d memories for query", len(memories))
    except Exception:
        logger.warning("Memory recall failed - continuing without context", exc_info=True)

    return {"memory_context": memories}
