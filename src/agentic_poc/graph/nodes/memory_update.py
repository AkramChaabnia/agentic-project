"""Memory update node - persists salient facts after request completion."""

from __future__ import annotations

import logging

from agentic_poc.graph.state import AgentState

logger = logging.getLogger(__name__)


def memory_update(state: AgentState) -> dict:
    """Extract and persist salient facts from the completed workflow.

    Stores a summary of the query and key findings in Mem0.  Failures
    are non-blocking.

    Args:
        state: Current LangGraph agent state.

    Returns:
        Empty dict (no state mutations beyond memory side-effect).
    """
    final_response = state.get("final_response", "")
    session_id = state.get("session_id", "default")
    query = state.get("user_query", "")

    if not final_response:
        return {}

    try:
        from agentic_poc.memory.mem0_config import add_memory

        # Store the interaction summary
        summary = f"Query: {query}\nKey findings: {final_response[:500]}"
        add_memory(content=summary, user_id=session_id)
        logger.info("Memory updated for session %s", session_id)
    except Exception:
        logger.warning("Memory update failed - non-blocking", exc_info=True)

    return {}
