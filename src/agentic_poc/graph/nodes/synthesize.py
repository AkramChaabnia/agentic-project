"""Synthesize node - merges agent results into final response."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agentic_poc.graph.state import AgentState
from agentic_poc.llm import get_chat_model

logger = logging.getLogger(__name__)

SYNTHESIS_PROMPT = """\
You are the synthesis component of an Agentic Engineering Intelligence System.

You receive results from multiple specialized agents and must produce a single,
coherent, well-structured response for the user.

Rules:
- Merge results without losing important details
- Maintain source attribution (e.g., "According to Jira...", "From Confluence...")
- Highlight critical findings (blockers, risks, stale docs) prominently
- Use clear markdown formatting with headers and bullet points
- If any agent task failed or returned partial data, note the limitation

Produce a final response that directly answers the user's original query.
"""


def synthesize(state: AgentState) -> dict:
    """Merge all agent results into a final user-facing response.

    Uses the LLM to produce a coherent synthesis of outputs from all
    dispatched agents, with source attribution.

    Args:
        state: Current LangGraph agent state.

    Returns:
        State update dict containing ``final_response`` and messages.
    """
    results = state.get("agent_results", {})
    query = state["user_query"]

    if not results:
        return {
            "final_response": (
                "I wasn't able to gather enough information to answer your query. "
                "Please try rephrasing or being more specific."
            ),
            "messages": [AIMessage(content="No results to synthesize.")],
        }

    # Build context from all agent results
    agent_outputs = []
    for task_id, result in results.items():
        agent_outputs.append(
            f"### {result['agent'].title()} Agent - Task: {task_id}\n"
            f"**Instruction:** {result['instruction']}\n"
            f"**Response:**\n{result['response']}\n"
        )

    context = "\n---\n".join(agent_outputs)

    llm = get_chat_model()
    messages = [
        SystemMessage(content=SYNTHESIS_PROMPT),
        HumanMessage(
            content=f"Original user query: {query}\n\nAgent results to synthesize:\n\n{context}"
        ),
    ]

    response = llm.invoke(messages)
    logger.info("Synthesis complete (%d chars)", len(response.content))

    return {
        "final_response": response.content,
        "messages": [response],
    }
