"""Knowledge Agent node - Confluence search, doc analysis, staleness detection."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage

from agentic_poc.graph.state import AgentState
from agentic_poc.mcp.tool_executor import AGENT_TOOLS, run_agent_with_tools

logger = logging.getLogger(__name__)

KNOWLEDGE_SYSTEM_PROMPT = """\
You are the Knowledge Agent of an Agentic Engineering Intelligence System.

Your capabilities:
1. Search Confluence documentation using the confluence_search tool
2. Retrieve specific pages using the confluence_get_page tool
3. Detect stale documentation by comparing last_modified dates
4. Generate ADRs (Architecture Decision Records) and technical specifications

USE THE TOOLS to fetch real data - do not make up page titles or content.

When analyzing documentation:
- Report page titles, last modified dates, and relevance
- Flag pages older than 90 days as potentially stale
- If asked to generate content, produce well-structured markdown

When asked about available tools, list the names and descriptions of the tools you have.

Respond with a clear, structured analysis. Include source references.
"""


def knowledge_agent(state: AgentState) -> dict:
    """Execute knowledge/documentation tasks using Confluence via MCP.

    Args:
        state: Current LangGraph agent state.

    Returns:
        State update dict with ``agent_results`` and messages.
    """
    plan = state.get("plan")
    if not plan:
        return {"agent_results": state.get("agent_results", {})}

    tasks = [t for t in plan.tasks if t.agent == "knowledge"]
    if not tasks:
        return {"agent_results": state.get("agent_results", {})}

    results = state.get("agent_results", {})
    tools = AGENT_TOOLS["knowledge"]

    for task in tasks:
        logger.info("Knowledge agent executing task: %s", task.id)

        response_text = run_agent_with_tools(
            system_prompt=KNOWLEDGE_SYSTEM_PROMPT,
            task_instruction=task.instruction,
            tools=tools,
        )

        task.status = "completed"
        task.result = {"response": response_text}
        results[task.id] = {
            "agent": "knowledge",
            "instruction": task.instruction,
            "response": response_text,
        }

    return {
        "agent_results": results,
        "current_agent": "knowledge",
        "messages": [AIMessage(content=f"[Knowledge Agent] Completed {len(tasks)} task(s)")],
    }
