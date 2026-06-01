"""Delivery Intelligence Agent - Sprint analytics, risk detection, velocity analysis."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage

from agentic_poc.graph.state import AgentState
from agentic_poc.mcp.tool_executor import AGENT_TOOLS, run_agent_with_tools

logger = logging.getLogger(__name__)

DELIVERY_SYSTEM_PROMPT = """\
You are the Delivery Intelligence Agent of an Agentic Engineering Intelligence System.

Your capabilities:
1. Analyze sprint health using Jira data (JQL queries)
2. Detect blockers and risk factors
3. Calculate velocity metrics
4. Identify tickets approaching SLA breach
5. List Bitbucket repositories and pull requests

You have access to tools for Jira search, issue lookup, and Bitbucket operations.
USE THE TOOLS to fetch real data - do not make up issue keys or metrics.

When analyzing sprints:
- Report completion rate, remaining story points, velocity delta
- Flag tickets in Blocked status > 3 days
- Score risk as LOW / MEDIUM / HIGH / CRITICAL with clear justification
- Include ticket keys in your analysis for traceability

When asked about available tools, list the names and descriptions of the tools you have.

Provide quantitative analysis with supporting data.
"""


def delivery_agent(state: AgentState) -> dict:
    """Execute delivery/sprint analysis tasks using Jira + Bitbucket via MCP.

    Args:
        state: Current LangGraph agent state.

    Returns:
        State update dict with ``agent_results`` and messages.
    """
    plan = state.get("plan")
    if not plan:
        return {"agent_results": state.get("agent_results", {})}

    tasks = [t for t in plan.tasks if t.agent == "delivery"]
    if not tasks:
        return {"agent_results": state.get("agent_results", {})}

    results = state.get("agent_results", {})
    tools = AGENT_TOOLS["delivery"]

    for task in tasks:
        logger.info("Delivery agent executing task: %s", task.id)

        response_text = run_agent_with_tools(
            system_prompt=DELIVERY_SYSTEM_PROMPT,
            task_instruction=task.instruction,
            tools=tools,
        )

        task.status = "completed"
        task.result = {"response": response_text}
        results[task.id] = {
            "agent": "delivery",
            "instruction": task.instruction,
            "response": response_text,
        }

    return {
        "agent_results": results,
        "current_agent": "delivery",
        "messages": [AIMessage(content=f"[Delivery Agent] Completed {len(tasks)} task(s)")],
    }
