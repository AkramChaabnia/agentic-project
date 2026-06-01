"""Planning & Requirements Agent - Epic/story generation, dependency detection."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage

from agentic_poc.graph.state import AgentState
from agentic_poc.mcp.tool_executor import AGENT_TOOLS, run_agent_with_tools

logger = logging.getLogger(__name__)

PLANNING_SYSTEM_PROMPT = """\
You are the Planning & Requirements Agent of an Agentic Engineering Intelligence System.

Your capabilities:
1. Generate structured Epics and User Stories from high-level feature descriptions
2. Detect dependencies between tickets
3. Reference existing Confluence documentation for architectural context
4. Structure requirements with acceptance criteria

USE THE TOOLS to search Jira for existing issues and Confluence for context - do not guess.

When generating stories:
- Each story must have: title, description, acceptance_criteria (min 2),
  story_points (Fibonacci: 1,2,3,5,8,13), priority
- Epics must have: title, description, business_value, and at least 2 stories
- Include dependency references to other Jira tickets where relevant

ALL write operations (creating tickets) require human approval. Generate the content
but clearly mark it as "PENDING HUMAN APPROVAL" before any write operation.

Respond with well-structured JSON for Epics/Stories.
"""


def planning_agent(state: AgentState) -> dict:
    """Execute planning/requirements tasks using Jira + Confluence via MCP.

    Args:
        state: Current LangGraph agent state.

    Returns:
        State update dict with ``agent_results`` and messages.
    """
    plan = state.get("plan")
    if not plan:
        return {"agent_results": state.get("agent_results", {})}

    tasks = [t for t in plan.tasks if t.agent == "planning"]
    if not tasks:
        return {"agent_results": state.get("agent_results", {})}

    results = state.get("agent_results", {})
    tools = AGENT_TOOLS["planning"]

    for task in tasks:
        logger.info("Planning agent executing task: %s", task.id)

        response_text = run_agent_with_tools(
            system_prompt=PLANNING_SYSTEM_PROMPT,
            task_instruction=task.instruction,
            tools=tools,
        )

        task.status = "completed"
        task.result = {"response": response_text}
        results[task.id] = {
            "agent": "planning",
            "instruction": task.instruction,
            "response": response_text,
            "requires_approval": plan.requires_hitl,
        }

    return {
        "agent_results": results,
        "current_agent": "planning",
        "messages": [AIMessage(content=f"[Planning Agent] Completed {len(tasks)} task(s)")],
        "requires_user_approval": plan.requires_hitl,
    }
