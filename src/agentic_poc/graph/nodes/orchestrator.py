"""Orchestrator node - intent classification + execution plan generation."""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_poc.graph.state import AgentState
from agentic_poc.llm import get_chat_model
from agentic_poc.models import AgentTask, ExecutionPlan, Intent

logger = logging.getLogger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

ORCHESTRATOR_SYSTEM_PROMPT = """\
You are the Orchestrator of an Agentic Engineering Intelligence System.

Your job is to:
1. Classify the user's intent into one of:
   delivery_analysis, planning_request, knowledge_query, documentation_action, multi_domain
2. Decompose the request into sub-tasks for specialized agents
3. Return a structured JSON execution plan

Available agents:
- "delivery": Sprint analytics, risk detection, velocity analysis (uses Jira)
- "knowledge": Documentation search, staleness detection, ADR generation (uses Confluence)
- "planning": Epic/story generation, requirements structuring (uses Jira + Confluence)

IMPORTANT: Respond ONLY with valid JSON matching this schema:
{
  "intent": "<one of the intent types>",
  "tasks": [
    {
      "id": "task_1",
      "agent": "<delivery|knowledge|planning>",
      "instruction": "<clear instruction for the agent>",
      "depends_on": []
    }
  ],
  "requires_hitl": false
}

Set requires_hitl to true if the user is asking to create or modify content (tickets, pages).
"""


def orchestrate(state: AgentState) -> dict:
    """Classify user intent and generate an execution plan.

    Invokes the LLM to decompose the user query into an ``ExecutionPlan``
    with one or more ``AgentTask`` items routed to specialized agents.

    Args:
        state: Current LangGraph agent state.

    Returns:
        State update dict containing the ``plan`` and LLM messages.
    """
    llm = get_chat_model()
    query = state["user_query"]
    memory_ctx = state.get("memory_context", [])

    # Build context string from memories
    context_str = ""
    if memory_ctx:
        context_str = "\n\nRelevant context from memory:\n" + "\n".join(
            f"- {m.get('memory', m.get('text', str(m)))}" for m in memory_ctx
        )

    messages = [
        SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
        HumanMessage(content=f"User query: {query}{context_str}"),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    # Parse JSON from response (handle markdown code blocks)
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    # Some providers occasionally return raw control chars in otherwise valid JSON.
    content = _CONTROL_CHARS_RE.sub("", content)

    try:
        try:
            plan_data = json.loads(content)
        except json.JSONDecodeError:
            # Some providers emit unescaped control chars in strings.
            plan_data = json.loads(content, strict=False)
        plan = ExecutionPlan(
            intent=Intent(plan_data["intent"]),
            tasks=[AgentTask(**t) for t in plan_data["tasks"]],
            requires_hitl=plan_data.get("requires_hitl", False),
        )
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        logger.error("Failed to parse orchestrator plan: %s", e)
        # Fallback: single knowledge query
        plan = ExecutionPlan(
            intent=Intent.KNOWLEDGE_QUERY,
            tasks=[
                AgentTask(
                    id="task_1",
                    agent="knowledge",
                    instruction=query,
                )
            ],
        )

    logger.info("Orchestrator plan: intent=%s, tasks=%d", plan.intent, len(plan.tasks))
    return {
        "plan": plan,
        "messages": [response],
    }
