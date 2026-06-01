"""Tests for specialized agent nodes."""

from agentic_poc.graph.nodes.delivery import delivery_agent
from agentic_poc.graph.nodes.knowledge import knowledge_agent
from agentic_poc.graph.nodes.planning import planning_agent
from agentic_poc.models import AgentTask, ExecutionPlan, Intent


def _base_state(plan: ExecutionPlan) -> dict:
    return {
        "messages": [],
        "user_query": "test query",
        "session_id": "s1",
        "memory_context": [],
        "plan": plan,
        "current_agent": None,
        "agent_results": {},
        "evaluation_passed": False,
        "evaluation_retry_count": 0,
        "final_response": None,
        "requires_user_approval": False,
        "pending_actions": [],
        "total_tool_calls": 0,
    }


def test_knowledge_agent_executes_knowledge_tasks(monkeypatch):
    monkeypatch.setattr(
        "agentic_poc.graph.nodes.knowledge.run_agent_with_tools",
        lambda **kwargs: "knowledge response",
    )

    plan = ExecutionPlan(
        intent=Intent.KNOWLEDGE_QUERY,
        tasks=[AgentTask(id="k1", agent="knowledge", instruction="find docs")],
    )
    result = knowledge_agent(_base_state(plan))

    assert result["current_agent"] == "knowledge"
    assert "k1" in result["agent_results"]
    assert result["agent_results"]["k1"]["response"] == "knowledge response"


def test_delivery_agent_executes_delivery_tasks(monkeypatch):
    monkeypatch.setattr(
        "agentic_poc.graph.nodes.delivery.run_agent_with_tools",
        lambda **kwargs: "delivery response",
    )

    plan = ExecutionPlan(
        intent=Intent.DELIVERY_ANALYSIS,
        tasks=[AgentTask(id="d1", agent="delivery", instruction="analyze sprint")],
    )
    result = delivery_agent(_base_state(plan))

    assert result["current_agent"] == "delivery"
    assert "d1" in result["agent_results"]
    assert result["agent_results"]["d1"]["response"] == "delivery response"


def test_planning_agent_executes_planning_tasks(monkeypatch):
    monkeypatch.setattr(
        "agentic_poc.graph.nodes.planning.run_agent_with_tools",
        lambda **kwargs: "planning response",
    )

    plan = ExecutionPlan(
        intent=Intent.PLANNING_REQUEST,
        tasks=[AgentTask(id="p1", agent="planning", instruction="create epic")],
        requires_hitl=True,
    )
    result = planning_agent(_base_state(plan))

    assert result["current_agent"] == "planning"
    assert result["requires_user_approval"] is True
    assert "p1" in result["agent_results"]
    assert result["agent_results"]["p1"]["response"] == "planning response"
