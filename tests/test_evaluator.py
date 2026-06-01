"""Tests for evaluator retry behavior."""

from agentic_poc.graph.nodes.evaluator import evaluator, should_retry
from agentic_poc.models import AgentTask, ExecutionPlan, Intent


def _plan() -> ExecutionPlan:
    return ExecutionPlan(
        intent=Intent.KNOWLEDGE_QUERY,
        tasks=[AgentTask(id="t1", agent="knowledge", instruction="do thing")],
    )


def test_evaluator_pass_resets_retry_count() -> None:
    """Passing evaluation should reset retry count and route to synthesize."""
    state = {
        "plan": _plan(),
        "agent_results": {"t1": {"response": "valid response content"}},
        "evaluation_retry_count": 1,
    }

    out = evaluator(state)
    assert out["evaluation_passed"] is True
    assert out["evaluation_retry_count"] == 0
    assert should_retry({**state, **out}) == "synthesize"


def test_evaluator_fail_increments_retry_and_routes_retry() -> None:
    """First failed evaluation should route to retry."""
    state = {
        "plan": _plan(),
        "agent_results": {"t1": {"response": "short"}},
        "evaluation_retry_count": 0,
    }

    out = evaluator(state)
    assert out["evaluation_passed"] is False
    assert out["evaluation_retry_count"] == 1
    assert should_retry({**state, **out}) == "retry"


def test_evaluator_fail_after_retry_routes_synthesize() -> None:
    """After max retries, failed evaluation should synthesize with degradation."""
    state = {
        "plan": _plan(),
        "agent_results": {},
        "evaluation_retry_count": 1,
    }

    out = evaluator(state)
    assert out["evaluation_passed"] is False
    assert out["evaluation_retry_count"] == 2
    assert should_retry({**state, **out}) == "synthesize"
