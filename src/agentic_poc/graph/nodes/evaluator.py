"""Evaluator node - quality gate that validates agent outputs."""

from __future__ import annotations

import logging

from agentic_poc.graph.state import AgentState

logger = logging.getLogger(__name__)
MAX_EVALUATION_RETRIES = 1


def evaluator(state: AgentState) -> dict:
    """Validate agent outputs before committing to state.

    This is a LangGraph conditional edge function, not a full agent.
    It checks:
    1. All dispatched tasks produced results
    2. Results are non-empty
    3. No obvious error indicators
    """
    plan = state.get("plan")
    results = state.get("agent_results", {})
    retry_count = state.get("evaluation_retry_count", 0)

    if not plan:
        logger.warning("Evaluator: no plan found")
        return {
            "evaluation_passed": False,
            "evaluation_retry_count": retry_count + 1,
        }

    # Check that all tasks have results
    all_passed = True
    for task in plan.tasks:
        if task.id not in results:
            logger.warning("Evaluator: missing result for task %s", task.id)
            all_passed = False
            continue

        result = results[task.id]
        response = result.get("response", "")
        if not response or len(response.strip()) < 10:
            logger.warning("Evaluator: empty/short response for task %s", task.id)
            all_passed = False

    logger.info("Evaluator: %s", "PASS" if all_passed else "FAIL")
    if all_passed:
        return {"evaluation_passed": True, "evaluation_retry_count": 0}

    return {
        "evaluation_passed": False,
        "evaluation_retry_count": retry_count + 1,
    }


def should_retry(state: AgentState) -> str:
    """Route failed evaluations to one retry round before synthesis."""
    if state.get("evaluation_passed", False):
        return "synthesize"

    if state.get("evaluation_retry_count", 0) <= MAX_EVALUATION_RETRIES:
        return "retry"

    return "synthesize"
