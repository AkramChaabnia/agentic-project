"""Tests for Pydantic models."""

import pytest
from pydantic import ValidationError

from agentic_poc.models import (
    AgentTask,
    Epic,
    ExecutionPlan,
    Intent,
    RiskAssessment,
    TaskStatus,
    UserStory,
)


def test_execution_plan():
    plan = ExecutionPlan(
        intent=Intent.DELIVERY_ANALYSIS,
        tasks=[
            AgentTask(id="t1", agent="delivery", instruction="Analyze sprint"),
        ],
    )
    assert plan.intent == Intent.DELIVERY_ANALYSIS
    assert len(plan.tasks) == 1
    assert plan.tasks[0].status == TaskStatus.PENDING


def test_risk_assessment():
    risk = RiskAssessment(
        sprint_name="Sprint 42",
        total_tickets=12,
        completed=7,
        blocked=3,
        risk_score="HIGH",
        summary="3 blockers detected",
    )
    assert risk.risk_score == "HIGH"


def test_user_story_requires_acceptance_criteria():
    with pytest.raises(ValidationError):
        UserStory(
            title="Test",
            description="Test",
            acceptance_criteria=[],  # min 2 required
            story_points=5,
        )


def test_epic_requires_stories():
    with pytest.raises(ValidationError):
        Epic(
            title="Test Epic",
            description="Test",
            business_value="Test value",
            stories=[],  # min 2 required
        )
