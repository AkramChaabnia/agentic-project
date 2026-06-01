"""Pydantic models for agent state, data contracts, and tool I/O."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

# ── Enums ─────────────────────────────────────────────────────────────────────


class TaskStatus(StrEnum):
    """Lifecycle status of an agent task."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class Intent(StrEnum):
    """Classified user intent for orchestrator routing."""

    DELIVERY_ANALYSIS = "delivery_analysis"
    PLANNING_REQUEST = "planning_request"
    KNOWLEDGE_QUERY = "knowledge_query"
    DOCUMENTATION_ACTION = "documentation_action"
    MULTI_DOMAIN = "multi_domain"


# ── Execution Plan ────────────────────────────────────────────────────────────


class AgentTask(BaseModel):
    """A single sub-task dispatched to a specialized agent."""

    model_config = {"use_enum_values": True}

    id: str
    agent: str  # "knowledge" | "delivery" | "planning"
    instruction: str
    depends_on: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: dict | None = None
    error: str | None = None
    retries: int = 0
    max_retries: int = 2


class ExecutionPlan(BaseModel):
    """The Orchestrator's decomposition of a user request."""

    intent: Intent
    tasks: list[AgentTask]
    requires_hitl: bool = False


# ── Agent Output Models ───────────────────────────────────────────────────────


class UserStory(BaseModel):
    """A structured User Story for Jira."""

    title: str
    description: str
    acceptance_criteria: list[str] = Field(min_length=2)
    story_points: int
    priority: str = "Medium"
    labels: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)


class Epic(BaseModel):
    """A structured Epic containing one or more ``UserStory`` items."""

    title: str
    description: str
    business_value: str
    stories: list[UserStory] = Field(min_length=2)
    confluence_references: list[str] = Field(default_factory=list)


class RiskAssessment(BaseModel):
    """Sprint risk assessment produced by the Delivery agent."""

    sprint_name: str
    total_tickets: int = 0
    completed: int = 0
    blocked: int = 0
    velocity_current: float = 0.0
    velocity_average: float = 0.0
    risk_score: str = "UNKNOWN"  # LOW | MEDIUM | HIGH | CRITICAL
    blockers: list[dict] = Field(default_factory=list)
    summary: str = ""


class DocumentStaleness(BaseModel):
    """Staleness report for a Confluence page."""

    page_title: str
    page_id: str = ""
    last_modified: str | None = None
    days_since_update: int = 0
    linked_tickets: list[str] = Field(default_factory=list)
    is_stale: bool = False
    recommendation: str = ""


# ── Memory Metadata ──────────────────────────────────────────────────────────


class MemoryMetadata(BaseModel):
    """Metadata attached to every Mem0 memory entry."""

    source: str  # "jira" | "confluence" | "bitbucket" | "agent_output" | "user_input"
    entity_type: str  # "ticket" | "page" | "pr" | "sprint" | "service" | "decision"
    entity_id: str
    project_key: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


# ── Guardrails ────────────────────────────────────────────────────────────────

AGENT_GUARDRAILS = {
    "max_tool_calls_per_task": 5,
    "max_retries_per_task": 2,
    "max_total_llm_calls_per_request": 15,
    "max_tokens_per_request": 100_000,
    "agent_timeout_seconds": 120,
}
