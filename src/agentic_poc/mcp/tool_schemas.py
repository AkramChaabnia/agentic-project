"""Pydantic schemas for MCP tool inputs and outputs."""

from __future__ import annotations

from pydantic import BaseModel, Field

# ── Jira ──────────────────────────────────────────────────────────────────────


class JiraSearchParams(BaseModel):
    """Parameters for a Jira JQL search request."""

    jql: str = Field(..., description="JQL query string")
    max_results: int = Field(default=20, ge=1, le=50)


class JiraIssue(BaseModel):
    """Simplified representation of a Jira issue."""

    key: str
    summary: str
    status: str = ""
    assignee: str | None = None
    story_points: float | None = None
    labels: list[str] = Field(default_factory=list)
    priority: str = ""
    issue_type: str = ""


class JiraSearchResult(BaseModel):
    """Paginated result set from a Jira search."""

    total: int
    issues: list[JiraIssue]


# ── Confluence ────────────────────────────────────────────────────────────────


class ConfluenceSearchParams(BaseModel):
    """Parameters for a Confluence CQL / text search."""

    query: str = Field(..., description="CQL or text search query")
    space_key: str | None = None
    max_results: int = Field(default=10, ge=1, le=25)


class ConfluencePage(BaseModel):
    """Simplified representation of a Confluence page."""

    id: str
    title: str
    space_key: str = ""
    last_modified: str = ""
    excerpt: str = ""
    url: str = ""


class ConfluenceSearchResult(BaseModel):
    """Paginated result set from a Confluence search."""

    total: int
    pages: list[ConfluencePage]


# ── Bitbucket ─────────────────────────────────────────────────────────────────


class BitbucketPR(BaseModel):
    """Simplified representation of a Bitbucket pull request."""

    id: int
    title: str
    state: str = ""
    author: str = ""
    source_branch: str = ""
    target_branch: str = ""
    created_on: str = ""
