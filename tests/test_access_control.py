"""Tests for team-scope MCP access control."""

import pytest

from agentic_poc.config import Settings
from agentic_poc.mcp.access_control import AccessDeniedError, TeamScopeAccessController


def test_jira_search_adds_scope_when_missing_project_clause():
    settings = Settings(ALLOWED_JIRA_PROJECTS="PAY,AUTH")
    access = TeamScopeAccessController(settings)

    scoped = access.enforce("jira_search", {"jql": "status = Blocked"})

    assert "project in (AUTH, PAY)" in scoped["jql"]
    assert "status = Blocked" in scoped["jql"]


def test_jira_search_rejects_disallowed_project():
    settings = Settings(ALLOWED_JIRA_PROJECTS="PAY")
    access = TeamScopeAccessController(settings)

    with pytest.raises(AccessDeniedError):
        access.enforce("jira_search", {"jql": "project = AUTH AND status = Open"})


def test_jira_get_issue_rejects_outside_scope():
    settings = Settings(ALLOWED_JIRA_PROJECTS="PAY")
    access = TeamScopeAccessController(settings)

    with pytest.raises(AccessDeniedError):
        access.enforce("jira_get_issue", {"issue_key": "AUTH-123"})


def test_confluence_search_requires_space_when_scoped():
    settings = Settings(ALLOWED_CONFLUENCE_SPACES="ARCH")
    access = TeamScopeAccessController(settings)

    with pytest.raises(AccessDeniedError):
        access.enforce("confluence_search", {"query": "payment architecture"})


def test_confluence_search_rejects_disallowed_space():
    settings = Settings(ALLOWED_CONFLUENCE_SPACES="ARCH")
    access = TeamScopeAccessController(settings)

    with pytest.raises(AccessDeniedError):
        access.enforce("confluence_search", {"query": "x", "space_key": "HR"})


def test_bitbucket_scope_rejects_disallowed_repo():
    settings = Settings(ALLOWED_BITBUCKET_REPOS="payment-service")
    access = TeamScopeAccessController(settings)

    with pytest.raises(AccessDeniedError):
        access.enforce("bitbucket_get_pr", {"repo": "auth-service", "id": 42})


def test_unrestricted_scope_allows_calls():
    settings = Settings()
    access = TeamScopeAccessController(settings)

    args = {"jql": "status = Open"}
    assert access.enforce("jira_search", args) == args
