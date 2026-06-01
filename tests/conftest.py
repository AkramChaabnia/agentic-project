"""Shared test fixtures."""

import os

import pytest

from agentic_poc.config import get_settings
from agentic_poc.llm import _cached_chat_model, _cached_embeddings


@pytest.fixture(autouse=True)
def isolate_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests deterministic regardless of local .env or shell variables.

    Tests in this repository instantiate ``Settings()`` directly. On developer
    machines with populated ``.env`` files, those values can leak into tests and
    change expected defaults. We pin only the settings keys used by tests.
    """
    # Clear LRU caches so each test gets a fresh Settings/LLM instance built
    # from the monkeypatched environment rather than a cached one.
    get_settings.cache_clear()
    _cached_chat_model.cache_clear()
    _cached_embeddings.cache_clear()

    keys_to_clear = (
        "INTERNAL_LLM_URL",
        "INTERNAL_LLM_API_KEY",
        "LLM_PROFILE",
        "ALLOWED_JIRA_PROJECTS",
        "ALLOWED_CONFLUENCE_SPACES",
        "ALLOWED_BITBUCKET_PROJECTS",
        "ALLOWED_BITBUCKET_REPOS",
    )
    for key in keys_to_clear:
        if key in os.environ:
            monkeypatch.delenv(key, raising=False)

    # Explicitly set baseline defaults expected by tests.
    monkeypatch.setenv("LLM_PROFILE", "internal_staging")
    monkeypatch.setenv("INTERNAL_LLM_URL", "")
    monkeypatch.setenv("INTERNAL_LLM_API_KEY", "")
    monkeypatch.setenv("ALLOWED_JIRA_PROJECTS", "")
    monkeypatch.setenv("ALLOWED_CONFLUENCE_SPACES", "")
    monkeypatch.setenv("ALLOWED_BITBUCKET_PROJECTS", "")
    monkeypatch.setenv("ALLOWED_BITBUCKET_REPOS", "")


@pytest.fixture
def sample_query() -> str:
    return "Analyze Sprint 42 health and check if payment docs are up to date"


@pytest.fixture
def initial_state(sample_query: str) -> dict:
    return {
        "messages": [],
        "user_query": sample_query,
        "session_id": "test-session",
        "memory_context": [],
        "plan": None,
        "current_agent": None,
        "agent_results": {},
        "evaluation_passed": False,
        "final_response": None,
        "requires_user_approval": False,
        "pending_actions": [],
        "total_tool_calls": 0,
    }
