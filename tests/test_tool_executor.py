"""Tests for MCP tool argument validation."""

import asyncio

from agentic_poc.mcp import tool_executor
from agentic_poc.mcp.tool_executor import _execute_tool_call, _validate_tool_args


def test_validate_tool_args_accepts_valid_payload() -> None:
    """Known tools with required args should validate successfully."""
    ok, err = _validate_tool_args("jira_search", {"jql": "project = PAY"})
    assert ok is True
    assert err == ""


def test_validate_tool_args_rejects_missing_required() -> None:
    """Missing required keys should fail validation."""
    ok, err = _validate_tool_args("bitbucket_get_pr", {"project": "PAY", "repo": "svc"})
    assert ok is False
    assert "missing required keys" in err


def test_validate_tool_args_rejects_unexpected_keys() -> None:
    """Unexpected keys should fail validation."""
    ok, err = _validate_tool_args("confluence_get_page", {"page_id": "123", "hack": "x"})
    assert ok is False
    assert "unexpected keys" in err


def test_validate_tool_args_rejects_unknown_tool() -> None:
    """Unknown tool names should be rejected."""
    ok, err = _validate_tool_args("unknown_tool", {"a": 1})
    assert ok is False
    assert "unknown tool" in err


def test_execute_tool_call_times_out(monkeypatch) -> None:
    """Timeouts should be converted to deterministic tool errors."""

    async def _slow_tool_call(*_args, **_kwargs):
        await asyncio.sleep(0.05)
        return "never reached"

    monkeypatch.setattr(tool_executor, "_execute_tool_call_async", _slow_tool_call)
    monkeypatch.setattr(tool_executor, "TOOL_CALL_TIMEOUT_SECONDS", 0.01)

    result = _execute_tool_call("jira_search", {"jql": "project = PAY"}, settings=None)
    assert "TOOL ERROR: Timeout" in result
