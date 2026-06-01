"""MCP client wrapper - connects to mcp-atlassian and mcp-bitbucket servers."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agentic_poc.config import Settings, get_settings
from agentic_poc.mcp.access_control import TeamScopeAccessController

logger = logging.getLogger(__name__)


class MCPClient:
    """Thin wrapper around MCP stdio client sessions.

    Manages lifecycle for ``mcp-atlassian`` (Jira + Confluence) and
    ``mcp-bitbucket`` servers.  All tool calls are subject to team-scope
    access control.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._access = TeamScopeAccessController(self._settings)

    # ── Server parameter builders ─────────────────────────────────────────

    def _atlassian_params(self) -> StdioServerParameters:
        env = {
            "JIRA_URL": self._settings.jira_url,
            "JIRA_PERSONAL_TOKEN": self._settings.jira_personal_token,
            "CONFLUENCE_URL": self._settings.confluence_url,
            "CONFLUENCE_PERSONAL_TOKEN": self._settings.confluence_personal_token,
            "JIRA_SSL_VERIFY": str(self._settings.ssl_verify).lower(),
            "CONFLUENCE_SSL_VERIFY": str(self._settings.ssl_verify).lower(),
            # Suppress mcp-atlassian TOOLSETS default-change warning.
            "TOOLSETS": "all",
        }
        return StdioServerParameters(
            command="uvx",
            args=["mcp-atlassian"],
            env=env,
        )

    def _bitbucket_params(self) -> StdioServerParameters:
        env = {
            "BITBUCKET_URL": self._settings.bitbucket_url,
            "BITBUCKET_TOKEN": self._settings.bitbucket_token,
        }
        return StdioServerParameters(
            command="npx",
            args=["-y", "@anthropic/mcp-bitbucket"],
            env=env,
        )

    # ── Public API ────────────────────────────────────────────────────────

    @asynccontextmanager
    async def connect(self, server: str = "atlassian"):
        """Context manager that yields a connected ClientSession.

        Args:
            server: "atlassian" or "bitbucket"
        """
        params = self._atlassian_params() if server == "atlassian" else self._bitbucket_params()
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            logger.info("MCP session initialized for %s", server)
            yield session

    async def list_tools(self, session: ClientSession) -> list[dict[str, Any]]:
        """List all available tools from a connected MCP session.

        Args:
            session: An initialized ``ClientSession``.

        Returns:
            List of tool descriptors with name, description, and input schema.
        """
        result = await session.list_tools()
        return [
            {"name": t.name, "description": t.description, "schema": t.inputSchema}
            for t in result.tools
        ]

    async def call_tool(
        self, session: ClientSession, tool_name: str, arguments: dict[str, Any]
    ) -> Any:
        """Call a specific MCP tool and return the parsed result.

        Args:
            session: An initialized ``ClientSession``.
            tool_name: Name of the MCP tool to invoke.
            arguments: Tool arguments (validated by access control first).

        Returns:
            Parsed JSON response, plain text, or list of text blocks.
        """
        scoped_arguments = self._access.enforce(tool_name, arguments)
        logger.info("Calling MCP tool: %s(%s)", tool_name, json.dumps(scoped_arguments)[:200])
        result = await session.call_tool(tool_name, arguments=scoped_arguments)
        # MCP returns content blocks - extract text content
        texts = [block.text for block in result.content if hasattr(block, "text")]
        if len(texts) == 1:
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError:
                return texts[0]
        return texts
