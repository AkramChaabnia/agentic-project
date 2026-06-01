"""Tool execution layer - bridges LLM tool calls to MCP servers.

This module provides the ReAct-style tool execution loop:
1. LLM decides which tool(s) to call
2. We execute them via MCP
3. Feed results back to the LLM
4. Repeat until the LLM produces a final text response
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agentic_poc.config import Settings, get_settings
from agentic_poc.llm import get_chat_model
from agentic_poc.mcp.access_control import AccessDeniedError

logger = logging.getLogger(__name__)

# Maximum tool-call rounds to prevent runaway loops
MAX_TOOL_ROUNDS = 5
TOOL_CALL_TIMEOUT_SECONDS = 30


def _openai_tool_schema(name: str, description: str, parameters: dict) -> dict:
    """Build an OpenAI function-calling tool schema."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


# ── Tool definitions per agent ────────────────────────────────────────────

DELIVERY_TOOLS = [
    _openai_tool_schema(
        "jira_search",
        "Search Jira issues using JQL",
        {
            "type": "object",
            "properties": {
                "jql": {"type": "string", "description": "JQL query string"},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results (default 20)",
                    "default": 20,
                },
            },
            "required": ["jql"],
        },
    ),
    _openai_tool_schema(
        "jira_get_issue",
        "Get details of a specific Jira issue by key",
        {
            "type": "object",
            "properties": {
                "issue_key": {
                    "type": "string",
                    "description": "Jira issue key, e.g. PAY-101",
                },
            },
            "required": ["issue_key"],
        },
    ),
]

KNOWLEDGE_TOOLS = [
    _openai_tool_schema(
        "confluence_search",
        "Search Confluence pages with a text query",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text"},
                "space_key": {
                    "type": "string",
                    "description": "Confluence space key to restrict search",
                },
            },
            "required": ["query"],
        },
    ),
    _openai_tool_schema(
        "confluence_get_page",
        "Get a specific Confluence page by ID",
        {
            "type": "object",
            "properties": {
                "page_id": {
                    "type": "string",
                    "description": "The Confluence page ID",
                },
            },
            "required": ["page_id"],
        },
    ),
]

PLANNING_TOOLS = DELIVERY_TOOLS + KNOWLEDGE_TOOLS

BITBUCKET_TOOLS = [
    _openai_tool_schema(
        "bitbucket_list_repos",
        "List repositories in a Bitbucket project",
        {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "description": "Bitbucket project key",
                },
            },
            "required": ["project"],
        },
    ),
    _openai_tool_schema(
        "bitbucket_get_repo",
        "Get details of a specific Bitbucket repository",
        {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Project key"},
                "repo": {"type": "string", "description": "Repository slug"},
            },
            "required": ["project", "repo"],
        },
    ),
    _openai_tool_schema(
        "bitbucket_list_prs",
        "List pull requests for a repository",
        {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Project key"},
                "repo": {"type": "string", "description": "Repository slug"},
                "state": {
                    "type": "string",
                    "description": "PR state filter: OPEN, MERGED, DECLINED, ALL",
                    "default": "OPEN",
                },
            },
            "required": ["project", "repo"],
        },
    ),
    _openai_tool_schema(
        "bitbucket_get_pr",
        "Get details of a specific pull request",
        {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Project key"},
                "repo": {"type": "string", "description": "Repository slug"},
                "pr_id": {"type": "integer", "description": "Pull request ID"},
            },
            "required": ["project", "repo", "pr_id"],
        },
    ),
]

AGENT_TOOLS: dict[str, list[dict]] = {
    "delivery": DELIVERY_TOOLS + BITBUCKET_TOOLS,
    "knowledge": KNOWLEDGE_TOOLS,
    "planning": PLANNING_TOOLS,
}


TOOL_ARG_RULES: dict[str, dict[str, set[str]]] = {
    "jira_search": {"required": {"jql"}, "allowed": {"jql", "max_results"}},
    "jira_get_issue": {"required": {"issue_key"}, "allowed": {"issue_key"}},
    "confluence_search": {
        "required": {"query"},
        "allowed": {"query", "space_key"},
    },
    "confluence_get_page": {"required": {"page_id"}, "allowed": {"page_id"}},
    "bitbucket_list_repos": {"required": {"project"}, "allowed": {"project"}},
    "bitbucket_get_repo": {
        "required": {"project", "repo"},
        "allowed": {"project", "repo"},
    },
    "bitbucket_list_prs": {
        "required": {"project", "repo"},
        "allowed": {"project", "repo", "state"},
    },
    "bitbucket_get_pr": {
        "required": {"project", "repo", "pr_id"},
        "allowed": {"project", "repo", "pr_id"},
    },
}


def _validate_tool_args(tool_name: str, tool_args: Any) -> tuple[bool, str]:
    """Validate tool arguments before dispatching MCP calls.

    The LLM may produce malformed or unexpected keys. We enforce per-tool
    required and allowed keys to avoid accidental or unsafe argument passing.
    """
    if not isinstance(tool_args, dict):
        return False, "arguments must be an object"

    rules = TOOL_ARG_RULES.get(tool_name)
    if not rules:
        return False, f"unknown tool: {tool_name}"

    provided = set(tool_args.keys())
    missing = rules["required"] - provided
    if missing:
        return False, f"missing required keys: {', '.join(sorted(missing))}"

    unexpected = provided - rules["allowed"]
    if unexpected:
        return False, f"unexpected keys: {', '.join(sorted(unexpected))}"

    return True, ""


def _tool_server(tool_name: str) -> str:
    """Map a tool name to its MCP server."""
    if tool_name.startswith("jira_") or tool_name.startswith("confluence_"):
        return "atlassian"
    if tool_name.startswith("bitbucket_"):
        return "bitbucket"
    return "atlassian"


async def _execute_tool_call_async(
    tool_name: str,
    arguments: dict[str, Any],
    settings: Settings,
) -> str:
    """Execute a single tool call against the appropriate MCP server."""
    from agentic_poc.mcp.client import MCPClient

    client = MCPClient(settings)
    server = _tool_server(tool_name)

    try:
        async with client.connect(server) as session:
            result = await client.call_tool(session, tool_name, arguments)
            if isinstance(result, dict | list):
                return json.dumps(result, indent=2, default=str)
            return str(result)
    except AccessDeniedError as e:
        return f"ACCESS DENIED: {e}"
    except Exception as e:
        logger.warning("Tool call %s failed: %s", tool_name, e, exc_info=True)
        return f"TOOL ERROR: {type(e).__name__}: {e}"


def _execute_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    settings: Settings,
) -> str:
    """Sync wrapper around async MCP tool execution."""

    async def _run_with_timeout() -> str:
        return await asyncio.wait_for(
            _execute_tool_call_async(tool_name, arguments, settings),
            timeout=TOOL_CALL_TIMEOUT_SECONDS,
        )

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already inside an async loop - use a thread
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            try:
                return pool.submit(asyncio.run, _run_with_timeout()).result(
                    timeout=TOOL_CALL_TIMEOUT_SECONDS + 1,
                )
            except concurrent.futures.TimeoutError:
                return f"TOOL ERROR: Timeout after {TOOL_CALL_TIMEOUT_SECONDS}s"
    else:
        try:
            return asyncio.run(_run_with_timeout())
        except TimeoutError:
            return f"TOOL ERROR: Timeout after {TOOL_CALL_TIMEOUT_SECONDS}s"


def run_agent_with_tools(
    system_prompt: str,
    task_instruction: str,
    tools: list[dict],
    settings: Settings | None = None,
) -> str:
    """Run a ReAct-style tool-calling loop.

    1. Send system prompt + task to LLM with tool schemas bound.
    2. If LLM responds with tool_calls, execute them via MCP.
    3. Feed tool results back as ToolMessages.
    4. Repeat until LLM produces a text response or ``MAX_TOOL_ROUNDS``.

    Args:
        system_prompt: The agent persona system message.
        task_instruction: The concrete task for the agent.
        tools: OpenAI-format tool schemas to bind to the LLM.
        settings: Application settings.  Defaults to ``get_settings()``.

    Returns:
        The final LLM text response.
    """
    s = settings or get_settings()
    llm = get_chat_model(s)

    # Bind tools to the LLM for function calling
    llm_with_tools = llm.bind_tools(tools) if tools else llm

    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Task: {task_instruction}"),
    ]

    total_tool_calls = 0

    for round_num in range(MAX_TOOL_ROUNDS):
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        # If no tool calls, we have a final response
        if not response.tool_calls:
            return response.content

        # Execute each tool call
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call.get("id", f"call_{total_tool_calls}")

            logger.info(
                "Tool call [round %d]: %s(%s)",
                round_num + 1,
                tool_name,
                json.dumps(tool_args)[:200],
            )

            is_valid, validation_error = _validate_tool_args(tool_name, tool_args)
            if not is_valid:
                result = f"TOOL ERROR: invalid args for {tool_name}: {validation_error}"
            else:
                result = _execute_tool_call(tool_name, tool_args, s)
            total_tool_calls += 1

            logger.debug("Tool result [%s]: %s", tool_name, result[:500])

            messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=tool_call_id,
                )
            )

    # Rounds exhausted: messages end with ToolMessages; do NOT append HumanMessage
    # because Mistral (and some other providers) reject 'user' after 'tool'.
    # Invoke directly so the model synthesizes from collected tool results.
    final = llm_with_tools.invoke(messages)
    return final.content or "Unable to generate a complete response with available data."
