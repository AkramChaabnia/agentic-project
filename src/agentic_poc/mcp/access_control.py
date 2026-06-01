"""Team-scope access control for MCP tool calls.

This module enforces project/space restrictions so agents can only access
team-approved areas in Jira, Confluence, and Bitbucket.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentic_poc.config import Settings


class AccessDeniedError(PermissionError):
    """Raised when a tool call violates the configured team scope."""


@dataclass(slots=True)
class TeamScopeAccessController:
    """Enforce tool-level access policy based on allowed team scopes.

    Validates and sanitizes MCP tool arguments so agents can only access
    Jira projects, Confluence spaces, and Bitbucket repos listed in settings.
    """

    settings: Settings

    def enforce(self, tool_name: str, arguments: dict) -> dict:
        """Validate and sanitize tool arguments according to team scope policy.

        Args:
            tool_name: MCP tool name (e.g. ``jira_search``).
            arguments: Raw arguments dict from the LLM tool call.

        Returns:
            Sanitized arguments dict with scope constraints applied.

        Raises:
            AccessDeniedError: If the tool call targets resources outside
                the allowed team scope.
        """
        args = dict(arguments)

        if tool_name.startswith("jira_"):
            return self._enforce_jira(tool_name, args)
        if tool_name.startswith("confluence_"):
            return self._enforce_confluence(tool_name, args)
        if tool_name.startswith("bitbucket_"):
            return self._enforce_bitbucket(tool_name, args)
        return args

    def _enforce_jira(self, tool_name: str, args: dict) -> dict:
        allowed = set(self.settings.allowed_jira_projects)
        if not allowed:
            return args

        if tool_name == "jira_search":
            jql = str(args.get("jql", "")).strip()
            projects_in_query = self._extract_projects_from_jql(jql)

            if projects_in_query and not projects_in_query.issubset(allowed):
                disallowed = sorted(projects_in_query - allowed)
                raise AccessDeniedError(
                    f"Jira project(s) not allowed by team scope: {', '.join(disallowed)}"
                )

            if not projects_in_query:
                scope_clause = "project in (" + ", ".join(sorted(allowed)) + ")"
                args["jql"] = f"{scope_clause} AND ({jql})" if jql else scope_clause

            return args

        issue_key = self._get_first_present(args, "issue_key", "key", "parent")
        if issue_key:
            project_key = issue_key.split("-", 1)[0].upper()
            if project_key not in allowed:
                raise AccessDeniedError(
                    f"Issue '{issue_key}' is outside allowed"
                    f" Jira projects: {', '.join(sorted(allowed))}"
                )

        return args

    def _enforce_confluence(self, tool_name: str, args: dict) -> dict:
        allowed = set(self.settings.allowed_confluence_spaces)
        if not allowed:
            return args

        space = self._get_first_present(args, "space_key", "space", "spaceKey")
        if space:
            if str(space).upper() not in allowed:
                raise AccessDeniedError(
                    f"Confluence space '{space}' is outside"
                    f" allowed spaces: {', '.join(sorted(allowed))}"
                )
            return args

        if tool_name in {"confluence_search", "confluence_create_page", "confluence_update_page"}:
            raise AccessDeniedError(
                "Confluence call requires a space_key when ALLOWED_CONFLUENCE_SPACES is configured"
            )

        # confluence_get_page by page_id cannot be validated without metadata lookup
        return args

    def _enforce_bitbucket(self, _tool_name: str, args: dict) -> dict:
        allowed_projects = set(self.settings.allowed_bitbucket_projects)
        allowed_repos = set(self.settings.allowed_bitbucket_repos)
        if not allowed_projects and not allowed_repos:
            return args

        project = self._get_first_present(args, "project", "project_key", "projectKey")
        repo = self._get_first_present(args, "repo", "repository", "repo_slug", "slug")

        if project and allowed_projects and str(project).upper() not in allowed_projects:
            raise AccessDeniedError(
                f"Bitbucket project '{project}' is outside allowed"
                f" projects: {', '.join(sorted(allowed_projects))}"
            )

        if repo and allowed_repos and str(repo).lower() not in allowed_repos:
            raise AccessDeniedError(
                f"Bitbucket repository '{repo}' is outside allowed"
                f" repositories: {', '.join(sorted(allowed_repos))}"
            )

        return args

    @staticmethod
    def _get_first_present(data: dict, *keys: str):
        for key in keys:
            if key in data and data[key] not in (None, ""):
                return data[key]
        return None

    @staticmethod
    def _extract_projects_from_jql(jql: str) -> set[str]:
        projects: set[str] = set()

        direct_pattern = re.compile(r"\bproject\s*=\s*([A-Za-z][A-Za-z0-9_]*)", re.IGNORECASE)
        for match in direct_pattern.finditer(jql):
            projects.add(match.group(1).upper())

        in_pattern = re.compile(r"\bproject\s+in\s*\(([^)]*)\)", re.IGNORECASE)
        for match in in_pattern.finditer(jql):
            values = [item.strip().strip("\"'") for item in match.group(1).split(",")]
            projects.update(v.upper() for v in values if v)

        return projects
