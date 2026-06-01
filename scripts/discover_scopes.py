#!/usr/bin/env python3
"""discover_scopes.py - List available Jira projects, Confluence spaces,
and Bitbucket projects/repos so you can populate ALLOWED_* env vars.

Usage:
    uv run python scripts/discover_scopes.py
    uv run python scripts/discover_scopes.py --jira-only
    uv run python scripts/discover_scopes.py --confluence-only
    uv run python scripts/discover_scopes.py --bitbucket-only

Reads connection details from .env (JIRA_URL, JIRA_PERSONAL_TOKEN, etc.).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=ROOT / ".env")

console = Console()

SSL_VERIFY = os.getenv("SSL_VERIFY", "false").lower() == "true"
USE_ENV_PROXY = os.getenv("USE_ENV_PROXY", "false").lower() == "true"

if not USE_ENV_PROXY:
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(var, None)


# ── Helpers ───────────────────────────────────────────────────────────────


def _get(client: httpx.Client, url: str) -> dict | list | None:
    """GET request with basic error handling."""
    try:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        console.print(f"  [red]HTTP {e.response.status_code}[/red]: {url}")
        if e.response.status_code == 401:
            console.print("  [dim]→ Token invalid or expired[/dim]")
        elif e.response.status_code == 403:
            console.print("  [dim]→ Insufficient permissions[/dim]")
        return None
    except httpx.ConnectError as e:
        console.print(f"  [red]Connection error[/red]: {e}")
        return None
    except httpx.ProxyError as e:
        console.print(f"  [red]Proxy error[/red]: {e}")
        console.print(
            "  [dim]→ If you see URLBlocked, rerun with USE_ENV_PROXY=false "
            "or allowlist Atlassian REST paths.[/dim]"
        )
        return None
    except httpx.ConnectTimeout:
        console.print(f"  [red]Timeout[/red]: {url}")
        return None


def _make_client(token: str) -> httpx.Client:
    return httpx.Client(
        verify=SSL_VERIFY,
        trust_env=USE_ENV_PROXY,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=15.0,
    )


# ── Jira ──────────────────────────────────────────────────────────────────


def discover_jira() -> None:
    """List all Jira projects the token has access to."""
    base = os.getenv("JIRA_URL", "").rstrip("/")
    token = os.getenv("JIRA_PERSONAL_TOKEN", "")
    if not base or not token:
        console.print("[yellow]⚠ JIRA_URL or JIRA_PERSONAL_TOKEN not set - skipping Jira[/yellow]")
        return

    console.print(f"\n[bold blue]Jira[/bold blue] - {base}")
    client = _make_client(token)

    data = _get(client, f"{base}/rest/api/2/project")
    client.close()
    if not data or not isinstance(data, list):
        return

    table = Table(title="Jira Projects")
    table.add_column("Key", style="cyan")
    table.add_column("Name")
    table.add_column("Lead")

    for p in sorted(data, key=lambda x: x.get("key", "")):
        lead = p.get("lead", {}).get("displayName", "-")
        table.add_row(p["key"], p["name"], lead)

    console.print(table)

    keys = ",".join(p["key"] for p in sorted(data, key=lambda x: x["key"]))
    console.print("\n[dim]Suggested .env value:[/dim]")
    console.print(f"  ALLOWED_JIRA_PROJECTS={keys}")


# ── Confluence ────────────────────────────────────────────────────────────


def discover_confluence() -> None:
    """List all Confluence spaces the token has access to."""
    base = os.getenv("CONFLUENCE_URL", "").rstrip("/")
    token = os.getenv("CONFLUENCE_PERSONAL_TOKEN", "")
    if not base or not token:
        console.print(
            "[yellow]⚠ CONFLUENCE_URL or CONFLUENCE_PERSONAL_TOKEN not set"
            " - skipping Confluence[/yellow]"
        )
        return

    console.print(f"\n[bold blue]Confluence[/bold blue] - {base}")
    client = _make_client(token)

    all_spaces: list[dict] = []
    start = 0
    limit = 100
    while True:
        data = _get(client, f"{base}/rest/api/space?limit={limit}&start={start}")
        if not data or not isinstance(data, dict):
            break
        results = data.get("results", [])
        all_spaces.extend(results)
        if data.get("size", 0) < limit:
            break
        start += limit

    client.close()

    if not all_spaces:
        console.print("  [yellow]No spaces found (or insufficient permissions)[/yellow]")
        return

    table = Table(title="Confluence Spaces")
    table.add_column("Key", style="cyan")
    table.add_column("Name")
    table.add_column("Type")

    for s in sorted(all_spaces, key=lambda x: x.get("key", "")):
        table.add_row(s["key"], s["name"], s.get("type", "-"))

    console.print(table)

    keys = ",".join(s["key"] for s in sorted(all_spaces, key=lambda x: x["key"]))
    console.print("\n[dim]Suggested .env value:[/dim]")
    console.print(f"  ALLOWED_CONFLUENCE_SPACES={keys}")


# ── Bitbucket ─────────────────────────────────────────────────────────────


def discover_bitbucket() -> None:
    """List all Bitbucket projects and repositories."""
    base = os.getenv("BITBUCKET_URL", "").rstrip("/")
    token = os.getenv("BITBUCKET_TOKEN", "") or os.getenv("BITBUCKET_PERSONAL_TOKEN", "")
    if not base or not token:
        console.print(
            "[yellow]⚠ BITBUCKET_URL or BITBUCKET_TOKEN not set - skipping Bitbucket[/yellow]"
        )
        return

    console.print(f"\n[bold blue]Bitbucket[/bold blue] - {base}")
    client = _make_client(token)

    # ── Projects ──
    all_projects: list[dict] = []
    start = 0
    limit = 100
    while True:
        data = _get(client, f"{base}/rest/api/1.0/projects?limit={limit}&start={start}")
        if not data or not isinstance(data, dict):
            break
        values = data.get("values", [])
        all_projects.extend(values)
        if data.get("isLastPage", True):
            break
        start = data.get("nextPageStart", start + limit)

    if all_projects:
        table = Table(title="Bitbucket Projects")
        table.add_column("Key", style="cyan")
        table.add_column("Name")
        for p in sorted(all_projects, key=lambda x: x.get("key", "")):
            table.add_row(p["key"], p["name"])
        console.print(table)

        keys = ",".join(p["key"] for p in sorted(all_projects, key=lambda x: x["key"]))
        console.print("\n[dim]Suggested .env value:[/dim]")
        console.print(f"  ALLOWED_BITBUCKET_PROJECTS={keys}")

    # ── Repos ──
    all_repos: list[dict] = []
    start = 0
    while True:
        data = _get(client, f"{base}/rest/api/1.0/repos?limit={limit}&start={start}")
        if not data or not isinstance(data, dict):
            break
        values = data.get("values", [])
        all_repos.extend(values)
        if data.get("isLastPage", True):
            break
        start = data.get("nextPageStart", start + limit)

    if all_repos:
        table = Table(title="Bitbucket Repositories")
        table.add_column("Project", style="cyan")
        table.add_column("Slug")
        table.add_column("Name")
        for r in sorted(
            all_repos,
            key=lambda x: (x.get("project", {}).get("key", ""), x.get("slug", "")),
        ):
            proj_key = r.get("project", {}).get("key", "-")
            table.add_row(proj_key, r["slug"], r.get("name", r["slug"]))
        console.print(table)

        slugs = ",".join(r["slug"] for r in sorted(all_repos, key=lambda x: x.get("slug", "")))
        console.print("\n[dim]Suggested .env value:[/dim]")
        console.print(f"  ALLOWED_BITBUCKET_REPOS={slugs}")

    client.close()


# ── Main ──────────────────────────────────────────────────────────────────


def main() -> None:
    args = set(sys.argv[1:])

    console.print("[bold]Discovering available scopes…[/bold]")
    console.print(
        f"[dim]SSL verify: {SSL_VERIFY} | use env proxy: {USE_ENV_PROXY} | .env: {ROOT / '.env'}[/dim]"
    )

    if "--jira-only" in args:
        discover_jira()
    elif "--confluence-only" in args:
        discover_confluence()
    elif "--bitbucket-only" in args:
        discover_bitbucket()
    else:
        discover_jira()
        discover_confluence()
        discover_bitbucket()

    console.print(
        "\n[dim]Pick your team's keys from the lists above and add them to ALLOWED_* in .env[/dim]"
    )


if __name__ == "__main__":
    main()
