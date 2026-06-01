"""CLI entry point for the Agentic Engineering Intelligence System."""

from __future__ import annotations

import logging
import sys
import uuid
from pathlib import Path

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel

app = typer.Typer(
    name="aei",
    help="Agentic Engineering Intelligence - CLI",
    no_args_is_help=True,
)
console = Console()
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )
    # Quiet noisy libraries
    for name in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)


@app.command()
def ask(
    query: str = typer.Argument(..., help="Your question or task"),
    session: str = typer.Option(None, "--session", "-s", help="Session ID for memory continuity"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
    no_memory: bool = typer.Option(False, "--no-memory", help="Skip memory recall/update"),
    profile: str = typer.Option(None, "--profile", "-p", help="LLM profile override"),
) -> None:
    """Ask the agentic system a question or give it a task."""
    _setup_logging(verbose)

    # Override LLM profile if specified
    if profile:
        import os

        os.environ["LLM_PROFILE"] = profile

    from agentic_poc.config import get_settings
    from agentic_poc.graph.builder import build_graph
    from agentic_poc.observability.phoenix_setup import setup_phoenix

    settings = get_settings()
    setup_phoenix(settings)

    console.print(
        Panel(
            f"[bold]Query:[/bold] {query}\n"
            f"[dim]Profile: {settings.llm_profile} | Model: {settings.llm_model}[/dim]",
            title="Agentic Engineering Intelligence",
            border_style="blue",
        )
    )

    session_id = session or str(uuid.uuid4())[:8]
    graph = build_graph()

    # Initial state
    initial_state = {
        "messages": [],
        "user_query": query,
        "session_id": session_id,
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

    config = {"configurable": {"thread_id": session_id}}

    with console.status("[bold green]Thinking..."):
        result = graph.invoke(initial_state, config=config)

    # Display the final response
    final = result.get("final_response", "No response generated.")
    console.print()
    console.print(Panel(Markdown(final), title="Response", border_style="green"))

    # Show metadata
    plan = result.get("plan")
    if plan:
        console.print(
            f"\n[dim]Intent: {plan.intent.value} | "
            f"Tasks: {len(plan.tasks)} | "
            f"Session: {session_id}[/dim]"
        )


@app.command()
def config() -> None:
    """Show current configuration (without secrets)."""
    from agentic_poc.config import get_settings

    settings = get_settings()
    console.print(Panel("[bold]Current Configuration[/bold]", border_style="blue"))
    console.print(f"  LLM Profile:    {settings.llm_profile}")
    console.print(f"  LLM Model:      {settings.llm_model}")
    console.print(f"  Embedding:      {settings.embedding_model}")
    console.print(f"  LLM Base URL:   {settings.llm_base_url}")
    console.print(f"  Data Source:    {settings.data_source}")
    console.print(f"  SSL Verify:     {settings.ssl_verify}")
    console.print(f"  Jira URL:       {settings.jira_url or '(not set)'}")
    console.print(f"  Confluence URL: {settings.confluence_url or '(not set)'}")
    console.print(f"  Bitbucket URL:  {settings.bitbucket_url or '(not set)'}")
    console.print(
        "  Jira Scope:     "
        + (
            ", ".join(settings.allowed_jira_projects)
            if settings.allowed_jira_projects
            else "(unrestricted)"
        )
    )
    console.print(
        "  Confl Scope:    "
        + (
            ", ".join(settings.allowed_confluence_spaces)
            if settings.allowed_confluence_spaces
            else "(unrestricted)"
        )
    )
    console.print(
        "  BB Proj Scope:  "
        + (
            ", ".join(settings.allowed_bitbucket_projects)
            if settings.allowed_bitbucket_projects
            else "(unrestricted)"
        )
    )
    console.print(
        "  BB Repo Scope:  "
        + (
            ", ".join(settings.allowed_bitbucket_repos)
            if settings.allowed_bitbucket_repos
            else "(unrestricted)"
        )
    )
    console.print(f"  Neo4j URI:      {settings.neo4j_uri}")
    console.print(f"  Phoenix:        http://{settings.phoenix_host}:{settings.phoenix_port}")


@app.command()
def health() -> None:
    """Run basic health checks on all components."""
    from agentic_poc.config import get_settings

    settings = get_settings()
    console.print(Panel("[bold]Health Check[/bold]", border_style="blue"))

    console.print("\n[bold]Setup[/bold]")
    env_path = PROJECT_ROOT / ".env"
    console.print(f"  [green]✓[/green] Python: {sys.executable}")
    console.print(f"  [green]✓[/green] Profile: {settings.llm_profile}")
    console.print(f"  [green]✓[/green] .env file: {env_path if env_path.exists() else 'missing'}")

    llm_setup_issues = settings.validate_llm_setup()
    if llm_setup_issues:
        console.print("\n[bold]LLM Setup[/bold]")
        for issue in llm_setup_issues:
            console.print(f"  [red]✗[/red] {issue}")
        console.print(
            "  [yellow]![/yellow] Copy .env.example to .env and fill the internal LLM settings."
        )

    # Check LLM
    console.print("\n[bold]LLM Provider[/bold]")
    if llm_setup_issues:
        console.print("  [yellow]![/yellow] Skipped because LLM configuration is incomplete")
    else:
        try:
            from agentic_poc.llm import get_chat_model

            llm = get_chat_model(settings)
            response = llm.invoke("Say 'OK' and nothing else.")
            content = response.content.strip()[:50]
            console.print(f"  [green]✓[/green] {settings.llm_model}: {content}")
        except Exception as e:
            console.print(f"  [red]✗[/red] LLM: {e}")

    # Check embeddings
    console.print("\n[bold]Embeddings[/bold]")
    if llm_setup_issues:
        console.print("  [yellow]![/yellow] Skipped because LLM configuration is incomplete")
    else:
        try:
            from agentic_poc.llm import get_embeddings

            emb = get_embeddings(settings)
            vec = emb.embed_query("test")
            console.print(f"  [green]✓[/green] {settings.embedding_model}: dim={len(vec)}")
        except Exception as e:
            console.print(f"  [red]✗[/red] Embeddings: {e}")

    # Check graph builds
    console.print("\n[bold]Graph[/bold]")
    try:
        from agentic_poc.graph.builder import build_graph

        build_graph()
        console.print("  [green]✓[/green] LangGraph compiled successfully")
    except Exception as e:
        console.print(f"  [red]✗[/red] Graph: {e}")


def main() -> None:
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
