# Agentic Engineering Intelligence

[![CI](https://github.com/AkramChaabnia/agentic-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/AkramChaabnia/agentic-poc/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

Multi-agent system that connects to your **Jira, Confluence & Bitbucket Data Center** and answers engineering questions using LLM-powered agents orchestrated by [LangGraph](https://github.com/langchain-ai/langgraph).

```
User Query -> Memory Recall -> Orchestrator -> Agent(s) -> Evaluator -> Synthesize -> Memory Update -> Response
```

## Agents

| Agent | Purpose | Tools |
|-------|---------|-------|
| **Delivery** | Sprint health, velocity, blocker detection | Jira (JQL), Bitbucket (PRs, repos) |
| **Knowledge** | Doc search, staleness detection, ADR generation | Confluence (CQL, pages) |
| **Planning** | Epic/story generation, dependency detection | Jira + Confluence |

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Docker (for Phoenix & Neo4j)
- Access tokens for Jira, Confluence, Bitbucket (PATs)
- Internal OpenAI-compatible LLM endpoint

### 1. Clone and install

```bash
git clone <repo-url> && cd agentic-poc
make install          # or: uv sync --group dev
make hooks
```

> **Corporate network?** The included `uv.toml` sets `python-downloads = "never"` and `native-tls = true`. If needed:
> ```bash
> uv sync --python "$(which python3)" --group dev --no-managed-python
> ```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in your values: LLM endpoint, Atlassian PATs, team scopes
```

### 3. Start infrastructure

```bash
make docker-up       # or: docker compose up -d
```

### 4. Verify setup

```bash
make health          # or: uv run aei health
```

### 5. Run the UI

```bash
make ui              # or: uv run streamlit run src/agentic_poc/interface/streamlit_app.py
```

Opens at **http://localhost:8501**

### 5b. Or use the CLI

```bash
uv run aei ask "Analyze the current sprint health and identify blockers"
uv run aei ask "Find stale documentation in the ARCH space" --verbose
```

## Configuration

All settings are in `.env`. Key variables:

| Variable | Description |
|----------|-------------|
| `INTERNAL_LLM_URL` | OpenAI-compatible `/v1` endpoint |
| `INTERNAL_LLM_API_KEY` | API key for the LLM provider |
| `LLM_PROFILE` | `internal_staging` / `internal_prod` / `internal_fast` / `ollama` / `azure` |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint (when `LLM_PROFILE=azure`) |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | Azure chat deployment name |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Azure embedding deployment name |
| `JIRA_URL` | Jira Data Center base URL |
| `CONFLUENCE_URL` | Confluence Data Center base URL |
| `BITBUCKET_URL` | Bitbucket Data Center base URL |
| `ALLOWED_JIRA_PROJECTS` | Comma-separated project keys (e.g. `PAY,AUTH`) |
| `ALLOWED_CONFLUENCE_SPACES` | Comma-separated space keys |
| `ALLOWED_BITBUCKET_PROJECTS` | Comma-separated project keys |
| `ALLOWED_BITBUCKET_REPOS` | Comma-separated repo slugs |

## Team Scope

Access control restricts agents to only the Jira projects, Confluence spaces, and Bitbucket repos you list. If left empty, scope is unrestricted.

## LLM Profiles

| Profile | Model | Embedding | Use Case |
|---------|-------|-----------|----------|
| `internal_staging` | devstral-medium-2512 | multilingual-e5-large | Development |
| `internal_prod` | mistral-medium-2508 | multilingual-e5-large | Production |
| `internal_fast` | mistral-small-2503 | bge-large-en-v1.5 | Low-latency |
| `ollama` | qwen2.5-coder:32b | nomic-embed-text | Offline/local |
| `azure` | deployment-defined | deployment-defined | Azure OpenAI |

## Observability

- **Phoenix**: http://localhost:6006 - LLM traces, latency, token usage
- **Neo4j Browser**: http://localhost:7474 - Graph memory visualization

## Branching Strategy

This repository uses a simple two-branch model:

- `develop`: integration branch for daily work
- `main`: release branch for stable versions

Pull request targets:

- Feature, fix, refactor, docs, and test branches target `develop`
- Release and hotfix pull requests target `main`
- After a `main` release, sync `main` back into `develop`

Branch naming:

- `feat/<short-name>`
- `fix/<short-name>`
- `refactor/<short-name>`
- `docs/<short-name>`
- `test/<short-name>`
- `chore/<short-name>`

## Tests

```bash
make test            # or: uv run pytest tests/ -v
make test-cov        # with coverage report
```

## Development

```bash
make format          # auto-format with ruff
make lint            # lint check
make docs            # serve docs at http://localhost:8000
make verify-atlassian
make discover-scopes
make verify-llm-providers
```

MkDocs configuration stays at the repository root in `mkdocs.yml`.
Documentation pages stay in the `docs/` directory.

Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
Use `uv run cz commit` or format manually (`feat:`, `fix:`, `docs:`, etc.).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full development workflow.

## Project Structure

```
src/agentic_poc/
├── config.py                 # Settings from .env
├── llm.py                    # ChatOpenAI + Embeddings factory
├── models.py                 # Pydantic data models
├── graph/
│   ├── builder.py            # LangGraph compilation
│   ├── state.py              # Agent state definition
│   └── nodes/                # orchestrator, delivery, knowledge, planning,
│                             # evaluator, synthesize, memory_recall, memory_update
├── mcp/
│   ├── client.py             # MCP client (Jira/Confluence/Bitbucket)
│   ├── tool_executor.py      # ReAct tool-calling loop
│   ├── access_control.py     # Team scope enforcement
│   └── tool_schemas.py       # Pydantic tool I/O schemas
├── memory/
│   └── mem0_config.py        # Mem0 + ChromaDB setup
├── observability/
│   └── phoenix_setup.py      # Arize Phoenix + OTel
└── interface/
    ├── cli.py                # Typer CLI
    ├── chat_store.py         # Persistent chat history
    └── streamlit_app.py      # Streamlit UI
```

## Compliance

| Standard | Implementation |
|----------|---------------|
| **EU AI Act** | All LLM decisions logged via OTel. Human-in-loop for write operations. |
| **GDPR** | PII pre-filter. Memory supports deletion by entity. Full audit trail. |
| **DORA** | Circuit breakers (max 5 tool calls/task). Graceful degradation. |
| **Data Sovereignty** | Zero data leaves perimeter - internal LLM only. |
