# Agentic Engineering Intelligence

Multi-agent system that connects to your **Jira, Confluence & Bitbucket Data Center** and answers engineering questions using LLM-powered agents orchestrated by [LangGraph](https://github.com/langchain-ai/langgraph).

```
User Query → Memory Recall → Orchestrator → Agent(s) → Evaluator → Synthesize → Memory Update → Response
```

## Agents

| Agent | Purpose | Tools |
|-------|---------|-------|
| **Delivery** | Sprint health, velocity, blocker detection | Jira (JQL), Bitbucket (PRs, repos) |
| **Knowledge** | Doc search, staleness detection, ADR generation | Confluence (CQL, pages) |
| **Planning** | Epic/story generation, dependency detection | Jira + Confluence |

## Quick Start

See the [README](https://github.com/AkramChaabnia/agentic-poc#readme) for installation and setup instructions.

## Project Structure

```
src/agentic_poc/
├── config.py              # Settings from .env
├── llm.py                 # ChatOpenAI + Embeddings factory
├── models.py              # Pydantic data models
├── graph/                 # LangGraph orchestration
│   ├── builder.py         # Graph compilation
│   ├── state.py           # Agent state definition
│   └── nodes/             # Agent graph nodes
├── mcp/                   # MCP tool integration
│   ├── client.py          # MCP client wrapper
│   ├── tool_executor.py   # ReAct tool-calling loop
│   ├── access_control.py  # Team scope enforcement
│   └── tool_schemas.py    # Tool I/O schemas
├── memory/                # Mem0 + ChromaDB setup
├── observability/         # Arize Phoenix + OTel
└── interface/             # CLI + Streamlit UI
```
