# Architecture Overview

This page is the short architecture guide for contributors.

For full implementation and environment detail, use the internal root document
`architecture_design.md`.

## 1. Purpose of This File

Use this page to quickly understand:
- how the system is organized,
- how a request moves through the workflow,
- where each major responsibility lives.

## 2. High-Level Architecture

```text
User (CLI/Streamlit)
        -> LangGraph orchestration
        -> MCP tools (Jira, Confluence, Bitbucket)
        -> Memory + Observability
        -> Final response
```

## 3. Main Building Blocks

| Layer | Responsibility | Main code location |
|---|---|---|
| Interface | User entry points | `src/agentic_poc/interface/` |
| Orchestration | Routing, execution flow, synthesis | `src/agentic_poc/graph/` |
| MCP integration | Tool connectivity and access filtering | `src/agentic_poc/mcp/` |
| Memory | Context recall and update | `src/agentic_poc/memory/` |
| Observability | OTel + Phoenix traces | `src/agentic_poc/observability/` |

## 4. Workflow Diagram

```text
START
        -> memory_recall
        -> orchestrate
        -> dispatch
        -> agent node(s)
        -> evaluator
        -> synthesize
        -> memory_update
END
```

Routing behavior:
- single-domain intents run one agent path,
- `multi_domain` can fan out to multiple agents in parallel.

## 5. Agent Roles

| Agent | Focus |
|---|---|
| Orchestrator | Intent classification, planning, final synthesis |
| Delivery | Sprint and delivery intelligence |
| Knowledge | Confluence retrieval and documentation tasks |
| Planning | Epic and story decomposition |
| Evaluator | Output validation and retry gating |

## 6. Runtime Environment Summary

| Area | Current setup |
|---|---|
| Python | 3.12 |
| Dependency and task runner | uv + Makefile |
| LLM profile model | configured in `.env` |
| External systems | Jira DC, Confluence DC, Bitbucket DC via MCP |
| Local support services | Phoenix and optional Neo4j via Docker |

Useful commands:
- `make health`
- `make verify-atlassian`
- `make discover-scopes`
- `make verify-llm-providers`

## 7. Security and Compliance Snapshot

- write operations require human approval,
- access control scopes each tool call,
- traces capture execution details for auditability.

## 8. What to Read Next

- setup and usage: `README.md`
- contribution workflow: `CONTRIBUTING.md`
- full technical context: `architecture_design.md`
Use only if live access becomes unavailable.

---

## 13. Verified Findings

### Atlassian Connectivity (2026-04-03)

| Product | Result | Note |
|---|---|---|
| Jira | PASS (direct mode) | Fails through corporate proxy |
| Confluence | PASS | `systemInfo` 404 is optional |
| Bitbucket | PASS | All required endpoints work |

### LLM Models

| Model | Chat | Tool-Calling | Latency |
|---|---|---|---|
| `devstral-medium-2512` | PASS | PASS | ~377ms / ~726ms |
| `mistral-small-2503` | PASS | PASS | ~521ms / ~392ms |
| `gpt-oss-120b` | PASS | PASS | ~772ms / ~926ms |
| `multilingual-e5-large` | PASS (embed) | - | ~153ms |
| `bge-large-en-v1.5` | PASS (embed) | - | ~124ms |

### Verification Scripts

```bash
python scripts/verify_atlassian.py       # Atlassian DC connectivity
python scripts/verify_llm_providers.py   # LLM model validation
```

---

## 14. Trade-offs (POC)

| Decision | Trade-off | Rationale |
|---|---|---|
| No Code Agent | Cannot demo PR review | High complexity, low reliability with current models |
| ChromaDB over Qdrant | Less scalable | Zero infra, in-process. Qdrant is production target |
| SQLite checkpointing | Not production-grade | Sufficient for POC. Production uses PostgreSQL |
| Direct mode only | Proxy path unresolved | Live access works; proxy fix can happen in parallel |

---

## 15. Production Roadmap

| Phase | Timeline | Milestones |
|---|---|---|
| **POC** | Week 1 | 3 demo scenarios, CLI + Streamlit, Phoenix traces |
| **Internal Pilot** | Weeks 2–6 | Validate prod model, Code Agent, EDD pipeline, 3 projects |
| **Production MVP** | Months 2–4 | vLLM, OAuth 2.1, PostgreSQL, Qdrant, K8s |
| **Scale** | Months 4–8 | Multi-team, fine-tuning, event-driven triggers |
