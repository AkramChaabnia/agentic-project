# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Finalized package metadata and naming consistency for `agentic-poc`
- Reorganized dependency groups into `lint`, `test`, `docs`, `release`, and `dev`
- Aligned CI jobs with dependency groups and local pre-commit workflow
- Added Makefile verification targets for Atlassian, scope discovery, and LLM providers
- Updated contribution workflow with an explicit `develop`/`main` branching strategy
- Removed em dash characters from source and documentation text for consistent style

## [0.1.0] - 2026-04-08

### Added

- Multi-agent LangGraph orchestration (Orchestrator, Delivery, Knowledge, Planning agents)
- MCP integration for Jira, Confluence, and Bitbucket Data Center
- ReAct-style tool execution loop with circuit breakers
- Team-scope access control for MCP tool calls
- Mem0 memory layer with ChromaDB vector store
- Neo4j graph store support (optional)
- Arize Phoenix observability with OTel tracing
- CLI interface (`aei ask`, `aei config`, `aei health`)
- Streamlit web UI with chat history
- LLM profile system (internal staging/prod/fast, Ollama)
- Pydantic data models with validation (ExecutionPlan, RiskAssessment, Epic, UserStory)
- Comprehensive test suite (config, models, access control, graph)
- Docker Compose for Phoenix + Neo4j infrastructure
- Project documentation with MkDocs
