.DEFAULT_GOAL := help


.PHONY: help install install-all hooks fmt format lint test test-cov docs docs-build build dist-check check health ui verify-atlassian discover-scopes verify-llm-providers docker-up docker-down clean

install: ## Install the project with dev dependencies
	uv sync --group dev

install-all: ## Install the project with all optional dependencies
	uv sync --group dev --all-extras

hooks: ## Install git hooks
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

fmt: ## Format code and apply safe lint fixes
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

format: fmt ## Alias for fmt

lint: ## Run the same pre-commit checks used in CI
	uv run pre-commit run --all-files --show-diff-on-failure

test: ## Run the test suite
	uv run pytest tests/ -v

test-cov: ## Run tests with coverage
	uv run pytest tests/ -v --cov=agentic_poc --cov-report=term-missing

docs: ## Serve documentation locally
	uv run mkdocs serve

docs-build: ## Build documentation in strict mode
	uv run mkdocs build --strict

docker-up: ## Start infrastructure (Phoenix + Neo4j)
	docker compose up -d

docker-down: ## Stop infrastructure
	docker compose down

health: ## Run health check
	uv run aei health

ui: ## Launch the Streamlit UI (requires the ui extra)
	uv run streamlit run src/agentic_poc/interface/streamlit_app.py

verify-atlassian: ## Verify Jira, Confluence, and Bitbucket connectivity
	uv run python scripts/verify_atlassian.py

discover-scopes: ## Discover available Jira, Confluence, and Bitbucket scopes
	uv run python scripts/discover_scopes.py

verify-llm-providers: ## Verify configured LLM and embedding providers
	uv run python scripts/verify_llm_providers.py

build: ## Build source and wheel distributions
	uv build

dist-check: ## Validate built distribution metadata
	uv run python -m twine check dist/*

check: ## Run the local quality gate
	uv run pre-commit run --all-files --show-diff-on-failure
	uv run pytest tests/ -v
	uv run mkdocs build --strict

clean: ## Remove generated files
	rm -rf dist/ build/ *.egg-info site/ .pytest_cache .ruff_cache .mypy_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'
