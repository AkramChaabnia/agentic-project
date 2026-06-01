# Contributing

Thanks for contributing.

## Repository Workflow

This repository uses two long-lived branches:

- `develop`: integration branch for regular work
- `main`: stable release branch

Use these pull request targets:

- Features, fixes, refactors, docs, and tests -> `develop`
- Release and hotfix pull requests -> `main`
- After releasing from `main`, sync changes back to `develop`

Branch naming:

- `feat/<short-name>`
- `fix/<short-name>`
- `refactor/<short-name>`
- `docs/<short-name>`
- `test/<short-name>`
- `chore/<short-name>`

## Local Setup

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Docker (for Phoenix & Neo4j)

### Install

```bash
git clone <repo-url> && cd agentic-poc
make install
make hooks
```

### Environment

```bash
cp .env.example .env
# Fill in endpoint URLs, tokens, and access scopes.
```

## Daily Workflow

1. Create a branch from `develop`.
   ```bash
   git checkout -b feat/my-feature develop
   ```

2. Run local checks.
   ```bash
   make format
   make lint
   make test
   make docs-build
   ```

3. Commit with [Conventional Commits](https://www.conventionalcommits.org/).
   ```bash
   git commit -m "feat: add sprint velocity chart"
   git commit -m "fix: correct JQL scope injection"
   git commit -m "docs: update architecture diagram"
   ```
   Or use `uv run cz commit`.

4. Open a pull request against `develop`.

## Code Style

- **Formatter**: ruff format (line length 100)
- **Linter**: pre-commit (`ruff`, file hygiene, and config validation)
- **Docstrings**: Google style on all public functions and classes
- **Type hints**: Required on all public function signatures

## Testing

```bash
make test
make test-cov
```

Tests live in `tests/` and use `pytest`. Add tests for any new functionality.

## Documentation

```bash
make docs
```

MkDocs configuration is in `mkdocs.yml` at the repository root.
Documentation pages are in `docs/`.
