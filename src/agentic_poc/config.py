"""Centralized configuration loaded from environment / .env file."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings

# Project root is two levels up from this file (src/agentic_poc/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ── LLM profile definitions ──────────────────────────────────────────────────

LLM_PROFILES: dict[str, dict[str, str | int]] = {
    "internal_staging": {
        "model": "devstral-medium-2512",
        "embedding_model": "multilingual-e5-large",
        "embedding_dims": 1024,
    },
    "internal_prod": {
        "model": "mistral-medium-2508",
        "embedding_model": "multilingual-e5-large",
        "embedding_dims": 1024,
    },
    "internal_fast": {
        "model": "mistral-small-2503",
        "embedding_model": "bge-large-en-v1.5",
        "embedding_dims": 1024,
    },
    "ollama": {
        "model": "qwen2.5-coder:32b-instruct-q4_K_M",
        "embedding_model": "nomic-embed-text",
        "embedding_dims": 768,
    },
    "azure": {
        "model": "azure-chat-deployment",
        "embedding_model": "azure-embedding-deployment",
        "embedding_dims": 3072,
    },
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables and ``.env``.

    Uses ``pydantic-settings`` to read from the ``.env`` file at the project
    root.  Secrets are never logged.  Derived properties resolve the active
    LLM profile into concrete model names and endpoints.
    """

    model_config = {"env_file": str(PROJECT_ROOT / ".env"), "extra": "ignore"}

    # ── LLM ───────────────────────────────────────────────────
    internal_llm_url: str = Field(default="", alias="INTERNAL_LLM_URL")
    internal_llm_api_key: str = Field(default="", alias="INTERNAL_LLM_API_KEY")
    azure_openai_endpoint: str = Field(default="", alias="AZURE_OPENAI_ENDPOINT")
    azure_openai_api_key: str = Field(default="", alias="AZURE_OPENAI_API_KEY")
    azure_openai_api_version: str = Field(default="2024-10-21", alias="AZURE_OPENAI_API_VERSION")
    azure_chat_deployment: str = Field(default="", alias="AZURE_OPENAI_CHAT_DEPLOYMENT")
    azure_embedding_deployment: str = Field(
        default="",
        alias="AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    )
    azure_embedding_dims: int = Field(default=3072, alias="AZURE_OPENAI_EMBEDDING_DIMS")
    llm_profile: str = Field(default="internal_staging", alias="LLM_PROFILE")

    # ── Atlassian ─────────────────────────────────────────────
    jira_url: str = Field(default="", alias="JIRA_URL")
    jira_personal_token: str = Field(default="", alias="JIRA_PERSONAL_TOKEN")
    confluence_url: str = Field(default="", alias="CONFLUENCE_URL")
    confluence_personal_token: str = Field(default="", alias="CONFLUENCE_PERSONAL_TOKEN")
    bitbucket_url: str = Field(default="", alias="BITBUCKET_URL")
    bitbucket_token: str = Field(default="", alias="BITBUCKET_TOKEN")

    # ── Team Access Scope (optional, but recommended) ───────
    allowed_jira_projects_raw: str = Field(default="", alias="ALLOWED_JIRA_PROJECTS")
    allowed_confluence_spaces_raw: str = Field(default="", alias="ALLOWED_CONFLUENCE_SPACES")
    allowed_bitbucket_projects_raw: str = Field(default="", alias="ALLOWED_BITBUCKET_PROJECTS")
    allowed_bitbucket_repos_raw: str = Field(default="", alias="ALLOWED_BITBUCKET_REPOS")

    # ── Data source ───────────────────────────────────────────
    data_source: str = Field(default="live", alias="DATA_SOURCE")

    # ── Network ───────────────────────────────────────────────
    use_env_proxy: bool = Field(default=False, alias="USE_ENV_PROXY")
    ssl_verify: bool = Field(default=False, alias="SSL_VERIFY")
    memory_enabled: bool = Field(default=True, alias="MEMORY_ENABLED")

    # ── Neo4j ─────────────────────────────────────────────────
    neo4j_uri: str = Field(default="neo4j://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="changeme", alias="NEO4J_PASSWORD")

    # ── Phoenix ───────────────────────────────────────────────
    phoenix_host: str = Field(default="localhost", alias="PHOENIX_HOST")
    phoenix_port: int = Field(default=6006, alias="PHOENIX_PORT")

    # ── Derived properties ────────────────────────────────────

    @property
    def llm_model(self) -> str:
        """Resolve the chat model name from the active LLM profile."""
        if self.llm_profile == "azure":
            return self.azure_chat_deployment or "azure-chat-deployment"
        return LLM_PROFILES[self.llm_profile]["model"]

    @property
    def embedding_model(self) -> str:
        """Resolve the embedding model name from the active LLM profile."""
        if self.llm_profile == "azure":
            return self.azure_embedding_deployment or "azure-embedding-deployment"
        return LLM_PROFILES[self.llm_profile]["embedding_model"]

    @property
    def embedding_dims(self) -> int:
        """Resolve the embedding dimensions from the active LLM profile."""
        if self.llm_profile == "azure":
            return int(self.azure_embedding_dims)
        return int(LLM_PROFILES[self.llm_profile].get("embedding_dims", 1024))

    @property
    def llm_base_url(self) -> str:
        """Return the base URL for the LLM API."""
        if self.llm_profile == "ollama":
            return "http://localhost:11434/v1"
        if self.llm_profile == "azure":
            return self.azure_openai_endpoint
        return self.internal_llm_url

    @property
    def llm_api_key(self) -> str:
        """Return the API key for the LLM provider."""
        if self.llm_profile == "ollama":
            return "ollama"
        if self.llm_profile == "azure":
            return self.azure_openai_api_key
        return self.internal_llm_api_key

    @staticmethod
    def _parse_csv(value: str) -> list[str]:
        if not value:
            return []
        return [item.strip() for item in value.split(",") if item.strip()]

    @property
    def allowed_jira_projects(self) -> list[str]:
        """Parse and normalise the allowed Jira project keys."""
        return [x.upper() for x in self._parse_csv(self.allowed_jira_projects_raw)]

    @property
    def allowed_confluence_spaces(self) -> list[str]:
        """Parse and normalise the allowed Confluence space keys."""
        return [x.upper() for x in self._parse_csv(self.allowed_confluence_spaces_raw)]

    @property
    def allowed_bitbucket_projects(self) -> list[str]:
        """Parse and normalise the allowed Bitbucket project keys."""
        return [x.upper() for x in self._parse_csv(self.allowed_bitbucket_projects_raw)]

    @property
    def allowed_bitbucket_repos(self) -> list[str]:
        """Parse and normalise the allowed Bitbucket repository slugs."""
        return [x.lower() for x in self._parse_csv(self.allowed_bitbucket_repos_raw)]

    def validate_llm_setup(self) -> list[str]:
        """Return a list of setup issues that would prevent LLM usage."""
        issues: list[str] = []

        if self.llm_profile == "ollama":
            return issues

        if self.llm_profile == "azure":
            if not self.azure_openai_endpoint:
                issues.append("AZURE_OPENAI_ENDPOINT is not set")
            if not self.azure_openai_api_key:
                issues.append("AZURE_OPENAI_API_KEY is not set")
            if not self.azure_chat_deployment:
                issues.append("AZURE_OPENAI_CHAT_DEPLOYMENT is not set")
            if not self.azure_embedding_deployment:
                issues.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT is not set")
            return issues

        if not self.internal_llm_url:
            issues.append("INTERNAL_LLM_URL is not set")
        elif not self.internal_llm_url.rstrip("/").endswith("/v1"):
            issues.append("INTERNAL_LLM_URL should point to the OpenAI-compatible /v1 endpoint")

        if not self.internal_llm_api_key:
            issues.append("INTERNAL_LLM_API_KEY is not set")

        return issues


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached ``Settings`` singleton.

    Reading the ``.env`` file on every agent call adds measurable latency;
    the result is therefore cached for the lifetime of the process.
    When ``USE_ENV_PROXY`` is ``false`` (default), proxy-related environment
    variables are removed so that HTTP clients make direct connections.
    """
    # Disable proxy env vars for direct mode
    if os.getenv("USE_ENV_PROXY", "false").lower() == "false":
        for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ.pop(var, None)
    return Settings()
