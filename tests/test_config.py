"""Tests for configuration loading."""

from agentic_poc.config import LLM_PROFILES, Settings


def test_default_settings():
    """Settings can be constructed with defaults."""
    s = Settings(
        INTERNAL_LLM_URL="http://test:8000/v1",
        INTERNAL_LLM_API_KEY="test-key",
    )
    assert s.llm_profile == "internal_staging"
    assert s.llm_model == "devstral-medium-2512"
    assert s.embedding_model == "multilingual-e5-large"


def test_profile_switching():
    """Switching profile changes model selections."""
    s = Settings(
        INTERNAL_LLM_URL="http://test:8000/v1",
        INTERNAL_LLM_API_KEY="test-key",
        LLM_PROFILE="internal_fast",
    )
    assert s.llm_model == "mistral-small-2503"
    assert s.embedding_model == "bge-large-en-v1.5"


def test_ollama_profile():
    """Ollama profile uses local URL."""
    s = Settings(
        LLM_PROFILE="ollama",
    )
    assert s.llm_base_url == "http://localhost:11434/v1"
    assert s.llm_api_key == "ollama"


def test_azure_profile_resolves_deployments_and_api_key():
    s = Settings(
        LLM_PROFILE="azure",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
        AZURE_OPENAI_API_KEY="azure-key",
        AZURE_OPENAI_CHAT_DEPLOYMENT="gpt-4o-mini",
        AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-large",
        AZURE_OPENAI_EMBEDDING_DIMS="3072",
    )

    assert s.llm_base_url == "https://example.openai.azure.com"
    assert s.llm_api_key == "azure-key"
    assert s.llm_model == "gpt-4o-mini"
    assert s.embedding_model == "text-embedding-3-large"
    assert s.embedding_dims == 3072


def test_azure_profile_reports_missing_setup():
    s = Settings(LLM_PROFILE="azure")
    issues = s.validate_llm_setup()
    assert "AZURE_OPENAI_ENDPOINT is not set" in issues
    assert "AZURE_OPENAI_API_KEY is not set" in issues
    assert "AZURE_OPENAI_CHAT_DEPLOYMENT is not set" in issues
    assert "AZURE_OPENAI_EMBEDDING_DEPLOYMENT is not set" in issues


def test_internal_profile_reports_missing_setup():
    """Internal profiles surface incomplete setup explicitly."""
    s = Settings()
    issues = s.validate_llm_setup()
    assert "INTERNAL_LLM_URL is not set" in issues
    assert "INTERNAL_LLM_API_KEY is not set" in issues


def test_all_profiles_exist():
    """All defined profiles have required keys."""
    for name, profile in LLM_PROFILES.items():
        assert "model" in profile, f"Profile {name} missing 'model'"
        assert "embedding_model" in profile, f"Profile {name} missing 'embedding_model'"
        assert "embedding_dims" in profile, f"Profile {name} missing 'embedding_dims'"


def test_embedding_dims_from_profile():
    s = Settings(INTERNAL_LLM_URL="http://test:8000/v1", INTERNAL_LLM_API_KEY="k")
    assert s.embedding_dims == 1024
    s_ollama = Settings(LLM_PROFILE="ollama")
    assert s_ollama.embedding_dims == 768


def test_scope_csv_parsing_normalizes_values():
    s = Settings(
        ALLOWED_JIRA_PROJECTS="pay, AUTH",
        ALLOWED_CONFLUENCE_SPACES="arch, Pay",
        ALLOWED_BITBUCKET_PROJECTS="platform",
        ALLOWED_BITBUCKET_REPOS="Payment-Service, auth-service",
    )

    assert s.allowed_jira_projects == ["PAY", "AUTH"]
    assert s.allowed_confluence_spaces == ["ARCH", "PAY"]
    assert s.allowed_bitbucket_projects == ["PLATFORM"]
    assert s.allowed_bitbucket_repos == ["payment-service", "auth-service"]
