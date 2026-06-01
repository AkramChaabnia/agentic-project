"""Tests for LLM factory helpers."""

from agentic_poc.config import Settings
from agentic_poc.llm import get_chat_model, get_embeddings


def test_get_chat_model_internal_profile():
    settings = Settings(
        INTERNAL_LLM_URL="https://example.local/v1",
        INTERNAL_LLM_API_KEY="k",
        LLM_PROFILE="internal_staging",
    )
    model = get_chat_model(settings=settings)
    assert model is not None


def test_get_chat_model_azure_profile():
    settings = Settings(
        LLM_PROFILE="azure",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
        AZURE_OPENAI_API_KEY="azure-k",
        AZURE_OPENAI_CHAT_DEPLOYMENT="gpt-4o-mini",
        AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-large",
    )
    model = get_chat_model(settings=settings)
    assert model is not None


def test_get_embeddings_azure_profile():
    settings = Settings(
        LLM_PROFILE="azure",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
        AZURE_OPENAI_API_KEY="azure-k",
        AZURE_OPENAI_CHAT_DEPLOYMENT="gpt-4o-mini",
        AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-large",
    )
    emb = get_embeddings(settings=settings)
    assert emb is not None
