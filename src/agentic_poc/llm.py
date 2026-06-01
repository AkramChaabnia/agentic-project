"""LLM client factory - creates ChatOpenAI and Embeddings from settings."""

from __future__ import annotations

import os
from functools import lru_cache

import httpx
from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings,
    ChatOpenAI,
    OpenAIEmbeddings,
)

from agentic_poc.config import Settings, get_settings

# Disable langchain-openai's custom TCP socket options so that httpx proxy
# auto-detection (e.g. corporate HTTPS_PROXY) continues to work.
os.environ.setdefault("LANGCHAIN_OPENAI_TCP_KEEPALIVE", "0")


@lru_cache(maxsize=8)
def _cached_chat_model(
    profile: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    ssl_verify: bool,
    use_env_proxy: bool,
) -> ChatOpenAI:
    """Internal cached factory so the ChatOpenAI instance is reused across calls."""
    if profile == "azure":
        # Azure params are encoded in model/base_url/api_key; reconstruct here.
        # We use a sentinel split to pass deployment + endpoint + version.
        azure_deployment, azure_endpoint, api_version = model.split("|", 2)
        http_client = httpx.Client(
            verify=ssl_verify, trust_env=use_env_proxy, timeout=httpx.Timeout(20.0)
        )
        return AzureChatOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            azure_deployment=azure_deployment,
            api_version=api_version,
            temperature=temperature,
            timeout=20,
            max_retries=1,
            http_client=http_client,
        )
    http_client = httpx.Client(
        verify=ssl_verify, trust_env=use_env_proxy, timeout=httpx.Timeout(20.0)
    )
    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        timeout=20,
        max_retries=1,
        http_client=http_client,
    )


@lru_cache(maxsize=4)
def _cached_embeddings(
    profile: str,
    base_url: str,
    api_key: str,
    model: str,
    embedding_dims: int,
    ssl_verify: bool,
    use_env_proxy: bool,
) -> OpenAIEmbeddings:
    """Internal cached factory so the Embeddings instance is reused across calls."""
    if profile == "azure":
        azure_deployment, azure_endpoint, api_version = model.split("|", 2)
        http_client = httpx.Client(
            verify=ssl_verify, trust_env=use_env_proxy, timeout=httpx.Timeout(20.0)
        )
        return AzureOpenAIEmbeddings(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            azure_deployment=azure_deployment,
            api_version=api_version,
            model=azure_deployment,
            dimensions=embedding_dims,
            max_retries=1,
            http_client=http_client,
            check_embedding_ctx_length=False,
        )
    http_client = httpx.Client(
        verify=ssl_verify, trust_env=use_env_proxy, timeout=httpx.Timeout(20.0)
    )
    return OpenAIEmbeddings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_retries=1,
        http_client=http_client,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
    )


def get_chat_model(
    settings: Settings | None = None,
    model_override: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Return a ``ChatOpenAI`` instance configured from settings.

    Args:
        settings: Application settings.  Defaults to ``get_settings()``.
        model_override: Use a specific model name instead of the profile default.
        temperature: Sampling temperature for the model.

    Returns:
        A configured ``ChatOpenAI`` client (cached by key).
    """
    s = settings or get_settings()
    if s.llm_profile == "azure":
        # Encode azure-specific params as a single sentinel string for cache key
        model_key = (
            f"{s.azure_chat_deployment}|{s.azure_openai_endpoint}|{s.azure_openai_api_version}"
        )
        return _cached_chat_model(
            "azure",
            s.azure_openai_endpoint,
            s.azure_openai_api_key,
            model_key,
            temperature,
            s.ssl_verify,
            s.use_env_proxy,
        )
    return _cached_chat_model(
        s.llm_profile,
        s.llm_base_url,
        s.llm_api_key,
        model_override or s.llm_model,
        temperature,
        s.ssl_verify,
        s.use_env_proxy,
    )


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    """Return an ``OpenAIEmbeddings`` instance configured from settings.

    Args:
        settings: Application settings.  Defaults to ``get_settings()``.

    Returns:
        A configured ``OpenAIEmbeddings`` client (cached by key).
    """
    s = settings or get_settings()
    if s.llm_profile == "azure":
        model_key = (
            f"{s.azure_embedding_deployment}|{s.azure_openai_endpoint}|{s.azure_openai_api_version}"
        )
        return _cached_embeddings(
            "azure",
            s.azure_openai_endpoint,
            s.azure_openai_api_key,
            model_key,
            s.embedding_dims,
            s.ssl_verify,
            s.use_env_proxy,
        )
    return _cached_embeddings(
        s.llm_profile,
        s.llm_base_url,
        s.llm_api_key,
        s.embedding_model,
        s.embedding_dims,
        s.ssl_verify,
        s.use_env_proxy,
    )
