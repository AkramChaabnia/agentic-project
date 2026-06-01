"""Mem0 configuration and helper functions."""

from __future__ import annotations

import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from agentic_poc.config import Settings, get_settings

logger = logging.getLogger(__name__)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

# Lazy import - mem0ai pulls heavy deps
_memory_instance = None


class _DisabledMemory:
    """No-op memory implementation used when Mem0 init fails."""

    def search(self, query: str, user_id: str, limit: int = 5) -> list[dict]:
        return []

    def add(self, content: str, user_id: str, metadata: dict | None = None) -> None:
        return None


# ── Disable third-party telemetry before any import ──────────────────────
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # ChromaDB
os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("MEM0_TELEMETRY", "false")  # Mem0 → PostHog
os.environ.setdefault("POSTHOG_DISABLED", "true")  # PostHog SDK global kill


def _build_config(settings: Settings) -> dict[str, Any]:
    """Build Mem0 config dict from application settings."""
    config: dict[str, Any] = {
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": "agentic_poc",
                "path": "./data/chroma",
            },
        },
        "llm": {
            "provider": "openai",
            "config": {
                "model": settings.llm_model,
                "api_key": settings.llm_api_key,
                "openai_base_url": settings.llm_base_url,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": settings.embedding_model,
                "api_key": settings.llm_api_key,
                "openai_base_url": settings.llm_base_url,
                "embedding_dims": settings.embedding_dims,
            },
        },
        "version": "v1.1",
    }
    return config


def _recover_chroma_store_if_needed(exc: Exception) -> bool:
    """Attempt one-time local Chroma recovery for known schema corruption.

    Some local dev environments can retain incompatible Chroma metadata that
    triggers ``KeyError: '_type'`` during collection load. We preserve the old
    directory by moving it aside, then allow a clean re-init.
    """
    if not isinstance(exc, KeyError) or "_type" not in str(exc):
        return False

    chroma_dir = Path("./data/chroma")
    if not chroma_dir.exists():
        return False

    backup = chroma_dir.with_name(f"chroma.bak.{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    try:
        shutil.move(str(chroma_dir), str(backup))
        logger.warning(
            "Detected incompatible Chroma metadata; moved %s to %s and retrying init",
            chroma_dir,
            backup,
        )
        return True
    except Exception:
        logger.exception("Failed to backup corrupted Chroma directory at %s", chroma_dir)
        return False


def _patch_ssl(memory_instance: object, settings: Settings) -> None:
    """Replace Mem0's internal OpenAI clients with ones that respect SSL_VERIFY.

    Mem0 creates its own ``openai.OpenAI()`` clients for embeddings and LLM.
    Those default to ``verify=True`` which breaks on corporate networks with
    custom CA chains.  We swap them out for clients using our httpx settings.
    """
    if settings.ssl_verify:
        return

    import httpx
    import openai

    def _make_client(timeout: float = 30.0) -> openai.OpenAI:
        return openai.OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            http_client=httpx.Client(
                verify=False,
                trust_env=settings.use_env_proxy,
                timeout=httpx.Timeout(timeout),
            ),
        )

    # Patch embedder
    embedder = getattr(memory_instance, "embedding_model", None)
    if embedder and hasattr(embedder, "client"):
        embedder.client = _make_client(timeout=30.0)
        logger.debug("Patched Mem0 embedder client (SSL verify=False)")

    # Patch LLM
    llm = getattr(memory_instance, "llm", None)
    if llm and hasattr(llm, "client"):
        llm.client = _make_client(timeout=60.0)
        logger.debug("Patched Mem0 LLM client (SSL verify=False)")


def get_memory(settings: Settings | None = None):
    """Return a singleton Mem0 ``Memory`` instance.

    On first call, initializes Mem0 with ChromaDB vector store and
    patches SSL settings for corporate network compatibility.

    Args:
        settings: Application settings.  Defaults to ``get_settings()``.
    """
    global _memory_instance
    if _memory_instance is None:
        s = settings or get_settings()
        if not s.memory_enabled:
            logger.info("Memory disabled via MEMORY_ENABLED=false; using no-op memory")
            _memory_instance = _DisabledMemory()
            return _memory_instance

        from mem0 import Memory

        config = _build_config(s)
        try:
            _memory_instance = Memory.from_config(config)
        except Exception as exc:
            if _recover_chroma_store_if_needed(exc):
                try:
                    _memory_instance = Memory.from_config(config)
                except Exception:
                    logger.exception(
                        "Mem0 re-init after Chroma recovery failed; falling back to no-op memory"
                    )
                    _memory_instance = _DisabledMemory()
                    return _memory_instance
            else:
                logger.exception("Mem0 init failed; falling back to no-op memory")
                _memory_instance = _DisabledMemory()
                return _memory_instance

        _patch_ssl(_memory_instance, s)
        logger.info("Mem0 memory initialized (vector store: ChromaDB)")
    return _memory_instance


def search_memory(query: str, user_id: str = "default", limit: int = 5) -> list[dict]:
    """Search memory for relevant context.

    Args:
        query: Natural language search query.
        user_id: Mem0 user identifier for scoping.
        limit: Maximum number of results to return.

    Returns:
        List of memory result dicts.
    """
    mem = get_memory()
    results = mem.search(query=query, user_id=user_id, limit=limit)
    # mem0 returns a dict with "results" key or a list depending on version
    if isinstance(results, dict):
        return results.get("results", [])
    return results


def add_memory(content: str, user_id: str = "default", metadata: dict | None = None) -> None:
    """Add a new memory entry.

    Args:
        content: Text content to store.
        user_id: Mem0 user identifier for scoping.
        metadata: Optional metadata dict for filtering.
    """
    mem = get_memory()
    mem.add(content, user_id=user_id, metadata=metadata or {})
    logger.debug("Added memory for user=%s: %s", user_id, content[:80])
