"""Arize Phoenix + OpenTelemetry instrumentation setup."""

from __future__ import annotations

import inspect
import logging

from agentic_poc.config import Settings, get_settings

logger = logging.getLogger(__name__)

_initialized = False


def setup_phoenix(settings: Settings | None = None) -> None:
    """Initialize Phoenix tracing.  Safe to call multiple times.

    Registers an OTel tracer provider pointing at the Phoenix collector
    and instruments LangChain for automatic span creation.

    Args:
        settings: Application settings.  Defaults to ``get_settings()``.
    """
    global _initialized
    if _initialized:
        return

    s = settings or get_settings()

    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from phoenix.otel import register

        register_kwargs = {
            "endpoint": f"http://{s.phoenix_host}:{s.phoenix_port}/v1/traces",
        }
        params = inspect.signature(register).parameters

        # Avoid global tracer override warnings when another provider already exists.
        if "set_global_tracer_provider" in params:
            register_kwargs["set_global_tracer_provider"] = False

        # Prefer batch processing when the installed phoenix version supports it.
        if "batch" in params:
            register_kwargs["batch"] = True

        tracer_provider = register(**register_kwargs)

        instrumentor = LangChainInstrumentor()
        if not instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.instrument(tracer_provider=tracer_provider)
        _initialized = True
        logger.info("Phoenix tracing enabled -> http://%s:%s", s.phoenix_host, s.phoenix_port)
    except ImportError:
        logger.warning("Phoenix dependencies not installed - tracing disabled")
    except Exception:
        logger.warning("Could not connect to Phoenix - tracing disabled", exc_info=True)
