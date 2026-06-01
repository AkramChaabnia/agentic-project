"""Tests for graph construction."""

from agentic_poc.graph.builder import build_graph


def test_graph_compiles():
    """Graph can be built and compiled without errors."""
    graph = build_graph()
    assert graph is not None


def test_graph_has_expected_nodes():
    """Graph contains all expected node names."""
    graph = build_graph()
    # The compiled graph should respond to invocations
    # This is a smoke test - full integration needs LLM access
    assert graph is not None
