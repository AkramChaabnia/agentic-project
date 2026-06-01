"""Streamlit UI for the Agentic Engineering Intelligence System."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
import uuid
from pathlib import Path

import streamlit as st

# ── Ensure project root is on path & telemetry is off before heavy imports ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("POSTHOG_DISABLED", "true")

from agentic_poc.config import get_settings  # noqa: E402
from agentic_poc.graph.builder import build_graph  # noqa: E402
from agentic_poc.interface.chat_store import (  # noqa: E402
    delete_session,
    list_sessions,
    load_session,
    save_session,
)
from agentic_poc.observability.phoenix_setup import setup_phoenix  # noqa: E402

logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Agentic Engineering Intelligence",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
    /* Main styling */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid #1e3a5f;
    }
    .main-header h1 {
        color: #e0e0e0;
        font-size: 1.6rem;
        margin: 0;
    }
    .main-header p {
        color: #8899aa;
        margin: 0.3rem 0 0 0;
        font-size: 0.9rem;
    }

    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-ok { background: #0d3320; color: #34d399; border: 1px solid #065f46; }
    .badge-warn { background: #3b2f00; color: #fbbf24; border: 1px solid #78350f; }
    .badge-err { background: #3b1111; color: #f87171; border: 1px solid #7f1d1d; }

    /* Agent cards */
    .agent-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.8rem;
    }
    .agent-card h4 {
        color: #60a5fa;
        margin: 0 0 0.3rem 0;
        font-size: 0.95rem;
    }
    .agent-card p {
        color: #9ca3af;
        margin: 0;
        font-size: 0.82rem;
    }

    /* Execution plan */
    .plan-step {
        background: #1e1e2e;
        border-left: 3px solid #3b82f6;
        padding: 0.6rem 0.9rem;
        margin: 0.4rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.85rem;
    }

    /* Chat messages */
    .stChatMessage {
        border-radius: 10px !important;
    }

    /* Sidebar tweaks */
    section[data-testid="stSidebar"] {
        background: #0d1117;
    }

    /* Quick action buttons */
    .stButton button {
        border-radius: 8px;
        font-size: 0.82rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── Session state init ────────────────────────────────────────────────────────


def _init_session():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph()
    if "settings" not in st.session_state:
        st.session_state.settings = get_settings()
    if "phoenix_init" not in st.session_state:
        with contextlib.suppress(Exception):
            setup_phoenix(st.session_state.settings)
        st.session_state.phoenix_init = True


_init_session()
settings = st.session_state.settings

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # Connection status
    st.markdown("### Status")
    col1, col2 = st.columns(2)
    with col1:
        llm_ok = not settings.validate_llm_setup()
        badge = "badge-ok" if llm_ok else "badge-err"
        label = "Connected" if llm_ok else "Not configured"
        st.markdown(
            f'LLM <span class="status-badge {badge}">{label}</span>',
            unsafe_allow_html=True,
        )
    with col2:
        jira_ok = bool(settings.jira_url and settings.jira_personal_token)
        badge = "badge-ok" if jira_ok else "badge-warn"
        label = "Connected" if jira_ok else "No PAT"
        st.markdown(
            f'Jira <span class="status-badge {badge}">{label}</span>',
            unsafe_allow_html=True,
        )

    col3, col4 = st.columns(2)
    with col3:
        conf_ok = bool(settings.confluence_url and settings.confluence_personal_token)
        badge = "badge-ok" if conf_ok else "badge-warn"
        label = "Connected" if conf_ok else "No PAT"
        st.markdown(
            f'Confluence <span class="status-badge {badge}">{label}</span>',
            unsafe_allow_html=True,
        )
    with col4:
        bb_ok = bool(settings.bitbucket_url and settings.bitbucket_token)
        badge = "badge-ok" if bb_ok else "badge-warn"
        label = "Connected" if bb_ok else "No PAT"
        st.markdown(
            f'Bitbucket <span class="status-badge {badge}">{label}</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Profile selector (display only - actual profile comes from .env)
    st.markdown("### Model")
    st.markdown(f"**Profile:** `{settings.llm_profile}`")
    st.markdown(f"**Model:** `{settings.llm_model}`")
    st.markdown(f"**Embeddings:** `{settings.embedding_model}`")

    st.divider()

    # Scope display
    st.markdown("### Team Scope")
    scope_items = {
        "Jira": settings.allowed_jira_projects,
        "Confluence": settings.allowed_confluence_spaces,
        "BB Projects": settings.allowed_bitbucket_projects,
        "BB Repos": settings.allowed_bitbucket_repos,
    }
    for label, items in scope_items.items():
        val = ", ".join(items) if items else "unrestricted"
        st.markdown(f"**{label}:** `{val}`")

    st.divider()

    # Session management
    st.markdown("### Session")
    st.markdown(f"**Current:** `{st.session_state.session_id}`")
    if st.button("+ New Chat", use_container_width=True):
        # Save current session before starting a new one
        if st.session_state.messages:
            save_session(st.session_state.session_id, st.session_state.messages)
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()

    # Chat history
    st.divider()
    st.markdown("### History")
    past_sessions = list_sessions()
    if past_sessions:
        for s in past_sessions[:15]:
            sid = s["session_id"]
            title = s["title"]
            count = s["message_count"]
            is_current = sid == st.session_state.session_id
            label = f"{'▸ ' if is_current else ''}{title[:40]}"
            col_load, col_del = st.columns([5, 1])
            with col_load:
                if st.button(
                    label,
                    key=f"load_{sid}",
                    use_container_width=True,
                    disabled=is_current,
                    help=f"{sid} · {count} messages",
                ):
                    # Save current before switching
                    if st.session_state.messages:
                        save_session(st.session_state.session_id, st.session_state.messages)
                    st.session_state.session_id = sid
                    st.session_state.messages = load_session(sid)
                    st.rerun()
            with col_del:
                if st.button("🗑", key=f"del_{sid}", help="Delete"):
                    delete_session(sid)
                    if sid == st.session_state.session_id:
                        st.session_state.session_id = str(uuid.uuid4())[:8]
                        st.session_state.messages = []
                    st.rerun()
    else:
        st.caption("No past conversations yet.")

    st.divider()

    # Links
    st.markdown("### Observability")
    phoenix_url = f"http://{settings.phoenix_host}:{settings.phoenix_port}"
    st.markdown(f"[Phoenix Traces]({phoenix_url})")
    st.markdown("[Neo4j Browser](http://localhost:7474)")

# ── Main content ──────────────────────────────────────────────────────────────

# Header
st.markdown(
    """
<div class="main-header">
    <h1>🔷 Agentic Engineering Intelligence</h1>
    <p>Multi-agent system for Jira, Confluence & Bitbucket - powered by LangGraph</p>
</div>
""",
    unsafe_allow_html=True,
)

# Agent overview (collapsed)
with st.expander("🤖 Agent Overview", expanded=False):
    cols = st.columns(3)
    agents = [
        (
            "🚀 Delivery Agent",
            "Sprint health, velocity analysis, blocker detection,"
            " risk scoring. Uses Jira & Bitbucket.",
        ),
        (
            "📚 Knowledge Agent",
            "Documentation search, staleness detection, ADR generation. Uses Confluence.",
        ),
        (
            "📋 Planning Agent",
            "Epic & story generation, dependency detection,"
            " requirements structuring. Uses Jira & Confluence.",
        ),
    ]
    for col, (title, desc) in zip(cols, agents, strict=False):
        with col:
            st.markdown(
                f'<div class="agent-card"><h4>{title}</h4><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )

# Quick actions
st.markdown("#### Quick Actions")
quick_cols = st.columns(4)
quick_prompts = [
    ("🏃 Sprint Health", "Analyze the current sprint health and identify blockers"),
    ("📄 Stale Docs", "Find documentation pages that haven't been updated in 90+ days"),
    ("📋 Generate Epic", "Generate an Epic with user stories for a new payment retry mechanism"),
    ("🔍 Search Jira", "Search for all open high-priority issues in the current sprint"),
]

for col, (label, prompt) in zip(quick_cols, quick_prompts, strict=False):
    with col:
        if st.button(label, use_container_width=True):
            st.session_state.pending_prompt = prompt


# ── Chat interface ────────────────────────────────────────────────────────────

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🔷" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if msg.get("metadata"):
            with st.expander("Execution Details", expanded=False):
                meta = msg["metadata"]
                if meta.get("intent"):
                    st.markdown(f"**Intent:** `{meta['intent']}`")
                if meta.get("tasks"):
                    st.markdown(f"**Tasks dispatched:** {meta['tasks']}")
                if meta.get("duration"):
                    st.markdown(f"**Duration:** {meta['duration']:.1f}s")
                if meta.get("plan_details"):
                    for step in meta["plan_details"]:
                        agent = step["agent"]
                        instr = step["instruction"]
                        st.markdown(
                            f'<div class="plan-step">🔹 <b>{agent}</b>: {instr}</div>',
                            unsafe_allow_html=True,
                        )


def _run_query(query: str):
    """Execute query through the LangGraph pipeline and display results."""
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Run the graph
    with st.chat_message("assistant", avatar="🔷"):
        status_placeholder = st.empty()
        status_placeholder.markdown("⏳ *Thinking...*")

        start = time.time()
        try:
            initial_state = {
                "messages": [],
                "user_query": query,
                "session_id": st.session_state.session_id,
                "memory_context": [],
                "plan": None,
                "current_agent": None,
                "agent_results": {},
                "evaluation_passed": False,
                "final_response": None,
                "requires_user_approval": False,
                "pending_actions": [],
                "total_tool_calls": 0,
            }

            config = {"configurable": {"thread_id": st.session_state.session_id}}
            result = st.session_state.graph.invoke(initial_state, config=config)
            duration = time.time() - start

            final = result.get("final_response", "No response generated.")
            plan = result.get("plan")

            # Build metadata
            metadata = {"duration": duration}
            if plan:
                metadata["intent"] = plan.intent.value
                metadata["tasks"] = len(plan.tasks)
                metadata["plan_details"] = [
                    {"agent": t.agent, "instruction": t.instruction} for t in plan.tasks
                ]

            status_placeholder.empty()
            st.markdown(final)

            # Show execution details inline
            with st.expander("Execution Details", expanded=False):
                if plan:
                    st.markdown(f"**Intent:** `{plan.intent.value}`")
                    st.markdown(f"**Tasks:** {len(plan.tasks)}")
                    for t in plan.tasks:
                        st.markdown(
                            f'<div class="plan-step">🔹 <b>{t.agent}</b>: {t.instruction}</div>',
                            unsafe_allow_html=True,
                        )
                st.markdown(f"**Duration:** {duration:.1f}s")
                st.markdown(f"**Session:** `{st.session_state.session_id}`")

            # Approval flow for HITL
            if result.get("requires_user_approval"):
                st.warning("⚠️ This action requires your approval before execution.")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.button("✅ Approve", key=f"approve_{len(st.session_state.messages)}")
                with col_b:
                    st.button("❌ Reject", key=f"reject_{len(st.session_state.messages)}")

            st.session_state.messages.append(
                {"role": "assistant", "content": final, "metadata": metadata}
            )
            # Persist to disk
            save_session(st.session_state.session_id, st.session_state.messages)

        except Exception as e:
            duration = time.time() - start
            error_msg = f"**Error:** {type(e).__name__}: {e}"
            status_placeholder.empty()
            st.error(error_msg)
            logger.exception("Graph execution failed")
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg, "metadata": {"duration": duration}}
            )
            save_session(st.session_state.session_id, st.session_state.messages)


# Handle pending prompt from quick actions
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")
    _run_query(prompt)

# Chat input
if prompt := st.chat_input("Ask about your engineering work..."):
    _run_query(prompt)
