"""Persistent chat history - saves conversations as JSON files."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HISTORY_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data" / "chat_history"


def _ensure_dir() -> Path:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return HISTORY_DIR


def save_session(session_id: str, messages: list[dict[str, Any]]) -> None:
    """Save or overwrite a session's messages to disk."""
    if not messages:
        return
    _ensure_dir()
    # Extract a title from the first user message
    title = "Untitled"
    for msg in messages:
        if msg.get("role") == "user":
            title = msg["content"][:80]
            break

    data = {
        "session_id": session_id,
        "title": title,
        "updated_at": datetime.now(UTC).isoformat(),
        "message_count": len(messages),
        "messages": messages,
    }
    path = HISTORY_DIR / f"{session_id}.json"
    path.write_text(json.dumps(data, default=str, ensure_ascii=False), encoding="utf-8")


def load_session(session_id: str) -> list[dict[str, Any]]:
    """Load messages for a session. Returns empty list if not found."""
    path = HISTORY_DIR / f"{session_id}.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("messages", [])


def list_sessions() -> list[dict[str, str]]:
    """Return all saved sessions sorted by most recent first.

    Each entry: {"session_id": ..., "title": ..., "updated_at": ..., "message_count": ...}
    """
    _ensure_dir()
    sessions = []
    for path in HISTORY_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            sessions.append(
                {
                    "session_id": data["session_id"],
                    "title": data.get("title", "Untitled"),
                    "updated_at": data.get("updated_at", ""),
                    "message_count": data.get("message_count", 0),
                }
            )
        except (json.JSONDecodeError, KeyError):
            continue
    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    return sessions


def delete_session(session_id: str) -> None:
    """Delete a saved session."""
    path = HISTORY_DIR / f"{session_id}.json"
    if path.exists():
        path.unlink()
