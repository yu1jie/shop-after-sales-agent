"""多轮会话槽位（存 SQLite，重启可续，带 TTL 过期清理）。"""
from __future__ import annotations

import json
import time

from . import config, db

_DDL = ("CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, query TEXT NOT NULL, "
        "intent TEXT, slots TEXT, updated_at TEXT NOT NULL DEFAULT (datetime('now')))")
_PURGE_EVERY = 600  # 秒：节流清理过期行
_ready, _last_purge = False, 0.0

def _ttl() -> str: return f"-{config.SESSION_TTL_HOURS} hours"

def _ensure() -> None:
    global _ready
    if not _ready:
        db.execute(_DDL)
        _ready = True

def _purge_expired() -> None:
    global _last_purge
    if (now := time.monotonic()) - _last_purge >= _PURGE_EVERY:
        _last_purge = now
        db.execute("DELETE FROM sessions WHERE updated_at < datetime('now', ?)", (_ttl(),))

def load(session_id: str) -> dict:
    if not session_id:
        return {}
    _ensure()
    _purge_expired()
    row = db.one("SELECT query, intent, slots FROM sessions WHERE session_id = ? AND updated_at >= datetime('now', ?)", (session_id, _ttl()))
    return {"query": row["query"], "intent": row["intent"], **json.loads(row["slots"] or "{}")} if row else {}

def save(session_id: str, query: str, intent: str | None, slots: dict) -> None:
    if not session_id:
        return
    _ensure()
    db.execute(
        "INSERT INTO sessions (session_id, query, intent, slots, updated_at) VALUES (?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(session_id) DO UPDATE SET query=excluded.query, intent=excluded.intent, slots=excluded.slots, updated_at=excluded.updated_at",
        (session_id, query, intent, json.dumps(slots, ensure_ascii=False)),
    )
